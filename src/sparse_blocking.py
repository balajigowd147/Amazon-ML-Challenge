"""Vectorized sparse char_wb TF-IDF candidate blocking in float32."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm


def _extract_clean_strings(df: pd.DataFrame, col: str, fallback_col: str | None = None) -> list[str]:
    """Return stripped lowercase string values for a column without iterrows."""
    if col in df.columns:
        series = df[col]
    elif fallback_col and fallback_col in df.columns:
        series = df[fallback_col]
    else:
        return [""] * len(df)

    values = series.fillna("").astype(str).str.strip().tolist()
    return ["" if v.lower() in ("nan", "none") else v for v in values]


def _extract_countries(df: pd.DataFrame) -> list[str]:
    """Return normalized country strings from country_clean with fallback to country."""
    if "country_clean" in df.columns:
        series = df["country_clean"]
    elif "country" in df.columns:
        series = df["country"]
    else:
        return [""] * len(df)

    values = series.fillna("").astype(str).str.lower().str.strip().tolist()
    return ["" if v in ("nan", "none") else v for v in values]


def sparse_tfidf_blocking(
    s1_df: pd.DataFrame,
    s23_df: pd.DataFrame,
    top_k: int = 25,
    batch_size: int = 512,
    similarity_threshold: float = 0.12,
    max_features: int = 100_000,
    ngram_range: tuple[int, int] = (2, 4),
    enforce_country: bool = True,
    show_progress: bool = False,
) -> dict[str, list[str]]:
    """Generate top-k candidate IDs per S1 using float32 char_wb TF-IDF sparse matmul.

    Uses L2-normalized float32 TF-IDF vectors so cosine similarity reduces to
    batched CSR sparse matrix multiplication (``s1_batch @ s23_vecs.T``).
    """
    s1_ids = [str(x) for x in s1_df["entity_id"].tolist()]
    if len(s1_df) == 0 or len(s23_df) == 0 or top_k <= 0:
        return {s1_id: [] for s1_id in s1_ids}

    s1_names = _extract_clean_strings(s1_df, "name_clean", fallback_col="business_name")
    s23_names = _extract_clean_strings(s23_df, "name_clean", fallback_col="business_name")
    s1_addrs = _extract_clean_strings(s1_df, "addr_clean", fallback_col="business_address")
    s23_addrs = _extract_clean_strings(s23_df, "addr_clean", fallback_col="business_address")
    s1_texts = [f"{n} {a}".strip() for n, a in zip(s1_names, s1_addrs)]
    s23_texts = [f"{n} {a}".strip() for n, a in zip(s23_names, s23_addrs)]
    s23_ids = [str(x) for x in s23_df["entity_id"].tolist()]

    s1_countries = _extract_countries(s1_df)
    s23_countries = _extract_countries(s23_df)

    if not any(s1_texts) or not any(s23_texts):
        return {s1_id: [] for s1_id in s1_ids}

    min_df = 2 if len(s23_names) >= 100 else 1
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
        dtype=np.float32,
        sublinear_tf=True,
        norm="l2",
    )

    try:
        s23_vecs = vectorizer.fit_transform(s23_texts).astype(np.float32, copy=False)
    except ValueError:
        return {s1_id: [] for s1_id in s1_ids}

    s1_vecs = vectorizer.transform(s1_texts).astype(np.float32, copy=False)
    s23_vecs_t = s23_vecs.T.tocsr()

    candidates: dict[str, list[str]] = {}
    s23_countries_arr = np.asarray(s23_countries, dtype=object)

    batch_starts = range(0, len(s1_ids), batch_size)
    if show_progress:
        batch_starts = tqdm(batch_starts, desc="Sparse TF-IDF blocking")

    for start in batch_starts:
        end = min(start + batch_size, len(s1_ids))
        sim_batch = (s1_vecs[start:end] @ s23_vecs_t).tocsr()

        indptr = sim_batch.indptr
        indices = sim_batch.indices
        data = sim_batch.data

        for local_idx in range(end - start):
            global_idx = start + local_idx
            s1_id = s1_ids[global_idx]

            if not s1_texts[global_idx]:
                candidates[s1_id] = []
                continue

            row_start = indptr[local_idx]
            row_end = indptr[local_idx + 1]
            if row_start == row_end:
                candidates[s1_id] = []
                continue

            row_cols = indices[row_start:row_end]
            row_vals = data[row_start:row_end]

            mask = row_vals >= similarity_threshold
            if not np.any(mask):
                candidates[s1_id] = []
                continue

            row_cols = row_cols[mask]
            row_vals = row_vals[mask]

            if enforce_country:
                c1 = s1_countries[global_idx]
                if c1:
                    cand_countries = s23_countries_arr[row_cols]
                    country_mask = (cand_countries == c1) | (cand_countries == "")
                    if not np.any(country_mask):
                        candidates[s1_id] = []
                        continue
                    row_cols = row_cols[country_mask]
                    row_vals = row_vals[country_mask]

            if len(row_vals) > top_k:
                top_pos = np.argpartition(row_vals, -top_k)[-top_k:]
                top_pos = top_pos[np.argsort(row_vals[top_pos])[::-1]]
            else:
                top_pos = np.argsort(row_vals)[::-1]

            candidates[s1_id] = [s23_ids[int(row_cols[p])] for p in top_pos]

    return candidates
