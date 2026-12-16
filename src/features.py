"""Pairwise string, address, and metadata feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import jellyfish
from rapidfuzz import fuzz


def _to_token_set(val: object) -> set[str]:
    """Normalize a token collection (set, list, ndarray, or space-separated string) to a set."""
    if val is None:
        return set()
    if isinstance(val, set):
        return val
    if isinstance(val, np.ndarray):
        return {str(x) for x in val.tolist() if str(x)}
    if isinstance(val, (list, tuple)):
        return {str(x) for x in val if str(x)}
    text = str(val).strip()
    if not text or text.lower() in ("nan", "none"):
        return set()
    return set(text.split())


def jaccard_similarity(set1: object, set2: object) -> float:
    """Compute Jaccard similarity between two token sets."""
    s1 = _to_token_set(set1)
    s2 = _to_token_set(set2)

    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def compute_pair_features(row1: dict | pd.Series, row2: dict | pd.Series) -> dict[str, float]:
    """Compute the 18 pairwise matching features for one (S1, candidate) pair."""
    name1 = str(row1["name_clean"])
    name2 = str(row2["name_clean"])
    addr1 = str(row1["addr_clean"])
    addr2 = str(row2["addr_clean"])

    features: dict[str, float] = {}

    # Name features
    features["name_levenshtein"] = fuzz.ratio(name1, name2) / 100.0
    features["name_partial_ratio"] = fuzz.partial_ratio(name1, name2) / 100.0
    features["name_token_sort"] = fuzz.token_sort_ratio(name1, name2) / 100.0
    features["name_token_set"] = fuzz.token_set_ratio(name1, name2) / 100.0
    features["name_jaro_winkler"] = jellyfish.jaro_winkler_similarity(name1, name2)
    features["name_jaccard"] = jaccard_similarity(row1["name_tokens"], row2["name_tokens"])

    # Soundex over first 3 words
    words1 = name1.split()[:3]
    words2 = name2.split()[:3]
    soundex_scores = []
    for w1, w2 in zip(words1, words2):
        try:
            soundex_scores.append(int(jellyfish.soundex(w1) == jellyfish.soundex(w2)))
        except Exception:
            pass
    features["name_soundex"] = float(np.mean(soundex_scores)) if soundex_scores else 0.0

    # Address features
    features["addr_levenshtein"] = fuzz.ratio(addr1, addr2) / 100.0
    features["addr_partial_ratio"] = fuzz.partial_ratio(addr1, addr2) / 100.0
    features["addr_token_sort"] = fuzz.token_sort_ratio(addr1, addr2) / 100.0
    features["addr_token_set"] = fuzz.token_set_ratio(addr1, addr2) / 100.0
    features["addr_jaccard"] = jaccard_similarity(row1["addr_tokens"], row2["addr_tokens"])

    # Combined features
    combined1 = str(row1["combined"])
    combined2 = str(row2["combined"])
    features["combined_token_sort"] = fuzz.token_sort_ratio(combined1, combined2) / 100.0
    features["combined_token_set"] = fuzz.token_set_ratio(combined1, combined2) / 100.0

    # Country match
    country1 = str(row1["country_clean"])
    country2 = str(row2["country_clean"])
    features["country_match"] = float(country1 != "" and country1 == country2)

    # Length difference
    max_name_length = max(len(name1), len(name2), 1)
    features["name_len_diff"] = abs(len(name1) - len(name2)) / max_name_length

    # Missing address flags
    features["addr1_empty"] = float(addr1.strip() == "")
    features["addr2_empty"] = float(addr2.strip() == "")

    return features


FEATURE_COLS = [
    "name_levenshtein",
    "name_partial_ratio",
    "name_token_sort",
    "name_token_set",
    "name_jaro_winkler",
    "name_jaccard",
    "name_soundex",
    "addr_levenshtein",
    "addr_partial_ratio",
    "addr_token_sort",
    "addr_token_set",
    "addr_jaccard",
    "combined_token_sort",
    "combined_token_set",
    "country_match",
    "name_len_diff",
    "addr1_empty",
    "addr2_empty",
]


def _build_record_lookup(df: pd.DataFrame) -> dict[str, dict]:
    """Build an entity_id -> record dict lookup using zip() (no iterrows)."""
    cols = ["entity_id", "name_clean", "addr_clean", "name_tokens", "addr_tokens", "combined", "country_clean"]
    col_lists = [
        df[c].tolist() if c in df.columns else [""] * len(df)
        for c in cols
    ]
    lookup: dict[str, dict] = {}
    for eid, nc, ac, nt, at, comb, cc in zip(*col_lists):
        key = str(eid)
        if key not in lookup:
            lookup[key] = {
                "name_clean": "" if nc is None else str(nc),
                "addr_clean": "" if ac is None else str(ac),
                "name_tokens": _to_token_set(nt),
                "addr_tokens": _to_token_set(at),
                "combined": "" if comb is None else str(comb),
                "country_clean": "" if cc is None else str(cc),
            }
    return lookup


def build_feature_matrix(
    s1: pd.DataFrame,
    s23: pd.DataFrame,
    candidates: dict[str, list[str]],
    labels: dict[str, set[str] | list[str]] | None = None,
) -> pd.DataFrame:
    """Build the pairwise feature DataFrame for all candidate pairs."""
    s1_lookup = _build_record_lookup(s1)
    s23_lookup = _build_record_lookup(s23)

    rows = []
    for s1_id, candidate_ids in candidates.items():
        s1_key = str(s1_id)
        row1 = s1_lookup.get(s1_key)
        if row1 is None:
            continue

        true_matches = set(map(str, labels.get(s1_key, ()))) if labels is not None else set()

        for candidate_id in candidate_ids:
            cand_key = str(candidate_id)
            row2 = s23_lookup.get(cand_key)
            if row2 is None:
                continue

            features = compute_pair_features(row1, row2)
            features["s1_id"] = s1_key
            features["cand_id"] = cand_key
            if labels is not None:
                features["label"] = int(cand_key in true_matches)
            rows.append(features)

    if not rows:
        cols = ["s1_id", "cand_id", *FEATURE_COLS]
        if labels is not None:
            cols.append("label")
        return pd.DataFrame(columns=cols)

    return pd.DataFrame(rows)
