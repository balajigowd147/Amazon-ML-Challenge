"""Multi-strategy blocking using vectorized zip() loops and hit-count ranking."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd


_SKIP_WORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "for", "in", "at", "by", "new",
    "pvt", "ltd", "llc", "inc", "corp", "co", "mr", "mrs", "dr", "st",
})


def _clean_col(df: pd.DataFrame, col: str, lower: bool = False) -> list[str]:
    """Extract a column as cleaned strings without iterrows()."""
    if col not in df.columns:
        return [""] * len(df)
    series = df[col].fillna("").astype(str)
    if lower:
        series = series.str.lower()
    values = series.str.strip().tolist()
    return ["" if v.lower() in ("nan", "none") else v for v in values]


def _get_countries(df: pd.DataFrame) -> list[str]:
    """Read 'country_clean' with fallback to 'country' and empty-string normalization."""
    if "country_clean" in df.columns:
        return _clean_col(df, "country_clean", lower=True)
    if "country" in df.columns:
        return _clean_col(df, "country", lower=True)
    return [""] * len(df)


def _countries_compatible(c1: str, c2: str) -> bool:
    """Allow matching when countries match or either side has an empty/unknown country."""
    return c1 == c2 or c1 == "" or c2 == ""


def _tokens_to_key(val: object, limit: int = 3) -> str:
    """Convert string/array token representations to a space-joined prefix key."""
    if val is None:
        return ""
    if isinstance(val, np.ndarray):
        tokens = [str(x).strip() for x in val.tolist() if str(x).strip()]
    elif isinstance(val, (list, tuple, set)):
        tokens = [str(x).strip() for x in val if str(x).strip()]
    else:
        text = str(val).strip()
        if not text or text.lower() in ("nan", "none"):
            return ""
        tokens = text.split()
    return " ".join(tokens[:limit])


def _first_sig_word(name: str) -> str:
    """Return the first non-boilerplate token of length >= 3."""
    tokens = name.split()
    for token in tokens:
        if token not in _SKIP_WORDS and len(token) >= 3:
            return token
    return tokens[0] if tokens else ""


# ============================================================
# EXACT + COUNTRY BLOCKING (WITH EMPTY-COUNTRY FALLBACK)
# ============================================================

def exact_country_blocking(
    s1_df: pd.DataFrame,
    s23_df: pd.DataFrame,
    max_bucket_size: int = 2000,
) -> dict[str, list[str]]:
    """Exact normalized name + country blocking with empty-country fallback."""
    s23_ids = [str(x) for x in s23_df["entity_id"].tolist()]
    s23_names = _clean_col(s23_df, "name_clean", lower=True)
    s23_countries = _get_countries(s23_df)

    exact_index: dict[tuple[str, str], list[str]] = defaultdict(list)
    any_country_index: dict[str, list[str]] = defaultdict(list)

    for eid, name, country in zip(s23_ids, s23_names, s23_countries):
        if not name:
            continue
        exact_index[(name, country)].append(eid)
        if len(any_country_index[name]) < max_bucket_size:
            any_country_index[name].append(eid)

    s1_ids = [str(x) for x in s1_df["entity_id"].tolist()]
    s1_names = _clean_col(s1_df, "name_clean", lower=True)
    s1_countries = _get_countries(s1_df)

    candidates: dict[str, list[str]] = {}
    for s1_id, name, c1 in zip(s1_ids, s1_names, s1_countries):
        if not name:
            continue
        if not c1:
            hits = any_country_index.get(name, [])
        else:
            hits = exact_index.get((name, c1), [])
            empty_hits = exact_index.get((name, ""), [])
            if empty_hits:
                hits = hits + empty_hits
        if hits:
            candidates[s1_id] = list(dict.fromkeys(hits[:max_bucket_size]))

    return candidates


# ============================================================
# PIN / ZIP BLOCKING
# ============================================================

def pin_zip_blocking(
    s1_df: pd.DataFrame,
    s23_df: pd.DataFrame,
    max_bucket_size: int = 2000,
) -> dict[str, list[str]]:
    """Block entities sharing a >=5-digit PIN/ZIP code and compatible country."""
    s23_ids = [str(x) for x in s23_df["entity_id"].tolist()]
    s23_pins = _clean_col(s23_df, "pin_zip")
    s23_countries = _get_countries(s23_df)

    pin_index: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for eid, pz, c2 in zip(s23_ids, s23_pins, s23_countries):
        if pz and len(pz) >= 5:
            pin_index[pz].append((eid, c2))

    s1_ids = [str(x) for x in s1_df["entity_id"].tolist()]
    s1_pins = _clean_col(s1_df, "pin_zip")
    s1_countries = _get_countries(s1_df)

    candidates: dict[str, list[str]] = {}
    for s1_id, pz, c1 in zip(s1_ids, s1_pins, s1_countries):
        if not pz or len(pz) < 5:
            continue
        bucket = pin_index.get(pz, [])
        if not bucket or len(bucket) > max_bucket_size:
            continue
        matched = [eid for eid, c2 in bucket if _countries_compatible(c1, c2)]
        if matched:
            candidates[s1_id] = list(dict.fromkeys(matched))

    return candidates


# ============================================================
# DBA BLOCKING
# ============================================================

def dba_blocking(
    s1_df: pd.DataFrame,
    s23_df: pd.DataFrame,
    max_bucket_size: int = 2000,
) -> dict[str, list[str]]:
    """Block primary names against DBA/AKA names (and vice versa)."""
    s23_ids = [str(x) for x in s23_df["entity_id"].tolist()]
    s23_dbas = _clean_col(s23_df, "name_dba", lower=True)
    s23_names = _clean_col(s23_df, "name_clean", lower=True)
    s23_countries = _get_countries(s23_df)

    dba_index: dict[str, list[tuple[str, str]]] = defaultdict(list)
    name_index: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for eid, dba, name, c2 in zip(s23_ids, s23_dbas, s23_names, s23_countries):
        if dba and len(dba) >= 3:
            key = " ".join(dba.split()[:3])
            if key:
                dba_index[key].append((eid, c2))
        if name and len(name) >= 3:
            key = " ".join(name.split()[:3])
            if key:
                name_index[key].append((eid, c2))

    s1_ids = [str(x) for x in s1_df["entity_id"].tolist()]
    s1_names = _clean_col(s1_df, "name_clean", lower=True)
    s1_dbas = _clean_col(s1_df, "name_dba", lower=True)
    s1_countries = _get_countries(s1_df)

    candidates: dict[str, list[str]] = {}
    for s1_id, name, dba, c1 in zip(s1_ids, s1_names, s1_dbas, s1_countries):
        hits: list[str] = []
        if name:
            name_key = " ".join(name.split()[:3])
            bucket = dba_index.get(name_key, [])
            if bucket and len(bucket) <= max_bucket_size:
                hits.extend(eid for eid, c2 in bucket if _countries_compatible(c1, c2))
        if dba:
            dba_key = " ".join(dba.split()[:3])
            bucket = name_index.get(dba_key, [])
            if bucket and len(bucket) <= max_bucket_size:
                hits.extend(eid for eid, c2 in bucket if _countries_compatible(c1, c2))
        if hits:
            candidates[s1_id] = list(dict.fromkeys(hits))

    return candidates


# ============================================================
# SORTED TOKEN BLOCKING
# ============================================================

def sorted_token_blocking(
    s1_df: pd.DataFrame,
    s23_df: pd.DataFrame,
    min_tokens: int = 2,
    max_bucket_size: int = 2000,
) -> dict[str, list[str]]:
    """Block entities sharing the first 3 alphabetically sorted name tokens."""
    s23_ids = [str(x) for x in s23_df["entity_id"].tolist()]
    s23_sorted = s23_df["name_sorted_tokens"].tolist() if "name_sorted_tokens" in s23_df.columns else [""] * len(s23_df)
    s23_countries = _get_countries(s23_df)

    sorted_index: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for eid, raw_toks, c2 in zip(s23_ids, s23_sorted, s23_countries):
        key = _tokens_to_key(raw_toks, limit=3)
        if key and len(key.split()) >= min_tokens:
            sorted_index[key].append((eid, c2))

    s1_ids = [str(x) for x in s1_df["entity_id"].tolist()]
    s1_sorted = s1_df["name_sorted_tokens"].tolist() if "name_sorted_tokens" in s1_df.columns else [""] * len(s1_df)
    s1_countries = _get_countries(s1_df)

    candidates: dict[str, list[str]] = {}
    for s1_id, raw_toks, c1 in zip(s1_ids, s1_sorted, s1_countries):
        key = _tokens_to_key(raw_toks, limit=3)
        if not key or len(key.split()) < min_tokens:
            continue
        bucket = sorted_index.get(key, [])
        if not bucket or len(bucket) > max_bucket_size:
            continue
        matched = [eid for eid, c2 in bucket if _countries_compatible(c1, c2)]
        if matched:
            candidates[s1_id] = list(dict.fromkeys(matched))

    return candidates


# ============================================================
# PREFIX BLOCKING
# ============================================================

def prefix_blocking(
    s1_df: pd.DataFrame,
    s23_df: pd.DataFrame,
    prefix_len: int = 6,
    max_bucket_size: int = 2000,
) -> dict[str, list[str]]:
    """Block by cleaned-name prefix and 'country_clean' (with empty-country fallback)."""
    s23_ids = [str(x) for x in s23_df["entity_id"].tolist()]
    s23_names = _clean_col(s23_df, "name_clean", lower=True)
    s23_countries = _get_countries(s23_df)

    prefix_index: dict[tuple[str, str], list[str]] = defaultdict(list)
    any_country_index: dict[str, list[str]] = defaultdict(list)

    for eid, name, country in zip(s23_ids, s23_names, s23_countries):
        if len(name) >= prefix_len:
            pfx = name[:prefix_len]
            prefix_index[(pfx, country)].append(eid)
            any_country_index[pfx].append(eid)

    s1_ids = [str(x) for x in s1_df["entity_id"].tolist()]
    s1_names = _clean_col(s1_df, "name_clean", lower=True)
    s1_countries = _get_countries(s1_df)

    candidates: dict[str, list[str]] = {}
    for s1_id, name, c1 in zip(s1_ids, s1_names, s1_countries):
        if len(name) < prefix_len:
            continue
        pfx = name[:prefix_len]
        if not c1:
            hits = any_country_index.get(pfx, [])
            if len(hits) <= max_bucket_size and hits:
                candidates[s1_id] = list(dict.fromkeys(hits))
        else:
            hits = prefix_index.get((pfx, c1), [])
            empty_hits = prefix_index.get((pfx, ""), [])
            combined = (hits if len(hits) <= max_bucket_size else []) + (
                empty_hits if len(empty_hits) <= max_bucket_size else []
            )
            if combined:
                candidates[s1_id] = list(dict.fromkeys(combined))

    return candidates


# ============================================================
# FIRST WORD + COUNTRY BLOCKING
# ============================================================

def first_word_country_blocking(
    s1_df: pd.DataFrame,
    s23_df: pd.DataFrame,
    max_bucket_size: int = 2000,
) -> dict[str, list[str]]:
    """Block by first significant word and 'country_clean' (with empty-country fallback)."""
    s23_ids = [str(x) for x in s23_df["entity_id"].tolist()]
    s23_names = _clean_col(s23_df, "name_clean", lower=True)
    s23_countries = _get_countries(s23_df)

    fw_index: dict[tuple[str, str], list[str]] = defaultdict(list)
    any_country_index: dict[str, list[str]] = defaultdict(list)

    for eid, name, country in zip(s23_ids, s23_names, s23_countries):
        fw = _first_sig_word(name)
        if fw and len(fw) >= 3:
            fw_index[(fw, country)].append(eid)
            any_country_index[fw].append(eid)

    s1_ids = [str(x) for x in s1_df["entity_id"].tolist()]
    s1_names = _clean_col(s1_df, "name_clean", lower=True)
    s1_countries = _get_countries(s1_df)

    candidates: dict[str, list[str]] = {}
    for s1_id, name, c1 in zip(s1_ids, s1_names, s1_countries):
        fw = _first_sig_word(name)
        if not fw or len(fw) < 3:
            continue
        if not c1:
            hits = any_country_index.get(fw, [])
            if len(hits) <= max_bucket_size and hits:
                candidates[s1_id] = list(dict.fromkeys(hits))
        else:
            hits = fw_index.get((fw, c1), [])
            empty_hits = fw_index.get((fw, ""), [])
            combined = (hits if len(hits) <= max_bucket_size else []) + (
                empty_hits if len(empty_hits) <= max_bucket_size else []
            )
            if combined:
                candidates[s1_id] = list(dict.fromkeys(combined))

    return candidates


# ============================================================
# MERGE ALL BLOCKING STRATEGIES
# ============================================================


def street_number_pin_blocking(
    s1_df: pd.DataFrame,
    s23_df: pd.DataFrame,
    max_bucket_size: int = 2000,
) -> dict[str, list[str]]:
    """Index (pin_zip, first_address_number) to catch DBA aliases at the same street address."""
    import re
    from collections import defaultdict

    def _first_num(addr: str) -> str:
        m = re.search(r"\b(\d+)\b", addr)
        return m.group(1) if m else ""

    s23_ids = s23_df["entity_id"].astype(str).tolist()
    s23_pins = s23_df["pin_zip"].fillna("").astype(str).str.strip().tolist() if "pin_zip" in s23_df.columns else [""] * len(s23_df)
    addr_col = "addr_clean" if "addr_clean" in s23_df.columns else "business_address"
    s23_addrs = s23_df[addr_col].fillna("").astype(str).tolist() if addr_col in s23_df.columns else [""] * len(s23_df)

    idx = defaultdict(list)
    for eid, pz, addr in zip(s23_ids, s23_pins, s23_addrs):
        if pz and pz.lower() != "nan" and len(pz) >= 5:
            num = _first_num(addr)
            if num:
                idx[(pz, num)].append(eid)

    s1_ids = s1_df["entity_id"].astype(str).tolist()
    s1_pins = s1_df["pin_zip"].fillna("").astype(str).str.strip().tolist() if "pin_zip" in s1_df.columns else [""] * len(s1_df)
    s1_addr_col = "addr_clean" if "addr_clean" in s1_df.columns else "business_address"
    s1_addrs = s1_df[s1_addr_col].fillna("").astype(str).tolist() if s1_addr_col in s1_df.columns else [""] * len(s1_df)

    cands: dict[str, list[str]] = {}
    for s1_id, pz, addr in zip(s1_ids, s1_pins, s1_addrs):
        if pz and pz.lower() != "nan" and len(pz) >= 5:
            num = _first_num(addr)
            if num:
                bucket = idx.get((pz, num), [])
                cands[s1_id] = bucket[:max_bucket_size] if len(bucket) > max_bucket_size else list(bucket)
                continue
        cands[s1_id] = []
    return cands


def merge_all_blocking(
    s1_df: pd.DataFrame,
    s23_df: pd.DataFrame,
    faiss_cands: dict[str, list[str]] | None = None,
    max_cands: int | None = 60,
    max_bucket_size: int = 2000,
    verbose: bool = True,
) -> dict[str, list[str]]:
    """Merge multi-strategy blockers + sparse TF-IDF candidates, ranked by hit count.

    Candidates are ranked in descending order of how many distinct blocking
    strategies recovered them (breaking ties by strategy precision and rank
    within sparse TF-IDF), and capped at ``max_cands`` (default 30).
    """
    if faiss_cands is None:
        faiss_cands = {}

    if verbose:
        print("\n=== MERGING ALL BLOCKING STRATEGIES ===")

    cands_exact = exact_country_blocking(s1_df, s23_df, max_bucket_size=max_bucket_size)
    cands_pin = pin_zip_blocking(s1_df, s23_df, max_bucket_size=max_bucket_size)
    cands_num_pin = street_number_pin_blocking(s1_df, s23_df, max_bucket_size=max_bucket_size)
    cands_dba = dba_blocking(s1_df, s23_df, max_bucket_size=max_bucket_size)
    cands_sort = sorted_token_blocking(s1_df, s23_df, max_bucket_size=max_bucket_size)
    cands_pfx = prefix_blocking(s1_df, s23_df, max_bucket_size=max_bucket_size)
    cands_fw = first_word_country_blocking(s1_df, s23_df, max_bucket_size=max_bucket_size)

    # Ordered highest-precision -> broadest for deterministic tie-breaking.
    strategy_maps: list[tuple[int, dict[str, list[str]]]] = [
        (0, cands_exact),
        (1, cands_pin),
        (2, cands_num_pin),
        (3, cands_dba),
        (4, faiss_cands),
        (5, cands_sort),
        (6, cands_pfx),
        (7, cands_fw),
    ]

    s1_ids = [str(x) for x in s1_df["entity_id"].tolist()]
    merged: dict[str, list[str]] = {}

    for s1_id in s1_ids:
        hit_counts: Counter[str] = Counter()
        best_rank: dict[str, tuple[int, int]] = {}

        for priority, strat_map in strategy_maps:
            strat_list = strat_map.get(s1_id)
            if not strat_list:
                continue
            seen_in_strat: set[str] = set()
            for pos, cand_id in enumerate(strat_list):
                cid = str(cand_id)
                if cid in seen_in_strat:
                    continue
                seen_in_strat.add(cid)
                hit_counts[cid] += 1
                rank_key = (priority, pos)
                if cid not in best_rank or rank_key < best_rank[cid]:
                    best_rank[cid] = rank_key

        if not hit_counts:
            merged[s1_id] = []
            continue

        ranked = sorted(
            hit_counts.keys(),
            key=lambda cid: (-hit_counts[cid], best_rank[cid]),
        )
        if max_cands is not None and len(ranked) > max_cands:
            ranked = ranked[:max_cands]

        merged[s1_id] = ranked

    if verbose and s1_ids:
        all_counts = [len(v) for v in merged.values()]
        print(
            f"Blocking stats: avg={np.mean(all_counts):.1f}, "
            f"median={np.median(all_counts):.1f}, "
            f"max={max(all_counts):,}, "
            f"total_pairs={sum(all_counts):,}, "
            f"zero_cands={sum(1 for c in all_counts if c == 0):,}"
        )

    return merged
