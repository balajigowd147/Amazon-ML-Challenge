# blocking_smart.py

import pandas as pd
import numpy as np

from collections import defaultdict
from tqdm import tqdm


# ============================================================
# PIN / ZIP BLOCKING
# ============================================================

def pin_zip_blocking(
    s1_df,
    s23_df
) -> dict:

    print("PIN/ZIP blocking...")

    # --------------------------------------------------------
    # Build inverted index
    # --------------------------------------------------------

    pin_index = defaultdict(list)

    for _, row in s23_df.iterrows():

        pz = str(
            row.get("pin_zip", "")
        ).strip()

        if (
            pz
            and pz != "nan"
            and len(pz) >= 5
        ):

            pin_index[pz].append(
                row["entity_id"]
            )

    # --------------------------------------------------------
    # Generate candidates
    # --------------------------------------------------------

    candidates = defaultdict(set)

    for _, row in s1_df.iterrows():

        pz = str(
            row.get("pin_zip", "")
        ).strip()

        if (
            pz
            and pz != "nan"
            and len(pz) >= 5
        ):

            for cand_id in pin_index.get(
                pz,
                []
            ):

                candidates[
                    row["entity_id"]
                ].add(cand_id)

    found = sum(
        1
        for v in candidates.values()
        if v
    )

    print(
        f"  PIN/ZIP blocking: "
        f"{found:,} S1 entities got candidates"
    )

    return dict(candidates)


# ============================================================
# DBA BLOCKING
# ============================================================

def dba_blocking(
    s1_df,
    s23_df
) -> dict:

    print("DBA name blocking...")

    # --------------------------------------------------------
    # Index DBA names
    # --------------------------------------------------------

    dba_index = defaultdict(list)

    for _, row in s23_df.iterrows():

        dba = str(
            row.get("name_dba", "")
        ).strip()

        if dba and len(dba) >= 3:

            key = " ".join(
                dba.split()[:3]
            )

            dba_index[key].append(
                row["entity_id"]
            )

    # --------------------------------------------------------
    # Generate candidates
    # --------------------------------------------------------

    candidates = defaultdict(set)

    for _, row in s1_df.iterrows():

        name_key = " ".join(
            str(
                row.get(
                    "name_clean",
                    ""
                )
            ).split()[:3]
        )

        for cand_id in dba_index.get(
            name_key,
            []
        ):

            candidates[
                row["entity_id"]
            ].add(cand_id)

    print(
        "  DBA blocking found:",
        f"{sum(len(v) for v in candidates.values()):,} pairs"
    )

    return dict(candidates)


# ============================================================
# SORTED TOKEN BLOCKING
# ============================================================

def sorted_token_blocking(
    s1_df,
    s23_df,
    min_tokens: int = 2
) -> dict:

    print("Sorted token blocking...")

    # --------------------------------------------------------
    # Build index
    # --------------------------------------------------------

    sorted_index = defaultdict(list)

    for _, row in s23_df.iterrows():

        tokens = str(
            row.get(
                "name_sorted_tokens",
                ""
            )
        ).split()

        if len(tokens) >= min_tokens:

            key = " ".join(
                tokens[:3]
            )

            sorted_index[key].append(
                row["entity_id"]
            )

    # --------------------------------------------------------
    # Generate candidates
    # --------------------------------------------------------

    candidates = defaultdict(set)

    for _, row in s1_df.iterrows():

        tokens = str(
            row.get(
                "name_sorted_tokens",
                ""
            )
        ).split()

        if len(tokens) >= min_tokens:

            key = " ".join(
                tokens[:3]
            )

            for cand_id in sorted_index.get(
                key,
                []
            ):

                candidates[
                    row["entity_id"]
                ].add(cand_id)

    found = sum(
        1
        for v in candidates.values()
        if v
    )

    print(
        f"  Sorted token blocking: "
        f"{found:,} S1 entities got candidates"
    )

    return dict(candidates)


# ============================================================
# PREFIX BLOCKING
# ============================================================

def prefix_blocking(
    s1_df,
    s23_df,
    prefix_len: int = 6
) -> dict:

    print(
        f"Prefix-{prefix_len} blocking..."
    )

    # --------------------------------------------------------
    # Build index
    # --------------------------------------------------------

    prefix_index = defaultdict(list)

    for _, row in s23_df.iterrows():

        name = str(
            row.get(
                "name_clean",
                ""
            )
        ).strip()

        country = str(
            row.get(
                "country",
                ""
            )
        ).lower()

        if len(name) >= prefix_len:

            key = (
                name[:prefix_len],
                country
            )

            prefix_index[key].append(
                row["entity_id"]
            )

    # --------------------------------------------------------
    # Generate candidates
    # --------------------------------------------------------

    candidates = defaultdict(set)

    for _, row in s1_df.iterrows():

        name = str(
            row.get(
                "name_clean",
                ""
            )
        ).strip()

        country = str(
            row.get(
                "country",
                ""
            )
        ).lower()

        if len(name) >= prefix_len:

            key = (
                name[:prefix_len],
                country
            )

            for cand_id in prefix_index.get(
                key,
                []
            ):

                candidates[
                    row["entity_id"]
                ].add(cand_id)

    found = sum(
        1
        for v in candidates.values()
        if v
    )

    print(
        f"  Prefix blocking: "
        f"{found:,} S1 entities got candidates"
    )

    return dict(candidates)


# ============================================================
# FIRST WORD + COUNTRY BLOCKING
# ============================================================

def first_word_country_blocking(
    s1_df,
    s23_df
) -> dict:

    print(
        "First-word + country blocking..."
    )

    SKIP_WORDS = {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "for",
        "in",
        "at",
        "by",
        "new",

        "pvt",
        "ltd",
        "llc",
        "inc",
        "corp",
        "co",

        "mr",
        "mrs",
        "dr",
        "st",
    }

    def get_first_sig_word(name: str):

        tokens = str(name).split()

        for token in tokens:

            if (
                token not in SKIP_WORDS
                and len(token) >= 3
            ):

                return token

        return (
            tokens[0]
            if tokens
            else ""
        )

    # --------------------------------------------------------
    # Build index
    # --------------------------------------------------------

    fw_index = defaultdict(list)

    for _, row in s23_df.iterrows():

        fw = get_first_sig_word(
            str(
                row.get(
                    "name_clean",
                    ""
                )
            )
        )

        country = str(
            row.get(
                "country",
                ""
            )
        ).lower()

        if fw and len(fw) >= 3:

            fw_index[
                (fw, country)
            ].append(
                row["entity_id"]
            )

    # --------------------------------------------------------
    # Generate candidates
    # --------------------------------------------------------

    candidates = defaultdict(set)

    for _, row in s1_df.iterrows():

        fw = get_first_sig_word(
            str(
                row.get(
                    "name_clean",
                    ""
                )
            )
        )

        country = str(
            row.get(
                "country",
                ""
            )
        ).lower()

        if fw and len(fw) >= 3:

            for cand_id in fw_index.get(
                (fw, country),
                []
            ):

                candidates[
                    row["entity_id"]
                ].add(cand_id)

    found = sum(
        1
        for v in candidates.values()
        if v
    )

    print(
        f"  First-word blocking: "
        f"{found:,} S1 entities got candidates"
    )

    return dict(candidates)


# ============================================================
# MERGE ALL BLOCKING STRATEGIES
# ============================================================

def merge_all_blocking(
    s1_df,
    s23_df,
    faiss_cands=None,
    max_cands=None
) -> dict:

    print("\n=== MERGING ALL BLOCKING STRATEGIES ===")

    if faiss_cands is None:
        faiss_cands = {}

    # --------------------------------------------------------
    # Run all blocking strategies
    # --------------------------------------------------------

    cands_pin = pin_zip_blocking(
        s1_df,
        s23_df
    )

    cands_dba = dba_blocking(
        s1_df,
        s23_df
    )

    cands_sort = sorted_token_blocking(
        s1_df,
        s23_df
    )

    cands_pfx = prefix_blocking(
        s1_df,
        s23_df
    )

    cands_fw = first_word_country_blocking(
        s1_df,
        s23_df
    )

    # --------------------------------------------------------
    # Merge candidates
    # --------------------------------------------------------

    merged = {}

    for s1_id in tqdm(
        s1_df["entity_id"],
        desc="Merging candidates"
    ):

        combined = set()

        combined.update(
            cands_pin.get(s1_id, set())
        )

        combined.update(
            cands_dba.get(s1_id, set())
        )

        combined.update(
            faiss_cands.get(s1_id, [])
        )

        combined.update(
            cands_sort.get(s1_id, set())
        )

        combined.update(
            cands_pfx.get(s1_id, set())
        )

        combined.update(
            cands_fw.get(s1_id, set())
        )

        # ----------------------------------------------------
        # IMPORTANT:
        # For this experiment, DO NOT CAP candidates.
        # We first want to measure raw blocking recall.
        # ----------------------------------------------------

        if max_cands is not None and len(combined) > max_cands:
            combined = set(
                list(combined)[:max_cands]
            )

        merged[s1_id] = list(combined)

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    all_counts = [
        len(v)
        for v in merged.values()
    ]

    print("\nBlocking stats:")

    print(
        f"  Avg candidates per S1: "
        f"{np.mean(all_counts):.1f}"
    )

    print(
        f"  Median candidates per S1: "
        f"{np.median(all_counts):.1f}"
    )

    print(
        f"  Max candidates: "
        f"{max(all_counts):,}"
    )

    print(
        f"  Total pairs: "
        f"{sum(all_counts):,}"
    )

    print(
        f"  S1 with 0 candidates: "
        f"{sum(1 for c in all_counts if c == 0):,}"
    )

    return merged