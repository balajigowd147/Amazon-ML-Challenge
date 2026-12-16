"""Unit tests for blocking invariants, country_clean handling, and sparse TF-IDF."""

from __future__ import annotations

import ast
import pathlib

import pandas as pd

from src.blocking_smart import (
    dba_blocking,
    first_word_country_blocking,
    merge_all_blocking,
    pin_zip_blocking,
    prefix_blocking,
    sorted_token_blocking,
)
from src.data_cleaner import preprocess_dataframe
from src.sparse_blocking import sparse_tfidf_blocking


def test_no_iterrows_in_blocking_smart():
    src = pathlib.Path("src/blocking_smart.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    iterrows_calls = [
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "iterrows"
    ]
    assert iterrows_calls == []


def test_prefix_and_first_word_use_country_clean_with_empty_fallback():
    s1 = preprocess_dataframe(
        pd.DataFrame([
            {"entity_id": "S1-1", "business_name": "Meridian Systems", "business_address": "", "country": "US"},
            {"entity_id": "S1-2", "business_name": "Kaveri Foods", "business_address": "", "country": ""},
        ]),
        source_label="S1",
    )
    # Intentionally corrupt raw 'country' to ensure 'country_clean' is authoritative.
    s1["country"] = "wrong_raw"

    s23 = preprocess_dataframe(
        pd.DataFrame([
            {"entity_id": "S2-1", "business_name": "Meridian Solutions", "business_address": "", "country": ""},
            {"entity_id": "S2-2", "business_name": "Meridian Solutions", "business_address": "", "country": "India"},
            {"entity_id": "S3-1", "business_name": "Kaveri Traders", "business_address": "", "country": "India"},
        ]),
        source_label="S23",
    )
    s23["country"] = "wrong_raw"

    pfx = prefix_blocking(s1, s23, prefix_len=6)
    assert "S2-1" in pfx.get("S1-1", [])
    assert "S2-2" not in pfx.get("S1-1", [])
    assert "S3-1" in pfx.get("S1-2", [])

    fw = first_word_country_blocking(s1, s23)
    assert "S2-1" in fw.get("S1-1", [])
    assert "S2-2" not in fw.get("S1-1", [])
    assert "S3-1" in fw.get("S1-2", [])


def test_pin_dba_sorted_token_and_sparse_blocking():
    s1 = preprocess_dataframe(
        pd.DataFrame([
            {"entity_id": "S1-1", "business_name": "Alpha Beta Technologies", "business_address": "10 Main St 78701", "country": "US"},
            {"entity_id": "S1-2", "business_name": "Vanguard Logistics", "business_address": "5 Oak Rd 98101", "country": "US"},
        ]),
        source_label="S1",
    )
    s23 = preprocess_dataframe(
        pd.DataFrame([
            {"entity_id": "S2-1", "business_name": "Technologies Alpha Beta", "business_address": "10 Main Street 78701", "country": "US"},
            {"entity_id": "S2-2", "business_name": "Parent Co dba Vanguard Logistics", "business_address": "", "country": "US"},
            {"entity_id": "S3-1", "business_name": "Alpha Beta Technoligies", "business_address": "78701", "country": "US"},
        ]),
        source_label="S23",
    )

    assert "S2-1" in pin_zip_blocking(s1, s23).get("S1-1", [])
    assert "S2-2" in dba_blocking(s1, s23).get("S1-2", [])
    assert "S2-1" in sorted_token_blocking(s1, s23).get("S1-1", [])

    sparse = sparse_tfidf_blocking(s1, s23, top_k=15, similarity_threshold=0.2)
    assert "S3-1" in sparse["S1-1"]
    assert all(len(v) <= 15 for v in sparse.values())


def test_merge_all_blocking_caps_and_ranks_by_hit_count():
    s1 = preprocess_dataframe(
        pd.DataFrame([
            {"entity_id": "S1-1", "business_name": "Horizon Analytics Systems", "business_address": "10 Main St 78701", "country": "US"},
        ]),
        source_label="S1",
    )
    # Create 40 candidates sharing prefix "horizo" + country "US", plus 1 multi-strategy exact+pin+sorted+prefix+sparse match.
    s23_rows = [
        {"entity_id": "S2-BEST", "business_name": "Horizon Analytics Systems", "business_address": "10 Main St 78701", "country": "US"},
    ]
    for i in range(40):
        s23_rows.append({
            "entity_id": f"S3-{i:03d}",
            "business_name": f"Horizon ZZZ{i:03d} Venture",
            "business_address": "",
            "country": "US",
        })
    s23 = preprocess_dataframe(pd.DataFrame(s23_rows), source_label="S23")

    sparse = sparse_tfidf_blocking(s1, s23, top_k=15)
    merged = merge_all_blocking(s1, s23, faiss_cands=sparse, max_cands=30, verbose=False)

    cands = merged["S1-1"]
    assert len(cands) == 30
    assert len(set(cands)) == 30
    assert cands[0] == "S2-BEST"
