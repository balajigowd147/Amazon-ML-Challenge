"""Unit tests for text, address, and multilingual normalization."""

from __future__ import annotations

import pandas as pd

from src.data_cleaner import clean_address, clean_business_name, preprocess_dataframe


def test_legal_suffix_normalization():
    assert clean_business_name("Acme Private Limited")["name_clean"] == "acme pvt ltd"
    assert clean_business_name("Beta Incorporated")["name_clean"] == "beta inc"
    assert clean_business_name("Gamma Limited Liability Company")["name_clean"] == "gamma llc"


def test_dba_and_url_extraction():
    dba_res = clean_business_name("Holdings Corp dba Alpha Logistics Inc")
    assert dba_res["name_clean"] == "holdings corp"
    assert dba_res["name_dba"] == "alpha logistics inc"

    url_res = clean_business_name("https://www.wilfordhancock.com")
    assert url_res["name_clean"] == "wilfordhancock"


def test_multilingual_and_accent_normalization():
    hindi_res = clean_business_name("राम मार्केटिंग")
    assert hindi_res["name_script"] == "devanagari"
    assert hindi_res["name_clean"].isascii()
    assert "marketim" in hindi_res["name_clean"]

    french_res = clean_business_name("Société Générale Café")
    assert french_res["name_clean"] == "societe generale cafe"


def test_empty_and_nan_safety():
    for val in [None, "", "   ", float("nan")]:
        res = clean_business_name(val)
        assert res["name_clean"] == ""
        assert res["name_dba"] == ""
        addr_res = clean_address(val)
        assert addr_res["addr_clean"] == ""
        assert addr_res["pin_zip"] == ""


def test_address_cleaning_and_pin_zip():
    us_addr = clean_address("123 Main St, Austin, TX 78701")
    assert "street" in us_addr["addr_clean"]
    assert us_addr["pin_zip"] == "78701"
    assert us_addr["street_number"] == "123"

    in_addr = clean_address("42 Nr MG Rd, Bengaluru 560001")
    assert "near" in in_addr["addr_clean"]
    assert "road" in in_addr["addr_clean"]
    assert in_addr["pin_zip"] == "560001"


def test_preprocess_dataframe_preserves_index():
    df = pd.DataFrame(
        {
            "entity_id": ["S1-10", "S1-20"],
            "business_name": ["Apex Pvt Ltd", "Summit LLC"],
            "business_address": ["10 Oak Rd, 78701", "20 MG Rd, 560001"],
            "country": ["US", "India"],
        },
        index=[5, 9],
    )
    out = preprocess_dataframe(df, source_label="TEST")
    assert list(out.index) == [5, 9]
    assert out.loc[5, "country_clean"] == "us"
    assert out.loc[9, "country_clean"] == "india"
    assert isinstance(out.loc[5, "name_tokens"], set)
