# data_cleaner.py

import re
import unicodedata
import pandas as pd

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate


# ============================================================
# SCRIPT DETECTION
# ============================================================

def detect_script(text: str) -> str:
    """Detect dominant script in text."""

    if not text or pd.isna(text):
        return "unknown"

    text = str(text)

    counts = {
        "devanagari": sum(1 for c in text if "\u0900" <= c <= "\u097F"),
        "telugu": sum(1 for c in text if "\u0C00" <= c <= "\u0C7F"),
        "tamil": sum(1 for c in text if "\u0B80" <= c <= "\u0BFF"),
        "kannada": sum(1 for c in text if "\u0C80" <= c <= "\u0CFF"),
        "latin": sum(
            1 for c in text
            if c.isascii() and c.isalpha()
        ),
    }

    total = max(sum(counts.values()), 1)

    dominant = max(counts, key=counts.get)

    if counts[dominant] / total < 0.2:
        return "unknown"

    return dominant


# ============================================================
# TRANSLITERATION
# ============================================================

def transliterate_to_latin(text: str, script: str) -> str:
    """
    Convert Indian script to Latin.

    Example:
        राम मार्केटिंग
        ->
        rama marketing
    """

    if not text or script in ("latin", "unknown"):
        return text

    script_map = {
        "devanagari": sanscript.DEVANAGARI,
        "telugu": sanscript.TELUGU,
        "tamil": sanscript.TAMIL,
        "kannada": sanscript.KANNADA,
    }

    try:

        if script in script_map:

            result = transliterate(
                text,
                script_map[script],
                sanscript.IAST
            )

            # Remove diacritics
            result = unicodedata.normalize("NFD", result)

            result = "".join(
                c
                for c in result
                if unicodedata.category(c) != "Mn"
            )

            return result.lower().strip()

    except Exception:
        pass

    return text


# ============================================================
# LEGAL SUFFIX NORMALIZATION
# ============================================================

LEGAL_SUFFIXES = {

    r"\bprivate limited\b": "pvt ltd",
    r"\bprivate ltd\b": "pvt ltd",
    r"\bpvt\. ltd\b": "pvt ltd",
    r"\bpvt limited\b": "pvt ltd",

    r"\bp\.?\s*ltd\b": "pvt ltd",

    r"\bcorporation\b": "corp",
    r"\bincorporated\b": "inc",

    r"\blimited liability company\b": "llc",
    r"\blimited liability partnership\b": "llp",

    r"\blimited\b": "ltd",
    r"\bcompany\b": "co",

    r"\bbrothers\b": "bros",
    r"\binternational\b": "intl",
    r"\bassociates\b": "assoc",

    r"\benterprises\b": "ent",
    r"\bindustries\b": "ind",
    r"\bservices\b": "svcs",
    r"\bmanufacturing\b": "mfg",

    r"\btraders\b": "traders",

    # Common Hindi business words
    r"\bprakashan\b": "pub",
    r"\budhyog\b": "ind",
    r"\bvyapar\b": "trade",
}


NAME_ABBREVIATIONS = {
    r"&": "and",
    r"\+": "and",
    r"@": "at",
}


# ============================================================
# DBA EXTRACTION
# ============================================================

def extract_dba(name: str):
    """
    Split DBA / AKA names.

    Example:
        Ectolumdrex dba X+ Madison Inc

    Returns:
        primary_name = Ectolumdrex
        dba_name = X+ Madison Inc
    """

    if not name:
        return name, None

    dba_pattern = re.compile(
        r"\b(dba|d/b/a|doing business as|t/a|trading as|aka)\b",
        re.IGNORECASE
    )

    match = dba_pattern.search(name)

    if match:

        primary = name[:match.start()].strip()

        dba = name[match.end():].strip()

        return primary, dba

    return name, None


# ============================================================
# URL EXTRACTION
# ============================================================

def extract_url_domain(name: str) -> str:
    """
    Extract domain name from URL-like business names.

    Example:
        wilfordhancock.com
        ->
        wilfordhancock

        www.shivshakti.com
        ->
        shivshakti
    """

    # Remove markdown link syntax
    name = re.sub(
        r"\[([^\]]+)\]\([^\)]+\)",
        r"\1",
        name
    )

    url_pattern = re.compile(
        r"(?:https?://)?(?:www\.)?"
        r"([a-zA-Z0-9\-]+)"
        r"\."
        r"(?:com|org|net|in|co\.in|io|biz)\b",
        re.IGNORECASE
    )

    match = url_pattern.search(name)

    if match:
        return match.group(1)

    return name


# ============================================================
# BUSINESS NAME CLEANING
# ============================================================

def clean_business_name(raw_name: str) -> dict:
    """
    Full business-name cleaning pipeline.

    Returns multiple representations.
    """

    if pd.isna(raw_name) or str(raw_name).strip() == "":
        return {
            "name_clean": "",
            "name_latin": "",
            "name_normalized": "",
            "name_dba": "",
            "name_script": "unknown",
            "name_tokens": "",
            "name_sorted_tokens": "",
        }

    name = str(raw_name).strip()

    # --------------------------------------------------------
    # 1. Remove markdown links
    # --------------------------------------------------------

    name = re.sub(
        r"\[([^\]]+)\]\([^\)]+\)",
        r"\1",
        name
    )

    # --------------------------------------------------------
    # 2. Remove leading/trailing junk
    # --------------------------------------------------------

    name = re.sub(
        r"^[\-\.\|\[\]\s]+",
        "",
        name
    )

    name = re.sub(
        r"[\-\.\|\[\]\s]+$",
        "",
        name
    )

    # --------------------------------------------------------
    # 3. Detect URL
    # --------------------------------------------------------

    is_url = bool(
        re.search(
            r"\.(com|org|net|in|co\.in|io|biz)\b",
            name,
            re.IGNORECASE
        )
    )

    if is_url:
        name = extract_url_domain(name)

    # --------------------------------------------------------
    # 4. Extract DBA
    # --------------------------------------------------------

    primary_name, dba_name = extract_dba(name)

    name = primary_name

    # --------------------------------------------------------
    # 5. Detect script
    # --------------------------------------------------------

    script = detect_script(name)

    # --------------------------------------------------------
    # 6. Transliterate Indian script
    # --------------------------------------------------------

    if script not in ("latin", "unknown"):

        name_latin = transliterate_to_latin(
            name,
            script
        )

    else:

        name_latin = name

    # --------------------------------------------------------
    # 7. Handle mixed scripts
    # --------------------------------------------------------

    if script == "unknown":

        latin_part = re.sub(
            r"[^\x00-\x7F]+",
            " ",
            name
        ).strip()

        indian_part = re.sub(
            r"[\x00-\x7F]+",
            " ",
            name
        ).strip()

        if indian_part:

            translit = transliterate_to_latin(
                indian_part,
                "devanagari"
            )

            name_latin = (
                latin_part + " " + translit
            ).strip()

        else:

            name_latin = latin_part

    # --------------------------------------------------------
    # 8. Remove accents
    # --------------------------------------------------------

    name_latin = unicodedata.normalize(
        "NFD",
        name_latin
    )

    name_latin = "".join(
        c
        for c in name_latin
        if unicodedata.category(c) != "Mn"
    )

    # --------------------------------------------------------
    # 9. Lowercase + legal suffix normalization
    # --------------------------------------------------------

    name_lower = name_latin.lower()

    for pattern, replacement in LEGAL_SUFFIXES.items():

        name_lower = re.sub(
            pattern,
            replacement,
            name_lower
        )

    # --------------------------------------------------------
    # 10. Replace symbols
    # --------------------------------------------------------

    for pattern, replacement in NAME_ABBREVIATIONS.items():

        name_lower = re.sub(
            pattern,
            replacement,
            name_lower
        )

    # --------------------------------------------------------
    # 11. Remove punctuation
    # --------------------------------------------------------

    name_clean = re.sub(
        r"[^\w\s]",
        " ",
        name_lower
    )

    name_clean = re.sub(
        r"\s+",
        " ",
        name_clean
    ).strip()

    # --------------------------------------------------------
    # 12. Token representations
    # --------------------------------------------------------

    tokens = name_clean.split()

    tokens_sorted = sorted(tokens)

    # --------------------------------------------------------
    # 13. Clean DBA
    # --------------------------------------------------------

    dba_clean = ""

    if dba_name:

        dba_lower = dba_name.lower()

        dba_lower = re.sub(
            r"[^\w\s]",
            " ",
            dba_lower
        )

        dba_clean = re.sub(
            r"\s+",
            " ",
            dba_lower
        ).strip()

    # --------------------------------------------------------
    # Return all representations
    # --------------------------------------------------------

    return {

        "name_clean": name_clean,

        "name_latin": name_latin.lower(),

        "name_normalized": " ".join(tokens),

        "name_dba": dba_clean,

        "name_script": script,

        "name_tokens": " ".join(tokens),

        "name_sorted_tokens": " ".join(tokens_sorted),
    }


# ============================================================
# ADDRESS ABBREVIATIONS
# ============================================================

ADDRESS_ABBREVS = {

    r"\brd\b": "road",
    r"\bst\b": "street",

    r"\bave\b": "avenue",
    r"\bavl\b": "avenue",

    r"\bblvd\b": "boulevard",
    r"\bdr\b": "drive",

    r"\bln\b": "lane",
    r"\bct\b": "court",

    r"\bpl\b": "place",
    r"\bsq\b": "square",

    r"\bnr\b": "near",
    r"\bopp\b": "opposite",

    r"\bph\b": "phase",
    r"\bsec\b": "sector",

    r"\bdist\b": "district",
    r"\btal\b": "taluka",
    r"\bteh\b": "tehsil",

    r"\bnorth\b": "n",
    r"\bsouth\b": "s",
    r"\beast\b": "e",
    r"\bwest\b": "w",
}


# ============================================================
# PIN / ZIP EXTRACTION
# ============================================================

def extract_pin_zip(address: str):

    if not address:
        return None

    address = str(address)

    # US ZIP
    zip_match = re.search(
        r"\b(\d{5})(?:-\d{4})?\b",
        address
    )

    # India PIN
    pin_match = re.search(
        r"\b(\d{6})\b",
        address
    )

    if pin_match:
        return pin_match.group(1)

    if zip_match:
        return zip_match.group(1)

    return None


# ============================================================
# STREET NUMBER
# ============================================================

def extract_street_number(address: str):

    if not address:
        return ""

    match = re.search(
        r"\b(\d+[A-Za-z]?)\b",
        str(address)
    )

    return match.group(1) if match else ""


# ============================================================
# ADDRESS CLEANING
# ============================================================

def clean_address(raw_address: str) -> dict:

    if (
        pd.isna(raw_address)
        or str(raw_address).strip() == ""
    ):
        return {
            "addr_clean": "",
            "addr_tokens": "",
            "addr_sorted": "",
            "pin_zip": "",
            "street_number": "",
        }

    addr = str(raw_address).strip().lower()

    # --------------------------------------------------------
    # Remove URLs
    # --------------------------------------------------------

    addr = re.sub(
        r"http\S+|www\.\S+",
        "",
        addr
    )

    # --------------------------------------------------------
    # Extract geographic information BEFORE cleaning
    # --------------------------------------------------------

    pin_zip = extract_pin_zip(addr)

    street_num = extract_street_number(addr)

    # --------------------------------------------------------
    # Expand address abbreviations
    # --------------------------------------------------------

    for pattern, replacement in ADDRESS_ABBREVS.items():

        addr = re.sub(
            pattern,
            replacement,
            addr
        )

    # --------------------------------------------------------
    # Remove punctuation
    # --------------------------------------------------------

    addr = re.sub(
        r"[^\w\s]",
        " ",
        addr
    )

    addr = re.sub(
        r"\s+",
        " ",
        addr
    ).strip()

    # --------------------------------------------------------
    # Tokens
    # --------------------------------------------------------

    tokens = addr.split()

    tokens_sorted = sorted(tokens)

    return {

        "addr_clean": addr,

        "addr_tokens": " ".join(tokens),

        "addr_sorted": " ".join(tokens_sorted),

        "pin_zip": pin_zip or "",

        "street_number": street_num or "",
    }


# ============================================================
# DATAFRAME PREPROCESSING
# ============================================================

# ============================================================
# DATAFRAME PREPROCESSING
# ============================================================

def preprocess_dataframe(
    df: pd.DataFrame,
    source_label: str
) -> pd.DataFrame:

    print(
        f"\nPreprocessing {source_label} "
        f"({len(df):,} rows)..."
    )

    df = df.copy()

    # ========================================================
    # 1. CLEAN BUSINESS NAMES
    # ========================================================

    name_results = df["business_name"].apply(
        clean_business_name
    )

    # IMPORTANT:
    # Preserve the original dataframe index.
    # Without this, pd.concat() can misalign rows and create NaN.
    name_df = pd.DataFrame(
        list(name_results),
        index=df.index
    )

    # Make sure name_clean is always a string
    if "name_clean" in name_df.columns:
        name_df["name_clean"] = (
            name_df["name_clean"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    # Make sure DBA is always a string
    if "name_dba" in name_df.columns:
        name_df["name_dba"] = (
            name_df["name_dba"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    # ========================================================
    # 2. CLEAN ADDRESSES
    # ========================================================

    addr_results = df["business_address"].apply(
        clean_address
    )

    # IMPORTANT:
    # Preserve the original dataframe index here too.
    addr_df = pd.DataFrame(
        list(addr_results),
        index=df.index
    )

    # Make address fields safe
    for col in [
        "addr_clean",
        "addr_tokens",
        "addr_sorted",
        "pin_zip",
        "street_number"
    ]:

        if col in addr_df.columns:

            addr_df[col] = (
                addr_df[col]
                .fillna("")
                .astype(str)
                .str.strip()
            )

    # ========================================================
    # 3. MERGE CLEANED COLUMNS
    # ========================================================

    df = pd.concat(
        [
            df,
            name_df,
            addr_df
        ],
        axis=1
    )

    # ========================================================
    # 4. COUNTRY CLEANING
    # ========================================================

    df["country_clean"] = (
        df["country"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    # ========================================================
    # 5. COMBINED REPRESENTATION
    # ========================================================

    # New representation from data_cleaner
    df["combined_text"] = (
        df["name_clean"].fillna("")
        + " "
        + df["name_dba"].fillna("")
        + " "
        + df["addr_clean"].fillna("")
        + " "
        + df["country_clean"]
    )

    # Compatibility with existing blocking.py/features.py
    df["combined"] = (
        df["name_clean"].fillna("")
        + " "
        + df["addr_clean"].fillna("")
        + " "
        + df["country_clean"]
    )

    # ========================================================
    # 6. NAME TOKENS
    # ========================================================

    # Existing features.py expects a SET here
    # for Jaccard similarity.
    df["name_tokens"] = df["name_clean"].apply(
        lambda x: (
            set(str(x).split())
            if pd.notna(x) and str(x).strip()
            else set()
        )
    )

    # ========================================================
    # 7. ADDRESS TOKENS
    # ========================================================

    # Keep address tokens as a SET as well.
    df["addr_tokens"] = df["addr_clean"].apply(
        lambda x: (
            set(str(x).split())
            if pd.notna(x) and str(x).strip()
            else set()
        )
    )

    # ========================================================
    # 8. FINAL NaN PROTECTION
    # ========================================================

    string_columns = [
        "name_clean",
        "name_latin",
        "name_normalized",
        "name_dba",
        "name_script",
        "addr_clean",
        "addr_sorted",
        "pin_zip",
        "street_number",
        "country_clean",
        "combined",
        "combined_text"
    ]

    for col in string_columns:

        if col in df.columns:

            df[col] = (
                df[col]
                .fillna("")
                .astype(str)
                .str.strip()
            )

    # ========================================================
    # 9. DIAGNOSTICS
    # ========================================================

    print(
        f"  Scripts found: "
        f"{df['name_script'].value_counts().to_dict()}"
    )

    # Correct DBA count:
    # empty/NaN values must NOT be counted as DBA names.
    dba_count = (
        df["name_dba"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .sum()
    )

    print(
        f"  DBA names: {dba_count:,}"
    )

    # Check empty names
    empty_names = (
        df["name_clean"]
        .fillna("")
        .str.strip()
        .eq("")
        .sum()
    )

    print(
        f"  Empty cleaned names: "
        f"{empty_names:,}"
    )

    # Check empty addresses
    empty_addresses = (
        df["addr_clean"]
        .fillna("")
        .str.strip()
        .eq("")
        .sum()
    )

    print(
        f"  Empty cleaned addresses: "
        f"{empty_addresses:,}"
    )

    return df