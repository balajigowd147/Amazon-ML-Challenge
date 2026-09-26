import pandas as pd
import re
import unicodedata

import pandas as pd

s1 = pd.read_csv(
    "train_source1.tsv",
    sep="\t"
)

s2 = pd.read_csv(
    "train_source2.tsv",
    sep="\t"
)

s3 = pd.read_csv(
    "train_source3.tsv",
    sep="\t"
)

ground_truth = pd.read_csv(
    "train_ground_truth.tsv",
    sep="\t"
)

# ============================================================
# 1. BASIC TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    # Handle missing values
    if pd.isna(text):
        return ""

    text = str(text)

    # Unicode normalization
    # Keeps multilingual characters intact
    text = unicodedata.normalize("NFKC", text)

    # Lowercase
    text = text.lower()

    # Replace punctuation/symbols with spaces
    # \w keeps Unicode letters/numbers
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# 2. BUSINESS ABBREVIATION EXPANSION
# ============================================================

ABBREVIATIONS = {
    "pvt": "private",
    "ltd": "limited",
    "inc": "incorporated",
    "corp": "corporation",
    "co": "company",
    "llc": "limited liability company",
    "llp": "limited liability partnership",
    "pllc": "professional limited liability company"
}


def expand_abbreviations(text):

    words = text.split()

    expanded_words = []

    for word in words:

        if word in ABBREVIATIONS:
            expanded_words.append(ABBREVIATIONS[word])
        else:
            expanded_words.append(word)

    return " ".join(expanded_words)


# ============================================================
# 3. COMPLETE BUSINESS NAME NORMALIZATION
# ============================================================

def normalize_business_name(text):

    # Basic normalization
    text = normalize_text(text)

    # Expand known business abbreviations
    text = expand_abbreviations(text)

    return text


# ============================================================
# 4. ADDRESS NORMALIZATION
# ============================================================

def normalize_address(text):

    # For addresses we currently only perform
    # basic normalization.
    #
    # We DO NOT expand business abbreviations here.

    return normalize_text(text)


# ============================================================
# 5. APPLY TO DATASETS
# ============================================================

s1["name_clean"] = s1["business_name"].apply(normalize_business_name)
s1["address_clean"] = s1["business_address"].apply(normalize_address)

s2["name_clean"] = s2["business_name"].apply(normalize_business_name)
s2["address_clean"] = s2["business_address"].apply(normalize_address)

s3["name_clean"] = s3["business_name"].apply(normalize_business_name)
s3["address_clean"] = s3["business_address"].apply(normalize_address)


# ============================================================
# 6. CHECK THE RESULTS
# ============================================================

print("\nS1:")
print(s1[["business_name", "name_clean",
           "business_address", "address_clean"]].head(10))

print("\nS2:")
print(s2[["business_name", "name_clean",
           "business_address", "address_clean"]].head(10))

print("\nS3:")
print(s3[["business_name", "name_clean",
           "business_address", "address_clean"]].head(10))