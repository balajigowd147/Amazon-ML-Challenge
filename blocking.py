import numpy as np
import pandas as pd

from tqdm import tqdm

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# TF-IDF BLOCKING
# ============================================================

def tfidf_blocking(
    s1,
    s2,
    s3,
    top_k=30,
    batch_size=100,
    similarity_threshold=0.10
):

    print("\nRunning TF-IDF blocking...")

    # Combine S2 and S3
    s23 = pd.concat(
        [s2, s3],
        ignore_index=True
    )

    # Character TF-IDF
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=1,
        max_features=50000
    )

    print("Fitting TF-IDF...")

    all_names = (
        list(s1["name_clean"])
        + list(s23["name_clean"])
    )

    vectorizer.fit(all_names)

    print("Transforming names...")

    s1_vectors = vectorizer.transform(
        s1["name_clean"]
    )

    s23_vectors = vectorizer.transform(
        s23["name_clean"]
    )

    candidates = {}

    print("Searching candidates...")

    for start in tqdm(
        range(0, len(s1), batch_size),
        desc="TF-IDF blocking"
    ):

        end = min(
            start + batch_size,
            len(s1)
        )

        batch = s1_vectors[start:end]

        # Similarity between batch and S23
        similarities = cosine_similarity(
            batch,
            s23_vectors
        )

        for local_index, sim_row in enumerate(
            similarities
        ):

            global_index = start + local_index

            s1_id = s1.iloc[
                global_index
            ]["entity_id"]

            # Get top K indices
            top_indices = np.argpartition(
                sim_row,
                -min(top_k, len(sim_row))
            )[-min(top_k, len(sim_row)):]

            # Sort top indices by similarity
            top_indices = top_indices[
                np.argsort(
                    sim_row[top_indices]
                )[::-1]
            ]

            candidate_ids = []

            for idx in top_indices:

                score = sim_row[idx]

                if score >= similarity_threshold:

                    candidate_ids.append(
                        s23.iloc[idx]["entity_id"]
                    )

            candidates[s1_id] = candidate_ids

    return candidates


# ============================================================
# CHARACTER N-GRAM BLOCKING
# ============================================================

def get_ngrams(text, n=3):

    if not text:
        return set()

    text = text.replace(" ", "_")

    if len(text) < n:
        return {text}

    return {
        text[i:i+n]
        for i in range(len(text) - n + 1)
    }


def ngram_blocking(
    s1,
    s2,
    s3,
    n=3,
    top_k=20
):

    print("\nRunning N-gram blocking...")

    s23 = pd.concat(
        [s2, s3],
        ignore_index=True
    )

    # --------------------------------------------------------
    # Build inverted index
    # --------------------------------------------------------

    inverted_index = {}

    for _, row in tqdm(
        s23.iterrows(),
        total=len(s23),
        desc="Building N-gram index"
    ):

        entity_id = row["entity_id"]

        ngrams = get_ngrams(
            row["name_clean"],
            n
        )

        for ng in ngrams:

            if ng not in inverted_index:
                inverted_index[ng] = []

            inverted_index[ng].append(
                entity_id
            )

    # --------------------------------------------------------
    # Search candidates
    # --------------------------------------------------------

    candidates = {}

    for _, row in tqdm(
        s1.iterrows(),
        total=len(s1),
        desc="N-gram blocking"
    ):

        s1_id = row["entity_id"]

        s1_ngrams = get_ngrams(
            row["name_clean"],
            n
        )

        counter = {}

        for ng in s1_ngrams:

            for candidate_id in inverted_index.get(
                ng,
                []
            ):

                counter[candidate_id] = (
                    counter.get(candidate_id, 0)
                    + 1
                )

        sorted_candidates = sorted(
            counter.items(),
            key=lambda x: x[1],
            reverse=True
        )

        candidates[s1_id] = [
            candidate_id
            for candidate_id, _ in
            sorted_candidates[:top_k]
        ]

    return candidates


# ============================================================
# MERGE BLOCKING RESULTS
# ============================================================

def merge_candidates(*candidate_dicts):

    merged = {}

    all_s1_ids = set()

    for candidate_dict in candidate_dicts:
        all_s1_ids.update(
            candidate_dict.keys()
        )

    for s1_id in all_s1_ids:

        candidate_set = set()

        for candidate_dict in candidate_dicts:

            candidate_set.update(
                candidate_dict.get(
                    s1_id,
                    []
                )
            )

        merged[s1_id] = list(
            candidate_set
        )

    average_candidates = np.mean([
        len(values)
        for values in merged.values()
    ])

    print(
        f"\nAverage candidates per S1: "
        f"{average_candidates:.2f}"
    )

    return merged


# ============================================================
# COUNTRY FILTER
# ============================================================

def country_filter(
    s1,
    s2,
    s3,
    candidates
):

    print("\nApplying country filter...")

    s23 = pd.concat(
        [s2, s3],
        ignore_index=True
    )

    candidate_country = dict(
        zip(
            s23["entity_id"],
            s23["country_clean"]
        )
    )

    s1_country = dict(
        zip(
            s1["entity_id"],
            s1["country_clean"]
        )
    )

    filtered = {}

    for s1_id, candidate_ids in candidates.items():

        country1 = s1_country.get(
            s1_id,
            ""
        )

        kept = []

        for candidate_id in candidate_ids:

            country2 = candidate_country.get(
                candidate_id,
                ""
            )

            # Same country OR unknown country
            if (
                country1 == country2
                or country1 == ""
                or country2 == ""
            ):
                kept.append(candidate_id)

        filtered[s1_id] = kept

    return filtered
 
 
def exact_name_blocking(s1, s2, s3):
    """
    Find candidates whose normalized business name
    exactly matches the S1 normalized business name.
    """

    s23 = pd.concat([s2, s3], ignore_index=True)

    # name_clean -> list of entity_ids
    name_index = {}

    for _, row in s23.iterrows():
        name = row["name_clean"]

        if not name:
            continue

        name_index.setdefault(name, []).append(row["entity_id"])

    candidates = {}

    for _, row in s1.iterrows():
        s1_id = row["entity_id"]
        name = row["name_clean"]

        if name:
            candidates[s1_id] = name_index.get(name, [])
        else:
            candidates[s1_id] = []

    return candidates

# ============================================================
# FAST EXACT BLOCKING FOR FIRST SUBMISSION
# ============================================================

def fast_exact_blocking(s1, s2, s3):
    """
    Memory-safe candidate generation for the first submission.

    Uses:
        1. exact normalized business name
        2. same country

    No TF-IDF.
    No N-gram index.
    """

    print("\nRunning FAST EXACT blocking...")

    s23 = pd.concat(
        [s2, s3],
        ignore_index=True
    )

    # --------------------------------------------------------
    # Build lookup:
    #
    # (name_clean, country_clean)
    #             ->
    # list of entity IDs
    # --------------------------------------------------------

    lookup = {}

    for row in s23[
        [
            "name_clean",
            "country_clean",
            "entity_id"
        ]
    ].itertuples(index=False):

        name = row.name_clean
        country = row.country_clean
        entity_id = row.entity_id

        if not name:
            continue

        key = (
            name,
            country
        )

        if key not in lookup:
            lookup[key] = []

        lookup[key].append(
            entity_id
        )

    print(
        f"Exact blocking index: "
        f"{len(lookup):,} unique name-country keys"
    )

    # --------------------------------------------------------
    # Query S1
    # --------------------------------------------------------

    candidates = {}

    for row in s1[
        [
            "entity_id",
            "name_clean",
            "country_clean"
        ]
    ].itertuples(index=False):

        s1_id = row.entity_id
        name = row.name_clean
        country = row.country_clean

        if not name:
            candidates[s1_id] = []
            continue

        key = (
            name,
            country
        )

        candidates[s1_id] = lookup.get(
            key,
            []
        )

    average_candidates = np.mean([
        len(x)
        for x in candidates.values()
    ])

    print(
        f"Average candidates per S1: "
        f"{average_candidates:.2f}"
    )

    print("Fast exact blocking complete.")

    return candidates