import pandas as pd
import numpy as np

from data_cleaner import preprocess_dataframe
from blocking_smart import merge_all_blocking


# ============================================================
# CONFIG
# ============================================================

S1_SAMPLE_SIZE = 10_000
S2_SAMPLE_SIZE = 30_000
S3_SAMPLE_SIZE = 30_000

RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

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

gt = pd.read_csv(
    "train_ground_truth.tsv",
    sep="\t"
)

print(f"S1: {len(s1):,}")
print(f"S2: {len(s2):,}")
print(f"S3: {len(s3):,}")
print(f"GT: {len(gt):,}")


# ============================================================
# NORMALIZE ID TYPES
# ============================================================

s1["entity_id"] = s1["entity_id"].astype(str)
s2["entity_id"] = s2["entity_id"].astype(str)
s3["entity_id"] = s3["entity_id"].astype(str)

gt["source1_entity_id"] = (
    gt["source1_entity_id"]
    .astype(str)
)


# ============================================================
# SAMPLE S1
# ============================================================

print("\n" + "=" * 70)
print("CREATING SAMPLE")
print("=" * 70)

s1_sample = s1.sample(
    n=S1_SAMPLE_SIZE,
    random_state=RANDOM_STATE
).copy()

sample_s1_ids = set(
    s1_sample["entity_id"]
)

print(
    f"S1 sample: {len(s1_sample):,}"
)


# ============================================================
# GET TRUE MATCHES FOR S1 SAMPLE
# ============================================================

sample_gt = gt[
    gt["source1_entity_id"].isin(
        sample_s1_ids
    )
].copy()


true_s2_ids = set()
true_s3_ids = set()


for _, row in sample_gt.iterrows():

    value = row["matched_entity_ids"]

    if pd.isna(value):
        continue

    value = str(value).strip()

    if not value:
        continue

    for entity_id in value.split(","):

        entity_id = entity_id.strip()

        if not entity_id:
            continue

        if entity_id.startswith("S2"):
            true_s2_ids.add(entity_id)

        elif entity_id.startswith("S3"):
            true_s3_ids.add(entity_id)


print(
    f"True S2 matches: {len(true_s2_ids):,}"
)

print(
    f"True S3 matches: {len(true_s3_ids):,}"
)


# ============================================================
# SAMPLE S2 / S3
# ============================================================

s2_sample = s2.sample(
    n=min(S2_SAMPLE_SIZE, len(s2)),
    random_state=RANDOM_STATE
).copy()

s3_sample = s3.sample(
    n=min(S3_SAMPLE_SIZE, len(s3)),
    random_state=RANDOM_STATE
).copy()


# ============================================================
# ADD ALL TRUE MATCHES
# ============================================================

s2_true_rows = s2[
    s2["entity_id"].isin(true_s2_ids)
].copy()

s3_true_rows = s3[
    s3["entity_id"].isin(true_s3_ids)
].copy()


s2_sample = pd.concat(
    [
        s2_sample,
        s2_true_rows
    ],
    ignore_index=True
).drop_duplicates(
    subset=["entity_id"]
)

s3_sample = pd.concat(
    [
        s3_sample,
        s3_true_rows
    ],
    ignore_index=True
).drop_duplicates(
    subset=["entity_id"]
)


print(
    f"S2 experiment set: {len(s2_sample):,}"
)

print(
    f"S3 experiment set: {len(s3_sample):,}"
)


# ============================================================
# PREPROCESS
# ============================================================

print("\n" + "=" * 70)
print("PREPROCESSING")
print("=" * 70)

s1_sample = preprocess_dataframe(
    s1_sample,
    "S1"
)

s2_sample = preprocess_dataframe(
    s2_sample,
    "S2"
)

s3_sample = preprocess_dataframe(
    s3_sample,
    "S3"
)


# ============================================================
# COMBINE S2 + S3
# ============================================================

s23_sample = pd.concat(
    [
        s2_sample,
        s3_sample
    ],
    ignore_index=True
)


print(
    f"\nS2 + S3 candidates pool: "
    f"{len(s23_sample):,}"
)


# ============================================================
# RUN SMART BLOCKING
# ============================================================

print("\n" + "=" * 70)
print("RUNNING SMART BLOCKING")
print("=" * 70)


# No FAISS yet.
# We are testing ONLY the blocking strategies
# from the implementation you sent.

faiss_candidates = {
    entity_id: []
    for entity_id in s1_sample["entity_id"]
}


candidates = merge_all_blocking(
    s1_sample,
    s23_sample,
    faiss_candidates,
    max_cands=None
)


# ============================================================
# BUILD TRUE MATCH SET
# ============================================================

true_matches = {}

for _, row in sample_gt.iterrows():

    s1_id = row["source1_entity_id"]

    value = row["matched_entity_ids"]

    if pd.isna(value):

        true_matches[s1_id] = set()

        continue

    value = str(value).strip()

    if not value:

        true_matches[s1_id] = set()

        continue

    ids = {
        x.strip()
        for x in value.split(",")
        if x.strip()
    }

    true_matches[s1_id] = ids


# ============================================================
# CALCULATE CANDIDATE RECALL
# ============================================================

total_true_matches = 0
recovered_matches = 0
missing_matches = 0

s1_with_missing = 0
s1_with_zero_candidates = 0


missing_examples = []


for s1_id, true_ids in true_matches.items():

    candidate_ids = set(
        candidates.get(
            s1_id,
            []
        )
    )

    if len(candidate_ids) == 0:
        s1_with_zero_candidates += 1

    total_true_matches += len(true_ids)

    recovered = true_ids.intersection(
        candidate_ids
    )

    missing = true_ids - candidate_ids

    recovered_matches += len(recovered)

    missing_matches += len(missing)

    if missing:
        s1_with_missing += 1

        if len(missing_examples) < 10:

            missing_examples.append(
                (
                    s1_id,
                    list(missing)[:10],
                    len(candidate_ids)
                )
            )


# ============================================================
# RESULTS
# ============================================================

recall = (
    recovered_matches / total_true_matches
    if total_true_matches > 0
    else 0
)


print("\n" + "=" * 70)
print("SMART BLOCKING RESULTS")
print("=" * 70)

print(
    f"Total true matches:       "
    f"{total_true_matches:,}"
)

print(
    f"Recovered true matches:   "
    f"{recovered_matches:,}"
)

print(
    f"Missing true matches:     "
    f"{missing_matches:,}"
)

print(
    f"Candidate recall:         "
    f"{recall * 100:.4f}%"
)

print(
    f"S1 with missing matches:  "
    f"{s1_with_missing:,}"
)

print(
    f"S1 with zero candidates:  "
    f"{s1_with_zero_candidates:,}"
)


# ============================================================
# CANDIDATE STATISTICS
# ============================================================

candidate_counts = [
    len(v)
    for v in candidates.values()
]

print("\nCandidate statistics:")

print(
    f"Average candidates/S1: "
    f"{np.mean(candidate_counts):.2f}"
)

print(
    f"Median candidates/S1:  "
    f"{np.median(candidate_counts):.2f}"
)

print(
    f"Maximum candidates/S1: "
    f"{max(candidate_counts):,}"
)

print(
    f"Total candidate pairs: "
    f"{sum(candidate_counts):,}"
)


# ============================================================
# SHOW MISSING EXAMPLES
# ============================================================

print("\n" + "=" * 70)
print("MISSING MATCH EXAMPLES")
print("=" * 70)


for (
    s1_id,
    missing_ids,
    candidate_count
) in missing_examples:

    row = s1_sample[
        s1_sample["entity_id"] == s1_id
    ]

    if len(row) == 0:
        continue

    row = row.iloc[0]

    print("\nS1:", s1_id)

    print(
        "Name:",
        row["business_name"]
    )

    print(
        "Address:",
        row["business_address"]
    )

    print(
        "Candidates:",
        candidate_count
    )

    print(
        "Missing true IDs:",
        missing_ids
    )


print("\n" + "=" * 70)
print("DONE")
print("=" * 70)