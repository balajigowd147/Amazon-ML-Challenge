import pandas as pd


def load_source(path):
    """
    Load one TSV source.
    """

    df = pd.read_csv(path, sep="\t")

    print(f"Loaded {path}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")

    return df


def load_training_data():
    """
    Load S1, S2, S3 and ground truth.
    """

    s1 = pd.read_csv(
        f"train_source1.tsv",
        sep="\t"
    )

    s2 = pd.read_csv(
        f"train_source2.tsv",
        sep="\t"
    )

    s3 = pd.read_csv(
        f"train_source3.tsv",
        sep="\t"
    )

    ground_truth = pd.read_csv(
        f"train_ground_truth.tsv",
        sep="\t"
    )

    print("\n========== DATA ==========")
    print(f"S1: {len(s1):,}")
    print(f"S2: {len(s2):,}")
    print(f"S3: {len(s3):,}")
    print(f"Ground Truth: {len(ground_truth):,}")

    return s1, s2, s3, ground_truth


def load_test_data():

    s1 = pd.read_csv(
        f"test_source1.tsv",
        sep="\t"
    )

    s2 = pd.read_csv(
        f"test_source2.tsv",
        sep="\t"
    )

    s3 = pd.read_csv(
        f"test_source3.tsv",
        sep="\t"
    )

    print("\n========== TEST DATA ==========")
    print(f"S1: {len(s1):,}")
    print(f"S2: {len(s2):,}")
    print(f"S3: {len(s3):,}")

    return s1, s2, s3