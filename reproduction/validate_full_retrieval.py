import pandas as pd
from pathlib import Path

base = Path("reproduction/results/full_corpus")

for method in ["cosine", "mmr"]:
    path = base / f"retrieval_{method}_test_set_2_top5.csv"
    df = pd.read_csv(path)

    print("\n" + "=" * 60)
    print(method.upper())
    print("=" * 60)

    print("Rows:", len(df))
    print("Questions:", df["question_id"].nunique())
    print("Unique chunks:", df["chunk_id"].nunique())
    print("Unique sources:", df["source_filename"].nunique())
    print("Missing passages:", df["retrieved_passage"].isna().sum())
    print(
        "Duplicate question-rank pairs:",
        df.duplicated(["question_id", "rank"]).sum()
    )

    print("Rank distribution:")
    print(df["rank"].value_counts().sort_index().to_dict())

    counts = df.groupby("question_id").size()
    print("Questions with other than 5 results:", (counts != 5).sum())

    print("Missing required values:")
    required = [
        "question_id", "question", "dataset", "retrieval_method",
        "rank", "chunk_id", "source_filename", "retrieved_passage"
    ]
    print(df[required].isna().sum().to_dict())
