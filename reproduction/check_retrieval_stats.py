import pandas as pd
from pathlib import Path

base = Path("reproduction/results/full_corpus")

for method in ["cosine", "mmr"]:
    path = base / f"retrieval_{method}_test_set_2_limit5_top5.csv"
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
