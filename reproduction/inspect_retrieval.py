import pandas as pd

base = "reproduction/results/full_corpus/"

for method in ["cosine", "mmr"]:
    path = base + f"retrieval_{method}_test_set_2_limit5_top5.csv"
    df = pd.read_csv(path)

    print("\n" + "=" * 100)
    print("METHOD:", method.upper())
    print("=" * 100)

    for qid, group in df.groupby("question_id", sort=True):
        first = group.iloc[0]

        print("\nQUESTION ID:", qid)
        print("QUESTION:", first["question"])

        for _, row in group.iterrows():
            print("\nRank:", row["rank"])
            print("Source:", row["source_filename"])
            print("Document type:", row["document_type"])
            print("Distance:", row["distance"])
            print("Passage:", str(row["retrieved_passage"])[:1000])
