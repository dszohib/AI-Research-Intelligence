import pandas as pd
import re
import os


def clean_text(text):

    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def prepare_data():

    df = pd.read_csv("data/research_papers.csv")

    df = df.drop_duplicates(subset="paper_id")

    df["abstract"] = df["abstract"].fillna("no abstract")

    df["clean_title"] = df["title"].apply(clean_text)
    df["clean_abstract"] = df["abstract"].apply(clean_text)

    df["document"] = (
        df["clean_title"] + " " +
        df["field"].str.lower() + " " +
        df["clean_abstract"]
    )

    df["paper_age"] = 2025 - df["year"]

    df["impact_score"] = df["citations"] / (df["paper_age"] + 1)

    os.makedirs("models", exist_ok=True)

    df.to_csv("models/processed_papers.csv", index=False)

    print("Data pipeline completed")


if __name__ == "__main__":
    prepare_data()