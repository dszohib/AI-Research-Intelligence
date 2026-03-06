import pandas as pd
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer


def build_index():

    df = pd.read_csv("models/processed_papers.csv")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(df["document"].tolist())

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings))

    faiss.write_index(index, "models/faiss_index.bin")

    with open("models/papers.pkl", "wb") as f:
        pickle.dump(df, f)

    print("Vector index built")


if __name__ == "__main__":
    build_index()