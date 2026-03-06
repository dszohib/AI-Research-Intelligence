import faiss
import pickle
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("models/faiss_index.bin")

with open("models/papers.pkl", "rb") as f:
    papers = pickle.load(f)


def search_papers(query, k=5):

    query_vector = model.encode([query])

    distances, indices = index.search(query_vector, k)

    results = papers.iloc[indices[0]]

    return results