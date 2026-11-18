
import json
from pathlib import Path

import numpy as np


INDEX_PATH = Path("data/processed/faiss.index")
METADATA_PATH = Path("data/processed/chunks.json")

# Load the embedding model once
model = None


def search_documents(query, top_k=3):
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Build the knowledge base first: python -m src.ingestion.ingest")
    import faiss
    from sentence_transformers import SentenceTransformer
    global model
    if model is None:
        model = SentenceTransformer("all-MiniLM-L6-v2")

    # Load FAISS index
    index = faiss.read_index(str(INDEX_PATH))

    # Load chunk metadata
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError("Index and metadata are inconsistent.")

    if index.ntotal == 0:
        raise ValueError("The FAISS index is empty.")

    # Generate query embedding
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # Retrieve top-K results
    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_embedding, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        # FAISS uses -1 for missing results
        if idx < 0:
            continue

        result = chunks[int(idx)].copy()

        result["score"] = float(score)
        result["chunk_id"] = int(idx)

        results.append(result)

    return results


# Test retrieval independently
if __name__ == "__main__":

    query = input("Enter your question: ")

    results = search_documents(query)

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page']}")
        print(result["text"])
