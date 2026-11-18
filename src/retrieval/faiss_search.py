
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


# 1. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# 2. Sample documents
documents = [
    "Machine learning is a subset of artificial intelligence.",
    "Supervised learning uses labeled training data.",
    "Deep learning uses neural networks with multiple layers.",
    "Football is a popular sport played around the world.",
    "Unsupervised learning discovers patterns in unlabeled data."
]


# 3. Generate document embeddings
document_embeddings = model.encode(
    documents,
    normalize_embeddings=True
)

# FAISS expects float32 NumPy arrays
document_embeddings = np.asarray(
    document_embeddings,
    dtype=np.float32
)


# 4. Get embedding dimensions
dimension = document_embeddings.shape[1]

print("Embedding dimensions:", dimension)


# 5. Create FAISS index
index = faiss.IndexFlatIP(dimension)


# 6. Add document embeddings to index
index.add(document_embeddings)

print("Total vectors stored:", index.ntotal)


# 7. User query
query = "How do computers learn from data?"


# 8. Generate query embedding
query_embedding = model.encode(
    [query],
    normalize_embeddings=True
)

query_embedding = np.asarray(
    query_embedding,
    dtype=np.float32
)


# 9. Search for top 3 results
top_k = 3

similarity_scores, indices = index.search(
    query_embedding,
    top_k
)


# 10. Display results
print("\nUser Query:", query)
print("\nTop Retrieved Documents:\n")

for rank, (score, idx) in enumerate(
    zip(similarity_scores[0], indices[0]),
    start=1
):

    print(f"Rank: {rank}")
    print(f"Similarity: {score:.4f}")
    print(f"Document: {documents[idx]}")
    print("-" * 60)
