
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Sample documents
documents = [
    "Machine learning is a subset of artificial intelligence.",
    "Supervised learning uses labeled training data.",
    "Deep learning uses neural networks with multiple layers.",
    "Football is a popular sport played around the world."
]

# 3. User query
query = "What is machine learning?"

# 4. Convert documents into embeddings
document_embeddings = model.encode(documents)

# 5. Convert query into an embedding
query_embedding = model.encode(query)

# 6. Calculate cosine similarity
def cosine_similarity(vector_a, vector_b):

    dot_product = np.dot(vector_a, vector_b)

    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)

    similarity = dot_product / (magnitude_a * magnitude_b)

    return similarity


# 7. Compare query against every document
scores = []

for i, embedding in enumerate(document_embeddings):

    score = cosine_similarity(
        query_embedding,
        embedding
    )

    scores.append((documents[i], score))


# 8. Sort by similarity
scores.sort(key=lambda x: x[1], reverse=True)

# 9. Display results
print("\nQuery:", query)
print("\nRetrieved Documents:\n")

for document, score in scores:

    print(f"Similarity: {score:.4f}")
    print("Document:", document)
    print("-" * 60)
