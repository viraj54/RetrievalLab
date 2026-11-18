
from sentence_transformers import SentenceTransformer

# Load a lightweight embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "Machine learning is a subset of artificial intelligence.",
    "ML enables computers to learn patterns from data.",
    "I enjoy playing football."
]

# Convert sentences into numerical vectors
embeddings = model.encode(sentences)

print("Embedding shape:", embeddings.shape)

for i, embedding in enumerate(embeddings):
    print(f"Sentence {i + 1}:")
    print("Vector dimensions:", len(embedding))
    print("First five values:", embedding[:5])
