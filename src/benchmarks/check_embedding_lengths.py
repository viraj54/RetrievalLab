
import json
from pathlib import Path
from collections import Counter
from sentence_transformers import SentenceTransformer

CORPUS_PATH = Path("data/benchmarks/scifact/raw/corpus.jsonl")

MODEL_NAME = "all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)
tokenizer = model.tokenizer

print("Model:", MODEL_NAME)
print("Maximum sequence length:", model.max_seq_length)

token_lengths = []
records = []

with CORPUS_PATH.open("r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        # Count tokens without truncating the input
        tokens = tokenizer(
            record["text"],
            add_special_tokens=True,
            truncation=False
        )["input_ids"]

        token_count = len(tokens)
        token_lengths.append(token_count)

        records.append({
            "id": record["_id"],
            "title": record["title"],
            "tokens": token_count
        })

limit = model.max_seq_length

print("\nTOKEN LENGTH ANALYSIS")
print("-" * 50)
print("Documents:", len(token_lengths))
print("Average tokens:", round(sum(token_lengths) / len(token_lengths), 2))
print("Maximum tokens:", max(token_lengths))
print("Minimum tokens:", min(token_lengths))
print("Model token limit:", limit)

over_limit = [r for r in records if r["tokens"] > limit]

print("\nDocuments exceeding model limit:", len(over_limit))
print(
    "Percentage exceeding limit:",
    round(len(over_limit) / len(records) * 100, 2),
    "%"
)

print("\nTOKEN LENGTH DISTRIBUTION")
print("-" * 50)

bins = [
    (0, 128),
    (129, 256),
    (257, 384),
    (385, 512),
    (513, 1024),
    (1025, float("inf"))
]

for lower, upper in bins:
    count = sum(
        lower <= length <= upper
        for length in token_lengths
    )
    print(f"{lower}-{upper}: {count}")

print("\n10 LONGEST DOCUMENTS")
print("-" * 50)

for record in sorted(
    records,
    key=lambda x: x["tokens"],
    reverse=True
)[:10]:
    print(
        f"ID: {record['id']} | "
        f"Tokens: {record['tokens']} | "
        f"Title: {record['title']}"
    )
