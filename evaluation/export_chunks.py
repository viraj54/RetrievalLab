import json
from pathlib import Path

# Load the processed chunks
chunks_path = Path("data/processed/chunks.json")

with open(chunks_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Convert every chunk into a readable text format
inventory = []

for chunk_id, chunk in enumerate(chunks):
    entry = f"""
CHUNK ID: {chunk_id}
SOURCE: {chunk.get('source')}
PAGE: {chunk.get('page')}
SECTION: {chunk.get('section', 'Unknown')}

TEXT:
{chunk['text']}
"""
    inventory.append(entry.strip())

# Save the inventory
output_path = Path("evaluation/chunk_inventory.txt")
output_path.write_text("\n\n" + "=" * 80 + "\n\n".join(inventory), encoding="utf-8")

print(f"Exported {len(chunks)} chunks to {output_path}")