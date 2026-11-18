
import json
from pathlib import Path

CHUNKS_PATH = Path("data/processed/chunks_docling.json")


def main():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print(f"Total chunks: {len(chunks)}")

    for chunk in chunks:
        print("\n" + "=" * 90)

        print(f"CHUNK ID: {chunk['chunk_id']}")
        print(f"UID: {chunk['chunk_uid']}")
        print(f"SECTION: {chunk['section']}")
        print(f"TYPE: {chunk['chunk_type']}")
        print(f"PAGE: {chunk['page']}")
        print(f"TOKENS: {chunk['token_count']}")

        print("\nCONTENT:")
        print(chunk["content_text"][:1500])

        print("\nCONTEXTUALIZED TEXT:")
        print(chunk["text"][:1500])


if __name__ == "__main__":
    main()
