import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.ingestion.pdf_loader import extract_pdf_layout
from src.ingestion.structure_detector import detect_document_structure
from src.ingestion.document_parser import build_document_structure
from src.ingestion.chunker import chunk_document_sections


DOCUMENT_DIR = Path("data/documents")
OUTPUT_DIR = Path("data/processed")
INDEX_PATH = OUTPUT_DIR / "faiss.index"
METADATA_PATH = OUTPUT_DIR / "chunks.json"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TARGET_WORDS = 180
MAX_WORDS = 260
OVERLAP_WORDS = 30


def build_knowledge_base():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(DOCUMENT_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError("No PDF files found in data/documents/")

    all_chunks = []

    for pdf_path in pdf_files:
        print(f"\nProcessing {pdf_path.name}")
        pages = extract_pdf_layout(pdf_path)
        elements = detect_document_structure(pages)
        sections = build_document_structure(elements)
        chunks = chunk_document_sections(
            sections,
            target_words=TARGET_WORDS,
            max_words=MAX_WORDS,
            overlap_words=OVERLAP_WORDS,
        )

        print(f"Detected elements: {len(elements)}")
        print(f"Detected sections: {len(sections)}")
        print(f"Generated chunks: {len(chunks)}")
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("No chunks were generated.")

    print("\nLoading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [chunk["text"] for chunk in all_chunks]
    print("Generating embeddings...")
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    # Save index and metadata together so vector positions stay aligned.
    faiss.write_index(index, str(INDEX_PATH))
    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(all_chunks, file, indent=2, ensure_ascii=False)

    print("\nKnowledge base created successfully!")
    print("Total chunks/vectors:", index.ntotal)
    print("Vector dimensions:", embeddings.shape[1])
    print("FAISS index:", INDEX_PATH)
    print("Metadata:", METADATA_PATH)


if __name__ == "__main__":
    build_knowledge_base()
