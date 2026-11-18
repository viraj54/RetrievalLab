
import json
import hashlib
from pathlib import Path
from collections import Counter

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker

from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer
)
from transformers import AutoTokenizer


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "documents"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_CHUNKS = OUTPUT_DIR / "chunks_docling.json"
OUTPUT_REPORT = OUTPUT_DIR / "docling_chunking_report.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Keep below the embedding model's maximum sequence length.
MAX_TOKENS = 220

# Supported formats documented by Docling.
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".pptx", ".ppt",
    ".xlsx", ".xls", ".html", ".htm", ".md",
    ".markdown", ".csv", ".txt", ".rtf", ".odt",
    ".ods", ".odp", ".epub", ".xml",
    ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"
}


# ---------------------------------------------------------
# TOKENIZER AND CHUNKER
# ---------------------------------------------------------

def create_chunker():
    print("Loading embedding tokenizer...")

    hf_tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL
    )

    tokenizer = HuggingFaceTokenizer(
        tokenizer=hf_tokenizer,
        max_tokens=MAX_TOKENS
    )

    print("Initializing Docling HybridChunker...")

    chunker = HybridChunker(
        tokenizer=tokenizer,
        merge_peers=True,
        repeat_table_header=True
    )

    return chunker, tokenizer


# ---------------------------------------------------------
# METADATA HELPERS
# ---------------------------------------------------------

def safe_get(obj, attribute, default=None):
    if obj is None:
        return default

    return getattr(obj, attribute, default)


def enum_value(value):
    if value is None:
        return None

    return getattr(value, "value", str(value))


def extract_chunk_metadata(chunk):
    meta = safe_get(chunk, "meta")

    # Heading hierarchy
    headings = safe_get(meta, "headings", []) or []

    headings = [
        str(heading).strip()
        for heading in headings
        if heading and str(heading).strip()
    ]

    section = " > ".join(headings) if headings else "Unsectioned"

    # Captions
    captions = safe_get(meta, "captions", []) or []

    captions = [
        str(caption).strip()
        for caption in captions
        if caption and str(caption).strip()
    ]

    # Original document elements
    doc_items = safe_get(meta, "doc_items", []) or []

    labels = []
    page_numbers = []

    for item in doc_items:
        label = enum_value(safe_get(item, "label"))

        if label:
            labels.append(str(label).lower())

        provenance = safe_get(item, "prov", []) or []

        for prov in provenance:
            page_no = safe_get(prov, "page_no")

            if page_no is not None:
                page_numbers.append(int(page_no))

    # Determine the content type
    if any("table" in label for label in labels):
        chunk_type = "table"

    elif any("picture" in label or "figure" in label for label in labels):
        chunk_type = "figure"

    elif any("code" in label for label in labels):
        chunk_type = "code"

    elif any("formula" in label for label in labels):
        chunk_type = "formula"

    elif any("list" in label for label in labels):
        chunk_type = "list"

    else:
        chunk_type = "text"

    page_numbers = sorted(set(page_numbers))

    return {
        "section": section,
        "headings": headings,
        "captions": captions,
        "chunk_type": chunk_type,
        "page": page_numbers[0] if page_numbers else None,
        "pages": page_numbers,
        "element_labels": sorted(set(labels))
    }


# ---------------------------------------------------------
# DOCUMENT CONVERSION
# ---------------------------------------------------------

def convert_document(converter, file_path):
    print(f"\nParsing document: {file_path.name}")

    conversion_result = converter.convert(
        source=str(file_path)
    )

    document = conversion_result.document

    print("Document parsing completed.")

    return document


# ---------------------------------------------------------
# CHUNK GENERATION
# ---------------------------------------------------------

def generate_chunks(file_path, document, chunker, tokenizer):
    print("Generating structure-aware chunks...")

    generated = []

    chunk_iterator = chunker.chunk(dl_doc=document)

    for local_id, chunk in enumerate(chunk_iterator):
        raw_text = (chunk.text or "").strip()

        if not raw_text:
            continue

        # Include heading and caption context for embedding
        contextualized_text = chunker.contextualize(
            chunk=chunk
        ).strip()

        if not contextualized_text:
            contextualized_text = raw_text

        metadata = extract_chunk_metadata(chunk)

        # Stable identifier for traceability across rebuilds.
        unique_source = (
            f"{file_path.name}|{local_id}|{raw_text}"
        )

        chunk_uid = hashlib.sha256(
            unique_source.encode("utf-8")
        ).hexdigest()[:16]

        token_count = tokenizer.count_tokens(
            contextualized_text
        )

        record = {
            # Sequential index used by FAISS and BM25
            "chunk_id": len(generated),

            # Stable identifier for traceability
            "chunk_uid": chunk_uid,

            "source": file_path.name,

            # Backward-compatible retrieval field.
            # Contains heading-aware text.
            "text": contextualized_text,

            # Original chunk content without added headings
            "content_text": raw_text,

            # Metadata
            "section": metadata["section"],
            "headings": metadata["headings"],
            "captions": metadata["captions"],
            "chunk_type": metadata["chunk_type"],
            "page": metadata["page"],
            "pages": metadata["pages"],
            "element_labels": metadata["element_labels"],

            # Chunk diagnostics
            "token_count": token_count
        }

        generated.append(record)

    print(f"Generated {len(generated)} chunks.")

    return generated


# ---------------------------------------------------------
# QUALITY REPORT
# ---------------------------------------------------------

def build_report(chunks, errors):
    type_counts = Counter(
        chunk["chunk_type"] for chunk in chunks
    )

    section_counts = Counter(
        chunk["section"] for chunk in chunks
    )

    token_counts = [
        chunk["token_count"] for chunk in chunks
    ]

    if token_counts:
        average_tokens = round(
            sum(token_counts) / len(token_counts), 2
        )

        minimum_tokens = min(token_counts)
        maximum_tokens = max(token_counts)
    else:
        average_tokens = 0
        minimum_tokens = 0
        maximum_tokens = 0

    return {
        "total_chunks": len(chunks),
        "chunk_types": dict(type_counts),
        "sections": dict(section_counts),
        "average_tokens": average_tokens,
        "minimum_tokens": minimum_tokens,
        "maximum_tokens": maximum_tokens,
        "empty_section_chunks": sum(
            1 for chunk in chunks
            if chunk["section"] == "Unsectioned"
        ),
        "errors": errors
    }


# ---------------------------------------------------------
# SAVE OUTPUT
# ---------------------------------------------------------

def save_json(data, output_path):
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )


# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------

def main():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(
        file_path
        for file_path in INPUT_DIR.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        raise FileNotFoundError(
            f"No supported documents found in {INPUT_DIR}"
        )

    print("=" * 65)
    print("RETRIEVALLAB - DOCLING CHUNKING PIPELINE")
    print("=" * 65)

    print(f"Documents found: {len(files)}")

    chunker, tokenizer = create_chunker()

    converter = DocumentConverter()

    all_chunks = []
    errors = []

    for file_path in files:
        try:
            document = convert_document(
                converter,
                file_path
            )

            chunks = generate_chunks(
                file_path,
                document,
                chunker,
                tokenizer
            )

            all_chunks.extend(chunks)

        except Exception as error:
            errors.append({
                "file": file_path.name,
                "error": str(error)
            })

            print(
                f"ERROR processing {file_path.name}: {error}"
            )

    # Reassign global sequential IDs across all documents.
    for index, chunk in enumerate(all_chunks):
        chunk["chunk_id"] = index

    if not all_chunks:
        raise RuntimeError(
            "No chunks were generated. Check the parsing errors."
        )

    report = build_report(all_chunks, errors)

    save_json(all_chunks, OUTPUT_CHUNKS)
    save_json(report, OUTPUT_REPORT)

    print("\n" + "=" * 65)
    print("CHUNKING SUMMARY")
    print("=" * 65)

    print(f"Total chunks: {report['total_chunks']}")
    print(f"Average tokens: {report['average_tokens']}")
    print(f"Minimum tokens: {report['minimum_tokens']}")
    print(f"Maximum tokens: {report['maximum_tokens']}")

    print("\nChunk types:")
    for chunk_type, count in report["chunk_types"].items():
        print(f"  {chunk_type}: {count}")

    print("\nDetected sections:")
    for section, count in report["sections"].items():
        print(f"  {section}: {count}")

    print("\nFiles saved:")
    print(OUTPUT_CHUNKS)
    print(OUTPUT_REPORT)

    if errors:
        print("\nSome documents could not be processed:")
        for error in errors:
            print(error["file"], ":", error["error"])

    print("\nChunking pipeline completed.")


if __name__ == "__main__":
    main()
