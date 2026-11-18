
"""
RetrievalLab - Docling Chunking Experiment v2

Purpose:
- Parse PDF documents using Docling.
- Create chunks using HybridChunker.
- Reconstruct a practical section hierarchy.
- Classify content types.
- Preserve page provenance and original chunk text.
- Detect suspicious boundaries and short chunks.
- Save versioned output without touching the baseline files.

Run from project root:
    python -m src.ingestion.docling_chunker_v2
"""

from __future__ import annotations

import json
import re
import hashlib
import logging

from collections import Counter
from pathlib import Path
from typing import Any

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker


# ---------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "chunks_docling_v2.json"
REPORT_FILE = OUTPUT_DIR / "docling_v2_report.json"

# These are validation thresholds, not hard chunking limits.
SHORT_CHUNK_TOKEN_THRESHOLD = 50
LONG_CHUNK_TOKEN_THRESHOLD = 220

# Keep the output separate from the baseline and v1 experiment.
SUPPORTED_EXTENSIONS = {".pdf"}

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# 2. GENERAL UTILITIES
# ---------------------------------------------------------

def clean_text(text: str) -> str:
    """Normalize whitespace without changing the wording."""

    if not text:
        return ""

    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def estimate_tokens(text: str) -> int:
    """
    Approximate token count.

    This is deliberately an estimate. It is not the exact
    tokenizer count used internally by every embedding model.
    """

    if not text:
        return 0

    return len(re.findall(r"\w+|[^\w\s]", text))


def make_chunk_uid(
    source: str,
    chunk_number: int,
    text: str
) -> str:
    """
    Create a reproducible ID for this particular output run.

    Note:
    The ID includes the chunk position. It is not intended
    to remain unchanged when the document or chunk order changes.
    """

    raw_value = f"{source}|{chunk_number}|{text}"

    return hashlib.sha256(
        raw_value.encode("utf-8")
    ).hexdigest()[:16]


def enum_to_string(value: Any) -> str:
    """Convert Docling enum-like values into readable strings."""

    if value is None:
        return ""

    return str(getattr(value, "value", value))


# ---------------------------------------------------------
# 3. EXTRACT DOCling METADATA
# ---------------------------------------------------------

def extract_headings(chunk: Any) -> list[str]:
    """
    Read heading metadata from a Docling chunk.

    HybridChunker metadata may contain a heading path.
    We preserve the values provided by Docling rather than
    inventing headings from arbitrary body text.
    """

    metadata = getattr(chunk, "meta", None)

    if metadata is None:
        return []

    headings = getattr(metadata, "headings", None)

    if not headings:
        return []

    if isinstance(headings, str):
        headings = [headings]

    result = []

    for heading in headings:
        heading_text = clean_text(str(heading))

        if heading_text and heading_text not in result:
            result.append(heading_text)

    return result


def extract_doc_item_labels(chunk: Any) -> list[str]:
    """Extract labels such as text, table, formula, and list item."""

    metadata = getattr(chunk, "meta", None)

    if metadata is None:
        return []

    doc_items = getattr(metadata, "doc_items", None) or []

    labels = []

    for item in doc_items:
        label = enum_to_string(
            getattr(item, "label", None)
        ).lower()

        if label:
            # Handle enum strings such as DocItemLabel.TABLE.
            label = label.split(".")[-1]

            if label not in labels:
                labels.append(label)

    return labels


def extract_page_numbers(chunk: Any) -> list[int]:
    """Extract page numbers from Docling provenance metadata."""

    metadata = getattr(chunk, "meta", None)

    if metadata is None:
        return []

    doc_items = getattr(metadata, "doc_items", None) or []

    pages = set()

    for item in doc_items:
        provenance = getattr(item, "prov", None) or []

        for prov in provenance:
            page_number = getattr(prov, "page_no", None)

            if page_number is not None:
                try:
                    pages.add(int(page_number))
                except (TypeError, ValueError):
                    pass

    return sorted(pages)


# ---------------------------------------------------------
# 4. CONTENT TYPE CLASSIFICATION
# ---------------------------------------------------------

def classify_content_type(labels: list[str]) -> str:
    """
    Classify a chunk using Docling's structural labels.

    Priority is used because a chunk can contain more than
    one type of document item.
    """

    normalized = set(labels)

    if "table" in normalized:
        return "table"

    if "formula" in normalized:
        return "formula"

    if "list_item" in normalized:
        return "list"

    if "picture" in normalized:
        return "figure_or_image"

    if "title" in normalized or "section_header" in normalized:
        return "heading_or_title"

    return "text"


# ---------------------------------------------------------
# 5. HEADING LEVEL DETECTION
# ---------------------------------------------------------

ROMAN_HEADING_PATTERN = re.compile(
    r"^\s*(?:"
    r"[IVXLCDM]+"
    r")\s*[\.\)]\s+",
    re.IGNORECASE
)

LETTER_HEADING_PATTERN = re.compile(
    r"^\s*[A-Z]\s*[\.\)]\s+"
)

NUMBERED_HEADING_PATTERN = re.compile(
    r"^\s*\d+(?:\.\d+)*[\.\)]?\s+"
)


def get_heading_level(heading: str) -> int:
    """
    Estimate heading depth from common heading numbering.

    Level 1: Roman numeral headings, e.g. IV. Dataset
    Level 2: Letter headings, e.g. A. Dataset Description
    Level 2+: Numbered headings, e.g. 2.1 Data Cleaning

    Unnumbered headings are treated as level 2 by default.
    """

    heading = clean_text(heading)

    if ROMAN_HEADING_PATTERN.match(heading):
        return 1

    if LETTER_HEADING_PATTERN.match(heading):
        return 2

    numbered_match = NUMBERED_HEADING_PATTERN.match(heading)

    if numbered_match:
        prefix = numbered_match.group(0).strip()
        number_parts = re.findall(r"\d+", prefix)

        return max(1, len(number_parts))

    return 2


# ---------------------------------------------------------
# 6. RECONSTRUCT SECTION HIERARCHY
# ---------------------------------------------------------

class SectionHierarchy:
    """
    Maintains a heading stack while processing chunks in order.

    This is a heuristic reconstruction layer. It does not
    claim to recover a perfect semantic document tree from
    every PDF.
    """

    def __init__(self):
        self.stack: list[dict[str, Any]] = []
        self.first_main_heading_seen = False

    def update(
        self,
        headings: list[str]
    ) -> dict[str, Any]:

        if not headings:
            return {
                "section_path": [],
                "parent_section": None,
                "section": None,
                "section_level": None
            }

        # If Docling provides multiple headings, process them
        # in their supplied order.
        for heading in headings:

            heading = clean_text(heading)

            if not heading:
                continue

            level = get_heading_level(heading)

            # Remove headings at the same or deeper level.
            while self.stack and self.stack[-1]["level"] >= level:
                self.stack.pop()

            self.stack.append({
                "heading": heading,
                "level": level
            })

            if level == 1:
                self.first_main_heading_seen = True

        section_path = [
            item["heading"]
            for item in self.stack
        ]

        current_section = (
            self.stack[-1]["heading"]
            if self.stack
            else None
        )

        parent_section = (
            self.stack[-2]["heading"]
            if len(self.stack) >= 2
            else None
        )

        current_level = (
            self.stack[-1]["level"]
            if self.stack
            else None
        )

        return {
            "section_path": section_path,
            "parent_section": parent_section,
            "section": current_section,
            "section_level": current_level
        }


# ---------------------------------------------------------
# 7. FRONT MATTER / BACK MATTER DETECTION
# ---------------------------------------------------------

def classify_document_region(
    headings: list[str],
    hierarchy: dict[str, Any],
    chunk_number: int
) -> str:
    """
    Identify broad document regions.

    This is a metadata filter, not deletion. All chunks
    remain in the output.
    """

    heading_text = " ".join(headings).lower()

    section_text = (
        hierarchy.get("section") or ""
    ).lower()

    combined = f"{heading_text} {section_text}"

    if "reference" in combined or "bibliography" in combined:
        return "references"

    if "acknowledgment" in combined or "acknowledgement" in combined:
        return "acknowledgement"

    if not hierarchy.get("section_path"):
        if chunk_number < 10:
            return "possible_front_matter"

    if not hierarchy.get("section_path"):
        return "unclassified"

    first_heading = hierarchy["section_path"][0].lower()

    if (
        first_heading.startswith("i.")
        or first_heading.startswith("i ")
    ):
        return "main_body"

    if ROMAN_HEADING_PATTERN.match(first_heading):
        return "main_body"

    return "possible_front_matter_or_unclassified"


# ---------------------------------------------------------
# 8. AUTHOR METADATA HEURISTIC
# ---------------------------------------------------------

def looks_like_author_metadata(
    text: str,
    headings: list[str],
    region: str
) -> bool:
    """
    Detect likely author/front-matter chunks.

    This is intentionally conservative. It does not remove
    these chunks; it only adds a classification flag.
    """

    if region not in {
        "possible_front_matter",
        "possible_front_matter_or_unclassified"
    }:
        return False

    if len(text.split()) > 100:
        return False

    combined = " ".join(headings + [text]).lower()

    indicators = [
        "department of",
        "university",
        "institute",
        "corresponding author",
        "@"
    ]

    return any(
        indicator in combined
        for indicator in indicators
    )


# ---------------------------------------------------------
# 9. BOUNDARY QUALITY CHECKS
# ---------------------------------------------------------

def starts_with_lowercase(text: str) -> bool:
    """Check whether a chunk begins with a lowercase word."""

    match = re.search(r"[A-Za-z]", text)

    if not match:
        return False

    return text[match.start()].islower()


def ends_without_sentence_boundary(text: str) -> bool:
    """
    Detect chunks that end without common sentence-ending
    punctuation.

    This is a warning only. Headings, tables, formulas,
    abbreviations, and lists may legitimately behave this way.
    """

    text = text.rstrip()

    if not text:
        return False

    return not re.search(r'[.!?]["\')\]]?$', text)


def validate_chunk_boundary(
    current_text: str,
    next_text: str,
    current_section: str | None,
    next_section: str | None
) -> list[str]:

    warnings = []

    if not current_text or not next_text:
        return warnings

    if (
        ends_without_sentence_boundary(current_text)
        and starts_with_lowercase(next_text)
    ):
        warnings.append(
            "Possible_sentence_split_between_chunks"
        )

    if (
        current_section
        and next_section
        and current_section != next_section
        and ends_without_sentence_boundary(current_text)
        and starts_with_lowercase(next_text)
    ):
        warnings.append(
            "Possible_cross_section_continuation"
        )

    return warnings


def validate_chunk(
    text: str,
    token_count: int,
    content_type: str
) -> list[str]:

    warnings = []

    if not text.strip():
        warnings.append("Empty_chunk")

    if token_count < SHORT_CHUNK_TOKEN_THRESHOLD:
        warnings.append("Short_chunk_review")

    if token_count > LONG_CHUNK_TOKEN_THRESHOLD:
        warnings.append("Long_chunk_review")

    if "formula-not-decoded" in text.lower():
        warnings.append("Contains_undecoded_formula_placeholder")

    if content_type == "table" and len(text.split()) < 10:
        warnings.append("Small_table_review")

    return warnings


# ---------------------------------------------------------
# 10. CONVERT ONE PDF INTO DOCling CHUNKS
# ---------------------------------------------------------

def process_pdf(
    pdf_path: Path,
    converter: DocumentConverter,
    chunker: HybridChunker
) -> list[dict[str, Any]]:

    logger.info("Processing: %s", pdf_path.name)

    conversion_result = converter.convert(str(pdf_path))

    document = conversion_result.document

    logger.info("PDF parsing completed: %s", pdf_path.name)

    output_chunks = []
    hierarchy_tracker = SectionHierarchy()

    docling_chunks = list(
        chunker.chunk(dl_doc=document)
    )

    logger.info(
        "HybridChunker generated %d chunks",
        len(docling_chunks)
    )

    for chunk_number, chunk in enumerate(docling_chunks):

        raw_text = getattr(chunk, "text", "") or ""
        text = clean_text(raw_text)

        if not text:
            continue

        headings = extract_headings(chunk)
        labels = extract_doc_item_labels(chunk)
        pages = extract_page_numbers(chunk)

        content_type = classify_content_type(labels)

        hierarchy = hierarchy_tracker.update(headings)

        region = classify_document_region(
            headings=headings,
            hierarchy=hierarchy,
            chunk_number=chunk_number
        )

        token_count = estimate_tokens(text)

        warnings = validate_chunk(
            text=text,
            token_count=token_count,
            content_type=content_type
        )

        author_metadata = looks_like_author_metadata(
            text=text,
            headings=headings,
            region=region
        )

        if author_metadata:
            region = "author_metadata"

        record = {
            "chunk_uid": make_chunk_uid(
                pdf_path.name,
                chunk_number,
                text
            ),

            "chunk_id": chunk_number,

            "source": pdf_path.name,

            "page_numbers": pages,

            "text": text,

            "token_count_estimate": token_count,

            "content_type": content_type,

            "docling_labels": labels,

            "headings": headings,

            "section": hierarchy["section"],

            "parent_section": hierarchy["parent_section"],

            "section_path": hierarchy["section_path"],

            "section_level": hierarchy["section_level"],

            "document_region": region,

            "is_author_metadata": author_metadata,

            "validation_warnings": warnings
        }

        output_chunks.append(record)

    # Check boundaries after all chunks have been extracted.
    for index in range(len(output_chunks) - 1):

        current = output_chunks[index]
        following = output_chunks[index + 1]

        boundary_warnings = validate_chunk_boundary(
            current_text=current["text"],
            next_text=following["text"],
            current_section=current["section"],
            next_section=following["section"]
        )

        if boundary_warnings:
            current["boundary_warnings"] = boundary_warnings

    return output_chunks


# ---------------------------------------------------------
# 11. BUILD QUALITY REPORT
# ---------------------------------------------------------

def build_report(
    all_chunks: list[dict[str, Any]],
    processed_files: list[str],
    errors: list[dict[str, str]]
) -> dict[str, Any]:

    content_type_counts = Counter(
        chunk["content_type"]
        for chunk in all_chunks
    )

    region_counts = Counter(
        chunk["document_region"]
        for chunk in all_chunks
    )

    warning_counts = Counter()

    for chunk in all_chunks:

        for warning in chunk.get(
            "validation_warnings", []
        ):
            warning_counts[warning] += 1

        for warning in chunk.get(
            "boundary_warnings", []
        ):
            warning_counts[warning] += 1

    token_counts = [
        chunk["token_count_estimate"]
        for chunk in all_chunks
    ]

    if token_counts:
        average_tokens = round(
            sum(token_counts) / len(token_counts),
            2
        )

        minimum_tokens = min(token_counts)
        maximum_tokens = max(token_counts)
    else:
        average_tokens = 0
        minimum_tokens = 0
        maximum_tokens = 0

    section_paths = sorted({
        " > ".join(chunk["section_path"])
        for chunk in all_chunks
        if chunk["section_path"]
    })

    report = {
        "experiment": "Docling Chunking V2",

        "processed_files": processed_files,

        "total_chunks": len(all_chunks),

        "content_type_counts": dict(content_type_counts),

        "document_region_counts": dict(region_counts),

        "average_token_estimate": average_tokens,

        "minimum_token_estimate": minimum_tokens,

        "maximum_token_estimate": maximum_tokens,

        "short_chunks": sum(
            1
            for chunk in all_chunks
            if "Short_chunk_review"
            in chunk["validation_warnings"]
        ),

        "chunks_with_boundary_warnings": sum(
            1
            for chunk in all_chunks
            if chunk.get("boundary_warnings")
        ),

        "warning_counts": dict(warning_counts),

        "section_paths": section_paths,

        "errors": errors
    }

    return report


# ---------------------------------------------------------
# 12. SAVE OUTPUT
# ---------------------------------------------------------

def save_json(
    output_path: Path,
    data: Any
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )


# ---------------------------------------------------------
# 13. MAIN
# ---------------------------------------------------------

def main():

    logger.info("Starting RetrievalLab Docling V2 experiment")

    if not DOCUMENTS_DIR.exists():
        raise FileNotFoundError(
            f"Document directory not found: {DOCUMENTS_DIR}"
        )

    pdf_files = sorted(
        path
        for path in DOCUMENTS_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {DOCUMENTS_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    logger.info(
        "Found %d PDF document(s)",
        len(pdf_files)
    )

    # Initialize parser and chunker once.
    converter = DocumentConverter()

    chunker = HybridChunker()

    all_chunks = []
    processed_files = []
    errors = []

    for pdf_path in pdf_files:

        try:
            chunks = process_pdf(
                pdf_path=pdf_path,
                converter=converter,
                chunker=chunker
            )

            all_chunks.extend(chunks)
            processed_files.append(pdf_path.name)

            logger.info(
                "Completed %s: %d chunks",
                pdf_path.name,
                len(chunks)
            )

        except Exception as error:

            logger.exception(
                "Failed to process %s",
                pdf_path.name
            )

            errors.append({
                "source": pdf_path.name,
                "error": str(error)
            })

    report = build_report(
        all_chunks=all_chunks,
        processed_files=processed_files,
        errors=errors
    )

    save_json(
        OUTPUT_FILE,
        all_chunks
    )

    save_json(
        REPORT_FILE,
        report
    )

    logger.info("====================================")
    logger.info("DOCLING V2 COMPLETED")
    logger.info("====================================")

    logger.info(
        "Total chunks: %d",
        report["total_chunks"]
    )

    logger.info(
        "Content types: %s",
        report["content_type_counts"]
    )

    logger.info(
        "Document regions: %s",
        report["document_region_counts"]
    )

    logger.info(
        "Short chunks: %d",
        report["short_chunks"]
    )

    logger.info(
        "Boundary warnings: %d",
        report["chunks_with_boundary_warnings"]
    )

    logger.info("Chunk output: %s", OUTPUT_FILE)
    logger.info("Quality report: %s", REPORT_FILE)


if __name__ == "__main__":
    main()
