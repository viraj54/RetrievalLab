
import json
import argparse
from pathlib import Path
from collections import Counter

from src.ingestion.pdf_loader import extract_pdf_layout
from src.ingestion.structure_detector import detect_document_structure
from src.ingestion.document_parser import build_document_structure
from src.ingestion.chunker import chunk_document_sections


PDF_PATH = Path("data/documents/research_paper.pdf")
REPORT_DIR = Path("reports")


def inspect_document():
    print("\nProcessing document...")

    pages = extract_pdf_layout(PDF_PATH)
    elements = detect_document_structure(pages)
    sections = build_document_structure(elements)
    chunks = chunk_document_sections(sections)

    return pages, elements, sections, chunks


def create_report(pages, elements, sections, chunks):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Detection statistics
    counts = Counter(e["element_type"] for e in elements)

    # 2. Build Markdown report
    lines = [
        "# RetrievalLab - Document Structure Report",
        "",
        f"**Document:** {PDF_PATH.name}",
        f"**Pages:** {len(pages)}",
        f"**Detected elements:** {len(elements)}",
        f"**Detected sections:** {len(sections)}",
        f"**Generated chunks:** {len(chunks)}",
        "",
        "## 1. Element classification",
        "",
        "| Element type | Count |",
        "|---|---:|",
    ]

    for kind, count in counts.most_common():
        lines.append(f"| {kind} | {count} |")

    # 3. Sections
    lines.extend(["", "## 2. Detected sections", ""])

    for i, section in enumerate(sections, start=1):
        content_count = len(section["elements"])
        lines.append(
            f"{i}. **{section['title']}** "
            f"({content_count} elements)"
        )

    # 4. Front matter
    lines.extend(["", "## 3. Front matter", ""])

    front_elements = [
        e for e in elements
        if e["element_type"] in {"title", "author_metadata"}
    ]

    if front_elements:
        for element in front_elements:
            lines.append(
                f"- **{element['element_type']}** "
                f"(page {element['page']}): {element['text']}"
            )
    else:
        lines.append("No front matter detected.")

    # 5. Chunk overview
    lines.extend([
        "",
        "## 4. Generated chunks",
        "",
        "| ID | Page | Section | Type | Words |",
        "|---:|---:|---|---|---:|",
    ])

    for chunk in chunks:
        word_count = len(chunk["text"].split())
        lines.append(
            f"| {chunk['chunk_id']} | {chunk['page']} | "
            f"{chunk['section']} | {chunk['chunk_type']} | "
            f"{word_count} |"
        )

    # 6. Chunk previews
    lines.extend(["", "## 5. Chunk previews", ""])

    for chunk in chunks:
        preview = chunk["text"].replace("\n", " ")
        if len(preview) > 250:
            preview = preview[:250] + "..."

        lines.extend([
            f"### Chunk {chunk['chunk_id']} - {chunk['section']}",
            "",
            f"Page: {chunk['page']} | Type: {chunk['chunk_type']}",
            "",
            preview,
            "",
        ])

    markdown_path = REPORT_DIR / "structure_report.md"
    markdown_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    # 7. Full JSON output for debugging
    json_data = {
        "document": PDF_PATH.name,
        "pages": pages,
        "elements": elements,
        "sections": sections,
        "chunks": chunks,
    }

    json_path = REPORT_DIR / "structure_report.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(json_data, file, indent=2, ensure_ascii=False)

    return counts, markdown_path, json_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full",
        action="store_true",
        help="Print all detected elements in the terminal."
    )
    args = parser.parse_args()

    pages, elements, sections, chunks = inspect_document()

    counts, markdown_path, json_path = create_report(
        pages, elements, sections, chunks
    )

    print("\n========== STRUCTURE DETECTION SUMMARY ==========")
    print(f"Document          : {PDF_PATH.name}")
    print(f"Pages             : {len(pages)}")
    print(f"Elements detected : {len(elements)}")
    print(f"Sections detected : {len(sections)}")
    print(f"Chunks generated  : {len(chunks)}")

    print("\nElement classification:")
    for kind, count in counts.most_common():
        print(f"  {kind:<20}: {count}")

    print("\nDetected sections:")
    for i, section in enumerate(sections, start=1):
        print(f"  {i}. {section['title']}")

    print("\nGenerated reports:")
    print(f"  Markdown: {markdown_path}")
    print(f"  JSON    : {json_path}")

    if args.full:
        print("\n========== ALL DETECTED ELEMENTS ==========")
        for element in elements:
            print(
                f"\nPage {element['page']} | "
                f"{element['element_type']} | "
                f"{element['section']}"
            )
            print(element["text"])


if __name__ == "__main__":
    main()
