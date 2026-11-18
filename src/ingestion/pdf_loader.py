import fitz
from pathlib import Path


def extract_pdf_layout(pdf_path):
    """Extract text blocks plus basic layout/style information from a PDF."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file: {pdf_path}")

    pages = []
    with fitz.open(pdf_path) as document:
        print(f"Reading: {pdf_path.name}")
        print(f"Total pages: {len(document)}")

        for page_number, page in enumerate(document, start=1):
            page_dict = page.get_text("dict", sort=True)
            blocks = []

            for block_number, block in enumerate(page_dict.get("blocks", [])):
                if block.get("type") != 0:
                    continue

                lines_text = []
                font_sizes = []
                bold_flags = []
                font_names = []

                for line in block.get("lines", []):
                    line_text = "".join(
                        span.get("text", "") for span in line.get("spans", [])
                    ).strip()
                    if line_text:
                        lines_text.append(line_text)

                    for span in line.get("spans", []):
                        if span.get("text", "").strip():
                            font_sizes.append(float(span.get("size", 0)))
                            flags = int(span.get("flags", 0))
                            bold_flags.append(bool(flags & 16))
                            font_names.append(span.get("font", ""))

                text = "\n".join(lines_text).strip()
                if not text:
                    continue

                blocks.append({
                    "text": text,
                    "bbox": [float(v) for v in block.get("bbox", (0, 0, 0, 0))],
                    "font_size": max(font_sizes, default=0.0),
                    "avg_font_size": (
                        sum(font_sizes) / len(font_sizes) if font_sizes else 0.0
                    ),
                    "is_bold": any(bold_flags),
                    "font_names": sorted(set(font_names)),
                    "block_number": block_number,
                })

            pages.append({
                "source": pdf_path.name,
                "page": page_number,
                "width": float(page.rect.width),
                "height": float(page.rect.height),
                "blocks": blocks,
                # Retain plain page text for compatibility and debugging.
                "text": "\n".join(block["text"] for block in blocks),
            })

    print(f"Successfully extracted {len(pages)} pages.")
    return pages


def extract_text_from_pdf(pdf_path):
    """Backward-compatible page-text extraction function."""
    layout_pages = extract_pdf_layout(pdf_path)
    return [
        {
            "source": page["source"],
            "page": page["page"],
            "text": page["text"],
        }
        for page in layout_pages
        if page["text"].strip()
    ]
