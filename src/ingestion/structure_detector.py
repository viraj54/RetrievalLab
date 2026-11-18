import re
import statistics


# Common headings are hints, not mandatory document templates.
KNOWN_HEADINGS = {
    "abstract", "introduction", "background", "related work",
    "literature review", "methodology", "methods", "materials and methods",
    "proposed method", "system design", "implementation", "experiments",
    "experimental setup", "results", "results and discussion", "discussion",
    "conclusion", "conclusions", "future work", "acknowledgment",
    "acknowledgements", "references", "bibliography", "appendix",
    "contents", "table of contents", "executive summary", "overview",
}

NUMBERED_HEADING = re.compile(
    r"^(?:(?:chapter|section)\s+)?"
    r"(?:\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z])"
    r"[\).:]?\s+\S.{0,100}$",
    re.IGNORECASE,
)
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d+(?:\s+of\s+\d+)?$", re.I)
BULLET = re.compile(r"^(?:[•●▪◦‣*-]|\d+[.)]|[a-zA-Z][.)])\s+")


def _clean(text):
    return re.sub(r"\s+", " ", text).strip()


def _is_heading_candidate(text, block, median_font):
    clean = _clean(text)
    if not clean or len(clean) > 140:
        return False

    normalized = clean.lower().strip(" .:")
    if normalized in KNOWN_HEADINGS:
        return True

    if NUMBERED_HEADING.match(clean):
        return True

    # Layout signal: visibly larger or bold, short text, not sentence-like.
    larger = block["font_size"] >= median_font * 1.18 if median_font else False
    sentence_like = clean.endswith((".", ",", ";")) or len(clean.split()) > 18
    return (larger or block["is_bold"]) and not sentence_like



def _canonical_heading(text):
    clean = _clean(text).strip(" .:")
    clean = re.sub(r"^(?:(?:chapter|section)\s+)?", "", clean, flags=re.I)
    clean = re.sub(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z])[\).:]?\s+", "", clean, flags=re.I)
    return clean.lower().strip(" .:")


def detect_document_structure(pages):
    """
    Convert layout pages into ordered elements.
    Uses layout + textual heuristics and keeps uncertain content as paragraphs.
    """
    elements = []
    current_section = "Document"
    title_found = False
    front_matter_open = True

    for page in pages:
        blocks = page.get("blocks", [])
        sizes = [b["font_size"] for b in blocks if b["font_size"] > 0]
        median_font = statistics.median(sizes) if sizes else 0
        page_height = page.get("height", 0)

        for block in blocks:
            raw_text = block["text"].strip()
            text = _clean(raw_text)
            if not text:
                continue

            y0 = block["bbox"][1] if block.get("bbox") else 0

            if PAGE_NUMBER.match(text):
                element_type = "page_number"

            # Detect the first prominent first-page title before generic heading
            # detection, so a large/bold title is not mistaken for a section.
            elif (
                page["page"] == 1
                and not title_found
                and block["font_size"] >= median_font * 1.15
                and len(text) < 220
            ):
                element_type = "title"
                title_found = True

            elif EMAIL.search(text):
                element_type = "author_metadata" if front_matter_open else "paragraph"

            elif BULLET.match(text):
                element_type = "list_item"

            elif _is_heading_candidate(text, block, median_font):
                element_type = "heading"

            elif (
                front_matter_open
                and page["page"] == 1
                and page_height
                and y0 < page_height * 0.52
                and len(text.split()) <= 18
                and not text.endswith((".", "!", "?"))
            ):
                element_type = "author_metadata"

            else:
                element_type = "paragraph"

            if element_type == "heading":
                canonical = _canonical_heading(text)
                current_section = text

                if canonical in {"abstract"}:
                    current_section = "Abstract"
                    front_matter_open = False
                elif canonical in {"references", "bibliography"}:
                    current_section = "References"
                    front_matter_open = False
                elif canonical in {
                    "introduction", "contents", "table of contents",
                    "executive summary", "overview"
                }:
                    front_matter_open = False

            if element_type == "paragraph" and current_section == "Abstract":
                element_type = "abstract_text"

            elements.append({
                "source": page["source"],
                "page": page["page"],
                "text": raw_text,
                "element_type": element_type,
                "section": current_section,
                "bbox": block.get("bbox"),
                "font_size": block.get("font_size", 0.0),
                "is_bold": block.get("is_bold", False),
            })

    if elements and not any(e["element_type"] == "title" for e in elements):
        for element in elements:
            if element["page"] == 1 and element["element_type"] not in {
                "page_number", "author_metadata"
            }:
                element["element_type"] = "title"
                break

    return elements
