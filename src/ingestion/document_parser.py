def build_document_structure(elements):
    """
    Organize detected elements into a simple ordered representation.
    This intentionally avoids assuming one fixed document template.
    """
    sections = []
    current = {
        "title": "Front Matter",
        "elements": [],
        "source": None,
    }

    def flush():
        if current["elements"]:
            sections.append({
                "title": current["title"],
                "source": current["source"],
                "elements": list(current["elements"]),
            })

    for element in elements:
        kind = element["element_type"]

        if kind == "page_number":
            continue

        if kind == "heading":
            flush()
            current["title"] = element["text"].strip()
            current["source"] = element["source"]
            current["elements"] = [element]
            continue

        if current["source"] is None:
            current["source"] = element["source"]

        current["elements"].append(element)

    flush()
    return sections
