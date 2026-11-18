import re


def _word_count(text):
    return len(text.split())


def chunk_document_sections(
    sections,
    target_words=180,
    max_words=260,
    overlap_words=30,
):
    """
    Create chunks within detected sections.
    Headings and front matter are retained in the chunk text.
    Paragraphs are not split unless a single element exceeds max_words.
    """
    if target_words <= 0 or max_words <= 0:
        raise ValueError("Chunk sizes must be positive.")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be >= 0 and < max_words.")

    chunks = []
    chunk_counter = 0

    for section_index, section in enumerate(sections):
        elements = section["elements"]
        section_title = section["title"]
        source = section["source"]

        # Keep title/author metadata as a dedicated, searchable front-matter chunk.
        front_types = {"title", "author_metadata"}
        front_elements = [
            e for e in elements if e["element_type"] in front_types
        ]
        if front_elements:
            front_text = "\n".join(e["text"] for e in front_elements)
            chunks.append({
                "chunk_id": f"{section_index}_front",
                "source": source,
                "page": front_elements[0]["page"],
                "section": "Front Matter",
                "chunk_type": "front_matter",
                "text": "Document title and author information:\n" + front_text,
            })
            chunk_counter += 1

        content_elements = [
            e for e in elements
            if e["element_type"] not in front_types | {"heading"}
        ]

        # If the section starts with a heading, prepend it to each chunk.
        heading_prefix = (
            elements[0]["text"].strip()
            if elements and elements[0]["element_type"] == "heading"
            else section_title
        )

        current_parts = []
        current_words = 0
        current_page = content_elements[0]["page"] if content_elements else (
            elements[0]["page"] if elements else 1
        )

        def emit(parts, page_number):
            nonlocal chunk_counter
            body = "\n\n".join(parts).strip()
            if not body:
                return
            text = f"Section: {section_title}\n{body}"
            chunks.append({
                "chunk_id": f"{section_index}_{chunk_counter}",
                "source": source,
                "page": page_number,
                "section": section_title,
                "chunk_type": (
                    "references" if section_title.lower() in
                    {"references", "bibliography"} else "section_content"
                ),
                "text": text,
            })
            chunk_counter += 1

        for element in content_elements:
            text = element["text"].strip()
            if not text:
                continue

            words = text.split()
            if len(words) > max_words:
                # Split unusually long blocks while preserving a small overlap.
                if current_parts:
                    emit(current_parts, current_page)
                    current_parts, current_words = [], 0
                step = max_words - overlap_words
                for start in range(0, len(words), step):
                    piece = " ".join(words[start:start + max_words])
                    emit([f"{heading_prefix}\n{piece}"], element["page"])
                    if start + max_words >= len(words):
                        break
                continue

            if current_parts and current_words + len(words) > max_words:
                emit(current_parts, current_page)
                # Carry a small tail of the previous chunk as overlap.
                previous_text = current_parts[-1]
                tail = previous_text.split()[-overlap_words:] if overlap_words else []
                current_parts = [" ".join(tail)] if tail else []
                current_words = len(tail)

            if not current_parts:
                current_page = element["page"]

            current_parts.append(text)
            current_words += len(words)

            if current_words >= target_words:
                emit(current_parts, current_page)
                previous_text = current_parts[-1]
                tail = previous_text.split()[-overlap_words:] if overlap_words else []
                current_parts = [" ".join(tail)] if tail else []
                current_words = len(tail)

        if current_parts:
            emit(current_parts, current_page)

    # Remove empty/near-empty chunks and ensure stable sequential IDs.
    final_chunks = []
    for index, chunk in enumerate(chunks):
        if _word_count(chunk["text"]) < 3:
            continue
        chunk["chunk_id"] = index
        final_chunks.append(chunk)

    return final_chunks


# Backward-compatible original word-window chunker for baseline experiments.
def chunk_pages(pages, chunk_size=150, overlap=30):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    all_chunks = []
    step = chunk_size - overlap

    for page_data in pages:
        words = page_data["text"].split()
        for start in range(0, len(words), step):
            chunk_words = words[start:start + chunk_size]
            if not chunk_words:
                continue
            all_chunks.append({
                "source": page_data["source"],
                "page": page_data["page"],
                "text": " ".join(chunk_words),
            })
            if start + chunk_size >= len(words):
                break

    return all_chunks
