import re
import hashlib


def clean_paragraph(text: str) -> str:
    """
    Normalize whitespace while preserving paragraph
    and bullet-list structure.
    """

    lines = []

    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()

        if line:
            lines.append(line)

    return "\n".join(lines).strip()


def is_markdown_table(text: str) -> bool:
    """
    Detect Markdown tables to avoid processing them
    as ordinary paragraphs.
    """

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if len(lines) < 2:
        return False

    pipe_lines = sum("|" in line for line in lines)

    separator_lines = sum(
        bool(re.match(r"^\|?[\s:|-]+\|?$", line))
        and "-" in line
        for line in lines
    )

    return (
        pipe_lines >= 2
        and separator_lines >= 1
    )


def is_valid_paragraph(text: str) -> bool:
    """
    Reject empty blocks and obvious page-number artifacts.
    """

    if not text:
        return False

    # Reject blocks containing only page numbers.
    if re.fullmatch(r"[\d\s]+", text):
        return False

    # Reject blocks containing only Markdown image syntax.
    if re.fullmatch(r"!\[[^\]]*\]\([^)]*\)", text):
        return False

    return True


def build_paragraph_documents(
    blocks: list[dict]
) -> list[dict]:
    """
    Convert section-aware text blocks into
    standardized RAG paragraph documents.
    """

    documents = []

    for index, block in enumerate(blocks):

        raw_text = block.get("text", "")
        content = clean_paragraph(raw_text)

        if not is_valid_paragraph(content):
            continue

        if is_markdown_table(content):
            continue

        block_metadata = block.get("metadata", {})

        source = block_metadata.get("source")
        pdf_page = block_metadata.get("pdf_page")
        section = block_metadata.get("section")
        section_path = block_metadata.get("section_path", [])

        # Exclude non-clinical sections.
        excluded_sections = [
            "references",
            "table of contents",
            "tables of recommendations",
            "abbreviations and acronyms"
        ]

        if any(
            excluded in item.lower()
            for item in section_path
            for excluded in excluded_sections
        ):
            continue

        # Include section context in the searchable content.
        section_context = " > ".join(section_path)

        formatted_content = (
            f"Section: {section_context}\n"
            f"Content: {content}"
        )

        # Stable ID based on source, page, position and content.
        unique_text = (
            f"{source}|{pdf_page}|{index}|{content}"
        )

        document_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        metadata = {
            "content_type": "paragraph",
            "source": source,
            "pdf_page": pdf_page,
            "section": section,
            "section_path": section_path,
            "block_index": index
        }

        documents.append({
            "id": document_id,
            "content": formatted_content,
            "metadata": metadata
        })

    return documents