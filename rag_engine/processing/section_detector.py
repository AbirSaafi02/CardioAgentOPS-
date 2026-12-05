import re


def clean_heading(text: str) -> str:
    """Remove Markdown formatting from a heading."""
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\*\*|__|[*_]", "", text)
    return text.strip()


def detect_sections(pages: list[dict]) -> list[dict]:
    """
    Split extracted Markdown pages into content blocks.
    Each block inherits its current section hierarchy.
    """

    blocks = []
    section_stack = []
    current_source = None

    for page in pages:
        page_text = page["text"]
        page_metadata = page["metadata"]

        current_source = page_metadata.get("source", current_source)
        pdf_page = page_metadata.get("pdf_page",
                                    page_metadata.get("page"))

        lines = page_text.splitlines()
        current_block = []

        def save_block():
            if not current_block:
                return

            content = "\n".join(current_block).strip()

            if content:
                blocks.append({
                    "text": content,
                    "metadata": {
                        "source": current_source,
                        "pdf_page": pdf_page,
                        "section": (
                            section_stack[-1]["title"]
                            if section_stack else None
                        ),
                        "section_path": [
                            item["title"] for item in section_stack
                        ]
                    }
                })

            current_block.clear()

        for line in lines:
            heading_match = re.match(
                r"^\s{0,3}(#{1,6})\s+(.+?)\s*$",
                line
            )

            if heading_match:
                save_block()

                level = len(heading_match.group(1))
                title = clean_heading(heading_match.group(2))

                # Remove headings at the same or deeper level.
                section_stack = [
                    item for item in section_stack
                    if item["level"] < level
                ]

                section_stack.append({
                    "level": level,
                    "title": title
                })

                continue

            if not line.strip():
                save_block()
            else:
                current_block.append(line)

        save_block()

    return blocks
