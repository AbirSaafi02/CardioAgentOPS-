from pathlib import Path
from collections import Counter
import re
import pymupdf4llm

from rag_engine.processing.section_detector import detect_sections

PDF_PATH = Path(
    "vector-db/data/esc/ESC_2025_Valvular_Heart_Disease.pdf"
)

def classify_block(text):

    lines = [line.strip() for line in text.splitlines() if line.strip()]

    pipe_lines = sum("|" in line for line in lines)
    pipe_count = text.count("|")

    has_table_separator = any(
        re.match(r"^\|?[\s:|-]+\|?$", line) and "-" in line
        for line in lines
    )

    has_toc_dots = bool(
        re.search(r"\.{4,}|…{2,}", text)
    )

    if pipe_lines >= 2 or pipe_count >= 5:
        return "possible_table"

    if has_toc_dots:
        return "possible_table_of_contents"

    if len(lines) > 5 and "abbreviations" in text.lower():
        return "possible_abbreviations"

    if has_table_separator:
        return "possible_table"

    return "other"

def main():

    extracted_pages = pymupdf4llm.to_markdown(
        str(PDF_PATH),
        page_chunks=True
    )

    pages = []

    for index, page in enumerate(extracted_pages):
        metadata = page.get("metadata", {})

        pages.append({
            "text": page.get("text", ""),
            "metadata": {
                "source": PDF_PATH.name,
                "pdf_page": metadata.get("page", index + 1)
            }
        })

    blocks = detect_sections(pages)

    categories = Counter()
    suspicious = []

    for index, block in enumerate(blocks):

        text = block.get("text", "")
        category = classify_block(text)

        categories[category] += 1

        if category != "other":
            suspicious.append({
                "index": index,
                "category": category,
                "page": block["metadata"].get("pdf_page"),
                "section": block["metadata"].get("section"),
                "text": text
            })

    print("\n===== BLOCK CLASSIFICATION =====")

    for category, count in categories.items():
        print(f"{category}: {count}")

    print("\n===== SUSPICIOUS BLOCKS =====")
    print("Total:", len(suspicious))

    for item in suspicious[:30]:

        print("\n------------------------------")
        print("Block index:", item["index"])
        print("Type:", item["category"])
        print("Page:", item["page"])
        print("Section:", item["section"])
        print("Content:")
        print(item["text"][:600])

if __name__ == "__main__":
    main()