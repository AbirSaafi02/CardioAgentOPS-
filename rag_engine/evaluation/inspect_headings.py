from pathlib import Path
import pymupdf4llm
import re

PDF_PATH = Path(
    "vector-db/data/esc/ESC_2025_Valvular_Heart_Disease.pdf"
)

pages = pymupdf4llm.to_markdown(
    str(PDF_PATH),
    page_chunks=True
)

print("\n========== EXTRACTED HEADINGS ==========\n")

for page_number, page_data in enumerate(pages, start=1):

    if page_number < 70:
        continue

    text = page_data.get("text", "")

    headings = [
        line.strip()
        for line in text.splitlines()
        if re.match(r"^\s{0,3}#{1,6}\s+", line)
    ]

    if headings:
        print(f"\n--- PDF PAGE {page_number} ---")

        for heading in headings:
            print(heading)


print("\n========== REFERENCES DISTRIBUTION ==========\n")

from rag_engine.processing.section_detector import detect_sections

extracted_pages = []

for page_number, page_data in enumerate(pages, start=1):
    text = page_data.get("text", "").strip()

    if text:
        extracted_pages.append({
            "text": text,
            "metadata": {
                "source": PDF_PATH.name,
                "page": page_number
            }
        })

blocks = detect_sections(extracted_pages)

references_by_page = {}

for block in blocks:
    section_path = block["metadata"].get("section_path", [])

    if any("References" in section for section in section_path):
        page = block["metadata"].get("pdf_page")
        references_by_page[page] = references_by_page.get(page, 0) + 1

for page, count in sorted(references_by_page.items()):
    print(f"Page {page}: {count} blocks")

print(f"\nTotal reference blocks: {sum(references_by_page.values())}")