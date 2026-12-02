from pathlib import Path
from collections import Counter
import pymupdf4llm

from rag_engine.processing.section_detector import detect_sections


PDF_PATH = Path(
    "vector-db/data/esc/ESC_2025_Valvular_Heart_Disease.pdf"
)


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

    section_counts = Counter()
    page_counts = Counter()

    for block in blocks:

        metadata = block.get("metadata", {})

        section_path = metadata.get("section_path", [])
        section = " > ".join(section_path) if section_path else "NO SECTION"

        section_counts[section] += 1
        page_counts[metadata.get("pdf_page")] += 1

    print("\n===== TOP 40 SECTIONS =====")

    for section, count in section_counts.most_common(40):
        print(f"{count:4} | {section}")

    print("\n===== BLOCKS PER PAGE =====")

    for page, count in sorted(page_counts.items()):
        print(f"Page {page:3} | {count} blocks")


if __name__ == "__main__":
    main()