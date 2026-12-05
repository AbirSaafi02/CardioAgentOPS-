from collections import Counter
from statistics import mean

from rag_engine.processing.section_detector import detect_sections
from pathlib import Path
import pymupdf4llm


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

    lengths = [
        len(block["text"])
        for block in blocks
        if block.get("text", "").strip()
    ]

    print("\n===== BLOCK LENGTH ANALYSIS =====")

    print("Total blocks:", len(lengths))
    print("Minimum characters:", min(lengths))
    print("Average characters:", round(mean(lengths), 2))
    print("Maximum characters:", max(lengths))

    print("\n===== BLOCK SIZE DISTRIBUTION =====")

    ranges = {
        "Under 200 characters": 0,
        "200 - 500 characters": 0,
        "500 - 1000 characters": 0,
        "1000 - 2000 characters": 0,
        "Over 2000 characters": 0
    }

    for length in lengths:

        if length < 200:
            ranges["Under 200 characters"] += 1
        elif length < 500:
            ranges["200 - 500 characters"] += 1
        elif length < 1000:
            ranges["500 - 1000 characters"] += 1
        elif length < 2000:
            ranges["1000 - 2000 characters"] += 1
        else:
            ranges["Over 2000 characters"] += 1

    for label, count in ranges.items():
        print(f"{label}: {count}")

    print("\n===== TOP 10 LONGEST BLOCKS =====")

    sorted_blocks = sorted(
        blocks,
        key=lambda block: len(block.get("text", "")),
        reverse=True
    )

    for index, block in enumerate(sorted_blocks[:10], start=1):

        print(f"\nBlock {index}")
        print("Length:", len(block["text"]))
        print("Page:", block["metadata"].get("pdf_page"))
        print("Section:", block["metadata"].get("section"))
        print("Preview:", block["text"][:250].replace("\n", " "))


if __name__ == "__main__":
    main()