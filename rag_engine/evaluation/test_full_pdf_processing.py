from pathlib import Path
import pymupdf4llm

from rag_engine.processing.section_detector import detect_sections
from rag_engine.processing.paragraph_processor import (
    clean_paragraph,
    is_markdown_table,
    build_paragraph_documents
)


PDF_PATH = Path(
    "vector-db/data/esc/ESC_2025_Valvular_Heart_Disease.pdf"
)


def main():

    if not PDF_PATH.exists():
        print(f"PDF not found: {PDF_PATH}")
        return

    print("1. Extracting PDF pages...")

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

    print(f"Pages extracted: {len(pages)}")

    print("\n2. Detecting sections and blocks...")

    blocks = detect_sections(pages)

    print(f"Total detected blocks: {len(blocks)}")

    print("\n3. Analyzing blocks...")

    table_blocks = sum(
        is_markdown_table(
            clean_paragraph(block.get("text", ""))
        )
        for block in blocks
    )

    print(f"Markdown table blocks detected: {table_blocks}")

    print("\n4. Building paragraph documents...")

    documents = build_paragraph_documents(blocks)

    print(f"Total paragraph documents: {len(documents)}")

    ids = [doc["id"] for doc in documents]

    print(f"Unique IDs: {len(set(ids))}")
    print(f"Duplicate IDs: {len(ids) - len(set(ids))}")

    missing_sections = sum(
        not doc["metadata"].get("section_path")
        for doc in documents
    )

    print(f"Documents without section path: {missing_sections}")

    print("\n5. Sample documents:")

    for index, doc in enumerate(documents[:5], start=1):

        print(f"\n--- Document {index} ---")
        print("ID:", doc["id"][:16])
        print("Page:", doc["metadata"]["pdf_page"])
        print("Section:", doc["metadata"]["section_path"])
        print("Content:")
        print(doc["content"][:500])

    print("\nProcessing evaluation completed.")


if __name__ == "__main__":
    main()