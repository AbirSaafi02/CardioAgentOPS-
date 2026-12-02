import json
from pathlib import Path

import pymupdf4llm

from rag_engine.processing.section_detector import detect_sections
from rag_engine.processing.paragraph_processor import build_paragraph_documents
from rag_engine.processing.table_processor import process_table
from rag_engine.processing.document_builder import build_recommendation_documents
from rag_engine.ingestion.table_extractor import extract_tables


PDF_PATH = Path(
    "vector-db/data/esc/ESC_2025_Valvular_Heart_Disease.pdf"
)

OUTPUT_PATH = Path(
    "rag_engine/data/processed/esc_documents.jsonl"
)


def main():

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    print("1. Extracting PDF...")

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

    print("\n2. Detecting sections...")

    blocks = detect_sections(pages)

    print(f"Blocks detected: {len(blocks)}")

    print("\n3. Building paragraph documents...")

    paragraph_docs = build_paragraph_documents(blocks)

    print(f"Paragraph documents: {len(paragraph_docs)}")

    print("\n4. Extracting clinical tables...")

    recommendation_records = []

    for page_number in range(1, len(pages) + 1):

        tables = extract_tables(str(PDF_PATH), page_number)

        for table in tables:
            records = process_table(table)

            recommendation_records.extend(records)

    recommendation_docs = build_recommendation_documents(
        recommendation_records,
        PDF_PATH.name
    )

    print(f"Recommendation records: {len(recommendation_records)}")
    print(f"Recommendation documents: {len(recommendation_docs)}")

    print("\n5. Combining documents...")

    documents = paragraph_docs + recommendation_docs

    ids = [doc["id"] for doc in documents]

    print(f"Total documents: {len(documents)}")
    print(f"Unique IDs: {len(set(ids))}")
    print(f"Duplicate IDs: {len(ids) - len(set(ids))}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(
                json.dumps(document, ensure_ascii=False) + "\n"
            )

    print(f"\nDataset saved to: {OUTPUT_PATH}")
    print("\nDataset building completed.")


if __name__ == "__main__":
    main()
