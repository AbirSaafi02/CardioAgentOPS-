
from pathlib import Path
import pymupdf4llm


def extract_pdf_to_markdown(pdf_path: str) -> list[dict]:
    """
    Extract a PDF into Markdown pages while preserving
    page information for document traceability.
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("The provided file must be a PDF.")

    extracted_pages = pymupdf4llm.to_markdown(
        str(path),
        page_chunks=True
    )

    pages = []

    for page_number, page_data in enumerate(extracted_pages, start=1):
        markdown_text = page_data.get("text", "").strip()

        if not markdown_text:
            continue

        pages.append({
            "text": markdown_text,
            "metadata": {
                "source": path.name,
                "page": page_number
            }
        })

    return pages
