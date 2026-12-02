from pathlib import Path
import pymupdf


def extract_tables(pdf_path: str, page_number: int) -> list[dict]:
    """
    Extract tables from a PDF page using PyMuPDF native
    table detection.
    page_number is 1-based.
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(path)

    tables_found = []

    with pymupdf.open(path) as document:

        if page_number < 1 or page_number > len(document):
            raise ValueError("Invalid PDF page number")

        page = document[page_number - 1]
        finder = page.find_tables()

        for index, table in enumerate(finder.tables):

            rows = table.extract()

            if not rows:
                continue

            tables_found.append({
                "table_index": index,
                "pdf_page": page_number,
                "bbox": table.bbox,
                "rows": rows
            })

    return tables_found
