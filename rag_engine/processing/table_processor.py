import re


def clean_cell(value):
    """Normalize whitespace without changing medical wording."""
    if value is None:
        return ""

    return re.sub(r"\s+", " ", str(value)).strip()


def process_table(table: dict, section: str = None) -> list[dict]:
    """
    Convert extracted table rows into structured records.

    Expected useful columns:
    0: Recommendations
    2: Class
    3: Level
    """

    records = []
    current_category = None

    for row in table["rows"]:

        cells = [
            clean_cell(cell)
            for cell in row
        ]

        # Skip empty rows and table headers.
        if not any(cells):
            continue

        if cells[0].lower() == "recommendations":
            continue

        # Extract useful columns.
        recommendation = cells[0] if len(cells) > 0 else ""
        category_cell = cells[1] if len(cells) > 1 else ""
        recommendation_class = cells[2] if len(cells) > 2 else ""
        evidence_level = cells[3] if len(cells) > 3 else ""

        # Detect category / subsection rows.
        if not recommendation_class and not evidence_level:

            category = recommendation or category_cell

            if category:
                current_category = category

            continue

        # Validate recommendation classification.
        if recommendation_class not in {
            "I", "IIa", "IIb", "III"
        }:
            continue

        if evidence_level not in {"A", "B", "C"}:
            continue

        if not recommendation:
            continue

        records.append({
            "content_type": "recommendation",
            "section": section,
            "category": current_category,
            "recommendation": recommendation,
            "class": recommendation_class,
            "level": evidence_level,
            "pdf_page": table["pdf_page"],
            "table_index": table["table_index"],
            "raw_cells": row
        })

    return records
