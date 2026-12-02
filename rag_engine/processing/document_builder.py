
import hashlib


def build_recommendation_documents(
    records: list[dict],
    source_pdf: str
) -> list[dict]:
    """
    Convert extracted recommendations into
    standardized documents for the RAG pipeline.
    """

    documents = []

    for record in records:

        recommendation = record["recommendation"]
        category = record.get("category", "")
        section = record.get("section", "")

        recommendation_class = record["class"]
        evidence_level = record["level"]

        # Content used for semantic search.
        content = (
            f"Section: {section}\n"
            f"Category: {category}\n"
            f"Recommendation: {recommendation}\n"
            f"Class: {recommendation_class}\n"
            f"Evidence level: {evidence_level}"
        )

        # Stable identifier to avoid duplicate documents.
        unique_text = (
            f"{source_pdf}|"
            f"{record['pdf_page']}|"
            f"{record['table_index']}|"
            f"{recommendation}"
        )

        document_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        metadata = {
            "content_type": "recommendation",
            "section": section,
            "category": category,
            "recommendation_class": recommendation_class,
            "evidence_level": evidence_level,
            "pdf_page": record["pdf_page"],
            "table_index": record["table_index"],
            "source": source_pdf
        }

        documents.append({
            "id": document_id,
            "content": content,
            "metadata": metadata
        })

    return documents
