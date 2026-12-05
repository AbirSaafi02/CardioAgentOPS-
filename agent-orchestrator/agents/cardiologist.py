import asyncio
import json
import os

from llm_client import LLMClient
from prompts import CARDIOLOGIST_PROMPT
from schemas import AnalystOutput, CardiologistOutput
from rag_engine.retrieval.retriever import ESCGuidelineRetriever

RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
RAG_MAX_CHARS_PER_SOURCE = int(os.getenv("RAG_MAX_CHARS_PER_SOURCE", "1200"))


async def run_cardiologist(
    analyst: AnalystOutput,
    research_question: str,
    retriever: ESCGuidelineRetriever,
    llm: LLMClient
) -> CardiologistOutput:
    """
    Recherche les passages ESC pertinents dans Qdrant,
    puis les analyse avec le LLM.
    """

    # 1. Récupération des documents depuis Qdrant
    retrieved_documents = await asyncio.to_thread(
     retriever.retrieve,
     research_question,
     top_k=RAG_TOP_K
    )

    # 2. Préparation des données pour le LLM
    analyst_data = analyst.model_dump()

    documents_data = [
        {
            "content": doc.get("content", "")[:RAG_MAX_CHARS_PER_SOURCE],
            "score": doc.get("score"),
            "document_id": doc.get("document_id"),
            "chunk_index": doc.get("chunk_index"),
            "section_path": doc.get("section_path"),
            "pdf_page": doc.get("pdf_page"),
            "content_type": doc.get("content_type")
        }
        for doc in retrieved_documents
    ]

    # 3. Construction du prompt
    prompt = f"""
{CARDIOLOGIST_PROMPT}

ANALYST RESULTS:
{json.dumps(analyst_data, indent=2)}

RESEARCH QUESTION:
{research_question}

RETRIEVED ESC DOCUMENTS:
{json.dumps(documents_data, indent=2, ensure_ascii=False)}

Use only the retrieved documents as evidence.
Preserve the available source references.
If the retrieved evidence is insufficient, state this clearly.

Return concise JSON only. Do not reproduce source passages: the service attaches
the retrieved, traceable source records after validation.
"""

    # 4. Génération et validation de la réponse
    result = await llm.generate_structured(
        prompt=prompt,
        schema=CardiologistOutput
    )

    # Citations come from Qdrant instead of LLM text, avoiding fabricated
    # references and reducing generated tokens.
    return result.model_copy(update={"relevant_sources": documents_data})
