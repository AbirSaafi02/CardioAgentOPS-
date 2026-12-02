import asyncio
import json

from llm_client import LLMClient
from prompts import CARDIOLOGIST_PROMPT
from schemas import AnalystOutput, CardiologistOutput
from rag_engine.retrieval.retriever import ESCGuidelineRetriever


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
     top_k=5
)
    # 2. Préparation des données pour le LLM
    analyst_data = analyst.model_dump()

    documents_data = [
        {
            "content": doc.get("content", ""),
            "score": doc.get("score"),
            "document_id": doc.get("document_id"),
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

Return only a valid JSON object matching this structure:
{{
    "evidence_summary": "string",
    "relevant_sources": [
        {{
            "content": "string",
            "score": 0.0,
            "document_id": "string",
            "chunk_index": 0,
            "section_path": "string",
            "pdf_page": 1,
            "content_type": "string"
        }}
    ],
    "evidence_limitations": ["string"]
}}
"""

    # 4. Génération et validation de la réponse
    result = await llm.generate_structured(
        prompt=prompt,
        schema=CardiologistOutput
    )

    return result
