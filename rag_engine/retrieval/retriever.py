
import os
import logging

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


# Configuration
QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333"
)

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "esc_guidelines"
)

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

TOP_K = 5
logger = logging.getLogger("rag-engine.retriever")


class ESCGuidelineRetriever:

    def __init__(self):
        logger.info("Loading embedding model: %s", MODEL_NAME)

        self.model = SentenceTransformer(MODEL_NAME)

        self.client = QdrantClient(url=QDRANT_URL)

        # This read-only request validates the configured persistent collection
        # at startup; it never recreates or modifies collection contents.
        collection = self.client.get_collection(COLLECTION_NAME)
        logger.info(
            "Connected to Qdrant %s; collection=%s, points=%s",
            QDRANT_URL,
            COLLECTION_NAME,
            collection.points_count,
        )

    def retrieve(self, question, top_k=TOP_K):
        """
        Retrieve relevant ESC guideline chunks.
        """

        query_vector = self.model.encode(
            question,
            normalize_embeddings=True
        ).tolist()

        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            with_payload=True
        )

        retrieved_documents = []

        for point in results.points:
            payload = point.payload or {}

            retrieved_documents.append({
                "content": payload.get("content", ""),
                "score": point.score,
                "document_id": payload.get("document_id"),
                "chunk_index": payload.get("chunk_index"),
                "section_path": payload.get("section_path"),
                "pdf_page": payload.get("pdf_page"),
                "content_type": payload.get("content_type")
            })

        return retrieved_documents

    def close(self):
        self.client.close()
