import json
import uuid
from pathlib import Path

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models


# Configuration
DATASET_PATH = Path("rag_engine/data/processed/esc_documents.jsonl")

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "esc_guidelines"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_SIZE = 384

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 32


def load_documents():
    """Load processed ESC documents from JSONL."""
    documents = []

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                documents.append(json.loads(line))

    return documents


def split_text(text):
    """Split long documents into overlapping text chunks."""
    text = text.strip()

    if len(text) <= CHUNK_SIZE:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):
            split_position = text.rfind(" ", start, end)

            if split_position > start:
                end = split_position

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


def prepare_chunks(documents):
    """Create chunks while preserving document metadata."""
    chunks = []

    for document in documents:
        content = document.get("content", "").strip()

        if not content:
            continue

        metadata = document.get("metadata", {})
        document_id = document["id"]

        text_chunks = split_text(content)

        for index, chunk in enumerate(text_chunks):
            chunks.append({
                "id": str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{document_id}:{index}"
                    )
                ),
                "document_id": document_id,
                "chunk_index": index,
                "content": chunk,
                "metadata": metadata
            })

    return chunks


def main():
    print("1. Loading ESC documents...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    documents = load_documents()
    print(f"Documents loaded: {len(documents)}")

    print("\n2. Applying chunking...")
    chunks = prepare_chunks(documents)
    print(f"Total chunks: {len(chunks)}")

    print("\n3. Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    dimension = model.get_sentence_embedding_dimension()

    if dimension != VECTOR_SIZE:
        raise ValueError(
            f"Expected {VECTOR_SIZE} dimensions, got {dimension}"
        )

    print(f"Model loaded: {MODEL_NAME}")
    print(f"Embedding dimension: {dimension}")

    print("\n4. Connecting to Qdrant...")
    client = QdrantClient(url=QDRANT_URL)

    if client.collection_exists(COLLECTION_NAME):
        print("Existing collection found. Recreating it...")
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )

    print(f"Collection created: {COLLECTION_NAME}")

    print("\n5. Generating embeddings...")

    texts = [chunk["content"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print(f"Embeddings generated: {len(embeddings)}")

    print("\n6. Indexing chunks in Qdrant...")

    for start in range(0, len(chunks), BATCH_SIZE):
        batch_chunks = chunks[start:start + BATCH_SIZE]
        batch_embeddings = embeddings[start:start + BATCH_SIZE]

        points = []

        for chunk, embedding in zip(
            batch_chunks,
            batch_embeddings
        ):
            payload = {
                "content": chunk["content"],
                "document_id": chunk["document_id"],
                "chunk_index": chunk["chunk_index"],
                **chunk["metadata"]
            }

            points.append(
                models.PointStruct(
                    id=chunk["id"],
                    vector=embedding.tolist(),
                    payload=payload
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )

        print(
            f"Indexed {min(start + BATCH_SIZE, len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    print("\n7. Verifying Qdrant collection...")

    count = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    )

    collection_info = client.get_collection(COLLECTION_NAME)

    print(f"Collection: {COLLECTION_NAME}")
    print(f"Indexed points: {count.count}")
    print(f"Vector size: {collection_info.config.params.vectors.size}")
    print(f"Distance: Cosine")

    print("\nRAG indexing completed successfully!")


if __name__ == "__main__":
    main()
