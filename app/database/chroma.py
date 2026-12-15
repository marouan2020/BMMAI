
from pathlib import Path

import chromadb

# Persistent database directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_PATH = PROJECT_ROOT / "chroma_db"

COLLECTION_NAME = "bmm_ai_knowledge"


def get_collection():
    """
    Connect to the persistent ChromaDB collection.
    """

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def add_chunks(
    chunks: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
    ids: list[str]
):
    """
    Store document chunks and their embeddings.
    """

    if not (
        len(chunks) == len(embeddings)
        == len(metadatas) == len(ids)
    ):
        raise ValueError("All lists must have the same length.")

    if not chunks:
        return

    collection = get_collection()

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(chunks)


def search_chunks(
    query_embedding: list[float],
    n_results: int = 3
):
    """
    Search for the most relevant document chunks.
    """

    collection = get_collection()

    if collection.count() == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    return results
