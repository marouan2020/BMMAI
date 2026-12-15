
import os
import requests

from pathlib import Path
from dotenv import load_dotenv

# Project root: E:\AI\bmm-ai-rag
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_FILE, override=True)


OLLAMA_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434"
).rstrip("/")

EMBEDDING_MODEL = os.getenv(
    "OLLAMA_EMBEDDING_MODEL",
    "bge-m3:latest"
)


def generate_embedding(text: str) -> list[float]:
    """
    Generate a vector embedding using Ollama and BGE-M3.
    """

    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": text
        },
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    embedding = data["embeddings"][0]

    if len(embedding) != 1024:
        raise ValueError(
            f"Unexpected embedding dimensions: {len(embedding)}"
        )

    return embedding
