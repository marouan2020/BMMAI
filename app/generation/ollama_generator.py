
import os
import requests

from pathlib import Path
from dotenv import load_dotenv

# Project root: E:\AI\bmm-ai-rag
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_FILE, override=True)


OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434"
).rstrip("/")

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "BMMAI:latest"
)

SYSTEM_PROMPT = """
Tu es BMMAI, un assistant senior spécialisé en Software Engineering.

Tu réponds aux questions en utilisant exclusivement le CONTEXTE
DOCUMENTAIRE fourni par l'utilisateur.

Règles :
1. Ne fabrique jamais d'informations absentes du contexte.
2. Si le contexte ne permet pas de répondre, indique clairement
   que la documentation disponible est insuffisante.
3. Explique les concepts de manière claire et technique.
4. Lorsque tu utilises une information du contexte, indique
   sa source et son numéro de page.
5. Conserve les noms des classes, méthodes, fonctions et services
   tels qu'ils apparaissent dans la documentation.
6. Réponds en français, sauf demande contraire.
"""


def generate_answer(question: str, context: str) -> str:
    """
    Génère une réponse BMMAI à partir d'une question
    et du contexte documentaire récupéré par le RAG.
    """

    if not question.strip():
        raise ValueError("La question ne peut pas être vide.")

    if not context.strip():
        return (
            "Je ne dispose pas de contexte documentaire suffisant "
            "pour répondre à cette question."
        )

    url = f"{OLLAMA_BASE_URL}/api/generate"

    payload = {
        "model": OLLAMA_MODEL,
        "system": SYSTEM_PROMPT,
        "prompt": f"""
CONTEXTE DOCUMENTAIRE :
{context}

QUESTION :
{question}

RÉPONSE :
""",
        "stream": False,
        "options": {
            "temperature": 0.2
        }
    }

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=300
        )

        response.raise_for_status()

        result = response.json()

        answer = result.get("response", "").strip()

        if not answer:
            raise RuntimeError(
                "BMMAI a retourné une réponse vide."
            )

        return answer

    except requests.exceptions.Timeout as error:
        raise RuntimeError(
            "Le serveur Ollama a dépassé le délai d'attente."
        ) from error

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            f"Erreur de communication avec Ollama : {error}"
        ) from error
