
from app.generation.ollama_generator import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    ENV_FILE
)

print("ENV file:", ENV_FILE)
print("ENV exists:", ENV_FILE.exists())
print("Ollama URL:", OLLAMA_BASE_URL)
print("Ollama Model:", OLLAMA_MODEL)
