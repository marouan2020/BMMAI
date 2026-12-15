
from app.retrieval.embedding import generate_embedding
from app.database.chroma import add_chunks, search_chunks

# Sample knowledge documents
documents = [
    "Drupal 11 permet de créer des événements personnalisés avec Event Subscribers.",
    "Un Event Subscriber Drupal utilise Symfony EventDispatcher.",
    "ChromaDB est une base de données vectorielle utilisée pour stocker des embeddings."
]

# Generate embeddings using Ollama BGE-M3
embeddings = [
    generate_embedding(document)
    for document in documents
]

# Document metadata
metadatas = [
    {"source": "drupal_guide.pdf", "page": 1},
    {"source": "drupal_guide.pdf", "page": 2},
    {"source": "rag_guide.pdf", "page": 1}
]

# Store in ChromaDB
count = add_chunks(
    chunks=documents,
    embeddings=embeddings,
    metadatas=metadatas,
    ids=["test_001", "test_002", "test_003"]
)

print(f"\n{count} chunks indexed successfully!")

# Search
question = "Comment fonctionne un Event Subscriber dans Drupal ?"

query_embedding = generate_embedding(question)

results = search_chunks(
    query_embedding=query_embedding,
    n_results=3
)

print("\n===== SEARCH RESULTS =====")

for i, document in enumerate(results["documents"][0]):
    print(f"\nResult {i + 1}")
    print("Content:", document)
    print("Metadata:", results["metadatas"][0][i])
    print("Distance:", results["distances"][0][i])
