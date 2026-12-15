
from app.retrieval.embedding import generate_embedding
from app.database.chroma import search_chunks
from app.generation.ollama_generator import generate_answer


def ask_rag(question: str, n_results: int = 5) -> dict:
    """
    Answer a question using the indexed documents.

    Workflow:
        1. Generate question embedding with BGE-M3.
        2. Retrieve relevant chunks from ChromaDB.
        3. Build the documentary context.
        4. Generate an answer with BMMAI.
        5. Return the answer and document references.
    """

    if not question or not question.strip():
        raise ValueError("La question ne peut pas être vide.")

    # 1. Generate embedding
    query_embedding = generate_embedding(question)

    # 2. Retrieve relevant chunks
    results = search_chunks(
        query_embedding=query_embedding,
        n_results=n_results
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not documents:
        return {
            "question": question,
            "answer": (
                "Aucun passage documentaire n'a été trouvé "
                "pour répondre à cette question."
            ),
            "sources": []
        }

    # 3. Build context and source references
    context_parts = []
    sources = []

    for index, document in enumerate(documents):
        metadata = metadatas[index] or {}

        source = metadata.get("source", "Document inconnu")
        page = metadata.get("page")

        context_parts.append(
            f"""
SOURCE : {source}
PAGE : {page if page is not None else "Non renseignée"}

CONTENU :
{document}
"""
        )

        sources.append({
            "document": source,
            "page": page,
            "distance": distances[index]
        })

    context = "\n\n---\n\n".join(context_parts)

    # 4. Generate answer with BMMAI
    answer = generate_answer(
        question=question,
        context=context
    )

    # 5. Return answer and sources
    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }
