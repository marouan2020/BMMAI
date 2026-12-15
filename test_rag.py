
from app.retrieval.rag_service import ask_rag


question = "Qui est Marouan Ben Mansour ?"

result = ask_rag(
    question=question,
    n_results=5
)

print("\n========== BMMAI RAG RESPONSE ==========\n")

print("QUESTION:")
print(result["question"])

print("\nANSWER:")
print(result["answer"])

print("\nSOURCES:")

for source in result["sources"]:
    print(
        f"- Document: {source['document']} | "
        f"Page: {source['page']} | "
        f"Distance: {source['distance']:.4f}"
    )
