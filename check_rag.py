
from app.database.chroma import get_collection

collection = get_collection()

print("Collection:", collection.name)
print("Documents indexés:", collection.count())

if collection.count() > 0:
    result = collection.peek(limit=2)

    print("\nDocuments:")
    for document, metadata in zip(
        result["documents"],
        result["metadatas"]
    ):
        print("Source:", metadata.get("source"))
        print("Page:", metadata.get("page"))
        print("Contenu:", document[:150])
        print("---")