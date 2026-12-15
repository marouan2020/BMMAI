
from app.ingestion.document_loader import load_pdf
from app.ingestion.text_splitter import split_text
from app.retrieval.embedding import generate_embedding
from app.database.chroma import add_chunks

PDF_PATH = "documents/guide-en-drupal.pdf"

pages = load_pdf(PDF_PATH)

print(f"PDF pages extracted: {len(pages)}")

all_chunks = []
all_embeddings = []
all_metadatas = []
all_ids = []

for page in pages:
    chunks = split_text(page["text"])

    for index, chunk in enumerate(chunks):
        chunk_id = (
            f"{page['source']}_"
            f"p{page['page']}_c{index}"
        )

        embedding = generate_embedding(chunk)

        all_chunks.append(chunk)
        all_embeddings.append(embedding)

        all_metadatas.append({
            "source": page["source"],
            "page": page["page"],
            "chunk": index
        })

        all_ids.append(chunk_id)

count = add_chunks(
    chunks=all_chunks,
    embeddings=all_embeddings,
    metadatas=all_metadatas,
    ids=all_ids
)

print(f"\nSuccessfully indexed {count} chunks!")
