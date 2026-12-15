
import hashlib
from pathlib import Path

from app.ingestion.document_loader import load_pdf
from app.ingestion.text_splitter import split_text
from app.retrieval.embedding import generate_embedding
from app.database.chroma import get_collection, add_chunks


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = PROJECT_ROOT / "documents"

# Processing configuration
CHUNK_SIZE = 3000
CHUNK_OVERLAP = 300
EMBEDDING_BATCH_SIZE = 32


def calculate_file_hash(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a document."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def index_pdf(pdf_path: Path) -> int:
    """Extract, split, embed and index one PDF."""

    collection = get_collection()

    source = pdf_path.name
    file_hash = calculate_file_hash(pdf_path)

    # Check whether the document is already indexed
    existing = collection.get(
        where={"source": source},
        include=["metadatas"]
    )

    existing_ids = existing.get("ids", [])
    existing_metadatas = existing.get("metadatas") or []

    if existing_ids:
        hashes = {
            metadata.get("file_hash")
            for metadata in existing_metadatas
        }

        if hashes == {file_hash}:
            print(f"[SKIP] {source} - already indexed")
            return 0

    print(f"\n[READ] {source}")

    # Extract text page by page
    pages = load_pdf(str(pdf_path))

    chunks = []
    metadatas = []
    ids = []
    embeddings = []

    # Split every page into chunks
    for page in pages:
        page_chunks = split_text(
            page["text"],
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP
        )

        for chunk_index, chunk in enumerate(page_chunks):

            chunk_id = hashlib.sha256(
                f"{source}:{file_hash}:{page['page']}:{chunk_index}".encode()
            ).hexdigest()

            chunks.append(chunk)

            metadatas.append({
                "source": source,
                "page": page["page"],
                "file_hash": file_hash,
                "chunk_index": chunk_index
            })

            ids.append(chunk_id)

    print(f"[INFO] Extracted {len(chunks)} chunks")

    # Generate embeddings in batches
    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start:start + EMBEDDING_BATCH_SIZE]

        for chunk in batch:
            embeddings.append(generate_embedding(chunk))

        print(
            f"[EMBED] {min(start + len(batch), len(chunks))}"
            f"/{len(chunks)}"
        )

    # Replace previous document version only after successful processing
    if existing_ids:
        collection.delete(
            where={"source": source}
        )
        print(f"[UPDATE] Previous version removed: {source}")

    if chunks:
        add_chunks(
            chunks=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )

    print(f"[DONE] {source}: {len(chunks)} chunks indexed")

    return len(chunks)


def index_documents() -> None:
    """Index all PDF documents in the documents directory."""

    if not DOCUMENTS_DIR.exists():
        raise FileNotFoundError(
            f"Documents directory not found: {DOCUMENTS_DIR}"
        )

    pdf_files = sorted(DOCUMENTS_DIR.rglob("*.pdf"))

    if not pdf_files:
        print("[INFO] No PDF documents found.")
        return

    print("=" * 55)
    print("BMMAI - DOCUMENT INDEXER")
    print("=" * 55)

    print(f"Documents directory: {DOCUMENTS_DIR}")
    print(f"PDF files found: {len(pdf_files)}")

    total_chunks = 0
    indexed_files = 0
    skipped_files = 0
    failed_files = 0

    for pdf_path in pdf_files:
        try:
            result = index_pdf(pdf_path)

            if result > 0:
                indexed_files += 1
                total_chunks += result
            else:
                skipped_files += 1

        except Exception as error:
            failed_files += 1
            print(f"[ERROR] {pdf_path.name}: {error}")

    print("\n" + "=" * 55)
    print("INDEXING SUMMARY")
    print("=" * 55)
    print(f"Files found:   {len(pdf_files)}")
    print(f"Files indexed: {indexed_files}")
    print(f"Files skipped: {skipped_files}")
    print(f"Files failed:  {failed_files}")
    print(f"New chunks:    {total_chunks}")
    print(f"Total chunks:  {get_collection().count()}")
    print("=" * 55)


if __name__ == "__main__":
    index_documents()
