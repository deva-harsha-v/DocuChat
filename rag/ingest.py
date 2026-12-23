import fitz  # pymupdf
import re
import textwrap
from rag.shared import get_embedding_model, get_collection

model = get_embedding_model()
collection = get_collection()


def _split_sentences(text):
    """Lightweight sentence splitter (avoids cutting mid-word/mid-sentence)."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text, chunk_size=500, overlap=100):
    """
    Split text into overlapping chunks along sentence boundaries. Long
    sentences are wrapped between words, and the overlap keeps whole words.
    Only a single word longer than the limit is ever cut.
    """
    limit = max(1, chunk_size - overlap - 1)
    units = []
    for sentence in _split_sentences(text):
        units.extend(textwrap.wrap(sentence, limit, break_on_hyphens=False))

    chunks, current = [], ""
    for unit in units:
        if current and len(current) + 1 + len(unit) > chunk_size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            # Drop a partial first word from the overlap
            if current[-overlap - 1:-overlap] not in ("", " "):
                tail = tail.partition(" ")[2]
            current = tail
        current = f"{current} {unit}".strip()

    if current:
        chunks.append(current)
    return chunks


def ingest_pdf(filepath, doc_id, filename):
    """Extract text from PDF page-by-page, chunk it, embed and store in ChromaDB,
    keeping track of which page each chunk came from."""
    doc = fitz.open(filepath)

    chunk_records = []  # (chunk_text, page_number)
    for page_num, page in enumerate(doc, start=1):
        page_text = page.get_text()
        if not page_text.strip():
            continue
        for chunk in chunk_text(page_text):
            chunk_records.append((chunk, page_num))
    doc.close()

    if not chunk_records:
        return 0

    chunks = [c for c, _ in chunk_records]
    pages = [p for _, p in chunk_records]

    embeddings = model.encode(chunks).tolist()

    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {"source": filename, "doc_id": doc_id, "chunk": i, "page": pages[i]}
        for i in range(len(chunks))
    ]

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas
    )

    return len(chunks)


def list_documents():
    """Return list of unique documents indexed, with chunk/page counts."""
    try:
        results = collection.get(include=["metadatas"])
        info = {}
        for meta in results["metadatas"]:
            doc_id = meta.get("doc_id")
            if not doc_id:
                continue
            entry = info.setdefault(doc_id, {
                "doc_id": doc_id,
                "filename": meta.get("source", doc_id),
                "chunk_count": 0,
                "pages": set()
            })
            entry["chunk_count"] += 1
            if meta.get("page"):
                entry["pages"].add(meta["page"])
        return [
            {
                "doc_id": v["doc_id"],
                "filename": v["filename"],
                "chunk_count": v["chunk_count"],
                "page_count": len(v["pages"])
            }
            for v in info.values()
        ]
    except Exception:
        return []


def delete_document(doc_id):
    """Delete all chunks for a given doc_id."""
    results = collection.get(where={"doc_id": doc_id}, include=["metadatas"])
    ids_to_delete = results["ids"]
    if ids_to_delete:
        collection.delete(ids=ids_to_delete)
    return len(ids_to_delete)


def get_total_chunks():
    """Return total number of chunks indexed."""
    try:
        return collection.count()
    except Exception:
        return 0
