"""
Shared singletons for the embedding model and ChromaDB client/collection.

Previously ingest.py and retriever.py each loaded their own copy of the
sentence-transformer model and their own Chroma client. That doubled memory
usage and startup time for no benefit, since both modules need the exact
same model and collection. Centralizing it here also lets us pin the
collection's distance metric explicitly (cosine), so the confidence score
math in retriever.py is meaningful instead of depending on Chroma's default.
"""

import chromadb
from sentence_transformers import SentenceTransformer

_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
_CHROMA_PATH = "./chroma_db"
_COLLECTION_NAME = "documents"

_model = None
_client = None
_collection = None


def get_embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(_EMBEDDING_MODEL_NAME)
    return _model


def get_chroma_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=_CHROMA_PATH)
    return _client


def get_collection():
    global _collection
    if _collection is None:
        client = get_chroma_client()
        # Explicitly pin cosine distance so confidence-score math downstream
        # (1 - distance) is well-defined. Without this, Chroma's default
        # metric can vary and silently produce meaningless scores.
        _collection = client.get_or_create_collection(
            _COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
    return _collection
