import requests
import json
from rank_bm25 import BM25Okapi
from rag.shared import get_embedding_model, get_collection

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"

model = get_embedding_model()
collection = get_collection()


def ask_ollama(prompt):
    """Send prompt to local Ollama instance (non-streaming, used as a fallback)."""
    try:
        response = requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False
        }, timeout=120)
        response.raise_for_status()
        body = response.json()
        if body.get("error"):
            return f"Error from Ollama: {body['error']}"
        answer = body.get("response", "")
        if not answer:
            return (
                "Error: Ollama returned no output. Make sure the model is pulled "
                f"(`ollama pull {OLLAMA_MODEL}`) and Ollama is running (`ollama serve`)."
            )
        return answer
    except requests.exceptions.ConnectionError:
        return "Error: Ollama is not running. Please start it with `ollama serve` in your terminal."
    except requests.exceptions.Timeout:
        return "Error: Ollama took too long to respond. Try a shorter question or restart Ollama."
    except Exception as e:
        return f"Error communicating with Ollama: {str(e)}"


def stream_ollama(prompt):
    """Stream tokens from Ollama as they're generated. Yields text chunks."""
    try:
        with requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": True
        }, timeout=120, stream=True) as response:
            response.raise_for_status()
            got_any_token = False
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Ollama can return HTTP 200 with an inline {"error": "..."}
                # instead of raising an HTTP error status (e.g. model not
                # pulled, model crashed mid-generation). Surface it instead
                # of silently yielding nothing, which previously left the
                # chat bubble blank with no explanation.
                if data.get("error"):
                    yield f"Error from Ollama: {data['error']}"
                    return
                token = data.get("response", "")
                if token:
                    got_any_token = True
                    yield token
                if data.get("done"):
                    break
            if not got_any_token:
                yield (
                    "Error: Ollama returned no output. Make sure the model is pulled "
                    f"(`ollama pull {OLLAMA_MODEL}`) and Ollama is running (`ollama serve`)."
                )
    except requests.exceptions.ConnectionError:
        yield "Error: Ollama is not running. Please start it with `ollama serve` in your terminal."
    except requests.exceptions.Timeout:
        yield "Error: Ollama took too long to respond. Try a shorter question or restart Ollama."
    except requests.exceptions.HTTPError as e:
        yield f"Error: Ollama returned an HTTP error ({e}). Is the model name '{OLLAMA_MODEL}' correct and pulled?"
    except Exception as e:
        yield f"Error communicating with Ollama: {str(e)}"


def hybrid_search(question, top_k=5, source_filter=None):
    """
    Hybrid search: combine vector similarity + BM25 keyword search.

    Fix vs. original: BM25 now runs over the FULL corpus (or full filtered
    set, if source_filter is given) rather than only over whatever the
    vector search already returned. Previously a chunk that was a strong
    keyword match but a weak embedding match could never surface, since it
    was discarded before BM25 even ran. Now both retrieval methods search
    independently and their candidate sets are merged before re-ranking.
    """
    where_filter = {"source": source_filter} if source_filter else None

    # --- Vector search ---
    query_embedding = model.encode([question]).tolist()[0]
    vector_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k * 3, 20),
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )

    vec_ids = vector_results["ids"][0] if vector_results.get("ids") else []
    vec_docs = vector_results["documents"][0] if vector_results["documents"] else []
    vec_metas = vector_results["metadatas"][0] if vector_results["metadatas"] else []
    vec_distances = vector_results["distances"][0] if vector_results["distances"] else []

    # --- BM25 over the full (filtered) corpus, independent of vector results ---
    corpus = collection.get(where=where_filter, include=["documents", "metadatas"])
    corpus_ids = corpus.get("ids", [])
    corpus_docs = corpus.get("documents", [])
    corpus_metas = corpus.get("metadatas", [])

    if not corpus_ids:
        return [], [], 0.0

    tokenized_corpus = [doc.lower().split() for doc in corpus_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(question.lower().split())

    bm25_by_id = dict(zip(corpus_ids, bm25_scores))
    docs_by_id = dict(zip(corpus_ids, corpus_docs))
    metas_by_id = dict(zip(corpus_ids, corpus_metas))
    vec_docs_by_id = dict(zip(vec_ids, vec_docs))
    vec_metas_by_id = dict(zip(vec_ids, vec_metas))

    # Top BM25-only candidates so strong keyword matches aren't excluded
    # just because they didn't appear in the vector top-N.
    bm25_top_ids = sorted(bm25_by_id, key=bm25_by_id.get, reverse=True)[:top_k * 3]

    candidate_ids = list(dict.fromkeys(list(vec_ids) + bm25_top_ids))

    distance_by_id = dict(zip(vec_ids, vec_distances))
    max_dist = max(distance_by_id.values()) if distance_by_id else 1.0
    max_dist = max_dist if max_dist > 0 else 1.0

    max_bm25 = max(bm25_by_id.values()) if bm25_by_id and max(bm25_by_id.values()) > 0 else 1.0

    scored = []
    for cid in candidate_ids:
        if cid in distance_by_id:
            vector_score = 1 - (distance_by_id[cid] / max_dist)
        else:
            # Found only via BM25: neutral vector score instead of 0,
            # so it isn't unfairly penalized for not being in the vector top-N.
            vector_score = 0.5
        bm25_score = bm25_by_id.get(cid, 0.0) / max_bm25
        combined = 0.6 * vector_score + 0.4 * bm25_score

        doc_text = docs_by_id.get(cid, vec_docs_by_id.get(cid))
        meta = metas_by_id.get(cid, vec_metas_by_id.get(cid))
        dist = distance_by_id.get(cid, max_dist)
        scored.append((combined, doc_text, meta, dist))

    scored.sort(key=lambda x: x[0], reverse=True)
    ranked = scored[:top_k]

    final_docs = [r[1] for r in ranked]
    final_metas = [r[2] for r in ranked]
    top_distance = ranked[0][3] if ranked else 1.0

    # Cosine distance is bounded [0, 2] once the collection is pinned to
    # cosine space (see rag/shared.py), so this maps cleanly to 0-100%:
    # distance 0 -> 100%, distance 1 (orthogonal) -> 0%.
    confidence = round(max(0.0, (1 - min(top_distance, 1.0))) * 100, 1)

    return final_docs, final_metas, confidence


def _build_prompt(question, docs, metas):
    context_parts = []
    for doc, meta in zip(docs, metas):
        page = meta.get("page")
        label = meta.get("source", "document") + (f", page {page}" if page else "")
        context_parts.append(f"[{label}]\n{doc}")
    context = "\n\n---\n\n".join(context_parts)

    return f"""You are a helpful assistant. Answer the question using ONLY the context provided below.
If the answer is not found in the context, clearly say "I don't know based on the uploaded documents."
Be concise and accurate.

Context:
{context}

Question: {question}

Answer:"""


def _sources_with_pages(metas):
    """Dedupe sources while keeping the set of pages each source was drawn from."""
    info_by_source = {}
    for m in metas:
        source = m.get("source", "unknown")
        page = m.get("page")
        entry = info_by_source.setdefault(source, {"doc_id": m.get("doc_id"), "pages": set()})
        if page:
            entry["pages"].add(page)
    return [
        {"filename": src, "doc_id": v["doc_id"], "pages": sorted(v["pages"])}
        for src, v in info_by_source.items()
    ]


def ask(question, top_k=5, source_filter=None):
    """Main RAG function: retrieve relevant chunks then generate answer (non-streaming)."""
    if collection.count() == 0:
        return {
            "answer": "No documents have been uploaded yet. Please upload a PDF first.",
            "sources": [],
            "confidence": 0,
            "chunks_used": 0
        }

    docs, metas, confidence = hybrid_search(question, top_k, source_filter)

    if not docs:
        return {
            "answer": "Could not find relevant content for your question in the uploaded documents.",
            "sources": [],
            "confidence": 0,
            "chunks_used": 0
        }

    prompt = _build_prompt(question, docs, metas)
    answer = ask_ollama(prompt)

    return {
        "answer": answer,
        "sources": _sources_with_pages(metas),
        "confidence": confidence,
        "chunks_used": len(docs)
    }


def ask_stream(question, top_k=5, source_filter=None):
    """
    Generator version of ask(): yields a metadata dict first (sources,
    confidence, chunks_used), then yields answer text tokens as they arrive
    from Ollama. Used to back a real streaming HTTP response.
    """
    if collection.count() == 0:
        yield {"type": "meta", "sources": [], "confidence": 0, "chunks_used": 0}
        yield {"type": "token", "text": "No documents have been uploaded yet. Please upload a PDF first."}
        return

    docs, metas, confidence = hybrid_search(question, top_k, source_filter)

    if not docs:
        yield {"type": "meta", "sources": [], "confidence": 0, "chunks_used": 0}
        yield {"type": "token", "text": "Could not find relevant content for your question in the uploaded documents."}
        return

    yield {
        "type": "meta",
        "sources": _sources_with_pages(metas),
        "confidence": confidence,
        "chunks_used": len(docs)
    }

    prompt = _build_prompt(question, docs, metas)
    for token in stream_ollama(prompt):
        yield {"type": "token", "text": token}


def check_ollama():
    """Check if Ollama is running and model is available."""
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        available = any(OLLAMA_MODEL in m for m in models)
        return {"running": True, "model_available": available, "models": models}
    except Exception:
        return {"running": False, "model_available": False, "models": []}
