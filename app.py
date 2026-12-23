from flask import Flask, request, jsonify, render_template, Response, stream_with_context, send_from_directory, abort
from rag.ingest import ingest_pdf, list_documents, delete_document, get_total_chunks
from rag.retriever import ask, ask_stream, check_ollama
import os
import re
import uuid
import json

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB max upload

DOC_ID_RE = re.compile(r"^[a-f0-9]{8}$")


def safe_filename(filename):
    """Strip path separators and control characters so a malicious filename
    can't be used for path traversal or rendered unsafely in the UI."""
    name = os.path.basename(filename or "")
    name = re.sub(r"[^A-Za-z0-9 ._-]", "_", name)
    return name[:255] or "upload.pdf"


@app.route("/")
def index():
    return render_template("landing.html")


@app.route("/app")
def app_home():
    return render_template("index.html")


@app.route("/api/status")
def status():
    ollama = check_ollama()
    return jsonify({
        "ollama": ollama,
        "total_chunks": get_total_chunks(),
        "documents": list_documents()
    })


@app.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    filename = safe_filename(file.filename)
    if not filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400

    doc_id = str(uuid.uuid4())[:8]
    path = os.path.join(UPLOAD_FOLDER, f"{doc_id}.pdf")
    file.save(path)

    try:
        chunks = ingest_pdf(path, doc_id, filename)
        if chunks == 0:
            os.remove(path)
            return jsonify({"error": "Could not extract text from PDF. It may be scanned/image-based."}), 400
        return jsonify({
            "status": "ok",
            "doc_id": doc_id,
            "filename": filename,
            "chunks_indexed": chunks
        })
    except Exception as e:
        if os.path.exists(path):
            os.remove(path)
        return jsonify({"error": str(e)}), 500


@app.route("/api/ask", methods=["POST"])
def query():
    data = request.json or {}
    question = (data.get("question") or "").strip()
    source_filter = data.get("source_filter")

    if not question:
        return jsonify({"error": "No question provided"}), 400

    try:
        result = ask(question, top_k=3, source_filter=source_filter)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/ask/stream", methods=["POST"])
def query_stream():
    """Streaming variant of /api/ask. Emits newline-delimited JSON events:
    one {"type": "meta", ...} event with sources/confidence, followed by a
    stream of {"type": "token", "text": "..."} events as the LLM generates."""
    data = request.json or {}
    question = (data.get("question") or "").strip()
    source_filter = data.get("source_filter")

    if not question:
        return jsonify({"error": "No question provided"}), 400

    def generate():
        try:
            for event in ask_stream(question, top_k=3, source_filter=source_filter):
                yield json.dumps(event) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "text": str(e)}) + "\n"

    return Response(stream_with_context(generate()), mimetype="application/x-ndjson")


@app.route("/api/documents")
def documents():
    return jsonify(list_documents())


@app.route("/api/documents/<doc_id>/file")
def document_file(doc_id):
    """Serve the original PDF so the browser can display it (used by the
    split-screen viewer when a user clicks a source citation)."""
    if not DOC_ID_RE.match(doc_id):
        abort(400)
    path = os.path.join(UPLOAD_FOLDER, f"{doc_id}.pdf")
    if not os.path.exists(path):
        abort(404)
    return send_from_directory(UPLOAD_FOLDER, f"{doc_id}.pdf", mimetype="application/pdf")


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_doc(doc_id):
    if not DOC_ID_RE.match(doc_id):
        return jsonify({"error": "Invalid document id"}), 400
    deleted = delete_document(doc_id)
    path = os.path.join(UPLOAD_FOLDER, f"{doc_id}.pdf")
    if os.path.exists(path):
        os.remove(path)
    return jsonify({"deleted_chunks": deleted})


if __name__ == "__main__":
    print("\n🚀 DocuChat starting...")
    print("📖 Open http://localhost:5000 in your browser\n")
    # debug=False: Flask's debugger exposes a remote code-execution vector
    # if this app is ever reachable beyond localhost. Use FLASK_DEBUG=1
    # in your own shell for local development if you need the reloader.
    app.run(debug=False, port=5000)
