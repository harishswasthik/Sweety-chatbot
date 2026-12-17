"""Flask web server providing a neat RAG chatbot UI."""

import os
from flask import Flask, jsonify, render_template, request

from rag_engine import (
    CHAT_MODEL,
    ContextWindowManager,
    DEFAULT_SYSTEM_INSTRUCTION,
    EMBEDDING_MODEL,
    IMAGE_MODEL,
    MODEL_DISPLAY_NAME,
    SAMPLE_DOCUMENTS,
    SimpleVectorStore,
    build_rag_prompt,
    create_genai_client,
    extract_creations,
    extract_person_query,
    generate_image,
    is_image_request,
    lookup_entity_with_image,
    web_search,
)

DEFAULT_API_KEY = "AQ.Ab8RN6LSjTNuUqOuM6H5LEFZNqsAp6cCn2NfmWqg5MUgF9sDgg"

app = Flask(__name__)


class AppState:
    """Holds the active Gemini client, chat session, and vector store."""

    def __init__(self, api_key):
        self.api_key = api_key
        self.client = create_genai_client(api_key)
        self.vector_store = SimpleVectorStore(self.client, embedding_model=EMBEDDING_MODEL)
        self.context_window = ContextWindowManager(max_turns=12)
        self.chat = self._new_chat()
        self.sample_loaded = False

    def _new_chat(self):
        return self.client.chats.create(
            model=CHAT_MODEL,
            config={"system_instruction": DEFAULT_SYSTEM_INSTRUCTION},
        )

    def reset_chat(self):
        self.context_window.clear()
        self.chat = self._new_chat()

    def set_api_key(self, new_key):
        self.api_key = new_key.strip()
        self.client = create_genai_client(self.api_key)
        self.vector_store = SimpleVectorStore(self.client, embedding_model=EMBEDDING_MODEL)
        self.context_window.clear()
        self.chat = self._new_chat()
        self.sample_loaded = False


state = AppState(DEFAULT_API_KEY)


def _kb_status():
    return {
        "sources": state.vector_store.list_sources(),
        "total_chunks": len(state.vector_store.records),
        "context_window": state.context_window.status(),
        "model_name": MODEL_DISPLAY_NAME,
        "chat_model": CHAT_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "image_model": IMAGE_MODEL,
        "has_api_key": bool(state.api_key),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(_kb_status())


@app.route("/api/config", methods=["POST"])
def api_config():
    data = request.get_json(silent=True) or {}
    api_key = (data.get("api_key") or "").strip()
    if not api_key:
        return jsonify({"error": "API key cannot be empty."}), 400
    state.set_api_key(api_key)
    return jsonify({"message": "API key updated.", **_kb_status()})


@app.route("/api/docs/sample", methods=["POST"])
def api_load_sample():
    try:
        added = state.vector_store.add_documents(SAMPLE_DOCUMENTS)
        state.sample_loaded = True
        return jsonify({"added_chunks": added, **_kb_status()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/docs/clear", methods=["POST"])
def api_clear_docs():
    state.vector_store.clear()
    state.sample_loaded = False
    return jsonify(_kb_status())


@app.route("/api/docs/text", methods=["POST"])
def api_add_text():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    source = (data.get("source") or "pasted_note.txt").strip()
    if not text:
        return jsonify({"error": "Document text cannot be empty."}), 400
    try:
        added = state.vector_store.add_document(text, source=source)
        return jsonify({"added_chunks": added, **_kb_status()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/docs/upload", methods=["POST"])
def api_upload_docs():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files uploaded."}), 400

    total_added = 0
    try:
        for file in files:
            filename = file.filename or "uploaded.txt"
            if not filename.lower().endswith((".txt", ".md", ".csv", ".json")):
                return jsonify({"error": f"Unsupported file type: {filename}"}), 400
            content = file.read().decode("utf-8", errors="replace")
            total_added += state.vector_store.add_document(content, source=filename)
        return jsonify({"added_chunks": total_added, **_kb_status()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/reset", methods=["POST"])
def api_reset_chat():
    state.reset_chat()
    return jsonify({"message": "Chat session reset.", "context_window": state.context_window.status()})


@app.route("/api/context", methods=["POST"])
def api_context_settings():
    data = request.get_json(silent=True) or {}
    if "max_turns" in data:
        state.context_window.set_max_turns(max(1, min(int(data["max_turns"]), 30)))
    return jsonify({"context_window": state.context_window.status()})


@app.route("/api/image", methods=["POST"])
def api_generate_image():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    aspect_ratio = (data.get("aspect_ratio") or "1:1").strip()
    if not prompt:
        return jsonify({"error": "Image prompt cannot be empty."}), 400
    try:
        result = generate_image(state.api_key, prompt, aspect_ratio=aspect_ratio)
        return jsonify(
            {
                "reply": result.get("caption") or f"Generated image for: {prompt}",
                "generated_images": result.get("images", []),
                "image_used": True,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    if not user_message:
        return jsonify({"error": "Message cannot be empty."}), 400

    use_rag = bool(data.get("use_rag", True))
    use_web_search = bool(data.get("use_web_search", True))
    force_image = bool(data.get("force_image", False))
    top_k = max(1, min(int(data.get("top_k", 3)), 8))
    min_score = float(data.get("min_score", 0.25))
    if "window_turns" in data:
        state.context_window.set_max_turns(max(1, min(int(data["window_turns"]), 30)))

    try:
        if force_image or is_image_request(user_message):
            img_res = generate_image(state.api_key, user_message)
            caption = img_res.get("caption") or "Here is your generated image:"
            state.context_window.add_turn(user_message, caption)
            return jsonify(
                {
                    "reply": caption,
                    "generated_images": img_res.get("images", []),
                    "retrieved": [],
                    "web_results": [],
                    "creations": [],
                    "entity_info": None,
                    "context_window": state.context_window.status(),
                    "rag_used": False,
                    "web_used": False,
                    "image_used": True,
                }
            )

        retrieved = []
        web_results = []
        entity_info = None

        person_query = extract_person_query(user_message)
        if person_query:
            entity_info = lookup_entity_with_image(person_query)

        if use_rag and state.vector_store.records:
            retrieved = state.vector_store.search(
                user_message, top_k=top_k, min_score=min_score
            )

        if use_web_search:
            web_results = web_search(user_message, max_results=4)

        prompt_to_send = build_rag_prompt(
            user_message,
            retrieved_chunks=retrieved,
            web_results=web_results,
            entity_info=entity_info,
            context_history=state.context_window.format_history(),
        )

        response = state.chat.send_message(prompt_to_send)
        state.context_window.add_turn(user_message, response.text)
        creations = extract_creations(response.text)
        return jsonify(
            {
                "reply": response.text,
                "retrieved": retrieved,
                "web_results": web_results,
                "creations": creations,
                "entity_info": entity_info,
                "generated_images": [],
                "context_window": state.context_window.status(),
                "rag_used": bool(retrieved),
                "web_used": bool(web_results),
                "image_used": False,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting RAG Web UI at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
