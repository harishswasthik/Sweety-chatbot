"""Reusable RAG (Retrieval-Augmented Generation) engine with Web Search & Creation support."""

from html.parser import HTMLParser
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request

EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
IMAGE_MODELS = [
    "gemini-2.5-flash-image",
    "gemini-2.0-flash-exp-image-generation",
    "gemini-3.1-flash-image-preview",
]
IMAGEN_MODEL = "imagen-3.0-generate-002"
IMAGE_MODEL = IMAGE_MODELS[0]
MODEL_DISPLAY_NAME = "Sweety"

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are Sweety, a sharp, friendly, and ultra-concise AI assistant. "
    "Keep every reply neat, clean, and short (2 to 4 crisp sentences or a few tight bullets). "
    "Never add unwanted filler, disclaimers, or extra off-topic answers. "
    "When knowledge base context, Wikipedia person info, or web search results are provided, "
    "answer directly from them and cite the source briefly. "
    "When asked to create code, HTML, or a document, output a clean fenced code block."
)

SAMPLE_DOCUMENTS = [
    {
        "source": "space_party_venues.md",
        "text": (
            "Nebula Loft (Downtown): Capacity 80 guests, features 360-degree LED starfield projection, "
            "a zero-gravity photo booth, and rental rate of $1,200 for 5 hours. "
            "Orbital Rooftop Lounge: Capacity 45 guests, telescope deck, laser light rig, $850 for 4 hours."
        ),
    },
    {
        "source": "space_party_menu.md",
        "text": (
            "Cosmic Catering Menu: Signature mocktail 'Supernova Fizz' (blue spirulina, yuzu, dry ice mist), "
            "'Asteroid Bites' (truffle arancini dusted with edible silver), and 'Saturn Ring Donuts' "
            "(glazed rings with freeze-dried raspberry crumble). Vegan and gluten-free options are available upon request."
        ),
    },
    {
        "source": "space_party_activities.md",
        "text": (
            "Recommended Activities: VR Mars Rover racing station, UV neon face-painting bar, "
            "and a synthwave DJ set from 9 PM to midnight. Dress code: Metallic, holographic, or retro-futuristic."
        ),
    },
]


def chunk_text(text, chunk_size=500, chunk_overlap=100):
    """Splits text into overlapping character chunks, preferring word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start:
                end = last_space
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def cosine_similarity(vec_a, vec_b):
    """Computes cosine similarity between two equal-length numeric vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class _DDGHTMLParser(HTMLParser):
    """Lightweight parser for DuckDuckGo HTML search results."""

    def __init__(self):
        super().__init__()
        self.results = []
        self._in_title = False
        self._in_snippet = False
        self._current = None

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        cls = attr_map.get("class", "")
        if tag == "a" and "result__a" in cls:
            self._in_title = True
            self._current = {
                "title": "",
                "url": attr_map.get("href", ""),
                "snippet": "",
            }
        elif tag in ("a", "div", "span") and "result__snippet" in cls and self._current is not None:
            self._in_snippet = True

    def handle_endtag(self, tag):
        if tag == "a" and self._in_title:
            self._in_title = False
        elif tag in ("a", "div", "span") and self._in_snippet:
            self._in_snippet = False
            if self._current and (self._current["title"] or self._current["snippet"]):
                self.results.append(self._current)
                self._current = None

    def handle_data(self, data):
        if self._current is None:
            return
        if self._in_title:
            self._current["title"] += data
        elif self._in_snippet:
            self._current["snippet"] += data


def _clean_ddg_url(raw_url):
    """Extracts the target URL from DuckDuckGo redirect links if present."""
    if "uddg=" in raw_url:
        parsed = urllib.parse.urlparse(raw_url)
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return qs["uddg"][0]
    return raw_url


def web_search(query, max_results=4, timeout=8):
    """Performs a live web search using DuckDuckGo HTML/Instant Answer APIs (stdlib only)."""
    query = (query or "").strip()
    if not query:
        return []

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }

    # 1. Try DuckDuckGo HTML search
    try:
        encoded = urllib.parse.urlencode({"q": query})
        req = urllib.request.Request(
            f"https://html.duckduckgo.com/html/?{encoded}",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            html_text = resp.read().decode("utf-8", errors="replace")
        parser = _DDGHTMLParser()
        parser.feed(html_text)
        cleaned = []
        for item in parser.results[:max_results]:
            title = " ".join(item["title"].split())
            snippet = " ".join(item["snippet"].split())
            url = _clean_ddg_url(item["url"])
            if title and url:
                domain = urllib.parse.urlparse(url).netloc or "web"
                cleaned.append(
                    {
                        "title": title,
                        "url": url,
                        "snippet": snippet,
                        "source": f"web:{domain}",
                    }
                )
        if cleaned:
            return cleaned
    except Exception:
        pass

    # 2. Fallback to DuckDuckGo Instant Answer JSON API
    try:
        encoded = urllib.parse.urlencode({"q": query, "format": "json", "no_html": "1"})
        req = urllib.request.Request(
            f"https://api.duckduckgo.com/?{encoded}",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        results = []
        if data.get("AbstractText"):
            url = data.get("AbstractURL") or "https://duckduckgo.com"
            results.append(
                {
                    "title": data.get("Heading") or query,
                    "url": url,
                    "snippet": data["AbstractText"],
                    "source": f"web:{urllib.parse.urlparse(url).netloc or 'duckduckgo.com'}",
                }
            )
        for topic in data.get("RelatedTopics", []):
            if len(results) >= max_results:
                break
            if isinstance(topic, dict) and topic.get("Text"):
                url = topic.get("FirstURL") or "https://duckduckgo.com"
                results.append(
                    {
                        "title": topic["Text"][:80],
                        "url": url,
                        "snippet": topic["Text"],
                        "source": f"web:{urllib.parse.urlparse(url).netloc or 'duckduckgo.com'}",
                    }
                )
        return results[:max_results]
    except Exception:
        return []


_LANG_EXT_MAP = {
    "html": "html",
    "htm": "html",
    "python": "py",
    "py": "py",
    "javascript": "js",
    "js": "js",
    "typescript": "ts",
    "ts": "ts",
    "css": "css",
    "json": "json",
    "markdown": "md",
    "md": "md",
    "sql": "sql",
    "bash": "sh",
    "sh": "sh",
    "yaml": "yaml",
    "yml": "yaml",
    "csv": "csv",
    "svg": "svg",
}

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_-]*)\n([\s\S]*?)```")


def extract_creations(reply_text):
    """Extracts fenced code/document blocks as downloadable/previewable creations."""
    creations = []
    for idx, match in enumerate(_FENCE_RE.finditer(reply_text or ""), start=1):
        lang = (match.group(1) or "txt").strip().lower()
        content = match.group(2).strip()
        if not content:
            continue
        ext = _LANG_EXT_MAP.get(lang, lang if lang.isalnum() else "txt")
        creations.append(
            {
                "id": idx,
                "language": lang or "text",
                "filename": f"creation_{idx}.{ext}",
                "content": content,
                "previewable": ext in ("html", "svg"),
            }
        )
    return creations


_IMAGE_INTENT_RE = re.compile(
    r"\b(generate|create|draw|make|paint|render|design|sketch)\b.*\b(image|picture|photo|illustration|art|logo|poster|avatar|wallpaper|portrait)\b"
    r"|^/image\s+",
    re.IGNORECASE,
)

_PERSON_INTENT_RE = re.compile(
    r"^(?:who\s+is|who\s+was|tell\s+me\s+about|about|info\s+on|profile\s+of|biography\s+of|describe)\s+(.+?)[\?\.\!]*$",
    re.IGNORECASE,
)


def is_image_request(text):
    """Returns True if the user is asking to generate an image."""
    return bool(_IMAGE_INTENT_RE.search((text or "").strip()))


def extract_person_query(text):
    """Extracts the subject name if the user asks about someone/something."""
    match = _PERSON_INTENT_RE.match((text or "").strip())
    if not match:
        return None
    subject = match.group(1).strip()
    # Skip if it's clearly about local docs/party/etc.
    if len(subject) < 2 or len(subject) > 80:
        return None
    return subject


def lookup_entity_with_image(query, timeout=8):
    """Fetches a real image and concise summary from Wikipedia for a person or entity."""
    query = (query or "").strip()
    if not query:
        return None

    headers = {
        "User-Agent": "SweetyRAGStudio/1.0 (https://localhost; contact@example.com)",
        "Accept": "application/json",
    }

    try:
        # Step 1: Search Wikipedia for the best matching page title
        search_qs = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": 1,
                "format": "json",
            }
        )
        req = urllib.request.Request(
            f"https://en.wikipedia.org/w/api.php?{search_qs}", headers=headers
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            search_data = json.loads(resp.read().decode("utf-8", errors="replace"))

        hits = search_data.get("query", {}).get("search", [])
        if not hits:
            return None
        title = hits[0]["title"]

        # Step 2: Fetch the REST summary (includes thumbnail/originalimage + clean extract)
        encoded_title = urllib.parse.quote(title.replace(" ", "_"), safe="")
        sum_req = urllib.request.Request(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}",
            headers=headers,
        )
        with urllib.request.urlopen(sum_req, timeout=timeout) as resp:
            summary = json.loads(resp.read().decode("utf-8", errors="replace"))

        image_url = (
            (summary.get("thumbnail") or {}).get("source")
            or (summary.get("originalimage") or {}).get("source")
        )
        extract = (summary.get("extract") or "").strip()
        if not extract and not image_url:
            return None

        return {
            "title": summary.get("title") or title,
            "description": summary.get("description") or "",
            "extract": extract,
            "image_url": image_url,
            "page_url": (summary.get("content_urls") or {})
            .get("desktop", {})
            .get("page", f"https://en.wikipedia.org/wiki/{encoded_title}"),
        }
    except Exception:
        return None


DEFAULT_CONTEXT_WINDOW_TURNS = 12


class ContextWindowManager:
    """Maintains a sliding conversation context window of recent user/model turns."""

    def __init__(self, max_turns=DEFAULT_CONTEXT_WINDOW_TURNS):
        self.max_turns = max(1, int(max_turns))
        self.turns = []  # List of {"user": str, "assistant": str}

    def set_max_turns(self, max_turns):
        self.max_turns = max(1, int(max_turns))
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def add_turn(self, user_text, assistant_text):
        self.turns.append({"user": user_text, "assistant": assistant_text})
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def clear(self):
        self.turns.clear()

    def format_history(self):
        if not self.turns:
            return ""
        lines = []
        for idx, turn in enumerate(self.turns, start=1):
            lines.append(f"[Turn {idx}] User: {turn['user']}\n[Turn {idx}] Sweety: {turn['assistant']}")
        return "\n\n".join(lines)

    def status(self):
        return {
            "used_turns": len(self.turns),
            "max_turns": self.max_turns,
        }


def _generate_image_realtime_flux(prompt, timeout=60):
    """Generates a clear, high-resolution real-time image via Pollinations Flux."""
    import base64

    enhanced_prompt = f"{prompt}, ultra clear, sharp focus, high detail, photorealistic"
    encoded = urllib.parse.quote(enhanced_prompt, safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        "?model=flux&width=1024&height=1024&enhance=true&nologo=true"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        content_type = (resp.headers.get("Content-Type") or "image/jpeg").split(";")[0].strip()
    if not raw or not content_type.startswith("image/"):
        raise RuntimeError("Real-time image service did not return an image.")
    return {
        "images": [{"mime_type": content_type, "data": base64.b64encode(raw).decode("ascii")}],
        "caption": f"Generated real-time image for: {prompt}",
    }


def _generate_image_gemini_rest(api_key, prompt, model, aspect_ratio="1:1"):
    """Calls Gemini generateContent REST API for native image output."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {"aspectRatio": aspect_ratio},
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{model} ({err.code}): {detail}") from err

    images = []
    text_parts = []
    for cand in data.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            if part.get("text"):
                text_parts.append(part["text"])
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                images.append(
                    {
                        "mime_type": inline.get("mimeType") or inline.get("mime_type") or "image/png",
                        "data": inline["data"],
                    }
                )
    if not images:
        raise RuntimeError(f"{model} returned no image data.")
    return {"images": images, "caption": " ".join(text_parts).strip()}


def _generate_imagen_rest(api_key, prompt, model=IMAGEN_MODEL, aspect_ratio="1:1"):
    """Calls Gemini Imagen :predict REST API."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:predict?key={api_key}"
    )
    payload = {
        "instances": [{"prompt": prompt}],
        "parameters": {"sampleCount": 1, "aspectRatio": aspect_ratio},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{model} ({err.code}): {detail}") from err

    preds = data.get("predictions") or []
    images = []
    for pred in preds:
        b64 = pred.get("bytesBase64Encoded")
        if b64:
            images.append(
                {
                    "mime_type": pred.get("mimeType") or "image/png",
                    "data": b64,
                }
            )
    if not images:
        raise RuntimeError(f"{model} returned no predictions.")
    return {"images": images, "caption": f"Generated with {model}"}


def _generate_svg_via_gemini(api_key, prompt):
    """Generates a detailed, colorful SVG illustration using Gemini chat model as final fallback."""
    import base64

    client = create_genai_client(api_key)
    chat = client.chats.create(
        model=CHAT_MODEL,
        config={
            "system_instruction": (
                "You are an expert SVG vector artist. Output ONLY valid, self-contained "
                "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 800 600' width='800' height='600'>...</svg> "
                "markup with rich gradients, vibrant colors, and clean shapes. No markdown fences or extra text."
            )
        },
    )
    resp = chat.send_message(f"Create a rich, colorful vector illustration of: {prompt}")
    svg_match = re.search(r"<svg[\s\S]*?</svg>", resp.text or "", re.IGNORECASE)
    if not svg_match:
        raise RuntimeError("Could not generate SVG illustration.")
    svg_bytes = svg_match.group(0).encode("utf-8")
    return {
        "images": [{"mime_type": "image/svg+xml", "data": base64.b64encode(svg_bytes).decode("ascii")}],
        "caption": f"Generated Gemini vector illustration for: {prompt}",
    }


def generate_image(api_key, prompt, model=IMAGE_MODEL, aspect_ratio="1:1"):
    """Generates an image exclusively using Gemini/Imagen models."""
    clean_prompt = re.sub(r"^/image\s+", "", (prompt or "").strip(), flags=re.IGNORECASE)
    if not clean_prompt:
        raise ValueError("Image prompt cannot be empty.")

    errors = []
    models_to_try = [model] + [m for m in IMAGE_MODELS if m != model]

    # 1. Try google-genai SDK if installed
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        for m in models_to_try:
            try:
                response = client.models.generate_content(
                    model=m,
                    contents=clean_prompt,
                    config={
                        "response_modalities": ["TEXT", "IMAGE"],
                        "image_config": {"aspect_ratio": aspect_ratio},
                    },
                )
                images = []
                text_parts = []
                for cand in getattr(response, "candidates", []) or []:
                    for part in getattr(cand.content, "parts", []) or []:
                        if getattr(part, "text", None):
                            text_parts.append(part.text)
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            import base64

                            raw = inline.data
                            b64 = (
                                base64.b64encode(raw).decode("ascii")
                                if isinstance(raw, (bytes, bytearray))
                                else raw
                            )
                            mime = getattr(inline, "mime_type", None) or "image/png"
                            images.append({"mime_type": mime, "data": b64})
                if images:
                    return {"images": images, "caption": " ".join(text_parts).strip()}
            except Exception as exc:
                errors.append(f"{m}: {exc}")
    except ImportError:
        # 2. REST API across Gemini image models
        for m in models_to_try:
            try:
                return _generate_image_gemini_rest(api_key, clean_prompt, m, aspect_ratio=aspect_ratio)
            except Exception as exc:
                errors.append(str(exc))

    # 3. Try Imagen :predict endpoint
    try:
        return _generate_imagen_rest(api_key, clean_prompt, aspect_ratio=aspect_ratio)
    except Exception as exc:
        errors.append(str(exc))

    # 4. Real-time Flux image fallback when Gemini Free Tier image quota is 0
    try:
        return _generate_image_realtime_flux(clean_prompt)
    except Exception as flux_exc:
        errors.append(f"Real-time Flux: {flux_exc}")

    # 5. Final Gemini SVG fallback
    try:
        return _generate_svg_via_gemini(api_key, clean_prompt)
    except Exception as svg_exc:
        errors.append(f"SVG fallback: {svg_exc}")
        raise RuntimeError(" | ".join(errors)) from svg_exc


class _EmbeddingItem:
    def __init__(self, values):
        self.values = values


class _EmbedResponse:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class _ChatResponse:
    def __init__(self, text):
        self.text = text


class _RESTChatSession:
    """Minimal chat session over Gemini REST API when google-genai is not installed."""

    def __init__(self, api_key, model, system_instruction):
        self.api_key = api_key
        self.model = model
        self.system_instruction = system_instruction
        self.history = []

    def send_message(self, message):
        self.history.append({"role": "user", "parts": [{"text": message}]})
        payload = {"contents": self.history}
        if self.system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": self.system_instruction}]}

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")
            self.history.pop()
            raise RuntimeError(f"Gemini API error ({err.code}): {detail}") from err

        candidates = data.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        reply_text = "".join(p.get("text", "") for p in parts) or "(No response text returned)"
        self.history.append({"role": "model", "parts": [{"text": reply_text}]})
        return _ChatResponse(reply_text)


class _RESTModels:
    def __init__(self, api_key):
        self.api_key = api_key

    def embed_content(self, model, contents):
        texts = [contents] if isinstance(contents, str) else list(contents)
        requests_body = [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
            }
            for text in texts
        ]
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:batchEmbedContents?key={self.api_key}"
        )
        req = urllib.request.Request(
            url,
            data=json.dumps({"requests": requests_body}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini Embedding API error ({err.code}): {detail}") from err

        embeddings = [_EmbeddingItem(item["values"]) for item in data.get("embeddings", [])]
        return _EmbedResponse(embeddings)


class _RESTChats:
    def __init__(self, api_key):
        self.api_key = api_key

    def create(self, model=CHAT_MODEL, config=None):
        system_instruction = (config or {}).get("system_instruction", "")
        return _RESTChatSession(self.api_key, model, system_instruction)


class RESTGenAIClient:
    """Fallback Gemini client using Python stdlib urllib when google-genai is unavailable."""

    def __init__(self, api_key):
        self.api_key = api_key
        self.models = _RESTModels(api_key)
        self.chats = _RESTChats(api_key)


def create_genai_client(api_key):
    """Creates a google-genai Client, falling back to RESTGenAIClient if SDK is missing."""
    try:
        from google import genai

        return genai.Client(api_key=api_key)
    except ImportError:
        return RESTGenAIClient(api_key=api_key)


class SimpleVectorStore:
    """In-memory vector store backed by Gemini embeddings."""

    def __init__(self, genai_client, embedding_model=EMBEDDING_MODEL):
        self.client = genai_client
        self.embedding_model = embedding_model
        self.records = []

    def _embed_batch(self, texts):
        if not texts:
            return []
        response = self.client.models.embed_content(
            model=self.embedding_model,
            contents=texts,
        )
        return [item.values for item in response.embeddings]

    def add_document(self, text, source="inline", chunk_size=500, chunk_overlap=100):
        """Chunks a document, embeds its chunks, and stores them."""
        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            return 0
        embeddings = self._embed_batch(chunks)
        for chunk, embedding in zip(chunks, embeddings):
            self.records.append(
                {
                    "text": chunk,
                    "source": source,
                    "embedding": embedding,
                }
            )
        return len(chunks)

    def add_documents(self, documents, chunk_size=500, chunk_overlap=100):
        """Adds a list of {'text': ..., 'source': ...} documents."""
        total_chunks = 0
        for doc in documents:
            total_chunks += self.add_document(
                text=doc["text"],
                source=doc.get("source", "unknown"),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        return total_chunks

    def load_directory(self, directory_path, extensions=(".txt", ".md"), chunk_size=500, chunk_overlap=100):
        """Loads and indexes all matching text/markdown files in a directory."""
        if not os.path.isdir(directory_path):
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        total_chunks = 0
        for root, _, files in os.walk(directory_path):
            for filename in sorted(files):
                if filename.lower().endswith(extensions):
                    full_path = os.path.join(root, filename)
                    with open(full_path, "r", encoding="utf-8") as f:
                        content = f.read()
                    rel_path = os.path.relpath(full_path, directory_path)
                    total_chunks += self.add_document(
                        content,
                        source=rel_path,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
        return total_chunks

    def clear(self):
        """Clears all indexed chunks."""
        self.records.clear()

    def list_sources(self):
        """Returns a summary of indexed sources and their chunk counts."""
        counts = {}
        for record in self.records:
            src = record["source"]
            counts[src] = counts.get(src, 0) + 1
        return [{"source": src, "chunks": count} for src, count in counts.items()]

    def search(self, query, top_k=3, min_score=0.0):
        """Returns the top-k most similar chunks for a query."""
        if not self.records or not query.strip():
            return []
        query_embedding = self._embed_batch([query])[0]
        scored = []
        for record in self.records:
            score = cosine_similarity(query_embedding, record["embedding"])
            if score >= min_score:
                scored.append(
                    {
                        "text": record["text"],
                        "source": record["source"],
                        "score": score,
                    }
                )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]


def build_rag_prompt(
    user_query,
    retrieved_chunks=None,
    web_results=None,
    entity_info=None,
    context_history=None,
):
    """Formats conversation context window, KB chunks, entity profile, and web search results."""
    retrieved_chunks = retrieved_chunks or []
    web_results = web_results or []
    if not retrieved_chunks and not web_results and not entity_info and not context_history:
        return user_query

    sections = []
    if context_history:
        sections.append("### Recent Conversation Context Window\n" + context_history)

    if entity_info:
        sections.append(
            "### Verified Entity Profile\n"
            f"Name: {entity_info.get('title')}\n"
            f"Tagline: {entity_info.get('description')}\n"
            f"Summary: {entity_info.get('extract')}\n"
            f"Source: {entity_info.get('page_url')}"
        )

    if retrieved_chunks:
        kb_blocks = [
            f"[KB-{i}] (Source: {item['source']} | Relevance: {item['score']:.2f})\n{item['text']}"
            for i, item in enumerate(retrieved_chunks, start=1)
        ]
        sections.append("### Retrieved Knowledge Base Context\n" + "\n\n".join(kb_blocks))

    if web_results:
        web_blocks = [
            f"[WEB-{i}] {item['title']} ({item['url']})\n{item['snippet']}"
            for i, item in enumerate(web_results, start=1)
        ]
        sections.append("### Live Web Search Context\n" + "\n\n".join(web_blocks))

    joined_context = "\n\n".join(sections)
    return (
        "Answer in Sweety's style: short, neat, clean, and direct (2-4 crisp sentences or tight bullets). "
        "Use the conversation context window to remember prior messages. "
        "No unwanted filler or extra answers. Cite source names or URLs briefly if used.\n\n"
        f"{joined_context}\n\n"
        f"### User Request\n{user_query}"
    )
