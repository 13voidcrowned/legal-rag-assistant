"""
app.py - Hardened, High-Performance Legal RAG Web Application (Flask Backend).
Features:
- Strict server-side environment configuration (no provider secrets accepted from client)
- Thread-safe, non-mutating LLM client handling
- In-memory sliding-window rate limiting per IP
- Session CSRF token validation and Bearer / API Key authentication
- Request size limits (1MB) and query validation
- Robust security headers (CSP, HSTS-ready, nosniff, frame-options, CORS)
"""

import os
import sys
import json
import time
import secrets
import threading
from functools import wraps
from typing import Optional, Dict, Any, Tuple
from flask import Flask, render_template, request, jsonify, session
from dotenv import load_dotenv

# Ensure project root is in sys.path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from src.generation.rag_chain import LegalRAGChain
from src.generation.llm import GroqLLMClient, OllamaLLMClient, BaseLLMClient

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
    static_folder=os.path.join(os.path.dirname(__file__), "static")
)

# -------------------------------------------------------------
# Server Security & Environment Configuration
# -------------------------------------------------------------
FLASK_SECRET_KEY = os.environ.get("FLASK_SECRET_KEY")
if not FLASK_SECRET_KEY:
    FLASK_SECRET_KEY = secrets.token_hex(32)
    print("[!] FLASK_SECRET_KEY not set; using an ephemeral key (sessions reset on restart). Set it in production.")

app.secret_key = FLASK_SECRET_KEY
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 MB maximum payload limit
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("SESSION_COOKIE_SECURE", "0") == "1"

# Trust X-Forwarded-For only when explicitly running behind a reverse proxy
TRUST_PROXY = os.environ.get("TRUST_PROXY", "0") == "1"

# Server-managed LLM provider secrets & settings
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST")
API_AUTH_TOKEN = os.environ.get("API_AUTH_TOKEN")  # Optional token for external API clients
RATE_LIMIT_PER_MINUTE = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "30"))

# Initialize Retrieval and RAG instances
print("[*] Initializing Legal RAG Engine for Web App...")
INDEX_DIR = os.path.join(ROOT_DIR, "data", "index")
EVAL_FILE = os.path.join(ROOT_DIR, "evaluation", "results", "benchmark_results.json")
METADATA_FILE = os.path.join(INDEX_DIR, "chunks_metadata.json")
MANIFEST_FILE = os.path.join(INDEX_DIR, "index_manifest.json")

# Default RAG chain using local Ollama (does not mutate on requests).
# Reuse its retrievers/scorer instead of loading the embedding model and indices twice.
rag_chain = LegalRAGChain(index_dir=INDEX_DIR, llm_provider="ollama", llm_model=OLLAMA_MODEL)
dense_retriever = rag_chain.retriever
bm25_retriever = rag_chain.bm25_retriever
confidence_scorer = rag_chain.confidence_scorer

# Thread-safe LLM client caching (server-side only)
_llm_clients_lock = threading.Lock()
_cached_llm_clients: Dict[str, BaseLLMClient] = {
    "ollama": OllamaLLMClient(model_name=OLLAMA_MODEL, host=OLLAMA_HOST)
}
if GROQ_API_KEY:
    _cached_llm_clients["groq"] = GroqLLMClient(api_key=GROQ_API_KEY, model_name=GROQ_MODEL)


def get_server_llm_client(provider_name: Optional[str]) -> BaseLLMClient:
    """
    Safely retrieves a server-configured LLM client instance without mutating global state.
    Ignores client credentials and uses server environment exclusively.
    """
    provider = (provider_name or "ollama").lower().strip()
    with _llm_clients_lock:
        if provider == "groq":
            if not GROQ_API_KEY:
                # Fallback to Ollama if Groq is not configured on server
                return _cached_llm_clients["ollama"]
            if "groq" not in _cached_llm_clients:
                _cached_llm_clients["groq"] = GroqLLMClient(api_key=GROQ_API_KEY, model_name=GROQ_MODEL)
            return _cached_llm_clients["groq"]
        return _cached_llm_clients["ollama"]


# Load cached corpus metadata & manifest
corpus_data = []
if os.path.exists(METADATA_FILE):
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        corpus_data = json.load(f)

manifest_data = {}
if os.path.exists(MANIFEST_FILE):
    with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)


# -------------------------------------------------------------
# Rate Limiter Implementation (Sliding Window per IP)
# -------------------------------------------------------------
class SlidingWindowRateLimiter:
    """Thread-safe sliding window rate limiter per client IP."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests: Dict[str, list] = {}
        self.lock = threading.Lock()

    def _prune_stale(self, now: float) -> None:
        """Drops inactive client histories so the map cannot grow without bound."""
        if len(self.requests) < 1024:
            return
        stale_ips = [
            ip for ip, history in self.requests.items()
            if not history or now - history[-1] >= self.window_seconds
        ]
        for ip in stale_ips:
            del self.requests[ip]

    def is_allowed(self, client_ip: str) -> Tuple[bool, int]:
        now = time.time()
        with self.lock:
            self._prune_stale(now)
            history = self.requests.get(client_ip, [])
            # Filter out timestamps older than the window
            history = [t for t in history if now - t < self.window_seconds]
            if len(history) >= self.max_requests:
                oldest = history[0]
                retry_after = int(self.window_seconds - (now - oldest)) + 1
                self.requests[client_ip] = history
                return False, max(1, retry_after)
            history.append(now)
            self.requests[client_ip] = history
            return True, 0


def get_client_ip() -> str:
    """Returns client IP, honoring X-Forwarded-For only when TRUST_PROXY is enabled."""
    if TRUST_PROXY:
        forwarded = request.headers.get("X-Forwarded-For", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.remote_addr or "127.0.0.1"


rate_limiter = SlidingWindowRateLimiter(max_requests=RATE_LIMIT_PER_MINUTE, window_seconds=60)


# -------------------------------------------------------------
# Authentication & CSRF Decorator
# -------------------------------------------------------------
def require_api_auth_or_csrf(f):
    """
    Validates request authenticity via:
    1. Authorization Bearer token / X-API-Key header (for external API clients), OR
    2. X-CSRF-Token header matching current browser session (for web UI).
    Also applies client rate limiting.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        client_ip = get_client_ip()

        # 1. Check Rate Limit
        allowed, retry_after = rate_limiter.is_allowed(client_ip)
        if not allowed:
            resp = jsonify({
                "error": "Rate limit exceeded. Too many requests.",
                "retry_after_seconds": retry_after
            })
            resp.status_code = 429
            resp.headers["Retry-After"] = str(retry_after)
            return resp

        # 2. Check API Token if configured on server
        auth_header = request.headers.get("Authorization", "")
        api_key_header = request.headers.get("X-API-Key", "")
        csrf_header = request.headers.get("X-CSRF-Token", "")
        session_csrf = session.get("csrf_token")

        is_authenticated = False

        if API_AUTH_TOKEN:
            token = auth_header.replace("Bearer ", "").strip() if auth_header.startswith("Bearer ") else api_key_header
            if token == API_AUTH_TOKEN:
                is_authenticated = True

        # Check CSRF token from web UI
        if not is_authenticated and session_csrf and csrf_header:
            if secrets.compare_digest(csrf_header, session_csrf):
                is_authenticated = True

        # In dev mode (no server API_AUTH_TOKEN configured), allow same-origin requests
        if not is_authenticated and not API_AUTH_TOKEN:
            # Same-origin verification
            sec_site = request.headers.get("Sec-Fetch-Site", "")
            if sec_site in ["same-origin", "none", ""]:
                is_authenticated = True
            elif csrf_header and session_csrf and secrets.compare_digest(csrf_header, session_csrf):
                is_authenticated = True

        if not is_authenticated:
            return jsonify({
                "error": "Unauthorized. Invalid or missing CSRF token or API authentication."
            }), 401

        return f(*args, **kwargs)

    return decorated_function


# -------------------------------------------------------------
# Security Headers & Error Handlers
# -------------------------------------------------------------
@app.after_request
def add_security_headers(response):
    """Applies defense-in-depth HTTP security headers to every response."""
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "font-src 'self'; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "form-action 'self'; "
        "frame-ancestors 'none';"
    )
    # Restrict CORS to same-origin by default
    origin = request.headers.get("Origin")
    if origin and (origin.startswith("http://localhost") or origin.startswith("http://127.0.0.1")):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-API-Key, X-CSRF-Token"
    return response


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle payloads exceeding MAX_CONTENT_LENGTH."""
    return jsonify({
        "error": "Payload exceeds maximum allowed size of 1 MB."
    }), 413


@app.errorhandler(404)
def not_found(error):
    """Return JSON for unknown API routes, default HTML otherwise."""
    if request.path.startswith("/api/"):
        return jsonify({"error": "Endpoint not found"}), 404
    return error


@app.errorhandler(500)
def internal_server_error(error):
    """Avoid leaking stack traces on API failures."""
    if request.path.startswith("/api/"):
        return jsonify({"error": "Internal server error"}), 500
    return "Internal server error", 500


# -------------------------------------------------------------
# Application Routes
# -------------------------------------------------------------
@app.route("/")
def index():
    """Render main application dashboard with secure session CSRF token."""
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_hex(16)
    return render_template(
        "index.html",
        manifest=manifest_data,
        csrf_token=session["csrf_token"],
        groq_configured=bool(GROQ_API_KEY)
    )


@app.route("/api/query", methods=["POST"])
@require_api_auth_or_csrf
def api_query():
    """
    Executes grounded RAG query with confidence scoring.
    Never accepts provider secrets from client requests.
    Uses server-side configured LLM clients without mutating global state.
    Payload: { query, act_filter, threshold, llm_provider }
    """
    data = request.get_json(silent=True) or {}

    # Reject / strip any provider secrets submitted by the client
    if "groq_api_key" in data or "api_key" in data:
        data.pop("groq_api_key", None)
        data.pop("api_key", None)

    query_text = str(data.get("query", "")).strip()
    if not query_text:
        return jsonify({"error": "Query cannot be empty"}), 400
    if len(query_text) > 1000:
        return jsonify({"error": "Query exceeds maximum limit of 1000 characters"}), 400

    act_filter = data.get("act_filter")
    if act_filter in ["All", "", "all"]:
        act_filter = None
    elif act_filter and len(str(act_filter)) > 100:
        return jsonify({"error": "Invalid act_filter parameter"}), 400
    elif act_filter is not None:
        act_filter = str(act_filter).strip() or None

    try:
        threshold = float(data.get("threshold", 0.55))
        if threshold < 0.0 or threshold > 1.0:
            threshold = 0.55
    except (ValueError, TypeError):
        threshold = 0.55

    # Safe LLM client selection: use server-side configuration without mutating rag_chain
    provider_name = data.get("llm_provider", "ollama")
    request_llm_client = get_server_llm_client(provider_name)

    try:
        result = rag_chain.run(
            query=query_text,
            top_k=3,
            act_filter=act_filter,
            threshold=threshold,
            llm_client=request_llm_client
        )
        return jsonify(result)
    except Exception:
        app.logger.exception("Query execution failed")
        return jsonify({
            "error": "Internal server error while processing the query.",
            "status": "ERROR"
        }), 500


@app.route("/api/compare", methods=["POST"])
@require_api_auth_or_csrf
def api_compare():
    """
    Executes live head-to-head comparison of Dense RAG vs BM25 Keyword Search.
    Payload: { query, act_filter }
    """
    data = request.get_json(silent=True) or {}
    query_text = str(data.get("query", "")).strip()
    if not query_text:
        return jsonify({"error": "Query cannot be empty"}), 400
    if len(query_text) > 1000:
        return jsonify({"error": "Query exceeds maximum limit of 1000 characters"}), 400

    act_filter = data.get("act_filter")
    if act_filter in ["All", "", "all"]:
        act_filter = None
    elif act_filter and len(str(act_filter)) > 100:
        return jsonify({"error": "Invalid act_filter parameter"}), 400
    elif act_filter is not None:
        act_filter = str(act_filter).strip() or None

    try:
        # Dense retrieval
        t0 = time.time()
        dense_results = dense_retriever.retrieve(query_text, top_k=3, act_filter=act_filter)
        dense_time = round((time.time() - t0) * 1000, 2)
        conf = confidence_scorer.evaluate(dense_results, query=query_text, act_filter=act_filter)

        # BM25 retrieval
        t0 = time.time()
        bm25_results = bm25_retriever.retrieve(query_text, top_k=3, act_filter=act_filter)
        bm25_time = round((time.time() - t0) * 1000, 2)

        return jsonify({
            "query": query_text,
            "dense": {
                "results": dense_results,
                "latency_ms": dense_time,
                "confidence": conf
            },
            "bm25": {
                "results": bm25_results,
                "latency_ms": bm25_time
            }
        })
    except Exception:
        app.logger.exception("Comparison execution failed")
        return jsonify({"error": "Internal server error while running comparison."}), 500


@app.route("/api/evaluation", methods=["GET"])
def api_evaluation():
    """Returns benchmark evaluation results across Experiments 1, 2, and 3."""
    if os.path.exists(EVAL_FILE):
        with open(EVAL_FILE, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"error": "Evaluation results not yet generated"}), 404


@app.route("/api/corpus", methods=["GET"])
def api_corpus():
    """Search and browse corpus sections."""
    q = request.args.get("q", "").strip().lower()
    act = request.args.get("act", "All")
    try:
        limit = min(100, max(1, int(request.args.get("limit", 40))))
    except ValueError:
        limit = 40

    filtered = corpus_data
    if act != "All":
        filtered = [c for c in filtered if act.lower() in c.get("act_name", "").lower()]

    if q:
        filtered = [
            c for c in filtered
            if q in c.get("section_number", "").lower()
            or q in c.get("section_title", "").lower()
            or q in c.get("content", "").lower()
        ]

    return jsonify({
        "total_matches": len(filtered),
        "displayed": min(limit, len(filtered)),
        "chunks": filtered[:limit]
    })


_ollama_status_lock = threading.Lock()
_ollama_status_cache: Dict[str, Any] = {"checked_at": 0.0, "available": False}


def is_ollama_available() -> bool:
    """Caches Ollama availability for 10 seconds to keep /api/status fast."""
    now = time.time()
    with _ollama_status_lock:
        if now - _ollama_status_cache["checked_at"] < 10:
            return _ollama_status_cache["available"]
    ollama_client = _cached_llm_clients.get("ollama")
    available = ollama_client.is_available() if ollama_client else False
    with _ollama_status_lock:
        _ollama_status_cache["checked_at"] = time.time()
        _ollama_status_cache["available"] = available
    return available


@app.route("/api/status", methods=["GET"])
def api_status():
    """Health check endpoint. Exposes server capabilities without secrets."""
    ollama_ok = is_ollama_available()

    return jsonify({
        "status": "online",
        "total_chunks": len(corpus_data),
        "manifest": manifest_data,
        "providers": {
            "ollama_available": ollama_ok,
            "groq_configured": bool(GROQ_API_KEY),
            "groq_model": GROQ_MODEL if GROQ_API_KEY else None,
            "ollama_model": OLLAMA_MODEL
        },
        "security": {
            "rate_limiting_active": True,
            "rate_limit_rpm": RATE_LIMIT_PER_MINUTE,
            "request_size_limit_mb": 1,
            "client_secrets_prohibited": True
        }
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    try:
        from waitress import serve
        print(f"[+] Starting Secure Legal RAG Web Application (waitress) on http://localhost:{port}")
        serve(app, host="0.0.0.0", port=port, threads=8)
    except ImportError:
        print(f"[+] Starting Secure Legal RAG Web Application on http://localhost:{port}")
        app.run(host="0.0.0.0", port=port, debug=False)
