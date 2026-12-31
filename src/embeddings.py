"""
embeddings.py - Process-wide cached SentenceTransformer loader.

Prefers the local Hugging Face cache (offline-first) so the app can start
without network access, and only falls back to downloading if the model is
not already cached.
"""

import threading
from typing import Any, Dict

_MODEL_CACHE: Dict[str, Any] = {}
_MODEL_CACHE_LOCK = threading.Lock()


def load_sentence_transformer(model_name: str):
    """Return a cached SentenceTransformer instance for model_name."""
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(model_name)
        if cached is not None:
            return cached

        from sentence_transformers import SentenceTransformer

        try:
            model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            model = SentenceTransformer(model_name)

        _MODEL_CACHE[model_name] = model
        return model
