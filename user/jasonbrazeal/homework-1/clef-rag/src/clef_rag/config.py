"""Explicit local model policy and reproducible indexing defaults."""

CHAT_MODELS = ("gemma3:12b", "gemma3:4b")
EMBED_MODEL = "embeddinggemma:300m"
LLAMA_HOST = "192.168.5.2"
CHAT_PORTS = {"gemma3:12b": 8012, "gemma3:4b": 8004}
EMBED_PORT = 8888
CATALOG_URL = "https://clef-staging.pages.dev/"
CONTEXT_TOKENS = 8192


class RagError(Exception):
    """An actionable error suitable for display without a traceback."""
