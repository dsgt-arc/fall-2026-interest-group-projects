"""Keep concurrent requests within a llama.cpp server's shared KV-cache capacity."""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from urllib.error import URLError
from urllib.request import Request, urlopen

from clef_rag.config import CHAT_PORTS, LLAMA_HOST
from clef_rag.models import LocalModels

DEFAULT_CONTEXT_TOKENS: int = 8192
# Chat-template tokens around the system and user messages.
TEMPLATE_OVERHEAD_TOKENS: int = 64


def server_context_tokens(port: int) -> int:
    """Return the server's context size, falling back to the configured default."""
    try:
        with urlopen(f"http://{LLAMA_HOST}:{port}/props", timeout=5) as response:
            props = json.loads(response.read())
    except (URLError, OSError, json.JSONDecodeError):
        return DEFAULT_CONTEXT_TOKENS
    return (
        props.get("default_generation_settings", {}).get("n_ctx")
        or DEFAULT_CONTEXT_TOKENS
    )


def count_tokens(port: int, text: str) -> int:
    request = Request(
        f"http://{LLAMA_HOST}:{port}/tokenize",
        data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        return len(json.loads(response.read())["tokens"])


class TokenBudget:
    """A counting semaphore over tokens rather than requests.

    Args:
        tokens: Total tokens that in-flight requests may hold at once. Must be positive.
    """

    def __init__(self, tokens: int) -> None:
        self.total = tokens
        self.available = tokens
        self.condition = threading.Condition()

    @contextmanager
    def reserve(self, tokens: int) -> Iterator[None]:
        """Block until tokens are free and hold them for the duration of the block.

        A request larger than the whole budget waits for exclusive use instead of
        deadlocking; the server then accepts or rejects it on its own.
        """
        tokens = min(tokens, self.total)
        with self.condition:
            self.condition.wait_for(lambda: self.available >= tokens)
            self.available -= tokens
        try:
            yield
        finally:
            with self.condition:
                self.available += tokens
                self.condition.notify_all()


class BudgetedModels:
    """Proxy for LocalModels whose chat calls reserve KV-cache capacity first.

    llama.cpp can share one KV cache across all parallel slots; when concurrent
    requests together exceed it, the server rejects all of them. Reserving the exact
    prompt size plus the output limit keeps every admitted request within capacity
    while still running small requests in parallel.

    Args:
        model: Chat model name; must be a permitted model.
        budget: Shared budget for this model's server. Defaults to its full context.
    """

    def __init__(self, model: str, budget: TokenBudget | None = None) -> None:
        self.models = LocalModels(model)
        self.chat_model = model
        self.port = CHAT_PORTS[model]
        self.budget = budget or TokenBudget(server_context_tokens(self.port))

    def digest(self, model: str) -> str:
        return self.models.digest(model)

    def chat(
        self,
        system: str,
        question: str,
        schema: dict | None = None,
        max_tokens: int = 900,
    ):
        needed = (
            count_tokens(self.port, system + "\n" + question)
            + max_tokens
            + TEMPLATE_OVERHEAD_TOKENS
        )
        with self.budget.reserve(needed):
            return self.models.chat(
                system, question, schema=schema, max_tokens=max_tokens
            )
