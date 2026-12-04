"""Local llama.cpp models through LangChain's OpenAI-compatible clients."""

import math

from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langsmith import tracing_context

from clef_rag.config import (
    CHAT_MODELS,
    CHAT_PORTS,
    EMBED_MODEL,
    EMBED_PORT,
    LLAMA_HOST,
    RagError,
)

# A conservative byte budget keeps input within EmbeddingGemma's 2K context.
EMBED_INPUT_BYTES = 1900
API_KEY = "llama.cpp"


def base_url(port):
    return f"http://{LLAMA_HOST}:{port}/v1"


class RetrievalEmbeddings(Embeddings):
    """Apply Google's retrieval prompts; the server performs model inference."""

    def __init__(self, underlying):
        self.underlying = underlying

    def embed_documents(self, texts):
        if any(len(text.encode("utf-8")) > EMBED_INPUT_BYTES for text in texts):
            raise RagError(
                "Embedding input is too long. Re-ingest with the configured text splitter."
            )
        return self.underlying.embed_documents(texts)

    def embed_query(self, text):
        query = "task: search result | query: " + text
        if len(query.encode("utf-8")) > EMBED_INPUT_BYTES:
            raise RagError(
                "Please shorten the question to fit the embedding model's context."
            )
        return self.underlying.embed_query(query)


class TruncatedEmbeddings(Embeddings):
    """Truncate Matryoshka embeddings to a prefix and re-normalize to unit length.

    EmbeddingGemma is trained so that the leading 512, 256, or 128 dimensions remain a
    usable embedding. Truncation happens after any cache, so one cache of full-size
    vectors serves every dimension.

    Args:
        underlying: Embeddings that return full-size vectors.
        dimensions: Number of leading dimensions to keep. Must be positive.
    """

    def __init__(self, underlying: Embeddings, dimensions: int) -> None:
        if dimensions < 1:
            raise RagError("Embedding dimensions must be positive.")
        self.underlying = underlying
        self.dimensions = dimensions

    def truncate(self, vector: list[float]) -> list[float]:
        if len(vector) < self.dimensions:
            raise RagError(
                f"Cannot truncate a {len(vector)}-dimension embedding to {self.dimensions}."
            )
        prefix = vector[: self.dimensions]
        norm = math.sqrt(sum(value * value for value in prefix)) or 1.0
        return [value / norm for value in prefix]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.truncate(v) for v in self.underlying.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.truncate(self.underlying.embed_query(text))


class LocalModels:
    def __init__(self, chat_model=CHAT_MODELS[0]):
        if chat_model not in CHAT_MODELS:
            raise RagError(
                f"Model not allowed: {chat_model}. Choose from {CHAT_MODELS}."
            )
        self.chat_model = chat_model

    def digest(self, model):
        if model not in (*CHAT_MODELS, EMBED_MODEL):
            raise RagError(f"Model not allowed: {model}")
        # llama.cpp exposes no model digest; a stable, filesystem-safe tag keeps
        # the index and embedding-cache consistency checks meaningful.
        return f"llamacpp-{model.replace(':', '-')}"

    def embeddings(self):
        return RetrievalEmbeddings(
            OpenAIEmbeddings(
                model=EMBED_MODEL,
                base_url=base_url(EMBED_PORT),
                api_key=API_KEY,
                check_embedding_ctx_length=False,
                model_kwargs={"encoding_format": "float"},
            )
        )

    def chat(self, system, question, schema=None, max_tokens=900):
        prompt = ChatPromptTemplate.from_messages(
            [("system", "{system}"), ("human", "{question}")]
        )
        llm = ChatOpenAI(
            model=self.chat_model,
            base_url=base_url(CHAT_PORTS[self.chat_model]),
            api_key=API_KEY,
            temperature=0.1,
            max_tokens=max_tokens,
            seed=42,
            timeout=600,
        )
        runnable = (
            llm.with_structured_output(schema, method="json_schema", include_raw=True)
            if schema
            else llm
        )
        try:
            with tracing_context(enabled=False):
                result = (prompt | runnable).invoke(
                    {"system": system, "question": question}
                )
        except Exception as exc:
            raise RagError(f"Local llama.cpp answer request failed: {exc}") from exc
        message = result["raw"] if schema else result
        if message.response_metadata.get("finish_reason") == "length":
            raise RagError("The answer hit its output limit. Try a narrower question.")
        if schema:
            if result["parsing_error"] or result["parsed"] is None:
                raise RagError(
                    "The local model returned invalid structured output. Try rephrasing the question."
                )
            return result["parsed"]
        return message.content
