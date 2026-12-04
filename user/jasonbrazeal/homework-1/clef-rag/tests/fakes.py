"""Deterministic stand-ins for the catalog page and the local models."""

import math

from langchain_core.embeddings import Embeddings

HTML = """<div class="CEURTOC"><ul><li id="preface"><a href="preface.pdf">Preface</a></li></ul>
<h3><span class="CEURSESSION">BioASQ: Biomedical QA</span></h3><ul>
<li id="paper1"><a href="paper1.pdf"><span class="CEURTITLE">Alpha biomedical retrieval</span></a>
<span class="CEURAUTHOR">José Example</span><span class="CEURPAGES">1-2</span></li>
<li id="paper2"><a href="paper2.pdf"><span class="CEURTITLE">Beta biomedical methods</span></a>
<span class="CEURAUTHOR">Jane Example</span><span class="CEURPAGES">3-4</span></li></ul>
<h3><span class="CEURSESSION">PAN: Text Forensics</span></h3><ul>
<li id="paper3"><a href="paper3.pdf"><span class="CEURTITLE">Gamma missing paper</span></a></li></ul></div>"""


class FakeModels(Embeddings):
    chat_model = "gemma3:4b"

    def __init__(self):
        self.calls = 0
        self.identity = "test-digest"
        self.answer = None

    def digest(self, _):
        return self.identity

    def embeddings(self):
        return self

    def embed_documents(self, texts):
        self.calls += len(texts)
        vectors = [
            [
                text.lower().count("retrieval") + 1,
                text.lower().count("classification") + 1,
                1,
            ]
            for text in texts
        ]
        return [[value / math.hypot(*vector) for value in vector] for vector in vectors]

    def embed_query(self, text):
        return self.embed_documents([text])[0]

    def chat(self, *_args, **_kwargs):
        if self.answer is None:
            raise AssertionError("This operation should not need an LLM")
        if "reason" in _kwargs.get("schema", {}).get("required", []):
            return {
                "supported": self.answer["supported"],
                "reason": "Test evidence assessment",
                "unsupported_sources": [],
            }
        return self.answer
