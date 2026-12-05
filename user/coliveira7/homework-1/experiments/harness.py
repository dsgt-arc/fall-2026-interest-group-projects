"""Fast retrieval experiment harness that mirrors clef_rag.retrieve.Retriever.

Loads every chunk vector from Chroma once, does exact cosine search in numpy
(or Chroma HNSW with exact=False, as shipped), BM25 with the same tokenizer,
weighted RRF like LangChain's EnsembleRetriever, then the same intro-prepend +
overlap dedup + top-k selection. Validated against `clef-rag evaluate`.
"""

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from clef_rag.index import Index, cached_embeddings
from clef_rag.metrics import retrieval_metrics
from clef_rag.models import LocalModels
from clef_rag.retrieve import lexical_tokens, overlaps, source_record
from rank_bm25 import BM25Okapi

HW = Path(__file__).resolve().parent.parent  # user/<handle>/homework-1
PROJECT = HW.parents[2] / "homework_1" / "clef-rag"  # shared starter code + local index
WORK = PROJECT / "index" / "experiments"  # git-ignored local cache
WORK.mkdir(parents=True, exist_ok=True)
CACHE = WORK / "harness-cache.pkl"


@dataclass(frozen=True)
class Config:
    name: str = "baseline"
    dims: int = 768          # Matryoshka truncation of embeddinggemma vectors
    depth: int = 20          # candidates per retriever before fusion
    w_dense: float = 0.5     # RRF weight for dense; BM25 gets 1 - w_dense
    c: int = 60              # RRF constant
    intro: bool = True       # prepend opening passage of the top paper
    top_k: int = 6
    per_paper: int = 0       # 0 = unlimited passages per paper
    exact: bool = True       # False = use Chroma HNSW (as shipped)


class Corpus:
    def __init__(self, project=PROJECT):
        idx = Index(project / "index")
        self.collection = idx.collection
        generation = idx.manifest["generation"]
        data = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else None
        if data is None or data.get("generation") != generation:
            got = idx.collection.get(include=["documents", "metadatas", "embeddings"])
            data = {"generation": generation, "ids": got["ids"], "docs": got["documents"],
                        "metas": got["metadatas"], "emb": np.asarray(got["embeddings"], dtype=np.float32)}
            CACHE.write_bytes(pickle.dumps(data))
        self.ids, self.docs, self.metas, self.emb = data["ids"], data["docs"], data["metas"], data["emb"]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.bm25 = BM25Okapi([lexical_tokens(t) for t in self.docs])
        self.embedder = cached_embeddings(idx.directory, LocalModels())
        self._norm, self._qcache = {}, {}
        self.intro = {}  # earliest chunk per paper = "introduction" passage
        for i, m in enumerate(self.metas):
            cur = self.intro.get(m["document_id"])
            if cur is None or (m["page"], m["start_char"]) < (self.metas[cur]["page"], self.metas[cur]["start_char"]):
                self.intro[m["document_id"]] = i

    def matrix(self, dims):
        if dims not in self._norm:
            m = self.emb[:, :dims]
            self._norm[dims] = m / np.linalg.norm(m, axis=1, keepdims=True)
        return self._norm[dims]

    def qvec(self, q):
        if q not in self._qcache:
            self._qcache[q] = np.asarray(self.embedder.embed_query(q), dtype=np.float32)
        return self._qcache[q]

    def record(self, i):
        from langchain_core.documents import Document
        return source_record(Document(page_content=self.docs[i], metadata=self.metas[i]))

    def search(self, q, cfg):
        if cfg.exact:
            v = self.qvec(q)[: cfg.dims]
            v = v / np.linalg.norm(v)
            dense = np.argsort(-(self.matrix(cfg.dims) @ v))[: cfg.depth]
        else:
            res = self.collection.query(query_embeddings=[self.qvec(q).tolist()], n_results=cfg.depth)
            dense = [self.pos[i] for i in res["ids"][0]]
        lex = np.argsort(-self.bm25.get_scores(lexical_tokens(q)))[: cfg.depth]
        score = {}
        for w, ranked in ((cfg.w_dense, dense), (1 - cfg.w_dense, lex)):
            for r, i in enumerate(ranked, 1):
                score[int(i)] = score.get(int(i), 0.0) + w / (r + cfg.c)
        ranked = sorted(score, key=lambda i: -score[i])
        lead = [self.intro[self.metas[ranked[0]]["document_id"]]] if (cfg.intro and ranked) else []
        selected, per = [], {}
        for i in lead + ranked:
            item = self.record(i)
            pid = item["document_id"]
            if cfg.per_paper and per.get(pid, 0) >= cfg.per_paper:
                continue
            if not any(overlaps(item, p) for p in selected):
                selected.append(item)
                per[pid] = per.get(pid, 0) + 1
            if len(selected) == cfg.top_k:
                break
        return selected


def metrics_for(sources, case):
    m = retrieval_metrics(sources, case["gold_sources"], (6,))["6"]
    gold = {g["paper"] for g in case["gold_sources"]}
    m["paper_hit"] = float(any(s["document_id"] in gold for s in sources[:6]))
    return m


def score(corpus, cases, cfg):
    return [(c["id"], metrics_for(corpus.search(c["question"], cfg), c)) for c in cases]


def summary(rows):
    keys = ("ndcg", "reciprocal_rank", "hit", "paper_hit")
    return {k: float(np.mean([m[k] for _, m in rows])) for k in keys}


def paired(base, other, key="ndcg", eps=1e-9):
    w = sum(o[1][key] > b[1][key] + eps for b, o in zip(base, other))
    l = sum(o[1][key] < b[1][key] - eps for b, o in zip(base, other))
    return w, len(base) - w - l, l


def bootstrap_ci(base, other, key="ndcg", n=5000, seed=0):
    d = np.array([o[1][key] - b[1][key] for b, o in zip(base, other)])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_cases(split):
    qs = json.loads((HW / "eval/questions_unfiltered.json").read_text())
    return [q for q in qs if split == "all" or q["split"] == split]


HEADER = "nDCG@6  MRR@6  pgHit  paperHit | W/T/L vs ref  ΔnDCG [95% CI]"


def line(name, base, rows, extra=""):
    s = summary(rows)
    w, t, l = paired(base, rows)
    d, lo, hi = bootstrap_ci(base, rows)
    return (f"{name:26} {s['ndcg']:.3f}  {s['reciprocal_rank']:.3f}  {s['hit']:.2f}   {s['paper_hit']:.2f}    "
            f"| {w:2}/{t:2}/{l:2}   {d:+.3f} [{lo:+.3f},{hi:+.3f}]  {extra}")
