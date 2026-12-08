"""Offline retrieval sweep over the persisted index.

Loads every passage vector from Chroma once, embeds each question once per query
prompt, and replays the application's hybrid retrieval and evidence selection in
NumPy so that many configurations can be scored without re-embedding the corpus.
EmbeddingGemma is trained with Matryoshka representation learning, so smaller
embedding dimensions are evaluated by truncating and renormalizing its vectors.

    uv run --project ../../../homework_1/clef-rag python experiments.py
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import fmean

import numpy as np
from rank_bm25 import BM25Okapi

from clef_rag.index import Index
from clef_rag.metrics import aggregate_retrieval_metrics, retrieval_metrics
from clef_rag.models import LocalModels
from clef_rag.retrieve import lexical_tokens, overlaps, source_record

HERE = Path(__file__).resolve().parent
STARTER = HERE.parents[2] / "homework_1" / "clef-rag"

QUERY_PROMPTS = {
    "search": "task: search result | query: ",
    "qa": "task: question answering | query: ",
}


@dataclass(frozen=True)
class Config:
    name: str
    dense_weight: float = 0.5
    sparse_weight: float = 0.5
    candidates: int = 20
    dim: int = 768
    rrf_c: int = 60
    intro: str = "first"  # first | second | none
    prompt: str = "search"
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    top_k: int = 6


class Corpus:
    def __init__(self, index):
        result = index.collection.get(include=["documents", "metadatas", "embeddings"])
        self.ids = result["ids"]
        self.texts = result["documents"]
        self.meta = result["metadatas"]
        self.vectors = np.asarray(result["embeddings"], dtype=np.float32)
        self.tokens = [lexical_tokens(text) for text in self.texts]
        self.doc_ids = np.array([m["document_id"] for m in self.meta])
        self.tracks = np.array([m["track"].casefold() for m in self.meta])
        self._truncated = {}
        self._bm25 = {}

    def unit_vectors(self, dim):
        if dim not in self._truncated:
            v = self.vectors[:, :dim]
            self._truncated[dim] = v / np.linalg.norm(v, axis=1, keepdims=True)
        return self._truncated[dim]

    def bm25(self, rows, k1, b):
        key = (rows.tobytes() if len(rows) < len(self.ids) else "all", k1, b)
        if key not in self._bm25:
            self._bm25[key] = BM25Okapi([self.tokens[i] for i in rows], k1=k1, b=b)
        return self._bm25[key]


def query_embeddings(models, questions, cache_path):
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    underlying = models.embeddings().underlying
    for prompt in QUERY_PROMPTS.values():
        missing = [q for q in questions if prompt + q not in cache]
        for text, vector in zip(
            missing, underlying.embed_documents([prompt + q for q in missing]) if missing else []
        ):
            cache[prompt + text] = vector
    cache_path.write_text(json.dumps(cache))
    return {key: np.asarray(value, dtype=np.float32) for key, value in cache.items()}


def ranked_rows(corpus, rows, query_vector, question, config):
    """Weighted reciprocal rank fusion over dense and BM25 candidate lists."""
    depth = min(config.candidates, len(rows))
    lists = []
    if config.dense_weight:
        q = query_vector[: config.dim]
        scores = corpus.unit_vectors(config.dim)[rows] @ (q / np.linalg.norm(q))
        lists.append((config.dense_weight, rows[np.argsort(-scores, kind="stable")[:depth]]))
    if config.sparse_weight:
        scores = corpus.bm25(rows, config.bm25_k1, config.bm25_b).get_scores(
            lexical_tokens(question)
        )
        lists.append((config.sparse_weight, rows[np.argsort(-scores, kind="stable")[:depth]]))
    fused = {}
    for weight, ranking in lists:
        for rank, row in enumerate(ranking, 1):
            fused[int(row)] = fused.get(int(row), 0.0) + weight / (rank + config.rrf_c)
    return sorted(fused, key=fused.get, reverse=True)


def record(corpus, row):
    return source_record(
        type("D", (), {"metadata": corpus.meta[row], "page_content": corpus.texts[row]})
    )


def search(corpus, case, query_vector, config):
    paper_ids = case.get("papers") or None
    mask = np.ones(len(corpus.ids), dtype=bool)
    if paper_ids:
        mask &= np.isin(corpus.doc_ids, paper_ids)
    if case.get("track"):
        mask &= np.char.find(corpus.tracks, case["track"].casefold()) >= 0
    rows = np.flatnonzero(mask)
    if paper_ids and len(paper_ids) > 1:
        groups = [
            ranked_rows(corpus, rows[corpus.doc_ids[rows] == p], query_vector, case["question"], config)
            for p in paper_ids
        ]
        ranked = [g[i] for i in range(config.candidates) for g in groups if len(g) > i]
    else:
        ranked = ranked_rows(corpus, rows, query_vector, case["question"], config)
    leading = paper_ids or ([corpus.doc_ids[ranked[0]]] if ranked and config.intro != "none" else [])
    intros = []
    for document_id in leading:
        candidates = rows[corpus.doc_ids[rows] == document_id]
        intros.append(
            min(candidates, key=lambda r: (corpus.meta[r]["page"], corpus.meta[r]["start_char"]))
        )
    order = intros + ranked
    if config.intro == "second" and not paper_ids and ranked:
        order = ranked[:1] + intros + ranked[1:]
    selected = []
    for row in order:
        item = record(corpus, row)
        if not any(overlaps(item, previous) for previous in selected):
            selected.append(item)
        if len(selected) == config.top_k:
            break
    return selected


def paper_scores(sources, gold_sources):
    gold = {g["paper"] for g in gold_sources}
    papers = list(dict.fromkeys(s["document_id"] for s in sources))
    first = next((i for i, p in enumerate(papers, 1) if p in gold), None)
    return {
        "paper_recall": len(gold & set(papers)) / len(gold),
        "paper_rr": 1 / first if first else 0.0,
    }


def score(corpus, cases, embeddings, config):
    rows = []
    for case in cases:
        vector = embeddings[QUERY_PROMPTS[config.prompt] + case["question"]]
        sources = search(corpus, case, vector, config)
        rows.append(
            {
                "id": case["id"],
                "retrieval_metrics": retrieval_metrics(sources, case["gold_sources"]),
                **paper_scores(sources, case["gold_sources"]),
                "retrieved_pages": [[s["document_id"], s["page"]] for s in sources],
            }
        )
    summary = aggregate_retrieval_metrics(rows)
    return {
        "page_mrr@6": summary["6"]["mrr"],
        "page_ndcg@6": summary["6"]["ndcg"],
        "page_recall@6": summary["6"]["recall"],
        "page_hit@1": summary["1"]["hit_rate"],
        "page_hit@6": summary["6"]["hit_rate"],
        "paper_recall@6": fmean(r["paper_recall"] for r in rows),
        "paper_mrr@6": fmean(r["paper_rr"] for r in rows),
        "per_question": rows,
    }


BASE = Config("baseline")
SWEEP = [
    BASE,
    replace(BASE, name="dense-only", sparse_weight=0),
    replace(BASE, name="bm25-only", dense_weight=0),
    *[replace(BASE, name=f"dim-{d}", dim=d) for d in (512, 256, 128)],
    *[replace(BASE, name=f"dense-only-dim-{d}", sparse_weight=0, dim=d) for d in (512, 256, 128)],
    *[replace(BASE, name=f"candidates-{k}", candidates=k) for k in (10, 50, 100)],
    replace(BASE, name="weights-0.7-dense", dense_weight=0.7, sparse_weight=0.3),
    replace(BASE, name="weights-0.3-dense", dense_weight=0.3, sparse_weight=0.7),
    replace(BASE, name="rrf-c-20", rrf_c=20),
    replace(BASE, name="intro-none", intro="none"),
    replace(BASE, name="intro-second", intro="second"),
    replace(BASE, name="prompt-qa", prompt="qa"),
    replace(BASE, name="bm25-k1-1.2-b-0.9", bm25_k1=1.2, bm25_b=0.9),
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index-dir", type=Path, default=STARTER / "index")
    parser.add_argument(
        "--questions",
        type=Path,
        nargs="+",
        default=[STARTER / "eval" / "questions.json", HERE / "eval" / "open_questions.json"],
    )
    parser.add_argument("--configs", type=Path, help="JSON list of Config fields to run instead of the sweep")
    parser.add_argument("--output", type=Path, default=HERE / "results" / "experiments.json")
    args = parser.parse_args(argv)
    cases = [c for path in args.questions for c in json.loads(path.read_text()) if c.get("gold_sources")]
    sets = {
        "pilot": [c for c in cases if c["id"].split("-")[0] != "open"],
        "open-dev": [c for c in cases if c.get("split") == "dev"],
        "open-test": [c for c in cases if c.get("split") == "test"],
    }
    configs = [Config(**c) for c in json.loads(args.configs.read_text())] if args.configs else SWEEP
    with Index(args.index_dir) as index:
        models = LocalModels()
        corpus = Corpus(index)
        embeddings = query_embeddings(
            models, [c["question"] for c in cases], args.index_dir / "experiment-query-cache.json"
        )
        results = []
        for config in configs:
            row = {"config": asdict(config)}
            for name, subset in sets.items():
                if subset:
                    row[name] = score(corpus, subset, embeddings, config)
            results.append(row)
            print(
                f"{config.name:24s} "
                + "  ".join(
                    f"{name}: mrr {row[name]['page_mrr@6']:.3f} ndcg {row[name]['page_ndcg@6']:.3f} "
                    f"paper {row[name]['paper_recall@6']:.2f}"
                    for name in sets
                    if name in row
                ),
                flush=True,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
