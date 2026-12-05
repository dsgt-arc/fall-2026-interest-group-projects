"""E7: HyDE — embed an LLM-written hypothetical passage for the dense branch."""

import sys

import numpy as np
from clef_rag.retrieve import lexical_tokens, overlaps
from harness import HEADER, Corpus, line, load_cases, metrics_for
from rerank import REF, STATS, chat, hardware

SYSTEM = (
    "Write one short passage (at most 120 words) in the style of a CLEF 2026 working-notes paper "
    "that would answer the question. Invent plausible specifics if needed; do not mention uncertainty."
)


def search(corpus, qvec, bm25_text, cfg=REF):
    v = qvec[: cfg.dims] / np.linalg.norm(qvec[: cfg.dims])
    dense = np.argsort(-(corpus.matrix(cfg.dims) @ v))[: cfg.depth]
    lex = np.argsort(-corpus.bm25.get_scores(lexical_tokens(bm25_text)))[: cfg.depth]
    score = {}
    for w, ranked in ((cfg.w_dense, dense), (1 - cfg.w_dense, lex)):
        for r, i in enumerate(ranked, 1):
            score[int(i)] = score.get(int(i), 0.0) + w / (r + cfg.c)
    selected = []
    for i in sorted(score, key=lambda i: -score[i]):
        item = corpus.record(i)
        if not any(overlaps(item, p) for p in selected):
            selected.append(item)
        if len(selected) == cfg.top_k:
            break
    return selected


def run(corpus, cases, variant, model):
    rows, lat = [], []
    for c in cases:
        q = c["question"]
        qv = corpus.qvec(q)
        secs = 0.0
        if variant == "ref":
            vec, text = qv, q
        else:
            r = chat(model, SYSTEM, q, None, 220)
            hypo, secs = (r["value"] if r["ok"] else ""), r["seconds"]
            hv = np.asarray(corpus.embedder.embed_documents([f"title: none | text: {hypo}"])[0], dtype=np.float32)
            avg = qv / np.linalg.norm(qv) + hv / np.linalg.norm(hv)
            vec, text = {"hyde-only": (hv, q), "avg": (avg, q), "avg+bm25": (avg, q + " " + hypo)}[variant]
        rows.append((c["id"], metrics_for(search(corpus, vec, text), c)))
        lat.append(secs)
    return rows, lat


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    corpus = Corpus()
    cases = load_cases(split)
    style = {c["id"]: c["style"] for c in cases}
    base, _ = run(corpus, cases, "ref", None)

    def by_style(rows):
        return "/".join(f"{np.mean([m['ndcg'] for i, m in rows if style[i] == k]):.3f}" for k in ("named", "descriptive"))

    print(f"{split} n={len(cases)}".ljust(26), HEADER, " nDCG named/descr  gen s/query median")
    print(line(REF.name, base, base, by_style(base)))
    for model in ("gemma3:4b", "gemma3:12b"):
        for variant in ("hyde-only", "avg", "avg+bm25"):
            rows, lat = run(corpus, cases, variant, model)
            print(line(f"{variant} {model}", base, rows, f"{by_style(rows)}   {sorted(lat)[len(lat) // 2]:.1f}"), flush=True)
    print("\nhardware:", hardware(), "\nLLM stats:", STATS)
