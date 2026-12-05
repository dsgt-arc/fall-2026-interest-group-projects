"""E6: LLM reranking of fused candidates with the allowed Gemma chat models."""

import hashlib
import json
import sys
import time
import urllib.request
from dataclasses import replace

from clef_rag.config import OLLAMA_HOST
from clef_rag.models import LocalModels
from harness import HEADER, WORK, Config, Corpus, line, load_cases, metrics_for

CACHE = WORK / "llm-cache"
CACHE.mkdir(exist_ok=True)
REF = Config(name="E0+E1 exact, no intro", intro=False)

PW_SYSTEM = (
    "You judge passages for a search engine over CLEF 2026 working-notes papers. "
    "Score how useful the passage is for answering the question: "
    "3 = directly states the answer; 2 = partially answers or gives key supporting detail; "
    "1 = same topic but does not answer; 0 = unrelated. Judge only the passage text."
)
LW_SYSTEM = (
    "You rank passages for a search engine over CLEF 2026 working-notes papers. "
    "Order the passage identifiers from most to least useful for answering the question. "
    "A passage that directly states the answer ranks above one that is only on the same topic. "
    "Include every identifier exactly once."
)
PW_SCHEMA = {"type": "object", "properties": {"score": {"type": "integer", "minimum": 0, "maximum": 3}}, "required": ["score"]}
LW_SCHEMA = {"type": "object", "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}}, "required": ["ranking"]}

_models = {}
STATS = {"calls": 0, "cached": 0, "seconds": 0.0, "failures": 0}


def hardware():
    """Record where each loaded model runs, so latency numbers carry their context."""
    with urllib.request.urlopen(f"{OLLAMA_HOST}/api/ps", timeout=5) as r:
        return {m["name"]: ("GPU" if m["size_vram"] >= m["size"] else "CPU/partial") for m in json.load(r)["models"]}


def chat(model, system, user, schema, max_tokens):
    lm = _models.setdefault(model, LocalModels(model))
    key = hashlib.sha256(json.dumps([model, lm.digest(model), system, user, schema, max_tokens]).encode()).hexdigest()
    path = CACHE / f"{key}.json"
    if path.exists():
        STATS["cached"] += 1
        return json.loads(path.read_text())
    t = time.perf_counter()
    try:
        out = {"ok": True, "value": lm.chat(system, user, schema=schema, max_tokens=max_tokens)}
    except Exception as exc:  # noqa: BLE001 - record the failure and continue
        out = {"ok": False, "error": str(exc)}
        STATS["failures"] += 1
    out["seconds"] = time.perf_counter() - t
    STATS["calls"] += 1
    STATS["seconds"] += out["seconds"]
    path.write_text(json.dumps(out))
    return out


def fmt(p):
    return f"Paper: {p['title']}\n{p['text']}"


def pointwise(question, cands, model):
    scores, secs = [], 0.0
    for p in cands:
        r = chat(model, PW_SYSTEM, f"Question: {question}\n\nPassage:\n{fmt(p)}", PW_SCHEMA, 20)
        secs += r["seconds"]
        scores.append(r["value"]["score"] if r["ok"] else 0)
    order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))  # ties keep fused order
    return [cands[i] for i in order], secs


def listwise(question, cands, model):
    body = "\n\n".join(f"[{i + 1}] {fmt(p)}" for i, p in enumerate(cands))
    r = chat(model, LW_SYSTEM, f"Question: {question}\n\nPassages:\n{body}", LW_SCHEMA, 200)
    order, seen = [], set()
    if r["ok"]:
        for i in r["value"]["ranking"]:
            if isinstance(i, int) and 1 <= i <= len(cands) and i not in seen:
                seen.add(i)
                order.append(i - 1)
    order += [i for i in range(len(cands)) if i + 1 not in seen]  # missing -> fused order
    return [cands[i] for i in order], r["seconds"]


def evaluate(corpus, cases, method, model, n):
    rows, lat, pool = [], [], []
    for c in cases:
        cands = corpus.search(c["question"], replace(REF, top_k=n))
        ranked, secs = (cands, 0.0) if method is None else method(c["question"], cands, model)
        rows.append((c["id"], metrics_for(ranked[:6], c)))
        pool.append(any((s["document_id"], s["page"]) in {(g["paper"], p) for g in c["gold_sources"] for p in g["pages"]} for s in cands))
        lat.append(secs)
    return rows, lat, sum(pool) / len(pool)


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    corpus = Corpus()
    cases = load_cases(split)
    base, _, _ = evaluate(corpus, cases, None, None, 6)
    for n in (6, 10, 20, 30):
        print(f"candidate pool recall (gold page in top {n:2}): {evaluate(corpus, cases, None, None, n)[2]:.2f}")
    runs = [
        ("PW gemma3:4b  top10", pointwise, "gemma3:4b", 10),
        ("PW gemma3:12b top10", pointwise, "gemma3:12b", 10),
        ("LW gemma3:4b  top10", listwise, "gemma3:4b", 10),
        ("LW gemma3:12b top10", listwise, "gemma3:12b", 10),
        ("PW gemma3:4b  top20", pointwise, "gemma3:4b", 20),
        ("PW gemma3:12b top20", pointwise, "gemma3:12b", 20),
    ]
    print(f"\n{split} n={len(cases)}".ljust(27), HEADER, " rerank s/query median (p90)")
    print(line(REF.name, base, base))
    for name, method, model, n in runs:
        rows, lat, _ = evaluate(corpus, cases, method, model, n)
        lat = sorted(lat)
        print(line(name, base, rows, f"{lat[len(lat) // 2]:.1f} ({lat[int(len(lat) * 0.9)]:.1f})"), flush=True)
    print("\nhardware:", hardware(), "\nLLM stats:", STATS)
