"""Extra measurements for the Homework 2 Part 1 discussion questions.

Reuses the starter code in homework_2/text_ir and the checkpoints the notebook saved in
homework_2/artifacts/teaching/. It does not change either. It writes small CSV/JSON files
to results/ next to this script:

1. Per-query metrics for all six retrievers on the validation claims, and paired
   bootstrap intervals for MiniLM + LoRA minus frozen MiniLM.
2. Cost: parameters, index size, corpus encoding time, peak GPU memory, and per-query
   latency on GPU and CPU.
3. Seed variance: retrains the custom model and LoRA with extra seeds. The weights go to
   homework_2/artifacts/seeds/, which is gitignored.

The official SciFact test claims are not used.

Run from anywhere, with the Python environment the notebook used:
    python analysis.py --hw2 ../../../homework_2 [--seeds 1 2]
"""

import argparse
import contextlib
import csv
import io
import json
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
METRICS = ["nDCG@10", "Recall@10", "MRR@10"]
GEMMA = ("google/embeddinggemma-300m", "57c266a740f537b4dc058e1b0cda161fd15afa75")
GEMMA_PROMPTS = {"query": "task: search result | query: ", "document": "title: none | text: "}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hw2", type=Path, default=HERE.parents[2] / "homework_2")
    parser.add_argument("--seeds", type=int, nargs="*", default=[1, 2])
    return parser.parse_args()


class Retrievers:
    """Builds each retriever once and scores any set of query records against the corpus."""

    def __init__(self, hw2: Path, documents, device):
        from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
        from text_ir.evaluate import bm25_weights

        self.hw2, self.device = hw2, device
        self.document_ids = sorted(documents)
        self.document_texts = [documents[did] for did in self.document_ids]
        self.vectorizer = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
        counts = self.vectorizer.fit_transform(self.document_texts)
        self.bm25 = bm25_weights(counts, k1=1.2, b=0.75)
        self.tfidf = TfidfTransformer(norm="l2")
        self.document_tfidf = self.tfidf.fit_transform(counts)
        self.cache = {}

    # Lexical -----------------------------------------------------------------
    def lexical_scores(self, name, query_texts):
        counts = self.vectorizer.transform(query_texts)
        if name == "BM25":
            return (counts.sign() @ self.bm25.T).toarray()
        return (self.tfidf.transform(counts) @ self.document_tfidf.T).toarray()

    # Neural ------------------------------------------------------------------
    @torch.inference_mode()
    def encode(self, model, tokenizer, texts, batch_size=8):
        from text_ir.evaluate import encode_texts

        model.eval()
        return torch.cat([
            encode_texts(model, tokenizer, texts[i : i + batch_size], self.device).cpu()
            for i in range(0, len(texts), batch_size)
        ])

    def custom_model(self, checkpoint):
        from text_ir.model import TextIREncoder
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        model = TextIREncoder(len(tokenizer), tokenizer.pad_token_id).to(self.device)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return model.eval(), tokenizer

    def minilm_model(self, checkpoint=None):
        from text_ir.lora import create_minilm

        with contextlib.redirect_stdout(io.StringIO()):
            model, tokenizer = create_minilm(self.hw2 / ".cache/models", rank=8, alpha=16)
        model = model.to(self.device)
        if checkpoint is not None:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=False)
        return model.eval(), tokenizer

    def gemma_model(self, device=None):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            GEMMA[0], revision=GEMMA[1], cache_folder=str(self.hw2 / ".cache/models"),
            device=str(device or self.device), model_kwargs={"dtype": torch.float32},
        )


def rank_metrics(scores, document_ids, records, query_ids, use_torch):
    """Top-10 metrics per query, with the same tie-breaking as the notebook."""
    from text_ir.evaluate import ranking_metrics

    rows = []
    for row, qid in enumerate(query_ids):
        if use_torch:
            top = torch.argsort(scores[row], descending=True, stable=True)[:10].tolist()
        else:
            top = np.argsort(-scores[row], kind="stable")[:10]
        rows.append(ranking_metrics(
            [document_ids[i] for i in top], set(records[qid]["positive_document_ids"])
        ))
    return rows


def evaluate_all(r: Retrievers, records, checkpoints, timings=None):
    """Per-query metrics for every retriever on one set of query records."""
    query_ids = sorted(records)
    texts = [records[qid]["text"] for qid in query_ids]
    out = {}
    for name in ("BM25", "TF-IDF"):
        out[name] = rank_metrics(
            r.lexical_scores(name, texts), r.document_ids, records, query_ids, False
        )

    def neural(name, model, tokenizer):
        key = (name, "documents")
        if key not in r.cache:
            r.cache[key] = r.encode(model, tokenizer, r.document_texts)
        queries = r.encode(model, tokenizer, texts)
        out[name] = rank_metrics(queries @ r.cache[key].T, r.document_ids, records, query_ids, True)

    model, tokenizer = r.custom_model(checkpoints["custom"])
    neural("Custom model", model, tokenizer)
    del model
    model, tokenizer = r.minilm_model(checkpoints["lora"])
    with model.encoder.disable_adapter():
        neural("MiniLM", model, tokenizer)
    neural("MiniLM + LoRA", model, tokenizer)
    del model

    if ("EmbeddingGemma", "documents") not in r.cache:
        gemma = r.gemma_model()
        r.cache[("EmbeddingGemma", "documents")] = gemma.encode(
            r.document_texts, prompt=GEMMA_PROMPTS["document"], batch_size=8,
            normalize_embeddings=True,
        )
    else:
        gemma = r.gemma_model()
    queries = gemma.encode(
        texts, prompt=GEMMA_PROMPTS["query"], batch_size=8, normalize_embeddings=True
    )
    out["EmbeddingGemma"] = rank_metrics(
        queries @ r.cache[("EmbeddingGemma", "documents")].T,
        r.document_ids, records, query_ids, False,
    )
    del gemma
    return query_ids, out


def summarize(per_query):
    return {
        name: {m: float(np.mean([row[m] for row in rows])) for m in METRICS}
        for name, rows in per_query.items()
    }


def paired_bootstrap(a_rows, b_rows, *, resamples=10_000, seed=0):
    """Mean of (b - a) per metric with a 95% percentile interval, plus wins/ties/losses."""
    rng = np.random.default_rng(seed)
    result = {}
    for m in METRICS:
        diff = np.array([b[m] - a[m] for a, b in zip(a_rows, b_rows)])
        samples = rng.choice(diff, size=(resamples, len(diff)), replace=True).mean(axis=1)
        low, high = np.percentile(samples, [2.5, 97.5])
        result[m] = {
            "mean_difference": float(diff.mean()), "ci95": [float(low), float(high)],
            "wins": int((diff > 1e-12).sum()), "ties": int((np.abs(diff) <= 1e-12).sum()),
            "losses": int((diff < -1e-12).sum()),
        }
    return result


def write_per_query(path, query_ids, records, per_query):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_id", "num_positives", "method", *METRICS])
        for name, rows in per_query.items():
            for qid, row in zip(query_ids, rows):
                writer.writerow([
                    qid, len(records[qid]["positive_document_ids"]), name,
                    *(f"{row[m]:.6f}" for m in METRICS),
                ])


def by_positive_count(query_ids, records, per_query):
    """Average metrics for single-evidence and multi-evidence claims separately."""
    groups = {"1 positive": [], "2+ positives": []}
    for i, qid in enumerate(query_ids):
        key = "1 positive" if len(records[qid]["positive_document_ids"]) == 1 else "2+ positives"
        groups[key].append(i)
    return {
        group: {
            "queries": len(indices),
            **{name: {m: float(np.mean([rows[i][m] for i in indices])) for m in METRICS}
               for name, rows in per_query.items()},
        }
        for group, indices in groups.items()
    }


# Cost ------------------------------------------------------------------------
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure_costs(r: Retrievers, validation, checkpoints):
    """Parameters, index size, corpus encode time, peak memory, and query latency."""
    query_texts = [validation[qid]["text"] for qid in sorted(validation)]
    cpu = torch.device("cpu")
    costs = {}

    for name in ("BM25", "TF-IDF"):
        matrix = r.bm25 if name == "BM25" else r.document_tfidf
        start = time.perf_counter()
        for text in query_texts:
            scores = r.lexical_scores(name, [text])
            np.argpartition(-scores[0], 10)[:10]
        costs[name] = {
            "parameters": 0, "trainable_parameters": 0,
            "index_mb": (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) / 2**20,
            "cpu_query_ms": 1000 * (time.perf_counter() - start) / len(query_texts),
        }

    def neural_costs(name, build, encode_one, encode_corpus):
        model = build(r.device)
        torch.cuda.reset_peak_memory_stats()
        sync(r.device)
        start = time.perf_counter()
        documents = encode_corpus(model)
        sync(r.device)
        encode_seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**20
        documents_gpu = torch.as_tensor(documents, device=r.device)
        latencies = {}
        for device, index in ((r.device, documents_gpu), (cpu, torch.as_tensor(documents))):
            if device != r.device:
                model = build(cpu)
            for text in query_texts[:5]:  # warm-up
                encode_one(model, text, device)
            times = []
            for text in query_texts:
                sync(device)
                start = time.perf_counter()
                query = torch.as_tensor(encode_one(model, text, device), device=device)
                torch.topk(index @ query.reshape(-1), 10)
                sync(device)
                times.append(1000 * (time.perf_counter() - start))
            latencies["gpu" if device == r.device else "cpu"] = statistics.median(times)
        network = model[0] if isinstance(model, tuple) else model
        params = sum(p.numel() for p in network.parameters())
        trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
        costs[name] = {
            "parameters": params,
            "trainable_parameters": trainable if name != "MiniLM" else 0,
            "embedding_dim": int(documents.shape[1]),
            "index_mb": documents.shape[0] * documents.shape[1] * 4 / 2**20,
            "corpus_encode_s_gpu": encode_seconds,
            "peak_gpu_mb_while_encoding": peak,
            "gpu_query_ms": latencies["gpu"], "cpu_query_ms": latencies["cpu"],
        }
        del model

    def torch_one(model_and_tokenizer):
        model, tokenizer = model_and_tokenizer

        def one(_, text, device):
            from text_ir.evaluate import encode_texts
            with torch.inference_mode():
                return encode_texts(model.to(device), tokenizer, [text], device)[0]
        return one

    def torch_corpus(model_and_tokenizer):
        model, tokenizer = model_and_tokenizer
        return r.encode(model.to(r.device), tokenizer, r.document_texts)

    for name, build in (
        ("Custom model", lambda d: r.custom_model(checkpoints["custom"])),
        ("MiniLM + LoRA", lambda d: r.minilm_model(checkpoints["lora"])),
    ):
        state = {}

        def builder(device, build=build, state=state):
            if "pair" not in state:
                state["pair"] = build(device)
            state["pair"][0].to(device)
            return state["pair"]

        neural_costs(
            name, builder,
            lambda pair, text, device: torch_one(pair)(None, text, device),
            torch_corpus,
        )
        params = sum(p.numel() for p in state["pair"][0].parameters())
        costs[name]["parameters"] = params
        costs[name]["trainable_parameters"] = sum(
            p.numel() for p in state["pair"][0].parameters() if p.requires_grad
        )
        state["pair"][0].to(cpu)
        torch.cuda.empty_cache()

    gemma_state = {}

    def gemma_build(device):
        if "model" not in gemma_state:
            gemma_state["model"] = r.gemma_model(device)
        gemma_state["model"].to(str(device))
        return gemma_state["model"]

    neural_costs(
        "EmbeddingGemma", gemma_build,
        lambda model, text, device: model.encode(
            [text], prompt=GEMMA_PROMPTS["query"], normalize_embeddings=True,
            convert_to_tensor=True, device=str(device),
        )[0],
        lambda model: model.encode(
            r.document_texts, prompt=GEMMA_PROMPTS["document"], batch_size=8,
            normalize_embeddings=True,
        ),
    )
    costs["EmbeddingGemma"]["trainable_parameters"] = 0
    costs["MiniLM"] = {**costs["MiniLM + LoRA"], "trainable_parameters": 0}
    costs["MiniLM"]["parameters"] -= costs["MiniLM + LoRA"]["trainable_parameters"]
    torch.cuda.empty_cache()
    return costs


# Seeds -----------------------------------------------------------------------
def retrain(hw2, documents, splits, device, seeds):
    """Train both models again with other seeds; return validation metrics and timing."""
    from text_ir.evaluate import evaluate_holdout
    from text_ir.lora import create_minilm
    from text_ir.model import TextIREncoder, train_model
    from transformers import AutoTokenizer

    out_dir = hw2 / "artifacts/seeds"
    rows = []
    for seed in seeds:
        for name in ("Custom model", "MiniLM + LoRA"):
            torch.manual_seed(seed)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                if name == "Custom model":
                    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
                    model = TextIREncoder(len(tokenizer), tokenizer.pad_token_id).to(device)
                    settings = {"epochs": 50, "batch_size": 16, "learning_rate": 3e-4}
                    path = out_dir / f"custom-seed{seed}.pt"
                else:
                    model, tokenizer = create_minilm(hw2 / ".cache/models", rank=8, alpha=16)
                    model = model.to(device)
                    settings = {"epochs": 20, "batch_size": 8, "learning_rate": 1e-4}
                    path = out_dir / f"lora-seed{seed}.pt"
                sync(device)
                start = time.perf_counter()
                train_model(model, tokenizer, documents, splits, device,
                            checkpoint=path, seed=seed, **settings)
                sync(device)
                seconds = time.perf_counter() - start
            scores = [float(x) for x in re.findall(r"validation nDCG@10=([0-9.]+)", log.getvalue())]
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=name == "Custom model")
            metrics = evaluate_holdout(model, tokenizer, documents, splits["holdout"], device)
            rows.append({
                "method": name, "seed": seed, "train_seconds": seconds,
                "best_epoch": int(np.argmax(scores)) + 1, "epochs": settings["epochs"],
                **metrics,
            })
            (out_dir / f"{path.stem}.log").write_text(log.getvalue())
            print(f"  {name} seed {seed}: nDCG@10={metrics['nDCG@10']:.3f} "
                  f"(best epoch {rows[-1]['best_epoch']}, {seconds:.0f}s)", flush=True)
            del model
            torch.cuda.empty_cache()
    return rows


def main():
    args = parse_args()
    hw2 = args.hw2.resolve()
    sys.path.insert(0, str(hw2))
    from text_ir.data import read_dataset
    from text_ir.model import select_device

    RESULTS.mkdir(exist_ok=True)
    device = select_device()
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    data = hw2 / "data/scifact"
    documents, splits = read_dataset(data, hw2 / "text_ir/splits.json")
    validation = splits["holdout"]
    checkpoints = {
        "custom": hw2 / "artifacts/teaching/custom.pt",
        "lora": hw2 / "artifacts/teaching/lora.pt",
    }
    r = Retrievers(hw2, documents, device)

    print("1. Validation, per query", flush=True)
    query_ids, per_query = evaluate_all(r, validation, checkpoints)
    write_per_query(RESULTS / "validation_per_query.csv", query_ids, validation, per_query)
    report = {
        "validation_queries": len(query_ids),
        "validation": summarize(per_query),
        "validation_by_positive_count": by_positive_count(query_ids, validation, per_query),
        "lora_minus_minilm_validation": paired_bootstrap(
            per_query["MiniLM"], per_query["MiniLM + LoRA"]
        ),
    }

    print("2. Cost", flush=True)
    report["costs"] = measure_costs(r, validation, checkpoints)

    if args.seeds:
        print("3. Seeds", args.seeds, flush=True)
        report["seed_runs"] = retrain(hw2, documents, splits, device, args.seeds)

    report["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    report["torch"] = torch.__version__
    (RESULTS / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["validation"], indent=1))


if __name__ == "__main__":
    main()
