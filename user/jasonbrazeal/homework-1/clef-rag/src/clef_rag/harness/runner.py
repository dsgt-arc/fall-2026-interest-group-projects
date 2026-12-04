"""Run the full evaluation matrix from one command and record everything it did."""

import argparse
import io
import json
import logging
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from clef_rag.config import CHAT_PORTS, EMBED_MODEL, EMBED_PORT, LLAMA_HOST
from clef_rag.harness.cache import JsonCache, file_digest
from clef_rag.harness.capacity import BudgetedModels
from clef_rag.harness.config import (
    EmbeddingConfig,
    HarnessConfig,
    SystemConfig,
    load_config,
)
from clef_rag.harness.generation_eval import (
    aggregate as aggregate_generation,
)
from clef_rag.harness.generation_eval import (
    base_row,
    generate,
    generation_key,
    generator_prompt_hash,
    judge,
    judgment_key,
    scores,
)
from clef_rag.harness.indexes import (
    build_index,
    index_dir_for,
    index_size_bytes,
    needs_ingest,
)
from clef_rag.harness.judge import judge_prompt_hash
from clef_rag.harness.questions import (
    GenerationQuestion,
    RetrievalQuestion,
    load_generation,
    load_retrieval,
    select,
    validate_views,
)
from clef_rag.harness.report import comparison_json, comparisons, render_summary
from clef_rag.harness.retrieval_eval import aggregate as aggregate_retrieval
from clef_rag.harness.retrieval_eval import latency_probe, score_question
from clef_rag.index import Index
from clef_rag.models import LocalModels
from clef_rag.retrieve import Retriever

DEFAULT_RATES: dict[str, float] = {
    "ingest_seconds": 120.0,
    "ingest_cold_seconds": 900.0,
    "retrieval_seconds": 1.0,
    "generation_seconds": 8.0,
    "judge_seconds": 6.0,
}
MIN_SAMPLES_FOR_RATE: int = 3
LATENCY_PROBE_QUESTIONS: int = 20
PACKAGES: tuple[str, ...] = (
    "chromadb",
    "ir-measures",
    "langchain-core",
    "langchain-openai",
    "numpy",
    "rank-bm25",
)


class Tee(io.TextIOBase):
    """Write to the original stream and a log file, so console.log mirrors the terminal."""

    def __init__(self, stream: io.TextIOBase, log: io.TextIOBase, lock: threading.Lock):
        self.stream, self.log, self.lock = stream, log, lock

    def write(self, text: str) -> int:
        with self.lock:
            self.stream.write(text)
            self.log.write(text)
        return len(text)

    def flush(self) -> None:
        with self.lock:
            self.stream.flush()
            self.log.flush()

    def isatty(self) -> bool:
        return self.stream.isatty()


def say(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return f"{seconds:.0f}s"
    return f"{minutes // 60}h {minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"


def git_state(root: Path) -> dict:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "sha": git("rev-parse", "--short=7", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", ".")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"sha": "nogit", "dirty": True}


def server_info(port: int) -> dict:
    """Record what llama.cpp reports about its loaded model, in place of a digest."""
    try:
        with urlopen(f"http://{LLAMA_HOST}:{port}/props", timeout=5) as response:
            props = json.loads(response.read())
    except (URLError, OSError, json.JSONDecodeError) as exc:
        return {"port": port, "error": str(exc)}
    return {
        "port": port,
        "model_alias": props.get("model_alias"),
        "model_path": props.get("model_path"),
        "model_ftype": props.get("model_ftype"),
        "total_slots": props.get("total_slots"),
        "n_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
        "build_info": props.get("build_info"),
    }


def package_versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def load_rates(path: Path) -> dict[str, float]:
    stored = json.loads(path.read_text()) if path.is_file() else {}
    return {key: stored.get(key, value) for key, value in DEFAULT_RATES.items()}


def update_rate(
    path: Path,
    key: str,
    total_seconds: float,
    count: int,
    min_samples: int = MIN_SAMPLES_FOR_RATE,
) -> None:
    """Blend an observed per-unit rate into runs/timings.json so estimates self-calibrate."""
    if count < min_samples:
        return
    stored = json.loads(path.read_text()) if path.is_file() else {}
    observed = total_seconds / count
    previous = stored.get(key)
    stored[key] = observed if previous is None else 0.5 * previous + 0.5 * observed
    stored[f"{key}_samples"] = stored.get(f"{key}_samples", 0) + count
    stored["updated_at"] = datetime.now(UTC).isoformat()
    path.write_text(json.dumps(stored, indent=2) + "\n")


@dataclass
class Plan:
    systems: list[SystemConfig]
    retrieval: list[RetrievalQuestion]
    generation: list[GenerationQuestion]
    ingests: dict[EmbeddingConfig, list[str]]
    reused_indexes: list[str]
    cached_generations: int = 0
    cached_judgments: int = 0
    generations_needed: int = 0
    judgments_needed: int = 0
    estimate: dict[str, float] = field(default_factory=dict)

    @property
    def generating(self) -> list[SystemConfig]:
        return [s for s in self.systems if s.generation]


@dataclass
class Context:
    config: HarnessConfig
    root: Path
    run_dir: Path
    workers: int
    batch_size: int
    generations: JsonCache
    judgments: JsonCache
    generator_hash: str
    judge_hash: str
    timings: Path
    errors: logging.Logger


def make_plan(
    config: HarnessConfig,
    systems: list[SystemConfig],
    retrieval: list[RetrievalQuestion],
    generation: list[GenerationQuestion],
    generations: JsonCache,
    judgments: JsonCache,
    rates: dict[str, float],
) -> Plan:
    ingests: dict[EmbeddingConfig, list[str]] = {}
    reused = []
    for system in systems:
        if needs_ingest(config, system.embedding):
            ingests.setdefault(system.embedding, []).append(system.name)
        else:
            reused.append(system.name)
    plan = Plan(systems, retrieval, generation, ingests, reused)
    generator_hash, judge_hash = generator_prompt_hash(), judge_prompt_hash()
    for system in plan.generating:
        for question in generation:
            cached = generations.get(
                generation_key(question, system, config.generator, generator_hash)
            )
            if cached is None:
                plan.generations_needed += 1
                plan.judgments_needed += 1
                continue
            plan.cached_generations += 1
            if not cached["supported"]:
                continue
            key = judgment_key(cached, question, config.judge, judge_hash)
            if key in judgments:
                plan.cached_judgments += 1
            else:
                plan.judgments_needed += 1
    warm = (config.index_dir / "embedding-cache").is_dir()
    plan.estimate = {
        "ingest": len(ingests)
        * rates["ingest_seconds" if warm else "ingest_cold_seconds"],
        "retrieval": len(systems) * len(retrieval) * rates["retrieval_seconds"],
        "generation": plan.generations_needed * rates["generation_seconds"],
        "judging": plan.judgments_needed * rates["judge_seconds"],
    }
    return plan


def render_plan(
    config: HarnessConfig, plan: Plan, split: str, run_dir: Path, root: Path
) -> str:
    def counts(questions: list) -> str:
        dev = sum(q.split == "dev" for q in questions)
        return f"{len(questions)} ({dev} dev / {len(questions) - dev} test)"

    names = ", ".join(s.name for s in plan.systems)
    ingest_names = ", ".join(n for names_ in plan.ingests.values() for n in names_)
    lines = [
        f"Config: {config.path.relative_to(root) if config.path.is_relative_to(root) else config.path}",
        f"Systems: {len(plan.systems)} ({names})",
        f"Split: {split}",
        f"Questions: {counts(plan.retrieval)} retrieval, {counts(plan.generation)} generation",
        f"Generator: {config.generator} (fixed)   Judge: {config.judge} (fixed)",
        "",
        "What will happen:",
        f"  ingest      {len(plan.ingests)} embedding configuration(s) need a new index"
        + (f" ({ingest_names})" if ingest_names else ""),
        f"  retrieval   {len(plan.systems)} systems x {len(plan.retrieval)} questions",
        (
            f"  generation  {len(plan.generating)} systems x {len(plan.generation)} questions"
            f" ({plan.generations_needed} new)"
        ),
        f"  judging     up to {plan.judgments_needed} new answers",
        (
            f"Reused: indexes for {', '.join(plan.reused_indexes) or 'none'}; "
            f"{plan.cached_generations} cached generations, {plan.cached_judgments} cached judgments"
        ),
        "",
        f"Estimated time: ~{duration(sum(plan.estimate.values()))}",
        "  "
        + "   ".join(f"{stage} ~{duration(s)}" for stage, s in plan.estimate.items()),
        "  (rates self-calibrate from runs/timings.json)",
    ]
    if split != "dev":
        lines += [
            "",
            "WARNING: the test split is reserved for a single run of the final configuration.",
        ]
    lines += ["", f"Output: {run_dir.relative_to(root)}/"]
    return "\n".join(lines)


class PartWriter:
    """Flush completed rows to numbered part files so a crash loses at most one batch."""

    def __init__(self, directory: Path, stage: str, batch_size: int) -> None:
        self.directory, self.stage, self.batch_size = directory, stage, batch_size
        self.buffer: list[dict] = []
        self.parts = 0
        directory.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        self.buffer.append(row)
        if len(self.buffer) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        self.parts += 1
        path = self.directory / f"{self.stage}-{self.parts:04d}.jsonl"
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.buffer)
        )
        self.buffer = []


def merge_parts(parts_dir: Path, output: Path, order: list[str]) -> dict[str, int]:
    """Merge part files into one line per question and return each question's line."""
    merged: dict[str, dict] = {}
    for path in sorted(parts_dir.glob("*.jsonl")):
        stage = path.name.split("-", 1)[0]
        for line in path.read_text().splitlines():
            row = json.loads(line)
            merged.setdefault(row["id"], {"id": row["id"]})[stage] = row
    position = {question_id: i for i, question_id in enumerate(order)}
    ids = sorted(merged, key=lambda q: (position.get(q, len(order)), q))
    output.write_text(
        "".join(json.dumps(merged[q], ensure_ascii=False) + "\n" for q in ids)
    )
    shutil.rmtree(parts_dir)
    return {question_id: line for line, question_id in enumerate(ids, 1)}


def record_error(
    context: Context, system: str, stage: str, question_id: str, exc: BaseException
) -> str:
    message = f"{type(exc).__name__}: {exc}"
    context.errors.error(
        "%s %s %s %s\n%s",
        system,
        stage,
        question_id,
        message,
        "".join(traceback.format_exception(exc)),
    )
    return message


def run_retrieval(
    context: Context,
    system: SystemConfig,
    retriever: Retriever,
    questions: list[RetrievalQuestion],
    writer: PartWriter,
) -> tuple[list[dict], dict[str, list[dict]], list[float]]:
    config = context.config

    def task(question: RetrievalQuestion) -> tuple[dict, list[dict] | None]:
        try:
            row = score_question(
                retriever,
                question,
                config.cutoffs,
                config.depths,
                config.deep_candidates,
            )
        except Exception as exc:  # noqa: BLE001 - one failed question must not end a multi-hour run
            message = record_error(context, system.name, "retrieval", question.id, exc)
            return {"id": question.id, "split": question.split, "error": message}, None
        return row, row["retrieved"]

    rows, retrieved = [], {}
    started = time.perf_counter()
    with ThreadPoolExecutor(context.workers) as pool:
        futures = [pool.submit(task, q) for q in questions]
        for done, future in enumerate(as_completed(futures), 1):
            row, sources = future.result()
            rows.append(row)
            writer.add(row)
            if sources is not None:
                retrieved[row["id"]] = sources
            if done % 25 == 0 or done == len(futures):
                say(f"{system.name}: retrieval {done}/{len(futures)}")
    writer.flush()
    update_rate(
        context.timings, "retrieval_seconds", time.perf_counter() - started, len(rows)
    )
    probe = latency_probe(retriever, questions, LATENCY_PROBE_QUESTIONS)
    return rows, retrieved, probe


def run_generation(
    context: Context,
    system: SystemConfig,
    retriever: Retriever,
    questions: list[GenerationQuestion],
    retrieved: dict[str, list[dict]],
    writer: PartWriter,
) -> list[dict]:
    """Generate with the fixed generator and judge with the fixed judge, overlapping both.

    Generation and judging use different llama.cpp servers, so each has its own bounded
    thread pool and a finished generation is handed straight to the judge pool.
    """
    config = context.config
    generator, judge_models = (
        BudgetedModels(config.generator),
        BudgetedModels(config.judge),
    )

    def finish(row: dict) -> dict:
        row["scores"] = scores(row)
        return row

    def judge_task(
        question: GenerationQuestion, sources: list[dict], row: dict
    ) -> dict:
        try:
            row["judge"] = judge(
                question,
                sources,
                row["generation"],
                config.judge,
                context.judge_hash,
                judge_models,
                context.judgments,
            )
        except Exception as exc:  # noqa: BLE001 - keep the answer; exclude it from judged metrics
            row["judge_error"] = record_error(
                context, system.name, "judge", question.id, exc
            )
        return finish(row)

    def generation_task(
        question: GenerationQuestion, judge_pool: ThreadPoolExecutor
    ) -> dict | Future:
        try:
            sources = retrieved.get(question.id) or retriever.search(question.question)
            row = base_row(question, sources)
            key = generation_key(
                question, system, config.generator, context.generator_hash
            )
            row["generation"] = generate(
                question, sources, key, generator, context.generations
            )
        except Exception as exc:  # noqa: BLE001 - one failed question must not end a multi-hour run
            message = record_error(context, system.name, "generation", question.id, exc)
            return {"id": question.id, "split": question.split, "error": message}
        if row["generation"]["supported"]:
            return judge_pool.submit(judge_task, question, sources, row)
        return finish(row)

    rows: list[dict] = []
    started = time.perf_counter()
    with (
        ThreadPoolExecutor(context.workers) as generation_pool,
        ThreadPoolExecutor(context.workers) as judge_pool,
    ):
        futures = [
            generation_pool.submit(generation_task, q, judge_pool) for q in questions
        ]
        judging: list[Future] = []
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if isinstance(result, Future):
                judging.append(result)
            else:
                rows.append(result)
                writer.add(result)
            if done % 10 == 0 or done == len(futures):
                say(f"{system.name}: generation {done}/{len(futures)}")
        generation_wall = time.perf_counter() - started
        for done, future in enumerate(as_completed(judging), 1):
            row = future.result()
            rows.append(row)
            writer.add(row)
            if done % 10 == 0 or done == len(judging):
                say(f"{system.name}: judging {done}/{len(judging)}")
    writer.flush()
    fresh_generations = [
        r for r in rows if "generation" in r and not r["generation"]["cached"]
    ]
    fresh_judgments = [r for r in rows if r.get("judge") and not r["judge"]["cached"]]
    update_rate(
        context.timings, "generation_seconds", generation_wall, len(fresh_generations)
    )
    update_rate(
        context.timings,
        "judge_seconds",
        sum(r["judge"]["seconds"] for r in fresh_judgments) / context.workers,
        len(fresh_judgments),
    )
    return rows


def run_system(
    context: Context,
    system: SystemConfig,
    retrieval: list[RetrievalQuestion],
    generation: list[GenerationQuestion],
    built: dict[EmbeddingConfig, dict],
) -> tuple[dict, dict[str, int]]:
    config = context.config
    say(
        f"{system.name}: starting ({system.embedding.slug}, {system.retriever.as_dict()})"
    )
    if system.embedding not in built and needs_ingest(config, system.embedding):
        say(f"{system.name}: ingesting {system.embedding.slug} index")
        started = time.perf_counter()
        built[system.embedding] = build_index(config, system.embedding, ingest_progress)
        update_rate(
            context.timings, "ingest_seconds", time.perf_counter() - started, 1, 1
        )
    parts = context.run_dir / "responses" / f"{system.name}.parts"
    with Index(index_dir_for(config, system.embedding)) as index:
        retriever = Retriever(index, LocalModels(), system.retriever)
        retrieval_rows, retrieved, probe = run_retrieval(
            context,
            system,
            retriever,
            retrieval,
            PartWriter(parts, "retrieval", context.batch_size),
        )
        generation_rows = (
            run_generation(
                context,
                system,
                retriever,
                generation,
                retrieved,
                PartWriter(parts, "generation", context.batch_size),
            )
            if system.generation and generation
            else []
        )
        index_info = {
            "directory": str(index.directory),
            "generation": index.manifest["generation"],
            "chunks": index.manifest["chunks"],
            "dimensions": index.manifest.get("embedding_dimensions"),
            "size_bytes": index_size_bytes(index),
            "ingest_seconds": index.manifest.get("ingestion_seconds"),
        }
    order = [q.id for q in retrieval] + [q.id for q in generation]
    lines = merge_parts(
        parts, context.run_dir / "responses" / f"{system.name}.jsonl", order
    )
    result = {
        "system": system.name,
        "fingerprint": system.fingerprint(),
        "embedding": {
            "model": system.embedding.model,
            "dimensions": system.embedding.dimensions,
        },
        "retriever": system.retriever.as_dict(),
        "generation_enabled": system.generation,
        "index": index_info,
        "retrieval": aggregate_retrieval(retrieval_rows, probe),
        "generation": aggregate_generation(generation_rows),
        "rows": {"retrieval": retrieval_rows, "generation": generation_rows},
    }
    write_metrics(context, result)
    say(
        f"{system.name}: done; nDCG@6 "
        + (
            f"{result['retrieval']['primary']['value']:.3f}"
            if result["retrieval"]
            else "n/a"
        )
    )
    return result, lines


def ingest_progress(message: str) -> None:
    """Echo every hundredth per-paper ingest line, e.g. '[100/512] paper99: indexed'."""
    position = message[1:].split("/", 1)[0] if message.startswith("[") else ""
    if position.isdigit() and int(position) % 100 == 0:
        say(message)


def write_metrics(
    context: Context, result: dict, comparison: dict | None = None
) -> None:
    payload = {k: v for k, v in result.items() if k != "rows"}
    if comparison is not None:
        payload["comparison"] = comparison
    path = context.run_dir / "metrics" / f"{result['system']}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the CLEF RAG evaluation matrix: ingest, retrieval, generation, judging."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="dev",
        help="Question split to run (default: dev; test is for the final configuration only)",
    )
    parser.add_argument("--systems", help="Comma-separated subset of system names")
    parser.add_argument(
        "--limit",
        type=int,
        help="Evenly spaced sample of N questions per view (smoke runs)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Threads per stage (default 4, the llama.cpp servers' slot count)",
    )
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument(
        "--yes", action="store_true", help="Skip the confirmation prompt"
    )
    return parser.parse_args(argv)


def setup_logging(run_dir: Path) -> tuple[logging.Logger, Callable[[], None]]:
    logs = run_dir / "logs"
    logs.mkdir(parents=True)
    console = (logs / "console.log").open("a", buffering=1)
    lock = threading.Lock()
    original = sys.stdout, sys.stderr
    sys.stdout = Tee(sys.stdout, console, lock)
    sys.stderr = Tee(sys.stderr, console, lock)
    errors = logging.getLogger(f"clef_rag.harness.errors.{run_dir.name}")
    errors.propagate = False
    handler = logging.FileHandler(logs / "errors.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    errors.addHandler(handler)
    stream = logging.StreamHandler()
    stream.setFormatter(logging.Formatter("ERROR %(message).300s"))
    errors.addHandler(stream)

    def restore() -> None:
        sys.stdout, sys.stderr = original
        handler.close()
        console.close()

    return errors, restore


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Run the harness; returns a process exit code."""
    args = parse_args(argv)
    root = (root or Path.cwd()).resolve()
    config_path = args.config if args.config.is_file() else root / args.config
    config = load_config(config_path.resolve(), root)
    systems = list(config.systems)
    if args.systems:
        wanted = args.systems.split(",")
        unknown = set(wanted) - {s.name for s in systems}
        if unknown:
            print(f"Unknown systems: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        systems = [s for s in systems if s.name in wanted]
    all_retrieval = load_retrieval(config.retrieval_questions)
    all_generation = load_generation(config.generation_questions)
    validate_views(all_retrieval, all_generation)
    retrieval = select(all_retrieval, args.split, args.limit)
    generation = select(all_generation, args.split, args.limit)

    runs = root / "runs"
    generations = JsonCache(runs / "cache" / "generations")
    judgments = JsonCache(runs / "cache" / "judgments")
    timings = runs / "timings.json"
    plan = make_plan(
        config,
        systems,
        retrieval,
        generation,
        generations,
        judgments,
        load_rates(timings),
    )
    git = git_state(root)
    started_at = datetime.now(UTC)
    run_id = f"{started_at.strftime('%Y-%m-%dT%H-%M-%SZ')}-{git['sha']}"
    run_dir = runs / run_id
    print(render_plan(config, plan, args.split, run_dir, root))
    if not args.yes:
        if not sys.stdin.isatty():
            print("Not a terminal; pass --yes to run unattended.", file=sys.stderr)
            return 1
        if input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Aborted.")
            return 1

    errors, restore = setup_logging(run_dir)
    meta = {
        "run_id": run_id,
        "status": "running",
        "git": git,
        "command": [
            Path(sys.argv[0]).name,
            *(argv if argv is not None else sys.argv[1:]),
        ],
        "cwd": str(Path.cwd()),
        "started_at": started_at.isoformat(),
        "ended_at": None,
        "host": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "config_path": str(
            config.path.relative_to(root)
            if config.path.is_relative_to(root)
            else config.path
        ),
        "config": config.as_dict(),
        "options": {
            "split": args.split,
            "limit": args.limit,
            "systems": [s.name for s in systems],
            "workers": args.workers,
        },
        "questions": {
            "retrieval": {
                "path": str(config.retrieval_questions.relative_to(root)),
                "sha256": file_digest(config.retrieval_questions),
                "selected": len(retrieval),
            },
            "generation": {
                "path": str(config.generation_questions.relative_to(root)),
                "sha256": file_digest(config.generation_questions),
                "selected": len(generation),
                "reference_status": dict(
                    Counter(q.reference_status for q in generation)
                ),
            },
        },
        "models": {
            "generator": config.generator,
            "judge": config.judge,
            "embedding": EMBED_MODEL,
            "servers": {
                EMBED_MODEL: server_info(EMBED_PORT),
                config.generator: server_info(CHAT_PORTS[config.generator]),
                config.judge: server_info(CHAT_PORTS[config.judge]),
            },
        },
        "prompts": {"generator": generator_prompt_hash(), "judge": judge_prompt_hash()},
        "packages": package_versions(),
        "plan": {"estimate_seconds": plan.estimate},
    }
    meta_path = run_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    context = Context(
        config=config,
        root=root,
        run_dir=run_dir,
        workers=args.workers,
        batch_size=args.batch_size,
        generations=generations,
        judgments=judgments,
        generator_hash=meta["prompts"]["generator"],
        judge_hash=meta["prompts"]["judge"],
        timings=timings,
        errors=errors,
    )
    results: dict[str, dict] = {}
    lines: dict[str, dict[str, int]] = {}
    built: dict[EmbeddingConfig, dict] = {}
    try:
        for system in systems:
            results[system.name], lines[system.name] = run_system(
                context, system, retrieval, generation, built
            )
        compared = comparisons(config, {n: r["rows"] for n, r in results.items()})
        for name, by_metric in compared.items():
            write_metrics(
                context,
                results[name],
                {metric: comparison_json(c) for metric, c in by_metric.items()},
            )
        meta.update(status="completed", ended_at=datetime.now(UTC).isoformat())
        summary = render_summary(
            config,
            meta,
            {
                n: {k: v for k, v in r.items() if k != "rows"}
                for n, r in results.items()
            },
            compared,
            lines,
        )
        (run_dir / "summary.md").write_text(summary)
        say(f"Summary: {(run_dir / 'summary.md').relative_to(root)}")
        return 0
    except KeyboardInterrupt:
        meta["status"] = "interrupted"
        say(
            "Interrupted; cached generations and judgments are kept, so a rerun resumes."
        )
        return 130
    except Exception:
        meta["status"] = "failed"
        raise
    finally:
        meta["ended_at"] = meta["ended_at"] or datetime.now(UTC).isoformat()
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        restore()
