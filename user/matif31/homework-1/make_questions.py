"""Build a harder, page-labelled retrieval test set for the CLEF corpus.

Why: the starter's pilot set (eval/questions.json) names the paper in 9 of 12
retrieval questions and labels only first pages, so the starter already scores
1.0 on it and it cannot show an improvement.

How:
* sample one body page per paper (PDF page >= 2, before the bibliography,
  enough text), round-robin across tracks so every lab is represented;
* take a ~500-900 character window of that page, using the *starter's* text
  normalization so the passage is exactly what the baseline indexes;
* ask the allowed local model (gemma3:12b) for one question the window answers,
  without naming the paper, team or authors, plus a short reference answer;
* reject questions that leak the title/authors or are too short;
* the gold label is the (paper, page) pair the window came from;
* split dev/test by paper, so no paper contributes to both.

Run from the repository root:

    uv run --project homework_1/clef-rag python user/matif31/homework-1/make_questions.py \
        --catalog-html homework_1/clef-rag/index/baseline/snapshots/<snapshot>.html \
        --data-dir homework_1/clef-rag/data \
        --raw-cache-dir homework_1/clef-rag/index/raw-extraction-cache \
        --output user/matif31/homework-1/eval/hard_questions.json
"""

import argparse
import hashlib
import json
import logging
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from clef_rag.catalog import parse_catalog
from clef_rag.ingest import content_hash
from clef_rag.models import LocalModels
from langchain_classic.storage import LocalFileStore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest_plus import (
    RAW_EXTRACTION_VERSION,
    extract_raw,
    heading,
    starter_page_text,
)

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "usable": {"type": "boolean"},
        "question": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["usable", "question", "answer"],
}
SYSTEM = (
    "You write evaluation questions for a search engine over about 500 CLEF 2026 working-notes papers. "
    "You are given one passage from one paper. Write ONE question that the passage answers directly, and a "
    "short reference answer (at most 25 words) taken from the passage. Rules: "
    "(1) The question must be answerable from this passage alone. "
    "(2) It must be specific enough that very few passages in the whole collection could answer it: include "
    "distinguishing details from the passage, such as the shared task or subtask, dataset, model, method, "
    "metric or setting. "
    "(3) Do NOT mention the paper title, the team or system name, author names, or phrases such as 'this "
    "paper', 'the authors', 'the passage', 'this study', 'this work' or 'the proposed'. "
    "(4) Do not copy a whole sentence from the passage; phrase it the way a researcher would ask. "
    "(5) If the passage is mostly a table, equation, list of references or has no clear fact, set usable=false. "
    "Return only the required JSON."
)
BANNED = re.compile(
    r"\b(this|the) (paper|passage|study|work|article|team|system|submission)\b|\bthe authors?\b|"
    r"\bthe proposed\b|\bour\b|\bwe\b",
    re.IGNORECASE,
)
# Questions anchored to context a searcher cannot know ("Table 2", "Method B",
# "the described strategy") have no well-defined answer in an open 500-paper
# search, so they are removed. A leading/trailing "According to the description"
# is only filler and is stripped instead.
VAGUE = re.compile(
    r"\b(table|figure|fig\.) \d|"
    r"\b(approach|system|run|model|method|setting|configuration|stage|variant) ([A-D]|\d)\b|"
    r"\bthe (described|above|aforementioned|provided)\b|\b[A-Z][a-z]+ et al\b|\b(they|their|them)\b",
    re.IGNORECASE,
)
FILLER = [
    re.compile(r"^according to [^,?]{0,70}, ", re.IGNORECASE),
    re.compile(r",? (according to|as described in|based on) [^,?]{0,70}(?=\?$)", re.IGNORECASE),
]


def normalize_question(question):
    question = " ".join(question.split())
    for pattern in FILLER:
        question = pattern.sub("", question)
    return question[:1].upper() + question[1:]


def body_pages(raw_pages):
    """PDF pages >= 2 that come before the bibliography and contain prose."""
    pages = []
    for page in raw_pages:
        lines = [line.strip() for line in page["text"].split("\n")]
        if any(
            (found := heading(line)) and found[1] == "References" for line in lines if line
        ):
            break
        text = starter_page_text(page["text"])
        if page["page"] >= 2 and len(text) >= 1200:
            pages.append((page["page"], text))
    return pages


def window(text, rng, low=500, high=900):
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    if len(sentences) < 3:
        return None
    for _ in range(8):
        start = rng.randrange(0, max(1, len(sentences) - 2))
        chosen = []
        for sentence in sentences[start:]:
            chosen.append(sentence)
            if len(" ".join(chosen)) >= low:
                break
        passage = " ".join(chosen)[:high]
        letters = sum(c.isalpha() for c in passage)
        if len(passage) >= low and letters >= 0.68 * len(passage):
            return passage
    return None


def identifier_counts(docs):
    """How many catalog titles contain each name-like token (CamelCase/ALLCAPS/digits)."""
    counts = defaultdict(int)
    for doc in docs:
        for token in set(name_tokens(doc["title"])):
            counts[token] += 1
    return counts


def name_tokens(text):
    return [
        t.casefold()
        for t in re.findall(r"[\w-]+", text)
        if len(t) >= 3 and (re.search(r"[a-z][A-Z]|[A-Z]{2,}|\d", t) or t[1:].isupper())
    ]


def leaks(question, doc, counts=None):
    if VAGUE.search(question):
        return "vague"
    q = question.casefold()
    if counts is not None:
        # Team/system names: rare name-like title tokens that are not the track name.
        track = doc["track"].casefold()
        for token in set(name_tokens(doc["title"])):
            if counts[token] <= 2 and token not in track and re.search(
                rf"(?<![\w-]){re.escape(token)}(?![\w-])", q
            ):
                return "team"
    title_words = re.findall(r"\w+", doc["title"].casefold())
    for i in range(len(title_words) - 2):
        if " ".join(title_words[i : i + 3]) in " ".join(re.findall(r"\w+", q)):
            return "title"
    for author in doc["authors"]:
        surname = author.split()[-1].casefold() if author.split() else ""
        if len(surname) >= 4 and re.search(rf"\b{re.escape(surname)}\b", q):
            return "author"
    # A leading "Team-name:" title prefix such as "SMTE – GutBrainIE@CLEF 2026: ..."
    team = re.split(r"\s[–-]\s|:|@", doc["title"])[0].strip()
    if 2 <= len(team) <= 25 and re.search(rf"\b{re.escape(team.casefold())}\b", q):
        return "team"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-html", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--raw-cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=320)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--refilter",
        action="store_true",
        help="Re-apply the leak filters to an existing --output file without regenerating",
    )
    args = parser.parse_args(argv)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    rng = random.Random(args.seed)
    cache = LocalFileStore(args.raw_cache_dir)
    docs = [
        d
        for d in parse_catalog(args.catalog_html.read_bytes())
        if d["kind"] == "paper" and (args.data_dir / d["filename"]).is_file()
    ]
    counts = identifier_counts(docs)
    if args.refilter:
        by_id = {d["id"]: d for d in docs}
        cases = json.loads(args.output.read_text())
        kept, dropped = [], []
        for case in cases:
            case["question"] = normalize_question(case["question"])
            doc = by_id[case["gold_sources"][0]["paper"]]
            reason = leaks(case["question"], doc, counts)
            (dropped if reason else kept).append((case, reason))
        for case, reason in dropped:
            print(f"drop {case['id']} ({reason}): {case['question']}", file=sys.stderr)
        args.output.write_text(
            json.dumps([c for c, _ in kept], indent=2, ensure_ascii=False) + "\n"
        )
        meta_path = args.output.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text())
        meta["refilter_dropped"] = {c["id"]: r for c, r in dropped}
        meta.update(
            cases=len(kept),
            dev=sum(c["split"] == "dev" for c, _ in kept),
            test=sum(c["split"] == "test" for c, _ in kept),
        )
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps(meta, indent=2))
        return 0
    by_track = defaultdict(list)
    for doc in docs:
        by_track[doc["track"]].append(doc)
    for group in by_track.values():
        rng.shuffle(group)
    # Round-robin over tracks so small labs are represented.
    order = []
    while any(by_track.values()):
        for track in sorted(by_track):
            if by_track[track]:
                order.append(by_track[track].pop())
    models = LocalModels("gemma3:12b")
    cases, rejected = [], defaultdict(int)
    for doc in order:
        if len(cases) >= args.candidates:
            break
        path = args.data_dir / doc["filename"]
        with path.open("rb") as stream:
            file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        key = content_hash(RAW_EXTRACTION_VERSION + file_hash)
        cached = cache.mget([key])[0]
        raw = json.loads(cached) if cached else extract_raw(path)
        if not cached and not raw["error"]:
            cache.mset([(key, json.dumps(raw).encode())])
        pages = body_pages(raw["pages"])
        if not pages:
            rejected["no_body_page"] += 1
            continue
        page, text = rng.choice(pages)
        passage = window(text, rng)
        if not passage:
            rejected["no_prose_window"] += 1
            continue
        try:
            result = models.chat(
                SYSTEM,
                f"Lab/track: {doc['track']}\nPassage:\n{passage}",
                schema=SCHEMA,
                max_tokens=300,
            )
        except Exception as exc:  # noqa: BLE001 - skip one bad generation, keep going
            rejected["generation_error"] += 1
            print(f"skip {doc['id']}: {exc}", file=sys.stderr)
            continue
        question = normalize_question(str(result.get("question", "")))
        if not result.get("usable"):
            rejected["model_unusable"] += 1
            continue
        if not 8 <= len(question.split()) <= 45 or not question.endswith("?"):
            rejected["shape"] += 1
            continue
        if BANNED.search(question):
            rejected["self_reference"] += 1
            continue
        leak = leaks(question, doc, counts)
        if leak:
            rejected[f"leaks_{leak}"] += 1
            continue
        split = "dev" if int(hashlib.sha256(doc["id"].encode()).hexdigest(), 16) % 2 else "test"
        cases.append(
            {
                "id": f"hard-{len(cases) + 1:03d}",
                "category": "paper",
                "split": split,
                "question": question,
                "expected_answer": str(result.get("answer", "")).strip(),
                "gold_sources": [{"paper": doc["id"], "pages": [page]}],
                "source_track": doc["track"],
                "source_passage": passage,
            }
        )
        print(f"[{len(cases)}] {doc['id']} p{page} ({split}): {question}", file=sys.stderr, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")
    summary = {
        "cases": len(cases),
        "dev": sum(c["split"] == "dev" for c in cases),
        "test": sum(c["split"] == "test" for c in cases),
        "tracks": len({c["source_track"] for c in cases}),
        "rejected": dict(rejected),
        "chat_model": "gemma3:12b",
        "chat_digest": models.digest("gemma3:12b"),
        "seed": args.seed,
    }
    args.output.with_suffix(".meta.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
