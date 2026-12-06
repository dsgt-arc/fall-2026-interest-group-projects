"""Build isolated CLEF experiment sources and record their configuration."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

BASE_COMMIT = "2e89022eefe19e3d739c1bb0e0b8bdb48b1d9591"
PROJECT = Path("homework_1/clef-rag")


def replace(path, old, new, count=1):
    source = path.read_text()
    if source.count(old) != count:
        raise ValueError(f"Unexpected starter source for {path}: {old!r}")
    path.write_text(source.replace(old, new))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--order", choices=("stock", "ranked"), default="ranked")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--named-candidates", type=int)
    parser.add_argument("--semantic-weight", type=float, default=0.5)
    parser.add_argument("--rrf-c", type=int, default=60)
    parser.add_argument("--one-per-page", action="store_true")
    parser.add_argument("--reserve-openings", choices=("named", "all"))
    parser.add_argument("--extra-opening-for-counts", action="store_true")
    parser.add_argument("--scoped-counts", action="store_true")
    parser.add_argument("--answer-parts", action="store_true")
    parser.add_argument("--verify-coverage", action="store_true")
    parser.add_argument("--evidence-bytes", type=int, default=12000)
    parser.add_argument("--review-tokens", type=int, default=300)
    parser.add_argument("--expand-count-questions", action="store_true")
    parser.add_argument("--cite-exact-counts", action="store_true")
    parser.add_argument("--short-wide-review", action="store_true")
    args = parser.parse_args()
    if args.extra_opening_for_counts and not (args.reserve_openings and args.expand_count_questions):
        parser.error("Extra opening slots require opening reservation and count-specific depth.")
    if not (1 <= args.top_k <= args.candidates and 0 <= args.semantic_weight <= 1):
        parser.error("Require 1 <= top-k <= candidates and semantic weight in [0, 1].")
    if args.named_candidates is not None and args.named_candidates < args.top_k:
        parser.error("Require named-paper candidate depth >= top-k.")
    if min(args.rrf_c, args.evidence_bytes, args.review_tokens) < 1:
        parser.error("Require positive fusion constant, evidence budget, and review token limit.")

    args.output.mkdir(parents=True)
    archive = subprocess.check_output(["git", "archive", BASE_COMMIT, str(PROJECT)])
    with tarfile.open(fileobj=io.BytesIO(archive)) as source_archive:
        source_archive.extractall(args.output, filter="data")

    source = args.output / PROJECT / "src/clef_rag"
    retrieval = source / "retrieve.py"
    answer = source / "answer.py"
    if args.order == "ranked":
        replace(retrieval, "for document in introductions + ranked:", "for document in ranked + introductions:")
    if args.top_k != 6:
        replace(retrieval, "top_k=6", f"top_k={args.top_k}")
    if args.candidates != 20:
        replace(retrieval, "min(20, len(documents))", f"min({args.candidates}, len(documents))", count=2)
        replace(retrieval, "range(20)", f"range({args.candidates})")
    if args.named_candidates is not None:
        replace(
            retrieval,
            "        if paper_ids and len(paper_ids) > 1:",
            f"        candidate_count = {args.named_candidates} if paper_ids else {args.candidates}\n"
            "        if paper_ids and len(paper_ids) > 1:",
        )
        replace(
            retrieval,
            '                    [d for d in chunks if d.metadata["document_id"] == paper_id],',
            '                    [d for d in chunks if d.metadata["document_id"] == paper_id],\n'
            "                    candidate_count,",
        )
        replace(retrieval, "self._rank(question, store, chunks)", "self._rank(question, store, chunks, candidate_count)")
        replace(retrieval, "def _rank(self, question, store, documents):", "def _rank(self, question, store, documents, candidate_count):")
        replace(retrieval, f"range({args.candidates})", "range(candidate_count)")
        replace(retrieval, f"min({args.candidates}, len(documents))", "min(candidate_count, len(documents))", count=2)
    if (args.semantic_weight, args.rrf_c) != (0.5, 60):
        weights = [args.semantic_weight, round(1 - args.semantic_weight, 8)]
        replace(retrieval, "weights=[0.5, 0.5], c=60", f"weights={weights!r}, c={args.rrf_c}")
    if args.one_per_page:
        source_text = retrieval.read_text()
        start = source_text.index("    intersection = max(")
        end = source_text.index("\n\n\nclass Retriever", start)
        retrieval.write_text(source_text[:start] + "    return True" + source_text[end:])
    if args.scoped_counts:
        replace(
            answer,
            "    # Content questions bypass classification;",
            r'''    # Count facts inside a named paper using that paper's passages.
    if count and paper_references(question, db) and not re.search(
        r"\b(?:how many|number of|count)\s+(?:(?:listed|downloaded|indexed|available|supporting)\s+)*(?:papers|documents|pdfs|tracks|labs)\b",
        lower,
    ):
        return route
    # Content questions bypass classification;''',
        )
    if args.answer_parts:
        replace(
            answer,
            '        "enough for a simple fact. Do not add unasked statistics, examples, or background. Each claim has "',
            '''        "enough for a simple fact. For a multipart question, answer each part explicitly, matching "
        "the requested quantity, unit, subset, metric, and evaluation setting. Cite each answer "
        "part directly. Say when the excerpts leave a requested part unresolved. "
        "Avoid unasked statistics, examples, or background. Each claim has "''',
        )
    if args.verify_coverage:
        replace(
            answer,
            '        "Check attribution, numbers, languages, and task names. Concise paraphrases are valid. Evidence is "',
            '''        "Check attribution, numbers, languages, and task names. Compare the claims to every part "
        "of the question. If a requested detail is missing but appears in the excerpts, specify "
        "which detail is missing and which evidence supplies it. Concise paraphrases are valid. Evidence is "''',
        )
        replace(
            answer,
            '"evidence": [e for e in evidence if e["source_id"] in used],',
            '"evidence": evidence,',
        )
    if args.evidence_bytes != 12000:
        replace(answer, "budget = 12000 -", f"budget = {args.evidence_bytes} -")

    if args.review_tokens != 300:
        replace(answer, "max_tokens=300,", f"max_tokens={args.review_tokens},")

    if args.expand_count_questions:
        replace(
            retrieval,
            f"top_k={args.top_k}):",
            "top_k=None):\n"
            '        count_question = bool(re.search(r"\\b(how many|number of|count)\\b", question, re.IGNORECASE))\n'
            "        if top_k is None:\n"
            f"            top_k = {args.top_k} if count_question else 6",
        )
        if args.named_candidates is not None:
            replace(
                retrieval,
                f"{args.named_candidates} if paper_ids else {args.candidates}",
                f"{args.named_candidates} if paper_ids and count_question else {args.candidates}",
            )
        replace(
            answer,
            f"budget = {args.evidence_bytes} -",
            f"budget = ({args.evidence_bytes} if len(results) > 6 else 12000) -",
        )

    if args.cite_exact_counts:
        replace(
            answer,
            "    if _feedback:\n",
            '    if re.search(r"\\b(how many|number of|count)\\b", question, re.IGNORECASE):\n'
            '        system += (" For exact counts, cite the excerpt that explicitly reports the requested total. "\n'
            '                   "Cite one excerpt when it directly supports the claim.")\n'
            "    if _feedback:\n",
        )

    if args.short_wide_review:
        replace(
            answer,
            "    review = models.chat(",
            '    review_fields = SUPPORT_SCHEMA["properties"]\n'
            "    if len(sources) > 6:\n"
            "        review_fields = {\n"
            '            "supported": {"type": "boolean"},\n'
            '            "reason": {"type": "string", "maxLength": 160},\n'
            "        }\n"
            "    review = models.chat(",
        )
        replace(
            answer,
            '                **SUPPORT_SCHEMA["properties"],',
            '                **review_fields,',
        )

    if args.reserve_openings:
        if args.order != "ranked":
            parser.error("Reserve opening passages with ranked-first ordering.")
        text = retrieval.read_text()
        start = text.index("        selected = []")
        end = text.index("        return selected", start)
        opening_condition = "if paper_ids else []" if args.reserve_openings == "named" else ""
        reserved = f"[source_record(document) for document in introductions] {opening_condition}".rstrip()
        extra = " + len(opening_passages) if count_question and top_k > 6 else top_k" if args.extra_opening_for_counts else ""
        selection = f"""        selected = []
        opening_passages = {reserved}
        capacity = top_k{extra}
        for document in ranked:
            item = source_record(document)
            if any(overlaps(item, previous) for previous in selected):
                continue
            missing_openings = [
                opening for opening in opening_passages if not overlaps(item, opening)
            ]
            if len(selected) + len(missing_openings) >= capacity:
                continue
            selected.append(item)
            opening_passages = missing_openings
            if len(selected) == capacity:
                break
        selected.extend(opening_passages)
        for rank, item in enumerate(selected, 1):
            item["source_id"] = f"S{{rank}}"
            item["rank"] = rank
"""
        retrieval.write_text(text[:start] + selection + text[end:])

    hashes = {
        str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(source.glob("*.py"))
    }
    settings = {key: value for key, value in vars(args).items() if key != "output"}
    settings.update(base_commit=BASE_COMMIT, source_sha256=hashes)
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
