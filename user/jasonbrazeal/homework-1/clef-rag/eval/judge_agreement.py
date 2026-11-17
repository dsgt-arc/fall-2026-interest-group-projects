"""Validate the LLM judge against hand labels.

1. Export a blind labeling sample from a finished run (judge verdicts go to a sidecar):
       uv run python eval/judge_agreement.py sample --run runs/<run-id> --n 25
2. Fill in every null under "human" in eval/judge-labels.json, reading the passages.
3. Report agreement (raw percentage and Cohen's kappa per axis):
       uv run python eval/judge_agreement.py score
"""

import argparse
import json
import random
from pathlib import Path

from clef_rag.harness.judge import RATINGS
from clef_rag.harness.stats import cohen_kappa

EVAL_DIR: Path = Path(__file__).resolve().parent
DEFAULT_LABELS: Path = EVAL_DIR / "judge-labels.json"
AXES: tuple[str, ...] = ("answered", *RATINGS, "unsolicited_content")


def sidecar(labels: Path) -> Path:
    return labels.with_suffix(".judge.json")


def sample(run: Path, system: str, n: int, seed: int, output: Path) -> None:
    rows = []
    for line in (run / "responses" / f"{system}.jsonl").read_text().splitlines():
        generation = json.loads(line).get("generation")
        if generation and (generation.get("judge") or {}).get("verdict"):
            rows.append(generation)
    if not rows:
        raise SystemExit(f"No judged answers for {system} in {run}.")
    chosen = random.Random(seed).sample(rows, min(n, len(rows)))
    items, verdicts = [], {}
    for row in chosen:
        passages = {p["source_id"]: p for p in row["retrieved"]}
        claims = row["generation"]["claims"]
        items.append(
            {
                "id": row["id"],
                "question": row["question"],
                "reference_answer": row["reference_answer"],
                "claims": [
                    {
                        "claim": number,
                        "text": claim["text"],
                        "cited_passages": [
                            {
                                "source_id": s,
                                "paper": passages[s]["document_id"],
                                "page": passages[s]["page"],
                                "text": passages[s]["text"],
                            }
                            for s in claim["sources"]
                        ],
                    }
                    for number, claim in enumerate(claims, 1)
                ],
                "human": {
                    "claims_supported": [None] * len(claims),
                    **{axis: None for axis in AXES},
                },
                "notes": "",
            }
        )
        verdicts[row["id"]] = row["judge"]["verdict"]
    output.write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")
    sidecar(output).write_text(
        json.dumps(verdicts, indent=1, ensure_ascii=False) + "\n"
    )
    print(f"Wrote {len(items)} items to {output}; judge verdicts in {sidecar(output)}.")
    print(
        "Allowed labels: answered/unsolicited_content true|false; "
        + "; ".join(f"{axis} {'|'.join(values)}" for axis, values in RATINGS.items())
    )


def score(labels_path: Path) -> None:
    items = json.loads(labels_path.read_text())
    verdicts = json.loads(sidecar(labels_path).read_text())
    pairs: dict[str, tuple[list[str], list[str]]] = {
        axis: ([], []) for axis in (*AXES, "claim_supported")
    }
    for item in items:
        human, judge = item["human"], verdicts[item["id"]]
        for axis in AXES:
            if human[axis] is not None:
                pairs[axis][0].append(str(human[axis]))
                pairs[axis][1].append(str(judge[axis]))
        for claim, label in zip(
            judge["claims"], human["claims_supported"], strict=True
        ):
            if label is not None:
                pairs["claim_supported"][0].append(str(label))
                pairs["claim_supported"][1].append(str(claim["supported"]))
    print("| Axis | Labeled | Agreement | Cohen's kappa |\n|---|---|---|---|")
    for axis, (human, judge) in pairs.items():
        if not human:
            print(f"| {axis} | 0 | – | – |")
            continue
        agreement = sum(a == b for a, b in zip(human, judge, strict=True)) / len(human)
        kappa = cohen_kappa(human, judge)
        print(f"| {axis} | {len(human)} | {agreement:.0%} | {kappa:.2f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("sample")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--system", default="baseline")
    export.add_argument("--n", type=int, default=25)
    export.add_argument("--seed", type=int, default=2026)
    export.add_argument("--output", type=Path, default=DEFAULT_LABELS)
    report = commands.add_parser("score")
    report.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.run.resolve(), args.system, args.n, args.seed, args.output)
    else:
        score(args.labels)


if __name__ == "__main__":
    main()
