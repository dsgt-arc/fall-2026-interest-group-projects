"""Regenerate retrieval-eval.json and generation-eval.json from canonical-questions.json.

Edit questions, splits, or reference answers only in the canonical file, then run:
    uv run python eval/build_views.py
"""

import json
from pathlib import Path

from clef_rag.harness.questions import build_views

EVAL_DIR: Path = Path(__file__).resolve().parent


def main() -> None:
    canonical = json.loads((EVAL_DIR / "canonical-questions.json").read_text())
    retrieval, generation = build_views(canonical)
    for name, view in (
        ("retrieval-eval.json", retrieval),
        ("generation-eval.json", generation),
    ):
        (EVAL_DIR / name).write_text(
            json.dumps(view, indent=1, ensure_ascii=False) + "\n"
        )
    print(
        f"{len(retrieval)} retrieval and {len(generation)} generation questions written."
    )


if __name__ == "__main__":
    main()
