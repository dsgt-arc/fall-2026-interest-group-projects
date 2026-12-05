#!/usr/bin/env bash
# Final evaluation with the project's own `clef-rag evaluate`, for three systems:
#   shipped   - unmodified starter CLI
#   norerank  - improved.py --no-rerank  (exact dense + introductions last)
#   improved  - improved.py              (+ gemma3:12b pointwise rerank of top 10)
# Full reports go to the git-ignored index/experiments/final/; summarize.py
# writes the small committed summary to results/.
set -euo pipefail
HW="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HW/../../../homework_1/clef-rag"
OUT=index/experiments/final
mkdir -p "$OUT"
Q_NEW="$HW/eval/questions_unfiltered.json"
Q_PILOT=eval/questions.json

for set in new pilot; do
  q=$Q_NEW; [ "$set" = pilot ] && q=$Q_PILOT
  uv run clef-rag evaluate --retrieval-only --k 1 3 6 --questions "$q" --output "$OUT/$set-shipped.json"
  uv run python "$HW/improved.py" evaluate --retrieval-only --k 1 3 6 --no-rerank --questions "$q" --output "$OUT/$set-norerank.json"
  uv run python "$HW/improved.py" evaluate --retrieval-only --k 1 3 6 --questions "$q" --output "$OUT/$set-improved.json"
done
uv run python "$HW/experiments/summarize.py" "$OUT"
