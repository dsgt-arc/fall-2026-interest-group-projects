#!/usr/bin/env bash
# Retrieval-only evaluation of the starter and improved systems on both question sets.
set -euo pipefail
cd "$(dirname "$0")"
STARTER=../../../homework_1/clef-rag
mkdir -p results

for system in baseline improved; do
  if [ "$system" = baseline ]; then
    cmd=(uv run --project "$STARTER" clef-rag)
  else
    cmd=(uv run --project "$STARTER" python improved.py)
  fi
  for set in pilot open; do
    if [ "$set" = pilot ]; then questions="$STARTER/eval/questions.json"; else questions=eval/open_questions.json; fi
    "${cmd[@]}" evaluate --retrieval-only --index-dir "$STARTER/index" \
      --questions "$questions" --output "results/$system-$set-retrieval.json" > /dev/null
  done
done

uv run --project "$STARTER" python summarize.py
