#!/bin/bash
set -euo pipefail

SUBMIT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(git -C "$SUBMIT_DIR" rev-parse --show-toplevel)"
PROJECT="$REPO_ROOT/homework_1/clef-rag"

export OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"

case "${1:-all}" in
    custom)
        benchmarks=(custom)
        ;;
    expanded)
        benchmarks=(expanded)
        ;;
    all)
        benchmarks=(custom expanded)
        ;;
    *)
        echo "Usage: bash run-comparison.sh [custom|expanded|all]"
        exit 1
        ;;
esac

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

mkdir -p "$SUBMIT_DIR/results"

cd "$PROJECT"

for variant in baseline diversity; do
    mkdir -p "$WORK_DIR/$variant"
    cp -r src/clef_rag "$WORK_DIR/$variant/"

    if [ "$variant" = diversity ]; then
        cp "$SUBMIT_DIR/retrieve.py" \
            "$WORK_DIR/$variant/clef_rag/retrieve.py"
    fi

    sed -i 's|OLLAMA_HOST = "http://localhost:11434"|import os\nOLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")|' \
        "$WORK_DIR/$variant/clef_rag/config.py"

    export PYTHONPATH="$WORK_DIR/$variant"

    for benchmark in "${benchmarks[@]}"; do

        if [ "$benchmark" = custom ]; then
            questions="questions-diversity.json"
        else
            questions="questions-expanded.json"
        fi

        for mode in retrieval rag; do
            args=()

            if [ "$mode" = retrieval ]; then
                args+=(--retrieval-only)
            fi

            echo "Running: $variant | $benchmark | $mode"

            uv run --no-sync python -m clef_rag evaluate \
                --model gemma3:4b \
                --questions "$SUBMIT_DIR/$questions" \
                --output "$SUBMIT_DIR/results/$variant-$mode-$benchmark.json" \
                "${args[@]}"
        done
    done
done

echo "Comparative evaluation completed."
