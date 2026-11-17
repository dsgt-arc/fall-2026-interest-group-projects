"""Run the CLEF RAG evaluation matrix: uv run python run_evals.py --config eval/configs/all.json"""

import sys
from pathlib import Path

from clef_rag.harness.runner import main

if __name__ == "__main__":
    sys.exit(main(root=Path(__file__).resolve().parent))
