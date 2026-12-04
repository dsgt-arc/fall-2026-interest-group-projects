"""Run `fashion-fm generate`, writing each run to its own timestamped folder.

The starter command always writes outputs/generated.png, so every run overwrites the
last one. This sets the output path per run and then calls the unchanged command, so
all of its options work as usual:

    python generate.py --checkpoint outputs/train-25ep/latest.pt
"""

import sys
from datetime import datetime
from pathlib import Path

import fashion_fm.cli

GENERATE_DIR: Path = Path(__file__).resolve().parent / "outputs" / "generate"


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    # generate_command reads this module constant when it runs.
    fashion_fm.cli.GENERATED_GRID = str(GENERATE_DIR / stamp / "grid.png")
    fashion_fm.cli.main(["generate", *sys.argv[1:]])


if __name__ == "__main__":
    main()
