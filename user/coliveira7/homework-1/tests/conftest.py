import sys
from pathlib import Path

HW = Path(__file__).resolve().parents[1]
SHARED_TESTS = HW.parents[2] / "homework_1" / "clef-rag" / "tests"
sys.path[:0] = [str(HW), str(SHARED_TESTS)]  # clef_rag_improved + shared fixtures
