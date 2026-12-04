"""Windows-safe CLI launcher for homework_1/clef-rag without modifying starter files."""

import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "homework_1" / "clef-rag" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

if not os.environ.get("SSL_CERT_FILE"):
    try:
        import certifi

        os.environ["SSL_CERT_FILE"] = certifi.where()
    except ImportError:
        pass

if sys.platform == "win32" and "fcntl" not in sys.modules:
    shim = types.ModuleType("fcntl")
    shim.LOCK_EX = 2
    shim.LOCK_NB = 4
    shim.LOCK_UN = 8
    shim.flock = lambda *_args, **_kwargs: None
    sys.modules["fcntl"] = shim

import clef_rag  # noqa: E402

if __name__ == "__main__":
    clef_rag.main()
