"""Run the shared clef-rag CLI with the improved retriever.

Usage (from homework_1/clef-rag, so its environment and index are used):

    uv run python ../../user/caiopavanelli/homework-1/improved.py ask "..."
    uv run python ../../user/caiopavanelli/homework-1/improved.py evaluate --retrieval-only ...

Extra options, removed before the arguments reach clef-rag:
    --no-rerank       exact search + introductions last, without LLM reranking
    --rerank-n N      number of fused candidates gemma3:12b rescores (default 10)
"""

import sys

from clef_rag_improved import install


def main(argv):
    rerank, rerank_n, rest = True, 10, []
    args = iter(argv)
    for arg in args:
        if arg == "--no-rerank":
            rerank = False
        elif arg == "--rerank-n":
            rerank_n = int(next(args))
        else:
            rest.append(arg)
    install(rerank=rerank, rerank_n=rerank_n)
    from clef_rag.cli import main as run

    return run(rest)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
