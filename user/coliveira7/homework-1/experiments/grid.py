"""E0-E5: one-change-at-a-time retrieval grid against the as-shipped system."""

import sys
from dataclasses import replace

from harness import HEADER, Config, Corpus, line, load_cases, score

split = sys.argv[1] if len(sys.argv) > 1 else "dev"
corpus = Corpus()
cases = load_cases(split)
B = Config(name="as-shipped (HNSW)", exact=False)
F = Config(name="E0 exact dense")
grid = [
    F,
    replace(F, name="dense only", w_dense=1.0), replace(F, name="BM25 only", w_dense=0.0),
    replace(F, name="E1 no intro", intro=False),
    replace(F, name="E2 w_dense=0.3", w_dense=0.3), replace(F, name="E2 w_dense=0.7", w_dense=0.7),
    replace(F, name="E3 depth=10", depth=10), replace(F, name="E3 depth=50", depth=50),
    replace(F, name="E4 dims=512", dims=512), replace(F, name="E4 dims=256", dims=256),
    replace(F, name="E4 dims=128", dims=128),
    replace(F, name="E5 max 3/paper", per_paper=3),
]
base = score(corpus, cases, B)
print(f"{split} n={len(cases)}".ljust(26), HEADER)
print(line(B.name, base, base))
for cfg in grid:
    print(line(cfg.name, base, score(corpus, cases, cfg)))
