# Homework 2 Part 1 — sswarnkar3

Text retrieval on SciFact. I ran the unmodified starter notebook end to end on an Apple M1 Pro (about 29 minutes).

- `teaching.ipynb`: the executed notebook, including the training logs
- `comparison.csv` / `comparison.png`: the final metrics
- `splits.json`: the generated train/validation split (seed 42). It belongs at `homework_2/text_ir/`.

To rerun: in `homework_2/`, run `uv sync --locked`, then `uv run hf auth login` (EmbeddingGemma requires accepting its access terms), then run `text_ir/teaching.ipynb`.

## Results (162 validation claims, 5,183 abstracts)

| Method | nDCG@10 | Recall@10 | MRR@10 |
|---|---|---|---|
| BM25 | 0.731 | 0.849 | 0.696 |
| TF-IDF | 0.631 | 0.824 | 0.574 |
| Custom model | 0.574 | 0.629 | 0.567 |
| MiniLM | 0.642 | 0.751 | 0.609 |
| MiniLM + LoRA | 0.664 | 0.810 | 0.624 |
| EmbeddingGemma | **0.905** | **0.988** | **0.880** |

## Responses

### 1. Method choice and LoRA

- **One good result (MRR@10):** EmbeddingGemma (0.880). Without it, **BM25** (0.696) beats every model we trained. SciFact claims reuse the exact terms of their evidence (genes, drugs, cell types), so word matching works well here.
- **All known evidence (Recall@10):** EmbeddingGemma (0.988). Next are BM25 (0.849) and MiniLM + LoRA (0.810), which are statistically tied. A BM25 + dense hybrid would likely beat either alone.
- **Does LoRA improve all three metrics?** On average yes, but only recall clearly. Paired bootstrap 95% confidence intervals over the claims:
  - Recall: +0.060 [+0.016, +0.105]
  - nDCG: +0.022 [−0.007, +0.053]
  - MRR: +0.014 [−0.018, +0.048]

  LoRA pulls more evidence into the top 10 but barely moves the first hit, and it still trails BM25. The custom model also shows that pretraining matters more than local training: its training loss fell to 0.03 while validation nDCG stalled near 0.57 (647 training claims).
- **What would change the choice:**
  - *Latency and hardware:* BM25 runs in milliseconds on a CPU. Gemma (300M parameters) is far heavier than MiniLM (22M parameters): about 6 minutes vs 13 seconds to encode the corpus here.
  - *Memory and index size:* Gemma's checkpoint is 1.2 GB vs 87 MB for MiniLM, and its vectors are twice as large (768 vs 384 dimensions).
  - *Training and upkeep:* BM25 and Gemma need no training. LoRA is cheap (a ~300 KB adapter, ~30 seconds per epoch), but it needs labels, and every update means re-encoding the corpus.
  - *Access:* Gemma's license and terms.

### 2. Caveats

- **Selection bias:** the same validation set picked the checkpoints and reports their scores, so the custom model and LoRA look optimistic. The untrained methods have no such advantage.
- **One run, 162 claims:** a single claim shifts MRR by about 0.006. Several gaps overlap zero, so ranking the close methods needs more seeds and significance tests.
- **Contamination:** SciFact is public and may be in the MiniLM or Gemma training data, which could inflate Gemma's near-perfect recall. BM25 is immune to this.
- **Incomplete labels:** relevant but unjudged documents count as misses.
- **Before testing:** freeze the methods, hyperparameters, checkpoints, preprocessing, Gemma prompts and revision, and metrics. Then evaluate once on the official test set.
