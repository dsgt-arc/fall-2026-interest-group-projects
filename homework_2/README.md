# Homework 2

## Part 1

Run all the cells in teaching.ipynb and discuss the questions at the bottom of the notebook.

### Discussion

1. Which method would you choose for finding one good result? For recovering all known evidence? Does LoRA improve all three metrics? What extra information about latency, memory, and training cost would change your choice?

1. These checkpoints were selected using this validation set, and results come from one training run. Public pretraining overlap with SciFact cannot be ruled out. Freeze choices before using the official test set for a final evaluation.

### Responses

**Add your responses to the questions above in this file and submit a PR.**

#### Mert Gökgöz (`@mert21433`)

Validation results from running `teaching.ipynb` on an RTX 3070:

| Method | nDCG@10 | Recall@10 | MRR@10 |
| :--- | :---: | :---: | :---: |
| BM25 | 0.731 | 0.849 | 0.696 |
| TF-IDF | 0.631 | 0.824 | 0.574 |
| Custom model | 0.564 | 0.624 | 0.555 |
| MiniLM | 0.642 | 0.751 | 0.609 |
| MiniLM + LoRA | 0.666 | 0.813 | 0.626 |
| EmbeddingGemma | 0.905 | 0.988 | 0.880 |

1. **Method choice, LoRA, and resource trade-offs:**
   - **Best for one good result (`MRR@10`) and for recovering all known evidence (`Recall@10`):** **EmbeddingGemma** clearly wins both (`0.880` MRR@10, `0.988` Recall@10, `0.905` nDCG@10), well ahead of second-place **BM25** (`0.696` / `0.849`).
   - **Did LoRA improve all three metrics?** Yes — compared to frozen MiniLM, LoRA bumped every metric up (`nDCG@10`: `0.642 → 0.666`, `Recall@10`: `0.751 → 0.813`, `MRR@10`: `0.609 → 0.626`). The catch is that even after 20 epochs of LoRA training, MiniLM + LoRA still lost to plain BM25 on all three metrics, probably because scientific claims share exact technical terms and BM25 reads the whole abstract instead of cutting off at 256 tokens.
   - **When latency, memory, or training cost would change my pick:** EmbeddingGemma is a much heavier 300M-parameter model and slower to run than the others. If I'm in a tight resource environment (CPU-only, low RAM, strict latency) and ~0.73 nDCG / 0.85 Recall is good enough, I would drop EmbeddingGemma for **BM25** — zero training, zero GPU, fast and deterministic — rather than the Custom model (which takes 50 epochs to train and still scores last at `0.564` nDCG@10). I'd only use MiniLM (~22M) over BM25 if exact keyword matching breaks down on paraphrased queries.

2. **Caveats before trusting these numbers:**
   - The Custom model and MiniLM + LoRA both saved whichever epoch scored best on this same validation set, so their validation numbers are biased upward.
   - Everything came from one training run (`seed=42`), so small differences (like MiniLM vs. MiniLM + LoRA) could partly be run-to-run noise.
   - SciFact is public, so EmbeddingGemma may have seen parts of it during pretraining, which could inflate its `0.905 / 0.988` score compared to truly unseen data.
   - Because of that, any choice of model or hyperparameters has to be locked in first, and then evaluated once on the untouched official test set.
