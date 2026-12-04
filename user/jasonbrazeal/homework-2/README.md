# Homework 2

## Information Retrieval on SciFact

### Setup

* convert the starter's teaching.ipynb to a Marimo notebook (teaching.py) that imports the starter's unchanged text_ir package. I like Marimo because it's a bit more deterministic (it maintains a dependecy graph of cells, etc.).

### Results

Validation split: 162 claims searched against all 5,183 SciFact abstracts, top 10 results (artifacts/teaching/comparison.csv and comparison.png):

| Retriever | nDCG@10 | Recall@10 | MRR@10 |
|---|---|---|---|
| EmbeddingGemma (frozen) | 0.905 | 0.988 | 0.880 |
| BM25 | 0.731 | 0.849 | 0.696 |
| MiniLM + LoRA | 0.673 | 0.815 | 0.636 |
| MiniLM (frozen) | 0.642 | 0.751 | 0.609 |
| TF-IDF | 0.631 | 0.824 | 0.574 |
| custom Transformer (trained from scratch) | 0.570 | 0.619 | 0.567 |

### Discussion

Which method would you choose for finding one good result?

> EmbeddingGemma, best on MRR@10 (0.880).

For recovering all known evidence?

> EmbeddingGemma, best on Recall@10 (0.988).

Does LoRA improve all three metrics?

> Yes, frozen MiniLM vs. MiniLM + LoRA: nDCG@10 +0.031, Recall@10 +0.064, MRR@10 +0.026.

What extra information about latency, memory, and training cost would change your choice?

> I didn't measure these, but each could change the choice:
>
> * latency: EmbeddingGemma has 300M parameters and accepts up to 2,048 tokens, so every query needs a forward pass through a large model. If queries must be answered fast on a CPU, BM25 wins
> * memory: EmbeddingGemma stores 768 dimensions per document and keeps a 300M-parameter model loaded; MiniLM stores 384 and is about 13x smaller (22M parameters). On a small device, BM25 or MiniLM fits where Gemma may not
> * cost: encoding the whole corpus with EmbeddingGemma is the expensive step, and it repeats whenever documents change. LoRA adds training on top of MiniLM and still doesn't reach BM25 here, so its training cost isn't justified for this task
> * a sensible middle ground is BM25 for candidate retrieval with EmbeddingGemma reranking only the top candidates, if Gemma's cost over the whole corpus is too high

These checkpoints were selected using this validation set, and results come from one training run. Public pretraining overlap with SciFact cannot be ruled out. Freeze choices before using the official test set for a final evaluation.

> * trained model scores are optimistic, since validation picked their best epoch
> * one run per model, so LoRA's small improvement over frozen MiniLM may not hold
> * possible data leakage: EmbeddingGemma and MiniLM may have seen SciFact in pretraining, which would inflate their scores
> * the choice was frozen (EmbeddingGemma) before the official test set was used, once (see Final evaluation)

### Final evaluation

* added a final cell to teaching.py that scores the frozen choice, EmbeddingGemma, on SciFact's official test set (300 claims), with BM25 as the no-training reference (artifacts/teaching/test.csv)

| Retriever | nDCG@10 | Recall@10 | MRR@10 |
|---|---|---|---|
| EmbeddingGemma | 0.787 | 0.916 | 0.749 |
| BM25 | 0.662 | 0.791 | 0.628 |

* EmbeddingGemma stays best on every metric, but both retrievers score lower than on validation (EmbeddingGemma nDCG@10 0.905 → 0.787)
