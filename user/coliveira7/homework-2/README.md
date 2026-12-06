# Homework 2, Part 1: Text retrieval

**caiopavanelli** GitHub user

**coliveira7** Georgia Tech user

I ran the notebook and both models were trained once with the notebook's settings (seed 42), then evaluated. [`analysis.py`](analysis.py) adds the measurements the discussion asks about. It reuses the starter code and the notebook's saved checkpoints and changes neither. It adds per-claim comparisons, cost and latency figures, and two more training runs with other seeds. All numbers are on the 162 validation claims. **I did not use the official test set.**

## Results

| Method | nDCG@10 | Recall@10 | MRR@10 |
|---|---|---|---|
| BM25 | 0.731 | 0.849 | 0.696 |
| TF-IDF | 0.631 | 0.824 | 0.574 |
| Custom model | 0.571 | 0.635 | 0.560 |
| MiniLM | 0.642 | 0.751 | 0.609 |
| MiniLM + LoRA | 0.669 | 0.813 | 0.631 |
| EmbeddingGemma | **0.905** | **0.988** | **0.880** |

Source: the notebook's [`results/comparison.csv`](results/comparison.csv) and [chart](results/comparison.png). `analysis.py` reproduces these numbers exactly.

## Discussion

### 1. Which method for one good result, which for all known evidence, does LoRA improve all three metrics, and what would change the choice?

**Finding one good result (MRR@10): EmbeddingGemma.** Its MRR of 0.880 means its first relevant abstract is usually at rank 1. The next best is BM25 at 0.696. Without Gemma, I would pick BM25, not a small neural model: BM25 beats MiniLM + LoRA on MRR (0.696 vs 0.631) with no training and no GPU.

**Recovering all known evidence (Recall@10): also EmbeddingGemma**, which finds 98.8% of known relevant abstracts in its top 10. The cheap methods are closer to each other here: BM25 0.849, TF-IDF 0.824, MiniLM + LoRA 0.813. One caution is that 153 of the 162 validation claims have exactly one relevant abstract. For those, Recall@10 only asks "is it in the top 10?". Only 9 claims test recovering *several* pieces of evidence. On those 9, Gemma finds all of them (Recall 1.000); BM25 finds 0.611 and LoRA 0.528. Nine claims are too few to rank the other methods.

**Does LoRA improve all three metrics?** On average, yes, and in all three training runs:

| MiniLM + LoRA minus frozen MiniLM | Mean change | 95% bootstrap CI | Claims better / same / worse |
|---|---|---|---|
| nDCG@10 | +0.027 | [−0.005, +0.060] | 29 / 112 / 21 |
| Recall@10 | **+0.063** | **[+0.013, +0.115]** | 15 / 142 / 5 |
| MRR@10 | +0.021 | [−0.013, +0.056] | 30 / 113 / 19 |

The intervals are over claims, from a paired bootstrap with 10,000 resamples. Only the Recall@10 gain is clearly larger than claim-to-claim noise. The nDCG and MRR gains are positive but their intervals include zero, because LoRA helps about 30 claims and hurts about 20. So LoRA mainly pulls relevant abstracts *into* the top 10 rather than moving them to rank 1. It still trails BM25 on all three metrics.

**What would change the choice.** These costs are for the 5,183-abstract corpus. GPU timings are on an AMD RX 7900 XTX. CPU latency uses PyTorch's default threading on the same machine. Each latency is the median over the 162 validation claims, one query at a time: encode the query, score all abstracts, take the top 10. The MiniLM row was measured with the LoRA adapters attached; frozen MiniLM has the same architecture.

| Method | Parameters (trained here) | Index | Encode corpus (GPU) | Peak GPU memory | Latency per query, GPU / CPU |
|---|---|---|---|---|---|
| BM25 | none | 7.3 MB sparse | not needed | none | — / 2.3 ms |
| TF-IDF | none | 7.3 MB sparse | not needed | none | — / 2.6 ms |
| Custom model | 4.2 M (all) | 2.5 MB (128-d) | 2.9 s | 1.2 GB | 2.2 / 1.0 ms |
| MiniLM (+ LoRA) | 22.7 M (73,728 = 0.32%) | 7.6 MB (384-d) | 6.1 s | 1.3 GB | 5.6 / 6.8 ms |
| EmbeddingGemma | 308 M (none) | 15.2 MB (768-d) | 60.8 s | 3.6 GB | 28 / 48 ms |

Training took about 3.5 minutes per run for either model on this GPU, including a full validation pass every epoch. The custom model runs 50 epochs, LoRA 20. The LoRA checkpoint is 302 KB of adapter weights, while the custom model's is 17 MB.

What would change the choice:

- **Corpus size and re-indexing.** Gemma has 13.5× MiniLM's parameters and encodes the corpus 10× slower. At this rate, one GPU needs about 3.3 hours per million documents, and the index needs about 2.9 GB per million documents at 768 float32 dimensions. MiniLM needs about 20 minutes and 1.4 GB per million. If the collection is large or changes often, that cost matters, and BM25 needs no encoding at all.
- **Latency budget and hardware.** At 48 ms per query on CPU, Gemma is about 20× slower than BM25. If there is no GPU and the budget is a few milliseconds, BM25 is the practical choice. A common compromise is to retrieve candidates with BM25 and re-score only those with Gemma; I did not measure that here.
- **Training cost.** LoRA is cheap: minutes on one GPU, 0.3% of parameters trained, and a file small enough to keep one adapter per domain. But Gemma beats it with no training, and BM25 beats it with no model. LoRA only makes sense if a stronger pretrained model is too expensive to serve.
- **How much to trust Gemma's lead** (see question 2).

### 2. One training run, checkpoints selected on this validation set, possible pretraining overlap

**One training run.** I retrained both models with seeds 1 and 2, in addition to the notebook's seed 42:

| Model | nDCG@10 (seeds 42, 1, 2) | Mean ± SD | Best epoch (seeds 1, 2) |
|---|---|---|---|
| Custom model | 0.571, 0.576, 0.569 | 0.572 ± 0.004 | 43, 47 of 50 |
| MiniLM + LoRA | 0.669, 0.671, 0.678 | 0.673 ± 0.005 | 7, 19 of 20 |

Recall@10 varies more for the custom model (0.635–0.674) than for LoRA (0.804–0.815). Across seeds, the ranking of methods never changes. The LoRA gain over MiniLM (+0.027 nDCG) is about five times the seed-to-seed SD. With 162 claims, the larger uncertainty is which claims happen to be in the validation set (the bootstrap interval above), not the training seed.

**Checkpoints selected on this validation set.** Each run keeps its best epoch by validation nDCG@10, so the custom model and LoRA scores are optimistic: they are the maximum over 50 or 20 noisy measurements. The best epoch also moves a lot between seeds (LoRA: 7 vs 19), so "best epoch" is partly noise. BM25, TF-IDF, frozen MiniLM and Gemma had nothing selected on this set, which favors the trained models slightly. Even so, both trained models still trail BM25.

**Pretraining overlap.** All validation claims come from SciFact's *official training* split, which has been public since 2020. BM25, TF-IDF and the custom model learned only from our 647 training claims, so they cannot have seen these claims. MiniLM and EmbeddingGemma were pretrained on large public collections. Any model whose training data included SciFact's training pairs has seen these exact claim–abstract pairs. I cannot check this without their training data. Gemma's margin (0.905 vs 0.731 for BM25) is large enough that I would treat it as an upper bound until it is confirmed on data the model cannot have seen.

**Freezing choices before a test evaluation.** If I evaluate on the official test set, I would freeze these choices in advance: the six methods as configured in the notebook, and the seed-42 checkpoints already saved, with no re-selection. I would report all three metrics, with the per-claim bootstrap intervals and the seed spread above, and run the test evaluation once.

**Environment.** I ran everything on an AMD Radeon RX 7900 XTX under WSL2, using AMD's ROCm build of PyTorch (`torch 2.6.0+rocm6.4.2`) in place of the locked CUDA build. Every other package is at its locked version. GPU arithmetic differs slightly between backends, so a CUDA run may give slightly different trained-model scores.
