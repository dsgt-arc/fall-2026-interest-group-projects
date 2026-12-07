# Homework 2

## Part 1

Run all the cells in teaching.ipynb and discuss the questions at the bottom of the notebook.

### Discussion

1. Which method would you choose for finding one good result? For recovering all known evidence? Does LoRA improve all three metrics? What extra information about latency, memory, and training cost would change your choice?

1. These checkpoints were selected using this validation set, and results come from one training run. Public pretraining overlap with SciFact cannot be ruled out. Freeze choices before using the official test set for a final evaluation.

### Responses

#### Experimental Setup

I evaluated all six retrieval methods on the same SciFact corpus of 5,183 documents, using 647 training queries and 162 validation queries. Everything ran locally on an NVIDIA GeForce RTX 5090 Laptop GPU under WSL Ubuntu. The custom Transformer was trained for 50 epochs, and MiniLM was fine-tuned with LoRA for 20 epochs. I did not use the official test set.

#### Results

| Method | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0.7313 | 0.8488 | 0.6965 |
| TF-IDF | 0.6313 | 0.8241 | 0.5743 |
| Custom model | 0.5550 | 0.6240 | 0.5421 |
| MiniLM | 0.6420 | 0.7505 | 0.6094 |
| MiniLM + LoRA | 0.6703 | 0.8184 | 0.6290 |
| EmbeddingGemma | **0.9051** | **0.9877** | **0.8799** |

#### Question 1

**Finding one good result.** I would choose EmbeddingGemma. It has the highest MRR@10 (0.8799), which means a relevant document usually appears at or near the top of its ranking.

**Recovering all known evidence.** I would again choose EmbeddingGemma, which has the highest Recall@10 (0.9877). Recall@10 only measures coverage within the top 10, though. SciFact queries typically have only one or a few relevant documents, so this metric behaves similarly to a hit rate for many queries. If a downstream task really needed every relevant document, I would also report Recall@50 or Recall@100.

**Does LoRA help?** In this run, LoRA improved MiniLM on all three metrics:

| Metric | Absolute gain | Relative gain |
|---|---:|---:|
| nDCG@10 | +0.0283 | +4.41% |
| Recall@10 | +0.0679 | +9.05% |
| MRR@10 | +0.0195 | +3.20% |

This suggests that parameter-efficient fine-tuning can help on this task without updating the whole pretrained model. However, these results come from one training run and 162 validation queries. I can't say whether the gains are robust. Paired bootstrap confidence intervals over queries and several independent training runs with different random seeds would help assess the reliability of these improvements.

**What extra information would change my choice.**

- *Tight latency or memory budget, or CPU-only deployment.* BM25 may become the more practical choice. It requires no GPU, neural embeddings, or training, and it still reaches Recall@10 of 0.8488. It also ranks second on every metric.
- *Frequently changing corpus.* Indexing cost matters. BM25 and dense retrieval models can accommodate new documents without retraining. However, dense retrieval models need to encode new documents, and a LoRA model may require additional fine-tuning if the data distribution or retrieval objectives change substantially.
- *Training cost.* Whether LoRA is worth keeping depends on the robustness and practical value of its gain over plain MiniLM (about +0.03 nDCG@10), as well as the additional training cost. Even then, MiniLM + LoRA still trails BM25 on every metric here, so it would be difficult to justify choosing it based on these results alone.

In practice, I would measure document encoding time, query latency, peak memory, index size, and training time before deciding. Without those numbers, the metrics above only tell me about ranking quality, not about which model is most practical.

#### Question 2: Limitations and Final Evaluation

I used the validation set both to select checkpoints and to report performance, so the results for the trained models may be somewhat optimistic and should not be read as independent test results. Several other limitations apply:

- **Single run.** Variability across random seeds is unknown.
- **Possible pretraining overlap.** Publicly pretrained embedding models may have encountered SciFact or related scientific retrieval datasets during pretraining. Therefore, potential data contamination cannot be ruled out, and EmbeddingGemma's exceptionally high nDCG@10 of 0.9051 should be interpreted with caution. Evaluation on the official test set would provide additional evidence, although it would not entirely eliminate concerns about pretraining overlap.
- **Uneven comparison.** BM25, TF-IDF, MiniLM, and EmbeddingGemma were used without task-specific training, while the custom model and the LoRA model were trained using the training split and their checkpoints were selected using the validation split. The custom model and LoRA model also had different training budgets (50 and 20 epochs), architectures, and initialization strategies, so the performance differences cannot be attributed solely to pretraining or fine-tuning.

Before touching the official test set, I would freeze the model choices, hyperparameters, checkpoint selection criteria, preprocessing, and evaluation protocol. Ideally, I would conduct several independent training runs for the trained models and select their checkpoints using the validation set. I would then evaluate the finalized models on the official test set without further tuning and report performance variability across runs.

#### Conclusion

EmbeddingGemma performed best on all three metrics, although potential pretraining overlap and the lack of independent test evaluation limit the strength of this conclusion. BM25 remained a strong baseline, beating the custom Transformer, MiniLM, and MiniLM + LoRA without any training. LoRA improved MiniLM in this run, but I can't confirm the gain is robust from a single training run. The randomly initialized custom Transformer performed worst. Overall, the results highlight the importance of pretrained representations, strong baselines, and careful evaluation.