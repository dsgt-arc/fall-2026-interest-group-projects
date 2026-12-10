# Homework 2

## Part 1

Run all the cells in teaching.ipynb and discuss the questions at the bottom of the notebook.

### Discussion

1. Which method would you choose for finding one good result? For recovering all known evidence? Does LoRA improve all three metrics? What extra information about latency, memory, and training cost would change your choice?

1. These checkpoints were selected using this validation set, and results come from one training run. Public pretraining overlap with SciFact cannot be ruled out. Freeze choices before using the official test set for a final evaluation.

### Responses

**Add your responses to the questions above in this file and submit a PR.**
The following results are from the notebook's SciFact validation split (162 claims; 5,183 corpus documents). The custom model was trained for 50 epochs and the MiniLM LoRA adapter for 20 epochs; their checkpoints were selected by validation nDCG@10. Scores are rounded to four decimal places.

| Method | nDCG@10 | Recall@10 | MRR@10 |
| --- | ---: | ---: | ---: |
| BM25 | 0.7313 | 0.8488 | 0.6965 |
| TF-IDF | 0.6313 | 0.8241 | 0.5743 |
| Custom model | 0.5739 | 0.6286 | 0.5668 |
| MiniLM (frozen) | 0.6420 | 0.7505 | 0.6094 |
| MiniLM + LoRA | 0.6645 | 0.8102 | 0.6239 |
| EmbeddingGemma | 0.9051 | 0.9877 | 0.8799 |

**One good result:** I would choose EmbeddingGemma because it has the highest MRR@10 (0.8799), indicating that the first relevant result tends to appear earlier in the top ten. MRR does not by itself measure whether every relevant document was found.

**Recovering known evidence:** I would also choose EmbeddingGemma: its Recall@10 is highest at 0.9877. This measures recovery of the relevance judgments known for this dataset within the top ten, not necessarily all evidence that exists.

**Effect of LoRA:** Yes, compared with frozen MiniLM in this run, LoRA improves all three: nDCG@10 rises from 0.6420 to 0.6645, Recall@10 from 0.7505 to 0.8102, and MRR@10 from 0.6094 to 0.6239. EmbeddingGemma scores higher on all three in this validation comparison.

**Practical tradeoffs:** I would also compare end-to-end query latency (including embedding and search, especially p95 latency), indexing time, index size, and peak CPU/GPU memory on the intended hardware. For LoRA and the custom model I would measure training time, hardware, peak memory, and the cost of retraining when data changes. A slower or more costly method might be justified if it delivered a meaningful quality gain under the deployment constraints; these costs were not measured here.

**Limitations and final evaluation:** All six methods were evaluated on the same validation split. The notebook was rerun using the previously saved custom and LoRA checkpoints after Hugging Face access was configured. The neural checkpoints were selected on this validation set and the numbers reflect one training run; they are not an unbiased estimate of generalization, and public pretraining overlap with SciFact cannot be ruled out. EmbeddingGemma and its notebook settings were selected on validation and frozen before the official test evaluation below. Repeated training runs would help assess variability.


### Official test evaluation

The validation-selected EmbeddingGemma model was evaluated on all 300 BEIR SciFact official test queries against the same 5,183-document corpus. Its pinned revision, prompts, normalization, and top-10 scoring match the notebook.

| Split | nDCG@10 | Recall@10 | MRR@10 |
| --- | ---: | ---: | ---: |
| Validation (162 queries) | 0.9051 | 0.9877 | 0.8799 |
| Official test (300 queries) | 0.7868 | 0.9159 | 0.7489 |

Test scores are lower than validation scores on these different query sets. The official test queries have distinct IDs from train and validation, but two have identical normalized text to earlier claims: test ID 870 matches training ID 871, and test ID 1292 matches validation ID 1291. Both remain included in the official 300-query scores; the text overlap and possible pretraining overlap limit claims of independence. This test run evaluates the selected model only, so it does not establish how other methods rank on the test set.

To reproduce, prepare the notebook's SciFact data and splits, accept the EmbeddingGemma terms and authenticate to Hugging Face, then run from `homework_2`:

```bash
uv run python -m text_ir.evaluate_official_test
```

The script downloads the BEIR test judgments if missing and writes `results/scifact-official-test.csv`.
