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

**One good result:** Among the methods evaluated, I would choose BM25 because it has the highest MRR@10 (0.6965), indicating that the first relevant result tends to appear earlier in the top ten. MRR does not by itself measure whether every relevant document was found.

**Recovering known evidence:** I would also choose BM25 among the evaluated methods: its Recall@10 is highest at 0.8488. This measures recovery of the relevance judgments known for this dataset within the top ten, not necessarily all evidence that exists.

**Effect of LoRA:** Yes, compared with frozen MiniLM in this run, LoRA improves all three: nDCG@10 rises from 0.6420 to 0.6645, Recall@10 from 0.7505 to 0.8102, and MRR@10 from 0.6094 to 0.6239. Nevertheless, BM25 scores higher on all three in this validation comparison.

**Practical tradeoffs:** I would also compare end-to-end query latency (including embedding and search, especially p95 latency), indexing time, index size, and peak CPU/GPU memory on the intended hardware. For LoRA and the custom model I would measure training time, hardware, peak memory, and the cost of retraining when data changes. A slower or more costly method might be justified if it delivered a meaningful quality gain under the deployment constraints; these costs were not measured here.

**Limitations and final evaluation:** The EmbeddingGemma cell failed with a Hugging Face gated-repository 401 because access and authentication were unavailable. Thus these are results for five methods, and the choice across all six remains provisional until that cell runs. The neural checkpoints were selected on this validation set and the numbers reflect one training run; they are not an unbiased estimate of generalization, and public pretraining overlap with SciFact cannot be ruled out. After completing the validation comparison, freeze the method, checkpoint, and settings before evaluating once on the official test set. Repeated training runs would help assess variability.
