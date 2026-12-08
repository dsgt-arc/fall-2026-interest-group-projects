# Homework 2

## Part 1

Run all the cells in teaching.ipynb and discuss the questions at the bottom of the notebook.

### Discussion

1. Which method would you choose for finding one good result? For recovering all known evidence? Does LoRA improve all three metrics? What extra information about latency, memory, and training cost would change your choice?

1. These checkpoints were selected using this validation set, and results come from one training run. Public pretraining overlap with SciFact cannot be ruled out. Freeze choices before using the official test set for a final evaluation.

### Responses

**Add your responses to the questions above in this file and submit a PR.**

Experimental Results
I evaluated five of the six retrieval methods. Because I was running the notebook locally without a compatible GPU, I stopped the custom Transformer and MiniLM + LoRA training before all scheduled epochs were completed. I also did not complete the EmbeddingGemma evaluation because corpus encoding was projected to take approximately 4.5 hours. These results therefore represent a partial run.

Method	nDCG@10	Recall@10	MRR@10
BM25	0.731	0.849	0.696
TF-IDF	0.631	0.824	0.574
Custom model	0.473	0.579	0.450
MiniLM	0.642	0.751	0.609
MiniLM + LoRA	0.663	0.801	0.624
Discussion
For finding one good result, I would look primarily at MRR@10 because it reflects how highly the first relevant result is ranked. Of the methods I was able to evaluate, BM25 performed best, with an MRR@10 of 0.696. I would therefore choose BM25 based on my results.

For recovering known evidence, Recall@10 is more useful because it measures how much of the relevant evidence appears within the top 10 results. Again, BM25 performed best in my run, with a Recall@10 of 0.849, followed closely by TF-IDF at 0.824. This shows that relatively simple word-matching approaches can remain very competitive for scientific retrieval, where exact terminology can provide a strong relevance signal.

Adding LoRA to MiniLM improved all three metrics in my run. nDCG@10 increased from 0.642 to 0.663, Recall@10 from 0.751 to 0.801, and MRR@10 from 0.609 to 0.624. This suggests that task-specific adaptation can improve pretrained representations. However, I stopped LoRA training before all 20 epochs were completed, so these values should not be interpreted as its final performance.

Information about latency, memory usage, and computational cost could significantly change my choice. BM25 is particularly attractive because it provided the best retrieval results among the methods I completed without requiring neural model training or document embedding. Computational cost became a practical consideration because EmbeddingGemma's corpus encoding was projected to take approximately 4.5 hours on my machine. A model with better retrieval performance could still be preferable, but whether the improvement justified substantially greater computational requirements would depend on the application.

There are also important limitations to these results. The checkpoints were selected using the validation data, so their validation performance should not be treated as an independent final evaluation. The results come from a single run, and possible overlap between SciFact and the pretraining data of the pretrained models cannot be ruled out. My experiment has the additional limitation that I interrupted the custom Transformer and LoRA training before all scheduled epochs were completed and did not complete the EmbeddingGemma evaluation.

Before evaluating on the official test set, I would freeze the model choices, training settings, checkpoint-selection procedure, preprocessing, and evaluation process. I would then use the test set only for final evaluation rather than continuing to adjust the models based on the test results.

<img width="1532" height="422" alt="image" src="https://github.com/user-attachments/assets/d2557081-ea07-4521-9bdd-8b8fdba24e9b" />
