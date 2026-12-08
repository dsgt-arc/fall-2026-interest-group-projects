# Homework 2

## Part 1

Run all the cells in teaching.ipynb and discuss the questions at the bottom of the notebook.

### Discussion

1. Which method would you choose for finding one good result? For recovering all known evidence? Does LoRA improve all three metrics? What extra information about latency, memory, and training cost would change your choice?

1. These checkpoints were selected using this validation set, and results come from one training run. Public pretraining overlap with SciFact cannot be ruled out. Freeze choices before using the official test set for a final evaluation.

<!-- ### Responses -->
<!-- **Add your responses to the questions above in this file and submit a PR.** -->

### 1. Retrieval Performance and Computational Trade-offs

The results obtained from running the notebook are as follows:

| Method | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0.731 | 0.849 | 0.696 |
| TF-IDF | 0.631 | 0.824 | 0.574 |
| Custom model | 0.574 | 0.629 | 0.567 |
| MiniLM | 0.642 | 0.751 | 0.609 |
| MiniLM + LoRA | 0.664 | 0.810 | 0.624 |
| EmbeddingGemma | 0.905 | 0.988 | 0.880 |

#### Finding one good result

I would choose EmbeddingGemma for finding one good result, as it achieved the highest MRR@10 of 0.880. MRR measures the reciprocal rank of the first relevant document, so a higher MRR indicates that relevant documents generally appear earlier in the ranking. EmbeddingGemma also achieved the highest nDCG@10 of 0.905, indicating strong overall ranking performance.

#### Recovering all known evidence

I would also choose EmbeddingGemma for recovering as much known evidence as possible. Its Recall@10 of 0.988 indicates that, on average, it retrieved 98.8% of the known relevant documents within the top 10 results.

Interestingly, BM25 was the second-best method across all three metrics, outperforming both MiniLM variants and the custom Transformer. Scientific documents often contain highly specific terminology, which may explain why lexical matching remains competitive despite not explicitly learning semantic representations.

#### Effectiveness of LoRA

LoRA improved all three metrics relative to frozen MiniLM:

- nDCG@10 increased from 0.642 to 0.664
- Recall@10 increased from 0.751 to 0.810
- MRR@10 increased from 0.609 to 0.624

The greatest improvement was observed in recall, which suggests that task-specific adaptation helped MiniLM retrieve more relevant evidence. This is interesting given that only 73,728 parameters, approximately 0.32% of the model's total parameters, were trainable. However, MiniLM + LoRA did not outperform BM25 despite these improvements.

#### Computational Considerations

Although EmbeddingGemma achieved the best retrieval performance, I would also want to consider: query latency, document encoding time, throughput, peak memory consumption, index storage requirements, and hardware requirements.

BM25 may be preferable in resource-constrained environments because it does not require neural network inference or task-specific training. Neural retrievers can precompute document embeddings, but query encoding and vector search still introduce computational costs.

I would also compare the training time and memory requirements of LoRA against its relatively modest performance improvements. LoRA reduces the number of trainable parameters, but the frozen backbone must still participate in computation during training and inference. The appropriate method would therefore depend on the trade-off between retrieval quality and computational efficiency.

### 2. Experimental limitations and Final Evaluation

The reported results should be interpreted as validation performance rather than an unbiased estimate of generalization. Both trained models had their checkpoints selected using validation nDCG@10, meaning that the validation set influenced model selection.

Additionally, the results were obtained from a single training run. Repeating the experiments using multiple random seeds would help determine whether the observed improvements are consistent and provide estimates of variability.

Potential overlap between SciFact and the pretrained models' training data cannot be ruled out. The pretrained models also differ in architecture, training data, model size, and input token limits, making it difficult to isolate the effects of individual factors.

Before conducting a final evaluation on official test set, I would freeze the model checkpoints, hyperparameters, preprocessing procedures, and evaluation configurations. The test set should then be used for final evaluation without further model selection or tuning based on its results.