# Homework 2

I have ran all the cells in teaching.ipynb. Below is attached the summarizing figure:

![alt text](image.png)

Let us now discuss the following questions.

### Discussion

1. Which method would you choose for finding one good result? For recovering all known evidence? Does LoRA improve all three metrics? What extra information about latency, memory, and training cost would change your choice?

2. These checkpoints were selected using this validation set, and results come from one training run. Public pretraining overlap with SciFact cannot be ruled out. Freeze choices before using the official test set for a final evaluation.

### Responses

The MRR@10 metric is the best heuristic to determine if a method is good for finding one good result, as it is the reciprocal of the first relevant document's rank (0 if it is not in the top 10 results). Hence, the closer the MRR@10 to 1, the better it is at having that one good result. Following that line of reasoning, I would choose the EmbeddingGemma method for finding one good result, as its MRR@10 is the highest among all models, sitting at 0.88.

The Recall@10 metric is the best heuristic to determine if a method is good for recovering all known evidence, as it is the fraction of the known documents which we found among the top 10 results. Hence, the closer the Recall@10 to 1, the better it is at recovering all known evidence. Following that line of reasoning, I would choose the EmbeddingGemma method for recovering all known evidence, as its Recall@10 is the highest among all models, sitting at 0.988.

Addition of Low Rank Adaptation (LoRA) to the MiniLM baseline seems to improve its performance on all three metrics: the nDCG@10 increased from 0.642 to 0.665, the Recall@10 0.751 to 0.816, and the MRR@10 from 0.609 to 0.623. That being said, these gaps are not that large. In turn, if we had additional information saying that adding the Low Rank Adaptation (LoRA) greatly increases latency, memory usage, or training costs I would probably prefer to use the bare MiniLM baseline, as the added performance would not justify its correspondingly additional costs.

Such is also the case concerning the EmbeddingGemma method: such a model has a large number of parameters, leading to greater memory needs and larger latency for the price of not needing to train anything, perhaps making it more preferable for a layman computer scientist. However, in use cases where memory usage and latency are important, such as Real-Time IoT devices, it might make more sense for companies to train their own specialized, compact models.

As mentioned above, the way we constructed this method comparison scheme is greatly skewed to favor the performance of the custom model and MiniLM + LoRA, as our results were selected so that they minimize their corresponding loss functions, and thereby choose the instance where they are best performant, overfitting to the evaluation set. Such an issue may be fixed by freezing all such choices and evaluating the efficacy of the methods over a completely unseen test set, ideally sampled over multiple seeds. An additional problem, which faces pretrained models such as MiniLM and EmbeddingGemma, is the risk of leakage: where the SciFact dataset on which we evaluate was likely included in the training corpus of the embedding models.

**Add your responses to the questions above in this file and submit a PR.**