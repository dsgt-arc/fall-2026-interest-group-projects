# Homework 2

## Part 1

Run all the cells in teaching.ipynb and discuss the questions at the bottom of the notebook.

### Discussion

1. Which method would you choose for finding one good result? For recovering all known evidence? Does LoRA improve all three metrics? What extra information about latency, memory, and training cost would change your choice?

1. These checkpoints were selected using this validation set, and results come from one training run. Public pretraining overlap with SciFact cannot be ruled out. Freeze choices before using the official test set for a final evaluation.

### Responses
Of the retrievers evaluated in this assignment, I would use EmbeddingGemma to find one good result due to the significantly better result for the MRR metric compared to the other retrievers. This result was expected since Gemma was pretrained as a much larger model (~300M parameters) with more data (320B tokens across 100+ languages) compared to the other evaluated methods. Better capacity and training likely give EmbeddingGemma an advantage in producing good results. 

For recovering all known evidence, I would still use EmbeddingGemma since it outperformed other retrievers in the Recall metric. This result was also expected for similar reasons to why it is advantageous for finding one good result. 

However, if there were limitations in latency, memory, or training cost for either of these tasks, I would consider BM25 to be a promising method to try next. Since it is not a model that needs to be trained, BM25 does not require memory for model weights and does not need to be trained at all (less memory intensive and no training cost). Subsequently, BM25 also runs faster than EmbeddingGemma (due to the lack of a model), which is useful if there were latency limitations. Across both MRR and Recall (as well as nDCG), BM25 is the second best performing method behind EmbeddingGemma, so I would still expect relatively good retrieval performance compared to other methods. It should also be noted that TF-IDF had comparable performance in the Recall metric to BM25, so it could also be a good method to use for recovering all known evidence. Basically, using BM25 over EmbeddingGemma is expected to trade off performance for latency, memory, and training efficiency while still maintaining relatively good performance compared to the other evaluated methods.

LoRA does improve all three metrics when used with MiniLM compared to the baseline. This means that the learned update was beneficial for retrieval in this case. The training data likely allowed the model to learn a useful pattern for information retrieval specifically for the SciFacts dataset. 

**Add your responses to the questions above in this file and submit a PR.**