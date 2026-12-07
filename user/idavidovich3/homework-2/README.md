# Homework 2

## Part 1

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

## Part 2

I have ran all the cells in teaching.ipynb. Below are attached the summarizing figures and tables:

![alt text](image-1.png)
![alt text](image-2.png)
![alt text](image-3.png)
![alt text](image-4.png)
![alt text](image-5.png)
![alt text](image-6.png)
![alt text](image-7.png)
![alt text](image-8.png)
![alt text](image-9.png)
![alt text](image-10.png)
![alt text](image-11.png)
![alt text](image-12.png)
![alt text](image-13.png)
![alt text](image-14.png)

Let us now discuss the following questions.

### Discussion

1. Which domains are easy for every model, and which separate them? Look at the example rankings: what did the wrong results share with the query (color, background, layout, or meaning)?

2. ViT and ConvNeXt were trained to predict ImageNet labels, DiT was given them as an input while learning to denoise, and the Sketches domain uses ImageNet classes. DINOv2, I-JEPA, and V-JEPA 2 also trained on ImageNet images (without labels), and DINOv2's training set was assembled partly by similarity to retrieval datasets such as Google Landmarks. Does the Sketches column show an advantage for the label-trained models? How could these overlaps affect the comparison?

3. In Task 2, name one result that the augmentation table predicts and one that it does not. When ViT, ConvNeXt, or DINOv2 miss, what do they usually return instead, and how is that different for the JEPA models and DiT?

4. Where does each depth curve peak? Why might a model trained to denoise or to predict hidden regions not put its best features in its last layer? ViT's and DINOv2's last points sit below their Task 1 scores: what does that say about pooling (CLS token versus the average of patch tokens)?

5. DiT's raw vectors have an average cosine near 1, yet standardizing changed no model's rank. What does that say about why DiT trails? I-JEPA and DiT are 7–8× larger than DINOv2: using the embedding times in the summary, what did the extra parameters buy?

These results come from a 1,250-image slice with one fixed setting per model, so compare patterns across domains and edits rather than small differences.

### Responses

Landmarks and Products are fairly easy domains for all models, with their mAP hovering between 0.64-0.98. However, the Nature, Sketches, and Objects domains seperate the models; with the I-JEPA, V-JEPA 2, and DiT models performing significantly worse on them (mAP between 0.17-0.46), when compared to the ViT, ConvNeXt, and DINOv2 models (mAP between 0.59-0.91). We observe that, for instance, the DiT model confused between different objects due to the background have the same red color.

The Sketches column does not show an advantage for the label-trained models. DINOv2, which never saw labels, performed best on Sketches (0.90 mAP), while the label-trained models were mixed: ConvNeXt came close (0.86), ViT trailed (0.68), and DiT, which was given the labels as input, scored only 0.15. These overlaps in training could assist the models that were provided such examples during their training as they have been previously exposed to the sets they would be evaluated on. That being said, we observe that this may act as more of a confounding variable than a direct correlation. 

In Task 2, we observe that the augmentation table predicts that the ViT model would perform well on flip edits, as it had seen such edits during training. That is indeed the case (0.99 P@1). It did not predict the I-JEPA would perform well on blur edits, which it does (0.96 P@1). When ViT, ConvNeXt, or DINOv2 miss, they usually return instead "group-mates", which are close seconds (61.3%-75.2%). On the other hand the JEPA and DiT models do not exhibit such behavior (24.3-29.1%). 

We observe that the ConvNeXt, DINOv2, and ViT models depth curve peak at the last layer. The JEPA models peak on the layer prior to the last one, and the DiT model peak at around the middle layer. A model trained to denoise or to predict hidden regions may not put its best features in its last layer, as the added complexity is best used during more abstract stages. ViT's and DINOv2's last points sit below their Task 1 scores,as task 1 used the CLS token while the depth curves use the average patch tokens.

DiT's rank not changing after standardizing leads us to believe that its features do not encode valuable information. We observe that the extra parameters (~X7) gained in the I-JEPA and DiT models bought nothing, as their relative performances worsened.

**Write your answers in `user/<your-github-handle>/homework-2/README.md` and submit a PR**
(see [`user/README.md`](../user/README.md)). Also copy your run's `artifacts/vision/summary.csv` into that folder. Do not commit `data/`, `.cache/`, or the rest of `artifacts/`.