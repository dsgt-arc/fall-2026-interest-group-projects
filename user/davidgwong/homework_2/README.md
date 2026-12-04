# Homework 2

## Part 1

Run all the cells in teaching.ipynb and discuss the questions at the bottom of the notebook.

### Discussion

1. Which method would you choose for finding one good result? For recovering all known evidence? Does LoRA improve all three metrics? What extra information about latency, memory, and training cost would change your choice?

#### Results
| Method         | nDCG@10 | Recall@10 | MRR@10 |
| -------------- | ------- | --------- | ------ |
| BM25           | 0.731   | 0.849     | 0.696  |
| TF-IDF         | 0.631   | 0.824     | 0.574  |
| Custom model   | 0.562   | 0.632     | 0.549  |
| MiniLM         | 0.642   | 0.751     | 0.609  |
| MiniLM + LoRA  | 0.670   | 0.810     | 0.632  |
| EmbeddingGemma | 0.905   | 0.988     | 0.880  |

![alt text](image.png)

#### Which method would you choose for finding one good result?

For finding one good result, EmbeddingGemma should be chosen. 
This is because EmbeddingGemma achieved the highest nDCG@10, Recall@10, and MRR@10 compared to the rest of the methods.
Specifically, EmbeddingGemma achieved a much higher MRR@10 compared to all other methods (0.880 vs the next best result of 0.696). 
Since MRR@10 measures how soon a retriever finds the first relevant document, the higher MRR@10 score means the method that will most likely find one good result.

#### For recovering all known evidence?

For recovering all known evidence, EmbeddingGemma should again be chosen. 
Recovering all known evidence is a recall task and EmbeddingGemma achieved the highest Recall@10 of about 0.988. 
This means that EmbeddingGemma already retrieved about 99% of the relevant documents within the top 10 results.

#### Does LoRA improve all three metrics?

Yes, LoRA improved all three metrics as shown in the table below:

| Method        | nDCG@10 | Recall@10 | MRR@10 |
| ------------- | ------- | --------- | ------ |
| MiniLM        | 0.642   | 0.751     | 0.609  |
| MiniLM + LoRA | 0.670   | 0.810     | 0.632  |

#### What extra information about latency, memory, and training cost would change your choice?

If latency, memory, and training cost are concerns, then BM25 is a strong alternative because it ranked second across all three metrics behind EmbeddingGemma. Lexical retrieval works well in scenarios requiring exact rare terms, such as in scientific topics. However it is also important to note that lexical retrieval struggles when relevant documents use synonyms or paraphrases instead of shared words.

Below compares BM25 to EmbeddingGemma in terms of latency, memory, and training cost:

- Latency: At query time, BM25 only requires tokenizing and scoring via an inverted index, which runs fast on a CPU. EmbeddingGemma must encode every incoming query through its ~300M-parameter model before searching, and its latency increases noticeably without GPU acceleration.

- Memory: BM25 uses low memory since it only stores sparse term statistics and inverted index. EmbeddingGemma requires much more memory to hold its model weights along with dense vector storage.

- Training cost: BM25 requires no training, only computing term frequencies and corpus statistics. EmbeddingGemma also requires no training here because its pretrained weights were frozen. However, unfreezing or adapting dense retrieval weights (such as MiniLM + LoRA) incurs training cost.

---

These checkpoints were selected using this validation set, and results come from one training run. Public pretraining overlap with SciFact cannot be ruled out. Freeze choices before using the official test set for a final evaluation.

## Part 2
1. Which domains are easy for every model, and which separate them? Look at the example rankings: what did the wrong results share with the query (color, background, layout, or meaning)?

The landmark and products domains are easy for every model. Nature, sketches, and objects domains separated the models.

For Nature domain, ViT, I-JEPA, V-JEPA2, and DiT all mistakenly shared pictures that contains birds on a tree with a clean blue or white background, whereas ConvNeXt and DINOv2 correctly shared pictures of the dragonfly. The query was predominately a tree against a blue sky background, and the dragonfly making up a small portion of the image behind the tree.

For the Sketches domain, I-JEPA and V-JEPA2 seemed to choose images based on the colour (black and white) and fine details. DiT seemed to choose images with fine details (e.g. texture on rocks).

For Objects domain, I-JEPA seemed to choose images based on the geometry to match with the query. DiT seemed to choosed images based on the colour. V-JEPA2 seemed to choosed images based on a mixture of both geometry and colour.

2. ViT and ConvNeXt were trained to predict ImageNet labels, DiT was given them as an input while learning to denoise, and the Sketches domain uses ImageNet classes. DINOv2, I-JEPA, and V-JEPA 2 also trained on ImageNet images (without labels), and DINOv2's training set was assembled partly by similarity to retrieval datasets such as Google Landmarks. Does the Sketches column show an advantage for the label-trained models? How could these overlaps affect the comparison?

For the Sketches column in Task 1 mAP by query domain results:
- ViT = 0.68
- ConvNeXt = 0.86
- DINOv2 = 0.90
- I-JEPA = 0.29
- V-JEPA2 = 0.29
- DiT = 0.15

Based on these results in the Sketches column, the label-trained models generally showed an advantage. This suggests that label-training enabled useful vectors for image retrieval compared to embedding prediction and image generation models. DINOv2 performed highest with no labels, so labels aren't necessary for strong image retrieval. DiT received labels as input but scored the lowest, so label as input doesn't generally mean it's advantageous.

Overlaps in training data could affect the comparison since it is measuring performance partly based on seen data rather than generalization on unseen data. Sketches groups are ImageNet classes, so label-trained models are partly tested on their own training target, thus could benefit ViT and ConvNeXt's image retrieval performance. 

However, overlap in training data does not necessarily mean it can benefit models in image retrieval task. I-JEPA and V-JEPA 2 trained on ImageNet images (without labels) and therefore overlapped in training data. But its training signal was predicting hidden embeddings, and thus most likely did not generate useful vectors for image retrieval task.

3. In Task 2, name one result that the augmentation table predicts and one that it does not. When ViT, ConvNeXt, or DINOv2 miss, what do they usually return instead, and how is that different for the JEPA models and DiT?

One result that the augmentation table predicts was DINOv2 scoring 1.00 on grayscale.

One result that the augmentation table does not predict was I-JEPA scoring 0.94 on flip despite disabling flips during pretraining.

When ViT, ConvNeXt, or DINOv2 miss, they usually returned results that were group-mates whereas the JEPA models and DiT usually do not.

4. Where does each depth curve peak? Why might a model trained to denoise or to predict hidden regions not put its best features in its last layer? ViT's and DINOv2's last points sit below their Task 1 scores: what does that say about pooling (CLS token versus the average of patch tokens)?

The table below shows where each depth curve peaks:

| Model    | Best Block, Number of Blocks | Relative Depth Peak |
| -------- | ---------------------------- | -------------- |
| ViT      | 12, 12                       | 1.000            |
| ConvNeXt | 4, 4                         | 1.000            |
| DINOv2   | 12, 12                       | 1.000            |
| I-JEPA   | 28, 32                       | 0.875          |
| V-JEPA 2 | 21, 24                       | 0.875          |
| DiT      | 14, 28                       | 0.500            |

A model trained to denoise or to predict hidden regions might not put its best features in its last layer because the model's training objective may require details needed to generate an image or predict hidden embeddings. So, these models may have created vectors useful for image retrieval before the final layers where it adds details required for image generation or hidden embedding prediction.

mAP at last block is the averaged patch tokens from the last block of the network. If the score sits below their Task 1 score, then that means the CLS token may have weighted certain tiles of the image more suited for image retrieval.

5. DiT's raw vectors have an average cosine near 1, yet standardizing changed no model's rank. What does that say about why DiT trails? I-JEPA and DiT are 7–8× larger than DINOv2: using the embedding times in the summary, what did the extra parameters buy?

Standardizing changed no model's rank, showing that DiT performance is not solely due vector crowding. This suggests that DiT did not generate any useful embeddings for retrieval. This matches its training signal of removing noise so it can generate images. Most likely, the vectors captured useful embeddings for removing noise.

The embedding time took the longest for DiT, and then I-JEPA and V-JEPA (80-167s vs 30-35s) because of the size of the model (709M, 631M, 304M), which consequently requires more time to compute.

The extra parameters did not buy anything for the retrieval task, as its performance for image retrieval is worse than the smaller parameter models. This suggests that the training intent matters more than the size of the model for this image retrieval task.

These results come from a 1,250-image slice with one fixed setting per model, so compare patterns across domains and edits rather than small differences.

### Responses

**Add your responses to the questions above in this file and submit a PR.**