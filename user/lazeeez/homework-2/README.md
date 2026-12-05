# Homework 2 — Lajat Manekar

> **AI use disclaimer.** I used Claude for this homework. It was specifically used to generate `comparison.csv`, `comparison.png` and `summary.csv` and was also used to draft and format the current README file.
>
> No starter code was modified. Every number in this README comes from those runs. I reviewed
> the answers and I'm responsible for their content.

## Part 1: Text retrieval on SciFact

I ran every cell of `homework_2/text_ir/teaching.ipynb` top to bottom with the default
settings (`TRAIN_MODELS = True`: 50 epochs for the custom model, 20 for LoRA). Nothing in the
starter code was changed.

**Run details:** 2026-12-05, WSL2 Ubuntu 24.04, NVIDIA RTX 4050 Laptop GPU (6 GB),
PyTorch 2.14.1 (CUDA 13.0). The whole notebook took about 21 minutes.

### Results

Validation split: 162 claims searched against all 5,183 abstracts. Higher is better.

| Method | nDCG@10 | Recall@10 | MRR@10 |
|---|---|---|---|
| BM25 | 0.731 | 0.849 | 0.696 |
| TF-IDF | 0.631 | 0.824 | 0.574 |
| Custom model | 0.571 | 0.638 | 0.561 |
| MiniLM | 0.642 | 0.751 | 0.609 |
| MiniLM + LoRA | 0.669 | 0.815 | 0.630 |
| EmbeddingGemma | **0.905** | **0.988** | **0.880** |

![Comparison](comparison.png)

Raw numbers: [`comparison.csv`](comparison.csv).

Measured costs from the same run (wall-clock time of each notebook cell):

| Method | Trainable parameters | Weights on disk | Vector size | Training time | Corpus encoding |
|---|---|---|---|---|---|
| BM25 / TF-IDF | none | none (sparse index) | vocabulary-sized, sparse | none | ~5 s total on CPU |
| Custom model | ~4.2M (all, from scratch) | 17 MB | 128 | 6.2 min (50 epochs) | ~6 s |
| MiniLM | none (frozen) | 88 MB | 384 | none | ~13 s |
| MiniLM + LoRA | 73,728 (0.32% of 22.8M) | 88 MB + 0.3 MB adapter | 384 | 8.4 min (20 epochs) | ~13 s |
| EmbeddingGemma | none (frozen, ~300M) | 1.2 GB | 768 | none | 5.4 min, including the first 1.2 GB download |

One property of the validation set matters for reading Recall@10: **153 of the 162 claims have
exactly one relevant abstract** (4 have two, 3 have three, 2 have four). For most queries,
Recall@10 just asks whether that one abstract reached the top 10.

### Discussion

**1. Which method would you choose for finding one good result? For recovering all known
evidence? Does LoRA improve all three metrics? What extra information about latency, memory,
and training cost would change your choice?**

*Finding one good result (MRR@10).* EmbeddingGemma, by a wide margin: MRR@10 of 0.880 means
the first relevant abstract is usually at rank 1. If I could not run a 300M-parameter model
for every query (CPU-only serving, tight latency budget), I would choose **BM25**. Its MRR of
0.696 beats every small neural model, including LoRA (0.630), and it needs no GPU and no
training.

*Recovering all known evidence (Recall@10).* Also EmbeddingGemma (0.988), which almost
never misses a relevant abstract in its top 10. BM25 is again second (0.849). One detail is
interesting: TF-IDF's recall (0.824) is higher than LoRA's (0.815), even though its nDCG is
much lower. TF-IDF finds the evidence but ranks it lower. Because 94% of these claims have a
single relevant abstract, only 9 claims actually test recovering *multiple* pieces of
evidence. I would want a set with more multi-evidence claims before drawing strong
conclusions about this goal.

*Does LoRA improve all three metrics?* Yes. Compared with frozen MiniLM, LoRA raises nDCG@10
by 0.027, Recall@10 by 0.065 and MRR@10 by 0.021. Most of the gain is in recall: the
adapter mostly pulls relevant abstracts from outside the top 10 into it, rather than moving
them to rank 1. It does this by training only 73,728 parameters (a 0.3 MB file). The
improvement is not just one lucky epoch: 18 of the 20 epochs beat frozen MiniLM's nDCG of
0.642. Still, MiniLM + LoRA stays below BM25 on all three metrics.

*What extra information would change my choice?* The table above shows the costs on a
5,183-document corpus, where everything is cheap. Several things would matter at scale:

- **Query latency without a GPU.** Encoding each query with a 300M-parameter model on a CPU
  is far slower than a BM25 lookup. I did not measure per-query latency. If it exceeded the
  budget, BM25 (or a BM25 first pass with EmbeddingGemma re-ranking only the top candidates)
  would be the better trade.
- **Index memory.** At 768 dimensions in float32, EmbeddingGemma's vectors take 2× the memory
  of MiniLM's 384, and 6× the custom model's 128. That is 16 MB here, but about 31 GB for
  10 million documents.
- **Re-indexing cost.** If the corpus changes often, BM25 rebuilds in seconds. A dense index
  must re-encode every new document, which took 5+ minutes for EmbeddingGemma here, including
  the first download.
- **Training cost vs. benefit.** LoRA cost 8.4 minutes of GPU time for +0.027 nDCG and still
  lost to BM25. The custom model cost 6.2 minutes and finished last. EmbeddingGemma needed no
  training at all. On this data, using a stronger pretrained model beats training a weaker
  one.
- **Access and licensing.** EmbeddingGemma requires accepting Google's terms on Hugging Face.
  If a deployment could not use it, the choice would fall back to BM25.

**2. These checkpoints were selected using this validation set, and results come from one
training run. Public pretraining overlap with SciFact cannot be ruled out. Freeze choices
before using the official test set for a final evaluation.**

These caveats affect the comparison in specific ways:

- **The trained models get an optimistic estimate.** The custom model and LoRA report their
  *best* epoch on these same 162 claims. BM25, TF-IDF, MiniLM and EmbeddingGemma had nothing
  tuned on them. For LoRA, the best epoch scored 0.669, but its mean across all 20 epochs was
  0.656 and its last epoch was 0.668. Picking the maximum adds roughly 0.01, about half the
  size of LoRA's gain over MiniLM. The improvement probably holds, since nearly every epoch
  beat MiniLM, but its size is overstated.
- **One run gives no error bars.** Another student's run of the same notebook reported nDCG
  of 0.574 (custom) and 0.664 (LoRA), against my 0.571 and 0.669. That variation is small
  compared with the large gaps (EmbeddingGemma vs. everything else, BM25 vs. the small
  neural models), so I trust those rankings. It is similar in size to the smaller gaps
  (LoRA vs. MiniLM, TF-IDF vs. MiniLM). Those would need several seeds and a paired test
  on per-query scores before I relied on them.
- **The pretrained models may have seen SciFact.** SciFact has been public since 2020 and is
  part of the BEIR benchmark. MiniLM was trained on a large collection of sentence pairs that
  includes scientific-paper data. EmbeddingGemma's training data is not fully disclosed. Part
  of EmbeddingGemma's 0.905 could come from having seen these abstracts or similar claims.
  BM25, TF-IDF and the custom model cannot benefit from that, so the gap between pretrained
  and from-scratch methods may be inflated.
- **What I would freeze before the official test.** The method or methods to report, every
  hyperparameter (BM25's `k1`/`b`, LoRA rank, learning rate), and the exact checkpoint files.
  Then I would download the official SciFact test judgments (`qrels/test.tsv`, which this
  notebook deliberately does not use) and evaluate each frozen system **once**, with no
  changes afterwards.

### Reproduce

From `homework_2/`:

```bash
uv sync --locked
uv run hf auth login        # after accepting the EmbeddingGemma terms on Hugging Face
uv run jupyter nbconvert --to notebook --execute text_ir/teaching.ipynb \
    --output teaching.executed.ipynb --output-dir artifacts/teaching \
    --ExecutePreprocessor.timeout=-1
```

## Part 2: Vision retrieval

I ran every cell of `homework_2/vision_ir/teaching.ipynb` (from the `homework-2-vision-ir`
branch) on the same WSL2 machine. The RTX 4050 has only 6 GB, but one model at a time fit.
The run took about 21 minutes after 23 minutes of downloads. My
[`summary.csv`](summary.csv):

| Model | Params (M) | Embedding time (s) | Task 1 mAP | Task 1 P@1 | Task 2 P@1 | Task 1 mAP, standardized |
|---|---|---|---|---|---|---|
| ViT | 86 | 36 | 0.797 | 0.914 | 0.864 | 0.804 |
| ConvNeXt | 88 | 39 | **0.888** | **0.962** | 0.881 | **0.892** |
| DINOv2 | 87 | 53 | 0.877 | 0.950 | **0.895** | 0.879 |
| I-JEPA | 631 | 186 | 0.532 | 0.732 | 0.764 | 0.571 |
| V-JEPA 2 | 304 | 112 | 0.497 | 0.709 | 0.602 | 0.539 |
| DiT | 709 | 727 | 0.378 | 0.588 | 0.681 | 0.471 |

Task 1 mAP by query domain:

| Model | Landmarks | Nature | Sketches | Objects | Products |
|---|---|---|---|---|---|
| ViT | 0.941 | 0.863 | 0.682 | 0.593 | 0.905 |
| ConvNeXt | 0.960 | **0.912** | 0.856 | **0.775** | 0.935 |
| DINOv2 | **0.982** | 0.868 | **0.898** | 0.703 | **0.936** |
| I-JEPA | 0.769 | 0.456 | 0.293 | 0.319 | 0.823 |
| V-JEPA 2 | 0.679 | 0.422 | 0.292 | 0.350 | 0.742 |
| DiT | 0.644 | 0.172 | 0.147 | 0.203 | 0.723 |

### Discussion

**1. Which domains are easy for every model, and which separate them? What did the wrong
results share with the query?**

**Landmarks and Products** are easy for everyone. Even DiT, the weakest model, scores 0.64
and 0.72 there, and the three strongest models are all above 0.90. These are instance
domains photographed from similar viewpoints: the same building facade, or the same product
on a plain background. Even low-level appearance is enough to match them.

**Nature, Sketches and Objects** separate the models. Their scores span 0.17–0.91,
0.15–0.90 and 0.20–0.78. Objects is hard even for the winner (ConvNeXt, 0.775), because the
same physical object appears on very different backgrounds and in different poses.

The example rankings show what the mistakes share with the query:
- **Nature (a dragonfly on bare branches against a blue sky).** ConvNeXt and DINOv2 return
  five dragonflies of the same species, even on green or brown backgrounds. ViT, I-JEPA,
  V-JEPA 2 and DiT all return *birds on bare branches against a blue sky*. They matched the
  **background and layout**, not the small animal.
- **Objects (a toy giraffe with a teal ring on a red mat).** ViT, ConvNeXt and DINOv2 find
  the same toy on grey stone and green leaves. DiT returns red and pink things (a T-shirt with
  pink sleeves, a red box, a Canadian flag), matching **color**. I-JEPA mixes two correct
  hits with objects on pink backgrounds.
- **Landmarks (a statue in front of a palace).** The top three return the palace. I-JEPA
  returns golden Buddhist statues, matching the **foreground subject's shape and meaning**
  rather than the landmark. V-JEPA 2 returns other large European buildings, the right
  **category** but the wrong place. DiT returns unrelated scenes with similar tree, sky and
  stone **textures**.

Weaker models fail in a consistent direction: from meaning (the same species or object),
to category, to layout and background, to raw color and texture.

**2. Does the Sketches column show an advantage for the label-trained models? How could
these overlaps affect the comparison?**

Only partly. ConvNeXt, trained on labels, scores 0.856 on Sketches. But ViT, also
label-trained, scores only 0.682, and **DINOv2, trained without labels, is the best at
0.898**. DiT saw ImageNet labels as an input and is the worst (0.147). Labels alone don't
explain the column. What the strong models share is an objective that makes the *whole-image*
vector invariant to appearance: a class label for every crop, or DINOv2's matching of
differently augmented views. The JEPA models (0.29) and DiT (0.15) lack this, so they fall
back on stroke texture and the white paper background, which every sketch shares.

The overlaps make the comparison a mix of "objective" and "training data close to the test
domain":
- Sketches groups *are* ImageNet classes. ViT and ConvNeXt were explicitly trained to
  separate exactly these categories, which favors them on this domain.
- DINOv2's training images were partly chosen by similarity to retrieval datasets such as
  Google Landmarks. That probably helps explain its Landmarks lead (0.982, the best cell in
  the table). It may even have seen near-duplicates of these photos.
- If test images or near-copies appeared in any model's pretraining set, that model is
  partly being tested on memory, not generalization.

So the gap between the top three and the rest is too large to be explained by overlap. Small
differences within the top three, such as DINOv2 vs. ConvNeXt on a single domain, should not
be read as evidence that one objective is better.

**3. In Task 2, name one result that the augmentation table predicts and one that it does
not. When ViT, ConvNeXt, or DINOv2 miss, what do they usually return instead, and how is
that different for the JEPA models and DiT?**

*Predicted:* DINOv2 trained with random grayscale and hue jitter, and it scores a perfect
**1.000 on both grayscale and hue shift**. V-JEPA 2 never trained with blur, and blur almost
completely breaks it (**0.112**). DiT trained on a fixed center crop and is the weakest on
the 40% crop (**0.648**). No model trained on pixelation, and pixelate is the hardest edit
for every model (0.13–0.62).

*Not predicted:* **I-JEPA's training turns flips off, yet it finds 94.4% of flipped
originals.** Its features are already roughly symmetric without flip augmentation. Also,
**JPEG at quality 8** was in no model's augmentation list, yet ViT, ConvNeXt and DINOv2 score
0.96–0.97. And V-JEPA 2 *did* train with flips but scores only 0.816 on them, the lowest of
the six.

*What the misses return:* when ViT, ConvNeXt or DINOv2 miss, the top result is usually one of
the original's 9 **group-mates** (67%, 61% and 75% of misses). They recognized the object or
place but couldn't tell this exact photo from other photos of it, which is a "near miss" for
a copy-detection task. For I-JEPA, V-JEPA 2 and DiT, only **29%, 28% and 24%** of misses are
group-mates. Most of their misses are unrelated images: the edit destroyed what the vector
encoded about the content, not just the fine detail.

**4. Where does each depth curve peak? Why might a model trained to denoise or to predict
hidden regions not put its best features in its last layer? ViT's and DINOv2's last points
sit below their Task 1 scores: what does that say about pooling?**

*Peaks:*
- ViT, DINOv2 and ConvNeXt peak at their **last** block or stage (0.691, 0.718, 0.860).
- I-JEPA peaks at **block 28 of 32** (0.590 vs. 0.541 at the end).
- V-JEPA 2 peaks at **21 of 24** (0.512 vs. 0.497).
- DiT peaks exactly in the **middle, block 14 of 28** (0.378), then declines (0.351 at the
  end).

*Why not the last layer:* a denoiser's final blocks must output a pixel-level noise
prediction, so they specialize back toward local, spatial detail. The most abstract,
"what is in the image" representation sits in the middle, where the network has compressed
the input before reconstructing it. This is the DDAE observation the notebook follows. For
I-JEPA and V-JEPA 2, the encoder's last blocks feed a predictor that must reconstruct the
embeddings of specific hidden patches. The final layers therefore become specialized for
that position-by-position prediction, and slightly earlier layers hold the more general
features.

*Pooling:* for ViT and DINOv2, the patch-average at the last block (0.691 and 0.718) is
well below the **CLS token** used in Section 5 (0.797 and 0.877). Both models apply their
training loss to the CLS token: ViT's classifier reads it, and DINOv2's image-level loss uses
it. So the global summary lives there. The patch tokens keep local information, and averaging
them mixes in background patches. The gap is largest for DINOv2 (0.16) because its patch
tokens are explicitly trained for local detail. **How you pool is part of the model**:
comparing models with the wrong pooling would understate them.

**5. DiT's raw vectors have an average cosine near 1, yet standardizing changed no model's
rank. What does that say about why DiT trails? Using the embedding times in the summary,
what did the extra parameters buy?**

DiT's vectors are extremely crowded (average cosine 0.995), so every image looks nearly
identical to cosine similarity. Standardizing helps DiT more than any other model
(0.378 → 0.471, +0.093, vs. at most +0.007 for the top three). Crowding was a real problem.
But DiT stays last, and still far below V-JEPA 2 (0.539) and the top models (around 0.89).
This means crowding is **not** the main reason DiT trails. Standardizing removes a shared
offset, but it can't add information the features don't contain. DiT's middle-layer tokens
encode texture and color much more than group identity, as the example rankings showed.

The extra parameters **bought nothing for retrieval**:

| | Params | Embedding time (2,250 images, my GPU) | Task 1 mAP | Task 2 P@1 |
|---|---|---|---|---|
| DINOv2 | 87M | 53 s | 0.877 | 0.895 |
| I-JEPA | 631M (7.3×) | 186 s (3.5×) | 0.532 | 0.764 |
| DiT | 709M (8.2×) | 727 s (13.7×) | 0.378 | 0.681 |

I-JEPA and DiT cost 3.5× and 13.7× more time per image and are worse on every metric. DiT is
especially slow because each image also goes through a VAE encoder and a noisy denoising
pass. Their parameters were spent on their own objectives, generating images or predicting
hidden embeddings, which don't produce a searchable whole-image vector. For retrieval, the
**training objective and pooling** matter far more than model size.

*Caveat:* this is a 1,250-image slice with one fixed setting per model. Differences of about
0.01, such as ConvNeXt vs. DINOv2 on Task 1, are within noise. Only the larger patterns
above should be trusted.

### Reproduce (Part 2)

From `homework_2/` on the `homework-2-vision-ir` branch:

```bash
uv sync --locked
uv run python -m vision_ir.prefetch
uv run jupyter nbconvert --to notebook --execute vision_ir/teaching.ipynb \
    --output teaching.executed.ipynb --output-dir artifacts/vision --ExecutePreprocessor.timeout=-1
```
