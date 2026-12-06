# Homework 2

## Part 1. Text retrieval

[Executed text notebook with outputs](text-ir/teaching.executed.ipynb) · [Detailed report](text-ir/REPORT.md) · [Exact scores](text-ir/comparison.csv)

### Which method would I choose for finding one good result?

I would choose **EmbeddingGemma** based on this run. It scored highest on **MRR@10**, which measures how early the first relevant paper appears. Each claim earns 1 divided by that paper's position, or zero if there is no relevant result in the first ten. EmbeddingGemma's average was **0.8799**.

### Which method would I choose for recovering the known evidence?

I would also choose **EmbeddingGemma**. Its **Recall@10** means that, averaged across claims, it recovered **98.8%** of the labeled evidence within the first ten results.

It also led on **nDCG@10**, which rewards finding relevant papers and placing them early. Together, these measures support its use both for a reader seeking one useful paper and for someone gathering several pieces of evidence.

### Did LoRA improve all three scores?

**Yes.** With LoRA enabled, MiniLM found more known evidence, brought the first relevant paper forward on average, and improved the overall ordering.

| What improved | MiniLM | MiniLM with LoRA |
|---|---:|---:|
| First useful result, MRR@10 | 0.6094 | 0.6343 |
| Known evidence found, Recall@10 | 0.7505 | 0.8194 |
| Overall ordering, nDCG@10 | 0.6420 | 0.6730 |

The largest gain was in evidence coverage, about **6.9 percentage points**.

### What information about time, memory, and training cost would affect the choice?

I would compare EmbeddingGemma with BM25, which came second on all three scores. The useful measurements would be the time to answer a new claim, memory for the model and stored paper representations, time to prepare newly added papers, and the cost of training again for a new subject.

The notebook's training and evaluation times include different amounts of setup and repeated validation. A direct comparison under the same search conditions would help decide whether EmbeddingGemma's quality gain is worth its cost for the intended application.

### How much confidence should we place in these results?

These scores come from one training run and one validation split. Also, public pretrained models may already have encountered SciFact material. While I have good confidence on these metrics, we will have better confidence if we evaluate on further data.

## Part 2. Vision retrieval

[Executed vision notebook with outputs](vision-ir/teaching.executed.ipynb) · [Detailed report](vision-ir/REPORT.md) · [Run summary](summary.csv)

### 1. Which image domains were easiest, and what did wrong matches share with the query?

**Products and Landmarks were the strongest domains for every model.** Nature and Sketches showed the widest differences between models.

The example rankings show how a search can follow a shared visual detail to the wrong image.

- **Landmarks.** A statue stood in front of the queried building. I-JEPA returned a different statue, while the strongest models found the building from other views.
- **Nature.** ViT matched a dragonfly among branches against a blue sky to a bird on a branch. The background and layout were similar.
- **Objects.** DiT matched a toy on a red surface to red clothing and packaging. Color appeared to be a shared cue.

### 2. Did models trained with labels have an advantage on Sketches? How could training overlap affect the comparison?

**The Sketches results gave no consistent advantage to all the models that used labels.** DINOv2 scored highest despite learning without class labels. ConvNeXt also did well, while ViT and DiT scored lower.

The sketch groups use ImageNet categories, which ViT and ConvNeXt learned to predict. DiT received those labels during its training too. All six models also saw ImageNet images in some form, and DINOv2's training collection was assembled partly using similarity to retrieval datasets such as Google Landmarks.

That familiarity could help with these images or categories. This run cannot establish whether exact evaluation images appeared in training or measure how much the overlap affected the scores.

### 3. Which edited-image result was expected, which was surprising, and what happened when the models missed?

**DINOv2's color robustness was expected.** Its training used grayscale and color changes, and it found every original after both edits in this run.

**Robustness to heavy JPEG compression was a surprise.** The notebook's training table lists no model as explicitly using that edit, yet all six recovered most originals. Pixelation, which turns the image into coarse blocks, was much harder.

When ViT, ConvNeXt, and DINOv2 missed the exact source photo, they usually still returned another image from its group. The JEPA models and DiT usually returned an image outside that group. For example, about three-quarters of DINOv2's misses were still group mates.

### 4. Where did each depth curve peak, and what does the pooling comparison show?

A model processes images through stages called **blocks**. The notebook repeated Task 1 using representations from different stages. The best tested positions were as follows.

| Model | Best tested block or stage |
|---|---|
| ViT | Final block, 12 of 12 |
| ConvNeXt | Final stage, 4 of 4 |
| DINOv2 | Final block, 12 of 12 |
| I-JEPA | Block 28 of 32 |
| V-JEPA 2 | Block 21 of 24 |
| DiT | Block 14 of 28 |

The later blocks can specialize in the model's original learning task, such as predicting hidden regions or removing noise. Earlier representations may preserve information that works better for whole-image matching.

**The pooling comparison shows that the learned whole-image summary worked better for image search than simply averaging the image's patches.** This held for both ViT and DINOv2 in our run.

These models describe small image regions, called patches, with lists of numbers. The depth curves average those lists to produce one search vector. The main Task 1 comparison instead uses an extra item in the model called the **CLS token**, which learns to collect information from across the picture.

Both methods use the final layer, but they combine its information differently. That difference explains why ViT's and DINOv2's last depth-curve points sit below their main Task 1 scores. **How we turn a model's output into a single search vector affects the search quality.** DINOv2's training explicitly teaches its CLS token to match different views of the same image, which helps explain why that summary is useful here.

### 5. Why did DiT trail, and what did the larger models buy?

DiT's vectors for different images pointed in almost the same direction. Their average cosine similarity was **0.995**, close to the maximum of one. The notebook tried **standardizing**, which subtracts each vector position's average across images and divides by its spread.

This raised DiT's search score from **0.378 to 0.471**, but the order of the six models stayed the same. Rescaling helped, and a substantial gap remained. The test leaves open what else accounts for that gap, including how DiT was trained and how its internal features were turned into search vectors.

I-JEPA and DiT had roughly seven to eight times DINOv2's model size. On this CPU run, they took about four and seven times as long to represent the images, respectively. Both scored lower on the two overall tasks. With these settings, the extra size and processing time gave no overall search advantage over DINOv2.
