# Homework 2 image search report

## The task and result

Imagine searching a photo collection with a picture of a bridge. You might want other pictures of the same bridge, or you might want the original of the exact picture you have after it has been cropped. This homework compares how well six existing image models handle both searches. I used the supplied comparison notebook, which runs the models as they were released, with their learned settings held fixed. [Homework instructions](../../../../homework_2/README.md) · [Starter notebook](../../../../homework_2/vision_ir/teaching.ipynb)

**ConvNeXt was best at finding more images of the same thing. DINOv2 was best at finding the original of an edited image.** ConvNeXt got the first match right 96.2% of the time on the first task. DINOv2 found the exact original first 89.5% of the time on the second.

## How image search works

Each model turns a picture into a list of numbers called a *vector*. The notebook compares the list for the picture you search with to the lists for every picture in the collection. *Cosine similarity* treats the lists as directions and scores 1 when they point the same way. The most similar directions come first in the search results.

The six models learned different skills before this homework. ViT and ConvNeXt learned to name the type of object in an image. DINOv2 learned to give similar lists of numbers to different views of the same image. I-JEPA learned to predict the numbers that represent hidden areas of an image. V-JEPA 2 learned a similar task on video, so the notebook repeats each photo across two still frames. DiT learned to remove noise to generate images. Here it takes one step on a slightly noisy image and the search uses the information from block 14 of 28. The notebook crops the center of each image to 224 pixels per side for most models, or 256 for V-JEPA 2 and DiT. [Model details in the notebook](../../../../homework_2/vision_ir/teaching.ipynb)

## How I judged it

The notebook uses 1,250 images from GPR1200, split into 125 groups of ten across Landmarks, Nature, Sketches, Objects, and Products. All models search the same collection.

| Search task | What counts as a match | How it is scored |
|---|---|---|
| **1. Find the same thing** | The nine group mates of each query. Depending on the domain, a group might show one physical object or several examples of the same species. The query image itself is excluded. | **P@1** is how often the first result is correct. **mAP** also rewards ranking all of the correct results early. |
| **2. Find the original** | The one unedited source image. The notebook edits one source per group in eight ways, creating 1,000 queries. | **P@1** is how often the exact source comes first. Among misses, the notebook also counts how often the first result still belongs to the source's group. |

For Task 1, mAP stands for *mean average precision*. If the only correct pictures were first and third, the fractions of results that are correct at those two points would be 1/1 and 2/3. Averaging them gives that query about 0.83. The notebook then averages across all queries. A score of 1 means all correct matches come before every wrong match. [Scoring code](../../../../homework_2/vision_ir/evaluate.py) · [Task definitions](../../../../homework_2/vision_ir/tasks.py)

## What happened

I ran all 24 cells on PACE ICE in job `7576744`, which finished in **31 minutes 24 seconds**. The compatible GPU request was still queued when the 16-core CPU job started. All six models processed the same 2,250 images, including the edited queries. Model size counts learned values in millions (M). The last column times how long each model needed to turn the images into vectors on this CPU run. [Exact notebook summary](../summary.csv)

| Model | Task 1 mAP | Task 1 P@1 | Task 2 P@1 | Model size | Time to build vectors |
|---|---:|---:|---:|---:|---:|
| ViT | 0.797 | 0.914 | 0.864 | 86M | 95 s |
| ConvNeXt | **0.888** | **0.962** | 0.881 | 88M | 96 s |
| DINOv2 | 0.877 | 0.950 | **0.895** | 87M | 101 s |
| I-JEPA | 0.532 | 0.732 | 0.763 | 631M | 431 s |
| V-JEPA 2 | 0.497 | 0.710 | 0.602 | 304M | 303 s |
| DiT | 0.378 | 0.588 | 0.680 | 709M | 724 s |

## Discussion answers

### 1. Which images were easiest, and what did wrong matches share?

Products and Landmarks were the easiest categories for every model. Even the weakest Products score was **0.723**. The gap between the best and weakest model was largest for Nature (about **0.74**) and Sketches (about **0.75**). The table uses mAP, so it rewards finding the whole set of correct pictures early.

| Model | Landmarks | Nature | Sketches | Objects | Products |
|---|---:|---:|---:|---:|---:|
| ViT | 0.941 | 0.863 | 0.682 | 0.593 | 0.905 |
| ConvNeXt | 0.960 | **0.912** | 0.856 | **0.775** | 0.935 |
| DINOv2 | **0.982** | 0.868 | **0.898** | 0.703 | **0.936** |
| I-JEPA | 0.769 | 0.456 | 0.292 | 0.319 | 0.824 |
| V-JEPA 2 | 0.679 | 0.422 | 0.292 | 0.350 | 0.742 |
| DiT | 0.644 | 0.172 | 0.146 | 0.203 | 0.723 |

- **Landmarks.** In a photo with a statue in front of a cream building with red trim, ViT, ConvNeXt, and DINOv2 filled the top five with views of the correct building. I-JEPA's first four results showed a different gold statue. The most prominent subject in the query could draw a search toward the right kind of object at the wrong place.
- **Nature.** The query showed a small dragonfly among branches against a blue sky. ViT put a bird on a branch first, sharing the query's background and layout. ConvNeXt and DINOv2 returned five correct dragonfly images each, including images on green plants.
- **Objects.** The query showed a spotted toy with a turquoise ring on a red surface. DiT returned a red-sleeved shirt and red packaging first. I-JEPA put a correct picture first and then a key ring on a pink-red background. The shared colors stood out among the mistakes, while ConvNeXt, DINOv2, and ViT found the toy across several backgrounds.

The notebook picked examples with the widest performance gaps, so use the table to judge how common the differences are across all images.

### 2. Did learning from labels help on sketches?

Sketches use the same class names as ImageNet, the dataset whose labels ViT and ConvNeXt learned to predict. ConvNeXt did well at **0.856**, and ViT reached **0.682**. DINOv2 led at **0.898** after learning without class labels. DiT received labels while learning to remove noise and scored **0.146** here, with the notebook using its no-class setting during the search. The difference between these results suggests that familiarity with labels is only one factor.

All six models learned from ImageNet images in some form. DINOv2's training set was also built partly by looking for images similar to retrieval collections such as Google Landmarks. Familiar classes or related images could give a model a head start on Sketches or Landmarks. The experiment gives no way to tell whether any exact evaluation image appeared in training or how much familiarity affected the scores.

### 3. Which edits were easy to ignore, and what happened when the search missed?

DINOv2 trained on grayscale and mild color changes. It recovered all **125 of 125** originals both when colors were removed and when colors were shifted, which fits that training recipe. Heavy JPEG compression was a surprise. The notebook's training table lists no model as explicitly using it, yet all six found the original first at least **81.6%** of the time. Turning images into coarse blocks, called pixelation, was harder. Even the best result was **61.6%**.

Among searches that missed the exact original, the first result was still from its group most of the time for **ViT (66.9%)**, **ConvNeXt (61.3%)**, and **DINOv2 (75.2%)**. The corresponding shares were **29.1% for I-JEPA**, **27.4% for V-JEPA 2**, and **24.4% for DiT**. So a DINOv2 miss was often another picture of the right object or class. A DiT miss usually belonged to a different group.

### 4. Where in the models were the best features?

A *block* is one stage of processing in a model. The notebook took the information each tested stage had about small patches of the image and averaged it into a single vector. The two models trained to predict hidden areas peaked a few blocks before the end. DiT peaked halfway through.

| Model | Best sampled block or stage | mAP there | mAP at the end of the depth curve |
|---|---:|---:|---:|
| ViT | 12 of 12 | 0.691 | 0.691 |
| ConvNeXt | 4 of 4 | 0.860 | 0.860 |
| DINOv2 | 12 of 12 | 0.718 | 0.718 |
| I-JEPA | 28 of 32 | 0.589 | 0.541 |
| V-JEPA 2 | 21 of 24 | 0.512 | 0.497 |
| DiT | 14 of 28 | 0.378 | 0.351 |

A model's later stages can specialize in the task it was trained for, such as filling in a hidden region or removing noise. An earlier stage can retain shape or identity information that is useful for whole-image matching. These curves compare the sampled stages, so the exact peak could fall between them.

*Pooling* means combining information from different parts of the picture into one search vector. ViT and DINOv2 can also use a separate whole-image summary called the *CLS token*. Using that summary, their Task 1 scores were **0.797** and **0.877**, compared with **0.691** and **0.718** from averaging the final patch features. DINOv2 was trained to match whole-image views through its summary token, which helps explain why that token worked better for these searches.

### 5. Why did DiT trail, and what did larger models buy?

Different DiT images had an average cosine similarity of **0.995**, so their vectors generally pointed in almost the same direction. *Standardizing* adjusts each position in the vector across all images. It subtracts the average for that position and divides by its standard deviation, a measure of how much the values vary. This raised DiT's Task 1 mAP from **0.378 to 0.471**, the largest gain, and left the order of the six models unchanged. DINOv2 still reached **0.879** after the same adjustment. The test leaves open what else accounts for the gap.

*Parameters* are the learned values in a model. I-JEPA and DiT had about **7.3×** and **8.1×** as many parameters as DINOv2. On this run they took **431 s** and **724 s** to embed the images, about **4.3×** and **7.2×** DINOv2's **101 s**. Both scored lower on the two overall tasks. There were individual strengths, such as I-JEPA recovering **96.0%** of originals after blur, compared with DINOv2's **94.4%**. The larger models' extra processing did not translate into higher overall retrieval scores with the settings tested here.

## How far the results go

The rankings come from one set of 1,250 images and one fixed setup per model. The models differ in their training data, input image size, and how they make the final vector. Any of those differences could affect the scores. This comparison does not isolate their individual effects.

The executed notebook contains all three example rankings, the full edit table, and the depth curves. The run also saved cell timings, embedding caches, and the raw tables in PACE scratch. [Run summary CSV](../summary.csv)

```text
~/scratch/homework-2/vision-ir/cpu-20261205-Y07mUHZr/homework_2/artifacts/vision/
```
