# Homework 2 image search report

## The task and result

Imagine searching a photo collection with a picture of a bridge. You might want other pictures of the same bridge, or you might want the original of the exact picture you have after it has been cropped. This homework compares how well six existing image models handle both searches. I used the supplied comparison notebook, which runs the models as they were released, with their learned settings held fixed. [Homework instructions](../../../../homework_2/README.md) · [Starter notebook](../../../../homework_2/vision_ir/teaching.ipynb)

**ConvNeXt was best at finding more images of the same thing. DINOv2 was best at finding the original of an edited image.** ConvNeXt got the first match right 96.2% of the time on the first task. DINOv2 found the exact original first 89.5% of the time on the second.

## How a picture becomes a search result

**Prepare a collection of images.** The notebook uses 1,250 images from GPR1200, a benchmark collection for image search. They form 125 groups of ten. The groups belong to five image types, called *domains* in the assignment.

| Domain | Images belong to the same group when they show… |
|---|---|
| Landmarks | The same building or place. |
| Nature | The same species. |
| Sketches | Drawings of the same object class. |
| Objects | The same physical object. |
| Products | The same product for sale. |

**Turn each image into numbers.** Each model produces a list of numbers called a *vector* or *embedding*. The notebook stores these lists so it can reuse them. It also turns the picture being searched for, called the *query*, into a vector using the same model.

**Compare the query with every stored image.** The notebook uses *cosine similarity*, which treats two lists of numbers as directions. It scores them 1 when they point the same way. It sorts images by this score, putting the most similar first. Whether those results are useful depends on what the model learned to represent.

## What differs between the six models

All six models learned their settings before this homework. We held those settings fixed and compared their search results. Each learned from a different task, which may affect whether its vectors emphasize object identity, texture, color, or the arrangement of a scene.

| Model | What it learned before this homework | How the notebook uses it |
|---|---|---|
| ViT | Predict the labeled category of an image. | Use its special whole-image summary as the search vector. |
| ConvNeXt | Predict labeled categories using a network built around local image patterns. | Use its final combined image features. |
| DINOv2 | Match representations from a larger teacher model across different crops and edits of images. | Use its whole-image summary as the search vector. |
| I-JEPA | Predict the numerical representation of hidden areas from the visible part of a picture. | Average its final patch representations. |
| V-JEPA 2 | Predict representations of hidden regions across video frames. | Repeat a photo across two still frames and average its final patch representations. |
| DiT | Remove noise from compressed images as part of image generation. | Use averaged features from block 14 of its 28 processing blocks. |

A *feature* is information a model has calculated about an image. A *patch representation* is the information for a small area of the image. The whole-image summary and patch averaging are two ways to combine this information into one vector. Section 4 checks whether that choice affects retrieval.

DiT needs an additional preparation step. A *variational autoencoder*, or VAE, compresses each photo into a smaller grid of numbers. The notebook adds noise at step 100 of DiT's 1,000-step schedule and runs one denoising pass without specifying an object class. It takes internal features from that pass for the search. The representation includes the VAE's contribution as well as DiT's.

The notebook resizes and center-crops inputs to 224 pixels per side for most models, or 256 for V-JEPA 2 and DiT. It scales colors the way each model expects. These models differ in training data and size as well as learning task, so the comparison tests the supplied setups together. [Exact model settings](../../../../homework_2/vision_ir/models.py) · [Notebook explanations](../../../../homework_2/vision_ir/teaching.ipynb)

## How I judged the searches

**Task 1 asks for more images of the same thing.** Every one of the 1,250 images is used as a query. The other nine members of its group are correct matches. The query itself is excluded from its search results. For a landmark, a correct match is another view of that place. For Nature, a correct match is another picture of the species. Each query competes with all 1,249 remaining images across every domain.

**Task 2 asks for the exact original.** The notebook takes the first image in each of the 125 groups and makes eight edited versions. This gives 1,000 queries. Each edited query searches the original 1,250 images, and only its own source image is correct.

For example, if a cropped bridge photo retrieves a different photo of the same bridge, it succeeds at recognizing the place. For Task 2, that is a wrong result because the task requires the exact source photo. This explains why the notebook also checks what the wrong results were.

| Score | How it is counted | How to read it |
|---|---|---|
| **P@1**, precision at one | Count searches whose first result is correct and divide by the total searches. | A score of 0.90 means nine in ten searches put a correct result first. |
| **mAP**, mean average precision | For each query, calculate the fraction of results that are correct at every correct match's position. Average those fractions, then average across queries. | Rewards putting the full group of correct images early. A perfect ranking scores 1. |
| **Group-mate share among Task 2 misses** | Among queries whose top result is wrong, count how often it is still in the source image's group. | Shows whether a failed exact-photo search at least found the same object or class. |

To see how mAP works, imagine only two images are relevant and they appear first and third. At the first correct result, 1 out of 1 results is relevant. At the second correct result, 2 out of 3 are relevant. The query's score is their average, about 0.83. Task 1 has nine relevant images per query, so the same calculation averages across their nine positions. [Scoring code](../../../../homework_2/vision_ir/evaluate.py) · [Task definitions](../../../../homework_2/vision_ir/tasks.py)

## What the run produced

I ran all 24 cells on PACE ICE in job `7576744`, which finished in **31 minutes 24 seconds**. The compatible GPU request was still queued when the 16-core CPU job started. All six models processed the same 2,250 images, including the edited queries. Model size counts learned values in millions (M). The last column times how long each model needed to turn the images into vectors on this CPU run. [Exact notebook summary](../summary.csv)

| Model | Task 1 mAP | Task 1 P@1 | Task 2 P@1 | Model size | Time to build vectors |
|---|---:|---:|---:|---:|---:|
| ViT | 0.797 | 0.914 | 0.864 | 86M | 95 s |
| ConvNeXt | **0.888** | **0.962** | 0.881 | 88M | 96 s |
| DINOv2 | 0.877 | 0.950 | **0.895** | 87M | 101 s |
| I-JEPA | 0.532 | 0.732 | 0.763 | 631M | 431 s |
| V-JEPA 2 | 0.497 | 0.710 | 0.602 | 304M | 303 s |
| DiT | 0.378 | 0.588 | 0.680 | 709M | 724 s |

## What the results tell us

### 1. Which images were easiest, and what did wrong matches share?

**First, check whether the overall scores hide different strengths.** The overall table averages across five image domains. A model can do well overall and still struggle on one of them. I therefore compared the Task 1 mAP for each domain.

Products and Landmarks were the two strongest domains for every model. Even the weakest Products score was **0.723**. Nature and Sketches produced the largest gaps between the strongest and weakest models, about **0.74** and **0.75** respectively. The domain scores are below.

| Model | Landmarks | Nature | Sketches | Objects | Products |
|---|---:|---:|---:|---:|---:|
| ViT | 0.941 | 0.863 | 0.682 | 0.593 | 0.905 |
| ConvNeXt | 0.960 | **0.912** | 0.856 | **0.775** | 0.935 |
| DINOv2 | **0.982** | 0.868 | **0.898** | 0.703 | **0.936** |
| I-JEPA | 0.769 | 0.456 | 0.292 | 0.319 | 0.824 |
| V-JEPA 2 | 0.679 | 0.422 | 0.292 | 0.350 | 0.742 |
| DiT | 0.644 | 0.172 | 0.146 | 0.203 | 0.723 |

**Then inspect what the wrong results share with the query.** The notebook shows each model’s top five matches for three queries. Green borders mark correct matches and orange borders mark mistakes.

- **Landmarks.** In a photo with a statue in front of a cream building with red trim, ViT, ConvNeXt, and DINOv2 filled the top five with views of the correct building. I-JEPA's first four results showed a different gold statue. The most prominent subject in the query could draw a search toward the right kind of object at the wrong place.
- **Nature.** The query showed a small dragonfly among branches against a blue sky. ViT put a bird on a branch first, sharing the query's background and layout. ConvNeXt and DINOv2 returned five correct dragonfly images each, including images on green plants.
- **Objects.** The query showed a spotted toy with a turquoise ring on a red surface. DiT returned a red-sleeved shirt and red packaging first. I-JEPA put a correct picture first and then a key ring on a pink-red background. The shared colors stood out among the mistakes, while ConvNeXt, DINOv2, and ViT found the toy across several backgrounds.

These examples suggest that a prominent background, color, or foreground object can pull results away from the required group. The notebook deliberately chose queries with the widest performance gaps. The examples illustrate particular failures, while the domain table measures all queries in the slice.

### 2. Did learning from labels help on sketches?

**Why this is a useful question.** ImageNet is a large image collection with category labels. ViT and ConvNeXt learned to predict those labels, and the Sketches groups use ImageNet classes. That could give them practice with the exact distinctions the sketch search requires. DiT also received ImageNet labels during its denoising training.

**Compare the actual sketch scores.** ConvNeXt reached **0.856** and ViT **0.682**. DINOv2 led at **0.898** after learning without class labels. DiT scored **0.146** here, with the notebook using its no-class input during the search. This pattern gives no consistent advantage to all three models that used labels. Other differences in training and representation also matter.

**Account for familiarity with the evaluation material.** All six models learned from ImageNet images in some form. DINOv2's training collection was also assembled partly by finding images similar to retrieval datasets such as Google Landmarks. A model could therefore benefit from familiar categories, related scenes, or related images before this homework begins. This experiment cannot establish whether exact evaluation images were present in training or measure how much the overlap affected the result.

### 3. Which edits were easy to ignore, and what happened when the search missed?

**Ask what each model learned to ignore during training.** An *augmentation* is an edit made to an image during training. When a model is taught to treat an edited view and its source similarly, it may learn to ignore that edit during search. The notebook's eight edits are a horizontal flip, a 40% crop, grayscale, a color shift, blur, heavy JPEG compression, pixelation, and a 90-degree rotation.

**An expected result was DINOv2's color robustness.** Its training used grayscale and mild color changes. On this run, it found the original first for all **125/125 grayscale queries** and all **125/125 color-shift queries**. Both edits alter appearance while retaining much of the original structure.

**A result beyond the listed training edits was JPEG robustness.** The notebook's training table lists no model as explicitly using JPEG corruption, yet every model found at least **81.6%** of those originals first. In comparison, turning the image into coarse blocks, called pixelation, was difficult. Even the best model found only **61.6%** of those originals first. These observations show that robustness can carry beyond the particular edits listed for training, and some kinds of corruption remove more useful detail than others.

**Look at the failures as well as the success rate.** A wrong first result could still show the same object or species, or it could belong to another group. The table counts the first possibility among the misses only.

| Model | Task 2 searches that missed the source | Misses whose first result was in the source's group |
|---|---:|---:|
| ViT | 136/1,000 | 66.9% |
| ConvNeXt | 119/1,000 | 61.3% |
| DINOv2 | 105/1,000 | 75.2% |
| I-JEPA | 237/1,000 | 29.1% |
| V-JEPA 2 | 398/1,000 | 27.4% |
| DiT | 320/1,000 | 24.4% |

For DINOv2, 75.2% refers to its **105 failed searches**. It says that those misses often still found another member of the right group. The two JEPA models and DiT more often landed outside the source's group when they missed. The full edit-by-edit results are saved in the executed notebook and `task2_find_original.csv` in the run folder.

### 4. Where in the models were the best features?

**Check an assumption behind using the final output.** A model processes an image through a sequence of stages, called *blocks*. Its last stage is the most processed representation, but the stage most useful for its training task may differ from the stage most useful for image search.

The notebook tested eight sampled depths in each Transformer and the four stages of ConvNeXt. At each depth, it averaged the representations across image locations into a vector and repeated Task 1. It held the images and scoring rule fixed while changing where it took the vector from.

**Read the peak as the best tested stage.** ViT, ConvNeXt, and DINOv2 peaked at their last sampled stage. I-JEPA and V-JEPA 2 peaked a few blocks before the end. DiT peaked halfway through.

| Model | Best sampled block or stage | mAP there | mAP at the end of the depth curve |
|---|---:|---:|---:|
| ViT | 12 of 12 | 0.691 | 0.691 |
| ConvNeXt | 4 of 4 | 0.860 | 0.860 |
| DINOv2 | 12 of 12 | 0.718 | 0.718 |
| I-JEPA | 28 of 32 | 0.589 | 0.541 |
| V-JEPA 2 | 21 of 24 | 0.512 | 0.497 |
| DiT | 14 of 28 | 0.378 | 0.351 |

**Why could an earlier stage work better?** A model's final stages can become specialized in predicting a hidden representation or removing noise. An earlier stage may preserve shape or identity information in a form better suited to matching whole images. The measured curves are consistent with that explanation, although the experiment does not isolate its cause. An untested stage between the sampled ones could also score higher.

**Also check how the pieces are combined.** *Pooling* means making one vector from information across the image. The depth curves average patch representations. The main Task 1 comparison uses a special whole-image summary, called the *CLS token*, for ViT and DINOv2.

| Model | Average final patch representations | Whole-image summary used in Task 1 |
|---|---:|---:|
| ViT | 0.691 | 0.797 |
| DINOv2 | 0.718 | 0.877 |

**The comparison shows that using the learned whole-image summary worked better for retrieval than averaging the patches, for both ViT and DINOv2 in this run.** Both columns use the final layer. The difference is how that layer's information becomes one search vector. This accounts for the gap between their last depth-curve points and their main Task 1 scores.

DINOv2 applies its whole-image matching objective to the CLS token during training, which helps explain its advantage here. Choosing how to summarize the output is therefore part of choosing an effective search setup. ConvNeXt's final stage average is also processed differently from its main combined output, giving 0.860 in the depth test and 0.888 in Task 1.

### 5. Why did DiT trail, and what did larger models buy?

**Test whether DiT's vectors are too similar to one another.** Search depends on telling images apart. The average cosine similarity between different images was **0.995** for DiT, close to the maximum of 1. Its vectors generally pointed in nearly the same direction. That raised the question of whether a shared background pattern in the numbers was making useful differences harder to compare.

**Try a simple adjustment without training.** *Standardizing* adjusts each position in the vector across the gallery images. For that position, the notebook subtracts the gallery average and divides by the standard deviation, a measure of how much its values vary. It applies those same gallery-based adjustments when preparing comparisons. No relevance labels are used.

For example, if one position is usually near 100 and varies little across images, subtracting its average removes that common offset. Dividing by its spread changes its scale relative to the other positions. The notebook then repeats Task 1 with the adjusted vectors.

| Model | Original Task 1 mAP | Task 1 mAP after standardizing |
|---|---:|---:|
| ViT | 0.797 | 0.804 |
| ConvNeXt | 0.888 | 0.892 |
| DINOv2 | 0.877 | 0.879 |
| I-JEPA | 0.532 | 0.571 |
| V-JEPA 2 | 0.497 | 0.539 |
| DiT | 0.378 | 0.471 |

DiT gained the most, about **0.093 mAP**, and the order of the six models stayed the same. The adjustment helped make its features more useful for this search. It still trailed DINOv2's adjusted score of **0.879** by a large margin. This one adjustment leaves open what else explains the gap, including the training objective and the way the notebook extracts DiT's features.

**Check whether larger models bought better search quality.** *Parameters* are learned values in a model. I-JEPA has about **7.3 times** DINOv2's parameter count, and DiT about **8.1 times**. The reported DiT size includes the VAE encoder used to prepare its input. On this CPU run, representing all 2,250 images took **431 seconds** for I-JEPA and **724 seconds** for DiT, compared with **101 seconds** for DINOv2. Those are about **4.3 times** and **7.2 times** its processing time.

Both larger models had lower overall scores on both tasks. There were specific strengths, such as I-JEPA finding **96.0%** of blurred originals, compared with DINOv2's **94.4%**. With the tested settings, the added size and processing time gave no overall retrieval advantage over DINOv2.

## Which setup I would choose and how far the result goes

For finding other images of the same thing, I would choose **ConvNeXt**, which led both Task 1 measures. For identifying the original of an edited picture, I would choose **DINOv2**, which led Task 2 overall. The edit-by-edit differences matter if a real application mainly handles one kind of damage, such as blur.

These results cover one 1,250-image slice with one fixed setup per model. They do not measure variation across different image samples. The models also differ in training data, input size, and how their vectors are produced. Those differences could affect the results, and this comparison does not isolate their individual effects. The notebook also notes that the public I-JEPA weights differ from the slowly averaged target weights used in its paper's evaluation. The measured score describes the public setup used here.

## Where to find the supporting work

The submitted [executed notebook](teaching.executed.ipynb) preserves the code and outputs from this run. The starter notebook and its supporting code run from the repository’s `homework_2/` directory.

The run saved the complete notebook with all three example rankings, full edit results, and depth curves. It also saved cell timings, cached image vectors, and the raw tables in the PACE folder below. The submission includes the run's exact summary CSV. [Run summary](../summary.csv)

```text
~/scratch/homework-2/vision-ir/cpu-20261205-Y07mUHZr/homework_2/artifacts/vision/
```
