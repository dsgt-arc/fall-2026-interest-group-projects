# Fashion-MNIST homework report

## The task

Fashion-MNIST is a collection of small grayscale clothing images. Each image belongs to one of ten categories, such as a shirt, a bag, or a sneaker. The starter project trains a model to make a new image from a short request like “a sneaker.” I ran the starter training on PACE, compared it with the supplied model, then continued training to see whether it improved on images it had never trained on. [Starter project](../../../../homework_1/fashion-fm/README.md)

## How the model works

1. **Learn from noisy clothing images.** The starter trains on 60,000 labeled images. It mixes random visual noise with a training image and asks the model to predict the change that would move the mixture toward the clothing image. This way of learning is called *flow matching*.
2. **Make a new image.** The tool maps a short request to one of the ten clothing categories. It starts with random noise and uses the model to change the pixels a little at a time, guided by the requested category.
3. **Save progress.** One pass through the training images is an *epoch*. A *checkpoint* saves the model and its training progress so it can generate images later or resume training. I saved pictures made from the same starting noise so that changes across epochs would be easier to see. [Starter training and generation](../../../../homework_1/fashion-fm/README.md)

## How I judged it

| What I checked | How I counted it |
|---|---|
| **Did it learn from training?** | I tracked training loss, which measures how far the model's predicted changes were from the intended changes. Lower is better. |
| **Did it improve on images it had never trained on?** | I used the same 2,000 training images as a reference and a separate 2,000-image validation set to choose a checkpoint. I evaluated both groups with the same starting noise across checkpoints. Another 8,000 images were reserved to confirm the comparison between epoch 10 and the selected checkpoint. |
| **Did it generate the requested type of clothing?** | For each comparison, I generated 16 images per category with matched starting noise. A separate classifier, a model that assigns a clothing category to an image, checked how many of the 160 images matched the requested category. It correctly labeled about 89% of the real test images, so its scores are estimates. |
| **Did it reproduce training images almost exactly?** | I compared each generated image with the training set and counted very close pixel matches using a fixed cutoff. This check catches close copies within the generated sample. |

Overfitting would look like the model getting better on the images it trained on while getting worse on new images. I watched for that by comparing the training and validation curves. I used validation loss to choose the checkpoint and the generated images as a separate check of what the model was making. [Validation scores](holdout-scores.json) · [Checkpoint comparison](selected-checkpoint.json)

## What changed, and what happened

### 1. Train for ten passes through the data

The first job ran for **5m 31s** on an NVIDIA A100. Average training loss fell from **0.5288** after the first epoch to **0.2432** after the tenth. The sample grid shows clearer clothing shapes over those ten epochs. In a matched 160-image comparison, the classifier recognized the requested category in **158 images** from epoch 10 and **148 images** from the supplied model. The copy check found zero near-exact matches for either model. [Training log summary](train_metrics.csv) · [Supplied-model scores](validation-supplied.json) · [Epoch 10 scores](validation-ten-epoch.json)

| Epoch 1 | Epoch 10 |
|---|---|
| ![Ten clothing samples after epoch 1](samples-0001.png) | ![The same starting noise after epoch 10](samples-0010.png) |

### 2. Resume from epoch ten and train forty more epochs

I resumed the saved model and kept the same architecture and training images. I lowered the starting *learning rate*, which controls the size of each update to the model, from 0.0002 in the first run to 0.00005 in the continuation. The rate gradually fell to 0.00001. The second job ran on an NVIDIA L40S and finished in **11m 14s**, including the evaluation. [First-run settings](train-10.yml) · [Continuation settings](train-50.yml) · [PACE job script](job-50.sbatch)

I scored epoch 10 and every fifth checkpoint through epoch 50. Lower numbers mean more accurate predictions. [Full checkpoint scores](holdout-scores.json)

| Epoch | Error on the same 2,000 training images | Error on 2,000 validation images |
|---|---:|---:|
| 10 | 0.23890 | 0.24078 |
| 15 | 0.23286 | 0.23446 |
| 20 | 0.22824 | 0.23020 |
| 25 | 0.22535 | 0.22716 |
| 30 | 0.22336 | 0.22495 |
| 35 | 0.22176 | 0.22372 |
| 40 | 0.22067 | 0.22265 |
| 45 | 0.21991 | 0.22182 |
| 50 | **0.21939** | **0.22139** |

Training and validation error fell at every measured checkpoint, and the gap between them stayed small. The curve showed no sign of overfitting through epoch 50. The gains also slowed near the end. [Checkpoint comparison](selected-checkpoint.json)

### 3. Compare the images from epochs ten and fifty

In the second 160-image trial, both checkpoints were evaluated together on the same GPU with matched starting noise. The sample grids looked similar, and the classifier recognized the requested category in three more images at epoch 10. The lower error on real images gave epoch 50 an advantage on the training objective, while this small sample check favored epoch 10. [Paired image scores](selected-checkpoint.json)

| Measure | Epoch 10 | Epoch 50 |
|---|---:|---:|
| Error on the 8,000 confirmation images | 0.23978 | 0.22005 |
| Generated images recognized as the requested category | 157/160 | 154/160 |
| Near-exact copies of training images in the sample | 0 | 0 |

| Epoch 10 | Epoch 50 |
|---|---|
| ![Ten clothing samples from epoch 10](samples-0010.png) | ![Ten clothing samples from epoch 50](samples-0050.png) |

## Final outcome

I froze the homework at **epoch 50** because it had the lowest validation error, and its error on the separate confirmation set was about **8% lower** than at epoch 10. Epoch 10 remains the comparison point for generated images. The gains were slowing by epoch 50, and the sample check gave little reason to run more epochs for this homework.

The selected checkpoint is `homework_1/fashion-fm/outputs/fashion-fm-50/epoch-0050.pt` in the PACE working copy. Its SHA-256 fingerprint identifies the exact saved file. [Experiment files and reproduction steps](README.md)

```text
c428212098c584770dc4be84e84096ccd98a41740e7ee532d6a3c3977ec1fed9
```
