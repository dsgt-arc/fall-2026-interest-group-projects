# Fashion-MNIST homework report

## The task and result

Fashion-MNIST is a collection of 28-by-28-pixel clothing images in shades of gray. Each image belongs to one of ten categories, such as a shirt, a bag, or a sneaker. The starter project trains a model to make a new image from a short request like “a sneaker.” I ran the starter training on PACE, compared it with the supplied model, then continued training to see whether it improved on images it had never trained on. [Starter project](../../../../homework_1/fashion-fm/README.md)

**I kept the model saved after 50 passes through the training data.** It made about 8% less prediction error than the 10-pass model on 8,000 unseen images. The small trial of generated pictures was close, with three more images matching the requested class at 10 passes.

## How the model works

1. **Learn from noisy clothing images.** The starter trains on 60,000 labeled images. It mixes random visual noise with a training image and asks the model to predict the change from the noise to the real image. This is called *flow matching*. The model is a small *U-Net*. It shrinks the image internally to gather context and expands it again to predict a change for each pixel.
2. **Make a new image.** The tool maps a short request to one of the ten clothing categories. It starts with random noise and changes the pixels in small steps. Training sometimes hides the clothing label so the model can make predictions both with and without it. At generation time, it uses the difference between the two predictions to steer the image toward the requested category.
3. **Save progress.** One pass through the training images is an *epoch*. A *checkpoint* is a saved copy of the model and its training state. The job updates `latest.pt` after each full epoch. If the job stops partway through an epoch, it can resume from the previous saved epoch. I also saved sample pictures made from the same starting noise to show changes across epochs. [Starter training and generation](../../../../homework_1/fashion-fm/README.md)

## How I judged it

| What I checked | How I counted it |
|---|---|
| **Did it learn from training?** | I tracked *flow loss*. At each pixel, it squares the difference between the model’s predicted change and the known change from noise to the real image, then averages across pixels. This is the mean squared error (MSE). Lower is better. |
| **Did it improve on images it had never trained on?** | I used 2,000 training images as a reference and 2,000 images from the official test set to pick a checkpoint. The latter group is the *validation set*. I reused the same noise and mixing amounts when comparing checkpoints. I kept the other 8,000 test images separate to confirm the choice. |
| **Did it generate the requested type of clothing?** | For each comparison, I generated 16 images per category with matched starting noise and 40 generation steps. I used the smoothed model settings saved during training, called an *exponential moving average* or EMA, which gives more weight to recent settings. A separate classifier, a model that assigns a clothing category to an image, checked how many of the 160 images matched the requested category. It correctly labeled about 89% of the real test images, so its scores are estimates. |
| **Did it reproduce training images almost exactly?** | I found the nearest training image by pixel error and counted it as a near-exact copy if the mean squared error was below 0.00000001. This check covers near-identical pixels in these samples. |

Overfitting would look like the model getting better on the images it trained on while getting worse on new images. I watched for that by comparing the training and validation curves. I used validation loss to choose the checkpoint and the generated images as a separate check of what the model was making. [Validation scores](holdout-scores.json) · [Checkpoint comparison](selected-checkpoint.json)

## What changed, and what happened

### 1. Train for ten passes through the data

I used the PACE workflow of checking GPU availability, specifying the GPU type and training settings in the job files, and submitting with `sbatch`. The availability script shows a snapshot. PACE’s scheduler, Slurm, starts the job when it can allocate the requested resources. Job `7548157` trained ten epochs on one NVIDIA A100 in **5 min 31 sec**. [GPU availability script](../../../../scripts/pace_free_gpus.py) · [Submitted job script](job-10.sbatch)

Average training loss fell from **0.5288** after the first epoch to **0.2432** after the tenth. The sample grid shows clearer clothing shapes over those ten epochs. In a matched 160-image comparison, the classifier recognized the requested category in **158 images** from epoch 10 and **148 images** from the supplied model. The copy check found zero near-exact matches for either model. [Training log summary](train_metrics.csv) · [Supplied-model scores](validation-supplied.json) · [Epoch 10 scores](validation-ten-epoch.json)

| Epoch 1 | Epoch 10 |
|---|---|
| ![Ten clothing samples after epoch 1](samples-0001.png) | ![The same starting noise after epoch 10](samples-0010.png) |

### 2. Resume from epoch ten and train forty more epochs

I resumed from the epoch-10 checkpoint with the same model and training images. The run retained the model settings, their smoothed copy, the record of recent updates used by AdamW (the rule that adjusts the model), and the saved random state. I lowered the starting *learning rate*, which controls the size of each update to the model, from 0.0002 in the first run to 0.00005 in the continuation. I gave the 9,400 new updates their own schedule, with the rate gradually falling to 0.00001. Job `7569573` ran on an NVIDIA L40S and finished in **11 min 14 sec**, including evaluation. [First-run settings](train-10.yml) · [Continuation settings](train-50.yml) · [PACE job script](job-50.sbatch)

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

Both errors fell at every measured checkpoint, with a gap of about 0.002. That gives no sign of overfitting by this measure through epoch 50. The validation improvement shrank from about 0.0063 in the first five extra epochs to about 0.0004 in the last five. [Checkpoint comparison](selected-checkpoint.json)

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

## Why I stopped at epoch 50

I chose the checkpoint with the lowest validation flow error before checking the 8,000 confirmation images. That independent comparison supported the choice. The generation check answers a separate question about what the pictures look like, using 160 examples and an imperfect classifier. The small difference in that check and the slowing gains on new images gave little reason to extend training further for this homework.

The selected checkpoint is `homework_1/fashion-fm/outputs/fashion-fm-50/epoch-0050.pt` in the PACE working copy. Its SHA-256 fingerprint identifies the exact saved file. [Experiment files and reproduction steps](README.md)

```text
c428212098c584770dc4be84e84096ccd98a41740e7ee532d6a3c3977ec1fed9
```
