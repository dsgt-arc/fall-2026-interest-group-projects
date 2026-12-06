# Fashion-MNIST homework report

## The task and result

Fashion-MNIST is a collection of 28-by-28-pixel clothing images in shades of gray. Each image belongs to one of ten categories, such as a shirt, a bag, or a sneaker. The starter project trains a model to make a new image from a short request like “a sneaker.” I ran the starter training on PACE, compared it with the supplied model, then continued training to see whether it improved on images it had never trained on. [Starter project](../../../../homework_1/fashion-fm/README.md)

**I kept the model saved after 50 passes through the training data.** It made about 8% less prediction error than the 10-pass model on 8,000 unseen images. The small trial of generated pictures was close, with three more images matching the requested class at 10 passes.

## How the model works

The generator uses **flow matching with a small U-Net**. Flow matching is closely related to diffusion models because both can learn to turn random noise into an image. Here, the model learns a direction of change for each pixel along a path from noise to a clothing image. A *U-Net* is the network that predicts those changes. It shrinks the picture internally to gather context and expands it again to produce a prediction for every pixel. This starter works directly on the 28-by-28 pixels.

### What it learns during training

For each real training image, the code makes a random noise image and mixes the two in a random proportion. One input might be 80% noise and 20% real image. Another might be 30% noise and 70% real image. The model receives the mixture, its position along that path, and usually the clothing category.

Because the code knows both the real image and the starting noise, it can calculate the correct direction of change by subtracting the noise from the image. The model learns to predict that direction. Its prediction is a grid of changes, one for each pixel. Repeating this exercise across 60,000 images teaches it how to move different noisy inputs toward plausible clothing images.

### How it makes a new sneaker image

1. The tool maps “a sneaker” to the sneaker category.
2. It creates a fresh 28-by-28 grid of random noise. At generation time, it has the trained model, the category, and this noise.
3. The model predicts how each pixel should change at the current point along the path. The sampler, the code that applies those predictions, moves the pixels a small amount in that direction.
4. It repeats the process on the updated grid until the path reaches its end. Our evaluation used **40 steps**. The Heun sampler improves each step by predicting the direction at its start and provisional endpoint, then averaging those directions. [Training and sampling code](../../../../homework_1/fashion-fm/src/fashion_fm/flow.py)

### What the two predictions mean

Whenever the sampler asks for a direction, it uses the **same trained model** in two ways on the same current image and path position.

| Prediction | What the model receives | What it predicts |
|---|---|---|
| With the category, called *conditional* | Current image, path position, and “sneaker” | Pixel changes guided by the sneaker category. |
| With the category hidden, called *unconditional* | Current image, path position, and an empty category | Pixel changes guided by what the model learned about clothing overall. |

Training hides the category on 10% of examples so the model learns both cases. The generation rule can be written as `guided change = unconditional change + 2 × (conditional change − unconditional change)`. During generation, the code takes the direction predicted with the category hidden and adds **twice the difference** between the two predictions. This is *classifier-free guidance* with strength 2.0. It strengthens the category's influence on the generated image. Both predictions are grids of pixel changes, and both come from one U-Net. This pair is calculated wherever the Heun sampler needs a direction, including at the provisional endpoint of a step.

### How training progress is saved

One pass through the training images is an *epoch*. A *checkpoint* is a saved copy of the model and its training state. The job updates `latest.pt` after each full epoch. If the job stops partway through an epoch, it can resume from the previous saved epoch. I also saved sample pictures made from the same starting noise to show changes across epochs. [Starter training and generation](../../../../homework_1/fashion-fm/README.md)

## How I judged the model

The model needs to learn its training task, apply that learning to new images, and generate recognizable clothing. I checked these questions separately because a lower training error alone cannot establish all three.

**Measure how accurately it predicts pixel changes.** The code knows the correct change from a particular noise image to a particular real image. At each pixel, it subtracts the model's predicted change from that target, squares the difference, and averages across the pixels. This is *mean squared error*, or MSE. In this project, it is also called *flow loss*.

If the correct change at one pixel were 0.5 and the model predicted 0.3, that pixel would contribute `(0.5 − 0.3)² = 0.04`. The final score averages many such errors. Lower is better. The score describes prediction of the changes used during generation.

**Compare training images with images the generator never trained on.** Fashion-MNIST has 60,000 training images and 10,000 official test images. I used the test images in two groups when selecting and confirming the checkpoint.

| Group | Images used | Purpose |
|---|---|---|
| Training data | All 60,000 training images | Update the generator during training. |
| Training reference | A fixed 2,000 of those training images, 200 per clothing category | Measure error on familiar images under the same evaluation conditions as the new images. |
| Validation | 2,000 official test images, 200 per category | Choose among the saved checkpoints. |
| Confirmation | The other 8,000 official test images | Compare the chosen checkpoint with epoch 10 after making the choice. |

For every checkpoint comparison, I reused the same evaluation images, noise, and mixing proportions. That makes the measured differences easier to attribute to the saved model. The training-reference and validation scores use the *exponential moving average*, or EMA, settings. This is a smoothed copy of the learned settings maintained during training, giving greater weight to recent updates.

**Watch for overfitting.** Overfitting means learning details of the training examples that carry poorly to new examples. A warning sign would be falling error on the familiar images alongside rising error on validation images. I compared both across the saved checkpoints, then chose the one with the lowest validation error. The confirmation group was used after that choice. [Evaluation driver](continue_training.py) · [Checkpoint scores](holdout-scores.json)

**Check the generated pictures too.** For each checkpoint in a paired comparison, I generated 16 pictures per category, giving 160 pictures in total. Both models in the pair used matched starting noise, 40 sampling steps, guidance strength 2.0, and their EMA settings. These choices hold the generation procedure fixed while comparing the learned models.

A separate classifier, which assigns one clothing category to each picture, counted how many generated pictures matched the requested category. It achieved **89.14% accuracy on real Fashion-MNIST test images**. That makes the generated-image score an estimate from an imperfect judge. I also inspected sample grids for recognizable shapes.

Finally, the evaluator found each generated image's nearest training image by pixel MSE. It counted a near-exact copy when that error was below **0.00000001**. This check can detect near-identical pixels in the generated sample. More general forms of memorization would require broader checks. [Generated-image evaluation](evaluate.py)

## What I tried, what happened, and what I kept

### 1. Run the starter for ten epochs

**Start with a small complete run.** I trained the supplied model for ten passes through all 60,000 training images, keeping its model structure. The batch size was 256, meaning each update used up to 256 training images. The random seed was 42, which sets the starting state for the run's random choices. Training completed 2,350 updates.

The job ran through PACE's scheduler, Slurm. The workflow was to inspect GPU availability, specify resources and the training configuration in the job files, then submit with `sbatch`. An availability listing is a snapshot. The scheduler starts the job when it can allocate the requested resources. Job `7548157` used one NVIDIA A100, four CPU cores, and 16 GB of memory, and finished in **5 min 31 sec**. [GPU availability script](../../../../scripts/pace_free_gpus.py) · [Training settings](train-10.yml) · [Submitted job script](job-10.sbatch)

**Check whether the model learned.** Average training flow loss fell from **0.5288 at epoch 1** to **0.2432 at epoch 10**. The images made from fixed starting noise developed more recognizable clothing outlines. This established a working training run and gave us a checkpoint to compare with the supplied model. [Training measurements](train_metrics.csv)

| Epoch 1 | Epoch 10 |
|---|---|
| ![Ten clothing samples after epoch 1](samples-0001.png) | ![The same starting noise after epoch 10](samples-0010.png) |

**Compare with the checkpoint supplied in the project.** Using the same evaluation procedure for both, the classifier recognized the requested category in **158/160** generated images from our epoch-10 model and **148/160** from the supplied checkpoint. Neither sample contained a near-exact training-image copy at the evaluator's threshold. This gave a useful initial quality check. [Supplied-model scores](validation-supplied.json) · [Epoch-10 scores](validation-ten-epoch.json)

### 2. Continue from epoch 10 and check whether more training helps

**The next question was whether learning had finished.** The ten-epoch run had made progress, so I continued to epoch 50 and compared saved models on the fixed training-reference and validation images. This also let us watch whether more training would increase the gap between familiar and new images.

**Resume the saved training state.** The continuation restored the epoch-10 model settings, their smoothed EMA copy, saved random state, and AdamW's record of recent updates. AdamW is the rule used to adjust the model settings during training. The continuation used the same model structure, training data, and batch size.

I changed the *learning rate*, which controls the size of updates. The original run started at **0.0002**. The continuation started at **0.00005** and gradually reduced it to **0.00001** over 9,400 new updates. The first schedule had already completed, so the continuation received its own schedule. These smaller updates gave the existing model a way to keep learning gradually. [Continuation settings](train-50.yml) · [Continuation code](continue_training.py)

Job `7569573` ran the forty additional epochs on one NVIDIA L40S and completed in **11 min 14 sec**, including evaluation. It finished at 11,750 total training updates. [Continuation job script](job-50.sbatch)

**Score the checkpoints using the same inputs.** I checked epoch 10 and every fifth epoch through 50. Both columns below measure flow MSE under the evaluation procedure, with lower values better. They use the saved EMA settings and fixed evaluation noise. [Full checkpoint scores](holdout-scores.json)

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

**Read the trend before selecting the model.** Training-reference and validation error both fell at every measured checkpoint. Their gap stayed about 0.002. This gave no indication of overfitting by this measure through epoch 50.

The gains became smaller. Validation error fell by about **0.0063** between epochs 10 and 15 and about **0.0004** between epochs 45 and 50. Epoch 50 had the lowest measured validation error, so I selected it before opening the confirmation comparison. [Selection record](selected-checkpoint.json)

The training loss reported while the model is updating and the fixed training-reference error above are measured under different conditions. The latter uses saved EMA settings, fixed noise, and a subset of images. That is why epoch 10's training log value of 0.2432 differs from its reference value of 0.23890.

### 3. Confirm the choice on separate images and compare the generated samples

**Check whether the validation improvement carries over.** After selecting epoch 50, I evaluated it and epoch 10 on the other 8,000 test images. These images had supplied neither generator training updates nor the checkpoint-selection scores.

**Also repeat a paired generation check.** The continuation evaluation generated 160 samples from each checkpoint on the same GPU with matched starting noise and the same saved classifier. This directly compared the requested clothing-category match for the two checkpoints. [Paired results](selected-checkpoint.json)

| Measure | Epoch 10 | Epoch 50 |
|---|---:|---:|
| Flow error on the 8,000 confirmation images | 0.23978 | 0.22005 |
| Generated images recognized as the requested category | 157/160 | 154/160 |
| Near-exact copies of training images in the sample | 0 | 0 |

**The two checks answered different questions.** Epoch 50 reduced confirmation flow error by about **8.2%**, supporting its better predictions on new images. Epoch 10 produced three more pictures that the classifier recognized as the requested category in this 160-image trial. The sample grids looked similar.

These were two separate paired generation comparisons. The earlier one compared epoch 10 with the supplied model and scored it at 158/160. The later one compared epoch 10 with epoch 50 and scored it at 157/160. The first evaluation used a CPU and the later one a GPU. Each comparison used matched conditions within its own pair, and the numbers are recorded separately.

| Epoch 10 | Epoch 50 |
|---|---|
| ![Ten clothing samples from epoch 10](samples-0010.png) | ![Ten clothing samples from epoch 50](samples-0050.png) |

## Why I stopped at epoch 50

I kept **epoch 50** because it had the lowest validation flow error and the separate confirmation comparison supported that choice. Training and validation error improved together through the measured checkpoints. The gains near the end were small, so the evidence gave little reason to extend the run for this homework.

The image-generation trial gives a narrower result. In that small sample, the classifier slightly favored epoch 10. The classifier itself makes mistakes, and this was one set of generated images. I therefore retained epoch 10 as a comparison point and chose epoch 50 using the planned validation rule.

The run gives evidence of continued learning through 50 epochs. The pixel-copy check found zero near-exact training copies in the samples tested. Those observations cover this run and these checks. More generated samples, repeated runs, and broader image-quality or memorization checks would be needed to establish stronger claims.

## Where to find the selected model and supporting work

The selected checkpoint is `homework_1/fashion-fm/outputs/fashion-fm-50/epoch-0050.pt` in the PACE working copy. Its SHA-256 fingerprint is a check that a file is the exact saved checkpoint used here. The settings, measurements, sample grids, and reproduction instructions accompany this report. [Experiment files and run instructions](README.md)

```text
c428212098c584770dc4be84e84096ccd98a41740e7ee532d6a3c3977ec1fed9
```
