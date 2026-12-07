# HW1 Part 1: Fashion-FM

## Summary

I trained a class-conditional flow matching model (TinyConditionalUNet) on FashionMNIST using Georgia Tech's PACE ICE cluster. I first trained for 35 epochs, then resumed for another 25 to investigate whether extended training would improve model performance.

Training loss fell by approximately 59% over the first 35 epochs, with most of the reduction occurring in the first five epochs. During epochs 36–60, the loss decreased by only 0.295%, and no consistent visual improvement was observed in the generated images.

An important consideration is that the cosine learning-rate scheduler was originally configured for 35 epochs. When training resumed, the learning rate increased from approximately $1\times10^{-5}$ to $1.6\times10^{-4}$. Therefore, the extended experiment evaluates continued training with an increasing learning rate rather than the isolated effect of training duration. Whether a properly annealed 60-epoch run would achieve better performance remains untested.

## 1. Training Setup

I started with a one-epoch smoke test to verify the training pipeline and become familiar with GPU allocation and Slurm job submission. I then trained for 35 epochs and resumed for another 25, resulting in 60 epochs in total.

**Environment:** Georgia Tech PACE ICE, Slurm, partition `coc-gpu`, QoS `coc-ice`, `uv` for environment management, and PyTorch.

| Experiment | Job ID | Epochs | Runtime |
|---|---|---|---|
| Smoke test | 7592391 | 1 | 9m 25s |
| Initial training | 7592890 | 1–35 | 3h 49m 52s |
| Extended training | 7597975 | 36–60 | 3h 1m 43s |

All three jobs completed successfully. The 60-epoch experiment required approximately 6 hours and 52 minutes, excluding queue time and the smoke test.

I retained the original model architecture and most default training settings, modifying only the number of epochs, output directories, and checkpoint-resume settings.

| Parameter | Value |
|---|---|
| Model | TinyConditionalUNet |
| Batch size | 256 |
| Optimizer | AdamW |
| Initial learning rate | 0.0002 |
| Minimum learning rate | 0.00001 |
| LR scheduler | CosineAnnealingLR |
| Weight decay | 0.0001 |
| Maximum gradient norm | 1.0 |
| CFG dropout | 0.1 |
| EMA decay | 0.99 |
| Sampling steps | 30 |
| Save interval | 5 epochs |
| Seed | 42 |
| Mixed precision | Enabled |
| Total epochs | 60 |
| Total optimization steps | 14,100 (235 per epoch) |

### Learning Rate Dynamics During Resumption

Before the extended run, I examined the training code and found that resuming training restores the model, EMA model, optimizer, and learning-rate scheduler states. The cosine scheduler was originally configured for 35 epochs, so continuing beyond epoch 35 caused the learning rate to increase along the next portion of the cosine curve.

![Learning rate dynamics](figures/learning_rate.png)

*Figure 1. The learning rate decreased during the initial 35 epochs and increased during the extended training period.*

The logged learning rate increased from approximately 0.0000101 at epoch 35 to 0.0001608 at epoch 60, approximately 80% of the initial learning rate.

I retained the scheduler configuration to investigate the behavior of the model during continued training. Consequently, the extended experiment combines two factors: additional optimization steps and an increasing learning rate. Their individual effects cannot be separated from the available results.

## 2. Training Loss

![Flow matching training loss](figures/loss_full.png)

*Figure 2. Training loss decreased rapidly during the early epochs and gradually stabilized.*

| Epoch | Mean training loss |
|---|---|
| 1 | 0.529303 |
| 5 | 0.253560 |
| 10 | 0.235693 |
| 20 | 0.221895 |
| 35 | 0.216517 |
| 40 | 0.216744 |
| 50 | 0.216893 |
| 60 | 0.215879 |

The loss decreased rapidly during the first five epochs and more gradually afterward. From epoch 1 to epoch 35, it decreased by approximately 59%, with the rate of improvement slowing considerably after epoch 20. This stabilization coincided with the learning rate approaching its minimum, making it difficult to distinguish the effects of model convergence from those of the learning-rate schedule.

![Extended training loss](figures/loss_extended.png)

*Figure 3. Training loss fluctuated around 0.217 during epochs 36–60 without a substantial downward trend.*

During extended training, the lowest loss was 0.215465 at epoch 59, and the final loss was 0.215879 at epoch 60. This corresponds to a 0.295% reduction relative to epoch 35, with an absolute difference of 0.000638.

The improvement was small relative to the observed loss fluctuations. I therefore interpreted the extended training loss as approximately stable rather than demonstrating a meaningful improvement.

Two factors limit this interpretation. First, the reported loss is training loss rather than held-out evaluation loss. Second, flow matching involves stochastic regression targets determined by sampled noise and time. A loss plateau does not necessarily indicate that the model has stopped learning or reached its theoretical minimum.

## 3. Gradient Norm

![Gradient norm dynamics](figures/gradient_norm.png)

*Figure 4. Gradient norms decreased during initial training and increased during extended training.*

| Epoch | Gradient norm |
|---|---|
| 1 | 0.803873 |
| 10 | 0.363847 |
| 20 | 0.320643 |
| 35 | 0.251693 |
| 40 | 0.272133 |
| 50 | 0.383182 |
| 60 | 0.397758 |

The gradient norm decreased during the first 35 epochs and increased by approximately 58% between epochs 35 and 60. The increase coincided with the rising learning rate, suggesting a possible relationship, although causality was not investigated.

The increased gradient norms were not accompanied by a substantial reduction in training loss.

## 4. Generated Images

![Evolution of generated FashionMNIST images](figures/sample_comparison.png)

*Figure 5. Generated images improved considerably during early training, with smaller visual differences at later checkpoints.*

I compared generated samples at epochs 1, 5, 10, 20, 35, 40, 50, and 60.

At epoch 1, some clothing shapes were recognizable, but the images contained noticeable noise. By epoch 5, most background noise had disappeared and clothing shapes became clearer. By epoch 10, contours and textures had improved further.

After approximately epoch 20, visual changes became less apparent. Between epochs 35, 40, 50, and 60, I observed small differences in shape and texture but no consistent improvement in overall image quality. This observation was consistent with the limited changes in training loss.

This assessment was qualitative. I did not independently evaluate class-conditional accuracy, sample diversity, or distributional similarity. Therefore, the visual comparison cannot establish whether subtle improvements occurred during extended training.

## 5. Computational Cost

![Computational cost and training loss improvement](figures/computational_efficiency.png)

*Figure 6. Extended training substantially increased computational cost while producing only a marginal reduction in training loss.*

| Metric | Epoch 35 | Epoch 60 |
|---|---|---|
| Training loss | 0.216517 | 0.215879 |
| Logged loss standard deviation | 0.008170 | 0.008819 |
| Learning rate | 0.00001013 | 0.00016084 |
| Gradient norm | 0.251693 | 0.397758 |
| Cumulative optimization steps | 8,225 | 14,100 |
| Cumulative runtime | 3.83 h | 6.86 h |

Extending training from 35 to 60 epochs increased cumulative runtime by approximately 79% while reducing training loss by only 0.295%. Under the tested configuration and continuation strategy, stopping at epoch 35 appeared to be a more computationally efficient choice.

However, the epoch-35 checkpoint was obtained near the minimum of the original cosine learning-rate schedule. A separate 60-epoch experiment with a scheduler configured for the full training duration might achieve different results.

## 6. How to Run

### Training on PACE ICE

I used separate configuration files and Slurm scripts for the two training stages. From the original `fashion-fm` project directory, place the submitted configuration files in `configs/` and the Slurm scripts in the project root.

Submit the initial training job:

```bash
sbatch -A coc -p coc-gpu --qos=coc-ice job-35epochs.sbatch
```

After completion, copy the output directory to preserve the original 35-epoch results:

```bash
cp -a outputs/fashion-fm-35epochs outputs/fashion-fm-60epochs
```

The continuation configuration sets `epochs: 60` and `resume: true`. Submit the extended training job:

```bash
sbatch -A coc -p coc-gpu --qos=coc-ice job-60epochs.sbatch
```

Monitor job status:

```bash
squeue -u "$USER"
```

### Generate Figures

The full training metrics are available in `train_metrics.csv`. Figures were generated using Python, Matplotlib, and Pillow.

From this submission directory, run:

```bash
python plot_results.py
```

Figures are saved in `figures/`.

## 7. Limitations and Takeaways

This experiment used a single model configuration and random seed. Because the learning rate increased after epoch 35, the effects of training duration and learning-rate dynamics could not be separated. Image quality was assessed visually, and the reported losses were training losses rather than held-out evaluation metrics.

Three principal observations emerged:

- **Initial training:** Training loss decreased substantially, and generated images improved considerably during the early epochs.
- **Extended training:** Continuing to epoch 60 increased computational cost by approximately 79% but produced only a 0.295% reduction in training loss without consistent visual improvement.
- **Learning-rate dynamics:** The increasing learning rate may have contributed to the limited improvement during extended training, but this relationship was not independently established.

One of the most useful lessons from this experiment was that checkpoint resumption involves more than restoring model parameters. Restoring optimizer and scheduler states can substantially affect subsequent training dynamics, particularly when extending training beyond the originally configured schedule.

In future experiments, I would configure the cosine scheduler for the full 60-epoch duration or resume with a fixed low learning rate. I would also incorporate held-out loss and quantitative measures of generated image quality, such as class-conditional accuracy and distributional similarity, to complement training loss and visual inspection.