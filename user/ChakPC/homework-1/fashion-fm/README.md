# Fashion-MNIST flow matching

Start with the [Fashion-MNIST homework report](REPORT.md) for the model, evaluation, training results, and final checkpoint choice in plain language.

I ran the starter generator for 10 epochs on PACE ICE. Job `7548157` used one NVIDIA A100, four CPUs, and 16 GB RAM. Slurm reported `COMPLETED` and exit code `0:0` after 5m31s. The run used seed 42 and batch size 256 and completed 2,350 optimizer steps.

## Training result

Mean training loss fell from 0.5288 in epoch 1 to 0.2432 in epoch 10. The grids use fixed noise and one sample per class. In the last grid, the garment outlines, trouser legs, and shoe shapes are easier to distinguish. This visual check uses ten samples per checkpoint.

| Epoch 1 | Epoch 10 |
|---|---|
| ![Epoch 1 sample grid](samples-0001.png) | ![Epoch 10 sample grid](samples-0010.png) |

See [training metrics](train_metrics.csv), [training settings](train-10.yml), and the [submitted Slurm script](job-10.sbatch). The training checkpoint remains in PACE storage under `homework_1/fashion-fm/outputs/fashion-fm-10/`.

## Independent sample check

I evaluated both checkpoints with 16 fresh images per garment class, the same noise seed (2026), 40 sampler steps, guidance 2.0, and EMA weights. The same evaluation classifier scored both runs and reached 89.14% on the official Fashion-MNIST test split.

| Measure | Supplied checkpoint | Epoch 10 |
|---|---:|---:|
| Generated images judged to match the requested class | 148/160 (92.50%) | 158/160 (98.75%) |
| Mean nearest-training-image pixel MSE | 0.1007 | 0.0787 |
| Near-exact pixel copies at the evaluator threshold | 0 | 0 |

The class match numbers are estimates from this classifier and this set of generated images. The pixel comparison measures closeness to training images. See the [supplied report](validation-supplied.json) and [epoch 10 report](validation-ten-epoch.json).

## Reproduce

Use the starter CUDA environment on an allocated PACE ICE node. Copy the included `train-10.yml` to `homework_1/fashion-fm/configs/train-10.yml` and choose a fresh `output_dir` in that local config to train from a new initialization. From `homework_1/fashion-fm/`, run:

```bash
mkdir -p logs
sbatch ../../user/ChakPC/homework-1/fashion-fm/job-10.sbatch
```

With the Fashion environment active, run the [evaluation driver](evaluate.py) from the same starter directory. It trains a separate evaluation classifier for three epochs and reuses it for both reports.

```bash
python ../../user/ChakPC/homework-1/fashion-fm/evaluate.py "$HOME/scratch/fashion-fm/eval-7548157"
```

## Continuation experiment

The continuation starts from epoch 10 and trains until epoch 50. It preserves the weights, EMA, AdamW moments, and saved random states. The first schedule ran its full ten epochs. The remaining 9,400 updates use a fresh cosine schedule from 0.00005 to 0.00001.

Checkpoint selection compares epoch 10 and every fifth continuing checkpoint. Every model sees the same noise and flow times on a balanced 2,000-image training probe and a balanced 2,000-image validation split. The official test images are split into those 2,000 validation images and 8,000 confirmation images. Select the smallest EMA validation flow MSE, with the earlier epoch chosen on a tie. Compare the selected checkpoint with epoch 10 on the 8,000 confirmation images. The same saved evaluation classifier also checks the requested class on matched generated noise for those two checkpoints.

Run the [continuation batch script](job-50.sbatch) from the starter directory. It writes the training checkpoints, `holdout-scores.json`, and `selected-checkpoint.json` to `outputs/fashion-fm-50/`. See [the continuation configuration](train-50.yml) and [driver](continue_training.py).

## Continuation result

PACE job 7569573 completed on one NVIDIA L40S in 11m14s, including validation. It trained epochs 11–50 and saved 11,750 total optimizer steps. Validation flow loss improved at each five-epoch checkpoint, alongside training-probe loss. Epoch 50 had the lowest validation flow loss and is the selected checkpoint.

| Measure | Epoch 10 | Epoch 50 |
|---|---:|---:|
| Training probe flow MSE | 0.23890 | 0.21939 |
| Validation flow MSE | 0.24078 | 0.22139 |
| Confirmation flow MSE on 8,000 images | 0.23978 | 0.22005 |
| Generated images judged to match their class, paired L40S trial | 157/160 | 154/160 |
| Near-exact training copies in the paired trial | 0 | 0 |

The confirmation split also favored epoch 50 by flow loss. The 160-sample class check favored epoch 10 by three images in this trial. [All holdout scores](holdout-scores.json) and the [selection report](selected-checkpoint.json) record the full comparison. The selected weights are at `homework_1/fashion-fm/outputs/fashion-fm-50/epoch-0050.pt`.
