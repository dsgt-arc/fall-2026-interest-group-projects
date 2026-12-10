# Local Fashion-FM training comparison

Two fresh runs trained on all 60,000 FashionMNIST training images using Apple MPS, batch size 256 and seed 42. The one-epoch and ten-epoch runs used cosine schedules spanning their respective run lengths; differences therefore cannot be attributed to epoch count alone. The reported times are sums of recorded epoch times, not end-to-end runtime.

| Measure | One epoch | Ten epochs |
| --- | ---: | ---: |
| Final epoch mean training loss | 0.5541 | 0.2436 |
| Optimization steps | 235 | 2,350 |
| Sum of epoch times | 59.65 s | 492.91 s |
| Classifier agreement | 143/160 (89.38%) | 158/160 (98.75%) |
| Exact pixel matches in training set | 0/160 | 0/160 |

For both evaluations, 16 images per class were sampled from EMA weights with seed 2026, 40 solver steps and guidance scale 2. The separate classifier scored 90.22% accuracy on the real FashionMNIST test set. Its agreement with intended classes is a proxy, not a human assessment of image quality; the 160 samples are a small sample. The ten-epoch grid shows clearer garment silhouettes, but some images contain artifacts. The raw-pixel exact-match check does not establish novelty or exclude memorization.

![One-epoch generated images](one-epoch.png)

![Ten-epoch generated images](ten-epoch.png)

The JSON reports preserve per-class scores and evaluation settings; CSV files contain epoch summaries. Checkpoints and the trained classifier are local artifacts and are not included in this folder.

## Reproduce locally

Use a macOS copy of this project and select the macOS dependency variant (this changes the local symlink):

```bash
ln -sfn pyproject.macos.toml pyproject.toml
uv sync
uv run fashion-fm train --config configs/train.yml
uv run fashion-fm train --config configs/local-10epoch.yml
uv run python scripts/evaluate_local_comparison.py
```

The first command uses the checked-in one-epoch configuration and its default output path; the second starts a fresh ten-epoch run in a separate output directory. Confirm those directories do not contain data you want to preserve before running. The evaluator trains a classifier if absent and writes outputs under `outputs/evaluation/`. Model training and classifier training require substantial compute. The evaluation script selects MPS, as used for this run; change the device setting if running on another machine.
