"""Compare checkpoints with the starter's evaluator (fashion_fm.evaluate.evaluate_checkpoint).

For each checkpoint and guidance scale it generates 16 images per class from fixed
noise, then reports how often an independent classifier (trained once on the official
train split and tested on the held-out test split) recognizes the requested class, plus
within-class diversity and the distance to the nearest training image (memorization).

Run from homework_1/fashion-fm/:
    uv run --no-sync python ../../user/lazeeez/homework-1/fashion-fm/evaluate.py
"""

import json
from pathlib import Path

from fashion_fm.evaluate import evaluate_checkpoint

HERE = Path(__file__).resolve().parent
CHECKPOINTS = {
    "provided fashion-fm-best.pt": "models/fashion-fm-best.pt",
    "mine, 30 epochs": "outputs/lazeeez-30ep/latest.pt",
}
GUIDANCE_SCALES = (1.0, 2.0, 4.0)  # 2.0 is the starter's default
CLASSIFIER = Path("outputs/eval/fashion-classifier.pt")  # shared so every run uses one evaluator


def main():
    rows = []
    for name, checkpoint in CHECKPOINTS.items():
        for scale in GUIDANCE_SCALES:
            tag = f"{Path(checkpoint).parent.name}-cfg{scale:g}"
            report = evaluate_checkpoint(
                checkpoint, Path("outputs/eval") / tag, classifier_checkpoint=CLASSIFIER,
                guidance_scale=scale, seed=2026,
            )
            rows.append({"model": name, "guidance_scale": scale, **report})
            print(f"{name:28s} cfg={scale:<4g} condition acc {report['condition_accuracy']:.3f}  "
                  f"target prob {report['mean_target_probability']:.3f}  "
                  f"diversity {report['within_class_pairwise_mse']:.4f}  "
                  f"nearest-train MSE min {report['nearest_training_mse_min']:.4f}  "
                  f"copies {report['exact_training_copies']}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "evaluation.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
