"""Evaluate both local generator checkpoints with the same classifier and settings."""

from fashion_fm.evaluate import evaluate_checkpoint


def main():
    common = {
        "data_dir": "data",
        "classifier_checkpoint": "outputs/evaluation/classifier.pt",
        "classifier_epochs": 8,
        "classifier_batch_size": 512,
        "workers": 4,
        "num_per_class": 16,
        "sample_steps": 40,
        "guidance_scale": 2.0,
        "seed": 2026,
        "device": "mps",
    }
    checkpoints = (
        ("one-epoch", "outputs/fashion-fm/latest.pt"),
        ("ten-epoch", "outputs/fashion-fm-10epoch/latest.pt"),
    )
    for label, path in checkpoints:
        print(f"Evaluating {label}", flush=True)
        report = evaluate_checkpoint(path, f"outputs/evaluation/{label}", **common)
        print(label, report, flush=True)


if __name__ == "__main__":
    main()
