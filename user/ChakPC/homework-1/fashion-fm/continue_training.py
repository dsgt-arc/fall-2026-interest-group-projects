"""Extend the saved ten-epoch run and select the EMA checkpoint by holdout loss."""

import hashlib
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Subset

import fashion_fm.train as starter_training
from fashion_fm.data import fashion_mnist
from fashion_fm.evaluate import evaluate_checkpoint
from fashion_fm.flow import make_flow_batch
from fashion_fm.train import load_generator, load_train_config, save_checkpoint


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def initialize_phase(config, source, train_size):
    """Retain AdamW moments and reset the cosine schedule and its starting LR."""
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    provenance = output / "extension.json"
    with source.open("rb") as handle:
        source_digest = hashlib.file_digest(handle, "sha256").hexdigest()
    expected = {
        "source": str(source.resolve()),
        "source_sha256": source_digest,
        "start_epoch": 10,
        "end_epoch": config.epochs,
        "new_peak_lr": config.learning_rate,
        "minimum_lr": config.cosine_min_lr,
        "schedule_steps": (config.epochs - 10) * math.ceil(train_size / config.batch_size),
    }
    if provenance.exists() and json.loads(provenance.read_text()) != expected:
        raise RuntimeError("Existing continuation provenance differs from this run.")

    if latest.exists():
        if not provenance.exists():
            raise RuntimeError("Existing continuation checkpoint has no provenance.")
        return

    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if checkpoint["epoch"] != expected["start_epoch"]:
        raise ValueError("Expected the completed epoch-10 checkpoint.")
    config_changes = {"epochs", "output_dir", "learning_rate"}
    for key, value in config.model_dump().items():
        if key not in config_changes and checkpoint["config"][key] != value:
            raise ValueError(f"Unexpected change in training setting {key}.")

    groups = checkpoint["optimizer"]["param_groups"]
    if len(groups) != 1:
        raise ValueError("Expected the existing one-group optimizer.")
    scheduler_optimizer = torch.optim.AdamW(
        [torch.nn.Parameter(torch.zeros(()))], lr=config.learning_rate,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        scheduler_optimizer, T_max=expected["schedule_steps"], eta_min=config.cosine_min_lr,
    )
    groups[0]["lr"] = config.learning_rate
    groups[0]["initial_lr"] = config.learning_rate
    checkpoint["scheduler"] = scheduler.state_dict()
    checkpoint["config"] = config.model_dump()
    write_json(provenance, expected)
    save_checkpoint(checkpoint, output, "latest.pt")


def balanced_partition(dataset, per_class, seed):
    rng = torch.Generator().manual_seed(seed)
    chosen, remaining = [], []
    for label in range(10):
        group = torch.nonzero(dataset.targets == label, as_tuple=True)[0]
        shuffled = group[torch.randperm(len(group), generator=rng)]
        chosen.extend(shuffled[:per_class].tolist())
        remaining.extend(shuffled[per_class:].tolist())
    return Subset(dataset, chosen), Subset(dataset, remaining)


@torch.inference_mode()
def flow_mse(model, dataset, seed):
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    loader = DataLoader(dataset, batch_size=128, shuffle=False)
    squared_error = 0.0
    pixels = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        mixed, time, target, conditioning = make_flow_batch(
            images, labels, cfg_dropout=0.0, generator=rng,
        )
        predicted = model(mixed, time, conditioning)
        squared_error += float((predicted - target).square().sum())
        pixels += target.numel()
    return squared_error / pixels


def select_checkpoint(config, source, train_data, judge):
    output = Path(config.output_dir)
    test_data = fashion_mnist(config.data_dir, train=False, download=False)
    train_probe, _ = balanced_partition(train_data, 200, seed=1202)
    validation, confirmation = balanced_partition(test_data, 200, seed=1203)
    checkpoint_paths = [(10, source)] + [
        (epoch, output / f"epoch-{epoch:04d}.pt")
        for epoch in range(15, config.epochs + 1, 5)
    ]
    scores = []
    for epoch, path in checkpoint_paths:
        model = load_generator(path, device=config.device, use_ema=True)
        scores.append({
            "epoch": epoch,
            "checkpoint": str(path),
            "train_probe_flow_mse": flow_mse(model, train_probe, seed=1204),
            "validation_flow_mse": flow_mse(model, validation, seed=1204),
        })
        print(json.dumps(scores[-1]), flush=True)
        write_json(output / "holdout-scores.json", scores)
    selected = min(scores, key=lambda row: (row["validation_flow_mse"], row["epoch"]))
    result = {"selection": selected, "candidates": scores, "confirmation": {}}
    for name, row in (("epoch10", scores[0]), ("selected", selected)):
        if name == "selected" and selected["epoch"] == 10:
            result["confirmation"][name] = result["confirmation"]["epoch10"]
            continue
        model = load_generator(row["checkpoint"], device=config.device, use_ema=True)
        confirmation_mse = flow_mse(model, confirmation, seed=1205)
        del model
        sample_metrics = evaluate_checkpoint(
            row["checkpoint"], output / f"validation-{name}", data_dir=config.data_dir,
            classifier_checkpoint=judge, workers=1, num_per_class=16, sample_steps=40,
            seed=2026, device=config.device, use_ema=True,
        )
        result["confirmation"][name] = {
            "heldout_flow_mse": confirmation_mse,
            "generated_sample_metrics": sample_metrics,
        }
    write_json(output / "selected-checkpoint.json", result)
    print(json.dumps(result, indent=2), flush=True)


def train_with_restored_ema(config):
    restore_checkpoint = starter_training._restore_training_state

    def restore_with_ema_count(checkpoint, model, ema_model, optimizer, scheduler):
        epoch, step = restore_checkpoint(checkpoint, model, ema_model, optimizer, scheduler)
        if "ema_model" in checkpoint and step > 0:
            # AveragedModel copies all raw weights on its first update when this is zero.
            ema_model.n_averaged.fill_(step)
        return epoch, step

    with patch.object(starter_training, "_restore_training_state", restore_with_ema_count):
        return starter_training.train(config)


def main(config_path, source, judge):
    config = load_train_config(config_path)
    train_data = fashion_mnist(config.data_dir, train=True, download=False)
    initialize_phase(config, source, len(train_data))
    train_with_restored_ema(config)
    select_checkpoint(config, source, train_data, judge)


if __name__ == "__main__":
    config_path, source, judge = map(Path, sys.argv[1:])
    if not judge.is_file():
        raise SystemExit(f"Expected saved evaluation classifier at {judge}")
    main(config_path, source, judge)
