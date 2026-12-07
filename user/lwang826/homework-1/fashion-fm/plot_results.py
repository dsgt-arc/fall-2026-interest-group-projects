
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image


# Locate the data and output directory
ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)


# Read training metrics
with open(ROOT / "train_metrics.csv", newline="") as f:
    records = list(csv.DictReader(f))

epochs = [int(r["epoch"]) for r in records]
loss = [float(r["loss"]) for r in records]
learning_rate = [float(r["learning_rate"]) for r in records]
grad_norm = [float(r["grad_norm"]) for r in records]

assert epochs == list(range(1, 61))
print(f"Loaded {len(epochs)} epochs.")


# Reusable plotting function
def plot_curve(x, y, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.plot(
        x,
        y,
        color="#2563eb",
        linewidth=2,
        marker="o",
        markersize=3
    )

    ax.axvline(
        x=35,
        linestyle="--",
        color="gray",
        label="Checkpoint at epoch 35"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=200)
    plt.close(fig)

    print(f"Saved {filename}")


# Figure 1: Full training loss
plot_curve(
    epochs,
    loss,
    "Mean training loss",
    "Flow Matching Training Loss",
    "loss_full.png"
)


# Figure 2: Extended training loss
plot_curve(
    epochs[34:],
    loss[34:],
    "Mean training loss",
    "Extended Training: Epochs 35–60",
    "loss_extended.png"
)


# Figure 3: Learning rate
plot_curve(
    epochs,
    learning_rate,
    "Learning rate",
    "Learning Rate Dynamics",
    "learning_rate.png"
)


# Figure 4: Gradient norm
plot_curve(
    epochs,
    grad_norm,
    "Gradient norm",
    "Gradient Norm Dynamics",
    "gradient_norm.png"
)


# Figure 5: Computational efficiency

# Slurm job execution times in hours
runtime_initial = (3 * 3600 + 49 * 60 + 52) / 3600
runtime_extended = (3 * 3600 + 1 * 60 + 43) / 3600

# Relative loss reduction in each stage
reduction_initial = (
    (loss[0] - loss[34]) / loss[0] * 100
)

reduction_extended = (
    (loss[34] - loss[59]) / loss[34] * 100
)

stages = ["Initial training", "Extended training"]
colors = ["#2563eb", "#0d9488"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Computational cost
bars = axes[0].bar(
    stages,
    [runtime_initial, runtime_extended],
    color=colors
)

axes[0].set_ylabel("GPU allocation time (hours)")
axes[0].set_title("Computational Cost")
axes[0].bar_label(bars, fmt="%.2f h", padding=3)
axes[0].set_ylim(0, 4.5)

# Training loss improvement
bars = axes[1].bar(
    stages,
    [reduction_initial, reduction_extended],
    color=colors
)

axes[1].set_ylabel("Relative loss reduction (%)")
axes[1].set_title("Training Loss Improvement")
axes[1].bar_label(bars, fmt="%.2f%%", padding=3)
axes[1].set_ylim(0, 70)

fig.tight_layout()

fig.savefig(
    FIGURES / "computational_efficiency.png",
    dpi=200
)

plt.close(fig)

print("Saved computational_efficiency.png")


# Figure 6: Generated image comparison

selected_epochs = [1, 5, 10, 20, 35, 40, 50, 60]

fig, axes = plt.subplots(4, 2, figsize=(10, 10))

for ax, epoch in zip(axes.flat, selected_epochs):

    filename = FIGURES / f"samples-{epoch:04d}.png"

    with Image.open(filename) as image:
        ax.imshow(image, interpolation="nearest")

    ax.set_title(f"Epoch {epoch}", fontsize=12)
    ax.axis("off")

fig.suptitle(
    "Evolution of Generated FashionMNIST Images",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    FIGURES / "sample_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved sample_comparison.png")


print("All six figures generated successfully.")
