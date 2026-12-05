# Homework 1 Part 1:  Fashion-FM

## Introduction
We trained a model to generate images using the FashionMNIST dataset. The model uses a lightweight U-Net to learn a velocity field that transforms Gaussian noise into garment images conditioned on one of ten clothing categories.

## Methodology
The model was trained on a local Nvidia 4070 GPU on the provided FashionMNIST dataset, that consists of approximately 60,000 clothing(?) images. Several parameters were adjusted for better runtimes and performance, while the rest were left alone.

| Parameter | Default | Modified |
|---|---:|---:|
| Epochs | 1 | 25 |
| Batch size | 256 | 128 |
| Workers | 4 | 0 |

## Reproduction

### Installation

```bash
cd homework_1/fashion-fm

uv venv --python 3.13
source .venv/Scripts/activate

uv pip install -r requirements.txt
uv pip install --no-deps -e .
```

### Training

```bash
fashion-fm train --config configs/train.yml
```

### Image Generation

```bash
fashion-fm generate \
    --prompt "a sneaker" \
    --prompt "ankle boot" \
    --prompt "small handbag"
```

## Results/Explanations

### Training Metrics

![Training metrics](training_metrics.png)

| Epoch | Flow-matching loss |
|---:|---:|
| 1 | 0.4327 |
| 5 | 0.2426 |
| 10 | 0.2275 |
| 15 | 0.2202 |
| 20 | 0.2171 |
| 25 | 0.2152 |

We note that loss decreased by approximately 50% over 25 epochs, with sharp improvement in the first 5 epochs. Learning rate also gradually decreases according due to our annealing method. Lastly, Gradient norm decreases from approximately 0.656 to 0.307.


### Generated Samples

![Generated samples](generated.png)

Four images were generated for each of the following prompts:

- **Sneaker:** Recognizable shoe silhouettes with variations in shape.
- **Ankle boot:** Distinct boot silhouettes with varying heel and ankle heights.
- **Small handbag:** Variations in bag width, shape, and handles.

The generated images are low resolution. The shoes look fine, while the bags are a little tougher to discern. Seems like the model has the ability to display diversity, however.