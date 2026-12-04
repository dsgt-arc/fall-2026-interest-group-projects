## CLEF RAG

### Preparation

* make it work with llama.cpp because I already have that working and don't want to install ollama

* build an eval harness to more easily test different configurations beyond the default. It runs every configuration from one command and logs everything. The shipped eval system scored a perfect 1.0 by construction: its questions named their paper, every gold page was page 1, and the retriever always put page 1 first.

### Data and Metrics

* generate a new question set instead of reusing the 20 example questions: 300 retrieval and 100 generation questions
* stratified split across all 16 clef tracks and across the question categories
* includes 16 unanswerable questions to check for hallucination

* split retrieval and generation evaluations and establish metrics:

* generation (LLM-as-a-judge: gemma3:12b judging gemma3:4b):
    * groundedness (citation precision, citation recall)
    * correctness
    * relevance
    * abstention

* retrieval metrics:
    * precision
    * recall
    * hit rate
    * MRR
    * MAP
    * nDCG (nDCG@6 is the primary metric)

* llm-as-a-judge for generation evals introduces some noise; without hand-labeling a sample we can't say how much. The judge is a different, larger model than the generator (12b vs. 4b), so it isn't grading its own answers.

### Methods

* systematic evaluation of four variables that affect metrics, one at a time against the baseline:
    * embedding dimensions: 768 (baseline), 512, 256, 128
    * candidates per retriever: 20 (baseline), 10, 50
    * retrieval strategy: hybrid (baseline), dense only, BM25 only
    * page-1 opening passage forced to rank 1: on (baseline), off

* evaluation methodology:
    * run every experiment on the dev split; run only the best configuration on the test split, once
    * paired permutation test against the baseline
    * shuffled-ranking negative control to confirm the metric reflects ranking quality

### Results

* embedding dimensions, candidate count, retrieval strategy: no significant change (dev split)
* removing the forced page-1 passage: nDCG@6 rose from 0.452 to 0.676 on the test split (p = 0.0001), partly because no gold page is page 1; answers did not improve

* caveat: the reference answers and the LLM judge were not checked by a human

### How to run

Requires three llama.cpp servers reachable at LLAMA_HOST in src/clef_rag/config.py:
gemma3:4b on port 8004, gemma3:12b on port 8012, and embeddinggemma:300m on port 8888
(chat servers started with -c 32768 -np 4 --kv-unified).

From user/jasonbrazeal/homework-1/clef-rag:

```
# install dependencies
uv sync

# download the CLEF 2026 papers and build the index
python download_papers.py
uv run clef-rag ingest

# run every experiment on the dev split
uv run python run_evals.py --config eval/configs/experiments.json

# run the final configuration against the baseline on the test split, once
uv run python run_evals.py --config eval/configs/final.json --split test
```

The results of my runs are in results/ (dev-experiments.md and test-final.md). The full record behind each summary (raw responses, per-system metrics, logs, and run metadata) is in clef-rag/runs/2026-10-31T17-31-55Z-2e89022/ (dev) and clef-rag/runs/2026-10-31T19-59-34Z-2e89022/ (test); the Records column in each summary points into those runs' responses/ files.

## Fashion FM

### Task

* the starter is a small text-conditioned image generator for FashionMNIST (28x28 grayscale clothing images, 10 classes). A short prompt like "a sneaker" is mapped to one of the 10 classes, and a small U-Net trained with flow matching turns random noise into an image of that class

* goal: train a better generator than the starter's baseline and show with the evaluation that it's better

* problems with the starter:
    * its committed config trains for only 1 epoch, which produces a clearly worse model than the provided checkpoint (fashion-fm-best.pt)
    * `fashion-fm generate` always writes to outputs/generated.png and outputs/generated/, so every run overwrites the last one
    * training resumes from latest.pt in the configured output dir, so changing a hyperparameter like epochs and rerunning silently continues and overwrites the previous run instead of starting a new one

### Setup

* train on my Mac's GPU (Apple MPS) instead of with an Nvidia GPU. The starter's pyproject.toml requires cuda-python, which doesn't install on macOS, so I installed the starter's dependencies without it into my own venv and the starter package itself with --no-deps

* add generate.py, a small wrapper around the unchanged `fashion-fm generate` command that writes each run to its own timestamped folder, since the starter always overwrites outputs/generated.png

### Training

* baseline: the starter config unchanged (1 epoch)

* improved: the same config with 25 epochs (configs/train-25ep.yml). Resuming from the baseline would have overwritten it and kept the 1-epoch learning-rate schedule, which had already finished decaying

* 42 s per epoch (17.5 min total). Loss fell from 0.53 to 0.223, barely moving after epoch 18 as the learning rate decayed, so more epochs would likely add little

### Evaluation

* the starter's evaluator scores 160 generated samples (16 per class):
    * condition accuracy: does an independent classifier agree the image shows the requested class (the main metric)
    * mean target probability: how confident that classifier is in the requested class
    * within-class diversity: do samples of the same class actually vary
    * memorization: distance to the nearest training image, and count of exact copies

* all three models (baseline, 25 epochs, provided checkpoint) are scored by the same judge classifier (90.3% accurate on real FashionMNIST test images) with the same seed, sampling steps, and guidance, so the numbers are directly comparable

### Results

* condition accuracy: baseline 89.4% (143/160), 25 epochs 97.5% (156/160), provided checkpoint 96.9% (155/160). 25 epochs beats the baseline (two-proportion z-test, p ≈ 0.003) and ties the provided checkpoint (a one-sample difference)

* compared to the baseline, the 25-epoch model is more confident (0.956 vs 0.810), more varied within each class (0.357 vs 0.281), and fixes the baseline's two failing classes (pullover 44% → 94%, sneaker 63% → 100%)

* samples sit closer to real training images (mean distance 0.079 vs 0.146) but none are exact copies

* caveat: each model is scored on only 160 samples

### How to run

From user/jasonbrazeal/homework-1/fashion-fm, with a Python 3.13 venv active:

```
# install the starter's dependencies (minus cuda-python) and the starter package
uv pip install "click>=8.1" "diffusers[torch]>=0.37.0" "matplotlib>=3.10" "numpy>=2.0" "pillow>=11.0" "pydantic>=2.11" "pyyaml>=6.0" "rich>=15.0.0" "torch>=2.10.0,<2.11" "torchvision>=0.25.0,<0.26" "tqdm>=4.67.0"
uv pip install --no-deps ../../../../homework_1/fashion-fm

# evaluate the provided checkpoint; this also downloads FashionMNIST and trains the judge classifier
python -c "from fashion_fm.evaluate import evaluate_checkpoint; evaluate_checkpoint('../../../../homework_1/fashion-fm/models/fashion-fm-best.pt', 'outputs/eval-provided')"

# train the baseline (starter config, 1 epoch) and the improved model (25 epochs)
fashion-fm train --config ../../../../homework_1/fashion-fm/configs/train.yml
fashion-fm train --config configs/train-25ep.yml

# evaluate both with the same judge classifier
python -c "from fashion_fm.evaluate import evaluate_checkpoint; evaluate_checkpoint('outputs/fashion-fm/latest.pt', 'outputs/eval-baseline', classifier_checkpoint='outputs/eval-provided/fashion-classifier.pt')"
python -c "from fashion_fm.evaluate import evaluate_checkpoint; evaluate_checkpoint('outputs/train-25ep/latest.pt', 'outputs/eval-25ep', classifier_checkpoint='outputs/eval-provided/fashion-classifier.pt')"

# generate a sample grid into outputs/generate/<timestamp>/
python generate.py --checkpoint outputs/train-25ep/latest.pt
```

The results of my runs are in fashion-fm/outputs/: eval-*/ holds each model's validation-report.json and validation-grid.png, train-25ep/ and fashion-fm/ hold the training metrics and per-epoch sample grids, and generate/ holds the sample grids. Model checkpoints (*.pt) and the downloaded dataset are not committed.
