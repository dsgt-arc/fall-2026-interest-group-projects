import json
from pathlib import Path
import sys

import torch

from fashion_fm.evaluate import evaluate_checkpoint

output = Path(sys.argv[1])
torch.set_num_threads(3)
torch.set_num_interop_threads(1)

settings = dict(
    data_dir="data",
    classifier_checkpoint=output/"fashion-classifier.pt",
    classifier_epochs=3,
    classifier_batch_size=256,
    workers=1,
    num_per_class=16,
    sample_steps=40,
    guidance_scale=2.0,
    seed=2026,
    device="cpu",
    use_ema=True,
)
for name, checkpoint in (
    ("ten-epoch", "outputs/fashion-fm-10/epoch-0010.pt"),
    ("supplied", "models/fashion-fm-best.pt"),
):
    result_path = output/name/"validation-report.json"
    if result_path.is_file():
        report = json.loads(result_path.read_text())
    else:
        print(f"Evaluating {name}", flush=True)
        report = evaluate_checkpoint(checkpoint, output/name, **settings)
    print(name, json.dumps(report), flush=True)
