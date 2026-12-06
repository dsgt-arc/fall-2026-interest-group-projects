# Homework 2 Part 2 — sswarnkar3

Vision retrieval on 1,250 GPR1200 images with six frozen models. I ran the unmodified
`homework_2/vision_ir/teaching.ipynb` end to end on an Apple M1 Pro (16 GB) in about 32
minutes after the downloads. `teaching-part2.ipynb` is the executed notebook with all outputs, and `summary.csv` is its summary table.

## Results

| Model    | Params (M) | Embed time (s) | Task 1 mAP | Task 1 P@1 | Task 2 P@1 | Task 1 mAP, standardized |
| -------- | ---------- | -------------- | ---------- | ---------- | ---------- | ------------------------ |
| ViT      | 86         | 42             | 0.797      | 0.914      | 0.864      | 0.804                    |
| ConvNeXt | 88         | 57             | **0.888**  | **0.962**  | 0.881      | **0.892**                |
| DINOv2   | 87         | 52             | 0.877      | 0.950      | **0.895**  | 0.879                    |
| I-JEPA   | 631        | 214            | 0.532      | 0.732      | 0.763      | 0.571                    |
| V-JEPA 2 | 304        | 130            | 0.497      | 0.710      | 0.602      | 0.539                    |
| DiT      | 709        | 1,359\*        | 0.378      | 0.588      | 0.681      | 0.471                    |

\*DiT's time is inflated: the machine was swapping heavily (16 GB RAM) while DiT ran. I initially noticed due to temperature and fan utilization (how it stopped for a while), then decided to monitor it.

Task 1 mAP by domain:

| Model    | Landmarks | Nature    | Sketches  | Objects   | Products  |
| -------- | --------- | --------- | --------- | --------- | --------- |
| ViT      | 0.941     | 0.863     | 0.682     | 0.593     | 0.905     |
| ConvNeXt | 0.960     | **0.912** | 0.856     | **0.775** | 0.935     |
| DINOv2   | **0.982** | 0.868     | **0.898** | 0.703     | **0.936** |
| I-JEPA   | 0.769     | 0.456     | 0.292     | 0.319     | 0.824     |
| V-JEPA 2 | 0.679     | 0.422     | 0.292     | 0.350     | 0.742     |
| DiT      | 0.644     | 0.172     | 0.146     | 0.203     | 0.723     |

## Responses

### 1. Easy and separating domains

- **Easy for every model:** Products (0.72–0.94) and Landmarks (0.64–0.98).
- **Separating:** Nature (0.17–0.91), Sketches (0.15–0.90) and Objects (0.20–0.78, the hardest even for the best models).
- **What the wrong results shared with the query:**
  - _Landmarks_ (a statue in front of a building): I-JEPA returned other statues, V-JEPA 2 other grand buildings, and DiT unrelated trees-and-sky scenes.
  - _Nature_ (a dragonfly against a blue sky): ViT, both JEPA models and DiT returned birds on branches against a blue sky. They matched the background, not the species.
  - _Objects_ (a toy giraffe on a red background): DiT returned mostly red images.

  ConvNeXt and DINOv2 match meaning. The weaker models (and ViT on Nature) match colour, background and layout.

### 2. Sketches and training overlap

- **No label advantage.** DINOv2, trained without labels, is best on Sketches (0.898), ahead of ConvNeXt (0.856) and ViT (0.682). DiT, which received labels as input, is worst (0.146).
- **Overlap effects:**
  - Every model saw ImageNet in some form, so the Sketches column partly measures overlap with ImageNet.
  - DINOv2's data was curated partly toward retrieval sets such as Google Landmarks, which may inflate its top Landmarks score (0.982).
  - Data scale also varies widely (142M curated images for DINOv2 vs ImageNet-1k), so the comparison can't isolate the training objective.

### 3. Task 2: edits

- **Predicted by the table:** pixelate, which no model trained on, is the worst edit for five of the six models (0.13–0.62). DINOv2, trained with grayscale and colour jitter, scores 1.000 on both grayscale and hue shift.
- **Not predicted:** I-JEPA handles flips (0.944) and blur (0.960, the best blur score) without training on either. V-JEPA 2 collapses on blur (0.112).
- **Misses:** ViT, ConvNeXt and DINOv2 usually return a group-mate (61–75% of misses): right object, wrong photo. The JEPA models and DiT do so only 24–29% of the time. Their misses are mostly unrelated images.

### 4. Depth and pooling

- **Peaks:** ViT, ConvNeXt and DINOv2 peak at their last block. I-JEPA peaks earlier (block 28/32: 0.589 vs 0.541 at the last block), as do V-JEPA 2 (21/24: 0.512 vs 0.497) and DiT (mid-network, 14/28: 0.378).
- **Why not the last layer:** final layers specialise in the training objective. DiT's late blocks turn features back into a noise prediction, and the JEPA encoders' final blocks feed a predictor, so their most reusable features sit earlier.
- **Pooling:** averaged patch tokens score below the CLS token (ViT 0.691 vs 0.797, DINOv2 0.718 vs 0.877). The loss trains the CLS token as the whole-image summary, while patch tokens keep local detail and background.

### 5. Crowding and model size

- **Crowding is a symptom, not the cause.** DiT's average cosine is 0.995. Standardizing gave it the largest gain (0.378 → 0.471), yet no model changed rank. DiT's features don't separate the groups, because it was trained to denoise, not to tell images apart.
- **The extra parameters bought nothing for retrieval.** I-JEPA (631M) took 4× DINOv2's embedding time (214 s vs 52 s) for 0.532 vs 0.877 mAP. DiT (709M) was the slowest and scored lowest. The training signal matters far more than model size.

_Caveat:_ this is one 1,250-image slice with 25 groups per domain. Gaps of about 0.01 (e.g. ConvNeXt vs DINOv2) are noise.
