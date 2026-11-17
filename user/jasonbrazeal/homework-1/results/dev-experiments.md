# Evaluation summary: 2026-10-31T17-31-55Z-2e89022

- Config: `eval/configs/experiments.json`; split `dev`
- Git: `2e89022` (uncommitted changes)
- Generator `gemma3:4b` and judge `gemma3:12b`, both fixed across systems
- Started 2026-10-31T17:31:55.648115+00:00, ended 2026-10-31T19:05:55.970606+00:00
- Questions: 180 retrieval, 60 generation
- **Reference answers:** 60 of 60 are drafted and not yet human-verified, so correctness numbers are provisional.
- **Judge validation:** compare a hand-labeled sample with the judge (`eval/judge_agreement.py`) before trusting generation numbers.

Primary metrics, fixed in advance: retrieval nDCG@6; generation answer score (correctness with abstention scored 0, answerable questions) and citation recall (answered questions). Each p-value comes from a two-sided paired sign-flip permutation test (10,000 permutations) over per-question deltas against `baseline`. Every number comes from `metrics/<system>.json`, which is derived from `responses/<system>.jsonl`.

## Retrieval

| System | n | nDCG@6 | Recall@6 | MRR@6 | Hit@6 | P@6 | Recall@20 | Recall@50 | Recall@100 | Paper recall@6 | p50 latency (s) | Index (MB) | Ingest (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 180 | 0.481 | 0.776 | 0.394 | 0.894 | 0.191 | 0.962 | 0.992 | 0.996 | 0.947 | 0.15 | 344 | 538 |
| dim-512 | 180 | 0.487 | 0.785 | 0.396 | 0.894 | 0.191 | 0.959 | 0.994 | 0.999 | 0.944 | 0.15 | 324 | 178 |
| dim-256 | 180 | 0.500 | 0.807 | 0.411 | 0.928 | 0.197 | 0.956 | 0.992 | 0.999 | 0.956 | 0.16 | 303 | 176 |
| dim-128 | 180 | 0.485 | 0.785 | 0.396 | 0.894 | 0.190 | 0.958 | 0.983 | 0.995 | 0.953 | 0.15 | 292 | 168 |
| candidates-10 | 180 | 0.496 | 0.801 | 0.405 | 0.928 | 0.197 | 0.962 | 0.992 | 0.996 | 0.958 | 0.16 | 621 | 538 |
| candidates-50 | 180 | 0.482 | 0.775 | 0.393 | 0.894 | 0.191 | 0.962 | 0.992 | 0.996 | 0.936 | 0.17 | 344 | 538 |
| dense-only | 180 | 0.470 | 0.744 | 0.389 | 0.856 | 0.185 | 0.892 | 0.933 | 0.942 | 0.833 | 0.17 | 344 | 538 |
| bm25-only | 180 | 0.459 | 0.741 | 0.372 | 0.839 | 0.176 | 0.945 | 0.981 | 0.993 | 0.956 | 0.16 | 344 | 538 |
| no-intro | 180 | 0.711 | 0.799 | 0.740 | 0.906 | 0.198 | 0.964 | 0.992 | 0.996 | 0.952 | 0.16 | 621 | 538 |
| shuffled-control | 180 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.003 | 0.004 | 0.012 | 0.006 | 0.00 | 621 | 538 |

nDCG@6 by question category:

| System | single-paper | synthesis |
|---|---|---|
| baseline | 0.531 (n=144) | 0.280 (n=36) |
| dim-512 | 0.539 (n=144) | 0.277 (n=36) |
| dim-256 | 0.552 (n=144) | 0.291 (n=36) |
| dim-128 | 0.540 (n=144) | 0.264 (n=36) |
| candidates-10 | 0.543 (n=144) | 0.309 (n=36) |
| candidates-50 | 0.534 (n=144) | 0.272 (n=36) |
| dense-only | 0.507 (n=144) | 0.322 (n=36) |
| bm25-only | 0.525 (n=144) | 0.197 (n=36) |
| no-intro | 0.789 (n=144) | 0.400 (n=36) |
| shuffled-control | 0.000 (n=144) | 0.000 (n=36) |

Paired comparison with the baseline on nDCG@6:

| System | n | Baseline | System | Δ | Better / worse / tied | p |
|---|---|---|---|---|---|---|
| dim-512 | 180 | 0.481 | 0.487 | +0.006 | 26 / 19 / 135 | 0.4988 |
| dim-256 | 180 | 0.481 | 0.500 | +0.019 | 30 / 22 / 128 | 0.0608 |
| dim-128 | 180 | 0.481 | 0.485 | +0.004 | 33 / 34 / 113 | 0.7291 |
| candidates-10 | 180 | 0.481 | 0.496 | +0.015 | 18 / 8 / 154 | 0.0581 |
| candidates-50 | 180 | 0.481 | 0.482 | +0.001 | 6 / 8 / 166 | 0.9186 |
| dense-only | 180 | 0.481 | 0.470 | -0.011 | 40 / 42 / 98 | 0.4399 |
| bm25-only | 180 | 0.481 | 0.459 | -0.022 | 29 / 53 / 98 | 0.0820 |
| no-intro | 180 | 0.481 | 0.711 | +0.230 | 153 / 0 / 27 | 0.0001 |
| shuffled-control | 180 | 0.481 | 0.000 | -0.481 | 0 / 161 / 19 | 0.0001 |

### Negative control

- `shuffled-control` (shuffled ranking): nDCG@6 0.000 vs baseline 0.481, p = 0.0001. The metric collapses, as a valid instrument requires.

## Generation

| System | n | Answer score | Answer rate (answerable) | Abstention (unanswerable) | Correctness | Completeness | Relevance | Citation precision | Citation recall | Mean words | Unsolicited | Chain failures | Errors (gen/judge) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 60 | 0.630 | 78% | 60% | 0.808 | 0.885 | 0.987 | 0.979 | 0.849 | 56 | 0% | 1 | 0/0 |
| dim-512 | 60 | 0.660 | 80% | 50% | 0.825 | 0.887 | 0.988 | 0.964 | 0.900 | 54 | 0% | 3 | 0/0 |
| dim-256 | 60 | 0.710 | 84% | 60% | 0.845 | 0.881 | 0.988 | 0.982 | 0.891 | 52 | 2% | 0 | 0/0 |
| dim-128 | 60 | 0.670 | 82% | 90% | 0.817 | 0.878 | 1.000 | 0.966 | 0.861 | 60 | 2% | 2 | 0/0 |
| candidates-10 | 60 | 0.650 | 80% | 60% | 0.812 | 0.863 | 0.975 | 0.961 | 0.864 | 55 | 0% | 3 | 0/0 |
| candidates-50 | 60 | 0.660 | 80% | 50% | 0.825 | 0.875 | 1.000 | 0.957 | 0.815 | 56 | 0% | 1 | 0/0 |
| dense-only | 60 | 0.550 | 72% | 60% | 0.764 | 0.861 | 0.986 | 0.964 | 0.867 | 56 | 2% | 2 | 0/0 |
| bm25-only | 60 | 0.600 | 70% | 80% | 0.857 | 0.886 | 1.000 | 0.944 | 0.901 | 58 | 0% | 2 | 0/0 |
| no-intro | 60 | 0.600 | 84% | 90% | 0.714 | 0.821 | 1.000 | 0.991 | 0.895 | 56 | 2% | 2 | 0/0 |

Answered answerable questions by groundedness (all claims supported) and correctness. Grounded but wrong points at retrieval or the corpus, correct but ungrounded means answering from memory, and neither means hallucination.

| System | Grounded, correct | Grounded, not correct | Ungrounded, correct | Ungrounded, not correct |
|---|---|---|---|---|
| baseline | 25 | 4 | 1 | 9 |
| dim-512 | 29 | 4 | 0 | 7 |
| dim-256 | 29 | 5 | 1 | 7 |
| dim-128 | 29 | 3 | 0 | 9 |
| candidates-10 | 29 | 3 | 0 | 8 |
| candidates-50 | 29 | 1 | 0 | 10 |
| dense-only | 22 | 7 | 0 | 7 |
| bm25-only | 26 | 5 | 0 | 4 |
| no-intro | 21 | 11 | 1 | 9 |

Paired comparison with the baseline on answer score:

| System | n | Baseline | System | Δ | Better / worse / tied | p |
|---|---|---|---|---|---|---|
| dim-512 | 50 | 0.630 | 0.660 | +0.030 | 10 / 7 / 33 | 0.7383 |
| dim-256 | 50 | 0.630 | 0.710 | +0.080 | 15 / 10 / 25 | 0.3335 |
| dim-128 | 50 | 0.630 | 0.670 | +0.040 | 13 / 11 / 26 | 0.6817 |
| candidates-10 | 50 | 0.630 | 0.650 | +0.020 | 5 / 7 / 38 | 0.8372 |
| candidates-50 | 50 | 0.630 | 0.660 | +0.030 | 5 / 3 / 42 | 0.5631 |
| dense-only | 50 | 0.630 | 0.550 | -0.080 | 9 / 16 / 25 | 0.3871 |
| bm25-only | 50 | 0.630 | 0.600 | -0.030 | 10 / 10 / 30 | 0.7855 |
| no-intro | 50 | 0.630 | 0.600 | -0.030 | 8 / 10 / 32 | 0.7545 |

Paired comparison with the baseline on citation recall:

| System | n | Baseline | System | Δ | Better / worse / tied | p |
|---|---|---|---|---|---|---|
| dim-512 | 38 | 0.851 | 0.899 | +0.048 | 5 / 2 / 31 | 0.2591 |
| dim-256 | 38 | 0.842 | 0.877 | +0.035 | 10 / 8 / 20 | 0.6326 |
| dim-128 | 35 | 0.829 | 0.852 | +0.024 | 9 / 6 / 20 | 0.7805 |
| candidates-10 | 41 | 0.862 | 0.854 | -0.008 | 4 / 4 / 33 | 0.9196 |
| candidates-50 | 42 | 0.845 | 0.817 | -0.028 | 2 / 3 / 37 | 0.5070 |
| dense-only | 31 | 0.871 | 0.860 | -0.011 | 7 / 6 / 18 | 1.0000 |
| bm25-only | 31 | 0.871 | 0.925 | +0.054 | 7 / 3 / 21 | 0.4971 |
| no-intro | 36 | 0.880 | 0.903 | +0.023 | 8 / 6 / 22 | 0.7208 |

## Per-question deltas

The 10 largest gains and losses per system and primary metric. Complete deltas are in `metrics/<system>.json` under `comparison`.

### dim-512: nDCG@6 (26 better, 19 worse, 135 tied)

| Question | baseline | dim-512 | Δ | Records |
|---|---|---|---|---|
| talentclef-04 | 0.000 | 0.631 | +0.631 | `responses/baseline.jsonl:186`, `responses/dim-512.jsonl:186` |
| eloquent-06 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:23`, `responses/dim-512.jsonl:23` |
| simpletext-11 | 0.000 | 0.431 | +0.431 | `responses/baseline.jsonl:114`, `responses/dim-512.jsonl:114` |
| quantumclef-07 | 0.307 | 0.693 | +0.387 | `responses/baseline.jsonl:181`, `responses/dim-512.jsonl:181` |
| pan-16 | 0.000 | 0.387 | +0.387 | `responses/baseline.jsonl:99`, `responses/dim-512.jsonl:99` |
| finmmeval-10 | 0.000 | 0.307 | +0.307 | `responses/baseline.jsonl:153`, `responses/dim-512.jsonl:153` |
| simpletext-04 | 0.387 | 0.651 | +0.264 | `responses/baseline.jsonl:111`, `responses/dim-512.jsonl:111` |
| hipe-15 | 0.296 | 0.463 | +0.167 | `responses/baseline.jsonl:56`, `responses/dim-512.jsonl:56` |
| joker-07 | 0.544 | 0.693 | +0.150 | `responses/baseline.jsonl:73`, `responses/dim-512.jsonl:73` |
| eloquent-03 | 0.544 | 0.693 | +0.150 | `responses/baseline.jsonl:21`, `responses/dim-512.jsonl:21` |
| erisk-13 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:31`, `responses/dim-512.jsonl:31` |
| pan-18 | 0.431 | 0.000 | -0.431 | `responses/baseline.jsonl:100`, `responses/dim-512.jsonl:100` |
| exist-13 | 0.693 | 0.307 | -0.387 | `responses/baseline.jsonl:149`, `responses/dim-512.jsonl:149` |
| talentclef-05 | 0.387 | 0.000 | -0.387 | `responses/baseline.jsonl:187`, `responses/dim-512.jsonl:187` |
| talentclef-15 | 0.610 | 0.346 | -0.263 | `responses/baseline.jsonl:123`, `responses/dim-512.jsonl:123` |
| bioasq-16 | 0.218 | 0.000 | -0.218 | `responses/baseline.jsonl:132`, `responses/dim-512.jsonl:132` |
| hipe-14 | 0.151 | 0.000 | -0.151 | `responses/baseline.jsonl:158`, `responses/dim-512.jsonl:158` |
| hipe-08 | 0.624 | 0.482 | -0.142 | `responses/baseline.jsonl:157`, `responses/dim-512.jsonl:157` |
| touche-15 | 0.277 | 0.146 | -0.131 | `responses/baseline.jsonl:130`, `responses/dim-512.jsonl:130` |
| eloquent-02 | 0.631 | 0.500 | -0.131 | `responses/baseline.jsonl:20`, `responses/dim-512.jsonl:20` |

### dim-512: Answer score (10 better, 7 worse, 33 tied)

| Question | baseline | dim-512 | Δ | Records |
|---|---|---|---|---|
| talentclef-05 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:187`, `responses/dim-512.jsonl:187` |
| hipe-08 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:157`, `responses/dim-512.jsonl:157` |
| eloquent-01 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:140`, `responses/dim-512.jsonl:140` |
| simpletext-17 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:184`, `responses/dim-512.jsonl:184` |
| pan-17 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:177`, `responses/dim-512.jsonl:177` |
| longeval-05 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:173`, `responses/dim-512.jsonl:173` |
| joker-10 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:165`, `responses/dim-512.jsonl:165` |
| finmmeval-17 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:154`, `responses/dim-512.jsonl:154` |
| finmmeval-10 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:153`, `responses/dim-512.jsonl:153` |
| bioasq-16 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:132`, `responses/dim-512.jsonl:132` |
| eloquent-08 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:141`, `responses/dim-512.jsonl:141` |
| erisk-16 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:144`, `responses/dim-512.jsonl:144` |
| imageclef-02 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:160`, `responses/dim-512.jsonl:160` |
| bioasq-23 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:134`, `responses/dim-512.jsonl:134` |
| checkthat-19 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:138`, `responses/dim-512.jsonl:138` |
| hipe-14 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:158`, `responses/dim-512.jsonl:158` |
| pan-14 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:176`, `responses/dim-512.jsonl:176` |

### dim-512: Citation recall (5 better, 2 worse, 31 tied)

| Question | baseline | dim-512 | Δ | Records |
|---|---|---|---|---|
| longeval-05 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:173`, `responses/dim-512.jsonl:173` |
| finmmeval-17 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:154`, `responses/dim-512.jsonl:154` |
| quantumclef-07 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:181`, `responses/dim-512.jsonl:181` |
| joker-10 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:165`, `responses/dim-512.jsonl:165` |
| pan-17 | 0.333 | 0.667 | +0.333 | `responses/baseline.jsonl:177`, `responses/dim-512.jsonl:177` |
| pan-14 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:176`, `responses/dim-512.jsonl:176` |
| pan-u1 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:179`, `responses/dim-512.jsonl:179` |

### dim-256: nDCG@6 (30 better, 22 worse, 128 tied)

| Question | baseline | dim-256 | Δ | Records |
|---|---|---|---|---|
| talentclef-04 | 0.000 | 0.631 | +0.631 | `responses/baseline.jsonl:186`, `responses/dim-256.jsonl:186` |
| eloquent-06 | 0.000 | 0.631 | +0.631 | `responses/baseline.jsonl:23`, `responses/dim-256.jsonl:23` |
| bioasq-17 | 0.000 | 0.624 | +0.624 | `responses/baseline.jsonl:8`, `responses/dim-256.jsonl:8` |
| simpletext-11 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:114`, `responses/dim-256.jsonl:114` |
| pan-17 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:177`, `responses/dim-256.jsonl:177` |
| pan-16 | 0.000 | 0.387 | +0.387 | `responses/baseline.jsonl:99`, `responses/dim-256.jsonl:99` |
| finmmeval-05 | 0.307 | 0.693 | +0.387 | `responses/baseline.jsonl:45`, `responses/dim-256.jsonl:45` |
| finmmeval-10 | 0.000 | 0.307 | +0.307 | `responses/baseline.jsonl:153`, `responses/dim-256.jsonl:153` |
| simpletext-15 | 0.000 | 0.237 | +0.237 | `responses/baseline.jsonl:116`, `responses/dim-256.jsonl:116` |
| bioasq-24 | 0.387 | 0.605 | +0.218 | `responses/baseline.jsonl:10`, `responses/dim-256.jsonl:10` |
| hipe-02 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:51`, `responses/dim-256.jsonl:51` |
| longeval-08 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:91`, `responses/dim-256.jsonl:91` |
| imageclef-28 | 0.416 | 0.000 | -0.416 | `responses/baseline.jsonl:69`, `responses/dim-256.jsonl:69` |
| finmmeval-11 | 0.531 | 0.296 | -0.235 | `responses/baseline.jsonl:47`, `responses/dim-256.jsonl:47` |
| imageclef-27 | 0.593 | 0.414 | -0.178 | `responses/baseline.jsonl:68`, `responses/dim-256.jsonl:68` |
| talentclef-15 | 0.610 | 0.441 | -0.168 | `responses/baseline.jsonl:123`, `responses/dim-256.jsonl:123` |
| touche-15 | 0.277 | 0.146 | -0.131 | `responses/baseline.jsonl:130`, `responses/dim-256.jsonl:130` |
| exist-15 | 0.631 | 0.500 | -0.131 | `responses/baseline.jsonl:41`, `responses/dim-256.jsonl:41` |
| imageclef-24 | 0.631 | 0.500 | -0.131 | `responses/baseline.jsonl:66`, `responses/dim-256.jsonl:66` |
| quantumclef-09 | 0.631 | 0.500 | -0.131 | `responses/baseline.jsonl:106`, `responses/dim-256.jsonl:106` |

### dim-256: Answer score (15 better, 10 worse, 25 tied)

| Question | baseline | dim-256 | Δ | Records |
|---|---|---|---|---|
| touche-06 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:188`, `responses/dim-256.jsonl:188` |
| pan-17 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:177`, `responses/dim-256.jsonl:177` |
| hipe-08 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:157`, `responses/dim-256.jsonl:157` |
| finmmeval-10 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:153`, `responses/dim-256.jsonl:153` |
| exist-03 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:148`, `responses/dim-256.jsonl:148` |
| eloquent-01 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:140`, `responses/dim-256.jsonl:140` |
| talentclef-05 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:187`, `responses/dim-256.jsonl:187` |
| talentclef-04 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:186`, `responses/dim-256.jsonl:186` |
| simpletext-17 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:184`, `responses/dim-256.jsonl:184` |
| longeval-05 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:173`, `responses/dim-256.jsonl:173` |
| hipe-07 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:156`, `responses/dim-256.jsonl:156` |
| imageclef-02 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:160`, `responses/dim-256.jsonl:160` |
| lifeclef-05 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:168`, `responses/dim-256.jsonl:168` |
| checkthat-05 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:135`, `responses/dim-256.jsonl:135` |
| checkthat-19 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:138`, `responses/dim-256.jsonl:138` |
| eloquent-12 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:142`, `responses/dim-256.jsonl:142` |
| exist-13 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:149`, `responses/dim-256.jsonl:149` |
| longeval-01 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:172`, `responses/dim-256.jsonl:172` |
| pan-02 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:175`, `responses/dim-256.jsonl:175` |
| pan-22 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:178`, `responses/dim-256.jsonl:178` |

### dim-256: Citation recall (10 better, 8 worse, 20 tied)

| Question | baseline | dim-256 | Δ | Records |
|---|---|---|---|---|
| longeval-05 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:173`, `responses/dim-256.jsonl:173` |
| touche-u1 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:190`, `responses/dim-256.jsonl:190` |
| pan-17 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:177`, `responses/dim-256.jsonl:177` |
| imageclef-30 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:164`, `responses/dim-256.jsonl:164` |
| exist-03 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:148`, `responses/dim-256.jsonl:148` |
| quantumclef-07 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:181`, `responses/dim-256.jsonl:181` |
| joker-10 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:165`, `responses/dim-256.jsonl:165` |
| finmmeval-06 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:152`, `responses/dim-256.jsonl:152` |
| bioasq-23 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:134`, `responses/dim-256.jsonl:134` |
| finmmeval-17 | 0.500 | 0.667 | +0.167 | `responses/baseline.jsonl:154`, `responses/dim-256.jsonl:154` |
| checkthat-u1 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:139`, `responses/dim-256.jsonl:139` |
| checkthat-05 | 1.000 | 0.333 | -0.667 | `responses/baseline.jsonl:135`, `responses/dim-256.jsonl:135` |
| checkthat-19 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:138`, `responses/dim-256.jsonl:138` |
| exist-13 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:149`, `responses/dim-256.jsonl:149` |
| imageclef-12 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:161`, `responses/dim-256.jsonl:161` |
| longeval-01 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:172`, `responses/dim-256.jsonl:172` |
| pan-22 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:178`, `responses/dim-256.jsonl:178` |
| pan-u1 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:179`, `responses/dim-256.jsonl:179` |

### dim-128: nDCG@6 (33 better, 34 worse, 113 tied)

| Question | baseline | dim-128 | Δ | Records |
|---|---|---|---|---|
| eloquent-06 | 0.000 | 0.631 | +0.631 | `responses/baseline.jsonl:23`, `responses/dim-128.jsonl:23` |
| talentclef-04 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:186`, `responses/dim-128.jsonl:186` |
| simpletext-11 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:114`, `responses/dim-128.jsonl:114` |
| pan-17 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:177`, `responses/dim-128.jsonl:177` |
| quantumclef-07 | 0.307 | 0.693 | +0.387 | `responses/baseline.jsonl:181`, `responses/dim-128.jsonl:181` |
| pan-16 | 0.000 | 0.387 | +0.387 | `responses/baseline.jsonl:99`, `responses/dim-128.jsonl:99` |
| finmmeval-05 | 0.307 | 0.693 | +0.387 | `responses/baseline.jsonl:45`, `responses/dim-128.jsonl:45` |
| bioasq-17 | 0.000 | 0.387 | +0.387 | `responses/baseline.jsonl:8`, `responses/dim-128.jsonl:8` |
| finmmeval-10 | 0.000 | 0.307 | +0.307 | `responses/baseline.jsonl:153`, `responses/dim-128.jsonl:153` |
| simpletext-04 | 0.387 | 0.651 | +0.264 | `responses/baseline.jsonl:111`, `responses/dim-128.jsonl:111` |
| checkthat-17 | 0.631 | 0.000 | -0.631 | `responses/baseline.jsonl:17`, `responses/dim-128.jsonl:17` |
| hipe-02 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:51`, `responses/dim-128.jsonl:51` |
| longeval-08 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:91`, `responses/dim-128.jsonl:91` |
| bioasq-08 | 0.431 | 0.000 | -0.431 | `responses/baseline.jsonl:4`, `responses/dim-128.jsonl:4` |
| imageclef-28 | 0.416 | 0.000 | -0.416 | `responses/baseline.jsonl:69`, `responses/dim-128.jsonl:69` |
| checkthat-02 | 0.387 | 0.000 | -0.387 | `responses/baseline.jsonl:11`, `responses/dim-128.jsonl:11` |
| touche-15 | 0.277 | 0.000 | -0.277 | `responses/baseline.jsonl:130`, `responses/dim-128.jsonl:130` |
| lifeclef-06 | 0.651 | 0.387 | -0.264 | `responses/baseline.jsonl:77`, `responses/dim-128.jsonl:77` |
| pan-22 | 0.246 | 0.000 | -0.246 | `responses/baseline.jsonl:178`, `responses/dim-128.jsonl:178` |
| finmmeval-13 | 0.604 | 0.384 | -0.220 | `responses/baseline.jsonl:48`, `responses/dim-128.jsonl:48` |

### dim-128: Answer score (13 better, 11 worse, 26 tied)

| Question | baseline | dim-128 | Δ | Records |
|---|---|---|---|---|
| talentclef-05 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:187`, `responses/dim-128.jsonl:187` |
| simpletext-17 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:184`, `responses/dim-128.jsonl:184` |
| pan-17 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:177`, `responses/dim-128.jsonl:177` |
| hipe-08 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:157`, `responses/dim-128.jsonl:157` |
| exist-03 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:148`, `responses/dim-128.jsonl:148` |
| eloquent-01 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:140`, `responses/dim-128.jsonl:140` |
| pan-02 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:175`, `responses/dim-128.jsonl:175` |
| longeval-05 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:173`, `responses/dim-128.jsonl:173` |
| lifeclef-22 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:171`, `responses/dim-128.jsonl:171` |
| joker-10 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:165`, `responses/dim-128.jsonl:165` |
| imageclef-02 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:160`, `responses/dim-128.jsonl:160` |
| imageclef-12 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:161`, `responses/dim-128.jsonl:161` |
| joker-11 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:166`, `responses/dim-128.jsonl:166` |
| longeval-01 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:172`, `responses/dim-128.jsonl:172` |
| bioasq-16 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:132`, `responses/dim-128.jsonl:132` |
| checkthat-05 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:135`, `responses/dim-128.jsonl:135` |
| eloquent-12 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:142`, `responses/dim-128.jsonl:142` |
| erisk-16 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:144`, `responses/dim-128.jsonl:144` |
| hipe-14 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:158`, `responses/dim-128.jsonl:158` |
| pan-22 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:178`, `responses/dim-128.jsonl:178` |

### dim-128: Citation recall (9 better, 6 worse, 20 tied)

| Question | baseline | dim-128 | Δ | Records |
|---|---|---|---|---|
| longeval-05 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:173`, `responses/dim-128.jsonl:173` |
| pan-17 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:177`, `responses/dim-128.jsonl:177` |
| imageclef-30 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:164`, `responses/dim-128.jsonl:164` |
| exist-03 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:148`, `responses/dim-128.jsonl:148` |
| quantumclef-07 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:181`, `responses/dim-128.jsonl:181` |
| joker-10 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:165`, `responses/dim-128.jsonl:165` |
| finmmeval-06 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:152`, `responses/dim-128.jsonl:152` |
| bioasq-23 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:134`, `responses/dim-128.jsonl:134` |
| finmmeval-17 | 0.500 | 0.667 | +0.167 | `responses/baseline.jsonl:154`, `responses/dim-128.jsonl:154` |
| imageclef-12 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:161`, `responses/dim-128.jsonl:161` |
| pan-22 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:178`, `responses/dim-128.jsonl:178` |
| checkthat-05 | 1.000 | 0.333 | -0.667 | `responses/baseline.jsonl:135`, `responses/dim-128.jsonl:135` |
| eloquent-12 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:142`, `responses/dim-128.jsonl:142` |
| simpletext-13 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:183`, `responses/dim-128.jsonl:183` |
| touche-u1 | 0.333 | 0.000 | -0.333 | `responses/baseline.jsonl:190`, `responses/dim-128.jsonl:190` |

### candidates-10: nDCG@6 (18 better, 8 worse, 154 tied)

| Question | baseline | candidates-10 | Δ | Records |
|---|---|---|---|---|
| eloquent-06 | 0.000 | 0.631 | +0.631 | `responses/baseline.jsonl:23`, `responses/candidates-10.jsonl:23` |
| simpletext-11 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:114`, `responses/candidates-10.jsonl:114` |
| pan-17 | 0.000 | 0.431 | +0.431 | `responses/baseline.jsonl:177`, `responses/candidates-10.jsonl:177` |
| quantumclef-07 | 0.307 | 0.693 | +0.387 | `responses/baseline.jsonl:181`, `responses/candidates-10.jsonl:181` |
| checkthat-21 | 0.000 | 0.387 | +0.387 | `responses/baseline.jsonl:19`, `responses/candidates-10.jsonl:19` |
| quantumclef-10 | 0.000 | 0.356 | +0.356 | `responses/baseline.jsonl:107`, `responses/candidates-10.jsonl:107` |
| quantumclef-12 | 0.000 | 0.264 | +0.264 | `responses/baseline.jsonl:108`, `responses/candidates-10.jsonl:108` |
| checkthat-19 | 0.264 | 0.501 | +0.237 | `responses/baseline.jsonl:138`, `responses/candidates-10.jsonl:138` |
| finmmeval-15 | 0.498 | 0.733 | +0.235 | `responses/baseline.jsonl:50`, `responses/candidates-10.jsonl:50` |
| bioasq-17 | 0.000 | 0.218 | +0.218 | `responses/baseline.jsonl:8`, `responses/candidates-10.jsonl:8` |
| checkthat-15 | 0.387 | 0.000 | -0.387 | `responses/baseline.jsonl:16`, `responses/candidates-10.jsonl:16` |
| touche-13 | 0.544 | 0.218 | -0.325 | `responses/baseline.jsonl:129`, `responses/candidates-10.jsonl:129` |
| lifeclef-06 | 0.651 | 0.387 | -0.264 | `responses/baseline.jsonl:77`, `responses/candidates-10.jsonl:77` |
| imageclef-25 | 0.624 | 0.387 | -0.237 | `responses/baseline.jsonl:67`, `responses/candidates-10.jsonl:67` |
| bioasq-16 | 0.218 | 0.000 | -0.218 | `responses/baseline.jsonl:132`, `responses/candidates-10.jsonl:132` |
| touche-15 | 0.277 | 0.146 | -0.131 | `responses/baseline.jsonl:130`, `responses/candidates-10.jsonl:130` |
| hipe-08 | 0.624 | 0.544 | -0.080 | `responses/baseline.jsonl:157`, `responses/candidates-10.jsonl:157` |
| bioasq-08 | 0.431 | 0.387 | -0.044 | `responses/baseline.jsonl:4`, `responses/candidates-10.jsonl:4` |

### candidates-10: Answer score (5 better, 7 worse, 38 tied)

| Question | baseline | candidates-10 | Δ | Records |
|---|---|---|---|---|
| touche-06 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:188`, `responses/candidates-10.jsonl:188` |
| pan-17 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:177`, `responses/candidates-10.jsonl:177` |
| lifeclef-10 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:169`, `responses/candidates-10.jsonl:169` |
| hipe-08 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:157`, `responses/candidates-10.jsonl:157` |
| bioasq-16 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:132`, `responses/candidates-10.jsonl:132` |
| bioasq-23 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:134`, `responses/candidates-10.jsonl:134` |
| checkthat-19 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:138`, `responses/candidates-10.jsonl:138` |
| erisk-07 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:143`, `responses/candidates-10.jsonl:143` |
| exist-13 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:149`, `responses/candidates-10.jsonl:149` |
| hipe-14 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:158`, `responses/candidates-10.jsonl:158` |
| imageclef-30 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:164`, `responses/candidates-10.jsonl:164` |
| joker-10 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:165`, `responses/candidates-10.jsonl:165` |

### candidates-10: Citation recall (4 better, 4 worse, 33 tied)

| Question | baseline | candidates-10 | Δ | Records |
|---|---|---|---|---|
| pan-17 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:177`, `responses/candidates-10.jsonl:177` |
| finmmeval-17 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:154`, `responses/candidates-10.jsonl:154` |
| exist-u1 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:151`, `responses/candidates-10.jsonl:151` |
| quantumclef-07 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:181`, `responses/candidates-10.jsonl:181` |
| hipe-14 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:158`, `responses/candidates-10.jsonl:158` |
| pan-22 | 1.000 | 0.333 | -0.667 | `responses/baseline.jsonl:178`, `responses/candidates-10.jsonl:178` |
| exist-13 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:149`, `responses/candidates-10.jsonl:149` |
| joker-10 | 0.667 | 0.333 | -0.333 | `responses/baseline.jsonl:165`, `responses/candidates-10.jsonl:165` |

### candidates-50: nDCG@6 (6 better, 8 worse, 166 tied)

| Question | baseline | candidates-50 | Δ | Records |
|---|---|---|---|---|
| eloquent-06 | 0.000 | 0.631 | +0.631 | `responses/baseline.jsonl:23`, `responses/candidates-50.jsonl:23` |
| quantumclef-07 | 0.307 | 0.693 | +0.387 | `responses/baseline.jsonl:181`, `responses/candidates-50.jsonl:181` |
| checkthat-21 | 0.000 | 0.264 | +0.264 | `responses/baseline.jsonl:19`, `responses/candidates-50.jsonl:19` |
| pan-22 | 0.246 | 0.414 | +0.168 | `responses/baseline.jsonl:178`, `responses/candidates-50.jsonl:178` |
| bioasq-04 | 0.500 | 0.631 | +0.131 | `responses/baseline.jsonl:2`, `responses/candidates-50.jsonl:2` |
| hipe-08 | 0.624 | 0.651 | +0.027 | `responses/baseline.jsonl:157`, `responses/candidates-50.jsonl:157` |
| touche-13 | 0.544 | 0.000 | -0.544 | `responses/baseline.jsonl:129`, `responses/candidates-50.jsonl:129` |
| lifeclef-07 | 0.387 | 0.000 | -0.387 | `responses/baseline.jsonl:78`, `responses/candidates-50.jsonl:78` |
| hipe-03 | 0.544 | 0.237 | -0.307 | `responses/baseline.jsonl:52`, `responses/candidates-50.jsonl:52` |
| hipe-15 | 0.296 | 0.167 | -0.129 | `responses/baseline.jsonl:56`, `responses/candidates-50.jsonl:56` |
| exist-04 | 0.500 | 0.431 | -0.069 | `responses/baseline.jsonl:36`, `responses/candidates-50.jsonl:36` |
| checkthat-19 | 0.264 | 0.237 | -0.027 | `responses/baseline.jsonl:138`, `responses/candidates-50.jsonl:138` |
| hipe-14 | 0.151 | 0.139 | -0.012 | `responses/baseline.jsonl:158`, `responses/candidates-50.jsonl:158` |
| joker-14 | 0.151 | 0.139 | -0.012 | `responses/baseline.jsonl:75`, `responses/candidates-50.jsonl:75` |

### candidates-50: Answer score (5 better, 3 worse, 42 tied)

| Question | baseline | candidates-50 | Δ | Records |
|---|---|---|---|---|
| hipe-08 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:157`, `responses/candidates-50.jsonl:157` |
| pan-17 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:177`, `responses/candidates-50.jsonl:177` |
| joker-10 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:165`, `responses/candidates-50.jsonl:165` |
| finmmeval-10 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:153`, `responses/candidates-50.jsonl:153` |
| bioasq-16 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:132`, `responses/candidates-50.jsonl:132` |
| checkthat-19 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:138`, `responses/candidates-50.jsonl:138` |
| hipe-14 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:158`, `responses/candidates-50.jsonl:158` |
| imageclef-30 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:164`, `responses/candidates-50.jsonl:164` |

### candidates-50: Citation recall (2 better, 3 worse, 37 tied)

| Question | baseline | candidates-50 | Δ | Records |
|---|---|---|---|---|
| quantumclef-07 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:181`, `responses/candidates-50.jsonl:181` |
| joker-10 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:165`, `responses/candidates-50.jsonl:165` |
| checkthat-u1 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:139`, `responses/candidates-50.jsonl:139` |
| checkthat-19 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:138`, `responses/candidates-50.jsonl:138` |
| pan-22 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:178`, `responses/candidates-50.jsonl:178` |

### dense-only: nDCG@6 (40 better, 42 worse, 98 tied)

| Question | baseline | dense-only | Δ | Records |
|---|---|---|---|---|
| simpletext-11 | 0.000 | 0.631 | +0.631 | `responses/baseline.jsonl:114`, `responses/dense-only.jsonl:114` |
| quantumclef-10 | 0.000 | 0.631 | +0.631 | `responses/baseline.jsonl:107`, `responses/dense-only.jsonl:107` |
| pan-16 | 0.000 | 0.431 | +0.431 | `responses/baseline.jsonl:99`, `responses/dense-only.jsonl:99` |
| bioasq-16 | 0.218 | 0.624 | +0.406 | `responses/baseline.jsonl:132`, `responses/dense-only.jsonl:132` |
| erisk-18 | 0.264 | 0.651 | +0.387 | `responses/baseline.jsonl:146`, `responses/dense-only.jsonl:146` |
| quantumclef-12 | 0.000 | 0.387 | +0.387 | `responses/baseline.jsonl:108`, `responses/dense-only.jsonl:108` |
| checkthat-21 | 0.000 | 0.387 | +0.387 | `responses/baseline.jsonl:19`, `responses/dense-only.jsonl:19` |
| quantumclef-07 | 0.307 | 0.624 | +0.317 | `responses/baseline.jsonl:181`, `responses/dense-only.jsonl:181` |
| imageclef-08 | 0.387 | 0.693 | +0.307 | `responses/baseline.jsonl:60`, `responses/dense-only.jsonl:60` |
| simpletext-04 | 0.387 | 0.651 | +0.264 | `responses/baseline.jsonl:111`, `responses/dense-only.jsonl:111` |
| eloquent-03 | 0.544 | 0.000 | -0.544 | `responses/baseline.jsonl:21`, `responses/dense-only.jsonl:21` |
| joker-07 | 0.544 | 0.000 | -0.544 | `responses/baseline.jsonl:73`, `responses/dense-only.jsonl:73` |
| bioasq-04 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:2`, `responses/dense-only.jsonl:2` |
| erisk-15 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:33`, `responses/dense-only.jsonl:33` |
| exist-04 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:36`, `responses/dense-only.jsonl:36` |
| longeval-05 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:173`, `responses/dense-only.jsonl:173` |
| talentclef-07 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:117`, `responses/dense-only.jsonl:117` |
| erisk-17 | 0.431 | 0.000 | -0.431 | `responses/baseline.jsonl:145`, `responses/dense-only.jsonl:145` |
| imageclef-12 | 0.431 | 0.000 | -0.431 | `responses/baseline.jsonl:161`, `responses/dense-only.jsonl:161` |
| finmmeval-17 | 0.387 | 0.000 | -0.387 | `responses/baseline.jsonl:154`, `responses/dense-only.jsonl:154` |

### dense-only: Answer score (9 better, 16 worse, 25 tied)

| Question | baseline | dense-only | Δ | Records |
|---|---|---|---|---|
| touche-06 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:188`, `responses/dense-only.jsonl:188` |
| talentclef-05 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:187`, `responses/dense-only.jsonl:187` |
| simpletext-17 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:184`, `responses/dense-only.jsonl:184` |
| lifeclef-10 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:169`, `responses/dense-only.jsonl:169` |
| exist-03 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:148`, `responses/dense-only.jsonl:148` |
| eloquent-01 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:140`, `responses/dense-only.jsonl:140` |
| pan-02 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:175`, `responses/dense-only.jsonl:175` |
| lifeclef-22 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:171`, `responses/dense-only.jsonl:171` |
| erisk-18 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:146`, `responses/dense-only.jsonl:146` |
| checkthat-11 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:136`, `responses/dense-only.jsonl:136` |
| exist-17 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:150`, `responses/dense-only.jsonl:150` |
| imageclef-02 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:160`, `responses/dense-only.jsonl:160` |
| imageclef-12 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:161`, `responses/dense-only.jsonl:161` |
| joker-11 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:166`, `responses/dense-only.jsonl:166` |
| longeval-01 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:172`, `responses/dense-only.jsonl:172` |
| simpletext-13 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:183`, `responses/dense-only.jsonl:183` |
| bioasq-16 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:132`, `responses/dense-only.jsonl:132` |
| bioasq-18 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:133`, `responses/dense-only.jsonl:133` |
| checkthat-19 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:138`, `responses/dense-only.jsonl:138` |

### dense-only: Citation recall (7 better, 6 worse, 18 tied)

| Question | baseline | dense-only | Δ | Records |
|---|---|---|---|---|
| touche-u1 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:190`, `responses/dense-only.jsonl:190` |
| pan-17 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:177`, `responses/dense-only.jsonl:177` |
| imageclef-30 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:164`, `responses/dense-only.jsonl:164` |
| exist-03 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:148`, `responses/dense-only.jsonl:148` |
| quantumclef-07 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:181`, `responses/dense-only.jsonl:181` |
| joker-10 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:165`, `responses/dense-only.jsonl:165` |
| bioasq-23 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:134`, `responses/dense-only.jsonl:134` |
| checkthat-11 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:136`, `responses/dense-only.jsonl:136` |
| pan-u1 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:179`, `responses/dense-only.jsonl:179` |
| simpletext-13 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:183`, `responses/dense-only.jsonl:183` |
| bioasq-18 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:133`, `responses/dense-only.jsonl:133` |
| erisk-07 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:143`, `responses/dense-only.jsonl:143` |
| hipe-14 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:158`, `responses/dense-only.jsonl:158` |

### bm25-only: nDCG@6 (29 better, 53 worse, 98 tied)

| Question | baseline | bm25-only | Δ | Records |
|---|---|---|---|---|
| pan-17 | 0.000 | 0.631 | +0.631 | `responses/baseline.jsonl:177`, `responses/bm25-only.jsonl:177` |
| hipe-11 | 0.000 | 0.631 | +0.631 | `responses/baseline.jsonl:54`, `responses/bm25-only.jsonl:54` |
| talentclef-04 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:186`, `responses/bm25-only.jsonl:186` |
| eloquent-06 | 0.000 | 0.431 | +0.431 | `responses/baseline.jsonl:23`, `responses/bm25-only.jsonl:23` |
| simpletext-13 | 0.307 | 0.693 | +0.387 | `responses/baseline.jsonl:183`, `responses/bm25-only.jsonl:183` |
| quantumclef-07 | 0.307 | 0.693 | +0.387 | `responses/baseline.jsonl:181`, `responses/bm25-only.jsonl:181` |
| bioasq-17 | 0.000 | 0.387 | +0.387 | `responses/baseline.jsonl:8`, `responses/bm25-only.jsonl:8` |
| finmmeval-05 | 0.307 | 0.651 | +0.344 | `responses/baseline.jsonl:45`, `responses/bm25-only.jsonl:45` |
| lifeclef-07 | 0.387 | 0.631 | +0.244 | `responses/baseline.jsonl:78`, `responses/bm25-only.jsonl:78` |
| imageclef-12 | 0.431 | 0.631 | +0.200 | `responses/baseline.jsonl:161`, `responses/bm25-only.jsonl:161` |
| touche-13 | 0.544 | 0.000 | -0.544 | `responses/baseline.jsonl:129`, `responses/bm25-only.jsonl:129` |
| longeval-08 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:91`, `responses/bm25-only.jsonl:91` |
| hipe-12 | 0.733 | 0.235 | -0.498 | `responses/baseline.jsonl:55`, `responses/bm25-only.jsonl:55` |
| bioasq-08 | 0.431 | 0.000 | -0.431 | `responses/baseline.jsonl:4`, `responses/bm25-only.jsonl:4` |
| lifeclef-10 | 0.431 | 0.000 | -0.431 | `responses/baseline.jsonl:169`, `responses/bm25-only.jsonl:169` |
| finmmeval-13 | 0.604 | 0.182 | -0.422 | `responses/baseline.jsonl:48`, `responses/bm25-only.jsonl:48` |
| imageclef-28 | 0.416 | 0.000 | -0.416 | `responses/baseline.jsonl:69`, `responses/bm25-only.jsonl:69` |
| checkthat-02 | 0.387 | 0.000 | -0.387 | `responses/baseline.jsonl:11`, `responses/bm25-only.jsonl:11` |
| checkthat-15 | 0.387 | 0.000 | -0.387 | `responses/baseline.jsonl:16`, `responses/bm25-only.jsonl:16` |
| talentclef-05 | 0.387 | 0.000 | -0.387 | `responses/baseline.jsonl:187`, `responses/bm25-only.jsonl:187` |

### bm25-only: Answer score (10 better, 10 worse, 30 tied)

| Question | baseline | bm25-only | Δ | Records |
|---|---|---|---|---|
| talentclef-04 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:186`, `responses/bm25-only.jsonl:186` |
| pan-17 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:177`, `responses/bm25-only.jsonl:177` |
| hipe-08 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:157`, `responses/bm25-only.jsonl:157` |
| exist-03 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:148`, `responses/bm25-only.jsonl:148` |
| longeval-05 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:173`, `responses/bm25-only.jsonl:173` |
| lifeclef-22 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:171`, `responses/bm25-only.jsonl:171` |
| joker-10 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:165`, `responses/bm25-only.jsonl:165` |
| finmmeval-06 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:152`, `responses/bm25-only.jsonl:152` |
| eloquent-01 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:140`, `responses/bm25-only.jsonl:140` |
| bioasq-16 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:132`, `responses/bm25-only.jsonl:132` |
| exist-17 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:150`, `responses/bm25-only.jsonl:150` |
| imageclef-02 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:160`, `responses/bm25-only.jsonl:160` |
| imageclef-12 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:161`, `responses/bm25-only.jsonl:161` |
| imageclef-18 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:162`, `responses/bm25-only.jsonl:162` |
| lifeclef-17 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:170`, `responses/bm25-only.jsonl:170` |
| quantumclef-07 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:181`, `responses/bm25-only.jsonl:181` |
| simpletext-06 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:182`, `responses/bm25-only.jsonl:182` |
| checkthat-19 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:138`, `responses/bm25-only.jsonl:138` |
| eloquent-12 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:142`, `responses/bm25-only.jsonl:142` |
| finmmeval-17 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:154`, `responses/bm25-only.jsonl:154` |

### bm25-only: Citation recall (7 better, 3 worse, 21 tied)

| Question | baseline | bm25-only | Δ | Records |
|---|---|---|---|---|
| longeval-05 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:173`, `responses/bm25-only.jsonl:173` |
| pan-17 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:177`, `responses/bm25-only.jsonl:177` |
| exist-03 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:148`, `responses/bm25-only.jsonl:148` |
| joker-10 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:165`, `responses/bm25-only.jsonl:165` |
| finmmeval-06 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:152`, `responses/bm25-only.jsonl:152` |
| bioasq-23 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:134`, `responses/bm25-only.jsonl:134` |
| imageclef-30 | 0.333 | 0.667 | +0.333 | `responses/baseline.jsonl:164`, `responses/bm25-only.jsonl:164` |
| eloquent-12 | 1.000 | 0.333 | -0.667 | `responses/baseline.jsonl:142`, `responses/bm25-only.jsonl:142` |
| exist-17 | 1.000 | 0.333 | -0.667 | `responses/baseline.jsonl:150`, `responses/bm25-only.jsonl:150` |
| pan-22 | 1.000 | 0.333 | -0.667 | `responses/baseline.jsonl:178`, `responses/bm25-only.jsonl:178` |

### no-intro: nDCG@6 (153 better, 0 worse, 27 tied)

| Question | baseline | no-intro | Δ | Records |
|---|---|---|---|---|
| quantumclef-07 | 0.307 | 1.000 | +0.693 | `responses/baseline.jsonl:181`, `responses/no-intro.jsonl:181` |
| eloquent-06 | 0.000 | 0.631 | +0.631 | `responses/baseline.jsonl:23`, `responses/no-intro.jsonl:23` |
| simpletext-04 | 0.387 | 0.877 | +0.490 | `responses/baseline.jsonl:111`, `responses/no-intro.jsonl:111` |
| imageclef-08 | 0.387 | 0.877 | +0.490 | `responses/baseline.jsonl:60`, `responses/no-intro.jsonl:60` |
| eloquent-03 | 0.544 | 1.000 | +0.456 | `responses/baseline.jsonl:21`, `responses/no-intro.jsonl:21` |
| talentclef-15 | 0.610 | 1.000 | +0.390 | `responses/baseline.jsonl:123`, `responses/no-intro.jsonl:123` |
| touche-12 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:128`, `responses/no-intro.jsonl:128` |
| touche-09 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:189`, `responses/no-intro.jsonl:189` |
| touche-08 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:126`, `responses/no-intro.jsonl:126` |
| touche-06 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:188`, `responses/no-intro.jsonl:188` |

### no-intro: Answer score (8 better, 10 worse, 32 tied)

| Question | baseline | no-intro | Δ | Records |
|---|---|---|---|---|
| lifeclef-22 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:171`, `responses/no-intro.jsonl:171` |
| hipe-08 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:157`, `responses/no-intro.jsonl:157` |
| exist-03 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:148`, `responses/no-intro.jsonl:148` |
| touche-06 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:188`, `responses/no-intro.jsonl:188` |
| talentclef-05 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:187`, `responses/no-intro.jsonl:187` |
| simpletext-17 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:184`, `responses/no-intro.jsonl:184` |
| pan-17 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:177`, `responses/no-intro.jsonl:177` |
| eloquent-01 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:140`, `responses/no-intro.jsonl:140` |
| erisk-07 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:143`, `responses/no-intro.jsonl:143` |
| imageclef-02 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:160`, `responses/no-intro.jsonl:160` |
| imageclef-12 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:161`, `responses/no-intro.jsonl:161` |
| lifeclef-17 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:170`, `responses/no-intro.jsonl:170` |
| bioasq-16 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:132`, `responses/no-intro.jsonl:132` |
| checkthat-19 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:138`, `responses/no-intro.jsonl:138` |
| exist-13 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:149`, `responses/no-intro.jsonl:149` |
| exist-17 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:150`, `responses/no-intro.jsonl:150` |
| lifeclef-05 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:168`, `responses/no-intro.jsonl:168` |
| longeval-05 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:173`, `responses/no-intro.jsonl:173` |

### no-intro: Citation recall (8 better, 6 worse, 22 tied)

| Question | baseline | no-intro | Δ | Records |
|---|---|---|---|---|
| pan-17 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:177`, `responses/no-intro.jsonl:177` |
| exist-03 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:148`, `responses/no-intro.jsonl:148` |
| finmmeval-17 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:154`, `responses/no-intro.jsonl:154` |
| quantumclef-07 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:181`, `responses/no-intro.jsonl:181` |
| joker-10 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:165`, `responses/no-intro.jsonl:165` |
| finmmeval-06 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:152`, `responses/no-intro.jsonl:152` |
| bioasq-23 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:134`, `responses/no-intro.jsonl:134` |
| imageclef-30 | 0.333 | 0.667 | +0.333 | `responses/baseline.jsonl:164`, `responses/no-intro.jsonl:164` |
| imageclef-12 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:161`, `responses/no-intro.jsonl:161` |
| exist-13 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:149`, `responses/no-intro.jsonl:149` |
| exist-17 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:150`, `responses/no-intro.jsonl:150` |
| hipe-07 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:156`, `responses/no-intro.jsonl:156` |
| lifeclef-05 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:168`, `responses/no-intro.jsonl:168` |
| pan-u1 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:179`, `responses/no-intro.jsonl:179` |

### shuffled-control: nDCG@6 (0 better, 161 worse, 19 tied)

| Question | baseline | shuffled-control | Δ | Records |
|---|---|---|---|---|
| hipe-12 | 0.733 | 0.000 | -0.733 | `responses/baseline.jsonl:55`, `responses/shuffled-control.jsonl:55` |
| imageclef-22 | 0.733 | 0.000 | -0.733 | `responses/baseline.jsonl:163`, `responses/shuffled-control.jsonl:158` |
| imageclef-30 | 0.733 | 0.000 | -0.733 | `responses/baseline.jsonl:164`, `responses/shuffled-control.jsonl:159` |
| touche-07 | 0.733 | 0.000 | -0.733 | `responses/baseline.jsonl:125`, `responses/shuffled-control.jsonl:125` |
| bioasq-03 | 0.693 | 0.000 | -0.693 | `responses/baseline.jsonl:131`, `responses/shuffled-control.jsonl:131` |
| bioasq-09 | 0.693 | 0.000 | -0.693 | `responses/baseline.jsonl:5`, `responses/shuffled-control.jsonl:5` |
| eloquent-01 | 0.693 | 0.000 | -0.693 | `responses/baseline.jsonl:140`, `responses/shuffled-control.jsonl:139` |
| erisk-14 | 0.693 | 0.000 | -0.693 | `responses/baseline.jsonl:32`, `responses/shuffled-control.jsonl:32` |
| exist-13 | 0.693 | 0.000 | -0.693 | `responses/baseline.jsonl:149`, `responses/shuffled-control.jsonl:147` |
| finmmeval-02 | 0.693 | 0.000 | -0.693 | `responses/baseline.jsonl:44`, `responses/shuffled-control.jsonl:44` |
