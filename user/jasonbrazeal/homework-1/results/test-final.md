# Evaluation summary: 2026-10-31T19-59-34Z-2e89022

- Config: `eval/configs/final.json`; split `test`
- Git: `2e89022` (uncommitted changes)
- Generator `gemma3:4b` and judge `gemma3:12b`, both fixed across systems
- Started 2026-10-31T19:59:34.603086+00:00, ended 2026-10-31T20:20:38.955881+00:00
- Questions: 120 retrieval, 40 generation
- **Reference answers:** 40 of 40 are drafted and not yet human-verified, so correctness numbers are provisional.
- **Judge validation:** compare a hand-labeled sample with the judge (`eval/judge_agreement.py`) before trusting generation numbers.

Primary metrics, fixed in advance: retrieval nDCG@6; generation answer score (correctness with abstention scored 0, answerable questions) and citation recall (answered questions). Each p-value comes from a two-sided paired sign-flip permutation test (10,000 permutations) over per-question deltas against `baseline`. Every number comes from `metrics/<system>.json`, which is derived from `responses/<system>.jsonl`.

## Retrieval

| System | n | nDCG@6 | Recall@6 | MRR@6 | Hit@6 | P@6 | Recall@20 | Recall@50 | Recall@100 | Paper recall@6 | p50 latency (s) | Index (MB) | Ingest (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 120 | 0.452 | 0.740 | 0.370 | 0.858 | 0.167 | 0.971 | 0.986 | 0.989 | 0.946 | 0.14 | 344 | 538 |
| final | 120 | 0.676 | 0.781 | 0.694 | 0.908 | 0.178 | 0.971 | 0.986 | 0.989 | 0.946 | 0.15 | 344 | 538 |

nDCG@6 by question category:

| System | single-paper | synthesis |
|---|---|---|
| baseline | 0.477 (n=95) | 0.356 (n=25) |
| final | 0.719 (n=95) | 0.511 (n=25) |

Paired comparison with the baseline on nDCG@6:

| System | n | Baseline | System | Δ | Better / worse / tied | p |
|---|---|---|---|---|---|---|
| final | 120 | 0.452 | 0.676 | +0.224 | 100 / 0 / 20 | 0.0001 |

## Generation

| System | n | Answer score | Answer rate (answerable) | Abstention (unanswerable) | Correctness | Completeness | Relevance | Citation precision | Citation recall | Mean words | Unsolicited | Chain failures | Errors (gen/judge) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 40 | 0.603 | 76% | 83% | 0.788 | 0.808 | 1.000 | 0.942 | 0.870 | 64 | 11% | 0 | 0/0 |
| final | 40 | 0.574 | 68% | 100% | 0.848 | 0.913 | 1.000 | 0.919 | 0.928 | 66 | 0% | 2 | 0/0 |

Answered answerable questions by groundedness (all claims supported) and correctness. Grounded but wrong points at retrieval or the corpus, correct but ungrounded means answering from memory, and neither means hallucination.

| System | Grounded, correct | Grounded, not correct | Ungrounded, correct | Ungrounded, not correct |
|---|---|---|---|---|
| baseline | 16 | 5 | 0 | 5 |
| final | 17 | 2 | 0 | 4 |

Paired comparison with the baseline on answer score:

| System | n | Baseline | System | Δ | Better / worse / tied | p |
|---|---|---|---|---|---|---|
| final | 34 | 0.603 | 0.574 | -0.029 | 8 / 9 / 17 | 0.8728 |

Paired comparison with the baseline on citation recall:

| System | n | Baseline | System | Δ | Better / worse / tied | p |
|---|---|---|---|---|---|---|
| final | 19 | 0.912 | 0.930 | +0.018 | 3 / 3 / 13 | 1.0000 |

## Per-question deltas

The 10 largest gains and losses per system and primary metric. Complete deltas are in `metrics/<system>.json` under `comparison`.

### final: nDCG@6 (100 better, 0 worse, 20 tied)

| Question | baseline | final | Δ | Records |
|---|---|---|---|---|
| joker-12 | 0.387 | 0.850 | +0.463 | `responses/baseline.jsonl:52`, `responses/final.jsonl:52` |
| longeval-06 | 0.000 | 0.387 | +0.387 | `responses/baseline.jsonl:113`, `responses/final.jsonl:113` |
| touche-02 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:126`, `responses/final.jsonl:126` |
| touche-01 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:125`, `responses/final.jsonl:125` |
| talentclef-03 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:81`, `responses/final.jsonl:81` |
| talentclef-02 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:80`, `responses/final.jsonl:80` |
| talentclef-01 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:79`, `responses/final.jsonl:79` |
| simpletext-12 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:76`, `responses/final.jsonl:76` |
| simpletext-09 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:121`, `responses/final.jsonl:121` |
| simpletext-05 | 0.631 | 1.000 | +0.369 | `responses/baseline.jsonl:120`, `responses/final.jsonl:120` |

### final: Answer score (8 better, 9 worse, 17 tied)

| Question | baseline | final | Δ | Records |
|---|---|---|---|---|
| longeval-06 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:113`, `responses/final.jsonl:113` |
| finmmeval-03 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:99`, `responses/final.jsonl:99` |
| bioasq-06 | 0.000 | 1.000 | +1.000 | `responses/baseline.jsonl:87`, `responses/final.jsonl:87` |
| talentclef-06 | 0.000 | 0.500 | +0.500 | `responses/baseline.jsonl:122`, `responses/final.jsonl:122` |
| pan-23 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:117`, `responses/final.jsonl:117` |
| imageclef-26 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:105`, `responses/final.jsonl:105` |
| finmmeval-08 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:100`, `responses/final.jsonl:100` |
| exist-12 | 0.500 | 1.000 | +0.500 | `responses/baseline.jsonl:98`, `responses/final.jsonl:98` |
| pan-07 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:116`, `responses/final.jsonl:116` |
| quantumclef-06 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:118`, `responses/final.jsonl:118` |
| simpletext-09 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:121`, `responses/final.jsonl:121` |
| touche-01 | 1.000 | 0.000 | -1.000 | `responses/baseline.jsonl:125`, `responses/final.jsonl:125` |
| eloquent-07 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:93`, `responses/final.jsonl:93` |
| imageclef-09 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:103`, `responses/final.jsonl:103` |
| imageclef-21 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:104`, `responses/final.jsonl:104` |
| lifeclef-11 | 0.500 | 0.000 | -0.500 | `responses/baseline.jsonl:110`, `responses/final.jsonl:110` |
| talentclef-12 | 1.000 | 0.500 | -0.500 | `responses/baseline.jsonl:123`, `responses/final.jsonl:123` |

### final: Citation recall (3 better, 3 worse, 13 tied)

| Question | baseline | final | Δ | Records |
|---|---|---|---|---|
| pan-23 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:117`, `responses/final.jsonl:117` |
| exist-02 | 0.333 | 1.000 | +0.667 | `responses/baseline.jsonl:97`, `responses/final.jsonl:97` |
| exist-12 | 0.667 | 1.000 | +0.333 | `responses/baseline.jsonl:98`, `responses/final.jsonl:98` |
| touche-01 | 1.000 | 0.333 | -0.667 | `responses/baseline.jsonl:125`, `responses/final.jsonl:125` |
| erisk-10 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:96`, `responses/final.jsonl:96` |
| talentclef-12 | 1.000 | 0.667 | -0.333 | `responses/baseline.jsonl:123`, `responses/final.jsonl:123` |
