# CLEF RAG baseline on original questions

For a standalone explanation of the homework, the experiments, and the final outcome, start with the [CLEF RAG report](REPORT.md).

[questions-original.json](questions-original.json) contains 10 original questions with 11 verified PDF-page labels. Nine questions use evidence beyond page one. The set includes open searches, named papers, track filters, and one comparison that requires two separate papers. Page numbers count from the start of each PDF. This is a development set for comparing changes.

## Retrieval on the unchanged starter

| Cutoff | Recall | MRR | nDCG |
|---|---:|---:|---:|
| 1 | 0.100 | 0.100 | 0.100 |
| 3 | 0.550 | 0.333 | 0.383 |
| 6 | 0.700 | 0.350 | 0.440 |

Seven of ten questions retrieved at least one annotated page for each required paper within the six-passage budget. The missed IDs were `orig-01`, `orig-03`, and `orig-05`. The first retrieved page was PDF page 1 for all ten questions, and only one of those first pages matched a gold label. The two-paper question retrieved one required page at position 3 and the other at position 6. These results give us a reason to test placing the ranked passages ahead of the pinned opening passage while preserving the same passage budget and ranker settings.

## Full answers on the same ten questions

The automated citation check accepted seven answers. I checked the requested facts against the answer key and saved citations. Six answers covered all requested facts, one was incomplete, one abstained, and two hit errors.

| Question | Result | Notes |
|---|---|---|
| orig-01 | Routing error | The metadata classifier returned a track that did not match the catalog label. |
| orig-02 | Complete | Correctly identified MAP and nDCG at 5, 10, and 100. |
| orig-03 | Abstained | The retrieved passages missed the labeled page with the hidden test segment count. |
| orig-04 | Complete | Found the 0–3 grading scale and reciprocal rank fusion. |
| orig-05 | Complete | Cited paper450 page 17, which supports the answer. The gold page in the overview was absent from the returned list. |
| orig-06 | Output limit | Both required pages were retrieved in the retrieval-only run. A full-answer model call reached its output limit. |
| orig-07 | Partial | Reported macro F1 and omitted the required subset of fallacious arguments. The cited passage includes both facts. |
| orig-08 | Complete | Reported the negative, non-significant correlation. |
| orig-09 | Complete | Reported k-medoids, cosine distance, and 10, 25, and 50 groups. |
| orig-10 | Complete | Correctly reported both values and cited paper446 page 5, where the abstract's figures are repeated. |

The two generation errors stay in the results. For ranking comparisons, use the retrieval-only scores, which cover all ten questions.

## Saved baseline and reproducibility

The run used stock commit `2e89022`, index generation `build-fa3fe2011a1b4258ba77388432faf902`, `embeddinggemma:300m`, and `gemma3:4b`. The frozen question file has SHA-256 `938bb169550ae8020792cc262fcaa2cf452bd22d3840250afe1e834f4236f689`. Job `7569022` completed the retrieval-only report. Editor step `7565974.6` and job `7569205` evaluated the first and last five questions, respectively, with matching index and model settings. Their combined full-answer report is `evaluation-final.json`. All reports are under `~/scratch/clef-rag/baseline-2e89022/original-v1/`. The original pilot reports are one directory above, in `reports/`.

An active Ollama server on the same allocated compute node is needed for these commands. From `homework_1/clef-rag/`, use the existing index and the original questions:

```bash
baseline="$HOME/scratch/clef-rag/baseline-2e89022"
questions="$HOME/fall-2026-interest-group-projects/user/ChakPC/homework-1/clef-rag/questions-original.json"
clef_rag="$HOME/scratch/venvs/clef-rag/bin/clef-rag"
"$clef_rag" evaluate --index-dir "$baseline/index" --model gemma3:4b \
  --questions "$questions" --retrieval-only --output "$baseline/original-recheck-retrieval.json"
"$clef_rag" evaluate --index-dir "$baseline/index" --model gemma3:4b \
  --questions "$questions" --output "$baseline/original-recheck-full.json"
```

See [the tuning controls](TUNING.md) for the starter settings and likely effects of changing them. The [ranking and model experiments](EXPERIMENTS.md) track the measured effects.
