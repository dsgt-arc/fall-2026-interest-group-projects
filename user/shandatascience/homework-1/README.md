# Homework 1A — CLEF RAG retrieval experiment

**Research question:** Can we rank evidence from inside CLEF papers earlier without losing the introductory context used by answer generation?

On 27 questions from a previously published sample set, moving the leading paper's introduction to the final evidence slot in open searches raised nDCG@6 from **0.483 to 0.672**, but lowered Hit@6 from **0.852 to 0.815**. The original pilot's Hit@6 remained **1.000**, while Hit@1 fell from **1.000 to 0.833**. The 34 unit tests pass. This is an exploratory comparison, not a new independent held-out confirmation: the sample authors already analyzed these questions and their work informed this experiment.

## 1. Baseline and why evaluation matters

The supplied system indexes CLEF working-note PDFs, searches with semantic embeddings and BM25, combines rankings by reciprocal rank fusion, and supplies up to six passages to Gemma for cited answers. Its equal-weight baseline puts an opening passage for the leading paper first; explicitly selected papers each receive opening context. That context can help identify a paper's own method, but it occupies a retrieval slot even when the question concerns a later page.

The supplied pilot is useful as a regression check, but has limited ability to distinguish ranking quality: many questions give paper filters, all page judgments are page 1, and introductions are deliberately placed first. The baseline achieved nDCG@6 and Hit@6 of 1.000 on the 12 retrieval cases. We also wrote five unfiltered questions in `questions.json`, checked their one-page judgments against the PDFs, and compared the baseline to a lexical-heavy candidate. That exploratory set produced Hit@1 of 3/5 versus 4/5 and Hit@3 of 4/5 versus 5/5, respectively; it was used to explore the candidate and is not independent confirmation.

## 2. Questions and method

Following the evaluation approach in the [ssathish30 submission](../../ssathish30/homework-1/README.md), we independently ran its existing `eval/questions-hard-test.json` on our indexed corpus. This is the sample author's test split, **not a new test set authored for this experiment**. Retrieval-only mode scores 27 questions and skips its two catalog/unsupported cases. The sample's questions target pages beyond page 1; many were machine-drafted and do not have exhaustive relevance judgments. See the source submission for its construction and limitations.

All five hard-set arms use the same index and embedding digest, 20 candidates per retriever, fusion constant 60, and six final passages. The index manifest reports 512 catalog entries, 21,046 passages, and embeddinggemma:300m digest `85462619ee72…`. No chat model generates answers during retrieval-only evaluation. Configurations vary semantic/lexical weights and introduction placement:

- **Baseline:** 0.50/0.50, opening passage first.
- **Lexical-heavy:** 0.25/0.75, opening passage first.
- **No introduction:** 0.50/0.50, do not force an opening passage.
- **No introduction, lexical-heavy:** 0.25/0.75, do not force an opening passage.
- **Selected candidate:** 0.50/0.50, put the leading paper's opening passage last for open searches; retain opening-first behavior for explicitly named papers. If the introduction overlaps a selected passage, the remaining slot is filled with the next non-overlapping ranked passage.

This last idea is inspired by the [GoldenJacket submission](../../GoldenJacket/homework-1/README.md). We did not implement its exact-vector search or claim its results as our own. The sample authors' earlier analysis and this repeated use of their test data mean the results below are exploratory and vulnerable to selection bias.

## 3. Results

| Configuration | Hit@1 | Hit@6 | MRR@6 | nDCG@6 |
| --- | ---: | ---: | ---: | ---: |
| Equal weights, introduction first | 0.000 | 0.852 | 0.384 | 0.483 |
| Lexical-heavy, introduction first | 0.000 | 0.852 | 0.372 | 0.475 |
| Equal weights, no introduction | 0.630 | 0.852 | 0.725 | 0.708 |
| Lexical-heavy, no introduction | 0.593 | 0.852 | 0.701 | 0.710 |
| **Equal weights, introduction last** | **0.556** | **0.815** | **0.670** | **0.672** |

All arms scored 27/27 questions with zero errors. The lexical-heavy arm changes nDCG@6 by −0.008 versus equal weights with introductions first (2 wins, 4 losses, 21 ties). The introduction-last arm changes nDCG@6 by +0.189 (20 wins, 1 loss, 6 ties); a two-sided paired sign-permutation estimate using 100,000 samples and seed 42 is approximately 0.00052. This describes this reused set and does not correct for exploring multiple alternatives or establish generalization. The early-rank gain is unsurprising because this set's labeled pages are all beyond page 1. Intro-last also loses one Hit@6 compared with the baseline: ranking and coverage do not always move together.

| Original pilot | Hit@1 | Hit@6 | nDCG@6 | Scored |
| --- | ---: | ---: | ---: | ---: |
| Equal weights, introduction first | 1.000 | 1.000 | 1.000 | 12 |
| Equal weights, no introduction | 0.083 | 0.417 | 0.246 | 12 |
| Equal weights, introduction last | 0.833 | 1.000 | 0.898 | 12 |

Dropping introductory context entirely substantially hurts this page-one-focused pilot. Keeping it last preserves Hit@6 but delays some judged pages, so this change is not an unqualified improvement. Because the same pilot helped select the candidate, it is a regression check, not an independent test.

## 4. Own questions and answer checks

The five questions, gold pages, and baseline and earlier lexical-heavy answer outputs are in `questions.json`, `baseline-answers.json`, and `candidate-answers.json`. Both systems produced the core expected answers for four questions. Both failed the clinical question with `No documents match the selected filters.` One baseline answer also added a claim beyond the expected fact; the generated answers have **not** had every claim and citation independently verified. The final introduction-last answer run also returned the core expected answers for those four questions and the same clinical error; its output is in `results/intro-last-answers.json`. Retrieval-only metrics cannot prove that generated answers are correct or that their citations support each claim.

## 5. Limitations and next steps

1. The 27 questions and their split originate from another submission, whose published analysis influenced our design. We cannot call this an untouched held-out evaluation.
2. Questions were largely machine-drafted from source text and can favor lexical overlap. Judgments are incomplete; unlisted but relevant pages score zero. A page match alone does not prove the retrieved passage supports an answer.
3. The hard set excludes page 1 as a gold page, while the pilot emphasizes it. These contrasting sets expose a trade-off rather than establish a deployment-wide improvement.
4. Timing was not measured under controlled conditions. No latency, resource usage, or significance claim is made for the five-question exploratory set. The permutation comparison is descriptive after multiple data-informed experiments.
5. The clinical filter failure and factual citation review remain unresolved. Before stronger claims, build a new independently judged set with both first-page and deeper-page answers, freeze the configuration, run a paired evaluation, and manually audit answer support.

## 6. Reproduce

From `homework_1/clef-rag`, set up the corpus and models as described in its README and build the index. Then:

```sh
# Retrieval-only comparison on the sample author's existing split
uv run python ../../user/shandatascience/homework-1/eval/run_experiment.py \
  --questions ../../user/ssathish30/homework-1/eval/questions-hard-test.json \
  --lexical-weight 0.5 --output index/baseline-hard.json
uv run python ../../user/shandatascience/homework-1/eval/run_experiment.py \
  --questions ../../user/ssathish30/homework-1/eval/questions-hard-test.json \
  --lexical-weight 0.5 --intro-last --output index/candidate-hard.json
uv run python ../../user/shandatascience/homework-1/eval/compare.py \
  index/baseline-hard.json index/candidate-hard.json
uv run pytest -q
```

Add `--no-introductions` or change `--lexical-weight` to `0.75` for the ablations. `run_experiment.py` explicitly supplies settings for each run; the selected runtime default uses equal weights and introduction-last for open searches. `changes.patch` contains the changes to the shared starter code and tests, relative to original commit `2e89022`; from the repository root, apply it with `git apply --unidiff-zero user/shandatascience/homework-1/changes.patch`. The local index and downloaded models are intentionally not committed.

## 7. Files

- `src/retrieve.py`: a copy of the updated retriever for review in this submission folder. The runnable implementation is `homework_1/clef-rag/src/clef_rag/retrieve.py`; this snapshot is not a standalone package.
- `tests/`: copies of the CLEF RAG tests; one path is adjusted to inspect the runnable project from this folder. From `homework_1/clef-rag`, run them with `uv run pytest -q ../../user/shandatascience/homework-1/tests`.
- `eval/run_experiment.py`, `eval/compare.py`: reproducible retrieval arms and paired comparison.
- `results/`: per-question ranked-page outputs, metrics, configurations, and paired-comparison results. Large passage bodies are omitted; gold and retrieved page lists are preserved.
- `questions.json`, `*-retrieval.json`, `*-answers.json`: our five-question exploration and answer comparisons.
- `changes.patch`: shared retriever and test changes relative to the original starter.

The sample submissions also cover Fashion-FM. This report covers the CLEF RAG portion requested for Homework 1A; it does not claim to reproduce their Fashion-FM training or results.
