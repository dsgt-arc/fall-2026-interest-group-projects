# Homework 1: CLEF retrieval experiment

## Research question and change

Can placing more weight on lexical matches improve retrieval for questions containing distinctive team or system names? The baseline combines semantic and BM25 rankings using reciprocal rank fusion (RRF), with weights 0.50/0.50. The candidate changes only those weights to 0.25/0.75. The embedding model, corpus, index, candidate depth, RRF constant, and question set remain the same. This is an exploratory parameter choice, not a validated general optimum.

## Method

The index contained 512 catalog entries and 21,046 passages. The baseline and candidate were evaluated on the same local index with `clef-rag evaluate --retrieval-only`. We wrote five questions spanning clinical summarization, scientific source retrieval, educational assessment, ADHD sentence ranking, and finance. The questions and page-one judgments are in `questions.json`; each judgment was checked against the respective PDF's first page. No paper filter was supplied. The saved compact reports show each question's retrieved page order and metrics. These are questions on which the candidate was explored, so they are **not** a held-out test set.

| Metric | Equal-weight baseline | Lexical-weighted candidate |
| --- | ---: | ---: |
| Hit rate / recall @1 | 0.60 (3/5) | 0.80 (4/5) |
| Hit rate / recall @3 | 0.80 (4/5) | 1.00 (5/5) |
| Hit rate / recall @6 | 1.00 (5/5) | 1.00 (5/5) |
| MRR @6 | 0.717 | 0.867 |
| nDCG @6 | 0.786 | 0.900 |

Each question has one annotated relevant page, so recall equals hit rate here. MRR measures how early the first judged page appears; nDCG rewards early relevant results. The candidate moves SAGASU's paper 60 page 1 from rank 3 to rank 1, and the DACHausa paper 20 page 1 from rank 4 to rank 3. The latter remains behind paper 2 at rank 1. The other three questions retain the judged page at rank 1. The supplied 12-question pilot has unchanged hit rate@1 and @3 of 1.0 in both conditions, with zero retrieval errors. Many pilot questions explicitly filter by paper and the annotations emphasize first pages, limiting its discriminating power.

## Limitations

This is five questions, one judged page per question, with incomplete relevance judgments; other pages or papers may also support an answer. The questions and parameter were explored together, so this is not independent confirmation. Run a larger, independently judged holdout across tracks, question types, and deeper pages before claiming general improvement. Retrieval metrics do not verify generated claims; review answers and citations against the PDFs. Times were measured during concurrent local model activity and are not a controlled latency benchmark. The model versions and index manifest are included in the compact JSON reports.

## Reproduce

From `homework_1/clef-rag`, build the index following its README, then run:

```sh
uv run clef-rag evaluate --retrieval-only --questions ../../user/shandatascience/homework-1/questions.json --output index/custom-candidate.json
uv run clef-rag evaluate --retrieval-only --output index/pilot-candidate.json
uv run pytest -q
```

For the baseline, run the same commands using the parent commit before the weight change and the same index. Output paths under `index/` are local; the compact reports in this folder preserve the measured results.

## Generated answer comparison

The baseline and candidate were also run through the full `ask` evaluation with `gemma3:12b`; their answers, cited page identifiers, and errors are saved in `baseline-answers.json` and `candidate-answers.json`. Both returned the core expected answers for SAGASU, SENSE, VANGUARD, and the finance question. For SAGASU, the baseline cited paper 60 at source S3 while the candidate cited it at S1. Both failed the clinical question with `No documents match the selected filters.` This failure is excluded by the evaluator from answer-mode retrieval averages, so those averages must not be interpreted as covering all five cases. The retrieved answers include additional claims beyond the expected first-page facts; these have not all been independently checked and need citation review. No automatic check establishes that every cited passage supports every claim.
