# Homework 1: CLEF RAG improvements (michaelh1999)

The starter retriever scores a perfect 1.0 on the pilot questions, but those
questions mostly name the paper and label only page 1. On 35 new questions whose
answers sit deeper in papers and that don't name the paper, it puts the gold page
first only 6% of the time. Two changes to retrieval raise that to 47% on held-out
questions, and MRR@6 from 0.34 to 0.59.

## What I changed

Both changes live in [`improved.py`](improved.py), which reuses the starter
CLI with a modified retriever. The shared starter code under `homework_1/` is
unchanged.

1. **Opening-passage placement.** The starter always puts the first passage of
   the best-matching paper in slot 1, even when the user didn't name a paper.
   This is ideal for page-1 labels, but it pushes the passage that actually
   answers the question down a rank. The improved retriever puts that passage
   *after* the top-ranked hit unless papers are named. Named-paper comparisons
   still lead with each paper's opening.
2. **Fusion weights.** Reciprocal rank fusion now weights BM25 0.7 and dense
   retrieval 0.3, instead of 0.5/0.5. These are fact-lookup questions with
   distinctive terms (model names, team names, numbers), and BM25 matches those
   exactly.

## How I know it's better

**New question set.** [`eval/open_questions.json`](eval/open_questions.json)
has 35 questions across all 16 tracks. None names a paper or passes a filter, so
the retriever must find the right paper among 509. Gold pages are every PDF page
whose text, extracted with the app's own `extract_pdf`, contains a hand-picked
answer phrase, so page numbers match the index. See
[`make_questions.py`](make_questions.py). For 33 of the 35 questions, page 1 is not a gold page.

**Tuning and test splits.** Questions alternate between `dev` (18) and `test`
(17). Every configuration choice was made on `dev`; `test` was only read for
the final report.

**Metrics.** These are the starter's `ir-measures` page-level metrics. MRR@6
and P@1 matter most, because the answer model reads the evidence in rank order
and the top passage dominates. Recall@6 and Hit@6 show whether the gold page is
anywhere in the six passages the model sees. I also tracked paper-level recall
(right paper retrieved at all) in the sweep, to separate "wrong paper" from
"right paper, wrong page" failures.

### Final results (real app: Chroma + LangChain, `./run_eval.sh`)

| System | Questions | n | P@1 | MRR@6 | nDCG@6 | Recall@6 | Hit@6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | pilot | 12 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| improved | pilot | 12 | 0.833 | 0.917 | 0.938 | 1.000 | 1.000 |
| baseline | open-dev | 18 | 0.056 | 0.375 | 0.441 | 0.713 | 0.778 |
| improved | open-dev | 18 | 0.667 | 0.745 | 0.744 | 0.843 | 0.889 |
| baseline | open-test | 17 | 0.059 | 0.343 | 0.443 | 0.735 | 0.765 |
| improved | open-test | 17 | 0.471 | 0.590 | 0.629 | 0.853 | 0.882 |

The pilot dip is expected. For two pilot questions that don't name a paper but
are labelled page 1 (`paper-2`, `synthesis-4`), the opening passage now sits at
rank 2 instead of 1.
The gold page is still retrieved for every pilot question (Recall@6 = 1.0).

The gain from the tuning split to the held-out split shrinks (dev MRR 0.75,
test 0.59). Most of the held-out gain comes from the opening-passage fix; the
weight change helped `dev` clearly and `test` only a little, so part of it is
fit to `dev`.

### Experiments ([`experiments.py`](experiments.py))

To sweep many settings cheaply, `experiments.py` loads all 21,046 passage
vectors from Chroma once and replays the app's hybrid retrieval and evidence
selection in NumPy. It reproduces the starter's pilot scores exactly. MRR@6 on
`open-dev`:

| Configuration | MRR@6 | Takeaway |
| --- | --- | --- |
| baseline (hybrid 0.5/0.5, 768-d, 20 candidates) | 0.394 | |
| dense only / BM25 only | 0.289 / 0.389 | Hybrid beats either alone; BM25 finds the right paper more often (paper recall 1.00 vs 0.78) |
| embedding dimension 512 / 256 / 128 (hybrid) | 0.407 / 0.400 / 0.352 | EmbeddingGemma's Matryoshka truncation to 256-d keeps quality with 3x smaller vectors; 128-d degrades, badly so for dense-only (0.201) |
| candidates 10 / 50 / 100 | 0.394 / 0.394 / 0.394 | No effect: the top 6 come from the top of each list |
| RRF constant c = 20 | 0.394 | No effect |
| query prompt "question answering" | 0.380 | Slightly worse than the default "search result" prompt |
| BM25 k1 = 1.2, b = 0.9 | 0.407 | Small gain |
| no opening passage / opening passage second | 0.648 / 0.616 | The biggest single improvement |
| opening second + weights 0.3 dense / 0.7 BM25 | **0.782** | Selected |

Full per-question output is in `results/experiments.json` and `results/round2.json`.

### Generated answers (`gemma3:4b`, [`compare_answers.py`](compare_answers.py))

Five held-out questions, answered by both systems (`results/answer-comparison.json`):

| Question | Baseline | Improved |
| --- | --- | --- |
| Initial days used only for indicator warm-up (expected: 60) | Correct, plus two unrelated claims from an eRisk paper that the baseline ranked first | Correct, clean, cites the gold page |
| Quadrat images in the vegetation test set (expected: 2,105) | Correct | Correct, gold page now at rank 1 |
| Entailment judge for AKSH citation precision (expected: llama3.2:1b) | Contradictory: GPT-4o-mini *and* llama3.2:1b | Withheld by the citation-review step |
| DeBERTa-v3-small epochs and learning rate | Insufficient evidence (gold page not retrieved) | Same |
| Hard-negative triplets for the TalentCLEF bi-encoder | Insufficient evidence | Hit the output limit |

Better retrieval gives cleaner answers when the right page reaches the top, but
end-to-end quality is still limited by the small 4B model, which is all an 8 GB
laptop can run. The two questions both systems missed are retrieval failures:
the gold page wasn't in the top six.

## Things I didn't do

- **CLEF 2025 corpus.** It's available (CEUR Vol-4038), but it would double
  ingestion time, and every evaluation question is about 2026, so it could only
  add distractors. Measuring its value would need 2025 questions.
- **Chunk-size changes.** Each one needs a full re-embedding (about 35 minutes
  here), so I prioritized settings the offline sweep could test.
- **`gemma3:12b`.** It doesn't fit in 8 GB of RAM; I used the allowed `gemma3:4b`.

## How to run

From the starter project, follow its README to install, download the corpus
(`git lfs pull`, then unzip `data.zip`), and run `uv run clef-rag ingest`. If
Python can't verify the catalog site's SSL certificate, save the page with
`curl -A Mozilla/5.0 -o catalog.html https://clef-staging.pages.dev/` and pass
`--catalog-html catalog.html`. Then, from this folder:

```sh
# Retrieval metrics for both systems on both question sets (about 3 minutes)
./run_eval.sh

# Offline configuration sweep (about 1 minute), or your own configs
uv run --project ../../../homework_1/clef-rag python experiments.py
uv run --project ../../../homework_1/clef-rag python experiments.py --configs eval/round2_configs.json --output results/round2.json

# Ask the improved system anything (same options as clef-rag)
uv run --project ../../../homework_1/clef-rag python improved.py ask "Which GPU did Team SAGASU use?" \
  --model gemma3:4b --index-dir ../../../homework_1/clef-rag/index

# Side-by-side generated answers
uv run --project ../../../homework_1/clef-rag python compare_answers.py

# Regenerate the question set's gold pages
uv run --project ../../../homework_1/clef-rag python make_questions.py \
  ../../../homework_1/clef-rag/data eval/open_questions.json
```
