# Homework 1 — CLEF RAG improvements

**caiopavanelli** github user

**coliveira7** gatech user

## Summary

| Held-out test questions (14, never used for tuning) | nDCG@6 | MRR@6 | W/T/L vs shipped | ΔnDCG [95% CI] |
|---|---|---|---|---|
| Shipped retriever | 0.449 | 0.314 | — | — |
| Improved retriever | **0.742** | **0.702** | **11/3/0** | **+0.29 [+0.18, +0.41]** |

The improved retriever makes three changes to the shipped one:

1. **Exact dense search** instead of Chroma's approximate HNSW index.
2. **Paper introductions placed after the ranked evidence** instead of at rank 1.
3. **Pointwise reranking with `gemma3:12b`** of the top 10 fused candidates.

All three are measured separately below. End to end, on 12 questions graded blind, answers were as good or slightly better (shipped: 8 correct, 1 abstained; improved: 9–10 correct, 0 abstained). The cost is about **2.5–4 s more per question** on an RX 7900 XTX.

**How do I know it is better?** The provided evaluation could not tell, because it scores 1.000 for any retriever (§1). I built a 43-question set with no paper filters and with gold labels on the pages that hold each answer (§2). I chose every setting on a dev split, scored the held-out test split once, and compared answers end to end with blind grading (§6). Gains are reported as per-question wins, ties and losses with bootstrap confidence intervals, not only as averages. Each metric is defined, with worked examples, in [§2, How the metrics work](#how-the-metrics-work).

---

## 1. The provided evaluation cannot measure retrieval

`homework_1/clef-rag/eval/questions.json` gives 1.000 on every metric at k = 3 and k = 6. Three things combine to make that automatic:

- 9 of the 12 scored questions are filtered to their own paper and 2 to a track.
- Every gold label is page 1.
- `retrieve.py` always puts the leading paper's page-1 passage at rank 1.

Removing the filters from those 12 questions shows the real picture:

| Retriever (12 pilot questions, unfiltered) | Paper Hit@5 | Paper MRR@20 |
|---|---|---|
| Dense only | 0.75 | 0.69 |
| BM25 only | 0.67 | 0.63 |
| Hybrid (shipped) | 0.83 | 0.73 |

Hybrid beats either retriever alone, and the two retrievers fail on different questions. Still, a benchmark that every system passes cannot rank systems, so I built a new one.

## 2. A new evaluation set: `eval/questions_unfiltered.json`

| Property | Value |
|---|---|
| Questions | 43, covering all 16 tracks |
| Selection | Source papers drawn at random with a fixed seed, stratified by track. One body page per paper, skipping page 1 and the references. |
| Gold labels | The page (or pages) that state the answer, usually not page 1 |
| Filters | None; every question searches all 509 documents |
| Styles | 27 *named* (mention a team, system or track); 16 *descriptive* (paraphrase the idea) |
| Touché | 10 questions, 8 on *Generalizability of Argument Identification in Context* |
| Split | 29 dev, 14 test, assigned by seed 42. Test was scored once, at the end. |
| Flags | `multi_source_likely` on 8 questions whose fact probably appears in several papers |

Five sampled pages were related-work sections describing other people's systems. I skipped them because they have no clean gold answer.

### How the metrics work

All metrics score **unique (paper, PDF page) pairs**: passages from the same page count once, in first-seen order. A page is relevant if it appears in the question's gold list (binary relevance). **@k** means "within the first *k* results"; **@6** is the evidence the answer model receives. Per-question scores are computed with [`ir-measures`](https://ir-measur.es/) (the project's own `metrics.py`) and averaged over questions.

| Metric | Per-question calculation | What it tells you |
|---|---|---|
| **Hit@k** | 1 if any gold page is in the top *k*, else 0 | Did the evidence reach the model at all? Ignores order. |
| **MRR@6** (Mean Reciprocal Rank) | `1 / rank` of the *first* gold page; 0 if none in the top 6 | How high the first useful result is. Rank 1 = 1.0, rank 2 = 0.5, rank 3 = 0.33. |
| **nDCG@6** (normalized Discounted Cumulative Gain) | Each gold page at rank *r* adds `1 / log2(r + 1)` (DCG); divide by the same sum for the ideal ordering | Coverage and ordering together, for one or several gold pages. 0 to 1. |

**nDCG@6 is the primary metric.** Unlike MRR it credits every gold page, not just the first, and it discounts by position more gently. Two worked examples:

- One gold page found at rank 2: DCG = 1/log2(3) = 0.63, ideal = 1.0, so nDCG = **0.63** (MRR = 0.5).
- Two gold pages found at ranks 1 and 4: DCG = 1 + 1/log2(5) = 1.43, ideal = 1 + 1/log2(3) = 1.63, so nDCG = **0.88**.

**Comparing two systems on the same questions:**

- **W/T/L (wins/ties/losses):** for each question, did the new system's nDCG@6 go up, stay equal (often both 1 or both 0) or go down? It shows whether a gain is broad or carried by a few questions; an average alone can hide that.
- **ΔnDCG:** the mean of the per-question differences (new − shipped).
- **[95% CI] (bootstrap confidence interval):** resample the per-question differences *with replacement* 5,000 times, average each resample, and take the middle 95% of those averages. If the interval stays above 0, the gain is unlikely to come from which questions happened to be in the set. If it crosses 0, the result may be noise. With only 14–29 questions, this check matters.

**Reading them together:** on test, Hit@6 is 0.86 for both systems: they find the gold page equally often. MRR (0.31 → 0.70) and nDCG (0.45 → 0.74) show the improved system ranks it much higher, and W/T/L 11/3/0 with an interval above zero shows the gain is broad and not chance.

## 3. Experiment method

[`experiments/harness.py`](experiments/harness.py) reimplements the retrieval pipeline:

- it loads every vector from Chroma once;
- it runs exact cosine search in numpy;
- it runs BM25 with the project's tokenizer;
- it fuses the two with the same weighted RRF as LangChain's `EnsembleRetriever`.

That makes dimension cuts, weights and depth cheap to vary. I checked it against the real pipeline passage by passage. Rankings were identical except on questions where Chroma's HNSW search went wrong (§4), and an `exact=False` mode reproduces the shipped HNSW behaviour. Final numbers (§5) come from the project's own `evaluate`, not from the harness. They agree closely with the harness: the reranked system scores 0.924 on dev in `evaluate` against 0.926 in the harness, where the small difference is the introduction kept in the last slot.

## 4. Experiments (dev split, n = 29)

### E0–E5: one change at a time ([`results/e0_e5_grid_dev.txt`](results/e0_e5_grid_dev.txt))

| Change | nDCG@6 | W/T/L vs shipped | Verdict |
|---|---|---|---|
| Shipped (Chroma HNSW) | 0.553 | — | |
| **E0** exact dense search | 0.558 | 1/28/0 | **Keep**: a correctness fix (below) |
| Dense only / BM25 only | 0.513 / 0.521 | worse | Hybrid is better than either alone |
| **E1** no introduction at rank 1 | **0.823** | **27/1/1** | **Keep** |
| E2 dense weight 0.3 / 0.7 | 0.562 / 0.549 | ≈ tie | No effect |
| E3 depth 10 / 50 per retriever | 0.560 / 0.558 | ≈ tie | No effect |
| E4 Matryoshka dimensions 512 / 256 / 128 | 0.536 / 0.512 / 0.532 | worse; 256 clearly | Keep 768 |
| E5 at most 3 passages per paper | 0.532 | 2/24/3 | Drop |

**The HNSW index silently fails on some questions.** On 3 of the 43 questions, Chroma's top 20 contained almost none of the true 20 nearest vectors: the best similarity it returned was 0.36–0.41, against a true best of 0.53–0.64. These findings hold:

- **The graph itself is intact.** 99.9% of passages retrieve themselves when queried with their own vector.
- **Tuning the search doesn't help.** Raising `ef_search` to 2,000 changed nothing.
- **It isn't stable.** After a restart, the same index scored differently: 0.558, then 0.553 on dev.
- **Exact search is cheap.** It takes 0.6 ms per query over 21k × 768 vectors, so approximate search buys nothing at this corpus size.

GoldenJacket independently measured HNSW recall@20 of 0.79 over 233 questions (`user/GoldenJacket/homework-1/results/ann_recall.json`).

**Embedding dimensions:** truncating `embeddinggemma` to 512, 256 or 128 dimensions lowers quality, and all 768 dimensions take only about 65 MB. On this corpus the full size is worth keeping.

### Techniques from the corpus itself

I searched the corpus for retrieval techniques and the results the papers report. I then kept only those allowed by the Gemma-only model policy; cross-encoder rerankers are the most common technique in the corpus but use other models.

| Technique | Evidence in the corpus | Fit for our weak spot (ranking, not recall) |
|---|---|---|
| LLM reranking | paper71: listwise reranking "improves MRR@5"; paper487: a strong retrieval backbone makes bounded LLM reranking safer | Good fit → **E6** |
| HyDE | paper49: improves dense recall; paper485: the gain "largely attenuates" next to BM25; paper37: below BM25 | Targets recall → **E7** |
| LLM query rewriting | paper49: "no improvement" | Skipped |
| RM3 / pseudo-relevance feedback | paper379: sharpest degradation over time | Skipped |
| More fusion retrievers | paper83: did not beat the base hybrid | Matches our E2/E3 null results |

### E6: LLM reranking ([`results/e6_rerank_dev.txt`](results/e6_rerank_dev.txt))

Reference: E0 + E1 (0.823). The gold page is already in the top 10 fused candidates for every dev question, so reranking can reach it.

| Reranker | nDCG@6 | W/T/L | ΔnDCG [95% CI] | Added s/question |
|---|---|---|---|---|
| **Pointwise gemma3:12b, top 10** | **0.926** | **7/21/1** | **+0.10 [+0.03, +0.18]** | 5.6 |
| Pointwise gemma3:12b, top 20 | 0.925 | 7/21/1 | +0.10 | 11.2 |
| Listwise gemma3:12b, top 10 | 0.911 | 9/17/3 | +0.09 [−0.01, +0.19] | 2.9 |
| Pointwise gemma3:4b, top 10 | 0.843 | 4/23/2 | +0.02 (n.s.) | 3.1 |
| Listwise gemma3:4b, top 10 | 0.677 | 4/12/13 | **−0.15** | 1.2 |

Pointwise 12B is the only variant whose interval excludes zero. Ten candidates are enough. The 4B model is not a usable ranker; listwise 4B actively scrambles the ranking.

### E7: HyDE ([`results/e7_hyde_dev.txt`](results/e7_hyde_dev.txt)) — negative result

Every variant scored worse than the reference: HyDE-only dense, averaged query and HyDE vectors, and the average plus HyDE text added to the BM25 query, each with both 4B and 12B. The drops range from −0.02 to −0.10, and HyDE-only is significantly worse. Descriptive questions, where I expected HyDE to help, dropped the most (0.776 → 0.57). The likely reasons:

- all 509 documents share one genre, so a generic "CLEF-style" hypothetical passage resembles many of them;
- invented specifics point to the wrong papers;
- recall was already saturated, so HyDE had nothing to add.

## 5. Final evaluation with `clef-rag evaluate` ([`results/final_summary.md`](results/final_summary.md))

Script: [`experiments/final_eval.sh`](experiments/final_eval.sh). It runs the unmodified evaluation code, with the retriever swapped in by [`improved.py`](improved.py). "No rerank" means E0 + E1.

| Set | System | nDCG@6 | MRR@6 | Page Hit@6 | W/T/L vs shipped | ΔnDCG [95% CI] | Median s/question |
|---|---|---|---|---|---|---|---|
| dev (29) | shipped | 0.546 | 0.428 | 0.97 | — | — | 2.6 |
| dev (29) | no rerank | 0.815 | 0.805 | 0.97 | 27/1/1 | +0.27 [+0.21, +0.33] | 1.2 |
| dev (29) | improved | 0.924 | 0.940 | 1.00 | 28/0/1 | +0.38 [+0.32, +0.43] | 6.9 |
| **test (14)** | shipped | 0.449 | 0.314 | 0.86 | — | — | 2.6 |
| **test (14)** | no rerank | 0.652 | 0.583 | 0.86 | 12/2/0 | +0.20 [+0.11, +0.29] | 1.2 |
| **test (14)** | **improved** | **0.742** | **0.702** | 0.86 | **11/3/0** | **+0.29 [+0.18, +0.41]** | 7.0 |
| provided pilot (12) | shipped | 1.000 | 1.000 | 1.00 | — | — | 0.0 |
| provided pilot (12) | improved | 0.532 | 0.367 | **1.00** | 0/1/11 | −0.47 | 5.7 |

- **The gain holds on test.** It is smaller than on dev (0.74 vs 0.92), as expected for settings chosen on dev. The test result is the estimate to report.
- **"No rerank" is faster than shipped.** The shipped code rebuilds BM25 over all 21k chunks on every query; the subclass builds it once.
- **The pilot drop is the saturated benchmark, not lost evidence.** Its gold pages are all page 1, which we moved from rank 1 to the last slot. Page Hit@6 stays at 1.00, and §6 confirms those answers are unaffected.

Better ranking also means fewer passages are needed:

| Page Hit@k | @1 | @3 | @6 |
|---|---|---|---|
| test, shipped | 0.00 | 0.57 | 0.86 |
| test, improved | 0.57 | 0.86 | 0.86 |

**Error analysis.** Three test questions are still ranked poorly; I looked at them after the final scoring, with no further tuning.

- **u05 and u43:** the right paper was retrieved, but other pages of it may also state the answer, so these are likely gaps in my gold labels.
- **u34:** a different eRisk conversational-agent paper on depression ranked first.

## 6. End-to-end answers on my own questions ([`results/answer_comparison.md`](results/answer_comparison.md))

The setup:

- **Questions:** 12, chosen by fixed seed — 4 Touché argument-identification, 5 others from my set, and 3 paper-named pilot questions.
- **Answering:** both systems use the unchanged `ask`: `gemma3:12b` writes the answer and a second pass checks its citations.
- **Grading:** blind. Each question's two answers were shuffled into A/B before grading, and the key was opened only after all grades were recorded.

| System | Correct | Partial | Abstained | Router error | Median s/answer |
|---|---|---|---|---|---|
| shipped, 6 passages | 8 | 2 | 1 | 1 | 10.5 |
| improved, 6 passages | 9 | 2 | 0 | 1 | 14.8 |
| improved, 3 passages | 10 | 1 | 0 | 1 | 13.0 |

- **The answers are essentially equal.** The shipped system's one abstention (u37) came from the same six pages in a different order, so I don't attribute it to retrieval quality.
- **Moving the introductions did not hurt the paper-named questions.**
- **A large ranking gain barely moves answers** because the answer model reads all six passages, and both systems usually include the gold page somewhere in those six. The gain becomes useful when fewer passages are passed: with 3, answers held up and each took about 2 s less.
- **The starter router rejects some valid questions.** It turned away u29 ("unknown track") before retrieval ran, in both systems.

## How to run

Everything runs from the shared project, using its environment and index:

```sh
cd homework_1/clef-rag            # after the setup in its README (uv sync, models, ingest)
HW=../../user/caiopavanelli/homework-1

# Ask or evaluate with the improved retriever (same commands and flags as clef-rag)
uv run python $HW/improved.py ask "Which corpora make up the Touché argument identification task?"
uv run python $HW/improved.py evaluate --retrieval-only --questions $HW/eval/questions_unfiltered.json \
  --output index/improved-eval.json
uv run python $HW/improved.py ask "..." --no-rerank     # exact search + introductions last only
uv run python $HW/improved.py ask "..." --rerank-n 20   # rerank more candidates

# Tests (6; they reuse the shared temporary-index fixture and stub the LLM)
uv run pytest $HW/tests

# Reproduce the results
uv run python $HW/experiments/grid.py dev     # E0–E5
uv run python $HW/experiments/rerank.py dev   # E6 (calls gemma3; responses cached in index/experiments/)
uv run python $HW/experiments/hyde.py dev     # E7
$HW/experiments/final_eval.sh                 # §5, through clef-rag evaluate
PYTHONPATH=$HW uv run python $HW/experiments/answers.py      # §6
PYTHONPATH=$HW uv run python $HW/experiments/answers_k3.py   # §6, 3-passage follow-up
```

**How the code is organized.** The starter code under `homework_1/` is untouched.

- [`clef_rag_improved/retrieve.py`](clef_rag_improved/retrieve.py) subclasses `clef_rag.retrieve.Retriever`.
- [`improved.py`](improved.py) rebinds the `Retriever` name in `clef_rag.answer`, `clef_rag.evaluate` and `clef_rag.cli`, then runs the original CLI.
- Filters, paper comparisons, the embedding-digest check and the error messages behave as before. Reranking uses only `gemma3:12b`, which the model policy allows. If a reranking call fails, that passage keeps its fused position.

**Environment for the reported numbers:**

- **Ollama:** 0.40.21 on Windows (WSL2 with mirrored networking), on an AMD RX 7900 XTX.
- **Models:** `embeddinggemma:300m` (digest `85462619ee72`, matching the index), `gemma3:12b` (`b92b218582c5`) and `gemma3:4b` (`68ceab7e468a`).
- **Index:** the shipped index (21,046 passages); nothing was re-ingested.
- **Latency caveat:** latency depends on hardware. On CPU, a 12B rerank call took about 2 s, against about 0.4 s on this GPU.

## Limitations

- **I wrote the questions while reading the source pages,** so they share vocabulary with the gold passages. Real user questions are probably harder, and absolute scores are probably optimistic. The comparisons between systems are fairer than the absolute numbers.
- **The gold labels come from one annotator and are incomplete.** A passage on an unlabeled page that answers the question counts as a miss (see u05 and u43).
- **The samples are small:** 14 test questions and 12 graded answers. The confidence intervals are wide; the answer comparison supports "no worse," not "better."
- **The answer grader** was Claude, the AI assistant that helped build this. Grading was blind, but a person should spot-check [`results/answers_blinded.md`](results/answers_blinded.md).
- **The HNSW failure was first seen on test questions.** While validating the harness, before any tuning, I saw three test questions diverge. I kept exact search because it fixes incorrect results, not because it was tuned toward those questions.

## Related submissions and acknowledgements

Other submissions reached some of the same conclusions independently. I saw their folders only after my experiments were complete.

- **ssathish30** also showed that the provided evaluation is saturated and identified the page-1 prepend as a cause.
- **GoldenJacket's** final configuration also uses exact dense search and places the introduction last, and they measured the HNSW recall problem on a larger question set.

What this submission adds:

- LLM reranking within the Gemma-only policy (E6);
- HyDE as a measured negative result (E7);
- technique choices grounded in what the CLEF papers themselves report;
- HNSW instability across restarts;
- a cross-track question set with Touché argument-identification questions;
- a blind end-to-end answer comparison, including the 3-passage follow-up.

This work was done with Claude Code (Anthropic's AI coding assistant), which helped plan the experiments, write the code and draft this README. I reviewed the decisions and the results.
