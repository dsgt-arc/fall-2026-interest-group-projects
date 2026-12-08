# CLEF RAG — Retrieval Optimization Experiments
Nikhil Solanki
nsolanki31@gatech.edu

## Objective
The objective was to investigate whether changing candidate retrieval depth and introducing source diversity during evidence selection could improve the existing retrieval-augmented generation (RAG) system for the CLEF 2026 working notes. I investigated whether the system could reduce the concentration of passages from a single paper without degrading the retrieval performance.
## Experimental setup
The corpus contained 508 indexed scientific papers and one preface, resulting in 21,046 passages. I used the supplied persistent ChromaDB index, EmbeddingGemma (300M, 768-dimensional embeddings), and Gemma 3 (12B). All configurations used the same corpus, embedding and generation models, chunking settings, reciprocal rank fusion (RRF) constant of 60, equal dense and BM25 weights, and final retrieval budget of six passages.

| Configuration                  | Candidates per retriever | Evidence selection                   |
| ------------------------------ | -----------------------: | ------------------------------------ |
| E0 — Baseline                  |                       20 | Original overlap-aware selection     |
| E1 — Expanded retrieval        |                       40 | Original overlap-aware selection     |
| E2 — Diversity-aware retrieval |                       20 | Soft limit of two passages per paper |

For E2, I introduced a per-paper passage counter in `src/clef_rag/retrieve.py`. When no specific paper IDs are requested, candidates from a paper that already contributes two passages are deferred. If the evidence budget cannot otherwise be filled, the deferred passages are reconsidered in rank order, subject to the existing overlap check. The constraint is disabled for explicitly requested papers. The candidate depth was restored to 20 to isolate the effect of diversity-aware selection.

  
## Evaluation Methodology

I used the provided retrieval-only evaluation on 12 annotated questions, measuring precision, recall, hit rate, mean reciprocal rank (MRR), mean average precision (MAP), and normalized discounted cumulative gain (nDCG) at cutoffs of 1, 3, and 6. The evaluator scores unique paper/PDF-page pairs against the provided binary relevance annotations.

I also evaluated 6 custom questions across BioASQ, CheckThat!, SimpleText, LongEval, and ImageCLEF. Each question was submitted to all three configurations. I compared the retrieved paper/page lists, the generated answers, the number of distinct source papers, and reported elapsed time. Source diversity was defined as the number of unique paper IDs in the retrieved evidence, averaged across the six custom questions. This metric measures breadth, not factual accuracy or relevance.

## Quantitative Results

All three configurations produced identical benchmark metrics:

| Cutoff | Precision | Recall | Hit rate |    MRR |    MAP |   nDCG |
| -----: | --------: | -----: | -------: | -----: | -----: | -----: |
|      1 |    1.0000 | 0.9167 |   1.0000 | 1.0000 | 0.9167 | 1.0000 |
|      3 |    0.3889 | 1.0000 |   1.0000 | 1.0000 | 1.0000 | 1.0000 |
|      6 |    0.1944 | 1.0000 |   1.0000 | 1.0000 | 1.0000 | 1.0000 |

Each configuration passed all 12 annotated retrieval checks without evaluation errors, and all 32 existing unit tests passed. E1 changed the retrieved page rankings for 2 of the 12 benchmark questions, despite producing identical aggregate metrics. The observed mean retrieval-only latency was 0.240 seconds for E0 and 0.209 seconds for E1. These single-run timings do not establish a reliable speed improvement.

### Custom Question Results

| Question                                                                                    | E0 unique papers | E1 unique papers | E2 unique papers |
| ------------------------------------------------------------------------------------------- | ---------------: | ---------------: | ---------------: |
| Q0 — What is the BioASQ track about?                                                        |                3 |                3 |                5 |
| Q1 — How do Phase A and Phase B differ in the BioASQ Task 14b challenge?                    |                2 |                2 |                5 |
| Q2 — How does CheckThat! evaluate automated fact-checking systems?                          |                3 |                5 |                5 |
| Q3 — What approaches are used in SimpleText to make scientific information more accessible? |                4 |                4 |                4 |
| Q4 — Why is temporal robustness important in the LongEval track?                            |                3 |                3 |                3 |
| Q5 — What methods are used to evaluate generated medical images in ImageCLEF?               |                3 |                3 |                4 |
| **Mean**                                                                                    |         **3.00** |         **3.33** |         **4.33** |

| Metric                                 |     E0 |     E1 |     E2 |
| -------------------------------------- | -----: | -----: | -----: |
| Mean answer latency (seconds)          | 18.381 | 19.943 | 18.306 |
| Answers marked supported by the system |    6/6 |    6/6 |    6/6 |

E2 increased mean source diversity by **44.4%** relative to the baseline, improving diversity on four of the six custom questions and maintaining it on the other two. The final evidence budget was unchanged. The mean answer latency was similar to that of the baseline, although repeated trials would be required to establish a latency difference.

## Qualitative Analysis

- **Q0 (BioASQ):** E2 reduced Paper 45's contribution from four passages to two and increased unique sources from three to five. The explanatory passage from Paper 41, page 2, moved from rank four to rank three. The generated answers remained substantively equivalent.

- **Q1 (BioASQ phases):** E2 increased source coverage from two to five papers. However, the answers primarily described particular system implementations rather than clearly distinguishing the general task definitions. The retrieved BioASQ explanation in Paper 41 states that Phase B is given human-annotated supporting snippets, so the answers' characterization of those snippets as retrieved during Phase A warrants verification.

- **Q2 (CheckThat!):** Both modifications increased source coverage from three to five papers. E1 also supplied additional context about the fact-checking article generation task. All three answers retained the principal evaluation measures, although the scope of the claims across different CheckThat! subtasks requires verification.

- **Q3 (SimpleText):** All configurations retrieved four distinct papers. E0 and E2 identified concrete methods, including terminology-supported and plan-guided simplification. E1 gave a less method-specific response despite retrieving the same set of paper/page pairs in a different order.

- **Q4 (LongEval):** The retrieved page lists and answers were unchanged. The answers identified temporal evaluation measures but only briefly addressed why robustness matters.

- **Q5 (ImageCLEF):** E2 retrieved four distinct papers instead of three and gave a more detailed answer. However, it explicitly discussed generated captions rather than generated medical images. The baseline and E1 also listed predominantly text/caption-oriented evaluation metrics. Thus, additional detail did not establish improved question relevance.


A separate unfiltered `search` diagnostic on Q0 further illustrated the trade-off: E2 increased unique papers from three to four and moved the directly relevant Paper 41 passage from fourth to third, but also retrieved two unrelated EXIST passages instead of one and a low-information passage consisting primarily of ellipses. The `ask` results above are reported separately because their retrieved source lists differed from those of this `search` diagnostic.

All 18 generated answers were marked supported by the system's internal review mechanism. This is not independent evidence of factual correctness. The qualitative assessment above is based on the logged answers and available retrieval excerpts, not an exhaustive verification against every cited PDF.

## Discussion and Conclusion

In the end, increasing the candidate depth from 20 to 40 did not improve the supplied benchmark metrics. One possible explanation is that the baseline already retrieved the annotated relevant pages. The benchmark has a ceiling effect: recall, MRR, MAP, and nDCG are already perfect at cutoffs 3 and 6. Its relevance annotations also emphasize opening pages, which the existing retriever deliberately prioritizes.

The diversity-aware approach improved the breadth of retrieved evidence without reducing the supplied benchmark scores. However, source diversity is not equivalent to evidence relevance. The qualitative examples show that promoting additional sources may introduce irrelevant or low-information passages, and increased diversity does not necessarily improve generated answers.

I conclude that E2 improved the specific retrieval property it targeted (source coverage), but the experiments do not establish an overall improvement in factual accuracy or answer relevance. A stronger evaluation would include independently annotated questions requiring evidence from later sections of papers, explicit judgments of passage relevance and citation support, and repeated latency measurements. Future retrieval improvements could combine relevance and diversity using maximal marginal relevance (MMR), use track-aware filtering where appropriate, and remove low-information passages before evidence selection.

## Experiment Records
- `experiments/baseline.json`

- `experiments/expanded_k40.json`

- `experiments/diverse_k20.json`

- `experiments/custom_questions.txt`

- `experiments/custom_baseline/`

- `experiments/custom_expanded_k40/`

- `experiments/custom_diverse_k20/`

  
The final implementation corresponds to E2. To reproduce E0 or E1, use the original overlap-only evidence selection with 20 or 40 candidates per retriever respectively, including the corresponding multi-paper ranking depth. The existing index can be reused for all configurations.

## Applying the final retrieval implementation (E2)

The accompanying `retrieval.patch` contains the changes to the original CLEF-RAG retriever. From a clean checkout of the repository root at a compatible baseline revision, run:

```bash
git apply --check user/SlinkyGit/homework-1/retrieval.patch
git apply user/SlinkyGit/homework-1/retrieval.patch
cd homework_1/clef-rag
uv run pytest -q
```

Follow the original CLEF-RAG README for environment, model, corpus, and index setup. The patch is for E2; the E0 and E1 configurations are described in the experimental setup above. The recorded experiment outputs are included in this submission.
