# Step D — end-to-end answer comparison

Both systems use the unchanged `clef_rag.answer.ask` (gemma3:12b answer + citation
review, 6 passages); only the retriever differs. 12 questions picked by fixed seed
(`experiments/answers.py`): 4 Touché argument-identification, 5 other questions from
`eval/questions_unfiltered.json`, 3 paper-named questions from the provided pilot.

Grading was **blind**: each question's two answers were shuffled into A/B
(`answers_blinded.md`) and graded against the expected answer and cited passages
before the key was opened. Grader: Claude (the assistant that built the system),
so these grades should be spot-checked by a person.

| Question | Set | Shipped | Improved | Note |
|---|---|---|---|---|
| u37 corpora in argument identification | dev | abstained | **correct** | Same 6 pages retrieved by both; only the order differed (shipped: paper498 p1 first; improved: p1 last). |
| u38 TACO/TAPE/TAUS construction + α | dev | partial | partial | Both omit which guidelines (PE, USELEC) were applied. |
| u40 The Wildcards' fine-tuned LLMs | dev | correct | correct | |
| u41 guideline injection into RoBERTa | dev | partial | partial | Both give only the best variant, not the retrieval-based injection. |
| u07 2e1b Spanish/Arabic verifiers | dev | correct | correct | |
| u15 HIPE label normalization | dev | correct | correct | |
| u27 QUBO batches of 80 | test | correct | correct | |
| u32 Court of Fallacies appeal ablation | dev | correct | correct | |
| u29 Cochrane-auto 2026 test set size | dev | error | error | Shared router rejected the question ("unknown track") before retrieval. |
| paper-4 ELCardioCC language/doc type | pilot | correct | correct | Introduction now last; answer unaffected. |
| paper-1 BioASQ tasks | pilot | correct | correct | Introduction now last; answer unaffected. |
| paper-5 GutBrainIE subtasks | pilot | correct | correct | Introduction now last; answer unaffected. |
| **Total** | | **8 correct, 2 partial, 1 abstained, 1 error** | **9 correct, 2 partial, 0 abstained, 1 error** | |

Median time per answer (11 answered questions, RX 7900 XTX): shipped 10.5 s,
improved 14.8 s.

## Reading

- **Answer quality is essentially equal on this sample.** The single difference (u37)
  came from evidence *order*, not different evidence, so it is not attributable to
  retrieval quality with any confidence at n = 12.
- **Moving introductions last did not hurt the paper-named questions**, which was the
  risk flagged by the provided pilot benchmark's drop in nDCG.
- **Why a +0.29 nDCG gain barely moves answers:** the answer model reads all six
  passages, and both systems place the gold page somewhere in the top six equally often
  (test Page Hit@6 = 0.86 for both). Ranking matters when fewer passages are used:

| Page Hit@k | @1 | @3 | @6 |
|---|---|---|---|
| test, shipped | 0.00 | 0.57 | 0.86 |
| test, improved | 0.57 | 0.86 | 0.86 |
| dev, shipped | 0.03 | 0.83 | 0.97 |
| dev, improved | 0.90 | 0.97 | 1.00 |

  The improved retriever reaches the shipped system's 6-passage coverage with 3
  passages.
- **Found along the way:** the shared question router rejects some answerable questions
  (u29) before retrieval runs, a failure no retrieval change can fix.

## Follow-up: improved retriever with 3 passages instead of 6

`experiments/answers_k3.py` reran the same 12 questions with the improved retriever
passing **3** passages to the answer model, compared blind against its own 6-passage
answers (`answers_blinded_k3.md`, separate shuffle and key).

| System | Correct | Partial | Abstained | Error | Median s/answer |
|---|---|---|---|---|---|
| shipped, 6 passages | 8 | 2 | 1 | 1 | 10.5 |
| improved, 6 passages | 9 | 2 | 0 | 1 | 14.8 |
| improved, 3 passages | 10 | 1 | 0 | 1 | 13.0 |

- No answer got worse. u38 improved (the 3-passage answer named the guidelines
  behind TAPE/TAUS); one question is not evidence that fewer passages is better.
- u15's 3-passage answer added a correct but off-topic sentence from a neighbouring
  paper (paper217): a reranked passage from another team can leak into the answer.
- Halving the context saves ~2 s per answer; reranking still costs ~5 s, so the
  improved system remains ~2.5 s slower than the shipped one on this GPU.
