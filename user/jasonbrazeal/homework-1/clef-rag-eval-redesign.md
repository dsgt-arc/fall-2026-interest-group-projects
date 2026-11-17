# Evaluation Redesign for CLEF RAG — Technical Design

## 1. Objective and scope

The objective is to replace the single pilot evaluation with an instrument that can
demonstrate whether a change to the CLEF RAG system genuinely improves it, and to wrap
that instrument in a harness that executes the full experiment matrix from one command
while leaving behind a complete, reproducible record. This document covers the
evaluation itself — the question sets, the metrics, the judge, and the harness — and
deliberately leaves out the retrieval and generation changes that will be measured with
it, since those are selected from the results rather than fixed in advance.

The evaluation is developed in a copy of the shared starter code under
`user/jasonbrazeal/homework-1/clef-rag/`, leaving `homework_1/clef-rag/` unchanged, with
the evaluation files placed in its `eval/` directory.
The system under test continues to use the permitted local models — `gemma3:4b` or
`gemma3:12b` for generation and `embeddinggemma:300m` for embeddings — served through
llama.cpp on the host machine.

## 2. Deficiencies of the pilot evaluation

The shipped pilot scores a perfect `1.0` on every retrieval metric, and it does so by
construction rather than by merit. Three properties of the set and the code guarantee
that outcome, and together they make the score independent of retrieval quality:

- `evaluate.py` passes each question's `papers` field into the retriever as a hard
  filter, so most questions name the paper they are testing instead of searching the
  corpus for it.
- `retrieve.py` force-prepends the opening passage of the leading paper at rank 1,
  outside the ranking produced by the ensemble.
- every gold page in the pilot is page 1.

A question that names its paper, an answer key that points at page 1, and a retriever
that always places page 1 first produce a perfect score without the ranker contributing
anything. Since a saturated metric cannot distinguish a good embedding model from a bad
one, the first task is to rebuild the instrument rather than to tune against it.

## 3. Evaluation design

### 3.1 Question set and evaluation views

Retrieval and generation are scored separately because retrieval is objectively
measurable against gold pages while generation requires judgment, but they are not
built as two disjoint question pools. A single canonical list of questions is shared,
and the two evaluation files are views over it: `eval/retrieval-eval.json` carries the
`question` and `gold_sources` fields, and `eval/generation-eval.json` carries the
`question`, `reference_answer`, and grounding data. Keeping the questions common means
a retrieval change and a generation change can be related to each other on the same
items, which is what allows the claim that better retrieval produced more grounded
answers, and it avoids annotating two separate pools. Unanswerable questions appear
only in the generation view, because they have no gold page to retrieve.

The retrieval view deliberately omits any per-question paper filter, so every question
searches all 508 indexed papers, and it draws gold pages from page 2 onward so that the
answer is not the abstract the retriever already favors. Relevance is measured on
unique `(paper, PDF page)` pairs, matching the starter's metric unit.

### 3.2 Retrieval metrics

The metrics computed by `clef_rag.metrics` are reused unchanged — precision, recall,
hit rate, MRR, MAP, and nDCG at `k` in `{1, 3, 6}` — so that results remain comparable
to the reference. Three additional measurements sharpen the diagnosis:

- **Recall at depth** for depths `{20, 50, 100}` separates a passage that was never
  found from one that was found but ranked too low, which is the distinction that
  determines whether to change the embedding model or the ranking.
- **Paper recall at `k`** records whether the correct paper appeared at all, isolating
  paper retrieval from page localization within a paper.
- **Cost** records query latency, index size, and ingest time, since a smaller or
  faster index that ties on quality is a real improvement.

The primary retrieval metric is **nDCG@6**, because a RAG answer can only cite the six
passages the retriever returns, and nDCG rewards placing the right page near the top of
that window.

### 3.3 Generation metrics

Generation is scored on three independent axes, all of which are reported because they
fail in different ways:

- **Groundedness** measures the answer against the retrieved evidence: whether each
  claim is entailed by the passage it cites. It is reported as citation precision
  (cited passages that actually support their claim) and citation recall (claims that
  have supporting evidence) rather than as one number, because the two failures —
  citing something irrelevant and asserting something uncited — need different fixes.
- **Correctness** measures the answer against the truth, using a judge rubric of
  `correct`, `partial`, or `incorrect` relative to the reference answer.
- **Relevance** measures the answer against the question: whether it addresses what was
  asked, with the right scope and form.

The three axes form a diagnostic rather than a single score. An answer that is grounded
but wrong points at the retrieval or the corpus, an answer that is correct but
ungrounded means the model is answering from memory rather than from the retrieved
evidence, and an answer that is both ungrounded and wrong is a hallucination.
Completeness (`complete`, `partial`, `incomplete`) is recorded as a secondary metric
because it is what catches a comparison answer that silently drops one of the papers,
and conciseness is reported as answer length with a rubric for unsolicited content.

Abstention is treated as its own axis rather than folded into correctness, since a
refusal means opposite things depending on the question: on an answerable question it
is a failure, while on an unanswerable one it is the correct outcome. The judge records
`answered: true/false` separately, and correctness is only assessed among answers that
were actually produced.

### 3.4 Question counts and split

Retrieval scoring is inexpensive because it requires no language model, so the
retrieval set can be large enough to resolve modest effects, while generation is
bounded by the cost of a generation call and a judge call per question. The sets are
therefore sized differently:

- **Retrieval:** 300 questions, split 180 dev / 120 test.
- **Generation:** 100 questions, split 60 dev / 40 test, drawn as a subset of the
  retrieval questions so that the two evaluations can be correlated.

Every tuning decision is made on the dev split, and the test split is run once for the
final configuration. Both sets are stratified across all 16 CLEF tracks and across the
question categories (single-paper, synthesis/comparison, and unanswerable) so that a
configuration cannot win by being good at a single lab.

## 4. Judge design

Generation is evaluated by a language model acting as a judge, with a fixed rubric and
strict JSON output matching a schema. The generator is `gemma3:4b` and the judge is
`gemma3:12b`, so the judge is a different model from the generator and both remain
within the stated model policy. The judge is given the question, the reference answer,
the evidence passages with their identifiers, and the answer's claims with the
identifiers they cite; it reasons about each claim's groundedness first and then
assigns the whole-answer axes, which keeps the groundedness verdict anchored to the
evidence rather than to an overall impression. The judge is never told which system
produced the answer, and answers are shuffled within a comparison so that order carries
no signal.

One risk of scoring all axes in a single call is a halo effect, in which a poor answer
drags every axis down together. If the hand-labeled sample shows the axes moving in
lockstep, the axes are split into separate calls at the cost of roughly three times the
judging time. A second risk is circularity in correctness: the reference answers must be
written or verified by a human, because a reference produced by the generator would
make the correctness number meaningless.

Because the judge is itself a model, it has to be validated before its numbers are
trusted. A sample of roughly twenty to thirty judged answers is hand-labeled, agreement
is reported as a raw percentage or Cohen's kappa, and a number of judged responses are
read directly. If several judgments are wrong, the rubric is repaired or the judge is
replaced before any generation result is reported; a cloud judge from Fireworks is the
documented fallback, used for evaluation only, with the caveat that it breaks the
local-only reproducibility of the evaluation and strains the broad reading of the model
policy. When agreement is poor, the correct response is to revise the rubric or the
judge rather than to adjust the reported numbers.

## 5. Harness design

The evaluation is executed by a single entry point that runs the entire matrix:

```bash
uv run python run_evals.py --config eval/configs/all.json
```

The configuration lists the systems to evaluate, each defined by an embedding
model and dimension, a set of retriever settings, and the fixed generator and judge. For
each system the harness re-ingests only when the embedding configuration has changed,
scores retrieval on `retrieval-eval.json`, generates answers with the fixed generator on
`generation-eval.json`, judges every answer with the fixed judge, and writes both the
raw responses and the derived metrics.

### 5.1 Preflight summary and confirmation

Before spending hours of compute, the command prints what it is about to do and asks for
confirmation:

```
Config: eval/configs/all.json
Systems: 5 (baseline, dim-512, dim-256, dim-128, rerank)
Questions: 300 retrieval (180 dev / 120 test), 100 generation (60 / 40)
Generator: gemma3:4b (fixed)   Judge: gemma3:12b (fixed)

What will happen:
  ingest      3 systems need a new index (dim-512, dim-256, dim-128)
  retrieval   5 systems x 300 questions
  generation  5 systems x 100 questions
  judging     500 answers
Reused from cache: baseline index, 100 cached generations, 0 cached judgments

Estimated time: ~4h 10m
  ingest ~35m   retrieval ~25m   generation ~2h   judging ~1h
  (rates self-calibrate from runs/timings.json)

Output: runs/2026-10-30T14-22-00Z-a1b2c3d/
Proceed? [y/N]
```

The summary distinguishes work that is new from work that is reused, so a re-run after
a crash is inexpensive. The estimate is computed from recorded per-unit rates
(embeddings per second, seconds per generation, seconds per judgment) adjusted for warm
caches, and it refines as runs accumulate. Passing `--yes` skips the prompt for
unattended runs.

### 5.2 Parallelism and scheduling

Parallelism is kept modest and bounded. Systems run one at a time, since they share the
Mac servers and the VM's CPU and running them concurrently would only queue work.
Within a system, a thread pool of `--workers` (four by default, matching the llama.cpp
servers' `n_slots = 4`) parallelizes the stages that wait on the model servers:
embedding queries, generation against the 4b server, and judging against the 12b
server. Threads share the loaded index and a cached BM25 index, so no worker rebuilds
them. Retrieval builds the BM25 index once per system and then scores questions in the
pool; without that cache, parallel retrieval would multiply the tokenization cost
rather than reduce it. Generation and judging use different server processes and can
therefore overlap. The design avoids multiprocessing and cross-system concurrency:
per-question failures are logged and skipped, workers write per-batch result files that
are merged at the end, and a crash loses at most one batch.

### 5.3 Outputs and resumability

Each run writes a single directory, `runs/<timestamp>-<git-sha>/`, containing:

```
meta.json                 git SHA, model digests, config, commands, start/end, host
logs/console.log          full stdout/stderr of the run
logs/errors.log           per-question failures, does not abort the run
responses/<system>.jsonl  one line per question: passages, answer, judge verdict, timings
metrics/<system>.json     retrieval + generation metrics for that system
summary.md                generated at the end
```

The `responses/` directory is the raw record of what happened, `metrics/` holds the
derived numbers, and `summary.md` ties them together by reporting every system against
the baseline with per-question deltas, the paired permutation test, and the fixed
primary metrics, alongside a pointer to the raw log entry behind each number. Runs are
resumable: generations and judgments are cached by a key composed of the question,
system, generator, judge, and prompt hash, so a crash or a timeout resumes rather than
repeating hours of work.

## 6. Statistical protocol

Every tuning decision is made on the dev split and the test split is used once for the
final configuration, with the primary metrics fixed in advance so that the test result
cannot be selected after the fact. Comparisons between systems use a paired permutation
test over per-question deltas, which is appropriate because both systems answer the same
questions and the question-to-question variation is shared. Retrieval additionally uses
a shuffled-ranker negative control, in which the ranking is randomized; a valid
instrument must show the metric collapse under that control, and if it does not, the
metric is still measuring something other than ranking quality.

## 7. Excluded metrics and approaches

Several options were considered and rejected, and the reasons are recorded so the
choices are not mistaken for omissions.

**BLEU and ROUGE are not used as decision metrics.** The reference answers are one or
two short sentences while the generated answers are free-form paraphrases, so n-gram
overlap measures wording similarity rather than correctness and rewards copying the
reference. ROUGE-L may be reported as an optional sanity check on a factoid subset, but
no configuration is selected on it.

**Exact match is not applied generally.** It is meaningful only for a numeric or
short-answer subset, so it is reserved for those questions and excluded everywhere else,
where it would score a correct paraphrase as wrong.

**A cloud judge is not the default.** It would be a more independent judge, but it
breaks the local-only reproducibility of the evaluation and strains the broad reading
of the model policy, so it is kept as a documented fallback for the case where the local
judge fails hand-validation.

**A second judge is deferred.** Running two judges to report agreement is useful but
costs another full judging pass, so it is postponed until the primary judge has been
validated and only added if the hand labels show the need.

**Groundedness is not measured with an NLI model or embedding similarity.** Those are
cheaper but weaker at claim-level attribution, and the local language model is already
available for judging, so the LLM judge is preferred.

**The two evaluations do not use disjoint question pools.** Splitting them would double
the annotation effort and break the ability to relate retrieval quality to answer
quality on the same items.

**The harness does not use multiprocessing or run systems concurrently.** The model
servers cap concurrency at four slots and the systems contend for the same VM CPU, so
extra parallelism would only queue work; the design stays with a bounded thread pool.

## 8. Constraints and settled decisions

- The system under test uses only the permitted local models; the judge is local as
  well, and any cloud judge is an evaluation-only fallback.
- The generator and the judge are each held fixed across every arm, so a difference
  between systems is attributable to the one thing that changed.
- Question counts and splits are settled at 300 retrieval (180/120) and 100 generation
  (60/40).
- Abstention is measured on its own axis, and BLEU/ROUGE are not decision metrics.

## 9. Deliverables

The immediate deliverables are the two evaluation files with their first batch of
questions, the harness and its configuration, and the generated summary. The first
concrete step is to create `eval/retrieval-eval.json` and `eval/generation-eval.json`
with the schemas described above, after which the harness and configuration follow.
