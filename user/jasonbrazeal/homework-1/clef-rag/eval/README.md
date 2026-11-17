# Evaluation

The shipped 20-question pilot (`questions.json`, run with `clef-rag evaluate`) scores a
perfect 1.0 on every retrieval metric by construction: most questions name their paper,
which the evaluator passes to the retriever as a hard filter, every gold page is page 1,
and the retriever always prepends the leading paper's opening passage. This directory
replaces it with an instrument that can show whether a change genuinely improves the
system, plus a harness that runs the whole experiment matrix from one command. The
design rationale is in
[`clef-rag-eval-redesign.md`](../../clef-rag-eval-redesign.md).

```sh
uv run python run_evals.py --config eval/configs/all.json
```

## Question sets

| File | Contents |
| --- | --- |
| `canonical-questions.json` | Source of truth: every question with its splits, gold pages, reference answer, and evidence quotes |
| `retrieval-eval.json` | Retrieval view: `id`, `track`, `category`, `split`, `question`, `gold_sources` |
| `generation-eval.json` | Generation view: the same fields plus `answerable`, `reference_answer`, `reference_status`, and `grounding` (gold pages and evidence quotes) |
| `build_views.py` | Regenerates both views from the canonical file and validates them |

Edit only `canonical-questions.json`, then run `uv run python eval/build_views.py`. The
views share question IDs and text, so a retrieval change and a generation change can be
related on the same items. Answerable generation questions are a subset of the
retrieval questions, and unanswerable questions appear only in the generation view.

- **Retrieval:** 300 questions, 180 dev / 120 test. No question carries a paper filter, so
  every question searches all 508 indexed papers, and every gold page is page 2 or later.
- **Generation:** 100 questions, 60 dev / 40 test: 84 answerable questions drawn from the
  retrieval set and 16 unanswerable ones (one per track).
- **Stratification:** every one of the 16 tracks has at least 12 retrieval questions
  (more for larger tracks), and the categories are single-paper (239), synthesis or
  comparison across two or three papers (61), and unanswerable (16). Splits are
  stratified by track and category.

Each answerable question was drafted from the extracted page text with at least one
verbatim evidence quote per gold paper, and the quotes were checked mechanically against
the page they cite. Facts that also appear on page 1 or in another paper, such as a
track overview summarizing a team, were avoided for single-paper questions. Gold pages
list every page in the gold paper that states the answer, but, as with any sparse
judgments, an unlisted page can still be relevant.

Reference answers must be written or verified by a human; a reference produced by the
generator would make correctness meaningless. Every question starts with
`"reference_status": "drafted"`. After checking a reference against its evidence, set it
to `"verified"` in the canonical file and rebuild the views. The summary reports how many
references are still drafted.

## Retrieval metrics

Relevance is binary over unique `(paper, PDF page)` pairs, as in the pilot, and
`clef_rag.metrics` computes precision, recall, hit rate, MRR, MAP, and nDCG at k in
{1, 3, 6} unchanged. **nDCG@6 is the primary retrieval metric**, because an answer can
only cite the six passages the retriever returns. The harness adds three measurements:

- **Recall at depth** {20, 50, 100} over unique pages, from a second ranking with the same
  settings and 200 candidates per retriever. It separates a page that was never found
  (an embedding or candidate-pool problem) from one that was found but ranked too low (a
  ranking problem).
- **Paper recall at k**: the fraction of gold papers that appear at all, which isolates
  finding the paper from locating the page within it.
- **Cost**: query latency from a sequential probe of 20 warm queries (the parallel stage's
  timings include thread contention), Chroma index size, and ingest time.

## Generation metrics

The generator is `gemma3:4b` and the judge is `gemma3:12b`, both fixed across every
system. Each answer is scored on independent axes:

| Axis | Definition |
| --- | --- |
| Citation precision | (claim, cited passage) pairs where the passage supports the claim, divided by all citation pairs |
| Citation recall | Claims fully entailed by the passages they cite, divided by all claims |
| Correctness | `correct` / `partial` / `incorrect` against the reference answer (1 / 0.5 / 0) |
| Completeness | `complete` / `partial` / `incomplete`; catches a comparison that drops a paper |
| Relevance | `relevant` / `partial` / `irrelevant` to what was asked |
| Conciseness | Mean answer length in words, and the rate of unsolicited content |
| Abstention | Answer rate on answerable questions; abstention rate on unanswerable ones |

Abstention is its own axis: correctness, completeness, and relevance are averaged only
over answers that were produced. For paired comparisons, the **answer score** folds
abstention in, scoring an abstention on an answerable question as 0. **The primary
generation metrics are the answer score and citation recall.** The summary also crosses
groundedness with correctness: grounded but wrong points at retrieval or the corpus,
correct but ungrounded means answering from memory, and both ungrounded and wrong is a
hallucination.

When the answer chain itself gives up (invalid structured output, its own output limit,
or rejected citations), the question is recorded as a *chain failure* and scored as a
non-answer, since that is what a user sees. Server or network failures are logged in
`logs/errors.log` and excluded instead.

## Judge

The judge receives the question, the reference answer, the passages the answer cites,
and the answer's claims with their citations, never the system's name. It rules on each
claim's groundedness first and assigns the whole-answer axes afterwards, so the
groundedness verdict stays anchored to the evidence. Answers are judged one at a time,
so there is no ordering for the judge to pick up on.

Validate the judge before trusting any generation number:

```sh
uv run python eval/judge_agreement.py sample --run runs/<run-id> --n 25
# fill in every null under "human" in eval/judge-labels.json
uv run python eval/judge_agreement.py score
```

`sample` writes a blind labeling file, with the judge's verdicts in a sidecar file, and
`score` reports raw agreement and Cohen's kappa per axis. If several judgments are wrong,
fix the rubric in `src/clef_rag/harness/judge.py` or replace the judge, never the
reported numbers. If the axes move in lockstep (a halo effect), split them into separate
judge calls.

## Harness

`run_evals.py` loads the configuration, prints what it will do, and asks for
confirmation:

```text
Config: eval/configs/all.json
Systems: 5 (baseline, dim-512, dim-256, dim-128, shuffled-control)
Split: dev
Questions: 180 (180 dev / 0 test) retrieval, 60 (60 dev / 0 test) generation
Generator: gemma3:4b (fixed)   Judge: gemma3:12b (fixed)

What will happen:
  ingest      2 embedding configuration(s) need a new index (dim-512, dim-256)
  retrieval   5 systems x 180 questions
  generation  4 systems x 60 questions (222 new)
  judging     up to 222 new answers
Reused: indexes for baseline, dim-128, shuffled-control; 18 cached generations, 14 cached judgments

Estimated time: ~2h 19m
  ingest ~4m   retrieval ~15m   generation ~58m   judging ~1h 02m
  (rates self-calibrate from runs/timings.json)

Output: runs/2026-10-30T00-03-33Z-2e89022/
Proceed? [y/N]
```

Generation and judging overlap, so the estimate is an upper bound.

| Option | Effect |
| --- | --- |
| `--split dev\|test\|all` | Defaults to `dev`. Run `test` once, for the final configuration only |
| `--systems a,b` | Run a subset of the configured systems |
| `--limit N` | Evenly spaced sample of N questions per view, for smoke runs |
| `--workers N` | Threads per stage (default 4) |
| `--yes` | Skip the confirmation prompt, for unattended runs |

A system is an embedding configuration (EmbeddingGemma truncated to a Matryoshka prefix of
`dimensions`, or full size when null) plus retriever settings (`candidates`,
`semantic_weight`, `rrf_c`, `prepend_intro`, `top_k`, `shuffle`); the defaults reproduce
the shipped retriever. Each truncated configuration gets its own index under
`index/variants/`. Variants reuse the base index's extraction cache and its cache of
full-size embeddings, so building one costs only Chroma insertion time, and an index is
rebuilt only when its embedding configuration changes.

Systems run one at a time. Within a system, retrieval, generation, and judging each use a
pool of `--workers` threads, and generation overlaps with judging because they use
different servers. The llama.cpp servers share one 8,192-token KV cache across their
four slots, and when concurrent requests together exceed it the server rejects all of
them. The harness therefore reserves each request's exact prompt size plus its output
limit against that budget, so in practice about two generation requests run at once.
Starting the servers with `-c 32768 -np 4` gives each slot a full 8K context and lets all
four run in parallel.

Each run writes `runs/<timestamp>-<git-sha>/`:

```text
meta.json                 git SHA, llama.cpp model files, config, command, start/end, host
logs/console.log          full stdout/stderr of the run
logs/errors.log           per-question failures with tracebacks; they do not abort the run
responses/<system>.jsonl  one line per question: passages, answer, judge verdict, timings
metrics/<system>.json     retrieval and generation metrics, plus the baseline comparison
summary.md                every system against the baseline, with pointers into responses
```

Generations and judgments are cached under `runs/cache/` and keyed by question, system
fingerprint, generator, judge, and prompt hash. A generation is reused only if it was
produced from the same retrieved passages. After a crash, rerunning the same command
reuses all finished work, and the preflight summary shows how much will be reused.
Per-unit rates in `runs/timings.json` calibrate the time estimate.

## Statistical protocol

Tune on the dev split and run the test split once for the final configuration, with the
primary metrics fixed above. Every system is compared with the baseline using a
two-sided paired sign-flip permutation test (10,000 permutations) over per-question
deltas. `shuffled-control` replaces the ranking with a random sample of the corpus. A
valid instrument must show nDCG@6 collapse under it, and the summary flags it if it does
not.

BLEU and ROUGE are not used as decision metrics, because short references and free-form
answers make n-gram overlap measure wording rather than correctness. Exact match is
likewise not used, since it would score correct paraphrases as wrong.
