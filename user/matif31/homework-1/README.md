# Homework 1 — CLEF RAG: structure-aware ingestion (matif31)

**Summary.** I rewrote ingestion (`clef_rag/ingest.py`) to remove PDF
boilerplate and bibliographies and to cut passages along section boundaries,
then evaluated the change on 301 new page-labelled questions with a dev/test
split and paired significance tests.

* On the **dev** set (135 questions), section-aware ingestion improved
  MRR@6 by +0.033 (p = 0.015), nDCG@6 by +0.038 (p = 0.026) and paper-level
  MRR by +0.093 (p = 0.003).
* On the **held-out test** set (166 questions) the page-level gain **did not
  replicate**: MRR@6 +0.005 (p = 0.68), nDCG@6 ±0.000, Hit@6 −0.018. Only the
  paper-level ranking kept the same direction (+0.029, p = 0.27).
* **End-to-end answers** on 80 held-out test questions, graded against
  reference answers: 0.750 (starter) vs 0.719 (improved), Δ −0.031, p = 0.48.
  No significant difference.
* On **my own 14 questions**, the improved system answered 12 correctly vs 8
  (score 0.857 vs 0.607; 4 questions better, 0 worse; p = 0.12 at n = 14) and
  put the gold page in its evidence for 14/14 vs 11/14. The starter's pilot
  set is unchanged (still a perfect score, so no regression).

So my honest answer to "how do you know it is better?" is: on my held-out
data **I can't claim better retrieval**. What I can show is how I tested it,
why the starter's metrics could not answer the question, and where the dev
gain came from and why it did not transfer. Dropping the bibliography and
template text removes 14.9% of the indexed text; without section splitting
(`clean_norefs`) that is 15% fewer passages and about 15% faster queries, at
equal retrieval quality.

The starter code under `homework_1/clef-rag/` is unchanged. My code imports it
and builds indexes in the starter's format, so `clef-rag search/ask/evaluate
--index-dir ...` work on them.

## What I changed, and why

The retriever (Chroma + BM25, reciprocal-rank fusion, six passages), the
answer chain and the models (`embeddinggemma:300m`, `gemma3:12b`) are exactly
the starter's. Only ingestion differs, so any difference in the results comes
from ingestion.

Reading the extracted text of the papers turned up three problems:

1. **The page's structure is thrown away.** `extract_pdf` collapses every page
   to one line (`re.sub(r"\s+", " ", text)`) before splitting, so the
   splitter's `"\n\n"`/`"\n"` separators never fire and passages run across
   section boundaries. pypdf keeps line breaks, and the CEUR template numbers
   its headings ("3. Method", "3.1. Dataset"), so sections can be recovered.
2. **14.9% of the indexed text is bibliography** (median 14% per paper).
   Reference lists are dense in topical words (titles of other retrieval, NER
   and LLM papers), so they compete with real content in BM25 and dense search.
3. **Every first page carries the same boilerplate**: the CC-BY notice,
   "CLEF 2026 Working Notes, 21–24 September 2026, Jena, Germany",
   corresponding-author/e-mail/ORCID footnotes, plus ligature and math-italic
   characters (`ﬁ`, `𝑖`) that BM25 tokenizes differently from a typed query.

[`ingest_plus.py`](ingest_plus.py) fixes these as separate switches, so each
can be measured on its own:

| Variant | Adds | Passages | Mean bytes | Text removed |
|---|---|---|---|---|
| `starter` | Re-implements the starter exactly (identical passage IDs and text) | 21,046 | 1,136 | – |
| `clean` | Drops template boilerplate; NFKC-normalizes ligatures and math letters | 20,665 | 1,139 | 0.9% |
| `clean_norefs` | + removes the bibliography, keeping any appendix or acknowledgements after it (including numbered appendices like "8.2. Detector Details") | 17,899 | 1,125 | 14.9% |
| **`full`** | + section-aware passages: sections are tracked across pages, splitting happens inside a section, and the section path is added to the embedded header (`title: … \| text: Track: … Section: Named Entity Recognition > Ensemble`) | 21,694 | 893 | 14.9% |
| `full_small` | `full` with 900-byte passages instead of 1,400 | 29,900 | 641 | 14.9% |
| `norefs_1100` | control: `clean_norefs` with passages sized to match `full`, without sections | 22,410 | 893 | 14.9% |

Passages still never cross a PDF page, so page citations and the starter's
page-level metrics apply unchanged. Title, authors and abstract stay together
in a paper's opening passage, because the starter's retriever always shows
that passage. I checked the parser across all 509 PDFs
(`results/corpus_stats.json`): a bibliography heading was found in 507, and
I inspected the papers with the largest removals by hand to confirm that only
bibliography pages were dropped. Doing this caught a bug (a numbered appendix
after the references was being deleted), which is fixed and covered by a test.

## How I evaluated it

### The starter's evaluation could not measure an improvement

On the starter's 12 scored pilot questions, recall, hit rate, MRR and nDCG at
k = 3 and 6 are already 1.0, and I reproduced those numbers exactly
(`results/pilot/baseline.json`). Most of these questions name their paper, the
gold pages are first pages, and the retriever always puts the top paper's
opening passage first. No change can raise a perfect score, so I built a
harder test and kept the pilot set as a regression check.

### 301 page-labelled questions with a dev/test split (`eval/hard_questions.json`)

[`make_questions.py`](make_questions.py) samples one body page per paper
(PDF page ≥ 2, before the bibliography), round-robin over all 16 tracks. It
takes a 500–900 character window of that page, using the **starter's** text
normalization so the passage is exactly what the baseline indexes, and asks
`gemma3:12b` for one question the window answers without naming the paper,
team or authors, plus a short reference answer. The gold label is the
(paper, PDF page) that the window came from.

Filters drop questions that leak the paper (title 3-grams, author surnames,
rare name-like title tokens such as team names) or depend on context a
searcher can't know ("Table 2", "Method B", "the described approach", an
unresolved "they"). That left 301 questions over 16 tracks, with gold pages
spread from page 2 to page 23. They are split **by paper** into **dev (135)**,
which I used for every design decision, and **test (166)**, which I ran once,
after choosing `full` on dev.

### Metrics, and why these

Retrieval runs through the starter's `Retriever.search` with no paper or track
filter and is scored by the starter's own `ir-measures` code over unique
(paper, page) pairs, so the numbers mean the same as in `eval/README.md`. The
main ones:

* **MRR@6 and nDCG@6**: the answer model only sees six passages, so what
  matters is whether the evidence is among them and how high.
* **Hit@6**: is the gold page in the evidence at all?
* **Paper hit / paper MRR@6**: is a passage from the right paper retrieved?
  This credits near misses where the evidence is on a neighbouring page,
  common with a single-page label.

Every comparison uses a **paired randomization (sign-flip) test** and a 95%
bootstrap CI of the mean difference ([`compare_runs.py`](compare_runs.py)).
With 135–166 questions, the CI half-width on MRR@6 is about ±0.02, so smaller
effects can't be detected.

Retrieval is not the same as answer quality, so I also ran the starter's full
`ask` pipeline (support check, cited answer, citation review) on held-out test
questions with both indexes, and had `gemma3:12b` grade each answer against
the reference answer as correct (1), partial (0.5) or incorrect (0). Refusals
count as 0, and the judge never sees which index produced the answer
([`answer_eval.py`](answer_eval.py)).

Note on Hit@1: it is 0 for every run. The starter's retriever always fills
slot 1 with the top paper's opening passage (page 1), and the gold pages are
page 2 or later, so MRR@6 is capped at 0.5 for every system. I kept the
retriever fixed to isolate ingestion, so this affects all runs equally.

## Results

### Dev set (135 questions), used to choose the design

| Index | Hit@6 | MRR@6 | nDCG@6 | Paper hit@6 | Paper MRR@6 |
|---|---|---|---|---|---|
| `baseline` (starter) | 0.793 | 0.325 | 0.443 | 0.852 | 0.621 |
| `clean` | 0.793 | 0.321 | 0.440 | 0.867 | 0.611 |
| `clean_norefs` | 0.800 | 0.332 | 0.450 | 0.874 | 0.663 |
| **`full`** | **0.844** | **0.357** | **0.481** | **0.896** | **0.714** |
| `full_small` | 0.822 | 0.342 | 0.463 | 0.896 | 0.663 |
| `norefs_1100` (control) | 0.807 | 0.331 | 0.451 | 0.867 | 0.668 |

`full` vs baseline on dev: MRR@6 +0.033 [CI +0.007, +0.059], p = 0.015;
nDCG@6 +0.038 [+0.005, +0.072], p = 0.026; paper MRR +0.093 [+0.033, +0.154],
p = 0.003 (33 questions better, 19 worse). No other variant was significant,
so I picked `full`. The size-matched control (`norefs_1100`) does **not**
reproduce the dev gain, so on dev the gain came from section structure, not
from smaller passages. Boilerplate cleaning alone changed nothing.

### Held-out test set (166 questions), run once

| Index | Hit@6 | MRR@6 | nDCG@6 | Paper hit@6 | Paper MRR@6 |
|---|---|---|---|---|---|
| `baseline` (starter) | 0.855 | 0.343 | 0.472 | 0.892 | 0.668 |
| `clean` | 0.843 | 0.349 | 0.474 | 0.892 | 0.683 |
| `clean_norefs` | 0.843 | 0.347 | 0.473 | 0.886 | 0.666 |
| **`full`** (chosen on dev) | 0.837 | 0.348 | 0.472 | 0.904 | 0.697 |
| `full_small` | 0.904 | 0.348 | 0.488 | 0.928 | 0.652 |
| `norefs_1100` (control) | 0.867 | 0.353 | 0.483 | 0.898 | 0.685 |

`full` vs baseline on test: MRR@6 +0.005 [−0.017, +0.026], p = 0.68; nDCG@6
−0.000 [−0.028, +0.027], p = 0.98; Hit@6 −0.018, p = 0.65; paper MRR +0.029
[−0.023, +0.080], p = 0.27. **No variant differs significantly from the
baseline on test.** `full_small` has the highest test Hit@6, but it was not
the dev choice, and picking it now would be selecting on the test set.

Pooling dev and test (301 questions) gives `full` +0.017 MRR@6 (p = 0.045)
and +0.058 paper MRR (p = 0.005). Because dev was used to choose `full`, the
pooled estimate is biased upward. I report it for completeness but do not
treat it as evidence.

**Why the dev gain did not transfer.** I checked every test question where
`full` lost the gold page (11 lost, 8 won) for a bug. In all of them the
gold passage's text is present in the `full` index (word coverage 0.91–1.00),
so nothing was wrongly deleted. The losses are ranking near-misses, mostly
the right paper with an adjacent page (gold page 6 retrieved as page 5, and
similar). They also expose one mechanism: section-aware splitting produces
several non-overlapping passages on the same page, and the starter only
de-duplicates passages that overlap, so `full` sometimes spends 2–3 of its six
slots on one page (for example, hard-211 retrieved page 4 three times). That
leaves fewer distinct pages for the page-level metrics. My reading is a small
true effect on finding the right paper, plus a dev result that was partly luck
from choosing the best of four variants. The held-out split is what caught
that.

### Answer quality on held-out test questions (80 questions, `results/answers_test.json`)

The first 80 test questions (all 16 tracks), run through the starter's full
`ask` pipeline with each index and graded against the reference answers:

| Index | Score | Correct | Partial | Incorrect | Abstained | Pipeline error | Cites gold paper | Cites gold page |
|---|---|---|---|---|---|---|---|---|
| `baseline` | 0.750 | 53 | 14 | 2 | 10 | 1 | 0.79 | 0.69 |
| `full` | 0.719 | 52 | 11 | 4 | 9 | 4 | 0.74 | 0.68 |

Δ score −0.031, p = 0.48 (7 questions better, 9 worse). Leaving out the
questions where either pipeline raised an error gives 0.776 vs 0.757
(76 questions, p = 0.71). So answer quality on held-out data matches the
retrieval result: **no measurable difference**. Three of the improved run's
errors are the starter's 900-token answer limit ("The answer hit its output
limit"). That may be chance, or the section-split evidence may lead the model
to write longer answers. On my own questions the pattern reverses (the
starter hit the limit twice, the improved system never did), so it is most
likely chance.

### My own questions (`eval/my_questions.json`)

I wrote 14 questions after reading body pages of papers from 12 tracks
(ImageCLEF, including DS@GT ARC's own CT-slice privacy paper, plus LongEval,
JOKER, BirdCLEF/LifeCLEF, QuantumCLEF, CheckThat!, eRisk, HIPE, TalentCLEF,
Touché, EXIST and PAN), each with a verified gold page and reference answer.

| Index | Gold page in top 6 | MRR@6 | nDCG@6 | Paper hit@6 | Paper MRR@6 |
|---|---|---|---|---|---|
| `baseline` | 11/14 | 0.327 | 0.443 | 14/14 | 0.804 |
| `full` | **14/14** | 0.365 | 0.523 | 14/14 | 0.714 |

`full` found the gold page for the three questions the starter missed: the
JOKER pun-evaluation question, the CheckThat! NumCoT question and the HIPE
distillation question. It lost none. Its paper-level MRR is lower because in
two questions (the CT-slice duplicates question and the QuantumCLEF QUBO
question) another paper's opening passage took slot 1, although the gold page
was still at rank 3.

Answers to my questions through the starter's `ask` pipeline
(`results/answers_my_questions.json`):

| Index | Score | Correct | Partial | Abstained | Pipeline error | Cites gold page |
|---|---|---|---|---|---|---|
| `baseline` | 0.607 | 8 | 1 | 2 | 3 | 6/14 |
| `full` | **0.857** | **12** | 0 | 1 | 1 | **9/14** |

The improved system is better on 4 questions and worse on none (p = 0.12;
14 questions is too few to show significance). Examples:

* *"Which retrieval paradigm and which software library were most common among
  LongEval 2026 runs?"* Starter: "I couldn't verify an answer against the
  retrieved passages." Improved: "The most common retrieval paradigm was
  lexical ranking, used by all 20 runs [S3]. The most frequently used software
  library was python-terrier, used by 8 teams [S2]." (correct)
* The eRisk LoRA-toggling question and the PAN genre-prefix question: the
  starter's answer hit the output limit (pipeline error), while the improved
  system answered correctly and cited the gold page.
* The BirdCLEF TFLite question: partially correct with the starter, fully
  correct with the improved index.

The ImageCLEF duplicate-slices question fails for **both** systems inside the
starter's question router: "how many" sends it to the LLM classifier, which
returns a non-existent track and raises "The question refers to an unknown
track". That is a bug in the starter's routing, not in retrieval.

My hand-written questions use their own wording, whereas the generated
questions often reuse the passage's wording, which favours exact keyword
matching with any chunking. That is one possible reason why section context
helps more here than on the generated test set. With 14 questions it is a
hypothesis, not a result.

### Regression check: the starter's pilot set

`clef-rag evaluate --retrieval-only` on `full` gives exactly the baseline's
pilot scores: 12/12 retrieval passes, 0 errors, and Recall/Hit/MRR/nDCG@3 =
1.0 (`results/pilot/`).

## Limitations and what I would do next

* **One gold page per question.** Questions are generated from one page, but
  another page or paper may also answer them; those count as misses for every
  system. Paper-level metrics partly compensate.
* **Generated questions** borrow the passage's wording, which favours lexical
  matching, and a 12B model wrote them. I filtered for leaks and vagueness,
  but some remain ambiguous in a 508-paper corpus.
* **The judge is the same model family as the generator**, and it decides
  "partial" subjectively. Both systems are graded the same way, which keeps
  the comparison fair but not the absolute numbers.
* **Power.** With about 150 questions per split, effects below about 0.02 MRR
  can't be detected. A larger test set would be the first thing to add.
* **Next step:** de-duplicate the six evidence passages by page (or merge
  same-page neighbours) so section-aware chunks don't crowd out other pages.
  That changes the retriever, so it needs a fresh test set to evaluate fairly.

## Files

| File | Purpose |
|---|---|
| [`ingest_plus.py`](ingest_plus.py) | Improved ingestion; builds starter-compatible indexes (`--variant`) |
| [`make_questions.py`](make_questions.py) | Generates and filters the page-labelled dev/test questions |
| [`evaluate_runs.py`](evaluate_runs.py) | Retrieval metrics for several indexes on the same questions |
| [`compare_runs.py`](compare_runs.py) | Paired randomization test and bootstrap CI between two runs |
| [`answer_eval.py`](answer_eval.py) | Starter `ask` on two indexes, graded against reference answers |
| [`corpus_stats.py`](corpus_stats.py) | Text removed and passage sizes per variant |
| `eval/hard_questions.json` | 301 generated questions with gold (paper, page), split dev/test |
| `eval/my_questions.json` | 14 questions I wrote with gold pages and reference answers |
| `results/{dev,test}/` | Per-question retrieval results for every index, plus `compare_*.json` |
| `results/my_questions/`, `results/pilot/` | My questions and the pilot regression check |
| `results/answers_*.json` | Generated answers, citations and judge verdicts |
| `tests/test_ingest_plus.py` | Unit tests: starter parity, headings, references, appendices, offsets |

## How to run

From the repository root, after the starter setup (`uv sync --locked` in
`homework_1/clef-rag`, `ollama pull gemma3:12b embeddinggemma:300m`, and
`git lfs pull` then `unzip data.zip` in `homework_1/clef-rag`). On macOS, use
Ollama's official build (`brew install --cask ollama-binary`); the
Homebrew-compiled `ollama` formula could not load `embeddinggemma:300m` on my
machine ("wrong number of tensors").

```sh
RUN="uv run --project homework_1/clef-rag python"
H=user/matif31/homework-1
I=homework_1/clef-rag/index

# 1. Baseline index (starter code, unchanged) and the improved index
(cd homework_1/clef-rag && uv run clef-rag ingest --index-dir index/baseline)
cp $I/baseline/snapshots/*.html $I/catalog-snapshot.html   # same catalog for every variant
for v in clean clean_norefs full full_small; do
  $RUN $H/ingest_plus.py --variant $v --data-dir homework_1/clef-rag/data \
    --index-dir $I/$v --catalog-html $I/catalog-snapshot.html \
    --raw-cache-dir $I/raw-extraction-cache --shared-embedding-cache $I/shared-embedding-cache
done

# 2. Use the improved index with the starter's own commands
(cd homework_1/clef-rag && uv run clef-rag ask --index-dir index/full \
  "How did a BirdCLEF+ 2026 participant make PerchV2 fit within the CPU inference limit?")

# 3. Questions (already in eval/; regenerate with) and evaluation
$RUN $H/make_questions.py --catalog-html $I/catalog-snapshot.html --data-dir homework_1/clef-rag/data \
  --raw-cache-dir $I/raw-extraction-cache --output $H/eval/hard_questions.json
$RUN $H/make_questions.py --refilter --catalog-html $I/catalog-snapshot.html --data-dir homework_1/clef-rag/data \
  --raw-cache-dir $I/raw-extraction-cache --output $H/eval/hard_questions.json
$RUN $H/evaluate_runs.py --questions $H/eval/hard_questions.json --split test \
  --index baseline=$I/baseline --index full=$I/full --output-dir $H/results/test
$RUN $H/compare_runs.py $H/results/test/baseline.json $H/results/test/full.json
$RUN $H/answer_eval.py --questions $H/eval/hard_questions.json --split test --limit 80 \
  --index baseline=$I/baseline --index improved=$I/full --output $H/results/answers_test.json

# 4. Tests
uv run --project homework_1/clef-rag --with pytest pytest $H/tests -q
```

Indexes, PDFs and model weights are not committed. Every number in this
README comes from a file in `results/`.
