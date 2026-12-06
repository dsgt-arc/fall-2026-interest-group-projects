# Ranking and model experiments

Experiments 1 and 2 use the same ten original questions, Chroma index generation, EmbeddingGemma, and six-passage budget. The [patch](ranked-first.patch) changes the order in which ranked passages and opening passages are considered for those slots.

## Experiment 1 — Ranked evidence first with Gemma 3 4B

| Retrieval metric | Stock | Ranked first |
|---|---:|---:|
| Questions retrieving all required paper evidence | 7/10 | 7/10 |
| Hit rate at rank 1 | 0.100 | 0.400 |
| Recall@6 | 0.700 | 0.700 |
| MRR@6 | 0.350 | 0.520 |
| nDCG@6 | 0.440 | 0.553 |

Ranked first moved the judged page to rank one for orig-04, orig-08, and orig-09, and put the first of the two required pages for orig-06 at rank one. The gold page for orig-10 slipped from first to second. The same three cases missed their gold pages. This is a ten-question development set.

The two-paper question orig-06 now gives the requested facts from both documents, after the stock answer hit its output limit. It adds an incorrect statement about the example skill rubric. Orig-03 now gives the clip length and approximate recording count, while omitting the requested number of clips. Orig-07 still omits the relevant subset. The unknown-track error remains on orig-01. The “all requested facts” count checks coverage of the requested information. Reviewers should also inspect any extra claims and citations.

## Experiment 2 — Stock versus ranked evidence first with Gemma 3 12B

The 12B comparison keeps the questions, index, embedding model, and starter generation settings fixed. Job `7569729` runs both variants on the same Intel CPU node. It uses the Ollama `gemma3:12b` model in Q4_K_M quantization, with digest `b92b218582c521ba287f38f1d6057dcd3c6cbff036f13cac97b5d861f5e58ec3`. The evaluator saves each case as it finishes.

| Answer outcome | 4B stock | 4B ranked first | 12B stock | 12B ranked first |
|---|---:|---:|---:|---:|
| All requested facts answered | 6 | 7 | 6 | 6 |
| Partial answer | 1 | 2 | 3 | 3 |
| Abstention | 1 | 0 | 0 | 0 |
| Execution or routing error | 2 | 1 | 1 | 1 |
| Accepted by the automated citation check | 7 | 9 | 9 | 9 |

Stock 12B left part of three questions unanswered. Orig-03 gave the clip length without stating the number of clips. Orig-06 gave the Spanish translation instruction and cited the skill-labeling rubric, omitting the evaluation grades of 2 and 1. Orig-07 gave macro F1 and cited the full held-out set, omitting that the classification metric uses the fallacious subset. All three passed the automated citation check. Orig-01 still raised the unknown-track error.

Ranked-first 12B fixed orig-07 by naming the fallacious subset, but identified nDCG as the primary metric in orig-02, where stock correctly gave MAP. Orig-03 and orig-06 remained incomplete. It also reported an extraneous, poorly labeled statistic in orig-08. Slurm job 7569729 finished both ten-question reports in 42m48s.

## Experiment 3 — Retrieval settings

All variants start from ranked-first and use the frozen questions and index. Three rows extend the 40-candidate run by changing one additional setting. All new retrieval-only configurations finished with zero errors.

| Configuration | Changed setting | All labeled evidence found | Hit@1 | Recall@6 | nDCG@6 | Recall@10 |
|---|---|---:|---:|---:|---:|---:|
| `ranked-first` | Reference, 6 passages and 20 candidates | 7/10 | 0.400 | 0.700 | 0.553 | — |
| `ranked-k8` | 8 passages | 7/10 | 0.400 | 0.700 | 0.553 | 0.700 |
| `ranked-k10` | 10 passages | 9/10 | 0.400 | 0.700 | 0.553 | 0.900 |
| `ranked-sem75` | 75% semantic weight | 8/10 | 0.400 | 0.800 | 0.573 | 0.800 |
| `ranked-lex75` | 75% keyword weight | 7/10 | 0.600 | 0.700 | 0.626 | 0.700 |
| `ranked-c10` | Fusion constant 10 | 6/10 | 0.400 | 0.600 | 0.514 | 0.600 |
| `ranked-pool40` | 40 candidates per retriever | 8/10 | 0.400 | 0.800 | 0.588 | 0.800 |
| `ranked-page-cap` | One passage per PDF page | 7/10 | 0.400 | 0.700 | 0.553 | 0.700 |
| `ranked-pool40-sem75` | 40 candidates, 75% semantic weight | 8/10 | 0.400 | 0.800 | 0.583 | 0.800 |
| `ranked-pool40-lex75` | 40 candidates, 75% keyword weight | 7/10 | 0.600 | 0.700 | 0.619 | 0.700 |
| `ranked-pool40-k10` | 40 candidates, 10 passages | 8/10 | 0.400 | 0.800 | 0.588 | 0.800 |
| `ranked-k10-named-pool` | 40 candidates for named papers, 20 otherwise, 10 passages | 10/10 | 0.400 | 0.800 | 0.588 | 1.000 |
| `ranked-count-context` | 10 passages for count questions, 40 candidates for named-paper counts | 9/10 | 0.400 | 0.800 | 0.588 | 0.900 |

With ten passages, the BirdCLEF+ and SimpleText overview pages both appeared at position 10. Each chunk contained the requested facts. The original 12,000-byte evidence budget could not include those passages for these questions. A follow-up answer run compares 12,000 and 21,000 bytes at the same ten-passage depth.

The 40-candidate pool found the JOKER gold page at position 6, which enables a separate test of explicit-paper count routing. A 75% keyword weight put six labeled pages at rank one and gave the highest nDCG@6. The higher semantic weight recovered the SimpleText gold page within six passages. The lower fusion constant lost a labeled page, and the one-per-page cap left the measured page metrics unchanged.

Exact settings, per-case scores, and report files are in `tuning-v1/`. The [configuration builder](prepare_tuning.py) constructs each isolated version from the recorded starter commit.

## Experiment 4 — End-to-end answer checks with Gemma 3 4B

The answer review counts a response as complete when it covers every requested fact. Incorrect extras are recorded in the per-question notes. The citation verifier's own acceptance is reported separately.

| Configuration | Change from ranked-first unless shown | Complete | Partial | Abstained | Errors | Citation accepted |
|---|---|---:|---:|---:|---:|---:|
| Ranked-first reference | Six passages, 12,000 bytes, 300 reviewer tokens | 7 | 2 | 0 | 1 | 9 |
| `ranked-scope` | Use the named paper for within-paper count questions | 7 | 2 | 1 | 0 | 9 |
| `ranked-parts` | Ask the generator to address each requested part explicitly | 7 | 1 | 0 | 2 | 8 |
| `ranked-check` | Give the reviewer all excerpts and ask it to check coverage | 7 | 1 | 0 | 2 | 8 |
| `ranked-k10` | Retrieve ten passages, retain 12,000-byte budget | 7 | 2 | 0 | 1 | 9 |
| `ranked-k10-budget` | Ten passages with 21,000-byte budget | 4 | 3 | 0 | 3 | 7 |
| `ranked-k10-named-pool` | Add count routing and 40 candidates for named papers to the ten-passage, 21,000-byte configuration | 5 | 2 | 1 | 2 | 7 |
| `ranked-pool40-scope` | 40 candidates plus named-paper count routing, six passages | 6 | 3 | 1 | 0 | 9 |
| `ranked-k10-budget-review600` | Raise reviewer cap to 600 on the 21,000-byte configuration | 7 | 1 | 1 | 1 | 8 |
| `ranked-count-context` | Expand count-question context and set reviewer cap to 600 | 8 | 1 | 0 | 1 | 9 |
| `ranked-count-citations` | Selective count expansion and a direct numeric citation instruction | 9 | 1 | 0 | 0 | 10 |
| `ranked-count-short-review` | Bound the wider-context reviewer explanation | 9 | 1 | 0 | 0 | 10 |
| `ranked-count-extra-opening` | Preserve opening passages, including extra room for expanded counts | 5 | 2 | 2 | 1 | 7 |

The routing-only change turned the JOKER unknown-track error into an abstention. The named-paper candidate pool and ten passages recovered the exact count and selection rule, but larger context also caused incomplete answers, abstentions and output-limit errors. The expanded-budget run hit two different limits. Its BirdCLEF citation reviewer used 300 output tokens; its SimpleText sufficiency check used 200. Both prompts fit the model's context window. On one identical evidence list, the 8-CPU and 16-CPU runs returned different answers despite using the same model tag and seed. A matched rerun on the editor node changed only orig-01 and orig-03. Selective context answered orig-01, while orig-03 reached the 600-token review cap. The other eight answers were byte-identical. This comparison went from 7/10 to 8/10 complete, with summed case time rising from 786 to 993 seconds.

## Experiment 5 — Preserving opening passages

The separate starter set favors opening pages because its gold references are mostly paper introductions. The original questions favor evidence deeper in the papers. Reserving an opening passage keeps it available when higher-ranked passages fill the budget. An opening that already ranks highly keeps its position.

| Configuration | Opening rule | Original set | Starter set |
|---|---|---:|---:|
| `ranked-count-citations` | Selective count context | 9/10 | 5/12 |
| `ranked-count-openings-named` | Also reserve opening pages for named papers | 9/10 | 10/12 |
| `ranked-count-openings-all` | Also reserve opening pages for named and open searches | 8/10 | 12/12 |
| `ranked-count-extra-opening` | Reserve all openings and give expanded counts an additional opening slot | 9/10 | 12/12 |

Reserving an opening everywhere recovered all starter pages. It displaced the original BirdCLEF gold passage at the final slot. An additional trial gave count questions an extra opening-passage slot, retaining 9/10 and 12/12 retrieval coverage. Its full-answer run still withheld two answers and hit an output limit, and complete answers fell to 5/10.

## Starter answer check

The first two configurations ran sequentially on one node in job 7571711. This set has four catalog questions, four expected abstentions, and twelve answerable paper questions.

| Configuration | Catalog checks | Correct abstentions | Accepted answerable responses | Errors |
|---|---:|---:|---:|---:|
| Ranked-first reference | 4/4 | 4/4 | 11/12 | 0 |
| Selective count context with direct numeric citation prompt | 4/4 | 4/4 | 10/12 | 0 |
| Selective count context with extra opening slot, job 7571966 | 4/4 | 4/4 | 11/12 | 0 |

Only MultiClinSum-2 changed in the same-node pair. Expanded context led to an abstention where ranked-first gave the requested number of languages and report type. The extra opening slot restored the 15-language count and omitted the report type. It abstained on the keyword-refinement question, where the matched reference and selective count answer both incorrectly gave 500 instead of 24. This illustrates why automated citation acceptance and factual coverage are reported individually.

## Best original-question configuration

The 4B run in job 7571449 covered every requested fact on 9 of 10 original questions, with no execution errors. The corresponding results were 6/10 with stock and 7/10 with ranked evidence first. The setup uses six passages for most questions, up to ten for count questions, 40 retrieval candidates for counts scoped to named papers, and a 600-token citation-review cap. It asks for a direct citation when giving an exact count.

The verified JOKER answer cites the annotated paper page. The BirdCLEF answer gives 7,200 clips of five seconds each and cites related passages that omit the exact total. The fallacy answer gives macro F1 and omits the fallacious subset. A few otherwise complete answers include inaccurate extras, recorded in the manual reports. The ten original questions were used for tuning. The separate starter checks show a tradeoff, so this remains a candidate for further evaluation.

[The patch](selective-counts.patch) reproduces the two modified source files from the measured run. It applies to the stock commit and was checked against the isolated experiment sources. To rebuild the same candidate without changing the checkout, run from the repository root on a PACE compute allocation with local Ollama active.

```bash
draft=user/ChakPC/homework-1/clef-rag
baseline="$HOME/scratch/clef-rag/baseline-2e89022"
variant="$baseline/tuning-v1/replicate-selective-counts"

python3 "$draft/prepare_tuning.py" "$variant" \
  --top-k 10 --evidence-bytes 21000 --named-candidates 40 --scoped-counts \
  --review-tokens 600 --expand-count-questions --cite-exact-counts

PYTHONPATH="$variant/homework_1/clef-rag/src" \
  "$HOME/scratch/venvs/clef-rag/bin/python" -m clef_rag evaluate \
  --index-dir "$baseline/index" --model gemma3:4b \
  --questions "$draft/questions-original.json" --output "$variant/recheck.json"
```

## Raw reports

The report root is `~/scratch/clef-rag/baseline-2e89022/`.

| Run | Report path relative to the root |
|---|---|
| 4B stock retrieval | `original-v1/retrieval-evaluation.json` |
| 4B stock full answers | `original-v1/evaluation-final.json` |
| 4B ranked retrieval | `ranked-first-v1/ranked-4b-retrieval.json` |
| 4B ranked full answers | `ranked-first-v1/ranked-4b-full.json` |
| 12B stock full answers | `ranked-first-v1/stock-12b-full.json` |
| 12B ranked full answers | `ranked-first-v1/ranked-12b-full.json` |

The experiment directories also contain the frozen questions, model digest records, run commands, and logs. Slurm exit status and `compare-12b.complete` mark a complete 12B paired run. In `tuning-v1/`, each configuration has a `configs/<configuration>/settings.json` record and an isolated source tree. Its completed retrieval, full-answer, starter and manual review JSONs are named after the configuration. [The results index](tuning-results.json) records the scores, settings, and paths for all 24 measured configurations, including the repeated reference.
