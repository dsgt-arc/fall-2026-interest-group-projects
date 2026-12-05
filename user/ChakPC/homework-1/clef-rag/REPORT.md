# CLEF RAG homework report

## The task and result

The CLEF 2026 working notes contain hundreds of papers about research tasks and the teams that took part. This homework asks us to improve a starter tool that answers questions about those papers and shows where it found its answers. I set up the starter, wrote ten questions of my own, and ran the same questions through each new version. [Homework instructions](../../../../homework_1/clef-rag/README.md)

**On those ten questions, complete answers rose from 6 to 9.** The best version gave the strongest search results first and showed more evidence only for questions that asked for counts. On the separate starter set, its automatic citation check accepted one fewer paper answer than the version that only changed passage order.

## How the system works

RAG stands for **retrieval-augmented generation**. The tool looks up passages from the papers, then uses those passages to write an answer.

1. **Prepare the papers.** The tool extracts text from each PDF and splits it into short passages. Each passage keeps its paper ID and page number. Passages are at most 1,400 bytes, with up to 250 bytes shared between neighbors so a fact has a better chance of staying together. The run prepared 21,046 passages from 508 papers and one preface.
2. **Find possible evidence.** One search, called BM25, scores shared words and gives rarer words more weight. The other uses a model called EmbeddingGemma to turn text into a list of numbers, called an *embedding*. Comparing those lists helps find passages with a similar meaning even when they use different words. ChromaDB stores the passages and their embeddings so the tool can reuse them.
3. **Choose what the answer model sees.** The two searches bring back up to 20 passages each. The tool combines the lists, giving more credit to passages near the top of either list and weighting the two searches equally. The starter usually keeps six passages and gives an opening passage the first slot. It then fits the evidence and its paper and page labels into a separate 12,000-byte budget, which also accounts for the question length.
4. **Write and check the answer.** The answer-writing model is Gemma 3. The two sizes I tested, 4B and 12B, have roughly four and twelve billion learned values. The model checks whether the excerpts contain enough evidence, drafts an answer with paper and page citations, and checks its claims against the cited text. It can try one correction or say it has insufficient evidence. Questions about the collection itself, such as how many papers are listed, can be answered directly from the paper catalog stored in SQLite. [Starter system overview](../../../../homework_1/clef-rag/README.md)

## How I judged it

For each original question, I saved the expected facts and the PDF pages that support them. For example, I asked for the number and duration of clips in a bird-sound study. Page 5 of paper317 gives the answer, 7,200 clips of five seconds each. Nine of the ten questions require evidence past page one. One asks for facts from two different papers. I kept these questions, the indexed papers, and the model for matching by meaning fixed across the comparisons. I also ran a separate set of 20 questions supplied with the homework to check how the changes behaved on other examples. [Original questions and answer key](questions-original.json) · [Starter evaluation guide](../../../../homework_1/clef-rag/eval/README.md)

| What I checked | How I counted it |
|---|---|
| **Did the search find the evidence?** | I counted questions where the search returned at least one labeled page for each required paper. I also checked how often the very first result was a labeled page. |
| **Did the answer cover what was asked?** | I checked each answer against the expected facts. A complete answer covered every requested fact. I counted partial answers, cases where the system said it lacked evidence, and errors separately. I also noted inaccurate extra claims. |
| **Did the citations support the answer?** | I recorded whether the system's own citation check accepted each answer and inspected the citations during review. I also checked the starter set's four exact catalog answers and four cases where the system should say it has insufficient evidence. |

These scores can disagree. For example, the starter answered a SimpleText question correctly using another paper even though it missed the labeled overview page. At the other extreme, a citation check can accept what the answer says even if the answer leaves out half of the question.

## What changed, and what happened

### 1. Put the strongest search results first

I changed the order first because the starter put a paper’s first page at the top for all ten questions, even though most questions needed a later page. With Gemma 3 4B, the starter found the labeled evidence for 7 of 10 questions and put a labeled page first on just 1 of 10. It gave 6 complete answers, 1 partial answer, 1 case with insufficient evidence, and 2 errors. Moving the highest-ranked search results ahead of the opening passage kept evidence coverage at 7 of 10 and raised first-place hits to 4 of 10. Complete answers rose to **7 of 10**. For example, the two-paper comparison that previously hit an output limit now included the requested facts, though it added an incorrect detail about how skills were labeled. [Baseline review](README.md) · [Detailed ranking results](EXPERIMENTS.md)

I also tried the larger Gemma model. The 12B model gave **6 complete answers** with either evidence order. Moving ranked passages first helped its answer about fallacies and caused it to name the wrong main score for the humor search task. I used 4B for the remaining changes. [Model comparison](EXPERIMENTS.md#experiment-2--stock-versus-ranked-evidence-first-with-gemma-3-12b)

### 2. Change which passages make the shortlist

The six-passage, ranked-first version is the reference for the search tests below. “Labeled evidence found” counts questions, so a two-paper question only passes if both papers are represented by an acceptable page. A *candidate* is a passage the search considers before making the final shortlist. I tested larger shortlists and wider searches to see whether the relevant pages were being cut off. I also changed the ranking rules to test whether stronger word or meaning matches would help. The last three rows start with 40 candidates per search method and change one more setting.

| Change | Labeled evidence found | Labeled page first |
|---|---:|---:|
| Reference with 6 passages | 7/10 | 4/10 |
| Keep 8 passages | 7/10 | 4/10 |
| Keep 10 passages | 9/10 | 4/10 |
| Give similarity in meaning 75% of the weight, up from 50% | 8/10 | 4/10 |
| Give keyword matches 75% of the weight, up from 50% | 7/10 | 6/10 |
| Give higher positions more influence when merging the lists (rank-combining constant from 60 to 10) | 6/10 | 4/10 |
| Consider up to 40 candidates per search method, up from 20 | 8/10 | 4/10 |
| Keep at most one passage from each PDF page | 7/10 | 4/10 |
| Consider 40 candidates and favor matches in meaning | 8/10 | 4/10 |
| Consider 40 candidates and favor keyword matches | 7/10 | 6/10 |
| Consider 40 candidates and keep 10 passages | 8/10 | 4/10 |

The 40-candidate search uncovered a page that explained how the JOKER team chose pun translations for manual review. The ten-passage search uncovered the BirdCLEF clip count and the SimpleText overview, both at passage 10. The original text limit dropped those two passages before the model could use them. [Full search results](EXPERIMENTS.md#experiment-3--retrieval-settings)

### 3. Give the answer model the right amount of evidence

I first tried giving every question more room for excerpts. That backfired. The model missed more requested details and ran into multiple limits on the length of its replies. For example, the BirdCLEF citation check used all 300 of its allowed *tokens*, or small units of text, before finishing. I also fixed where the system looked for counts. The starter treated the JOKER question about pun translations as a question about the catalog. It produced a topic label that the catalog did not recognize, so the paper search never ran.

I first tried each idea separately, then combined them. The ranked-first reference gave 7 complete answers with 1 error. Two machines produced different answers from the same evidence, so the same-machine comparison below gives the clearest view of what the selective expansion changed.

| What I tried with 4B | Complete answers | Errors |
|---|---:|---:|
| Search the named paper for a count inside it. The JOKER error became an insufficient-evidence response. | 7/10 | 0 |
| Ask the model to answer each part of a question explicitly | 7/10 | 2 |
| Show the citation checker every excerpt and ask it to check for missing facts | 7/10 | 2 |
| Retrieve 10 passages with the original 12,000-byte limit on evidence text and its labels | 7/10 | 1 |
| Increase that limit to 21,000 bytes for every question | 4/10 | 3 |
| Keep six passages, consider 40 candidates, and send within-paper count questions to that paper | 6/10 | 0 |
| Use 40 candidates for named papers, keep ten passages, and allow 21,000 bytes. Search alone found the labeled evidence for all ten questions. | 5/10 | 2 |
| Allow the citation checker up to 600 tokens in the ten-passage, 21,000-byte version | 7/10 | 1 |
| Use ten passages and the larger evidence allowance only for count questions. Consider 40 candidates when the count names a paper. Keep the 600-token review allowance. | 8/10 | 1 |
| Add an instruction to cite the passage that states an exact count | **9/10** | **0** |
| Instead of the exact-count citation instruction, limit the checker’s explanation to 160 characters when it has more than six passages | 9/10 | 0 |

The 8-of-10 selective expansion and the ranked-first reference ran on the same node. The JOKER answer improved, BirdCLEF went from partial to an output-limit error, and the other eight answers were identical. The direct citation instruction and the shorter review each achieved 9 complete answers in separate runs. I kept the direct citation version as the leading candidate because it cited the correct JOKER page, while the shorter-review version cited a page that lacks the requested count and selection rule. [Full answer results and per-case observations](EXPERIMENTS.md#experiment-4--end-to-end-answer-checks-with-gemma-3-4b)

### 4. Check whether opening passages still matter

Many starter questions can be answered from paper introductions. With ranked evidence first, the starter set's labeled-page coverage fell from **12 of 12** to **5 of 12**. I tested reserving space for openings while still letting stronger passages appear ahead of them.

| What I kept | Labeled evidence on our questions | Labeled evidence on starter questions |
|---|---:|---:|
| Selective count version, before reserving opening passages | 9/10 | 5/12 |
| Reserve openings for named papers only | 9/10 | 10/12 |
| Reserve openings for all searches | 8/10 | 12/12 |
| Reserve openings for all searches and give count questions an extra slot | 9/10 | 12/12 |

The extra slot kept the BirdCLEF page and recovered all the labeled starter pages. Its answers told a different story. It gave only **5 complete answers on our ten questions**, including an insufficient-evidence response for JOKER and a BirdCLEF output-limit error. On the starter set, the automatic checker accepted 11 of 12 paper answers from the ranked-first reference, 10 of 12 from the leading count version, and 11 of 12 from the extra-slot version. All three passed the four catalog questions and the four cases with insufficient evidence. [Opening passage experiments and starter checks](EXPERIMENTS.md#experiment-5--preserving-opening-passages)

## What I would keep

I would keep **Gemma 3 4B** with the strongest search results first. For most questions, it keeps up to six passages within the original text budget. For count questions, it allows up to ten passages and 21,000 bytes of evidence. For a count in a named paper, each search method can consider up to 40 passages from that paper. The citation checker can use up to 600 tokens, and the answer instructions ask for a citation to the passage that states the count.

The selected run gave the right count and selection rule for the JOKER translations and cited the page that supports them. Its BirdCLEF answer gave the right number but cited excerpts that leave it out. The one incomplete answer gave the right score for the fallacy task and omitted which arguments were scored.

The ten questions guided the tuning. The separate starter questions favored paper introductions, so both sets are useful in judging the tradeoff. A fresh set with both kinds of question would show whether the gains carry over.

The saved record includes settings and scores for 23 new configurations and one repeated reference, plus the raw report locations and the patch that recreates the leading version. [Experiment log](EXPERIMENTS.md) · [Results and saved file locations](tuning-results.json) · [Patch for the leading version](selective-counts.patch)
