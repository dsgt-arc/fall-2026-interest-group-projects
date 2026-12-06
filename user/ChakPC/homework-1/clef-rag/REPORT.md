# CLEF RAG homework report

## The task and result

The CLEF 2026 working notes are a collection of research papers describing tasks, methods, and results. The homework provides a tool that answers questions about those papers and cites the pages it used. Our job was to run it, find where it struggled, and improve it. [Homework instructions](../../../../homework_1/clef-rag/README.md)

I wrote ten questions with known answers and supporting PDF pages. The starter covered every requested fact on **6 of the 10 questions**. The strongest tested version covered every requested fact on **9 of 10**. It put the strongest search results first, searched more widely for counts in named papers, and gave count questions more evidence space.

The separate questions supplied with the homework exposed a tradeoff. The automatic checker accepted **10 of 12 paper answers** from the selected version, compared with **11 of 12** from the version that only changed passage order. The sections below explain what those checks mean, how each experiment led to the next, and the remaining weaknesses.

## How a question becomes an answer

The system uses *retrieval-augmented generation*, or RAG. It searches the papers for relevant passages and gives those passages to a language model that writes an answer. For example, when asked how many clips a bird-sound study evaluated, it should find the passage stating the count and use that passage to answer with a page citation.

**Prepare a searchable collection.** The tool extracts text from each PDF and cuts it into passages of up to 1,400 bytes. A byte measures stored text size. Neighboring passages share up to 250 bytes so that cutting the text is less likely to separate a fact from its explanation. Each passage keeps its paper ID and PDF page number. This run prepared **21,046 passages from 508 papers and one preface**.

A model called EmbeddingGemma turns each passage into a list of numbers, called an *embedding*, that helps represent its meaning. ChromaDB stores these passages and lists of numbers for reuse. A separate database, SQLite, holds the paper catalog, including titles, authors, and research topics. The tool can answer collection questions such as “How many papers are listed?” from that catalog.

**Search in two ways.** For a question about paper contents, the system runs both searches over the permitted papers.

| Search | How it finds matches | Example of what it can help with |
|---|---|---|
| **BM25, the word search** | Rewards words shared by the question and passage. A word gets more weight if it appears in fewer passages across the collection. Repetition gives diminishing rewards, and the score adjusts for passage length. | A distinctive name such as “JOKER” can help locate the right task. |
| **Meaning search** | Uses EmbeddingGemma to represent the question, then compares that representation with the passage embeddings. | A passage using “manually reviewed” may help answer a question using “annotated by hand.” |

Each search returns up to **20 candidate passages**. A *candidate* is a possible piece of evidence before the final selection.

**Combine the results and choose a shortlist.** The tool gives each passage credit for its position in each search list, then adds those credits. This is called *reciprocal rank fusion*. Both searches receive equal weight in the starter. A passage near the top of both lists usually does well. Duplicate passages are merged.

The precise rule is `0.5 / (60 + word-search position) + 0.5 / (60 + meaning-search position)`. A missing entry contributes zero for that search. The number 60 controls how strongly the top positions stand out. For questions naming several papers, the tool ranks within each paper and alternates among the papers' results.

The starter keeps up to **six passages**, skipping duplicates and passages that substantially overlap previously selected text on the same PDF page. Six is a setting chosen in the starter. We tested other values later in this report.

The starter also gives priority to an *opening passage*. This is the first indexed passage in a paper, often containing the title, abstract, or start of the introduction. For a question naming papers, it puts their openings first. Otherwise, it uses the opening of the paper with the highest-ranked search result. An opening consumes a slot in the six-passage shortlist.

**Fit the evidence into its text allowance.** The starter starts with 12,000 bytes and subtracts the question's size. It then considers the shortlisted passages in order, measuring each passage together with its stored metadata. It includes the whole record if it fits, subtracts its size, and skips it if it is too large. A later, smaller passage can still fit.

For example, with 2,000 bytes left, a 2,300-byte record is skipped and a later 1,500-byte record can be included. This can leave fewer than six passages for the model. The system's instructions and prompt formatting add text beyond this evidence allowance. [Search and shortlist code](../../../../homework_1/clef-rag/src/clef_rag/retrieve.py) · [Evidence allowance code](../../../../homework_1/clef-rag/src/clef_rag/answer.py)

**Write and check the answer.** The answer-writing model is Gemma 3. The 4B and 12B versions I tested have roughly four and twelve billion learned values. The system calls it to check whether the evidence is sufficient, write an answer with citations, and check whether the cited passages support its claims. It can try one correction or respond that it has insufficient evidence. [Starter system overview](../../../../homework_1/clef-rag/README.md)

## How I judged the system

**Write down what a successful answer needs before testing.** For each of our ten questions, I saved the expected facts and the PDF pages that support them. One question asks for the number and duration of clips in BirdCLEF, a bird-sound study. Page 5 of paper317 gives both facts, **7,200 clips of five seconds each**. An answer giving only the duration is incomplete.

Nine questions need evidence past page one. One asks for facts from two papers. I kept the questions, paper collection, and EmbeddingGemma fixed across comparisons so a changed setting could be assessed against the same task. [Original questions and expected answers](questions-original.json)

**Check the search, the answer, and its citations.** Each tells us about a different step in the system.

| Check | What counts as success | What the number tells us |
|---|---|---|
| **Evidence found** | The shortlist contains at least one labeled supporting page for every required paper. A two-paper question needs evidence from both. | Whether the search put the expected pages within reach. |
| **Supporting page ranked first** | The first shortlisted result is a labeled supporting page. | Whether useful evidence gets priority. |
| **Complete answer** | Manual review finds every requested fact in the answer. | Whether the question was fully addressed. I also recorded inaccurate extra claims. |
| **Citation accepted** | The system's own checker accepts the answer as supported by the cited text. | Whether that automatic check passed. Manual review can still find problems. |

For the manual review, I recorded four outcomes. A **complete** answer covered every requested fact. A **partial** answer left something out or gave an incorrect requested fact. An **insufficient-evidence response** withheld an answer. An **execution error** meant a processing step failed, for example by reaching its reply-length limit before producing the required output.

These scores can disagree. The starter answered a SimpleText question using another paper despite missing the page in our answer key. Conversely, a citation checker can accept a correctly cited statement that answers only part of a question. That is why the final decision uses both the measurements and the individual answers.

**Check another set of questions too.** I also used the starter's 20 questions. Twelve ask about paper contents, four have exact catalog answers, and four should receive an insufficient-evidence response. They help show whether changes that help our later-page questions harm the starter's examples. Our ten questions guided the tuning, so a fresh question set would be needed to estimate performance beyond these experiments. [Starter evaluation guide](../../../../homework_1/clef-rag/eval/README.md)

## What changed, and what happened

### 1. Put the strongest search results first

**The problem was the opening passage's guaranteed priority.** The starter returned a page-one passage first for all ten of our questions. Only one matched a labeled supporting page, even though nine questions needed later pages. I tested whether giving priority to the search ranking would place the needed evidence earlier.

**Change the order while keeping six slots.** I made the code consider the combined search results before adding openings. This also changes which passages can fit in the shortlist. An opening that ranks too low may receive no slot.

| Result on our ten questions, using Gemma 3 4B | Original starter | Strongest search results first |
|---|---:|---:|
| Questions with labeled evidence found | 7/10 | 7/10 |
| Questions with a labeled page first | 1/10 | 4/10 |
| Complete answers | 6/10 | 7/10 |
| Partial answers | 1 | 2 |
| Insufficient-evidence responses | 1 | 0 |
| Execution errors | 2 | 1 |

The same three questions still missed their labeled evidence. The improvement was in where the evidence appeared and how the model used it. The two-paper comparison had previously failed at an output limit. It now covered the requested facts from both papers, although it added an incorrect detail about how skills were labeled. I kept this passage order as the starting point for later experiments. [Baseline review](README.md) · [Detailed results](EXPERIMENTS.md#experiment-1--ranked-evidence-first-with-gemma-3-4b)

**Also check whether a larger answer model helps.** I ran Gemma 3 12B with both passage orders, keeping the questions, indexed collection, meaning-search model, and other starter settings fixed.

| Complete answers out of ten | Original passage order | Strongest search results first |
|---|---:|---:|
| Gemma 3 4B | 6 | 7 |
| Gemma 3 12B | 6 | 6 |

With the larger model, changing the order fixed one missing fact in the fallacy answer but introduced the wrong main ranking score in the humor-search answer. Other answers still left out requested facts. The paired 12B run took **42 minutes 48 seconds** on a CPU node. These results gave me no measured reason to switch to 12B for the remaining tests, so I continued with 4B. [Model comparison](EXPERIMENTS.md#experiment-2--stock-versus-ranked-evidence-first-with-gemma-3-12b)

### 2. Find the pages the search was still missing

The new passage order helped, but only seven questions had their labeled evidence in the shortlist. I next changed the search settings to see where the missing pages were being lost. These tests measured the returned passages before answer writing.

**Try a longer shortlist.** A useful passage might rank seventh or tenth and therefore be excluded by a six-passage limit. I increased only the number of slots.

| Maximum passages kept | Questions with labeled evidence found | Questions with a labeled page first |
|---|---:|---:|
| 6, our starting point | 7/10 | 4/10 |
| 8 | 7/10 | 4/10 |
| 10 | 9/10 | 4/10 |

The BirdCLEF clip count and the SimpleText overview appeared at position ten. This showed that a longer shortlist could recover useful pages. The separate text allowance still determined whether those passages actually reached Gemma, which section 3 investigates.

**Try a wider search before choosing the shortlist.** Increasing each search's candidate list from 20 to 40 lets the merging step consider passages that previously fell below the cutoff. Keeping the final shortlist at six, this raised evidence coverage from **7/10 to 8/10**. It found the JOKER passage explaining how translations were selected for manual review, at position six.

**Try giving one search more influence.** Exact names might favor BM25, while different wording might favor meaning search. I tested both possibilities. I also tested whether stronger emphasis on the top ranks, or less repeated material from a page, would help. Each row below changes one setting from the six-passage, 20-candidate starting point.

| Change to that starting point | Questions with labeled evidence found | Questions with a labeled page first |
|---|---:|---:|
| Give meaning search 75% of the weight and word search 25% | 8/10 | 4/10 |
| Give word search 75% of the weight and meaning search 25% | 7/10 | 6/10 |
| Lower the rank-combining constant from 60 to 10, emphasizing the first few ranks more | 6/10 | 4/10 |
| Keep at most one passage from each PDF page | 7/10 | 4/10 |

Extra meaning-search weight recovered another supporting page. Extra word-search weight put useful pages first more often, but found evidence for the same number of questions overall. Lowering the constant lost coverage, and the one-passage-per-page rule gave no measured gain on these checks.

**Check whether the promising settings work together.** These three tests all start with 40 candidates per search method, then add one further change.

| Setup with 40 candidates per search method | Questions with labeled evidence found | Questions with a labeled page first |
|---|---:|---:|
| Six passages, equal search weights | 8/10 | 4/10 |
| Six passages, 75% meaning-search weight | 8/10 | 4/10 |
| Six passages, 75% word-search weight | 7/10 | 6/10 |
| Ten passages, equal search weights | 8/10 | 4/10 |

Combining more candidates with ten slots found evidence for eight questions, compared with nine when only the shortlist grew. More candidates can change the merged ranking and displace an earlier result. These tests showed where particular facts were being lost. I next checked whether recovering those pages translated into better answers. [Full search results](EXPERIMENTS.md#experiment-3--retrieval-settings)

### 3. Help Gemma use the evidence it receives

Section 2 checked whether search could find the right pages. The next question was whether Gemma could turn those pages into a complete, properly cited answer. I kept using the 4B model. The starting point was the version that put the strongest search results first, which gave **7 complete answers out of 10**, with one execution error.

**First, make count questions search in the right place.** Our JOKER question asked how many translations the organizers reviewed. The starter mistook this for a question about the paper catalog, like “How many papers are there?” It returned an invalid topic label and failed before searching the paper.

I changed the decision so a question asking for a count inside a named paper could search that paper. This removed the JOKER error, but the answer became “insufficient evidence.” The complete-answer count stayed at **7/10**. Fixing where the system searched gave it a chance to answer. It still needed the passage containing the number and selection rule.

**Next, let more evidence reach Gemma.** Section 2 had shown that useful passages sometimes appeared tenth in the search results. Increasing the shortlist to ten could find them, but the 12,000-byte limit could still drop them before Gemma saw them. I therefore tested the larger shortlist with a larger text allowance.

| Evidence allowance | Complete answers on our ten questions | Execution errors |
|---|---:|---:|
| Starting point, six passages and 12,000 bytes | 7/10 | 1 |
| Ten passages, still 12,000 bytes | 7/10 | 1 |
| Ten passages and 21,000 bytes for every question | 4/10 | 3 |

The larger allowance made the results worse in that run. Some answers left out requested facts, and some checking steps stopped before finishing their replies.

There are two different kinds of limit here. The **evidence allowance** controls the text sent into Gemma. An **output limit** controls how much Gemma may write back. Output is counted in *tokens*, which are small pieces of text. Giving Gemma more to read can lead it to write a longer check. In the BirdCLEF case, the citation checker reached its 300-token limit. In a SimpleText case, the earlier check for sufficient evidence reached its separate 200-token limit. The supplied evidence fit the model's input capacity in these cases.

**Then, give the citation checker more room to finish.** Keeping ten passages and 21,000 bytes, I increased the citation checker's output allowance from 300 to 600 tokens. Complete answers recovered from **4/10 to 7/10**, and errors fell from three to one. This still gave no gain over our starting point, so I changed when the extra evidence was used.

**Use the larger allowance only for count questions.** Counts were the clearest cases where a lower-ranked passage held a specific missing fact. I combined the earlier changes into this rule.

| Setting | Most questions | Questions asking for a count |
|---|---|---|
| Maximum passages kept | 6 | 10 |
| Evidence text allowance, before subtracting the question length | 12,000 bytes | 21,000 bytes when more than six passages are returned |
| Candidates considered by each search method | 20 | 40 if the count names a paper, otherwise 20 |
| Where a count inside a named paper is answered | — | Search that paper |
| Citation checker's output allowance | 600 tokens | 600 tokens |

This version gave **8 complete answers out of 10**, with one error. I compared it with the starting version on the same machine. The JOKER question became complete. BirdCLEF changed from a partial answer to a citation-check output-limit error, even with the larger allowance. The other eight answers were identical. Across the ten questions, the summed processing time increased from about **13 minutes to 17 minutes**.

**Finally, ask for the exact number's supporting passage.** I added an instruction telling the answer writer to cite the passage that explicitly states a requested count. This version reached **9 complete answers out of 10**, with **zero execution errors**. It cited the correct JOKER page. BirdCLEF's answer gave the correct count, although its cited excerpts still omitted the exact total. The remaining partial answer concerned the fallacy task and left out which arguments were scored.

I kept this version as the leading candidate. Its result came from a separate run. We observed different answers from identical evidence on different machines, so the one-answer gain from the citation instruction needs that qualification.

I also tested the following alternatives. Each row states the setup it used, so these are separate comparisons rather than steps that all build on the previous row.

| Alternative | Complete answers | Execution errors |
|---|---:|---:|
| Starting version plus an instruction to answer every part of the question | 7/10 | 2 |
| Starting version with every excerpt shown to the citation checker and an instruction to check for missing facts | 7/10 | 2 |
| Starting version with 40 candidates per search method and the named-paper count fix, still keeping six passages | 6/10 | 0 |
| Ten passages and 21,000 bytes for every question, plus 40 candidates for named papers and the count fix | 5/10 | 2 |
| Selective count expansion with the checker's explanation capped at 160 characters, in place of the exact-count citation instruction | 9/10 | 0 |

The last alternative also covered nine answers, but its JOKER citation pointed to a page missing the requested count and selection rule. That favored keeping the exact-count citation version. [Full answer results and per-question observations](EXPERIMENTS.md#experiment-4--end-to-end-answer-checks-with-gemma-3-4b)

### 4. Check whether the changes still help the starter's questions

Our questions mostly need facts from later pages. Many of the starter's questions can be answered near the beginning of a paper. I checked both sets because an improvement for one type of question might make another type harder.

The starter set contains **12 questions about paper contents**, four catalog questions, and four questions that should receive an insufficient-evidence response. The tables below use the 12 paper questions when measuring evidence coverage or citation acceptance.

**The problem with removing guaranteed opening slots.** In the original starter, the first indexed passage of a paper was guaranteed space near the beginning of the evidence list. Moving search-ranked passages ahead of it meant it could fall outside the shortlist entirely. On the starter's 12 paper questions, the number that retrieved the labeled pages fell from **12/12 to 5/12**.

**Try guaranteeing the opening a slot again.** I started from the best count version in section 3 and reserved space for opening passages. A highly ranked opening kept its position. Otherwise, the code left a slot for it while choosing the other passages. For a single named paper with a six-passage limit, that could mean five search-ranked passages plus its opening.

| Opening-passage rule | Our questions with labeled evidence found | Starter paper questions with labeled evidence found |
|---|---:|---:|
| Best count version from section 3, with no guaranteed opening slot | 9/10 | 5/12 |
| Guarantee openings when the question names a paper | 9/10 | 10/12 |
| Also guarantee an opening for searches that name no paper | 8/10 | 12/12 |

Guaranteeing openings everywhere recovered all the starter's labeled pages. But an opening used a slot that could have held a later passage. In our BirdCLEF question, it displaced the passage containing the clip count. Our evidence coverage therefore fell from nine questions to eight.

**Try an extra slot so the opening can fit too.** For count questions, I allowed an additional slot per reserved opening. This recovered **9/10** evidence coverage on our questions and kept **12/12** on the starter paper questions.

I then ran the answer-writing steps. Despite those search results, this version gave only **5 complete answers out of 10** on our questions, compared with nine for the selected version from section 3. It withheld the JOKER answer and hit a citation-check output limit on BirdCLEF. Extra evidence had again changed how Gemma answered and checked its answers.

**Compare the actual starter answers as well.** The automatic citation checker judged these numbers of paper answers supported by their citations.

| Version | Accepted paper answers out of 12 | Exact catalog answers out of 4 | Correct insufficient-evidence responses out of 4 |
|---|---:|---:|---:|
| Only put stronger search results first | 11/12 | 4/4 | 4/4 |
| Best count version from section 3 | 10/12 | 4/4 | 4/4 |
| Count version with guaranteed openings and extra opening slots | 11/12 | 4/4 | 4/4 |

The first two ran on the same machine. The difference was MultiClinSum-2. The simpler version answered its question, while the count version said it had insufficient evidence. This is the one fewer accepted paper answer mentioned at the start of the report.

Automatic acceptance also missed some factual problems. For example, the first two versions both answered a keyword-refinement question with 500 when the expected number was 24. That is why I also checked facts manually on our original questions. I kept the section 3 version for its stronger complete-answer result on those questions and recorded the starter-set tradeoff. [Opening-passage experiments and starter answer checks](EXPERIMENTS.md#experiment-5--preserving-opening-passages)

## What I would keep and why

I selected the **Gemma 3 4B version with selective expansion for count questions and the exact-count citation instruction**. It gave the strongest complete-answer result on our ten original questions. The settings below describe that version.

| Control | Selected behavior | Reason for keeping it |
|---|---|---|
| Passage order | Strongest search results first | Improved complete answers from six to seven in the initial comparison. |
| Word versus meaning search | Equal weights, rank-combining constant 60 | The weighting trials showed tradeoffs across the search checks. The leading full-answer configuration retained these starting settings. |
| Most questions | Up to six passages with the 12,000-byte allowance | More evidence for every question weakened the measured answer results. |
| Count questions | Up to ten passages, with the 21,000-byte allowance when more than six are returned | Helped expose lower-ranked passages containing specific counts. |
| A count inside a named paper | Search that paper and consider up to 40 candidates per search method | Corrected the catalog-routing failure and widened the search for the missing fact. |
| Citation review | Up to 600 reply tokens | Let more of the longer checks finish. |
| Count-answer instruction | Cite the passage explicitly stating the total | The selected run covered nine questions and used the correct JOKER citation. |
| Opening passages | Rely on their search rank, with no guaranteed slot | The extra-opening version recovered more labeled pages but gave only five complete answers on our questions. |

**What the selected run achieved.** It covered all requested facts on **9/10 questions**, compared with **6/10 for the starter**. It correctly gave the **948 JOKER translations**, explained how they were selected, and cited the supporting page. It had zero execution errors in that run.

**What still needs attention.** BirdCLEF's answer gave the right total of 7,200 five-second clips, but its citations pointed to excerpts that omitted the total. The fallacy answer named the right score and left out which arguments were scored. Some otherwise complete answers also included inaccurate extra claims, recorded in the manual reviews. Covering the requested facts is one part of answer quality.

On the starter paper questions, the automatic checker accepted 10/12 answers from the selected version, compared with 11/12 from changing passage order alone. Both versions passed all four catalog checks and all four expected insufficient-evidence checks. These results show why I retained the simpler version as a comparison point.

The ten original questions helped choose the settings. The next evaluation would use fresh questions, including both opening-page facts and facts deeper in the papers, with the settings fixed in advance. That would help establish how far the gains carry beyond the questions used for tuning.

## Where to find the supporting work

This report explains the decisions and results. The experiment log records the comparisons in more detail. The results index holds settings, scores, and raw-report locations for **23 new configurations and one repeated reference**. The patch recreates the selected version from the starter. [Experiment log](EXPERIMENTS.md) · [Results index](tuning-results.json) · [Patch for the selected version](selective-counts.patch)
