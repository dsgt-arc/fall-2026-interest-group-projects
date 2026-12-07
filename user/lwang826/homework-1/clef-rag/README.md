# HW1 Part 2: CLEF RAG

## Summary

In this assignment, I investigated whether increasing the number of distinct retrieved papers could improve retrieval for questions that require evidence from multiple publications. I modified the original passage selection strategy and evaluated it using a five-question pilot and an expanded benchmark of 20 biomedical questions.

The main results were:

- The average number of distinct retrieved papers increased from 1.90 to 2.85.
- Paper recall increased from 89.2% to 96.7%, although only three questions improved (sign test $p=0.25$).
- Annotated page Recall@6 remained unchanged at 0.675.
- Paper precision decreased from 0.917 to 0.704, largely due to the increased number of retrieved papers relative to the fixed gold set.
- The modified retrieval strategy did not show a clear improvement in answer generation.

Overall, the results partly matched my expectations, but the original system already achieved relatively high paper recall, leaving limited room for improvement.

## 1. Research Question and Setup

### Research Question

When I studied the original retrieval implementation, I wondered whether multiple passages from the same highly ranked paper could occupy too much of the retrieved context. This might limit the evidence available for questions that require comparing or combining information from several publications.

I wanted to test whether modifying the passage selection process alone could improve retrieval without changing the embedding model or training a new reranker. I expected that reducing the concentration of passages from individual papers would help retrieve evidence from more publications.

I chose biomedical questions because I am familiar with this area and could better understand the source papers, annotate evidence, and examine the generated answers. However, the proposed retrieval strategy is not specific to biomedical questions.

### Experimental Setup

| Parameter | Configuration |
|---|---|
| Computing platform | Georgia Tech PACE ICE |
| GPU | NVIDIA Tesla V100, 16 GB |
| Embedding model | EmbeddingGemma 300M |
| Generation model | Gemma 3 4B |
| Ollama version | 0.40.21 |
| Vector database | Chroma |
| Maximum retrieved passages | 6 |
| Temperature | 0.1 |
| Random seed | 42 |
| Default generation token limit | 900 |

The index contained 512 catalog entries and 21,046 document chunks. I used the same index and models for both retrieval strategies.

## 2. Retrieval Strategy

### Original Hybrid Retrieval

The original system combines semantic retrieval and BM25 using Reciprocal Rank Fusion (RRF):

$$
S(d)=\sum_{i=1}^{2}\frac{w_i}{c+r_i(d)}
$$

Here, $r_i(d)$ represents the rank of passage $d$ in retriever $i$, $w_i$ is the weight of the retriever, and $c$ is the RRF constant. The original implementation uses equal weights of 0.5 and an RRF constant of 60.

### My Modification

I kept the original embedding model, BM25 retrieval, and RRF ranking, but modified the final passage selection process:

1. Identify potentially comparative questions using `compare`, `contrast`, `differ`, `differences`, `across`, and `versus`.
2. For identified questions without explicit paper IDs, initially select no more than two passages from each paper.
3. If fewer than six passages can be selected, relax this constraint.

Other questions continue to use the original selection strategy.

I chose two passages per paper because I wanted to retain multiple pieces of evidence from relevant publications while leaving room for other papers. The keyword trigger was a simple way to identify questions that might benefit from diversification rather than applying the modification to every question. Neither setting was optimized.

## 3. Evaluation Metrics

I used the following metrics to compare the two retrieval strategies.

| Metric | Definition |
|---|---|
| Document diversity | Number of distinct retrieved papers |
| Paper precision | Fraction of distinct retrieved papers belonging to the gold set |
| Paper recall | Fraction of gold papers retrieved |
| Annotated page recall | Fraction of annotated gold pages retrieved |
| Precision, Hit Rate, MRR, MAP, nDCG | Page-level retrieval and ranking metrics |
| Support rate | Answers marked supported divided by all attempted questions, including abstentions and errors |

Let $\mathcal{R}$ represent the set of distinct retrieved papers and $\mathcal{G}$ represent the set of gold papers.

$$
P_{paper}=\frac{|\mathcal{R}\cap\mathcal{G}|}{|\mathcal{R}|}
$$

$$
R_{paper}=\frac{|\mathcal{R}\cap\mathcal{G}|}{|\mathcal{G}|}
$$

Paper-level metrics and document diversity were calculated using a maximum of six retrieved passages per question and averaged across questions.

The original RAG pipeline checks evidence sufficiency, generates structured claims, and verifies their citations. An answer is marked supported after passing automated verification. However, this does not necessarily mean that the answer is completely correct or complete. Similarly, abstention may be appropriate when there is insufficient evidence.

I initially focused on annotated page Recall@6. After examining the page-level results, I added paper-level metrics, precision-ceiling analysis, bootstrap intervals, and sign tests to better understand the differences between the two strategies. These additional analyses are exploratory.

## 4. Pilot Experiment

I first evaluated the original system using the provided benchmark, which achieved 100% annotated page Recall@6 across the 12 scored questions.

However, nine questions provided explicit paper IDs, which disable my diversification strategy. All gold annotations also pointed to page 1 of the corresponding publications. Therefore, the original benchmark was not particularly suitable for testing my idea.

I constructed a five-question pilot instead, including three cross-paper synthesis questions and two focused controls without explicit paper IDs.

| Metric | Baseline | Diversified |
|---|---|---|
| Mean distinct papers | 2.20 | 3.20 |
| Paper Precision@6 | 0.6500 | 0.4500 |
| Paper Recall@6 | 0.7667 | 0.8667 |
| Annotated Page Recall@6 | 0.5667 | 0.7667 |
| MAP@6 | 0.5667 | 0.6367 |
| nDCG@6 | 0.6165 | 0.7167 |

The initial recall results looked encouraging, although paper precision decreased. Since the benchmark contained only five questions that I designed specifically to explore this idea, I could not draw a reliable conclusion from these results.

I therefore decided to construct a larger benchmark to see whether these observations would hold across more questions. The decrease in paper precision is also related to the precision ceiling discussed in Section 5.

## 5. Expanded Experiment

### Benchmark

I constructed 20 additional questions from the source publications, covering five biomedical research topics and 22 distinct papers. The questions and annotated evidence pages were established before the expanded evaluation.

| Research topic | Synthesis | Focused |
|---|---|---|
| Biomedical retrieval and question answering | 3 | 1 |
| Biomedical relation extraction | 3 | 1 |
| Clinical summarization | 3 | 1 |
| Clinical diagnostic coding | 3 | 1 |
| Gut-brain information extraction | 3 | 1 |
| **Total** | **15** | **5** |

Four synthesis questions did not contain comparative keywords, while one focused question did. These questions also allowed me to examine the limitations of the keyword-based approach.

I performed both retrieval-only and full RAG evaluations for each strategy. The four evaluations took 11 minutes and 43 seconds on the V100 GPU.

### Retrieval Results

| Metric | Baseline | Diversified |
|---|---|---|
| **Document diversity** | | |
| Mean distinct papers | 1.9000 | 2.8500 |
| **Paper-level metrics** | | |
| Precision@6 | 0.9167 | 0.7042 |
| Recall@6 | 0.8917 | 0.9667 |
| **Page-level metrics** | | |
| Precision@6 | 0.2083 | 0.2083 |
| Recall@6 | 0.6750 | 0.6750 |
| Hit Rate@6 | 0.8500 | 0.8000 |
| **Ranking metrics** | | |
| MRR@6 | 0.7683 | 0.7600 |
| MAP@6 | 0.5475 | 0.5750 |
| nDCG@6 | 0.6335 | 0.6452 |

Page-level Precision@6 and Recall@6 remained unchanged, while ranking metrics showed small changes in both directions.

Paper recall increased from approximately 89.2% to 96.7%. However, the baseline already performed relatively well, leaving only 10.8 percentage points of possible improvement. The observed increase of 7.5 percentage points came from only three questions.

I also compared annotated page recall at different retrieval cutoffs.

| Metric | Baseline | Diversified |
|---|---|---|
| Annotated Page Recall@1 | 0.4250 | 0.4250 |
| Annotated Page Recall@3 | 0.4917 | 0.5667 |
| Annotated Page Recall@6 | 0.6750 | 0.6750 |

Although the diversified system retrieved more annotated evidence within the first three passages, this improvement did not extend to the complete set of six passages.

### Understanding the Decrease in Paper Precision

Initially, I was concerned about the decrease in paper precision from 0.9167 to 0.7042. However, retrieving more papers than there are gold papers can reduce precision even when all gold papers are retrieved.

For each question, the maximum achievable paper precision is:

$$
P_{\max}=\frac{\min(|\mathcal{G}|,|\mathcal{R}|)}{|\mathcal{R}|}
$$

The benchmark contained five questions with one gold paper, eleven with two, and four with three.

| Metric | Baseline | Diversified |
|---|---|---|
| Observed paper precision | 0.9167 | 0.7042 |
| Mean precision ceiling | 0.9333 | 0.7208 |
| Gap from ceiling | 0.0167 | 0.0167 |

Interestingly, both observed precision and the precision ceiling decreased by approximately 0.2125. The two strategies also remained approximately the same distance from their respective ceilings.

This helped me understand that the decrease in paper precision was largely related to retrieving more publications relative to the fixed gold set. It does not necessarily mean that the additional publications were irrelevant, although I did not independently examine their usefulness.

### Statistical Analysis

To better understand the variability of the experimental results, I calculated 95% percentile bootstrap confidence intervals using 10,000 paired question-level resamples and a random seed of 42.

| Metric | Difference | 95% CI |
|---|---|---|
| Distinct papers | +0.9500 | [0.5500, 1.3500] |
| Paper Recall@6 | +0.0750 | [0.0000, 0.1500] |
| Paper Precision@6 | -0.2125 | [-0.3042, -0.1250] |
| Page Recall@3 | +0.0750 | [0.0000, 0.1500] |
| Page Recall@6 | 0.0000 | [-0.1000, 0.1000] |
| MAP@6 | +0.0275 | [-0.0158, 0.0750] |
| nDCG@6 | +0.0117 | [-0.0373, 0.0612] |

Only the confidence intervals for document diversity and raw paper precision excluded zero.

Since relatively few questions showed changes in recall, I also performed two-sided exact paired sign tests, excluding tied observations.

| Metric | Improved | Unchanged | Worsened | p-value |
|---|---|---|---|---|
| Paper Recall@6 | 3 | 17 | 0 | 0.25 |
| Page Recall@3 | 3 | 17 | 0 | 0.25 |
| Page Recall@6 | 2 | 16 | 2 | 1.00 |

The statistical results were not strong enough to conclude that diversification improved recall. The small number of changed questions limits statistical power and the reliability of the bootstrap intervals. I also examined seven bootstrap metrics without multiple-comparison adjustment, so I treated these analyses as exploratory.

## 6. Question-Level Analysis

I wanted to understand which types of questions benefited from the modified retrieval strategy.

| Question group | n | Baseline papers | Diversified papers | Page Recall@6 |
|---|---|---|---|---|
| All questions | 20 | 1.90 | 2.85 | 0.6750 → 0.6750 |
| Synthesis | 15 | 2.07 | 3.20 | 0.6333 → 0.6333 |
| Focused controls | 5 | 1.40 | 1.80 | 0.8000 → 0.8000 |
| Activated | 12 | 1.83 | 3.42 | 0.6250 → 0.6250 |
| Not activated | 8 | 2.00 | 2.00 | 0.7500 → 0.7500 |
| Activated synthesis | 11 | 1.82 | 3.36 | 0.6818 → 0.6818 |

The modification successfully increased the number of distinct retrieved papers, which was what I expected from the passage limit. Document diversity increased by 50% overall and 86.4% among activated questions.

However, the keyword trigger identified only 11 of the 15 synthesis questions and also activated for one focused question, giving a classification accuracy of 75% on this benchmark.

I then examined the individual questions whose annotated page recall changed.

| Question | Baseline Recall@6 | Diversified Recall@6 |
|---|---|---|
| Expanded-03 | 1.0 | 0.5 |
| Expanded-09 | 0.5 | 1.0 |
| Expanded-11 | 0.5 | 0.0 |
| Expanded-18 | 0.5 | 1.0 |

For Expanded-09 and Expanded-18, diversification retrieved previously missing annotated evidence from Papers 47 and 39. However, for Expanded-03 and Expanded-11, it displaced annotated pages from Papers 37 and 28. Expanded-11 lost its only annotated page hit, accounting for the net decrease in Hit Rate@6.

The improvements and decreases canceled each other in the overall annotated page Recall@6.

These individual cases helped me understand both the advantages and limitations of my modification. Increasing the number of retrieved papers can introduce missing evidence, but it can also remove useful passages from papers that have already been retrieved.

## 7. Answer Generation

I also wanted to see whether changes in retrieval performance would affect the generated answers.

| Benchmark | Strategy | Marked supported | Abstentions | Output-limit errors |
|---|---|---|---|---|
| Pilot | Baseline | 5/5 | 0 | 0 |
| Pilot | Diversified | 2/5 | 3 | 0 |
| Expanded | Baseline | 19/20 | 1 | 0 |
| Expanded | Diversified | 17/20 | 0 | 3 |

Several pilot cases were particularly interesting:

- **Diversity-1:** Annotated page recall increased from 0.5 to 1.0, but the diversified system abstained.
- **Diversity-2:** The baseline answer was marked supported but largely omitted one of the two requested tasks. This suggests that the automated support check may not fully evaluate answer completeness.
- **Control-1:** The diversified system abstained even though annotated page recall remained unchanged.

In the expanded experiment, three questions encountered output-limit errors under diversified retrieval: Expanded-10, Expanded-14, and Expanded-17. For Expanded-17, the baseline system also abstained despite retrieving all annotated evidence pages.

The output-limit errors represent incomplete LLM responses rather than necessarily incorrect answers. I did not determine which processing stage reached its token limit.

The paired comparison of answer support outcomes showed two deteriorations, no improvements, and 18 ties, with an exact sign-test p-value of 0.50. All three output-limit errors occurred among the 12 activated questions. However, under uniform random placement, the probability of this happening is:

$$
\frac{\binom{12}{3}}{\binom{20}{3}}=0.193
$$

Given the small number of questions, I cannot determine whether diversification was responsible for these generation errors.

I kept the original token limits rather than changing them during the experiment so that the two retrieval strategies were evaluated under consistent conditions.

## 8. Limitations and Takeaways

There are several limitations to this experiment. I constructed relatively small benchmarks using biomedical questions, and most gold annotations referred to the first page of each publication. The annotations were not exhaustive, so publications outside the gold set may still contain useful information.

I also used one embedding model, one generation model, and one random seed without independently evaluating answer correctness. The keyword trigger and the passage limit were not optimized.

My main takeaways are:

- **Document diversity:** The modification successfully increased the number of distinct retrieved papers.
- **Paper recall:** Target publication coverage increased, but only three questions improved, and the statistical evidence was limited.
- **Annotated page recall and answer quality:** I did not observe clear improvements.

Before running the experiment, I expected that retrieving more distinct papers would improve cross-paper evidence coverage. The results only partly supported this expectation, particularly because the baseline already retrieved most gold papers.

What surprised me was that document diversity, annotated evidence coverage, and answer quality did not necessarily improve together. I initially thought that increasing document diversity would directly improve retrieval, but the individual results showed that a simple passage limit can both introduce and remove useful evidence.

Although the proposed strategy is not specific to biomedical questions, I have not tested its performance in other domains.

---

## Appendix: How to Run

### Prerequisites

Install the original CLEF RAG dependencies using `uv`, download and index the document corpus, and start Ollama with `embeddinggemma:300m` and `gemma3:4b` available.

### Comparative Evaluation

Run from this submission directory:

```bash
# Five-question pilot
bash run-comparison.sh custom

# Twenty-question expanded experiment
bash run-comparison.sh expanded

# Both experiments
bash run-comparison.sh all
```

The script creates temporary copies of the original implementation and replaces the retrieval module for the diversified variant. Results are saved in `results/`. Rerunning the evaluations may overwrite existing results.

### Statistical Analysis and Figures

```bash
uv run --no-project --with numpy python analyze_results.py

uv run --no-project --with matplotlib --with numpy python plot_results.py
```

The generated figures are available separately in the `figures/` directory.

### Submission Files

| File | Description |
|---|---|
| `retrieve.py` | Modified retrieval implementation |
| `questions-diversity.json` | Five-question pilot benchmark |
| `questions-expanded.json` | Twenty-question expanded benchmark |
| `run-comparison.sh` | Comparative evaluation script |
| `analyze_results.py` | Statistical and supplementary analyses |
| `plot_results.py` | Figure generation |
| `results/` | Experimental and statistical results |
| `figures/` | Generated figures |

The statistical analysis and plotting scripts were successfully executed. Statistical results, including precision ceilings and sign tests, are saved in `results/statistical-analysis.json`. The integrated evaluation script passed Bash syntax validation but was not rerun end to end.