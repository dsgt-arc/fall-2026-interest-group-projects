# Homework 2 text search report

## The task and result

Suppose you are given a scientific claim and want papers that help you check it. This homework compares six ways to put the most relevant papers near the top of a search result list. It uses SciFact, a collection of claims, paper titles and abstracts, and labels identifying which papers are relevant to each claim. An abstract is the short summary at the beginning of a research paper. [Homework instructions](../../../../homework_2/README.md) · [Starter notebook](../../../../homework_2/text_ir/teaching.ipynb)

I ran every cell of the supplied notebook. **EmbeddingGemma scored highest on all three search measures.** Within its first ten results, it recovered an average of **98.8% of each validation claim's labeled evidence**. BM25, a word-matching method, came second on all three measures. Training a small update for MiniLM improved it on every measure.

## How a claim becomes a list of papers

**Use the same collection for every method.** The search collection contains 5,183 papers, represented by their titles and abstracts. Every validation claim searches all 5,183 papers. The output is a ranked list of papers. The scores below measure how well the list retrieves labeled evidence.

**Represent the claim and papers.** Two methods count words. Four use models that turn text into lists of numbers called *embeddings*. The same model processes both the claim and the papers, allowing their representations to be compared.

For an embedding search, the notebook scales each list to have length one, then compares the lists by direction. This is *cosine similarity*. Lists pointing in similar directions get higher scores. A model that has learned useful text relationships can match “reduces the risk” with evidence phrased as “associated with lower incidence.” This is an illustration of the intended behavior.

**Rank the collection and check the first ten results.** Each method gives every paper a score for the claim, sorts the papers, and sends its top ten to the same evaluation code. A prepared collection can be reused across new claims. [Scoring and comparison code](../../../../homework_2/text_ir/evaluate.py)

## What the six methods change

The notebook compares the supplied methods in sequence. The main training comparison is MiniLM with its small update switched off and on. The other rows compare different ways to represent text.

**Start with word matching.** TF-IDF means *term frequency–inverse document frequency*. A word gets more weight when it occurs often in a paper and appears in relatively few papers across the collection. The notebook scales the lists of word scores before comparing them. BM25 also rewards shared and distinctive words, but repeated occurrences give progressively smaller rewards, and it explicitly adjusts for paper length.

For example, a rare scientific name shared by a claim and an abstract can be a strong clue. These methods learn word statistics from the paper collection and require no training on the claim-to-paper relevance labels.

**Train a small model from scratch.** The custom model begins with random learned settings. It uses two Transformer layers, which let each text piece use information from the other pieces. Each layer has four attention heads, or parallel ways to combine that information. The model then combines the pieces into one 128-number representation of the text.

Training shows it claims and candidate papers. Relevant papers should get higher scores. Candidates include labeled evidence and randomly sampled papers, and candidates are shared across claims in the batch. A randomly sampled, unlabeled paper can still contain evidence that the collection's labels missed. This model has to learn useful matching behavior from the 647 local training claims.

**Start from MiniLM and train a small update.** MiniLM already learned to represent text before this homework. The notebook tests those original representations and then adds *LoRA*, short for low-rank adaptation. LoRA represents an update using two small tables of numbers while retaining the original model settings. Here, the update modifies how the model's attention processes text.

The update trained **73,728 of 22,786,944 model values, about 0.32%**. The full MiniLM model is used during the search. The table of final scores compares that same model with the update disabled and enabled. [MiniLM and LoRA code](../../../../homework_2/text_ir/lora.py)

**Compare with another pretrained model.** EmbeddingGemma is a model with about 300 million learned values. It also learned to represent text before this homework. We used its supplied settings. The notebook adds a short instruction to distinguish search queries from documents. It encodes each paper's title and abstract with the document instruction and each claim with the query instruction. [Exact notebook settings](../../../../homework_2/text_ir/teaching.ipynb)

## How I judged the results

**Keep training and comparison claims separate.** The custom model and MiniLM update learned from 647 claims. All six methods were compared on the same 162 other claims, called the *validation set*. These claims did not supply the training updates, but they helped choose the saved models. The official test labels were reserved for a later final evaluation.

**Use a score that fits the search goal.** Every score is calculated per claim and then averaged across the 162 claims. Higher is better. The `@10` means only the first ten results are considered.

| Score | Goal | How it is calculated |
|---|---|---|
| **MRR@10**, mean reciprocal rank | Get one useful paper quickly. | Give the claim 1 divided by the position of its first relevant paper. A first match at position 2 earns 0.5. No match in the top ten earns 0. |
| **Recall@10** | Recover as much known evidence as possible. | Divide the number of relevant papers found in the first ten by the total labeled relevant papers for that claim. Finding one of two earns 0.5. |
| **nDCG@10**, normalized discounted cumulative gain | Put several useful papers early in the list. | Give credit to every relevant paper in the top ten, reduce the credit farther down the list, and divide by the credit for an ideal ordering. A perfect ordering earns 1. |

For example, suppose a claim has two relevant papers and the search puts them second and fifth. Its reciprocal rank is **1/2**, its recall is **2/2**, and its nDCG rewards finding both while reducing credit for their lower positions. This shows how a search can recover all the evidence and still make a reader work to reach the first useful result.

## How the training runs were selected

An *epoch* is one pass through the training claims. After every epoch, the notebook searched the full paper collection for the validation claims and saved a *checkpoint*, or copy of the learned settings, whenever validation nDCG improved. The final comparison reloaded the best saved settings.

| Training setting | Custom model | MiniLM update |
|---|---|---|
| Passes through the training claims | 50 | 20 |
| Claims per training batch | 16 | 8 |
| Peak learning rate, controlling update size | 0.0003 | 0.0001 |
| Best validation checkpoint | Epoch 46 | Epoch 15 |
| Time for the training cell, including validation | 27 min 11 sec | 68 min 7 sec |

The custom model and MiniLM take up to 256 text pieces per input. These pieces are called *tokens* and may be words or parts of words. The LoRA settings used rank 8 and scaling factor 16. Rank controls the size of its small update tables, and the scaling factor controls their contribution. The training function also adjusts the learning rate over the run. [Training implementation](../../../../homework_2/text_ir/model.py)

The GPU request was still waiting when the CPU job began. Job `7575237` ran all 23 original notebook cells on PACE with 16 CPU cores allocated and eight numerical-computation threads. It completed in **1 hour 51 minutes 20 seconds**. EmbeddingGemma's evaluation, including preparing its paper vectors, took **12 min 29 sec**.

## What the comparison showed

| Search method | MRR@10 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|
| BM25 | 0.6965 | 0.8488 | 0.7313 |
| TF-IDF | 0.5743 | 0.8241 | 0.6313 |
| Custom model | 0.5552 | 0.6317 | 0.5652 |
| MiniLM | 0.6094 | 0.7505 | 0.6420 |
| MiniLM + LoRA | 0.6343 | 0.8194 | 0.6730 |
| EmbeddingGemma | 0.8799 | 0.9877 | 0.9051 |

**Exact word matching was competitive.** BM25 beat TF-IDF and all the locally trained configurations on all three scores. Distinctive scientific terms offer a plausible reason for word matching to work well on this task. The experiment measures the ranking outcome and does not isolate the reason for each method's performance.

**The small update helped MiniLM.** Switching it on increased every measured score.

| Score | MiniLM | MiniLM with LoRA | Change |
|---|---:|---:|---:|
| MRR@10 | 0.6094 | 0.6343 | +0.0249 |
| Recall@10 | 0.7505 | 0.8194 | +0.0689 |
| nDCG@10 | 0.6420 | 0.6730 | +0.0309 |

The largest gain was in coverage, about **6.9 percentage points**. The first useful paper also appeared earlier on average, and the overall ordering improved. BM25 still scored higher than the updated MiniLM.

**EmbeddingGemma led across the goals.** Its recall means that, averaged over claims, about 98.8% of the labeled papers appeared in the first ten results. Its MRR of 0.8799 describes where the first useful paper appeared. Each score summarizes a different property of the ranked lists.

![Validation scores for the six text search methods](comparison.png)

[Exact comparison CSV](comparison.csv)

## Which method I would choose

**For finding one good result, I would choose EmbeddingGemma on the evidence from this run.** It led on MRR, which measures the first relevant paper's position. **For recovering the known evidence, I would also choose EmbeddingGemma.** It led on recall. Its nDCG lead supports the choice when both coverage and early placement matter.

Before using it in a working service, I would measure these costs against BM25, the next-best method here.

| Cost | What to measure | Why it could change the choice |
|---|---|---|
| Waiting time for a new search | Time a claim once the paper collection is prepared. | A reader experiences this delay for every query. |
| Preparing and storing papers | Time to represent new papers, and memory for the model and stored representations. | A growing collection needs repeated preparation and enough memory to serve searches. |
| Updating for another subject | Training time and peak memory. | A model needing frequent training may be expensive to maintain. |

The cell times above combine setup, representation building, and repeated validation in different proportions. They provide evidence about the cost of this homework run. A direct timing comparison under the same search conditions is still needed to choose on speed and memory.

## How far the conclusions go

This was one training run with one fixed split. Validation helped choose the best epochs, so a new evaluation set is needed to check how well the choice carries over. Public pretrained models may already have encountered SciFact material. The relevance labels may also omit some useful papers. I would freeze the chosen settings before evaluating once on the official test set.

## Where the run is saved

The submitted [executed notebook](teaching.executed.ipynb) preserves the code and outputs from this run. The starter notebook and its supporting code run from the repository’s `homework_2/` directory.

The executed notebook, cell timings, chart, and model checkpoints are in the folder below. The Slurm log `slurm-7575237.out` is at the run root, three directories above it. The notebook came from commit `8252393` on the homework branch. [Saved comparison](comparison.csv)

```text
~/scratch/homework-2/text-ir/cpu-20261205-9iABl2v5/homework_2/artifacts/teaching/
```
