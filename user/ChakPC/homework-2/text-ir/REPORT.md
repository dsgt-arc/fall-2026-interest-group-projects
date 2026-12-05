# Homework 2 text search report

## The task and result

Given a scientific claim, the tool ranks paper titles and summaries so a reader can find evidence that supports or challenges the claim. The assignment uses SciFact, a collection that records which paper summaries are relevant to particular claims. I ran the whole starter notebook and compared six ways to search the same collection. [Homework instructions](../../../../homework_2/README.md) · [Starter notebook](../../../../homework_2/text_ir/teaching.ipynb)

**EmbeddingGemma led all three search scores on the 162 claims we used to compare the methods.** On average, it found 98.8% of each claim’s labeled evidence within the first ten results. Adding a small training update helped MiniLM, and the simple word-matching method BM25 still came second overall.

## How the search methods work

Each method searches the same 5,183 titles and abstracts, the short summaries included with each paper. Four methods turn text into lists of numbers called *embeddings*. The notebook scores two lists higher when they point in a similar direction. That helps surface evidence written in different words.

| Method | How it decides which paper comes first |
|---|---|
| **BM25** | Rewards shared words, especially words that appear in few papers. Repeating a word helps less each time, and long abstracts get an adjustment so length alone gives them less of an advantage. |
| **TF-IDF** | Counts how often words occur and gives rarer words more weight. It scales the lists of word scores to the same overall size, then compares the claim’s list with each paper’s list. |
| **Custom model** | Starts with random model settings and learns from SciFact. It lets each part of the text use information from the whole input, then combines the pieces into a 128-number summary. |
| **MiniLM** | Uses a model that already learned how to represent text before this homework. |
| **MiniLM + LoRA** | Adds a small trainable update to the same MiniLM model. *LoRA* stands for low-rank adaptation. It represents each update with two small tables of numbers and keeps the original model settings fixed. |
| **EmbeddingGemma** | Uses a second model trained before this homework. It is told whether each piece of text is a search query or a paper to be found, and its settings stay fixed. |

The custom model and the MiniLM update both learn by comparing claims with papers. Training rewards higher scores for papers labeled as relevant among a group of candidates that also includes randomly sampled papers. An unlabeled paper can contain relevant evidence that the collection missed. [Training code](../../../../homework_2/text_ir/model.py) · [Starter notebook](../../../../homework_2/text_ir/teaching.ipynb)

## How I judged it

The two methods that trained here used 647 claims. Every method searched the whole collection for the same 162 other claims, called the *validation set*. The notebook counted only the first ten results, compared them with the papers labeled as relevant, and averaged each score across claims. Higher scores are better.

| Score | What it measures |
|---|---|
| **MRR@10** | How early the first useful paper appears. First place scores 1, second place scores one-half, and a claim with no relevant result in the first ten scores 0. |
| **Recall@10** | How much known evidence is present in the first ten results. Finding one of two labeled papers scores one-half. |
| **nDCG@10** | Gives every relevant paper in the top ten credit, with less credit farther down the list. It divides by the credit an ideal ranking would earn for that claim, so a perfect order scores 1. |

An *epoch* is one pass through the training claims. After each epoch, the notebook scored the 162 validation claims and saved the settings with the best nDCG. The official test labels stayed out of this run.

## What happened

The GPU request waited in the queue, so I ran all 23 cells in an independent PACE CPU job, `7575237`, using the original notebook. It finished in **1 hour 51 minutes 20 seconds**. The job had 16 CPU cores allocated and the numerical libraries used eight threads. The custom model ran for 50 epochs, and the MiniLM update ran for 20. From the logged validation scores, the best values first appeared at epochs **46** and **15**, respectively. The custom training cell took 27 min 11 sec, and the MiniLM training cell took 68 min 7 sec. Those times include validation during training. Evaluating EmbeddingGemma, including preparing its paper vectors, took 12 min 29 sec.

| Search method | MRR@10 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|
| BM25 | 0.6965 | 0.8488 | 0.7313 |
| TF-IDF | 0.5743 | 0.8241 | 0.6313 |
| Custom model | 0.5552 | 0.6317 | 0.5652 |
| MiniLM | 0.6094 | 0.7505 | 0.6420 |
| MiniLM + LoRA | 0.6343 | 0.8194 | 0.6730 |
| EmbeddingGemma | 0.8799 | 0.9877 | 0.9051 |

![Notebook chart showing validation scores for the six text search methods](comparison.png)

[Exact validation scores](comparison.csv)

## Discussion answers

### Which search method would I choose?

I would choose **EmbeddingGemma** for both goals. For one useful paper, use **MRR@10 (0.8799)** because only the position of the first useful paper matters. For as much evidence as possible, use **Recall@10 (0.9877)** because each labeled paper found counts. If getting several relevant papers near the top matters, **nDCG@10 (0.9051)** measures that balance. BM25 needs no task-specific training, so I would compare the two on speed and memory before deciding which to use in practice.

### Did LoRA improve all three scores?

The small MiniLM update improved **all three** measured scores. The comparison uses the same MiniLM model with the update off and on.

| Score | MiniLM | MiniLM with LoRA | Change |
|---|---:|---:|---:|
| MRR@10 | 0.6094 | 0.6343 | +0.0249 |
| Recall@10 | 0.7505 | 0.8194 | +0.0689 |
| nDCG@10 | 0.6420 | 0.6730 | +0.0309 |

The biggest gain was in coverage, at about **6.9 percentage points**. The update trained 73,728 of 22,786,944 model values (0.32%). Searching with it still requires the full MiniLM model.

### What would change my choice in practice?

I would measure three costs separately. The notebook timings above cover work done for the homework, including repeated checks during training.

- **Time per search.** Time a new claim after the paper collection is ready. This is how long a reader would wait.
- **Preparing and storing the collection.** Measure how long it takes to represent new papers and how much memory the model and the stored paper representations need.
- **Training again.** Measure time and peak memory if the model needs updating for a new subject. A small update can still take time because it repeatedly checks its progress on the whole collection.

### How much should we trust the comparison?

The training runs used one split, and the validation set helped choose their best saved models. The scores describe this run on those claims. Some pretrained models may have seen public SciFact material before this experiment. For a final check I would choose the models and settings first, then evaluate once on the official test set.

## Saved run

The executed notebook, cell timings, figure, and model checkpoints are in the PACE results folder below. The Slurm log `slurm-7575237.out` is three directories up, at the root of the run. The notebook was taken from commit `8252393` on the homework branch.

```text
~/scratch/homework-2/text-ir/cpu-20261205-9iABl2v5/homework_2/artifacts/teaching
```
