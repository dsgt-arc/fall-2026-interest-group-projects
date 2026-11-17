# CLEF RAG Project Report

## Preparation

* make it work with llama.cpp because I already have that working and don't want to install ollama

* build an eval harness to more easily test different configurations beyond the default. It runs every configuration from one command and logs everything. The shipped eval system scored a perfect 1.0 by construction: its questions named their paper, every gold page was page 1, and the retriever always put page 1 first.

## Data and Metrics

* generate a new question set instead of reusing the 20 example questions: 300 retrieval and 100 generation questions
* stratified split across all 16 clef tracks and across the question categories
* includes 16 unanswerable questions to check for hallucination

* split retrieval and generation evaluations and establish metrics:

* generation (LLM-as-a-judge: gemma3:12b judging gemma3:4b):
    * groundedness (citation precision, citation recall)
    * correctness
    * relevance
    * abstention

* retrieval metrics:
    * precision
    * recall
    * hit rate
    * MRR
    * MAP
    * nDCG (nDCG@6 is the primary metric)

* llm-as-a-judge for generation evals introduces some noise; without hand-labeling a sample we can't say how much. The judge is a different, larger model than the generator (12b vs. 4b), so it isn't grading its own answers.

## Methods

* systematic evaluation of four variables that affect metrics, one at a time against the baseline:
    * embedding dimensions: 768 (baseline), 512, 256, 128
    * candidates per retriever: 20 (baseline), 10, 50
    * retrieval strategy: hybrid (baseline), dense only, BM25 only
    * page-1 opening passage forced to rank 1: on (baseline), off

* evaluation methodology:
    * run every experiment on the dev split; run only the best configuration on the test split, once
    * paired permutation test against the baseline
    * shuffled-ranking negative control to confirm the metric reflects ranking quality

## Results

* embedding dimensions, candidate count, retrieval strategy: no significant change (dev split)
* removing the forced page-1 passage: nDCG@6 rose from 0.452 to 0.676 on the test split (p = 0.0001), partly because no gold page is page 1; answers did not improve

* caveat: the reference answers and the LLM judge were not checked by a human

## How to run

Requires three llama.cpp servers reachable at LLAMA_HOST in src/clef_rag/config.py:
gemma3:4b on port 8004, gemma3:12b on port 8012, and embeddinggemma:300m on port 8888
(chat servers started with -c 32768 -np 4 --kv-unified).

From user/jasonbrazeal/homework-1/clef-rag:

* uv sync
* python download_papers.py
* uv run clef-rag ingest
* uv run python run_evals.py --config eval/configs/experiments.json   (all experiments, dev split)
* uv run python run_evals.py --config eval/configs/final.json --split test   (final check, test split)

The results of my runs are in results/ (dev-experiments.md and test-final.md). The full record behind each summary (raw responses, per-system metrics, logs, and run metadata) is in clef-rag/runs/2026-10-31T17-31-55Z-2e89022/ (dev) and clef-rag/runs/2026-10-31T19-59-34Z-2e89022/ (test); the Records column in each summary points into those runs' responses/ files.
