# Homework 1 Part 2: CLEF-RAG
## Introduction

Running the base RAG worked quite well, but I quickly realized the issue was the evaluation set. I generated an expanded set of questions to test, and also tested two methods: 
* Increased weights on the BM25 base retriever
* Smaller chunks with less of an overlap  

The primary focus here was to play around with the various potential parameters, and see how the performance would work on our expanded set of questions. In terms of why these parameters specifically were selected, my initial belief was that this RAG would probably be most commonly used in the context of figuring out what the research papers were doing. I interpreted this as having more importance on *terms* rather than semantic meaning, so I increased the weight on BM25 instead. For our chunks, I decided to make them smaller to try to make retrieval more pinpoint, and to maybe grab semantics on a finer level.  

## Methodology/Evaluation
Primarily, two different sets of questions are used as specified below:
Expanded set: 36 questions, including 30 paper-specific, 4 synthesis, and 2 unsupported questions. The 34 supported questions are used for retrieval evaluation.
Starter set: 12 retrieval questions, primarily focused on the opening pages of papers.

All experiments use the same corpus and embeddings (GemmaEmbeddings). The creation of the indexes and evaluation were all done on a local Nvidia 4070. Our retrieval performance was then measured using nDCG and Recall at ranks 1, 3, and 6, which are defined as below, as well as their importance:

Recall@k: Measures how much of the relevant evidence was successfully retrieved. This is important because the LLM needs sufficient context to answer a question.

nDCG@k: Measures retrieval quality while placing greater importance on relevant evidence appearing earlier in the ranking. This helps determine whether the retriever prioritizes the most relevant information.

I selected these metrics because I wanted to evaluate both the completeness and ranking quality of the retrieved evidence.

## Experiment 1 · More weight on BM25

As mentioned above, I increased the BM25 weight from 50% to 75%, hypothesizing that exact terminology would be more important when retrieving information from research papers.

However, both nDCG and Recall decreased on the expanded evaluation set, suggesting that increasing the importance of keyword matching did not improve retrieval.

## Experiment 2 · Smaller chunks and less overlap

After the first experiment, I swapped for a dense (semantic) retrieval for the chunking comparison. Reducing overlap and chunk size improved nDCG and Recall on our extended dataset, which indicates that there was some signal to our earlier hypothesis. Our final parameters for the chunks and overlap were 1000 and 100 bytes (respectively), in comparison to the 1400 and 250 in our control.  

## Results

| Configuration | Expanded nDCG@3 | Expanded nDCG@6 | Expanded Recall@6 |
| --- | ---: | ---: | ---: |
| Original Model  | 0.4035 | 0.4418 | 0.7500 |
| Hybrid with 75% BM25 weight | 0.3641 | 0.4163 | 0.7206 |
| Dense retrieval with 1,000-byte chunks and 100-byte overlap | **0.6710** | **0.7057** | **0.8235**

## Conclusions
Increasing the weight of BM25 did not improve retrieval performance, contrary to my initial hypothesis. However, the smaller-chunk dense retrieval configuration demonstrated significant improvements on the expanded evaluation set:

nDCG@3 improved from 0.4035 to 0.6710 (66.3%).
nDCG@6 improved from 0.4418 to 0.7057 (59.7%).
Recall@6 improved from 0.7500 to 0.8235 (9.8%).

These results indicate that the final configuration retrieves more relevant evidence and ranks it more effectively. There are always caveats to this - the questions may not capture the entirety of the queries we expect to recieve, and maybe upon inspection has weaknesses as well.

## Reproduction

Run after replacing the files in the original repository with those linked below, and run as instructed in the README.

| Configuration | Code | Expanded results | Pilot results |
| --- | --- | --- | --- |
| Original control | [Retriever](experiments/control/retrieve.py) | [Expanded](results/control-expanded.json) | [Pilot](results/control-pilot.json) |
| BM25-heavy hybrid | [Retriever](experiments/bm25-heavy/retrieve.py) | [Expanded](results/bm25-heavy-expanded.json) | [Pilot](results/bm25-heavy-pilot.json) |
| Smaller chunks | [Retriever](experiments/smaller-chunks/retrieve.py), [ingestion](experiments/smaller-chunks/ingest.py) | [Expanded](results/smaller-chunks-expanded.json) | [Pilot](results/smaller-chunks-pilot.json) |

