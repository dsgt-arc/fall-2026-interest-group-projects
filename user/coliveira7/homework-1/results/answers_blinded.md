# Step D — blinded answer sheet

Grade each answer against the expected answer and its cited passages: **correct** (all key facts, no false claims), **partial** (some key facts, or a minor error), **wrong** (main fact missing or false claims), **abstained** (declined/withheld).


## u37 (dev)

**Q:** Which benchmark corpora make up the argument identification in context task, and how many sentences does each contribute?

**Expected:** Ten corpora (ABSTRCT, ARGUMINSCI, SCIARK, FINARG, USELEC, AEC, AFS, ACQUA, IAM, PE), each 1,700 sentences split 60/20/20 and balanced 50% Argument.  
**Gold:** [{'paper': 'paper498', 'pages': [3]}]


**A:** I couldn't verify an answer against the retrieved passages. Try a narrower question.

_cited: none_


**B:** The argument identification in context task uses ten benchmark corpora: ABSTRCT, ARGUMINSCI, SCIARK, FINARG, USELEC, AEC, AFS, ACQUA, IAM, and PE. [S1]

Each corpus contributes 1,700 labeled sentences. [S1]

_cited: S1=paper498 p3_


## u38 (dev)

**Q:** How were the TACO, TAPE and TAUS evaluation variants built for argument identification, and what inter-annotator agreement did the re-annotations reach?

**Expected:** The same 340 tweets annotated under three schemes (original TACO, PE guidelines, USELEC guidelines), 1,020 instances; Krippendorff's alpha 0.7355 (TAPE) and 0.7423 (TAUS).  
**Gold:** [{'paper': 'paper492', 'pages': [11]}, {'paper': 'paper498', 'pages': [3]}]


**A:** The TACO, TAPE, and TAUS variants were built using an identical set of 340 tweets, each applying distinct annotation schemes. [S1]

The inter-annotator agreement for TAPE was 0.7355𝛼 and for TAUS was 0.7423𝛼. [S1]

_cited: S1=paper492 p11_


**B:** The TACO, TAPE, and TAUS variants were built using an identical set of 340 tweets, each applying distinct annotation schemes. [S2]

The inter-annotator agreement for TAPE reached 0.7355𝛼, and for TAUS it reached 0.7423𝛼. [S2]

_cited: S2=paper492 p11_


## u40 (dev)

**Q:** Which fine-tuned LLMs were The Wildcards' main systems for guideline-conditioned argument identification, and how were they trained?

**Expected:** Mistral-7B, Llama-3.1-8B and DeepSeek-R1-14B, with separate QLoRA runs for sentence-only and guideline-conditioned input.  
**Gold:** [{'paper': 'paper497', 'pages': [4]}]


**A:** The Wildcards' main systems for guideline-conditioned argument identification were Mistral-7B, Llama-3.1-8B, and DeepSeek-R1-14B. [S2]

These models were trained using QLoRA runs with either sentence-only input or guideline-conditioned input, where the latter included the dataset guideline together with the target sentence. [S2]

_cited: S2=paper497 p4_


**B:** The Wildcards' main systems for guideline-conditioned argument identification were Mistral-7B, Llama-3.1-8B, and DeepSeek-R1-14B. [S1]

These models were trained using QLoRA runs for both sentence-only and guideline-conditioned input, where the guideline is supplied together with the target sentence. [S1]

_cited: S1=paper497 p4_


## u41 (dev)

**Q:** How can annotation guidelines be injected into a RoBERTa classifier for cross-domain argument detection, and which variant worked best?

**Expected:** Retrieve the most similar 100-word guideline chunk (all-MiniLM-L6-v2) and fine-tune on [RULE] chunk [SENTENCE] text; best was a domain identifier plus a concise Gemini-2.5-Flash guideline summary.  
**Gold:** [{'paper': 'paper505', 'pages': [5]}, {'paper': 'paper492', 'pages': [12]}]


**A:** Annotation guidelines were injected into a RoBERTa classifier by summarizing each guideline document using an LLM and injecting that compact summary directly into the input. [S1]

Approach 5, which used LLM-summarized guidelines and RoBERTa fine-tuning, achieved the best overall Macro F1 of 0.7960. [S2]

_cited: S1=paper505 p5; S2=paper505 p8_


**B:** Annotation guidelines were injected into a RoBERTa classifier by summarizing each guideline document using an LLM and injecting that compact summary directly into the input. [S2]

Approach 5, which used LLM-summarized annotation guidelines combined with fine-tuned RoBERTa, achieved a Macro F1 of 0.7960, which was the best result. [S3][S5]

_cited: S2=paper505 p5; S3=paper505 p9; S5=paper505 p8_


## u07 (dev)

**Q:** How did team 2e1b produce Spanish and Arabic verifier submissions without target-language training data?

**Expected:** Zero-shot cross-lingual transfer from English-trained checkpoints, averaging Qwen3-1.7B and Qwen3-4B pointwise verifiers; no fine-tuning, translation or external data.  
**Gold:** [{'paper': 'paper57', 'pages': [6]}]


**A:** Team 2e1b produced Spanish and Arabic verifier submissions using zero-shot transfer from English-trained Qwen3 checkpoints. [S1]

Team 2e1b did not use in-language fine-tuning, translation, or external resources for their Spanish and Arabic submissions. [S1][S4]

_cited: S1=paper57 p7; S4=paper57 p6_


**B:** Team 2e1b used zero-shot cross-lingual transfer from English-trained checkpoints for their Spanish and Arabic submissions. [S2][S3][S5]

Team 2e1b did not use in-language fine-tuning, translation, or external resources for their Spanish and Arabic submissions. [S2][S5]

_cited: S2=paper57 p8; S3=paper57 p7; S5=paper57 p6_


## u15 (dev)

**Q:** When prompting LLMs for person-place relation extraction in HIPE, how are non-standard labels such as LIKELY or MAYBE handled?

**Expected:** Mapped to PROBABLE; other unrecognized values default to FALSE; for isAt any non-TRUE value becomes FALSE.  
**Gold:** [{'paper': 'paper215', 'pages': [5]}]


**A:** For the 'at' relation, non-standard values such as 'LIKELY', 'POSSIBLE', and 'MAYBE' are mapped to 'PROBABLE'. [S1]

Any non-TRUE value for the 'isAt' relation is mapped to FALSE. [S1]

_cited: S1=paper215 p5_


**B:** For the 'at' relation, non-standard values such as 'LIKELY', 'POSSIBLE', and 'MAYBE' are mapped to 'PROBABLE'. [S2]

For the 'isAt' relation, any non-TRUE value is mapped to FALSE. [S2]

_cited: S2=paper215 p5_


## u27 (test)

**Q:** Why process training data in batches of 80 instances when doing QUBO-based instance selection on a D-Wave quantum annealer?

**Expected:** Smaller batches allow high-quality minor embeddings with short chains and low QPU time (Pegasus can embed fully connected QUBOs of ~150 variables).  
**Gold:** [{'paper': 'paper437', 'pages': [4]}]


**A:** The training data was processed in batches of 80 instances to allow for high-quality minor embeddings on the D-Wave Advantage system. [S2]

This batch size also helps keep chain lengths short and per-batch QPU time low. [S2]

_cited: S2=paper437 p4_


**B:** The training data was processed in batches of 80 instances due to the size of 𝑁 reaching several thousand per fold. [S1]

A batch size of 80 was chosen as a tradeoff to allow for high-quality minor embeddings and short chain lengths, while also minimizing per-batch QPU time. [S1]

_cited: S1=paper437 p4_


## u32 (dev)

**Q:** In the adversarial courtroom approach to Reddit fallacy detection, what happened on the enhanced setting when the appeal was made symmetric or removed?

**Expected:** Both improved the score: symmetric appeal +5.5 pp, dropping the appeal +4.0 pp, because the expert witness became over-confident.  
**Gold:** [{'paper': 'paper501', 'pages': [8]}]


**A:** On the enhanced setting, a symmetric appeal gained 5.5 pp. [S1]

On the enhanced setting, dropping the appeal entirely gained 4.0 pp. [S1]

_cited: S1=paper501 p8_


**B:** On the enhanced setting, a symmetric appeal gained 5.5 pp. [S3]

On the enhanced setting, dropping the appeal entirely gained 4.0 pp. [S3]

_cited: S3=paper501 p8_


## u29 (dev)

**Q:** How many abstracts and sentences are in the Cochrane-auto 2026 test set for SimpleText?

**Expected:** 175 Cochrane abstracts with 3,679 sentences.  
**Gold:** [{'paper': 'paper454', 'pages': [2]}]


**A:** ERROR: The question refers to an unknown track. Use clef-rag stats to list tracks.

_cited: none_


**B:** ERROR: The question refers to an unknown track. Use clef-rag stats to list tracks.

_cited: none_


## paper-4 (pilot)

**Q:** What language and document type does ELCardioCC 2026 use in paper4?

**Expected:** Greek cardiology hospital discharge letters; document-level diagnostic code assignment.  
**Gold:** [{'paper': 'paper4', 'pages': [1]}]


**A:** ELCardioCC 2026 uses the Greek language. [S2]

The document type is hospital discharge letters. [S2]

_cited: S2=paper4 p2_


**B:** ELCardioCC 2026 uses the Greek language. [S2][S3]

The document type is hospital discharge letters. [S3][S4]

_cited: S2=paper4 p10; S3=paper4 p2; S4=paper4 p2_


## paper-1 (pilot)

**Q:** Which two biomedical QA tasks are covered by paper1?

**Expected:** BioASQ 14b and Synergy14.  
**Gold:** [{'paper': 'paper1', 'pages': [1]}]


**A:** Paper1 covers the biomedical QA tasks 14b and Synergy14. [S1][S2][S3]

Task 14b is a biomedical QA task. [S2][S4]

Synergy14 is a biomedical QA task for open developing issues. [S2][S3]

_cited: S1=paper1 p3; S2=paper1 p1; S3=paper1 p1; S4=paper1 p2_


**B:** Paper1 covers the biomedical QA tasks 14b and Synergy14. [S1][S2][S3]

Task 14b is a biomedical semantic QA task. [S3][S4]

Synergy14 is a biomedical QA task about developing biomedical topics. [S1][S3]

_cited: S1=paper1 p1; S2=paper1 p3; S3=paper1 p1; S4=paper1 p2_


## paper-5 (pilot)

**Q:** What are the four GutBrainIE subtasks described in paper5?

**Expected:** Named entity recognition; named entity recognition and disambiguation; mention-level relation extraction; concept-level relation extraction.  
**Gold:** [{'paper': 'paper5', 'pages': [1]}]


**A:** The four GutBrainIE subtasks are Named Entity Recognition (NER), Named Entity Recognition and Disambiguation (NERD), Mention-level Relation Extraction (M-RE), and Concept-level Relation Extraction (C-RE). [S2][S3]

_cited: S2=paper5 p3; S3=paper5 p3_


**B:** The four GutBrainIE subtasks are Named Entity Recognition (NER), Named Entity Recognition and Disambiguation (NERD), Mention-level RE (M-RE), and Concept-level RE (C-RE). [S2]

_cited: S2=paper5 p3_
