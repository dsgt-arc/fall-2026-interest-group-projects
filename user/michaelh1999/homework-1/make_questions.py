"""Draft unfiltered questions; gold pages are every PDF page containing the answer phrase."""

import json
import logging
import sys
from pathlib import Path

from clef_rag.ingest import extract_pdf

logging.getLogger("pypdf").setLevel(logging.ERROR)

# (paper, question, expected answer, phrase that locates the answer in the extracted text)
DRAFT = [
    ("paper20", "How many case-summary pairs are in the MultiClinSum-2 training set used to fine-tune mT5-small?", "371,145 case-summary pairs across 15 languages.", "371,145"),
    ("paper35", "Which entity type is the least frequent in the BioNNE-R relation extraction corpus?", "DEVICE (INJURY_POISONING is second least frequent).", "DEVICE is the least frequent"),
    ("paper60", "What GPU did Team SAGASU use for their CheckThat! implicit source retrieval experiments?", "An NVIDIA GeForce RTX 3050 with 8 GB VRAM.", "RTX 3050"),
    ("paper80", "Which local model served as the entailment judge for citation precision in the AKSH fact-checking article generation pipeline?", "llama3.2:1b.", "llama3.2:1b as a local entailment judge"),
    ("paper80", "To how many characters is evidence truncated per source in the AKSH multi-agent fact-checking pipeline?", "4,000 characters per source, to fit GPT-4o-mini context limits.", "4,000 characters per source"),
    ("paper97", "Which teams participated in the ELOQUENT PISA quiz item generation task?", "Two teams: AMD Silo AI and UGA.", "drew two participating teams"),
    ("paper105", "Which GPT-4.1-mini system prompt variant achieved the highest cultural signal purity in the ELOQUENT cultural robustness study?", "The Evidence prompt (0.753).", "Evidence0.753"),
    ("paper140", "What weights were assigned to ASRS response options from Never to Very Often when ranking ADHD symptom sentences at eRisk?", "0.05, 0.10, 0.20, 0.30, 0.35.", "0.05,0.10,0.20,0.30,0.35"),
    ("paper160", "Which visual encoder was used to encode TikTok video frames for multimodal sexism identification, and how many frames per video at most?", "SigLIP (google/siglip-base-patch16-224); at most 20 frames per video.", "siglip-base-patch16-224"),
    ("paper175", "What average annotator agreement strength was reported for the EXIST 2026 meme sexism identification data?", "0.542 (median 0.667).", "0.542"),
    ("paper190", "Why did the IGT team replace embedding retrieval with direct extraction routines for SEC filings in PolyFiQA?", "Fixed-size chunking split financial tables and cosine similarity retrieved section headers instead of data rows.", "fixed-size chunking splits financial statement tables"),
    ("paper205", "How many initial days of training data were used only for technical indicator initialization in the sentiment-augmented reinforcement learning trading system?", "The first 60 days.", "first 60 days of the training set"),
    ("paper225", "What impresso score did the zero-shot Ministral-3-3B organiser baseline achieve on HIPE-2026 Test A?", "0.5818 (rank 17/46).", "0.5818"),
    ("paper225", "What LoRA rank and alpha were used in the PEFT experiment for HIPE-2026 person-place relation extraction with an unfrozen encoder?", "Rank 8, alpha 16 (0.11% trainable parameters).", "0.11% trainable"),
    ("paper240", "Which CNN was used as a fixed feature extractor for ImageCLEFmedical GANs subtask 1 by the AI Multimedia Lab?", "ResNet-50 pretrained on ImageNet.", "ResNet-50 convolutional neural network"),
    ("paper270", "Which COMET model was used to evaluate OpenQA answers in the multilingual exam question answering extract-verify-answer pipeline?", "Unbabel/wmt22-comet-da.", "wmt22-comet-da"),
    ("paper295", "Which language encoder is used in the text branch of the hybrid multimodal model for MEDIQA-CORE radiology report discrepancy analysis?", "PubMedBERT (768-dimensional first-token embedding).", "model as the language encoder"),
    ("paper305", "How many distinct submitted runs were collected for JOKER 2026 Task 4 humour generation?", "365 runs (English 98, Spanish 134, French 133).", "365 distinct submitted runs"),
    ("paper312", "How many English source puns are in the JOKER English-French pun translation test set?", "4,061.", "4,061"),
    ("paper330", "Which backbone architecture performed best in the variance-aware sound event detection pipeline for BirdCLEF+ 2026?", "EfficientNetV2-S.", "EfficientNetV2-S was the best"),
    ("paper330", "Which external corpora were added for anurans and insects in the BirdCLEF+ 2026 solo solution?", "AnuraSet for Neotropical anurans and InsectSet459 for insects (plus iNaturalist and Xeno-Canto).", "AnuraSet"),
    ("paper360", "How many quadrat images are in the multi-label vegetation monitoring test set?", "2,105 high-resolution quadrat images.", "2,105 high-resolution"),
    ("paper377", "How many documents does BM25 retrieve for LLooM concept induction in the LongEval automatic topic generation pipeline?", "Ten documents.", "BM25 retrieves ten documents"),
    ("paper383", "What values of alpha and the temporal decay rate were chosen for temporal evidence selection in the fully local LongEval scientific RAG system?", "alpha = 0.7 and lambda = 0.5.", "natural half-life"),
    ("paper390", "How many additional LLMs appear only in the test set of the PAN 2026 reasoning trajectory detection task?", "14 additional LLMs.", "14 additional LLMs"),
    ("paper420", "What learning rate and number of epochs were used to fine-tune DeBERTa-v3-small for PAN Voight-Kampff generative AI detection?", "Two epochs at a learning rate of 2e-5.", "Training uses two epochs"),
    ("paper438", "What tolerance was used in the QUBO cluster margin for quantum-inspired instance selection by Team GPLSI?", "T = 0.2.", "with tolerance"),
    ("paper465", "Which three operation labels does BioSimplex predict before simplifying sentences with FLAN-T5?", "Ignore, Rephrase and Split.", "Rephrase(sentence"),
    ("paper480", "How are skill aliases represented in the MARSAD hybrid ESCO-aware retrieval system for TalentCLEF job-skill matching?", "All aliases of a skill are merged into one string with a [SEP] separator.", "[SEP]separator"),
    ("paper488", "How many hard negative triplets were mined to fine-tune the bi-encoder for TalentCLEF job-skill matching?", "312,400 (a 50,000 subsample was used for training).", "312,400"),
    ("paper495", "How are ties resolved in the ModernBERT-large and RoBERTa-large ensemble for Touché fallacy detection?", "By deferring to ModernBERT-large, so the ensemble equals ModernBERT-large (0.956).", "defer to ModernBERT-large"),
    ("paper505", "Which model performed best for binary advertisement detection on the Webis 2025 dataset in the Code-Doctors Touché paper?", "The smallest fine-tuned model, all-MiniLM-L6-v2.", "smallest fine"),
    ("paper441", "How are QUBO coefficients for feature selection derived by Team R2AI at QuantumCLEF 2026?", "From recommendation-quality degradation when removing single features and feature pairs, using an Item-KNN recommender.", "single-feature degradation"),
    ("paper115", "Which questionnaire score does the PMH-Aqeel PsychAI system predict for eRisk conversational depression screening?", "The Beck Depression Inventory-II (BDI-II) score and up to four symptoms.", "predicts both the Beck Depression Inventory"),
    ("paper450", "Which two CLEF 2026 SimpleText tasks did Team DUTH participate in?", "Task 1 biomedical scientific text simplification and Task 2 overgeneration detection.", "participated in two CLEF 2026 SimpleText tasks"),
]


def main(data_dir, output):
    cases, problems = [], []
    for number, (paper, question, answer, phrase) in enumerate(DRAFT, 1):
        pages = extract_pdf(data_dir / f"{paper}.pdf")["pages"]
        gold = [p["page"] for p in pages if phrase.casefold() in p["text"].casefold()]
        if not gold:
            problems.append(f"{paper}: phrase not found: {phrase!r}")
            continue
        cases.append(
            {
                "id": f"open-{number}",
                "category": "paper",
                "split": "dev" if number % 2 else "test",
                "question": question,
                "gold_sources": [{"paper": paper, "pages": gold}],
                "expected_answer": answer,
            }
        )
    output.write_text(
        "[\n" + ",\n".join("  " + json.dumps(c, ensure_ascii=False) for c in cases) + "\n]\n"
    )
    print(f"{len(cases)} questions written; {len(problems)} problems")
    print("\n".join(problems))
    for c in cases:
        print(c["id"], c["split"], c["gold_sources"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
