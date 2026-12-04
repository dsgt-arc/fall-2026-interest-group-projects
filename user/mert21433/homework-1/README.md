# Homework 1 (`@mert21433`)

**Student:** Mert Gökgöz (GT ID: `mgokgoz3`, GitHub: `@mert21433`)  
**Hardware:** Local RTX 3070 (8 GB VRAM, CUDA), Windows (`ml4t_25` conda env).  
All starter files under `homework_1/` are left untouched; configs, scripts, questions, and small outputs live under `user/mert21433/homework-1/`.

## Part 1: `fashion-fm`

Trained the starter flow-matching U-Net on FashionMNIST for 20 epochs (`batch_size: 256`, `workers: 0`, `seed: 42`, mixed precision on CUDA) using `fashion-fm/train.yml`. Training took ~31–33 s per epoch (~10.6 minutes total) and loss dropped smoothly from `0.5293` (epoch 1) to `0.2261` (epoch 20). Using `outputs/mert-run/latest.pt`, I generated the default 40-image grid (4 samples across each of the 10 classes); all garment categories came out recognizable in `fashion-fm/generated.png`. Saved training logs and plots are in `fashion-fm/train_metrics.csv`, `fashion-fm/training_metrics.png`, and `fashion-fm/generated.json` (checkpoints omitted).

Reproduce from `homework_1/fashion-fm`:

```powershell
python -c "from fashion_fm.cli import main; main()" train --config "..\..\user\mert21433\homework-1\fashion-fm\train.yml"
python -c "from fashion_fm.cli import main; main()" generate --checkpoint outputs/mert-run/latest.pt
```

## Part 2: `clef-rag`

Indexed the full CLEF 2026 working notes archive locally (`512` catalog entries, `21,059` passages, `1923.0s`) with Ollama `embeddinggemma:300m` and evaluated Q&A with `gemma3:4b` (the smaller allowed model for 8 GB VRAM). Because `clef_rag/ingest.py` imports POSIX-only `fcntl`, `clef-rag/run_clef.py` wraps the CLI with a no-op Windows `fcntl` shim without modifying starter code.

### Why the pilot set alone was not enough

On the starter's 12 scored pilot questions (`eval/questions.json`), the unmodified baseline already scores `1.000` on MRR@6 and nDCG@6. Looking at the annotations and `retrieve.py` shows why: all 14 gold labels are on Page 1, 9 of the 12 questions name their paper directly, and `retrieve.py` unconditionally prepends Page 1 (`introductions + ranked`) to Rank #1. You cannot measure an improvement against a `1.000` ceiling, so I wrote 6 new unfiltered questions across six tracks (`Touché`, `eRisk`, `CheckThat!`, `BioASQ`, `ImageCLEF`, `LifeCLEF`) whose verified gold answers live on Page 4 and are absent from Page 1 (`clef-rag/custom_questions.json`).

### Controlled retrieval experiment

Using `clef-rag/compare_retrieval.py` (full output in `clef-rag/results.json`), I compared the starter `baseline` against moving opening Page-1 context to the last slot on unfiltered queries (`intro_last`, preserving named-paper behavior) and against reweighting dense vs. BM25 retrieval (`0.3/0.7` and `0.7/0.3`):

| Variant | Custom MRR@6 | Custom nDCG@6 | Custom Hit@1 | Pilot Pass (Hit@6) | Pilot MRR@6 | Pilot nDCG@6 |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (intro first, 0.5/0.5) | 0.5000 | 0.6309 | 0.0000 | 12/12 | 1.0000 | 1.0000 |
| `intro_last` (intro last, 0.5/0.5) | 1.0000 | 1.0000 | 1.0000 | 12/12 | 0.8667 | 0.8978 |
| `intro_last_bm25_0.7` (0.3/0.7) | 1.0000 | 1.0000 | 1.0000 | 12/12 | 0.8611 | 0.8927 |
| `intro_last_dense_0.7` (0.7/0.3) | 1.0000 | 1.0000 | 1.0000 | 12/12 | 0.8153 | 0.8598 |

### How do I know the RAG system is better?

I evaluated both retrieval ranking (`Hit@1`, `MRR@6`, `nDCG@6`, and `Hit@6` pass rate using the starter's `ir-measures` pipeline) and real end-to-end `gemma3:4b` answers on held-out past-Page-1 questions while checking for regressions on the starter pilot set. On all 6 custom questions, hybrid retrieval already found Page 4 first, but `baseline` forced Page 1 into Rank #1 and pushed the real answer down to Rank #2 (`Hit@1 = 0.000`, `MRR@6 = 0.500`). Moving Page 1 to the last slot (`intro_last` with balanced `0.5/0.5` weights) raised custom `Hit@1`, `MRR@6`, and `nDCG@6` to `1.000` while keeping `12/12` pass on the pilot set—at the honest trade-off of dropping pilot `MRR@6` from `1.0000` to `0.8667` on two unfiltered Page-1 questions (`paper-2`, `synthesis-4`). Tilting dense/BM25 weights to `0.7/0.3` or `0.3/0.7` added no gain on the custom set and lowered pilot MRR.

Checking actual `gemma3:4b` answers confirmed both why Rank #1 matters and where page-level metrics fall short. On `custom-1-touche` (`paper494`), `baseline` put the abstract in `[S1]` and `gemma3:4b` confused the classification split (`372/93/233`) for fallacy detection while wrongly citing `[S1]`; `intro_last` put Page 4 in `[S1]`, and `gemma3:4b` returned the exact counts (`750/188/233`, `max_length = 512`) with the right `[S1]` citation. On `custom-2-erisk` (`paper113`), both variants hit Page 4 at Rank #1/#2, yet `gemma3:4b` abstained on both because the 1,400-byte chunker split the three requested numbers across separate chunks on Page 4 (`49,808` and `RTX 3090` were retrieved, while `5,000 candidates per symptom` sat in an unretrieved chunk). That shows retrieval is measurably better for deeper-page lookup, while chunk-boundary splitting remains a real bottleneck for multi-part questions.

Reproduce from `homework_1/clef-rag`:

```powershell
python "..\..\user\mert21433\homework-1\clef-rag\run_clef.py" ingest
python "..\..\user\mert21433\homework-1\clef-rag\compare_retrieval.py"
```
