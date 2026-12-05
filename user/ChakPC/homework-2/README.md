# Homework 2

## Part 1. Text retrieval

I ran all cells of the text notebook on the same 162 validation claims. [Full report](text-ir/REPORT.md) · [Exact scores](text-ir/comparison.csv)

- **Finding one good result.** I would use EmbeddingGemma. It placed the first useful result earliest overall, with an MRR@10 of **0.8799**.
- **Recovering known evidence.** I would also use EmbeddingGemma for this goal. It recovered an average of **98.77%** of each claim's labeled papers within the top ten and led on overall ranking quality at **0.9051 nDCG@10**.
- **MiniLM training.** LoRA, the small update trained on this homework's claims, improved all three scores. MRR rose from 0.6094 to 0.6343, recall from 0.7505 to 0.8194, and nDCG from 0.6420 to 0.6730. BM25, a word-matching method with no task-specific training, still beat the updated MiniLM on all three.
- **Cost and confidence.** I would measure the time to answer a new query, memory to hold the model and search collection, time to prepare new papers, and compute needed to repeat training. These scores come from one validation split that helped select the saved models. Pretrained models may have seen public SciFact material. I would freeze the settings before evaluating on the official test split.

## Part 2. Vision retrieval

I ran all cells of the vision notebook. ConvNeXt led when finding other images of the same thing (**0.888 mAP**). DINOv2 led when finding the original of an edited image (**89.5%** of originals ranked first). [Full report](vision-ir/REPORT.md) · [Summary CSV from the run](summary.csv)

1. **Domains and wrong matches.** Products and Landmarks were the strongest domains for every model. Nature and Sketches had the widest gaps. In the example rankings, I-JEPA followed a foreground statue to a different landmark, ViT followed the branches and sky around a dragonfly to a bird, and DiT matched the red background of a toy query to red clothing and packaging.
2. **Sketches and labels.** DINOv2 led at 0.898 without training on class labels. ConvNeXt reached 0.856, ViT 0.682, and DiT 0.146. All six saw ImageNet images in some form, and DINOv2's training collection was assembled partly using similarity to retrieval collections such as Google Landmarks. That familiarity could help with sketches or landmarks, and this run cannot measure its effect.
3. **Image edits.** DINOv2 learned from grayscale and color changes and found all 125 originals for each of those two edits. Heavy JPEG compression worked well for all six despite being absent from the notebook's pretraining edit table. Among misses, ViT, ConvNeXt, and DINOv2 returned an image from the correct group 61–75% of the time. I-JEPA, V-JEPA 2, and DiT did so 24–29% of the time.
4. **Best layer.** The best sampled layers were the last for ViT (12 of 12), ConvNeXt (4 of 4), and DINOv2 (12 of 12). They were 28 of 32 for I-JEPA, 21 of 24 for V-JEPA 2, and 14 of 28 for DiT. The later layers can specialize in the original prediction or denoising task. ViT and DINOv2 improved from 0.691 to 0.797 and from 0.718 to 0.877 when using the whole-image summary instead of averaging the final patch features.
5. **Vector crowding and cost.** Rescaling the vector dimensions raised DiT's score from 0.378 to 0.471 while the order of models stayed the same. Its average cosine of 0.995 suggests crowding is worth investigating, and this adjustment recovered only part of the gap. I-JEPA and DiT took 431 and 724 seconds to represent the images, compared with 101 for DINOv2. Both scored lower overall on both tasks with the settings tested.
