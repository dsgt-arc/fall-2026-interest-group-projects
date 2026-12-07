# Homework 2

## Part 1

Run all the cells in teaching.ipynb and discuss the questions at the bottom of the notebook.

### Discussion

1. Which method would you choose for finding one good result? For recovering all known evidence? Does LoRA improve all three metrics? What extra information about latency, memory, and training cost would change your choice?

1. These checkpoints were selected using this validation set, and results come from one training run. Public pretraining overlap with SciFact cannot be ruled out. Freeze choices before using the official test set for a final evaluation.

### Responses
Of the retrievers evaluated in this assignment, I would use EmbeddingGemma to find one good result due to the significantly better result for the MRR metric compared to the other retrievers. This result was expected since Gemma was pretrained as a much larger model (~300M parameters) with more data (320B tokens across 100+ languages) compared to the other evaluated methods. Better capacity and training likely give EmbeddingGemma an advantage in producing good results. 

For recovering all known evidence, I would still use EmbeddingGemma since it outperformed other retrievers in the Recall metric. This result was also expected for similar reasons to why it is advantageous for finding one good result. 

However, if there were limitations in latency, memory, or training cost for either of these tasks, I would consider BM25 to be a promising method to try next. Since it is not a model that needs to be trained, BM25 does not require memory for model weights and does not need to be trained at all (less memory intensive and no training cost). Subsequently, BM25 also runs faster than EmbeddingGemma (due to the lack of a model), which is useful if there were latency limitations. Across both MRR and Recall (as well as nDCG), BM25 is the second best performing method behind EmbeddingGemma, so I would still expect relatively good retrieval performance compared to other methods. It should also be noted that TF-IDF had comparable performance in the Recall metric to BM25, so it could also be a good method to use for recovering all known evidence. Basically, using BM25 over EmbeddingGemma is expected to trade off performance for latency, memory, and training efficiency while still maintaining relatively good performance compared to the other evaluated methods.

LoRA does improve all three metrics when used with MiniLM compared to the baseline. This means that the learned update was beneficial for retrieval in this case. The training data likely allowed the model to learn a useful pattern for information retrieval specifically for the SciFacts dataset. 
**Add your responses to the questions above in this file and submit a PR.**

## Part 2: Vision retrieval

Run all the cells in `vision_ir/teaching.ipynb` and discuss the questions at the bottom of
the notebook. There is no code to write: the notebook downloads everything, embeds the
images, and draws every table and figure.

Six frozen pretrained models (ViT, ConvNeXt, DINOv2, I-JEPA, V-JEPA 2, and DiT) turn
1,250 images from [GPR1200](https://arxiv.org/abs/2111.13122) into vectors. They are compared
on two tasks: finding other photos of the same landmark, object, product, species, or
sketch class, and finding the exact original of an edited photo. The notebook also asks
where inside each network the most useful features live. As of November 2026, no
general-purpose H-JEPA image encoder has been released, so V-JEPA 2 is the second JEPA
model; the notebook explains why.

### Run it on your computer

From `homework_2/`:

```bash
uv sync --locked
uv run jupyter lab vision_ir/teaching.ipynb
```

Then choose **Run → Run All Cells**.

- **Which computers?** Apple-silicon Macs (macOS 14 or newer) use the Mac GPU automatically.
  Intel Macs and Windows on ARM cannot install the locked PyTorch; use PACE ICE instead.
  On Windows, PyTorch from PyPI runs on the CPU even with an NVIDIA GPU; on Linux, an NVIDIA
  GPU needs driver 580 or newer. The first notebook cell prints the device it found.
- **Downloads (first run only):** about 150 MB of images into `data/gpr1200/` and 7.6 GB of
  model weights into `.cache/models/` (or your Hugging Face cache, if `HF_HOME` is set).
  No Hugging Face account or login is needed. Free
  disk space needed: about 12 GB on a Mac, about 20 GB on Linux or Windows (PyTorch's CUDA
  libraries add about 7 GB).
- **Time:** about 10–20 minutes on an Apple-silicon Mac (measured on an M4 Max; smaller
  chips take longer), plus downloads. I-JEPA and DiT are the slow models; their progress bars keep
  moving. Results are cached in `artifacts/vision/`, so running it again takes about a minute.
- **CPU only?** It works, but the first run can take an hour or more. Use PACE ICE instead.
- **Memory:** one model is loaded at a time. 8 GB of RAM is the minimum; 16 GB is better.

### Run it on PACE ICE

1. **Install uv once** (skip if `uv --version` already works on ICE):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   This puts `uv` in `~/.local/bin`, which the job adds to its `PATH`.

1. **Submit the job from `homework_2/`.** It installs the environment, downloads the data and
   weights, checks that PyTorch can use the GPU, runs every notebook cell, and saves a copy
   with all outputs:

   ```bash
   sbatch vision_ir/job.sbatch
   ```

   The log is `vision-ir-<job id>.out`. The first run took about 20 minutes on an ICE GPU,
   including setup and downloads. When the job finishes, open
   `artifacts/vision/teaching.executed.ipynb`, for example in
   [Open OnDemand](https://ondemand-ice.pace.gatech.edu/).

- The job keeps the Python environment, uv cache, and model weights on `~/scratch`, away
  from the 30 GB home quota.
- It requests any free GPU. Do **not** add `-C RTX6000`, `-C V100`, or `-C cuda12`: the locked
  PyTorch build needs a CUDA 13 driver, which those nodes do not have. The job stops with
  a clear message if it lands on a GPU that PyTorch cannot use.
- If the job runs out of time or a download fails (for example HTTP 429 when many classmates
  download at once), wait a few minutes and resubmit. Finished downloads and embeddings are reused.

**Working interactively (optional).** After one job has finished, register its environment
as a Jupyter kernel once:

```bash
~/scratch/venvs/homework-2/bin/python -m ipykernel install --user --name homework-2 \
    --display-name "Homework 2 (uv)" --env HF_HOME "$HOME/scratch/cache/huggingface"
```

Then start an ICE Open OnDemand Jupyter session with a GPU (an A40, A100, H100, H200, or
L40S node; not V100 or RTX6000), open `vision_ir/teaching.ipynb`, and choose
**Kernel → Change Kernel → Homework 2 (uv)**.

### Discussion

1. Which domains are easy for every model, and which separate them? Look at the example rankings: what did the wrong results share with the query (color, background, layout, or meaning)?

1. ViT and ConvNeXt were trained to predict ImageNet labels, DiT was given them as an input while learning to denoise, and the Sketches domain uses ImageNet classes. DINOv2, I-JEPA, and V-JEPA 2 also trained on ImageNet images (without labels), and DINOv2's training set was assembled partly by similarity to retrieval datasets such as Google Landmarks. Does the Sketches column show an advantage for the label-trained models? How could these overlaps affect the comparison?

1. In Task 2, name one result that the augmentation table predicts and one that it does not. When ViT, ConvNeXt, or DINOv2 miss, what do they usually return instead, and how is that different for the JEPA models and DiT?

1. Where does each depth curve peak? Why might a model trained to denoise or to predict hidden regions not put its best features in its last layer? ViT's and DINOv2's last points sit below their Task 1 scores: what does that say about pooling (CLS token versus the average of patch tokens)?

1. DiT's raw vectors have an average cosine near 1, yet standardizing changed no model's rank. What does that say about why DiT trails? I-JEPA and DiT are 7–8× larger than DINOv2: using the embedding times in the summary, what did the extra parameters buy?

These results come from a 1,250-image slice with one fixed setting per model, so compare patterns across domains and edits rather than small differences.

### Responses
1. Products and Landmarks were the domains that were easy for every model, while Nature, Sketches, and Objects had the greatest differences between models. Category retrieval seems to be more difficult for models to do compared to instance retrieval. While instance retrieval requires matching the same specific thing, which shares unique features such as color and texture, matching the same kind of thing (category retrieval) is likely more difficult because things with variation in these same features could belong to the same category, which may explain why Nature and Sketches domains were difficult for some models. In the case of the Objects domain, although this is an instance retrieval task, images in the Object domain seem to have very colorful backgrounds compared to something like the Product domain, which "clutter" the image and could make identifying the object in the image more difficult. When looking at incorrect retrieval results for Objects, many of the wrong results had matching colors with the original image, and for Nature, wrong results had similar backgrounds to the original image (For example, an image with several tree branches caused some models to return incorrect results that also contained tree branches), supporting that cluttered backgrounds can cause some difficulty in retrieval tasks. Meanwhile, wrong results in Landmarks seemed to have similar meanings, such as I-JEPA retrieving images with statues, similar to a statue in the original image, or V-JEPA 2 retrieving images with buildings that were somewhat similar to the building present in the original image. In this case, the JEPA models may have learned poor feature representations to identify the correct type of statue.

2. The Sketches column did not show evidence for a particular advantage for the label-trained models. DINOv2, which was not trained with labels, had the highest mAP across all models, and DiT, which was trained with labels, had the lowest mAP across all models. Instead, looking at the objectives of each model may be a better indicator of Sketches domain performance. Models that aimed to match a class label or a teacher for images did well on the Sketches domain, such as ViT, ConvNeXt, and DINOv2. However, the JEPA models, which predict hidden embeddings, and DiT, which predict noise, did not perform as well. "Matching" models are likely better at matching images (image retrieval), while models that learn to do other things, such as embedding and noise prediction, may not be as well suited for retrieval tasks. 

3. For Grayscale and Hue Shift, the augmentation table predicts the result very well, with DINOv2 always returning the correct image. This is likely because DINOv2 attempts to match a larger DINOv2 teacher on retrieval. If augmentations are present during training, the DINOv2 model can learn to explicitly ignore those augmentations when retrieving an image because its loss is based on whether or not its retrieval matches the teacher, which is likely to select the correct image. Even though the Flip augmentation was seen by V-JEPA 2 during training and not I-JEPA, I-JEPA actually performs better at retrieving the original image compared to V-JEPA 2. Unlike the situation with DINOv2, JEPA models have a loss based on how accurate the hidden embedding is, not specifically whether or not it retrieves the correct image. In this case, seeing an augmentation during training does not necessarily translate to better performance in image retrieval since the model's objective is different. I-JEPA may just be better at dealing with the Flip augmentation compared to V-JEPA 2, possibly due to the Flip augmentation being more prevalent in images, which I-JEPA specializes in, compared to video, which V-JEPA 2 is trained on. When ViT, ConvNeXt, or DINOv2 miss, they tend to return images within the same group as the original image, while the JEPA models and DiT return unrelated images. Since ViT, ConvNeXt, and DINOv2 training objectives are more about matching a label or a teacher, they likely learn representations that are good at identifying relevant parts of the image, such as the specific object, landmark, or nature species. Therefore, when they miss, the returned result is expected to be semantically close to the answer (which explains why misses tend to be in the same group). Meanwhile, the JEPA models and DiT learn representations that are meant for other tasks, such as predicting hidden embeddings or denoising, which does not necessarily have anything to do with semantic accuracy, explaining why misses in these models tend to be semantically unrelated to the original image. 

4. ViT, ConvNeXt, and DINOv2 models peak at the last layer while JEPA models peak close to the last layer. The DiT model peaks in the middle layer. This makes sense because ViT, ConvNeXt, and DINOv2 models aim to match a class or teacher, which aligns well with matching correct images to an input image (image retrieval). Therefore, each layer makes this classification task better, with the final layer being the most refined, leading to the highest mAP. Meanwhile, JEPA and DiT models aim to accomplish other tasks, and therefore have losses that inform a different task than image retrieval. In the case of the JEPA models, deeper layers could represent local structures or features while shallow layers could represent general features. Features that are relevant for image retrieval (not too local or general) could exist somewhere in the middle layers rather than the end. Similarly, deeper layers in DiT could represent finer details with shallow layers representing abstract features for the purpose of denoising, so features that are good for image retrieval would be in the middle layers, which could represent features that are not to abstract or fine. ViT and DINOv2's last points being below their Task 1 scores means that using a CLS token is better compared to the average of patch tokens for this task. Averaging patch tokens might blur together information useful for object identification while the summaries offered by the CLS token could be more useful representations for finding landmarks, objects, etc. 

5. An average cosine near 1 means that the vectors are very close together and point in the same direction, so all images look alike to the model. Standardizing is meant to fix this issue by subtracting major shared components (the mean). Since this does not change DiT's rank, DiT's relatively poor performance is not due to the vector being harder to search, but likely because the learned information is just not good for image retrieval. Since DiT's objective is different (learning to denoise images), stronger standardization may be needed for increased retrieval performance. The extra parameters in I-JEPA and DiT do not seem to lead to better performance, and increase the embedding time. With more parameters, each image requires a greater computational cost in order to be embedded. Having more capacity does not necessarily lead to better retrieval performance in I-JEPA and DiT, as the extra capacity is likely being used to accomplish other objectives (predicting hidden embeddings and noise). 

**Write your answers in `user/<your-github-handle>/homework-2/README.md` and submit a PR**
(see [`user/README.md`](../user/README.md)). Also copy your run's
`artifacts/vision/summary.csv` into that folder. Do not commit `data/`, `.cache/`, or the
rest of `artifacts/`.
