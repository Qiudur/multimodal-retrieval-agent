# 2026-12 rerun

A cleaned and extended rerun of the retrieval, labelling, LoRA and intent
experiments.

**Status:** code ready, results pending. The evaluation helpers in
`rerun_lib.py` are covered by `tests/test_rerun_lib.py`. The notebooks have
not been run on a GPU yet. This README will be updated with results.

## Why rerun

A review of the original notebooks and metadata found several problems:

- **Duplicated retrieval images.** 76 COCO images were sampled under two or
  three categories (84 extra rows). 34 of them involve a query category. Such an
  image is a positive in one row and a negative in another, so the original
  fine-grained scores mix contradictory labels.
- **Multi-object images counted as negatives.** A COCO image sampled as "pizza"
  that also contains a cup counted as a negative when searching for "cup".
- **Text query encoding.** In the original Colab notebooks that produced the
  recorded results, the Taiyi-CLIP query was
  passed as the list `[prompt, with_prompt]` and encoded with
  `tokenizer(f"{prompt}")`. The text actually encoded was
  `"['这是一张椅子的照片', True]"` instead of the prompt itself. This affects
  every original result that used a text query (text search, image + text
  fusion, fine-grained retrieval). The notebooks in `notebooks/` were rewritten
  for release and do not contain this code path.
- **Duplicated intent questions.** Only 1,521 of the 2,000 generated questions
  are unique, and 2 questions have conflicting gold answers.
- **Missing records.** Code for the CLIP, Chinese-CLIP and SigLIP baselines
  and for the K-means experiment was not kept, and the protocol used to score
  the LoRA runs was not recorded.
- **Lost data.** The original image files, the LoRA training set and the
  modified fine-tuning code were stored on a Google Drive that no longer has
  them. The image list (file names) and the intent questions survived, so the
  data is rebuilt from public sources (`D0_rebuild_data.ipynb`).

## What changes

| Area | Original | Rerun |
|---|---|---|
| Retrieval images | 2,000 rows on a private Drive | the same file names downloaded again from COCO 2017 and ImageNet (Winter 2021 release); any ImageNet file no longer available is replaced by the next file of the synset and logged |
| Retrieval set | 2,000 rows | 1,916 unique images; COCO images carry every study category from the official annotations |
| Relevance | single label per row | **ignore** view (primary): images that contain the query category but were sampled for another one are left out. **multi** view (secondary): COCO multi-label |
| Reference images | first *n* images, one run | random draws, 5 seeds, mean ± std |
| K-means | K not recorded, no text fusion | K = 1 and K = *n*, with and without text fusion |
| Image+text fusion | all *n* + 1 vectors summed, so the text weighed 1/(*n*+1) | as the assignment describes: reference images averaged, then averaged with the text (text weight 1/2) |
| Backbones | only Taiyi-CLIP code kept | CLIP ViT-B/32, Chinese-CLIP ViT-B/16, Taiyi-CLIP, SigLIP (multilingual); as the assignment asks, the backbone (and its better prompt) with the best mean F1 on the normal subset is used for image search and the fine-grained route |
| Fine-grained image+text query | first *n* reference images + text | the best text-fused reference setting from R1 (random or K-means, *n* images), 5 seeds |
| Label sources | Qwen-VL only | Qwen3-VL-8B (base and LoRA, two prompts) and RAM++ |
| LoRA training set | ~5,000 VQA items (lost), all used for training | rebuilt with the same composition and rules (see below); a new sample, not the original images; split by image into ~4,000 train / 500 validation / 500 test |
| LoRA | Qwen2.5-VL-7B, lr 1e-5 for every run, selection protocol not recorded | Qwen3-VL-8B, 8 one-change-at-a-time runs including lr 1e-4; picked by mean F1 over the 5 query categories on the validation split; base vs chosen LoRA scored once on the test split |
| VLM inference | default resolution | same pixel limits as training; batched only if it matches one-by-one output |
| Intent set | 2,000 questions with duplicates | 1,519 unique questions |
| Intent models | Qwen2.5 / Qwen2.5-VL | Qwen3-1.7B/4B/8B (thinking disabled), Qwen3-VL-2B/4B-FP8/4B/8B; scored per intent group and, as the assignment asks, per output field |

Other differences from the original runs:

- Intent prompts are unchanged, but the Qwen2.5 default system prompt
  ("You are Qwen, created by Alibaba Cloud...") is no longer sent; Qwen3 has
  no default system prompt.
- Scores are plain cosine similarities instead of cosine x CLIP logit scale.
  This rescales scores only; rankings and best-F1 thresholds are unaffected.
- K-means is a small numpy implementation (k-means++ init, 10 restarts), so
  the code has no scikit-learn dependency.

The rebuilt LoRA training set keeps the original composition: per category,
250 ImageNet + 250 COCO images for the 5 query categories, 100 + 100 for the 5
hard negatives and 50 + 50 for 15 easy negatives, about 5,000 items with
positives and negatives 1:1. Three things could not be recovered and were
decided anew:

- the 10 extra easy-negative categories (now dog, horse, banana, broccoli,
  umbrella, clock, teddy bear, laptop, bus, traffic light);
- the exact question and answer wording (now the `label_prompt1` question with
  a JSON list of Chinese category names; COCO answers list every training
  category annotated in the image);
- the manual screening of training images (now a random sample, a 24-image
  spot check and removal of exact duplicates of benchmark images by file hash).

The original set was used for training in full. This rerun splits it by image,
per category, into 80% training, 10% validation and 10% test. The validation
split picks the LoRA configuration, so the retrieval benchmark is no longer
used for that choice; the test split is labelled only by the base model and
the chosen configuration. Near-duplicate images across splits are not
checked.

COCO training images follow the benchmark rule: the category's largest
bounding box covers less than 10% of the image.

Threshold selection is unchanged: the best-F1 threshold is still chosen on the
same benchmark it is reported on, so the 1,916 images are a development set.
An end-to-end evaluation on new, held-out questions is planned after this
rerun.

## Files

| File | Purpose |
|---|---|
| `rerun_lib.py` | data cleaning, threshold sweep, Top-K, fusion, K-means, label-level, VQA-split, bad-case and intent scoring (numpy only) |
| `prompts.json` | the original Chinese labelling and intent prompts, unchanged |
| `data/image_dataset_source.json` | the original image list (file names, categories, subsets) |
| `data/gpt_intent_zh.json` | the original 2,000 Chinese intent questions (English translation in `data/metadata/`) |
| `D0_rebuild_data.ipynb` | download the benchmark images again; rebuild the LoRA data and split it into train / validation / test (CPU, ~1 h, needs ImageNet access) |
| `R0_data_cleaning.ipynb` | deduplicate and relabel the retrieval set; deduplicate the intent set (CPU) |
| `R1_backbones_and_image_search.ipynb` | backbone comparison; image search, fusion and K-means (A100, ~30 min) |
| `R2_ram_tagging.ipynb` | RAM++ tags (A100 or T4, ~15 min) |
| `R3_qwen3vl_labels_and_lora.ipynb` | Qwen3-VL-8B labels; 8 LoRA runs scored on the validation split; chosen run labels the benchmark and the test split; per-category scores and a bad case analysis on the test split (A100 40GB+, ~8-10 h, resumable) |
| `R4_fine_grained_retrieval.ipynb` | fine-grained retrieval over the five label sources (A100, ~10 min) |
| `R5_intent_recognition.ipynb` | intent recognition with 7 Qwen3 models (A100, ~3.5-4 h, resumable) |

Run D0, then R0 to R4 in order. R5 only needs D0 and R0.

## Running on Colab

1. Upload this folder to `MyDrive/rerun_2026_12`. Everything the notebooks
   read is in it; nothing else on Drive is used.
2. Get ImageNet download access with your own account at
   [image-net.org](https://image-net.org). D0 fetches one archive per synset
   (25 in total). If the download is refused, download the `<wnid>.tar` files
   it lists yourself and put them in `/content/imagenet_tars` or
   `rerun_2026_12/data/imagenet_tars`.
3. Run D0 on a CPU runtime, then R0-R5 on an A100 runtime.

Results are written to `rerun_2026_12/results/`. Features, labels and raw
model outputs are cached on Drive, so re-running a notebook skips finished
work. Rebuilt images and metadata take about 1 GB of Drive space. Models,
ImageNet archives and LoRA adapters stay on the Colab disk; R3 keeps only each
run's training log and labels on Drive, so a disconnect does not repeat a run
whose validation labels are saved.

R3 clones the official [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)
fine-tuning code and replaces its `train_qwen.py` with
[`scripts/train_qwen_lora.py`](../../scripts/train_qwen_lora.py). If the
latest upstream code no longer accepts that script, R3 falls back to the
upstream version of 31 January 2026.
