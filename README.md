# IAM Handwritten Word Image Retrieval System (PHOC + Classical ML)

A complete, reproducible **handwritten word image retrieval system** built on the **IAM Handwriting Database** using **Pyramidal Histogram of Characters (PHOC)** and **classical computer vision / machine learning only** (no CNNs, RNNs, Transformers, or pretrained neural networks).

Supports two retrieval modes:
- **Method A — Typed Text Search**: Enter any word (e.g., `hello`), generate its PHOC descriptor, and retrieve matching handwritten word images via cosine similarity.
- **Method B — Handwritten Photograph Search**: Upload a phone photo or scan of a handwritten word, clean and normalize it classically, extract PHOC-aligned visual features, predict a PHOC estimate via a trained classical ML model, and retrieve matching IAM word images **without ever using the ground-truth transcription as input**.

---

## Key Improvements Over the Initial Prototype

1. **Writer-Independent Split Integrity (`src/dataset.py`)**: Uses XML `<form writer-id="...">` mappings (`657` writers) with `GroupShuffleSplit` (`0` writer overlap across train/validation/test) and persists filtered CSVs with relative paths so Colab restarts never cause length/path mismatches.
2. **Enhanced PHOC Descriptor (`src/phoc.py`)**: Implements unigram levels `[1, 2, 3, 4, 5]` (`>= 50%` region overlap rule) plus top-`50` training-only **level-2 character bigrams** (`880` total dimensions with `52` characters) and fast memoized encoding.
3. **Unified Domain-Invariant Preprocessing (`src/preprocessing.py`)**: Fixes phone-photo failure modes (corner speck expansion, gray-paper canvas border artifacts, CLAHE tile darkening, and Otsu inversion) via morphological illumination flattening, Sauvola adaptive thresholding with a bright-paper contrast gate, connected-component speck removal, tight ink cropping, stroke normalization, and canonical `(48 × 160)` alignment.
4. **PHOC-Aligned Classical Visual Features (`src/features.py`)**: Replaces unaligned `7,812`-dim center-padded HOG with **Spatial Pyramid HOG (`SP-HOG`, 4,098 dims)** aligned directly to PHOC horizontal strips × vertical ascender/core/descender zones + structural profiles, optional **Dense-SIFT Spatial Pyramid BoVW**, and **TruncatedSVD/PCA + L2 normalization** fitted strictly on training data.
5. **Fast Classical Visual-to-PHOC Models (`src/models.py`)**: Supports full-dataset training on all `73k+` training images using validation-tuned `Ridge`, `LinearSVC`, `SGDClassifier` (logistic), and `PLSRegression`, outputting continuous L2-normalized PHOC estimates instead of noisy thresholded bit vectors.
6. **Rigorous Evaluation & Interactive UI (`src/evaluation.py`, `src/ui.py`)**: Evaluates `Precision@1`, `Precision@5`, `Precision@10`, `mAP`, `MRR`, exact-word retrieval rank, and similarity scores separately on held-out unseen writers, and provides an interactive `ipywidgets` / Gradio two-tab search UI.

---

## Project Structure

```text
IAM-Handwritten-Word-Retrieval/
├── README.md
├── requirements.txt                      # Lean Vercel runtime deps (flask, numpy, pillow)
├── requirements-colab.txt                # Full Colab/training deps (opencv, scikit-learn, etc.)
├── pyproject.toml                        # Vercel Python entrypoint config (app.py)
├── .vercelignore
├── .gitignore
├── app.py                                # Vercel Flask web app (Method A & Method B)
├── templates/
│   └── index.html                        # Beginner-friendly two-tab web UI
├── demo_assets/                          # Compact demo gallery & pure-NumPy Ridge weights for Vercel
├── notebooks/
│   └── IAM_PHOC_Retrieval_System.ipynb   # Complete executable Google Colab notebook (Stages 2–8)
├── src/
│   ├── __init__.py
│   ├── config.py                         # Paths, Drive caching & hyperparameters
│   ├── dataset.py                        # Archive extraction, XML writer mapping, GroupShuffleSplit
│   ├── phoc.py                           # PHOC unigram (levels 1–5) + level-2 bigram encoder
│   ├── preprocessing.py                  # Unified illumination flattening, Sauvola, speck filter, crop & resize
│   ├── features.py                       # Spatial Pyramid HOG, Dense-SIFT BoVW, TruncatedSVD pipeline
│   ├── models.py                         # Ridge, LinearSVC, Logistic SGD, PLS & validation tuning
│   ├── retrieval.py                      # Unified Method A (text) & Method B (image) retrieval engine
│   ├── lite_engine.py                    # Pure-NumPy + Pillow inference engine for Vercel (<250MB limit)
│   ├── evaluation.py                     # P@1, P@5, P@10, mAP, MRR, rank metrics
│   └── ui.py                             # Interactive Colab ipywidgets & optional Gradio UI
├── scripts/
│   ├── run_pipeline.py                   # CLI script for end-to-end execution
│   └── build_demo_assets.py              # Builds demo_assets/ and exports Colab models for Vercel
└── tests/
    └── test_pipeline.py                  # Automated unit & integration tests
```

---

## Deploying to Vercel (Live Web Demo)

Vercel uses `pyproject.toml` (`entrypoint = "app.py"`) and the lean `requirements.txt` (`flask`, `numpy`, `pillow` — staying well under Vercel's 250 MB serverless bundle limit via `src/lite_engine.py`).

- **GitHub Auto-Deploy**: Pushing to `main` deploys directly on Vercel with zero extra configuration.
- **CLI Deploy**:
  ```bash
  npx vercel --prod
  ```
- **Note**: Without the 1.2 GB IAM dataset mounted, Vercel runs on `demo_assets/` (compact multi-font sample gallery + pre-trained classical Ridge weights). Full IAM evaluation and training run in Google Colab using `requirements-colab.txt`.

---

## Running in Google Colab

1. Upload this repository (or clone it from GitHub) and ensure your Google Drive contains:
   - `/content/drive/MyDrive/English_Script_Retrieval/dataset/words.tgz`
   - `/content/drive/MyDrive/English_Script_Retrieval/dataset/words.txt`
   - `/content/drive/MyDrive/English_Script_Retrieval/dataset/xml.tar`
2. Open [`notebooks/IAM_PHOC_Retrieval_System.ipynb`](notebooks/IAM_PHOC_Retrieval_System.ipynb) in Google Colab.
3. Run cells sequentially from **Setup & Drive Mount** through **Stage 8 (Interactive UI)**.
   - All splits, PHOC matrices, extracted visual features, and trained models are cached on Google Drive so restarting the Colab runtime resumes cleanly without re-extracting features.

---

## Running Locally (Tests / CLI / Web App)

```bash
pip install -r requirements-colab.txt
pytest -v
python app.py
```

To run the full pipeline locally given an IAM dataset directory:

```bash
python scripts/run_pipeline.py --project-root ./iam_project --work-root ./iam_work --feature-method sp_hog
```

---

## Evaluation Metric Definitions

- **Precision@k (`P@1`, `P@5`, `P@10`)**: Fraction of top-`k` retrieved images whose normalized lowercase transcription matches the query word.
- **Mean Average Precision (`mAP`)**: Mean across all evaluable queries (with $\ge 1$ matching gallery item) of Average Precision:
  $$\text{AP}(q) = \frac{1}{R} \sum_{k=1}^{N} \text{rel}(k) \cdot \text{Precision}@k$$
- **Exact-Word Retrieval Rank**: 1-indexed position of the highest-ranked matching IAM word image (reported as Median Rank, Mean Rank, Recall@1/5/10, and MRR).

---

## Known Limitations

- **Classical Visual Features vs. Cursive Variability**: Without deep learned representations, classical gradient histograms (HOG/SIFT) remain sensitive to heavy cursive ligatures, extreme slant, and out-of-vocabulary handwriting styles.
- **Short & Visually Ambiguous Words**: Single- or two-character words and punctuation tokens have sparse PHOCs and higher visual ambiguity; alphanumeric queries of length $\ge 2$ provide more reliable retrieval evaluation.
- **Cross-Domain Photo Capture**: Strong perspective skew, lined/ruled notebook paper, or multi-word crops can still degrade automatic bounding-box cropping; plain unlined paper with a single centered word works best.
