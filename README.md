# Review-to-product retrieval — DATA304

**Lin Myat · 2026952795 · linmyat9@gmail.com**

I match five reviews to one exact product in a catalog of 50,000 items. My final pipeline combines BM25, pretrained Contriever, fine-tuned Contriever and a category-assisted dense encoder, then applies a project-trained cross-encoder and rank blending. My best observed **public Kaggle Recall@10 is 0.71517**. I report validation separately; I do not have private-leaderboard results.

## Results

| Method | Public Kaggle Recall@10 |
| --- | ---: |
| BM25 | 0.34525 |
| Pretrained dense | 0.42360 |
| BM25 + pretrained dense | 0.44969 |
| Fine-tuned dense | 0.62151 |
| BM25 + fine-tuned dense | 0.63762 |
| Stage 4: three-way retrieval + reranker blend | 0.68697 |
| Stage 5: category-assisted retrieval + reranker blend | **0.71517** |

My final validation Recall@10 is **0.6945**, versus **0.6685** for Stage 4, on a fixed 18,000/2,000 product-disjoint train/validation split. All 50,000 metadata documents remain searchable. My final configuration uses the category-assisted encoder from epoch 2, four retrieval weights **0.10/0.10/0.30/0.50**, RRF constant **10**, **100** candidates, and cross-encoder/retrieval rank weights **0.25/0.75**. Category prediction is auxiliary supervision, not a category filter. I changed ranking training and category supervision together, so I do not isolate the effect of category loss alone.

## Repository structure

- `src/`: the exact five source files used in the experiments.
- `notebooks/`: available stage notebooks with outputs cleared; these record the SageMaker workflow.
- `predict.py`, `run_inference.sh`: prediction from the selected trained checkpoints, without retraining.
- `scripts/reproduce.py`, `run_all.sh`: complete five-stage retraining and evaluation.
- `scripts/check_cached.py`: verification of the selected CSV against saved Stage 5 scores.
- `configs/`: recorded experiment settings and portable final model selection.
- `splits/seed42.json`: the fixed split manifest.
- `results/`: actual validation metrics and the confirmed public-score table.
- `predictions/2026952795_final.csv`: my submitted prediction IDs; no review text.
- `report/`: ACM Small LaTeX source, genuine case studies and vector framework figure.

## Environment

I used the SageMaker **conda_pytorch** environment with an **NVIDIA L4**, PyTorch **2.10.0+cu128**, Transformers **4.57.3**, NumPy **2.2.6** and SciPy **1.15.2**. `configs/environment.json` distinguishes saved experiment package versions from the Python environment used only to package the files. I use Python, NumPy, PyTorch and CUDA seed 42.

I activate a CUDA-enabled environment with the recorded PyTorch build, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

I keep the course's working CUDA/PyTorch installation; `requirements.txt` does not replace it. BF16 support and Linux file locking are required by the experiment scripts. CPU-only execution is not supported for the neural stages. The notebooks retain the original SageMaker paths; the command-line entry points below accept paths and require no source edits.

## Provided data

I obtain `project_release.zip` from the course and extract its four files into:

```text
data/project_release/catalog.json
data/project_release/train_gold.json
data/project_release/test_queries.json
data/project_release/category_taxonomy.txt
```

I do not redistribute the raw course data. I check its hashes against the recorded manifest. I use only the provided project records and allowed pretrained checkpoints; I do not use external product datasets, external LLM API calls or category-based candidate exclusion.

## Option A: predict from my selected trained checkpoints

Checkpoint bundle: **[Download selected model checkpoints](https://drive.google.com/file/d/19q8xwq2v-163bwOJtEmH_B4FKp5aPSn1/view?usp=sharing)**

Bundle filename: `data304_selected_models.tar.gz`  
SHA-256: `955a8ad8b88626c7380f44cca317b3dacb900ff968f743acab3b582f3cc7f5e1`

I download the bundle and extract it in the repository root:

```bash
tar -xzf /path/to/data304_selected_models.tar.gz -C .
bash run_inference.sh
```

The archive contains `artifacts/selection.json`, the Stage 3 encoder, the selected Stage 4 cross-encoder, and the selected category-assisted encoder/head. It excludes optimizer states, raw data and large embedding caches. The frozen pretrained Contriever checkpoint is downloaded from its publisher using the exact recorded revision: `abe8c1493371369031bcb1e02acb754cf4e162fa`.

For other data/storage locations I run:

```bash
bash run_inference.sh \
  --data-dir /path/to/project_release \
  --artifacts-dir /path/to/artifacts \
  --work-dir /path/to/inference_cache \
  --output /path/to/2026952795_final.csv
```

The default output is `predictions/reproduced_final.csv`. The entry point rebuilds all four retrieval lists, the Stage 4 fallback ranking, and the Stage 5 selected pool/blend. It caches encoding and pair-scoring progress. It checks checkpoint/data hashes, validates row order and ten distinct product IDs, and compares the resulting CSV checksum with my submitted file.

Submitted CSV SHA-256: `c01b8cab20eef7ffc1e29cbafc20cbcd1beed0ede95cf49a878a824515050a5d`

Exact floating-point reproduction can depend on hardware and CUDA/library versions; I record the environment rather than guaranteeing byte-identical predictions on every GPU.

## Option B: retrain everything from the provided data

The trained bundle is not needed for this route. I run:

```bash
bash run_all.sh
```

Or with separate input and runtime directories:

```bash
bash run_all.sh --data-dir /path/to/project_release --work-dir /path/to/runtime
```

The runner uses the saved split and pinned starting revisions, then executes BM25, pretrained dense retrieval, two-epoch dense fine-tuning, four-epoch cross-encoder training, and three-epoch category-assisted training. It uses generous wall-clock allowances so elapsed time does not intentionally truncate training during reproduction. It still selects checkpoints, fusion and pool/blend settings on validation. Retraining takes several GPU hours and substantially more disk space than checkpoint-only inference. The output is copied to `predictions/retrained_final.csv`.

I inspect commands without starting training with:

```bash
bash run_all.sh --plan-only
```

I can resume an interrupted pipeline with the same work directory and `--from-stage N`; all required earlier-stage outputs must remain present. I use a fresh work directory when changing training settings. I do not launch duplicate GPU jobs.

## Validation and checks

My original five-stage experiments ran on SageMaker. Before committing, the packaging script checks source syntax, selected checkpoint/source hashes and CSV format, and reconstructs the submitted predictions from saved Stage 5 scores byte for byte. The combined command-line entry points reuse those experiment functions; they have not been independently rerun from raw data in the packaging workspace. I do not report a new GPU reproduction run that has not occurred.

On the original experiment machine, I can repeat the cache check with NumPy alone; this check does not require Transformers, SciPy or PyTorch:

```bash
python scripts/check_cached.py --project /home/ec2-user/SageMaker/data304_final
```

I compile `report/main.tex` in Overleaf with the professor's ACM Small template and confirm the PDF remains within eight pages. The case studies explicitly describe Stage 4 held-out outcomes; I do not mislabel them as Stage 5 predictions.

## References

- Contriever: https://github.com/facebookresearch/contriever
- Cross-encoder publisher: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2

I verified the documented retrieval/MS MARCO fine-tuning provenance of the chosen public models. Exact starting revisions and my final trained checkpoint hashes are recorded in the configuration files.
