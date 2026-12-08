# ASL or LSE? Pretraining a pose transformer for Colombian Sign Language

Code for the COMS W4995 (Deep Learning for Computer Vision) final project by Juan Lopez (jcl2270).

Signer-independent isolated sign recognition for Colombian Sign Language (LSC) from MediaPipe keypoints. The project
compares pretraining on American Sign Language (ASL Citizen, large and unrelated) with Spanish Sign Language (SWL-LSE,
small and possibly related). A size-matched ASL control separates "which language" from "how much data". Models are
fine-tuned with 1, 2, 5, 10 or all Colombian examples per sign. A webcam demo turns signs into text and speech, and
can learn new signs from 5 examples.

## Overview

- **Question.** Colombian Sign Language has little labelled data. Does pretraining on another sign language help,
  and does a possibly related language (LSE) help more than a large unrelated one (ASL) at the same data size?
- **Method.** Video → MediaPipe Holistic keypoints → 81 body-normalised points → a small ViT-style pose transformer
  (frames as tokens). It is pretrained on ASL Citizen, a size-matched ASL subset or SWL-LSE, then fine-tuned on LSC
  (LSC-54, LSC50) with 1, 2, 5, 10 or all examples per sign. It is always tested on signers never seen in training.
  The prototype classifier on the frozen encoder needs no training.
- **Findings.** With one Colombian example per sign, ASL pretraining raises accuracy on unseen signers from
  37.9% to 55.7% (LSC-54) and by 26.8 points on LSC50. At equal size, LSE and ASL give the same accuracy, so
  the amount of pretraining data mattered more than the language. A frozen ASL encoder already separates
  Colombian signs (54.8% with one example vs 28% for raw keypoints), which lets the demo learn new signs from 5 examples.
- **Report and video.** [report PDF](report/report.pdf) · [video](https://youtu.be/nP8Pl_HUhnY)

## Repository layout

```
slr/                  the library: one module per stage (imported by the scripts, the demo and the report)
  config.py           every setting used for the reported results
  layout.py           the 543-point MediaPipe layout and the 81 points we keep
  keypoints.py        MediaPipe Holistic -> (frames, 543, 3) arrays
  preprocess.py       trim + body normalisation -> packed datasets
  features.py         handedness fix, finger features, resampling, augmentation -> model input (32 x 371)
  data.py             Dataset, signer-disjoint folds, k-shot sampling
  models.py           BiLSTM baseline, PoseTransformer (ViT-style, 1.2M parameters), checkpoints
  training.py         training loop, metrics, prototype classifier
  stats.py            paired bootstrap comparisons
  viz.py              stick-figure plots
scripts/              one command per pipeline step (run from the repository root)
  make_index.py       1  list videos + labels                  (asl / lsc54 / lsc50)
  extract.py          2  videos -> keypoints                   (MediaPipe env)
  convert_swl_lse.py  2  SWL-LSE pickles -> keypoints          (MediaPipe env)
  pack.py             3  keypoints -> packed datasets + splits
  baselines.py        4  majority / logistic regression / BiLSTM, signer vs random splits
  pretrain.py         5  from-scratch ablation on LSC-54; pretrain ASL / LSE encoders
  finetune.py         6  main experiment: fine-tuning + prototypes for k = 1, 2, 5, 10, all; tables, figure
  analysis.py         7  representation analysis (raw vs random vs pretrained, t-SNE, cross-language)
demo/demo.py          live webcam recogniser with speech and "teach a new sign"
notebooks/walkthrough.ipynb   every step run on one example, with the library code inline
report/               the ICML-format report source (main.tex, references.bib)
original_notebooks/   the Colab notebooks that produced the reported results (00-06)
run_all.sh            every step in order
```

## Setup

There are two Python environments, because MediaPipe 0.10.14 is the last release with the legacy Holistic solution
and it needs Python 3.11 or older. Training works on any recent Python.

```bash
# training / experiments (GPU recommended for pretrain.py and finetune.py)
pip install -r requirements.txt

# keypoint extraction (Python 3.11)
python3.11 -m venv mpenv && mpenv/bin/pip install -r requirements-mediapipe.txt
```

On Colab, which runs Python 3.12 or newer, create the 3.11 environment with uv:

```bash
pip install uv && uv venv -p 3.11 mpenv && uv pip install --python mpenv/bin/python -r requirements-mediapipe.txt
```

## Data

The datasets are not included. Their licences require downloading them from the authors:

| Dataset     | Role                                          | Source                                          |
| ----------- | --------------------------------------------- | ----------------------------------------------- |
| ASL Citizen | pretraining (large, unrelated)                | Microsoft Research, ASL Citizen dataset page    |
| SWL-LSE     | pretraining (small, possibly related)         | Zenodo record 13691887                          |
| LSC-54      | target (54 signs, 2,779 clips after cleaning) | Science Data Bank, doi:10.57760/sciencedb.25639 |
| LSC50       | target (50 signs, 5 volunteers)               | figshare 27383016                               |

Unzip them under `data/raw/`, in the layouts described in `python scripts/make_index.py --help`.

## Running

`./run_all.sh` runs everything, and every step is resumable. Step by step:

```bash
# 1 · index the videos (seconds)
python scripts/make_index.py asl   --root data/raw/ASL_Citizen --out data/index/asl.csv --max_glosses 1000
python scripts/make_index.py lsc54 --root data/raw/LSC54       --out data/index/lsc54.csv
python scripts/make_index.py lsc50 --root data/raw/LSC50       --out data/index/lsc50.csv

# 2 · keypoints (CPU only: more --workers is faster; ASL Citizen takes many hours, use --shard to split it)
mpenv/bin/python scripts/extract.py --index data/index/lsc54.csv --root data/raw/LSC54 --out data/keypoints/lsc54
mpenv/bin/python scripts/extract.py --index data/index/lsc50.csv --root data/raw/LSC50 --out data/keypoints/lsc50
mpenv/bin/python scripts/extract.py --index data/index/asl.csv --root data/raw/ASL_Citizen --out data/keypoints/asl
mpenv/bin/python scripts/convert_swl_lse.py --swl_root data/raw/SWL-LSE --out data/keypoints/lse

# 3 · pack (minutes)                         -> data/packed/
python scripts/pack.py

# 4-7 · experiments (about 5-6 h on a T4)   -> runs/
python scripts/baselines.py && python scripts/baselines.py --dataset lsc50
python scripts/pretrain.py --scratch --pretrain
python scripts/finetune.py && python scripts/finetune.py --dataset lsc50 --ks 1 2 all --seeds 0 1
python scripts/finetune.py --demo_model
python scripts/analysis.py
```

**Check that everything runs, in minutes:** prefix any step with `SLR_QUICK=1` (for example
`SLR_QUICK=1 python scripts/finetune.py`). This shrinks every training schedule. The numbers it produces are
meaningless; it only checks the pipeline end to end.

**Start from the packed data:** if `data/packed/` is provided, skip steps 1-3.

### Outputs

| Step      | Files in `runs/`                                                                           | What they show                             |
| --------- | ------------------------------------------------------------------------------------------ | ------------------------------------------ |
| baselines | `03_baselines_*.csv`, `03_split_gap_lsc54.csv/.png`                                        | random splits inflate accuracy             |
| pretrain  | `04_scratch_summary.csv`, `04_pretrain/*.pt`, `04_pretrain_summary.csv`                    | input ablation; the three encoders         |
| finetune  | `05_finetune_*.csv`, `05_main_figure.png`, `05_paired_comparisons.csv`, `05_demo_model.pt` | the main result                            |
| analysis  | `06_analysis/*`                                                                            | whether the encoder separates unseen signs |

## Demo

```bash
python3.11 -m venv demoenv && demoenv/bin/pip install -r requirements-demo.txt
cp runs/05_demo_model.pt runs/04_pretrain/asl_full.pt demo/      # optional: it also looks in runs/
demoenv/bin/python demo/demo.py                   # webcam, Spanish speech; --lang en for English
demoenv/bin/python demo/demo.py --check data/raw/LSC54 --limit 60   # accuracy on recorded videos
```

Keys: `q` quit · `space` start/stop a sign by hand · `t` teach a new sign (type its name, then sign it 5 times)
· `x` forget taught signs · `l` switch language · `s` repeat the last sign.

## Notes on reproducibility

- `slr/` and `scripts/` reorganise the code in `original_notebooks/` into a package; the computations are unchanged.
  Every function was checked against the notebook version: identical preprocessing, features, initialisation,
  metrics, k-shot samples and prototypes. Checkpoints from the notebooks load in the new code.
- The original LSC-54 extraction named files by archive (`cou123.npy`); `make_index.py` names them
  `<category>_<signer>_<sign>_<rep>`. Fold assignment uses a fixed seed, but it depends on row order. Rebuilding from the
  raw videos can therefore put signers into different folds than in the report. For the exact folds, use the provided
  `data/packed/*_meta.csv`.
- Few-shot samples use the seed `1000 * fold + seed`, so every source sees exactly the same Colombian examples.
- One pretraining run per source (seed 0); fine-tuning uses 5 folds × 3 samples.
