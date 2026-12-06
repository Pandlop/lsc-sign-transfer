#!/usr/bin/env bash
# The whole pipeline, from raw downloads to every result. Edit RAW to where the datasets are unzipped.
# Each step is resumable: re-running skips what is already done.
set -euo pipefail
cd "$(dirname "$0")"
RAW=${RAW:-data/raw}
MP=${MP:-mpenv/bin/python}          # Python 3.11 env with requirements-mediapipe.txt
PY=${PY:-python}                    # env with requirements.txt

# 1 · index the videos
$PY scripts/make_index.py asl   --root "$RAW/ASL_Citizen" --out data/index/asl.csv --max_glosses 1000
$PY scripts/make_index.py lsc54 --root "$RAW/LSC54"       --out data/index/lsc54.csv
$PY scripts/make_index.py lsc50 --root "$RAW/LSC50"       --out data/index/lsc50.csv

# 2 · keypoints (CPU; ASL Citizen's ~33k videos take the longest: plan hours, use --shard on several machines)
$MP scripts/extract.py --index data/index/lsc54.csv --root "$RAW/LSC54"       --out data/keypoints/lsc54
$MP scripts/extract.py --index data/index/lsc50.csv --root "$RAW/LSC50"       --out data/keypoints/lsc50
$MP scripts/extract.py --index data/index/asl.csv   --root "$RAW/ASL_Citizen" --out data/keypoints/asl
$MP scripts/convert_swl_lse.py --swl_root "$RAW/SWL-LSE" --out data/keypoints/lse

# 3 · pack (minutes)
$PY scripts/pack.py

# 4-7 · experiments (GPU: ~5-6 h in total on a T4)
$PY scripts/baselines.py
$PY scripts/baselines.py --dataset lsc50
$PY scripts/pretrain.py --scratch --pretrain
$PY scripts/finetune.py
$PY scripts/finetune.py --dataset lsc50 --ks 1 2 all --seeds 0 1
$PY scripts/finetune.py --demo_model
$PY scripts/analysis.py
echo "done: results in runs/"
