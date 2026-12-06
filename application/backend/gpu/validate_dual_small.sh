#!/usr/bin/env bash
# Modified: 2026-10-03 Asia/Shanghai - validate the 256-slot two-GPU fallback before enabling it.
set -euo pipefail
cd "$(dirname "$0")"
for dataset in iris wine; do
    run_id="dual256_20261003_${dataset}"
    echo "RUN ${dataset} with GPUs 0,1"
    env -u HE_GPU_ID HE_GPU_IDS=0,1 ./build/heaan_kmeans_gpu \
        --dataset "$dataset" --init uniform --seed 0 --run-id "$run_id" > /dev/null
    python3 - "$dataset" "$run_id" <<'PY'
import csv
from pathlib import Path
import sys
from run_matrix import ROOT, validate
name, run_id = sys.argv[1:]
row = validate(ROOT / run_id, (name, 'uniform', 0))
if row['cuda_devices'] != '0;1':
    raise SystemExit('expected two selected GPUs')
with (ROOT / run_id / 'gpu_resources.csv').open(newline='') as handle:
    devices = list(csv.DictReader(handle))
if len(devices) != 2:
    raise SystemExit('expected exactly two GPU resource rows')
print(name, 'PASS', [(d['physical_gpu'], d['process_vram_sampled_peak_mib']) for d in devices])
PY
done
