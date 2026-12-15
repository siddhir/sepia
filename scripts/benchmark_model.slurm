#!/usr/bin/env bash
# One job: all trained datasets and their external tests.
# Submit from the checkout root; pass cluster resources as sbatch flags.
#SBATCH --job-name=benchmark-model
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
SEPIA_PYTHON="${SEPIA_PYTHON:-${PWD}/.venv/bin/python}"
BENCHMARK_MODE=all
if [[ ${BENCHMARK_ARRAY:-0} == 1 ]]; then BENCHMARK_MODE=task; fi
usage() {
    echo "Usage: bash scripts/benchmark_model.slurm MODEL [--config-path MASTER]"
    echo "For an array: use scripts/benchmark_model_array.slurm; --array prints its index range."
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ ${1:-} == --array && ${BENCHMARK_ARRAY:-0} == 1 ]]; then
    BENCHMARK_MODE=range
    shift
fi
if [[ $# -lt 1 ]]; then usage >&2; exit 2; fi
MODEL=$1
shift
CONFIG=leaderboard/configs/master.yaml
while [[ $# -gt 0 ]]; do
    if [[ $# -lt 2 || $2 == --* ]]; then usage >&2; exit 2; fi
    case $1 in
        --config-path) CONFIG=$2 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift 2
done

TASK=$("${SEPIA_PYTHON}" - "${BENCHMARK_MODE}" "${MODEL}" "${CONFIG}" <<'PY'
import os
import sys
from pathlib import Path

import yaml

from sepia.utils import CustomLoader
from leaderboard.models import MODELS
from leaderboard.registry import DATASETS

mode, model, config_path = sys.argv[1:]
try:
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")
    with open(config_path) as stream:
        config = yaml.load(stream, Loader=CustomLoader)
    if not isinstance(config, dict):
        raise ValueError("Master config must be a mapping")
    keys = [model, *DATASETS]
    for key in keys:
        entry = config.get(key)
        layers = entry.get("configs") if isinstance(entry, dict) else None
        if not isinstance(layers, list) or not layers:
            raise ValueError(f"Master config needs configs for {key}")
        for layer in layers:
            if not isinstance(layer, (str, Path)) or not Path(layer).is_file():
                raise ValueError(f"Missing config layer for {key}: {layer}")
        external = entry.get("external_test_dataset") or []
        if isinstance(external, str):
            external = [external]
        if not isinstance(external, list) or any(
            not isinstance(name, str) for name in external
        ):
            raise ValueError(f"Invalid external_test_dataset for {key}")
        keys.extend(name for name in external if name not in keys)
    if mode == "range":
        print(f"0-{len(DATASETS) - 1}")
    elif mode == "task":
        index = os.environ.get("SLURM_ARRAY_TASK_ID", "")
        if not index.isdecimal() or not 0 <= int(index) < len(DATASETS):
            raise ValueError(f"SLURM_ARRAY_TASK_ID must be in 0-{len(DATASETS) - 1}: {index!r}")
        print(DATASETS[int(index)])
    else:
        if "SLURM_ARRAY_TASK_ID" in os.environ:
            raise ValueError("Use benchmark_model_array.slurm for array jobs")
        print("all")
except (OSError, ValueError, yaml.YAMLError) as exc:
    sys.exit(str(exc))
PY
)

if [[ ${BENCHMARK_MODE} == range ]]; then echo "${TASK}"; exit 0; fi
export PYTHONUNBUFFERED=1
BENCHMARK_COMMAND=("${SEPIA_PYTHON}" -m leaderboard.benchmark --model "${MODEL}" --config_path "${CONFIG}")
if [[ ${TASK} != all ]]; then BENCHMARK_COMMAND+=(--dataset "${TASK}"); fi
srun --ntasks=1 "${BENCHMARK_COMMAND[@]}"
