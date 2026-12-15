#!/usr/bin/env bash
# Index i: the i-th trained dataset and its external tests.
# --array prints 0-(N-1) after preflight; pass resources as sbatch flags.
#SBATCH --job-name=benchmark-model-array
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
BENCHMARK_ARRAY=1
source scripts/benchmark_model.slurm
