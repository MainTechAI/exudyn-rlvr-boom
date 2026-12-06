#!/usr/bin/env bash
# Pre-download multiple open-source LLMs to CSC Roihu scratch for offline multi-model benchmarking.
# Run on the login host (`roihu-gpu.csc.fi`) BEFORE submitting `slurm/benchmark.sbatch`.
#
# Usage:
#   export CSC_PROJECT=project_2022968
#   bash roihu_rlvr_robotics/slurm/stage_benchmark_models.sh
#
# Customize the model list with MODELS="repo1 repo2 ...":
#   MODELS="Qwen/Qwen2.5-Coder-3B-Instruct Qwen/Qwen2.5-Coder-7B-Instruct Qwen/Qwen2.5-Coder-14B-Instruct Qwen/Qwen2.5-Coder-32B-Instruct" \
#     bash roihu_rlvr_robotics/slurm/stage_benchmark_models.sh

set -euo pipefail

: "${CSC_PROJECT:?Set CSC_PROJECT=project_2022968 before running}"
USE_VLLM="${USE_VLLM:-1}"
if [[ "${USE_VLLM}" == "1" ]]; then
  BASE_MODULE="${BASE_MODULE:-python-vllm}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_vllm_venv"
else
  BASE_MODULE="${BASE_MODULE:-python-pytorch}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_venv"
fi

SCRATCH_DIR="/scratch/${CSC_PROJECT}/roihu_rlvr_robotics"
HF_CACHE="${SCRATCH_DIR}/hf_cache"
MODELS_ROOT="${SCRATCH_DIR}/models"

DEFAULT_MODELS=(
  "Qwen/Qwen2.5-Coder-3B-Instruct"
  "Qwen/Qwen2.5-Coder-7B-Instruct"
  "Qwen/Qwen2.5-Coder-14B-Instruct"
  "Qwen/Qwen2.5-Coder-32B-Instruct"
)

if [[ -n "${MODELS:-}" ]]; then
  read -r -a MODEL_LIST <<< "${MODELS}"
else
  MODEL_LIST=("${DEFAULT_MODELS[@]}")
fi

mkdir -p "${HF_CACHE}" "${MODELS_ROOT}"

module purge
module load "${BASE_MODULE}"
source "${VENV_DIR}/bin/activate"
export HF_HOME="${HF_CACHE}"

for repo in "${MODEL_LIST[@]}"; do
  name="$(basename "${repo}")"
  dest="${MODELS_ROOT}/${name}"
  echo "=== Staging ${repo} -> ${dest} ==="
  python3 - "${repo}" "${dest}" <<'EOF'
import sys, pathlib
from huggingface_hub import snapshot_download
repo, local_dir = sys.argv[1], sys.argv[2]
path = snapshot_download(repo_id=repo, local_dir=local_dir)
broken = [str(p) for p in pathlib.Path(path).rglob("*") if p.is_symlink() and not p.exists()]
assert not broken, f"Broken symlinks in {path}: {broken}"
print(f"OK: {repo} -> {path}")
EOF
done

echo "=== All benchmark models staged in ${MODELS_ROOT} ==="
ls -lh "${MODELS_ROOT}"
