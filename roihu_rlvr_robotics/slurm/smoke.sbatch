#!/bin/bash
#SBATCH --job-name=rlvr-boom-smoke
#SBATCH --partition=gputest
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/smoke_%j.out
#SBATCH --error=logs/smoke_%j.err
#
# Submit from roihu-gpu.csc.fi:
#   mkdir -p logs
#   sbatch --account=project_200xxxx roihu_rlvr_robotics/slurm/smoke.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

CSC_PROJECT="${SLURM_JOB_ACCOUNT:?Pass --account=project_200xxxx to sbatch}"
USE_VLLM="${USE_VLLM:-1}"
if [[ "${USE_VLLM}" == "1" ]]; then
  BASE_MODULE="${BASE_MODULE:-python-vllm}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_vllm_venv"
  BACKEND="vllm"
  EXTRA_FLAGS="--vllm-gpu-mem 0.40 --vllm-enforce-eager"
else
  BASE_MODULE="${BASE_MODULE:-python-pytorch}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_venv"
  BACKEND="hf"
  EXTRA_FLAGS=""
fi
SCRATCH_DIR="/scratch/${CSC_PROJECT}/roihu_rlvr_robotics"
MODEL_LOCAL_DIR="${MODEL_LOCAL_DIR:-${SCRATCH_DIR}/models/Qwen2.5-Coder-3B-Instruct}"
OUT_DIR="${SCRATCH_DIR}/runs/smoke_${SLURM_JOB_ID}"
TIER="${TIER:-medium}"

mkdir -p "${OUT_DIR}" logs

module purge
module load "${BASE_MODULE}"
source "${VENV_DIR}/bin/activate"

# Strict offline reproducibility & single-threaded BLAS in grading workers.
export HF_HOME="${SCRATCH_DIR}/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_DISABLED=true
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "Job ${SLURM_JOB_ID} on $(hostname) ($(uname -m)) | backend=${BACKEND} | module=${BASE_MODULE}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 1. Run fast PyTorch+PEFT+Exudyn unit tests on ARM64/GH200 before spending training time.
srun python3 -m pytest roihu_rlvr_robotics/tests/test_torch_policy.py -q

# 2. Run 15-min smoke preflight: offline load, logprob parity, 1 update, save/reload, budget projection.
# shellcheck disable=SC2086
srun python3 -m roihu_rlvr_robotics.run smoke \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --backend "${BACKEND}" \
  ${EXTRA_FLAGS} \
  --model-path "${MODEL_LOCAL_DIR}" \
  --tier "${TIER}" \
  --group-size 4 \
  --microbatch-size 2 \
  --max-new-tokens 192 \
  --temperature 1.0 \
  --workers 8 \
  --out-dir "${OUT_DIR}"

echo "Smoke report saved to ${OUT_DIR}/smoke_report.json"
