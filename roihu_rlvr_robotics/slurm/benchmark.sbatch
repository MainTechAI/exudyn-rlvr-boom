#!/bin/bash
#SBATCH --job-name=rlvr-boom-bench
#SBATCH --partition=gpumedium
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/bench_%j.out
#SBATCH --error=logs/bench_%j.err
#
# Evaluate multiple open-source LLMs (+ optional RLVR LoRA adapter) on the exact same frozen
# Exudyn commissioning benchmark (`test` and `stress` splits) and build leaderboard.{md,json,svg}.
#
# Submit from roihu-gpu.csc.fi AFTER staging models with `stage_benchmark_models.sh`:
#   TIER=easy DRAWS=8 \
#     ADAPTER_BASE=Qwen2.5-Coder-3B-Instruct \
#     ADAPTER_PATH=/scratch/project_2022968/roihu_rlvr_robotics/runs/prod_3735906/train/adapter_final \
#     ADAPTER_LABEL=Qwen2.5-Coder-3B-Exudyn-RLVR \
#     sbatch --account=project_2022968 roihu_rlvr_robotics/slurm/benchmark.sbatch
#
# Override the model list (folder names under /scratch/$CSC_PROJECT/roihu_rlvr_robotics/models/):
#   MODEL_NAMES="Qwen2.5-Coder-3B-Instruct Qwen2.5-Coder-7B-Instruct Qwen2.5-Coder-14B-Instruct Qwen2.5-Coder-32B-Instruct"

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

CSC_PROJECT="${SLURM_JOB_ACCOUNT:?Pass --account=project_2022968 to sbatch}"
USE_VLLM="${USE_VLLM:-1}"
if [[ "${USE_VLLM}" == "1" ]]; then
  BASE_MODULE="${BASE_MODULE:-python-vllm}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_vllm_venv"
  BACKEND="vllm"
  EVAL_EXTRA="--vllm-gpu-mem 0.85 --vllm-enforce-eager"
else
  BASE_MODULE="${BASE_MODULE:-python-pytorch}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_venv"
  BACKEND="hf"
  EVAL_EXTRA=""
fi

SCRATCH_DIR="/scratch/${CSC_PROJECT}/roihu_rlvr_robotics"
MODELS_ROOT="${SCRATCH_DIR}/models"
BENCH_DIR="${SCRATCH_DIR}/runs/bench_${SLURM_JOB_ID}"

TIERS="${TIERS:-${TIER:-easy}}"
SPLITS="${SPLITS:-test stress}"
DRAWS="${DRAWS:-8}"
WORKERS="${WORKERS:-8}"

if [[ -n "${MODEL_NAMES:-}" ]]; then
  read -r -a MODELS_ARR <<< "${MODEL_NAMES}"
else
  MODELS_ARR=(
    "Qwen2.5-Coder-3B-Instruct"
    "Qwen2.5-Coder-7B-Instruct"
    "Qwen2.5-Coder-14B-Instruct"
    "Qwen2.5-Coder-32B-Instruct"
  )
fi

mkdir -p "${BENCH_DIR}" logs

module purge
module load "${BASE_MODULE}"
source "${VENV_DIR}/bin/activate"

export HF_HOME="${SCRATCH_DIR}/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_DISABLED=true
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== Exudyn Multi-Model Benchmark ${SLURM_JOB_ID} | backend=${BACKEND} | tiers=${TIERS} | draws=${DRAWS} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Run each model in its own srun invocation so GPU VRAM is 100% freed between models.
for tier in ${TIERS}; do
  for split in ${SPLITS}; do
    seed_val=$([[ "${split}" == "test" ]] && echo 2026 || echo 3026)

    for mname in "${MODELS_ARR[@]}"; do
      mpath="${MODELS_ROOT}/${mname}"
      if [[ ! -d "${mpath}" ]]; then
        echo "SKIP: ${mpath} not found (stage it first with stage_benchmark_models.sh)"
        continue
      fi
      echo "--- Evaluating ${mname} on ${split} (tier=${tier}, draws=${DRAWS}) ---"
      # shellcheck disable=SC2086
      srun python3 -m roihu_rlvr_robotics.run eval \
        --manifest-dir roihu_rlvr_robotics/manifests \
        --backend "${BACKEND}" \
        ${EVAL_EXTRA} \
        --model-path "${mpath}" \
        --split "${split}" \
        --tier "${tier}" \
        --label "${mname}" \
        --draws "${DRAWS}" \
        --max-new-tokens 192 \
        --temperature 1.0 \
        --seed "${seed_val}" \
        --workers "${WORKERS}" \
        --out-jsonl "${BENCH_DIR}/eval_${split}_${tier}_${mname}.jsonl"
    done

    # Optionally include your RLVR-trained LoRA adapter in the exact same leaderboard!
    if [[ -n "${ADAPTER_PATH:-}" && -d "${ADAPTER_PATH}" ]]; then
      abase="${ADAPTER_BASE:-Qwen2.5-Coder-3B-Instruct}"
      alabel="${ADAPTER_LABEL:-${abase}-Exudyn-RLVR}"
      echo "--- Evaluating adapter ${alabel} on ${split} (tier=${tier}, draws=${DRAWS}) ---"
      # shellcheck disable=SC2086
      srun python3 -m roihu_rlvr_robotics.run eval \
        --manifest-dir roihu_rlvr_robotics/manifests \
        --backend "${BACKEND}" \
        ${EVAL_EXTRA} \
        --model-path "${MODELS_ROOT}/${abase}" \
        --adapter-path "${ADAPTER_PATH}" \
        --split "${split}" \
        --tier "${tier}" \
        --label "${alabel}" \
        --draws "${DRAWS}" \
        --max-new-tokens 192 \
        --temperature 1.0 \
        --seed "${seed_val}" \
        --workers "${WORKERS}" \
        --out-jsonl "${BENCH_DIR}/eval_${split}_${tier}_${alabel}.jsonl"
    fi

    echo "--- Building leaderboard for ${split} (tier=${tier}) ---"
    srun python3 -m roihu_rlvr_robotics.run benchmark-summary \
      --manifest-dir roihu_rlvr_robotics/manifests \
      --split "${split}" \
      --tier "${tier}" \
      --results-dir "${BENCH_DIR}" \
      --out-dir "${BENCH_DIR}/leaderboard_${split}_${tier}"
  done
done

echo "=== Benchmark complete ==="
echo "Leaderboards written under: ${BENCH_DIR}/leaderboard_*"
