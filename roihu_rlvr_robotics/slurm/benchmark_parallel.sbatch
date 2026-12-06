#!/bin/bash
#SBATCH --job-name=rlvr-boom-bench-par
#SBATCH --partition=gpumedium
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:gh200:4
#SBATCH --output=logs/bench_par_%j.out
#SBATCH --error=logs/bench_par_%j.err
#
# Run up to 4 open-source LLMs (+ optional RLVR LoRA adapter) IN PARALLEL across 4x GH200 GPUs
# on a single Roihu GPU node, then aggregate into leaderboard.{md,json,svg}.
#
# Submit from roihu-gpu.csc.fi AFTER staging models with `stage_benchmark_models.sh`:
#   TIER=easy DRAWS=8 \
#     ADAPTER_BASE=Qwen2.5-Coder-3B-Instruct \
#     ADAPTER_PATH=/scratch/project_2022968/roihu_rlvr_robotics/runs/prod_3735906/train/adapter_final \
#     ADAPTER_LABEL=Qwen2.5-Coder-3B-Exudyn-RLVR \
#     sbatch --account=project_2022968 roihu_rlvr_robotics/slurm/benchmark_parallel.sbatch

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
BENCH_DIR="${SCRATCH_DIR}/runs/bench_par_${SLURM_JOB_ID}"

TIERS="${TIERS:-${TIER:-easy}}"
SPLITS="${SPLITS:-test stress}"
DRAWS="${DRAWS:-8}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-8}"
NUM_GPUS="${NUM_GPUS:-4}"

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

echo "=== Parallel 4xGH200 Benchmark ${SLURM_JOB_ID} | backend=${BACKEND} | tiers=${TIERS} | draws=${DRAWS} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Build list of (label, model_path, adapter_path_or_empty) entries.
ENTRIES=()
for mname in "${MODELS_ARR[@]}"; do
  mpath="${MODELS_ROOT}/${mname}"
  if [[ -d "${mpath}" ]]; then
    ENTRIES+=("${mname}|${mpath}|")
  else
    echo "SKIP: ${mpath} not found (stage it first with stage_benchmark_models.sh)"
  fi
done
if [[ -n "${ADAPTER_PATH:-}" && -d "${ADAPTER_PATH}" ]]; then
  abase="${ADAPTER_BASE:-Qwen2.5-Coder-3B-Instruct}"
  alabel="${ADAPTER_LABEL:-${abase}-Exudyn-RLVR}"
  ENTRIES+=("${alabel}|${MODELS_ROOT}/${abase}|${ADAPTER_PATH}")
fi

# Run entries in parallel waves of NUM_GPUS (1 GH200 per model).
PIDS=()
for idx in "${!ENTRIES[@]}"; do
  IFS='|' read -r label mpath apath <<< "${ENTRIES[$idx]}"
  gpu_id=$((idx % NUM_GPUS))

  (
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
    echo "[GPU ${gpu_id}] Starting ${label}"
    for tier in ${TIERS}; do
      for split in ${SPLITS}; do
        seed_val=$([[ "${split}" == "test" ]] && echo 2026 || echo 3026)
        adapter_args=()
        if [[ -n "${apath}" ]]; then
          adapter_args=(--adapter-path "${apath}")
        fi
        # shellcheck disable=SC2086
        python3 -m roihu_rlvr_robotics.run eval \
          --manifest-dir roihu_rlvr_robotics/manifests \
          --backend "${BACKEND}" \
          ${EVAL_EXTRA} \
          --model-path "${mpath}" \
          "${adapter_args[@]}" \
          --split "${split}" \
          --tier "${tier}" \
          --label "${label}" \
          --draws "${DRAWS}" \
          --max-new-tokens 192 \
          --temperature 1.0 \
          --seed "${seed_val}" \
          --workers "${WORKERS_PER_GPU}" \
          --out-jsonl "${BENCH_DIR}/eval_${split}_${tier}_${label}.jsonl"
      done
    done
    echo "[GPU ${gpu_id}] Finished ${label}"
  ) &
  PIDS+=($!)

  # When a full wave of NUM_GPUS is running, wait before launching the next wave.
  if (( ${#PIDS[@]} >= NUM_GPUS )); then
    for pid in "${PIDS[@]}"; do
      wait "${pid}"
    done
    PIDS=()
  fi
done

for pid in "${PIDS[@]}"; do
  wait "${pid}"
done

# Build leaderboards for every (split, tier).
for tier in ${TIERS}; do
  for split in ${SPLITS}; do
    echo "--- Building leaderboard for ${split} (tier=${tier}) ---"
    python3 -m roihu_rlvr_robotics.run benchmark-summary \
      --manifest-dir roihu_rlvr_robotics/manifests \
      --split "${split}" \
      --tier "${tier}" \
      --results-dir "${BENCH_DIR}" \
      --out-dir "${BENCH_DIR}/leaderboard_${split}_${tier}"
  done
done

echo "=== Parallel benchmark complete ==="
echo "Leaderboards written under: ${BENCH_DIR}/leaderboard_*"
