#!/bin/bash
#SBATCH --job-name=rlvr-boom-prod
#SBATCH --partition=gpumedium
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/prod_%j.out
#SBATCH --error=logs/prod_%j.err
#
# Submit from roihu-gpu.csc.fi AFTER checking smoke_report.json and dev calibration:
#   mkdir -p logs
#   TIER=medium MAX_GROUPS=24 TRAIN_WALL_MIN=60 sbatch --account=project_200xxxx roihu_rlvr_robotics/slurm/production.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

CSC_PROJECT="${SLURM_JOB_ACCOUNT:?Pass --account=project_200xxxx to sbatch}"
USE_VLLM="${USE_VLLM:-1}"
if [[ "${USE_VLLM}" == "1" ]]; then
  BASE_MODULE="${BASE_MODULE:-python-vllm}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_vllm_venv"
  BACKEND="vllm"
  EVAL_EXTRA="--vllm-gpu-mem 0.78"
  TRAIN_EXTRA="--vllm-gpu-mem 0.40"
else
  BASE_MODULE="${BASE_MODULE:-python-pytorch}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_venv"
  BACKEND="hf"
  EVAL_EXTRA=""
  TRAIN_EXTRA=""
fi
SCRATCH_DIR="/scratch/${CSC_PROJECT}/roihu_rlvr_robotics"
MODEL_LOCAL_DIR="${MODEL_LOCAL_DIR:-${SCRATCH_DIR}/models/Qwen2.5-Coder-3B-Instruct}"
RUN_DIR="${SCRATCH_DIR}/runs/prod_${SLURM_JOB_ID}"

TIER="${TIER:-medium}"
MAX_GROUPS="${MAX_GROUPS:-24}"
TRAIN_WALL_MIN="${TRAIN_WALL_MIN:-60}"
GROUP_SIZE="${GROUP_SIZE:-4}"
EVAL_DRAWS="${EVAL_DRAWS:-4}"
WORKERS="${WORKERS:-8}"

mkdir -p "${RUN_DIR}" logs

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

echo "=== Production run ${SLURM_JOB_ID} | backend=${BACKEND} | tier=${TIER} | max_groups=${MAX_GROUPS} | train_wall_min=${TRAIN_WALL_MIN} ==="

# 1. Frozen-harness BASELINE evaluation on locked held-out test split (and separately labeled stress split).
# shellcheck disable=SC2086
srun python3 -m roihu_rlvr_robotics.run eval \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --backend "${BACKEND}" \
  ${EVAL_EXTRA} \
  --model-path "${MODEL_LOCAL_DIR}" \
  --split test \
  --tier "${TIER}" \
  --label base \
  --draws "${EVAL_DRAWS}" \
  --max-new-tokens 192 \
  --temperature 1.0 \
  --seed 2026 \
  --workers "${WORKERS}" \
  --out-jsonl "${RUN_DIR}/eval_test_base.jsonl"

# shellcheck disable=SC2086
srun python3 -m roihu_rlvr_robotics.run eval \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --backend "${BACKEND}" \
  ${EVAL_EXTRA} \
  --model-path "${MODEL_LOCAL_DIR}" \
  --split stress \
  --tier "${TIER}" \
  --label base \
  --draws "${EVAL_DRAWS}" \
  --max-new-tokens 192 \
  --temperature 1.0 \
  --seed 3026 \
  --workers "${WORKERS}" \
  --out-jsonl "${RUN_DIR}/eval_stress_base.jsonl"

# 2. Online single-update group-relative LoRA training on TRAIN split (wall-clock guarded to protect eval time).
# shellcheck disable=SC2086
srun python3 -m roihu_rlvr_robotics.run train \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --backend "${BACKEND}" \
  ${TRAIN_EXTRA} \
  --model-path "${MODEL_LOCAL_DIR}" \
  --tier "${TIER}" \
  --group-size "${GROUP_SIZE}" \
  --groups-per-step 2 \
  --max-groups "${MAX_GROUPS}" \
  --microbatch-size 2 \
  --lora-r 8 \
  --lora-alpha 16 \
  --lr 2e-5 \
  --kl-beta 0.0 \
  --max-new-tokens 192 \
  --temperature 1.0 \
  --checkpoint-every 2 \
  --max-wall-minutes "${TRAIN_WALL_MIN}" \
  --workers "${WORKERS}" \
  --seed 42 \
  --out-dir "${RUN_DIR}/train"

# 3. Frozen-harness ADAPTER evaluation on identical locked test & stress splits (identical seeds & decoding).
# shellcheck disable=SC2086
srun python3 -m roihu_rlvr_robotics.run eval \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --backend "${BACKEND}" \
  ${EVAL_EXTRA} \
  --model-path "${MODEL_LOCAL_DIR}" \
  --adapter-path "${RUN_DIR}/train/adapter_final" \
  --split test \
  --tier "${TIER}" \
  --label adapter \
  --draws "${EVAL_DRAWS}" \
  --max-new-tokens 192 \
  --temperature 1.0 \
  --seed 2026 \
  --workers "${WORKERS}" \
  --out-jsonl "${RUN_DIR}/eval_test_adapter.jsonl"

# shellcheck disable=SC2086
srun python3 -m roihu_rlvr_robotics.run eval \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --backend "${BACKEND}" \
  ${EVAL_EXTRA} \
  --model-path "${MODEL_LOCAL_DIR}" \
  --adapter-path "${RUN_DIR}/train/adapter_final" \
  --split stress \
  --tier "${TIER}" \
  --label adapter \
  --draws "${EVAL_DRAWS}" \
  --max-new-tokens 192 \
  --temperature 1.0 \
  --seed 3026 \
  --workers "${WORKERS}" \
  --out-jsonl "${RUN_DIR}/eval_stress_adapter.jsonl"

# 4. Generate held-out Markdown reports, pure-Python SVG matched traces, and train-only dataset export.
srun python3 -m roihu_rlvr_robotics.run report \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --split test \
  --tier "${TIER}" \
  --base-jsonl "${RUN_DIR}/eval_test_base.jsonl" \
  --adapter-jsonl "${RUN_DIR}/eval_test_adapter.jsonl" \
  --train-traj "${RUN_DIR}/train/train_trajectories.jsonl" \
  --expected-draws "${EVAL_DRAWS}" \
  --out-dir "${RUN_DIR}/report_test"

srun python3 -m roihu_rlvr_robotics.run report \
  --manifest-dir roihu_rlvr_robotics/manifests \
  --split stress \
  --tier "${TIER}" \
  --base-jsonl "${RUN_DIR}/eval_stress_base.jsonl" \
  --adapter-jsonl "${RUN_DIR}/eval_stress_adapter.jsonl" \
  --expected-draws "${EVAL_DRAWS}" \
  --out-dir "${RUN_DIR}/report_stress"

echo "=== Done ==="
echo "Main held-out report: ${RUN_DIR}/report_test/report.md"
echo "Matched Exudyn trace: ${RUN_DIR}/report_test/matched_trace.svg"
echo "Train-only export   : ${RUN_DIR}/report_test/verified_train_repairs.jsonl"
