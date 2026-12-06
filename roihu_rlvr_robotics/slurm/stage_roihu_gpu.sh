#!/usr/bin/env bash
# Stage Python packages, Exudyn (aarch64), and the pinned Qwen2.5-Coder-3B-Instruct snapshot on CSC Roihu.
# IMPORTANT: Run this script on the ARM64 GPU login host `roihu-gpu.csc.fi` (NOT `roihu-cpu.csc.fi`).
#
# Usage:
#   ssh <user>@roihu-gpu.csc.fi
#   export CSC_PROJECT=project_200xxxx
#   export USE_VLLM=1                         # 1 = CSC `python-vllm` (default, faster); 0 = `python-pytorch`
#   bash roihu_rlvr_robotics/slurm/stage_roihu_gpu.sh

set -euo pipefail

: "${CSC_PROJECT:?Set CSC_PROJECT=project_200xxxx before running}"
USE_VLLM="${USE_VLLM:-1}"
if [[ "${USE_VLLM}" == "1" ]]; then
  BASE_MODULE="${BASE_MODULE:-python-vllm}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_vllm_venv"
else
  BASE_MODULE="${BASE_MODULE:-python-pytorch}"
  VENV_DIR="/projappl/${CSC_PROJECT}/roihu_rlvr_venv"
fi
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen2.5-Coder-3B-Instruct}"
MODEL_REV="${MODEL_REV:-main}"  # Recommended: pin exact commit SHA from HF model card before production run

ARCH="$(uname -m)"
if [[ "${ARCH}" != "aarch64" ]]; then
  echo "ERROR: Expected aarch64 (roihu-gpu.csc.fi), got '${ARCH}'. Do NOT stage GH200 wheels from x86_64." >&2
  exit 1
fi

SCRATCH_DIR="/scratch/${CSC_PROJECT}/roihu_rlvr_robotics"
HF_CACHE="${SCRATCH_DIR}/hf_cache"
MODEL_LOCAL_DIR="${SCRATCH_DIR}/models/$(basename "${MODEL_REPO}")"

mkdir -p "${SCRATCH_DIR}" "${HF_CACHE}" "${MODEL_LOCAL_DIR}"

module purge
module load "${BASE_MODULE}"

echo "=== Base module environment ==="
python3 - <<'EOF'
import platform, sys, torch
print("Arch:", platform.machine(), "Python:", sys.version.split()[0])
print("Torch:", torch.__version__, "CUDA compiled:", torch.version.cuda)
for pkg in ("vllm", "transformers", "tokenizers", "safetensors", "peft", "accelerate", "exudyn", "numpy", "pytest"):
    try:
        m = __import__(pkg)
        print(f"  preinstalled {pkg}: {getattr(m, '__version__', 'installed')}")
    except ImportError:
        print(f"  missing {pkg}")
EOF

# Create project venv inheriting CSC's packaged Torch/CUDA without replacing it.
if [[ ! -d "${VENV_DIR}" ]]; then
  python3 -m venv --system-site-packages "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"

# Install only missing/pinned packages (exudyn 1.14.6 has Linux aarch64 CPython 3.12 wheels on PyPI).
# --no-upgrade-strategy=only-if-needed keeps CSC's Torch/CUDA untouched.
pip install --no-cache-dir --upgrade-strategy only-if-needed \
  "exudyn==1.14.6" \
  "peft>=0.13.0" \
  "transformers>=4.46.0" \
  "accelerate>=1.0.0" \
  "huggingface_hub>=0.26.0" \
  "pytest>=8.0.0"

pip check || echo "WARNING: inspect pip check output above before submitting batch jobs"

# Record exact locked package versions & module info.
module list 2>&1 | tee "${SCRATCH_DIR}/staged_modules.txt"
pip freeze > "${SCRATCH_DIR}/staged_requirements_aarch64.txt"

# Verify headless Exudyn solve + real imports + CSC CUDA Torch intact on ARM64 login node.
python3 - <<'EOF'
import exudyn as ex
import peft, transformers, torch
from roihu_rlvr_robotics.plant import PlantParams, ScenarioSpec, simulate_scenario, static_hold_torque

assert torch.version.cuda is not None, f"ERROR: CUDA Torch was overwritten by CPU build ({torch.__file__})"
p = PlantParams(slew_max=1e5)
sc = ScenarioSpec("arm_check", 1, 0.0, 0.0, 0.0, None, 0.0, 0.1, 0.08, 0.01, 0.05, 1.0, None, 0.0, 0.0, 0.0)
u_eq = static_hold_torque(0.0, p, 1.0)
em = simulate_scenario(lambda obs: u_eq, p, sc)
assert em.violation is None and em.final_angle_error < 1e-6, em
print(f"ARM64 preflight OK: exudyn={ex.__version__}, torch={torch.__version__} (cuda={torch.version.cuda}), transformers={transformers.__version__}, peft={peft.__version__}, eq_err={em.final_angle_error:.2e}")
EOF

# Pre-stage complete revision-pinned HF snapshot to scratch (compute jobs run strictly offline).
export HF_HOME="${HF_CACHE}"
python3 - "${MODEL_REPO}" "${MODEL_REV}" "${MODEL_LOCAL_DIR}" <<'EOF'
import sys, pathlib
from huggingface_hub import snapshot_download
repo, rev, local_dir = sys.argv[1], sys.argv[2], sys.argv[3]
path = snapshot_download(repo_id=repo, revision=rev, local_dir=local_dir)
files = sorted(p.name for p in pathlib.Path(path).iterdir())
broken = [str(p) for p in pathlib.Path(path).rglob("*") if p.is_symlink() and not p.exists()]
assert not broken, f"Broken symlinks in staged snapshot: {broken}"
print(f"Staged {repo}@{rev} -> {path} ({len(files)} top-level entries, 0 broken symlinks)")
EOF

echo "=== Staging complete ==="
echo "Next step: sbatch --account=${CSC_PROJECT} roihu_rlvr_robotics/slurm/smoke.sbatch"
