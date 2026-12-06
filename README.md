# exudyn-rlvr-boom

**Simulator-graded RLVR (Reinforcement Learning with Verifiable Rewards) post-training and benchmark suite for robotics controller repair**, built to run on **CSC Roihu (NVIDIA GH200)** with headless **[Exudyn](https://github.com/jgerstmayr/EXUDYN)** multibody dynamics.

## What It Does

An open-source coding LLM (`Qwen/Qwen2.5-Coder-3B-Instruct`, LoRA `r=8`) receives a commissioning ticket describing a faulty sampled-time controller for a gravity-loaded rotary boom, along with an independent diagnostic trace and physical safety limits. The model outputs a structured controller patch, which is graded directly in **real headless Exudyn multibody simulation** across unseen payload masses, target reversals, and timed external tip forces.

The pipeline runs the full loop end to end:

1. **Frozen-harness baseline evaluation** on held-out commissioning tickets (`test`) and overload scenarios (`stress`).
2. **Online on-policy group-relative RLVR** (LoRA updates using group-centered rewards, accelerated by vLLM prefix caching and continuous batching, with PyTorch/SDPA fallback).
3. **Held-out Base vs. Adapter comparison**, exporting a Markdown report (Wilson CIs, hierarchical bootstrap macro delta, hard-violation rate, failure taxonomy), pure-Python SVG angle/torque traces (`matched_trace.svg`), and a train-only verified JSONL dataset (`verified_train_repairs.jsonl`).

## Key Strengths

- **Real multibody physics as the verifier:** Uses headless Exudyn 1.14.6 (`ObjectRigidBody2D`, `ObjectJointRevolute2D`, parallel-axis payload inertia, hinge viscous damping, actuator magnitude & slew-rate limits, and timed downward tip-force disturbances) cross-checked against an independent scalar oracle.
- **Safe on shared HPC without executing arbitrary model Python:** Candidate patches are restricted JSON maps to bounded scalar expressions evaluated by a typed AST interpreter (byte, node, depth, numeric-range, and duplicate-key checks; zero `exec()`/`eval()`).
- **Lexicographic safety-first rewards:** Hard joint/speed/command violations score `0.0`; safe failures earn bounded worst-episode tracking credit (`≤ 0.49`); full passes across all hidden scenarios earn `1.0`. Grader/solver crashes are isolated as `infra_error` with retries rather than polluting rewards.
- **Clean split hygiene & pre-calibrated difficulty:** 48 commissioning tickets (`24 train / 8 dev / 12 locked test / 4 stress`) across two fault families (`gravity_hold`, `reversal_windup`) and three difficulty tiers (`easy`, `medium`, `hard`) with disjoint seeds and allowlisted prompts.
- **Engineered for CSC Roihu GH200 (`aarch64`):** Uses CSC's prebuilt `python-vllm` module (with `$TMPDIR` `LoRARequest` hot-swapping during training) or `python-pytorch` fallback, strictly offline compute jobs (`HF_HUB_OFFLINE=1`), persistent `spawn` CPU grading workers, wall-clock deadline guards, and resumable checkpointing.

## Repository Layout

```text
roihu_rlvr_robotics/
├── plant.py        # Headless Exudyn 1.14.6 rigid boom + scalar regression oracle
├── grader.py       # Bounded JSON-to-expression AST evaluator + spawn GraderPool
├── tasks.py        # Ticket generator, split/feasibility validator, allowlisted prompt renderer
├── policy.py       # HFLoRAPolicy, VLLMLoRAPolicy (prefix caching + LoRA hot-swap), MockPolicy
├── train.py        # On-policy single-update group-relative LoRA trainer with resume
├── report.py       # Held-out Markdown report, SVG matched-trace plot, train-only JSONL export
├── benchmark.py    # Multi-model leaderboard aggregator (pass@1/4/8, safety rate, SVG chart)
├── run.py          # Unified CLI (build-manifests, calibrate, smoke, train, eval, report, benchmark-summary)
├── manifests/      # Frozen train / dev / test / stress JSONL manifests + SHA256 metadata
├── slurm/          # Roihu staging, smoke, production, and sequential/parallel multi-model benchmarks
└── tests/          # Exudyn physics, parser security, manifest hygiene, mock E2E & tiny-Qwen2 tests
```

## Quickstart on CSC Roihu (GH200)

Always stage packages and submit GPU jobs from the **ARM64 GPU login node** (`roihu-gpu.csc.fi`):

```bash
ssh <user>@roihu-gpu.csc.fi
cd /scratch/<project>
git clone https://github.com/Olegario228/exudyn-rlvr-boom.git
cd exudyn-rlvr-boom

# 1. Stage Exudyn (aarch64), PEFT/Transformers, and offline HF model snapshot
export CSC_PROJECT=project_200xxxx
export USE_VLLM=1                    # 1 = CSC `python-vllm` (default); 0 = `python-pytorch`
bash roihu_rlvr_robotics/slurm/stage_roihu_gpu.sh

# 2. 15-minute gputest preflight (unit tests, offline load, log-prob parity, throughput budget)
mkdir -p logs
sbatch --account=${CSC_PROJECT} roihu_rlvr_robotics/slurm/smoke.sbatch

# 3. 120-minute gpumedium run (Base eval -> Online GRPO -> Adapter eval -> Report + SVG)
TIER=easy GROUP_SIZE=8 MAX_GROUPS=160 EVAL_DRAWS=8 TRAIN_WALL_MIN=70 \
  sbatch --account=${CSC_PROJECT} roihu_rlvr_robotics/slurm/production.sbatch
```

## Multi-Model Open-LLM Benchmark (Sequential 1×GH200 or Parallel 4×GH200)

Compare multiple open-source LLMs (plus your trained RLVR LoRA adapter) under identical frozen prompts, decoding, and Exudyn grading:

```bash
# 1. Pre-stage models on roihu-gpu.csc.fi (default: Qwen2.5-Coder 3B, 7B, 14B, 32B; override via MODELS="...")
export CSC_PROJECT=project_200xxxx
bash roihu_rlvr_robotics/slurm/stage_benchmark_models.sh

# 2a. Sequential (1x GH200, one model at a time)
TIER=easy DRAWS=8 \
  ADAPTER_BASE=Qwen2.5-Coder-3B-Instruct \
  ADAPTER_PATH=/scratch/${CSC_PROJECT}/roihu_rlvr_robotics/runs/prod_<JOBID>/train/adapter_final \
  ADAPTER_LABEL=Qwen2.5-Coder-3B-Exudyn-RLVR \
  sbatch --account=${CSC_PROJECT} roihu_rlvr_robotics/slurm/benchmark.sbatch

# 2b. Or Parallel (4x GH200 on 1 node, running 4 models simultaneously)
TIER=easy DRAWS=8 \
  ADAPTER_BASE=Qwen2.5-Coder-3B-Instruct \
  ADAPTER_PATH=/scratch/${CSC_PROJECT}/roihu_rlvr_robotics/runs/prod_<JOBID>/train/adapter_final \
  ADAPTER_LABEL=Qwen2.5-Coder-3B-Exudyn-RLVR \
  sbatch --account=${CSC_PROJECT} roihu_rlvr_robotics/slurm/benchmark_parallel.sbatch
```

Each benchmark run generates `leaderboard.md`, `leaderboard.json`, and `leaderboard.svg` with macro `pass@1` (95% CI), unbiased `pass@4`/`pass@8`, per-fault-type breakdown (`gravity_hold` vs. `reversal_windup`), safety violation rate, and format error rate.

## Local CPU Verification

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest roihu_rlvr_robotics/tests -v
```
