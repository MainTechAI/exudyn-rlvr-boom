"""Manifest split integrity, zero-leakage allowlist, and fault-family balance tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from roihu_rlvr_robotics.grader import grade_ticket_completion
from roihu_rlvr_robotics.tasks import (
    SPLIT_COUNTS,
    SPLITS,
    TIERS,
    load_split,
    render_prompt,
    write_manifests,
)

MANIFEST_DIR = Path(__file__).resolve().parents[1] / "manifests"


@pytest.fixture(scope="module")
def ensured_manifests():
    if not (MANIFEST_DIR / "train.jsonl").exists():
        write_manifests(MANIFEST_DIR, validate=True)
    return MANIFEST_DIR


def test_split_counts_balance_and_disjoint_seeds(ensured_manifests):
    seen_ids = set()
    seen_seeds = set()
    seen_prompts = set()

    for split in SPLITS:
        tickets = load_split(ensured_manifests, split, "medium")
        assert len(tickets) == SPLIT_COUNTS[split]
        grav = sum(1 for t in tickets if t["fault_type"] == "gravity_hold")
        rev = sum(1 for t in tickets if t["fault_type"] == "reversal_windup")
        assert grav == rev == SPLIT_COUNTS[split] // 2

        for tk in tickets:
            assert tk["ticket_id"] not in seen_ids
            seen_ids.add(tk["ticket_id"])
            for sc in tk["hidden_scenarios"]:
                assert sc["seed"] not in seen_seeds
                seen_seeds.add(sc["seed"])
            msgs = render_prompt(tk)
            user_txt = msgs[1]["content"]
            norm = " ".join(user_txt.split())
            assert norm not in seen_prompts
            seen_prompts.add(norm)


def test_prompt_never_leaks_hidden_scenarios_or_reference(ensured_manifests):
    for split in ("dev", "test"):
        for tier in TIERS:
            tk = load_split(ensured_manifests, split, tier)[0]
            prompt_text = "\n".join(m["content"] for m in render_prompt(tk))
            for sc in tk["hidden_scenarios"]:
                assert sc["scenario_id"] not in prompt_text
            # Medium and hard tiers must never include the exact reference expression verbatim.
            if tier in ("medium", "hard"):
                for ref_expr in tk["reference_patch"].values():
                    if len(ref_expr) > 25:
                        assert ref_expr not in prompt_text


def test_sample_tickets_across_all_splits_and_tiers(ensured_manifests):
    for split in SPLITS:
        for tier in TIERS:
            tk = load_split(ensured_manifests, split, tier)[0]
            ref_res = grade_ticket_completion(json.dumps(tk["reference_patch"]), tk)
            assert ref_res.passed and ref_res.reward == 1.0, (split, tier, ref_res)
            faulty = {k: expr for k, expr in tk["controller_lines"] if k in set(tk["patch_keys"])}
            f_res = grade_ticket_completion(json.dumps(faulty), tk)
            assert not f_res.passed, (split, tier, f_res)
