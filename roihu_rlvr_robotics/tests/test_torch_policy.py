"""Real PyTorch + Transformers + PEFT LoRA tiny-Qwen2 offline verification tests.

Runs automatically whenever torch, transformers, and peft are installed (including at the start
of `slurm/smoke.sbatch` on CSC Roihu GH200); skipped cleanly on minimal CPU venvs without torch.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from roihu_rlvr_robotics.policy import HFLoRAPolicy, SampledCompletion
from roihu_rlvr_robotics.train import group_advantages


def _make_tiny_qwen2_local_dir(base_dir: Path) -> Path:
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<unk>": 2,
        "{": 3,
        "}": 4,
        "u_ff": 5,
        "i_next": 6,
        "g_nom": 7,
        "cos": 8,
        "theta": 9,
        "clamp": 10,
        "err": 11,
        "dt": 12,
        "user": 13,
        "assistant": 14,
        "system": 15,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    # Explicitly test pad_token == eos_token edge case!
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        eos_token="<eos>",
        pad_token="<eos>",
        unk_token="<unk>",
    )
    cfg = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=1,
    )
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg)
    model_dir = base_dir / "tiny_qwen2"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    return model_dir


def test_tiny_qwen2_padded_parity_grad_sign_and_adapter_reload(tmp_path):
    model_dir = _make_tiny_qwen2_local_dir(tmp_path)
    pol = HFLoRAPolicy(
        str(model_dir),
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        lr=1e-2,
        device="cpu",
        dtype="float32",
        attn_implementation="sdpa",
        attach_lora=True,
        local_files_only=True,
    )

    # 1. Left-padded batch vs independently scored unpadded sequences (including EOS and truncated max-len)
    c1 = SampledCompletion(text="a", termination="stop", prompt_ids=[15, 13, 3], completion_ids=[5, 7, 1])
    c2 = SampledCompletion(text="b", termination="length", prompt_ids=[15, 13, 3, 4, 6], completion_ids=[8, 9, 10, 11, 12])
    mean_b, sum_b, per_b = pol.score_completions([c1, c2], with_grad=False)
    mean_1, sum_1, per_1 = pol.score_completions([c1], with_grad=False)
    mean_2, sum_2, per_2 = pol.score_completions([c2], with_grad=False)

    assert torch.allclose(mean_b[0], mean_1[0], atol=1e-5)
    assert torch.allclose(mean_b[1], mean_2[0], atol=1e-5)
    assert torch.allclose(sum_b[0], sum_1[0], atol=1e-5)
    assert torch.allclose(sum_b[1], sum_2[0], atol=1e-5)
    assert len(per_b[0]) == len(c1.completion_ids)
    assert len(per_b[1]) == len(c2.completion_ids)

    # 2. Sampler vs forward-pass log-prob parity
    msgs = [{"role": "system", "content": "system"}, {"role": "user", "content": "user { u_ff }"}]
    comps = pol.generate_group(msgs, {}, group_size=2, seed=7, max_new_tokens=6, temperature=1.0, return_sampler_logps=True)
    parity = pol.verify_logprob_parity(comps, temperature=1.0)
    assert parity["n_tokens_checked"] > 0
    assert parity["max_abs_diff"] < 1e-4

    # 3. Fixed mixed rewards -> finite grads, intended advantage sign, adapter-only updates, base unchanged
    base_before = {
        k: v.detach().clone()
        for k, v in pol.model.named_parameters()
        if not v.requires_grad
    }
    lora_before = {
        k: v.detach().clone()
        for k, v in pol.model.named_parameters()
        if v.requires_grad
    }

    lp_before, _, _ = pol.score_completions([c1, c2], with_grad=False)
    advs, is_eq = group_advantages([1.0, 0.0])
    assert not is_eq and advs[0] > 0 > advs[1]

    stats = pol.grpo_update_step([c1, c2], advs, kl_beta=0.0, microbatch_size=1)
    assert stats["grad_norm"] > 0.0

    # Frozen base weights strictly unchanged; LoRA adapter weights moved.
    for k, v in pol.model.named_parameters():
        if not v.requires_grad:
            assert torch.equal(v.detach(), base_before[k]), f"frozen param {k} changed!"
    assert any(not torch.equal(v.detach(), lora_before[k]) for k, v in pol.model.named_parameters() if v.requires_grad)

    # Positive-advantage completion log-prob increased relative to negative-advantage completion.
    lp_after, _, _ = pol.score_completions([c1, c2], with_grad=False)
    assert (lp_after[0] - lp_before[0]).item() > (lp_after[1] - lp_before[1]).item()

    # 4. Save & reload adapter -> identical logits within tolerance
    ad_dir = tmp_path / "saved_adapter"
    pol.save_adapter(ad_dir)
    pol_reloaded = HFLoRAPolicy(
        str(model_dir),
        adapter_path=str(ad_dir),
        device="cpu",
        dtype="float32",
        attn_implementation="sdpa",
        attach_lora=False,
        local_files_only=True,
    )
    lp_rel, _, _ = pol_reloaded.score_completions([c1, c2], with_grad=False)
    assert torch.allclose(lp_after, lp_rel, atol=1e-5)
