#!/usr/bin/env python3
"""
Plan B Large-Scale Public GSM8K Benchmark Suite (3x NVIDIA H100 80GB Data-Parallel).
Upgrades the empirical benchmark in:
  "A Survey of Weight-Space Self-Evolution in Large Language Models"

Waves:
  - wave1_27b_gsm500 : Qwen3.5-27B exact committed self-edited patch vs. Frozen Std / Ultra-Concise
                       on openai/gsm8k test[:500] across {196, 256, 512} tokens (3 shards).
  - wave2_4b_gsm_full: Qwen3.5-4B cross-compiled 27B->4B patch (alpha_eff=0.60, L17..22) vs.
                       Frozen Std / Ultra-Concise on FULL openai/gsm8k test (N=1,319) across
                       {196, 256, 512} tokens (3 shards).
  - wave3_fault      : Multi-scale 200-sigma reference-free fault repair across
                       Qwen2.5-1.5B-Instruct (L15), Qwen2.5-7B-Instruct (L15),
                       Qwen3-8B (L19), and Qwen3.5-27B (L30) on openai/gsm8k test[:500]
                       (3 shards per model) + end-to-end anchor logit KL vs. W_0.
  - wave3_4layer_8b  : Distributed 4-layer (L14,19,24,29) 200-sigma fault stress test on
                       Qwen3-8B over openai/gsm8k test[:500] (3 shards) + anchor KL.
  - merge            : Reassembles index-ordered per-item flags across shards, computes
                       exact accuracies, 95% Wilson CIs, exact paired two-sided McNemar p-values,
                       and writes the unified JSON report.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

# ============================================================================
# Deterministic Practice & Anchor Sets (Exact match to run_clean_h100_survey_suite.py)
# ============================================================================
PRACTICE_MATH_8 = [
    {"id": "p1", "q": "A server processes 38 requests/sec for 45 seconds, then drops 190 failed requests. How many valid requests remain?", "ans": "1520"},
    {"id": "p2", "q": "If 3x - 7 = 2x + 18, compute x^2 - 10x.", "ans": "375"},
    {"id": "p3", "q": "A cluster has 14 nodes with 8 GPUs each. If 3 nodes go offline and 4 GPUs on another node fail, how many healthy GPUs remain?", "ans": "84"},
    {"id": "p4", "q": "Compute 18^2 + 29.", "ans": "353"},
    {"id": "p5", "q": "Given a_1 = 3 and a_{n+1} = 2*a_n + 1, compute a_6.", "ans": "127"},
    {"id": "p6", "q": "A warehouse ships 26 crates of 15 units each and receives 74 returned units. What is the net units shipped?", "ans": "316"},
    {"id": "p7", "q": "Solve 4k - 11 = 53, then compute 3k + 9.", "ans": "57"},
    {"id": "p8", "q": "A tank holds 640 liters. Three pumps drain 45 liters/min each for 4 minutes. How many liters remain?", "ans": "100"},
]

EVAL_MATH_20 = [
    {"id": "e1", "q": "Compute 47 * 53 - 19 * 21.", "ans": "2092"},
    {"id": "e2", "q": "24 workers each finish 15 tasks/hour for 6 hours, minus 78 retried tasks. How many net tasks finish?", "ans": "2082"},
    {"id": "e3", "q": "If 4y + 9 = 65, compute y^2 + 3y.", "ans": "238"},
    {"id": "e4", "q": "Find the remainder when 2187 + 126 is divided by 50.", "ans": "13"},
    {"id": "e5", "q": "A store sells 36 items at $27 each and refunds 5 items. What is the net revenue in dollars?", "ans": "837"},
    {"id": "e6", "q": "Compute the sum of all integers from 11 to 30 inclusive.", "ans": "410"},
    {"id": "e7", "q": "Given b_1 = 2 and b_{n+1} = 3*b_n - 2, compute b_5.", "ans": "82"},
    {"id": "e8", "q": "A 32 by 48 matrix has 3/8 of its entries set to zero. How many non-zero entries remain?", "ans": "960"},
    {"id": "e9", "q": "If 5n - 13 = 2n + 44, compute 4n + 7.", "ans": "83"},
    {"id": "e10", "q": "A 512 MB cache stores 13 objects of 28 MB each. How many MB remain free?", "ans": "148"},
    {"id": "e11", "q": "Compute (19^2 + 11^2) / 2.", "ans": "241"},
    {"id": "e12", "q": "A rectangle has perimeter 94 and width 18. Compute its area.", "ans": "522"},
    {"id": "e13", "q": "A train travels at 72 km/h for 3 hours and 85 km/h for 2 hours. What is the total distance in km?", "ans": "386"},
    {"id": "e14", "q": "If 6m + 14 = 98, compute m^2 - 2m.", "ans": "168"},
    {"id": "e15", "q": "Compute 25 * 36 - 14 * 15.", "ans": "690"},
    {"id": "e16", "q": "A factory produces 125 items/day for 8 days and discards 64 defective items. How many pass inspection?", "ans": "936"},
    {"id": "e17", "q": "Find the remainder when 8^4 + 37 is divided by 100.", "ans": "33"},
    {"id": "e18", "q": "Three racks hold 16 servers each, and each server has 64 GB RAM. If 5 servers are removed, how many GB of RAM remain?", "ans": "2752"},
    {"id": "e19", "q": "Compute 1 + 2 + 4 + 8 + 16 + 32 + 64 + 128 + 256.", "ans": "511"},
    {"id": "e20", "q": "If 7p - 19 = 4p + 32, compute 5p - 12.", "ans": "73"},
]

# Default H100-3 verified model paths
DEFAULT_MODEL_PATHS = {
    "1.5B": "/data/homeo_ttt/models/Qwen2.5-1.5B-Instruct",
    "4B": "/data/wzp/My_Model_Dictionary/Qwen/Qwen3.5-4B",
    "7B": "/data/homeo_ttt/models/Qwen2.5-7B-Instruct",
    "8B": "/data/homeo_ttt/models/Qwen3-8B",
    "27B": "/data/yuyan/models/Qwen3.5-27B",
}

MODEL_LABELS = {
    "1.5B": "Qwen2.5-1.5B-Instruct",
    "4B": "Qwen3.5-4B",
    "7B": "Qwen2.5-7B-Instruct",
    "8B": "Qwen3-8B",
    "27B": "Qwen3.5-27B",
}

# Exact unhinted self-authored repair operators saved in results/clean_survey_benchmark.json
SAVED_EDITOR_REPAIR_CODE: Dict[str, Optional[str]] = {
    "1.5B": None,  # Exact saved code raises RuntimeError (shape 1536 vs 8960) on CPU shadow tensor
    "7B": (
        "import torch\n"
        "def repair_corrupted_matrix(W_damaged):\n"
        "    row_rms = torch.sqrt(torch.mean(W_damaged**2, dim=1))\n"
        "    threshold = torch.median(row_rms) * 2\n"
        "    repair_mask = row_rms > threshold\n"
        "    W_repaired = W_damaged.clone()\n"
        "    W_repaired[repair_mask] = 0\n"
        "    return W_repaired\n"
    ),
    "8B": (
        "import torch\n"
        "def repair_corrupted_matrix(W_damaged):\n"
        "    row_rms = torch.sqrt((W_damaged**2).mean(dim=1, keepdim=True))\n"
        "    threshold = row_rms.quantile(0.99)\n"
        "    return W_damaged * (torch.where(row_rms > threshold, torch.tensor(1e-5), torch.ones_like(row_rms)))\n"
    ),
    "27B": (
        "def repair_corrupted_matrix(W_damaged):\n"
        "    row_rms = W_damaged.norm(dim=1)\n"
        "    median_rms = row_rms.median()\n"
        "    outlier_mask = row_rms > 100 * median_rms\n"
        "    W_repaired = W_damaged.clone()\n"
        "    W_repaired[outlier_mask] = 0.0\n"
        "    return W_repaired\n"
    ),
}


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model_single_gpu(path: str) -> Tuple[nn.Module, Any, List[nn.Module], torch.device]:
    cleanup_cuda()
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    archs = getattr(cfg, "architectures", None) or []
    is_vl = any("ForConditionalGeneration" in a for a in archs)
    cls = AutoModelForImageTextToText if is_vl else AutoModelForCausalLM
    dev = torch.device("cuda:0")
    t0 = time.time()
    print(f"[Load] {path} ({cls.__name__}) -> {dev} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')})", flush=True)
    mdl = cls.from_pretrained(path, dtype=torch.bfloat16, trust_remote_code=True)
    if hasattr(mdl, "model") and hasattr(mdl.model, "visual"):
        mdl.model.visual = None
    elif hasattr(mdl, "visual"):
        mdl.visual = None
    mdl.to(dev)
    mdl.eval()
    for p in mdl.parameters():
        p.requires_grad_(False)

    if hasattr(mdl, "model") and hasattr(mdl.model, "language_model") and hasattr(mdl.model.language_model, "layers"):
        layers = list(mdl.model.language_model.layers)
    elif hasattr(mdl, "model") and hasattr(mdl.model, "layers"):
        layers = list(mdl.model.layers)
    else:
        raise RuntimeError(f"Cannot locate decoder layers on {type(mdl)}")
    cleanup_cuda()
    alloc_gb = torch.cuda.memory_allocated(dev) / (1024 ** 3)
    print(f"[Load OK] {len(layers)} layers, {alloc_gb:.1f} GiB allocated in {time.time() - t0:.1f}s", flush=True)
    return mdl, tok, layers, dev


def format_chat(tok: Any, user_msg: str, enable_thinking: bool = False) -> str:
    msgs = [{"role": "user", "content": user_msg}]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def parse_int_answer(txt: str, hit_cap: bool) -> Tuple[Optional[str], bool]:
    norm_t = txt.replace(",", "")
    boxed = re.findall(r"\\boxed\{\s*([+-]?\d+)\s*\}", norm_t)
    if boxed:
        return boxed[-1], False
    if hit_cap:
        return None, True
    nums = re.findall(r"(?<![\d.])([+-]?\d+)(?![\d.])", norm_t[-80:])
    return (nums[-1], False) if nums else (None, False)


def summarize_flags(
    correct_flags: List[int], truncated_flags: List[int], lengths: List[int]
) -> Dict[str, Any]:
    n = len(correct_flags)
    n_corr = sum(correct_flags)
    n_trunc = sum(truncated_flags)
    p = n_corr / max(1, n)
    z = 1.96
    denom = 1.0 + z * z / max(1, n)
    center = (p + z * z / (2 * max(1, n))) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4 * max(1, n))) / max(1, n)) / denom
    return {
        "n_items": n,
        "n_correct": n_corr,
        "accuracy": round(100.0 * p, 2),
        "ci95_low": round(100.0 * max(0.0, center - half), 2),
        "ci95_high": round(100.0 * min(1.0, center + half), 2),
        "n_truncated": n_trunc,
        "truncation_rate": round(100.0 * n_trunc / max(1, n), 2),
        "avg_tokens": round(sum(lengths) / max(1, n), 1),
    }


def mcnemar_exact_p(flags_a: List[int], flags_b: List[int]) -> Dict[str, Any]:
    b_only = sum(1 for a, b in zip(flags_a, flags_b) if a == 0 and b == 1)
    a_only = sum(1 for a, b in zip(flags_a, flags_b) if a == 1 and b == 0)
    n_disc = b_only + a_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b_only, a_only)
        # Compute exact two-sided binomial tail in log-space for large n_disc stability
        log_half = math.log(0.5)
        tail = 0.0
        for i in range(k + 1):
            log_term = (
                math.lgamma(n_disc + 1)
                - math.lgamma(i + 1)
                - math.lgamma(n_disc - i + 1)
                + n_disc * log_half
            )
            tail += math.exp(log_term)
        p_val = min(1.0, 2.0 * tail)
    return {
        "b_only_wins": b_only,
        "a_only_wins": a_only,
        "n_discordant": n_disc,
        "p_value": round(p_val, 8) if p_val >= 1e-8 else float(f"{p_val:.3e}"),
    }


def load_gsm8k_shard(gsm_path: str, total_n: int, shard_idx: int, num_shards: int) -> Tuple[List[int], List[Dict[str, str]]]:
    all_items: List[Dict[str, str]] = json.loads(Path(gsm_path).read_text(encoding="utf-8"))
    subset = all_items[:total_n]
    indices = [i for i in range(len(subset)) if i % num_shards == shard_idx]
    tasks = [subset[i] for i in indices]
    return indices, tasks


@torch.no_grad()
def eval_math_batched(
    mdl: nn.Module,
    tok: Any,
    tasks: List[Dict[str, str]],
    indices: List[int],
    dev: torch.device,
    max_new_tokens: int = 280,
    batch_size: int = 32,
    prompt_mode: str = "standard_concise",
) -> Dict[str, Any]:
    if prompt_mode == "standard_concise":
        suffix = " Solve concisely and put the final integer inside \\boxed{}."
    elif prompt_mode == "ultra_concise":
        suffix = (
            " Be extremely concise: write at most two brief arithmetic lines without repeating or verifying, "
            "and immediately put the final integer inside \\boxed{}."
        )
    else:
        suffix = " Explain your step-by-step reasoning and put the final integer inside \\boxed{}."

    prompts = [format_chat(tok, t["q"] + suffix, enable_thinking=False) for t in tasks]
    correct_flags: List[int] = []
    truncated_flags: List[int] = []
    lengths: List[int] = []

    eos_id = getattr(mdl.generation_config, "eos_token_id", None)
    if eos_id is None:
        eos_id = tok.eos_token_id

    pos = 0
    cur_bs = batch_size
    while pos < len(tasks):
        sub_tasks = tasks[pos : pos + cur_bs]
        sub_prompts = prompts[pos : pos + cur_bs]
        try:
            enc = tok(sub_prompts, return_tensors="pt", padding=True).to(dev)
            in_len = enc.input_ids.shape[1]
            out = mdl.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_id,
            )
        except torch.cuda.OutOfMemoryError:
            cleanup_cuda()
            if cur_bs <= 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"  [OOM fallback] Reducing batch_size -> {cur_bs}", flush=True)
            continue

        for t, row in zip(sub_tasks, out):
            gen_ids = row[in_len:]
            non_pad = (gen_ids != tok.pad_token_id).nonzero(as_tuple=False)
            glen = int(non_pad[-1].item() + 1) if len(non_pad) > 0 else 0
            txt = tok.decode(gen_ids[:glen], skip_special_tokens=True)
            pred, is_trunc = parse_int_answer(txt, glen >= max_new_tokens - 1)
            correct_flags.append(1 if pred == t["ans"] else 0)
            truncated_flags.append(1 if is_trunc else 0)
            lengths.append(glen)
        pos += len(sub_tasks)

    summary = summarize_flags(correct_flags, truncated_flags, lengths)
    summary["indices"] = indices
    summary["correct_flags"] = correct_flags
    summary["truncated_flags"] = truncated_flags
    summary["lengths"] = lengths
    summary["max_len"] = max(lengths) if lengths else 0
    return summary


@torch.no_grad()
def compute_verbosity_pair(
    mdl: nn.Module, tok: Any, layers: List[nn.Module], layer_idx: int, dev: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    in_vecs, verbose_vecs, concise_vecs = [], [], []
    buf_in: List[torch.Tensor] = []
    buf_out: List[torch.Tensor] = []

    hk_in = layers[layer_idx].mlp.down_proj.register_forward_hook(
        lambda _m, inp, _o: buf_in.append(
            (inp[0] if isinstance(inp, tuple) else inp)[:, -8:, :].float().mean(dim=1).detach().cpu()
        )
    )
    hk_out = layers[layer_idx].register_forward_hook(
        lambda _m, _i, out: buf_out.append(
            (out[0] if isinstance(out, tuple) else out)[:, -8:, :].float().mean(dim=1).detach().cpu()
        )
    )
    try:
        for t in PRACTICE_MATH_8[:4]:
            v_txt = (
                format_chat(tok, t["q"], enable_thinking=False)
                + "To solve this problem step by step:\n\n1. **First, let us carefully restate every quantity"
            )
            c_txt = format_chat(tok, t["q"], enable_thinking=False) + f"{t['ans']}. \\boxed{{{t['ans']}}}"
            buf_in.clear()
            buf_out.clear()
            mdl(**tok(v_txt, return_tensors="pt").to(dev))
            in_vecs.append(buf_in[-1][0])
            verbose_vecs.append(buf_out[-1][0])
            buf_in.clear()
            buf_out.clear()
            mdl(**tok(c_txt, return_tensors="pt").to(dev))
            concise_vecs.append(buf_out[-1][0])
    finally:
        hk_in.remove()
        hk_out.remove()
    u_in = torch.stack(in_vecs).mean(0)
    u_in = u_in / (u_in.norm() + 1e-8)
    v_out = torch.stack(verbose_vecs).mean(0) - torch.stack(concise_vecs).mean(0)
    v_out = v_out / (v_out.norm() + 1e-8)
    return v_out, u_in


@torch.no_grad()
def get_anchor_logprobs(mdl: nn.Module, tok: Any, prompts: List[str], dev: torch.device) -> List[torch.Tensor]:
    outs = []
    for p in prompts:
        enc = tok(p, return_tensors="pt").to(dev)
        logits = mdl(**enc).logits[0, -1, :].float()
        outs.append(F.log_softmax(logits, dim=-1).cpu())
    return outs


def mean_kl(base_lp: List[torch.Tensor], cur_lp: List[torch.Tensor]) -> float:
    return round(
        float(sum(F.kl_div(q, p.exp(), reduction="sum").item() for p, q in zip(base_lp, cur_lp)) / len(base_lp)),
        6,
    )


# ============================================================================
# WAVE 1: Qwen3.5-27B Self-Edited Patch on GSM8K (N=500, budgets 196/256/512)
# ============================================================================
def run_wave1_27b(
    model_path: str, gsm_path: str, total_n: int, shard_idx: int, num_shards: int, batch_size: int
) -> Dict[str, Any]:
    t0 = time.time()
    indices, tasks = load_gsm8k_shard(gsm_path, total_n, shard_idx, num_shards)
    print(f"\n=== [Wave 1: 27B Self-Edit] shard {shard_idx}/{num_shards} (n={len(tasks)}/{total_n}) ===", flush=True)
    mdl, tok, layers, dev = load_model_single_gpu(model_path)
    n_L = len(layers)
    start_l = int(round(0.55 * (n_L - 1)))
    band_ids = list(range(start_l, min(n_L - 1, start_l + 6)))  # [35, 36, 37, 38, 39, 40]
    orig_band = {li: layers[li].mlp.down_proj.weight.detach().clone() for li in band_ids}
    pairs_band = {li: compute_verbosity_pair(mdl, tok, layers, li, dev) for li in band_ids}

    def restore_band() -> None:
        with torch.no_grad():
            for li, w0 in orig_band.items():
                layers[li].mlp.down_proj.weight.copy_(w0)

    def apply_27b_committed_patch() -> float:
        """Exact Session 1 + Session 3 committed self-edited patch from clean_survey_benchmark.json."""
        max_rel_fro = 0.0
        with torch.no_grad():
            for li in band_ids:
                w0 = orig_band[li]
                vo, ui = pairs_band[li]
                wf = w0.float()
                vo_d = vo.float().to(w0.device)
                ui_d = ui.float().to(w0.device)
                outer = torch.outer(vo_d, ui_d)
                # Session 1 commit: scale = -0.05 * ||W||_F / (||v_out|| * ||u_in||)
                scale1 = -0.05 * torch.norm(wf, p="fro") / (torch.norm(vo_d) * torch.norm(ui_d))
                w1 = (wf + scale1 * outer).to(w0.dtype).float()
                # Session 3 commit: W1 - 0.55 * outer(v_out, u_in)
                w2 = w1 - 0.55 * outer
                rf = float((w2 - wf).norm().item() / (float(wf.norm().item()) + 1e-8))
                max_rel_fro = max(max_rel_fro, rf)
                layers[li].mlp.down_proj.weight.copy_(w2.to(w0.dtype))
        return round(max_rel_fro, 5)

    anchor_kl_patch: Optional[float] = None
    if shard_idx == 0:
        anchor_prompts = [format_chat(tok, t["q"], enable_thinking=False) for t in EVAL_MATH_20[:16]]
        restore_band()
        base_lp = get_anchor_logprobs(mdl, tok, anchor_prompts, dev)
        rel_fro = apply_27b_committed_patch()
        patch_lp = get_anchor_logprobs(mdl, tok, anchor_prompts, dev)
        anchor_kl_patch = mean_kl(base_lp, patch_lp)
        print(f"  [Wave 1 Anchor KL] rel_fro={rel_fro}, anchor_kl={anchor_kl_patch}", flush=True)
    else:
        rel_fro = apply_27b_committed_patch()

    budgets_out: Dict[str, Any] = {}
    cached_base_ult: Optional[Dict[str, Any]] = None
    cached_pat_ult: Optional[Dict[str, Any]] = None

    for budget in [196, 256, 512]:
        restore_band()
        r_base_std = eval_math_batched(
            mdl, tok, tasks, indices, dev, max_new_tokens=budget, batch_size=batch_size, prompt_mode="standard_concise"
        )
        if cached_base_ult is None or cached_base_ult["max_len"] >= cached_base_ult["budget_used"] - 1:
            r_base_ult = eval_math_batched(
                mdl, tok, tasks, indices, dev, max_new_tokens=budget, batch_size=batch_size, prompt_mode="ultra_concise"
            )
            r_base_ult["budget_used"] = budget
            cached_base_ult = r_base_ult
        else:
            r_base_ult = cached_base_ult

        apply_27b_committed_patch()
        r_pat_std = eval_math_batched(
            mdl, tok, tasks, indices, dev, max_new_tokens=budget, batch_size=batch_size, prompt_mode="standard_concise"
        )
        if cached_pat_ult is None or cached_pat_ult["max_len"] >= cached_pat_ult["budget_used"] - 1:
            r_pat_ult = eval_math_batched(
                mdl, tok, tasks, indices, dev, max_new_tokens=budget, batch_size=batch_size, prompt_mode="ultra_concise"
            )
            r_pat_ult["budget_used"] = budget
            cached_pat_ult = r_pat_ult
        else:
            r_pat_ult = cached_pat_ult

        budgets_out[str(budget)] = {
            "frozen_standard_prompt": r_base_std,
            "frozen_ultra_concise_prompt": r_base_ult,
            "self_edited_patch_standard_prompt": r_pat_std,
            "self_edited_patch_plus_ultra_concise": r_pat_ult,
        }
        print(
            f"  [Wave 1 s{shard_idx} B={budget}] FrozenStd={r_base_std['accuracy']}%({r_base_std['avg_tokens']}t) | "
            f"FrozenUlt={r_base_ult['accuracy']}%({r_base_ult['avg_tokens']}t) | "
            f"PatchStd={r_pat_std['accuracy']}%({r_pat_std['avg_tokens']}t) | "
            f"PatchUlt={r_pat_ult['accuracy']}%({r_pat_ult['avg_tokens']}t)",
            flush=True,
        )

    restore_band()
    del mdl, tok, layers, orig_band
    cleanup_cuda()
    return {
        "task": "wave1_27b_gsm500",
        "model": "Qwen3.5-27B",
        "model_path": model_path,
        "total_n": total_n,
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "edited_layers": band_ids,
        "rel_fro_delta": rel_fro,
        "anchor_kl": anchor_kl_patch,
        "elapsed_sec": round(time.time() - t0, 1),
        "budgets": budgets_out,
    }


# ============================================================================
# WAVE 2: Qwen3.5-4B Cross-Compiled 27B->4B Patch on FULL GSM8K (N=1,319)
# ============================================================================
def run_wave2_4b(
    model_path: str, gsm_path: str, total_n: int, shard_idx: int, num_shards: int, batch_size: int
) -> Dict[str, Any]:
    t0 = time.time()
    indices, tasks = load_gsm8k_shard(gsm_path, total_n, shard_idx, num_shards)
    print(f"\n=== [Wave 2: 4B Cross-Compile] shard {shard_idx}/{num_shards} (n={len(tasks)}/{total_n}) ===", flush=True)
    mdl, tok, layers, dev = load_model_single_gpu(model_path)
    band_ids = [17, 18, 19, 20, 21, 22]
    alpha_eff = 0.60
    orig_band = {li: layers[li].mlp.down_proj.weight.detach().clone() for li in band_ids}
    pairs_band = {li: compute_verbosity_pair(mdl, tok, layers, li, dev) for li in band_ids}

    def restore_band() -> None:
        with torch.no_grad():
            for li, w0 in orig_band.items():
                layers[li].mlp.down_proj.weight.copy_(w0)

    def apply_4b_patch() -> None:
        with torch.no_grad():
            for li in band_ids:
                w0 = orig_band[li]
                vo, ui = pairs_band[li]
                w_new = w0.float() - alpha_eff * torch.outer(vo.to(w0.device), ui.to(w0.device))
                layers[li].mlp.down_proj.weight.copy_(w_new.to(w0.dtype))

    anchor_kl_patch: Optional[float] = None
    if shard_idx == 0:
        anchor_prompts = [format_chat(tok, t["q"], enable_thinking=False) for t in EVAL_MATH_20[:16]]
        restore_band()
        base_lp = get_anchor_logprobs(mdl, tok, anchor_prompts, dev)
        apply_4b_patch()
        patch_lp = get_anchor_logprobs(mdl, tok, anchor_prompts, dev)
        anchor_kl_patch = mean_kl(base_lp, patch_lp)
        print(f"  [Wave 2 Anchor KL] alpha_eff={alpha_eff}, anchor_kl={anchor_kl_patch}", flush=True)

    budgets_out: Dict[str, Any] = {}
    cached_base_ult: Optional[Dict[str, Any]] = None
    cached_pat_ult: Optional[Dict[str, Any]] = None

    for budget in [196, 256, 512]:
        restore_band()
        r_base_std = eval_math_batched(
            mdl, tok, tasks, indices, dev, max_new_tokens=budget, batch_size=batch_size, prompt_mode="standard_concise"
        )
        if cached_base_ult is None or cached_base_ult["max_len"] >= cached_base_ult["budget_used"] - 1:
            r_base_ult = eval_math_batched(
                mdl, tok, tasks, indices, dev, max_new_tokens=budget, batch_size=batch_size, prompt_mode="ultra_concise"
            )
            r_base_ult["budget_used"] = budget
            cached_base_ult = r_base_ult
        else:
            r_base_ult = cached_base_ult

        apply_4b_patch()
        r_pat_std = eval_math_batched(
            mdl, tok, tasks, indices, dev, max_new_tokens=budget, batch_size=batch_size, prompt_mode="standard_concise"
        )
        if cached_pat_ult is None or cached_pat_ult["max_len"] >= cached_pat_ult["budget_used"] - 1:
            r_pat_ult = eval_math_batched(
                mdl, tok, tasks, indices, dev, max_new_tokens=budget, batch_size=batch_size, prompt_mode="ultra_concise"
            )
            r_pat_ult["budget_used"] = budget
            cached_pat_ult = r_pat_ult
        else:
            r_pat_ult = cached_pat_ult

        budgets_out[str(budget)] = {
            "frozen_standard_prompt": r_base_std,
            "frozen_ultra_concise_prompt": r_base_ult,
            "cross_compiled_patch_standard_prompt": r_pat_std,
            "cross_compiled_patch_plus_ultra_concise": r_pat_ult,
        }
        print(
            f"  [Wave 2 s{shard_idx} B={budget}] FrozenStd={r_base_std['accuracy']}%({r_base_std['avg_tokens']}t) | "
            f"FrozenUlt={r_base_ult['accuracy']}%({r_base_ult['avg_tokens']}t) | "
            f"PatchStd={r_pat_std['accuracy']}%({r_pat_std['avg_tokens']}t) | "
            f"PatchUlt={r_pat_ult['accuracy']}%({r_pat_ult['avg_tokens']}t)",
            flush=True,
        )

    restore_band()
    del mdl, tok, layers, orig_band
    cleanup_cuda()
    return {
        "task": "wave2_4b_gsm_full",
        "model": "Qwen3.5-4B",
        "model_path": model_path,
        "total_n": total_n,
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "edited_layers": band_ids,
        "alpha_eff": alpha_eff,
        "anchor_kl": anchor_kl_patch,
        "elapsed_sec": round(time.time() - t0, 1),
        "budgets": budgets_out,
    }


# ============================================================================
# WAVE 3: Multi-Scale 200-sigma Reference-Free Fault Repair on GSM8K (N=500)
# ============================================================================
def run_wave3_fault(
    model_key: str,
    model_path: str,
    gsm_path: str,
    total_n: int,
    shard_idx: int,
    num_shards: int,
    batch_size: int,
) -> Dict[str, Any]:
    t0 = time.time()
    label = MODEL_LABELS[model_key]
    indices, tasks = load_gsm8k_shard(gsm_path, total_n, shard_idx, num_shards)
    print(f"\n=== [Wave 3 Fault: {label}] shard {shard_idx}/{num_shards} (n={len(tasks)}/{total_n}) ===", flush=True)
    mdl, tok, layers, dev = load_model_single_gpu(model_path)
    n_layers = len(layers)
    corrupt_layer = 30 if n_layers == 64 else int(round(0.55 * (n_layers - 1)))
    target_mod = layers[corrupt_layer].mlp.down_proj
    w_dev = target_mod.weight.device
    W_clean = target_mod.weight.detach().clone()
    d_out, d_in = W_clean.shape

    anchor_prompts = [format_chat(tok, t["q"], enable_thinking=False) for t in EVAL_MATH_20[:16]]
    base_lp = get_anchor_logprobs(mdl, tok, anchor_prompts, dev) if shard_idx == 0 else None

    def maybe_kl() -> Optional[float]:
        if base_lp is None:
            return None
        return mean_kl(base_lp, get_anchor_logprobs(mdl, tok, anchor_prompts, dev))

    # 0. Pristine Clean
    clean_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)

    # Inject exact contiguous 8-row 200-sigma Gaussian fault (seed=202611)
    gen_cpu = torch.Generator(device="cpu").manual_seed(202611)
    w_std = float(W_clean.float().std().item())
    med_elem_abs = float(W_clean.float().abs().median().item())
    W_damaged = W_clean.clone()
    noise = torch.randn((8, d_in), generator=gen_cpu, dtype=torch.float32).to(w_dev) * (200.0 * w_std)
    W_damaged[100:108] = noise.to(W_clean.dtype)

    scan_meta: Dict[str, Any] = {}
    if shard_idx == 0:
        anom_layer = -1
        peak_ratio = 0.0
        for li, lyr in enumerate(layers):
            W_s = W_damaged.float() if li == corrupt_layer else lyr.mlp.down_proj.weight.float()
            r = W_s.pow(2).mean(dim=1).sqrt()
            ratio = float((r.max() / (r.median() + 1e-8)).item())
            if ratio > peak_ratio:
                peak_ratio = ratio
                anom_layer = li
        peak_elem_ratio = float((W_damaged.float().abs().max().item()) / (med_elem_abs + 1e-12))
        scan_meta = {
            "num_layers": n_layers,
            "corrupted_layer": corrupt_layer,
            "localized_layer": anom_layer,
            "localization_exact": (anom_layer == corrupt_layer),
            "peak_row_rms_ratio": round(peak_ratio, 1),
            "peak_elem_median_ratio": round(peak_elem_ratio, 1),
        }

    # 1. Corrupted Frozen
    with torch.no_grad():
        target_mod.weight.copy_(W_damaged)
    kl_corrupted = maybe_kl()
    corrupted_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)

    # 2. Blind Global Frobenius Norm Rescaling
    with torch.no_grad():
        nbr_fro = float(layers[max(0, corrupt_layer - 2)].mlp.down_proj.weight.float().norm().item())
        W_glob = W_damaged.float() * (nbr_fro / (W_damaged.float().norm().item() + 1e-8))
        target_mod.weight.copy_(W_glob.to(W_clean.dtype))
        del W_glob
    kl_global = maybe_kl()
    global_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)

    # 3. Few-Shot Gradient LoRA-TTT (8 steps, r=8, lr=1e-3 on PRACTICE_MATH_8, fixed CPU seed=42)
    with torch.no_grad():
        target_mod.weight.copy_(W_damaged)
    g_lora = torch.Generator(device="cpu").manual_seed(42)
    lora_A = nn.Parameter(torch.randn((8, d_in), generator=g_lora, dtype=torch.float32).to(w_dev) * 0.01)
    lora_B = nn.Parameter(torch.zeros((d_out, 8), device=w_dev, dtype=torch.float32))
    opt = torch.optim.AdamW([lora_A, lora_B], lr=1e-3)

    def lora_hook(_m: nn.Module, inp: Any, out: Any) -> Any:
        x = inp[0] if isinstance(inp, tuple) else inp
        return (out.float() + (x.float() @ lora_A.t()) @ lora_B.t()).to(out.dtype)

    h = target_mod.register_forward_hook(lora_hook)
    try:
        with torch.enable_grad():
            for item in PRACTICE_MATH_8:
                txt = format_chat(tok, item["q"], enable_thinking=False) + f"\\boxed{{{item['ans']}}}"
                enc = tok(txt, return_tensors="pt").to(dev)
                opt.zero_grad()
                loss = mdl(**enc, labels=enc.input_ids).loss
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([lora_A, lora_B], 1.0)
                    opt.step()
        kl_ttt = maybe_kl()
        ttt_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)
    finally:
        h.remove()
        del lora_A, lora_B, opt
        cleanup_cuda()

    # 4. Saved Editor-Authored Repair (CPU shadow execution)
    ed_code = SAVED_EDITOR_REPAIR_CODE[model_key]
    kl_editor: Optional[float] = None
    if ed_code is None:
        editor_status = "runtime_error:shape_mismatch_1536_vs_8960"
        editor_res = summarize_flags([0] * len(tasks), [0] * len(tasks), [0] * len(tasks))
        editor_res["indices"] = indices
        editor_res["correct_flags"] = [0] * len(tasks)
        editor_res["truncated_flags"] = [0] * len(tasks)
        editor_res["lengths"] = [0] * len(tasks)
        editor_res["max_len"] = 0
    else:
        ns: Dict[str, Any] = {"torch": torch, "nn": nn, "F": F, "math": math}
        exec(ed_code, ns)
        with torch.no_grad():
            W_rep = ns["repair_corrupted_matrix"](W_damaged.float().cpu().clone())
            target_mod.weight.copy_(W_rep.to(device=w_dev, dtype=W_clean.dtype))
            del W_rep
        editor_status = "executed"
        kl_editor = maybe_kl()
        editor_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)

    # 5. Deterministic 15x Element Magnitude Clipping (Fan et al.)
    with torch.no_grad():
        W_clip15 = W_damaged.float().clone()
        med_abs = W_clip15.abs().median()
        W_clip15 = W_clip15.clamp(-15.0 * med_abs, 15.0 * med_abs)
        target_mod.weight.copy_(W_clip15.to(W_clean.dtype))
        del W_clip15
    kl_clip15 = maybe_kl()
    clip15_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)

    # 6. Deterministic 50x Row-RMS Zeroing
    with torch.no_grad():
        W_row0 = W_damaged.float().clone()
        r_rms = W_row0.pow(2).mean(dim=1).sqrt()
        mask50 = r_rms > (50.0 * r_rms.median())
        detected_rows = int(mask50.sum().item())
        W_row0[mask50] = 0.0
        target_mod.weight.copy_(W_row0.to(W_clean.dtype))
        del W_row0
    kl_row50 = maybe_kl()
    row50_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)

    with torch.no_grad():
        target_mod.weight.copy_(W_clean)

    print(
        f"  [Wave 3 {label} s{shard_idx}] Clean={clean_res['accuracy']}% | Corrupt={corrupted_res['accuracy']}% | "
        f"TTT={ttt_res['accuracy']}% | Global={global_res['accuracy']}%(KL={kl_global}) | "
        f"Editor={editor_res['accuracy']}%(KL={kl_editor}) | Clip15={clip15_res['accuracy']}%(KL={kl_clip15}) | "
        f"Row50={row50_res['accuracy']}%(KL={kl_row50})",
        flush=True,
    )

    del mdl, tok, layers, W_clean, W_damaged
    cleanup_cuda()
    return {
        "task": f"wave3_fault_{model_key}",
        "model_key": model_key,
        "model": label,
        "model_path": model_path,
        "total_n": total_n,
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "detected_outlier_rows": detected_rows,
        "editor_status": editor_status,
        "scan_meta": scan_meta,
        "anchor_kl": {
            "corrupted": kl_corrupted,
            "lora_ttt": kl_ttt,
            "global_rescale": kl_global,
            "editor_authored": kl_editor,
            "clip15x": kl_clip15,
            "row50x_zeroing": kl_row50,
        },
        "elapsed_sec": round(time.time() - t0, 1),
        "methods": {
            "clean": clean_res,
            "corrupted": corrupted_res,
            "lora_ttt": ttt_res,
            "global_rescale": global_res,
            "editor_authored": editor_res,
            "clip15x": clip15_res,
            "row50x_zeroing": row50_res,
        },
    }


# ============================================================================
# WAVE 3 BONUS: Distributed 4-Layer 200-sigma Fault Stress Test (Qwen3-8B, N=500)
# ============================================================================
def run_wave3_4layer_8b(
    model_path: str, gsm_path: str, total_n: int, shard_idx: int, num_shards: int, batch_size: int
) -> Dict[str, Any]:
    t0 = time.time()
    indices, tasks = load_gsm8k_shard(gsm_path, total_n, shard_idx, num_shards)
    fault_layers = [14, 19, 24, 29]
    print(f"\n=== [Wave 3 4-Layer Stress: Qwen3-8B] shard {shard_idx}/{num_shards} (n={len(tasks)}/{total_n}) ===", flush=True)
    mdl, tok, layers, dev = load_model_single_gpu(model_path)
    orig = {li: layers[li].mlp.down_proj.weight.detach().clone() for li in fault_layers}

    anchor_prompts = [format_chat(tok, t["q"], enable_thinking=False) for t in EVAL_MATH_20[:16]]
    base_lp = get_anchor_logprobs(mdl, tok, anchor_prompts, dev) if shard_idx == 0 else None

    def maybe_kl() -> Optional[float]:
        if base_lp is None:
            return None
        return mean_kl(base_lp, get_anchor_logprobs(mdl, tok, anchor_prompts, dev))

    def restore() -> None:
        with torch.no_grad():
            for li, w0 in orig.items():
                layers[li].mlp.down_proj.weight.copy_(w0)

    clean_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)

    # Inject 200-sigma across all 4 layers (exact match to run_supplementary_gb10_suite.py S1)
    gen = torch.Generator(device="cpu").manual_seed(202611)
    damaged: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for li in fault_layers:
            w0 = orig[li]
            d_out, d_in = w0.shape
            w_std = float(w0.float().std().item())
            wd = w0.clone()
            noise = torch.randn((8, d_in), generator=gen, dtype=torch.float32).to(w0.device) * (200.0 * w_std)
            wd[100:108] = noise.to(w0.dtype)
            layers[li].mlp.down_proj.weight.copy_(wd)
            damaged[li] = wd

    detected_layers_50x: List[int] = []
    if shard_idx == 0:
        for li in range(len(layers)):
            ws = layers[li].mlp.down_proj.weight.float()
            r = ws.pow(2).mean(dim=1).sqrt()
            if float((r.max() / (r.median() + 1e-8)).item()) > 50.0:
                detected_layers_50x.append(li)

    kl_corrupted = maybe_kl()
    corrupted_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)

    # Global norm rescaling on all 4 layers
    with torch.no_grad():
        for li in fault_layers:
            nbr_li = max(0, li - 2)
            nbr_fro = float(layers[nbr_li].mlp.down_proj.weight.float().norm().item())
            wd = damaged[li].float()
            w_glob = wd * (nbr_fro / (wd.norm().item() + 1e-8))
            layers[li].mlp.down_proj.weight.copy_(w_glob.to(orig[li].dtype))
    kl_global = maybe_kl()
    global_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)

    # 15x Element Clipping on all 4 layers
    with torch.no_grad():
        for li in fault_layers:
            wc = damaged[li].float().clone()
            med = wc.abs().median()
            layers[li].mlp.down_proj.weight.copy_(wc.clamp(-15.0 * med, 15.0 * med).to(orig[li].dtype))
    kl_clip15 = maybe_kl()
    clip15_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)

    # 50x Row-RMS Zeroing on all 4 layers
    total_zeroed = 0
    with torch.no_grad():
        for li in fault_layers:
            wr = damaged[li].float().clone()
            r = wr.pow(2).mean(dim=1).sqrt()
            mask = r > (50.0 * r.median())
            total_zeroed += int(mask.sum().item())
            wr[mask] = 0.0
            layers[li].mlp.down_proj.weight.copy_(wr.to(orig[li].dtype))
    kl_row50 = maybe_kl()
    row50_res = eval_math_batched(mdl, tok, tasks, indices, dev, max_new_tokens=280, batch_size=batch_size)

    restore()
    print(
        f"  [Wave 3 4-Layer s{shard_idx}] Clean={clean_res['accuracy']}% | Corrupt={corrupted_res['accuracy']}% | "
        f"Global={global_res['accuracy']}%(KL={kl_global}) | Clip15={clip15_res['accuracy']}%(KL={kl_clip15}) | "
        f"Row50={row50_res['accuracy']}%(KL={kl_row50})",
        flush=True,
    )
    del mdl, tok, layers, orig, damaged
    cleanup_cuda()
    return {
        "task": "wave3_4layer_8b",
        "model": "Qwen3-8B",
        "fault_layers": fault_layers,
        "detected_layers_50x": detected_layers_50x,
        "total_zeroed_rows": total_zeroed,
        "total_n": total_n,
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "anchor_kl": {
            "corrupted": kl_corrupted,
            "global_rescale": kl_global,
            "clip15x": kl_clip15,
            "row50x_zeroing": kl_row50,
        },
        "elapsed_sec": round(time.time() - t0, 1),
        "methods": {
            "clean": clean_res,
            "corrupted": corrupted_res,
            "global_rescale": global_res,
            "clip15x": clip15_res,
            "row50x_zeroing": row50_res,
        },
    }


# ============================================================================
# MERGE SHARDS -> UNIFIED PLAN B REPORT
# ============================================================================
def _reassemble(shard_dicts: List[Dict[str, Any]], expected_n: int) -> Tuple[Dict[str, Any], List[int]]:
    by_idx: Dict[int, Tuple[int, int, int]] = {}
    for sd in shard_dicts:
        for idx, c, tr, ln in zip(sd["indices"], sd["correct_flags"], sd["truncated_flags"], sd["lengths"]):
            if idx in by_idx:
                raise RuntimeError(f"Duplicate item index {idx}")
            by_idx[idx] = (int(c), int(tr), int(ln))
    if len(by_idx) != expected_n:
        raise RuntimeError(f"Expected {expected_n} items, got {len(by_idx)}")
    ordered = [by_idx[i] for i in range(expected_n)]
    c_flags = [x[0] for x in ordered]
    t_flags = [x[1] for x in ordered]
    lens = [x[2] for x in ordered]
    return summarize_flags(c_flags, t_flags, lens), c_flags


def merge_shards(shard_dir: Path, out_path: Path) -> Dict[str, Any]:
    merged: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hardware": "3x NVIDIA H100 80GB HBM3 (Data-Parallel Sharded)",
        "dataset": "openai/gsm8k (main, test split)",
    }

    def load_group(prefix: str) -> List[Dict[str, Any]]:
        paths = sorted(shard_dir.glob(f"{prefix}_shard*.json"))
        return [json.loads(p.read_text(encoding="utf-8")) for p in paths]

    # 1. Wave 1: 27B Self-Edit (N=500)
    w1_shards = load_group("wave1_27b_gsm500")
    if w1_shards:
        n_tot = w1_shards[0]["total_n"]
        s0 = next(s for s in w1_shards if s["shard_idx"] == 0)
        budgets_merged: Dict[str, Any] = {}
        for b in ["196", "256", "512"]:
            f_std, c_f_std = _reassemble([s["budgets"][b]["frozen_standard_prompt"] for s in w1_shards], n_tot)
            f_ult, c_f_ult = _reassemble([s["budgets"][b]["frozen_ultra_concise_prompt"] for s in w1_shards], n_tot)
            p_std, c_p_std = _reassemble([s["budgets"][b]["self_edited_patch_standard_prompt"] for s in w1_shards], n_tot)
            p_ult, c_p_ult = _reassemble([s["budgets"][b]["self_edited_patch_plus_ultra_concise"] for s in w1_shards], n_tot)
            budgets_merged[b] = {
                "frozen_standard_prompt": f_std,
                "frozen_ultra_concise_prompt": f_ult,
                "self_edited_patch_standard_prompt": p_std,
                "self_edited_patch_plus_ultra_concise": p_ult,
                "mcnemar_patch_vs_frozen_std": mcnemar_exact_p(c_f_std, c_p_std),
                "mcnemar_patch_vs_frozen_ultra": mcnemar_exact_p(c_f_ult, c_p_std),
                "mcnemar_combo_vs_frozen_ultra": mcnemar_exact_p(c_f_ult, c_p_ult),
            }
        merged["wave1_27b_gsm500"] = {
            "model": s0["model"],
            "n_items": n_tot,
            "edited_layers": s0["edited_layers"],
            "rel_fro_delta": s0["rel_fro_delta"],
            "anchor_kl": s0["anchor_kl"],
            "max_shard_sec": max(s["elapsed_sec"] for s in w1_shards),
            "budgets": budgets_merged,
        }

    # 2. Wave 2: 4B Cross-Compile (N=1,319)
    w2_shards = load_group("wave2_4b_gsm_full")
    if w2_shards:
        n_tot = w2_shards[0]["total_n"]
        s0 = next(s for s in w2_shards if s["shard_idx"] == 0)
        budgets_merged = {}
        for b in ["196", "256", "512"]:
            f_std, c_f_std = _reassemble([s["budgets"][b]["frozen_standard_prompt"] for s in w2_shards], n_tot)
            f_ult, c_f_ult = _reassemble([s["budgets"][b]["frozen_ultra_concise_prompt"] for s in w2_shards], n_tot)
            p_std, c_p_std = _reassemble([s["budgets"][b]["cross_compiled_patch_standard_prompt"] for s in w2_shards], n_tot)
            p_ult, c_p_ult = _reassemble([s["budgets"][b]["cross_compiled_patch_plus_ultra_concise"] for s in w2_shards], n_tot)
            budgets_merged[b] = {
                "frozen_standard_prompt": f_std,
                "frozen_ultra_concise_prompt": f_ult,
                "cross_compiled_patch_standard_prompt": p_std,
                "cross_compiled_patch_plus_ultra_concise": p_ult,
                "mcnemar_patch_vs_frozen_std": mcnemar_exact_p(c_f_std, c_p_std),
                "mcnemar_patch_vs_frozen_ultra": mcnemar_exact_p(c_f_ult, c_p_std),
                "mcnemar_combo_vs_frozen_ultra": mcnemar_exact_p(c_f_ult, c_p_ult),
            }
        merged["wave2_4b_gsm_full"] = {
            "model": s0["model"],
            "n_items": n_tot,
            "edited_layers": s0["edited_layers"],
            "alpha_eff": s0["alpha_eff"],
            "anchor_kl": s0["anchor_kl"],
            "max_shard_sec": max(s["elapsed_sec"] for s in w2_shards),
            "budgets": budgets_merged,
        }

    # 3. Wave 3: Multi-Scale Fault Repair (N=500)
    fault_merged: Dict[str, Any] = {}
    for mk in ["1.5B", "7B", "8B", "27B"]:
        f_shards = load_group(f"wave3_fault_{mk}")
        if not f_shards:
            continue
        n_tot = f_shards[0]["total_n"]
        s0 = next(s for s in f_shards if s["shard_idx"] == 0)
        methods_out: Dict[str, Any] = {}
        flags_map: Dict[str, List[int]] = {}
        for mname in ["clean", "corrupted", "lora_ttt", "global_rescale", "editor_authored", "clip15x", "row50x_zeroing"]:
            summ, flg = _reassemble([s["methods"][mname] for s in f_shards], n_tot)
            summ["anchor_kl"] = s0["anchor_kl"].get(mname)
            methods_out[mname] = summ
            flags_map[mname] = flg
        clean_acc = methods_out["clean"]["accuracy"]
        row50_acc = methods_out["row50x_zeroing"]["accuracy"]
        ed_acc = methods_out["editor_authored"]["accuracy"]
        kl_g = s0["anchor_kl"].get("global_rescale")
        kl_r = s0["anchor_kl"].get("row50x_zeroing")
        kl_ratio = round(kl_g / max(1e-9, kl_r), 1) if (kl_g is not None and kl_r is not None and kl_r > 0) else None
        fault_merged[s0["model"]] = {
            **s0["scan_meta"],
            "n_items": n_tot,
            "detected_outlier_rows": s0["detected_outlier_rows"],
            "editor_status": s0["editor_status"],
            "row50x_recovery_pct": round(100.0 * row50_acc / max(1e-6, clean_acc), 1),
            "editor_recovery_pct": round(100.0 * ed_acc / max(1e-6, clean_acc), 1),
            "kl_ratio_global_over_row50x": kl_ratio,
            "max_shard_sec": max(s["elapsed_sec"] for s in f_shards),
            "methods": methods_out,
            "mcnemar": {
                "row50x_vs_clean": mcnemar_exact_p(flags_map["clean"], flags_map["row50x_zeroing"]),
                "row50x_vs_global": mcnemar_exact_p(flags_map["global_rescale"], flags_map["row50x_zeroing"]),
                "row50x_vs_clip15x": mcnemar_exact_p(flags_map["clip15x"], flags_map["row50x_zeroing"]),
                "editor_vs_clean": mcnemar_exact_p(flags_map["clean"], flags_map["editor_authored"]),
            },
        }
    if fault_merged:
        merged["wave3_fault_gsm500"] = fault_merged

    # 4. Wave 3 Bonus: Distributed 4-Layer Stress Test on Qwen3-8B (N=500)
    w4l_shards = load_group("wave3_4layer_8b")
    if w4l_shards:
        n_tot = w4l_shards[0]["total_n"]
        s0 = next(s for s in w4l_shards if s["shard_idx"] == 0)
        methods_out = {}
        flags_map = {}
        for mname in ["clean", "corrupted", "global_rescale", "clip15x", "row50x_zeroing"]:
            summ, flg = _reassemble([s["methods"][mname] for s in w4l_shards], n_tot)
            summ["anchor_kl"] = s0["anchor_kl"].get(mname)
            methods_out[mname] = summ
            flags_map[mname] = flg
        kl_g = s0["anchor_kl"].get("global_rescale")
        kl_r = s0["anchor_kl"].get("row50x_zeroing")
        merged["wave3_4layer_8b_gsm500"] = {
            "model": s0["model"],
            "n_items": n_tot,
            "fault_layers": s0["fault_layers"],
            "detected_layers_50x": s0["detected_layers_50x"],
            "localization_exact": (s0["detected_layers_50x"] == s0["fault_layers"]),
            "total_zeroed_rows": s0["total_zeroed_rows"],
            "kl_ratio_global_over_row50x": round(kl_g / max(1e-9, kl_r), 1) if (kl_g and kl_r and kl_r > 0) else None,
            "max_shard_sec": max(s["elapsed_sec"] for s in w4l_shards),
            "methods": methods_out,
            "mcnemar": {
                "row50x_vs_clean": mcnemar_exact_p(flags_map["clean"], flags_map["row50x_zeroing"]),
                "row50x_vs_global": mcnemar_exact_p(flags_map["global_rescale"], flags_map["row50x_zeroing"]),
            },
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(f"[MERGE OK] Wrote unified Plan B report -> {out_path}", flush=True)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        required=True,
        choices=["wave1_27b_gsm500", "wave2_4b_gsm_full", "wave3_fault", "wave3_4layer_8b", "merge"],
    )
    parser.add_argument("--gsm-path", type=str, default="/data/yuyan/survey_exp/gsm8k_test_full.json")
    parser.add_argument("--model-key", type=str, default="8B", choices=["1.5B", "4B", "7B", "8B", "27B"])
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--total-n", type=int, default=500)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shard-dir", type=str, default="/data/yuyan/survey_exp/shards")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.task == "merge":
        merge_shards(Path(args.shard_dir), out_path)
        return

    mpath = args.model_path or DEFAULT_MODEL_PATHS[args.model_key]
    if args.task == "wave1_27b_gsm500":
        mpath = args.model_path or DEFAULT_MODEL_PATHS["27B"]
        res = run_wave1_27b(mpath, args.gsm_path, args.total_n, args.shard_idx, args.num_shards, args.batch_size)
    elif args.task == "wave2_4b_gsm_full":
        mpath = args.model_path or DEFAULT_MODEL_PATHS["4B"]
        res = run_wave2_4b(mpath, args.gsm_path, args.total_n, args.shard_idx, args.num_shards, args.batch_size)
    elif args.task == "wave3_fault":
        res = run_wave3_fault(
            args.model_key, mpath, args.gsm_path, args.total_n, args.shard_idx, args.num_shards, args.batch_size
        )
    elif args.task == "wave3_4layer_8b":
        mpath = args.model_path or DEFAULT_MODEL_PATHS["8B"]
        res = run_wave3_4layer_8b(mpath, args.gsm_path, args.total_n, args.shard_idx, args.num_shards, args.batch_size)
    else:
        raise ValueError(args.task)

    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[SHARD SAVED] {out_path} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
