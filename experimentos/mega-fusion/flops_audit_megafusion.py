"""Dual FLOP estimate for Mega-Fusion under the 3e17 Minigolfo cap.

Combines Wave 7 (`flops_audit_w7.py`, PR #211/#248) and MoME (`mome/flops_audit.py`, PR #227):
- Runs `net.objective(..., use_grouped_mm=False)` under `SDPBackend.MATH` + `FlopCounterMode`
  at B=1 and B=2 so 100% of MoE expert matmuls, LatentMoE++ projections, MoME routers,
  DPCNet recurrent matmuls, MorphEmbed, Attention, Pointer, and MoS-Morph are measured directly.
- Counts full products for every executed attention rectangle. A mask alone earns
  no triangular discount. Checkpoint replay is measured when requested.
- Adds explicit `6 * N_canon * tokens` (Canon-A/C + Engram conv + DPC conv_qkv),
  `opt.total_flops(steps)` (SOAP 2D + NorMuon 3D NS-5 + AdEMAMix), EMA, 2-depth ROSA,
  and lexical/Engram/CRT-Bigram hash ops.
- Counts `morph_emb` and static `value_emb_tables` conservatively as 100% ACTIVE in `6ND`,
  while counting sparse lookup tables (`lex_embs`, `engrams`, MoME banks) by their exact
  per-token active reads.
- Checks the reservation against the five PR #246/#255 calibrations.
"""
from __future__ import annotations

import json
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from modeling_megafusion import MegaFusionForCausalLM, MoMEValueReader, PRESET_NAMES, make_megafusion_config
from ngram_memory import memory_budget
from optim_megafusion import MegaFusionOptimizer, is_mome_memory_param

MINIGOLFO_CAP = 300_000_000_000_000_000
DEFAULT_STAGE2_RESERVE = 350_000_000_000_000  # 0.35 PF (> PR #246's 0.310 PF)


def count_model_params_megafusion(net: MegaFusionForCausalLM) -> dict[str, int]:
    n_tot = sum(p.numel() for p in net.parameters())
    n_buf_total = sum(b.numel() for b in net.buffers() if b.numel() > 0)
    n_state = sum(v.numel() for v in net.state_dict().values())
    n_buf_persistent = max(0, n_state - n_tot)
    inactive_moe = 0
    inactive_lex = 0
    inactive_engram = 0
    mome_total = 0
    mome_active_reads = 0
    canon_params = 0

    for name, p in net.named_parameters():
        if ".canon_" in name or ".conv.weight" in name or ".conv_qkv.weight" in name:
            canon_params += p.numel()
        if is_mome_memory_param(name):
            mome_total += p.numel()

    for layer in net.layers:
        n_inact = layer.moe_experts - layer.moe_topk
        exp_w = layer.w_up[0].numel() + layer.w_down[0].numel()
        inactive_moe += n_inact * exp_w
        for m in layer.modules():
            if isinstance(m, MoMEValueReader):
                mome_active_reads += m.heads * (m.topk + int(m.shared_slot)) * m.head_dim

    for tbl in net.lex_embs:
        inactive_lex += (tbl.num_embeddings - 1) * tbl.embedding_dim

    for eng in net.engrams:
        for tbl in eng.embs:
            inactive_engram += (tbl.num_embeddings - 1) * tbl.embedding_dim

    inactive_mome = max(0, mome_total - mome_active_reads)
    inactive_total = inactive_moe + inactive_lex + inactive_engram + inactive_mome
    return {
        "totales": n_tot,
        "activos": n_tot - inactive_total,
        "buffers_persistent": n_buf_persistent,
        "buffers_total": n_buf_total,
        "inactivos_total": inactive_total,
        "inactivos_moe": inactive_moe,
        "inactivos_lex": inactive_lex,
        "inactivos_engram": inactive_engram,
        "inactivos_mome": inactive_mome,
        "mome_total": mome_total,
        "mome_active_reads": mome_active_reads,
        "canon": canon_params,
    }


def _measure_math_flops(net: MegaFusionForCausalLM, bsz: int, seq_len: int, device: str, grad_checkpoint: bool) -> int:
    c = net.config
    if device == "meta":
        ids = torch.empty((bsz, seq_len), device="meta", dtype=torch.long)
        y = torch.empty((bsz, seq_len), device="meta", dtype=torch.long)
    else:
        ids = torch.randint(2, c.vocab_size, (bsz, seq_len), device=device)
        y = torch.randint(2, c.vocab_size, (bsz, seq_len), device=device)
    net.zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH):
        with FlopCounterMode(display=False) as fc:
            loss, _, _ = net.objective(ids, y, use_grouped_mm=False, grad_checkpoint=grad_checkpoint)
            loss.backward()
    net.zero_grad(set_to_none=True)
    return int(fc.get_total_flops())


def audit_flops_megafusion(
    net: MegaFusionForCausalLM,
    opt: MegaFusionOptimizer,
    *,
    batch: int,
    micro: int,
    steps: int,
    seq_len: int = 1000,
    device: str = "cpu",
    use_ema: bool = True,
    ema_exclude_mome: bool = True,
    stage2_reserve: int = DEFAULT_STAGE2_RESERVE,
    grad_checkpoint: bool = False,
    _measured: tuple[int, int] | None = None,
) -> dict:
    if min(batch, micro, seq_len, steps) < 1 or batch % micro:
        raise ValueError("Positive dimensions and an integral number of microbatches are required")
    if stage2_reserve < 0:
        raise ValueError("A FLOP reservation cannot be negative")
    c = net.config
    p_info = count_model_params_megafusion(net)
    n_tot = p_info["totales"]
    n_act = p_info["activos"]
    tokens = batch * seq_len * steps
    n_micros_per_step = max(1, (batch + micro - 1) // micro)

    if _measured is None:
        was_training = net.training
        net.train()
        try:
            devices = [torch.cuda.current_device()] if device.startswith("cuda") else []
            with torch.random.fork_rng(devices=devices):
                f1 = _measure_math_flops(net, 1, seq_len, device, grad_checkpoint)
                f2 = _measure_math_flops(net, 2, seq_len, device, grad_checkpoint)
        finally:
            net.discard_router_stats()
            net.train(was_training)
    else:
        f1, f2 = _measured

    row_flops_math = f2 - f1
    micro_fixed_flops = f1 - row_flops_math
    if row_flops_math <= 0 or micro_fixed_flops < 0:
        raise ValueError(f"Unexpected FLOP counts at batch sizes 1 and 2: {f1}, {f2}")

    model_and_attn_flops = row_flops_math * batch * steps + micro_fixed_flops * n_micros_per_step * steps
    canon_flops = (8 if grad_checkpoint else 6) * p_info["canon"] * tokens
    opt_flops = int(opt.total_flops(steps))
    n_ema = (n_tot - p_info["mome_total"]) if ema_exclude_mome else n_tot
    ema_flops = (3 * n_ema * steps) if use_ema else 0
    n_hash_tables = c.lex_tables + len(net.engrams) * c.engram_tables + (2 if c.use_bigram_mome else 0)
    idx_flops = 16 * tokens * n_hash_tables
    rosa_flops = 2 * 64 * seq_len * tokens

    flops_extended = model_and_attn_flops + canon_flops + opt_flops + ema_flops + idx_flops + rosa_flops
    flops_6nd = 6 * n_act * tokens
    reported_stage1 = max(flops_6nd, flops_extended)
    stage2 = memory_budget(c, n_act, seq_len) if stage2_reserve else None
    if stage2 and stage2_reserve < stage2["total"]:
        raise ValueError(f"Stage 2 requires at least {stage2['total']} FLOPs")
    reported_total = reported_stage1 + stage2_reserve

    return {
        "parametros": p_info,
        "tokens": tokens,
        "steps": steps,
        "batch": batch,
        "micro": micro,
        "seq_len": seq_len,
        "grad_checkpoint": grad_checkpoint,
        "flops_6nd_active": flops_6nd,
        "flops_extended_causal": flops_extended,
        "flops_stage1": reported_stage1,
        "stage2_ngram_reserve": stage2_reserve,
        "stage2_estimate": stage2,
        "flops_reported_total": reported_total,
        "within_minigolfo_cap": reported_total <= MINIGOLFO_CAP,
        "margin_pct": round(100.0 * (1.0 - reported_total / float(MINIGOLFO_CAP)), 4),
        "breakdown": {
            "f1_math": f1,
            "f2_math": f2,
            "row_flops_math": row_flops_math,
            "micro_fixed_flops": micro_fixed_flops,
            "upper_tri_sdpa_deducted": 0,
            "model_and_attn": model_and_attn_flops,
            "canon": canon_flops,
            "optimizer": opt_flops,
            "ema": ema_flops,
            "hashes": idx_flops,
            "rosa": rosa_flops,
        },
    }


def max_steps_for_cap(
    net: MegaFusionForCausalLM,
    opt: MegaFusionOptimizer,
    *,
    batch: int = 64,
    micro: int = 32,
    seq_len: int = 1000,
    device: str = "cpu",
    use_ema: bool = True,
    ema_exclude_mome: bool = True,
    stage2_reserve: int = DEFAULT_STAGE2_RESERVE,
    target_cap: int = MINIGOLFO_CAP,
    grad_checkpoint: bool = False,
) -> tuple[int, dict]:
    """Compute the largest step count whose audited Stage-1 + Stage-2 FLOPs stay <= target_cap."""
    if not 0 < target_cap <= MINIGOLFO_CAP:
        raise ValueError("target_cap must be positive and within Minigolfo")
    kwargs = dict(batch=batch, micro=micro, seq_len=seq_len, device=device, use_ema=use_ema,
                  ema_exclude_mome=ema_exclude_mome, stage2_reserve=stage2_reserve,
                  grad_checkpoint=grad_checkpoint)
    best = audit_flops_megafusion(net, opt, steps=1, **kwargs)
    if best["flops_reported_total"] > target_cap:
        raise ValueError("The budget cannot accommodate a single step and calibration")
    measures = best["breakdown"]["f1_math"], best["breakdown"]["f2_math"]
    # 6ND is linear. QR updates and the first eigenbasis are not.
    lo, hi = 1, (target_cap - stage2_reserve) // best["flops_6nd_active"] + 1
    while hi - lo > 1:
        steps = (lo + hi) // 2
        audit = audit_flops_megafusion(net, opt, steps=steps, _measured=measures, **kwargs)
        if audit["flops_reported_total"] <= target_cap:
            lo, best = steps, audit
        else:
            hi = steps
    return lo, best


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Audit Mega-Fusion presets under the 3e17 Minigolfo cap")
    ap.add_argument("--preset", type=str, default="all")
    ap.add_argument("--steps", type=int, default=11953)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=32)
    ap.add_argument("--opt-2d", choices=("soap", "normuon"), default="soap")
    ap.add_argument("--expert-ns-iters", type=int, default=5)
    ap.add_argument("--device", type=str, default="meta", choices=("meta", "cpu", "cuda"))
    args = ap.parse_args()

    from pathlib import Path
    from modeling_megafusion import build_tokenizer_tables

    tok_file = Path(__file__).resolve().parent.parent.parent / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
    if tok_file.is_file():
        vocab = json.loads(tok_file.read_text(encoding="utf-8"))["model"]["vocab"]
        t_info = build_tokenizer_tables(vocab)
        mv = int(t_info["morph_vocab_size"].item())
        mnnz = int(t_info["morph_indices"].numel())
    else:
        mv, mnnz = 21000, 285000

    targets = PRESET_NAMES if args.preset == "all" else (args.preset,)
    for pname in targets:
        cfg = make_megafusion_config(pname, morph_vocab_size=mv, morph_nnz=mnnz)
        if args.device == "meta":
            with torch.device("meta"):
                net = MegaFusionForCausalLM(cfg)
                opt = MegaFusionOptimizer(net, opt_2d=args.opt_2d, batch=args.batch, expert_ns_iters=args.expert_ns_iters)
        else:
            net = MegaFusionForCausalLM(cfg).to(args.device)
            opt = MegaFusionOptimizer(net, opt_2d=args.opt_2d, batch=args.batch, expert_ns_iters=args.expert_ns_iters)
        rep = audit_flops_megafusion(net, opt, batch=args.batch, micro=args.micro, steps=args.steps, device=args.device)
        print(
            f"{pname:24s} | tot={rep['parametros']['totales']/1e6:6.2f}M | "
            f"act={rep['parametros']['activos']/1e6:5.2f}M | "
            f"6ND={rep['flops_6nd_active']/1e15:6.2f} PF | "
            f"ext={rep['flops_extended_causal']/1e15:6.2f} PF | "
            f"tot+s2={rep['flops_reported_total']/1e15:6.2f} PF | "
            f"ok={rep['within_minigolfo_cap']} (margin={rep['margin_pct']:+.2f}%)",
            flush=True,
        )
        del net, opt
