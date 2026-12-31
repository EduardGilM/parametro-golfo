"""100% honest dual FLOPs auditor for Mega-Fusion under the 3e17 Minigolfo cap.

Combines Wave 7 (`flops_audit_w7.py`, PR #211/#248) and MoME (`mome/flops_audit.py`, PR #227):
- Runs `net.objective(..., use_grouped_mm=False)` under `SDPBackend.MATH` + `FlopCounterMode`
  at B=1 and B=2 so 100% of MoE expert matmuls, LatentMoE++ projections, MoME routers,
  DPCNet recurrent matmuls, MorphEmbed, Attention, Pointer, and MoS-Morph are measured directly.
- Subtracts ONLY the strictly unexecuted upper triangle of causal SDPA for surviving GQA
  layers (`L - len(dpc_layers)`), never for DPCNet layers.
- Adds explicit `6 * N_canon * tokens` (Canon-A/C + Engram conv + DPC conv_qkv),
  `opt.total_flops(steps)` (SOAP 2D + NorMuon 3D NS-5 + AdEMAMix), EMA, 2-depth ROSA,
  and lexical/Engram/CRT-Bigram hash ops.
- Counts `morph_emb` and static `value_emb_tables` conservatively as 100% ACTIVE in `6ND`,
  while counting sparse lookup tables (`lex_embs`, `engrams`, MoME banks) by their exact
  per-token active reads.
- Reserves `stage2_ngram_reserve` (0.35 PF by default) for Stage-2 PR #246 exact n-gram
  count memory calibration so Stage 1 + Stage 2 stays strictly <= 3.00e17 FLOPs.
"""
from __future__ import annotations

import json
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from modeling_megafusion import MegaFusionForCausalLM, MoMEValueReader, PRESET_NAMES, make_megafusion_config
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


def _measure_math_flops(net: MegaFusionForCausalLM, bsz: int, seq_len: int, device: str) -> int:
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
            loss, _, _ = net.objective(ids, y, use_grouped_mm=False)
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
) -> dict:
    c = net.config
    p_info = count_model_params_megafusion(net)
    n_tot = p_info["totales"]
    n_act = p_info["activos"]
    tokens = batch * seq_len * steps
    n_micros_per_step = max(1, (batch + micro - 1) // micro)

    was_training = net.training
    net.train()
    f1 = _measure_math_flops(net, 1, seq_len, device)
    f2 = _measure_math_flops(net, 2, seq_len, device)
    if not was_training:
        net.eval()

    row_flops_math = max(0, f2 - f1)
    micro_fixed_flops = max(0, f1 - row_flops_math)
    n_gqa_layers = c.num_hidden_layers - len(c.dpc_layers)
    upper_tri_sdpa = 6 * n_gqa_layers * c.attn_dim * seq_len * (seq_len - 1)
    row_flops_causal = max(0, row_flops_math - upper_tri_sdpa)

    model_and_attn_flops = row_flops_causal * batch * steps + micro_fixed_flops * n_micros_per_step * steps
    canon_flops = 6 * p_info["canon"] * tokens
    opt_flops = int(opt.total_flops(steps))
    n_ema = (n_tot - p_info["mome_total"]) if ema_exclude_mome else n_tot
    ema_flops = (3 * n_ema * steps) if use_ema else 0
    n_hash_tables = c.lex_tables + len(net.engrams) * c.engram_tables + (2 if c.use_bigram_mome else 0)
    idx_flops = 16 * tokens * n_hash_tables
    rosa_flops = 2 * 64 * seq_len * tokens

    flops_extended = model_and_attn_flops + canon_flops + opt_flops + ema_flops + idx_flops + rosa_flops
    flops_6nd = 6 * n_act * tokens
    reported_stage1 = max(flops_6nd, flops_extended)
    reported_total = reported_stage1 + stage2_reserve

    return {
        "parametros": p_info,
        "tokens": tokens,
        "steps": steps,
        "batch": batch,
        "micro": micro,
        "seq_len": seq_len,
        "flops_6nd_active": flops_6nd,
        "flops_extended_causal": flops_extended,
        "flops_stage1": reported_stage1,
        "stage2_ngram_reserve": stage2_reserve,
        "flops_reported_total": reported_total,
        "within_minigolfo_cap": reported_total <= MINIGOLFO_CAP,
        "margin_pct": round(100.0 * (1.0 - reported_total / float(MINIGOLFO_CAP)), 4),
        "breakdown": {
            "row_flops_math": row_flops_math,
            "micro_fixed_flops": micro_fixed_flops,
            "upper_tri_sdpa_deducted": upper_tri_sdpa,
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
) -> tuple[int, dict]:
    """Compute the largest step count whose audited Stage-1 + Stage-2 FLOPs stay <= target_cap."""
    probe_steps = 1000
    a = audit_flops_megafusion(
        net,
        opt,
        batch=batch,
        micro=micro,
        steps=probe_steps,
        seq_len=seq_len,
        device=device,
        use_ema=use_ema,
        ema_exclude_mome=ema_exclude_mome,
        stage2_reserve=0,
    )
    per_step = max(a["flops_6nd_active"], a["flops_extended_causal"]) / float(probe_steps)
    avail = max(0, target_cap - stage2_reserve)
    steps = max(1, int(avail // per_step))
    final_audit = audit_flops_megafusion(
        net,
        opt,
        batch=batch,
        micro=micro,
        steps=steps,
        seq_len=seq_len,
        device=device,
        use_ema=use_ema,
        ema_exclude_mome=ema_exclude_mome,
        stage2_reserve=stage2_reserve,
    )
    while not final_audit["within_minigolfo_cap"] and steps > 1:
        steps -= 1
        final_audit = audit_flops_megafusion(
            net,
            opt,
            batch=batch,
            micro=micro,
            steps=steps,
            seq_len=seq_len,
            device=device,
            use_ema=use_ema,
            ema_exclude_mome=ema_exclude_mome,
            stage2_reserve=stage2_reserve,
        )
    return steps, final_audit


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
