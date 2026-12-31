"""Depth novelty diagnostic (TLM §4, arXiv:2606.23670) for Mega-Fusion checkpoints.

Empirically resolves the Tapered MoE direction question on Wave 7 / Mega-Fusion by
measuring per-layer cosine alignment rho_l = E_t[cos(delta_l(t), h_l(t))] separately for:
  - total block update (delta_blk vs h_in)
  - attention/DPC update (a_out vs x_in_mixed)
  - shared FFN update (sh_out vs x_post_attn)
  - routed MoE update (rt_out vs x_post_attn)
Negative Pearson r(depth, rho_l) -> deeper layers are more novel -> favors inverse taper (96->128->160).
Positive Pearson r(depth, rho_l) -> early layers are more novel -> favors direct taper (160->128->96).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / max(den, 1e-12)


@torch.no_grad()
def measure_depth_novelty(model, ids: torch.Tensor) -> dict:
    """Measure exact per-layer cosine alignment rho_l on input token batch [B, T]."""
    model.eval()
    n_layers = len(model.layers)
    sums_blk = [0.0] * n_layers
    sums_attn = [0.0] * n_layers
    sums_sh = [0.0] * n_layers
    sums_rt = [0.0] * n_layers
    counts = [0] * n_layers

    cache_a: dict[int, torch.Tensor] = {}
    cache_sh: dict[int, torch.Tensor] = {}
    handles = []

    for li, layer in enumerate(model.layers):
        attn_mod = layer.dpc if layer.is_dpc else layer.proj

        def _make_attn_hook(idx: int):
            def _hook(_mod, _inp, out):
                cache_a[idx] = out.detach().float()
            return _hook

        def _make_sh_hook(idx: int, blk):
            def _hook(_mod, inp, out):
                zn = inp[0].detach()
                gate = 2.0 * torch.sigmoid(blk.shared_gate(zn))
                cache_sh[idx] = (out.detach() * gate).float()
            return _hook

        def _make_blk_hook(idx: int, blk):
            def _hook(_mod, inp, out):
                h_in = inp[0].detach().float()
                start = inp[1].detach().float()
                h_out = out[0].detach().float()
                x_mixed = h_in + blk.mix.detach().float() * start
                a_out = cache_a.pop(idx)
                sh_out = cache_sh.pop(idx)
                x_mid = x_mixed + a_out
                rt_out = h_out - x_mid - sh_out

                cos_blk = torch.nn.functional.cosine_similarity(h_out - h_in, h_in, dim=-1).mean().item()
                cos_attn = torch.nn.functional.cosine_similarity(a_out, x_mixed, dim=-1).mean().item()
                cos_sh = torch.nn.functional.cosine_similarity(sh_out, x_mid, dim=-1).mean().item()
                cos_rt = torch.nn.functional.cosine_similarity(rt_out, x_mid, dim=-1).mean().item()

                sums_blk[idx] += cos_blk
                sums_attn[idx] += cos_attn
                sums_sh[idx] += cos_sh
                sums_rt[idx] += cos_rt
                counts[idx] += 1
            return _hook

        handles.append(attn_mod.register_forward_hook(_make_attn_hook(li)))
        handles.append(layer.shared_ffn.register_forward_hook(_make_sh_hook(li, layer)))
        handles.append(layer.register_forward_hook(_make_blk_hook(li, layer)))

    try:
        model.distributions(ids, aux=False, use_grouped_mm=False)
    finally:
        for h in handles:
            h.remove()

    rho_blk = [sums_blk[i] / max(1, counts[i]) for i in range(n_layers)]
    rho_attn = [sums_attn[i] / max(1, counts[i]) for i in range(n_layers)]
    rho_sh = [sums_sh[i] / max(1, counts[i]) for i in range(n_layers)]
    rho_rt = [sums_rt[i] / max(1, counts[i]) for i in range(n_layers)]

    inner = list(range(1, n_layers - 1)) if n_layers > 2 else list(range(n_layers))
    r_blk = _pearson([float(i) for i in inner], [rho_blk[i] for i in inner])
    r_rt = _pearson([float(i) for i in inner], [rho_rt[i] for i in inner])
    recommendation = (
        "inverse (96->128->160)"
        if r_rt < -0.15
        else ("direct (160->128->96)" if r_rt > 0.15 else "uniform (128)")
    )
    return {
        "rho_block": [round(v, 5) for v in rho_blk],
        "rho_attn": [round(v, 5) for v in rho_attn],
        "rho_shared": [round(v, 5) for v in rho_sh],
        "rho_routed": [round(v, 5) for v in rho_rt],
        "pearson_r_block_inner": round(r_blk, 4),
        "pearson_r_routed_inner": round(r_rt, 4),
        "taper_recommendation": recommendation,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Measure TLM §4 depth novelty on a Mega-Fusion checkpoint")
    ap.add_argument("--ck", type=Path, required=True)
    ap.add_argument("--tokens-mm", type=Path, required=True)
    ap.add_argument("--num-shard-rows", type=int, default=500_000)
    ap.add_argument("--row-start", type=int, default=499_000)
    ap.add_argument("--num-rows", type=int, default=16)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(str(args.ck), trust_remote_code=True, dtype=torch.float32).to(args.device)
    tok_mm = np.memmap(args.tokens_mm, dtype=np.uint16, mode="r", shape=(args.num_shard_rows, 1001))
    ids = torch.from_numpy(np.asarray(tok_mm[args.row_start : args.row_start + args.num_rows, :-1], dtype=np.int64)).to(args.device)
    report = measure_depth_novelty(model, ids)
    print(json.dumps(report, indent=2))
