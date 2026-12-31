"""Stage-2 Exact N-Gram Count Memory builder & gate fitter for MegaFusion (adapted from PR #246).

Strictly follows Minigolfo's sequential <=500,000-row rule with zero exam leakage:
- For each checkpoint cut (ck_010..ck_100), builds exact count tables (orders 3..7, min count 2)
  strictly over rows ALREADY seen by that cut, keeping a disjoint held-out tail of ALREADY seen
  rows to fit the 4,744-parameter state-aware mixture gate.
- Saves the resulting self-contained `MegaFusionForCausalLM` checkpoint (with `ngram_cmax=7`
  natively supported by `modeling_megafusion.py`, no file concatenation needed).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from modeling_megafusion import MegaFusionConfig, MegaFusionForCausalLM, rms_norm

P_U64 = np.uint64(0x9E3779B97F4A7C15)
LOW_U64 = np.uint64((1 << 14) - 1)
SIGN_U64 = np.uint64(1 << 63)
MINC = 2
GATE_STEPS = 250  # PR #246 / #255, full-batch Adam
GATE_WIDTH = 64
MAX_DISTINCT_ROWS = 500_000

# Disjoint (table_rows, fit_start, fit_count) per cut for 11,953 steps @ B=64 (764,992 rows, wrap=500,000)
DEFAULT_CUT_SPLITS: dict[str, tuple[int, int, int]] = {
    "ck_010": (62_400, 76_230, 250),
    "ck_025": (187_200, 190_932, 300),
    "ck_050": (374_400, 382_164, 300),
    "ck_075": (499_200, 499_600, 400),
    "ck_100": (499_200, 499_200, 800),
}


def cut_split(cut: str, seen_rows: int) -> tuple[int, int, int]:
    """Keep calibration and tables disjoint, even if the FLOP cap shortens a run."""
    n_table, start, count = DEFAULT_CUT_SPLITS[cut]
    if not count < seen_rows <= MAX_DISTINCT_ROWS:
        raise ValueError(f"{cut}: invalid number of distinct rows already seen: {seen_rows}")
    start = min(start, seen_rows - count)
    return min(n_table, start), start, count


def memory_budget(cfg: MegaFusionConfig, active_params: int, seq_len: int) -> dict[str, int]:
    """Five calibrations. Charge dense eval attention and a final gate-only pass."""
    rows = sum(count for _, _, count in DEFAULT_CUT_SPLITS.values())
    tokens = rows * seq_len
    gate_params = (18 + 1) * GATE_WIDTH + (GATE_WIDTH + 1) * 6 + (cfg.hidden_size + 11) * 6
    attn = 4 * cfg.num_hidden_layers * cfg.attn_dim * seq_len
    forward = (2 * active_params + attn) * tokens
    gate = (6 * GATE_STEPS + 2) * gate_params * tokens
    return {
        "fit_rows": rows,
        "fit_tokens": tokens,
        "gate_params": gate_params,
        "gate_steps": GATE_STEPS,
        "forward": forward,
        "gate": gate,
        "total": forward + gate,
    }


def _mix64_np(h: np.ndarray) -> np.ndarray:
    h = h ^ (h >> np.uint64(30))
    h = h * np.uint64(0xBF58476D1CE4E5B9)
    h = h ^ (h >> np.uint64(27))
    h = h * np.uint64(0x94D049BB133111EB)
    return h ^ (h >> np.uint64(31))


def _hash_ctx_np(x: np.ndarray, order: int) -> np.ndarray:
    seq_l = x.shape[1]
    h = np.full((x.shape[0], seq_l - order), np.uint64(order), dtype=np.uint64)
    for k in range(order):
        h = h * P_U64 + x[:, k : seq_l - order + k] + np.uint64(1)
    return _mix64_np(h) & ~LOW_U64


def _count_pairs(keys: np.ndarray, chunk_size: int = 2_000_000):
    """Sort once. Count in bounded chunks without cutting any context in half.

    The denominator B counts all its occurrences, including the continuations
    with frequency 1 that do not contribute to retained mass S.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    keys.sort()
    chunks = []
    start = 0
    while start < keys.size:
        last_key = keys[min(start + chunk_size, keys.size) - 1] | LOW_U64
        end = int(keys.searchsorted(last_key, side="right"))
        part = keys[start:end]
        start = end
        starts = np.concatenate(([0], np.flatnonzero(part[1:] != part[:-1]) + 1))
        counts = np.diff(starts, append=len(part))
        keep = counts >= MINC
        if not keep.any():
            continue
        pk = part[starts[keep]]
        pn = counts[keep].astype(np.uint32)
        hi = pk & ~LOW_U64
        first = np.concatenate(([0], np.flatnonzero(hi[1:] != hi[:-1]) + 1))
        ck = hi[first]
        cs = np.add.reduceat(pn, first, dtype=np.uint32)
        cb = part.searchsorted(ck | LOW_U64, side="right") - part.searchsorted(ck)
        chunks.append((ck, cb.astype(np.uint32), cs, pk, pn))
    if not chunks:
        return tuple(np.empty(0, dtype=d) for d in ("uint64", "uint32", "uint32", "uint64", "uint32"))
    return tuple(np.concatenate(cols) for cols in zip(*chunks))


def build_ngram_tables(
    tok_mm: np.ndarray,
    num_rows: int,
    out_dir: Path,
    cmin: int = 3,
    cmax: int = 7,
) -> Path:
    """Build sorted exact count tables for orders [cmin..cmax] on rows [0, num_rows)."""
    if not 0 < num_rows <= min(MAX_DISTINCT_ROWS, len(tok_mm)):
        raise ValueError(f"Invalid table row count: {num_rows}")
    if not 1 <= cmin <= cmax < tok_mm.shape[1]:
        raise ValueError("Invalid n-gram orders for the input row width")
    out_dir.mkdir(parents=True, exist_ok=True)
    orders = list(range(cmin, cmax + 1))
    info = {"num_rows": int(num_rows), "orders": orders, "minc": MINC, "entries": {}}
    t0 = time.monotonic()

    for order in orders:
        seq_l = tok_mm.shape[1]
        n_pos = num_rows * (seq_l - order)
        keys = np.empty(n_pos, dtype=np.uint64)
        offset = 0
        for r0 in range(0, num_rows, 4_096):
            x = np.asarray(tok_mm[r0:min(num_rows, r0 + 4_096)], dtype=np.uint64)
            if x.max() > LOW_U64:
                raise ValueError("The table format requires 14-bit token IDs")
            h = _hash_ctx_np(x, order)
            h |= x[:, order:]
            keys[offset : offset + h.size] = h.ravel()
            offset += h.size
        del h, x
        fk, fn, fs, pk, pn = _count_pairs(keys)
        del keys
        np.save(out_dir / f"par_{order}.npy", pk)
        np.save(out_dir / f"parn_{order}.npy", pn)
        np.save(out_dir / f"ctxf_{order}.npy", fk)
        np.save(out_dir / f"ctxfn_{order}.npy", fn)
        np.save(out_dir / f"ctxs_{order}.npy", fs)
        info["entries"][str(order)] = [int(fk.size), int(pk.size)]
        print(f"  order={order}: ctx={fk.size:,} pairs={pk.size:,} ({time.monotonic() - t0:.1f}s)", flush=True)
        del fk, fn, fs, pk, pn

    tmp = out_dir / "info.json.tmp"
    tmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_dir / "info.json")
    return out_dir


def _load_table_buffers(table_dir: Path, orders: list[int]) -> tuple[dict[str, torch.Tensor], dict[str, list[int]]]:
    bufs: dict[str, torch.Tensor] = {}
    sizes: dict[str, list[int]] = {}
    for o in orders:
        ck = (np.load(table_dir / f"ctxf_{o}.npy") ^ SIGN_U64).view(np.int64)
        cb = np.load(table_dir / f"ctxfn_{o}.npy").astype(np.int32)
        cs = np.load(table_dir / f"ctxs_{o}.npy").astype(np.int32)
        pk = (np.load(table_dir / f"par_{o}.npy") ^ SIGN_U64).view(np.int64)
        pa = np.load(table_dir / f"parn_{o}.npy").astype(np.int32)
        bufs[f"ng_ck{o}"] = torch.from_numpy(ck)
        bufs[f"ng_cb{o}"] = torch.from_numpy(cb)
        bufs[f"ng_cs{o}"] = torch.from_numpy(np.minimum(cs, cb))
        bufs[f"ng_pk{o}"] = torch.from_numpy(pk)
        bufs[f"ng_pa{o}"] = torch.from_numpy(pa)
        sizes[str(o)] = [int(ck.size), int(pk.size)]
    return bufs, sizes


@torch.no_grad()
def extract_model_fit_features(
    ck_dir: Path,
    tok_mm: np.ndarray,
    fit_start: int,
    fit_count: int,
    device: str = "cuda",
    batch_size: int = 8,
) -> dict[str, torch.Tensor]:
    """Run no-grad forward passes on disjoint calibration rows [fit_start, fit_start + fit_count)."""
    model = AutoModelForCausalLM.from_pretrained(str(ck_dir), trust_remote_code=True, dtype=torch.float32).to(device)
    model.eval()
    lp_list, ent_list, lmax_list, hs_list = [], [], [], []
    for r0 in range(fit_start, fit_start + fit_count, batch_size):
        r1 = min(fit_start + fit_count, r0 + batch_size)
        arr = np.asarray(tok_mm[r0:r1], dtype=np.int64)
        ids = torch.from_numpy(arr[:, :-1]).to(device)
        y = torch.from_numpy(arr[:, 1:]).to(device)
        logp, x_final, mix_probs = model.forward_with_state(ids)
        p = logp.exp()
        lp_y = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1).cpu().float()
        ent = (-(p * logp).sum(-1)).cpu().float()
        lmax = logp.amax(-1).cpu().float()
        hs = torch.cat([rms_norm(x_final.float()), mix_probs.float()], dim=-1).cpu().float()
        lp_list.append(lp_y)
        ent_list.append(ent)
        lmax_list.append(lmax)
        hs_list.append(hs)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {
        "lp": torch.cat(lp_list, dim=0),
        "ent": torch.cat(ent_list, dim=0),
        "lmax": torch.cat(lmax_list, dim=0),
        "hs": torch.cat(hs_list, dim=0),
    }


def fit_and_attach_ngram_memory(
    ck_dir: Path,
    table_dir: Path,
    tok_mm: np.ndarray,
    fit_start: int,
    fit_count: int,
    out_dir: Path,
    *,
    cmin: int = 3,
    cmax: int = 7,
    iters: int = GATE_STEPS,
    lr: float = 3e-3,
    seed: int = 0,
    device: str = "cuda",
    batch_size: int = 4,
    seen_rows: int | None = None,
) -> dict:
    """Fit the state-aware 4,744-param gate on disjoint seen rows and emit a self-contained HF checkpoint."""
    t0 = time.monotonic()
    orders = list(range(cmin, cmax + 1))
    info = json.loads((table_dir / "info.json").read_text(encoding="utf-8"))
    if info["orders"] != orders or info["minc"] != MINC:
        raise ValueError("The cached tables do not match the requested orders or threshold")
    if seen_rows is None:
        seen_rows = min(MAX_DISTINCT_ROWS, len(tok_mm))
    if not (0 < info["num_rows"] <= fit_start < fit_start + fit_count <= seen_rows
            <= min(MAX_DISTINCT_ROWS, len(tok_mm))):
        raise ValueError("Calibration must be disjoint from the tables and inside the rows already seen")
    if ck_dir.resolve() == out_dir.resolve() or iters < 1:
        raise ValueError("Calibration requires a separate output directory and positive iteration count")
    bufs, sizes = _load_table_buffers(table_dir, orders)
    feats = extract_model_fit_features(ck_dir, tok_mm, fit_start, fit_count, device=device, batch_size=batch_size)

    cfg_dict = json.loads((ck_dir / "config.json").read_text(encoding="utf-8"))
    d_model = int(cfg_dict["hidden_size"])
    # Instantiate a small container for the gate and lookup methods. Set the
    # seed *before* initializing its first layer, independent of the HF load.
    ng_cfg = MegaFusionConfig(
        hidden_size=d_model,
        num_hidden_layers=1,
        attn_dim=64,
        head_dim=64,
        num_kv_heads=1,
        moe_experts=2,
        moe_topk=1,
        moe_expert_dim=16,
        moe_shared_dim=16,
        lex_tables=10,
        lex_buckets=16,
        lex_dim=4,
        lex_ple_rank=4,
        engram_layers=(),
        engram_post=False,
        value_embeds=0,
        morph_dim=4,
        morph_vocab_size=16,
        morph_nnz=16,
        mos_rank=4,
        delta_dim=16,
        delta_heads=2,
        pointer_dim=16,
        pointer_heads=4,
        vocab_size=int(cfg_dict["vocab_size"]),
        ngram_cmin=cmin,
        ngram_cmax=cmax,
        # Bind the actual buffers below instead of allocating a second copy.
        ngram_sizes={str(o): [0, 0] for o in orders},
        ngram_gate_hidden=GATE_WIDTH,
        ngram_gate_state=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        holder = MegaFusionForCausalLM(ng_cfg)
    for k, v in bufs.items():
        setattr(holder, k, v)

    arr = np.asarray(tok_mm[fit_start : fit_start + fit_count], dtype=np.int64)
    ids = torch.from_numpy(arr[:, :-1])
    y = torch.from_numpy(arr[:, 1:])

    with torch.no_grad():
        ctxs = holder.ng_context(ids)
        q_prob = holder.ng_target(ctxs, y)
        miss = torch.stack([1.0 - S / B for _h, _f, B, S in ctxs], dim=-1)

    lp, ent, lmax, hs = feats["lp"], feats["ent"], feats["lmax"], feats["hs"]
    pnet = lp.exp()

    gate_params = list(holder.ng_g1.parameters()) + list(holder.ng_g2.parameters()) + list(holder.ng_gh.parameters())
    with torch.no_grad():
        holder.ng_g2.weight.zero_()
        holder.ng_g2.bias.fill_(-2.0)
        holder.ng_g2.bias[0] = 2.0
        nn.init.zeros_(holder.ng_gh.weight)
    opt = torch.optim.Adam(gate_params, lr=lr)

    for _ in range(iters):
        opt.zero_grad()
        w = holder.ng_weights(ctxs, ent, lmax, hs)
        p_mix = pnet * (w[..., 0] + (w[..., 1:] * miss).sum(-1)) + (w[..., 1:] * q_prob).sum(-1)
        loss = -p_mix.clamp_min(1e-30).log().mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        w_final = holder.ng_weights(ctxs, ent, lmax, hs)
        p_final = pnet * (w_final[..., 0] + (w_final[..., 1:] * miss).sum(-1)) + (w_final[..., 1:] * q_prob).sum(-1)
        nll_net = float(-lp.mean().item())
        nll_mix = float(-p_final.clamp_min(1e-30).log().mean().item())
        mean_w = [round(v, 4) for v in w_final.mean((0, 1)).tolist()]

    # Package self-contained checkpoint
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ck_dir.iterdir():
        if fn.is_file() and fn.name not in ("model.safetensors", "config.json"):
            shutil.copy2(fn, out_dir / fn.name)

    sd = load_file(str(ck_dir / "model.safetensors"))
    sd.update(bufs)
    hsd = holder.state_dict()
    for k in ("ng_g1.weight", "ng_g1.bias", "ng_g2.weight", "ng_g2.bias", "ng_gh.weight"):
        sd[k] = hsd[k].detach().clone().float().contiguous()
    save_file({k: v.contiguous() for k, v in sd.items()}, str(out_dir / "model.safetensors"), metadata={"format": "pt"})

    cfg_dict.update(
        ngram_cmin=cmin,
        ngram_cmax=cmax,
        ngram_sizes=sizes,
        ngram_gate_hidden=GATE_WIDTH,
        ngram_gate_state=True,
    )
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    summary = {
        "nll_net": round(nll_net, 6),
        "nll_mix": round(nll_mix, 6),
        "delta_nll": round(nll_mix - nll_net, 6),
        "mean_weights": mean_w,
        "orders": orders,
        "seed": seed,
        "table_rows": info["num_rows"],
        "seen_rows": seen_rows,
        "gate_params": sum(p.numel() for p in gate_params),
        "table_entries": sum(b.numel() for b in bufs.values()),
        "table_bytes": sum(b.numel() * b.element_size() for b in bufs.values()),
        "fit_rows": [fit_start, fit_start + fit_count],
        "iters": iters,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "ngram_gate_fit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Stage-2 N-Gram attached -> {out_dir}: nll {nll_net:.5f} -> {nll_mix:.5f} (w={mean_w})", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build & attach Stage-2 PR #246 exact n-gram memory")
    ap.add_argument("--ck", type=Path, required=True, help="Input HF checkpoint directory")
    ap.add_argument("--tokens-mm", type=Path, required=True, help="Path to shard_0_tokens.uint16 memmap")
    ap.add_argument("--num-shard-rows", type=int, default=500_000)
    ap.add_argument("--table-rows", type=int, default=499_200)
    ap.add_argument("--fit-start", type=int, default=499_200)
    ap.add_argument("--fit-count", type=int, default=800)
    ap.add_argument("--table-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cmin", type=int, default=3)
    ap.add_argument("--cmax", type=int, default=7)
    ap.add_argument("--iters", type=int, default=GATE_STEPS)
    ap.add_argument("--seen-rows", type=int, required=True, help="Distinct rows seen by this checkpoint")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tok_mm = np.memmap(args.tokens_mm, dtype=np.uint16, mode="r", shape=(args.num_shard_rows, 1001))
    if not 0 < args.table_rows <= args.fit_start < args.fit_start + args.fit_count <= args.seen_rows <= min(len(tok_mm), MAX_DISTINCT_ROWS):
        ap.error("Tables and calibration must use disjoint, already-seen training rows")
    if not (args.table_dir / "info.json").is_file():
        build_ngram_tables(tok_mm, args.table_rows, args.table_dir, cmin=args.cmin, cmax=args.cmax)
    elif json.loads((args.table_dir / "info.json").read_text())["num_rows"] != args.table_rows:
        ap.error("Cached table length differs from --table-rows")
    fit_and_attach_ngram_memory(
        args.ck,
        args.table_dir,
        tok_mm,
        args.fit_start,
        args.fit_count,
        args.out,
        cmin=args.cmin,
        cmax=args.cmax,
        iters=args.iters,
        seen_rows=args.seen_rows,
        device=args.device,
    )
