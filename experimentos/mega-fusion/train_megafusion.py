"""Self-contained trainer for Mega-Fusion under strict Minigolfo rules (<=500k distinct rows, <=3e17 FLOPs).

Integrates:
- Wave-7 training recipe (1.53 epochs = 765k rows over <=500k sequential rows,
  epoch-scheduled dropout including MoME dropout, 3-phase Domain Annealing, WSD 1-sqrt 40%, EMA).
- Full Two-Sided SOAP 2D (PR #248) + NorMuon 3D NS-5 (PR #251) + Safe Dense AdEMAMix + MoME AdamW.
- Optional Global Exact Language-Weighted Quantile Balancing (PR #236) & Iberia-MoE repetition
  assignment masking (PR #206) strictly on repeated rows (>500k).
- Automatic live FLOPs audit BEFORE step 1 (refuses to launch if Stage 1 + Stage 2 > 3e17).
- Stage 2 is run separately on the exported checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit_megafusion import DEFAULT_STAGE2_RESERVE, MINIGOLFO_CAP, audit_flops_megafusion, max_steps_for_cap
from modeling_megafusion import (
    MegaFusionForCausalLM,
    PRESET_NAMES,
    build_tokenizer_tables,
    make_megafusion_config,
)
from optim_megafusion import MegaFusionOptimizer, is_mome_memory_param

DATA_REPO = "rubenfb23/parametro-golfo-train"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD_SHAS = {
    0: "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766",
}
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/"
    "1dc2be8e9559c217e6f86f5cdc2208691b317ba5/tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
SEQ_LEN = 1000

LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_R = {"es": 4.347, "ca": 3.452, "gl": 4.014, "eu": 3.567}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_tokenizer(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    if tok_path.is_file() and sha256_file(tok_path) == TOKENIZER_SHA256:
        return tok_path
    local_repo_tok = REPO_ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
    if local_repo_tok.is_file() and sha256_file(local_repo_tok) == TOKENIZER_SHA256:
        shutil.copyfile(local_repo_tok, tok_path)
        return tok_path
    tmp = tok_path.with_name(f"tokenizer.{os.getpid()}.tmp")
    urllib.request.urlretrieve(TOKENIZER_URL, tmp)
    got = sha256_file(tmp)
    if got != TOKENIZER_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Tokenizer SHA256 mismatch: {got}")
    os.replace(tmp, tok_path)
    return tok_path


def ensure_shard_cache(cache_dir: Path, shard: int = 0) -> tuple[Path, Path, Path, int]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    ready = cache_dir / f"shard_{shard}.json"
    tok_f = cache_dir / f"shard_{shard}_tokens.uint16"
    lang_f = cache_dir / f"shard_{shard}_lang.int8"
    wiki_f = cache_dir / f"shard_{shard}_wiki.uint8"
    if ready.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
        meta = json.loads(ready.read_text(encoding="utf-8"))
        return tok_f, lang_f, wiki_f, int(meta["num_rows"])

    fname = f"data/train-{shard:05d}-of-00004.parquet"
    p = Path(hf_hub_download(DATA_REPO, fname, repo_type="dataset", revision=DATA_REV))
    if shard in SHARD_SHAS and sha256_file(p) != SHARD_SHAS[shard]:
        raise ValueError(f"Shard {shard} SHA mismatch on {p}")

    avail = set(pq.ParquetFile(p).schema_arrow.names)
    cols = ["tokens"] + [c for c in ("lang", "source") if c in avail]
    tbl = pq.read_table(p, columns=cols)
    toks = tbl.column("tokens").combine_chunks().flatten().to_numpy().reshape(-1, SEQ_LEN + 1).astype(np.uint16)
    n = toks.shape[0]
    lids = np.zeros(n, dtype=np.int8)
    is_w = np.zeros(n, dtype=np.uint8)
    lmap = {"es": 0, "ca": 1, "gl": 2, "eu": 3}
    if "lang" in cols:
        for idx, lang_s in enumerate(tbl.column("lang").to_pylist()):
            lids[idx] = lmap.get(str(lang_s).lower(), 0)
    if "source" in cols:
        for idx, src_s in enumerate(tbl.column("source").to_pylist()):
            is_w[idx] = 1 if "wiki" in str(src_s).lower() else 0

    toks.tofile(tok_f)
    lids.tofile(lang_f)
    is_w.tofile(wiki_f)
    ready.write_text(json.dumps({"shard": shard, "num_rows": int(n)}) + "\n", encoding="utf-8")
    return tok_f, lang_f, wiki_f, int(n)


def load_strict_500k_stream(cache_dir: Path, distinct_rows: int):
    assert distinct_rows <= 500_000, f"Strict Minigolfo forbids distinct_rows={distinct_rows} > 500000!"
    tok_f, lang_f, wiki_f, n = ensure_shard_cache(cache_dir, shard=0)
    assert distinct_rows <= n
    tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, SEQ_LEN + 1))
    l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
    w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
    return tok_mm, np.array(l_mm[:distinct_rows], dtype=np.int8), np.array(w_mm[:distinct_rows], dtype=np.uint8)


def slice_wrap_2d(mm: np.memmap, start: int, end: int, wrap_rows: int) -> np.ndarray:
    s0 = start % wrap_rows
    e0 = s0 + (end - start)
    if e0 <= wrap_rows:
        return np.asarray(mm[s0:e0], dtype=np.int64)
    parts = [np.asarray(mm[s0:wrap_rows], dtype=np.int64)]
    rem = e0 - wrap_rows
    while rem > 0:
        take = min(wrap_rows, rem)
        parts.append(np.asarray(mm[0:take], dtype=np.int64))
        rem -= take
    return np.concatenate(parts, axis=0)


def slice_wrap_1d(arr: np.ndarray, start: int, end: int, wrap_rows: int) -> np.ndarray:
    s0 = start % wrap_rows
    e0 = s0 + (end - start)
    if e0 <= wrap_rows:
        return arr[s0:e0]
    parts = [arr[s0:wrap_rows]]
    rem = e0 - wrap_rows
    while rem > 0:
        take = min(wrap_rows, rem)
        parts.append(arr[0:take])
        rem -= take
    return np.concatenate(parts, axis=0)


def compute_row_weights(lids: np.ndarray, is_w: np.ndarray, lang_alpha: float, byte_lang_beta: float, wiki_boost: float) -> np.ndarray:
    idx_to_lang = ("es", "ca", "gl", "eu")
    lw_arr = np.array(
        [
            ((LANG_Q[l] / LANG_P[l]) ** lang_alpha) * ((LANG_R["es"] / LANG_R[l]) ** byte_lang_beta)
            for l in idx_to_lang
        ],
        dtype=np.float32,
    )
    rw = lw_arr[lids].copy()
    if wiki_boost != 1.0:
        rw *= np.where(is_w.astype(bool), np.float32(wiki_boost), np.float32(1.0))
    rw /= max(1e-8, float(rw.mean()))
    return rw


def dropout_schedule(frac: float, enabled: bool = True) -> tuple[float, float, float, float, float]:
    """Epoch-coupled dropout: (lex_drop, engram_drop, resid_drop, routed_drop, mome_drop)."""
    if not enabled:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    if frac < 0.58:
        return 0.08, 0.08, 0.02, 0.02, 0.08
    if frac < 0.88:
        return 0.12, 0.12, 0.03, 0.04, 0.12
    p = min(1.0, max(0.0, (frac - 0.88) / 0.12))
    lex_d = 0.12 * (1.0 - p) + 0.03 * p
    eng_d = 0.12 * (1.0 - p) + 0.03 * p
    res_d = 0.03 * (1.0 - p)
    rt_d = 0.04 * (1.0 - p)
    mome_d = 0.12 * (1.0 - p) + 0.03 * p
    return lex_d, eng_d, res_d, rt_d, mome_d


def save_hf_checkpoint(net: MegaFusionForCausalLM, state_dict: dict, tok_path: Path, dst: Path) -> dict:
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    net.save_pretrained(tmp, state_dict=state_dict, safe_serialization=True)
    shutil.copyfile(tok_path, tmp / "tokenizer.json")
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "clean_up_tokenization_spaces": False,
    }
    (tmp / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(SCRIPT_DIR / "modeling_megafusion.py", tmp / "modeling_megafusion.py")
    cfg_p = tmp / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "modeling_megafusion.MegaFusionConfig",
        "AutoModelForCausalLM": "modeling_megafusion.MegaFusionForCausalLM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)
    return {
        "model_safetensors_sha256": sha256_file(dst / "model.safetensors"),
        "config_json_sha256": sha256_file(dst / "config.json"),
        "modeling_sha256": sha256_file(dst / "modeling_megafusion.py"),
    }


def save_snapshot(dst_file: Path, step: int, elapsed_s: float, net: MegaFusionForCausalLM,
                  ema: dict | None, opt, *, recipe_id: str, scaler: dict):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "ema": ({k: v.detach().cpu() for k, v in ema.items()} if ema is not None else None),
        "opt": opt.state_dict(),
        "recipe_id": recipe_id,
        "scaler": scaler,
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if next(net.parameters()).is_cuda else None,
    }
    tmp = dst_file.with_name(dst_file.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst_file)


def load_snapshot(src_file: Path, net: MegaFusionForCausalLM, ema: dict | None, opt, device: str,
                  *, recipe_id: str):
    # Avoid a second GPU-resident copy of all optimizer states on resume.
    payload = torch.load(src_file, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("recipe_id") != recipe_id:
        raise ValueError("The snapshot and this run have different training recipes")
    net.load_state_dict(payload["model"], strict=True)
    if ema is not None:
        if ema.keys() != payload["ema"].keys():
            raise ValueError("EMA keys differ from the saved model")
        for k, v in payload["ema"].items():
            ema[k].copy_(v)
    opt.load_state_dict(payload["opt"], device)
    torch.set_rng_state(payload["rng"])
    if payload["cuda_rng"] is not None:
        torch.cuda.set_rng_state(payload["cuda_rng"], device)
    return int(payload["step"]), float(payload["elapsed_s"]), payload["scaler"]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train Mega-Fusion under strict Minigolfo rules")
    ap.add_argument("--preset", choices=PRESET_NAMES, default="megafusion_v1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("resultados/cache"))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-rows", type=int, default=765_000, help="Total training rows (765000 = 11953 steps @ B=64)")
    ap.add_argument("--wrap-rows", type=int, default=500_000, help="Strict distinct sequential rows cap (<=500000)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=32)
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--opt-2d", choices=("soap", "normuon"), default="soap")
    ap.add_argument("--expert-ns-iters", type=int, default=5)
    ap.add_argument("--no-ademamix", action="store_true")
    ap.add_argument("--lr-matrix", type=float, default=0.013)
    ap.add_argument("--lr-soap", type=float, default=0.0014)
    ap.add_argument("--lr-mome", type=float, default=0.06)
    ap.add_argument("--wd-mome", type=float, default=0.02)
    ap.add_argument("--ema-rate", type=float, default=0.0020)
    ap.add_argument("--router-bias-gamma", type=float, default=0.005)
    ap.add_argument("--rep-assign-mask-p", type=float, default=None)
    ap.add_argument("--cfg-override", type=str, default=None, help="JSON dict of config overrides for ablations")
    ap.add_argument("--no-dropout", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    ap.add_argument("--save-raw-ck100", action="store_true")
    ap.add_argument("--stage2-reserve", type=int, default=DEFAULT_STAGE2_RESERVE)
    ap.add_argument("--auto-fill-budget", action="store_true", help="Auto-scale steps up to exact 3e17 cap minus Stage-2 reserve")
    ap.add_argument("--stop-after-step", type=int, default=None)
    return ap


def main():
    args = build_parser().parse_args()
    if not 0 < args.wrap_rows <= 500_000:
        raise ValueError("Minigolfo uses 1..500,000 distinct sequential rows")
    if not 0 < args.micro <= args.batch <= args.max_rows or args.batch % args.micro:
        raise ValueError("Expected a positive integral number of batches and microbatches")
    if args.stop_after_step is not None and args.stop_after_step <= 0:
        raise ValueError("--stop-after-step must be positive")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    args.out.mkdir(parents=True, exist_ok=True)
    tok_path = ensure_tokenizer(args.cache_dir)
    vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    tables = build_tokenizer_tables(vocab)

    cfg = make_megafusion_config(
        args.preset,
        morph_vocab_size=int(tables["morph_vocab_size"].item()),
        morph_nnz=int(tables["morph_indices"].numel()),
    )
    if args.rep_assign_mask_p is not None:
        cfg.rep_assign_mask_p = float(args.rep_assign_mask_p)
    if args.cfg_override:
        for k, v in json.loads(args.cfg_override).items():
            setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
        cfg.validate()

    net = MegaFusionForCausalLM(cfg).to(device)
    net.load_tokenizer_tables(tables)

    steps = args.max_rows // args.batch
    total_rows = steps * args.batch
    distinct_rows = min(args.wrap_rows, total_rows)
    filas_repetidas = max(0, total_rows - distinct_rows)

    opt = MegaFusionOptimizer(
        net,
        opt_2d=args.opt_2d,
        batch=args.batch,
        lr_matrix=args.lr_matrix,
        lr_soap=args.lr_soap,
        lr_mome=args.lr_mome,
        wd_mome=args.wd_mome,
        expert_ns_iters=args.expert_ns_iters,
        use_ademamix=not args.no_ademamix,
    )

    use_ema = args.ema_rate > 0.0
    if args.auto_fill_budget:
        steps, budget = max_steps_for_cap(
            net,
            opt,
            batch=args.batch,
            micro=args.micro,
            seq_len=SEQ_LEN,
            device=device,
            use_ema=use_ema,
            ema_exclude_mome=True,
            stage2_reserve=args.stage2_reserve,
            grad_checkpoint=args.grad_checkpoint,
            target_cap=MINIGOLFO_CAP,
        )
        total_rows = steps * args.batch
        distinct_rows = min(args.wrap_rows, total_rows)
        filas_repetidas = max(0, total_rows - distinct_rows)
    else:
        budget = audit_flops_megafusion(
            net,
            opt,
            batch=args.batch,
            micro=args.micro,
            steps=steps,
            seq_len=SEQ_LEN,
            device=device,
            use_ema=use_ema,
            ema_exclude_mome=True,
            stage2_reserve=args.stage2_reserve,
            grad_checkpoint=args.grad_checkpoint,
        )
    print("FLOPS_AUDIT:", json.dumps(budget), flush=True)
    if not budget["within_minigolfo_cap"]:
        raise ValueError(
            f"Preset {args.preset} exceeds Minigolfo 3e17 cap: {budget['flops_reported_total']} > {MINIGOLFO_CAP}"
        )

    tok_mm, lids, is_w = load_strict_500k_stream(args.cache_dir, distinct_rows)
    rbw_all = compute_row_weights(lids, is_w, lang_alpha=1.0, byte_lang_beta=0.70, wiki_boost=1.0)
    rw_p1 = compute_row_weights(lids, is_w, lang_alpha=0.60, byte_lang_beta=0.50, wiki_boost=1.60)
    rw_p2 = compute_row_weights(lids, is_w, lang_alpha=0.85, byte_lang_beta=0.70, wiki_boost=3.00)
    rw_p3 = compute_row_weights(lids, is_w, lang_alpha=0.95, byte_lang_beta=0.85, wiki_boost=5.50)

    ema = (
        {
            k: v.detach().clone().float()
            for k, v in net.state_dict().items()
            if v.is_floating_point() and not is_mome_memory_param(k)
        }
        if use_ema
        else None
    )

    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, steps * p // 100): p for p in cut_pcts}
    if not cut_pcts or len(cuts) != len(cut_pcts) or not all(0 < p <= 100 for p in cut_pcts):
        raise ValueError("Checkpoints must be distinct steps between 1% and 100%")
    run_steps = min(steps, args.stop_after_step) if args.stop_after_step is not None else steps

    if args.amp_dtype == "auto":
        has_native_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        amp_dtype = torch.bfloat16 if has_native_bf16 else (torch.float16 if device == "cuda" else torch.float32)
    elif args.amp_dtype == "bf16":
        amp_dtype = torch.bfloat16
    elif args.amp_dtype == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.float32
    use_amp = (device == "cuda") and (amp_dtype in (torch.bfloat16, torch.float16))
    if device != "cuda" and amp_dtype != torch.float32:
        raise ValueError("The CPU trainer runs in float32")
    if amp_dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        raise ValueError("Use --amp-dtype auto on hardware without native BF16")
    use_compile = (
        not args.no_compile and not args.grad_checkpoint and amp_dtype == torch.bfloat16
        and torch.cuda.get_device_capability()[0] >= 9
    )
    obj_fn = torch.compile(net.objective, dynamic=False) if use_compile else net.objective
    use_fp16_scaler = use_amp and (amp_dtype == torch.float16)
    fp16_scale = 2048.0 if use_fp16_scaler else 1.0
    fp16_growth_tracker = 0
    fp16_skipped_steps = 0

    meta = {
        "preset": args.preset,
        "opt_2d": args.opt_2d,
        "expert_ns_iters": args.expert_ns_iters,
        "torch": str(torch.__version__),
        "device": device,
        "precision": str(amp_dtype),
        "compile": use_compile,
        "dropout": not args.no_dropout,
        "cuts": cut_pcts,
        "ema_rate": args.ema_rate,
        "router_bias_gamma": args.router_bias_gamma,
        "lr_matrix": args.lr_matrix,
        "lr_soap": args.lr_soap,
        "lr_mome": args.lr_mome,
        "wd_mome": args.wd_mome,
        "train_revision": DATA_REV,
        "shard_sha256": SHARD_SHAS[0],
        "tokenizer_sha256": TOKENIZER_SHA256,
        "use_ademamix": not args.no_ademamix,
        "seed": args.seed,
        "batch": args.batch,
        "micro": args.micro,
        "steps": steps,
        "tokens": total_rows * SEQ_LEN,
        "distinct_rows": distinct_rows,
        "filas_repetidas": filas_repetidas,
        "epochs": round(total_rows / float(distinct_rows), 4),
        "budget": budget,
        "param_groups": opt.param_summary(),
        "config": cfg.to_dict(),
    }
    recipe_id = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    meta["recipe_id"] = recipe_id
    start_step, elapsed_prev = 0, 0.0
    resume_file = args.out / "_resume" / "state.pt"
    if resume_file.is_file():
        start_step, elapsed_prev, scaler = load_snapshot(
            resume_file, net, ema, opt, device, recipe_id=recipe_id
        )
        fp16_scale = scaler["scale"]
        fp16_growth_tracker = scaler["growth"]
        fp16_skipped_steps = scaler["skips"]
        if start_step > run_steps:
            raise ValueError("--stop-after-step precedes the saved training step")
        print(f"RESUMED from step {start_step}/{steps}", flush=True)
    elif (args.out / "resumen.json").exists():
        raise ValueError("This output directory already contains a completed run")
    (args.out / "receta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    sd_ref = net.state_dict()
    ema_keys = list(ema.keys()) if ema is not None else []
    ema_params = [sd_ref[k] for k in ema_keys]
    ema_vals = [ema[k] for k in ema_keys] if ema is not None else []

    z_scale_t = torch.tensor(1.0, device=device, dtype=torch.float32)
    lex_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    eng_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    res_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    rt_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    mome_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)

    t0 = time.monotonic()
    last_save = t0
    n_micros = args.batch // args.micro
    total_experts_cat = sum(layer.moe_experts for layer in net.layers)

    with (args.out / "log.jsonl").open("a" if start_step > 0 else "w", buffering=1, encoding="utf-8") as log_f:
        for i in range(start_step, run_steps):
            step = i + 1
            frac = step / max(1.0, float(steps))
            do_log = step <= 3 or step % 100 == 0 or step in cuts or step == run_steps

            net.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device)
            bal_cat_acc = torch.zeros(total_experts_cat, device=device, dtype=torch.float32)
            unw_acc = 0.0

            s_idx, e_idx = i * args.batch, step * args.batch
            tok_np = slice_wrap_2d(tok_mm, s_idx, e_idx, wrap_rows=distinct_rows)
            rbw_np = slice_wrap_1d(rbw_all, s_idx, e_idx, wrap_rows=distinct_rows)
            rw_src = rw_p1 if frac <= 0.60 else (rw_p2 if frac <= 0.80 else rw_p3)
            rw_np = slice_wrap_1d(rw_src, s_idx, e_idx, wrap_rows=distinct_rows)

            ld, ed, rd, rtd, md = dropout_schedule(frac, enabled=not args.no_dropout)
            lex_drop_t.fill_(ld)
            eng_drop_t.fill_(ed)
            res_drop_t.fill_(rd)
            rt_drop_t.fill_(rtd)
            mome_drop_t.fill_(md)
            z_scale_t.fill_(0.5 if frac > 0.60 else 1.0)

            for m_idx in range(n_micros):
                m0, m1 = m_idx * args.micro, (m_idx + 1) * args.micro
                arr_m = tok_np[m0:m1]
                ids_m = torch.from_numpy(arr_m[:, :-1]).to(device, non_blocking=True)
                y_m = torch.from_numpy(arr_m[:, 1:]).to(device, non_blocking=True)
                rw_m = torch.from_numpy(rw_np[m0:m1]).to(device, non_blocking=True)
                rbw_m = torch.from_numpy(rbw_np[m0:m1]).to(device, non_blocking=True)
                row_global = torch.arange(s_idx + m0, s_idx + m1, device=device)
                rep_mask = (row_global >= distinct_rows) if cfg.rep_assign_mask_p > 0.0 else None

                with torch.autocast(device, dtype=amp_dtype, enabled=use_amp):
                    loss_m, tok_nll_m, bal_cat_m = obj_fn(
                        ids_m,
                        y_m,
                        row_weights=rw_m,
                        global_rw_norm=True,
                        z_loss_scale=z_scale_t,
                        router_row_weights=rbw_m,
                        lex_drop=lex_drop_t,
                        engram_drop=eng_drop_t,
                        resid_drop=res_drop_t,
                        routed_drop=rt_drop_t,
                        mome_drop=mome_drop_t,
                        use_grouped_mm=(device == "cuda"),
                        rep_row_mask=rep_mask,
                        grad_checkpoint=args.grad_checkpoint,
                    )
                scaled_loss = (loss_m / float(n_micros)) * fp16_scale if use_fp16_scaler else (loss_m / float(n_micros))
                scaled_loss.backward()
                net.collect_quantiles()
                loss_acc = loss_acc + loss_m.detach() / float(n_micros)
                bal_cat_acc = bal_cat_acc + bal_cat_m.detach()
                unw_acc += float(tok_nll_m.mean().item()) / float(n_micros)

            step_ok = True
            if use_fp16_scaler:
                grads_with_val = [p.grad for p in net.parameters() if p.grad is not None]
                if grads_with_val:
                    # Check all tensors with one transfer to the host per step.
                    torch._foreach_mul_(grads_with_val, 1.0 / fp16_scale)
                    step_ok = bool(torch.isfinite(torch.stack(torch._foreach_norm(grads_with_val))).all())
                if not step_ok:
                    fp16_skipped_steps += 1
                    fp16_scale = max(1.0, fp16_scale * 0.5)
                    fp16_growth_tracker = 0
                    net.discard_router_stats()
                    grad_norm = float("nan")
                    lr_now = 0.0
                else:
                    fp16_growth_tracker += 1
                    if fp16_growth_tracker >= 200:
                        fp16_scale = min(65536.0, fp16_scale * 2.0)
                        fp16_growth_tracker = 0

            if step_ok:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True).item())
                lr_now = opt.step(i, steps)
                gamma = args.router_bias_gamma if frac < 0.85 else 0.0
                net.update_router_state(net.split_bal_loads(bal_cat_acc), gamma=gamma)

                if ema is not None:
                    alpha_ema = max(args.ema_rate, 1.0 / float(step))
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_vals, ema_params, alpha_ema)

            if do_log or not step_ok:
                elapsed = elapsed_prev + (time.monotonic() - t0)
                rec = {
                    "step": step,
                    "tokens": step * args.batch * SEQ_LEN,
                    "loss": round(float(loss_acc.item()), 5),
                    "unw_nll": round(unw_acc, 5),
                    "grad_norm": round(grad_norm, 4) if step_ok else None,
                    "fp16_scale": fp16_scale,
                    "fp16_skips": fp16_skipped_steps,
                    "lr": round(lr_now, 6),
                    "elapsed_s": round(elapsed, 1),
                }
                log_f.write(json.dumps(rec) + "\n")
                print(
                    f"step {step:5d}/{steps} | loss={rec['loss']:.4f} | unw_nll={rec['unw_nll']:.4f} | "
                    f"gn={grad_norm:.3f} | lr={rec['lr']:.5f} | skips={fp16_skipped_steps} | {rec['elapsed_s']:.0f}s",
                    flush=True,
                )

            if step in cuts:
                pct = cuts[step]
                sd_export = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                if ema is not None:
                    for k, v in ema.items():
                        sd_export[k] = v.detach().cpu()
                save_hf_checkpoint(net, sd_export, tok_path, args.out / f"ck_{pct:03d}")
                del sd_export
                if pct == 100 and args.save_raw_ck100:
                    sd_raw = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                    save_hf_checkpoint(net, sd_raw, tok_path, args.out / "ck_100_raw")
                    del sd_raw
                gc.collect()

            now = time.monotonic()
            if step < steps and (now - last_save >= 600.0 or step == run_steps):
                save_snapshot(
                    resume_file, step, elapsed_prev + (now - t0), net, ema, opt, recipe_id=recipe_id,
                    scaler={"scale": fp16_scale, "growth": fp16_growth_tracker, "skips": fp16_skipped_steps},
                )
                last_save = now

    elapsed_total = elapsed_prev + (time.monotonic() - t0)
    summary = {
        "preset": args.preset,
        "steps": run_steps,
        "tokens": run_steps * args.batch * SEQ_LEN,
        "completed": run_steps == steps,
        "distinct_rows": min(distinct_rows, run_steps * args.batch),
        "filas_repetidas": max(0, run_steps * args.batch - distinct_rows),
        "fp16_skips": fp16_skipped_steps,
        "horas_gpu": round(elapsed_total / 3600.0, 4) if device == "cuda" else 0.0,
        "tokens_por_s": round((run_steps * args.batch * SEQ_LEN) / max(elapsed_total, 1e-6), 1),
        "vram_max_gb": round(torch.cuda.max_memory_allocated() / (1 << 30), 2) if device == "cuda" else 0.0,
        "budget": budget,
    }
    summary_file = "resumen.json" if run_steps == steps else "progreso.json"
    (args.out / summary_file).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if run_steps == steps:
        resume_file.unlink(missing_ok=True)
        (args.out / "progreso.json").unlink(missing_ok=True)
    print("DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
