"""Modal B200/H200 runner for Mega-Fusion (Stage 1 training + Stage 2 N-Gram memory + official lm_eval).

Usage from repository root:
    modal run experimentos/mega-fusion/modal_app.py::prepare_data
    modal run --detach experimentos/mega-fusion/modal_app.py::run_full --preset megafusion_v1
    modal run --detach experimentos/mega-fusion/modal_app.py::run_full --preset megafusion_v1_ve_lite
    modal run --detach experimentos/mega-fusion/modal_app.py::run_full --preset megafusion_v1_latentpp
    modal run experimentos/mega-fusion/modal_app.py::download_results --run-name full_megafusion_v1_s101
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("minigolfo-megafusion")
vol = modal.Volume.from_name("minigolfo-megafusion", create_if_missing=True)
LOCAL = Path(__file__).resolve().parent
ROOT = LOCAL.parent.parent
CODE = Path("/project/experimentos/mega-fusion")
CACHE = Path("/vol/cache")
EVAL = CACHE / "evals/bpb_heldout"
RUNS = Path("/vol/runs")
CUTS = (10, 25, 50, 75, 100)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.9.0",
        "transformers==4.57.6",
        "lm_eval[hf]==0.4.13",
        "datasets==4.4.2",
        "pyarrow>=17",
        "safetensors",
        "accelerate",
        "numpy",
    )
    .add_local_dir(ROOT / "evals/bpb_heldout", "/project/evals/bpb_heldout", ignore=["**/__pycache__/**"])
    .add_local_file(
        ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json",
        "/project/tokenizer/spanislm-16k-baseline/tokenizer.json",
    )
)
for fn in (
    "modeling_megafusion.py",
    "optim_megafusion.py",
    "flops_audit_megafusion.py",
    "train_megafusion.py",
    "ngram_memory.py",
    "novelty_probe.py",
):
    image = image.add_local_file(LOCAL / fn, str(CODE / fn))


@app.function(image=image, volumes={"/vol": vol}, cpu=4, memory=16384, timeout=3600)
def prepare_remote():
    vol.reload()
    sys.path.insert(0, str(CODE))
    from train_megafusion import ensure_shard_cache, ensure_tokenizer

    ensure_tokenizer(CACHE)
    _, _, _, rows = ensure_shard_cache(CACHE, shard=0)
    shutil.copytree("/project/evals/bpb_heldout", EVAL, dirs_exist_ok=True)
    subprocess.run([sys.executable, str(EVAL / "tools/verify_bpb_heldout.py")], check=True)
    vol.commit()
    return {"train_rows": rows}


def _official_eval(ck_dir: Path, eval_dir: Path):
    eval_dir.mkdir(parents=True, exist_ok=True)
    results = list(eval_dir.rglob("results_*.json"))
    if not results:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "lm_eval",
                "--model",
                "hf",
                "--model_args",
                f"pretrained={ck_dir},prefix_token_id=1,trust_remote_code=True,dtype=float32",
                "--tasks",
                "spanislm_bpb_heldout",
                "--include_path",
                str(EVAL / "tasks"),
                "--batch_size",
                "16",
                "--output_path",
                str(eval_dir),
            ],
            check=True,
        )
        results = list(eval_dir.rglob("results_*.json"))
    proc = subprocess.run(
        [sys.executable, str(EVAL / "tools/bpb_ponderado.py"), str(results[0])],
        text=True,
        capture_output=True,
        check=True,
    )
    return {k.strip(): float(v) for k, v in (line.split(":", 1) for line in proc.stdout.splitlines())}


@app.function(image=image, volumes={"/vol": vol}, gpu=["B200", "H200"], cpu=8, memory=65536, timeout=24 * 3600)
def train_remote(
    preset: str,
    max_rows: int = 765_000,
    seed: int = 101,
    batch: int = 64,
    micro: int = 32,
    opt_2d: str = "soap",
    expert_ns_iters: int = 5,
    attach_stage2: bool = True,
    auto_fill_budget: bool = False,
    rep_assign_mask_p: float = 0.0,
):
    vol.reload()
    sys.path.insert(0, str(CODE))
    from ngram_memory import DEFAULT_CUT_SPLITS, build_ngram_tables, fit_and_attach_ngram_memory
    import numpy as np

    extra_tag = "_fill" if auto_fill_budget else ""
    if rep_assign_mask_p > 0.0:
        extra_tag += f"_rep{int(round(rep_assign_mask_p * 100))}"
    tag = (
        f"full_{preset}_{opt_2d}_ns{expert_ns_iters}{extra_tag}_s{seed}"
        if (max_rows >= 700_000 or auto_fill_budget)
        else f"pilot{max_rows}_{preset}{extra_tag}_s{seed}"
    )
    out = RUNS / tag
    cuts = CUTS if (max_rows >= 700_000 or auto_fill_budget) else (100,)

    if not (out / "resumen.json").is_file():
        cmd = [
            sys.executable,
            str(CODE / "train_megafusion.py"),
            "--preset",
            preset,
            "--out",
            str(out),
            "--cache-dir",
            str(CACHE),
            "--seed",
            str(seed),
            "--max-rows",
            str(max_rows),
            "--wrap-rows",
            "500000",
            "--batch",
            str(batch),
            "--micro",
            str(micro),
            "--opt-2d",
            opt_2d,
            "--expert-ns-iters",
            str(expert_ns_iters),
            "--cuts",
            ",".join(map(str, cuts)),
            "--save-raw-ck100",
        ]
        if auto_fill_budget:
            cmd.append("--auto-fill-budget")
        if rep_assign_mask_p > 0.0:
            cmd += ["--rep-assign-mask-p", str(rep_assign_mask_p)]
        subprocess.run(cmd, check=True)
        vol.commit()

    resumen = json.loads((out / "resumen.json").read_text(encoding="utf-8"))
    total_steps = int(resumen["steps"])

    scores: dict[str, dict] = {}
    for pct in cuts:
        ck = f"ck_{pct:03d}"
        scores[ck] = _official_eval(out / ck, out / "eval_bpb" / ck)
        print(f"STAGE1 {ck}: {json.dumps(scores[ck])}", flush=True)
        vol.commit()

    if attach_stage2 and (max_rows >= 700_000 or auto_fill_budget):
        shard_meta = json.loads((CACHE / "shard_0.json").read_text(encoding="utf-8"))
        tok_mm = np.memmap(
            CACHE / "shard_0_tokens.uint16",
            dtype=np.uint16,
            mode="r",
            shape=(int(shard_meta["num_rows"]), 1001),
        )
        ng_root = CACHE / "ngram_tables"
        for pct in cuts:
            ck = f"ck_{pct:03d}"
            seen_rows = min(500_000, max(1, total_steps * pct // 100) * batch)
            tbl_rows, fit_start, fit_cnt = DEFAULT_CUT_SPLITS[ck]
            assert tbl_rows <= fit_start and fit_start + fit_cnt <= seen_rows, (
                f"Cut {ck} split ({tbl_rows}, {fit_start}+{fit_cnt}) exceeds seen_rows={seen_rows}"
            )
            tbl_dir = ng_root / f"R{tbl_rows}"
            if not (tbl_dir / "info.json").is_file():
                build_ngram_tables(tok_mm, tbl_rows, tbl_dir, cmin=3, cmax=7)
                vol.commit()
            out_ng = out / f"{ck}_ng"
            fit_and_attach_ngram_memory(
                out / ck, tbl_dir, tok_mm, fit_start, fit_cnt, out_ng, device="cuda"
            )
            scores[f"{ck}_ng"] = _official_eval(out_ng, out / "eval_bpb" / f"{ck}_ng")
            print(f"STAGE2 {ck}_ng: {json.dumps(scores[f'{ck}_ng'])}", flush=True)
            vol.commit()

    (out / "official_eval_summary.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return {"run_name": tag, "scores": scores}


@app.function(image=image, volumes={"/vol": vol}, cpu=2, memory=4096, timeout=600)
def fetch_run_summaries(run_name: str) -> dict:
    vol.reload()
    out = RUNS / run_name
    payload = {}
    for fn in ("receta.json", "resumen.json", "official_eval_summary.json"):
        p = out / fn
        if p.is_file():
            payload[fn] = json.loads(p.read_text(encoding="utf-8"))
    return payload


@app.local_entrypoint()
def download_results(run_name: str):
    print(json.dumps(fetch_run_summaries.remote(run_name), indent=2))


@app.local_entrypoint()
def prepare_data():
    print(prepare_remote.remote())


@app.local_entrypoint()
def run_full(
    preset: str = "megafusion_v1",
    seed: int = 101,
    max_rows: int = 765_000,
    batch: int = 64,
    micro: int = 32,
    opt_2d: str = "soap",
    expert_ns_iters: int = 5,
    attach_stage2: bool = True,
    auto_fill_budget: bool = False,
    rep_assign_mask_p: float = 0.0,
):
    prepare_data()
    print(
        json.dumps(
            train_remote.remote(
                preset=preset,
                max_rows=max_rows,
                seed=seed,
                batch=batch,
                micro=micro,
                opt_2d=opt_2d,
                expert_ns_iters=expert_ns_iters,
                attach_stage2=attach_stage2,
                auto_fill_budget=auto_fill_budget,
                rep_assign_mask_p=rep_assign_mask_p,
            ),
            indent=2,
        )
    )
