"""Comprehensive unit, causality, parity, Stage-2 N-Gram, and optimizer tests for Mega-Fusion."""
from __future__ import annotations

import importlib.util
import json
import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit_megafusion import audit_flops_megafusion, count_model_params_megafusion, max_steps_for_cap
from modeling_megafusion import (
    _eval_experts,
    _ng_prefix_weights,
    _prefix_attention,
    apply_spline_kan7,
    MegaFusionConfig,
    MegaFusionForCausalLM,
    PRESET_NAMES,
    build_tokenizer_tables,
    make_megafusion_config,
)
from ngram_memory import _count_pairs, build_ngram_tables, cut_split, fit_and_attach_ngram_memory, memory_budget
from novelty_probe import measure_depth_novelty
from optim_megafusion import MegaFusionOptimizer, is_mome_memory_param
from train_megafusion import load_snapshot, save_hf_checkpoint, save_snapshot


def _tiny_cfg(**overrides) -> MegaFusionConfig:
    base = dict(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        attn_dim=64,
        head_dim=16,
        num_kv_heads=2,
        moe_experts=4,
        moe_topk=2,
        moe_expert_dim=32,
        moe_shared_dim=48,
        value_embeds=1,
        readout_layers=(1,),
        backout_layer=2,
        lex_tables=10,
        lex_buckets=64,
        lex_dim=8,
        lex_ple_rank=8,
        engram_layers=(1, 2),
        engram_post=True,
        engram_tables=2,
        engram_buckets=64,
        engram_dim=8,
        morph_dim=8,
        morph_vocab_size=32,
        morph_nnz=256,
        mos_rank=8,
        delta_dim=16,
        delta_heads=2,
        pointer_dim=16,
        pointer_heads=4,
        pointer_dist_buckets=8,
        dpc_heads=3,
        dpc_head_dim=16,
        dpc_axis_dim=16,
        dpc_axis_rank=8,
        dpc_chunk_size=8,
        max_position_embeddings=64,
        loss_chunks=2,
    )
    base.update(overrides)
    return MegaFusionConfig(**base)


def _populate_synthetic_morph(net: MegaFusionForCausalLM):
    v = net.config.vocab_size
    mv = net.config.morph_vocab_size
    tables = {
        "canon_table": torch.arange(v, dtype=torch.long) % max(2, v // 2),
        "suffix_table": torch.arange(v, dtype=torch.long) % max(2, v // 3),
        "prefix_table": torch.arange(v, dtype=torch.long) % max(2, v // 4),
        "suffix4_table": torch.arange(v, dtype=torch.long) % max(2, v // 5),
        "morph_indices": torch.arange(v, dtype=torch.long) % mv,
        "morph_offsets": torch.arange(v + 1, dtype=torch.long),
    }
    net.load_tokenizer_tables(tables)


def _perturb_zero_init_params(net: MegaFusionForCausalLM, seed: int = 777):
    """Non-zero all zero-initialized gates/scales/splines so causality tests truly exercise every path."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if p.abs().max().item() == 0.0:
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.15)
            elif "spline_coeff" in name or name in ("kan_read_coeff", "delta3_spline_coeff"):
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.1)


class TestMegaFusion(unittest.TestCase):
    def _assert_pr149_and_eos(self, cfg: MegaFusionConfig, label: str):
        torch.manual_seed(42)
        net = MegaFusionForCausalLM(cfg)
        _populate_synthetic_morph(net)
        _perturb_zero_init_params(net)
        net.eval()

        b, t = 2, 24
        ids = torch.randint(2, cfg.vocab_size, (b, t))
        ids[:, 10] = cfg.eos_token_id  # document boundary at position 10

        with torch.no_grad():
            lp_base = net(ids).logits

            # 1) Normalization: logsumexp == 0
            lse_err = lp_base.logsumexp(dim=-1).abs().max().item()
            self.assertLess(lse_err, 1e-6, f"[{label}] logsumexp error {lse_err}")

            # 2) Strict future causality: mutate tokens strictly after cut=14
            cut = 14
            ids_fut = ids.clone()
            ids_fut[:, cut + 1 :] = torch.randint(2, cfg.vocab_size, (b, t - cut - 1))
            lp_fut = net(ids_fut).logits
            fut_diff = (lp_base[:, : cut + 1] - lp_fut[:, : cut + 1]).abs().max().item()
            self.assertEqual(fut_diff, 0.0, f"[{label}] future causality violation: {fut_diff}")

            # 3) Strict cross-EOS document isolation: mutate doc 1 (pos < 10), verify doc 2 (pos > 10) unchanged!
            ids_doc = ids.clone()
            ids_doc[:, :10] = torch.randint(2, cfg.vocab_size, (b, 10))
            lp_doc = net(ids_doc).logits
            doc_diff = (lp_base[:, 11:] - lp_doc[:, 11:]).abs().max().item()
            self.assertEqual(doc_diff, 0.0, f"[{label}] cross-EOS document leak: {doc_diff}")

            # 4) Batch invariance: row 0 evaluated alone vs in batch
            lp_solo = net(ids[:1]).logits
            batch_diff = (lp_base[:1] - lp_solo).abs().max().item()
            self.assertLess(batch_diff, 1e-5, f"[{label}] batch invariance drift: {batch_diff}")

    def test_01_causality_eos_batch_matrix(self):
        # A) SOTA Control
        self._assert_pr149_and_eos(_tiny_cfg(), "sota_control")

        # B) Flagship fusion (MoME + CRT Bigram-MoME + MoME-KV + Cross-SplineKAN + kan_read + delta3 + Mosaic + AttnRes + anti-ghost)
        self._assert_pr149_and_eos(
            _tiny_cfg(
                value_embeds=0,
                use_mome=True,
                mome_layers=(1, 3),
                mome_slots=4,
                mome_topk=2,
                use_bigram_mome=True,
                bigram_layers=(0, 2),
                bigram_buckets=512,
                bigram_slots=4,
                bigram_topk=2,
                use_mome_shared_slot=True,
                use_mome_kv=True,
                mosaic_layers=(1, 2, 3),
                mosaic_init=0.5,
                use_cross_spline_shared=True,
                cross_spline_init="kan_v4",
                use_kan_read=True,
                use_delta3_spline=True,
                use_latent_attnres=True,
                attnres_key_dim=16,
                moe_ghost_mask=True,
            ),
            "megafusion_v1_tiny",
        )

        # C) Full Kitchen-Sink (Dual-Subspace LatentMoE++ + Tapered + DPCNetLite + MoME + KAN v4 + Mosaic + QB + rep mask)
        self._assert_pr149_and_eos(
            _tiny_cfg(
                moe_mode="latent_pp",
                moe_subspaces=2,
                moe_latent_dim=24,
                moe_experts=8,
                moe_experts_per_layer=(4, 6, 8, 10),
                moe_topk=4,
                moe_expert_dim=24,
                moe_latent_norm=True,
                moe_latent_up_norm=True,
                moe_radial_gain=True,
                moe_quantile_balance=True,
                moe_qb_lang_lambda=0.5,
                moe_ghost_mask=True,
                use_latent_attnres=True,
                value_embeds=0,
                use_mome=True,
                mome_layers=(1, 3),
                mome_slots=4,
                mome_topk=2,
                use_bigram_mome=True,
                bigram_layers=(0, 2),
                bigram_buckets=512,
                bigram_slots=4,
                bigram_topk=2,
                use_mome_kv=True,
                mosaic_layers=(0, 2, 3),
                dpc_layers=(1,),
                use_cross_spline_shared=True,
                cross_spline_init="kan_v4",
                use_kan_read=True,
                use_delta3_spline=True,
                rep_assign_mask_p=0.15,
            ),
            "megafusion_all_tiny",
        )

    def test_02_exact_parity_with_pr248_sota(self):
        """Verify sota_control produces bit/float-exact parity with PR #248 modeling_w7.py."""
        upstream_repo = REPO_ROOT.parent / "parametro-golfo"
        if not (upstream_repo / ".git").exists():
            self.skipTest("Upstream parametro-golfo git repo not found locally")
        proc = subprocess.run(
            ["git", "-C", str(upstream_repo), "show", "refs/prs/248:experimentos/moe128g-optimizadores/modeling_w7.py"],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            self.skipTest("refs/prs/248 not fetched in upstream repo")

        with tempfile.TemporaryDirectory() as td:
            w7_path = Path(td) / "modeling_w7_ref.py"
            w7_path.write_text(proc.stdout, encoding="utf-8")
            spec = importlib.util.spec_from_file_location("modeling_w7_ref", w7_path)
            mod_w7 = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod_w7)

            common = dict(
                vocab_size=256,
                hidden_size=64,
                num_hidden_layers=4,
                attn_dim=64,
                head_dim=16,
                num_kv_heads=2,
                moe_experts=4,
                moe_topk=2,
                moe_expert_dim=32,
                moe_shared_dim=48,
                value_embeds=1,
                readout_layers=(1,),
                backout_layer=2,
                lex_tables=10,
                lex_buckets=64,
                lex_dim=8,
                lex_ple_rank=8,
                engram_layers=(1, 2),
                engram_post=True,
                engram_tables=2,
                engram_buckets=64,
                engram_dim=8,
                morph_dim=8,
                morph_vocab_size=32,
                morph_nnz=256,
                mos_rank=8,
                delta_dim=16,
                delta_heads=2,
                pointer_dim=16,
                pointer_heads=4,
                pointer_dist_buckets=8,
                max_position_embeddings=64,
                loss_chunks=2,
            )
            torch.manual_seed(123)
            ref = mod_w7.Gen27W7ForCausalLM(mod_w7.Gen27W7Config(**common))
            _populate_synthetic_morph(ref)
            _perturb_zero_init_params(ref, seed=321)

            mf = MegaFusionForCausalLM(MegaFusionConfig(**common))
            # Exact strict=True weight copy proves 100% schema & parameter parity!
            mf.load_state_dict(ref.state_dict(), strict=True)

            ids = torch.randint(2, 256, (2, 20))
            ids[:, 8] = 1
            y = torch.randint(2, 256, (2, 20))

            ref.eval()
            mf.eval()
            with torch.no_grad():
                lp_ref = ref(ids).logits
                lp_mf = mf(ids).logits
            eval_diff = (lp_ref - lp_mf).abs().max().item()
            self.assertLess(eval_diff, 1e-5, f"PR #248 eval parity diff too high: {eval_diff}")

            ref.train()
            mf.train()
            loss_ref, nll_ref, _ = ref.objective(ids, y, use_grouped_mm=False)
            loss_mf, nll_mf, _ = mf.objective(ids, y, use_grouped_mm=False)
            loss_diff = abs(loss_ref.item() - loss_mf.item())
            nll_diff = (nll_ref - nll_mf).abs().max().item()
            self.assertLess(loss_diff, 1e-5, f"PR #248 train loss parity diff: {loss_diff}")
            self.assertLess(nll_diff, 1e-5, f"PR #248 train nll parity diff: {nll_diff}")

    def test_03_optimizer_partition_steps_and_resume_parity(self):
        configs = [
            ("v1_soap", _tiny_cfg(value_embeds=0, use_mome=True, mome_layers=(1, 3), use_bigram_mome=True, bigram_layers=(0, 2), bigram_buckets=512, mosaic_layers=(1, 2), use_cross_spline_shared=True, use_kan_read=True, use_delta3_spline=True, use_latent_attnres=True, attnres_key_dim=16), "soap"),
            ("all_soap", _tiny_cfg(moe_mode="latent_pp", moe_subspaces=2, moe_latent_dim=24, moe_experts=8, moe_experts_per_layer=(4, 6, 8, 10), moe_topk=4, moe_expert_dim=24, moe_latent_norm=True, moe_latent_up_norm=True, moe_radial_gain=True, moe_quantile_balance=True, use_latent_attnres=True, value_embeds=0, use_mome=True, mome_layers=(1, 3), use_bigram_mome=True, bigram_layers=(0, 2), bigram_buckets=512, dpc_layers=(2,), use_cross_spline_shared=True, use_kan_read=True, use_delta3_spline=True, rep_assign_mask_p=0.15), "soap"),
            ("all_normuon", _tiny_cfg(moe_mode="latent_pp", moe_subspaces=2, moe_latent_dim=24, moe_experts=8, moe_experts_per_layer=(4, 6, 8, 10), moe_topk=4, moe_expert_dim=24, moe_latent_norm=True, moe_latent_up_norm=True, moe_radial_gain=True, moe_quantile_balance=True, value_embeds=0, use_mome=True, mome_layers=(1, 3), dpc_layers=(1,)), "normuon"),
        ]
        for tag, cfg, opt_2d in configs:
            torch.manual_seed(99)
            net_a = MegaFusionForCausalLM(cfg)
            _populate_synthetic_morph(net_a)
            opt_a = MegaFusionOptimizer(net_a, opt_2d=opt_2d, batch=4, expert_ns_iters=5, soap_freq=2)

            net_b = MegaFusionForCausalLM(cfg)
            net_b.load_state_dict(net_a.state_dict(), strict=True)
            opt_b = MegaFusionOptimizer(net_b, opt_2d=opt_2d, batch=4, expert_ns_iters=5, soap_freq=2)

            # Fixed deterministic batches (no rep_assign_mask randomness during resume parity check)
            net_a.config.rep_assign_mask_p = 0.0
            net_b.config.rep_assign_mask_p = 0.0
            for lyr in list(net_a.layers) + list(net_b.layers):
                lyr.rep_assign_mask_p = 0.0

            batches = [
                (
                    torch.randint(2, cfg.vocab_size, (2, 16)),
                    torch.randint(2, cfg.vocab_size, (2, 16)),
                    torch.tensor([1.0, 2.0]),
                )
                for _ in range(5)
            ]

            for step_i, (ids, y, rbw) in enumerate(batches):
                net_a.zero_grad(set_to_none=True)
                loss_a, _, bal_a = net_a.objective(ids, y, router_row_weights=rbw, use_grouped_mm=False)
                loss_a.backward()
                net_a.collect_quantiles()
                opt_a.step(step_i, total_steps := 10)
                net_a.update_router_state(net_a.split_bal_loads(bal_a), gamma=0.005)

                if step_i == 2:
                    # Snapshot at step 2 and restore into net_b / opt_b
                    net_b.load_state_dict({k: v.detach().clone() for k, v in net_a.state_dict().items()}, strict=True)
                    opt_b.load_state_dict(opt_a.state_dict(), device="cpu")
                elif step_i > 2:
                    net_b.zero_grad(set_to_none=True)
                    loss_b, _, bal_b = net_b.objective(ids, y, router_row_weights=rbw, use_grouped_mm=False)
                    loss_b.backward()
                    net_b.collect_quantiles()
                    opt_b.step(step_i, total_steps)
                    net_b.update_router_state(net_b.split_bal_loads(bal_b), gamma=0.005)

            for (k, va), (_, vb) in zip(net_a.state_dict().items(), net_b.state_dict().items(), strict=True):
                self.assertTrue(torch.isfinite(va).all(), f"[{tag}] non-finite param/buf {k}")
                diff = (va.float() - vb.float()).abs().max().item()
                self.assertLess(diff, 1e-6, f"[{tag}] resume parity mismatch on {k}: {diff}")

            if cfg.moe_quantile_balance:
                for li, lyr in enumerate(net_a.layers):
                    self.assertTrue(torch.isfinite(lyr.router_bias).all())
                    # Zero-mean per bank
                    s = lyr.moe_subspaces
                    means = lyr.router_bias.view(s, -1).mean(-1).abs().max().item()
                    self.assertLess(means, 1e-5, f"[{tag}] layer {li} QB bias not zero-mean: {means}")
                    if lyr.moe_radial_gain:
                        self.assertEqual(int(lyr.rad_step.item()), 5)

    def test_04_hf_save_reload_and_stage2_ngram_end_to_end(self):
        cfg = _tiny_cfg(
            value_embeds=0,
            use_mome=True,
            mome_layers=(1, 3),
            mome_slots=4,
            mome_topk=2,
            use_bigram_mome=True,
            bigram_layers=(0, 2),
            bigram_buckets=512,
            bigram_slots=4,
            bigram_topk=2,
            use_mome_kv=True,
            mosaic_layers=(0, 2),
            dpc_layers=(1,),
            use_cross_spline_shared=True,
            use_kan_read=True,
            use_delta3_spline=True,
            use_latent_attnres=True,
            attnres_key_dim=16,
            moe_ghost_mask=True,
        )
        torch.manual_seed(7)
        net = MegaFusionForCausalLM(cfg)
        _populate_synthetic_morph(net)
        _perturb_zero_init_params(net)
        net.eval()

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tok_dummy = td_p / "tokenizer.json"
            tok_dummy.write_text(json.dumps({"model": {"vocab": {f"t{i}": i for i in range(cfg.vocab_size)}}}), encoding="utf-8")
            ck_dir = td_p / "ck_100"
            save_hf_checkpoint(net, net.state_dict(), tok_dummy, ck_dir)

            reloaded = AutoModelForCausalLM.from_pretrained(str(ck_dir), trust_remote_code=True, dtype=torch.float32)
            reloaded.eval()
            ids = torch.randint(2, cfg.vocab_size, (2, 24))
            ids[:, 11] = 1
            with torch.no_grad():
                lp1 = net(ids).logits
                lp2 = reloaded(ids).logits
            self.assertEqual((lp1 - lp2).abs().max().item(), 0.0, "HF save/reload parity mismatch")

            # Stage-2 PR #246 Exact N-Gram Memory synthetic end-to-end test
            # Build 40 training rows + 12 calibration rows sharing repeated motif sequences
            rng = np.random.default_rng(42)
            motif = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=np.uint16)
            rows = rng.integers(2, cfg.vocab_size, size=(52, 25), dtype=np.uint16)
            for r in range(52):
                rows[r, 4:14] = motif
            tbl_dir = td_p / "ngram_tables"
            build_ngram_tables(rows, num_rows=40, out_dir=tbl_dir, cmin=3, cmax=5)

            ck_ng = td_p / "ck_100_ng"
            summary = fit_and_attach_ngram_memory(
                ck_dir,
                tbl_dir,
                rows,
                fit_start=40,
                fit_count=12,
                out_dir=ck_ng,
                cmin=3,
                cmax=5,
                iters=120,
                device="cpu",
                batch_size=4,
            )
            # N-gram memory MUST strictly improve NLL on repeated motifs!
            self.assertLess(summary["nll_mix"], summary["nll_net"], f"Stage-2 N-Gram failed to improve NLL: {summary}")

            m_ng = AutoModelForCausalLM.from_pretrained(str(ck_ng), trust_remote_code=True, dtype=torch.float32)
            m_ng.eval()
            test_ids = torch.from_numpy(rows[40:42, :-1].astype(np.int64))
            with torch.no_grad():
                lp_ng = m_ng(test_ids).logits
                # 1) Normalization
                self.assertLess(lp_ng.logsumexp(dim=-1).abs().max().item(), 1e-6)
                # 2) Future causality with n-gram tables active
                fut_ids = test_ids.clone()
                fut_ids[:, 10:] = 2
                lp_ng_fut = m_ng(fut_ids).logits
                self.assertEqual((lp_ng[:, :10] - lp_ng_fut[:, :10]).abs().max().item(), 0.0)
                # 3) Batch invariance
                lp_ng_solo = m_ng(test_ids[:1]).logits
                self.assertLess((lp_ng[:1] - lp_ng_solo).abs().max().item(), 1e-5)

    def test_05_novelty_probe_smoke(self):
        cfg = _tiny_cfg(dpc_layers=(2,), mosaic_layers=(1,), use_cross_spline_shared=True)
        net = MegaFusionForCausalLM(cfg)
        _populate_synthetic_morph(net)
        ids = torch.randint(2, cfg.vocab_size, (2, 16))
        rep = measure_depth_novelty(net, ids)
        self.assertEqual(len(rep["rho_block"]), cfg.num_hidden_layers)
        self.assertEqual(len(rep["rho_routed"]), cfg.num_hidden_layers)
        self.assertIn("taper_recommendation", rep)

    def test_06_full_scale_buffer_ratio_and_preset_sanity(self):
        tok_file = REPO_ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
        vocab = json.loads(tok_file.read_text(encoding="utf-8"))["model"]["vocab"]
        tables = build_tokenizer_tables(vocab)
        mv = int(tables["morph_vocab_size"].item())
        mnnz = int(tables["morph_indices"].numel())

        for pname in PRESET_NAMES:
            cfg = make_megafusion_config(pname, morph_vocab_size=mv, morph_nnz=mnnz)
            cfg.validate()
            # Instantiate on meta device for instant param/buffer inspection
            with torch.device("meta"):
                net = MegaFusionForCausalLM(cfg)
            p_info = count_model_params_megafusion(net)
            buf_ratio = p_info["buffers_persistent"] / float(p_info["totales"])
            self.assertLess(
                buf_ratio,
                0.001,
                f"Preset {pname} exceeds PR #251 0.1% persistent buffer ratio: {buf_ratio:.5f}",
            )

    def test_07_meta_vs_cpu_flop_counter_exact_equality(self):
        for tag, cfg in (
            ("standard_mome_attnres", _tiny_cfg(value_embeds=0, use_mome=True, mome_layers=(1, 3), use_bigram_mome=True, bigram_layers=(0, 2), bigram_buckets=512, mosaic_layers=(1, 2), use_cross_spline_shared=True, use_kan_read=True, use_delta3_spline=True, use_latent_attnres=True, attnres_key_dim=16)),
            ("latentpp_taper_dpc", _tiny_cfg(moe_mode="latent_pp", moe_subspaces=2, moe_latent_dim=24, moe_experts=8, moe_experts_per_layer=(4, 6, 8, 10), moe_topk=4, moe_expert_dim=24, moe_latent_norm=True, moe_latent_up_norm=True, moe_radial_gain=True, moe_quantile_balance=True, use_latent_attnres=True, value_embeds=0, use_mome=True, mome_layers=(1, 3), dpc_layers=(2,))),
        ):
            net_cpu = MegaFusionForCausalLM(cfg)
            _populate_synthetic_morph(net_cpu)
            opt_cpu = MegaFusionOptimizer(net_cpu, opt_2d="soap", batch=4, expert_ns_iters=5)
            rep_cpu = audit_flops_megafusion(net_cpu, opt_cpu, batch=4, micro=2, steps=10, seq_len=16, device="cpu", stage2_reserve=0)

            with torch.device("meta"):
                net_meta = MegaFusionForCausalLM(cfg)
                opt_meta = MegaFusionOptimizer(net_meta, opt_2d="soap", batch=4, expert_ns_iters=5)
            rep_meta = audit_flops_megafusion(net_meta, opt_meta, batch=4, micro=2, steps=10, seq_len=16, device="meta", stage2_reserve=0)

            self.assertEqual(rep_cpu["flops_6nd_active"], rep_meta["flops_6nd_active"], f"[{tag}] 6ND mismatch")
            self.assertEqual(rep_cpu["flops_extended_causal"], rep_meta["flops_extended_causal"], f"[{tag}] ext FLOPs mismatch")

    def test_08_dpc_chunked_wy_exact_equivalence(self):
        """Verify chunked WY DeltaProduct-R2 & Hillis-Steele AxisWrite match naive token-by-token recurrence across EOS."""
        from modeling_megafusion import DPCNetLiteMixer

        torch.manual_seed(2026)
        b, t, h, dh, ad = 2, 37, 3, 16, 16
        mixer = DPCNetLiteMixer(d=h * dh + ad, heads=h, head_dim=dh, axis_dim=ad, axis_rank=8, chunk_size=8)
        q = torch.nn.functional.normalize(torch.randn(b, t, h, dh), dim=-1)
        k1 = torch.nn.functional.normalize(torch.randn(b, t, h, dh), dim=-1)
        k2 = torch.nn.functional.normalize(torch.randn(b, t, h, dh), dim=-1)
        v1 = torch.randn(b, t, h, dh).tanh()
        v2 = torch.randn(b, t, h, dh).tanh()
        a = torch.sigmoid(torch.randn(b, t, h)).clamp(0.05, 0.99)
        b1 = torch.sigmoid(torch.randn(b, t, h))
        b2 = torch.sigmoid(torch.randn(b, t, h))
        # Multiple doc boundaries: inside chunk 0 (pos 5), on chunk boundary (pos 16), inside chunk 3 (pos 27)
        eos_flags = torch.zeros((b, t), dtype=torch.long)
        eos_flags[0, [5, 16, 27]] = 1
        eos_flags[1, [0, 8, 19, 31]] = 1
        doc_id = eos_flags.cumsum(-1)

        y_wy = mixer._delta_r2_chunked(q, k1, v1, k2, v2, a, b1, b2, doc_id)

        # Naive token-by-token reference
        state = torch.zeros((b, h, dh, dh))
        prev_doc = torch.full((b,), -1, dtype=torch.long)
        ref_outs = []
        for ti in range(t):
            same = (doc_id[:, ti] == prev_doc).float()[:, None, None, None]
            state = state * (a[:, ti, :, None, None] * same)
            pred1 = torch.einsum("bhij,bhi->bhj", state, k1[:, ti])
            state = state + torch.einsum("bhi,bhj->bhij", k1[:, ti], (v1[:, ti] - pred1) * b1[:, ti, :, None])
            pred2 = torch.einsum("bhij,bhi->bhj", state, k2[:, ti])
            state = state + torch.einsum("bhi,bhj->bhij", k2[:, ti], (v2[:, ti] - pred2) * b2[:, ti, :, None])
            ref_outs.append(torch.einsum("bhij,bhi->bhj", state, q[:, ti]))
            prev_doc = doc_id[:, ti]
        y_ref = torch.stack(ref_outs, dim=1)
        self.assertLess((y_wy - y_ref).abs().max().item(), 1e-5, "Chunked WY DeltaProduct-R2 mismatch vs exact recurrence")

        # AxisWrite chunked scan vs naive recurrence (including signed negative f_gate!)
        f_gate = 1.0 - 2.0 * torch.sigmoid(torch.randn(b, t, ad))
        val = torch.randn(b, t, ad).tanh()
        ax_fast = mixer._axis_write_eos(f_gate, val, doc_id)
        s = torch.zeros((b, ad))
        prev_doc = torch.full((b,), -1, dtype=torch.long)
        ax_ref_l = []
        for ti in range(t):
            same = (doc_id[:, ti] == prev_doc).float()[:, None]
            ft = f_gate[:, ti] * same
            s = ft * s + (1.0 - ft.abs()) * val[:, ti]
            ax_ref_l.append(s)
            prev_doc = doc_id[:, ti]
        ax_ref = torch.stack(ax_ref_l, dim=1)
        self.assertLess((ax_fast - ax_ref).abs().max().item(), 1e-5, "Chunked Hillis-Steele AxisWrite mismatch")


class TestRuntime(unittest.TestCase):
    def test_packed_experts_match_independent_reference(self):
        torch.manual_seed(821)
        n, k, e, r, h = 131, 2, 6, 32, 16
        x = torch.randn(n, r)
        up = torch.randn(e, h, r) * 0.1
        down = torch.randn(e, r, h) * 0.1
        coeff = torch.randn(9, h) * 0.1
        # Two unused experts and one with >2 blocks.
        index = torch.stack([torch.zeros(n, dtype=torch.long), torch.randint(1, 4, (n,))], dim=1)
        weights = torch.randn(n, k).softmax(-1)
        loads = index.flatten().bincount(minlength=e).int()
        mid = torch.einsum("nr,nkhr->nkh", x, up[index])
        ref = torch.einsum("nkh,nkrh->nkr", apply_spline_kan7(mid, coeff), down[index])
        ref = (ref * weights.unsqueeze(-1)).sum(1)
        out = _eval_experts(x, index.flatten(), loads, weights, up, down, coeff)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)

    def test_attention_prefixes_match_masked_sdpa_and_backward(self):
        torch.manual_seed(13)
        t = 261
        q, k, v = (torch.randn(2, 2, t, 8, dtype=torch.float64, requires_grad=True) for _ in range(3))
        docs = torch.zeros(2, t, dtype=torch.int64)
        docs[0, 98:] = 1
        docs[1, 129:] = 1
        mask = (docs[:, :, None] == docs[:, None, :]).tril().unsqueeze(1)
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = _prefix_attention(q, k, v, mask)
        torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-12)
        grad = torch.randn_like(q)
        for actual, expected in zip(torch.autograd.grad(out, (q, k, v), grad), torch.autograd.grad(ref, (q, k, v), grad)):
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    def test_checkpointed_routing_matches_gradients_and_statistics(self):
        cfg = _tiny_cfg(
            moe_mode="latent_pp", moe_subspaces=2, moe_latent_dim=24,
            moe_experts=8, moe_topk=4, moe_expert_dim=24, moe_latent_norm=True,
            moe_latent_up_norm=True, moe_radial_gain=True, moe_quantile_balance=True,
            use_latent_attnres=True, value_embeds=0, use_mome=True, mome_layers=(1, 3),
            use_bigram_mome=True, bigram_layers=(0, 2), bigram_buckets=512,
            use_cross_spline_shared=True, mosaic_layers=(1, 2),
        )
        torch.manual_seed(8)
        a = MegaFusionForCausalLM(cfg)
        _populate_synthetic_morph(a)
        b = copy.deepcopy(a)
        x = torch.randint(2, 256, (2, 17))
        x[0, 7] = 1
        for model, checkpointed in ((a, False), (b, True)):
            torch.manual_seed(9)
            loss, _, loads = model.objective(
                x[:, :-1], x[:, 1:], router_row_weights=torch.tensor([1.0, 1.4]),
                mome_drop=0.2, routed_drop=0.1, resid_drop=0.02, grad_checkpoint=checkpointed,
            )
            loss.backward()
            for block in model.layers:
                self.assertEqual(len(block._qb_buf), 1)
                self.assertEqual(block._rad_count.item(), 32)
            model.update_router_state(model.split_bal_loads(loads), gamma=0.005)
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        for p, q in zip(a.buffers(), b.buffers(), strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_saved_training_restores_dropout_and_scaler(self):
        torch.manual_seed(92)
        net = MegaFusionForCausalLM(_tiny_cfg())
        _populate_synthetic_morph(net)
        opt = MegaFusionOptimizer(net, batch=2)
        ema = {"lag": net.lag.detach().clone()}
        x = torch.randint(2, 256, (2, 20))
        scaler = dict(scale=512.0, growth=19, skips=2)

        def step(i):
            net.zero_grad(set_to_none=True)
            loss, _, _ = net.objective(x[:, :-1], x[:, 1:], resid_drop=0.25, lex_drop=0.1)
            loss.backward()
            opt.step(i, 100)
            ema["lag"].lerp_(net.lag.detach(), 0.2)
            return loss.detach()

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "resume.pt"
            step(0)
            save_snapshot(path, 1, 3.5, net, ema, opt, recipe_id="r", scaler=scaler)
            expected = step(1)
            sd = copy.deepcopy(net.state_dict())
            expected_ema = ema["lag"].clone()
            torch.manual_seed(123)
            with self.assertRaises(ValueError):
                load_snapshot(path, net, ema, opt, "cpu", recipe_id="wrong")
            saved = load_snapshot(path, net, ema, opt, "cpu", recipe_id="r")
            self.assertEqual(saved, (1, 3.5, scaler))
            torch.testing.assert_close(step(1), expected, rtol=0, atol=0)
            torch.testing.assert_close(ema["lag"], expected_ema, rtol=0, atol=0)
            torch.testing.assert_close(net.state_dict(), sd, rtol=0, atol=0)

    def test_actual_max_steps_and_replay_charge(self):
        net = MegaFusionForCausalLM(_tiny_cfg())
        _populate_synthetic_morph(net)
        opt = MegaFusionOptimizer(net, batch=4, soap_freq=3)
        opts = dict(batch=4, micro=2, seq_len=16, device="cpu", stage2_reserve=0)
        rng = torch.get_rng_state()
        normal = audit_flops_megafusion(net, opt, steps=7, **opts)
        replay = audit_flops_megafusion(net, opt, steps=7, grad_checkpoint=True, **opts)
        self.assertGreater(replay["flops_extended_causal"], normal["flops_extended_causal"])
        self.assertEqual(normal["breakdown"]["upper_tri_sdpa_deducted"], 0)
        steps, audit = max_steps_for_cap(net, opt, target_cap=normal["flops_reported_total"], **opts)
        self.assertEqual(steps, 7)
        self.assertEqual(audit, normal)
        torch.testing.assert_close(rng, torch.get_rng_state())

    def test_memory_chunks_disjoint_rows_and_cost(self):
        # Context 3 has two retained continuations and one discarded singleton.
        pairs = np.array([3*16384+2]*3 + [3*16384+7]*2 + [3*16384+4, 9] + [4*16384+3]*2, dtype=np.uint64)
        ck, cb, cs, pk, pn = _count_pairs(pairs, chunk_size=2)
        self.assertEqual(ck.tolist(), [3*16384, 4*16384])
        self.assertEqual(cb.tolist(), [6, 2])
        self.assertEqual(cs.tolist(), [5, 2])
        self.assertEqual(pk.tolist(), [3*16384+2, 3*16384+7, 4*16384+3])
        self.assertEqual(pn.tolist(), [3, 2, 2])
        self.assertEqual(cut_split("ck_100", 500000), (499200, 499200, 800))
        self.assertEqual(cut_split("ck_010", 61000), (60750, 60750, 250))
        with self.assertRaises(ValueError):
            cut_split("ck_025", 500001)
        with self.assertRaises(ValueError):
            cut_split("ck_050", 10)
        budget = memory_budget(MegaFusionConfig(), 65164310, 1000)
        self.assertEqual((budget["fit_rows"], budget["gate_params"], budget["gate_steps"]), (2050, 4744, 250))
        self.assertLess(budget["total"], 350_000_000_000_000)

    def test_prefix_weights_match_sequential_bayes_at_every_token(self):
        torch.manual_seed(29)
        ids = torch.tensor([[1, 5, 2, 2, 1, 3, 4, 1], [1, 2, 3, 4, 5, 0, 2, 2]])
        net = torch.rand(2, 8, 6, dtype=torch.float64).softmax(-1)
        mass = torch.rand(2, 8, dtype=torch.float64)
        mass[:, 0] = 1.0
        mem = torch.rand_like(net).softmax(-1) * (1 - mass[..., None])
        observed = mem[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
        a, b = _ng_prefix_weights(ids, net.log(), mass, observed)
        actual = a[..., None] * net + b[..., None] * mem
        levels = torch.tensor([0., 1., 2., 4., 8., 16.], dtype=torch.float64)
        prior = torch.tensor([0.1, 0.5, 0.1, 0.1, 0.1, 0.1], dtype=torch.float64)
        for row in range(len(ids)):
            posterior = prior
            for t, token in enumerate(ids[row]):
                if token == 1:
                    posterior = prior
                elif t and token != 0:
                    posterior = posterior * distributions[:, token]
                    posterior = posterior / posterior.sum()
                distributions = mass[row, t] * net[row, t] + levels[:, None] * mem[row, t]
                distributions = distributions / distributions.sum(1, keepdim=True)
                torch.testing.assert_close(actual[row, t], posterior @ distributions, atol=1e-7, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
