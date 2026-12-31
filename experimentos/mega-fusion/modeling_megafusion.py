"""Self-contained Mega-Fusion Causal LM for Parámetro Minigolfo.

Unifies the current Minigolfo SOTA trunk (`alberti-v4` PR #193 + `moe128g` PR #211/#251
+ Full SOAP 2D PR #248 + Stage-2 Exact N-Gram Memory PR #246) with modular, strictly
causal, PR #149-compliant integrations of:
- MoME (`PR #227`, arXiv:2609.15126): routed Value + Key (`MoME-KV`) memories with
  shared slot (`1_2_M`), CRT double-prime Bigram-MoME, and epoch-scheduled dropout.
- Stable LatentMoE++ (`PR #236`, arXiv:2601.18089 / Kimi K3): dual latent subspaces
  (`S=2`, alternating block/interleaved permutation), Double RMSNorm + Bounded Radial
  Gain, Global Exact Language-Weighted Quantile Balancing + anti-ghost mask (`sigma>=1e-6`),
  and D1 Latent-Key AttnRes over full-dim U-Net skips (works in both standard & latent MoE).
- KAN v4 (`PR #140` / `PR #89`): 7-knot C1 Spline-KAN in shared & routed FFNs, optional
  EOS-isolated Cross-SplineKAN on the shared FFN, zero-init `kan_read` residual spline
  before the generator head, and `delta3` nonlinear spline on suffix count features.
- Memory Mosaics (`PR #237`, arXiv:2405.06394): shifted last KV head `K_{s-1}` with
  strict `<eos>` reset for 1-layer in-trunk induction (+18 params, 0 matmul FLOPs).
- Tapered MoE (`PR #233`, arXiv:2606.23670): exact iso-FLOP / iso-param / iso-NS5
  per-layer expert count schedules (`uniform`, `inverse`, `direct`).
- DPCNet (`PR #88/#100`): EOS-isolated chunked DeltaProduct-R2 + AxisWrite hybrid mixer
  behind `--dpc-layers` (off by default in the flagship preset; available for ablation).
- Iberia-MoE (`PR #206`): optional per-row assignment-level repetition masking on
  repeated rows (>500k) for multi-epoch regularization.
- Stage-2 Exact N-Gram Memory (`PR #246`): native 3..7-gram count lookup tables + state
  gate (`ngram_cmax > 0`), zero overhead when disabled (`ngram_cmax == 0`).

All components are strictly causal, carry zero cross-call state, and run deterministic
FP32 paths in `eval()` to pass PR #149 (<1e-5 future causality, <1e-5 batch invariance,
<1e-6 logsumexp error).
"""
from __future__ import annotations

import math
import unicodedata
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

_NG_P = 0x9E3779B97F4A7C15 - (1 << 64)
_NG_LOW = (1 << 14) - 1
_NG_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_NG_M2 = 0x94D049BB133111EB - (1 << 64)
_NG_SIGN = -(1 << 63)


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_tokenizer_tables(vocab: dict[str, int]) -> dict[str, torch.Tensor]:
    """Build deterministic lexical & morphological CSR tables from tokenizer.json."""
    v_size = len(vocab)
    u2b = _gpt2_unicode_to_bytes()
    canon_map: dict[str, int] = {}
    suf3_map: dict[str, int] = {}
    pref3_map: dict[str, int] = {}
    suf4_map: dict[str, int] = {}
    morph_map: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    nxt_c, nxt_s3, nxt_p3, nxt_s4 = 2, 2, 2, 2

    c_tbl = [0] * v_size
    s3_tbl = [0] * v_size
    p3_tbl = [0] * v_size
    s4_tbl = [0] * v_size
    morph_offsets = [0]
    morph_indices: list[int] = []

    for tok_s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            c_tbl[tid] = tid
            s3_tbl[tid] = tid
            p3_tbl[tid] = tid
            s4_tbl[tid] = tid
            morph_indices.append(1 if tid == 0 else 2)
            morph_offsets.append(len(morph_indices))
            continue

        try:
            raw_b = bytes(u2b[ch] for ch in tok_s)
            decoded = raw_b.decode("utf-8", errors="strict")
            c = unicodedata.normalize("NFKC", decoded).lstrip(" \t\n\r").casefold().strip()
            if not c:
                c = decoded.casefold()
            sf3 = c[-3:] if len(c) >= 3 else c
            pf3 = c[:3] if len(c) >= 3 else c
            sf4 = c[-4:] if len(c) >= 4 else c
            wrapped = f"<{c}>"
            ngrams: list[str] = []
            for n_g in (2, 3, 4):
                if len(wrapped) >= n_g:
                    for pos in range(len(wrapped) - n_g + 1):
                        ngrams.append(wrapped[pos : pos + n_g])
            if not ngrams:
                ngrams = [wrapped]
        except (KeyError, UnicodeDecodeError):
            c = f"__raw_frag_{tid}"
            sf3 = c
            pf3 = c
            sf4 = c
            ngrams = [c]

        if c not in canon_map:
            canon_map[c] = nxt_c
            nxt_c += 1
        if sf3 not in suf3_map:
            suf3_map[sf3] = nxt_s3
            nxt_s3 += 1
        if pf3 not in pref3_map:
            pref3_map[pf3] = nxt_p3
            nxt_p3 += 1
        if sf4 not in suf4_map:
            suf4_map[sf4] = nxt_s4
            nxt_s4 += 1

        c_tbl[tid] = canon_map[c]
        s3_tbl[tid] = suf3_map[sf3]
        p3_tbl[tid] = pref3_map[pf3]
        s4_tbl[tid] = suf4_map[sf4]

        seen_ng: set[str] = set()
        for ng in ngrams:
            if ng in seen_ng:
                continue
            seen_ng.add(ng)
            if ng not in morph_map:
                morph_map[ng] = len(morph_map)
            morph_indices.append(morph_map[ng])
        morph_offsets.append(len(morph_indices))

    return {
        "canon_table": torch.tensor(c_tbl, dtype=torch.long),
        "suffix_table": torch.tensor(s3_tbl, dtype=torch.long),
        "prefix_table": torch.tensor(p3_tbl, dtype=torch.long),
        "suffix4_table": torch.tensor(s4_tbl, dtype=torch.long),
        "morph_indices": torch.tensor(morph_indices, dtype=torch.long),
        "morph_offsets": torch.tensor(morph_offsets, dtype=torch.long),
        "morph_vocab_size": torch.tensor(len(morph_map), dtype=torch.long),
    }


def _top_primes_below(limit: int, k: int) -> list[int]:
    primes: list[int] = []
    n = max(3, int(limit) - 1)
    if n % 2 == 0:
        n -= 1
    while len(primes) < k and n >= 3:
        is_p = True
        d = 3
        while d * d <= n:
            if n % d == 0:
                is_p = False
                break
            d += 2
        if is_p:
            primes.append(n)
        n -= 2
    while len(primes) < k:
        primes.append(max(2, limit))
    return primes


def _dual_primes(buckets: int, vocab: int) -> tuple[int, int]:
    """Two coprime moduli p < q with p * q >= vocab^2 for collision-free CRT bigrams."""
    def is_prime(n: int) -> bool:
        return n >= 2 and all(n % i for i in range(2, math.isqrt(n) + 1))

    p = max(3, vocab, buckets // 2)
    while not is_prime(p):
        p -= 1
    q = max(p + 1, (vocab * vocab + p - 1) // p)
    while not is_prime(q):
        q += 1
    return p, q


def _dual_bigram_hash(ids: torch.Tensor, eos: int, vocab: int, primes: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Two CRT residues for (prev_tok, cur_tok), reserving sentinel row p / q at EOS/start."""
    prev = F.pad(ids[:, :-1], (1, 0), value=eos)
    ok = (ids != eos) & (prev != eos)
    code = prev.long() * vocab + ids.long()
    p, q = primes
    return (code % p).masked_fill(~ok, p), (code % q).masked_fill(~ok, q)


class MegaFusionConfig(PretrainedConfig):
    model_type = "megafusion_golfo"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 512,
        num_hidden_layers: int = 18,
        attn_dim: int = 384,
        head_dim: int = 64,
        num_kv_heads: int = 2,
        # Attention & residual connections
        soft_xsa: bool = True,
        gated_attn: bool = True,
        value_residual: bool = True,
        value_embeds: int = 2,
        intra_doc_mask: bool = True,
        canon_kernel: int = 8,
        readout_layers: tuple[int, ...] = (5, 8),
        backout_layer: int = 12,
        # MoE core (Wave 7 / PR #211 + Tapered PR #233 + Stable LatentMoE++ PR #236)
        moe_mode: str = "standard",           # "standard" | "latent_pp"
        moe_experts: int = 128,
        moe_experts_per_layer: tuple[int, ...] = (),  # empty -> uniform [moe_experts]*L
        moe_topk: int = 6,
        moe_expert_dim: int = 160,
        moe_shared_dim: int = 576,
        moe_aux_weight: float = 0.005,
        moe_weighted_balance: bool = True,
        # Stable LatentMoE++ options
        moe_subspaces: int = 1,               # 2 for dual latent subspace
        moe_latent_dim: int = 0,              # e.g. 160 (write rank 2*160=320) when moe_mode=="latent_pp"
        moe_latent_norm: bool = False,        # RMSNorm(W_down x)
        moe_latent_up_norm: bool = False,     # RMSNorm(M) before W_up
        moe_radial_gain: bool = False,        # bounded radial gain g_i in [0.5, 1.5]
        moe_quantile_balance: bool = False,   # Global Exact Language-Weighted Quantile Balancing
        moe_qb_lang_lambda: float = 0.5,
        moe_ghost_mask: bool = False,         # mask experts with sigma(z) < 1e-6 before top-k
        use_latent_attnres: bool = False,     # D1 Latent-Key AttnRes over full-dim U-Net skips
        attnres_key_dim: int = 64,            # key projection dim when moe_mode=="standard"
        # MoME (PR #227)
        use_mome: bool = False,
        mome_layers: tuple[int, ...] = (),
        mome_slots: int = 12,
        mome_topk: int = 2,
        use_bigram_mome: bool = False,
        bigram_layers: tuple[int, ...] = (),
        bigram_buckets: int = 131072,
        bigram_slots: int = 8,
        bigram_topk: int = 2,
        use_mome_shared_slot: bool = True,
        use_mome_kv: bool = True,
        mome_memory_init: float = 0.0,        # 0.0 -> sqrt(3/d) uniform as in MoME-Ultra v2
        # KAN v4 additions (PR #140)
        use_cross_spline_shared: bool = False,
        cross_spline_init: str = "relu2_zero",  # "relu2_zero" | "kan_v4"
        use_kan_read: bool = False,
        use_delta3_spline: bool = False,
        # Memory Mosaics (PR #237)
        mosaic_layers: tuple[int, ...] = (),
        mosaic_init: float = 0.5,
        # DPCNet hybrid layers (PR #88/#100, EOS-isolated)
        dpc_layers: tuple[int, ...] = (),
        dpc_heads: int = 6,
        dpc_head_dim: int = 64,
        dpc_axis_dim: int = 128,
        dpc_axis_rank: int = 24,
        dpc_chunk_size: int = 16,
        # Iberia-MoE repetition assignment masking (PR #206)
        rep_assign_mask_p: float = 0.0,
        # Lexical & Engram memory (Wave 7)
        lex_tables: int = 10,
        lex_buckets: int = 262144,
        lex_dim: int = 96,
        lex_ple_rank: int = 48,
        lex_mid_inject: bool = True,
        engram_layers: tuple[int, ...] = (5, 12),
        engram_post: bool = True,
        engram_tables: int = 6,
        engram_buckets: int = 65536,
        engram_dim: int = 32,
        engram_signed: bool = True,
        # MorphEmbed + MoS-Morph
        morph_dim: int = 48,
        morph_vocab_size: int = 21000,
        morph_nnz: int = 285000,
        mos_rank: int = 48,
        # CausalDeltaReadoutV2
        delta_dim: int = 128,
        delta_heads: int = 2,
        delta_write_gate: bool = True,
        # Pointer & 11-branch CopyAbstain
        pointer_dim: int = 128,
        pointer_heads: int = 4,
        pointer_scale: float = 1.65,
        pointer_dist_buckets: int = 32,
        suffix_recency_decay: float = 0.5,
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        loss_chunks: int = 4,
        # Stage-2 Exact N-Gram Memory (PR #246)
        ngram_cmin: int = 3,
        ngram_cmax: int = 0,
        ngram_sizes: dict[str, list[int]] | None = None,
        ngram_gate_hidden: int = 64,
        ngram_gate_state: bool = True,
        # Standard HF fields
        max_position_embeddings: int = 1000,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = False,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.attn_dim = attn_dim
        self.head_dim = head_dim
        self.num_attention_heads = attn_dim // head_dim
        self.num_key_value_heads = num_kv_heads
        self.num_kv_heads = num_kv_heads
        self.soft_xsa = soft_xsa
        self.gated_attn = gated_attn
        self.value_residual = value_residual
        self.value_embeds = value_embeds
        self.intra_doc_mask = intra_doc_mask
        self.canon_kernel = canon_kernel
        self.readout_layers = tuple(int(x) for x in readout_layers)
        self.backout_layer = int(backout_layer)

        self.moe_mode = str(moe_mode)
        self.moe_experts = int(moe_experts)
        self.moe_experts_per_layer = tuple(int(x) for x in moe_experts_per_layer)
        self.moe_topk = int(moe_topk)
        self.moe_expert_dim = int(moe_expert_dim)
        self.moe_shared_dim = int(moe_shared_dim)
        self.moe_aux_weight = float(moe_aux_weight)
        self.moe_weighted_balance = bool(moe_weighted_balance)

        self.moe_subspaces = int(moe_subspaces)
        self.moe_latent_dim = int(moe_latent_dim)
        self.moe_latent_norm = bool(moe_latent_norm)
        self.moe_latent_up_norm = bool(moe_latent_up_norm)
        self.moe_radial_gain = bool(moe_radial_gain)
        self.moe_quantile_balance = bool(moe_quantile_balance)
        self.moe_qb_lang_lambda = float(moe_qb_lang_lambda)
        self.moe_ghost_mask = bool(moe_ghost_mask)
        self.use_latent_attnres = bool(use_latent_attnres)
        self.attnres_key_dim = int(attnres_key_dim)

        self.use_mome = bool(use_mome)
        self.mome_layers = tuple(int(x) for x in mome_layers)
        self.mome_slots = int(mome_slots)
        self.mome_topk = int(mome_topk)
        self.use_bigram_mome = bool(use_bigram_mome)
        self.bigram_layers = tuple(int(x) for x in bigram_layers)
        self.bigram_buckets = int(bigram_buckets)
        self.bigram_slots = int(bigram_slots)
        self.bigram_topk = int(bigram_topk)
        self.use_mome_shared_slot = bool(use_mome_shared_slot)
        self.use_mome_kv = bool(use_mome_kv)
        self.mome_memory_init = float(mome_memory_init)

        self.use_cross_spline_shared = bool(use_cross_spline_shared)
        self.cross_spline_init = str(cross_spline_init)
        self.use_kan_read = bool(use_kan_read)
        self.use_delta3_spline = bool(use_delta3_spline)

        self.mosaic_layers = tuple(int(x) for x in mosaic_layers)
        self.mosaic_init = float(mosaic_init)

        self.dpc_layers = tuple(int(x) for x in dpc_layers)
        self.dpc_heads = int(dpc_heads)
        self.dpc_head_dim = int(dpc_head_dim)
        self.dpc_axis_dim = int(dpc_axis_dim)
        self.dpc_axis_rank = int(dpc_axis_rank)
        self.dpc_chunk_size = int(dpc_chunk_size)

        self.rep_assign_mask_p = float(rep_assign_mask_p)

        self.lex_tables = int(lex_tables)
        self.lex_buckets = int(lex_buckets)
        self.lex_dim = int(lex_dim)
        self.lex_ple_rank = int(lex_ple_rank)
        self.lex_mid_inject = bool(lex_mid_inject)
        self.engram_layers = tuple(int(x) for x in engram_layers)
        self.engram_post = bool(engram_post)
        self.engram_tables = int(engram_tables)
        self.engram_buckets = int(engram_buckets)
        self.engram_dim = int(engram_dim)
        self.engram_signed = bool(engram_signed)
        self.morph_dim = int(morph_dim)
        self.morph_vocab_size = int(morph_vocab_size)
        self.morph_nnz = int(morph_nnz)
        self.mos_rank = int(mos_rank)
        self.delta_dim = int(delta_dim)
        self.delta_heads = int(delta_heads)
        self.delta_write_gate = bool(delta_write_gate)
        self.pointer_dim = int(pointer_dim)
        self.pointer_heads = int(pointer_heads)
        self.pointer_scale = float(pointer_scale)
        self.pointer_dist_buckets = int(pointer_dist_buckets)
        self.suffix_recency_decay = float(suffix_recency_decay)
        self.z_loss_weight = float(z_loss_weight)
        self.logit_calib = bool(logit_calib)
        self.loss_chunks = int(loss_chunks)

        self.ngram_cmin = int(ngram_cmin)
        self.ngram_cmax = int(ngram_cmax)
        self.ngram_sizes = dict(ngram_sizes) if ngram_sizes else {}
        self.ngram_gate_hidden = int(ngram_gate_hidden)
        self.ngram_gate_state = bool(ngram_gate_state)
        self.max_position_embeddings = int(max_position_embeddings)

        self.validate()

    def layer_experts(self, layer_idx: int) -> int:
        if self.moe_experts_per_layer:
            return self.moe_experts_per_layer[layer_idx]
        return self.moe_experts

    def validate(self):
        if self.moe_mode not in ("standard", "latent_pp"):
            raise ValueError(f"Unknown moe_mode: {self.moe_mode}")
        if self.cross_spline_init not in ("relu2_zero", "kan_v4"):
            raise ValueError(f"Unknown cross_spline_init: {self.cross_spline_init}")
        if self.moe_experts_per_layer and len(self.moe_experts_per_layer) != self.num_hidden_layers:
            raise ValueError("moe_experts_per_layer length must match num_hidden_layers")
        s = self.moe_subspaces
        if s < 1 or self.hidden_size % s != 0 or self.moe_topk % s != 0:
            raise ValueError("moe_subspaces must divide hidden_size and moe_topk")
        for li in range(self.num_hidden_layers):
            e_l = self.layer_experts(li)
            if e_l % s != 0 or e_l < self.moe_topk:
                raise ValueError(f"Layer {li}: experts={e_l} incompatible with subspaces={s}, topk={self.moe_topk}")
        if self.moe_mode == "latent_pp":
            if self.moe_latent_dim <= 0:
                raise ValueError("moe_mode='latent_pp' requires moe_latent_dim > 0")
        else:
            if s != 1 or self.moe_latent_dim != 0:
                raise ValueError("moe_mode='standard' expects moe_subspaces=1 and moe_latent_dim=0")
        if self.moe_radial_gain and not (self.moe_mode == "latent_pp" and self.moe_latent_up_norm):
            raise ValueError("moe_radial_gain requires moe_mode='latent_pp' and moe_latent_up_norm=True")
        if not 0.0 <= self.moe_qb_lang_lambda <= 1.0:
            raise ValueError("moe_qb_lang_lambda must lie in [0, 1]")
        if 0 in self.dpc_layers:
            raise ValueError("Layer 0 must remain GQA so v0 ValueResidual is well-defined")
        if self.dpc_layers:
            if self.dpc_heads * self.dpc_head_dim + self.dpc_axis_dim != self.hidden_size:
                raise ValueError("dpc_heads * dpc_head_dim + dpc_axis_dim must equal hidden_size")


# ---------------------------------------------------------------------------
# Primitives: norms, RoPE, splines, dropout, grouped_mm, Quantile Balancing
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def apply_dyn_dropout(x: torch.Tensor, p: torch.Tensor | float, training: bool) -> torch.Tensor:
    """Compile-friendly dropout accepting scalar float or 0-D tensor without recompiling."""
    if not training:
        return x
    if isinstance(p, (int, float)):
        if p <= 0.0:
            return x
        return F.dropout(x, p=float(p), training=True)
    keep = (1.0 - p).clamp_min(1e-6)
    mask = (torch.rand_like(x, dtype=torch.float32) < keep).to(x.dtype)
    return x * (mask / keep.to(x.dtype))


def apply_spline_kan7(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """7-knot C1 quadratic spline (0, +-0.75, +-1.75, +-3.0) in FP32, exact ReLU^2 at init."""
    z = x.float()
    a, b, c, d1, d2, d3, e1, e2, e3 = coeff.float().unbind(dim=0)
    zp = z.relu()
    zn = (-z).relu()
    out = a * z + b * zp.square() - c * zn.square()
    out = (
        out
        + d1 * (z - 0.75).relu().square()
        + d2 * (z - 1.75).relu().square()
        + d3 * (z - 3.0).relu().square()
        - e1 * (-z - 0.75).relu().square()
        - e2 * (-z - 1.75).relu().square()
        - e3 * (-z - 3.0).relu().square()
    )
    return out.to(x.dtype)


def _init_spline7(h: int, zero: bool = False) -> nn.Parameter:
    init = torch.zeros((9, h), dtype=torch.float32)
    if not zero:
        init[1] = 1.0
    return nn.Parameter(init)


def apply_cross_spline5(x: torch.Tensor, coeff: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
    """KAN v4 temporal Cross-SplineKAN on [B, T, H] with strict EOS reset (0 extra params!).

    coeff has shape [9, H]: 7 quadratic spline coeffs (knots 0, +-0.6, +-1.5) + coupling c + scale s.
    Only ever applied to temporally ordered [B, T, H] tensors (shared FFN), NEVER sorted MoE rows.
    """
    z = x.float()
    same_prev = doc_id[:, 1:] == doc_id[:, :-1]
    same_prev = F.pad(same_prev, (1, 0), value=False)
    prev = F.pad(z[:, :-1, :], (0, 0, 1, 0)) * same_prev.unsqueeze(-1).float()
    h1, h2 = prev.chunk(2, dim=-1)
    r = torch.cat((h2, h1), dim=-1)

    a, b, c_neg, d1, d2, e1, e2, c_coup, s_cross = coeff.float().unbind(dim=0)
    u = z + c_coup * r
    up = u.relu()
    un = (-u).relu()
    out = a * u + b * up.square() - c_neg * un.square()
    out = (
        out
        + d1 * (u - 0.6).relu().square()
        + d2 * (u - 1.5).relu().square()
        - e1 * (-u - 0.6).relu().square()
        - e2 * (-u - 1.5).relu().square()
    )
    out = out + s_cross * z * r * (1.0 + 0.5 * torch.tanh(prev))
    return out.to(x.dtype)


def _init_cross_spline5(h: int, mode: str = "relu2_zero") -> nn.Parameter:
    init = torch.zeros((9, h), dtype=torch.float32)
    if mode == "kan_v4":
        init[1] = 1.0 / math.sqrt(2.0)
        init[2] = -1.0 / math.sqrt(2.0)  # z^2 / sqrt(2) even prior
        init[7] = 0.15
        init[8] = 0.50
    else:
        # Conservative exact ReLU^2 + zero temporal cross-coupling at step 0
        init[1] = 1.0
    return nn.Parameter(init)


def apply_delta3_spline(feats: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """5-coeff C1 quadratic spline correction (knots 0, 1.5, 3.0) for non-negative log-counts [B, T, 6]."""
    z = feats.float().clamp(0.0, 8.0)
    a, b, d1, d2, d3 = coeff.float().unbind(dim=0)
    return (
        a * z
        + b * z.square()
        + d1 * (z - 1.0).relu().square()
        + d2 * (z - 2.5).relu().square()
        + d3 * (z - 4.5).relu().square()
    )


def _grouped_mm_fn():
    if hasattr(F, "grouped_mm"):
        return F.grouped_mm
    if hasattr(torch, "_grouped_mm"):
        return torch._grouped_mm
    return None


def _grouped_mm_available(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and torch.cuda.get_device_capability(x.device)[0] >= 9
        and (
            x.dtype == torch.bfloat16
            or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16)
        )
    )


def _eval_experts(
    x: torch.Tensor,
    flat_idx: torch.Tensor,
    loads: torch.Tensor,
    top_w: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    spline: torch.Tensor,
) -> torch.Tensor:
    """Run FP32 GEMMs on fixed-size groups of assignments to the same expert.

    Gathering a whole pair of expert matrices per assignment costs 31.5 GB
    for just one layer at B=8, T=1000, K=6, D=512, H=160. Pad only the last
    group of each expert. The group size and the reduction over K are fixed
    independently of adjacent tokens, batch composition and expert load.
    """
    rows = 64
    counts = loads.long()
    groups = (counts + rows - 1) // rows
    experts = torch.arange(len(loads), device=x.device).repeat_interleave(groups)
    padding = groups * rows - counts
    offset = padding.cumsum(0) - padding
    order = flat_idx.argsort(stable=True)
    packed_pos = torch.arange(order.numel(), device=x.device) + offset[flat_idx[order]]
    # Invert the permutation once. Each token/bank keeps its own K weights.
    dest = torch.empty_like(order).scatter_(0, order, packed_pos)
    inputs = x.float().new_zeros(experts.numel() * rows, x.size(-1))
    inputs.index_copy_(0, dest, x.float().repeat_interleave(top_w.size(1), dim=0))
    mid = torch.bmm(inputs.view(-1, rows, x.size(-1)), up.index_select(0, experts).float().mT)
    mid = apply_spline_kan7(mid, spline)
    out = torch.bmm(mid, down.index_select(0, experts).float().mT)
    out = out.flatten(0, 1).index_select(0, dest).view(*top_w.shape, x.size(-1))
    return (out * top_w.float().unsqueeze(-1)).sum(1).to(x.dtype)


def _prefix_attention(q, k, v, mask):
    """Keep the document mask and physically omit later key/value blocks.

    An arbitrary SDPA mask alone does not ensure the backend skips the upper
    triangle. Limit each query block to its prefix and count the full products
    of the resulting rectangles, including the masked part of diagonal blocks.
    """
    block = 128
    t = q.size(-2)
    parts = []
    for start in range(0, t, block):
        end = min(start + block, t)
        parts.append(F.scaled_dot_product_attention(
            q[..., start:end, :], k[..., :end, :], v[..., :end, :],
            attn_mask=mask[..., start:end, :end],
        ))
    return torch.cat(parts, dim=-2) if len(parts) > 1 else parts[0]


@torch.no_grad()
def _quantile_bias_target(scores_sig: torch.Tensor, alpha_i: torch.Tensor, k: int, n_exp: int) -> torch.Tensor:
    n_tok = scores_sig.size(0)
    if n_tok <= 2:
        return scores_sig.new_zeros((n_exp,), dtype=torch.float32)
    q = max(1, min(n_tok - 1, int(round(n_tok * k / n_exp))))
    margins = scores_sig - alpha_i[:, None]
    kth = max(1, min(n_tok, n_tok - q))
    b_hat = -torch.kthvalue(margins, kth, dim=0).values
    return b_hat - b_hat.mean()


@torch.no_grad()
def _bank_quantiles(
    scores: torch.Tensor,
    alpha: torch.Tensor,
    k: int,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Global exact (optionally language-weighted) quantile targets per subspace bank."""
    n, banks, experts = scores.shape
    if weights is None:
        return torch.cat([_quantile_bias_target(scores[:, i], alpha[:, i], k, experts) for i in range(banks)])
    margins = (scores - alpha.unsqueeze(-1)).reshape(n, -1).T.contiguous()
    values, order = margins.sort(dim=-1, descending=True)
    mass = weights[order].cumsum(-1)
    target = weights.sum() * (k / float(experts))
    idx = (mass < target).sum(-1, keepdim=True).clamp_max(n - 1)
    bias = -values.gather(1, idx).view(banks, experts)
    return (bias - bias.mean(-1, keepdim=True)).flatten()


# ---------------------------------------------------------------------------
# Building blocks: CanonConv, Engram, MoME, DPCNetLite, DeltaReadout, SharedFFN
# ---------------------------------------------------------------------------

class CausalCanonConv(nn.Module):
    """Causal depthwise short-conv (identity-init) with strict <eos> reset."""

    def __init__(self, d: int, k: int = 8):
        super().__init__()
        self.k = k
        w = torch.zeros(k, d)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, self.k):
            if off >= t:
                break
            shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
            same_doc = doc_id[:, off:] == doc_id[:, :-off]
            same_doc = F.pad(same_doc, (off, 0), value=False)
            out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


class EngramModule(nn.Module):
    """Independent depth-specific Engram memory (6 x 65k x 32, +-1 sign, conv k=4, dropout)."""

    def __init__(self, d: int, n_tables: int = 6, buckets: int = 65536, dim: int = 32, signed: bool = True, salt: int = 0):
        super().__init__()
        self.n_tables = n_tables
        self.signed = signed
        self.salt = salt
        self.mods = _top_primes_below(buckets - salt * 131, n_tables)
        self.embs = nn.ModuleList(nn.Embedding(m, dim) for m in self.mods)
        in_d = n_tables * dim
        self.k_proj = nn.Linear(in_d, d, bias=False)
        self.v_proj = nn.Linear(in_d, d, bias=False)
        self.conv = CausalCanonConv(d, k=4)
        self.scale = nn.Parameter(torch.zeros(d))

    def forward(
        self,
        h: torch.Tensor,
        ids: torch.Tensor,
        cid: torch.Tensor,
        doc_id: torch.Tensor,
        eos: int,
        drop_p: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        s = self.salt + 1
        h_raw = [
            cprev1 * (32771 + 17 * s) + cid,
            cid * (40503 + 29 * s) + cprev1 * 131,
            cprev2 * (68917 + 31 * s) + cprev1 * 31337 + cid,
            cprev2 * (92821 + 37 * s) + cprev1 * 17923 + cid * 7,
            cprev2 * (104729 + 41 * s) + cid,
            prev1 * (52433 + 43 * s) + ids,
        ]
        parts = []
        for idx_t, (tbl, hv) in enumerate(zip(self.embs, h_raw[: self.n_tables])):
            bkt = hv % self.mods[idx_t]
            e = rms_norm(tbl(bkt))
            if self.signed:
                sgn = 1.0 - 2.0 * (((hv * 2654435761 + 17 * (idx_t + 1)) >> 16) & 1).to(e.dtype)
                e = e * sgn.unsqueeze(-1)
            parts.append(e)
        cat = apply_dyn_dropout(torch.cat(parts, dim=-1), drop_p, self.training)
        k_vec = rms_norm(self.k_proj(cat))
        v_vec = self.v_proj(cat)
        dot = (rms_norm(h) * k_vec).sum(dim=-1, keepdim=True) / math.sqrt(h.size(-1))
        g = torch.sigmoid(dot - 1.5).to(h.dtype)
        out = self.conv(v_vec * g, doc_id)
        return h + self.scale.to(h.dtype) * out


def _make_mome_bank(rows: int, slots: int, head_dim: int, d: int, init_bound: float = 0.0) -> nn.Parameter:
    bank = nn.Parameter(torch.empty(rows, slots, head_dim))
    bound = init_bound if init_bound > 0.0 else math.sqrt(3.0 / float(d))
    nn.init.uniform_(bank, -bound, bound)
    return bank


class MoMEValueReader(nn.Module):
    """Routed MoME `1_2_M` value/key memory reader (PR #227, arXiv:2609.15126).

    Routes top-k slots + optional always-on shared slot per KV head, with epoch-scheduled
    dropout for multi-epoch generalization on 500k rows.
    """

    def __init__(
        self,
        d: int,
        kv_heads: int,
        head_dim: int,
        slots: int,
        topk: int,
        shared_slot: bool = True,
        vocab_size: int = 16384,
        own_bank: bool = True,
        init_bound: float = 0.0,
    ):
        super().__init__()
        self.heads = kv_heads
        self.head_dim = head_dim
        self.slots = slots
        self.topk = topk
        self.shared_slot = shared_slot
        self.router = nn.Linear(d, kv_heads * slots, bias=True)
        self.value_gate = nn.Linear(min(32, d), kv_heads, bias=False)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        nn.init.zeros_(self.value_gate.weight)
        self.memory = (
            _make_mome_bank(vocab_size, slots + int(shared_slot), head_dim, d, init_bound)
            if own_bank
            else None
        )

    def forward(
        self,
        h: torch.Tensor,
        ids: torch.Tensor,
        bank: torch.Tensor | None = None,
        drop_p: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        bank = self.memory if bank is None else bank
        # True FP32 router scores for numerical stability
        scores = self.router(h.to(self.router.weight.dtype)).float().unflatten(-1, (self.heads, self.slots)).sigmoid()
        weights, chosen = scores.topk(self.topk, dim=-1, sorted=False)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-10)
        if self.shared_slot:
            chosen = torch.cat((chosen, torch.full_like(chosen[..., :1], self.slots)), dim=-1)
            weights = torch.cat((weights, torch.ones_like(weights[..., :1])), dim=-1)
        index = ids[..., None, None] * bank.size(1) + chosen
        selected = F.embedding(index, bank.flatten(0, 1))
        val = (weights[..., None].to(selected.dtype) * selected).sum(-2)
        val = apply_dyn_dropout(val, drop_p, self.training)
        gate_in = h[..., : self.value_gate.in_features].to(self.value_gate.weight.dtype)
        gamma = 2.0 * self.value_gate(gate_in).float().sigmoid()
        return (val.float() * gamma[..., None]).to(h.dtype)  # [B, T, kv_heads, head_dim]


class DPCNetLiteMixer(nn.Module):
    """EOS-isolated chunked DeltaProduct-R2 + AxisWrite mixer (PR #88/#100, compiled-safe).

    Strictly resets Conv4, rank-2 DeltaProduct recurrent state, and AxisWrite EMA at
    every `<eos>` document boundary (`doc_id`), ensuring 0.0 cross-doc & future leakage
    and full compatibility with `torch.compile`, `FlopCounterMode`, and FP32 eval.
    """

    def __init__(self, d: int, heads: int = 6, head_dim: int = 64, axis_dim: int = 128, axis_rank: int = 24, chunk_size: int = 32):
        super().__init__()
        assert heads * head_dim + axis_dim == d
        self.d = d
        self.heads = heads
        self.head_dim = head_dim
        self.delta_dim = heads * head_dim
        self.axis_dim = axis_dim
        self.chunk_size = chunk_size

        # DeltaProduct R2 projections: q, k1, v1, k2, v2 (5 * delta_dim)
        self.qkv_proj = nn.Linear(d, 5 * self.delta_dim, bias=False)
        self.conv_qkv = CausalCanonConv(5 * self.delta_dim, k=4)
        self.gate_proj = nn.Linear(d, 3 * heads, bias=True)
        # AxisWrite low-rank diagonal gated recurrence
        self.axis_down = nn.Linear(d, axis_rank, bias=False)
        self.axis_up = nn.Linear(axis_rank, 2 * axis_dim, bias=True)
        self.head_norm = nn.Parameter(torch.ones(head_dim))
        self.o_proj = nn.Linear(d, d, bias=False)
        self._init_dpc_params()

    def _init_dpc_params(self):
        # Log-spaced decay half-lives between 98 and 2 tokens for DeltaProduct heads
        half_lives = torch.exp(torch.linspace(math.log(98.0), math.log(2.0), self.heads))
        decays = torch.pow(0.5, 1.0 / half_lives).clamp(0.05, 0.995)
        a_bias = torch.log(decays / (1.0 - decays))
        nn.init.zeros_(self.gate_proj.weight)
        with torch.no_grad():
            self.gate_proj.bias[: self.heads].copy_(a_bias)
            self.gate_proj.bias[self.heads :].fill_(-1.0)
        nn.init.zeros_(self.axis_up.bias)
        with torch.no_grad():
            # First axis_dim are forget logits; slow/fast split
            self.axis_up.bias[: self.axis_dim].fill_(1.5)

    def _delta_r2_chunked(
        self,
        q: torch.Tensor,
        k1: torch.Tensor,
        v1: torch.Tensor,
        k2: torch.Tensor,
        v2: torch.Tensor,
        a: torch.Tensor,
        b1: torch.Tensor,
        b2: torch.Tensor,
        doc_id: torch.Tensor,
    ) -> torch.Tensor:
        """Exact EOS-isolated chunked WY rank-2 DeltaProduct recurrence (FP32 state, compile-safe).

        Computes all intra-chunk Householder/WY solves in parallel (`M = 2*C` block-triangular
        systems, block-diagonal across `<eos>` document boundaries) and loops only over
        `ceil(T / C)` chunks (`63` steps at `T=1000, C=16` instead of `1000`).
        """
        bsz, seqlen, h, dh = q.shape
        c_sz = max(2, int(self.chunk_size))
        m_sub = 2 * c_sz
        pad = (c_sz - (seqlen % c_sz)) % c_sz
        t_pad = seqlen + pad
        n_chunks = t_pad // c_sz

        qf, k1f, v1f, k2f, v2f = q.float(), k1.float(), v1.float(), k2.float(), v2.float()
        af, b1f, b2f = a.float(), b1.float(), b2.float()
        if pad > 0:
            qf = F.pad(qf, (0, 0, 0, 0, 0, pad))
            k1f = F.pad(k1f, (0, 0, 0, 0, 0, pad))
            v1f = F.pad(v1f, (0, 0, 0, 0, 0, pad))
            k2f = F.pad(k2f, (0, 0, 0, 0, 0, pad))
            v2f = F.pad(v2f, (0, 0, 0, 0, 0, pad))
            af = F.pad(af, (0, 0, 0, pad), value=0.5)
            b1f = F.pad(b1f, (0, 0, 0, pad), value=0.0)
            b2f = F.pad(b2f, (0, 0, 0, pad), value=0.0)
            doc_p = F.pad(doc_id, (0, pad), value=-999)
        else:
            doc_p = doc_id

        # Reshape into [B, N_c, C, ...] and interleave rank-1/rank-2 sub-steps -> [B, N_c, H, M, Dh]
        q_c = qf.view(bsz, n_chunks, c_sz, h, dh).transpose(2, 3)  # [B, N_c, H, C, Dh]
        k_c = torch.stack((k1f, k2f), dim=2).view(bsz, n_chunks, m_sub, h, dh).transpose(2, 3)
        v_c = torch.stack((v1f, v2f), dim=2).view(bsz, n_chunks, m_sub, h, dh).transpose(2, 3)
        beta_c = torch.stack((b1f, b2f), dim=2).view(bsz, n_chunks, m_sub, h).transpose(2, 3)  # [B, N_c, H, M]

        log_a = af.clamp(1e-4, 1.0).log()
        g_step = torch.stack((log_a, torch.zeros_like(log_a)), dim=2).view(bsz, n_chunks, m_sub, h).transpose(2, 3)

        doc_c = doc_p.view(bsz, n_chunks, c_sz)
        doc_u = doc_c.repeat_interleave(2, dim=-1)  # [B, N_c, M]
        prev_end_doc = F.pad(doc_c[:, :-1, -1], (1, 0), value=-1)  # [B, N_c]

        tril_m = torch.ones((m_sub, m_sub), device=q.device, dtype=torch.bool).tril()
        same_doc = (doc_u[..., :, None] == doc_u[..., None, :]).unsqueeze(2)  # [B, N_c, 1, M, M]
        # Exact document-local cumsum so prior documents never enter later documents' FP32 sum (0.0 EOS leak!)
        g_cum = torch.matmul((tril_m & same_doc).float(), g_step.unsqueeze(-1)).squeeze(-1)  # [B, N_c, H, M]
        diff_g = (g_cum[..., :, None] - g_cum[..., None, :]).clamp(max=0.0)
        d_intra = torch.where(tril_m & same_doc, diff_g.exp(), torch.zeros_like(diff_g))
        d_strict = d_intra.tril(diagonal=-1)

        same_prev = (doc_u == prev_end_doc.unsqueeze(-1)).unsqueeze(2)  # [B, N_c, 1, M]
        d_from_start = torch.where(same_prev, g_cum.exp(), torch.zeros_like(g_cum))

        same_end = (doc_u == doc_u[..., -1:]).unsqueeze(2)
        d_to_end = torch.where(same_end, (g_cum[..., -1:] - g_cum).clamp(max=0.0).exp(), torch.zeros_like(g_cum))

        same_whole = (doc_u[..., -1] == prev_end_doc).unsqueeze(2)  # [B, N_c, 1]
        d_carry = torch.where(same_whole, g_cum[..., -1].exp(), torch.zeros_like(g_cum[..., -1]))  # [B, N_c, H]

        # Parallel chunked WY solve: A * [U_raw, W_raw] = [beta * V, beta * d_from_start * K]
        kk = torch.matmul(k_c, k_c.mT)  # [B, N_c, H, M, M]
        eye_m = torch.eye(m_sub, device=q.device, dtype=torch.float32)
        a_mat = eye_m + (beta_c.unsqueeze(-1) * d_strict) * kk
        rhs_uv = torch.cat(
            (beta_c.unsqueeze(-1) * v_c, (beta_c * d_from_start).unsqueeze(-1) * k_c),
            dim=-1,
        )  # [B, N_c, H, M, 2*Dh]
        sol = torch.linalg.solve_triangular(a_mat, rhs_uv, upper=False, unitriangular=True)
        u_raw, w_raw = sol.split(dh, dim=-1)  # each [B, N_c, H, M, Dh]

        # Precompute read/write projections in parallel outside the chunk loop
        qk_d = d_intra[:, :, :, 1::2, :] * torch.matmul(q_c, k_c.mT)  # [B, N_c, H, C, M]
        q_start = d_from_start[:, :, :, 1::2].unsqueeze(-1) * q_c     # [B, N_c, H, C, Dh]
        k_end_t = (d_to_end.unsqueeze(-1) * k_c).mT                   # [B, N_c, H, Dh, M]

        state = qf.new_zeros((bsz, h, dh, dh))
        y_chunks: list[torch.Tensor] = []
        for ci in range(n_chunks):
            e_c = u_raw[:, ci] - torch.matmul(w_raw[:, ci], state)  # [B, H, M, Dh]
            y_c = torch.matmul(q_start[:, ci], state) + torch.matmul(qk_d[:, ci], e_c)  # [B, H, C, Dh]
            y_chunks.append(y_c.transpose(1, 2))  # [B, C, H, Dh]
            state = d_carry[:, ci, :, None, None] * state + torch.matmul(k_end_t[:, ci], e_c)

        out = torch.cat(y_chunks, dim=1)
        return out[:, :seqlen] if pad > 0 else out

    def _axis_write_eos(self, f_gate: torch.Tensor, val: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        """Exact EOS-isolated chunked Hillis-Steele parallel affine scan for AxisWrite."""
        bsz, seqlen, ad = val.shape
        c_sz = 32
        pad = (c_sz - (seqlen % c_sz)) % c_sz
        t_pad = seqlen + pad
        n_chunks = t_pad // c_sz

        prev_doc_all = F.pad(doc_id[:, :-1], (1, 0), value=-1)
        same_all = (doc_id == prev_doc_all).float().unsqueeze(-1)
        f_eff = f_gate.float() * same_all
        u_eff = (1.0 - f_eff.abs()) * val.float()

        if pad > 0:
            f_eff = F.pad(f_eff, (0, 0, 0, pad), value=0.0)
            u_eff = F.pad(u_eff, (0, 0, 0, pad), value=0.0)

        a_cur = f_eff.view(bsz, n_chunks, c_sz, ad)
        b_cur = u_eff.view(bsz, n_chunks, c_sz, ad)

        stride = 1
        while stride < c_sz:
            a_prev = a_cur[:, :, :-stride]
            b_prev = b_cur[:, :, :-stride]
            a_hi = a_cur[:, :, stride:]
            b_hi = b_cur[:, :, stride:]
            b_cur = torch.cat((b_cur[:, :, :stride], a_hi * b_prev + b_hi), dim=2)
            a_cur = torch.cat((a_cur[:, :, :stride], a_hi * a_prev), dim=2)
            stride *= 2

        state = u_eff.new_zeros((bsz, ad))
        y_chunks: list[torch.Tensor] = []
        for ci in range(n_chunks):
            y_c = a_cur[:, ci] * state.unsqueeze(1) + b_cur[:, ci]
            y_chunks.append(y_c)
            state = y_c[:, -1]

        out = torch.cat(y_chunks, dim=1)
        return out[:, :seqlen] if pad > 0 else out

    def forward(self, z: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        b, t, _ = z.shape
        raw = self.conv_qkv(self.qkv_proj(z), doc_id)
        q, k1, v1, k2, v2 = raw.split(self.delta_dim, dim=-1)
        q = F.normalize(F.silu(q).view(b, t, self.heads, self.head_dim).float(), dim=-1, eps=1e-6)
        k1 = F.normalize(F.silu(k1).view(b, t, self.heads, self.head_dim).float(), dim=-1, eps=1e-6)
        k2 = F.normalize(F.silu(k2).view(b, t, self.heads, self.head_dim).float(), dim=-1, eps=1e-6)
        v1 = torch.tanh(v1.view(b, t, self.heads, self.head_dim).float())
        v2 = torch.tanh(v2.view(b, t, self.heads, self.head_dim).float())

        gates = self.gate_proj(z).float()
        a_log, b1_log, b2_log = gates.split(self.heads, dim=-1)
        a = torch.sigmoid(a_log).clamp(0.01, 0.995)
        b1 = torch.sigmoid(b1_log)
        b2 = torch.sigmoid(b2_log)

        delta_y = self._delta_r2_chunked(q, k1, v1, k2, v2, a, b1, b2, doc_id)
        delta_y = rms_norm(delta_y) * self.head_norm.float()
        delta_y = delta_y.reshape(b, t, self.delta_dim)

        ax_raw = self.axis_up(self.axis_down(z)).float()
        f_raw, v_raw = ax_raw.split(self.axis_dim, dim=-1)
        f_gate = 1.0 - 2.0 * torch.sigmoid(f_raw)
        axis_y = self._axis_write_eos(f_gate, torch.tanh(v_raw), doc_id)

        merged = torch.cat((delta_y, axis_y), dim=-1).to(z.dtype)
        return self.o_proj(merged)


class CausalDeltaReadoutV2(nn.Module):
    """Causal residual-prediction reader with Wave 7 contextual write-gate W_write."""

    def __init__(self, d: int, delta_dim: int = 128, heads: int = 2, write_gate: bool = True):
        super().__init__()
        assert delta_dim % heads == 0
        self.heads = heads
        self.hd = delta_dim // heads
        self.q_proj = nn.Linear(d, delta_dim, bias=False)
        self.k_proj = nn.Linear(d, delta_dim, bias=False)
        self.val_proj = nn.Linear(d, delta_dim, bias=False)
        self.pred_proj = nn.Linear(d, delta_dim, bias=False)
        self.o_proj = nn.Linear(delta_dim, d, bias=False)
        self.gate_proj = nn.Linear(d, 1, bias=False)
        self.log_temp = nn.Parameter(torch.zeros(heads))
        self.decay_raw = nn.Parameter(torch.full((heads,), -1.0))
        if write_gate:
            self.write_proj = nn.Linear(d, heads, bias=True)
            nn.init.zeros_(self.write_proj.weight)
            nn.init.constant_(self.write_proj.bias, 2.0)
        else:
            self.write_proj = None

    def forward(
        self,
        h: torch.Tensor,
        ids: torch.Tensor,
        next_emb: torch.Tensor,
        strict_prev: torch.Tensor,
        eos: int,
    ) -> torch.Tensor:
        b, t, _ = h.shape
        hn = rms_norm(h)
        q = rms_norm(self.q_proj(hn).view(b, t, self.heads, self.hd).transpose(1, 2))
        k = rms_norm(self.k_proj(hn).view(b, t, self.heads, self.hd).transpose(1, 2))
        err = self.val_proj(next_emb) - self.pred_proj(hn)
        err_h = err.view(b, t, self.heads, self.hd).transpose(1, 2)

        temps = (1.5 / math.sqrt(self.hd)) * torch.exp(self.log_temp.float().clamp(-2.0, 2.0))
        scores = (q @ k.mT).float() * temps[None, :, None, None]

        pos = torch.arange(t, device=h.device, dtype=torch.float32)
        log_dist = torch.log1p((pos[:, None] - pos[None, :]).clamp_min(0.0))
        dec = F.softplus(self.decay_raw.float())
        scores = scores - dec[None, :, None, None] * log_dist[None, None, :, :]

        if self.write_proj is not None:
            w_log = F.logsigmoid(self.write_proj(hn).float())
            scores = scores + w_log.transpose(1, 2).unsqueeze(-2)

        next_ids = F.pad(ids[:, 1:], (0, 1), value=eos)
        valid = strict_prev & (next_ids != eos)[:, None, :]
        scores = scores.masked_fill(~valid[:, None, :, :], float("-inf"))
        null_col = torch.zeros((b, self.heads, t, 1), device=h.device, dtype=torch.float32)
        attn = torch.cat((scores, null_col), dim=-1).softmax(dim=-1)[..., :-1]
        ret = (attn.to(err_h.dtype) @ err_h).transpose(1, 2).reshape(b, t, self.heads * self.hd)
        gate = torch.sigmoid(self.gate_proj(hn) - 1.5).to(h.dtype)
        return h + gate * self.o_proj(ret)


class DenseSharedFFN(nn.Module):
    def __init__(self, d: int, h: int, use_cross_spline: bool = False, cross_init: str = "relu2_zero"):
        super().__init__()
        self.use_cross_spline = use_cross_spline
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        if use_cross_spline:
            self.spline_coeff = _init_cross_spline5(h, mode=cross_init)
        else:
            self.spline_coeff = _init_spline7(h)

    def forward(self, z: torch.Tensor, doc_id: torch.Tensor | None = None) -> torch.Tensor:
        u = self.up(z)
        if self.use_cross_spline:
            assert doc_id is not None
            return self.down(apply_cross_spline5(u, self.spline_coeff, doc_id))
        return self.down(apply_spline_kan7(u, self.spline_coeff))


# ---------------------------------------------------------------------------
# Transformer / Mega-Fusion Block
# ---------------------------------------------------------------------------

class MegaFusionBlock(nn.Module):
    def __init__(self, c: MegaFusionConfig, layer_idx: int):
        super().__init__()
        d = c.hidden_size
        self.d = d
        self.layer_idx = layer_idx
        self.is_dpc = layer_idx in set(c.dpc_layers)
        self.attn_dim = c.attn_dim
        self.head_dim = c.head_dim
        self.heads = self.attn_dim // c.head_dim
        self.kv_heads = c.num_kv_heads
        self.kv_dim = self.kv_heads * c.head_dim
        assert self.heads % self.kv_heads == 0

        self.soft_xsa = c.soft_xsa
        self.use_vres = c.value_residual and layer_idx > 0
        self.mix = nn.Parameter(torch.zeros(d))

        if self.is_dpc:
            self.dpc = DPCNetLiteMixer(
                d,
                heads=c.dpc_heads,
                head_dim=c.dpc_head_dim,
                axis_dim=c.dpc_axis_dim,
                axis_rank=c.dpc_axis_rank,
                chunk_size=c.dpc_chunk_size,
            )
            self.qkv = self.proj = self.gain = self.xsa_alpha = self.gate = self.v_lambda = None
            self.has_ve = False
            self.ve_gate = None
            self.mosaic = None
            self.mome = self.bigram = self.second = self.key_mix = None
        else:
            self.dpc = None
            self.qkv = nn.Linear(d, self.attn_dim + 2 * self.kv_dim, bias=False)
            self.proj = nn.Linear(self.attn_dim, d, bias=False)
            self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
            self.xsa_alpha = nn.Parameter(torch.ones((1, self.heads, 1, 1))) if c.soft_xsa else None
            self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated_attn else None
            self.v_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15)) if self.use_vres else None

            self.has_ve = c.value_embeds > 0 and (
                layer_idx < c.value_embeds or layer_idx >= c.num_hidden_layers - c.value_embeds
            )
            self.ve_gate = nn.Parameter(torch.zeros((1, self.kv_heads, 1, 1))) if self.has_ve else None

            # Memory Mosaics (PR #237)
            self.mosaic = (
                nn.Parameter(torch.tensor(float(c.mosaic_init)))
                if layer_idx in set(c.mosaic_layers)
                else None
            )

            # MoME + Bigram-MoME CRT + MoME-KV (PR #227)
            has_tok_mome = c.use_mome and layer_idx in set(c.mome_layers)
            has_bi_mome = c.use_bigram_mome and layer_idx in set(c.bigram_layers)
            self.mome = (
                MoMEValueReader(
                    d,
                    self.kv_heads,
                    self.head_dim,
                    c.mome_slots,
                    c.mome_topk,
                    shared_slot=c.use_mome_shared_slot,
                    vocab_size=c.vocab_size,
                    own_bank=True,
                    init_bound=c.mome_memory_init,
                )
                if has_tok_mome
                else None
            )
            self.bigram = (
                MoMEValueReader(
                    d,
                    self.kv_heads,
                    self.head_dim,
                    c.bigram_slots,
                    c.bigram_topk,
                    shared_slot=c.use_mome_shared_slot,
                    vocab_size=c.vocab_size,
                    own_bank=False,
                )
                if has_bi_mome
                else None
            )
            self.second = (
                MoMEValueReader(
                    d,
                    self.kv_heads,
                    self.head_dim,
                    c.bigram_slots,
                    c.bigram_topk,
                    shared_slot=c.use_mome_shared_slot,
                    vocab_size=c.vocab_size,
                    own_bank=False,
                )
                if has_bi_mome
                else None
            )
            self.key_mix = (
                nn.Parameter(torch.zeros(self.kv_heads))
                if (c.use_mome_kv and (has_tok_mome or has_bi_mome))
                else None
            )

        self.canon_a = CausalCanonConv(d, c.canon_kernel)
        self.canon_c = CausalCanonConv(d, c.canon_kernel)

        # Native 3D MoE (standard OR Dual-Subspace Stable LatentMoE++ + Tapered per-layer E_l)
        self.moe_mode = c.moe_mode
        self.moe_experts = c.layer_experts(layer_idx)
        self.moe_topk = c.moe_topk
        self.moe_exp_dim = c.moe_expert_dim
        self.moe_subspaces = c.moe_subspaces
        self.interleave = self.moe_subspaces > 1 and (layer_idx % 2 == 1)
        self.moe_weighted_balance = c.moe_weighted_balance
        self.moe_quantile_balance = c.moe_quantile_balance
        self.moe_qb_lang_lambda = c.moe_qb_lang_lambda
        self.moe_ghost_mask = c.moe_ghost_mask
        self.moe_latent_norm = c.moe_latent_norm
        self.moe_latent_up_norm = c.moe_latent_up_norm
        self.moe_radial_gain = c.moe_radial_gain
        self.rep_assign_mask_p = c.rep_assign_mask_p

        self.router = nn.Linear(d, self.moe_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(self.moe_experts))

        if self.moe_mode == "latent_pp":
            r = c.moe_latent_dim
            self.routed_dim = r
            s = self.moe_subspaces
            if s > 1:
                self.latent_down = self.latent_up = None
                self.latent_down_banks = nn.ModuleList(nn.Linear(d // s, r, bias=False) for _ in range(s))
                self.latent_up_banks = nn.ModuleList(nn.Linear(r, d // s, bias=False) for _ in range(s))
            else:
                self.latent_down = nn.Linear(d, r, bias=False)
                self.latent_up = nn.Linear(r, d, bias=False)
                self.latent_down_banks = self.latent_up_banks = None
            if self.moe_radial_gain:
                self.rad_b = nn.Parameter(torch.zeros(s))
                self.rad_t = nn.Parameter(torch.zeros(s))
                self.register_buffer("rad_mu", torch.zeros(s))
                self.register_buffer("rad_step", torch.zeros((), dtype=torch.long))
                self.register_buffer("_rad_sum", torch.zeros(s), persistent=False)
                self.register_buffer("_rad_count", torch.zeros(()), persistent=False)
            else:
                self.rad_b = self.rad_t = None
        else:
            self.routed_dim = d
            self.latent_down = self.latent_up = None
            self.latent_down_banks = self.latent_up_banks = None
            self.rad_b = self.rad_t = None

        self.w_up = nn.Parameter(torch.empty(self.moe_experts, c.moe_expert_dim, self.routed_dim))
        self.w_down = nn.Parameter(torch.empty(self.moe_experts, self.routed_dim, c.moe_expert_dim))
        self.moe_spline_coeff = _init_spline7(c.moe_expert_dim)
        self.shared_ffn = DenseSharedFFN(
            d,
            c.moe_shared_dim,
            use_cross_spline=c.use_cross_spline_shared,
            cross_init=c.cross_spline_init,
        )
        self.shared_gate = nn.Linear(d, 1, bias=False)

        # Latent-Key AttnRes support for encoder half (layers < L // 2)
        self.return_attnres_key = c.use_latent_attnres and layer_idx < (c.num_hidden_layers // 2)
        if self.return_attnres_key and self.moe_mode == "standard":
            self.attnres_key_proj = nn.Linear(d, c.attnres_key_dim, bias=False)
        else:
            self.attnres_key_proj = None

        self._qb_buf: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
        self._qb_pending: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

    def _attention(
        self,
        z: torch.Tensor,
        ids: torch.Tensor,
        doc_id: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        ve_vec: torch.Tensor | None,
        bigram_tables: list[tuple[torch.Tensor, torch.Tensor]] | None,
        attn_mask: torch.Tensor | None,
        mome_drop: torch.Tensor | float = 0.0,
    ):
        b, t, _ = z.shape
        q, k, v = self.qkv(z).split([self.attn_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        if ve_vec is not None and self.ve_gate is not None:
            ve_h = ve_vec.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
            v = v + self.ve_gate.to(v.dtype) * rms_norm(ve_h)

        # MoME Value + Key injection (PR #227)
        if self.mome is not None:
            mem = self.mome(z, ids, drop_p=mome_drop).transpose(1, 2).to(v.dtype)
            v = v + mem
            if self.key_mix is not None:
                k = k + self.key_mix.tanh().to(k.dtype)[None, :, None, None] * mem

        if self.bigram is not None and bigram_tables:
            mem = self.bigram(z, bigram_tables[0][0], bank=bigram_tables[0][1], drop_p=mome_drop)
            if self.second is not None and len(bigram_tables) > 1:
                mem = (mem + self.second(z, bigram_tables[1][0], bank=bigram_tables[1][1], drop_p=mome_drop)) * (1.0 / math.sqrt(2.0))
            mem = mem.transpose(1, 2).to(v.dtype)
            v = v + mem
            if self.key_mix is not None:
                k = k + self.key_mix.tanh().to(k.dtype)[None, :, None, None] * mem

        v0_out = v if v0 is None else v0
        if v0 is not None and self.use_vres:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        # Memory Mosaics (PR #237): last KV head indexes V_s using K_{s-1} with strict EOS reset
        if self.mosaic is not None:
            kl = k[:, -1:]
            kp = F.pad(kl[:, :, :-1], (0, 0, 1, 0))
            same = doc_id == F.pad(doc_id[:, :-1], (1, 0), value=-1)
            kp = kp * same[:, None, :, None].to(k.dtype)
            k = torch.cat((k[:, :-1], kl + self.mosaic.to(k.dtype) * (kp - kl)), dim=1)

        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_full = k.repeat_interleave(rep, dim=1)
            v_full = v.repeat_interleave(rep, dim=1)
        else:
            k_full, v_full = k, v

        if not self.training:
            scale = 1.0 / math.sqrt(self.head_dim)
            attn_logits = (q.float() @ k_full.float().mT) * scale
            if attn_mask is not None:
                attn_logits = attn_logits.masked_fill(~attn_mask, float("-inf"))
            else:
                tri_m = torch.ones((t, t), device=q.device, dtype=torch.bool).tril()
                attn_logits = attn_logits.masked_fill(~tri_m, float("-inf"))
            a = (attn_logits.softmax(dim=-1) @ v_full.float()).to(q.dtype)
        else:
            if attn_mask is not None:
                a = _prefix_attention(q, k_full, v_full, attn_mask)
            else:
                a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)

        if self.soft_xsa and self.xsa_alpha is not None:
            u = F.normalize(v_full.float(), dim=-1, eps=1e-6).to(a.dtype)
            alpha = self.xsa_alpha.to(a.dtype)
            a = a - alpha * (a * u).sum(-1, keepdim=True) * u

        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, self.attn_dim)), v0_out

    def _normalize_latent_output(self, out: torch.Tensor) -> torch.Tensor:
        if not self.moe_radial_gain:
            return rms_norm(out) if self.moe_latent_up_norm else out
        log_rho = (out.float().square().mean(-1, keepdim=True) + 1e-6).sqrt().log()
        if self.training and torch.is_grad_enabled():
            self._rad_sum.add_(log_rho.detach().reshape(-1, self.moe_subspaces).sum(0))
            self._rad_count.add_(out.size(0))
        lam = 0.5 * self.rad_b.float().tanh()
        tau = torch.exp2(self.rad_t.float().tanh())
        gain = 1.0 + lam * ((log_rho.squeeze(-1) - self.rad_mu.float()) / tau).tanh()
        return rms_norm(out) * gain.unsqueeze(-1).to(out.dtype)

    @torch.no_grad()
    def _global_qb_target(self) -> torch.Tensor:
        scores, alpha, weights = zip(*self._qb_buf)
        weight = None
        if any(w is not None for w in weights):
            weight = torch.cat([w if w is not None else a.new_ones(a.size(0)) for w, a in zip(weights, alpha)])
        return _bank_quantiles(torch.cat(scores), torch.cat(alpha), self.moe_topk // self.moe_subspaces, weight)

    def _route_moe(
        self,
        z: torch.Tensor,
        tok_bal_w: torch.Tensor | None,
        use_grouped_mm: bool,
        rep_row_mask: torch.Tensor | None = None,
    ):
        b, t, _ = z.shape
        x = z.flatten(0, 1)  # [N, D]
        n_tok = x.size(0)
        s = self.moe_subspaces
        k_bank = self.moe_topk // s
        e_bank = self.moe_experts // s

        # True FP32 router
        if x.is_cuda:
            with torch.autocast("cuda", enabled=False):
                scores_full = F.linear(x.float(), self.router.weight.float())
        else:
            scores_full = F.linear(x.float(), self.router.weight.float())

        scores = scores_full.view(n_tok * s, e_bank)

        # Optional LatentMoE++ down-projection (single or dual subspace with alternating permutation)
        routed_in = x
        if self.moe_mode == "latent_pp":
            if s > 1:
                x_perm = x.view(n_tok, self.d // s, s).transpose(1, 2).reshape_as(x) if self.interleave else x
                routed_in = torch.stack(
                    [proj(chunk) for proj, chunk in zip(self.latent_down_banks, x_perm.chunk(s, dim=-1))],
                    dim=1,
                ).flatten(0, 1)  # [N*S, r]
            else:
                routed_in = self.latent_down(x)  # [N, r]
            if self.moe_latent_norm:
                routed_in = rms_norm(routed_in)

        # Selection: Quantile Balancing (PR #236) OR Wave-7 Bias Balancing
        if self.moe_quantile_balance:
            s_sig = scores.sigmoid()
            sel_scores = (s_sig.view(n_tok, -1) + self.router_bias.float()).view_as(scores)
            kp1 = min(e_bank, k_bank + 1)
            if self.moe_ghost_mask:
                eligible = s_sig >= 1e-6
                enough = eligible.sum(-1, keepdim=True) >= kp1
                sel_scores = sel_scores.masked_fill(enough & ~eligible, float("-inf"))
            vals, idx = sel_scores.topk(kp1, dim=-1)
            top_idx_local = idx[:, :k_bank]
            raw_sig = s_sig.gather(-1, top_idx_local)
            if self.training and torch.is_grad_enabled() and kp1 > k_bank:
                sig_det = s_sig.detach().view(n_tok, s, e_bank)
                alpha_det = vals[:, k_bank].detach().view(n_tok, s)
                w_det = None
                if self.moe_qb_lang_lambda > 0.0 and tok_bal_w is not None:
                    lam = self.moe_qb_lang_lambda
                    w_det = (1.0 - lam) + lam * tok_bal_w.detach().float().reshape(-1)
                target_list = self._qb_pending if torch.compiler.is_compiling() else self._qb_buf
                target_list.append((sig_det, alpha_det, w_det))
        else:
            sel_scores = (scores.view(n_tok, -1) + self.router_bias.float()).view_as(scores)
            if self.moe_ghost_mask:
                s_sig = scores.sigmoid()
                eligible = s_sig >= 1e-6
                enough = eligible.sum(-1, keepdim=True) >= k_bank
                sel_scores = sel_scores.masked_fill(enough & ~eligible, float("-inf"))
            _, top_idx_local = sel_scores.topk(k_bank, dim=-1)
            raw_sig = scores.gather(-1, top_idx_local).sigmoid()

        top_w = raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # [N*S, k_bank]

        # Optional Iberia-MoE assignment-level repetition masking (applied ONLY on repeated rows!)
        if self.training and self.rep_assign_mask_p > 0.0 and rep_row_mask is not None:
            rep_tok = rep_row_mask.view(b, 1).expand(b, t).reshape(n_tok)
            if s > 1:
                rep_tok = rep_tok.repeat_interleave(s)
            keep_p = 1.0 - self.rep_assign_mask_p
            keep_m = (torch.rand_like(top_w) < keep_p).float()
            # Ensure at least one expert survives per token-bank when masked
            all_zero = keep_m.sum(dim=-1, keepdim=True) == 0.0
            keep_m = torch.where(all_zero, torch.ones_like(keep_m), keep_m / keep_p)
            top_w = torch.where(rep_tok.unsqueeze(-1), top_w * keep_m, top_w)

        top_w_dt = top_w.to(x.dtype)

        if s > 1:
            offsets = torch.arange(s, device=x.device) * e_bank
            top_idx_global = (top_idx_local.view(n_tok, s, k_bank) + offsets[None, :, None]).view(n_tok * s, k_bank)
        else:
            top_idx_global = top_idx_local

        flat_idx = top_idx_global.reshape(-1)  # [N*K]
        flat_w = top_w_dt.reshape(-1)

        gmm = _grouped_mm_fn()
        run_fast = use_grouped_mm and gmm is not None and _grouped_mm_available(routed_in)

        load_i32 = torch.zeros(self.moe_experts, device=x.device, dtype=torch.int32)
        load_i32.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int32))

        if run_fast:
            order = flat_idx.argsort()
            sorted_src = order // k_bank
            sx = routed_in.index_select(0, sorted_src).bfloat16()
            offs = load_i32.cumsum(0, dtype=torch.int32)
            h_mid = gmm(sx, self.w_up.bfloat16().transpose(-1, -2), offs=offs)
            h_mid = apply_spline_kan7(h_mid, self.moe_spline_coeff).bfloat16()
            sorted_y = gmm(h_mid, self.w_down.bfloat16().transpose(-1, -2), offs=offs).to(x.dtype)
            unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
            out = (unsorted * flat_w[:, None]).view(n_tok * s, k_bank, self.routed_dim).sum(dim=1)
        else:
            if not self.training:
                out = _eval_experts(
                    routed_in, flat_idx, load_i32, top_w, self.w_up, self.w_down, self.moe_spline_coeff
                )
            elif routed_in.device.type == "meta":
                # Exact matmul-FLOPs-equivalent batched path for zero-RAM meta FlopCounterMode
                h_mid = apply_spline_kan7(
                    F.linear(
                        routed_in.unsqueeze(1).expand(n_tok * s, k_bank, self.routed_dim),
                        self.w_up[0],
                    ),
                    self.moe_spline_coeff,
                )
                out = (F.linear(h_mid, self.w_down[0]) * top_w_dt.unsqueeze(-1)).sum(dim=1)
            else:
                # One counts transfer per layer. Unbind once to avoid allocating
                # an E x H x R gradient for every individual expert selection.
                order = flat_idx.argsort()
                sorted_src = order // k_bank
                sx = routed_in.index_select(0, sorted_src)
                counts = load_i32.tolist()
                def split_linear(inp, weights):
                    return torch.cat([
                        F.linear(piece, w)
                        for piece, w in zip(inp.split(counts, dim=0), weights.unbind(0))
                        if piece.size(0)
                    ], dim=0)
                h_mid = apply_spline_kan7(split_linear(sx, self.w_up), self.moe_spline_coeff)
                sorted_y = split_linear(h_mid, self.w_down)
                unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
                out = (unsorted * flat_w[:, None]).view(n_tok * s, k_bank, self.routed_dim).sum(dim=1)

        # LatentMoE++ pre-W_up normalization + radial gain + up-projection
        attnres_key = None
        if self.moe_mode == "latent_pp":
            if s > 1:
                out = out.view(n_tok, s, self.routed_dim)
            out = self._normalize_latent_output(out)
            if self.return_attnres_key:
                key_r = rms_norm(out.mean(dim=1) if s > 1 else out)
                attnres_key = key_r.view(b, t, self.routed_dim)
            if s > 1:
                out = torch.cat([proj(out[:, i]) for i, proj in enumerate(self.latent_up_banks)], dim=-1)
                if self.interleave:
                    out = out.view(n_tok, s, self.d // s).transpose(1, 2).reshape_as(x)
            else:
                out = self.latent_up(out)
        elif self.return_attnres_key and self.attnres_key_proj is not None:
            attnres_key = rms_norm(self.attnres_key_proj(out)).view(b, t, -1)

        # Router load balance loss & diagnostics
        use_wbal = self.moe_weighted_balance and self.training and tok_bal_w is not None
        if use_wbal:
            w_tok = tok_bal_w.float()
            w_flat = w_tok.repeat_interleave(self.moe_topk) if self.moe_topk > 1 else w_tok
            bal_load = torch.zeros(self.moe_experts, device=x.device, dtype=torch.float32)
            bal_load.scatter_add_(0, flat_idx, w_flat)
            if self.moe_quantile_balance:
                balance = x.new_zeros((), dtype=torch.float32)
            else:
                w_probs = (scores_full.softmax(-1) * w_tok[:, None]).sum(0) / w_tok.sum().clamp_min(1e-6)
                balance = (w_probs * (self.moe_experts * bal_load / bal_load.sum().clamp_min(1e-6))).sum()
        else:
            bal_load = load_i32.float()
            if self.moe_quantile_balance:
                balance = x.new_zeros((), dtype=torch.float32)
            else:
                balance = (
                    scores_full.softmax(-1).mean(0)
                    * (self.moe_experts * bal_load / max(1, flat_idx.numel()))
                ).sum()

        return out.view_as(z), balance, bal_load.detach(), attnres_key

    def forward(
        self,
        x: torch.Tensor,
        start: torch.Tensor,
        ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        ve_vec: torch.Tensor | None,
        bigram_tables: list[tuple[torch.Tensor, torch.Tensor]] | None,
        attn_mask: torch.Tensor | None,
        doc_id: torch.Tensor,
        tok_bal_w: torch.Tensor | None,
        resid_drop: torch.Tensor | float,
        routed_drop: torch.Tensor | float,
        mome_drop: torch.Tensor | float,
        use_grouped_mm: bool,
        rep_row_mask: torch.Tensor | None = None,
    ):
        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x)
        z = self.canon_a(z, doc_id)
        if self.is_dpc:
            a_out = self.dpc(z, doc_id)
            v0_out = v0
        else:
            a_out, v0_out = self._attention(
                z, ids, doc_id, cos, sin, v0, ve_vec, bigram_tables, attn_mask, mome_drop=mome_drop
            )
        x = x + apply_dyn_dropout(a_out, resid_drop, self.training)

        zn = rms_norm(x)
        zn = self.canon_c(zn, doc_id)
        sh_out = self.shared_ffn(zn, doc_id) * (2.0 * torch.sigmoid(self.shared_gate(zn)))
        sh_out = apply_dyn_dropout(sh_out, resid_drop, self.training)
        rt_out, bal, bal_load, key = self._route_moe(
            zn, tok_bal_w=tok_bal_w, use_grouped_mm=use_grouped_mm, rep_row_mask=rep_row_mask
        )
        rt_out = apply_dyn_dropout(rt_out, routed_drop, self.training)
        return x + sh_out + rt_out, v0_out, bal, bal_load, key


# ---------------------------------------------------------------------------
# Stage-2 Exact N-Gram Hash Helpers (PR #246)
# ---------------------------------------------------------------------------

def _ng_shr(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x >> k) & ((1 << (64 - k)) - 1)


def _ng_mix64(h: torch.Tensor) -> torch.Tensor:
    h = h ^ _ng_shr(h, 30)
    h = h * _NG_M1
    h = h ^ _ng_shr(h, 27)
    h = h * _NG_M2
    return h ^ _ng_shr(h, 31)


def _ng_hash_ctx(ids: torch.Tensor, order: int) -> torch.Tensor:
    """Compute exact 64-bit context hash (low 14 bits zeroed, sign-bit flipped for signed int64 order)."""
    x = ids.to(torch.int64) + 1
    t = x.size(1)
    xp = F.pad(x, (order - 1, 0), value=0)
    h = torch.full_like(x, order)
    for k in range(order):
        h = h * _NG_P + xp[:, k : k + t]
    return (_ng_mix64(h) & (~_NG_LOW)) ^ _NG_SIGN


def _ng_find(keys: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if keys.numel() == 0:
        z = torch.zeros_like(q, dtype=torch.long)
        return z, torch.zeros_like(q, dtype=torch.bool)
    i = torch.searchsorted(keys, q)
    ic = i.clamp(max=keys.numel() - 1)
    return ic, (i < keys.numel()) & (keys[ic] == q)


def _ng_prefix_weights(ids, net_logp, network_mass, observed_memory, *, eos=1, bos=0):
    """Causal memory odds from Baciyelmo (#253, fj-blanco), reset also at EOS.

    For each odds multiplier r, normalize c * P_net + r * A, where A is
    the sparse count mass and c = 1 - sum(A). At position t the evidence
    includes only the tokens already visible in ids[:, :t+1]. The six
    scalar alternatives share one neural forward and one set of tables.
    """
    c = network_mass.double().clamp(0, 1).unsqueeze(-1)
    odds = c.new_tensor([0, 1, 2, 4, 8, 16])
    log_prior = c.new_tensor([0.1, 0.5, 0.1, 0.1, 0.1, 0.1]).log()
    den = (c + (1 - c) * odds).clamp_min(1e-100)
    a = torch.where(odds == 0, 1.0, c / den)
    b = odds / den

    # Evidence for ids[t] is its probability under the prediction at t-1.
    seen = ids[:, 1:]
    pn = net_logp[:, :-1].gather(-1, seen.unsqueeze(-1)).double().exp()
    likelihood = a[:, :-1] * pn + b[:, :-1] * observed_memory.double().unsqueeze(-1)
    ll = likelihood.clamp_min(1e-100).log()
    rel = (ll - ll[..., 1:2]) * ((seen != bos) & (seen != eos)).unsqueeze(-1)
    history = F.pad(rel.cumsum(1), (0, 0, 1, 0))
    pos = torch.arange(ids.size(1), device=ids.device)
    reset = torch.where(ids == eos, pos, 0).cummax(dim=1).values
    history = history - history.gather(1, reset.unsqueeze(-1).expand_as(history))
    weights = (history + log_prior).softmax(-1)
    return (weights * a).sum(-1).float(), (weights * b).sum(-1).float()


def _build_log_dist_buckets(max_len: int, num_buckets: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.long)
    dist = (pos[:, None] - pos[None, :]).clamp_min(0)
    exact = min(8, num_buckets)
    if num_buckets <= exact:
        return dist.clamp(max=num_buckets - 1)
    log_buckets = num_buckets - exact
    max_d = max(exact + 1, max_len - 1)
    ratio = torch.log(dist.clamp_min(exact).float() / float(exact)) / math.log(float(max_d) / float(exact))
    bucket_far = exact + (ratio * (log_buckets - 1)).long()
    return torch.where(dist < exact, dist, bucket_far.clamp(max=num_buckets - 1))


# ---------------------------------------------------------------------------
# Full Model: MegaFusionForCausalLM
# ---------------------------------------------------------------------------

class MegaFusionForCausalLM(PreTrainedModel):
    config_class = MegaFusionConfig
    _supports_sdpa = True

    def __init__(self, config: MegaFusionConfig):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d))

        # MorphEmbed + MoS-Morph
        self.morph_emb = nn.Embedding(c.morph_vocab_size, c.morph_dim)
        self.morph_to_emb = nn.Linear(c.morph_dim, d, bias=False)
        self.morph_to_head = nn.Linear(c.morph_dim, d, bias=False)
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        self.mos_q = nn.Linear(d, c.mos_rank, bias=False)
        self.mos_base = nn.Parameter(torch.zeros(c.vocab_size, c.mos_rank))
        self.mos_gate = nn.Linear(d, 2, bias=True)

        self.register_buffer("morph_indices", torch.zeros(c.morph_nnz, dtype=torch.long), persistent=True)
        self.register_buffer("morph_offsets", torch.zeros(c.vocab_size + 1, dtype=torch.long), persistent=True)
        self.register_buffer("morph_tok_ids", torch.zeros(c.morph_nnz, dtype=torch.long), persistent=True)
        self.register_buffer("morph_inv_cnt", torch.ones(c.vocab_size, 1, dtype=torch.float32), persistent=True)

        # Optional static Value Embeddings
        if c.value_embeds > 0:
            kv_dim = c.num_kv_heads * c.head_dim
            self.value_emb_tables = nn.ModuleList(nn.Embedding(c.vocab_size, kv_dim) for _ in range(c.value_embeds))
        else:
            self.value_emb_tables = None

        # Network-wide CRT Double-Prime Bigram-MoME shared banks (PR #227)
        self.bigram_primes: tuple[int, int] | None = None
        if c.use_bigram_mome and c.bigram_layers:
            p1, p2 = _dual_primes(c.bigram_buckets, c.vocab_size)
            self.bigram_primes = (p1, p2)
            slots = c.bigram_slots + int(c.use_mome_shared_slot)
            self.bigram_memory = _make_mome_bank(p1 + 1, slots, c.head_dim, d, c.mome_memory_init)
            self.second_memory = _make_mome_bank(p2 + 1, slots, c.head_dim, d, c.mome_memory_init)
        else:
            self.bigram_memory = None
            self.second_memory = None

        # Backbone layers
        self.layers = nn.ModuleList(MegaFusionBlock(c, i) for i in range(c.num_hidden_layers))
        half_l = c.num_hidden_layers // 2
        self.unet_scales = nn.Parameter(torch.zeros(half_l, d))
        if c.use_latent_attnres:
            key_dim = c.moe_latent_dim if c.moe_mode == "latent_pp" else c.attnres_key_dim
            self.attnres_q = nn.Parameter(torch.zeros(half_l, half_l, key_dim))
        else:
            self.attnres_q = None
        self.readout_scales = nn.Parameter(torch.zeros(len(c.readout_layers)))
        self.backout_scale = nn.Parameter(torch.zeros(()))

        # lex_v6 (10 coprime tables) + PLE + mid-inject
        self.lex_mods = _top_primes_below(c.lex_buckets, c.lex_tables)
        self.lex_embs = nn.ModuleList(nn.Embedding(m, c.lex_dim) for m in self.lex_mods)
        lex_cat_d = c.lex_tables * c.lex_dim
        self.lex_proj = nn.Linear(lex_cat_d, d, bias=False)
        self.lex_gates = nn.Linear(d, c.lex_tables, bias=False)
        if c.lex_mid_inject:
            self.lex_mid_proj = nn.Linear(lex_cat_d, d, bias=False)
            self.lex_mid_gates = nn.Linear(d, c.lex_tables, bias=False)
        else:
            self.lex_mid_proj = None
            self.lex_mid_gates = None
        self.lex_ple_down = nn.Linear(lex_cat_d, c.lex_ple_rank, bias=False)
        self.lex_ple_gates = nn.ModuleList(
            nn.Linear(d, c.lex_ple_rank, bias=False) for _ in range(c.num_hidden_layers - 1)
        )
        self.lex_ple_ups = nn.ModuleList(
            nn.Linear(c.lex_ple_rank, d, bias=False) for _ in range(c.num_hidden_layers - 1)
        )
        self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("suffix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("prefix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("suffix4_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)

        # Independent 3-depth Engram modules
        self.engram_layer_map = {int(li): idx for idx, li in enumerate(c.engram_layers)}
        n_eng = len(c.engram_layers) + (1 if c.engram_post else 0)
        self.engrams = nn.ModuleList(
            EngramModule(d, c.engram_tables, c.engram_buckets, c.engram_dim, c.engram_signed, salt=i)
            for i in range(n_eng)
        )

        # 2-depth ROSA
        self.rosa_scale = nn.Parameter(torch.zeros(d))
        self.rosa_gate = nn.Linear(d, 1, bias=False)
        self.rosa_mid_scale = nn.Parameter(torch.zeros(d))
        self.rosa_mid_gate = nn.Linear(d, 1, bias=False)

        # CausalDeltaReadoutV2
        self.delta_readout = CausalDeltaReadoutV2(d, c.delta_dim, c.delta_heads, c.delta_write_gate)

        # KAN v4 readout spline (zero-init residual spline on generator input x_final only)
        self.kan_read_coeff = _init_spline7(d, zero=True) if c.use_kan_read else None

        # 4-head Multi-layer pointer
        assert c.pointer_heads == 4 and c.pointer_dim % 4 == 0
        self.ptr_heads = 4
        self.ptr_hd = c.pointer_dim // 4
        self.pointer = nn.Linear(d, 3 * c.pointer_dim, bias=False)
        self.pointer_mid = nn.Linear(d, 3 * (2 * self.ptr_hd), bias=False)
        self.ptr_log_temp = nn.Parameter(torch.zeros(4))
        self.ptr_dist_bias = nn.Parameter(torch.zeros(4, c.pointer_dist_buckets))
        self.ptr_freq_scale = nn.Parameter(torch.zeros(4))
        self.ptr_lex_bias_h = nn.Parameter(torch.zeros(4, 3))

        # 11-branch CopyAbstain router
        self.n_branches = 11
        self.n_suf_branches = 6
        self.suf_discount_raw = nn.Parameter(torch.full((4,), -1.0))
        self.suf516_skip_w = nn.Parameter(torch.tensor(0.0))
        init_dec = math.log(math.expm1(c.suffix_recency_decay))
        self.suf_recency = nn.Parameter(torch.full((self.n_suf_branches,), init_dec))
        self.n_stats = 16
        self.router_in = nn.Linear(d + self.n_stats + 10, 64, bias=True)
        self.router_out = nn.Linear(64, self.n_branches, bias=False)
        self.delta3_spline_coeff = nn.Parameter(torch.zeros(5, 6, dtype=torch.float32)) if c.use_delta3_spline else None

        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))

        # Optional Stage-2 Exact N-Gram Memory (PR #246; 0 params/buffers when ngram_cmax == 0)
        self.ng_orders = list(range(c.ngram_cmin, c.ngram_cmax + 1)) if c.ngram_cmax > 0 else []
        for o in self.ng_orders:
            n_ctx, n_par = c.ngram_sizes[str(o)]
            self.register_buffer(f"ng_ck{o}", torch.zeros(n_ctx, dtype=torch.int64), persistent=True)
            self.register_buffer(f"ng_cb{o}", torch.zeros(n_ctx, dtype=torch.int32), persistent=True)
            self.register_buffer(f"ng_cs{o}", torch.zeros(n_ctx, dtype=torch.int32), persistent=True)
            self.register_buffer(f"ng_pk{o}", torch.zeros(n_par, dtype=torch.int64), persistent=True)
            self.register_buffer(f"ng_pa{o}", torch.zeros(n_par, dtype=torch.int32), persistent=True)
        if self.ng_orders:
            nf = 3 * len(self.ng_orders) + 3
            self.ng_g1 = nn.Linear(nf, c.ngram_gate_hidden)
            self.ng_g2 = nn.Linear(c.ngram_gate_hidden, 1 + len(self.ng_orders))
            if c.ngram_gate_state:
                self.ng_gh = nn.Linear(d + self.n_branches, 1 + len(self.ng_orders), bias=False)
                nn.init.zeros_(self.ng_gh.weight)

        # Non-persistent buffers
        max_len = c.max_position_embeddings
        pos = torch.arange(max_len, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        self.register_buffer("tri", torch.ones(max_len, max_len, dtype=torch.bool).tril(), persistent=False)
        self.register_buffer("dist_buckets", _build_log_dist_buckets(max_len, c.pointer_dist_buckets), persistent=False)
        init_b = [0.0, -2.0, -2.0, -2.0, -2.0, -3.2, -2.6, -2.2, -1.8, -1.6, -2.4]
        self.register_buffer("router_bias_init", torch.tensor(init_b, dtype=torch.float32), persistent=False)
        self.reset_parameters()

    def load_tokenizer_tables(self, tables: dict[str, torch.Tensor]):
        device = self.canon_table.device
        self.canon_table.copy_(tables["canon_table"].to(device))
        self.suffix_table.copy_(tables["suffix_table"].to(device))
        self.prefix_table.copy_(tables["prefix_table"].to(device))
        self.suffix4_table.copy_(tables["suffix4_table"].to(device))
        m_idx = tables["morph_indices"].to(device)
        m_off = tables["morph_offsets"].to(device)
        assert m_idx.numel() == self.morph_indices.numel(), f"morph_nnz mismatch: {m_idx.numel()} vs {self.morph_indices.numel()}"
        self.morph_indices.copy_(m_idx)
        self.morph_offsets.copy_(m_off)
        counts = (m_off[1:] - m_off[:-1]).clamp_min(1)
        tok_ids = torch.repeat_interleave(torch.arange(self.config.vocab_size, device=device, dtype=torch.long), counts)
        self.morph_tok_ids.copy_(tok_ids)
        self.morph_inv_cnt.copy_(1.0 / counts.float().unsqueeze(-1))

    def get_input_embeddings(self):
        return self.tokens

    def set_input_embeddings(self, value):
        self.tokens = value

    def get_output_embeddings(self):
        return self.head

    def reset_parameters(self):
        c = self.config
        res_std = 0.02 / math.sqrt(2 * c.num_hidden_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        nn.init.normal_(self.head.weight, 0.0, 0.007)
        nn.init.normal_(self.morph_emb.weight, 0.0, 0.01)
        nn.init.zeros_(self.morph_to_emb.weight)
        nn.init.zeros_(self.morph_to_head.weight)
        nn.init.normal_(self.mos_base, 0.0, 0.01)
        nn.init.zeros_(self.mos_gate.weight)
        with torch.no_grad():
            self.mos_gate.bias.copy_(torch.tensor([0.0, -2.0], device=self.mos_gate.bias.device, dtype=self.mos_gate.bias.dtype))
        nn.init.zeros_(self.router_out.weight)
        nn.init.zeros_(self.lag)
        nn.init.zeros_(self.lag2)
        for tbl in self.lex_embs:
            nn.init.normal_(tbl.weight, 0.0, 0.01)
        nn.init.zeros_(self.lex_gates.weight)
        if self.lex_mid_gates is not None:
            nn.init.zeros_(self.lex_mid_gates.weight)
            nn.init.normal_(self.lex_mid_proj.weight, 0.0, res_std)
        for gm, um in zip(self.lex_ple_gates, self.lex_ple_ups):
            nn.init.zeros_(gm.weight)
            nn.init.normal_(um.weight, 0.0, res_std)
        for eng in self.engrams:
            for tbl in eng.embs:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
            nn.init.normal_(eng.v_proj.weight, 0.0, res_std)
            nn.init.zeros_(eng.scale)
        nn.init.zeros_(self.rosa_scale)
        nn.init.zeros_(self.rosa_gate.weight)
        nn.init.zeros_(self.rosa_mid_scale)
        nn.init.zeros_(self.rosa_mid_gate.weight)
        nn.init.zeros_(self.delta_readout.o_proj.weight)
        nn.init.zeros_(self.delta_readout.gate_proj.weight)
        if self.delta_readout.write_proj is not None:
            nn.init.zeros_(self.delta_readout.write_proj.weight)
            nn.init.constant_(self.delta_readout.write_proj.bias, 2.0)
        nn.init.zeros_(self.ptr_dist_bias)
        nn.init.zeros_(self.ptr_freq_scale)
        nn.init.zeros_(self.ptr_log_temp)
        nn.init.zeros_(self.ptr_lex_bias_h)
        if c.logit_calib:
            nn.init.zeros_(self.calib_a)
            nn.init.zeros_(self.calib_b)
        if self.value_emb_tables is not None:
            for ve in self.value_emb_tables:
                nn.init.normal_(ve.weight, 0.0, 0.02)
        if self.attnres_q is not None:
            nn.init.zeros_(self.attnres_q)
        if self.kan_read_coeff is not None:
            nn.init.zeros_(self.kan_read_coeff)
        if self.delta3_spline_coeff is not None:
            nn.init.zeros_(self.delta3_spline_coeff)
        # Re-zero MoME routers & gates (after generic nn.Linear loop!)
        for layer in self.layers:
            if layer.is_dpc:
                layer.dpc._init_dpc_params()
                nn.init.normal_(layer.dpc.o_proj.weight, 0.0, res_std)
            else:
                nn.init.normal_(layer.proj.weight, 0.0, res_std)
                for reader in (layer.mome, layer.bigram, layer.second):
                    if reader is not None:
                        nn.init.zeros_(reader.router.weight)
                        nn.init.zeros_(reader.router.bias)
                        nn.init.zeros_(reader.value_gate.weight)
            nn.init.normal_(layer.shared_ffn.down.weight, 0.0, res_std)
            nn.init.zeros_(layer.shared_gate.weight)
            if layer.moe_mode == "latent_pp":
                r = layer.routed_dim
                s = layer.moe_subspaces
                downs = layer.latent_down_banks if s > 1 else [layer.latent_down]
                ups = layer.latent_up_banks if s > 1 else [layer.latent_up]
                for dn in downs:
                    nn.init.normal_(dn.weight, 0.0, (c.hidden_size // s) ** -0.5)
                if layer.moe_latent_up_norm:
                    for up in ups:
                        nn.init.normal_(up.weight, 0.0, res_std * (2.0 / math.sqrt(r)))
                    nn.init.normal_(layer.w_up, 0.0, r ** -0.5)
                    nn.init.normal_(layer.w_down, 0.0, c.moe_expert_dim ** -0.5)
                else:
                    for up in ups:
                        nn.init.normal_(up.weight, 0.0, res_std)
                    nn.init.normal_(layer.w_up, 0.0, 0.02)
                    nn.init.normal_(layer.w_down, 0.0, c.moe_expert_dim ** -0.5)
            else:
                nn.init.normal_(layer.w_up, 0.0, 0.02)
                nn.init.normal_(layer.w_down, 0.0, res_std)

    def collect_quantiles(self):
        for layer in self.layers:
            if layer._qb_pending:
                layer._qb_buf.extend(layer._qb_pending)
                layer._qb_pending.clear()

    @torch.no_grad()
    def discard_router_stats(self):
        """A dry run or overflowing step must not bias the next real update."""
        for layer in self.layers:
            layer._qb_pending.clear()
            layer._qb_buf.clear()
            if layer.moe_radial_gain:
                layer._rad_sum.zero_()
                layer._rad_count.zero_()

    @torch.no_grad()
    def update_router_state(self, bal_loads_acc: list[torch.Tensor] | None, gamma: float):
        """Update router biases (Quantile Balancing OR Wave-7 sign balancing) & radial gain EMA."""
        self.collect_quantiles()
        for li, layer in enumerate(self.layers):
            if layer.moe_radial_gain and self.training:
                count = layer._rad_count
                mean = layer._rad_sum / count.clamp_min(1.0)
                layer.rad_mu.lerp_(mean, (count > 0).to(mean.dtype) * 0.02)
                layer.rad_step.add_((count > 0).long())
                layer._rad_sum.zero_()
                count.zero_()
            if layer.moe_quantile_balance:
                if layer._qb_buf:
                    if gamma > 0.0:
                        target = layer._global_qb_target()
                        layer.router_bias.lerp_(target.to(layer.router_bias.dtype), min(1.0, 40.0 * gamma))
                    layer._qb_buf.clear()
            elif gamma > 0.0 and bal_loads_acc is not None:
                load = bal_loads_acc[li].float()
                expected = load.mean()
                layer.router_bias.add_(gamma * torch.sign(expected - load))

    def _compose_morph_matrix(self) -> torch.Tensor:
        if not self.training:
            return F.embedding_bag(
                self.morph_indices,
                self.morph_emb.weight,
                self.morph_offsets[:-1],
                mode="mean",
            )
        gathered = self.morph_emb(self.morph_indices)
        out = torch.zeros(
            (self.config.vocab_size, self.config.morph_dim),
            device=gathered.device,
            dtype=gathered.dtype,
        )
        out.index_add_(0, self.morph_tok_ids, gathered)
        return out * self.morph_inv_cnt.to(gathered.dtype)

    def _doubling_suffix_lengths(self, seq_ids: torch.Tensor, strict_prev: torch.Tensor, eos: int) -> torch.Tensor:
        t = seq_ids.size(1)
        length = (strict_prev & (seq_ids[:, :, None] == seq_ids[:, None, :]) & (seq_ids[:, :, None] != eos)).to(torch.int32)
        for span in (1, 2, 4, 8):
            if span < t:
                prev = F.pad(length[:, :-span, :-span], (span, 0, span, 0))
                length = torch.where(length == span, length + prev, length)
        return length

    def _rosa_layer0_inject(
        self,
        ids: torch.Tensor,
        x_emb: torch.Tensor,
        tok_mat: torch.Tensor,
        length: torch.Tensor,
        cont_toks: torch.Tensor,
    ) -> torch.Tensor:
        t = ids.size(1)
        with torch.no_grad():
            pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.int32)[None, None, :]
            stride = t + 2
            l_clamped = length.clamp(max=16)
            prio = torch.where(l_clamped >= 2, (l_clamped - 1) * stride + pos_idx, torch.zeros_like(l_clamped))
            best_val, best_j = prio.max(dim=-1)
            has_rosa_b = best_val > 0
            has_rosa = has_rosa_b.unsqueeze(-1).to(x_emb.dtype)
        pred_tok = torch.where(has_rosa_b, cont_toks.gather(-1, best_j.long()), ids)
        rosa_emb = rms_norm(F.embedding(pred_tok, tok_mat))
        gate = torch.sigmoid(self.rosa_gate(x_emb) - 1.5).to(x_emb.dtype)
        return x_emb + (self.rosa_scale.to(x_emb.dtype) * gate * has_rosa) * rosa_emb

    def _rosa_mid_canon_inject(self, h: torch.Tensor, length: torch.Tensor, clength: torch.Tensor) -> torch.Tensor:
        t = h.size(1)
        with torch.no_grad():
            pos_idx = torch.arange(1, t + 1, device=h.device, dtype=torch.int32)[None, None, :]
            stride = t + 2
            raw_ord = length.clamp(max=4)
            can_ord = clength.clamp(max=4)
            prio = torch.where(
                raw_ord >= 4,
                4 * stride + pos_idx,
                torch.where(
                    can_ord >= 4,
                    3 * stride + pos_idx,
                    torch.where(
                        raw_ord >= 3,
                        2 * stride + pos_idx,
                        torch.where(
                            can_ord >= 3,
                            stride + pos_idx,
                            torch.where(can_ord >= 2, pos_idx, torch.zeros_like(raw_ord)),
                        ),
                    ),
                ),
            )
            best_val, best_j = prio.max(dim=-1)
            has_mid = (best_val > 0).unsqueeze(-1).to(h.dtype)

        h_cont = F.pad(h[:, 1:, :], (0, 0, 0, 1))
        idx_exp = best_j.long().unsqueeze(-1).expand(-1, -1, h.size(-1))
        gathered = rms_norm(h_cont.gather(1, idx_exp))
        gate = torch.sigmoid(self.rosa_mid_gate(rms_norm(h)) - 2.0).to(h.dtype)
        return h + (self.rosa_mid_scale.to(h.dtype) * gate * has_mid) * gathered

    def _attnres_skip(self, keys: torch.Tensor, values: torch.Tensor, j: int, mirror: int) -> torch.Tensor:
        if keys.is_cuda:
            with torch.autocast("cuda", enabled=False):
                logits = torch.einsum("btsr,sr->bts", keys.float(), self.attnres_q[j].float())
                logits[..., mirror] += math.log(495.0 if j == 0 else 45.0)
                p = logits.softmax(-1)
        else:
            logits = torch.einsum("btsr,sr->bts", keys.float(), self.attnres_q[j].float())
            logits[..., mirror] += math.log(495.0 if j == 0 else 45.0)
            p = logits.softmax(-1)
        return torch.einsum("bts,btsd->btd", p.to(values.dtype), values)

    def _suffix_branches(
        self,
        ids: torch.Tensor,
        length: torch.Tensor,
        clength: torch.Tensor,
        strict_prev: torch.Tensor,
        allowed: torch.Tensor,
        eos: int,
    ):
        t = ids.size(1)
        m1 = length >= 1
        m2 = length >= 2
        m3 = length >= 3
        m4 = length >= 4
        m5 = length >= 5

        with torch.no_grad():
            same_prev = strict_prev & F.pad(allowed[:, :-1, :-1], (1, 0, 1, 0), value=False)
            same_prev2 = same_prev & F.pad(same_prev[:, :-1, :-1], (1, 0, 1, 0), value=False)
            m1_shift2 = F.pad(m1[:, :-2, :-2], (2, 0, 2, 0), value=False) if t > 2 else torch.zeros_like(m1)
            m_skip = m1 & m1_shift2 & same_prev2

        pos = torch.arange(t, device=ids.device, dtype=torch.float32)
        dist_norm = (pos[:, None] - pos[None, :]).clamp_min(0.0) / float(self.config.max_position_embeddings)
        decays = F.softplus(self.suf_recency.float())
        discounts = torch.sigmoid(self.suf_discount_raw.float())

        div_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor] = []
        raw_masks: list[torch.Tensor] = []

        for idx_k, (mk, mk1) in enumerate(((m1, m2), (m2, m3), (m3, m4), (m4, m5))):
            with torch.no_grad():
                ordinal = 1 + mk1.sum(dim=-1)
                first_j = F.pad(ordinal[:, 1:] == 1, (0, 1), value=False)
                ord_j = F.pad(ordinal[:, 1:], (0, 1), value=1).float()
                cnt_k = mk.float().sum(dim=-1)
                uniq_k = (mk & first_j[:, None, :]).float().sum(dim=-1)
                div_k = uniq_k / cnt_k.clamp_min(1.0)
                om1 = (ord_j - 1.0).clamp_min(1.0)
                inc_j = ord_j * torch.log(ord_j.clamp_min(1.0)) - (ord_j - 1.0) * torch.log(om1)
                sum_clogc = (mk.float() * inc_j[:, None, :]).sum(dim=-1)
                h_k = (torch.log(cnt_k.clamp_min(1.0)) - sum_clogc / cnt_k.clamp_min(1.0)).clamp_min(0.0)
                div_list.append(div_k)
                ent_list.append(h_k)
            raw_masks.append(mk.float() * (1.0 - discounts[idx_k] * first_j[:, None, :].float()))

        with torch.no_grad():
            dist_raw = (pos[:, None] - pos[None, :]).clamp_min(0.0)
            l_over = (length - 5).clamp(0, 11).float()
            w_long_base = torch.where(m5, torch.pow(2.5, l_over) / torch.sqrt(1.0 + dist_raw / 8.0), torch.zeros_like(l_over))
            skip_only = (m_skip & ~m3).float()
        w_skip = F.softplus(self.suf516_skip_w.float())
        raw_masks.append(w_long_base + w_skip * skip_only)

        with torch.no_grad():
            cm1 = clength >= 1
            cm2 = clength >= 2
            cm3 = clength >= 3
            cm4 = clength >= 4
            w_canon = cm1.float() + 7.0 * cm2.float() + 56.0 * cm3.float() + 448.0 * cm4.float()
        raw_masks.append(w_canon)

        w_list: list[torch.Tensor] = []
        has_list: list[torch.Tensor] = []
        conf_list: list[torch.Tensor] = []
        for idx_k, wk in enumerate(raw_masks):
            wk = wk * torch.exp(-decays[idx_k] * dist_norm)
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk))
            w_list.append(wk)
            has_list.append(has_k)
            conf_list.append(wk.max(dim=-1).values.detach())

        with torch.no_grad():
            c1 = torch.log1p(m1.float().sum(dim=-1))
            c2 = torch.log1p(m2.float().sum(dim=-1))
            c3 = torch.log1p(m3.float().sum(dim=-1))
            c4 = torch.log1p(m4.float().sum(dim=-1))
            c5_16 = torch.log1p((m5 | m_skip).float().sum(dim=-1))
            max_len_feat = length.max(dim=-1).values.float() / 16.0
            c_canon = torch.log1p(cm1.float().sum(dim=-1))
            max_can = clength.max(dim=-1).values.clamp(max=4).float() / 4.0
            stats = torch.stack(
                [c1, c2, c3, c4, c5_16, max_len_feat, c_canon, max_can] + div_list + ent_list,
                dim=-1,
            )  # [B, T, 16]
            count_6 = torch.stack([c1, c2, c3, c4, c5_16, c_canon], dim=-1)  # [B, T, 6]
        return w_list, has_list, stats, conf_list, count_6

    def distributions(
        self,
        ids: torch.Tensor,
        aux: bool = False,
        router_row_weights: torch.Tensor | None = None,
        lex_drop: torch.Tensor | float = 0.0,
        engram_drop: torch.Tensor | float = 0.0,
        resid_drop: torch.Tensor | float = 0.0,
        routed_drop: torch.Tensor | float = 0.0,
        mome_drop: torch.Tensor | float = 0.0,
        use_grouped_mm: bool = True,
        rep_row_mask: torch.Tensor | None = None,
        grad_checkpoint: bool = False,
    ):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id
        tok_bal_w = (
            router_row_weights.float().unsqueeze(1).expand(b, t).reshape(-1)
            if (
                router_row_weights is not None
                and self.training
                and (c.moe_weighted_balance or (c.moe_quantile_balance and c.moe_qb_lang_lambda > 0.0))
            )
            else None
        )

        doc = (ids == eos).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]) & self.tri[:t, :t]
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)

        morph_m = self._compose_morph_matrix()
        tok_mat = self.tokens.weight + self.morph_to_emb(morph_m)
        x = rms_norm(F.embedding(ids, tok_mat))
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1)

        # lex_v6 (10 tables) + PLE + mid-inject
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        cid = self.canon_table[ids]
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        cprev3 = F.pad(cprev2[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
        )
        prev3 = F.pad(prev2[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
        )
        cprev4 = F.pad(cprev3[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos) | (prev2 == eos) | (prev3 == eos), eos
        )
        suf3_id = self.suffix_table[ids]
        pref3_id = self.prefix_table[ids]
        suf4_id = self.suffix4_table[ids]
        suf4_prev1 = F.pad(suf4_id[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        mods = self.lex_mods
        all_idxs = [
            (prev1 * 40503 + ids) % mods[0],
            (cid * 32771 + cprev1) % mods[1],
            (cprev2 * 68917 + cprev1 * 31337 + cid) % mods[2],
            (cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[3],
            (cprev2 * 92821 + cid) % mods[4],
            (cprev1 * 65599 + suf3_id) % mods[5],
            (prev2 * 104729 + prev1 * 40503 + ids) % mods[6],
            (cprev1 * 92821 + pref3_id * 31337 + suf3_id) % mods[7],
            (cprev4 * 262139 + cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[8],
            (suf4_prev1 * 65599 + suf4_id) % mods[9],
        ]
        lex_parts = [apply_dyn_dropout(rms_norm(tbl(ix)), lex_drop, self.training) for tbl, ix in zip(self.lex_embs, all_idxs)]
        g_lex = torch.sigmoid(self.lex_gates(x) - 1.5)
        gated_lex = [p_k * g_lex[..., k : k + 1] for k, p_k in enumerate(lex_parts)]
        x = x + self.lex_proj(torch.cat(gated_lex, dim=-1))
        u_ple = rms_norm(self.lex_ple_down(torch.cat(lex_parts, dim=-1)))

        # Precompute shared CRT Bigram-MoME keys once per batch
        bigram_tables = None
        if self.bigram_memory is not None and self.second_memory is not None and self.bigram_primes is not None:
            k1, k2 = _dual_bigram_hash(ids, eos, c.vocab_size, self.bigram_primes)
            bigram_tables = [(k1, self.bigram_memory), (k2, self.second_memory)]

        length = self._doubling_suffix_lengths(ids, strict_prev, eos)
        clength = self._doubling_suffix_lengths(cid, strict_prev, eos)

        x = self._rosa_layer0_inject(ids, x, tok_mat, length, cont_toks)
        start = x
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        cos = self.cos[:, :, :t].to(x.dtype)
        sin = self.sin[:, :, :t].to(x.dtype)

        ve_vecs = [ve(ids) for ve in self.value_emb_tables] if self.value_emb_tables is not None else None

        h = x
        v0 = None
        balance = x.new_zeros((), dtype=torch.float32)
        bal_loads: list[torch.Tensor] = []
        half_l = c.num_hidden_layers // 2
        enc_skips: list[torch.Tensor] = []
        enc_keys: list[torch.Tensor] = []
        stacked_keys: torch.Tensor | None = None
        stacked_vals: torch.Tensor | None = None
        readout_states: dict[int, torch.Tensor] = {}
        backout_h: torch.Tensor | None = None
        x_mid: torch.Tensor | None = None

        for idx_l, layer in enumerate(self.layers):
            if idx_l >= 1:
                g_ple = torch.sigmoid(self.lex_ple_gates[idx_l - 1](rms_norm(h)) - 2.0)
                h = h + self.lex_ple_ups[idx_l - 1](u_ple * g_ple)
            if self.lex_mid_proj is not None and idx_l == half_l:
                g_mid = torch.sigmoid(self.lex_mid_gates(rms_norm(h)) - 2.0)
                h = h + self.lex_mid_proj(torch.cat([p_k * g_mid[..., k : k + 1] for k, p_k in enumerate(lex_parts)], dim=-1))
            if idx_l == half_l:
                h = self._rosa_mid_canon_inject(h, length, clength)
                x_mid = rms_norm(h)
            if idx_l >= c.num_hidden_layers - half_l:
                skip_idx = c.num_hidden_layers - 1 - idx_l
                if self.attnres_q is None:
                    skip = enc_skips[skip_idx]
                else:
                    j = half_l - 1 - skip_idx
                    if stacked_keys is None:
                        stacked_keys = torch.stack(enc_keys, dim=2)
                        stacked_vals = torch.stack(enc_skips, dim=2)
                    skip = self._attnres_skip(stacked_keys, stacked_vals, j, skip_idx)
                h = h + self.unet_scales[skip_idx].to(h.dtype) * skip

            ve_in = None
            if ve_vecs is not None:
                if idx_l < c.value_embeds:
                    ve_in = ve_vecs[idx_l]
                elif idx_l >= c.num_hidden_layers - c.value_embeds:
                    ve_in = ve_vecs[c.num_hidden_layers - 1 - idx_l]

            if grad_checkpoint and self.training and torch.is_grad_enabled():
                # Reentrant checkpointing runs the first pass under no_grad.
                # Only the replay records quantiles and radial statistics.
                h, v0, bl, b_load, key = checkpoint(
                    layer,
                    h,
                    start,
                    ids,
                    cos,
                    sin,
                    v0,
                    ve_in,
                    bigram_tables,
                    attn_mask,
                    doc,
                    tok_bal_w,
                    resid_drop,
                    routed_drop,
                    mome_drop,
                    use_grouped_mm,
                    rep_row_mask,
                    use_reentrant=True,
                    preserve_rng_state=ids.device.type != "meta",
                )
            else:
                h, v0, bl, b_load, key = layer(
                    h,
                    start,
                    ids,
                    cos,
                    sin,
                    v0,
                    ve_in,
                    bigram_tables,
                    attn_mask,
                    doc,
                    tok_bal_w,
                    resid_drop,
                    routed_drop,
                    mome_drop,
                    use_grouped_mm,
                    rep_row_mask=rep_row_mask,
                )
            balance = balance + bl
            bal_loads.append(b_load)

            if idx_l in self.engram_layer_map:
                h = self.engrams[self.engram_layer_map[idx_l]](h, ids, cid, doc, eos, drop_p=engram_drop)
            if idx_l < half_l:
                enc_skips.append(h)
                if self.attnres_q is not None:
                    assert key is not None
                    enc_keys.append(key)
            if idx_l in c.readout_layers:
                readout_states[idx_l] = h
            if idx_l == c.backout_layer:
                backout_h = h

        if c.engram_post:
            h = self.engrams[-1](h, ids, cid, doc, eos, drop_p=engram_drop)

        for ri, rl in enumerate(c.readout_layers):
            h = h + self.readout_scales[ri].to(h.dtype) * rms_norm(readout_states[rl])
        if backout_h is not None:
            h = h - self.backout_scale.to(h.dtype) * backout_h

        next_ids_pad = F.pad(ids[:, 1:], (0, 1), value=eos)
        next_emb = rms_norm(F.embedding(next_ids_pad, tok_mat))
        h = self.delta_readout(h, ids, next_emb, strict_prev, eos)
        x_final = rms_norm(h)

        # KAN v4 generator-only readout spline (pointer, MoS gate & delta reader stay on clean x_final)
        if self.kan_read_coeff is not None:
            x_gen = x_final + apply_spline_kan7(x_final.clamp(-5.0, 5.0), self.kan_read_coeff)
        else:
            x_gen = x_final

        # 4-head Multi-layer Pointer
        pq, pbefore, pcurr = self.pointer(x_final).chunk(3, -1)
        non_eos = (ids != eos).unsqueeze(-1).to(pcurr.dtype)
        pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * non_eos
        pq_h = pq.view(b, t, 4, self.ptr_hd).transpose(1, 2)
        pk_h = pkey.view(b, t, 4, self.ptr_hd).transpose(1, 2)

        pq_m, pb_m, pc_m = self.pointer_mid(x_mid).chunk(3, -1)
        pk_m = pc_m + F.pad(pb_m[:, :-1], (0, 0, 1, 0)) * non_eos
        pq_mh = pq_m.view(b, t, 2, self.ptr_hd).transpose(1, 2)
        pk_mh = pk_m.view(b, t, 2, self.ptr_hd).transpose(1, 2)
        pq_h = torch.cat((pq_h[:, 0:1], pq_mh[:, 0:1], pq_h[:, 2:3], pq_h[:, 3:4]), dim=1)
        pk_h = torch.cat((pk_h[:, 0:1], pk_mh[:, 0:1], pk_mh[:, 1:2], pk_h[:, 3:4]), dim=1)

        temps = (c.pointer_scale / math.sqrt(self.ptr_hd)) * torch.exp(self.ptr_log_temp.float().clamp(-2.0, 2.0))
        scores_h = (rms_norm(pq_h) @ rms_norm(pk_h).mT).float() * temps[None, :, None, None]
        scores_h = scores_h + self.ptr_dist_bias[:, self.dist_buckets[:t, :t]].float().unsqueeze(0)

        same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed
        tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())
        scores_h = scores_h + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]

        m1 = length >= 1
        m2 = length >= 2
        m3 = length >= 3
        m1_s = F.pad(m1[:, :, :-1], (1, 0), value=False) & allowed
        m2_s = F.pad(m2[:, :, :-1], (1, 0), value=False) & allowed
        m3_s = F.pad(m3[:, :, :-1], (1, 0), value=False) & allowed
        lb = self.ptr_lex_bias_h.float()
        bonus_copy = (
            lb[:3, 0][None, :, None, None] * m1_s[:, None].float()
            + lb[:3, 1][None, :, None, None] * m2_s[:, None].float()
            + lb[:3, 2][None, :, None, None] * m3_s[:, None].float()
        )
        bonus_ind = (
            lb[3:4, 0][None, :, None, None] * m1[:, None].float()
            + lb[3:4, 1][None, :, None, None] * m2[:, None].float()
            + lb[3:4, 2][None, :, None, None] * m3[:, None].float()
        )
        scores_h = scores_h + torch.cat((bonus_copy, bonus_ind), dim=1)

        ind_valid = strict_prev & (next_ids_pad != eos)[:, None, :]
        mask_4h = torch.cat((allowed.unsqueeze(1).expand(-1, 3, -1, -1), ind_valid.unsqueeze(1)), dim=1)
        scores_h = scores_h.masked_fill(~mask_4h, float("-inf"))
        null_col = torch.zeros((b, 4, t, 1), device=ids.device, dtype=torch.float32)
        full_ptr = torch.cat((scores_h, null_col), dim=-1).softmax(dim=-1)
        ptr_w = full_ptr[..., :-1]
        ptr_null = full_ptr[..., -1]

        suf_w_list, suf_has_list, suf_stats, suf_confs, suf_count_6 = self._suffix_branches(
            ids, length, clength, strict_prev, allowed, eos
        )

        ptr_confs = [ptr_w[:, hi].max(dim=-1).values.detach() for hi in range(4)]
        router_feats = torch.cat(
            [x_final.float(), suf_stats.float(), torch.stack(ptr_confs + suf_confs, dim=-1).float()],
            dim=-1,
        )
        r_logits = self.router_out(F.silu(self.router_in(router_feats.to(self.router_in.weight.dtype)))).float()
        r_logits = r_logits + self.router_bias_init
        if self.delta3_spline_coeff is not None:
            r_logits = r_logits.clone()
            r_logits[..., 5:] = r_logits[..., 5:] + apply_delta3_spline(suf_count_6, self.delta3_spline_coeff)

        no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)
        ind_has = ind_valid.any(dim=-1)
        branch_mask = torch.stack(
            [no_mask, no_mask, no_mask, no_mask, ~ind_has] + [~hk for hk in suf_has_list],
            dim=-1,
        )
        r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
        mix_probs = r_logits.softmax(dim=-1)

        w_lm = self.head.weight + self.morph_to_head(morph_m)
        w_mos = self.mos_base + morph_m
        mos_pi = self.mos_gate(x_final).float().softmax(dim=-1)
        mos_h = self.mos_q(x_final)

        out_pkg = (x_gen, x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs)
        if aux:
            return out_pkg, balance / float(c.num_hidden_layers), bal_loads
        return out_pkg

    def _compute_gen_logprobs_chunk(
        self,
        x_c: torch.Tensor,
        w_lm: torch.Tensor,
        mos_h_c: torch.Tensor,
        w_mos: torch.Tensor,
        mos_pi_c: torch.Tensor,
    ):
        logits_1 = F.linear(x_c, w_lm).float()
        if self.config.logit_calib:
            logits_1 = logits_1 + F.logsigmoid(self.calib_a * logits_1 + self.calib_b)
        log_z1 = logits_1.logsumexp(dim=-1)
        logits_2 = F.linear(mos_h_c, w_mos).float()
        log_z2 = logits_2.logsumexp(dim=-1)
        return logits_1, log_z1, logits_2, log_z2

    def objective(
        self,
        ids: torch.Tensor,
        y: torch.Tensor,
        row_weights: torch.Tensor | None = None,
        global_rw_norm: bool = True,
        z_loss_scale: float | torch.Tensor = 1.0,
        router_row_weights: torch.Tensor | None = None,
        lex_drop: torch.Tensor | float = 0.0,
        engram_drop: torch.Tensor | float = 0.0,
        resid_drop: torch.Tensor | float = 0.0,
        routed_drop: torch.Tensor | float = 0.0,
        mome_drop: torch.Tensor | float = 0.0,
        use_grouped_mm: bool = True,
        rep_row_mask: torch.Tensor | None = None,
        grad_checkpoint: bool = False,
    ):
        out_pkg, balance, bal_loads = self.distributions(
            ids,
            aux=True,
            router_row_weights=router_row_weights,
            lex_drop=lex_drop,
            engram_drop=engram_drop,
            resid_drop=resid_drop,
            routed_drop=routed_drop,
            mome_drop=mome_drop,
            use_grouped_mm=use_grouped_mm,
            rep_row_mask=rep_row_mask,
            grad_checkpoint=grad_checkpoint,
        )
        x_gen, _x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg

        id_eq = ids[:, None, :] == y[:, :, None]
        cont_eq = cont_toks[:, None, :] == y[:, :, None]

        w_gen = mix_probs[..., 0]
        p_non_gen = torch.zeros_like(w_gen)
        for hi in range(4):
            w_h = mix_probs[..., 1 + hi]
            w_gen = w_gen + w_h * ptr_null[:, hi]
            eq_m = id_eq if hi < 3 else cont_eq
            p_non_gen = p_non_gen + w_h * (ptr_w[:, hi] * eq_m).sum(dim=-1)
        for idx_k, wk in enumerate(suf_w_list):
            p_non_gen = p_non_gen + mix_probs[..., 5 + idx_k] * (wk * cont_eq).sum(dim=-1)

        b, t, d = x_gen.shape
        n_pos = b * t
        n_chunks = max(1, min(self.config.loss_chunks, n_pos))
        x_flat = x_gen.reshape(n_pos, d)
        mh_flat = mos_h.reshape(n_pos, -1)
        pi_flat = mos_pi.reshape(n_pos, 2)
        y_flat = y.reshape(n_pos)
        wg_flat = w_gen.reshape(n_pos)
        png_flat = p_non_gen.reshape(n_pos)

        nll_chunks: list[torch.Tensor] = []
        z_loss_sum = x_gen.new_zeros((), dtype=torch.float32)
        chunk_sz = (n_pos + n_chunks - 1) // n_chunks
        for s0 in range(0, n_pos, chunk_sz):
            s1 = min(n_pos, s0 + chunk_sz)
            l1, lz1, l2, lz2 = self._compute_gen_logprobs_chunk(
                x_flat[s0:s1], w_lm, mh_flat[s0:s1], w_mos, pi_flat[s0:s1]
            )
            yc = y_flat[s0:s1].unsqueeze(-1)
            lp1 = l1.gather(-1, yc).squeeze(-1) - lz1
            lp2 = l2.gather(-1, yc).squeeze(-1) - lz2
            log_pi1 = pi_flat[s0:s1, 0].clamp_min(1e-30).log()
            log_pi2 = pi_flat[s0:s1, 1].clamp_min(1e-30).log()
            log_p_gen_tok = torch.logaddexp(log_pi1 + lp1, log_pi2 + lp2)
            log_p_gen_mix = wg_flat[s0:s1].clamp_min(1e-30).log() + log_p_gen_tok
            log_p_cpy = png_flat[s0:s1].clamp_min(1e-30).log()
            nll_chunks.append(-torch.logaddexp(log_p_gen_mix, log_p_cpy))
            z_loss_sum = z_loss_sum + lz1.square().sum()

        tok_nll = torch.cat(nll_chunks, dim=0).view(b, t)
        if row_weights is not None:
            rw = row_weights.float()
            if global_rw_norm:
                main_loss = (tok_nll.mean(dim=-1) * rw).mean()
            else:
                main_loss = (tok_nll.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = tok_nll.mean()

        loss = main_loss + self.config.moe_aux_weight * balance
        if self.config.z_loss_weight > 0.0:
            loss = loss + (self.config.z_loss_weight * z_loss_scale) * (z_loss_sum / float(n_pos))
        # Concatenate variable-length bal_loads into a single 1-D tensor for torch.compile cleanliness
        bal_cat = torch.cat(bal_loads, dim=0)
        return loss, tok_nll.detach(), bal_cat

    def split_bal_loads(self, bal_cat: torch.Tensor) -> list[torch.Tensor]:
        sizes = [layer.moe_experts for layer in self.layers]
        return list(bal_cat.split(sizes, dim=0))

    # --- Stage-2 Exact N-Gram Memory inference methods (PR #246) ---

    def ng_context(self, ids: torch.Tensor):
        t = ids.size(1)
        pos = torch.arange(t, device=ids.device)
        starts = torch.where(ids == self.config.eos_token_id, pos, 0).cummax(1).values
        res = []
        for o in self.ng_orders:
            h = _ng_hash_ctx(ids, o)
            ic, f = _ng_find(getattr(self, f"ng_ck{o}"), h)
            f = f & (pos - starts >= o - 1)
            if not getattr(self, f"ng_ck{o}").numel():
                res.append((h, f, torch.ones_like(h, dtype=torch.float32), torch.zeros_like(h, dtype=torch.float32)))
                continue
            B = torch.where(f, getattr(self, f"ng_cb{o}")[ic], 0).float()
            S = torch.where(f, getattr(self, f"ng_cs{o}")[ic], 0).float()
            f = f & (S > 0)
            res.append((h, f, B.clamp_min(1.0), torch.minimum(S, B)))
        return res

    def ng_target(self, ctxs, y: torch.Tensor) -> torch.Tensor:
        out = []
        for o, (h, f, B, _S) in zip(self.ng_orders, ctxs):
            if not getattr(self, f"ng_pk{o}").numel():
                out.append(torch.zeros_like(B))
                continue
            q = h | (y.to(torch.int64) & _NG_LOW)
            ip, fp = _ng_find(getattr(self, f"ng_pk{o}"), q)
            pa = torch.where(f & fp, getattr(self, f"ng_pa{o}")[ip], 0).float()
            out.append(pa / B)
        return torch.stack(out, dim=-1)

    def ng_weights(self, ctxs, ent: torch.Tensor, lmax: torch.Tensor, hs: torch.Tensor | None = None) -> torch.Tensor:
        t = ent.size(-1)
        pos = torch.log1p(torch.arange(t, device=ent.device, dtype=torch.float32))[None].expand_as(ent)
        fs, masks = [ent, lmax, pos], []
        for _h, f, B, S in ctxs:
            ff = f.float()
            fs += [ff, ff * torch.log1p(B), ff * S / B]
            masks.append(f)
        x = torch.stack(fs, dim=-1)
        lg = self.ng_g2(F.gelu(self.ng_g1(x.to(self.ng_g1.weight.dtype)))).float()
        if hs is not None and hasattr(self, "ng_gh"):
            lg = lg + self.ng_gh(hs.to(self.ng_gh.weight.dtype)).float()
        m = torch.stack([torch.ones_like(masks[0])] + masks, dim=-1)
        return lg.masked_fill(~m, float("-inf")).softmax(dim=-1)

    def _ngram_mix(self, ids: torch.Tensor, logp: torch.Tensor, hs: torch.Tensor | None = None) -> torch.Tensor:
        b, t, v_size = logp.shape
        p = logp.exp()
        ctxs = self.ng_context(ids)
        ent = -(p * logp).sum(-1)
        lmax = logp.amax(-1)
        w = self.ng_weights(ctxs, ent, lmax, hs)
        coef = w[..., 0]
        for i, (_h, _f, B, S) in enumerate(ctxs):
            coef = coef + w[..., 1 + i] * (1.0 - S / B)
        # Look up only the already-observed coordinates for the update.
        prefix_ctx = [tuple(x[:, :-1] for x in ctx) for ctx in ctxs]
        observed = (w[:, :-1, 1:] * self.ng_target(prefix_ctx, ids[:, 1:])).sum(-1)
        net_scale, count_scale = _ng_prefix_weights(
            ids, logp, coef, observed, eos=self.config.eos_token_id, bos=self.config.bos_token_id
        )
        out = p * net_scale[..., None]
        flat = out.view(b * t, v_size)
        for i, (o, (h, f, B, _S)) in enumerate(zip(self.ng_orders, ctxs)):
            pk, pa = getattr(self, f"ng_pk{o}"), getattr(self, f"ng_pa{o}")
            lo = torch.searchsorted(pk, h)
            hi = torch.searchsorted(pk, h | _NG_LOW, right=True)
            n = torch.where(f, hi - lo, 0).flatten()
            tot = int(n.sum())
            if tot == 0:
                continue
            rows = torch.repeat_interleave(torch.arange(b * t, device=ids.device), n)
            start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
            idx = lo.flatten()[rows] + (torch.arange(tot, device=ids.device) - start)
            tok = pk[idx] & _NG_LOW
            val = pa[idx].float() * (count_scale * w[..., 1 + i] / B).flatten()[rows]
            flat.index_put_((rows, tok), val, accumulate=True)
        return out.clamp_min(1e-30).log()

    def forward_with_state(self, input_ids: torch.Tensor):
        """Deterministic FP32 eval forward returning (logprobs, x_final, mix_probs)."""
        out_pkg = self.distributions(input_ids, aux=False, use_grouped_mm=False)
        x_gen, x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg
        t = input_ids.size(1)

        l1, _, l2, _ = self._compute_gen_logprobs_chunk(x_gen, w_lm, mos_h, w_mos, mos_pi)
        p_gen_vocab = mos_pi[..., 0:1] * l1.softmax(dim=-1) + mos_pi[..., 1:2] * l2.softmax(dim=-1)

        w_gen = mix_probs[..., 0:1]
        cpy_total = None
        for hi in range(3):
            w_h = mix_probs[..., 1 + hi : 2 + hi]
            w_gen = w_gen + w_h * ptr_null[:, hi].unsqueeze(-1)
            term = w_h * ptr_w[:, hi]
            cpy_total = term if cpy_total is None else (cpy_total + term)

        w_ind = mix_probs[..., 4:5]
        w_gen = w_gen + w_ind * ptr_null[:, 3].unsqueeze(-1)
        cont_w_total = w_ind * ptr_w[:, 3]
        for idx_k, wk in enumerate(suf_w_list):
            cont_w_total = cont_w_total + mix_probs[..., 5 + idx_k : 6 + idx_k] * wk

        probs = w_gen * p_gen_vocab
        probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_total)
        probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), cont_w_total)

        logprobs = probs.clamp_min(1e-30).log()
        logprobs = logprobs - logprobs.logsumexp(dim=-1, keepdim=True)
        return logprobs, x_final, mix_probs

    def _predict(self, input_ids: torch.Tensor) -> torch.Tensor:
        logprobs, x_final, mix_probs = self.forward_with_state(input_ids)
        if self.ng_orders:
            hs = (
                torch.cat([rms_norm(x_final.float()), mix_probs.float()], dim=-1)
                if hasattr(self, "ng_gh")
                else None
            )
            logprobs = self._ngram_mix(input_ids, logprobs.float(), hs)
            logprobs = logprobs - logprobs.logsumexp(dim=-1, keepdim=True)
        return logprobs

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        length = input_ids.size(1)
        window = self.config.max_position_embeddings
        if not 0 < length <= window:
            raise ValueError(f"Expected 1..{window} input tokens, got {length}")
        if self.training:
            logprobs = self._predict(input_ids)
        else:
            # Keep GEMM/reduction shapes fixed, including for a short last
            # window. Otherwise FP32 roundoff can affect close top-k ties.
            rows = []
            for row in input_ids.split(1):
                if length < window:
                    row = F.pad(row, (0, window - length), value=self.config.eos_token_id)
                rows.append(self._predict(row.contiguous())[:, :length])
            logprobs = rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)
        loss = None
        if labels is not None:
            loss = F.nll_loss(
                logprobs[:, :-1].reshape(-1, logprobs.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutput(loss=loss, logits=logprobs)


MegaFusionConfig.register_for_auto_class()
MegaFusionForCausalLM.register_for_auto_class("AutoModelForCausalLM")


# ---------------------------------------------------------------------------
# Curated Minigolfo Presets (all audited <= 3.00e17 WITH Stage-2 reservation!)
# ---------------------------------------------------------------------------

PRESET_NAMES = (
    "sota_control",
    "megafusion_v1_ve_lite",
    "megafusion_v1",
    "megafusion_v1_latentpp",
    "megafusion_v1_taper_inv",
    "megafusion_v1_taper_dir",
    "megafusion_v1_dpc",
    "megafusion_v1_all",
)


def make_megafusion_config(
    name: str,
    morph_vocab_size: int = 21000,
    morph_nnz: int = 285000,
) -> MegaFusionConfig:
    """Build one of the audited Mega-Fusion Minigolfo presets."""
    name = name.lower()
    base: dict[str, Any] = dict(
        hidden_size=512,
        num_hidden_layers=18,
        attn_dim=384,
        head_dim=64,
        num_kv_heads=2,
        moe_experts=128,
        moe_topk=6,
        moe_expert_dim=160,
        moe_shared_dim=576,
        morph_vocab_size=morph_vocab_size,
        morph_nnz=morph_nnz,
    )

    if name == "sota_control":
        # Exact parity baseline with PR #211 / #248 / #251 (`alberti_v4_b_moe128g`)
        return MegaFusionConfig(**base, value_embeds=2)

    if name == "megafusion_v1_ve_lite":
        # Ultra-conservative #1 candidate: keeps static VE untouched, adds ONLY zero/tiny-cost
        # surgical upgrades (Memory Mosaics mid + Cross-SplineKAN + kan_read + delta3 + Latent-Key AttnRes + anti-ghost)
        # Paired with SOAP 2D + NS-5 3D experts + Stage-2 PR #246 memory.
        return MegaFusionConfig(
            **base,
            value_embeds=2,
            mosaic_layers=(3, 6, 9, 12, 15),
            mosaic_init=0.5,
            use_cross_spline_shared=True,
            cross_spline_init="relu2_zero",
            use_kan_read=True,
            use_delta3_spline=True,
            use_latent_attnres=True,
            attnres_key_dim=16,
            moe_ghost_mask=True,
        )

    if name == "megafusion_v1":
        # Flagship #1 contender: SOTA + MoME (1_2_12 odd + CRT Bigram-MoME 1_2_8 even + MoME-KV,
        # replacing static VE -> frees ~3.8M active params!) + KAN v4 (Cross-SplineKAN + kan_read + delta3)
        # + Memory Mosaics + Latent-Key AttnRes + anti-ghost mask + SOAP 2D + NS-5 experts + Stage-2 N-Gram memory.
        return MegaFusionConfig(
            **base,
            value_embeds=0,
            use_mome=True,
            mome_layers=tuple(range(1, 18, 2)),
            mome_slots=12,
            mome_topk=2,
            use_bigram_mome=True,
            bigram_layers=tuple(range(0, 18, 2)),
            bigram_buckets=131072,
            bigram_slots=8,
            bigram_topk=2,
            use_mome_shared_slot=True,
            use_mome_kv=True,
            mosaic_layers=(3, 6, 9, 12, 15),
            mosaic_init=0.5,
            use_cross_spline_shared=True,
            cross_spline_init="relu2_zero",
            use_kan_read=True,
            use_delta3_spline=True,
            use_latent_attnres=True,
            attnres_key_dim=64,
            moe_ghost_mask=True,
        )

    if name == "megafusion_v1_latentpp":
        # Full Dual-Subspace Stable LatentMoE++ (PR #236) + MoME + KAN v4 + Memory Mosaics:
        # S=2 subspaces, r=176 (write rank 352 = 68.75% of d=512), 256 experts (2x128) top-12 (2x6), m=192,
        # Double RMSNorm + Bounded Radial Gain + Global Exact Language-Weighted QB (lam=0.5) + D1 Latent-Key AttnRes.
        cfg_d = dict(base)
        cfg_d.update(
            moe_mode="latent_pp",
            moe_subspaces=2,
            moe_latent_dim=176,
            moe_experts=256,
            moe_topk=12,
            moe_expert_dim=192,
            moe_latent_norm=True,
            moe_latent_up_norm=True,
            moe_radial_gain=True,
            moe_quantile_balance=True,
            moe_qb_lang_lambda=0.5,
            moe_aux_weight=0.0,
            moe_ghost_mask=True,
            use_latent_attnres=True,
            value_embeds=0,
            use_mome=True,
            mome_layers=tuple(range(1, 18, 2)),
            mome_slots=12,
            mome_topk=2,
            use_bigram_mome=True,
            bigram_layers=tuple(range(0, 18, 2)),
            bigram_buckets=131072,
            bigram_slots=8,
            bigram_topk=2,
            use_mome_shared_slot=True,
            use_mome_kv=True,
            mosaic_layers=(3, 6, 9, 12, 15),
            mosaic_init=0.5,
            use_cross_spline_shared=True,
            cross_spline_init="relu2_zero",
            use_kan_read=True,
            use_delta3_spline=True,
        )
        return MegaFusionConfig(**cfg_d)

    if name == "megafusion_v1_taper_inv":
        # Exact iso-FLOP / iso-param / iso-NS5 inverse expert-count taper: [96]*6 + [128]*6 + [160]*6
        cfg = make_megafusion_config("megafusion_v1", morph_vocab_size=morph_vocab_size, morph_nnz=morph_nnz)
        cfg.moe_experts_per_layer = tuple([96] * 6 + [128] * 6 + [160] * 6)
        cfg.validate()
        return cfg

    if name == "megafusion_v1_taper_dir":
        # Direct mirror control for inverse taper ablation: [160]*6 + [128]*6 + [96]*6
        cfg = make_megafusion_config("megafusion_v1", morph_vocab_size=morph_vocab_size, morph_nnz=morph_nnz)
        cfg.moe_experts_per_layer = tuple([160] * 6 + [128] * 6 + [96] * 6)
        cfg.validate()
        return cfg

    if name == "megafusion_v1_dpc":
        # EOS-isolated DPCNetLite (DeltaProduct-R2 + AxisWrite) hybrid at layers (4, 13)
        cfg = make_megafusion_config("megafusion_v1", morph_vocab_size=morph_vocab_size, morph_nnz=morph_nnz)
        cfg.dpc_layers = (4, 13)
        cfg.mosaic_layers = (3, 6, 9, 12, 15)
        cfg.validate()
        return cfg

    if name == "megafusion_v1_all":
        # Full kitchen-sink unification of EVERY requested paradigm:
        # SOTA + SOAP 2D + NS-5 + MoME/CRT/KV + LatentMoE++ Dual-Subspace + Inverse Taper [192]*6+[256]*6+[320]*6
        # + Cross-SplineKAN + kan_read + delta3 + Memory Mosaics + EOS-isolated DPCNet (4, 13) + Stage-2 N-Gram Memory.
        cfg = make_megafusion_config("megafusion_v1_latentpp", morph_vocab_size=morph_vocab_size, morph_nnz=morph_nnz)
        cfg.moe_latent_dim = 160
        cfg.moe_experts_per_layer = tuple([192] * 6 + [256] * 6 + [320] * 6)
        cfg.dpc_layers = (4, 13)
        cfg.validate()
        return cfg

    raise ValueError(f"Unknown Mega-Fusion preset: {name!r}. Choose from {PRESET_NAMES}")
