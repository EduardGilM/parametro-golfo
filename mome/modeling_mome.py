"""Minigolfo GPT with routed value memories. No KV cache or external kernels."""

import hashlib
import shutil
from pathlib import Path
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel, PreTrainedTokenizerFast
from transformers.modeling_outputs import CausalLMOutput

from .configuration_mome import MoMEGolfoConfig

TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"


def layout(ids, attention_mask, eos, need_mask):
    """EOS is the prefix of the next document, including at a window boundary."""
    index = torch.arange(ids.size(1), device=ids.device)
    if attention_mask is not None and attention_mask.shape != ids.shape:
        raise ValueError("Expected attention_mask with the same shape as input_ids")
    valid = torch.ones_like(ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
    starts = valid & ids.eq(eos) if eos is not None else torch.zeros_like(valid)
    positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
    positions = positions - (positions * starts).cummax(-1).values
    allow = None
    if need_mask or attention_mask is not None or eos is not None:
        docs = starts.long().cumsum(-1)
        allow = (index[:, None] >= index[None, :]) & valid[:, None, :]
        allow = allow & (docs[:, :, None] == docs[:, None, :])
        # A harmless self edge keeps padded query rows finite in softmax.
        allow = allow | (~valid[:, :, None] & (index[:, None] == index[None, :]))
    return positions, valid, allow


def bigram_hash(ids, valid, buckets, eos):
    """nanochat's two-prime hash, reserving the last row for missing history."""
    prev = F.pad(ids[:, :-1], (1, 0), value=eos)
    boundary = ~valid | ~F.pad(valid[:, :-1], (1, 0)) | ids.eq(eos) | prev.eq(eos)
    keys = ((36313 * ids) ^ (27191 * prev)) % (buckets - 1)
    return keys.masked_fill(boundary, buckets - 1)


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def memory_bank(cfg, rows, slots):
    bank = nn.Parameter(torch.empty(rows, slots, cfg.head_dim))
    bound = cfg.memory_init or (3 / cfg.hidden_size) ** 0.5
    nn.init.uniform_(bank, -bound, bound)
    return bank


class MoMEValueBlock(nn.Module):
    """One shared slot bank across KV heads, independently routed per head."""

    def __init__(self, cfg, *, bigram=False):
        super().__init__()
        self.heads = cfg.num_key_value_heads
        self.slots = cfg.bigram_slots if bigram else cfg.mome_slots
        self.topk = cfg.bigram_topk if bigram else cfg.mome_topk
        self.router = nn.Linear(cfg.hidden_size, self.heads * self.slots)
        self.value_gate = nn.Linear(min(32, cfg.hidden_size), self.heads, bias=False)
        for p in (self.router.weight, self.router.bias, self.value_gate.weight):
            nn.init.zeros_(p)
        self.memory = None if bigram else memory_bank(cfg, cfg.vocab_size, self.slots)

    def forward(self, h, ids, bank=None):
        bank = self.memory if bank is None else bank
        scores = self.router(h).float().unflatten(-1, (self.heads, self.slots)).sigmoid()
        weights, chosen = scores.topk(self.topk, dim=-1, sorted=False)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-10)
        index = ids[..., None, None] * self.slots + chosen
        selected = F.embedding(index, bank.flatten(0, 1))
        mixture = (weights[..., None] * selected).sum(-2)
        gamma = 2 * self.value_gate(h[..., : self.value_gate.in_features]).float().sigmoid()
        return mixture * gamma[..., None]


class BigramMoMEBlock(MoMEValueBlock):
    """The parent model owns a single network-wide bank for all bigram layers."""

    def __init__(self, cfg):
        super().__init__(cfg, bigram=True)


class CanonConv(nn.Module):
    """Residual depthwise causal convolution with a per-token mask on each tap."""

    def __init__(self, width, kernel):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(kernel, width))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, h, positions, valid):
        out = h + self.weight[0] * h
        for lag in range(1, len(self.weight)):
            past = F.pad(h, (0, 0, lag, 0))[:, : h.size(1)]
            ok = valid & (positions >= lag) & F.pad(valid, (lag, 0))[:, : h.size(1)]
            out = out + past * self.weight[lag] * ok.unsqueeze(-1)
        return out


def _moe_exact_dispatch(x_flat, topk_idx, topk_w, w1, w2):
    """Exact unpadded sparse expert execution (CPU, eval, and exact FlopCounterMode)."""
    n, d = x_flat.shape
    e_cnt = w1.size(0)
    k = topk_idx.size(1)
    out = x_flat.new_zeros((n, d))
    flat_e = topk_idx.reshape(-1)
    flat_w = topk_w.reshape(-1).to(x_flat.dtype)
    src_tok = torch.arange(n, device=x_flat.device).repeat_interleave(k)
    for e in range(e_cnt):
        sel = (flat_e == e).nonzero(as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        tok_e = src_tok.index_select(0, sel)
        xe = x_flat.index_select(0, tok_e)
        he = F.relu(F.linear(xe, w1[e].to(xe.dtype))).square()
        ye = F.linear(he, w2[e].to(xe.dtype)) * flat_w.index_select(0, sel).unsqueeze(-1)
        out = out.index_add(0, tok_e, ye.to(out.dtype))
    return out


@torch.compiler.disable
def _moe_bmm_dispatch(x_flat, topk_idx, topk_w, w1, w2):
    """Zero-drop cuBLAS batched GEMM expert dispatch for fast CUDA training."""
    n, d = x_flat.shape
    e_cnt = w1.size(0)
    k = topk_idx.size(1)
    m = n * k
    flat_e = topk_idx.reshape(-1)
    order = flat_e.argsort(stable=True)
    sorted_e = flat_e.index_select(0, order)
    counts = torch.bincount(sorted_e, minlength=e_cnt)
    cap = int(counts.max().item())
    if cap == 0:
        return x_flat.new_zeros((n, d))
    if cap > 4 * max(1, (m + e_cnt - 1) // e_cnt):
        return _moe_exact_dispatch(x_flat, topk_idx, topk_w, w1, w2)
    offsets = counts.cumsum(0) - counts
    pos_in_e = torch.arange(m, device=x_flat.device) - offsets.index_select(0, sorted_e)
    slot = sorted_e * cap + pos_in_e
    src_tok = order // k
    packed = x_flat.new_zeros((e_cnt * cap, d)).index_copy(0, slot, x_flat.index_select(0, src_tok))
    packed = packed.view(e_cnt, cap, d)
    h = F.relu(torch.bmm(packed, w1.to(packed.dtype).mT)).square()
    out_packed = torch.bmm(h, w2.to(h.dtype).mT).view(e_cnt * cap, d)
    gathered = out_packed.index_select(0, slot)
    weighted = gathered * topk_w.reshape(-1).index_select(0, order).unsqueeze(-1).to(gathered.dtype)
    return weighted.new_zeros((n, d)).index_add(0, src_tok, weighted)


class SparseMoEReLU2(nn.Module):
    """Fine-grained ReLU^2 MoE with shared expert and aux-loss-free bias balancing."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_size
        self.num_experts = e = cfg.num_moe_experts
        self.topk = cfg.moe_topk
        self.expert_dim = cfg.moe_expert_dim
        self.shared_dim = cfg.moe_shared_dim
        self.bias_lr = cfg.moe_bias_lr
        self.router = nn.Linear(d, e, bias=False)
        self.w1 = nn.Parameter(torch.empty(e, self.expert_dim, d))
        self.w2 = nn.Parameter(torch.empty(e, d, self.expert_dim))
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02 / (2 * cfg.num_hidden_layers) ** 0.5)
        self.shared_up = nn.Linear(d, self.shared_dim, bias=False) if self.shared_dim > 0 else None
        self.shared_down = nn.Linear(self.shared_dim, d, bias=False) if self.shared_dim > 0 else None
        self.register_buffer("router_bias", torch.zeros(e))
        self.register_buffer("_load_accum", torch.zeros(e), persistent=False)

    @torch.no_grad()
    def update_router_bias(self):
        if self.bias_lr <= 0 or self._load_accum.sum() <= 0:
            self._load_accum.zero_()
            return
        mean = self._load_accum.mean()
        self.router_bias.add_(torch.sign(mean - self._load_accum), alpha=self.bias_lr)
        self.router_bias.sub_(self.router_bias.mean()).clamp_(-5.0, 5.0)
        self._load_accum.zero_()

    def forward(self, h, valid):
        out = (
            self.shared_down(F.relu(self.shared_up(h)).square())
            if self.shared_up is not None
            else torch.zeros_like(h)
        )
        logits = self.router(h).float()
        scores = logits.sigmoid()
        select = scores + self.router_bias
        _, topk_idx = select.topk(self.topk, dim=-1, sorted=False)
        topk_w = scores.gather(-1, topk_idx)
        topk_w = topk_w / (topk_w.sum(-1, keepdim=True) + 1e-10)
        x_flat = h.reshape(-1, h.size(-1))
        idx_flat = topk_idx.reshape(-1, self.topk)
        w_flat = topk_w.reshape(-1, self.topk)
        if self.training and h.is_cuda:
            routed = _moe_bmm_dispatch(x_flat, idx_flat, w_flat, self.w1, self.w2)
        else:
            routed = _moe_exact_dispatch(x_flat, idx_flat, w_flat, self.w1, self.w2)
        aux = None
        if self.training:
            vmask = valid.reshape(-1)
            if vmask.any():
                v_idx = idx_flat[vmask].reshape(-1)
                counts = torch.bincount(v_idx, minlength=self.num_experts).float()
                with torch.no_grad():
                    self._load_accum.add_(counts)
                frac = counts / counts.sum().clamp_min(1.0)
                probs = logits.softmax(-1).reshape(-1, self.num_experts)[vmask].mean(dim=0)
                aux = self.num_experts * (frac * probs).sum()
        return out + routed.view_as(h), aux


@torch.compiler.disable
def _compute_suffix_probs(ids, allow, positions, valid, log_dist, wl, suf_dist_slope, targets):
    b, t = ids.shape
    index = torch.arange(t, device=ids.device)
    strict_allow = allow & (index[:, None] > index[None, :])
    same_prev = valid & (positions > 0)
    step_ok = same_prev[:, :, None] & same_prev[:, None, :]
    m1 = (ids[:, :, None] == ids[:, None, :]) & strict_allow
    m2 = m1 & step_ok & F.pad(m1[:, :-1, :-1], (1, 0, 1, 0), value=False)
    m3 = m2 & step_ok & F.pad(m2[:, :-1, :-1], (1, 0, 1, 0), value=False)
    m4 = m3 & step_ok & F.pad(m3[:, :-1, :-1], (1, 0, 1, 0), value=False)
    has_match = m1.any(dim=-1, keepdim=True)
    suf_scores = (
        wl[..., 0:1] * m1.float()
        + wl[..., 1:2] * m2.float()
        + wl[..., 2:3] * m3.float()
        + wl[..., 3:4] * m4.float()
        - F.softplus(suf_dist_slope.float()) * log_dist
    )
    safe_mask = m1 | (~has_match & (index[:, None] == index[None, :]))
    suf_attn = suf_scores.masked_fill(~safe_mask, -torch.inf).softmax(-1) * has_match.float()
    next_ids = F.pad(ids[:, 1:], (0, 1), value=0)
    if targets is None:
        return has_match, suf_attn, next_ids
    prob_suf = (suf_attn * (next_ids[:, None, :] == targets[..., None])).sum(-1, keepdim=True)
    return has_match, prob_suf, None


class CausalCopyPointerHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.pointer_heads
        self.head_dim = cfg.pointer_dim
        self.use_suffix = cfg.use_suffix_copy
        self.enhanced = self.heads > 1 or self.use_suffix
        total_dim = self.heads * self.head_dim
        self.query = nn.Linear(cfg.hidden_size, total_dim, bias=False)
        self.key = nn.Linear(cfg.hidden_size, total_dim, bias=False)
        if self.enhanced:
            self.head_mix = nn.Linear(cfg.hidden_size, self.heads)
            nn.init.zeros_(self.head_mix.weight)
            nn.init.zeros_(self.head_mix.bias)
            self.dist_slope = nn.Parameter(torch.linspace(-1.0, 0.5, self.heads))
            if self.use_suffix:
                self.suf_len_proj = nn.Linear(cfg.hidden_size, 4)
                nn.init.zeros_(self.suf_len_proj.weight)
                with torch.no_grad():
                    self.suf_len_proj.bias.copy_(torch.tensor([0.0, 1.5, 2.5, 3.5]))
                self.suf_dist_slope = nn.Parameter(torch.tensor(0.0))
                self.gate = nn.Linear(cfg.hidden_size, 3)
                nn.init.zeros_(self.gate.weight)
                with torch.no_grad():
                    self.gate.bias.copy_(torch.tensor([0.0, -3.0, -3.0]))
            else:
                self.gate = nn.Linear(cfg.hidden_size, 1)
                nn.init.zeros_(self.gate.weight)
                nn.init.constant_(self.gate.bias, -3.0)
        else:
            self.gate = nn.Linear(cfg.hidden_size, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -3.0)

    def forward(self, h, logits, ids, allow, positions=None, valid=None, targets=None):
        if not self.enhanced:
            # The current input is visible when predicting the next token.
            scores = self.query(h) @ self.key(h).transpose(1, 2)
            scores = scores.float() * self.query.out_features**-0.5
            copy = scores.masked_fill(~allow, -torch.inf).softmax(-1)
            gate = self.gate(h).float()
            lm = logits.float().log_softmax(-1)
            if targets is None:
                prob = torch.zeros_like(lm).scatter_add_(-1, ids[:, None, :].expand_as(copy), copy)
            else:
                # Training needs only p(y), avoiding a second [B,T,V] allocation.
                lm = lm.gather(-1, targets.unsqueeze(-1))
                prob = (copy * (ids[:, None, :] == targets[..., None])).sum(-1, keepdim=True)
            log_copy = prob.clamp_min(1e-38).log().masked_fill(prob == 0, -torch.inf)
            return torch.logaddexp(lm + F.logsigmoid(-gate), log_copy + F.logsigmoid(gate))

        b, t, _ = h.shape
        index = torch.arange(t, device=h.device)
        dist = (positions[:, :, None] - positions[:, None, :]).clamp_min(0).float()
        log_dist = torch.log1p(dist)
        q = self.query(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)).float() * (self.head_dim**-0.5)
        scores = scores - F.softplus(self.dist_slope)[None, :, None, None] * log_dist[:, None]
        attn = scores.masked_fill(~allow[:, None], -torch.inf).softmax(-1)
        hw = self.head_mix(h).float().softmax(-1).transpose(1, 2).unsqueeze(-1)
        copy = (attn * hw).sum(dim=1)

        lm = logits.float().log_softmax(-1)
        if not self.use_suffix:
            gate = self.gate(h).float()
            if targets is None:
                prob = torch.zeros_like(lm).scatter_add_(-1, ids[:, None, :].expand_as(copy), copy)
            else:
                lm = lm.gather(-1, targets.unsqueeze(-1))
                prob = (copy * (ids[:, None, :] == targets[..., None])).sum(-1, keepdim=True)
            log_copy = prob.clamp_min(1e-38).log().masked_fill(prob == 0, -torch.inf)
            return torch.logaddexp(lm + F.logsigmoid(-gate), log_copy + F.logsigmoid(gate))

        wl = self.suf_len_proj(h).float()
        has_match, suf_out, next_ids = _compute_suffix_probs(
            ids, allow, positions, valid, log_dist, wl, self.suf_dist_slope, targets
        )
        if targets is None:
            prob_ptr = torch.zeros_like(lm).scatter_add_(-1, ids[:, None, :].expand_as(copy), copy)
            prob_suf = torch.zeros_like(lm).scatter_add_(-1, next_ids[:, None, :].expand_as(suf_out), suf_out)
        else:
            lm = lm.gather(-1, targets.unsqueeze(-1))
            prob_ptr = (copy * (ids[:, None, :] == targets[..., None])).sum(-1, keepdim=True)
            prob_suf = suf_out
        log_ptr = prob_ptr.clamp_min(1e-38).log().masked_fill(prob_ptr == 0, -torch.inf)
        log_suf = prob_suf.clamp_min(1e-38).log().masked_fill(prob_suf == 0, -torch.inf)
        gate_logits = self.gate(h).float()
        g2 = gate_logits[..., 2:3].masked_fill(~has_match, -torch.inf)
        log_g = torch.cat((gate_logits[..., :2], g2), dim=-1).log_softmax(-1)
        mix = torch.logaddexp(lm + log_g[..., 0:1], log_ptr + log_g[..., 1:2])
        suf_term = torch.where(has_match, log_suf + log_g[..., 2:3], torch.full_like(log_suf, -torch.inf))
        return torch.logaddexp(mix, suf_term)


class Block(nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        d, mid = cfg.hidden_size, cfg.intermediate_size
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_width = self.heads * self.head_dim
        self.kv_width = self.kv_heads * self.head_dim
        self.modern = cfg.modern
        norm = nn.RMSNorm if self.modern else nn.LayerNorm
        self.ln1, self.ln2 = norm(d, eps=1e-5), norm(d, eps=1e-5)
        self.qkv = nn.Linear(d, self.q_width + 2 * self.kv_width, bias=not self.modern)
        self.proj = nn.Linear(self.q_width, d, bias=not self.modern)
        if cfg.num_moe_experts > 0:
            self.moe = SparseMoEReLU2(cfg)
            self.up = self.down = self.ff_gate = None
        else:
            self.moe = None
            self.up = nn.Linear(d, mid, bias=not self.modern)
            self.down = nn.Linear(mid, d, bias=not self.modern)
            if self.modern:
                self.ff_gate = nn.Linear(d, mid, bias=False)
        self.qk_norm = cfg.use_qk_norm
        self.gated_per_head = cfg.gated_attention_per_head
        if cfg.use_gated_attention:
            g_out = self.heads if self.gated_per_head else self.q_width
            self.g_proj = nn.Linear(d, g_out, bias=False)
        else:
            self.g_proj = None
        self.canon = CanonConv(d, cfg.canon_kernel) if cfg.use_canon else None
        self.x0_mix = nn.Parameter(torch.zeros(())) if i and cfg.use_x0 else None
        self.v0_mix = nn.Parameter(torch.zeros(())) if i and cfg.use_v0 else None
        self.skip = (
            nn.Parameter(torch.tensor(0.1))
            if cfg.use_unet and i >= (cfg.num_hidden_layers + 1) // 2
            else None
        )
        self.mome = self.bigram = None

    def forward(self, x, x0, v0, ids, hashes, bank, positions, valid, mask, cos, sin):
        b, t, _ = x.shape
        if self.x0_mix is not None:
            x = x + self.x0_mix * x0
        h = self.ln1(x)
        if self.canon is not None:
            h = self.canon(h, positions, valid)
        q, k, v = (
            z.view(b, t, -1, self.head_dim)
            for z in self.qkv(h).split((self.q_width, self.kv_width, self.kv_width), dim=-1)
        )
        if self.v0_mix is not None:
            v = v + self.v0_mix.to(v.dtype) * v0
        if self.mome is not None:
            v = v + self.mome(h, ids).to(v.dtype)
        if self.bigram is not None:
            v = v + self.bigram(h, hashes, bank).to(v.dtype)
        if self.qk_norm:
            q, k = (F.rms_norm(z, (self.head_dim,), eps=1e-6) for z in (q, k))
        q, k = (rotate(z.transpose(1, 2), cos, sin).to(v.dtype) for z in (q, k))
        values = v.transpose(1, 2)
        if self.kv_heads != self.heads:
            repeat = self.heads // self.kv_heads
            k, values = (z.repeat_interleave(repeat, dim=1) for z in (k, values))
        a = F.scaled_dot_product_attention(q, k, values, attn_mask=mask, is_causal=mask is None)
        a = a.transpose(1, 2)
        if self.g_proj is not None:
            if self.gated_per_head:
                a = a * self.g_proj(h).sigmoid().unsqueeze(-1)
                a = a.reshape(b, t, self.q_width)
            else:
                a = a.reshape(b, t, self.q_width) * self.g_proj(h).sigmoid()
        else:
            a = a.reshape(b, t, self.q_width)
        x = x + self.proj(a)
        h = self.ln2(x)
        aux = None
        if self.moe is not None:
            ff, aux = self.moe(h, valid)
            return x + ff, v, aux
        z = F.silu(self.ff_gate(h)) * self.up(h) if self.modern else F.gelu(self.up(h))
        return x + self.down(z), v, aux


class MoMEGolfoForCausalLM(PreTrainedModel):
    config_class = MoMEGolfoConfig
    _no_split_modules: ClassVar = ["Block"]

    def __init__(self, config):
        super().__init__(config)
        cfg = config
        self.emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.num_hidden_layers))
        self.ln = (nn.RMSNorm if cfg.modern else nn.LayerNorm)(cfg.hidden_size, eps=1e-5)
        self.post_init()
        for name, p in self.named_parameters():
            if name.endswith((".proj.weight", ".down.weight", ".moe.shared_down.weight")):
                nn.init.normal_(p, std=0.02 / (2 * cfg.num_hidden_layers) ** 0.5)
        # Construct extras last to preserve the same seeded backbone across ablations.
        # Training constructs on CPU. Keep the memory draws identical with and without a pointer.
        with torch.random.fork_rng(devices=[]):
            self.pointer = CausalCopyPointerHead(cfg) if cfg.use_pointer_head else None
        for i in cfg.mome_layers:
            self.blocks[i].mome = MoMEValueBlock(cfg)
        self.bigram_memory = (
            memory_bank(cfg, cfg.bigram_buckets, cfg.bigram_slots) if cfg.bigram_layers else None
        )
        for i in cfg.bigram_layers:
            self.blocks[i].bigram = BigramMoMEBlock(cfg)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def get_input_embeddings(self):
        return self.emb

    def set_input_embeddings(self, value):
        self.emb = value

    def forward(self, input_ids, attention_mask=None, labels=None, return_dict=None, targets=None, **kwargs):
        """Pass shifted targets for loss-only training, unshifted labels for HF."""
        cfg = self.config
        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= cfg.max_position_embeddings:
            raise ValueError("Expected [batch, length] within configured context")
        if targets is not None and (labels is not None or targets.shape != input_ids.shape):
            raise ValueError("Expected only shifted targets matching input_ids")
        positions, valid, allow = layout(
            input_ids, attention_mask, cfg.eos_token_id if cfg.use_doc_mask else None, cfg.use_pointer_head
        )
        mask = None if allow is None else allow[:, None]
        hashes = (
            bigram_hash(input_ids, valid, cfg.bigram_buckets, cfg.eos_token_id)
            if self.bigram_memory is not None
            else None
        )
        dim = cfg.head_dim
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, device=input_ids.device).float() / dim))
        angles = positions[:, None, :, None].float() * inv
        angles = torch.cat((angles, angles), -1)
        cos, sin = angles.cos(), angles.sin()
        x = x0 = self.emb(input_ids)
        v0 = None
        skips = []
        aux_total = None
        aux_count = 0
        for i, block in enumerate(self.blocks):
            if block.skip is not None:
                x = x + block.skip * skips.pop()
            x, v, aux = block(
                x, x0, v0, input_ids, hashes, self.bigram_memory, positions, valid, mask, cos, sin
            )
            if aux is not None:
                aux_total = aux if aux_total is None else aux_total + aux
                aux_count += 1
            if i == 0:
                v0 = v
            if cfg.use_unet and i < len(self.blocks) // 2:
                skips.append(x)
        h = self.ln(x)
        logits = F.linear(h, self.emb.weight)
        if self.pointer is not None:
            logits = self.pointer(h, logits, input_ids, allow, positions, valid, targets)
            if targets is not None:
                loss = -logits.mean()
                if aux_total is not None and cfg.moe_aux_loss_coef > 0:
                    loss = loss + cfg.moe_aux_loss_coef * (aux_total / aux_count)
                return loss
        if targets is not None:
            loss = F.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1))
            if aux_total is not None and cfg.moe_aux_loss_coef > 0:
                loss = loss + cfg.moe_aux_loss_coef * (aux_total / aux_count)
            return loss
        loss = None
        if labels is not None:
            y = labels[:, 1:].masked_fill(~(valid[:, :-1] & valid[:, 1:]), -100)
            loss = F.cross_entropy(
                logits[:, :-1].float().flatten(0, 1), y.reshape(-1), reduction="sum"
            ) / y.ne(-100).sum().clamp_min(1)
        output = CausalLMOutput(loss=loss, logits=logits)
        return output.to_tuple() if return_dict is False else output


def export_hf_checkpoint(model, tokenizer_json_path, out_dir):
    src, out = Path(tokenizer_json_path), Path(out_dir)
    if hashlib.sha256(src.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Unexpected Minigolfo tokenizer digest")
    model.save_pretrained(out, safe_serialization=True)
    for name in ("configuration_mome.py", "modeling_mome.py"):
        shutil.copyfile(Path(__file__).with_name(name), out / name)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(src),
        bos_token="<bos>",
        eos_token="<eos>",
        model_max_length=1000,
        clean_up_tokenization_spaces=False,
    )
    tok.save_pretrained(out)
    shutil.copyfile(src, out / "tokenizer.json")
