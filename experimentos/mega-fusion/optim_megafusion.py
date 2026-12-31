"""Unified Mega-Fusion optimizer: Full Two-Sided SOAP 2D + NorMuon 3D (NS-5) + Safe Dense AdEMAMix + MoME AdamW.

Combines:
- PR #248 (`moe128g-soap2d`): Full Two-Sided SOAP 2D (Q/K/V split, freq=20, Cautious WD)
  on trunk 2D matrices (attention, shared FFN, LatentMoE++ down/up banks, DPCNet QKV/O).
- PR #251 (`moe128g-ns5`): 5-iteration Newton-Schulz (4 Muon + 1 polish) on native 3D MoE
  expert tensors (`w_up`, `w_down`), grouping cleanly by `(E_l, m, n, role)` so Tapered MoE
  schedules work natively.
- PR #193 / #236: Safe Dense-Only AdEMAMix strictly on dense 2D auxiliary matrices, with
  hard isolation (`router_no_slow_mom=True`) keeping ALL routers, gates, splines, convs,
  AttnRes, radial gain, Mosaic, KeyMix, and sparse hash tables in AdamW.
- PR #227 (`mome_ultra_v2`): Dedicated MoME AdamW group (`betas=(0.8, 0.995)`, `eps=1e-10`)
  for MoME value/bigram banks with explicit multi-epoch weight decay.
"""
from __future__ import annotations

import math
from typing import Any

import torch


def lr_wsd_scale(i: int, steps: int, warmup: int, decay_frac: float, decay_shape: str, floor: float) -> float:
    u = i / max(1, steps - 1)
    warm = min((i + 1) / max(1, warmup), 1.0)
    start_d = 1.0 - decay_frac
    if u <= start_d:
        return warm
    prog = min(1.0, max(0.0, (u - start_d) / max(1e-9, decay_frac)))
    if decay_shape == "sqrt":
        dec = floor + (1.0 - floor) * (1.0 - math.sqrt(prog))
    elif decay_shape == "cosine":
        dec = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        dec = floor + (1.0 - floor) * (1.0 - prog)
    return min(warm, dec)


def is_mome_memory_param(name: str) -> bool:
    return (
        name in ("bigram_memory", "second_memory")
        or name.endswith(".mome.memory")
    )


def _is_sparse_hash_param(name: str) -> bool:
    return (
        name.startswith("lex_embs.")
        or (name.startswith("engrams.") and ".embs." in name)
        or name == "morph_emb.weight"
    )


def _is_value_emb_param(name: str) -> bool:
    return name.startswith("value_emb_tables.")


def _is_gate_or_router_param(name: str) -> bool:
    return (
        name.endswith("router.weight")
        or name.endswith(".value_gate.weight")
        or name.endswith("shared_gate.weight")
        or name.endswith(".gate_proj.weight")
        or name.endswith(".write_proj.weight")
        or name.endswith(".attnres_key_proj.weight")
        or name in (
            "lex_gates.weight",
            "lex_mid_gates.weight",
            "rosa_gate.weight",
            "rosa_mid_gate.weight",
            "mos_gate.weight",
        )
        or name.startswith("lex_ple_gates.")
    )


def _is_conv_or_spline_param(name: str) -> bool:
    return (
        ".canon_" in name
        or ".conv.weight" in name
        or ".conv_qkv.weight" in name
        or ".spline_coeff" in name
        or ".moe_spline_coeff" in name
        or name in ("kan_read_coeff", "delta3_spline_coeff")
    )


TRUNK_2D_EXPLICIT_SUFFIXES: tuple[str, ...] = (
    ".qkv.weight",
    ".proj.weight",
    ".shared_ffn.up.weight",
    ".shared_ffn.down.weight",
    ".latent_down.weight",
    ".latent_up.weight",
    ".dpc.qkv_proj.weight",
    ".dpc.o_proj.weight",
)


def is_trunk_2d_param(name: str, p: torch.nn.Parameter) -> bool:
    if p.ndim != 2 or not name.startswith("layers."):
        return False
    if name.endswith(TRUNK_2D_EXPLICIT_SUFFIXES):
        return True
    if (".latent_down_banks." in name or ".latent_up_banks." in name) and name.endswith(".weight"):
        return True
    return False


def _trunk_2d_role(name: str) -> str:
    if name.endswith(".qkv.weight"):
        return "qkv"
    if name.endswith(".proj.weight"):
        return "proj"
    if name.endswith(".shared_ffn.up.weight"):
        return "shared_up"
    if name.endswith(".shared_ffn.down.weight"):
        return "shared_down"
    if name.endswith(".latent_down.weight") or ".latent_down_banks." in name:
        return "latent_down"
    if name.endswith(".latent_up.weight") or ".latent_up_banks." in name:
        return "latent_up"
    if name.endswith(".dpc.qkv_proj.weight"):
        return "dpc_qkv"
    if name.endswith(".dpc.o_proj.weight"):
        return "dpc_out"
    raise ValueError(f"Unrecognized trunk 2D parameter: {name}")


def split_megafusion_params(
    model: torch.nn.Module,
    *,
    lr_tokens: float,
    lr_pairs: float,
    lr_head: float,
    lr_scalar: float,
    lr_mome: float,
    wd_tokens: float,
    wd_pairs: float,
    wd_head: float,
    wd_ve: float = 0.01,
    wd_mome: float = 0.02,
    use_ademamix: bool = True,
):
    """Partition every trainable parameter into disjoint (trunk_2d, experts_3d, amix, adam, mome_adam)."""
    trunk_2d: list[tuple[str, torch.nn.Parameter]] = []
    experts_3d: list[tuple[str, torch.nn.Parameter]] = []
    mome_params: list[torch.nn.Parameter] = []
    buckets: dict[tuple[float, float, bool], list[torch.nn.Parameter]] = {}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        # 1) Native 3D MoE experts -> NorMuon 3D (NS-5)
        if p.ndim == 3 and name.startswith("layers.") and (name.endswith(".w_up") or name.endswith(".w_down")):
            experts_3d.append((name, p))
            continue

        # 2) MoME memory banks -> Dedicated MoME AdamW (betas=(0.8, 0.995))
        if is_mome_memory_param(name):
            mome_params.append(p)
            continue

        # 3) Explicit 2D trunk matrices -> SOAP 2D or NorMuon 2D
        if is_trunk_2d_param(name, p):
            trunk_2d.append((name, p))
            continue

        # 4) Everything else -> strictly classified into AdamW vs Safe Dense-Only AdEMAMix
        if p.ndim != 2 or _is_conv_or_spline_param(name):
            # 1D, scalars, biases, attnres_q (3D), convs, splines -> ALWAYS AdamW, wd=0
            lr, wd, to_amix = lr_scalar, 0.0, False
        elif _is_sparse_hash_param(name):
            # Sparse hash/morph tables -> ALWAYS AdamW with wd_pairs
            lr, wd, to_amix = lr_pairs, wd_pairs, False
        elif _is_value_emb_param(name):
            lr, wd, to_amix = lr_tokens, wd_ve, False
        elif _is_gate_or_router_param(name):
            # Routers & gates -> ALWAYS AdamW, wd=0 (strict router_no_slow_mom=True!)
            lr, wd, to_amix = lr_head, 0.0, False
        elif name == "tokens.weight":
            lr, wd, to_amix = lr_tokens, wd_tokens, use_ademamix
        else:
            # Dense 2D auxiliary matrices (head, pointer, lex_proj, engram k/v, delta_readout, dpc.axis_*, etc.)
            lr, wd, to_amix = lr_head, wd_head, use_ademamix

        buckets.setdefault((lr, wd, to_amix), []).append(p)

    amix_groups: list[dict[str, Any]] = []
    adam_groups: list[dict[str, Any]] = []
    for (lr, wd, to_amix), params in buckets.items():
        grp = {"params": params, "lr": lr, "peak": lr, "weight_decay": wd}
        (amix_groups if to_amix else adam_groups).append(grp)

    mome_groups = (
        [{"params": mome_params, "lr": lr_mome, "peak": lr_mome, "weight_decay": wd_mome}]
        if mome_params
        else []
    )
    return trunk_2d, experts_3d, amix_groups, adam_groups, mome_groups


def verify_partition_integrity(
    model: torch.nn.Module,
    trunk_2d: list[tuple[str, torch.nn.Parameter]],
    experts_3d: list[tuple[str, torch.nn.Parameter]],
    amix_groups: list[dict[str, Any]],
    adam_groups: list[dict[str, Any]],
    mome_groups: list[dict[str, Any]],
) -> None:
    """Assert exhaustive, disjoint partition AND zero slow-momentum on routers/gates/splines/hashes."""
    expected = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    seen: dict[int, str] = {}

    def _register(p: torch.nn.Parameter, grp_name: str):
        pid = id(p)
        if pid not in expected:
            raise AssertionError(f"Unknown parameter in group {grp_name}")
        if pid in seen:
            raise AssertionError(f"Duplicate parameter {expected[pid]} in {seen[pid]} and {grp_name}")
        seen[pid] = grp_name

    for name, p in trunk_2d:
        _register(p, "trunk_2d")
    for name, p in experts_3d:
        _register(p, "experts_3d")
    for g in amix_groups:
        for p in g["params"]:
            _register(p, "aux_ademamix")
            nm = expected[id(p)]
            if _is_gate_or_router_param(nm) or _is_conv_or_spline_param(nm) or _is_sparse_hash_param(nm) or is_mome_memory_param(nm):
                raise AssertionError(f"Forbidden parameter routed to AdEMAMix: {nm}")
    for g in adam_groups:
        for p in g["params"]:
            _register(p, "aux_adamw")
    for g in mome_groups:
        for p in g["params"]:
            _register(p, "mome_adamw")

    missing = set(expected.keys()) - set(seen.keys())
    if missing:
        raise AssertionError(f"Omitted trainable parameters: {[expected[k] for k in missing]}")


# ---------------------------------------------------------------------------
# Safe Dense-Only AdEMAMix
# ---------------------------------------------------------------------------

class SafeAdEMAMixOptim:
    """Safe Dense-Only AdEMAMix (Pagliardini et al., ICLR 2025)."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        beta1: float = 0.9,
        beta2: float = 0.98,
        beta3: float = 0.995,
        alpha: float = 3.0,
        eps: float = 1e-8,
        t_alpha_beta3_frac: float = 0.25,
    ):
        self.param_groups = [dict(g) for g in param_groups]
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3
        self.alpha = alpha
        self.eps = eps
        self.t_frac = t_alpha_beta3_frac
        self.step_count = 0
        self.state: dict[int, dict[str, torch.Tensor]] = {}
        self._params_flat: list[torch.nn.Parameter] = [p for g in self.param_groups for p in g["params"]]
        for idx, p in enumerate(self._params_flat):
            self.state[idx] = {
                "m1": torch.zeros_like(p, dtype=torch.float32),
                "m2": torch.zeros_like(p, dtype=torch.float32),
                "v": torch.zeros_like(p, dtype=torch.float32),
            }

    def num_params(self) -> int:
        return sum(p.numel() for p in self._params_flat)

    def state_dict(self) -> dict[str, Any]:
        return {
            "step_count": self.step_count,
            "state": {
                idx: {k: v.detach().cpu() for k, v in st.items()}
                for idx, st in self.state.items()
            },
        }

    def load_state_dict(self, sd: dict[str, Any], device: str) -> None:
        self.step_count = int(sd["step_count"])
        for idx, st in sd["state"].items():
            ii = int(idx)
            for k, v in st.items():
                self.state[ii][k].copy_(v.to(device))

    @torch.no_grad()
    def step(self, total_steps: int) -> None:
        self.step_count += 1
        t = self.step_count
        t_warm = max(1, int(round(total_steps * self.t_frac)))
        r = min(1.0, t / float(t_warm))
        alpha_t = self.alpha * r
        if r >= 1.0:
            beta3_t = self.beta3
        elif r <= 0.0:
            beta3_t = self.beta1
        else:
            lb1 = math.log(self.beta1)
            lb3 = math.log(self.beta3)
            beta3_t = math.exp((lb1 * lb3) / ((1.0 - r) * lb3 + r * lb1))

        bc1 = 1.0 - self.beta1 ** t
        bc2 = 1.0 - self.beta2 ** t

        idx = 0
        for g in self.param_groups:
            lr = float(g["lr"])
            wd = float(g["weight_decay"])
            for p in g["params"]:
                st = self.state[idx]
                idx += 1
                if p.grad is None:
                    continue
                grad = p.grad.float()
                m1, m2, v = st["m1"], st["m2"], st["v"]
                m1.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                m2.mul_(beta3_t).add_(grad, alpha=1.0 - beta3_t)
                v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
                denom = (v / bc2).sqrt_().add_(self.eps)
                upd = (m1 / bc1 + alpha_t * m2) / denom
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-lr)


# ---------------------------------------------------------------------------
# Newton-Schulz Orthogonalization (NorMuon 2D/3D, PR #251 NS-5 polish!)
# ---------------------------------------------------------------------------

def _ns_cost(m: int, n: int, iters: int) -> int:
    a, b = sorted((m, n))
    return 2 * iters * (a * a) * (2 * b + a)


def _ortho_ns(mat: torch.Tensor, iters: int) -> torch.Tensor:
    m, n = mat.shape[-2], mat.shape[-1]
    x = mat / (mat.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if x.is_cuda and torch.cuda.get_device_capability(x.device)[0] >= 8:
        x = x.bfloat16()
    if m > n:
        x = x.mT
    for k_it in range(iters):
        if iters >= 5 and k_it == iters - 1:
            a_c, b_c, c_c = 1.875, -1.25, 0.375
        else:
            a_c, b_c, c_c = 3.4445, -4.775, 2.0315
        a = x @ x.mT
        b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
        x = torch.baddbmm(x, b, x, beta=a_c)
    return (x.mT if m > n else x).float()


# ---------------------------------------------------------------------------
# Full Two-Sided SOAP 2D (PR #248, extended cleanly for LatentMoE++ & DPCNet)
# ---------------------------------------------------------------------------

class SOAP2DTrunk:
    """Full Two-Sided SOAP (Vyas et al., ICLR 2025) batched by `(m, n, role)`."""

    def __init__(
        self,
        named_params_2d: list[tuple[str, torch.nn.Parameter]],
        q_dim: int,
        kv_dim: int,
        dpc_delta_dim: int = 384,
        *,
        lr: float = 0.0014,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.025,
        precondition_frequency: int = 20,
        max_precond_dim: int = 4096,
        cautious_wd: bool = True,
    ):
        self.q_dim = q_dim
        self.kv_dim = kv_dim
        self.dpc_delta_dim = dpc_delta_dim
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.shampoo_beta = float(shampoo_beta)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.precondition_frequency = int(precondition_frequency)
        self.max_precond_dim = int(max_precond_dim)
        self.cautious_wd = bool(cautious_wd)
        self.step_count = 0

        self.groups: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        self.group_names: dict[tuple[int, int, str], list[str]] = {}
        for name, p in named_params_2d:
            role = _trunk_2d_role(name)
            key = (p.shape[0], p.shape[1], role)
            self.groups.setdefault(key, []).append(p)
            self.group_names.setdefault(key, []).append(name)

        self.block_states: list[list[dict[str, Any]]] = []
        for (m, n, role), ps in self.groups.items():
            b = len(ps)
            dev = ps[0].device
            if role == "qkv" and m == q_dim + 2 * kv_dim:
                sub_specs = [("q", q_dim, n), ("k", kv_dim, n), ("v", kv_dim, n)]
            elif role == "dpc_qkv" and m == 5 * dpc_delta_dim:
                sub_specs = [(s, dpc_delta_dim, n) for s in ("q", "k1", "v1", "k2", "v2")]
            else:
                sub_specs = [(role, m, n)]
            g_blocks = []
            for sub_name, sm, sn in sub_specs:
                use_l = sm <= self.max_precond_dim
                use_r = sn <= self.max_precond_dim
                g_blocks.append(
                    {
                        "sub_name": sub_name,
                        "m": sm,
                        "n": sn,
                        "use_l": use_l,
                        "use_r": use_r,
                        "exp_avg": torch.zeros((b, sm, sn), device=dev, dtype=torch.float32),
                        "exp_avg_sq": torch.zeros((b, sm, sn), device=dev, dtype=torch.float32),
                        "L": torch.zeros((b, sm, sm), device=dev, dtype=torch.float32) if use_l else None,
                        "R": torch.zeros((b, sn, sn), device=dev, dtype=torch.float32) if use_r else None,
                        "Q_L": None,
                        "Q_R": None,
                    }
                )
            self.block_states.append(g_blocks)

    @staticmethod
    def _project(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        if q_l is not None:
            x = q_l.mT @ x
        if q_r is not None:
            x = x @ q_r
        return x

    @staticmethod
    def _project_back(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        if q_l is not None:
            x = q_l @ x
        if q_r is not None:
            x = x @ q_r.mT
        return x

    @staticmethod
    def _init_eigenbasis(mat: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(mat.size(-1), device=mat.device, dtype=torch.float32)
        sym = 0.5 * (mat + mat.mT) + 1e-30 * eye
        _, q = torch.linalg.eigh(sym)
        return q.flip(-1).contiguous()

    @staticmethod
    def _update_eigenbasis_qr(
        mat: torch.Tensor,
        q_prev: torch.Tensor,
        exp_avg_sq: torch.Tensor,
        dim_axis: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sym = 0.5 * (mat + mat.mT)
        rayleigh = (q_prev * (sym @ q_prev)).sum(dim=-2)
        order = torch.argsort(rayleigh, dim=-1, descending=True)
        idx_q = order.unsqueeze(-2).expand_as(q_prev)
        q_sorted = torch.gather(q_prev, -1, idx_q)
        if dim_axis == -2:
            idx_v = order.unsqueeze(-1).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -2, idx_v)
        else:
            idx_v = order.unsqueeze(-2).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -1, idx_v)
        y = sym @ q_sorted
        zero_blk = y.abs().amax(dim=(-2, -1), keepdim=True) == 0
        if zero_blk.any():
            y = torch.where(zero_blk, q_sorted, y)
        q_new, r = torch.linalg.qr(y)
        signs = torch.where(torch.diagonal(r, dim1=-2, dim2=-1) < 0, -1.0, 1.0)
        q_new = q_new * signs.unsqueeze(-2)
        bad = ~torch.isfinite(q_new).all(dim=(-2, -1), keepdim=True)
        if bad.any():
            q_new = torch.where(bad, q_sorted, q_new)
        return q_new.contiguous(), exp_avg_sq.contiguous()

    def _step_subblock(self, g_3d: torch.Tensor, st: dict[str, Any], step_t: int) -> torch.Tensor:
        b1, b2, b_sh, eps = self.beta1, self.beta2, self.shampoo_beta, self.eps
        freq = self.precondition_frequency
        if st["use_l"]:
            gg_l = g_3d @ g_3d.mT
            st["L"].copy_(gg_l) if step_t == 1 else st["L"].lerp_(gg_l, 1.0 - b_sh)
        if st["use_r"]:
            gg_r = g_3d.mT @ g_3d
            st["R"].copy_(gg_r) if step_t == 1 else st["R"].lerp_(gg_r, 1.0 - b_sh)

        if step_t == 1:
            if st["use_l"]:
                st["Q_L"] = self._init_eigenbasis(st["L"])
            if st["use_r"]:
                st["Q_R"] = self._init_eigenbasis(st["R"])
        elif step_t % freq == 0:
            if st["use_l"]:
                st["Q_L"], st["exp_avg_sq"] = self._update_eigenbasis_qr(st["L"], st["Q_L"], st["exp_avg_sq"], dim_axis=-2)
            if st["use_r"]:
                st["Q_R"], st["exp_avg_sq"] = self._update_eigenbasis_qr(st["R"], st["Q_R"], st["exp_avg_sq"], dim_axis=-1)

        q_l, q_r = st["Q_L"], st["Q_R"]
        st["exp_avg"].lerp_(g_3d, 1.0 - b1)
        g_rot = self._project(g_3d, q_l, q_r)
        st["exp_avg_sq"].lerp_(g_rot.square(), 1.0 - b2)
        bc1 = 1.0 - b1 ** step_t
        bc2 = 1.0 - b2 ** step_t
        m_rot = self._project(st["exp_avg"] / bc1, q_l, q_r)
        u_rot = m_rot / ((st["exp_avg_sq"] / bc2).sqrt() + eps)
        return self._project_back(u_rot, q_l, q_r)

    @torch.no_grad()
    def step(self, lr_t: float) -> None:
        self.step_count += 1
        step_t = self.step_count
        wd = self.weight_decay
        for ((m, _n, role), ps), g_blocks in zip(self.groups.items(), self.block_states, strict=True):
            grad = torch.stack([p.grad.float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32) for p in ps])
            w_stack = torch.stack([p.detach() for p in ps])
            if role == "qkv" and len(g_blocks) == 3:
                parts = grad.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-2)
                upd = torch.cat([self._step_subblock(g, st, step_t) for g, st in zip(parts, g_blocks)], dim=-2).to(w_stack.dtype)
            elif role == "dpc_qkv" and len(g_blocks) == 5:
                parts = grad.split(self.dpc_delta_dim, dim=-2)
                upd = torch.cat([self._step_subblock(g, st, step_t) for g, st in zip(parts, g_blocks)], dim=-2).to(w_stack.dtype)
            else:
                upd = self._step_subblock(grad, g_blocks[0], step_t).to(w_stack.dtype)

            if self.cautious_wd and wd > 0.0:
                wd_mask = ((upd * w_stack) > 0).to(w_stack.dtype)
                torch._foreach_add_(ps, (w_stack * wd_mask).unbind(), alpha=-wd * lr_t)
            elif wd > 0.0:
                torch._foreach_mul_(ps, 1.0 - wd * lr_t)
            torch._foreach_add_(ps, upd.unbind(), alpha=-lr_t)

    def total_flops(self, steps: int) -> int:
        if steps <= 0:
            return 0
        n_qr = steps // self.precondition_frequency
        total_f = 0.0
        for ((_, _, _), ps), g_blocks in zip(self.groups.items(), self.block_states, strict=True):
            b = len(ps)
            for st in g_blocks:
                m, n = st["m"], st["n"]
                step_f = 10.0 * m * n
                qr_f = eigh_f = 0.0
                if st["use_l"]:
                    step_f += 8.0 * m * m * n
                    qr_f += (16.0 / 3.0) * (m ** 3)
                    eigh_f += 9.0 * (m ** 3)
                if st["use_r"]:
                    step_f += 8.0 * n * n * m
                    qr_f += (16.0 / 3.0) * (n ** 3)
                    eigh_f += 9.0 * (n ** 3)
                total_f += b * (steps * step_f + n_qr * qr_f + eigh_f)
        return int(round(total_f))

    def state_dict(self) -> dict[str, Any]:
        return {
            "step_count": self.step_count,
            "blocks": [
                [
                    {
                        "sub_name": st["sub_name"],
                        "exp_avg": st["exp_avg"].detach().cpu(),
                        "exp_avg_sq": st["exp_avg_sq"].detach().cpu(),
                        "L": st["L"].detach().cpu() if st["L"] is not None else None,
                        "R": st["R"].detach().cpu() if st["R"] is not None else None,
                        "Q_L": st["Q_L"].detach().cpu() if st["Q_L"] is not None else None,
                        "Q_R": st["Q_R"].detach().cpu() if st["Q_R"] is not None else None,
                    }
                    for st in g_blocks
                ]
                for g_blocks in self.block_states
            ],
        }

    def load_state_dict(self, sd: dict[str, Any], device: str) -> None:
        self.step_count = int(sd["step_count"])
        for g_blocks, ser_g in zip(self.block_states, sd["blocks"], strict=True):
            for st, ser in zip(g_blocks, ser_g, strict=True):
                st["exp_avg"].copy_(ser["exp_avg"].to(device))
                st["exp_avg_sq"].copy_(ser["exp_avg_sq"].to(device))
                if st["L"] is not None and ser["L"] is not None:
                    st["L"].copy_(ser["L"].to(device))
                if st["R"] is not None and ser["R"] is not None:
                    st["R"].copy_(ser["R"].to(device))
                st["Q_L"] = ser["Q_L"].to(device) if ser["Q_L"] is not None else None
                st["Q_R"] = ser["Q_R"].to(device) if ser["Q_R"] is not None else None


# ---------------------------------------------------------------------------
# Unified MegaFusionOptimizer (opt_2d="soap" | "normuon", expert_ns_iters=5)
# ---------------------------------------------------------------------------

class MegaFusionOptimizer:
    """Unified optimizer: SOAP 2D (or NorMuon 2D) + NorMuon 3D NS-5 + Safe AdEMAMix + AdamW + MoME AdamW."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        opt_2d: str = "soap",
        batch: int = 64,
        # Matrix (NorMuon 3D + optional NorMuon 2D)
        lr_matrix: float = 0.013,
        wd_matrix: float = 0.025,
        ns_iters: int = 5,
        expert_ns_iters: int = 5,  # PR #251 breakthrough (-2.3 mBPB!)
        normuon_power: float = 0.25,
        cautious_wd: bool = True,
        # SOAP 2D (PR #248)
        lr_soap: float = 0.0014,
        wd_soap: float = 0.025,
        soap_betas: tuple[float, float] = (0.95, 0.95),
        soap_shampoo_beta: float = 0.95,
        soap_freq: int = 20,
        soap_max_dim: int = 4096,
        # Auxiliary / Embeddings / Sparse tables / MoME
        lr_tokens: float = 0.008,
        lr_pairs: float = 0.008,
        lr_head: float = 0.0016,
        lr_scalar: float = 0.006,
        lr_mome: float = 0.06,
        wd_tokens: float = 0.0,
        wd_pairs: float = 0.03,
        wd_head: float = 0.015,
        wd_ve: float = 0.01,
        wd_mome: float = 0.02,
        # Schedule & AdEMAMix
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 30,
        ramp: int = 800,
        decay_frac: float = 0.40,
        decay_shape: str = "sqrt",
        floor: float = 0.005,
        use_ademamix: bool = True,
        ademamix_alpha: float = 3.0,
        ademamix_beta3: float = 0.995,
        ademamix_t_frac: float = 0.25,
    ):
        if opt_2d not in ("soap", "normuon"):
            raise ValueError(f"Unknown opt_2d: {opt_2d}")
        self.opt_2d = opt_2d
        self.lr_matrix = lr_matrix
        self.wd_matrix = wd_matrix
        self.ns_iters = ns_iters
        self.expert_ns_iters = expert_ns_iters
        self.normuon_power = normuon_power
        self.cautious_wd = cautious_wd
        self.lr_soap = lr_soap
        self.warmup = warmup
        self.ramp = ramp
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.use_ademamix = use_ademamix

        cfg = model.config
        self.q_dim = cfg.attn_dim
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim
        self.dpc_delta_dim = cfg.dpc_heads * cfg.dpc_head_dim
        self.beta2 = beta2_base ** (batch / beta2_ref_batch)
        is_cuda = next(model.parameters()).is_cuda

        trunk_2d, experts_3d, amix_groups, adam_groups, mome_groups = split_megafusion_params(
            model,
            lr_tokens=lr_tokens,
            lr_pairs=lr_pairs,
            lr_head=lr_head,
            lr_scalar=lr_scalar,
            lr_mome=lr_mome,
            wd_tokens=wd_tokens,
            wd_pairs=wd_pairs,
            wd_head=wd_head,
            wd_ve=wd_ve,
            wd_mome=wd_mome,
            use_ademamix=use_ademamix,
        )
        verify_partition_integrity(model, trunk_2d, experts_3d, amix_groups, adam_groups, mome_groups)

        self._trunk_2d_named = list(trunk_2d)
        self._experts_3d_named = list(experts_3d)

        self.ademamix = (
            SafeAdEMAMixOptim(
                amix_groups,
                beta1=0.9,
                beta2=self.beta2,
                beta3=ademamix_beta3,
                alpha=ademamix_alpha,
                t_alpha_beta3_frac=ademamix_t_frac,
            )
            if (use_ademamix and amix_groups)
            else None
        )
        self.adam = torch.optim.AdamW(adam_groups, betas=(0.9, self.beta2), fused=is_cuda) if adam_groups else None
        self.mome_adam = (
            torch.optim.AdamW(mome_groups, betas=(0.8, 0.995), eps=1e-10, fused=is_cuda)
            if mome_groups
            else None
        )

        # 2D trunk: SOAP 2D or NorMuon 2D
        if opt_2d == "soap":
            self.soap_2d: SOAP2DTrunk | None = SOAP2DTrunk(
                trunk_2d,
                self.q_dim,
                self.kv_dim,
                self.dpc_delta_dim,
                lr=lr_soap,
                betas=soap_betas,
                shampoo_beta=soap_shampoo_beta,
                weight_decay=wd_soap,
                precondition_frequency=soap_freq,
                max_precond_dim=soap_max_dim,
                cautious_wd=cautious_wd,
            )
            self.groups_2d: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
            self.buf_2d: list[torch.Tensor] = []
            self.rv_2d: list[torch.Tensor] = []
        else:
            self.soap_2d = None
            self.groups_2d = {}
            for name, p in trunk_2d:
                role = _trunk_2d_role(name)
                self.groups_2d.setdefault((p.shape[0], p.shape[1], role), []).append(p)
            self.buf_2d = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups_2d.items()]
            self.rv_2d = [
                ps[0].new_zeros(len(ps), 1, n) if role in ("shared_up", "latent_down") else ps[0].new_zeros(len(ps), m, 1)
                for (m, n, role), ps in self.groups_2d.items()
            ]

        # 3D MoE experts: grouped by (E_l, m, n, role) -> supports Tapered MoE natively!
        self.groups_3d: dict[tuple[int, int, int, str], list[torch.nn.Parameter]] = {}
        for name, p in experts_3d:
            role = "exp_up" if name.endswith(".w_up") else "exp_down"
            self.groups_3d.setdefault((p.shape[0], p.shape[1], p.shape[2], role), []).append(p)
        self.buf_3d = [ps[0].new_zeros(len(ps) * e, m, n) for (e, m, n, _), ps in self.groups_3d.items()]
        self.rv_3d = [
            ps[0].new_zeros(len(ps) * e, 1, n) if role == "exp_up" else ps[0].new_zeros(len(ps) * e, m, 1)
            for (e, m, n, role), ps in self.groups_3d.items()
        ]

    def _compute_normuon_update(
        self,
        grad: torch.Tensor,
        w_stack: torch.Tensor,
        buf: torch.Tensor,
        rv: torch.Tensor,
        role: str,
        beta: float,
        lr: float,
        iters: int,
        is_exp: bool,
    ):
        m, n = grad.shape[-2], grad.shape[-1]
        active = grad.ne(0).any(dim=(-2, -1), keepdim=True) if is_exp else None
        dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
        denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
        mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
        new_buf = buf.lerp(grad, 1.0 - mom)
        buf.copy_(torch.where(active, new_buf, buf) if active is not None else new_buf)
        upd_in = grad.lerp(buf, mom)

        if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
            q_g, k_g, v_g = upd_in.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-2)
            q1, q2 = q_g.chunk(2, dim=-2)
            q_o = torch.cat((_ortho_ns(q1, iters), _ortho_ns(q2, iters)), dim=-2)
            update = torch.cat((q_o, _ortho_ns(k_g, iters), _ortho_ns(v_g, iters)), dim=-2)
        elif role == "dpc_qkv" and m == 5 * self.dpc_delta_dim:
            parts = upd_in.split(self.dpc_delta_dim, dim=-2)
            update = torch.cat([_ortho_ns(pt, iters) for pt in parts], dim=-2)
        else:
            update = _ortho_ns(upd_in, iters)

        step_scale = lr * max(1.0, math.sqrt(m / n))
        if role in ("shared_up", "latent_down", "exp_up"):
            stat = grad.square().mean(dim=-2, keepdim=True)
            floor_v = stat.mean(dim=-1, keepdim=True) * 1e-4
        else:
            stat = grad.square().mean(dim=-1, keepdim=True)
            floor_v = stat.mean(dim=-2, keepdim=True) * 1e-4
        new_rv = rv.lerp(stat, 0.05)
        rv.copy_(torch.where(active, new_rv, rv) if active is not None else new_rv)

        target = update.norm(dim=(-2, -1), keepdim=True)
        if step_scale > 0.0:
            w_norm = w_stack.norm(dim=(-2, -1), keepdim=True)
            limit = w_norm * (0.02 / step_scale)
            target = torch.where(limit > 0, target.minimum(limit), target)
        denom = rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
        update = update / denom
        update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
        if active is not None:
            update = torch.where(active, update, torch.zeros_like(update))
        return update, step_scale, active

    @torch.no_grad()
    def step(self, i: int, steps: int) -> float:
        scale = lr_wsd_scale(i, steps, self.warmup, self.decay_frac, self.decay_shape, self.floor)

        for opt_sub in (self.adam, self.mome_adam):
            if opt_sub is not None:
                for g in opt_sub.param_groups:
                    g["lr"] = g["peak"] * scale
                opt_sub.step()

        if self.ademamix is not None:
            for g in self.ademamix.param_groups:
                g["lr"] = g["peak"] * scale
            self.ademamix.step(steps)

        beta = min(0.95, 0.85 + i / max(1, self.ramp))
        lr_3d = self.lr_matrix * scale

        # 1) 2D Trunk (SOAP 2D or NorMuon 2D)
        if self.soap_2d is not None:
            self.soap_2d.step(self.lr_soap * scale)
        else:
            for buf, rv, ((_m, _n, role), ps) in zip(self.buf_2d, self.rv_2d, self.groups_2d.items(), strict=True):
                grad = torch.stack([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps])
                w_stack = torch.stack([p.detach() for p in ps])
                update, step_scale, _ = self._compute_normuon_update(
                    grad, w_stack, buf, rv, role, beta, lr_3d, self.ns_iters, is_exp=False
                )
                if self.cautious_wd and self.wd_matrix > 0.0:
                    wd_mask = ((update * w_stack) > 0).to(w_stack.dtype)
                    torch._foreach_add_(ps, (w_stack * wd_mask).unbind(), alpha=-self.wd_matrix * lr_3d)
                elif self.wd_matrix > 0.0:
                    torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr_3d)
                torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)

        # 2) Native 3D MoE experts -> NorMuon 3D (NS-5)
        for buf, rv, ((_e, _m, _n, role), ps) in zip(self.buf_3d, self.rv_3d, self.groups_3d.items(), strict=True):
            grad = torch.cat([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps], dim=0)
            w_stack = torch.cat([p.detach() for p in ps], dim=0)
            update, step_scale, active = self._compute_normuon_update(
                grad, w_stack, buf, rv, role, beta, lr_3d, self.expert_ns_iters, is_exp=True
            )
            if self.cautious_wd and self.wd_matrix > 0.0:
                wd_mask = (((update * w_stack) > 0) & active).to(w_stack.dtype)
                torch._foreach_add_(ps, (w_stack * wd_mask).chunk(len(ps), dim=0), alpha=-self.wd_matrix * lr_3d)
            elif self.wd_matrix > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr_3d)
            torch._foreach_add_(ps, update.chunk(len(ps), dim=0), alpha=-step_scale)

        return self.lr_soap * scale if self.soap_2d is not None else lr_3d

    def total_flops(self, steps: int) -> int:
        total = 0
        if self.soap_2d is not None:
            total += self.soap_2d.total_flops(steps)
        else:
            per_2d = 0
            for (m, n, role), ps in self.groups_2d.items():
                if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                    per_2d += len(ps) * (2 * _ns_cost(self.q_dim // 2, n, self.ns_iters) + 2 * _ns_cost(self.kv_dim, n, self.ns_iters))
                elif role == "dpc_qkv" and m == 5 * self.dpc_delta_dim:
                    per_2d += len(ps) * 5 * _ns_cost(self.dpc_delta_dim, n, self.ns_iters)
                else:
                    per_2d += len(ps) * _ns_cost(m, n, self.ns_iters)
            total += per_2d * steps

        per_3d = 0
        for (e, m, n, _), ps in self.groups_3d.items():
            per_3d += len(ps) * e * _ns_cost(m, n, self.expert_ns_iters)
        total += per_3d * steps

        if self.ademamix is not None:
            total += 8 * self.ademamix.num_params() * steps
        # Both optimizers use dense AdamW state even for sparse lookups.
        for sub in (self.adam, self.mome_adam):
            if sub is not None:
                total += 16 * steps * sum(p.numel() for g in sub.param_groups for p in g["params"])
        return total

    def param_summary(self) -> dict[str, int]:
        return {
            "trunk_2d": sum(p.numel() for _, p in self._trunk_2d_named),
            "experts_3d": sum(p.numel() for _, p in self._experts_3d_named),
            "aux_ademamix": self.ademamix.num_params() if self.ademamix is not None else 0,
            "aux_adamw": sum(p.numel() for g in self.adam.param_groups for p in g["params"]) if self.adam is not None else 0,
            "mome_adamw": sum(p.numel() for g in self.mome_adam.param_groups for p in g["params"]) if self.mome_adam is not None else 0,
        }

    @staticmethod
    def _clone_cpu(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().clone()
        if isinstance(obj, dict):
            return {k: MegaFusionOptimizer._clone_cpu(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [MegaFusionOptimizer._clone_cpu(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(MegaFusionOptimizer._clone_cpu(v) for v in obj)
        return obj

    def state_dict(self) -> dict[str, Any]:
        return {
            "opt_2d": self.opt_2d,
            "adam": self._clone_cpu(self.adam.state_dict()) if self.adam is not None else None,
            "mome_adam": self._clone_cpu(self.mome_adam.state_dict()) if self.mome_adam is not None else None,
            "ademamix": self._clone_cpu(self.ademamix.state_dict()) if self.ademamix is not None else None,
            "soap_2d": self._clone_cpu(self.soap_2d.state_dict()) if self.soap_2d is not None else None,
            "buf_2d": [b.detach().cpu().clone() for b in self.buf_2d],
            "rv_2d": [b.detach().cpu().clone() for b in self.rv_2d],
            "buf_3d": [b.detach().cpu().clone() for b in self.buf_3d],
            "rv_3d": [b.detach().cpu().clone() for b in self.rv_3d],
        }

    def load_state_dict(self, sd: dict[str, Any], device: str) -> None:
        if self.adam is not None and sd.get("adam") is not None:
            self.adam.load_state_dict(sd["adam"])
        if self.mome_adam is not None and sd.get("mome_adam") is not None:
            self.mome_adam.load_state_dict(sd["mome_adam"])
        if self.ademamix is not None and sd.get("ademamix") is not None:
            self.ademamix.load_state_dict(sd["ademamix"], device)
        if self.soap_2d is not None and sd.get("soap_2d") is not None:
            self.soap_2d.load_state_dict(sd["soap_2d"], device)
        for dst, src in zip(self.buf_2d, sd.get("buf_2d", []), strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.rv_2d, sd.get("rv_2d", []), strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.buf_3d, sd.get("buf_3d", []), strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.rv_3d, sd.get("rv_3d", []), strict=True):
            dst.copy_(src.to(device))
