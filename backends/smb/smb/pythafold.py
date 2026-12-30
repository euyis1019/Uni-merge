"""PythaFold (Zero-Gram Subspace-Constrained Foldable Pythagorean Block Transport) for SMB.

Unifies three capabilities that linear Gram-based merging cannot achieve:
  1. 0 GB FP32 Gram Storage & Zero O(d^3) Eigendecomposition:
     Operates directly on small unlabeled prompt batches block-by-block with single-GPU VRAM.
  2. Intra-Block Nonlinear Coupling & Unlocked MoE Joint Routing:
     Jointly adapts Attention / GatedDeltaNet / SwiGLU / ViT / 1D RMSNorms / MoE Top-K Routers
     (both nn.Linear and custom 2D router parameters) + packed 3D MoE experts [E, d_out, d_in]
     inside the clean expert-induced subspace via mid-block + full-block asymmetric Pythagorean
     scale-decoupled loss (L_PD+) with automatic general-anchor calibration kappa_PD.
  3. 100% Pollution-Proof & Algebraically Foldable into Native BF16 Weights:
     Stage-1 Marchenko-Pastur structural rank gate + cosine clone dedup assigns exact zero
     weight/basis to isotropic noise and preserves exact clone invariance; post-optimization
     fold-back produces standard HF weights with 0 inference overhead and verified fold parity.
"""
from __future__ import annotations

import math
import statistics as st
import time
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cads_settings import GENERAL_ROLE
from .common import event, finite
from .invspec import EPS, normalized_weight_gram
from .pythafold_settings import DEFAULT_PYTHAFOLD, default_settings, resolve_settings, validate_settings


# ---------------------------------------------------------------------------
# 1. Stage-1 Gram-Free Quadruple-Invariant Measure & Subspace Basis
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_matrix_invariant_weights(
    deltas: torch.Tensor,
    *,
    use_struct_gate: bool = True,
    use_dedup: bool = True,
    energy_deadzone: float = 3.0,
    beta_energy: float = 0.0,
    inv_energy_min: float = 0.10,
    inv_energy_max: float = 25.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Gram-free quadruple-invariant expert measure (MP rank gate + dedup + optional deadzone-log energy)."""
    d = deltas.float()
    k, d_out, d_in = d.shape
    norms = d.flatten(1).norm(dim=1)
    active = norms > EPS
    if not bool(active.any()):
        z = torch.zeros(k, device=d.device, dtype=torch.float32)
        return z, z, z, 0.0

    if use_struct_gate and min(d_out, d_in) >= 64:
        proxies = normalized_weight_gram(d)
        p_frob_sq = proxies.square().sum(dim=(-2, -1)).clamp_min(EPS)
        mp_rank = float(d_out + d_in + 1) / (float(d_out * d_in) * p_frob_sq)
        q_gate = torch.where(active, ((0.80 - mp_rank) / 0.50).clamp(0.0, 1.0), torch.zeros_like(mp_rank))
    else:
        q_gate = active.to(torch.float32)
        mp_rank = torch.zeros(k, device=d.device, dtype=torch.float32)

    if use_dedup and k > 1:
        flat = d.flatten(1)
        u = flat / norms.clamp_min(EPS)[:, None]
        sim = (u @ u.T).clamp(0.0, 1.0).pow(4.0)
        sim.fill_diagonal_(1.0)
        clones = torch.ones_like(q_gate)
        for i in range(k):
            for j in range(i + 1, k):
                if float(sim[i, j].item()) > 0.9999 and torch.equal(d[i], d[j]):
                    clones[i] += 1.0
                    clones[j] += 1.0
        denom = (sim @ (q_gate / clones)).clamp_min(q_gate.clamp_min(EPS))
        pi_raw = torch.where(q_gate > 0.0, q_gate / (clones * denom), torch.zeros_like(q_gate))
    else:
        pi_raw = q_gate.clone()

    k_eff = float(pi_raw.sum().item())
    if k_eff <= EPS:
        z = torch.zeros(k, device=d.device, dtype=torch.float32)
        return z, q_gate, mp_rank, 0.0

    if float(beta_energy) <= 0.0:
        return pi_raw, q_gate, mp_rank, k_eff

    e_raw = norms.square() / float(d_out * d_in)
    clean_mask = q_gate > 0.1
    ref_e = e_raw[clean_mask].median().clamp_min(EPS) if bool(clean_mask.any()) else e_raw.median().clamp_min(EPS)
    ratio = (e_raw / ref_e).clamp_min(EPS)
    dz = max(float(energy_deadzone), 1.0)
    eff_ratio = torch.where(
        ratio > dz,
        1.0 + torch.log(ratio / dz),
        torch.where(ratio < 1.0 / dz, 1.0 / (1.0 + torch.log((1.0 / dz) / ratio)), torch.ones_like(ratio)),
    )
    inv_e = eff_ratio.pow(-float(beta_energy)).clamp(inv_energy_min, inv_energy_max)
    w_raw = pi_raw * inv_e
    w_sum = float(w_raw.sum().item())
    pi_inv = w_raw * (k_eff / max(w_sum, EPS))
    return pi_inv, q_gate, mp_rank, k_eff


@torch.no_grad()
def extract_expert_input_subspace(
    deltas: torch.Tensor,
    pi_inv: torch.Tensor,
    rank: int,
) -> torch.Tensor:
    """Compute orthonormal top-r right singular basis V_r^T of shape (r_eff, d_in)."""
    k, d_out, d_in = deltas.shape
    r_eff = min(int(rank), d_in, k * d_out)
    if r_eff <= 0:
        return torch.empty((0, d_in), device=deltas.device, dtype=torch.float32)

    d = deltas.float()
    norms = d.flatten(1).norm(dim=1).clamp_min(EPS)
    scales = torch.sqrt(pi_inv.clamp_min(0.0)) / norms
    stacked = (d * scales[:, None, None]).reshape(k * d_out, d_in)
    if d_in <= 512 or k * d_out <= 512:
        _, svals, vh = torch.linalg.svd(stacked, full_matrices=False)
        keep = min(r_eff, int((svals > 1e-7).sum().item()))
        if keep == 0:
            return torch.empty((0, d_in), device=deltas.device, dtype=torch.float32)
        return vh[:keep].contiguous()

    oversample = min(r_eff + 16, d_in)
    gen = torch.Generator(device=deltas.device)
    gen.manual_seed(12345 + d_in * 31 + d_out)
    omega = torch.randn((d_in, oversample), generator=gen, device=deltas.device, dtype=torch.float32)
    y = stacked @ omega
    for _ in range(2):
        z = stacked.T @ y
        q_basis, _ = torch.linalg.qr(z, mode='reduced')
        y = stacked @ q_basis
    z = stacked.T @ y
    q_basis, _ = torch.linalg.qr(z, mode='reduced')
    b_small = stacked @ q_basis
    _, svals, vh_small = torch.linalg.svd(b_small, full_matrices=False)
    keep = min(r_eff, int((svals > 1e-7).sum().item()))
    if keep == 0:
        return torch.empty((0, d_in), device=deltas.device, dtype=torch.float32)
    v_right_t = vh_small[:keep] @ q_basis.T
    q_final, _ = torch.linalg.qr(v_right_t.T, mode='reduced')
    return q_final.T.contiguous()


# ---------------------------------------------------------------------------
# 2. Algebraically Foldable Subspace-Constrained Modules (0 Inference Overhead)
# ---------------------------------------------------------------------------

def infer_channel_axis(sub_name: str) -> str:
    """Output-channel axis for expanding/head projections; input-channel axis for contracting ones."""
    leaf = sub_name.split('.')[-1]
    if leaf in ('down_proj', 'o_proj', 'out_proj', 'fc2', 'c_proj', 'linear_fc2', 'proj'):
        return 'in'
    return 'out'


class FoldableSubspaceLinear(nn.Module):
    """Exact foldable linear transport module strictly inside the expert-induced subspace:
        W_hat = W_init + sum_{k=1}^{K} diag_axis(c_k + g_k) * Delta_basis_k + B @ V_r^T
    """

    def __init__(
        self,
        w_init: torch.Tensor,
        delta_basis: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        v_right_t: torch.Tensor | None = None,
        chan_axis: str = 'out',
        use_scalar: bool = True,
        use_channel: bool = True,
        init_delta_norm2: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_out, self.d_in = w_init.shape
        self.k_active = int(delta_basis.shape[0])
        self.chan_axis = chan_axis
        self.use_scalar = bool(use_scalar) and self.k_active > 0
        self.use_channel = bool(use_channel) and self.k_active > 0
        self.lora_rank = int(v_right_t.shape[0]) if v_right_t is not None and v_right_t.numel() > 0 else 0
        self.init_delta_norm2 = max(float(init_delta_norm2), 1e-6)

        self.register_buffer('w_init', w_init.detach())
        if bias is not None:
            self.register_buffer('bias', bias.detach())
        else:
            self.bias = None
        self.register_buffer('delta_basis', delta_basis.detach())

        d_chan = self.d_out if chan_axis == 'out' else self.d_in
        if self.k_active > 0:
            reduce_dim = 2 if chan_axis == 'out' else 1
            chan_norm2 = delta_basis.float().square().sum(dim=reduce_dim)
            self.register_buffer('basis_chan_norm2', chan_norm2)
        else:
            self.register_buffer('basis_chan_norm2', torch.empty((0, d_chan), device=w_init.device))

        if self.use_scalar:
            self.c_scalar = nn.Parameter(torch.zeros((self.k_active,), device=w_init.device, dtype=torch.float32))
        else:
            self.c_scalar = None

        if self.use_channel:
            self.g_chan = nn.Parameter(torch.zeros((self.k_active, d_chan), device=w_init.device, dtype=torch.float32))
        else:
            self.g_chan = None

        if self.lora_rank > 0:
            assert v_right_t is not None
            self.register_buffer('v_right_t', v_right_t.detach().to(device=w_init.device, dtype=w_init.dtype))
            self.b_scale = math.sqrt(self.init_delta_norm2 / max(float(self.d_out * self.lora_rank), 1.0))
            self.b_lowrank = nn.Parameter(
                torch.zeros((self.d_out, self.lora_rank), device=w_init.device, dtype=torch.float32)
            )
        else:
            self.v_right_t = None
            self.b_scale = 0.0
            self.b_lowrank = None

    def _coeffs(self) -> torch.Tensor | None:
        if self.c_scalar is not None and self.g_chan is not None:
            return self.c_scalar[:, None] + self.g_chan
        if self.c_scalar is not None:
            return self.c_scalar[:, None]
        if self.g_chan is not None:
            return self.g_chan
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xd = x if x.dtype == self.w_init.dtype else x.to(self.w_init.dtype)
        y = F.linear(xd, self.w_init, self.bias)

        coeffs = self._coeffs()
        if coeffs is not None:
            if self.chan_axis == 'out':
                for k in range(self.k_active):
                    yk = F.linear(xd, self.delta_basis[k])
                    y = y + yk * coeffs[k].to(xd.dtype)
            else:
                for k in range(self.k_active):
                    xk = xd * coeffs[k].to(xd.dtype)
                    y = y + F.linear(xk, self.delta_basis[k])

        if self.lora_rank > 0 and self.v_right_t is not None and self.b_lowrank is not None:
            proj = F.linear(xd, self.v_right_t)
            y = y + F.linear(proj, (self.b_lowrank * self.b_scale).to(xd.dtype))

        return y if y.dtype == orig_dtype else y.to(orig_dtype)

    def trust_penalty(self) -> torch.Tensor:
        pen = torch.zeros((), device=self.w_init.device, dtype=torch.float32)
        coeffs = self._coeffs()
        if coeffs is not None:
            pen = pen + (coeffs.square() * self.basis_chan_norm2).sum()
        if self.b_lowrank is not None:
            pen = pen + self.b_lowrank.square().sum() * (self.b_scale * self.b_scale)
        return pen / self.init_delta_norm2

    @torch.no_grad()
    def folded_weight(self) -> torch.Tensor:
        w = self.w_init.float().clone()
        coeffs = self._coeffs()
        if coeffs is not None:
            if self.chan_axis == 'out':
                for k in range(self.k_active):
                    c = coeffs[k]
                    scale = c[:, None] if c.ndim == 1 and c.shape[0] == self.d_out else c
                    w.add_(self.delta_basis[k].float() * scale)
            else:
                for k in range(self.k_active):
                    c = coeffs[k]
                    scale = c[None, :] if c.ndim == 1 and c.shape[0] == self.d_in else c
                    w.add_(self.delta_basis[k].float() * scale)
        if self.b_lowrank is not None and self.v_right_t is not None:
            w.addmm_(self.b_lowrank.float() * self.b_scale, self.v_right_t.float())
        return w.to(self.w_init.dtype)


class _FoldableMoECombineFn(torch.autograd.Function):
    """Memory-optimal differentiable combination for packed 3D MoE weights [E, d_out, d_in]."""

    @staticmethod
    def forward(ctx: Any, w_init: torch.Tensor, basis: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
        out = w_init.float().clone()
        for k in range(int(basis.shape[0])):
            out.addcmul_(basis[k].float(), coeffs[k, :, None, None])
        ctx.save_for_backward(basis)
        return out.to(w_init.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (basis,) = ctx.saved_tensors
        k_act, e_num = int(basis.shape[0]), int(basis.shape[1])
        grad_coeffs = torch.zeros((k_act, e_num), device=grad_out.device, dtype=torch.float32)
        g_f = grad_out.float()
        e_hit = g_f.abs().amax(dim=(-2, -1)) > 0.0
        if bool(e_hit.any()):
            g_hit = g_f[e_hit]
            for k in range(k_act):
                grad_coeffs[k, e_hit] = (g_hit * basis[k, e_hit].float()).sum(dim=(-2, -1))
        return None, None, grad_coeffs


class FoldableSubspaceMoEParam(nn.Module):
    """Exact foldable 3D MoE expert parameter parametrization strictly inside the per-slice expert span."""

    def __init__(
        self,
        delta_basis: torch.Tensor,
        init_delta_norm2: float,
        *,
        use_scalar: bool = True,
        use_expert_scale: bool = True,
    ) -> None:
        super().__init__()
        self.k_active = int(delta_basis.shape[0])
        self.num_experts = int(delta_basis.shape[1])
        self.use_scalar = bool(use_scalar) and self.k_active > 0
        self.use_expert_scale = bool(use_expert_scale) and self.k_active > 0
        self.init_delta_norm2 = max(float(init_delta_norm2), 1e-6)
        self.register_buffer('delta_basis', delta_basis.detach())
        slice_norm2 = delta_basis.float().square().sum(dim=(-2, -1))
        self.register_buffer('basis_slice_norm2', slice_norm2)
        self.c_scalar = (
            nn.Parameter(torch.zeros((self.k_active,), device=delta_basis.device, dtype=torch.float32))
            if self.use_scalar
            else None
        )
        self.g_expert = (
            nn.Parameter(torch.zeros((self.k_active, self.num_experts), device=delta_basis.device, dtype=torch.float32))
            if self.use_expert_scale
            else None
        )

    def _coeffs(self) -> torch.Tensor | None:
        if self.c_scalar is not None and self.g_expert is not None:
            return self.c_scalar[:, None] + self.g_expert
        if self.c_scalar is not None:
            return self.c_scalar[:, None].expand(self.k_active, self.num_experts)
        if self.g_expert is not None:
            return self.g_expert
        return None

    def forward(self, w_init: torch.Tensor) -> torch.Tensor:
        coeffs = self._coeffs()
        if coeffs is None or self.k_active == 0:
            return w_init
        return _FoldableMoECombineFn.apply(w_init, self.delta_basis, coeffs)

    def trust_penalty(self) -> torch.Tensor:
        coeffs = self._coeffs()
        if coeffs is None or self.k_active == 0:
            return torch.zeros((), device=self.delta_basis.device, dtype=torch.float32)
        return (coeffs.square() * self.basis_slice_norm2).sum() / self.init_delta_norm2


class FoldableNormParametrization(nn.Module):
    """Exact foldable 1D norm weight transport strictly inside the expert span."""

    def __init__(self, delta_basis: torch.Tensor, init_delta_norm2: float) -> None:
        super().__init__()
        self.k_active = int(delta_basis.shape[0])
        self.init_delta_norm2 = max(float(init_delta_norm2), 1e-6)
        self.register_buffer('delta_basis', delta_basis.detach())
        self.c_scalar = nn.Parameter(torch.zeros((self.k_active,), device=delta_basis.device, dtype=torch.float32))

    def forward(self, w_init: torch.Tensor) -> torch.Tensor:
        delta = (self.c_scalar[:, None] * self.delta_basis.float()).sum(dim=0)
        return (w_init.float() + delta).to(w_init.dtype)

    def trust_penalty(self) -> torch.Tensor:
        delta = (self.c_scalar[:, None] * self.delta_basis.float()).sum(dim=0)
        return delta.square().sum() / self.init_delta_norm2


class FoldableSubspaceParam2D(nn.Module):
    """Exact foldable 2D custom-module parameter parametrization (e.g. custom MoE Top-K router weights)."""

    def __init__(
        self,
        delta_basis: torch.Tensor,
        init_delta_norm2: float,
        *,
        use_scalar: bool = True,
        use_channel: bool = True,
    ) -> None:
        super().__init__()
        self.k_active = int(delta_basis.shape[0])
        self.d_out = int(delta_basis.shape[1])
        self.use_scalar = bool(use_scalar) and self.k_active > 0
        self.use_channel = bool(use_channel) and self.k_active > 0
        self.init_delta_norm2 = max(float(init_delta_norm2), 1e-6)
        self.register_buffer('delta_basis', delta_basis.detach())
        self.register_buffer('basis_row_norm2', delta_basis.float().square().sum(dim=2))
        self.c_scalar = (
            nn.Parameter(torch.zeros((self.k_active,), device=delta_basis.device, dtype=torch.float32))
            if self.use_scalar
            else None
        )
        self.g_chan = (
            nn.Parameter(torch.zeros((self.k_active, self.d_out), device=delta_basis.device, dtype=torch.float32))
            if self.use_channel
            else None
        )

    def _coeffs(self) -> torch.Tensor | None:
        if self.c_scalar is not None and self.g_chan is not None:
            return self.c_scalar[:, None] + self.g_chan
        if self.c_scalar is not None:
            return self.c_scalar[:, None].expand(self.k_active, self.d_out)
        if self.g_chan is not None:
            return self.g_chan
        return None

    def forward(self, w_init: torch.Tensor) -> torch.Tensor:
        coeffs = self._coeffs()
        if coeffs is None or self.k_active == 0:
            return w_init
        out = w_init.float().clone()
        for k in range(self.k_active):
            out.addcmul_(self.delta_basis[k].float(), coeffs[k, :, None])
        return out.to(w_init.dtype)

    def trust_penalty(self) -> torch.Tensor:
        coeffs = self._coeffs()
        if coeffs is None or self.k_active == 0:
            return torch.zeros((), device=self.delta_basis.device, dtype=torch.float32)
        return (coeffs.square() * self.basis_row_norm2).sum() / self.init_delta_norm2


@torch.no_grad()
def compute_moe_3d_invariant_init_and_basis(
    w0: torch.Tensor,
    deltas: torch.Tensor,
    *,
    w_init_ext: torch.Tensor | None = None,
    use_struct_gate: bool = True,
    use_dedup: bool = True,
    basis_mode: str = 'uncentered',
    basis_norm_cap: float = 6.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Per-routed-expert quadruple-invariant Stage-1 init & clean basis for packed 3D MoE tensors."""
    k_total, e_num, d_out, d_in = deltas.shape
    dev = deltas.device

    pi_slice = torch.zeros((k_total, e_num), device=dev, dtype=torch.float32)
    q_slice = torch.zeros((k_total, e_num), device=dev, dtype=torch.float32)
    k_eff_slices: list[float] = []

    for e in range(e_num):
        de = deltas[:, e].float()
        pi_e, q_e, _, ke = compute_matrix_invariant_weights(
            de, use_struct_gate=use_struct_gate, use_dedup=use_dedup, beta_energy=0.0
        )
        pi_slice[:, e] = pi_e
        q_slice[:, e] = q_e
        if ke > EPS:
            k_eff_slices.append(ke)

    if w_init_ext is not None:
        w_init = w_init_ext.float().clone()
    else:
        pi_sum = pi_slice.sum(dim=0)
        w_norm = torch.where(
            pi_sum[None, :] > EPS,
            pi_slice / pi_sum.clamp_min(EPS)[None, :],
            torch.zeros_like(pi_slice),
        )
        w_init = w0.float().clone()
        for k in range(k_total):
            if float(w_norm[k].abs().max().item()) > 0.0:
                w_init.addcmul_(deltas[k].float(), w_norm[k, :, None, None])

    q_mean = q_slice.mean(dim=1)
    q_max = q_slice.max(dim=1).values
    clean_idxs: list[int] = []
    for i in range(k_total):
        if float(q_max[i].item()) <= 1e-4:
            continue
        if use_dedup and any(torch.equal(deltas[i], deltas[j]) for j in clean_idxs):
            continue
        clean_idxs.append(i)

    if clean_idxs:
        d_init = w_init - w0.float()
        if float(basis_norm_cap) > 1.0 and len(clean_idxs) > 1:
            c_norms = torch.tensor(
                [max(float(deltas[i].float().norm().item()), EPS) for i in clean_idxs],
                device=dev,
                dtype=torch.float32,
            )
            hi_s = float(basis_norm_cap)
            med_n = float(c_norms.median().item())
            max_n = float(c_norms.max().item())
            if max_n > 6.0 * max(med_n, EPS):
                lo_s = 1.0 / hi_s
                b_scales = [max(min(med_n / float(c_norms[j].item()), hi_s), lo_s) for j in range(len(clean_idxs))]
            else:
                ref_n = float(c_norms.square().mean().sqrt().item())
                b_scales = [max(min(ref_n / float(c_norms[j].item()), hi_s), 1.0) for j in range(len(clean_idxs))]
        else:
            b_scales = [1.0] * len(clean_idxs)

        basis_list = []
        sum_d2 = 0.0
        for j, i in enumerate(clean_idxs):
            di_f = deltas[i].float()
            bi = (b_scales[j] * q_slice[i, :, None, None]) * ((di_f - d_init) if basis_mode == 'centered' else di_f)
            sum_d2 += float(bi.square().sum().item())
            basis_list.append(bi.to(out_dtype))
        basis = torch.stack(basis_list, dim=0)
        ref_d2 = max(sum_d2, float(d_init.square().sum().item()), 1e-6)
    else:
        basis = torch.empty((0, e_num, d_out, d_in), device=dev, dtype=out_dtype)
        ref_d2 = 1.0

    if k_eff_slices:
        active_e = pi_slice.sum(dim=0) > EPS
        pi_agg = pi_slice[:, active_e].mean(dim=1)
        q_agg = q_slice[:, active_e].mean(dim=1)
        k_eff_med = float(st.median(k_eff_slices))
    else:
        pi_agg = torch.zeros(k_total, device=dev, dtype=torch.float32)
        q_agg = q_mean
        k_eff_med = 0.0

    return w_init.to(out_dtype), basis, pi_agg, q_agg, k_eff_med, ref_d2


def _set_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parts = dotted_name.split('.')
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _get_submodule(root: nn.Module, dotted_name: str) -> nn.Module:
    cur = root
    for p in dotted_name.split('.'):
        cur = getattr(cur, p)
    return cur


def _tree_to_device(val: Any, device: torch.device) -> Any:
    if isinstance(val, torch.Tensor):
        return val.to(device)
    if isinstance(val, tuple):
        return tuple(_tree_to_device(v, device) for v in val)
    if isinstance(val, list):
        return [_tree_to_device(v, device) for v in val]
    if isinstance(val, dict):
        return {k: _tree_to_device(v, device) for k, v in val.items()}
    return val


def _is_cpu_pinned_param(layer_mod: nn.Module, p_name: str, param: torch.Tensor, device: torch.device) -> bool:
    if '.ple_embedding.ngram_embedding' in p_name or param.numel() > 500_000_000:
        return True
    if device.type == 'cuda' and param.device.type == 'cpu':
        mod_path = p_name.rsplit('.', 1)[0] if '.' in p_name else ''
        if mod_path:
            try:
                sub = _get_submodule(layer_mod, mod_path)
                if getattr(sub, '_smb_cpu_pinned', False):
                    return True
            except AttributeError:
                pass
    return False


def call_block_with_mid(
    layer: nn.Module,
    hidden: torch.Tensor,
    meta: dict[str, Any],
    *,
    capture_mid: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Invoke a decoder or vision block and optionally capture differentiable mid-block state."""
    from torch.nn.utils import parametrize

    mid_box: list[torch.Tensor] = []
    hk = None
    if capture_mid:
        mid_mod = (
            getattr(layer, 'pre_feedforward_layernorm', None)
            or getattr(layer, 'post_attention_layernorm', None)
            or getattr(layer, 'norm2', None)
            or getattr(layer, 'mlp', None)
        )
        if mid_mod is not None:
            def _mid_pre(_mod, inp):
                if inp and isinstance(inp[0], torch.Tensor):
                    mid_box.append(inp[0])
            hk = mid_mod.register_forward_pre_hook(_mid_pre)

    if 'raw_kw' in meta:
        rkw = _tree_to_device(meta['raw_kw'], hidden.device)
        try:
            with parametrize.cached():
                out = layer(hidden, **rkw)
        finally:
            if hk is not None:
                hk.remove()
        out_t = out[0] if isinstance(out, tuple) else out
        return out_t, (mid_box[0] if mid_box else None)

    if 'cu_seqlens' in meta:
        v_kw: dict[str, Any] = {'cu_seqlens': meta['cu_seqlens'].to(hidden.device)}
        if meta.get('position_embeddings') is not None:
            v_kw['position_embeddings'] = tuple(t.to(hidden.device) for t in meta['position_embeddings'])
        try:
            with parametrize.cached():
                out = layer(hidden, **v_kw)
        finally:
            if hk is not None:
                hk.remove()
        out_t = out[0] if isinstance(out, tuple) else out
        return out_t, (mid_box[0] if mid_box else None)

    kwargs: dict[str, Any] = {}
    layer_type = getattr(layer, 'layer_type', None)
    if layer_type == 'linear_attention':
        if 'linear_attn_mask' in meta:
            kwargs['attention_mask'] = meta['linear_attn_mask']
    else:
        if 'causal_mask' in meta:
            kwargs['attention_mask'] = meta['causal_mask']
        elif 'attention_mask' in meta:
            kwargs['attention_mask'] = meta['attention_mask']
    for k in ('position_ids', 'cache_position', 'position_embeddings'):
        if k in meta and meta[k] is not None:
            kwargs[k] = _tree_to_device(meta[k], hidden.device)
    if 'attention_mask' in kwargs and isinstance(kwargs['attention_mask'], torch.Tensor):
        kwargs['attention_mask'] = kwargs['attention_mask'].to(hidden.device)

    try:
        with parametrize.cached():
            try:
                out = layer(hidden, use_cache=False, **kwargs)
            except TypeError:
                out = layer(hidden)
    finally:
        if hk is not None:
            hk.remove()
    out_t = out[0] if isinstance(out, tuple) else out
    return out_t, (mid_box[0] if mid_box else None)


def _rel_mse_loss(pred: torch.Tensor, target: torch.Tensor, ref_energy: float) -> torch.Tensor:
    diff = pred.float() - target.float()
    return diff.square().sum() / max(ref_energy, EPS)


# ---------------------------------------------------------------------------
# 3. Single-Block Nonlinear Functional Transport Engine
# ---------------------------------------------------------------------------

def transport_one_block(
    *,
    layer_mod: nn.Module,
    prefix: str,
    rd_base: Callable[[str], torch.Tensor],
    rd_exps: list[Callable[[str], torch.Tensor]],
    rd_init: Callable[[str], torch.Tensor] | None,
    exp_domains: list[str],
    h_cur_by_dom: dict[str, list[torch.Tensor]],
    h_base_by_dom: dict[str, list[torch.Tensor]],
    h_exp_by_idx: list[list[torch.Tensor]] | None,
    meta_by_dom: dict[str, list[dict[str, Any]]],
    device: torch.device,
    use_scalar: bool = True,
    use_channel: bool = True,
    lora_rank: int = 8,
    adapt_norms: bool = True,
    steps: int = 45,
    lr: float = 5e-3,
    scalar_lr_mult: float = 0.20,
    batch_per_dom: int = 4,
    mid_weight: float = 0.50,
    rho_gen: float = 0.35,
    eta_traj: float = 0.0,
    eta_gen: float = 0.0,
    loss_mode: str = 'proj_decoupled',
    gamma_orth: float = 1.0,
    auto_pd_gen_scale: bool = True,
    basis_mode: str = 'uncentered',
    basis_norm_cap: float = 6.0,
    trust_mu: float = 5e-4,
    use_struct_gate: bool = True,
    use_dedup: bool = True,
    init_energy_beta: float = 0.0,
    init_trust_cap: float = 0.0,
    offload_targets_cpu: bool = False,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], dict[str, list[torch.Tensor]], list[torch.Tensor] | None, list[list[torch.Tensor]] | None, dict[str, Any]]:
    """Run zero-Gram pollution-proof subspace-constrained foldable nonlinear transport on one block."""
    t0 = time.perf_counter()
    k_total = len(rd_exps)
    unique_doms = list(h_cur_by_dom.keys())
    layer_mod = layer_mod.to(device).eval()

    pinned_params = {
        p_name
        for p_name, param in layer_mod.named_parameters()
        if _is_cpu_pinned_param(layer_mod, p_name, param, device)
    }

    @torch.no_grad()
    def load_block(reader: Callable[[str], torch.Tensor]) -> None:
        for p_name, param in layer_mod.named_parameters():
            if p_name in pinned_params:
                continue
            full_key = f'{prefix}.{p_name}'
            param.data.copy_(reader(full_key).to(device=device, dtype=param.dtype))
        for b_name, buf in layer_mod.named_buffers():
            if '.ple_embedding.ngram_' in b_name:
                continue
            full_key = f'{prefix}.{b_name}'
            try:
                buf.data.copy_(reader(full_key).to(device=device, dtype=buf.dtype))
            except KeyError:
                pass

    linear_names = [nm for nm, mod in layer_mod.named_modules() if isinstance(mod, nn.Linear)]
    lin_weight_keys = {f'{nm}.weight' for nm in linear_names}
    custom_2d_param_names = [
        pn for pn, p in layer_mod.named_parameters()
        if p.ndim == 2 and pn not in lin_weight_keys and pn not in pinned_params and min(p.shape[0], p.shape[1]) >= 2
    ]
    moe_3d_param_names = [
        pn for pn, p in layer_mod.named_parameters()
        if p.ndim == 3 and pn not in lin_weight_keys and pn not in pinned_params and p.shape[0] >= 2 and min(p.shape[1], p.shape[2]) >= 16
    ]
    norm_param_names = [
        pn for pn, p in layer_mod.named_parameters()
        if p.ndim == 1 and 'norm' in pn.lower()
    ]

    pi_block_acc = torch.zeros(k_total, device=device, dtype=torch.float32)
    q_block_acc = torch.zeros(k_total, device=device, dtype=torch.float32)
    k_eff_list: list[float] = []
    n_lin_used = 0

    init_weights: dict[str, torch.Tensor] = {}
    delta_bases: dict[str, torch.Tensor] = {}
    v_right_map: dict[str, torch.Tensor] = {}
    init_delta_norm2_map: dict[str, float] = {}

    custom2d_init: dict[str, torch.Tensor] = {}
    custom2d_bases: dict[str, torch.Tensor] = {}
    custom2d_ref_d2: dict[str, float] = {}

    moe3d_init: dict[str, torch.Tensor] = {}
    moe3d_bases: dict[str, torch.Tensor] = {}
    moe3d_ref_d2: dict[str, float] = {}

    def _compute_b_scales(c_norms_t: torch.Tensor) -> list[float]:
        n_c = int(c_norms_t.numel())
        if float(basis_norm_cap) <= 1.0 or n_c <= 1:
            return [1.0] * n_c
        hi_s = float(basis_norm_cap)
        med_n = float(c_norms_t.median().item())
        max_n = float(c_norms_t.max().item())
        if max_n > 6.0 * max(med_n, EPS):
            lo_s = 1.0 / hi_s
            return [max(min(med_n / float(c_norms_t[j].item()), hi_s), lo_s) for j in range(n_c)]
        ref_n = float(c_norms_t.square().mean().sqrt().item())
        return [max(min(ref_n / float(c_norms_t[j].item()), hi_s), 1.0) for j in range(n_c)]

    def _apply_init_trust_cap(w_init_f: torch.Tensor, w0_f: torch.Tensor) -> torch.Tensor:
        if float(init_trust_cap) <= 0.0:
            return w_init_f
        d_f = w_init_f - w0_f
        dn = float(d_f.norm().item())
        wn = float(w0_f.norm().item())
        cap = float(init_trust_cap) * max(wn, EPS)
        return (w0_f + d_f * (cap / dn)) if dn > cap else w_init_f

    with torch.no_grad():
        for sub_nm in linear_names:
            full_key = f'{prefix}.{sub_nm}.weight'
            w0_cpu = rd_base(full_key)
            w0 = w0_cpu.to(device=device, dtype=torch.float32)
            deltas = torch.stack(
                [rd_exps[i](full_key).to(device=device, dtype=torch.float32) - w0 for i in range(k_total)],
                dim=0,
            )
            pi_inv, q_gate, _, k_eff = compute_matrix_invariant_weights(
                deltas, use_struct_gate=use_struct_gate, use_dedup=use_dedup, beta_energy=0.0,
            )
            is_mp_valid = (not use_struct_gate) or (min(w0.shape[0], w0.shape[1]) >= 64)
            if k_eff > EPS and is_mp_valid:
                pi_block_acc.add_(pi_inv)
                q_block_acc.add_(q_gate)
                k_eff_list.append(k_eff)
                n_lin_used += 1

            if rd_init is not None:
                w_init = rd_init(full_key).to(device=device, dtype=torch.float32)
            elif k_eff > EPS:
                if float(init_energy_beta) > 0.0:
                    pi_init, _, _, _ = compute_matrix_invariant_weights(
                        deltas, use_struct_gate=use_struct_gate, use_dedup=use_dedup, beta_energy=float(init_energy_beta),
                    )
                else:
                    pi_init = pi_inv
                w_norm = pi_init / pi_init.sum().clamp_min(EPS)
                w_init = _apply_init_trust_cap(w0 + (w_norm[:, None, None] * deltas).sum(dim=0), w0)
            else:
                w_init = w0.clone()

            clean_idxs: list[int] = []
            for i in range(k_total):
                if float(q_gate[i].item()) <= 1e-4:
                    continue
                if use_dedup and any(torch.equal(deltas[i], deltas[j]) for j in clean_idxs):
                    continue
                clean_idxs.append(i)
            if clean_idxs:
                d_init = w_init - w0
                c_norms = torch.tensor(
                    [max(float(deltas[i].norm().item()), EPS) for i in clean_idxs],
                    device=device, dtype=torch.float32,
                )
                b_scales = _compute_b_scales(c_norms)
                basis = torch.stack(
                    [b_scales[j] * q_gate[i] * ((deltas[i] - d_init) if basis_mode == 'centered' else deltas[i])
                     for j, i in enumerate(clean_idxs)],
                    dim=0,
                ).to(w0_cpu.dtype)
                sum_d2 = float(basis.float().flatten(1).square().sum(dim=1).sum().item())
                ref_d2 = max(sum_d2, float(d_init.square().sum().item()), 1e-6)
                vr_t = extract_expert_input_subspace(deltas, pi_inv, lora_rank) if lora_rank > 0 else None
            else:
                basis = torch.empty((0, w0.shape[0], w0.shape[1]), device=device, dtype=w0_cpu.dtype)
                ref_d2 = 1.0
                vr_t = None

            init_weights[sub_nm] = w_init.to(w0_cpu.dtype)
            delta_bases[sub_nm] = basis
            init_delta_norm2_map[sub_nm] = ref_d2
            if vr_t is not None and vr_t.numel() > 0:
                v_right_map[sub_nm] = vr_t

        for p_name in custom_2d_param_names:
            full_key = f'{prefix}.{p_name}'
            w0_cpu = rd_base(full_key)
            w0 = w0_cpu.to(device=device, dtype=torch.float32)
            deltas = torch.stack(
                [rd_exps[i](full_key).to(device=device, dtype=torch.float32) - w0 for i in range(k_total)],
                dim=0,
            )
            pi_inv, q_gate, _, k_eff = compute_matrix_invariant_weights(
                deltas, use_struct_gate=use_struct_gate, use_dedup=use_dedup, beta_energy=0.0,
            )
            is_mp_valid = (not use_struct_gate) or (min(w0.shape[0], w0.shape[1]) >= 64)
            if k_eff > EPS and is_mp_valid:
                pi_block_acc.add_(pi_inv)
                q_block_acc.add_(q_gate)
                k_eff_list.append(k_eff)
                n_lin_used += 1
            if rd_init is not None:
                w_init = rd_init(full_key).to(device=device, dtype=torch.float32)
            elif k_eff > EPS:
                pi_init = (
                    compute_matrix_invariant_weights(
                        deltas, use_struct_gate=use_struct_gate, use_dedup=use_dedup, beta_energy=float(init_energy_beta),
                    )[0]
                    if float(init_energy_beta) > 0.0
                    else pi_inv
                )
                w_norm = pi_init / pi_init.sum().clamp_min(EPS)
                w_init = _apply_init_trust_cap(w0 + (w_norm[:, None, None] * deltas).sum(dim=0), w0)
            else:
                w_init = w0.clone()
            clean_idxs = []
            for i in range(k_total):
                if float(q_gate[i].item()) <= 1e-4:
                    continue
                if use_dedup and any(torch.equal(deltas[i], deltas[j]) for j in clean_idxs):
                    continue
                clean_idxs.append(i)
            if clean_idxs:
                d_init = w_init - w0
                c_norms = torch.tensor(
                    [max(float(deltas[i].norm().item()), EPS) for i in clean_idxs],
                    device=device, dtype=torch.float32,
                )
                b_scales = _compute_b_scales(c_norms)
                basis_2d = torch.stack(
                    [b_scales[j] * q_gate[i] * ((deltas[i] - d_init) if basis_mode == 'centered' else deltas[i])
                     for j, i in enumerate(clean_idxs)],
                    dim=0,
                ).to(w0_cpu.dtype)
                sum_d2 = float(basis_2d.float().flatten(1).square().sum(dim=1).sum().item())
                ref_d2 = max(sum_d2, float(d_init.square().sum().item()), 1e-6)
            else:
                basis_2d = torch.empty((0, w0.shape[0], w0.shape[1]), device=device, dtype=w0_cpu.dtype)
                ref_d2 = 1.0
            custom2d_init[p_name] = w_init.to(w0_cpu.dtype)
            custom2d_bases[p_name] = basis_2d
            custom2d_ref_d2[p_name] = ref_d2
            del deltas, w0

        for p_name in moe_3d_param_names:
            full_key = f'{prefix}.{p_name}'
            w0_cpu = rd_base(full_key)
            w0_dev = w0_cpu.to(device=device, dtype=w0_cpu.dtype)
            w0_f32 = w0_dev.float()
            deltas_bf = torch.empty((k_total, *w0_cpu.shape), device=device, dtype=w0_cpu.dtype)
            for i in range(k_total):
                wi_dev = rd_exps[i](full_key).to(device=device, dtype=w0_cpu.dtype)
                deltas_bf[i].copy_((wi_dev.float() - w0_f32).to(w0_cpu.dtype))
                del wi_dev
            del w0_f32
            w_init_ext = rd_init(full_key).to(device=device, dtype=w0_cpu.dtype) if rd_init is not None else None
            w_init_3d, basis_3d, pi_3d, q_3d, ke_3d, ref_d2_3d = compute_moe_3d_invariant_init_and_basis(
                w0_dev,
                deltas_bf,
                w_init_ext=w_init_ext,
                use_struct_gate=use_struct_gate,
                use_dedup=use_dedup,
                basis_mode=basis_mode,
                basis_norm_cap=basis_norm_cap,
                out_dtype=w0_cpu.dtype,
            )
            is_mp_valid_3d = (not use_struct_gate) or (min(w0_cpu.shape[1], w0_cpu.shape[2]) >= 64)
            if ke_3d > EPS and is_mp_valid_3d:
                pi_block_acc.add_(pi_3d)
                q_block_acc.add_(q_3d)
                k_eff_list.append(ke_3d)
                n_lin_used += 1
            if float(init_trust_cap) > 0.0 and rd_init is None:
                w_init_f = w_init_3d.float()
                w0_f = w0_dev.float()
                d_f = w_init_f - w0_f
                dn = d_f.flatten(1).norm(dim=1)
                wn = w0_f.flatten(1).norm(dim=1).clamp_min(EPS)
                cap_e = float(init_trust_cap) * wn
                scale_e = torch.where(dn > cap_e, cap_e / dn.clamp_min(EPS), torch.ones_like(dn))
                w_init_3d = (w0_f + d_f * scale_e[:, None, None]).to(w0_cpu.dtype)
                del w_init_f, w0_f, d_f
            moe3d_init[p_name] = w_init_3d
            moe3d_bases[p_name] = basis_3d
            moe3d_ref_d2[p_name] = ref_d2_3d
            del deltas_bf, w0_dev, w_init_ext
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        if n_lin_used > 0:
            pi_block = pi_block_acc / float(n_lin_used)
            q_block = q_block_acc / float(n_lin_used)
            k_eff_block = float(st.median(k_eff_list))
        else:
            pi_block = torch.ones(k_total, device=device)
            q_block = torch.ones(k_total, device=device)
            k_eff_block = float(k_total)

        if use_struct_gate and n_lin_used > 0 and bool((q_block <= 1e-4).any()):
            for sub_nm in linear_names:
                w_init_cur = init_weights[sub_nm]
                if min(w_init_cur.shape[0], w_init_cur.shape[1]) >= 64:
                    continue
                full_key = f'{prefix}.{sub_nm}.weight'
                w0_cpu = rd_base(full_key)
                w0 = w0_cpu.to(device=device, dtype=torch.float32)
                deltas = torch.stack(
                    [rd_exps[i](full_key).to(device=device, dtype=torch.float32) - w0 for i in range(k_total)],
                    dim=0,
                )
                clean_mask = (q_block > 1e-4) & (deltas.flatten(1).norm(dim=1) > EPS)
                deltas_clean = torch.where(clean_mask[:, None, None], deltas, torch.zeros_like(deltas))
                pi_inv, q_gate, _, k_eff = compute_matrix_invariant_weights(
                    deltas_clean, use_struct_gate=False, use_dedup=use_dedup, beta_energy=0.0
                )
                if rd_init is not None:
                    w_init = rd_init(full_key).to(device=device, dtype=torch.float32)
                elif k_eff > EPS:
                    pi_init = (
                        compute_matrix_invariant_weights(
                            deltas_clean, use_struct_gate=False, use_dedup=use_dedup, beta_energy=float(init_energy_beta),
                        )[0]
                        if float(init_energy_beta) > 0.0
                        else pi_inv
                    )
                    w_norm = pi_init / pi_init.sum().clamp_min(EPS)
                    w_init = _apply_init_trust_cap(w0 + (w_norm[:, None, None] * deltas_clean).sum(dim=0), w0)
                else:
                    w_init = w0.clone()
                clean_idxs = []
                for i in range(k_total):
                    if float(q_gate[i].item()) <= 1e-4:
                        continue
                    if use_dedup and any(torch.equal(deltas_clean[i], deltas_clean[j]) for j in clean_idxs):
                        continue
                    clean_idxs.append(i)
                if clean_idxs:
                    d_init = w_init - w0
                    c_norms = torch.tensor(
                        [max(float(deltas_clean[i].norm().item()), EPS) for i in clean_idxs],
                        device=device, dtype=torch.float32,
                    )
                    b_scales = _compute_b_scales(c_norms)
                    basis = torch.stack(
                        [b_scales[j] * q_gate[i] * ((deltas_clean[i] - d_init) if basis_mode == 'centered' else deltas_clean[i])
                         for j, i in enumerate(clean_idxs)],
                        dim=0,
                    ).to(w0_cpu.dtype)
                    sum_d2 = float(basis.float().flatten(1).square().sum(dim=1).sum().item())
                    ref_d2 = max(sum_d2, float(d_init.square().sum().item()), 1e-6)
                    vr_t = extract_expert_input_subspace(deltas_clean, pi_inv, lora_rank) if lora_rank > 0 else None
                else:
                    basis = torch.empty((0, w0.shape[0], w0.shape[1]), device=device, dtype=w0_cpu.dtype)
                    ref_d2 = 1.0
                    vr_t = None
                init_weights[sub_nm] = w_init.to(w0_cpu.dtype)
                delta_bases[sub_nm] = basis
                init_delta_norm2_map[sub_nm] = ref_d2
                if vr_t is not None and vr_t.numel() > 0:
                    v_right_map[sub_nm] = vr_t
                elif sub_nm in v_right_map:
                    del v_right_map[sub_nm]

            for p_name in custom_2d_param_names:
                w_init_cur = custom2d_init[p_name]
                if min(w_init_cur.shape[0], w_init_cur.shape[1]) >= 64:
                    continue
                full_key = f'{prefix}.{p_name}'
                w0_cpu = rd_base(full_key)
                w0 = w0_cpu.to(device=device, dtype=torch.float32)
                deltas = torch.stack(
                    [rd_exps[i](full_key).to(device=device, dtype=torch.float32) - w0 for i in range(k_total)],
                    dim=0,
                )
                clean_mask = (q_block > 1e-4) & (deltas.flatten(1).norm(dim=1) > EPS)
                deltas_clean = torch.where(clean_mask[:, None, None], deltas, torch.zeros_like(deltas))
                pi_inv, q_gate, _, k_eff = compute_matrix_invariant_weights(
                    deltas_clean, use_struct_gate=False, use_dedup=use_dedup, beta_energy=0.0
                )
                if rd_init is not None:
                    w_init = rd_init(full_key).to(device=device, dtype=torch.float32)
                elif k_eff > EPS:
                    pi_init = (
                        compute_matrix_invariant_weights(
                            deltas_clean, use_struct_gate=False, use_dedup=use_dedup, beta_energy=float(init_energy_beta),
                        )[0]
                        if float(init_energy_beta) > 0.0
                        else pi_inv
                    )
                    w_norm = pi_init / pi_init.sum().clamp_min(EPS)
                    w_init = _apply_init_trust_cap(w0 + (w_norm[:, None, None] * deltas_clean).sum(dim=0), w0)
                else:
                    w_init = w0.clone()
                clean_idxs = []
                for i in range(k_total):
                    if float(q_gate[i].item()) <= 1e-4:
                        continue
                    if use_dedup and any(torch.equal(deltas_clean[i], deltas_clean[j]) for j in clean_idxs):
                        continue
                    clean_idxs.append(i)
                if clean_idxs:
                    d_init = w_init - w0
                    c_norms = torch.tensor(
                        [max(float(deltas_clean[i].norm().item()), EPS) for i in clean_idxs],
                        device=device, dtype=torch.float32,
                    )
                    b_scales = _compute_b_scales(c_norms)
                    basis_2d = torch.stack(
                        [b_scales[j] * q_gate[i] * ((deltas_clean[i] - d_init) if basis_mode == 'centered' else deltas_clean[i])
                         for j, i in enumerate(clean_idxs)],
                        dim=0,
                    ).to(w0_cpu.dtype)
                    sum_d2 = float(basis_2d.float().flatten(1).square().sum(dim=1).sum().item())
                    ref_d2 = max(sum_d2, float(d_init.square().sum().item()), 1e-6)
                else:
                    basis_2d = torch.empty((0, w0.shape[0], w0.shape[1]), device=device, dtype=w0_cpu.dtype)
                    ref_d2 = 1.0
                custom2d_init[p_name] = w_init.to(w0_cpu.dtype)
                custom2d_bases[p_name] = basis_2d
                custom2d_ref_d2[p_name] = ref_d2

            for p_name in moe_3d_param_names:
                w_init_cur = moe3d_init[p_name]
                if min(w_init_cur.shape[1], w_init_cur.shape[2]) >= 64:
                    continue
                full_key = f'{prefix}.{p_name}'
                w0_cpu = rd_base(full_key)
                w0_dev = w0_cpu.to(device=device, dtype=w0_cpu.dtype)
                w0_f32 = w0_dev.float()
                deltas_bf = torch.zeros((k_total, *w0_cpu.shape), device=device, dtype=w0_cpu.dtype)
                for i in range(k_total):
                    if float(q_block[i].item()) <= 1e-4:
                        continue
                    wi_dev = rd_exps[i](full_key).to(device=device, dtype=w0_cpu.dtype)
                    deltas_bf[i].copy_((wi_dev.float() - w0_f32).to(w0_cpu.dtype))
                    del wi_dev
                del w0_f32
                w_init_ext = rd_init(full_key).to(device=device, dtype=w0_cpu.dtype) if rd_init is not None else None
                w_init_3d, basis_3d, _, _, _, ref_d2_3d = compute_moe_3d_invariant_init_and_basis(
                    w0_dev,
                    deltas_bf,
                    w_init_ext=w_init_ext,
                    use_struct_gate=False,
                    use_dedup=use_dedup,
                    basis_mode=basis_mode,
                    basis_norm_cap=basis_norm_cap,
                    out_dtype=w0_cpu.dtype,
                )
                if float(init_trust_cap) > 0.0 and rd_init is None:
                    w_init_f = w_init_3d.float()
                    w0_f = w0_dev.float()
                    d_f = w_init_f - w0_f
                    dn = d_f.flatten(1).norm(dim=1)
                    wn = w0_f.flatten(1).norm(dim=1).clamp_min(EPS)
                    cap_e = float(init_trust_cap) * wn
                    scale_e = torch.where(dn > cap_e, cap_e / dn.clamp_min(EPS), torch.ones_like(dn))
                    w_init_3d = (w0_f + d_f * scale_e[:, None, None]).to(w0_cpu.dtype)
                    del w_init_f, w0_f, d_f
                moe3d_init[p_name] = w_init_3d
                moe3d_bases[p_name] = basis_3d
                moe3d_ref_d2[p_name] = ref_d2_3d
                del deltas_bf, w0_dev, w_init_ext

        non_lin_init: dict[str, torch.Tensor] = {}
        norm_bases: dict[str, torch.Tensor] = {}
        norm_ref_d2: dict[str, float] = {}
        clean_blk_idxs: list[int] = []
        probe_keys = [f'{prefix}.{nm}.weight' for nm in linear_names[:2]] + [
            f'{prefix}.{pn}' for pn in moe_3d_param_names[:1]
        ]
        for i in range(k_total):
            if float(q_block[i].item()) <= 1e-4:
                continue
            if use_dedup and probe_keys and any(
                float(pi_block[i].item()) > 0
                and all(torch.equal(rd_exps[i](pk), rd_exps[j](pk)) for pk in probe_keys)
                for j in clean_blk_idxs
            ):
                continue
            clean_blk_idxs.append(i)

        for p_name, param in layer_mod.named_parameters():
            if p_name in pinned_params:
                continue
            if (p_name.endswith('.weight') and p_name[:-7] in init_weights) or (p_name in custom2d_init) or (p_name in moe3d_init):
                continue
            full_key = f'{prefix}.{p_name}'
            if rd_init is not None:
                p_init = rd_init(full_key).to(device=device, dtype=torch.float32)
            else:
                p0 = rd_base(full_key).to(device=device, dtype=torch.float32)
                p_deltas = torch.stack(
                    [rd_exps[i](full_key).to(device=device, dtype=torch.float32) - p0 for i in range(k_total)],
                    dim=0,
                )
                p_act = p_deltas.flatten(1).norm(dim=1) > EPS
                if bool(p_act.any()):
                    w_p = torch.where(p_act, pi_block, torch.zeros_like(pi_block))
                    w_p_sum = float(w_p.sum().item())
                    if w_p_sum > EPS:
                        w_p = w_p / w_p_sum
                        shape_exp = (k_total,) + (1,) * p0.ndim
                        p_init = p0 + (w_p.view(shape_exp) * p_deltas).sum(dim=0)
                    else:
                        p_init = p0
                else:
                    p_init = p0
            non_lin_init[p_name] = p_init.to(param.dtype)
            if adapt_norms and p_name in norm_param_names and clean_blk_idxs:
                p0_ref = rd_base(full_key).to(device=device, dtype=torch.float32)
                act_norm_idxs = [
                    i for i in clean_blk_idxs
                    if float((rd_exps[i](full_key).to(device=device, dtype=torch.float32) - p0_ref).norm().item()) > EPS
                ]
                if act_norm_idxs:
                    p_basis = torch.stack(
                        [q_block[i] * (rd_exps[i](full_key).to(device=device, dtype=torch.float32) - p_init) for i in act_norm_idxs],
                        dim=0,
                    ).to(param.dtype)
                    norm_bases[p_name] = p_basis
                    norm_ref_d2[p_name] = max(float(p_basis.float().flatten(1).square().sum(dim=1).mean().item()), 1e-6)

    # 2. Precompute Teacher Targets (no grad)
    tgt_dev = torch.device('cpu') if offload_targets_cpu else device
    y_base_out: dict[str, list[torch.Tensor]] = {}
    y_base_mid: dict[str, list[torch.Tensor | None]] = {}
    h_base_next_gen: list[torch.Tensor] | None = None
    in_energy: dict[str, list[float]] = {}

    with torch.no_grad():
        for dom in unique_doms:
            in_energy[dom] = [max(float(h.float().square().sum().item()), EPS) for h in h_cur_by_dom[dom]]

        load_block(rd_base)
        for dom in unique_doms:
            outs, mids = [], []
            for h_cpu, meta in zip(h_cur_by_dom[dom], meta_by_dom[dom]):
                o, m = call_block_with_mid(layer_mod, h_cpu.to(device), meta, capture_mid=(mid_weight > 0.0))
                outs.append(o.detach().to(tgt_dev))
                mids.append(m.detach().to(tgt_dev) if m is not None else None)
            y_base_out[dom] = outs
            y_base_mid[dom] = mids

        if 'general' in h_base_by_dom and h_base_by_dom['general']:
            h_base_next_gen = []
            y_base_traj_gen_out: list[torch.Tensor] = []
            y_base_traj_gen_mid: list[torch.Tensor | None] = []
            for h_cpu, meta in zip(h_base_by_dom['general'], meta_by_dom['general']):
                o, m = call_block_with_mid(layer_mod, h_cpu.to(device), meta, capture_mid=(mid_weight > 0.0))
                h_base_next_gen.append(o.detach().cpu())
                y_base_traj_gen_out.append(o.detach().to(tgt_dev))
                y_base_traj_gen_mid.append(m.detach().to(tgt_dev) if m is not None else None)
            if eta_gen > 0.0:
                y_gen_target_out = [
                    ((1.0 - eta_gen) * a.float() + eta_gen * b.float()).to(a.dtype)
                    for a, b in zip(y_base_out['general'], y_base_traj_gen_out)
                ]
                y_gen_target_mid = [
                    (((1.0 - eta_gen) * a.float() + eta_gen * b.float()).to(a.dtype) if (a is not None and b is not None) else a)
                    for a, b in zip(y_base_mid['general'], y_base_traj_gen_mid)
                ]
            else:
                y_gen_target_out = y_base_out['general']
                y_gen_target_mid = y_base_mid['general']
            del y_base_traj_gen_out, y_base_traj_gen_mid
        elif 'general' in y_base_out:
            y_gen_target_out = y_base_out['general']
            y_gen_target_mid = y_base_mid['general']
        else:
            y_gen_target_out = []
            y_gen_target_mid = []

        y_exp_out: list[list[torch.Tensor] | None] = [None] * k_total
        y_exp_mid: list[list[torch.Tensor | None] | None] = [None] * k_total
        h_exp_next: list[list[torch.Tensor]] | None = ([] if (eta_traj > 0.0 and h_exp_by_idx is not None) else None)
        exp_func_rms = torch.zeros(k_total, device=device, dtype=torch.float32)
        exp_mid_rms = torch.zeros(k_total, device=device, dtype=torch.float32)
        has_mid_obs = False

        for ei in range(k_total):
            dom = exp_domains[ei]
            if k_eff_block <= EPS or float(pi_block[ei].item()) <= 1e-6 or dom not in h_cur_by_dom:
                if h_exp_next is not None and h_exp_by_idx is not None:
                    h_exp_next.append(list(h_exp_by_idx[ei]))
                continue
            load_block(rd_exps[ei])
            outs, mids = [], []
            d_en_sum = 0.0
            m_en_sum = 0.0
            m_cnt = 0
            for s_idx, (h_cpu, meta) in enumerate(zip(h_cur_by_dom[dom], meta_by_dom[dom])):
                o, m = call_block_with_mid(layer_mod, h_cpu.to(device), meta, capture_mid=(mid_weight > 0.0))
                bo_dev = y_base_out[dom][s_idx].to(device)
                d_en_sum += float((o.float() - bo_dev.float()).square().sum().item()) / in_energy[dom][s_idx]
                bm = y_base_mid[dom][s_idx]
                if m is not None and bm is not None:
                    m_en_sum += float((m.float() - bm.to(device).float()).square().sum().item()) / in_energy[dom][s_idx]
                    m_cnt += 1
                    has_mid_obs = True
                outs.append(o.detach().to(tgt_dev))
                mids.append(m.detach().to(tgt_dev) if m is not None else None)
            exp_func_rms[ei] = math.sqrt(max(d_en_sum / max(len(outs), 1), EPS))
            if m_cnt > 0:
                exp_mid_rms[ei] = math.sqrt(max(m_en_sum / m_cnt, EPS))

            if eta_traj > 0.0 and h_exp_by_idx is not None:
                e_next_cpu = []
                for s_idx, (he_cpu, meta) in enumerate(zip(h_exp_by_idx[ei], meta_by_dom[dom])):
                    ot, mt = call_block_with_mid(layer_mod, he_cpu.to(device), meta, capture_mid=(mid_weight > 0.0))
                    e_next_cpu.append(ot.detach().cpu())
                    outs[s_idx] = ((1.0 - eta_traj) * outs[s_idx].float() + eta_traj * ot.detach().to(tgt_dev).float()).to(outs[s_idx].dtype)
                    if mids[s_idx] is not None and mt is not None:
                        mids[s_idx] = ((1.0 - eta_traj) * mids[s_idx].float() + eta_traj * mt.detach().to(tgt_dev).float()).to(mids[s_idx].dtype)
                assert h_exp_next is not None
                h_exp_next.append(e_next_cpu)

            y_exp_out[ei] = outs
            y_exp_mid[ei] = mids

        active_e = [i for i in range(k_total) if y_exp_out[i] is not None]
        if active_e:
            pi_act = pi_block[active_e].clamp_min(0.0)
            pi_act_sum = max(float(pi_act.sum().item()), EPS)
            e_bar_out = max(float((pi_act * exp_func_rms[active_e].square()).sum().item()) / pi_act_sum, 1e-6)
            e_bar_mid = (
                max(float((pi_act * exp_mid_rms[active_e].square()).sum().item()) / pi_act_sum, 1e-6)
                if has_mid_obs
                else e_bar_out
            )
        else:
            e_bar_out = 1e-4
            e_bar_mid = 1e-4
        w_func = pi_block.clone()

    # 3. Install Foldable Subspace Transport Wrappers
    for p_name, param in layer_mod.named_parameters():
        param.requires_grad_(False)
        if p_name in non_lin_init:
            param.data.copy_(non_lin_init[p_name])
        elif p_name in custom2d_init:
            param.data.copy_(custom2d_init[p_name])
        elif p_name in moe3d_init:
            param.data.copy_(moe3d_init[p_name])

    orig_linears: dict[str, nn.Linear] = {}
    wrapped_linears: dict[str, FoldableSubspaceLinear] = {}
    for sub_nm in linear_names:
        orig_mod = _get_submodule(layer_mod, sub_nm)
        assert isinstance(orig_mod, nn.Linear)
        orig_linears[sub_nm] = orig_mod
        bias_init = non_lin_init.get(f'{sub_nm}.bias')
        is_unpacked_moe_exp = '.experts.' in f'.{sub_nm}.'
        w_mod = FoldableSubspaceLinear(
            init_weights[sub_nm],
            delta_bases[sub_nm],
            bias=bias_init,
            v_right_t=None if is_unpacked_moe_exp else v_right_map.get(sub_nm),
            chan_axis=infer_channel_axis(sub_nm),
            use_scalar=use_scalar,
            use_channel=(False if is_unpacked_moe_exp else use_channel),
            init_delta_norm2=init_delta_norm2_map[sub_nm],
        ).to(device)
        wrapped_linears[sub_nm] = w_mod
        _set_submodule(layer_mod, sub_nm, w_mod)

    from torch.nn.utils import parametrize

    custom2d_params_wrap: dict[str, tuple[nn.Module, str, FoldableSubspaceParam2D]] = {}
    for p_name, basis_2d in custom2d_bases.items():
        if int(basis_2d.shape[0]) == 0:
            continue
        mod_path, attr = p_name.rsplit('.', 1) if '.' in p_name else ('', p_name)
        mod = _get_submodule(layer_mod, mod_path) if mod_path else layer_mod
        p2_wrap = FoldableSubspaceParam2D(
            basis_2d, custom2d_ref_d2[p_name], use_scalar=use_scalar, use_channel=use_channel,
        ).to(device)
        parametrize.register_parametrization(mod, attr, p2_wrap)
        custom2d_params_wrap[p_name] = (mod, attr, p2_wrap)

    moe3d_params_wrap: dict[str, tuple[nn.Module, str, FoldableSubspaceMoEParam]] = {}
    for p_name, basis_3d in moe3d_bases.items():
        if int(basis_3d.shape[0]) == 0:
            continue
        mod_path, attr = p_name.rsplit('.', 1) if '.' in p_name else ('', p_name)
        mod = _get_submodule(layer_mod, mod_path) if mod_path else layer_mod
        m_wrap = FoldableSubspaceMoEParam(
            basis_3d, moe3d_ref_d2[p_name], use_scalar=use_scalar, use_expert_scale=use_channel,
        ).to(device)
        parametrize.register_parametrization(mod, attr, m_wrap)
        moe3d_params_wrap[p_name] = (mod, attr, m_wrap)

    norm_params_wrap: dict[str, tuple[nn.Module, str, FoldableNormParametrization]] = {}
    if adapt_norms:
        for p_name, basis in norm_bases.items():
            mod_path, attr = p_name.rsplit('.', 1)
            mod = _get_submodule(layer_mod, mod_path)
            p_wrap = FoldableNormParametrization(basis, norm_ref_d2[p_name]).to(device)
            parametrize.register_parametrization(mod, attr, p_wrap)
            norm_params_wrap[p_name] = (mod, attr, p_wrap)

    trainable_params = [p for p in layer_mod.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    h_cur_store = h_cur_by_dom if offload_targets_cpu else {dom: [h.to(device) for h in hs] for dom, hs in h_cur_by_dom.items()}

    dom_to_active_exps: dict[str, list[int]] = {}
    for ei in range(k_total):
        if y_exp_out[ei] is not None and float(w_func[ei].item()) > 1e-6:
            dom_to_active_exps.setdefault(exp_domains[ei], []).append(ei)

    kappa_pd = 1.0
    if loss_mode == 'proj_decoupled' and auto_pd_gen_scale and active_e:
        raw_e_sum = sum(float(w_func[ei].item()) * float(exp_func_rms[ei].item() ** 2) for ei in active_e)
        lifted_e_sum = sum(
            float(w_func[ei].item()) * max(float(exp_func_rms[ei].item() ** 2), e_bar_out) for ei in active_e
        )
        if raw_e_sum > EPS:
            kappa_pd = max(1.0, lifted_e_sum / raw_e_sum)

    gen_weight_base = float(rho_gen) * k_eff_block if ('general' in h_cur_store and rho_gen > 0.0 and y_gen_target_out) else 0.0
    gen_weight_eff = gen_weight_base * kappa_pd
    total_w_norm = max(sum(float(w_func[ei].item()) for exps in dom_to_active_exps.values() for ei in exps) + gen_weight_base, EPS)

    def _pair_loss(
        pred: torch.Tensor, target: torch.Tensor, base_ref: torch.Tensor, ref_energy: float, e_bar_ref: float
    ) -> torch.Tensor:
        if loss_mode != 'proj_decoupled':
            return _rel_mse_loss(pred, target, ref_energy)
        dy_hat = pred.float() - base_ref.float()
        dy_k = target.float() - base_ref.float()
        dy_k_norm2 = float(dy_k.square().sum().item())
        floor2 = (1e-4 ** 2) * max(ref_energy, EPS)
        if dy_k_norm2 <= EPS:
            return gamma_orth * dy_hat.square().sum() / max(ref_energy, EPS)
        gate = dy_k_norm2 / (dy_k_norm2 + floor2)
        dot = (dy_hat * dy_k).sum()
        alpha_proj = dot / (dy_k_norm2 + EPS)
        l_par = gate * (alpha_proj - 1.0).square()
        dy_orth = dy_hat - alpha_proj * dy_k
        l_orth = gamma_orth * dy_orth.square().sum() / max(ref_energy, EPS)
        dy_k_rel_e = dy_k_norm2 / max(ref_energy, EPS)
        return max(dy_k_rel_e, e_bar_ref) * l_par + l_orth

    def eval_objective(sample_indices_by_dom: dict[str, list[int]], *, backward: bool = False) -> tuple[float, float, float]:
        spec_val = 0.0
        gen_val = 0.0
        trust_val = 0.0

        for dom, e_idxs in dom_to_active_exps.items():
            s_idxs = sample_indices_by_dom[dom]
            n_s = max(len(s_idxs), 1)
            for s_idx in s_idxs:
                h_in = h_cur_store[dom][s_idx].to(device) if offload_targets_cpu else h_cur_store[dom][s_idx]
                out_p, mid_p = call_block_with_mid(layer_mod, h_in, meta_by_dom[dom][s_idx], capture_mid=(mid_weight > 0.0))
                en = in_energy[dom][s_idx]
                b_out_s = y_base_out[dom][s_idx].to(device) if offload_targets_cpu else y_base_out[dom][s_idx]
                b_mid_raw = y_base_mid[dom][s_idx]
                b_mid_s = b_mid_raw.to(device) if (offload_targets_cpu and b_mid_raw is not None) else b_mid_raw
                l_sample = torch.zeros((), device=device, dtype=torch.float32)
                for ei in e_idxs:
                    wi = float(w_func[ei].item()) / (total_w_norm * n_s)
                    eo = y_exp_out[ei]
                    assert eo is not None
                    eo_s = eo[s_idx].to(device) if offload_targets_cpu else eo[s_idx]
                    l_i = _pair_loss(out_p, eo_s, b_out_s, en, e_bar_out)
                    if mid_weight > 0.0 and mid_p is not None and b_mid_s is not None:
                        em = y_exp_mid[ei]
                        if em is not None and em[s_idx] is not None:
                            em_s = em[s_idx].to(device) if offload_targets_cpu else em[s_idx]
                            l_i = l_i + mid_weight * _pair_loss(mid_p, em_s, b_mid_s, en, e_bar_mid)
                    l_sample = l_sample + wi * l_i
                sv = float(l_sample.detach().item())
                if backward and math.isfinite(sv):
                    l_sample.backward()
                spec_val += sv

        if gen_weight_eff > 0.0:
            s_idxs = sample_indices_by_dom['general']
            n_s = max(len(s_idxs), 1)
            wg = gen_weight_eff / (total_w_norm * n_s)
            for s_idx in s_idxs:
                h_in = h_cur_store['general'][s_idx].to(device) if offload_targets_cpu else h_cur_store['general'][s_idx]
                out_p, mid_p = call_block_with_mid(layer_mod, h_in, meta_by_dom['general'][s_idx], capture_mid=(mid_weight > 0.0))
                en = in_energy['general'][s_idx]
                gt_o = y_gen_target_out[s_idx].to(device) if offload_targets_cpu else y_gen_target_out[s_idx]
                l_g = _rel_mse_loss(out_p, gt_o, en)
                if mid_weight > 0.0 and mid_p is not None and y_gen_target_mid[s_idx] is not None:
                    gt_m = y_gen_target_mid[s_idx].to(device) if offload_targets_cpu else y_gen_target_mid[s_idx]
                    l_g = l_g + mid_weight * _rel_mse_loss(mid_p, gt_m, en)
                l_gs = wg * l_g
                gv = float(l_gs.detach().item())
                if backward and math.isfinite(gv):
                    l_gs.backward()
                gen_val += gv

        if trust_mu > 0.0:
            n_mods = len(wrapped_linears) + len(custom2d_params_wrap) + len(moe3d_params_wrap) + len(norm_params_wrap)
            l_tr = torch.zeros((), device=device, dtype=torch.float32)
            for wm in wrapped_linears.values():
                l_tr = l_tr + wm.trust_penalty()
            for _, _, p2w in custom2d_params_wrap.values():
                l_tr = l_tr + p2w.trust_penalty()
            for _, _, mw in moe3d_params_wrap.values():
                l_tr = l_tr + mw.trust_penalty()
            for _, _, nw in norm_params_wrap.values():
                l_tr = l_tr + nw.trust_penalty()
            l_tr = (trust_mu / max(n_mods, 1)) * l_tr
            trust_val = float(l_tr.detach().item())
            if backward and math.isfinite(trust_val):
                l_tr.backward()

        return spec_val + gen_val + trust_val, spec_val, gen_val

    all_idx_by_dom = {dom: list(range(len(h_cur_store[dom]))) for dom in h_cur_store}
    with torch.no_grad():
        l0_val, l0_spec, l0_gen = eval_objective(all_idx_by_dom, backward=False)

    best_val, best_spec, best_gen = l0_val, l0_spec, l0_gen
    best_state = [p.detach().clone() for p in trainable_params]

    # 4. Lightweight Local Block Optimization (Zero Full-Model Backprop)
    if steps > 0 and trainable_params and k_eff_block > EPS:
        with torch.enable_grad():
            if float(scalar_lr_mult) != 1.0:
                scalar_ids = (
                    {id(wm.c_scalar) for wm in wrapped_linears.values() if wm.c_scalar is not None}
                    | {id(p2w.c_scalar) for _, _, p2w in custom2d_params_wrap.values() if p2w.c_scalar is not None}
                    | {id(mw.c_scalar) for _, _, mw in moe3d_params_wrap.values() if mw.c_scalar is not None}
                )
                p_scalar = [p for p in trainable_params if id(p) in scalar_ids]
                p_other = [p for p in trainable_params if id(p) not in scalar_ids]
                param_groups = []
                if p_other:
                    param_groups.append({'params': p_other, 'lr': lr})
                if p_scalar:
                    param_groups.append({'params': p_scalar, 'lr': lr * float(scalar_lr_mult)})
                opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=0.0)
            else:
                opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=steps, eta_min=lr * 0.1 * min(1.0, float(scalar_lr_mult))
            )
            rng = torch.Generator(device='cpu')
            rng.manual_seed(seed + sum(ord(ch) for ch in prefix) % 10000)

            for step in range(steps):
                opt.zero_grad(set_to_none=True)
                mb_idx: dict[str, list[int]] = {}
                for dom, hs in h_cur_store.items():
                    n_d = len(hs)
                    if batch_per_dom <= 0 or batch_per_dom >= n_d:
                        mb_idx[dom] = list(range(n_d))
                    else:
                        mb_idx[dom] = torch.randperm(n_d, generator=rng)[:batch_per_dom].tolist()
                tot_val, _, _ = eval_objective(mb_idx, backward=True)
                if not math.isfinite(tot_val):
                    break
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                opt.step()
                sched.step()

                if (step + 1) == steps or ((step + 1) % max(steps // 3, 1) == 0):
                    with torch.no_grad():
                        vv, v_spec, v_gen = eval_objective(all_idx_by_dom, backward=False)
                        if math.isfinite(vv) and vv < best_val:
                            best_val, best_spec, best_gen = vv, v_spec, v_gen
                            best_state = [p.detach().clone() for p in trainable_params]

        with torch.no_grad():
            for p, ps in zip(trainable_params, best_state):
                p.copy_(ps)

    # 5. Exact Algebraic Fold-Back & Parity Verification
    folded_tensors: dict[str, torch.Tensor] = {}
    fold_parity_err = 0.0
    with torch.no_grad():
        probe_dom = unique_doms[0]
        probe_h0 = h_cur_store[probe_dom][0].to(device) if offload_targets_cpu else h_cur_store[probe_dom][0]
        probe_out_wrapped, _ = call_block_with_mid(layer_mod, probe_h0, meta_by_dom[probe_dom][0], capture_mid=False)

        for sub_nm, w_mod in wrapped_linears.items():
            w_fold = finite(w_mod.folded_weight(), f'pythafold_folded {prefix}.{sub_nm}')
            orig_mod = orig_linears[sub_nm]
            orig_mod.weight.data.copy_(w_fold)
            if orig_mod.bias is not None and w_mod.bias is not None:
                orig_mod.bias.data.copy_(w_mod.bias)
            _set_submodule(layer_mod, sub_nm, orig_mod)
            folded_tensors[f'{prefix}.{sub_nm}.weight'] = w_fold.detach().cpu()

        for p_name, (mod, attr, _) in custom2d_params_wrap.items():
            parametrize.remove_parametrizations(mod, attr, leave_parametrized=True)
            finite(getattr(mod, attr), f'pythafold_folded_2d {prefix}.{p_name}')

        for p_name, (mod, attr, _) in moe3d_params_wrap.items():
            parametrize.remove_parametrizations(mod, attr, leave_parametrized=True)
            finite(getattr(mod, attr), f'pythafold_folded_3d {prefix}.{p_name}')

        for _, (mod, attr, _) in norm_params_wrap.items():
            parametrize.remove_parametrizations(mod, attr, leave_parametrized=True)

        for p_name, param in layer_mod.named_parameters():
            if p_name in pinned_params:
                continue
            full_key = f'{prefix}.{p_name}'
            if full_key not in folded_tensors:
                folded_tensors[full_key] = param.detach().cpu().clone()

        probe_out_folded, _ = call_block_with_mid(layer_mod, probe_h0, meta_by_dom[probe_dom][0], capture_mid=False)
        fold_parity_err = float(
            (probe_out_folded.float() - probe_out_wrapped.float()).norm().item()
            / max(probe_out_wrapped.float().norm().item(), EPS)
        )

        # 6. Propagate folded hidden states to next block
        h_cur_next: dict[str, list[torch.Tensor]] = {}
        for dom in unique_doms:
            nxt = []
            for h_s, meta in zip(h_cur_store[dom], meta_by_dom[dom]):
                h_g = h_s.to(device) if offload_targets_cpu else h_s
                o, _ = call_block_with_mid(layer_mod, h_g, meta, capture_mid=False)
                nxt.append(o.detach().cpu())
            h_cur_next[dom] = nxt

        gen_drift_out = None
        if h_base_next_gen is not None and 'general' in h_cur_next:
            num = sum(float((a.float() - b.float()).square().sum().item()) for a, b in zip(h_cur_next['general'], h_base_next_gen))
            den = sum(float(b.float().square().sum().item()) for b in h_base_next_gen)
            gen_drift_out = round(math.sqrt(num / max(den, EPS)), 5)

    red_pct = 100.0 * (l0_val - best_val) / max(l0_val, EPS)
    spec_red_pct = 100.0 * (l0_spec - best_spec) / max(l0_spec, EPS)
    diag = {
        'prefix': prefix,
        'k_eff': round(k_eff_block, 4),
        'pi_block': [round(float(x), 4) for x in pi_block.cpu().tolist()],
        'n_trainable': n_trainable,
        'loss_init': round(l0_val, 6),
        'loss_best': round(best_val, 6),
        'loss_red_pct': round(red_pct, 2),
        'spec_loss_init': round(l0_spec, 6),
        'spec_loss_best': round(best_spec, 6),
        'spec_red_pct': round(spec_red_pct, 2),
        'gen_loss_init': round(l0_gen, 6),
        'gen_loss_best': round(best_gen, 6),
        'kappa_pd': round(kappa_pd, 4),
        'gen_drift_out': gen_drift_out,
        'fold_parity_err': round(fold_parity_err, 6),
        'wall_s': round(time.perf_counter() - t0, 2),
    }
    return folded_tensors, h_cur_next, h_base_next_gen, h_exp_next, diag


# ---------------------------------------------------------------------------
# 4. Native SMB Backend Bridge (Dense, Hybrid, Vision & 3D MoE Agnostic)
# ---------------------------------------------------------------------------

def refine_block_smb(
    model: nn.Module,
    block: dict[str, Any],
    *,
    readers: list[Any],
    roles: list[str],
    rows: list[dict[str, Any]],
    cached: dict[str, dict[str, Any]],
    base_cached: dict[str, dict[str, Any]] | None,
    pf_cfg: dict[str, Any],
    device: str | torch.device,
    seed: int = 42,
    steps_override: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]], dict[str, dict[str, Any]] | None, dict[str, Any]]:
    """Run PythaFold on one SMB block using SMB's native cached hidden states & checkpoint readers."""
    from . import adapter

    dev = torch.device(device)
    layer_mod = model.get_submodule(block['name'])
    prefix = block['name']

    # Group rows by role (mapping GENERAL_ROLE -> 'general')
    dom_rows: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        dom = 'general' if r['role'] == GENERAL_ROLE else r['role']
        if r['id'] in cached:
            dom_rows.setdefault(dom, []).append(r)

    h_cur_by_dom: dict[str, list[torch.Tensor]] = {}
    meta_by_dom: dict[str, list[dict[str, Any]]] = {}
    for dom, rlist in dom_rows.items():
        hs, metas = [], []
        for r in rlist:
            entry = cached[r['id']]
            h = entry['h']
            kw = adapter.prepare_block_kwargs(model, block, h.to(dev), adapter.tree_to(entry['kw'], dev), dev)
            hs.append(h)
            metas.append({'raw_kw': adapter.tree_to(kw, 'cpu')})
        h_cur_by_dom[dom] = hs
        meta_by_dom[dom] = metas

    h_base_by_dom: dict[str, list[torch.Tensor]] = {}
    if base_cached and 'general' in dom_rows:
        h_base_by_dom['general'] = [base_cached[r['id']]['h'] for r in dom_rows['general'] if r['id'] in base_cached]

    is_vis = block['family'] in ('vision', 'merger')
    steps = steps_override if steps_override is not None else int(pf_cfg['vis_steps'] if is_vis else pf_cfg['steps'])
    mid_w = 0.0 if block['family'] == 'merger' else float(pf_cfg['mid_weight'])

    def _safe_reader(reader: Any) -> Callable[[str], torch.Tensor]:
        def _get(k: str) -> torch.Tensor:
            if k in reader.specs:
                return reader.get(k)
            return readers[0].get(k)
        return _get

    with adapter.active_block(model, prefix):
        folded, h_next_by_dom, h_base_next_gen, _, diag = transport_one_block(
            layer_mod=layer_mod,
            prefix=prefix,
            rd_base=_safe_reader(readers[0]),
            rd_exps=[_safe_reader(r) for r in readers[1:]],
            rd_init=None,
            exp_domains=list(roles),
            h_cur_by_dom=h_cur_by_dom,
            h_base_by_dom=h_base_by_dom,
            h_exp_by_idx=None,
            meta_by_dom=meta_by_dom,
            device=dev,
            use_scalar=bool(pf_cfg['use_scalar']),
            use_channel=bool(pf_cfg['use_channel']),
            lora_rank=int(pf_cfg['lora_rank']),
            adapt_norms=bool(pf_cfg['adapt_norms']),
            steps=steps,
            lr=float(pf_cfg['lr']),
            scalar_lr_mult=float(pf_cfg['scalar_lr_mult']),
            batch_per_dom=int(pf_cfg['batch_per_dom']),
            mid_weight=mid_w,
            rho_gen=float(pf_cfg['rho_gen']),
            eta_traj=float(pf_cfg['eta_traj']),
            eta_gen=float(pf_cfg['eta_gen']),
            loss_mode=str(pf_cfg['loss_mode']),
            gamma_orth=float(pf_cfg['gamma_orth']),
            auto_pd_gen_scale=bool(pf_cfg['auto_pd_gen_scale']),
            basis_mode=str(pf_cfg['basis_mode']),
            basis_norm_cap=float(pf_cfg['basis_norm_cap']),
            trust_mu=float(pf_cfg['trust_mu']),
            use_struct_gate=bool(pf_cfg['use_struct_gate']),
            use_dedup=bool(pf_cfg['use_dedup']),
            init_energy_beta=float(pf_cfg['init_energy_beta']),
            init_trust_cap=float(pf_cfg['init_trust_cap']),
            offload_targets_cpu=bool(pf_cfg['offload_targets_cpu']),
            seed=seed,
        )

    # Rebuild SMB cached dict preserving original row IDs and kwargs
    next_cached: dict[str, dict[str, Any]] = {}
    for dom, rlist in dom_rows.items():
        for r, h_out in zip(rlist, h_next_by_dom[dom]):
            next_cached[r['id']] = {'h': h_out, 'kw': cached[r['id']]['kw']}

    next_base_cached: dict[str, dict[str, Any]] | None = None
    if h_base_next_gen is not None and 'general' in dom_rows and base_cached is not None:
        next_base_cached = {
            r['id']: {'h': h_out, 'kw': base_cached[r['id']]['kw']}
            for r, h_out in zip(dom_rows['general'], h_base_next_gen)
        }

    # Cast exported floating tensors to BF16 to satisfy SMB block receipt dtype contract
    out_values = {
        k: finite(v, 'pythafold_out ' + k).to(device='cpu', dtype=torch.bfloat16).contiguous()
        for k, v in folded.items()
        if k in readers[0].specs and v.is_floating_point()
    }
    event('pythafold_block_complete', block=prefix, **diag)
    return out_values, next_cached, next_base_cached, diag


__all__ = [
    'DEFAULT_PYTHAFOLD',
    'default_settings',
    'resolve_settings',
    'validate_settings',
    'compute_matrix_invariant_weights',
    'extract_expert_input_subspace',
    'infer_channel_axis',
    'FoldableSubspaceLinear',
    'FoldableSubspaceMoEParam',
    'FoldableNormParametrization',
    'FoldableSubspaceParam2D',
    'compute_moe_3d_invariant_init_and_basis',
    'call_block_with_mid',
    'transport_one_block',
    'refine_block_smb',
]
