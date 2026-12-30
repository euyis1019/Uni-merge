"""Shared PythaFold settings for the stdlib-only planner and numerical backend."""
from __future__ import annotations

import math
from typing import Any

PYTHAFOLD_LOSS_MODES = ('proj_decoupled', 'mse')
PYTHAFOLD_BASIS_MODES = ('uncentered', 'centered')

# Default flagship operating point (PythaFold v2.1: 0-GB Gram, RMS-balanced basis,
# decoupled scalar lr tau_s=0.20, proportional general anchor rho_gen=0.35, auto kappa_PD).
DEFAULT_PYTHAFOLD: dict[str, Any] = {
    'mode': 'pythafold',
    'loss_mode': 'proj_decoupled',
    'basis_mode': 'uncentered',
    'steps': 45,
    'vis_steps': 35,
    'lr': 5e-3,
    'scalar_lr_mult': 0.20,
    'batch_per_dom': 4,
    'lora_rank': 8,
    'use_scalar': True,
    'use_channel': True,
    'adapt_norms': True,
    'mid_weight': 0.50,
    'rho_gen': 0.35,
    'eta_traj': 0.0,
    'eta_gen': 0.0,
    'gamma_orth': 1.0,
    'auto_pd_gen_scale': True,
    'basis_norm_cap': 6.0,
    'trust_mu': 5e-4,
    'use_struct_gate': True,
    'use_dedup': True,
    'init_energy_beta': 0.0,
    'init_trust_cap': 0.0,
    'offload_targets_cpu': False,
    'general_data': None,
    'general_samples': 72,
    'visual_policy': 'exclude_text_only',
}

_ALLOWED = frozenset(DEFAULT_PYTHAFOLD)


def default_settings() -> dict[str, Any]:
    return dict(DEFAULT_PYTHAFOLD)


def validate_settings(cfg: Any) -> None:
    if not isinstance(cfg, dict):
        raise ValueError('pythafold settings must be a dict')
    bad = set(cfg) - _ALLOWED
    if bad:
        raise ValueError(f'unknown pythafold settings: {sorted(bad)}')
    if cfg.get('mode', 'pythafold') != 'pythafold':
        raise ValueError(f"unsupported pythafold mode: {cfg.get('mode')}")
    if cfg.get('loss_mode', 'proj_decoupled') not in PYTHAFOLD_LOSS_MODES:
        raise ValueError(f"invalid pythafold.loss_mode: {cfg.get('loss_mode')}")
    if cfg.get('basis_mode', 'uncentered') not in PYTHAFOLD_BASIS_MODES:
        raise ValueError(f"invalid pythafold.basis_mode: {cfg.get('basis_mode')}")
    if cfg.get('visual_policy', 'exclude_text_only') not in (
        'exclude_text_only', 'weight_only', 'freeze_vision', 'include_all', 'freeze_base'
    ):
        raise ValueError('invalid pythafold.visual_policy')
    for ikey in ('steps', 'vis_steps', 'batch_per_dom', 'lora_rank'):
        val = cfg.get(ikey, DEFAULT_PYTHAFOLD[ikey])
        if type(val) is not int or val < 0:
            raise ValueError(f'pythafold.{ikey} must be a non-negative integer')
    gen_samples = cfg.get('general_samples', 72)
    if type(gen_samples) is not int or gen_samples < 1:
        raise ValueError('pythafold.general_samples must be a positive integer')
    gen_data = cfg.get('general_data')
    if gen_data is not None and (not isinstance(gen_data, str) or not gen_data.strip()):
        raise ValueError('pythafold.general_data must be a nonempty path')
    for fkey in (
        'lr', 'scalar_lr_mult', 'mid_weight', 'rho_gen', 'eta_traj', 'eta_gen',
        'gamma_orth', 'basis_norm_cap', 'trust_mu', 'init_energy_beta', 'init_trust_cap',
    ):
        val = cfg.get(fkey, DEFAULT_PYTHAFOLD[fkey])
        if type(val) not in (int, float) or not math.isfinite(val) or val < 0.0:
            raise ValueError(f'pythafold.{fkey} must be finite and nonnegative')
    if cfg.get('lr', 5e-3) <= 0.0:
        raise ValueError('pythafold.lr must be positive')
    if cfg.get('scalar_lr_mult', 0.20) <= 0.0:
        raise ValueError('pythafold.scalar_lr_mult must be positive')
    if cfg.get('basis_norm_cap', 6.0) < 1.0:
        raise ValueError('pythafold.basis_norm_cap must be >= 1.0')
    if not (0.0 <= cfg.get('eta_traj', 0.0) <= 1.0 and 0.0 <= cfg.get('eta_gen', 0.0) <= 1.0):
        raise ValueError('pythafold.eta_traj and eta_gen must be in [0, 1]')
    for bkey in (
        'use_scalar', 'use_channel', 'adapt_norms', 'auto_pd_gen_scale',
        'use_struct_gate', 'use_dedup', 'offload_targets_cpu',
    ):
        if bkey in cfg and not isinstance(cfg[bkey], bool):
            raise ValueError(f'pythafold.{bkey} must be bool')


def resolve_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    out = default_settings()
    raw = (settings or {}).get('pythafold')
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError('pythafold settings must be a dict')
        out.update(raw)
    validate_settings(out)
    return out
