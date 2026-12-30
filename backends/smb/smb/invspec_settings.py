"""Shared InvSpec settings for the stdlib-only planner and numerical backend."""
from __future__ import annotations

import math
from typing import Any

from .cads_settings import COLLECTION_DEFAULTS

TIKHONOV_MODES = ('quad_f64', 'quad_f32', 'linear_f64', 'linear_f32')
INVSPEC_SOLVERS = ('rdr8_f64', 'rdr8_f32', 'cram3', 'cholesky', 'chol64')
INVSPEC_INIT_MODES = ('zero', 'mean', 'uniform_mean')
INVSPEC_ANCHOR_MODES = ('proportional', 'fixed')

DEFAULT_INVSPEC: dict[str, Any] = {
    'mode': 'invspec',
    'solver': 'rdr8_f64',
    'init_mode': 'zero',
    'time_horizon': 2.5,
    'alpha_center': 0.42,
    'alpha_gain': 0.75,
    'alpha_min': 0.24,
    'alpha_max': 0.62,
    'alpha_override': None,
    'beta_energy': 0.65,
    'energy_deadzone': 3.0,
    'inv_energy_min': 0.10,
    'inv_energy_max': 25.0,
    'mp_rank_hi': 0.80,
    'mp_rank_span': 0.50,
    'q_min': 0.0,
    'dedup_power': 4.0,
    'use_struct_gate': True,
    'use_dedup': True,
    'scale_anchor_mode': 'proportional',
    'rho_gen': 0.35,
    'lambda_iso': 0.50,
    'tikhonov_tau': 8.0,
    'tikhonov_mode': 'quad_f64',
    'tikhonov_mix': 0.50,
    'project_proxy': True,
    'conorm': True,
    'consensus_anchor': False,
    'max_dstar_ratio': 12.0,
    'lambda_gen': 0.0,
    'general_data': None,
    'general_samples': 256,
    'gram_cache_dir': None,
}

_ALLOWED = frozenset(COLLECTION_DEFAULTS) | frozenset(DEFAULT_INVSPEC)


def default_settings() -> dict[str, Any]:
    options = COLLECTION_DEFAULTS | DEFAULT_INVSPEC
    del options['anchor_mode']
    return options


def validate_settings(cfg: Any) -> None:
    if not isinstance(cfg, dict):
        raise ValueError('invspec settings must be a dict')
    bad = set(cfg) - _ALLOWED
    if bad:
        raise ValueError(f'unknown invspec settings: {sorted(bad)}')
    if cfg.get('mode', 'invspec') != 'invspec':
        raise ValueError(f"unsupported invspec mode: {cfg.get('mode')}")
    if cfg.get('solver', 'rdr8_f64') not in INVSPEC_SOLVERS:
        raise ValueError(f"invalid invspec.solver: {cfg.get('solver')}")
    if cfg.get('init_mode', 'zero') not in INVSPEC_INIT_MODES:
        raise ValueError(f"invalid invspec.init_mode: {cfg.get('init_mode')}")
    if cfg.get('scale_anchor_mode', 'proportional') not in INVSPEC_ANCHOR_MODES:
        raise ValueError(f"invalid invspec.scale_anchor_mode: {cfg.get('scale_anchor_mode')}")
    if cfg.get('tikhonov_mode', 'quad_f64') not in TIKHONOV_MODES:
        raise ValueError(f"invalid invspec.tikhonov_mode: {cfg.get('tikhonov_mode')}")
    if cfg.get('gram_mode', 'paper_prompt_norm') not in ('paper_prompt_norm', 'pooled_all_token'):
        raise ValueError('invalid invspec.gram_mode')
    positions = cfg.get('max_positions_per_prompt', 32)
    if type(positions) is not int or positions < 1:
        raise ValueError('invspec.max_positions_per_prompt must be a positive integer')
    if cfg.get('visual_policy', 'exclude_text_only') not in (
        'exclude_text_only', 'weight_only', 'freeze_vision', 'include_all', 'freeze_base'
    ):
        raise ValueError('invalid invspec.visual_policy')
    anchor = cfg.get('anchor_model')
    if anchor is not None and (not isinstance(anchor, str) or not anchor):
        raise ValueError('invspec.anchor_model must be a checkpoint path')
    expected_mode = 'anchor' if anchor else 'expert_native'
    if cfg.get('anchor_mode', expected_mode) != expected_mode:
        raise ValueError('invspec.anchor_mode and anchor_model disagree')
    for name in ('general_data', 'gram_cache_dir'):
        path = cfg.get(name)
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise ValueError(f'{name} must be a nonempty path')
    if cfg.get('gram_cache_dir') and not anchor and cfg.get('anchor_mode') == 'expert_native':
        raise ValueError('--cads-gram-cache requires a frozen anchor')
    for name in (
        'time_horizon', 'beta_energy', 'inv_energy_min', 'inv_energy_max',
        'mp_rank_hi', 'mp_rank_span', 'q_min', 'dedup_power', 'rho_gen',
        'lambda_iso', 'tikhonov_tau', 'tikhonov_mix', 'max_dstar_ratio', 'lambda_gen',
        'alpha_center', 'alpha_gain', 'alpha_min', 'alpha_max',
    ):
        val = cfg.get(name, DEFAULT_INVSPEC[name])
        if type(val) not in (int, float) or not math.isfinite(val):
            raise ValueError(f'invspec.{name} must be finite')
    if cfg.get('time_horizon', 2.5) <= 0.0:
        raise ValueError('invspec.time_horizon must be positive')
    if cfg.get('energy_deadzone', 3.0) < 1.0 or not math.isfinite(cfg.get('energy_deadzone', 3.0)):
        raise ValueError('invspec.energy_deadzone must be finite and >= 1.0')
    if not (0.0 < cfg.get('inv_energy_min', 0.10) <= cfg.get('inv_energy_max', 25.0)):
        raise ValueError('invspec inv_energy bounds must satisfy 0 < min <= max')
    if not (0.0 <= cfg.get('tikhonov_mix', 0.5) <= 1.0):
        raise ValueError('invspec.tikhonov_mix must be in [0, 1]')
    if cfg.get('tikhonov_tau', 8.0) < 0.0:
        raise ValueError('invspec.tikhonov_tau must be nonnegative')
    if cfg.get('beta_energy', 0.65) < 0.0:
        raise ValueError('invspec.beta_energy must be nonnegative')
    if cfg.get('rho_gen', 0.35) < 0.0 or cfg.get('lambda_iso', 0.50) < 0.0 or cfg.get('lambda_gen', 0.0) < 0.0:
        raise ValueError('invspec anchor weights must be nonnegative')
    if cfg.get('mp_rank_span', 0.50) <= 0.0 or not (0.0 <= cfg.get('q_min', 0.0) <= 1.0):
        raise ValueError('invalid invspec MP structural gate bounds')
    if cfg.get('dedup_power', 4.0) <= 0.0:
        raise ValueError('invspec.dedup_power must be positive')
    if not (0.0 <= cfg.get('alpha_min', 0.24) <= cfg.get('alpha_max', 0.62) <= 1.0):
        raise ValueError('invalid invspec alpha bounds')
    if not (0.0 <= cfg.get('alpha_center', 0.42) <= 1.0):
        raise ValueError('invspec.alpha_center outside [0, 1]')
    alpha_ov = cfg.get('alpha_override')
    if alpha_ov is not None:
        if type(alpha_ov) not in (int, float) or not math.isfinite(alpha_ov) or not (0.0 <= alpha_ov <= 1.0):
            raise ValueError('invspec.alpha_override must be in [0, 1]')
    if cfg.get('max_dstar_ratio', 12.0) < 0.0:
        raise ValueError('invspec.max_dstar_ratio must be nonnegative')
    if cfg.get('lambda_gen', 0.0) > 0.0 and not cfg.get('general_data'):
        raise ValueError('lambda_gen > 0 requires --general-data')
    samples = cfg.get('general_samples', 256)
    if type(samples) is not int or samples < 1:
        raise ValueError('general_samples must be a positive integer')
    for bkey in ('use_struct_gate', 'use_dedup', 'project_proxy', 'conorm', 'consensus_anchor'):
        if bkey in cfg and not isinstance(cfg[bkey], bool):
            raise ValueError(f'invspec.{bkey} must be bool')


def resolve_settings(settings: dict[str, Any] | None, *, base_path: str | None = None) -> dict[str, Any]:
    out = default_settings()
    raw = (settings or {}).get('invspec')
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError('invspec settings must be a dict')
        if raw.get('anchor_model'):
            out['anchor_mode'] = 'anchor'
        out.update(raw)
    if base_path and out.get('anchor_model') is None and out.get('anchor_mode', 'anchor') == 'anchor':
        out.update(anchor_model=str(base_path), anchor_mode='anchor')
    validate_settings(out)
    return out
