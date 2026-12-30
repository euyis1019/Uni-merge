"""CLI/planner checks (stdlib-only) and mathematical contract tests for PythaFold."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'backends/smb') not in sys.path:
    sys.path.insert(0, str(ROOT / 'backends/smb'))

HAS_TORCH = importlib.util.find_spec('torch') is not None


class PythaFoldCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / 'sample.jsonl'
        self.data.write_text(''.join(json.dumps({'question': str(i)}) + '\n' for i in range(96)))
        self.common = [
            '--base', '/models/base', '--expert', 'a=/models/a', '--expert', 'b=/models/b',
            '--data', f'a={self.data}', '--data', f'b={self.data}', '--gpus', '0',
            '--output', str(self.root / 'run/model'),
        ]

    def invoke(self, method, *flags, launcher=False, bad=False):
        cmd = ['scripts/merge.py', '--dry-run', '--baseline'] if launcher else ['core/baseline.py', 'plan', '--method']
        proc = subprocess.run([sys.executable, '-B', *cmd, method, *self.common, *flags],
                              cwd=ROOT, capture_output=True, text=True)
        if bad:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn('ValueError', proc.stderr)
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout if launcher else proc.stdout.splitlines()[-1])

    def test_defaults_aliases_and_moe_router_unlock(self):
        from core import parameter_scope as scope

        for alias in ('pythafold', 'pytha-fold', 'foldmerge', 'fold-merge', 'pd-fbt'):
            plan = self.invoke(alias)
            opts = plan['settings']['pythafold']
            self.assertEqual(plan['backend'], 'smb')
            self.assertEqual(plan['request']['method'], 'pythafold')
            self.assertEqual(plan['request']['samples_per_expert'], 24)
            self.assertEqual(opts['loss_mode'], 'proj_decoupled')
            self.assertAlmostEqual(opts['scalar_lr_mult'], 0.20)
            self.assertAlmostEqual(opts['rho_gen'], 0.35)
            self.assertAlmostEqual(opts['basis_norm_cap'], 6.0)
            dry = self.invoke(
                alias, '--parameter-scope', 'qwen4-moe', '--general-data', str(self.data),
                '--general-samples', '72', '--pythafold-steps', '30', '--pythafold-adapt-norms', '1',
                launcher=True,
            )
            self.assertEqual(dry['baseline'], 'pythafold')
            self.assertEqual(dry['general_samples'], 72)
            self.assertEqual(dry['pythafold_steps'], 30)
            self.assertEqual(dry['pythafold_adapt_norms'], True)

        # Verify MoE router (mlp.gate.weight) is unlocked for pythafold while frozen for calibflow/invspec
        for moe_preset, router_key in (
            ('qwen4-moe', 'model.language_model.layers.0.mlp.gate.weight'),
            ('qwen35-moe', 'model.language_model.layers.0.mlp.gate.weight'),
            ('qwen-moe', 'model.layers.0.mlp.gate.weight'),
        ):
            spec = {'dtype': 'BF16', 'shape': [256, 2048]}
            scope.activate(scope.preset(moe_preset, 'pythafold'))
            self.assertTrue(scope.selected(router_key, spec), f'router must be unlocked in {moe_preset}/pythafold')
            scope.activate(scope.preset(moe_preset, 'invspec'))
            self.assertFalse(scope.selected(router_key, spec), f'router must stay frozen in {moe_preset}/invspec')

    def test_guards(self):
        for bad in (
            ['--lambda-gen', '1.0'],
            ['--pythafold-basis-norm-cap', '0.5'],
            ['--pythafold-lr', '0'],
            ['--invspec-solver', 'rdr8_f64'],
            ['--cads-anchor-mode', 'anchor'],
        ):
            self.invoke('pythafold', *bad, bad=True)
        self.invoke('calibflow', '--pythafold-steps', '10', bad=True)


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class PythaFoldMathContracts(unittest.TestCase):
    def test_step0_identity_and_exact_fold_parity(self):
        import torch
        from smb.pythafold import FoldableSubspaceLinear

        torch.manual_seed(3)
        d_out, d_in, k = 48, 64, 3
        w_init = torch.randn(d_out, d_in) * 0.1
        basis = torch.randn(k, d_out, d_in) * 0.03
        vr = torch.linalg.qr(torch.randn(d_in, 8))[0].T.contiguous()
        x = torch.randn(2, 5, d_in)

        for axis in ('out', 'in'):
            mod = FoldableSubspaceLinear(w_init, basis, v_right_t=vr, chan_axis=axis)
            # Step 0 exact identity
            with torch.no_grad():
                y0 = mod(x)
                y_ref = torch.nn.functional.linear(x, w_init)
                self.assertLess(float((y0 - y_ref).abs().max()), 1e-5)
            # Perturb all subspace coords and check exact algebraic fold parity
            with torch.no_grad():
                mod.c_scalar.normal_(0.0, 0.2)
                mod.g_chan.normal_(0.0, 0.1)
                mod.b_lowrank.normal_(0.0, 0.1)
                y_wrap = mod(x)
                w_fold = mod.folded_weight()
                y_fold = torch.nn.functional.linear(x, w_fold)
                rel = float((y_wrap - y_fold).norm() / y_wrap.norm().clamp_min(1e-8))
                self.assertLess(rel, 1e-5)

    def test_joint_moe_router_and_3d_experts_transport_and_pollution_invariance(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from smb.pythafold import transport_one_block

        class _TinyRouter(nn.Module):
            def __init__(self, e_num, d_in):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(e_num, d_in) * 0.05)

            def forward(self, x):
                return F.linear(x, self.weight)

        class _TinyMoEExperts(nn.Module):
            def __init__(self, e_num, d_in, d_mid):
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.randn(e_num, 2 * d_mid, d_in) * 0.05)
                self.down_proj = nn.Parameter(torch.randn(e_num, d_in, d_mid) * 0.05)

            def forward(self, x, topk_idx, topk_w):
                out = torch.zeros_like(x)
                for e in range(self.gate_up_proj.shape[0]):
                    mask = topk_idx == e
                    if not bool(mask.any()):
                        continue
                    w_e = (topk_w * mask.float()).sum(dim=-1, keepdim=True)
                    gu = F.linear(x, self.gate_up_proj[e])
                    g, u = gu.chunk(2, dim=-1)
                    h = F.silu(g) * u
                    out = out + w_e * F.linear(h, self.down_proj[e])
                return out

        class _TinyMoEBlock(nn.Module):
            def __init__(self, e_num=4, d_in=64, d_mid=32):
                super().__init__()
                self.input_layernorm = nn.LayerNorm(d_in)
                self.self_attn = nn.Linear(d_in, d_in, bias=False)
                self.post_attention_layernorm = nn.LayerNorm(d_in)
                self.mlp = nn.Module()
                self.mlp.gate = _TinyRouter(e_num, d_in)
                self.mlp.experts = _TinyMoEExperts(e_num, d_in, d_mid)

            def forward(self, x, **kwargs):
                h = x + self.self_attn(self.input_layernorm(x))
                n = self.post_attention_layernorm(h)
                logits = self.mlp.gate(n)
                tw, ti = torch.topk(F.softmax(logits, dim=-1), k=2, dim=-1)
                tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                return h + self.mlp.experts(n, ti, tw)

        torch.manual_seed(42)
        block = _TinyMoEBlock(e_num=4, d_in=64, d_mid=32)
        prefix = 'blk'
        base_sd = {f'{prefix}.{k}': v.detach().clone() for k, v in block.named_parameters()}

        def _make_structured_expert(scale, seed):
            g = torch.Generator().manual_seed(seed)
            sd = {}
            for k, v in base_sd.items():
                if v.ndim == 2:
                    u = torch.randn(v.shape[0], 2, generator=g)
                    vt = torch.randn(2, v.shape[1], generator=g)
                    sd[k] = v + scale * (u @ vt)
                elif v.ndim == 3:
                    d3 = torch.stack([
                        torch.randn(v.shape[1], 2, generator=g) @ torch.randn(2, v.shape[2], generator=g)
                        for _ in range(v.shape[0])
                    ], dim=0)
                    sd[k] = v + scale * d3
                else:
                    sd[k] = v + scale * 0.1 * torch.randn(v.shape, generator=g)
            return sd

        exp1 = _make_structured_expert(0.05, 101)
        exp2 = _make_structured_expert(0.02, 202)
        # Isotropic Gaussian noise expert
        g_noise = torch.Generator().manual_seed(303)
        noise = {k: v + 0.05 * torch.randn(v.shape, generator=g_noise) for k, v in base_sd.items()}

        h_cur = {
            'd1': [torch.randn(1, 6, 64) for _ in range(3)],
            'd2': [torch.randn(1, 6, 64) for _ in range(3)],
            'general': [torch.randn(1, 6, 64) for _ in range(3)],
        }
        metas = {d: [{'raw_kw': {}} for _ in hs] for d, hs in h_cur.items()}
        h_base = {'general': [h.clone() for h in h_cur['general']]}

        folded_clean, _, _, _, diag_clean = transport_one_block(
            layer_mod=block, prefix=prefix,
            rd_base=lambda k: base_sd[k],
            rd_exps=[lambda k: exp1[k], lambda k: exp2[k]],
            rd_init=None, exp_domains=['d1', 'd2'],
            h_cur_by_dom=h_cur, h_base_by_dom=h_base, h_exp_by_idx=None, meta_by_dom=metas,
            device=torch.device('cpu'), steps=15, lr=1e-2, scalar_lr_mult=0.2,
            lora_rank=4, batch_per_dom=3, rho_gen=0.35, basis_norm_cap=6.0, seed=42,
        )
        self.assertLess(diag_clean['loss_best'], diag_clean['loss_init'])
        self.assertLess(diag_clean['fold_parity_err'], 1e-4)
        self.assertIn(f'{prefix}.mlp.gate.weight', folded_clean)
        self.assertIn(f'{prefix}.mlp.experts.gate_up_proj', folded_clean)
        self.assertIn(f'{prefix}.post_attention_layernorm.weight', folded_clean)

        # Polluted pool (+1 exact clone of exp1 + 1 isotropic Gaussian noise expert)
        folded_poll, _, _, _, diag_poll = transport_one_block(
            layer_mod=block, prefix=prefix,
            rd_base=lambda k: base_sd[k],
            rd_exps=[lambda k: exp1[k], lambda k: exp2[k], lambda k: exp1[k].clone(), lambda k: noise[k]],
            rd_init=None, exp_domains=['d1', 'd2', 'd1', 'd1'],
            h_cur_by_dom=h_cur, h_base_by_dom=h_base, h_exp_by_idx=None, meta_by_dom=metas,
            device=torch.device('cpu'), steps=15, lr=1e-2, scalar_lr_mult=0.2,
            lora_rank=4, batch_per_dom=3, rho_gen=0.35, basis_norm_cap=6.0, seed=42,
        )
        # Noise expert rejected to 0 weight; folded 3D MoE experts AND small-E router remain invariant to pollution!
        self.assertEqual(diag_poll['pi_block'][3], 0.0)
        rel_moe = float(
            (folded_poll[f'{prefix}.mlp.experts.gate_up_proj'] - folded_clean[f'{prefix}.mlp.experts.gate_up_proj']).norm()
            / folded_clean[f'{prefix}.mlp.experts.gate_up_proj'].norm().clamp_min(1e-8)
        )
        self.assertLess(rel_moe, 1e-4)
        rel_router = float(
            (folded_poll[f'{prefix}.mlp.gate.weight'] - folded_clean[f'{prefix}.mlp.gate.weight']).norm()
            / folded_clean[f'{prefix}.mlp.gate.weight'].norm().clamp_min(1e-8)
        )
        self.assertLess(rel_router, 1e-4)


if __name__ == '__main__':
    unittest.main()
