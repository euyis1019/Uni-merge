---
name: unimerge-auto-merge
description: >-
  Discover compatible same-base LLM/MLLM specialists, audit upstream licenses, source or
  validate answer-free calibration datasets across 9 built-in domains or custom public train
  splits, and run training-free model merging via Uni-merge (CADS-Flow, CalibFlow, WUDI, and
  all activation-calibrated or data-free baselines).
---

Run from the Uni-merge repository root. Keep the requested base, specialist roles, GPU allocation, and output location. Stop at the requested stage.

This workflow prepares answer-free calibration inputs for **all activation-calibrated baselines** in Uni-merge (including `invspec`, `pythafold`, `calibflow`, `cads-flow`, `modulefit`, `regmean-plusplus`, `esm`, and `regmean`) and skips data collection for data-free baselines (`wudi`, `optmerge`, `ta`, `mean`).

## 1. Discover, profile, and audit licenses

```bash
python scripts/auto_merge.py discover --base Qwen3.5-9B --license-allow apache-2.0,mit
python scripts/auto_merge.py plan --base /models/base --expert ocr=/models/ocr \
  --expert code=/models/code --calib-dir /data/calib --gpus 0,1 \
  --output /outputs/ocr-code/model --write-plan /outputs/ocr-code/plan.json
```

Confirm the exact same base revision and dense Qwen3.5 architecture for every checkpoint. A matching parameter scale alone is insufficient. For remote Hugging Face IDs, report the generated download commands. After authorized downloads, replan with local paths and inspect the actual tensor inventory. Use `--offline` to skip model API calls.

Surface all upstream terms before publishing weights. Flag **restricted** (OpenRAIL-M or `other`) for derivative-use review, **attribution** (CC-BY-4.0) for notices, and **unspecified** for manual verification. Do not publish without explicit authorization.

### 10 Battle-Tested Expert Selection Rules (Fail-Closed & Balancing Playbook)

Apply these rules distilled across 0.8B–125B dense and Sparse-MoE merges (487-specialist Expert Radar) whenever curating a new expert pool:

1. **Reject "high-download traps"**: Do not rank by downloads alone. Eliminate (a) pure quantized repackagings (GGUF/FP8/AWQ/EXL2 with zero task delta), (b) abliterated / uncensored variants that erase safety refusal, and (c) lineage-drifted checkpoints with modified vocabularies, `chat_template` special tokens, or mismatched base revisions.
2. **License & weight-format priority**: Prefer root-verified **Apache-2.0 / MIT** checkpoints. When both exist for a domain, prefer **Full BF16** (or high-rank 2D/3D PEFT LoRA / lossless SparseDelta) over ultra-low-rank LoRA (e.g., `r=4`).
3. **Architecture-sensitive layer hygiene**: Isolate text-only LLMs from visual towers (`--visual-policy exclude_text_only`); reject experts that corrupt MoE routers (`mlp.gate`), PLE / N-gram tables, or audio towers; verify tied `embed_tokens`/`lm_head` integrity on Gemma-4 families.
4. **One orthogonal peak per capability quadrant**: Keep at most **one** high-purity champion per domain (Math/Reasoning, Code/SWE, Tool/Decision, Safety/IFEval, Spatial/Fine-Grained Vision, OCR/Doc/Chart, GUI Grounding, Long-Context/Writing). Duplicate same-domain experts compete in shared activation subspaces and dilute rare skills.
5. **Scale-aware expert count ($K$)**:
   - **0.8B–4B Dense**: `K = 8–10` is the sweet spot; at `K = 16` use `modulefit` or anchored `calibflow` (data-free `wudi` collapses).
   - **9B–35B Dense / MoE**: `K = 10` is the most balanced generalist pool (e.g., 5 LLM + 5 MLLM, or 7 LLM + 3 MLLM on new backbones where verified MLLMs are scarce — never pad with weak visual adapters).
   - **100B+ Sparse-MoE (512E)**: Prefer **`K = 5–8` high-SNR specialists** rather than high $K$.
6. **Guard against Safety Erasure (Safety + Anchor)**: Task-only specialists collaboratively wash out base refusal subspaces (in 35B-A3B without anchor, OR-Bench toxic refusal dropped from `44.0%` to `6.2–13.2%`). Exclude uncensored checkpoints, include an explicit **Safety / Alignment** specialist when available, and always enable a zero-target **General + Safety Anchor** (`--lambda-gen 1.0`, unlabeled general + safety boundary prompts) in `calibflow`.
7. **Counterbalance CoT bloat & looping**: Inspect output token length and `</think>` closure rate, not only headline accuracy. When including heavy long-thinking reasoning specialists, pair with a concise / anti-slop / decision-calibrated specialist (and on small bases, a clean termination/unloop specialist can self-heal base repetition loops with zero training).
8. **Protect negative-transfer hotspots (`Chart/OCR/Embodied → GUI/Grounding`)**: Coordinate-sensitive GUI and grounding skills suffer the sharpest cross-domain forgetting (`-31` to `-51 pp`). Whenever heavy Chart, OCR, or Embodied experts enter a multimodal pool, balance them with a strong GUI/Grounding expert and activation calibration (`calibflow` / `modulefit`), and cap outlier update-energy norms via `--calibflow-trust-cap`.
9. **Verified positive delta over Base**: Prefer verifiable `Score(Expert) > Score(Base)` on a concrete target benchmark over popularity; on strong frontier bases (27B–125B), unverified fine-tunes often underperform Base and add pure variance.
10. **Bind every specialist 1:1 to evaluation**: Map each selected expert to 1–2 target specialist benchmarks (for Strict Absorption) plus a fixed Common-7/8 generalist suite (for General Retention) before merging.

### Solver Selection: `InvSpec`, `PythaFold`, `CalibFlow / TR-CalibFlow`, & `ModuleFit`

All spectral-flow variants (`calibflow`, `invspec`) share frozen-Base Gram calibration, while `pythafold` eliminates Gram caches completely (`0 GB` Gram) via foldable block-wise nonlinear transport that unlocks MoE routers (`mlp.gate`):

| Regime | Recommended Solver | Key Flags | When to Pick |
| :--- | :--- | :--- | :--- |
| **9B–12B+ Dense / Hybrid VLM** | **`invspec`** | `--baseline invspec --lambda-gen 1.0 --general-data ...` | Best Pareto frontier on 25-bench Qwen3.5-9B & Gemma-4-12B-IT (`23–35×` faster than `eigh`, zero clone/noise drift, 0-FLOP `CoNorm`). |
| **256E+ Sparse-MoE / 0-GB Gram** | **`pythafold`** | `--baseline pythafold --parameter-scope qwen4-moe --general-data ... --general-samples 72` | **0 GB Gram**, natively unlocks MoE Top-K routers alongside 3D experts and 1D norms; #1 on cross-regime 4B & 35B MoE 8-bench general suite. |
| **0.8B–2B Dense (high conflict / `K ≥ 12`)** | **`modulefit`** | `--baseline modulefit` | Compact capacity where hierarchical linear → attention → FFN → block fitting shines. |
| **27B–31B Heterogeneous Dense** | **`TR-CalibFlow`** | `--baseline calibflow --calibflow-init-mode zero --calibflow-trust-cap 0.35 --lambda-gen 1.0` | Tames heterogeneous community update magnitudes (up to `185×` energy spread) while preserving generalist stability. |
| **35B–125B+ Sparse-MoE (Gram-anchored)** | **`TR-CalibFlow-MoE`** | `--baseline calibflow --calibflow-init-mode zero --calibflow-trust-cap 0.025 --lambda-gen 1.0 --calibflow-moe-lambda-ratio 1.0` | Adds Frobenius trust-region capping, unrouted slice protection (`α_{k,e}=0`), and MoE-level safety anchoring. |

## 2. Source or validate answer-free expert calibration data

Support both **self-provided local files** (`--dataset ROLE=/abs/path.jsonl`) and **agent-sourced public training data**. Skip this step for data-free baselines.

### 6-Angle Expert Data Sourcing Protocol

When asked to source calibration data for any specialist (standard or custom vertical), evaluate every expert along all six dimensions before writing files:

1. **Model card & training lineage**: Inspect the expert's Hugging Face model card (`README.md`), tags, `config.json`, and `chat_template.jinja`. Identify its base, modality (`LLM` vs `MLLM`), primary languages, capability focus, and any training corpora or evaluation benchmarks cited by the authors.
2. **Sub-task focus & granularity**: Match the expert's exact input distribution instead of picking a coarse bucket blindly:
   - **OCR**: distinguish *documents/forms/charts* (`HuggingFaceM4/DocumentVQA`, `InfoVQA` train) vs *handwritten/math formulas* (`deepcopy/MathWriting-human` train) vs *scene text* (`ocrvqa` / `textvqa` train).
   - **GUI**: distinguish *single-step desktop/web element grounding* (`showlab/ShowUI-desktop`, `agentsea/wave-ui` train) vs *multi-step UI navigation trajectories* (`osunlp/Multimodal-Mind2Web` train).
   - **Verticals (medical, e-commerce, embodied, code, finance, multilingual)**: align image modality (e.g., radiology/pathology vs natural photos), language mix, and task style (MCQ, free-form QA, coding problem, spatial grounding).
3. **Prompt & resolution fidelity**: Match the expert's expected input format (`<image>\n...`, optional system prompt) and preserve authentic image resolution (never downscale dense OCR scans or GUI screenshots into illegibility). Keep text-only experts strictly `images: []`.
4. **Strict answer-free & anti-leakage hygiene**: Use **`train` splits only**. Never draw samples from any evaluation benchmark's `test`, `dev`, or `validation` holdouts (e.g., exclude `DocVQA-val`, `ScreenSpot`, `MATH-500`, `MMStar`). Strip all reference fields (`answer`, `answers`, `solution`, `response`, `bbox`, `point`, `cop`, `rationales`, and `assistant` turns).
5. **Sample budget, diversity & general anchor**: Expert count is unrestricted (`K ≥ 2`). Prepare `16–256` deduplicated samples per expert for `cads-flow` / `calibflow` (default `256`: `16` suffices for fast runs or scarce-data domains, `192–256` is recommended for large multi-expert pools; `256` for `modulefit`), covering diverse sub-tasks within the domain. For `calibflow` with positive `--lambda-gen` (recommended `1.0`), also prepare `general_anchor.jsonl` (`16–256` rows, default `256`: 50% general text + 50% general multimodal).
6. **Dataset license & strict validation**: Prefer ungated public datasets, store images as verified local absolute-path PNGs, and validate every JSONL before running the merge launcher.

### Build & verify calibration files

First check whether the built-in 9-domain + `general_anchor` builder covers the expert's exact focus:

```bash
python scripts/prepare_calib.py --list-domains
python scripts/prepare_calib.py --domains ocr,gui,code,general_anchor --samples 256 --out /data/calib
```

If an expert requires a more specialized public `train` dataset not in the 9 built-in domains (e.g., handwritten OCR, mobile GUI, domain-specific vertical), fetch `train`-split rows from Hugging Face Datasets Server (`https://datasets-server.huggingface.co/rows`), strip all answer fields, save verified PNGs with absolute paths under `/data/calib/images/<role>/`, and emit `{"question": ..., "images": [...]}` UTF-8 JSONL.

Always run strict validation on **every** generated or self-provided file:

```bash
python scripts/prepare_calib.py --validate /data/calib/*.jsonl --min-samples 256 --strict-answer-free
```

Before proceeding to preflight, present a concise **Expert Data Selection & Anti-Leakage Table** to the user with columns: `Role | Expert Focus | Selected Dataset (Config / Split) | Why It Matches | Excluded Eval Sets | Validated Rows`.

## 3. Run the preflight

Run the plan's `dry_run_command` (`python scripts/merge.py ... --dry-run`) or repeat the local plan with `--run-dry-run`. Check the base, tokenizer, GPU IDs, and free disk space for inputs, scratch, and output. Confirm `--parameter-scope with-vision` for multimodal merging and `--visual-policy exclude_text_only` for mixed LLM + MLLM pools. Resolve every mismatch before launching.

## 4. Execute, verify, and clean up

Only for an explicitly authorized merge, run the reviewed `merge_command` or repeat the local plan with `--execute`. Leave `--cads-gram-cache` off for single-`λ` runs; only use a dedicated local scratch cache when sweeping multiple `--lambda-gen` values on a frozen anchor.

Check the launcher records for `DELIVERY.json`, `COMPLETE.json`, and `merge_manifest.json` when emitted. Confirm the exported checkpoint path and verification status. Remove only job-owned temporary staging or Gram caches after verification; preserve source checkpoints, merged outputs, and audit records.

## Copy-and-Run Prompt Template (Antigravity / Claude Code / Codex / OpenClaw)

Users can fill in the bracketed fields below and paste directly into any coding agent:

```markdown
Follow `skills/unimerge-auto-merge/SKILL.md` and `docs/CALIBRATION_DATA.md` in Uni-merge to source expert calibration data and run preflight for my merge.

### My Merge Spec
- **Shared Base**: `[e.g., Qwen/Qwen3.5-9B or /abs/path/to/base]`
- **Target Specialists (with task focus)**:
  1. `ocr` = `[HF repo or /abs/path]` | Focus: `[e.g., high-resolution document & table OCR]`
  2. `gui` = `[HF repo or /abs/path]` | Focus: `[e.g., desktop & web UI element grounding]`
  3. `code` = `[HF repo or /abs/path]` | Focus: `[e.g., Python/C++ algorithmic & repo coding]`
- **Calibration Data Mode**: `[Auto-source public train splits / Use my local ROLE=/abs/path.jsonl and auto-source the rest]`
- **Method & Hardware**: `[calibflow (recommended, --lambda-gen 1.0) / cads-flow]`, `[16-256, default 256]` samples/expert, GPUs `[0,1,2,3]`, output `[/abs/path/to/output/model]`

### Required Steps
1. Profile each expert (shared base, modality, vision tower, upstream license risks).
2. Source or validate strictly answer-free `train`-only calibration JSONLs matching each expert's exact focus (and `general_anchor.jsonl` for CalibFlow), and print the **Expert Data Selection & Anti-Leakage Table**.
3. Run `scripts/prepare_calib.py --validate ... --strict-answer-free` and `scripts/merge.py ... --dry-run`.
4. Stop after dry-run and show me the data table and final merge command for approval before executing.
```
