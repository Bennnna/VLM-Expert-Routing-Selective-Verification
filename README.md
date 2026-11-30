# Mathematical Analysis of Vision-Language Model Expert Routing and Selective Verification for Autonomous Driving Visual Question Answering

[![CI](https://github.com/Bennnna/VLM-Expert-Routing-Selective-Verification/actions/workflows/ci.yml/badge.svg)](https://github.com/Bennnna/VLM-Expert-Routing-Selective-Verification/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official reference implementation and offline audit archive for the manuscript:

> **Mathematical Analysis of Vision-Language Model Expert Routing and Selective Verification for Autonomous Driving Visual Question Answering**
> Jiwoo Jung, Sungwoo Kim, Yipene Cedric Francois Bassole, and Yunsick Sung

This repository provides:
1. **Complete, typed reference implementations** of every mathematical operator in Section 3 and Appendix C (`F(q)`, `m_e(q)`, Context Decoupling `P(x_q, q, C, h_d)`, SHA-256 anonymization `k_m`, `256x256` coordinate patch cropping `\tilde{x}_q`, `N`/`X` lexical filters, Stage-2 parameterized review operator `O_p`, and the fixed `\tau`-round `JSONv4` scene-level debate baseline).
2. **Exact analytical modules** for Proposition 1 call-budget schedules (`w_f`, `w_l`, `w_s`, output-equivalent lower bound over `W_p`, Eq. (2)), Equation (3) retrospective gain–loss decomposition, Equation (C.10) Fréchet bounds, and Proposition 2 cost-adjusted utility (`v(p, w)`, Eq. (4)) and Clopper–Pearson disagreement bounds (`z_bar_r`).
3. **Offline 40-log (14,650 QA) audit archive (`artifacts/Supplementary_File_S1.zip`, 2.1 MB)** containing all 50 disjoint physical-log identifiers, exact prompt templates, SHA-256 candidate prompt digests, anonymized Stage-2 review calls, gate decisions, and per-question scores so reviewers and readers can **independently verify Tables 1, 2, 3, 4, 5 and Propositions 1–2 on a CPU laptop in seconds** without GPU hardware or proprietary weights.

---

## Quick Start (Zero-GPU Independent Verification — < 10 Seconds)

Python 3.10+ is required. No GPU, dataset download, or model weights are needed for installation, tests, or the 40-log offline audit.

```bash
git clone https://github.com/Bennnna/VLM-Expert-Routing-Selective-Verification.git
cd VLM-Expert-Routing-Selective-Verification

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

# 1. Run full unit, contract, JSONv4 control-flow, proposition, and S1 parity test suite
pytest -v

# 2. Independently verify Tables 1, 2, 4, 5, Proposition 1 budgets, and Proposition 2 utilities
vlm-routing verify-s1

# 3. Reproduce all Table 3 question-only routing baselines (Uniform random, 5-fold Form CV x2, 1-NN TF-IDF, 5-fold Ridge CV)
vlm-routing compare-routers

# 4. Run zero-GPU synthetic Stage-1 + Stage-2 plumbing demo
vlm-routing demo
```

---

## Key Verified Results (40 DriveLM-nuScenes Logs, 14,650 Questions)

All values below are reproduced directly by `vlm-routing verify-s1` and `vlm-routing compare-routers`:

| Configuration | Open SPICE (2,922) | Binary Prefix (11,728) | ROUGE-L (14,650) | Replacements |
|---|---:|---:|---:|---:|
| Fixed 2B | **0.5757** | 0.5661 | 0.5943 | — |
| Fixed 4B | 0.4567 | 0.6273 | 0.6130 | — |
| Fixed 8B | 0.4229 | **0.7684** | 0.7160 | — |
| **Stage-1 Question-Granular Allocation** | **0.5757** | **0.7684** | **0.7556** | 0 |
| Fixed demonstration-response control | 0.5722 | 0.7681 | 0.7552 | — |
| Independent 1 + Gate (exploratory) | **0.5757** | **0.7684** | 0.7555 | 29 |
| Independent 2 + Gate (exploratory) | **0.5757** | **0.7684** | 0.7555 | 29 |
| Exchange 2 + Gate (exploratory) | **0.5757** | **0.7684** | 0.7554 | 38 |
| Single + Gate (diagnostic control) | 0.5754 | **0.7684** | 0.7554 | 35 |

- **Proposition 1 (Exchange 2, `d_p = 5`)**: `d_t(w_f) = 44,745`, `d_t(w_l) = 18,520`, `d_t(w_s) = 18,475` (exact output-equivalent minimum over `W_p`), vs. `E_4`-first `21,062` calls (saving 2,587 candidate calls and 45 review calls).
- **Table 3 (5-fold physical-log-disjoint CV)**: 5-fold CV Ridge achieves `0.5757` Open SPICE, `0.7563` Binary Prefix, and `0.7462` ROUGE-L (`5,707 / 1,578 / 7,365`), trailing Stage-1 by `+0.0121` `[0.0088, 0.0152]` on Binary Prefix and `+0.0094` `[0.0068, 0.0119]` on ROUGE-L.
- **Controlled 117-question subset (39 scenes)**: Removing multi-agent routing arguments under fixed selections increased Open SPICE from `0.3629` to `0.4411` (`+0.0782`), preventing argument-induced degradation relative to standalone Fixed 4B (`0.4355`), while broad Exchange 2 reduced Open SPICE from `0.5676` to `0.4108`.
- **Live one-round Context Decoupling & heterogeneous routing agents (`artifacts/expA_live_routing_audit.json`, 39 scenes / 117 QA)**: Fresh end-to-end live execution reproduced the original `LLaVA-v1.6 + Qwen3-VL-8B` decoupling gain (`0.3107` -> `0.4340`, `+0.1233`, 95% CI `[0.0750, 0.1759]`) with `39/39` (`100.0000%`) deterministic selection stability. Under a completely disjoint heterogeneous routing pair (`InternVL3.5-8B` + `LLaVA-OneVision-7B`), live selections shifted to `20 x 2B` and `19 x 4B` (`39/39` coupled/decoupled agreement, `0` invalid Judge terminations), yielding a smaller non-significant Open SPICE change (`0.4723` -> `0.4848`, `+0.0125`, 95% CI `[-0.0240, 0.0468]`), showing that decoupling magnitude depends on the routing-agent family and selected-expert mix.

---

## Manuscript-to-Code Map

| Manuscript Section / Equation | Implementation Module |
|---|---|
| §3.1, §3.2, Eq. (1): `F(q)`, `m_e(q)`, `P(x_q, q, C, h_d)`, `L(a_m)` | `src/vlm_routing/routing/stage1.py` |
| §3.4, Eqs. (C.1)–(C.3), §4.5.1: `JSONv4` parsers `U_a/U_u/U_e`, `B`, formatters `D_a/D_u/D_f/D_r`, scene-level runner | `src/vlm_routing/scene_baseline/protocol.py`, `runner.py` |
| §3.3, Eq. (C.4): SHA-256 anonymization `k_m`, eligible pool `I_q`, `K_q` | `src/vlm_routing/verification/anonymize.py` |
| §3.3: Zero-call `256x256` coordinate patch cropper `\tilde{x}_q` with black padding | `src/vlm_routing/verification/patch.py` |
| §3.3, Eqs. (C.5), (C.7)–(C.8): `f_c(q)`, `N(a_8)`, `X(a_4)`, `G_b`, `G_s`, `f_u`, `f_a` | `src/vlm_routing/verification/predicates.py` |
| §3.3, Eq. (C.6): Prompt builder, contract parsers `U_v`/`U_j`, `O_p`, 11-call shared runner | `src/vlm_routing/verification/contract.py`, `engine.py` |
| §3.3 Prop. 1, Eqs. (2), (C.9): Call budgets `d_t(w_f)`, `d_t(w_l)`, `d_t(w_s)` & output-equivalent lower bound over `W_p` | `src/vlm_routing/routing/schedules.py` |
| §3.3 Eq. (3), Eq. (C.10), Prop. 2 Eq. (4): Score decomposition, Fréchet (`l(p)`, `g(p)`), `v(p, w)`, Clopper–Pearson (`z_bar_r`) | `src/vlm_routing/evaluation/analytics.py` |
| §4.2 Table 3: Uniform random, 1-NN TF-IDF, 5-fold Form Classifier, 5-fold CV Ridge | `src/vlm_routing/baselines/routers.py` |
| §4.5.4 & §4.5.6: Image-intervention controls (`blank`, `shuffled`) & 5 rewording templates | `src/vlm_routing/evaluation/interventions.py` |
| §4.1–4.6: Offline S1 40-log auditor, ROUGE-L/SPICE wrappers & paired physical-log bootstrap | `src/vlm_routing/evaluation/audit_s1.py`, `metrics.py` |
| End-to-end manifest runners (`run-candidates`, `run-reviews`) & pinned HF FP16 backend | `src/vlm_routing/cli.py`, `backends/huggingface.py` |
| Appendix A–B: Exact 50 log splits, pinned model commit hashes (`2B/4B/8B/llava`), regexes, verbatim prompts | `configs/` |

---

## Repository Structure

```text
├── .github/workflows/ci.yml        # Automated pytest + S1 audit + Table 3 baseline CI
├── artifacts/
│   ├── Supplementary_File_S1.zip       # 2.1 MB anonymized 40-log audit archive (no images/references)
│   └── expA_live_routing_audit.json    # Anonymized 39-scene live Context Decoupling & hetero-agent audit
├── configs/
│   ├── physical_log_splits.json    # 40 evaluation / 6 ICL / 4 development disjoint log IDs
│   ├── inference_settings.json     # Pinned Qwen3-VL 2B/4B/8B & LLaVA commit hashes + decoding caps
│   ├── routing_rules.json          # Exact Stage-1 & selective-gate regular expressions
│   └── prompts/                    # Verbatim 6-shot expert & Stage-2 Agent/Single/Judge prompts
├── scripts/
│   ├── verify_s1_audit.py          # Standalone 1-command Table 1/2/4/5 + Prop. 1/2 verifier
│   └── run_router_baselines.py     # Standalone Table 3 5-fold CV router baseline runner
├── src/vlm_routing/                # Typed modular Python package
├── tests/                          # Comprehensive CPU unit, contract, and S1 parity test suite
├── DATASETS.md                     # Official DriveLM-nuScenes & nuScenes acquisition guide
├── LICENSE                         # MIT License (code only)
└── pyproject.toml                  # PEP 621 package specification ([gpu], [eval], [dev] extras)
```

---

## GPU Execution & Dataset Acquisition

To run fresh GPU inference against the pinned FP16 greedy checkpoints (`Qwen/Qwen3-VL-{2B,4B,8B}-Instruct` and `llava-hf/llava-v1.6-vicuna-7b-hf`), install the optional `[gpu]` and `[eval]` extras and follow [DATASETS.md](DATASETS.md):

```bash
python -m pip install -e ".[gpu,eval]"
export VLM_ROUTING_GPU_UUID="GPU-your-allocated-device-uuid"

# Run clean candidate generation and Stage-2 verification on a prepared DriveLM manifest
vlm-routing run-candidates --manifest manifest.jsonl --output candidates.jsonl --cache-dir /path/to/hf_cache
vlm-routing run-reviews --manifest manifest.jsonl --candidates candidates.jsonl --output reviews.jsonl --cache-dir /path/to/hf_cache
```

Model weights and raw DriveLM/nuScenes images are **not** bundled in this repository and remain governed by their respective upstream licenses.
