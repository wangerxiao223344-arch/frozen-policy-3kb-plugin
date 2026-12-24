# Plug-and-Play 3.3 KB Continual Adaptation and Surgical Unlearning for Frozen Robot Policies

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25614311.svg)](https://doi.org/10.5281/zenodo.25614311)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code archive, locked single-source JSON audit logs, figures, and LaTeX source for:

> **Minchen Ju** (Independent Researcher), *"Plug-and-Play 3.3 KB Continual Adaptation and Surgical Unlearning for Frozen Robot Policies,"* Zenodo Preprint (2026).  
> - **Version v1 DOI**: https://doi.org/10.5281/zenodo.25614311 (includes 6-page PDF + 60 s side-by-side video `unitree_g1_60s_showdown.mp4`)  
> - **Latest Version (Concept DOI)**: https://doi.org/10.5281/zenodo.25614310  
> - **Contact**: `625280492@qq.com`

---

## Core Idea

Zero weight modifications, zero `task_id` labels, zero replay buffers. A single external zero-gradient plugin (`4 × 824 B = 3,296 B = 3.22 KiB` per factor set in packed `fp32` for legged robots; `3,168 B = 3.09 KiB` in `float64` for two `11→7` Franka Panda leaves) sits outside arbitrary frozen policies:

1. **Dual-Timescale Parallel Residual (`SpinalReflex ∥ FactorArchive`)** arbitrated via Schmitt hysteresis.
2. **Contact-Gated Gait-Phase AR(1) Pre-Whitened GLRT** with data-independent Monte Carlo Bonferroni thresholds (`K=40, α≤0.05, h_fast=9.30`) and an `R0`-calibrated acute impulse-derivative recovery gate.
3. **Autonomous Kawato Feedback-Opposition Self-Auditor** separating severely opposing poisoned slots (`TOMBSTONE_DELETED`, `<0.04 ms`, `0.0` sibling damage) from benign regime-mismatched legal factors (`DOWNWEIGHT_KEEP`, `0%` false deletion).
4. **MuJoCo 4.2 State-Preservation Fix (`mj_set_const_safe`)**: eliminates a silent `mj_setConst(model, data)` teleportation bug (`Arm3: 0.85 rad`, `Tabletop: 0.9667`, `Go2: 1.6062 m` → `0.0`).

---

## Verified Headline Results (Single-Source JSON Logs)

| Benchmark | Frozen Backbone | Key Result | Source Log |
| :--- | :--- | :--- | :--- |
| **`Arm3`** (3-DoF) | PD baseline | Return-to-`R0`: **`0.0223 / 0.0347`** vs `FF-RLS 0.9578 / 1.1209`; `±15%` `30/30` | `mj_setconst_legacy_clean_audit.json` |
| **`Tabletop`** push | PD + P-CBF | `MidSwitch`: **`10/10`** (`0` coll.); `C4=0.5202` *(honest: `C3=0.7235` trails `HardLeaf 0.4903`)* | `mj_setconst_legacy_clean_audit.json` |
| **`Unitree Go2`** | Frozen PPO ONNX | `S3` `35 N` shove false splits: **`0% / 0% / 3.3%`** vs raw `0% / 43.3% / 93.3%`; `C1m`: **`10/10`** *(honest: `Exam 1B` `3/10` vs `FF-RLS 5/10`; `C2m μ=0.18` `0/10` clear)* | `embodied_mujoco_step56_go2_report.json`, `step57_go2_patch.json` |
| **`Unitree G1` (29-DoF)** | Frozen PPO ONNX | `Exam 1B`: **`8/8`** vs `FF-RLS 0/8`, simplified `RoboAda`-style `0/8`, `IMM-4 5/8`; `OBS`: **`29/30`** vs raw `0/30`; Gated `S3`: `0%/6.7%/60%` (`±15%=30/30`); Poison delete: **`10/10` (`0.032 ms`, `0.0` dmg, `0/10→8/10`)** | `embodied_mujoco_step65_g1_final_report.json` |
| **`G1` `4×2` Cross-Regime** | Frozen PPO ONNX | Poison **`10/10`** (`0.02178 ms`); Clean + mismatched (`F1` in `F2`, `F2` in `F1`): **`0/30` false deletes** (`F1` in `F2`: `DOWNWEIGHT_KEEP 10/10`, `9/10` surv.) | `g1_cross_regime_neg_control_report.json` |
| **`Franka` (`LIBERO`)** | Frozen `lerobot/smolvla_libero` (`450M`, `fp32`) | `R0`: **`15/15`** (FPR `0.238%`, vis `0/15`); `OOD1`: **`2/9→6/9`**; `OOD2`: **`0/3→3/3`**; `C1` lights: **`3/3` (`0` blind)**; `C2` occ.: **`3/3` (`2` blind)**; Poison: **`0/5→5/5` (`0.00283 ms`, `0.0` dmg)**; Benign: **`0/5` false deletes** *(honest: `OOD3 0.58×` `0/3`, `C3` bowl removal `0/3`)* | `vla_smolvla_libero_phaseB_report.json` |

---

## Instant Reproducibility Check (Pure Python, No GPU Needed)

Verify every single number in the paper directly from the 6 locked JSON audit logs:

```bash
python verify_paper_numbers.py
```

Regenerate all 4 vector PDF + 300-DPI PNG paper figures (`matplotlib` + `numpy`):

```bash
python paper/plot_all_figs.py
```

---

## Repository Layout

```text
├── verify_paper_numbers.py        # 1-command audit of all 6 locked JSON logs
├── CITATION.cff                   # Standard academic citation metadata
├── LICENSE                        # MIT License
├── figs/                          # fig1_arch .. fig4_smolvla_and_unlearning (.pdf/.png)
├── paper/
│   ├── main_v2.tex                # IEEEtran 6-page LaTeX source (v2, Minchen Ju)
│   ├── references.bib             # Verified BibTeX bibliography
│   └── plot_all_figs.py           # Portable relative-path figure generator
└── gauntlet/
    ├── mujoco_safe_utils.py       # mj_set_const_safe() state-preservation fix
    ├── g1_step6_env.py            # Unitree G1 29-DoF MuJoCo 4.2 environment
    ├── go2_step5_env.py           # Unitree Go2 MuJoCo 4.2 environment
    ├── embodied_mujoco_step65_g1_final.py
    ├── run_g1_cross_regime_neg_control.py
    ├── vla_smolvla_plugin.py      # 3,168 B Panda torque plugin + EMA visual sentinel
    ├── run_vla_smolvla_libero_phaseB.py
    ├── ...                        # Transitive gauntlet dependencies (20 scripts total)
    ├── home3d/home3d_brain.py     # StatBoundSentinel reused by vla_smolvla_plugin.py
    └── outputs/                   # All 6 locked single-source JSON audit logs
```

> **Path Note for Full Simulation Re-Runs**: Several archived MuJoCo simulation scripts contain original development paths (`g:\新模型\...`) and expect local `mujoco_menagerie` / exported PPO ONNX assets (and WSL2 `lerobot[smolvla]` + `hf-libero` for `run_vla_smolvla_libero_phaseB.py`). No pretrained policy weights are modified or redistributed in this repository. All reported results can be audited directly via `python verify_paper_numbers.py` against `gauntlet/outputs/*.json`.

## Citation

```bibtex
@misc{ju2026plugin3kb,
  author       = {Ju, Minchen},
  title        = {Plug-and-Play 3.3 KB Continual Adaptation and Surgical Unlearning for Frozen Robot Policies},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25614311},
  url          = {https://doi.org/10.5281/zenodo.25614311}
}
```
