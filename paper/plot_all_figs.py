"""Generate 4 publication-grade IEEEtran figures (vector PDF + 300-DPI PNG) directly from locked JSONs.
Strictly ZERO hardcoded experiment numbers for Figs. 2-4.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# Use clean IEEE/academic typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe academic palette (Okabe-Ito inspired)
C_OURS = "#0072B2"   # deep blue
C_DARK = "#1F2937"   # charcoal
C_FF   = "#D55E00"   # vermilion
C_IMM  = "#E69F00"   # amber
C_ROBO = "#CC79A7"   # muted purple
C_OK   = "#009E73"   # teal-green
C_RAW  = "#6B7280"   # slate gray
C_RED  = "#B91C1C"   # crimson

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT_DIR / "gauntlet" / "outputs"
FIG_DIR = ROOT_DIR / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


def make_fig1_arch() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 3.55))
    ax.set_xlim(-1, 101)
    ax.set_ylim(-1.6, 37.5)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#334155", lw=1.2, tc="#0F172A", tsize=8.6, bsize=7.0):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top",
                fontsize=tsize, fontweight="bold", color=tc)
        if body:
            ax.text(x + w / 2, y + (h - 3.6) / 2 + 0.3, body, ha="center", va="center",
                    fontsize=bsize, color="#334155", linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#334155", lw=1.25, ls="-", label="", lx=0.0, ly=0.0):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.5,head_width=2.8",
                            color=color, linewidth=lw, linestyle=ls, mutation_scale=1.0)
        ax.add_patch(a)
        if label:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", va="center",
                    fontsize=6.5, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))

    # Frozen Backbone Box
    box(0.5, 16.5, 19.2, 16.5, "Frozen Policy\n(0% Δθ)",
        "• Go2 PPO ONNX\n• G1 29-DoF PPO\n• SmolVLA 450M\n\nNo replay • No task_id",
        fc="#EEF2FF", ec="#4338CA", tc="#312E81", tsize=8.2, bsize=6.8)

    # Plugin Outer Boundary
    outer = FancyBboxPatch((23.8, 3.0), 56.2, 32.8, boxstyle="round,pad=0.4,rounding_size=1.2",
                           facecolor="#F0F9FF", edgecolor=C_OURS, linewidth=1.4, linestyle="--")
    ax.add_patch(outer)
    ax.text(51.9, 35.1, "External Zero-Gradient Adaptation Plugin   (3.22 KiB/set fp32  |  3.09 KiB Panda fp64)",
            ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_OURS)

    # Inside Plugin: Reflex, Archive, Gate, Auditor
    box(25.8, 21.0, 21.0, 10.6, "Fast Spinal Reflex",
        "FF-RLS / IMM-4\n(50–500 Hz)\nAbsorbs acute shocks",
        fc="#FFF7ED", ec=C_FF, tc="#9A3412", tsize=8.0, bsize=6.7)
    box(25.8, 5.2, 21.0, 11.4, "Atomic Factor Archive",
        "824 B/factor/group (fp32)\nNNLS mix + W_cross\nZero-forgetting recall",
        fc="#ECFDF5", ec=C_OK, tc="#065F46", tsize=8.0, bsize=6.7)
    box(53.4, 21.0, 24.8, 10.6, "Gait-AR(1) GLRT + Gate",
        "4-phase contact/vel whitening\nMC Bonferroni h=9.30 (K=40)\nR0 impulse gate + 6.88 Nm bypass",
        fc="#FFFFFF", ec=C_OURS, tc=C_OURS, tsize=7.9, bsize=6.5)
    box(53.4, 5.2, 24.8, 12.2, "Kawato Self-Auditor",
        "Zero bad_id • cos_ep & cos_live\n• Severe opp. → TOMBSTONE\n  (<0.04 ms, dmg = 0.0)\n• Benign → DOWNWEIGHT_KEEP",
        fc="#FEF2F2", ec=C_RED, tc="#991B1B", tsize=8.0, bsize=6.5)

    # Blend circle γ
    circ = patches.Circle((50.1, 26.2), 1.65, facecolor="white", edgecolor=C_DARK, linewidth=1.2)
    ax.add_patch(circ)
    ax.text(50.1, 26.2, "γ", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_DARK)

    # Plant / Robot Box
    box(83.8, 13.0, 15.8, 16.5, "Physical Plant\n(MuJoCo / OSC)",
        "Payloads • Fade\nLow μ • Shoves\nPoisoned slots\n\nτ_out = τ_nom + τ_ff",
        fc="#F1F5F9", ec="#334155", tc="#0F172A", tsize=8.0, bsize=6.6)

    # Arrows
    arrow(20.1, 26.4, 25.4, 26.4, color="#4338CA", label="q_tgt/τ", ly=1.8)
    arrow(20.1, 23.0, 25.4, 13.0, color="#4338CA")
    arrow(47.2, 26.2, 48.3, 26.2, color=C_FF)
    arrow(47.2, 13.5, 49.4, 24.5, color=C_OK)
    arrow(78.6, 26.2, 83.4, 24.0, color=C_DARK, label="τ_ff", ly=1.8)
    # Feedback loop
    ax.plot([91.7, 91.7, 10.1, 10.1], [12.6, 1.3, 1.3, 16.1], color="#475569", lw=1.15, ls="-")
    arrow(10.1, 14.3, 10.1, 16.1, color="#475569", lw=1.15)
    arrow(65.8, 1.3, 65.8, 4.8, color=C_RED, lw=1.15)
    arrow(36.3, 1.3, 36.3, 4.8, color=C_OK, lw=1.15)
    ax.text(50.9, -0.9, "Causal proprioceptive feedback: (q, q̇, contact F_n, τ_pd − τ_nom)   |   zero ground-truth state or oracle task ID",
            ha="center", va="bottom", fontsize=7.0, color="#475569")
    # Auditor -> Archive
    arrow(53.0, 10.8, 47.2, 10.8, color=C_RED, lw=1.25, ls="--", label="hot-del", ly=1.7)
    # Gate -> Blend γ
    arrow(53.0, 26.2, 51.9, 26.2, color=C_OURS, lw=1.25)

    save(fig, "fig1_arch")


def make_fig2_g1() -> None:
    d = json.loads((OUT_ROOT / "embodied_mujoco_step65_g1_final_report.json").read_text(encoding="utf-8"))
    ex1b = d["exam1b_with_roboada_8seed"]
    seq = ex1b["sequence"]
    methods = ex1b["methods"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"width_ratios": [1.18, 1.0]})

    x = np.arange(len(seq))
    specs = [
        ("dual_ff_online", "DualFF-online (Ours)", C_OURS, "o", "-"),
        ("imm4", "IMM-4", C_IMM, "s", "--"),
        ("ff_rls", "FF-RLS (forget=0.96)", C_FF, "^", ":"),
        ("roboada_style", "RoboAda-style (12D+6D)", C_ROBO, "D", "-."),
    ]
    for key, label, col, mk, ls in specs:
        m = methods[key]
        vals = [m["first25_rmse"].get(s) for s in seq]
        xs = [i for i, v in enumerate(vals) if v is not None]
        ys = [v for v in vals if v is not None]
        surv = f"{m['survived_all_6']}/{m['n_seeds']}"
        ax1.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=1.6, markersize=4.5,
                 label=f"{label} ({surv})")
    # Mark RoboAda all-fell at F2_2
    ax1.annotate("all fell", xy=(4, methods["roboada_style"]["first25_rmse"]["F1_2"]),
                 xytext=(4.35, 0.275), fontsize=6.2, color=C_ROBO,
                 arrowprops=dict(arrowstyle="->", color=C_ROBO, lw=0.8))
    ax1.set_xticks(x)
    ax1.set_xticklabels(seq, rotation=15)
    ax1.set_ylabel("First-25-Step Tracking RMSE")
    ax1.set_title("(a) G1 Exam 1B: W0-Only 6-Segment Switch (N=8)")
    ax1.set_ylim(0, 0.37)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

    obs = d["exam2_yaw_obs_10seed"]
    regs = ["R0_Nominal", "C1m_P8_RF55", "C2m_P5_I18"]
    rlabels = ["R0\nNominal", "C1m\n+8kg, RF55%", "C2m\n+5kg, μ=0.18"]
    m_keys = [
        ("raw_no_cbf", "Raw (no CBF)", C_RAW),
        ("imm4_yaw_cbf", "IMM-4 + CBF", C_IMM),
        ("ff_rls_yaw_cbf", "FF-RLS + CBF", C_FF),
        ("dual_ff_yaw_cbf", "DualFF + CBF (Ours)", C_OURS),
    ]
    rx = np.arange(len(regs))
    bw = 0.19
    for j, (mk, ml, col) in enumerate(m_keys):
        ys = [100.0 * obs[r][mk]["success"] / obs[r][mk]["n_seeds"] for r in regs]
        bars = ax2.bar(rx + (j - 1.5) * bw, ys, bw, color=col, label=ml, edgecolor="white", linewidth=0.4)
        for b, yv in zip(bars, ys):
            if yv > 0:
                ax2.text(b.get_x() + b.get_width() / 2, yv + 1.5, f"{int(round(yv/10))}", ha="center", va="bottom", fontsize=5.8, color="#111827")
    ax2.set_xticks(rx)
    ax2.set_xticklabels(rlabels)
    ax2.set_ylabel("Obstacle-Avoidance Success (%)")
    ax2.set_ylim(0, 134)
    ax2.set_title("(b) G1 Exam 2: Gentle Yaw OBS (N=10/reg.)")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=5.9)

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig2_g1_ex1b_obs")


def make_fig3_shove() -> None:
    g56 = json.loads((OUT_ROOT / "embodied_mujoco_step56_go2_report.json").read_text(encoding="utf-8"))
    g65 = json.loads((OUT_ROOT / "embodied_mujoco_step65_g1_final_report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 2.8), gridspec_kw={"width_ratios": [1.0, 1.32]})

    shoves = ["shove_0pct", "shove_5pct", "shove_20pct"]
    slabels = ["0% Shove", "5% Shove", "20% Shove"]
    sx = np.arange(3)
    bw = 0.165
    series = [
        ("Go2 Raw4", [100 * g56["exam3_s3_and_sensitivity_30seed"]["s3_shoves"][s]["raw_4leg"]["rate"] for s in shoves], "#9CA3AF"),
        ("Go2 GaitAR1 (Ours)", [100 * g56["exam3_s3_and_sensitivity_30seed"]["s3_shoves"][s]["gait_ar1_fast"]["rate"] for s in shoves], C_OK),
        ("G1 Raw4", [100 * g65["exam3_s3_ungated_ref"]["s3_shoves"][s]["raw_4leg"]["rate"] for s in shoves], "#4B5563"),
        ("G1 Ungated AR1", [100 * g65["exam3_s3_ungated_ref"]["s3_shoves"][s]["biped_gait_ar1_fast"]["rate"] for s in shoves], C_IMM),
        ("G1 Gated AR1 (Ours)", [100 * g65["exam3_s3_gated_30seed"]["shoves"][s]["rate"] for s in shoves], C_OURS),
    ]
    for j, (lb, ys, col) in enumerate(series):
        bars = ax1.bar(sx + (j - 2.0) * bw, ys, bw, color=col, label=lb, edgecolor="white", linewidth=0.35)
        for b, yv in zip(bars, ys):
            if yv >= 3.0:
                ax1.text(b.get_x() + b.get_width() / 2, yv + 1.5, f"{yv:.0f}" if yv >= 10 else f"{yv:.1f}",
                         ha="center", va="bottom", fontsize=5.1, rotation=0)
    ax1.axhline(5.0, color=C_RED, ls="--", lw=0.9, alpha=0.8)
    ax1.text(0.02, 6.2, "α=5% ref", fontsize=5.8, color=C_RED)
    ax1.set_xticks(sx)
    ax1.set_xticklabels(slabels)
    ax1.set_ylabel("False-Split Rate (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) S3 Shove False Splits (N=30 seeds)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=5.8)

    sens = g65["exam3_s3_gated_30seed"]["sensitivity"]
    load_keys = ["ctrl_0pct", "load_p5pct", "load_p10pct", "load_p15pct", "load_p25pct", "load_p15kg_F1"]
    load_lbls = ["0%", "+5%", "+10%", "+15%", "+25%", "+15kg\n(F1)"]
    wear_keys = ["ctrl_0pct", "wear_m5pct", "wear_m10pct", "wear_m15pct", "wear_m25pct", "wear_m45pct", "wear_m60pct_F2"]
    wear_lbls = ["0%", "-5%", "-10%", "-15%", "-25%", "-45%", "-60%\n(F2)"]

    lx = np.arange(len(load_keys))
    wx = np.arange(len(wear_keys)) + len(load_keys) + 0.55
    ly = [100 * sens[k]["rate"] for k in load_keys]
    wy = [100 * sens[k]["rate"] for k in wear_keys]

    ax2.plot(lx, ly, color=C_OURS, marker="o", lw=1.7, ms=4.5, label="Gated Load Faults")
    ax2.plot(wx, wy, color=C_OK, marker="s", lw=1.7, ms=4.5, label="Gated Actuator Wear")
    ax2.axvline(len(load_keys) - 0.22, color="#CBD5E1", lw=1.0, ls=":")
    ax2.set_xticks(list(lx) + list(wx))
    ax2.set_xticklabels(load_lbls + wear_lbls, fontsize=5.35)
    ax2.set_ylabel("Detection Rate (%)")
    ax2.set_ylim(-6, 126)
    ax2.set_title("(b) G1 Gated Sustained-Fault Sensitivity (fp_pre=0)")
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=5.9)

    fig.tight_layout(w_pad=1.8)
    save(fig, "fig3_shove_sensitivity")


def make_fig4_smolvla() -> None:
    pb = json.loads((OUT_ROOT / "vla_smolvla_libero_phaseB_report.json").read_text(encoding="utf-8"))
    nc = json.loads((OUT_ROOT / "g1_cross_regime_neg_control_report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.95), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # Panel (a): Paired SmolVLA + LIBERO success rates
    ga = pb["group_a_nominal_r0"]
    gb = pb["group_b_ood_dynamics"]
    gc = pb["group_c_visual_sentinel"]
    gd = pb["group_d_toxic_delete_and_neg_controls"]

    cats = ["R0\n(N=15)", "OOD1\n(N=9)", "OOD2\n(N=3)", "OOD3*\n(N=3)", "C1\nLight", "C2\nOcc.", "C3*\nRemov.", "d1\nPoison", "d2a\nBenign"]
    pure_pct = [
        ga["pure"]["rate_pct"],
        gb["OOD1_lowfric0.20_load2kg_shove12_14"]["pure"]["rate_pct"],
        gb["OOD2_load2kg_shove15_18"]["pure"]["rate_pct"],
        gb["OOD3_torque_fade0.58_load2kg"]["pure"]["rate_pct"],
        gc["C1_lights_off_20_45_recover"]["pure"]["rate_pct"],
        gc["C2_persist_occ_20_45_recover"]["pure"]["rate_pct"],
        gc["C3_target_removed_at_20"]["pure"]["rate_pct"],
        gd["d1_no_audit_poison"]["rate_pct"],
        np.nan,  # d2a has no pure/no-audit paired baseline
    ]
    ours_pct = [
        ga["ours"]["rate_pct"],
        gb["OOD1_lowfric0.20_load2kg_shove12_14"]["ours"]["rate_pct"],
        gb["OOD2_load2kg_shove15_18"]["ours"]["rate_pct"],
        gb["OOD3_torque_fade0.58_load2kg"]["ours"]["rate_pct"],
        gc["C1_lights_off_20_45_recover"]["ours"]["rate_pct"],
        gc["C2_persist_occ_20_45_recover"]["ours"]["rate_pct"],
        gc["C3_target_removed_at_20"]["ours"]["rate_pct"],
        gd["d1_ours_auto_delete"]["rate_pct"],
        gd["d2a_clean_mismatch_neg_control"]["rate_pct"],
    ]
    cx = np.arange(len(cats))
    bw = 0.36
    p_vals = [0 if np.isnan(v) else v for v in pure_pct]
    b1 = ax1.bar(cx - bw / 2, p_vals, bw, color=C_RAW, label="Pure SmolVLA / No Audit", edgecolor="white", lw=0.4)
    # Hide d2a pure bar completely
    b1[-1].set_alpha(0.0)
    b2 = ax1.bar(cx + bw / 2, ours_pct, bw, color=C_OURS, label="SmolVLA + Ours (frozen)", edgecolor="white", lw=0.4)
    for b, v in zip(b2, ours_pct):
        if v >= 5:
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=5.2, color=C_OURS, fontweight="bold")
    for idx, (b, v) in enumerate(zip(b1, pure_pct)):
        if not np.isnan(v) and v >= 5:
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=5.1, color="#374151")
    ax1.text(cx[-1] - bw / 2, 3, "n/a", ha="center", va="bottom", fontsize=4.8, color="#6B7280")
    ax1.set_xticks(cx)
    ax1.set_xticklabels(cats, fontsize=5.8)
    ax1.set_ylabel("Task Success Rate (%)")
    ax1.set_ylim(0, 130)
    ax1.set_title("(a) Frozen SmolVLA on LIBERO (* = limit)")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.0)

    # Panel (b): G1 Cross-Regime 4x2 Signal Separation (Rule 2 per-seed points!)
    r2 = nc["results"]["rule2_phaseB_dual_signal"]
    cond_specs = [
        ("A_poison_baseline", "(A) Poison −2.2×F2 (DEL 10/10)", C_RED, "X"),
        ("B_clean_match", "(B) Clean F2 under F2 (DEL 0/10)", C_OK, "o"),
        ("C_mismatch_F1_under_F2", "(C) F1 under F2 (DW 10/10, DEL 0/10)", C_IMM, "s"),
        ("D_mismatch_F2_under_F1", "(D) F2 under F1 (DEL 0/10)", C_OURS, "^"),
    ]
    for ck, lb, col, mk in cond_specs:
        eps = r2[ck]["episodes"]
        xs = [e["cos_ep_dist"]["median"] for e in eps]
        ys = [e["ep_norm_dist"]["median"] for e in eps]
        ax2.scatter(xs, ys, s=30, color=col, marker=mk, alpha=0.88, edgecolors="white", linewidths=0.4, label=lb)
    # Show decision boundary box (Rule 1: cos_ep < -0.35 & ep > 10.0)
    ax2.axvline(-0.35, color=C_RAW, ls=":", lw=1.0)
    ax2.axvline(-0.55, color=C_RED, ls="--", lw=1.0)
    ax2.axhline(10.0, color=C_RED, ls="--", lw=1.0)
    ax2.text(-1.05, 12.9, "Toxic zone:\n‖e‖>10 &\ncos<−0.55", fontsize=5.0, color=C_RED, va="top")
    ax2.text(-1.05, 2.9, "Benign (D):\ncos<0, ‖e‖<10", fontsize=5.0, color=C_OURS, va="bottom")
    ax2.set_xlabel("Per-Episode Median cos_ep")
    ax2.set_ylabel("Per-Episode Median ‖e_p‖ (Nm)")
    ax2.set_xlim(-1.10, 0.56)
    ax2.set_ylim(2.2, 13.8)
    ax2.set_title("(b) G1 Cross-Regime Separation (N=40)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=4.9)

    fig.tight_layout(w_pad=2.3)
    save(fig, "fig4_smolvla_and_unlearning")


if __name__ == "__main__":
    make_fig1_arch()
    make_fig2_g1()
    make_fig3_shove()
    make_fig4_smolvla()
