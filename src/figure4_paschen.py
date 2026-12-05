"""Publication-grade vector Figure 4 (conditional Paschen forecasts).

Reads `data/results/width_matched_paschen_results.json` and
`competing_slab_and_cavity.json` (with `frozen_rules_p3.json` SHA-256 verified)
and exports ONLY to `./figures/fig4_paschen_forecasts.pdf`
without touching `./figures/` (`fig1`--`fig3` remain unchanged).

Figure 4 layout summary:
  - Plots the width-matched 300-draw conditional forecast ensembles from `paschen_width_matched`;
  - Unifies the Panel (a) single-target error cross to S/N_{Hbeta} = 12,
    S/N_{Pa_alpha} = 15 so Figure 4 and Table 2 share identical error bars.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

import os
WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("LRD_OUTPUT_ROOT", WORKSPACE))
DATA_DIR = WORKSPACE / "data"
RESULTS_DIR = DATA_DIR / "results"
FIGS_DIR = OUTPUT_ROOT / "figures"
FIGS_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_FROZEN_SHA256 = "51d95fd4399e2ad3a1131acb774549d67ad6ec584747fd49bd3111fc178e3beb"

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 10.0,
    "axes.labelsize": 10.8,
    "axes.titlesize": 11.0,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Colorblind-safe Okabe-Ito palette (matching figures_main.py)
COL_BLUE = "#0072B2"
COL_ORANGE = "#D55E00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"
COL_RED = "#A61C3C"
COL_DARK = "#222222"
COL_GRAY = "#777777"


def plot_cov_ellipse(ax, mean, cov, n_std, color, ls="-", lw=1.6, label=None, zorder=5):
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2.0 * n_std * np.sqrt(np.maximum(vals, 1e-12))
    ell = Ellipse(
        xy=mean, width=width, height=height, angle=theta,
        edgecolor=color, fc="none", lw=lw, ls=ls, label=label, zorder=zorder,
    )
    ax.add_patch(ell)


def plot_fig4_paschen() -> Path:
    frozen_path = DATA_DIR / "frozen_rules_p3.json"
    assert hashlib.sha256(frozen_path.read_bytes()).hexdigest() == EXPECTED_FROZEN_SHA256

    s2_6 = json.loads((RESULTS_DIR / "width_matched_paschen_results.json").read_text())
    s1_4b = json.loads((RESULTS_DIR / "competing_slab_and_cavity.json").read_text())
    assert s2_6["frozen_sha256_verified"] == EXPECTED_FROZEN_SHA256
    assert s1_4b["frozen_sha256_verified"] == EXPECTED_FROZEN_SHA256

    ens = s2_6["ensembles"]
    pstat = s2_6["plot_statistics"]
    slab_T = s1_4b["exact_competing_1d_E3_slab"]["HaRes_True_Nz_convergence"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.35))
    fig.subplots_adjust(wspace=0.28)

    configs_primary = [
        ("V_Funnel_Virial", r"$\mathcal{V}^\ast$: Stratified virial funnel", COL_GREEN, "^"),
        ("SV_Detached_Screen", r"$\mathcal{SV}^\ast$: Single-pass detached screen", COL_BLUE, "s"),
        ("S_Cocoon_LTE", r"$\mathcal{S}_{\mathrm{LTE}}^\ast$: Ionized H I cocoon (bf+ff)", COL_ORANGE, "o"),
    ]

    ax1.axhline(1.0, ls="--", lw=1.0, color=COL_DARK)
    ax1.axvline(1.0, ls=":", lw=0.9, color=COL_GRAY)

    for key, label, col, mk in configs_primary:
        samples = ens[key]["samples"]
        det = np.array([s["detected_3sig_MIRI"] for s in samples])
        rba = np.array([s["R_ba"] for s in samples])
        rpa = np.array([s["R_paa_a"] for s in samples])
        ax1.scatter(rba[det], rpa[det], c=col, marker=mk, s=14, alpha=0.42, label=label)
        if np.any(~det):
            ax1.scatter(rba[~det], rpa[~det], facecolors="none", edgecolors=col, marker=mk, s=14, alpha=0.32)
        plot_cov_ellipse(
            ax1, ens[key]["mean_2d_ba_paa_detected"],
            np.array(ens[key]["cov_2d_ba_paa_detected"]), 1.645, col, ls="-", lw=1.8,
        )

    s_ff = ens["S_Cocoon_FF"]["samples"]
    det_ff = np.array([s["detected_3sig_MIRI"] for s in s_ff])
    rba_ff = np.array([s["R_ba"] for s in s_ff])
    rpa_ff = np.array([s["R_paa_a"] for s in s_ff])
    ax1.scatter(rba_ff[det_ff], rpa_ff[det_ff], c=COL_RED, marker="D", s=15, alpha=0.78, zorder=6)
    ax1.scatter(rba_ff[~det_ff], rpa_ff[~det_ff], facecolors="none", edgecolors=COL_RED, marker="D", s=11, alpha=0.25)
    plot_cov_ellipse(
        ax1, [np.mean(rba_ff), np.mean(rpa_ff)], np.cov(np.vstack([rba_ff, rpa_ff])),
        1.645, COL_RED, ls="--", lw=1.7,
        label=rf"$\mathcal{{S}}_{{\mathrm{{ff}}}}^\ast$: Pure free–free ({pstat['ff_censored_percent']:.0f}% censored)",
    )

    sl_u = slab_T["Uniform_Cospatial"]["Nz=96"]
    sl_d = slab_T["Detached_Outer_Skin_z_gt_0p92H"]["Nz=96"]
    ax1.scatter(
        [sl_u["R_beta_alpha_obs"]], [sl_u["R_Paa_alpha_obs"]],
        c=COL_PURPLE, edgecolors=COL_DARK, marker="*", s=135, zorder=10,
        label=r"1D $E_3$ co-spatial slab ($\mathrm{H}\alpha$ trapped)",
    )
    ax1.scatter(
        [sl_d["R_beta_alpha_obs"]], [sl_d["R_Paa_alpha_obs"]],
        facecolors="white", edgecolors=COL_PURPLE, lw=1.2, marker="*", s=130, zorder=10,
    )

    # Unified single-target error cross at S/N_Hbeta = 12, S/N_Paa = 15 (matching Table 2)
    ex, ey = float(pstat["err_Rba_SNR12"]), float(pstat["err_RPaa_SNR15"])
    ax1.errorbar([1.31], [0.80], xerr=[ex], yerr=[ey], fmt="+", color=COL_DARK, capsize=3.0, lw=1.2)
    ax1.text(
        1.145, 0.695,
        rf"1-target error ($\mathrm{{S/N}}_{{\mathrm{{H}}\beta}}={pstat['SNR_Hbeta']:.0f},\ \mathrm{{S/N}}_{{\mathrm{{Pa}}\alpha}}={pstat['SNR_Paa']:.0f}$)",
        fontsize=7.3,
    )

    ax1.set_xlim(0.94, 1.44)
    ax1.set_ylim(0.38, 1.38)
    ax1.set_xlabel(r"Balmer width ratio $R_{\beta\alpha} = \sigma_{\mathrm{obs}}(\mathrm{H}\beta)/\sigma_{\mathrm{obs}}(\mathrm{H}\alpha)$")
    ax1.set_ylabel(r"Paschen-$\alpha$ width ratio $R_{\mathrm{Pa}\alpha,\alpha} = \sigma_{\mathrm{obs}}(\mathrm{Pa}\alpha)/\sigma_{\mathrm{obs}}(\mathrm{H}\alpha)$")
    ax1.set_title(r"(a) Conditional Paschen-$\alpha$ Width Ordering")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.0)

    det_lim = float(pstat["detection_flux_ratio"])
    floor_f = float(pstat["plot_floor_flux_ratio"])
    ax2.axhline(1.0, ls="--", lw=1.0, color=COL_DARK)
    ax2.axvline(det_lim, ls="-.", lw=1.1, color=COL_PURPLE, label=rf"MIRI $3\sigma$ threshold (${det_lim:.3f}$)")
    ax2.axvspan(1e-5, det_lim, color=COL_PURPLE, alpha=0.10)

    for key, label, col, mk in configs_primary:
        samples = ens[key]["samples"]
        det = np.array([s["detected_3sig_MIRI"] for s in samples])
        fpaha = np.array([s["F_Paa_over_F_Ha"] for s in samples])
        rpb = np.array([s["R_pab_a"] for s in samples])
        ax2.scatter(fpaha[det], rpb[det], c=col, marker=mk, s=14, alpha=0.42)
        if np.any(~det):
            ax2.scatter(fpaha[~det], rpb[~det], facecolors="none", edgecolors=col, marker=mk, s=14, alpha=0.35)

    fpaha_ff_raw = np.array([s["F_Paa_over_F_Ha"] for s in s_ff])
    rpb_ff = np.array([s["R_pab_a"] for s in s_ff])
    in_rng = fpaha_ff_raw >= floor_f
    ax2.scatter(fpaha_ff_raw[in_rng & det_ff], rpb_ff[in_rng & det_ff], c=COL_RED, marker="D", s=14, alpha=0.75)
    ax2.scatter(
        fpaha_ff_raw[in_rng & (~det_ff)], rpb_ff[in_rng & (~det_ff)],
        facecolors="none", edgecolors=COL_RED, marker="D", s=11, alpha=0.35,
        label=r"$\mathcal{S}_{\mathrm{ff}}^\ast$ pure free–free",
    )
    if np.any(~in_rng):
        ax2.scatter(
            np.full(int(np.sum(~in_rng)), floor_f), rpb_ff[~in_rng],
            facecolors="none", edgecolors=COL_RED, marker="<", s=16, alpha=0.42,
            label=r"$\mathcal{S}_{\mathrm{ff}}^\ast$ tail ($<2\times 10^{-5}$)",
        )

    ax2.annotate(
        rf"$\mathcal{{V}}^\ast$ virial BLR" + "\n" + rf"($R_{{\mathrm{{Pa}}\beta,\alpha}}\simeq {pstat['virial_R_Pab_median']:.2f}$)",
        xy=(0.048, 1.16), xytext=(0.00045, 1.10),
        arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_GREEN), fontsize=7.8, color=COL_GREEN,
    )
    ax2.annotate(
        rf"$\mathcal{{SV}}^\ast$ cascade" + "\n" + rf"($F_{{\mathrm{{Pa}}\alpha}}/F_{{\mathrm{{H}}\alpha}}\simeq {pstat['SV_flux_median']:.2f}$)",
        xy=(0.145, 1.00), xytext=(0.025, 0.78),
        arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_BLUE), fontsize=7.8, color=COL_BLUE,
    )
    ax2.annotate(
        rf"$\mathcal{{S}}_{{\mathrm{{LTE}}}}^\ast$ (bf+ff):" + "\n" + rf"${pstat['virial_to_lte_median_flux']:.1f}\times$ flux deficit",
        xy=(0.012, 0.88), xytext=(0.009, 0.56),
        arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_ORANGE), fontsize=7.8, color=COL_ORANGE,
    )
    ax2.annotate(
        rf"$\mathcal{{S}}_{{\mathrm{{ff}}}}^\ast$: {pstat['ff_censored_percent']:.0f}% MIRI-censored",
        xy=(0.00030, 0.73), xytext=(0.000042, 0.54),
        arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_RED), fontsize=7.8, color=COL_RED,
    )

    ax2.set_xscale("log")
    ax2.set_xlim(1.3e-5, 0.38)
    ax2.set_ylim(0.48, 1.44)
    ax2.set_xlabel(r"Predicted flux ratio $F(\mathrm{Pa}\alpha) / F(\mathrm{H}\alpha)$")
    ax2.set_ylabel(r"Companion $\mathrm{Pa}\beta$ width ratio $R_{\mathrm{Pa}\beta,\alpha} = \sigma_{\mathrm{obs}}(\mathrm{Pa}\beta)/\sigma_{\mathrm{obs}}(\mathrm{H}\alpha)$")
    ax2.set_title(r"(b) Companion $\mathrm{Pa}\beta$ Width & Infrared Flux")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    out_pdf = FIGS_DIR / "fig4_paschen_forecasts.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_pdf


if __name__ == "__main__":
    out = plot_fig4_paschen()
    print(f"Exported Figure 4 to {out}")
