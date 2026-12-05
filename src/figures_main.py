"""Publication-grade vector Figures 1-3.

Exports publication vector figures to `./figures/`.
Figure layout summary:
  - Fig. 1b: clarifies the green reference box as target LRD width & low-P_lin
    reference window rather than a universal high-z polarimetric upper limit;
  - Fig. 2a: replaces SC/CS shorthand with explicit physical ordering labels;
  - Fig. 3: full two-row ApJ layout with readable print fonts; Panel (b) plots
    full 7-window (1500-4500 km/s) forward empirical-block-noise prediction bands;
    Panel (c) displays all three bright grating LRDs side-by-side with overlaid
    core-conditioned forward wing predictions for S_cont, V_funnel, and SV_sharp;
  - Fig. 4: removes the KL text box (moved to Table 2) for clean visual focus
    and updates titles/labels to conditional Paschen forecasts.
"""
from __future__ import annotations

import csv as _csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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

# Colorblind-safe Okabe-Ito palette
COL_BLUE = "#0072B2"
COL_ORANGE = "#D55E00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"
COL_GOLD = "#E69F00"
COL_SKY = "#56B4E9"
COL_RED = "#A61C3C"
COL_DARK = "#222222"
COL_GRAY = "#777777"


def load_artifacts() -> dict:
    frozen_path = DATA_DIR / "frozen_rules_p3.json"
    assert hashlib.sha256(frozen_path.read_bytes()).hexdigest() == EXPECTED_FROZEN_SHA256
    art = {
        "frozen": json.loads(frozen_path.read_text()),
        "s1_1a": json.loads((DATA_DIR / "transport" / "sphere_resolvent_results.json").read_text()),
        "s1_1d": json.loads((DATA_DIR / "transport" / "stokes_dichotomy_summary.json").read_text()),
        "s1_2": json.loads((DATA_DIR / "transport" / "multilevel_ablation_results.json").read_text()),
        "s1_4b": json.loads((RESULTS_DIR / "competing_slab_and_cavity.json").read_text()),
        "s2_1": json.loads((RESULTS_DIR / "balmer_wing_results.json").read_text()),
        "s2_2": json.loads((RESULTS_DIR / "population_covariance_results.json").read_text()),
        "s2_3": json.loads((RESULTS_DIR / "paschen_baseline_results.json").read_text()),
        "s2_4": json.loads((RESULTS_DIR / "closure_sensitivity_checks.json").read_text()),
    }
    for k in ("s1_4b", "s2_1", "s2_2", "s2_3", "s2_4"):
        assert art[k]["frozen_sha256_verified"] == EXPECTED_FROZEN_SHA256
    return art


def plot_cov_ellipse(ax, mean, cov, n_std, color, ls="-", lw=1.6, label=None, zorder=5):
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2.0 * n_std * np.sqrt(np.maximum(vals, 1e-12))
    ell = Ellipse(xy=mean, width=width, height=height, angle=theta, edgecolor=color, fc="none", lw=lw, ls=ls, label=label, zorder=zorder)
    ax.add_patch(ell)


def plot_fig1(art: dict):
    s1a = art["s1_1a"]
    s14b = art["s1_4b"]
    cav = s14b["baffled_cavity_actual_thermal_width_i60"]
    s1d = art["s1_1d"]["polar_biconical_mirror_30deg_tau0.4_eclipsed_torus"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.15))
    fig.subplots_adjust(wspace=0.28)

    sweep = s1a["continuous_zero_binning_R2_sweep"]
    T_arr = np.array([r["T"] for r in sweep])
    r2_iso = np.array([r["R2_iso_continuous_exact"] for r in sweep])
    r2_dip = np.array([r["R2_dip_continuous_exact"] for r in sweep])
    r2_dip_thin = 3.0 / 8.0 + 9.0 * (np.pi ** 2) / 64.0

    ax1.plot(T_arr, r2_iso, "-o", color=COL_BLUE, lw=1.8, ms=4.2, label=r"Isotropic scattering $R_2^{\mathrm{iso}}(T)$")
    ax1.plot(T_arr, r2_dip, "-s", color=COL_ORANGE, lw=1.8, ms=4.2, label=r"Dipole Thomson $R_2^{\mathrm{dip}}(T)$")
    ax1.axhline(1.5, ls="--", lw=1.0, color=COL_GRAY, label=r"Planar diffusion asymptote $3/2$")
    ax1.axhline(1.0, ls=":", lw=1.2, color=COL_DARK, label=r"Poisson boundary $R_2 = 1$")
    ax1.fill_between([0.03, 100.0], 0.85, 1.0, color="#EEEEEE", zorder=0)

    i_min = int(np.argmin(r2_dip))
    ax1.annotate(
        rf"Dipole minimum ${r2_dip[i_min]:.4f}$ ($T\simeq {T_arr[i_min]:.0f}$)",
        xy=(T_arr[i_min], r2_dip[i_min]), xytext=(2.8, 1.23),
        arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_ORANGE), fontsize=8.3, color=COL_ORANGE,
    )
    ax1.annotate(
        rf"Thin limit: $\frac{{3}}{{8}}+\frac{{9\pi^2}}{{64}}={r2_dip_thin:.4f}$",
        xy=(0.05, r2_dip[0]), xytext=(0.14, 1.80),
        arrowprops=dict(arrowstyle="->", lw=0.8, color=COL_DARK), fontsize=8.1,
    )
    ax1.set_xscale("log")
    ax1.set_xlim(0.04, 95.0)
    ax1.set_ylim(0.92, 1.88)
    ax1.set_xlabel(r"Radial Thomson optical depth $T = \tau_{\mathrm{es}}$")
    ax1.set_ylabel(r"Order dispersion ratio $R_2 = 2 p_0(0) p_0(2) / p_0(1)^2$")
    ax1.set_title(r"(a) Central Point Source in Uniform Sphere")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)

    ax2.axvspan(1500, 3500, ymin=0.0, ymax=8.0 / 82.0, color=COL_GREEN, alpha=0.18,
                label=r"Target LRD width & low-$P_{\mathrm{lin}}$ reference")
    ax2.axvline(3500, ls=":", lw=0.9, color=COL_GREEN)
    ax2.axhline(8.0, ls=":", lw=0.9, color=COL_GREEN)

    tb_order = ["tau_b=0.0", "tau_b=1.5", "tau_b=2.6", "tau_b=4.0", "tau_b=8.0"]
    fwhm_mix = np.array([cav[tk]["fwhm_actual_mixture_Te1e4_kms"] for tk in tb_order])
    fwhm_eq = np.array([cav[tk]["fwhm_gaussian_equiv_Te1e4_kms"] for tk in tb_order])
    plin_A = np.array([cav[tk]["P_lin_60deg_pct"] for tk in tb_order])
    se_A = np.array([cav[tk]["P_lin_60deg_se_pct"] for tk in tb_order])

    for xm, xe, yp in zip(fwhm_mix, fwhm_eq, plin_A):
        ax2.plot([xm, xe], [yp, yp], "-", color=COL_PURPLE, lw=1.0, alpha=0.45, zorder=2)

    ax2.errorbar(fwhm_mix, plin_A, yerr=se_A, fmt="D", color=COL_PURPLE, ms=5.2, capsize=2.2, zorder=4,
                 label=r"Baffled cavity: mixture FWHM ($i=60^\circ$)")
    ax2.errorbar(fwhm_eq, plin_A, yerr=se_A, fmt="D", mfc="white", mec=COL_PURPLE, ecolor=COL_PURPLE,
                 mew=1.2, ms=5.2, capsize=2.2, zorder=4,
                 label=r"Baffled cavity: equivalent $2\sqrt{2\ln 2}\,\sigma_{\mathrm{RMS}}$")
    ax2.annotate(
        f"Baffled cavity ($\\tau_b = 0$–$8$, $P_{{\\mathrm{{lin}}}}\\simeq {plin_A.min():.1f}$–${plin_A.max():.1f}\\%$):\n"
        f"Mixture FWHM $\\simeq {fwhm_mix.min():.0f}$–${fwhm_mix.max():.0f}\\ \\mathrm{{km\\,s^{{-1}}}}$\n"
        f"(Equiv. ${fwhm_eq.min():.0f}$–${fwhm_eq.max():.0f}\\ \\mathrm{{km\\,s^{{-1}}}}$)",
        xy=(float(np.mean(fwhm_mix)), float(np.mean(plin_A)) + 1.5), xytext=(4350, 17.5),
        arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_PURPLE), fontsize=7.8, color=COL_PURPLE,
    )

    fwhm_B_val = float(s14b["polar_mirror_single_scatter_fwhm_eq_kms"])
    inc_keys = ["i=35deg", "i=45deg", "i=60deg", "i=75deg", "i=90deg"]
    plin_B = [s1d[k]["P_lin_single_scatter_pct"] for k in inc_keys]
    fesc_B = [100.0 * s1d[k]["escaped_flux_fraction_4pi_dLdOmega"] for k in inc_keys]
    ax2.plot([fwhm_B_val] * len(inc_keys), plin_B, "-^", color=COL_BLUE, lw=1.8, ms=5.6,
             label=r"Polar mirror ($\theta_c=30^\circ,\ i=35^\circ\to 90^\circ$)")
    for yv, lab in zip([plin_B[0], plin_B[2], plin_B[4]], [r"$35^\circ$", r"$60^\circ$", r"$90^\circ$"]):
        ax2.text(fwhm_B_val + 170, yv - 1.5, lab, fontsize=8.0, color=COL_BLUE)
    ax2.text(
        2250, 44.5,
        "Polar mirror: narrow width\nbut high Rayleigh $P_{\\mathrm{lin}}$\n"
        f"($f_{{\\mathrm{{esc}}}}\\simeq {min(fesc_B):.1f}\\%$–${max(fesc_B):.1f}\\%$)",
        fontsize=7.9, color=COL_BLUE,
    )

    ax2.set_xlim(800, 11200)
    ax2.set_ylim(0.0, 82.0)
    ax2.set_xlabel(r"Emergent thermal width $\mathrm{FWHM}\ (\mathrm{km\,s^{-1}},\ T_e=10^4\,\mathrm{K})$")
    ax2.set_ylabel(r"Emergent linear polarization $P_{\mathrm{lin}}\ (\%)$")
    ax2.set_title(r"(b) Polarization–Width Trade-Off in Tested Cavities")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.4)

    fig.savefig(FIGS_DIR / "fig1_transport_stokes_bounds.pdf")
    plt.close(fig)


def plot_fig2(art: dict):
    s12 = art["s1_2"]["ablation_self_consistent_tauHa_7p25_tauHb"]
    slab_T = art["s1_4b"]["exact_competing_1d_E3_slab"]["HaRes_True_Nz_convergence"]
    slab_F = art["s1_4b"]["exact_competing_1d_E3_slab"]["HaRes_False_Nz48_control"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.15))
    fig.subplots_adjust(wspace=0.28)

    pts = [
        (r"Velocity-flat, no reset ($[\mathcal{S}_v,\mathcal{C}_v]=0$)", s12["A=Flat_R=NoReset"]["CS"], "o", COL_DARK),
        (r"Conversion $\to$ scattering (inner conv.)", s12["A=DopplerGauss_R=Reset"]["SC"], "s", COL_SKY),
        (r"Scattering $\to$ conversion (no reset)", s12["A=DopplerGauss_R=NoReset"]["CS"], "D", COL_GOLD),
        (r"Scattering $\to$ conversion (outer screen)", s12["A=DopplerGauss_R=Reset"]["CS"], "*", COL_ORANGE),
        (r"Scattering $\to$ conversion (Voigt $a=0.01$)", s12["A=Voigt_a0p01_R=Reset"]["CS"], "^", COL_PURPLE),
        (r"0D memoryless co-spatial", s12["A=DopplerGauss_R=Reset"]["Cospatial_Resolvent"], "P", COL_BLUE),
    ]
    ax1.axvline(1.0, ls=":", lw=0.9, color=COL_GRAY)
    ax1.axhline(1.0, ls=":", lw=0.9, color=COL_GRAY)
    for label, d, mk, col in pts:
        ax1.plot(d["R_beta_alpha"], d["D_wing_over_core"], mk, color=col, ms=10.5 if mk == "*" else 6.8, label=label)

    ax1.set_xlim(0.96, 1.36)
    ax1.set_ylim(0.25, 1.08)
    ax1.set_xlabel(r"Balmer width ratio $R_{\beta\alpha} = \sigma(\mathrm{H}\beta)/\sigma(\mathrm{H}\alpha)$")
    ax1.set_ylabel("Wing-to-core decrement ratio $D_{2500\\mathrm{–}3500}/D_{0\\mathrm{–}300}$")
    ax1.set_title(r"(a) Scattering–Conversion Operator Ordering")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.5)

    nz_vals = np.array(art["s1_4b"]["exact_competing_1d_E3_slab"]["depth_counts"])
    ax2.axhline(1.0, ls="--", lw=1.1, color=COL_DARK)
    ax2.axhspan(0.70, 1.0, color="#F3F7F5", zorder=0)

    modes = [
        ("SelfConsistent_Jrad_Weighted", r"$n_2(z)\propto J_{\mathrm{rad}}(z)$", "o", COL_PURPLE),
        ("Uniform_Cospatial", r"Uniform co-spatial", "s", COL_BLUE),
        ("Outer_Skin_z2", r"Outer $(z/H)^2$", "^", COL_GOLD),
        ("Detached_Outer_Skin_z_gt_0p92H", r"Outer skin ($z>0.92H$)", "D", COL_GREEN),
    ]
    for key, lab, mk, col in modes:
        y_paa = [slab_T[key][f"Nz={n}"]["R_Paa_alpha"] for n in nz_vals]
        ax2.plot(nz_vals, y_paa, f"-{mk}", color=col, lw=1.6, ms=4.8, label=rf"$R_{{\mathrm{{Pa}}\alpha,\alpha}}$: {lab}")
    for key, lab, mk, col in (modes[1], modes[3]):
        y_ba = [slab_T[key][f"Nz={n}"]["R_beta_alpha"] for n in nz_vals]
        ax2.plot(nz_vals, y_ba, f"--{mk}", color=col, lw=1.3, ms=4.3, alpha=0.88)

    u_ctrl = slab_F["Uniform_Cospatial"]
    d_ctrl = slab_F["Detached_Outer_Skin_z_gt_0p92H"]
    rba96_all = [slab_T[k]["Nz=96"]["R_beta_alpha"] for k, _, _, _ in modes]
    ax2.plot(48, u_ctrl["R_beta_alpha"], "s", mfc="none", mec=COL_BLUE, mew=1.5, ms=7.2,
             label=rf"No $\mathrm{{H}}\alpha$ trap ($R_{{\beta\alpha}}={u_ctrl['R_beta_alpha']:.2f}$, $R_{{\mathrm{{Pa}}\alpha,\alpha}}={u_ctrl['R_Paa_alpha']:.2f}$)")
    ax2.plot(48, d_ctrl["R_beta_alpha"], "D", mfc="none", mec=COL_GREEN, mew=1.5, ms=7.2)
    ax2.plot(48, u_ctrl["R_Paa_alpha"], "s", mfc="none", mec=COL_BLUE, mew=1.4, ms=6.2)

    ax2.annotate(
        "$\\mathrm{H}\\alpha$ trapping + Thomson broadening\n"
        f"pulls $R_{{\\beta\\alpha}} \\to {min(rba96_all):.2f}$–${max(rba96_all):.2f} < 1$",
        xy=(24, slab_T["Detached_Outer_Skin_z_gt_0p92H"]["Nz=24"]["R_beta_alpha"]), xytext=(12.0, 1.07),
        arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_DARK), fontsize=7.6,
    )
    ax2.text(55, 0.940, r"$R_{\beta\alpha}$ (dashed)", fontsize=7.7, color=COL_DARK)
    ax2.text(53, 0.805, r"$R_{\mathrm{Pa}\alpha,\alpha}$ (solid)", fontsize=7.7, color=COL_DARK)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(nz_vals)
    ax2.set_xticklabels([str(n) for n in nz_vals])
    ax2.set_xlim(10.5, 112)
    ax2.set_ylim(0.71, 1.35)
    ax2.set_xlabel(r"Half-slab spatial layers $N_z$ (surface-refined)")
    ax2.set_ylabel(r"Emergent width ratio $R_{\beta\alpha}$ or $R_{\mathrm{Pa}\alpha,\alpha}$")
    ax2.set_title(r"(b) 1D Competing-Rate Slab Mesh Convergence")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.1)

    fig.savefig(FIGS_DIR / "fig2_multilevel_ablation_slab.pdf")
    plt.close(fig)


def plot_fig3(art: dict):
    p2_csv = WORKSPACE / "data" / "jwst" / "jwst_master_catalog.csv"
    with p2_csv.open() as f:
        clean = [r for r in _csv.DictReader(f) if r["cont_qc_pass"] == "True"]
    z = np.array([float(r["z_fit"]) for r in clean])

    m1 = art["s2_2"]["M1"]
    m2 = art["s2_2"]["M2"]
    obs3 = art["s2_1"]["observed_3sources_5windows"]
    c3_ext = art["s2_4"]["check3_fig4_balmer_loop"]
    win_bands = c3_ext["fig3b_window_bands"]
    pred_curves = c3_ext["fig3c_predicted_curves"]

    rw = np.array(m1["residuals_for_plot"]["w"])
    rq = np.array(m1["residuals_for_plot"]["q"])
    b_cosp = m1["bootstrap_5000_results"]["S_4pi_cospatial"]
    b_ext2 = m1["bootstrap_5000_results"]["S_ext_2param_rep"]
    rep = m1["grid_feasibility"]["representative"]
    tau_b = m1["joint_optical_depth_bounds"]

    # Two-row spacious ApJ figure: top row (a) + (b), bottom row 3 source subpanels for (c).
    fig = plt.figure(figsize=(9.6, 6.95))
    gs_top = GridSpec(1, 2, top=0.95, bottom=0.55, left=0.08, right=0.98, wspace=0.28)
    gs_bot = GridSpec(1, 3, top=0.395, bottom=0.08, left=0.08, right=0.98, wspace=0.14)

    ax1 = fig.add_subplot(gs_top[0, 0])
    ax2 = fig.add_subplot(gs_top[0, 1])

    # Panel (a): Width-EW Conditional Covariance (N=40)
    low_z = z <= 5.5
    n_tr, n_te = int(np.sum(low_z)), int(np.sum(~low_z))
    ax1.scatter(rw[low_z], rq[low_z], c=COL_BLUE, s=26, alpha=0.85, label=rf"$z \leq 5.5$ ($N={n_tr}$)")
    ax1.scatter(rw[~low_z], rq[~low_z], c=COL_GREEN, marker="^", s=34, alpha=0.90, label=rf"$z > 5.5$ holdout ($N={n_te}$)")
    S_obs = np.array(m1["S0_baseline_40"]["S_cond"])
    plot_cov_ellipse(ax1, (0.0, 0.0), S_obs, 1.5, COL_DARK, ls="-", lw=1.7, label=r"Observed $1.5\sigma$ ($\mathcal{V}^\ast/\mathcal{S}_{\mathrm{cov}}^\ast$)")
    plot_cov_ellipse(ax1, (0.0, 0.0), np.array(b_cosp["Sigma_pred_exact_0p15dex"]), 1.5, COL_RED, ls=":", lw=1.9,
                     label=rf"$\mathcal{{S}}_{{4\pi,\mathrm{{cosp}}}}$ ($p={b_cosp['calibrated_p_value_5000boot']:.4f}$)")
    plot_cov_ellipse(ax1, (0.0, 0.0), np.array(b_ext2["Sigma_pred_exact_0p15dex"]), 1.5, COL_ORANGE, ls="--", lw=1.6,
                     label=rf"$\mathcal{{S}}_{{\mathrm{{ext}},2}}$ ({rep['FWHM_sg_kms']:.0f} km s$^{{-1}}$, $p={b_ext2['calibrated_p_value_5000boot']:.4f}$)")
    ax1.axvline(0.0, ls=":", lw=0.7, color=COL_GRAY)
    ax1.axhline(0.0, ls=":", lw=0.7, color=COL_GRAY)
    ax1.text(
        -0.195, 0.35,
        f"$\\sigma_{{w|h}}={m1['S0_baseline_40']['sigma_w_obs_cond_dex']:.3f}$ dex\n"
        f"Pure-$\\tau$: $\\sigma_{{\\log\\tau}}\\leq {tau_b['pure_tau_upper_dex']:.3f}$ dex\n"
        f"Joint $(\\tau,T_e)$: $\\leq {tau_b['joint_given_width_limit']['upper_dex']:.3f}$ dex",
        fontsize=8.0,
    )
    ax1.set_xlim(-0.205, 0.205)
    ax1.set_ylim(-0.56, 0.56)
    ax1.set_xlabel(r"Width residual $\Delta w = \Delta\log_{10}\mathrm{FWHM}_{\mathrm{sg}} \mid L_{\mathrm{H}\alpha}\ (\mathrm{dex})$")
    ax1.set_ylabel(r"EW residual $\Delta q = \Delta\log_{10}\mathrm{EW}_0(\mathrm{H}\alpha) \mid L_{\mathrm{H}\alpha}\ (\mathrm{dex})$")
    ax1.set_title(r"(a) Population Width–EW Covariance ($N=40$)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel (b): Full 7-Window Forward Prediction Bands (N=20)
    win_v = np.array(m2["windows_kms"])
    sig_c = np.array(m2["observed_sV_curve_ddof1_dex"])
    wb_s = win_bands["S_finetuned"]
    wb_v = win_bands["V_funnel"]
    ax2.fill_between(win_v, wb_v["lo025_dex"], wb_v["hi975_dex"], color=COL_GREEN, alpha=0.16,
                     label=r"$\mathcal{V}_{\mathrm{funnel}}$ 95% forward PI")
    ax2.plot(win_v, wb_v["med_dex"], "--", color=COL_GREEN, lw=1.4)
    ax2.fill_between(win_v, wb_s["lo025_dex"], wb_s["hi975_dex"], color=COL_ORANGE, alpha=0.18,
                     label=r"$\mathcal{S}_{\mathrm{tuned}}$ 95% forward PI")
    ax2.plot(win_v, wb_s["med_dex"], "-.", color=COL_ORANGE, lw=1.4)
    ax2.plot(win_v, sig_c, "-o", color=COL_DARK, lw=2.0, ms=5.0, zorder=6, label=rf"Observed JWST ($N={m2['N_20']}$)")

    ax2.text(
        1520, 0.124,
        f"$\\Delta\\sigma_{{s_V}}(4500-2500) = {m2['obs_delta_sV_4500_minus_2500_dex']:+.3f}$ dex",
        fontsize=8.2,
    )
    ax2.set_xlim(1400, 4620)
    ax2.set_ylim(0.012, 0.202)
    ax2.set_xlabel(r"Symmetric velocity half-window $V\ (\mathrm{km\,s^{-1}})$")
    ax2.set_ylabel(r"Conditional scatter $\sigma[s_V \mid L_{\mathrm{H}\alpha}]\ (\mathrm{dex})$")
    ax2.set_title(r"(b) Finite-Window Dispersion Curve ($N=20$)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    # Panel (c): 3 Side-by-Side Source Subpanels with Actual Forward Wing Predictions.
    v_centers = np.array([150.0, 650.0, 1250.0, 2000.0, 3000.0])
    src_list = ["RUBIES-EGS-55604", "RUBIES-EGS-42046", "JADES-GN-68797"]
    axes_c = [fig.add_subplot(gs_bot[0, i]) for i in range(3)]
    for i, (ax, sname) in enumerate(zip(axes_c, src_list)):
        ax.axvspan(1000, 3500, color="#F2F2F2", zorder=0)
        ax.axvline(1000, ls="--", lw=0.8, color=COL_GRAY)
        ax.axhline(2.86, ls=":", lw=0.9, color=COL_GRAY)

        # Model predictions conditioned on [0, 1000] km/s core
        ps = pred_curves[sname]["S_Cocoon_Cont"]
        pv = pred_curves[sname]["V_Funnel_Virial"]
        psv = pred_curves[sname]["SV_Cascade_Hybrid"]
        ax.fill_between(v_centers, ps["D_lo16"], ps["D_hi84"], color=COL_ORANGE, alpha=0.20, zorder=2)
        ax.plot(v_centers, ps["D_med"], "-", color=COL_ORANGE, lw=1.7, zorder=4, label=r"$\mathcal{S}_{\mathrm{cont}}$ cocoon")
        ax.fill_between(v_centers, pv["D_lo16"], pv["D_hi84"], color=COL_GREEN, alpha=0.16, zorder=2)
        ax.plot(v_centers, pv["D_med"], "--", color=COL_GREEN, lw=1.7, zorder=4, label=r"$\mathcal{V}_{\mathrm{funnel}}$ virial")
        ax.plot(v_centers, psv["D_med"], ":", color=COL_BLUE, lw=1.5, zorder=3, label=r"$\mathcal{SV}_{\mathrm{sharp}}$ cascade")

        # Observed native-pixel points (H-beta S/N >= 2)
        md = obs3[sname]["Method_A_Broad"]
        fa, fb = np.array(md["F_Ha_1e17"]), np.array(md["F_Hb_1e17"])
        sa, sb = np.array(md["sigma_Ha"]), np.array(md["sigma_Hb"])
        valid = fb >= 2.0 * sb
        D_v = fa[valid] / fb[valid]
        eD_v = D_v * np.hypot(sa[valid] / fa[valid], sb[valid] / fb[valid])
        ax.errorbar(v_centers[valid], D_v, yerr=eD_v, fmt="o", color=COL_DARK, ms=4.8, lw=1.3, capsize=2.6, zorder=6,
                    label="JWST broad data")

        ax.set_xlim(0, 3400)
        ax.set_ylim(2.0, 31.5)
        ax.set_title(sname, fontsize=9.8)
        ax.set_xlabel(r"$|v|\ (\mathrm{km\,s^{-1}})$")
        if i == 0:
            ax.set_ylabel(r"Broad $D(|v|) = F_{\mathrm{H}\alpha}/F_{\mathrm{H}\beta}$")
        else:
            ax.set_yticklabels([])
        if i == 2:
            ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)
        if i == 0:
            ax.text(1080, 26.8, "Held-out wing\ntest zone", fontsize=7.6, color=COL_GRAY)

    fig.text(0.53, 0.452, r"(c) Velocity-Resolved Broad Balmer Decrements vs. Core-Conditioned Forward Predictions",
             ha="center", va="center", fontsize=11.0)
    fig.savefig(FIGS_DIR / "fig3_native_pixel_confrontation.pdf")
    plt.close(fig)


def plot_fig4(art: dict):
    ens = art["s2_3"]["ensembles"]
    pstat = art["s2_3"]["plot_statistics"]
    slab_T = art["s1_4b"]["exact_competing_1d_E3_slab"]["HaRes_True_Nz_convergence"]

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
        plot_cov_ellipse(ax1, ens[key]["mean_2d_ba_paa_detected"], np.array(ens[key]["cov_2d_ba_paa_detected"]), 1.645, col, ls="-", lw=1.8)

    s_ff = ens["S_Cocoon_FF"]["samples"]
    det_ff = np.array([s["detected_3sig_MIRI"] for s in s_ff])
    rba_ff = np.array([s["R_ba"] for s in s_ff])
    rpa_ff = np.array([s["R_paa_a"] for s in s_ff])
    ax1.scatter(rba_ff[det_ff], rpa_ff[det_ff], c=COL_RED, marker="D", s=15, alpha=0.78, zorder=6)
    ax1.scatter(rba_ff[~det_ff], rpa_ff[~det_ff], facecolors="none", edgecolors=COL_RED, marker="D", s=11, alpha=0.25)
    plot_cov_ellipse(ax1, [np.mean(rba_ff), np.mean(rpa_ff)], np.cov(np.vstack([rba_ff, rpa_ff])), 1.645, COL_RED, ls="--", lw=1.7,
                     label=rf"$\mathcal{{S}}_{{\mathrm{{ff}}}}^\ast$: Pure free–free ({pstat['ff_censored_percent']:.0f}% censored)")

    sl_u = slab_T["Uniform_Cospatial"]["Nz=96"]
    sl_d = slab_T["Detached_Outer_Skin_z_gt_0p92H"]["Nz=96"]
    ax1.scatter([sl_u["R_beta_alpha_obs"]], [sl_u["R_Paa_alpha_obs"]], c=COL_PURPLE, edgecolors=COL_DARK, marker="*", s=135, zorder=10,
                label=r"1D $E_3$ co-spatial slab ($\mathrm{H}\alpha$ trapped)")
    ax1.scatter([sl_d["R_beta_alpha_obs"]], [sl_d["R_Paa_alpha_obs"]], facecolors="white", edgecolors=COL_PURPLE, lw=1.2, marker="*", s=130, zorder=10)

    ex, ey = float(pstat["err_Rba_SNR10"]), float(pstat["err_RPaa_SNR15"])
    ax1.errorbar([1.31], [0.80], xerr=[ex], yerr=[ey], fmt="+", color=COL_DARK, capsize=3.0, lw=1.2)
    ax1.text(1.195, 0.70, rf"1-target error ($\mathrm{{S/N}}_{{\mathrm{{Pa}}\alpha}}={pstat['SNR_Paa']:.0f}$)", fontsize=7.6)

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
    ax2.scatter(fpaha_ff_raw[in_rng & (~det_ff)], rpb_ff[in_rng & (~det_ff)], facecolors="none", edgecolors=COL_RED, marker="D", s=11, alpha=0.35,
                label=r"$\mathcal{S}_{\mathrm{ff}}^\ast$ pure free–free")
    if np.any(~in_rng):
        ax2.scatter(np.full(int(np.sum(~in_rng)), floor_f), rpb_ff[~in_rng], facecolors="none", edgecolors=COL_RED, marker="<", s=16, alpha=0.42,
                    label=r"$\mathcal{S}_{\mathrm{ff}}^\ast$ tail ($<2\times 10^{-5}$)")

    ax2.annotate(rf"$\mathcal{{V}}^\ast$ virial BLR" + "\n" + rf"($R_{{\mathrm{{Pa}}\beta,\alpha}}\simeq {pstat['virial_R_Pab_median']:.2f}$)",
                 xy=(0.045, 1.18), xytext=(0.00045, 1.10), arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_GREEN), fontsize=7.8, color=COL_GREEN)
    ax2.annotate(rf"$\mathcal{{SV}}^\ast$ cascade" + "\n" + rf"($F_{{\mathrm{{Pa}}\alpha}}/F_{{\mathrm{{H}}\alpha}}\simeq {pstat['SV_flux_median']:.2f}$)",
                 xy=(0.145, 1.00), xytext=(0.025, 0.78), arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_BLUE), fontsize=7.8, color=COL_BLUE)
    ax2.annotate(rf"$\mathcal{{S}}_{{\mathrm{{LTE}}}}^\ast$ (bf+ff):" + "\n" + rf"${pstat['virial_to_lte_median_flux']:.1f}\times$ flux deficit",
                 xy=(0.011, 0.87), xytext=(0.009, 0.56), arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_ORANGE), fontsize=7.8, color=COL_ORANGE)
    ax2.annotate(rf"$\mathcal{{S}}_{{\mathrm{{ff}}}}^\ast$: {pstat['ff_censored_percent']:.0f}% MIRI-censored",
                 xy=(0.00025, 0.72), xytext=(0.000042, 0.54), arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_RED), fontsize=7.8, color=COL_RED)

    ax2.set_xscale("log")
    ax2.set_xlim(1.3e-5, 0.38)
    ax2.set_ylim(0.48, 1.44)
    ax2.set_xlabel(r"Predicted flux ratio $F(\mathrm{Pa}\alpha) / F(\mathrm{H}\alpha)$")
    ax2.set_ylabel(r"Companion $\mathrm{Pa}\beta$ width ratio $R_{\mathrm{Pa}\beta,\alpha} = \sigma_{\mathrm{obs}}(\mathrm{Pa}\beta)/\sigma_{\mathrm{obs}}(\mathrm{H}\alpha)$")
    ax2.set_title(r"(b) Companion $\mathrm{Pa}\beta$ Width & Infrared Flux")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.savefig(FIGS_DIR / "fig4_paschen_baseline_control.pdf")
    plt.close(fig)


if __name__ == "__main__":
    art = load_artifacts()
    plot_fig1(art)
    plot_fig2(art)
    plot_fig3(art)
    plot_fig4(art)
    print(f"Exported Figures 1-3 to {FIGS_DIR}")
