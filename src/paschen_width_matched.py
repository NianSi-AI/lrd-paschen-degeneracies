"""Width-Matched Conditional Paschen Ensembles and CGS Saha-LTE Shell Microphysics.

Read-only calibration & verification script strictly anchored to locked artifacts:
  - data/frozen_rules_p3.json (SHA-256 verified, untouched)
  - paper/numbers_core.tex (SHA-256 verified, untouched)
  - paper/numbers_ext.tex & paper/numbers_mc.tex (SHA-256 verified, untouched)

Writes ONLY new versioned baseline files:
  - data/results/width_matched_paschen_results.json
  - paper/numbers_paschen.tex (+ .sha256)

Implements:
  1. Exact CGS Saha-Boltzmann and radiative-damping calculation for the Section 4.2 shell
     (T_e = 10^4 K, n_e = 3e11 cm^-3, tau_es = 2.5), evaluating n_2, n_3, N_2, N_3,
     line-center optical depths tau_{Ha,0}, tau_{Hb,0}, tau_{Paa,0} (at sigma_D = 220 km/s
     and pure thermal sigma_th), radiation-damping wing depth at |v| = 1000 km/s,
     Balmer (3646 A) and Paschen (8204 A) bound-free edge jumps, self-generated 5100 A
     thermal continuum luminosity, and the high-T_e (3e4 K) pure free-free LTE check.
  2. Width-matched 300-draw conditional forecast ensembles strictly inside the locked
     Table 1 (`frozen_rules_p3.json`) prior domain, calibrated to match the Section 5.2
     population width constraint (obs = 0.0640 dex, meas_rms = 0.0445 dex, int_pt = 0.0460 dex,
     int_ub95 = 0.0618 dex) under the identical N = 40 OLS-residual estimator and `ew_40`
     per-source measurement variances.
  3. Complete recomputation of:
     - 3-source broad-line (+ sideband) Balmer wing Fieller log-scores on [1000, 3500]
       and [1500, 3500] km/s;
     - Virial W_{Paa}(r) 4-way sensitivity on the calibrated V* ensemble;
     - Flux-ratio intrinsic vs. transport decomposition;
     - 2D and 3D Gaussian & Sobol empirical-mixture KL / Bhattacharyya overlap across
       sigma_cal in {0.00, 0.05, 0.10, 0.15} dex and N_targ = 1, 2, 3, 5;
     - 4000-trial finite-sample log-Bayes-factor quantiles & P(Delta ln BF > 2, > 5)
       plus fixed-depth MIRI S/N calculation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path
import numpy as np
from scipy.special import roots_hermitenorm, logsumexp

WORKSPACE = Path(__file__).resolve().parents[1]
P2_RELEASE = WORKSPACE
P2_MASTER_CSV = WORKSPACE / "data" / "jwst" / "jwst_master_catalog.csv"

sys.path.insert(0, str(WORKSPACE / "src"))
sys.path.insert(0, str(WORKSPACE / "src"))

import forward_models as fm
import balmer_wings as s21
import population_covariance as s22
import paschen_forecasts as s23
import closure_sensitivity as s24

RESULTS_DIR = WORKSPACE / "data" / "results"
OUT_JSON = RESULTS_DIR / "width_matched_paschen_results.json"
OUT_TEX = Path(os.environ.get("LRD_OUTPUT_ROOT", WORKSPACE)) / "paper" / "numbers_paschen.tex"

EXPECTED_FROZEN_SHA256 = "51d95fd4399e2ad3a1131acb774549d67ad6ec584747fd49bd3111fc178e3beb"

# CGS atomic constants (NIST ASD, Kramida et al. 2024)
SIGMA_T_CGS = 6.6524587321e-25
MP_G = 1.67262192369e-24
F_23_HA = 0.6407
F_24_HB = 0.1193
F_34_PAA = 0.8421
# Radiative damping rates (s^-1): A_{2p->1s} = 6.2649e8; l-mixed n=2 mean radiative rate = (3/4)*A_{2p->1s};
# n=3 l-mixed radiative decay rate ~ 9.98e7 s^-1. We evaluate both maximal 2p-branch damping and l-mixed n=2 damping.
GAMMA_2P_S = 6.2649e8
GAMMA_3_LMIX_S = 0.998e8
GAMMA_HA_MAX_S = GAMMA_2P_S + GAMMA_3_LMIX_S
GAMMA_HA_LMIX_S = 0.75 * GAMMA_2P_S + GAMMA_3_LMIX_S


def verify_all_locked_files() -> dict[str, str]:
    fm.verify_frozen_protocol()
    p = WORKSPACE / 'data' / 'frozen_rules_p3.json'
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert h == EXPECTED_FROZEN_SHA256
    return {'frozen_rules_p3.json': h}


# ============================================================================
# 1. Exact CGS Saha-LTE Line, Edge, Continuum, and Wing Calculation for Section 4.2
# ============================================================================
def _lte_hi_continuum_alpha_cgs(lam_angstrom: float, T_e: float, n_e: float, n_min_override: int | None = None) -> float:
    """Exact CGS LTE H I (bound-free n >= n_min + free-free) net absorption coefficient alpha_nu (cm^-1)."""
    nu = fm.C_CMS / (lam_angstrom * 1e-8)
    E_ry = fm.H_ERG_S * nu / fm.RY
    kT_ry = fm.KB_ERG_K * T_e / fm.RY
    c_ff = (4.0 * fm.E_ESU ** 6 / (3.0 * fm.ME_G * fm.H_ERG_S * fm.C_CMS)) * np.sqrt(
        2.0 * np.pi / (3.0 * fm.KB_ERG_K * fm.ME_G)
    )
    gff = fm.thermal_ff(E_ry, float(T_e), 64)
    n_min = int(np.ceil(1.0 / np.sqrt(E_ry))) if n_min_override is None else n_min_override
    n_arr = np.arange(n_min, 257, dtype=float)
    gbf = np.array([fm.gaunt_bf(int(nn), max(E_ry, 1.0 / (nn * nn) + 1e-11)) for nn in n_arr])
    bf_sum = float(np.sum(gbf * (2.0 / kT_ry) * np.exp(1.0 / (kT_ry * n_arr ** 2)) / (n_arr ** 3)))
    stim = -np.expm1(-fm.H_ERG_S * nu / (fm.KB_ERG_K * T_e))
    k_hi = c_ff * (T_e ** -0.5) * (nu ** -3) * stim * (gff + bf_sum)
    return float(n_e * n_e * k_hi)


def run_saha_shell_microphysics() -> dict:
    """Compute exact CGS Saha-Boltzmann populations, resonant depths, edge jumps & continuum luminosity."""
    T_e = 1.0e4
    n_e = 3.0e11
    tau_es = 2.5

    base = s24._saha_lte_closure(T_e, n_e, tau_es=tau_es)
    dr_cm = base["delta_R_cm"]
    R_sh_unit = base["R_shell_for_logLHa42p5_cm"]

    # Saha-Boltzmann excited populations n_n (cm^-3): n_n = n_e * n_p * n^2 * Lambda_e^3 * exp(Ry / (n^2 k_B T))
    lam_debroglie3 = ((fm.H_ERG_S ** 2) / (2.0 * np.pi * fm.ME_G * fm.KB_ERG_K * T_e)) ** 1.5
    def saha_n(n_prin: int, Te_val: float, ne_val: float) -> float:
        lam3 = ((fm.H_ERG_S ** 2) / (2.0 * np.pi * fm.ME_G * fm.KB_ERG_K * Te_val)) ** 1.5
        return float((ne_val ** 2) * (n_prin ** 2) * lam3 * np.exp(fm.RY / ((n_prin ** 2) * fm.KB_ERG_K * Te_val)))

    n2_lte = saha_n(2, T_e, n_e)
    n3_lte = saha_n(3, T_e, n_e)
    N2_lte = n2_lte * dr_cm
    N3_lte = n3_lte * dr_cm

    # Analytical sanity check: n_3 / n_2 = (9/4) * exp(-(1/4 - 1/9) Ry / kT)
    boltz_32 = (9.0 / 4.0) * np.exp(-(5.0 / 36.0) * fm.RY / (fm.KB_ERG_K * T_e))
    assert abs((n3_lte / n2_lte) / boltz_32 - 1.0) < 1e-13

    # Line-center optical depth for 1D velocity dispersion sigma_D (cm/s), including LTE stimulated emission:
    # sigma_{l,0} = (pi e^2 / (m_e c)) * f_lu * (lambda_0 / (sqrt(2 pi) sigma_D)) * (1 - exp(-h nu / k T))
    cross_pref = np.pi * (fm.E_ESU ** 2) / (fm.ME_G * fm.C_CMS)
    def line_center_tau(N_low: float, f_osc: float, lam_A: float, sig_kms: float, Te_val: float) -> float:
        lam_cm = lam_A * 1e-8
        nu = fm.C_CMS / lam_cm
        stim = -np.expm1(-fm.H_ERG_S * nu / (fm.KB_ERG_K * Te_val))
        sig_cms = sig_kms * 1.0e5
        phi_nu0 = lam_cm / (np.sqrt(2.0 * np.pi) * sig_cms)
        return float(N_low * cross_pref * f_osc * phi_nu0 * stim)

    sig_macro_kms = 220.0
    sig_th_kms = float(np.sqrt(fm.KB_ERG_K * T_e / MP_G) / 1.0e5)  # 9.085 km/s

    tau_Ha_220 = line_center_tau(N2_lte, F_23_HA, fm.LAM_HA_A, sig_macro_kms, T_e)
    tau_Hb_220 = line_center_tau(N2_lte, F_24_HB, fm.LAM_HB_A, sig_macro_kms, T_e)
    tau_Paa_220 = line_center_tau(N3_lte, F_34_PAA, fm.LAM_PAA_A, sig_macro_kms, T_e)
    tau_Ha_th = line_center_tau(N2_lte, F_23_HA, fm.LAM_HA_A, sig_th_kms, T_e)

    # Trapping core half-widths where tau(v) = 1: v_trap = sigma_D * sqrt(2 ln tau_0)
    v_trap_th_kms = float(sig_th_kms * np.sqrt(2.0 * np.log(tau_Ha_th)))
    v_trap_220_kms = float(sig_macro_kms * np.sqrt(2.0 * np.log(tau_Ha_220)))

    # Radiation-damping Lorentzian wing optical depth at |v| = 1000 km/s:
    # sigma_wing(dv) = (pi e^2 / m_e c) * f_lu * (Gamma / (4 pi^2 dv^2)) * stim
    v_wing_cms = 1000.0 * 1.0e5
    lam_ha_cm = fm.LAM_HA_A * 1e-8
    dnu_ha = v_wing_cms / lam_ha_cm
    stim_ha = -np.expm1(-fm.E_HA / (fm.KB_ERG_K * T_e))
    tau_wing_ha_max = float(N2_lte * cross_pref * F_23_HA * (GAMMA_HA_MAX_S / (4.0 * (np.pi ** 2) * (dnu_ha ** 2))) * stim_ha)
    tau_wing_ha_lmix = float(N2_lte * cross_pref * F_23_HA * (GAMMA_HA_LMIX_S / (4.0 * (np.pi ** 2) * (dnu_ha ** 2))) * stim_ha)

    # Balmer (3646 A) and Paschen (8204 A) bound-free jump optical depths across the same shell:
    # Edge jump Delta tau_bf(n) = N_n * sigma_{bf,n}(threshold^+) * (1 - exp(-E_n / k T))
    alpha_fs = (fm.E_ESU ** 2) / (fm.H_ERG_S / (2.0 * np.pi) * fm.C_CMS)
    a0_cm = (fm.H_ERG_S / (2.0 * np.pi)) ** 2 / (fm.ME_G * (fm.E_ESU ** 2))
    sig_kramers_pref = (64.0 * np.pi / (3.0 * np.sqrt(3.0))) * alpha_fs * (a0_cm ** 2)  # 7.90707e-18 cm^2

    g_bf2_edge = float(fm.gaunt_bf(2, 0.25 + 1e-9))
    g_bf3_edge = float(fm.gaunt_bf(3, 1.0 / 9.0 + 1e-9))
    stim_bal_edge = float(-np.expm1(-(fm.RY / 4.0) / (fm.KB_ERG_K * T_e)))
    stim_pas_edge = float(-np.expm1(-(fm.RY / 9.0) / (fm.KB_ERG_K * T_e)))

    dtau_balmer_jump_n2 = float(N2_lte * sig_kramers_pref * 2.0 * g_bf2_edge * stim_bal_edge)
    dtau_paschen_jump_n3 = float(N3_lte * sig_kramers_pref * 3.0 * g_bf3_edge * stim_pas_edge)
    tau_cont_3645 = float(_lte_hi_continuum_alpha_cgs(3645.0, T_e, n_e, n_min_override=2) * dr_cm)
    tau_cont_3647 = float(_lte_hi_continuum_alpha_cgs(3647.0, T_e, n_e, n_min_override=3) * dr_cm)
    tau_cont_8202 = float(_lte_hi_continuum_alpha_cgs(8202.0, T_e, n_e, n_min_override=3) * dr_cm)
    tau_cont_8206 = float(_lte_hi_continuum_alpha_cgs(8206.0, T_e, n_e, n_min_override=4) * dr_cm)
    assert abs((tau_cont_3645 - tau_cont_3647) - dtau_balmer_jump_n2) < 0.01
    assert abs((tau_cont_8202 - tau_cont_8206) - dtau_paschen_jump_n3) < 0.005

    # Self-generated thermal continuum luminosity lambda * L_lambda at 5100 A at R_sh = 7.94e14 cm:
    lam_5100_cm = 5100.0e-8
    nu_5100 = fm.C_CMS / lam_5100_cm
    alpha_5100_lte = _lte_hi_continuum_alpha_cgs(5100.0, T_e, n_e, n_min_override=3)
    # Pure free-free absorption coefficient at 5100 A (sub-LTE n>=3 limit):
    E_5100_ry = fm.H_ERG_S * nu_5100 / fm.RY
    c_ff_5100 = (4.0 * fm.E_ESU ** 6 / (3.0 * fm.ME_G * fm.H_ERG_S * fm.C_CMS)) * np.sqrt(
        2.0 * np.pi / (3.0 * fm.KB_ERG_K * fm.ME_G)
    )
    gff_5100 = float(fm.thermal_ff(E_5100_ry, float(T_e), 64))
    alpha_5100_ff = float((n_e ** 2) * c_ff_5100 * (T_e ** -0.5) * (nu_5100 ** -3)
                          * (-np.expm1(-fm.H_ERG_S * nu_5100 / (fm.KB_ERG_K * T_e))) * gff_5100)

    B_nu_5100 = (2.0 * fm.H_ERG_S * (nu_5100 ** 3) / (fm.C_CMS ** 2)) / np.expm1(fm.H_ERG_S * nu_5100 / (fm.KB_ERG_K * T_e))
    V_sh_unit = 4.0 * np.pi * (R_sh_unit ** 2) * dr_cm

    eps_hb = base["eps_cont_Hb_LTE"]
    eta_ha = base["eta_Ha_LTE"]
    eps_5100_lte = alpha_5100_lte / (n_e * SIGMA_T_CGS)
    eps_5100_ff = alpha_5100_ff / (n_e * SIGMA_T_CGS)
    w_ha, _ = fm.exact_sphere_girsanov_and_cbar(tau_es, eps_hb * eta_ha)
    w_5100_lte, _ = fm.exact_sphere_girsanov_and_cbar(tau_es, eps_5100_lte)
    w_5100_ff, _ = fm.exact_sphere_girsanov_and_cbar(tau_es, eps_5100_ff)
    f_esc_ha_shell = float(w_ha.sum())
    f_esc_5100_lte = float(w_5100_lte.sum())
    f_esc_5100_ff = float(w_5100_ff.sum())

    # Escaping 5100 A thermal continuum from the R_sh = 7.94e14 cm shell (pure ff to full LTE bf+ff),
    # plus the 1/f_esc,Ha volume-rescaled LTE value:
    lamLlam_5100_ff_Rsh = float(nu_5100 * V_sh_unit * (4.0 * np.pi * alpha_5100_ff * B_nu_5100) * f_esc_5100_ff)
    lamLlam_5100_lte_Rsh = float(nu_5100 * V_sh_unit * (4.0 * np.pi * alpha_5100_lte * B_nu_5100) * f_esc_5100_lte)
    lamLlam_5100_lte_scaled = float(lamLlam_5100_lte_Rsh / f_esc_ha_shell)

    # High-T_e (30,000 K) pure free-free check: density needed for eps_ff(Hbeta) = 0.05 and resulting LTE tau_{Ha,0}(220)
    T_hi = 3.0e4
    nu_hb = fm.C_CMS / (fm.LAM_HB_A * 1e-8)
    E_hb_ry = fm.H_ERG_S * nu_hb / fm.RY
    gff_hi = float(fm.thermal_ff(E_hb_ry, T_hi, 64))
    k_ff_hb_3e4 = c_ff_5100 * (T_hi ** -0.5) * (nu_hb ** -3) * (-np.expm1(-fm.H_ERG_S * nu_hb / (fm.KB_ERG_K * T_hi))) * gff_hi
    ne_ff_3e4 = float(0.05 * SIGMA_T_CGS / k_ff_hb_3e4)
    dr_ff_3e4 = float(tau_es / (ne_ff_3e4 * SIGMA_T_CGS))
    N2_lte_3e4 = saha_n(2, T_hi, ne_ff_3e4) * dr_ff_3e4
    tau_Ha_220_3e4 = line_center_tau(N2_lte_3e4, F_23_HA, fm.LAM_HA_A, sig_macro_kms, T_hi)

    # Assertions on key physical values
    assert 1700.0 < tau_Ha_220 < 1770.0
    assert 250.0 < tau_Hb_220 < 262.0
    assert 970.0 < tau_Paa_220 < 1010.0
    assert 0.008 < tau_wing_ha_max < 0.013
    assert 1.25 < dtau_balmer_jump_n2 < 1.38
    assert 0.40 < dtau_paschen_jump_n3 < 0.47
    assert 41.3 < np.log10(lamLlam_5100_ff_Rsh) < 41.5
    assert 42.0 < np.log10(lamLlam_5100_lte_Rsh) < 42.3
    assert tau_Ha_220_3e4 > 200.0

    return {
        **base,
        "n2_LTE_cm3": n2_lte,
        "n3_LTE_cm3": n3_lte,
        "N2_LTE_cm2": N2_lte,
        "N3_LTE_cm2": N3_lte,
        "sigma_th_kms": sig_th_kms,
        "tau_Ha0_at_220kms": tau_Ha_220,
        "tau_Hb0_at_220kms": tau_Hb_220,
        "tau_Paa0_at_220kms": tau_Paa_220,
        "tau_Ha0_at_thermal": tau_Ha_th,
        "v_trap_thermal_kms": v_trap_th_kms,
        "v_trap_220kms": v_trap_220_kms,
        "tau_wing_Ha_1000kms_max2p": tau_wing_ha_max,
        "tau_wing_Ha_1000kms_lmixed": tau_wing_ha_lmix,
        "delta_tau_bf_Balmer_3646": dtau_balmer_jump_n2,
        "delta_tau_bf_Paschen_8204": dtau_paschen_jump_n3,
        "tau_cont_3645_minus": tau_cont_3645,
        "tau_cont_8202_minus": tau_cont_8202,
        "f_esc_Ha_shell": f_esc_ha_shell,
        "f_esc_5100_lte": f_esc_5100_lte,
        "f_esc_5100_ff": f_esc_5100_ff,
        "log10_lamLlam_5100_ff_Rsh": float(np.log10(lamLlam_5100_ff_Rsh)),
        "log10_lamLlam_5100_lte_Rsh": float(np.log10(lamLlam_5100_lte_Rsh)),
        "log10_lamLlam_5100_lte_fesc_scaled": float(np.log10(lamLlam_5100_lte_scaled)),
        "high_Te_3e4K_ff_check": {
            "T_e_K": T_hi,
            "target_eps_ff_Hb": 0.05,
            "required_n_e_cm3": ne_ff_3e4,
            "tau_Ha0_LTE_at_220kms": tau_Ha_220_3e4,
        },
    }


# ============================================================================
# 2. Width-Matched 300-Draw Ensembles + N=40 Compatibility + M3 + KL/BF
# ============================================================================
def load_m1_n40_design() -> dict:
    """Load exact N=40 design h, observed width scatter, and per-source ew_meas from Section 5.2."""
    with P2_MASTER_CSV.open() as f:
        clean = [r for r in csv.DictReader(f) if r["cont_qc_pass"] == "True"]
    assert len(clean) == 40
    ln10 = np.log(10.0)
    h = np.array([float(r["log_lha"]) for r in clean])
    w = np.array([np.log10(float(r["FWHM_sg"])) for r in clean])
    ew_meas = np.array([float(r["eW_core_kms"]) / (max(float(r["W_core_kms"]), 100.0) * ln10) for r in clean])
    X = np.column_stack([np.ones(40), h - np.mean(h)])
    rw = w - X @ np.linalg.lstsq(X, w, rcond=None)[0]
    s_obs_w = float(np.sqrt(np.sum(rw ** 2) / 38.0))
    s_meas_rms = float(np.sqrt(np.mean(ew_meas ** 2)))

    m1_json = json.loads((RESULTS_DIR / "population_covariance_results.json").read_text())["M1"]
    assert abs(s_obs_w - m1_json["S0_baseline_40"]["sigma_w_obs_cond_dex"]) < 1e-12
    assert abs(s_meas_rms ** 2 - m1_json["Sigma_meas_2d"][0][0]) < 1e-12
    return {
        "h": h,
        "X": X,
        "ew_meas": ew_meas,
        "sigma_w_obs_cond_dex": s_obs_w,
        "sigma_w_meas_rms_dex": s_meas_rms,
        "sigma_w_int_pt_dex": float(m1_json["intrinsic_sigma_w_cond_point_dex"]),
        "sigma_w_int_ub95_dex": float(m1_json["intrinsic_sigma_w_cond_ub95_dex"]),
    }


def evaluate_n40_width_consistency(log_fwhm_draws: np.ndarray, m1_ref: dict, seed: int = 20261206, n_mc: int = 10000) -> dict:
    """Evaluate intrinsic scatter and exact N=40 OLS-residual observed scatter distribution with ew_meas."""
    sig_int = float(np.std(log_fwhm_draws, ddof=1))
    sig_quad = float(np.hypot(sig_int, m1_ref["sigma_w_meas_rms_dex"]))

    rng = np.random.default_rng(seed)
    X = m1_ref["X"]
    P_perp = np.eye(40) - X @ np.linalg.pinv(X)
    idx = rng.integers(len(log_fwhm_draws), size=(n_mc, 40))
    w_sim = log_fwhm_draws[idx] + rng.normal(size=(n_mc, 40)) * m1_ref["ew_meas"][None, :]
    rw_sim = w_sim @ P_perp.T
    sig_obs_sim = np.sqrt(np.sum(rw_sim ** 2, axis=1) / 38.0)

    obs_val = m1_ref["sigma_w_obs_cond_dex"]
    p_le = float(np.mean(sig_obs_sim <= obs_val))
    p_ge = float(np.mean(sig_obs_sim >= obs_val))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    q025, q50, q975 = np.quantile(sig_obs_sim, [0.025, 0.50, 0.975])

    return {
        "fwhm_sg_med_kms": float(np.median(10.0 ** log_fwhm_draws)),
        "sigma_w_intrinsic_dex": sig_int,
        "sigma_w_pred_obs_quadrature_dex": sig_quad,
        "sigma_w_pred_obs_N40_med_dex": float(q50),
        "sigma_w_pred_obs_N40_ci95_dex": [float(q025), float(q975)],
        "p_obs_le_0p064": p_le,
        "p_two_sided_N40": p_two,
    }


def build_width_matched_ensembles(n_draws: int = 300) -> dict:
    proto = json.loads((WORKSPACE / "data" / "frozen_rules_p3.json").read_text())
    bounds = proto["parameter_bounds"]
    m1_ref = load_m1_n40_design()
    v_g, dv_g, _ = fm.make_velocity_grid(20.0)
    sig_nir, sig_mir = fm.LSF_NIR_KMS, fm.LSF_MIR_KMS

    ensembles = {
        "S_Cocoon_LTE": [],
        "S_Cocoon_LTE_cbar1": [],
        "S_Cocoon_FF": [],
        "V_Funnel_Virial": [],
        "V_Funnel_Powerlaw": [],
        "SV_Detached_Screen": [],
    }
    ens_profiles = {"S_Cocoon_LTE": [], "S_Cocoon_FF": [], "V_Funnel_Virial": [], "SV_Detached_Screen": []}
    ens_log_fwhm = {k: [] for k in ens_profiles}
    ens_flux_decomp = {"S_LTE_int": [], "S_LTE_trans": [], "V_int": [], "SV_int": [], "SV_trans": []}
    v_wpaa_variants = {"same_n4_W_Hb": [], "baseline": [], "equal_W_Ha": [], "outer_BLR_m0p30": []}

    # Check S_Cocoon_FF detection count across candidate lower bounds (0.025 -> 0.022 -> 0.020) for n_draws = 300:
    eps_lo_s = 0.025
    for cand_lo in (0.025, 0.022, 0.020):
        rng_test = np.random.default_rng(2026120101)
        test_det = 0
        for _ in range(n_draws):
            tau_es = float(2.45 * (10.0 ** rng_test.normal(0.0, 0.025)))
            T_e = float(10.0 ** rng_test.uniform(np.log10(8500.0), np.log10(14500.0)))
            sig0 = float(rng_test.uniform(160.0, 260.0))
            eps_c = float(10.0 ** rng_test.uniform(np.log10(cand_lo), np.log10(0.13)))
            _ = float(rng_test.choice([0.0, 0.0, 0.25, 0.55]))
            D0 = float(rng_test.uniform(7.5, 16.0))
            paa0 = float(rng_test.uniform(0.336, 0.75))
            m_ff_t = fm.model_S_cocoon(
                tau_es=tau_es, T_e=T_e, sigma_0_kms=sig0, eps_cont_hb=eps_c, x_hminus=0.0,
                D0_src=D0, paa0_over_hb0=paa0, pab0_over_hb0=0.485 * paa0,
                opacity_mode="HI_ff_only", use_exact_cbar=True,
            )
            if m_ff_t["stats"]["F_Paa"] / max(m_ff_t["stats"]["F_Ha"], 1e-300) >= s23.FLUX_LIMIT:
                test_det += 1
        eps_lo_s = cand_lo
        if test_det >= 8:
            break
    print(f"Note: S_FF det count at eps_lo={eps_lo_s} is {test_det} (>= 8 required for 3D KL).")

    # 1. Family S draws (paired across S_LTE, S_LTE_cbar1, S_FF)
    rng_s = np.random.default_rng(2026120101)
    b_s = bounds["S_cocoon"]
    for _ in range(n_draws):
        tau_es = float(2.45 * (10.0 ** rng_s.normal(0.0, 0.025)))
        T_e = float(10.0 ** rng_s.uniform(np.log10(8500.0), np.log10(14500.0)))
        sig0 = float(rng_s.uniform(160.0, 260.0))
        eps_c = float(10.0 ** rng_s.uniform(np.log10(eps_lo_s), np.log10(0.13)))
        x_hm = float(rng_s.choice([0.0, 0.0, 0.25, 0.55]))
        D0 = float(rng_s.uniform(7.5, 16.0))
        paa0 = float(rng_s.uniform(0.336, 0.75))
        pab0 = 0.485 * paa0

        # Assert strict inclusion in frozen_rules_p3.json prior box
        assert b_s["tau_es"][0] <= tau_es <= b_s["tau_es"][1]
        assert b_s["T_e_K"][0] <= T_e <= b_s["T_e_K"][1]
        assert b_s["sigma_0_kms"][0] <= sig0 <= b_s["sigma_0_kms"][1]
        assert b_s["eps_cont_hb"][0] <= eps_c <= b_s["eps_cont_hb"][1]
        assert b_s["x_hminus"][0] <= x_hm <= b_s["x_hminus"][1]
        assert b_s["D0_src"][0] <= D0 <= b_s["D0_src"][1]

        for key, omode, ucb, xh_use in (
            ("S_Cocoon_LTE", "HI_LTE_bf_ff", True, x_hm),
            ("S_Cocoon_LTE_cbar1", "HI_LTE_bf_ff", False, x_hm),
            ("S_Cocoon_FF", "HI_ff_only", True, 0.0),
        ):
            m = fm.model_S_cocoon(
                tau_es=tau_es, T_e=T_e, sigma_0_kms=sig0, eps_cont_hb=eps_c, x_hminus=xh_use,
                D0_src=D0, paa0_over_hb0=paa0, pab0_over_hb0=pab0,
                opacity_mode=omode, use_exact_cbar=ucb,
            )
            st = m["stats"]
            sb, sa = s23.lsf_broadened_rms(st["sigma_Hb_kms"], sig_nir), s23.lsf_broadened_rms(st["sigma_Ha_kms"], sig_nir)
            spa, spb = s23.lsf_broadened_rms(st["sigma_Paa_kms"], sig_mir), s23.lsf_broadened_rms(st["sigma_Pab_kms"], sig_nir)
            f_rat = st["F_Paa"] / max(st["F_Ha"], 1e-300)
            ensembles[key].append({
                "R_ba": sb / sa, "R_paa_a": spa / sa, "R_pab_a": spb / sa,
                "F_Paa_over_F_Ha": f_rat, "D_wing_over_core": st["D_wing_over_core"],
                "detected_3sig_MIRI": bool(f_rat >= s23.FLUX_LIMIT),
            })
            if key in ens_profiles:
                ens_profiles[key].append((m["profiles"]["Hb"], m["profiles"]["Ha"]))
                ens_log_fwhm[key].append(np.log10(s22.fit_single_gaussian_fwhm(v_g, m["profiles"]["Ha"])))
            if key == "S_Cocoon_LTE":
                ens_flux_decomp["S_LTE_int"].append(paa0 / D0)
                ens_flux_decomp["S_LTE_trans"].append(m["f_esc"]["Paa"] / m["f_esc"]["Ha"])

    # 2. Family V draws (paired across Dr_only and powerlaw + 4 W_Paa variants)
    rng_v = np.random.default_rng(2026120102)
    b_v = bounds["V_virial_funnel"]
    for _ in range(n_draws):
        inc = float(np.rad2deg(np.arccos(rng_v.uniform(0.0, np.cos(np.deg2rad(62.0))))))
        vk = float(np.clip(rng_v.normal(3100.0, 180.0), 2200.0, 4000.0))
        rout = float(10.0 ** rng_v.uniform(np.log10(20.0), np.log10(48.0)))
        gam_ha = float(rng_v.uniform(1.62, 1.88))
        gam_hb = gam_ha + float(rng_v.uniform(0.20, 0.65))
        gam_paa = gam_ha + float(rng_v.uniform(0.02, 0.40))
        gam_pab = gam_paa + float(rng_v.uniform(0.00, 0.15))
        bturb = float(rng_v.uniform(0.22, 0.34))
        d_out = float(rng_v.uniform(10.0, 21.0))
        paa0 = float(rng_v.uniform(0.336, 0.75))
        pab0 = 0.485 * paa0

        assert b_v["incl_deg_min"][0] <= 62.0 <= b_v["incl_deg_min"][1] and inc >= 62.0
        assert 2200.0 <= vk <= 4000.0
        assert b_v["r_out_over_r_in"][0] <= rout <= b_v["r_out_over_r_in"][1]
        assert b_v["gamma_ha"][0] <= gam_ha <= b_v["gamma_ha"][1]
        assert b_v["gamma_hb"][0] <= gam_hb <= b_v["gamma_hb"][1]
        assert b_v["beta_turb"][0] <= bturb <= b_v["beta_turb"][1]
        assert b_v["D_outer"][0] <= d_out <= b_v["D_outer"][1]

        for key, cm in (("V_Funnel_Virial", "Dr_only"), ("V_Funnel_Powerlaw", "powerlaw")):
            m = fm.model_V_virial_funnel(
                v_K_in_kms=vk, incl_deg=inc, r_out_over_r_in=rout,
                gamma_hb=gam_hb, gamma_ha=gam_ha, gamma_paa=gam_paa, gamma_pab=gam_pab,
                beta_turb=bturb, D_inner=3.4, D_outer=d_out, paa0_over_hb0=paa0, pab0_over_hb0=pab0, clean_mode=cm,
            )
            st = m["stats"]
            sb, sa = s23.lsf_broadened_rms(st["sigma_Hb_kms"], sig_nir), s23.lsf_broadened_rms(st["sigma_Ha_kms"], sig_nir)
            spa, spb = s23.lsf_broadened_rms(st["sigma_Paa_kms"], sig_mir), s23.lsf_broadened_rms(st["sigma_Pab_kms"], sig_nir)
            f_rat = st["F_Paa"] / max(st["F_Ha"], 1e-300)
            ensembles[key].append({
                "R_ba": sb / sa, "R_paa_a": spa / sa, "R_pab_a": spb / sa,
                "F_Paa_over_F_Ha": f_rat, "D_wing_over_core": st["D_wing_over_core"],
                "detected_3sig_MIRI": bool(f_rat >= s23.FLUX_LIMIT),
            })
            if key == "V_Funnel_Virial":
                ens_profiles[key].append((m["profiles"]["Hb"], m["profiles"]["Ha"]))
                ens_log_fwhm[key].append(np.log10(s22.fit_single_gaussian_fwhm(v_g, m["profiles"]["Ha"])))
                ens_flux_decomp["V_int"].append(float(f_rat))
                m_out = fm.model_V_virial_funnel(
                    v_K_in_kms=vk, incl_deg=inc, r_out_over_r_in=rout,
                    gamma_hb=gam_hb, gamma_ha=gam_ha, gamma_paa=gam_ha - 0.30, gamma_pab=gam_ha - 0.25,
                    beta_turb=bturb, D_inner=3.4, D_outer=d_out, paa0_over_hb0=paa0, pab0_over_hb0=pab0, clean_mode="Dr_only",
                )
                sp_hb = np.hypot(st["sigma_Hb_kms"], sig_mir)
                sp_ha = np.hypot(st["sigma_Ha_kms"], sig_mir)
                sp_out = np.hypot(m_out["stats"]["sigma_Paa_kms"], sig_mir)
                v_wpaa_variants["same_n4_W_Hb"].append((float(sp_hb / sa), float(f_rat)))
                v_wpaa_variants["baseline"].append((float(spa / sa), float(f_rat)))
                v_wpaa_variants["equal_W_Ha"].append((float(sp_ha / sa), float(f_rat)))
                v_wpaa_variants["outer_BLR_m0p30"].append((float(sp_out / sa), float(f_rat)))

    # 3. Family SV draws
    rng_sv = np.random.default_rng(2026120103)
    b_sv = bounds["SV_conversion_hybrid"]
    for _ in range(n_draws):
        tau_es = float(2.25 * (10.0 ** rng_sv.normal(0.0, 0.020)))
        T_e = float(10.0 ** rng_sv.uniform(np.log10(10500.0), np.log10(13500.0)))
        sig_g = float(rng_sv.uniform(220.0, 320.0))
        thb = float(10.0 ** rng_sv.uniform(np.log10(4.0), np.log10(11.0)))
        eps4 = float(rng_sv.uniform(0.03, 0.15))
        D0 = float(rng_sv.uniform(2.9, 4.8))
        paa0 = float(rng_sv.uniform(0.336, 0.75))
        pab0 = 0.485 * paa0

        assert b_sv["tau_es"][0] <= tau_es <= b_sv["tau_es"][1]
        assert b_sv["T_e_K"][0] <= T_e <= b_sv["T_e_K"][1]
        assert b_sv["sigma_gas_kms"][0] <= sig_g <= b_sv["sigma_gas_kms"][1]
        assert b_sv["tau_hb0"][0] <= thb <= b_sv["tau_hb0"][1]
        assert b_sv["eps_th4"][0] <= eps4 <= b_sv["eps_th4"][1]
        assert b_sv["D0_src"][0] <= D0 <= b_sv["D0_src"][1]

        m = fm.model_SV_conversion_hybrid(
            tau_es=tau_es, T_e=T_e, sigma_gas_kms=sig_g, tau_hb0=thb, eps_th4=eps4,
            D0_src=D0, paa0_over_hb0=paa0, pab0_over_hb0=pab0, use_exact_cbar=True,
        )
        st = m["stats"]
        sb, sa = s23.lsf_broadened_rms(st["sigma_Hb_kms"], sig_nir), s23.lsf_broadened_rms(st["sigma_Ha_kms"], sig_nir)
        spa, spb = s23.lsf_broadened_rms(st["sigma_Paa_kms"], sig_mir), s23.lsf_broadened_rms(st["sigma_Pab_kms"], sig_nir)
        f_rat = st["F_Paa"] / max(st["F_Ha"], 1e-300)
        ensembles["SV_Detached_Screen"].append({
            "R_ba": sb / sa, "R_paa_a": spa / sa, "R_pab_a": spb / sa,
            "F_Paa_over_F_Ha": f_rat, "D_wing_over_core": st["D_wing_over_core"],
            "detected_3sig_MIRI": bool(f_rat >= s23.FLUX_LIMIT),
        })
        ens_profiles["SV_Detached_Screen"].append((m["profiles"]["Hb"], m["profiles"]["Ha"]))
        ens_log_fwhm["SV_Detached_Screen"].append(np.log10(s22.fit_single_gaussian_fwhm(v_g, m["profiles"]["Ha"])))
        ens_flux_decomp["SV_int"].append(paa0 / D0)
        ens_flux_decomp["SV_trans"].append(float(f_rat / (paa0 / D0)))

    # Hard assertions on N=40 width consistency (Target bounds: intrinsic in [0.040, 0.058] < 0.0618, N=40 two-sided p > 0.15.)
    width_consistency = {}
    for i_k, (k, lw_list) in enumerate(ens_log_fwhm.items()):
        wc = evaluate_n40_width_consistency(np.asarray(lw_list), m1_ref, seed=20261210 + i_k)
        assert 0.040 <= wc["sigma_w_intrinsic_dex"] <= 0.058 < m1_ref["sigma_w_int_ub95_dex"], (
            f"{k} intrinsic scatter {wc['sigma_w_intrinsic_dex']:.4f} outside [0.040, 0.058]"
        )
        assert wc["p_two_sided_N40"] > 0.15, f"{k} N=40 two-sided p = {wc['p_two_sided_N40']:.4f} <= 0.15"
        width_consistency[k] = wc

    # Summaries & hard assertion n_det >= 8 for S_Cocoon_FF
    summaries = {}
    for k, recs in ensembles.items():
        rba = np.array([r["R_ba"] for r in recs])
        rpa = np.array([r["R_paa_a"] for r in recs])
        rpb = np.array([r["R_pab_a"] for r in recs])
        fr = np.array([r["F_Paa_over_F_Ha"] for r in recs])
        det = np.array([r["detected_3sig_MIRI"] for r in recs])
        n_det = int(np.sum(det))
        assert n_det >= 8, f"{k} has only {n_det} < 8 detected draws."
        summaries[k] = {
            "n_draws": len(recs),
            "n_detected": n_det,
            "detection_rate_deep_MIRI": float(np.mean(det)),
            "F_Paa_over_F_Ha_median_ci90": np.quantile(fr, [0.5, 0.05, 0.95]).tolist(),
            "F_Paa_over_F_Ha_detected_median_ci90": np.quantile(fr[det], [0.5, 0.05, 0.95]).tolist(),
            "R_beta_alpha_median_ci90": np.quantile(rba, [0.5, 0.05, 0.95]).tolist(),
            "R_Paa_alpha_all_median_ci90": np.quantile(rpa, [0.5, 0.05, 0.95]).tolist(),
            "R_Paa_alpha_detected_median_ci90": np.quantile(rpa[det], [0.5, 0.05, 0.95]).tolist(),
            "R_Pab_alpha_all_median_ci90": np.quantile(rpb, [0.5, 0.05, 0.95]).tolist(),
            "mean_2d_ba_paa_detected": [float(np.mean(rba[det])), float(np.mean(rpa[det]))],
            "cov_2d_ba_paa_detected": np.cov(np.vstack([rba[det], rpa[det]])).tolist(),
            "mean_3d_ba_paa_logF_detected": [
                float(np.mean(rba[det])), float(np.mean(rpa[det])), float(np.mean(np.log10(np.maximum(fr[det], 1e-10))))
            ],
            "cov_3d_ba_paa_logF_detected": np.cov(
                np.vstack([rba[det], rpa[det], np.log10(np.maximum(fr[det], 1e-10))])
            ).tolist(),
            "samples": recs,
        }

    # Virial W_Paa sensitivity summaries
    virial_sens = {}
    for k, vals in v_wpaa_variants.items():
        rpa = np.array([x[0] for x in vals])
        fr = np.array([x[1] for x in vals])
        virial_sens[k] = {
            "R_Paa_obs_med_ci90": np.quantile(rpa, [0.5, 0.05, 0.95]).tolist(),
            "F_Paa_over_F_Ha_med": float(np.median(fr)),
        }

    # Exact 3-source M3 Balmer wing Fieller back-test
    obs_3, src_pix = s21.extract_real_3source_5windows()
    base_g = fm.bin_gaussian(fm.make_velocity_grid(20.0)[2], 0.0, 1360.0)
    per_src_lib = {sname: {} for sname in src_pix}
    for sname, (wave, err, meta) in src_pix.items():
        fb0, fa0 = s21.convolve_and_project_to_source(v_g, dv_g, base_g, base_g, wave, err, meta)
        per_src_lib[sname]["M0_Achromatic"] = np.asarray([fb0 / fa0])
        for mk, plist in ens_profiles.items():
            shs = []
            for Lb, La in plist:
                fb5, fa5 = s21.convolve_and_project_to_source(v_g, dv_g, Lb, La, wave, err, meta)
                shs.append(fb5 / fa5)
            per_src_lib[sname][mk] = np.asarray(shs)

    alpha_grid = np.linspace(0.002, 0.40, 600)
    mod_names = ["M0_Achromatic", "S_Cocoon_LTE", "S_Cocoon_FF", "V_Funnel_Virial", "SV_Detached_Screen"]
    m3_backtest = {}
    for mt in ("Method_A_Broad", "Method_A_Plus_SidebandCov"):
        m3_backtest[mt] = {}
        for stag, use_g in (("Primary_1000kms_rho0", False), ("GuardBand_1500kms_rho0", True)):
            idx_c = np.array([0, 1])
            idx_w = np.array([3, 4]) if use_g else np.array([2, 3, 4])
            used = np.r_[idx_c, idx_w]
            scores_m = {}
            for mk in mod_names:
                tot_lp = 0.0
                for sname, sdata in obs_3.items():
                    md = sdata[mt]
                    fa = np.array(md["F_Ha_1e17"]); fb = np.array(md["F_Hb_1e17"])
                    Sig_a = np.array(md["cov_Ha"]); Sig_b = np.array(md["cov_Hb"])
                    core_t, joint_t = [], []
                    for template in per_src_lib[sname][mk]:
                        sh = template / template[0]
                        ratio = alpha_grid[:, None] * sh
                        z = fb - ratio * fa
                        cov = Sig_b + ratio[:, :, None] * Sig_a * ratio[:, None, :]
                        def _g(ix):
                            cc = cov[:, ix, :][:, :, ix]
                            yy = z[:, ix]
                            sg, ld = np.linalg.slogdet(cc)
                            assert np.all(sg > 0)
                            sq = (yy * np.linalg.solve(cc, yy[:, :, None])[:, :, 0]).sum(1)
                            return -0.5 * (len(ix) * np.log(2.0 * np.pi) + ld + sq)
                        core_t.append(_g(idx_c))
                        joint_t.append(_g(used))
                    norm = logsumexp(core_t)
                    post = np.exp(np.asarray(core_t) - norm)
                    assert float(np.max(post.sum(0)[[0, -1]])) < 1e-7
                    tot_lp += float(logsumexp(joint_t) - norm)
                scores_m[mk] = tot_lp
            base_lp = scores_m["M0_Achromatic"]
            m3_backtest[mt][stag] = {mk: float(scores_m[mk] - base_lp) for mk in ens_profiles}

    # Flux contrast decomposition
    flux_decomp = {
        "S_LTE_intrinsic_med": float(np.median(ens_flux_decomp["S_LTE_int"])),
        "S_LTE_transport_med": float(np.median(ens_flux_decomp["S_LTE_trans"])),
        "S_LTE_transport_suppression_factor": float(1.0 / np.median(ens_flux_decomp["S_LTE_trans"])),
        "V_intrinsic_med": float(np.median(ens_flux_decomp["V_int"])),
        "V_over_S_LTE_intrinsic_ratio": float(np.median(ens_flux_decomp["V_int"]) / np.median(ens_flux_decomp["S_LTE_int"])),
        "SV_intrinsic_med": float(np.median(ens_flux_decomp["SV_int"])),
        "SV_cascade_boost_factor": float(np.median(ens_flux_decomp["SV_trans"])),
    }

    # Exact 2D and 3D Gaussian & Empirical Mixture KL / BC + Shared Calibration (N = 1, 2, 3, 5)
    pairs = [
        ("S_LTE_vs_V", "S_Cocoon_LTE", "V_Funnel_Virial"),
        ("S_LTE_cbar1_vs_V", "S_Cocoon_LTE_cbar1", "V_Funnel_Virial"),
        ("S_FF_vs_V", "S_Cocoon_FF", "V_Funnel_Virial"),
        ("SV_vs_V", "SV_Detached_Screen", "V_Funnel_Virial"),
        ("SV_vs_S_LTE", "SV_Detached_Screen", "S_Cocoon_LTE"),
        ("S_LTE_vs_V_powerlaw", "S_Cocoon_LTE", "V_Funnel_Powerlaw"),
    ]
    detected = {
        k: np.array([[r["R_ba"], r["R_paa_a"], np.log10(r["F_Paa_over_F_Ha"])] for r in s["samples"] if r["detected_3sig_MIRI"]])
        for k, s in summaries.items()
    }
    info = {}
    shared = {}
    kl_2d, kl_3d = {}, {}
    for name, left, right in pairs:
        P, Q = detected[left], detected[right]
        two = s23.single_target(P[:, :2], Q[:, :2], s23.BASE[:2])
        calibration = {}
        for dex in s23.CAL_DEX:
            noise = s23.BASE.copy()
            noise[2] = np.hypot(noise[2], dex)
            calibration[f"{dex:.2f}"] = s23.single_target(P, Q, noise)
        info[name] = {"detected_counts": [len(P), len(Q)], "2D": two, "3D_calibration": calibration}
        kl_2d[name] = {"D_KL_nats": two["gaussian_KL"], "Bhattacharyya_overlap": two["gaussian_BC"]}
        kl_3d[name] = {"D_KL_nats": calibration["0.00"]["gaussian_KL"], "Bhattacharyya_overlap": calibration["0.00"]["gaussian_BC"]}
        shared[name] = s23.multiple_targets(P, Q, calibration["0.10"])
        print(f"  [KL/Shared] {name:20s}: 2D mix={two['mixture_KL']:.2f} | 3D(0.10) mix={calibration['0.10']['mixture_KL']:.2f}", flush=True)

    # 4000-trial Finite-Sample Log-Bayes-Factor Quantiles & Threshold Probabilities + Fixed-Depth S/N
    snr_fixed_depth = {}
    det_rate = {}
    for k in ("S_Cocoon_LTE", "S_Cocoon_FF", "V_Funnel_Virial", "SV_Detached_Screen"):
        rows = summaries[k]["samples"]
        fr = np.array([r["F_Paa_over_F_Ha"] for r in rows])
        det_m = fr >= s23.FLUX_LIMIT
        det_rate[k] = float(np.mean(det_m))
        snr_det = 3.0 * fr[det_m] / s23.FLUX_LIMIT
        snr_fixed_depth[k] = {
            "median_snr_all_draws_at_3sig_0p004": float(np.median(3.0 * fr / s23.FLUX_LIMIT)),
            "median_snr_detected_at_3sig_0p004": float(np.median(snr_det)),
            "q10_q90_detected_snr": np.quantile(snr_det, [0.10, 0.90]).tolist(),
        }

    nodes, w_gh = roots_hermitenorm(96)
    w_gh /= np.sqrt(2.0 * np.pi)
    cal = 0.10
    rng_bf = np.random.default_rng(20261204)
    n_mc_bf = 4000
    bf_pairs = [
        ("SLTE_vs_V", "S_Cocoon_LTE", "V_Funnel_Virial"),
        ("V_vs_SLTE", "V_Funnel_Virial", "S_Cocoon_LTE"),
        ("SV_vs_V", "SV_Detached_Screen", "V_Funnel_Virial"),
        ("V_vs_SV", "V_Funnel_Virial", "SV_Detached_Screen"),
        ("SV_vs_SLTE", "SV_Detached_Screen", "S_Cocoon_LTE"),
    ]
    decision_probs = {}
    for label, k1, k2 in bf_pairs:
        P, Q = detected[k1], detected[k2]
        idx = rng_bf.integers(len(P), size=(n_mc_bf, 5))
        obs = P[idx] + rng_bf.normal(size=(n_mc_bf, 5, 3)) * s23.BASE[None, None, :]
        obs[:, :, 2] += rng_bf.normal(size=(n_mc_bf, 1)) * cal
        lbf = s23.shared_log_evidence(obs, P, cal * nodes, w_gh) - s23.shared_log_evidence(obs, Q, cal * nodes, w_gh)
        per_n = {}
        for j, nt in enumerate(s23.TARGET_COUNTS):
            vals = lbf[:, j]
            q10, q50, q90 = np.quantile(vals, [0.10, 0.50, 0.90])
            per_n[str(nt)] = {
                "mean_KL_check": float(np.mean(vals)),
                "median": float(q50), "q10": float(q10), "q90": float(q90),
                "prob_gt_2": float(np.mean(vals > 2.0)),
                "prob_gt_5": float(np.mean(vals > 5.0)),
            }
        decision_probs[label] = {"detected_only_by_N": per_n}

    kl_ref_sv_v_5 = shared["SV_vs_V"]["by_target_count"]["5"]["mixture_shared_KL"]
    assert abs(decision_probs["SV_vs_V"]["detected_only_by_N"]["5"]["mean_KL_check"] - kl_ref_sv_v_5) < 0.25

    ff = summaries["S_Cocoon_FF"]; vir = summaries["V_Funnel_Virial"]; lte = summaries["S_Cocoon_LTE"]
    plot_stats = {
        "SNR_Hbeta": s23.SNR_HB,
        "SNR_Paa": s23.SNR_PA,
        "err_Rba_SNR12": float(s23.BASE[0]),
        "err_RPaa_SNR15": float(s23.BASE[1]),
        "sigma_log_flux_base_dex": float(s23.BASE[2]),
        "detection_flux_ratio": s23.FLUX_LIMIT,
        "plot_floor_flux_ratio": s23.PLOT_FLOOR,
        "ff_censored_percent": 100.0 * (1.0 - ff["detection_rate_deep_MIRI"]),
        "virial_R_Pab_median": vir["R_Pab_alpha_all_median_ci90"][0],
        "SV_flux_median": summaries["SV_Detached_Screen"]["F_Paa_over_F_Ha_median_ci90"][0],
        "virial_to_lte_median_flux": vir["F_Paa_over_F_Ha_median_ci90"][0] / lte["F_Paa_over_F_Ha_median_ci90"][0],
        "single_target_calibration_dex": s23.CAL_DEX,
        "shared_calibration_dex": 0.10,
        "joint_target_counts": s23.TARGET_COUNTS,
    }

    return {
        "eps_cont_hb_lower_used": eps_lo_s,
        "m1_n40_reference": {
            "sigma_w_obs_cond_dex": m1_ref["sigma_w_obs_cond_dex"],
            "sigma_w_meas_rms_dex": m1_ref["sigma_w_meas_rms_dex"],
            "sigma_w_int_pt_dex": m1_ref["sigma_w_int_pt_dex"],
            "sigma_w_int_ub95_dex": m1_ref["sigma_w_int_ub95_dex"],
        },
        "width_consistency_N40": width_consistency,
        "ensembles": summaries,
        "virial_W_Paa_sensitivity": virial_sens,
        "m3_balmer_wing_backtest": m3_backtest,
        "flux_contrast_decomposition": flux_decomp,
        "conditional_information": info,
        "shared_zero_point_information": shared,
        "two_dim_posterior_predictive_KL_SNR15": kl_2d,
        "three_dim_with_flux_KL_SNR15": kl_3d,
        "fixed_depth_snr_summary": snr_fixed_depth,
        "decision_probabilities_cal0p10": decision_probs,
        "plot_statistics": plot_stats,
    }


# ============================================================================
# 3. Export Machine-Generated Macros (`paper/numbers_paschen.tex`)
# ============================================================================
def export_paschen_macros(saha: dict, cal: dict) -> dict[str, str]:
    macros: dict[str, str] = {}

    def put(name: str, val: float | int, fmt: str) -> None:
        assert name not in macros and re.fullmatch(r"[A-Za-z]+", name), f"Invalid/duplicate macro name: {name}"
        macros[name] = format(val, fmt)

    # --- Group A: Section 4.2 Saha-LTE shell microphysics ---
    put("CalSahaNtwoDens", saha["n2_LTE_cm3"], ".0f")
    put("CalSahaNthreeDens", saha["n3_LTE_cm3"], ".0f")
    put("CalSahaNtwoColSixteen", saha["N2_LTE_cm2"] / 1.0e16, ".2f")
    put("CalSahaNthreeColSixteen", saha["N3_LTE_cm2"] / 1.0e16, ".2f")
    put("CalSahaSigThKms", saha["sigma_th_kms"], ".1f")
    put("CalSahaTauHaTwoTwenty", saha["tau_Ha0_at_220kms"], ".0f")
    put("CalSahaTauHbTwoTwenty", saha["tau_Hb0_at_220kms"], ".0f")
    put("CalSahaTauPaaTwoTwenty", saha["tau_Paa0_at_220kms"], ".0f")
    put("CalSahaTauHaThFour", saha["tau_Ha0_at_thermal"] / 1.0e4, ".1f")
    put("CalSahaVtrapThKms", saha["v_trap_thermal_kms"], ".0f")
    put("CalSahaVtrapMacroKms", saha["v_trap_220kms"], ".0f")
    put("CalSahaTauWingHaSci", saha["tau_wing_Ha_1000kms_max2p"], ".2e")
    put("CalSahaTauWingHaUnitTwo", saha["tau_wing_Ha_1000kms_max2p"] * 100.0, ".1f")
    put("CalSahaBalmerJumpTau", saha["delta_tau_bf_Balmer_3646"], ".2f")
    put("CalSahaPaschenJumpTau", saha["delta_tau_bf_Paschen_8204"], ".2f")
    put("CalSahaTauContBalmerEdge", saha["tau_cont_3645_minus"], ".2f")
    put("CalSahaTauContPaschenEdge", saha["tau_cont_8202_minus"], ".2f")
    put("CalSahaLogLcontFF", saha["log10_lamLlam_5100_ff_Rsh"], ".1f")
    put("CalSahaLogLcontLTE", saha["log10_lamLlam_5100_lte_Rsh"], ".1f")
    put("CalSahaLogLcontScaled", saha["log10_lamLlam_5100_lte_fesc_scaled"], ".1f")
    put("CalHighTeFFNeTwelve", saha["high_Te_3e4K_ff_check"]["required_n_e_cm3"] / 1.0e12, ".1f")
    put("CalHighTeFFTauHa", saha["high_Te_3e4K_ff_check"]["tau_Ha0_LTE_at_220kms"], ".0f")

    # --- Group B: Section 6.1 N=40 width consistency & M3 back-test ---
    put("CalEpsHbLoUsed", cal["eps_cont_hb_lower_used"], ".3f")
    put("CalMeasSigmaWDex", cal["m1_n40_reference"]["sigma_w_meas_rms_dex"], ".4f")
    wc = cal["width_consistency_N40"]
    for key, tag in (
        ("S_Cocoon_LTE", "SLTE"),
        ("S_Cocoon_FF", "SFF"),
        ("V_Funnel_Virial", "V"),
        ("SV_Detached_Screen", "SV"),
    ):
        put(f"CalIntSigW{tag}", wc[key]["sigma_w_intrinsic_dex"], ".3f")
        put(f"CalPredObsSigW{tag}", wc[key]["sigma_w_pred_obs_N40_med_dex"], ".3f")
        put(f"CalPredObsLo{tag}", wc[key]["sigma_w_pred_obs_N40_ci95_dex"][0], ".3f")
        put(f"CalPredObsHi{tag}", wc[key]["sigma_w_pred_obs_N40_ci95_dex"][1], ".3f")
        put(f"CalPredObsPval{tag}", wc[key]["p_two_sided_N40"], ".2f")
        put(f"CalFwhmMed{tag}", wc[key]["fwhm_sg_med_kms"], ".0f")

    int_all = [wc[k]["sigma_w_intrinsic_dex"] for k in wc]
    obs_all = [wc[k]["sigma_w_pred_obs_N40_med_dex"] for k in wc]
    p_all = [wc[k]["p_two_sided_N40"] for k in wc]
    put("CalIntSigWMinAll", min(int_all), ".3f")
    put("CalIntSigWMaxAll", max(int_all), ".3f")
    put("CalPredObsSigWMinAll", min(obs_all), ".3f")
    put("CalPredObsSigWMaxAll", max(obs_all), ".3f")
    put("CalPredObsPvalMinAll", min(p_all), ".2f")

    btA = cal["m3_balmer_wing_backtest"]["Method_A_Broad"]
    for key, tag in (
        ("S_Cocoon_LTE", "SLTE"),
        ("S_Cocoon_FF", "SFF"),
        ("V_Funnel_Virial", "V"),
        ("SV_Detached_Screen", "SV"),
    ):
        put(f"CalBacktest{tag}Pri", btA["Primary_1000kms_rho0"][key], "+.2f")
        put(f"CalBacktest{tag}Guard", btA["GuardBand_1500kms_rho0"][key], "+.2f")

    # --- Group C: Paschen ensemble medians & intervals ---
    ens = cal["ensembles"]
    put("CalSLTErpaDetMed", ens["S_Cocoon_LTE"]["R_Paa_alpha_detected_median_ci90"][0], ".3f")
    put("CalSLTErpaDetLo", ens["S_Cocoon_LTE"]["R_Paa_alpha_detected_median_ci90"][1], ".3f")
    put("CalSLTErpaDetHi", ens["S_Cocoon_LTE"]["R_Paa_alpha_detected_median_ci90"][2], ".3f")
    put("CalSLTEdetPct", 100.0 * ens["S_Cocoon_LTE"]["detection_rate_deep_MIRI"], ".0f")
    put("CalSLTErbaMed", ens["S_Cocoon_LTE"]["R_beta_alpha_median_ci90"][0], ".3f")
    put("CalSLTErpbMed", ens["S_Cocoon_LTE"]["R_Pab_alpha_all_median_ci90"][0], ".3f")
    put("CalSLTEfpahaMed", ens["S_Cocoon_LTE"]["F_Paa_over_F_Ha_median_ci90"][0], ".4f")
    put("CalSLTEfpahaDetMed", ens["S_Cocoon_LTE"]["F_Paa_over_F_Ha_detected_median_ci90"][0], ".4f")
    put("CalSLTEcbarOneRpaDetMed", ens["S_Cocoon_LTE_cbar1"]["R_Paa_alpha_detected_median_ci90"][0], ".3f")

    put("CalSFFrpaDetMed", ens["S_Cocoon_FF"]["R_Paa_alpha_detected_median_ci90"][0], ".3f")
    put("CalSFFrpaDetLo", ens["S_Cocoon_FF"]["R_Paa_alpha_detected_median_ci90"][1], ".3f")
    put("CalSFFrpaDetHi", ens["S_Cocoon_FF"]["R_Paa_alpha_detected_median_ci90"][2], ".3f")
    put("CalSFFdetCount", ens["S_Cocoon_FF"]["n_detected"], "d")
    put("CalSFFdetPct", 100.0 * ens["S_Cocoon_FF"]["detection_rate_deep_MIRI"], ".0f")
    put("CalSFFcensorPct", 100.0 * (1.0 - ens["S_Cocoon_FF"]["detection_rate_deep_MIRI"]), ".0f")
    put("CalSFFrpbMed", ens["S_Cocoon_FF"]["R_Pab_alpha_all_median_ci90"][0], ".3f")
    put("CalSFFfpahaMed", ens["S_Cocoon_FF"]["F_Paa_over_F_Ha_median_ci90"][0], ".4f")
    put("CalSFFfpahaDetMed", ens["S_Cocoon_FF"]["F_Paa_over_F_Ha_detected_median_ci90"][0], ".4f")

    put("CalVfunRpaDetMed", ens["V_Funnel_Virial"]["R_Paa_alpha_detected_median_ci90"][0], ".3f")
    put("CalVfunRpaDetLo", ens["V_Funnel_Virial"]["R_Paa_alpha_detected_median_ci90"][1], ".3f")
    put("CalVfunRpaDetHi", ens["V_Funnel_Virial"]["R_Paa_alpha_detected_median_ci90"][2], ".3f")
    put("CalVfunRbaMed", ens["V_Funnel_Virial"]["R_beta_alpha_median_ci90"][0], ".3f")
    put("CalVfunRpbMed", ens["V_Funnel_Virial"]["R_Pab_alpha_all_median_ci90"][0], ".3f")
    put("CalVfunFpahaMed", ens["V_Funnel_Virial"]["F_Paa_over_F_Ha_median_ci90"][0], ".3f")
    put("CalVplRpaDetMed", ens["V_Funnel_Powerlaw"]["R_Paa_alpha_detected_median_ci90"][0], ".3f")

    put("CalSVdetRpaDetMed", ens["SV_Detached_Screen"]["R_Paa_alpha_detected_median_ci90"][0], ".3f")
    put("CalSVdetRpaDetLo", ens["SV_Detached_Screen"]["R_Paa_alpha_detected_median_ci90"][1], ".3f")
    put("CalSVdetRpaDetHi", ens["SV_Detached_Screen"]["R_Paa_alpha_detected_median_ci90"][2], ".3f")
    put("CalSVdetRbaMed", ens["SV_Detached_Screen"]["R_beta_alpha_median_ci90"][0], ".3f")
    put("CalSVdetRpbMed", ens["SV_Detached_Screen"]["R_Pab_alpha_all_median_ci90"][0], ".3f")
    put("CalSVdetFpahaMed", ens["SV_Detached_Screen"]["F_Paa_over_F_Ha_median_ci90"][0], ".3f")
    put("CalVirialToLTEFlux", cal["plot_statistics"]["virial_to_lte_median_flux"], ".1f")

    # Flux decomposition & Virial W_Paa sensitivity
    fd = cal["flux_contrast_decomposition"]
    put("CalFluxSLTEIntMed", fd["S_LTE_intrinsic_med"], ".3f")
    put("CalFluxSLTETransMed", fd["S_LTE_transport_med"], ".3f")
    put("CalFluxSLTETransFactor", fd["S_LTE_transport_suppression_factor"], ".1f")
    put("CalFluxIntRatioVoverS", fd["V_over_S_LTE_intrinsic_ratio"], ".2f")
    put("CalFluxSVIntMed", fd["SV_intrinsic_med"], ".3f")
    put("CalFluxSVBoostFactor", fd["SV_cascade_boost_factor"], ".2f")

    vs = cal["virial_W_Paa_sensitivity"]
    for vkey, pfx in (
        ("same_n4_W_Hb", "CalVirialSameNFourRpa"),
        ("equal_W_Ha", "CalVirialEqualHaRpa"),
        ("outer_BLR_m0p30", "CalVirialOuterRpa"),
    ):
        put(f"{pfx}Med", vs[vkey]["R_Paa_obs_med_ci90"][0], ".3f")
        put(f"{pfx}Lo", vs[vkey]["R_Paa_obs_med_ci90"][1], ".3f")
        put(f"{pfx}Hi", vs[vkey]["R_Paa_obs_med_ci90"][2], ".3f")

    # --- Group D: KL / BC & Multi-target Shared/Independent ---
    pair_map = {
        "SLTEvsV": "S_LTE_vs_V",
        "SLTEcbarOnevsV": "S_LTE_cbar1_vs_V",
        "SFFvsV": "S_FF_vs_V",
        "SVvsV": "SV_vs_V",
        "SVvsSLTE": "SV_vs_S_LTE",
        "SLTEvsVpl": "S_LTE_vs_V_powerlaw",
    }
    cinfo = cal["conditional_information"]
    sinfo = cal["shared_zero_point_information"]
    for label, pair in pair_map.items():
        for tag, path in (
            ("TwoD", cinfo[pair]["2D"]),
            ("ThreeDCalZero", cinfo[pair]["3D_calibration"]["0.00"]),
            ("ThreeDCalFive", cinfo[pair]["3D_calibration"]["0.05"]),
            ("ThreeDCalTen", cinfo[pair]["3D_calibration"]["0.10"]),
            ("ThreeDCalFifteen", cinfo[pair]["3D_calibration"]["0.15"]),
        ):
            put(f"Cal{label}{tag}GaussKL", path["gaussian_KL"], ".6g")
            put(f"Cal{label}{tag}GaussBC", path["gaussian_BC"], ".6g")
            put(f"Cal{label}{tag}MixKL", path["mixture_KL"], ".6g")
            put(f"Cal{label}{tag}MixBC", path["mixture_BC"], ".6g")
        for n, word in ((1, "One"), (2, "Two"), (3, "Three"), (5, "Five")):
            row = sinfo[pair]["by_target_count"][str(n)]
            put(f"Cal{label}Targets{word}GaussShared", row["gaussian_shared_KL"], ".6g")
            put(f"Cal{label}Targets{word}GaussIndependent", row["gaussian_independent_KL"], ".6g")
            put(f"Cal{label}Targets{word}MixShared", row["mixture_shared_KL"], ".6g")
            put(f"Cal{label}Targets{word}MixIndependent", row["mixture_independent_KL"], ".6g")

    # --- Group E: Fixed-depth S/N & Finite-Sample Decision Probabilities ---
    fdep = cal["fixed_depth_snr_summary"]
    put("CalFixedDepthSNRLTE", fdep["S_Cocoon_LTE"]["median_snr_detected_at_3sig_0p004"], ".1f")
    put("CalFixedDepthSNRLTEAll", fdep["S_Cocoon_LTE"]["median_snr_all_draws_at_3sig_0p004"], ".1f")
    put("CalFixedDepthSNRFF", fdep["S_Cocoon_FF"]["median_snr_detected_at_3sig_0p004"], ".1f")
    put("CalFixedDepthSNRVAll", fdep["V_Funnel_Virial"]["median_snr_all_draws_at_3sig_0p004"], ".0f")

    dp = cal["decision_probabilities_cal0p10"]
    for pname, tag in (
        ("SLTE_vs_V", "SLTEV"),
        ("V_vs_SLTE", "VSLTE"),
        ("SV_vs_V", "SVV"),
        ("V_vs_SV", "VSV"),
        ("SV_vs_SLTE", "SVSLTE"),
    ):
        for nt, word in (("1", "One"), ("3", "Three"), ("5", "Five")):
            row = dp[pname]["detected_only_by_N"][nt]
            put(f"CalBF{tag}{word}Med", row["median"], ".1f")
            put(f"CalBF{tag}{word}PtwoPct", 100.0 * row["prob_gt_2"], ".0f")
            put(f"CalBF{tag}{word}PfivePct", 100.0 * row["prob_gt_5"], ".0f")

    lines = [
        "% Auto-generated by src/paschen_width_matched.py",
        "% Width-matched baseline conditional Paschen forecasts & Section 4.2 Saha-LTE line/edge verification",
        "% Does NOT modify frozen_rules_p3.json, numbers_core.tex, numbers_ext.tex, or numbers_mc.tex",
    ] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    content = "\n".join(lines) + "\n"
    OUT_TEX.write_text(content, encoding="utf-8")
    h = hashlib.sha256(content.encode("utf-8")).hexdigest()
    OUT_TEX.with_suffix(".tex.sha256").write_text(f"{h}  {OUT_TEX.name}\n", encoding="utf-8")
    print(f"Wrote {OUT_TEX} ({len(macros)} macros, sha256={h[:16]}...)")
    return macros


def main() -> None:
    locked = verify_all_locked_files()
    print("=== Saha-LTE Shell Microphysics + Width-Matched Paschen Calibration ===")
    saha = run_saha_shell_microphysics()
    print(
        f"[Saha 1e4K, 3e11] N2={saha['N2_LTE_cm2']:.3e} cm^-2 | "
        f"tau_Ha(220)={saha['tau_Ha0_at_220kms']:.1f}, tau_Hb(220)={saha['tau_Hb0_at_220kms']:.1f}, "
        f"tau_Paa(220)={saha['tau_Paa0_at_220kms']:.1f}, tau_Ha(th)={saha['tau_Ha0_at_thermal']:.3e} | "
        f"tau_wing(1000)={saha['tau_wing_Ha_1000kms_max2p']:.3e} | "
        f"dTau_Bal={saha['delta_tau_bf_Balmer_3646']:.3f}, dTau_Pas={saha['delta_tau_bf_Paschen_8204']:.3f} | "
        f"log10(lam*L_5100 at R_sh)={saha['log10_lamLlam_5100_ff_Rsh']:.2f}..{saha['log10_lamLlam_5100_lte_Rsh']:.2f} "
        f"(1/f_esc,Ha scaled: {saha['log10_lamLlam_5100_lte_fesc_scaled']:.2f})"
    )
    print(
        f"[High-T 3e4K FF check] n_e={saha['high_Te_3e4K_ff_check']['required_n_e_cm3']:.2e} cm^-3 -> "
        f"LTE tau_Ha(220)={saha['high_Te_3e4K_ff_check']['tau_Ha0_LTE_at_220kms']:.1f}"
    )

    cal = build_width_matched_ensembles(n_draws=300)
    for k, wc in cal["width_consistency_N40"].items():
        print(
            f"  [Width N=40] {k:20s}: FWHM_med={wc['fwhm_sg_med_kms']:.0f} km/s | "
            f"sig_int={wc['sigma_w_intrinsic_dex']:.4f} | "
            f"pred_obs_N40={wc['sigma_w_pred_obs_N40_med_dex']:.4f} "
            f"[{wc['sigma_w_pred_obs_N40_ci95_dex'][0]:.4f}, {wc['sigma_w_pred_obs_N40_ci95_dex'][1]:.4f}] | "
            f"p_two={wc['p_two_sided_N40']:.3f}"
        )
    print("  [M3 Backtest Broad]:", cal["m3_balmer_wing_backtest"]["Method_A_Broad"])

    payload = {
        "frozen_sha256_verified": EXPECTED_FROZEN_SHA256,
        "locked_hashes_verified": locked,
        "saha_shell_microphysics": saha,
        **cal,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    export_paschen_macros(saha, cal)
    # Re-verify locked files untouched after run
    verify_all_locked_files()
    print(f"ALL CALIBRATION & CLOSURE ASSERTIONS PASSED -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
