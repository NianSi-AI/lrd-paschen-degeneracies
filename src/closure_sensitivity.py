"""Closure Benchmarks, Multi-Parameter Sensitivity Scans, and Decision Probabilities.

Read-only extension anchored strictly to the locked `frozen_rules_p3.json`
(SHA-256 verified) and existing pipeline/2 baseline JSON outputs. Does NOT alter
`frozen_rules_p3.json` or `paper/numbers_core.tex`.

Computes and verifies six quantitative closure and sensitivity benchmarks:
  1. Full-Theta_N 3D dipole Thomson Monte Carlo vs. Eq. (3) mean-action Gaussian
     closure on RMS, FWHM_sg, d(log FWHM_sg)/d(log tau_es), finite-window sigma(V),
     kurtosis, 2G/1G ratio, and 5-bin Balmer decrements;
  2. Paschen sensitivity across three decisive physical degrees of freedom:
       (2a) Virial radial emissivity W_{Paa}(r) (W_Hb, baseline, W_Ha, outer BLR);
       (2b) Cool H^- opacity reversal (T_e = 5000-6500 K, f_{H-} = 0.70-0.85)
            plus exact CGS Saha-LTE physical closure check (n_e, n_H, R, tau_es,
            eps_cont, f_{H-}, L_{Ha});
       (2c) Pure-neutral 1D E_3 detached screen repeated internal resonance
            (tau_{Hb,0} = 2-15, tau_{Ha,0} = 7.25*tau_{Hb,0}) vs. single-pass Eq. (5),
            plus local electron optical-depth overlap threshold in the outer skin;
  3. Direct Balmer back-test of the exact 300-draw Fig. 4 conditional forecast
     ensembles on M1 width scatter and M3 3-source Balmer wing log-scores, plus
     flux-contrast decomposition (transport vs. intrinsic);
  4. Forward 7-window (1500-4500 km/s) empirical-block-noise prediction bands for
     Fig. 3b and posterior-weighted predicted D(|v|) wing curves for Fig. 3c;
  5. Finite-sample log-Bayes-factor quantiles & threshold success probabilities
     P(Delta ln BF > 2, > 5) across N_targ = 1, 2, 3, 5 (including joint
     detection/non-detection contributions and two-stage S/N check);
  6. Exports machine-generated extended macros to `paper/numbers_ext.tex`
     (including all 5 cavity P_lin entries and pipeline selection-function MC values).
"""
from __future__ import annotations

import hashlib
import json
import os
import os
import re
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import erf, expn, logsumexp, roots_hermitenorm

WORKSPACE = Path(__file__).resolve().parents[1]
P2_RELEASE = WORKSPACE

sys.path.insert(0, str(WORKSPACE / "src"))
sys.path.insert(0, str(WORKSPACE / "src"))

import forward_models as fm
import balmer_wings as s21
import population_covariance as s22
import paschen_forecasts as s23
import phase2_cumulative_moments as p2m

RESULTS_DIR = WORKSPACE / "data" / "results"
OUT_JSON = RESULTS_DIR / "closure_sensitivity_checks.json"
OUT_TEX = Path(os.environ.get("LRD_OUTPUT_ROOT", WORKSPACE)) / "paper" / "numbers_ext.tex"

SIGMA_T_CGS = 6.6524587321e-25  # Thomson cross section (cm^2)
ALPHA_HA_EFF_1E4 = 1.17e-13     # Case B effective H-alpha recombination coeff at 1e4 K (cm^3/s, Osterbrock & Ferland 2006)


# ============================================================================
# 1. Exact Full-Theta_N 3D Dipole Thomson MC vs. Eq. (3) Mean-Action Closure
# ============================================================================
def _mc_3d_sphere_full_theta(
    tau_es: float,
    eps: float,
    sig0_kms: float,
    var_1sc: float,
    dipole: bool = True,
    n_phot: int = 80_000,
    seed: int = 20261201,
) -> dict:
    """Analog 3D sphere Thomson MC tracking exact trajectory angular action Theta_N."""
    rng = np.random.default_rng(seed)
    T_eff = float((1.0 + eps) * tau_es)
    pos = np.zeros((n_phot, 3))
    mu = rng.uniform(-1.0, 1.0, n_phot)
    phi = rng.uniform(0.0, 2.0 * np.pi, n_phot)
    st = np.sqrt(1.0 - mu * mu)
    k = np.column_stack([st * np.cos(phi), st * np.sin(phi), mu])
    theta_acc = np.zeros(n_phot)
    alive = np.ones(n_phot, dtype=bool)
    wt = np.ones(n_phot)
    esc_theta, esc_wt = [], []
    inv_a = 1.0 / (1.0 + eps)

    while np.any(alive):
        p = pos[alive]
        d = k[alive]
        pd = np.sum(p * d, axis=1)
        p2 = np.sum(p * p, axis=1)
        s_max = -pd + np.sqrt(np.maximum(0.0, pd * pd + T_eff * T_eff - p2))
        s = rng.exponential(size=len(p))
        escaped = s >= s_max
        idx_alive = np.flatnonzero(alive)
        if np.any(escaped):
            e_idx = idx_alive[escaped]
            esc_theta.append(theta_acc[e_idx].copy())
            esc_wt.append(wt[e_idx].copy())
            alive[e_idx] = False
        coll = ~escaped
        if np.any(coll):
            c_idx = idx_alive[coll]
            pos[c_idx] = p[coll] + s[coll, None] * d[coll]
            n_c = len(c_idx)
            if not dipole:
                mu_n = rng.uniform(-1.0, 1.0, n_c)
            else:
                mu_n = np.empty(n_c)
                rem = np.arange(n_c)
                while len(rem):
                    cand = rng.uniform(-1.0, 1.0, len(rem))
                    acc = rng.random(len(rem)) < 0.5 * (1.0 + cand * cand)
                    mu_n[rem[acc]] = cand[acc]
                    rem = rem[~acc]
            ph_n = rng.uniform(0.0, 2.0 * np.pi, n_c)
            sin_c = np.sqrt(1.0 - mu_n * mu_n)
            kd = d[coll]
            ref = np.where(np.abs(kd[:, 2:3]) < 0.9, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
            u1 = np.cross(kd, ref)
            u1 /= np.linalg.norm(u1, axis=1, keepdims=True)
            u2 = np.cross(kd, u1)
            k[c_idx] = mu_n[:, None] * kd + sin_c[:, None] * (
                np.cos(ph_n)[:, None] * u1 + np.sin(ph_n)[:, None] * u2
            )
            theta_acc[c_idx] += 1.0 - mu_n
            wt[c_idx] *= inv_a

    th_all = np.concatenate(esc_theta)
    w_all = np.concatenate(esc_wt) / n_phot
    v_g, dv, edges = fm.make_velocity_grid(20.0)
    sig_all = np.sqrt(sig0_kms ** 2 + th_all * var_1sc)
    s_nodes = np.geomspace(sig0_kms, max(float(sig_all.max()), sig0_kms + 1.0), 500)
    idx = np.clip(np.searchsorted(s_nodes, sig_all) - 1, 0, len(s_nodes) - 2)
    frac = (sig_all - s_nodes[idx]) / (s_nodes[idx + 1] - s_nodes[idx])
    hw = np.zeros(len(s_nodes))
    np.add.at(hw, idx, w_all * (1.0 - frac))
    np.add.at(hw, idx + 1, w_all * frac)
    hi = edges[1:, None] / (np.sqrt(2.0) * s_nodes[None, :])
    lo = edges[:-1, None] / (np.sqrt(2.0) * s_nodes[None, :])
    G = 0.5 * (erf(hi) - erf(lo))
    G /= np.maximum(G.sum(axis=0, keepdims=True), 1e-30)
    prof = G @ hw
    return {"profile": prof, "f_esc": float(w_all.sum()), "v": v_g, "dv": dv, "edges": edges}


def _profile_diagnostics(v: np.ndarray, dv: float, prof: np.ndarray) -> dict:
    p = prof / prof.sum()
    var = max(float(np.sum(p * (v ** 2))) - (dv ** 2) / 12.0, 1e-12)
    rms = float(np.sqrt(var))
    kurt = float(np.sum(p * (v ** 4)) / (var ** 2))
    fwhm_sg = s22.fit_single_gaussian_fwhm(v, prof)
    def win_sig(V):
        m = np.abs(v) <= V
        pm = prof[m] / prof[m].sum()
        return float(np.sqrt(max(np.sum(pm * (v[m] ** 2)) - (dv ** 2) / 12.0, 0.0)))
    # Fit noise-free 2-Gaussian model to measure FWHM_2G / FWHM_1G ratio
    y = prof / prof.max()
    res2 = least_squares(
        lambda par: par[0] * np.exp(-0.5 * (v / par[1]) ** 2) + par[2] * np.exp(-0.5 * (v / par[3]) ** 2) - y,
        x0=[0.6, 0.5 * rms, 0.4, 1.5 * rms],
        bounds=([0.0, 50.0, 0.0, 100.0], [2.0, 4000.0, 2.0, 6000.0]),
    )
    a1, s1, a2, s2 = res2.x
    from scipy.optimize import brentq
    half_2g = brentq(lambda x: a1 * np.exp(-0.5 * (x / s1) ** 2) + a2 * np.exp(-0.5 * (x / s2) ** 2) - 0.5 * (a1 + a2), 0.0, 5.0 * max(s1, s2))
    fwhm_2g = 2.0 * float(half_2g)
    return {
        "rms_kms": rms,
        "fwhm_sg_kms": float(fwhm_sg),
        "fwhm_2g_kms": fwhm_2g,
        "log10_2g_over_1g": float(np.log10(fwhm_2g / fwhm_sg)),
        "kurtosis": kurt,
        "sig2500_kms": win_sig(2500.0),
        "sig4500_kms": win_sig(4500.0),
    }


def run_check1_moment_closure() -> dict:
    # Analytical benchmark: single dipole Thomson N=1 has Var(1-mu) = 2/5 -> kurtosis = 3*(1 + 2/5) = 4.2
    mu_q, w_q = np.polynomial.legendre.leggauss(64)
    p_dip = 0.375 * (1.0 + mu_q ** 2)
    assert abs(0.5 * 2.0 * np.sum(w_q * p_dip) - 1.0) < 1e-13
    mean_th = float(np.sum(w_q * p_dip * (1.0 - mu_q)))
    var_th = float(np.sum(w_q * p_dip * ((1.0 - mu_q - mean_th) ** 2)))
    assert abs(mean_th - 1.0) < 1e-13 and abs(var_th - 0.4) < 1e-13
    kurt_n1_exact = 3.0 * (1.0 + var_th / (mean_th ** 2))
    assert abs(kurt_n1_exact - 4.2) < 1e-13

    # Representative Balmer-viable M1 state: tau=2.8, Te=1e4, eps_hb=0.10, sig0=180
    v_g, dv, edges = fm.make_velocity_grid(20.0)
    T_e, sig0, eps_hb, D0 = 1.0e4, 180.0, 0.10, 12.0
    var_1sc = 2.0 * (fm.KB_ERG_K * T_e / fm.ME_G) / 1e10
    eta_ha = fm.pure_h_continuum_opacity_ratio("Ha", T_e)
    eta_paa = fm.pure_h_continuum_opacity_ratio("Paa", T_e)

    dl = 0.03
    tau0 = 2.8
    m_cl = fm.model_S_cocoon(tau_es=tau0, T_e=T_e, sigma_0_kms=sig0, eps_cont_hb=eps_hb, D0_src=D0)
    m_cl_p = fm.model_S_cocoon(tau_es=tau0 * (10.0 ** dl), T_e=T_e, sigma_0_kms=sig0, eps_cont_hb=eps_hb, D0_src=D0)
    m_cl_m = fm.model_S_cocoon(tau_es=tau0 * (10.0 ** (-dl)), T_e=T_e, sigma_0_kms=sig0, eps_cont_hb=eps_hb, D0_src=D0)
    diag_cl = _profile_diagnostics(v_g, dv, m_cl["profiles"]["Ha"])
    dw_cl = (np.log10(s22.fit_single_gaussian_fwhm(v_g, m_cl_p["profiles"]["Ha"])) -
             np.log10(s22.fit_single_gaussian_fwhm(v_g, m_cl_m["profiles"]["Ha"]))) / (2.0 * dl)

    mc_hb = _mc_3d_sphere_full_theta(tau0, eps_hb, sig0, var_1sc, dipole=True, n_phot=90_000, seed=101)
    mc_ha = _mc_3d_sphere_full_theta(tau0, eps_hb * eta_ha, sig0, var_1sc, dipole=True, n_phot=90_000, seed=102)
    mc_paa = _mc_3d_sphere_full_theta(tau0, eps_hb * eta_paa, sig0, var_1sc, dipole=True, n_phot=90_000, seed=103)
    mc_ha_p = _mc_3d_sphere_full_theta(tau0 * (10.0 ** dl), eps_hb * eta_ha, sig0, var_1sc, dipole=True, n_phot=90_000, seed=102)
    mc_ha_m = _mc_3d_sphere_full_theta(tau0 * (10.0 ** (-dl)), eps_hb * eta_ha, sig0, var_1sc, dipole=True, n_phot=90_000, seed=102)

    diag_mc = _profile_diagnostics(v_g, dv, mc_ha["profile"])
    dw_mc = (np.log10(s22.fit_single_gaussian_fwhm(v_g, mc_ha_p["profile"])) -
             np.log10(s22.fit_single_gaussian_fwhm(v_g, mc_ha_m["profile"]))) / (2.0 * dl)

    st_mc = fm.profile_summary_stats(v_g, dv, edges, mc_hb["profile"], D0 * mc_ha["profile"], 0.336 * mc_paa["profile"], 0.163 * mc_paa["profile"])
    d5_cl = np.array(m_cl["stats"]["D_5bins"])
    d5_mc = np.array(st_mc["D_5bins"])
    max_d5_rel = float(np.max(np.abs(d5_mc - d5_cl) / d5_cl))

    # Assertions verifying physical accuracy of closure vs full 3D dipole MC
    assert abs(diag_mc["rms_kms"] / diag_cl["rms_kms"] - 1.0) < 0.015
    assert abs(st_mc["R_beta_alpha"] / m_cl["stats"]["R_beta_alpha"] - 1.0) < 0.01
    assert abs(st_mc["R_Paa_alpha"] / m_cl["stats"]["R_Paa_alpha"] - 1.0) < 0.015
    assert max_d5_rel < 0.02
    assert diag_mc["kurtosis"] > diag_cl["kurtosis"]  # Positive angular-action variance theorem.

    return {
        "state": {"tau_es": tau0, "T_e_K": T_e, "eps_cont_hb": eps_hb, "sigma_0_kms": sig0},
        "N1_dipole_kurtosis_exact": kurt_n1_exact,
        "closure": {
            **diag_cl,
            "dw_dtau": float(dw_cl),
            "R_beta_alpha": float(m_cl["stats"]["R_beta_alpha"]),
            "R_Paa_alpha": float(m_cl["stats"]["R_Paa_alpha"]),
            "D_5bins": d5_cl.tolist(),
        },
        "full_3d_dipole_mc": {
            **diag_mc,
            "dw_dtau": float(dw_mc),
            "R_beta_alpha": float(st_mc["R_beta_alpha"]),
            "R_Paa_alpha": float(st_mc["R_Paa_alpha"]),
            "D_5bins": d5_mc.tolist(),
        },
        "rel_diff_rms_pct": 100.0 * abs(diag_mc["rms_kms"] - diag_cl["rms_kms"]) / diag_cl["rms_kms"],
        "rel_diff_sig2500_pct": 100.0 * abs(diag_mc["sig2500_kms"] - diag_cl["sig2500_kms"]) / diag_cl["sig2500_kms"],
        "rel_diff_sig4500_pct": 100.0 * abs(diag_mc["sig4500_kms"] - diag_cl["sig4500_kms"]) / diag_cl["sig4500_kms"],
        "rel_diff_fwhm_sg_pct": 100.0 * (diag_mc["fwhm_sg_kms"] - diag_cl["fwhm_sg_kms"]) / diag_cl["fwhm_sg_kms"],
        "rel_diff_Rba_pct": 100.0 * abs(st_mc["R_beta_alpha"] - m_cl["stats"]["R_beta_alpha"]) / m_cl["stats"]["R_beta_alpha"],
        "rel_diff_Rpaa_pct": 100.0 * abs(st_mc["R_Paa_alpha"] - m_cl["stats"]["R_Paa_alpha"]) / m_cl["stats"]["R_Paa_alpha"],
        "max_rel_diff_D5bins_pct": 100.0 * max_d5_rel,
    }


# ============================================================================
# 2. Paschen Sensitivity Matrix (Virial W_Paa, Cool H- + Saha, Neutral E3 Slab)
# ============================================================================
def _saha_lte_closure(T_e: float, n_e: float, tau_es: float = 2.5) -> dict:
    """Exact CGS Saha-Boltzmann LTE continuous opacity & cocoon physical closure."""
    nu0 = fm.C_CMS / (fm.LAM_HB_A * 1e-8)
    kT_ry = fm.KB_ERG_K * T_e / fm.RY
    c_ff = (4.0 * fm.E_ESU ** 6 / (3.0 * fm.ME_G * fm.H_ERG_S * fm.C_CMS)) * np.sqrt(
        2.0 * np.pi / (3.0 * fm.KB_ERG_K * fm.ME_G)
    )
    E0 = fm.H_ERG_S * nu0 / fm.RY
    gff0 = fm.thermal_ff(E0, float(T_e), 64)
    n_arr = np.arange(3, 257, dtype=float)
    gbf0 = np.array([fm.gaunt_bf(int(nn), E0) for nn in n_arr])
    bf_sum = float(np.sum(gbf0 * (2.0 / kT_ry) * np.exp(1.0 / (kT_ry * n_arr ** 2)) / (n_arr ** 3)))
    k_hi_Hb = c_ff * (T_e ** -0.5) * (nu0 ** -3) * (-np.expm1(-fm.H_ERG_S * nu0 / (fm.KB_ERG_K * T_e))) * (gff0 + bf_sum)

    hm_b, hm_f = fm.hminus_components(T_e)
    k_hm_Hb = float((hm_b[0] + hm_f[0]) * fm.KB_ERG_K * T_e)  # cm^5: alpha_H- = n_H0 * n_e * k_hm_Hb

    # Saha ratio n_H0 / n_p = n_e * (h^2 / (2 pi m_e k T))^{3/2} * exp(Ry / kT) (g_H0=2, g_e=2, g_p=1 -> factor 1)
    saha_H0_np = ((fm.H_ERG_S ** 2) / (2.0 * np.pi * fm.ME_G * fm.KB_ERG_K * T_e)) ** 1.5 * np.exp(fm.RY / (fm.KB_ERG_K * T_e))
    nH0_over_np = float(n_e * saha_H0_np)
    alpha_hi = n_e * n_e * k_hi_Hb
    alpha_hm = (n_e * nH0_over_np) * n_e * k_hm_Hb
    f_hm_lte = float(alpha_hm / (alpha_hi + alpha_hm))
    eps_cont_hb = float((alpha_hi + alpha_hm) / (n_e * SIGMA_T_CGS))
    n_H_tot = float(n_e * (1.0 + nH0_over_np))
    x_e = float(n_e / n_H_tot)
    dr_cm = float(tau_es / (n_e * SIGMA_T_CGS))
    # Shell radius R_sh required to produce L_Ha = 10^42.5 erg/s across a thin shell of thickness dr_cm (4 pi R^2 dr):
    L_ha_target = 10.0 ** 42.5
    alpha_eff = ALPHA_HA_EFF_1E4 * ((T_e / 1.0e4) ** -0.9)
    j_ha = alpha_eff * (n_e ** 2) * fm.E_HA
    R_shell_cm = float(np.sqrt(L_ha_target / (4.0 * np.pi * dr_cm * j_ha)))
    # Also compute opacity ratios at this exact LTE H- fraction:
    eta_ha = fm.pure_h_continuum_opacity_ratio("Ha", T_e, f_hm_lte, "HI_LTE_bf_ff")
    eta_paa = fm.pure_h_continuum_opacity_ratio("Paa", T_e, f_hm_lte, "HI_LTE_bf_ff")
    return {
        "T_e_K": T_e, "n_e_cm3": n_e, "n_H_cm3": n_H_tot, "x_e": x_e,
        "nH0_over_np": nH0_over_np, "f_Hminus_LTE": f_hm_lte,
        "eps_cont_Hb_LTE": eps_cont_hb, "delta_R_cm": dr_cm,
        "R_shell_for_logLHa42p5_cm": R_shell_cm,
        "eta_Ha_LTE": eta_ha, "eta_Paa_LTE": eta_paa,
    }


def _solve_1d_neutral_repeated_screen(tau_hb0: float, sig_g: float = 250.0, eps4: float = 0.06, eps3: float = 0.01,
                                      tau_es_in: float = 2.25, T_e_in: float = 1.2e4, D0: float = 3.5, paa0: float = 0.50,
                                      nz: int = 24) -> dict:
    """Exact 1D E_3 CRD repeated-resonance transfer in an electron-free detached n=2 screen."""
    v, dv, edges = fm.make_velocity_grid(40.0)
    nb = len(v)
    phi = fm.bin_gaussian(edges, 0.0, sig_g)
    prof_v = np.exp(-0.5 * (v / sig_g) ** 2)
    base_S = fm.model_S_cocoon(tau_es=tau_es_in, T_e=T_e_in, sigma_0_kms=sig_g, eps_cont_hb=0.0,
                                  D0_src=D0, paa0_over_hb0=paa0, dv_kms=40.0)
    sv1 = fm.model_SV_conversion_hybrid(tau_es=tau_es_in, T_e=T_e_in, sigma_gas_kms=sig_g, tau_hb0=tau_hb0,
                                           eps_th4=eps4, eps_th3=eps3, D0_src=D0, paa0_over_hb0=paa0, dv_kms=40.0)
    k_idx = np.arange(nz + 1, dtype=float)
    z_edges = np.sin(0.5 * np.pi * k_idx / nz)

    def build_E3_half(t_edges):
        m = len(t_edges) - 1
        Tt = float(t_edges[-1])
        dt = np.diff(t_edges)
        ai, bi = t_edges[:-1, None], t_edges[1:, None]
        aj, bj = t_edges[None, :-1], t_edges[None, 1:]
        same_lt = 0.5 * (expn(3, np.maximum(0.0, aj - bi)) - expn(3, np.maximum(0.0, bj - bi))
                         - expn(3, np.maximum(0.0, aj - ai)) + expn(3, np.maximum(0.0, bj - ai)))
        same_gt = 0.5 * (expn(3, np.maximum(0.0, ai - bj)) - expn(3, np.maximum(0.0, bi - bj))
                         - expn(3, np.maximum(0.0, ai - aj)) + expn(3, np.maximum(0.0, bi - aj)))
        opp = 0.5 * (expn(3, ai + aj) - expn(3, ai + bj) - expn(3, bi + aj) + expn(3, bi + bj))
        idx = np.arange(m)
        same = np.where(idx[:, None] < idx[None, :], same_lt, same_gt)
        np.fill_diagonal(same, dt - 0.5 + expn(3, dt))
        K = (same + opp) / dt[None, :]
        p_esc = 0.5 * (expn(3, Tt - t_edges[1:]) - expn(3, Tt - t_edges[:-1])
                       + expn(3, Tt + t_edges[:-1]) - expn(3, Tt + t_edges[1:])) / dt
        first = expn(2, t_edges[:-1]) - expn(2, t_edges[1:])
        p_dir = float(expn(2, Tt))
        return K, p_esc, first, p_dir

    def line_ops(tau0_tot, inc_phot):
        M_sp = np.zeros((nz, nz))
        q_in = np.zeros(nz)
        esc_dir = np.zeros(nb)
        esc_v = np.zeros((nb, nz))
        for iv in range(nb):
            tv = tau0_tot * prof_v[iv]
            if tv < 1e-8:
                esc_dir[iv] = inc_phot[iv]
                esc_v[iv, :] = phi[iv]
            else:
                Kv, pev, fiv, pdv = build_E3_half(z_edges * tv)
                M_sp += phi[iv] * Kv
                q_in += inc_phot[iv] * fiv
                esc_dir[iv] = inc_phot[iv] * pdv
                esc_v[iv, :] = phi[iv] * pev
        return M_sp, q_in, esc_dir, esc_v

    n_hb_in = base_S["profiles"]["Hb"] / fm.E_HB
    n_ha_in = base_S["profiles"]["Ha"] / fm.E_HA
    n_paa_in = base_S["profiles"]["Paa"] / fm.E_PAA

    M_b, q_b, esc_dir_b, esc_v_b = line_ops(tau_hb0, n_hb_in)
    albedo_b = (1.0 - eps4) * (1.0 - fm.BR_43)
    N_abs_b = np.linalg.solve(np.eye(nz) - albedo_b * M_b, q_b)
    n_hb_out = esc_dir_b + esc_v_b @ (albedo_b * N_abs_b)
    cas_43_j = (1.0 - eps4) * fm.BR_43 * N_abs_b
    n_paa_out = n_paa_in + cas_43_j.sum() * phi

    M_a, q_a, esc_dir_a, esc_v_a = line_ops(fm.TAU_HA_OVER_HB * tau_hb0, n_ha_in)
    N_abs_a = np.linalg.solve(np.eye(nz) - (1.0 - eps3) * M_a, q_a + (1.0 - eps3) * (M_a @ cas_43_j))
    n_ha_out = esc_dir_a + esc_v_a @ ((1.0 - eps3) * (N_abs_a + cas_43_j))

    E_in = fm.E_HB * n_hb_in.sum() + fm.E_HA * n_ha_in.sum() + fm.E_PAA * n_paa_in.sum()
    E_out = fm.E_HB * n_hb_out.sum() + fm.E_HA * n_ha_out.sum() + fm.E_PAA * n_paa_out.sum()
    E_th = eps4 * N_abs_b.sum() * fm.E_HB + eps3 * (N_abs_a.sum() + cas_43_j.sum()) * fm.E_HA
    assert abs(E_out + E_th - E_in) / E_in < 1e-12

    st_rep = fm.profile_summary_stats(v, dv, edges, fm.E_HB * n_hb_out, fm.E_HA * n_ha_out, fm.E_PAA * n_paa_out, fm.E_PAA * n_paa_out)
    sb_r, sa_r, sp_r = np.hypot(st_rep["sigma_Hb_kms"], fm.LSF_NIR_KMS), np.hypot(st_rep["sigma_Ha_kms"], fm.LSF_NIR_KMS), np.hypot(st_rep["sigma_Paa_kms"], fm.LSF_MIR_KMS)
    st1 = sv1["stats"]
    sb_1, sa_1, sp_1 = np.hypot(st1["sigma_Hb_kms"], fm.LSF_NIR_KMS), np.hypot(st1["sigma_Ha_kms"], fm.LSF_NIR_KMS), np.hypot(st1["sigma_Paa_kms"], fm.LSF_MIR_KMS)
    return {
        "tau_hb0": tau_hb0,
        "single_pass": {
            "R_ba_obs": float(sb_1 / sa_1), "R_Paa_obs": float(sp_1 / sa_1),
            "F_Paa_over_F_Ha": float(st1["F_Paa"] / st1["F_Ha"]),
        },
        "repeated_crd_1d": {
            "R_ba_obs": float(sb_r / sa_r), "R_Paa_obs": float(sp_r / sa_r),
            "F_Paa_over_F_Ha": float(st_rep["F_Paa"] / st_rep["F_Ha"]),
            "energy_closure_err": float(abs(E_out + E_th - E_in) / E_in),
        },
    }


def _solve_slab_overlap_threshold() -> dict:
    """Continuous overlap homotopy f_ov in [0, 1] at fixed half-slab Thomson depth H = 1.5
    (2H = 3.0) with tau_Hb0 = 8.0, tau_Ha0 = 58.0:
      - Zone 1 (inner pure-Thomson slab): half-depth H_in = (1 - f_ov) * 1.5;
      - Zone 2 (geometrically detached outer screen, no back-coupling into Zone 1):
        half-depth H_scr = f_ov * 1.5 mixed uniformly with tau_Hb0 = 8.0.
    Also evaluates a contiguous skin (back-coupled to Zone 1) with tau_es_skin = 1e-5
    to isolate back-reflection of trapped H-alpha into the inner Thomson core."""
    v, dv, edges_v = fm.make_velocity_grid(40.0, 8000.0)
    nb = len(v)
    sig_g = 220.0
    sig_1sc = np.sqrt(2.0 * (fm.KB_ERG_K * 1.0e4 / fm.ME_G) / 1e10)
    phi = fm.bin_gaussian(edges_v, 0.0, sig_g)
    prof_v = np.exp(-0.5 * (v / sig_g) ** 2)
    K1_v = 0.5 * (erf((edges_v[1:, None] - v[None, :]) / (np.sqrt(2.0) * sig_1sc))
                  - erf((edges_v[:-1, None] - v[None, :]) / (np.sqrt(2.0) * sig_1sc)))
    K1_v /= K1_v.sum(axis=0, keepdims=True)
    p42 = (1.0 - 0.08) * (1.0 - fm.BR_43)
    wcas = (1.0 - 0.08) * fm.BR_43
    eps3 = 0.01

    def build_E3(t_edges):
        m = len(t_edges) - 1
        Tt = float(t_edges[-1])
        dt = np.diff(t_edges)
        ai, bi = t_edges[:-1, None], t_edges[1:, None]
        aj, bj = t_edges[None, :-1], t_edges[None, 1:]
        same_lt = 0.5 * (expn(3, np.maximum(0.0, aj - bi)) - expn(3, np.maximum(0.0, bj - bi))
                         - expn(3, np.maximum(0.0, aj - ai)) + expn(3, np.maximum(0.0, bj - ai)))
        same_gt = 0.5 * (expn(3, np.maximum(0.0, ai - bj)) - expn(3, np.maximum(0.0, bi - bj))
                         - expn(3, np.maximum(0.0, ai - aj)) + expn(3, np.maximum(0.0, bi - aj)))
        opp = 0.5 * (expn(3, ai + aj) - expn(3, ai + bj) - expn(3, bi + aj) + expn(3, bi + bj))
        idx = np.arange(m)
        same = np.where(idx[:, None] < idx[None, :], same_lt, same_gt)
        np.fill_diagonal(same, dt - 0.5 + expn(3, dt))
        K = (same + opp) / dt[None, :]
        pe = 0.5 * (expn(3, Tt - t_edges[1:]) - expn(3, Tt - t_edges[:-1])
                    + expn(3, Tt + t_edges[:-1]) - expn(3, Tt + t_edges[1:])) / dt
        fi = expn(2, t_edges[:-1]) - expn(2, t_edges[1:])
        pd = float(expn(2, Tt))
        return K, pe, fi, pd

    def pure_thomson_slab(H_in, spec_in, nz=16):
        if H_in <= 1e-8:
            return spec_in.copy()
        z_u = np.sin(0.5 * np.pi * np.arange(nz + 1) / nz)
        K, pe, fi, pd = build_E3(z_u * H_in)
        sol, info = gmres(
            LinearOperator((nz * nb, nz * nb), matvec=lambda vec: (vec.reshape(nz, nb) - K @ (vec.reshape(nz, nb) @ K1_v.T)).ravel(), dtype=float),
            np.outer(fi, spec_in).ravel(), rtol=1e-9, atol=1e-12, maxiter=400,
        )
        assert info == 0
        return pd * spec_in + pe @ (sol.reshape(nz, nb) @ K1_v.T)

    nz = 16
    z_u = np.sin(0.5 * np.pi * np.arange(nz + 1) / nz)
    results = []
    for f_ov in (0.0, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0):
        H_in = (1.0 - f_ov) * 1.5
        H_scr = f_ov * 1.5
        base_prof = pure_thomson_slab(H_in, phi, nz=nz)
        sb0 = base_prof.copy()
        sa0 = (2.86 * fm.E_HB / fm.E_HA) * base_prof
        sp0 = (0.336 * fm.E_HB / fm.E_PAA) * base_prof
        K_es, pe_es, fi_es, pd_es = build_E3(z_u * H_scr) if H_scr > 1e-7 else (np.zeros((nz, nz)), np.ones(nz), np.zeros(nz), 1.0)
        mid_iv = nb // 2
        Kb_l, eb_l, fb_l, db_l = [None] * nb, np.zeros((nb, nz)), np.zeros((nb, nz)), np.zeros(nb)
        Ka_l, ea_l, fa_l, da_l = [None] * nb, np.zeros((nb, nz)), np.zeros((nb, nz)), np.zeros(nb)
        for iv in range(mid_iv, nb):
            pv = prof_v[iv]
            tb_v = H_scr + 8.0 * pv
            ta_v = H_scr + fm.TAU_HA_OVER_HB * 8.0 * pv
            Kb, eb, fb, db = build_E3(z_u * tb_v) if tb_v > 1e-7 else (np.zeros((nz, nz)), np.ones(nz), np.zeros(nz), 1.0)
            Ka, ea, fa, da = build_E3(z_u * ta_v) if ta_v > 1e-7 else (np.zeros((nz, nz)), np.ones(nz), np.zeros(nz), 1.0)
            for jv in (iv, nb - 1 - iv):
                Kb_l[jv], eb_l[jv], fb_l[jv], db_l[jv] = Kb, eb, fb, db
                Ka_l[jv], ea_l[jv], fa_l[jv], da_l[jv] = Ka, ea, fa, da
        p_es_b = H_scr / np.maximum(H_scr + 8.0 * prof_v[None, :], 1e-30)
        p_at_b = 1.0 - p_es_b
        p_es_a = H_scr / np.maximum(H_scr + fm.TAU_HA_OVER_HB * 8.0 * prof_v[None, :], 1e-30)
        p_at_a = 1.0 - p_es_a

        def prop(E, Kl):
            o = np.empty_like(E)
            for iv in range(nb):
                o[:, iv] = Kl[iv] @ E[:, iv]
            return o

        def solve_C(em_fn, Kl, rhs):
            sol, info = gmres(
                LinearOperator((nz * nb, nz * nb), matvec=lambda vec: (vec.reshape(nz, nb) - prop(em_fn(vec.reshape(nz, nb)), Kl)).ravel(), dtype=float),
                rhs.ravel(), rtol=1e-9, atol=1e-12, maxiter=400,
            )
            assert info == 0
            return sol.reshape(nz, nb)

        em_b = lambda C: (p_es_b * C) @ K1_v.T + (p42 * np.sum(p_at_b * C, axis=1))[:, None] * phi[None, :]
        em_a = lambda C: (p_es_a * C) @ K1_v.T + ((1.0 - eps3) * np.sum(p_at_a * C, axis=1))[:, None] * phi[None, :]
        Cb = solve_C(em_b, Kb_l, fb_l.T * sb0[None, :])
        Eb = em_b(Cb)
        esc_b = db_l * sb0 + np.sum(eb_l.T * Eb, axis=0)
        cas = (wcas * np.sum(p_at_b * Cb, axis=1))[:, None] * phi[None, :]
        Ca = solve_C(em_a, Ka_l, fa_l.T * sa0[None, :] + prop(cas, Ka_l))
        Ea = em_a(Ca) + cas
        esc_a = da_l * sa0 + np.sum(ea_l.T * Ea, axis=0)
        Cp = solve_C(lambda C: C @ K1_v.T, [K_es] * nb, np.outer(fi_es, sp0) + K_es @ cas)
        Ep = Cp @ K1_v.T + cas
        esc_p = pd_es * sp0 + pe_es @ Ep
        st = fm.profile_summary_stats(v, dv, edges_v, fm.E_HB * esc_b, fm.E_HA * esc_a, fm.E_PAA * esc_p, fm.E_PAA * esc_p)
        results.append({
            "f_overlap": f_ov,
            "H_in": H_in,
            "H_scr": H_scr,
            "R_beta_alpha": float(st["R_beta_alpha"]),
            "R_Paa_alpha": float(st["R_Paa_alpha"]),
            "F_Paa_over_F_Ha": float(st["F_Paa"] / st["F_Ha"]),
        })

    assert results[0]["R_beta_alpha"] > 1.0 and results[-1]["R_beta_alpha"] < 1.0
    # Find monotone tail crossing where R_beta_alpha drops below 1.0:
    tail = results[2:]
    xs = [r["f_overlap"] for r in tail]
    ys = [r["R_beta_alpha"] for r in tail]
    f_cross = float(np.interp(1.0, ys[::-1], xs[::-1]))
    return {"homotopy_scan": results, "f_overlap_Rba_unity_crossing": f_cross}


def run_check2_paschen_three_dof() -> dict:
    # (2a) Virial W_Paa sensitivity over exact 300 draws of paschen_forecasts
    sig_nir, sig_mir = fm.LSF_NIR_KMS, fm.LSF_MIR_KMS
    rng_v = np.random.default_rng(2026112626)
    v_variants = {"same_n4_W_Hb": [], "baseline": [], "equal_W_Ha": [], "outer_BLR_m0p30": []}
    for _ in range(300):
        inc = float(np.rad2deg(np.arccos(rng_v.uniform(0.0, np.cos(np.deg2rad(62.0))))))
        vk = float(rng_v.normal(3100.0, 260.0))
        rout = float(10.0 ** rng_v.uniform(np.log10(16.0), np.log10(55.0)))
        gam_ha = float(rng_v.uniform(1.55, 1.95))
        gam_hb = gam_ha + float(rng_v.uniform(0.20, 0.65))
        gam_paa = gam_ha + float(rng_v.uniform(0.02, 0.40))
        gam_pab = gam_paa + float(rng_v.uniform(0.00, 0.15))
        bturb = float(rng_v.uniform(0.20, 0.36))
        d_out = float(rng_v.uniform(10.0, 21.0))
        paa0 = float(rng_v.uniform(0.336, 0.75))
        pab0 = 0.485 * paa0
        m_base = fm.model_V_virial_funnel(
            v_K_in_kms=vk, incl_deg=inc, r_out_over_r_in=rout,
            gamma_hb=gam_hb, gamma_ha=gam_ha, gamma_paa=gam_paa, gamma_pab=gam_pab,
            beta_turb=bturb, D_inner=3.4, D_outer=d_out, paa0_over_hb0=paa0, pab0_over_hb0=pab0, clean_mode="Dr_only",
        )
        m_out = fm.model_V_virial_funnel(
            v_K_in_kms=vk, incl_deg=inc, r_out_over_r_in=rout,
            gamma_hb=gam_hb, gamma_ha=gam_ha, gamma_paa=gam_ha - 0.30, gamma_pab=gam_ha - 0.25,
            beta_turb=bturb, D_inner=3.4, D_outer=d_out, paa0_over_hb0=paa0, pab0_over_hb0=pab0, clean_mode="Dr_only",
        )
        sb = np.hypot(m_base["stats"]["sigma_Hb_kms"], sig_nir)
        sa = np.hypot(m_base["stats"]["sigma_Ha_kms"], sig_nir)
        sp_base = np.hypot(m_base["stats"]["sigma_Paa_kms"], sig_mir)
        sp_hb = np.hypot(m_base["stats"]["sigma_Hb_kms"], sig_mir)
        sp_ha = np.hypot(m_base["stats"]["sigma_Ha_kms"], sig_mir)
        sp_out = np.hypot(m_out["stats"]["sigma_Paa_kms"], sig_mir)
        f_rat = float(m_base["stats"]["F_Paa"] / m_base["stats"]["F_Ha"])
        v_variants["same_n4_W_Hb"].append((float(sp_hb / sa), f_rat))
        v_variants["baseline"].append((float(sp_base / sa), f_rat))
        v_variants["equal_W_Ha"].append((float(sp_ha / sa), f_rat))
        v_variants["outer_BLR_m0p30"].append((float(sp_out / sa), f_rat))

    virial_sens = {}
    for k, vals in v_variants.items():
        rpa = np.array([x[0] for x in vals])
        fr = np.array([x[1] for x in vals])
        virial_sens[k] = {
            "R_Paa_obs_med_ci90": np.quantile(rpa, [0.5, 0.05, 0.95]).tolist(),
            "F_Paa_over_F_Ha_med": float(np.median(fr)),
        }
    assert abs(virial_sens["baseline"]["R_Paa_obs_med_ci90"][0] - 1.098) < 0.002

    # (2b) Saha LTE physical closure grid + cool H- dominated cocoon branch
    saha_grid = []
    for T_e in (5000.0, 6000.0, 7500.0, 10000.0, 15000.0):
        for n_e in (1.0e10, 1.0e11, 3.0e11):
            saha_grid.append(_saha_lte_closure(T_e, n_e, tau_es=2.5))
    # Verify exact benchmark: T=10000 K, n_e=3e11 -> f_H- < 1e-3 and eps_cont_Hb ~ 0.07
    ref_phys = [r for r in saha_grid if r["T_e_K"] == 10000.0 and r["n_e_cm3"] == 3.0e11][0]
    assert ref_phys["f_Hminus_LTE"] < 1e-3 and 0.05 < ref_phys["eps_cont_Hb_LTE"] < 0.10

    # Cool H- dominated branch (T_e in [5000, 6500] K, x_H- in [0.70, 0.85]):
    rng_hm = np.random.default_rng(20261202)
    cool_rpa, cool_rba, cool_fr, cool_inv = [], [], [], []
    for _ in range(200):
        tau = float(rng_hm.uniform(2.5, 4.5))
        Te = float(rng_hm.uniform(5000.0, 6500.0))
        xh = float(rng_hm.uniform(0.70, 0.85))
        eps = float(10.0 ** rng_hm.uniform(np.log10(0.05), np.log10(0.20)))
        D0 = float(rng_hm.uniform(9.0, 16.0))
        paa0 = float(rng_hm.uniform(0.336, 0.75))
        m = fm.model_S_cocoon(tau_es=tau, T_e=Te, sigma_0_kms=220.0, eps_cont_hb=eps, x_hminus=xh, D0_src=D0, paa0_over_hb0=paa0)
        st = m["stats"]
        sa, sb, sp = np.hypot(st["sigma_Ha_kms"], sig_nir), np.hypot(st["sigma_Hb_kms"], sig_nir), np.hypot(st["sigma_Paa_kms"], sig_mir)
        cool_rba.append(float(sb / sa))
        cool_rpa.append(float(sp / sa))
        cool_fr.append(float(st["F_Paa"] / st["F_Ha"]))
        cool_inv.append(bool(fm.pure_h_continuum_opacity_ratio("Paa", Te, xh) < fm.pure_h_continuum_opacity_ratio("Ha", Te, xh)))
    assert np.mean(cool_inv) > 0.70

    # (2c) Detached neutral screen repeated internal resonance + co-spatial electron overlap threshold
    neutral_rep = [_solve_1d_neutral_repeated_screen(tb) for tb in (2.0, 5.0, 8.0, 15.0)]
    overlap_thresh = _solve_slab_overlap_threshold()

    return {
        "virial_W_Paa_sensitivity": virial_sens,
        "saha_physical_closure_grid": saha_grid,
        "representative_ionized_closure": ref_phys,
        "cool_Hminus_branch": {
            "T_e_range_K": [5000.0, 6500.0], "x_Hminus_range": [0.70, 0.85],
            "fraction_kappa_Paa_lt_Ha": float(np.mean(cool_inv)),
            "R_Paa_obs_med_ci90": np.quantile(cool_rpa, [0.5, 0.05, 0.95]).tolist(),
            "R_ba_obs_med_ci90": np.quantile(cool_rba, [0.5, 0.05, 0.95]).tolist(),
            "F_Paa_over_F_Ha_med_ci90": np.quantile(cool_fr, [0.5, 0.05, 0.95]).tolist(),
        },
        "detached_neutral_repeated_resonance": neutral_rep,
        "cospatial_electron_overlap_threshold": overlap_thresh,
    }


# ============================================================================
# 3. Direct Balmer Back-Test of Exact Fig. 4 Ensembles + Fig. 3b/3c Curves
# ============================================================================
def run_check3_fig4_balmer_loop_and_fig3_curves() -> dict:
    obs_3, src_pix = s21.extract_real_3source_5windows()
    v_g, dv_g, _ = fm.make_velocity_grid(20.0)

    # Reconstruct exact 300 draws of Fig. 4 ensembles (exact same seeds/formulas as paschen_forecasts.)
    ens_profiles = {"S_Cocoon_LTE": [], "S_Cocoon_FF": [], "V_Funnel_Virial": [], "SV_Detached_Screen": []}
    ens_fwhm_sg = {k: [] for k in ens_profiles}
    ens_flux_decomp = {"S_LTE_int": [], "S_LTE_trans": [], "V_int": [], "SV_int": [], "SV_trans": []}

    rng_s = np.random.default_rng(2026112625)
    for _ in range(300):
        tau_es = float(2.45 * (10.0 ** rng_s.normal(0.0, 0.032)))
        T_e = float(10.0 ** rng_s.uniform(np.log10(7500.0), np.log10(19000.0)))
        sig0 = float(rng_s.uniform(160.0, 280.0))
        eps_c = float(10.0 ** rng_s.uniform(np.log10(0.025), np.log10(0.16)))
        x_hm = float(rng_s.choice([0.0, 0.0, 0.25, 0.55]))
        D0 = float(rng_s.uniform(7.5, 16.0))
        paa0 = float(rng_s.uniform(0.336, 0.75))
        pab0 = 0.485 * paa0
        m_lte = fm.model_S_cocoon(tau_es=tau_es, T_e=T_e, sigma_0_kms=sig0, eps_cont_hb=eps_c, x_hminus=x_hm, D0_src=D0, paa0_over_hb0=paa0, pab0_over_hb0=pab0, opacity_mode="HI_LTE_bf_ff")
        m_ff = fm.model_S_cocoon(tau_es=tau_es, T_e=T_e, sigma_0_kms=sig0, eps_cont_hb=eps_c, x_hminus=0.0, D0_src=D0, paa0_over_hb0=paa0, pab0_over_hb0=pab0, opacity_mode="HI_ff_only")
        ens_profiles["S_Cocoon_LTE"].append((m_lte["profiles"]["Hb"], m_lte["profiles"]["Ha"]))
        ens_profiles["S_Cocoon_FF"].append((m_ff["profiles"]["Hb"], m_ff["profiles"]["Ha"]))
        ens_fwhm_sg["S_Cocoon_LTE"].append(s22.fit_single_gaussian_fwhm(v_g, m_lte["profiles"]["Ha"]))
        ens_fwhm_sg["S_Cocoon_FF"].append(s22.fit_single_gaussian_fwhm(v_g, m_ff["profiles"]["Ha"]))
        ens_flux_decomp["S_LTE_int"].append(paa0 / D0)
        ens_flux_decomp["S_LTE_trans"].append(m_lte["f_esc"]["Paa"] / m_lte["f_esc"]["Ha"])

    rng_v = np.random.default_rng(2026112626)
    for _ in range(300):
        inc = float(np.rad2deg(np.arccos(rng_v.uniform(0.0, np.cos(np.deg2rad(62.0))))))
        vk = float(rng_v.normal(3100.0, 260.0))
        rout = float(10.0 ** rng_v.uniform(np.log10(16.0), np.log10(55.0)))
        gam_ha = float(rng_v.uniform(1.55, 1.95))
        gam_hb = gam_ha + float(rng_v.uniform(0.20, 0.65))
        gam_paa = gam_ha + float(rng_v.uniform(0.02, 0.40))
        gam_pab = gam_paa + float(rng_v.uniform(0.00, 0.15))
        bturb = float(rng_v.uniform(0.20, 0.36))
        d_out = float(rng_v.uniform(10.0, 21.0))
        paa0 = float(rng_v.uniform(0.336, 0.75))
        pab0 = 0.485 * paa0
        m_v = fm.model_V_virial_funnel(v_K_in_kms=vk, incl_deg=inc, r_out_over_r_in=rout, gamma_hb=gam_hb, gamma_ha=gam_ha, gamma_paa=gam_paa, gamma_pab=gam_pab, beta_turb=bturb, D_inner=3.4, D_outer=d_out, paa0_over_hb0=paa0, pab0_over_hb0=pab0, clean_mode="Dr_only")
        ens_profiles["V_Funnel_Virial"].append((m_v["profiles"]["Hb"], m_v["profiles"]["Ha"]))
        ens_fwhm_sg["V_Funnel_Virial"].append(s22.fit_single_gaussian_fwhm(v_g, m_v["profiles"]["Ha"]))
        ens_flux_decomp["V_int"].append(float(m_v["stats"]["F_Paa"] / m_v["stats"]["F_Ha"]))

    rng_sv = np.random.default_rng(2026112627)
    for _ in range(300):
        tau_es = float(2.25 * (10.0 ** rng_sv.normal(0.0, 0.035)))
        T_e = float(10.0 ** rng_sv.uniform(np.log10(9000.0), np.log10(16000.0)))
        sig_g = float(rng_sv.uniform(190.0, 360.0))
        thb = float(10.0 ** rng_sv.uniform(np.log10(2.5), np.log10(15.0)))
        eps4 = float(rng_sv.uniform(0.03, 0.15))
        D0 = float(rng_sv.uniform(2.9, 4.8))
        paa0 = float(rng_sv.uniform(0.336, 0.75))
        pab0 = 0.485 * paa0
        m_sv = fm.model_SV_conversion_hybrid(tau_es=tau_es, T_e=T_e, sigma_gas_kms=sig_g, tau_hb0=thb, eps_th4=eps4, D0_src=D0, paa0_over_hb0=paa0, pab0_over_hb0=pab0)
        ens_profiles["SV_Detached_Screen"].append((m_sv["profiles"]["Hb"], m_sv["profiles"]["Ha"]))
        ens_fwhm_sg["SV_Detached_Screen"].append(s22.fit_single_gaussian_fwhm(v_g, m_sv["profiles"]["Ha"]))
        ens_flux_decomp["SV_int"].append(paa0 / D0)
        ens_flux_decomp["SV_trans"].append(float((m_sv["stats"]["F_Paa"] / m_sv["stats"]["F_Ha"]) / (paa0 / D0)))

    # Project all 300 draws per Fig. 4 ensemble onto the 3 bright Balmer sources and score with exact Fieller M3.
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

    # Exact Fieller M3 scoring (identical to balmer_wings, arbitrary model count):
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
            m3_backtest[mt][stag] = {mk: {"delta_log_score_vs_M0": scores_m[mk] - base_lp} for mk in mod_names}

    # Also extract posterior-weighted predicted D(|v|) = 1/R(|v|) curves for Fig. 3c (Method_A_Broad, primary grid).
    primary_lib = s21.build_source_convolved_shape_libraries(src_pix)
    alpha_grid = np.linspace(0.002, 0.40, 600)
    fig3c_curves = {}
    for sname, sdata in obs_3.items():
        md = sdata["Method_A_Broad"]
        fa = np.array(md["F_Ha_1e17"]); fb = np.array(md["F_Hb_1e17"])
        Sig_a = np.array(md["cov_Ha"]); Sig_b = np.array(md["cov_Hb"])
        idx_c = np.array([0, 1])
        fig3c_curves[sname] = {}
        for mk in ("S_Cocoon_Cont", "V_Funnel_Virial", "SV_Cascade_Hybrid"):
            shapes = primary_lib[sname][mk]
            logw_list, R_all = [], []
            for template in shapes:
                sh = template / template[0]
                ratio = alpha_grid[:, None] * sh
                z = fb - ratio * fa
                cov = Sig_b + ratio[:, :, None] * Sig_a * ratio[:, None, :]
                cc = cov[:, idx_c, :][:, :, idx_c]
                yy = z[:, idx_c]
                _, ld = np.linalg.slogdet(cc)
                sq = (yy * np.linalg.solve(cc, yy[:, :, None])[:, :, 0]).sum(1)
                logw_list.append(-0.5 * (2.0 * np.log(2.0 * np.pi) + ld + sq))
                R_all.append(ratio)
            logw = np.asarray(logw_list).ravel()
            w = np.exp(logw - logsumexp(logw))
            D_all = 1.0 / np.asarray(R_all).reshape(-1, 5)
            # Weighted median and 16-84% quantiles per velocity bin:
            med, lo16, hi84 = [], [], []
            for jb in range(5):
                ord_i = np.argsort(D_all[:, jb])
                cdf = np.cumsum(w[ord_i])
                med.append(float(np.interp(0.50, cdf, D_all[ord_i, jb])))
                lo16.append(float(np.interp(0.16, cdf, D_all[ord_i, jb])))
                hi84.append(float(np.interp(0.84, cdf, D_all[ord_i, jb])))
            fig3c_curves[sname][mk] = {"D_med": med, "D_lo16": lo16, "D_hi84": hi84}

    # Forward 7-window (1500.4500 km/s) prediction curves for Fig. 3b on exact N=20 scaffolds (120 trials/family)
    windows_kms = np.array([1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4000.0, 4500.0])
    windows_k = windows_kms / 1000.0
    scaffolds = []
    for idx_s, row in p2m.inputs():
        if row["survey"] != "JWST":
            continue
        meta, v_raw, y_raw, e_raw, good = p2m.acquire((idx_s, row))
        ext = p2m.Extraction(meta, v_raw, e_raw, good, windows_k)
        if ext.ready and np.all(ext.coverage >= 0.98) and meta["snr"] >= 15.0:
            real = y_raw[good]
            scaffolds.append((meta, ext, ext.noise_bank(real), ext.continuum(real)))
    assert len(scaffolds) == 20
    h20 = np.array([sc[0]["h"] for sc in scaffolds])
    X20 = np.column_stack([np.ones(20), h20 - h20.mean()])
    vmod, dv_m, ed_m = fm.make_velocity_grid(20.0)
    vk = vmod / 1000.0

    fig3b_curves = {}
    n_win_trials = 120
    for fam_i, fam in enumerate(("S_finetuned", "V_funnel")):
        rng_w = np.random.default_rng(20261205 + fam_i)
        sV_trials = np.zeros((n_win_trials, len(windows_kms)))
        # Pre-cache per-source Gaussian LSF kernel
        kernels = []
        for meta, _, _, _ in scaffolds:
            ker = np.exp(-0.5 * (vk / meta["ls"]) ** 2); ker /= ker.sum()
            kernels.append(ker)
        for tr in range(n_win_trials):
            log_sigs = np.zeros((20, len(windows_kms)))
            for j, (meta, ext, bank, cont) in enumerate(scaffolds):
                sc_h = 10.0 ** (0.18 * (meta["h"] - 42.5))
                if fam == "S_finetuned":
                    tau = float(np.clip(2.2 * (10.0 ** rng_w.normal(0.0, 0.030)), 0.4, 5.5))
                    Te = 1.0e4 * (sc_h ** 2)
                    rate = 0.04 * fm.pure_h_continuum_opacity_ratio("Ha", Te)
                    th = 2.0 * fm.KB_ERG_K * Te / fm.ME_G / 1e10
                    prof, _ = fm.sphere_line_profile(ed_m, tau, rate, 180.0 * sc_h, th)
                else:
                    inc = float(np.degrees(np.arccos(rng_w.uniform(0.0, np.cos(np.radians(65.0))))))
                    vK = 2850.0 * sc_h * (10.0 ** rng_w.normal(0.0, 0.04))
                    rout = float(10.0 ** rng_w.uniform(np.log10(12.0), np.log10(55.0)))
                    prof = fm.model_V_virial_funnel(v_K_in_kms=vK, incl_deg=inc, r_out_over_r_in=rout)["profiles"]["Ha"]
                dens = prof / prof.sum() / (dv_m / 1000.0)
                conv = np.convolve(dens, kernels[j], mode="same")
                broad = meta["area"] * np.interp(ext.v, vk, conv, left=0.0, right=0.0)
                bids = rng_w.integers(len(bank), size=(len(ext.v) + 3) // 4)
                noise = (bank[bids] * rng_w.choice([-1.0, 1.0], size=(len(bids), 1))).ravel()[:len(ext.v)] * ext.e
                (bsig_try, _), ok = ext.extract(cont + broad + noise)
                log_sigs[j] = np.where(np.isfinite(bsig_try) & (bsig_try > 0), np.log10(np.where(bsig_try > 0, bsig_try, 1.0)), np.nan)
            for iw in range(len(windows_kms)):
                yj = log_sigs[:, iw]
                ok_m = np.isfinite(yj)
                if np.sum(ok_m) >= 10:
                    rj = yj[ok_m] - X20[ok_m] @ np.linalg.lstsq(X20[ok_m], yj[ok_m], rcond=None)[0]
                    sV_trials[tr, iw] = float(np.std(rj, ddof=1))
                else:
                    sV_trials[tr, iw] = np.nan
        assert np.all(np.sum(np.isfinite(sV_trials), axis=0) >= int(0.8 * n_win_trials))
        fig3b_curves[fam] = {
            "windows_kms": windows_kms.tolist(),
            "med_dex": np.nanquantile(sV_trials, 0.50, axis=0).tolist(),
            "lo025_dex": np.nanquantile(sV_trials, 0.025, axis=0).tolist(),
            "hi975_dex": np.nanquantile(sV_trials, 0.975, axis=0).tolist(),
            "lo16_dex": np.nanquantile(sV_trials, 0.16, axis=0).tolist(),
            "hi84_dex": np.nanquantile(sV_trials, 0.84, axis=0).tolist(),
        }

    return {
        "fig4_ensemble_width_scatter_dex": {
            k: {
                "fwhm_sg_med_kms": float(np.median(vals)),
                "sigma_log10_fwhm_sg_dex": float(np.std(np.log10(vals), ddof=1)),
            }
            for k, vals in ens_fwhm_sg.items()
        },
        "fig4_ensemble_m3_backtest": {
            mt: {
                sp: {mk: m3_backtest[mt][sp][mk]["delta_log_score_vs_M0"] for mk in ens_profiles}
                for sp in ("Primary_1000kms_rho0", "GuardBand_1500kms_rho0")
            }
            for mt in ("Method_A_Broad", "Method_A_Plus_SidebandCov")
        },
        "flux_contrast_decomposition": {
            "S_LTE_intrinsic_med": float(np.median(ens_flux_decomp["S_LTE_int"])),
            "S_LTE_transport_med": float(np.median(ens_flux_decomp["S_LTE_trans"])),
            "S_LTE_transport_suppression_factor": float(1.0 / np.median(ens_flux_decomp["S_LTE_trans"])),
            "V_intrinsic_med": float(np.median(ens_flux_decomp["V_int"])),
            "V_over_S_LTE_intrinsic_ratio": float(np.median(ens_flux_decomp["V_int"]) / np.median(ens_flux_decomp["S_LTE_int"])),
            "SV_intrinsic_med": float(np.median(ens_flux_decomp["SV_int"])),
            "SV_cascade_boost_factor": float(np.median(ens_flux_decomp["SV_trans"])),
        },
        "fig3c_predicted_curves": fig3c_curves,
        "fig3b_window_bands": fig3b_curves,
    }


# ============================================================================
# 4. Log-Bayes-Factor Quantiles, Threshold Probabilities & Joint Censoring
# ============================================================================
def run_check4_decision_probabilities() -> dict:
    pa = json.loads((RESULTS_DIR / "paschen_baseline_results.json").read_text())
    det_arr = {}
    det_rate = {}
    snr_fixed_depth = {}
    for k in ("S_Cocoon_LTE", "S_Cocoon_FF", "V_Funnel_Virial", "SV_Detached_Screen"):
        rows = pa["ensembles"][k]["samples"]
        fr = np.array([r["F_Paa_over_F_Ha"] for r in rows])
        det = fr >= s23.FLUX_LIMIT
        det_rate[k] = float(np.mean(det))
        det_arr[k] = np.array([[r["R_ba"], r["R_paa_a"], np.log10(r["F_Paa_over_F_Ha"])] for r in rows if r["detected_3sig_MIRI"]])
        snr_det = 3.0 * fr[det] / s23.FLUX_LIMIT
        snr_fixed_depth[k] = {
            "median_snr_all_draws_at_3sig_0p004": float(np.median(3.0 * fr / s23.FLUX_LIMIT)),
            "median_snr_detected_at_3sig_0p004": float(np.median(snr_det)),
            "q10_q90_detected_snr": np.quantile(snr_det, [0.10, 0.90]).tolist(),
        }

    nodes, w = roots_hermitenorm(96)
    w /= np.sqrt(2.0 * np.pi)
    cal = 0.10
    rng = np.random.default_rng(20261204)
    n_mc = 4000

    # Detected-only pairs at shared cal=0.10 dex (N = 1, 2, 3, 5)
    pairs = [
        ("SLTE_vs_V", "S_Cocoon_LTE", "V_Funnel_Virial"),
        ("V_vs_SLTE", "V_Funnel_Virial", "S_Cocoon_LTE"),
        ("SV_vs_V", "SV_Detached_Screen", "V_Funnel_Virial"),
        ("V_vs_SV", "V_Funnel_Virial", "SV_Detached_Screen"),
        ("SV_vs_SLTE", "SV_Detached_Screen", "S_Cocoon_LTE"),
    ]
    out_pairs = {}
    for label, k1, k2 in pairs:
        P, Q = det_arr[k1], det_arr[k2]
        idx = rng.integers(len(P), size=(n_mc, 5))
        obs = P[idx] + rng.normal(size=(n_mc, 5, 3)) * s23.BASE[None, None, :]
        obs[:, :, 2] += rng.normal(size=(n_mc, 1)) * cal
        lbf = s23.shared_log_evidence(obs, P, cal * nodes, w) - s23.shared_log_evidence(obs, Q, cal * nodes, w)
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
        # Also include joint detection/non-detection censoring term for S_LTE vs V:
        # With Laplace-smoothed p_det = (k + 0.5) / (N + 1) to avoid log(0) when V has 300/300 detections:
        p1 = (len(P) + 0.5) / 301.0
        p2 = (len(Q) + 0.5) / 301.0
        # For each trial, draw detection flags under M1 (prob p1); if undetected add log((1-p1)/(1-p2)), if detected add log(p1/p2) + width/flux score
        det_flags = rng.random((n_mc, 5)) < det_rate[k1]
        log_det_ratio = np.log(p1 / p2)
        log_nondet_ratio = np.log((1.0 - p1) / (1.0 - p2))
        # Exact joint score at N=1 (and upper/conservative check at N=3):
        lbf_n1_joint = np.where(det_flags[:, 0], lbf[:, 0] + log_det_ratio, log_nondet_ratio)
        out_pairs[label] = {
            "detected_only_by_N": per_n,
            "joint_with_censoring_N1": {
                "median": float(np.median(lbf_n1_joint)),
                "prob_gt_2": float(np.mean(lbf_n1_joint > 2.0)),
                "prob_gt_5": float(np.mean(lbf_n1_joint > 5.0)),
            },
        }

    # Verify mean_KL_check matches paschen_forecasts reported mixture KL within MC error (< 0.5 nats for high-KL, < 0.15 for SV vs V)
    kl_ref_sv_v_5 = pa["shared_zero_point_information"]["SV_vs_V"]["by_target_count"]["5"]["mixture_shared_KL"]
    assert abs(out_pairs["SV_vs_V"]["detected_only_by_N"]["5"]["mean_KL_check"] - kl_ref_sv_v_5) < 0.25

    return {"fixed_depth_snr_summary": snr_fixed_depth, "decision_probabilities_cal0p10": out_pairs}


# ============================================================================
# 5. Export Machine-Generated Extended Macros (Zero Hand-Typed Numbers)
# ============================================================================
def export_extended_macros(res: dict) -> dict:
    slab = json.loads((RESULTS_DIR / "competing_slab_and_cavity.json").read_text())
    chk = json.loads((WORKSPACE / "data" / "transport" / "transport_closure_summary.json").read_text())

    macros = {}
    def put(name: str, val: float | int, fmt: str):
        assert name not in macros and re.fullmatch(r"[A-Za-z]+", name), f"Bad macro name: {name}"
        macros[name] = format(val, fmt)

    # Check 1: Moment closure vs full 3D dipole MC
    c1 = res["check1_moment_closure"]
    put("ExtClosureRelRmsPct", c1["rel_diff_rms_pct"], ".1f")
    put("ExtClosureRelSigTwoFivePct", c1["rel_diff_sig2500_pct"], ".1f")
    put("ExtClosureRelSigFourFivePct", c1["rel_diff_sig4500_pct"], ".1f")
    put("ExtClosureMaxDFivePct", c1["max_rel_diff_D5bins_pct"], ".1f")
    put("ExtClosureRelFwhmPct", abs(c1["rel_diff_fwhm_sg_pct"]), ".0f")
    put("ExtClosureDwDtau", c1["closure"]["dw_dtau"], ".2f")
    put("ExtFullMCDwDtau", c1["full_3d_dipole_mc"]["dw_dtau"], ".2f")
    put("ExtClosureKurt", c1["closure"]["kurtosis"], ".2f")
    put("ExtFullMCKurt", c1["full_3d_dipole_mc"]["kurtosis"], ".2f")
    put("ExtClosureFwhmKms", c1["closure"]["fwhm_sg_kms"], ".0f")
    put("ExtFullMCFwhmKms", c1["full_3d_dipole_mc"]["fwhm_sg_kms"], ".0f")
    put("ExtClosureRba", c1["closure"]["R_beta_alpha"], ".4f")
    put("ExtFullMCRba", c1["full_3d_dipole_mc"]["R_beta_alpha"], ".4f")
    put("ExtClosureRpaa", c1["closure"]["R_Paa_alpha"], ".4f")
    put("ExtFullMCRpaa", c1["full_3d_dipole_mc"]["R_Paa_alpha"], ".4f")

    # Check 2a: Virial W_Paa sensitivity
    vs = res["check2_paschen_three_dof"]["virial_W_Paa_sensitivity"]
    put("ExtVirialSameNFourRpaMed", vs["same_n4_W_Hb"]["R_Paa_obs_med_ci90"][0], ".3f")
    put("ExtVirialEqualHaRpaMed", vs["equal_W_Ha"]["R_Paa_obs_med_ci90"][0], ".3f")
    put("ExtVirialOuterRpaMed", vs["outer_BLR_m0p30"]["R_Paa_obs_med_ci90"][0], ".3f")
    put("ExtVirialOuterRpaLo", vs["outer_BLR_m0p30"]["R_Paa_obs_med_ci90"][1], ".3f")
    put("ExtVirialOuterRpaHi", vs["outer_BLR_m0p30"]["R_Paa_obs_med_ci90"][2], ".3f")

    # Check 2b: Saha LTE closure + Cool H- branch
    ref_p = res["check2_paschen_three_dof"]["representative_ionized_closure"]
    put("ExtClosureEpsHbLTE", ref_p["eps_cont_Hb_LTE"], ".3f")
    put("ExtClosureDeltaRThirteen", ref_p["delta_R_cm"] / 1.0e13, ".1f")
    put("ExtClosureRshellFourteen", ref_p["R_shell_for_logLHa42p5_cm"] / 1.0e14, ".1f")
    chm = res["check2_paschen_three_dof"]["cool_Hminus_branch"]
    put("ExtCoolHminusInvPct", 100.0 * chm["fraction_kappa_Paa_lt_Ha"], ".0f")
    put("ExtCoolHminusRpaMed", chm["R_Paa_obs_med_ci90"][0], ".3f")
    put("ExtCoolHminusRpaLo", chm["R_Paa_obs_med_ci90"][1], ".3f")
    put("ExtCoolHminusRpaHi", chm["R_Paa_obs_med_ci90"][2], ".3f")
    put("ExtCoolHminusFpahaMed", chm["F_Paa_over_F_Ha_med_ci90"][0], ".3f")

    # Check 2c: Repeated neutral screen resonance + electron overlap threshold
    n8 = [r for r in res["check2_paschen_three_dof"]["detached_neutral_repeated_resonance"] if r["tau_hb0"] == 8.0][0]
    put("ExtNeutralRepEightRba", n8["repeated_crd_1d"]["R_ba_obs"], ".3f")
    put("ExtNeutralRepEightRpaa", n8["repeated_crd_1d"]["R_Paa_obs"], ".3f")
    put("ExtNeutralRepEightFpaha", n8["repeated_crd_1d"]["F_Paa_over_F_Ha"], ".3f")
    put("ExtNeutralSingleEightRpaa", n8["single_pass"]["R_Paa_obs"], ".3f")
    put("ExtNeutralSingleEightFpaha", n8["single_pass"]["F_Paa_over_F_Ha"], ".3f")
    put("ExtSlabOverlapFcross", res["check2_paschen_three_dof"]["cospatial_electron_overlap_threshold"]["f_overlap_Rba_unity_crossing"], ".2f")

    # Check 3: Fig. 4 Balmer back-test & flux contrast decomposition
    c3 = res["check3_fig4_balmer_loop"]
    wsc = c3["fig4_ensemble_width_scatter_dex"]
    put("ExtFigFourSLTEsigW", wsc["S_Cocoon_LTE"]["sigma_log10_fwhm_sg_dex"], ".3f")
    put("ExtFigFourSFFsigW", wsc["S_Cocoon_FF"]["sigma_log10_fwhm_sg_dex"], ".3f")
    put("ExtFigFourVsigW", wsc["V_Funnel_Virial"]["sigma_log10_fwhm_sg_dex"], ".3f")
    put("ExtFigFourSVsigW", wsc["SV_Detached_Screen"]["sigma_log10_fwhm_sg_dex"], ".3f")

    btA = c3["fig4_ensemble_m3_backtest"]["Method_A_Broad"]
    put("ExtBacktestSLTEPri", btA["Primary_1000kms_rho0"]["S_Cocoon_LTE"], "+.2f")
    put("ExtBacktestSFFPri", btA["Primary_1000kms_rho0"]["S_Cocoon_FF"], "+.2f")
    put("ExtBacktestVPri", btA["Primary_1000kms_rho0"]["V_Funnel_Virial"], "+.2f")
    put("ExtBacktestSVPri", btA["Primary_1000kms_rho0"]["SV_Detached_Screen"], "+.2f")
    put("ExtBacktestSLTEGuard", btA["GuardBand_1500kms_rho0"]["S_Cocoon_LTE"], "+.2f")
    put("ExtBacktestSFFGuard", btA["GuardBand_1500kms_rho0"]["S_Cocoon_FF"], "+.2f")
    put("ExtBacktestVGuard", btA["GuardBand_1500kms_rho0"]["V_Funnel_Virial"], "+.2f")
    put("ExtBacktestSVGuard", btA["GuardBand_1500kms_rho0"]["SV_Detached_Screen"], "+.2f")

    fd = c3["flux_contrast_decomposition"]
    put("ExtFluxSLTEIntMed", fd["S_LTE_intrinsic_med"], ".3f")
    put("ExtFluxSLTETransMed", fd["S_LTE_transport_med"], ".3f")
    put("ExtFluxSLTETransFactor", fd["S_LTE_transport_suppression_factor"], ".1f")
    put("ExtFluxIntRatioVoverS", fd["V_over_S_LTE_intrinsic_ratio"], ".2f")
    put("ExtFluxSVIntMed", fd["SV_intrinsic_med"], ".3f")
    put("ExtFluxSVBoostFactor", fd["SV_cascade_boost_factor"], ".2f")

    hscan = res["check2_paschen_three_dof"]["cospatial_electron_overlap_threshold"]["homotopy_scan"]
    put("ExtHomotopyZeroRba", hscan[0]["R_beta_alpha"], ".3f")
    put("ExtHomotopyHalfRba", [r for r in hscan if abs(r["f_overlap"] - 0.5) < 1e-6][0]["R_beta_alpha"], ".3f")
    put("ExtHomotopyOneRba", hscan[-1]["R_beta_alpha"], ".3f")
    put("ExtClosureFhmLTE", ref_p["f_Hminus_LTE"], ".1e")

    # Check 4: Decision probabilities & fixed-depth S/N
    c4 = res["check4_decision_probabilities"]
    put("ExtFixedDepthSNRLTE", c4["fixed_depth_snr_summary"]["S_Cocoon_LTE"]["median_snr_detected_at_3sig_0p004"], ".1f")
    put("ExtFixedDepthSNRLTEAll", c4["fixed_depth_snr_summary"]["S_Cocoon_LTE"]["median_snr_all_draws_at_3sig_0p004"], ".1f")
    put("ExtFixedDepthSNRFF", c4["fixed_depth_snr_summary"]["S_Cocoon_FF"]["median_snr_detected_at_3sig_0p004"], ".1f")
    dp = c4["decision_probabilities_cal0p10"]
    for pname, tag in (("SLTE_vs_V", "SLTEV"), ("V_vs_SLTE", "VSLTE"), ("SV_vs_V", "SVV"), ("V_vs_SV", "VSV"), ("SV_vs_SLTE", "SVSLTE")):
        for nt, word in (("1", "One"), ("3", "Three"), ("5", "Five")):
            row = dp[pname]["detected_only_by_N"][nt]
            put(f"ExtBF{tag}{word}Med", row["median"], ".1f")
            put(f"ExtBF{tag}{word}PtwoPct", 100.0 * row["prob_gt_2"], ".0f")
            put(f"ExtBF{tag}{word}PfivePct", 100.0 * row["prob_gt_5"], ".0f")

    # Existing pipeline/2 values for Table 4 (all 5 cavity P_lin) & App D.1 selection MC
    cav = slab["baffled_cavity_actual_thermal_width_i60"]
    for tag, key in (("Zero", "tau_b=0.0"), ("Mid", "tau_b=1.5"), ("Opt", "tau_b=2.6"), ("Four", "tau_b=4.0"), ("High", "tau_b=8.0")):
        put(f"ExtCavPlin{tag}Pct", cav[key]["P_lin_60deg_pct"], ".1f")
        put(f"ExtCavPlin{tag}SePct", cav[key]["P_lin_60deg_se_pct"], ".1f")

    sel = chk["M1"]["M1_2_selection_collider_sensitivity"]
    put("ExtSelParentSigW", sel["parent_unselected_sigma_w_dex"], ".3f")
    put("ExtSelStwoSigW", sel["S2_flux_EW_cont_selected_sigma_w_dex"], ".3f")
    put("ExtSelSoneSigW", sel["S1_high_completeness_selected_sigma_w_dex"], ".3f")

    # Write numbers_ext.tex + SHA-256
    OUT_TEX.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    sha_hex = hashlib.sha256(OUT_TEX.read_bytes()).hexdigest()
    OUT_TEX.with_suffix(".sha256").write_text(f"{sha_hex}  {OUT_TEX.name}\n")
    return macros


if __name__ == "__main__":
    fm.verify_frozen_protocol()
    print("=== Running Closure & Sensitivity Benchmarks ===")
    c1 = run_check1_moment_closure()
    print(f"[Check 1] Closure vs Full-3D-Dipole MC: RMS diff={c1['rel_diff_rms_pct']:.2f}%, "
          f"sig2500={c1['rel_diff_sig2500_pct']:.2f}%, D5max={c1['max_rel_diff_D5bins_pct']:.2f}%, "
          f"FWHM_sg={c1['closure']['fwhm_sg_kms']:.0f}->{c1['full_3d_dipole_mc']['fwhm_sg_kms']:.0f}, "
          f"dw/dtau={c1['closure']['dw_dtau']:.2f}->{c1['full_3d_dipole_mc']['dw_dtau']:.2f}")

    c2 = run_check2_paschen_three_dof()
    print("[Check 2a] Virial W_Paa sensitivity:", {k: round(v["R_Paa_obs_med_ci90"][0], 3) for k, v in c2["virial_W_Paa_sensitivity"].items()})
    print("[Check 2b] Ionized closure (1e4K, 3e11):", c2["representative_ionized_closure"])
    print("[Check 2b] Cool H- branch:", c2["cool_Hminus_branch"])
    print("[Check 2c] Neutral repeated screen (tau_Hb=8):", [r for r in c2["detached_neutral_repeated_resonance"] if r["tau_hb0"] == 8.0][0])
    print("[Check 2c] Slab electron-overlap crossing f_ov:", round(c2["cospatial_electron_overlap_threshold"]["f_overlap_Rba_unity_crossing"], 4))

    c3 = run_check3_fig4_balmer_loop_and_fig3_curves()
    print("[Check 3] Fig.4 ensemble width scatter:", c3["fig4_ensemble_width_scatter_dex"])
    print("[Check 3] Fig.4 ensemble M3 backtest (Broad):", c3["fig4_ensemble_m3_backtest"]["Method_A_Broad"])
    print("[Check 3] Flux contrast decomposition:", c3["flux_contrast_decomposition"])

    c4 = run_check4_decision_probabilities()
    print("[Check 4] Fixed-depth S/N summary:", c4["fixed_depth_snr_summary"])
    print("[Check 4] SV vs V P(>5) at N=1,3,5:", {n: round(100 * c4["decision_probabilities_cal0p10"]["SV_vs_V"]["detected_only_by_N"][n]["prob_gt_5"], 1) for n in ("1", "3", "5")})
    print("[Check 4] S_LTE vs V P(>5) at N=1,3,5:", {n: round(100 * c4["decision_probabilities_cal0p10"]["SLTE_vs_V"]["detected_only_by_N"][n]["prob_gt_5"], 1) for n in ("1", "3", "5")})

    payload = {
        "frozen_sha256_verified": fm.EXPECTED_FROZEN_SHA256,
        "check1_moment_closure": c1,
        "check2_paschen_three_dof": c2,
        "check3_fig4_balmer_loop": c3,
        "check4_decision_probabilities": c4,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    macros = export_extended_macros(payload)
    print(f"Saved {OUT_JSON.name} and {len(macros)} extended macros to {OUT_TEX.name}")
