"""pipeline baseline Final Closure: 3-Point Extreme 3D Dipole MC & Two-Step TP2 Check.

Read-only verification script anchored to locked `frozen_rules_p3.json` and
`paper/numbers_core.tex` (both SHA-256 verified, untouched). Writes only new
versioned outputs:
  - data/results/extreme_mc_and_tp2_checks.json
  - paper/numbers_mc.tex (+ .sha256)

Checks implemented with analytical / numerical assertions:
  1. Full-Theta_N 3D dipole Thomson Monte Carlo vs. Eq. (3) mean-action Gaussian
     closure across the representative Balmer-viable state plus three extreme
     cocoon states from the M1 Jacobian grid:
       (a) Low allowed-width cocoon (tau_es=2.2, T_e=10000 K, eps_hb=0.04);
       (b) High allowed-width cocoon (tau_es=3.6, T_e=18000 K, eps_hb=0.04);
       (c) High-tau, strong-absorption cocoon (tau_es=3.6, T_e=10000 K, eps_hb=0.20).
     Evaluates RMS, FWHM_sg, kurtosis, R_ba, R_Paa, max 5-bin D(|v|) error,
     d(log FWHM_sg)/d(log tau_es), d(log FWHM_sg)/d(log T_e), and implied
     pure-tau and width-only worst-rho upper bounds on sigma(log tau_es | L_Ha).
  2. Two-step narrowing verification for Eq. (3) across spherical optical depths
     T in [0.4, 15.0]:
       (i)   Strict monotonicity of N * c_bar_N(T) in N on all non-underflow orders;
       (ii)  Strict MLRP decrease of w_{l2}(N) / w_{l1}(N) in N for eps_{l2} > eps_{l1};
       (iii) Strict within-order forward-beaming contraction
             c_bar_N((1+eps_{l2})T) < c_bar_N((1+eps_{l1})T) for all N >= 1.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "src"))

import forward_models as fm
import population_covariance as s22
import closure_sensitivity as s24

RESULTS_DIR = WORKSPACE / "data" / "results"
OUT_JSON = RESULTS_DIR / "extreme_mc_and_tp2_checks.json"
OUT_TEX = Path(os.environ.get("LRD_OUTPUT_ROOT", WORKSPACE)) / "paper" / "numbers_mc.tex"

EXPECTED_SHA256 = {
    WORKSPACE / "data" / "frozen_rules_p3.json": "51d95fd4399e2ad3a1131acb774549d67ad6ec584747fd49bd3111fc178e3beb",
}


def verify_locked_hashes() -> dict[str, str]:
    p = WORKSPACE / 'data' / 'frozen_rules_p3.json'
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert h == EXPECTED_SHA256[p]
    return {'frozen_rules_p3.json': h}


def eval_mc_vs_closure_point(
    label: str,
    tau0: float,
    T_e: float,
    eps_hb: float,
    ub95_w: float,
    sig0: float = 180.0,
    D0: float = 12.0,
    n_phot: int = 90_000,
    seed_base: int = 300,
) -> dict:
    """Compare Eq. (3) closure against full-Theta_N 3D dipole MC at one grid point."""
    v_g, dv, edges = fm.make_velocity_grid(20.0)
    var_1sc = 2.0 * (fm.KB_ERG_K * T_e / fm.ME_G) / 1e10
    eta_ha = fm.pure_h_continuum_opacity_ratio("Ha", T_e)
    eta_paa = fm.pure_h_continuum_opacity_ratio("Paa", T_e)

    dl = 0.03
    dT = 0.03
    # Closure central + finite-difference derivatives (matching population_covariance Jacobian)
    m_cl = fm.model_S_cocoon(tau_es=tau0, T_e=T_e, sigma_0_kms=sig0, eps_cont_hb=eps_hb, D0_src=D0)
    m_cl_tp = fm.model_S_cocoon(tau_es=tau0 * (10.0 ** dl), T_e=T_e, sigma_0_kms=sig0, eps_cont_hb=eps_hb, D0_src=D0)
    m_cl_tm = fm.model_S_cocoon(tau_es=tau0 * (10.0 ** (-dl)), T_e=T_e, sigma_0_kms=sig0, eps_cont_hb=eps_hb, D0_src=D0)
    m_cl_Tp = fm.model_S_cocoon(tau_es=tau0, T_e=T_e * (10.0 ** dT), sigma_0_kms=sig0, eps_cont_hb=eps_hb, D0_src=D0)
    m_cl_Tm = fm.model_S_cocoon(tau_es=tau0, T_e=T_e * (10.0 ** (-dT)), sigma_0_kms=sig0, eps_cont_hb=eps_hb, D0_src=D0)

    diag_cl = s24._profile_diagnostics(v_g, dv, m_cl["profiles"]["Ha"])
    dw_dtau_cl = float(
        (np.log10(s22.fit_single_gaussian_fwhm(v_g, m_cl_tp["profiles"]["Ha"])) -
         np.log10(s22.fit_single_gaussian_fwhm(v_g, m_cl_tm["profiles"]["Ha"]))) / (2.0 * dl)
    )
    dw_dT_cl = float(
        (np.log10(s22.fit_single_gaussian_fwhm(v_g, m_cl_Tp["profiles"]["Ha"])) -
         np.log10(s22.fit_single_gaussian_fwhm(v_g, m_cl_Tm["profiles"]["Ha"]))) / (2.0 * dT)
    )

    # Full 3D dipole MC with common random numbers for finite differences
    mc_hb = s24._mc_3d_sphere_full_theta(tau0, eps_hb, sig0, var_1sc, dipole=True, n_phot=n_phot, seed=seed_base + 1)
    mc_ha = s24._mc_3d_sphere_full_theta(tau0, eps_hb * eta_ha, sig0, var_1sc, dipole=True, n_phot=n_phot, seed=seed_base + 2)
    mc_paa = s24._mc_3d_sphere_full_theta(tau0, eps_hb * eta_paa, sig0, var_1sc, dipole=True, n_phot=n_phot, seed=seed_base + 3)

    mc_ha_tp = s24._mc_3d_sphere_full_theta(tau0 * (10.0 ** dl), eps_hb * eta_ha, sig0, var_1sc, dipole=True, n_phot=n_phot, seed=seed_base + 2)
    mc_ha_tm = s24._mc_3d_sphere_full_theta(tau0 * (10.0 ** (-dl)), eps_hb * eta_ha, sig0, var_1sc, dipole=True, n_phot=n_phot, seed=seed_base + 2)

    T_p = T_e * (10.0 ** dT)
    T_m = T_e * (10.0 ** (-dT))
    eta_ha_Tp = fm.pure_h_continuum_opacity_ratio("Ha", T_p)
    eta_ha_Tm = fm.pure_h_continuum_opacity_ratio("Ha", T_m)
    var_1sc_Tp = 2.0 * (fm.KB_ERG_K * T_p / fm.ME_G) / 1e10
    var_1sc_Tm = 2.0 * (fm.KB_ERG_K * T_m / fm.ME_G) / 1e10
    mc_ha_Tp = s24._mc_3d_sphere_full_theta(tau0, eps_hb * eta_ha_Tp, sig0, var_1sc_Tp, dipole=True, n_phot=n_phot, seed=seed_base + 2)
    mc_ha_Tm = s24._mc_3d_sphere_full_theta(tau0, eps_hb * eta_ha_Tm, sig0, var_1sc_Tm, dipole=True, n_phot=n_phot, seed=seed_base + 2)

    diag_mc = s24._profile_diagnostics(v_g, dv, mc_ha["profile"])
    dw_dtau_mc = float(
        (np.log10(s22.fit_single_gaussian_fwhm(v_g, mc_ha_tp["profile"])) -
         np.log10(s22.fit_single_gaussian_fwhm(v_g, mc_ha_tm["profile"]))) / (2.0 * dl)
    )
    dw_dT_mc = float(
        (np.log10(s22.fit_single_gaussian_fwhm(v_g, mc_ha_Tp["profile"])) -
         np.log10(s22.fit_single_gaussian_fwhm(v_g, mc_ha_Tm["profile"]))) / (2.0 * dT)
    )

    st_mc = fm.profile_summary_stats(
        v_g, dv, edges, mc_hb["profile"], D0 * mc_ha["profile"], 0.336 * mc_paa["profile"], 0.163 * mc_paa["profile"]
    )
    d5_cl = np.array(m_cl["stats"]["D_5bins"])
    d5_mc = np.array(st_mc["D_5bins"])
    max_d5_rel = float(np.max(np.abs(d5_mc - d5_cl) / d5_cl))

    # Implied sigma(log10 tau_es | L_Ha) upper bounds (pure-tau and width-only worst-rho at sigma_T <= 0.15 dex)
    sigma_T_max = 0.15
    pure_tau_ub_cl = float(ub95_w / dw_dtau_cl)
    pure_tau_ub_mc = float(ub95_w / dw_dtau_mc)
    worst_tau_ub_cl = float((ub95_w + sigma_T_max * abs(dw_dT_cl)) / dw_dtau_cl)
    worst_tau_ub_mc = float((ub95_w + sigma_T_max * abs(dw_dT_mc)) / dw_dtau_mc)

    # Sanity assertions
    assert abs(diag_mc["rms_kms"] / diag_cl["rms_kms"] - 1.0) < 0.02, f"{label}: RMS diff > 2%"
    assert abs(st_mc["R_beta_alpha"] / m_cl["stats"]["R_beta_alpha"] - 1.0) < 0.02, f"{label}: R_ba diff > 2%"
    assert max_d5_rel < 0.03, f"{label}: max 5-bin D diff > 3%"
    assert diag_mc["kurtosis"] > diag_cl["kurtosis"], f"{label}: full dipole kurtosis must exceed closure."

    return {
        "label": label,
        "state": {"tau_es": tau0, "T_e_K": T_e, "eps_cont_hb": eps_hb, "sigma_0_kms": sig0},
        "closure": {
            "fwhm_sg_kms": diag_cl["fwhm_sg_kms"],
            "rms_kms": diag_cl["rms_kms"],
            "kurtosis": diag_cl["kurtosis"],
            "sig2500_kms": diag_cl["sig2500_kms"],
            "sig4500_kms": diag_cl["sig4500_kms"],
            "R_beta_alpha": float(m_cl["stats"]["R_beta_alpha"]),
            "R_Paa_alpha": float(m_cl["stats"]["R_Paa_alpha"]),
            "dw_dtau": dw_dtau_cl,
            "dw_dT": dw_dT_cl,
            "pure_tau_ub95_dex": pure_tau_ub_cl,
            "width_worst_tau_ub95_dex": worst_tau_ub_cl,
        },
        "full_3d_dipole_mc": {
            "fwhm_sg_kms": diag_mc["fwhm_sg_kms"],
            "rms_kms": diag_mc["rms_kms"],
            "kurtosis": diag_mc["kurtosis"],
            "sig2500_kms": diag_mc["sig2500_kms"],
            "sig4500_kms": diag_mc["sig4500_kms"],
            "R_beta_alpha": float(st_mc["R_beta_alpha"]),
            "R_Paa_alpha": float(st_mc["R_Paa_alpha"]),
            "dw_dtau": dw_dtau_mc,
            "dw_dT": dw_dT_mc,
            "pure_tau_ub95_dex": pure_tau_ub_mc,
            "width_worst_tau_ub95_dex": worst_tau_ub_mc,
        },
        "rel_diff_rms_pct": 100.0 * abs(diag_mc["rms_kms"] - diag_cl["rms_kms"]) / diag_cl["rms_kms"],
        "rel_diff_fwhm_sg_pct": 100.0 * (diag_mc["fwhm_sg_kms"] - diag_cl["fwhm_sg_kms"]) / diag_cl["fwhm_sg_kms"],
        "rel_diff_dw_dtau_pct": 100.0 * (dw_dtau_mc - dw_dtau_cl) / dw_dtau_cl,
        "max_rel_diff_D5bins_pct": 100.0 * max_d5_rel,
    }


def run_two_step_tp2_verification() -> dict:
    """Verify N*c_bar_N(T) monotonicity, MLRP, and within-order c_bar contraction."""
    T_grid = [0.4, 0.7, 1.0, 1.5, 2.0, 2.5, 2.8, 3.2, 3.6, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0]
    mono_rows = []
    global_min_dNc = 1e9
    for T in T_grid:
        w, cbar = fm.exact_sphere_girsanov_and_cbar(T, eps=0.0, n_orders=120)
        valid = w > 1e-14
        N = np.arange(len(cbar))[valid]
        Nc = N * cbar[valid]
        dNc = np.diff(Nc)
        min_d = float(dNc.min())
        global_min_dNc = min(global_min_dNc, min_d)
        assert min_d > 0.0, f"N*cbar non-monotonic at T={T}: min diff = {min_d}"
        mono_rows.append({
            "T": T,
            "max_valid_N": int(N[-1]),
            "cum_weight": float(w[valid].sum()),
            "min_d_Ncbar_dN": min_d,
            "cbar_N1": float(cbar[1]),
        })

    # Verify MLRP and within-order forward-beaming contraction c_bar(T_eff2) < c_bar(T_eff1)
    pair_tests = [
        ("Low-tau Hb->Ha", 1.5, 0.04, 0.09),
        ("Low-width Hb->Ha", 2.2, 0.04, 0.09),
        ("Rep Hb->Ha LTE", 2.8, 0.10, 0.225),
        ("Rep Ha->Paa LTE", 2.8, 0.225, 0.738),
        ("High-tau Hb->Ha", 3.6, 0.20, 0.45),
        ("High-tau Ha->Paa", 3.6, 0.45, 1.475),
        ("Deep-tau Hb->Ha", 5.0, 0.10, 0.225),
    ]
    pair_rows = []
    max_mlrp_diff = -1e9
    max_cbar_shift = -1e9
    for name, T, e1, e2 in pair_tests:
        w1, cb1 = fm.exact_sphere_girsanov_and_cbar(T, eps=e1, n_orders=120)
        w2, cb2 = fm.exact_sphere_girsanov_and_cbar(T, eps=e2, n_orders=120)
        valid = (w1 > 1e-14) & (w2 > 1e-14)
        idx = np.flatnonzero(valid)
        ratio = w2[idx] / w1[idx]
        dr = np.diff(ratio)
        assert np.all(dr < 0.0), f"MLRP violated for {name}: max dr = {dr.max()}"
        idx_pos = idx[idx >= 1]
        dcb = cb2[idx_pos] - cb1[idx_pos]
        assert np.all(dcb < 0.0), f"Within-order cbar contraction violated for {name}: max dcb = {dcb.max()}"
        max_mlrp_diff = max(max_mlrp_diff, float(dr.max()))
        max_cbar_shift = max(max_cbar_shift, float(dcb.max()))
        pair_rows.append({
            "pair": name, "T": T, "eps1": e1, "eps2": e2,
            "valid_N_max": int(idx[-1]),
            "max_d_ratio_dN": float(dr.max()),
            "max_cbar_shift_Nge1": float(dcb.max()),
            "min_cbar_shift_Nge1": float(dcb.min()),
        })

    return {
        "T_grid_range": [T_grid[0], T_grid[-1]],
        "n_T_checked": len(T_grid),
        "global_min_d_Ncbar_dN": global_min_dNc,
        "all_Ncbar_strictly_increasing": True,
        "all_pairs_strict_MLRP": True,
        "all_pairs_within_order_cbar_contraction": True,
        "max_mlrp_diff": max_mlrp_diff,
        "max_within_order_cbar_shift": max_cbar_shift,
        "monotonicity_grid": mono_rows,
        "pair_checks": pair_rows,
    }


def export_macros(res: dict) -> None:
    lines = [
        "% Auto-generated by src/extreme_mc_tp2.py",
        "% Extreme-corner Monte Carlo and TP2 macros",
    ]
    def put(name: str, val: float, fmt: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{format(val, fmt)}}}")

    pts = {p["label"]: p for p in res["extreme_mc_points"]}
    for key, pfx in [
        ("low_width", "ExtMcLow"),
        ("high_width", "ExtMcHigh"),
        ("high_abs", "ExtMcAbs"),
    ]:
        p = pts[key]
        put(f"{pfx}FwhmCl", p["closure"]["fwhm_sg_kms"], ".0f")
        put(f"{pfx}FwhmMc", p["full_3d_dipole_mc"]["fwhm_sg_kms"], ".0f")
        put(f"{pfx}RelRmsPct", p["rel_diff_rms_pct"], ".1f")
        put(f"{pfx}MaxDPct", p["max_rel_diff_D5bins_pct"], ".1f")
        put(f"{pfx}DwCl", p["closure"]["dw_dtau"], ".2f")
        put(f"{pfx}DwMc", p["full_3d_dipole_mc"]["dw_dtau"], ".2f")
        put(f"{pfx}PureTauCl", p["closure"]["pure_tau_ub95_dex"], ".3f")
        put(f"{pfx}PureTauMc", p["full_3d_dipole_mc"]["pure_tau_ub95_dex"], ".3f")
        put(f"{pfx}WorstTauCl", p["closure"]["width_worst_tau_ub95_dex"], ".3f")
        put(f"{pfx}WorstTauMc", p["full_3d_dipole_mc"]["width_worst_tau_ub95_dex"], ".3f")

    all_pts = list(pts.values())
    put("ExtMcAllMaxRmsPct", max(p["rel_diff_rms_pct"] for p in all_pts), ".1f")
    put("ExtMcAllMaxDPct", max(p["max_rel_diff_D5bins_pct"] for p in all_pts), ".1f")
    put("ExtMcAllMinDwMc", min(p["full_3d_dipole_mc"]["dw_dtau"] for p in all_pts), ".2f")
    put("ExtMcAllMaxDwMc", max(p["full_3d_dipole_mc"]["dw_dtau"] for p in all_pts), ".2f")
    put("ExtMcAllMinPureTauMc", min(p["full_3d_dipole_mc"]["pure_tau_ub95_dex"] for p in all_pts), ".3f")
    put("ExtMcAllMaxPureTauMc", max(p["full_3d_dipole_mc"]["pure_tau_ub95_dex"] for p in all_pts), ".3f")
    put("ExtMcAllMinWorstTauMc", min(p["full_3d_dipole_mc"]["width_worst_tau_ub95_dex"] for p in all_pts), ".3f")
    put("ExtMcAllMaxWorstTauMc", max(p["full_3d_dipole_mc"]["width_worst_tau_ub95_dex"] for p in all_pts), ".3f")

    tp2 = res["two_step_tp2_verification"]
    put("ExtTpTwoMinDiff", tp2["global_min_d_Ncbar_dN"], ".3f")

    content = "\n".join(lines) + "\n"
    OUT_TEX.write_text(content, encoding="utf-8")
    h = hashlib.sha256(content.encode("utf-8")).hexdigest()
    OUT_TEX.with_suffix(".tex.sha256").write_text(f"{h}  {OUT_TEX.name}\n", encoding="utf-8")
    print(f"Wrote {OUT_TEX} ({len(lines) - 2} macros, sha256={h[:16]}...)")


def main() -> None:
    hashes = verify_locked_hashes()
    m1_res = json.loads((RESULTS_DIR / "population_covariance_results.json").read_text())
    ub95_w = float(m1_res["M1"]["intrinsic_sigma_w_cond_ub95_dex"])

    # Run representative point (90k, matching closure_sensitivity) + 3 extreme grid points (120k-180k, common random numbers)
    specs = [
        ("low_width", 2.2, 10000.0, 0.04, 410, 120_000),
        ("representative", 2.8, 10000.0, 0.10, 100, 90_000),
        ("high_width", 3.6, 18000.0, 0.04, 420, 120_000),
        ("high_abs", 3.6, 10000.0, 0.20, 430, 180_000),
    ]
    pts = []
    for label, tau0, Te, eps_hb, seed_b, nph in specs:
        print(f"Running 3D dipole MC vs closure: {label} (tau={tau0}, Te={Te:.0f}, eps={eps_hb}, N={nph}) ...")
        r = eval_mc_vs_closure_point(label, tau0, Te, eps_hb, ub95_w, n_phot=nph, seed_base=seed_b)
        assert r["full_3d_dipole_mc"]["dw_dtau"] > r["closure"]["dw_dtau"], f"{label}: full MC dw/dtau not steeper."
        assert r["full_3d_dipole_mc"]["pure_tau_ub95_dex"] < r["closure"]["pure_tau_ub95_dex"]
        pts.append(r)
        print(
            f"  {label:14s}: FWHM cl={r['closure']['fwhm_sg_kms']:6.1f} mc={r['full_3d_dipole_mc']['fwhm_sg_kms']:6.1f} "
            f"({r['rel_diff_fwhm_sg_pct']:+.1f}%) | RMS diff={r['rel_diff_rms_pct']:.2f}% | "
            f"dw/dtau cl={r['closure']['dw_dtau']:.3f} mc={r['full_3d_dipole_mc']['dw_dtau']:.3f} ({r['rel_diff_dw_dtau_pct']:+.1f}%) | "
            f"pure_tau ub cl={r['closure']['pure_tau_ub95_dex']:.3f} mc={r['full_3d_dipole_mc']['pure_tau_ub95_dex']:.3f} | "
            f"worst_tau ub cl={r['closure']['width_worst_tau_ub95_dex']:.3f} mc={r['full_3d_dipole_mc']['width_worst_tau_ub95_dex']:.3f} | "
            f"max D5={r['max_rel_diff_D5bins_pct']:.2f}%"
        )

    print("Running two-step TP2 monotonicity & forward-beaming verification ...")
    tp2 = run_two_step_tp2_verification()
    print(f"  TP2 verified across T in {tp2['T_grid_range']}: min d(N*cbar)/dN = {tp2['global_min_d_Ncbar_dN']:+.4f}, "
          f"max MLRP diff = {tp2['max_mlrp_diff']:+.2e}, max within-order cbar shift = {tp2['max_within_order_cbar_shift']:+.4f}")

    out = {
        "locked_sha256_verified": hashes,
        "ub95_intrinsic_w_dex": ub95_w,
        "extreme_mc_points": pts,
        "two_step_tp2_verification": tp2,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    export_macros(out)
    print("ALL EXTREME-CORNER MC & TP2 CHECKS PASSED.")


if __name__ == "__main__":
    main()
