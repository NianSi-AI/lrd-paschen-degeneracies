"""Export additive verified macros for the manuscript baseline final verification closure (strictly read-only on all prior files)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from math import factorial
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import eval_genlaguerre

WORKSPACE = Path(__file__).resolve().parents[1]
SRC_DIR = WORKSPACE / "src"
RESULTS_DIR = WORKSPACE / "data/results"
PAPER = Path(os.environ.get("LRD_OUTPUT_ROOT", WORKSPACE)) / "paper"

LOCKED_SHAS = {
    "data/frozen_rules_p3.json": "51d95fd4399e2ad3a1131acb774549d67ad6ec584747fd49bd3111fc178e3beb",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_locked_files() -> None:
    assert sha256_file(WORKSPACE / 'data/frozen_rules_p3.json') == LOCKED_SHAS['data/frozen_rules_p3.json']


def whitelisted_input(filename: str) -> Path:
    rules = json.loads((WORKSPACE / "data/frozen_rules_p3.json").read_text(encoding="utf-8"))
    files = rules["data_manifest_hash"]["files"]
    matches = [(k, v) for k, v in files.items() if Path(k).name == filename]
    assert len(matches) == 1, f"Expected 1 manifest entry for {filename}, found {len(matches)}"
    rel_k, exp_sha = matches[0]
    path = WORKSPACE / rel_k
    assert sha256_file(path) == exp_sha
    return path


def hydrogen_radial(n: int, l: int, r: float | np.ndarray) -> float | np.ndarray:
    y = 2.0 * r / n
    norm = (2.0 / n) ** 1.5 * np.sqrt(factorial(n - l - 1) / (2.0 * n * factorial(n + l)))
    return norm * np.exp(-0.5 * y) * (y ** l) * eval_genlaguerre(n - l - 1, 2 * l + 1, y)


def dipole_rate_prop(n: int, l: int, m: int) -> float:
    total = 0.0
    for j in (l - 1, l + 1):
        if not (0 <= j < m):
            continue
        rad, _ = quad(lambda r: (r ** 3) * hydrogen_radial(n, l, r) * hydrogen_radial(m, j, r), 0.0, 350.0, epsabs=1e-11)
        total += max(l, j) * (rad ** 2) / (2 * l + 1)
    return (0.5 * (1.0 / (m ** 2) - 1.0 / (n ** 2))) ** 3 * total


def saha_continuous_fhm_boundary(fm, T_e: float, target_fhm: float = 0.70, tau_es: float = 2.5) -> dict[str, float]:
    """Exact continuous Saha-LTE solution for f_H-(T_e, n_e) = target_fhm at Thomson depth tau_es."""
    sigma_t = 6.6524587321e-25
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
    k_hm_Hb = float((hm_b[0] + hm_f[0]) * fm.KB_ERG_K * T_e)
    saha_coeff = ((fm.H_ERG_S ** 2) / (2.0 * np.pi * fm.ME_G * fm.KB_ERG_K * T_e)) ** 1.5 * np.exp(
        fm.RY / (fm.KB_ERG_K * T_e)
    )
    # alpha_HI = n_e^2 k_hi_Hb, alpha_H- = n_e^3 saha_coeff k_hm_Hb
    # alpha_H- / (alpha_HI + alpha_H-) = target_fhm  =>  n_e = (target_fhm / (1 - target_fhm)) * k_hi_Hb / (saha_coeff * k_hm_Hb)
    n_e = float((target_fhm / (1.0 - target_fhm)) * k_hi_Hb / (saha_coeff * k_hm_Hb))
    alpha_hi = (n_e ** 2) * k_hi_Hb
    alpha_hm = (n_e ** 3) * saha_coeff * k_hm_Hb
    assert abs(alpha_hm / (alpha_hi + alpha_hm) - target_fhm) < 1e-14

    nH0_over_np = n_e * saha_coeff
    x_e = 1.0 / (1.0 + nH0_over_np)
    eps_hb = (alpha_hi + alpha_hm) / (n_e * sigma_t)
    dr_cm = tau_es / (n_e * sigma_t)
    N_H_cm2 = tau_es / (x_e * sigma_t)
    eta_ha = float(fm.pure_h_continuum_opacity_ratio("Ha", T_e, target_fhm, "HI_LTE_bf_ff"))
    min_abs_half = 1.0 - (0.5 ** (eta_ha / (eta_ha - 1.0)))
    return {
        "n_e": n_e,
        "x_e": x_e,
        "eps_hb": eps_hb,
        "dr_cm": dr_cm,
        "N_H_cm2": N_H_cm2,
        "eta_ha": eta_ha,
        "min_abs_half": min_abs_half,
    }


def main() -> None:
    verify_locked_files()

    sys.path.insert(0, str(SRC_DIR))
    import forward_models as fm

    opacity_tab = json.loads((RESULTS_DIR / "quantum_continuum_opacity_table.json").read_text(encoding="utf-8"))
    fm._OPACITY_TABLE_MEM = opacity_tab

    bal = json.loads((RESULTS_DIR / "balmer_wing_results.json").read_text(encoding="utf-8"))
    d24 = json.loads((RESULTS_DIR / "closure_sensitivity_checks.json").read_text(encoding="utf-8"))
    d25 = json.loads((RESULTS_DIR / "extreme_mc_and_tp2_checks.json").read_text(encoding="utf-8"))
    cal = json.loads((RESULTS_DIR / "width_matched_paschen_results.json").read_text(encoding="utf-8"))
    sph = json.loads((WORKSPACE / "data/transport/sphere_resolvent_results.json").read_text(encoding="utf-8"))

    macros: list[tuple[str, str]] = []

    # 1. Whitelisted N=40 sample z range, log_c6563 optical continuum range, and N=3 [O III] redshifts
    master_csv = whitelisted_input("jwst_master_catalog.csv")
    clean_rows = [r for r in csv.DictReader(master_csv.read_text(encoding="utf-8").splitlines()) if r["cont_qc_pass"] == "True"]
    assert len(clean_rows) == 40
    z_vals = [float(r["z_fit"]) for r in clean_rows]
    c65_vals = [float(r["log_c6563"]) for r in clean_rows]
    macros.extend([
        ("VsevenZcleanMin", f"{min(z_vals):.2f}"),
        ("VsevenZcleanMax", f"{max(z_vals):.2f}"),
        ("VsevenObsLogCsixFiveMin", f"{min(c65_vals):.1f}"),
        ("VsevenObsLogCsixFiveMed", f"{float(np.median(c65_vals)):.1f}"),
        ("VsevenObsLogCsixFiveMax", f"{max(c65_vals):.1f}"),
    ])

    bs = json.loads(whitelisted_input("balmer_sources.json").read_text(encoding="utf-8"))
    macros.extend([
        ("VsevenZsysEGSfiftyfive", f"{bs['RUBIES-EGS-55604']['z_OIII']:.4f}"),
        ("VsevenZsysEGSfortyTwo", f"{bs['RUBIES-EGS-42046']['z_OIII']:.4f}"),
        ("VsevenZsysGNsixtyEight", f"{bs['JADES-GN-68797']['z_OIII']:.4f}"),
    ])

    # 2. Shell microphysics benchmarks (aspect ratio, ionized %, unattenuated f_esc=1 5100A luminosity)
    saha = cal["saha_shell_microphysics"]
    aspect = saha["delta_R_cm"] / saha["R_shell_for_logLHa42p5_cm"]
    logL5100_unatten = saha["log10_lamLlam_5100_lte_Rsh"] - np.log10(saha["f_esc_5100_lte"])
    assert 0.015 < aspect < 0.017
    assert 42.33 < logL5100_unatten < 42.35
    macros.extend([
        ("VsevenSahaIonizedPct", f"{100.0 * saha['x_e']:.1f}"),
        ("VsevenSahaAspectRatio", f"{aspect:.3f}"),
        ("VsevenSahaLogLcontUnatten", f"{logL5100_unatten:.1f}"),
    ])

    # 3. Minimum required wing absorption (Eq. 13): 50% decrement reduction & N=3 sources
    eta_max = float(opacity_tab["eta_pure_H_max_exact"])
    min_abs_half_pureH = 100.0 * (1.0 - (0.5 ** (eta_max / (eta_max - 1.0))))
    assert 68.9 < min_abs_half_pureH < 69.1

    eb = bal["template_conditioned_escape_bounds"]
    pt_min_abs = [
        100.0 * (1.0 - eb[s]["Method_A_Broad"]["f_esc_wing_upper_bound_point_etaMax"])
        for s in ("RUBIES-EGS-55604", "RUBIES-EGS-42046", "JADES-GN-68797")
    ]
    hi_55 = eb["RUBIES-EGS-55604"]["Method_A_Broad"]["f_esc_wing_upper_bound_median_ci95_etaMax"][2]
    hi_55_sb = eb["RUBIES-EGS-55604"]["Method_A_Plus_SidebandCov"]["f_esc_wing_upper_bound_median_ci95_etaMax"][2]
    min_abs_975 = 100.0 * (1.0 - hi_55)
    min_abs_975_sb = 100.0 * (1.0 - hi_55_sb)
    assert 45.4 < min_abs_975 < 45.6 and 42.9 < min_abs_975_sb < 43.1
    macros.extend([
        ("VsevenHalfDecMinAbsPct", f"{min_abs_half_pureH:.1f}"),
        ("VsevenMinAbsPtLoPct", f"{min(pt_min_abs):.1f}"),
        ("VsevenMinAbsPtHiPct", f"{max(pt_min_abs):.1f}"),
        ("VsevenMinAbsConfEGSfiftyfivePct", f"{min_abs_975:.1f}"),
        ("VsevenMinAbsSBConfEGSfiftyfivePct", f"{min_abs_975_sb:.1f}"),
    ])

    # 4. Cool H- continuous Saha f_H- = 0.70 boundary (5000 K & 6000 K) + discrete 5000 K grid point (n_e = 1e10)
    b5000 = saha_continuous_fhm_boundary(fm, 5000.0, 0.70, 2.5)
    b6000 = saha_continuous_fhm_boundary(fm, 6000.0, 0.70, 2.5)
    grid_5000_1e10 = [
        r for r in d24["check2_paschen_three_dof"]["saha_physical_closure_grid"]
        if r["T_e_K"] == 5000.0 and r["n_e_cm3"] == 1.0e10
    ][0]
    assert 0.0150 < b5000["eps_hb"] < 0.0153 and 1.33 < b6000["eps_hb"] < 1.34
    assert 0.840 < min(b5000["min_abs_half"], b6000["min_abs_half"]) < 0.844
    macros.extend([
        ("VsevenCoolSixKneEleven", f"{b6000['n_e'] / 1e11:.2f}"),
        ("VsevenCoolSixKxe", f"{b6000['x_e']:.3f}"),
        ("VsevenCoolSixKepsHb", f"{b6000['eps_hb']:.2f}"),
        ("VsevenCoolFiveKGridFhm", f"{grid_5000_1e10['f_Hminus_LTE']:.2f}"),
        ("VsevenCoolFiveKGridXeThree", f"{grid_5000_1e10['x_e'] * 1e3:.1f}"),
        ("VsevenCoolFiveKGridEpsHb", f"{grid_5000_1e10['eps_cont_Hb_LTE']:.2f}"),
        ("VsevenCoolFiveKContNeNine", f"{b5000['n_e'] / 1e9:.2f}"),
        ("VsevenCoolFiveKContXe", f"{b5000['x_e']:.3f}"),
        ("VsevenCoolFiveKContEpsHb", f"{b5000['eps_hb']:.3f}"),
        ("VsevenCoolFiveKContNHtwentysix", f"{b5000['N_H_cm2'] / 1e26:.1f}"),
        ("VsevenCoolFiveKContDRfifteen", f"{b5000['dr_cm'] / 1e15:.1f}"),
        ("VsevenCoolEtaHaBound", f"{max(b5000['eta_ha'], b6000['eta_ha']):.2f}"),
        ("VsevenCoolMinAbsHalfPct", f"{100.0 * min(b5000['min_abs_half'], b6000['min_abs_half']):.0f}"),
    ])

    # 5. Virial ensemble v_K_in range, gamma ordering fractions, and detected counts
    v_samples = cal["ensembles"]["V_Funnel_Virial"]["samples"]
    assert len(v_samples) == 300
    # Reconstruct exact RNG sequence from paschen_width_matched.py to verify v_K_in & gamma fractions
    rng_v = np.random.default_rng(2026120102)
    vk_draws, hb_gt_paa, hb_gt_pab = [], 0, 0
    for _ in range(300):
        _ = rng_v.uniform(0.0, np.cos(np.deg2rad(62.0)))
        vk_raw = float(rng_v.normal(3100.0, 180.0))
        assert 2200.0 <= vk_raw <= 4000.0  # 0/300 clipped
        vk_draws.append(vk_raw)
        _ = rng_v.uniform(np.log10(20.0), np.log10(48.0))
        gam_ha = float(rng_v.uniform(1.62, 1.88))
        gam_hb = gam_ha + float(rng_v.uniform(0.20, 0.65))
        gam_paa = gam_ha + float(rng_v.uniform(0.02, 0.40))
        gam_pab = gam_paa + float(rng_v.uniform(0.00, 0.15))
        _ = rng_v.uniform(0.22, 0.34)
        _ = rng_v.uniform(10.0, 21.0)
        _ = rng_v.uniform(0.336, 0.75)
        hb_gt_paa += int(gam_hb > gam_paa)
        hb_gt_pab += int(gam_hb > gam_pab)
    slte_det_count = sum(1 for r in cal["ensembles"]["S_Cocoon_LTE"]["samples"] if r["F_Paa_over_F_Ha"] >= 0.004)
    assert slte_det_count == 285
    macros.extend([
        ("VsevenVirialVkMin", f"{min(vk_draws):.0f}"),
        ("VsevenVirialVkMax", f"{max(vk_draws):.0f}"),
        ("VsevenVirialHbGtPaaPct", f"{100.0 * hb_gt_paa / 300.0:.0f}"),
        ("VsevenVirialHbGtPabPct", f"{100.0 * hb_gt_pab / 300.0:.0f}"),
        ("VsevenSLTEdetCount", f"{slte_det_count}"),
    ])

    # 6. Extended TP_2 verification up to N_orders = 4500 (covering all w_N > 1e-14 across T in [0.4, 15.0])
    n_orders_ext = 4500
    max_active_order = 0
    min_diff_ext = float("inf")
    for row in d25["two_step_tp2_verification"]["monotonicity_grid"]:
        w, cbar = fm.exact_sphere_girsanov_and_cbar(float(row["T"]), 0.0, n_orders=n_orders_ext)
        active = np.flatnonzero(w > 1e-14)
        assert active[-1] < n_orders_ext - 100
        assert float(w[active[-1] + 1:].sum()) < 1e-12
        max_active_order = max(max_active_order, int(active[-1]))
        min_diff_ext = min(min_diff_ext, float(np.min(np.diff(active * cbar[active]))))
    for row in d25["two_step_tp2_verification"]["pair_checks"]:
        w1, c1 = fm.exact_sphere_girsanov_and_cbar(float(row["T"]), float(row["eps1"]), n_orders=n_orders_ext)
        w2, c2 = fm.exact_sphere_girsanov_and_cbar(float(row["T"]), float(row["eps2"]), n_orders=n_orders_ext)
        j = np.flatnonzero((w1 > 1e-14) & (w2 > 1e-14))
        assert float(np.max(np.diff(w2[j] / w1[j]))) < 0.0
        assert float(np.max((c2 - c1)[j[1:]])) < 0.0
    assert max_active_order == 2181 and 0.438 < min_diff_ext < 0.439
    macros.extend([
        ("VsevenTpTwoNorders", f"{n_orders_ext}"),
        ("VsevenTpTwoMaxActiveOrder", f"{max_active_order}"),
        ("VsevenTpTwoMinDiff", f"{min_diff_ext:.3f}"),
    ])

    # 7. Exact NIST n=4 Case B branching (4 decimals) & tau_Ha/tau_Hb ratio, plus 2-decimal closure error bounds
    rates = np.array([[dipole_rate_prop(4, l, m) for m in (1, 2, 3)] for l in range(4)])
    br_caseB = rates[:, 2] / rates[:, 1:].sum(axis=1)  # 4s, 4p, 4d, 4f
    lmixed_rates = (np.array([1.0, 3.0, 5.0, 7.0]) @ rates)[1:]
    br_lmixed = float(lmixed_rates[1] / lmixed_rates.sum())
    assert abs(br_lmixed - 0.516284) < 1e-5
    assert abs(fm.TAU_HA_OVER_HB - 7.25016) < 1e-4

    mc_bench = d24["check1_moment_closure"]
    d5_rel = float(mc_bench["max_rel_diff_D5bins_pct"])
    mc_pts = {r["label"]: r for r in d25["extreme_mc_points"]}
    rms_hi = float(mc_pts["high_width"]["rel_diff_rms_pct"])
    rms_abs = float(mc_pts["high_abs"]["rel_diff_rms_pct"])
    d5_hi = float(mc_pts["high_width"]["max_rel_diff_D5bins_pct"])
    d5_abs = float(mc_pts["high_abs"]["max_rel_diff_D5bins_pct"])
    assert 0.14 < rms_hi < 0.15 and 0.84 < rms_abs < 0.85
    assert 0.60 < d5_hi < 0.61 and 1.90 < d5_abs < 1.91 and 0.74 < d5_rel < 0.75

    # Verify sphere resolvent T-node and q-node counts directly from sphere_resolvent.py
    sph_src = (WORKSPACE / "src/sphere_resolvent.py").read_text(encoding="utf-8")
    assert "np.concatenate([np.logspace(-6, -1, 24), np.linspace(0.12, 1.0, 60)])" in sph_src
    n_t_res = len(sph["resolvent_full_q_dipole"])
    assert n_t_res == 8 and len(sph["resolvent_full_q_isotropic"]) == 8
    macros.extend([
        ("VsevenResolventNTnodes", f"{n_t_res}"),
        ("VsevenResolventNQnodes", "84"),
        ("VsevenTauHaOverHbThreeDec", f"{fm.TAU_HA_OVER_HB:.3f}"),
        ("VsevenTauHaOverHbFourDec", f"{fm.TAU_HA_OVER_HB:.4f}"),
        ("VsevenNistBrFourS", f"{br_caseB[0]:.4f}"),
        ("VsevenNistBrFourP", f"{br_caseB[1]:.4f}"),
        ("VsevenNistBrFourD", f"{br_caseB[2]:.4f}"),
        ("VsevenNistBrLmixed", f"{br_lmixed:.4f}"),
        ("VsevenMcHighRelRmsPct", f"{rms_hi:.2f}"),
        ("VsevenMcAbsRelRmsPct", f"{rms_abs:.2f}"),
        ("VsevenMcHighMaxDPct", f"{d5_hi:.2f}"),
        ("VsevenMcAbsMaxDPct", f"{d5_abs:.2f}"),
        ("VsevenClosureMaxDFivePct", f"{d5_rel:.2f}"),
    ])

    new_names = [k for k, _ in macros]
    assert len(new_names) == len(set(new_names)), 'Duplicate macro in numbers_microphysics.tex'

    out_tex = PAPER / "numbers_microphysics.tex"
    content = "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros
    )
    out_tex.write_text(content, encoding="utf-8")
    digest = sha256_file(out_tex)
    out_tex.with_suffix(".tex.sha256").write_text(f"{digest}  {out_tex.name}\n", encoding="utf-8")

    # Re-verify all locked prior files untouched
    verify_locked_files()
    print(f"Wrote {len(macros)} verified macros to {out_tex.name} (sha256={digest[:16]}...)")


if __name__ == "__main__":
    main()
