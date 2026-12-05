"""Native-pixel broad and total Balmer decrements on three sources.
The conditional predictive score integrates the core normalization and tests the wings.
The escape estimator propagates source-specific template calibration and reports
both positive group flux draws and a binwise nonnegative latent-flux sensitivity."""
from __future__ import annotations

import csv
import json
import sys
import os
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get('LRD_OUTPUT_ROOT', WORKSPACE))
P2_RELEASE = WORKSPACE

sys.path.insert(0, str(WORKSPACE / "src"))
sys.path.insert(0, str(WORKSPACE / "src"))

import forward_models as fm2
import balmer_windows as p2b

OUT_DIR = OUTPUT_ROOT / "data" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def convolve_and_project_to_source(v_mod: np.ndarray, dv_mod: float, L_Hb: np.ndarray, L_Ha: np.ndarray,
                                   wave: np.ndarray, err: np.ndarray, meta: dict):
    dsig = float(meta["delta_sigma_match_kms"])
    ratio_lsf = p2b.HA_REST / p2b.HB_REST
    sig_lsf_a = dsig / np.sqrt(ratio_lsf ** 2 - 1.0)
    sig_lsf_b = np.sqrt(sig_lsf_a ** 2 + dsig ** 2)

    dens_a = L_Ha / dv_mod
    dens_b = L_Hb / dv_mod

    def gauss_conv(dens, sig_kms):
        half_w = int(np.ceil(5.0 * sig_kms / dv_mod))
        kv = np.arange(-half_w, half_w + 1) * dv_mod
        kern = np.exp(-0.5 * (kv / sig_kms) ** 2)
        kern /= kern.sum()
        return np.convolve(dens, kern, mode="same")

    obs_a_v = gauss_conv(dens_a, sig_lsf_a)
    obs_b_v = gauss_conv(dens_b, sig_lsf_b)

    lam_a = p2b.HA_REST * (1.0 + meta["z_OIII"])
    lam_b = p2b.HB_REST * (1.0 + meta["z_OIII"])
    va_pix = p2b.C_KMS * (wave / lam_a - 1.0)
    vb_pix = p2b.C_KMS * (wave / lam_b - 1.0)

    def pixel_avg(v_pix, obs_dens):
        mid = 0.5 * (v_pix[:-1] + v_pix[1:])
        e_pix = np.r_[2.0 * v_pix[0] - mid[0], mid, 2.0 * v_pix[-1] - mid[-1]]
        cdf = np.r_[0.0, np.cumsum(obs_dens * dv_mod)]
        e_mod = np.r_[v_mod - 0.5 * dv_mod, v_mod[-1] + 0.5 * dv_mod]
        c_hi = np.interp(e_pix[1:], e_mod, cdf, left=0.0, right=cdf[-1])
        c_lo = np.interp(e_pix[:-1], e_mod, cdf, left=0.0, right=cdf[-1])
        return (c_hi - c_lo) / np.maximum(e_pix[1:] - e_pix[:-1], 1e-12)

    fa_lam = pixel_avg(va_pix, obs_a_v) * 1e-17 * (p2b.C_KMS / lam_a)
    fb_lam = pixel_avg(vb_pix, obs_b_v) * 1e-17 * (p2b.C_KMS / lam_b)
    fa_5, _, _ = p2b.line_fluxes(wave, fa_lam, err, meta, p2b.HA_REST, True)
    fb_5, _, _ = p2b.line_fluxes(wave, fb_lam, err, meta, p2b.HB_REST, False)
    return fb_5, fa_5


def extract_real_3source_5windows() -> tuple[dict, dict]:
    meta_dict = json.loads((P2_RELEASE / "data" / "balmer_sources.json").read_text())
    out = {}
    src_pix = {}
    v_m, dv_m, ed_m = fm2.make_velocity_grid(dv_kms=20.0)
    s_prof = fm2.model_S_cocoon(tau_es=2.4, T_e=1.0e4, sigma_0_kms=200.0, eps_cont_hb=0.0)["profiles"]["Ha"]
    s_prof /= s_prof.sum()

    with np.load(P2_RELEASE / "data" / "balmer_pixels.npz", allow_pickle=False) as arc:
        for name, meta in meta_dict.items():
            wave = arc[f"{name}_wave"]
            flux = arc[f"{name}_flux"]
            err = arc[f"{name}_error"]
            va, vb = arc[f"{name}_va"], arc[f"{name}_vb"]
            ya, yb = arc[f"{name}_ya"], arc[f"{name}_yb"]
            cov_ya, eb, unit = arc[f"{name}_cov"], arc[f"{name}_eb"], float(arc[f"{name}_unit"])
            src_pix[name] = (wave, err, meta)

            fa_B, cov_a_B, _ = p2b.line_fluxes(wave, flux, err, meta, p2b.HA_REST, True)
            fb_B, cov_b_B, _ = p2b.line_fluxes(wave, flux, err, meta, p2b.HB_REST, False)

            ga = p2b.C_KMS * (wave / (p2b.HA_REST * (1.0 + meta["z_OIII"])) - 1.0)
            gb = p2b.C_KMS * (wave / (p2b.HB_REST * (1.0 + meta["z_OIII"])) - 1.0)
            Wa = np.asarray([p2b.footprint(ga, va, "BOTH", lo, hi) for lo, hi in p2b.BINS])
            Wb = np.asarray([p2b.footprint(gb, vb, "BOTH", lo, hi) for lo, hi in p2b.BINS])
            fa_A = (Wa @ ya) * unit
            fb_A = (Wb @ yb) * unit
            cov_a_A = (Wa @ cov_ya @ Wa.T) * (unit ** 2)
            cov_b_A = (Wb @ np.diag(eb ** 2) @ Wb.T) * (unit ** 2)

            # Exact sideband linear-continuum rank-2 covariance from p2b.line_fluxes (disjoint from line pixels.):
            def sideband_cov(rest, is_alpha):
                lam = rest * (1.0 + meta["z_OIII"])
                v = p2b.C_KMS * (wave / lam - 1.0)
                good = np.isfinite(err) & (err > 0)
                if is_alpha:
                    anchors = ((v > -9000) & (v < -5200)) | ((v > 5200) & (v < 6400)) | ((v > 8300) & (v < 9500))
                else:
                    wr = wave / (1.0 + meta["z_OIII"])
                    anchors = np.logical_or.reduce([(wr >= lo) & (wr <= hi) for lo, hi in p2b.HB_SIDEBANDS])
                side = good & anchors
                region = good & (np.abs(v) < 5100)
                e = err[good] * lam / p2b.C_KMS / 1e-17
                x = np.column_stack((np.ones(good.sum()), v[good] / 5000.0))
                mask = side[good]
                coef = np.linalg.pinv(x[mask] / e[mask, None]) / e[mask]
                vv = v[region]
                kern = np.eye(len(vv))
                if is_alpha:
                    s = meta["delta_sigma_match_kms"]
                    kern = np.exp(-0.5 * ((vv[:, None] - vv[None, :]) / s) ** 2) * np.gradient(vv)[None, :]
                    kern /= kern.sum(axis=1, keepdims=True)
                rows_sb = []
                for lo, hi in p2b.BINS:
                    w = p2b.footprint(v, vv, "BOTH", lo, hi) @ kern
                    r_sb = np.zeros(good.sum())
                    r_sb[mask] = -(w @ x[region[good]]) @ coef
                    rows_sb.append(r_sb)
                op_sb = np.array(rows_sb) * e
                return op_sb @ op_sb.T

            cov_a_A_sb = cov_a_A + sideband_cov(p2b.HA_REST, True)
            cov_b_A_sb = cov_b_A + sideband_cov(p2b.HB_REST, False)

            # Properly LSF-matched operator mismatch delta_op on Gaussian & broad scattering profiles :
            sig_src = meta["FWHM_sg_v3_kms"] / fm2.SQRT_8LN2
            g_prof = fm2.bin_gaussian(ed_m, 0.0, sig_src)
            fb_g, fa_g = convolve_and_project_to_source(v_m, dv_m, g_prof, g_prof, wave, err, meta)
            fb_s, fa_s = convolve_and_project_to_source(v_m, dv_m, s_prof, s_prof, wave, err, meta)
            # Conservative max wing/core ratio mismatch across Gaussian & broad scattering profiles:
            dop_g = abs((fa_g[3:].sum() / fb_g[3:].sum()) / (fa_g[:2].sum() / fb_g[:2].sum()) - 1.0)
            dop_s = abs((fa_s[3:].sum() / fb_s[3:].sum()) / (fa_s[:2].sum() / fb_s[:2].sum()) - 1.0)
            dop_bin_max = float(max(np.max(np.abs(fa_g / fb_g - 1.0)), np.max(np.abs(fa_s / fb_s - 1.0))))
            dop_wc_max = float(max(dop_g, dop_s))

            def inverse_template_ratio(a,b):
                return ((a[3:].sum()/b[3:].sum())/(a[:2].sum()/b[:2].sum()))/(1-dop_wc_max)
            assert min(inverse_template_ratio(fa_g,fb_g),inverse_template_ratio(fa_s,fb_s))>=1-1e-12
            if name=="RUBIES-EGS-42046":
                # Equal, unabsorbed lines with twin shoulders are outside the calibration set.
                shoulders=.5*fm2.bin_gaussian(ed_m,0.,650.)
                shoulders+=.25*(fm2.bin_gaussian(ed_m,-3700.,100.)+fm2.bin_gaussian(ed_m,3700.,100.))
                blue,red=convolve_and_project_to_source(v_m,dv_m,shoulders,shoulders,wave,err,meta)
                assert 0<inverse_template_ratio(red,blue)<1

            def pack(fa, fb, ca, cb):
                return {
                    "F_Ha_1e17": fa.tolist(),
                    "F_Hb_1e17": fb.tolist(),
                    "cov_Ha": ca.tolist(),
                    "cov_Hb": cb.tolist(),
                    "sigma_Ha": np.sqrt(np.diag(ca)).tolist(),
                    "sigma_Hb": np.sqrt(np.diag(cb)).tolist(),
                    "D_point_where_Hb_gt_2sig": [
                        float(fa[i] / fb[i]) if fb[i] >= 2.0 * np.sqrt(cb[i, i]) else None for i in range(5)
                    ],
                }

            out[name] = {
                "meta": meta,
                "delta_op_wing_over_core_matched": dop_wc_max,
                "delta_op_single_bin_max_matched": dop_bin_max,
                "Method_B_Total": pack(fa_B, fb_B, cov_a_B, cov_b_B),
                "Method_A_Broad": pack(fa_A, fb_A, cov_a_A, cov_b_A),
                "Method_A_Plus_SidebandCov": pack(fa_A, fb_A, cov_a_A_sb, cov_b_A_sb),
            }
    return out, src_pix


def compute_template_33_contrast() -> dict:
    with (P2_RELEASE / "data" / "template_sources.csv").open() as f:
        sources = list(csv.DictReader(f))
    seeds = np.random.SeedSequence(20261121).spawn(len(sources))
    point, noise, bright = [], [], []
    N_mc, BLOCK = 8192, 4
    with np.load(P2_RELEASE / "data" / "template_pixels.npz", allow_pickle=False) as pixels:
        for r, seed in zip(sources, seeds, strict=True):
            prefix = r["source"] + "_"
            coeff, signals, bank, lengths, core, observed = (
                pixels[prefix + k] for k in ("coeff", "signals", "bank", "lengths", "core", "observed")
            )
            rng = np.random.default_rng(seed)
            errors = np.zeros((N_mc, 2))
            start = 0
            for length in lengths:
                count = (length + BLOCK - 1) // BLOCK
                idx = rng.integers(len(bank), size=(N_mc, count))
                signs = rng.choice([-1, 1], size=(N_mc, count, 1))
                trial = (bank[idx] * signs).reshape(N_mc, -1)[:, :length]
                errors += trial @ coeff[:, start:start + length].T
                start += length
            point.append([float(core), float(coeff[1] @ observed)])
            noise.append(errors)
            bright.append(bool(int(r["top_three"])))
    full = np.asarray(noise)
    weights = 1.0 / np.var(full[:, :N_mc // 2, 0] - full[:, :N_mc // 2, 1], axis=1, ddof=1)
    weights /= weights.sum()
    noise_half = full[:, N_mc // 2:, :]
    bright_arr = np.array(bright)
    res = {}
    for label, keep in (("all33", np.ones(len(bright_arr), bool)), ("top3", bright_arr), ("other30", ~bright_arr)):
        w = weights[keep]
        norm = w / w.sum()
        core_v, outer_v = norm @ np.asarray(point)[keep]
        delta = np.einsum("s,sij->ij", norm, noise_half[keep])
        ci = np.quantile((outer_v - delta[:, 1]) / (core_v - delta[:, 0]), [0.025, 0.975])
        res[label] = {
            "n": int(keep.sum()),
            "weight_share": float(w.sum()),
            "wing_over_core": float(outer_v / core_v),
            "ci95": ci.tolist(),
        }
    return res


def compute_template_conditioned_bounds(obs_3: dict) -> dict:
    eta_max = fm2.get_quantum_opacity_table()["eta_pure_H_max_exact"]
    exp_max = eta_max / (eta_max - 1.0)
    eta_1e4K = fm2.pure_h_continuum_opacity_ratio("Ha", 10000.0)
    exp_1e4K = eta_1e4K / (eta_1e4K - 1.0)

    rng = np.random.default_rng(2026112621)
    bounds_out = {}
    for sname, sdata in obs_3.items():
        dop_wc = sdata["delta_op_wing_over_core_matched"]
        dop_bin = sdata["delta_op_single_bin_max_matched"]
        bounds_out[sname] = {}
        for m_label in ("Method_B_Total", "Method_A_Broad", "Method_A_Plus_SidebandCov"):
            md = sdata[m_label]
            fa = np.array(md["F_Ha_1e17"])
            fb = np.array(md["F_Hb_1e17"])
            ca = np.array(md["cov_Ha"])
            cb = np.array(md["cov_Hb"])

            w_core = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
            w_wing = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
            draws_a = rng.multivariate_normal(fa, ca, size=20000)
            draws_b = rng.multivariate_normal(fb, cb, size=20000)
            fa_c, fb_c = draws_a @ w_core, draws_b @ w_core
            fa_w, fb_w = draws_a @ w_wing, draws_b @ w_wing
            valid = (fa_c > 0) & (fb_c > 0) & (fa_w > 0) & (fb_w > 0)
            ratio_DW_DC = ((fa_w[valid] / fb_w[valid]) / (fa_c[valid] / fb_c[valid])) / (1.0 - dop_wc)
            f_esc_ub_draws = np.minimum(1.0, ratio_DW_DC ** exp_max)
            f_esc_1e4_draws = np.minimum(1.0, ratio_DW_DC ** exp_1e4K)

            pt_DC = float((fa @ w_core) / max(fb @ w_core, 1e-12))
            pt_DW = float((fa @ w_wing) / max(fb @ w_wing, 1e-12))
            pt_ratio = min(1.0, ((pt_DW / pt_DC) / (1.0 - dop_wc)) if pt_DC > 0 and pt_DW > 0 else 1.0)
            pt_f_ub = float(pt_ratio ** exp_max)

            single_outer_ub = None
            if fb[0] >= 1.8 * np.sqrt(cb[0, 0]) and fb[4] >= 2.0 * np.sqrt(cb[4, 4]):
                d0, d4 = fa[0] / fb[0], fa[4] / fb[4]
                single_outer_ub = float(min(1.0, ((d4 / d0) / (1.0 - dop_bin)) ** exp_max))

            assert 0 <= dop_wc < 1 and 0 <= dop_bin < 1 and valid.any()
            nonnegative = None
            if m_label == "Method_B_Total":
                # Flat prior on each true nonnegative window flux; same measured multivariate Gaussian likelihood.
                # Independent line posteriors allow exact rejection draws for each line separately.
                samples = []
                acceptances = []
                for mean, cov in ((fa,ca),(fb,cb)):
                    chunks, n_good, n_seen = [], 0, 0
                    while n_good < 65536:
                        proposal = rng.multivariate_normal(mean,cov,size=16384)
                        kept = proposal[(proposal >= 0).all(axis=1)]
                        chunks.append(kept)
                        n_good += len(kept)
                        n_seen += len(proposal)
                    samples.append(np.concatenate(chunks)[:65536])
                    acceptances.append(n_good/n_seen)
                ap, bp = samples
                rr = ((ap@w_wing)/(bp@w_wing))/((ap@w_core)/(bp@w_core))
                lower, med, upper = np.quantile(np.minimum(1,rr/(1-dop_wc))**exp_max,[.025,.5,.975])
                nonnegative = {"prior":"flat on nonnegative latent flux in all five bins of each line",
                               "rho_between_lines":0., "n":len(rr), "per_line_acceptance":acceptances,
                               "lower_2p5":lower,"median":med,"upper_97p5":upper}
            bounds_out[sname][m_label] = {
                "valid_draw_fraction": float(valid.mean()), "draw_count":len(valid),
                "binwise_nonnegative_latent_flux_posterior":nonnegative,
                "D_core_0_1000": pt_DC,
                "D_wing_1500_3500": pt_DW,
                "DW_over_DC_point": pt_DW / pt_DC if pt_DC > 0 else None,
                "delta_op_used_wc": dop_wc,
                "delta_op_used_single_bin": dop_bin,
                "f_esc_wing_upper_bound_point_etaMax": pt_f_ub,
                "f_esc_wing_upper_bound_median_ci95_etaMax": np.quantile(f_esc_ub_draws, [0.5, 0.025, 0.975]).tolist(),
                "f_esc_wing_upper_bound_median_eta1e4K": float(np.median(f_esc_1e4_draws)),
                "single_bin_2500_3500_vs_0_300_f_esc_ub": single_outer_ub,
                "implied_min_L_th_over_L_Ha_wing": float((1.0 - pt_f_ub) / max(pt_f_ub, 1e-4)),
            }
    return bounds_out


def build_source_convolved_shape_libraries(src_pix: dict) -> dict:
    """
    Propagate ALL locked model grids (M0, Model S [exact c_bar & c_bar=1], Model V [Dr_only & powerlaw],
    SModel V) through each source's exact native wavelength pixels, grating LSF, `delta_sigma_match_kms`,
    and sideband linear continuum operator `p2b.line_fluxes`.
    """
    v_g, dv_g, ed_g = fm2.make_velocity_grid(dv_kms=20.0)
    base_g = fm2.bin_gaussian(ed_g, 0.0, 1360.0)
    raw_mods = {
        "M0_Achromatic": [(base_g, base_g)],
        "S_Cocoon_Cont": [],
        "S_Cocoon_Cont_cbar1": [],
        "V_Funnel_Virial": [],
        "V_Funnel_Powerlaw": [],
        "SV_Cascade_Hybrid": [],
    }
    for tau_es in (2.0, 2.8, 3.6):
        for T_e in (1.0e4, 1.8e4):
            for eps_c in (0.02, 0.06, 0.12, 0.22):
                m_cb = fm2.model_S_cocoon(tau_es=tau_es, T_e=T_e, sigma_0_kms=220.0, eps_cont_hb=eps_c, D0_src=12.0, use_exact_cbar=True)
                raw_mods["S_Cocoon_Cont"].append((m_cb["profiles"]["Hb"], m_cb["profiles"]["Ha"]))
                m_c1 = fm2.model_S_cocoon(tau_es=tau_es, T_e=T_e, sigma_0_kms=220.0, eps_cont_hb=eps_c, D0_src=12.0, use_exact_cbar=False)
                raw_mods["S_Cocoon_Cont_cbar1"].append((m_c1["profiles"]["Hb"], m_c1["profiles"]["Ha"]))

    for vk in (2800.0, 3500.0):
        for rout in (20.0, 50.0):
            for d_out in (8.0, 14.0, 22.0):
                for gam_diff in (0.15, 0.45, 0.75):
                    m_dr = fm2.model_V_virial_funnel(
                        v_K_in_kms=vk, incl_deg=75.0, r_out_over_r_in=rout,
                        gamma_hb=1.7 + gam_diff, gamma_ha=1.7, D_inner=3.4, D_outer=d_out, clean_mode="Dr_only",
                    )
                    raw_mods["V_Funnel_Virial"].append((m_dr["profiles"]["Hb"], m_dr["profiles"]["Ha"]))
                    m_pl = fm2.model_V_virial_funnel(
                        v_K_in_kms=vk, incl_deg=75.0, r_out_over_r_in=rout,
                        gamma_hb=1.7 + gam_diff, gamma_ha=1.7, D_inner=3.4, D_outer=d_out, clean_mode="powerlaw",
                    )
                    raw_mods["V_Funnel_Powerlaw"].append((m_pl["profiles"]["Hb"], m_pl["profiles"]["Ha"]))

    for tau_es in (2.0, 2.8):
        for sig_g in (200.0, 300.0, 380.0):
            for thb in (2.0, 6.0, 12.0, 20.0):
                m_sv = fm2.model_SV_conversion_hybrid(tau_es=tau_es, T_e=1.2e4, sigma_gas_kms=sig_g, tau_hb0=thb, D0_src=3.4)
                raw_mods["SV_Cascade_Hybrid"].append((m_sv["profiles"]["Hb"], m_sv["profiles"]["Ha"]))

    per_src_lib = {sname: {} for sname in src_pix}
    for sname, (wave, err, meta) in src_pix.items():
        for mk, plist in raw_mods.items():
            shs = []
            for Lb, La in plist:
                fb_5, fa_5 = convolve_and_project_to_source(v_g, dv_g, Lb, La, wave, err, meta)
                shs.append(fb_5 / fa_5)
            per_src_lib[sname][mk] = np.asarray(shs)
    return per_src_lib


def score_m3_models(obs_3: dict, per_src_lib: dict) -> dict:
    alpha_grid = np.linspace(0.002, 0.40, 600)
    mod_names = list(next(iter(per_src_lib.values())).keys())

    def eval_single_source(md: dict, shapes_raw: np.ndarray, use_guard: bool, rho_ba: float, norm_mode: str = "bin0") -> dict:
        fa = np.array(md["F_Ha_1e17"])
        fb = np.array(md["F_Hb_1e17"])
        Sig_a = np.array(md["cov_Ha"])
        Sig_b = np.array(md["cov_Hb"])
        sa = np.sqrt(np.diag(Sig_a))
        sb = np.sqrt(np.diag(Sig_b))
        Sig_ba = rho_ba * np.diag(sb * sa)
        idx_c = np.array([0, 1])
        idx_w = np.array([3, 4]) if use_guard else np.array([2, 3, 4])

        core_terms, joint_terms, maha = [], [], []
        used = np.r_[idx_c,idx_w]
        for template in shapes_raw:
            sh = template / (template[0] if norm_mode == "bin0" else np.mean(template[:2]))
            ratio = alpha_grid[:,None]*sh
            z = fb-ratio*fa
            cov = Sig_b + ratio[:,:,None]*Sig_a*ratio[:,None,:] - Sig_ba*(ratio[:,:,None]+ratio[:,None,:])
            def gaussian(indices):
                cc = cov[:,indices,:][:,:,indices]
                yy = z[:,indices]
                sign,ld = np.linalg.slogdet(cc)
                assert np.all(sign > 0)
                sq = (yy*np.linalg.solve(cc,yy[:,:,None])[:,:,0]).sum(1)
                return -.5*(len(indices)*np.log(2*np.pi)+ld+sq), sq
            c, qc = gaussian(idx_c)
            j, qj = gaussian(used)
            core_terms.append(c)
            joint_terms.append(j)
            maha.append(qj-qc)
        norm = logsumexp(core_terms)
        posterior = np.exp(np.asarray(core_terms)-norm)
        endpoints = posterior.sum(0)[[0,-1]]
        assert np.max(endpoints)<1e-7, endpoints
        return {"log_predictive_score":float(logsumexp(joint_terms)-norm),
                "posterior_mean_mahalanobis2":float(np.sum(posterior*maha)), "dof_wing":len(idx_w),
                "alpha_endpoint_masses":endpoints.tolist()}

    results = {}
    for m_type in ("Method_A_Broad", "Method_A_Plus_SidebandCov", "Method_B_Total"):
        results[m_type] = {}
        splits = [
            ("Primary_1000kms_rho0", False, 0.0, "bin0"),
            ("GuardBand_1500kms_rho0", True, 0.0, "bin0"),
            ("Primary_1000kms_rhoMinus0p25", False, -0.25, "bin0"),
            ("Primary_1000kms_rhoPlus0p25", False, 0.25, "bin0"),
            ("Primary_1000kms_coreMeanNorm", False, 0.0, "core_mean"),
        ]
        for stag, use_g, rho, nmode in splits:
            mod_scores = {}
            for mk in mod_names:
                per_src, tot_lp, tot_m2 = {}, 0.0, 0.0
                for sname, sdata in obs_3.items():
                    sc = eval_single_source(sdata[m_type], per_src_lib[sname][mk], use_g, rho, nmode)
                    per_src[sname] = sc
                    tot_lp += sc["log_predictive_score"]
                    tot_m2 += sc["posterior_mean_mahalanobis2"]
                mod_scores[mk] = {
                    "joint_3source_log_predictive_score": tot_lp,
                    "joint_3source_mahalanobis2": tot_m2,
                    "per_source": per_src,
                }
            base = mod_scores["M0_Achromatic"]["joint_3source_log_predictive_score"]
            for mk in mod_scores:
                mod_scores[mk]["delta_log_score_vs_M0"] = mod_scores[mk]["joint_3source_log_predictive_score"] - base
            results[m_type][stag] = mod_scores

    # LOSO stability check on Method_A_Broad AND Method_A_Plus_SidebandCov:
    for mt in ("Method_A_Broad", "Method_A_Plus_SidebandCov"):
        p_d = results[mt]["Primary_1000kms_rho0"]
        results[f"LOSO_single_source_delta_vs_M0_{mt}"] = {
            f"holdout_{sn}": {
                mk: p_d[mk]["per_source"][sn]["log_predictive_score"] - p_d["M0_Achromatic"]["per_source"][sn]["log_predictive_score"]
                for mk in mod_names
            }
            for sn in obs_3
        }
    endpoints=[row["alpha_endpoint_masses"] for method,splits in results.items() if method.startswith("Method_")
               for families in splits.values() for entry in families.values() for row in entry["per_source"].values()]
    assert len(endpoints)==270 and np.max(endpoints)<1e-7
    results["alpha_grid_check"]={"grid":[float(alpha_grid[0]),float(alpha_grid[-1]),len(alpha_grid)],
                                 "configurations":len(endpoints),"max_endpoint_mass":np.max(endpoints,axis=0).tolist()}
    return results


if __name__ == "__main__":
    fm2.verify_frozen_protocol()
    print("=== Running pipeline baseline: Balmer Wing Confrontation ===")
    obs_3, src_pix = extract_real_3source_5windows()
    tmpl_33 = compute_template_33_contrast()
    esc_bounds = compute_template_conditioned_bounds(obs_3)
    per_src_lib = build_source_convolved_shape_libraries(src_pix)
    m3_scores = score_m3_models(obs_3, per_src_lib)

    for sn, eb in esc_bounds.items():
        bA = eb["Method_A_Broad"]
        bB = eb["Method_B_Total"]
        print(f"  {sn:18s} | A: Dc={bA['D_core_0_1000']:.2f}->Dw={bA['D_wing_1500_3500']:.2f} f_ub={100*bA['f_esc_wing_upper_bound_point_etaMax']:.1f}% (outerBin={bA['single_bin_2500_3500_vs_0_300_f_esc_ub']}) | B: f_ub={100*bB['f_esc_wing_upper_bound_point_etaMax']:.1f}% (outerBin={bB['single_bin_2500_3500_vs_0_300_f_esc_ub']})")

    for mt in ("Method_A_Broad", "Method_A_Plus_SidebandCov", "Method_B_Total"):
        print(f"\n  [{mt} Joint 3-Source Conditional Wing Log Predictive Score vs M0]:")
        for sk in ("Primary_1000kms_rho0", "GuardBand_1500kms_rho0", "Primary_1000kms_coreMeanNorm"):
            md = m3_scores[mt][sk]
            s = " | ".join(f"{k}: {v['delta_log_score_vs_M0']:+.2f} (m2={v['joint_3source_mahalanobis2']:.1f})" for k, v in md.items() if k != "M0_Achromatic")
            print(f"    {sk:28s} -> {s}")

    out_path = OUT_DIR / "balmer_wing_results.json"
    out_path.write_text(json.dumps({
        "frozen_sha256_verified": fm2.EXPECTED_FROZEN_SHA256,
        "observed_3sources_5windows": obs_3,
        "operator_metadata":{"bins_kms":[list(b) for b in p2b.BINS],"display_min_Hbeta_snr":2.,
                             "primary_core_bins":2,"display_method":"Method_A_Broad"},
        "template_33_archive": tmpl_33,
        "template_conditioned_escape_bounds": esc_bounds,
        "phase_function": fm2.PHASE_FUNCTION,
        "escape_metadata": {"calibration_profiles":["source Gaussian","zero-absorption isotropic scattering wing"],
                            "meaning":"template-conditioned estimates with lower-side inverse operator correction; general signed pixel operators have no universal escape bound",
                            "eta_max":fm2.get_quantum_opacity_table()["eta_pure_H_max_exact"],
                            "estimator":"min(1,(Dwing/Dcore)/(1-delta)) ** (eta/(eta-1))"},
        "m3_conditional_posterior_predictive_scores": m3_scores,
    }, indent=2) + "\n")
    print("Saved Balmer wing results to", out_path)
