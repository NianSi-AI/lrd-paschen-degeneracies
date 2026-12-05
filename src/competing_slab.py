"""Frequency-dependent competing-rate E3 plane slab and polarized Thomson cavity.
The slab exports intrinsic and LSF-convolved RMS width ratios, mesh convergence, and
the no-H-alpha-trapping control. The cavity follows analogue photon trajectories to
escape and estimates I, Q, angular-action RMS and mixture FWHM on the same paths."""
from __future__ import annotations

import json
import sys
import os
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import erf, expn

WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get('LRD_OUTPUT_ROOT', WORKSPACE))
sys.path.insert(0, str(WORKSPACE / "src"))
sys.path.insert(0, str(WORKSPACE / "src"))
sys.path.insert(0, str(WORKSPACE / "src"))

import forward_models as fm2
import stokes_cavity as s1b
from spherical_quadrature import BaffledCavityGeom, total_tau_from_intervals

OUT_DIR = OUTPUT_ROOT / "data" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_exact_competing_1d_slab_sweep() -> dict:
    H = 1.5
    v, dv, edges_v = fm2.make_velocity_grid(dv_kms=40.0, v_max_kms=8000.0)
    nb = len(v)
    sigma_gas = 220.0
    sig_1sc = np.sqrt(2.0 * (fm2.KB_ERG_K * 1.0e4 / fm2.ME_G) / 1e10)
    phi = fm2.bin_gaussian(edges_v, 0.0, sigma_gas)
    prof_v = np.exp(-0.5 * (v / sigma_gas) ** 2)
    K1_v = 0.5 * (
        erf((edges_v[1:, None] - v[None, :]) / (np.sqrt(2.0) * sig_1sc))
        - erf((edges_v[:-1, None] - v[None, :]) / (np.sqrt(2.0) * sig_1sc))
    )
    K1_v /= K1_v.sum(axis=0, keepdims=True)

    p42 = (1.0 - 0.08) * (1.0 - fm2.BR_43)
    wcas = (1.0 - 0.08) * fm2.BR_43
    eps3 = 0.01

    def build_E3(t_edges: np.ndarray):
        m = len(t_edges) - 1
        T_tot = float(t_edges[-1])
        dt = np.diff(t_edges)
        ai, bi = t_edges[:-1, None], t_edges[1:, None]
        aj, bj = t_edges[None, :-1], t_edges[None, 1:]
        same_lt = 0.5 * (
            expn(3, np.maximum(0.0, aj - bi)) - expn(3, np.maximum(0.0, bj - bi))
            - expn(3, np.maximum(0.0, aj - ai)) + expn(3, np.maximum(0.0, bj - ai))
        )
        same_gt = 0.5 * (
            expn(3, np.maximum(0.0, ai - bj)) - expn(3, np.maximum(0.0, bi - bj))
            - expn(3, np.maximum(0.0, ai - aj)) + expn(3, np.maximum(0.0, bi - aj))
        )
        opp = 0.5 * (expn(3, ai + aj) - expn(3, ai + bj) - expn(3, bi + aj) + expn(3, bi + bj))
        idx = np.arange(m)
        same = np.where(idx[:, None] < idx[None, :], same_lt, same_gt)
        np.fill_diagonal(same, dt - 0.5 + expn(3, dt))
        K = (same + opp) / dt[None, :]
        p_esc = 0.5 * (
            expn(3, T_tot - t_edges[1:]) - expn(3, T_tot - t_edges[:-1])
            + expn(3, T_tot + t_edges[:-1]) - expn(3, T_tot + t_edges[1:])
        ) / dt
        first = expn(2, t_edges[:-1]) - expn(2, t_edges[1:])
        p_dir = float(expn(2, T_tot))
        np.testing.assert_allclose(K.sum(axis=0) + p_esc, 1.0, atol=1e-12)
        np.testing.assert_allclose(first.sum() + p_dir, 1.0, atol=1e-12)
        return K, p_esc, first, p_dir

    def solve_one(nz: int, mode: str, ha_res: bool) -> dict:
        k_idx = np.arange(nz + 1, dtype=float)
        edges_z = H * np.sin(0.5 * np.pi * k_idx / nz)
        dz = np.diff(edges_z)
        zc = 0.5 * (edges_z[:-1] + edges_z[1:])
        K_es, pe_es, fi_es, pd_es = build_E3(edges_z)

        if mode == "Uniform_Cospatial":
            n2_dens = np.ones(nz)
        elif mode == "SelfConsistent_Jrad_Weighted":
            col_mass = np.linalg.solve(np.eye(nz) - K_es, fi_es)
            n2_dens = col_mass / dz
        elif mode == "Outer_Skin_z2":
            n2_dens = (zc / H) ** 2
        elif mode == "Detached_Outer_Skin_z_gt_0p92H":
            n2_dens = np.exp(-((H - zc) / (0.04 * H)) ** 2)
        else:
            raise ValueError(mode)

        col_w = n2_dens * dz
        col_w *= 8.0 / float(col_w.sum())
        chi_b0 = col_w / dz
        chi_a0 = (fm2.TAU_HA_OVER_HB if ha_res else 0.0) * chi_b0

        mid_iv = nb // 2
        Kb_l, eb_l, fb_l, db_l = [None] * nb, np.zeros((nb, nz)), np.zeros((nb, nz)), np.zeros(nb)
        Ka_l, ea_l, fa_l, da_l = [None] * nb, np.zeros((nb, nz)), np.zeros((nb, nz)), np.zeros(nb)
        for iv in range(mid_iv, nb):
            pv = prof_v[iv]
            if pv < 1e-10:
                Kb, eb, fb, db = K_es, pe_es, fi_es, pd_es
                Ka, ea, fa, da = K_es, pe_es, fi_es, pd_es
            else:
                Kb, eb, fb, db = build_E3(np.r_[0.0, np.cumsum(dz * (1.0 + chi_b0 * pv))])
                Ka, ea, fa, da = build_E3(np.r_[0.0, np.cumsum(dz * (1.0 + chi_a0 * pv))]) if ha_res else (K_es, pe_es, fi_es, pd_es)
            for jv in (iv, nb - 1 - iv):
                Kb_l[jv], eb_l[jv], fb_l[jv], db_l[jv] = Kb, eb, fb, db
                Ka_l[jv], ea_l[jv], fa_l[jv], da_l[jv] = Ka, ea, fa, da

        p_es_b = 1.0 / (1.0 + chi_b0[:, None] * prof_v[None, :])
        p_at_b = 1.0 - p_es_b
        p_es_a = 1.0 / (1.0 + chi_a0[:, None] * prof_v[None, :])
        p_at_a = 1.0 - p_es_a

        def prop(E, Kl):
            o = np.empty_like(E)
            for iv in range(nb):
                o[:, iv] = Kl[iv] @ E[:, iv]
            return o

        def solve_C(em_fn, Kl, rhs):
            sol, info = gmres(
                LinearOperator((nz * nb, nz * nb), matvec=lambda vec: (vec.reshape(nz, nb) - prop(em_fn(vec.reshape(nz, nb)), Kl)).ravel(), dtype=float),
                rhs.ravel(), rtol=1e-10, atol=1e-13, maxiter=400,
            )
            assert info == 0, f"GMRES failed for {mode} nz={nz} ha_res={ha_res}: {info}"
            return sol.reshape(nz, nb)

        sb0 = phi.copy()
        sa0 = (2.86 * fm2.E_HB / fm2.E_HA) * phi
        sp0 = (0.336 * fm2.E_HB / fm2.E_PAA) * phi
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

        # Exact Rydberg energy closure assertion (< 1e-9):
        E_in = fm2.E_HB * sb0.sum() + fm2.E_HA * sa0.sum() + fm2.E_PAA * sp0.sum()
        E_out = fm2.E_HB * esc_b.sum() + fm2.E_HA * esc_a.sum() + fm2.E_PAA * esc_p.sum()
        E_th = 0.08 * float(np.sum(p_at_b * Cb)) * fm2.E_HB + (eps3 if ha_res else 0.0) * float(np.sum(p_at_a * Ca)) * fm2.E_HA
        np.testing.assert_allclose(E_out + E_th, E_in, rtol=1e-9)

        st = fm2.profile_summary_stats(v, dv, edges_v, fm2.E_HB * esc_b, fm2.E_HA * esc_a, fm2.E_PAA * esc_p, fm2.E_PAA * esc_p)
        # Gaussian LSF convolution adds its variance exactly for complete second moments.
        beta_obs = np.hypot(st["sigma_Hb_kms"], fm2.LSF_NIR_KMS)
        alpha_obs = np.hypot(st["sigma_Ha_kms"], fm2.LSF_NIR_KMS)
        paa_obs = np.hypot(st["sigma_Paa_kms"], fm2.LSF_MIR_KMS)
        fraction_below = np.clip((.92*H-edges_z[:-1])/dz,0.,1.)
        return {"R_beta_alpha_obs":float(beta_obs/alpha_obs), "R_Paa_alpha_obs":float(paa_obs/alpha_obs),
            "column_fraction_below_0p92H":float(col_w@fraction_below/col_w.sum()),
            "sigma_Hb_kms": st["sigma_Hb_kms"],
            "sigma_Ha_kms": st["sigma_Ha_kms"],
            "sigma_Paa_kms": st["sigma_Paa_kms"],
            "R_beta_alpha": st["R_beta_alpha"],
            "R_Paa_alpha": st["R_Paa_alpha"],
            "D_wing_over_core": st["D_wing_over_core"],
            "F_Paa_over_F_Ha": st["F_Paa"] / st["F_Ha"],
            "strict_order": bool((st["sigma_Hb_kms"] > st["sigma_Ha_kms"] + 1.0) and (st["sigma_Ha_kms"] > st["sigma_Paa_kms"] + 1.0)),
            "energy_closure_rel_err": float(abs(E_out + E_th - E_in) / E_in),
            "surface_min_dz_tau": float(H * (1.0 - np.sin(0.5 * np.pi * (nz - 1) / nz))),
        }

    modes = ("SelfConsistent_Jrad_Weighted", "Uniform_Cospatial", "Outer_Skin_z2", "Detached_Outer_Skin_z_gt_0p92H")
    res_ha_on = {}
    res_ha_off = {}
    for m in modes:
        res_ha_on[m] = {}
        for nz in (12, 24, 48, 96):
            res_ha_on[m][f"Nz={nz}"] = solve_one(nz, m, ha_res=True)
            print(f"  [Slab HaRes=True]  {m:30s} Nz={nz:2d}: R_ba={res_ha_on[m][f'Nz={nz}']['R_beta_alpha']:.4f}, R_Paa={res_ha_on[m][f'Nz={nz}']['R_Paa_alpha']:.4f}", flush=True)
        # Control with HaRes=False at Nz=48 to test the effect of enabling H-alpha resonant trapping.
        res_ha_off[m] = solve_one(48, m, ha_res=False)
        print(f"  [Slab HaRes=False] {m:30s} Nz=48: R_ba={res_ha_off[m]['R_beta_alpha']:.4f}, R_Paa={res_ha_off[m]['R_Paa_alpha']:.4f}", flush=True)
    assert all(row["Nz=96"]["R_beta_alpha"] < 1 for row in res_ha_on.values())
    uniform = res_ha_on["Uniform_Cospatial"]["Nz=96"]
    assert abs(uniform["R_Paa_alpha_obs"]-uniform["R_Paa_alpha"]) > 1e-5 and res_ha_off["Uniform_Cospatial"]["R_beta_alpha"]>1
    return {"HaRes_True_Nz_convergence": res_ha_on, "HaRes_False_Nz48_control": res_ha_off,
            "depth_counts":[12,24,48,96], "thin_skin_boundary_z_over_H":.92, "control_Nz":48, "converged_Nz":96,
            "LSF_sigma_kms":{"NIRSpec":fm2.LSF_NIR_KMS,"MIRI":fm2.LSF_MIR_KMS}}


def _uniform_direction(rng, count):
    mu = rng.uniform(-1., 1., count)
    phi = rng.uniform(0., 2.*np.pi, count)
    sin_theta = np.sqrt(1-mu*mu)
    return np.column_stack((sin_theta*np.cos(phi), sin_theta*np.sin(phi), mu))


def _sample_thomson(stokes, incoming, rng):
    """Sample the normalized Mueller differential intensity; propagate the conditional polarization."""
    remaining=np.arange(len(stokes))
    direction=np.empty_like(incoming)
    outgoing=np.empty_like(stokes)
    while len(remaining):
        proposals=_uniform_direction(rng,len(remaining))
        candidate=s1b.rayleigh_stokes_transfer(stokes[remaining],incoming[remaining],proposals)
        intensity=candidate[:,0]
        assert intensity.min()>=-1e-12 and intensity.max()<=1.5+1e-12
        accepted=1.5*rng.random(len(remaining))<intensity
        indices=remaining[accepted]
        direction[indices]=proposals[accepted]
        outgoing[indices]=candidate[accepted]/intensity[accepted,None]
        remaining=remaining[~accepted]
    return direction,outgoing


def _mixture_width(nodes,weights,sigma):
    height=weights/np.sqrt(nodes)
    half=lambda v: np.dot(height,np.exp(-.5*(v/sigma)**2/nodes)-.5)
    return float(2*brentq(half,0.,sigma*np.sqrt(8*np.log(2)*nodes[-1])))


def run_baffled_cavity_actual_fwhm():
    """Analog free flights through escape, next-event Stokes estimates at fixed inclination."""
    sigma=np.sqrt(2*fm2.KB_ERG_K*1e4/fm2.ME_G)/1e5
    s0=.04
    inclination=60.
    azimuths=np.arange(8)*2*np.pi/8
    ir=np.deg2rad(inclination)
    views=np.column_stack((np.sin(ir)*np.cos(azimuths),np.sin(ir)*np.sin(azimuths),np.full(len(azimuths),np.cos(ir))))
    batches, size=12,6000
    order_guard=4096  # If hit, stop with an error instead of extrapolating a tail.
    nodes=np.geomspace(s0,s0+2*order_guard,8193)
    log_step=np.log(nodes[1]/nodes[0])
    out={}
    for tb in (0.,1.5,2.6,4.,8.):
        geom=BaffledCavityGeom(r_in=20.,R=28.,theta_hole_deg=30.,z1=3.,tau_b=tb)
        direct=np.exp(-total_tau_from_intervals(geom.intervals(np.zeros((1,3)),views[:1]))[0])
        moment=np.zeros((batches,3))
        hist=np.zeros((batches,len(nodes)))
        over_order=np.zeros(order_guard+1)
        max_order=0
        for b in range(batches):
            rng=np.random.default_rng(np.random.SeedSequence([20261127,int(100*tb),b]))
            pos=np.zeros((size,3))
            ray=_uniform_direction(rng,size)
            pol=np.zeros_like(pos); pol[:,0]=1.
            theta=np.zeros(size)
            moment[b]=[direct,0.,s0*direct]
            hist[b,0]=direct
            over_order[0]+=direct
            order=0
            while len(ray):
                seg=geom.intervals(pos,ray)
                total=total_tau_from_intervals(seg)
                distance=rng.exponential(size=len(ray))
                collides=distance<total
                if not np.any(collides):
                    break
                order+=1
                assert order<order_guard, "Increase guard to track every sampled path through escape"
                s=s1b.map_tau_to_s_1d(seg,np.minimum(distance,total))
                pos=(pos+s[:,None]*ray)[collides]
                ray,pol,theta=ray[collides],pol[collides],theta[collides]
                for view in views:
                    direction=np.broadcast_to(view,ray.shape)
                    atten=np.exp(-total_tau_from_intervals(geom.intervals(pos,direction)))
                    peel=s1b.rayleigh_stokes_transfer(pol,ray,direction)*atten[:,None]/(size*len(views))
                    weight=peel[:,0]
                    W=s0+theta+(1.-ray@view)
                    moment[b]+=np.array([weight.sum(),peel[:,1].sum(),weight@W])
                    over_order[order]+=weight.sum()
                    x=np.clip(np.log(W/s0)/log_step,0,len(nodes)-1.000001)
                    ii=x.astype(int); frac=x-ii
                    np.add.at(hist[b],ii,weight*(1-frac))
                    np.add.at(hist[b],ii+1,weight*frac)
                newray,pol=_sample_thomson(pol,ray,rng)
                theta+=1.-np.sum(ray*newray,axis=1)
                ray=newray
            max_order=max(max_order,order)
        I,Q,M=moment.sum(axis=0)
        np.testing.assert_allclose(hist.sum(),I,rtol=1e-12)
        mean_w=M/I
        full_hist=hist.sum(axis=0)
        actual=_mixture_width(nodes,full_hist,sigma)
        coarse_hist=full_hist[::2].copy()
        coarse_hist[:-1]+=full_hist[1::2]/2;coarse_hist[1:]+=full_hist[1::2]/2
        coarse=_mixture_width(nodes[::2],coarse_hist,sigma)
        assert abs(coarse/actual-1)<1e-5
        # Ratio jackknife retains the covariance between flux, signed Q, and the angular action.
        loo=(moment.sum(axis=0)-moment).T
        jack=100*loo[1]/loo[0]
        eq=sigma*fm2.SQRT_8LN2*np.sqrt(mean_w)
        loo_fwhm=np.array([_mixture_width(nodes,full_hist-bh,sigma) for bh in hist])
        tail_fraction=0.  # No path was truncated; all higher-order intensities were explicitly sampled.
        assert tail_fraction<.05 and max_order<order_guard and 0<actual<eq
        out[f"tau_b={tb:.1f}"]={"tau_b":tb,"mean_Theta_plus_s0":float(mean_w),
            "rms_thermal_Te1e4_kms":float(eq/fm2.SQRT_8LN2),"fwhm_gaussian_equiv_Te1e4_kms":float(eq),
            "fwhm_actual_mixture_Te1e4_kms":actual,"mixture_fwhm_jackknife_se_kms":float(np.std(loo_fwhm,ddof=0)*np.sqrt(batches-1)),
            "P_lin_60deg_pct":float(100*abs(Q/I)),"P_lin_60deg_signed_pct":float(100*Q/I),
            "P_lin_60deg_se_pct":float(np.std(jack,ddof=0)*np.sqrt(batches-1)),
            "escaped_intensity_per_isotropic_source":float(I/batches),"extrapolated_tail_fraction":tail_fraction,
            "explicit_fraction_above_order_65":float(over_order[66:].sum()/I),"highest_observed_order":max_order,
            "hist_resolution_relative_change":float(abs(coarse/actual-1)), "photon_batches":batches,"photons_per_batch":size}
        print("Cavity",tb,max_order,round(actual),round(eq),flush=True)
    return out


if __name__ == "__main__":
    fm2.verify_frozen_protocol()
    print("=== Running pipeline baseline: Exact Competing-Rate 1D E_3 Slab & Cavity Real FWHM ===")
    slab_res = run_exact_competing_1d_slab_sweep()
    cav_res = run_baffled_cavity_actual_fwhm()
    check=json.loads((WORKSPACE/"data/transport/transport_closure_summary.json").read_text())
    archival={r["FWHM_thermal_Te1e4_kms"] for r in check["G3"]["G3_2_feasibility_vector_O_sweep"] if r["family"].startswith("Mechanism_B_PolarMirror")}
    assert len(archival)==1
    payload = {
        "cavity_inclination_deg":60.,"temperature_K":1.e4,
        "polar_mirror_rounded_convention_kms":archival.pop(),
        "polar_mirror_formula":"2 sqrt(2 ln 2) sqrt(2 k_B T_e / m_e) in km/s; the frozen pipeline uses a rounded 550.39 km/s fiducial.",
        "frozen_sha256_verified": fm2.EXPECTED_FROZEN_SHA256,
        "exact_competing_1d_E3_slab": slab_res,
        "phase_function_cavity":"polarized Thomson (Mueller intensity sampled through physical escape)",
        "polar_mirror_single_scatter_fwhm_eq_kms":float(fm2.SQRT_8LN2*np.sqrt(2*fm2.KB_ERG_K*1e4/fm2.ME_G)/1e5),
        "baffled_cavity_actual_thermal_width_i60": cav_res,
    }
    out_p = OUT_DIR / "competing_slab_and_cavity.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print("Saved competing slab and cavity results to", out_p)
