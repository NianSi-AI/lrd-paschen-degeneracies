"""Blind Paschen predictions in the instrument-convolved observable space.
Six ensembles propagate the frozen parameter distributions. All six ordered model
comparisons condition on detections and convolve observational errors before computing
Gaussian and empirical information, including shared cross-instrument calibration."""
from __future__ import annotations

import json
import sys
import os
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, ndtri, roots_hermitenorm
from scipy.spatial.distance import cdist
from scipy.stats import qmc

WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get('LRD_OUTPUT_ROOT', WORKSPACE))
sys.path.insert(0, str(WORKSPACE / "src"))
import forward_models as fm2

OUT_DIR = OUTPUT_ROOT / "data" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def lsf_broadened_rms(sig_int_kms: float, sig_lsf_kms: float) -> float:
    return float(np.hypot(sig_int_kms, sig_lsf_kms))


FLUX_LIMIT=.004
PLOT_FLOOR=2e-5
SNR_PA, SNR_HB=15.,12.
BASE=np.array([np.hypot(.80/SNR_HB,.035),np.hypot(.80/SNR_PA,.045),.16/np.log(10)])
CAL_DEX=(0.,.05,.10,.15)
TARGET_COUNTS=(1,2,3,5)


def gaussian_information(mu, A, nu, B):
    d=len(mu)
    delta=mu-nu
    logdet=lambda M:2*np.log(np.diag(np.linalg.cholesky(M))).sum()
    kl=.5*(np.trace(np.linalg.solve(B,A))+delta@np.linalg.solve(B,delta)-d+logdet(B)-logdet(A))
    avg=(A+B)/2
    bc=np.exp(-delta@np.linalg.solve(avg,delta)/8+(logdet(A)+logdet(B))/4-logdet(avg)/2)
    return float(kl),float(bc)


def single_target(P,Q,noise):
    p,q=P/noise,Q/noise
    def density(x,atoms):
        return logsumexp(-.5*cdist(x,atoms,"sqeuclidean"),axis=1)-np.log(len(atoms))
    kl=[]
    for seed in range(8):
        u=qmc.Sobol(p.shape[1]+1,scramble=True,seed=85191+5*seed).random_base2(12)
        x=p[(len(p)*u[:,0]).astype(int)]+ndtri(u[:,1:])
        kl.append(np.mean(np.concatenate([density(xi,p)-density(xi,q) for xi in np.array_split(x,8)])))
    g=gaussian_information(P.mean(0),np.cov(P,rowvar=False)+np.diag(noise**2),
                           Q.mean(0),np.cov(Q,rowvar=False)+np.diag(noise**2))
    bridge_result=bridge(P,Q,noise)
    return {"gaussian_KL":g[0],"gaussian_BC":g[1],"mixture_KL":float(np.mean(kl)),
            "mixture_KL_se":float(np.std(kl,ddof=1)/np.sqrt(len(kl))),"mixture_BC":bridge_result["bc"],
            "mixture_BC_se":bridge_result["se"]}


def bridge(P,Q,noise):
    # Use the normalized geometric mean of the two moment-matched Gaussians as a proposal.
    p,q=P/noise,Q/noise
    d=len(noise)
    A,B=[np.linalg.inv(np.cov(z,rowvar=False)+np.eye(d)) for z in (p,q)]
    cov=2*np.linalg.inv(A+B)
    ctr=cov@(A@p.mean(0)+B@q.mean(0))/2
    L=np.linalg.cholesky(cov)
    vals=[]
    for k in range(8):
        z=ndtri(qmc.Sobol(d,scramble=True,seed=49131+k).random_base2(13))
        x=ctr+z@L.T
        logbc=[]
        for s in range(0,len(z),512):
            sl=slice(s,s+512)
            lp,lq=[logsumexp(-.5*cdist(x[sl],m,"sqeuclidean"),axis=1)-np.log(len(m)) for m in (p,q)]
            logbc.append((lp+lq)/2+np.sum(z[sl]**2,axis=1)/2+np.log(np.diag(L)).sum())
        vals.append(np.exp(logsumexp(np.concatenate(logbc))-np.log(len(z))))
    # By positivity, the geometric mean of mixtures is bounded between products of paired kernels.
    bij=np.exp(-cdist(p,q,"sqeuclidean")/8)
    lo=bij.mean()
    hi=min(1.,bij.sum()/np.sqrt(len(p)*len(q)))
    est,se=np.mean(vals),np.std(vals,ddof=1)/np.sqrt(len(vals))
    assert lo<=est+5*se and est-5*se<=hi
    return {"bc":est,"se":se,"rigorous_lo_hi":[lo,hi]}



def shared_log_evidence(obs,atoms,shifts,weights):
    """Integrate the product of per-target empirical densities over one normal calibration offset."""
    count,n,_=obs.shape
    flat=obs.reshape(-1,3)
    query=flat[:,2,None]-shifts
    # Factor the two width kernels. Cubic interpolation of log density along log flux
    # avoids constructing an exponential-size Cartesian product of the empirical ensembles.
    step=.003
    axis=np.arange(query.min()-3*step,query.max()+4*step,step)
    lk=-.5*((atoms[:,2,None]-axis)/BASE[2])**2
    colmax=lk.max(0)
    kernel=np.exp(lk-colmax)
    lw=-.5*cdist(flat[:,:2]/BASE[:2],atoms[:,:2]/BASE[:2],"sqeuclidean")
    rowmax=lw.max(1)
    values=np.exp(lw-rowmax[:,None])@kernel
    assert np.all(values>0)
    logp_grid=np.log(values)+rowmax[:,None]+colmax-np.log(len(atoms))
    pos=(query-axis[0])/step
    j=pos.astype(int); u=pos-j
    rr=np.arange(len(flat))[:,None]
    logp=(-u*(u-1)*(u-2)*logp_grid[rr,j-1]/6
          +(u+1)*(u-1)*(u-2)*logp_grid[rr,j]/2
          -(u+1)*u*(u-2)*logp_grid[rr,j+1]/2
          +(u+1)*u*(u-1)*logp_grid[rr,j+2]/6)
    partial=np.cumsum(logp.reshape(count,n,len(shifts)),axis=1)[:,np.array(TARGET_COUNTS)-1]
    return logsumexp(partial+np.log(weights),axis=2)


def shared_gaussian(P,Q,n,cal):
    mean_p,mean_q=P.mean(0),Q.mean(0)
    A,B=[np.cov(rows,rowvar=False)+np.diag(BASE**2) for rows in (P,Q)]
    shared=np.kron(np.ones((n,n)),np.diag([0.,0.,cal**2]))
    return gaussian_information(np.tile(mean_p,n),np.kron(np.eye(n),A)+shared,
                                np.tile(mean_q,n),np.kron(np.eye(n),B)+shared)[0]


def multiple_targets(P,Q,single,cal=.10):
    nmax=max(TARGET_COUNTS)
    nodes,w=roots_hermitenorm(96);w/=np.sqrt(2*np.pi)
    more,ww=roots_hermitenorm(160);ww/=np.sqrt(2*np.pi)
    means=[]; quadrature_error=0.
    for k in range(8):
        u=qmc.Sobol(4*nmax+1,scramble=True,seed=293101+k).random_base2(10)
        draw=u[:,:-1].reshape(-1,nmax,4)
        obs=P[(draw[:,:,0]*len(P)).astype(int)]+BASE*ndtri(draw[:,:,1:])
        obs[:,:,2]+=cal*ndtri(u[:,[-1]])
        parts=[]
        for i,block in enumerate(np.array_split(obs,16)):
            val=shared_log_evidence(block,P,cal*nodes,w)-shared_log_evidence(block,Q,cal*nodes,w)
            if i==k==0:
                ref=shared_log_evidence(block,P,cal*more,ww)-shared_log_evidence(block,Q,cal*more,ww)
                quadrature_error=float(np.max(abs(val-ref)))
            parts.append(val)
        means.append(np.concatenate(parts).mean(0))
    avg=np.mean(means,axis=0); se=np.std(means,axis=0,ddof=1)/np.sqrt(len(means))
    assert quadrature_error < .01, quadrature_error
    assert abs(avg[0]-single["mixture_KL"]) < 8*np.hypot(se[0],single["mixture_KL_se"])+.01
    out={}
    for i,n in enumerate(TARGET_COUNTS):
        g=shared_gaussian(P,Q,n,cal)
        if n==1: np.testing.assert_allclose(g,single["gaussian_KL"],rtol=1e-12)
        out[str(n)]={"gaussian_shared_KL":g,"gaussian_independent_KL":n*single["gaussian_KL"],
                     "mixture_shared_KL":single["mixture_KL"] if n==1 else float(avg[i]),
                     "mixture_shared_se":single["mixture_KL_se"] if n==1 else float(se[i]),
                     "mixture_independent_KL":n*single["mixture_KL"],
                     "mixture_independent_numeric_se":n*single["mixture_KL_se"]}
    return {"by_target_count":out,"max_logratio_change_96_vs_160_nodes":quadrature_error,
            "single_target_joint_quadrature_check":float(avg[0])}


def generate_paschen_ensembles(n_draws: int = 300) -> dict:
    sig_nir, sig_mir = fm2.LSF_NIR_KMS, fm2.LSF_MIR_KMS

    ensembles = {
        "S_Cocoon_LTE": [],
        "S_Cocoon_LTE_cbar1": [],
        "S_Cocoon_FF": [],
        "V_Funnel_Virial": [],
        "V_Funnel_Powerlaw": [],
        "SV_Detached_Screen": [],
    }

    # 1-3. S_Cocoon draws (paired random draws across LTE, LTE_cbar1, and FF for zero MC-variance bias.):
    rng_s = np.random.default_rng(2026112625)
    for _ in range(n_draws):
        tau_es = float(2.45 * (10.0 ** rng_s.normal(0.0, 0.032)))
        T_e = float(10.0 ** rng_s.uniform(np.log10(7500.0), np.log10(19000.0)))
        sig0 = float(rng_s.uniform(160.0, 280.0))
        eps_c = float(10.0 ** rng_s.uniform(np.log10(0.025), np.log10(0.16)))
        x_hm = float(rng_s.choice([0.0, 0.0, 0.25, 0.55]))
        D0 = float(rng_s.uniform(7.5, 16.0))
        paa0 = float(rng_s.uniform(0.336, 0.75))
        pab0 = 0.485 * paa0

        for key, omode, ucb, xh_use in (
            ("S_Cocoon_LTE", "HI_LTE_bf_ff", True, x_hm),
            ("S_Cocoon_LTE_cbar1", "HI_LTE_bf_ff", False, x_hm),
            ("S_Cocoon_FF", "HI_ff_only", True, 0.0),
        ):
            m = fm2.model_S_cocoon(
                tau_es=tau_es, T_e=T_e, sigma_0_kms=sig0, eps_cont_hb=eps_c, x_hminus=xh_use,
                D0_src=D0, paa0_over_hb0=paa0, pab0_over_hb0=pab0,
                opacity_mode=omode, use_exact_cbar=ucb,
            )
            st = m["stats"]
            sb, sa = lsf_broadened_rms(st["sigma_Hb_kms"], sig_nir), lsf_broadened_rms(st["sigma_Ha_kms"], sig_nir)
            spa, spb = lsf_broadened_rms(st["sigma_Paa_kms"], sig_mir), lsf_broadened_rms(st["sigma_Pab_kms"], sig_nir)
            f_rat = st["F_Paa"] / max(st["F_Ha"], 1e-300)
            ensembles[key].append({
                "R_ba": sb / sa, "R_paa_a": spa / sa, "R_pab_a": spb / sa,
                "F_Paa_over_F_Ha": f_rat, "D_wing_over_core": st["D_wing_over_core"],
                "detected_3sig_MIRI": bool(f_rat >= FLUX_LIMIT),
            })

    # 4. V_Funnel draws (paired across Dr_only primary and powerlaw check):
    rng_v = np.random.default_rng(2026112626)
    for _ in range(n_draws):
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
        for key, cm in (("V_Funnel_Virial", "Dr_only"), ("V_Funnel_Powerlaw", "powerlaw")):
            m = fm2.model_V_virial_funnel(
                v_K_in_kms=vk, incl_deg=inc, r_out_over_r_in=rout,
                gamma_hb=gam_hb, gamma_ha=gam_ha, gamma_paa=gam_paa, gamma_pab=gam_pab,
                beta_turb=bturb, D_inner=3.4, D_outer=d_out, paa0_over_hb0=paa0, pab0_over_hb0=pab0, clean_mode=cm,
            )
            st = m["stats"]
            sb, sa = lsf_broadened_rms(st["sigma_Hb_kms"], sig_nir), lsf_broadened_rms(st["sigma_Ha_kms"], sig_nir)
            spa, spb = lsf_broadened_rms(st["sigma_Paa_kms"], sig_mir), lsf_broadened_rms(st["sigma_Pab_kms"], sig_nir)
            f_rat = st["F_Paa"] / max(st["F_Ha"], 1e-300)
            ensembles[key].append({
                "R_ba": sb / sa, "R_paa_a": spa / sa, "R_pab_a": spb / sa,
                "F_Paa_over_F_Ha": f_rat, "D_wing_over_core": st["D_wing_over_core"],
                "detected_3sig_MIRI": bool(f_rat >= FLUX_LIMIT),
            })

    # 5. SV_Detached_Screen draws (symmetrically varying paa0_over_hb0 in [0.336, 0.75].):
    rng_sv = np.random.default_rng(2026112627)
    for _ in range(n_draws):
        tau_es = float(2.25 * (10.0 ** rng_sv.normal(0.0, 0.035)))
        T_e = float(10.0 ** rng_sv.uniform(np.log10(9000.0), np.log10(16000.0)))
        sig_g = float(rng_sv.uniform(190.0, 360.0))
        thb = float(10.0 ** rng_sv.uniform(np.log10(2.5), np.log10(15.0)))
        eps4 = float(rng_sv.uniform(0.03, 0.15))
        D0 = float(rng_sv.uniform(2.9, 4.8))
        paa0 = float(rng_sv.uniform(0.336, 0.75))
        pab0 = 0.485 * paa0
        m = fm2.model_SV_conversion_hybrid(
            tau_es=tau_es, T_e=T_e, sigma_gas_kms=sig_g, tau_hb0=thb, eps_th4=eps4,
            D0_src=D0, paa0_over_hb0=paa0, pab0_over_hb0=pab0, use_exact_cbar=True,
        )
        st = m["stats"]
        sb, sa = lsf_broadened_rms(st["sigma_Hb_kms"], sig_nir), lsf_broadened_rms(st["sigma_Ha_kms"], sig_nir)
        spa, spb = lsf_broadened_rms(st["sigma_Paa_kms"], sig_mir), lsf_broadened_rms(st["sigma_Pab_kms"], sig_nir)
        f_rat = st["F_Paa"] / max(st["F_Ha"], 1e-300)
        ensembles["SV_Detached_Screen"].append({
            "R_ba": sb / sa, "R_paa_a": spa / sa, "R_pab_a": spb / sa,
            "F_Paa_over_F_Ha": f_rat, "D_wing_over_core": st["D_wing_over_core"],
            "detected_3sig_MIRI": bool(f_rat >= FLUX_LIMIT),
        })

    summaries = {}
    for k, recs in ensembles.items():
        rba = np.array([r["R_ba"] for r in recs])
        rpa = np.array([r["R_paa_a"] for r in recs])
        rpb = np.array([r["R_pab_a"] for r in recs])
        fr = np.array([r["F_Paa_over_F_Ha"] for r in recs])
        det = np.array([r["detected_3sig_MIRI"] for r in recs])
        assert np.sum(det)>=5, "Increase draws before estimating conditional predictive measures"
        use_m=det
        summaries[k] = {
            "n_draws": len(recs),
            "detection_rate_deep_MIRI": float(np.mean(det)),
            "F_Paa_over_F_Ha_median_ci90": np.quantile(fr, [0.5, 0.05, 0.95]).tolist(),
            "R_beta_alpha_median_ci90": np.quantile(rba, [0.5, 0.05, 0.95]).tolist(),
            "R_Paa_alpha_all_median_ci90": np.quantile(rpa, [0.5, 0.05, 0.95]).tolist(),
            "R_Paa_alpha_detected_median_ci90": np.quantile(rpa[use_m], [0.5, 0.05, 0.95]).tolist(),
            "R_Pab_alpha_all_median_ci90": np.quantile(rpb, [0.5, 0.05, 0.95]).tolist(),
            "mean_2d_ba_paa_detected": [float(np.mean(rba[use_m])), float(np.mean(rpa[use_m]))],
            "cov_2d_ba_paa_detected": np.cov(np.vstack([rba[use_m], rpa[use_m]])).tolist(),
            "mean_3d_ba_paa_logF_detected": [float(np.mean(rba[use_m])), float(np.mean(rpa[use_m])), float(np.mean(np.log10(np.maximum(fr[use_m], 1e-10))))],
            "cov_3d_ba_paa_logF_detected": np.cov(np.vstack([rba[use_m], rpa[use_m], np.log10(np.maximum(fr[use_m], 1e-10))])).tolist(),
            "samples": recs,
        }

    # Exact 2D and 3D Gaussian KL divergence & Bhattacharyya coefficient at S/N(Pa_a)=15, S/N(Hb)=12:
    obs_cov_2d = np.diag([(0.80 / 12.0) ** 2 + 0.035 ** 2, (0.80 / 15.0) ** 2 + 0.045 ** 2])
    # Flux-ratio log10 uncertainty at S/N(Pa_a)=15 + 15% cross-instrument NIRSpec/MIRI flux calibration floor:
    obs_cov_3d = np.diag([(0.80 / 12.0) ** 2 + 0.035 ** 2, (0.80 / 15.0) ** 2 + 0.045 ** 2, (0.16 / np.log(10.0)) ** 2])

    def kl_and_bc(m1, C1, m2, C2, obs_cov):
        m1, m2 = np.asarray(m1), np.asarray(m2)
        C1t, C2t = np.asarray(C1) + obs_cov, np.asarray(C2) + obs_cov
        inv3 = np.linalg.inv(C2t)
        _, ld1 = np.linalg.slogdet(C1t)
        _, ld2 = np.linalg.slogdet(C2t)
        dm = m2 - m1
        d = len(m1)
        kl = 0.5 * float(np.trace(inv3 @ C1t) + dm @ inv3 @ dm - d + (ld2 - ld1))
        Cm = 0.5 * (C1t + C2t)
        _, ldm = np.linalg.slogdet(Cm)
        db = 0.125 * float(dm @ np.linalg.solve(Cm, dm)) + 0.5 * (ldm - 0.5 * (ld1 + ld2))
        return kl, float(np.exp(-db))

    pairs = [
        ("S_LTE_vs_V", "S_Cocoon_LTE", "V_Funnel_Virial"),
        ("S_LTE_cbar1_vs_V", "S_Cocoon_LTE_cbar1", "V_Funnel_Virial"),
        ("S_FF_vs_V", "S_Cocoon_FF", "V_Funnel_Virial"),
        ("SV_vs_V", "SV_Detached_Screen", "V_Funnel_Virial"),
        ("SV_vs_S_LTE", "SV_Detached_Screen", "S_Cocoon_LTE"),
        ("S_LTE_vs_V_powerlaw", "S_Cocoon_LTE", "V_Funnel_Powerlaw"),
    ]
    kl_2d, kl_3d = {}, {}
    for pname, k1, k2 in pairs:
        k2v, bc2 = kl_and_bc(summaries[k1]["mean_2d_ba_paa_detected"], summaries[k1]["cov_2d_ba_paa_detected"],
                             summaries[k2]["mean_2d_ba_paa_detected"], summaries[k2]["cov_2d_ba_paa_detected"], obs_cov_2d)
        k3v, bc3 = kl_and_bc(summaries[k1]["mean_3d_ba_paa_logF_detected"], summaries[k1]["cov_3d_ba_paa_logF_detected"],
                             summaries[k2]["mean_3d_ba_paa_logF_detected"], summaries[k2]["cov_3d_ba_paa_logF_detected"], obs_cov_3d)
        kl_2d[pname] = {"D_KL_nats": k2v, "Bhattacharyya_overlap": bc2, "N_for_logBF_gt_5": int(np.ceil(5.0 / max(k2v, 1e-6)))}
        kl_3d[pname] = {"D_KL_nats": k3v, "Bhattacharyya_overlap": bc3, "N_for_logBF_gt_5": int(np.ceil(5.0 / max(k3v, 1e-6)))}

    detected={k:np.array([[r["R_ba"],r["R_paa_a"],np.log10(r["F_Paa_over_F_Ha"])] for r in s["samples"] if r["detected_3sig_MIRI"]])
              for k,s in summaries.items()}
    info={}; shared={}
    for name,left,right in pairs:
        P,Q=detected[left],detected[right]
        two=single_target(P[:,:2],Q[:,:2],BASE[:2])
        calibration={}
        for dex in CAL_DEX:
            noise=BASE.copy();noise[2]=np.hypot(noise[2],dex)
            calibration[f"{dex:.2f}"]=single_target(P,Q,noise)
        info[name]={"detected_counts":[len(P),len(Q)],"2D":two,"3D_calibration":calibration}
        np.testing.assert_allclose([two["gaussian_KL"],calibration["0.00"]["gaussian_KL"]],
            [kl_2d[name]["D_KL_nats"],kl_3d[name]["D_KL_nats"]],rtol=1e-12)
        shared[name]=multiple_targets(P,Q,calibration["0.10"])
        print("M4 measures",name,flush=True)
    np.testing.assert_allclose(gaussian_information(np.zeros(3),np.eye(3),np.zeros(3),np.eye(3)),[0,1],atol=1e-13)
    ff=summaries["S_Cocoon_FF"]; vir=summaries["V_Funnel_Virial"]; lte=summaries["S_Cocoon_LTE"]
    display_snr_hbeta=10.
    annotations={"display_SNR_Hbeta":display_snr_hbeta,"SNR_Hbeta":SNR_HB,"SNR_Paa":SNR_PA,"err_Rba_SNR12":BASE[0],
                 "err_Rba_SNR10":float(np.hypot(.8/display_snr_hbeta,.035)),"err_RPaa_SNR15":BASE[1],
                 "sigma_log_flux_base_dex":BASE[2],"detection_flux_ratio":FLUX_LIMIT,"plot_floor_flux_ratio":PLOT_FLOOR,
                 "ff_censored_percent":100*(1-ff["detection_rate_deep_MIRI"]),
                 "virial_R_Pab_median":vir["R_Pab_alpha_all_median_ci90"][0],
                 "SV_flux_median":summaries["SV_Detached_Screen"]["F_Paa_over_F_Ha_median_ci90"][0],
                 "virial_to_lte_median_flux":vir["F_Paa_over_F_Ha_median_ci90"][0]/lte["F_Paa_over_F_Ha_median_ci90"][0],
                 "single_target_calibration_dex":CAL_DEX,"shared_calibration_dex":.10,
                 "joint_target_counts":TARGET_COUNTS}
    return {
        "frozen_sha256_verified": fm2.EXPECTED_FROZEN_SHA256,
        "ensembles": summaries, "phase_function":fm2.PHASE_FUNCTION,
        "conditional_information":info,"shared_zero_point_information":shared,"plot_statistics":annotations,
        "KL_definition":"E_P[ln p - ln q] per detected target; Sobol empirical mixtures with source noise; shared calibration integrated over one common Gaussian zero point",
        "two_dim_posterior_predictive_KL_SNR15": kl_2d,
        "three_dim_with_flux_KL_SNR15": kl_3d,
    }


if __name__ == "__main__":
    fm2.verify_frozen_protocol()
    print("=== Running pipeline baseline: Conditional Paschen Ensembles ===")
    res = generate_paschen_ensembles(n_draws=300)
    for k, s in res["ensembles"].items():
        print(f"  {k:20s} | det={s['detection_rate_deep_MIRI']:.2f} | F_Paa/Ha={s['F_Paa_over_F_Ha_median_ci90'][0]:.4f} | R_ba={s['R_beta_alpha_median_ci90'][0]:.3f} | R_Paa_det={np.round(s['R_Paa_alpha_detected_median_ci90'],3).tolist()} | R_Pab={s['R_Pab_alpha_all_median_ci90'][0]:.3f}")
    print("\n  2D (R_ba, R_Paa) KL at S/N=15:", {k: round(v["D_KL_nats"], 2) for k, v in res["two_dim_posterior_predictive_KL_SNR15"].items()})
    print("  3D (+log F_Paa/Ha) KL at S/N=15:", {k: round(v["D_KL_nats"], 2) for k, v in res["three_dim_with_flux_KL_SNR15"].items()})
    out_path = OUT_DIR / "paschen_baseline_results.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print("Saved Paschen forecast results to", out_path)
