"""Population covariance and native-pixel velocity-window checks under the frozen design.
M1 profiles covariance cones, calibrates fixed-design nulls, and bounds optical-depth
scatter under thermal correlations. M2 fits the two competing Gaussian line profiles
on the same real and simulated pixels and exports the three-observable coverage."""
from __future__ import annotations

import csv
import json
import sys
import os
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, curve_fit, minimize, least_squares
from scipy.special import expit
from scipy.optimize import linprog, nnls
from scipy.stats import chi2
from concurrent.futures import ProcessPoolExecutor

WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get('LRD_OUTPUT_ROOT', WORKSPACE))
P2_RELEASE = WORKSPACE
P2_MASTER_CSV = WORKSPACE / "data" / "jwst" / "jwst_master_catalog.csv"

sys.path.insert(0, str(WORKSPACE / "src"))
sys.path.insert(0, str(WORKSPACE / "src"))

import forward_models as fm2
import phase2_cumulative_moments as p2m

OUT_DIR = OUTPUT_ROOT / "data" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fit_single_gaussian_fwhm(v: np.ndarray, profile: np.ndarray) -> float:
    p = profile / np.max(profile)
    p_norm = profile / np.sum(profile)
    sig0 = float(np.sqrt(np.sum(p_norm * (v ** 2))))
    popt, _ = curve_fit(lambda x, a, s: a * np.exp(-0.5 * (x / s) ** 2), v, p, p0=[1.0, sig0], bounds=([0.1, 50.0], [5.0, 5000.0]))
    return float(fm2.SQRT_8LN2 * popt[1])


def eval_model_S_fwhm_and_fesc(tau_es: float, T_e: float, eps_hb: float, sigma_0: float = 180.0):
    m = fm2.model_S_cocoon(tau_es=tau_es, T_e=T_e, sigma_0_kms=sigma_0, eps_cont_hb=eps_hb, D0_src=12.0, use_exact_cbar=True)
    fwhm_sg = fit_single_gaussian_fwhm(m["v_kms"], m["profiles"]["Ha"])
    return fwhm_sg, m["stats"]["sigma_Ha_kms"], m["f_esc"]["Ha"]


class Projection:
    def __init__(self,J,cap):
        self.A=(J*cap)/np.array([.05,.25])[:,None]
        self.cap=cap
        self.singular=not np.any(J[1])
        if self.singular:return
        self.inv=np.linalg.inv(self.A)
        self.V=np.array([np.outer(a,a).ravel() for a in self.A.T])
        self.cross=(np.outer(self.A[:,0],self.A[:,1])+np.outer(self.A[:,1],self.A[:,0])).ravel()
        self.faces=[np.linalg.pinv(np.column_stack([self.V[1-i],self.cross])) for i in range(2)]

    def fit(self,y,return_witness=False):
        A=self.A
        if self.singular:
            cap=np.sum(abs(A[0]))
            v=np.clip(y[0,0],0,cap**2)
            w=np.sign(A[0])*np.sqrt(v)/cap if cap else np.zeros(2)
            x=np.outer(w,w)
            val=np.sum((A@x@A.T-y)**2)
            return (val,x*np.outer(self.cap,self.cap)) if return_witness else val
        x=self.inv@y@self.inv.T
        if np.linalg.eigvalsh(x).min()>=0 and x.diagonal().max()<=1:
            return (0.,x*np.outer(self.cap,self.cap)) if return_witness else 0.
        candidates=[np.zeros((2,2))]
        flat=y.ravel()
        cross=self.cross
        def matrix(u,v,c):
            return np.array([[u,c],[c,v]])
        c=np.clip(cross@(flat-self.V.sum(0))/(cross@cross),-1,1)
        candidates.append(matrix(1,1,c))
        for i,face in enumerate(self.faces):
            v,c=face@(flat-self.V[i])
            if c*c<=v<=1: candidates.append(matrix(1,v,c) if i==0 else matrix(v,1,c))
            # Rank one with i-th variance fixed at its ceiling, t=(1,t1), |t1|<=1.
            a,b,offset=self.V[1-i],cross,self.V[i]-flat
            coef=[2*(a@a),3*(a@b),b@b+2*(a@offset),b@offset]
            roots=[r.real for r in np.roots(coef) if abs(r.imag)<1e-8 and abs(r.real)<1.]
            for u in [-1.,1.,*roots]:
                t=np.array([1.,u]) if i==0 else np.array([u,1.])
                candidates.append(np.outer(t,t))
        ev,vec=np.linalg.eigh(y)
        for e,u in zip(ev,vec.T):
            if e>0:
                t=self.inv@u*np.sqrt(e)
                if max(abs(t))<=1: candidates.append(np.outer(t,t))
        cs=np.stack(candidates)
        val=np.sum((A@cs@A.T-y)**2,axis=(1,2)); b=np.argmin(val)
        return (val[b],cs[b]*np.outer(self.cap,self.cap)) if return_witness else val[b]


def fit_likelihood(h,y,errors,J,bounds,profile):
    X=np.c_[np.ones(len(h)),h-h.mean()]
    design=np.zeros((len(h),2,4))
    design[:,0,:2]=X;design[:,1,2:]=X
    ols=np.linalg.lstsq(X,y,rcond=None)[0].T.ravel()
    def nll(par):
        a,b,rho=par
        sx=np.array([[a*a,rho*a*b],[rho*a*b,b*b]])
        cov=np.tile(J@sx@J.T,(len(y),1,1))
        cov[:,0,0]+=errors[:,0]**2
        cov[:,1,1]+=errors[:,1]**2
        inv=np.linalg.inv(cov)
        if profile:
            wt=design.transpose(0,2,1)@inv
            beta=np.linalg.solve((wt@design).sum(0),np.einsum("nij,nj->i",wt,y))
        else:
            beta=ols
        res=y-np.einsum("nij,j->ni",design,beta)
        return .5*(len(y)*2*np.log(2*np.pi)+np.linalg.slogdet(cov)[1].sum()+np.einsum("ni,nij,nj",res,inv,res))
    fits=[]
    for rho in (-.98,0.,.9):
        p0=[.05,.10,rho]
        f=minimize(nll,p0,method="Nelder-Mead",bounds=[(0,bounds[0]),(0,bounds[1]),(-1,1)],
                   options={"xatol":3e-10,"fatol":1e-9,"maxiter":2000})
        fits.append((-f.fun,f.x))
    return max(fits,key=lambda x:x[0])


def locally_calibrate(S, meas, J, h, errors, seed, n_boot=5000):
    """Plug-in null with fixed design, individual pixel errors and a newly fitted covariance at every T cap."""
    scale=np.array([.05,.25]); outer=np.outer(scale,scale)
    target=(S-meas)/outer
    rng=np.random.default_rng(seed)
    latent=rng.normal(size=(n_boot,len(h),2))
    error=rng.normal(size=latent.shape)*errors
    X=np.c_[np.ones(len(h)),h-h.mean()]
    residual=np.eye(len(h))-X@np.linalg.pinv(X)
    latent=residual@latent; error=residual@error
    cache={}
    def evaluate(Tcap):
        Tcap=float(Tcap)
        if Tcap in cache:return cache[Tcap]
        cap=np.array([.50,Tcap])
        proj=Projection(J,cap)
        d,sx=proj.fit(target,True)
        cov=J@sx@J.T
        eig,U=np.linalg.eigh(cov)
        root=(U*np.sqrt(np.maximum(eig,0)))@U.T
        yy=latent@root.T+error
        sim=(yy.transpose(0,2,1)@yy/(len(h)-2)-meas)/outer
        if proj.singular:
            ceiling=np.sum(abs(proj.A[0]))**2
            vals=sim[:,1,1]**2+2*sim[:,0,1]**2+(sim[:,0,0]-np.clip(sim[:,0,0],0,ceiling))**2
        else:
            vals=np.array([proj.fit(v) for v in sim])
        q=float(np.quantile(vals,.975))
        row={"T_cap_dex":Tcap,"d2":float(d),"q975":q,"p":float((1+np.count_nonzero(vals>=d))/(1+n_boot)),
             "sigma_x":sx.tolist(),"predicted":(cov+meas).tolist()}
        cache[Tcap]=row
        return row
    base=evaluate(.15)
    fixed=lambda x: Projection(J,np.array([.50,x])).fit(target)-base["q975"]
    def crossing(fn):
        mesh=(.05,.10,.15,.20,.30,.50,1.,2.,5.)
        last=mesh[0];prev=fn(last)
        for current in mesh[1:]:
            value=fn(current)
            if prev>0 and value<=0:return float(brentq(fn,last,current,xtol=2e-5))
            last,prev=current,value
        return None
    if np.all(J[1]==0):
        fixed_cross=local_cross=None
        for x in (.10,.20,.30,.50):evaluate(x)
    else:
        fixed_cross=crossing(fixed)
        def gap(x):
            r=evaluate(x)
            return r["d2"]-r["q975"]
        local_cross=crossing(gap)
        if local_cross is not None:
            r=evaluate(local_cross)
            assert abs(r["d2"]-r["q975"])<1e-3
    curve={}
    for Tcap in (.10,.15,.20,.30,.50):
        r=evaluate(Tcap)
        curve[f"sigma_T_max={Tcap:.2f}dex"]={"d2_cone":r["d2"],"Sigma_x_hat":r["sigma_x"],"Sigma_pred":r["predicted"],
                                             "local_p":r["p"],"local_q975":r["q975"]}
    return {"J_matrix":J.tolist(),"prior_sensitivity_curve":curve,"d2_obs_0p15dex":base["d2"],
            "crit975_5000boot":base["q975"],"calibrated_p_value_5000boot":base["p"],"critical_sigma_T_max_dex":local_cross,
            "critical_fixed_reference_dex":fixed_cross,"Sigma_pred_exact_0p15dex":base["predicted"],
            "tau_cap_dex":.50,"n_boot":n_boot,"calibration_trials":sorted(cache.values(),key=lambda r:r["T_cap_dex"]),
            "meaning":"One prespecified Jacobian, fitted null, covariance caps and fixed design; no grid-wide p for an external-screen family."}


def _gls_noise_folds(h,y,errors,z,matrices,source_ids):
    tr=np.where(z<=5.5)[0]; order=tr[np.argsort(h[tr])]
    splits=[("high_z",tr,np.where(z>5.5)[0])]+[(f"cv{f}",order[np.arange(len(order))%5!=f],order[np.arange(len(order))%5==f]) for f in range(5)]
    out={}
    for key,train,test in splits:
        X=np.c_[np.ones(len(h)),h-h[train].mean()]
        residual=y-X@np.linalg.lstsq(X[train],y[train],rcond=None)[0]
        S=residual[train].T@residual[train]/(len(train)-2)
        M=np.diag((errors[train]**2).mean(0))
        scores={}
        for label,J,cap in matrices:
            fit=fm2.psd_covariance_cone_distance(S,M,J,np.array([.05,.25])**2,np.array(cap))
            common=J@fit["Sigma_x_hat"]@J.T
            def ll(e):
                C=common+np.diag(e**2)
                return C
            individual=np.array([ll(e) for e in errors[test]])
            group=np.broadcast_to(ll(np.sqrt((errors[test]**2).mean(0))),individual.shape)
            rt=residual[test]
            def log_density(cov):
                return -.5*(np.linalg.slogdet(cov)[1]+(rt*np.linalg.solve(cov,rt[:,:,None])[:,:,0]).sum(1)+2*np.log(2*np.pi))
            scores[label]=np.column_stack((log_density(group),log_density(individual)))
        per_source={k:scores["V"]-scores[k] for k in ("cosp","ext2")}
        out[key]={"Ntrain":len(train),"Ntest":len(test),"training_h_mean":float(h[train].mean()),
                  "group_and_individual_delta_V_cosp":per_source["cosp"].sum(0).tolist(),
                  "group_and_individual_delta_V_ext2":per_source["ext2"].sum(0).tolist(),
                  "per_source_log_scores":{source_ids[idx]:{family:{"group_error":values[j,0],"individual_error":values[j,1]}
                                                for family,values in scores.items()} for j,idx in enumerate(test)}}
    return out


def joint_optical_depth_bounds(J,h,y,errors,width_limit,temp_cap=.15,tau_cap=.50):
    """Sharp PSD support under upper variance constraints; an independent T residual can only raise every variance."""
    X=np.c_[np.ones(len(h)),h-h.mean()]
    directions=[np.array([1.,0.]),np.array([0.,1.]),np.array([20.,4.]),np.array([20.,-4.])]
    if abs(np.linalg.det(J))>1e-9: directions.append(np.linalg.inv(J)[0])
    limits=[]
    # Each profiled standardized residual sum of squares is chi-square with N-2 dof under its trial intrinsic variance.
    threshold=chi2.ppf(.05/len(directions),len(h)-2)
    for d in directions:
        y_d=y@d
        var_noise=errors**2@(d*d)
        def residual(s):
            w=1/np.sqrt(var_noise+s*s)
            beta=np.linalg.lstsq(w[:,None]*X,w*y_d,rcond=None)[0]
            return np.sum((w*(y_d-X@beta))**2)-threshold
        hi=max(2.,2*np.std(y_d))
        while residual(hi)>0:hi*=2
        limits.append(brentq(residual,0,hi) if residual(0)>0 else 0.)
    A=np.array(directions)@J
    def support(aa,bb):
        both=np.vstack((aa,-aa)); bb=np.tile(bb,2)
        solved=linprog([-1.,0.],A_ub=both,b_ub=bb,bounds=[(0,tau_cap),(-temp_cap,temp_cap)],method="highs")
        assert solved.success
        x=solved.x
        assert np.all(both@x<=bb+1e-8)
        dual=bb@solved.ineqlin.marginals+np.array([tau_cap,temp_cap])@solved.upper.marginals+np.array([0,-temp_cap])@solved.lower.marginals
        assert abs(dual-solved.fun)<1e-8
        return {"upper_dex":float(x[0]),"sigma_x_witness":np.outer(x,x).tolist(),"dual_gap":float(abs(dual-solved.fun))}
    width_only=min(tau_cap,(width_limit+abs(J[0,1])*temp_cap)/abs(J[0,0]))
    check=support(J[:1],[width_limit])
    assert abs(width_only-check["upper_dex"])<1e-9
    return {"pure_tau_upper_dex":float(width_limit/abs(J[0,0])),"width_only_worst":check,
            "joint_given_width_limit":support(np.vstack((A,J[0])),np.r_[limits,width_limit]),
            "joint_simultaneous_95":support(A,limits),
            "directions_wq":np.asarray(directions).tolist(),"simultaneous_directional_upper_sigmas":limits,
            "confidence":"Gaussian linear mean with independent known per-source measurement proxies; Bonferroni simultaneous one-sided variances. The additional legacy resampled width limit is a separate conditional constraint."}


def run_m1_population() -> dict:
    with P2_MASTER_CSV.open() as f:
        clean = [r for r in csv.DictReader(f) if r["cont_qc_pass"] == "True"]
    assert len(clean) == 40
    assert len({r["dedup_id"] for r in clean}) == 40

    ln10 = np.log(10.0)
    h = np.array([float(r["log_lha"]) for r in clean])
    w = np.array([np.log10(float(r["FWHM_sg"])) for r in clean])
    q = np.array([np.log10(float(r["ew0_ha_aa"])) for r in clean])
    z = np.array([float(r["z_fit"]) for r in clean])
    snr = np.array([float(r["snr_broad"]) for r in clean])
    log_c = np.array([float(r["log_c6563"]) for r in clean])
    ew_meas = np.array([float(r["eW_core_kms"]) / (max(float(r["W_core_kms"]), 100.0) * ln10) for r in clean])
    eq_meas = np.sqrt((1.0 / np.maximum(snr, 3.0)) ** 2 + 0.04 ** 2) / ln10
    Sigma_meas = np.diag([float(np.mean(ew_meas ** 2)), float(np.mean(eq_meas ** 2))])

    def cond_cov(mask: np.ndarray) -> dict:
        hm, wm, qm = h[mask], w[mask], q[mask]
        nm = int(mask.sum())
        X = np.column_stack([np.ones(nm), hm - np.mean(hm)])
        bw = np.linalg.lstsq(X, wm, rcond=None)[0]
        bq = np.linalg.lstsq(X, qm, rcond=None)[0]
        rw, rq = wm - X @ bw, qm - X @ bq
        Yr = np.column_stack([rw, rq])
        Sc = (Yr.T @ Yr) / (nm - 2)
        return {
            "N": nm,
            "slope_w_vs_h": float(bw[1]),
            "slope_q_vs_h": float(bq[1]),
            "sigma_w_obs_cond_dex": float(np.sqrt(Sc[0, 0])),
            "sigma_q_obs_cond_dex": float(np.sqrt(Sc[1, 1])),
            "corr_w_q_cond": float(Sc[0, 1] / np.sqrt(max(Sc[0, 0] * Sc[1, 1], 1e-30))),
            "S_cond": Sc, "rw": rw, "rq": rq,
        }

    s0 = cond_cov(np.ones(40, bool))
    s1 = cond_cov((snr >= 12.0) & (log_c >= np.median(log_c) - 0.30))
    S_obs = s0["S_cond"]
    Y_res = np.column_stack([s0["rw"], s0["rq"]])
    scale_d = np.array([0.05 ** 2, 0.25 ** 2])

    # 1. Exact Numerical Jacobian Sweep across (tau_es, T_e, eps_hb):
    dl = 0.02
    jac_grid = []
    for tau_es in (1.5, 2.2, 2.8, 3.6):
        for T_e in (8000.0, 10000.0, 18000.0):
            for eps_hb in (0.0, 0.04, 0.10, 0.20):
                fw0, rms0, fe0 = eval_model_S_fwhm_and_fesc(tau_es, T_e, eps_hb)
                fw_tp, rms_tp, fe_tp = eval_model_S_fwhm_and_fesc(tau_es * (10.0 ** dl), T_e, eps_hb)
                fw_tm, rms_tm, fe_tm = eval_model_S_fwhm_and_fesc(tau_es * (10.0 ** (-dl)), T_e, eps_hb)
                fw_Tp, rms_Tp, fe_Tp = eval_model_S_fwhm_and_fesc(tau_es, T_e * (10.0 ** dl), eps_hb)
                fw_Tm, rms_Tm, fe_Tm = eval_model_S_fwhm_and_fesc(tau_es, T_e * (10.0 ** (-dl)), eps_hb)

                dw_dtau = (np.log10(fw_tp) - np.log10(fw_tm)) / (2.0 * dl)
                drms_dtau = (np.log10(rms_tp) - np.log10(rms_tm)) / (2.0 * dl)
                dw_dT = (np.log10(fw_Tp) - np.log10(fw_Tm)) / (2.0 * dl)
                dq_dtau = (np.log10(fe_tp) - np.log10(fe_tm)) / (2.0 * dl)
                dq_dT = (np.log10(fe_Tp) - np.log10(fe_Tm)) / (2.0 * dl)

                J_cosp = np.array([[dw_dtau, dw_dT], [0.0, 0.0]])
                J_ext2 = np.array([[dw_dtau, dw_dT], [dq_dtau, dq_dT]])
                d2_cosp = fm2.psd_covariance_cone_distance(S_obs, Sigma_meas, J_cosp, scale_d, np.array([0.50, 0.15]))["d2_cone"]
                d2_ext2 = fm2.psd_covariance_cone_distance(S_obs, Sigma_meas, J_ext2, scale_d, np.array([0.50, 0.15]))["d2_cone"]

                rec = {
                    "tau_es": tau_es, "T_e": T_e, "eps_hb": eps_hb,
                    "FWHM_sg_kms": fw0, "RMS_kms": rms0, "f_esc_Ha": fe0,
                    "dw_dtau": dw_dtau, "drms_dtau": drms_dtau, "dw_dT": dw_dT,
                    "dq_dtau_ext": dq_dtau, "dq_dT_ext": dq_dT,
                    "d2_cosp": d2_cosp, "d2_ext2": d2_ext2,
                }
                if eps_hb > 0.0:
                    fw_ep, _, fe_ep = eval_model_S_fwhm_and_fesc(tau_es, T_e, eps_hb * (10.0 ** dl))
                    fw_em, _, fe_em = eval_model_S_fwhm_and_fesc(tau_es, T_e, eps_hb * (10.0 ** (-dl)))
                    dw_de = (np.log10(fw_ep) - np.log10(fw_em)) / (2.0 * dl)
                    dq_de = (np.log10(fe_ep) - np.log10(fe_em)) / (2.0 * dl)
                    J_ext3 = np.array([[dw_dtau, dw_dT, dw_de], [dq_dtau, dq_dT, dq_de]])
                    c3 = fm2.psd_covariance_cone_distance(S_obs, Sigma_meas, J_ext3, scale_d, np.array([0.50, 0.15, 0.50]), n_starts=4)
                    rec["dw_deps"] = dw_de
                    rec["dq_deps_ext"] = dq_de
                    rec["d2_ext3"] = c3["d2_cone"]
                    rec["ext3_std_log_eps"] = float(np.sqrt(c3["Sigma_x_hat"][2, 2]))
                jac_grid.append(rec)

    # Representative realistic LRD point (tau=2.2, T=1e4 K, eps=0.10):
    rep = [r for r in jac_grid if r["tau_es"] == 2.8 and r["T_e"] == 10000.0 and r["eps_hb"] == 0.10][0]
    J_S_cosp = np.array([[rep["dw_dtau"], rep["dw_dT"]], [0.0, 0.0]])
    J_S_ext2 = np.array([[rep["dw_dtau"], rep["dw_dT"]], [rep["dq_dtau_ext"], rep["dq_dT_ext"]]])
    J_S_partcov = np.array([[rep["dw_dtau"], rep["dw_dT"], 0.0], [rep["dq_dtau_ext"], rep["dq_dT_ext"], 1.0]])
    J_V_funnel = np.array([[1.0, 0.0], [0.20, 1.0]])

    assert 1500 <= rep["FWHM_sg_kms"] <= 4200
    n_boot=5000
    err=np.column_stack((ew_meas,eq_meas)); y=np.column_stack((w,q))
    boot_results={key:locally_calibrate(S_obs,Sigma_meas,J,h,err,seed,n_boot) for key,J,seed in [
        ("S_4pi_cospatial",J_S_cosp,2026112622),("S_ext_2param_rep",J_S_ext2,2026112623)]}

    res_V = fm2.psd_covariance_cone_distance(S_obs, Sigma_meas, J_V_funnel, scale_d, np.array([0.30, 0.60]), n_starts=3)
    res_Scov = fm2.psd_covariance_cone_distance(S_obs, Sigma_meas, J_S_partcov, scale_d, np.array([0.50, 0.15, 0.60]), n_starts=4)

    # 3. Intrinsic width scatter bootstrap (5000 trials, ddof=2 exact) & exact numerical dw/dtau range:
    rng_w = np.random.default_rng(2026112624)
    s_ww_boot = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng_w.integers(40, size=40)
        Xb = np.column_stack([np.ones(40), h[idx] - np.mean(h[idx])])
        wb_res = w[idx] - Xb @ np.linalg.lstsq(Xb, w[idx], rcond=None)[0]
        s_ww_boot[b] = float(np.var(wb_res, ddof=2) - np.mean(ew_meas[idx] ** 2))
    sig_w_int_pt = float(np.sqrt(max(S_obs[0, 0] - Sigma_meas[0, 0], 0.0)))
    sig_w_int_ub95 = float(np.sqrt(max(np.quantile(s_ww_boot, 0.95), 0.0)))

    dw_realistic = [r["dw_dtau"] for r in jac_grid if 1500.0 <= r["FWHM_sg_kms"] <= 4200.0]
    dw_min, dw_max = float(min(dw_realistic)), float(max(dw_realistic))
    dw_rep = float(rep["dw_dtau"])

    matrices=[("V",J_V_funnel,[.30,.60]),("cosp",J_S_cosp,[.50,.15]),("ext2",J_S_ext2,[.50,.15])]
    het={}
    for fit_type,use_profile in [("OLS_fixed",False),("GLS_profile",True)]:
        fit={}
        for label,J,cap in matrices:
            ll,par=fit_likelihood(h,y,err,J,cap,use_profile)
            fit[label]={"logL":float(ll),"latent_std_tau_T_rho":np.asarray(par).tolist()}
        for label in ("cosp","ext2"):
            fit["delta_logL_V_minus_S_"+label]=fit["V"]["logL"]-fit[label]["logL"]
        het[fit_type]=fit
    folds=_gls_noise_folds(h,y,err,z,matrices,[row["dedup_id"] for row in clean])
    het["error_proxy"]={"log_FWHM_sg":"eW_core/(max(W_core,100 km/s)*ln(10)); core-width proxy",
                        "log_EW":"hypot(1/max(SNR_broad,3),0.04)/ln(10)", "N":len(h),"residual_dof":len(h)-2}
    bounds_tau=joint_optical_depth_bounds(J_S_ext2,h,y,err,sig_w_int_ub95)
    in_range=[r for r in jac_grid if 1500<=r["FWHM_sg_kms"]<=4200]
    exact=[r for r in in_range if r["d2_ext2"]<1e-8]
    width_worst=[min(.50,(sig_w_int_ub95+abs(r["dw_dT"])*.15)/abs(r["dw_dtau"])) for r in in_range]
    extent={"domain_kms":[1500,4200],"all":len(jac_grid),"in_range":len(in_range),
            "cosp_all_d2_range":[min(r["d2_cosp"] for r in jac_grid),max(r["d2_cosp"] for r in jac_grid)],
            "ext2_exact_tolerance":1e-8,"ext2_exact_in_range":exact,"ext2_exact_count":len(exact),
            "ext2_nonzero_count":len(in_range)-len(exact),"representative":rep,
            "width_worst_range_dex":[min(width_worst),max(width_worst)]}
    joint_range=[]
    for row in in_range:
        local_J=np.array([[row["dw_dtau"],row["dw_dT"]],[row["dq_dtau_ext"],row["dq_dT_ext"]]])
        local=joint_optical_depth_bounds(local_J,h,y,err,sig_w_int_ub95)
        bound=local["joint_given_width_limit"]["upper_dex"]
        assert bound <= local["width_only_worst"]["upper_dex"]+1e-10
        joint_range.append(bound)
        row["joint_tau_upper_given_width_dex"]=bound
    extent["joint_worst_pointwise_range_dex"]=[min(joint_range),max(joint_range)]
    # All cospatial Jacobians have zero q row. Bootstrap projected width noise is identical;
    # check each finite cap explicitly against the same 5000 simulated covariance matrices.
    rng=np.random.default_rng(2026112622)
    zlat=rng.normal(size=(n_boot,len(h),2)); zerr=rng.normal(size=zlat.shape)*err
    U=np.c_[np.ones(len(h)),h-h.mean()]; R=np.eye(len(h))-U@np.linalg.pinv(U)
    cosp_variance=max(S_obs[0,0]-Sigma_meas[0,0],0.)
    zlat[:,:,0]*=np.sqrt(cosp_variance); zlat[:,:,1]=0.
    simulated=R@(zlat+zerr)
    observed_cov=(simulated.transpose(0,2,1)@simulated/(len(h)-2)-Sigma_meas)/np.outer([.05,.25],[.05,.25])
    for row in jac_grid:
        ceiling=((abs(row["dw_dtau"])*.5+abs(row["dw_dT"])*.15)/.05)**2
        assert ceiling>=cosp_variance/.05**2
        null=(observed_cov[:,0,0]-np.clip(observed_cov[:,0,0],0,ceiling))**2+2*observed_cov[:,0,1]**2+observed_cov[:,1,1]**2
        row["cosp_calibrated_p"]=(1+int(np.count_nonzero(null>=row["d2_cosp"])))/(1+n_boot)
    extent["cosp_rejected_count"]=sum(r["cosp_calibrated_p"]<.025 for r in jac_grid)
    assert extent["all"]==48 and len(in_range)>0 and len(exact)>0 and len(exact)<len(in_range)
    strict_s1=cond_cov((snr>=12)&(log_c>np.median(log_c)))
    eq_sens = {}
    for fc in (0.04, 0.10, 0.20, 0.30):
        eq_f = np.sqrt((1.0 / np.maximum(snr, 3.0)) ** 2 + fc ** 2) / ln10
        Sm_f = np.diag([float(np.mean(ew_meas ** 2)), float(np.mean(eq_f ** 2))])
        eq_sens[f"cont_err={int(100*fc)}pct"] = {
            "sigma_q_meas_dex": float(np.sqrt(Sm_f[1, 1])),
            "sigma_q_int_dex": float(np.sqrt(max(S_obs[1, 1] - Sm_f[1, 1], 0.0))),
            "d2_S_cosp": fm2.psd_covariance_cone_distance(S_obs, Sm_f, J_S_cosp, scale_d, np.array([0.50, 0.15]))["d2_cone"],
            "d2_S_ext2": fm2.psd_covariance_cone_distance(S_obs, Sm_f, J_S_ext2, scale_d, np.array([0.50, 0.15]))["d2_cone"],
        }

    # 5. High-Balmer-decrement width residual check & Train (z<=5.5, N=27) -> External Hold-Out (z>5.5, N=13) + 5-fold CV:
    hb_det_mask = np.array([r["hb_detected_3sig"] == "True" for r in clean])
    D_det = np.array([float(r["D_tot"]) for i, r in enumerate(clean) if hb_det_mask[i]])
    rw_det = s0["rw"][hb_det_mask]
    high_D_mask = np.array([
        (r["hb_detected_3sig"] == "True" and float(r["D_tot"]) > 10.0)
        or (r["D_tot_3sig_ll"] not in ("", "nan") and float(r["D_tot_3sig_ll"]) > 12.0)
        for r in clean
    ])
    mean_rw_high_D = float(np.mean(s0["rw"][high_D_mask]))

    mask_tr, mask_te = z <= 5.5, z > 5.5
    tr_s, te_s = cond_cov(mask_tr), cond_cov(mask_te)
    Sm_tr = np.diag([float(np.mean(ew_meas[mask_tr] ** 2)), float(np.mean(eq_meas[mask_tr] ** 2))])
    Sm_te = np.diag([float(np.mean(ew_meas[mask_te] ** 2)), float(np.mean(eq_meas[mask_te] ** 2))])

    fit_tr_Scosp = fm2.psd_covariance_cone_distance(tr_s["S_cond"], Sm_tr, J_S_cosp, scale_d, np.array([0.50, 0.15]))
    fit_tr_Sext2 = fm2.psd_covariance_cone_distance(tr_s["S_cond"], Sm_tr, J_S_ext2, scale_d, np.array([0.50, 0.15]))
    fit_tr_V = fm2.psd_covariance_cone_distance(tr_s["S_cond"], Sm_tr, J_V_funnel, scale_d, np.array([0.30, 0.60]))

    X_tr = np.column_stack([np.ones(int(mask_tr.sum())), h[mask_tr] - np.mean(h[mask_tr])])
    bw_tr = np.linalg.lstsq(X_tr, w[mask_tr], rcond=None)[0]
    bq_tr = np.linalg.lstsq(X_tr, q[mask_tr], rcond=None)[0]
    X_te = np.column_stack([np.ones(int(mask_te.sum())), h[mask_te] - np.mean(h[mask_tr])])
    Y_te = np.column_stack([w[mask_te] - X_te @ bw_tr, q[mask_te] - X_te @ bq_tr])

    def gll(Ym, Cov):
        _, ld = np.linalg.slogdet(2.0 * np.pi * Cov)
        invC = np.linalg.inv(Cov)
        return -0.5 * (len(Ym) * ld + float(np.sum((Ym @ invC) * Ym)))

    ll_te_V = gll(Y_te, J_V_funnel @ fit_tr_V["Sigma_x_hat"] @ J_V_funnel.T + Sm_te)
    ll_te_Scosp = gll(Y_te, J_S_cosp @ fit_tr_Scosp["Sigma_x_hat"] @ J_S_cosp.T + Sm_te)
    ll_te_Sext2 = gll(Y_te, J_S_ext2 @ fit_tr_Sext2["Sigma_x_hat"] @ J_S_ext2.T + Sm_te)

    # 5-fold luminosity-stratified CV strictly inside z <= 5.5 (N=27):
    idx_s = np.argsort(h[mask_tr])
    wt_a, qt_a, ht_a = w[mask_tr][idx_s], q[mask_tr][idx_s], h[mask_tr][idx_s]
    ewt_a, eqt_a = ew_meas[mask_tr][idx_s], eq_meas[mask_tr][idx_s]
    cv5_V_Scosp, cv5_V_Sext2 = 0.0, 0.0
    for fold in range(5):
        vm = (np.arange(len(idx_s)) % 5) == fold
        tm = ~vm
        Xt = np.column_stack([np.ones(int(tm.sum())), ht_a[tm] - np.mean(ht_a[tm])])
        bwt = np.linalg.lstsq(Xt, wt_a[tm], rcond=None)[0]
        bqt = np.linalg.lstsq(Xt, qt_a[tm], rcond=None)[0]
        Yt = np.column_stack([wt_a[tm] - Xt @ bwt, qt_a[tm] - Xt @ bqt])
        St = (Yt.T @ Yt) / (int(tm.sum()) - 2)
        Smt = np.diag([float(np.mean(ewt_a[tm] ** 2)), float(np.mean(eqt_a[tm] ** 2))])
        Smv = np.diag([float(np.mean(ewt_a[vm] ** 2)), float(np.mean(eqt_a[vm] ** 2))])
        fV = fm2.psd_covariance_cone_distance(St, Smt, J_V_funnel, scale_d, np.array([0.30, 0.60]))
        fSc = fm2.psd_covariance_cone_distance(St, Smt, J_S_cosp, scale_d, np.array([0.50, 0.15]))
        fSe = fm2.psd_covariance_cone_distance(St, Smt, J_S_ext2, scale_d, np.array([0.50, 0.15]))
        Xv = np.column_stack([np.ones(int(vm.sum())), ht_a[vm] - np.mean(ht_a[tm])])
        Yv = np.column_stack([wt_a[vm] - Xv @ bwt, qt_a[vm] - Xv @ bqt])
        llV = gll(Yv, J_V_funnel @ fV["Sigma_x_hat"] @ J_V_funnel.T + Smv)
        cv5_V_Scosp += llV - gll(Yv, J_S_cosp @ fSc["Sigma_x_hat"] @ J_S_cosp.T + Smv)
        cv5_V_Sext2 += llV - gll(Yv, J_S_ext2 @ fSe["Sigma_x_hat"] @ J_S_ext2.T + Smv)

    return {
        "residuals_for_plot":{"w":s0["rw"].tolist(),"q":s0["rq"].tolist()},
        "S0_baseline_40": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s0.items() if k not in ("rw", "rq")},
        "S1_metadata":{"master_has_cont_snr":any("snr" in k.lower() and ("cont" in k.lower() or "6563" in k) for k in clean[0]),
                       "description":"Both luminosity cuts are sensitivity proxies; the public 40-source table lacks a continuum S/N column."},
        "S1_lum_strict_median":{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in strict_s1.items() if k not in ("rw","rq")},
        "S1_lum_m0p3_proxy": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s1.items() if k not in ("rw", "rq")},
        "Sigma_meas_2d": Sigma_meas.tolist(),
        "exact_numerical_jacobians_grid": jac_grid,
        "realistic_dw_dtau_range_FWHM_1500_4200": [dw_min, dw_max],
        "representative_dw_dtau": dw_rep,
        "bootstrap_5000_results": boot_results,
        "V_funnel_d2_cone": res_V["d2_cone"],
        "S_partial_cov_d2_cone": res_Scov["d2_cone"],
        "intrinsic_sigma_w_cond_point_dex": sig_w_int_pt,
        "intrinsic_sigma_w_cond_ub95_dex": sig_w_int_ub95,
        "cocoon_sigma_log10_tau_es_point_rep_dex": sig_w_int_pt / dw_rep,
        "cocoon_sigma_log10_tau_es_ub95_rep_dex": sig_w_int_ub95 / dw_rep,
        "cocoon_sigma_log10_tau_es_ub95_range_dex": [sig_w_int_ub95 / dw_max, sig_w_int_ub95 / dw_min],
        "continuum_error_sensitivity": eq_sens,
        "heteroscedastic_MLE":het,"noise_scoring_folds":folds,
        "joint_optical_depth_bounds":bounds_tau,"grid_feasibility":extent,
        "high_balmer_decrement_sources_mean_w_residual_dex": mean_rw_high_D,
        "detected_D_tot_and_w_resid": {"D_tot": D_det.tolist(), "w_resid_dex": rw_det.tolist()},
        "holdout_and_cv": {
            "train_z_le_5p5_N": tr_s["N"],
            "test_z_gt_5p5_N": te_s["N"],
            "external_holdout_delta_logL_V_minus_S_cosp": ll_te_V - ll_te_Scosp,
            "external_holdout_delta_logL_V_minus_S_ext2": ll_te_V - ll_te_Sext2,
            "internal_5fold_CV_delta_logL_V_minus_S_cosp": cv5_V_Scosp,
            "internal_5fold_CV_delta_logL_V_minus_S_ext2": cv5_V_Sext2,
        },
    }


M2_FAMILIES = ("S_untuned", "S_finetuned", "V_funnel", "SV_hybrid")
M2_TRIALS = 300


def _switch_summary(log_ratio, delta_bic, rng, realizations=2000):
    probability=expit(.5*np.clip(delta_bic,-30.,30.))
    switch=rng.random((realizations,len(log_ratio)))<probability
    scatter=np.std(np.where(switch,log_ratio,0.),axis=1,ddof=1)
    return {"raw_dex":float(np.std(log_ratio,ddof=1)), "median_ci95_dex":np.quantile(scatter,[.5,.025,.975]).tolist()}


def _native_width_fit(ext, flux):
    """One and two common-centroid Gaussians with the same narrow H-alpha/[N II] and pixel likelihood."""
    x,e=ext.v[ext.inner],ext.e[ext.inner]
    y=(flux-ext.continuum(flux))[ext.inner]
    ls=ext.meta["ls"]
    peak=max(float(np.percentile(y,95)),1.)
    low=np.array([0,0,-.55,.025,0,0,-.65,.21,.85])
    high=np.array([np.inf,np.inf,.55,.26,np.inf,np.inf,.65,2.3,6.])
    active=np.array([0,1,2,3,4,6,7])
    def parameters(p):
        q=np.zeros(9);q[active]=p;q[8]=2.
        return q
    def fit(start,one):
        lo,hi=low.copy(),high.copy()
        if one:
            hi[7]=6.
            lo,hi=lo[active],hi[active]
        def resid(p):
            q=parameters(p) if one else p
            return (p2m.narrow_and_broad(x,q,ls)[1]-y)/e
        def jac(p):
            q=parameters(p) if one else p
            full=p2m.narrow_and_broad(x,q,ls,True)/e[:,None]
            return full[:,active] if one else full
        result=least_squares(resid,np.clip(start,lo,hi),jac=jac,bounds=(lo,hi),x_scale="jac",
                             max_nfev=300,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        if result.success:
            assert np.isfinite(result.cost)
            return (parameters(result.x) if one else result.x),2*result.cost
        # Near coincident widths the individual amplitudes can become unidentifiable.
        # Profile them out exactly with NNLS and minimize the same pixel chi-square.
        full=parameters(result.x) if one else result.x.copy()
        amp_idx=[0,1,4] if one else [0,1,4,5]
        shape_idx=[2,3,6,7] if one else [2,3,6,7,8]
        hlo,hhi=low[shape_idx].copy(),high[shape_idx].copy()
        if one: hhi[-1]=hi[-1]
        def profiled(shapes,return_par=False):
            q=full.copy();q[shape_idx]=shapes
            design=p2m.narrow_and_broad(x,q,ls,True)[:,amp_idx]/e[:,None]
            amp,norm=nnls(design,y/e)
            q[amp_idx]=amp
            return (q,norm**2) if return_par else norm**2
        trial=minimize(profiled,full[shape_idx],bounds=list(zip(hlo,hhi)),method="Powell",
                       options={"maxiter":600,"xtol":1e-7,"ftol":1e-8})
        assert trial.success and np.isfinite(trial.fun),trial.message
        candidates=[profiled(full[shape_idx],True),profiled(trial.x,True)]
        return min(candidates,key=lambda item:item[1])
    start=np.array([.25*peak,.12*peak,0,.12,.7*peak,.25*peak,0,.7,2.])
    one,c1=fit(start[active],True)
    two,c2=fit(start,False)
    nested=one.copy()
    if one[7]>high[7]:
        nested[4],nested[5],nested[7],nested[8]=0.,one[4],.7,one[7]
    if c2>c1+1e-7:
        alternative,ac=fit(nested,False)
        two,c2=(alternative,ac) if ac<c2 else (two,c2)
    if c1<c2:
        two,c2=nested,c1
    # Intrinsic widths after deconvolving the known Gaussian LSF, at fixed component area.
    s_obs=two[[7,8]]
    s=np.sqrt(np.maximum(s_obs**2-ls**2,1e-8))
    amps=two[[4,5]]*s_obs/s
    if amps.sum() < 1e-12: raise ValueError("Unidentified broad-line FWHM in native fit")
    half=brentq(lambda v:amps@np.exp(-.5*(v/s)**2)-.5*amps.sum(),0,5*max(s))
    width1=fm2.SQRT_8LN2*np.sqrt(max(one[7]**2-ls**2,1e-8))
    return float(np.log10(2*half/width1)),float(c1-c2-(9-7)*np.log(len(x)))


def _m2_forward_job(job):
    fam_index,source_idx,input_obj,n_trials=job
    meta,v,y,err,good=p2m.acquire(input_obj)
    ext=p2m.Extraction(meta,v,err,good,np.arange(1.5,4.51,.5))
    real=y[good];bank=ext.noise_bank(real); continuum=ext.continuum(real)
    family=M2_FAMILIES[fam_index]
    vmod,dv,edges=fm2.make_velocity_grid()
    vk=vmod/1000
    geom=p2m.geometry(vk,np.ones(len(vk),bool),np.array([2.5]))
    kernel=np.exp(-.5*(vk/meta["ls"])**2);kernel/=kernel.sum()
    scale=10**(.18*(meta["h"]-42.5))
    temperature=1e4*scale**2
    rate=.04*fm2.pure_h_continuum_opacity_ratio("Ha",temperature)
    thermal=2*fm2.KB_ERG_K*temperature/fm2.ME_G/1e10
    rng=np.random.default_rng(np.random.SeedSequence([2026112703,fam_index,source_idx]))
    fits=np.empty((n_trials,2))
    for trial in range(n_trials):
        if family in ("S_untuned","S_finetuned"):
            scatter=.14 if family=="S_untuned" else .030
            tau=np.clip(2.2*10**rng.normal(0,scatter),.4,5.5)
            profile,_=fm2.sphere_line_profile(edges,tau,rate,180*scale,thermal)
        elif family=="V_funnel":
            inc=np.degrees(np.arccos(rng.uniform(0,np.cos(np.radians(65.)))))
            v_K=2850*scale*10**rng.normal(0,.04)
            radius=10**rng.uniform(np.log10(12),np.log10(55))
            profile=fm2.model_V_virial_funnel(v_K_in_kms=v_K,incl_deg=inc,r_out_over_r_in=radius)["profiles"]["Ha"]
        else:
            tau=2.1*10**rng.normal(0,.035)
            profile=fm2.model_SV_conversion_hybrid(tau_es=tau,T_e=temperature,
                    sigma_gas_kms=210*scale,tau_hb0=rng.uniform(4,12))["profiles"]["Ha"]
        density=profile/profile.sum()/(dv/1000)
        conv=np.convolve(density,kernel,mode="same")
        broad=meta["area"]*np.interp(ext.v,vk,conv,left=0.,right=0.)
        block_ids=rng.integers(len(bank),size=(len(ext.v)+3)//4)
        noise=(bank[block_ids]*rng.choice([-1.,1.],size=(len(block_ids),1))).ravel()[:len(ext.v)]*ext.e
        moment=p2m.moments(geom,density,np.ones(1,bool))[0]
        amplitude=meta["area"]/(max(moment/1000,.5)*np.sqrt(2*np.pi))
        nuisance=[amplitude*rng.uniform(.1,1.2),amplitude*.35*rng.uniform(.05,.9),.1*rng.normal(),.10,0,0,0,.7,2.]
        narrow=p2m.narrow_and_broad(ext.v,nuisance,meta["ls"])[0]
        fits[trial]=_native_width_fit(ext,continuum+broad+narrow+noise)
    return fam_index,source_idx,fits


def complete_m2_switching(source_ids, rows, frozen_coverage, n_trials=M2_TRIALS):
    objects={r["source"]:(i,r) for i,r in p2m.inputs() if r["survey"]=="JWST"}
    cats={r["dedup_id"]:r for r in rows}
    groups={"catalog_20":[cats[k] for k in source_ids],"catalog_40":rows}
    observed={}
    for i,(label,group) in enumerate(groups.items()):
        rat=np.log10([float(r["FWHM_2G"])/float(r["FWHM_sg"]) for r in group])
        bic=np.array([float(r["dBIC_flex_vs_sg"]) for r in group])
        observed[label]=_switch_summary(rat,bic,np.random.default_rng(2026112623))
    fitted=[]
    for name in source_ids:
        meta,v,y,err,good=p2m.acquire(objects[name])
        ext=p2m.Extraction(meta,v,err,good,np.arange(1.5,4.51,.5))
        fitted.append(_native_width_fit(ext,y[good]))
    obs_r,obs_b=np.array(fitted).T
    observed["matched_pixel_refit_20"]=_switch_summary(obs_r,obs_b,np.random.default_rng(2026112623))
    jobs=[(f,s,objects[name],n_trials) for f in range(len(M2_FAMILIES)) for s,name in enumerate(source_ids)]
    draws=np.zeros((len(M2_FAMILIES),n_trials,len(source_ids),2))
    import multiprocessing
    with ProcessPoolExecutor(max_workers=min(6,len(jobs)),mp_context=multiprocessing.get_context("spawn")) as pool:
        for f,s,vals in pool.map(_m2_forward_job,jobs,chunksize=1):
            draws[f,:,s,:]=vals
    coverage={}
    for f,family in enumerate(M2_FAMILIES):
        rng=np.random.default_rng(2026112720+f)
        summaries=[_switch_summary(rr,bb,rng,256) for rr,bb in draws[f].transpose(0,2,1)]
        med=np.array([d["median_ci95_dex"][0] for d in summaries])
        switching=np.quantile(med,[.025,.5,.975])
        raw=np.quantile([d["raw_dex"] for d in summaries],[.025,.5,.975])
        assert np.all(np.isfinite(switching)) and switching[0]<=switching[1]<=switching[2]
        hits={k:bool(switching[0]<=o["median_ci95_dex"][0]<=switching[2]) for k,o in observed.items()}
        base=frozen_coverage[family]
        coverage[family]={**base, "switching_predictive_ci95_dex":switching[[0,2]].tolist(),
                 "switching_predictive_median_dex":float(switching[1]), "raw_2G_1G_ci95_dex":raw[[0,2]].tolist(),
                 "switch_coverage":hits, "covered_count":int(base["covers_sV_2500"])+int(base["covers_delta_sV"])+int(hits["matched_pixel_refit_20"]),
                 "passes_M2_sufficiency":bool(base["covers_sV_2500"] and base["covers_delta_sV"] and hits["matched_pixel_refit_20"]),
                 "passes_three_catalog20":bool(base["covers_sV_2500"] and base["covers_delta_sV"] and hits["catalog_20"]),
                 "n_trials":n_trials,"n_native_fits":n_trials*len(source_ids),
                 "native_fit_draws":draws[f].tolist()}
    return {"sources_20":source_ids,"observed_switching":observed,
            "per_source_pixel_refit":{name:{"log10_FWHM_2G_over_1G":float(rr),"BIC_1G_minus_2G":float(bb)}
                                      for name,(rr,bb) in zip(source_ids,fitted)},
            "native_fit_draws_axes":["trial","sources_20","[log10_FWHM_2G_over_1G, BIC_1G_minus_2G]"],"forward_95_predictive_coverage":coverage,
            "primary_switch_observable":"same native-pixel fit on observed and simulated 20 sources; upstream catalog 20 and 40 reported separately",
            "first_two_predictive_intervals":"frozen pipeline suite A with original empirical four-pixel noise",
            "source_pixels":"halpha_pixels.npz, halpha_sources.csv, phase2_cumulative_moments.Extraction",
            "nuisance_and_selection":"Gaussian pixel BIC with same continuum, narrow H-alpha and [N II]; p(2G)=expit(clip(BIC1-BIC2,-30,30)/2).",
            "noise_model":"signed four-contiguous-pixel empirical blocks; source-specific LSF and error array",
            "n_trials_per_family":n_trials,"n_model_families":len(coverage),"n_primary_pass":sum(r["passes_M2_sufficiency"] for r in coverage.values())}


def run_m2_window_sufficiency() -> dict:
    windows_kms = np.array([1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4000.0, 4500.0])
    windows_k = windows_kms / 1000.0

    rec_rows = []
    for idx, row in p2m.inputs():
        if row["survey"] != "JWST":
            continue
        meta, v_raw, y_raw, e_raw, good = p2m.acquire((idx, row))
        ext = p2m.Extraction(meta, v_raw, e_raw, good, windows_k)
        if ext.ready and np.all(ext.coverage >= 0.98) and meta["snr"] >= 15.0:
            (broad, _), ok = ext.extract(y_raw[good])
            assert ok and np.all(np.isfinite(broad))
            rec_rows.append({"source": meta["source"], "h": meta["h"], "broad_sigma_kms": broad})
    assert len(rec_rows) == 20
    h_20 = np.array([r["h"] for r in rec_rows])
    X_20 = np.column_stack([np.ones(20), h_20 - np.mean(h_20)])
    mat_log_sig = np.log10(np.array([r["broad_sigma_kms"] for r in rec_rows]))

    obs_sV_ddof1, obs_sV_ddof2, obs_med_kms = [], [], []
    for j in range(len(windows_kms)):
        yj = mat_log_sig[:, j]
        rj = yj - X_20 @ np.linalg.lstsq(X_20, yj, rcond=None)[0]
        obs_sV_ddof1.append(float(np.std(rj, ddof=1)))
        obs_sV_ddof2.append(float(np.std(rj, ddof=2)))
        obs_med_kms.append(float(np.median(10.0 ** yj)))

    with P2_MASTER_CSV.open() as f:
        clean = [r for r in csv.DictReader(f) if r["cont_qc_pass"] == "True"]
    ratio_2g_1g_log = np.array([np.log10(float(r["FWHM_2G"]) / float(r["FWHM_sg"])) for r in clean])
    dbic_arr = np.array([float(r["dBIC_flex_vs_sg"]) for r in clean])
    rng = np.random.default_rng(2026112623)
    p_flex = 1.0 / (1.0 + np.exp(-0.5 * np.clip(dbic_arr, -30.0, 30.0)))
    sw_stds = [float(np.std(np.where(rng.random(40) < p_flex, ratio_2g_1g_log, 0.0), ddof=1)) for _ in range(2000)]

    s13 = json.loads((WORKSPACE / "data" / "transport" / "power_analysis_results.json").read_text())
    suite_A = s13["suite_A_native_pixel_windows"]
    cov_v = {}
    for ens_k, ed in suite_A.items():
        ci25, cids = ed["sigma_w2500_ci95_dex"], ed["delta_sigma_4500_minus_2500_ci95_dex"]
        c25 = bool(ci25[0] <= obs_sV_ddof1[2] <= ci25[1])
        cds = bool(cids[0] <= (obs_sV_ddof1[6] - obs_sV_ddof1[2]) <= cids[1])
        cov_v[ens_k] = {"covers_sV_2500": c25, "covers_delta_sV": cds, "passes_M2_sufficiency": bool(c25 and cds), "ci95_sV_2500": ci25, "ci95_delta_sV": cids}

    switching=complete_m2_switching([r["source"] for r in rec_rows],clean,cov_v)
    return {
        "N_20": len(rec_rows),
        "windows_kms": windows_kms.tolist(),
        "observed_sV_curve_ddof1_dex": obs_sV_ddof1,
        "observed_sV_curve_ddof2_dex": obs_sV_ddof2,
        "observed_median_sigma_V_kms": obs_med_kms,
        "obs_sV_2500_ddof1_dex": obs_sV_ddof1[2],
        "obs_sV_4500_ddof1_dex": obs_sV_ddof1[6],
        "obs_delta_sV_4500_minus_2500_dex": obs_sV_ddof1[6] - obs_sV_ddof1[2],
        "obs_log10_FWHM2G_over_1G_raw_std_dex": float(np.std(ratio_2g_1g_log, ddof=1)),
        "obs_log10_FWHM2G_over_1G_switching_median_ci95_dex": np.quantile(sw_stds, [0.5, 0.025, 0.975]).tolist(),
        **switching,
    }


def save_population(m1,m2):
    out_path=OUT_DIR/"population_covariance_results.json"
    payload={"frozen_sha256_verified":fm2.EXPECTED_FROZEN_SHA256,"phase_function":fm2.PHASE_FUNCTION,"M1":m1,"M2":m2}
    out_path.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    return out_path


if __name__ == "__main__":
    fm2.verify_frozen_protocol()
    print("=== Running pipeline baseline: Population Covariance and Window Curve ===")
    m1_res = run_m1_population()
    m2_res = run_m2_window_sufficiency()
    print(f"  Realistic dw/dtau range: {m1_res['realistic_dw_dtau_range_FWHM_1500_4200']} -> tau_es 95% UB range: {m1_res['cocoon_sigma_log10_tau_es_ub95_range_dex']} (rep={m1_res['cocoon_sigma_log10_tau_es_ub95_rep_dex']:.4f})")
    print(f"  Hold-out z>5.5 Delta logL (V - S_cosp) = {m1_res['holdout_and_cv']['external_holdout_delta_logL_V_minus_S_cosp']:+.1f}, (V - S_ext2) = {m1_res['holdout_and_cv']['external_holdout_delta_logL_V_minus_S_ext2']:+.1f}")
    print(f"  Het MLE Delta logL (V - S_cosp) = {m1_res['heteroscedastic_MLE']['GLS_profile']['delta_logL_V_minus_S_cosp']:+.1f}, (V - S_ext2) = {m1_res['heteroscedastic_MLE']['GLS_profile']['delta_logL_V_minus_S_ext2']:+.1f}")
    print(f"  M2 2G/1G switching median = {m2_res['obs_log10_FWHM2G_over_1G_switching_median_ci95_dex'][0]:.4f} dex")

    print("Saved population covariance results to", save_population(m1_res,m2_res))
