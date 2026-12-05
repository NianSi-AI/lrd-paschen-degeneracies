"""Forward radiative-transfer and kinematic models in CGS and km/s.

H I continuum uses Nahar angular recurrences through n=256 and thermal Sommerfeld free-free.
S uses an isotropic spherical transport kernel and the mean angular action at fixed scattering order.
V and SV retain the frozen virial and conversion model definitions. The cone covariance is bounded
in latent standard deviations and its objective is a dimensionless weighted Frobenius norm.
"""
from __future__ import annotations

import hashlib
import json
import sys
import os
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf, exp1, gammaln, loggamma, roots_laguerre
from scipy.optimize import minimize_scalar

WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get('LRD_OUTPUT_ROOT', WORKSPACE))
FROZEN_PATH = WORKSPACE / "data" / "frozen_rules_p3.json"
EXPECTED_FROZEN_SHA256 = "51d95fd4399e2ad3a1131acb774549d67ad6ec584747fd49bd3111fc178e3beb"

RESULTS_DIR = OUTPUT_ROOT / "data" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OPACITY_CACHE_PATH = RESULTS_DIR / "quantum_continuum_opacity_table.json"

PHASE_FUNCTION = "isotropic_order_averaged_moment"
LSF_NIR_KMS, LSF_MIR_KMS = 127.3, 47.1

# Fundamental CGS constants & NIST vacuum rest wavelengths (Angstrom)
C_CMS = 2.99792458e10
H_ERG_S = 6.62607015e-27
KB_ERG_K = 1.380649e-16
ME_G = 9.1093837015e-28
E_ESU = 4.803204712570263e-10
SQRT_8LN2 = float(np.sqrt(8.0 * np.log(2.0)))

LAM_HG_A = 4341.684
LAM_HB_A = 4862.683
LAM_HA_A = 6564.614
LAM_PAB_A = 12821.59
LAM_PAA_A = 18756.13

E_HB = H_ERG_S * (C_CMS / (LAM_HB_A * 1e-8))
E_HA = H_ERG_S * (C_CMS / (LAM_HA_A * 1e-8))
E_PAA = E_HB - E_HA
E_HG = H_ERG_S * (C_CMS / (LAM_HG_A * 1e-8))
E_PAB = E_HG - E_HA

# Exact NIST Einstein A & n=2 oscillator-strength ratios
A_42, A_43 = 8.4193e6, 8.9860e6
BR_43 = A_43 / (A_42 + A_43)  # 0.516280
A_52, A_53, A_54 = 2.5304e6, 2.2008e6, 2.6993e6
A_5_TOT = A_52 + A_53 + A_54
BR_53 = A_53 / A_5_TOT
BR_54 = A_54 / A_5_TOT
BR_52 = A_52 / A_5_TOT

TAU_HA_OVER_HB = (0.6407 * LAM_HA_A) / (0.1193 * LAM_HB_A)    # 7.24962
TAU_HG_OVER_HB = (0.04467 * LAM_HG_A) / (0.1193 * LAM_HB_A)   # 0.33436

BINS_5WIN = [(0.0, 300.0), (300.0, 1000.0), (1000.0, 1500.0), (1500.0, 2500.0), (2500.0, 3500.0)]


def verify_frozen_protocol() -> dict:
    """Verify immutable SHA-256 of frozen_rules_p3.json and all whitelisted data files."""
    actual_sha = hashlib.sha256(FROZEN_PATH.read_bytes()).hexdigest()
    assert actual_sha == EXPECTED_FROZEN_SHA256, (
        f"FATAL PRE-REGISTRATION VIOLATION: {actual_sha} .= {EXPECTED_FROZEN_SHA256}"
    )
    proto = json.loads(FROZEN_PATH.read_text())
    for fpath, expected_h in proto["data_manifest_hash"]["files"].items():
        cur_h = hashlib.sha256(Path(fpath).read_bytes()).hexdigest()
        assert cur_h == expected_h, f"Data file modified: {fpath}"
    return proto


def make_velocity_grid(dv_kms: float = 20.0, v_max_kms: float = 8000.0):
    n_bins = int(round(2.0 * v_max_kms / dv_kms)) + 1
    v = np.linspace(-v_max_kms, v_max_kms, n_bins)
    dv = float(v[1] - v[0])
    edges = np.r_[v - 0.5 * dv, v[-1] + 0.5 * dv]
    return v, dv, edges


def bin_gaussian(edges: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    sig = max(float(sigma), 1e-3)
    hi = (edges[1:] - mu) / (np.sqrt(2.0) * sig)
    lo = (edges[:-1] - mu) / (np.sqrt(2.0) * sig)
    p = 0.5 * (erf(hi) - erf(lo))
    s = float(p.sum())
    return p / s if s > 0 else p


# ============================================================================
# 1. Exact Quantum Pure-H Continuum Opacity Table (H I bf+ff + John 1988 H-)
# ============================================================================
H, C, K_B, ME = H_ERG_S, C_CMS, KB_ERG_K, ME_G
RY=13.59843449*1.602176634e-12
LAM=np.array([LAM_HB_A,LAM_HA_A,LAM_PAB_A,LAM_PAA_A])
LINES=["Hb","Ha","Pab","Paa"]


def gaunt_bf(n, photon_ry):
    # Atomic units. Coulomb continuum normalized per Hartree. The two seed dipoles have l=n-1.
    k=np.sqrt(photon_ry-1./n**2)
    l=n-1
    def circular_log(p):
        c=2*p+2
        t=l+p+4
        rate=1/n+1j*k
        z=2j*k/rate
        a=p+1+1j/k
        # Laplace transform of r^(t-1) 1F1; Pfaff makes 2F1 a polynomial of degree 1 or 3.
        zz=z/(z-1)
        polynomial=1.+0j
        term=1.+0j
        for j in range(t-c):
            term*=((a+j)*(c-t+j)/((c+j)*(j+1)))*zz
            polynomial+=term
        bound=(1.5+l)*np.log(2./n)-.5*(np.log(2*n)+gammaln(2*n))
        continuum=(p+1)*np.log(2.)+.5*(np.log1p((np.arange(1,p+1)*k)**2).sum()-np.log(-np.expm1(-2*np.pi/k)))-gammaln(2*p+2)
        return bound+continuum+gammaln(t)-t*np.log(abs(rate))-2*np.arctan(n*k)/k+np.log(abs(polynomial))
    def sequence(sign):
        seed=circular_log(l+sign)
        logs=np.full(n,-np.inf)
        logs[l]=seed
        prev2,prev=0.,1.
        logscale=seed
        start=n if sign==1 else n-1
        for j in range(start,1,-1):
            dest=j-2 if sign==1 else j-1
            # Nahar (2021) Eqs. 22–23; common angular normalization cancels between neighbouring l.
            if sign==1:
                den=2*n*np.sqrt((n*n-(j-1)**2)*(1+(j*k)**2))
                mix=2*n*np.sqrt((n*n-j*j)*(1+((j+1)*k)**2))
            else:
                den=2*n*np.sqrt((n*n-j*j)*(1+((j-1)*k)**2))
                mix=2*n*np.sqrt((n*n-(j+1)**2)*(1+(j*k)**2))
            A=4*(n*n-j*j)+j*(2*j-sign)*(1+(n*k)**2)
            curr=(A*prev-mix*prev2)/den
            assert curr>0
            logs[dest]=np.log(curr)+logscale
            prev2,prev=prev,curr
            if prev>1e60:
                prev2/=prev
                logscale+=np.log(prev)
                prev=1.
        return logs
    ll=np.arange(n)
    strength=np.sum((ll+1)*np.exp(2*sequence(1)))
    if n>1: strength+=np.sum(ll*np.exp(2*sequence(-1)))
    omega=.5*photon_ry
    return np.pi*np.sqrt(3.)/2.*omega**4*n**3*strength


def series(a,b,c,z):
    s=term=1.+0j
    for m in range(1,5000):
        term*=z*(a+m-1)*(b+m-1)/(m*(c+m-1))
        s+=term
        if abs(term)<2e-15*max(1.,abs(s)):
            return s
    raise ArithmeticError("2F1 series did not converge")


def hyp(a,b,c,x):
    # Pfaff for |x|<=2; connection formula at infinity otherwise. No ODE or production Gaunt routine.
    if x>=-2:
        return (1.-x)**(-a)*series(a,c-b,c,x/(x-1.))
    def part(a,b):
        coef=np.exp(loggamma(complex(c))+loggamma(b-a)-loggamma(b)-loggamma(c-a))
        return coef*(-x)**(-a)*series(a,1.-c+a,1.-b+a,1./x)
    return part(a,b)+part(b,a)


def thermal_ff(E,T,nq):
    u,w=roots_laguerre(nq)
    out=0.
    for t,weight in zip(u,w):
        if weight<1e-24: continue
        kf=np.sqrt(t*K_B*T/RY)
        ki=np.sqrt(kf*kf+E)
        a,b=1j/ki,1j/kf
        x=-4.*ki*kf/(ki-kf)**2
        F=hyp(a,b,1.,x)
        dF=a*b*hyp(a+1,b+1,2.,x)
        out+=weight*np.pi*np.sqrt(3.)*x*2.*(F.conjugate()*dF).real/(np.expm1(2*np.pi/ki)*(-np.expm1(-2*np.pi/kf)))
    return out


def hminus_components(T):
    lam=LAM/1.e4
    root=np.sqrt(np.maximum(1/lam-1/1.6419,0.))
    sigma=1e-18*(lam*root)**3*np.polynomial.polynomial.polyval(root,[152.519,49.534,-118.858,92.536,-34.194,4.982])
    saha=(H*H/(2*np.pi*ME*K_B*T))**1.5*np.exp(.754195*1.602176634e-12/(K_B*T))/(4*K_B*T)
    bf=saha*sigma*(-np.expm1(-H*C/(lam*1e-4*K_B*T)))
    coeff=np.array([[2483.346,285.827,-2054.291,2827.776,-1341.537,208.952],
                    [-3449.889,-1158.382,8746.523,-11485.632,5303.609,-812.939],
                    [2200.040,2427.719,-13651.105,16755.524,-7510.494,1132.738],
                    [-696.271,-1841.400,8624.970,-10051.530,4400.067,-655.020],
                    [88.283,444.517,-1863.865,2095.288,-901.788,132.985]])
    # John (1988) Eq. 6, Table 3a. Row n=1 vanishes, first nonzero n=2.
    wave=lam[None,:]**np.array([2,0,-1,-2,-3,-4])[:,None]
    ff=1e-29*((5040/T)**((np.arange(2,7)+1)/2))@coeff@wave
    return bf, ff



def _compute_quantum_opacity_table() -> dict:
    """CGS Saha statistics (n²), shell cross sections (n^-5), and one net stimulated-emission factor."""
    from functools import lru_cache
    temperatures = [4000., 5000., 6000., 7500., 9000., 10000., 12000., 15000., 18000., 22000., 30000.]
    energy = H*C/(LAM*1e-8*RY)
    n = np.arange(1, 257, dtype=float)
    n_min = np.ceil(1/np.sqrt(energy)).astype(int)
    assert n_min.tolist() == [3, 3, 4, 5]
    g = np.zeros((len(LINES), len(n)))
    for i, e in enumerate(energy):
        for shell in range(n_min[i], len(n)+1):
            g[i, shell-1] = gaunt_bf(shell, e)
    for e in (1.00001, 1.4, 3.0):
        k = np.sqrt(e-1)
        stobbe = 8*np.pi*np.sqrt(3)/e*np.exp(-4*np.arctan(k)/k)/(-np.expm1(-2*np.pi/k))
        assert abs(gaunt_bf(1, e)/stobbe-1) < 1e-10
    np.testing.assert_allclose(g[3, [4,6,9]], [.95385476494,1.00453748267,1.03084324615], rtol=1e-10)
    table = {branch: {line: [] for line in LINES} for branch in ("HI_LTE_bf_ff","HI_ff_only","H_minus_LTE")}
    table.update(T_grid_K=temperatures, n_min=n_min.tolist(), n_max=int(n[-1]), phase_function=PHASE_FUNCTION,
                 frozen_sha256_verified=EXPECTED_FROZEN_SHA256, wavelength_vacuum_A=dict(zip(LINES,LAM.tolist())))
    def prefactor(T):
        return (LAM/LAM[0])**3*(-np.expm1(-energy*RY/(K_B*T)))
    @lru_cache(maxsize=None)
    def free_free(T,i):
        return thermal_ff(energy[i], float(T), 64)
    for T in temperatures:
        kT = K_B*T/RY
        pref = prefactor(T)
        ff = np.array([free_free(T,i) for i in range(4)])
        combined = pref*(ff + g@(2/kT*np.exp(1/(kT*n*n))/n**3))
        hm_b, hm_f = hminus_components(T)
        for field, raw in (("HI_LTE_bf_ff",combined),("HI_ff_only",pref*ff),("H_minus_LTE",hm_b+hm_f)):
            for i, line in enumerate(LINES):
                table[field][line].append(float(raw[i]/raw[0]) if field!="H_minus_LTE" or T<=15000 else None)
    for T, expected in [(6000,.57148114942),(10000,2.06174350399)]:
        assert abs(table["H_minus_LTE"]["Paa"][temperatures.index(T)] - expected) < 1e-8
    # Ratios of positive opacity mixtures lie in the convex envelope of the channel ratios.
    # All H I bf shells share the same monotone stimulated-emission ratio. For smooth ff ratios
    # bracket every change of derivative on a log-temperature mesh and refine each stationary point.
    def extrema(fn, lo, hi):
        mesh = np.geomspace(lo, hi, 97)
        vals = np.array([fn(x) for x in mesh])
        candidates = [(float(x),float(y)) for x,y in zip(mesh,vals)]
        for sign in (-1,1):
            for i in np.flatnonzero((sign*vals[1:-1]<sign*vals[:-2]) & (sign*vals[1:-1]<sign*vals[2:]))+1:
                opt = minimize_scalar(lambda x: sign*fn(x), bounds=(mesh[i-1],mesh[i+1]), method="bounded")
                candidates.append((float(opt.x),float(fn(opt.x))))
        return {"min":min(candidates,key=lambda a:a[1]),"max":max(candidates,key=lambda a:a[1])}
    shell_ratio = g[1,2:]/g[0,2:]
    def pref_ratio(T):
        pref=prefactor(T)
        return pref[1]/pref[0]
    def hm_ratio(T,i):
        comp=hminus_components(T)[i]
        return comp[1]/comp[0]
    envelope={"HI_bf_low":extrema(lambda T: shell_ratio.min()*pref_ratio(T),4000,30000),
              "HI_bf_high":extrema(lambda T: shell_ratio.max()*pref_ratio(T),4000,30000),
              "HI_ff":extrema(lambda T: pref_ratio(T)*free_free(T,1)/free_free(T,0),4000,30000),
              "Hminus_bf":extrema(lambda T: hm_ratio(T,0),4000,15000),
              "Hminus_ff":extrema(lambda T: hm_ratio(T,1),4000,15000)}
    table["eta_channel_extrema_T_K_ratio"] = envelope
    table["eta_envelope_definition"] = "Nonnegative mixtures of the tabulated net H I bf shells n<=256 and ff at 4000-30000 K; H-minus bf and ff at 4000-15000 K. Not arbitrary NLTE stimulated emission."
    table["eta_pure_H_min_exact"] = min(v["min"][1] for v in envelope.values())
    table["eta_pure_H_max_exact"] = max(v["max"][1] for v in envelope.values())
    assert 1 < table["eta_pure_H_min_exact"] < table["eta_pure_H_max_exact"]
    OPACITY_CACHE_PATH.write_text(json.dumps(table, indent=2,allow_nan=False)+"\n")
    return table


_OPACITY_TABLE_MEM: dict | None = None


def get_quantum_opacity_table() -> dict:
    global _OPACITY_TABLE_MEM
    if _OPACITY_TABLE_MEM is None:
        if OPACITY_CACHE_PATH.exists():
            _OPACITY_TABLE_MEM = json.loads(OPACITY_CACHE_PATH.read_text())
        else:
            _OPACITY_TABLE_MEM = _compute_quantum_opacity_table()
    return _OPACITY_TABLE_MEM


def pure_h_continuum_opacity_ratio(
    line_name: str,
    T_e: float = 1.0e4,
    x_hminus: float = 0.0,
    opacity_mode: str = "HI_LTE_bf_ff",
) -> float:
    """
    Exact interpolated pure-H continuum opacity ratio kappa_c(line) / kappa_c(H_beta):
      - `opacity_mode="HI_LTE_bf_ff"`: exact H I LTE bound-free (with Paschen 0.8204 um &
        Brackett 1.4584 um jumps) + Sommerfeld free-free;
      - `opacity_mode="HI_ff_only"`: exact Sommerfeld free-free (high-T / sub-LTE limit).
      - `x_hminus > 0` (active for T_e <= 12000 K; smoothly suppressed above 10000-12000 K):
        exact John (1988) H^- bound-free + free-free mixture (zero H^- bf past 1.6419 um).
    """
    tab = get_quantum_opacity_table()
    T_arr = np.asarray(tab["T_grid_K"], dtype=float)
    T_clip = float(np.clip(T_e, T_arr[0], T_arr[-1]))
    vals_hi = np.asarray(tab[opacity_mode][line_name], dtype=float)
    r_hi = float(np.interp(np.log10(T_clip), np.log10(T_arr), vals_hi))

    if x_hminus <= 1e-8 or T_clip >= 12000.0:
        return r_hi

    hm_mask = [v is not None for v in tab["H_minus_LTE"][line_name]]
    T_hm = T_arr[hm_mask]
    vals_hm = np.asarray([v for v in tab["H_minus_LTE"][line_name] if v is not None], dtype=float)
    r_hm = float(np.interp(np.log10(min(T_clip, T_hm[-1])), np.log10(T_hm), vals_hm))
    # Physical H^- thermal dissociation taper between 10000 K and 12000 K:
    w_hm = float(np.clip(x_hminus, 0.0, 0.90))
    if T_clip > 10000.0:
        w_hm *= (12000.0 - T_clip) / 2000.0
    return float((1.0 - w_hm) * r_hi + w_hm * r_hm)


# ============================================================================
# 2. Vectorized Exact Finite-Sphere Girsanov Weights + Exact c_bar_N((1+eps)T)
# ============================================================================
_QUAD_CACHE = {}


def _get_gl(n: int):
    if n not in _QUAD_CACHE:
        _QUAD_CACHE[n] = np.polynomial.legendre.leggauss(n)
    return _QUAD_CACHE[n]


def exact_sphere_girsanov_and_cbar(
    tau_es: float,
    eps: float = 0.0,
    n_r: int = 56,
    n_orders: int = 180,
    compute_cbar: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact finite-sphere Theorem I.3 Girsanov weights:
        w(N; T, eps) = (1 + eps)^{-N} * p_0(N; (1 + eps) * T)
    and exact central-point-source conditional mean angular deflection factor:
        c_bar(N; (1 + eps) * T) = E_eps[sum_{j=1}^N (1 - cos chi_j) | N] / N
                                == E_0[Theta | N; (1 + eps) * T] / N
    computed via 100% vectorized Gauss-Legendre radial quadrature .
    """
    T_eff = float((1.0 + eps) * tau_es)
    w = np.zeros(n_orders + 1)
    cbar = np.ones(n_orders + 1)
    if T_eff <= 1e-8:
        w[0] = np.exp(-T_eff)
        w[1] = (1.0 - w[0]) / (1.0 + eps)
        return w, cbar

    ur, wr0 = _get_gl(n_r)
    r = 0.5 * T_eff * (ur + 1.0)
    wr = 0.5 * T_eff * wr0

    um, wm = _get_gl(40)
    s_max = -r[:, None] * um[None, :] + np.sqrt(
        np.maximum(0.0, T_eff * T_eff - (r[:, None] ** 2) * (1.0 - um[None, :] ** 2))
    )
    esc_rm = np.exp(-s_max)
    esc_0 = 0.5 * (esc_rm @ wm)

    diff = np.abs(r[:, None] - r[None, :])
    np.fill_diagonal(diff, 1.0)
    K00 = (r[:, None] * wr[:, None] / (2.0 * r[None, :])) * (exp1(diff) - exp1(r[:, None] + r[None, :]))
    np.fill_diagonal(K00, 0.0)
    np.fill_diagonal(K00, 1.0 - esc_0 - K00.sum(axis=0))

    q0 = np.exp(-r) * wr
    q0 *= (1.0 - np.exp(-T_eff)) / float(q0.sum())

    if compute_cbar:
        esc_1 = 0.5 * ((esc_rm * um[None, :]) @ wm)
        us, ws = _get_gl(20)
        ri = r[:, None, None]
        rj = r[None, :, None]
        wri = wr[:, None, None]
        s_lo = np.abs(ri - rj)
        s_hi = ri + rj
        # Avoid 0/0 on diagonal (mask diagonal to zero for M_01, M_10 where odd angular symmetry vanishes in thin-shell limit):
        ds = np.where(s_lo > 1e-14, s_hi - s_lo, 1.0)
        s_lo_safe = np.where(s_lo > 1e-14, s_lo, 1.0)
        s = 0.5 * ds * us[None, None, :] + 0.5 * (s_hi + s_lo_safe)
        wt = 0.5 * ds * ws[None, None, :] * (ri * wri / (2.0 * rj)) * (np.exp(-s) / s)
        mu_out_j = (ri * ri - rj * rj - s * s) / (2.0 * rj * s)
        mu_in_i = (ri * ri - rj * rj + s * s) / (2.0 * ri * s)
        M_01 = np.sum(wt * mu_out_j, axis=2)
        M_10 = np.sum(wt * mu_in_i, axis=2)
        np.fill_diagonal(M_01, 0.0)
        np.fill_diagonal(M_10, 0.0)
        q1 = q0.copy()
        h0 = np.zeros(n_r)

    w[0] = np.exp(-T_eff)
    inv_a = 1.0 / (1.0 + eps)
    fac = inv_a
    for n in range(1, n_orders + 1):
        p_n = float(esc_0 @ q0)
        w[n] = fac * p_n
        if compute_cbar:
            th_n = float(esc_0 @ h0 + esc_0 @ q0 - esc_1 @ q1)
            cbar[n] = float(np.clip(th_n / max(n * p_n, 1e-300), 0.25, 1.5))
            h0 = K00 @ (h0 + q0) - M_01 @ q1
            q1 = M_10 @ q0
        q0 = K00 @ q0
        fac *= inv_a
        if fac * float(q0.sum()) < 1e-16 and (n >= 20 or float(q0.sum()) < 1e-15):
            break
    return w, cbar


# ============================================================================
# 3. Profile Summary Metrics & Forward Model Families (baseline Fixed)
# ============================================================================
def profile_summary_stats(v: np.ndarray, dv: float, edges: np.ndarray, L_Hb: np.ndarray,
                          L_Ha: np.ndarray, L_Paa: np.ndarray, L_Pab: np.ndarray) -> dict:
    def single_line_metrics(L_arr: np.ndarray):
        tot = float(L_arr.sum())
        p = L_arr / max(tot, 1e-300)
        var_cont = max(float(np.sum(p * (v ** 2))) - (dv ** 2) / 12.0, 0.0)
        rms = float(np.sqrt(var_cont))
        cdf = np.r_[0.0, np.cumsum(p)]
        v16, v84 = np.interp([0.16, 0.84], cdf, edges)
        return tot, rms, float(v84 - v16)

    Fb, sig_b, w68_b = single_line_metrics(L_Hb)
    Fa, sig_a, w68_a = single_line_metrics(L_Ha)
    Fpa, sig_pa, w68_pa = single_line_metrics(L_Paa)
    Fpb, sig_pb, w68_pb = single_line_metrics(L_Pab)

    D_5bins, Ha_5bins, Hb_5bins = [], [], []
    for lo, hi in BINS_5WIN:
        w_pos = np.maximum(0.0, np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo))
        w_neg = np.maximum(0.0, np.minimum(edges[1:], -lo) - np.maximum(edges[:-1], -hi))
        w_bin = (w_pos + w_neg) / dv
        fa_w = float(w_bin @ L_Ha)
        fb_w = float(w_bin @ L_Hb)
        Ha_5bins.append(fa_w)
        Hb_5bins.append(fb_w)
        D_5bins.append(fa_w / max(fb_w, 1e-300))

    return {
        "F_Hb": Fb, "F_Ha": Fa, "F_Paa": Fpa, "F_Pab": Fpb,
        "D_tot": Fa / max(Fb, 1e-300),
        "sigma_Hb_kms": sig_b, "sigma_Ha_kms": sig_a,
        "sigma_Paa_kms": sig_pa, "sigma_Pab_kms": sig_pb,
        "W68_Hb_kms": w68_b, "W68_Ha_kms": w68_a,
        "W68_Paa_kms": w68_pa, "W68_Pab_kms": w68_pb,
        "R_beta_alpha": sig_b / max(sig_a, 1e-30),
        "R_Paa_alpha": sig_pa / max(sig_a, 1e-30),
        "R_Pab_alpha": sig_pb / max(sig_a, 1e-30),
        "D_5bins": D_5bins,
        "Ha_5bins": Ha_5bins,
        "Hb_5bins": Hb_5bins,
        "D_wing_over_core": D_5bins[-1] / max(D_5bins[0], 1e-30),
    }


def sphere_line_profile(edges, tau_es, eps_l, sigma_0_kms, var_1sc, use_cbar=True):
    """Isotropic spatial kernel, order-averaged thermal angular action. Returns bin flux and order weights."""
    n_ord = 180
    N_idx = np.arange(n_ord+1)
    w_N, cbar_N = exact_sphere_girsanov_and_cbar(tau_es, eps_l, n_r=56, n_orders=n_ord, compute_cbar=use_cbar)
    c_eff = cbar_N if use_cbar else np.ones_like(cbar_N)
    sig_N = np.sqrt(sigma_0_kms ** 2 + N_idx * c_eff * var_1sc)
    hi = edges[1:, None] / (np.sqrt(2.0) * sig_N[None, :])
    lo = edges[:-1, None] / (np.sqrt(2.0) * sig_N[None, :])
    G = 0.5 * (erf(hi) - erf(lo))
    G /= np.maximum(G.sum(axis=0, keepdims=True), 1e-30)
    return G@w_N, w_N


def model_S_cocoon(
    tau_es: float = 2.2,
    T_e: float = 1.0e4,
    sigma_0_kms: float = 180.0,
    eps_cont_hb: float = 0.05,
    x_hminus: float = 0.0,
    D0_src: float = 11.5,
    paa0_over_hb0: float = 0.336,
    pab0_over_hb0: float = 0.163,
    opacity_mode: str = "HI_LTE_bf_ff",
    use_exact_cbar: bool = True,
    dv_kms: float = 20.0,
) -> dict:
    """
    Model Family S (baseline Fixed): Dense 3D spherical Thomson-scattering cocoon with:
      - Exact finite-sphere Theorem I.3 Girsanov weights w_l(N) = (1+eps_l)^{-N} p_0(N; (1+eps_l)T)
      - Exact quantum pure-H (H I bf+ff with Paschen/Brackett jumps OR pure ff + John 1988 H^-)
      - Exact central-source conditional angular deflection factor c_bar_N((1+eps_l)T) (toggleable).
    """
    v, dv, edges = make_velocity_grid(dv_kms=dv_kms)
    var_1sc = 2.0 * (KB_ERG_K * T_e / ME_G) / 1e10
    lines_spec = [
        ("Hb", 1.0),
        ("Ha", D0_src),
        ("Paa", paa0_over_hb0),
        ("Pab", pab0_over_hb0),
    ]
    prof, f_esc, mean_N = {}, {}, {}
    profiles_by_opacity = {}
    for name, L0_rel in lines_spec:
        rat = pure_h_continuum_opacity_ratio(name, T_e=T_e, x_hminus=x_hminus, opacity_mode=opacity_mode)
        eps_l = eps_cont_hb * rat
        if eps_l not in profiles_by_opacity:
            profiles_by_opacity[eps_l] = sphere_line_profile(edges,tau_es,eps_l,sigma_0_kms,var_1sc,use_exact_cbar)
        shape,w_N=profiles_by_opacity[eps_l]
        f_esc[name] = float(w_N.sum())
        mean_N[name] = float(np.arange(len(w_N))@w_N/max(f_esc[name],1e-300))
        prof[name] = L0_rel*shape

    stats = profile_summary_stats(v, dv, edges, prof["Hb"], prof["Ha"], prof["Paa"], prof["Pab"])
    L0_tot = 1.0 + D0_src + paa0_over_hb0 + pab0_over_hb0
    L_esc_tot = stats["F_Hb"] + stats["F_Ha"] + stats["F_Paa"] + stats["F_Pab"]
    return {
        "phase_function": PHASE_FUNCTION,
        "family": "Model_S",
        "opacity_mode": opacity_mode,
        "use_exact_cbar": use_exact_cbar,
        "v_kms": v,
        "dv_kms": dv,
        "profiles": prof,
        "f_esc": f_esc,
        "mean_N": mean_N,
        "L_thermalized_over_L_Ha_obs": (L0_tot - L_esc_tot) / max(stats["F_Ha"], 1e-300),
        "eta_cont_Ha_Hb": pure_h_continuum_opacity_ratio("Ha", T_e=T_e, x_hminus=x_hminus, opacity_mode=opacity_mode),
        "stats": stats,
    }


def model_V_virial_funnel(
    v_K_in_kms: float = 2900.0,
    incl_deg: float = 76.0,
    r_out_over_r_in: float = 32.0,
    gamma_hb: float = 2.25,
    gamma_ha: float = 1.72,
    gamma_paa: float = 1.95,
    gamma_pab: float = 2.05,
    beta_turb: float = 0.28,
    sigma_th_kms: float = 25.0,
    D_inner: float = 3.6,
    D_outer: float = 16.5,
    paa0_over_hb0: float = 0.36,
    pab0_over_hb0: float = 0.17,
    clean_mode: str = "Dr_only",
    dv_kms: float = 20.0,
) -> dict:
    """
    Model Family V (coupled radial decrement formulation):
      - `clean_mode="Dr_only"`: exact self-consistent S_Ha(r) = D(r) * S_Hb(r) with smooth radial
        Case-C decrement transition D(r) from D_inner at R_in to D_outer at R_out (exact D(R_out) == D_outer).
      - `clean_mode="powerlaw"`: exact pure power-law S_l(r) propto r^{-gamma_l} => D(r) = D_inner * (r/R_in)^{gamma_hb - gamma_ha}.
    """
    v, dv, edges = make_velocity_grid(dv_kms=dv_kms)
    sin_i = float(np.sin(np.deg2rad(incl_deg)))

    if r_out_over_r_in <= 1.0 + 1e-7:
        r_grid = np.array([1.0])
        wr_log = np.array([1.0])
    else:
        ur, wr = _get_gl(40)
        ln_max = np.log(r_out_over_r_in)
        r_grid = np.exp(0.5 * ln_max * (ur + 1.0))
        wr_log = 0.5 * ln_max * wr

    up, wp = _get_gl(48)
    phi_grid = 0.5 * np.pi * (up + 1.0)
    wphi = wp / np.sum(wp)

    Ring = np.zeros((len(r_grid), len(v)))
    for ir, r_val in enumerate(r_grid):
        vk = v_K_in_kms / np.sqrt(r_val)
        v_proj = vk * sin_i * np.cos(phi_grid)
        sig_loc = np.hypot(sigma_th_kms, beta_turb * vk)
        hi = (edges[1:, None] - v_proj[None, :]) / (np.sqrt(2.0) * sig_loc)
        lo = (edges[:-1, None] - v_proj[None, :]) / (np.sqrt(2.0) * sig_loc)
        p_ring = (0.5 * (erf(hi) - erf(lo))) @ wphi
        Ring[ir] = p_ring / max(float(p_ring.sum()), 1e-30)

    def rad_weights(gam: float) -> np.ndarray:
        w = wr_log * (r_grid ** (2.0 - gam))
        return w / float(w.sum())

    w_hb = rad_weights(gamma_hb)
    if clean_mode == "Dr_only":
        if r_out_over_r_in <= 1.0 + 1e-7:
            D_r = np.full_like(r_grid, 0.5 * (D_inner + D_outer))
        else:
            frac_ln = np.log(r_grid) / np.log(r_out_over_r_in)
            D_r = D_inner + (D_outer - D_inner) * (frac_ln ** 1.2)
        w_ha = w_hb * D_r
    elif clean_mode == "powerlaw":
        w_ha = w_hb * D_inner * (r_grid ** (gamma_hb - gamma_ha))
    else:
        raise ValueError(clean_mode)

    w_paa = rad_weights(gamma_paa)
    w_pab = rad_weights(gamma_pab)
    prof = {
        "Hb": w_hb @ Ring,
        "Ha": w_ha @ Ring,
        "Paa": paa0_over_hb0 * (w_paa @ Ring),
        "Pab": pab0_over_hb0 * (w_pab @ Ring),
    }
    stats = profile_summary_stats(v, dv, edges, prof["Hb"], prof["Ha"], prof["Paa"], prof["Pab"])
    return {
        "family": "Model_V",
        "clean_mode": clean_mode,
        "v_kms": v,
        "dv_kms": dv,
        "profiles": prof,
        "f_esc": {"Hb": 1.0, "Ha": 1.0, "Paa": 1.0, "Pab": 1.0},
        "L_thermalized_over_L_Ha_obs": 0.0,
        "stats": stats,
    }


def model_SV_conversion_hybrid(
    tau_es: float = 2.1,
    T_e: float = 1.0e4,
    sigma_gas_kms: float = 220.0,
    tau_hb0: float = 8.0,
    eps_th4: float = 0.06,
    eps_th3: float = 0.01,
    D0_src: float = 3.4,
    paa0_over_hb0: float = 0.336,
    pab0_over_hb0: float = 0.163,
    include_ha_resonant_core: bool = True,
    use_exact_cbar: bool = True,
    dv_kms: float = 20.0,
) -> dict:
    """
    Model Family SV (baseline): Inner 3D spherical Thomson-scattered core (exact c_bar_N) traversing
    a geometrically detached, electron-free foreground n=2 neutral hydrogen conversion screen
    (exact 4-line photon-number & Rydberg energy conservation to < 1e-13).
    """
    v, dv, edges = make_velocity_grid(dv_kms=dv_kms)
    base_S = model_S_cocoon(
        tau_es=tau_es, T_e=T_e, sigma_0_kms=sigma_gas_kms, eps_cont_hb=0.0,
        D0_src=D0_src, paa0_over_hb0=paa0_over_hb0, pab0_over_hb0=pab0_over_hb0,
        use_exact_cbar=use_exact_cbar, dv_kms=dv_kms,
    )
    phi_core = bin_gaussian(edges, 0.0, sigma_gas_kms)

    L_hg0_rel = 0.468
    n_hg_in = (L_hg0_rel / E_HG) * (base_S["profiles"]["Hb"] / float(base_S["profiles"]["Hb"].sum()))
    n_hb_in = base_S["profiles"]["Hb"] / E_HB
    n_ha_in = base_S["profiles"]["Ha"] / E_HA
    n_paa_in = base_S["profiles"]["Paa"] / E_PAA
    n_pab_in = base_S["profiles"]["Pab"] / E_PAB

    prof_dop = np.exp(-0.5 * (v / sigma_gas_kms) ** 2)
    eta_hb = -np.expm1(-tau_hb0 * prof_dop)
    eta_hg = -np.expm1(-(TAU_HG_OVER_HB * tau_hb0) * prof_dop)
    eta_ha = -np.expm1(-(TAU_HA_OVER_HB * tau_hb0) * prof_dop) if include_ha_resonant_core else np.zeros_like(v)

    eps_th5 = eps_th4
    abs_hg = float(eta_hg @ n_hg_in)
    n_hg_out = (1.0 - eta_hg) * n_hg_in + (1.0 - eps_th5) * BR_52 * abs_hg * phi_core
    cas_5_to_3 = (1.0 - eps_th5) * BR_53 * abs_hg
    cas_5_to_4 = (1.0 - eps_th5) * BR_54 * abs_hg
    E_BRA = E_HG - E_HB
    E_bra_esc = cas_5_to_4 * E_BRA

    abs_hb = float(eta_hb @ n_hb_in)
    tot_n4_pop = abs_hb + cas_5_to_4
    n_hb_out = (1.0 - eta_hb) * n_hb_in + (1.0 - eps_th4) * (1.0 - BR_43) * tot_n4_pop * phi_core
    cas_4_to_3 = (1.0 - eps_th4) * BR_43 * tot_n4_pop

    n_paa_out = n_paa_in + cas_4_to_3 * phi_core
    n_pab_out = n_pab_in + cas_5_to_3 * phi_core

    abs_ha = float(eta_ha @ n_ha_in)
    n_ha_out = (1.0 - eta_ha) * n_ha_in + ((1.0 - eps_th3) * (abs_ha + cas_4_to_3 + cas_5_to_3)) * phi_core

    # Exact Rydberg energy closure assertion (< 1e-13):
    E_in_tot = float(E_HG * n_hg_in.sum() + E_HB * n_hb_in.sum() + E_HA * n_ha_in.sum() + E_PAA * n_paa_in.sum() + E_PAB * n_pab_in.sum())
    E_out_rad = float(E_HG * n_hg_out.sum() + E_HB * n_hb_out.sum() + E_HA * n_ha_out.sum() + E_PAA * n_paa_out.sum() + E_PAB * n_pab_out.sum() + E_bra_esc)
    E_th_tot = float(eps_th5 * abs_hg * E_HG + eps_th4 * tot_n4_pop * E_HB + eps_th3 * (abs_ha + cas_4_to_3 + cas_5_to_3) * E_HA)
    np.testing.assert_allclose(E_out_rad + E_th_tot, E_in_tot, rtol=1e-13)

    prof = {"Hb": E_HB * n_hb_out, "Ha": E_HA * n_ha_out, "Paa": E_PAA * n_paa_out, "Pab": E_PAB * n_pab_out}
    stats = profile_summary_stats(v, dv, edges, prof["Hb"], prof["Ha"], prof["Paa"], prof["Pab"])
    return {
        "family": "Model_SV",
        "v_kms": v,
        "dv_kms": dv,
        "profiles": prof,
        "f_esc": {
            "Hb": float(prof["Hb"].sum() / (E_HB * n_hb_in.sum())),
            "Ha": float(prof["Ha"].sum() / (E_HA * n_ha_in.sum())),
            "Paa": float(prof["Paa"].sum() / (E_PAA * n_paa_in.sum())),
            "Pab": float(prof["Pab"].sum() / (E_PAB * n_pab_in.sum())),
        },
        "L_thermalized_over_L_Ha_obs": E_th_tot / max(stats["F_Ha"], 1e-30),
        "stats": stats,
    }


# ============================================================================
# 4. Fixed Dimensionless D^{-1/2} PSD Covariance-Cone Distance Solver (#E3 Fix)
# ============================================================================
def psd_covariance_cone_distance(
    S_obs_cond: np.ndarray,
    Sigma_meas: np.ndarray,
    J_perp: np.ndarray,
    scale_diag: np.ndarray | None = None,
    max_latent_std: np.ndarray | None = None,
    n_starts: int = 3,
    seed: int = 42,
) -> dict:
    """
    Solve min_{Sigma_x >= 0, diag(Sigma_x) <= max_latent_std^2}
          || D^{-1/2} (S_obs_cond - Sigma_meas - J_perp Sigma_x J_perp^T) D^{-1/2} ||_F^2,
    where D = diag(scale_diag) (variance scale.).
    Uses exact analytical 1-line optimum if row 2 of J_perp is zero, and kink-free smooth
    analytic-Jacobian box-bounded (s0, s1, rho) TRF solver for 2x2 latent spaces.
    """
    m, p = J_perp.shape
    target = S_obs_cond - Sigma_meas
    if scale_diag is None:
        w_inv = np.ones(m)
    else:
        w_inv = 1.0 / np.sqrt(np.maximum(np.asarray(scale_diag, dtype=float), 1e-12))
    W_mat = w_inv[:, None] * w_inv[None, :]
    max_std_arr = None if max_latent_std is None else np.asarray(max_latent_std, dtype=float)

    if m == 2 and p == 2 and max_std_arr is not None:
        if np.all(J_perp[1, :] == 0.0):
            v_max = (abs(J_perp[0, 0]) * max_std_arr[0] + abs(J_perp[0, 1]) * max_std_arr[1]) ** 2
            v_opt = float(np.clip(target[0, 0], 0.0, v_max))
            mod = np.array([[v_opt, 0.0], [0.0, 0.0]])
            diff = (mod - target) * W_mat
            scale = np.sqrt(v_opt / v_max) if v_max else 0.0
            direction = scale * np.sign(J_perp[0]) * max_std_arr
            Sx = np.outer(direction, direction)
            predicted = J_perp @ Sx @ J_perp.T
            np.testing.assert_allclose(predicted, mod, rtol=1e-12, atol=1e-15)
            return {"d2_cone": float(np.sum(diff ** 2)), "Sigma_x_hat": Sx, "Sigma_pred": predicted + Sigma_meas}

        lb = np.array([0.0, 0.0, -1.0])
        ub = np.array([max_std_arr[0], max_std_arr[1], 1.0])
        M0 = (np.outer(J_perp[:, 0], J_perp[:, 0]) * W_mat).ravel()
        M1 = (np.outer(J_perp[:, 1], J_perp[:, 1]) * W_mat).ravel()
        M2 = ((np.outer(J_perp[:, 0], J_perp[:, 1]) + np.outer(J_perp[:, 1], J_perp[:, 0])) * W_mat).ravel()
        T_vec = (target * W_mat).ravel()

        def resid_2d(par):
            s0, s1, rho = par
            return (s0 * s0) * M0 + (s1 * s1) * M1 + (rho * s0 * s1) * M2 - T_vec

        def jac_2d(par):
            s0, s1, rho = par
            return np.column_stack([2.0 * s0 * M0 + rho * s1 * M2, 2.0 * s1 * M1 + rho * s0 * M2, (s0 * s1) * M2])

        inits = [
            np.array([min(0.06, 0.5 * ub[0]), min(0.14, 0.9 * ub[1]), -0.95]),
            np.array([min(0.04, 0.4 * ub[0]), min(0.05, 0.5 * ub[1]), 0.5]),
            np.array([min(0.15, 0.9 * ub[0]), min(0.15, 0.95 * ub[1]), -0.99]),
        ]
        best_res = None
        for k in range(min(n_starts, len(inits))):
            res = least_squares(resid_2d, inits[k], jac=jac_2d, bounds=(lb, ub), method="trf", ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=80)
            if best_res is None or res.cost < best_res.cost:
                best_res = res
        s0, s1, rho = best_res.x
        Sx = np.array([[s0 * s0, rho * s0 * s1], [rho * s0 * s1, s1 * s1]])
        return {"d2_cone": float(2.0 * best_res.cost), "Sigma_x_hat": Sx, "Sigma_pred": J_perp @ Sx @ J_perp.T + Sigma_meas}

    # General p .= 2 Cholesky fallback:
    tril_idx = np.tril_indices(p)
    n_par = len(tril_idx[0])

    def build_L(x):
        L = np.zeros((p, p))
        L[tril_idx] = x
        if max_std_arr is not None:
            for i in range(p):
                row = L[i, :i + 1]
                nrm = float(np.linalg.norm(row))
                if nrm > max_std_arr[i]:
                    L[i, :i + 1] = row * (max_std_arr[i] / nrm)
        return L

    def resid_gen(x):
        L = build_L(x)
        return ((J_perp @ (L @ L.T) @ J_perp.T - target) * W_mat).ravel()

    rng = np.random.default_rng(seed)
    best_res = None
    for k in range(n_starts):
        x0 = np.zeros(n_par) if k == 0 else rng.normal(0.0, 0.06, size=n_par)
        if k == 0:
            x0[np.cumsum(np.arange(1, p + 1)) - 1] = 0.04
        res = least_squares(resid_gen, x0, method="trf", ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=400)
        if best_res is None or res.cost < best_res.cost:
            best_res = res
    L_hat = build_L(best_res.x)
    Sx = L_hat @ L_hat.T
    return {"d2_cone": float(2.0 * best_res.cost), "Sigma_x_hat": Sx, "Sigma_pred": J_perp @ Sx @ J_perp.T + Sigma_meas}


def run_model_self_checks() -> dict:
    """Mandatory analytical limit, conservation, and exact theorem assertions for baseline engine."""
    verify_frozen_protocol()
    tab = get_quantum_opacity_table()
    # 1. Exact quantum opacity benchmarks (Paschen & Brackett jumps at T=1e4 K):
    eta_ha_1e4 = pure_h_continuum_opacity_ratio("Ha", T_e=1.0e4, opacity_mode="HI_LTE_bf_ff")
    eta_paa_lte_1e4 = pure_h_continuum_opacity_ratio("Paa", T_e=1.0e4, opacity_mode="HI_LTE_bf_ff")
    eta_paa_ff_1e4 = pure_h_continuum_opacity_ratio("Paa", T_e=1.0e4, opacity_mode="HI_ff_only")
    assert 2.20 < eta_ha_1e4 < 2.30 and 6.8 < eta_paa_lte_1e4 < 7.4 and 33.0 < eta_paa_ff_1e4 < 35.0

    # 2. Thin-sphere R_2(0+) -> 1/2 + pi^2/8 and exact c_bar_1(T=3) == 0.7003:
    w_thin, _ = exact_sphere_girsanov_and_cbar(0.01, 0.0, n_r=64, n_orders=20, compute_cbar=False)
    np.testing.assert_allclose(w_thin.sum(), 1.0, atol=1e-13)
    np.testing.assert_allclose(2.0 * w_thin[0] * w_thin[2] / (w_thin[1] ** 2), 0.5 + np.pi ** 2 / 8.0, rtol=2e-3)
    _, cb3 = exact_sphere_girsanov_and_cbar(3.0, 0.0, n_r=56, n_orders=25, compute_cbar=True)
    np.testing.assert_allclose(cb3[1], 0.70026, rtol=2e-3)

    # 3. Exact Girsanov Theorem I.3 & Theorem III.1 wing escape bound in Model S baseline:
    s_abs = model_S_cocoon(tau_es=2.5, T_e=1.0e4, sigma_0_kms=180.0, eps_cont_hb=0.08, D0_src=12.0, use_exact_cbar=True)
    s_no = model_S_cocoon(tau_es=2.5, T_e=1.0e4, sigma_0_kms=180.0, eps_cont_hb=0.0, D0_src=12.0, use_exact_cbar=True)
    d5 = np.array(s_abs["stats"]["D_5bins"])
    assert np.all(np.diff(d5) <= 1e-10), f"STP_infty monotonicity violated: {d5}"
    f_esc_W = s_abs["stats"]["Ha_5bins"][-1] / s_no["stats"]["Ha_5bins"][-1]
    eta_t = s_abs["eta_cont_Ha_Hb"]
    assert f_esc_W <= (d5[-1] / 12.0) ** (eta_t / (eta_t - 1.0)) + 1e-12

    # 4. Model V thin-ring exact second moment & exact D_outer (no double weighting.):
    v_ring = model_V_virial_funnel(v_K_in_kms=2400.0, incl_deg=60.0, r_out_over_r_in=1.0, beta_turb=0.0, sigma_th_kms=40.0, D_inner=3.0, D_outer=3.0, dv_kms=10.0)
    expected_rms = np.sqrt(0.5 * ((2400.0 * np.sin(np.deg2rad(60.0))) ** 2) + 40.0 ** 2)
    np.testing.assert_allclose(v_ring["stats"]["sigma_Ha_kms"], expected_rms, rtol=2e-4)

    # 5. Model SV baseline zero-opacity limit + energy conservation:
    sv0 = model_SV_conversion_hybrid(tau_es=2.0, sigma_gas_kms=220.0, tau_hb0=0.0, D0_src=2.86)
    np.testing.assert_allclose(sv0["stats"]["R_beta_alpha"], 1.0, atol=1e-12)

    J_test = np.array([[.1, 1.], [0., 0.]])
    witness = psd_covariance_cone_distance(np.diag([.16,0.]), np.zeros((2,2)), J_test, max_latent_std=np.array([.5,.5]))
    assert np.max(abs(J_test@witness["Sigma_x_hat"]@J_test.T - np.diag([.16,0.]))) < 1e-12
    # 6. PSD Cone baseline dimensionless D^{-1/2} norm identity (diag(D) gives exact d2 == 2.0):
    D_sc = np.array([0.05 ** 2, 0.25 ** 2])
    c_id = psd_covariance_cone_distance(np.diag(D_sc), np.zeros((2, 2)), np.zeros((2, 2)), scale_diag=D_sc, max_latent_std=np.array([0.5, 0.15]))
    np.testing.assert_allclose(c_id["d2_cone"], 2.0, rtol=1e-12)

    return {
        "eta_Ha_Hb_1e4K_LTE": eta_ha_1e4,
        "eta_Paa_Hb_1e4K_LTE": eta_paa_lte_1e4,
        "eta_Paa_Hb_1e4K_ff": eta_paa_ff_1e4,
        "cbar1_T3": float(cb3[1]),
        "model_S_R_Paa_at_T2p5_eps0p08": float(s_abs["stats"]["R_Paa_alpha"]),
        "cone_DinvSqrt_identity": float(c_id["d2_cone"]),
    }


if __name__ == "__main__":
    print("Building/verifying pipeline baseline forward engine.")
    _OPACITY_TABLE_MEM = _compute_quantum_opacity_table()
    chk = run_model_self_checks()
    print("All forward-model self-checks passed:", chk)
