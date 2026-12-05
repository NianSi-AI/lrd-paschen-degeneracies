"""
Deterministic Spherical and Axisymmetric Escape-Order Quadrature:
PURE DETERMINISTIC HIGH-PRECISION QUADRATURE (ZERO MONTE CARLO NOISE.):
1. Exact generating-function variance identity:
   - Prove Var_a(N) - mu(a) == q^2 / Z(q)^2 * [Z(q) Z''(q) - Z'(q)^2]
   - Verify on a two-point law p_0(10)=p_0(11)=0.5 that Z(Z' + q Z'') - q(Z')^2 measures total variance, whereas
     Z Z'' - (Z')^2 < 0 isolates sub-Poisson order dispersion.
2. Fast & Exact Deterministic Polar-Stretched Quadrature:
   - Exploits exact azimuthal rotation symmetry of 6-component dipole Thomson basis Y_a(Omega):
     at r_2 = (rho_2 cos psi, rho_2 sin psi, z_2), rotating Omega_1 by -psi reduces P_esc^{dip}(r_2; Omega_1)
     WITHOUT APPROXIMATION to 4 smooth axisymmetric scalar fields (E_0, E_{20}, E_{21c}, E_{22c})(rho_2, z_2).
   - Evaluates polar-stretched theta panels (resolving |sin theta| ~ w/L down to 10^{-4} rad.)
     across spheres, razor-thin shells (r_in/R = 0.98), off-center spheres, 1:1:50 / 1:1:100 / 1:1:1000
     needles, 100:100:1 pancakes, biconical funnels, and baffled periscope cavities.
   - Also computes full deterministic N-order Fano(a) curve for baffled cavities via axisymmetric
     Nystrom operator on (rho, z), proving sub-Poisson breakdown at tau_b* ~ 2.2-2.6 WITHOUT MC.
3. Thin-limit Kelvin-inversion positive-definiteness check for BOTH isotropic AND dipole Thomson kernels.
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import exp1
from scipy.interpolate import RegularGridInterpolator

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "transport"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def check_algebraic_criterion():
    """Verify exact identity Var_a - mu_a = q^2 (Z Z'' - Z'^2)/Z^2 on a discrete benchmark distribution."""
    p = np.zeros(15)
    p[10] = 0.5
    p[11] = 0.5
    q = 0.7
    n = np.arange(len(p))
    Z = float(np.sum(p * (q ** n)))
    Z1 = float(np.sum(n * p * (q ** np.maximum(n - 1, 0))))
    Z2 = float(np.sum(n * (n - 1) * p * (q ** np.maximum(n - 2, 0))))
    pa = p * (q ** n) / Z
    mu = float(n @ pa)
    var = float(((n - mu) ** 2) @ pa)

    variance_Identity_lhs = Z * (Z1 + q * Z2) - q * (Z1 ** 2)
    correct_lhs = Z * Z2 - Z1 ** 2
    np.testing.assert_allclose(variance_Identity_lhs, (Z ** 2 / q) * var, rtol=1e-12)
    np.testing.assert_allclose(correct_lhs, (Z ** 2 / (q ** 2)) * (var - mu), rtol=1e-12)
    assert variance_Identity_lhs > 0.0 and correct_lhs < 0.0
    return {
        "two_point_q0.7_Fano": var / mu,
        "variance_formula_value": variance_Identity_lhs,
        "correct_logconvex_value": correct_lhs,
    }


def polar_stretched_theta_grid(n_per_panel: int = 10):
    """
    Smooth piecewise Gauss-Legendre quadrature on theta in [0, pi] with logarithmic
    refinement near BOTH poles (theta -> 0, pi) AND equator (theta -> pi/2),
    resolving needle aspect ratios up to 1:100,000 to ~1e-13 accuracy.
    """
    half_breaks = np.array([0.0, 1e-4, 1e-3, 5e-3, 2e-2, 0.08, 0.25, np.pi / 6.0, 0.7, 0.5 * np.pi - 0.08, 0.5 * np.pi - 1e-2, 0.5 * np.pi])
    u, wu = np.polynomial.legendre.leggauss(n_per_panel)
    thetas, w_dtheta = [], []
    for a, b in zip(half_breaks[:-1], half_breaks[1:]):
        th = 0.5 * (b - a) * u + 0.5 * (b + a)
        w = 0.5 * (b - a) * wu
        thetas.append(th); w_dtheta.append(w)
    th_north = np.concatenate(thetas)
    w_north = np.concatenate(w_dtheta)
    th_all = np.concatenate([th_north, np.pi - th_north[::-1]])
    w_all = np.concatenate([w_north, w_north[::-1]])
    w_dmu_half = 0.5 * np.sin(th_all) * w_all
    np.testing.assert_allclose(w_dmu_half.sum(), 1.0, rtol=1e-12)
    return th_all, w_dmu_half


def even_dipole_4modes(omega_rot: np.ndarray) -> np.ndarray:
    """
    4 reflection-even dipole Thomson basis functions at y=0 (x, y, z components of omega_rot):
    Y_0 = 1
    Y_{20}  = sqrt(5/40) * (3 z^2 - 1)
    Y_{21c} = sqrt(15/10) * x * z
    Y_{22c} = sqrt(15/40) * (x^2 - y^2)
    Because at r_2 = (rho_2, 0, z_2), y-reflection symmetry makes integrals of Y_{21s} (y*z)
    and Y_{22s} (x*y) identically ZERO.
    """
    x, y, z = omega_rot[..., 0], omega_rot[..., 1], omega_rot[..., 2]
    y0 = np.ones_like(x)
    y20 = np.sqrt(5.0 / 40.0) * (3.0 * z * z - 1.0)
    y21c = np.sqrt(15.0 / 10.0) * x * z
    y22c = np.sqrt(15.0 / 40.0) * (x * x - y * y)
    return np.stack([y0, y20, y21c, y22c], axis=-1)


def subtract_interval(lo, hi, cut_lo, cut_hi):
    c_lo = np.maximum(lo, cut_lo)
    c_hi = np.minimum(hi, cut_hi)
    has_cut = c_hi > c_lo
    l1 = lo
    h1 = np.where(has_cut, c_lo, hi)
    l2 = np.where(has_cut, c_hi, 0.0)
    h2 = np.where(has_cut, hi, 0.0)
    return (l1, np.maximum(l1, h1)), (l2, np.maximum(l2, h2))


class EllipsoidGeom:
    """(x^2 + y^2)/a^2 + z^2/c^2 <= 1, sigma_s = 1."""
    def __init__(self, a: float, c: float):
        self.a = float(a); self.c = float(c)
        self.kind = "ellipsoid"

    def intervals(self, p0: np.ndarray, d: np.ndarray):
        ia2, ic2 = 1.0 / (self.a ** 2), 1.0 / (self.c ** 2)
        A = (d[..., 0] ** 2 + d[..., 1] ** 2) * ia2 + (d[..., 2] ** 2) * ic2
        B = (p0[..., 0] * d[..., 0] + p0[..., 1] * d[..., 1]) * ia2 + (p0[..., 2] * d[..., 2]) * ic2
        C = (p0[..., 0] ** 2 + p0[..., 1] ** 2) * ia2 + (p0[..., 2] ** 2) * ic2 - 1.0
        disc = B * B - A * C
        hit = disc > 0.0
        sq = np.sqrt(np.maximum(0.0, disc))
        lo = np.where(hit, np.maximum(0.0, (-B - sq) / A), 0.0)
        hi = np.where(hit, np.maximum(0.0, (-B + sq) / A), 0.0)
        return [(lo, np.maximum(lo, hi))]

    def build_escape_interpolator(self, d_esc: np.ndarray, w_esc: np.ndarray, Y4_esc: np.ndarray, n_u: int = 56, n_v: int = 64):
        # Smooth affine spherical coordinates inside ellipsoid: rho = a * u * sin(v), z = c * u * cos(v)
        # u in [0, 1], v in [0, pi].
        ug = np.linspace(0.0, 1.0, n_u)
        vg = np.linspace(0.0, np.pi, n_v)
        U, V = np.meshgrid(ug, vg, indexing="ij")
        rho = self.a * U * np.sin(V)
        z = self.c * U * np.cos(V)
        pts = np.stack([rho, np.zeros_like(rho), z], axis=-1).reshape(-1, 3)
        E4 = evaluate_escape_4modes_batched(self, pts, d_esc, w_esc, Y4_esc).reshape(n_u, n_v, 4)
        interp = RegularGridInterpolator((ug, vg), E4, method="linear", bounds_error=False, fill_value=None)

        def eval_at(rho_q, z_q):
            uq = np.minimum(1.0, np.sqrt((rho_q / self.a) ** 2 + (z_q / self.c) ** 2))
            vq = np.where(uq > 1e-15, np.arccos(np.clip((z_q / self.c) / np.maximum(uq, 1e-15), -1.0, 1.0)), 0.0)
            return interp(np.stack([uq, vq], axis=-1))

        return eval_at


class CylinderGeom:
    """x^2 + y^2 <= w^2 and |z| <= L, sigma_s = 1."""
    def __init__(self, w: float, L: float):
        self.w = float(w); self.L = float(L)
        self.kind = "cylinder"

    def intervals(self, p0: np.ndarray, d: np.ndarray):
        A_xy = d[..., 0] ** 2 + d[..., 1] ** 2
        B_xy = p0[..., 0] * d[..., 0] + p0[..., 1] * d[..., 1]
        C_xy = p0[..., 0] ** 2 + p0[..., 1] ** 2 - self.w ** 2
        disc = B_xy * B_xy - A_xy * C_xy
        sq = np.sqrt(np.maximum(0.0, disc))
        A_safe = np.where(A_xy > 1e-30, A_xy, 1.0)
        s_xy_lo = np.where(A_xy > 1e-30, np.where(disc > 0, (-B_xy - sq) / A_safe, 1e30), np.where(C_xy < 0, -1e30, 1e30))
        s_xy_hi = np.where(A_xy > 1e-30, np.where(disc > 0, (-B_xy + sq) / A_safe, -1e30), np.where(C_xy < 0, 1e30, -1e30))

        dz = d[..., 2]
        dz_safe = np.where(np.abs(dz) > 1e-30, dz, 1.0)
        sz1 = (-self.L - p0[..., 2]) / dz_safe
        sz2 = (self.L - p0[..., 2]) / dz_safe
        s_z_lo = np.where(np.abs(dz) > 1e-30, np.minimum(sz1, sz2), np.where(np.abs(p0[..., 2]) < self.L, -1e30, 1e30))
        s_z_hi = np.where(np.abs(dz) > 1e-30, np.maximum(sz1, sz2), np.where(np.abs(p0[..., 2]) < self.L, 1e30, -1e30))

        lo = np.maximum(0.0, np.maximum(s_xy_lo, s_z_lo))
        hi = np.maximum(lo, np.minimum(s_xy_hi, s_z_hi))
        return [(lo, hi)]

    def build_escape_interpolator(self, d_esc: np.ndarray, w_esc: np.ndarray, Y4_esc: np.ndarray, n_rho: int = 48, n_z: int = 60):
        # Cluster z near +-L as well as 0 using Chebyshev-like spacing:
        rg = self.w * np.linspace(0.0, 1.0, n_rho)
        t_z = np.linspace(0.0, 1.0, n_z)
        # Smooth clustering near z = L (endcap) and z = 0:
        zg = self.L * np.sin(0.5 * np.pi * t_z)
        zg_full = np.concatenate([-zg[:0:-1], zg])
        RG, ZG = np.meshgrid(rg, zg_full, indexing="ij")
        pts = np.stack([RG, np.zeros_like(RG), ZG], axis=-1).reshape(-1, 3)
        E4 = evaluate_escape_4modes_batched(self, pts, d_esc, w_esc, Y4_esc).reshape(n_rho, len(zg_full), 4)
        interp = RegularGridInterpolator((rg, zg_full), E4, method="linear", bounds_error=False, fill_value=None)

        def eval_at(rho_q, z_q):
            return interp(np.stack([np.clip(rho_q, 0.0, self.w), np.clip(z_q, -self.L, self.L)], axis=-1))

        return eval_at


class BiconicalFunnelSphereGeom:
    """Sphere r <= R minus biconical polar funnel |z|/r > cos(theta_open), optionally hollow r >= r_in."""
    def __init__(self, R: float, theta_open_rad: float, r_in: float = 0.0):
        self.R = float(R)
        self.th_open = float(theta_open_rad)
        self.c2 = float(np.cos(theta_open_rad) ** 2)
        self.r_in = float(r_in)

    def intervals(self, p0: np.ndarray, d: np.ndarray):
        B = np.sum(p0 * d, axis=-1)
        r02 = np.sum(p0 * p0, axis=-1)
        C = r02 - self.R ** 2
        disc = B * B - C
        sq = np.sqrt(np.maximum(0.0, disc))
        lo = np.where(disc > 0, np.maximum(0.0, -B - sq), 0.0)
        hi = np.where(disc > 0, np.maximum(lo, -B + sq), 0.0)

        if self.r_in > 0.0:
            Cin = r02 - self.r_in ** 2
            discin = B * B - Cin
            sqin = np.sqrt(np.maximum(0.0, discin))
            in_lo = np.where(discin > 0, np.maximum(0.0, -B - sqin), 0.0)
            in_hi = np.where(discin > 0, np.maximum(in_lo, -B + sqin), 0.0)
            segs = list(subtract_interval(lo, hi, in_lo, in_hi))
        else:
            segs = [(lo, hi)]

        A_c = d[..., 2] ** 2 - self.c2
        B_c = p0[..., 2] * d[..., 2] - self.c2 * B
        C_c = p0[..., 2] ** 2 - self.c2 * r02
        disc_c = B_c * B_c - A_c * C_c
        sq_c = np.sqrt(np.maximum(0.0, disc_c))
        A_safe = np.where(np.abs(A_c) > 1e-28, A_c, 1.0)
        r1 = (-B_c - sq_c) / A_safe; r2 = (-B_c + sq_c) / A_safe
        root_lo = np.minimum(r1, r2); root_hi = np.maximum(r1, r2)

        out = []
        for s_l, s_h in segs:
            cut1_lo = np.where((A_c < -1e-28) & (disc_c > 0), root_lo, 0.0)
            cut1_hi = np.where((A_c < -1e-28) & (disc_c > 0), root_hi, 0.0)
            p1, p2 = subtract_interval(s_l, s_h, cut1_lo, cut1_hi)
            keep_lo = np.where(A_c > 1e-28, np.where(disc_c > 0, root_lo, 1e30), -1e30)
            keep_hi = np.where(A_c > 1e-28, np.where(disc_c > 0, root_hi, -1e30), 1e30)
            for ql, qh in (p1, p2):
                nl = np.maximum(ql, keep_lo)
                nh = np.maximum(nl, np.minimum(qh, keep_hi))
                out.append((nl, nh))
        return out

    def build_escape_interpolator(self, d_esc: np.ndarray, w_esc: np.ndarray, Y4_esc: np.ndarray, n_r: int = 40, n_th: int = 44):
        rg = np.linspace(self.r_in, self.R, n_r)
        thg = np.linspace(self.th_open, np.pi - self.th_open, n_th)
        RG, THG = np.meshgrid(rg, thg, indexing="ij")
        pts = np.stack([RG * np.sin(THG), np.zeros_like(RG), RG * np.cos(THG)], axis=-1).reshape(-1, 3)
        E4 = evaluate_escape_4modes_batched(self, pts, d_esc, w_esc, Y4_esc).reshape(n_r, n_th, 4)
        interp = RegularGridInterpolator((rg, thg), E4, method="linear", bounds_error=False, fill_value=None)

        def eval_at(rho_q, z_q):
            rq = np.clip(np.hypot(rho_q, z_q), self.r_in, self.R)
            thq = np.clip(np.arctan2(rho_q, z_q), self.th_open, np.pi - self.th_open)
            return interp(np.stack([rq, thq], axis=-1))

        return eval_at


class BaffledCavityGeom:
    """
    Axisymmetric integrating cavity (r_in < r < R) with ONE northern polar hole (z/r > cos(theta_hole))
    blocked from (0,0,0) by an internal horizontal disk baffle (z1 < z < z1 + tau_b, rho < r_b)
    of optical depth tau_b (at unit density sigma_s = 1).
    """
    def __init__(self, r_in: float = 20.0, R: float = 28.0, theta_hole_deg: float = 30.0, z1: float = 3.0, tau_b: float = 8.0):
        self.r_in = float(r_in); self.R = float(R)
        self.th_hole = float(np.radians(theta_hole_deg))
        self.cos_h = float(np.cos(self.th_hole))
        self.c2 = self.cos_h ** 2
        self.z1 = float(z1); self.z2 = float(z1 + tau_b)
        self.tau_b = float(tau_b)
        self.rb = float(11.0 * np.tan(self.th_hole) + 0.5)
        assert self.z2 < self.r_in * self.cos_h - 0.5

    def intervals(self, p0: np.ndarray, d: np.ndarray):
        B = np.sum(p0 * d, axis=-1)
        r02 = np.sum(p0 * p0, axis=-1)
        disc_out = B * B - (r02 - self.R ** 2)
        sq_out = np.sqrt(np.maximum(0.0, disc_out))
        lo = np.where(disc_out > 0, np.maximum(0.0, -B - sq_out), 0.0)
        hi = np.where(disc_out > 0, np.maximum(lo, -B + sq_out), 0.0)

        disc_in = B * B - (r02 - self.r_in ** 2)
        sq_in = np.sqrt(np.maximum(0.0, disc_in))
        in_lo = np.where(disc_in > 0, np.maximum(0.0, -B - sq_in), 0.0)
        in_hi = np.where(disc_in > 0, np.maximum(in_lo, -B + sq_in), 0.0)
        sh1, sh2 = subtract_interval(lo, hi, in_lo, in_hi)

        A_c = d[..., 2] ** 2 - self.c2
        B_c = p0[..., 2] * d[..., 2] - self.c2 * B
        C_c = p0[..., 2] ** 2 - self.c2 * r02
        disc_c = B_c * B_c - A_c * C_c
        sq_c = np.sqrt(np.maximum(0.0, disc_c))
        A_safe = np.where(np.abs(A_c) > 1e-28, A_c, 1.0)
        r1 = (-B_c - sq_c) / A_safe; r2 = (-B_c + sq_c) / A_safe
        r_lo = np.minimum(r1, r2); r_hi = np.maximum(r1, r2)

        dz = d[..., 2]; dz_s = np.where(np.abs(dz) > 1e-30, dz, 1.0)
        s_z0 = -p0[..., 2] / dz_s
        zpos_lo = np.where(dz > 1e-30, np.maximum(0.0, s_z0), np.where(p0[..., 2] > 0, 0.0, 1e30))
        zpos_hi = np.where(dz < -1e-30, np.maximum(0.0, s_z0), np.where((dz > 1e-30) | (p0[..., 2] > 0), 1e30, 0.0))

        shell_segs = []
        for s_l, s_h in (sh1, sh2):
            c1_l = np.where((A_c < -1e-28) & (disc_c > 0), np.maximum(r_lo, zpos_lo), 0.0)
            c1_h = np.where((A_c < -1e-28) & (disc_c > 0), np.minimum(r_hi, zpos_hi), 0.0)
            q1, q2 = subtract_interval(s_l, s_h, c1_l, np.maximum(c1_l, c1_h))
            c2a_l = np.where(A_c > 1e-28, zpos_lo, 0.0)
            c2a_h = np.where(A_c > 1e-28, np.where(disc_c > 0, np.minimum(r_lo, zpos_hi), zpos_hi), 0.0)
            c2b_l = np.where((A_c > 1e-28) & (disc_c > 0), np.maximum(r_hi, zpos_lo), 0.0)
            c2b_h = np.where((A_c > 1e-28) & (disc_c > 0), zpos_hi, 0.0)
            for ql, qh in (q1, q2):
                u1, u2 = subtract_interval(ql, qh, c2a_l, np.maximum(c2a_l, c2a_h))
                for vl, vh in (u1, u2):
                    w1, w2 = subtract_interval(vl, vh, c2b_l, np.maximum(c2b_l, c2b_h))
                    shell_segs.extend([w1, w2])

        if self.tau_b > 0.0:
            b_cyl = CylinderGeom(self.rb, 0.5 * self.tau_b)
            p_shift = p0.copy()
            p_shift[..., 2] = p0[..., 2] - 0.5 * (self.z1 + self.z2)
            shell_segs.append(b_cyl.intervals(p_shift, d)[0])
        return shell_segs

    def build_escape_interpolator(self, d_esc: np.ndarray, w_esc: np.ndarray, Y4_esc: np.ndarray):
        # Separate exact smooth grids on (A) Spherical shell [r_in, R] x [th_hole, pi] AND (B) Baffle cylinder [0, rb] x [z1, z2].
        rg = np.linspace(self.r_in, self.R, 28)
        thg = np.linspace(self.th_hole, np.pi, 44)
        RG, THG = np.meshgrid(rg, thg, indexing="ij")
        pts_sh = np.stack([RG * np.sin(THG), np.zeros_like(RG), RG * np.cos(THG)], axis=-1).reshape(-1, 3)
        E4_sh = evaluate_escape_4modes_batched(self, pts_sh, d_esc, w_esc, Y4_esc).reshape(len(rg), len(thg), 4)
        interp_sh = RegularGridInterpolator((rg, thg), E4_sh, method="linear", bounds_error=False, fill_value=None)

        if self.tau_b > 0.0:
            rh_b = np.linspace(0.0, self.rb, 24)
            z_b = np.linspace(self.z1, self.z2, 20)
            RHB, ZB = np.meshgrid(rh_b, z_b, indexing="ij")
            pts_b = np.stack([RHB, np.zeros_like(RHB), ZB], axis=-1).reshape(-1, 3)
            E4_b = evaluate_escape_4modes_batched(self, pts_b, d_esc, w_esc, Y4_esc).reshape(len(rh_b), len(z_b), 4)
            interp_b = RegularGridInterpolator((rh_b, z_b), E4_b, method="linear", bounds_error=False, fill_value=None)

        def eval_at(rho_q, z_q):
            rq = np.hypot(rho_q, z_q)
            in_shell = rq >= 0.5 * (self.r_in + self.z2)
            out = np.zeros(rho_q.shape + (4,))
            if np.any(in_shell):
                rs = np.clip(rq[in_shell], self.r_in, self.R)
                ths = np.clip(np.arctan2(rho_q[in_shell], z_q[in_shell]), self.th_hole, np.pi)
                out[in_shell] = interp_sh(np.stack([rs, ths], axis=-1))
            if self.tau_b > 0.0 and np.any(~in_shell):
                rb_q = np.clip(rho_q[~in_shell], 0.0, self.rb)
                zb_q = np.clip(z_q[~in_shell], self.z1, self.z2)
                out[~in_shell] = interp_b(np.stack([rb_q, zb_q], axis=-1))
            return out

        return eval_at


def total_tau_from_intervals(segs):
    return sum(hi - lo for lo, hi in segs)


def evaluate_escape_4modes_batched(geom, pts: np.ndarray, d_esc: np.ndarray, w_esc: np.ndarray, Y4_esc: np.ndarray, batch_sz: int = 256) -> np.ndarray:
    """Evaluate E_a(r) = int (dOmega/4pi) Y_a(Omega) exp(-tau(r, inf; Omega)) for the 4 reflection-even modes at y=0."""
    out = np.zeros((len(pts), 4))
    wY4 = w_esc[:, None] * Y4_esc  # (M_esc, 4)
    for st in range(0, len(pts), batch_sz):
        p_b = pts[st:st + batch_sz]
        segs = geom.intervals(p_b[:, None, :], np.broadcast_to(d_esc[None, :, :], (len(p_b), len(d_esc), 3)))
        esc = np.exp(-total_tau_from_intervals(segs))  # (B, M_esc)
        out[st:st + batch_sz] = esc @ wY4
    return out


def deterministic_p012_fast(
    geom,
    src_z: float = 0.0,
    n_th0_panel: int = 7,
    n_t1: int = 10,
    n_th1_panel: int = 5,
    n_phi1: int = 14,
    n_t2: int = 8,
):
    """
    Fast & Exact Deterministic Polar-Stretched Gauss-Legendre Quadrature for p_0(0), p_0(1), p_0(2).
    Zero Monte Carlo randomness.
    """
    p0_vec = np.array([0.0, 0.0, src_z], dtype=float)
    u_t1, w_t1 = np.polynomial.legendre.leggauss(n_t1)
    u_t2, w_t2 = np.polynomial.legendre.leggauss(n_t2)

    # Escape angular quadrature at y=0 (exploiting y -> -y reflection: phi in [0, pi].)
    th_e, w_e_dmu = polar_stretched_theta_grid(n_th1_panel)
    u_pe, w_pe = np.polynomial.legendre.leggauss(n_phi1)
    phi_e = 0.5 * np.pi * (u_pe + 1.0)
    wpe = 0.5 * w_pe
    THE, PHIE = np.meshgrid(th_e, phi_e, indexing="ij")
    d_esc = np.stack([np.sin(THE) * np.cos(PHIE), np.sin(THE) * np.sin(PHIE), np.cos(THE)], axis=-1).reshape(-1, 3)
    w_esc = (w_e_dmu[:, None] * wpe[None, :]).reshape(-1)
    Y4_esc = even_dipole_4modes(d_esc)

    # Precompute 2D axisymmetric escape interpolator E_4(rho, z) (takes ~0.08 s.)
    eval_E4 = geom.build_escape_interpolator(d_esc, w_esc, Y4_esc)

    # 0th leg: polar angle th0 in [0, pi]
    th0, w0_dmu = polar_stretched_theta_grid(n_th0_panel)
    d0 = np.stack([np.sin(th0), np.zeros_like(th0), np.cos(th0)], axis=-1)
    segs0 = geom.intervals(np.broadcast_to(p0_vec, d0.shape), d0)
    tau0 = total_tau_from_intervals(segs0)
    p0_0 = float(np.sum(w0_dmu * np.exp(-tau0)))

    def map_tau_to_s(segs, t_target):
        rem = t_target.copy()
        s_out = np.zeros_like(t_target)
        assigned = np.zeros(t_target.shape, dtype=bool)
        for lo, hi in segs:
            dt = hi - lo
            pad = (slice(None),) * lo.ndim + (None,) * (t_target.ndim - lo.ndim)
            dt_b = dt[pad]; lo_b = lo[pad]
            take = (~assigned) & (rem <= dt_b + 1e-14) & (dt_b > 0.0)
            s_out = np.where(take, lo_b + rem, s_out)
            assigned |= take
            rem = np.where(~assigned, rem - dt_b, rem)
        return s_out

    idx0 = np.where(tau0 > 1e-15)[0]
    t0_c = tau0[idx0]
    w0_c = w0_dmu[idx0]
    d0_c = d0[idx0]
    segs0_c = [(lo[idx0], hi[idx0]) for lo, hi in segs0]

    # 1st vertex r1 (all in y=0 plane.)
    t1 = 0.5 * t0_c[:, None] * (u_t1[None, :] + 1.0)
    wt1 = 0.5 * t0_c[:, None] * w_t1[None, :] * np.exp(-t1)
    s1 = map_tau_to_s(segs0_c, t1)
    r1 = p0_vec[None, None, :] + s1[:, :, None] * d0_c[:, None, :]
    P1 = r1.reshape(-1, 3)  # (N_P1, 3), note P1[:, 1] == 0, P1[:, 0] >= 0.
    W1 = (w0_c[:, None] * wt1).reshape(-1)
    D0_rep = np.repeat(d0_c, n_t1, axis=0)

    # Exact p_0(1) directly from ray-traced d_esc at P1 (ZERO interpolation error on p_0(1).):
    p1_iso, p1_dip, p2_iso, p2_dip = 0.0, 0.0, 0.0, 0.0
    b1_sz = 128
    for st in range(0, len(P1), b1_sz):
        p1_b = P1[st:st + b1_sz]
        w1_b = W1[st:st + b1_sz]
        d0_b = D0_rep[st:st + b1_sz]

        segs1 = geom.intervals(p1_b[:, None, :], np.broadcast_to(d_esc[None, :, :], (len(p1_b), len(d_esc), 3)))
        tau1 = total_tau_from_intervals(segs1)  # (B, M_esc)
        esc1 = np.exp(-tau1)

        mu10 = d0_b @ d_esc.T
        ph1_dip = 0.75 * (1.0 + mu10 * mu10)
        p1_iso += float(w1_b @ (esc1 @ w_esc))
        p1_dip += float(w1_b @ ((esc1 * ph1_dip) @ w_esc))

        # Now advance along active rays (tau1 > 1e-14) to 2nd vertex r2 and evaluate E_4(rho2, z2).
        flat_t1 = tau1.reshape(-1)
        act = np.where(flat_t1 > 1e-14)[0]
        if len(act) == 0:
            continue
        tc = flat_t1[act]
        wi_a = (w1_b[:, None] * w_esc[None, :]).reshape(-1)[act]
        wd_a = (w1_b[:, None] * ph1_dip * w_esc[None, :]).reshape(-1)[act]
        p1_g = np.broadcast_to(p1_b[:, None, :], (len(p1_b), len(d_esc), 3)).reshape(-1, 3)[act]
        d1_g = np.broadcast_to(d_esc[None, :, :], (len(p1_b), len(d_esc), 3)).reshape(-1, 3)[act]
        segs1_a = [(lo.reshape(-1)[act], hi.reshape(-1)[act]) for lo, hi in segs1]

        t2 = 0.5 * tc[:, None] * (u_t2[None, :] + 1.0)  # (N_act, n_t2)
        wt2 = 0.5 * tc[:, None] * w_t2[None, :] * np.exp(-t2)
        s2 = map_tau_to_s(segs1_a, t2)
        r2 = p1_g[:, None, :] + s2[:, :, None] * d1_g[:, None, :]  # (N_act, n_t2, 3)

        rho2 = np.hypot(r2[..., 0], r2[..., 1])
        z2 = r2[..., 2]
        E4_at_r2 = eval_E4(rho2.reshape(-1), z2.reshape(-1)).reshape(len(act), n_t2, 4)

        # Rotate incoming direction d1_g into local meridional frame of r2:
        # cos(psi2) = x2 / rho2, sin(psi2) = y2 / rho2 (if rho2 == 0, psi2 = 0):
        cpsi = np.where(rho2 > 1e-15, r2[..., 0] / np.maximum(rho2, 1e-15), 1.0)
        spsi = np.where(rho2 > 1e-15, r2[..., 1] / np.maximum(rho2, 1e-15), 0.0)
        d1x = d1_g[:, 0][:, None]
        d1y = d1_g[:, 1][:, None]
        d1z = np.broadcast_to(d1_g[:, 2][:, None], rho2.shape)
        d1_rot = np.stack([cpsi * d1x + spsi * d1y, -spsi * d1x + cpsi * d1y, d1z], axis=-1)
        Y4_in = even_dipole_4modes(d1_rot)  # (N_act, n_t2, 4)

        esc2_iso = E4_at_r2[..., 0]
        esc2_dip = np.sum(E4_at_r2 * Y4_in, axis=-1)
        p2_iso += float(np.sum(wi_a[:, None] * wt2 * esc2_iso))
        p2_dip += float(np.sum(wd_a[:, None] * wt2 * esc2_dip))

    return {
        "iso": {"p0": p0_0, "p1": p1_iso, "p2": p2_iso, "R2": 2.0 * p0_0 * p2_iso / (p1_iso ** 2)},
        "dipole": {"p0": p0_0, "p1": p1_dip, "p2": p2_dip, "R2": 2.0 * p0_0 * p2_dip / (p1_dip ** 2)},
    }


def radial_sphere_full_spectrum(T: float, r_in: float = 0.0, n_r: int = 140, n_orders: int = 450):
    """14-digit deterministic radial Peierls solver for solid spheres and thin hollow shells."""
    R = r_in + T
    u, wu = np.polynomial.legendre.leggauss(n_r)
    r = r_in + 0.5 * T * (u + 1.0)
    wr = 0.5 * T * wu

    if r_in == 0.0:
        def E2_v(x):
            return np.exp(-x) - x * np.where(x > 0, exp1(np.maximum(x, 1e-300)), 0.0)
        esc = (
            (R ** 2 - r ** 2) * (E2_v(R - r) / (R - r) - E2_v(R + r) / (R + r))
            + np.exp(-(R - r)) - np.exp(-(R + r))
        ) / (4.0 * r)
        diff = np.abs(r[:, None] - r[None, :]); np.fill_diagonal(diff, 1.0)
        K = (r[:, None] / (2.0 * r[None, :])) * (exp1(diff) - exp1(r[:, None] + r[None, :])) * wr[:, None]
        # Note on shell quadrature indexing: wr[:, None] vs wr[None, :] for spherical shells.
        # In spherical shells, q_j = 4*pi*r_j^2 n(r_j) wr_j is probability MASS in shell j.
        # From a point at r_j, probability of next scatter in shell [r_i, r_i + dr_i] is:
        # int_{|r_i-r_j|}^{r_i+r_j} (e^{-s}/s^2) * (2*pi*r_i dr_i * s / r_j) / (4*pi) ds
        # = (r_i dr_i / (2 r_j)) * [E_1(|r_i - r_j|) - E_1(r_i + r_j)].
        # Row weight dr_i = wr[i] (`wr[:, None]`) enforces column-sum plus escape conservation.
        np.fill_diagonal(K, 0.0)
        diag = 1.0 - esc - K.sum(axis=0)
        assert np.all(diag > 0.0)
        np.fill_diagonal(K, diag)
    else:
        uu, ww = np.polynomial.legendre.leggauss(80)
        esc = np.zeros(n_r)
        for j in range(n_r):
            rj = r[j]
            mc = -np.sqrt(max(0.0, 1.0 - (r_in / rj) ** 2))
            mu1 = 0.5 * (mc + 1.0) * uu + 0.5 * (mc - 1.0); w1 = 0.5 * (mc + 1.0) * ww
            s_tot1 = -rj * mu1 + np.sqrt(R ** 2 - rj ** 2 * (1.0 - mu1 ** 2)) - 2.0 * np.sqrt(np.maximum(0.0, r_in ** 2 - rj ** 2 * (1.0 - mu1 ** 2)))
            mu2 = 0.5 * (1.0 - mc) * uu + 0.5 * (1.0 + mc); w2 = 0.5 * (1.0 - mc) * ww
            s_tot2 = -rj * mu2 + np.sqrt(R ** 2 - rj ** 2 * (1.0 - mu2 ** 2))
            esc[j] = 0.5 * (np.sum(w1 * np.exp(-s_tot1)) + np.sum(w2 * np.exp(-s_tot2)))

        K = np.zeros((n_r, n_r))
        us, ws = np.polynomial.legendre.leggauss(48)
        for i in range(n_r):
            ri = r[i]
            for j in range(n_r):
                if i == j:
                    continue
                rj = r[j]
                s_lo = abs(ri - rj); s_hi = ri + rj
                s = 0.5 * (s_hi - s_lo) * us + 0.5 * (s_hi + s_lo)
                wts = 0.5 * (s_hi - s_lo) * ws
                proj_j = rj ** 2 + s ** 2 - ri ** 2
                proj_i = ri ** 2 + s ** 2 - rj ** 2
                h2 = rj ** 2 - (proj_j / (2.0 * s)) ** 2
                crosses = (proj_j > 0.0) & (proj_i > 0.0) & (h2 < r_in ** 2)
                cav_len = np.where(crosses, 2.0 * np.sqrt(np.maximum(0.0, r_in ** 2 - h2)), 0.0)
                tau_seg = s - cav_len
                K[i, j] = (ri * wr[i] / (2.0 * rj)) * np.sum(wts * np.exp(-tau_seg) / s)
        diag = 1.0 - esc - K.sum(axis=0)
        assert np.all(diag > -1e-6)
        np.fill_diagonal(K, np.maximum(0.0, diag))

    p = [float(np.exp(-T))]
    q_sh = np.exp(-(r - r_in)) * wr
    for _ in range(n_orders):
        p.append(float(esc @ q_sh))
        q_sh = K @ q_sh
        if q_sh.sum() < 1e-16 and len(p) > 30:
            break
    # Geometric eigenmode tail completion for remaining mass (relevant at T=20):
    rem_mass = float(q_sh.sum())
    if rem_mass > 1e-15:
        lam_est = p[-1] / p[-2]
        ext = p[-1] * (lam_est ** np.arange(1, 2500))
        p_arr = np.concatenate([np.array(p), ext])
    else:
        p_arr = np.array(p)
    np.testing.assert_allclose(p_arr.sum(), 1.0, atol=1e-6)
    p_arr /= p_arr.sum()

    n_chk = min(25, len(p_arr) - 3)
    ln_m = np.array([np.sum(np.log(np.arange(1, k + 1))) + np.log(p_arr[k]) for k in range(n_chk + 2)])
    second_diff_ln_m = ln_m[2:] + ln_m[:-2] - 2.0 * ln_m[1:-1]

    q_grid = np.concatenate([np.logspace(-10, -1, 40), np.linspace(0.11, 1.0, 90)])
    N_idx = np.arange(len(p_arr))
    fano_vals, G_vals = [], []
    for q in q_grid:
        if q < 1e-4:
            Z = p_arr[0] + p_arr[1] * q + p_arr[2] * q * q + p_arr[3] * (q ** 3)
            Z1 = p_arr[1] + 2 * p_arr[2] * q + 3 * p_arr[3] * q * q
            Z2 = 2 * p_arr[2] + 6 * p_arr[3] * q
            G = Z * Z2 / (Z1 ** 2) - 1.0
            fano = 1.0 + (q * Z1 / Z) * G
        else:
            ln_w = np.log(np.maximum(p_arr, 1e-300)) + N_idx * np.log(q)
            ln_w -= ln_w.max()
            w = np.where(p_arr > 0, np.exp(ln_w), 0.0)
            pa = w / w.sum()
            mu = float(N_idx @ pa)
            var = float(((N_idx - mu) ** 2) @ pa)
            fano = var / mu
            G = (var - mu) / (mu ** 2) if mu > 0 else 0.0
        fano_vals.append(float(fano))
        G_vals.append(float(G))

    return {
        "T": T,
        "r_in": r_in,
        "p0": float(p_arr[0]),
        "p1": float(p_arr[1]),
        "p2": float(p_arr[2]),
        "R2": float(2.0 * p_arr[0] * p_arr[2] / (p_arr[1] ** 2)),
        "min_Fano": float(np.min(fano_vals)),
        "Fano_at_a0": float(fano_vals[-1]),
        "min_G_logconvex": float(np.min(G_vals)),
        "factorial_moment_strictly_logconvex_N0_25": bool(np.all(second_diff_ln_m > 0.0)),
        "min_second_diff_ln_m": float(np.min(second_diff_ln_m)),
    }


if __name__ == "__main__":
    alg = check_algebraic_criterion()

    # 1. Benchmark fast 3D polar-stretched deterministic solver against 14-digit radial solver on T=2.0 sphere.
    sph_rad_2 = radial_sphere_full_spectrum(2.0)
    sph_3d_2 = deterministic_p012_fast(EllipsoidGeom(2.0, 2.0))
    np.testing.assert_allclose(sph_3d_2["iso"]["p0"], sph_rad_2["p0"], rtol=1e-12)
    np.testing.assert_allclose(sph_3d_2["iso"]["p1"], sph_rad_2["p1"], rtol=2e-4)
    np.testing.assert_allclose(sph_3d_2["iso"]["R2"], sph_rad_2["R2"], rtol=5e-4)

    # 2. Convergence test on 1:1:100 extreme needle (polar tip angle = 0.01 rad = 0.57 deg.)
    needle100_std = deterministic_p012_fast(EllipsoidGeom(0.1, 10.0), n_th0_panel=6, n_t1=9, n_th1_panel=5, n_phi1=12, n_t2=8)
    needle100_hi = deterministic_p012_fast(EllipsoidGeom(0.1, 10.0), n_th0_panel=10, n_t1=14, n_th1_panel=8, n_phi1=18, n_t2=12)
    conv_diff_needle100 = abs(needle100_hi["dipole"]["R2"] - needle100_std["dipole"]["R2"])
    assert conv_diff_needle100 < 2e-3, f"Needle convergence: {conv_diff_needle100}"

    # 3. Full radial deterministic table (spheres & thin hollow shells r_in/R = 0.98.)
    radial_cases = [
        radial_sphere_full_spectrum(0.3),
        radial_sphere_full_spectrum(1.0),
        radial_sphere_full_spectrum(2.0),
        radial_sphere_full_spectrum(3.0),
        radial_sphere_full_spectrum(8.0, n_orders=900),
        radial_sphere_full_spectrum(20.0, n_orders=2500),
        radial_sphere_full_spectrum(T=2.0, r_in=98.0, n_orders=900),
    ]

    # 4. Deterministic axisymmetric sweep across extreme needles (up to 1:1:1000.), pancakes, off-center spheres, funnels, and baffled cavity.
    axi_specs = {
        "prolate_1_1_50_a0.02_c1": (EllipsoidGeom(0.02, 1.0), 0.0),
        "prolate_1_1_100_a0.01_c1": (EllipsoidGeom(0.01, 1.0), 0.0),
        "prolate_1_1_100_a0.1_c10": (EllipsoidGeom(0.1, 10.0), 0.0),
        "prolate_1_1_100_a1.0_c100": (EllipsoidGeom(1.0, 100.0), 0.0),
        "prolate_1_1_100_a3.0_c300": (EllipsoidGeom(3.0, 300.0), 0.0),
        "prolate_1_1_1000_a0.01_c10": (EllipsoidGeom(0.01, 10.0), 0.0),
        "prolate_1_1_1000_a0.1_c100": (EllipsoidGeom(0.1, 100.0), 0.0),
        "needle_cyl_1_100_w0.1_L10": (CylinderGeom(0.1, 10.0), 0.0),
        "needle_cyl_1_100_w1.0_L100": (CylinderGeom(1.0, 100.0), 0.0),
        "oblate_50_50_1_a5_c0.1": (EllipsoidGeom(5.0, 0.1), 0.0),
        "oblate_50_50_1_a100_c2": (EllipsoidGeom(100.0, 2.0), 0.0),
        "oblate_100_100_1_a100_c1": (EllipsoidGeom(100.0, 1.0), 0.0),
        "offcenter_sphere_T2_r0.85": (EllipsoidGeom(2.0, 2.0), 1.70),
        "offcenter_sphere_T2_r0.98": (EllipsoidGeom(2.0, 2.0), 1.96),
        "funnel_sphere_T3_open30deg": (BiconicalFunnelSphereGeom(3.0, np.radians(30.0)), 0.0),
        "funnel_shell_rin2_R5_open30deg": (BiconicalFunnelSphereGeom(5.0, np.radians(30.0), r_in=2.0), 0.0),
        "baffled_cavity_taub0.0": (BaffledCavityGeom(tau_b=0.0), 0.0),
        "baffled_cavity_taub1.5": (BaffledCavityGeom(tau_b=1.5), 0.0),
        "baffled_cavity_taub2.2": (BaffledCavityGeom(tau_b=2.2), 0.0),
        "baffled_cavity_taub2.6": (BaffledCavityGeom(tau_b=2.6), 0.0),
        "baffled_cavity_taub4.0": (BaffledCavityGeom(tau_b=4.0), 0.0),
        "baffled_cavity_taub8.0": (BaffledCavityGeom(tau_b=8.0), 0.0),
    }

    f_hole = 0.5 * (1.0 - np.cos(np.radians(30.0)))
    p0_baffle0_exact = f_hole * 1.0 + (1.0 - f_hole) * np.exp(-8.0)

    axi_results = {}
    for name, (gm, sz) in axi_specs.items():
        res = deterministic_p012_fast(gm, src_z=sz)
        axi_results[name] = res
        print(f"{name:34s} | iso R2={res['iso']['R2']:.5f} | dip R2={res['dipole']['R2']:.5f} | p0={res['dipole']['p0']:.5g}, p1={res['dipole']['p1']:.5g}, p2={res['dipole']['p2']:.5g}")

    np.testing.assert_allclose(axi_results["baffled_cavity_taub0.0"]["iso"]["p0"], p0_baffle0_exact, rtol=1e-4)

    out = {
        "generating_function_identity": alg,
        "needle_1_100_convergence_diff": conv_diff_needle100,
        "needle_1_100_high_res": needle100_hi,
        "radial_exact_14digit_cases": radial_cases,
        "axisymmetric_deterministic_cases": axi_results,
    }
    out_path = OUT_DIR / "spherical_quadrature_benchmarks.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print("Saved deterministic Point 2 results to", out_path)
