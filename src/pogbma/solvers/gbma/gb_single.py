"""Chou & Pathak (1997/2001) 单束高斯波束散射一致渐近闭合解（含 Lax-Louisell 一阶无散纵场修正）。

核心升级：
- 局部曲面曲率改为直接使用带符号主曲率 (kappa1, kappa2)，兼容 `LocalQuadraticSurface` 与旧版
  (R1, R2) 接口，支持凹面、凸面、鞍面及平面折叠镜（kappa = 0 无除零奇异）。
"""
from __future__ import annotations
import numpy as np
from scipy.special import erf

from pogbma.core.surface import LocalSurfaceModel, LocalQuadraticSurface

SQRT2PI = np.sqrt(2.0 * np.pi)
SQRTPI = np.sqrt(np.pi)


def spim(z: np.ndarray) -> np.ndarray:
    """复平方根分支 1：Im[sqrt(Z)] >= 0（对应 1997 式 (58)/(68)/(73) 的驻定相位振幅因子）。"""
    z = np.asarray(z, dtype=complex)
    r = np.sqrt(z)
    return np.where(r.imag >= 0.0, r, -r)


def srep(z: np.ndarray) -> np.ndarray:
    """复平方根分支 2：Re[sqrt(Z)] >= 0（对应 1997 式 (71)/(72) 及 2001 式 (64) 的符号判据）。"""
    z = np.asarray(z, dtype=complex)
    r = np.sqrt(z)
    return np.where(np.real(r) < 0.0, -r, r)


def cbrt_complex(z: np.ndarray) -> np.ndarray:
    """复数立方根主值（对应 1997 式 B19/B20）。"""
    return np.power(np.asarray(z, dtype=complex), 1.0 / 3.0)


def _extract_kappas(lm) -> tuple[float, float]:
    """统一读取局部模型的带符号主曲率 (kappa1, kappa2)，兼容仅提供 (R1, R2) 的外部对象。"""
    if hasattr(lm, "kappa1") and hasattr(lm, "kappa2"):
        return float(lm.kappa1), float(lm.kappa2)
    k1 = 0.0 if not np.isfinite(lm.R1) else 1.0 / float(lm.R1)
    k2 = 0.0 if not np.isfinite(lm.R2) else 1.0 / float(lm.R2)
    return k1, k2


def _eigvals_sym2x2(m11, m12, m22):
    """闭式计算复对称 2×2 矩阵 [[m11, m12], [m12, m22]] 的两个特征值 (lam1, lam2)。"""
    tr = m11 + m22
    diff = m11 - m22
    disc = np.sqrt(diff * diff + 4.0 * m12 * m12)
    return 0.5 * (tr + disc), 0.5 * (tr - disc)


class GaussianBeam:
    """以反射点 O_m 为局部坐标原点的第 m 束入射双极化矢量高斯波束（支持一般像散 2×2 Q 矩阵与一阶无散纵场）。

    双极化矢量表示（Lax-Louisell 旁轴无散条件 ∇·H = 0）：
        H_m^i(x_i, y_i, z_i) = sqrt(det Q(z_i)/det Q(0)) * exp(-jk(z_i + 0.5*r_perp^T Q(z_i) r_perp))
                               * [ H0_x * x̂_i + H0_y * ŷ_i - (r_perp^T Q(z_i) H_perp) * ẑ_i ]
    当 Q0_mat=None 时为圆对称波束；当 H0_y_complex=0 时严格退化为单极化波束。
    """

    def __init__(self, b: float, d_m: float, zhat_i_local: np.ndarray,
                 pol_ref_local: np.ndarray, k: float,
                 H0_complex: complex = 1.0 + 0.0j,
                 H0_y_complex: complex = 0.0 + 0.0j,
                 include_longitudinal: bool = True,
                 Q0_mat: np.ndarray | None = None):
        self.b = float(b)
        self.L = float(d_m)
        self.k = float(k)
        self.include_longitudinal = bool(include_longitudinal)
        z = np.asarray(zhat_i_local, dtype=float)
        self.zi_dir = z / np.linalg.norm(z)
        x = np.asarray(pol_ref_local, dtype=float)
        x = x - (x @ self.zi_dir) * self.zi_dir
        self.xi_dir = x / np.linalg.norm(x)
        self.yi_dir = np.cross(self.zi_dir, self.xi_dir)
        self.C = np.stack([self.xi_dir, self.yi_dir, self.zi_dir])
        self.H0_scalar = complex(H0_complex)
        self.H0_x = self.H0_scalar
        self.H0_y = complex(H0_y_complex)
        self.H0 = self.H0_x * self.xi_dir.astype(complex) + self.H0_y * self.yi_dir.astype(complex)
        self.w0 = float(np.sqrt(2.0 * max(self.b, 0.0) / self.k))

        if Q0_mat is None:
            self.has_astigmatic = False
            q0 = 1.0 / (self.L + 1j * self.b)
            self.Q0_mat = np.array([[q0, 0.0 + 0.0j], [0.0 + 0.0j, q0]], dtype=np.complex128)
            m0 = self.L + 1j * self.b
            self.M0_mat = np.array([[m0, 0.0 + 0.0j], [0.0 + 0.0j, m0]], dtype=np.complex128)
            self.lam1 = complex(m0)
            self.lam2 = complex(m0)
        else:
            Q = np.asarray(Q0_mat, dtype=np.complex128)
            if Q.shape != (2, 2):
                raise ValueError(f"Q0_mat 形状必须为 (2, 2)，当前为 {Q.shape}")
            Q = 0.5 * (Q + Q.T)
            self.has_astigmatic = True
            self.Q0_mat = Q
            det_q = Q[0, 0] * Q[1, 1] - Q[0, 1] * Q[0, 1]
            self.M0_mat = np.array([[Q[1, 1], -Q[0, 1]], [-Q[0, 1], Q[0, 0]]], dtype=np.complex128) / det_q
            l1, l2 = _eigvals_sym2x2(self.M0_mat[0, 0], self.M0_mat[0, 1], self.M0_mat[1, 1])
            self.lam1 = complex(l1)
            self.lam2 = complex(l2)

    def Q(self, zi) -> np.ndarray:
        """式 (24a)-(24b)：标量复曲率 Q(z_i)；像散波束返回 (..., 2, 2) 复曲率矩阵。"""
        if not self.has_astigmatic:
            return 1.0 / ((self.L + zi) + 1j * self.b)
        m11 = self.M0_mat[0, 0] + zi
        m22 = self.M0_mat[1, 1] + zi
        m12 = self.M0_mat[0, 1]
        det = m11 * m22 - m12 * m12
        q11 = m22 / det
        q22 = m11 / det
        q12 = -m12 / det
        zi_arr = np.asarray(zi)
        out = np.empty(zi_arr.shape + (2, 2), dtype=np.complex128)
        out[..., 0, 0] = q11
        out[..., 0, 1] = q12
        out[..., 1, 0] = q12
        out[..., 1, 1] = q22
        return out

    def det_ratio_sqrt(self, zi) -> np.ndarray:
        """式 (19)/(29)：sqrt(det[Q^i(z_i)] / det[Q^i(0)])（按 Im(λ_j)>0 分离特征根，保证焦散 Gouy 相位连续）。"""
        if not self.has_astigmatic:
            return (self.L + 1j * self.b) / ((self.L + zi) + 1j * self.b)
        return (np.sqrt(self.lam1) / np.sqrt(self.lam1 + zi)) * (np.sqrt(self.lam2) / np.sqrt(self.lam2 + zi))

    def H_amp_vec(self, ri: np.ndarray) -> np.ndarray:
        """式 (19)/(29) + 双极化/像散散度无源一阶轴向分量 H_{z_i}。"""
        xi = ri[..., 0]
        yi = ri[..., 1]
        zi = ri[..., 2]
        amp = self.det_ratio_sqrt(zi)
        if not self.has_astigmatic:
            if self.H0_y == 0.0:
                amp_x = amp * self.H0_x
                if not self.include_longitudinal:
                    return amp_x[..., None] * self.xi_dir
                Qz = self.Q(zi)
                vec = self.xi_dir - (Qz * xi)[..., None] * self.zi_dir
                return amp_x[..., None] * vec

            hx = amp * self.H0_x
            hy = amp * self.H0_y
            if not self.include_longitudinal:
                return hx[..., None] * self.xi_dir + hy[..., None] * self.yi_dir
            Qz = self.Q(zi)
            hz = -Qz * (hx * xi + hy * yi)
            return hx[..., None] * self.xi_dir + hy[..., None] * self.yi_dir + hz[..., None] * self.zi_dir

        hx = amp * self.H0_x
        hy = amp * self.H0_y
        if not self.include_longitudinal:
            return hx[..., None] * self.xi_dir + hy[..., None] * self.yi_dir
        m11 = self.M0_mat[0, 0] + zi
        m22 = self.M0_mat[1, 1] + zi
        m12 = self.M0_mat[0, 1]
        det = m11 * m22 - m12 * m12
        q11 = m22 / det
        q22 = m11 / det
        q12 = -m12 / det
        hz = -((q11 * xi + q12 * yi) * hx + (q12 * xi + q22 * yi) * hy)
        return hx[..., None] * self.xi_dir + hy[..., None] * self.yi_dir + hz[..., None] * self.zi_dir

    def H(self, r_local: np.ndarray) -> np.ndarray:
        """式 (1)/(22)：任意局部坐标点 r_local 处的完整入射磁场 H_m^i。"""
        r = np.asarray(r_local, dtype=float)
        ri = r @ self.C.T
        xi, yi, zi = ri[..., 0], ri[..., 1], ri[..., 2]
        if not self.has_astigmatic:
            Qz = self.Q(zi)
            ph = -1j * self.k * (zi + 0.5 * Qz * (xi * xi + yi * yi))
        else:
            m11 = self.M0_mat[0, 0] + zi
            m22 = self.M0_mat[1, 1] + zi
            m12 = self.M0_mat[0, 1]
            det = m11 * m22 - m12 * m12
            q11 = m22 / det
            q22 = m11 / det
            q12 = -m12 / det
            ph = -1j * self.k * (zi + 0.5 * (q11 * xi * xi + 2.0 * q12 * xi * yi + q22 * yi * yi))
        return self.H_amp_vec(ri) * np.exp(ph)[..., None]


class ChouPathakSingle:
    """实现单束 GB 的一致渐近散射场式 (74)：P^s(r) ~ P_r(r) * T(S_a) + P_d(r)。"""

    def __init__(self, lm: LocalQuadraticSurface, beam: GaussianBeam, k: float | None = None,
                 taylor_sa_thresh: float = 1e-2, pole_cancel_eps: float = 1e-3):
        self.lm = lm
        self.beam = beam
        self.k = beam.k if k is None else float(k)
        self.taylor_sa_thresh = float(taylor_sa_thresh)
        self.pole_cancel_eps = float(pole_cancel_eps)
        self.Q0_mat = beam.Q0_mat
        self.Q0 = complex(beam.Q0_mat[0, 0])
        self.has_astigmatic = bool(beam.has_astigmatic)
        self.c = beam.C
        self.kappa1, self.kappa2 = _extract_kappas(lm)

    def coeffs(self, S: np.ndarray):
        """式 (28)-(32) [1997] / 式 (32)-(36) [2001]：远场极限下的二次相位系数（支持一般像散 Q_0）。"""
        c = self.c
        c11, c12, _ = c[0]
        c21, c22, _ = c[1]
        c31, c32, c33 = c[2]
        S = np.asarray(S, dtype=float)
        Sx, Sy, Sz = S[..., 0], S[..., 1], S[..., 2]
        if not self.has_astigmatic:
            Q = self.Q0
            a0 = 0.5 * ((Sz - c33) * self.kappa1 + (c11 ** 2 + c21 ** 2) * Q)
            a1 = 0.5 * ((Sz - c33) * self.kappa2 + (c12 ** 2 + c22 ** 2) * Q)
            cc = 0.5 * (c11 * c12 + c21 * c22) * Q
        else:
            q11, q12, q22 = self.Q0_mat[0, 0], self.Q0_mat[0, 1], self.Q0_mat[1, 1]
            a0 = 0.5 * ((Sz - c33) * self.kappa1 + c11 * c11 * q11 + 2.0 * c11 * c21 * q12 + c21 * c21 * q22)
            a1 = 0.5 * ((Sz - c33) * self.kappa2 + c12 * c12 * q11 + 2.0 * c12 * c22 * q12 + c22 * c22 * q22)
            cc = 0.5 * (c11 * c12 * q11 + (c11 * c22 + c12 * c21) * q12 + c21 * c22 * q22)
        b0 = Sx - c31
        b1 = Sy - c32
        return a0, a1, b0, b1, cc

    def stationary(self, S: np.ndarray, c5=None):
        """式 (34)-(36) [1997] / 式 (30)-(31) [2001]：二维内部驻定相位点 (x_s, y_s) 与相位 f(x_s, y_s)。"""
        a0, a1, b0, b1, cc = self.coeffs(S) if c5 is None else c5
        den = a0 * a1 - cc ** 2
        xs = (a1 * b0 - b1 * cc) / (2.0 * den)
        ys = (a0 * b1 - b0 * cc) / (2.0 * den)
        fs = (a1 * b0 ** 2 + a0 * b1 ** 2 - 2.0 * b1 * b0 * cc) / (4.0 * den)
        return xs, ys, fs, den

    def fbar(self, x: np.ndarray, y: np.ndarray, S: np.ndarray) -> np.ndarray:
        """式 (25) [1997] / 式 (28) [2001]：被积函数矢量幅度 F_bar(x', y')（watt^(1/2)）。"""
        lm, bm = self.lm, self.beam
        x = np.asarray(x, dtype=complex)
        y = np.asarray(y, dtype=complex)
        S = np.broadcast_to(np.asarray(S, dtype=complex), x.shape + (3,))
        zp = lm.zloc(x, y)
        ri = np.stack([x, y, zp], axis=-1) @ bm.C.T
        Hm = bm.H_amp_vec(ri)
        nvl = lm.surf_nvec_local(x, y)
        J = np.cross(nvl, Hm)
        return (1j * (self.k ** 2) / (2.0 * np.pi)) * np.cross(S, np.cross(S, J))

    def _edge_terms(self, S: np.ndarray, phi: np.ndarray, cache):
        lm = self.lm
        a0, a1, _, _, cc, xs, ys, _, _ = cache
        Xr, Yr, Xrp, Yrp = lm.edge_map(phi)
        x = lm.xo + lm.d * Xr
        y = lm.yo + lm.d * Yr
        fx = -2.0 * a0 * (x - xs) - 2.0 * cc * (y - ys)
        fy = -2.0 * a1 * (y - ys) - 2.0 * cc * (x - xs)
        D = Xrp * fx + Yrp * fy
        dfx = -2.0 * a0 * (lm.d * Xrp) - 2.0 * cc * (lm.d * Yrp)
        dfy = -2.0 * a1 * (lm.d * Yrp) - 2.0 * cc * (lm.d * Xrp)
        dD = -Xr * fx - Yr * fy + Xrp * dfx + Yrp * dfy
        return x, y, fx, fy, D, dD

    def phi1se_cubic_init(self, cache) -> np.ndarray:
        """1997 附录 B 式 (B7)-(B23) / 2001 式 (52)-(61)：求解边缘鞍点初值 phi_1se。"""
        lm = self.lm
        a0, a1, _, _, cc, xs, ys, _, _ = cache
        X = lm.xo - xs
        Y = lm.yo - ys
        A1, A2, B1, B2 = lm.A1, lm.A2c, lm.B1, lm.B2c
        d = lm.d

        H1 = 4.0 * d * (a0 * A1 * A2 + a1 * B1 * B2 + cc * (A2 * B1 + B2 * A1))
        H2 = 2.0 * d * (a0 * (A1 ** 2 - A2 ** 2) + a1 * (B1 ** 2 - B2 ** 2)
                        + 2.0 * cc * (A1 * B1 - A2 * B2))
        H3 = 2.0 * (a0 * A1 * X + a1 * B1 * Y + cc * (A1 * Y + B1 * X))
        H4 = -2.0 * (a0 * A2 * X + a1 * B2 * Y + cc * (A2 * Y + B2 * X))
        H5 = -0.5 * H1

        deg = (np.abs(H1) + np.abs(H2)) < 1e-12 * (np.abs(H3) + np.abs(H4) + 1.0)
        if np.all(deg):
            ok_h3 = np.abs(H3) > 1e-14
            return np.where(ok_h3, np.arctan(-H4 / np.where(ok_h3, H3, 1.0 + 0.0j)), 0.0 + 0.0j)

        H2_safe = np.where(np.abs(H2) > 1e-14, H2, 1.0 + 0.0j)
        al1 = (H4 - 2.0 * H1) / H2_safe
        al2 = -2.0 * (H2 + H3) / H2_safe
        al3 = -2.0 * (H4 + H5) / H2_safe
        Q = (3.0 * al2 - al1 ** 2) / 9.0
        R = (9.0 * al1 * al2 - 27.0 * al3 - 2.0 * al1 ** 3) / 54.0
        disc = Q ** 3 + R ** 2
        Sst = cbrt_complex(R + np.sqrt(disc))
        Sst_safe = np.where(np.abs(Sst) > 1e-30, Sst, 1.0 + 0.0j)
        Tst = np.where(np.abs(Sst) > 1e-30, -Q / Sst_safe, 0.0 + 0.0j)

        z1 = Sst + Tst - al1 / 3.0
        z2 = -0.5 * (Sst + Tst) - al1 / 3.0 + 0.5j * np.sqrt(3.0) * (Sst - Tst)
        z3 = -0.5 * (Sst + Tst) - al1 / 3.0 - 0.5j * np.sqrt(3.0) * (Sst - Tst)
        cand = np.stack([z1, z2, z3], axis=0)
        idx = np.argmin(np.abs(cand), axis=0)
        z = np.take_along_axis(cand, idx[None, ...], axis=0)[0]
        return np.arcsin(np.asarray(z, dtype=complex))

    def solve_phi1se(self, S: np.ndarray, cache, iters: int = 30,
                     tol: float = 1e-14, max_step: float = 0.3) -> np.ndarray:
        phi = self.phi1se_cubic_init(cache)
        phi = np.where(np.isfinite(phi), phi, 0.0 + 0.0j)
        with np.errstate(all="ignore"):
            for _ in range(iters):
                _, _, _, _, D, dD = self._edge_terms(S, phi, cache)
                Dabs = np.abs(D)
                good = np.isfinite(Dabs) & np.isfinite(dD) & (np.abs(dD) > 1e-300)
                step = np.where(good, D / np.where(good, dD, 1.0), 0.0)
                mag = np.abs(step)
                step = step * np.where(mag > max_step, max_step / np.maximum(mag, 1e-300), 1.0)
                best_phi, best_D = phi, Dabs
                for ls in range(4):
                    trial = phi - step * (0.5 ** ls)
                    _, _, _, _, Dt, _ = self._edge_terms(S, trial, cache)
                    Dt_abs = np.abs(Dt)
                    better = np.isfinite(Dt_abs) & (Dt_abs < best_D)
                    best_phi = np.where(better, trial, best_phi)
                    best_D = np.where(better, Dt_abs, best_D)
                moved = np.abs(best_phi - phi)
                phi = best_phi
                if np.all(moved < tol):
                    break
        bad = ~np.isfinite(phi) | (np.abs(np.imag(phi)) > 3.0) | (np.abs(np.real(phi)) > np.pi)
        return np.where(bad, 0.0 + 0.0j, phi)

    def evaluate(self, S: np.ndarray) -> dict:
        """按 Chou (1997) 式 (62)-(74) 与 Chou (2001) 式 (26)-(67) 计算单束远场散射矢量。"""
        lm = self.lm
        S = np.asarray(S, dtype=float)
        c5 = self.coeffs(S)
        xs, ys, fs, den = self.stationary(S, c5)
        a0, a1, b0, b1, cc = c5
        cache = (a0, a1, b0, b1, cc, xs, ys, fs, den)

        Fs = self.fbar(xs, ys, S)
        w1 = spim(-1j * self.k * a1)
        w2 = spim(-1j * self.k * den / a1)
        Pr = (-np.pi / (w1 * w2))[..., None] * Fs * np.exp(1j * self.k * fs)[..., None]

        phi1se = self.solve_phi1se(S, cache)
        x_e, y_e, fx_e, fy_e, _, _ = self._edge_terms(S, phi1se, cache)
        Xr, Yr, Xrp, Yrp = lm.edge_map(phi1se)
        gpd = fx_e * Xr + fy_e * Yr
        xd, yd = lm.d * Xrp, lm.d * Yrp
        gpp_phi_e = (-2.0 * a0 * xd ** 2 - 4.0 * cc * xd * yd - 2.0 * a1 * yd ** 2
                     - fx_e * lm.d * Xr - fy_e * lm.d * Yr)
        f_se = (fs - a0 * (x_e - xs) ** 2 - a1 * (y_e - ys) ** 2
                - 2.0 * cc * (x_e - xs) * (y_e - ys))
        Fe = self.fbar(x_e, y_e, S)

        with np.errstate(all="ignore"):
            coef_d = (lm.d * lm.jac) / (1j * self.k * gpd)
            coef_d = np.where(np.isfinite(coef_d), coef_d, 0.0)
            tail_d = (1j * SQRT2PI * np.exp(1j * self.k * f_se)
                      / spim(1j * self.k * gpp_phi_e))
            tail_d = np.where(np.isfinite(tail_d), tail_d, 0.0)
        Pd = Fe * coef_d[..., None] * tail_d[..., None]

        dxs = xs - lm.xo
        dys = ys - lm.yo
        u_s = lm.Minv[0, 0] * dxs + lm.Minv[0, 1] * dys
        v_s = lm.Minv[1, 0] * dxs + lm.Minv[1, 1] * dys
        rho_1s = srep(u_s * u_s + v_s * v_s)

        rho_nz = np.abs(rho_1s) > 1e-14
        rho_safe = np.where(rho_nz, rho_1s, 1.0 + 0.0j)
        cos_psi = np.where(rho_nz, u_s / rho_safe, 1.0 + 0.0j)
        sin_psi = np.where(rho_nz, v_s / rho_safe, 0.0 + 0.0j)

        X_phi_s = lm.M[0, 0] * (-sin_psi) + lm.M[0, 1] * cos_psi
        Y_phi_s = lm.M[1, 0] * (-sin_psi) + lm.M[1, 1] * cos_psi
        gpp_phi_s_norm = -2.0 * (a0 * X_phi_s ** 2
                                 + 2.0 * cc * X_phi_s * Y_phi_s
                                 + a1 * Y_phi_s ** 2)
        gpp_rho_1s = (4.0 * (lm.jac ** 2) * den) / gpp_phi_s_norm

        sa_taylor = srep(-0.5j * self.k * gpp_rho_1s) * (lm.d - rho_1s)
        sa_exact = np.sqrt(1j * self.k * (fs - f_se))
        sa_exact = np.where(np.real(sa_exact) * np.real(sa_taylor) < 0.0,
                            -sa_exact, sa_exact)

        use_taylor = (np.abs(sa_exact) < self.taylor_sa_thresh) & rho_nz
        Sa = np.where(use_taylor, sa_taylor, sa_exact)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            erf_Sa = erf(Sa)
            half_erfc = 0.5 * (1.0 + erf_Sa)
            T = half_erfc + np.exp(-Sa ** 2) / (2.0 * SQRTPI * Sa)

            pos_re = np.real(Sa) > 0.0
            half_erfc = np.where(np.isfinite(half_erfc), half_erfc, np.where(pos_re, 1.0, 0.0))
            T = np.where(np.isfinite(T), T, np.where(pos_re, 1.0, 0.0))

            Pr = np.where(np.isfinite(Pr), Pr, 0.0)
            Pd = np.where(np.isfinite(Pd), Pd, 0.0)

            Ps_literal = Pr * T[..., None] + Pd
            at_pole = (np.abs(Sa) < self.pole_cancel_eps) | (~np.isfinite(Ps_literal).all(axis=-1))
            Ps = np.where(at_pole[..., None], Pr * half_erfc[..., None], Ps_literal)

        return {
            "Ps": Ps,
            "Pr": Pr,
            "Pd": Pd,
            "T": T,
            "Sa": Sa,
            "phi1se": phi1se,
            "rho1s": rho_1s,
        }
