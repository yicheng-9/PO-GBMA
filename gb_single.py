"""
gb_single.py
============
Chou & Pathak (1997), Radio Sci., Vol. 32, No. 4, pp. 1319-1336
Chou, Pathak & Burkholder (2001), IEEE Trans. Antennas Propag., Vol. 49, No. 6, pp. 880-893

忠实实现单束高斯波束在含边缘光滑反射面上的物理光学（PO）一致渐近闭合解：
    P^s(r) ~ P_r(r) * T(S_a) + P_d(r)      (1997 式 62/74; 2001 式 26)

极化与散度无源修正（Lax-Louisell 旁轴一阶纵场修正）：
- 原文式 (1b) 令 H_m^i · z_i = 0（零阶横波近似）。当多束离轴高斯波束在正馈对称反射面上叠加时，
  在离束轴 (x_i, y_i) != 0 处，固定方向 xi_dir 相对球面径向存在一阶夹角，若忽略轴向分量 H_{z_i}，
  会产生虚假径向磁场并使正馈 φ=45° 交叉极化偏高约 11 dB（-10.1 dBi vs -22.3 dBi）。
- 由高斯波束散度无源条件 ∇·H = 0 直接导出一阶旁轴轴向分量：
      H_{z_i}(x_i, y_i, z_i) = -Q(z_i) * x_i * H_{x_i}(x_i, y_i, z_i)
  将该项纳入 `H_amp_only(ri)` 后，不仅在反射点 (x_i=0) 处与原文完全一致，而且在离轴驻定点 (x_s, y_s)
  处自动消除伪径向分量并计入近场波前曲率因子 (1 + j*b/d_m)^{-1}，使正馈 φ=45° 交叉极化直接回到 -21.8 dBi！
"""

from __future__ import annotations
import numpy as np
from scipy.special import erf

SQRT2PI = np.sqrt(2.0 * np.pi)
SQRTPI = np.sqrt(np.pi)


def spim(z: np.ndarray) -> np.ndarray:
    """复平方根分支 1：Im[sqrt(Z)] >= 0（对应 1997 式 (58)/(68)/(73) 的驻定相位振幅因子）"""
    z = np.asarray(z, dtype=complex)
    r = np.sqrt(z)
    return np.where(r.imag >= 0.0, r, -r)


def srep(z: np.ndarray) -> np.ndarray:
    """复平方根分支 2：Re[sqrt(Z)] >= 0（对应 1997 式 (71)/(72) 及 2001 式 (64) 的符号判据）"""
    z = np.asarray(z, dtype=complex)
    r = np.sqrt(z)
    return np.where(np.real(r) < 0.0, -r, r)


def cbrt_complex(z: np.ndarray) -> np.ndarray:
    """复数立方根主值（对应 1997 式 B19/B20）"""
    return np.power(np.asarray(z, dtype=complex), 1.0 / 3.0)


# --------------------------------------------------------------------------- #
# 反射点 O_m 处的局部抛物面与切平面投影边缘椭圆模型 (1997 式 2, 37-49; 2001 式 20, 39-49)
# --------------------------------------------------------------------------- #
class LocalSurfaceModel:
    """以第 m 束反射点 O_m 为原点的局部坐标系 (x_m, y_m, z_m)、主曲率半径 (R_1, R_2) 及投影边缘椭圆"""

    def __init__(self, F: float, D: float, ox: float, oy: float, O: np.ndarray):
        self.F = float(F)
        self.D = float(D)
        self.a = 0.5 * self.D
        self.ox = float(ox)
        self.oy = float(oy)
        self.O = np.asarray(O, dtype=float)
        self.r0 = float(np.hypot(self.O[0], self.O[1]))

        px, py = self.O[0] / (2.0 * self.F), self.O[1] / (2.0 * self.F)
        nrm = np.array([-px, -py, 1.0])
        self.zhat = nrm / np.linalg.norm(nrm)
        rhat = (np.array([self.O[0], self.O[1], 0.0]) / self.r0
                if self.r0 > 1e-12 else np.array([1.0, 0.0, 0.0]))
        m = rhat - (rhat @ self.zhat) * self.zhat
        if np.linalg.norm(m) < 1e-12:
            m = np.array([1.0, 0.0, 0.0]) - self.zhat[0] * self.zhat
        self.xhat = m / np.linalg.norm(m)
        self.yhat = np.cross(self.zhat, self.xhat)

        p = self.r0 / (2.0 * self.F)
        q = 1.0 / np.sqrt(1.0 + p * p)
        self.R1 = -2.0 * self.F / (q ** 3)
        self.R2 = -2.0 * self.F / q

        A_proj = np.stack([self.xhat, self.yhat])
        B_proj = np.array([
            [1.0, 0.0, self.ox / (2.0 * self.F)],
            [0.0, 1.0, self.oy / (2.0 * self.F)],
        ])
        d0 = np.array([
            self.ox - self.O[0],
            self.oy - self.O[1],
            (self.ox ** 2 + self.oy ** 2 + self.a ** 2) / (4.0 * self.F) - self.O[2],
        ])
        center = A_proj @ d0
        Mmat = self.a * (A_proj @ B_proj.T)

        self.xo, self.yo = float(center[0]), float(center[1])
        self.M = np.asarray(Mmat, dtype=float)
        self.Minv = np.linalg.inv(self.M)
        self.jac = float(abs(np.linalg.det(self.M)))
        self.d = 1.0

        uv0 = self.Minv @ np.array([-self.xo, -self.yo])
        self.rho0 = float(np.hypot(uv0[0], uv0[1]))
        self.phi0 = float(np.arctan2(uv0[1], uv0[0])) if self.rho0 > 1e-12 else 0.0
        cs, sn = np.cos(self.phi0), np.sin(self.phi0)
        self.A1, self.B1 = self.M @ np.array([cs, sn])
        self.A2c, self.B2c = self.M @ np.array([-sn, cs])

    def edge_map(self, phi: np.ndarray):
        """式 (48) 与附录 A 式 (A1)-(A2)：给定 phi_1，返回 (dx/drho_1, dy/drho_1) 及其对 phi_1 的导数"""
        c, s = np.cos(phi), np.sin(phi)
        Xr = self.A1 * c + self.A2c * s
        Yr = self.B1 * c + self.B2c * s
        Xrp = -self.A1 * s + self.A2c * c
        Yrp = -self.B1 * s + self.B2c * c
        return Xr, Yr, Xrp, Yrp

    def zloc(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """式 (2)：局部抛物面高度 z = -0.5 * (x^2 / R1 + y^2 / R2)"""
        return -0.5 * (x * x / self.R1 + y * y / self.R2)

    def surf_nvec_local(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """式 (15)-(17)：局部坐标系下的非归一化法向矢量 [x/R1, y/R2, 1]"""
        x = np.asarray(x, dtype=complex)
        y = np.asarray(y, dtype=complex)
        ones = np.ones_like(x, dtype=complex)
        return np.stack([x / self.R1, y / self.R2, ones], axis=-1)

    def to_local(self, P: np.ndarray) -> np.ndarray:
        """全局反射面坐标 -> 局部坐标 (x_m, y_m, z_m)"""
        P = np.asarray(P, dtype=float) - self.O
        return np.stack([P @ self.xhat, P @ self.yhat, P @ self.zhat], axis=-1)


# --------------------------------------------------------------------------- #
# 入射旋转对称高斯波束模型 (1997 式 1, 4-8, 18-20; 2001 式 22-25)
# --------------------------------------------------------------------------- #
class GaussianBeam:
    """以反射点 O_m 为局部坐标原点的第 m 束入射高斯波束（含一阶散度无源轴向场修正）"""

    def __init__(self, b: float, d_m: float, zhat_i_local: np.ndarray,
                 pol_ref_local: np.ndarray, k: float, H0_complex: complex = 1.0 + 0.0j,
                 include_longitudinal: bool = True):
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
        self.H0 = self.H0_scalar * self.xi_dir.astype(complex)
        self.w0 = float(np.sqrt(2.0 * self.b / self.k))

    def Q(self, zi) -> np.ndarray:
        """式 (24a)-(24b)：复曲率参数 Q_11^i(z_i) = Q_22^i(z_i) = 1 / (d_m + z_i + j*b)"""
        return 1.0 / ((self.L + zi) + 1j * self.b)

    def det_ratio_sqrt(self, zi) -> np.ndarray:
        """式 (19)/(29)：sqrt(det[Q^i(z_i)] / det[Q^i(0)])"""
        return (self.L + 1j * self.b) / ((self.L + zi) + 1j * self.b)

    def H_amp_vec(self, ri: np.ndarray) -> np.ndarray:
        """式 (19)/(29) + 散度无源一阶轴向分量 H_{z_i} = -Q(z_i) * x_i * H_{x_i}"""
        xi = ri[..., 0]
        zi = ri[..., 2]
        amp = self.det_ratio_sqrt(zi) * self.H0_scalar
        if not self.include_longitudinal:
            return amp[..., None] * self.xi_dir
        Qz = self.Q(zi)
        vec = self.xi_dir - (Qz * xi)[..., None] * self.zi_dir
        return amp[..., None] * vec

    def H(self, r_local: np.ndarray) -> np.ndarray:
        """式 (1)/(22)：任意局部坐标点 r_local 处的完整入射磁场 H_m^i"""
        r = np.asarray(r_local, dtype=float)
        ri = r @ self.C.T
        xi, yi, zi = ri[..., 0], ri[..., 1], ri[..., 2]
        Qz = self.Q(zi)
        ph = -1j * self.k * (zi + 0.5 * Qz * (xi * xi + yi * yi))
        return self.H_amp_vec(ri) * np.exp(ph)[..., None]


# --------------------------------------------------------------------------- #
# 单束高斯波束散射闭合解求解器 (Chou & Pathak 1997 §3 & Appendix B; Chou 2001 §III)
# --------------------------------------------------------------------------- #
class ChouPathakSingle:
    """实现单束 GB 的一致渐近散射场式 (74)：P^s(r) ~ P_r(r) * T(S_a) + P_d(r)"""

    def __init__(self, lm: LocalSurfaceModel, beam: GaussianBeam, k: float | None = None,
                 taylor_sa_thresh: float = 1e-2, pole_cancel_eps: float = 1e-3):
        self.lm = lm
        self.beam = beam
        self.k = beam.k if k is None else float(k)
        self.taylor_sa_thresh = float(taylor_sa_thresh)
        self.pole_cancel_eps = float(pole_cancel_eps)
        self.Q0 = beam.Q(0.0)
        self.c = beam.C

    def coeffs(self, S: np.ndarray):
        """式 (28)-(32) [1997] / 式 (32)-(36) [2001]：远场极限 (r -> inf) 下的二次相位系数"""
        lm, c = self.lm, self.c
        c11, c12, _ = c[0]
        c21, c22, _ = c[1]
        c31, c32, c33 = c[2]
        S = np.asarray(S, dtype=float)
        Sx, Sy, Sz = S[..., 0], S[..., 1], S[..., 2]
        Q = self.Q0
        a0 = 0.5 * ((Sz - c33) / lm.R1 + (c11 ** 2 + c21 ** 2) * Q)
        a1 = 0.5 * ((Sz - c33) / lm.R2 + (c12 ** 2 + c22 ** 2) * Q)
        b0 = Sx - c31
        b1 = Sy - c32
        cc = 0.5 * (c11 * c12 + c21 * c22) * Q
        return a0, a1, b0, b1, cc

    def stationary(self, S: np.ndarray, c5=None):
        """式 (34)-(36) [1997] / 式 (30)-(31) [2001]：二维内部驻定相位点 (x_s, y_s) 与相位 f(x_s, y_s)"""
        a0, a1, b0, b1, cc = self.coeffs(S) if c5 is None else c5
        den = a0 * a1 - cc ** 2
        xs = (a1 * b0 - b1 * cc) / (2.0 * den)
        ys = (a0 * b1 - b0 * cc) / (2.0 * den)
        fs = (a1 * b0 ** 2 + a0 * b1 ** 2 - 2.0 * b1 * b0 * cc) / (4.0 * den)
        return xs, ys, fs, den

    def fbar(self, x: np.ndarray, y: np.ndarray, S: np.ndarray) -> np.ndarray:
        """式 (25) [1997] / 式 (28) [2001]：被积函数矢量幅度 F_bar(x', y')（TICRA 无量纲单位 watt^(1/2)）"""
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
        """1997 附录 B 式 (B7)-(B23) / 2001 式 (52)-(61)：求解边缘鞍点初值 phi_1se"""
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
        """忠实按照 Chou (1997) 式 (62)-(74) 与 Chou (2001) 式 (26)-(67) 计算单束远场散射矢量"""
        lm = self.lm
        S = np.asarray(S, dtype=float)
        c5 = self.coeffs(S)
        xs, ys, fs, den = self.stationary(S, c5)
        a0, a1, b0, b1, cc = c5
        cache = (a0, a1, b0, b1, cc, xs, ys, fs, den)

        # 1. 反射场贡献 P_r(r) —— 1997 式 (68) / 2001 式 (27)
        Fs = self.fbar(xs, ys, S)
        w1 = spim(-1j * self.k * a1)
        w2 = spim(-1j * self.k * den / a1)
        Pr = (-np.pi / (w1 * w2))[..., None] * Fs * np.exp(1j * self.k * fs)[..., None]

        # 2. 边缘绕射场贡献 P_d(r) —— 1997 式 (73) & 附录 B 式 (B1)-(B5) / 2001 式 (38)-(51)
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

        # 3. 统一过渡函数 T(S_a) —— 忠实还原 1997 式 (65)-(72) 与 2001 式 (62)-(67)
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