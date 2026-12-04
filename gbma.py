"""
gbma.py
=======
带完整 Ludwig-3 极化、TICRA 无量纲单位（watt^(1/2)）及 FPO 相位插值 + 张量向量化加速的
高斯波束分析方法（GBMA / FPO-GBMA）总成模块：

1. 抛物面反射器几何模型 (`ParabolicReflector`)
2. 基于 Chou et al. (2001) §II 的馈源远场高斯波束展开与各束局部模型装配 (`FarFieldGBExpansion`)
   - 每束高斯波束的发射极化严格按 Chou 2001 式 (4) 取馈源在该发射方向 d_m 处的真实远场磁场极化
     e_m^H = gff.feed_far_polarization(feed, d_m, feed_axis)[1]（即馈源系下的 Ludwig-3 磁场极化）。
   - 反射点 O_m 处的入射磁场复幅度严格对齐 TICRA 无量纲单位（式 4.26 + Chou 2001 式 23）：
         H_m^i(O_m) = e_m^H * c_far * exp(-j * k * d_m) / (k * (d_m + j*b))
3. 多波束张量向量化求解器 (`BatchChouPathakSolver`)：
   将全部 M 束高斯波束的局部曲面参数、曲率矩阵和投影椭圆打包为 (M, ...) 张量，
   一次性完成全部波束的驻定相位点、边缘鞍点复牛顿迭代与过渡函数计算，彻底消除 Python 逐束循环。
4. 方式 1（FPO 相位剥离 + Chebyshev 角度插值加速 GBMA，`compute_fpo_gbma_far_field`）：
   利用每束高斯波束局部散射场 P_m^s(ŝ) 已天然剥离反射点中心快变相位 exp(j k ŝ·O_m) 的慢变带限特性，
   仅在 K ≪ N 个第一类 Chebyshev 粗角度节点上调用张量向量化闭合解，再通过重心插值矩阵 W_interp
   一步还原至全部精细角度，最后乘回精确中心相位 exp(j k ŝ·O_m) 相干叠加。
"""

from __future__ import annotations
import numpy as np
from scipy.special import erf
import gb_single as gs
import gb_farfield as gff
from fpo_solver import _chebyshev_barycentric_matrix
from ticra_field import spherical_hats

_PI = np.pi
_SQRT2PI = np.sqrt(2.0 * np.pi)
_SQRTPI = np.sqrt(np.pi)


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0.0 else v


def _beam_h_polarization(feed, d: np.ndarray, feed_axis: np.ndarray) -> np.ndarray:
    """按 Chou et al. (2001) 式 (4) 获取发射方向 d 上的真实馈源磁场极化单位矢量 e_m^H。"""
    _, e_H, _ = gff.feed_far_polarization(feed, d, feed_axis)
    return e_H[0]


def _illumination_stats(feed, reflector: ParabolicReflector) -> dict:
    """照射脚印统计：等效锥角、脚印半径、边缘最亮处照度"""
    foot = gff.illumination_footprint(feed, reflector, frac=0.99)
    W = reflector.focus()
    ax = _normalize(reflector.center() - W)
    rim = reflector.rim(720) - W
    r = np.linalg.norm(rim, axis=1)
    khat = rim / r[:, None]
    th = np.arccos(np.clip(khat @ ax, -1.0, 1.0))
    F = gff.feed_far_amplitude(feed, th)
    F0 = float(gff.feed_far_amplitude(feed, 0.0))
    return {
        "theta_eff": float(foot["theta_eff"]),
        "rho_eff": float(foot["rho_eff"]),
        "ratio": float(foot["rho_eff"] / reflector.a),
        "edge_db": float(20.0 * np.log10(np.max(F) / max(F0, 1e-30) + 1e-30)),
        "rim_angle": float(np.max(th)),
    }


# --------------------------------------------------------------------------- #
# 1. 抛物面反射器几何模型
# --------------------------------------------------------------------------- #
class ParabolicReflector:
    """旋转抛物面 z = (x^2 + y^2) / (4F) 上投影圆心位于 (offset_x, offset_y)、直径为 D 的反射面"""

    def __init__(self, F: float, D: float, offset_x: float = 0.0, offset_y: float = 0.0):
        self.F = float(F)
        self.D = float(D)
        self.a = 0.5 * self.D
        self.ox = float(offset_x)
        self.oy = float(offset_y)

    def z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x * x + y * y) / (4.0 * self.F)

    def focus(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.F])

    def center(self) -> np.ndarray:
        return np.array([self.ox, self.oy, self.z(self.ox, self.oy)])

    def inside(self, P: np.ndarray) -> bool:
        return bool(((P[0] - self.ox) ** 2 + (P[1] - self.oy) ** 2) <= self.a ** 2 + 1e-12)

    def rim(self, n: int = 1440) -> np.ndarray:
        t = np.linspace(0.0, 2.0 * _PI, n, endpoint=False)
        x = self.ox + self.a * np.cos(t)
        y = self.oy + self.a * np.sin(t)
        return np.stack([x, y, self.z(x, y)], axis=-1)

    def hit_ray(self, W: np.ndarray, d: np.ndarray) -> np.ndarray | None:
        """求从点 W 沿方向 d 发射的射线 W + t*d (t > 0) 与抛物面的交点"""
        W = np.asarray(W, dtype=float)
        d = _normalize(d)
        A = (d[0] ** 2 + d[1] ** 2) / (4.0 * self.F)
        B = 2.0 * (W[0] * d[0] + W[1] * d[1]) / (4.0 * self.F) - d[2]
        C = (W[0] ** 2 + W[1] ** 2) / (4.0 * self.F) - W[2]
        roots = []
        if abs(A) < 1e-14:
            if abs(B) > 1e-14:
                roots = [-C / B]
        else:
            disc = B * B - 4.0 * A * C
            if disc >= 0.0:
                sq = np.sqrt(disc)
                roots = [(-B - sq) / (2.0 * A), (-B + sq) / (2.0 * A)]
        roots = [t for t in roots if t > 1e-9]
        return (W + min(roots) * d) if roots else None

    def theta_extent(self, W: np.ndarray, ax: np.ndarray, n: int = 720) -> float:
        """从馈源位置 W 沿轴向 ax 观察反射面边缘的最大半张角 theta_max（弧度）"""
        P = self.rim(n) - np.asarray(W, dtype=float)
        R = np.linalg.norm(P, axis=1)
        cosang = np.clip((P @ _normalize(ax)) / R, -1.0, 1.0)
        return float(np.arccos(cosang.min()))


# --------------------------------------------------------------------------- #
# 2. 多波束张量向量化求解器 (Batch Vectorized Chou-Pathak Solver)
# --------------------------------------------------------------------------- #
class BatchChouPathakSolver:
    """将全部 M 束高斯波束打包在维度 (M, K) 上并行求解，消除逐束 Python 循环。

    提速优化：
    1. 支持 `from_parabolic_arrays(...)` 类方法，直接从 NumPy 批量数组初始化，零 Python 对象构造开销；
    2. `evaluate_all_beams` 自动跳过远离口径外缘的内区波束（`skip_interior_edge=True`，判定依据为
       波束中心及全部观测角鞍点距外缘均超过 `edge_sigma * w_m`），避免对 ~75-85% 内区波束白跑
       12 步边缘绕射牛顿迭代与菲涅尔积分。
    """

    def __init__(self, beams: list[GBBeamEntry], k: float,
                 taylor_sa_thresh: float = 1e-2, pole_cancel_eps: float = 1e-3):
        self.M = len(beams)
        self.k = float(k)
        self.taylor_sa_thresh = float(taylor_sa_thresh)
        self.pole_cancel_eps = float(pole_cancel_eps)

        self.O = np.stack([b.O for b in beams], axis=0)                               # (M, 3)
        self.Rl = np.stack([np.stack([b.lm.xhat, b.lm.yhat, b.lm.zhat])
                            for b in beams], axis=0)                                  # (M, 3, 3)
        self.R1 = np.array([b.lm.R1 for b in beams], dtype=float)[:, None]            # (M, 1)
        self.R2 = np.array([b.lm.R2 for b in beams], dtype=float)[:, None]            # (M, 1)
        self.xo = np.array([b.lm.xo for b in beams], dtype=float)[:, None]            # (M, 1)
        self.yo = np.array([b.lm.yo for b in beams], dtype=float)[:, None]            # (M, 1)
        self.A1 = np.array([b.lm.A1 for b in beams], dtype=float)[:, None]            # (M, 1)
        self.A2 = np.array([b.lm.A2c for b in beams], dtype=float)[:, None]           # (M, 1)
        self.B1 = np.array([b.lm.B1 for b in beams], dtype=float)[:, None]            # (M, 1)
        self.B2 = np.array([b.lm.B2c for b in beams], dtype=float)[:, None]           # (M, 1)
        self.jac = np.array([b.lm.jac for b in beams], dtype=float)[:, None]          # (M, 1)
        self.Mmat = np.stack([b.lm.M for b in beams], axis=0)                         # (M, 2, 2)
        self.Minv = np.stack([b.lm.Minv for b in beams], axis=0)                      # (M, 2, 2)
        self.a_rim = np.array([b.lm.a for b in beams], dtype=float)                   # (M,)
        self.rho0 = np.array([b.lm.rho0 for b in beams], dtype=float)                 # (M,)

        self.L = np.array([b.beam.L for b in beams], dtype=float)[:, None]            # (M, 1)
        self.b = np.array([b.beam.b for b in beams], dtype=float)[:, None]            # (M, 1)
        self.Q0 = 1.0 / (self.L + 1j * self.b)                                        # (M, 1)
        self.C = np.stack([b.beam.C for b in beams], axis=0)                          # (M, 3, 3)
        self.xi_dir = np.stack([b.beam.xi_dir for b in beams], axis=0)[:, None, :]    # (M, 1, 3)
        self.zi_dir = np.stack([b.beam.zi_dir for b in beams], axis=0)[:, None, :]    # (M, 1, 3)
        self.H0_scalar = np.array([b.beam.H0_scalar for b in beams], dtype=complex)[:, None]
        self.inc_long = bool(beams[0].beam.include_longitudinal) if beams else True
        # 每束在反射点处的光斑半宽 w_m = sqrt(2*(L^2+b^2)/(k*b))
        b_flat = np.maximum(self.b[:, 0], 1e-30)
        self.w_beam = np.sqrt(2.0 * (self.L[:, 0] ** 2 + b_flat ** 2) / (self.k * b_flat))
        self.last_n_edge = self.M

    @classmethod
    def from_parabolic_arrays(
        cls,
        F: float,
        D: float,
        ox: float,
        oy: float,
        O: np.ndarray,
        d_glob: np.ndarray,
        e_h_glob: np.ndarray,
        L_arr: np.ndarray,
        b_arr: np.ndarray,
        H0_arr: np.ndarray,
        k: float,
        include_longitudinal: bool = True,
        taylor_sa_thresh: float = 1e-2,
        pole_cancel_eps: float = 1e-3,
    ) -> "BatchChouPathakSolver":
        """全向量化构造抛物面 BatchChouPathakSolver，彻底跳过逐束 Python 对象实例化。"""
        self = cls.__new__(cls)
        O = np.asarray(O, dtype=float)
        d_glob = np.asarray(d_glob, dtype=float)
        e_h_glob = np.asarray(e_h_glob, dtype=float)
        L_arr = np.asarray(L_arr, dtype=float)
        b_arr = np.asarray(b_arr, dtype=float)
        H0_arr = np.asarray(H0_arr, dtype=np.complex128)

        M = O.shape[0]
        F = float(F)
        a = 0.5 * float(D)
        ox = float(ox)
        oy = float(oy)

        self.M = M
        self.k = float(k)
        self.taylor_sa_thresh = float(taylor_sa_thresh)
        self.pole_cancel_eps = float(pole_cancel_eps)
        self.O = O

        # 1. 批量构建局部主曲率坐标系 (xhat, yhat, zhat) 与主曲率半径 (R1, R2)
        r0 = np.hypot(O[:, 0], O[:, 1])                                               # (M,)
        px = O[:, 0] / (2.0 * F)
        py = O[:, 1] / (2.0 * F)
        nrm = np.stack([-px, -py, np.ones(M, dtype=float)], axis=-1)                  # (M, 3)
        zhat = nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)

        rx = np.where(r0 > 1e-12, O[:, 0] / np.maximum(r0, 1e-12), 1.0)
        ry = np.where(r0 > 1e-12, O[:, 1] / np.maximum(r0, 1e-12), 0.0)
        rhat = np.stack([rx, ry, np.zeros(M, dtype=float)], axis=-1)
        m_vec = rhat - np.einsum('ij,ij->i', rhat, zhat)[:, None] * zhat
        m_norm = np.linalg.norm(m_vec, axis=-1, keepdims=True)
        fallback = np.stack([1.0 - zhat[:, 0] ** 2, -zhat[:, 0] * zhat[:, 1], -zhat[:, 0] * zhat[:, 2]], axis=-1)
        m_vec = np.where(m_norm < 1e-12, fallback, m_vec)
        xhat = m_vec / np.linalg.norm(m_vec, axis=-1, keepdims=True)
        yhat = np.cross(zhat, xhat)
        self.Rl = np.stack([xhat, yhat, zhat], axis=1)                                # (M, 3, 3)

        p = r0 / (2.0 * F)
        q = 1.0 / np.sqrt(1.0 + p * p)
        self.R1 = (-2.0 * F / (q ** 3))[:, None]
        self.R2 = (-2.0 * F / q)[:, None]

        # 2. 批量计算口径圆在切平面上的精确投影椭圆 (xo, yo, Mmat, Minv, jac, A1, B1, A2, B2)
        A_proj = self.Rl[:, :2, :]                                                    # (M, 2, 3)
        B_proj_T = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [ox / (2.0 * F), oy / (2.0 * F)],
        ], dtype=float)                                                               # (3, 2)
        d0 = np.stack([
            ox - O[:, 0],
            oy - O[:, 1],
            (ox * ox + oy * oy + a * a) / (4.0 * F) - O[:, 2],
        ], axis=-1)                                                                   # (M, 3)
        center = np.einsum('mij,mj->mi', A_proj, d0)                                  # (M, 2)
        Mmat = a * np.einsum('mij,jk->mik', A_proj, B_proj_T)                         # (M, 2, 2)
        detM = Mmat[:, 0, 0] * Mmat[:, 1, 1] - Mmat[:, 0, 1] * Mmat[:, 1, 0]
        inv_det = 1.0 / detM
        Minv = np.empty_like(Mmat)
        Minv[:, 0, 0] = Mmat[:, 1, 1] * inv_det
        Minv[:, 0, 1] = -Mmat[:, 0, 1] * inv_det
        Minv[:, 1, 0] = -Mmat[:, 1, 0] * inv_det
        Minv[:, 1, 1] = Mmat[:, 0, 0] * inv_det

        self.xo = center[:, 0:1]
        self.yo = center[:, 1:2]
        self.Mmat = Mmat
        self.Minv = Minv
        self.jac = np.abs(detM)[:, None]
        self.a_rim = np.full(M, a, dtype=float)

        uv0 = np.einsum('mij,mj->mi', Minv, -center)                                  # (M, 2)
        rho0 = np.hypot(uv0[:, 0], uv0[:, 1])
        phi0 = np.where(rho0 > 1e-12, np.arctan2(uv0[:, 1], uv0[:, 0]), 0.0)
        cs, sn = np.cos(phi0), np.sin(phi0)
        self.rho0 = rho0
        self.A1 = (Mmat[:, 0, 0] * cs + Mmat[:, 0, 1] * sn)[:, None]
        self.B1 = (Mmat[:, 1, 0] * cs + Mmat[:, 1, 1] * sn)[:, None]
        self.A2 = (-Mmat[:, 0, 0] * sn + Mmat[:, 0, 1] * cs)[:, None]
        self.B2 = (-Mmat[:, 1, 0] * sn + Mmat[:, 1, 1] * cs)[:, None]

        # 3. 批量构建波束局部坐标系 C = [xi_dir; yi_dir; zi_dir] 与复参数
        z_loc = np.einsum('mij,mj->mi', self.Rl, d_glob)
        zi_dir = z_loc / np.linalg.norm(z_loc, axis=-1, keepdims=True)
        x_loc = np.einsum('mij,mj->mi', self.Rl, e_h_glob)
        x_loc = x_loc - np.einsum('ij,ij->i', x_loc, zi_dir)[:, None] * zi_dir
        xi_dir = x_loc / np.linalg.norm(x_loc, axis=-1, keepdims=True)
        yi_dir = np.cross(zi_dir, xi_dir)

        self.L = L_arr[:, None]
        self.b = b_arr[:, None]
        self.Q0 = 1.0 / (self.L + 1j * self.b)
        self.C = np.stack([xi_dir, yi_dir, zi_dir], axis=1)                           # (M, 3, 3)
        self.xi_dir = xi_dir[:, None, :]                                              # (M, 1, 3)
        self.zi_dir = zi_dir[:, None, :]                                              # (M, 1, 3)
        self.H0_scalar = H0_arr[:, None]
        self.inc_long = bool(include_longitudinal)
        b_flat = np.maximum(b_arr, 1e-30)
        self.w_beam = np.sqrt(2.0 * (L_arr ** 2 + b_flat ** 2) / (self.k * b_flat))
        self.last_n_edge = M
        return self

    def _fbar_batch(self, x: np.ndarray, y: np.ndarray, Sl: np.ndarray,
                    idx: np.ndarray | None = None) -> np.ndarray:
        """批量计算 (M_sub, K, 3) 局部被积函数幅度 F_bar(x, y)"""
        if idx is None:
            R1, R2, C, L, b, H0 = self.R1, self.R2, self.C, self.L, self.b, self.H0_scalar
            xi_dir, zi_dir = self.xi_dir, self.zi_dir
        else:
            R1, R2, C = self.R1[idx], self.R2[idx], self.C[idx]
            L, b, H0 = self.L[idx], self.b[idx], self.H0_scalar[idx]
            xi_dir, zi_dir = self.xi_dir[idx], self.zi_dir[idx]

        zp = -0.5 * (x * x / R1 + y * y / R2)                                         # (Ms, K)
        r_loc = np.stack([x, y, zp], axis=-1)                                         # (Ms, K, 3)
        ri = np.einsum('mkj,mij->mki', r_loc, C)                                      # (Ms, K, 3)
        xi, zi = ri[..., 0], ri[..., 2]                                               # (Ms, K)

        Qz = 1.0 / ((L + zi) + 1j * b)                                                # (Ms, K)
        det_sqrt = (L + 1j * b) * Qz
        amp = det_sqrt * H0                                                           # (Ms, K)
        if self.inc_long:
            vec = xi_dir - (Qz * xi)[..., None] * zi_dir
        else:
            vec = xi_dir
        Hm = amp[..., None] * vec                                                     # (Ms, K, 3)

        nvl = np.stack([x / R1, y / R2, np.ones_like(x)], axis=-1)                    # (Ms, K, 3)
        J = np.cross(nvl, Hm)
        return (1j * (self.k ** 2) / (2.0 * _PI)) * np.cross(Sl, np.cross(Sl, J))

    def _edge_terms_batch(self, phi: np.ndarray, a0, a1, cc, xs, ys,
                          A1=None, A2=None, B1=None, B2=None, xo=None, yo=None):
        if A1 is None:
            A1, A2, B1, B2, xo, yo = self.A1, self.A2, self.B1, self.B2, self.xo, self.yo
        c, s = np.cos(phi), np.sin(phi)
        Xr = A1 * c + A2 * s
        Yr = B1 * c + B2 * s
        Xrp = -A1 * s + A2 * c
        Yrp = -B1 * s + B2 * c
        x = xo + Xr
        y = yo + Yr
        fx = -2.0 * a0 * (x - xs) - 2.0 * cc * (y - ys)
        fy = -2.0 * a1 * (y - ys) - 2.0 * cc * (x - xs)
        D = Xrp * fx + Yrp * fy
        dfx = -2.0 * a0 * Xrp - 2.0 * cc * Yrp
        dfy = -2.0 * a1 * Yrp - 2.0 * cc * Xrp
        dD = -Xr * fx - Yr * fy + Xrp * dfx + Yrp * dfy
        return x, y, fx, fy, Xr, Yr, Xrp, Yrp, D, dD

    def evaluate_all_beams(self, S_global: np.ndarray, newton_iters: int = 12,
                           skip_interior_edge: bool = True,
                           edge_sigma: float = 5.0) -> np.ndarray:
        """在 K 个全局方向 S_global (K, 3) 上一次性计算全部 M 束的全局散射矢量包络 (M, K, 3)"""
        S_global = np.atleast_2d(np.asarray(S_global, dtype=float))                   # (K, 3)
        Sl = np.einsum('kj,mij->mki', S_global, self.Rl)                              # (M, K, 3)
        Sx, Sy, Sz = Sl[..., 0], Sl[..., 1], Sl[..., 2]                               # (M, K)

        c11 = self.C[:, 0, 0:1]
        c12 = self.C[:, 0, 1:2]
        c21 = self.C[:, 1, 0:1]
        c22 = self.C[:, 1, 1:2]
        c31 = self.C[:, 2, 0:1]
        c32 = self.C[:, 2, 1:2]
        c33 = self.C[:, 2, 2:3]

        a0 = 0.5 * ((Sz - c33) / self.R1 + (c11 ** 2 + c21 ** 2) * self.Q0)
        a1 = 0.5 * ((Sz - c33) / self.R2 + (c12 ** 2 + c22 ** 2) * self.Q0)
        b0 = Sx - c31
        b1 = Sy - c32
        cc = np.broadcast_to(0.5 * (c11 * c12 + c21 * c22) * self.Q0, a0.shape)

        den = a0 * a1 - cc ** 2
        xs = (a1 * b0 - b1 * cc) / (2.0 * den)
        ys = (a0 * b1 - b0 * cc) / (2.0 * den)
        fs = (a1 * b0 ** 2 + a0 * b1 ** 2 - 2.0 * b1 * b0 * cc) / (4.0 * den)

        # 1. 全部 M 束的解析反射场 Pr (M, K, 3)
        Fs = self._fbar_batch(xs, ys, Sl)
        w1 = gs.spim(-1j * self.k * a1)
        w2 = gs.spim(-1j * self.k * den / a1)
        Pr = (-_PI / (w1 * w2))[..., None] * Fs * np.exp(1j * self.k * fs)[..., None]
        Pr = np.where(np.isfinite(Pr), Pr, 0.0)

        # 2. 筛选需要计算边缘绕射的波束：内区波束中心与全部 K 个鞍点均远离外缘时，
        #    T(Sa) = 1 且 Pd < exp(-edge_sigma^2) (< 1e-11)，直接令 Ps = Pr 跳过牛顿迭代
        dxs_all = xs - self.xo
        dys_all = ys - self.yo
        u_s_all = self.Minv[:, 0, 0:1] * dxs_all + self.Minv[:, 0, 1:2] * dys_all
        v_s_all = self.Minv[:, 1, 0:1] * dxs_all + self.Minv[:, 1, 1:2] * dys_all

        if skip_interior_edge and self.M > 0:
            margin_norm = float(edge_sigma) * self.w_beam / np.maximum(self.a_rim, 1e-12)
            thresh_rho = np.maximum(1.0 - margin_norm, 0.0)
            # 鞍点在归一化口径圆内的最大模长（保守包络）
            rs_max = np.max(np.sqrt(np.abs(u_s_all) ** 2 + np.abs(v_s_all) ** 2), axis=1)
            need_edge = (self.rho0 >= thresh_rho) | (rs_max >= thresh_rho) | (~np.isfinite(rs_max))
            idx_e = np.where(need_edge)[0]
        else:
            idx_e = np.arange(self.M, dtype=np.int32)

        self.last_n_edge = int(len(idx_e))
        Ps = Pr.copy()

        if len(idx_e) > 0:
            a0_e, a1_e, cc_e = a0[idx_e], a1[idx_e], cc[idx_e]
            den_e, xs_e, ys_e, fs_e = den[idx_e], xs[idx_e], ys[idx_e], fs[idx_e]
            Sl_e, Pr_e = Sl[idx_e], Pr[idx_e]
            xo_e, yo_e = self.xo[idx_e], self.yo[idx_e]
            A1_e, A2_e = self.A1[idx_e], self.A2[idx_e]
            B1_e, B2_e = self.B1[idx_e], self.B2[idx_e]
            jac_e, Mmat_e = self.jac[idx_e], self.Mmat[idx_e]
            u_s, v_s = u_s_all[idx_e], v_s_all[idx_e]

            # 边缘鞍点初值（三次闭式解）与向量化阻尼复牛顿迭代（仅在边缘波束子集 idx_e 上执行）
            X = xo_e - xs_e
            Y = yo_e - ys_e
            H1 = 4.0 * (a0_e * A1_e * A2_e + a1_e * B1_e * B2_e
                        + cc_e * (A2_e * B1_e + B2_e * A1_e))
            H2 = 2.0 * (a0_e * (A1_e ** 2 - A2_e ** 2) + a1_e * (B1_e ** 2 - B2_e ** 2)
                        + 2.0 * cc_e * (A1_e * B1_e - A2_e * B2_e))
            H3 = 2.0 * (a0_e * A1_e * X + a1_e * B1_e * Y + cc_e * (A1_e * Y + B1_e * X))
            H4 = -2.0 * (a0_e * A2_e * X + a1_e * B2_e * Y + cc_e * (A2_e * Y + B2_e * X))
            H5 = -0.5 * H1

            deg = (np.abs(H1) + np.abs(H2)) < 1e-12 * (np.abs(H3) + np.abs(H4) + 1.0)
            ok_h3 = np.abs(H3) > 1e-14
            phi_deg = np.where(ok_h3, np.arctan(-H4 / np.where(ok_h3, H3, 1.0 + 0.0j)), 0.0 + 0.0j)

            H2_safe = np.where(np.abs(H2) > 1e-14, H2, 1.0 + 0.0j)
            al1 = (H4 - 2.0 * H1) / H2_safe
            al2 = -2.0 * (H2 + H3) / H2_safe
            al3 = -2.0 * (H4 + H5) / H2_safe
            Q = (3.0 * al2 - al1 ** 2) / 9.0
            R = (9.0 * al1 * al2 - 27.0 * al3 - 2.0 * al1 ** 3) / 54.0
            Sst = gs.cbrt_complex(R + np.sqrt(Q ** 3 + R ** 2))
            Sst_safe = np.where(np.abs(Sst) > 1e-30, Sst, 1.0 + 0.0j)
            Tst = np.where(np.abs(Sst) > 1e-30, -Q / Sst_safe, 0.0 + 0.0j)

            z1 = Sst + Tst - al1 / 3.0
            z2 = -0.5 * (Sst + Tst) - al1 / 3.0 + 0.5j * np.sqrt(3.0) * (Sst - Tst)
            z3 = -0.5 * (Sst + Tst) - al1 / 3.0 - 0.5j * np.sqrt(3.0) * (Sst - Tst)
            cand = np.stack([z1, z2, z3], axis=0)
            idx = np.argmin(np.abs(cand), axis=0)
            z_init = np.take_along_axis(cand, idx[None, ...], axis=0)[0]
            phi = np.where(deg, phi_deg, np.arcsin(np.asarray(z_init, dtype=complex)))
            phi = np.where(np.isfinite(phi), phi, 0.0 + 0.0j)

            with np.errstate(all="ignore"):
                for _ in range(newton_iters):
                    _, _, _, _, _, _, _, _, D_val, dD = self._edge_terms_batch(
                        phi, a0_e, a1_e, cc_e, xs_e, ys_e, A1_e, A2_e, B1_e, B2_e, xo_e, yo_e
                    )
                    Dabs = np.abs(D_val)
                    if np.max(Dabs) < 1e-13:
                        break
                    good = np.isfinite(Dabs) & np.isfinite(dD) & (np.abs(dD) > 1e-300)
                    step = np.where(good, D_val / np.where(good, dD, 1.0), 0.0)
                    mag = np.abs(step)
                    step = step * np.where(mag > 0.3, 0.3 / np.maximum(mag, 1e-300), 1.0)
                    trial = phi - step
                    _, _, _, _, _, _, _, _, Dt, _ = self._edge_terms_batch(
                        trial, a0_e, a1_e, cc_e, xs_e, ys_e, A1_e, A2_e, B1_e, B2_e, xo_e, yo_e
                    )
                    Dt_abs = np.abs(Dt)
                    better = np.isfinite(Dt_abs) & (Dt_abs < Dabs)
                    phi = np.where(better, trial, phi - 0.5 * step)

            bad = ~np.isfinite(phi) | (np.abs(np.imag(phi)) > 3.0) | (np.abs(np.real(phi)) > _PI)
            phi1se = np.where(bad, 0.0 + 0.0j, phi)

            # 3. 边缘绕射场 Pd 与统一过渡函数 T(Sa)
            x_e, y_e, fx_e, fy_e, Xr, Yr, Xrp, Yrp, _, _ = self._edge_terms_batch(
                phi1se, a0_e, a1_e, cc_e, xs_e, ys_e, A1_e, A2_e, B1_e, B2_e, xo_e, yo_e
            )
            gpd = fx_e * Xr + fy_e * Yr
            gpp_phi_e = (-2.0 * a0_e * Xrp ** 2 - 4.0 * cc_e * Xrp * Yrp - 2.0 * a1_e * Yrp ** 2
                         - fx_e * Xr - fy_e * Yr)
            f_se = (fs_e - a0_e * (x_e - xs_e) ** 2 - a1_e * (y_e - ys_e) ** 2
                    - 2.0 * cc_e * (x_e - xs_e) * (y_e - ys_e))
            Fe = self._fbar_batch(x_e, y_e, Sl_e, idx=idx_e)

            with np.errstate(all="ignore"):
                coef_d = jac_e / (1j * self.k * gpd)
                coef_d = np.where(np.isfinite(coef_d), coef_d, 0.0)
                tail_d = (1j * _SQRT2PI * np.exp(1j * self.k * f_se)
                          / gs.spim(1j * self.k * gpp_phi_e))
                tail_d = np.where(np.isfinite(tail_d), tail_d, 0.0)
            Pd = Fe * coef_d[..., None] * tail_d[..., None]

            rho_1s = gs.srep(u_s * u_s + v_s * v_s)
            rho_nz = np.abs(rho_1s) > 1e-14
            rho_safe = np.where(rho_nz, rho_1s, 1.0 + 0.0j)
            cos_psi = np.where(rho_nz, u_s / rho_safe, 1.0 + 0.0j)
            sin_psi = np.where(rho_nz, v_s / rho_safe, 0.0 + 0.0j)

            X_phi_s = Mmat_e[:, 0, 0:1] * (-sin_psi) + Mmat_e[:, 0, 1:2] * cos_psi
            Y_phi_s = Mmat_e[:, 1, 0:1] * (-sin_psi) + Mmat_e[:, 1, 1:2] * cos_psi
            gpp_phi_s_norm = -2.0 * (a0_e * X_phi_s ** 2
                                     + 2.0 * cc_e * X_phi_s * Y_phi_s
                                     + a1_e * Y_phi_s ** 2)
            gpp_rho_1s = (4.0 * (jac_e ** 2) * den_e) / gpp_phi_s_norm

            sa_taylor = gs.srep(-0.5j * self.k * gpp_rho_1s) * (1.0 - rho_1s)
            sa_exact = np.sqrt(1j * self.k * (fs_e - f_se))
            sa_exact = np.where(np.real(sa_exact) * np.real(sa_taylor) < 0.0,
                                -sa_exact, sa_exact)
            Sa = np.where((np.abs(sa_exact) < self.taylor_sa_thresh) & rho_nz, sa_taylor, sa_exact)

            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                erf_Sa = erf(Sa)
                half_erfc = 0.5 * (1.0 + erf_Sa)
                T = half_erfc + np.exp(-Sa ** 2) / (2.0 * _SQRTPI * Sa)

                pos_re = np.real(Sa) > 0.0
                half_erfc = np.where(np.isfinite(half_erfc), half_erfc, np.where(pos_re, 1.0, 0.0))
                T = np.where(np.isfinite(T), T, np.where(pos_re, 1.0, 0.0))
                Pd = np.where(np.isfinite(Pd), Pd, 0.0)

                Ps_literal = Pr_e * T[..., None] + Pd
                at_pole = (np.abs(Sa) < self.pole_cancel_eps) | (~np.isfinite(Ps_literal).all(axis=-1))
                Ps[idx_e] = np.where(at_pole[..., None], Pr_e * half_erfc[..., None], Ps_literal)

        # 转回全局坐标系：(M, K, 3) @ (M, 3, 3) -> (M, K, 3)
        return np.einsum('mki,mij->mkj', Ps, self.Rl)

class GBBeamEntry:
    """单束高斯波束的反射点、局部曲面模型与散射求解器封装"""
    __slots__ = ("O", "d_m", "dir", "lm", "beam", "solver", "coef", "inside")

    def __init__(self, O: np.ndarray, d_m: float, direction: np.ndarray,
                 lm: gs.LocalSurfaceModel, beam: gs.GaussianBeam,
                 coef: complex, inside: bool):
        self.O = O
        self.d_m = d_m
        self.dir = direction
        self.lm = lm
        self.beam = beam
        self.solver = gs.ChouPathakSingle(lm, beam)
        self.coef = complex(coef)
        self.inside = bool(inside)


class FarFieldGBExpansion:
    """基于 Chou et al. (2001) §II 远场点匹配的高斯波束展开器"""

    mode = "multi"

    def __init__(self, feed, reflector: ParabolicReflector,
                 w_rel: float = 0.25, cone_margin: float = 1.15,
                 n_beams_min: int | None = 55, reg: float = 1e-8,
                 verbose: bool = True):
        self.feed = feed
        self.k = float(feed.k)
        self.refl = reflector
        self.w_rel = float(w_rel)
        self.cone_margin = float(cone_margin)
        self.n_beams_min = n_beams_min
        self.reg = float(reg)
        self.verbose = bool(verbose)

        self.W = reflector.focus()
        self.ax = _normalize(reflector.center() - self.W)
        self.x_prime, _, _ = gff.orthobasis(self.ax)

        self.decomp: gff.FarFieldDecompositionResult | None = None
        self.beams: list[GBBeamEntry] = []
        self.batch_solver: BatchChouPathakSolver | None = None
        self.max_incidence_deg: float = 0.0

    def build(self) -> FarFieldGBExpansion:
        """执行远场矢量展开并构建所有波束在反射面上的局部散射求解器"""
        dec = gff.decompose_feed_farfield(
            self.feed,
            self.refl,
            w_rel=self.w_rel,
            cone_margin=self.cone_margin,
            n_beams_min=self.n_beams_min,
            reg=self.reg,
        )
        self.decomp = dec
        self.b = dec.b
        self.w0 = dec.w0

        beams = []
        inc_angles = []
        for d, e_h, c_far in zip(dec.dirs, dec.e_h_dirs, dec.c_far):
            O = self.refl.hit_ray(self.W, d)
            if O is None:
                continue
            d_m = float(np.linalg.norm(O - self.W))
            lm = gs.LocalSurfaceModel(self.refl.F, self.refl.D, self.refl.ox, self.refl.oy, O)
            to_local = np.stack([lm.xhat, lm.yhat, lm.zhat])
            zi_local = to_local @ d
            pol_local = to_local @ e_h

            h0_at_Om = complex(c_far) * np.exp(-1j * self.k * d_m) / (self.k * (d_m + 1j * self.b))
            bm = gs.GaussianBeam(self.b, d_m, zi_local, pol_local, k=self.k, H0_complex=h0_at_Om)
            beams.append(GBBeamEntry(
                O=O, d_m=d_m, direction=d, lm=lm, beam=bm,
                coef=h0_at_Om, inside=self.refl.inside(O),
            ))
            inc_angles.append(np.degrees(np.arccos(min(1.0, abs(d @ lm.zhat)))))

        self.beams = beams
        self.batch_solver = BatchChouPathakSolver(beams, self.k)
        self.max_incidence_deg = float(np.max(inc_angles)) if inc_angles else 0.0

        if self.verbose:
            n_in = sum(1 for b in beams if b.inside)
            print(f"[GBMA] Chou 2001 远场展开: 波束数 M={len(beams)} (口径内 {n_in}/{len(beams)}), "
                  f"b={dec.b*1e3:.1f} mm, w0={dec.w0*1e3:.1f} mm, "
                  f"Δθ={np.degrees(dec.dtheta):.2f}°, LSQ残差={dec.lsq_rel_err:.2e}")
        return self


class SingleBeamExpansion:
    """把馈源本身当作一束高斯波束（b = b_f），适用于窄波束弱边缘照射场景"""

    mode = "single"

    def __init__(self, feed, reflector: ParabolicReflector, verbose: bool = False,
                 illum: dict | None = None):
        self.feed = feed
        self.k = float(feed.k)
        self.refl = reflector
        self.verbose = bool(verbose)
        self.decomp = None

        self.W = reflector.focus()
        self.ax = _normalize(reflector.center() - self.W)
        self.x_prime, _, _ = gff.orthobasis(self.ax)
        self.b = float(feed.b)
        self.w0 = float(np.sqrt(2.0 * self.b / self.k))

        O = reflector.hit_ray(self.W, self.ax)
        if O is None:
            raise RuntimeError("馈源轴线与反射面无交点，不能使用单束模式")
        self.O = np.asarray(O, dtype=float)
        self.d_m = float(np.linalg.norm(self.O - self.W))
        lm = gs.LocalSurfaceModel(reflector.F, reflector.D,
                                  reflector.ox, reflector.oy, self.O)
        to_local = np.stack([lm.xhat, lm.yhat, lm.zhat])
        zi_local = to_local @ self.ax
        pol_local = to_local @ _beam_h_polarization(feed, self.ax, self.ax)

        f0 = float(gff.feed_far_amplitude(feed, 0.0))
        h0 = complex(f0 * np.exp(-1j * self.k * self.d_m) / (self.k * (self.d_m + 1j * self.b)))
        bm = gs.GaussianBeam(self.b, self.d_m, zi_local, pol_local,
                             k=self.k, H0_complex=h0)
        self.beams = [GBBeamEntry(O=self.O, d_m=self.d_m, direction=self.ax, lm=lm,
                                  beam=bm, coef=h0, inside=reflector.inside(self.O))]
        self.batch_solver = BatchChouPathakSolver(self.beams, self.k)
        self.max_incidence_deg = float(
            np.degrees(np.arccos(np.clip(abs(self.ax @ lm.zhat), -1.0, 1.0))))

        self.illum = illum if illum is not None else _illumination_stats(feed, reflector)
        if self.verbose:
            print(f"[GBMA] 单束模式: b=b_f={self.b*1e3:.2f} mm, M=1, "
                  f"边缘照度={self.illum['edge_db']:.1f} dB")


# --------------------------------------------------------------------------- #
# 4. 远场相干叠加：精确逐点 GBMA 与 方式 1（FPO 相位剥离 + Chebyshev 插值加速 GBMA）
# --------------------------------------------------------------------------- #
def build_gbma_expansion(feed, cfg, verbose: bool = True):
    """构建并返回 GBMA 展开对象（多切面扫描只需构建一次）"""
    refl = ParabolicReflector(cfg.F, cfg.D, cfg.offset_x, cfg.offset_y)
    illum = _illumination_stats(feed, refl)

    mode = str(getattr(cfg, "gbma_beam_mode", "multi")).strip().lower()
    if mode == "auto":
        ratio_lim = float(getattr(cfg, "gbma_single_ratio", 0.25))
        rim_lim = float(getattr(cfg, "gbma_single_rim_db", -25.0))
        single_ok = (illum["ratio"] <= ratio_lim) and (illum["edge_db"] <= rim_lim)
        mode = "single" if single_ok else "multi"
    elif mode not in ("single", "multi"):
        raise ValueError(f"gbma_beam_mode 只能是 'auto'/'single'/'multi'，当前为 {mode!r}")

    if mode == "single":
        return SingleBeamExpansion(feed, refl, verbose=verbose, illum=illum)
    return FarFieldGBExpansion(
        feed,
        refl,
        w_rel=getattr(cfg, "gbma_w_rel", 0.25),
        cone_margin=getattr(cfg, "gbma_cone_margin", 1.15),
        n_beams_min=getattr(cfg, "gbma_n_beams_min", 55),
        reg=getattr(cfg, "gbma_reg", 1e-8),
        verbose=verbose,
    ).build()


def compute_gbma_far_field(expansion, theta_deg, phi_deg: float,
                           origin: np.ndarray | None = None):
    """张量向量化逐点精确 GBMA，返回归一化远场 (E_far, H_far)（watt^(1/2)）。"""
    S, _, _ = spherical_hats(theta_deg, phi_deg)                # (N, 3)
    if origin is None:
        origin = np.zeros(3)
    k = expansion.k
    batch = expansion.batch_solver

    # (M, N, 3) 各束剥离中心相位后的全局散射场
    P_glob = batch.evaluate_all_beams(S)
    # 乘回各束反射点 O_m 的精确快变相位 exp(j k S · (O_m - origin)) 并对 M 束求和
    phase_shift = np.exp(1j * k * ((batch.O - origin[None, :]) @ S.T))   # (M, N)
    E_far = np.einsum('mn,mni->ni', phase_shift, P_glob)
    H_far = np.cross(S, E_far)
    return E_far, H_far


def compute_fpo_gbma_far_field(expansion, theta_deg, phi_deg: float,
                               n_cheb_nodes: int = 28,
                               origin: np.ndarray | None = None):
    """方式 1：用 FPO 的中心相位剥离 + Chebyshev 重心插值加速 GBMA（FPO-GBMA）。

    原理：
    - 每束高斯波束以反射点 O_m 为局部原点，其散射场 P_m^s(ŝ) 已天然剥离了中心快变相位 exp(j k ŝ·O_m)，
      在方向余弦 u = sinθ 上是慢变带限包络；
    - 仅在 K = n_cheb_nodes (≪ N) 个 Chebyshev 粗角度节点上调用张量向量化闭合解（省去 90%+ 的
      复牛顿迭代与复误差函数 erf 调用），再通过重心插值矩阵 W_interp (N, K) 一步还原到全部精细观测角，
      最后在精细角度上乘回精确快变相位 exp(j k ŝ·O_m) 并相干叠加。
    """
    th_arr = np.asarray(theta_deg, dtype=float)
    S_fine, _, _ = spherical_hats(th_arr, phi_deg)              # (N, 3)
    if origin is None:
        origin = np.zeros(3)
    k = expansion.k
    batch = expansion.batch_solver

    u_fine = np.sin(np.deg2rad(th_arr))
    u_min, u_max = float(np.min(u_fine)), float(np.max(u_fine))
    K = min(int(n_cheb_nodes), th_arr.size)
    u_coarse, W_interp = _chebyshev_barycentric_matrix(u_fine, u_min, u_max, K)

    th_coarse = np.rad2deg(np.arcsin(np.clip(u_coarse, -1.0, 1.0)))
    if np.any(th_arr < 0) and not np.any(th_arr > 0):
        th_coarse = -np.abs(th_coarse)
    S_coarse, _, _ = spherical_hats(th_coarse, phi_deg)         # (K, 3)

    # 1) 仅在 K 个 Chebyshev 粗节点上批量求解 M 束高斯波束的慢变散射包络: (M, K, 3)
    P_coarse = batch.evaluate_all_beams(S_coarse)

    # 2) 重心拉格朗日插值到 N 个精细观测角，并乘回各束精确中心相位 exp(j k S_fine · O_m) 求和
    phase_fine = np.exp(1j * k * ((batch.O - origin[None, :]) @ S_fine.T))  # (M, N)
    # 合并插值与跨波束相干求和：先对 M 束與精细相位缩并，或先插值再缩并
    # (N, K) @ (M, K, 3) -> (M, N, 3) -> 与 (M, N) 缩并为 (N, 3)
    E_far = np.einsum('mn,nk,mki->ni', phase_fine, W_interp, P_coarse, optimize=True)
    H_far = np.cross(S_fine, E_far)
    return E_far, H_far, K