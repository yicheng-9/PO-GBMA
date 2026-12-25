"""张量向量化远场 GBMA 与 FPO-GBMA（相位剥离 + Chebyshev 插值加速）核心引擎。

基础升级：
- `BatchChouPathakSolver` 全面切换为带符号主曲率 `(kappa1, kappa2)`，原生支持抛物面、双曲面、
  椭球面、平面折叠镜（kappa = 0）及自由赋形曲面，同时保留 `R1, R2` 兼容属性；
- `compute_fpo_gbma_far_field` 支持 `n_cheb_nodes <= 0` 时按扫描跨度与光斑尺度自适应确定
  Chebyshev 节点数，显式传入正整数时与旧行为完全一致。
"""
from __future__ import annotations
import threading
import time
import numpy as np
from scipy.linalg import qr as _scipy_qr
import scipy.sparse as sp
from scipy.fft import next_fast_len as _fft_next_fast_len
from scipy.special import wofz

from pogbma.core.surface import ParabolicReflector, LocalSurfaceModel, LocalQuadraticSurface
from pogbma.core.ticra_field import spherical_hats
from pogbma.solvers.po.fpo_solver import _chebyshev_barycentric_matrix
from pogbma.solvers.gbma import gb_single as gs
from pogbma.solvers.gbma import gb_farfield as gff
from pogbma.solvers.gbma.vector_expand import (
    hex_disk_points,
    build_beam_pol_basis,
    fit_hex_fft_vector_gb_beams,
    fit_local_vector_gb_beams,
    fit_farfield_vector_gb_beams,
    _eval_pair_basis,
)
from pogbma.solvers.gbma.higher_order import (
    build_higher_order_cache,
    renormalize_quadratic_quartic,
    compute_ho_reflection_batch,
)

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
    """照射脚印统计：等效锥角、脚印半径、边缘最亮处照度。"""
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


def _safe_inv_kappa(kappa: np.ndarray) -> np.ndarray:
    nz = np.abs(kappa) > 1e-15
    return np.where(nz, 1.0 / np.where(nz, kappa, 1.0), np.inf)


def _poly2d_cheb_basis(xy_norm: np.ndarray, deg: int) -> np.ndarray:
    """构造总次数 <= deg 的 2D 第一类 Chebyshev 正交多项式 Vandermonde 矩阵 (M, (deg+1)(deg+2)/2)。"""
    x = xy_norm[:, 0]
    y = xy_norm[:, 1]
    Tx = [np.ones_like(x), x]
    Ty = [np.ones_like(y), y]
    for _ in range(2, deg + 1):
        Tx.append(2.0 * x * Tx[-1] - Tx[-2])
        Ty.append(2.0 * y * Ty[-1] - Ty[-2])
    return np.column_stack([Tx[s - i] * Ty[i] for s in range(deg + 1) for i in range(s + 1)])


def _adaptive_axial_order(alpha: float, eta: float, tol: float = 3e-6, max_order: int = 24) -> int:
    """按 Jacobi-Anger 严格截断界 4 * (alpha/2)^P / P! * eta <= tol 确定轴向相位 Chebyshev 阶数 P_z。"""
    a = abs(float(alpha))
    e = max(float(eta), 0.0)
    if a <= 1e-12 or e <= 0.0:
        return 1
    p_min = 1 if a <= 0.5 else max(2, int(np.ceil(1.36 * a)))
    # 亚太赫兹宽角扫描下 alpha 可超过 20 rad，上界自动随 p_min 扩展防静默截断，同时递推比值免阶乘溢出
    eff_max = max(int(max_order), p_min + 24)
    half_a = 0.5 * a
    bound = 4.0 * e
    for p in range(1, eff_max + 1):
        bound *= half_a / float(p)
        if p >= p_min and bound <= tol:
            return p
    return eff_max


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """轻量三维叉积（消除 np.cross 额外形状检查与临时数组开销）。"""
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=np.result_type(a, b))
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def _edge_terms_flat(phi: np.ndarray, a0, a1, cc, xs, ys, A1, A2, B1, B2, xo, yo):
    """在一维活动边对数组上计算椭圆边缘坐标、相位导数与牛顿残差 (D, dD)。"""
    c, s = np.cos(phi), np.sin(phi)
    Xr = A1 * c + A2 * s
    Yr = B1 * c + B2 * s
    Xrp = -A1 * s + A2 * c
    Yrp = -B1 * s + B2 * c
    x = xo + Xr
    y = yo + Yr
    dx = x - xs
    dy = y - ys
    fx = -2.0 * (a0 * dx + cc * dy)
    fy = -2.0 * (a1 * dy + cc * dx)
    D = Xrp * fx + Yrp * fy
    dfx = -2.0 * (a0 * Xrp + cc * Yrp)
    dfy = -2.0 * (a1 * Yrp + cc * Xrp)
    dD = -Xr * fx - Yr * fy + Xrp * dfx + Yrp * dfy
    return x, y, fx, fy, Xr, Yr, Xrp, Yrp, D, dD


def _edge_D_dD(phi: np.ndarray, a0, a1, cc, X, Y, A1, A2, B1, B2):
    """仅计算牛顿迭代所需的边缘相位一阶/二阶导数 (D, dD)，其中 X = xo - xs, Y = yo - ys。"""
    c, s = np.cos(phi), np.sin(phi)
    Xr = A1 * c + A2 * s
    Yr = B1 * c + B2 * s
    Xrp = -A1 * s + A2 * c
    Yrp = -B1 * s + B2 * c
    dx = X + Xr
    dy = Y + Yr
    fx = -2.0 * (a0 * dx + cc * dy)
    fy = -2.0 * (a1 * dy + cc * dx)
    D = Xrp * fx + Yrp * fy
    dfx = -2.0 * (a0 * Xrp + cc * Yrp)
    dfy = -2.0 * (a1 * Yrp + cc * Xrp)
    dD = -Xr * fx - Yr * fy + Xrp * dfx + Yrp * dfy
    return D, dD


def _edge_D_dD_H(phi: np.ndarray, H1, H2, H3, H4):
    """基于三角恒等式的 4 系数边缘鞍点残差与导数：D(φ) = H3·s + H4·c + ½(H2·sin2φ - H1·cos2φ)。"""
    c = np.cos(phi)
    s = np.sin(phi)
    c2 = c * c - s * s
    s2 = 2.0 * s * c
    D = H3 * s + H4 * c + 0.5 * (H2 * s2 - H1 * c2)
    dD = H3 * c - H4 * s + H2 * c2 + H1 * s2
    return D, dD, c, s


def _cardano_edge_seed(H1, H2, H3, H4):
    """基于三次方程 Cardano 闭式解生成边缘鞍点初值（供强曲率/大偏角回退使用）。"""
    H5 = -0.5 * H1
    deg = (np.abs(H1) + np.abs(H2)) < 1e-12 * (np.abs(H3) + np.abs(H4) + 1.0)
    ok_h3 = np.abs(H3) > 1e-14
    phi_deg = np.where(ok_h3, np.arctan(-H4 / np.where(ok_h3, H3, 1.0 + 0.0j)), 0.0 + 0.0j)

    H2_safe = np.where(np.abs(H2) > 1e-14, H2, 1.0 + 0.0j)
    al1 = (H4 - 2.0 * H1) / H2_safe
    al2 = -2.0 * (H2 + H3) / H2_safe
    al3 = -2.0 * (H4 + H5) / H2_safe
    Q = (3.0 * al2 - al1 ** 2) / 9.0
    R_cb = (9.0 * al1 * al2 - 27.0 * al3 - 2.0 * al1 ** 3) / 54.0
    Sst = gs.cbrt_complex(R_cb + np.sqrt(Q ** 3 + R_cb ** 2))
    Sst_safe = np.where(np.abs(Sst) > 1e-30, Sst, 1.0 + 0.0j)
    Tst = np.where(np.abs(Sst) > 1e-30, -Q / Sst_safe, 0.0 + 0.0j)
    st_sum = Sst + Tst
    st_im = (0.5j * np.sqrt(3.0)) * (Sst - Tst)
    al1_3 = al1 / 3.0
    z1 = st_sum - al1_3
    z_mid = -0.5 * st_sum - al1_3
    z2 = z_mid + st_im
    z3 = z_mid - st_im
    r1 = z1.real * z1.real + z1.imag * z1.imag
    r2 = z2.real * z2.real + z2.imag * z2.imag
    r3 = z3.real * z3.real + z3.imag * z3.imag
    use2 = r2 < r1
    z_init = np.where(use2, z2, z1)
    r_best = np.where(use2, r2, r1)
    z_init = np.where(r3 < r_best, z3, z_init)
    phi = np.where(deg, phi_deg, np.arcsin(np.asarray(z_init, dtype=complex)))
    return np.where(np.isfinite(phi), phi, 0.0 + 0.0j)


def _newton_edge_saddle_loop(phi, H1, H2, H3, H4, newton_iters: int = 12, tol: float = 1e-12):
    """在 4 系数三角傅里叶形式上执行活动掩码阻尼复牛顿迭代。"""
    act = None
    H1_a, H2_a, H3_a, H4_a = H1, H2, H3, H4
    phi_a = phi

    with np.errstate(all="ignore"):
        D_val, dD, c_a, s_a = _edge_D_dD_H(phi_a, H1_a, H2_a, H3_a, H4_a)
        c_out, s_out, dD_out, D_out = c_a, s_a, dD, D_val
        for _ in range(newton_iters):
            Dabs = np.abs(D_val)
            still = (Dabs >= tol) & np.isfinite(Dabs) & np.isfinite(dD) & (np.abs(dD) > 1e-300)
            n_still = int(np.sum(still))
            if n_still == 0:
                break
            if n_still < int(0.70 * phi_a.size):
                if act is None:
                    act = np.where(still)[0].astype(np.int32)
                    c_out = c_out.copy()
                    s_out = s_out.copy()
                    dD_out = dD_out.copy()
                    D_out = D_out.copy()
                else:
                    act = act[still]
                phi_a = phi_a[still]
                H1_a, H2_a, H3_a, H4_a = H1_a[still], H2_a[still], H3_a[still], H4_a[still]
                D_val, dD, Dabs = D_val[still], dD[still], Dabs[still]
                still_mask = None
            elif n_still < phi_a.size:
                still_mask = still
            else:
                still_mask = None

            step = D_val / dD
            mag = np.abs(step)
            step = step * np.where(mag > 0.3, 0.3 / np.maximum(mag, 1e-300), 1.0)
            if still_mask is not None:
                step = np.where(still_mask, step, 0.0)
            trial = phi_a - step
            Dt, dDt, ct, st = _edge_D_dD_H(trial, H1_a, H2_a, H3_a, H4_a)
            accept = np.isfinite(Dt) & ((np.abs(Dt) < Dabs) | (step == 0.0))
            if np.all(accept):
                phi_a = trial
                D_val, dD, c_a, s_a = Dt, dDt, ct, st
            else:
                phi_a = np.where(accept, trial, phi_a - 0.5 * step)
                D_val = Dt.copy()
                dD = dDt.copy()
                c_a = ct.copy()
                s_a = st.copy()
                rej = ~accept
                D_r, dD_r, c_r, s_r = _edge_D_dD_H(
                    phi_a[rej], H1_a[rej], H2_a[rej], H3_a[rej], H4_a[rej],
                )
                D_val[rej] = D_r
                dD[rej] = dD_r
                c_a[rej] = c_r
                s_a[rej] = s_r
            if act is None:
                phi = phi_a
                c_out, s_out, dD_out, D_out = c_a, s_a, dD, D_val
            else:
                phi[act] = phi_a
                c_out[act] = c_a
                s_out[act] = s_a
                dD_out[act] = dD
                D_out[act] = D_val
    return phi, c_out, s_out, dD_out, D_out


def _solve_edge_saddle_active(
    a0, a1, cc, xs, ys, A1, A2, B1, B2, xo, yo,
    newton_iters: int = 12, tol: float = 1e-12,
    return_trig: bool = False,
):
    """近缘零 Cardano 切线初值 + 4 系数三角傅里叶活动掩码阻尼复牛顿迭代求解边缘鞍点 phi1se。

    由于边缘局部坐标已将 φ=0 对齐至波束中心 O_m 的最近口径边缘点，对大/中等电尺寸口径恒有
    |φ_1se| ~ O(w/a) << 1，先以一阶线性切线初值 φ^(0) = -(H4 - H1/2)/(H3 + H2) 启动牛顿迭代
    （典型仅需 2 步即达 1e-13 机器精度，省去 100% 复三次方程 Cardano 求根开销）；对极少数
    大偏角/强曲率对（|φ^(0)| >= 0.35 或残差未达标）自动回退至精确 Cardano 闭式初值。
    """
    X, Y = xo - xs, yo - ys
    H1 = 4.0 * (a0 * A1 * A2 + a1 * B1 * B2 + cc * (A2 * B1 + B2 * A1))
    H2 = 2.0 * (a0 * (A1 ** 2 - A2 ** 2) + a1 * (B1 ** 2 - B2 ** 2)
                + 2.0 * cc * (A1 * B1 - A2 * B2))
    H3 = 2.0 * (a0 * A1 * X + a1 * B1 * Y + cc * (A1 * Y + B1 * X))
    H4 = -2.0 * (a0 * A2 * X + a1 * B2 * Y + cc * (A2 * Y + B2 * X))

    with np.errstate(all="ignore"):
        d0 = H4 - 0.5 * H1
        dp0 = H3 + H2
        ok_dp = np.abs(dp0) > 1e-14
        phi_lin = np.where(ok_dp, -d0 / np.where(ok_dp, dp0, 1.0 + 0.0j), np.nan)
        use_lin = np.isfinite(phi_lin) & (np.abs(phi_lin) < 0.35)

    if np.all(use_lin):
        phi = phi_lin
    else:
        phi = np.empty_like(H1, dtype=np.complex128)
        phi[use_lin] = phi_lin[use_lin]
        need_c = ~use_lin
        phi[need_c] = _cardano_edge_seed(H1[need_c], H2[need_c], H3[need_c], H4[need_c])

    phi, c_out, s_out, dD_out, D_out = _newton_edge_saddle_loop(
        phi, H1, H2, H3, H4, newton_iters=newton_iters, tol=tol,
    )

    # 安全护栏：若极少数由线性切线初值启动的对未充分收敛或跳支，自动切回精确 Cardano 初值重解
    if np.any(use_lin):
        retry = use_lin & (
            (~np.isfinite(phi))
            | (~np.isfinite(D_out))
            | (np.abs(D_out) >= max(1e-9, 1e3 * tol))
            | (np.abs(np.imag(phi)) > 3.0)
            | (np.abs(np.real(phi)) > _PI)
        )
        if np.any(retry):
            r_idx = np.where(retry)[0]
            phi_c = _cardano_edge_seed(H1[r_idx], H2[r_idx], H3[r_idx], H4[r_idx])
            phi_r, c_r, s_r, dD_r, _ = _newton_edge_saddle_loop(
                phi_c, H1[r_idx], H2[r_idx], H3[r_idx], H4[r_idx],
                newton_iters=newton_iters, tol=tol,
            )
            phi[r_idx] = phi_r
            c_out = c_out.copy()
            s_out = s_out.copy()
            dD_out = dD_out.copy()
            c_out[r_idx] = c_r
            s_out[r_idx] = s_r
            dD_out[r_idx] = dD_r

    bad = ~np.isfinite(phi) | (np.abs(np.imag(phi)) > 3.0) | (np.abs(np.real(phi)) > _PI)
    if np.any(bad):
        phi = np.where(bad, 0.0 + 0.0j, phi)
        if return_trig:
            c_out = np.where(bad, 1.0 + 0.0j, c_out)
            s_out = np.where(bad, 0.0 + 0.0j, s_out)
            dD_out = np.where(bad, H3 + H2, dD_out)
    if return_trig:
        return phi, c_out, s_out, dD_out
    return phi


class GBBeamEntry:
    """单束高斯波束的反射点、局部曲面模型与散射求解器封装。"""
    __slots__ = ("O", "d_m", "dir", "lm", "beam", "solver", "coef", "inside")

    def __init__(self, O: np.ndarray, d_m: float, direction: np.ndarray,
                 lm: LocalQuadraticSurface, beam: gs.GaussianBeam,
                 coef: complex, inside: bool):
        self.O = O
        self.d_m = d_m
        self.dir = direction
        self.lm = lm
        self.beam = beam
        self.solver = gs.ChouPathakSingle(lm, beam)
        self.coef = complex(coef)
        self.inside = bool(inside)


class BatchChouPathakSolver:
    """将全部 M 束高斯波束打包在维度 (M, K) 上并行求解，消除逐束 Python 循环。"""

    def __init__(self, beams: list[GBBeamEntry], k: float,
                 taylor_sa_thresh: float = 1e-2, pole_cancel_eps: float = 1e-3):
        self.M = len(beams)
        self.k = float(k)
        self.taylor_sa_thresh = float(taylor_sa_thresh)
        self.pole_cancel_eps = float(pole_cancel_eps)

        self.O = np.stack([b.O for b in beams], axis=0)                               # (M, 3)
        self.Rl = np.stack([np.stack([b.lm.xhat, b.lm.yhat, b.lm.zhat])
                            for b in beams], axis=0)                                  # (M, 3, 3)
        k1_list, k2_list = zip(*[gs._extract_kappas(b.lm) for b in beams]) if beams else ([], [])
        self.kappa1 = np.array(k1_list, dtype=float)[:, None]                         # (M, 1)
        self.kappa2 = np.array(k2_list, dtype=float)[:, None]                         # (M, 1)
        self.R1 = _safe_inv_kappa(self.kappa1)
        self.R2 = _safe_inv_kappa(self.kappa2)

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
        self.has_astigmatic = bool(any(getattr(b.beam, "has_astigmatic", False) for b in beams))
        if self.has_astigmatic and beams:
            Q_all = np.stack([b.beam.Q0_mat for b in beams], axis=0)                  # (M, 2, 2)
            M_all = np.stack([b.beam.M0_mat for b in beams], axis=0)
            self.Q11 = Q_all[:, 0, 0:1]
            self.Q12 = Q_all[:, 0, 1:2]
            self.Q22 = Q_all[:, 1, 1:2]
            self.M11 = M_all[:, 0, 0:1]
            self.M12 = M_all[:, 0, 1:2]
            self.M22 = M_all[:, 1, 1:2]
            self.lam1 = np.array([b.beam.lam1 for b in beams], dtype=complex)[:, None]
            self.lam2 = np.array([b.beam.lam2 for b in beams], dtype=complex)[:, None]
            self.Q0 = self.Q11
        else:
            self.Q0 = 1.0 / (self.L + 1j * self.b)                                    # (M, 1)
            self.Q11 = self.Q0
            self.Q12 = np.zeros_like(self.Q0)
            self.Q22 = self.Q0
            self.M11 = self.L + 1j * self.b
            self.M12 = np.zeros_like(self.Q0)
            self.M22 = self.M11
            self.lam1 = self.M11
            self.lam2 = self.M11
        self.C = np.stack([b.beam.C for b in beams], axis=0)                          # (M, 3, 3)
        self.xi_dir = np.stack([b.beam.xi_dir for b in beams], axis=0)[:, None, :]    # (M, 1, 3)
        self.yi_dir = np.stack([b.beam.yi_dir for b in beams], axis=0)[:, None, :]    # (M, 1, 3)
        self.zi_dir = np.stack([b.beam.zi_dir for b in beams], axis=0)[:, None, :]    # (M, 1, 3)
        self.H0_scalar = np.array([b.beam.H0_scalar for b in beams], dtype=complex)[:, None]
        self.H0_x = self.H0_scalar
        self.H0_y = np.array([getattr(b.beam, "H0_y", 0.0 + 0.0j) for b in beams], dtype=complex)[:, None]
        self.has_dual_pol = bool(np.any(self.H0_y != 0.0))
        self.inc_long = bool(beams[0].beam.include_longitudinal) if beams else True
        if self.has_astigmatic and beams:
            I11 = -np.imag(self.Q11[:, 0])
            I22 = -np.imag(self.Q22[:, 0])
            I12 = -np.imag(self.Q12[:, 0])
            mu_min = np.maximum(0.5 * ((I11 + I22) - np.hypot(I11 - I22, 2.0 * I12)), 1e-30)
            self.w_beam = np.sqrt(2.0 / (self.k * mu_min))
        else:
            b_flat = np.maximum(self.b[:, 0], 1e-30)
            self.w_beam = np.sqrt(2.0 * (self.L[:, 0] ** 2 + b_flat ** 2) / (self.k * b_flat))
        self.last_n_edge = self.M
        self.last_edge_pair_ratio = 1.0
        self._init_fbar_cache()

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
        H0_y_arr: np.ndarray | None = None,
        Q0_mat_arr: np.ndarray | None = None,
        include_longitudinal: bool = True,
        taylor_sa_thresh: float = 1e-2,
        pole_cancel_eps: float = 1e-3,
        higher_order: bool = False,
        ho_amp_lap: bool | None = None,
        ho_beam_model: str = "helmholtz",
        z3_s: np.ndarray | None = None,
        z4_s: np.ndarray | None = None,
    ) -> "BatchChouPathakSolver":
        """全向量化构造抛物面 BatchChouPathakSolver（支持双极化 H0_arr / H0_y_arr），跳过逐束 Python 对象实例化。"""
        self = cls.__new__(cls)
        O = np.asarray(O, dtype=float)
        d_glob = np.asarray(d_glob, dtype=float)
        e_h_glob = np.asarray(e_h_glob, dtype=float)
        L_arr = np.asarray(L_arr, dtype=float)
        b_arr = np.asarray(b_arr, dtype=float)
        H0_arr = np.asarray(H0_arr, dtype=np.complex128)
        H0_y_arr = (
            np.zeros(O.shape[0], dtype=np.complex128)
            if H0_y_arr is None
            else np.asarray(H0_y_arr, dtype=np.complex128)
        )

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

        r0 = np.hypot(O[:, 0], O[:, 1])
        px = O[:, 0] / (2.0 * F)
        py = O[:, 1] / (2.0 * F)
        nrm = np.stack([-px, -py, np.ones(M, dtype=float)], axis=-1)
        zhat = nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)

        rx = np.where(r0 > 1e-12, O[:, 0] / np.maximum(r0, 1e-12), 1.0)
        ry = np.where(r0 > 1e-12, O[:, 1] / np.maximum(r0, 1e-12), 0.0)
        rhat = np.stack([rx, ry, np.zeros(M, dtype=float)], axis=-1)
        m_vec = rhat - np.einsum("ij,ij->i", rhat, zhat)[:, None] * zhat
        m_norm = np.linalg.norm(m_vec, axis=-1, keepdims=True)
        fallback = np.stack([1.0 - zhat[:, 0] ** 2, -zhat[:, 0] * zhat[:, 1], -zhat[:, 0] * zhat[:, 2]], axis=-1)
        m_vec = np.where(m_norm < 1e-12, fallback, m_vec)
        xhat = m_vec / np.linalg.norm(m_vec, axis=-1, keepdims=True)
        yhat = np.cross(zhat, xhat)
        self.Rl = np.stack([xhat, yhat, zhat], axis=1)

        p = r0 / (2.0 * F)
        q = 1.0 / np.sqrt(1.0 + p * p)
        self.kappa1 = (-(q ** 3) / (2.0 * F))[:, None]
        self.kappa2 = (-q / (2.0 * F))[:, None]
        self.R1 = _safe_inv_kappa(self.kappa1)
        self.R2 = _safe_inv_kappa(self.kappa2)

        A_proj = self.Rl[:, :2, :]
        B_proj_T = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [ox / (2.0 * F), oy / (2.0 * F)],
        ], dtype=float)
        d0 = np.stack([
            ox - O[:, 0],
            oy - O[:, 1],
            (ox * ox + oy * oy + a * a) / (4.0 * F) - O[:, 2],
        ], axis=-1)
        center = np.einsum("mij,mj->mi", A_proj, d0)
        Mmat = a * np.einsum("mij,jk->mik", A_proj, B_proj_T)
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

        uv0 = np.einsum("mij,mj->mi", Minv, -center)
        rho0 = np.hypot(uv0[:, 0], uv0[:, 1])
        phi0 = np.where(rho0 > 1e-12, np.arctan2(uv0[:, 1], uv0[:, 0]), 0.0)
        cs, sn = np.cos(phi0), np.sin(phi0)
        self.rho0 = rho0
        self.A1 = (Mmat[:, 0, 0] * cs + Mmat[:, 0, 1] * sn)[:, None]
        self.B1 = (Mmat[:, 1, 0] * cs + Mmat[:, 1, 1] * sn)[:, None]
        self.A2 = (-Mmat[:, 0, 0] * sn + Mmat[:, 0, 1] * cs)[:, None]
        self.B2 = (-Mmat[:, 1, 0] * sn + Mmat[:, 1, 1] * cs)[:, None]

        z_loc = np.einsum("mij,mj->mi", self.Rl, d_glob)
        zi_dir = z_loc / np.linalg.norm(z_loc, axis=-1, keepdims=True)
        x_loc = np.einsum("mij,mj->mi", self.Rl, e_h_glob)
        x_loc = x_loc - np.einsum("ij,ij->i", x_loc, zi_dir)[:, None] * zi_dir
        xi_dir = x_loc / np.linalg.norm(x_loc, axis=-1, keepdims=True)
        yi_dir = np.cross(zi_dir, xi_dir)

        self.L = L_arr[:, None]
        self.b = b_arr[:, None]
        if Q0_mat_arr is not None:
            Q_all = np.asarray(Q0_mat_arr, dtype=np.complex128)
            Q_all = 0.5 * (Q_all + np.swapaxes(Q_all, -1, -2))
            self.has_astigmatic = True
            self.Q11 = Q_all[:, 0, 0:1]
            self.Q12 = Q_all[:, 0, 1:2]
            self.Q22 = Q_all[:, 1, 1:2]
            self.Q0 = self.Q11
            det_q = self.Q11 * self.Q22 - self.Q12 * self.Q12
            self.M11 = self.Q22 / det_q
            self.M12 = -self.Q12 / det_q
            self.M22 = self.Q11 / det_q
            self.lam1, self.lam2 = gs._eigvals_sym2x2(self.M11, self.M12, self.M22)
        else:
            self.has_astigmatic = False
            self.Q0 = 1.0 / (self.L + 1j * self.b)
            self.Q11 = self.Q0
            self.Q12 = np.zeros_like(self.Q0)
            self.Q22 = self.Q0
            self.M11 = self.L + 1j * self.b
            self.M12 = np.zeros_like(self.Q0)
            self.M22 = self.M11
            self.lam1 = self.M11
            self.lam2 = self.M11
        self.C = np.stack([xi_dir, yi_dir, zi_dir], axis=1)
        self.xi_dir = xi_dir[:, None, :]
        self.yi_dir = yi_dir[:, None, :]
        self.zi_dir = zi_dir[:, None, :]
        self.H0_scalar = H0_arr[:, None]
        self.H0_x = self.H0_scalar
        self.H0_y = H0_y_arr[:, None]
        self.has_dual_pol = bool(np.any(self.H0_y != 0.0))
        self.inc_long = bool(include_longitudinal)
        if self.has_astigmatic:
            I11 = -np.imag(self.Q11[:, 0])
            I22 = -np.imag(self.Q22[:, 0])
            I12 = -np.imag(self.Q12[:, 0])
            mu_min = np.maximum(0.5 * ((I11 + I22) - np.hypot(I11 - I22, 2.0 * I12)), 1e-30)
            self.w_beam = np.sqrt(2.0 / (self.k * mu_min))
        else:
            b_flat = np.maximum(b_arr, 1e-30)
            self.w_beam = np.sqrt(2.0 * (L_arr ** 2 + b_flat ** 2) / (self.k * b_flat))
        self.last_n_edge = M
        self.last_edge_pair_ratio = 1.0
        self._parabolic_F = F
        self._init_fbar_cache()
        if higher_order:
            self.enable_higher_order(
                z3_s=z3_s, z4_s=z4_s, include_amp_lap=ho_amp_lap, beam_model=ho_beam_model,
            )
        return self

    @classmethod
    def from_general_surface_arrays(
        cls,
        surface,
        O: np.ndarray,
        d_glob: np.ndarray,
        e_h_glob: np.ndarray,
        L_arr: np.ndarray,
        b_arr: np.ndarray,
        H0_arr: np.ndarray,
        k: float,
        H0_y_arr: np.ndarray | None = None,
        Q0_mat_arr: np.ndarray | None = None,
        include_longitudinal: bool = True,
        taylor_sa_thresh: float = 1e-2,
        pole_cancel_eps: float = 1e-3,
        higher_order: bool = False,
        ho_amp_lap: bool | None = None,
        ho_beam_model: str = "helmholtz",
        z3_s: np.ndarray | None = None,
        z4_s: np.ndarray | None = None,
    ) -> "BatchChouPathakSolver":
        """全向量化通用光滑曲面 BatchChouPathakSolver（支持赋形面、双曲面、椭球面、平面镜与任意 3D 位姿）。

        通过 `surface.local_models_batch(O)` 一次性完成 M 个反射点的 Weingarten 形状算子特征分解
        与边缘投影椭圆计算，跳过逐束 Python 对象实例化，毫秒级构建任意赋形/多级反射面求解器。
        """
        self = cls.__new__(cls)
        O = np.atleast_2d(np.asarray(O, dtype=float))
        d_glob = np.atleast_2d(np.asarray(d_glob, dtype=float))
        e_h_glob = np.atleast_2d(np.asarray(e_h_glob, dtype=float))
        L_arr = np.asarray(L_arr, dtype=float)
        b_arr = np.asarray(b_arr, dtype=float)
        H0_arr = np.asarray(H0_arr, dtype=np.complex128)
        H0_y_arr = (
            np.zeros(O.shape[0], dtype=np.complex128)
            if H0_y_arr is None
            else np.asarray(H0_y_arr, dtype=np.complex128)
        )

        M = O.shape[0]
        self.M = M
        self.k = float(k)
        self.taylor_sa_thresh = float(taylor_sa_thresh)
        self.pole_cancel_eps = float(pole_cancel_eps)
        self.O = O

        loc = surface.local_models_batch(O)
        self.Rl = loc["Rl"]
        self.kappa1 = loc["kappa1"][:, None]
        self.kappa2 = loc["kappa2"][:, None]
        self.R1 = _safe_inv_kappa(self.kappa1)
        self.R2 = _safe_inv_kappa(self.kappa2)

        self.xo = loc["xo"][:, None]
        self.yo = loc["yo"][:, None]
        self.Mmat = loc["Mmat"]
        self.Minv = loc["Minv"]
        self.jac = loc["jac"][:, None]
        self.a_rim = loc["a_rim"]
        self.rho0 = loc["rho0"]
        self.A1 = loc["A1"][:, None]
        self.B1 = loc["B1"][:, None]
        self.A2 = loc["A2"][:, None]
        self.B2 = loc["B2"][:, None]

        z_loc = np.einsum("mij,mj->mi", self.Rl, d_glob)
        zi_dir = z_loc / np.maximum(np.linalg.norm(z_loc, axis=-1, keepdims=True), 1e-30)
        x_loc = np.einsum("mij,mj->mi", self.Rl, e_h_glob)
        x_loc = x_loc - np.einsum("ij,ij->i", x_loc, zi_dir)[:, None] * zi_dir
        xi_dir = x_loc / np.maximum(np.linalg.norm(x_loc, axis=-1, keepdims=True), 1e-30)
        yi_dir = np.cross(zi_dir, xi_dir)

        self.L = L_arr[:, None]
        self.b = b_arr[:, None]
        if Q0_mat_arr is not None:
            Q_all = np.asarray(Q0_mat_arr, dtype=np.complex128)
            Q_all = 0.5 * (Q_all + np.swapaxes(Q_all, -1, -2))
            self.has_astigmatic = True
            self.Q11 = Q_all[:, 0, 0:1]
            self.Q12 = Q_all[:, 0, 1:2]
            self.Q22 = Q_all[:, 1, 1:2]
            self.Q0 = self.Q11
            det_q = self.Q11 * self.Q22 - self.Q12 * self.Q12
            self.M11 = self.Q22 / det_q
            self.M12 = -self.Q12 / det_q
            self.M22 = self.Q11 / det_q
            self.lam1, self.lam2 = gs._eigvals_sym2x2(self.M11, self.M12, self.M22)
        else:
            self.has_astigmatic = False
            self.Q0 = 1.0 / (self.L + 1j * self.b)
            self.Q11 = self.Q0
            self.Q12 = np.zeros_like(self.Q0)
            self.Q22 = self.Q0
            self.M11 = self.L + 1j * self.b
            self.M12 = np.zeros_like(self.Q0)
            self.M22 = self.M11
            self.lam1 = self.M11
            self.lam2 = self.M11

        self.C = np.stack([xi_dir, yi_dir, zi_dir], axis=1)
        self.xi_dir = xi_dir[:, None, :]
        self.yi_dir = yi_dir[:, None, :]
        self.zi_dir = zi_dir[:, None, :]
        self.H0_scalar = H0_arr[:, None]
        self.H0_x = self.H0_scalar
        self.H0_y = H0_y_arr[:, None]
        self.has_dual_pol = bool(np.any(self.H0_y != 0.0))
        self.inc_long = bool(include_longitudinal)
        if self.has_astigmatic:
            I11 = -np.imag(self.Q11[:, 0])
            I22 = -np.imag(self.Q22[:, 0])
            I12 = -np.imag(self.Q12[:, 0])
            mu_min = np.maximum(0.5 * ((I11 + I22) - np.hypot(I11 - I22, 2.0 * I12)), 1e-30)
            self.w_beam = np.sqrt(2.0 / (self.k * mu_min))
        else:
            b_flat = np.maximum(b_arr, 1e-30)
            self.w_beam = np.sqrt(2.0 * (L_arr ** 2 + b_flat ** 2) / (self.k * b_flat))
        self.last_n_edge = M
        self.last_edge_pair_ratio = 1.0
        self._init_fbar_cache()
        if higher_order:
            self.enable_higher_order(
                surface=surface, z3_s=z3_s, z4_s=z4_s, include_amp_lap=ho_amp_lap, beam_model=ho_beam_model,
            )
        return self

    def _init_fbar_cache(self) -> None:
        """预计算固定波束常数（横向磁场 H_t、L+jb 与二次相位系数），消除每次切面求值的重复计算。"""
        self._Lb = self.L + 1j * self.b
        Ht = self.H0_x * self.xi_dir[:, 0, :] + self.H0_y * self.yi_dir[:, 0, :]
        self._Ht0 = Ht[:, 0:1]
        self._Ht1 = Ht[:, 1:2]
        self._Ht2 = Ht[:, 2:3]
        self._zi0 = self.zi_dir[:, 0, 0:1]
        self._zi1 = self.zi_dir[:, 0, 1:2]
        self._zi2 = self.zi_dir[:, 0, 2:3]
        self._fbar_scale = 1j * (self.k ** 2) / (2.0 * _PI)
        c11, c12 = self.C[:, 0, 0:1], self.C[:, 0, 1:2]
        c21, c22 = self.C[:, 1, 0:1], self.C[:, 1, 1:2]
        self._c31 = np.ascontiguousarray(self.C[:, 2, 0:1])
        self._c32 = np.ascontiguousarray(self.C[:, 2, 1:2])
        self._c33 = np.ascontiguousarray(self.C[:, 2, 2:3])
        self._half_k1 = 0.5 * self.kappa1
        self._half_k2 = 0.5 * self.kappa2
        if self.has_astigmatic:
            q_xx = c11 * c11 * self.Q11 + 2.0 * c11 * c21 * self.Q12 + c21 * c21 * self.Q22
            q_yy = c12 * c12 * self.Q11 + 2.0 * c12 * c22 * self.Q12 + c22 * c22 * self.Q22
            q_xy = c11 * c12 * self.Q11 + (c11 * c22 + c12 * c21) * self.Q12 + c21 * c22 * self.Q22
        else:
            q_xx = (c11 * c11 + c21 * c21) * self.Q0
            q_yy = (c12 * c12 + c22 * c22) * self.Q0
            q_xy = (c11 * c12 + c21 * c22) * self.Q0
        self._qxx_half = np.ascontiguousarray(0.5 * q_xx)
        self._qyy_half = np.ascontiguousarray(0.5 * q_yy)
        self._cc_0 = np.ascontiguousarray(0.5 * q_xy)
        self.last_n_interior = 0
        self.last_k_int = 0
        self.last_n_stokes = 0
        self.last_int_lowrank = False
        self.last_int_rank = 0
        self._int_poly_cache: dict = {}
        self._tls = threading.local()
        self.higher_order = False
        self.ho_amp_lap = False
        self.ho_beam_model = "helmholtz"
        self._ho_cache = None

    def enable_higher_order(
        self,
        surface=None,
        z3_s: np.ndarray | None = None,
        z4_s: np.ndarray | None = None,
        include_amp_lap: bool | None = None,
        beam_model: str = "helmholtz",
    ) -> "BatchChouPathakSolver":
        """启用统一高阶解析修正（HO-CP97：局部 3/4 阶曲面 + 波前演化 + 非微扰 Faddeeva 四次重整化 + 3 阶鞍点/Wick 矩）。

        beam_model:
        - `'helmholtz'`（默认）：真实非旁轴 Helmholtz/CSP 波前模型（含 +1/8*(xi^T Q0 xi)*(xi^T Q0^2 xi) 与 -z3 垂距项，
          默认 `include_amp_lap=False`，在聚焦抛物面上 3/4 阶精确抵消至 1e-16，面向所有实际反射面与赋形面分析）；
        - `'paraxial'`：Chou & Pathak (1997) 严格纯旁轴高斯波束模型（默认 `include_amp_lap=True`，用于纯旁轴单束 PO 精确对标）。
        """
        if z3_s is None or z4_s is None:
            if surface is not None:
                z3_s, z4_s = surface.local_cubic_quartic_batch(self.O, self.Rl)
            elif hasattr(self, "_parabolic_F"):
                par = ParabolicReflector(self._parabolic_F, 2.0 * float(np.max(self.a_rim)))
                z3_s, z4_s = par.local_cubic_quartic_batch(self.O, self.Rl)
        model = str(beam_model).strip().lower()
        self._ho_cache = build_higher_order_cache(
            self.C, self.kappa1, self.kappa2, self.Q11, self.Q12, self.Q22,
            z3_s=z3_s, z4_s=z4_s, beam_model=model,
        )
        self.higher_order = True
        self.ho_beam_model = model
        self.ho_amp_lap = (model == "paraxial") if include_amp_lap is None else bool(include_amp_lap)
        return self

    def disable_higher_order(self) -> "BatchChouPathakSolver":
        """切换回原版 Chou-Pathak (1997) 零阶闭式解（不清除缓存，便于快速对照）。"""
        self.higher_order = False
        return self

    def _fbar_batch(self, x: np.ndarray, y: np.ndarray, Sl: np.ndarray,
                    idx: np.ndarray | None = None,
                    scale_factor: np.ndarray | None = None,
                    pol_mode: str = "actual") -> np.ndarray:
        """批量计算 (M_sub, K, 3) 局部被积函数幅度 F_bar(x, y)（分量级无临时 3D 数组优化，原生支持双极化与像散）。"""
        if idx is None:
            k1, k2, C, Lb = self.kappa1, self.kappa2, self.C, self._Lb
            zi0, zi1, zi2 = self._zi0, self._zi1, self._zi2
            if pol_mode == "actual":
                H0_x, H0_y = self.H0_x, self.H0_y
                Ht0, Ht1, Ht2 = self._Ht0, self._Ht1, self._Ht2
                dual_active = self.has_dual_pol
            elif pol_mode == "unit_x":
                H0_x, H0_y = 1.0, 0.0
                Ht0, Ht1, Ht2 = self.xi_dir[:, 0, 0:1], self.xi_dir[:, 0, 1:2], self.xi_dir[:, 0, 2:3]
                dual_active = False
            else:
                H0_x, H0_y = 0.0, 1.0
                Ht0, Ht1, Ht2 = self.yi_dir[:, 0, 0:1], self.yi_dir[:, 0, 1:2], self.yi_dir[:, 0, 2:3]
                dual_active = True
        else:
            k1, k2, C, Lb = self.kappa1[idx], self.kappa2[idx], self.C[idx], self._Lb[idx]
            zi0, zi1, zi2 = self._zi0[idx], self._zi1[idx], self._zi2[idx]
            if pol_mode == "actual":
                H0_x, H0_y = self.H0_x[idx], self.H0_y[idx]
                Ht0, Ht1, Ht2 = self._Ht0[idx], self._Ht1[idx], self._Ht2[idx]
                dual_active = self.has_dual_pol
            elif pol_mode == "unit_x":
                H0_x, H0_y = 1.0, 0.0
                xi_s = self.xi_dir[idx, 0, :]
                Ht0, Ht1, Ht2 = xi_s[:, 0:1], xi_s[:, 1:2], xi_s[:, 2:3]
                dual_active = False
            else:
                H0_x, H0_y = 0.0, 1.0
                yi_s = self.yi_dir[idx, 0, :]
                Ht0, Ht1, Ht2 = yi_s[:, 0:1], yi_s[:, 1:2], yi_s[:, 2:3]
                dual_active = True

        k1x = k1 * x
        k2y = k2 * y
        zp = -0.5 * (k1x * x + k2y * y)
        xi = C[:, 0, 0:1] * x + C[:, 0, 1:2] * y + C[:, 0, 2:3] * zp
        yi = C[:, 1, 0:1] * x + C[:, 1, 1:2] * y + C[:, 1, 2:3] * zp
        zi = C[:, 2, 0:1] * x + C[:, 2, 1:2] * y + C[:, 2, 2:3] * zp

        if self.has_astigmatic:
            if idx is None:
                m11, m12, m22 = self.M11, self.M12, self.M22
                l1, l2 = self.lam1, self.lam2
                xi_dir, yi_dir = self.xi_dir, self.yi_dir
            else:
                m11, m12, m22 = self.M11[idx], self.M12[idx], self.M22[idx]
                l1, l2 = self.lam1[idx], self.lam2[idx]
                xi_dir, yi_dir = self.xi_dir[idx], self.yi_dir[idx]
            det_m = (m11 + zi) * (m22 + zi) - m12 * m12
            q11 = (m22 + zi) / det_m
            q22 = (m11 + zi) / det_m
            q12 = -m12 / det_m
            amp = (np.sqrt(l1) / np.sqrt(l1 + zi)) * (np.sqrt(l2) / np.sqrt(l2 + zi))
            hx = amp * H0_x
            hy = amp * H0_y
            Hm0 = hx * xi_dir[:, 0, 0:1] + hy * yi_dir[:, 0, 0:1]
            Hm1 = hx * xi_dir[:, 0, 1:2] + hy * yi_dir[:, 0, 1:2]
            Hm2 = hx * xi_dir[:, 0, 2:3] + hy * yi_dir[:, 0, 2:3]
            if self.inc_long:
                hz = -((q11 * xi + q12 * yi) * hx + (q12 * xi + q22 * yi) * hy)
                Hm0 = Hm0 + hz * zi0
                Hm1 = Hm1 + hz * zi1
                Hm2 = Hm2 + hz * zi2
        else:
            Qz = 1.0 / (Lb + zi)
            amp = Lb * Qz
            if self.inc_long:
                if pol_mode == "unit_x":
                    h_dot_r = xi
                elif pol_mode == "unit_y":
                    h_dot_r = yi
                else:
                    h_dot_r = (H0_x * xi + H0_y * yi) if dual_active else (H0_x * xi)
                q_hr = -(amp * Qz) * h_dot_r
                Hm0 = amp * Ht0 + q_hr * zi0
                Hm1 = amp * Ht1 + q_hr * zi1
                Hm2 = amp * Ht2 + q_hr * zi2
            else:
                Hm0 = amp * Ht0
                Hm1 = amp * Ht1
                Hm2 = amp * Ht2

        # nvl = [k1x, k2y, 1] -> J = nvl × Hm 零 np.stack 展开
        J0 = k2y * Hm2 - Hm1
        J1 = Hm0 - k1x * Hm2
        J2 = k1x * Hm1 - k2y * Hm0

        Sx, Sy, Sz = Sl[..., 0], Sl[..., 1], Sl[..., 2]
        sdj = Sx * J0 + Sy * J1 + Sz * J2
        fac = self._fbar_scale if scale_factor is None else (self._fbar_scale * scale_factor)
        out = np.empty(x.shape + (3,), dtype=np.complex128)
        out[..., 0] = fac * (sdj * Sx - J0)
        out[..., 1] = fac * (sdj * Sy - J1)
        out[..., 2] = fac * (sdj * Sz - J2)
        return out

    def _fbar_flat(self, x: np.ndarray, y: np.ndarray, Sl_p: np.ndarray,
                   m_idx: np.ndarray,
                   scale_factor: np.ndarray | None = None,
                   pol_mode: str | None = None) -> np.ndarray:
        """仅在 P 个活动对 (m_idx) 上计算远场局部被积函数幅度 F_bar(x, y)（分量级零 3D 临时数组优化）。"""
        pm = getattr(self._tls, "pol_mode_override", "actual") if pol_mode is None else pol_mode
        k1 = self.kappa1[m_idx, 0]
        k2 = self.kappa2[m_idx, 0]
        C_p = self.C[m_idx]
        Lb_p = self._Lb[m_idx, 0]
        zi0 = self._zi0[m_idx, 0]
        zi1 = self._zi1[m_idx, 0]
        zi2 = self._zi2[m_idx, 0]
        if pm == "actual":
            H0_x = self.H0_x[m_idx, 0]
            H0_y = self.H0_y[m_idx, 0]
            dual_active = self.has_dual_pol
        elif pm == "unit_x":
            H0_x, H0_y = 1.0, 0.0
            dual_active = False
        else:
            H0_x, H0_y = 0.0, 1.0
            dual_active = True

        k1x = k1 * x
        k2y = k2 * y
        zp = -0.5 * (k1x * x + k2y * y)
        xi = C_p[:, 0, 0] * x + C_p[:, 0, 1] * y + C_p[:, 0, 2] * zp
        yi = C_p[:, 1, 0] * x + C_p[:, 1, 1] * y + C_p[:, 1, 2] * zp
        zi = C_p[:, 2, 0] * x + C_p[:, 2, 1] * y + C_p[:, 2, 2] * zp

        if self.has_astigmatic:
            m11 = self.M11[m_idx, 0]
            m12 = self.M12[m_idx, 0]
            m22 = self.M22[m_idx, 0]
            l1 = self.lam1[m_idx, 0]
            l2 = self.lam2[m_idx, 0]
            xi_dir = self.xi_dir[m_idx, 0, :]
            yi_dir = self.yi_dir[m_idx, 0, :]
            det_m = (m11 + zi) * (m22 + zi) - m12 * m12
            q11 = (m22 + zi) / det_m
            q22 = (m11 + zi) / det_m
            q12 = -m12 / det_m
            amp = (np.sqrt(l1) / np.sqrt(l1 + zi)) * (np.sqrt(l2) / np.sqrt(l2 + zi))
            hx = amp * H0_x
            hy = amp * H0_y
            Hm0 = hx * xi_dir[:, 0] + hy * yi_dir[:, 0]
            Hm1 = hx * xi_dir[:, 1] + hy * yi_dir[:, 1]
            Hm2 = hx * xi_dir[:, 2] + hy * yi_dir[:, 2]
            if self.inc_long:
                hz = -((q11 * xi + q12 * yi) * hx + (q12 * xi + q22 * yi) * hy)
                Hm0 = Hm0 + hz * zi0
                Hm1 = Hm1 + hz * zi1
                Hm2 = Hm2 + hz * zi2
        else:
            Qz = 1.0 / (Lb_p + zi)
            amp = Lb_p * Qz
            if pm == "actual":
                Ht0 = self._Ht0[m_idx, 0]
                Ht1 = self._Ht1[m_idx, 0]
                Ht2 = self._Ht2[m_idx, 0]
            elif pm == "unit_x":
                xi_d = self.xi_dir[m_idx, 0, :]
                Ht0, Ht1, Ht2 = xi_d[:, 0], xi_d[:, 1], xi_d[:, 2]
            else:
                yi_d = self.yi_dir[m_idx, 0, :]
                Ht0, Ht1, Ht2 = yi_d[:, 0], yi_d[:, 1], yi_d[:, 2]
            if self.inc_long:
                if pm == "unit_x":
                    h_dot_r = xi
                elif pm == "unit_y":
                    h_dot_r = yi
                else:
                    h_dot_r = (H0_x * xi + H0_y * yi) if dual_active else (H0_x * xi)
                q_hr = -(amp * Qz) * h_dot_r
                Hm0 = amp * Ht0 + q_hr * zi0
                Hm1 = amp * Ht1 + q_hr * zi1
                Hm2 = amp * Ht2 + q_hr * zi2
            else:
                Hm0 = amp * Ht0
                Hm1 = amp * Ht1
                Hm2 = amp * Ht2

        J0 = k2y * Hm2 - Hm1
        J1 = Hm0 - k1x * Hm2
        J2 = k1x * Hm1 - k2y * Hm0

        Sx, Sy, Sz = Sl_p[:, 0], Sl_p[:, 1], Sl_p[:, 2]
        sdj = Sx * J0 + Sy * J1 + Sz * J2
        fac = self._fbar_scale if scale_factor is None else (self._fbar_scale * scale_factor)
        out = np.empty((x.size, 3), dtype=np.complex128)
        out[:, 0] = fac * (sdj * Sx - J0)
        out[:, 1] = fac * (sdj * Sy - J1)
        out[:, 2] = fac * (sdj * Sz - J2)
        return out

    def evaluate_interior_pr_subset(
        self,
        S_global: np.ndarray,
        idx_int: np.ndarray,
        edge_sigma: float = 4.0,
        higher_order: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """在 K_int 个稀疏节点上仅计算候选内区束的纯反射驻相包络 Pr，并自检驻相点是否越入边缘区。

        返回 (P_glob_pure, idx_pure, idx_escaped)：
        - idx_pure: 全部节点均安全留在反射面核心内区（或衰减至 < 1e-10）的纯内区波束索引；
        - idx_escaped: 至少在一个节点处驻相点逃逸至边缘区且场强非零的波束索引（自动升格至通道 2 补算边缘衍射）。
        """
        S_global = np.atleast_2d(np.asarray(S_global, dtype=float))
        idx_int = np.asarray(idx_int, dtype=np.intp)
        K_tot = S_global.shape[0]
        if idx_int.size == 0 or K_tot == 0:
            return (
                np.zeros((0, K_tot, 3), dtype=np.complex128),
                np.empty(0, dtype=np.intp),
                np.empty(0, dtype=np.intp),
            )

        Rl_s = self.Rl[idx_int]
        Sl = np.matmul(S_global[None, :, :], np.swapaxes(Rl_s, -1, -2))
        Sx, Sy, Sz = Sl[..., 0], Sl[..., 1], Sl[..., 2]

        dz_s = Sz - self._c33[idx_int]
        a0 = dz_s * self._half_k1[idx_int] + self._qxx_half[idx_int]
        a1 = dz_s * self._half_k2[idx_int] + self._qyy_half[idx_int]
        cc = self._cc_0[idx_int]
        b0 = Sx - self._c31[idx_int]
        b1 = Sy - self._c32[idx_int]

        use_ho = (self.higher_order if higher_order is None else bool(higher_order)) and (self._ho_cache is not None)
        if use_ho:
            den0 = a0 * a1 - cc * cc
            fs0 = (a1 * b0 * b0 + a0 * b1 * b1 - 2.0 * b1 * b0 * cc) / (4.0 * den0)
            a0, a1, cc, scale_q, k2_eff, d30, d21, d12, d03 = renormalize_quadratic_quartic(
                a0, a1, cc, dz_s, self.k, self._ho_cache, b_idx=idx_int
            )

        den = a0 * a1 - cc * cc
        xs = (a1 * b0 - b1 * cc) / (2.0 * den)
        ys = (a0 * b1 - b0 * cc) / (2.0 * den)
        fs = (a1 * b0 * b0 + a0 * b1 * b1 - 2.0 * b1 * b0 * cc) / (4.0 * den)

        M_sub = idx_int.size
        re_fs = -self.k * np.imag(fs)
        live_r = np.isfinite(re_fs) & (re_fs > -45.0) & (re_fs < 50.0)
        n_live_r = int(np.sum(live_r))
        Pr = np.zeros((M_sub, K_tot, 3), dtype=np.complex128)
        if n_live_r > 0:
            if n_live_r < int(0.75 * M_sub * K_tot):
                mr, kr = np.where(live_r)
                a1_r, den_r, fs_r = a1[mr, kr], den[mr, kr], fs[mr, kr]
                w1 = gs.spim(-1j * self.k * a1_r)
                w2 = gs.spim(-1j * self.k * den_r / a1_r)
                with np.errstate(all="ignore"):
                    rf = (-_PI / (w1 * w2)) * np.exp(1j * self.k * fs_r)
                    if use_ho:
                        rf = rf * scale_q[mr, kr]
                    pr_r = self._fbar_flat(xs[mr, kr], ys[mr, kr], Sl[mr, kr], idx_int[mr], scale_factor=rf)
                Pr[mr, kr] = np.where(np.isfinite(pr_r), pr_r, 0.0)
            else:
                w1 = gs.spim(-1j * self.k * a1)
                w2 = gs.spim(-1j * self.k * den / a1)
                with np.errstate(all="ignore"):
                    rf = (-_PI / (w1 * w2)) * np.exp(1j * self.k * fs)
                    if use_ho:
                        rf = rf * scale_q
                    pr_raw = self._fbar_batch(xs, ys, Sl, idx=idx_int, scale_factor=rf)
                Pr = np.where(np.isfinite(pr_raw), pr_raw, 0.0)

        if use_ho:
            Pr, *_ = compute_ho_reflection_batch(
                self, Sl, a0, a1, cc, b0, b1, xs, ys, fs, fs0,
                scale_q, k2_eff, d30, d21, d12, d03, Pr,
                b_idx=idx_int, include_amp_lap=self.ho_amp_lap,
            )

        # 精确自检驻相点是否全部留在核心内区（与 evaluate_all_beams 判据完全一致）
        dxs = xs - self.xo[idx_int]
        dys = ys - self.yo[idx_int]
        Minv_s = self.Minv[idx_int]
        u_s = Minv_s[:, 0, 0:1] * dxs + Minv_s[:, 0, 1:2] * dys
        v_s = Minv_s[:, 1, 0:1] * dxs + Minv_s[:, 1, 1:2] * dys
        rs2 = (u_s.real ** 2 + u_s.imag ** 2) + (v_s.real ** 2 + v_s.imag ** 2)

        margin_norm = float(edge_sigma) * self.w_beam[idx_int] / np.maximum(self.a_rim[idx_int], 1e-12)
        thresh_rho2 = np.maximum(1.0 - margin_norm, 0.0) ** 2
        pr_amp2 = (
            Pr[..., 0].real ** 2 + Pr[..., 0].imag ** 2
            + Pr[..., 1].real ** 2 + Pr[..., 1].imag ** 2
            + Pr[..., 2].real ** 2 + Pr[..., 2].imag ** 2
        )
        peak_pr2 = float(np.max(pr_amp2)) if pr_amp2.size else 0.0
        tiny_pr = np.isfinite(pr_amp2) & (re_fs < 50.0) & (pr_amp2 < 1e-20 * max(peak_pr2, 1e-60))
        in_core = (rs2 < thresh_rho2[:, None]) & np.isfinite(rs2)
        escaped = np.any(~(in_core | tiny_pr), axis=1)

        if np.any(escaped):
            pure_mask = ~escaped
            idx_pure = idx_int[pure_mask]
            idx_escaped = idx_int[escaped]
            Pr_pure = Pr[pure_mask]
            zero_far = (~in_core[pure_mask]) & tiny_pr[pure_mask]
            if np.any(zero_far):
                Pr_pure[zero_far] = 0.0
            P_glob_pure = np.matmul(Pr_pure, Rl_s[pure_mask])
        else:
            idx_pure = idx_int
            idx_escaped = np.empty(0, dtype=np.intp)
            zero_far = (~in_core) & tiny_pr
            if np.any(zero_far):
                Pr[zero_far] = 0.0
            P_glob_pure = np.matmul(Pr, Rl_s)
        return P_glob_pure, idx_pure, idx_escaped

    def _get_interior_poly_cache(self, idx_cand: np.ndarray, deg: int = 6) -> dict:
        """为内区候选波束构建并缓存 2D Chebyshev 空间基、QR 主元锚点与 16 点独立校核集。"""
        key = (int(idx_cand.size), int(idx_cand[0]), int(idx_cand[-1]), int(deg))
        cached = self._int_poly_cache.get(key)
        if cached is not None:
            return cached

        pts = self.O[idx_cand]
        ctr = np.mean(pts, axis=0)
        rel = pts - ctr[None, :]
        # 若口径位于 XY 平面（绝大多数反射面）直接取 (x, y)，否则通过主成分投影至 2D 口径平面
        if float(np.ptp(rel[:, 0])) > 1e-9 and float(np.ptp(rel[:, 1])) > 1e-9:
            xy = rel[:, :2]
        else:
            _, _, vh = np.linalg.svd(rel, full_matrices=False)
            xy = rel @ vh[:2].T
        x_min, x_max = float(np.min(xy[:, 0])), float(np.max(xy[:, 0]))
        y_min, y_max = float(np.min(xy[:, 1])), float(np.max(xy[:, 1]))
        x0, y0 = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
        rx = max(0.5 * (x_max - x_min), 1e-12)
        ry = max(0.5 * (y_max - y_min), 1e-12)
        xy_norm = np.column_stack([(xy[:, 0] - x0) / rx, (xy[:, 1] - y0) / ry])

        Phi_all = _poly2d_cheb_basis(xy_norm, deg)
        n_basis = Phi_all.shape[1]
        M_c = idx_cand.size
        sub_stride = max(1, M_c // max(256, 5 * n_basis))
        sub_pos = np.arange(0, M_c, sub_stride, dtype=np.intp)
        _, _, piv = _scipy_qr(Phi_all[sub_pos].T, pivoting=True, mode="economic")
        n_anc = min(sub_pos.size, max(n_basis + 12, int(2.0 * n_basis)))
        anc_local = np.sort(sub_pos[piv[:n_anc]])
        anc_glob = idx_cand[anc_local]
        pinv_anc = np.linalg.pinv(Phi_all[anc_local])

        # 与锚点严格不交的 16 点独立校核子集
        is_anc = np.zeros(M_c, dtype=bool)
        is_anc[anc_local] = True
        avail = np.where(~is_anc)[0]
        if avail.size > 0:
            chk_stride = max(1, avail.size // 16)
            chk_local = avail[::chk_stride][:16]
        else:
            chk_local = anc_local[:min(16, anc_local.size)]
        chk_glob = idx_cand[chk_local]

        entry = {
            "Phi_all": Phi_all,
            "anc_local": anc_local,
            "anc_glob": anc_glob,
            "pinv_anc": pinv_anc,
            "chk_local": chk_local,
            "chk_glob": chk_glob,
        }
        self._int_poly_cache[key] = entry
        return entry

    def _eval_unit_pr_global(
        self,
        S_global: np.ndarray,
        idx_sub: np.ndarray,
        pol_mode: str = "unit_x",
        higher_order: bool | None = None,
    ) -> np.ndarray:
        """在指定少量锚点波束 idx_sub 上计算单位极化 (H0_x=1 或 H0_y=1) 纯反射全局散射核 (M_sub, K, 3)。"""
        Rl_s = self.Rl[idx_sub]
        Sl = np.matmul(S_global[None, :, :], np.swapaxes(Rl_s, -1, -2))
        Sx, Sy, Sz = Sl[..., 0], Sl[..., 1], Sl[..., 2]
        dz_s = Sz - self._c33[idx_sub]
        a0 = dz_s * self._half_k1[idx_sub] + self._qxx_half[idx_sub]
        a1 = dz_s * self._half_k2[idx_sub] + self._qyy_half[idx_sub]
        cc = self._cc_0[idx_sub]
        b0 = Sx - self._c31[idx_sub]
        b1 = Sy - self._c32[idx_sub]

        use_ho = (self.higher_order if higher_order is None else bool(higher_order)) and (self._ho_cache is not None)
        if use_ho:
            den0 = a0 * a1 - cc * cc
            fs0 = (a1 * b0 * b0 + a0 * b1 * b1 - 2.0 * b1 * b0 * cc) / (4.0 * den0)
            a0, a1, cc, scale_q, k2_eff, d30, d21, d12, d03 = renormalize_quadratic_quartic(
                a0, a1, cc, dz_s, self.k, self._ho_cache, b_idx=idx_sub
            )

        den = a0 * a1 - cc * cc
        xs = (a1 * b0 - b1 * cc) / (2.0 * den)
        ys = (a0 * b1 - b0 * cc) / (2.0 * den)
        fs = (a1 * b0 * b0 + a0 * b1 * b1 - 2.0 * b1 * b0 * cc) / (4.0 * den)

        re_fs = -self.k * np.imag(fs)
        live_r = np.isfinite(re_fs) & (re_fs > -45.0) & (re_fs < 50.0)
        Pr = np.zeros((idx_sub.size, S_global.shape[0], 3), dtype=np.complex128)
        if np.any(live_r):
            w1 = gs.spim(-1j * self.k * a1)
            w2 = gs.spim(-1j * self.k * den / a1)
            with np.errstate(all="ignore"):
                rf = np.where(live_r, (-_PI / (w1 * w2)) * np.exp(1j * self.k * fs), 0.0)
                if use_ho:
                    rf = rf * scale_q
                pr_raw = self._fbar_batch(xs, ys, Sl, idx=idx_sub, scale_factor=rf, pol_mode=pol_mode)
            Pr = np.where(np.isfinite(pr_raw), pr_raw, 0.0)

        if use_ho:
            prev_pm = getattr(self._tls, "pol_mode_override", "actual")
            self._tls.pol_mode_override = pol_mode
            try:
                Pr, *_ = compute_ho_reflection_batch(
                    self, Sl, a0, a1, cc, b0, b1, xs, ys, fs, fs0,
                    scale_q, k2_eff, d30, d21, d12, d03, Pr,
                    b_idx=idx_sub, include_amp_lap=self.ho_amp_lap,
                )
            finally:
                self._tls.pol_mode_override = prev_pm

        return np.matmul(Pr, Rl_s)

    def _detect_interior_escapes(
        self,
        S_probe: np.ndarray,
        idx_cand: np.ndarray,
        edge_sigma: float = 3.5,
        higher_order: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """在扫描角包络极值节点 S_probe 上快速检测全部候选内区束是否存在驻相点越界逃逸（< 1 ms）。"""
        Rl_s = self.Rl[idx_cand]
        Sl = np.matmul(S_probe[None, :, :], np.swapaxes(Rl_s, -1, -2))
        Sx, Sy, Sz = Sl[..., 0], Sl[..., 1], Sl[..., 2]
        dz_s = Sz - self._c33[idx_cand]
        a0 = dz_s * self._half_k1[idx_cand] + self._qxx_half[idx_cand]
        a1 = dz_s * self._half_k2[idx_cand] + self._qyy_half[idx_cand]
        cc = self._cc_0[idx_cand]
        b0 = Sx - self._c31[idx_cand]
        b1 = Sy - self._c32[idx_cand]
        use_ho = (self.higher_order if higher_order is None else bool(higher_order)) and (self._ho_cache is not None)
        if use_ho:
            a0, a1, cc, *_ = renormalize_quadratic_quartic(
                a0, a1, cc, dz_s, self.k, self._ho_cache, b_idx=idx_cand
            )
        den = a0 * a1 - cc * cc
        xs = (a1 * b0 - b1 * cc) / (2.0 * den)
        ys = (a0 * b1 - b0 * cc) / (2.0 * den)
        fs = (a1 * b0 * b0 + a0 * b1 * b1 - 2.0 * b1 * b0 * cc) / (4.0 * den)

        dxs = xs - self.xo[idx_cand]
        dys = ys - self.yo[idx_cand]
        Minv_s = self.Minv[idx_cand]
        u_s = Minv_s[:, 0, 0:1] * dxs + Minv_s[:, 0, 1:2] * dys
        v_s = Minv_s[:, 1, 0:1] * dxs + Minv_s[:, 1, 1:2] * dys
        rs2 = (u_s.real ** 2 + u_s.imag ** 2) + (v_s.real ** 2 + v_s.imag ** 2)

        margin_norm = float(edge_sigma) * self.w_beam[idx_cand] / np.maximum(self.a_rim[idx_cand], 1e-12)
        thresh_rho2 = np.maximum(1.0 - margin_norm, 0.0) ** 2
        re_fs = -self.k * np.imag(fs)
        tiny_fs = np.isfinite(re_fs) & (re_fs < -25.0)
        in_core = (rs2 < thresh_rho2[:, None]) & np.isfinite(rs2)
        escaped = np.any(~(in_core | tiny_fs), axis=1)
        pure_mask = ~escaped
        return pure_mask, idx_cand[pure_mask], idx_cand[escaped]

    def evaluate_interior_lowrank(
        self,
        S_global: np.ndarray,
        idx_cand: np.ndarray,
        probe_idx: np.ndarray | None = None,
        edge_sigma: float = 3.5,
        deg: int = 6,
        svd_tol: float = 1e-5,
        check_tol: float = 1e-4,
        higher_order: bool | None = None,
    ):
        """基于 2D Chebyshev QR 主元锚点与 SVD 压缩的内区单位束散射核空间-角度低秩分离求解器。

        将纯内区 M_int 束波束在 K 个粗节点上的闭式求值从 O(M_int * K) 降至 O(N_anc * K)（N_anc ≈ 56），
        同时将下游相干合成通道数从 3*K 压至 r ≈ 4~10 路，自带 16 点独立校核护栏；若残差未达
        check_tol 则自动升阶一次（deg+2），仍未达标时返回 None 交由调用方无损回退全量精确计算。

        返回 None 或 (W_sp, V_ang, sig_rel, idx_pure, idx_esc)：
        - W_sp: (M_pure, r_tot) 已乘复激励权重 (H0_x, H0_y) 的空间模态；
        - V_ang: (r_tot, K, 3) 全局矢量角度模态；
        - sig_rel: (r_tot,) 各模态归一化奇异值权重（供下游自适应轴向相位阶数 P_z(l) 使用）。
        """
        S_global = np.atleast_2d(np.asarray(S_global, dtype=float))
        idx_cand = np.asarray(idx_cand, dtype=np.intp)
        K_tot = S_global.shape[0]
        if idx_cand.size < 160 or K_tot == 0:
            return None

        if probe_idx is None:
            if K_tot <= 5:
                S_probe = S_global
            else:
                S_probe = S_global[[0, K_tot // 2, K_tot - 1]]
        else:
            S_probe = S_global[np.asarray(probe_idx, dtype=np.intp)]

        pure_mask, idx_pure, idx_esc = self._detect_interior_escapes(
            S_probe, idx_cand, edge_sigma=edge_sigma, higher_order=higher_order,
        )
        if idx_pure.size < 120:
            return None

        hx_pure = self.H0_x[idx_pure]
        hy_pure = self.H0_y[idx_pure]
        hx_norm = float(np.linalg.norm(hx_pure))
        hy_norm = float(np.linalg.norm(hy_pure)) if self.has_dual_pol else 0.0
        do_y = bool(self.has_dual_pol and (hy_norm > 1e-12 * max(hx_norm, 1e-30)))

        for cur_deg in (int(deg), int(deg) + 2):
            cache = self._get_interior_poly_cache(idx_cand, deg=cur_deg)
            Phi_all = cache["Phi_all"]
            anc_glob = cache["anc_glob"]
            pinv_anc = cache["pinv_anc"]
            chk_local = cache["chk_local"]
            chk_glob = cache["chk_glob"]

            Gx_anc = self._eval_unit_pr_global(S_global, anc_glob, pol_mode="unit_x", higher_order=higher_order)
            Cx = pinv_anc @ Gx_anc.reshape(anc_glob.size, -1)
            Ux, Sx_v, Vxh = np.linalg.svd(Cx, full_matrices=False)
            if Sx_v.size == 0 or not np.isfinite(Sx_v[0]) or Sx_v[0] <= 0.0:
                return None

            scale_ref = max(float(Sx_v[0]) * max(hx_norm, 1e-30), 1e-30)
            if do_y:
                Gy_anc = self._eval_unit_pr_global(S_global, anc_glob, pol_mode="unit_y", higher_order=higher_order)
                Cy = pinv_anc @ Gy_anc.reshape(anc_glob.size, -1)
                Uy, Sy_v, Vyh = np.linalg.svd(Cy, full_matrices=False)
                if Sy_v.size > 0 and np.isfinite(Sy_v[0]):
                    scale_ref = max(scale_ref, float(Sy_v[0]) * hy_norm)
            else:
                Gy_anc = Cy = Uy = Sy_v = Vyh = None

            rx = max(1, int(np.sum(Sx_v * max(hx_norm, 1e-30) > float(svd_tol) * scale_ref)))
            ry = (
                int(np.sum(Sy_v * hy_norm > float(svd_tol) * scale_ref))
                if (do_y and Sy_v is not None and Sy_v.size > 0)
                else 0
            )
            if rx + ry >= 3 * K_tot and idx_pure.size < 400:
                return None

            # 16 点独立校核护栏（严格验证实际激励加权后的低秩误差）
            Phi_chk = Phi_all[chk_local]
            Gx_chk_ref = self._eval_unit_pr_global(S_global, chk_glob, pol_mode="unit_x", higher_order=higher_order)
            P_chk_ref = self.H0_x[chk_glob, :, None] * Gx_chk_ref
            P_chk_ap = (
                (self.H0_x[chk_glob] * (Phi_chk @ Ux[:, :rx])) @ (Sx_v[:rx, None] * Vxh[:rx])
            ).reshape(P_chk_ref.shape)
            if do_y:
                Gy_chk_ref = self._eval_unit_pr_global(S_global, chk_glob, pol_mode="unit_y", higher_order=higher_order)
                P_chk_ref = P_chk_ref + self.H0_y[chk_glob, :, None] * Gy_chk_ref
                if ry > 0:
                    P_chk_ap = P_chk_ap + (
                        (self.H0_y[chk_glob] * (Phi_chk @ Uy[:, :ry])) @ (Sy_v[:ry, None] * Vyh[:ry])
                    ).reshape(P_chk_ref.shape)
            ref_nrm = float(np.linalg.norm(P_chk_ref))
            if ref_nrm > 1e-30:
                rel_chk = float(np.linalg.norm(P_chk_ap - P_chk_ref) / ref_nrm)
            else:
                rel_chk = 0.0

            if np.isfinite(rel_chk) and rel_chk <= float(check_tol):
                Phi_pure = Phi_all[pure_mask]
                Wx = hx_pure * (Phi_pure @ Ux[:, :rx])
                Vx = (Sx_v[:rx, None] * Vxh[:rx]).reshape(rx, K_tot, 3)
                sig_x = (Sx_v[:rx] * max(hx_norm, 1e-30)) / scale_ref
                if ry > 0:
                    Wy = hy_pure * (Phi_pure @ Uy[:, :ry])
                    Vy = (Sy_v[:ry, None] * Vyh[:ry]).reshape(ry, K_tot, 3)
                    sig_y = (Sy_v[:ry] * hy_norm) / scale_ref
                    W_sp = np.concatenate([Wx, Wy], axis=1)
                    V_ang = np.concatenate([Vx, Vy], axis=0)
                    sig_rel = np.concatenate([sig_x, sig_y])
                else:
                    W_sp = Wx
                    V_ang = Vx
                    sig_rel = sig_x
                return W_sp, V_ang, sig_rel, idx_pure, idx_esc
        return None

    def evaluate_all_beams(self, S_global: np.ndarray, newton_iters: int = 12,
                           skip_interior_edge: bool = True,
                           edge_sigma: float = 4.0,
                           beam_idx: np.ndarray | None = None,
                           higher_order: bool | None = None) -> np.ndarray:
        """在 K 个全局方向 S_global (K, 3) 上计算全部（或 beam_idx 指定子集）波束的全局散射矢量包络 (M_sub, K, 3)。"""
        S_global = np.atleast_2d(np.asarray(S_global, dtype=float))
        b_idx = None if beam_idx is None else np.asarray(beam_idx, dtype=np.intp)
        if b_idx is not None and b_idx.size == 0:
            self.last_n_edge = 0
            self.last_edge_pair_ratio = 0.0
            self.last_n_stokes = 0
            return np.zeros((0, S_global.shape[0], 3), dtype=np.complex128)

        M_est = self.M if b_idx is None else int(b_idx.size)
        K_in = int(S_global.shape[0])
        if M_est * K_in > 80_000 and K_in > 32:
            k_chunk = max(16, int(65_536 // max(M_est, 1)))
            out_all = np.empty((M_est, K_in, 3), dtype=np.complex128)
            max_n_edge = 0
            sum_ratio = 0.0
            sum_stokes = 0
            for k0 in range(0, K_in, k_chunk):
                k1 = min(k0 + k_chunk, K_in)
                out_all[:, k0:k1, :] = self.evaluate_all_beams(
                    S_global[k0:k1], newton_iters=newton_iters,
                    skip_interior_edge=skip_interior_edge,
                    edge_sigma=edge_sigma, beam_idx=b_idx, higher_order=higher_order,
                )
                max_n_edge = max(max_n_edge, int(self.last_n_edge))
                sum_ratio += float(self.last_edge_pair_ratio) * (k1 - k0)
                sum_stokes += int(self.last_n_stokes)
            self.last_n_edge = max_n_edge
            self.last_edge_pair_ratio = sum_ratio / max(K_in, 1)
            self.last_n_stokes = sum_stokes
            return out_all

        if b_idx is None:
            Rl_s = self.Rl
            hk1_s, hk2_s = self._half_k1, self._half_k2
            qxx_s, qyy_s, cc = self._qxx_half, self._qyy_half, self._cc_0
            c31, c32, c33 = self._c31, self._c32, self._c33
            xo_s, yo_s, Minv_s = self.xo, self.yo, self.Minv
            w_beam_s, a_rim_s, rho0_s = self.w_beam, self.a_rim, self.rho0
        else:
            Rl_s = self.Rl[b_idx]
            hk1_s, hk2_s = self._half_k1[b_idx], self._half_k2[b_idx]
            qxx_s, qyy_s, cc = self._qxx_half[b_idx], self._qyy_half[b_idx], self._cc_0[b_idx]
            c31, c32, c33 = self._c31[b_idx], self._c32[b_idx], self._c33[b_idx]
            xo_s, yo_s, Minv_s = self.xo[b_idx], self.yo[b_idx], self.Minv[b_idx]
            w_beam_s, a_rim_s, rho0_s = self.w_beam[b_idx], self.a_rim[b_idx], self.rho0[b_idx]

        Sl = np.matmul(S_global[None, :, :], np.swapaxes(Rl_s, -1, -2))
        Sx, Sy, Sz = Sl[..., 0], Sl[..., 1], Sl[..., 2]

        dz_s = Sz - c33
        a0 = dz_s * hk1_s + qxx_s
        a1 = dz_s * hk2_s + qyy_s
        b0 = Sx - c31
        b1 = Sy - c32

        use_ho = (self.higher_order if higher_order is None else bool(higher_order)) and (self._ho_cache is not None)
        if use_ho:
            den0 = a0 * a1 - cc * cc
            fs0 = (a1 * b0 * b0 + a0 * b1 * b1 - 2.0 * b1 * b0 * cc) / (4.0 * den0)
            a0, a1, cc, scale_q, k2_eff, d30, d21, d12, d03 = renormalize_quadratic_quartic(
                a0, a1, cc, dz_s, self.k, self._ho_cache, b_idx=b_idx
            )

        den = a0 * a1 - cc * cc
        xs = (a1 * b0 - b1 * cc) / (2.0 * den)
        ys = (a0 * b1 - b0 * cc) / (2.0 * den)
        fs = (a1 * b0 * b0 + a0 * b1 * b1 - 2.0 * b1 * b0 * cc) / (4.0 * den)

        M_tot, K_tot = a0.shape
        # 1. 反射场包络：跳过指数衰减 < exp(-45) 或阴影区指数发散 >= exp(+50) 的对（后者由 Faddeeva wofz 直接按 f_se 缩放计算）
        re_fs = -self.k * np.imag(fs)
        live_r = np.isfinite(re_fs) & (re_fs > -45.0) & (re_fs < 50.0)
        n_live_r = int(np.sum(live_r))
        Pr = np.zeros((M_tot, K_tot, 3), dtype=np.complex128)
        if n_live_r > 0:
            if n_live_r < int(0.75 * M_tot * K_tot):
                mr, kr = np.where(live_r)
                mr_glob = mr if b_idx is None else b_idx[mr]
                a1_r, den_r, fs_r = a1[mr, kr], den[mr, kr], fs[mr, kr]
                w1 = gs.spim(-1j * self.k * a1_r)
                w2 = gs.spim(-1j * self.k * den_r / a1_r)
                with np.errstate(all="ignore"):
                    rf = (-_PI / (w1 * w2)) * np.exp(1j * self.k * fs_r)
                    if use_ho:
                        rf = rf * scale_q[mr, kr]
                    pr_r = self._fbar_flat(xs[mr, kr], ys[mr, kr], Sl[mr, kr], mr_glob, scale_factor=rf)
                Pr[mr, kr] = np.where(np.isfinite(pr_r), pr_r, 0.0)
            else:
                w1 = gs.spim(-1j * self.k * a1)
                w2 = gs.spim(-1j * self.k * den / a1)
                with np.errstate(all="ignore"):
                    rf = (-_PI / (w1 * w2)) * np.exp(1j * self.k * fs)
                    if use_ho:
                        rf = rf * scale_q
                    pr_raw = self._fbar_batch(xs, ys, Sl, idx=b_idx, scale_factor=rf)
                Pr = np.where(np.isfinite(pr_raw), pr_raw, 0.0)

        if use_ho:
            Pr_ho, amp_ho_base, fs_ho, exp_f3sq, F_eff, bad_ho = compute_ho_reflection_batch(
                self, Sl, a0, a1, cc, b0, b1, xs, ys, fs, fs0,
                scale_q, k2_eff, d30, d21, d12, d03, Pr,
                b_idx=b_idx, include_amp_lap=self.ho_amp_lap,
            )

        # 2. 二维逐对 (m, k) 内区边缘剪枝（若全量边缘对均活跃则走零拷贝连续快路径）
        dxs_all = xs - xo_s
        dys_all = ys - yo_s
        u_s_all = Minv_s[:, 0, 0:1] * dxs_all + Minv_s[:, 0, 1:2] * dys_all
        v_s_all = Minv_s[:, 1, 0:1] * dxs_all + Minv_s[:, 1, 1:2] * dys_all

        all_pairs = False
        if skip_interior_edge and M_tot > 0 and K_tot > 0:
            margin_norm = float(edge_sigma) * w_beam_s / np.maximum(a_rim_s, 1e-12)
            thresh_rho = np.maximum(1.0 - margin_norm, 0.0)
            is_int_beam = (rho0_s < thresh_rho)[:, None]
            if not np.any(is_int_beam):
                all_pairs = True
                n_pairs = M_tot * K_tot
                self.last_n_edge = int(M_tot)
            else:
                Ps = Pr_ho.copy() if use_ho else Pr.copy()
                rs2_pair = (u_s_all.real ** 2 + u_s_all.imag ** 2) + (v_s_all.real ** 2 + v_s_all.imag ** 2)
                pr_amp2 = (
                    Pr[..., 0].real ** 2 + Pr[..., 0].imag ** 2
                    + Pr[..., 1].real ** 2 + Pr[..., 1].imag ** 2
                    + Pr[..., 2].real ** 2 + Pr[..., 2].imag ** 2
                )
                peak_pr2 = float(np.max(pr_amp2)) if pr_amp2.size else 0.0
                tiny_pr = np.isfinite(pr_amp2) & (re_fs < 50.0) & (pr_amp2 < 1e-20 * max(peak_pr2, 1e-60))
                in_core = (rs2_pair < (thresh_rho[:, None] ** 2)) & np.isfinite(rs2_pair)
                skip_pair = is_int_beam & (in_core | tiny_pr)
                zero_far = is_int_beam & (~in_core) & tiny_pr
                if np.any(zero_far):
                    Ps[zero_far] = 0.0
                need_pair = ~skip_pair
                m_idx, k_idx = np.where(need_pair)
                n_pairs = int(m_idx.size)
                self.last_n_edge = int(np.sum(np.any(need_pair, axis=1)))
        else:
            all_pairs = True
            n_pairs = M_tot * K_tot
            self.last_n_edge = int(M_tot)

        self.last_edge_pair_ratio = float(n_pairs) / max(M_tot * K_tot, 1)
        self.last_n_stokes = 0

        if n_pairs > 0:
            if all_pairs:
                m_glob = np.repeat(
                    np.arange(M_tot, dtype=np.intp) if b_idx is None else b_idx,
                    K_tot,
                )
                a0_p = a0.ravel()
                a1_p = a1.ravel()
                cc_p = np.repeat(cc[:, 0], K_tot) if cc.shape[1] == 1 else cc.ravel()
                den_p = den.ravel()
                xs_p = xs.ravel()
                ys_p = ys.ravel()
                fs_p = fs.ravel()
                re_fs_p = re_fs.ravel()
                Sl_p = Sl.reshape(-1, 3)
                Pr_p = Pr.reshape(-1, 3)
                u_s = u_s_all.ravel()
                v_s = v_s_all.ravel()
                if use_ho:
                    scale_q_p = scale_q.ravel()
                    Pr_ho_p = Pr_ho.reshape(-1, 3)
                    amp_ho_p = amp_ho_base.ravel()
                    fs_ho_p = fs_ho.ravel()
                    exp_f3sq_p = exp_f3sq.ravel()
                    F_eff_p = F_eff.reshape(-1, 3)
                    bad_ho_p = bad_ho.ravel()
            else:
                m_glob = m_idx if b_idx is None else b_idx[m_idx]
                a0_p = a0[m_idx, k_idx]
                a1_p = a1[m_idx, k_idx]
                cc_p = cc[m_idx, 0] if cc.shape[1] == 1 else cc[m_idx, k_idx]
                den_p = den[m_idx, k_idx]
                xs_p = xs[m_idx, k_idx]
                ys_p = ys[m_idx, k_idx]
                fs_p = fs[m_idx, k_idx]
                re_fs_p = re_fs[m_idx, k_idx]
                Sl_p = Sl[m_idx, k_idx]
                Pr_p = Pr[m_idx, k_idx]
                u_s = u_s_all[m_idx, k_idx]
                v_s = v_s_all[m_idx, k_idx]
                if use_ho:
                    scale_q_p = scale_q[m_idx, k_idx]
                    Pr_ho_p = Pr_ho[m_idx, k_idx]
                    amp_ho_p = amp_ho_base[m_idx, k_idx]
                    fs_ho_p = fs_ho[m_idx, k_idx]
                    exp_f3sq_p = exp_f3sq[m_idx, k_idx]
                    F_eff_p = F_eff[m_idx, k_idx]
                    bad_ho_p = bad_ho[m_idx, k_idx]

            xo_p = self.xo[m_glob, 0]
            yo_p = self.yo[m_glob, 0]
            A1_p = self.A1[m_glob, 0]
            A2_p = self.A2[m_glob, 0]
            B1_p = self.B1[m_glob, 0]
            B2_p = self.B2[m_glob, 0]
            jac_p = self.jac[m_glob, 0]
            Mmat_p = self.Mmat[m_glob]

            _, c_e, s_e, gpp_phi_e = _solve_edge_saddle_active(
                a0_p, a1_p, cc_p, xs_p, ys_p,
                A1_p, A2_p, B1_p, B2_p, xo_p, yo_p,
                newton_iters=newton_iters, return_trig=True,
            )

            Xr = A1_p * c_e + A2_p * s_e
            Yr = B1_p * c_e + B2_p * s_e
            x_e = xo_p + Xr
            y_e = yo_p + Yr
            dx_e = x_e - xs_p
            dy_e = y_e - ys_p
            fx_e = -2.0 * (a0_p * dx_e + cc_p * dy_e)
            fy_e = -2.0 * (a1_p * dy_e + cc_p * dx_e)
            gpd = fx_e * Xr + fy_e * Yr
            f_se = fs_p - a0_p * dx_e * dx_e - a1_p * dy_e * dy_e - 2.0 * cc_p * dx_e * dy_e
            re_fse = -self.k * np.imag(f_se)

            # Cauchy 最速下降 Stokes 可达性护栏：被动高斯束在实边缘上恒有 Re(jkf) <= 0，
            # 若高长宽比椭圆/像散束在大偏角处选到 re_fse > 0.5 的非物理反鞍点，自动屏蔽并改由实边缘局部积分精确求值
            stokes_bad = (~np.isfinite(re_fse)) | (re_fse > 0.5)
            has_stokes = bool(np.any(stokes_bad))
            self.last_n_stokes = int(np.sum(stokes_bad)) if has_stokes else 0

            with np.errstate(all="ignore"):
                coef_d = jac_p / (1j * self.k * gpd)
                if has_stokes:
                    coef_d = np.where(np.isfinite(coef_d) & (~stokes_bad), coef_d, 0.0)
                    f_se_safe = np.where(stokes_bad, 0.0, f_se)
                else:
                    coef_d = np.where(np.isfinite(coef_d), coef_d, 0.0)
                    f_se_safe = f_se
                tail_raw = 1j * _SQRT2PI * np.exp(1j * self.k * f_se_safe) / gs.spim(1j * self.k * gpp_phi_e)
                tail_d = np.where(np.isfinite(tail_raw), tail_raw, 0.0)
                if has_stokes:
                    tail_d = np.where(stokes_bad, 0.0, tail_d)
            diff_fac = coef_d * tail_d
            if use_ho:
                diff_fac = diff_fac * scale_q_p

            # 仅对非指数衰减的边缘对计算 Fe
            live_d = np.isfinite(diff_fac) & (diff_fac != 0.0) & (re_fse > -45.0)
            if has_stokes:
                live_d = live_d & (~stokes_bad)
            Pd = np.zeros((n_pairs, 3), dtype=np.complex128)
            n_live_d = int(np.sum(live_d))
            if n_live_d > 0:
                if n_live_d < int(0.85 * n_pairs):
                    Pd[live_d] = self._fbar_flat(
                        x_e[live_d], y_e[live_d], Sl_p[live_d], m_glob[live_d], scale_factor=diff_fac[live_d]
                    )
                else:
                    Pd = self._fbar_flat(x_e, y_e, Sl_p, m_glob, scale_factor=diff_fac)

            rho_1s = gs.srep(u_s * u_s + v_s * v_s)
            rho_nz = np.abs(rho_1s) > 1e-14
            rho_safe = np.where(rho_nz, rho_1s, 1.0 + 0.0j)
            cos_psi = np.where(rho_nz, u_s / rho_safe, 1.0 + 0.0j)
            sin_psi = np.where(rho_nz, v_s / rho_safe, 0.0 + 0.0j)

            X_phi_s = Mmat_p[:, 0, 0] * (-sin_psi) + Mmat_p[:, 0, 1] * cos_psi
            Y_phi_s = Mmat_p[:, 1, 0] * (-sin_psi) + Mmat_p[:, 1, 1] * cos_psi
            gpp_phi_s_norm = -2.0 * (a0_p * X_phi_s ** 2
                                     + 2.0 * cc_p * X_phi_s * Y_phi_s
                                     + a1_p * Y_phi_s ** 2)
            gpp_rho_1s = (4.0 * (jac_p ** 2) * den_p) / gpp_phi_s_norm

            sa_taylor = gs.srep(-0.5j * self.k * gpp_rho_1s) * (1.0 - rho_1s)
            sa_exact = np.sqrt(1j * self.k * (fs_p - f_se_safe))
            sa_exact = np.where(np.real(sa_exact) * np.real(sa_taylor) < 0.0,
                                -sa_exact, sa_exact)
            use_taylor = (np.abs(sa_exact) < self.taylor_sa_thresh) & rho_nz
            Sa = np.where(use_taylor, sa_taylor, sa_exact)

            # 无溢出/无抵消 Faddeeva wofz 过渡函数：全复平面 Im(z_w) >= 0 恒有 |wofz(z_w)| <= 1
            pos_re = np.real(Sa) > 0.0
            z_w = np.where(pos_re, 1j * Sa, -1j * Sa)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                W_sa = wofz(z_w)
                W_sa = np.where(np.isfinite(W_sa), W_sa, 0.0)
                exp_diff = np.where(use_taylor, -Sa * Sa, 1j * self.k * (f_se_safe - fs_p))
                pr_se = Pr_p * np.exp(np.clip(np.real(exp_diff), -700.0, 50.0) + 1j * np.imag(exp_diff))[:, None]

                need_base = ((re_fs_p >= 50.0) | (re_fs_p <= -45.0)) & np.isfinite(re_fse) & (re_fse > -45.0)
                if has_stokes:
                    need_base = need_base & (~stokes_bad)
                if np.any(need_base):
                    nb_a1 = a1_p[need_base]
                    nb_den = den_p[need_base]
                    nb_Fs = self._fbar_flat(xs_p[need_base], ys_p[need_base], Sl_p[need_base], m_glob[need_base])
                    nb_w1 = gs.spim(-1j * self.k * nb_a1)
                    nb_w2 = gs.spim(-1j * self.k * nb_den / nb_a1)
                    nb_exp_se = np.where(
                        use_taylor[need_base],
                        np.exp(1j * self.k * fs_p[need_base] - Sa[need_base] ** 2),
                        np.exp(1j * self.k * f_se_safe[need_base]),
                    )
                    nb_fac = (-_PI / (nb_w1 * nb_w2)) * nb_exp_se
                    if use_ho:
                        nb_fac = nb_fac * scale_q_p[need_base]
                    pr_se_nb = nb_fac[:, None] * nb_Fs
                    pr_se[need_base] = np.where(np.isfinite(pr_se_nb), pr_se_nb, 0.0)

                pr_se = np.where(np.isfinite(pr_se), pr_se, 0.0)
                if has_stokes:
                    pr_se = np.where(stokes_bad[:, None], 0.0, pr_se)
                term_erfc = (0.5 * W_sa)[:, None] * pr_se
                term_pole = (1.0 / (2.0 * _SQRTPI * Sa))[:, None] * pr_se
                Pr_half = np.where(pos_re[:, None], Pr_p - term_erfc, term_erfc)
                Pr_T = np.where(pos_re[:, None], Pr_p - term_erfc + term_pole, term_erfc + term_pole)
                Pd = np.where(np.isfinite(Pd), Pd, 0.0)

                Ps_literal = Pr_T + Pd
                at_pole = (np.abs(Sa) < self.pole_cancel_eps) | (~np.isfinite(Ps_literal).all(axis=-1))
                Ps_act = np.where(at_pole[:, None], Pr_half, Ps_literal)

                # 高阶统一闭合修正叠加：(Pr_ho_half - Pr_half)，两者严格共用同一 A_q，无极点、无边缘溢出
                if use_ho:
                    exp_ho_se = np.where(
                        use_taylor,
                        1j * self.k * fs_ho_p + exp_f3sq_p - Sa * Sa,
                        1j * self.k * (fs_ho_p - fs_p + f_se_safe) + exp_f3sq_p,
                    )
                    safe_se = np.isfinite(exp_ho_se) & (np.real(exp_ho_se) <= 2.0) & (~bad_ho_p)
                    if has_stokes:
                        safe_se = safe_se & (~stokes_bad)
                    pr_ho_se = np.where(
                        safe_se[:, None],
                        (amp_ho_p * np.exp(np.clip(np.real(exp_ho_se), -700.0, 2.0) + 1j * np.imag(exp_ho_se)))[:, None] * F_eff_p,
                        pr_se,
                    )
                    Pr_ho_half = np.where(
                        pos_re[:, None],
                        Pr_ho_p - (0.5 * W_sa)[:, None] * pr_ho_se,
                        (0.5 * W_sa)[:, None] * pr_ho_se,
                    )
                    dP_ho = np.where(np.isfinite(Pr_ho_half - Pr_half), Pr_ho_half - Pr_half, 0.0)
                    if has_stokes:
                        dP_ho = np.where(stokes_bad[:, None], 0.0, dP_ho)
                    Ps_act = Ps_act + dP_ho

                # 轴向环形焦散保护：当驻定相位点靠近椭圆中心 (|rho_1s| < 0.5) 且沿边缘相位二阶导数
                # |k * g''_phi| < 2.0 时，单鞍点渐近 1/sqrt(j k g''_phi) 退化发散，改为精确 16 点周期梯形积分
                ring_caustic = (np.abs(self.k * gpp_phi_e) < 2.0) & (np.abs(rho_1s) < 0.5) & np.isfinite(re_fse) & (re_fse > -45.0)
                if has_stokes:
                    ring_caustic = ring_caustic & (~stokes_bad)
                if np.any(ring_caustic):
                    rc_idx = np.where(ring_caustic)[0]
                    n_phi_q = 16
                    phi_q = (2.0 * _PI / n_phi_q) * np.arange(n_phi_q, dtype=float)
                    cq, sq = np.cos(phi_q)[None, :], np.sin(phi_q)[None, :]
                    a0_c = a0_p[rc_idx, None]
                    a1_c = a1_p[rc_idx, None]
                    cc_c = cc_p[rc_idx, None]
                    xs_c = xs_p[rc_idx, None]
                    ys_c = ys_p[rc_idx, None]
                    fs_c = fs_p[rc_idx, None]
                    Xr_c = A1_p[rc_idx, None] * cq + A2_p[rc_idx, None] * sq
                    Yr_c = B1_p[rc_idx, None] * cq + B2_p[rc_idx, None] * sq
                    xe_c = xo_p[rc_idx, None] + Xr_c
                    ye_c = yo_p[rc_idx, None] + Yr_c
                    dx_c = xe_c - xs_c
                    dy_c = ye_c - ys_c
                    fx_c = -2.0 * (a0_c * dx_c + cc_c * dy_c)
                    fy_c = -2.0 * (a1_c * dy_c + cc_c * dx_c)
                    gpd_c = fx_c * Xr_c + fy_c * Yr_c
                    fe_c = fs_c - a0_c * dx_c ** 2 - a1_c * dy_c ** 2 - 2.0 * cc_c * dx_c * dy_c
                    m_rep = np.repeat(m_glob[rc_idx], n_phi_q)
                    Sl_rep = np.repeat(Sl_p[rc_idx], n_phi_q, axis=0)
                    Fe_q = self._fbar_flat(xe_c.ravel(), ye_c.ravel(), Sl_rep, m_rep).reshape(rc_idx.size, n_phi_q, 3)
                    w_q = ((2.0 * _PI / n_phi_q) * jac_p[rc_idx, None] / (1j * self.k * gpd_c)) * np.exp(1j * self.k * fe_c)
                    if use_ho:
                        w_q = w_q * scale_q_p[rc_idx, None]
                    w_q = np.where(np.isfinite(w_q), w_q, 0.0)
                    Pd_ring = np.sum(w_q[..., None] * Fe_q, axis=1)
                    Ps_act[rc_idx] = (Pr_ho_p[rc_idx] if use_ho else Pr_p[rc_idx]) + Pd_ring

                # Stokes 非物理反鞍点护栏回退：在实边缘有效高斯支集 [-hw, hw] 上做 Nyquist 自适应梯形积分
                if has_stokes:
                    sb_idx = np.where(stokes_bad)[0]
                    w_sb = self.w_beam[m_glob[sb_idx]]
                    a_sb = np.maximum(self.a_rim[m_glob[sb_idx]], 1e-12)
                    hw_arr = np.minimum(_PI, np.maximum(0.45, 3.8 * w_sb / a_sb))
                    # 按局部边缘相位变化率确定安全采样点数，避免大偏角高长宽比波束混叠
                    a0_c0 = a0_p[sb_idx]
                    a1_c0 = a1_p[sb_idx]
                    cc_c0 = cc_p[sb_idx]
                    xs_c0 = xs_p[sb_idx]
                    ys_c0 = ys_p[sb_idx]
                    b0_c0 = 2.0 * (a0_c0 * xs_c0 + cc_c0 * ys_c0)
                    b1_c0 = 2.0 * (a1_c0 * ys_c0 + cc_c0 * xs_c0)
                    arc_max = np.hypot(A2_p[sb_idx], B2_p[sb_idx]) * hw_arr
                    ph_lin = self.k * (np.abs(b0_c0.real) * np.abs(A2_p[sb_idx]) + np.abs(b1_c0.real) * np.abs(B2_p[sb_idx])) * (2.0 * hw_arr)
                    ph_quad = self.k * (np.abs(a0_c0.real) + np.abs(a1_c0.real)) * (arc_max ** 2)
                    ph_span = float(np.max(ph_lin + ph_quad)) if sb_idx.size else 0.0
                    n_phi_s = int(np.clip(int(np.ceil(2.5 * ph_span / _PI)) + 24, 32, 256))
                    t_u = np.linspace(-1.0, 1.0, n_phi_s)[None, :]
                    phi_s = hw_arr[:, None] * t_u
                    dphi_s = (2.0 * hw_arr / (n_phi_s - 1))[:, None]
                    wt_s = np.ones(n_phi_s, dtype=float)
                    wt_s[0] = 0.5
                    wt_s[-1] = 0.5
                    cs_q, ss_q = np.cos(phi_s), np.sin(phi_s)
                    a0_c = a0_c0[:, None]
                    a1_c = a1_c0[:, None]
                    cc_c = cc_c0[:, None]
                    xs_c = xs_c0[:, None]
                    ys_c = ys_c0[:, None]
                    fs_c = fs_p[sb_idx, None]
                    Xr_c = A1_p[sb_idx, None] * cs_q + A2_p[sb_idx, None] * ss_q
                    Yr_c = B1_p[sb_idx, None] * cs_q + B2_p[sb_idx, None] * ss_q
                    xe_c = xo_p[sb_idx, None] + Xr_c
                    ye_c = yo_p[sb_idx, None] + Yr_c
                    dx_c = xe_c - xs_c
                    dy_c = ye_c - ys_c
                    fx_c = -2.0 * (a0_c * dx_c + cc_c * dy_c)
                    fy_c = -2.0 * (a1_c * dy_c + cc_c * dx_c)
                    gpd_c = fx_c * Xr_c + fy_c * Yr_c
                    fe_c = fs_c - a0_c * dx_c ** 2 - a1_c * dy_c ** 2 - 2.0 * cc_c * dx_c * dy_c
                    m_rep = np.repeat(m_glob[sb_idx], n_phi_s)
                    Sl_rep = np.repeat(Sl_p[sb_idx], n_phi_s, axis=0)
                    Fe_q = self._fbar_flat(xe_c.ravel(), ye_c.ravel(), Sl_rep, m_rep).reshape(sb_idx.size, n_phi_s, 3)
                    gpd_safe = np.where(np.abs(gpd_c) > 1e-12, gpd_c, np.nan)
                    w_q = (dphi_s * wt_s[None, :] * jac_p[sb_idx, None] / (1j * self.k * gpd_safe)) * np.exp(1j * self.k * fe_c)
                    if use_ho:
                        w_q = w_q * scale_q_p[sb_idx, None]
                    w_q = np.where(np.isfinite(w_q), w_q, 0.0)
                    Pd_sb = np.sum(w_q[..., None] * Fe_q, axis=1)
                    inside_sb = (np.real(rho_1s[sb_idx]) < 1.0)[:, None]
                    pr_base_sb = Pr_ho_p[sb_idx] if use_ho else Pr_p[sb_idx]
                    Ps_act[sb_idx] = np.where(inside_sb, pr_base_sb, 0.0) + Pd_sb

                if all_pairs:
                    Ps = Ps_act.reshape(M_tot, K_tot, 3)
                else:
                    Ps[m_idx, k_idx] = Ps_act
        elif all_pairs:
            Ps = Pr_ho if use_ho else Pr

        return np.matmul(Ps, Rl_s)


class FarFieldGBExpansion:
    """基于 Chou et al. (2001) §II 远场点匹配的高斯波束展开器。"""

    mode = "multi"

    def __init__(self, feed, reflector: ParabolicReflector,
                 w_rel: float = 0.25, cone_margin: float = 1.15,
                 n_beams_min: int | None = 55, reg: float = 1e-8,
                 verbose: bool = True, higher_order: bool = False,
                 w_scale: float | None = 1.25):
        self.feed = feed
        self.k = float(feed.k)
        self.refl = reflector
        self.w_rel = float(w_rel)
        self.w_scale = w_scale
        self.cone_margin = float(cone_margin)
        self.n_beams_min = n_beams_min
        self.reg = float(reg)
        self.verbose = bool(verbose)
        self.higher_order = bool(higher_order)

        self.W = reflector.focus()
        self.ax = _normalize(reflector.center() - self.W)
        self.x_prime, _, _ = gff.orthobasis(self.ax)

        self.decomp: gff.FarFieldDecompositionResult | None = None
        self.beams: list[GBBeamEntry] = []
        self.batch_solver: BatchChouPathakSolver | None = None
        self.max_incidence_deg: float = 0.0

    def build(self) -> "FarFieldGBExpansion":
        """执行远场矢量展开并全向量化构建所有波束在反射面上的局部散射求解器。"""
        dec = gff.decompose_feed_farfield(
            self.feed,
            self.refl,
            w_rel=self.w_rel,
            cone_margin=self.cone_margin,
            n_beams_min=self.n_beams_min,
            reg=self.reg,
            w_scale=self.w_scale,
        )
        self.decomp = dec
        self.b = dec.b
        self.w0 = dec.w0

        if hasattr(self.refl, "hit_rays_batch"):
            O_all, _, valid = self.refl.hit_rays_batch(self.W, dec.dirs, allow_negative=False)
            O_k = O_all[valid]
            dirs_k = dec.dirs[valid]
            e_h_k = dec.e_h_dirs[valid]
            c_far_k = dec.c_far[valid]
        else:
            O_list, keep_i = [], []
            for i, d in enumerate(dec.dirs):
                O_pt = self.refl.hit_ray(self.W, d)
                if O_pt is not None:
                    O_list.append(O_pt)
                    keep_i.append(i)
            O_k = np.asarray(O_list, dtype=float)
            dirs_k = dec.dirs[keep_i]
            e_h_k = dec.e_h_dirs[keep_i]
            c_far_k = dec.c_far[keep_i]

        M = O_k.shape[0]
        d_m_k = np.linalg.norm(O_k - self.W[None, :], axis=1)
        b_arr = np.full(M, self.b, dtype=float)
        h0_arr = c_far_k * np.exp(-1j * self.k * d_m_k) / (self.k * (d_m_k + 1j * self.b))

        is_std_parab = (
            type(self.refl) is ParabolicReflector
            and np.allclose(self.refl.frame.R, np.eye(3), atol=1e-12)
            and np.allclose(self.refl.frame.origin, 0.0, atol=1e-12)
        )
        if is_std_parab:
            self.batch_solver = BatchChouPathakSolver.from_parabolic_arrays(
                self.refl.F, self.refl.D, self.refl.ox, self.refl.oy,
                O_k, dirs_k, e_h_k, d_m_k, b_arr, h0_arr, self.k,
                higher_order=self.higher_order,
            )
        else:
            self.batch_solver = BatchChouPathakSolver.from_general_surface_arrays(
                self.refl, O_k, dirs_k, e_h_k, d_m_k, b_arr, h0_arr, self.k,
                higher_order=self.higher_order,
            )

        self.O_k = O_k
        self.dirs_k = dirs_k
        self.d_m_k = d_m_k
        self.e_h_k = e_h_k
        self.coeffs = h0_arr
        self.beams = [None] * M

        O_loc = self.refl.frame.point_to_local(O_k)
        inside_mask = ((O_loc[:, 0] - self.refl.ox) ** 2 + (O_loc[:, 1] - self.refl.oy) ** 2) <= (self.refl.a ** 2 + 1e-12)
        self.n_inside = int(np.sum(inside_mask))
        cos_inc = np.clip(np.abs(np.einsum("ij,ij->i", dirs_k, self.batch_solver.Rl[:, 2, :])), 0.0, 1.0)
        self.max_incidence_deg = float(np.degrees(np.max(np.arccos(cos_inc)))) if M > 0 else 0.0

        if self.verbose:
            print(f"[GBMA] Chou 2001 远场展开: 波束数 M={M} (口径内 {self.n_inside}/{M}), "
                  f"b={dec.b*1e3:.1f} mm, w0={dec.w0*1e3:.1f} mm, "
                  f"Δθ={np.degrees(dec.dtheta):.2f}°, LSQ残差={dec.lsq_rel_err:.2e}")
        return self


class HexFFTSingleGBExpansion:
    """基于抛物面等圆投影不变量的 0-CG 斜六边形 2D-FFT 双极化单反射面高斯波束展开器。

    核心优势（对比经典 Chou 2001 远场标量展开）：
    1. 零稀疏矩阵、零 CG 迭代：一次 2D-FFT（~3–35 ms）求解全部双极化复权重，50 GHz 500λ 偏馈单反构建提速 ~40×；
    2. 全 3D 复矢量精确场匹配：直接调用 `feed.fields`（或自定义 `field_fn`）采样真实入射复磁场，
       天然支持 CSP 馈源、强交叉/椭圆极化、相位畸变、离焦与实测方向图，偏馈 CO/CX 精度提升 +6~11 dB；
    3. 全链路斜六边形 2D-FFT 闭环：自动向 Stage 3 暴露 `dx_eff`，2D 全平面立体图自动走零展宽 `sheared_hex_2d_fft`，
       并支持 `propagate_to_surface(shaped_surface)` 零重展开解析射线推进至赋形反射面。
    """

    mode = "hex_fft"

    def __init__(
        self,
        feed,
        reflector: ParabolicReflector,
        w_scale: float = 0.58,
        w_spot_lam: float = 0.0,
        spacing_ratio: float = 0.85,
        keep_halo: float = 1.8,
        taper_start: float = 2.2,
        pad_width: float = 2.0,
        reg_rel: float = 1e-5,
        dual_pol: bool = True,
        higher_order: bool = False,
        ho_beam_model: str = "paraxial",
        feed_pos: np.ndarray | None = None,
        feed_axis: np.ndarray | None = None,
        field_fn=None,
        verbose: bool = True,
    ):
        self.feed = feed
        self.k = float(feed.k)
        self.lam = float(feed.lam)
        self.refl = reflector
        self.w_scale = float(w_scale)
        self.w_spot_lam = float(w_spot_lam)
        self.spacing_ratio = float(spacing_ratio)
        self.keep_halo = float(keep_halo)
        self.taper_start = float(taper_start)
        self.pad_width = float(pad_width)
        self.reg_rel = float(reg_rel)
        self.dual_pol = bool(dual_pol)
        self.higher_order = bool(higher_order)
        self.ho_beam_model = str(ho_beam_model)
        self.field_fn = field_fn
        self.verbose = bool(verbose)

        self.W = reflector.focus() if feed_pos is None else np.asarray(feed_pos, dtype=float)
        self.ax = (
            _normalize(reflector.center() - self.W)
            if feed_axis is None
            else _normalize(np.asarray(feed_axis, dtype=float))
        )
        self.x_prime, _, _ = gff.orthobasis(self.ax)

        self.decomp = None
        self.beams: list = []
        self.batch_solver: BatchChouPathakSolver | None = None
        self.dx_eff: float = 0.0
        self.w_refl: float = 0.0
        self.fft_shape: tuple[int, int] | None = None
        self.fft_time_ms: float = 0.0
        self.lsq_rel_err: float = 0.0
        self.cx_power_ratio_db: float = -400.0
        self.n_inside: int = 0
        self.max_incidence_deg: float = 0.0

    def build(self) -> "HexFFTSingleGBExpansion":
        """执行口径均匀斜六边形 0-CG 2D-FFT 双极化矢量展开并向量化构建批量求解器。"""
        refl = self.refl
        a = float(refl.a)
        df = float(np.linalg.norm(refl.center() - self.W))
        w_min = float(np.sqrt(4.0 * df / self.k))
        if self.w_spot_lam > 0.0:
            w_spot = float(min(self.w_spot_lam * self.lam, refl.D / 4.0))
        else:
            w_spot = float(np.clip(self.w_scale * w_min, 2.5 * self.lam, refl.D / 5.0))
        dx_eff = float(self.spacing_ratio * w_spot)
        self.w_refl = w_spot
        self.w0 = w_spot
        self.b = 0.0
        self.dx_eff = dx_eff

        keep_h = max(self.keep_halo, 0.8)
        taper_s = max(self.taper_start, keep_h)
        pad_w = max(self.pad_width, 1.0)
        ext_h = taper_s + pad_w

        xy_rel = hex_disk_points(a + ext_h * w_spot, dx_eff)
        rho_ext = np.hypot(xy_rel[:, 0], xy_rel[:, 1])
        keep_mask = rho_ext <= (a + keep_h * w_spot + 1e-12)

        x_loc = xy_rel[:, 0] + refl.ox
        y_loc = xy_rel[:, 1] + refl.oy
        z_loc = refl.z(x_loc, y_loc)
        O_ext = refl.frame.point_to_global(np.column_stack([x_loc, y_loc, z_loc]))

        d_vec_ext = O_ext - self.W[None, :]
        d_m_ext = np.linalg.norm(d_vec_ext, axis=1)
        dirs_ext = d_vec_ext / np.maximum(d_m_ext[:, None], 1e-30)

        _, eh_ref_ext, _ = gff.feed_far_polarization(self.feed, dirs_ext, self.ax)
        e1_ext, e2_ext, dirs_ext = build_beam_pol_basis(dirs_ext, eh_ref_ext)

        if self.field_fn is not None:
            H_ext = np.asarray(self.field_fn(O_ext), dtype=np.complex128)
        else:
            _, H_ext = self.feed.fields(O_ext, self.W, self.ax)

        win_ext = np.ones(len(O_ext), dtype=float)
        t_zone = rho_ext > (a + taper_s * w_spot)
        if np.any(t_zone):
            u_t = np.clip((rho_ext[t_zone] - (a + taper_s * w_spot)) / (pad_w * w_spot), 0.0, 1.0)
            win_ext[t_zone] = 0.5 * (1.0 + np.cos(_PI * u_t))

        t_fft0 = time.perf_counter()
        c_x, c_y, stats = fit_hex_fft_vector_gb_beams(
            xy_rel, d_m_ext, e1_ext, e2_ext, H_ext * win_ext[:, None],
            dx=dx_eff, w_spot=w_spot, k=self.k, reg_rel=self.reg_rel,
            keep_mask=keep_mask, dual_pol=self.dual_pol,
        )
        self.fft_time_ms = (time.perf_counter() - t_fft0) * 1e3
        self.fft_shape = stats["fft_shape"]
        self.cx_power_ratio_db = stats["cx_power_ratio_db"]

        O_k = O_ext[keep_mask]
        d_m_k = d_m_ext[keep_mask]
        dirs_k = dirs_ext[keep_mask]
        e1_k = e1_ext[keep_mask]
        e2_k = e2_ext[keep_mask]
        M_b = len(O_k)

        Q0_arr = (1.0 / d_m_k) - 1j * (2.0 / (self.k * w_spot * w_spot))
        invQ_arr = 1.0 / Q0_arr
        L_arr = np.real(invQ_arr)
        b_arr = np.imag(invQ_arr)

        # 口径内 <= 128 点快速校验真实 3D 弯曲抛物面矢量场残差（< 2 ms）
        in_idx = np.where(rho_ext[keep_mask] <= a + 1e-12)[0]
        self.n_inside = int(in_idx.size)
        if in_idx.size > 0:
            stride = max(1, in_idx.size // 128)
            chk_idx = in_idx[::stride]
            pts_chk = O_k[chk_idx]
            H_ref_chk = H_ext[keep_mask][chk_idx]
            r_lim2 = (3.5 * w_spot) ** 2
            p2 = np.sum(pts_chk * pts_chk, axis=1, keepdims=True)
            o2 = np.sum(O_k * O_k, axis=1)[None, :]
            d2 = p2 + o2 - 2.0 * (pts_chk @ O_k.T)
            r_c, c_c = np.where(d2 <= r_lim2)
            if r_c.size > 0:
                g1_c, g2_c = _eval_pair_basis(
                    pts_chk, O_k, dirs_k, e1_k, e2_k, L_arr, b_arr, self.k, r_c, c_c, True
                )
                contrib = c_x[c_c, None] * g1_c + c_y[c_c, None] * g2_c
                H_fit_chk = np.zeros_like(H_ref_chk)
                for comp in range(3):
                    H_fit_chk[:, comp] = (
                        np.bincount(r_c, weights=contrib[:, comp].real, minlength=len(chk_idx))
                        + 1j * np.bincount(r_c, weights=contrib[:, comp].imag, minlength=len(chk_idx))
                    )
                self.lsq_rel_err = float(
                    np.linalg.norm(H_fit_chk - H_ref_chk) / max(np.linalg.norm(H_ref_chk), 1e-30)
                )
            else:
                self.lsq_rel_err = 0.0

        self.O_k = O_k
        self.d_m_k = d_m_k
        self.dirs_k = dirs_k
        self.e_h_k = e1_k
        self.e2_k = e2_k
        self.L_eff = L_arr
        self.b_eff = b_arr
        self.coeffs = c_x
        self.coeffs_x = c_x
        self.coeffs_y = c_y
        self.beams = [None] * M_b

        is_std_parab = (
            type(refl) is ParabolicReflector
            and np.allclose(refl.frame.R, np.eye(3), atol=1e-12)
            and np.allclose(refl.frame.origin, 0.0, atol=1e-12)
        )
        if is_std_parab:
            self.batch_solver = BatchChouPathakSolver.from_parabolic_arrays(
                refl.F, refl.D, refl.ox, refl.oy,
                O_k, dirs_k, e1_k, L_arr, b_arr, c_x, self.k,
                H0_y_arr=c_y if self.dual_pol else None,
                higher_order=self.higher_order,
                ho_beam_model=self.ho_beam_model,
            )
        else:
            self.batch_solver = BatchChouPathakSolver.from_general_surface_arrays(
                refl, O_k, dirs_k, e1_k, L_arr, b_arr, c_x, self.k,
                H0_y_arr=c_y if self.dual_pol else None,
                higher_order=self.higher_order,
                ho_beam_model=self.ho_beam_model,
            )

        cos_inc = np.clip(np.abs(np.einsum("ij,ij->i", dirs_k, self.batch_solver.Rl[:, 2, :])), 0.0, 1.0)
        self.max_incidence_deg = float(np.degrees(np.max(np.arccos(cos_inc)))) if M_b > 0 else 0.0

        if self.verbose:
            pol_tag = "双极化" if self.dual_pol else "单极化"
            print(
                f"[GBMA] 0-CG 斜六边形 2D-FFT 展开 ({pol_tag}): 波束数 M={M_b} (口径内 {self.n_inside}/{M_b}), "
                f"w={w_spot*1e3:.1f} mm ({w_spot/self.lam:.2f}λ), FFT={self.fft_shape[0]}×{self.fft_shape[1]} "
                f"({self.fft_time_ms:.1f} ms), 曲面抽检残差={self.lsq_rel_err:.2e}, CX/CO={self.cx_power_ratio_db:.1f} dB"
            )
        return self

    def propagate_to_surface(self, target_surface, allow_negative: bool = True, higher_order: bool | None = None):
        """零重展开：将冻结的 3D 自由空间高斯波束集解析射线推进至任意赋形/目标反射面。"""
        from pogbma.solvers.gbma.virtual_aux import analytically_shift_beams_to_surface

        surf_gb = analytically_shift_beams_to_surface(
            target_surface=target_surface,
            O_aux=self.O_k,
            dirs=self.dirs_k,
            e1=self.e_h_k,
            e2=self.e2_k,
            L_aux=self.L_eff,
            b_aux=self.b_eff,
            c_x_aux=self.coeffs_x,
            c_y_aux=self.coeffs_y,
            k=self.k,
            dual_pol=self.dual_pol,
            allow_negative=allow_negative,
            higher_order=self.higher_order if higher_order is None else bool(higher_order),
        )
        surf_gb.dx_eff = self.dx_eff
        return surf_gb


class SingleBeamExpansion:
    """把馈源本身当作一束高斯波束（b = b_f），适用于窄波束弱边缘照射场景。"""

    mode = "single"

    def __init__(self, feed, reflector: ParabolicReflector, verbose: bool = False,
                 illum: dict | None = None, higher_order: bool = False):
        self.feed = feed
        self.k = float(feed.k)
        self.refl = reflector
        self.verbose = bool(verbose)
        self.higher_order = bool(higher_order)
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
        lm = LocalSurfaceModel(reflector.F, reflector.D, reflector.ox, reflector.oy, self.O)
        to_local = np.stack([lm.xhat, lm.yhat, lm.zhat])
        zi_local = to_local @ self.ax
        pol_local = to_local @ _beam_h_polarization(feed, self.ax, self.ax)

        f0 = float(gff.feed_far_amplitude(feed, 0.0))
        h0 = complex(f0 * np.exp(-1j * self.k * self.d_m) / (self.k * (self.d_m + 1j * self.b)))
        bm = gs.GaussianBeam(self.b, self.d_m, zi_local, pol_local, k=self.k, H0_complex=h0)
        self.beams = [GBBeamEntry(O=self.O, d_m=self.d_m, direction=self.ax, lm=lm,
                                  beam=bm, coef=h0, inside=reflector.inside(self.O))]
        self.batch_solver = BatchChouPathakSolver(self.beams, self.k)
        if self.higher_order:
            self.batch_solver.enable_higher_order(surface=reflector)
        self.max_incidence_deg = float(
            np.degrees(np.arccos(np.clip(abs(self.ax @ lm.zhat), -1.0, 1.0))))

        self.illum = illum if illum is not None else _illumination_stats(feed, reflector)
        if self.verbose:
            print(f"[GBMA] 单束模式: b=b_f={self.b*1e3:.2f} mm, M=1, "
                  f"边缘照度={self.illum['edge_db']:.1f} dB")


class VectorSurfaceGBExpansion:
    """面向任意反射面与任意 3D 复矢量入射场（含交叉/椭圆极化）的通用双极化矢量 GB 展开器。

    直接对目标表面测试点上的 3D 复磁场 H_inc(pts)（由自定义回调 field_fn 提供，或直接从馈源调用）
    执行双极化矢量局域窄光斑展开，并构建 `BatchChouPathakSolver`，零修改即可用于远场或近场 GBMA。
    """

    mode = "vector_surface"

    def __init__(
        self,
        reflector,
        source_pos: np.ndarray,
        k: float,
        field_fn,
        w_spot_lam: float | None = None,
        spacing_ratio: float = 0.85,
        cone_margin: float = 1.15,
        n_beams_min: int = 55,
        reg: float = 1e-7,
        match_mode: str = "H",
        sparse: bool | None = None,
        cutoff_sigma: float = 4.2,
        pol_ref_fn=None,
        dual_pol: bool = True,
    ):
        self.refl = reflector
        self.W = np.asarray(source_pos, dtype=float)
        self.k = float(k)
        self.lam = 2.0 * _PI / self.k
        self.dual_pol = bool(dual_pol)
        self.match_mode = str(match_mode)

        O_c = reflector.center()
        zf_vec = O_c - self.W
        df = float(np.linalg.norm(zf_vec))
        zf_hat = zf_vec / df
        self.ax = zf_hat

        theta_rim = reflector.theta_extent(self.W, zf_hat)
        theta_max = float(theta_rim * cone_margin)

        w_min = float(np.sqrt(4.0 * df / self.k))
        if w_spot_lam is None:
            w_spot = float(np.clip(1.15 * w_min, 3.0 * self.lam, reflector.D / 5.0))
        else:
            w_spot = float(min(float(w_spot_lam) * self.lam, reflector.D / 4.0))
        self.w_spot = w_spot
        dtheta = float((w_spot * spacing_ratio) / df)

        dirs_loc = gff.hex_directions_chou2001(theta_max, dtheta)
        if n_beams_min and len(dirs_loc) < int(n_beams_min):
            ratio = np.sqrt(len(dirs_loc) / float(n_beams_min))
            dtheta *= max(ratio * 0.95, 0.2)
            dirs_loc = gff.hex_directions_chou2001(theta_max, dtheta)
        dirs_glob = gff.rotate_to_global(dirs_loc, zf_hat)

        test_loc = gff.hex_directions_chou2001(theta_max, dtheta * 0.55)
        S_test_all = gff.rotate_to_global(test_loc, zf_hat)

        pts_test, valid_t = [], []
        for i, d_t in enumerate(S_test_all):
            O_t = reflector.hit_ray(self.W, d_t)
            if O_t is not None:
                pts_test.append(O_t)
                valid_t.append(i)
        pts_test = np.asarray(pts_test, dtype=float)
        S_test = S_test_all[valid_t]
        H_target = np.asarray(field_fn(pts_test), dtype=np.complex128)

        pts_loc = reflector.frame.point_to_local(pts_test)
        _, nrm_test, _ = reflector.surface_frame_global(pts_loc[:, 0], pts_loc[:, 1])

        O_list, d_list, dm_list, lm_list = [], [], [], []
        for d in dirs_glob:
            O = reflector.hit_ray(self.W, d)
            if O is None:
                continue
            O_list.append(O)
            d_list.append(d)
            dm_list.append(float(np.linalg.norm(O - self.W)))
            lm_list.append(reflector.local_model(O))

        O_k = np.asarray(O_list, dtype=float)
        dirs_k = np.asarray(d_list, dtype=float)
        d_m_k = np.asarray(dm_list, dtype=float)
        M_b = len(O_k)

        pol_ref = pol_ref_fn(dirs_k) if pol_ref_fn is not None else None
        e1_k, e2_k, dirs_k = build_beam_pol_basis(dirs_k, pol_ref)

        Q0_arr = (1.0 / d_m_k) - 1j * (2.0 / (self.k * w_spot * w_spot))
        invQ_arr = 1.0 / Q0_arr
        L_arr = np.real(invQ_arr)
        b_arr = np.imag(invQ_arr)

        use_sparse = (M_b > 220) if sparse is None else bool(sparse)
        if self.dual_pol:
            c_x, c_y, stats = fit_local_vector_gb_beams(
                O_k, dirs_k, e1_k, e2_k, L_arr, b_arr, self.k,
                pts_test, H_target, normals_test=nrm_test,
                match_mode=self.match_mode, sparse=use_sparse,
                cutoff_radius=float(cutoff_sigma) * w_spot, reg=reg,
            )
            self.lsq_rel_err = stats["lsq_rel_err"]
            self.h_rel_err = stats["h_rel_err"]
            self.j_rel_err = stats["j_rel_err"]
            self.cx_power_ratio_db = stats["cx_power_ratio_db"]
            self.cg_iters = stats["cg_iters"]
        else:
            # 标量单极化对照模式：仅将 H_target 投影到测试点局部主极化基 e1_test
            pol_t_ref = pol_ref_fn(S_test) if pol_ref_fn is not None else None
            e1_t, _, _ = build_beam_pol_basis(S_test, pol_t_ref)
            H_scalar = np.sum(H_target * e1_t, axis=-1)
            Psi = np.zeros((len(pts_test), M_b), dtype=np.complex128)
            for j in range(M_b):
                lm = lm_list[j]
                Rl = np.stack([lm.xhat, lm.yhat, lm.zhat])
                bm_u = gs.GaussianBeam(b_arr[j], L_arr[j], Rl @ dirs_k[j], Rl @ e1_k[j],
                                       k=self.k, H0_complex=1.0 + 0.0j)
                H_j = bm_u.H(lm.to_local(pts_test)) @ Rl
                Psi[:, j] = np.sum(H_j * e1_t, axis=-1)
            if reg > 0.0:
                scale = np.linalg.norm(Psi) / np.sqrt(max(Psi.size, 1))
                G = Psi.conj().T @ Psi
                G.flat[:: M_b + 1] += reg * (scale * scale)
                c_x = np.linalg.solve(G, Psi.conj().T @ H_scalar)
            else:
                c_x, *_ = np.linalg.lstsq(Psi, H_scalar, rcond=None)
            c_y = np.zeros(M_b, dtype=np.complex128)
            self.lsq_rel_err = float(np.linalg.norm(Psi @ c_x - H_scalar) / max(np.linalg.norm(H_scalar), 1e-30))
            self.h_rel_err = self.lsq_rel_err
            self.j_rel_err = None
            self.cx_power_ratio_db = -400.0
            self.cg_iters = 0

        beams = []
        for O, d_m, d, lm, e1, L_eff, b_eff, cx, cy in zip(
            O_k, d_m_k, dirs_k, lm_list, e1_k, L_arr, b_arr, c_x, c_y
        ):
            Rl = np.stack([lm.xhat, lm.yhat, lm.zhat])
            bm = gs.GaussianBeam(
                b_eff, L_eff, Rl @ d, Rl @ e1,
                k=self.k, H0_complex=complex(cx), H0_y_complex=complex(cy),
            )
            beams.append(GBBeamEntry(O, d_m, d, lm, bm, complex(cx), reflector.inside(O)))

        self.beams = beams
        self.coeffs_x = c_x
        self.coeffs_y = c_y
        self.batch_solver = BatchChouPathakSolver(beams, self.k)
        self.dtheta_deg = float(np.rad2deg(dtheta))
        self.n_test = len(pts_test)


def build_gbma_expansion(feed, cfg, verbose: bool = True, higher_order: bool | None = None):
    """构建并返回 GBMA 展开对象（多切面扫描只需构建一次）。"""
    refl = ParabolicReflector(cfg.F, cfg.D, cfg.offset_x, cfg.offset_y)
    illum = _illumination_stats(feed, refl)
    ho_flag = bool(getattr(cfg, "gbma_higher_order", False)) if higher_order is None else bool(higher_order)

    mode = str(getattr(cfg, "gbma_beam_mode", "multi")).strip().lower()
    if mode == "auto":
        ratio_lim = float(getattr(cfg, "gbma_single_ratio", 0.25))
        rim_lim = float(getattr(cfg, "gbma_single_rim_db", -25.0))
        single_ok = (illum["ratio"] <= ratio_lim) and (illum["edge_db"] <= rim_lim)
        mode = "single" if single_ok else "hex_fft"
    elif mode not in ("single", "multi", "hex_fft"):
        raise ValueError(f"gbma_beam_mode 只能是 'auto'/'single'/'multi'/'hex_fft'，当前为 {mode!r}")

    if mode == "single":
        return SingleBeamExpansion(feed, refl, verbose=verbose, illum=illum, higher_order=ho_flag)
    if mode == "hex_fft":
        return HexFFTSingleGBExpansion(
            feed,
            refl,
            w_scale=float(getattr(cfg, "gbma_hex_w_scale", 0.58)),
            w_spot_lam=float(getattr(cfg, "gbma_hex_w_spot_lam", 0.0)),
            spacing_ratio=float(getattr(cfg, "gbma_hex_spacing_ratio", 0.85)),
            reg_rel=float(getattr(cfg, "gbma_hex_reg", 1e-5)),
            dual_pol=bool(getattr(cfg, "gbma_dual_pol", True)),
            higher_order=ho_flag,
            verbose=verbose,
        ).build()
    return FarFieldGBExpansion(
        feed,
        refl,
        w_rel=getattr(cfg, "gbma_w_rel", 0.25),
        cone_margin=getattr(cfg, "gbma_cone_margin", 1.15),
        n_beams_min=getattr(cfg, "gbma_n_beams_min", 55),
        reg=getattr(cfg, "gbma_reg", 1e-8),
        verbose=verbose,
        higher_order=ho_flag,
    ).build()


def compute_gbma_far_field(expansion, theta_deg, phi_deg: float,
                           origin: np.ndarray | None = None):
    """张量向量化逐点精确 GBMA，返回归一化远场 (E_far, H_far)（watt^(1/2)）。"""
    S, _, _ = spherical_hats(theta_deg, phi_deg)
    if origin is None:
        origin = np.zeros(3)
    k = expansion.k
    batch = expansion.batch_solver

    P_glob = batch.evaluate_all_beams(S)
    phase_shift = np.exp(1j * k * ((batch.O - origin[None, :]) @ S.T))
    E_far = np.einsum("mn,mni->ni", phase_shift, P_glob)
    H_far = np.cross(S, E_far)
    return E_far, H_far


def _lagrange8_1d(vals: np.ndarray, idx_f: np.ndarray) -> np.ndarray:
    """8 点（7 阶）等距向量化拉格朗日插值：沿 vals (N_grid, C) 第 0 轴在浮点索引 idx_f (N_out,) 处求值。"""
    i0 = np.floor(idx_f).astype(np.int64) - 3
    t = idx_f - np.floor(idx_f)
    offs = np.arange(-3, 5, dtype=float)
    bary = np.array([
        -1.0 / 5040.0, 1.0 / 720.0, -1.0 / 240.0, 1.0 / 144.0,
        -1.0 / 144.0, 1.0 / 240.0, -1.0 / 720.0, 1.0 / 5040.0,
    ], dtype=float)
    diff = t[:, None] - offs[None, :]
    exact = np.abs(diff) < 1e-14
    any_ex = np.any(exact, axis=1)
    w = bary[None, :] / np.where(exact, 1.0, diff)
    w /= np.sum(w, axis=1, keepdims=True)
    if np.any(any_ex):
        w[any_ex] = exact[any_ex].astype(float)
    ii = i0[:, None] + np.arange(8, dtype=np.int64)[None, :]
    return np.einsum("nj,njc->nc", w, vals[ii])


def _reconstruct_fpo_gbma_1d_nufft(
    O_rel: np.ndarray,
    P_coarse: np.ndarray,
    k: float,
    th_arr: np.ndarray,
    phi_deg: float,
    u_coarse: np.ndarray,
    W_interp: np.ndarray,
    oversample_space: float = 4.0,
) -> np.ndarray:
    """1D 零排序 CSC 高斯网格化 NUFFT + 8 点拉格朗日插值快速远场相位合成（O((M + N_fft log N_fft) * 3K)）。

    将轴向慢变相位 exp(j k (z_m - z_mid) cos(theta_q)) 吸收到 K 个 Chebyshev 粗节点包络中，
    余下的横向 1D 非均匀傅里叶求和 sum_m exp(j k u_m sin(theta_n)) P_tilde[m, q, c]
    通过 Greengard-Lee 1D 高斯展宽 + 1D FFT + 8 点拉格朗日插值完成，消除 M×N 复指数运算（精度 < -112 dB）。
    """
    M, K, _ = P_coarse.shape
    N = th_arr.size
    phi_r = np.deg2rad(float(phi_deg))
    cphi, sphi = np.cos(phi_r), np.sin(phi_r)

    u_m = O_rel[:, 0] * cphi + O_rel[:, 1] * sphi
    z_m = O_rel[:, 2]
    z_mid = 0.5 * (float(np.min(z_m)) + float(np.max(z_m)))
    u_mid = 0.5 * (float(np.min(u_m)) + float(np.max(u_m)))
    u_rel = u_m - u_mid
    z_rel = z_m - z_mid

    th_r = np.deg2rad(th_arr)
    s_fine = np.sin(th_r)
    c_fine = np.cos(th_r)
    s_mid = 0.5 * (float(np.min(s_fine)) + float(np.max(s_fine)))
    s_rel = s_fine - s_mid
    c_coarse = np.sqrt(np.maximum(1.0 - u_coarse ** 2, 0.0))

    ph_zu = np.exp(1j * k * (z_rel[:, None] * c_coarse[None, :] + (u_rel * s_mid)[:, None]))
    P_tilde = (P_coarse * ph_zu[:, :, None]).reshape(M, 3 * K)

    R_u = max(float(np.max(np.abs(u_rel))), 1e-6)
    omega_max = max(float(np.max(np.abs(k * s_rel))), 1e-6)
    L_u = float(oversample_space) * (2.0 * R_u)
    r_max = int(np.ceil(omega_max * L_u / (2.0 * _PI))) + 6
    N_fft = int(_fft_next_fast_len(max(128, 6 * r_max + 32)))
    m_sp = 6
    tau = m_sp / (2.0 * np.sqrt(3.0) * _PI)

    x_pos = (u_rel / L_u) * N_fft
    j0 = np.rint(x_pos).astype(np.int64)
    dx = x_pos - j0
    offs = np.arange(-m_sp, m_sp + 1, dtype=np.int64)
    n_taps = 2 * m_sp + 1
    inv_4tau = 1.0 / (4.0 * tau)
    e1 = np.exp(-(dx * dx) * inv_4tau)
    e2 = np.exp((2.0 * dx) * inv_4tau)
    e3 = np.exp(-(offs.astype(float) ** 2) * inv_4tau)

    w_sp = np.empty((M, n_taps), dtype=float)
    w_sp[:, m_sp] = e1 * e3[m_sp]
    p_pos = np.ones(M, dtype=float)
    p_neg = np.ones(M, dtype=float)
    inv_e2 = 1.0 / e2
    for d in range(1, m_sp + 1):
        p_pos *= e2
        p_neg *= inv_e2
        w_sp[:, m_sp + d] = e1 * p_pos * e3[m_sp + d]
        w_sp[:, m_sp - d] = e1 * p_neg * e3[m_sp - d]

    bins = np.mod(j0[:, None] + offs[None, :], N_fft).astype(np.int32)
    indptr = np.arange(0, (M + 1) * n_taps, n_taps, dtype=np.int32)
    S_csc = sp.csc_matrix((w_sp.ravel(), bins.ravel(), indptr), shape=(N_fft, M), copy=False)
    G_grid = S_csc.dot(P_tilde)

    F_fft = np.fft.ifft(G_grid, axis=0) * N_fft
    r_idx = np.arange(-r_max, r_max + 1, dtype=np.int64)
    Omega_r = (2.0 * _PI / N_fft) * r_idx
    deconv = np.exp(tau * (Omega_r ** 2)) / np.sqrt(4.0 * _PI * tau)
    F_band = F_fft[np.mod(r_idx, N_fft)] * deconv[:, None]

    r_fine = (k * s_rel) * (L_u / (2.0 * _PI)) + r_max
    E_kc = _lagrange8_1d(F_band, r_fine).reshape(N, K, 3)

    E_far = np.einsum("nq,nqc->nc", W_interp, E_kc)
    E_far *= np.exp(1j * k * (u_mid * s_fine + z_mid * c_fine))[:, None]
    return E_far


def _reconstruct_farfield_subset(
    O_rel_sub: np.ndarray,
    P_sub: np.ndarray,
    k: float,
    th_arr: np.ndarray,
    phi_deg: float,
    S_fine: np.ndarray,
    c_fine: np.ndarray,
    delta_u: float,
    delta_c: float,
    u_coarse: np.ndarray,
    W_interp: np.ndarray,
) -> np.ndarray:
    """将子集波束粗节点包络 P_sub (M_sub, K_sub, 3) 合成到 N 个细角度远场（自动择优 1D-NUFFT 或交换次序 GEMM）。"""
    M_sub, K_sub, _ = P_sub.shape
    N = th_arr.size
    if M_sub == 0:
        return np.zeros((N, 3), dtype=np.complex128)

    z_half_sub = 0.5 * (float(np.max(O_rel_sub[:, 2])) - float(np.min(O_rel_sub[:, 2])))
    n_nyq_z_sub = (k * z_half_sub * delta_c) / _PI

    use_nufft = False
    if (M_sub * N > 60_000) and bool(np.all(c_fine >= 0.0)) and (2.5 * n_nyq_z_sub + 8.0 <= K_sub):
        phi_r = np.deg2rad(float(phi_deg))
        u_m = O_rel_sub[:, 0] * np.cos(phi_r) + O_rel_sub[:, 1] * np.sin(phi_r)
        R_u = 0.5 * (float(np.max(u_m)) - float(np.min(u_m)))
        r_max_est = int(np.ceil((k * 0.5 * delta_u) * (4.0 * 2.0 * max(R_u, 1e-6)) / (2.0 * _PI))) + 6
        if 6 * r_max_est + 32 <= 16_384:
            use_nufft = True

    if use_nufft:
        return _reconstruct_fpo_gbma_1d_nufft(
            O_rel_sub, P_sub, k, th_arr, phi_deg, u_coarse, W_interp, oversample_space=4.0
        )

    m_chunk = max(128, int(2_000_000 // max(N, 1)))
    E_kc = np.zeros((N, 3 * K_sub), dtype=np.complex128)
    P_flat = P_sub.reshape(M_sub, 3 * K_sub)
    for m0 in range(0, M_sub, m_chunk):
        m1 = min(m0 + m_chunk, M_sub)
        ph = np.exp(1j * k * (O_rel_sub[m0:m1] @ S_fine.T))
        E_kc += np.matmul(ph.T, P_flat[m0:m1])
    return np.einsum("nq,nqc->nc", W_interp, E_kc.reshape(N, K_sub, 3))


def _reconstruct_lowrank_1d_nufft(
    O_rel_sub: np.ndarray,
    W_sp: np.ndarray,
    V_ang: np.ndarray,
    sig_rel: np.ndarray,
    k: float,
    th_arr: np.ndarray,
    phi_deg: float,
    S_fine: np.ndarray,
    c_fine: np.ndarray,
    delta_u: float,
    delta_c: float,
    W_interp: np.ndarray,
    oversample_space: float = 4.0,
) -> np.ndarray:
    """低秩空间-角度分离内区模态的自适应轴向阶数 1D-NUFFT / 交换次序 GEMM 快速合成。

    将每个空间模态 l 的轴向相位 exp(j k Δz_m c_n) 按严格 Jacobi-Anger 奇异值加权界分解为 P_z(l) 阶
    Chebyshev 通道，一次性通过共享高斯展宽矩阵的批量 1D-NUFFT 合成全部通道，彻底免去 (M_int, K, 3)
    中间大张量分配，在宽角与大阵列场景下较常规 3K 路 NUFFT 再压缩 3~6× 通道数。
    """
    M_sub, r_tot = W_sp.shape
    N = th_arr.size
    if M_sub == 0 or r_tot == 0:
        return np.zeros((N, 3), dtype=np.complex128)

    # 先将极小的角度模态 V_ang (r_tot, K_int, 3) 插值到 N 个细角度点（< 0.3 ms）
    V_fine = np.einsum("nq,rqc->rnc", W_interp, V_ang)

    # 小规模直接走 r_tot 路交换次序 GEMM（零轴向展开）
    z_m = O_rel_sub[:, 2]
    z_min, z_max = float(np.min(z_m)), float(np.max(z_m))
    z_mid = 0.5 * (z_min + z_max)
    z_half = 0.5 * (z_max - z_min)
    alpha_z = 0.5 * float(k) * z_half * float(delta_c)

    phi_r = np.deg2rad(float(phi_deg))
    cphi, sphi = np.cos(phi_r), np.sin(phi_r)
    u_m = O_rel_sub[:, 0] * cphi + O_rel_sub[:, 1] * sphi
    u_min_m, u_max_m = float(np.min(u_m)), float(np.max(u_m))
    u_mid = 0.5 * (u_min_m + u_max_m)
    R_u = max(0.5 * (u_max_m - u_min_m), 1e-6)
    r_max_est = int(np.ceil((float(k) * 0.5 * float(delta_u)) * (float(oversample_space) * 2.0 * R_u) / (2.0 * _PI))) + 6

    use_nufft = (
        (M_sub * N > 50_000)
        and bool(np.all(c_fine >= 0.0))
        and (6 * r_max_est + 32 <= 16_384)
    )
    if not use_nufft:
        m_chunk = max(128, int(2_000_000 // max(N, 1)))
        F_modes = np.zeros((N, r_tot), dtype=np.complex128)
        for m0 in range(0, M_sub, m_chunk):
            m1 = min(m0 + m_chunk, M_sub)
            ph = np.exp(1j * float(k) * (O_rel_sub[m0:m1] @ S_fine.T))
            F_modes += np.matmul(ph.T, W_sp[m0:m1])
        return np.einsum("nr,rnc->nc", F_modes, V_fine)

    c_min, c_max = float(np.min(c_fine)), float(np.max(c_fine))
    c_mid = 0.5 * (c_min + c_max)
    pz_list = [_adaptive_axial_order(alpha_z, float(sig_rel[l]), tol=3e-6, max_order=24) for l in range(r_tot)]
    n_ch_tot = int(sum(pz_list))

    # 缓存各阶数 P_z 对应的 Chebyshev 节点与重心权矩阵
    cheb_c_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for pz in set(pz_list):
        if pz <= 1 or (c_max - c_min) <= 1e-14:
            cheb_c_cache[pz] = (np.array([c_mid], dtype=float), np.ones((N, 1), dtype=float))
        else:
            cheb_c_cache[pz] = _chebyshev_barycentric_matrix(c_fine, c_min, c_max, pz)

    u_rel = u_m - u_mid
    z_rel = z_m - z_mid
    th_r = np.deg2rad(th_arr)
    s_fine = np.sin(th_r)
    s_mid = 0.5 * (float(np.min(s_fine)) + float(np.max(s_fine)))
    s_rel = s_fine - s_mid
    ph_u_base = np.exp(1j * float(k) * (u_rel * s_mid))

    C_mat = np.empty((M_sub, n_ch_tot), dtype=np.complex128)
    ph_z_cache: dict[int, np.ndarray] = {}
    col = 0
    for l, pz in enumerate(pz_list):
        ph_z = ph_z_cache.get(pz)
        if ph_z is None:
            c_nodes, _ = cheb_c_cache[pz]
            ph_z = np.exp(1j * float(k) * (z_rel[:, None] * c_nodes[None, :])) * ph_u_base[:, None]
            ph_z_cache[pz] = ph_z
        C_mat[:, col : col + pz] = W_sp[:, l : l + 1] * ph_z
        col += pz

    # 共享单次 CSC 高斯展宽矩阵 + 批量 1D-FFT + 8 点拉格朗日插值
    omega_max = max(float(np.max(np.abs(float(k) * s_rel))), 1e-6)
    L_u = float(oversample_space) * (2.0 * R_u)
    r_max = int(np.ceil(omega_max * L_u / (2.0 * _PI))) + 6
    N_fft = int(_fft_next_fast_len(max(128, 6 * r_max + 32)))
    m_sp = 6
    tau = m_sp / (2.0 * np.sqrt(3.0) * _PI)

    x_pos = (u_rel / L_u) * N_fft
    j0 = np.rint(x_pos).astype(np.int64)
    dx = x_pos - j0
    offs = np.arange(-m_sp, m_sp + 1, dtype=np.int64)
    n_taps = 2 * m_sp + 1
    inv_4tau = 1.0 / (4.0 * tau)
    e1 = np.exp(-(dx * dx) * inv_4tau)
    e2 = np.exp((2.0 * dx) * inv_4tau)
    e3 = np.exp(-(offs.astype(float) ** 2) * inv_4tau)

    w_sp = np.empty((M_sub, n_taps), dtype=float)
    w_sp[:, m_sp] = e1 * e3[m_sp]
    p_pos = np.ones(M_sub, dtype=float)
    p_neg = np.ones(M_sub, dtype=float)
    inv_e2 = 1.0 / e2
    for d in range(1, m_sp + 1):
        p_pos *= e2
        p_neg *= inv_e2
        w_sp[:, m_sp + d] = e1 * p_pos * e3[m_sp + d]
        w_sp[:, m_sp - d] = e1 * p_neg * e3[m_sp - d]

    bins = np.mod(j0[:, None] + offs[None, :], N_fft).astype(np.int32)
    indptr = np.arange(0, (M_sub + 1) * n_taps, n_taps, dtype=np.int32)
    S_csc = sp.csc_matrix((w_sp.ravel(), bins.ravel(), indptr), shape=(N_fft, M_sub), copy=False)
    G_grid = S_csc.dot(C_mat)

    F_fft = np.fft.ifft(G_grid, axis=0) * N_fft
    r_idx = np.arange(-r_max, r_max + 1, dtype=np.int64)
    Omega_r = (2.0 * _PI / N_fft) * r_idx
    deconv = np.exp(tau * (Omega_r ** 2)) / np.sqrt(4.0 * _PI * tau)
    F_band = F_fft[np.mod(r_idx, N_fft)] * deconv[:, None]
    r_fine = (float(k) * s_rel) * (L_u / (2.0 * _PI)) + r_max
    F_ch = _lagrange8_1d(F_band, r_fine)  # (N, n_ch_tot)

    E_int = np.zeros((N, 3), dtype=np.complex128)
    col = 0
    for l, pz in enumerate(pz_list):
        _, W_c = cheb_c_cache[pz]
        if pz == 1:
            f_l = F_ch[:, col]
        else:
            f_l = np.sum(W_c * F_ch[:, col : col + pz], axis=1)
        E_int += f_l[:, None] * V_fine[l]
        col += pz
    E_int *= np.exp(1j * float(k) * (u_mid * s_fine + z_mid * c_fine))[:, None]
    return E_int


def compute_fpo_gbma_far_field(expansion, theta_deg, phi_deg: float,
                               n_cheb_nodes: int = 0,
                               origin: np.ndarray | None = None,
                               split_interior_edge: bool = True,
                               edge_sigma: float = 3.5,
                               use_lowrank_interior: bool = True):
    """FPO 相位剥离 + 内/外区双通道低秩分离 Chebyshev + 1D-NUFFT / 交换次序 BLAS GEMM 加速远场 GBMA。

    默认 n_cheb_nodes=0 按扫描方向余弦跨度 Δu、轴向起伏 Δcosθ 与最大波束光斑半径自适应确定节点数；
    当 split_interior_edge=True 且 M >= 128 时：
    - 通道 1（纯内区波束）：自动启用 2D Chebyshev QR 锚点空间-角度低秩分离（use_lowrank_interior=True，
      带 16 点独立校核护栏），将内区求值从 O(M_int*K_int) 降至 O(N_anc*K_int) 并按 Jacobi-Anger 界自适应
      压缩轴向 1D-NUFFT 通道数；
    - 通道 2（边缘/光环/逃逸波束）：采用零 Cardano 切线初值牛顿鞍点求解完整 Chou-Pathak 反射+边缘衍射，
      两条通道独立合成后叠加。
    """
    th_arr = np.asarray(theta_deg, dtype=float)
    S_fine, _, _ = spherical_hats(th_arr, phi_deg)
    if origin is None:
        origin = np.zeros(3)
    k = expansion.k
    batch = expansion.batch_solver

    th_r = np.deg2rad(th_arr)
    u_fine = np.sin(th_r)
    c_fine = np.cos(th_r)
    u_min, u_max = float(np.min(u_fine)), float(np.max(u_fine))
    delta_u = max(abs(u_max - u_min), 1e-6)
    delta_c = max(float(np.max(c_fine)) - float(np.min(c_fine)), 0.0)

    O_rel = batch.O - origin[None, :]
    M = batch.M
    N = th_arr.size
    z_half = 0.5 * (float(np.max(O_rel[:, 2])) - float(np.min(O_rel[:, 2]))) if M > 0 else 0.0
    n_nyq_z = (k * z_half * delta_c) / _PI

    if int(n_cheb_nodes) <= 0:
        w_eff = float(np.max(batch.w_beam)) if M > 0 else 0.0
        n_nyq_u = (k * (2.5 * w_eff) / _PI) * delta_u
        K = max(16, int(np.ceil(1.85 * (n_nyq_u + n_nyq_z))) + 7)
    else:
        K = int(n_cheb_nodes)

    if K >= N:
        E_far, H_far = compute_gbma_far_field(expansion, th_arr, phi_deg, origin=origin)
        return E_far, H_far, int(N)

    neg_only = bool(np.any(th_arr < 0) and not np.any(th_arr > 0))
    batch.last_int_lowrank = False
    batch.last_int_rank = 0

    # 双通道分流：纯内区波束（通道 1，稀疏奇数节点 K_int + 低秩分离）+ 边缘/光环/逃逸波束（通道 2，全节点 K，完整 Chou-Pathak）
    if split_interior_edge and int(n_cheb_nodes) <= 0 and M >= 128 and K > 12:
        margin_norm = float(edge_sigma) * batch.w_beam / np.maximum(batch.a_rim, 1e-12)
        thresh_rho = np.maximum(1.0 - margin_norm, 0.0)
        cand_mask = batch.rho0 < thresh_rho
        n_cand = int(np.sum(cand_mask))
        if n_cand >= 64:
            idx_cand = np.where(cand_mask)[0]
            w_eff_int = float(np.max(batch.w_beam[idx_cand]))
            # 按复高斯包络 exp(-A^2(1+jg)(x-x0)^2) 的精确 Bernstein-Chebyshev 阶数确定 K_int，
            # 显式计入离焦/赋形引起的反射波前啁啾因子 g = |Re(a)/Im(a)|（聚焦抛物面 g≈0，离焦/赋形面自动增密）
            th_mid = float(np.rad2deg(np.arcsin(np.clip(0.5 * (u_min + u_max), -1.0, 1.0))))
            if neg_only:
                th_mid = -abs(th_mid)
            S_mid, _, _ = spherical_hats(np.array([th_mid]), phi_deg)
            Sz_mid = (batch.Rl[idx_cand, 2, :] @ S_mid[0])[:, None]
            dz_mid = Sz_mid - batch._c33[idx_cand]
            a0_0 = dz_mid * batch._half_k1[idx_cand] + batch._qxx_half[idx_cand]
            a1_0 = dz_mid * batch._half_k2[idx_cand] + batch._qyy_half[idx_cand]
            if batch.higher_order and (batch._ho_cache is not None):
                a0_0, a1_0, *_ = renormalize_quadratic_quartic(
                    a0_0, a1_0, batch._cc_0[idx_cand], dz_mid, k, batch._ho_cache, b_idx=idx_cand
                )
            g_int = float(np.max(np.maximum(
                np.abs(a0_0.real) / np.maximum(np.abs(a0_0.imag), 1e-12),
                np.abs(a1_0.real) / np.maximum(np.abs(a1_0.imag), 1e-12),
            )))
            A_int = 0.25 * k * w_eff_int * delta_u * float(np.sqrt(1.0 + g_int * g_int))
            ho_pad = 4 if (batch.higher_order and batch._ho_cache is not None) else 0
            K_int = max(11, int(np.ceil(6.0 * A_int)) + (3 if g_int > 0.1 else 1) + ho_pad)
            # 若通道 1 将走非低秩 1D-NUFFT 且轴向带宽允许在 K_int < K-1 内启用 NUFFT，则对齐 NUFFT 最小节点下界
            if (not use_lowrank_interior or n_cand < 400) and (n_cand * N > 60_000) and bool(np.all(c_fine >= 0.0)):
                z_half_int = 0.5 * (
                    float(np.max(O_rel[idx_cand, 2])) - float(np.min(O_rel[idx_cand, 2]))
                )
                n_nyq_z_int = (k * z_half_int * delta_c) / _PI
                k_nufft_min = int(np.ceil(2.5 * n_nyq_z_int)) + 8
                if k_nufft_min < K - 1:
                    K_int = max(K_int, k_nufft_min)
            # 对称跨零扫描时取奇数节点，保证主瓣轴向 θ=0° 精确落在一个 Chebyshev 节点上
            if (u_min < 0.0 < u_max) and (K_int % 2 == 0):
                K_int += 1

            if K_int < K - 1:
                u_ci, W_ci = _chebyshev_barycentric_matrix(u_fine, u_min, u_max, K_int)
                th_ci = np.rad2deg(np.arcsin(np.clip(u_ci, -1.0, 1.0)))
                if neg_only:
                    th_ci = -np.abs(th_ci)
                S_ci, _, _ = spherical_hats(th_ci, phi_deg)

                lr_res = (
                    batch.evaluate_interior_lowrank(S_ci, idx_cand, edge_sigma=edge_sigma)
                    if use_lowrank_interior and n_cand >= 400
                    else None
                )
                if lr_res is not None:
                    W_sp, V_ang, sig_rel, idx_pure, idx_esc = lr_res
                    batch.last_int_lowrank = True
                    batch.last_int_rank = int(W_sp.shape[1])
                    E_int = _reconstruct_lowrank_1d_nufft(
                        O_rel[idx_pure], W_sp, V_ang, sig_rel, k, th_arr, phi_deg,
                        S_fine, c_fine, delta_u, delta_c, W_ci,
                    )
                else:
                    P_int, idx_pure, idx_esc = batch.evaluate_interior_pr_subset(
                        S_ci, idx_cand, edge_sigma=edge_sigma
                    )
                    E_int = _reconstruct_farfield_subset(
                        O_rel[idx_pure], P_int, k, th_arr, phi_deg,
                        S_fine, c_fine, delta_u, delta_c, u_ci, W_ci,
                    )

                idx_init_edge = np.where(~cand_mask)[0]
                if idx_esc.size > 0:
                    idx_edge = np.concatenate([idx_init_edge, idx_esc])
                else:
                    idx_edge = idx_init_edge

                u_ce, W_ce = _chebyshev_barycentric_matrix(u_fine, u_min, u_max, K)
                th_ce = np.rad2deg(np.arcsin(np.clip(u_ce, -1.0, 1.0)))
                if neg_only:
                    th_ce = -np.abs(th_ce)
                S_ce, _, _ = spherical_hats(th_ce, phi_deg)

                P_edge = batch.evaluate_all_beams(
                    S_ce, skip_interior_edge=(idx_esc.size > 0), edge_sigma=edge_sigma, beam_idx=idx_edge
                )
                batch.last_edge_pair_ratio = batch.last_edge_pair_ratio * (float(idx_edge.size) / float(M))
                batch.last_n_interior = int(idx_pure.size)
                batch.last_k_int = int(K_int)

                E_edge = _reconstruct_farfield_subset(
                    O_rel[idx_edge], P_edge, k, th_arr, phi_deg,
                    S_fine, c_fine, delta_u, delta_c, u_ce, W_ce,
                )

                E_far = E_int + E_edge
                H_far = _cross3(S_fine, E_far)
                return E_far, H_far, K

    u_coarse, W_interp = _chebyshev_barycentric_matrix(u_fine, u_min, u_max, K)
    th_coarse = np.rad2deg(np.arcsin(np.clip(u_coarse, -1.0, 1.0)))
    if neg_only:
        th_coarse = -np.abs(th_coarse)
    S_coarse, _, _ = spherical_hats(th_coarse, phi_deg)

    batch.last_n_interior = 0
    batch.last_k_int = 0
    P_coarse = batch.evaluate_all_beams(S_coarse, edge_sigma=edge_sigma)
    E_far = _reconstruct_farfield_subset(
        O_rel, P_coarse, k, th_arr, phi_deg,
        S_fine, c_fine, delta_u, delta_c, u_coarse, W_interp,
    )
    H_far = _cross3(S_fine, E_far)
    return E_far, H_far, K
