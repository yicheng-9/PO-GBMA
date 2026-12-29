"""近场（菲涅耳区）高斯波束分析法（GBMA）与近场 FPO-GBMA 求解器（Chou 1997/2001）。

性能与精度优化：
1. 原生支持双极化无散矢量高斯波束 `(H0_x, H0_y)` 与带符号主曲率 `(kappa1, kappa2)`；
2. **二维逐对 `(m, k)` 内区边缘剪枝**：打破原先按整行 `max_k` 判断导致宽扫描下 0% 剪枝的瓶颈，
   对内区波束的内部镜面反射点与远区可忽略贡献点精确跳过边缘绕射；
3. **活动掩码阻尼复牛顿迭代（Active-Mask Newton）**：每轮仅在未收敛元素 `|D| >= 1e-12` 上继续迭代，
   消除已收敛元素白跑 12 轮复三角函数计算的开销，典型提速 4–12× 且保持机器级收敛精度；
4. 支持 `include_nf_term` 补齐 GRASP §4.2.1.2 完整近场 `1/(jkR)` 项（适合紧凑毫米波准光近距镜）；
5. 近场 1D/2D FPO-GBMA 支持 `n_cheb_nodes <= 0` 按波束光斑空间带宽自动确定 Chebyshev 节点数。
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import math
import os
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import wofz

from pogbma.solvers.po.fpo_solver import _chebyshev_barycentric_matrix
from pogbma.solvers.gbma import gb_single as gs
from pogbma.solvers.gbma.farfield import (
    _cross3,
    _solve_edge_saddle_active,
)

try:
    from numba import njit as _nb_njit, prange as _nb_prange, set_num_threads as _nb_set_threads, config as _nb_config
    _HAS_NUMBA = True
    _NUMBA_MAX_THREADS = int(_nb_config.NUMBA_NUM_THREADS)
except Exception:
    _HAS_NUMBA = False
    _NUMBA_MAX_THREADS = 1

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except Exception:
    _threadpool_limits = None

_PI = np.pi
_SQRT2PI = np.sqrt(2.0 * np.pi)
_SQRTPI = np.sqrt(np.pi)


class _NullContext:
    def __enter__(self):
        return None
    def __exit__(self, *args):
        return False


def _single_thread_blas_ctx():
    """在 Python ThreadPoolExecutor 内压制 OpenBLAS/MKL 内部线程，防止 N×N 线程过载抖动。"""
    if _threadpool_limits is not None:
        return _threadpool_limits(limits=1)
    return _NullContext()


def resolve_num_workers(n_workers: int = 0, default_cap: int = 8) -> int:
    """统一解析并行线程数：显式 n_workers > 环境变量 POGBMA_NUM_THREADS > 自动核数上限。"""
    if int(n_workers) > 0:
        return int(n_workers)
    env_val = os.environ.get("POGBMA_NUM_THREADS", "").strip()
    if env_val:
        try:
            parsed = int(env_val)
            if parsed >= 1:
                return parsed
        except ValueError:
            pass
    return max(1, min(int(default_cap), int(os.cpu_count() or 1)))


if _HAS_NUMBA:
    @_nb_njit(parallel=True, fastmath=False, cache=True)
    def _numba_fused_wx_wy_phase_1(
        xs, ys, z_obs, k, O_b, Pe6, kx_lo, kx_hi, Wx, Wy, E_re, E_im, thr2_row, thr2_pix,
    ):
        """零大内存全融合核（单场 E：Wx + Wy + 球面相位一步直达，单缓存行 Pe6 (M_a, Ky, Kx, 6) + 精确零节点跳算）。"""
        M_a = O_b.shape[0]
        Nx = xs.shape[0]
        Ny = ys.shape[0]
        Ky = Wy.shape[1]
        for ix in _nb_prange(Nx):
            x = xs[ix]
            px_r0 = np.empty(Ky, dtype=np.float64); px_i0 = np.empty(Ky, dtype=np.float64)
            px_r1 = np.empty(Ky, dtype=np.float64); px_i1 = np.empty(Ky, dtype=np.float64)
            px_r2 = np.empty(Ky, dtype=np.float64); px_i2 = np.empty(Ky, dtype=np.float64)
            nz_ky = np.empty(Ky, dtype=np.int32)
            for b in range(M_a):
                row_max2 = 0.0
                n_nz = 0
                for ky in range(Ky):
                    lo = kx_lo[b, ky]
                    hi = kx_hi[b, ky]
                    if hi <= lo:
                        continue
                    r0 = 0.0; i0 = 0.0
                    r1 = 0.0; i1 = 0.0
                    r2 = 0.0; i2 = 0.0
                    for kx in range(lo, hi):
                        wx = Wx[ix, kx]
                        r0 += wx * Pe6[b, ky, kx, 0]; i0 += wx * Pe6[b, ky, kx, 1]
                        r1 += wx * Pe6[b, ky, kx, 2]; i1 += wx * Pe6[b, ky, kx, 3]
                        r2 += wx * Pe6[b, ky, kx, 4]; i2 += wx * Pe6[b, ky, kx, 5]
                    a2 = r0 * r0 + i0 * i0 + r1 * r1 + i1 * i1 + r2 * r2 + i2 * i2
                    if a2 > 0.0:
                        px_r0[n_nz] = r0; px_i0[n_nz] = i0
                        px_r1[n_nz] = r1; px_i1[n_nz] = i1
                        px_r2[n_nz] = r2; px_i2[n_nz] = i2
                        nz_ky[n_nz] = ky
                        n_nz += 1
                        if a2 > row_max2:
                            row_max2 = a2
                if row_max2 < thr2_row:
                    continue
                dx = x - O_b[b, 0]
                oy = O_b[b, 1]
                dz = z_obs - O_b[b, 2]
                dx2_dz2 = dx * dx + dz * dz
                for iy in range(Ny):
                    pr0 = 0.0; pi0 = 0.0
                    pr1 = 0.0; pi1 = 0.0
                    pr2 = 0.0; pi2 = 0.0
                    for t in range(n_nz):
                        wy = Wy[iy, nz_ky[t]]
                        pr0 += wy * px_r0[t]; pi0 += wy * px_i0[t]
                        pr1 += wy * px_r1[t]; pi1 += wy * px_i1[t]
                        pr2 += wy * px_r2[t]; pi2 += wy * px_i2[t]
                    pix2 = pr0 * pr0 + pi0 * pi0 + pr1 * pr1 + pi1 * pi1 + pr2 * pr2 + pi2 * pi2
                    if pix2 < thr2_pix:
                        continue
                    dy = ys[iy] - oy
                    r = math.sqrt(dx2_dz2 + dy * dy)
                    ang = -k * r
                    c = math.cos(ang)
                    s = math.sin(ang)
                    E_re[ix, iy, 0] += c * pr0 - s * pi0
                    E_im[ix, iy, 0] += c * pi0 + s * pr0
                    E_re[ix, iy, 1] += c * pr1 - s * pi1
                    E_im[ix, iy, 1] += c * pi1 + s * pr1
                    E_re[ix, iy, 2] += c * pr2 - s * pi2
                    E_im[ix, iy, 2] += c * pi2 + s * pr2

    @_nb_njit(parallel=True, fastmath=False, cache=True)
    def _numba_fused_wx_wy_phase_2(
        xs, ys, z_obs, k, O_b, Pe6, Ph6, kx_lo, kx_hi, Wx, Wy,
        E_re, E_im, H_re, H_im, thr2_row, thr2_pix,
    ):
        """零大内存全融合核（同时重建 E 与 H，复用单次 sqrt/cos/sin 与精确零节点跳算）。"""
        M_a = O_b.shape[0]
        Nx = xs.shape[0]
        Ny = ys.shape[0]
        Ky = Wy.shape[1]
        for ix in _nb_prange(Nx):
            x = xs[ix]
            pe_r0 = np.empty(Ky, dtype=np.float64); pe_i0 = np.empty(Ky, dtype=np.float64)
            pe_r1 = np.empty(Ky, dtype=np.float64); pe_i1 = np.empty(Ky, dtype=np.float64)
            pe_r2 = np.empty(Ky, dtype=np.float64); pe_i2 = np.empty(Ky, dtype=np.float64)
            ph_r0 = np.empty(Ky, dtype=np.float64); ph_i0 = np.empty(Ky, dtype=np.float64)
            ph_r1 = np.empty(Ky, dtype=np.float64); ph_i1 = np.empty(Ky, dtype=np.float64)
            ph_r2 = np.empty(Ky, dtype=np.float64); ph_i2 = np.empty(Ky, dtype=np.float64)
            nz_ky = np.empty(Ky, dtype=np.int32)
            for b in range(M_a):
                row_max2 = 0.0
                n_nz = 0
                for ky in range(Ky):
                    lo = kx_lo[b, ky]
                    hi = kx_hi[b, ky]
                    if hi <= lo:
                        continue
                    er0 = 0.0; ei0 = 0.0; er1 = 0.0; ei1 = 0.0; er2 = 0.0; ei2 = 0.0
                    hr0 = 0.0; hi0 = 0.0; hr1 = 0.0; hi1 = 0.0; hr2 = 0.0; hi2 = 0.0
                    for kx in range(lo, hi):
                        wx = Wx[ix, kx]
                        er0 += wx * Pe6[b, ky, kx, 0]; ei0 += wx * Pe6[b, ky, kx, 1]
                        er1 += wx * Pe6[b, ky, kx, 2]; ei1 += wx * Pe6[b, ky, kx, 3]
                        er2 += wx * Pe6[b, ky, kx, 4]; ei2 += wx * Pe6[b, ky, kx, 5]
                        hr0 += wx * Ph6[b, ky, kx, 0]; hi0 += wx * Ph6[b, ky, kx, 1]
                        hr1 += wx * Ph6[b, ky, kx, 2]; hi1 += wx * Ph6[b, ky, kx, 3]
                        hr2 += wx * Ph6[b, ky, kx, 4]; hi2 += wx * Ph6[b, ky, kx, 5]
                    a2 = (
                        er0 * er0 + ei0 * ei0 + er1 * er1 + ei1 * ei1 + er2 * er2 + ei2 * ei2
                        + hr0 * hr0 + hi0 * hi0 + hr1 * hr1 + hi1 * hi1 + hr2 * hr2 + hi2 * hi2
                    )
                    if a2 > 0.0:
                        pe_r0[n_nz] = er0; pe_i0[n_nz] = ei0
                        pe_r1[n_nz] = er1; pe_i1[n_nz] = ei1
                        pe_r2[n_nz] = er2; pe_i2[n_nz] = ei2
                        ph_r0[n_nz] = hr0; ph_i0[n_nz] = hi0
                        ph_r1[n_nz] = hr1; ph_i1[n_nz] = hi1
                        ph_r2[n_nz] = hr2; ph_i2[n_nz] = hi2
                        nz_ky[n_nz] = ky
                        n_nz += 1
                        if a2 > row_max2:
                            row_max2 = a2
                if row_max2 < thr2_row:
                    continue
                dx = x - O_b[b, 0]
                oy = O_b[b, 1]
                dz = z_obs - O_b[b, 2]
                dx2_dz2 = dx * dx + dz * dz
                for iy in range(Ny):
                    er0 = 0.0; ei0 = 0.0; er1 = 0.0; ei1 = 0.0; er2 = 0.0; ei2 = 0.0
                    hr0 = 0.0; hi0 = 0.0; hr1 = 0.0; hi1 = 0.0; hr2 = 0.0; hi2 = 0.0
                    for t in range(n_nz):
                        wy = Wy[iy, nz_ky[t]]
                        er0 += wy * pe_r0[t]; ei0 += wy * pe_i0[t]
                        er1 += wy * pe_r1[t]; ei1 += wy * pe_i1[t]
                        er2 += wy * pe_r2[t]; ei2 += wy * pe_i2[t]
                        hr0 += wy * ph_r0[t]; hi0 += wy * ph_i0[t]
                        hr1 += wy * ph_r1[t]; hi1 += wy * ph_i1[t]
                        hr2 += wy * ph_r2[t]; hi2 += wy * ph_i2[t]
                    pix2 = (
                        er0 * er0 + ei0 * ei0 + er1 * er1 + ei1 * ei1 + er2 * er2 + ei2 * ei2
                        + hr0 * hr0 + hi0 * hi0 + hr1 * hr1 + hi1 * hi1 + hr2 * hr2 + hi2 * hi2
                    )
                    if pix2 < thr2_pix:
                        continue
                    dy = ys[iy] - oy
                    r = math.sqrt(dx2_dz2 + dy * dy)
                    ang = -k * r
                    c = math.cos(ang)
                    s = math.sin(ang)
                    E_re[ix, iy, 0] += c * er0 - s * ei0; E_im[ix, iy, 0] += c * ei0 + s * er0
                    E_re[ix, iy, 1] += c * er1 - s * ei1; E_im[ix, iy, 1] += c * ei1 + s * er1
                    E_re[ix, iy, 2] += c * er2 - s * ei2; E_im[ix, iy, 2] += c * ei2 + s * er2
                    H_re[ix, iy, 0] += c * hr0 - s * hi0; H_im[ix, iy, 0] += c * hi0 + s * hr0
                    H_re[ix, iy, 1] += c * hr1 - s * hi1; H_im[ix, iy, 1] += c * hi1 + s * hr1
                    H_re[ix, iy, 2] += c * hr2 - s * hi2; H_im[ix, iy, 2] += c * hi2 + s * hr2


def _compute_nf_d3_d4_flat(
    bs,
    m_idx: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    uz: np.ndarray,
    r: np.ndarray,
    inv_r: np.ndarray,
):
    """仅在活动扁平对 (m_idx) 上计算近场 3/4 阶总相位系数（曲面 z3/z4 + 波束演化 + 有限距菲涅耳 -R3/-R4）。"""
    ho = bs._ho_cache
    dz_s = uz - bs._c33[m_idx, 0]
    k1 = bs.kappa1[m_idx, 0]
    k2 = bs.kappa2[m_idx, 0]
    c2x = (uz * k1 + inv_r) * inv_r
    c2y = (uz * k2 + inv_r) * inv_r
    inv_r2 = inv_r * inv_r
    inv_r3 = inv_r2 * inv_r
    ux2 = ux * ux
    uy2 = uy * uy

    d30 = dz_s * ho.c30_s[m_idx, 0] + ho.d30_b[m_idx, 0] - 0.5 * ux * c2x + 0.5 * inv_r2 * ux2 * ux
    d21 = dz_s * ho.c21_s[m_idx, 0] + ho.d21_b[m_idx, 0] - 0.5 * uy * c2x + 1.5 * inv_r2 * ux2 * uy
    d12 = dz_s * ho.c12_s[m_idx, 0] + ho.d12_b[m_idx, 0] - 0.5 * ux * c2y + 1.5 * inv_r2 * ux * uy2
    d03 = dz_s * ho.c03_s[m_idx, 0] + ho.d03_b[m_idx, 0] - 0.5 * uy * c2y + 0.5 * inv_r2 * uy2 * uy

    d40 = (
        dz_s * ho.c40_s[m_idx, 0] + ho.e40_b[m_idx, 0]
        - 0.125 * (k1 * k1) * inv_r + 0.125 * r * (c2x * c2x)
        - 0.75 * ux2 * c2x * inv_r + 0.625 * (ux2 * ux2) * inv_r3
    )
    d31 = (
        dz_s * ho.c31_s[m_idx, 0] + ho.e31_b[m_idx, 0]
        - 1.5 * ux * uy * c2x * inv_r + 2.5 * (ux2 * ux) * uy * inv_r3
    )
    d22 = (
        dz_s * ho.c22_s[m_idx, 0] + ho.e22_b[m_idx, 0]
        - 0.25 * k1 * k2 * inv_r + 0.25 * r * c2x * c2y
        - 0.75 * (ux2 * c2y + uy2 * c2x) * inv_r + 3.75 * ux2 * uy2 * inv_r3
    )
    d13 = (
        dz_s * ho.c13_s[m_idx, 0] + ho.e13_b[m_idx, 0]
        - 1.5 * ux * uy * c2y * inv_r + 2.5 * ux * (uy2 * uy) * inv_r3
    )
    d04 = (
        dz_s * ho.c04_s[m_idx, 0] + ho.e04_b[m_idx, 0]
        - 0.125 * (k2 * k2) * inv_r + 0.125 * r * (c2y * c2y)
        - 0.75 * uy2 * c2y * inv_r + 0.625 * (uy2 * uy2) * inv_r3
    )
    return d30, d21, d12, d03, d40, d31, d22, d13, d04


class BatchChouPathakNearFieldSolver:
    """将已有 GBMA 展开（expansion.batch_solver）直接用于菲涅耳近场张量并行求解。"""

    def __init__(self, batch_solver):
        self.bs = batch_solver
        self.last_n_edge = int(batch_solver.M)
        self.last_edge_pair_ratio = 1.0
        self.last_n_stokes = 0
        self._ho_cache_id: int = -1
        self._init_flat_cache()

    def _init_flat_cache(self) -> None:
        """预缓存连续 1D (M,) 波束与高阶系数数组，消除所有热循环中的 2D 跨步索引与 3×3 矩阵临时拷贝。"""
        bs = self.bs
        self._k1 = np.ascontiguousarray(bs.kappa1[:, 0])
        self._k2 = np.ascontiguousarray(bs.kappa2[:, 0])
        self._c00 = np.ascontiguousarray(bs.C[:, 0, 0])
        self._c01 = np.ascontiguousarray(bs.C[:, 0, 1])
        self._c02 = np.ascontiguousarray(bs.C[:, 0, 2])
        self._c10 = np.ascontiguousarray(bs.C[:, 1, 0])
        self._c11 = np.ascontiguousarray(bs.C[:, 1, 1])
        self._c12 = np.ascontiguousarray(bs.C[:, 1, 2])
        self._c20 = np.ascontiguousarray(bs.C[:, 2, 0])
        self._c21 = np.ascontiguousarray(bs.C[:, 2, 1])
        self._c22 = np.ascontiguousarray(bs.C[:, 2, 2])
        self._Ht0 = np.ascontiguousarray(bs._Ht0[:, 0])
        self._Ht1 = np.ascontiguousarray(bs._Ht1[:, 0])
        self._Ht2 = np.ascontiguousarray(bs._Ht2[:, 0])
        self._zi0 = np.ascontiguousarray(bs._zi0[:, 0])
        self._zi1 = np.ascontiguousarray(bs._zi1[:, 0])
        self._zi2 = np.ascontiguousarray(bs._zi2[:, 0])
        self._Lb = np.ascontiguousarray(bs._Lb[:, 0])
        self._H0x = np.ascontiguousarray(bs.H0_x[:, 0])
        self._H0y = np.ascontiguousarray(bs.H0_y[:, 0])
        self._xo = np.ascontiguousarray(bs.xo[:, 0])
        self._yo = np.ascontiguousarray(bs.yo[:, 0])
        self._A1 = np.ascontiguousarray(bs.A1[:, 0])
        self._A2 = np.ascontiguousarray(bs.A2[:, 0])
        self._B1 = np.ascontiguousarray(bs.B1[:, 0])
        self._B2 = np.ascontiguousarray(bs.B2[:, 0])
        self._jac = np.ascontiguousarray(bs.jac[:, 0])
        self._m00 = np.ascontiguousarray(bs.Mmat[:, 0, 0])
        self._m01 = np.ascontiguousarray(bs.Mmat[:, 0, 1])
        self._m10 = np.ascontiguousarray(bs.Mmat[:, 1, 0])
        self._m11 = np.ascontiguousarray(bs.Mmat[:, 1, 1])
        self._r00 = np.ascontiguousarray(bs.Rl[:, 0, 0])[:, None]
        self._r01 = np.ascontiguousarray(bs.Rl[:, 0, 1])[:, None]
        self._r02 = np.ascontiguousarray(bs.Rl[:, 0, 2])[:, None]
        self._r10 = np.ascontiguousarray(bs.Rl[:, 1, 0])[:, None]
        self._r11 = np.ascontiguousarray(bs.Rl[:, 1, 1])[:, None]
        self._r12 = np.ascontiguousarray(bs.Rl[:, 1, 2])[:, None]
        self._r20 = np.ascontiguousarray(bs.Rl[:, 2, 0])[:, None]
        self._r21 = np.ascontiguousarray(bs.Rl[:, 2, 1])[:, None]
        self._r22 = np.ascontiguousarray(bs.Rl[:, 2, 2])[:, None]
        if bs.has_astigmatic:
            self._M11 = np.ascontiguousarray(bs.M11[:, 0])
            self._M12 = np.ascontiguousarray(bs.M12[:, 0])
            self._M22 = np.ascontiguousarray(bs.M22[:, 0])
            self._l1 = np.ascontiguousarray(bs.lam1[:, 0])
            self._l2 = np.ascontiguousarray(bs.lam2[:, 0])
            self._sl1 = np.sqrt(self._l1)
            self._sl2 = np.sqrt(self._l2)
        self._sync_ho_flat_cache()

    def _sync_ho_flat_cache(self) -> None:
        ho = getattr(self.bs, "_ho_cache", None)
        hid = id(ho) if ho is not None else -1
        if hid == self._ho_cache_id:
            return
        self._ho_cache_id = hid
        if ho is None:
            self._ho_flat = None
            return
        self._ho_flat = (
            np.ascontiguousarray(ho.c30_s[:, 0]),
            np.ascontiguousarray(ho.c21_s[:, 0]),
            np.ascontiguousarray(ho.c12_s[:, 0]),
            np.ascontiguousarray(ho.c03_s[:, 0]),
            np.ascontiguousarray(ho.c40_s[:, 0]),
            np.ascontiguousarray(ho.c31_s[:, 0]),
            np.ascontiguousarray(ho.c22_s[:, 0]),
            np.ascontiguousarray(ho.c13_s[:, 0]),
            np.ascontiguousarray(ho.c04_s[:, 0]),
            np.ascontiguousarray(ho.d30_b[:, 0]),
            np.ascontiguousarray(ho.d21_b[:, 0]),
            np.ascontiguousarray(ho.d12_b[:, 0]),
            np.ascontiguousarray(ho.d03_b[:, 0]),
            np.ascontiguousarray(ho.e40_b[:, 0]),
            np.ascontiguousarray(ho.e31_b[:, 0]),
            np.ascontiguousarray(ho.e22_b[:, 0]),
            np.ascontiguousarray(ho.e13_b[:, 0]),
            np.ascontiguousarray(ho.e04_b[:, 0]),
        )

    def _compute_d3_d4_cached(
        self,
        m_idx: np.ndarray,
        ux: np.ndarray,
        uy: np.ndarray,
        uz: np.ndarray,
        r: np.ndarray,
        inv_r: np.ndarray,
    ):
        """使用连续 1D 缓存快速计算活动对上的近场 3/4 阶总相位系数。"""
        hf = self._ho_flat
        dz_s = uz - self._c22[m_idx]
        k1 = self._k1[m_idx]
        k2 = self._k2[m_idx]
        c2x = (uz * k1 + inv_r) * inv_r
        c2y = (uz * k2 + inv_r) * inv_r
        inv_r2 = inv_r * inv_r
        inv_r3 = inv_r2 * inv_r
        ux2 = ux * ux
        uy2 = uy * uy

        d30 = dz_s * hf[0][m_idx] + hf[9][m_idx] - 0.5 * ux * c2x + 0.5 * inv_r2 * ux2 * ux
        d21 = dz_s * hf[1][m_idx] + hf[10][m_idx] - 0.5 * uy * c2x + 1.5 * inv_r2 * ux2 * uy
        d12 = dz_s * hf[2][m_idx] + hf[11][m_idx] - 0.5 * ux * c2y + 1.5 * inv_r2 * ux * uy2
        d03 = dz_s * hf[3][m_idx] + hf[12][m_idx] - 0.5 * uy * c2y + 0.5 * inv_r2 * uy2 * uy

        d40 = (
            dz_s * hf[4][m_idx] + hf[13][m_idx]
            - 0.125 * (k1 * k1) * inv_r + 0.125 * r * (c2x * c2x)
            - 0.75 * ux2 * c2x * inv_r + 0.625 * (ux2 * ux2) * inv_r3
        )
        d31 = (
            dz_s * hf[5][m_idx] + hf[14][m_idx]
            - 1.5 * ux * uy * c2x * inv_r + 2.5 * (ux2 * ux) * uy * inv_r3
        )
        d22 = (
            dz_s * hf[6][m_idx] + hf[15][m_idx]
            - 0.25 * k1 * k2 * inv_r + 0.25 * r * c2x * c2y
            - 0.75 * (ux2 * c2y + uy2 * c2x) * inv_r + 3.75 * ux2 * uy2 * inv_r3
        )
        d13 = (
            dz_s * hf[7][m_idx] + hf[16][m_idx]
            - 1.5 * ux * uy * c2y * inv_r + 2.5 * ux * (uy2 * uy) * inv_r3
        )
        d04 = (
            dz_s * hf[8][m_idx] + hf[17][m_idx]
            - 0.125 * (k2 * k2) * inv_r + 0.125 * r * (c2y * c2y)
            - 0.75 * uy2 * c2y * inv_r + 0.625 * (uy2 * uy2) * inv_r3
        )
        return d30, d21, d12, d03, d40, d31, d22, d13, d04

    def _fbar_nf_2d(self, x: np.ndarray, y: np.ndarray, rl: np.ndarray,
                    return_E: bool = True, return_H: bool = False,
                    include_nf_term: bool = False,
                    scale_factor: np.ndarray | None = None,
                    use_ho_surf: bool = False):
        """在 (M, K) 网格上分量级无 3D 临时数组计算近场 F_bar(x', y')（原生支持双极化、按需跳过 E/H 与 1/(jkR) 核）。"""
        bs = self.bs
        k1, k2 = bs.kappa1, bs.kappa2
        x2, y2 = x * x, y * y
        zp = -0.5 * (k1 * x2 + k2 * y2)
        nx = k1 * x
        ny = k2 * y
        if use_ho_surf and bs._ho_cache is not None:
            ho = bs._ho_cache
            xy = x * y
            zp = zp + (
                ho.c30_s * x2 * x + ho.c21_s * x2 * y + ho.c12_s * x * y2 + ho.c03_s * y2 * y
                + ho.c40_s * x2 * x2 + ho.c31_s * x2 * xy + ho.c22_s * x2 * y2
                + ho.c13_s * xy * y2 + ho.c04_s * y2 * y2
            )
            nx = nx - (
                3.0 * ho.c30_s * x2 + 2.0 * ho.c21_s * xy + ho.c12_s * y2
                + 4.0 * ho.c40_s * x2 * x + 3.0 * ho.c31_s * x2 * y
                + 2.0 * ho.c22_s * x * y2 + ho.c13_s * y2 * y
            )
            ny = ny - (
                ho.c21_s * x2 + 2.0 * ho.c12_s * xy + 3.0 * ho.c03_s * y2
                + ho.c31_s * x2 * x + 2.0 * ho.c22_s * x2 * y
                + 3.0 * ho.c13_s * x * y2 + 4.0 * ho.c04_s * y2 * y
            )
        C = bs.C
        xi = C[:, 0, 0:1] * x + C[:, 0, 1:2] * y + C[:, 0, 2:3] * zp
        yi = C[:, 1, 0:1] * x + C[:, 1, 1:2] * y + C[:, 1, 2:3] * zp
        zi = C[:, 2, 0:1] * x + C[:, 2, 1:2] * y + C[:, 2, 2:3] * zp

        if bs.has_astigmatic:
            det_m = (bs.M11 + zi) * (bs.M22 + zi) - bs.M12 * bs.M12
            q11 = (bs.M22 + zi) / det_m
            q22 = (bs.M11 + zi) / det_m
            q12 = -bs.M12 / det_m
            amp = (np.sqrt(bs.lam1) / np.sqrt(bs.lam1 + zi)) * (np.sqrt(bs.lam2) / np.sqrt(bs.lam2 + zi))
            if bs.inc_long:
                hz = -((q11 * xi + q12 * yi) * (amp * bs.H0_x) + (q12 * xi + q22 * yi) * (amp * bs.H0_y))
                Hx = amp * bs._Ht0 + hz * bs._zi0
                Hy = amp * bs._Ht1 + hz * bs._zi1
                Hz = amp * bs._Ht2 + hz * bs._zi2
            else:
                Hx = amp * bs._Ht0
                Hy = amp * bs._Ht1
                Hz = amp * bs._Ht2
        else:
            Qz = 1.0 / (bs._Lb + zi)
            amp = bs._Lb * Qz
            if bs.inc_long:
                h_dot = (bs.H0_x * xi + bs.H0_y * yi) if bs.has_dual_pol else (bs.H0_x * xi)
                hz = -(amp * Qz) * h_dot
                Hx = amp * bs._Ht0 + hz * bs._zi0
                Hy = amp * bs._Ht1 + hz * bs._zi1
                Hz = amp * bs._Ht2 + hz * bs._zi2
            else:
                Hx = amp * bs._Ht0
                Hy = amp * bs._Ht1
                Hz = amp * bs._Ht2

        Jx = ny * Hz - Hy
        Jy = Hx - nx * Hz
        Jz = nx * Hy - ny * Hx

        Rx = rl[..., 0] - x
        Ry = rl[..., 1] - y
        Rz = rl[..., 2] - zp
        R_len = np.sqrt(Rx * Rx + Ry * Ry + Rz * Rz)
        inv_R = 1.0 / R_len
        rhx = Rx * inv_R
        rhy = Ry * inv_R
        rhz = Rz * inv_R

        pref = (1j * bs.k / (2.0 * _PI)) * inv_R
        if scale_factor is not None:
            pref = pref * scale_factor

        FE = None
        FH = None
        if include_nf_term:
            tau = 1.0 / (1j * bs.k * R_len)
            tau2 = tau * tau
            if return_E:
                j_dot_r = rhx * Jx + rhy * Jy + rhz * Jz
                c1 = -pref * (1.0 + tau + tau2)
                c2 = -pref * (1.0 + 3.0 * tau + 3.0 * tau2) * j_dot_r
                FE = np.empty(x.shape + (3,), dtype=np.complex128)
                FE[..., 0] = c1 * Jx - c2 * rhx
                FE[..., 1] = c1 * Jy - c2 * rhy
                FE[..., 2] = c1 * Jz - c2 * rhz
            if return_H:
                ch = -pref * (1.0 + tau)
                FH = np.empty(x.shape + (3,), dtype=np.complex128)
                FH[..., 0] = ch * (rhy * Jz - rhz * Jy)
                FH[..., 1] = ch * (rhz * Jx - rhx * Jz)
                FH[..., 2] = ch * (rhx * Jy - rhy * Jx)
            return FE, FH

        if return_E:
            j_dot_r = rhx * Jx + rhy * Jy + rhz * Jz
            FE = np.empty(x.shape + (3,), dtype=np.complex128)
            FE[..., 0] = pref * (j_dot_r * rhx - Jx)
            FE[..., 1] = pref * (j_dot_r * rhy - Jy)
            FE[..., 2] = pref * (j_dot_r * rhz - Jz)
        if return_H:
            mp = -pref
            FH = np.empty(x.shape + (3,), dtype=np.complex128)
            FH[..., 0] = mp * (rhy * Jz - rhz * Jy)
            FH[..., 1] = mp * (rhz * Jx - rhx * Jz)
            FH[..., 2] = mp * (rhx * Jy - rhy * Jx)
        return FE, FH

    def _fbar_nf_flat(self, x: np.ndarray, y: np.ndarray, rl_p: np.ndarray,
                      m_idx: np.ndarray, return_E: bool = True, return_H: bool = False,
                      include_nf_term: bool = False,
                      scale_factor: np.ndarray | None = None,
                      use_ho_surf: bool = False):
        """仅在 P 个活动对 (m_idx) 上使用连续 1D 缓存分量级计算近场 F_bar(x, y)，按需跳过 E 或 H。"""
        bs = self.bs
        k1 = self._k1[m_idx]
        k2 = self._k2[m_idx]
        Ht0 = self._Ht0[m_idx]
        Ht1 = self._Ht1[m_idx]
        Ht2 = self._Ht2[m_idx]

        x2, y2 = x * x, y * y
        zp = -0.5 * (k1 * x2 + k2 * y2)
        nx = k1 * x
        ny = k2 * y
        if use_ho_surf and self._ho_flat is not None:
            hf = self._ho_flat
            xy = x * y
            x3, y3 = x2 * x, y2 * y
            x4, y4 = x2 * x2, y2 * y2
            x2y, xy2 = x2 * y, x * y2
            c30 = hf[0][m_idx]; c21 = hf[1][m_idx]; c12 = hf[2][m_idx]; c03 = hf[3][m_idx]
            c40 = hf[4][m_idx]; c31 = hf[5][m_idx]; c22 = hf[6][m_idx]; c13 = hf[7][m_idx]; c04 = hf[8][m_idx]
            zp = zp + (
                c30 * x3 + c21 * x2y + c12 * xy2 + c03 * y3
                + c40 * x4 + c31 * (x3 * y) + c22 * (x2 * y2) + c13 * (x * y3) + c04 * y4
            )
            nx = nx - (
                3.0 * c30 * x2 + 2.0 * c21 * xy + c12 * y2
                + 4.0 * c40 * x3 + 3.0 * c31 * x2y + 2.0 * c22 * xy2 + c13 * y3
            )
            ny = ny - (
                c21 * x2 + 2.0 * c12 * xy + 3.0 * c03 * y2
                + c31 * x3 + 2.0 * c22 * x2y + 3.0 * c13 * xy2 + 4.0 * c04 * y3
            )
        xi = self._c00[m_idx] * x + self._c01[m_idx] * y + self._c02[m_idx] * zp
        yi = self._c10[m_idx] * x + self._c11[m_idx] * y + self._c12[m_idx] * zp
        zi = self._c20[m_idx] * x + self._c21[m_idx] * y + self._c22[m_idx] * zp

        if bs.has_astigmatic:
            m11 = self._M11[m_idx]
            m12 = self._M12[m_idx]
            m22 = self._M22[m_idx]
            det_m = (m11 + zi) * (m22 + zi) - m12 * m12
            q11 = (m22 + zi) / det_m
            q22 = (m11 + zi) / det_m
            q12 = -m12 / det_m
            amp = (self._sl1[m_idx] / np.sqrt(self._l1[m_idx] + zi)) * (self._sl2[m_idx] / np.sqrt(self._l2[m_idx] + zi))
            if bs.inc_long:
                hx = amp * self._H0x[m_idx]
                hy = amp * self._H0y[m_idx]
                hz = -((q11 * xi + q12 * yi) * hx + (q12 * xi + q22 * yi) * hy)
                Hx = amp * Ht0 + hz * self._zi0[m_idx]
                Hy = amp * Ht1 + hz * self._zi1[m_idx]
                Hz = amp * Ht2 + hz * self._zi2[m_idx]
            else:
                Hx = amp * Ht0
                Hy = amp * Ht1
                Hz = amp * Ht2
        else:
            Lb = self._Lb[m_idx]
            Qz = 1.0 / (Lb + zi)
            amp = Lb * Qz
            if bs.inc_long:
                h_dot = (
                    self._H0x[m_idx] * xi + self._H0y[m_idx] * yi
                    if bs.has_dual_pol
                    else self._H0x[m_idx] * xi
                )
                hz = -(amp * Qz) * h_dot
                Hx = amp * Ht0 + hz * self._zi0[m_idx]
                Hy = amp * Ht1 + hz * self._zi1[m_idx]
                Hz = amp * Ht2 + hz * self._zi2[m_idx]
            else:
                Hx = amp * Ht0
                Hy = amp * Ht1
                Hz = amp * Ht2

        Jx = ny * Hz - Hy
        Jy = Hx - nx * Hz
        Jz = nx * Hy - ny * Hx

        Rx = rl_p[:, 0] - x
        Ry = rl_p[:, 1] - y
        Rz = rl_p[:, 2] - zp
        R_len = np.sqrt(Rx * Rx + Ry * Ry + Rz * Rz)
        inv_R = 1.0 / R_len
        rhx = Rx * inv_R
        rhy = Ry * inv_R
        rhz = Rz * inv_R

        pref = (1j * bs.k / (2.0 * _PI)) * inv_R
        if scale_factor is not None:
            pref = pref * scale_factor

        FE = None
        FH = None
        if include_nf_term:
            tau = 1.0 / (1j * bs.k * R_len)
            tau2 = tau * tau
            if return_E:
                j_dot_r = rhx * Jx + rhy * Jy + rhz * Jz
                c1 = -pref * (1.0 + tau + tau2)
                c2 = -pref * (1.0 + 3.0 * tau + 3.0 * tau2) * j_dot_r
                FE = np.empty((x.size, 3), dtype=np.complex128)
                FE[:, 0] = c1 * Jx - c2 * rhx
                FE[:, 1] = c1 * Jy - c2 * rhy
                FE[:, 2] = c1 * Jz - c2 * rhz
            if return_H:
                ch = -pref * (1.0 + tau)
                FH = np.empty((x.size, 3), dtype=np.complex128)
                FH[:, 0] = ch * (rhy * Jz - rhz * Jy)
                FH[:, 1] = ch * (rhz * Jx - rhx * Jz)
                FH[:, 2] = ch * (rhx * Jy - rhy * Jx)
            return FE, FH

        if return_E:
            j_dot_r = rhx * Jx + rhy * Jy + rhz * Jz
            FE = np.empty((x.size, 3), dtype=np.complex128)
            FE[:, 0] = pref * (j_dot_r * rhx - Jx)
            FE[:, 1] = pref * (j_dot_r * rhy - Jy)
            FE[:, 2] = pref * (j_dot_r * rhz - Jz)
        if return_H:
            mp = -pref
            FH = np.empty((x.size, 3), dtype=np.complex128)
            FH[:, 0] = mp * (rhy * Jz - rhz * Jy)
            FH[:, 1] = mp * (rhz * Jx - rhx * Jz)
            FH[:, 2] = mp * (rhx * Jy - rhy * Jx)
        return FE, FH

    def _fbar_nf_laplacian_4pt(
        self,
        x0: np.ndarray,
        y0: np.ndarray,
        rl_p: np.ndarray,
        m_idx: np.ndarray,
        h_step: np.ndarray,
        F0_E: np.ndarray | None,
        F0_H: np.ndarray | None,
        return_E: bool,
        return_H: bool,
        include_nf_term: bool,
        use_ho_surf: bool = True,
    ):
        """单次波束参数收集 + 4 点中心差分求 F_bar 的一阶梯度与二阶纯导 (Fx, Fy, Fxx, Fyy)，省去 4× 重复花式索引。"""
        bs = self.bs
        k1 = self._k1[m_idx]
        k2 = self._k2[m_idx]
        c00, c01, c02 = self._c00[m_idx], self._c01[m_idx], self._c02[m_idx]
        c10, c11, c12 = self._c10[m_idx], self._c11[m_idx], self._c12[m_idx]
        c20, c21, c22 = self._c20[m_idx], self._c21[m_idx], self._c22[m_idx]
        Ht0 = self._Ht0[m_idx]
        Ht1 = self._Ht1[m_idx]
        Ht2 = self._Ht2[m_idx]
        rl0, rl1, rl2 = rl_p[:, 0], rl_p[:, 1], rl_p[:, 2]

        hf = self._ho_flat if use_ho_surf else None
        if hf is not None:
            sc30 = hf[0][m_idx]; sc21 = hf[1][m_idx]; sc12 = hf[2][m_idx]; sc03 = hf[3][m_idx]
            sc40 = hf[4][m_idx]; sc31 = hf[5][m_idx]; sc22 = hf[6][m_idx]; sc13 = hf[7][m_idx]; sc04 = hf[8][m_idx]

        has_astig = bs.has_astigmatic
        inc_long = bs.inc_long
        has_dual = bs.has_dual_pol
        if has_astig:
            m11 = self._M11[m_idx]; m12 = self._M12[m_idx]; m22 = self._M22[m_idx]
            l1 = self._l1[m_idx]; l2 = self._l2[m_idx]
            sl1, sl2 = self._sl1[m_idx], self._sl2[m_idx]
        else:
            Lb = self._Lb[m_idx]
        if inc_long:
            H0x = self._H0x[m_idx]
            H0y = self._H0y[m_idx] if (has_dual or has_astig) else None
            zi0 = self._zi0[m_idx]; zi1 = self._zi1[m_idx]; zi2 = self._zi2[m_idx]

        pref_c = 1j * bs.k / (2.0 * _PI)
        n_pts = x0.size

        def _eval_one(x: np.ndarray, y: np.ndarray):
            x2, y2 = x * x, y * y
            zp = -0.5 * (k1 * x2 + k2 * y2)
            nx = k1 * x
            ny = k2 * y
            if hf is not None:
                xy = x * y
                x3, y3 = x2 * x, y2 * y
                x4, y4 = x2 * x2, y2 * y2
                x2y, xy2 = x2 * y, x * y2
                zp = zp + (
                    sc30 * x3 + sc21 * x2y + sc12 * xy2 + sc03 * y3
                    + sc40 * x4 + sc31 * (x3 * y) + sc22 * (x2 * y2) + sc13 * (x * y3) + sc04 * y4
                )
                nx = nx - (
                    3.0 * sc30 * x2 + 2.0 * sc21 * xy + sc12 * y2
                    + 4.0 * sc40 * x3 + 3.0 * sc31 * x2y + 2.0 * sc22 * xy2 + sc13 * y3
                )
                ny = ny - (
                    sc21 * x2 + 2.0 * sc12 * xy + 3.0 * sc03 * y2
                    + sc31 * x3 + 2.0 * sc22 * x2y + 3.0 * sc13 * xy2 + 4.0 * sc04 * y3
                )
            xi = c00 * x + c01 * y + c02 * zp
            yi = c10 * x + c11 * y + c12 * zp
            zi = c20 * x + c21 * y + c22 * zp

            if has_astig:
                det_m = (m11 + zi) * (m22 + zi) - m12 * m12
                q11 = (m22 + zi) / det_m
                q22 = (m11 + zi) / det_m
                q12 = -m12 / det_m
                amp = (sl1 / np.sqrt(l1 + zi)) * (sl2 / np.sqrt(l2 + zi))
                if inc_long:
                    hz = -((q11 * xi + q12 * yi) * (amp * H0x) + (q12 * xi + q22 * yi) * (amp * H0y))
                    Hx = amp * Ht0 + hz * zi0
                    Hy = amp * Ht1 + hz * zi1
                    Hz = amp * Ht2 + hz * zi2
                else:
                    Hx, Hy, Hz = amp * Ht0, amp * Ht1, amp * Ht2
            else:
                Qz = 1.0 / (Lb + zi)
                amp = Lb * Qz
                if inc_long:
                    h_dot = (H0x * xi + H0y * yi) if has_dual else (H0x * xi)
                    hz = -(amp * Qz) * h_dot
                    Hx = amp * Ht0 + hz * zi0
                    Hy = amp * Ht1 + hz * zi1
                    Hz = amp * Ht2 + hz * zi2
                else:
                    Hx, Hy, Hz = amp * Ht0, amp * Ht1, amp * Ht2

            Jx = ny * Hz - Hy
            Jy = Hx - nx * Hz
            Jz = nx * Hy - ny * Hx
            Rx = rl0 - x; Ry = rl1 - y; Rz = rl2 - zp
            R_len = np.sqrt(Rx * Rx + Ry * Ry + Rz * Rz)
            inv_R = 1.0 / R_len
            rhx, rhy, rhz = Rx * inv_R, Ry * inv_R, Rz * inv_R
            pref = pref_c * inv_R

            FE_o = None
            FH_o = None
            if include_nf_term:
                tau = 1.0 / (1j * bs.k * R_len)
                tau2 = tau * tau
                if return_E:
                    j_dot_r = rhx * Jx + rhy * Jy + rhz * Jz
                    c1_n = -pref * (1.0 + tau + tau2)
                    c2_n = -pref * (1.0 + 3.0 * tau + 3.0 * tau2) * j_dot_r
                    FE_o = np.empty((n_pts, 3), dtype=np.complex128)
                    FE_o[:, 0] = c1_n * Jx - c2_n * rhx
                    FE_o[:, 1] = c1_n * Jy - c2_n * rhy
                    FE_o[:, 2] = c1_n * Jz - c2_n * rhz
                if return_H:
                    ch = -pref * (1.0 + tau)
                    FH_o = np.empty((n_pts, 3), dtype=np.complex128)
                    FH_o[:, 0] = ch * (rhy * Jz - rhz * Jy)
                    FH_o[:, 1] = ch * (rhz * Jx - rhx * Jz)
                    FH_o[:, 2] = ch * (rhx * Jy - rhy * Jx)
                return FE_o, FH_o

            if return_E:
                j_dot_r = rhx * Jx + rhy * Jy + rhz * Jz
                FE_o = np.empty((n_pts, 3), dtype=np.complex128)
                FE_o[:, 0] = pref * (j_dot_r * rhx - Jx)
                FE_o[:, 1] = pref * (j_dot_r * rhy - Jy)
                FE_o[:, 2] = pref * (j_dot_r * rhz - Jz)
            if return_H:
                mp = -pref
                FH_o = np.empty((n_pts, 3), dtype=np.complex128)
                FH_o[:, 0] = mp * (rhy * Jz - rhz * Jy)
                FH_o[:, 1] = mp * (rhz * Jx - rhx * Jz)
                FH_o[:, 2] = mp * (rhx * Jy - rhy * Jx)
            return FE_o, FH_o

        Fpx_E, Fpx_H = _eval_one(x0 + h_step, y0)
        Fmx_E, Fmx_H = _eval_one(x0 - h_step, y0)
        Fpy_E, Fpy_H = _eval_one(x0, y0 + h_step)
        Fmy_E, Fmy_H = _eval_one(x0, y0 - h_step)
        inv_2h = (0.5 / h_step)[:, None]
        inv_h2 = (1.0 / (h_step * h_step))[:, None]

        out_E = None
        if return_E:
            out_E = (
                (Fpx_E - Fmx_E) * inv_2h,
                (Fpy_E - Fmy_E) * inv_2h,
                (Fpx_E - 2.0 * F0_E + Fmx_E) * inv_h2,
                (Fpy_E - 2.0 * F0_E + Fmy_E) * inv_h2,
            )
        out_H = None
        if return_H:
            out_H = (
                (Fpx_H - Fmx_H) * inv_2h,
                (Fpy_H - Fmy_H) * inv_2h,
                (Fpx_H - 2.0 * F0_H + Fmx_H) * inv_h2,
                (Fpy_H - 2.0 * F0_H + Fmy_H) * inv_h2,
            )
        return out_E, out_H

    def evaluate_envelopes(self, obs_points: np.ndarray, newton_iters: int = 12,
                           return_E: bool = True,
                           return_H: bool = True,
                           skip_interior_edge: bool = True,
                           edge_sigma: float = 4.5,
                           include_nf_term: bool = False):
        """在 K 个全局近场观察点 obs_points (K, 3) 上，计算剥离 exp(-jkr_m) 后的慢变包络。"""
        bs = self.bs
        obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
        dg0 = obs[None, :, 0] - bs.O[:, 0:1]
        dg1 = obs[None, :, 1] - bs.O[:, 1:2]
        dg2 = obs[None, :, 2] - bs.O[:, 2:3]
        r = np.sqrt(dg0 * dg0 + dg1 * dg1 + dg2 * dg2)
        if (not return_E) and (not return_H):
            return None, None, r

        xm = dg0 * self._r00 + dg1 * self._r01 + dg2 * self._r02
        ym = dg0 * self._r10 + dg1 * self._r11 + dg2 * self._r12
        zm = dg0 * self._r20 + dg1 * self._r21 + dg2 * self._r22

        inv_r = 1.0 / r
        ux = xm * inv_r
        uy = ym * inv_r
        uz = zm * inv_r
        dz_s = uz - bs._c33
        a0 = dz_s * bs._half_k1 + 0.5 * (1.0 - ux * ux) * inv_r + bs._qxx_half
        a1 = dz_s * bs._half_k2 + 0.5 * (1.0 - uy * uy) * inv_r + bs._qyy_half
        cc = bs._cc_0 - 0.5 * (ux * uy) * inv_r
        b0 = ux - bs._c31
        b1 = uy - bs._c32

        den = a0 * a1 - cc * cc
        xs = (a1 * b0 - b1 * cc) / (2.0 * den)
        ys = (a0 * b1 - b0 * cc) / (2.0 * den)
        fs_tilde = (a1 * b0 * b0 + a0 * b1 * b1 - 2.0 * b1 * b0 * cc) / (4.0 * den)

        M_tot, K_tot = a0.shape
        self._sync_ho_flat_cache()
        use_ho = bool(getattr(bs, "higher_order", False) and self._ho_flat is not None)
        use_ho_lap = bool(use_ho and getattr(bs, "ho_include_amp_lap", True))
        k = bs.k

        # 1. 反射场包络：跳过指数衰减 < exp(-20) (~ -174 dB) 或阴影区指数发散 >= exp(+50) 的对
        #    高阶模式（Zero-Pole HP-HO-NF）下仅对幅值 >= -70 dB 的活跃对计算高阶累积量（HO 截断误差 < -90 dB），
        #    幅度拉普拉斯仅对 re_fs > -10 (~ -87 dB 镜面，修正 < -120 dB) 激活
        _NF_DEAD = -20.0
        _HO_GATE = 1e-7
        re_fs = -k * np.imag(fs_tilde)
        live_r = np.isfinite(re_fs) & (re_fs > _NF_DEAD) & (re_fs < 50.0)
        n_live_r = int(np.sum(live_r))
        Pr_E = np.zeros((M_tot, K_tot, 3), dtype=np.complex128) if return_E else None
        Pr_H = np.zeros((M_tot, K_tot, 3), dtype=np.complex128) if return_H else None
        Pr_HO_E = np.zeros((M_tot, K_tot, 3), dtype=np.complex128) if (use_ho and return_E) else None
        Pr_HO_H = np.zeros((M_tot, K_tot, 3), dtype=np.complex128) if (use_ho and return_H) else None
        peak_pr_col2 = np.zeros(K_tot, dtype=float)
        if n_live_r > 0:
            if use_ho:
                mr, kr = np.where(live_r)
                a0_r, a1_r, cc_r, den_r, fs_r = a0[mr, kr], a1[mr, kr], cc[mr, kr], den[mr, kr], fs_tilde[mr, kr]
                w1 = gs.spim(-1j * k * a1_r)
                w2 = gs.spim(-1j * k * den_r / a1_r)
                with np.errstate(all="ignore"):
                    rf = (-_PI / (w1 * w2)) * np.exp(1j * k * fs_r)
                    rl_r = np.column_stack((xm[mr, kr], ym[mr, kr], zm[mr, kr]))
                    fe_raw, fh_raw = self._fbar_nf_flat(
                        xs[mr, kr], ys[mr, kr], rl_r, mr,
                        return_E=return_E, return_H=return_H,
                        include_nf_term=include_nf_term, scale_factor=None,
                        use_ho_surf=True,
                    )
                    rf_safe = np.where(np.isfinite(rf), rf, 0.0)
                    if return_E:
                        fe_safe = np.where(np.isfinite(fe_raw), fe_raw, 0.0)
                        pr_e_r = fe_safe * rf_safe[:, None]
                        pr_e_r = np.where(np.isfinite(pr_e_r), pr_e_r, 0.0)
                        Pr_E[mr, kr] = pr_e_r
                        Pr_HO_E[mr, kr] = pr_e_r
                    if return_H:
                        fh_safe = np.where(np.isfinite(fh_raw), fh_raw, 0.0)
                        pr_h_r = fh_safe * rf_safe[:, None]
                        pr_h_r = np.where(np.isfinite(pr_h_r), pr_h_r, 0.0)
                        Pr_H[mr, kr] = pr_h_r
                        Pr_HO_H[mr, kr] = pr_h_r

                    # 按各观察点 k 的局部最强波束幅值做逐列门控（严格分块无关、对称折叠不变、边缘锥削区零过剪）
                    pr_key = pr_h_r if return_H else pr_e_r
                    pr_k_amp2 = (
                        pr_key[:, 0].real ** 2 + pr_key[:, 0].imag ** 2
                        + pr_key[:, 1].real ** 2 + pr_key[:, 1].imag ** 2
                        + pr_key[:, 2].real ** 2 + pr_key[:, 2].imag ** 2
                    )
                    if pr_k_amp2.size:
                        np.maximum.at(peak_pr_col2, kr, pr_k_amp2)
                    ho_sub = pr_k_amp2 >= (_HO_GATE * np.maximum(peak_pr_col2[kr], 1e-60))
                    if np.any(ho_sub):
                        hi = np.where(ho_sub)[0]
                        mh_r, kh_r = mr[hi], kr[hi]
                        a0_h, a1_h, cc_h, den_h = a0_r[hi], a1_r[hi], cc_r[hi], den_r[hi]
                        x1, y1 = xs[mh_r, kh_r], ys[mh_r, kh_r]
                        x2, y2 = x1 * x1, y1 * y1
                        x3, y3 = x2 * x1, y2 * y1
                        x4, y4 = x2 * x2, y2 * y2
                        inv_2jk_r = 1.0 / (2.0j * k * den_h)
                        vx, vxy, vy = a1_h * inv_2jk_r, -cc_h * inv_2jk_r, a0_h * inv_2jk_r
                        d30r, d21r, d12r, d03r, d40r, d31r, d22r, d13r, d04r = self._compute_d3_d4_cached(
                            mh_r, ux[mh_r, kh_r], uy[mh_r, kh_r], uz[mh_r, kh_r], r[mh_r, kh_r], inv_r[mh_r, kh_r],
                        )
                        X30 = x3 + 3.0 * x1 * vx
                        X21 = x2 * y1 + y1 * vx + 2.0 * x1 * vxy
                        X12 = x1 * y2 + 2.0 * y1 * vxy + x1 * vy
                        X03 = y3 + 3.0 * y1 * vy
                        X40 = x4 + 6.0 * x2 * vx + 3.0 * vx * vx
                        X31 = x3 * y1 + 3.0 * x1 * y1 * vx + 3.0 * x2 * vxy + 3.0 * vx * vxy
                        X22 = x2 * y2 + y2 * vx + 4.0 * x1 * y1 * vxy + x2 * vy + (vx * vy + 2.0 * vxy * vxy)
                        X13 = x1 * y3 + 3.0 * y2 * vxy + 3.0 * x1 * y1 * vy + 3.0 * vy * vxy
                        X04 = y4 + 6.0 * y2 * vy + 3.0 * vy * vy
                        E_f3 = d30r * X30 + d21r * X21 + d12r * X12 + d03r * X03
                        E_f4 = d40r * X40 + d31r * X31 + d22r * X22 + d13r * X13 + d04r * X04

                        gx = 3.0 * d30r * x2 + 2.0 * d21r * x1 * y1 + d12r * y2
                        gy = d21r * x2 + 2.0 * d12r * x1 * y1 + 3.0 * d03r * y2
                        qxx = 3.0 * d30r * x1 + d21r * y1
                        qxy = 2.0 * (d21r * x1 + d12r * y1)
                        qyy = d12r * x1 + 3.0 * d03r * y1
                        var_lin = gx * gx * vx + 2.0 * gx * gy * vxy + gy * gy * vy
                        var_quad = (
                            2.0 * (qxx * vx) ** 2 + 2.0 * (qyy * vy) ** 2
                            + 4.0 * qxx * qxy * vx * vxy + 4.0 * qxy * qyy * vxy * vy
                            + 4.0 * qxx * qyy * (vxy ** 2) + (qxy ** 2) * (vx * vy + vxy ** 2)
                        )
                        v60 = 15.0 * (vx ** 3); v51 = 15.0 * (vx ** 2) * vxy
                        v42 = 3.0 * (vx ** 2) * vy + 12.0 * vx * (vxy ** 2)
                        v33 = 9.0 * vx * vxy * vy + 6.0 * (vxy ** 3)
                        v24 = 3.0 * vx * (vy ** 2) + 12.0 * (vxy ** 2) * vy
                        v15 = 15.0 * vxy * (vy ** 2); v06 = 15.0 * (vy ** 3)
                        var_cub = (
                            (d30r ** 2) * v60 + (2.0 * d30r * d21r) * v51 + (d21r ** 2 + 2.0 * d30r * d12r) * v42
                            + (2.0 * d30r * d03r + 2.0 * d21r * d12r) * v33 + (d12r ** 2 + 2.0 * d21r * d03r) * v24
                            + (2.0 * d12r * d03r) * v15 + (d03r ** 2) * v06
                        )
                        c_xf3 = 3.0 * d30r * vx ** 2 + 3.0 * d21r * vx * vxy + d12r * (vx * vy + 2.0 * vxy ** 2) + 3.0 * d03r * vxy * vy
                        c_yf3 = 3.0 * d30r * vx * vxy + d21r * (vx * vy + 2.0 * vxy ** 2) + 3.0 * d12r * vxy * vy + 3.0 * d03r * vy ** 2
                        var_tot = var_lin + var_quad + var_cub + 2.0 * (gx * c_xf3 + gy * c_yf3)
                        c2_t = -0.5 * (k * k) * var_tot
                        c2_ok = np.isfinite(c2_t) & (np.abs(c2_t) < 1.5) & (np.real(c2_t) <= 0.15)
                        exp_full = 1j * k * (E_f3 + E_f4) + np.where(c2_ok, c2_t, 0.0)
                        ok_f = np.isfinite(exp_full) & (np.real(exp_full) <= 1.5) & (np.abs(exp_full) <= 6.0)
                        fac_f = np.where(ok_f, np.exp(np.where(ok_f, exp_full, 0.0)), 1.0)[:, None]

                        pr_ho_e = pr_e_r[hi].copy() if return_E else None
                        pr_ho_h = pr_h_r[hi].copy() if return_H else None
                        if use_ho_lap:
                            w_r = bs.w_beam[mh_r]
                            lap_m = (re_fs[mh_r, kh_r] > -10.0) & (np.abs(x1) < 3.0 * w_r) & (np.abs(y1) < 3.0 * w_r)
                            if np.any(lap_m):
                                li = np.where(lap_m)[0]
                                h_l = 1e-4 * np.maximum(w_r[li], 0.01)
                                hi_l = hi[li]
                                dE_out, dH_out = self._fbar_nf_laplacian_4pt(
                                    x1[li], y1[li], rl_r[hi_l], mh_r[li], h_l,
                                    fe_safe[hi_l] if return_E else None,
                                    fh_safe[hi_l] if return_H else None,
                                    return_E=return_E, return_H=return_H,
                                    include_nf_term=include_nf_term, use_ho_surf=True,
                                )
                                cov_x = np.where(c2_ok[li], 1j * k * (gx[li] * vx[li] + gy[li] * vxy[li] + c_xf3[li]), 0.0)[:, None]
                                cov_y = np.where(c2_ok[li], 1j * k * (gx[li] * vxy[li] + gy[li] * vy[li] + c_yf3[li]), 0.0)[:, None]
                                rf_l = rf_safe[hi_l, None]
                                if return_E:
                                    Fx_e, Fy_e, Fxx_e, Fyy_e = dE_out
                                    add_e = rf_l * (0.5 * (Fxx_e * vx[li, None] + Fyy_e * vy[li, None]) + cov_x * Fx_e + cov_y * Fy_e)
                                    pr_ho_e[li] = pr_ho_e[li] + np.where(np.isfinite(add_e).all(axis=-1)[:, None], add_e, 0.0)
                                if return_H:
                                    Fx_h, Fy_h, Fxx_h, Fyy_h = dH_out
                                    add_h = rf_l * (0.5 * (Fxx_h * vx[li, None] + Fyy_h * vy[li, None]) + cov_x * Fx_h + cov_y * Fy_h)
                                    pr_ho_h[li] = pr_ho_h[li] + np.where(np.isfinite(add_h).all(axis=-1)[:, None], add_h, 0.0)
                        if return_E:
                            Pr_HO_E[mh_r, kh_r] = pr_ho_e * fac_f
                        if return_H:
                            Pr_HO_H[mh_r, kh_r] = pr_ho_h * fac_f
            elif n_live_r < int(0.75 * M_tot * K_tot):
                # 零阶近场按 live_r 紧缩求值，跳过大量指数衰减 < -174 dB 的死对（100% 通用，零近似损失）
                mr, kr = np.where(live_r)
                a1_r, den_r, fs_r = a1[mr, kr], den[mr, kr], fs_tilde[mr, kr]
                w1 = gs.spim(-1j * k * a1_r)
                w2 = gs.spim(-1j * k * den_r / a1_r)
                with np.errstate(all="ignore"):
                    rf = (-_PI / (w1 * w2)) * np.exp(1j * k * fs_r)
                    rl_r = np.column_stack((xm[mr, kr], ym[mr, kr], zm[mr, kr]))
                    fe_raw, fh_raw = self._fbar_nf_flat(
                        xs[mr, kr], ys[mr, kr], rl_r, mr,
                        return_E=return_E, return_H=return_H,
                        include_nf_term=include_nf_term, scale_factor=None,
                        use_ho_surf=False,
                    )
                    rf_safe = np.where(np.isfinite(rf), rf, 0.0)
                    if return_E:
                        fe_safe = np.where(np.isfinite(fe_raw), fe_raw, 0.0)
                        pr_e_r = fe_safe * rf_safe[:, None]
                        Pr_E[mr, kr] = np.where(np.isfinite(pr_e_r), pr_e_r, 0.0)
                    if return_H:
                        fh_safe = np.where(np.isfinite(fh_raw), fh_raw, 0.0)
                        pr_h_r = fh_safe * rf_safe[:, None]
                        Pr_H[mr, kr] = np.where(np.isfinite(pr_h_r), pr_h_r, 0.0)
            else:
                w1 = gs.spim(-1j * k * a1)
                w2 = gs.spim(-1j * k * den / a1)
                with np.errstate(all="ignore"):
                    rf = (-_PI / (w1 * w2)) * np.exp(1j * k * fs_tilde)
                    rl_full = np.stack((xm, ym, zm), axis=-1)
                    pr_e_raw, pr_h_raw = self._fbar_nf_2d(
                        xs, ys, rl_full, return_E=return_E, return_H=return_H,
                        include_nf_term=include_nf_term, scale_factor=rf,
                    )
                if return_E:
                    Pr_E = np.where(live_r[..., None] & np.isfinite(pr_e_raw), pr_e_raw, 0.0)
                if return_H:
                    Pr_H = np.where(live_r[..., None] & np.isfinite(pr_h_raw), pr_h_raw, 0.0)

        # 2. 二维逐对 (m, k) 内区边缘剪枝（若全量边缘对均活跃则走零拷贝连续快路径）
        dxs_all, dys_all = xs - bs.xo, ys - bs.yo
        u_s_all = bs.Minv[:, 0, 0:1] * dxs_all + bs.Minv[:, 0, 1:2] * dys_all
        v_s_all = bs.Minv[:, 1, 0:1] * dxs_all + bs.Minv[:, 1, 1:2] * dys_all

        edge_sigma_eff = min(float(edge_sigma), 4.0) if use_ho else float(edge_sigma)
        all_pairs = False
        if skip_interior_edge and M_tot > 0 and K_tot > 0:
            margin_norm = edge_sigma_eff * bs.w_beam / np.maximum(bs.a_rim, 1e-12)
            thresh_rho = np.maximum(1.0 - margin_norm, 0.0)
            is_int_beam = (bs.rho0 < thresh_rho)[:, None]
            if not np.any(is_int_beam):
                all_pairs = True
                n_pairs = M_tot * K_tot
                self.last_n_edge = int(M_tot)
            else:
                Ps_E = (Pr_HO_E if use_ho else Pr_E) if return_E else None
                Ps_H = (Pr_HO_H if use_ho else Pr_H) if return_H else None
                rs2_pair = (u_s_all.real ** 2 + u_s_all.imag ** 2) + (v_s_all.real ** 2 + v_s_all.imag ** 2)
                Pr_ref = Pr_H if return_H else Pr_E
                pr_amp2 = (
                    Pr_ref[..., 0].real ** 2 + Pr_ref[..., 0].imag ** 2
                    + Pr_ref[..., 1].real ** 2 + Pr_ref[..., 1].imag ** 2
                    + Pr_ref[..., 2].real ** 2 + Pr_ref[..., 2].imag ** 2
                )
                if pr_amp2.size:
                    peak_pr_col2 = np.maximum(peak_pr_col2, np.max(pr_amp2, axis=0))
                tiny_pr = np.isfinite(pr_amp2) & (re_fs < 50.0) & (pr_amp2 < 1e-20 * np.maximum(peak_pr_col2[None, :], 1e-60))
                in_core = (rs2_pair < (thresh_rho[:, None] ** 2)) & np.isfinite(rs2_pair)

                skip_pair = is_int_beam & (in_core | tiny_pr)
                zero_far = is_int_beam & (~in_core) & tiny_pr
                if np.any(zero_far):
                    if return_E:
                        Ps_E[zero_far] = 0.0
                    if return_H:
                        Ps_H[zero_far] = 0.0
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
                m_idx = np.repeat(np.arange(M_tot, dtype=np.intp), K_tot)
                k_idx = np.tile(np.arange(K_tot, dtype=np.intp), M_tot)
                a0_p = a0.ravel()
                a1_p = a1.ravel()
                cc_p = cc.ravel()
                den_p = den.ravel()
                xs_p = xs.ravel()
                ys_p = ys.ravel()
                fs_p = fs_tilde.ravel()
                re_fs_p = re_fs.ravel()
                rl_p = np.column_stack((xm.ravel(), ym.ravel(), zm.ravel()))
                Pr_Ep = Pr_E.reshape(-1, 3) if return_E else None
                Pr_Hp = Pr_H.reshape(-1, 3) if return_H else None
                Pr_HO_Ep = Pr_HO_E.reshape(-1, 3) if (use_ho and return_E) else None
                Pr_HO_Hp = Pr_HO_H.reshape(-1, 3) if (use_ho and return_H) else None
                u_s = u_s_all.ravel()
                v_s = v_s_all.ravel()
                if use_ho:
                    ux_p = ux.ravel()
                    uy_p = uy.ravel()
                    uz_p = uz.ravel()
                    r_p = r.ravel()
                    inv_r_p = inv_r.ravel()
            else:
                a0_p = a0[m_idx, k_idx]
                a1_p = a1[m_idx, k_idx]
                cc_p = cc[m_idx, k_idx]
                den_p = den[m_idx, k_idx]
                xs_p = xs[m_idx, k_idx]
                ys_p = ys[m_idx, k_idx]
                fs_p = fs_tilde[m_idx, k_idx]
                re_fs_p = re_fs[m_idx, k_idx]
                rl_p = np.column_stack((xm[m_idx, k_idx], ym[m_idx, k_idx], zm[m_idx, k_idx]))
                Pr_Ep = Pr_E[m_idx, k_idx] if return_E else None
                Pr_Hp = Pr_H[m_idx, k_idx] if return_H else None
                Pr_HO_Ep = Pr_HO_E[m_idx, k_idx] if (use_ho and return_E) else None
                Pr_HO_Hp = Pr_HO_H[m_idx, k_idx] if (use_ho and return_H) else None
                u_s = u_s_all[m_idx, k_idx]
                v_s = v_s_all[m_idx, k_idx]
                if use_ho:
                    ux_p = ux[m_idx, k_idx]
                    uy_p = uy[m_idx, k_idx]
                    uz_p = uz[m_idx, k_idx]
                    r_p = r[m_idx, k_idx]
                    inv_r_p = inv_r[m_idx, k_idx]

            xo_p = self._xo[m_idx]
            yo_p = self._yo[m_idx]
            A1_p = self._A1[m_idx]
            A2_p = self._A2[m_idx]
            B1_p = self._B1[m_idx]
            B2_p = self._B2[m_idx]
            jac_p = self._jac[m_idx]

            _, c_e, s_e, gpp_phi_e = _solve_edge_saddle_active(
                a0_p, a1_p, cc_p, xs_p, ys_p,
                A1_p, A2_p, B1_p, B2_p, xo_p, yo_p,
                newton_iters=newton_iters, tol=1e-9, return_trig=True,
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
            f_se_tilde = fs_p - a0_p * dx_e * dx_e - a1_p * dy_e * dy_e - 2.0 * cc_p * dx_e * dy_e
            re_fse = -k * np.imag(f_se_tilde)

            stokes_bad = (~np.isfinite(re_fse)) | (re_fse > 0.5)
            has_stokes = bool(np.any(stokes_bad))
            self.last_n_stokes = int(np.sum(stokes_bad)) if has_stokes else 0

            # 紧缩过滤：同时在镜面与边缘均低于死区 (-20 ≈ -174 dB) 的非 Stokes 对严格为零，
            # 跳过全部后续 rho_1s / Sa / wofz / scale_se / 尾项计算（典型剪除 25–35% 边缘死对）
            e_act_mask = stokes_bad | (
                np.isfinite(re_fse) & (re_fse > _NF_DEAD)
            ) | ((re_fs_p > _NF_DEAD) & (re_fs_p < 50.0))
            n_e_act = int(np.sum(e_act_mask))
            if n_e_act == 0:
                if all_pairs:
                    Ps_E = np.zeros((M_tot, K_tot, 3), dtype=np.complex128) if return_E else None
                    Ps_H = np.zeros((M_tot, K_tot, 3), dtype=np.complex128) if return_H else None
                else:
                    if return_E:
                        Ps_E[m_idx, k_idx] = 0.0
                    if return_H:
                        Ps_H[m_idx, k_idx] = 0.0
            else:
                if n_e_act < n_pairs:
                    ea_i = np.where(e_act_mask)[0]
                    m_ea = m_idx[ea_i]
                    k_ea = k_idx[ea_i]
                    a0_e, a1_e, cc_e, den_e = a0_p[ea_i], a1_p[ea_i], cc_p[ea_i], den_p[ea_i]
                    xs_e, ys_e, fs_e, re_fs_e = xs_p[ea_i], ys_p[ea_i], fs_p[ea_i], re_fs_p[ea_i]
                    rl_e = rl_p[ea_i]
                    Pr_Ee = Pr_Ep[ea_i] if return_E else None
                    Pr_He = Pr_Hp[ea_i] if return_H else None
                    Pr_HO_Ee = Pr_HO_Ep[ea_i] if (use_ho and return_E) else None
                    Pr_HO_He = Pr_HO_Hp[ea_i] if (use_ho and return_H) else None
                    u_se, v_se = u_s[ea_i], v_s[ea_i]
                    xo_e, yo_e = xo_p[ea_i], yo_p[ea_i]
                    A1_e, A2_e, B1_e, B2_e, jac_e = A1_p[ea_i], A2_p[ea_i], B1_p[ea_i], B2_p[ea_i], jac_p[ea_i]
                    c_ee, s_ee, gpp_e = c_e[ea_i], s_e[ea_i], gpp_phi_e[ea_i]
                    x_ee, y_ee, gpd_e = x_e[ea_i], y_e[ea_i], gpd[ea_i]
                    f_se_e, re_fse_e, stokes_e = f_se_tilde[ea_i], re_fse[ea_i], stokes_bad[ea_i]
                    if use_ho:
                        ux_e, uy_e, uz_e = ux_p[ea_i], uy_p[ea_i], uz_p[ea_i]
                        r_e, inv_r_e = r_p[ea_i], inv_r_p[ea_i]
                else:
                    ea_i = None
                    m_ea = m_idx
                    k_ea = k_idx
                    a0_e, a1_e, cc_e, den_e = a0_p, a1_p, cc_p, den_p
                    xs_e, ys_e, fs_e, re_fs_e = xs_p, ys_p, fs_p, re_fs_p
                    rl_e = rl_p
                    Pr_Ee, Pr_He = Pr_Ep, Pr_Hp
                    Pr_HO_Ee, Pr_HO_He = Pr_HO_Ep, Pr_HO_Hp
                    u_se, v_se = u_s, v_s
                    xo_e, yo_e = xo_p, yo_p
                    A1_e, A2_e, B1_e, B2_e, jac_e = A1_p, A2_p, B1_p, B2_p, jac_p
                    c_ee, s_ee, gpp_e = c_e, s_e, gpp_phi_e
                    x_ee, y_ee, gpd_e = x_e, y_e, gpd
                    f_se_e, re_fse_e, stokes_e = f_se_tilde, re_fse, stokes_bad
                    if use_ho:
                        ux_e, uy_e, uz_e = ux_p, uy_p, uz_p
                        r_e, inv_r_e = r_p, inv_r_p

                with np.errstate(all="ignore"):
                    coef_d = jac_e / (1j * k * gpd_e)
                    if has_stokes:
                        coef_d = np.where(np.isfinite(coef_d) & (~stokes_e), coef_d, 0.0)
                        f_se_safe = np.where(stokes_e, 0.0, f_se_e)
                    else:
                        coef_d = np.where(np.isfinite(coef_d), coef_d, 0.0)
                        f_se_safe = f_se_e
                    tail_raw = 1j * _SQRT2PI * np.exp(1j * k * f_se_safe) / gs.spim(1j * k * gpp_e)
                    tail_d = np.where(np.isfinite(tail_raw), tail_raw, 0.0)
                    if has_stokes:
                        tail_d = np.where(stokes_e, 0.0, tail_d)
                diff_fac = coef_d * tail_d

                live_d = np.isfinite(diff_fac) & (diff_fac != 0.0) & (re_fse_e > _NF_DEAD)
                if has_stokes:
                    live_d = live_d & (~stokes_e)
                Pd_E = np.zeros((n_e_act, 3), dtype=np.complex128) if return_E else None
                Pd_H = np.zeros((n_e_act, 3), dtype=np.complex128) if return_H else None
                n_live_d = int(np.sum(live_d))
                if n_live_d > 0:
                    if n_live_d < int(0.85 * n_e_act):
                        pe_d, ph_d = self._fbar_nf_flat(
                            x_ee[live_d], y_ee[live_d], rl_e[live_d], m_ea[live_d],
                            return_E=return_E, return_H=return_H,
                            include_nf_term=include_nf_term, scale_factor=diff_fac[live_d],
                            use_ho_surf=use_ho,
                        )
                        if return_E:
                            Pd_E[live_d] = pe_d
                        if return_H:
                            Pd_H[live_d] = ph_d
                    else:
                        Pd_E, Pd_H = self._fbar_nf_flat(
                            x_ee, y_ee, rl_e, m_ea,
                            return_E=return_E, return_H=return_H,
                            include_nf_term=include_nf_term, scale_factor=diff_fac,
                            use_ho_surf=use_ho,
                        )

                rho_1s = gs.srep(u_se * u_se + v_se * v_se)
                rho_nz = np.abs(rho_1s) > 1e-14
                rho_safe = np.where(rho_nz, rho_1s, 1.0 + 0.0j)
                cos_psi = np.where(rho_nz, u_se / rho_safe, 1.0 + 0.0j)
                sin_psi = np.where(rho_nz, v_se / rho_safe, 0.0 + 0.0j)

                X_phi_s = self._m00[m_ea] * (-sin_psi) + self._m01[m_ea] * cos_psi
                Y_phi_s = self._m10[m_ea] * (-sin_psi) + self._m11[m_ea] * cos_psi
                gpp_phi_s_norm = -2.0 * (a0_e * X_phi_s ** 2 + 2.0 * cc_e * X_phi_s * Y_phi_s + a1_e * Y_phi_s ** 2)
                gpp_rho_1s = (4.0 * (jac_e ** 2) * den_e) / gpp_phi_s_norm

                sa_taylor = gs.srep(-0.5j * k * gpp_rho_1s) * (1.0 - rho_1s)
                sa_exact = np.sqrt(1j * k * (fs_e - f_se_safe))
                sa_exact = np.where(np.real(sa_exact) * np.real(sa_taylor) < 0.0, -sa_exact, sa_exact)
                use_taylor = (np.abs(sa_exact) < bs.taylor_sa_thresh) & rho_nz
                Sa = np.where(use_taylor, sa_taylor, sa_exact)

                pos_re = np.real(Sa) > 0.0
                z_w = np.where(pos_re, 1j * Sa, -1j * Sa)
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    if has_stokes:
                        w_live = (~stokes_e) & np.isfinite(re_fse_e)
                        W_sa = np.zeros_like(z_w)
                        if np.any(w_live):
                            w_sub = wofz(z_w[w_live])
                            W_sa[w_live] = np.where(np.isfinite(w_sub), w_sub, 0.0)
                    else:
                        W_sa = wofz(z_w)
                        W_sa = np.where(np.isfinite(W_sa), W_sa, 0.0)
                    exp_diff = np.where(use_taylor, -Sa * Sa, 1j * k * (f_se_safe - fs_e))
                    scale_se = np.exp(np.clip(np.real(exp_diff), -700.0, 50.0) + 1j * np.imag(exp_diff))
                    pr_e_se = (Pr_Ee * scale_se[:, None]) if return_E else None
                    pr_h_se = (Pr_He * scale_se[:, None]) if return_H else None

                    need_base = ((re_fs_e >= 50.0) | (re_fs_e <= _NF_DEAD)) & np.isfinite(re_fse_e) & (re_fse_e > _NF_DEAD)
                    if has_stokes:
                        need_base = need_base & (~stokes_e)
                    if np.any(need_base):
                        nb_a1 = a1_e[need_base]
                        nb_den = den_e[need_base]
                        nb_w1 = gs.spim(-1j * k * nb_a1)
                        nb_w2 = gs.spim(-1j * k * nb_den / nb_a1)
                        nb_exp_se = np.where(
                            use_taylor[need_base],
                            np.exp(1j * k * fs_e[need_base] - Sa[need_base] ** 2),
                            np.exp(1j * k * f_se_safe[need_base]),
                        )
                        nb_fac = (-_PI / (nb_w1 * nb_w2)) * nb_exp_se
                        pr_e_nb, pr_h_nb = self._fbar_nf_flat(
                            xs_e[need_base], ys_e[need_base], rl_e[need_base], m_ea[need_base],
                            return_E=return_E, return_H=return_H,
                            include_nf_term=include_nf_term, scale_factor=nb_fac,
                            use_ho_surf=use_ho,
                        )
                        if return_E:
                            pr_e_se[need_base] = np.where(np.isfinite(pr_e_nb), pr_e_nb, 0.0)
                        if return_H:
                            pr_h_se[need_base] = np.where(np.isfinite(pr_h_nb), pr_h_nb, 0.0)

                    half_W = (0.5 * W_sa)[:, None]
                    pole_w = (1.0 / (2.0 * _SQRTPI * Sa))[:, None]
                    at_pole = np.abs(Sa) < bs.pole_cancel_eps

                    Ps_E_act = None
                    Ps_H_act = None
                    if use_ho:
                        # 无极点加性尾部分解（Zero-Pole Additive Tail Decomposition）：
                        #   Re(Sa) > 0: Ps = Pr_HO + (-½W·Pr_se + pole + Pd) · exp(jk Δ_tail)
                        #   Re(Sa) <= 0: Ps = (+½W·Pr_se + pole + Pd) · exp(jk Δ_tail)
                        # 分母仅为 1 与上半平面零点严格为空的 Faddeeva 函数 W(±i Sa)，彻底消除干涉零点极点与吉布斯振荡
                        tail_E = None
                        if return_E:
                            pr_e_se = np.where(np.isfinite(pr_e_se), pr_e_se, 0.0)
                            if has_stokes:
                                pr_e_se = np.where(stokes_e[:, None], 0.0, pr_e_se)
                            term_erfc_e = half_W * pr_e_se
                            term_pole_e = pole_w * pr_e_se
                            Pd_E = np.where(np.isfinite(Pd_E), Pd_E, 0.0)
                            tail_e_raw = np.where(pos_re[:, None], -term_erfc_e + term_pole_e + Pd_E, term_erfc_e + term_pole_e + Pd_E)
                            at_pole_e = at_pole | (~np.isfinite(tail_e_raw).all(axis=-1))
                            tail_E = np.where(at_pole_e[:, None], np.where(pos_re[:, None], -term_erfc_e, term_erfc_e), tail_e_raw)

                        tail_H = None
                        if return_H:
                            pr_h_se = np.where(np.isfinite(pr_h_se), pr_h_se, 0.0)
                            if has_stokes:
                                pr_h_se = np.where(stokes_e[:, None], 0.0, pr_h_se)
                            term_erfc_h = half_W * pr_h_se
                            term_pole_h = pole_w * pr_h_se
                            Pd_H = np.where(np.isfinite(Pd_H), Pd_H, 0.0)
                            tail_h_raw = np.where(pos_re[:, None], -term_erfc_h + term_pole_h + Pd_H, term_erfc_h + term_pole_h + Pd_H)
                            at_pole_h = at_pole | (~np.isfinite(tail_h_raw).all(axis=-1))
                            tail_H = np.where(at_pole_h[:, None], np.where(pos_re[:, None], -term_erfc_h, term_erfc_h), tail_h_raw)

                        tail_ref = tail_H if return_H else tail_E
                        tp_amp2 = (
                            tail_ref[:, 0].real ** 2 + tail_ref[:, 0].imag ** 2
                            + tail_ref[:, 1].real ** 2 + tail_ref[:, 1].imag ** 2
                            + tail_ref[:, 2].real ** 2 + tail_ref[:, 2].imag ** 2
                        )
                        peak_ref_col2 = peak_pr_col2.copy()
                        if tp_amp2.size:
                            np.maximum.at(peak_ref_col2, k_ea, tp_amp2)
                        hp_live = (~stokes_e) & (tp_amp2 >= _HO_GATE * np.maximum(peak_ref_col2[k_ea], 1e-60)) & np.isfinite(Sa) & (np.abs(W_sa) > 1e-30)
                        if np.any(hp_live):
                            h_idx = np.where(hp_live)[0]
                            mh = m_ea[h_idx]
                            Sa_h = Sa[h_idx]
                            pos_h = pos_re[h_idx]
                            W_h = W_sa[h_idx]
                            c_h, s_h = c_ee[h_idx], s_ee[h_idx]
                            X_phi_e = -A1_e[h_idx] * s_h + A2_e[h_idx] * c_h
                            Y_phi_e = -B1_e[h_idx] * s_h + B2_e[h_idx] * c_h
                            # 由固定椭圆定向行列式 det(M) = A1*B2 - A2*B1 确定严格一致的外法向符号（全扫角零跳变）
                            det_M = A1_e[h_idx] * B2_e[h_idx] - A2_e[h_idx] * B1_e[h_idx]
                            sgn_l = np.where(det_M >= 0.0, 1.0, -1.0)
                            lx = Y_phi_e * sgn_l
                            ly = -X_phi_e * sgn_l

                            inv_2jk_h = 1.0 / (2.0j * k * den_e[h_idx])
                            sxx_h = a1_e[h_idx] * inv_2jk_h
                            sxy_h = -cc_e[h_idx] * inv_2jk_h
                            syy_h = a0_e[h_idx] * inv_2jk_h
                            su2 = lx * lx * sxx_h + 2.0 * lx * ly * sxy_h + ly * ly * syy_h
                            vx = (sxx_h * lx + sxy_h * ly) / su2
                            vy = (sxy_h * lx + syy_h * ly) / su2
                            pxx = sxx_h - su2 * vx * vx
                            pxy = sxy_h - su2 * vx * vy
                            pyy = syy_h - su2 * vy * vy

                            # 解析主支平方根 s_u = srep(2*su2) 恒满足 Re(s_u) > 0；尾部条件矩比 r1 恒无极点
                            s_u = gs.srep(2.0 * su2)
                            ue = Sa_h * s_u
                            r1 = np.where(pos_h, s_u, -s_u) / (_SQRTPI * W_h)

                            Eu1 = r1
                            Eu2 = su2 + ue * r1
                            Eu3 = (2.0 * su2 + ue * ue) * r1
                            Eu4 = 3.0 * su2 * su2 + (3.0 * su2 * ue + ue ** 3) * r1

                            vx2 = vx * vx
                            vy2 = vy * vy
                            vxy_p = vx * vy
                            E10 = vx * Eu1
                            E01 = vy * Eu1
                            E20 = vx2 * Eu2 + pxx
                            E11 = vxy_p * Eu2 + pxy
                            E02 = vy2 * Eu2 + pyy
                            E30 = (vx2 * vx) * Eu3 + 3.0 * vx * pxx * Eu1
                            E21 = (vx2 * vy) * Eu3 + (2.0 * vx * pxy + vy * pxx) * Eu1
                            E12 = (vx * vy2) * Eu3 + (2.0 * vy * pxy + vx * pyy) * Eu1
                            E03 = (vy2 * vy) * Eu3 + 3.0 * vy * pyy * Eu1
                            E40 = (vx2 * vx2) * Eu4 + 6.0 * vx2 * pxx * Eu2 + 3.0 * pxx * pxx
                            E31 = (vx2 * vxy_p) * Eu4 + 3.0 * (vx2 * pxy + vxy_p * pxx) * Eu2 + 3.0 * pxx * pxy
                            E22 = (vx2 * vy2) * Eu4 + (vx2 * pyy + 4.0 * vxy_p * pxy + vy2 * pxx) * Eu2 + (pxx * pyy + 2.0 * pxy * pxy)
                            E13 = (vxy_p * vy2) * Eu4 + 3.0 * (vy2 * pxy + vxy_p * pyy) * Eu2 + 3.0 * pyy * pxy
                            E04 = (vy2 * vy2) * Eu4 + 6.0 * vy2 * pyy * Eu2 + 3.0 * pyy * pyy

                            xs1, ys1 = xs_e[h_idx], ys_e[h_idx]
                            xs2, ys2 = xs1 * xs1, ys1 * ys1
                            xs3, ys3 = xs2 * xs1, ys2 * ys1
                            xs4, ys4 = xs2 * xs2, ys2 * ys2
                            X30 = xs3 + 3.0 * xs2 * E10 + 3.0 * xs1 * E20 + E30
                            X21 = xs2 * ys1 + 2.0 * xs1 * ys1 * E10 + xs2 * E01 + ys1 * E20 + 2.0 * xs1 * E11 + E21
                            X12 = xs1 * ys2 + ys2 * E10 + 2.0 * xs1 * ys1 * E01 + 2.0 * ys1 * E11 + xs1 * E02 + E12
                            X03 = ys3 + 3.0 * ys2 * E01 + 3.0 * ys1 * E02 + E03
                            X40 = xs4 + 4.0 * xs3 * E10 + 6.0 * xs2 * E20 + 4.0 * xs1 * E30 + E40
                            X31 = xs3 * ys1 + 3.0 * xs2 * ys1 * E10 + xs3 * E01 + 3.0 * xs1 * ys1 * E20 + 3.0 * xs2 * E11 + ys1 * E30 + 3.0 * xs1 * E21 + E31
                            X22 = xs2 * ys2 + 2.0 * xs1 * ys2 * E10 + 2.0 * xs2 * ys1 * E01 + ys2 * E20 + 4.0 * xs1 * ys1 * E11 + xs2 * E02 + 2.0 * ys1 * E21 + 2.0 * xs1 * E12 + E22
                            X13 = xs1 * ys3 + ys3 * E10 + 3.0 * xs1 * ys2 * E01 + 3.0 * ys2 * E11 + 3.0 * xs1 * ys1 * E02 + 3.0 * ys1 * E12 + xs1 * E03 + E13
                            X04 = ys4 + 4.0 * ys3 * E01 + 6.0 * ys2 * E02 + 4.0 * ys1 * E03 + E04

                            d30h, d21h, d12h, d03h, d40h, d31h, d22h, d13h, d04h = self._compute_d3_d4_cached(
                                mh, ux_e[h_idx], uy_e[h_idx], uz_e[h_idx], r_e[h_idx], inv_r_e[h_idx],
                            )
                            E_f3 = d30h * X30 + d21h * X21 + d12h * X12 + d03h * X03
                            E_f4 = d40h * X40 + d31h * X31 + d22h * X22 + d13h * X13 + d04h * X04

                            Vxx = E20 - E10 * E10
                            Vxy = E11 - E10 * E01
                            Vyy = E02 - E01 * E01
                            Ex = xs1 + E10
                            Ey = ys1 + E01
                            gx_t = 3.0 * d30h * Ex * Ex + 2.0 * d21h * Ex * Ey + d12h * Ey * Ey
                            gy_t = d21h * Ex * Ex + 2.0 * d12h * Ex * Ey + 3.0 * d03h * Ey * Ey
                            var_lin_t = gx_t * gx_t * Vxx + 2.0 * gx_t * gy_t * Vxy + gy_t * gy_t * Vyy
                            c2_t = -0.5 * (k * k) * var_lin_t
                            c2_ok = np.isfinite(c2_t) & (np.abs(c2_t) < 1.5) & (np.real(c2_t) <= 0.15)
                            exp_tail = 1j * k * (E_f3 + E_f4) + np.where(c2_ok, c2_t, 0.0)
                            ok_t = np.isfinite(exp_tail) & (np.real(exp_tail) <= 1.5) & (np.abs(exp_tail) <= 6.0)
                            fac_t = np.where(ok_t, np.exp(np.where(ok_t, exp_tail, 0.0)), 1.0)[:, None]
                            if return_E:
                                tail_E[h_idx] = tail_E[h_idx] * fac_t
                            if return_H:
                                tail_H[h_idx] = tail_H[h_idx] * fac_t

                        if return_E:
                            Ps_E_act = np.where(pos_re[:, None], Pr_HO_Ee + tail_E, tail_E)
                        if return_H:
                            Ps_H_act = np.where(pos_re[:, None], Pr_HO_He + tail_H, tail_H)
                    else:
                        if return_E:
                            pr_e_se = np.where(np.isfinite(pr_e_se), pr_e_se, 0.0)
                            if has_stokes:
                                pr_e_se = np.where(stokes_e[:, None], 0.0, pr_e_se)
                            term_erfc_e = half_W * pr_e_se
                            term_pole_e = pole_w * pr_e_se
                            Pr_E_half = np.where(pos_re[:, None], Pr_Ee - term_erfc_e, term_erfc_e)
                            Pr_E_T = np.where(pos_re[:, None], Pr_Ee - term_erfc_e + term_pole_e, term_erfc_e + term_pole_e)
                            Pd_E = np.where(np.isfinite(Pd_E), Pd_E, 0.0)
                            Ps_E_lit = Pr_E_T + Pd_E
                            at_pole_e = at_pole | (~np.isfinite(Ps_E_lit).all(axis=-1))
                            Ps_E_act = np.where(at_pole_e[:, None], Pr_E_half, Ps_E_lit)

                        if return_H:
                            pr_h_se = np.where(np.isfinite(pr_h_se), pr_h_se, 0.0)
                            if has_stokes:
                                pr_h_se = np.where(stokes_e[:, None], 0.0, pr_h_se)
                            term_erfc_h = half_W * pr_h_se
                            term_pole_h = pole_w * pr_h_se
                            Pr_H_half = np.where(pos_re[:, None], Pr_He - term_erfc_h, term_erfc_h)
                            Pr_H_T = np.where(pos_re[:, None], Pr_He - term_erfc_h + term_pole_h, term_erfc_h + term_pole_h)
                            Pd_H = np.where(np.isfinite(Pd_H), Pd_H, 0.0)
                            Ps_H_lit = Pr_H_T + Pd_H
                            at_pole_h = at_pole | (~np.isfinite(Ps_H_lit).all(axis=-1))
                            Ps_H_act = np.where(at_pole_h[:, None], Pr_H_half, Ps_H_lit)

                    # 轴向环形焦散保护：|k * g''_phi| < 2.0 且 |rho_1s| < 0.5 时改用精确 16 点周期梯形积分
                    ring_caustic = (np.abs(k * gpp_e) < 2.0) & (np.abs(rho_1s) < 0.5) & np.isfinite(re_fse_e) & (re_fse_e > _NF_DEAD)
                    if has_stokes:
                        ring_caustic = ring_caustic & (~stokes_e)
                    if np.any(ring_caustic):
                        rc_idx = np.where(ring_caustic)[0]
                        n_phi_q = 16
                        phi_q = (2.0 * _PI / n_phi_q) * np.arange(n_phi_q, dtype=float)
                        cq, sq = np.cos(phi_q)[None, :], np.sin(phi_q)[None, :]
                        a0_c = a0_e[rc_idx, None]
                        a1_c = a1_e[rc_idx, None]
                        cc_c = cc_e[rc_idx, None]
                        xs_c = xs_e[rc_idx, None]
                        ys_c = ys_e[rc_idx, None]
                        fs_c = fs_e[rc_idx, None]
                        Xr_c = A1_e[rc_idx, None] * cq + A2_e[rc_idx, None] * sq
                        Yr_c = B1_e[rc_idx, None] * cq + B2_e[rc_idx, None] * sq
                        xe_c = xo_e[rc_idx, None] + Xr_c
                        ye_c = yo_e[rc_idx, None] + Yr_c
                        dx_c = xe_c - xs_c
                        dy_c = ye_c - ys_c
                        fx_c = -2.0 * (a0_c * dx_c + cc_c * dy_c)
                        fy_c = -2.0 * (a1_c * dy_c + cc_c * dx_c)
                        gpd_c = fx_c * Xr_c + fy_c * Yr_c
                        fe_c = fs_c - a0_c * dx_c ** 2 - a1_c * dy_c ** 2 - 2.0 * cc_c * dx_c * dy_c
                        m_rep = np.repeat(m_ea[rc_idx], n_phi_q)
                        rl_rep = np.repeat(rl_e[rc_idx], n_phi_q, axis=0)
                        w_q = ((2.0 * _PI / n_phi_q) * jac_e[rc_idx, None] / (1j * k * gpd_c)) * np.exp(1j * k * fe_c)
                        w_q = np.where(np.isfinite(w_q), w_q, 0.0)
                        Fe_Eq, Fe_Hq = self._fbar_nf_flat(
                            xe_c.ravel(), ye_c.ravel(), rl_rep, m_rep,
                            return_E=return_E, return_H=return_H,
                            include_nf_term=include_nf_term, scale_factor=w_q.ravel(),
                            use_ho_surf=use_ho,
                        )
                        if return_E:
                            pr_rc_e = Pr_HO_Ee[rc_idx] if use_ho else Pr_Ee[rc_idx]
                            Ps_E_act[rc_idx] = pr_rc_e + np.sum(Fe_Eq.reshape(rc_idx.size, n_phi_q, 3), axis=1)
                        if return_H:
                            pr_rc_h = Pr_HO_He[rc_idx] if use_ho else Pr_He[rc_idx]
                            Ps_H_act[rc_idx] = pr_rc_h + np.sum(Fe_Hq.reshape(rc_idx.size, n_phi_q, 3), axis=1)

                    # Stokes 非物理反鞍点护栏回退：在实边缘有效高斯支集 [-hw, hw] 上做 Nyquist 自适应梯形积分
                    if has_stokes:
                        sb_idx = np.where(stokes_e)[0]
                        w_sb = bs.w_beam[m_ea[sb_idx]]
                        a_sb = np.maximum(bs.a_rim[m_ea[sb_idx]], 1e-12)
                        hw_arr = np.minimum(_PI, np.maximum(0.45, 3.8 * w_sb / a_sb))
                        a0_c0, a1_c0, cc_c0 = a0_e[sb_idx], a1_e[sb_idx], cc_e[sb_idx]
                        xs_c0, ys_c0 = xs_e[sb_idx], ys_e[sb_idx]
                        b0_c0 = 2.0 * (a0_c0 * xs_c0 + cc_c0 * ys_c0)
                        b1_c0 = 2.0 * (a1_c0 * ys_c0 + cc_c0 * xs_c0)
                        arc_max = np.hypot(A2_e[sb_idx], B2_e[sb_idx]) * hw_arr
                        ph_lin = k * (np.abs(b0_c0.real) * np.abs(A2_e[sb_idx]) + np.abs(b1_c0.real) * np.abs(B2_e[sb_idx])) * (2.0 * hw_arr)
                        ph_quad = k * (np.abs(a0_c0.real) + np.abs(a1_c0.real)) * (arc_max ** 2)
                        ph_span = float(np.max(ph_lin + ph_quad)) if sb_idx.size else 0.0
                        n_phi_s = int(np.clip(int(np.ceil(2.5 * ph_span / _PI)) + 24, 32, 256))
                        phi_s = hw_arr[:, None] * np.linspace(-1.0, 1.0, n_phi_s)[None, :]
                        dphi_s = (2.0 * hw_arr / (n_phi_s - 1))[:, None]
                        wt_s = np.ones(n_phi_s, dtype=float)
                        wt_s[0] = 0.5
                        wt_s[-1] = 0.5
                        cs_q, ss_q = np.cos(phi_s), np.sin(phi_s)
                        a0_c, a1_c, cc_c = a0_c0[:, None], a1_c0[:, None], cc_c0[:, None]
                        xs_c, ys_c, fs_c = xs_c0[:, None], ys_c0[:, None], fs_e[sb_idx, None]
                        Xr_c = A1_e[sb_idx, None] * cs_q + A2_e[sb_idx, None] * ss_q
                        Yr_c = B1_e[sb_idx, None] * cs_q + B2_e[sb_idx, None] * ss_q
                        xe_c, ye_c = xo_e[sb_idx, None] + Xr_c, yo_e[sb_idx, None] + Yr_c
                        dx_c, dy_c = xe_c - xs_c, ye_c - ys_c
                        fx_c = -2.0 * (a0_c * dx_c + cc_c * dy_c)
                        fy_c = -2.0 * (a1_c * dy_c + cc_c * dx_c)
                        gpd_c = fx_c * Xr_c + fy_c * Yr_c
                        fe_c = fs_c - a0_c * dx_c ** 2 - a1_c * dy_c ** 2 - 2.0 * cc_c * dx_c * dy_c
                        gpd_safe = np.where(np.abs(gpd_c) > 1e-12, gpd_c, np.nan)
                        w_q = (dphi_s * wt_s[None, :] * jac_e[sb_idx, None] / (1j * k * gpd_safe)) * np.exp(1j * k * fe_c)
                        w_q = np.where(np.isfinite(w_q), w_q, 0.0)
                        m_rep = np.repeat(m_ea[sb_idx], n_phi_s)
                        rl_rep = np.repeat(rl_e[sb_idx], n_phi_s, axis=0)
                        Fe_Eq, Fe_Hq = self._fbar_nf_flat(
                            xe_c.ravel(), ye_c.ravel(), rl_rep, m_rep,
                            return_E=return_E, return_H=return_H,
                            include_nf_term=include_nf_term, scale_factor=w_q.ravel(),
                            use_ho_surf=use_ho,
                        )
                        inside_sb = (np.real(rho_1s[sb_idx]) < 1.0)[:, None]
                        if return_E:
                            pr_sb_e = Pr_HO_Ee[sb_idx] if use_ho else Pr_Ee[sb_idx]
                            Ps_E_act[sb_idx] = np.where(inside_sb, pr_sb_e, 0.0) + np.sum(Fe_Eq.reshape(sb_idx.size, n_phi_s, 3), axis=1)
                        if return_H:
                            pr_sb_h = Pr_HO_He[sb_idx] if use_ho else Pr_He[sb_idx]
                            Ps_H_act[sb_idx] = np.where(inside_sb, pr_sb_h, 0.0) + np.sum(Fe_Hq.reshape(sb_idx.size, n_phi_s, 3), axis=1)

                    if all_pairs:
                        if ea_i is None:
                            Ps_E = Ps_E_act.reshape(M_tot, K_tot, 3) if return_E else None
                            Ps_H = Ps_H_act.reshape(M_tot, K_tot, 3) if return_H else None
                        else:
                            if return_E:
                                Ps_E = np.zeros((M_tot * K_tot, 3), dtype=np.complex128)
                                Ps_E[ea_i] = Ps_E_act
                                Ps_E = Ps_E.reshape(M_tot, K_tot, 3)
                            else:
                                Ps_E = None
                            if return_H:
                                Ps_H = np.zeros((M_tot * K_tot, 3), dtype=np.complex128)
                                Ps_H[ea_i] = Ps_H_act
                                Ps_H = Ps_H.reshape(M_tot, K_tot, 3)
                            else:
                                Ps_H = None
                    else:
                        if ea_i is None:
                            if return_E:
                                Ps_E[m_idx, k_idx] = Ps_E_act
                            if return_H:
                                Ps_H[m_idx, k_idx] = Ps_H_act
                        else:
                            if return_E:
                                Ps_E[m_idx, k_idx] = 0.0
                                Ps_E[m_idx[ea_i], k_idx[ea_i]] = Ps_E_act
                            if return_H:
                                Ps_H[m_idx, k_idx] = 0.0
                                Ps_H[m_idx[ea_i], k_idx[ea_i]] = Ps_H_act
        elif all_pairs:
            Ps_E = Pr_HO_E if (use_ho and return_E) else Pr_E
            Ps_H = Pr_HO_H if (use_ho and return_H) else Pr_H

        if return_E:
            P_E_env = np.empty_like(Ps_E)
            p0, p1, p2 = Ps_E[..., 0], Ps_E[..., 1], Ps_E[..., 2]
            P_E_env[..., 0] = p0 * self._r00 + p1 * self._r10 + p2 * self._r20
            P_E_env[..., 1] = p0 * self._r01 + p1 * self._r11 + p2 * self._r21
            P_E_env[..., 2] = p0 * self._r02 + p1 * self._r12 + p2 * self._r22
        else:
            P_E_env = None
        if return_H:
            P_H_env = np.empty_like(Ps_H)
            q0, q1, q2 = Ps_H[..., 0], Ps_H[..., 1], Ps_H[..., 2]
            P_H_env[..., 0] = q0 * self._r00 + q1 * self._r10 + q2 * self._r20
            P_H_env[..., 1] = q0 * self._r01 + q1 * self._r11 + q2 * self._r21
            P_H_env[..., 2] = q0 * self._r02 + q1 * self._r12 + q2 * self._r22
        else:
            P_H_env = None
        return P_E_env, P_H_env, r


def _auto_nf_cheb_nodes(batch_solver, span: float, dist_typ: float, n_max: int,
                        oversample: float = 2.0, min_nodes: int = 18) -> int:
    """按单束最大有效光斑空间带宽自动确定近场 Chebyshev 粗节点数。"""
    w_eff = float(np.max(batch_solver.w_beam)) if batch_solver.M > 0 else 0.0
    r_eff = max(1.5 * w_eff, 1e-6)
    ang_span = min(2.0, float(span) / max(float(dist_typ), r_eff))
    n_nyq = (batch_solver.k * r_eff / _PI) * ang_span
    K = max(int(min_nodes), int(np.ceil(oversample * n_nyq)) + 10)
    return min(K, int(n_max))


def _eval_envelopes_chunked(nf_solver: BatchChouPathakNearFieldSolver,
                            obs_points: np.ndarray,
                            return_E: bool = True,
                            return_H: bool = True,
                            skip_interior_edge: bool = True,
                            include_nf_term: bool = False,
                            max_pairs: int = 24_000,
                            n_workers: int = 0):
    """按 L3 缓存友好粒度 (M, K_chunk) <= max_pairs 分块并行求值近场包络。

    NumPy 复三角/指数运算与 SciPy `wofz` 均释放 Python GIL；对中大规模观察网格
    （M*K >= 32,000）自动并行重叠计算，线程数由 `n_workers` 或 `POGBMA_NUM_THREADS` 统一控制。
    """
    obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
    M = nf_solver.bs.M
    K = obs.shape[0]
    nw = resolve_num_workers(n_workers)
    nf_solver._sync_ho_flat_cache()
    # 切片粒度严格独立于线程数 nw，保证单线程与任意多线程结果逐比特一致
    k_chunk = max(4, min(int(max_pairs // max(M, 1)), max(8, int(np.ceil(K / 16)))))
    if K <= k_chunk:
        return nf_solver.evaluate_envelopes(
            obs, return_E=return_E, return_H=return_H,
            skip_interior_edge=skip_interior_edge,
            include_nf_term=include_nf_term,
        )

    slices = [(k0, min(k0 + k_chunk, K)) for k0 in range(0, K, k_chunk)]
    P_E = np.empty((M, K, 3), dtype=np.complex128) if return_E else None
    P_H = np.empty((M, K, 3), dtype=np.complex128) if return_H else None
    r_all = np.empty((M, K), dtype=float)

    def _run_slice(sl):
        k0, k1 = sl
        return k0, k1, nf_solver.evaluate_envelopes(
            obs[k0:k1], return_E=return_E, return_H=return_H,
            skip_interior_edge=skip_interior_edge,
            include_nf_term=include_nf_term,
        )

    use_workers = nw if (nw > 1 and len(slices) >= 2 and M * K >= 32_000) else 1
    if use_workers > 1:
        with _single_thread_blas_ctx():
            with ThreadPoolExecutor(max_workers=min(use_workers, len(slices))) as ex:
                results = list(ex.map(_run_slice, slices))
    else:
        results = [_run_slice(sl) for sl in slices]

    for k0, k1, (pe, ph, r_c) in results:
        if return_E:
            P_E[:, k0:k1, :] = pe
        if return_H:
            P_H[:, k0:k1, :] = ph
        r_all[:, k0:k1] = r_c
    return P_E, P_H, r_all


def compute_gbma_near_field(expansion, obs_points: np.ndarray, return_H: bool = True,
                            skip_interior_edge: bool = True, include_nf_term: bool = False,
                            max_pairs: int = 24_000, n_workers: int = 0):
    """逐点精确近场 GBMA（L3 缓存分块 + 轻量流式多线程规约），返回归一化单位 watt^(1/2) 下的 (E_near, H_near)。"""
    obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
    nf_solver = BatchChouPathakNearFieldSolver(expansion.batch_solver)
    nf_solver._sync_ho_flat_cache()
    N = obs.shape[0]
    M = expansion.batch_solver.M
    k = float(expansion.k)
    nw = resolve_num_workers(n_workers)
    # 切片粒度严格独立于线程数 nw，保证单/多线程逐比特一致
    k_chunk = max(4, min(max(16, int(max_pairs // max(M, 1))), max(8, int(np.ceil(N / 16)))))
    slices = [(k0, min(k0 + k_chunk, N)) for k0 in range(0, N, k_chunk)]

    def _run_slice(sl):
        k0, k1 = sl
        pe, ph, r_c = nf_solver.evaluate_envelopes(
            obs[k0:k1], return_E=True, return_H=return_H,
            skip_interior_edge=skip_interior_edge,
            include_nf_term=include_nf_term,
        )
        phase = np.exp(-1j * k * r_c)
        e_blk = np.einsum("mn,mni->ni", phase, pe)
        h_blk = np.einsum("mn,mni->ni", phase, ph) if return_H else None
        return k0, k1, e_blk, h_blk

    E_near = np.empty((N, 3), dtype=np.complex128)
    H_near = np.empty((N, 3), dtype=np.complex128) if return_H else None

    use_workers = nw if (nw > 1 and len(slices) >= 2 and M * N >= 32_000) else 1
    if use_workers > 1:
        with _single_thread_blas_ctx():
            with ThreadPoolExecutor(max_workers=min(use_workers, len(slices))) as ex:
                results = list(ex.map(_run_slice, slices))
    else:
        results = [_run_slice(sl) for sl in slices]

    for k0, k1, e_blk, h_blk in results:
        E_near[k0:k1] = e_blk
        if return_H:
            H_near[k0:k1] = h_blk
    return E_near, H_near


def compute_fpo_gbma_near_field_cut(expansion, obs_points: np.ndarray,
                                    scan_coord: np.ndarray | None = None,
                                    n_cheb_nodes: int = 0,
                                    return_H: bool = True,
                                    skip_interior_edge: bool = True,
                                    include_nf_term: bool = False,
                                    n_workers: int = 0):
    """一维近场切面 FPO-GBMA（剥离各束 exp(-jkr_m) + Chebyshev 重心插值；n_cheb_nodes<=0 自动定节点）。"""
    obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
    N = obs.shape[0]
    nw = resolve_num_workers(n_workers)
    if scan_coord is None:
        axis = int(np.argmax(np.ptp(obs, axis=0)))
        t_fine = obs[:, axis]
    else:
        t_fine = np.asarray(scan_coord, dtype=float)

    t_min, t_max = float(np.min(t_fine)), float(np.max(t_fine))
    if int(n_cheb_nodes) <= 0:
        r_mid = 0.5 * (obs[0] + obs[-1])
        dist_typ = float(np.mean(np.linalg.norm(r_mid[None, :] - expansion.batch_solver.O, axis=1)))
        K = _auto_nf_cheb_nodes(expansion.batch_solver, t_max - t_min, dist_typ, N)
    else:
        K = int(n_cheb_nodes)

    if K >= N:
        E_near, H_near = compute_gbma_near_field(
            expansion, obs, return_H=return_H,
            skip_interior_edge=skip_interior_edge,
            include_nf_term=include_nf_term,
            n_workers=nw,
        )
        return E_near, H_near, N

    t_coarse, W_interp = _chebyshev_barycentric_matrix(t_fine, t_min, t_max, K)
    order = np.argsort(t_fine)
    t_sorted = t_fine[order]
    obs_sorted = obs[order]
    obs_coarse = np.column_stack([
        np.interp(t_coarse, t_sorted, obs_sorted[:, c]) for c in range(3)
    ])

    nf_solver = BatchChouPathakNearFieldSolver(expansion.batch_solver)
    P_E_c, P_H_c, _ = _eval_envelopes_chunked(
        nf_solver, obs_coarse, return_H=return_H,
        skip_interior_edge=skip_interior_edge,
        include_nf_term=include_nf_term,
        n_workers=nw,
    )

    # 按波束分块用 BLAS 矩阵乘重建，兼顾速度与低峰值内存
    M = P_E_c.shape[0]
    O = expansion.batch_solver.O
    m_chunk = max(32, int(200_000 // max(N, 1)))
    E_near = np.zeros((N, 3), dtype=np.complex128)
    H_near = np.zeros((N, 3), dtype=np.complex128) if return_H else None
    for m0 in range(0, M, m_chunk):
        m1 = min(m0 + m_chunk, M)
        d = obs[None, :, :] - O[m0:m1, None, :]
        r_f = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
        ph = np.exp(-1j * expansion.k * r_f)
        P_E_f = np.matmul(W_interp[None, :, :], P_E_c[m0:m1])          # (mb, N, 3)
        E_near += np.sum(ph[..., None] * P_E_f, axis=0)
        if return_H:
            P_H_f = np.matmul(W_interp[None, :, :], P_H_c[m0:m1])
            H_near += np.sum(ph[..., None] * P_H_f, axis=0)
    return E_near, H_near, K


def _check_axis_zero_symmetry(arr: np.ndarray):
    """检测一维坐标数组是否关于 0 镜像对称；若对称则返回非负半轴、完整回填索引、翻转标志与零轴标志。"""
    if arr.size < 4:
        return False, None, None, None, None
    span = float(arr.max() - arr.min())
    if span <= 1e-12 or arr.min() >= -1e-9 * max(span, 1.0) or arr.max() <= 1e-9 * max(span, 1.0):
        return False, None, None, None, None
    tol = 1e-10 * max(span, 1.0)
    pos_mask = arr >= -tol
    arr_u = arr[pos_mask]
    if arr_u.size == 0 or arr_u.size >= arr.size:
        return False, None, None, None, None
    # 校验每个点 x 的 |x| 均精确落在 arr_u 中（兼顾奇/偶网格与非均匀对称网格）
    abs_arr = np.abs(arr)
    idx_map = np.empty(arr.size, dtype=np.intp)
    flip_mask = arr < -tol
    zero_mask = abs_arr <= tol
    for i in range(arr.size):
        j = int(np.argmin(np.abs(arr_u - abs_arr[i])))
        if abs(arr_u[j] - abs_arr[i]) > tol:
            return False, None, None, None, None
        idx_map[i] = j
    return True, arr_u, idx_map, flip_mask, zero_mask


def _detect_cartesian_mirror_folding(
    expansion,
    xg: np.ndarray,
    yg: np.ndarray,
    z_val: float,
    return_H: bool,
    skip_interior_edge: bool,
    include_nf_term: bool,
    tol: float = 1e-4,
):
    """三层零误判黑盒笛卡尔镜像折叠检测（自动支持轴对称 4×、单轴偏馈 2×、3D 非对称 0 风险回退）。

    1. 网格对称性：检查 xg / yg 是否关于 x=0 / y=0 严格对称；
    2. 波束点云对称性：用 cKDTree 验证波束中心 O 镜像重合 < 1e-9；
    3. 黑盒电磁宇称双探针校验：在两个非退化黄金分割点实测 E/H 严格满足麦克斯韦镜像宇称 (< -80 dB)。
    """
    bs = expansion.batch_solver
    if bs.M == 0 or (xg.size * yg.size) < 64:
        return None

    ok_yz, xg_u, ix_map, flip_x, zero_x = _check_axis_zero_symmetry(xg)
    ok_xz, yg_u, iy_map, flip_y, zero_y = _check_axis_zero_symmetry(yg)
    if (not ok_yz) and (not ok_xz):
        return None

    # 第 2 层：波束点云 O 几何镜像重合校验（对偏馈 ox!=0, oy=0，yz 自动淘汰而 xz 保留！）
    O = bs.O
    scale_O = max(1.0, float(np.max(np.linalg.norm(O, axis=-1))))
    tree = cKDTree(O)
    if ok_xz:
        O_xz = O.copy()
        O_xz[:, 1] = -O_xz[:, 1]
        d_xz, _ = tree.query(O_xz, k=1)
        if float(np.max(d_xz)) > 1e-8 * scale_O:
            ok_xz = False
    if ok_yz:
        O_yz = O.copy()
        O_yz[:, 0] = -O_yz[:, 0]
        d_yz, _ = tree.query(O_yz, k=1)
        if float(np.max(d_yz)) > 1e-8 * scale_O:
            ok_yz = False
    if (not ok_yz) and (not ok_xz):
        return None

    # 第 3 层：双黄金分割非退化探针黑盒电磁宇称校验
    x_min, x_max = float(xg.min()), float(xg.max())
    y_min, y_max = float(yg.min()), float(yg.max())
    span_x = max(x_max - x_min, 1e-6)
    span_y = max(y_max - y_min, 1e-6)
    px1 = (0.382 * x_max) if ok_yz else (x_min + 0.382 * span_x)
    px2 = (0.618 * x_max) if ok_yz else (x_min + 0.618 * span_x)
    py1 = (0.517 * y_max) if ok_xz else (y_min + 0.517 * span_y)
    py2 = (0.763 * y_max) if ok_xz else (y_min + 0.763 * span_y)

    probes = [[px1, py1, float(z_val)], [px2, py2, float(z_val)]]
    idx_xz = None
    idx_yz = None
    if ok_xz:
        idx_xz = len(probes)
        probes.append([px1, -py1, float(z_val)])
        probes.append([px2, -py2, float(z_val)])
    if ok_yz:
        idx_yz = len(probes)
        probes.append([-px1, py1, float(z_val)])
        probes.append([-px2, py2, float(z_val)])

    E_p, H_p = compute_gbma_near_field(
        expansion, np.asarray(probes, dtype=float),
        return_H=return_H, skip_interior_edge=skip_interior_edge,
        include_nf_term=include_nf_term, n_workers=1,
    )
    e_norm0 = float(np.linalg.norm(E_p[0]))
    e_norm1 = float(np.linalg.norm(E_p[1]))
    if e_norm0 < 1e-24 or e_norm1 < 1e-24:
        return None

    def _match_parity(i_m: int, candidates):
        for sE, sH in candidates:
            ok = True
            for k_p in (0, 1):
                nE = max(float(np.linalg.norm(E_p[k_p])), 1e-30)
                if float(np.linalg.norm(E_p[i_m + k_p] - sE * E_p[k_p])) / nE > tol:
                    ok = False
                    break
                if return_H:
                    nH = max(float(np.linalg.norm(H_p[k_p])), 1e-30)
                    if float(np.linalg.norm(H_p[i_m + k_p] - sH * H_p[k_p])) / nH > tol:
                        ok = False
                        break
            if ok:
                return sE, sH
        return None

    xz_par = None
    if ok_xz and idx_xz is not None:
        xz_par = _match_parity(
            idx_xz,
            [
                (np.array([1.0, -1.0, 1.0]), np.array([-1.0, 1.0, -1.0])),
                (np.array([-1.0, 1.0, -1.0]), np.array([1.0, -1.0, 1.0])),
            ],
        )
    yz_par = None
    if ok_yz and idx_yz is not None:
        yz_par = _match_parity(
            idx_yz,
            [
                (np.array([1.0, -1.0, -1.0]), np.array([-1.0, 1.0, 1.0])),
                (np.array([-1.0, 1.0, 1.0]), np.array([1.0, -1.0, -1.0])),
            ],
        )

    if xz_par is None and yz_par is None:
        return None

    return {
        "use_yz": yz_par is not None,
        "use_xz": xz_par is not None,
        "xg_u": xg_u if yz_par is not None else xg,
        "yg_u": yg_u if xz_par is not None else yg,
        "ix_map": ix_map if yz_par is not None else None,
        "iy_map": iy_map if xz_par is not None else None,
        "flip_x": flip_x if yz_par is not None else None,
        "flip_y": flip_y if xz_par is not None else None,
        "zero_x": zero_x if yz_par is not None else None,
        "zero_y": zero_y if xz_par is not None else None,
        "sE_yz": yz_par[0] if yz_par is not None else None,
        "sH_yz": yz_par[1] if yz_par is not None else None,
        "sE_xz": xz_par[0] if xz_par is not None else None,
        "sH_xz": xz_par[1] if xz_par is not None else None,
    }


def _reconstruct_2d_envelopes(
    xg: np.ndarray,
    yg: np.ndarray,
    z_val: float,
    k: float,
    O_act: np.ndarray,
    P_E_act: np.ndarray,
    P_H_act: np.ndarray | None,
    Wx: np.ndarray | None,
    Wy: np.ndarray | None,
    amp_max: float,
    beam_tol_db: float,
    n_workers: int,
    use_numba: bool,
):
    """将活跃波束的 2D Chebyshev 粗包络高速重建至 (Nx, Ny, 3) 精细网格。

    优先走零大内存 Numba stride-1 融合核（带行/像素级死区跳算，严格 fastmath=False IEEE 精确）；
    若无 Numba 或仅单轴插值，自动无缝回退至大矩阵 Fat-DGEMM + ThreadPoolExecutor 多线程重建。
    """
    Nx, Ny = xg.size, yg.size
    M_a, Kx, Ky, _ = P_E_act.shape
    return_H = P_H_act is not None

    if M_a == 0:
        E_zero = np.zeros((Nx, Ny, 3), dtype=np.complex128)
        H_zero = np.zeros((Nx, Ny, 3), dtype=np.complex128) if return_H else None
        return E_zero, H_zero

    thr_ratio = 10.0 ** (float(beam_tol_db) / 20.0) if beam_tol_db < 0.0 else 0.0
    thr2 = (thr_ratio * float(amp_max)) ** 2

    # 路径 A: Numba 零大内存全融合核（Wx + Wy + 相位一步直达，单缓存行交错布局 + 精确零节点跳算）
    if use_numba and _HAS_NUMBA and (M_a * Nx * Ny >= 100_000):
        nw_nb = max(1, min(int(n_workers), _NUMBA_MAX_THREADS))
        _nb_set_threads(nw_nb)
        xs_c = np.ascontiguousarray(xg, dtype=np.float64)
        ys_c = np.ascontiguousarray(yg, dtype=np.float64)
        O_c = np.ascontiguousarray(O_act, dtype=np.float64)
        Wx_c = np.ascontiguousarray(Wx if Wx is not None else np.eye(Nx, dtype=np.float64), dtype=np.float64)
        Wy_c = np.ascontiguousarray(Wy if Wy is not None else np.eye(Ny, dtype=np.float64), dtype=np.float64)

        # (M_a, Kx, Ky, 3) -> 交错 6 分量单缓存行 (M_a, Ky, Kx, 6)
        Pe6 = np.empty((M_a, Ky, Kx, 6), dtype=np.float64)
        Pe_t = P_E_act.transpose(0, 2, 1, 3)
        Pe6[..., 0] = Pe_t.real[..., 0]; Pe6[..., 1] = Pe_t.imag[..., 0]
        Pe6[..., 2] = Pe_t.real[..., 1]; Pe6[..., 3] = Pe_t.imag[..., 1]
        Pe6[..., 4] = Pe_t.real[..., 2]; Pe6[..., 5] = Pe_t.imag[..., 2]
        node_amp2 = np.sum(Pe6 * Pe6, axis=3)  # (M_a, Ky, Kx)

        Ph6 = None
        if return_H:
            Ph6 = np.empty((M_a, Ky, Kx, 6), dtype=np.float64)
            Ph_t = P_H_act.transpose(0, 2, 1, 3)
            Ph6[..., 0] = Ph_t.real[..., 0]; Ph6[..., 1] = Ph_t.imag[..., 0]
            Ph6[..., 2] = Ph_t.real[..., 1]; Ph6[..., 3] = Ph_t.imag[..., 1]
            Ph6[..., 4] = Ph_t.real[..., 2]; Ph6[..., 5] = Ph_t.imag[..., 2]
            node_amp2 = node_amp2 + np.sum(Ph6 * Ph6, axis=3)

        # 精确非零粗节点区间 [kx_lo, kx_hi)（阈值比 beam_tol_db 严格 20 dB，无损跳算零区）
        node_thr2 = thr2 * 0.01 if thr2 > 0.0 else 0.0
        nz_mask = node_amp2 > node_thr2
        has_nz = np.any(nz_mask, axis=2)
        kx_lo = np.ascontiguousarray(np.where(has_nz, np.argmax(nz_mask, axis=2), Kx), dtype=np.int32)
        kx_hi = np.ascontiguousarray(np.where(has_nz, Kx - np.argmax(nz_mask[:, :, ::-1], axis=2), 0), dtype=np.int32)

        E_re = np.zeros((Nx, Ny, 3), dtype=np.float64)
        E_im = np.zeros((Nx, Ny, 3), dtype=np.float64)
        if return_H:
            H_re = np.zeros((Nx, Ny, 3), dtype=np.float64)
            H_im = np.zeros((Nx, Ny, 3), dtype=np.float64)
            _numba_fused_wx_wy_phase_2(
                xs_c, ys_c, float(z_val), float(k), O_c,
                Pe6, Ph6, kx_lo, kx_hi, Wx_c, Wy_c,
                E_re, E_im, H_re, H_im, thr2, thr2,
            )
            return E_re + 1j * E_im, H_re + 1j * H_im

        _numba_fused_wx_wy_phase_1(
            xs_c, ys_c, float(z_val), float(k), O_c,
            Pe6, kx_lo, kx_hi, Wx_c, Wy_c,
            E_re, E_im, thr2, thr2,
        )
        return E_re + 1j * E_im, None

    # 路径 B: 纯 NumPy 大矩阵 Fat-DGEMM + 多线程兜底（零额外依赖）
    Xf, Yf = np.meshgrid(xg, yg, indexing="ij")
    obs_fine = np.stack([Xf.ravel(), Yf.ravel(), np.full(Nx * Ny, float(z_val))], axis=-1)
    Wx_T = np.ascontiguousarray(Wx.T) if Wx is not None else None
    Wy_T = np.ascontiguousarray(Wy.T) if Wy is not None else None
    step = max(8, min(32, int(240_000 // max(Nx * Ny, 1))))

    def _run_chunk(idxs):
        acc_e = np.zeros((Nx, Ny, 3), dtype=np.complex128)
        acc_h = np.zeros((Nx, Ny, 3), dtype=np.complex128) if return_H else None
        for s0 in range(0, idxs.size, step):
            sub = idxs[s0 : min(s0 + step, idxs.size)]
            b = sub.size
            d = obs_fine[None, :, :] - O_act[sub, None, :]
            r_f = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
            ph = np.exp(-1j * k * r_f).reshape(b, Nx, Ny, 1)

            pe = P_E_act[sub]  # (b, Kx, Ky, 3)
            if Wx_T is not None:
                pe = (pe.transpose(0, 2, 3, 1).reshape(b * Ky * 3, Kx) @ Wx_T).reshape(b, Ky, 3, Nx).transpose(0, 3, 1, 2)
            if Wy_T is not None:
                pe = (pe.transpose(0, 1, 3, 2).reshape(b * Nx * 3, Ky) @ Wy_T).reshape(b, Nx, 3, Ny).transpose(0, 1, 3, 2)
            acc_e += np.sum(ph * pe, axis=0)

            if return_H:
                phb = P_H_act[sub]
                if Wx_T is not None:
                    phb = (phb.transpose(0, 2, 3, 1).reshape(b * Ky * 3, Kx) @ Wx_T).reshape(b, Ky, 3, Nx).transpose(0, 3, 1, 2)
                if Wy_T is not None:
                    phb = (phb.transpose(0, 1, 3, 2).reshape(b * Nx * 3, Ky) @ Wy_T).reshape(b, Nx, 3, Ny).transpose(0, 1, 3, 2)
                acc_h += np.sum(ph * phb, axis=0)
        return acc_e, acc_h

    use_w = int(n_workers) if (int(n_workers) > 1 and M_a >= 32 and M_a * Nx * Ny >= 200_000) else 1
    if use_w > 1:
        chunks = [c for c in np.array_split(np.arange(M_a), use_w * 2) if c.size > 0]
        with ThreadPoolExecutor(max_workers=min(use_w, len(chunks))) as ex:
            parts = list(ex.map(_run_chunk, chunks))
        E_out = sum(p[0] for p in parts)
        H_out = sum(p[1] for p in parts) if return_H else None
        return E_out, H_out
    return _run_chunk(np.arange(M_a))


def compute_fpo_gbma_near_field_2d(expansion, x_grid: np.ndarray, y_grid: np.ndarray,
                                   z_val: float, nx_cheb: int = 0, ny_cheb: int = 0,
                                   return_H: bool = True,
                                   skip_interior_edge: bool = True,
                                   include_nf_term: bool = False,
                                   n_workers: int = 0,
                                   beam_tol_db: float = -120.0,
                                   auto_symmetry: bool = True,
                                   use_numba: bool = True):
    """二维 z = z_val 平面近场 FPO-GBMA（可分离 2D Chebyshev + 活跃波束剪枝 + Numba 融合核 + 三层自检镜像折叠）。

    加速与通用性：
    - 100% 通用核心（无任何对称假设）：零阶 `live_r` 紧缩 + `-120 dB` 活跃波束与逐行/像素死区跳算
      + 零大内存 Numba stride-1 融合重建（无 Numba 自动回退 Fat-DGEMM 多线程），线程数由
      `n_workers` 或环境变量 `POGBMA_NUM_THREADS` 统一控制；
    - 可选三层黑盒镜像自检（`auto_symmetry=True`）：轴对称自动 4× 象限折叠，单轴偏馈自动 2× 半平面折叠，
      任意三维非对称构型 < 1 ms 自动零风险回退至全平面计算。
    """
    xg_full = np.asarray(x_grid, dtype=float)
    yg_full = np.asarray(y_grid, dtype=float)
    nw = resolve_num_workers(n_workers)

    # 1. 可选三层黑盒镜像自检折叠（仅在非手动覆盖或大网格上启用）
    sym = None
    if auto_symmetry and (xg_full.size * yg_full.size) >= 400:
        sym = _detect_cartesian_mirror_folding(
            expansion, xg_full, yg_full, float(z_val),
            return_H=return_H, skip_interior_edge=skip_interior_edge,
            include_nf_term=include_nf_term,
        )

    xg = sym["xg_u"] if sym is not None else xg_full
    yg = sym["yg_u"] if sym is not None else yg_full
    Nx, Ny = xg.size, yg.size

    r_mid = np.array([0.5 * (xg.min() + xg.max()), 0.5 * (yg.min() + yg.max()), float(z_val)])
    dist_typ = float(np.mean(np.linalg.norm(r_mid[None, :] - expansion.batch_solver.O, axis=1)))
    Kx_req = (_auto_nf_cheb_nodes(expansion.batch_solver, float(xg.max() - xg.min()), dist_typ, Nx + 1, min_nodes=16)
              if int(nx_cheb) <= 0 else int(nx_cheb))
    Ky_req = (_auto_nf_cheb_nodes(expansion.batch_solver, float(yg.max() - yg.min()), dist_typ, Ny + 1, min_nodes=16)
              if int(ny_cheb) <= 0 else int(ny_cheb))

    use_wx = Kx_req < Nx
    use_wy = Ky_req < Ny
    if (not use_wx) and (not use_wy):
        # 所需节点数不小于目标网格：直接在目标点求值，零插值误差且零额外矩阵乘
        Xf, Yf = np.meshgrid(xg, yg, indexing="ij")
        obs_fine = np.stack([Xf.ravel(), Yf.ravel(), np.full(Nx * Ny, float(z_val))], axis=-1)
        E_flat, H_flat = compute_gbma_near_field(
            expansion, obs_fine, return_H=return_H,
            skip_interior_edge=skip_interior_edge,
            include_nf_term=include_nf_term,
            n_workers=nw,
        )
        E_sub = E_flat.reshape(Nx, Ny, 3)
        H_sub = H_flat.reshape(Nx, Ny, 3) if return_H else None
        k_pair = (Nx, Ny)
    else:
        if use_wx:
            Kx = Kx_req
            xc, Wx = _chebyshev_barycentric_matrix(xg, float(xg.min()), float(xg.max()), Kx)
        else:
            Kx, xc, Wx = Nx, xg, None
        if use_wy:
            Ky = Ky_req
            yc, Wy = _chebyshev_barycentric_matrix(yg, float(yg.min()), float(yg.max()), Ky)
        else:
            Ky, yc, Wy = Ny, yg, None

        Xc, Yc = np.meshgrid(xc, yc, indexing="ij")
        obs_coarse = np.stack([Xc.ravel(), Yc.ravel(), np.full(Kx * Ky, float(z_val))], axis=-1)

        nf_solver = BatchChouPathakNearFieldSolver(expansion.batch_solver)
        P_E_c, P_H_c, _ = _eval_envelopes_chunked(
            nf_solver, obs_coarse, return_H=return_H,
            skip_interior_edge=skip_interior_edge,
            include_nf_term=include_nf_term,
            n_workers=nw,
        )
        M = P_E_c.shape[0]
        O = expansion.batch_solver.O

        # 活跃波束剪枝（默认 -120 dB，无损过滤对目标窗口贡献为零的外圈死束）
        beam_amp = np.max(np.abs(P_E_c), axis=(1, 2))
        amp_max = float(np.max(beam_amp)) if M > 0 else 0.0
        if beam_tol_db < 0.0 and amp_max > 0.0:
            thr_amp = (10.0 ** (float(beam_tol_db) / 20.0)) * amp_max
            act_idx = np.where(beam_amp >= thr_amp)[0]
        else:
            act_idx = np.arange(M, dtype=np.intp)

        P_E_act = P_E_c[act_idx].reshape(act_idx.size, Kx, Ky, 3)
        P_H_act = P_H_c[act_idx].reshape(act_idx.size, Kx, Ky, 3) if return_H else None
        E_sub, H_sub = _reconstruct_2d_envelopes(
            xg, yg, float(z_val), float(expansion.k),
            O[act_idx], P_E_act, P_H_act, Wx, Wy,
            amp_max=amp_max, beam_tol_db=float(beam_tol_db),
            n_workers=nw, use_numba=bool(use_numba),
        )
        k_pair = (Kx, Ky)

    if sym is None:
        return E_sub, H_sub, k_pair

    # 2. 按已验证的精确麦克斯韦镜像宇称展开至完整 (Nx_full, Ny_full, 3)
    E_cur = E_sub
    H_cur = H_sub
    if sym["use_yz"]:
        E_cur = E_cur[sym["ix_map"], :, :]
        fx = sym["flip_x"]
        zx = sym["zero_x"]
        if np.any(fx):
            E_cur[fx] *= sym["sE_yz"][None, None, :]
        if np.any(zx):
            E_cur[zx] *= (0.5 * (1.0 + sym["sE_yz"]))[None, None, :]
        if return_H:
            H_cur = H_cur[sym["ix_map"], :, :]
            if np.any(fx):
                H_cur[fx] *= sym["sH_yz"][None, None, :]
            if np.any(zx):
                H_cur[zx] *= (0.5 * (1.0 + sym["sH_yz"]))[None, None, :]
    if sym["use_xz"]:
        E_cur = E_cur[:, sym["iy_map"], :]
        fy = sym["flip_y"]
        zy = sym["zero_y"]
        if np.any(fy):
            E_cur[:, fy, :] *= sym["sE_xz"][None, None, :]
        if np.any(zy):
            E_cur[:, zy, :] *= (0.5 * (1.0 + sym["sE_xz"]))[None, None, :]
        if return_H:
            H_cur = H_cur[:, sym["iy_map"], :]
            if np.any(fy):
                H_cur[:, fy, :] *= sym["sH_xz"][None, None, :]
            if np.any(zy):
                H_cur[:, zy, :] *= (0.5 * (1.0 + sym["sH_xz"]))[None, None, :]
    return E_cur, H_cur, k_pair
