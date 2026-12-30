"""统一 2D 远场立体方向图与多切面快速合成引擎（单反/双反/偏馈/赋形全通用）。

核心架构：
1. 纯内区通道：基于 2D Chebyshev QR 锚点将 M_int 束波束的单位反射核空间-角度低秩分离（秩 r ≈ 6~12），
   并按严格 Jacobi-Anger 奇异值加权界自动为每个空间模态分配最小轴向相位阶数 P_z(l)，将 2D 远场内区
   求值与合成压缩至数十毫秒级；
2. 边缘/光环通道：在 2D Chebyshev 张量节点上利用零 Cardano 切线初值牛顿鞍点求值（自动 K-分块防缓存抖动），
   随后通过小型 Hermitian Gram 特征压缩（3*K_2d × 3*K_2d）把数百路通道压缩 4~6× 后批量 2D 合成；
3. 双后端统一 2D 横向傅里叶合成器（通道维 C 置尾连续排布 + C++ CSR 2D 8 点拉格朗日插值）：
   - 均匀斜六边形晶格（DualStageGBMAExpansion hex_fft 模式）：中心对齐零展宽 3.5× 零填充斜六边形 2D-FFT +
     周期 2D 8 点拉格朗日插值（对常规 2D 网格自动启用 u-先-q 可分离二步插值，全半球无混叠，< -115 dB）；
   - 一般非规则 3D 波束分布（单反射面 FarFieldGBExpansion、偏馈/赋形面等）：可分离 2D Greengard-Lee
     高斯展宽 NUFFT + 可分离/CSR 2D 8 点拉格朗日插值（< -105 dB）；
   - 小规模自动切换分块 BLAS GEMM。
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import scipy.fft as sfft
import scipy.sparse as sp
from scipy.fft import next_fast_len as _fft_next_fast_len

from pogbma.solvers.po.fpo_solver import _chebyshev_barycentric_matrix
from pogbma.solvers.gbma.vector_expand import hex_xy_to_sheared_ij
from pogbma.solvers.gbma.higher_order import renormalize_quadratic_quartic
from pogbma.solvers.gbma.farfield import (
    _PI,
    _cross3,
    _adaptive_axial_order,
    compute_fpo_gbma_far_field,
)

_LAGRANGE8_OFFS = np.arange(-3, 5, dtype=np.int64)
_LAGRANGE8_BARY = np.array([
    -1.0 / 5040.0, 1.0 / 720.0, -1.0 / 240.0, 1.0 / 144.0,
    -1.0 / 144.0, 1.0 / 240.0, -1.0 / 720.0, 1.0 / 5040.0,
], dtype=float)

# 12 点（11 阶）等距拉格朗日重心权重（配合 os_space=2.5 紧致 NUFFT 达 < -104 dB Max / -131 dB RMS 且快 3×）
_LAGRANGE12_OFFS = np.arange(-5, 7, dtype=np.int64)
_LAGRANGE12_BARY = np.array([
    1.0, -11.0, 55.0, -165.0, 330.0, -462.0,
    462.0, -330.0, 165.0, -55.0, 11.0, -1.0,
], dtype=float)


def _lagrange_weights(idx_f: np.ndarray, n_pts: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """计算 n_pts 点（8 或 12）等距拉格朗日插值基准整数索引 i0 与权重矩阵 w (N, n_pts)。"""
    fl = np.floor(idx_f)
    if n_pts == 12:
        offs, bary, shift = _LAGRANGE12_OFFS, _LAGRANGE12_BARY, 5
    else:
        offs, bary, shift = _LAGRANGE8_OFFS, _LAGRANGE8_BARY, 3
    i0 = fl.astype(np.int64) - shift
    t = idx_f - fl
    diff = t[:, None] - offs[None, :]
    exact = np.abs(diff) < 1e-14
    any_ex = np.any(exact, axis=1)
    w = bary[None, :] / np.where(exact, 1.0, diff)
    w /= np.sum(w, axis=1, keepdims=True)
    if np.any(any_ex):
        w[any_ex] = exact[any_ex].astype(float)
    return i0, w


def _lagrange8_weights(idx_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """计算 8 点（7 阶）等距拉格朗日插值基准整数索引 i0 与权重矩阵 w (N, 8)。"""
    return _lagrange_weights(idx_f, n_pts=8)


def _build_1d_lagrange_csr(idx_f: np.ndarray, N_grid: int, periodic: bool = True, n_pts: int = 8) -> sp.csr_matrix:
    """构建 1D n_pts 点拉格朗日插值稀疏 CSR 矩阵 (N_pts, N_grid)。"""
    N_pts = idx_f.size
    i0, w = _lagrange_weights(idx_f, n_pts=n_pts)
    cols = i0[:, None] + np.arange(n_pts, dtype=np.int64)[None, :]
    if periodic:
        cols = np.mod(cols, N_grid)
    else:
        cols = np.clip(cols, 0, N_grid - 1)
    indptr = np.arange(0, (N_pts + 1) * n_pts, n_pts, dtype=np.int32)
    return sp.csr_matrix((w.ravel(), cols.astype(np.int32).ravel(), indptr), shape=(N_pts, N_grid), copy=False)


def _build_1d_lagrange8_csr(idx_f: np.ndarray, N_grid: int, periodic: bool = True) -> sp.csr_matrix:
    """构建 1D 8 点拉格朗日插值稀疏 CSR 矩阵 (N_pts, N_grid)（每行仅 8 个非零元）。"""
    return _build_1d_lagrange_csr(idx_f, N_grid, periodic=periodic, n_pts=8)


def _lagrange8_2d_csr(
    F_grid: np.ndarray,
    idx0: np.ndarray,
    idx1: np.ndarray,
    periodic: bool = True,
    n_pts: int = 8,
) -> np.ndarray:
    """在通道尾置连续 2D 网格 F_grid (N0, N1, C) 上用 C++ CSR 稀疏矩阵乘法执行 2D n_pts 点拉格朗日插值。

    相比 Python 逐点花式索引快 100~300×，且零四维临时张量分配，返回 (N_pts, C)。
    """
    N0, N1, C = F_grid.shape
    N_pts = idx0.size
    if N_pts == 0 or C == 0:
        return np.zeros((N_pts, C), dtype=np.complex128)

    F_flat = np.ascontiguousarray(F_grid.reshape(N0 * N1, C))
    offs = np.arange(n_pts, dtype=np.int64)[None, :]
    nnz_row = n_pts * n_pts
    chunk = 16_384 if n_pts <= 8 else 8_192
    if N_pts <= chunk:
        i0, w0 = _lagrange_weights(idx0, n_pts=n_pts)
        i1, w1 = _lagrange_weights(idx1, n_pts=n_pts)
        ii0 = np.mod(i0[:, None] + offs, N0) if periodic else np.clip(i0[:, None] + offs, 0, N0 - 1)
        ii1 = np.mod(i1[:, None] + offs, N1) if periodic else np.clip(i1[:, None] + offs, 0, N1 - 1)
        cols = (ii0[:, :, None] * N1 + ii1[:, None, :]).astype(np.int32).ravel()
        vals = (w0[:, :, None] * w1[:, None, :]).ravel()
        indptr = np.arange(0, (N_pts + 1) * nnz_row, nnz_row, dtype=np.int32)
        W_csr = sp.csr_matrix((vals, cols, indptr), shape=(N_pts, N0 * N1), copy=False)
        return W_csr.dot(F_flat)

    out = np.empty((N_pts, C), dtype=np.complex128)
    for p0 in range(0, N_pts, chunk):
        p1 = min(p0 + chunk, N_pts)
        nc = p1 - p0
        i0, w0 = _lagrange_weights(idx0[p0:p1], n_pts=n_pts)
        i1, w1 = _lagrange_weights(idx1[p0:p1], n_pts=n_pts)
        ii0 = np.mod(i0[:, None] + offs, N0) if periodic else np.clip(i0[:, None] + offs, 0, N0 - 1)
        ii1 = np.mod(i1[:, None] + offs, N1) if periodic else np.clip(i1[:, None] + offs, 0, N1 - 1)
        cols = (ii0[:, :, None] * N1 + ii1[:, None, :]).astype(np.int32).ravel()
        vals = (w0[:, :, None] * w1[:, None, :]).ravel()
        indptr = np.arange(0, (nc + 1) * nnz_row, nnz_row, dtype=np.int32)
        W_csr = sp.csr_matrix((vals, cols, indptr), shape=(nc, N0 * N1), copy=False)
        out[p0:p1] = W_csr.dot(F_flat)
    return out


def _lagrange8_2d_separable_grid(
    F_grid: np.ndarray,
    idx0_1d: np.ndarray,
    idx1_1d: np.ndarray,
    periodic: bool = True,
    n_pts: int = 8,
) -> np.ndarray:
    """对常规可分离 2D 网格 (Nu × Nv) 执行两步 1D CSR 插值（N0→Nu，再 N1→Nv），返回 (Nu*Nv, C)。"""
    N0, N1, C = F_grid.shape
    Nu, Nv = idx0_1d.size, idx1_1d.size
    L0 = _build_1d_lagrange_csr(idx0_1d, N0, periodic=periodic, n_pts=n_pts)
    L1 = _build_1d_lagrange_csr(idx1_1d, N1, periodic=periodic, n_pts=n_pts)
    tmp = L0.dot(np.ascontiguousarray(F_grid.reshape(N0, N1 * C))).reshape(Nu, N1, C)
    # 沿 axis 1 批量乘 L1: 将 (Nu, N1, C) 转成 (N1, Nu*C) 后乘 L1 (Nv, N1)
    tmp_t = np.ascontiguousarray(tmp.transpose(1, 0, 2).reshape(N1, Nu * C))
    out_t = L1.dot(tmp_t).reshape(Nv, Nu, C)
    return np.ascontiguousarray(out_t.transpose(1, 0, 2)).reshape(Nu * Nv, C)


def _lagrange8_2d_sheared_grid(
    F_grid: np.ndarray,
    rp_1d: np.ndarray,
    rq_2d: np.ndarray,
) -> np.ndarray:
    """对斜六边形 2D-FFT 规则 (u_1d, v_1d) 网格利用 r_p 仅依赖 u 的可分离结构做二步快速插值。

    第 1 步：沿 p 轴用 1D CSR 矩阵将 (Np, Nq, C) 压到 (Nu, Nq, C)（仅 8 次/u）；
    第 2 步：沿 q 轴对每行 (iu, :) 用 1D CSR 矩阵做 8 点周期插值，返回 (Nu*Nv, C)。
    """
    Np, Nq, C = F_grid.shape
    Nu, Nv = rq_2d.shape
    Lp = _build_1d_lagrange8_csr(rp_1d, Np, periodic=True)
    F_u = Lp.dot(np.ascontiguousarray(F_grid.reshape(Np, Nq * C))).reshape(Nu, Nq, C)

    # 一次性构造块对角 1D CSR 矩阵把全部 Nu 行在 C++ 层一次乘完（总非零元仅 8 * Nu * Nv！）
    rq_flat = rq_2d.ravel()
    i1, w1 = _lagrange8_weights(rq_flat)
    ii1 = np.mod(i1[:, None] + np.arange(8, dtype=np.int64)[None, :], Nq)
    row_u = np.repeat(np.arange(Nu, dtype=np.int64), Nv)[:, None]
    cols = (row_u * Nq + ii1).astype(np.int32).ravel()
    indptr = np.arange(0, (Nu * Nv + 1) * 8, 8, dtype=np.int32)
    Lq_blk = sp.csr_matrix((w1.ravel(), cols, indptr), shape=(Nu * Nv, Nu * Nq), copy=False)
    return Lq_blk.dot(np.ascontiguousarray(F_u.reshape(Nu * Nq, C)))


def _detect_sheared_hex_lattice(
    xy: np.ndarray,
    dx_hint: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int, float, float, float] | None:
    """检测 2D 点集 xy 是否位于均匀斜六边形晶格上，并返回**零中心对齐**的整数相对坐标 (dp, dq)。"""
    if dx_hint is None or float(dx_hint) <= 0.0 or xy.shape[0] < 16:
        return None
    dx = float(dx_hint)
    x_org, y_org = float(xy[0, 0]), float(xy[0, 1])
    rel = xy - np.array([[x_org, y_org]], dtype=float)
    mapped = hex_xy_to_sheared_ij(rel, dx, tol=1e-6)
    if mapped is None:
        return None
    _, _, np_span, nq_span = mapped
    dy = dx * np.sqrt(3.0) * 0.5
    q_raw = np.rint(rel[:, 1] / dy).astype(np.int64)
    p_raw = np.rint((rel[:, 0] - 0.5 * q_raw * dx) / dx).astype(np.int64)
    p_mid = (int(np.min(p_raw)) + int(np.max(p_raw))) // 2
    q_mid = (int(np.min(q_raw)) + int(np.max(q_raw))) // 2
    dp = p_raw - p_mid
    dq = q_raw - q_mid
    x_ctr = x_org + (p_mid + 0.5 * q_mid) * dx
    y_ctr = y_org + q_mid * dy
    return dp, dq, np_span, nq_span, dx, x_ctr, y_ctr


def _gaussian_1d_spread(pos: np.ndarray, N_grid: int, m_sp: int, tau: float):
    """计算 1D Greengard-Lee 高斯展宽格点索引 bins (M, 2*m_sp+1) 与权重 w_sp (M, 2*m_sp+1)。"""
    M = pos.size
    j0 = np.rint(pos).astype(np.int64)
    dx = pos - j0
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

    bins = np.mod(j0[:, None] + offs[None, :], N_grid).astype(np.int32)
    return bins, w_sp


def _synthesize_2d_transverse(
    xy: np.ndarray,
    A_mat: np.ndarray,
    k: float,
    u_pts: np.ndarray,
    v_pts: np.ndarray,
    dx_hex: float | None = None,
    prefer_backend: str = "auto",
    grid_uv: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, str]:
    """计算全部 C 路标量通道的 2D 横向傅里叶求和 sum_m A[m, c] * exp(j k (x_m u_n + y_m v_n))。

    当 `grid_uv=(u_1d, v_1d)` 非空（且所有点均在规则网格上）时，启用 O(8) 级可分离 CSR 插值进一步提速。
    """
    M, C = A_mat.shape
    N_pts = u_pts.size
    if M == 0 or N_pts == 0 or C == 0:
        return np.zeros((N_pts, C), dtype=np.complex128), "empty"

    # 1. 小规模直接 GEMM
    if prefer_backend == "gemm" or (prefer_backend == "auto" and M * N_pts <= 60_000):
        out = np.zeros((N_pts, C), dtype=np.complex128)
        m_chunk = max(128, int(2_000_000 // max(N_pts, 1)))
        for m0 in range(0, M, m_chunk):
            m1 = min(m0 + m_chunk, M)
            ph = np.exp(1j * float(k) * (xy[m0:m1, 0:1] * u_pts[None, :] + xy[m0:m1, 1:2] * v_pts[None, :]))
            out += np.matmul(ph.T, A_mat[m0:m1])
        return out, "gemm"

    # 2. 均匀斜六边形晶格：中心对称零展宽 3.0× 零填充多线程 2D-FFT + C++ CSR 周期 8 点拉格朗日插值
    if prefer_backend in ("auto", "sheared_hex_2d_fft"):
        hex_info = _detect_sheared_hex_lattice(xy, dx_hex)
        if hex_info is not None:
            dp, dq, np_span, nq_span, dx, x_ctr, y_ctr = hex_info
            # 中心对称放置 dp in [-np_span/2, +np_span/2]，4× 零填充使频谱带宽 <= 1/8 Nyquist（白噪声 < -92 dB，物理口径 < -105 dB）
            Np = int(_fft_next_fast_len(max(32, int(np.ceil(4.0 * np_span)))))
            Nq = int(_fft_next_fast_len(max(32, int(np.ceil(4.0 * nq_span)))))
            if Np * Nq <= 1_600_000:
                ip_c = np.mod(dp, Np)
                iq_c = np.mod(dq, Nq)
                G = np.zeros((C, Np, Nq), dtype=np.complex128)
                G[:, ip_c, iq_c] = A_mat.T
                F_c = sfft.ifft2(G, axes=(1, 2), workers=-1) * float(Np * Nq)
                F_fft = np.ascontiguousarray(F_c.transpose(1, 2, 0))

                scale_f = (float(k) * dx) / (2.0 * _PI)
                if grid_uv is not None:
                    u_1d, v_1d = grid_uv
                    rp_1d = (Np * scale_f) * u_1d
                    rq_2d = (Nq * scale_f) * (0.5 * u_1d[:, None] + (0.5 * np.sqrt(3.0)) * v_1d[None, :])
                    out = _lagrange8_2d_sheared_grid(F_fft, rp_1d, rq_2d)
                else:
                    r_p = (Np * scale_f) * u_pts
                    r_q = (Nq * scale_f) * (0.5 * u_pts + (0.5 * np.sqrt(3.0)) * v_pts)
                    out = _lagrange8_2d_csr(F_fft, r_p, r_q, periodic=True)
                ph_ctr = np.exp(1j * float(k) * (x_ctr * u_pts + y_ctr * v_pts))
                out *= ph_ctr[:, None]
                return out, "sheared_hex_2d_fft"

    # 3. 通用非规则点集：2D 可分离 Greengard-Lee 高斯展宽 NUFFT（通道维 C 置尾连续排布）
    x_min, x_max = float(np.min(xy[:, 0])), float(np.max(xy[:, 0]))
    y_min, y_max = float(np.min(xy[:, 1])), float(np.max(xy[:, 1]))
    x_mid, y_mid = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
    Rx = max(0.5 * (x_max - x_min), 1e-6)
    Ry = max(0.5 * (y_max - y_min), 1e-6)
    x_rel = xy[:, 0] - x_mid
    y_rel = xy[:, 1] - y_mid

    u_min, u_max = float(np.min(u_pts)), float(np.max(u_pts))
    v_min, v_max = float(np.min(v_pts)), float(np.max(v_pts))
    u_mid, v_mid = 0.5 * (u_min + u_max), 0.5 * (v_min + v_max)
    u_rel = u_pts - u_mid
    v_rel = v_pts - v_mid

    # 2.8× 空间过采样 + 3.5× 频谱网格 + 12 点拉格朗日：白噪声 < -95 dB、物理场 < -115 dB，较旧版 4×/8点快 ~2.5×
    os_space = 2.8
    Lx = os_space * (2.0 * Rx)
    Ly = os_space * (2.0 * Ry)
    om_x = max(float(np.max(np.abs(float(k) * u_rel))), 1e-6)
    om_y = max(float(np.max(np.abs(float(k) * v_rel))), 1e-6)
    rx_max = int(np.ceil(om_x * Lx / (2.0 * _PI))) + 8
    ry_max = int(np.ceil(om_y * Ly / (2.0 * _PI))) + 8
    Nx = int(_fft_next_fast_len(max(64, int(np.ceil(3.5 * rx_max)) + 20)))
    Ny = int(_fft_next_fast_len(max(64, int(np.ceil(3.5 * ry_max)) + 20)))

    if Nx * Ny <= 1_600_000 and prefer_backend != "gemm":
        m_sp = 5
        tau = m_sp / (2.0 * np.sqrt(3.0) * _PI)
        bx, wx = _gaussian_1d_spread((x_rel / Lx) * Nx, Nx, m_sp, tau)
        by, wy = _gaussian_1d_spread((y_rel / Ly) * Ny, Ny, m_sp, tau)

        n_t = 2 * m_sp + 1
        n_t2 = n_t * n_t
        rows_2d = (bx[:, :, None] * Ny + by[:, None, :]).reshape(-1)
        w_2d = (wx[:, :, None] * wy[:, None, :]).reshape(-1)
        indptr = np.arange(0, (M + 1) * n_t2, n_t2, dtype=np.int32)
        S_csc = sp.csc_matrix((w_2d, rows_2d, indptr), shape=(Nx * Ny, M), copy=False)

        ph_uv0 = np.exp(1j * float(k) * (x_rel * u_mid + y_rel * v_mid))
        A_shift = A_mat * ph_uv0[:, None]
        G_c = np.ascontiguousarray(S_csc.dot(A_shift).reshape(Nx, Ny, C).transpose(2, 0, 1))
        F_c = sfft.ifft2(G_c, axes=(1, 2), workers=-1) * float(Nx * Ny)

        rx_idx = np.arange(-rx_max, rx_max + 1, dtype=np.int64)
        ry_idx = np.arange(-ry_max, ry_max + 1, dtype=np.int64)
        Om_x = (2.0 * _PI / Nx) * rx_idx
        Om_y = (2.0 * _PI / Ny) * ry_idx
        dec_x = np.exp(tau * (Om_x ** 2)) / np.sqrt(4.0 * _PI * tau)
        dec_y = np.exp(tau * (Om_y ** 2)) / np.sqrt(4.0 * _PI * tau)

        ix_mod = np.mod(rx_idx, Nx)
        iy_mod = np.mod(ry_idx, Ny)
        F_band_c = F_c[:, ix_mod, :][:, :, iy_mod] * (dec_x[None, :, None] * dec_y[None, None, :])
        F_band = np.ascontiguousarray(F_band_c.transpose(1, 2, 0))

        if grid_uv is not None:
            u_1d, v_1d = grid_uv
            rf_x1 = (float(k) * (u_1d - u_mid)) * (Lx / (2.0 * _PI)) + rx_max
            rf_y1 = (float(k) * (v_1d - v_mid)) * (Ly / (2.0 * _PI)) + ry_max
            out = _lagrange8_2d_separable_grid(F_band, rf_x1, rf_y1, periodic=False, n_pts=12)
        else:
            rf_x = (float(k) * u_rel) * (Lx / (2.0 * _PI)) + rx_max
            rf_y = (float(k) * v_rel) * (Ly / (2.0 * _PI)) + ry_max
            out = _lagrange8_2d_csr(F_band, rf_x, rf_y, periodic=False, n_pts=12)
        ph_mid = np.exp(1j * float(k) * (x_mid * u_pts + y_mid * v_pts))
        out *= ph_mid[:, None]
        return out, "2d_nufft"

    # 极端超宽角回退至分块 GEMM
    out = np.zeros((N_pts, C), dtype=np.complex128)
    m_chunk = max(128, int(2_000_000 // max(N_pts, 1)))
    for m0 in range(0, M, m_chunk):
        m1 = min(m0 + m_chunk, M)
        ph = np.exp(1j * float(k) * (xy[m0:m1, 0:1] * u_pts[None, :] + xy[m0:m1, 1:2] * v_pts[None, :]))
        out += np.matmul(ph.T, A_mat[m0:m1])
    return out, "gemm"


def _compute_2d_node_counts(
    batch,
    O_rel: np.ndarray,
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    c_min: float,
    c_max: float,
    idx_cand: np.ndarray,
    edge_sigma: float,
):
    """按扫描盒子 (Δu, Δv, Δc) 与波束光斑/啁啾参数自适应确定 2D 内区与边缘区 Chebyshev 节点数。"""
    k = batch.k
    delta_u = max(u_max - u_min, 1e-6)
    delta_v = max(v_max - v_min, 1e-6)
    delta_c = max(c_max - c_min, 0.0)

    idx_e = np.where(~(batch.rho0 < np.maximum(1.0 - float(edge_sigma) * batch.w_beam / np.maximum(batch.a_rim, 1e-12), 0.0)))[0]
    O_e = O_rel[idx_e] if idx_e.size > 0 else O_rel
    z_half_e = 0.5 * (float(np.max(O_e[:, 2])) - float(np.min(O_e[:, 2]))) if O_e.shape[0] > 0 else 0.0
    n_nyq_z_e = (k * z_half_e * delta_c) / _PI
    w_eff_e = float(np.max(batch.w_beam[idx_e])) if idx_e.size > 0 else float(np.max(batch.w_beam))

    K_eu = max(11, int(np.ceil(1.50 * ((k * 2.5 * w_eff_e / _PI) * delta_u + n_nyq_z_e))) + 4)
    K_ev = max(11, int(np.ceil(1.50 * ((k * 2.5 * w_eff_e / _PI) * delta_v + n_nyq_z_e))) + 4)
    if (u_min < 0.0 < u_max) and (K_eu % 2 == 0):
        K_eu += 1
    if (v_min < 0.0 < v_max) and (K_ev % 2 == 0):
        K_ev += 1

    if idx_cand.size > 0:
        u_mid = 0.5 * (u_min + u_max)
        v_mid = 0.5 * (v_min + v_max)
        c_mid_s = float(np.sqrt(max(1.0 - u_mid * u_mid - v_mid * v_mid, 1e-6)))
        S_mid = np.array([u_mid, v_mid, c_mid_s], dtype=float)
        Sz_mid = (batch.Rl[idx_cand, 2, :] @ S_mid)[:, None]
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
        w_eff_i = float(np.max(batch.w_beam[idx_cand]))
        ho_pad = 4 if (batch.higher_order and batch._ho_cache is not None) else 0
        Au = 0.25 * k * w_eff_i * delta_u * float(np.sqrt(1.0 + g_int * g_int))
        Av = 0.25 * k * w_eff_i * delta_v * float(np.sqrt(1.0 + g_int * g_int))
        K_iu = max(9, int(np.ceil(6.0 * Au)) + (3 if g_int > 0.1 else 1) + ho_pad)
        K_iv = max(9, int(np.ceil(6.0 * Av)) + (3 if g_int > 0.1 else 1) + ho_pad)
        if (u_min < 0.0 < u_max) and (K_iu % 2 == 0):
            K_iu += 1
        if (v_min < 0.0 < v_max) and (K_iv % 2 == 0):
            K_iv += 1
    else:
        K_iu, K_iv = K_eu, K_ev

    return K_iu, K_iv, K_eu, K_ev


def _gram_compress_modes(P_mat: np.ndarray, rel_tol: float = 3e-5):
    """通过小型 Hermitian Gram 特征分解（N_col × N_col）对 (M_sub, N_col) 矩阵执行快速低秩压缩。"""
    M_sub, N_col = P_mat.shape
    if N_col <= 12 or M_sub <= N_col:
        U, s, Vh = np.linalg.svd(P_mat, full_matrices=False)
        if s.size == 0 or s[0] <= 0.0:
            return np.zeros((M_sub, 0), dtype=np.complex128), np.zeros((0, N_col), dtype=np.complex128), np.empty(0)
        r = max(1, int(np.sum(s > float(rel_tol) * s[0])))
        return U[:, :r] * s[None, :r], Vh[:r, :], s[:r] / s[0]

    G = P_mat.conj().T @ P_mat
    evals, evecs = np.linalg.eigh(G)
    evals = np.maximum(evals, 0.0)
    lam_max = float(evals[-1]) if evals.size else 0.0
    if lam_max <= 0.0:
        return np.zeros((M_sub, 0), dtype=np.complex128), np.zeros((0, N_col), dtype=np.complex128), np.empty(0)
    keep = evals > (float(rel_tol) ** 2) * lam_max
    idx = np.where(keep)[0][::-1]
    if idx.size == 0:
        idx = np.array([evals.size - 1], dtype=np.intp)
    V_keep = evecs[:, idx]
    U_modes = P_mat @ V_keep
    V_right = V_keep.conj().T
    sig_rel = np.sqrt(evals[idx] / lam_max)
    return U_modes, V_right, sig_rel


def _contract_modes_2d(
    F_modes: np.ndarray,
    V_grid: np.ndarray,
    W_u: np.ndarray,
    W_v: np.ndarray,
    ph_zmid: np.ndarray,
    grid_uv_W: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """高效率 BLAS 张量网络收缩：E[n, c] = ph[n] * sum_{r, i, j} F[n, r] * W_u[n, i] * W_v[n, j] * V[r, i, j, c]。

    - 当 `grid_uv_W=(Wu_1d, Wv_1d)` 提供规则 2D 网格的 1D 权重时，按最优缩并顺序 (i -> r -> j) 执行，
      总运算量较朴素逐点展开低 50~150×；
    - 对任意散点/多切面（`grid_uv_W=None`），利用 W_u, W_v 为实矩阵的性质分块执行实部/虚部 BLAS DGEMM。
    """
    N_v, r_tot = F_modes.shape
    _, Ku, Kv, _ = V_grid.shape
    if N_v == 0 or r_tot == 0:
        return np.zeros((N_v, 3), dtype=np.complex128)

    if grid_uv_W is not None:
        Wu_1d, Wv_1d = grid_uv_W
        Nu, Nv = Wu_1d.shape[0], Wv_1d.shape[0]
        # 1) 先沿 Ku 缩并：T1 (Nu, r, Kv, 3)
        V_i = np.ascontiguousarray(V_grid.transpose(1, 0, 2, 3).reshape(Ku, r_tot * Kv * 3))
        T1 = (Wu_1d @ V_i).reshape(Nu, r_tot, Kv * 3)
        # 2) 按 Nu 批量 BLAS 缩并 r：F_3d (Nu, Nv, r) @ T1 (Nu, r, Kv*3) -> T2 (Nu, Nv, Kv, 3)
        F_3d = F_modes.reshape(Nu, Nv, r_tot)
        T2 = np.matmul(F_3d, T1).reshape(Nu, Nv, Kv, 3)
        # 3) 沿 Kv 缩并 Wv_1d (Nv, Kv) -> (Nu, Nv, 3)
        E_grid = np.einsum("vj,uvjc->uvc", Wv_1d, T2).reshape(N_v, 3)
        return E_grid * ph_zmid[:, None]

    # 任意点集/多切面：分块实矩阵 BLAS DGEMM 收缩
    V_mat = np.ascontiguousarray(V_grid.transpose(1, 2, 0, 3).reshape(Ku * Kv, r_tot * 3))
    V_re = np.ascontiguousarray(V_mat.real)
    V_im = np.ascontiguousarray(V_mat.imag)
    E_out = np.empty((N_v, 3), dtype=np.complex128)
    chunk = max(512, int(4_000_000 // max(r_tot * 3, 1)))
    for p0 in range(0, N_v, chunk):
        p1 = min(p0 + chunk, N_v)
        W_uv = (W_u[p0:p1, :, None] * W_v[p0:p1, None, :]).reshape(p1 - p0, Ku * Kv)
        Vc = (W_uv @ V_re + 1j * (W_uv @ V_im)).reshape(p1 - p0, r_tot, 3)
        # 对 (n_c, r, 3) 沿 r 与 F_modes[p0:p1] (n_c, r) 收缩
        E_out[p0:p1] = np.einsum("nr,nrc->nc", F_modes[p0:p1], Vc) * ph_zmid[p0:p1, None]
    return E_out


def predict_edge_saddle_chebyshev_2d(
    batch,
    u_ce: np.ndarray,
    v_ce: np.ndarray,
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    idx_edge: np.ndarray,
    mode: str = "auto",
    anchor_cap: int = 9,
    quad_probe_thresh: float = 0.22,
    quad_probe_ratio: float = 0.02,
    use_numba: bool = True,
    use_halley: bool = True,
) -> tuple[np.ndarray | None, bool]:
    """改进 2：2D 稀疏锚点 Chebyshev 延拓预测全张量网格 (K_eu × K_ev) 的边缘复鞍点初值 φ_init。

    策略：
    - `mode='off'` 或网格尺寸 < 9×9：跳过延拓；
    - `mode='auto'`（默认）：先在 4 个角点探测二阶 Citardauq 初值超阈比例（< 0.5 ms）；
      若 <= 2%（大电尺寸窄角区，二阶初值本身已 1 步 Halley 全收敛），直接跳过延拓零额外开销；
      若 > 2%（宽角/强曲率/中电尺寸区，Cardano 回退率高），自动在 K_au × K_av（如 5×5）粗锚点
      精确求解鞍点并经可分离 2D Chebyshev 矩阵预测全网格初值，将 Cardano 回退率压至近零；
    - `mode='always'`：强制执行粗锚点延拓（用于消融实验与回归测试）。
    """
    mode_l = str(mode).strip().lower()
    K_eu, K_ev = int(u_ce.size), int(v_ce.size)
    if mode_l == "off" or K_eu < 9 or K_ev < 9 or idx_edge.size == 0:
        return None, False

    if mode_l == "auto":
        uc = np.array([u_min, u_min, u_max, u_max], dtype=float)
        vc = np.array([v_min, v_max, v_min, v_max], dtype=float)
        r2_c = uc * uc + vc * vc
        sc_c = np.where(r2_c > 0.990, np.sqrt(0.990 / np.maximum(r2_c, 1e-12)), 1.0)
        uc_s, vc_s = uc * sc_c, vc * sc_c
        cc_s = np.sqrt(np.maximum(1.0 - uc_s * uc_s - vc_s * vc_s, 1e-6))
        S_corners = np.column_stack([uc_s, vc_s, cc_s])
        ratio = batch.probe_edge_quad_seed_ratio(S_corners, beam_idx=idx_edge, thresh=quad_probe_thresh)
        if ratio <= float(quad_probe_ratio):
            return None, False

    K_au = min(int(anchor_cap), max(5, K_eu // 4))
    K_av = min(int(anchor_cap), max(5, K_ev // 4))
    u_anc, Wu_a = _chebyshev_barycentric_matrix(u_ce, u_min, u_max, K_au)
    v_anc, Wv_a = _chebyshev_barycentric_matrix(v_ce, v_min, v_max, K_av)
    Ua, Va = np.meshgrid(u_anc, v_anc, indexing="ij")
    r2_a = Ua * Ua + Va * Va
    sc_a = np.where(r2_a > 0.990, np.sqrt(0.990 / np.maximum(r2_a, 1e-12)), 1.0)
    Ua_s, Va_s = Ua * sc_a, Va * sc_a
    Ca_s = np.sqrt(np.maximum(1.0 - Ua_s * Ua_s - Va_s * Va_s, 1e-6))
    S_anc = np.column_stack([Ua_s.ravel(), Va_s.ravel(), Ca_s.ravel()])

    phi_anc = batch.solve_edge_saddles_only(
        S_anc, beam_idx=idx_edge, use_halley=use_halley, use_numba=use_numba,
    ).reshape(idx_edge.size, K_au, K_av)

    # 可分离 2D Chebyshev 插值：(M_e, K_au, K_av) -> (M_e, K_eu, K_ev)
    tmp = np.matmul(Wu_a[None, :, :], phi_anc)
    phi_init = np.matmul(tmp, Wv_a.T[None, :, :]).reshape(idx_edge.size, K_eu * K_ev)

    # 若单束在锚点上存在异常大虚部、非有限值或逼近 ±π/2 支割线，屏蔽该束延拓使其安全走逐点求解
    bad_anc = np.any(
        (~np.isfinite(phi_anc))
        | (np.abs(np.imag(phi_anc)) > 2.6)
        | (np.abs(np.real(phi_anc)) > 1.45),
        axis=(1, 2),
    )
    if np.any(bad_anc):
        phi_init[bad_anc, :] = np.nan
    return phi_init, True


def _eval_farfield_uv_points_2d(
    expansion,
    u_pts: np.ndarray,
    v_pts: np.ndarray,
    origin: np.ndarray | None = None,
    edge_sigma: float = 3.5,
    use_lowrank_interior: bool = True,
    edge_gram_tol: float = 3e-5,
    prefer_backend: str = "auto",
    grid_uv: tuple[np.ndarray, np.ndarray] | None = None,
    edge_continuation: str = "auto",
    edge_prune_db: float | None = -125.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """在任意 N_pts 个 2D 方向余弦点 (u_pts, v_pts) 上通过统一 2D 引擎一次性合成远场 (E_far, H_far)。"""
    t_all0 = time.perf_counter()
    u_pts = np.asarray(u_pts, dtype=float).ravel()
    v_pts = np.asarray(v_pts, dtype=float).ravel()
    N_pts = u_pts.size
    if origin is None:
        origin = np.zeros(3, dtype=float)
    else:
        origin = np.asarray(origin, dtype=float)

    k = float(expansion.k)
    batch = expansion.batch_solver
    O_rel = batch.O - origin[None, :]
    M = batch.M
    dx_hex = getattr(expansion, "dx_eff", None)

    r2 = u_pts * u_pts + v_pts * v_pts
    valid_uv = r2 < (1.0 - 1e-12)
    all_valid = bool(np.all(valid_uv))
    c_pts = np.sqrt(np.where(valid_uv, np.maximum(1.0 - r2, 0.0), 1.0))
    S_pts = np.column_stack([u_pts, v_pts, c_pts])

    if M == 0 or N_pts == 0 or not np.any(valid_uv):
        z_arr = np.zeros((N_pts, 3), dtype=np.complex128)
        return z_arr, z_arr.copy(), {"backend": "empty"}

    use_grid_uv = grid_uv if all_valid else None
    u_v = u_pts if all_valid else u_pts[valid_uv]
    v_v = v_pts if all_valid else v_pts[valid_uv]
    c_v = c_pts if all_valid else c_pts[valid_uv]
    N_v = u_v.size
    u_min, u_max = float(np.min(u_v)), float(np.max(u_v))
    v_min, v_max = float(np.min(v_v)), float(np.max(v_v))
    c_min, c_max = float(np.min(c_v)), float(np.max(c_v))
    c_mid = 0.5 * (c_min + c_max)
    delta_c = max(c_max - c_min, 0.0)

    margin_norm = float(edge_sigma) * batch.w_beam / np.maximum(batch.a_rim, 1e-12)
    thresh_rho = np.maximum(1.0 - margin_norm, 0.0)
    cand_mask = batch.rho0 < thresh_rho
    idx_cand = np.where(cand_mask)[0]
    K_iu, K_iv, K_eu, K_ev = _compute_2d_node_counts(
        batch, O_rel, u_min, u_max, v_min, v_max, c_min, c_max, idx_cand, edge_sigma,
    )

    # 1. 通道 1：纯内区低秩空间-角度分离 + 自适应轴向阶数 2D 合成
    E_int_v = np.zeros((N_v, 3), dtype=np.complex128)
    idx_pure = np.empty(0, dtype=np.intp)
    idx_esc = np.empty(0, dtype=np.intp)
    int_lowrank = False
    int_rank = 0
    int_n_ch = 0
    int_backend = "none"
    t_int_eval = 0.0
    t_int_synth = 0.0

    if idx_cand.size >= 64:
        t0 = time.perf_counter()
        if use_grid_uv is not None:
            u_ci, Wu_i1 = _chebyshev_barycentric_matrix(use_grid_uv[0], u_min, u_max, K_iu)
            v_ci, Wv_i1 = _chebyshev_barycentric_matrix(use_grid_uv[1], v_min, v_max, K_iv)
            W_iu = W_iv = None
            grid_i_W = (Wu_i1, Wv_i1)
        else:
            u_ci, W_iu = _chebyshev_barycentric_matrix(u_v, u_min, u_max, K_iu)
            v_ci, W_iv = _chebyshev_barycentric_matrix(v_v, v_min, v_max, K_iv)
            grid_i_W = None
        Ui, Vi = np.meshgrid(u_ci, v_ci, indexing="ij")
        r2_ci = Ui * Ui + Vi * Vi
        scale_ci = np.where(r2_ci > 0.990, np.sqrt(0.990 / np.maximum(r2_ci, 1e-12)), 1.0)
        Ui_s, Vi_s = Ui * scale_ci, Vi * scale_ci
        Ci_s = np.sqrt(np.maximum(1.0 - Ui_s * Ui_s - Vi_s * Vi_s, 1e-6))
        S_ci = np.column_stack([Ui_s.ravel(), Vi_s.ravel(), Ci_s.ravel()])

        probe_idx = np.unique(np.array([
            0, K_iv - 1, (K_iu - 1) * K_iv, K_iu * K_iv - 1, (K_iu // 2) * K_iv + (K_iv // 2)
        ], dtype=np.intp))

        lr_res = (
            batch.evaluate_interior_lowrank(
                S_ci, idx_cand, probe_idx=probe_idx, edge_sigma=edge_sigma,
            )
            if use_lowrank_interior and idx_cand.size >= 160
            else None
        )
        t_int_eval = (time.perf_counter() - t0) * 1e3

        t1 = time.perf_counter()
        if lr_res is not None:
            W_sp, V_ang, sig_rel, idx_pure, idx_esc = lr_res
            int_lowrank = True
            int_rank = int(W_sp.shape[1])
            M_p = idx_pure.size
            V_grid = V_ang.reshape(int_rank, K_iu, K_iv, 3)

            O_p = O_rel[idx_pure]
            z_p = O_p[:, 2]
            z_mid_p = 0.5 * (float(np.min(z_p)) + float(np.max(z_p)))
            z_half_p = 0.5 * (float(np.max(z_p)) - float(np.min(z_p)))
            z_rel_p = z_p - z_mid_p
            alpha_p = 0.5 * k * z_half_p * delta_c

            pz_list = [_adaptive_axial_order(alpha_p, float(sig_rel[l]), tol=3e-6, max_order=16) for l in range(int_rank)]
            int_n_ch = int(sum(pz_list))
            cheb_c_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for pz in set(pz_list):
                if pz <= 1 or delta_c <= 1e-14:
                    cheb_c_cache[pz] = (np.array([c_mid], dtype=float), np.ones((N_v, 1), dtype=float))
                else:
                    cheb_c_cache[pz] = _chebyshev_barycentric_matrix(c_v, c_min, c_max, pz)

            A_int = np.empty((M_p, int_n_ch), dtype=np.complex128)
            ph_z_cache: dict[int, np.ndarray] = {}
            col = 0
            for l, pz in enumerate(pz_list):
                ph_z = ph_z_cache.get(pz)
                if ph_z is None:
                    c_nodes, _ = cheb_c_cache[pz]
                    ph_z = np.exp(1j * k * (z_rel_p[:, None] * c_nodes[None, :]))
                    ph_z_cache[pz] = ph_z
                A_int[:, col : col + pz] = W_sp[:, l : l + 1] * ph_z
                col += pz

            F_ch, int_backend = _synthesize_2d_transverse(
                O_p[:, :2], A_int, k, u_v, v_v, dx_hex=dx_hex,
                prefer_backend=prefer_backend, grid_uv=use_grid_uv,
            )

            F_modes_i = np.empty((N_v, int_rank), dtype=np.complex128)
            col = 0
            for l, pz in enumerate(pz_list):
                _, W_c = cheb_c_cache[pz]
                F_modes_i[:, l] = F_ch[:, col] if pz == 1 else np.sum(W_c * F_ch[:, col : col + pz], axis=1)
                col += pz
            ph_zmid = np.exp(1j * k * (z_mid_p * c_v))
            E_int_v = _contract_modes_2d(F_modes_i, V_grid, W_iu, W_iv, ph_zmid, grid_uv_W=grid_i_W)
        else:
            P_int, idx_pure, idx_esc = batch.evaluate_interior_pr_subset(S_ci, idx_cand, edge_sigma=edge_sigma)
            if idx_pure.size > 0:
                O_p = O_rel[idx_pure]
                z_p = O_p[:, 2]
                z_mid_p = 0.5 * (float(np.min(z_p)) + float(np.max(z_p)))
                z_rel_p = z_p - z_mid_p
                ph_z_ci = np.exp(1j * k * (z_rel_p[:, None] * Ci_s.ravel()[None, :]))
                P_mat = (P_int * ph_z_ci[:, :, None]).reshape(idx_pure.size, -1)
                U_i, V_i, _ = _gram_compress_modes(P_mat, rel_tol=edge_gram_tol)
                int_rank = int(U_i.shape[1])
                int_n_ch = int_rank
                if int_rank > 0:
                    F_i, int_backend = _synthesize_2d_transverse(
                        O_p[:, :2], U_i, k, u_v, v_v, dx_hex=dx_hex,
                        prefer_backend=prefer_backend, grid_uv=use_grid_uv,
                    )
                    V_grid = V_i.reshape(int_rank, K_iu, K_iv, 3)
                    ph_zmid = np.exp(1j * k * (z_mid_p * c_v))
                    E_int_v = _contract_modes_2d(F_i, V_grid, W_iu, W_iv, ph_zmid, grid_uv_W=grid_i_W)
        t_int_synth = (time.perf_counter() - t1) * 1e3
        idx_init_edge = np.where(~cand_mask)[0]
        idx_edge = np.concatenate([idx_init_edge, idx_esc]) if idx_esc.size > 0 else idx_init_edge
    else:
        idx_edge = np.arange(M, dtype=np.intp)

    # 2. 通道 2：边缘/光环/逃逸波束（2D Chebyshev 张量 + Gram 压缩 + 2D-FFT / 2D-NUFFT）
    E_edge_v = np.zeros((N_v, 3), dtype=np.complex128)
    edge_rank = 0
    edge_backend = "none"
    t_edge_eval = 0.0
    t_edge_synth = 0.0
    edge_cont_used = False

    if idx_edge.size > 0:
        t0 = time.perf_counter()
        if use_grid_uv is not None:
            u_ce, Wu_e1 = _chebyshev_barycentric_matrix(use_grid_uv[0], u_min, u_max, K_eu)
            v_ce, Wv_e1 = _chebyshev_barycentric_matrix(use_grid_uv[1], v_min, v_max, K_ev)
            W_eu = W_ev = None
            grid_e_W = (Wu_e1, Wv_e1)
        else:
            u_ce, W_eu = _chebyshev_barycentric_matrix(u_v, u_min, u_max, K_eu)
            v_ce, W_ev = _chebyshev_barycentric_matrix(v_v, v_min, v_max, K_ev)
            grid_e_W = None
        Ue, Ve = np.meshgrid(u_ce, v_ce, indexing="ij")
        r2_ce = Ue * Ue + Ve * Ve
        scale_ce = np.where(r2_ce > 0.990, np.sqrt(0.990 / np.maximum(r2_ce, 1e-12)), 1.0)
        Ue_s, Ve_s = Ue * scale_ce, Ve * scale_ce
        Ce_s = np.sqrt(np.maximum(1.0 - Ue_s * Ue_s - Ve_s * Ve_s, 1e-6))
        S_ce = np.column_stack([Ue_s.ravel(), Ve_s.ravel(), Ce_s.ravel()])

        phi_init_e, edge_cont_used = predict_edge_saddle_chebyshev_2d(
            batch, u_ce, v_ce, u_min, u_max, v_min, v_max, idx_edge, mode=edge_continuation,
        )

        P_edge = batch.evaluate_all_beams(
            S_ce, skip_interior_edge=(idx_esc.size > 0 or idx_cand.size < 64),
            edge_sigma=edge_sigma, beam_idx=idx_edge,
            phi_init=phi_init_e, edge_prune_db=edge_prune_db,
        )
        t_edge_eval = (time.perf_counter() - t0) * 1e3

        t1 = time.perf_counter()
        O_e = O_rel[idx_edge]
        z_e = O_e[:, 2]
        z_mid_e = 0.5 * (float(np.min(z_e)) + float(np.max(z_e)))
        z_rel_e = z_e - z_mid_e
        z_half_e = 0.5 * (float(np.max(z_e)) - float(np.min(z_e)))
        n_nyq_z_e = (k * z_half_e * delta_c) / _PI

        if 2.5 * n_nyq_z_e + 6.0 <= min(K_eu, K_ev):
            ph_z_ce = np.exp(1j * k * (z_rel_e[:, None] * Ce_s.ravel()[None, :]))
            Pe_mat = (P_edge * ph_z_ce[:, :, None]).reshape(idx_edge.size, -1)
            U_e, V_e, _ = _gram_compress_modes(Pe_mat, rel_tol=edge_gram_tol)
            edge_rank = int(U_e.shape[1])
            if edge_rank > 0:
                F_e, edge_backend = _synthesize_2d_transverse(
                    O_e[:, :2], U_e, k, u_v, v_v, dx_hex=dx_hex,
                    prefer_backend=prefer_backend, grid_uv=use_grid_uv,
                )
                V_e_grid = V_e.reshape(edge_rank, K_eu, K_ev, 3)
                ph_zmid_e = np.exp(1j * k * (z_mid_e * c_v))
                E_edge_v = _contract_modes_2d(F_e, V_e_grid, W_eu, W_ev, ph_zmid_e, grid_uv_W=grid_e_W)
        else:
            Pe_mat = P_edge.reshape(idx_edge.size, -1)
            U_e, V_e, sig_e = _gram_compress_modes(Pe_mat, rel_tol=edge_gram_tol)
            edge_rank = int(U_e.shape[1])
            if edge_rank > 0:
                alpha_e = 0.5 * k * z_half_e * delta_c
                pz_e = [_adaptive_axial_order(alpha_e, float(sig_e[l]), tol=1e-5, max_order=16) for l in range(edge_rank)]
                cheb_ce: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                for pz in set(pz_e):
                    if pz <= 1 or delta_c <= 1e-14:
                        cheb_ce[pz] = (np.array([c_mid], dtype=float), np.ones((N_v, 1), dtype=float))
                    else:
                        cheb_ce[pz] = _chebyshev_barycentric_matrix(c_v, c_min, c_max, pz)
                A_e = np.empty((idx_edge.size, int(sum(pz_e))), dtype=np.complex128)
                col = 0
                for l, pz in enumerate(pz_e):
                    c_nodes, _ = cheb_ce[pz]
                    A_e[:, col : col + pz] = U_e[:, l : l + 1] * np.exp(1j * k * (z_rel_e[:, None] * c_nodes[None, :]))
                    col += pz
                F_ech, edge_backend = _synthesize_2d_transverse(
                    O_e[:, :2], A_e, k, u_v, v_v, dx_hex=dx_hex,
                    prefer_backend=prefer_backend, grid_uv=use_grid_uv,
                )
                F_e = np.empty((N_v, edge_rank), dtype=np.complex128)
                col = 0
                for l, pz in enumerate(pz_e):
                    _, W_c = cheb_ce[pz]
                    F_e[:, l] = F_ech[:, col] if pz == 1 else np.sum(W_c * F_ech[:, col : col + pz], axis=1)
                    col += pz
                V_e_grid = V_e.reshape(edge_rank, K_eu, K_ev, 3)
                ph_zmid_e = np.exp(1j * k * (z_mid_e * c_v))
                E_edge_v = _contract_modes_2d(F_e, V_e_grid, W_eu, W_ev, ph_zmid_e, grid_uv_W=grid_e_W)
        t_edge_synth = (time.perf_counter() - t1) * 1e3

    if all_valid:
        E_far = E_int_v + E_edge_v
        H_far = _cross3(S_pts, E_far)
    else:
        E_far = np.zeros((N_pts, 3), dtype=np.complex128)
        E_far[valid_uv] = E_int_v + E_edge_v
        H_far = _cross3(S_pts, E_far)
        H_far[~valid_uv] = 0.0

    batch.last_n_interior = int(idx_pure.size)
    batch.last_int_lowrank = bool(int_lowrank)
    batch.last_int_rank = int(int_rank)

    info = {
        "backend": int_backend if int_backend != "none" else edge_backend,
        "int_backend": int_backend,
        "edge_backend": edge_backend,
        "K_int_2d": (int(K_iu), int(K_iv)),
        "K_edge_2d": (int(K_eu), int(K_ev)),
        "n_int": int(idx_pure.size),
        "n_edge": int(idx_edge.size),
        "int_lowrank": bool(int_lowrank),
        "int_rank": int(int_rank),
        "int_n_ch": int(int_n_ch),
        "edge_rank": int(edge_rank),
        "edge_continuation_used": bool(edge_cont_used),
        "edge_pruned_ratio": float(getattr(batch, "last_edge_pruned_ratio", 0.0)),
        "edge_pre_pruned_ratio": float(getattr(batch, "last_edge_pre_pruned_ratio", 0.0)),
        "edge_cardano_ratio": float(getattr(batch, "last_edge_cardano_ratio", 0.0)),
        "edge_cont_ratio": float(getattr(batch, "last_edge_cont_ratio", 0.0)),
        "t_int_eval_ms": float(t_int_eval),
        "t_int_synth_ms": float(t_int_synth),
        "t_edge_eval_ms": float(t_edge_eval),
        "t_edge_synth_ms": float(t_edge_synth),
        "t_total_ms": float((time.perf_counter() - t_all0) * 1e3),
    }
    return E_far, H_far, info


def compute_fpo_gbma_far_field_2d(
    expansion,
    u_vals: np.ndarray | None = None,
    v_vals: np.ndarray | None = None,
    theta_max_deg: float = 5.0,
    n_u: int = 101,
    n_v: int = 101,
    origin: np.ndarray | None = None,
    edge_sigma: float = 3.5,
    use_lowrank_interior: bool = True,
    edge_gram_tol: float = 3e-5,
    prefer_backend: str = "auto",
    edge_continuation: str = "auto",
    edge_prune_db: float | None = -125.0,
):
    """一次性计算全 2D 方向余弦平面 (u, v) 远场立体方向图（单反与双反通用）。

    返回 `(E_far_2d, H_far_2d, U, V, info)`，其中 `E_far_2d`/`H_far_2d` 形状为 `(Nu, Nv, 3)`。
    """
    if u_vals is None:
        u_lim = float(np.sin(np.deg2rad(float(theta_max_deg))))
        u_1d = np.linspace(-u_lim, u_lim, int(n_u))
    else:
        u_1d = np.asarray(u_vals, dtype=float).ravel()
    if v_vals is None:
        v_lim = float(np.sin(np.deg2rad(float(theta_max_deg))))
        v_1d = np.linspace(-v_lim, v_lim, int(n_v))
    else:
        v_1d = np.asarray(v_vals, dtype=float).ravel()

    U, V = np.meshgrid(u_1d, v_1d, indexing="ij")
    E_flat, H_flat, info = _eval_farfield_uv_points_2d(
        expansion, U.ravel(), V.ravel(), origin=origin,
        edge_sigma=edge_sigma, use_lowrank_interior=use_lowrank_interior,
        edge_gram_tol=edge_gram_tol, prefer_backend=prefer_backend,
        grid_uv=(u_1d, v_1d),
        edge_continuation=edge_continuation,
        edge_prune_db=edge_prune_db,
    )
    Nu, Nv = U.shape
    return E_flat.reshape(Nu, Nv, 3), H_flat.reshape(Nu, Nv, 3), U, V, info


def compute_fpo_gbma_far_field_cuts(
    expansion,
    theta_deg,
    phi_list,
    origin: np.ndarray | None = None,
    mode: str = "auto",
    edge_sigma: float = 3.5,
    use_lowrank_interior: bool = True,
    edge_gram_tol: float = 3e-5,
    prefer_backend: str = "auto",
    edge_continuation: str = "auto",
    edge_prune_db: float | None = -125.0,
):
    """统一多切面远场求解器：按切面数与 2D 节点成本比自动选择 1D 快速切面或共享 2D 一次性引擎。

    返回 `(cuts_dict, info)`，其中 `cuts_dict[float(phi)] = (E_far, H_far)`。
    """
    th_arr = np.asarray(theta_deg, dtype=float).ravel()
    phis = [float(p) for p in phi_list]
    n_phi = len(phis)
    if n_phi == 0:
        return {}, {"mode": "empty"}

    mode_l = str(mode).strip().lower()
    if mode_l not in ("auto", "1d", "2d"):
        raise ValueError(f"mode 只能为 'auto'/'1d'/'2d'，当前为 {mode!r}")

    batch = expansion.batch_solver
    k = float(expansion.k)
    origin_arr = np.zeros(3, dtype=float) if origin is None else np.asarray(origin, dtype=float)
    O_rel = batch.O - origin_arr[None, :]

    use_2d = (mode_l == "2d")
    if mode_l == "auto" and n_phi >= 2:
        th_r = np.deg2rad(th_arr)
        s_th = np.sin(th_r)
        c_th = np.cos(th_r)
        if np.all(c_th >= 0.0):
            u_all = np.concatenate([s_th * np.cos(np.deg2rad(p)) for p in phis])
            v_all = np.concatenate([s_th * np.sin(np.deg2rad(p)) for p in phis])
            delta_u_1d = max(float(np.max(s_th) - np.min(s_th)), 1e-6)
            delta_c = max(float(np.max(c_th) - np.min(c_th)), 0.0)
            z_half = 0.5 * (float(np.max(O_rel[:, 2])) - float(np.min(O_rel[:, 2]))) if batch.M > 0 else 0.0
            w_eff = float(np.max(batch.w_beam)) if batch.M > 0 else 0.0
            K_1d = max(16, int(np.ceil(1.85 * ((k * 2.5 * w_eff / _PI) * delta_u_1d + (k * z_half * delta_c) / _PI))) + 7)
            margin_norm = float(edge_sigma) * batch.w_beam / np.maximum(batch.a_rim, 1e-12)
            idx_cand = np.where(batch.rho0 < np.maximum(1.0 - margin_norm, 0.0))[0]
            _, _, K_eu, K_ev = _compute_2d_node_counts(
                batch, O_rel,
                float(np.min(u_all)), float(np.max(u_all)),
                float(np.min(v_all)), float(np.max(v_all)),
                float(np.min(c_th)), float(np.max(c_th)),
                idx_cand, edge_sigma,
            )
            use_2d = (n_phi * K_1d > 1.35 * K_eu * K_ev)

    t0 = time.perf_counter()
    if not use_2d:
        if n_phi >= 2 and batch.M >= 128:
            # 预先构建内区 2D Chebyshev QR 锚点缓存，再并发执行独立切面（释放 GIL 的 NumPy/wofz 获 ~1.8–2.2× 提速）
            if use_lowrank_interior:
                margin_norm = float(edge_sigma) * batch.w_beam / np.maximum(batch.a_rim, 1e-12)
                idx_cand_w = np.where(batch.rho0 < np.maximum(1.0 - margin_norm, 0.0))[0]
                if idx_cand_w.size >= 400:
                    batch._get_interior_poly_cache(idx_cand_w)

            def _run_cut(p_val: float):
                E_f, H_f, ku = compute_fpo_gbma_far_field(
                    expansion, th_arr, p_val, origin=origin_arr,
                    edge_sigma=edge_sigma, use_lowrank_interior=use_lowrank_interior,
                )
                return p_val, E_f, H_f, int(ku)

            cuts = {}
            k_list = []
            with ThreadPoolExecutor(max_workers=min(n_phi, 3)) as pool:
                for p_val, E_f, H_f, ku in pool.map(_run_cut, phis):
                    cuts[p_val] = (E_f, H_f)
                    k_list.append(ku)
            k_used = max(k_list) if k_list else 0
        else:
            cuts = {}
            k_used = 0
            for p in phis:
                E_f, H_f, k_used = compute_fpo_gbma_far_field(
                    expansion, th_arr, p, origin=origin_arr,
                    edge_sigma=edge_sigma, use_lowrank_interior=use_lowrank_interior,
                )
                cuts[p] = (E_f, H_f)
        info = {
            "mode": "1d",
            "n_phi": n_phi,
            "K_1d": int(k_used),
            "t_total_ms": float((time.perf_counter() - t0) * 1e3),
        }
        return cuts, info

    th_r = np.deg2rad(th_arr)
    s_th = np.sin(th_r)
    N_th = th_arr.size
    u_stack = np.concatenate([s_th * np.cos(np.deg2rad(p)) for p in phis])
    v_stack = np.concatenate([s_th * np.sin(np.deg2rad(p)) for p in phis])
    E_all, H_all, info = _eval_farfield_uv_points_2d(
        expansion, u_stack, v_stack, origin=origin_arr,
        edge_sigma=edge_sigma, use_lowrank_interior=use_lowrank_interior,
        edge_gram_tol=edge_gram_tol, prefer_backend=prefer_backend,
        edge_continuation=edge_continuation, edge_prune_db=edge_prune_db,
    )
    cuts = {}
    for i, p in enumerate(phis):
        cuts[p] = (E_all[i * N_th : (i + 1) * N_th], H_all[i * N_th : (i + 1) * N_th])
    info["mode"] = "2d"
    info["n_phi"] = n_phi
    return cuts, info


def recommend_farfield_engine(
    n_phi: int = 3,
    n_theta: int = 501,
    is_dual: bool = True,
    grid_2d_shape: tuple[int, int] | None = None,
    D_over_lam: float = 500.0,
    theta_max_deg: float = 5.0,
    is_shaping_loop: bool = False,
) -> dict:
    """基于实测复杂度与 2D 节点-束数守恒权衡的统一远场引擎自动路由建议（对应论文第 4.3.4 节选型矩阵）。

    规则摘要：
    - 反复主面赋形迭代 (`is_shaping_loop=True`)：优先 `full_gbma_v2`（零重展开射线推进，单轮提速 7×–17×）；
    - 双反射面大范围 2D 全立体图（网格点数 >= 6400 或切面数 >= 24）：优先 `hybrid_gbma_fpo`
      （Stage 1+2 GBMA 算主面电流 + Stage 3 轴向 Chebyshev + 2D-NUFFT，50 GHz 201×201 仅 2.85 s）；
    - 双反射面少切面（1–20 切面）：优先 `full_gbma_v2`（四级边缘复鞍点 + 自适应 `-55 dB` 选束，3 切面 0.25 s）；
    - 单反射面低中频窄角（D/λ < 150 且 θ_max <= 8°）：优先 `fpo`；
    - 单反射面超电大宽角（D/λ >= 300 或 θ_max >= 10°）：优先 `full_gbma_v2`（标准抛物面用 `geometry_ratio` 仅 37–91 束）。
    """
    n_2d = (int(grid_2d_shape[0]) * int(grid_2d_shape[1])) if grid_2d_shape is not None else 0
    if is_shaping_loop:
        return {
            "engine": "full_gbma_v2",
            "stage3_mode": "1d_cuts" if n_2d == 0 and int(n_phi) <= 12 else "2d_grid",
            "reason": "主面赋形迭代场景下冻结虚拟等圆辅助面并做解析射线推进，零重展开单轮提速 7×–17×。",
        }
    if is_dual:
        if n_2d >= 6400 or int(n_phi) >= 24:
            return {
                "engine": "hybrid_gbma_fpo",
                "stage3_mode": "axial_cheb_2d_nufft",
                "reason": "双反大网格 2D 立体图存在束数与 2D 角度节点守恒权衡，Hybrid GBMA-FPO（轴向 Chebyshev + 2D-NUFFT）耗时更低。",
            }
        return {
            "engine": "full_gbma_v2",
            "stage3_mode": "1d_cuts" if int(n_phi) <= 12 else "2d_grid",
            "reason": "双反少切面分析优先 Full-GBMA V2（`-55 dB` 自适应包络选束 + 四级边缘复鞍点求解器）。",
        }
    # 单反射面路由
    if float(D_over_lam) < 150.0 and float(theta_max_deg) <= 8.0 and n_2d == 0:
        return {
            "engine": "fpo",
            "stage3_mode": "1d_cuts",
            "reason": "低中频窄角单反直接自动收敛 FPO 常数开销更小。",
        }
    return {
        "engine": "full_gbma_v2",
        "stage3_mode": "1d_cuts" if n_2d == 0 and int(n_phi) <= 12 else "2d_grid",
        "reason": "高电尺寸或宽角单反优先 GBMA（标准抛物面用 geometry_ratio 选斑 O(1) 束数即可反超 FPO）。",
    }
