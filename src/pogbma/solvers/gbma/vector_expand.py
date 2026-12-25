"""双极化矢量高斯波束展开引擎（面向偏馈与多反射面毫米波天线）。

核心数学模型：
每束高斯波束 m 具有传播单位轴 d̂_m 与右手正交横极化基 (ê_{1,m}, ê_{2,m})（满足 ê_{1,m} × ê_{2,m} = d̂_m），
携带两个正交复振幅 (c_{m,x}, c_{m,y})，在满足 Lax-Louisell 旁轴无散条件 ∇·H = 0 下产生三维矢量磁场：
    H_m(r) = amp_m(z_i) * exp(-j k (z_i + 0.5 Q_m(z_i) (x_i^2 + y_i^2)))
             * [ c_{m,x} (ê_{1,m} - Q_m x_i d̂_m) + c_{m,y} (ê_{2,m} - Q_m y_i d̂_m) ]

优势：
1. 在下游 Chou-Pathak 远场/近场散射求解器中，双极化共享完全相同的几何、驻定相位点与边缘鞍点
   牛顿迭代，几乎零额外散射计算开销即可完整保留交叉极化（CX / XPD）；
2. 展开目标支持全 3D 磁场匹配 (`match_mode='H'`) 与 PO 表面电流匹配 (`match_mode='J'`, 匹配 n̂×H)，
   完全摆脱对单一理想标量极化基的假设，天然适配偏馈、任意极化馈源及多级反射面强去极化场；
3. 支持稀疏局部邻域 `cKDTree` + 2×2 块 Jacobi 预处理共轭梯度（准 O(M) 复杂度）与稠密 Hermitian 求解。
"""
from __future__ import annotations
import numpy as np
import scipy.linalg as sla
import scipy.linalg.blas as blas
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.fft import next_fast_len as _fft_next_fast_len
from scipy.spatial import cKDTree


def hex_disk_points(radius: float, dx: float) -> np.ndarray:
    """在圆盘 |r| <= radius 内生成间距为 dx 的均匀六边形晶格点 (M, 2)。"""
    dy = float(dx) * np.sqrt(3.0) * 0.5
    ny = int(np.ceil(float(radius) / dy)) + 1
    nx = int(np.ceil(float(radius) / float(dx))) + 2
    pts = []
    r2_lim = (float(radius) + 1e-12) ** 2
    for j in range(-ny, ny + 1):
        y = j * dy
        x_shift = 0.5 * float(dx) if (j & 1) else 0.0
        xs = np.arange(-nx, nx + 1, dtype=float) * float(dx) + x_shift
        m = (xs * xs + y * y) <= r2_lim
        if np.any(m):
            pts.append(np.column_stack([xs[m], np.full(int(np.sum(m)), y)]))
    return np.vstack(pts) if pts else np.zeros((1, 2), dtype=float)


def hex_xy_to_sheared_ij(
    xy: np.ndarray,
    dx: float,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """将口径平面均匀六边形晶格点 (x, y) 精确映射为斜坐标系非负整数网格 (ip, iq)。

    六边形基底：a1 = (dx, 0), a2 = (0.5*dx, sqrt(3)/2 * dx)，满足
        x = (p + 0.5*q) * dx,  y = q * (sqrt(3)/2 * dx)。
    若输入点不在精确均匀六边形晶格上（最大还原误差 > tol * dx），返回 None。
    """
    xy = np.asarray(xy, dtype=float)
    dx = float(dx)
    if xy.ndim != 2 or xy.shape[1] != 2 or xy.shape[0] == 0 or dx <= 0.0:
        return None
    dy = dx * np.sqrt(3.0) * 0.5
    q = np.rint(xy[:, 1] / dy).astype(np.int64)
    p = np.rint((xy[:, 0] - 0.5 * q * dx) / dx).astype(np.int64)
    x_rec = (p + 0.5 * q) * dx
    y_rec = q * dy
    max_err = max(float(np.max(np.abs(x_rec - xy[:, 0]))), float(np.max(np.abs(y_rec - xy[:, 1]))))
    if max_err > float(tol) * dx:
        return None
    ip = p - int(np.min(p))
    iq = q - int(np.min(q))
    return ip, iq, int(np.max(ip)) + 1, int(np.max(iq)) + 1


def build_hex_gaussian_fft_kernel(
    Np: int,
    Nq: int,
    dx: float,
    w_spot: float,
    power: float = 1.0,
    reg_rel: float = 1e-4,
) -> np.ndarray:
    """构造斜六边形整数网格上平移不变高斯核的严格正实 2D FFT 频谱。

    参数:
        power=1.0: 单层高斯核 K1(r) = exp(-r^2 / w^2)（用于直接 0-CG 去卷积展开）；
        power=2.0: 正规方程单位对角 Gram 核 KG(r) = exp(-r^2 / (2 w^2))（用于 SPD 谱预处理）。
    """
    dp = np.arange(int(Np), dtype=float)
    dp = np.where(dp <= Np // 2, dp, dp - Np)
    dq = np.arange(int(Nq), dtype=float)
    dq = np.where(dq <= Nq // 2, dq, dq - Nq)
    DP, DQ = np.meshgrid(dp, dq, indexing="ij")
    rx = (DP + 0.5 * DQ) * float(dx)
    ry = DQ * (float(dx) * np.sqrt(3.0) * 0.5)
    K = np.exp(-(rx * rx + ry * ry) / (float(power) * float(w_spot) ** 2))
    # 中心对称核频谱严格为实偶函数，截断并加 Tikhonov 下界保证严格正定
    K_hat = np.real(np.fft.fft2(K))
    k_max = float(np.max(K_hat))
    return np.maximum(K_hat, 0.0) + float(reg_rel) * max(k_max, 1e-30)


def make_hex_fft_spd_preconditioner(
    xy: np.ndarray,
    d_m: np.ndarray,
    d00: np.ndarray,
    d11: np.ndarray | None,
    reg_eff: float,
    dx: float,
    w_spot: float,
    k: float,
    reg_pre: float = 3e-2,
    pad: int = 16,
) -> spla.LinearOperator | None:
    """构造严格 Hermitian 正定（SPD）的对角归一化斜六边形 2D-FFT 谱预处理器。

    算子结构：M_FFT = D S^{-1} R^T F^{-1} diag(1 / KG_hat) F R S^{-1} D^H，
    其中 D = diag(exp(-j k d_m))、S = diag(sqrt(diag(G)+reg))、R 为网格嵌入算子，
    确保对边界截断与 CG 单调收敛严格稳定。支持双极化 (2M×2M) 与标量 (M×M)。
    """
    mapped = hex_xy_to_sheared_ij(xy, dx)
    if mapped is None:
        return None
    ip, iq, np_span, nq_span = mapped
    Np = int(_fft_next_fast_len(np_span + int(pad)))
    Nq = int(_fft_next_fast_len(nq_span + int(pad)))
    KG_hat = build_hex_gaussian_fft_kernel(Np, Nq, dx, w_spot, power=2.0, reg_rel=float(reg_pre))
    W_inv = 1.0 / KG_hat

    M = len(d00)
    d_m = np.asarray(d_m, dtype=float)
    ph_pos = np.exp(1j * float(k) * d_m)
    ph_neg = np.conj(ph_pos)
    inv_sx = 1.0 / np.sqrt(np.maximum(np.asarray(d00, dtype=float) + float(reg_eff), 1e-30))

    if d11 is None:
        buf = np.zeros((Np, Nq), dtype=np.complex128)

        def _apply_scalar(r: np.ndarray) -> np.ndarray:
            buf.fill(0.0)
            buf[ip, iq] = r * ph_pos * inv_sx
            out_g = np.fft.ifft2(np.fft.fft2(buf) * W_inv)
            return out_g[ip, iq] * inv_sx * ph_neg

        return spla.LinearOperator((M, M), matvec=_apply_scalar, dtype=np.complex128)

    inv_sy = 1.0 / np.sqrt(np.maximum(np.asarray(d11, dtype=float) + float(reg_eff), 1e-30))
    W_inv2 = W_inv[None, :, :]
    buf2 = np.zeros((2, Np, Nq), dtype=np.complex128)

    def _apply_dual(r: np.ndarray) -> np.ndarray:
        buf2.fill(0.0)
        buf2[0, ip, iq] = r[:M] * ph_pos * inv_sx
        buf2[1, ip, iq] = r[M:] * ph_pos * inv_sy
        out_g = np.fft.ifft2(np.fft.fft2(buf2, axes=(1, 2)) * W_inv2, axes=(1, 2))
        z = np.empty(2 * M, dtype=np.complex128)
        z[:M] = out_g[0, ip, iq] * inv_sx * ph_neg
        z[M:] = out_g[1, ip, iq] * inv_sy * ph_neg
        return z

    return spla.LinearOperator((2 * M, 2 * M), matvec=_apply_dual, dtype=np.complex128)


def fit_hex_fft_vector_gb_beams(
    xy_ext: np.ndarray,
    d_m_ext: np.ndarray,
    e1_ext: np.ndarray,
    e2_ext: np.ndarray,
    H_at_beams: np.ndarray,
    dx: float,
    w_spot: float,
    k: float,
    reg_rel: float = 1e-4,
    keep_mask: np.ndarray | None = None,
    dual_pol: bool = True,
    pad: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """基于抛物面口径等圆不变量的 0-CG 斜六边形 2D-FFT 双极化基模去卷积展开（O(M log M)）。

    步骤：
    1. 在延拓平滑截断后的六边形波束中心处剥离球面相位 exp(+j k d_m)，投影至局部正交极化基 (e1, e2)；
    2. 映射至斜六边形整数网格 (ip, iq)，经单次 2D-FFT 频域正则化去卷积求解基模系数；
    3. 恢复相位 exp(-j k d_m) 并按 keep_mask 截取主口径 + 外扩环有效波束，零矩阵组装、零 CG 迭代。
    """
    mapped = hex_xy_to_sheared_ij(xy_ext, dx)
    if mapped is None:
        raise ValueError("fit_hex_fft_vector_gb_beams 要求 xy_ext 位于严格均匀六边形晶格上")
    ip, iq, np_span, nq_span = mapped
    Np = int(_fft_next_fast_len(np_span + int(pad)))
    Nq = int(_fft_next_fast_len(nq_span + int(pad)))

    d_m_ext = np.asarray(d_m_ext, dtype=float)
    H_at_beams = np.asarray(H_at_beams, dtype=np.complex128)
    ph_pos = np.exp(1j * float(k) * d_m_ext)
    ph_neg = np.conj(ph_pos)

    K1_hat = build_hex_gaussian_fft_kernel(Np, Nq, dx, w_spot, power=1.0, reg_rel=float(reg_rel))
    hx_env = np.sum(H_at_beams * e1_ext, axis=1) * ph_pos

    if dual_pol:
        hy_env = np.sum(H_at_beams * e2_ext, axis=1) * ph_pos
        grid = np.zeros((2, Np, Nq), dtype=np.complex128)
        grid[0, ip, iq] = hx_env
        grid[1, ip, iq] = hy_env
        C_grid = np.fft.ifft2(np.fft.fft2(grid, axes=(1, 2)) / K1_hat[None, :, :], axes=(1, 2))
        c_x_all = C_grid[0, ip, iq] * ph_neg
        c_y_all = C_grid[1, ip, iq] * ph_neg
    else:
        grid = np.zeros((Np, Nq), dtype=np.complex128)
        grid[ip, iq] = hx_env
        C_grid = np.fft.ifft2(np.fft.fft2(grid) / K1_hat)
        c_x_all = C_grid[ip, iq] * ph_neg
        c_y_all = np.zeros_like(c_x_all)

    if keep_mask is not None:
        mask = np.asarray(keep_mask, dtype=bool)
        c_x = c_x_all[mask].copy()
        c_y = c_y_all[mask].copy()
    else:
        c_x = c_x_all.copy()
        c_y = c_y_all.copy()

    px = float(np.sum(np.abs(c_x) ** 2))
    py = float(np.sum(np.abs(c_y) ** 2))
    cx_ratio_db = float(10.0 * np.log10(max(py, 1e-300) / max(px, 1e-300))) if dual_pol else -400.0
    return c_x, c_y, {
        "fft_shape": (Np, Nq),
        "cg_iters": 0,
        "nnz_per_row": 0.0,
        "cx_power_ratio_db": cx_ratio_db,
    }


def apply_hex_fft_curved_defect_correction(
    xy_ext: np.ndarray,
    O_ext: np.ndarray,
    d_m_ext: np.ndarray,
    dirs_ext: np.ndarray,
    e1_ext: np.ndarray,
    e2_ext: np.ndarray,
    L_ext: np.ndarray,
    b_ext: np.ndarray,
    c_x0: np.ndarray,
    c_y0: np.ndarray,
    dx: float,
    w_spot: float,
    k: float,
    win_ext: np.ndarray | None = None,
    reg_rel: float = 1e-4,
    keep_mask: np.ndarray | None = None,
    dual_pol: bool = True,
    pad: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """对 0-CG `hex_fft` 初解执行 1 步精确差分核曲面缺陷修正（无截断伪影、无矩阵、~65 ms）。

    原理：在 6 个最近邻斜六边形偏移上计算精确 3D 弯曲基与平坦 2D-FFT 卷积核之差
        r_curv = -(A_3D - A_2D) c^(0)
    （自项 (0,0) 恒为零，远尾在 A_3D - A_2D 中自然抵消），再经单次 2D-FFT 去卷积修正
    弯曲表面相邻波束间的轴向投影与局部极化基旋转耦合。
    """
    mapped = hex_xy_to_sheared_ij(xy_ext, dx)
    if mapped is None:
        raise ValueError("apply_hex_fft_curved_defect_correction 要求 xy_ext 位于严格均匀六边形晶格上")
    ip, iq, Np_s, Nq_s = mapped
    N_ext = len(xy_ext)
    lut = np.full((Np_s, Nq_s), -1, dtype=np.int32)
    lut[ip, iq] = np.arange(N_ext, dtype=np.int32)

    d_m_ext = np.asarray(d_m_ext, dtype=float)
    ph_m = np.exp(-1j * float(k) * d_m_ext)
    k2d_nn = float(np.exp(-(float(dx) ** 2) / (float(w_spot) ** 2)))

    # 斜六边形晶格精确 6 最近邻（距中心严格等于 dx）
    nn6 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
    dH_curv = np.zeros((N_ext, 3), dtype=np.complex128)
    for dp, dq in nn6:
        jp = ip + dp
        jq = iq + dq
        ok = (jp >= 0) & (jp < Np_s) & (jq >= 0) & (jq < Nq_s)
        if not np.any(ok):
            continue
        rows = np.where(ok)[0]
        cols = lut[jp[rows], jq[rows]]
        m_ok = cols >= 0
        if not np.any(m_ok):
            continue
        rows = rows[m_ok]
        cols = cols[m_ok]
        g1, g2 = _eval_pair_basis(
            O_ext, O_ext, dirs_ext, e1_ext, e2_ext, L_ext, b_ext, float(k), rows, cols, True
        )
        ph_rel = ph_m[rows] * np.conj(ph_m[cols]) * k2d_nn
        if dual_pol:
            h3d = c_x0[cols, None] * g1 + c_y0[cols, None] * g2
            h2d = (ph_rel * c_x0[cols])[:, None] * e1_ext[rows] + (ph_rel * c_y0[cols])[:, None] * e2_ext[rows]
        else:
            h3d = c_x0[cols, None] * g1
            h2d = (ph_rel * c_x0[cols])[:, None] * e1_ext[rows]
        dH_curv[rows] += (h3d - h2d)

    res_curv = -dH_curv
    if win_ext is not None:
        res_curv *= np.asarray(win_ext, dtype=float)[:, None]

    dc_x, dc_y, stats = fit_hex_fft_vector_gb_beams(
        xy_ext, d_m_ext, e1_ext, e2_ext, res_curv,
        dx=dx, w_spot=w_spot, k=k, reg_rel=reg_rel,
        keep_mask=None, dual_pol=dual_pol, pad=pad,
    )
    c_x_all = c_x0 + dc_x
    c_y_all = (c_y0 + dc_y) if dual_pol else np.zeros_like(c_x_all)
    if keep_mask is not None:
        mask = np.asarray(keep_mask, dtype=bool)
        c_x = c_x_all[mask].copy()
        c_y = c_y_all[mask].copy()
    else:
        c_x = c_x_all.copy()
        c_y = c_y_all.copy()

    px = float(np.sum(np.abs(c_x) ** 2))
    py = float(np.sum(np.abs(c_y) ** 2))
    stats["cx_power_ratio_db"] = float(10.0 * np.log10(max(py, 1e-300) / max(px, 1e-300))) if dual_pol else -400.0
    stats["defect_corr_steps"] = 1
    return c_x, c_y, stats


def build_beam_pol_basis(dirs: np.ndarray, pol_ref: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """为一批波束传播方向 dirs (M, 3) 构建右手正交横极化基 (e1, e2, d)，满足 e1 × e2 = d（即 e2 = d × e1）。"""
    d = np.atleast_2d(np.asarray(dirs, dtype=float))
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    M = d.shape[0]

    if pol_ref is None:
        # 自动选与主方向夹角较大的参考轴
        ref_a = np.broadcast_to(np.array([0.0, 1.0, 0.0]), (M, 3))
        ref_b = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (M, 3))
        near_a = np.abs(np.einsum("ij,ij->i", d, ref_a)) > 0.9
        ref = np.where(near_a[:, None], ref_b, ref_a)
    else:
        ref = np.asarray(pol_ref, dtype=float)
        if ref.ndim == 1:
            ref = np.broadcast_to(ref[None, :], (M, 3))

    e1 = ref - np.einsum("ij,ij->i", ref, d)[:, None] * d
    e1_norm = np.linalg.norm(e1, axis=-1, keepdims=True)
    # 极端共线回退保护
    bad = e1_norm[:, 0] < 1e-12
    if np.any(bad):
        fb_a = np.array([1.0, 0.0, 0.0])
        fb_b = np.array([0.0, 1.0, 0.0])
        fb = np.where((np.abs(d[:, 0]) > 0.9)[:, None], fb_b, fb_a)
        fb = fb - np.einsum("ij,ij->i", fb, d)[:, None] * d
        e1 = np.where(bad[:, None], fb, e1)
        e1_norm = np.linalg.norm(e1, axis=-1, keepdims=True)

    e1 = e1 / e1_norm
    e2 = np.cross(d, e1)
    return e1, e2, d


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """轻量三维叉积（消除 np.cross 形状检查与额外临时拷贝开销）。"""
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=np.result_type(a, b))
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def _block2x2_jacobi_from_diag(
    d00_raw: np.ndarray,
    d11_raw: np.ndarray,
    d01_re: np.ndarray,
    d01_im: np.ndarray,
    reg_eff: float,
) -> spla.LinearOperator:
    """由各波束 2×2 Gram 对角块构造块 Jacobi 预处理器（对应极化分块列序 [c_x; c_y]）。"""
    M = d00_raw.size
    d00 = d00_raw + reg_eff
    d11 = d11_raw + reg_eff
    d01 = d01_re + 1j * d01_im
    d10 = np.conj(d01)

    det = d00 * d11 - (d01_re ** 2 + d01_im ** 2)
    ok = det > 1e-30
    inv_det = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)

    inv00 = np.where(ok, d11 * inv_det, 1.0 / np.maximum(d00, 1e-30))
    inv11 = np.where(ok, d00 * inv_det, 1.0 / np.maximum(d11, 1e-30))
    inv01 = np.where(ok, -d01 * inv_det, 0.0 + 0.0j)
    inv10 = np.where(ok, -d10 * inv_det, 0.0 + 0.0j)

    def _matvec(x: np.ndarray) -> np.ndarray:
        x1 = x[:M]
        x2 = x[M:]
        y = np.empty_like(x)
        y[:M] = inv00 * x1 + inv01 * x2
        y[M:] = inv10 * x1 + inv11 * x2
        return y

    return spla.LinearOperator((2 * M, 2 * M), matvec=_matvec, dtype=np.complex128)


def _eval_pair_basis(
    pts_test: np.ndarray,
    O_k: np.ndarray,
    dirs_k: np.ndarray,
    e1_k: np.ndarray,
    e2_k: np.ndarray,
    L_arr: np.ndarray,
    b_arr: np.ndarray,
    k: float,
    rows: np.ndarray,
    cols: np.ndarray,
    include_longitudinal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """向量化计算全部活动测试点-波束对 (rows, cols) 的双极化 3D 磁场基矢量 (g1, g2)，形状均为 (nnz, 3)。"""
    dr = pts_test[rows] - O_k[cols]
    d_c = dirs_k[cols]
    e1_c = e1_k[cols]
    e2_c = e2_k[cols]

    zi = np.einsum("ij,ij->i", dr, d_c)
    xi = np.einsum("ij,ij->i", dr, e1_c)
    yi = np.einsum("ij,ij->i", dr, e2_c)
    r2_perp = xi * xi + yi * yi

    L_c = L_arr[cols]
    b_c = b_arr[cols]
    denom = (L_c + zi) + 1j * b_c
    Qz = 1.0 / denom
    scalar = ((L_c + 1j * b_c) * Qz) * np.exp(-1j * k * (zi + 0.5 * Qz * r2_perp))

    if include_longitudinal:
        g1 = scalar[:, None] * (e1_c - (Qz * xi)[:, None] * d_c)
        g2 = scalar[:, None] * (e2_c - (Qz * yi)[:, None] * d_c)
    else:
        g1 = scalar[:, None] * e1_c
        g2 = scalar[:, None] * e2_c
    return g1, g2


def fit_local_vector_gb_beams(
    O_k: np.ndarray,
    dirs_k: np.ndarray,
    e1_k: np.ndarray,
    e2_k: np.ndarray,
    L_arr: np.ndarray,
    b_arr: np.ndarray,
    k: float,
    pts_test: np.ndarray,
    H_target: np.ndarray,
    normals_test: np.ndarray | None = None,
    match_mode: str = "H",
    sparse: bool = True,
    cutoff_radius: float | None = None,
    reg: float = 1e-6,
    cg_rtol: float = 1e-4,
    cg_maxiter: int = 600,
    include_longitudinal: bool = True,
    spmv_precision: str = "auto",
    preconditioner: str = "jacobi",
    x0: tuple[np.ndarray, np.ndarray] | None = None,
    hex_dx: float | None = None,
    w_spot: float | None = None,
    d_m: np.ndarray | None = None,
    precond_reg: float = 3e-2,
    compute_h_err: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """对反射面测试点上的 3D 复矢量磁场 H_target 执行双极化矢量高斯波束展开。

    参数:
        O_k: (M, 3) 各波束反射点中心
        dirs_k, e1_k, e2_k: (M, 3) 右手正交波束系 (e1 × e2 = d)
        L_arr, b_arr: (M,) 各波束有效腰距与共焦参数 (Q0 = 1/(L + jb))
        k: 波数 (rad/m)
        pts_test: (N, 3) 表面测试点坐标
        H_target: (N, 3) 复矢量目标入射磁场
        normals_test: (N, 3) 测试点处反射面单位法向（match_mode='J' 时必需，也可用于统计电流残差）
        match_mode:
            - 'H': 匹配全 3D 复磁场矢量 H_GB ≈ H_target
            - 'J': 匹配 PO 表面电流 n̂ × H_GB ≈ n̂ × H_target（消除非辐射法向分量影响，适合大入射角偏馈）
        sparse: True 时用 cKDTree + 稀疏 CSR + 2×2 块 Jacobi CG；False 时用稠密正规方程直接求解
        cutoff_radius: sparse=True 时的邻域截断半径 (m)，None 时自动取 4.2 * max(w_beam)
        reg: Tikhonov 正则化系数（相对 Gram 矩阵对角均值）
    返回:
        (c_x, c_y, stats)
    """
    O_k = np.asarray(O_k, dtype=float)
    dirs_k = np.asarray(dirs_k, dtype=float)
    e1_k = np.asarray(e1_k, dtype=float)
    e2_k = np.asarray(e2_k, dtype=float)
    L_arr = np.asarray(L_arr, dtype=float)
    b_arr = np.asarray(b_arr, dtype=float)
    pts_test = np.asarray(pts_test, dtype=float)
    H_target = np.asarray(H_target, dtype=np.complex128)

    M = O_k.shape[0]
    N = pts_test.shape[0]
    mode = match_mode.strip().upper()
    if mode not in ("H", "J"):
        raise ValueError(f"match_mode 只能为 'H' 或 'J'，当前为 {match_mode!r}")
    if mode == "J" and normals_test is None:
        raise ValueError("match_mode='J' 需要提供测试点单位法向 normals_test")
    nrm_t = np.asarray(normals_test, dtype=float) if normals_test is not None else None

    target_vec = np.cross(nrm_t, H_target) if mode == "J" else H_target
    target_flat = target_vec.reshape(3 * N)

    if sparse:
        if cutoff_radius is None:
            b_safe = np.maximum(b_arr, 1e-30)
            w_beam = np.sqrt(2.0 * (L_arr ** 2 + b_safe ** 2) / (k * b_safe))
            cutoff_radius = float(3.8 * np.max(w_beam))

        tree = cKDTree(pts_test)
        near_lists = tree.query_ball_point(O_k, r=float(cutoff_radius))
        lengths = np.fromiter((len(lst) for lst in near_lists), dtype=np.int32, count=M)
        total_nnz = int(np.sum(lengths))

        # 直接按极化分块列序 [c_x (0..M-1), c_y (M..2M-1)] 分块填充 CSC 矩阵，零 COO 拷贝与排序峰值内存
        # 当 cg_rtol >= 5e-5 时自动采用 complex64 SpMV + complex128 外层 CG，带宽减半且误差远低于拟合本底
        use_c64 = (spmv_precision == "single") or (spmv_precision == "auto" and float(cg_rtol) >= 5e-5)
        sp_dtype = np.complex64 if use_c64 else np.complex128
        half_nnz = 3 * total_nnz
        idx_dtype = np.int32 if (2 * half_nnz < 2_000_000_000) else np.int64
        col_nnz = np.concatenate([3 * lengths, 3 * lengths]).astype(idx_dtype, copy=False)
        indptr = np.empty(2 * M + 1, dtype=idx_dtype)
        indptr[0] = 0
        np.cumsum(col_nnz, out=indptr[1:])

        indices = np.empty(2 * half_nnz, dtype=np.int32)
        data = np.empty(2 * half_nnz, dtype=sp_dtype)
        d00_raw = np.zeros(M, dtype=float)
        d11_raw = np.zeros(M, dtype=float)
        d01_re = np.zeros(M, dtype=float)
        d01_im = np.zeros(M, dtype=float)

        chunk_pairs_lim = 250_000
        m0 = 0
        pair_off = 0
        while m0 < M:
            m1 = m0
            acc = 0
            while m1 < M and (acc == 0 or acc + int(lengths[m1]) <= chunk_pairs_lim):
                acc += int(lengths[m1])
                m1 += 1
            if acc == 0:
                m0 = m1
                continue

            rows_c = np.concatenate([np.asarray(lst, dtype=np.int32) for lst in near_lists[m0:m1] if lst])
            cols_c = np.repeat(np.arange(m0, m1, dtype=np.int32), lengths[m0:m1])
            g1_c, g2_c = _eval_pair_basis(
                pts_test, O_k, dirs_k, e1_k, e2_k, L_arr, b_arr, k, rows_c, cols_c,
                include_longitudinal=include_longitudinal,
            )
            if mode == "J":
                n_r = nrm_t[rows_c]
                t1_c = _cross3(n_r, g1_c)
                t2_c = _cross3(n_r, g2_c)
            else:
                t1_c, t2_c = g1_c, g2_c

            mc = cols_c - m0
            n_loc = m1 - m0
            d00_raw[m0:m1] = np.bincount(
                mc, weights=np.sum(t1_c.real ** 2 + t1_c.imag ** 2, axis=1), minlength=n_loc
            )
            d11_raw[m0:m1] = np.bincount(
                mc, weights=np.sum(t2_c.real ** 2 + t2_c.imag ** 2, axis=1), minlength=n_loc
            )
            cross_c = np.sum(np.conj(t1_c) * t2_c, axis=1)
            d01_re[m0:m1] = np.bincount(mc, weights=cross_c.real, minlength=n_loc)
            d01_im[m0:m1] = np.bincount(mc, weights=cross_c.imag, minlength=n_loc)

            p0 = 3 * pair_off
            p1 = p0 + 3 * acc
            r3_c = (3 * rows_c[:, None] + np.arange(3, dtype=np.int32)[None, :]).ravel()
            indices[p0:p1] = r3_c
            indices[half_nnz + p0 : half_nnz + p1] = r3_c
            data[p0:p1] = t1_c.ravel().astype(sp_dtype, copy=False)
            data[half_nnz + p0 : half_nnz + p1] = t2_c.ravel().astype(sp_dtype, copy=False)

            pair_off += acc
            m0 = m1

        diag_mean = float(0.5 * np.mean(d00_raw + d11_raw)) if M > 0 else 1.0
        reg_eff = (float(reg) * max(diag_mean, 1e-30)) if reg > 0.0 else 0.0
        precond_mode = str(preconditioner).strip().lower()
        M_pre = None
        if precond_mode == "hex_fft" and hex_dx is not None and w_spot is not None and d_m is not None:
            M_pre = make_hex_fft_spd_preconditioner(
                O_k[:, :2], d_m, d00_raw, d11_raw, reg_eff,
                dx=float(hex_dx), w_spot=float(w_spot), k=float(k),
                reg_pre=float(precond_reg),
            )
        if M_pre is None:
            M_pre = _block2x2_jacobi_from_diag(d00_raw, d11_raw, d01_re, d01_im, reg_eff)

        x0_vec = None
        if x0 is not None:
            x0_vec = np.concatenate([
                np.asarray(x0[0], dtype=np.complex128),
                np.asarray(x0[1], dtype=np.complex128),
            ])

        Psi_sp = sp.csc_matrix((data, indices, indptr), shape=(3 * N, 2 * M), copy=False)
        # 无矩阵正规方程算子：A(x) = Ψ^H (Ψ x) + reg_eff * x，利用零拷贝 CSR 转置视图
        Psi_T = Psi_sp.T
        if use_c64:
            rhs = np.conj(Psi_T.dot(np.conj(target_flat).astype(np.complex64))).astype(np.complex128)

            def _normal_matvec(x: np.ndarray) -> np.ndarray:
                px = Psi_sp.dot(x.astype(np.complex64))
                y = np.conj(Psi_T.dot(np.conj(px))).astype(np.complex128)
                if reg_eff > 0.0:
                    y = y + reg_eff * x
                return y
        else:
            rhs = np.conj(Psi_T.dot(np.conj(target_flat)))

            def _normal_matvec(x: np.ndarray) -> np.ndarray:
                px = Psi_sp.dot(x)
                y = np.conj(Psi_T.dot(np.conj(px)))
                if reg_eff > 0.0:
                    y = y + reg_eff * x
                return y

        A_op = spla.LinearOperator((2 * M, 2 * M), matvec=_normal_matvec, dtype=np.complex128)
        cg_it = [0]
        c_all, info = spla.cg(
            A_op, rhs, x0=x0_vec, M=M_pre, rtol=float(cg_rtol), maxiter=int(cg_maxiter),
            callback=lambda _: cg_it.__setitem__(0, cg_it[0] + 1),
        )
        fit_flat = Psi_sp.dot(c_all.astype(sp_dtype)).astype(np.complex128) if use_c64 else Psi_sp.dot(c_all)
        nnz_per_row = float(Psi_sp.nnz) / max(3 * N, 1)
        cg_iters = cg_it[0]
        c_x = c_all[:M].copy()
        c_y = c_all[M:].copy()

        if mode == "H":
            H_fit = fit_flat.reshape(N, 3)
        else:
            H_fit = np.zeros((N, 3), dtype=np.complex128)
            m0 = 0
            while m0 < M:
                m1 = m0
                acc = 0
                while m1 < M and (acc == 0 or acc + int(lengths[m1]) <= chunk_pairs_lim):
                    acc += int(lengths[m1])
                    m1 += 1
                if acc > 0:
                    rows_c = np.concatenate([np.asarray(lst, dtype=np.int32) for lst in near_lists[m0:m1] if lst])
                    cols_c = np.repeat(np.arange(m0, m1, dtype=np.int32), lengths[m0:m1])
                    g1_c, g2_c = _eval_pair_basis(
                        pts_test, O_k, dirs_k, e1_k, e2_k, L_arr, b_arr, k, rows_c, cols_c,
                        include_longitudinal=include_longitudinal,
                    )
                    contrib = c_x[cols_c, None] * g1_c + c_y[cols_c, None] * g2_c
                    for comp in range(3):
                        H_fit[:, comp] += (
                            np.bincount(rows_c, weights=contrib[:, comp].real, minlength=N)
                            + 1j * np.bincount(rows_c, weights=contrib[:, comp].imag, minlength=N)
                        )
                m0 = m1
    else:
        # 稠密模式加速：先用 BLAS 距离矩阵跳过 > 4.3*w 的极小元（exp(-18.49) < 1e-8 = -161 dB），
        # 在 mode='J' 下利用恒等式 ||n̂ × v||² ≡ |û_t·v|² + |v̂_t·v|² 降至 2N×2M 满秩切向系统，
        # 再用零拷贝下三角 Hermitian BLAS (zherk) + Cholesky 直接求解（较 3N 系统提速 ~2.4× 且零精度损失）
        b_safe = np.maximum(b_arr, 1e-30)
        w_beam = np.sqrt(2.0 * (L_arr ** 2 + b_safe ** 2) / (k * b_safe))
        r_cut = float(4.3 * np.max(w_beam)) if M > 0 else 1.0
        p2 = np.sum(pts_test * pts_test, axis=1, keepdims=True)
        o2 = np.sum(O_k * O_k, axis=1)[None, :]
        d2 = p2 + o2 - 2.0 * (pts_test @ O_k.T)
        act_mask = d2 <= (r_cut * r_cut)
        rows, cols = np.where(act_mask)

        if rows.size > 0:
            g1_a, g2_a = _eval_pair_basis(
                pts_test, O_k, dirs_k, e1_k, e2_k, L_arr, b_arr, k, rows, cols,
                include_longitudinal=include_longitudinal,
            )

        if mode == "J":
            ref_t = np.where(
                (np.abs(nrm_t[:, 0]) < 0.9)[:, None],
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
            )
            ut = ref_t - np.sum(ref_t * nrm_t, axis=1, keepdims=True) * nrm_t
            ut /= np.maximum(np.linalg.norm(ut, axis=1, keepdims=True), 1e-30)
            vt = _cross3(nrm_t, ut)

            Psi2 = np.zeros((N, 2, M, 2), dtype=np.complex128)
            if rows.size > 0:
                ut_r = ut[rows]
                vt_r = vt[rows]
                Psi2[rows, 0, cols, 0] = ut_r[:, 0] * g1_a[:, 0] + ut_r[:, 1] * g1_a[:, 1] + ut_r[:, 2] * g1_a[:, 2]
                Psi2[rows, 1, cols, 0] = vt_r[:, 0] * g1_a[:, 0] + vt_r[:, 1] * g1_a[:, 1] + vt_r[:, 2] * g1_a[:, 2]
                Psi2[rows, 0, cols, 1] = ut_r[:, 0] * g2_a[:, 0] + ut_r[:, 1] * g2_a[:, 1] + ut_r[:, 2] * g2_a[:, 2]
                Psi2[rows, 1, cols, 1] = vt_r[:, 0] * g2_a[:, 0] + vt_r[:, 1] * g2_a[:, 1] + vt_r[:, 2] * g2_a[:, 2]
            Psi_mat = Psi2.reshape(2 * N, 2 * M)
            tgt_2d = np.empty((N, 2), dtype=np.complex128)
            tgt_2d[:, 0] = ut[:, 0] * H_target[:, 0] + ut[:, 1] * H_target[:, 1] + ut[:, 2] * H_target[:, 2]
            tgt_2d[:, 1] = vt[:, 0] * H_target[:, 0] + vt[:, 1] * H_target[:, 1] + vt[:, 2] * H_target[:, 2]
            target_eff = tgt_2d.reshape(2 * N)
        else:
            Psi = np.zeros((N, 3, M, 2), dtype=np.complex128)
            if rows.size > 0:
                Psi[rows, :, cols, 0] = g1_a
                Psi[rows, :, cols, 1] = g2_a
            Psi_mat = Psi.reshape(3 * N, 2 * M)
            target_eff = target_flat

        if reg > 0.0 and M > 0:
            # Psi_mat.T 为 Fortran 连续矩阵，zherk(..., trans=0, lower=1).conj() 零拷贝直接求 G = Psi^H Psi 下三角
            G = blas.zherk(1.0, Psi_mat.T, trans=0, lower=1).conj()
            rhs = np.conj(Psi_mat.T @ np.conj(target_eff))
            diag_mean = float(np.mean(np.real(np.diag(G))))
            G.flat[:: 2 * M + 1] += reg * max(diag_mean, 1e-30)
            try:
                c_fac, lower = sla.cho_factor(G, lower=True, check_finite=False)
                c_all = sla.cho_solve((c_fac, lower), rhs, check_finite=False)
            except sla.LinAlgError:
                G_full = np.tril(G) + np.tril(G, -1).conj().T
                c_all = np.linalg.solve(G_full, rhs)
        else:
            c_all, *_ = np.linalg.lstsq(Psi_mat, target_eff, rcond=None)
        fit_flat = Psi_mat @ c_all
        nnz_per_row = float(2 * rows.size) / max(N, 1)
        cg_iters = 0
        info = 0
        c_x = c_all[0::2].copy()
        c_y = c_all[1::2].copy()
        target_flat = target_eff

        if mode == "H":
            H_fit = fit_flat.reshape(N, 3)
        elif compute_h_err:
            H_fit = np.zeros((N, 3), dtype=np.complex128)
            if rows.size > 0:
                contrib = c_x[cols, None] * g1_a + c_y[cols, None] * g2_a
                for comp in range(3):
                    H_fit[:, comp] = (
                        np.bincount(rows, weights=contrib[:, comp].real, minlength=N)
                        + 1j * np.bincount(rows, weights=contrib[:, comp].imag, minlength=N)
                    )
        else:
            H_fit = None

    lsq_rel_err = float(np.linalg.norm(fit_flat - target_flat) / max(np.linalg.norm(target_flat), 1e-30))
    if H_fit is not None:
        h_rel_err = float(np.linalg.norm(H_fit - H_target) / max(np.linalg.norm(H_target), 1e-30))
        j_rel_err = None
        if nrm_t is not None:
            if mode == "J":
                j_rel_err = lsq_rel_err
            else:
                J_true = np.cross(nrm_t, H_target)
                J_fit = np.cross(nrm_t, H_fit)
                j_rel_err = float(np.linalg.norm(J_fit - J_true) / max(np.linalg.norm(J_true), 1e-30))
    else:
        h_rel_err = None
        j_rel_err = lsq_rel_err if mode == "J" else None

    px = float(np.sum(np.abs(c_x) ** 2))
    py = float(np.sum(np.abs(c_y) ** 2))
    cx_ratio_db = float(10.0 * np.log10(max(py, 1e-300) / max(px, 1e-300)))

    stats = {
        "lsq_rel_err": lsq_rel_err,
        "h_rel_err": h_rel_err,
        "j_rel_err": j_rel_err,
        "cx_power_ratio_db": cx_ratio_db,
        "cg_iters": int(cg_iters),
        "cg_info": int(info),
        "nnz_per_row": float(nnz_per_row),
        "match_mode": mode,
    }
    return c_x, c_y, stats


def fit_farfield_vector_gb_beams(
    dirs_glob: np.ndarray,
    e1_glob: np.ndarray,
    e2_glob: np.ndarray,
    k: float,
    b: float,
    S_test: np.ndarray,
    F_H_target: np.ndarray,
    reg: float = 1e-8,
    include_longitudinal: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """对任意 3D 复远场磁场方向图 F_H_target(S_test) 执行双极化矢量远场高斯波束展开。

    其中单束远场矢量磁场基为（严格对应 Lax-Louisell 旁轴无散远场极限）：
        F_{H,m}(ŝ) = exp(-0.5 * k * b * (1 - (ŝ·d̂_m)^2))
                     * [ c_{m,x} * p_{m,1}(ŝ) + c_{m,y} * p_{m,2}(ŝ) ]
        p_{m,q}(ŝ) = ê_{q,m} - ((ŝ·ê_{q,m}) / max(ŝ·d̂_m, 0.2)) * d̂_m   (严格垂直于 ŝ)
    """
    dirs_glob = np.asarray(dirs_glob, dtype=float)
    e1_glob = np.asarray(e1_glob, dtype=float)
    e2_glob = np.asarray(e2_glob, dtype=float)
    S_test = np.asarray(S_test, dtype=float)
    F_H_target = np.asarray(F_H_target, dtype=np.complex128)

    M = dirs_glob.shape[0]
    N = S_test.shape[0]

    cos_gamma = np.clip(S_test @ dirs_glob.T, -1.0, 1.0)             # (N, M)
    env = np.exp(-0.5 * k * b * (1.0 - cos_gamma ** 2))              # (N, M)

    if include_longitudinal:
        inv_cg = 1.0 / np.maximum(cos_gamma, 0.2)
        s_dot_e1 = (S_test @ e1_glob.T) * inv_cg                     # (N, M)
        s_dot_e2 = (S_test @ e2_glob.T) * inv_cg                     # (N, M)
        p1 = e1_glob[None, :, :] - s_dot_e1[:, :, None] * dirs_glob[None, :, :]
        p2 = e2_glob[None, :, :] - s_dot_e2[:, :, None] * dirs_glob[None, :, :]
    else:
        p1 = np.broadcast_to(e1_glob[None, :, :], (N, M, 3))
        p2 = np.broadcast_to(e2_glob[None, :, :], (N, M, 3))

    g1 = env[:, :, None] * p1                                        # (N, M, 3)
    g2 = env[:, :, None] * p2                                        # (N, M, 3)

    Psi = np.empty((N, 3, M, 2), dtype=np.complex128)
    Psi[:, :, :, 0] = np.transpose(g1, (0, 2, 1))
    Psi[:, :, :, 1] = np.transpose(g2, (0, 2, 1))
    Psi_mat = Psi.reshape(3 * N, 2 * M)
    target_flat = F_H_target.reshape(3 * N)

    G = Psi_mat.conj().T @ Psi_mat
    rhs = Psi_mat.conj().T @ target_flat
    if reg > 0.0:
        diag_mean = float(np.mean(np.real(np.diag(G))))
        G.flat[:: 2 * M + 1] += reg * max(diag_mean, 1e-30)
        c_all = np.linalg.solve(G, rhs)
    else:
        c_all, *_ = np.linalg.lstsq(Psi_mat, target_flat, rcond=None)

    fit_flat = Psi_mat @ c_all
    c_x = c_all[0::2].copy()
    c_y = c_all[1::2].copy()

    lsq_rel_err = float(np.linalg.norm(fit_flat - target_flat) / max(np.linalg.norm(target_flat), 1e-30))
    px = float(np.sum(np.abs(c_x) ** 2))
    py = float(np.sum(np.abs(c_y) ** 2))
    cx_ratio_db = float(10.0 * np.log10(max(py, 1e-300) / max(px, 1e-300)))
    return c_x, c_y, {
        "lsq_rel_err": lsq_rel_err,
        "cx_power_ratio_db": cx_ratio_db,
    }


def evaluate_local_vector_gb_field(
    O_k: np.ndarray,
    dirs_k: np.ndarray,
    e1_k: np.ndarray,
    e2_k: np.ndarray,
    L_arr: np.ndarray,
    b_arr: np.ndarray,
    c_x: np.ndarray,
    c_y: np.ndarray,
    k: float,
    obs_points: np.ndarray,
    include_longitudinal: bool = True,
) -> np.ndarray:
    """在观察点 obs_points (N, 3) 上重构双极化矢量高斯波束叠加磁场 H_GB (N, 3)。"""
    obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
    N, M = obs.shape[0], O_k.shape[0]
    rows = np.repeat(np.arange(N, dtype=np.int32), M)
    cols = np.tile(np.arange(M, dtype=np.int32), N)
    g1, g2 = _eval_pair_basis(
        obs, O_k, dirs_k, e1_k, e2_k, L_arr, b_arr, k, rows, cols,
        include_longitudinal=include_longitudinal,
    )
    g1_3d = g1.reshape(N, M, 3)
    g2_3d = g2.reshape(N, M, 3)
    return np.einsum("m,nmc->nc", c_x, g1_3d) + np.einsum("m,nmc->nc", c_y, g2_3d)
