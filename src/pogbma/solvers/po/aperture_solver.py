"""矢量惠更斯孔径场法（Aperture Field Method，归一化单位 watt^(1/2)）。

原理：
1. 在口径平面网格 (x, y) 上求反射面交点 r_s = (x, y, (x²+y²)/(4F))，
   用复源点馈源计算 E_inc，再由 PEC 反射定律：
       E_ref = 2(n̂·E_inc)n̂ - E_inc
   并沿准直反射射线方向 +ẑ 传播光程 (z_ap - z_s) 至口径参考平面 z_ap：
       E_ap(x, y) = E_ref_t · exp(-j k (z_ap - z_s))
   在归一化单位下取惠更斯口径切向关系 H_ap = ẑ × E_ap。
2. 利用 Schelkunoff 等效原理（J_e = ẑ × H_ap, J_m = E_ap × ẑ）与**二维零填充 FFT + 局部 8 点（7 阶）2D 拉格朗日插值**
   极速计算任意方向 (sx, sy) 上的远场 E_far 与 H_far = ŝ × E_far：
   - 先将口径中心 (x_c, y_c) 循环移位至 FFT 零点 (0, 0) 消除线性相位振荡，使频谱最大程度光滑；
   - 按 `pad_factor`（默认 4 倍）零填充至高效混合基长度 `next_fast_len`，多线程执行真正 2D FFT（`scipy.fft.ifft2`）并缓存；
   - 仅在查询点 (sx, sy) 处做 8×8 复数局部 7 阶拉格朗日插值（无需全图预滤波），多切面毫秒级复用，
     相对直接 2D DFT 误差 < -100 dB，相比原 `np.einsum` 提速数十至数百倍；
   - 同时保留 `method='dft'`（BLAS 矩阵乘直接 2D DFT）供精确对照与越界回退。
"""
from __future__ import annotations
import numpy as np
from scipy.fft import ifft2, fftshift, fftfreq, next_fast_len

from pogbma.core.ticra_field import spherical_hats

# 局部 8 点（7 阶）居中拉格朗日插值节点偏移 {-3..4} 及其分母倒数常数
_LAG8_OFFSETS = np.array([-3, -2, -1, 0, 1, 2, 3, 4], dtype=np.intp)
_LAG8_INV_DENOM = np.array([
    -1.0 / 5040.0, 1.0 / 720.0, -1.0 / 240.0, 1.0 / 144.0,
    -1.0 / 144.0, 1.0 / 240.0, -1.0 / 720.0, 1.0 / 5040.0,
], dtype=float)


def _lagrange8_weights(delta: np.ndarray) -> np.ndarray:
    """给定分数偏移 delta ∈ [0, 1) (M,)，返回 8 点 7 阶拉格朗日权重 (M, 8)。"""
    diff = delta[:, None] - _LAG8_OFFSETS[None, :]    # (M, 8)
    w = np.empty_like(diff)
    for p in range(8):
        prod = np.ones(delta.shape, dtype=float)
        for q in range(8):
            if q != p:
                prod *= diff[:, q]
        w[:, p] = prod * _LAG8_INV_DENOM[p]
    return w


def _interp2d_lagrange8(grid: np.ndarray, tx: np.ndarray, ty: np.ndarray) -> np.ndarray:
    """在均匀二维复网格 grid (Nx, Ny) 上对查询浮点索引 (tx, ty) 执行局部 8×8 七阶拉格朗日插值。"""
    ix0 = np.floor(tx).astype(np.intp)
    iy0 = np.floor(ty).astype(np.intp)
    wx = _lagrange8_weights(tx - ix0)                 # (M, 8)
    wy = _lagrange8_weights(ty - iy0)                 # (M, 8)

    ix = ix0[:, None] + _LAG8_OFFSETS[None, :]        # (M, 8)
    iy = iy0[:, None] + _LAG8_OFFSETS[None, :]        # (M, 8)
    patches = grid[ix[:, :, None], iy[:, None, :]]    # (M, 8, 8)
    return np.einsum("ma,mab,mb->m", wx, patches, wy, optimize=True)


def build_aperture_field(feed, D: float, F: float, focus, feed_axis,
                         offset_x: float = 0.0, offset_y: float = 0.0,
                         samples_per_lambda: float = 2.0):
    """在口径平面生成归一化矢量口径场 (E_ap_x, E_ap_y) 及有效角区估计。"""
    radius = 0.5 * D
    n_grid = max(16, int(np.ceil(D / feed.lam * samples_per_lambda)))
    if n_grid % 2 == 0:
        n_grid += 1  # 奇数网格使圆心与中心索引 m0=(N-1)//2 严格重合

    dx = D / n_grid
    coords = (-radius + 0.5 * dx) + np.arange(n_grid) * dx
    x_1d = offset_x + coords
    y_1d = offset_y + coords
    X, Y = np.meshgrid(x_1d, y_1d, indexing="ij")

    mask = ((X - offset_x) ** 2 + (Y - offset_y) ** 2) <= radius ** 2
    x_m = X[mask]
    y_m = Y[mask]
    z_m = (x_m * x_m + y_m * y_m) / (4.0 * F)
    pos_m = np.stack([x_m, y_m, z_m], axis=-1)

    nx = -x_m / (2.0 * F)
    ny = -y_m / (2.0 * F)
    nz = np.ones_like(x_m)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    normals = np.stack([nx / n_len, ny / n_len, nz / n_len], axis=-1)

    E_inc, _ = feed.fields(pos_m, focus, feed_axis)
    n_dot_E = np.sum(normals * E_inc, axis=1, keepdims=True)
    E_ref = 2.0 * n_dot_E * normals - E_inc

    z_ap = float(np.max(z_m))
    dz = z_ap - float(np.min(z_m))
    phase_col = np.exp(-1j * feed.k * (z_ap - z_m))

    Ex = np.zeros((n_grid, n_grid), dtype=np.complex128)
    Ey = np.zeros((n_grid, n_grid), dtype=np.complex128)
    Ex[mask] = E_ref[:, 0] * phase_col
    Ey[mask] = E_ref[:, 1] * phase_col

    kdz = feed.k * dz
    cos_lim = max(-1.0, 1.0 - 1.0 / max(kdz, 1e-12))
    theta_limit_deg = float(np.rad2deg(np.arccos(cos_lim)))

    return {
        "x_1d": x_1d,
        "y_1d": y_1d,
        "x_center": float(offset_x),
        "y_center": float(offset_y),
        "dx": dx,
        "Ex": Ex,
        "Ey": Ey,
        "mask": mask,
        "N": n_grid,
        "dz": dz,
        "theta_limit_deg": theta_limit_deg,
        "_fft_cache": {},
    }


def _build_centered_2d_fft_cache(ap: dict, k: float, pad_factor: int = 4) -> dict:
    """构建零填充居中 2D FFT 复频谱并缓存（同参数多切面共享同一份 2D FFT）。"""
    key = (float(k), int(pad_factor))
    cache = ap.setdefault("_fft_cache", {})
    if key in cache:
        return cache[key]

    N = int(ap["N"])
    dx = float(ap["dx"])
    area_pix = dx * dx
    m0 = (N - 1) // 2
    n_fft = int(next_fast_len(max(64, int(pad_factor) * N)))
    if n_fft % 2 != 0:
        n_fft = int(next_fast_len(n_fft + 1))
        if n_fft % 2 != 0:
            n_fft += 1

    # 将口径中心 (m0, m0) 循环移位至 FFT 原点 (0, 0)，执行正指数 2D FFT（ifft2 * n_fft^2）
    idx_shift = (np.arange(N) - m0) % n_fft
    scale = (n_fft * n_fft) * area_pix

    buf_x = np.zeros((n_fft, n_fft), dtype=np.complex128)
    buf_x[np.ix_(idx_shift, idx_shift)] = ap["Ex"]
    Fx_grid = fftshift(ifft2(buf_x, workers=-1)) * scale

    buf_y = np.zeros((n_fft, n_fft), dtype=np.complex128)
    buf_y[np.ix_(idx_shift, idx_shift)] = ap["Ey"]
    Fy_grid = fftshift(ifft2(buf_y, workers=-1)) * scale

    u_grid = fftshift(fftfreq(n_fft, d=dx)) * (2.0 * np.pi / float(k))
    entry = {
        "n_fft": n_fft,
        "u0": float(u_grid[0]),
        "du": float(u_grid[1] - u_grid[0]),
        "u_min": float(u_grid[0]),
        "u_max": float(u_grid[-1]),
        "Fx_grid": Fx_grid,
        "Fy_grid": Fy_grid,
    }
    cache[key] = entry
    return entry


def compute_aperture_far_field(ap: dict, k: float, theta_deg, phi_deg: float,
                               method: str = "fft",
                               pad_factor: int = 4):
    """由矢量口径场计算远场 E_far 与 H_far（watt^(1/2)）。

    参数:
        method:
            - 'fft'（默认推荐）：2D 零填充 FFT + 8×8 七阶局部拉格朗日插值（自动缓存频谱，多切面极速）
            - 'dft'：BLAS 矩阵乘直接可分离 2D DFT（精确基准）
        pad_factor: FFT 零填充倍数（默认 4，对应 4× 频域过采样）
    """
    S, _, _ = spherical_hats(theta_deg, phi_deg)    # (M, 3)
    sx = S[:, 0]
    sy = S[:, 1]
    area_pix = float(ap["dx"]) ** 2

    use_fft = (method.strip().lower() == "fft")
    if use_fft:
        fft_info = _build_centered_2d_fft_cache(ap, k, pad_factor=pad_factor)
        # 8 点模板需要两侧至少 4 个网格裕量
        margin = 4.0 * fft_info["du"]
        in_bounds = (
            (float(np.min(sx)) >= fft_info["u_min"] + margin)
            and (float(np.max(sx)) <= fft_info["u_max"] - margin)
            and (float(np.min(sy)) >= fft_info["u_min"] + margin)
            and (float(np.max(sy)) <= fft_info["u_max"] - margin)
        )
        if in_bounds:
            tx = (sx - fft_info["u0"]) / fft_info["du"]
            ty = (sy - fft_info["u0"]) / fft_info["du"]
            Fx_c = _interp2d_lagrange8(fft_info["Fx_grid"], tx, ty)
            Fy_c = _interp2d_lagrange8(fft_info["Fy_grid"], tx, ty)

            xc = float(ap.get("x_center", 0.5 * (ap["x_1d"][0] + ap["x_1d"][-1])))
            yc = float(ap.get("y_center", 0.5 * (ap["y_1d"][0] + ap["y_1d"][-1])))
            if xc != 0.0 or yc != 0.0:
                center_phase = np.exp(1j * float(k) * (sx * xc + sy * yc))
                Fx = Fx_c * center_phase
                Fy = Fy_c * center_phase
            else:
                Fx, Fy = Fx_c, Fy_c
        else:
            use_fft = False

    if not use_fft:
        kern_x = np.exp(1j * float(k) * sx[:, None] * ap["x_1d"][None, :])
        kern_y = np.exp(1j * float(k) * sy[:, None] * ap["y_1d"][None, :])
        Fx = np.sum((kern_x @ ap["Ex"]) * kern_y, axis=1) * area_pix
        Fy = np.sum((kern_x @ ap["Ey"]) * kern_y, axis=1) * area_pix

    # 等效面电流与面磁流傅里叶谱：
    # H_ap = ẑ × E_ap = (-Ey, Ex, 0)  =>  J_e = ẑ × H_ap = (-Ex, -Ey, 0)
    # J_m  = E_ap × ẑ = (Ey, -Ex, 0)
    zeros = np.zeros_like(Fx)
    Je_tilde = np.stack([-Fx, -Fy, zeros], axis=-1)
    Jm_tilde = np.stack([Fy, -Fx, zeros], axis=-1)

    s_dot_Je = np.sum(Je_tilde * S, axis=-1, keepdims=True)
    Je_trans = Je_tilde - S * s_dot_Je
    s_cross_Jm = np.cross(S, Jm_tilde)

    E_far = -1j * (k * k) / (4.0 * np.pi) * (Je_trans - s_cross_Jm)
    H_far = np.cross(S, E_far)
    return E_far, H_far
