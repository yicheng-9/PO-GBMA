"""矢量惠更斯孔径场法（Aperture Field Method，归一化单位 watt^(1/2)）。

原理：
1. 在口径平面网格 (x, y) 上求反射面交点 r_s = (x, y, (x²+y²)/(4F))，
   用复源点馈源计算 (E_inc, H_inc)，再由 PEC 反射定律：
       E_ref = 2(n̂·E_inc)n̂ - E_inc
   并沿准直反射射线方向 +ẑ 传播光程 (z_ap - z_s) 至口径参考平面 z_ap：
       E_ap(x, y) = E_ref_t · exp(-j k (z_ap - z_s))
   在归一化单位下取惠更斯口径切向关系 H_ap = ẑ × E_ap。
2. 利用 Schelkunoff 等效原理（J_e = ẑ × H_ap, J_m = E_ap × ẑ）与可分离二维 DFT
   计算远场 E_far 与 H_far = ŝ × E_far，满足 |H_far| ≡ |E_far|。
"""
import numpy as np
from ticra_field import spherical_hats


def build_aperture_field(feed, D: float, F: float, focus, feed_axis,
                         offset_x: float = 0.0, offset_y: float = 0.0,
                         samples_per_lambda: float = 2.0):
    """在口径平面生成归一化矢量口径场 (E_ap_x, E_ap_y) 及有效角区估计。"""
    radius = 0.5 * D
    n_grid = max(16, int(np.ceil(D / feed.lam * samples_per_lambda)))
    if n_grid % 2 == 0:
        n_grid += 1  # 奇数网格使圆心与坐标对称

    dx = D / n_grid
    coords = (-radius + 0.5 * dx) + np.arange(n_grid) * dx
    x_1d = offset_x + coords
    y_1d = offset_y + coords
    X, Y = np.meshgrid(x_1d, y_1d, indexing='ij')

    mask = ((X - offset_x) ** 2 + (Y - offset_y) ** 2) <= radius ** 2
    x_m = X[mask]
    y_m = Y[mask]
    z_m = (x_m * x_m + y_m * y_m) / (4.0 * F)
    pos_m = np.stack([x_m, y_m, z_m], axis=-1)

    # 精确抛物面单位法向
    nx = -x_m / (2.0 * F)
    ny = -y_m / (2.0 * F)
    nz = np.ones_like(x_m)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    normals = np.stack([nx / n_len, ny / n_len, nz / n_len], axis=-1)

    E_inc, _ = feed.fields(pos_m, focus, feed_axis)
    # PEC 反射定律：E_ref = 2(n̂·E_inc)n̂ - E_inc
    n_dot_E = np.sum(normals * E_inc, axis=1, keepdims=True)
    E_ref = 2.0 * n_dot_E * normals - E_inc

    # 沿准直射线 (+ẑ) 传播到口径参考面 z_ap = max(z_m)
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
        'x_1d': x_1d,
        'y_1d': y_1d,
        'dx': dx,
        'Ex': Ex,
        'Ey': Ey,
        'mask': mask,
        'N': n_grid,
        'dz': dz,
        'theta_limit_deg': theta_limit_deg,
    }


def compute_aperture_far_field(ap: dict, k: float, theta_deg, phi_deg: float):
    """由矢量口径场通过可分离二维 DFT 计算远场 E_far 与 H_far（watt^(1/2)）。"""
    S, _, _ = spherical_hats(theta_deg, phi_deg)    # (M, 3)
    sx = S[:, 0]
    sy = S[:, 1]
    area_pix = ap['dx'] ** 2

    # 可分离二维 DFT: F(sx, sy) = sum_{i,j} f(x_i, y_j) exp(j k (sx x_i + sy y_j)) dx^2
    kern_x = np.exp(1j * k * sx[:, None] * ap['x_1d'][None, :])   # (M, N)
    kern_y = np.exp(1j * k * ap['y_1d'][:, None] * sy[None, :])   # (N, M)

    # 先沿 x 做矩阵乘，再逐切面点与 y 核做内积
    Fx = np.einsum('mi,ij,jm->m', kern_x, ap['Ex'], kern_y) * area_pix
    Fy = np.einsum('mi,ij,jm->m', kern_x, ap['Ey'], kern_y) * area_pix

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