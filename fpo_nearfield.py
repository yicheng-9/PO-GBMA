"""
fpo_nearfield.py
================
近场物理光学（PO）与近场快速物理光学（Near-Field FPO）求解器（TICRA 归一化单位 watt^(1/2)）。

原理（Boag & Letrou 近场相位剥离 + Chebyshev 重心插值）：
1. 在近场观察点 r 处，PO 辐射积分（Chou 1997 式 9-10，TICRA 归一化单位）为：
       E^s(r) = (-j k / 4π) ∫_S [J_s - (J_s · R̂) R̂] · exp(-j k R) / R dS'
       H^s(r) = (-j k / 4π) ∫_S (R̂ × J_s) · exp(-j k R) / R dS'
   其中 R = |r - r'|，R̂ = (r - r') / R，J_s = 2 (n̂ × H_inc)。
   当 r -> ∞ 时，乘以 k r exp(j k r) 即严格退化为远场 `fpo_solver.py`。
2. 对第 m 个子域 Ω_m（质心 r_m，最大半径 R_sub,m），剥离中心球面波因子 exp(-j k R_m) / R_m
   （R_m = |r - r_m|）后，剩余包络
       Ẽ_m(r) = ∑_{i∈Ω_m} [J_i w_i - (J_i w_i · R̂_i) R̂_i] · (R_m / R_i) · exp(-j k (R_i - R_m))
   满足 |R_i - R_m| ≤ R_sub,m，因此在观察切面（如 z = z_c 平面）上是慢变带限函数，
   可通过一维或二维可分离 Chebyshev 重心拉格朗日插值高效重建。
"""
from __future__ import annotations
import numpy as np
from ticra_field import neumaier_sum
from fpo_solver import _chebyshev_barycentric_matrix


def _subdomain_nf_envelope(sub: dict, obs_pts: np.ndarray, k: float,
                           return_H: bool = True):
    """计算单个子域在观察点 obs_pts (K, 3) 处剥离中心球面波 exp(-jkR_m)/R_m 后的近场包络。"""
    dr = sub['dr']                                        # (M_c, 3)
    pos_c = sub['r_m'][None, :] + dr                      # (M_c, 3)
    Js_w = sub['Js_w']                                    # (M_c, 3)
    normals = sub['normals']                              # (M_c, 3)

    R_vec = obs_pts[:, None, :] - pos_c[None, :, :]       # (K, M_c, 3)
    R_i = np.linalg.norm(R_vec, axis=-1)                  # (K, M_c)
    R_hat = R_vec / np.maximum(R_i[..., None], 1e-15)

    R_m_vec = obs_pts - sub['r_m'][None, :]               # (K, 3)
    R_m = np.linalg.norm(R_m_vec, axis=-1)                # (K,)

    # 剥离中心相位 exp(-jkR_m) 与幅度 1/R_m
    rel_phase = np.exp(-1j * k * (R_i - R_m[:, None])) * (R_m[:, None] / np.maximum(R_i, 1e-15))
    # 局部遮挡检查：仅保留前向照射面 (R̂ · n̂ > 0)
    dots = np.einsum('kmi,mi->km', R_hat, normals)
    if not np.all(dots > 0.0):
        rel_phase = np.where(dots > 0.0, rel_phase, 0.0)

    j_dot_r = np.einsum('mi,kmi->km', Js_w, R_hat)
    J_perp = Js_w[None, :, :] - j_dot_r[..., None] * R_hat
    E_env = np.einsum('km,kmi->ki', rel_phase, J_perp)    # (K, 3)

    if not return_H:
        return E_env, None

    R_cross_J = np.cross(R_hat, Js_w[None, :, :])
    H_env = np.einsum('km,kmi->ki', rel_phase, R_cross_J) # (K, 3)
    return E_env, H_env


def compute_po_near_field(positions: np.ndarray, normals: np.ndarray,
                          weights: np.ndarray, H_inc: np.ndarray,
                          k: float, obs_points: np.ndarray,
                          chunk_size: int = 64, return_H: bool = True,
                          use_neumaier: bool = True):
    """直接近场 PO 积分基准（逐块向量化计算，避免大矩阵内存溢出）。"""
    obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
    Js_w = 2.0 * np.cross(normals, H_inc) * weights[:, None]
    N = obs.shape[0]
    E_out = np.zeros((N, 3), dtype=np.complex128)
    H_out = np.zeros((N, 3), dtype=np.complex128) if return_H else None
    pref = -1j * float(k) / (4.0 * np.pi)

    for i0 in range(0, N, chunk_size):
        i1 = min(i0 + chunk_size, N)
        ob = obs[i0:i1]                                   # (B, 3)
        R_vec = ob[:, None, :] - positions[None, :, :]    # (B, M, 3)
        R = np.linalg.norm(R_vec, axis=-1)                # (B, M)
        R_hat = R_vec / np.maximum(R[..., None], 1e-15)
        fac = np.exp(-1j * k * R) / np.maximum(R, 1e-15)  # (B, M)

        dots = np.einsum('bmi,mi->bm', R_hat, normals)
        if not np.all(dots > 0.0):
            fac = np.where(dots > 0.0, fac, 0.0)

        j_dot_r = np.einsum('mi,bmi->bm', Js_w, R_hat)
        integrand_E = (Js_w[None, :, :] - j_dot_r[..., None] * R_hat) * fac[..., None]
        E_out[i0:i1] = pref * (neumaier_sum(integrand_E, axis=1) if use_neumaier
                               else np.sum(integrand_E, axis=1))
        if return_H:
            integrand_H = np.cross(R_hat, Js_w[None, :, :]) * fac[..., None]
            H_out[i0:i1] = pref * (neumaier_sum(integrand_H, axis=1) if use_neumaier
                                   else np.sum(integrand_H, axis=1))

    return (E_out, H_out) if return_H else (E_out, None)


def compute_fpo_near_field_cut(fpo_data: dict, obs_points: np.ndarray,
                               scan_coord: np.ndarray | None = None,
                               oversample: float = 2.5, min_nodes: int = 12,
                               n_nodes: int | None = None,
                               return_H: bool = True,
                               use_neumaier: bool = True):
    """一维近场切面 FPO（适用于 z = z_c 平面上沿 x 或 y 等单轴扫描的观察点列）。

    参数:
        fpo_data: 由 `fpo_solver.build_fpo_subdomains` 构建的子域字典
        obs_points: (N, 3) 单调一维观察点序列（如 x 扫描，y, z 固定或随参数平滑变化）
        scan_coord: (N,) 用于参数化切面的单调标量坐标；若为 None，自动取变化最大坐标轴
        oversample: 基于子域电张角的 Chebyshev 过采样倍数
        min_nodes: 最少粗节点数
        n_nodes: 若显式指定正整数，则直接使用该 Chebyshev 节点数
    """
    k = fpo_data['k']
    subs = fpo_data['subdomains']
    max_r = fpo_data['max_radius']
    obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
    N = obs.shape[0]

    if scan_coord is None:
        spans = np.ptp(obs, axis=0)
        axis = int(np.argmax(spans))
        t_fine = obs[:, axis]
    else:
        t_fine = np.asarray(scan_coord, dtype=float)

    t_min, t_max = float(np.min(t_fine)), float(np.max(t_fine))
    if N <= 1 or abs(t_max - t_min) < 1e-14:
        E_out, H_out = compute_po_near_field(
            np.concatenate([s['r_m'][None, :] + s['dr'] for s in subs], axis=0),
            np.concatenate([s['normals'] for s in subs], axis=0),
            np.ones(sum(len(s['dr']) for s in subs)),
            np.zeros((1, 3)), k, obs, return_H=return_H, use_neumaier=use_neumaier,
        )
        return E_out, H_out, 1

    # 按子域视角张角与电半径估算所需 Chebyshev 节点数
    if n_nodes is None:
        r_mid = 0.5 * (obs[0] + obs[-1])
        dist_typ = max(float(np.linalg.norm(r_mid - subs[len(subs)//2]['r_m'])), max_r)
        delta_ang = min(2.0, (t_max - t_min) / dist_typ)
        n_nyquist = (k * max_r / np.pi) * delta_ang
        K = max(int(min_nodes), int(np.ceil(oversample * n_nyquist)) + 8)
        K = min(K, N)
    else:
        K = min(int(n_nodes), N)

    t_coarse, W_interp = _chebyshev_barycentric_matrix(t_fine, t_min, t_max, K)
    # 按一维参数将三个空间坐标线性/精确采样到粗节点（对直线切面完全精确）
    order = np.argsort(t_fine)
    t_sorted = t_fine[order]
    obs_sorted = obs[order]
    obs_coarse = np.column_stack([
        np.interp(t_coarse, t_sorted, obs_sorted[:, c]) for c in range(3)
    ])                                                    # (K, 3)

    M_sub = len(subs)
    stack_E = np.empty((M_sub, N, 3), dtype=np.complex128) if use_neumaier else None
    stack_H = np.empty((M_sub, N, 3), dtype=np.complex128) if (use_neumaier and return_H) else None
    E_acc = np.zeros((N, 3), dtype=np.complex128) if not use_neumaier else None
    H_acc = np.zeros((N, 3), dtype=np.complex128) if (not use_neumaier and return_H) else None

    for m, sub in enumerate(subs):
        E_env_c, H_env_c = _subdomain_nf_envelope(sub, obs_coarse, k, return_H=return_H)
        E_env_f = W_interp @ E_env_c
        R_m = np.linalg.norm(obs - sub['r_m'][None, :], axis=-1)
        sph_c = (np.exp(-1j * k * R_m) / np.maximum(R_m, 1e-15))[:, None]

        if use_neumaier:
            stack_E[m] = E_env_f * sph_c
            if return_H:
                stack_H[m] = (W_interp @ H_env_c) * sph_c
        else:
            E_acc += E_env_f * sph_c
            if return_H:
                H_acc += (W_interp @ H_env_c) * sph_c

    pref = -1j * k / (4.0 * np.pi)
    E_tot = pref * (neumaier_sum(stack_E, axis=0) if use_neumaier else E_acc)
    H_tot = (pref * (neumaier_sum(stack_H, axis=0) if use_neumaier else H_acc)) if return_H else None
    return E_tot, H_tot, K


def compute_fpo_near_field_2d(fpo_data: dict, x_grid: np.ndarray, y_grid: np.ndarray,
                              z_val: float, nx_cheb: int = 24, ny_cheb: int = 24,
                              return_H: bool = True, use_neumaier: bool = True):
    """二维 z = z_val 平面近场 FPO（可分离二维 Chebyshev 插值，适合绘制近场二维分布及双反射面预研）。

    返回:
        E_grid: (Nx, Ny, 3), H_grid: (Nx, Ny, 3) 或 None, (Kx, Ky)
    """
    k = fpo_data['k']
    subs = fpo_data['subdomains']
    xg = np.asarray(x_grid, dtype=float)
    yg = np.asarray(y_grid, dtype=float)
    Nx, Ny = xg.size, yg.size
    Kx, Ky = min(int(nx_cheb), Nx), min(int(ny_cheb), Ny)

    xc, Wx = _chebyshev_barycentric_matrix(xg, float(xg.min()), float(xg.max()), Kx)
    yc, Wy = _chebyshev_barycentric_matrix(yg, float(yg.min()), float(yg.max()), Ky)
    Xc, Yc = np.meshgrid(xc, yc, indexing='ij')
    obs_coarse = np.stack([Xc.ravel(), Yc.ravel(), np.full(Kx * Ky, float(z_val))], axis=-1)

    Xf, Yf = np.meshgrid(xg, yg, indexing='ij')
    obs_fine = np.stack([Xf.ravel(), Yf.ravel(), np.full(Nx * Ny, float(z_val))], axis=-1)

    M_sub = len(subs)
    stack_E = np.empty((M_sub, Nx, Ny, 3), dtype=np.complex128) if use_neumaier else None
    stack_H = np.empty((M_sub, Nx, Ny, 3), dtype=np.complex128) if (use_neumaier and return_H) else None
    E_acc = np.zeros((Nx, Ny, 3), dtype=np.complex128) if not use_neumaier else None
    H_acc = np.zeros((Nx, Ny, 3), dtype=np.complex128) if (not use_neumaier and return_H) else None

    for m, sub in enumerate(subs):
        E_env_c, H_env_c = _subdomain_nf_envelope(sub, obs_coarse, k, return_H=return_H)
        E_c_2d = E_env_c.reshape(Kx, Ky, 3)
        E_f_2d = np.einsum('ix,jy,xyc->ijc', Wx, Wy, E_c_2d, optimize=True)

        R_m = np.linalg.norm(obs_fine - sub['r_m'][None, :], axis=-1).reshape(Nx, Ny)
        sph_c = (np.exp(-1j * k * R_m) / np.maximum(R_m, 1e-15))[..., None]
        if use_neumaier:
            stack_E[m] = E_f_2d * sph_c
            if return_H:
                H_c_2d = H_env_c.reshape(Kx, Ky, 3)
                stack_H[m] = np.einsum('ix,jy,xyc->ijc', Wx, Wy, H_c_2d, optimize=True) * sph_c
        else:
            E_acc += E_f_2d * sph_c
            if return_H:
                H_c_2d = H_env_c.reshape(Kx, Ky, 3)
                H_acc += np.einsum('ix,jy,xyc->ijc', Wx, Wy, H_c_2d, optimize=True) * sph_c

    pref = -1j * k / (4.0 * np.pi)
    E_tot = pref * (neumaier_sum(stack_E, axis=0) if use_neumaier else E_acc)
    H_tot = (pref * (neumaier_sum(stack_H, axis=0) if use_neumaier else H_acc)) if return_H else None
    return E_tot, H_tot, (Kx, Ky)