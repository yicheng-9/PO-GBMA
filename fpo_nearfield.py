"""
fpo_nearfield.py
================
近场物理光学（PO）与近场快速物理光学（Near-Field FPO）求解器（TICRA 归一化单位 watt^(1/2)）。

遵循 TICRA GRASP Technical Description §4.2.1.2 式 (4.99)-(4.100) 与 §4.2.1.4 式 (4.115)-(4.118)：
1. 完整近场矢量积分核（含 1/(jkR) 项，TICRA 归一化单位 ζ → 1）：
       E^s(r) = (k^2 / 4π) ∫_S [ J (-j/(kR) - 1/(kR)^2 + j/(kR)^3)
                               + (J·R̂)R̂ (j/(kR) + 3/(kR)^2 - 3j/(kR)^3) ] e^{-jkR} dS'
       H^s(r) = (-jk / 4π) ∫_S (R̂ × J) (1 + 1/(jkR)) e^{-jkR} / R dS'
   其中 R = |r - r'|，R̂ = (r - r') / R，J = 2 (n̂ × H_inc)。
2. 区域分解 + 相位剥离插值：
   - 一维切面 (`compute_fpo_near_field_cut`)：沿单轴 Chebyshev 重心插值；
   - 二维笛卡尔平面 (`compute_fpo_near_field_2d`)：z = z_c 矩形网格可分离插值；
   - 二维极坐标曲面 (`compute_fpo_near_field_polar`)：针对圆形口径主反射面，径向采用第一类
     Chebyshev 重心插值、环向采用周期三角（Fourier）精确插值，消除正方形四角无效点，
     专为双反射面「副面 -> 主面」高速高精度级联设计。
3. 溢出损耗统计 (`compute_spillover`)：按 GRASP 式 (4.115)-(4.118) 统计拦截功率比与 Spillover (dB)。
"""
from __future__ import annotations
import numpy as np
from ticra_field import neumaier_sum
from fpo_solver import _chebyshev_barycentric_matrix


def _periodic_trig_interp_matrix(phi_fine: np.ndarray, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """构建从 [0, 2π) 上 n_nodes 个均匀周期节点到任意方位角 phi_fine 的精确三角插值矩阵。"""
    phi_fine = np.asarray(phi_fine, dtype=float)
    K = int(n_nodes)
    phi_coarse = (2.0 * np.pi / K) * np.arange(K, dtype=float)
    # 实数傅里叶三角插值核: W[n, q] = (1/K) * sum_m exp(j*m*(phi_fine[n] - phi_coarse[q]))
    diff = phi_fine[:, None] - phi_coarse[None, :]        # (N, K)
    if K % 2 == 0:
        half = K // 2
        W = np.ones_like(diff)
        for m in range(1, half):
            W += 2.0 * np.cos(m * diff)
        W += np.cos(half * diff)
        W /= K
    else:
        half = (K - 1) // 2
        W = np.ones_like(diff)
        for m in range(1, half + 1):
            W += 2.0 * np.cos(m * diff)
        W /= K
    return phi_coarse, W


def compute_spillover(E_inc: np.ndarray, H_inc: np.ndarray,
                      normals: np.ndarray, weights: np.ndarray, k: float) -> tuple[float, float]:
    """按 GRASP §4.2.1.4 式 (4.115)-(4.118) 计算拦截相对功率与溢出损耗 Spillover (dB)。

    注：在 TICRA 归一化场单位下，馈源总辐射功率归一化至 4π W，近场坡印廷功率通量密度为
    k^2 * Re(E × H*)（与 feed_csp.verify_feed_physics 的 ∮|E_far|^2 dΩ = 4π 严格一致）。
    """
    poynting = np.real(np.cross(E_inc, np.conj(H_inc)))
    flux_in = -np.sum(poynting * normals, axis=-1)
    P_hit = float(np.sum(weights * flux_in) * (k * k))
    rel_power = P_hit / (4.0 * np.pi)
    spillover_db = float(-10.0 * np.log10(max(rel_power, 1e-30)))
    return rel_power, spillover_db


def _subdomain_nf_envelope(sub: dict, obs_pts: np.ndarray, k: float,
                           return_E: bool = True, return_H: bool = True):
    """计算单个子域在观察点 obs_pts (K, 3) 处剥离中心球面波 exp(-jkR_m)/R_m 后的近场包络。

    返回乘以前置系数 (-j k / 4π) 之前的包络 (E_env, H_env)，已包含 GRASP 式 (4.99)-(4.100) 完整近场项。
    """
    pos_c = sub['r_m'][None, :] + sub['dr']               # (M_c, 3)
    Js_w = sub['Js_w']                                    # (M_c, 3)
    normals = sub['normals']                              # (M_c, 3)

    R_vec = obs_pts[:, None, :] - pos_c[None, :, :]       # (K, M_c, 3)
    R_i = np.linalg.norm(R_vec, axis=-1)                  # (K, M_c)
    inv_R = 1.0 / np.maximum(R_i, 1e-15)
    R_hat = R_vec * inv_R[..., None]

    R_m = np.linalg.norm(obs_pts - sub['r_m'][None, :], axis=-1)  # (K,)
    base = np.exp(-1j * k * (R_i - R_m[:, None])) * (R_m[:, None] * inv_R)

    # 局部前向面遮挡检查 (R̂ · n̂ > 0)
    dots = np.einsum('kmi,mi->km', R_hat, normals)
    if not np.all(dots > 0.0):
        base = np.where(dots > 0.0, base, 0.0)

    tau = 1.0 / (1j * k * np.maximum(R_i, 1e-15))         # 1 / (j k R)

    E_env = None
    if return_E:
        # GRASP 式 (4.99) 相对 (-jk/4π * e^{-jkR}/R):
        # J 系数: 1 + tau + tau^2; (J·R̂)R̂ 系数: -(1 + 3*tau + 3*tau^2)
        tau2 = tau * tau
        c1 = base * (1.0 + tau + tau2)
        c2 = base * (1.0 + 3.0 * tau + 3.0 * tau2)
        j_dot_r = np.einsum('mi,kmi->km', Js_w, R_hat)
        E_env = (c1 @ Js_w) - np.einsum('km,kmi->ki', c2 * j_dot_r, R_hat)

    H_env = None
    if return_H:
        # GRASP 式 (4.100): (R̂ × J) * (1 + 1/(jkR))
        bh = base * (1.0 + tau)
        # 利用 bh * (R_hat × Js_w) 展开为三组矩阵乘，避免 (K, M_c, 3) 叉乘大临时数组
        bh_rx = bh * R_hat[..., 0]
        bh_ry = bh * R_hat[..., 1]
        bh_rz = bh * R_hat[..., 2]
        jx, jy, jz = Js_w[:, 0], Js_w[:, 1], Js_w[:, 2]
        H_env = np.column_stack([
            bh_ry @ jz - bh_rz @ jy,
            bh_rz @ jx - bh_rx @ jz,
            bh_rx @ jy - bh_ry @ jx,
        ])

    return E_env, H_env


def compute_po_near_field(positions: np.ndarray, normals: np.ndarray,
                          weights: np.ndarray, H_inc: np.ndarray,
                          k: float, obs_points: np.ndarray,
                          chunk_size: int = 64, return_E: bool = True,
                          return_H: bool = True, use_neumaier: bool = True):
    """直接近场 PO 积分基准（GRASP §4.2.1.2 式 4.99-4.100，逐块向量化）。"""
    obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
    Js_w = 2.0 * np.cross(normals, H_inc) * weights[:, None]
    N = obs.shape[0]
    E_out = np.zeros((N, 3), dtype=np.complex128) if return_E else None
    H_out = np.zeros((N, 3), dtype=np.complex128) if return_H else None
    pref = -1j * float(k) / (4.0 * np.pi)

    for i0 in range(0, N, chunk_size):
        i1 = min(i0 + chunk_size, N)
        ob = obs[i0:i1]
        R_vec = ob[:, None, :] - positions[None, :, :]
        R = np.linalg.norm(R_vec, axis=-1)
        inv_R = 1.0 / np.maximum(R, 1e-15)
        R_hat = R_vec * inv_R[..., None]
        fac = np.exp(-1j * k * R) * inv_R

        dots = np.einsum('bmi,mi->bm', R_hat, normals)
        if not np.all(dots > 0.0):
            fac = np.where(dots > 0.0, fac, 0.0)

        tau = 1.0 / (1j * k * np.maximum(R, 1e-15))
        if return_E:
            tau2 = tau * tau
            c1 = fac * (1.0 + tau + tau2)
            c2 = fac * (1.0 + 3.0 * tau + 3.0 * tau2)
            j_dot_r = np.einsum('mi,bmi->bm', Js_w, R_hat)
            integrand_E = (c1[..., None] * Js_w[None, :, :]
                           - (c2 * j_dot_r)[..., None] * R_hat)
            E_out[i0:i1] = pref * (neumaier_sum(integrand_E, axis=1) if use_neumaier
                                   else np.sum(integrand_E, axis=1))
        if return_H:
            fh = fac * (1.0 + tau)
            integrand_H = np.cross(R_hat, Js_w[None, :, :]) * fh[..., None]
            H_out[i0:i1] = pref * (neumaier_sum(integrand_H, axis=1) if use_neumaier
                                   else np.sum(integrand_H, axis=1))

    return E_out, H_out


def compute_fpo_near_field_cut(fpo_data: dict, obs_points: np.ndarray,
                               scan_coord: np.ndarray | None = None,
                               oversample: float = 2.5, min_nodes: int = 12,
                               n_nodes: int | None = None,
                               return_E: bool = True, return_H: bool = True,
                               use_neumaier: bool = True):
    """一维近场切面 FPO（适用于 z = z_c 平面上沿单轴扫描的观察点列）。"""
    k = fpo_data['k']
    subs = fpo_data['subdomains']
    max_r = fpo_data['max_radius']
    obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
    N = obs.shape[0]

    if scan_coord is None:
        axis = int(np.argmax(np.ptp(obs, axis=0)))
        t_fine = obs[:, axis]
    else:
        t_fine = np.asarray(scan_coord, dtype=float)

    t_min, t_max = float(np.min(t_fine)), float(np.max(t_fine))
    if n_nodes is None:
        r_mid = 0.5 * (obs[0] + obs[-1])
        dist_typ = max(float(np.linalg.norm(r_mid - subs[len(subs) // 2]['r_m'])), max_r)
        delta_ang = min(2.0, (t_max - t_min) / dist_typ)
        n_nyquist = (k * max_r / np.pi) * delta_ang
        K = max(int(min_nodes), int(np.ceil(oversample * n_nyquist)) + 8)
        K = min(K, N)
    else:
        K = min(int(n_nodes), N)

    t_coarse, W_interp = _chebyshev_barycentric_matrix(t_fine, t_min, t_max, K)
    order = np.argsort(t_fine)
    t_sorted = t_fine[order]
    obs_sorted = obs[order]
    obs_coarse = np.column_stack([
        np.interp(t_coarse, t_sorted, obs_sorted[:, c]) for c in range(3)
    ])

    M_sub = len(subs)
    stack_E = np.empty((M_sub, N, 3), dtype=np.complex128) if (use_neumaier and return_E) else None
    stack_H = np.empty((M_sub, N, 3), dtype=np.complex128) if (use_neumaier and return_H) else None
    E_acc = np.zeros((N, 3), dtype=np.complex128) if (not use_neumaier and return_E) else None
    H_acc = np.zeros((N, 3), dtype=np.complex128) if (not use_neumaier and return_H) else None

    for m, sub in enumerate(subs):
        E_env_c, H_env_c = _subdomain_nf_envelope(sub, obs_coarse, k, return_E=return_E, return_H=return_H)
        R_m = np.linalg.norm(obs - sub['r_m'][None, :], axis=-1)
        sph_c = (np.exp(-1j * k * R_m) / np.maximum(R_m, 1e-15))[:, None]

        if return_E:
            val_E = (W_interp @ E_env_c) * sph_c
            if use_neumaier:
                stack_E[m] = val_E
            else:
                E_acc += val_E
        if return_H:
            val_H = (W_interp @ H_env_c) * sph_c
            if use_neumaier:
                stack_H[m] = val_H
            else:
                H_acc += val_H

    pref = -1j * k / (4.0 * np.pi)
    E_tot = (pref * (neumaier_sum(stack_E, axis=0) if use_neumaier else E_acc)) if return_E else None
    H_tot = (pref * (neumaier_sum(stack_H, axis=0) if use_neumaier else H_acc)) if return_H else None
    return E_tot, H_tot, K


def compute_fpo_near_field_polar(fpo_data: dict, obs_points: np.ndarray,
                                 z_func, a_max: float,
                                 offset_x: float = 0.0, offset_y: float = 0.0,
                                 k_rho: int = 0, k_phi: int = 0,
                                 oversample: float = 1.35,
                                 return_E: bool = False, return_H: bool = True):
    """极坐标 2D 近场 FPO（径向 Chebyshev + 环向周期三角插值，专为圆形口径双反射面级联优化）。

    相比正方形笛卡尔粗网格：
      - 彻底消除外接正方形四角 21.5% 的口径外无效点；
      - 最大半径缩小 sqrt(2) 倍，且环向对轴对称/小偏置场具指数收敛速度。

    参数:
        fpo_data: 源反射面（如副面）的 FPO 子域结构
        obs_points: (M_obs, 3) 目标反射面（如主面）全部采样点坐标
        z_func: 曲面高度函数 z = z_func(x, y)，用于在极坐标粗节点上生成三维曲面坐标
        a_max: 目标口径最大半径 (m)
        k_rho: 径向 Chebyshev 粗节点数
        k_phi: 环向均匀周期粗节点数（建议偶数，如 24 或 32）
    """
    k = fpo_data['k']
    subs = fpo_data['subdomains']
    obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
    N = obs.shape[0]

    dx = obs[:, 0] - float(offset_x)
    dy = obs[:, 1] - float(offset_y)
    rho_fine = np.hypot(dx, dy)
    phi_fine = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)

    # 按子域最大电半径与目标最大张角自适应确定径向/环向粗节点数，防止混叠
    max_r = float(fpo_data['max_radius'])
    r_sub_mean = np.mean([s['r_m'] for s in subs], axis=0)
    z_rim = float(z_func(offset_x + a_max, offset_y))
    dist_rim = max(float(np.hypot(a_max, z_rim - r_sub_mean[2])), 1e-6)
    sin_th_max = min(1.0, float(a_max) / dist_rim)
    kr_eff = int(k_rho) if (k_rho and k_rho > 0) else max(16, int(np.ceil(oversample * (k * max_r / np.pi) * sin_th_max)) + 10)
    # 环向周期函数 exp(j * k * max_r * sin_th_max * cos(phi)) 的带宽为 k * max_r * sin_th_max
    kp_auto = max(24, int(np.ceil(2.0 * (oversample * k * max_r * sin_th_max + 6.0))))
    kp_auto = int(np.ceil(kp_auto / 2.0)) * 2
    kp_eff = int(k_phi) if (k_phi and k_phi > 0) else kp_auto
    k_rho, k_phi = kr_eff, kp_eff

    rho_c, W_rho = _chebyshev_barycentric_matrix(rho_fine, 0.0, float(a_max), k_rho)
    phi_c, W_phi = _periodic_trig_interp_matrix(phi_fine, k_phi)

    Rc, Pc = np.meshgrid(rho_c, phi_c, indexing='ij')     # (k_rho, k_phi)
    Xc = float(offset_x) + Rc * np.cos(Pc)
    Yc = float(offset_y) + Rc * np.sin(Pc)
    Zc = z_func(Xc, Yc)
    obs_coarse = np.stack([Xc.ravel(), Yc.ravel(), Zc.ravel()], axis=-1)   # (k_rho*k_phi, 3)

    E_tot = np.zeros((N, 3), dtype=np.complex128) if return_E else None
    H_tot = np.zeros((N, 3), dtype=np.complex128) if return_H else None

    for sub in subs:
        E_env_c, H_env_c = _subdomain_nf_envelope(
            sub, obs_coarse, k, return_E=return_E, return_H=return_H
        )
        R_m = np.linalg.norm(obs - sub['r_m'][None, :], axis=-1)
        sph_c = (np.exp(-1j * k * R_m) / np.maximum(R_m, 1e-15))[:, None]

        if return_E:
            E_c2 = E_env_c.reshape(k_rho, k_phi, 3)
            # 先沿径向矩阵乘 (N, k_rho) @ (k_rho, k_phi*3)，再沿环向点乘 W_phi (N, k_phi)
            tmp_E = (W_rho @ E_c2.reshape(k_rho, -1)).reshape(N, k_phi, 3)
            E_tot += np.einsum('np,npc->nc', W_phi, tmp_E) * sph_c

        if return_H:
            H_c2 = H_env_c.reshape(k_rho, k_phi, 3)
            tmp_H = (W_rho @ H_c2.reshape(k_rho, -1)).reshape(N, k_phi, 3)
            H_tot += np.einsum('np,npc->nc', W_phi, tmp_H) * sph_c

    pref = -1j * k / (4.0 * np.pi)
    if return_E:
        E_tot *= pref
    if return_H:
        H_tot *= pref
    return E_tot, H_tot, (int(k_rho), int(k_phi))


def compute_fpo_near_field_2d(fpo_data: dict, x_grid: np.ndarray, y_grid: np.ndarray,
                              z_val: float, nx_cheb: int = 24, ny_cheb: int = 24,
                              return_E: bool = True, return_H: bool = True,
                              use_neumaier: bool = True):
    """二维 z = z_val 平面近场 FPO（可分离二维 Chebyshev 插值）。"""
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
    stack_E = np.empty((M_sub, Nx, Ny, 3), dtype=np.complex128) if (use_neumaier and return_E) else None
    stack_H = np.empty((M_sub, Nx, Ny, 3), dtype=np.complex128) if (use_neumaier and return_H) else None
    E_acc = np.zeros((Nx, Ny, 3), dtype=np.complex128) if (not use_neumaier and return_E) else None
    H_acc = np.zeros((Nx, Ny, 3), dtype=np.complex128) if (not use_neumaier and return_H) else None

    for m, sub in enumerate(subs):
        E_env_c, H_env_c = _subdomain_nf_envelope(
            sub, obs_coarse, k, return_E=return_E, return_H=return_H
        )
        R_m = np.linalg.norm(obs_fine - sub['r_m'][None, :], axis=-1).reshape(Nx, Ny)
        sph_c = (np.exp(-1j * k * R_m) / np.maximum(R_m, 1e-15))[..., None]
        if return_E:
            E_f_2d = np.einsum('ix,jy,xyc->ijc', Wx, Wy, E_env_c.reshape(Kx, Ky, 3), optimize=True) * sph_c
            if use_neumaier:
                stack_E[m] = E_f_2d
            else:
                E_acc += E_f_2d
        if return_H:
            H_f_2d = np.einsum('ix,jy,xyc->ijc', Wx, Wy, H_env_c.reshape(Kx, Ky, 3), optimize=True) * sph_c
            if use_neumaier:
                stack_H[m] = H_f_2d
            else:
                H_acc += H_f_2d

    pref = -1j * k / (4.0 * np.pi)
    E_tot = (pref * (neumaier_sum(stack_E, axis=0) if use_neumaier else E_acc)) if return_E else None
    H_tot = (pref * (neumaier_sum(stack_H, axis=0) if use_neumaier else H_acc)) if return_H else None
    return E_tot, H_tot, (Kx, Ky)