"""物理绕射理论（Physical Theory of Diffraction, PTD）边缘修正求解器。

严格遵循参考文档《TICRA GRASP Technical Description §4.2.2 Physical theory of diffraction, PTD》
（pp. 376-378, 式 4.119-4.124，基于 [Shore & Yaghjian, 1988] 与 [Johansen, 1996] 的无限半平面增量带模型）：

1. 物理模型：
   总散射场表示为物理光学场与 PTD 边缘条纹流（Fringe Current）辐射场之和（式 4.120）：
       E^scat ≅ E^PO + E^PTD

2. 局部棱边坐标系 (x̂_loc, ŷ_loc, ẑ_loc)（图 4-11）：
   - 半平面占据 x_loc ≥ 0, y_loc = 0，其中 ŷ_loc = n̂ 为受照面外法向，ẑ_loc 为棱边切向；
   - 入射场传播方向单位矢量 r̂_0 默认由局部坡印廷矢量计算（式 4.115, 4.124）：
         P = (1/2) Re(E^inc × H^inc*),   r̂_0 = P / |P|
     在局部棱边球坐标 (θ_0, φ_0) 下表示为（图 4-11）：
         r̂_0 = -(sinθ_0 cosφ_0 x̂_loc + sinθ_0 sinφ_0 ŷ_loc + cosθ_0 ẑ_loc)
   - 远场观测方向单位矢量 r̂ 在局部棱边球坐标 (θ, φ) 下表示为：
         r̂   =  (sinθ cosφ x̂_loc + sinθ sinφ ŷ_loc + cosθ ẑ_loc)

3. 增量长度绕射场分解为 TM 与 TE 分量（式 4.121-4.123）并在 TICRA 归一化场单位 (watt^(1/2)) 下求远场：
   定义过渡角参数 α（式 4.123）：
       sin(α / 2) = sqrt( [1 - sinθ cosφ sinθ_0 + cosθ_0 cosθ] / [2 sin²θ_0] )
   结合远场定义 E_far = lim_{r→∞} E(r) k r exp(jkr)（式 4.103），每个边缘微元 dz' 对远场的贡献为：
       dE_far^TM = (k dz' / 4π) exp(j k r'·r̂) E_z^inc
                   · (sinθ / sin²θ_0) · [2 sin(φ_0/2) / (|cos(φ_0/2)| + sin(α/2))] θ̂_loc
       dE_far^TE = (k dz' / 4π) exp(j k r'·r̂) (ζ H_z^inc)
                   · [SIGN(π - φ_0) / (sinθ_0 sin(α/2) (|cos(φ_0/2)| + sin(α/2)))]
                   · { [cosφ cosθ + cotθ_0 sinθ (1 + 2|cos(φ_0/2)| sin(α/2))] θ̂_loc - sinφ φ̂_loc }
   （注：在 TICRA §4.1 归一化单位制下，自由空间波阻抗 ζ 已归一化入 H^inc，故 ζ → 1）。
"""
import numpy as np
from ticra_field import neumaier_sum, spherical_hats
from mesh_parabolic import generate_rim_quadrature


def prepare_ptd_edge_data(F: float, D: float, n_edge: int, feed, focus, feed_axis,
                          offset_x: float = 0.0, offset_y: float = 0.0,
                          ray_mode: str = 'poynting'):
    """预计算反射面外缘 PTD 采样点处的入射场、坡印廷传播方向及局部入射角 (θ_0, φ_0)。

    参数:
        F, D: 抛物面焦距与口径直径 (m)
        n_edge: 边缘离散点数（若 ≤0 则按 GRASP §4.2.1.3.1 式 4.112 自动设定）
        feed: ComplexGaussianFeed 馈源实例
        focus, feed_axis: 馈源焦点位置与波束指向轴
        offset_x, offset_y: 口径中心偏置 (m)
        ray_mode:
            - 'poynting'（GRASP 式 4.124 默认）：由局部入射场坡印廷矢量 P = 0.5 Re(E×H*) 定 r̂_0
            - 'geometric'：由源焦点指向边缘点的几何射线向量定 r̂_0
    """
    if n_edge <= 0:
        # GRASP §4.2.1.3.1 p.372 式 (4.112): po2 > 2π D / λ
        n_edge = max(64, int(np.ceil(2.2 * np.pi * D / feed.lam / 8.0)) * 8)

    rim = generate_rim_quadrature(F, D, n_edge, offset_x=offset_x, offset_y=offset_y)
    rim_pos = rim['rim_pos']
    x_loc = rim['x_loc']
    y_loc = rim['y_loc']
    z_loc = rim['z_loc']
    dz_prime = rim['dz_prime']

    E_inc, H_inc = feed.fields(rim_pos, focus, feed_axis)

    if ray_mode.strip().lower() == 'geometric':
        d_vec = rim_pos - np.asarray(focus, dtype=float)[None, :]
        r0_hat = d_vec / np.linalg.norm(d_vec, axis=-1, keepdims=True)
    else:
        # GRASP 式 (4.115) & (4.124): P = (1/2) Re(E^inc × H^inc*), r̂_0 = P / |P|
        P_inc = 0.5 * np.real(np.cross(E_inc, np.conj(H_inc)))
        p_norm = np.linalg.norm(P_inc, axis=-1, keepdims=True)
        r0_hat = P_inc / np.maximum(p_norm, 1e-30)

    # 图 4-11: r̂_0 = -(sinθ_0 cosφ_0 x̂_loc + sinθ_0 sinφ_0 ŷ_loc + cosθ_0 ẑ_loc)
    s0 = -r0_hat
    s0x = np.sum(s0 * x_loc, axis=-1)
    s0y = np.sum(s0 * y_loc, axis=-1)
    s0z = np.sum(s0 * z_loc, axis=-1)

    cos_th0 = np.clip(s0z, -1.0, 1.0)
    sin_th0 = np.sqrt(np.maximum(1.0 - cos_th0 * cos_th0, 1e-24))
    phi0 = np.mod(np.arctan2(s0y, s0x), 2.0 * np.pi)

    # 仅保留受照边缘段 (0 < φ_0 < π，即 r̂_0 · ŷ_loc < 0)
    illuminated = (s0y > 0.0)

    # 入射场沿局部棱边切向 ẑ_loc 的分量 E_z^inc 与 ζ H_z^inc（归一化单位下 ζ=1）
    Ez_inc = np.sum(E_inc * z_loc, axis=-1)
    Hz_inc = np.sum(H_inc * z_loc, axis=-1)

    return {
        'rim_pos': rim_pos,
        'x_loc': x_loc,
        'y_loc': y_loc,
        'z_loc': z_loc,
        'dz_prime': dz_prime,
        'k': float(feed.k),
        'Ez_inc': Ez_inc,
        'Hz_inc': Hz_inc,
        'cos_th0': cos_th0,
        'sin_th0': sin_th0,
        'phi0': phi0,
        'illuminated': illuminated,
        'n_edge': rim['n_edge'],
    }


def compute_ptd_far_field(ptd_data: dict, theta_deg, phi_deg: float,
                          use_neumaier: bool = True):
    """按 GRASP §4.2.2 式 (4.121)-(4.123) 计算反射面边缘 PTD 远场修正 E_ptd, H_ptd (watt^(1/2))。"""
    k = ptd_data['k']
    rim_pos = ptd_data['rim_pos']
    x_loc = ptd_data['x_loc']
    y_loc = ptd_data['y_loc']
    z_loc = ptd_data['z_loc']
    dz_prime = ptd_data['dz_prime']
    Ez_inc = ptd_data['Ez_inc']
    Hz_inc = ptd_data['Hz_inc']
    cos_th0 = ptd_data['cos_th0']
    sin_th0 = ptd_data['sin_th0']
    phi0 = ptd_data['phi0']
    illuminated = ptd_data['illuminated']

    r_hat, _, _ = spherical_hats(theta_deg, phi_deg)    # (N_obs, 3)

    # 观测方向在局部棱边系下的方向余弦 (N_obs, N_edge)
    rx = r_hat @ x_loc.T
    ry = r_hat @ y_loc.T
    rz = r_hat @ z_loc.T

    cos_th = np.clip(rz, -1.0, 1.0)
    sin_th = np.sqrt(np.maximum(1.0 - cos_th * cos_th, 1e-24))
    phi = np.mod(np.arctan2(ry, rx), 2.0 * np.pi)
    cos_phi = rx / sin_th
    sin_phi = ry / sin_th

    # 局部球坐标单位矢量 θ̂_loc, φ̂_loc 在全局坐标系下的表示 (N_obs, N_edge, 3)
    th_loc = ((cos_th * cos_phi)[..., None] * x_loc[None, :, :]
              + (cos_th * sin_phi)[..., None] * y_loc[None, :, :]
              - sin_th[..., None] * z_loc[None, :])
    ph_loc = ((-sin_phi)[..., None] * x_loc[None, :, :]
              + cos_phi[..., None] * y_loc[None, :, :])

    # 式 (4.123): 过渡角参数 sin(α/2)
    sin_th0_row = sin_th0[None, :]
    cos_th0_row = cos_th0[None, :]
    num_alpha = np.maximum(
        1.0 - sin_th * cos_phi * sin_th0_row + cos_th0_row * cos_th, 0.0
    )
    sin_a2 = np.sqrt(num_alpha / (2.0 * sin_th0_row * sin_th0_row))
    sin_a2_safe = np.maximum(sin_a2, 1e-15)

    abs_cos_p0_2 = np.abs(np.cos(0.5 * phi0))[None, :]
    sin_p0_2 = np.sin(0.5 * phi0)[None, :]
    denom_sum = np.maximum(abs_cos_p0_2 + sin_a2, 1e-15)
    # SIGN(π - φ_0): 当 0 ≤ φ_0 ≤ π 时为 +1，否则为 -1
    sign_p0 = np.where(np.pi - phi0 >= 0.0, 1.0, -1.0)[None, :]

    # 式 (4.121): TM 增量绕射系数
    coeff_tm = (sin_th / (sin_th0_row * sin_th0_row)) * (2.0 * sin_p0_2 / denom_sum)

    # 式 (4.122): TE 增量绕射系数
    cot_th0 = cos_th0_row / sin_th0_row
    pref_te = (1.0 / sin_th0_row) * (sign_p0 / (sin_a2_safe * denom_sum))
    te_th = cos_phi * cos_th + cot_th0 * sin_th * (1.0 + 2.0 * abs_cos_p0_2 * sin_a2)
    te_ph = -sin_phi

    # 远场相位因子 exp(j k r'·r̂) 与无量纲弧长因子 k dz' / (4π)
    phase = np.exp(1j * k * (r_hat @ rim_pos.T))
    mask_lit = illuminated.astype(float)[None, :]
    weight = (k * dz_prime[None, :] / (4.0 * np.pi)) * mask_lit * phase

    dE_th = weight * (Ez_inc[None, :] * coeff_tm + Hz_inc[None, :] * pref_te * te_th)
    dE_ph = weight * (Hz_inc[None, :] * pref_te * te_ph)

    integrand = dE_th[..., None] * th_loc + dE_ph[..., None] * ph_loc   # (N_obs, N_edge, 3)
    if use_neumaier:
        # 沿边缘点维度 (axis=1) 执行 Neumaier 补偿求和
        E_ptd = neumaier_sum(integrand, axis=1)
    else:
        E_ptd = np.sum(integrand, axis=1)

    H_ptd = np.cross(r_hat, E_ptd)
    return E_ptd, H_ptd


def verify_ptd_physics():
    """验证 GRASP 式 (4.121)-(4.123) 与半平面 PO 边缘项叠加严格等于 Sommerfeld 精确绕射解。"""
    phi0 = np.deg2rad(60.0)
    test_angles = np.deg2rad([30.0, 119.5, 120.5, 239.5, 240.5, 300.0])
    sin_a2 = np.sin(0.5 * test_angles)
    c0 = np.cos(0.5 * phi0)
    s0 = np.sin(0.5 * phi0)

    # 1. TM (软边界): PO 半平面端点积分项 + GRASP 式 (4.121) PTD 项 vs Sommerfeld 精确解
    dE_po_tm = -2.0 * np.sin(phi0) / (np.cos(phi0) + np.cos(test_angles))
    dE_ptd_tm = 2.0 * s0 / (np.abs(c0) + sin_a2)
    dE_exact_tm = -s0 * (1.0 / (c0 - sin_a2) - 1.0 / (c0 + sin_a2))
    err_tm = float(np.max(np.abs((dE_po_tm + dE_ptd_tm) - dE_exact_tm) / np.abs(dE_exact_tm)))

    # 2. TE (硬边界): PO 半平面端点积分项 + GRASP 式 (4.122) PTD 项 vs Sommerfeld 精确解
    dE_po_te = -2.0 * np.sin(test_angles) / (np.cos(phi0) + np.cos(test_angles))
    dE_ptd_te = -np.sin(test_angles) / (sin_a2 * (np.abs(c0) + sin_a2))
    dE_exact_te = -np.cos(0.5 * test_angles) * (1.0 / (c0 - sin_a2) + 1.0 / (c0 + sin_a2))
    err_te = float(np.max(np.abs((dE_po_te + dE_ptd_te) - dE_exact_te) / np.abs(dE_exact_te)))

    # 3. 阴影边界 (ISB: φ = π + φ0 = 240°) 与反射边界 (RSB: φ = π - φ0 = 120°) 处 PTD 系数有限性检查
    phi_bounds = np.deg2rad([120.0, 240.0])
    sin_a2_b = np.sin(0.5 * phi_bounds)
    ptd_tm_b = 2.0 * s0 / (np.abs(c0) + sin_a2_b)
    ptd_te_b = -np.sin(phi_bounds) / (sin_a2_b * (np.abs(c0) + sin_a2_b))
    finite_ok = bool(np.all(np.isfinite(ptd_tm_b)) and np.all(np.isfinite(ptd_te_b)))

    print(f"[自检] PTD+PO 还原 Sommerfeld 半平面精确解相对误差: TM={err_tm:.2e}, TE={err_te:.2e} "
          f"(ISB/RSB 无奇异={finite_ok})")
    return err_tm, err_te, finite_ok