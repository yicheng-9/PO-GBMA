"""物理绕射理论（Physical Theory of Diffraction, PTD）边缘修正求解器（GRASP §4.2.2）。"""
from __future__ import annotations
import numpy as np
from pogbma.core.ticra_field import neumaier_sum, spherical_hats
from pogbma.mesh.quadrature import generate_rim_quadrature


def prepare_ptd_edge_data(F: float, D: float, n_edge: int, feed, focus, feed_axis,
                          offset_x: float = 0.0, offset_y: float = 0.0,
                          ray_mode: str = "poynting"):
    """预计算反射面外缘 PTD 采样点处的入射场、坡印廷传播方向及局部入射角 (θ_0, φ_0)。"""
    if n_edge <= 0:
        n_edge = max(64, int(np.ceil(2.2 * np.pi * D / feed.lam / 8.0)) * 8)

    rim = generate_rim_quadrature(F, D, n_edge, offset_x=offset_x, offset_y=offset_y)
    rim_pos = rim["rim_pos"]
    x_loc = rim["x_loc"]
    y_loc = rim["y_loc"]
    z_loc = rim["z_loc"]
    dz_prime = rim["dz_prime"]

    E_inc, H_inc = feed.fields(rim_pos, focus, feed_axis)

    if ray_mode.strip().lower() == "geometric":
        d_vec = rim_pos - np.asarray(focus, dtype=float)[None, :]
        r0_hat = d_vec / np.linalg.norm(d_vec, axis=-1, keepdims=True)
    else:
        P_inc = 0.5 * np.real(np.cross(E_inc, np.conj(H_inc)))
        p_norm = np.linalg.norm(P_inc, axis=-1, keepdims=True)
        r0_hat = P_inc / np.maximum(p_norm, 1e-30)

    s0 = -r0_hat
    s0x = np.sum(s0 * x_loc, axis=-1)
    s0y = np.sum(s0 * y_loc, axis=-1)
    s0z = np.sum(s0 * z_loc, axis=-1)

    cos_th0 = np.clip(s0z, -1.0, 1.0)
    sin_th0 = np.sqrt(np.maximum(1.0 - cos_th0 * cos_th0, 1e-24))
    phi0 = np.mod(np.arctan2(s0y, s0x), 2.0 * np.pi)
    illuminated = (s0y > 0.0)

    Ez_inc = np.sum(E_inc * z_loc, axis=-1)
    Hz_inc = np.sum(H_inc * z_loc, axis=-1)

    return {
        "rim_pos": rim_pos,
        "x_loc": x_loc,
        "y_loc": y_loc,
        "z_loc": z_loc,
        "dz_prime": dz_prime,
        "k": float(feed.k),
        "Ez_inc": Ez_inc,
        "Hz_inc": Hz_inc,
        "cos_th0": cos_th0,
        "sin_th0": sin_th0,
        "phi0": phi0,
        "illuminated": illuminated,
        "n_edge": rim["n_edge"],
    }


def compute_ptd_far_field(ptd_data: dict, theta_deg, phi_deg: float,
                          use_neumaier: bool = True):
    """按 GRASP §4.2.2 式 (4.121)-(4.123) 计算反射面边缘 PTD 远场修正 E_ptd, H_ptd (watt^(1/2))。"""
    k = ptd_data["k"]
    rim_pos = ptd_data["rim_pos"]
    x_loc = ptd_data["x_loc"]
    y_loc = ptd_data["y_loc"]
    z_loc = ptd_data["z_loc"]
    dz_prime = ptd_data["dz_prime"]
    Ez_inc = ptd_data["Ez_inc"]
    Hz_inc = ptd_data["Hz_inc"]
    cos_th0 = ptd_data["cos_th0"]
    sin_th0 = ptd_data["sin_th0"]
    phi0 = ptd_data["phi0"]
    illuminated = ptd_data["illuminated"]

    r_hat, _, _ = spherical_hats(theta_deg, phi_deg)

    rx = r_hat @ x_loc.T
    ry = r_hat @ y_loc.T
    rz = r_hat @ z_loc.T

    cos_th = np.clip(rz, -1.0, 1.0)
    sin_th = np.sqrt(np.maximum(1.0 - cos_th * cos_th, 1e-24))
    cos_phi = rx / sin_th
    sin_phi = ry / sin_th

    th_loc = ((cos_th * cos_phi)[..., None] * x_loc[None, :, :]
              + (cos_th * sin_phi)[..., None] * y_loc[None, :, :]
              - sin_th[..., None] * z_loc[None, :])
    ph_loc = ((-sin_phi)[..., None] * x_loc[None, :, :]
              + cos_phi[..., None] * y_loc[None, :, :])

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
    sign_p0 = np.where(np.pi - phi0 >= 0.0, 1.0, -1.0)[None, :]

    coeff_tm = (sin_th / (sin_th0_row * sin_th0_row)) * (2.0 * sin_p0_2 / denom_sum)

    cot_th0 = cos_th0_row / sin_th0_row
    pref_te = (1.0 / sin_th0_row) * (sign_p0 / (sin_a2_safe * denom_sum))
    te_th = cos_phi * cos_th + cot_th0 * sin_th * (1.0 + 2.0 * abs_cos_p0_2 * sin_a2)
    te_ph = -sin_phi

    phase = np.exp(1j * k * (r_hat @ rim_pos.T))
    mask_lit = illuminated.astype(float)[None, :]
    weight = (k * dz_prime[None, :] / (4.0 * np.pi)) * mask_lit * phase

    dE_th = weight * (Ez_inc[None, :] * coeff_tm + Hz_inc[None, :] * pref_te * te_th)
    dE_ph = weight * (Hz_inc[None, :] * pref_te * te_ph)

    integrand = dE_th[..., None] * th_loc + dE_ph[..., None] * ph_loc
    if use_neumaier:
        E_ptd = neumaier_sum(integrand, axis=1)
    else:
        E_ptd = np.sum(integrand, axis=1)

    H_ptd = np.cross(r_hat, E_ptd)
    return E_ptd, H_ptd


def verify_ptd_physics(verbose: bool = True):
    """验证 GRASP 式 (4.121)-(4.123) 与半平面 PO 边缘项叠加严格等于 Sommerfeld 精确绕射解。"""
    phi0 = np.deg2rad(60.0)
    test_angles = np.deg2rad([30.0, 119.5, 120.5, 239.5, 240.5, 300.0])
    sin_a2 = np.sin(0.5 * test_angles)
    c0 = np.cos(0.5 * phi0)
    s0 = np.sin(0.5 * phi0)

    dE_po_tm = -2.0 * np.sin(phi0) / (np.cos(phi0) + np.cos(test_angles))
    dE_ptd_tm = 2.0 * s0 / (np.abs(c0) + sin_a2)
    dE_exact_tm = -s0 * (1.0 / (c0 - sin_a2) - 1.0 / (c0 + sin_a2))
    err_tm = float(np.max(np.abs((dE_po_tm + dE_ptd_tm) - dE_exact_tm) / np.abs(dE_exact_tm)))

    dE_po_te = -2.0 * np.sin(test_angles) / (np.cos(phi0) + np.cos(test_angles))
    dE_ptd_te = -np.sin(test_angles) / (sin_a2 * (np.abs(c0) + sin_a2))
    dE_exact_te = -np.cos(0.5 * test_angles) * (1.0 / (c0 - sin_a2) + 1.0 / (c0 + sin_a2))
    err_te = float(np.max(np.abs((dE_po_te + dE_ptd_te) - dE_exact_te) / np.abs(dE_exact_te)))

    phi_bounds = np.deg2rad([120.0, 240.0])
    sin_a2_b = np.sin(0.5 * phi_bounds)
    ptd_tm_b = 2.0 * s0 / (np.abs(c0) + sin_a2_b)
    ptd_te_b = -np.sin(phi_bounds) / (sin_a2_b * (np.abs(c0) + sin_a2_b))
    finite_ok = bool(np.all(np.isfinite(ptd_tm_b)) and np.all(np.isfinite(ptd_te_b)))

    if verbose:
        print(f"[自检] PTD+PO 还原 Sommerfeld 半平面精确解相对误差: TM={err_tm:.2e}, TE={err_te:.2e} "
              f"(ISB/RSB 无奇异={finite_ok})")
    return err_tm, err_te, finite_ok
