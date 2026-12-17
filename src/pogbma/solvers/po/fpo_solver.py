"""Boag 快速物理光学（Fast Physical Optics, FPO）求解器（归一化单位 watt^(1/2)）。"""
from __future__ import annotations
import numpy as np
from pogbma.core.ticra_field import neumaier_sum, spherical_hats


def _chebyshev_barycentric_matrix(u_fine, u_min: float, u_max: float, n_nodes: int):
    """构建从 [u_min, u_max] 上 n_nodes 个第一类 Chebyshev 节点到 u_fine 的重心插值矩阵。"""
    u_fine = np.asarray(u_fine, dtype=float)
    if n_nodes <= 1 or abs(u_max - u_min) < 1e-14:
        u_coarse = np.array([0.5 * (u_min + u_max)], dtype=float)
        W = np.ones((u_fine.size, 1), dtype=float)
        return u_coarse, W

    j = np.arange(n_nodes, dtype=float)
    theta_j = (2.0 * j + 1.0) * np.pi / (2.0 * n_nodes)
    t_nodes = np.cos(theta_j)
    w_bary = ((-1.0) ** j) * np.sin(theta_j)

    u_coarse = 0.5 * (u_min + u_max) + 0.5 * (u_max - u_min) * t_nodes
    diff = u_fine[:, None] - u_coarse[None, :]        # (N, K)
    exact = np.abs(diff) < 1e-14

    with np.errstate(divide="ignore", invalid="ignore"):
        numer = w_bary[None, :] / diff
        W = numer / np.sum(numer, axis=1, keepdims=True)

    if np.any(exact):
        rows, cols = np.where(exact)
        W[rows, :] = 0.0
        W[rows, cols] = 1.0
    return u_coarse, W


def build_fpo_subdomains(positions, normals, weights, H_inc, k: float,
                         D: float, offset_x: float = 0.0, offset_y: float = 0.0,
                         n_sub: int = 8):
    """按横向坐标将采样点划分为非空局部子域，并预计算加权表面电流 J_w = 2(n̂×H_inc)w。"""
    Js_w = 2.0 * np.cross(normals, H_inc) * weights[:, None]    # (M, 3)

    x_edges = np.linspace(offset_x - 0.5 * D, offset_x + 0.5 * D, n_sub + 1)
    y_edges = np.linspace(offset_y - 0.5 * D, offset_y + 0.5 * D, n_sub + 1)
    ix = np.clip(np.searchsorted(x_edges, positions[:, 0]) - 1, 0, n_sub - 1)
    iy = np.clip(np.searchsorted(y_edges, positions[:, 1]) - 1, 0, n_sub - 1)
    cell_id = ix * n_sub + iy

    subdomains = []
    max_radius = 0.0
    for cid in np.unique(cell_id):
        idx = np.where(cell_id == cid)[0]
        if idx.size == 0:
            continue
        pos_c = positions[idx]
        w_c = weights[idx]
        r_m = np.sum(pos_c * w_c[:, None], axis=0) / np.sum(w_c)
        dr = pos_c - r_m[None, :]
        rad = float(np.max(np.linalg.norm(dr, axis=1)))
        max_radius = max(max_radius, rad)
        subdomains.append({
            "r_m": r_m,
            "dr": dr,
            "norm_mean": np.mean(normals[idx], axis=0),
            "normals": normals[idx],
            "Js_w": Js_w[idx],
            "radius": rad,
        })

    return {
        "subdomains": subdomains,
        "max_radius": max_radius,
        "k": float(k),
        "n_sub_active": len(subdomains),
    }


def compute_fpo_far_field(fpo_data: dict, theta_deg, phi_deg: float,
                          oversample: float = 2.5, min_nodes: int = 10,
                          use_neumaier: bool = True):
    """使用 Boag 区域分解 + Chebyshev 相位插值计算远场 E_far 与 H_far（watt^(1/2)）。"""
    k = fpo_data["k"]
    subs = fpo_data["subdomains"]
    max_r = fpo_data["max_radius"]

    th_arr = np.asarray(theta_deg, dtype=float)
    u_fine = np.sin(np.deg2rad(th_arr))
    u_min, u_max = float(np.min(u_fine)), float(np.max(u_fine))

    delta_u = max(abs(u_max - u_min), 1e-6)
    n_nyquist = (k * max_r / np.pi) * delta_u
    n_nodes = max(int(min_nodes), int(np.ceil(oversample * n_nyquist)) + 6)
    n_nodes = min(n_nodes, th_arr.size)

    u_coarse, W_interp = _chebyshev_barycentric_matrix(u_fine, u_min, u_max, n_nodes)
    th_coarse = np.rad2deg(np.arcsin(np.clip(u_coarse, -1.0, 1.0)))
    if np.any(th_arr < 0) and not np.any(th_arr > 0):
        th_coarse = -np.abs(th_coarse)

    S_coarse, _, _ = spherical_hats(th_coarse, phi_deg)   # (K, 3)
    S_fine, _, _ = spherical_hats(th_arr, phi_deg)        # (N, 3)
    S_coarse_T = S_coarse.T
    M_sub = len(subs)
    N_fine = S_fine.shape[0]
    if use_neumaier:
        stack = np.empty((M_sub, N_fine, 3), dtype=np.complex128)
    else:
        I_total = np.zeros((N_fine, 3), dtype=np.complex128)

    for m, sub in enumerate(subs):
        dots = sub["normals"] @ S_coarse_T
        phase_local = np.exp(1j * k * (sub["dr"] @ S_coarse_T))
        if not np.all(dots > 0.0):
            phase_local = np.where(dots > 0.0, phase_local, 0.0)

        I_coarse = phase_local.T @ sub["Js_w"]
        I_fine = W_interp @ I_coarse
        phase_center = np.exp(1j * k * (S_fine @ sub["r_m"]))[:, None]
        if use_neumaier:
            stack[m] = I_fine * phase_center
        else:
            I_total += I_fine * phase_center

    if use_neumaier:
        I_total = neumaier_sum(stack, axis=0)

    s_dot_I = np.sum(I_total * S_fine, axis=-1, keepdims=True)
    I_trans = I_total - S_fine * s_dot_I
    E_far = -1j * (k * k) / (4.0 * np.pi) * I_trans
    H_far = np.cross(S_fine, E_far)
    return E_far, H_far, n_nodes
