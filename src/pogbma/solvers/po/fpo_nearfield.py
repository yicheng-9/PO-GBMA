"""近场物理光学（PO）与近场快速物理光学（Near-Field FPO）求解器（TICRA 归一化单位 watt^(1/2)）。

遵循 TICRA GRASP Technical Description §4.2.1.2 式 (4.99)-(4.100) 与 §4.2.1.4 式 (4.115)-(4.118)。
"""
from __future__ import annotations
import numpy as np
from pogbma.core.ticra_field import neumaier_sum
from pogbma.solvers.po.fpo_solver import _chebyshev_barycentric_matrix


def _periodic_trig_interp_matrix(phi_fine: np.ndarray, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """基于闭式 Dirichlet 核构建 [0, 2π) 上 n_nodes 个均匀周期节点到任意方位角 phi_fine 的精确三角插值矩阵。"""
    phi_fine = np.asarray(phi_fine, dtype=float)
    K = int(n_nodes)
    phi_coarse = (2.0 * np.pi / K) * np.arange(K, dtype=float)
    half_d = 0.5 * (phi_fine[:, None] - phi_coarse[None, :])  # (N, K)
    sin_h = np.sin(half_d)
    near0 = np.abs(sin_h) < 1e-12
    safe_sin = np.where(near0, 1.0, sin_h)
    if K % 2 == 0:
        W = np.where(near0, 1.0, (np.sin(K * half_d) * np.cos(half_d)) / (K * safe_sin))
    else:
        W = np.where(near0, 1.0, np.sin(K * half_d) / (K * safe_sin))
    return phi_coarse, W


def compute_spillover(E_inc: np.ndarray, H_inc: np.ndarray,
                      normals: np.ndarray, weights: np.ndarray, k: float) -> tuple[float, float]:
    """按 GRASP §4.2.1.4 式 (4.115)-(4.118) 计算拦截相对功率与溢出损耗 Spillover (dB)。"""
    poynting = np.real(np.cross(E_inc, np.conj(H_inc)))
    flux_in = -np.sum(poynting * normals, axis=-1)
    P_hit = float(np.sum(weights * flux_in) * (k * k))
    rel_power = P_hit / (4.0 * np.pi)
    spillover_db = float(-10.0 * np.log10(max(rel_power, 1e-30)))
    return rel_power, spillover_db


def _subdomain_nf_envelope(sub: dict, obs_pts: np.ndarray, k: float,
                           return_E: bool = True, return_H: bool = True,
                           max_pairs: int = 180_000):
    """计算单个子域在观察点 obs_pts (K, 3) 处剥离中心球面波 exp(-jkR_m)/R_m 后的近场包络。"""
    pos_c = sub["r_m"][None, :] + sub["dr"]               # (M_c, 3)
    Js_w = sub["Js_w"]                                    # (M_c, 3)
    normals = sub["normals"]                              # (M_c, 3)
    K_tot = obs_pts.shape[0]
    M_c = pos_c.shape[0]
    k_chunk = max(16, int(max_pairs // max(M_c, 1)))
    if K_tot > k_chunk:
        E_out = np.empty((K_tot, 3), dtype=np.complex128) if return_E else None
        H_out = np.empty((K_tot, 3), dtype=np.complex128) if return_H else None
        for i0 in range(0, K_tot, k_chunk):
            i1 = min(i0 + k_chunk, K_tot)
            ec, hc = _subdomain_nf_envelope(
                sub, obs_pts[i0:i1], k, return_E=return_E, return_H=return_H, max_pairs=max_pairs
            )
            if return_E:
                E_out[i0:i1] = ec
            if return_H:
                H_out[i0:i1] = hc
        return E_out, H_out

    R_vec = obs_pts[:, None, :] - pos_c[None, :, :]       # (K, M_c, 3)
    R_i = np.linalg.norm(R_vec, axis=-1)                  # (K, M_c)
    inv_R = 1.0 / np.maximum(R_i, 1e-15)
    R_hat = R_vec * inv_R[..., None]

    R_m = np.linalg.norm(obs_pts - sub["r_m"][None, :], axis=-1)  # (K,)
    base = np.exp(-1j * k * (R_i - R_m[:, None])) * (R_m[:, None] * inv_R)

    dots = np.einsum("kmi,mi->km", R_hat, normals)
    if not np.all(dots > 0.0):
        base = np.where(dots > 0.0, base, 0.0)

    tau = 1.0 / (1j * k * np.maximum(R_i, 1e-15))

    E_env = None
    if return_E:
        tau2 = tau * tau
        c1 = base * (1.0 + tau + tau2)
        c2 = base * (1.0 + 3.0 * tau + 3.0 * tau2)
        j_dot_r = np.einsum("mi,kmi->km", Js_w, R_hat)
        E_env = (c1 @ Js_w) - np.einsum("km,kmi->ki", c2 * j_dot_r, R_hat)

    H_env = None
    if return_H:
        bh = base * (1.0 + tau)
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
    M_surf = positions.shape[0]
    eff_chunk = max(1, min(int(chunk_size), int(400_000 // max(M_surf, 1))))
    E_out = np.zeros((N, 3), dtype=np.complex128) if return_E else None
    H_out = np.zeros((N, 3), dtype=np.complex128) if return_H else None
    pref = -1j * float(k) / (4.0 * np.pi)

    for i0 in range(0, N, eff_chunk):
        i1 = min(i0 + eff_chunk, N)
        ob = obs[i0:i1]
        R_vec = ob[:, None, :] - positions[None, :, :]
        R = np.linalg.norm(R_vec, axis=-1)
        inv_R = 1.0 / np.maximum(R, 1e-15)
        R_hat = R_vec * inv_R[..., None]
        del R_vec
        fac = np.exp(-1j * k * R) * inv_R
        del R

        dots = np.einsum("bmi,mi->bm", R_hat, normals)
        if not np.all(dots > 0.0):
            fac = np.where(dots > 0.0, fac, 0.0)
        del dots

        tau = (1.0 / (1j * k)) * inv_R
        del inv_R
        if return_E:
            tau2 = tau * tau
            c1 = fac * (1.0 + tau + tau2)
            c2 = fac * (1.0 + 3.0 * tau + 3.0 * tau2)
            del tau2
            j_dot_r = np.einsum("mi,bmi->bm", Js_w, R_hat)
            integrand_E = (c1[..., None] * Js_w[None, :, :]
                           - (c2 * j_dot_r)[..., None] * R_hat)
            E_out[i0:i1] = pref * (neumaier_sum(integrand_E, axis=1) if use_neumaier
                                   else np.sum(integrand_E, axis=1))
            del c1, c2, j_dot_r, integrand_E
        if return_H:
            fh = fac * (1.0 + tau)
            integrand_H = np.cross(R_hat, Js_w[None, :, :]) * fh[..., None]
            H_out[i0:i1] = pref * (neumaier_sum(integrand_H, axis=1) if use_neumaier
                                   else np.sum(integrand_H, axis=1))
            del fh, integrand_H

    return E_out, H_out


def compute_fpo_near_field_cut(fpo_data: dict, obs_points: np.ndarray,
                               scan_coord: np.ndarray | None = None,
                               oversample: float = 2.5, min_nodes: int = 12,
                               n_nodes: int | None = None,
                               return_E: bool = True, return_H: bool = True,
                               use_neumaier: bool = True):
    """一维近场切面 FPO（适用于 z = z_c 平面上沿单轴扫描的观察点列）。"""
    k = fpo_data["k"]
    subs = fpo_data["subdomains"]
    max_r = fpo_data["max_radius"]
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
        dist_typ = max(float(np.linalg.norm(r_mid - subs[len(subs) // 2]["r_m"])), max_r)
        delta_ang = min(2.0, (t_max - t_min) / dist_typ)
        n_nyquist = (k * max_r / np.pi) * delta_ang
        K_req = max(int(min_nodes), int(np.ceil(oversample * n_nyquist)) + 8)
    else:
        K_req = int(n_nodes)

    use_interp = (K_req < N)
    if use_interp:
        K = K_req
        t_coarse, W_interp = _chebyshev_barycentric_matrix(t_fine, t_min, t_max, K)
        order = np.argsort(t_fine)
        t_sorted = t_fine[order]
        obs_sorted = obs[order]
        obs_coarse = np.column_stack([
            np.interp(t_coarse, t_sorted, obs_sorted[:, c]) for c in range(3)
        ])
    else:
        K = N
        W_interp = None
        obs_coarse = obs

    M_sub = len(subs)
    stack_E = np.empty((M_sub, N, 3), dtype=np.complex128) if (use_neumaier and return_E) else None
    stack_H = np.empty((M_sub, N, 3), dtype=np.complex128) if (use_neumaier and return_H) else None
    E_acc = np.zeros((N, 3), dtype=np.complex128) if (not use_neumaier and return_E) else None
    H_acc = np.zeros((N, 3), dtype=np.complex128) if (not use_neumaier and return_H) else None

    for m, sub in enumerate(subs):
        E_env_c, H_env_c = _subdomain_nf_envelope(sub, obs_coarse, k, return_E=return_E, return_H=return_H)
        R_m = np.linalg.norm(obs - sub["r_m"][None, :], axis=-1)
        sph_c = (np.exp(-1j * k * R_m) / np.maximum(R_m, 1e-15))[:, None]

        if return_E:
            val_E = ((W_interp @ E_env_c) if use_interp else E_env_c) * sph_c
            if use_neumaier:
                stack_E[m] = val_E
            else:
                E_acc += val_E
        if return_H:
            val_H = ((W_interp @ H_env_c) if use_interp else H_env_c) * sph_c
            if use_neumaier:
                stack_H[m] = val_H
            else:
                H_acc += val_H

    pref = -1j * k / (4.0 * np.pi)
    E_tot = (pref * (neumaier_sum(stack_E, axis=0) if use_neumaier else E_acc)) if return_E else None
    H_tot = (pref * (neumaier_sum(stack_H, axis=0) if use_neumaier else H_acc)) if return_H else None
    return E_tot, H_tot, K


def _detect_uniform_polar_rings(rho_fine: np.ndarray, phi_fine: np.ndarray):
    """自动识别连续同心均匀极坐标环结构；若满足则返回 (starts, ends, ring_groups)，否则返回 None。"""
    N = rho_fine.size
    if N < 32:
        return None
    rho_key = np.round(rho_fine, 11)
    ring_bounds = np.flatnonzero(np.diff(rho_key) != 0) + 1
    n_rings = int(ring_bounds.size) + 1
    if n_rings > max(1, N // 4):
        return None

    starts = np.concatenate([[0], ring_bounds])
    ends = np.concatenate([ring_bounds, [N]])
    ring_groups: dict[tuple[int, float], list[tuple[int, int, int]]] = {}
    for ir in range(n_rings):
        s0, s1 = int(starts[ir]), int(ends[ir])
        na = s1 - s0
        if na < 4:
            return None
        ph_r = phi_fine[s0:s1]
        phi0 = float(ph_r[0])
        expected = np.mod(phi0 + (2.0 * np.pi / na) * np.arange(na, dtype=float), 2.0 * np.pi)
        diff = np.abs(ph_r - expected)
        diff = np.minimum(diff, 2.0 * np.pi - diff)
        if float(np.max(diff)) > 1e-9:
            return None
        ring_groups.setdefault((na, round(phi0, 11)), []).append((ir, s0, s1))
    return starts, ends, ring_groups


def prepare_fpo_near_field_polar(
    fpo_data: dict,
    z_func,
    a_max: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    k_rho: int = 0,
    k_phi: int = 0,
    oversample: float = 1.35,
    return_E: bool = False,
    return_H: bool = True,
) -> dict:
    """预计算极坐标 2D 近场 FPO 的粗网格子域包络缓存，供多轮主面网格自动收敛与最终细网格求值复用。"""
    k = float(fpo_data["k"])
    subs = fpo_data["subdomains"]
    M_sub = len(subs)
    a_max = float(a_max)
    ox, oy = float(offset_x), float(offset_y)

    max_r = float(fpo_data["max_radius"])
    r_sub_mean = np.mean([s["r_m"] for s in subs], axis=0)

    # 兼容正馈与偏馈的真实最大视角带宽估算（正馈时退化为严格 a_max / hypot(a_max, z_rim - z_sub)）
    ang_rim = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    xr = ox + a_max * np.cos(ang_rim)
    yr = oy + a_max * np.sin(ang_rim)
    zr = np.asarray(z_func(xr, yr), dtype=float)
    p_rim = np.column_stack([xr, yr, zr])
    p_ctr = np.array([ox, oy, float(z_func(ox, oy))], dtype=float)
    v_ctr = p_ctr - r_sub_mean
    v_ctr_n = max(float(np.linalg.norm(v_ctr)), 1e-6)
    u_ctr = v_ctr / v_ctr_n
    v_rim = p_rim - r_sub_mean[None, :]
    v_rim_n = np.maximum(np.linalg.norm(v_rim, axis=1), 1e-6)
    u_rim = v_rim / v_rim_n[:, None]
    sin_th_max = min(1.0, float(np.max(np.linalg.norm(np.cross(u_rim, u_ctr[None, :]), axis=1))))

    kr_eff = (
        int(k_rho)
        if (k_rho and k_rho > 0)
        else max(16, int(np.ceil(oversample * (k * max_r / np.pi) * sin_th_max)) + 10)
    )
    kp_auto = max(24, int(np.ceil(2.0 * (oversample * k * max_r * sin_th_max + 6.0))))
    kp_auto = int(np.ceil(kp_auto / 2.0)) * 2
    kp_eff = int(k_phi) if (k_phi and k_phi > 0) else kp_auto
    if kp_eff % 2 != 0:
        kp_eff += 1

    # 生成粗网格节点 (kr_eff × kp_eff) 并一次性求值全部子域慢变包络
    rho_c, _ = _chebyshev_barycentric_matrix(np.array([0.0]), 0.0, a_max, kr_eff)
    phi_c = (2.0 * np.pi / kp_eff) * np.arange(kp_eff, dtype=float)
    Rc, Pc = np.meshgrid(rho_c, phi_c, indexing="ij")
    Xc = ox + Rc * np.cos(Pc)
    Yc = oy + Rc * np.sin(Pc)
    Zc = z_func(Xc, Yc)
    obs_coarse = np.stack([Xc.ravel(), Yc.ravel(), Zc.ravel()], axis=-1)

    E_env = np.empty((M_sub, kr_eff, kp_eff, 3), dtype=np.complex128) if return_E else None
    H_env = np.empty((M_sub, kr_eff, kp_eff, 3), dtype=np.complex128) if return_H else None
    r_m_all = np.empty((M_sub, 3), dtype=float)
    for m, sub in enumerate(subs):
        r_m_all[m] = sub["r_m"]
        ec, hc = _subdomain_nf_envelope(sub, obs_coarse, k, return_E=return_E, return_H=return_H)
        if return_E:
            E_env[m] = ec.reshape(kr_eff, kp_eff, 3)
        if return_H:
            H_env[m] = hc.reshape(kr_eff, kp_eff, 3)

    return {
        "k": k,
        "a_max": a_max,
        "offset_x": ox,
        "offset_y": oy,
        "k_rho": int(kr_eff),
        "k_phi": int(kp_eff),
        "r_m_all": r_m_all,
        "E_env": E_env,
        "H_env": H_env,
    }


def eval_fpo_near_field_polar(
    cache: dict,
    obs_points: np.ndarray,
    return_E: bool | None = None,
    return_H: bool | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """利用已预计算的极坐标近场 FPO 粗包络缓存，在任意目标点列/极坐标环网格上重构近场 (E, H)。"""
    do_E = (cache["E_env"] is not None) if return_E is None else bool(return_E)
    do_H = (cache["H_env"] is not None) if return_H is None else bool(return_H)
    if do_E and cache["E_env"] is None:
        raise ValueError("近场 FPO 缓存未预计算 E_env，请在 prepare_fpo_near_field_polar 中设置 return_E=True")
    if do_H and cache["H_env"] is None:
        raise ValueError("近场 FPO 缓存未预计算 H_env，请在 prepare_fpo_near_field_polar 中设置 return_H=True")
    if (not do_E) and (not do_H):
        return None, None

    k = cache["k"]
    a_max = cache["a_max"]
    ox, oy = cache["offset_x"], cache["offset_y"]
    k_rho, k_phi = cache["k_rho"], cache["k_phi"]
    r_m_all = cache["r_m_all"]
    M_sub = r_m_all.shape[0]
    obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
    N = obs.shape[0]

    dx = obs[:, 0] - ox
    dy = obs[:, 1] - oy
    rho_fine = np.hypot(dx, dy)
    phi_fine = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)

    ring_info = _detect_uniform_polar_rings(rho_fine, phi_fine)
    if ring_info is not None:
        # 快路径：同心均匀极坐标环结构 -> 唯一半径 BLAS 径向插值 + 环组批量 1D FFT/BLAS 插值（16 位数学等价）
        starts, _, ring_groups = ring_info
        n_rings = int(starts.size)
        _, W_rho_ring = _chebyshev_barycentric_matrix(rho_fine[starts], 0.0, a_max, k_rho)

        if do_E and do_H:
            EH_env = np.concatenate([cache["E_env"], cache["H_env"]], axis=-1)
            n_comp = 6
        elif do_E:
            EH_env = cache["E_env"]
            n_comp = 3
        else:
            EH_env = cache["H_env"]
            n_comp = 3

        EH_rad = np.matmul(
            W_rho_ring, EH_env.transpose(1, 0, 2, 3).reshape(k_rho, M_sub * k_phi * n_comp)
        ).reshape(n_rings, M_sub, k_phi, n_comp)
        F_EH = np.fft.fft(EH_rad, axis=2)

        EH_tot = np.zeros((N, n_comp), dtype=np.complex128)
        half = k_phi // 2
        m_pos = np.arange(0, half, dtype=int)
        m_neg = np.arange(-(half - 1), 0, dtype=int)

        for (na, phi0), items in ring_groups.items():
            g_chunk = max(1, int(4_000_000 // max(M_sub * na * n_comp, 1)))
            if na > k_phi:
                sc = float(na) / float(k_phi)
                ph_pos = (np.exp(1j * m_pos * phi0) * sc)[None, None, :, None]
                ph_neg = (np.exp(1j * m_neg * phi0) * sc)[None, None, :, None]
                ph_np = 0.5 * np.exp(1j * half * phi0) * sc
                ph_nm = 0.5 * np.exp(-1j * half * phi0) * sc
            else:
                ph_r = phi0 + (2.0 * np.pi / na) * np.arange(na, dtype=float)
                _, W_na = _periodic_trig_interp_matrix(ph_r, k_phi)

            for g0 in range(0, len(items), g_chunk):
                sub_items = items[g0 : g0 + g_chunk]
                G = len(sub_items)
                r_idx = np.array([it[0] for it in sub_items], dtype=np.intp)
                is_blk = all(sub_items[j][1] == sub_items[j - 1][2] for j in range(1, G))
                if is_blk:
                    b0, b1 = sub_items[0][1], sub_items[-1][2]
                    obs_g = obs[b0:b1]
                else:
                    pt_idx = np.concatenate([np.arange(s0, s1, dtype=np.intp) for _, s0, s1 in sub_items])
                    obs_g = obs[pt_idx]

                dg = obs_g[:, None, :] - r_m_all[None, :, :]
                Rg = np.sqrt(dg[..., 0] ** 2 + dg[..., 1] ** 2 + dg[..., 2] ** 2)
                sph_gm = (np.exp(-1j * k * Rg) / np.maximum(Rg, 1e-15)).reshape(G, na, M_sub).transpose(0, 2, 1)

                if na > k_phi:
                    Fg = F_EH[r_idx]
                    buf = np.zeros((G, M_sub, na, n_comp), dtype=np.complex128)
                    buf[:, :, :half, :] = Fg[:, :, :half, :] * ph_pos
                    buf[:, :, na - (half - 1):, :] = Fg[:, :, half + 1:, :] * ph_neg
                    buf[:, :, half, :] = Fg[:, :, half, :] * ph_np
                    buf[:, :, na - half, :] = Fg[:, :, half, :] * ph_nm
                    vals = np.fft.ifft(buf, axis=2)
                else:
                    vals = np.matmul(W_na[None, None, :, :], EH_rad[r_idx])

                vals *= sph_gm[..., None]
                res = np.sum(vals, axis=1).reshape(G * na, n_comp)
                if is_blk:
                    EH_tot[b0:b1] = res
                else:
                    EH_tot[pt_idx] = res

        pref = -1j * k / (4.0 * np.pi)
        EH_tot *= pref
        if do_E and do_H:
            return EH_tot[:, :3].copy(), EH_tot[:, 3:].copy()
        if do_E:
            return EH_tot, None
        return None, EH_tot

    # 通用散点路径（适用于任意非环状/离网检测观察点）
    _, W_rho = _chebyshev_barycentric_matrix(rho_fine, 0.0, a_max, k_rho)
    _, W_phi = _periodic_trig_interp_matrix(phi_fine, k_phi)

    E_tot = np.zeros((N, 3), dtype=np.complex128) if do_E else None
    H_tot = np.zeros((N, 3), dtype=np.complex128) if do_H else None
    n_chunk = max(512, int(400_000 // max(k_phi * 3, 1)))

    for m in range(M_sub):
        R_m = np.linalg.norm(obs - r_m_all[m][None, :], axis=-1)
        sph_c = (np.exp(-1j * k * R_m) / np.maximum(R_m, 1e-15))[:, None]

        if do_E:
            E_c2 = cache["E_env"][m].reshape(k_rho, k_phi * 3)
            for i0 in range(0, N, n_chunk):
                i1 = min(i0 + n_chunk, N)
                tmp_E = (W_rho[i0:i1] @ E_c2).reshape(i1 - i0, k_phi, 3)
                E_tot[i0:i1] += np.einsum("np,npc->nc", W_phi[i0:i1], tmp_E) * sph_c[i0:i1]

        if do_H:
            H_c2 = cache["H_env"][m].reshape(k_rho, k_phi * 3)
            for i0 in range(0, N, n_chunk):
                i1 = min(i0 + n_chunk, N)
                tmp_H = (W_rho[i0:i1] @ H_c2).reshape(i1 - i0, k_phi, 3)
                H_tot[i0:i1] += np.einsum("np,npc->nc", W_phi[i0:i1], tmp_H) * sph_c[i0:i1]

    pref = -1j * k / (4.0 * np.pi)
    if do_E:
        E_tot *= pref
    if do_H:
        H_tot *= pref
    return E_tot, H_tot


def compute_fpo_near_field_polar(fpo_data: dict, obs_points: np.ndarray,
                                 z_func, a_max: float,
                                 offset_x: float = 0.0, offset_y: float = 0.0,
                                 k_rho: int = 0, k_phi: int = 0,
                                 oversample: float = 1.35,
                                 return_E: bool = False, return_H: bool = True):
    """极坐标 2D 近场 FPO（径向 Chebyshev + 环向周期三角/FFT 插值，自动识别同心环网格加速 ~7×）。"""
    if (not return_E) and (not return_H):
        return None, None, (0, 0)
    cache = prepare_fpo_near_field_polar(
        fpo_data, z_func, a_max,
        offset_x=offset_x, offset_y=offset_y,
        k_rho=k_rho, k_phi=k_phi, oversample=oversample,
        return_E=return_E, return_H=return_H,
    )
    E_tot, H_tot = eval_fpo_near_field_polar(cache, obs_points, return_E=return_E, return_H=return_H)
    return E_tot, H_tot, (cache["k_rho"], cache["k_phi"])


def compute_fpo_near_field_2d(fpo_data: dict, x_grid: np.ndarray, y_grid: np.ndarray,
                              z_val: float, nx_cheb: int = 0, ny_cheb: int = 0,
                              oversample: float = 2.5, min_nodes: int = 14,
                              return_E: bool = True, return_H: bool = True,
                              use_neumaier: bool = True):
    """二维 z = z_val 平面近场 FPO（可分离二维 Chebyshev 插值；nx/ny<=0 自动定节点）。"""
    k = fpo_data["k"]
    subs = fpo_data["subdomains"]
    max_r = fpo_data["max_radius"]
    xg = np.asarray(x_grid, dtype=float)
    yg = np.asarray(y_grid, dtype=float)
    Nx, Ny = xg.size, yg.size
    r_mid = np.array([0.5 * (xg.min() + xg.max()), 0.5 * (yg.min() + yg.max()), float(z_val)])
    dist_typ = max(float(np.linalg.norm(r_mid - subs[len(subs) // 2]["r_m"])), max_r)
    if int(nx_cheb) <= 0:
        n_nyq_x = (k * max_r / np.pi) * min(2.0, float(xg.max() - xg.min()) / dist_typ)
        Kx_req = max(int(min_nodes), int(np.ceil(oversample * n_nyq_x)) + 8)
    else:
        Kx_req = int(nx_cheb)
    if int(ny_cheb) <= 0:
        n_nyq_y = (k * max_r / np.pi) * min(2.0, float(yg.max() - yg.min()) / dist_typ)
        Ky_req = max(int(min_nodes), int(np.ceil(oversample * n_nyq_y)) + 8)
    else:
        Ky_req = int(ny_cheb)

    use_wx = (Kx_req < Nx)
    use_wy = (Ky_req < Ny)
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

    Xf, Yf = np.meshgrid(xg, yg, indexing="ij")
    obs_fine = np.stack([Xf.ravel(), Yf.ravel(), np.full(Nx * Ny, float(z_val))], axis=-1)
    if (not use_wx) and (not use_wy):
        # 粗节点数已不小于目标网格：直接在目标均匀网格求值，零插值误差且免除插值矩阵乘
        obs_coarse = obs_fine
    else:
        Xc, Yc = np.meshgrid(xc, yc, indexing="ij")
        obs_coarse = np.stack([Xc.ravel(), Yc.ravel(), np.full(Kx * Ky, float(z_val))], axis=-1)

    M_sub = len(subs)
    stack_E = np.empty((M_sub, Nx, Ny, 3), dtype=np.complex128) if (use_neumaier and return_E) else None
    stack_H = np.empty((M_sub, Nx, Ny, 3), dtype=np.complex128) if (use_neumaier and return_H) else None
    E_acc = np.zeros((Nx, Ny, 3), dtype=np.complex128) if (not use_neumaier and return_E) else None
    H_acc = np.zeros((Nx, Ny, 3), dtype=np.complex128) if (not use_neumaier and return_H) else None

    for m, sub in enumerate(subs):
        E_env_c, H_env_c = _subdomain_nf_envelope(
            sub, obs_coarse, k, return_E=return_E, return_H=return_H
        )
        R_m = np.linalg.norm(obs_fine - sub["r_m"][None, :], axis=-1).reshape(Nx, Ny)
        sph_c = (np.exp(-1j * k * R_m) / np.maximum(R_m, 1e-15))[..., None]
        if return_E:
            arr_E = E_env_c.reshape(Kx, Ky, 3)
            if use_wx:
                arr_E = np.matmul(Wx, arr_E.reshape(Kx, Ky * 3)).reshape(Nx, Ky, 3)
            if use_wy:
                arr_E = np.matmul(Wy[None, :, :], arr_E)
            E_f_2d = arr_E * sph_c
            if use_neumaier:
                stack_E[m] = E_f_2d
            else:
                E_acc += E_f_2d
        if return_H:
            arr_H = H_env_c.reshape(Kx, Ky, 3)
            if use_wx:
                arr_H = np.matmul(Wx, arr_H.reshape(Kx, Ky * 3)).reshape(Nx, Ky, 3)
            if use_wy:
                arr_H = np.matmul(Wy[None, :, :], arr_H)
            H_f_2d = arr_H * sph_c
            if use_neumaier:
                stack_H[m] = H_f_2d
            else:
                H_acc += H_f_2d

    pref = -1j * k / (4.0 * np.pi)
    E_tot = (pref * (neumaier_sum(stack_E, axis=0) if use_neumaier else E_acc)) if return_E else None
    H_tot = (pref * (neumaier_sum(stack_H, axis=0) if use_neumaier else H_acc)) if return_H else None
    return E_tot, H_tot, (Kx, Ky)
