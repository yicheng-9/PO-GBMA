"""反射面网格划分、GRASP 面积型全局 Gauss-Legendre 极坐标求积与边缘 PTD 线积分节点生成。

统一收口：
1. GRASP §4.2.1.3.1 式 (4.108)-(4.109) 网格规模估算 (`grasp_po_grid_sizes`, `po_mesh_sizes`)
2. 抛物面求积 (`generate_parabolic_quadrature`：polar_ring / adaptive_tri / legacy_tri)
3. 双曲面求积 (`generate_hyperboloid_quadrature`)
4. 通用 `ReflectorSurface` 极坐标求积 (`generate_surface_quadrature`，支持任意 3D CoordinateFrame)
5. 外缘 PTD 一维线积分网格与 GRASP §4.2.2 图 4-11 局部棱边坐标系 (`generate_rim_quadrature`)

注意（避坑规则）：极坐标内环方位采样点数必须保留 `+16` 常数安全余量，避免远旁瓣环向混叠。
"""
from __future__ import annotations
import numpy as np

# 三角形 7 点 5 阶 Dunavant 高斯求积节点 (u, v, weight)，sum(weight) = 1
_TRI_QUAD_7 = np.array([
    [1.0 / 3.0,         1.0 / 3.0,         0.225000000000000],
    [0.059715871789770, 0.470142064105115, 0.132394152788506],
    [0.470142064105115, 0.059715871789770, 0.132394152788506],
    [0.470142064105115, 0.470142064105115, 0.132394152788506],
    [0.101286507323456, 0.101286507323456, 0.125939180544827],
    [0.797426985353087, 0.101286507323456, 0.125939180544827],
    [0.101286507323456, 0.797426985353087, 0.125939180544827],
], dtype=float)


def grasp_po_grid_sizes(D: float, lam: float, theta_max_deg: float) -> tuple[int, int]:
    """GRASP §4.2.1.3.1 式 (4.108)-(4.109): 圆形口径聚焦反射面 PO 网格 (po1, po2)。"""
    z = 1.09 * np.pi * (D / lam) * np.sin(np.deg2rad(theta_max_deg)) + 10.0
    po1 = max(12, int(round(z / 2.4)))
    po2 = max(24, int(round(z)))
    return po1, po2


def po_mesh_sizes(D: float, lam: float, theta_max_deg: float = 40.0,
                  n_radial: int = 0, n_azimuth: int = 0,
                  max_step_lam: float = 0.5, mesh_mode: str = "polar_ring",
                  quad_order: int = 7, gl_order: int = 3):
    """按 GRASP §4.2.1.3.1 式 (4.108)-(4.109) 计算径向与方位向网格规模。"""
    z = 1.09 * (np.pi * D / lam) * np.sin(np.deg2rad(theta_max_deg)) + 10.0
    nr = n_radial if n_radial > 0 else int(round(z / 2.4))
    na = n_azimuth if n_azimuth > 0 else int(round(z))

    mode = mesh_mode.strip().lower()
    if max_step_lam and max_step_lam > 0:
        if mode == "polar_ring":
            nr = max(nr, int(np.ceil((0.5 * D / lam) / max_step_lam)))
            na = max(na, int(np.ceil((np.pi * D / lam) / max_step_lam)))
        elif mode == "adaptive_tri":
            sub_factor = 2.2 if quad_order == 7 else 1.0
            eff_step = max_step_lam * sub_factor
            nr = max(nr, int(np.ceil((0.5 * D / lam) / eff_step)) + 1)
            na = max(na, int(np.ceil((np.pi * D / lam) / eff_step)))
        else:
            nr = max(nr, int(np.ceil((0.5 * D / lam) / max_step_lam)))
            na = max(na, int(np.ceil((np.pi * D / lam) / max_step_lam)))

    nr = max(2, nr)
    na = max(8, int(np.ceil(na / 4.0)) * 4)
    return nr, na


def _polar_area_nodes(a: float, po1: int, po2: int, offset_x: float = 0.0, offset_y: float = 0.0):
    """GRASP 面积型全局 Gauss-Legendre 极坐标节点（外环严格匹配 po2，内环保留 +12 / 4 倍对称余量防混叠）。"""
    po1 = max(2, int(po1))
    na_max = max(12, int(po2))
    t_gl, w_gl = np.polynomial.legendre.leggauss(po1)
    u_nodes = 0.5 * (t_gl + 1.0)
    r_nodes = a * np.sqrt(u_nodes)
    w_area_r = 0.25 * (a * a) * w_gl

    x_list, y_list, w_list = [], [], []
    for rq, wr_area in zip(r_nodes, w_area_r):
        na_ring = min(na_max, max(12, int(np.ceil((na_max * (rq / a) + 12.0) / 4.0)) * 4))
        dphi = 2.0 * np.pi / na_ring
        phi = (np.arange(na_ring, dtype=float) + 0.5) * dphi
        x_list.append(offset_x + rq * np.cos(phi))
        y_list.append(offset_y + rq * np.sin(phi))
        w_list.append(np.full(na_ring, wr_area * dphi, dtype=float))

    return np.concatenate(x_list), np.concatenate(y_list), np.concatenate(w_list), po1, na_max


def _paraboloid_surface_frame(x, y, F: float):
    """计算抛物面 z = (x² + y²)/(4F) 上的坐标、受照面单位法向 n̂ 与曲面雅可比 sqrt(1 + |∇z|²)。"""
    z = (x * x + y * y) / (4.0 * F)
    positions = np.stack([x, y, z], axis=-1)
    nx = -x / (2.0 * F)
    ny = -y / (2.0 * F)
    nz = np.ones_like(x)
    jac = np.sqrt(nx * nx + ny * ny + 1.0)
    normals = np.stack([nx / jac, ny / jac, nz / jac], axis=-1)
    return positions, normals, jac


def generate_surface_quadrature(surface, po1: int, po2: int):
    """为任意 `ReflectorSurface` 生成 GRASP 面积型极坐标求积（自动变换至全局 3D 坐标系）。"""
    x_q, y_q, w_polar, po1_eff, na_max = _polar_area_nodes(
        surface.a, po1, po2, offset_x=surface.ox, offset_y=surface.oy
    )
    positions, normals, jac = surface.surface_frame_global(x_q, y_q)
    return positions, normals, w_polar * jac, po1_eff, na_max


def generate_hyperboloid_quadrature(a_h: float, b_h: float, z0: float, rho_max: float,
                                    po1: int, po2: int, gl_order: int = 3):
    """生成副双曲面 z = z0 + a_h*sqrt(1 + rho^2/b_h^2) 的 GRASP 面积型全局 Gauss-Legendre 极坐标求积。"""
    _ = gl_order
    x, y, wp, po1_eff, na_max = _polar_area_nodes(rho_max, po1, po2)
    sq = np.sqrt(1.0 + (x * x + y * y) / (b_h * b_h))
    z = z0 + a_h * sq
    dz_dx = (a_h / (b_h * b_h)) * x / sq
    dz_dy = (a_h / (b_h * b_h)) * y / sq
    jac = np.sqrt(1.0 + dz_dx ** 2 + dz_dy ** 2)
    normals = np.stack([dz_dx / jac, dz_dy / jac, -1.0 / jac], axis=-1)
    positions = np.stack([x, y, z], axis=-1)
    return positions, normals, wp * jac, po1_eff, na_max


def generate_parabolic_quadrature(F: float, D: float, N_radial: int, N_azimuth: int,
                                  offset_x: float = 0.0, offset_y: float = 0.0,
                                  quad_order: int = 7, mesh_mode: str = "polar_ring",
                                  gl_order: int = 3):
    """生成抛物面高斯求积采样点、法向量与精确面积权重。"""
    _ = gl_order
    mode = mesh_mode.strip().lower()
    a = 0.5 * D

    if mode == "polar_ring":
        x_q, y_q, w_polar, po1, _ = _polar_area_nodes(
            a, N_radial, N_azimuth, offset_x=offset_x, offset_y=offset_y
        )
        positions, normals, jac = _paraboloid_surface_frame(x_q, y_q, F)
        return positions, normals, w_polar * jac, po1

    elif mode == "adaptive_tri":
        n_rings = max(2, int(N_radial) - 1)
        r_edges = np.linspace(0.0, a, n_rings + 1)
        na_max = max(8, int(np.ceil(N_azimuth / 4.0)) * 4)

        if quad_order == 7:
            uv = _TRI_QUAD_7[:, :2]
            w_bary = np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
            q_weights = _TRI_QUAD_7[:, 2]
        else:
            w_bary = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]])
            q_weights = np.array([1.0])

        tris_rp_list = []
        for i in range(n_rings):
            r0, r1 = r_edges[i], r_edges[i + 1]
            r_mid = 0.5 * (r0 + r1)
            na_ring = max(8, int(np.ceil((na_max * (r_mid / a)) / 4.0)) * 4)
            phi = np.linspace(0.0, 2.0 * np.pi, na_ring + 1)
            p0, p1 = phi[:-1], phi[1:]
            p_mid = 0.5 * (p0 + p1)

            c00 = np.stack([np.full_like(p0, r0), p0], axis=-1)
            c01 = np.stack([np.full_like(p1, r0), p1], axis=-1)
            c10 = np.stack([np.full_like(p0, r1), p0], axis=-1)
            c11 = np.stack([np.full_like(p1, r1), p1], axis=-1)

            flip = (np.sin(2.0 * p_mid) < 0.0)[:, None, None]
            t1 = np.where(flip, np.stack([c00, c01, c11], axis=-2), np.stack([c00, c01, c10], axis=-2))
            t2 = np.where(flip, np.stack([c00, c11, c10], axis=-2), np.stack([c01, c11, c10], axis=-2))
            tris_rp_list.append(t1)
            tris_rp_list.append(t2)

        tris_rp = np.concatenate(tris_rp_list, axis=0)
        areas_rp = 0.5 * np.abs(
            (tris_rp[:, 1, 0] - tris_rp[:, 0, 0]) * (tris_rp[:, 2, 1] - tris_rp[:, 0, 1]) -
            (tris_rp[:, 2, 0] - tris_rp[:, 0, 0]) * (tris_rp[:, 1, 1] - tris_rp[:, 0, 1])
        )
        rp_q = np.einsum("mij,ki->mkj", tris_rp, w_bary)
        r_q = rp_q[..., 0].ravel()
        phi_q = rp_q[..., 1].ravel()

        x_q = offset_x + r_q * np.cos(phi_q)
        y_q = offset_y + r_q * np.sin(phi_q)
        positions, normals, jac = _paraboloid_surface_frame(x_q, y_q, F)
        weights = (areas_rp[:, None] * q_weights[None, :]).ravel() * r_q * jac
        return positions, normals, weights, len(tris_rp)

    elif mode == "legacy_tri":
        r = np.linspace(0.0, a, N_radial)
        phi = np.linspace(0.0, 2.0 * np.pi, N_azimuth, endpoint=False)
        R, Phi = np.meshgrid(r, phi, indexing="ij")
        X = offset_x + R * np.cos(Phi)
        Y = offset_y + R * np.sin(Phi)
        Z = (X * X + Y * Y) / (4.0 * F)

        P = np.stack([X, Y, Z], axis=-1)
        p1 = P[:-1, :, :]
        p2 = np.roll(P[:-1, :, :], -1, axis=1)
        p3 = P[1:, :, :]
        p4 = np.roll(P[1:, :, :], -1, axis=1)

        tri1 = np.stack([p1, p2, p3], axis=-2).reshape(-1, 3, 3)
        tri2 = np.stack([p2, p4, p3], axis=-2).reshape(-1, 3, 3)
        tris = np.concatenate([tri1, tri2], axis=0)

        areas = 0.5 * np.linalg.norm(
            np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
        )
        valid = areas > 1e-18
        tris = tris[valid]
        areas = areas[valid]

        if quad_order == 7:
            uv = _TRI_QUAD_7[:, :2]
            w_bary = np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
            q_weights = _TRI_QUAD_7[:, 2]
        else:
            w_bary = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]])
            q_weights = np.array([1.0])

        xy_q = np.einsum("mij,ki->mkj", tris[..., :2], w_bary)
        x_q = xy_q[..., 0].ravel()
        y_q = xy_q[..., 1].ravel()
        positions, normals, _ = _paraboloid_surface_frame(x_q, y_q, F)
        weights = (areas[:, None] * q_weights[None, :]).ravel()
        return positions, normals, weights, len(tris)

    else:
        raise ValueError(f"未知的网格模式 mesh_mode={mesh_mode!r}，可选 'polar_ring' | 'adaptive_tri' | 'legacy_tri'")


def generate_rim_quadrature(F: float, D: float, n_edge: int,
                            offset_x: float = 0.0, offset_y: float = 0.0):
    """生成抛物面圆形外缘 (Rim) PTD 一维线积分采样点及 GRASP §4.2.2 图 4-11 局部棱边坐标系。"""
    n_edge = max(16, int(np.ceil(n_edge / 8.0)) * 8)
    dpsi = 2.0 * np.pi / n_edge
    psi = (np.arange(n_edge, dtype=float) + 0.5) * dpsi
    a = 0.5 * D

    x = offset_x + a * np.cos(psi)
    y = offset_y + a * np.sin(psi)
    z = (x * x + y * y) / (4.0 * F)
    rim_pos = np.stack([x, y, z], axis=-1)

    dx_dpsi = -a * np.sin(psi)
    dy_dpsi = a * np.cos(psi)
    dz_dpsi = (x * dx_dpsi + y * dy_dpsi) / (2.0 * F)
    dr_dpsi = np.stack([dx_dpsi, dy_dpsi, dz_dpsi], axis=-1)
    arc_speed = np.linalg.norm(dr_dpsi, axis=-1)
    dz_prime = arc_speed * dpsi
    z_loc = dr_dpsi / arc_speed[:, None]

    _, y_loc, _ = _paraboloid_surface_frame(x, y, F)
    x_loc = np.cross(y_loc, z_loc)
    x_loc /= np.linalg.norm(x_loc, axis=-1, keepdims=True)

    return {
        "rim_pos": rim_pos,
        "x_loc": x_loc,
        "y_loc": y_loc,
        "z_loc": z_loc,
        "dz_prime": dz_prime,
        "n_edge": n_edge,
    }
