"""单反射面抛物面天线 FPO + PTD 远场极化分析主入口（原 cp.py）。

运行方式：
    python scripts/run_single_fpo_ptd.py
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np

from _bootstrap import CUTS_SINGLE_DIR  # noqa: F401
from pogbma.core.ticra_field import C0, project_polarization, safe_db, save_cut_file
from pogbma.core.feed_csp import ComplexGaussianFeed, verify_feed_physics
from pogbma.mesh.quadrature import generate_parabolic_quadrature, po_mesh_sizes
from pogbma.solvers.po.fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from pogbma.solvers.po.ptd_solver import (
    prepare_ptd_edge_data,
    compute_ptd_far_field,
    verify_ptd_physics,
)


@dataclass
class FpoPtdConfig:
    freq: float = 12e9
    D: float = 1.0
    F: float = 0.6
    offset_x: float = 0.5
    offset_y: float = 0.0
    edge_angle_deg: float = 45.0
    edge_taper_db: float = -12.0
    feed_pol_deg: float = 0.0
    pol_type: str = "ludwig3"
    theta_scan_deg: tuple = (-10.0, 10.0, 201)
    phi_list: tuple = (0.0, 45.0, 90.0)
    save_cut: bool = True
    out_dir: Path = CUTS_SINGLE_DIR

    mesh_mode: str = "polar_ring"
    po_gl_order: int = 3
    quad_order: int = 7
    po_n_radial: int = 0
    po_n_azimuth: int = 0
    po_max_step_lam: float = 0.5
    use_neumaier: bool = True

    fpo_n_sub: int = 8
    fpo_oversample: float = 2.5
    fpo_min_nodes: int = 10

    enable_ptd: bool = True
    ptd_n_edge: int = 0
    ptd_ray_mode: str = "poynting"
    run_self_check: bool = True

    @property
    def lam(self) -> float:
        return C0 / self.freq

    @property
    def k(self) -> float:
        return 2.0 * np.pi * self.freq / C0


def _summarize_cut(label: str, phi: float, theta_scan, E_far, H_far,
                   pol_type: str, prefix: str, save_cut: bool, out_dir: Path):
    E1, E2 = project_polarization(E_far, theta_scan, phi, kind=pol_type)
    dBi_co = safe_db(E1)
    dBi_cx = safe_db(E2)

    peak_co = float(np.max(dBi_co))
    i_cx = int(np.argmax(dBi_cx))
    peak_cx = float(dBi_cx[i_cx])
    main = np.abs(dBi_co - peak_co) <= 3.0
    xpd_worst = float(np.min(dBi_co[main] - dBi_cx[main]))

    max_e = float(np.max(np.linalg.norm(E_far, axis=1)))
    max_h = float(np.max(np.linalg.norm(H_far, axis=1)))
    print(f"{label:<10}φ={phi:<6g}{peak_co:>12.2f}{peak_cx:>12.2f}"
          f"{theta_scan[i_cx]:>10.2f}{xpd_worst:>12.2f}"
          f"{max_e:>13.3e}{max_h:>13.3e}")

    if save_cut:
        save_cut_file(out_dir / f"{prefix}_CO_phi{phi:g}.cut", theta_scan, E1, None, phi_deg=phi)
        save_cut_file(out_dir / f"{prefix}_CX_phi{phi:g}.cut", theta_scan, E2, None, phi_deg=phi)
    return E_far, E1, E2


def run_analysis(cfg: FpoPtdConfig):
    feed = ComplexGaussianFeed(
        cfg.freq, edge_angle_deg=cfg.edge_angle_deg,
        edge_taper_db=cfg.edge_taper_db, pol_angle_deg=cfg.feed_pol_deg,
    )
    focus = np.array([0.0, 0.0, cfg.F])
    z_center = (cfg.offset_x ** 2 + cfg.offset_y ** 2) / (4.0 * cfg.F)
    feed_axis = np.array([cfg.offset_x, cfg.offset_y, z_center]) - focus
    feed_axis /= np.linalg.norm(feed_axis)

    if cfg.run_self_check:
        verify_feed_physics(feed, focus, feed_axis)
        if cfg.enable_ptd:
            verify_ptd_physics()

    print(f"配置: f={cfg.freq/1e9:g} GHz (λ={cfg.lam*1e3:.2f} mm), D={cfg.D:g} m, "
          f"F={cfg.F:g} m, offset=({cfg.offset_x:g}, {cfg.offset_y:g}), "
          f"mesh={cfg.mesh_mode}, PTD={'开启' if cfg.enable_ptd else '关闭'}")

    theta_scan = np.linspace(*cfg.theta_scan_deg)
    header = (f"\n{'算法':<10}{'切面':<8}{'CO峰(dBi)':>12}{'CX峰(dBi)':>12}"
              f"{'CX峰θ(°)':>10}{'主瓣XPD(dB)':>12}{'max|E_far|':>13}{'max|H_far|':>13}")

    nr, na = po_mesh_sizes(
        cfg.D, cfg.lam, theta_max_deg=float(np.max(np.abs(theta_scan))),
        n_radial=cfg.po_n_radial, n_azimuth=cfg.po_n_azimuth,
        max_step_lam=cfg.po_max_step_lam, mesh_mode=cfg.mesh_mode,
        quad_order=cfg.quad_order, gl_order=cfg.po_gl_order,
    )
    pos, norms, weights, n_elems = generate_parabolic_quadrature(
        cfg.F, cfg.D, nr, na, offset_x=cfg.offset_x, offset_y=cfg.offset_y,
        quad_order=cfg.quad_order, mesh_mode=cfg.mesh_mode, gl_order=cfg.po_gl_order,
    )
    E_inc, H_inc = feed.fields(pos, focus, feed_axis)
    elem_label = "极坐标环" if cfg.mesh_mode == "polar_ring" else f"三角形 ({cfg.quad_order}点)"
    print(f"[曲面采样] 模式={cfg.mesh_mode}, 规模 {nr}×{na} ({n_elems} {elem_label} → {len(weights)} 求积点, "
          f"曲面总面积={weights.sum():.6f} m²)")

    t0 = time.perf_counter()
    fpo_data = build_fpo_subdomains(
        pos, norms, weights, H_inc, cfg.k, cfg.D,
        offset_x=cfg.offset_x, offset_y=cfg.offset_y, n_sub=cfg.fpo_n_sub,
    )
    ptd_data = None
    if cfg.enable_ptd:
        ptd_data = prepare_ptd_edge_data(
            cfg.F, cfg.D, cfg.ptd_n_edge, feed, focus, feed_axis,
            offset_x=cfg.offset_x, offset_y=cfg.offset_y, ray_mode=cfg.ptd_ray_mode,
        )
        print(f"[PTD边缘]  离散点数={ptd_data['n_edge']} (受照点={int(ptd_data['illuminated'].sum())}, "
              f"外缘周长={ptd_data['dz_prime'].sum():.6f} m, 射线模式={cfg.ptd_ray_mode})")

    print(f"[FPO分解]  {fpo_data['n_sub_active']} 个非空子域 "
          f"(最大子域半径 {fpo_data['max_radius']/cfg.lam:.2f}λ)")
    print(header)

    n_coarse_used = 0
    results = {}
    for phi in cfg.phi_list:
        phi = float(phi)
        E_fpo, H_fpo, n_coarse_used = compute_fpo_far_field(
            fpo_data, theta_scan, phi,
            oversample=cfg.fpo_oversample, min_nodes=cfg.fpo_min_nodes,
            use_neumaier=cfg.use_neumaier,
        )
        _, e1_fpo, e2_fpo = _summarize_cut(
            "FPO", phi, theta_scan, E_fpo, H_fpo,
            cfg.pol_type, "FPO", cfg.save_cut, cfg.out_dir,
        )
        results[("FPO", phi)] = (E_fpo, e1_fpo, e2_fpo)

        if cfg.enable_ptd and ptd_data is not None:
            E_ptd, H_ptd = compute_ptd_far_field(
                ptd_data, theta_scan, phi, use_neumaier=cfg.use_neumaier,
            )
            E_tot = E_fpo + E_ptd
            H_tot = H_fpo + H_ptd
            _, e1_tot, e2_tot = _summarize_cut(
                "FPO+PTD", phi, theta_scan, E_tot, H_tot,
                cfg.pol_type, "FPO_PTD", cfg.save_cut, cfg.out_dir,
            )
            results[("FPO+PTD", phi)] = (E_tot, e1_tot, e2_tot)

    print(f"[耗时统计] 远场总耗时 {time.perf_counter() - t0:.3f} s "
          f"(FPO 每切面仅算 {n_coarse_used}/{len(theta_scan)} 个 Chebyshev 节点)")
    return results


if __name__ == "__main__":
    run_analysis(FpoPtdConfig())
