"""近场（垂直于 z 轴切面 z = z_c）1D/2D 精度与耗时验证脚本（原 run_nearfield_demo.py）。

运行方式：
    python scripts/run_nearfield_demo.py
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np

from _bootstrap import PROJECT_ROOT  # noqa: F401
from pogbma.core.ticra_field import C0, safe_db
from pogbma.core.feed_csp import ComplexGaussianFeed
from pogbma.mesh.quadrature import generate_parabolic_quadrature, po_mesh_sizes
from pogbma.solvers.po.fpo_solver import build_fpo_subdomains
from pogbma.solvers.po.fpo_nearfield import (
    compute_po_near_field,
    compute_fpo_near_field_cut,
    compute_fpo_near_field_2d,
)
from pogbma.solvers.gbma.farfield import build_gbma_expansion
from pogbma.solvers.gbma.nearfield import (
    compute_gbma_near_field,
    compute_fpo_gbma_near_field_cut,
    compute_fpo_gbma_near_field_2d,
)


@dataclass
class NearFieldConfig:
    freq: float = 12e9
    D: float = 1.0
    F: float = 0.6
    offset_x: float = 0.0
    offset_y: float = 0.0
    edge_angle_deg: float = 45.0
    edge_taper_db: float = -12.0
    feed_pol_deg: float = 0.0
    z_plane: float = 1.5
    x_scan: tuple = (0.0, 1.0, 201)
    po_max_step_lam: float = 0.35
    fpo_n_sub: int = 8
    gbma_beam_mode: str = "multi"
    gbma_w_rel: float = 0.25
    gbma_cone_margin: float = 1.15
    gbma_n_beams_min: int = 55
    gbma_reg: float = 1e-8
    fpo_gbma_cheb_nodes: int = 0
    cheb_2d: int = 0
    run_direct_po: bool = True

    @property
    def lam(self) -> float:
        return C0 / self.freq

    @property
    def k(self) -> float:
        return 2.0 * np.pi * self.freq / C0


def run_cut_benchmark(cfg: NearFieldConfig):
    print("=" * 78)
    print(f"近场切面验证: f={cfg.freq/1e9:g} GHz (λ={cfg.lam*1e3:.2f} mm), "
          f"D={cfg.D:g} m, F={cfg.F:g} m, 观测面 z={cfg.z_plane:g} m")
    print("=" * 78)

    feed = ComplexGaussianFeed(
        cfg.freq, edge_angle_deg=cfg.edge_angle_deg,
        edge_taper_db=cfg.edge_taper_db, pol_angle_deg=cfg.feed_pol_deg,
    )
    focus = np.array([0.0, 0.0, cfg.F])
    z_c = (cfg.offset_x ** 2 + cfg.offset_y ** 2) / (4.0 * cfg.F)
    feed_axis = np.array([cfg.offset_x, cfg.offset_y, z_c]) - focus
    feed_axis /= np.linalg.norm(feed_axis)

    xs = np.linspace(*cfg.x_scan)
    obs = np.stack([xs, np.zeros_like(xs), np.full_like(xs, cfg.z_plane)], axis=-1)

    nr, na = po_mesh_sizes(cfg.D, cfg.lam, theta_max_deg=60.0, max_step_lam=cfg.po_max_step_lam)
    pos, norms, weights, _ = generate_parabolic_quadrature(
        cfg.F, cfg.D, nr, na, offset_x=cfg.offset_x, offset_y=cfg.offset_y
    )
    _, H_inc = feed.fields(pos, focus, feed_axis)
    fpo_data = build_fpo_subdomains(
        pos, norms, weights, H_inc, cfg.k, cfg.D,
        offset_x=cfg.offset_x, offset_y=cfg.offset_y, n_sub=cfg.fpo_n_sub,
    )

    if cfg.run_direct_po:
        t0 = time.perf_counter()
        E_po, _ = compute_po_near_field(pos, norms, weights, H_inc, cfg.k, obs, return_H=False)
        dt_po = time.perf_counter() - t0
    else:
        E_po, dt_po = None, None

    t0 = time.perf_counter()
    E_fpo, _, k_fpo = compute_fpo_near_field_cut(fpo_data, obs, scan_coord=xs, return_H=False)
    dt_fpo = time.perf_counter() - t0

    t0 = time.perf_counter()
    exp = build_gbma_expansion(feed, cfg, verbose=True)
    dt_exp = time.perf_counter() - t0

    t0 = time.perf_counter()
    E_gb, _ = compute_gbma_near_field(exp, obs, return_H=False)
    dt_gb = time.perf_counter() - t0

    t0 = time.perf_counter()
    E_fgb, _, k_fgb = compute_fpo_gbma_near_field_cut(
        exp, obs, scan_coord=xs, n_cheb_nodes=cfg.fpo_gbma_cheb_nodes, return_H=False
    )
    dt_fgb = time.perf_counter() - t0

    ex_fpo, ex_gb, ex_fgb = E_fpo[:, 0], E_gb[:, 0], E_fgb[:, 0]
    ex_ref = E_po[:, 0] if E_po is not None else ex_fpo
    ref_lbl = "PO" if E_po is not None else "FPO"
    pk = np.max(np.abs(ex_ref))

    def rel_db(a, b):
        return 20.0 * np.log10(np.max(np.abs(a - b)) / pk + 1e-30)

    print(f"\n[耗时与精度对比] (采样点数 M_surf={len(weights)}, 近场点数 N={len(obs)})")
    if E_po is not None:
        print(f"  PO 基准      : {dt_po*1e3:7.1f} ms")
        print(f"  近场 FPO     : {dt_fpo*1e3:7.1f} ms (K={k_fpo}), 相对 PO 最大误差 = {rel_db(ex_fpo, ex_ref):6.1f} dB")
    else:
        print(f"  近场 FPO 基准: {dt_fpo*1e3:7.1f} ms (K={k_fpo})")
    print(f"  近场 GBMA    : {dt_gb*1e3:7.1f} ms (展开 {dt_exp*1e3:.1f} ms), 相对 {ref_lbl} 最大误差 = {rel_db(ex_gb, ex_ref):6.1f} dB")
    print(f"  近场 FPO-GBMA: {dt_fgb*1e3:7.1f} ms (K={k_fgb}), 相对 GBMA = {rel_db(ex_fgb, ex_gb):6.1f} dB, 相对 {ref_lbl} = {rel_db(ex_fgb, ex_ref):6.1f} dB")

    print(f"\n  采样点 |E_x| (dB[watt^(1/2)]): x -> {ref_lbl} | FPO | GBMA | FPO-GBMA")
    for idx in [0, 20, 40, 60, 80, 100, 120, 160, 200]:
        print(f"    x={xs[idx]:4.2f} m: {safe_db(ex_ref[idx]):7.2f} | {safe_db(ex_fpo[idx]):7.2f} | "
              f"{safe_db(ex_gb[idx]):7.2f} | {safe_db(ex_fgb[idx]):7.2f}")

    del pos, norms, weights, H_inc
    xg = np.linspace(-0.6, 0.6, 61)
    yg = np.linspace(-0.6, 0.6, 61)
    t0 = time.perf_counter()
    E2_fpo, _, (kxf, kyf) = compute_fpo_near_field_2d(
        fpo_data, xg, yg, cfg.z_plane, nx_cheb=cfg.cheb_2d, ny_cheb=cfg.cheb_2d, return_H=False
    )
    dt_2d_fpo = time.perf_counter() - t0
    t0 = time.perf_counter()
    E2_fgb, _, (kxg, kyg) = compute_fpo_gbma_near_field_2d(
        exp, xg, yg, cfg.z_plane, nx_cheb=cfg.cheb_2d, ny_cheb=cfg.cheb_2d, return_H=False
    )
    dt_2d_fgb = time.perf_counter() - t0
    pk2 = np.max(np.abs(E2_fpo[..., 0]))
    err_2d = 20.0 * np.log10(np.max(np.abs(E2_fgb[..., 0] - E2_fpo[..., 0])) / pk2 + 1e-30)
    print(f"\n[2D 近场平面 {xg.size}×{yg.size}={xg.size*yg.size} 点 (z={cfg.z_plane}m)]")
    print(f"  2D FPO ({kxf}×{kyf} 粗点): {dt_2d_fpo*1e3:6.1f} ms | "
          f"2D FPO-GBMA ({kxg}×{kyg} 粗点): {dt_2d_fgb*1e3:6.1f} ms | 两者最大相对差 = {err_2d:5.1f} dB")


if __name__ == "__main__":
    run_cut_benchmark(NearFieldConfig(freq=12e9, z_plane=1.5, fpo_gbma_cheb_nodes=0, cheb_2d=0, run_direct_po=True))
    run_cut_benchmark(NearFieldConfig(freq=50e9, z_plane=1.5, po_max_step_lam=0.5, fpo_gbma_cheb_nodes=0, cheb_2d=0, run_direct_po=False))
