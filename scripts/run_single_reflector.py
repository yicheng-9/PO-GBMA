"""单反射面抛物面天线 PO / FPO / GBMA / FPO-GBMA / 孔径场法 远场极化分析主入口（原 c.py）。

运行方式：
    python scripts/run_single_reflector.py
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
from pogbma.solvers.po.po_solver import compute_po_far_field
from pogbma.solvers.po.fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from pogbma.solvers.po.aperture_solver import build_aperture_field, compute_aperture_far_field
from pogbma.solvers.gbma.farfield import (
    build_gbma_expansion,
    compute_gbma_far_field,
    compute_fpo_gbma_far_field,
)


@dataclass
class AntennaConfig:
    # ---- 算法开关 ----
    run_po: bool = False
    run_fpo: bool = True
    run_gbma: bool = False
    run_fpo_gbma: bool = True
    run_aperture: bool = False

    # ---- 几何与电参数 ----
    freq: float = 12e9
    D: float = 1.0
    F: float = 0.6
    offset_x: float = 0.0
    offset_y: float = 0.0
    edge_angle_deg: float = 45.0
    edge_taper_db: float = -12.0

    # ---- 馈源极化 ----
    feed_pol_deg: float = 0.0
    pol_type: str = "ludwig3"

    # ---- 扫描与输出切面 ----
    theta_scan_deg: tuple = (-5.0, 5.0, 1001)
    phi_list: tuple = (0.0, 45.0, 90.0)
    save_cut: bool = True
    out_dir: Path = CUTS_SINGLE_DIR

    # ---- PO 数值积分设置 ----
    quad_order: int = 7
    po_n_radial: int = 0
    po_n_azimuth: int = 0
    po_max_step_lam: float = 0.5
    use_neumaier: bool = True

    # ---- Boag 快速 PO (FPO) 设置 ----
    fpo_n_sub: int = 8
    fpo_oversample: float = 2.5
    fpo_min_nodes: int = 10

    # ---- Chou-Pathak 高斯波束法 (GBMA & FPO-GBMA) 设置 ----
    gbma_beam_mode: str = "hex_fft"  # "hex_fft" (0-CG 2D-FFT 双极化) | "multi" (Chou 2001) | "single" | "auto"
    gbma_w_rel: float = 0.25
    gbma_cone_margin: float = 1.15
    gbma_n_beams_min: int | None = 55
    gbma_reg: float = 1e-8
    gbma_hex_w_scale: float = 0.58
    gbma_hex_spacing_ratio: float = 0.85
    gbma_dual_pol: bool = True
    fpo_gbma_cheb_nodes: int = 0     # 0 表示按扫描跨度与光斑尺度自适应确定 Chebyshev 节点数

    # ---- 孔径场法设置 ----
    aperture_samples_per_lambda: float = 2.0

    # ---- 自检开关 ----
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


def run_analysis(cfg: AntennaConfig):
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

    print(f"配置: f={cfg.freq/1e9:g} GHz (λ={cfg.lam*1e3:.2f} mm), D={cfg.D:g} m, "
          f"F={cfg.F:g} m, offset=({cfg.offset_x:g}, {cfg.offset_y:g})")

    theta_scan = np.linspace(*cfg.theta_scan_deg)
    header = (f"\n{'算法':<10}{'切面':<8}{'CO峰(dBi)':>12}{'CX峰(dBi)':>12}"
              f"{'CX峰θ(°)':>10}{'主瓣XPD(dB)':>12}{'max|E_far|':>13}{'max|H_far|':>13}")

    pos = norms = weights = H_inc = None
    if cfg.run_po or cfg.run_fpo:
        nr, na = po_mesh_sizes(
            cfg.D, cfg.lam, theta_max_deg=float(np.max(np.abs(theta_scan))),
            n_radial=cfg.po_n_radial, n_azimuth=cfg.po_n_azimuth,
            max_step_lam=cfg.po_max_step_lam,
        )
        pos, norms, weights, n_rings = generate_parabolic_quadrature(
            cfg.F, cfg.D, nr, na, offset_x=cfg.offset_x, offset_y=cfg.offset_y,
            quad_order=cfg.quad_order,
        )
        E_inc, H_inc = feed.fields(pos, focus, feed_axis)
        print(f"[曲面采样] 网格 {nr}×{na} ({n_rings} 极坐标环 → {len(weights)} 点)")
        print(f"           入射场 |E_inc|∈[{np.linalg.norm(E_inc,axis=1).min():.3e}, "
              f"{np.linalg.norm(E_inc,axis=1).max():.3e}], "
              f"|H_inc|∈[{np.linalg.norm(H_inc,axis=1).min():.3e}, "
              f"{np.linalg.norm(H_inc,axis=1).max():.3e}]")

    po_results = {}
    if cfg.run_po:
        t0 = time.perf_counter()
        print(header)
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far = compute_po_far_field(
                pos, norms, weights, H_inc, cfg.k, theta_scan, phi,
                use_neumaier=cfg.use_neumaier,
            )
            po_results[phi] = _summarize_cut(
                "PO", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "PO", cfg.save_cut, cfg.out_dir,
            )
        print(f"[PO] 远场积分耗时 {time.perf_counter() - t0:.3f} s")

    fpo_results = {}
    if cfg.run_fpo:
        t0 = time.perf_counter()
        fpo_data = build_fpo_subdomains(
            pos, norms, weights, H_inc, cfg.k, cfg.D,
            offset_x=cfg.offset_x, offset_y=cfg.offset_y, n_sub=cfg.fpo_n_sub,
        )
        print(f"\n[FPO] 区域分解: {fpo_data['n_sub_active']} 个非空子域 "
              f"(最大子域半径 {fpo_data['max_radius']/cfg.lam:.2f}λ)")
        print(header)
        n_coarse_used = 0
        max_rel_err = 0.0
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far, n_coarse_used = compute_fpo_far_field(
                fpo_data, theta_scan, phi,
                oversample=cfg.fpo_oversample, min_nodes=cfg.fpo_min_nodes,
                use_neumaier=cfg.use_neumaier,
            )
            fpo_results[phi] = _summarize_cut(
                "FPO", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "FPO", cfg.save_cut, cfg.out_dir,
            )
            if phi in po_results:
                E_po = po_results[phi][0]
                rel = np.max(np.abs(E_far - E_po)) / np.max(np.abs(E_po))
                max_rel_err = max(max_rel_err, float(rel))
        dt_fpo = time.perf_counter() - t0
        msg = f"[FPO] 远场积分耗时 {dt_fpo:.3f} s (每切面仅算 {n_coarse_used}/{len(theta_scan)} 个 Chebyshev 节点"
        if po_results:
            msg += f", 相对 PO 最大误差 {max_rel_err:.2e} = {20*np.log10(max(max_rel_err,1e-30)):.1f} dB"
        print(msg + ")")

    gb_exp = None
    gbma_results = {}
    if cfg.run_gbma or cfg.run_fpo_gbma:
        print()
        t_exp0 = time.perf_counter()
        gb_exp = build_gbma_expansion(feed, cfg, verbose=True)
        print(f"       (馈源高斯波束展开与局部装配耗时 {(time.perf_counter() - t_exp0)*1e3:.1f} ms)")

    if cfg.run_gbma:
        t0 = time.perf_counter()
        print(header)
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far = compute_gbma_far_field(gb_exp, theta_scan, phi)
            gbma_results[phi] = _summarize_cut(
                "GBMA", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "GBMA", cfg.save_cut, cfg.out_dir,
            )
        dt_gbma = time.perf_counter() - t0
        print(f"[GBMA] 远场评估耗时 {dt_gbma*1e3:.1f} ms ({dt_gbma:.3f} s)")

    if cfg.run_fpo_gbma:
        t0 = time.perf_counter()
        print(header)
        k_used = 0
        max_rel_gb = 0.0
        fgb_results = {}
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far, k_used = compute_fpo_gbma_far_field(
                gb_exp, theta_scan, phi, n_cheb_nodes=cfg.fpo_gbma_cheb_nodes,
            )
            fgb_results[phi] = _summarize_cut(
                "FPO-GBMA", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "FPO_GBMA", cfg.save_cut, cfg.out_dir,
            )
            if phi in gbma_results:
                E_gb = gbma_results[phi][0]
                rel = np.max(np.abs(E_far - E_gb)) / np.max(np.abs(E_gb))
                max_rel_gb = max(max_rel_gb, float(rel))
        dt_fgb = time.perf_counter() - t0
        msg = (f"[FPO-GBMA] 远场评估耗时 {dt_fgb*1e3:.1f} ms ({dt_fgb:.4f} s, "
               f"每切面仅算 {k_used}/{len(theta_scan)} 个 Chebyshev 节点")
        if gbma_results:
            msg += f", 相对直接 GBMA 最大误差 {max_rel_gb:.2e} = {20*np.log10(max(max_rel_gb,1e-30)):.1f} dB"
        print(msg + ")")
        ref_map = po_results if po_results else fpo_results
        if ref_map:
            ref_lbl = "PO" if po_results else "FPO"
            for phi in cfg.phi_list:
                phi = float(phi)
                if phi in ref_map:
                    _, e1_r, e2_r = ref_map[phi]
                    _, e1_g, e2_g = fgb_results[phi]
                    pk_r = max(float(np.max(np.abs(e1_r))), 1e-30)
                    pk_bias = float(20.0 * np.log10(max(float(np.max(np.abs(e1_g))), 1e-30) / pk_r))
                    co_max = float(20.0 * np.log10(np.max(np.abs(e1_g - e1_r)) / pk_r + 1e-30))
                    co_rms = float(20.0 * np.log10(np.sqrt(np.mean(np.abs(e1_g - e1_r) ** 2)) / pk_r + 1e-30))
                    cx_max = float(20.0 * np.log10(np.max(np.abs(e2_g - e2_r)) / pk_r + 1e-30))
                    print(f"           [对标 {ref_lbl} φ={phi:g}°] 峰偏={pk_bias:+.4f} dB, "
                          f"CO 最大/RMS={co_max:.1f}/{co_rms:.1f} dB, CX 最大={cx_max:.1f} dB")

    if cfg.run_aperture:
        t0 = time.perf_counter()
        ap = build_aperture_field(
            feed, cfg.D, cfg.F, focus, feed_axis,
            offset_x=cfg.offset_x, offset_y=cfg.offset_y,
            samples_per_lambda=cfg.aperture_samples_per_lambda,
        )
        print(f"\n[孔径场] 网格 {ap['N']}×{ap['N']} (有效点 {int(np.sum(ap['mask']))}), "
              f"平面近似有效角区 θ ≤ {ap['theta_limit_deg']:.1f}°")
        print(header)
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far = compute_aperture_far_field(ap, cfg.k, theta_scan, phi)
            _summarize_cut(
                "孔径场", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "AP", cfg.save_cut, cfg.out_dir,
            )
        print(f"[孔径场] 耗时 {time.perf_counter() - t0:.3f} s")


if __name__ == "__main__":
    run_analysis(AntennaConfig())
