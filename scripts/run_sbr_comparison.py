"""双反射面 SBR (GO-PO) vs Dual-FPO vs Full-GBMA 综合精度、速度与照射波纹对比脚本。

运行方式：
    python scripts/run_sbr_comparison.py
"""
from __future__ import annotations
import time
import numpy as np

from _bootstrap import FIGURES_DIR  # noqa: F401
from pogbma.core.ticra_field import project_polarization, safe_db
from pogbma.core.feed_csp import ComplexGaussianFeed
from pogbma.core.surface import HyperboloidReflector
from pogbma.mesh.quadrature import (
    grasp_po_grid_sizes,
    generate_parabolic_quadrature,
    generate_hyperboloid_quadrature,
)
from pogbma.solvers.po.fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from pogbma.solvers.po.fpo_nearfield import compute_fpo_near_field_polar, compute_spillover
from pogbma.solvers.gbma.farfield import compute_fpo_gbma_far_field
from pogbma.solvers.gbma.dual_stage import (
    build_cassegrain_geometry,
    SubreflectorGBMA,
    DualStageGBMAExpansion,
)
from pogbma.solvers.sbr.sbr_dual import sbr_go_subreflector_to_main
from run_dual_reflector import DualReflectorConfig


def main():
    cfg = DualReflectorConfig(save_cut=False)
    geom = build_cassegrain_geometry(
        cfg.D_main, cfg.f_over_D, cfg.foci_dist_rel, cfg.sub_eccentricity
    )
    feed = ComplexGaussianFeed(
        cfg.freq, edge_angle_deg=geom["theta_s_deg"],
        edge_taper_db=cfg.edge_taper_db, pol_angle_deg=cfg.feed_pol_deg,
    )
    focus_feed = np.array([0.0, 0.0, geom["z_F2"]])
    feed_axis = np.array([0.0, 0.0, 1.0])

    theta_2 = np.linspace(-2.0, 2.0, 401)
    theta_35 = np.linspace(3.0, 5.0, 41)
    mrg = cfg.po_safety_margin

    auto_sub_po1, auto_sub_po2 = grasp_po_grid_sizes(geom["D_sub"], cfg.lam, geom["theta_m_deg"])
    sub_po1 = int(np.ceil(mrg * auto_sub_po1))
    sub_po2 = int(np.ceil(mrg * auto_sub_po2))

    auto_m_po1, auto_m_po2 = grasp_po_grid_sizes(geom["D_main"], cfg.lam, 2.0)
    sub_ripple_po1 = int(round(7.5 * (geom["D_sub"] / cfg.lam) * np.sin(np.deg2rad(geom["theta_m_deg"]))))
    m_po1 = int(np.ceil(mrg * auto_m_po1 + sub_ripple_po1))
    m_po2 = max(int(np.ceil(mrg * auto_m_po2)), sub_po2)

    pos_main, norm_main, w_main, _ = generate_parabolic_quadrature(
        geom["F_main"], geom["D_main"], N_radial=m_po1, N_azimuth=m_po2, mesh_mode="polar_ring"
    )

    # 1. SBR (副面 GO + 主面 FPO)
    t0 = time.perf_counter()
    E_go_main, H_go_main, _, (e1, e2) = sbr_go_subreflector_to_main(feed, geom, pos_main)
    t_sbr_curr = time.perf_counter() - t0
    p_sbr, sp_sbr = compute_spillover(E_go_main, H_go_main, norm_main, w_main, cfg.k)

    t1 = time.perf_counter()
    fpo_sbr = build_fpo_subdomains(
        pos_main, norm_main, w_main, H_go_main, cfg.k, geom["D_main"], n_sub=cfg.main_fpo_n_sub
    )
    E_sbr_2, _, _ = compute_fpo_far_field(fpo_sbr, theta_2, 0.0, oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier)
    E_sbr_35, _, _ = compute_fpo_far_field(fpo_sbr, theta_35, 0.0, oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier)
    t_sbr_ff = time.perf_counter() - t1

    t0b = time.perf_counter()
    pos_m_fast, norm_m_fast, w_m_fast, _ = generate_parabolic_quadrature(
        geom["F_main"], geom["D_main"],
        N_radial=int(np.ceil(mrg * auto_m_po1)),
        N_azimuth=int(np.ceil(mrg * auto_m_po2)),
        mesh_mode="polar_ring",
    )
    _, H_go_f, _, _ = sbr_go_subreflector_to_main(feed, geom, pos_m_fast)
    fpo_sbr_f = build_fpo_subdomains(
        pos_m_fast, norm_m_fast, w_m_fast, H_go_f, cfg.k, geom["D_main"], n_sub=cfg.main_fpo_n_sub
    )
    E_sbr_fast_2, _, _ = compute_fpo_far_field(fpo_sbr_f, theta_2, 0.0, oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier)
    t_sbr_fast = time.perf_counter() - t0b
    fast_diff = 20.0 * np.log10(np.max(np.abs(E_sbr_fast_2 - E_sbr_2)) / np.max(np.abs(E_sbr_2)) + 1e-30)

    print(f"[SBR 曲率自检] |rho1_r - r1|={e1:.2e} m, |rho2_r - r1|={e2:.2e} m")
    print(f"[SBR 同网格] M={len(w_main)}, GO电流 {t_sbr_curr*1e3:.1f} ms + FPO远场 {t_sbr_ff*1e3:.1f} ms = {(t_sbr_curr+t_sbr_ff):.3f} s")
    print(f"[SBR 精简网格] M={len(w_m_fast)}, 总耗时 {t_sbr_fast:.3f} s (与密网格差异 {fast_diff:.1f} dB)")
    print(f"[SBR Spillover] Main power = {p_sbr:.6f} ({sp_sbr:.4f} dB)")

    # 2. Dual-FPO 基准
    t0 = time.perf_counter()
    pos_sub, norm_sub, w_sub, _, _ = generate_hyperboloid_quadrature(
        geom["a_h"], geom["b_h"], geom["z0_hyp"], geom["rho_sub_max"], sub_po1, sub_po2
    )
    E_inc_sub, H_inc_sub = feed.fields(pos_sub, focus_feed, feed_axis)
    p_sub, sp_sub = compute_spillover(E_inc_sub, H_inc_sub, norm_sub, w_sub, cfg.k)
    fpo_sub = build_fpo_subdomains(pos_sub, norm_sub, w_sub, H_inc_sub, cfg.k, geom["D_sub"], n_sub=cfg.sub_fpo_n_sub)
    E_inc_main, H_inc_main, _ = compute_fpo_near_field_polar(
        fpo_sub, pos_main,
        z_func=lambda x, y: (x * x + y * y) / (4.0 * geom["F_main"]),
        a_max=0.5 * geom["D_main"], return_E=True, return_H=True,
    )
    p_fpo, sp_fpo = compute_spillover(E_inc_main, H_inc_main, norm_main, w_main, cfg.k)
    fpo_main = build_fpo_subdomains(pos_main, norm_main, w_main, H_inc_main, cfg.k, geom["D_main"], n_sub=cfg.main_fpo_n_sub)
    E_fpo_2, _, _ = compute_fpo_far_field(fpo_main, theta_2, 0.0, oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier)
    E_fpo_35, _, _ = compute_fpo_far_field(fpo_main, theta_35, 0.0, oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier)
    t_fpo_tot = time.perf_counter() - t0
    print(f"[Dual-FPO] 总耗时 {t_fpo_tot:.2f} s | sub={p_sub:.6f} ({sp_sub:.4f} dB) | main={p_fpo:.6f} ({sp_fpo:.4f} dB)")

    # 3. Full-GBMA
    t0 = time.perf_counter()
    hyp_refl = HyperboloidReflector(
        geom["a_h"], geom["b_h"], geom["z0_hyp"], geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"]
    )
    sub_gbma = SubreflectorGBMA(feed, hyp_refl, w_spot_lam=cfg.sub_gbma_w_spot_lam, cone_margin=cfg.gbma_cone_margin, reg=cfg.gbma_reg)
    dual_gb = DualStageGBMAExpansion(
        sub_gbma, geom, feed,
        main_w_scale=cfg.gbma_w_scale,
        main_dtheta_factor=cfg.gbma_dtheta_factor,
        cone_margin=cfg.gbma_cone_margin,
        n_beams_min=cfg.gbma_n_beams_min,
        reg=cfg.gbma_reg,
        interp_k_rho=cfg.full_gbma_interp_k_rho,
        interp_k_phi=cfg.full_gbma_interp_k_phi,
    )
    E_gbma_2, _, _ = compute_fpo_gbma_far_field(dual_gb, theta_2, 0.0, n_cheb_nodes=cfg.fpo_gbma_cheb_nodes)
    E_gbma_35, _, _ = compute_fpo_gbma_far_field(dual_gb, theta_35, 0.0, n_cheb_nodes=cfg.fpo_gbma_cheb_nodes)
    t_gbma_tot = time.perf_counter() - t0
    print(f"[Full-GBMA] 总耗时 {t_gbma_tot:.2f} s | M_sub={len(sub_gbma.beams)}, M_main={len(dual_gb.beams)}")

    # 4. 指标汇总
    co_fpo2, _ = project_polarization(E_fpo_2, theta_2, 0.0, cfg.pol_type)
    co_sbr2, _ = project_polarization(E_sbr_2, theta_2, 0.0, cfg.pol_type)
    co_gbma2, _ = project_polarization(E_gbma_2, theta_2, 0.0, cfg.pol_type)

    pk_fpo = float(np.max(np.abs(co_fpo2)))
    pk_sbr = float(np.max(np.abs(co_sbr2)))
    pk_gbma = float(np.max(np.abs(co_gbma2)))

    print("\n=== [-2°, 2°] 综合指标对比 (参考基准: Dual-FPO) ===")
    print(f"Peak CO (dBi): Dual-FPO={safe_db(pk_fpo):.4f} | SBR={safe_db(pk_sbr):.4f} ({safe_db(pk_sbr)-safe_db(pk_fpo):+.4f} dB) | Full-GBMA={safe_db(pk_gbma):.4f} ({safe_db(pk_gbma)-safe_db(pk_fpo):+.4f} dB)")
    for name, co_t in [("SBR (GO-PO)", co_sbr2), ("Full-GBMA", co_gbma2)]:
        diff = np.abs(co_t - co_fpo2) / pk_fpo
        print(f"{name:14s}: Max rel err = {safe_db(np.max(diff)):6.2f} dB | RMS rel err = {safe_db(np.sqrt(np.mean(diff**2))):6.2f} dB")

    H_diff_n = np.linalg.norm(H_go_main - H_inc_main, axis=1)
    H_ref_n = np.linalg.norm(H_inc_main, axis=1)
    rms_H_pct = 100.0 * np.sqrt(np.sum(w_main * H_diff_n ** 2) / np.sum(w_main * H_ref_n ** 2))
    print(f"[主面入射场 H] SBR(GO) vs Dual-FPO(PO) 能量加权 RMS 误差 = {rms_H_pct:.2f}%")

    # 5. 保存对比图至 outputs/figures/
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    rho_line = np.linspace(0.0, 0.5 * geom["D_main"], 250)
    pts_line = np.stack([rho_line, np.zeros_like(rho_line), rho_line ** 2 / (4.0 * geom["F_main"])], axis=-1)
    _, H_go_line, _, _ = sbr_go_subreflector_to_main(feed, geom, pts_line)
    _, H_po_line, _ = compute_fpo_near_field_polar(
        fpo_sub, pts_line,
        z_func=lambda x, y: (x * x + y * y) / (4.0 * geom["F_main"]),
        a_max=0.5 * geom["D_main"], return_E=False, return_H=True,
    )
    _, H_gb_line = sub_gbma.scattered_near_field(pts_line)

    mpos = theta_2 >= 0.0
    th_p = theta_2[mpos]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    ax = axes[0]
    h_ref0 = np.max(np.linalg.norm(H_po_line, axis=1))
    ax.plot(rho_line, safe_db(np.linalg.norm(H_po_line, axis=1) / h_ref0), "k-", lw=1.8, label="Dual-FPO (PO on Sub)")
    ax.plot(rho_line, safe_db(np.linalg.norm(H_gb_line, axis=1) / h_ref0), "r--", lw=1.4, label="Full-GBMA (GBMA on Sub)")
    ax.plot(rho_line, safe_db(np.linalg.norm(H_go_line, axis=1) / h_ref0), "b-.", lw=1.6, label="SBR (GO on Sub)")
    ax.set_xlabel("Main Reflector Radius $\\rho$ (m)")
    ax.set_ylabel("Normalized $|H_{inc}|$ on Main Reflector (dB)")
    ax.set_title("Main Reflector Illumination ($\\phi=0^\\circ$, Sub $D_{sub}=43.2\\lambda$)")
    ax.set_xlim(0, 5.0)
    ax.set_ylim(-20, 2)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower left", fontsize=9)

    ax = axes[1]
    ax.plot(th_p, safe_db(np.abs(co_fpo2[mpos])), "k-", lw=1.8, label="Dual-FPO (GRASP ref)")
    ax.plot(th_p, safe_db(np.abs(co_gbma2[mpos])), "r--", lw=1.4, label="Full-GBMA")
    ax.plot(th_p, safe_db(np.abs(co_sbr2[mpos])), "b-.", lw=1.4, label="SBR (GO-PO)")
    ax.set_xlabel("Elevation Angle $\\theta$ (deg)")
    ax.set_ylabel("Co-Pol Gain (dBi)")
    ax.set_title("Far-Field Pattern Comparison ($15\\,$GHz, $D=10\\,$m, $\\phi=0^\\circ$)")
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 65)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES_DIR / "sbr_vs_fpo_gbma_phi0.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"\n[绘图完成] 已保存 {out_png}")


if __name__ == "__main__":
    main()
