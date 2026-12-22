"""卡塞格伦双反射面天线远场求解与 GRASP 对标主入口（原 dual_reflector_main.py）。

运行方式：
    python scripts/run_dual_reflector.py
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np

from _bootstrap import CUTS_DUAL_DIR, GRASP_REF_DIR  # noqa: F401
from pogbma.core.ticra_field import (
    C0,
    project_polarization,
    safe_db,
    save_cut_file,
    save_combined_cut_file,
)
from pogbma.core.feed_csp import ComplexGaussianFeed, verify_feed_physics
from pogbma.core.surface import HyperboloidReflector
from pogbma.mesh.quadrature import (
    grasp_po_grid_sizes,
    generate_parabolic_quadrature,
    generate_hyperboloid_quadrature,
)
from pogbma.solvers.po.fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from pogbma.solvers.po.fpo_nearfield import (
    compute_po_near_field,
    prepare_fpo_near_field_polar,
    eval_fpo_near_field_polar,
    compute_spillover,
)
from pogbma.solvers.po.auto_converge import (
    build_nearfield_probe_points,
    auto_converge_subreflector_po,
    auto_converge_main_reflector_po,
)
from pogbma.solvers.gbma.farfield import compute_fpo_gbma_far_field
from pogbma.solvers.gbma.farfield_2d import compute_fpo_gbma_far_field_cuts
from pogbma.solvers.gbma.dual_stage import (
    build_cassegrain_geometry,
    subreflector_spatial_bandwidth_deg,
    SubreflectorGBMA,
    VirtualFeedGBExpansion,
    DualStageGBMAExpansion,
)
from pogbma.solvers.gbma.abcd_dual import DirectABCDDualGBMA
from pogbma.viz.cut_compare import print_grasp_comparison_report


@dataclass
class DualReflectorConfig:
    # ---- 算法开关 ----
    run_fpo: bool = True
    run_fpo_gbma: bool = False
    run_full_gbma: bool = True
    run_abcd_gbma: bool = False

    # ---- 双反射面几何与电参数 ----
    freq: float = 15.0e9
    D_main: float = 10.0
    f_over_D: float = 0.6
    foci_dist_rel: float = 0.5
    sub_eccentricity: float = 1.5
    edge_taper_db: float = -12.0
    feed_pol_deg: float = 0.0
    pol_type: str = "ludwig3"

    # ---- 远场扫描与输出切面 ----
    theta_scan_deg: tuple = (-5.0, 5.0, 1001)
    phi_list: tuple = (0.0,)
    save_cut: bool = True
    save_combined_cut: bool = False
    out_dir: Path = CUTS_DUAL_DIR
    grasp_ref_file: Path | None = GRASP_REF_DIR / "dual_grasp1.cut"

    # ---- GRASP §4.2.1.3.2 风格 PO 网格自动收敛（手动指定 sub_po/main_po > 0 时自动覆盖） ----
    po_auto_converge: bool = True
    po_field_accuracy_db: float = -80.0
    po_safety_margin: float = 1.0
    sub_po1: int = 0
    sub_po2: int = 0
    sub_gl_order: int = 3
    sub_fpo_n_sub: int = 8
    sub_to_main_k_rho: int = 0
    sub_to_main_k_phi: int = 0

    main_po1: int = 0
    main_po2: int = 0
    main_gl_order: int = 3
    main_fpo_n_sub: int = 8
    fpo_oversample: float = 2.5
    use_neumaier: bool = True

    # ---- Spillover 与自检开关 ----
    calc_spillover: bool = True
    verify_sub_to_main: bool = True
    run_self_check: bool = False

    # ---- 主面 FPO-GBMA 与副面 HP-HO-NF 参数 ----
    sub_gbma_w_spot_lam: float = 0.0
    sub_gbma_higher_order: bool = True
    sub_gbma_spacing_ratio: float = 0.85
    sub_gbma_cone_margin: float = 1.25
    sub_gbma_reg: float = 1e-10
    sub_gbma_match_mode: str = "J"
    gbma_w_scale: float = 1.25
    gbma_dtheta_factor: float = 0.80
    gbma_cone_margin: float = 1.15
    gbma_n_beams_min: int = 75
    gbma_reg: float = 1e-6
    gbma_main_mode: str = "hex_fft"  # "hex_fft" (0-CG 2D-FFT去卷积) | "local_sparse" (稀疏CG) | "farfield"
    gbma_fft_defect_corr: bool = False
    gbma_dual_pol: bool = True
    gbma_match_mode: str = "H"
    gbma_theta_nyq_deg: float = 0.0
    fpo_gbma_cheb_nodes: int = 0
    full_gbma_interp_k_rho: int = 0
    full_gbma_interp_k_phi: int = 0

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
    print(f"{label:<12}φ={phi:<6g}{peak_co:>12.2f}{peak_cx:>12.2f}"
          f"{theta_scan[i_cx]:>10.2f}{xpd_worst:>12.2f}"
          f"{max_e:>13.3e}{max_h:>13.3e}")

    if save_cut:
        save_cut_file(out_dir / f"{prefix}_CO_phi{phi:g}.cut", theta_scan, E1, None, phi_deg=phi)
        save_cut_file(out_dir / f"{prefix}_CX_phi{phi:g}.cut", theta_scan, E2, None, phi_deg=phi)
    return E_far, E1, E2


def run_dual_analysis(cfg: DualReflectorConfig):
    geom = build_cassegrain_geometry(
        cfg.D_main, cfg.f_over_D, cfg.foci_dist_rel, cfg.sub_eccentricity
    )
    feed = ComplexGaussianFeed(
        cfg.freq, edge_angle_deg=geom["theta_s_deg"],
        edge_taper_db=cfg.edge_taper_db, pol_angle_deg=cfg.feed_pol_deg,
    )
    focus_feed = np.array([0.0, 0.0, geom["z_F2"]])
    feed_axis = np.array([0.0, 0.0, 1.0])

    if cfg.run_self_check:
        verify_feed_physics(feed, focus_feed, feed_axis)

    print(f"双反射面配置: f={cfg.freq/1e9:g} GHz (λ={cfg.lam*1e3:.3f} mm), "
          f"主面 D={geom['D_main']:g} m ({geom['D_main']/cfg.lam:.2f}λ), F={geom['F_main']:g} m, "
          f"副面 e={geom['e_sub']:g}, D_sub={geom['D_sub']:.3f} m ({geom['D_sub']/cfg.lam:.1f}λ), "
          f"F_eq={geom['F_eq']:g} m, θ_s={geom['theta_s_deg']:.3f}°")

    # 1. Task 1: 副面 PO 网格（默认 GRASP 风格自动收敛）与电流
    t0 = time.perf_counter()
    z_main = lambda x, y: (x * x + y * y) / (4.0 * geom["F_main"])
    mrg = max(1.0, float(cfg.po_safety_margin))
    use_auto_sub = bool(cfg.po_auto_converge and cfg.sub_po1 <= 0 and cfg.sub_po2 <= 0)
    if use_auto_sub:
        nf_probes = build_nearfield_probe_points(z_main, 0.5 * geom["D_main"])
        res_sub = auto_converge_subreflector_po(
            feed,
            lambda p1, p2: generate_hyperboloid_quadrature(
                geom["a_h"], geom["b_h"], geom["z0_hyp"], geom["rho_sub_max"],
                po1=p1, po2=p2, gl_order=cfg.sub_gl_order,
            ),
            nf_probes, focus_feed, feed_axis,
            geom["D_sub"], geom["theta_m_deg"],
            field_accuracy_db=cfg.po_field_accuracy_db,
        )
        pos_sub, norm_sub, w_sub, E_inc_sub, H_inc_sub, sub_nr_eff, sub_na_eff = res_sub["payload"]
        sub_po1, sub_po2 = res_sub["po1"], res_sub["po2"]
        sub_mode_tag = f"自动收敛 tol={cfg.po_field_accuracy_db:g}dB, {res_sub['n_evals']}次试算"
    else:
        auto_sub_po1, auto_sub_po2 = grasp_po_grid_sizes(geom["D_sub"], cfg.lam, geom["theta_m_deg"])
        sub_po1 = cfg.sub_po1 if cfg.sub_po1 > 0 else int(np.ceil(mrg * auto_sub_po1))
        sub_po2 = cfg.sub_po2 if cfg.sub_po2 > 0 else int(np.ceil(mrg * auto_sub_po2))
        pos_sub, norm_sub, w_sub, sub_nr_eff, sub_na_eff = generate_hyperboloid_quadrature(
            geom["a_h"], geom["b_h"], geom["z0_hyp"], geom["rho_sub_max"],
            po1=sub_po1, po2=sub_po2, gl_order=cfg.sub_gl_order,
        )
        E_inc_sub, H_inc_sub = feed.fields(pos_sub, focus_feed, feed_axis)
        sub_mode_tag = "固定/公式网格"

    fpo_sub = build_fpo_subdomains(
        pos_sub, norm_sub, w_sub, H_inc_sub, cfg.k, geom["D_sub"], n_sub=cfg.sub_fpo_n_sub
    )
    dt_task1 = time.perf_counter() - t0
    print(f"\n[Task 1 副面电流 ({sub_mode_tag})] PO1={sub_nr_eff}, PO2={sub_na_eff} -> M_sub={len(w_sub)} 点 "
          f"(子域 {fpo_sub['n_sub_active']} 个), 耗时 {dt_task1:.3f} s")
    if cfg.calc_spillover:
        p_sub, sp_sub = compute_spillover(E_inc_sub, H_inc_sub, norm_sub, w_sub, cfg.k)
        print(f"                  Relative power hitting subreflector: {p_sub:.6f}  |  Spillover: {sp_sub:.4f} dB")

    theta_scan = np.linspace(*cfg.theta_scan_deg)
    theta_max_scan = float(np.max(np.abs(theta_scan)))
    header = (f"\n{'算法':<12}{'切面':<8}{'CO峰(dBi)':>12}{'CX峰(dBi)':>12}"
              f"{'CX峰θ(°)':>10}{'主瓣XPD(dB)':>12}{'max|E_far|':>13}{'max|H_far|':>13}")

    # 2. Task 2 & 3: 两级极坐标 FPO 级联（一次性粗包络缓存 + 主面 PO 自动收敛）
    fpo_results = {}
    if cfg.run_fpo:
        t0 = time.perf_counter()
        nf_cache = prepare_fpo_near_field_polar(
            fpo_sub, z_main, 0.5 * geom["D_main"],
            k_rho=cfg.sub_to_main_k_rho, k_phi=cfg.sub_to_main_k_phi,
            return_E=cfg.calc_spillover, return_H=True,
        )
        kr, kp = nf_cache["k_rho"], nf_cache["k_phi"]

        use_auto_main = bool(cfg.po_auto_converge and cfg.main_po1 <= 0 and cfg.main_po2 <= 0)
        if use_auto_main:
            res_main = auto_converge_main_reflector_po(
                nf_cache,
                lambda p1, p2: generate_parabolic_quadrature(
                    geom["F_main"], geom["D_main"],
                    N_radial=p1, N_azimuth=p2, mesh_mode="polar_ring",
                ),
                theta_max_deg=theta_max_scan,
                D_main=geom["D_main"], lam=cfg.lam,
                field_accuracy_db=cfg.po_field_accuracy_db,
                phi_list=cfg.phi_list,
            )
            pos_main, norm_main, w_main, H_inc_main, m_po1_eff, m_po2 = res_main["payload"]
            E_inc_main = (
                eval_fpo_near_field_polar(nf_cache, pos_main, return_E=True, return_H=False)[0]
                if cfg.calc_spillover else None
            )
            main_mode_tag = f"自动收敛 tol={cfg.po_field_accuracy_db:g}dB, {res_main['n_evals']}次试算"
        else:
            auto_m_po1, auto_m_po2 = grasp_po_grid_sizes(geom["D_main"], cfg.lam, theta_max_scan)
            sub_ripple_po1 = int(round(7.5 * (geom["D_sub"] / cfg.lam) * np.sin(np.deg2rad(geom["theta_m_deg"]))))
            m_po1 = cfg.main_po1 if cfg.main_po1 > 0 else int(np.ceil(mrg * auto_m_po1 + sub_ripple_po1))
            m_po2 = cfg.main_po2 if cfg.main_po2 > 0 else max(int(np.ceil(mrg * auto_m_po2)), sub_po2)
            pos_main, norm_main, w_main, m_po1_eff = generate_parabolic_quadrature(
                geom["F_main"], geom["D_main"],
                N_radial=m_po1, N_azimuth=m_po2,
                mesh_mode="polar_ring",
            )
            E_inc_main, H_inc_main = eval_fpo_near_field_polar(
                nf_cache, pos_main, return_E=cfg.calc_spillover, return_H=True,
            )
            main_mode_tag = "固定/公式网格"
        dt_task2 = time.perf_counter() - t0
        print(f"\n[Task 2 主面电流 (近场 FPO, {main_mode_tag})] PO1={m_po1_eff}, PO2={m_po2} "
              f"-> M_main={len(w_main)} 点, 粗网格 {kr}×{kp}={kr*kp} 点, 耗时 {dt_task2:.2f} s")
        if cfg.calc_spillover:
            p_main, sp_main = compute_spillover(E_inc_main, H_inc_main, norm_main, w_main, cfg.k)
            print(f"                  Relative power hitting main reflector: {p_main:.6f}  |  Spillover: {sp_main:.4f} dB")

        if cfg.verify_sub_to_main:
            r_chk = np.linspace(0.0, 0.5 * geom["D_main"], 11)
            phi_chk = np.deg2rad(23.0)
            pts_chk = np.stack([r_chk * np.cos(phi_chk), r_chk * np.sin(phi_chk), r_chk ** 2 / (4.0 * geom["F_main"])], axis=-1)
            _, H_chk_po = compute_po_near_field(
                pos_sub, norm_sub, w_sub, H_inc_sub, cfg.k, pts_chk, return_E=False, return_H=True
            )
            _, H_chk_fpo = eval_fpo_near_field_polar(nf_cache, pts_chk, return_E=False, return_H=True)
            err_s2m = 20.0 * np.log10(
                np.max(np.abs(H_chk_fpo - H_chk_po)) / np.max(np.abs(H_chk_po)) + 1e-30
            )
            print(f"                  [精度自检] 极坐标 2D 近场 FPO vs 直接近场 PO 误差 = {err_s2m:.1f} dB")

        t1 = time.perf_counter()
        fpo_main = build_fpo_subdomains(
            pos_main, norm_main, w_main, H_inc_main, cfg.k, geom["D_main"], n_sub=cfg.main_fpo_n_sub
        )
        print(header)
        k_ff = 0
        combined_cuts = []
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far, k_ff = compute_fpo_far_field(
                fpo_main, theta_scan, phi,
                oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier,
            )
            res = _summarize_cut(
                "Dual-FPO", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "Dual_FPO", cfg.save_cut, cfg.out_dir,
            )
            fpo_results[phi] = res
            combined_cuts.append({"theta": theta_scan, "phi": phi, "e1": res[1], "e2": res[2]})
        if cfg.save_combined_cut:
            save_combined_cut_file(cfg.out_dir / "Dual_FPO_combined.cut", combined_cuts)
        dt_task3 = time.perf_counter() - t1
        print(f"[Task 3 主面远场 FPO] 耗时 {dt_task3:.3f} s (Chebyshev 节点 K={k_ff}/{len(theta_scan)})")
        print(f"[Dual-FPO 总耗时] {dt_task1 + dt_task2 + dt_task3:.2f} s")

    # 3. 混合模式（副面近场 FPO + 主面 FPO-GBMA）
    if cfg.run_fpo_gbma:
        t0 = time.perf_counter()
        v_exp = VirtualFeedGBExpansion(cfg, geom, fpo_sub, feed, dual_pol=cfg.gbma_dual_pol)
        dt_exp = time.perf_counter() - t0
        n_in = sum(1 for b in v_exp.beams if b.inside)
        print(f"\n[双反 FPO-GBMA] 虚源复 GB 展开: M={len(v_exp.beams)} (口径内 {n_in}/{len(v_exp.beams)}), "
              f"测试点 {v_exp.n_test}, Δθ={v_exp.dtheta_deg:.2f}°, LSQ残差={v_exp.lsq_rel_err:.2e}, "
              f"展开耗时 {dt_exp:.2f} s")

        t1 = time.perf_counter()
        print(header)
        k_used = 0
        max_rel = 0.0
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far, k_used = compute_fpo_gbma_far_field(
                v_exp, theta_scan, phi, n_cheb_nodes=cfg.fpo_gbma_cheb_nodes
            )
            _summarize_cut(
                "Dual-FPOGBMA", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "Dual_FPO_GBMA", cfg.save_cut, cfg.out_dir,
            )
            if phi in fpo_results:
                E_ref = fpo_results[phi][0]
                rel = np.max(np.abs(E_far - E_ref)) / np.max(np.abs(E_ref))
                max_rel = max(max_rel, float(rel))
        dt_gb = time.perf_counter() - t1
        msg = f"[双反 FPO-GBMA] 主面远场耗时 {dt_gb*1e3:.1f} ms (Chebyshev 节点 K={k_used}/{len(theta_scan)}"
        if fpo_results:
            msg += f", 相对 Dual-FPO 最大误差 {max_rel:.2e} = {20*np.log10(max(max_rel,1e-30)):.1f} dB"
        print(msg + ")")

    # 4. 双级全 GBMA
    if cfg.run_full_gbma:
        t0 = time.perf_counter()
        hyp_refl = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        sub_gbma = SubreflectorGBMA(
            feed, hyp_refl,
            w_spot_lam=cfg.sub_gbma_w_spot_lam,
            spacing_ratio=cfg.sub_gbma_spacing_ratio if cfg.sub_gbma_higher_order else 0.90,
            cone_margin=cfg.sub_gbma_cone_margin if cfg.sub_gbma_higher_order else cfg.gbma_cone_margin,
            reg=cfg.sub_gbma_reg if cfg.sub_gbma_higher_order else cfg.gbma_reg,
            dual_pol=cfg.gbma_dual_pol,
            match_mode=cfg.sub_gbma_match_mode if cfg.sub_gbma_higher_order else cfg.gbma_match_mode,
            higher_order=cfg.sub_gbma_higher_order,
        )
        dt_s1 = time.perf_counter() - t0

        t1 = time.perf_counter()
        th_sub_bw = subreflector_spatial_bandwidth_deg(geom, spacing_ratio=0.80, alias_tol_db=-35.0)
        if cfg.gbma_theta_nyq_deg > 0:
            th_nyq_auto = float(cfg.gbma_theta_nyq_deg)
            sr_auto = 0.90
        else:
            th_scan_req = max(2.0, 1.10 * theta_max_scan)
            th_nyq_auto = min(th_scan_req, th_sub_bw)
            # 当扫角超过副面物理带宽上限（跨周期栅瓣区）时，将重叠比收紧至 0.80 压低寄生栅瓣至 -179 dB
            sr_auto = 0.80 if th_scan_req > th_sub_bw else 0.90
        dual_gb = DualStageGBMAExpansion(
            sub_gbma, geom, feed,
            main_w_scale=cfg.gbma_w_scale,
            main_dtheta_factor=cfg.gbma_dtheta_factor,
            cone_margin=cfg.gbma_cone_margin,
            n_beams_min=cfg.gbma_n_beams_min,
            reg=cfg.gbma_reg,
            interp_k_rho=cfg.full_gbma_interp_k_rho,
            interp_k_phi=cfg.full_gbma_interp_k_phi,
            main_mode=cfg.gbma_main_mode,
            theta_nyq_deg=th_nyq_auto,
            spacing_ratio=sr_auto,
            fft_defect_corr=cfg.gbma_fft_defect_corr,
            dual_pol=cfg.gbma_dual_pol,
            match_mode=cfg.gbma_match_mode,
        )
        dt_s2 = time.perf_counter() - t1

        pol_tag = f"双极化-{cfg.gbma_match_mode}" if cfg.gbma_dual_pol else "单极化标量"
        ho_tag = ", HP-HO-NF" if sub_gbma.higher_order else ""
        print(f"\n[双级全 GBMA ({pol_tag}{ho_tag})] Stage1 副面 GBMA: M_sub={len(sub_gbma.beams)} (w_spot={sub_gbma.w_spot*1e3:.1f}mm, "
              f"LSQ={sub_gbma.lsq_rel_err:.2e}, {dt_s1*1e3:.0f} ms)")
        if dual_gb.main_mode == "hex_fft" and dual_gb.fft_shape is not None:
            solve_tag = f"FFT={dual_gb.fft_shape[0]}×{dual_gb.fft_shape[1]} ({dual_gb.fft_time_ms:.1f}ms, 0 CG)"
        else:
            solve_tag = f"nnz/行={dual_gb.nnz_per_row:.0f}, CG={dual_gb.cg_iters}步"
        print(f"              Stage2 主面展开 [{dual_gb.main_mode}]: M_main={len(dual_gb.beams)} "
              f"(w={dual_gb.w_refl*1e3:.1f}mm, θ_Nyq={dual_gb.theta_nyq_deg:.2f}°, "
              f"极插值={dual_gb.interp_k_rho}×{dual_gb.interp_k_phi} [副面粗点 {dual_gb.sub_k_rho_beam}×{dual_gb.interp_k_phi}], "
              f"{solve_tag}, "
              f"LSQ={dual_gb.lsq_rel_err:.2e}, CX/CO={dual_gb.cx_power_ratio_db:.1f} dB, {dt_s2:.2f} s)")

        t2 = time.perf_counter()
        print(header)
        k_used = 0
        max_rel = 0.0
        combined_cuts = []
        if len(cfg.phi_list) >= 12 and int(cfg.fpo_gbma_cheb_nodes) <= 0:
            cuts_map, cut_info = compute_fpo_gbma_far_field_cuts(
                dual_gb, theta_scan, cfg.phi_list, mode="auto",
            )
            k_used = cut_info.get("K_edge_2d", (0, 0))[0] if cut_info.get("mode") == "2d" else cut_info.get("K_1d", 0)
            for phi in cfg.phi_list:
                phi = float(phi)
                E_far, H_far = cuts_map[phi]
                res = _summarize_cut(
                    "Full-GBMA", phi, theta_scan, E_far, H_far,
                    cfg.pol_type, "Dual_Full_GBMA", cfg.save_cut, cfg.out_dir,
                )
                combined_cuts.append({"theta": theta_scan, "phi": phi, "e1": res[1], "e2": res[2]})
                if phi in fpo_results:
                    E_ref = fpo_results[phi][0]
                    rel = np.max(np.abs(E_far - E_ref)) / np.max(np.abs(E_ref))
                    max_rel = max(max_rel, float(rel))
        else:
            for phi in cfg.phi_list:
                phi = float(phi)
                E_far, H_far, k_used = compute_fpo_gbma_far_field(
                    dual_gb, theta_scan, phi, n_cheb_nodes=cfg.fpo_gbma_cheb_nodes
                )
                res = _summarize_cut(
                    "Full-GBMA", phi, theta_scan, E_far, H_far,
                    cfg.pol_type, "Dual_Full_GBMA", cfg.save_cut, cfg.out_dir,
                )
                combined_cuts.append({"theta": theta_scan, "phi": phi, "e1": res[1], "e2": res[2]})
                if phi in fpo_results:
                    E_ref = fpo_results[phi][0]
                    rel = np.max(np.abs(E_far - E_ref)) / np.max(np.abs(E_ref))
                    max_rel = max(max_rel, float(rel))
        if cfg.save_combined_cut:
            save_combined_cut_file(cfg.out_dir / "Dual_Full_GBMA_combined.cut", combined_cuts)
        dt_ff = time.perf_counter() - t2
        bs = dual_gb.batch_solver
        if getattr(bs, "last_n_interior", 0) > 0:
            lr_tag = f" [LR r={bs.last_int_rank}]" if getattr(bs, "last_int_lowrank", False) else ""
            k_tag = (f"K_int={bs.last_k_int}×{bs.last_n_interior}{lr_tag} / "
                     f"K_edge={k_used}×{bs.M - bs.last_n_interior}, N={len(theta_scan)}")
        else:
            k_tag = f"K={k_used}/{len(theta_scan)}"
        msg = (f"[双级全 GBMA] 主面远场 {dt_ff*1e3:.1f} ms ({k_tag}), "
               f"全链路总耗时 {dt_s1 + dt_s2 + dt_ff:.2f} s")
        if fpo_results:
            msg += f", 相对 Dual-FPO 最大误差 {max_rel:.2e} = {20*np.log10(max(max_rel,1e-30)):.1f} dB"
        print(msg)

    # 4.5 直接波束追踪 GBMA（3D 像散 ABCD 曲率映射，零级间重展开）
    if cfg.run_abcd_gbma:
        t0 = time.perf_counter()
        abcd_gb = DirectABCDDualGBMA(
            feed, geom,
            feed_mode="local",
            w_spot_lam=cfg.sub_gbma_w_spot_lam,
            cone_margin=cfg.gbma_cone_margin,
            reg=1e-8,
            dual_pol=cfg.gbma_dual_pol,
            match_mode=cfg.gbma_match_mode,
            sub_truncation="hard",
        )
        dt_ab_b = time.perf_counter() - t0
        print(f"\n[直接波束追踪 ABCD-GBMA (零重展开)] 追踪波束 M={len(abcd_gb.beams)} "
              f"(副面 w={abcd_gb.w_sub*1e3:.1f}mm -> 主面 w∈[{abcd_gb.w_main_min:.2f},{abcd_gb.w_main_max:.2f}]m, "
              f"虚焦点射线误差={abcd_gb.deschamps_ray_err:.1e} m, 构建耗时 {dt_ab_b*1e3:.0f} ms)")

        t1 = time.perf_counter()
        print(header)
        k_ab = 0
        max_rel_ab = 0.0
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far, k_ab = compute_fpo_gbma_far_field(
                abcd_gb, theta_scan, phi, n_cheb_nodes=cfg.fpo_gbma_cheb_nodes
            )
            _summarize_cut(
                "ABCD-GBMA", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "Dual_ABCD_GBMA", cfg.save_cut, cfg.out_dir,
            )
            if phi in fpo_results:
                E_ref = fpo_results[phi][0]
                rel = np.max(np.abs(E_far - E_ref)) / np.max(np.abs(E_ref))
                max_rel_ab = max(max_rel_ab, float(rel))
        dt_ab_ff = time.perf_counter() - t1
        msg_ab = (f"[直接波束追踪 ABCD-GBMA] 主面远场 {dt_ab_ff*1e3:.1f} ms (K={k_ab}/{len(theta_scan)}), "
                  f"全链路总耗时 {dt_ab_b + dt_ab_ff:.2f} s")
        if fpo_results:
            msg_ab += f", 相对 Dual-FPO 最大误差 {max_rel_ab:.2e} = {20*np.log10(max(max_rel_ab,1e-30)):.1f} dB"
        print(msg_ab)

    # 5. 若存在 GRASP 参考文件，自动打印定量对标报表
    if cfg.save_cut and cfg.grasp_ref_file and Path(cfg.grasp_ref_file).exists():
        items = []
        if cfg.run_fpo:
            items.append(("Dual-FPO", cfg.out_dir / "Dual_FPO_CO_phi0.cut"))
        if cfg.run_fpo_gbma:
            items.append(("Dual-FPO-GBMA", cfg.out_dir / "Dual_FPO_GBMA_CO_phi0.cut"))
        if cfg.run_full_gbma:
            items.append(("Full-GBMA", cfg.out_dir / "Dual_Full_GBMA_CO_phi0.cut"))
        if cfg.run_abcd_gbma:
            items.append(("ABCD-GBMA", cfg.out_dir / "Dual_ABCD_GBMA_CO_phi0.cut"))
        if items:
            print_grasp_comparison_report(cfg.grasp_ref_file, items, phi_deg=0.0, theta_window=(-2.0, 2.0))
            if theta_max_scan >= 4.0:
                print_grasp_comparison_report(cfg.grasp_ref_file, items, phi_deg=0.0, theta_window=(-5.0, 5.0))


if __name__ == "__main__":
    run_dual_analysis(DualReflectorConfig())
