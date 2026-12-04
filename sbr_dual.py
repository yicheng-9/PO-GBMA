"""
sbr_dual.py
===========
面向轴对称卡塞格伦双反射面天线的 SBR（GO-PO）快速求解与对比模块：
- 副反射面（凸双曲面）：采用几何光学（GO）射线追踪 + 通用 3D 曲面波前曲率矩阵
  （Deschamps / Kouyoumjian-Pathak 散度因子）与理想导体（PEC）反射边界条件；
- 主反射面（抛物面）：在主面求积点上将入射 GO 磁场转为 PO 感应电流 J = 2 n × H^GO，
  再调用 FPO 远场积分计算远场方向图。
"""
from __future__ import annotations
import time
import numpy as np


def sbr_go_subreflector_to_main(feed, geom: dict, pos_main: np.ndarray):
    """
    对主面求积点 pos_main (M, 3) 执行精确 GO 射线追踪 (F2 -> 副面 r_s -> 主面 r_m)：
    返回 (E_go, H_go, lit_mask, cur_check_err)。
    """
    a_h, b_h, z0 = geom['a_h'], geom['b_h'], geom['z0_hyp']
    rho_sub_max = geom['rho_sub_max']
    F1 = np.array([0.0, 0.0, geom['z_F1']], dtype=float)
    F2 = np.array([0.0, 0.0, geom['z_F2']], dtype=float)
    feed_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    k = feed.k

    # 1. 射线 F1 -> r_m 与双曲面上叶求交（确定副面反射点 r_s）
    d_vec = pos_main - F1[None, :]
    r_m_F1 = np.linalg.norm(d_vec, axis=1)
    s_r = d_vec / r_m_F1[:, None]

    dz0 = F1[2] - z0
    inv_a2 = 1.0 / (a_h * a_h)
    inv_b2 = 1.0 / (b_h * b_h)
    A = (s_r[:, 2] ** 2) * inv_a2 - (s_r[:, 0] ** 2 + s_r[:, 1] ** 2) * inv_b2
    B = 2.0 * (dz0 * s_r[:, 2] * inv_a2)
    C = (dz0 * dz0) * inv_a2 - 1.0
    disc = np.maximum(B * B - 4.0 * A * C, 0.0)
    sq_disc = np.sqrt(disc)
    t1 = (-B - sq_disc) / (2.0 * A)
    t2 = (-B + sq_disc) / (2.0 * A)
    t_hit = np.where((t1 > 0.0) & ((t1 < t2) | (t2 <= 0.0)), t1, t2)

    r_s = F1[None, :] + t_hit[:, None] * s_r
    rho_s = np.hypot(r_s[:, 0], r_s[:, 1])
    lit = (t_hit > 0.0) & (r_s[:, 2] > z0) & (rho_s <= rho_sub_max + 1e-12)

    # 2. 副面反射点处的法向与主曲率（Deschamps / Kouyoumjian-Pathak 散度因子）
    sq = np.sqrt(1.0 + (rho_s ** 2) / (b_h * b_h))
    zp = (a_h * rho_s) / (b_h * b_h * sq)
    zpp = a_h / (b_h * b_h * (sq ** 3))
    sq_slope = np.sqrt(1.0 + zp * zp)

    rx = np.where(rho_s > 1e-12, r_s[:, 0] / np.maximum(rho_s, 1e-12), 1.0)
    ry = np.where(rho_s > 1e-12, r_s[:, 1] / np.maximum(rho_s, 1e-12), 0.0)
    n_hat = np.stack([zp * rx / sq_slope, zp * ry / sq_slope, -1.0 / sq_slope], axis=-1)

    kappa1 = zpp / (sq_slope ** 3)                      # 子午面主曲率 (>0, 凸面)
    kappa2 = a_h / (b_h * b_h * sq * sq_slope)          # 弧矢面主曲率 (>0, 凸面)

    v_i = r_s - F2[None, :]
    r_2 = np.linalg.norm(v_i, axis=1)
    s_i = v_i / r_2[:, None]
    cos_ti = np.einsum('ij,ij->i', -s_i, n_hat)

    # 轴对称入射面与主曲率面重合：
    # 1/rho1^r = 1/r_2 + 2*kappa1/cos(theta_i), 1/rho2^r = 1/r_2 + 2*kappa2*cos(theta_i)
    rho1_r = 1.0 / (1.0 / r_2 + 2.0 * kappa1 / cos_ti)
    rho2_r = 1.0 / (1.0 / r_2 + 2.0 * kappa2 * cos_ti)
    cur_err = (
        float(np.max(np.abs(rho1_r[lit] - t_hit[lit]))),
        float(np.max(np.abs(rho2_r[lit] - t_hit[lit]))),
    )

    # 3. 传播散度因子与相位因子
    s_prop = np.linalg.norm(pos_main - r_s, axis=1)
    df_go = np.sqrt((rho1_r * rho2_r) / ((rho1_r + s_prop) * (rho2_r + s_prop)))
    phase_prop = np.exp(-1j * k * s_prop)

    # 4. 馈源入射场在副面做 PEC 反射
    E_i, H_i = feed.fields(r_s, F2, feed_axis)
    E_r0 = -E_i + 2.0 * np.einsum('ij,ij->i', n_hat, E_i)[:, None] * n_hat
    H_r0 =  H_i - 2.0 * np.einsum('ij,ij->i', n_hat, H_i)[:, None] * n_hat

    factor = (df_go * phase_prop * lit.astype(float))[:, None]
    return E_r0 * factor, H_r0 * factor, lit, cur_err


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/working_dir/c_e4a0bb1e7b29ee10/user_uploaded_files/ttl=63d/user_uploaded')
    sys.path.insert(0, '/working_dir/c_e4a0bb1e7b29ee10/artifacts/file_generation/ttl=63d/output')

    from ticra_field import project_polarization, safe_db
    from feed_csp import ComplexGaussianFeed
    from mesh_parabolic import generate_parabolic_quadrature
    from fpo_solver import build_fpo_subdomains, compute_fpo_far_field
    from fpo_nearfield import compute_fpo_near_field_polar, compute_spillover
    from dual_reflector_main import (
        DualReflectorConfig, build_cassegrain_geometry,
        generate_hyperboloid_quadrature, grasp_po_grid_sizes,
    )
    from gbma_dual import HyperboloidReflector, SubreflectorGBMA, DualStageGBMAExpansion
    from gbma import compute_fpo_gbma_far_field

    cfg = DualReflectorConfig(save_cut=False)
    geom = build_cassegrain_geometry(cfg)
    feed = ComplexGaussianFeed(
        cfg.freq, edge_angle_deg=geom['theta_s_deg'],
        edge_taper_db=cfg.edge_taper_db, pol_angle_deg=cfg.feed_pol_deg,
    )
    focus_feed = np.array([0.0, 0.0, geom['z_F2']])
    feed_axis = np.array([0.0, 0.0, 1.0])

    theta_2 = np.linspace(-2.0, 2.0, 401)
    theta_35 = np.linspace(3.0, 5.0, 41)
    mrg = cfg.po_safety_margin

    # --- 主面网格（与 Dual-FPO 相同，保证无网格差异干扰）---
    auto_sub_po1, auto_sub_po2 = grasp_po_grid_sizes(geom['D_sub'], cfg.lam, geom['theta_m_deg'])
    sub_po1 = int(np.ceil(mrg * auto_sub_po1))
    sub_po2 = int(np.ceil(mrg * auto_sub_po2))

    auto_m_po1, auto_m_po2 = grasp_po_grid_sizes(geom['D_main'], cfg.lam, 2.0)
    sub_ripple_po1 = int(round(7.5 * (geom['D_sub'] / cfg.lam) * np.sin(np.deg2rad(geom['theta_m_deg']))))
    m_po1 = int(np.ceil(mrg * auto_m_po1 + sub_ripple_po1))
    m_po2 = max(int(np.ceil(mrg * auto_m_po2)), sub_po2)

    pos_main, norm_main, w_main, m_po1_eff = generate_parabolic_quadrature(
        geom['F_main'], geom['D_main'], N_radial=m_po1, N_azimuth=m_po2, mesh_mode='polar_ring'
    )

    # 1. SBR (副面 GO + 主面 FPO) - 相同主面网格
    t0 = time.perf_counter()
    E_go_main, H_go_main, lit_mask, (e1, e2) = sbr_go_subreflector_to_main(feed, geom, pos_main)
    t_sbr_curr = time.perf_counter() - t0
    p_sbr, sp_sbr = compute_spillover(E_go_main, H_go_main, norm_main, w_main, cfg.k)

    t1 = time.perf_counter()
    fpo_sbr = build_fpo_subdomains(
        pos_main, norm_main, w_main, H_go_main, cfg.k, geom['D_main'], n_sub=cfg.main_fpo_n_sub
    )
    E_sbr_2, _, _ = compute_fpo_far_field(fpo_sbr, theta_2, 0.0, oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier)
    E_sbr_35, _, _ = compute_fpo_far_field(fpo_sbr, theta_35, 0.0, oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier)
    t_sbr_ff = time.perf_counter() - t1

    # 1b. SBR 使用自身最简主面网格（因无副面绕射波纹，仅需 auto_m_po1/po2）
    t0b = time.perf_counter()
    pos_m_fast, norm_m_fast, w_m_fast, _ = generate_parabolic_quadrature(
        geom['F_main'], geom['D_main'],
        N_radial=int(np.ceil(mrg * auto_m_po1)),
        N_azimuth=int(np.ceil(mrg * auto_m_po2)),
        mesh_mode='polar_ring'
    )
    E_go_f, H_go_f, _, _ = sbr_go_subreflector_to_main(feed, geom, pos_m_fast)
    fpo_sbr_f = build_fpo_subdomains(
        pos_m_fast, norm_m_fast, w_m_fast, H_go_f, cfg.k, geom['D_main'], n_sub=cfg.main_fpo_n_sub
    )
    E_sbr_fast_2, _, _ = compute_fpo_far_field(fpo_sbr_f, theta_2, 0.0, oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier)
    t_sbr_fast = time.perf_counter() - t0b
    fast_diff = 20.0 * np.log10(np.max(np.abs(E_sbr_fast_2 - E_sbr_2)) / np.max(np.abs(E_sbr_2)) + 1e-30)

    print(f"[SBR 曲率自检] |rho1_r - r1|={e1:.2e} m, |rho2_r - r1|={e2:.2e} m")
    print(f"[SBR 同网格] M={len(w_main)}, GO电流 {t_sbr_curr*1e3:.1f} ms + FPO远场 {t_sbr_ff*1e3:.1f} ms = {(t_sbr_curr+t_sbr_ff):.3f} s")
    print(f"[SBR 精简网格] M={len(w_m_fast)} (PO1={int(np.ceil(mrg*auto_m_po1))}, PO2={int(np.ceil(mrg*auto_m_po2))}), 总耗时 {t_sbr_fast:.3f} s (与密网格差异 {fast_diff:.1f} dB)")
    print(f"[SBR Spillover] Main power = {p_sbr:.6f} ({sp_sbr:.4f} dB)")

    # 2. Dual-FPO 基准
    t0 = time.perf_counter()
    pos_sub, norm_sub, w_sub, _, _ = generate_hyperboloid_quadrature(
        geom['a_h'], geom['b_h'], geom['z0_hyp'], geom['rho_sub_max'], sub_po1, sub_po2
    )
    E_inc_sub, H_inc_sub = feed.fields(pos_sub, focus_feed, feed_axis)
    p_sub, sp_sub = compute_spillover(E_inc_sub, H_inc_sub, norm_sub, w_sub, cfg.k)
    fpo_sub = build_fpo_subdomains(pos_sub, norm_sub, w_sub, H_inc_sub, cfg.k, geom['D_sub'], n_sub=cfg.sub_fpo_n_sub)
    E_inc_main, H_inc_main, _ = compute_fpo_near_field_polar(
        fpo_sub, pos_main,
        z_func=lambda x, y: (x * x + y * y) / (4.0 * geom['F_main']),
        a_max=0.5 * geom['D_main'],
        return_E=True, return_H=True,
    )
    p_fpo, sp_fpo = compute_spillover(E_inc_main, H_inc_main, norm_main, w_main, cfg.k)
    fpo_main = build_fpo_subdomains(pos_main, norm_main, w_main, H_inc_main, cfg.k, geom['D_main'], n_sub=cfg.main_fpo_n_sub)
    E_fpo_2, _, _ = compute_fpo_far_field(fpo_main, theta_2, 0.0, oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier)
    E_fpo_35, _, _ = compute_fpo_far_field(fpo_main, theta_35, 0.0, oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier)
    t_fpo_tot = time.perf_counter() - t0
    print(f"[Dual-FPO] 总耗时 {t_fpo_tot:.2f} s | sub={p_sub:.6f} ({sp_sub:.4f} dB) | main={p_fpo:.6f} ({sp_fpo:.4f} dB)")

    # 3. Full-GBMA
    t0 = time.perf_counter()
    hyp_refl = HyperboloidReflector(
        geom['a_h'], geom['b_h'], geom['z0_hyp'], geom['rho_sub_max'], geom['z_F2'], geom['z_sub_rim']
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

    # 4. 对比远场与主面口径场
    co_fpo2, cx_fpo2 = project_polarization(E_fpo_2, theta_2, 0.0, cfg.pol_type)
    co_sbr2, cx_sbr2 = project_polarization(E_sbr_2, theta_2, 0.0, cfg.pol_type)
    co_gbma2, cx_gbma2 = project_polarization(E_gbma_2, theta_2, 0.0, cfg.pol_type)

    co_fpo35, _ = project_polarization(E_fpo_35, theta_35, 0.0, cfg.pol_type)
    co_sbr35, _ = project_polarization(E_sbr_35, theta_35, 0.0, cfg.pol_type)
    co_gbma35, _ = project_polarization(E_gbma_35, theta_35, 0.0, cfg.pol_type)

    pk_fpo = float(np.max(np.abs(co_fpo2)))
    pk_sbr = float(np.max(np.abs(co_sbr2)))
    pk_gbma = float(np.max(np.abs(co_gbma2)))

    print("\n=== [-2°, 2°] 综合指标对比 (参考基准: Dual-FPO) ===")
    print(f"Peak CO (dBi): Dual-FPO={safe_db(pk_fpo):.4f} | SBR={safe_db(pk_sbr):.4f} ({safe_db(pk_sbr)-safe_db(pk_fpo):+.4f} dB) | Full-GBMA={safe_db(pk_gbma):.4f} ({safe_db(pk_gbma)-safe_db(pk_fpo):+.4f} dB)")
    for name, co_t in [("SBR (GO-PO)", co_sbr2), ("Full-GBMA", co_gbma2)]:
        diff = np.abs(co_t - co_fpo2) / pk_fpo
        print(f"{name:14s}: Max rel err = {safe_db(np.max(diff)):6.2f} dB | RMS rel err = {safe_db(np.sqrt(np.mean(diff**2))):6.2f} dB")

    # 主面口径入射磁场 H 误差
    H_diff_n = np.linalg.norm(H_go_main - H_inc_main, axis=1)
    H_ref_n = np.linalg.norm(H_inc_main, axis=1)
    rms_H_pct = 100.0 * np.sqrt(np.sum(w_main * H_diff_n**2) / np.sum(w_main * H_ref_n**2))
    print(f"[主面入射场 H] SBR(GO) vs Dual-FPO(PO) 能量加权 RMS 误差 = {rms_H_pct:.2f}%")

    # 旁瓣对比
    mpos = theta_2 >= 0.0
    th_p = theta_2[mpos]
    db_f = safe_db(np.abs(co_fpo2[mpos]))
    db_s = safe_db(np.abs(co_sbr2[mpos]))
    db_g = safe_db(np.abs(co_gbma2[mpos]))
    sl_idx = [i for i in range(1, len(th_p)-1) if db_f[i] > db_f[i-1] and db_f[i] > db_f[i+1]]
    print("\n=== 旁瓣峰值对比 (theta > 0, phi = 0°) ===")
    print(f"{'SL#':>4s} {'theta(°)':>9s} {'Dual-FPO':>10s} {'SBR':>10s} {'SBR-FPO':>9s} {'Full-GBMA':>10s} {'GBMA-FPO':>9s}")
    for k_sl, idx in enumerate(sl_idx[:12], 1):
        w0, w1 = max(0, idx-3), min(len(th_p), idx+4)
        vf = db_f[idx]
        vs = np.max(db_s[w0:w1])
        vg = np.max(db_g[w0:w1])
        print(f"{k_sl:4d} {th_p[idx]:9.3f} {vf:10.2f} {vs:10.2f} {vs-vf:+9.2f} {vg:10.2f} {vg-vf:+9.2f}")

    print("\n=== [3.0°, 5.0°] 远旁瓣对比 (dBi) ===")
    for th_q in [3.0, 3.5, 4.0, 4.5, 4.8]:
        idx = int(np.argmin(np.abs(theta_35 - th_q)))
        vf = safe_db(np.abs(co_fpo35[idx]))
        vs = safe_db(np.abs(co_sbr35[idx]))
        vg = safe_db(np.abs(co_gbma35[idx]))
        print(f"theta={theta_35[idx]:4.2f}°: Dual-FPO={vf:7.2f} | SBR={vs:7.2f} ({vs-vf:+6.2f} dB) | Full-GBMA={vg:7.2f} ({vg-vf:+6.2f} dB)")

    # 5. 保存对比图 (主面径向照射波纹 + 远场方向图对比)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    rho_line = np.linspace(0.0, 0.5 * geom['D_main'], 250)
    pts_line = np.stack([rho_line, np.zeros_like(rho_line), rho_line**2 / (4.0 * geom['F_main'])], axis=-1)
    _, H_go_line, _, _ = sbr_go_subreflector_to_main(feed, geom, pts_line)
    _, H_po_line, _ = compute_fpo_near_field_polar(
        fpo_sub, pts_line,
        z_func=lambda x, y: (x * x + y * y) / (4.0 * geom['F_main']),
        a_max=0.5 * geom['D_main'], return_E=False, return_H=True,
    )
    _, H_gb_line = sub_gbma.scattered_near_field(pts_line)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # 左图：主面径向照射场幅度 |H_inc(rho)| (归一化 dB)
    ax = axes[0]
    h_ref0 = np.max(np.linalg.norm(H_po_line, axis=1))
    ax.plot(rho_line, safe_db(np.linalg.norm(H_po_line, axis=1) / h_ref0), 'k-', lw=1.8, label='Dual-FPO (PO on Sub)')
    ax.plot(rho_line, safe_db(np.linalg.norm(H_gb_line, axis=1) / h_ref0), 'r--', lw=1.4, label='Full-GBMA (GBMA on Sub)')
    ax.plot(rho_line, safe_db(np.linalg.norm(H_go_line, axis=1) / h_ref0), 'b-.', lw=1.6, label='SBR (GO on Sub)')
    ax.set_xlabel('Main Reflector Radius $\\rho$ (m)')
    ax.set_ylabel('Normalized $|H_{inc}|$ on Main Reflector (dB)')
    ax.set_title('Main Reflector Illumination ($\\phi=0^\\circ$, Sub $D_{sub}=43.2\\lambda$)')
    ax.set_xlim(0, 5.0)
    ax.set_ylim(-20, 2)
    ax.grid(True, alpha=0.35)
    ax.legend(loc='lower left', fontsize=9)

    # 右图：远场方向图 [0°, 2°]
    ax = axes[1]
    ax.plot(th_p, db_f, 'k-', lw=1.8, label='Dual-FPO (GRASP ref)')
    ax.plot(th_p, db_g, 'r--', lw=1.4, label='Full-GBMA')
    ax.plot(th_p, db_s, 'b-.', lw=1.4, label='SBR (GO-PO)')
    ax.set_xlabel('Elevation Angle $\\theta$ (deg)')
    ax.set_ylabel('Co-Pol Gain (dBi)')
    ax.set_title('Far-Field Pattern Comparison ($15\\,$GHz, $D=10\\,$m, $\\phi=0^\\circ$)')
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 65)
    ax.grid(True, alpha=0.35)
    ax.legend(loc='upper right', fontsize=9)

    plt.tight_layout()
    plt.savefig('sbr_vs_fpo_gbma_phi0.png', dpi=150)
    print("\n[绘图完成] 已保存 sbr_vs_fpo_gbma_phi0.png")