"""50 GHz 毫米波零遮挡偏馈卡塞格伦双反射面：Dual-FPO vs Full-GBMA V2 基准验证、.cut 导出与对比绘图。

运行方式：
    python scripts/run_offset_dual_50ghz.py --no-show
    python scripts/run_offset_dual_50ghz.py --k-phi 32 --no-show
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import time
import numpy as np

from _bootstrap import CUTS_OFFSET_DUAL_DIR, FIGURES_DIR  # noqa: F401
from pogbma.core.coordinates import CoordinateFrame
from pogbma.core.feed_csp import ComplexGaussianFeed
from pogbma.core.surface import ParabolicReflector, HyperboloidReflector
from pogbma.core.ticra_field import (
    C0,
    project_polarization,
    safe_db,
    save_cut_file,
    save_combined_cut_file,
)
from pogbma.mesh.quadrature import generate_surface_quadrature, generate_parabolic_quadrature
from pogbma.solvers.po.fpo_solver import (
    build_fpo_subdomains,
    compute_fpo_far_field,
    _chebyshev_barycentric_matrix,
)
from pogbma.solvers.po.fpo_nearfield import (
    compute_po_near_field,
    compute_spillover,
    prepare_fpo_near_field_polar,
    eval_fpo_near_field_polar,
    _periodic_trig_interp_matrix,
)
from pogbma.solvers.po.auto_converge import (
    build_nearfield_probe_points,
    auto_converge_subreflector_po,
    auto_converge_main_reflector_po,
)
from pogbma.solvers.gbma.dual_stage import SubreflectorGBMA
from pogbma.solvers.gbma.virtual_aux import _hex_disk_xy, analytically_shift_beams_to_surface
from pogbma.solvers.gbma.vector_expand import (
    build_beam_pol_basis,
    fit_hex_fft_vector_gb_beams,
    apply_hex_fft_curved_defect_correction,
)
from pogbma.solvers.gbma.farfield_2d import compute_fpo_gbma_far_field_cuts
from pogbma.solvers.gbma import gb_farfield as gff


@dataclass
class OffsetDual50GHzConfig:
    freq: float = 50.0e9
    D_main: float = 3.0
    F_main: float = 2.4
    ox_main: float = 2.05
    e_sub: float = 2.2
    two_c: float = 1.00
    sub_tilt_deg: float = 15.0
    sub_oversize: float = 1.02
    edge_taper_db: float = -12.0
    pol_angle_deg: float = 90.0  # y 极化

    theta_max_deg: float = 5.0
    n_theta: int = 501
    phi_cuts: tuple[float, ...] = (0.0, 45.0, 90.0)

    po_field_accuracy_db: float = -80.0
    gbma_k_phi: int = 32
    gbma_defect_corr: bool = False
    gbma_spacing_ratio: float = 0.90
    gbma_fft_reg: float = 1e-4
    verify_fpo_nf: bool = True


def build_offset_cassegrain_system(cfg: OffsetDual50GHzConfig) -> dict:
    """构建零遮挡 50 GHz 偏馈卡塞格伦双反射面几何与弯曲主面闭式物理带宽参数。"""
    lam = C0 / float(cfg.freq)
    a_main = 0.5 * float(cfg.D_main)
    main_refl = ParabolicReflector(F=cfg.F_main, D=cfg.D_main, offset_x=cfg.ox_main, offset_y=0.0)
    F1 = main_refl.focus()

    c_h = 0.5 * float(cfg.two_c)
    a_h = c_h / float(cfg.e_sub)
    b_h = float(np.sqrt(c_h * c_h - a_h * a_h))
    beta = np.deg2rad(float(cfg.sub_tilt_deg))
    z_hyp = np.array([-np.sin(beta), 0.0, np.cos(beta)], dtype=float)
    x_hyp = np.array([np.cos(beta), 0.0, np.sin(beta)], dtype=float)
    y_hyp = np.array([0.0, 1.0, 0.0], dtype=float)
    O_hyp = F1 - c_h * z_hyp
    frame_hyp = CoordinateFrame.from_axes(O_hyp, x_hyp, y_hyp, z_hyp)

    # 精确由 F1 -> 主面边缘射线与双曲面交线锁定偏馈副面圆心与半径
    hyp_tmp = HyperboloidReflector(a_h=a_h, b_h=b_h, z0=0.0, rho_max=5.0, z_F2=-c_h, frame=frame_hyp)
    rim_main = main_refl.rim(120)
    dirs_m = rim_main - F1[None, :]
    dirs_m /= np.linalg.norm(dirs_m, axis=1, keepdims=True)
    hits_sub, _, _ = hyp_tmp.hit_rays_batch(F1, dirs_m, allow_negative=False)
    hits_loc = frame_hyp.point_to_local(hits_sub)
    ox_sub = 0.5 * (float(hits_loc[:, 0].min()) + float(hits_loc[:, 0].max()))
    oy_sub = 0.5 * (float(hits_loc[:, 1].min()) + float(hits_loc[:, 1].max()))
    r_sub_tight = float(np.max(np.hypot(hits_loc[:, 0] - ox_sub, hits_loc[:, 1] - oy_sub)))
    rho_sub = float(cfg.sub_oversize) * r_sub_tight

    hyp_refl = HyperboloidReflector(
        a_h=a_h, b_h=b_h, z0=0.0, rho_max=rho_sub, z_F2=-c_h,
        offset_x=ox_sub, offset_y=oy_sub, frame=frame_hyp,
    )
    F2 = hyp_refl.focus()
    sub_center = hyp_refl.center()
    feed_axis = sub_center - F2
    feed_axis /= np.linalg.norm(feed_axis)

    theta_sub_rim_deg = float(np.rad2deg(hyp_refl.theta_extent(F2, feed_axis)))
    feed = ComplexGaussianFeed(
        freq=cfg.freq,
        edge_angle_deg=theta_sub_rim_deg,
        edge_taper_db=cfg.edge_taper_db,
        pol_angle_deg=cfg.pol_angle_deg,
    )

    rim_sub_glob = hyp_refl.rim(180)
    clearance = (cfg.ox_main - a_main) - float(rim_sub_glob[:, 0].max())

    # 弯曲偏馈主面精确横向空间频率上限 theta_geo_max 与泊松求和闭式 1D 采样角 theta_nyq_req
    rr = np.linspace(0.0, a_main, 25)
    pp = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    RR, PP = np.meshgrid(rr, pp, indexing="ij")
    xm = cfg.ox_main + RR * np.cos(PP)
    ym = RR * np.sin(PP)
    zm = (xm * xm + ym * ym) / (4.0 * cfg.F_main)
    gx_f = (xm / (2.0 * cfg.F_main)).ravel()
    gy_f = (ym / (2.0 * cfg.F_main)).ravel()
    r_m_pts = np.stack([xm.ravel(), ym.ravel(), zm.ravel()], axis=-1)
    dW = r_m_pts - F1[None, :]
    uW = dW / np.linalg.norm(dW, axis=1, keepdims=True)
    kw_x = uW[:, 0] + uW[:, 2] * gx_f
    kw_y = uW[:, 1] + uW[:, 2] * gy_f
    sin_geo_max = 0.0
    for r_s in np.vstack([rim_sub_glob[::10], sub_center[None, :]]):
        ds = r_m_pts - r_s[None, :]
        us = ds / np.linalg.norm(ds, axis=1, keepdims=True)
        kx = (us[:, 0] + us[:, 2] * gx_f) - kw_x
        ky = (us[:, 1] + us[:, 2] * gy_f) - kw_y
        sin_geo_max = max(sin_geo_max, float(np.max(np.hypot(kx, ky))))
    th_geo_max_deg = float(np.rad2deg(np.arcsin(min(sin_geo_max, 0.95))))

    alpha_bw = 0.80
    ln_inv_tol = 35.0 * np.log(10.0) / 20.0
    sin_nyq_req = (np.sqrt(3.0) / 2.0) * sin_geo_max / (
        1.0 - (3.0 * alpha_bw * alpha_bw / (4.0 * np.pi ** 2)) * ln_inv_tol
    )
    th_nyq_req_deg = float(np.rad2deg(np.arcsin(min(sin_nyq_req, 0.95))))

    return {
        "lam": lam, "k": feed.k, "a_main": a_main,
        "main_refl": main_refl, "hyp_refl": hyp_refl, "feed": feed,
        "F1": F1, "F2": F2, "feed_axis": feed_axis, "sub_center": sub_center,
        "theta_sub_rim_deg": theta_sub_rim_deg, "clearance": clearance,
        "th_geo_max_deg": th_geo_max_deg, "th_nyq_req_deg": th_nyq_req_deg,
    }


def _extract_co_cx(E_far: np.ndarray, th_deg: np.ndarray, phi_deg: float, pol_angle_deg: float):
    """返回标准 (CO, CX) 复场分量（pol_angle_deg=90° 时 CO=E_y, CX=E_x）。"""
    e1, e2 = project_polarization(E_far, th_deg, phi_deg, kind="ludwig3")
    if abs((pol_angle_deg % 180.0) - 90.0) < 1e-3:
        return e2, e1
    return e1, e2


def compute_cut_metrics(co_t, cx_t, co_r, cx_r, th_deg: np.ndarray, band_deg: float) -> dict:
    m = np.abs(th_deg) <= float(band_deg) + 1e-12
    pk_co = float(np.max(np.abs(co_r)))
    pk_cx = float(np.max(np.abs(cx_r[m])))
    return {
        "co_pk_ref_dbi": float(20.0 * np.log10(max(pk_co, 1e-30))),
        "co_pk_bias_db": float(20.0 * np.log10(max(float(np.max(np.abs(co_t))), 1e-30) / max(pk_co, 1e-30))),
        "co_max_db": float(20.0 * np.log10(np.max(np.abs(co_t[m] - co_r[m])) / max(pk_co, 1e-30) + 1e-30)),
        "co_rms_db": float(20.0 * np.log10(np.sqrt(np.mean(np.abs(co_t[m] - co_r[m]) ** 2)) / max(pk_co, 1e-30) + 1e-30)),
        "cx_pk_ref_dbi": float(20.0 * np.log10(max(pk_cx, 1e-30))),
        "cx_pk_bias_db": float(20.0 * np.log10(max(float(np.max(np.abs(cx_t[m]))), 1e-30) / max(pk_cx, 1e-30))),
        "cx_max_vs_co_db": float(20.0 * np.log10(np.max(np.abs(cx_t[m] - cx_r[m])) / max(pk_co, 1e-30) + 1e-30)),
        "cx_rms_vs_cx_db": float(20.0 * np.log10(np.sqrt(np.mean(np.abs(cx_t[m] - cx_r[m]) ** 2)) / max(pk_cx, 1e-30) + 1e-30)),
    }


def plot_offset_dual_comparison(
    th_deg: np.ndarray,
    phi_cuts: tuple[float, ...],
    fpo_co_cx: dict[float, tuple[np.ndarray, np.ndarray]],
    gb_co_cx: dict[float, tuple[np.ndarray, np.ndarray]],
    save_path: Path,
    t_fpo: float,
    t_gb: float,
    k_phi: int,
    show: bool = False,
):
    """生成 2×3 论文级多切面方向图与复场误差对比图（上行 CO/CX 方向图，下行归一化复场误差）。"""
    if not show or os.environ.get("NO_SHOW"):
        import matplotlib
        matplotlib.use("Agg")
        show = False
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 11

    n_cols = len(phi_cuts)
    fig, axes = plt.subplots(2, n_cols, figsize=(5.4 * n_cols, 7.6), sharex=True,
                             gridspec_kw={"height_ratios": [1.45, 1.0]})
    if n_cols == 1:
        axes = axes[:, None]

    pk_global = max(float(np.max(np.abs(fpo_co_cx[p][0]))) for p in phi_cuts)

    for j, phi in enumerate(phi_cuts):
        co_r, cx_r = fpo_co_cx[phi]
        co_t, cx_t = gb_co_cx[phi]
        ax_top = axes[0, j]
        ax_bot = axes[1, j]

        ax_top.plot(th_deg, safe_db(co_r), "-", color="#1f77b4", lw=1.7, label="Dual-FPO CO")
        ax_top.plot(th_deg, safe_db(co_t), "--", color="#d62728", lw=1.4, label="Full-GBMA CO")

        has_cx = float(np.max(np.abs(cx_r))) > 1e-4 * pk_global
        if has_cx:
            ax_top.plot(th_deg, safe_db(cx_r), "-", color="#2ca02c", lw=1.5, alpha=0.9, label="Dual-FPO CX")
            ax_top.plot(th_deg, safe_db(cx_t), ":", color="#ff7f0e", lw=1.8, label="Full-GBMA CX")

        phi_tag = f"φ = {phi:g}°" + ("（偏置对称面）" if abs(phi) < 1e-3 else ("（强交叉极化面）" if abs(phi - 90.0) < 1e-3 else "（斜切面）"))
        ax_top.set_title(phi_tag, fontsize=12, fontweight="bold")
        ax_top.set_ylim(-20, 68)
        ax_top.grid(True, alpha=0.35)
        ax_top.legend(loc="upper right", fontsize=9.2, framealpha=0.9)
        if j == 0:
            ax_top.set_ylabel("方向性系数 (dBi)")

        err_co_db = 20.0 * np.log10(np.abs(co_t - co_r) / pk_global + 1e-15)
        ax_bot.plot(th_deg, err_co_db, "-", color="#1f77b4", lw=1.3, label="CO 复场误差 / CO峰")
        if has_cx:
            err_cx_db = 20.0 * np.log10(np.abs(cx_t - cx_r) / pk_global + 1e-15)
            ax_bot.plot(th_deg, err_cx_db, "--", color="#2ca02c", lw=1.2, label="CX 复场误差 / CO峰")

        m5 = compute_cut_metrics(co_t, cx_t, co_r, cx_r, th_deg, band_deg=float(np.max(np.abs(th_deg))))
        ann = f"CO max={m5['co_max_db']:.1f} dB\nCO RMS={m5['co_rms_db']:.1f} dB"
        if has_cx:
            ann += f"\nCX RMS={m5['cx_rms_vs_cx_db']:.1f} dB"
        ax_bot.text(
            0.03, 0.06, ann, transform=ax_bot.transAxes, fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
        )
        ax_bot.set_ylim(-135, -45)
        ax_bot.set_xlabel("θ (度)")
        ax_bot.grid(True, alpha=0.35)
        ax_bot.xaxis.set_major_locator(MultipleLocator(2.0))
        ax_bot.xaxis.set_minor_locator(MultipleLocator(0.5))
        ax_bot.legend(loc="upper right", fontsize=8.8, framealpha=0.9)
        if j == 0:
            ax_bot.set_ylabel("归一化复场误差 (dB)")

    fig.suptitle(
        f"50 GHz 毫米波偏馈卡塞格伦双反（D=3.0m=500λ, ox=2.05m）："
        f"Dual-FPO ({t_fpo:.2f}s) vs Full-GBMA V2 (k_φ={k_phi}, {t_gb:.2f}s)",
        fontsize=13, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"\n对比图已保存至: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def run_benchmark(cfg: OffsetDual50GHzConfig, show: bool = False):
    sys_cfg = build_offset_cassegrain_system(cfg)
    lam, k = sys_cfg["lam"], sys_cfg["k"]
    a_main = sys_cfg["a_main"]
    main_refl, hyp_refl, feed = sys_cfg["main_refl"], sys_cfg["hyp_refl"], sys_cfg["feed"]
    F1, F2, feed_axis = sys_cfg["F1"], sys_cfg["F2"], sys_cfg["feed_axis"]
    z_main_fn = lambda x, y: (x * x + y * y) / (4.0 * cfg.F_main)

    th_deg = np.linspace(-cfg.theta_max_deg, cfg.theta_max_deg, cfg.n_theta)

    print("=" * 96)
    print("50 GHz 毫米波零遮挡偏馈卡塞格伦双反射面基准配置")
    print(f"  f = {cfg.freq/1e9:.1f} GHz (λ = {lam*1e3:.4f} mm)")
    print(f"  主面: D = {cfg.D_main:.2f} m ({cfg.D_main/lam:.2f}λ), F = {cfg.F_main:.2f} m, "
          f"偏置 ox = {cfg.ox_main:.2f} m (x ∈ [{cfg.ox_main-a_main:.2f}, {cfg.ox_main+a_main:.2f}] m)")
    print(f"  副面: 倾斜凸双曲面 (β={cfg.sub_tilt_deg:g}°, e={cfg.e_sub:g}, 2c={cfg.two_c:g} m), "
          f"D_sub = {hyp_refl.D:.3f} m ({hyp_refl.D/lam:.1f}λ), 无遮挡间隙 = {sys_cfg['clearance']*1e3:.1f} mm ({sys_cfg['clearance']/lam:.1f}λ)")
    print(f"  馈源: F2 = ({F2[0]:+.3f}, {F2[1]:+.3f}, {F2[2]:+.3f}) m, 半张角 = {sys_cfg['theta_sub_rim_deg']:.2f}°, "
          f"{cfg.edge_taper_db:g} dB 锥削, pol={cfg.pol_angle_deg:g}°")
    print(f"  主面物理空间带宽: θ_geo,max = {sys_cfg['th_geo_max_deg']:.3f}°, 泊松闭式 1D 采样角 θ_nyq,req = {sys_cfg['th_nyq_req_deg']:.3f}°")
    print("=" * 96)

    # =========================================================================
    # 1. Dual-FPO (-80 dB 通用自动收敛基准)
    # =========================================================================
    t1 = time.perf_counter()
    probe_pts_main = build_nearfield_probe_points(z_main_fn, a_main, offset_x=cfg.ox_main, offset_y=0.0)
    sub_conv = auto_converge_subreflector_po(
        feed=feed,
        sub_mesh_builder=lambda p1, p2: generate_surface_quadrature(hyp_refl, p1, p2),
        target_probe_pts=probe_pts_main,
        feed_pos=F2,
        feed_axis=feed_axis,
        D_sub=hyp_refl.D,
        theta_m_deg=70.0,
        field_accuracy_db=cfg.po_field_accuracy_db,
    )
    pos_s, nrm_s, wts_s, E_inc_s, H_inc_s, po1_s, po2_s = sub_conv["payload"]
    sub_x_span = float(pos_s[:, 0].max() - pos_s[:, 0].min())
    sub_y_span = float(pos_s[:, 1].max() - pos_s[:, 1].min())
    fpo_sub = build_fpo_subdomains(
        pos_s, nrm_s, wts_s, H_inc_s, k,
        D=max(sub_x_span, sub_y_span) * 1.02,
        offset_x=0.5 * float(pos_s[:, 0].max() + pos_s[:, 0].min()),
        offset_y=0.5 * float(pos_s[:, 1].max() + pos_s[:, 1].min()),
        n_sub=8,
    )
    t_task1 = time.perf_counter() - t1
    rel_p_sub, spill_sub = compute_spillover(E_inc_s, H_inc_s, nrm_s, wts_s, k)

    t2 = time.perf_counter()
    nf_cache = prepare_fpo_near_field_polar(
        fpo_sub, z_func=z_main_fn, a_max=a_main,
        offset_x=cfg.ox_main, offset_y=0.0, return_E=False, return_H=True,
    )
    main_conv = auto_converge_main_reflector_po(
        nf_cache=nf_cache,
        main_mesh_builder=lambda p1, p2: generate_parabolic_quadrature(
            cfg.F_main, cfg.D_main, p1, p2, offset_x=cfg.ox_main, offset_y=0.0, mesh_mode="polar_ring"
        ),
        theta_max_deg=cfg.theta_max_deg,
        D_main=cfg.D_main,
        lam=lam,
        field_accuracy_db=cfg.po_field_accuracy_db,
        phi_list=cfg.phi_cuts,
    )
    pos_m, nrm_m, wts_m, H_inc_m, po1_m, po2_m = main_conv["payload"]
    t_task2 = time.perf_counter() - t2

    t3 = time.perf_counter()
    fpo_main = build_fpo_subdomains(
        pos_m, nrm_m, wts_m, H_inc_m, k,
        D=cfg.D_main, offset_x=cfg.ox_main, offset_y=0.0, n_sub=8,
    )
    fpo_co_cx: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    K_fpo = []
    for phi in cfg.phi_cuts:
        Ef, _, Kf = compute_fpo_far_field(fpo_main, th_deg, phi)
        fpo_co_cx[phi] = _extract_co_cx(Ef, th_deg, phi, cfg.pol_angle_deg)
        K_fpo.append(Kf)
    t_task3 = time.perf_counter() - t3
    t_fpo_tot = t_task1 + t_task2 + t_task3

    print(f"\n[Dual-FPO ({cfg.po_field_accuracy_db:g} dB 自动收敛)]")
    print(f"  Task 1 副面: PO1={po1_s}, PO2={po2_s} -> {len(pos_s)} 点 (试算 {sub_conv['n_evals']} 次, 子域 {len(fpo_sub['subdomains'])}), "
          f"Spill={spill_sub:.4f} dB ({rel_p_sub:.6f}), 耗时 {t_task1:.3f} s")
    print(f"  Task 2 主面: PO1={po1_m}, PO2={po2_m} -> {len(pos_m)} 点 (粗包络 {nf_cache['k_rho']}×{nf_cache['k_phi']}, 试算 {main_conv['n_evals']} 次), "
          f"耗时 {t_task2:.3f} s")
    print(f"  Task 3 远场: K={K_fpo}/{cfg.n_theta} (3 切面), 耗时 {t_task3:.3f} s")
    if cfg.verify_fpo_nf:
        chk_pts = pos_m[:: max(1, len(pos_m) // 64)]
        _, H_chk_fpo = eval_fpo_near_field_polar(nf_cache, chk_pts, return_E=False, return_H=True)
        _, H_chk_po = compute_po_near_field(pos_s, nrm_s, wts_s, H_inc_s, k, chk_pts, return_E=False, return_H=True)
        nf_err_db = 20.0 * np.log10(np.linalg.norm(H_chk_fpo - H_chk_po) / np.linalg.norm(H_chk_po) + 1e-30)
        print(f"  [精度自检] 近场 FPO vs 直接近场 PO (64点) 误差 = {nf_err_db:.1f} dB")
    print(f"  >>> Dual-FPO 总耗时: {t_fpo_tot:.3f} s (单切面参考 {t_task1 + t_task2 + t_task3/len(cfg.phi_cuts):.3f} s)")

    # =========================================================================
    # 2. Full-GBMA V2 (Zero-Pole HP-HO-NF + 0-CG 2D-FFT + 6邻域精确差核 + 1D-NUFFT)
    # =========================================================================
    ts1 = time.perf_counter()
    sub_gbma = SubreflectorGBMA(
        feed, hyp_refl,
        w_spot_lam=0.0,
        spacing_ratio=0.90,
        cone_margin=1.25,
        reg=1e-10,
        dual_pol=True,
        match_mode="J",
        feed_pos=F2,
        feed_axis=feed_axis,
        higher_order=True,
        ho_beam_model="paraxial",
    )
    t_s1 = time.perf_counter() - ts1

    ts2 = time.perf_counter()
    th_nyq_use = min(max(2.0, 1.10 * cfg.theta_max_deg), sys_cfg["th_nyq_req_deg"])
    spacing_main = cfg.gbma_spacing_ratio if cfg.theta_max_deg <= sys_cfg["th_nyq_req_deg"] else 0.80
    dx_target = lam / (2.0 * np.sin(np.deg2rad(th_nyq_use)))
    w_upper = 1.15 * float(np.sqrt(4.0 * cfg.F_main / k))
    w_eff = float(np.clip(dx_target / spacing_main, 3.0 * lam, max(w_upper, 3.0 * lam)))
    dx_eff = spacing_main * w_eff

    keep_halo, taper_start, ext_halo = 2.0, 2.5, 4.5
    xy_ext = _hex_disk_xy(a_main + ext_halo * w_eff, dx_eff, ox=cfg.ox_main, oy=0.0)
    rho_ext = np.hypot(xy_ext[:, 0] - cfg.ox_main, xy_ext[:, 1])
    keep_mask = rho_ext <= (a_main + keep_halo * w_eff + 1e-12)
    z_ext = z_main_fn(xy_ext[:, 0], xy_ext[:, 1])
    O_ext = np.column_stack([xy_ext[:, 0], xy_ext[:, 1], z_ext])
    d_vec = O_ext - F1[None, :]
    d_m_ext = np.linalg.norm(d_vec, axis=1)
    dirs_ext = d_vec / np.maximum(d_m_ext[:, None], 1e-30)

    d_main_c = main_refl.center() - F1
    d_main_c /= np.linalg.norm(d_main_c)
    pol_ref = gff.feed_far_polarization(feed, dirs_ext, d_main_c)[1]
    e1_ext, e2_ext, dirs_ext = build_beam_pol_basis(dirs_ext, pol_ref)

    # 偏馈主面极坐标插值（单束径向剥离 + 方位 k_phi 周期三角插值）
    t_nf0 = time.perf_counter()
    a_eval = float(np.max(rho_ext))
    sin_bw = max(np.sin(np.deg2rad(sys_cfg["th_geo_max_deg"])), np.sin(np.deg2rad(th_nyq_use)))
    k_rho = max(48, int(np.ceil(1.35 * 0.5 * k * a_eval * sin_bw)) + 16)
    k_phi = int(cfg.gbma_k_phi)
    rho_c, W_rho = _chebyshev_barycentric_matrix(rho_ext, 0.0, a_eval, k_rho)
    phi_ext = np.mod(np.arctan2(xy_ext[:, 1], xy_ext[:, 0] - cfg.ox_main), 2.0 * np.pi)
    phi_c = (2.0 * np.pi / k_phi) * np.arange(k_phi, dtype=float)
    Rc_s, Pc_s = np.meshgrid(rho_c, phi_c, indexing="ij")
    Xc_s, Yc_s = cfg.ox_main + Rc_s * np.cos(Pc_s), Rc_s * np.sin(Pc_s)
    obs_s = np.stack([Xc_s.ravel(), Yc_s.ravel(), z_main_fn(Xc_s, Yc_s).ravel()], axis=-1)
    _, H_s, kb_used = sub_gbma.scattered_near_field_polar(
        rho_c, phi_c, z_func=z_main_fn, return_E=False, return_H=True,
        offset_x=cfg.ox_main, offset_y=0.0,
    )
    r_s = np.linalg.norm(obs_s - F1[None, :], axis=-1)
    F_c = (H_s * (k * r_s * np.exp(1j * k * r_s))[:, None]).reshape(k_rho, k_phi, 3)
    _, W_phi = _periodic_trig_interp_matrix(phi_ext, k_phi)
    tmp = (W_rho @ F_c.reshape(k_rho, -1)).reshape(len(O_ext), k_phi, 3)
    F_t = np.einsum("np,npc->nc", W_phi, tmp)
    H_ext = F_t * (np.exp(-1j * k * d_m_ext) / (k * d_m_ext))[:, None]
    t_nf_ms = (time.perf_counter() - t_nf0) * 1e3

    win = np.ones(len(O_ext), dtype=float)
    t_zone = rho_ext > (a_main + taper_start * w_eff)
    if np.any(t_zone):
        u_t = np.clip((rho_ext[t_zone] - (a_main + taper_start * w_eff)) / ((ext_halo - taper_start) * w_eff), 0.0, 1.0)
        win[t_zone] = 0.5 * (1.0 + np.cos(np.pi * u_t))
    H_ext_win = H_ext * win[:, None]
    xy_rel = np.column_stack([xy_ext[:, 0] - cfg.ox_main, xy_ext[:, 1]])

    t_fft0 = time.perf_counter()
    c_x0_all, c_y0_all, _ = fit_hex_fft_vector_gb_beams(
        xy_rel, d_m_ext, e1_ext, e2_ext, H_ext_win,
        dx=dx_eff, w_spot=w_eff, k=k, reg_rel=cfg.gbma_fft_reg,
        keep_mask=None, dual_pol=True,
    )
    t_fft_ms = (time.perf_counter() - t_fft0) * 1e3

    Q0_ext = (1.0 / d_m_ext) - 1j * (2.0 / (k * w_eff * w_eff))
    invQ_ext = 1.0 / Q0_ext
    L_ext, b_ext = np.real(invQ_ext), np.imag(invQ_ext)

    t_dc_ms = 0.0
    if cfg.gbma_defect_corr:
        t_dc0 = time.perf_counter()
        c_x, c_y, _ = apply_hex_fft_curved_defect_correction(
            xy_rel, O_ext, d_m_ext, dirs_ext, e1_ext, e2_ext, L_ext, b_ext,
            c_x0_all, c_y0_all, dx=dx_eff, w_spot=w_eff, k=k,
            win_ext=win, reg_rel=cfg.gbma_fft_reg, keep_mask=keep_mask, dual_pol=True,
        )
        t_dc_ms = (time.perf_counter() - t_dc0) * 1e3
    else:
        c_x, c_y = c_x0_all[keep_mask], c_y0_all[keep_mask]

    surf_gb = analytically_shift_beams_to_surface(
        main_refl, O_ext[keep_mask], dirs_ext[keep_mask], e1_ext[keep_mask], e2_ext[keep_mask],
        L_ext[keep_mask], b_ext[keep_mask], c_x, c_y, k, dual_pol=True,
    )
    surf_gb.dx_eff = dx_eff
    t_s2 = time.perf_counter() - ts2

    ts3 = time.perf_counter()
    gb_cuts_raw, s3_info = compute_fpo_gbma_far_field_cuts(
        surf_gb, th_deg, cfg.phi_cuts, mode="auto",
    )
    gb_co_cx: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for phi in cfg.phi_cuts:
        Eg, _ = gb_cuts_raw[float(phi)]
        gb_co_cx[phi] = _extract_co_cx(Eg, th_deg, phi, cfg.pol_angle_deg)
    t_s3 = time.perf_counter() - ts3
    t_gb_tot = t_s1 + t_s2 + t_s3
    t_gb_1c = t_s1 + t_s2 + t_s3 / len(cfg.phi_cuts)
    t_fpo_1c = t_task1 + t_task2 + t_task3 / len(cfg.phi_cuts)

    s3_tag = (
        f"mode=1D并行 (K={s3_info.get('K_1d', 0)}/{cfg.n_theta}, {len(cfg.phi_cuts)} 切面)"
        if s3_info.get("mode") == "1d"
        else f"mode=2D ({s3_info.get('backend', '2d')}, K_int={s3_info.get('K_int_2d')}, K_edge={s3_info.get('K_edge_2d')})"
    )
    print(f"\n[Full-GBMA V2 (Zero-Pole HP-HO-NF + 0-CG 2D-FFT + {'6邻域差核' if cfg.gbma_defect_corr else '无差核'})]")
    print(f"  Stage 1 副面: M_sub={len(sub_gbma.O_k)} 束 (w={sub_gbma.w_spot/lam:.2f}λ), LSQ={sub_gbma.lsq_rel_err:.2e}, 耗时 {t_s1*1e3:.1f} ms")
    print(f"  Stage 2 主面: M_main={int(np.sum(keep_mask))} 束 (w={w_eff*1e3:.2f} mm, θ_nyq={np.rad2deg(np.arcsin(lam/(2*dx_eff))):.2f}°), "
          f"极插值={k_rho}×{k_phi} (kb={kb_used}), 近场={t_nf_ms:.0f} ms, FFT={t_fft_ms:.1f} ms, 6邻域={t_dc_ms:.1f} ms, 耗时 {t_s2:.3f} s")
    print(f"  Stage 3 远场: {s3_tag}, 耗时 {t_s3:.3f} s")
    print(f"  >>> Full-GBMA V2 总耗时: {t_gb_tot:.3f} s (较 Dual-FPO 提速 {t_fpo_tot/t_gb_tot:.2f}×) | "
          f"单切面参考 {t_gb_1c:.3f} s (提速 {t_fpo_1c/t_gb_1c:.2f}×)")

    # =========================================================================
    # 3. 导出 GRASP 兼容 .cut 文件（单切面 + 多切面合并）
    # =========================================================================
    CUTS_OFFSET_DUAL_DIR.mkdir(parents=True, exist_ok=True)
    fpo_all_cuts, gb_all_cuts = [], []
    for phi in cfg.phi_cuts:
        co_r, cx_r = fpo_co_cx[phi]
        co_t, cx_t = gb_co_cx[phi]
        ptag = f"phi{int(round(phi))}"
        save_cut_file(CUTS_OFFSET_DUAL_DIR / f"Offset50GHz_Dual_FPO_{ptag}.cut", th_deg, co_r, cx_r, phi_deg=phi)
        save_cut_file(CUTS_OFFSET_DUAL_DIR / f"Offset50GHz_Full_GBMA_{ptag}.cut", th_deg, co_t, cx_t, phi_deg=phi)
        fpo_all_cuts.append({"theta": th_deg, "phi": phi, "e1": co_r, "e2": cx_r})
        gb_all_cuts.append({"theta": th_deg, "phi": phi, "e1": co_t, "e2": cx_t})

    save_combined_cut_file(CUTS_OFFSET_DUAL_DIR / "Offset50GHz_Dual_FPO_all.cut", fpo_all_cuts)
    save_combined_cut_file(CUTS_OFFSET_DUAL_DIR / "Offset50GHz_Full_GBMA_all.cut", gb_all_cuts)
    print(f"\n.cut 文件已导出至: {CUTS_OFFSET_DUAL_DIR}")

    # =========================================================================
    # 4. 定量精度对比表（Full-GBMA V2 vs Dual-FPO）
    # =========================================================================
    print("\n" + "=" * 102)
    print("50 GHz 毫米波偏馈双反定量对标：Full-GBMA V2 vs Dual-FPO (-80 dB 自动收敛基准)")
    print("=" * 102)
    print(f"{'切面':<8} {'波段':<11} {'CO峰(dBi)':>10} {'CO峰偏(dB)':>11} {'CO最大差':>10} {'CO复RMS':>10} | "
          f"{'CX峰(dBi)':>10} {'CX峰偏(dB)':>11} {'CX差/CO峰':>10} {'CX复RMS':>10}")
    print("-" * 102)
    for phi in cfg.phi_cuts:
        co_r, cx_r = fpo_co_cx[phi]
        co_t, cx_t = gb_co_cx[phi]
        for band in (2.0, cfg.theta_max_deg):
            if band > cfg.theta_max_deg + 1e-9:
                continue
            m = compute_cut_metrics(co_t, cx_t, co_r, cx_r, th_deg, band_deg=band)
            cx_str = (
                f"{m['cx_pk_ref_dbi']:10.2f} {'N/A (对称面)':>11} {m['cx_max_vs_co_db']:10.2f} {'N/A':>10}"
                if m["cx_pk_ref_dbi"] < -50.0
                else f"{m['cx_pk_ref_dbi']:10.2f} {m['cx_pk_bias_db']:+11.4f} {m['cx_max_vs_co_db']:10.2f} {m['cx_rms_vs_cx_db']:10.2f}"
            )
            print(f"φ={phi:<5g}° [{-band:+g}°,{+band:+g}°] "
                  f"{m['co_pk_ref_dbi']:10.3f} {m['co_pk_bias_db']:+11.4f} {m['co_max_db']:10.2f} {m['co_rms_db']:10.2f} | {cx_str}")

    # =========================================================================
    # 5. 保存多切面方向图与误差对比图
    # =========================================================================
    fig_path = FIGURES_DIR / "offset_dual_50ghz_comparison.png"
    plot_offset_dual_comparison(
        th_deg, cfg.phi_cuts, fpo_co_cx, gb_co_cx, fig_path,
        t_fpo=t_fpo_tot, t_gb=t_gb_tot, k_phi=cfg.gbma_k_phi, show=show,
    )


def main():
    parser = argparse.ArgumentParser(description="50 GHz 毫米波偏馈双反 Dual-FPO vs Full-GBMA V2 基准与绘图")
    parser.add_argument("--k-phi", type=int, default=32, help="Stage 2 主面方位采样点数（建议 16 / 24 / 32 / 48）")
    parser.add_argument("--theta-max", type=float, default=5.0, help="远场扫描半角上限（度）")
    parser.add_argument("--po-acc", type=float, default=-80.0, help="Dual-FPO 自动收敛精度目标（dB）")
    parser.add_argument("--defect-corr", action="store_true", help="启用可选 Stage 2 6邻域差分核修正（默认关闭，纯 0-CG 2D-FFT 已足够精确）")
    parser.add_argument("--no-show", action="store_true", help="仅保存图片不弹窗")
    args = parser.parse_args()

    cfg = OffsetDual50GHzConfig(
        theta_max_deg=args.theta_max,
        po_field_accuracy_db=args.po_acc,
        gbma_k_phi=args.k_phi,
        gbma_defect_corr=bool(args.defect_corr),
    )
    show = (not args.no_show) and (not os.environ.get("NO_SHOW"))
    run_benchmark(cfg, show=show)


if __name__ == "__main__":
    main()
