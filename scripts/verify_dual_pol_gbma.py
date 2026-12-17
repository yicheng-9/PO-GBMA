"""双极化矢量 GBMA 展开全面验证脚本（4 个递进算例 + GRASP 对标 + 对比出图）。

验证算例：
  Case 1: 15 GHz 卡塞格伦双反射面 φ=45° 对标 TICRA GRASP SE 24.0 (dual_grasp.cut) —— CO & CX
  Case 2: 30 GHz 偏馈单抛物面 (offset_x=0.5m) φ=90° 强交叉极化对标 FPO —— CO & CX
  Case 3: 30 GHz 椭圆/强交叉极化复合馈源照射偏馈抛物面对标精确 PO —— 验证任意极化矢量展开完备性
  Case 4: 15 GHz 馈源倾斜/偏置卡塞格伦双反射面对标 Dual-FPO —— 验证非对称级间去极化传播

运行方式：
    python scripts/verify_dual_pol_gbma.py
"""
from __future__ import annotations
import time
import numpy as np

from _bootstrap import FIGURES_DIR, GRASP_REF_DIR  # noqa: F401
from pogbma.core.feed_csp import ComplexGaussianFeed
from pogbma.core.surface import ParabolicReflector, HyperboloidReflector
from pogbma.core.ticra_field import (
    project_polarization,
    safe_db,
    load_cut_file,
    compare_pattern_cuts,
)
from pogbma.mesh.quadrature import (
    po_mesh_sizes,
    grasp_po_grid_sizes,
    generate_parabolic_quadrature,
    generate_hyperboloid_quadrature,
)
from pogbma.solvers.po.po_solver import compute_po_far_field
from pogbma.solvers.po.fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from pogbma.solvers.po.fpo_nearfield import compute_fpo_near_field_polar
from pogbma.solvers.gbma import gb_farfield as gff
from pogbma.solvers.gbma.farfield import (
    VectorSurfaceGBExpansion,
    compute_gbma_far_field,
    compute_fpo_gbma_far_field,
)
from pogbma.solvers.gbma.dual_stage import (
    build_cassegrain_geometry,
    SubreflectorGBMA,
    DualStageGBMAExpansion,
)


def _fmt_metrics(m: dict) -> str:
    return (
        f"pk={m['peak_test_dbi']:7.3f} dBi ({m['peak_diff_db']:+7.3f} dB) | "
        f"max={m['max_amp_err_db']:6.2f} dB | rms={m['rms_amp_err_db']:6.2f} dB | "
        f"cplx_rms={m['rms_complex_err_db']:6.2f} dB"
    )


def case1_cassegrain_vs_grasp():
    print("=" * 95)
    print("Case 1: 15 GHz 卡塞格伦双反射面 (D=10m=500λ) φ=45° 对标 TICRA GRASP SE 24.0 (CO & CX)")
    print("=" * 95)
    geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
    feed = ComplexGaussianFeed(15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)
    hyp = HyperboloidReflector(
        geom["a_h"], geom["b_h"], geom["z0_hyp"],
        geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
    )
    th = np.linspace(-2.0, 2.0, 401)
    cuts_ref = load_cut_file(GRASP_REF_DIR / "dual_grasp.cut")
    ref0, ref45 = cuts_ref[0], cuts_ref[1]
    print(f"GRASP SE 24.0 基准: φ=0° CO峰={np.max(ref0['co_dbi']):.3f} dBi | "
          f"φ=45° CO峰={np.max(ref45['co_dbi']):.3f} dBi, CX峰={np.max(ref45['cx_dbi']):.3f} dBi")

    results = {}
    for label, dual_pol, match_mode in [
        ("Scalar (旧版)", False, "H"),
        ("Vec-H (双极化H)", True, "H"),
        ("Vec-J (双极化J)", True, "J"),
    ]:
        t0 = time.perf_counter()
        sub = SubreflectorGBMA(
            feed, hyp, w_spot_lam=4.0, cone_margin=1.15, reg=1e-6,
            dual_pol=dual_pol, match_mode=match_mode,
        )
        dual = DualStageGBMAExpansion(
            sub, geom, feed,
            main_w_scale=1.25, cone_margin=1.15, reg=1e-6,
            interp_k_rho=56, interp_k_phi=16,
            main_mode="local_sparse", theta_nyq_deg=2.2,
            dual_pol=dual_pol, match_mode=match_mode,
        )
        E0, _, _ = compute_fpo_gbma_far_field(dual, th, 0.0, n_cheb_nodes=32)
        E45, _, _ = compute_fpo_gbma_far_field(dual, th, 45.0, n_cheb_nodes=32)
        dt = time.perf_counter() - t0

        e1_0, e2_0 = project_polarization(E0, th, 0.0)
        e1_45, e2_45 = project_polarization(E45, th, 45.0)
        m_co0 = compare_pattern_cuts(ref0, {"theta": th, "phi": 0.0, "e1": e1_0, "e2": e2_0}, "co")
        m_co45 = compare_pattern_cuts(ref45, {"theta": th, "phi": 45.0, "e1": e1_45, "e2": e2_45}, "co")
        m_cx45 = compare_pattern_cuts(ref45, {"theta": th, "phi": 45.0, "e1": e1_45, "e2": e2_45}, "cx")

        print(f"\n[{label}] 耗时={dt:.2f}s (Stage1 LSQ={sub.lsq_rel_err:.2e}, Stage2 LSQ={dual.lsq_rel_err:.2e}, "
              f"CG={dual.cg_iters}步, CX/CO功率比={dual.cx_power_ratio_db:.1f} dB)")
        print(f"  φ=0°  CO: {_fmt_metrics(m_co0)}")
        print(f"  φ=45° CO: {_fmt_metrics(m_co45)}")
        print(f"  φ=45° CX: {_fmt_metrics(m_cx45)}")
        results[label] = {
            "theta": th, "co45": safe_db(e1_45), "cx45": safe_db(e2_45),
            "m_co45": m_co45, "m_cx45": m_cx45, "dt": dt,
        }
    return ref45, results


def case2_offset_paraboloid_cx():
    print("\n" + "=" * 95)
    print("Case 2: 30 GHz 偏馈单抛物面 (D=1.0m=100λ, F=0.6m, offset_x=0.5m) φ=90° 强交叉极化对标 FPO")
    print("=" * 95)
    freq = 30e9
    D, F, ox, oy = 1.0, 0.6, 0.5, 0.0
    feed = ComplexGaussianFeed(freq, edge_angle_deg=42.0, edge_taper_db=-12.0, pol_angle_deg=0.0)
    refl = ParabolicReflector(F, D, ox, oy)
    focus = refl.focus()
    feed_axis = refl.center() - focus
    feed_axis /= np.linalg.norm(feed_axis)

    th = np.linspace(-6.0, 6.0, 241)
    nr, na = po_mesh_sizes(D, feed.lam, theta_max_deg=10.0, max_step_lam=0.4)
    pos, nrm, w, _ = generate_parabolic_quadrature(F, D, nr, na, offset_x=ox, offset_y=oy, mesh_mode="polar_ring")
    _, H_inc = feed.fields(pos, focus, feed_axis)
    fpo_data = build_fpo_subdomains(pos, nrm, w, H_inc, feed.k, D, offset_x=ox, offset_y=oy, n_sub=8)
    E_fpo, _, _ = compute_fpo_far_field(fpo_data, th, 90.0)
    e1_ref, e2_ref = project_polarization(E_fpo, th, 90.0)
    ref90 = {"theta": th, "phi": 90.0, "e1": e1_ref, "e2": e2_ref}
    print(f"FPO 基准 (φ=90°): CO峰={np.max(safe_db(e1_ref)):.3f} dBi, CX峰={np.max(safe_db(e2_ref)):.3f} dBi "
          f"(XPD={np.max(safe_db(e1_ref)) - np.max(safe_db(e2_ref)):.2f} dB)")

    pol_ref_fn = lambda dirs: gff.feed_far_polarization(feed, dirs, feed_axis)[1]
    field_fn = lambda pts: feed.fields(pts, focus, feed_axis)[1]

    results = {}
    for label, dual_pol, match_mode in [
        ("Scalar (单极化)", False, "H"),
        ("Vec-H (双极化H)", True, "H"),
        ("Vec-J (双极化J)", True, "J"),
    ]:
        t0 = time.perf_counter()
        exp = VectorSurfaceGBExpansion(
            refl, focus, feed.k, field_fn,
            w_spot_lam=5.0, spacing_ratio=0.85, cone_margin=1.15, reg=1e-7,
            match_mode=match_mode, pol_ref_fn=pol_ref_fn, dual_pol=dual_pol,
        )
        E_gb, _, _ = compute_fpo_gbma_far_field(exp, th, 90.0, n_cheb_nodes=36)
        dt = time.perf_counter() - t0
        e1, e2 = project_polarization(E_gb, th, 90.0)
        tst = {"theta": th, "phi": 90.0, "e1": e1, "e2": e2}
        m_co = compare_pattern_cuts(ref90, tst, "co")
        m_cx = compare_pattern_cuts(ref90, tst, "cx")
        print(f"\n[{label}] M={len(exp.beams)}, 耗时={dt*1e3:.0f} ms, LSQ={exp.lsq_rel_err:.2e}")
        print(f"  φ=90° CO: {_fmt_metrics(m_co)}")
        print(f"  φ=90° CX: {_fmt_metrics(m_cx)}")
        results[label] = {"theta": th, "co": safe_db(e1), "cx": safe_db(e2), "m_co": m_co, "m_cx": m_cx}
    return ref90, results


def case3_elliptical_crosspol_feed():
    print("\n" + "=" * 95)
    print("Case 3: 30 GHz 强交叉/椭圆极化复合馈源 (H = H_0° + 0.20*exp(jπ/3)*H_90°) 照射偏馈抛物面 vs PO")
    print("=" * 95)
    freq = 30e9
    D, F, ox, oy = 0.8, 0.5, 0.35, 0.0
    feed_co = ComplexGaussianFeed(freq, edge_angle_deg=40.0, edge_taper_db=-12.0, pol_angle_deg=0.0)
    feed_cx = ComplexGaussianFeed(freq, edge_angle_deg=40.0, edge_taper_db=-12.0, pol_angle_deg=90.0)
    alpha = 0.20 * np.exp(1j * np.pi / 3.0)

    refl = ParabolicReflector(F, D, ox, oy)
    focus = refl.focus()
    feed_axis = refl.center() - focus
    feed_axis /= np.linalg.norm(feed_axis)

    def mixed_H_fn(pts):
        _, H1 = feed_co.fields(pts, focus, feed_axis)
        _, H2 = feed_cx.fields(pts, focus, feed_axis)
        return H1 + alpha * H2

    th = np.linspace(-6.0, 6.0, 121)
    nr, na = po_mesh_sizes(D, feed_co.lam, theta_max_deg=10.0, max_step_lam=0.45)
    pos, nrm, w, _ = generate_parabolic_quadrature(F, D, nr, na, offset_x=ox, offset_y=oy, mesh_mode="polar_ring")
    H_inc = mixed_H_fn(pos)
    E_po, _ = compute_po_far_field(pos, nrm, w, H_inc, feed_co.k, th, 0.0)
    e1_ref, e2_ref = project_polarization(E_po, th, 0.0)
    ref0 = {"theta": th, "phi": 0.0, "e1": e1_ref, "e2": e2_ref}
    print(f"PO 基准 (φ=0°): CO峰={np.max(safe_db(e1_ref)):.3f} dBi, CX峰={np.max(safe_db(e2_ref)):.3f} dBi")

    pol_ref_fn = lambda dirs: gff.feed_far_polarization(feed_co, dirs, feed_axis)[1]
    results = {}
    for label, dual_pol, match_mode in [
        ("Scalar (单极化)", False, "H"),
        ("Vec-H (双极化H)", True, "H"),
        ("Vec-J (双极化J)", True, "J"),
    ]:
        exp = VectorSurfaceGBExpansion(
            refl, focus, feed_co.k, mixed_H_fn,
            w_spot_lam=4.5, spacing_ratio=0.85, cone_margin=1.15, reg=1e-7,
            match_mode=match_mode, pol_ref_fn=pol_ref_fn, dual_pol=dual_pol,
        )
        E_gb, _ = compute_gbma_far_field(exp, th, 0.0)
        e1, e2 = project_polarization(E_gb, th, 0.0)
        tst = {"theta": th, "phi": 0.0, "e1": e1, "e2": e2}
        m_co = compare_pattern_cuts(ref0, tst, "co")
        m_cx = compare_pattern_cuts(ref0, tst, "cx")
        print(f"\n[{label}] M={len(exp.beams)}, LSQ={exp.lsq_rel_err:.2e}, CX/CO功率比={exp.cx_power_ratio_db:.2f} dB")
        print(f"  φ=0° CO: {_fmt_metrics(m_co)}")
        print(f"  φ=0° CX: {_fmt_metrics(m_cx)}")
        results[label] = {"theta": th, "co": safe_db(e1), "cx": safe_db(e2), "m_co": m_co, "m_cx": m_cx}
    return ref0, results


def case4_tilted_feed_dual_reflector():
    print("\n" + "=" * 95)
    print("Case 4: 15 GHz 馈源偏置+椭圆极化卡塞格伦双反射面 (打破对称、强级间去极化) 对标 Dual-FPO")
    print("=" * 95)
    geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
    # 使用 35° 旋转极化馈源 + 副面实焦横向偏置 0.04m (2λ)，人为打破主面对称极化基假设
    feed_base = ComplexGaussianFeed(15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0, pol_angle_deg=0.0)
    feed_rot = ComplexGaussianFeed(15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0, pol_angle_deg=35.0)
    focus_feed = np.array([0.04, 0.02, geom["z_F2"]], dtype=float)
    feed_axis = np.array([0.0, 0.0, geom["z_sub_vertex"]]) - focus_feed
    feed_axis /= np.linalg.norm(feed_axis)

    th = np.linspace(-2.0, 2.0, 201)
    # 1. Dual-FPO 真值基准
    auto_sp1, auto_sp2 = grasp_po_grid_sizes(geom["D_sub"], feed_rot.lam, geom["theta_m_deg"])
    sub_po1, sub_po2 = int(np.ceil(1.25 * auto_sp1)), int(np.ceil(1.25 * auto_sp2))
    pos_sub, nrm_sub, w_sub, _, _ = generate_hyperboloid_quadrature(
        geom["a_h"], geom["b_h"], geom["z0_hyp"], geom["rho_sub_max"], sub_po1, sub_po2
    )
    _, H_inc_sub = feed_rot.fields(pos_sub, focus_feed, feed_axis)
    fpo_sub = build_fpo_subdomains(pos_sub, nrm_sub, w_sub, H_inc_sub, feed_rot.k, geom["D_sub"], n_sub=8)

    auto_mp1, auto_mp2 = grasp_po_grid_sizes(geom["D_main"], feed_rot.lam, 2.0)
    sub_rip = int(round(7.5 * (geom["D_sub"] / feed_rot.lam) * np.sin(np.deg2rad(geom["theta_m_deg"]))))
    m_po1 = int(np.ceil(1.25 * auto_mp1 + sub_rip))
    m_po2 = max(int(np.ceil(1.25 * auto_mp2)), sub_po2)
    pos_m, nrm_m, w_m, _ = generate_parabolic_quadrature(
        geom["F_main"], geom["D_main"], m_po1, m_po2, mesh_mode="polar_ring"
    )
    _, H_inc_m, _ = compute_fpo_near_field_polar(
        fpo_sub, pos_m,
        z_func=lambda x, y: (x * x + y * y) / (4.0 * geom["F_main"]),
        a_max=0.5 * geom["D_main"], return_E=False, return_H=True,
    )
    fpo_main = build_fpo_subdomains(pos_m, nrm_m, w_m, H_inc_m, feed_rot.k, geom["D_main"], n_sub=8)
    E_ref, _, _ = compute_fpo_far_field(fpo_main, th, 0.0)
    e1_ref, e2_ref = project_polarization(E_ref, th, 0.0)
    ref0 = {"theta": th, "phi": 0.0, "e1": e1_ref, "e2": e2_ref}
    print(f"Dual-FPO 基准 (φ=0°, Ludwig-3 x/y): CO峰={np.max(safe_db(e1_ref)):.3f} dBi, CX峰={np.max(safe_db(e2_ref)):.3f} dBi")

    hyp = HyperboloidReflector(
        geom["a_h"], geom["b_h"], geom["z0_hyp"],
        geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
    )
    # 故意向主面传入默认 pol_angle=0° 的基准极化参考 feed_base，模拟级间未知极化偏转！
    for label, dual_pol, match_mode in [
        ("Scalar (未知极化偏转)", False, "H"),
        ("Vec-H (双极化自动捕获)", True, "H"),
        ("Vec-J (双极化电流匹配)", True, "J"),
    ]:
        sub = SubreflectorGBMA(
            feed_rot, hyp, w_spot_lam=4.0, cone_margin=1.15, reg=1e-6,
            dual_pol=dual_pol, match_mode=match_mode,
            feed_pos=focus_feed, feed_axis=feed_axis,
        )
        dual = DualStageGBMAExpansion(
            sub, geom, feed_base,
            main_w_scale=1.25, cone_margin=1.15, reg=1e-6,
            interp_k_rho=56, interp_k_phi=24,
            main_mode="local_sparse", theta_nyq_deg=2.2,
            dual_pol=dual_pol, match_mode=match_mode,
        )
        E_gb, _, _ = compute_fpo_gbma_far_field(dual, th, 0.0, n_cheb_nodes=32)
        e1, e2 = project_polarization(E_gb, th, 0.0)
        tst = {"theta": th, "phi": 0.0, "e1": e1, "e2": e2}
        m_co = compare_pattern_cuts(ref0, tst, "co")
        m_cx = compare_pattern_cuts(ref0, tst, "cx")
        print(f"\n[{label}] Stage2 LSQ={dual.lsq_rel_err:.2e}, CX/CO功率比={dual.cx_power_ratio_db:+.2f} dB")
        print(f"  φ=0° CO: {_fmt_metrics(m_co)}")
        print(f"  φ=0° CX: {_fmt_metrics(m_cx)}")


def plot_summary(ref45_c1, res_c1, ref90_c2, res_c2, ref0_c3, res_c3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)

    # Panel 1: Case 1 Cassegrain phi=45 CX vs GRASP
    ax = axes[0]
    ax.plot(ref45_c1["theta"], ref45_c1["cx_dbi"], "k-", lw=2.0, label="GRASP SE 24.0 (CX)")
    ax.plot(res_c1["Scalar (旧版)"]["theta"], res_c1["Scalar (旧版)"]["cx45"], "b:", lw=1.6, label="Scalar Full-GBMA (旧版)")
    ax.plot(res_c1["Vec-H (双极化H)"]["theta"], res_c1["Vec-H (双极化H)"]["cx45"], "r--", lw=1.5, label="Dual-Pol Vec-H GBMA")
    ax.set_title("Case 1: 15 GHz 双反 φ=45° 交叉极化 vs GRASP")
    ax.set_xlabel("θ (deg)")
    ax.set_ylabel("Cross-Pol Gain (dBi)")
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-55, 5)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower center")

    # Panel 2: Case 2 Offset Paraboloid phi=90 CX vs FPO
    ax = axes[1]
    ax.plot(ref90_c2["theta"], safe_db(ref90_c2["e2"]), "k-", lw=2.0, label="FPO (CX 基准)")
    ax.plot(res_c2["Scalar (单极化)"]["theta"], res_c2["Scalar (单极化)"]["cx"], "b:", lw=1.6, label="Scalar GBMA")
    ax.plot(res_c2["Vec-H (双极化H)"]["theta"], res_c2["Vec-H (双极化H)"]["cx"], "r--", lw=1.5, label="Dual-Pol Vec-H GBMA")
    ax.set_title("Case 2: 30 GHz 偏馈抛物面 φ=90° 交叉极化")
    ax.set_xlabel("θ (deg)")
    ax.set_ylabel("Cross-Pol Gain (dBi)")
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(-25, 35)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel 3: Case 3 Elliptical/Cross-pol feed on offset dish vs PO
    ax = axes[2]
    ax.plot(ref0_c3["theta"], safe_db(ref0_c3["e2"]), "k-", lw=2.0, label="PO (CX 基准)")
    ax.plot(res_c3["Scalar (单极化)"]["theta"], res_c3["Scalar (单极化)"]["cx"], "b:", lw=1.6, label="Scalar GBMA (失效)")
    ax.plot(res_c3["Vec-H (双极化H)"]["theta"], res_c3["Vec-H (双极化H)"]["cx"], "r--", lw=1.5, label="Dual-Pol Vec-H GBMA")
    ax.set_title("Case 3: 30 GHz 椭圆极化复合馈源 φ=0° CX")
    ax.set_xlabel("θ (deg)")
    ax.set_ylabel("Cross-Pol Gain (dBi)")
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(-25, 40)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "dual_pol_verification.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\n[对比图已保存] {out}")


if __name__ == "__main__":
    ref45_c1, res_c1 = case1_cassegrain_vs_grasp()
    ref90_c2, res_c2 = case2_offset_paraboloid_cx()
    ref0_c3, res_c3 = case3_elliptical_crosspol_feed()
    case4_tilted_feed_dual_reflector()
    plot_summary(ref45_c1, res_c1, ref90_c2, res_c2, ref0_c3, res_c3)
