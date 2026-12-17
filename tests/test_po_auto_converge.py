"""GRASP 风格 PO 网格自动收敛引擎与极坐标近场 FPO 粗包络缓存单元测试。"""
from __future__ import annotations
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pogbma.core.feed_csp import ComplexGaussianFeed
from pogbma.core.surface import ParabolicReflector, ShapedParabolicReflector
from pogbma.core.ticra_field import load_cut_file, project_polarization, compare_pattern_cuts, safe_db
from pogbma.mesh.quadrature import (
    generate_parabolic_quadrature,
    generate_hyperboloid_quadrature,
    generate_surface_quadrature,
)
from pogbma.solvers.po.fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from pogbma.solvers.po.fpo_nearfield import (
    prepare_fpo_near_field_polar,
    eval_fpo_near_field_polar,
    compute_fpo_near_field_polar,
    compute_po_near_field,
    compute_spillover,
)
from pogbma.solvers.po.auto_converge import (
    build_nearfield_probe_points,
    auto_converge_subreflector_po,
    auto_converge_main_reflector_po,
    auto_converge_single_reflector_po,
)
from pogbma.solvers.gbma.dual_stage import build_cassegrain_geometry


class TestPOAutoConvergence(unittest.TestCase):
    def test_prepare_eval_fpo_nearfield_polar_exact_parity_and_offset(self):
        """验证 prepare/eval 近场 FPO 缓存与一次性调用严格等价，且支持偏馈目标口径。"""
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)
        W_f = np.array([0.0, 0.0, geom["z_F2"]])
        zf = np.array([0.0, 0.0, 1.0])

        pos_s, nrm_s, w_s, _, _ = generate_hyperboloid_quadrature(
            geom["a_h"], geom["b_h"], geom["z0_hyp"], geom["rho_sub_max"], po1=36, po2=96
        )
        _, H_is = feed.fields(pos_s, W_f, zf)
        fpo_sub = build_fpo_subdomains(pos_s, nrm_s, w_s, H_is, feed.k, geom["D_sub"], n_sub=6)
        z_main = lambda x, y: (x * x + y * y) / (4.0 * geom["F_main"])

        # 1. 同心圆环网格：缓存复用 vs 一次性调用严格一致 (< -260 dB)
        pos_ring, _, _, _ = generate_parabolic_quadrature(
            geom["F_main"], geom["D_main"], N_radial=24, N_azimuth=72, mesh_mode="polar_ring"
        )
        cache = prepare_fpo_near_field_polar(fpo_sub, z_main, 0.5 * geom["D_main"], return_E=True, return_H=True)
        E_ev, H_ev = eval_fpo_near_field_polar(cache, pos_ring, return_E=True, return_H=True)
        _, H_only = eval_fpo_near_field_polar(cache, pos_ring, return_E=False, return_H=True)
        E_ref, H_ref, (kr, kp) = compute_fpo_near_field_polar(
            fpo_sub, pos_ring, z_main, 0.5 * geom["D_main"], return_E=True, return_H=True
        )
        self.assertEqual((cache["k_rho"], cache["k_phi"]), (kr, kp))
        self.assertLess(float(safe_db(np.max(np.abs(E_ev - E_ref)) / np.max(np.abs(E_ref)))), -260.0)
        self.assertLess(float(safe_db(np.max(np.abs(H_ev - H_ref)) / np.max(np.abs(H_ref)))), -260.0)
        self.assertLess(float(safe_db(np.max(np.abs(H_only - H_ref)) / np.max(np.abs(H_ref)))), -260.0)

        # 2. 离网散点 (phi=23°) 严格一致
        r_chk = np.linspace(0.0, 0.5 * geom["D_main"], 11)
        phi_chk = np.deg2rad(23.0)
        pts_chk = np.column_stack([r_chk * np.cos(phi_chk), r_chk * np.sin(phi_chk), z_main(r_chk * np.cos(phi_chk), r_chk * np.sin(phi_chk))])
        _, H_sc_ev = eval_fpo_near_field_polar(cache, pts_chk, return_E=False, return_H=True)
        _, H_sc_po = compute_po_near_field(pos_s, nrm_s, w_s, H_is, feed.k, pts_chk, return_E=False, return_H=True)
        self.assertLess(float(safe_db(np.max(np.abs(H_sc_ev - H_sc_po)) / np.max(np.abs(H_sc_po)))), -75.0)

        # 3. 偏馈目标口径 (offset_x = 1.5 m) 缓存重构 vs 直接近场 PO 一致
        ox_t, a_t = 1.5, 2.0
        cache_off = prepare_fpo_near_field_polar(
            fpo_sub, z_main, a_t, offset_x=ox_t, offset_y=0.0, return_E=False, return_H=True
        )
        r_o = np.linspace(0.0, a_t, 9)
        x_o = ox_t + r_o * np.cos(0.7)
        y_o = r_o * np.sin(0.7)
        pts_o = np.column_stack([x_o, y_o, z_main(x_o, y_o)])
        _, H_off_fpo = eval_fpo_near_field_polar(cache_off, pts_o, return_E=False, return_H=True)
        _, H_off_po = compute_po_near_field(pos_s, nrm_s, w_s, H_is, feed.k, pts_o, return_E=False, return_H=True)
        self.assertLess(float(safe_db(np.max(np.abs(H_off_fpo - H_off_po)) / np.max(np.abs(H_off_po)))), -75.0)

    def test_single_reflector_auto_converge_offset_shaped_defocused(self):
        """验证单反 PO 自动收敛在偏馈、50 GHz 强赋形 Zernike 与轴向+横向离焦构型上的通用精度 (< -78 dB)。"""
        # 1. 15 GHz 偏馈抛物面
        feed15 = ComplexGaussianFeed(15e9, edge_angle_deg=35.0, edge_taper_db=-12.0, pol_angle_deg=0.0)
        refl_off = ParabolicReflector(0.6, 1.0, offset_x=0.65, offset_y=0.0)
        W_off = refl_off.focus()
        zf_off = refl_off.center() - W_off
        zf_off /= np.linalg.norm(zf_off)
        th15 = np.linspace(-15.0, 15.0, 151)

        pr_pos, pr_nrm, pr_w, _, _ = generate_surface_quadrature(refl_off, 100, 220)
        _, pr_H = feed15.fields(pr_pos, W_off, zf_off)
        E_ref, _, _ = compute_fpo_far_field(
            build_fpo_subdomains(pr_pos, pr_nrm, pr_w, pr_H, feed15.k, 1.0, 0.65, 0.0), th15, 0.0
        )
        co_ref, _ = project_polarization(E_ref, th15, 0.0)

        res_off = auto_converge_single_reflector_po(
            feed15, lambda p1, p2: generate_surface_quadrature(refl_off, p1, p2),
            theta_max_deg=15.0, feed_pos=W_off, feed_axis=zf_off, D=1.0, field_accuracy_db=-80.0,
        )
        self.assertTrue(res_off["converged"])
        pos, nrm, wts, _, H_inc = res_off["payload"]
        E_a, _, _ = compute_fpo_far_field(
            build_fpo_subdomains(pos, nrm, wts, H_inc, feed15.k, 1.0, 0.65, 0.0), th15, 0.0
        )
        co_a, _ = project_polarization(E_a, th15, 0.0)
        err_off = float(safe_db(np.max(np.abs(co_a - co_ref)) / np.max(np.abs(co_ref))))
        self.assertLess(err_off, -78.0)

        # 2. 50 GHz 强赋形 Zernike 反射面
        feed50 = ComplexGaussianFeed(50e9, edge_angle_deg=45.0, edge_taper_db=-12.0, pol_angle_deg=0.0)
        lam50 = feed50.lam
        shaped = ShapedParabolicReflector(
            0.6, 1.0, zernike_terms=[(3, 1, 0.50 * lam50), (4, 0, 0.50 * lam50), (2, 2, 0.25 * lam50)]
        )
        W50 = np.array([0.0, 0.0, 0.6])
        zf50 = np.array([0.0, 0.0, -1.0])
        th50 = np.linspace(-6.0, 6.0, 121)

        pr_pos, pr_nrm, pr_w, _, _ = generate_surface_quadrature(shaped, 100, 220)
        _, pr_H = feed50.fields(pr_pos, W50, zf50)
        E_ref50, _, _ = compute_fpo_far_field(
            build_fpo_subdomains(pr_pos, pr_nrm, pr_w, pr_H, feed50.k, 1.0), th50, 0.0
        )
        co_ref50, _ = project_polarization(E_ref50, th50, 0.0)

        res_sh = auto_converge_single_reflector_po(
            feed50, lambda p1, p2: generate_surface_quadrature(shaped, p1, p2),
            theta_max_deg=6.0, feed_pos=W50, feed_axis=zf50, D=1.0, field_accuracy_db=-80.0,
        )
        self.assertTrue(res_sh["converged"])
        pos, nrm, wts, _, H_inc = res_sh["payload"]
        E_s, _, _ = compute_fpo_far_field(
            build_fpo_subdomains(pos, nrm, wts, H_inc, feed50.k, 1.0), th50, 0.0
        )
        co_s, _ = project_polarization(E_s, th50, 0.0)
        err_sh = float(safe_db(np.max(np.abs(co_s - co_ref50)) / np.max(np.abs(co_ref50))))
        self.assertLess(err_sh, -78.0)

        # 3. 15 GHz 轴向+横向离焦馈源 (dz=+2λ, dx=+1λ)
        refl_def = ParabolicReflector(0.6, 1.2)
        lam15 = feed15.lam
        W_def = np.array([1.0 * lam15, 0.0, 0.6 + 2.0 * lam15])
        zf_def = np.array([0.0, 0.0, -1.0])
        th10 = np.linspace(-10.0, 10.0, 121)

        pr_pos, pr_nrm, pr_w, _, _ = generate_surface_quadrature(refl_def, 100, 220)
        _, pr_H = feed15.fields(pr_pos, W_def, zf_def)
        E_ref_d, _, _ = compute_fpo_far_field(
            build_fpo_subdomains(pr_pos, pr_nrm, pr_w, pr_H, feed15.k, 1.2), th10, 0.0
        )
        co_ref_d, _ = project_polarization(E_ref_d, th10, 0.0)

        res_def = auto_converge_single_reflector_po(
            feed15, lambda p1, p2: generate_surface_quadrature(refl_def, p1, p2),
            theta_max_deg=10.0, feed_pos=W_def, feed_axis=zf_def, D=1.2, field_accuracy_db=-80.0,
        )
        self.assertTrue(res_def["converged"])
        pos, nrm, wts, _, H_inc = res_def["payload"]
        E_d, _, _ = compute_fpo_far_field(
            build_fpo_subdomains(pos, nrm, wts, H_inc, feed15.k, 1.2), th10, 0.0
        )
        co_d, _ = project_polarization(E_d, th10, 0.0)
        err_def = float(safe_db(np.max(np.abs(co_d - co_ref_d)) / np.max(np.abs(co_ref_d))))
        self.assertLess(err_def, -78.0)

    def test_dual_cassegrain_auto_converge_vs_grasp_and_monotonicity(self):
        """验证 15 GHz 双反自动收敛在 -60/-80 dB 单调收紧、小扫角无虚假收敛，并对标 GRASP。"""
        ref_path = ROOT / "data" / "grasp_ref" / "dual_grasp1.cut"
        if not ref_path.exists():
            self.skipTest("缺少 dual_grasp1.cut 参考文件")

        cuts = {round(float(c["phi"]), 1): c for c in load_cut_file(ref_path)}
        g0, g45 = cuts[0.0], cuts[45.0]
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0, pol_angle_deg=0.0)
        W_f = np.array([0.0, 0.0, geom["z_F2"]])
        zf = np.array([0.0, 0.0, 1.0])
        z_main = lambda x, y: (x * x + y * y) / (4.0 * geom["F_main"])
        nf_probes = build_nearfield_probe_points(z_main, 0.5 * geom["D_main"])

        # 1. -80 dB 标准收敛（复用 nf_cache 验证 -60 / -80 / 小扫角 2°）
        res_sub = auto_converge_subreflector_po(
            feed,
            lambda p1, p2: generate_hyperboloid_quadrature(
                geom["a_h"], geom["b_h"], geom["z0_hyp"], geom["rho_sub_max"], po1=p1, po2=p2
            ),
            nf_probes, W_f, zf, geom["D_sub"], geom["theta_m_deg"],
            field_accuracy_db=-80.0,
        )
        self.assertTrue(res_sub["converged"])
        pos_s, nrm_s, w_s, _, H_is, _, _ = res_sub["payload"]
        fpo_sub = build_fpo_subdomains(pos_s, nrm_s, w_s, H_is, feed.k, geom["D_sub"], n_sub=8)
        nf_cache = prepare_fpo_near_field_polar(fpo_sub, z_main, 0.5 * geom["D_main"], return_E=True, return_H=True)

        th5 = np.linspace(-5.0, 5.0, 501)
        errs = {}
        for tol_db in (-60.0, -80.0):
            res_m = auto_converge_main_reflector_po(
                nf_cache,
                lambda p1, p2: generate_parabolic_quadrature(
                    geom["F_main"], geom["D_main"], N_radial=p1, N_azimuth=p2, mesh_mode="polar_ring"
                ),
                theta_max_deg=5.0, D_main=geom["D_main"], lam=feed.lam,
                field_accuracy_db=tol_db, phi_list=(0.0,),
            )
            self.assertTrue(res_m["converged"])
            pos_m, nrm_m, w_m, H_im, _, _ = res_m["payload"]
            fpo_m = build_fpo_subdomains(pos_m, nrm_m, w_m, H_im, feed.k, geom["D_main"], n_sub=8)
            E0, _, _ = compute_fpo_far_field(fpo_m, th5, 0.0)
            e1_0, _ = project_polarization(E0, th5, 0.0, kind="ludwig3")
            r_co = compare_pattern_cuts(
                g0, {"theta": th5, "e1": e1_0, "e2": np.zeros_like(e1_0)}, component="co", theta_window=(-5.0, 5.0)
            )
            errs[tol_db] = r_co["max_amp_err_db"]
            if tol_db == -80.0:
                E_im, _ = eval_fpo_near_field_polar(nf_cache, pos_m, return_E=True, return_H=False)
                p_m, _ = compute_spillover(E_im, H_im, nrm_m, w_m, feed.k)
                E45, _, _ = compute_fpo_far_field(fpo_m, th5, 45.0)
                _, e2_45 = project_polarization(E45, th5, 45.0, kind="ludwig3")
                r_cx = compare_pattern_cuts(
                    g45, {"theta": th5, "e1": np.zeros_like(e2_45), "e2": e2_45}, component="cx", theta_window=(-5.0, 5.0)
                )
                self.assertAlmostEqual(p_m, 0.923293, places=5)
                self.assertLess(abs(r_co["peak_diff_db"]), 0.001)
                self.assertLess(r_co["max_amp_err_db"], -80.0)
                self.assertLess(r_co["rms_complex_err_db"], -95.0)
                self.assertLess(r_cx["rms_complex_err_db"], -50.0)

        self.assertLess(errs[-60.0], -60.0)
        self.assertLess(errs[-80.0], errs[-60.0] - 10.0)

        # 2. 小扫角 2° 抗虚假收敛测试（须自主爬升 po1 以解析副面绕射波纹）
        res_m2 = auto_converge_main_reflector_po(
            nf_cache,
            lambda p1, p2: generate_parabolic_quadrature(
                geom["F_main"], geom["D_main"], N_radial=p1, N_azimuth=p2, mesh_mode="polar_ring"
            ),
            theta_max_deg=2.0, D_main=geom["D_main"], lam=feed.lam,
            field_accuracy_db=-80.0, phi_list=(0.0,),
        )
        self.assertTrue(res_m2["converged"])
        self.assertGreaterEqual(res_m2["po1"], 45)
        pos_m2, nrm_m2, w_m2, H_im2, _, _ = res_m2["payload"]
        th2 = np.linspace(-2.0, 2.0, 201)
        E0_2, _, _ = compute_fpo_far_field(
            build_fpo_subdomains(pos_m2, nrm_m2, w_m2, H_im2, feed.k, geom["D_main"], n_sub=8), th2, 0.0
        )
        e1_2, _ = project_polarization(E0_2, th2, 0.0, kind="ludwig3")
        r_co2 = compare_pattern_cuts(
            g0, {"theta": th2, "e1": e1_2, "e2": np.zeros_like(e1_2)}, component="co", theta_window=(-2.0, 2.0)
        )
        self.assertLess(r_co2["max_amp_err_db"], -85.0)


if __name__ == "__main__":
    unittest.main()
