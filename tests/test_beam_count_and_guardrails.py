"""针对近期 4 项核心算法升级与引擎路由的回归单元测试。

覆盖模块：
1. `feed_csp.py`：复源点支割圆盘 (z=0, ρ<b) 负零连续性加固与净空检查；
2. `gb_farfield.py` / `farfield.py`：单反 `geometry_ratio` 频率无关选斑与 3λ 旁轴硬下界；
3. `dual_stage.py` / `virtual_aux.py`：去载波包络 2D-FFT 自适应有效带宽 (-55 dB) 与 N_DoF / 35× 压缩指标；
4. `virtual_aux.py`：零重展开局部净三/四阶曲率监控护栏 η_curv（标准抛物面零误报、强赋形分级预警）；
5. `farfield_2d.py`：统一远场引擎场景自适应路由 `recommend_farfield_engine`。
"""
from __future__ import annotations
import unittest
import numpy as np

from pogbma.core.feed_csp import ComplexGaussianFeed
from pogbma.core.surface import (
    ParabolicReflector,
    HyperboloidReflector,
    ShapedParabolicReflector,
)
from pogbma.solvers.gbma.dual_stage import (
    build_cassegrain_geometry,
    SubreflectorGBMA,
    DualStageGBMAExpansion,
    compute_aperture_dof_metrics,
    estimate_envelope_bandwidth_from_grid,
)
from pogbma.solvers.gbma.farfield import (
    FarFieldGBExpansion,
    compute_fpo_gbma_far_field,
)
from pogbma.solvers.gbma.farfield_2d import recommend_farfield_engine
from pogbma.solvers.gbma.virtual_aux import VirtualAuxHexFFTExpansion
from pogbma.mesh.quadrature import generate_parabolic_quadrature
from pogbma.solvers.po.fpo_solver import build_fpo_subdomains, compute_fpo_far_field


class TestBeamCountAndGuardrails(unittest.TestCase):
    def test_csp_branch_cut_zero_continuity_and_clearance(self):
        """验证 CSP 在束腰平面 z=±0.0、ρ<b 处无分支跳变，且净空检测准确。"""
        feed = ComplexGaussianFeed(freq=30e9, edge_angle_deg=25.0, edge_taper_db=-12.0)
        focus = np.zeros(3)
        axis = np.array([0.0, 0.0, 1.0])
        rho_in = 0.4 * feed.b

        pts = np.array([
            [rho_in, 0.0, +1e-16],
            [rho_in, 0.0, +0.0],
            [rho_in, 0.0, -0.0],
            [rho_in, 0.0, -1e-16],
        ], dtype=float)
        E, H = feed.fields(pts, focus, axis)
        self.assertTrue(np.all(np.isfinite(E)))
        self.assertTrue(np.all(np.isfinite(H)))
        # z=+1e-16, +0.0, -0.0, -1e-16 必须严格落在同一 z=0+ 正向分支，差值近机精
        ref_e = E[0]
        for idx in (1, 2, 3):
            rel = float(np.linalg.norm(E[idx] - ref_e) / max(np.linalg.norm(ref_e), 1e-30))
            self.assertLess(rel, 1e-10)

        far_pts = np.array([[0.0, 0.0, 5.0 * feed.b], [0.2 * feed.b, 0.0, 3.0 * feed.b]])
        near_pts = np.array([[0.3 * feed.b, 0.0, 0.5 * feed.b]])
        chk_safe = feed.check_scatterer_clearance(far_pts, focus, axis)
        chk_bad = feed.check_scatterer_clearance(near_pts, focus, axis)
        self.assertTrue(chk_safe["is_safe"])
        self.assertGreater(chk_safe["clearance_ratio"], 2.5)
        self.assertFalse(chk_bad["is_safe"])

    def test_single_reflector_geometry_ratio_frequency_invariant(self):
        """验证标准抛物面 geometry_ratio 模式在 50/100 GHz 下束数 O(1) 频率无关且高精度。"""
        refl = ParabolicReflector(F=2.4, D=3.0, offset_x=0.0, offset_y=0.0)
        W = refl.focus()
        axis = refl.center() - W
        axis /= np.linalg.norm(axis)
        th_rim_deg = float(np.rad2deg(refl.theta_extent(W, axis)))

        counts = {}
        for freq in (50e9, 100e9):
            feed = ComplexGaussianFeed(freq=freq, edge_angle_deg=th_rim_deg, edge_taper_db=-12.0)
            exp = FarFieldGBExpansion(
                feed, refl,
                spot_mode="geometry_ratio",
                accuracy_tier="high",
                verbose=False,
            ).build()
            counts[freq] = len(exp.O_k)
            self.assertGreaterEqual(exp.decomp.w_refl, 3.0 * feed.lam - 1e-12)
            self.assertAlmostEqual(exp.decomp.w_over_a, 0.20, delta=0.02)

        # 50 GHz (500λ) 与 100 GHz (1000λ) 电尺寸翻倍，束数应保持 O(1) 基本不变（约 85-130 束）
        self.assertLessEqual(counts[50e9], 160)
        self.assertLessEqual(counts[100e9], 160)
        self.assertLess(abs(counts[100e9] - counts[50e9]) / max(counts[50e9], 1), 0.25)

        # 在 50 GHz 对标 FPO 精度 (< -55 dB CO RMS)
        feed50 = ComplexGaussianFeed(freq=50e9, edge_angle_deg=th_rim_deg, edge_taper_db=-12.0)
        exp50 = FarFieldGBExpansion(
            feed50, refl, spot_mode="geometry_ratio", accuracy_tier="high", verbose=False,
        ).build()
        th = np.linspace(-2.5, 2.5, 101)
        E_gb, _, _ = compute_fpo_gbma_far_field(exp50, th, 45.0)
        pos, normals, weights, _ = generate_parabolic_quadrature(refl.F, refl.D, 64, 128, 0.0, 0.0)
        _, H_inc = feed50.fields(pos, W, axis)
        subs = build_fpo_subdomains(pos, normals, weights, H_inc, feed50.k, refl.D, n_sub=4)
        E_po, _, _ = compute_fpo_far_field(subs, th, 45.0)
        pk = float(np.max(np.linalg.norm(E_po, axis=1)))
        rms_db = 20.0 * np.log10(
            float(np.sqrt(np.mean(np.sum(np.abs(E_gb - E_po) ** 2, axis=1)))) / pk + 1e-15
        )
        self.assertLess(rms_db, -55.0)

        # 小电尺寸口径应触发 3λ 旁轴硬下界保护
        small_refl = ParabolicReflector(F=0.5, D=0.6, offset_x=0.0, offset_y=0.0)
        feed10 = ComplexGaussianFeed(freq=10e9, edge_angle_deg=30.0, edge_taper_db=-12.0)
        exp_small = FarFieldGBExpansion(
            feed10, small_refl, spot_mode="geometry_ratio", w_over_a=0.10, verbose=False,
        ).build()
        self.assertTrue(exp_small.decomp.paraxial_floor_hit)
        self.assertGreaterEqual(exp_small.decomp.w_refl, 3.0 * feed10.lam - 1e-12)

    def test_envelope_spectrum_bandwidth_and_dof_metrics(self):
        """验证合成波纹谱带宽识别、N_DoF 压缩指标及 15 GHz 双反 auto 选束精度。"""
        # 1) 合成空间余弦波纹（精确 3.5°）频谱恢复校验
        lam = 0.006
        a_main = 1.5
        N = 128
        coords = np.linspace(-a_main, a_main, N, endpoint=False) + (a_main / N)
        X, Y = np.meshgrid(coords, coords, indexing="ij")
        k = 2.0 * np.pi / lam
        th_true = 3.5
        kr = k * np.sin(np.deg2rad(th_true))
        env = 1.0 + 0.05 * np.cos(kr * X)
        F_grid = np.zeros((N, N, 3), dtype=np.complex128)
        F_grid[:, :, 0] = env
        diag = estimate_envelope_bandwidth_from_grid(
            F_grid, a_main, lam, threshold_db=-40.0, theta_min_deg=1.0, theta_max_deg=10.0,
        )
        self.assertAlmostEqual(diag["theta_eff_bw_deg"], th_true, delta=0.65)

        # 2) N_DoF 与 35× 压缩比公式校验（50 GHz 偏馈双反标称参数）
        dof = compute_aperture_dof_metrics(
            a_main=1.5, lam=0.006, theta_bw_deg=4.05, n_beams_used=5125,
            theta_cone_deg=25.0, r_sub=0.1791, alpha_sub_deg=22.0,
        )
        self.assertAlmostEqual(dof["p_dof_main"], 3077.0, delta=25.0)
        self.assertAlmostEqual(dof["redundancy_vs_dof"], 1.665, delta=0.05)
        self.assertGreater(dof["dof_compression_vs_flat"], 30.0)
        self.assertIn("p_dof_sub_cone", dof)
        self.assertGreater(dof["p_dof_sub_cone"], 2500.0)

        # 3) 15 GHz 卡塞格伦双反：auto (-55 dB) vs 手动固定 3.0° 远场一致且挂出 bw_diag / dof_metrics
        geom = build_cassegrain_geometry(D_main=10.0, f_over_D=0.6, foci_dist_rel=0.5, sub_eccentricity=1.5)
        hyp = HyperboloidReflector(geom["a_h"], geom["b_h"], geom["z0_hyp"], geom["rho_sub_max"], geom["z_F2"])
        feed = ComplexGaussianFeed(freq=15e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)
        sub_gb = SubreflectorGBMA(feed, hyp, higher_order=True)

        dual_auto = DualStageGBMAExpansion(
            sub_gb, geom, feed, main_mode="hex_fft", theta_nyq_deg="auto",
        )
        dual_ref = DualStageGBMAExpansion(
            sub_gb, geom, feed, main_mode="hex_fft", theta_nyq_deg=3.0,
        )
        self.assertIsNotNone(dual_auto.bw_diag)
        self.assertIsNotNone(dual_auto.dof_metrics)
        self.assertGreater(dual_auto.dof_metrics["dof_compression_vs_flat"], 5.0)

        th = np.linspace(-3.0, 3.0, 121)
        E_auto, _, _ = compute_fpo_gbma_far_field(dual_auto, th, 45.0)
        E_ref, _, _ = compute_fpo_gbma_far_field(dual_ref, th, 45.0)
        pk = float(np.max(np.linalg.norm(E_ref, axis=1)))
        rms_db = 20.0 * np.log10(
            float(np.sqrt(np.mean(np.sum(np.abs(E_auto - E_ref) ** 2, axis=1)))) / pk + 1e-15
        )
        self.assertLess(rms_db, -60.0)

        # VirtualAuxHexFFTExpansion.from_subreflector_gbma 同样支持 theta_nyq_deg='auto'
        aux_auto = VirtualAuxHexFFTExpansion.from_subreflector_gbma(
            sub_gb, geom, feed, theta_nyq_deg="auto",
        )
        self.assertIsNotNone(aux_auto.bw_diag)
        self.assertIsNotNone(aux_auto.dof_metrics)

    def test_curvature_guardrail_zero_false_alarm_and_shaping_trigger(self):
        """验证局部三/四阶曲率护栏 η_curv：标准抛物面零误报，强赋形面逐级触发预警。"""
        freq = 50e9
        F_main, D_main = 2.4, 3.0
        par = ParabolicReflector(F=F_main, D=D_main, offset_x=0.0, offset_y=0.0)
        W = par.focus()
        axis = np.array([0.0, 0.0, -1.0])
        feed = ComplexGaussianFeed(
            freq=freq,
            edge_angle_deg=float(np.rad2deg(par.theta_extent(W, axis))),
            edge_taper_db=-12.0,
        )

        def _eval_feed_H(pts: np.ndarray) -> np.ndarray:
            return feed.fields(pts, W, axis)[1]

        aux = VirtualAuxHexFFTExpansion(
            k=feed.k,
            aperture_radius=0.5 * D_main,
            field_eval_fn=_eval_feed_H,
            aux_type="paraboloid",
            F_aux=F_main,
            w_spot=30.0 * feed.lam,
        )

        # 1) 标准未赋形抛物面：曲面与球面波 3/4 阶精确抵消，仅剩有限光斑 Gouy 微扰 (< 0.02 rad ≈ 1°)，必须零误报
        prop_std = aux.propagate_to_surface(par, check_curvature=True)
        g_std = prop_std.curvature_guardrail
        self.assertIsNotNone(g_std)
        self.assertLess(g_std["max_cubic_phase_rad"], 0.02)
        self.assertEqual(g_std["recommended_fidelity"], "zero_reexpand")

        # 2) 中等 (~2λ) Zernike 赋形面：η_curv 越过 0.15 rad 触发 higher_order 建议
        shaped_mild = ShapedParabolicReflector(
            F=F_main, D=D_main, zernike_terms=[(3, 1, 0.008), (4, 0, 0.006)],
        )
        prop_mild = aux.propagate_to_surface(shaped_mild, check_curvature=True)
        g_mild = prop_mild.curvature_guardrail
        self.assertGreater(g_mild["max_cubic_phase_rad"], 0.15)
        self.assertEqual(g_mild["recommended_fidelity"], "higher_order")

        # 3) 强 (~10λ) 高阶 Zernike 赋形面：η_curv 越过 1.5 rad 触发 fpo_anchor 预警
        shaped_strong = ShapedParabolicReflector(
            F=F_main, D=D_main, zernike_terms=[(3, 1, 0.06), (4, 0, 0.05)],
        )
        prop_strong = aux.propagate_to_surface(shaped_strong, check_curvature=True)
        g_strong = prop_strong.curvature_guardrail
        self.assertGreater(g_strong["max_cubic_phase_rad"], g_mild["max_cubic_phase_rad"])
        self.assertEqual(g_strong["recommended_fidelity"], "fpo_anchor")

    def test_recommend_farfield_engine_routing(self):
        """验证统一远场引擎场景选型路由矩阵。"""
        r_shape = recommend_farfield_engine(n_phi=3, is_dual=True, is_shaping_loop=True)
        self.assertEqual(r_shape["engine"], "full_gbma_v2")

        r_2d = recommend_farfield_engine(is_dual=True, grid_2d_shape=(201, 201))
        self.assertEqual(r_2d["engine"], "hybrid_gbma_fpo")

        r_3cut = recommend_farfield_engine(n_phi=3, is_dual=True)
        self.assertEqual(r_3cut["engine"], "full_gbma_v2")

        r_s_lo = recommend_farfield_engine(n_phi=3, is_dual=False, D_over_lam=80.0, theta_max_deg=5.0)
        self.assertEqual(r_s_lo["engine"], "fpo")

        r_s_hi = recommend_farfield_engine(n_phi=3, is_dual=False, D_over_lam=500.0, theta_max_deg=15.0)
        self.assertEqual(r_s_hi["engine"], "full_gbma_v2")


if __name__ == "__main__":
    unittest.main()
