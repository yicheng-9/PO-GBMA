"""核心物理基准、3D 坐标系、通用二次曲面主曲率与 .cut I/O 单元测试。"""
from __future__ import annotations
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pogbma.core.coordinates import CoordinateFrame
from pogbma.core.feed_csp import ComplexGaussianFeed, verify_feed_physics
from pogbma.core.surface import (
    ParabolicReflector,
    HyperboloidReflector,
    EllipsoidReflector,
    FlatReflector,
    LocalSurfaceModel,
    LocalHyperboloidModel,
)
from pogbma.core.ticra_field import (
    save_cut_file,
    save_combined_cut_file,
    load_cut_file,
    compare_pattern_cuts,
)
from pogbma.solvers.po.ptd_solver import verify_ptd_physics
from pogbma.solvers.gbma.dual_stage import build_cassegrain_geometry


class TestCorePhysics(unittest.TestCase):
    def test_feed_maxwell_and_power(self):
        feed = ComplexGaussianFeed(freq=30e9, edge_angle_deg=35.0, edge_taper_db=-12.0)
        res = verify_feed_physics(feed, np.array([0.0, 0.0, 0.6]), np.array([0.0, 0.0, -1.0]), verbose=False)
        self.assertLess(res["err_faraday"], 1e-6)
        self.assertLess(res["err_ampere"], 1e-6)
        self.assertLess(res["power_rel_err"], 1e-9)
        self.assertLess(res["eh_ratio_err"], 1e-5)

    def test_ptd_sommerfeld_exact(self):
        err_tm, err_te, finite_ok = verify_ptd_physics(verbose=False)
        self.assertLess(err_tm, 1e-13)
        self.assertLess(err_te, 1e-13)
        self.assertTrue(finite_ok)

    def test_coordinate_frame_roundtrip_and_compose(self):
        f1 = CoordinateFrame.from_euler_zyz([1.2, -0.5, 3.0], theta_deg=25.0, phi_deg=40.0, psi_deg=-15.0)
        f2 = CoordinateFrame.from_axis_angle([0.3, 0.7, -0.4], [1.0, 2.0, 3.0], angle_deg=53.0)
        fc = f1.compose(f2)

        rng = np.random.default_rng(42)
        pts = rng.normal(size=(20, 3))
        vecs = rng.normal(size=(20, 3))

        pts_back = fc.point_to_global(fc.point_to_local(pts))
        vecs_back = fc.vec_to_global(fc.vec_to_local(vecs))
        np.testing.assert_allclose(pts_back, pts, atol=1e-12)
        np.testing.assert_allclose(vecs_back, vecs, atol=1e-12)

        # 验证复合变换一致性: fc.to_global(p) == f1.to_global(f2.to_global(p))
        np.testing.assert_allclose(fc.point_to_global(pts), f1.point_to_global(f2.point_to_global(pts)), atol=1e-12)
        # 验证逆变换
        inv_fc = fc.inverse()
        np.testing.assert_allclose(inv_fc.point_to_global(pts), fc.point_to_local(pts), atol=1e-12)

    def test_local_quadratic_surface_matches_analytic(self):
        # 1. 偏馈抛物面: 通用 Weingarten local_model vs 解析 LocalSurfaceModel
        p_refl = ParabolicReflector(F=0.6, D=1.0, offset_x=0.5, offset_y=0.1)
        O_p = np.array([0.42, 0.18, float(p_refl.z(0.42, 0.18))])
        lm_gen = p_refl.local_model(O_p)
        lm_ana = LocalSurfaceModel(0.6, 1.0, 0.5, 0.1, O_p)

        np.testing.assert_allclose(lm_gen.zhat, lm_ana.zhat, atol=1e-12)
        np.testing.assert_allclose(
            sorted([lm_gen.kappa1, lm_gen.kappa2]),
            sorted([lm_ana.kappa1, lm_ana.kappa2]),
            rtol=1e-12,
        )

        # 2. 卡塞格伦凸双曲面: 通用 local_model vs LocalHyperboloidModel
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        h_refl = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        O_h = np.array([0.21, -0.14, float(h_refl.z(0.21, -0.14))])
        lm_h_gen = h_refl.local_model(O_h)
        lm_h_ana = LocalHyperboloidModel(h_refl, O_h)

        np.testing.assert_allclose(lm_h_gen.zhat, lm_h_ana.zhat, atol=1e-12)
        np.testing.assert_allclose(
            sorted([lm_h_gen.kappa1, lm_h_gen.kappa2]),
            sorted([lm_h_ana.kappa1, lm_h_ana.kappa2]),
            rtol=1e-12,
        )

        # 3. 凹椭球面顶点处主曲率验证: z = z0 - a*sqrt(1 - rho^2/b^2) => kappa = -a/b^2
        e_refl = EllipsoidReflector(a_e=1.5, b_e=1.0, z0=2.0, D=0.6)
        O_e = np.array([0.0, 0.0, float(e_refl.z(0.0, 0.0))])
        lm_e = e_refl.local_model(O_e)
        np.testing.assert_allclose([lm_e.kappa1, lm_e.kappa2], [-1.5, -1.5], rtol=1e-12)

        # 4. 倾斜平面折叠镜: 主曲率必须严格为 0 且 R1/R2 = inf
        frame_tilt = CoordinateFrame.from_axis_angle([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 45.0)
        f_refl = FlatReflector(D=0.5, frame=frame_tilt)
        O_f = f_refl.center()
        lm_f = f_refl.local_model(O_f)
        np.testing.assert_allclose([lm_f.kappa1, lm_f.kappa2], [0.0, 0.0], atol=1e-15)
        self.assertTrue(np.isinf(lm_f.R1) and np.isinf(lm_f.R2))

    def test_cut_io_co_cx_separation_and_comparison(self):
        th = np.linspace(-2.0, 2.0, 41)
        e1 = 10.0 * np.exp(-th ** 2) * np.exp(0.3j)
        e2 = 0.5 * th * np.exp(-th ** 2) * np.exp(-0.5j)

        with tempfile.TemporaryDirectory() as tmp:
            p_single = Path(tmp) / "single.cut"
            save_cut_file(p_single, th, e1, e2, phi_deg=45.0)
            loaded = load_cut_file(p_single)
            self.assertEqual(len(loaded), 1)
            np.testing.assert_allclose(loaded[0]["e1"], e1, rtol=1e-7, atol=1e-10)
            np.testing.assert_allclose(loaded[0]["e2"], e2, rtol=1e-7, atol=1e-10)
            # 确保 co_dbi 与 cx_dbi 严格分离（不再把 |e1|^2+|e2|^2 混在一起）
            self.assertGreater(np.max(loaded[0]["co_dbi"]) - np.max(loaded[0]["cx_dbi"]), 20.0)

            p_comb = Path(tmp) / "combined.cut"
            save_combined_cut_file(p_comb, [
                {"theta": th, "phi": 0.0, "e1": e1, "e2": e2},
                {"theta": th, "phi": 90.0, "e1": -e1, "e2": e2},
            ])
            loaded_c = load_cut_file(p_comb)
            self.assertEqual(len(loaded_c), 2)
            # 测试反相 180° 的两条切面在 compare_pattern_cuts 下复场误差应为机器零
            metrics = compare_pattern_cuts(loaded_c[0], loaded_c[1], component="co")
            self.assertLess(abs(metrics["peak_diff_db"]), 1e-6)
            self.assertLess(metrics["max_complex_err_db"], -120.0)


if __name__ == "__main__":
    unittest.main()
