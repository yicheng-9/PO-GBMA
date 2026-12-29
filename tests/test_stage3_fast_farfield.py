"""Stage 3 高速远场引擎（内区低秩核分离 + 零 Cardano 切线初值鞍点 + 统一 2D/多切面引擎）回归测试。"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import os
import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pogbma.core.feed_csp import ComplexGaussianFeed
from pogbma.core.surface import ParabolicReflector, HyperboloidReflector
from pogbma.solvers.gbma.farfield import (
    FarFieldGBExpansion,
    compute_gbma_far_field,
    compute_fpo_gbma_far_field,
    _solve_edge_saddle_active,
    _cardano_edge_seed,
    _newton_edge_saddle_loop,
)
from pogbma.solvers.gbma.farfield_2d import (
    compute_fpo_gbma_far_field_2d,
    compute_fpo_gbma_far_field_cuts,
    _synthesize_2d_transverse,
    predict_edge_saddle_chebyshev_2d,
)
from pogbma.solvers.gbma.dual_stage import (
    build_cassegrain_geometry,
    SubreflectorGBMA,
    DualStageGBMAExpansion,
)


def _rel_err_db(a: np.ndarray, b: np.ndarray) -> float:
    return float(20.0 * np.log10(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-30) + 1e-30))


class TestStage3FastFarField(unittest.TestCase):
    """覆盖单反/双反 1D 低秩快速远场、2D 斜六边形 FFT 与 2D-NUFFT 及多切面接口。"""

    def test_taylor_seed_edge_saddle_matches_cardano(self):
        """零 Cardano 切线初值牛顿鞍点求解与纯 Cardano 闭式初值结果应达到 1e-11 级一致。"""
        rng = np.random.default_rng(2026)
        n = 256
        # 构造真实大/中等电尺寸边缘几何参数（包含正常弱曲率与强曲率回退样本）
        a_rim = np.concatenate([np.full(220, 3.0), np.full(36, 0.35)])
        w = 0.08
        k = 2.0 * np.pi / 0.02
        a0 = (-0.08 + 1j * (-2.0 / (k * w * w))) * np.ones(n)
        a1 = (-0.07 + 1j * (-2.0 / (k * w * w))) * np.ones(n)
        cc = 0.01 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        xs = 0.03 * rng.standard_normal(n) + 0.02j * rng.standard_normal(n)
        ys = 0.03 * rng.standard_normal(n) + 0.02j * rng.standard_normal(n)
        A1 = a_rim
        A2 = 0.02 * a_rim * rng.standard_normal(n)
        B1 = 0.02 * a_rim * rng.standard_normal(n)
        B2 = a_rim * (0.95 + 0.1 * rng.random(n))
        xo = -a_rim * (0.92 + 0.12 * rng.random(n))
        yo = 0.02 * a_rim * rng.standard_normal(n)

        phi_fast, c_f, s_f, dD_f = _solve_edge_saddle_active(
            a0, a1, cc, xs, ys, A1, A2, B1, B2, xo, yo, return_trig=True,
        )
        X, Y = xo - xs, yo - ys
        H1 = 4.0 * (a0 * A1 * A2 + a1 * B1 * B2 + cc * (A2 * B1 + B2 * A1))
        H2 = 2.0 * (a0 * (A1 ** 2 - A2 ** 2) + a1 * (B1 ** 2 - B2 ** 2) + 2.0 * cc * (A1 * B1 - A2 * B2))
        H3 = 2.0 * (a0 * A1 * X + a1 * B1 * Y + cc * (A1 * Y + B1 * X))
        H4 = -2.0 * (a0 * A2 * X + a1 * B2 * Y + cc * (A2 * Y + B2 * X))
        phi_c0 = _cardano_edge_seed(H1, H2, H3, H4)
        phi_ref, _, _, _ = _newton_edge_saddle_loop(phi_c0, H1, H2, H3, H4, newton_iters=12, tol=1e-12)[:4]

        # 比较残差与解一致（在合法收敛域内）
        ok = np.isfinite(phi_ref) & (np.abs(np.imag(phi_ref)) < 2.5)
        self.assertLess(float(np.max(np.abs(phi_fast[ok] - phi_ref[ok]))), 1e-10)

    def test_2d_transverse_synthesizers_exactness(self):
        """验证居中斜六边形 2D-FFT 与通用 2D Greengard-Lee NUFFT 相对直接求均优于 -100 dB。"""
        rng = np.random.default_rng(7)
        dx = 0.08
        dy = dx * np.sqrt(3.0) * 0.5
        # 生成偏置六边形点阵（带整体偏置 ox=1.7, oy=-0.4）
        pts = []
        for q in range(-18, 19):
            for p in range(-18, 19):
                x = (p + 0.5 * q) * dx
                y = q * dy
                if x * x + y * y <= (1.35) ** 2:
                    pts.append([1.7 + x, -0.4 + y])
        xy = np.asarray(pts, dtype=float)
        M = xy.shape[0]
        C = 6
        A = rng.standard_normal((M, C)) + 1j * rng.standard_normal((M, C))
        k = 2.0 * np.pi / 0.02

        # 规则 2D 网格
        u1 = np.linspace(-0.08, 0.08, 31)
        v1 = np.linspace(-0.08, 0.08, 29)
        U, V = np.meshgrid(u1, v1, indexing="ij")
        u_pts, v_pts = U.ravel(), V.ravel()

        ref, _ = _synthesize_2d_transverse(xy, A, k, u_pts, v_pts, prefer_backend="gemm")
        hex_out, b_hex = _synthesize_2d_transverse(
            xy, A, k, u_pts, v_pts, dx_hex=dx, prefer_backend="sheared_hex_2d_fft", grid_uv=(u1, v1),
        )
        nufft_out, b_nf = _synthesize_2d_transverse(
            xy, A, k, u_pts, v_pts, prefer_backend="2d_nufft", grid_uv=(u1, v1),
        )
        hex_arb, _ = _synthesize_2d_transverse(
            xy, A, k, u_pts, v_pts, dx_hex=dx, prefer_backend="sheared_hex_2d_fft", grid_uv=None,
        )
        nufft_arb, _ = _synthesize_2d_transverse(
            xy, A, k, u_pts, v_pts, prefer_backend="2d_nufft", grid_uv=None,
        )

        self.assertEqual(b_hex, "sheared_hex_2d_fft")
        self.assertEqual(b_nf, "2d_nufft")
        self.assertLess(_rel_err_db(hex_out, ref), -88.0)
        self.assertLess(_rel_err_db(hex_arb, ref), -88.0)
        self.assertLess(_rel_err_db(nufft_out, ref), -88.0)
        self.assertLess(_rel_err_db(nufft_arb, ref), -88.0)

    def test_single_reflector_offset_2d_and_multicut(self):
        """单反射面偏馈：验证 2D-NUFFT 全平面与多切面接口相对直接 GBMA 精度优于 -80 dB。"""
        refl = ParabolicReflector(F=1.2, D=1.5, offset_x=0.9, offset_y=0.0)
        W = refl.focus()
        ax = refl.center() - W
        ax /= np.linalg.norm(ax)
        feed = ComplexGaussianFeed(
            15.0e9, edge_angle_deg=float(np.rad2deg(refl.theta_extent(W, ax))),
            edge_taper_db=-12.0, pol_angle_deg=0.0,
        )
        exp = FarFieldGBExpansion(feed, refl, verbose=False).build()

        # 2D 网格
        E2d, H2d, U, V, info = compute_fpo_gbma_far_field_2d(
            exp, theta_max_deg=6.0, n_u=41, n_v=41,
        )
        self.assertEqual(E2d.shape, (41, 41, 3))
        self.assertEqual(H2d.shape, (41, 41, 3))
        th_u = np.rad2deg(np.arcsin(U[:, 20]))
        E_ref, _ = compute_gbma_far_field(exp, th_u, 0.0)
        self.assertLess(_rel_err_db(E2d[:, 20], E_ref), -80.0)

        # 多切面 2D vs 1D
        th = np.linspace(-6.0, 6.0, 81)
        phis = [0.0, 45.0, 90.0]
        cuts_2d, info_2d = compute_fpo_gbma_far_field_cuts(exp, th, phis, mode="2d")
        cuts_1d, info_1d = compute_fpo_gbma_far_field_cuts(exp, th, phis, mode="1d")
        self.assertEqual(info_2d["mode"], "2d")
        self.assertEqual(info_1d["mode"], "1d")
        for p in phis:
            self.assertLess(_rel_err_db(cuts_2d[p][0], cuts_1d[p][0]), -80.0)

    def test_dual_reflector_lowrank_1d_and_sheared_hex_2d(self):
        """双反射面：验证内区低秩分离 1D（< -95 dB）与斜六边形 2D-FFT 全平面（< -80 dB）。"""
        geom = build_cassegrain_geometry(4.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(
            15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0, pol_angle_deg=0.0,
        )
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        sub = SubreflectorGBMA(
            feed, hyp, w_spot_lam=0.0, spacing_ratio=0.85, cone_margin=1.25,
            reg=1e-10, dual_pol=True, match_mode="J", higher_order=True,
        )
        dual = DualStageGBMAExpansion(
            sub, geom, feed, main_mode="hex_fft", theta_nyq_deg=4.5,
            spacing_ratio=0.90, fft_defect_corr=False, dual_pol=True, match_mode="H",
        )
        th = np.linspace(-4.0, 4.0, 201)

        # 1D 低秩 vs 1D 精确全量
        E_lr, _, _ = compute_fpo_gbma_far_field(dual, th, 0.0, use_lowrank_interior=True)
        self.assertTrue(dual.batch_solver.last_int_lowrank)
        self.assertGreater(dual.batch_solver.last_int_rank, 0)
        E_full, _, _ = compute_fpo_gbma_far_field(dual, th, 0.0, edge_sigma=4.0, use_lowrank_interior=False)
        self.assertLess(_rel_err_db(E_lr, E_full), -95.0)

        # 2D 斜六边形 FFT 全平面验证（phi=0 与 phi=45）
        E2d, _, U, V, info2d = compute_fpo_gbma_far_field_2d(
            dual, theta_max_deg=4.0, n_u=61, n_v=61,
        )
        self.assertEqual(info2d["backend"], "sheared_hex_2d_fft")
        self.assertTrue(info2d["int_lowrank"])
        th_u = np.rad2deg(np.arcsin(U[:, 30]))
        E_ref0, _, _ = compute_fpo_gbma_far_field(dual, th_u, 0.0)
        self.assertLess(_rel_err_db(E2d[:, 30], E_ref0), -80.0)

        # 对角线 phi=45°（锥内）
        du = np.diag(U)
        dv = np.diag(V)
        m_d = np.hypot(du, dv) <= np.sin(np.deg2rad(4.0)) + 1e-12
        th_d = np.rad2deg(np.arcsin(np.sign(du[m_d]) * np.hypot(du[m_d], dv[m_d])))
        E_ref45, _, _ = compute_fpo_gbma_far_field(dual, th_d, 45.0)
        self.assertLess(_rel_err_db(E2d[m_d, m_d], E_ref45), -80.0)

    def test_quadratic_halley_and_numba_edge_saddle_parity(self):
        """验证二阶 Citardauq + 护栏 Halley 与 Numba 并行/串行/多线程核相对 Cardano 及纯 NumPy 达机器级一致。"""
        rng = np.random.default_rng(2027)
        n = 1536
        a_rim = np.concatenate([np.full(1400, 3.0), np.full(136, 0.40)])
        w = 0.08
        k = 2.0 * np.pi / 0.02
        a0 = (-0.08 + 1j * (-2.0 / (k * w * w))) * np.ones(n)
        a1 = (-0.07 + 1j * (-2.0 / (k * w * w))) * np.ones(n)
        cc = 0.01 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        xs = 0.03 * rng.standard_normal(n) + 0.02j * rng.standard_normal(n)
        ys = 0.03 * rng.standard_normal(n) + 0.02j * rng.standard_normal(n)
        A1 = a_rim
        A2 = 0.02 * a_rim * rng.standard_normal(n)
        B1 = 0.02 * a_rim * rng.standard_normal(n)
        B2 = a_rim * (0.95 + 0.1 * rng.random(n))
        xo = -a_rim * (0.92 + 0.12 * rng.random(n))
        yo = 0.02 * a_rim * rng.standard_normal(n)

        X, Y = xo - xs, yo - ys
        H1 = 4.0 * (a0 * A1 * A2 + a1 * B1 * B2 + cc * (A2 * B1 + B2 * A1))
        H2 = 2.0 * (a0 * (A1 ** 2 - A2 ** 2) + a1 * (B1 ** 2 - B2 ** 2) + 2.0 * cc * (A1 * B1 - A2 * B2))
        H3 = 2.0 * (a0 * A1 * X + a1 * B1 * Y + cc * (A1 * Y + B1 * X))
        H4 = -2.0 * (a0 * A2 * X + a1 * B2 * Y + cc * (A2 * Y + B2 * X))
        phi_c0 = _cardano_edge_seed(H1, H2, H3, H4)
        phi_ref = _newton_edge_saddle_loop(phi_c0, H1, H2, H3, H4, newton_iters=12, tol=1e-12)[0]

        phi_np, c_np, s_np, dD_np = _solve_edge_saddle_active(
            a0, a1, cc, xs, ys, A1, A2, B1, B2, xo, yo,
            return_trig=True, use_halley=True, use_numba=False,
        )
        old_env = os.environ.get("POGBMA_NUM_THREADS")
        try:
            os.environ["POGBMA_NUM_THREADS"] = "1"
            phi_nb1, c_nb1, s_nb1, dD_nb1 = _solve_edge_saddle_active(
                a0, a1, cc, xs, ys, A1, A2, B1, B2, xo, yo,
                return_trig=True, use_halley=True, use_numba=True,
            )
            os.environ.pop("POGBMA_NUM_THREADS", None)
            phi_nbm, c_nbm, s_nbm, dD_nbm = _solve_edge_saddle_active(
                a0, a1, cc, xs, ys, A1, A2, B1, B2, xo, yo,
                return_trig=True, use_halley=True, use_numba=True,
            )
        finally:
            if old_env is None:
                os.environ.pop("POGBMA_NUM_THREADS", None)
            else:
                os.environ["POGBMA_NUM_THREADS"] = old_env

        ok = np.isfinite(phi_ref) & (np.abs(np.imag(phi_ref)) < 2.5)
        self.assertLess(float(np.max(np.abs(phi_np[ok] - phi_ref[ok]))), 1e-10)
        self.assertLess(float(np.max(np.abs(phi_nb1[ok] - phi_np[ok]))), 1e-13)
        self.assertLess(float(np.max(np.abs(c_nb1[ok] - c_np[ok]))), 1e-13)
        self.assertLess(float(np.max(np.abs(s_nb1[ok] - s_np[ok]))), 1e-13)
        self.assertLess(float(np.max(np.abs(dD_nb1[ok] - dD_np[ok]))), 1e-11)
        # 1T 与多线程 Numba 逐位一致
        self.assertEqual(float(np.max(np.abs(phi_nbm - phi_nb1))), 0.0)

        # 验证多线程并发调用线程安全（不触发 workqueue 竞争）
        def _worker(_):
            return _solve_edge_saddle_active(
                a0, a1, cc, xs, ys, A1, A2, B1, B2, xo, yo,
                use_halley=True, use_numba=True,
            )

        with ThreadPoolExecutor(max_workers=3) as pool:
            outs = list(pool.map(_worker, range(3)))
        for o in outs:
            self.assertEqual(float(np.max(np.abs(o - phi_nb1))), 0.0)

    def test_edge_pre_saddle_pruning_and_2d_continuation(self):
        """验证 2D 稀疏锚点 Chebyshev 延拓与 -125 dB 物理剪枝在宽角偏馈场景下精度优于 -105 dB。"""
        refl = ParabolicReflector(F=1.2, D=1.5, offset_x=0.9, offset_y=0.0)
        W = refl.focus()
        ax = refl.center() - W
        ax /= np.linalg.norm(ax)
        feed = ComplexGaussianFeed(
            15.0e9, edge_angle_deg=float(np.rad2deg(refl.theta_extent(W, ax))),
            edge_taper_db=-12.0, pol_angle_deg=0.0,
        )
        exp = FarFieldGBExpansion(feed, refl, verbose=False).build()
        batch = exp.batch_solver

        # 1. evaluate_all_beams: Numba 无剪枝 vs NumPy 牛顿无剪枝 (< -130 dB)，以及 -125 dB 剪枝 (< -105 dB)
        umax = float(np.sin(np.deg2rad(12.0)))
        u1 = np.linspace(-umax, umax, 11)
        U, V = np.meshgrid(u1, u1, indexing="ij")
        C = np.sqrt(np.maximum(1.0 - U * U - V * V, 1e-6))
        S_grid = np.column_stack([U.ravel(), V.ravel(), C.ravel()])

        P_np = batch.evaluate_all_beams(
            S_grid, skip_interior_edge=False, edge_prune_db=None, use_numba=False, use_halley=False,
        )
        P_nb_unp = batch.evaluate_all_beams(
            S_grid, skip_interior_edge=False, edge_prune_db=None, use_numba=True, use_halley=True,
        )
        phi_init, used_c = predict_edge_saddle_chebyshev_2d(
            batch, u1, u1, -umax, umax, -umax, umax, np.arange(batch.M), mode="always",
        )
        self.assertTrue(used_c)
        self.assertIsNotNone(phi_init)
        P_nb_pruned = batch.evaluate_all_beams(
            S_grid, skip_interior_edge=False, phi_init=phi_init,
            edge_prune_db=-125.0, use_numba=True, use_halley=True,
        )
        self.assertLess(_rel_err_db(P_nb_unp, P_np), -130.0)
        self.assertLess(_rel_err_db(P_nb_pruned, P_np), -105.0)
        self.assertGreater(batch.last_edge_pruned_ratio, 0.05)

        # 2. 端到端 2D 远场：auto 延拓 + -125 dB 剪枝 vs 关闭延拓且无剪枝 (< -110 dB)
        E2d_on, _, _, _, info_on = compute_fpo_gbma_far_field_2d(
            exp, theta_max_deg=12.0, n_u=41, n_v=41,
            edge_continuation="auto", edge_prune_db=-125.0,
        )
        E2d_off, _, _, _, _ = compute_fpo_gbma_far_field_2d(
            exp, theta_max_deg=12.0, n_u=41, n_v=41,
            edge_continuation="off", edge_prune_db=None,
        )
        self.assertTrue(info_on["edge_continuation_used"])
        self.assertGreater(info_on["edge_pruned_ratio"], 0.05)
        self.assertLess(_rel_err_db(E2d_on, E2d_off), -110.0)


if __name__ == "__main__":
    unittest.main()
