"""双极化矢量高斯波束展开与散射求解器单元测试。"""
from __future__ import annotations
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pogbma.core.feed_csp import ComplexGaussianFeed
from pogbma.core.surface import ParabolicReflector, HyperboloidReflector, LocalSurfaceModel
from pogbma.core.ticra_field import (
    project_polarization,
    safe_db,
    spherical_hats,
    load_cut_file,
    compare_pattern_cuts,
)
from pogbma.mesh.quadrature import po_mesh_sizes, generate_parabolic_quadrature
from pogbma.solvers.po.po_solver import compute_po_far_field
from pogbma.solvers.gbma import gb_single as gs
from pogbma.solvers.gbma import gb_farfield as gff
from pogbma.solvers.gbma.farfield import (
    GBBeamEntry,
    BatchChouPathakSolver,
    VectorSurfaceGBExpansion,
    compute_gbma_far_field,
    compute_fpo_gbma_far_field,
)
from pogbma.solvers.gbma.nearfield import BatchChouPathakNearFieldSolver
from pogbma.solvers.gbma.vector_expand import (
    build_beam_pol_basis,
    fit_local_vector_gb_beams,
    fit_farfield_vector_gb_beams,
    evaluate_local_vector_gb_field,
)
from pogbma.solvers.gbma.dual_stage import (
    build_cassegrain_geometry,
    SubreflectorGBMA,
    DualStageGBMAExpansion,
)


class TestDualPolVectorGBMA(unittest.TestCase):
    def test_dual_pol_beam_exact_linearity_farfield_and_nearfield(self):
        """验证单束/批量远场与近场求解器对 (H0_x, H0_y) 满足严格线性叠加性（误差 < 1e-13）。"""
        freq = 30e9
        k = 2.0 * np.pi * freq / 299792458.0
        refl = ParabolicReflector(F=0.6, D=1.0, offset_x=0.4, offset_y=0.1)
        O = np.array([0.45, 0.12, float(refl.z(0.45, 0.12))])
        lm = LocalSurfaceModel(0.6, 1.0, 0.4, 0.1, O)
        d = O - refl.focus()
        d_m = float(np.linalg.norm(d))
        d /= d_m

        e1, e2, _ = build_beam_pol_basis(d[None, :], np.array([[0.0, 1.0, 0.0]]))
        Rl = np.stack([lm.xhat, lm.yhat, lm.zhat])
        cx, cy = 1.3 - 0.7j, -0.45 + 0.82j

        bm_x = gs.GaussianBeam(0.08, d_m, Rl @ d, Rl @ e1[0], k=k, H0_complex=cx, H0_y_complex=0.0j)
        bm_y = gs.GaussianBeam(0.08, d_m, Rl @ d, Rl @ e2[0], k=k, H0_complex=cy, H0_y_complex=0.0j)
        bm_xy = gs.GaussianBeam(0.08, d_m, Rl @ d, Rl @ e1[0], k=k, H0_complex=cx, H0_y_complex=cy)

        # 1. 验证单束入射磁场严格线性
        pts_loc = np.array([[0.02, -0.03, 0.01], [-0.04, 0.05, -0.02]])
        np.testing.assert_allclose(bm_xy.H(pts_loc), bm_x.H(pts_loc) + bm_y.H(pts_loc), rtol=1e-13, atol=1e-14)

        # 2. 验证远场 BatchChouPathakSolver 严格线性
        S, _, _ = spherical_hats(np.linspace(-5.0, 5.0, 21), 37.0)
        ex = GBBeamEntry(O, d_m, d, lm, bm_x, cx, True)
        ey = GBBeamEntry(O, d_m, d, lm, bm_y, cy, True)
        exy = GBBeamEntry(O, d_m, d, lm, bm_xy, cx, True)
        Px = BatchChouPathakSolver([ex], k).evaluate_all_beams(S)
        Py = BatchChouPathakSolver([ey], k).evaluate_all_beams(S)
        Pxy = BatchChouPathakSolver([exy], k).evaluate_all_beams(S)
        np.testing.assert_allclose(Pxy, Px + Py, rtol=1e-13, atol=1e-11)

        # 3. 验证近场 BatchChouPathakNearFieldSolver 严格线性（E 与 H 同时校验）
        obs = np.array([[0.2, 0.1, 2.0], [0.5, -0.3, 2.5], [0.0, 0.0, 3.0]])
        PEx, PHx, _ = BatchChouPathakNearFieldSolver(BatchChouPathakSolver([ex], k)).evaluate_envelopes(obs, return_H=True)
        PEy, PHy, _ = BatchChouPathakNearFieldSolver(BatchChouPathakSolver([ey], k)).evaluate_envelopes(obs, return_H=True)
        PExy, PHxy, _ = BatchChouPathakNearFieldSolver(BatchChouPathakSolver([exy], k)).evaluate_envelopes(obs, return_H=True)
        np.testing.assert_allclose(PExy, PEx + PEy, rtol=1e-13, atol=1e-11)
        np.testing.assert_allclose(PHxy, PHx + PHy, rtol=1e-13, atol=1e-11)

    def test_vector_expand_exact_recovery_local_and_farfield(self):
        """验证双极化局域展开（稠密/稀疏、H/J 模式）与远场矢量展开可精确还原合成双极化场。"""
        k = 2.0 * np.pi * 30e9 / 299792458.0
        refl = ParabolicReflector(F=0.6, D=0.6, offset_x=0.2, offset_y=0.0)
        W = refl.focus()
        ax = refl.center() - W
        ax /= np.linalg.norm(ax)

        dirs_b = gff.rotate_to_global(gff.hex_directions_chou2001(0.35, 0.12), ax)
        O_k = np.array([refl.hit_ray(W, d) for d in dirs_b], dtype=float)
        d_m = np.linalg.norm(O_k - W[None, :], axis=1)
        e1_k, e2_k, dirs_k = build_beam_pol_basis(dirs_b)
        M = len(O_k)

        w_spot = 0.05
        Q0 = (1.0 / d_m) - 1j * (2.0 / (k * w_spot * w_spot))
        invQ = 1.0 / Q0
        L_arr, b_arr = np.real(invQ), np.imag(invQ)

        rng = np.random.default_rng(7)
        cx_true = rng.normal(size=M) + 1j * rng.normal(size=M)
        cy_true = 0.4 * (rng.normal(size=M) + 1j * rng.normal(size=M))

        dirs_t = gff.rotate_to_global(gff.hex_directions_chou2001(0.35, 0.055), ax)
        pts_t = np.array([refl.hit_ray(W, d) for d in dirs_t], dtype=float)
        _, nrm_t, _ = refl.surface_frame_global(pts_t[:, 0], pts_t[:, 1])
        H_true = evaluate_local_vector_gb_field(O_k, dirs_k, e1_k, e2_k, L_arr, b_arr, cx_true, cy_true, k, pts_t)

        for sparse_flag in (False, True):
            for mode in ("H", "J"):
                cx_fit, cy_fit, stats = fit_local_vector_gb_beams(
                    O_k, dirs_k, e1_k, e2_k, L_arr, b_arr, k,
                    pts_t, H_true, normals_test=nrm_t,
                    match_mode=mode, sparse=sparse_flag,
                    cutoff_radius=0.5, reg=1e-12, cg_rtol=1e-9,
                )
                self.assertLess(stats["h_rel_err"], 1e-4)
                np.testing.assert_allclose(cx_fit, cx_true, rtol=1e-3, atol=1e-3)
                np.testing.assert_allclose(cy_fit, cy_true, rtol=1e-3, atol=1e-3)

        # 验证远场矢量展开精确还原
        b_ff = 0.04
        cos_g = np.clip(dirs_t @ dirs_k.T, -1.0, 1.0)
        env = np.exp(-0.5 * k * b_ff * (1.0 - cos_g ** 2))
        inv_cg = 1.0 / np.maximum(cos_g, 0.2)
        p1 = e1_k[None, :, :] - ((dirs_t @ e1_k.T) * inv_cg)[:, :, None] * dirs_k[None, :, :]
        p2 = e2_k[None, :, :] - ((dirs_t @ e2_k.T) * inv_cg)[:, :, None] * dirs_k[None, :, :]
        F_true = np.einsum("m,nm,nmc->nc", cx_true, env, p1) + np.einsum("m,nm,nmc->nc", cy_true, env, p2)

        cx_ff, cy_ff, st_ff = fit_farfield_vector_gb_beams(dirs_k, e1_k, e2_k, k, b_ff, dirs_t, F_true, reg=1e-12)
        self.assertLess(st_ff["lsq_rel_err"], 1e-6)
        np.testing.assert_allclose(cx_ff, cx_true, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(cy_ff, cy_true, rtol=1e-4, atol=1e-4)

    def test_elliptical_crosspol_feed_on_offset_paraboloid_vs_po(self):
        """验证含强交叉/椭圆极化分量馈源照射偏馈抛物面时，双极化矢量 GBMA 同时精确匹配 PO 的 CO 与 CX。"""
        freq = 30e9
        D, F, ox, oy = 0.8, 0.5, 0.35, 0.0
        feed_co = ComplexGaussianFeed(freq, edge_angle_deg=40.0, edge_taper_db=-12.0, pol_angle_deg=0.0)
        feed_cx = ComplexGaussianFeed(freq, edge_angle_deg=40.0, edge_taper_db=-12.0, pol_angle_deg=90.0)
        alpha = 0.20 * np.exp(1j * np.pi / 3.0)

        refl = ParabolicReflector(F, D, ox, oy)
        focus = refl.focus()
        feed_axis = refl.center() - focus
        feed_axis /= np.linalg.norm(feed_axis)

        def mixed_H(pts):
            _, h1 = feed_co.fields(pts, focus, feed_axis)
            _, h2 = feed_cx.fields(pts, focus, feed_axis)
            return h1 + alpha * h2

        th = np.linspace(-5.0, 5.0, 101)
        nr, na = po_mesh_sizes(D, feed_co.lam, theta_max_deg=10.0, max_step_lam=0.45)
        pos, nrm, w, _ = generate_parabolic_quadrature(F, D, nr, na, offset_x=ox, offset_y=oy, mesh_mode="polar_ring")
        E_po, _ = compute_po_far_field(pos, nrm, w, mixed_H(pos), feed_co.k, th, 0.0)
        e1_po, e2_po = project_polarization(E_po, th, 0.0)
        ref = {"theta": th, "phi": 0.0, "e1": e1_po, "e2": e2_po}

        pol_ref_fn = lambda dirs: gff.feed_far_polarization(feed_co, dirs, feed_axis)[1]
        exp_sc = VectorSurfaceGBExpansion(
            refl, focus, feed_co.k, mixed_H, w_spot_lam=4.5, reg=1e-7,
            pol_ref_fn=pol_ref_fn, dual_pol=False,
        )
        exp_dp = VectorSurfaceGBExpansion(
            refl, focus, feed_co.k, mixed_H, w_spot_lam=4.5, reg=1e-7,
            pol_ref_fn=pol_ref_fn, dual_pol=True, match_mode="H",
        )

        E_sc, _ = compute_gbma_far_field(exp_sc, th, 0.0)
        E_dp, _ = compute_gbma_far_field(exp_dp, th, 0.0)
        e1_sc, e2_sc = project_polarization(E_sc, th, 0.0)
        e1_dp, e2_dp = project_polarization(E_dp, th, 0.0)

        m_sc_cx = compare_pattern_cuts(ref, {"theta": th, "phi": 0.0, "e1": e1_sc, "e2": e2_sc}, "cx")
        m_dp_co = compare_pattern_cuts(ref, {"theta": th, "phi": 0.0, "e1": e1_dp, "e2": e2_dp}, "co")
        m_dp_cx = compare_pattern_cuts(ref, {"theta": th, "phi": 0.0, "e1": e1_dp, "e2": e2_dp}, "cx")

        # 标量模式彻底丢失交叉极化；双极化模式 CO 与 CX 均高精度还原
        self.assertGreater(abs(m_sc_cx["peak_diff_db"]), 15.0)
        self.assertLess(abs(m_dp_co["peak_diff_db"]), 0.08)
        self.assertLess(m_dp_co["max_amp_err_db"], -38.0)
        self.assertLess(abs(m_dp_cx["peak_diff_db"]), 0.1)
        self.assertLess(m_dp_cx["max_amp_err_db"], -35.0)

    def test_cassegrain_dual_pol_phi45_cx_vs_grasp(self):
        """验证双极化 Full-GBMA 在 15 GHz 卡塞格伦 φ=45° 切面对标 GRASP SE 24.0 的交叉极化修复效果。"""
        ref_path = ROOT / "data" / "grasp_ref" / "dual_grasp.cut"
        if not ref_path.exists():
            self.skipTest("缺少 GRASP 参考文件 dual_grasp.cut")

        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        sub = SubreflectorGBMA(feed, hyp, w_spot_lam=4.0, cone_margin=1.15, reg=1e-6, dual_pol=True, match_mode="H")
        dual = DualStageGBMAExpansion(
            sub, geom, feed,
            main_w_scale=1.25, cone_margin=1.15, reg=1e-6,
            interp_k_rho=56, interp_k_phi=16,
            main_mode="local_sparse", theta_nyq_deg=2.2,
            dual_pol=True, match_mode="H",
        )
        th = np.linspace(-2.0, 2.0, 201)
        E45, _, _ = compute_fpo_gbma_far_field(dual, th, 45.0, n_cheb_nodes=32)
        e1, e2 = project_polarization(E45, th, 45.0)
        ref45 = load_cut_file(ref_path)[1]
        tst = {"theta": th, "phi": 45.0, "e1": e1, "e2": e2}
        m_co = compare_pattern_cuts(ref45, tst, "co")
        m_cx = compare_pattern_cuts(ref45, tst, "cx")

        self.assertLess(abs(m_co["peak_diff_db"]), 0.05)
        self.assertLess(m_co["max_amp_err_db"], -40.0)
        # 在 -66.8 dB 超低交叉极化水平下：相比旧版标量 -22.4 dB 峰偏，双极化将峰偏压至 2.5 dB 以内、RMS 优于 -20 dB
        self.assertLess(abs(m_cx["peak_diff_db"]), 2.5)
        self.assertLess(m_cx["rms_amp_err_db"], -20.0)


if __name__ == "__main__":
    unittest.main()
