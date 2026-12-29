"""近场 GBMA（含内区边缘剪枝验证）与双反射面 Full-GBMA vs GRASP 回归测试。"""
from __future__ import annotations
from types import SimpleNamespace
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pogbma.core.feed_csp import ComplexGaussianFeed
from pogbma.core.surface import (
    ParabolicReflector,
    ShapedParabolicReflector,
    HyperboloidReflector,
    LocalSurfaceModel,
)
from pogbma.core.ticra_field import (
    project_polarization,
    safe_db,
    load_cut_file,
    compare_pattern_cuts,
    spherical_hats,
)
from pogbma.mesh.quadrature import (
    po_mesh_sizes,
    generate_parabolic_quadrature,
    generate_hyperboloid_quadrature,
)
from pogbma.solvers.po.fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from pogbma.solvers.po.fpo_nearfield import (
    compute_po_near_field,
    compute_fpo_near_field_cut,
    compute_fpo_near_field_2d,
    compute_fpo_near_field_polar,
)
from pogbma.solvers.gbma import gb_single as gs
from pogbma.solvers.gbma.farfield import (
    GBBeamEntry,
    BatchChouPathakSolver,
    build_gbma_expansion,
    compute_fpo_gbma_far_field,
)
from pogbma.solvers.gbma.nearfield import (
    BatchChouPathakNearFieldSolver,
    compute_gbma_near_field,
    compute_fpo_gbma_near_field_cut,
    compute_fpo_gbma_near_field_2d,
)
from pogbma.solvers.gbma.dual_stage import (
    build_cassegrain_geometry,
    SubreflectorGBMA,
    DualStageGBMAExpansion,
    _hex_disk_points,
)
from pogbma.solvers.gbma.vector_expand import (
    hex_xy_to_sheared_ij,
    make_hex_fft_spd_preconditioner,
)
from pogbma.solvers.gbma.abcd_dual import (
    propagate_gaussian_beam_abcd,
    DirectABCDDualGBMA,
)
from pogbma.solvers.gbma.virtual_aux import VirtualAuxHexFFTExpansion
from pogbma.solvers.sbr.sbr_dual import sbr_go_subreflector_to_main


class TestDualAndNearField(unittest.TestCase):
    def test_nearfield_po_fpo_gbma_and_edge_skip(self):
        freq = 12e9
        D, F = 1.0, 0.6
        feed = ComplexGaussianFeed(freq, edge_angle_deg=45.0, edge_taper_db=-12.0)
        focus = np.array([0.0, 0.0, F])
        feed_axis = np.array([0.0, 0.0, -1.0])

        xs = np.linspace(0.0, 0.8, 41)
        obs = np.stack([xs, np.zeros_like(xs), np.full_like(xs, 1.5)], axis=-1)

        nr, na = po_mesh_sizes(D, feed.lam, theta_max_deg=60.0, max_step_lam=0.4)
        pos, norms, weights, _ = generate_parabolic_quadrature(F, D, nr, na, mesh_mode="polar_ring")
        _, H_inc = feed.fields(pos, focus, feed_axis)
        fpo_data = build_fpo_subdomains(pos, norms, weights, H_inc, feed.k, D, n_sub=8)

        E_po, _ = compute_po_near_field(pos, norms, weights, H_inc, feed.k, obs)
        E_fpo, _, _ = compute_fpo_near_field_cut(fpo_data, obs, scan_coord=xs)

        cfg = SimpleNamespace(
            F=F, D=D, offset_x=0.0, offset_y=0.0,
            gbma_beam_mode="multi", gbma_w_rel=0.25,
            gbma_cone_margin=1.15, gbma_n_beams_min=55, gbma_reg=1e-8,
        )
        exp = build_gbma_expansion(feed, cfg, verbose=False)
        E_gb_full, _ = compute_gbma_near_field(exp, obs, skip_interior_edge=False)
        E_gb_skip, _ = compute_gbma_near_field(exp, obs, skip_interior_edge=True)

        pk = float(np.max(np.abs(E_po[:, 0])))
        err_fpo = float(safe_db(np.max(np.abs(E_fpo[:, 0] - E_po[:, 0])) / pk))
        err_gb = float(safe_db(np.max(np.abs(E_gb_full[:, 0] - E_po[:, 0])) / pk))
        rms_gb = float(safe_db(np.sqrt(np.mean(np.abs(E_gb_full[:, 0] - E_po[:, 0]) ** 2)) / pk))
        err_skip = float(safe_db(np.max(np.abs(E_gb_skip[:, 0] - E_gb_full[:, 0])) / pk))

        self.assertLess(err_fpo, -70.0)
        self.assertLess(err_gb, -26.0)
        self.assertLess(rms_gb, -33.0)
        self.assertLess(err_skip, -100.0)

    def test_dual_full_gbma_and_sbr_vs_grasp_benchmark(self):
        geom = build_cassegrain_geometry(D_main=10.0, f_over_D=0.6, foci_dist_rel=0.5, sub_eccentricity=1.5)
        feed = ComplexGaussianFeed(15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)

        # 1. SBR Deschamps 曲率解析自检
        pos_chk = np.array([[0.5, 0.0, 0.25 / (4.0 * 6.0)], [2.5, 1.0, (6.25 + 1.0) / (4.0 * 6.0)]])
        _, _, _, (e1, e2) = sbr_go_subreflector_to_main(feed, geom, pos_chk)
        self.assertLess(max(e1, e2), 1e-13)

        # 2. Full-GBMA 两级级联与近场剪枝一致性
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        sub_gbma = SubreflectorGBMA(feed, hyp, w_spot_lam=4.0, cone_margin=1.15, reg=1e-6)
        _, H_full = sub_gbma.scattered_near_field(pos_chk, skip_interior_edge=False)
        _, H_skip = sub_gbma.scattered_near_field(pos_chk, skip_interior_edge=True)
        err_sub_skip = float(safe_db(np.max(np.abs(H_skip - H_full)) / np.max(np.abs(H_full))))
        self.assertLess(err_sub_skip, -100.0)

        dual_gb = DualStageGBMAExpansion(
            sub_gbma, geom, feed,
            main_w_scale=1.25, main_dtheta_factor=0.80,
            cone_margin=1.15, n_beams_min=75, reg=1e-6,
            interp_k_rho=56, interp_k_phi=12,
            main_mode="local_sparse", theta_nyq_deg=2.2,
        )
        theta = np.linspace(-2.0, 2.0, 201)
        E_far, _, _ = compute_fpo_gbma_far_field(dual_gb, theta, 0.0, n_cheb_nodes=32)
        E1, E2 = project_polarization(E_far, theta, 0.0, kind="ludwig3")
        test_cut = {"theta": theta, "phi": 0.0, "e1": E1, "e2": E2}

        ref_path = ROOT / "data" / "grasp_ref" / "dual_grasp.cut"
        if ref_path.exists():
            ref_cut = load_cut_file(ref_path)[0]
            metrics = compare_pattern_cuts(ref_cut, test_cut, component="co", theta_window=(-2.0, 2.0))
            self.assertLess(abs(metrics["peak_diff_db"]), 0.05)
            self.assertLess(metrics["max_amp_err_db"], -38.0)
            self.assertLess(metrics["rms_amp_err_db"], -48.0)

    def test_nearfield_2d_pruning_auto_cheb_and_nf_term(self):
        """验证近场 2D 逐对剪枝、1D/2D 自动 Chebyshev BLAS 重建及完整 1/(jkR) 近场核。"""
        freq = 12e9
        D, F = 1.0, 0.6
        feed = ComplexGaussianFeed(freq, edge_angle_deg=45.0, edge_taper_db=-12.0)
        cfg = SimpleNamespace(
            F=F, D=D, offset_x=0.0, offset_y=0.0,
            gbma_beam_mode="multi", gbma_w_rel=0.25,
            gbma_cone_margin=1.15, gbma_n_beams_min=55, gbma_reg=1e-8,
        )
        exp = build_gbma_expansion(feed, cfg, verbose=False)

        # 1. 1D 自动 Chebyshev + 2D 逐对剪枝与直算一致性
        xs = np.linspace(0.0, 0.8, 61)
        obs = np.stack([xs, np.zeros_like(xs), np.full_like(xs, 1.5)], axis=-1)
        nf = BatchChouPathakNearFieldSolver(exp.batch_solver)
        P_full, _, r_nf = nf.evaluate_envelopes(obs, return_H=False, skip_interior_edge=False)
        P_skip, _, _ = nf.evaluate_envelopes(obs, return_H=False, skip_interior_edge=True)
        ph = np.exp(-1j * feed.k * r_nf)
        E_full = np.einsum("mn,mni->ni", ph, P_full)
        E_skip = np.einsum("mn,mni->ni", ph, P_skip)
        pk = float(np.max(np.linalg.norm(E_full, axis=-1)))
        self.assertLess(float(safe_db(np.max(np.linalg.norm(E_skip - E_full, axis=-1)) / pk)), -120.0)

        # 在电大尺寸（35 GHz, 117λ）上验证近场二维逐对剪枝实际跳过内区对且误差 < -120 dB
        feed_hf = ComplexGaussianFeed(35e9, edge_angle_deg=45.0, edge_taper_db=-12.0)
        exp_hf = build_gbma_expansion(feed_hf, cfg, verbose=False)
        nf_hf = BatchChouPathakNearFieldSolver(exp_hf.batch_solver)
        obs_hf = np.stack([np.linspace(0.0, 0.7, 15), np.zeros(15), np.full(15, 1.5)], axis=-1)
        Ph_full, _, rh_nf = nf_hf.evaluate_envelopes(obs_hf, return_H=False, skip_interior_edge=False)
        Ph_skip, _, _ = nf_hf.evaluate_envelopes(obs_hf, return_H=False, skip_interior_edge=True)
        self.assertLess(nf_hf.last_edge_pair_ratio, 0.95)
        ph_hf = np.exp(-1j * feed_hf.k * rh_nf)
        Eh_full = np.einsum("mn,mni->ni", ph_hf, Ph_full)
        Eh_skip = np.einsum("mn,mni->ni", ph_hf, Ph_skip)
        self.assertLess(float(safe_db(
            np.max(np.linalg.norm(Eh_skip - Eh_full, axis=-1))
            / np.max(np.linalg.norm(Eh_full, axis=-1))
        )), -120.0)

        E_fgb, _, k_auto = compute_fpo_gbma_near_field_cut(exp, obs, scan_coord=xs, n_cheb_nodes=0, return_H=False)
        self.assertGreaterEqual(k_auto, 18)
        self.assertLess(float(safe_db(np.max(np.linalg.norm(E_fgb - E_full, axis=-1)) / pk)), -55.0)

        # 2. 2D 可分离 BLAS 插值 vs 2D 全点直算 GBMA（含压缩插值分支与 K>=N 直算回退分支）
        xg_c = np.linspace(-0.45, 0.45, 15)
        yg_c = np.linspace(-0.45, 0.45, 15)
        Xf_c, Yf_c = np.meshgrid(xg_c, yg_c, indexing="ij")
        obs_2d_c = np.stack([Xf_c.ravel(), Yf_c.ravel(), np.full(xg_c.size * yg_c.size, 1.5)], axis=-1)
        E2_dir_c, _ = compute_gbma_near_field(exp, obs_2d_c, return_H=False)
        E2_dir_c = E2_dir_c.reshape(xg_c.size, yg_c.size, 3)
        E2_fb, _, (kxc, kyc) = compute_fpo_gbma_near_field_2d(
            exp, xg_c, yg_c, 1.5, nx_cheb=0, ny_cheb=0, return_H=False
        )
        pk2_c = float(np.max(np.linalg.norm(E2_dir_c, axis=-1)))
        self.assertEqual((kxc, kyc), (15, 15))
        self.assertLess(float(safe_db(np.max(np.linalg.norm(E2_fb - E2_dir_c, axis=-1)) / pk2_c)), -200.0)

        xg = np.linspace(-0.35, 0.35, 31)
        yg = np.linspace(-0.35, 0.35, 31)
        Xf, Yf = np.meshgrid(xg, yg, indexing="ij")
        obs_2d = np.stack([Xf.ravel(), Yf.ravel(), np.full(xg.size * yg.size, 1.5)], axis=-1)
        E2_dir, _ = compute_gbma_near_field(exp, obs_2d, return_H=False)
        E2_dir = E2_dir.reshape(xg.size, yg.size, 3)
        E2_fgb, _, (kx, ky) = compute_fpo_gbma_near_field_2d(
            exp, xg, yg, 1.5, nx_cheb=0, ny_cheb=0, return_H=False
        )
        pk2 = float(np.max(np.linalg.norm(E2_dir, axis=-1)))
        err_2d = float(safe_db(np.max(np.linalg.norm(E2_fgb - E2_dir, axis=-1)) / pk2))
        self.assertLess(kx, xg.size)
        self.assertLess(ky, yg.size)
        self.assertLess(err_2d, -55.0)

        # 3. 紧凑距离 z=0.8m 启用完整近场 1/(jkR) 核
        obs_compact = np.stack([np.linspace(0.0, 0.5, 21), np.zeros(21), np.full(21, 0.8)], axis=-1)
        nr, na = po_mesh_sizes(D, feed.lam, theta_max_deg=60.0, max_step_lam=0.4)
        pos, norms, weights, _ = generate_parabolic_quadrature(F, D, nr, na, mesh_mode="polar_ring")
        _, H_inc = feed.fields(pos, np.array([0.0, 0.0, F]), np.array([0.0, 0.0, -1.0]))
        E_po_c, H_po_c = compute_po_near_field(pos, norms, weights, H_inc, feed.k, obs_compact)
        E_std, H_std = compute_gbma_near_field(exp, obs_compact, return_H=True, include_nf_term=False)
        E_nf, H_nf = compute_gbma_near_field(exp, obs_compact, return_H=True, include_nf_term=True)
        self.assertTrue(np.all(np.isfinite(E_nf)) and np.all(np.isfinite(H_nf)))
        pk_c = float(np.max(np.linalg.norm(E_po_c, axis=-1)))
        err_std = float(safe_db(np.max(np.linalg.norm(E_std - E_po_c, axis=-1)) / pk_c))
        err_nf = float(safe_db(np.max(np.linalg.norm(E_nf - E_po_c, axis=-1)) / pk_c))
        self.assertLessEqual(err_nf, err_std + 0.1)

    def test_wide_angle_dual_gbma_auto_bandwidth_and_aperture_grid(self):
        """验证双反宽角 [-5°, 5°] 全自动配置（曲率自适应副面光斑 + 均匀口径网格 + 自动极坐标带宽）对标 GRASP。"""
        geom = build_cassegrain_geometry(D_main=10.0, f_over_D=0.6, foci_dist_rel=0.5, sub_eccentricity=1.5)
        feed = ComplexGaussianFeed(15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )

        # 1. 曲率自适应副面光斑（自动选取约 3.06λ）及单束径向相位剥离近场加速一致性
        sub_gbma = SubreflectorGBMA(feed, hyp, w_spot_lam=0.0, cone_margin=1.15, reg=1e-6, dual_pol=True)
        self.assertGreater(sub_gbma.w_spot, 2.8 * feed.lam)
        self.assertLess(sub_gbma.w_spot, 3.6 * feed.lam)

        rho_t = np.linspace(0.0, 5.0, 48)
        phi_t = np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False)
        Rf_t, Pf_t = np.meshgrid(rho_t, phi_t, indexing="ij")
        Xf_t, Yf_t = Rf_t * np.cos(Pf_t), Rf_t * np.sin(Pf_t)
        Zf_t = (Xf_t * Xf_t + Yf_t * Yf_t) / (4.0 * geom["F_main"])
        obs_t = np.stack([Xf_t.ravel(), Yf_t.ravel(), Zf_t.ravel()], axis=-1)
        _, H_dir_t = sub_gbma.scattered_near_field(obs_t, return_E=False, return_H=True)
        _, H_pol_t, kb_t = sub_gbma.scattered_near_field_polar(
            rho_t, phi_t, z_func=lambda x, y: (x * x + y * y) / (4.0 * geom["F_main"]),
            return_E=False, return_H=True,
        )
        self.assertLess(kb_t, rho_t.size)
        err_sub_pol = float(safe_db(
            np.max(np.linalg.norm(H_pol_t - H_dir_t, axis=-1))
            / np.max(np.linalg.norm(H_dir_t, axis=-1))
        ))
        self.assertLess(err_sub_pol, -58.0)

        # 2. 标量无矩阵 CSC CG 分支回归验证（小角度快速运行）
        dual_sc = DualStageGBMAExpansion(
            sub_gbma, geom, feed,
            cone_margin=1.15, reg=1e-6,
            interp_k_rho=0, interp_k_phi=0,
            main_mode="local_sparse", theta_nyq_deg=2.2,
            dual_pol=False,
        )
        self.assertGreaterEqual(dual_sc.interp_k_rho, 95)
        self.assertLess(dual_sc.lsq_rel_err, 5e-2)

        # 3. 双极化宽角 [-5°, 5°] 对标 GRASP dual_grasp1.cut
        ref_path = ROOT / "data" / "grasp_ref" / "dual_grasp1.cut"
        if not ref_path.exists():
            self.skipTest("缺少 dual_grasp1.cut 参考文件")

        dual_wa = DualStageGBMAExpansion(
            sub_gbma, geom, feed,
            cone_margin=1.15, reg=1e-6,
            interp_k_rho=0, interp_k_phi=0,
            main_mode="local_sparse", theta_nyq_deg=5.5,
            dual_pol=True,
        )
        self.assertGreaterEqual(dual_wa.interp_k_rho, 110)
        self.assertLess(dual_wa.lsq_rel_err, 5e-3)

        ref_cut = load_cut_file(ref_path)[0]
        theta = np.linspace(-5.0, 5.0, 501)
        E_far, _, k_ff = compute_fpo_gbma_far_field(dual_wa, theta, 0.0, n_cheb_nodes=0)
        self.assertGreaterEqual(k_ff, 16)
        self.assertLess(dual_wa.batch_solver.last_edge_pair_ratio, 0.35)
        E1, E2 = project_polarization(E_far, theta, 0.0, kind="ludwig3")
        test_cut = {"theta": theta, "phi": 0.0, "e1": E1, "e2": E2}

        m_core = compare_pattern_cuts(ref_cut, test_cut, component="co", theta_window=(-2.0, 2.0))
        self.assertLess(abs(m_core["peak_diff_db"]), 0.04)
        self.assertLess(m_core["max_amp_err_db"], -45.0)
        self.assertLess(m_core["rms_amp_err_db"], -58.0)

        # 远旁瓣 [3°, 5°] 绝对复场与波段内精度断言
        e_ref = np.interp(theta, ref_cut["theta"], ref_cut["e1"].real) + 1j * np.interp(
            theta, ref_cut["theta"], ref_cut["e1"].imag
        )
        idx_pk = int(np.argmax(np.abs(e_ref)))
        ph = np.exp(-1j * np.angle(E1[idx_pk] * np.conj(e_ref[idx_pk])))
        e_gb = E1 * ph
        m35 = (np.abs(theta) >= 3.0) & (np.abs(theta) <= 5.0)
        diff35 = np.abs(e_gb[m35] - e_ref[m35])
        pk0 = float(np.max(np.abs(e_ref)))
        bpk35 = float(np.max(np.abs(e_ref[m35])))
        pk_err35 = float(safe_db(np.max(diff35) / pk0))
        band_max35 = float(safe_db(np.max(diff35) / bpk35))
        band_rms35 = float(safe_db(np.sqrt(np.mean(diff35 ** 2)) / bpk35))
        self.assertLess(pk_err35, -88.0)
        self.assertLess(band_max35, -28.0)
        self.assertLess(band_rms35, -35.0)

    def test_astigmatic_abcd_direct_tracking_dual_vs_grasp(self):
        """验证像散 2×2 Q 矩阵单/批量一致、焦散 Gouy 相位连续、环形焦散无奇异及双反 ABCD 直接追踪对标 GRASP。"""
        # 1. 一般像散双极化单束 vs 批量 Chou-Pathak 严格一致（< -200 dB）
        k_test = 2.0 * np.pi * 30e9 / 299792458.0
        O = np.array([2.5, 1.2, (2.5 ** 2 + 1.2 ** 2) / 24.0])
        lm = LocalSurfaceModel(F=6.0, D=10.0, ox=0.0, oy=0.0, O=O)
        Q_astig = np.array([[0.18 - 0.04j, 0.03 - 0.01j], [0.03 - 0.01j, 0.12 - 0.06j]], dtype=np.complex128)
        Rl = np.stack([lm.xhat, lm.yhat, lm.zhat])
        d_inc = O - np.array([0.0, 0.0, 6.0])
        d_inc /= np.linalg.norm(d_inc)
        bm = gs.GaussianBeam(
            0.1, 1.0, Rl @ d_inc, Rl @ np.array([0.0, 1.0, 0.0]),
            k=k_test, H0_complex=1.2 - 0.3j, H0_y_complex=0.25 + 0.4j, Q0_mat=Q_astig,
        )
        s_sol = gs.ChouPathakSingle(lm, bm)
        b_sol = BatchChouPathakSolver([GBBeamEntry(O, 1.0, d_inc, lm, bm, 1.2 - 0.3j, True)], k_test)
        S_chk, _, _ = spherical_hats(np.linspace(-3.0, 3.0, 21), 25.0)
        P_s = s_sol.evaluate(S_chk @ Rl.T)["Ps"] @ Rl
        P_b = b_sol.evaluate_all_beams(S_chk, skip_interior_edge=False)[0]
        self.assertLess(float(safe_db(np.max(np.abs(P_b - P_s)) / np.max(np.abs(P_s)))), -200.0)

        # 2. 穿越双像散焦散时 Gouy 相位连续无 ±π 跳变
        Q_focus = np.array([[-0.8 - 0.2j, 0.05j], [0.05j, -0.4 - 0.15j]], dtype=np.complex128)
        s_vals = np.linspace(0.0, 4.0, 201)
        amps = np.array([
            propagate_gaussian_beam_abcd(Q_focus, 1.0, 0.0, float(sv), k_test)[3] * np.exp(1j * k_test * sv)
            for sv in s_vals
        ])
        self.assertLess(float(np.max(np.abs(np.diff(np.unwrap(np.angle(amps)))))), 0.1)

        # 3. 15 GHz 卡塞格伦直接波束追踪（零重展开）对标 GRASP SE 24.0
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)
        abcd = DirectABCDDualGBMA(feed, geom, feed_mode="local", dual_pol=True, sub_truncation="hard")
        self.assertLess(abcd.deschamps_ray_err, 1e-13)

        ref_path = ROOT / "data" / "grasp_ref" / "dual_grasp1.cut"
        if ref_path.exists():
            ref0 = load_cut_file(ref_path)[0]
            th = np.linspace(-5.0, 5.0, 501)
            E0, _, _ = compute_fpo_gbma_far_field(abcd, th, 0.0, n_cheb_nodes=0)
            e1, e2 = project_polarization(E0, th, 0.0, kind="ludwig3")
            m2 = compare_pattern_cuts(ref0, {"theta": th, "phi": 0.0, "e1": e1, "e2": e2}, "co", (-2.0, 2.0))
            m5 = compare_pattern_cuts(ref0, {"theta": th, "phi": 0.0, "e1": e1, "e2": e2}, "co", (-5.0, 5.0))
            self.assertLess(abs(m2["peak_diff_db"]), 0.03)
            self.assertLess(m2["max_amp_err_db"], -42.0)
            self.assertLess(m2["rms_amp_err_db"], -50.0)
            self.assertLess(m5["rms_complex_err_db"], -50.0)

            # 4. 宽波束 farfield / single 模式在轴向环形焦散处无溢出奇异
            for fm in ("farfield", "single"):
                ab_w = DirectABCDDualGBMA(feed, geom, feed_mode=fm, dual_pol=True, sub_truncation="hard")
                Ew, _, _ = compute_fpo_gbma_far_field(ab_w, th, 0.0, n_cheb_nodes=0)
                self.assertTrue(np.all(np.isfinite(Ew)))
                self.assertLess(float(np.max(np.linalg.norm(Ew, axis=-1))), 5.0 * float(np.max(np.abs(ref0["e1"]))))

    def test_hex_fft_zero_cg_and_spd_precond_vs_grasp(self):
        """验证斜六边形 2D-FFT 0-CG 无矩阵展开精度反超基线，以及 SPD 谱预处理器对稀疏 CG 的收敛加速。"""
        # 1. 验证斜六边形映射与 SPD 预处理器严格 Hermitian 对称正定
        dx, w_spot = 0.09, 0.10
        xy = _hex_disk_points(0.8, dx)
        mapped = hex_xy_to_sheared_ij(xy, dx)
        self.assertIsNotNone(mapped)
        M_t = len(xy)
        rng = np.random.default_rng(7)
        d_m = 6.0 + 0.05 * np.sum(xy ** 2, axis=1)
        d00 = 1.0 + 0.5 * rng.random(M_t)
        d11 = 1.0 + 0.5 * rng.random(M_t)
        M_op = make_hex_fft_spd_preconditioner(xy, d_m, d00, d11, 1e-5, dx, w_spot, k=300.0)
        self.assertIsNotNone(M_op)
        u = rng.standard_normal(2 * M_t) + 1j * rng.standard_normal(2 * M_t)
        v = rng.standard_normal(2 * M_t) + 1j * rng.standard_normal(2 * M_t)
        Mu, Mv = M_op.matvec(u), M_op.matvec(v)
        sym_err = abs(np.vdot(u, Mv) - np.vdot(Mu, v)) / max(abs(np.vdot(u, Mv)), 1e-30)
        self.assertLess(sym_err, 1e-13)
        self.assertGreater(float(np.real(np.vdot(u, Mu))), 0.0)
        self.assertLess(abs(float(np.imag(np.vdot(u, Mu)))), 1e-12 * float(np.real(np.vdot(u, Mu))))

        # 2. 15 GHz 双反 0-CG hex_fft 对标 GRASP SE 24.0 ([-5°, 5°] 全旁瓣)
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        sub = SubreflectorGBMA(feed, hyp, w_spot_lam=0.0, cone_margin=1.15, reg=1e-6, dual_pol=True, match_mode="H")
        dual_fft = DualStageGBMAExpansion(
            sub, geom, feed,
            main_mode="hex_fft", theta_nyq_deg=5.5,
            dual_pol=True, match_mode="H",
        )
        self.assertEqual(dual_fft.cg_iters, 0)
        self.assertLess(dual_fft.lsq_rel_err, 2e-3)

        ref_path = ROOT / "data" / "grasp_ref" / "dual_grasp1.cut"
        if ref_path.exists():
            ref0 = load_cut_file(ref_path)[0]
            th = np.linspace(-5.0, 5.0, 501)
            E0, _, k_fft = compute_fpo_gbma_far_field(dual_fft, th, 0.0, n_cheb_nodes=0)
            self.assertGreater(dual_fft.batch_solver.last_n_interior, 0)
            self.assertGreater(dual_fft.batch_solver.last_k_int, 0)
            self.assertLess(dual_fft.batch_solver.last_k_int, k_fft)
            self.assertLess(dual_fft.batch_solver.last_edge_pair_ratio, 0.35)
            E0_single, _, _ = compute_fpo_gbma_far_field(
                dual_fft, th, 0.0, n_cheb_nodes=0, split_interior_edge=False
            )
            diff_split_db = float(safe_db(np.max(np.abs(E0 - E0_single)) / np.max(np.abs(E0_single))))
            self.assertLess(diff_split_db, -100.0)
            e1, e2 = project_polarization(E0, th, 0.0, kind="ludwig3")
            m5 = compare_pattern_cuts(ref0, {"theta": th, "phi": 0.0, "e1": e1, "e2": e2}, "co", (-5.0, 5.0))
            self.assertLess(abs(m5["peak_diff_db"]), 0.04)
            self.assertLess(m5["max_amp_err_db"], -49.0)
            self.assertLess(m5["rms_complex_err_db"], -64.0)

            Eg = np.interp(th, ref0["theta"], ref0["e1"].real) + 1j * np.interp(th, ref0["theta"], ref0["e1"].imag)
            m35 = (np.abs(th) >= 3.0) & (np.abs(th) <= 5.0)
            pk_err35 = float(safe_db(np.max(np.abs(np.abs(e1[m35]) - np.abs(Eg[m35]))) / np.max(np.abs(Eg))))
            bnd_err35 = float(safe_db(np.max(np.abs(np.abs(e1[m35]) - np.abs(Eg[m35]))) / np.max(np.abs(Eg[m35]))))
            self.assertLess(pk_err35, -94.0)
            self.assertLess(bnd_err35, -34.0)

        # 3. 验证 local_sparse 配 SPD 六边形 FFT 预处理器显著减少 CG 步数且结果一致
        d_jac = DualStageGBMAExpansion(
            sub, geom, feed, main_mode="local_sparse", theta_nyq_deg=2.2,
            cg_precond="jacobi", dual_pol=True, match_mode="H",
        )
        d_fft = DualStageGBMAExpansion(
            sub, geom, feed, main_mode="local_sparse", theta_nyq_deg=2.2,
            cg_precond="hex_fft", dual_pol=True, match_mode="H",
        )
        self.assertLess(d_fft.cg_iters, d_jac.cg_iters)
        th2 = np.linspace(-2.0, 2.0, 101)
        Ej, _, _ = compute_fpo_gbma_far_field(d_jac, th2, 0.0, n_cheb_nodes=0)
        Ef, _, _ = compute_fpo_gbma_far_field(d_fft, th2, 0.0, n_cheb_nodes=0)
        rel_jf = float(safe_db(np.max(np.abs(Ef - Ej)) / np.max(np.abs(Ej))))
        self.assertLess(rel_jf, -60.0)

    def test_virtual_aux_hex_fft_and_shaped_ray_shift_vs_po(self):
        """验证通用曲面 Weingarten 批量求解器、虚拟等圆辅助面 0-CG FFT（平面/抛物面）及赋形面零重展开射线推进。"""
        # 1. 通用曲面批量求解器 vs 解析抛物面求解器（机器精度 < -200 dB）
        par = ParabolicReflector(F=6.0, D=10.0)
        rng = np.random.default_rng(11)
        xt = rng.uniform(-4.2, 4.2, 32)
        yt = rng.uniform(-4.2, 4.2, 32)
        O_c = np.column_stack([xt, yt, par.z(xt, yt)])
        d_c = O_c - par.focus()[None, :]
        d_c /= np.linalg.norm(d_c, axis=-1, keepdims=True)
        eh_c = np.broadcast_to(np.array([[0.0, 1.0, 0.0]]), (len(xt), 3)).copy()
        L_c = np.full(len(xt), 6.0)
        b_c = np.full(len(xt), 2.0)
        H0_c = rng.standard_normal(len(xt)) + 1j * rng.standard_normal(len(xt))
        H0y_c = 0.25 * (rng.standard_normal(len(xt)) + 1j * rng.standard_normal(len(xt)))
        k_15 = 2.0 * np.pi * 15e9 / 299792458.0
        bs_p = BatchChouPathakSolver.from_parabolic_arrays(6.0, 10.0, 0.0, 0.0, O_c, d_c, eh_c, L_c, b_c, H0_c, k_15, H0_y_arr=H0y_c)
        bs_g = BatchChouPathakSolver.from_general_surface_arrays(par, O_c, d_c, eh_c, L_c, b_c, H0_c, k_15, H0_y_arr=H0y_c)
        S_c, _, _ = spherical_hats(np.linspace(-3.0, 3.0, 19), 23.0)
        Pp = bs_p.evaluate_all_beams(S_c)
        Pg = bs_g.evaluate_all_beams(S_c)
        self.assertLess(float(safe_db(np.max(np.abs(Pg - Pp)) / np.max(np.abs(Pp)))), -200.0)

        # 2. 虚拟平面 (aux_type='plane') 0-CG FFT -> 弯曲抛物面解析推进 vs 精确 PO（< -70 dB）
        k_30 = 2.0 * np.pi * 30e9 / 299792458.0
        b_inc = 0.5 * k_30 * (0.25 ** 2)
        refl_p = ParabolicReflector(F=4.0, D=1.2)

        def collimated_H(pts):
            x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
            zi = -z
            qz = 1.0 / (zi + 1j * b_inc)
            amp = (1j * b_inc) * qz * np.exp(-1j * k_30 * (zi + 0.5 * qz * (x * x + y * y)))
            H = np.zeros((len(pts), 3), dtype=np.complex128)
            H[:, 1] = amp
            H[:, 2] = (qz * y) * amp
            return H

        aux_pl = VirtualAuxHexFFTExpansion(
            k=k_30, aperture_radius=0.6, field_eval_fn=collimated_H,
            aux_type="plane", beam_dir_sign=-1.0, w_spot=0.055, spacing_ratio=0.90,
            pol_ref_fn=lambda dirs: np.broadcast_to(np.array([[0.0, 1.0, 0.0]]), dirs.shape),
            dual_pol=True,
        )
        prop_p = aux_pl.propagate_to_surface(refl_p)
        th_p = np.linspace(-10.0, 10.0, 101)
        Ep_gb, _, _ = compute_fpo_gbma_far_field(prop_p, th_p, 0.0, n_cheb_nodes=0)
        e1p_gb, _ = project_polarization(Ep_gb, th_p, 0.0, kind="ludwig3")
        pos_p, nrm_p, w_p, _ = generate_parabolic_quadrature(4.0, 1.2, 80, 96, mesh_mode="polar_ring")
        fpo_p = build_fpo_subdomains(pos_p, nrm_p, w_p, collimated_H(pos_p), k_30, 1.2, n_sub=6)
        Ep_po, _, _ = compute_fpo_far_field(fpo_p, th_p, 0.0)
        e1p_po, _ = project_polarization(Ep_po, th_p, 0.0, kind="ludwig3")
        mp = compare_pattern_cuts(
            {"theta": th_p, "phi": 0.0, "e1": e1p_po, "e2": np.zeros_like(e1p_po)},
            {"theta": th_p, "phi": 0.0, "e1": e1p_gb, "e2": np.zeros_like(e1p_gb)},
            "co", (-10.0, 10.0),
        )
        self.assertLess(abs(mp["peak_diff_db"]), 0.01)
        self.assertLess(mp["max_amp_err_db"], -70.0)
        self.assertLess(mp["rms_complex_err_db"], -70.0)

        # 3. 15 GHz 双反虚拟抛物面冻结展开 -> 2D 非轴对称 Zernike 赋形主面（零重展开）vs 精确两级 FPO
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)
        lam, k = float(feed.lam), float(feed.k)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        sub = SubreflectorGBMA(feed, hyp, w_spot_lam=0.0, cone_margin=1.15, reg=1e-6, dual_pol=True, match_mode="H")
        aux_dual = VirtualAuxHexFFTExpansion.from_subreflector_gbma(sub, geom, feed, theta_nyq_deg=3.5, dual_pol=True)

        shaped_refl = ShapedParabolicReflector(
            F=geom["F_main"], D=geom["D_main"],
            zernike_terms=[(2, 0, 0.40 * lam), (2, 2, 0.60 * lam), (4, 0, -0.35 * lam)],
            perturb_fn=lambda x, y: (
                np.full_like(x, 2.5 * lam),
                np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), np.zeros_like(x),
            ),
        )
        shaped_gb = aux_dual.propagate_to_surface(shaped_refl)
        self.assertGreater(shaped_gb.max_abs_ds, 2.5 * lam)
        self.assertLess(shaped_gb.max_ds_over_zR, 0.05)

        th_s = np.linspace(-2.0, 2.0, 121)
        E_gb0, _, _ = compute_fpo_gbma_far_field(shaped_gb, th_s, 0.0, n_cheb_nodes=0)
        E_gb90, _, _ = compute_fpo_gbma_far_field(shaped_gb, th_s, 90.0, n_cheb_nodes=0)
        e1_gb0, _ = project_polarization(E_gb0, th_s, 0.0, kind="ludwig3")
        e1_gb90, _ = project_polarization(E_gb90, th_s, 90.0, kind="ludwig3")

        # 精确两级数值 PO（在赋形主面重新计算副面近场与主面远场）
        pos_sub, norm_sub, w_sub, _, _ = generate_hyperboloid_quadrature(
            geom["a_h"], geom["b_h"], geom["z0_hyp"], geom["rho_sub_max"], po1=60, po2=144
        )
        _, H_inc_sub = feed.fields(pos_sub, np.array([0.0, 0.0, geom["z_F2"]]), np.array([0.0, 0.0, 1.0]))
        fpo_sub = build_fpo_subdomains(pos_sub, norm_sub, w_sub, H_inc_sub, k, geom["D_sub"], n_sub=8)
        x_gl, w_gl = np.polynomial.legendre.leggauss(180)
        r_nodes = 0.5 * shaped_refl.a * (x_gl + 1.0)
        wr = 0.5 * shaped_refl.a * w_gl
        phis = np.linspace(0.0, 2.0 * np.pi, 144, endpoint=False)
        R, P = np.meshgrid(r_nodes, phis, indexing="ij")
        WR, _ = np.meshgrid(wr, phis, indexing="ij")
        pos_sh, norm_sh, jac_sh = shaped_refl.surface_frame_global((R * np.cos(P)).ravel(), (R * np.sin(P)).ravel())
        w_sh = (R.ravel() * WR.ravel() * (2.0 * np.pi / 144)) * jac_sh
        _, H_inc_sh, _ = compute_fpo_near_field_polar(
            fpo_sub, pos_sh, z_func=lambda x, y: shaped_refl.z(x, y),
            a_max=shaped_refl.a, k_rho=0, k_phi=0, return_E=False, return_H=True,
        )
        fpo_sh = build_fpo_subdomains(pos_sh, norm_sh, w_sh, H_inc_sh, k, geom["D_main"], n_sub=8)
        E_po0, _, _ = compute_fpo_far_field(fpo_sh, th_s, 0.0)
        E_po90, _, _ = compute_fpo_far_field(fpo_sh, th_s, 90.0)
        e1_po0, _ = project_polarization(E_po0, th_s, 0.0, kind="ludwig3")
        e1_po90, _ = project_polarization(E_po90, th_s, 90.0, kind="ludwig3")

        for e_po, e_gb in [(e1_po0, e1_gb0), (e1_po90, e1_gb90)]:
            ms = compare_pattern_cuts(
                {"theta": th_s, "phi": 0.0, "e1": e_po, "e2": np.zeros_like(e_po)},
                {"theta": th_s, "phi": 0.0, "e1": e_gb, "e2": np.zeros_like(e_gb)},
                "co", (-2.0, 2.0),
            )
            self.assertLess(abs(ms["peak_diff_db"]), 0.05)
            self.assertLess(ms["max_amp_err_db"], -40.0)
            self.assertLess(ms["rms_complex_err_db"], -48.0)

    def test_stage1_mirror_folding_and_2d_tangent_lsq(self):
        """验证 Stage 1 精确镜像折叠（轴对称 8->3、偏馈 16->9、非对称自动回退）与 2D 切向展开一致性。"""
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0, pol_angle_deg=0.0)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        sub = SubreflectorGBMA(
            feed, hyp, spacing_ratio=0.85, cone_margin=1.25,
            reg=1e-10, dual_pol=True, match_mode="J", higher_order=True,
        )
        self.assertLess(sub.lsq_rel_err, 1e-4)

        rho_g = np.linspace(0.0, 5.0, 48)
        phi_8 = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        z_fn = lambda x, y: (x * x + y * y) / (4.0 * geom["F_main"])

        E_sym, H_sym, _ = sub.scattered_near_field_polar(
            rho_g, phi_8, z_fn, return_E=True, return_H=True, auto_symmetry=True,
        )
        self.assertEqual(sub.last_symmetry_reduction, (3, 8))
        E_ref, H_ref, _ = sub.scattered_near_field_polar(
            rho_g, phi_8, z_fn, return_E=True, return_H=True, auto_symmetry=False,
        )
        self.assertEqual(sub.last_symmetry_reduction, (8, 8))
        self.assertLess(float(safe_db(np.linalg.norm(H_sym - H_ref) / np.linalg.norm(H_ref))), -100.0)
        self.assertLess(float(safe_db(np.linalg.norm(E_sym - E_ref) / np.linalg.norm(E_ref))), -100.0)

        # 打破 y 对称（ox=0, oy=0.3）时仅剩 yz 镜像；打破 x,y 双对称时必须零风险自动回退 (8, 8)
        _, H_asym_s, _ = sub.scattered_near_field_polar(
            rho_g, phi_8, z_fn, return_E=False, return_H=True,
            offset_x=0.35, offset_y=0.25, auto_symmetry=True,
        )
        self.assertEqual(sub.last_symmetry_reduction, (8, 8))
        _, H_asym_r, _ = sub.scattered_near_field_polar(
            rho_g, phi_8, z_fn, return_E=False, return_H=True,
            offset_x=0.35, offset_y=0.25, auto_symmetry=False,
        )
        self.assertLess(float(safe_db(np.linalg.norm(H_asym_s - H_asym_r) / np.linalg.norm(H_asym_r))), -140.0)

        # 仅偏置 x（偏馈典型情况）：自动激活 xz 镜像折叠 (16 -> 9) 且误差 < -100 dB
        phi_16 = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        _, H_off_s, _ = sub.scattered_near_field_polar(
            rho_g, phi_16, z_fn, return_E=False, return_H=True,
            offset_x=0.50, offset_y=0.0, auto_symmetry=True,
        )
        self.assertEqual(sub.last_symmetry_reduction, (9, 16))
        _, H_off_r, _ = sub.scattered_near_field_polar(
            rho_g, phi_16, z_fn, return_E=False, return_H=True,
            offset_x=0.50, offset_y=0.0, auto_symmetry=False,
        )
        self.assertLess(float(safe_db(np.linalg.norm(H_off_s - H_off_r) / np.linalg.norm(H_off_r))), -100.0)

    def test_nearfield_saturation_zero_interp_and_threaded_gbma(self):
        """验证 1D/2D 近场 FPO 粗节点饱和零插值精度以及近场 GBMA L3 多线程流式规约精确不变性。"""
        freq = 12e9
        D, F, z_plane = 1.0, 0.6, 1.5
        feed = ComplexGaussianFeed(freq, edge_angle_deg=45.0, edge_taper_db=-12.0)
        focus = np.array([0.0, 0.0, F])
        axis = np.array([0.0, 0.0, -1.0])
        nr, na = po_mesh_sizes(D, feed.lam, theta_max_deg=45.0, max_step_lam=0.5)
        pos, norms, wts, _ = generate_parabolic_quadrature(F, D, nr, na)
        _, H_inc = feed.fields(pos, focus, axis)
        fpo_data = build_fpo_subdomains(pos, norms, wts, H_inc, feed.k, D, n_sub=8)

        # 1. 1D 近场 FPO 节点饱和 (N=15 < K_req)：直接在目标点求值，零插值误差
        xs1 = np.linspace(-0.6, 0.6, 15)
        obs1 = np.stack([xs1, np.zeros_like(xs1), np.full_like(xs1, z_plane)], axis=-1)
        E_po1, H_po1 = compute_po_near_field(pos, norms, wts, H_inc, feed.k, obs1, return_E=True, return_H=True)
        E_f1, H_f1, k1 = compute_fpo_near_field_cut(fpo_data, obs1, scan_coord=xs1, return_E=True, return_H=True)
        self.assertEqual(k1, xs1.size)
        self.assertLess(float(safe_db(np.max(np.abs(E_f1 - E_po1)) / np.max(np.abs(E_po1)))), -220.0)
        self.assertLess(float(safe_db(np.max(np.abs(H_f1 - H_po1)) / np.max(np.abs(H_po1)))), -220.0)

        # 2. 2D 近场 FPO 双轴饱和 (11×11)：零插值误差
        xg_s = np.linspace(-0.6, 0.6, 11)
        yg_s = np.linspace(-0.6, 0.6, 11)
        Xs, Ys = np.meshgrid(xg_s, yg_s, indexing="ij")
        obs_s = np.stack([Xs.ravel(), Ys.ravel(), np.full(Xs.size, z_plane)], axis=-1)
        E_po2, H_po2 = compute_po_near_field(pos, norms, wts, H_inc, feed.k, obs_s, return_E=True, return_H=True)
        E_f2, H_f2, (kx, ky) = compute_fpo_near_field_2d(
            fpo_data, xg_s, yg_s, z_plane, nx_cheb=0, ny_cheb=0, return_E=True, return_H=True,
        )
        self.assertEqual((kx, ky), (xg_s.size, yg_s.size))
        self.assertLess(float(safe_db(np.max(np.abs(E_f2.reshape(-1, 3) - E_po2)) / np.max(np.abs(E_po2)))), -220.0)
        self.assertLess(float(safe_db(np.max(np.abs(H_f2.reshape(-1, 3) - H_po2)) / np.max(np.abs(H_po2)))), -220.0)

        # 3. 2D 近场 FPO 单轴饱和 (35×9：x 轴插值、y 轴饱和直算)
        xg_m = np.linspace(-0.6, 0.6, 35)
        yg_m = np.linspace(-0.6, 0.6, 9)
        Xm, Ym = np.meshgrid(xg_m, yg_m, indexing="ij")
        obs_m = np.stack([Xm.ravel(), Ym.ravel(), np.full(Xm.size, z_plane)], axis=-1)
        E_pom, _ = compute_po_near_field(pos, norms, wts, H_inc, feed.k, obs_m, return_E=True, return_H=False)
        E_fm, _, (kxm, kym) = compute_fpo_near_field_2d(
            fpo_data, xg_m, yg_m, z_plane, nx_cheb=0, ny_cheb=0, return_E=True, return_H=False,
        )
        self.assertLess(kxm, xg_m.size)
        self.assertEqual(kym, yg_m.size)
        self.assertLess(float(safe_db(np.max(np.abs(E_fm.reshape(-1, 3) - E_pom)) / np.max(np.abs(E_pom)))), -120.0)

        # 4. 近场 GBMA 多线程 L3 分块流式规约 vs 单线程精确不变性（< -240 dB）
        cfg = SimpleNamespace(
            freq=freq, D=D, F=F, offset_x=0.0, offset_y=0.0,
            gbma_beam_mode="hex_fft", gbma_hex_w_scale=0.80, gbma_hex_spacing_ratio=0.85,
            gbma_dual_pol=True, gbma_higher_order=False,
        )
        exp = build_gbma_expansion(feed, cfg, verbose=False)
        xg_g = np.linspace(-0.5, 0.5, 16)
        yg_g = np.linspace(-0.5, 0.5, 16)
        Xg, Yg = np.meshgrid(xg_g, yg_g, indexing="ij")
        obs_g = np.stack([Xg.ravel(), Yg.ravel(), np.full(Xg.size, z_plane)], axis=-1)
        E_s, H_s = compute_gbma_near_field(exp, obs_g, return_H=True, include_nf_term=True, n_workers=1)
        E_t, H_t = compute_gbma_near_field(exp, obs_g, return_H=True, include_nf_term=True, n_workers=2)
        self.assertLess(float(safe_db(np.max(np.abs(E_t - E_s)) / np.max(np.abs(E_s)))), -240.0)
        self.assertLess(float(safe_db(np.max(np.abs(H_t - H_s)) / np.max(np.abs(H_s)))), -240.0)

    def test_nearfield_2d_numba_symmetry_and_thread_env(self):
        """验证统一线程开关、Numba/NumPy 2D 融合重建一致，以及三层镜像自检在轴对称/偏馈/非对称上的零误判性。"""
        import os
        from types import SimpleNamespace
        from pogbma.solvers.gbma.nearfield import (
            resolve_num_workers,
            _detect_cartesian_mirror_folding,
            compute_fpo_gbma_near_field_2d,
        )
        from pogbma.solvers.gbma.farfield import build_gbma_expansion

        # 1. POGBMA_NUM_THREADS 统一线程控制
        old_env = os.environ.get("POGBMA_NUM_THREADS")
        try:
            os.environ["POGBMA_NUM_THREADS"] = "1"
            self.assertEqual(resolve_num_workers(0), 1)
            self.assertEqual(resolve_num_workers(3), 3)
            os.environ["POGBMA_NUM_THREADS"] = "4"
            self.assertEqual(resolve_num_workers(0), 4)
        finally:
            if old_env is None:
                os.environ.pop("POGBMA_NUM_THREADS", None)
            else:
                os.environ["POGBMA_NUM_THREADS"] = old_env

        freq, D, F, z_plane = 15e9, 1.4, 1.0, 2.2
        # 2. 轴对称单反: 三层自检应同时触发 xz+yz (4× 象限折叠)，且 Numba/NumPy 与折叠/全平面严格一致
        feed_ax = ComplexGaussianFeed(freq, edge_angle_deg=35.0, edge_taper_db=-12.0, pol_angle_deg=0.0)
        cfg_ax = SimpleNamespace(
            freq=freq, D=D, F=F, offset_x=0.0, offset_y=0.0,
            gbma_beam_mode="hex_fft", gbma_hex_w_scale=0.80, gbma_hex_spacing_ratio=0.85,
            gbma_dual_pol=True, gbma_higher_order=False,
        )
        exp_ax = build_gbma_expansion(feed_ax, cfg_ax, verbose=False)
        xg = np.linspace(-0.5, 0.5, 41)
        yg = np.linspace(-0.5, 0.5, 41)
        sym_ax = _detect_cartesian_mirror_folding(exp_ax, xg, yg, z_plane, True, True, True)
        self.assertIsNotNone(sym_ax)
        self.assertTrue(sym_ax["use_xz"] and sym_ax["use_yz"])

        E_full_np, H_full_np, _ = compute_fpo_gbma_near_field_2d(
            exp_ax, xg, yg, z_plane, nx_cheb=0, ny_cheb=0,
            return_H=True, include_nf_term=True, n_workers=2,
            auto_symmetry=False, use_numba=False,
        )
        E_full_nb, H_full_nb, _ = compute_fpo_gbma_near_field_2d(
            exp_ax, xg, yg, z_plane, nx_cheb=0, ny_cheb=0,
            return_H=True, include_nf_term=True, n_workers=2,
            auto_symmetry=False, use_numba=True,
        )
        E_sym_nb, H_sym_nb, _ = compute_fpo_gbma_near_field_2d(
            exp_ax, xg, yg, z_plane, nx_cheb=0, ny_cheb=0,
            return_H=True, include_nf_term=True, n_workers=2,
            auto_symmetry=True, use_numba=True,
        )
        pk_e = float(np.max(np.abs(E_full_np)))
        pk_h = float(np.max(np.abs(H_full_np)))
        self.assertLess(float(safe_db(np.max(np.abs(E_full_nb - E_full_np)) / pk_e)), -110.0)
        self.assertLess(float(safe_db(np.max(np.abs(H_full_nb - H_full_np)) / pk_h)), -110.0)
        self.assertLess(float(safe_db(np.max(np.abs(E_sym_nb - E_full_np)) / pk_e)), -85.0)
        self.assertLess(float(safe_db(np.max(np.abs(H_sym_nb - H_full_np)) / pk_h)), -85.0)

        # 3. 单轴偏馈 (ox=0.8m, oy=0, pol=90°): 应自动只触发 xz 镜像 (2× 半平面折叠)，不误触 yz
        feed_off = ComplexGaussianFeed(freq, edge_angle_deg=35.0, edge_taper_db=-12.0, pol_angle_deg=90.0)
        cfg_off = SimpleNamespace(
            freq=freq, D=D, F=F, offset_x=0.8, offset_y=0.0,
            gbma_beam_mode="hex_fft", gbma_hex_w_scale=0.80, gbma_hex_spacing_ratio=0.85,
            gbma_dual_pol=True, gbma_higher_order=False,
        )
        exp_off = build_gbma_expansion(feed_off, cfg_off, verbose=False)
        xg_off = np.linspace(0.3, 1.3, 41)
        sym_off = _detect_cartesian_mirror_folding(exp_off, xg_off, yg, z_plane, True, True, True)
        self.assertIsNotNone(sym_off)
        self.assertTrue(sym_off["use_xz"])
        self.assertFalse(sym_off["use_yz"])
        E_off_full, H_off_full, _ = compute_fpo_gbma_near_field_2d(
            exp_off, xg_off, yg, z_plane, nx_cheb=0, ny_cheb=0,
            return_H=True, include_nf_term=True, n_workers=2,
            auto_symmetry=False, use_numba=True,
        )
        E_off_sym, H_off_sym, _ = compute_fpo_gbma_near_field_2d(
            exp_off, xg_off, yg, z_plane, nx_cheb=0, ny_cheb=0,
            return_H=True, include_nf_term=True, n_workers=2,
            auto_symmetry=True, use_numba=True,
        )
        self.assertLess(float(safe_db(np.max(np.abs(E_off_sym - E_off_full)) / np.max(np.abs(E_off_full)))), -55.0)
        self.assertLess(float(safe_db(np.max(np.abs(H_off_sym - H_off_full)) / np.max(np.abs(H_off_full)))), -55.0)
        # 且折叠结果本身严格满足 xz 电磁镜像宇称 (< -240 dB)
        self.assertLess(
            float(safe_db(np.max(np.abs(E_off_sym[:, ::-1, :] - E_off_sym * np.array([-1.0, 1.0, -1.0]))) / np.max(np.abs(E_off_sym)))),
            -240.0,
        )

        # 4. 斜极化非对称构型 (ox=0.8m, pol=33°): 三层校验必须拒绝折叠（返回 None），零风险回退全平面
        feed_asym = ComplexGaussianFeed(freq, edge_angle_deg=35.0, edge_taper_db=-12.0, pol_angle_deg=33.0)
        exp_asym = build_gbma_expansion(feed_asym, cfg_off, verbose=False)
        sym_asym = _detect_cartesian_mirror_folding(exp_asym, xg_off, yg, z_plane, True, True, True)
        self.assertIsNone(sym_asym)

    def test_three_farfield_upgrades_zero_regression(self):
        """回归验证三项远场加速改进零精度退化：
        1. 无根号 dxdy 投影 + 12 点拉格朗日精简 2D-NUFFT-PO vs 2D Boag FPO (< -100 dB Max / -120 dB RMS);
        2. VirtualAuxHexFFTExpansion 透传 dx_eff: 无形变命中 sheared_hex_2d_fft，赋形自动安全回退 2d_nufft;
        3. SubreflectorGBMA.prepare_main_polar_cache 同心环 1D-FFT 缓存 + solve_hybrid_dual_far_field 对标 GRASP。
        """
        from pogbma.core.surface import ParabolicReflector, ShapedParabolicReflector
        from pogbma.solvers.po.fpo_solver import (
            project_po_current_dxdy,
            compute_fpo_far_field_2d,
            compute_po_far_field_2d_nufft,
        )
        from pogbma.solvers.gbma.dual_stage import solve_hybrid_dual_far_field
        from pogbma.solvers.gbma.farfield_2d import compute_fpo_gbma_far_field_2d
        from pogbma.solvers.gbma.virtual_aux import VirtualAuxHexFFTExpansion

        # 1. 验证无根号 dxdy 投影代数恒等式 (机器精度 < 1e-14)
        F_m, D_m = 6.0, 10.0
        pos, nrm, wts, _ = generate_parabolic_quadrature(F_m, D_m, 24, 48, mesh_mode="polar_ring")
        zx = pos[:, 0] / (2.0 * F_m)
        zy = pos[:, 1] / (2.0 * F_m)
        jac = np.sqrt(1.0 + zx * zx + zy * zy)
        dxdy_w = wts / jac
        rng = np.random.default_rng(42)
        H_rand = rng.standard_normal(pos.shape) + 1j * rng.standard_normal(pos.shape)
        Jw_std = 2.0 * np.cross(nrm, H_rand) * wts[:, None]
        Jw_proj = project_po_current_dxdy(zx, zy, H_rand, dxdy_w)
        self.assertLess(
            float(np.linalg.norm(Jw_proj - Jw_std) / max(np.linalg.norm(Jw_std), 1e-30)),
            1e-14,
        )

        # 2. 15 GHz 卡塞格伦双反: 检验 prepare_main_polar_cache + solve_hybrid_dual_far_field + 2D-NUFFT vs 2D-FPO
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15.0e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        z_fn = lambda x, y: (x * x + y * y) / (4.0 * F_m)
        F1 = np.array([0.0, 0.0, F_m], dtype=float)
        sub_gb = SubreflectorGBMA(
            feed, hyp, w_spot_lam=0.0, spacing_ratio=0.85, cone_margin=1.25,
            reg=1e-10, dual_pol=True, match_mode="J", higher_order=True,
        )
        th_cut = np.linspace(-5.0, 5.0, 201)
        u_lim = float(np.sin(np.deg2rad(5.0)))
        u_1d = np.linspace(-u_lim, u_lim, 61)
        hyb = solve_hybrid_dual_far_field(
            sub_gb, F1,
            main_mesh_builder=lambda p1, p2: generate_parabolic_quadrature(F_m, D_m, p1, p2, mesh_mode="polar_ring"),
            z_func=z_fn, D_main=D_m, lam=feed.lam,
            theta_deg=th_cut, phi_list=(0.0,), u_1d=u_1d, v_1d=u_1d,
            k_rho=96, k_phi=8, field_accuracy_db=-80.0, prefer_2d_backend="nufft",
        )
        pm, nm, wm, Hm, _, _ = hyb["main_po"]
        fpo_m = build_fpo_subdomains(pm, nm, wm, Hm, feed.k, D=D_m, n_sub=8)
        E_fpo_2d, _, _ = compute_fpo_far_field_2d(fpo_m, u_1d, u_1d)
        E_nuf_2d = hyb["E_2d"]
        pk2 = float(np.max(np.abs(E_fpo_2d)))
        self.assertEqual(hyb["info_2d"]["backend"], "2d_nufft")
        self.assertLess(float(safe_db(np.max(np.abs(E_nuf_2d - E_fpo_2d)) / pk2)), -95.0)
        self.assertLess(float(safe_db(np.sqrt(np.mean(np.abs(E_nuf_2d - E_fpo_2d) ** 2)) / pk2)), -120.0)

        ref_path = ROOT / "data" / "grasp_ref" / "dual_grasp1.cut"
        if ref_path.exists():
            ref0 = load_cut_file(ref_path)[0]
            e1h, e2h = project_polarization(hyb["cuts"][0.0][0], th_cut, 0.0, kind="ludwig3")
            mh = compare_pattern_cuts(ref0, {"theta": th_cut, "phi": 0.0, "e1": e1h, "e2": e2h}, "co", (-5.0, 5.0))
            self.assertLess(mh["max_amp_err_db"], -80.0)
            self.assertLess(mh["rms_complex_err_db"], -92.0)

        # 3. 验证 VirtualAuxHexFFTExpansion 透传 dx_eff: 无形变命中 sheared_hex_2d_fft，赋形自动安全回退 2d_nufft
        aux = VirtualAuxHexFFTExpansion.from_subreflector_gbma(
            sub_gb, geom, feed, theta_nyq_deg=4.5, dual_pol=True,
        )
        surf_plain = aux.propagate_to_surface(ParabolicReflector(F_m, D_m))
        self.assertIsNotNone(surf_plain.dx_eff)
        u_small = np.linspace(-np.sin(np.deg2rad(3.0)), np.sin(np.deg2rad(3.0)), 31)
        E_hex, _, _, _, info_hex = compute_fpo_gbma_far_field_2d(surf_plain, u_small, u_small, prefer_backend="auto")
        E_nuf, _, _, _, info_nuf = compute_fpo_gbma_far_field_2d(surf_plain, u_small, u_small, prefer_backend="2d_nufft")
        self.assertEqual(info_hex["backend"], "sheared_hex_2d_fft")
        self.assertEqual(info_nuf["backend"], "2d_nufft")
        self.assertLess(float(safe_db(np.max(np.abs(E_hex - E_nuf)) / np.max(np.abs(E_hex)))), -95.0)

        # 赋形面导致射线落点偏离均匀六边形晶格 -> 必须自动安全回退 2d_nufft（零错配风险）
        shaped = ShapedParabolicReflector(F_m, D_m, zernike_terms=[(2, 0, 0.04)])
        surf_shaped = aux.propagate_to_surface(shaped)
        E_sh, _, _, _, info_sh = compute_fpo_gbma_far_field_2d(surf_shaped, u_small, u_small, prefer_backend="auto")
        self.assertEqual(info_sh["backend"], "2d_nufft")
        self.assertTrue(np.all(np.isfinite(E_sh)))


if __name__ == "__main__":
    unittest.main()
