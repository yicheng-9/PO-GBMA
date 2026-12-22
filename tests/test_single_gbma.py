"""单反射面 PO / FPO / GBMA / FPO-GBMA 回归精度测试，以及平面折叠镜 GBMA 兼容性测试。"""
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
from pogbma.core.surface import FlatReflector, ParabolicReflector
from pogbma.core.ticra_field import project_polarization, safe_db, spherical_hats
from pogbma.mesh.quadrature import po_mesh_sizes, generate_parabolic_quadrature
from pogbma.solvers.po.po_solver import compute_po_far_field
from pogbma.solvers.po.fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from pogbma.solvers.po.aperture_solver import build_aperture_field, compute_aperture_far_field
from pogbma.solvers.gbma import gb_single as gs
from pogbma.solvers.gbma.farfield import (
    GBBeamEntry,
    BatchChouPathakSolver,
    HexFFTSingleGBExpansion,
    build_gbma_expansion,
    compute_gbma_far_field,
    compute_fpo_gbma_far_field,
)
from pogbma.solvers.gbma.farfield_2d import compute_fpo_gbma_far_field_2d


class TestSingleReflectorGBMA(unittest.TestCase):
    def test_single_reflector_po_fpo_gbma_agreement(self):
        freq = 12e9
        D, F = 1.0, 0.6
        feed = ComplexGaussianFeed(freq, edge_angle_deg=45.0, edge_taper_db=-12.0, pol_angle_deg=0.0)
        focus = np.array([0.0, 0.0, F])
        feed_axis = np.array([0.0, 0.0, -1.0])
        theta = np.linspace(0.0, 30.0, 151)

        nr, na = po_mesh_sizes(D, feed.lam, theta_max_deg=35.0, max_step_lam=0.5)
        pos, norms, weights, _ = generate_parabolic_quadrature(F, D, nr, na, mesh_mode="polar_ring")
        _, H_inc = feed.fields(pos, focus, feed_axis)

        E_po, _ = compute_po_far_field(pos, norms, weights, H_inc, feed.k, theta, 0.0)
        fpo_data = build_fpo_subdomains(pos, norms, weights, H_inc, feed.k, D, n_sub=8)
        E_fpo, _, _ = compute_fpo_far_field(fpo_data, theta, 0.0)

        cfg = SimpleNamespace(
            F=F, D=D, offset_x=0.0, offset_y=0.0,
            gbma_beam_mode="multi", gbma_w_rel=0.25,
            gbma_cone_margin=1.15, gbma_n_beams_min=55, gbma_reg=1e-8,
        )
        exp = build_gbma_expansion(feed, cfg, verbose=False)
        E_gb, _ = compute_gbma_far_field(exp, theta, 0.0)
        E_fgb_fixed, _, _ = compute_fpo_gbma_far_field(exp, theta, 0.0, n_cheb_nodes=28)
        E_fgb_auto, _, k_auto = compute_fpo_gbma_far_field(exp, theta, 0.0, n_cheb_nodes=0)

        co_po, _ = project_polarization(E_po, theta, 0.0)
        co_fpo, _ = project_polarization(E_fpo, theta, 0.0)
        co_gb, _ = project_polarization(E_gb, theta, 0.0)
        co_fgb, _ = project_polarization(E_fgb_fixed, theta, 0.0)
        co_auto, _ = project_polarization(E_fgb_auto, theta, 0.0)

        pk = float(np.max(np.abs(co_po)))
        err_fpo = float(safe_db(np.max(np.abs(co_fpo - co_po)) / pk))
        err_gb = float(safe_db(np.max(np.abs(co_gb - co_po)) / pk))
        err_fgb = float(safe_db(np.max(np.abs(co_fgb - co_gb)) / pk))
        err_auto = float(safe_db(np.max(np.abs(co_auto - co_gb)) / pk))
        peak_diff = abs(float(safe_db(np.max(np.abs(co_gb)))) - float(safe_db(pk)))

        self.assertLess(err_fpo, -80.0)
        self.assertLess(err_gb, -40.0)
        self.assertLess(peak_diff, 0.05)
        self.assertLess(err_fgb, -70.0)
        self.assertLess(err_auto, -70.0)
        self.assertGreaterEqual(k_auto, 24)

        # 验证远场二维逐对 (m, k) 内区剪枝 + 缓存牛顿与未剪枝严格一致（< -120 dB）
        S_th, _, _ = spherical_hats(theta, 0.0)
        P_ff_full = exp.batch_solver.evaluate_all_beams(S_th, skip_interior_edge=False)
        P_ff_skip = exp.batch_solver.evaluate_all_beams(S_th, skip_interior_edge=True)
        ph_th = np.exp(1j * feed.k * (exp.batch_solver.O @ S_th.T))
        E_ff_full = np.einsum("mn,mni->ni", ph_th, P_ff_full)
        E_ff_skip = np.einsum("mn,mni->ni", ph_th, P_ff_skip)
        err_ff_skip = float(safe_db(
            np.max(np.linalg.norm(E_ff_skip - E_ff_full, axis=-1))
            / np.max(np.linalg.norm(E_ff_full, axis=-1))
        ))
        self.assertLess(err_ff_skip, -120.0)
        # 在高频电大尺寸（35 GHz, 117λ）上验证远场二维逐对剪枝实际生效（pair_ratio < 0.95）
        feed_hf = ComplexGaussianFeed(35e9, edge_angle_deg=45.0, edge_taper_db=-12.0)
        exp_hf = build_gbma_expansion(feed_hf, cfg, verbose=False)
        S_hf, _, _ = spherical_hats(np.linspace(0.0, 15.0, 21), 0.0)
        P_hf_full = exp_hf.batch_solver.evaluate_all_beams(S_hf, skip_interior_edge=False)
        P_hf_skip = exp_hf.batch_solver.evaluate_all_beams(S_hf, skip_interior_edge=True)
        self.assertLess(exp_hf.batch_solver.last_edge_pair_ratio, 0.95)
        ph_hf = np.exp(1j * feed_hf.k * (exp_hf.batch_solver.O @ S_hf.T))
        E_hf_full = np.einsum("mn,mni->ni", ph_hf, P_hf_full)
        E_hf_skip = np.einsum("mn,mni->ni", ph_hf, P_hf_skip)
        err_hf = float(safe_db(
            np.max(np.linalg.norm(E_hf_skip - E_hf_full, axis=-1))
            / np.max(np.linalg.norm(E_hf_full, axis=-1))
        ))
        self.assertLess(err_hf, -120.0)

    def test_flat_mirror_gbma_finite_and_specular(self):
        """验证带符号主曲率 kappa1=kappa2=0 的平面镜在单束与批量求解器中无除零且镜面反射正确。"""
        freq = 30e9
        k = 2.0 * np.pi * freq / 299792458.0
        flat = FlatReflector(D=0.4)
        O = np.array([0.0, 0.0, 0.0])
        lm = flat.local_model(O)
        # 45° 斜入射平面波/窄高斯波束 -> 镜面反射应指向 (+sin45, 0, +cos45)
        d_inc = np.array([np.sin(np.deg2rad(45.0)), 0.0, -np.cos(np.deg2rad(45.0))])
        pol_h = np.array([0.0, 1.0, 0.0])
        to_loc = np.stack([lm.xhat, lm.yhat, lm.zhat])
        bm = gs.GaussianBeam(b=0.15, d_m=0.5, zhat_i_local=to_loc @ d_inc,
                             pol_ref_local=to_loc @ pol_h, k=k, H0_complex=1.0 + 0.0j)
        entry = GBBeamEntry(O, 0.5, d_inc, lm, bm, 1.0 + 0.0j, True)
        batch = BatchChouPathakSolver([entry], k)

        th_scan = np.linspace(20.0, 70.0, 51)
        S, _, _ = spherical_hats(th_scan, 0.0)
        P_glob = batch.evaluate_all_beams(S)
        self.assertTrue(np.all(np.isfinite(P_glob)))
        amp = np.linalg.norm(P_glob[0], axis=-1)
        peak_theta = float(th_scan[int(np.argmax(amp))])
        self.assertAlmostEqual(peak_theta, 45.0, delta=1.0)

    def test_aperture_2d_fft_matches_dft_centered_and_offset(self):
        """验证 2D 零填充 FFT + 8×8 七阶拉格朗日插值在正馈与偏馈口径上与直接 2D DFT 一致（< -95 dB）。"""
        feed = ComplexGaussianFeed(20e9, edge_angle_deg=45.0, edge_taper_db=-12.0)
        focus = np.array([0.0, 0.0, 0.6])
        th = np.linspace(0.0, 35.0, 141)

        # 1. 正馈多切面
        ap0 = build_aperture_field(feed, 0.8, 0.6, focus, np.array([0.0, 0.0, -1.0]), samples_per_lambda=2.0)
        for phi in (0.0, 45.0, 90.0):
            E_fft, _ = compute_aperture_far_field(ap0, feed.k, th, phi, method="fft")
            E_dft, _ = compute_aperture_far_field(ap0, feed.k, th, phi, method="dft")
            err_db = float(safe_db(np.max(np.abs(E_fft - E_dft)) / np.max(np.abs(E_dft))))
            self.assertLess(err_db, -95.0)

        # 2. 偏馈任意切面（校验口径中心线性相位还原）
        ox, oy = 0.4, 0.15
        ax_off = np.array([ox, oy, (ox * ox + oy * oy) / 2.4]) - focus
        ax_off /= np.linalg.norm(ax_off)
        ap_off = build_aperture_field(feed, 0.8, 0.6, focus, ax_off, offset_x=ox, offset_y=oy, samples_per_lambda=2.0)
        E_fft_o, _ = compute_aperture_far_field(ap_off, feed.k, th, 37.0, method="fft")
        E_dft_o, _ = compute_aperture_far_field(ap_off, feed.k, th, 37.0, method="dft")
        err_off_db = float(safe_db(np.max(np.abs(E_fft_o - E_dft_o)) / np.max(np.abs(E_dft_o))))
        self.assertLess(err_off_db, -95.0)

    def test_hex_fft_single_reflector_offset_co_cx_and_2d(self):
        """验证单反 0-CG 斜六边形 2D-FFT 双极化展开在 12 GHz 偏馈上的 CO/CX 跃升及 2D 斜六边形闭环。"""
        freq = 12e9
        D, F, ox = 1.0, 0.6, 0.5
        refl = ParabolicReflector(F, D, ox, 0.0)
        W = refl.focus()
        ax = refl.center() - W
        ax /= np.linalg.norm(ax)
        feed = ComplexGaussianFeed(freq, edge_angle_deg=45.0, edge_taper_db=-12.0, pol_angle_deg=0.0)
        th = np.linspace(0.0, 45.0, 181)

        nr, na = po_mesh_sizes(D, feed.lam, theta_max_deg=45.0, max_step_lam=0.5)
        pos, norms, weights, _ = generate_parabolic_quadrature(F, D, nr, na, offset_x=ox, quad_order=7)
        _, H_inc = feed.fields(pos, W, ax)
        E_po0, _ = compute_po_far_field(pos, norms, weights, H_inc, feed.k, th, 0.0)
        E_po90, _ = compute_po_far_field(pos, norms, weights, H_inc, feed.k, th, 90.0)
        co_r0, _ = project_polarization(E_po0, th, 0.0)
        co_r90, cx_r90 = project_polarization(E_po90, th, 90.0)
        pk = float(np.max(np.abs(co_r0)))

        # 通过 build_gbma_expansion(..., gbma_beam_mode="hex_fft") 构建
        cfg = SimpleNamespace(
            F=F, D=D, offset_x=ox, offset_y=0.0,
            gbma_beam_mode="hex_fft", gbma_dual_pol=True,
        )
        exp_hex = build_gbma_expansion(feed, cfg, verbose=False)
        self.assertIsInstance(exp_hex, HexFFTSingleGBExpansion)
        self.assertGreater(exp_hex.dx_eff, 0.0)

        E0, _, _ = compute_fpo_gbma_far_field(exp_hex, th, 0.0)
        E90, _, _ = compute_fpo_gbma_far_field(exp_hex, th, 90.0)
        co_0, _ = project_polarization(E0, th, 0.0)
        co_90, cx_90 = project_polarization(E90, th, 90.0)

        pk_bias = abs(float(safe_db(np.max(np.abs(co_0)))) - float(safe_db(pk)))
        err_co0 = float(safe_db(np.max(np.abs(co_0 - co_r0)) / pk))
        err_co90 = float(safe_db(np.max(np.abs(co_90 - co_r90)) / pk))
        err_cx90 = float(safe_db(np.max(np.abs(cx_90 - cx_r90)) / pk))
        wide_m = th >= 5.0
        err_wide = float(safe_db(np.max(np.abs(co_0[wide_m] - co_r0[wide_m])) / pk))

        self.assertLess(pk_bias, 0.05)
        self.assertLess(err_co0, -40.0)
        self.assertLess(err_co90, -40.0)
        self.assertLess(err_cx90, -58.0)
        self.assertLess(err_wide, -70.0)

        # 验证单反 0-CG 斜六边形展开无缝对接 Stage 3 居中斜六边形 2D-FFT 立体方向图
        E2d, _, U, V, info2d = compute_fpo_gbma_far_field_2d(exp_hex, theta_max_deg=10.0, n_u=41, n_v=41)
        self.assertEqual(info2d["backend"], "sheared_hex_2d_fft")
        th_u = np.rad2deg(np.arcsin(U[:, 20]))
        E_1d_u, _, _ = compute_fpo_gbma_far_field(exp_hex, th_u, 0.0)
        err_2d_db = float(safe_db(np.max(np.abs(E2d[:, 20] - E_1d_u)) / np.max(np.abs(E_1d_u))))
        self.assertLess(err_2d_db, -85.0)

        # 验证椭圆/强交叉极化自定义复矢量馈源（field_fn）下双极化同时精确匹配 PO 的 CO 与 CX
        feed_cx = ComplexGaussianFeed(freq, edge_angle_deg=45.0, edge_taper_db=-12.0, pol_angle_deg=90.0)

        def _ellip_H(pts):
            _, h1 = feed.fields(pts, W, ax)
            _, h2 = feed_cx.fields(pts, W, ax)
            return h1 + 0.35j * h2

        H_ell_po = _ellip_H(pos)
        E_po_ell, _ = compute_po_far_field(pos, norms, weights, H_ell_po, feed.k, th[:61], 0.0)
        exp_ell = HexFFTSingleGBExpansion(feed, refl, field_fn=_ellip_H, verbose=False).build()
        E_gb_ell, _, _ = compute_fpo_gbma_far_field(exp_ell, th[:61], 0.0)
        co_pe, cx_pe = project_polarization(E_po_ell, th[:61], 0.0)
        co_ge, cx_ge = project_polarization(E_gb_ell, th[:61], 0.0)
        pk_e = float(np.max(np.abs(co_pe)))
        self.assertLess(float(safe_db(np.max(np.abs(co_ge - co_pe)) / pk_e)), -40.0)
        self.assertLess(float(safe_db(np.max(np.abs(cx_ge - cx_pe)) / pk_e)), -45.0)


if __name__ == "__main__":
    unittest.main()
