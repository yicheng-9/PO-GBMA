"""HO-CP97 统一高阶闭式解（Helmholtz/Paraxial）、无支割离焦 Faddeeva 与 Cauchy Stokes 护栏回归测试。"""
from __future__ import annotations
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pogbma.core.ticra_field import (
    C0,
    spherical_hats,
    project_polarization,
    safe_db,
    load_cut_file,
    compare_pattern_cuts,
)
from pogbma.core.feed_csp import ComplexGaussianFeed
from pogbma.core.surface import (
    ReflectorSurface,
    ParabolicReflector,
    HyperboloidReflector,
    ShapedParabolicReflector,
    FlatReflector,
)
from pogbma.mesh.quadrature import (
    po_mesh_sizes,
    generate_parabolic_quadrature,
    generate_hyperboloid_quadrature,
)
from pogbma.solvers.po.fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from pogbma.solvers.po.fpo_nearfield import compute_po_near_field
from pogbma.solvers.gbma import gb_farfield as gff
from pogbma.solvers.gbma.higher_order import faddeeva_quartic_moments
from pogbma.solvers.gbma.farfield import (
    BatchChouPathakSolver,
    FarFieldGBExpansion,
    compute_fpo_gbma_far_field,
)
from pogbma.solvers.gbma.nearfield import BatchChouPathakNearFieldSolver
from pogbma.solvers.gbma.vector_expand import build_beam_pol_basis
from pogbma.solvers.gbma.dual_stage import (
    build_cassegrain_geometry,
    subreflector_geometric_bandwidth_deg,
    subreflector_spatial_bandwidth_deg,
    SubreflectorGBMA,
    DualStageGBMAExpansion,
)


def _eval_paraxial_beam_H(pts_g, O, s_dir, e1, e2, Q0_mat, H0x, H0y, k):
    """精确 3D 旁轴/像散高斯波束复磁场 H(r)。"""
    dr = pts_g - O[None, :]
    zi = dr @ s_dir
    xi = dr @ e1
    yi = dr @ e2
    det_q = Q0_mat[0, 0] * Q0_mat[1, 1] - Q0_mat[0, 1] ** 2
    M0 = np.array(
        [[Q0_mat[1, 1], -Q0_mat[0, 1]], [-Q0_mat[0, 1], Q0_mat[0, 0]]],
        dtype=np.complex128,
    ) / det_q
    tr = M0[0, 0] + M0[1, 1]
    disc = np.sqrt((M0[0, 0] - M0[1, 1]) ** 2 + 4.0 * (M0[0, 1] ** 2))
    l1, l2 = 0.5 * (tr + disc), 0.5 * (tr - disc)
    M11, M22, M12 = M0[0, 0] + zi, M0[1, 1] + zi, M0[0, 1]
    det_mz = M11 * M22 - M12 * M12
    q11, q22, q12 = M22 / det_mz, M11 / det_mz, -M12 / det_mz
    div_fac = (np.sqrt(l1) / np.sqrt(l1 + zi)) * (np.sqrt(l2) / np.sqrt(l2 + zi))
    quad_p = q11 * xi * xi + 2.0 * q12 * xi * yi + q22 * yi * yi
    ph = np.exp(-1j * k * (zi + 0.5 * quad_p))
    hz = -(H0x * (q11 * xi + q12 * yi) + H0y * (q12 * xi + q22 * yi))
    return (div_fac * ph)[:, None] * (
        H0x * e1[None, :] + H0y * e2[None, :] + hz[:, None] * s_dir[None, :]
    )


def _exact_single_beam_po(surface, O, s_dir, e1, e2, Q0_mat, H0x, H0y, k, S_glob, nr=100, nphi=144):
    """高阶 2D Gauss-Legendre 单束 PO 远场基准（对齐 BatchChouPathakSolver 归一化）。"""
    a = 0.5 * surface.D
    r_gl, w_gl = np.polynomial.legendre.leggauss(nr)
    r = 0.5 * a * (r_gl + 1.0)
    wr = 0.5 * a * w_gl
    phi = np.linspace(0.0, 2.0 * np.pi, nphi, endpoint=False)
    R, P = np.meshgrid(r, phi, indexing="ij")
    W = np.outer(wr * r, np.full(nphi, 2.0 * np.pi / nphi)).ravel()
    xl = surface.ox + (R * np.cos(P)).ravel()
    yl = surface.oy + (R * np.sin(P)).ravel()
    zl = surface.z(xl, yl)
    dzx, dzy, *_ = surface.derivatives(xl, yl)
    pts_g = surface.frame.point_to_global(np.stack([xl, yl, zl], axis=-1))
    n_g = surface.frame.vec_to_global(np.stack([-dzx, -dzy, np.ones_like(xl)], axis=-1))
    H_inc = _eval_paraxial_beam_H(pts_g, O, s_dir, e1, e2, Q0_mat, H0x, H0y, k)
    J_dA = np.cross(n_g, H_inc) * W[:, None]
    I_vec = np.exp(1j * k * ((pts_g - O[None, :]) @ S_glob.T)).T @ J_dA
    T_vec = I_vec - np.sum(S_glob * I_vec, axis=-1, keepdims=True) * S_glob
    return (-1j * (k ** 2) / (2.0 * np.pi)) * T_vec


class TestHigherOrderGBMA(unittest.TestCase):
    def test_paraboloid_analytical_vs_stencil_cubic_quartic_rotated(self):
        """任意切平面旋转下，抛物面解析 3/4 阶系数与通用 5x5 数值模板精确吻合，平面镜恒为零。"""
        F, D = 6.0, 10.0
        refl = ParabolicReflector(F, D, 0.0, 0.0)
        pts_xy = np.array([[0.0, 0.0], [1.5, 0.0], [2.3, -1.9], [-3.8, 2.7], [4.5, -1.2]])
        O_g = np.column_stack([pts_xy[:, 0], pts_xy[:, 1], refl.z(pts_xy[:, 0], pts_xy[:, 1])])
        rng = np.random.default_rng(123)
        Rl = np.zeros((len(O_g), 3, 3))
        for i in range(len(O_g)):
            dzx, dzy, *_ = refl.derivatives(np.array([pts_xy[i, 0]]), np.array([pts_xy[i, 1]]))
            n = np.array([-dzx[0], -dzy[0], 1.0])
            n /= np.linalg.norm(n)
            t = rng.normal(size=3)
            xh = t - np.dot(t, n) * n
            xh /= np.linalg.norm(xh)
            Rl[i] = np.stack([xh, np.cross(n, xh), n], axis=0)

        z3_ana, z4_ana = refl.local_cubic_quartic_batch(O_g, Rl)
        z3_num, z4_num = ReflectorSurface.local_cubic_quartic_batch(refl, O_g, Rl)
        self.assertLess(float(np.max(np.abs(z3_ana - z3_num))), 1e-6)
        self.assertLess(float(np.max(np.abs(z4_ana - z4_num))), 1e-7)

        flat = FlatReflector(D=1.0)
        z3_f, z4_f = flat.local_cubic_quartic_batch(np.zeros((2, 3)), np.broadcast_to(np.eye(3), (2, 3, 3)))
        self.assertEqual(float(np.max(np.abs(z3_f))), 0.0)
        self.assertEqual(float(np.max(np.abs(z4_f))), 0.0)

    def test_helmholtz_phase_cancellation_and_branch_free_faddeeva(self):
        """验证 Helmholtz 波前在离轴聚焦抛物面 3/4 阶 1e-15 精确抵消，以及强离焦 Re(beta)<0 无支割 Faddeeva 积分。"""
        F, D = 6.0, 10.0
        W = np.array([0.0, 0.0, F])
        O_off = np.array([3.5, 0.0, 3.5 ** 2 / (4.0 * F)])
        d_off = O_off - W
        dm = float(np.linalg.norm(d_off))
        s_off = d_off / dm
        q_sph = 1.0 / dm - 1e-12j
        bs = BatchChouPathakSolver.from_parabolic_arrays(
            F, D, 0.0, 0.0, O_off[None, :], s_off[None, :], np.array([[0.0, 1.0, 0.0]]),
            np.array([dm]), np.array([1e-12 * dm * dm]), np.array([1.0 + 0j]), 300.0,
            Q0_mat_arr=np.diag([q_sph, q_sph])[None, :, :],
            higher_order=True, ho_beam_model="helmholtz",
        )
        S0, _, _ = spherical_hats(np.array([0.0]), 0.0)
        dz0 = float((S0 @ bs.Rl[0].T)[0, 2] - bs._c33[0, 0])
        c = bs._ho_cache
        res3 = max(abs(dz0 * c.c30_s[0, 0] + c.d30_b[0, 0]), abs(dz0 * c.c12_s[0, 0] + c.d12_b[0, 0]))
        res4 = max(
            abs(dz0 * c.c40_s[0, 0] + c.e40_b[0, 0]),
            abs(dz0 * c.c22_s[0, 0] + c.e22_b[0, 0]),
            abs(dz0 * c.c04_s[0, 0] + c.e04_b[0, 0]),
        )
        self.assertLess(res3, 1e-14)
        self.assertLess(res4, 1e-14)

        # 验证强离焦 + 反号球差 (Re(beta) < 0) 时带 p_chirp 的 Faddeeva 积分与数值积分精确一致
        for g, alpha in [(0.5, -0.3), (-0.5, 0.3), (1.5, -0.3), (-2.0, 0.5)]:
            p = 1.0 + 1j * g
            gam = 1j * alpha
            beta = gam / (p * p)
            I0_num = (
                quad(lambda t: np.real(p * np.exp(-p * t - gam * t * t)), 0.0, 40.0)[0]
                + 1j * quad(lambda t: np.imag(p * np.exp(-p * t - gam * t * t)), 0.0, 40.0)[0]
            )
            I0_ana, mu1, _ = faddeeva_quartic_moments(np.array([beta]), p_chirp=np.array([p]))
            self.assertLess(abs(I0_ana[0] - I0_num), 1e-7)
            self.assertLess(np.imag((-1j * p) / mu1[0]), 0.0)

    def test_single_beam_higher_order_stress_cases_vs_exact_po(self):
        """单束 4 组极限宽波束/斜入射/Zernike 赋形/近边缘像散工况相对原版 CP97 均获得 > 10 dB 精度跃升。"""
        F, D = 6.0, 10.0
        k = 2.0 * np.pi * 15e9 / C0
        W = np.array([0.0, 0.0, F])
        refl = ParabolicReflector(F, D, 0.0, 0.0)
        surf_z = ShapedParabolicReflector(
            F, D, 0.0, 0.0, zernike_terms=[(3, 1, 0.015), (4, 0, 0.020), (2, 2, 0.010)],
        )
        th = np.linspace(-2.5, 2.5, 61)
        S_glob, _, _ = spherical_hats(th, 0.0)

        cases = [
            ("on_axis_wide", refl, np.array([0.0, 0.0, 0.0]), 1.0, 1.0, 15.0),
            ("oblique_wide", refl, np.array([3.0, 0.0, 9.0 / (4.0 * F)]), 0.65, 0.65, 18.0),
            ("zernike_shaped", surf_z, np.array([2.2, 0.5, float(surf_z.z(2.2, 0.5))]), 0.65, 0.65, 9.0),
            ("near_rim_astig", refl, np.array([4.2, 0.0, 4.2 ** 2 / (4.0 * F)]), 0.90, 0.75, 10.0),
        ]
        for name, surf, O_pt, wx, wy, min_gain_db in cases:
            s_dir = (O_pt - W) / np.linalg.norm(O_pt - W)
            dm = float(np.linalg.norm(O_pt - W))
            e1 = np.array([0.0, 1.0, 0.0])
            e1 = e1 - np.dot(e1, s_dir) * s_dir
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(s_dir, e1)
            Q0 = np.diag([(1.0 / dm) - 1j * (2.0 / (k * wx * wx)), (1.0 / dm) - 1j * (2.0 / (k * wy * wy))])

            P_po = _exact_single_beam_po(surf, O_pt, s_dir, e1, e2, Q0, 1.0 + 0j, 0.0j, k, S_glob)
            bs_cp = BatchChouPathakSolver.from_general_surface_arrays(
                surf, O_pt[None, :], s_dir[None, :], e1[None, :], np.array([0.0]), np.array([1.0]),
                np.array([1.0 + 0j]), k, Q0_mat_arr=Q0[None, :, :], higher_order=False,
            )
            bs_ho = BatchChouPathakSolver.from_general_surface_arrays(
                surf, O_pt[None, :], s_dir[None, :], e1[None, :], np.array([0.0]), np.array([1.0]),
                np.array([1.0 + 0j]), k, Q0_mat_arr=Q0[None, :, :],
                higher_order=True, ho_beam_model="paraxial",
            )
            P_cp = bs_cp.evaluate_all_beams(S_glob, skip_interior_edge=False)[0]
            P_ho = bs_ho.evaluate_all_beams(S_glob, skip_interior_edge=False)[0]
            pk = float(np.max(np.linalg.norm(P_po, axis=-1)))
            max_cp = float(safe_db(np.max(np.linalg.norm(P_cp - P_po, axis=-1)) / pk))
            max_ho = float(safe_db(np.max(np.linalg.norm(P_ho - P_po, axis=-1)) / pk))
            self.assertGreater(max_cp - max_ho, min_gain_db, msg=f"{name}: CP={max_cp:.2f}, HO={max_ho:.2f}")

    def test_shaped_zernike_50ghz_few_beams_ho_gain_and_split_consistency(self):
        """50 GHz 强赋形 Zernike 反射面（少束 M=127）启用默认 HO-Helmholtz 获得 >10 dB 提升且双通道一致。"""
        F, D = 0.6, 1.0
        feed = ComplexGaussianFeed(freq=50e9, edge_angle_deg=45.0, edge_taper_db=-12.0)
        lam = feed.lam
        W_f = np.array([0.0, 0.0, F])
        shaped = ShapedParabolicReflector(
            F, D, 0.0, 0.0,
            zernike_terms=[(3, 1, 0.50 * lam), (4, 0, 0.50 * lam), (2, 2, 0.25 * lam)],
        )
        th = np.linspace(-6.0, 6.0, 121)
        S, _, _ = spherical_hats(th, 0.0)

        a = 0.5 * D
        r_gl, w_gl = np.polynomial.legendre.leggauss(100)
        r = 0.5 * a * (r_gl + 1.0)
        wr = 0.5 * a * w_gl
        phi_q = np.linspace(0.0, 2.0 * np.pi, 144, endpoint=False)
        R, P = np.meshgrid(r, phi_q, indexing="ij")
        Wq = np.outer(wr * r, np.full(144, 2.0 * np.pi / 144)).ravel()
        xl, yl = (R * np.cos(P)).ravel(), (R * np.sin(P)).ravel()
        zl = shaped.z(xl, yl)
        pts = np.stack([xl, yl, zl], axis=-1)
        dzx, dzy, *_ = shaped.derivatives(xl, yl)
        nrm = np.stack([-dzx, -dzy, np.ones_like(xl)], axis=-1)
        _, Hinc = feed.fields(pts, W_f, np.array([0.0, 0.0, -1.0]))
        I_v = np.exp(1j * feed.k * (pts @ S.T)).T @ (np.cross(nrm, Hinc) * Wq[:, None])
        E_po = (-1j * (feed.k ** 2) / (2.0 * np.pi)) * (I_v - np.sum(S * I_v, axis=-1, keepdims=True) * S)
        eco_po, _ = project_polarization(E_po, th, 0.0)
        pk_po = float(np.max(np.abs(eco_po)))

        dec = gff.decompose_feed_farfield(
            feed, ParabolicReflector(F, D, 0.0, 0.0), w_scale=1.8, cone_margin=1.15, n_beams_min=55, reg=1e-8
        )
        O_h, dm_l, d_l, eh_l, h0_l = [], [], [], [], []
        for dv, ehv, cf in zip(dec.dirs, dec.e_h_dirs, dec.c_far):
            Oh = shaped.hit_ray(W_f, dv)
            if Oh is not None:
                dm = float(np.linalg.norm(Oh - W_f))
                O_h.append(Oh); dm_l.append(dm); d_l.append(dv); eh_l.append(ehv)
                h0_l.append(complex(cf) * np.exp(-1j * feed.k * dm) / (feed.k * (dm + 1j * dec.b)))
        Oa, da, eha, La, ba, h0a = map(np.asarray, (O_h, d_l, eh_l, dm_l, np.full(len(dm_l), dec.b), h0_l))

        bs_cp = BatchChouPathakSolver.from_general_surface_arrays(shaped, Oa, da, eha, La, ba, h0a, feed.k, higher_order=False)
        bs_ho = BatchChouPathakSolver.from_general_surface_arrays(shaped, Oa, da, eha, La, ba, h0a, feed.k, higher_order=True)

        class _Wrap:
            pass

        wc = _Wrap(); wc.k = feed.k; wc.batch_solver = bs_cp
        wh = _Wrap(); wh.k = feed.k; wh.batch_solver = bs_ho

        Ec, _, _ = compute_fpo_gbma_far_field(wc, th, 0.0)
        Eh, _, _ = compute_fpo_gbma_far_field(wh, th, 0.0, split_interior_edge=True)
        Eh_ns, _, _ = compute_fpo_gbma_far_field(wh, th, 0.0, split_interior_edge=False)

        ec_c, _ = project_polarization(Ec, th, 0.0)
        ec_h, _ = project_polarization(Eh, th, 0.0)
        ec_ns, _ = project_polarization(Eh_ns, th, 0.0)

        max_cp = float(safe_db(np.max(np.abs(ec_c - eco_po)) / pk_po))
        max_ho = float(safe_db(np.max(np.abs(ec_h - eco_po)) / pk_po))
        pk_err_ho = abs(float(safe_db(np.max(np.abs(ec_h)))) - float(safe_db(pk_po)))
        split_diff = float(safe_db(np.max(np.abs(ec_h - ec_ns)) / pk_po))

        self.assertGreater(max_cp - max_ho, 10.0)
        self.assertLess(max_ho, -24.0)
        self.assertLess(pk_err_ho, 0.30)
        self.assertLess(split_diff, -90.0)

    def test_focused_paraboloid_helmholtz_zero_regression(self):
        """50 GHz 聚焦抛物面少束 (M=61) 启用默认 HO-Helmholtz 与原版 CP97 精度一致、零增益跌落。"""
        F, D = 0.6, 1.0
        feed = ComplexGaussianFeed(freq=50e9, edge_angle_deg=45.0, edge_taper_db=-12.0)
        refl = ParabolicReflector(F, D, 0.0, 0.0)
        th = np.linspace(0.0, 10.0, 121)

        nr, na = po_mesh_sizes(D, feed.lam, theta_max_deg=12.0, max_step_lam=0.5)
        pos, nrm, wts, _ = generate_parabolic_quadrature(F, D, nr, na)
        _, H_inc = feed.fields(pos, refl.focus(), np.array([0.0, 0.0, -1.0]))
        fpo_data = build_fpo_subdomains(pos, nrm, wts, H_inc, feed.k, D, 0.0, 0.0, n_sub=8)
        E_fpo, _, _ = compute_fpo_far_field(fpo_data, th, 0.0)
        eco_ref, _ = project_polarization(E_fpo, th, 0.0)
        pk_ref = float(np.max(np.abs(eco_ref)))

        exp_ho = FarFieldGBExpansion(feed, refl, w_scale=3.0, verbose=False, higher_order=True).build()
        E_ho, _, _ = compute_fpo_gbma_far_field(exp_ho, th, 0.0)
        ec_ho, _ = project_polarization(E_ho, th, 0.0)
        pk_diff = abs(float(safe_db(np.max(np.abs(ec_ho)))) - float(safe_db(pk_ref)))
        max_err = float(safe_db(np.max(np.abs(ec_ho - eco_ref)) / pk_ref))
        self.assertLess(pk_diff, 0.10)
        self.assertLess(max_err, -36.0)

    def test_cauchy_stokes_guard_elliptical_rim_beam(self):
        """常驻 Cauchy Stokes 护栏自动拦截高长宽比椭圆边缘束反鞍点发散（杜绝 +157 dB 溢出）并精确回退。"""
        F, D = 6.0, 10.0
        k = 2.0 * np.pi * 15e9 / C0
        refl = ParabolicReflector(F, D, 0.0, 0.0)
        W = refl.focus()
        O_rim = np.array([0.0, 4.85, 4.85 ** 2 / (4.0 * F)])
        s_rim = (O_rim - W) / np.linalg.norm(O_rim - W)
        dm = float(np.linalg.norm(O_rim - W))
        e1 = np.array([-1.0, 0.0, 0.0])
        e1 = e1 - np.dot(e1, s_rim) * s_rim
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(s_rim, e1)
        Q_ell = np.diag([(1.0 / dm) - 1j * (2.0 / (k * 0.90 ** 2)), (1.0 / dm) - 1j * (2.0 / (k * 0.055 ** 2))])

        th = np.linspace(-5.0, 5.0, 41)
        S, _, _ = spherical_hats(th, 0.0)
        bs = BatchChouPathakSolver.from_parabolic_arrays(
            F, D, 0.0, 0.0, O_rim[None, :], s_rim[None, :], e1[None, :],
            np.array([0.0]), np.array([1.0]), np.array([1.0 + 0j]), k,
            Q0_mat_arr=Q_ell[None, :, :], higher_order=False,
        )
        P_gb = bs.evaluate_all_beams(S, skip_interior_edge=False)[0]
        P_po = _exact_single_beam_po(refl, O_rim, s_rim, e1, e2, Q_ell, 1.0 + 0j, 0.0j, k, S, nr=160, nphi=240)
        pk = float(np.max(np.linalg.norm(P_po, axis=-1)))
        err = np.linalg.norm(P_gb - P_po, axis=-1) / pk

        self.assertTrue(bool(np.all(np.isfinite(P_gb))))
        self.assertGreater(bs.last_n_stokes, 0)
        self.assertLess(float(safe_db(np.max(err))), -20.0)
        self.assertLess(float(safe_db(np.sqrt(np.mean(err ** 2)))), -30.0)

    def test_hyperboloid_hit_rays_batch_exact_parity(self):
        """HyperboloidReflector.hit_rays_batch 解析批量求交与逐条 hit_ray 达到机器精度一致 (< 1e-13)。"""
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        W = hyp.focus()
        zf = np.array([0.0, 0.0, 1.0])
        dirs = gff.rotate_to_global(gff.hex_directions_chou2001(np.deg2rad(12.0), np.deg2rad(2.0)), zf)
        pts_b, t_b, valid_b = hyp.hit_rays_batch(W, dirs, allow_negative=False)

        self.assertTrue(bool(np.all(valid_b)))
        max_diff = 0.0
        for i, d in enumerate(dirs):
            p_s = hyp.hit_ray(W, d)
            self.assertIsNotNone(p_s)
            max_diff = max(max_diff, float(np.linalg.norm(pts_b[i] - p_s)))
            self.assertAlmostEqual(float(np.linalg.norm(p_s - W)), float(t_b[i]), places=12)
        self.assertLess(max_diff, 1e-13)

    def test_nearfield_return_E_false_exact_parity(self):
        """近场求解器 return_E=False, return_H=True 跳过 E 核分支与 return_E=True 结果达到机器精度一致。"""
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        r_chk = np.linspace(0.5, 5.0, 11)
        phi_chk = np.deg2rad(23.0)
        pts = np.column_stack([r_chk * np.cos(phi_chk), r_chk * np.sin(phi_chk), r_chk ** 2 / (4.0 * geom["F_main"])])

        for ho in (False, True):
            sub = SubreflectorGBMA(
                feed, hyp, w_spot_lam=4.2, spacing_ratio=0.95, cone_margin=1.10,
                reg=1e-8, dual_pol=True, match_mode="H", higher_order=ho,
            )
            E_both, H_both = sub.scattered_near_field(pts, return_E=True, return_H=True)
            E_none, H_only = sub.scattered_near_field(pts, return_E=False, return_H=True)
            self.assertIsNone(E_none)
            self.assertIsNotNone(E_both)
            rel_h = float(np.linalg.norm(H_only - H_both) / max(np.linalg.norm(H_both), 1e-30))
            self.assertLess(rel_h, 1e-14)

    def test_zero_pole_hp_ho_nf_single_convex_hyperboloid_beams(self):
        """无极点半平面条件高斯高阶近场解 (Zero-Pole HP-HO-NF) 在凸双曲面内区/近缘/边缘/光环 4 类波束上对 E/H 均显著超越原版 CP97-NF。"""
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        k = feed.k
        W = hyp.focus()
        zf = np.array([0.0, 0.0, 1.0])
        pos_sub, norm_sub, w_sub, _, _ = generate_hyperboloid_quadrature(
            geom["a_h"], geom["b_h"], geom["z0_hyp"], geom["rho_sub_max"],
            po1=72, po2=168, gl_order=3,
        )
        rhos = np.linspace(0.4, 5.0, 13)
        obs = np.vstack([
            np.column_stack([rhos, np.zeros_like(rhos), rhos ** 2 / (4.0 * geom["F_main"])]),
            np.column_stack([rhos * np.cos(np.pi / 4), rhos * np.sin(np.pi / 4), rhos ** 2 / (4.0 * geom["F_main"])]),
        ])
        w_spot = 0.0697

        for r_beam, min_gain_db in [(0.18, 18.0), (0.35, 12.0), (0.43, 10.0), (0.48, 12.0)]:
            z_b = float(hyp.z0 + hyp.a_h * np.sqrt(1.0 + (r_beam / hyp.b_h) ** 2))
            O_b = np.array([r_beam, 0.0, z_b], dtype=float)
            d_vec = O_b - W
            d_m = float(np.linalg.norm(d_vec))
            d_hat = d_vec / d_m
            _, eh, _ = gff.feed_far_polarization(feed, d_hat[None, :], zf)
            e1, e2, d_u = build_beam_pol_basis(d_hat[None, :], eh)
            invQ = 1.0 / ((1.0 / d_m) - 1j * (2.0 / (k * w_spot ** 2)))
            L_b, b_b = float(np.real(invQ)), float(np.imag(invQ))

            dr = pos_sub - O_b[None, :]
            zi = dr @ d_u[0]; xi = dr @ e1[0]; yi = dr @ e2[0]
            Qz = 1.0 / ((L_b + zi) + 1j * b_b)
            sc = ((L_b + 1j * b_b) * Qz) * np.exp(-1j * k * (zi + 0.5 * Qz * (xi * xi + yi * yi)))
            H_inc = sc[:, None] * (e1[0][None, :] - (Qz * xi)[:, None] * d_u[0][None, :])
            E_po, H_po = compute_po_near_field(pos_sub, norm_sub, w_sub, H_inc, k, obs, return_E=True, return_H=True)

            bs_cp = BatchChouPathakSolver.from_general_surface_arrays(
                hyp, O_b[None, :], d_u, e1, np.array([L_b]), np.array([b_b]), np.array([1.0 + 0j]), k
            )
            bs_ho = BatchChouPathakSolver.from_general_surface_arrays(
                hyp, O_b[None, :], d_u, e1, np.array([L_b]), np.array([b_b]), np.array([1.0 + 0j]), k
            )
            bs_ho.enable_higher_order(surface=hyp, beam_model="paraxial", include_amp_lap=True)

            Pe_cp, Ph_cp, r_cp = BatchChouPathakNearFieldSolver(bs_cp).evaluate_envelopes(obs, return_E=True, return_H=True)
            Pe_ho, Ph_ho, r_ho = BatchChouPathakNearFieldSolver(bs_ho).evaluate_envelopes(obs, return_E=True, return_H=True)
            ph = np.exp(-1j * k * r_cp)[0, :, None]
            E_cp, H_cp = ph * Pe_cp[0], ph * Ph_cp[0]
            E_ho, H_ho = ph * Pe_ho[0], ph * Ph_ho[0]

            err_h_cp = float(safe_db(np.linalg.norm(H_cp - H_po) / np.linalg.norm(H_po)))
            err_h_ho = float(safe_db(np.linalg.norm(H_ho - H_po) / np.linalg.norm(H_po)))
            err_e_cp = float(safe_db(np.linalg.norm(E_cp - E_po) / np.linalg.norm(E_po)))
            err_e_ho = float(safe_db(np.linalg.norm(E_ho - E_po) / np.linalg.norm(E_po)))
            self.assertGreater(err_h_cp - err_h_ho, min_gain_db)
            self.assertGreater(err_e_cp - err_e_ho, min_gain_db)

    def test_cassegrain_full_gbma_hp_ho_nf_grasp_benchmark(self):
        """15 GHz 卡塞格伦 Full-GBMA 启用 Zero-Pole HP-HO-NF 对标 GRASP：CO、远旁瓣、CX45 与离网插值全面跃升。"""
        ref_path = ROOT / "data" / "grasp_ref" / "dual_grasp1.cut"
        if not ref_path.exists():
            self.skipTest("GRASP reference cut file not found")
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0, pol_angle_deg=0.0)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        sub = SubreflectorGBMA(
            feed, hyp, w_spot_lam=0.0, spacing_ratio=0.85, cone_margin=1.25,
            reg=1e-10, dual_pol=True, match_mode="J", higher_order=True,
        )
        self.assertLess(sub.lsq_rel_err, 1e-4)
        # 检验离网 phi=23 deg 径向 Chebyshev 包络光滑无吉布斯跳变 (< -60 dB)
        r_chk = np.linspace(0.0, 5.0, 41)
        phi_23 = np.deg2rad(23.0)
        pts_23 = np.column_stack([r_chk * np.cos(phi_23), r_chk * np.sin(phi_23), r_chk ** 2 / (4.0 * geom["F_main"])])
        _, H_dir = sub.scattered_near_field(pts_23, return_E=False, return_H=True)
        _, H_pol, _ = sub.scattered_near_field_polar(
            r_chk, np.array([phi_23]), lambda x, y: (x * x + y * y) / (4.0 * geom["F_main"]),
            return_E=False, return_H=True,
        )
        rad_err = float(safe_db(np.max(np.abs(H_pol - H_dir)) / np.max(np.abs(H_dir))))
        self.assertLess(rad_err, -60.0)

        dual = DualStageGBMAExpansion(
            sub, geom, feed, main_mode="hex_fft", theta_nyq_deg=5.5,
            cone_margin=1.15, reg=1e-6, fft_defect_corr=True, dual_pol=True, match_mode="H",
        )
        self.assertEqual(dual.interp_k_phi, 8)
        th = np.linspace(-5.0, 5.0, 501)
        E0, _, _ = compute_fpo_gbma_far_field(dual, th, 0.0)
        E45, _, _ = compute_fpo_gbma_far_field(dual, th, 45.0)
        e1_0, _ = project_polarization(E0, th, 0.0, kind="ludwig3")
        _, e2_45 = project_polarization(E45, th, 45.0, kind="ludwig3")

        cuts = {round(float(c["phi"]), 1): c for c in load_cut_file(str(ref_path))}
        r5 = compare_pattern_cuts(cuts[0.0], {"theta": th, "e1": e1_0, "e2": np.zeros_like(e1_0)}, component="co", theta_window=(-5.0, 5.0))
        r35 = compare_pattern_cuts(cuts[0.0], {"theta": th, "e1": e1_0, "e2": np.zeros_like(e1_0)}, component="co", theta_window=(3.0, 5.0))
        rx = compare_pattern_cuts(cuts[45.0], {"theta": th, "e1": np.zeros_like(e2_45), "e2": e2_45}, component="cx", theta_window=(-5.0, 5.0))

        self.assertLess(abs(r5["peak_diff_db"]), 0.005)
        self.assertLess(r5["max_amp_err_db"], -75.0)
        self.assertLess(r5["rms_complex_err_db"], -88.0)
        self.assertLess(r35["rms_complex_err_db"], -43.0)
        self.assertLess(abs(rx["peak_diff_db"]), 0.05)
        self.assertLess(rx["rms_complex_err_db"], -52.0)

    def test_adaptive_kphi_upgrades_on_asymmetric_feed(self):
        """验证横向偏置馈源打破轴对称时，Stage 2 自适应方位采样能自动从 k_phi=8 升级至 16。"""
        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0, pol_angle_deg=0.0)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        # 横向偏移 8λ 破坏轴对称性，激发高阶方位谐波
        W_off = np.array([8.0 * feed.lam, 0.0, geom["z_F2"]], dtype=float)
        zf_off = hyp.center() - W_off
        zf_off /= np.linalg.norm(zf_off)
        sub_off = SubreflectorGBMA(
            feed, hyp, w_spot_lam=4.2, spacing_ratio=0.95, cone_margin=1.15,
            reg=1e-8, dual_pol=True, match_mode="J", feed_pos=W_off, feed_axis=zf_off,
            higher_order=False,
        )
        dual_off = DualStageGBMAExpansion(
            sub_off, geom, feed, main_mode="hex_fft", theta_nyq_deg=2.2,
            interp_k_rho=64, interp_k_phi=0, fft_defect_corr=False, dual_pol=True,
        )
        self.assertEqual(dual_off.interp_k_phi, 16)

    def test_wide_angle_grating_lobe_free_subreflector_bandwidth(self):
        """验证副面物理空间带宽封顶 + α=0.80 在跨越六边形周期栅瓣 θ_GL≈13° 扫描至 18° 时零栅瓣且波束数不爆炸。"""
        from pogbma.mesh.quadrature import generate_parabolic_quadrature
        from pogbma.solvers.po.fpo_solver import build_fpo_subdomains, compute_fpo_far_field
        from pogbma.solvers.po.fpo_nearfield import compute_fpo_near_field_polar

        geom = build_cassegrain_geometry(10.0, 0.6, 0.5, 1.5)
        feed = ComplexGaussianFeed(15e9, edge_angle_deg=geom["theta_s_deg"], edge_taper_db=-12.0, pol_angle_deg=0.0)
        hyp = HyperboloidReflector(
            geom["a_h"], geom["b_h"], geom["z0_hyp"],
            geom["rho_sub_max"], geom["z_F2"], geom["z_sub_rim"],
        )
        th_geo = subreflector_geometric_bandwidth_deg(geom)
        th_bw = subreflector_spatial_bandwidth_deg(geom, spacing_ratio=0.80, alias_tol_db=-35.0)
        self.assertGreater(th_geo, 5.0)
        self.assertLess(th_geo, 5.6)
        self.assertGreater(th_bw, th_geo)
        self.assertLess(th_bw, 6.2)

        sub = SubreflectorGBMA(
            feed, hyp, w_spot_lam=0.0, spacing_ratio=0.85, cone_margin=1.25,
            reg=1e-10, dual_pol=True, match_mode="J", higher_order=True,
        )
        # theta_nyq_deg=0 按精确弯曲面几何带宽 + 泊松混叠闭式公式自动封顶 (~5.72°)，配 α=0.80 压低周期栅瓣至 -179 dB
        dual = DualStageGBMAExpansion(
            sub, geom, feed, main_mode="hex_fft", theta_nyq_deg=0.0,
            spacing_ratio=0.80, fft_defect_corr=True, dual_pol=True,
        )
        self.assertLess(len(dual.beams), 10_500)

        # 精确检查跨栅瓣波段 [10°, 15°] 与 [15°, 18°]（θ_GL ≈ 12.95° 位于 [10°, 15°] 正中）
        th = np.concatenate([[0.0], np.linspace(10.0, 18.0, 81)])
        E_gb, _, _ = compute_fpo_gbma_far_field(dual, th, 0.0)
        e1_gb, _ = project_polarization(E_gb, th, 0.0, kind="ludwig3")

        W_f = np.array([0.0, 0.0, geom["z_F2"]]); zf = np.array([0.0, 0.0, 1.0])
        z_main = lambda x, y: (x * x + y * y) / (4.0 * geom["F_main"])
        pos_s, nrm_s, w_s, _, _ = generate_hyperboloid_quadrature(
            geom["a_h"], geom["b_h"], geom["z0_hyp"], geom["rho_sub_max"], po1=48, po2=128
        )
        _, H_is = feed.fields(pos_s, W_f, zf)
        fpo_sub = build_fpo_subdomains(pos_s, nrm_s, w_s, H_is, feed.k, geom["D_sub"], n_sub=8)
        pos_m, nrm_m, w_m, _ = generate_parabolic_quadrature(
            geom["F_main"], geom["D_main"], N_radial=240, N_azimuth=540, mesh_mode="polar_ring"
        )
        _, H_im, _ = compute_fpo_near_field_polar(fpo_sub, pos_m, z_main, 5.0, return_E=False, return_H=True)
        fpo_m = build_fpo_subdomains(pos_m, nrm_m, w_m, H_im, feed.k, geom["D_main"], n_sub=8)
        E_po, _, _ = compute_fpo_far_field(fpo_m, th, 0.0)
        e1_po, _ = project_polarization(E_po, th, 0.0, kind="ludwig3")

        pk0 = float(abs(e1_po[0]))
        m_gl = (th >= 10.0) & (th <= 15.0)
        diff_gl = np.abs(e1_gb[m_gl] - e1_po[m_gl])
        bpk_gl = float(np.max(np.abs(e1_po[m_gl])))
        self.assertLess(float(safe_db(np.max(diff_gl) / pk0)), -125.0)
        self.assertLess(float(safe_db(np.max(diff_gl) / bpk_gl)), -45.0)


if __name__ == "__main__":
    unittest.main()
