"""
dual_reflector_main.py
======================
轴对称卡塞格伦（Cassegrain）双反射面天线远场求解主入口（风格与 c.py 保持一致）。
支持两种快速算法并输出 GRASP .cut 文件：
    1. FPO 级联       ：馈源 -> 副双曲面 -> 主抛物面（2D 近场 FPO 相位剥离插值）-> 主面远场 FPO
    2. FPO-GBMA 级联  ：馈源 -> 副双曲面近场散射 -> 以主焦点 F1 为虚源相心的复高斯波束展开
                       -> 主抛物面 BatchChouPathakSolver + Chebyshev 角度插值（FPO-GBMA）

依赖工程模块（同目录或 PYTHONPATH 下）：
    - ticra_field.py     (C0, project_polarization, safe_db, save_cut_file)
    - feed_csp.py        (ComplexGaussianFeed, verify_feed_physics)
    - mesh_parabolic.py  (generate_parabolic_quadrature)
    - fpo_solver.py      (build_fpo_subdomains, compute_fpo_far_field, _chebyshev_barycentric_matrix)
    - fpo_nearfield.py   (compute_po_near_field, _subdomain_nf_envelope)
    - gb_farfield.py     (hex_directions_chou2001, rotate_to_global, feed_far_polarization)
    - gb_single.py       (LocalSurfaceModel, GaussianBeam)
    - gbma.py            (ParabolicReflector, GBBeamEntry, BatchChouPathakSolver, compute_fpo_gbma_far_field)

运行方式：
    python dual_reflector_main.py
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np

from ticra_field import C0, project_polarization, safe_db, save_cut_file
from feed_csp import ComplexGaussianFeed, verify_feed_physics
from mesh_parabolic import generate_parabolic_quadrature
from fpo_solver import (
    build_fpo_subdomains,
    compute_fpo_far_field,
    _chebyshev_barycentric_matrix,
)
from fpo_nearfield import compute_po_near_field, _subdomain_nf_envelope
import gb_farfield as gff
import gb_single as gs
from gbma import (
    ParabolicReflector,
    GBBeamEntry,
    BatchChouPathakSolver,
    compute_fpo_gbma_far_field,
)


@dataclass
class DualReflectorConfig:
    # ---- 算法开关 ----
    run_fpo: bool = True                      # 两级 FPO 级联（近场 2D FPO + 远场 FPO）
    run_fpo_gbma: bool = True                 # 副面散射虚源复 GB 展开 + 主面 FPO-GBMA

    # ---- 双反射面几何与电参数（默认对应 TICRA Reflector Wizard 截图配置）----
    freq: float = 15.0e9                      # 工作频率 (Hz)
    D_main: float = 10.0                      # 主抛物面口径直径 (m)
    f_over_D: float = 0.6                     # 主面焦径比 F/D
    foci_dist_rel: float = 0.5                # 双焦点间距与主面焦距之比 (2c / F)
    sub_eccentricity: float = 1.5             # 副面偏心率 e (>1 为双曲面卡塞格伦)
    edge_taper_db: float = -12.0              # 馈源在副面边缘处的照射锥削 (dB)
    feed_pol_deg: float = 0.0                 # 馈源极化角 φ_p (°)
    pol_type: str = 'ludwig3'                 # 'ludwig3' | 'thetaphi' | 'circular'

    # ---- 远场扫描与输出切面 ----
    theta_scan_deg: tuple = (-5.0, 5.0, 1001) # (起始°, 终止°, 点数)
    phi_list: tuple = (0.0,)                  # 输出切面 φ (°)
    save_cut: bool = True                     # 是否保存 .cut 文件

    # ---- 副面与主面数值离散设置（FPO 级联）----
    sub_n_panels: int = 28                    # 副面径向 Gauss-Legendre 区间数
    sub_gl_order: int = 3                     # 副面每区间 GL 阶数
    sub_na_max: int = 288                     # 副面外缘环向点数
    sub_fpo_n_sub: int = 8                    # 副面 FPO 子域划分 (n_sub × n_sub)
    sub_to_main_k2d: int = 34                 # 副面->主面 2D Chebyshev 粗网格点数

    main_n_radial: int = 80                   # 主面径向 GL 区间数
    main_n_azimuth: int = 256                 # 主面外缘环向点数
    main_fpo_n_sub: int = 8                   # 主面远场 FPO 子域划分
    fpo_oversample: float = 2.5               # 远场 FPO 过采样倍数
    use_neumaier: bool = True

    # ---- 主面 FPO-GBMA 虚源复高斯波束展开设置 ----
    gbma_w_scale: float = 1.25                # 光斑半径相对 w_min 倍数（高频自适应）
    gbma_dtheta_factor: float = 0.78          # 式 (13) 角间距过采样因子
    gbma_cone_margin: float = 1.15            # 覆盖主面圆锥半张角余量
    gbma_n_beams_min: int = 75                # 最少波束数下限
    gbma_reg: float = 1e-8                    # 最小二乘正则化系数
    fpo_gbma_cheb_nodes: int = 40             # FPO-GBMA 远场切面 Chebyshev 粗节点数

    # ---- 自检开关 ----
    run_self_check: bool = False

    @property
    def lam(self) -> float:
        return C0 / self.freq

    @property
    def k(self) -> float:
        return 2.0 * np.pi * self.freq / C0


def build_cassegrain_geometry(cfg: DualReflectorConfig) -> dict:
    """解析计算轴对称卡塞格伦双反射面几何参数。"""
    F = cfg.f_over_D * cfg.D_main
    two_c = cfg.foci_dist_rel * F
    c_hyp = 0.5 * two_c
    e = cfg.sub_eccentricity
    if e <= 1.0:
        raise ValueError(f"当前脚本面向卡塞格伦双曲面副面，要求偏心率 e > 1，当前 e={e}")

    M_mag = (e + 1.0) / (e - 1.0)
    F_eq = M_mag * F
    theta_m = 2.0 * np.arctan(cfg.D_main / (4.0 * F))
    theta_s = 2.0 * np.arctan(np.tan(0.5 * theta_m) / M_mag)

    z_F1 = F                                  # 主焦点（副面虚焦点）
    z_F2 = F - two_c                          # 馈源实焦点
    z0_hyp = 0.5 * (z_F1 + z_F2)
    a_h = c_hyp / e
    b_h = np.sqrt(c_hyp ** 2 - a_h ** 2)

    tan_m, tan_s = np.tan(theta_m), np.tan(theta_s)
    z_sub_rim = (z_F1 * tan_m + z_F2 * tan_s) / (tan_m + tan_s)
    rho_sub_max = (z_sub_rim - z_F2) * tan_s
    D_sub = 2.0 * rho_sub_max

    return {
        'F_main': F,
        'D_main': cfg.D_main,
        'two_c': two_c,
        'e_sub': e,
        'a_h': a_h,
        'b_h': b_h,
        'z0_hyp': z0_hyp,
        'z_F1': z_F1,
        'z_F2': z_F2,
        'z_sub_vertex': z0_hyp + a_h,
        'z_sub_rim': z_sub_rim,
        'rho_sub_max': rho_sub_max,
        'D_sub': D_sub,
        'M_mag': M_mag,
        'F_eq': F_eq,
        'theta_m_deg': float(np.rad2deg(theta_m)),
        'theta_s_deg': float(np.rad2deg(theta_s)),
    }


def generate_hyperboloid_quadrature(a_h: float, b_h: float, z0: float, rho_max: float,
                                    n_panels: int = 28, gl_order: int = 3, na_max: int = 288):
    """生成副双曲面 z = z0 + a_h*sqrt(1 + rho^2/b_h^2) 的极坐标高斯求积点与指向馈源(-z)法向量。"""
    r_edges = np.linspace(0.0, rho_max, n_panels + 1)
    u_gl, w_gl = np.polynomial.legendre.leggauss(gl_order)
    x_list, y_list, wp_list = [], [], []
    for i in range(n_panels):
        r0, r1 = r_edges[i], r_edges[i + 1]
        rm, dr = 0.5 * (r0 + r1), 0.5 * (r1 - r0)
        for q in range(gl_order):
            rq = rm + dr * u_gl[q]
            wr = dr * w_gl[q]
            na_r = max(16, int(np.ceil((na_max * (rq / rho_max)) / 8.0)) * 8)
            dphi = 2.0 * np.pi / na_r
            phi = (np.arange(na_r) + 0.5) * dphi
            x_list.append(rq * np.cos(phi))
            y_list.append(rq * np.sin(phi))
            wp_list.append(np.full(na_r, wr * rq * dphi))

    x = np.concatenate(x_list)
    y = np.concatenate(y_list)
    wp = np.concatenate(wp_list)
    sq = np.sqrt(1.0 + (x * x + y * y) / (b_h * b_h))
    z = z0 + a_h * sq
    dz_dx = (a_h / (b_h * b_h)) * x / sq
    dz_dy = (a_h / (b_h * b_h)) * y / sq
    jac = np.sqrt(1.0 + dz_dx ** 2 + dz_dy ** 2)
    # 指向馈源侧 (-z 半空间) 的单位法向量
    normals = np.stack([dz_dx / jac, dz_dy / jac, -1.0 / jac], axis=-1)
    positions = np.stack([x, y, z], axis=-1)
    return positions, normals, wp * jac


def compute_sub_to_main_fpo(fpo_sub: dict, pos_main: np.ndarray,
                            D_main: float, F_main: float, k: float, k2d: int):
    """用 2D 近场 FPO 将副面散射磁场 H_scat_sub 映射到主面全部积分点。"""
    a_main = 0.5 * D_main
    xc, _ = _chebyshev_barycentric_matrix(np.array([0.0]), -a_main, a_main, k2d)
    Xc, Yc = np.meshgrid(xc, xc, indexing='ij')
    Zc = (Xc ** 2 + Yc ** 2) / (4.0 * F_main)
    obs_coarse = np.stack([Xc.ravel(), Yc.ravel(), Zc.ravel()], axis=-1)

    _, Wx = _chebyshev_barycentric_matrix(pos_main[:, 0], -a_main, a_main, k2d)
    _, Wy = _chebyshev_barycentric_matrix(pos_main[:, 1], -a_main, a_main, k2d)

    H_inc_main = np.zeros((pos_main.shape[0], 3), dtype=np.complex128)
    for sub in fpo_sub['subdomains']:
        _, H_env_c = _subdomain_nf_envelope(sub, obs_coarse, k, return_H=True)
        H_c2 = H_env_c.reshape(k2d, k2d, 3)
        H_env_f = np.einsum('mb,mbc->mc', Wy, np.einsum('ma,abc->mbc', Wx, H_c2))
        R_m = np.linalg.norm(pos_main - sub['r_m'][None, :], axis=-1)
        H_inc_main += H_env_f * (np.exp(-1j * k * R_m) / R_m)[:, None]

    H_inc_main *= (-1j * k / (4.0 * np.pi))
    return H_inc_main


class VirtualFeedGBExpansion:
    """以主焦点 F1 为虚源相心，对副面散射场做复高斯波束展开并装配主面 BatchChouPathakSolver。"""

    def __init__(self, cfg: DualReflectorConfig, geom: dict,
                 pos_sub, norm_sub, w_sub, H_inc_sub, feed: ComplexGaussianFeed):
        self.k = cfg.k
        self.refl = ParabolicReflector(geom['F_main'], geom['D_main'], 0.0, 0.0)
        W = self.refl.focus()                 # 虚焦点 F1 = (0, 0, F_main)
        zf_hat = np.array([0.0, 0.0, -1.0])   # 从 F1 指向主面顶点
        df = geom['F_main']

        theta_rim = self.refl.theta_extent(W, zf_hat)
        theta_max = float(theta_rim * cfg.gbma_cone_margin)

        # 高频自适应光斑半径 w 与共焦参数 b
        w_min = float(np.sqrt(4.0 * df / self.k))
        w_max = float(self.refl.D / 4.0)
        w = float(np.clip(cfg.gbma_w_scale * w_min, w_min * 1.001, w_max))
        kw2_4 = self.k * (w ** 2) / 4.0
        b = float(kw2_4 - np.sqrt(max(kw2_4 ** 2 - df ** 2, 0.0)))
        self.b = b
        self.w0 = float(np.sqrt(2.0 * b / self.k))

        dtheta_13 = float(np.sqrt(8.0 * np.log(4.0) / (3.0 * self.k * b)))
        dtheta = dtheta_13 * float(np.clip(cfg.gbma_dtheta_factor, 0.2, 1.0))
        dirs_loc = gff.hex_directions_chou2001(theta_max, dtheta)
        if cfg.gbma_n_beams_min and len(dirs_loc) < int(cfg.gbma_n_beams_min):
            ratio = np.sqrt(len(dirs_loc) / float(cfg.gbma_n_beams_min))
            dtheta *= max(ratio * 0.95, 0.2)
            dirs_loc = gff.hex_directions_chou2001(theta_max, dtheta)
        dirs_glob = gff.rotate_to_global(dirs_loc, zf_hat)

        # 在过采样测试方向（位于主抛物面曲面上）直接用副面 PO 评估精确复散射磁场
        test_loc = gff.hex_directions_chou2001(theta_max, dtheta / 2.0)
        S_test = gff.rotate_to_global(test_loc, zf_hat)
        pts_test, r_test, valid_test = [], [], []
        for idx_t, d_t in enumerate(S_test):
            O_t = self.refl.hit_ray(W, d_t)
            if O_t is not None:
                pts_test.append(O_t)
                r_test.append(float(np.linalg.norm(O_t - W)))
                valid_test.append(idx_t)
        pts_test = np.asarray(pts_test, dtype=float)
        r_test = np.asarray(r_test, dtype=float)
        S_test = S_test[valid_test]

        _, H_sub_on_test = compute_po_near_field(
            pos_sub, norm_sub, w_sub, H_inc_sub, self.k, pts_test, return_H=True
        )
        # 投影到虚源主磁场极化 e_H 并剥离虚拟球面波因子 exp(-jk r)/(k r) 得到复方向图
        _, e_h_test, _ = gff.feed_far_polarization(feed, S_test, zf_hat)
        H_scalar = np.sum(H_sub_on_test * e_h_test, axis=-1)
        F_target_complex = H_scalar * (self.k * r_test) * np.exp(1j * self.k * r_test)

        # 复最小二乘拟合展开系数（同时保留副面边缘绕射的幅相波纹）
        cos_gamma = np.clip(S_test @ dirs_glob.T, -1.0, 1.0)
        Psi_mat = np.exp(-0.5 * self.k * b * (1.0 - cos_gamma ** 2))
        M_all = len(dirs_glob)
        if cfg.gbma_reg > 0.0:
            scale = np.linalg.norm(Psi_mat) / np.sqrt(max(Psi_mat.size, 1))
            A_aug = np.vstack([Psi_mat, np.sqrt(cfg.gbma_reg) * scale * np.eye(M_all)])
            b_aug = np.concatenate([F_target_complex, np.zeros(M_all, dtype=complex)])
        else:
            A_aug, b_aug = Psi_mat, F_target_complex
        c_far_all, *_ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
        self.lsq_rel_err = float(
            np.linalg.norm(Psi_mat @ c_far_all - F_target_complex)
            / max(np.linalg.norm(F_target_complex), 1e-30)
        )

        keep = [i for i, d in enumerate(dirs_glob) if self.refl.hit_ray(W, d) is not None]
        dirs_k = dirs_glob[keep]
        c_k = c_far_all[keep]
        _, e_h_k, _ = gff.feed_far_polarization(feed, dirs_k, zf_hat)

        beams = []
        for d, e_h, cf in zip(dirs_k, e_h_k, c_k):
            O = self.refl.hit_ray(W, d)
            d_m = float(np.linalg.norm(O - W))
            lm = gs.LocalSurfaceModel(self.refl.F, self.refl.D, 0.0, 0.0, O)
            to_loc = np.stack([lm.xhat, lm.yhat, lm.zhat])
            h0 = complex(cf) * np.exp(-1j * self.k * d_m) / (self.k * (d_m + 1j * b))
            bm = gs.GaussianBeam(b, d_m, to_loc @ d, to_loc @ e_h, k=self.k, H0_complex=h0)
            beams.append(GBBeamEntry(O, d_m, d, lm, bm, h0, self.refl.inside(O)))

        self.beams = beams
        self.batch_solver = BatchChouPathakSolver(beams, self.k)
        self.dtheta_deg = float(np.rad2deg(dtheta))
        self.n_test = len(pts_test)


def _summarize_cut(label: str, phi: float, theta_scan, E_far, H_far,
                   pol_type: str, prefix: str, save_cut: bool):
    E1, E2 = project_polarization(E_far, theta_scan, phi, kind=pol_type)
    dBi_co = safe_db(E1)
    dBi_cx = safe_db(E2)

    peak_co = float(np.max(dBi_co))
    i_cx = int(np.argmax(dBi_cx))
    peak_cx = float(dBi_cx[i_cx])
    main = np.abs(dBi_co - peak_co) <= 3.0
    xpd_worst = float(np.min(dBi_co[main] - dBi_cx[main]))

    max_e = float(np.max(np.linalg.norm(E_far, axis=1)))
    max_h = float(np.max(np.linalg.norm(H_far, axis=1)))
    print(f"{label:<12}φ={phi:<6g}{peak_co:>12.2f}{peak_cx:>12.2f}"
          f"{theta_scan[i_cx]:>10.2f}{xpd_worst:>12.2f}"
          f"{max_e:>13.3e}{max_h:>13.3e}")

    if save_cut:
        save_cut_file(f"{prefix}_CO_phi{phi:g}.cut", theta_scan, E1, None, phi_deg=phi)
        save_cut_file(f"{prefix}_CX_phi{phi:g}.cut", theta_scan, E2, None, phi_deg=phi)
    return E_far, E1, E2


def run_dual_analysis(cfg: DualReflectorConfig):
    geom = build_cassegrain_geometry(cfg)
    feed = ComplexGaussianFeed(
        cfg.freq, edge_angle_deg=geom['theta_s_deg'],
        edge_taper_db=cfg.edge_taper_db, pol_angle_deg=cfg.feed_pol_deg,
    )
    focus_feed = np.array([0.0, 0.0, geom['z_F2']])
    feed_axis = np.array([0.0, 0.0, 1.0])

    if cfg.run_self_check:
        verify_feed_physics(feed, focus_feed, feed_axis)

    print(f"双反射面配置: f={cfg.freq/1e9:g} GHz (λ={cfg.lam*1e3:.3f} mm), "
          f"主面 D={geom['D_main']:g} m ({geom['D_main']/cfg.lam:.2f}λ), F={geom['F_main']:g} m, "
          f"副面 e={geom['e_sub']:g}, D_sub={geom['D_sub']:.3f} m ({geom['D_sub']/cfg.lam:.1f}λ), "
          f"F_eq={geom['F_eq']:g} m, θ_s={geom['theta_s_deg']:.3f}°")

    # 1. 副面离散与入射场（FPO 与 FPO-GBMA 共用）
    pos_sub, norm_sub, w_sub = generate_hyperboloid_quadrature(
        geom['a_h'], geom['b_h'], geom['z0_hyp'], geom['rho_sub_max'],
        n_panels=cfg.sub_n_panels, gl_order=cfg.sub_gl_order, na_max=cfg.sub_na_max,
    )
    _, H_inc_sub = feed.fields(pos_sub, focus_feed, feed_axis)
    print(f"[副面采样] M_sub={len(w_sub)} 点")

    theta_scan = np.linspace(*cfg.theta_scan_deg)
    header = (f"\n{'算法':<12}{'切面':<8}{'CO峰(dBi)':>12}{'CX峰(dBi)':>12}"
              f"{'CX峰θ(°)':>10}{'主瓣XPD(dB)':>12}{'max|E_far|':>13}{'max|H_far|':>13}")

    # 2. 两级 FPO 级联
    fpo_results = {}
    if cfg.run_fpo:
        t0 = time.perf_counter()
        pos_main, norm_main, w_main, _ = generate_parabolic_quadrature(
            geom['F_main'], geom['D_main'],
            N_radial=cfg.main_n_radial, N_azimuth=cfg.main_n_azimuth,
            mesh_mode='polar_ring', gl_order=3,
        )
        fpo_sub = build_fpo_subdomains(
            pos_sub, norm_sub, w_sub, H_inc_sub, cfg.k, geom['D_sub'], n_sub=cfg.sub_fpo_n_sub
        )
        H_inc_main = compute_sub_to_main_fpo(
            fpo_sub, pos_main, geom['D_main'], geom['F_main'], cfg.k, cfg.sub_to_main_k2d
        )
        t_s2m = time.perf_counter() - t0

        t1 = time.perf_counter()
        fpo_main = build_fpo_subdomains(
            pos_main, norm_main, w_main, H_inc_main, cfg.k, geom['D_main'], n_sub=cfg.main_fpo_n_sub
        )
        print(f"\n[双反 FPO] 主面采样 M_main={len(w_main)} 点, 副面->主面 2D 近场 FPO 耗时 {t_s2m:.2f} s")
        print(header)
        k_ff = 0
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far, k_ff = compute_fpo_far_field(
                fpo_main, theta_scan, phi,
                oversample=cfg.fpo_oversample, use_neumaier=cfg.use_neumaier,
            )
            fpo_results[phi] = _summarize_cut(
                "Dual-FPO", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "Dual_FPO", cfg.save_cut,
            )
        dt_ff = time.perf_counter() - t1
        print(f"[双反 FPO] 主面远场耗时 {dt_ff:.3f} s (Chebyshev 节点 K={k_ff}/{len(theta_scan)})")

    # 3. 虚源复 GB 展开 + 主面 FPO-GBMA
    if cfg.run_fpo_gbma:
        t0 = time.perf_counter()
        v_exp = VirtualFeedGBExpansion(cfg, geom, pos_sub, norm_sub, w_sub, H_inc_sub, feed)
        dt_exp = time.perf_counter() - t0
        n_in = sum(1 for b in v_exp.beams if b.inside)
        print(f"\n[双反 FPO-GBMA] 虚源复 GB 展开: M={len(v_exp.beams)} (口径内 {n_in}/{len(v_exp.beams)}), "
              f"测试点 {v_exp.n_test}, Δθ={v_exp.dtheta_deg:.2f}°, LSQ残差={v_exp.lsq_rel_err:.2e}, "
              f"展开耗时 {dt_exp:.2f} s")

        t1 = time.perf_counter()
        print(header)
        k_used = 0
        max_rel = 0.0
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far, k_used = compute_fpo_gbma_far_field(
                v_exp, theta_scan, phi, n_cheb_nodes=cfg.fpo_gbma_cheb_nodes
            )
            _summarize_cut(
                "Dual-FPOGBMA", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "Dual_FPO_GBMA", cfg.save_cut,
            )
            if phi in fpo_results:
                E_ref = fpo_results[phi][0]
                rel = np.max(np.abs(E_far - E_ref)) / np.max(np.abs(E_ref))
                max_rel = max(max_rel, float(rel))
        dt_gb = time.perf_counter() - t1
        msg = (f"[双反 FPO-GBMA] 主面远场耗时 {dt_gb*1e3:.1f} ms "
               f"(Chebyshev 节点 K={k_used}/{len(theta_scan)}")
        if fpo_results:
            msg += f", 相对 Dual-FPO 最大误差 {max_rel:.2e} = {20*np.log10(max(max_rel,1e-30)):.1f} dB"
        print(msg + ")")


if __name__ == "__main__":
    config = DualReflectorConfig(
        # run_fpo=False,
        # run_fpo_gbma=False,
        freq=15.0e9,
        D_main=10.0,
        f_over_D=0.6,
        foci_dist_rel=0.5,
        sub_eccentricity=1.5,
        edge_taper_db=-12.0,
        feed_pol_deg=0.0,
        pol_type='ludwig3',
        theta_scan_deg=(-2.0, 2.0, 401),
        phi_list=(0.0,),
        save_cut=True,
        fpo_gbma_cheb_nodes=40,
    )
    run_dual_analysis(config)