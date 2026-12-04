"""
dual_reflector_main.py
======================
轴对称卡塞格伦（Cassegrain）双反射面天线远场求解主入口（风格与 c.py 保持一致）。
第一步优化（方向 1 + 2）已集成：
    1. 按 TICRA GRASP §4.2.1.3.1 式 (4.108)-(4.109) 自适应确定副面与主面极坐标求积网格；
    2. 按 GRASP §4.2.1.2 式 (4.99)-(4.100) 补齐近场完整核（含 1/(jkR) 项），并支持按
       §4.2.1.4 式 (4.115)-(4.118) 统计副面与主面溢出损耗（Spillover, dB）；
    3. 副面 -> 主面级联升级为「极坐标 2D 近场 FPO」（径向 Chebyshev + 环向周期三角插值），
       消除正方形粗网格四角 21.5% 无效点并大幅压缩粗节点与总耗时。

依赖工程模块（同目录或 PYTHONPATH 下）：
    - ticra_field.py     (C0, project_polarization, safe_db, save_cut_file)
    - feed_csp.py        (ComplexGaussianFeed, verify_feed_physics)
    - mesh_parabolic.py  (generate_parabolic_quadrature)
    - fpo_solver.py      (build_fpo_subdomains, compute_fpo_far_field)
    - fpo_nearfield.py   (compute_po_near_field, compute_fpo_near_field_polar, compute_spillover)
    - gb_farfield.py     (hex_directions_chou2001, rotate_to_global, feed_far_polarization)
    - gb_single.py       (LocalSurfaceModel, GaussianBeam)
    - gbma.py            (ParabolicReflector, GBBeamEntry, BatchChouPathakSolver, compute_fpo_gbma_far_field)
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np

from ticra_field import C0, project_polarization, safe_db, save_cut_file
from feed_csp import ComplexGaussianFeed, verify_feed_physics
from mesh_parabolic import generate_parabolic_quadrature
from fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from fpo_nearfield import (
    compute_po_near_field,
    compute_fpo_near_field_polar,
    compute_spillover,
)
import gb_farfield as gff
import gb_single as gs
from gbma import (
    ParabolicReflector,
    GBBeamEntry,
    BatchChouPathakSolver,
    compute_fpo_gbma_far_field,
)
from gbma_dual import (
    HyperboloidReflector,
    SubreflectorGBMA,
    DualStageGBMAExpansion,
)


@dataclass
class DualReflectorConfig:
    # ---- 算法开关 ----
    run_fpo: bool = True                      # 两级极坐标 FPO 级联（方向 1+2）
    run_fpo_gbma: bool = True                 # 混合模式（副面近场 FPO + 主面 FPO-GBMA）
    run_full_gbma: bool = True                # 双级全 GBMA（副面近场 GBMA -> 主面 FPO-GBMA，方向 3B+4）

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
    theta_scan_deg: tuple = (-2.0, 2.0, 401)  # (起始°, 终止°, 点数)
    phi_list: tuple = (0.0,)                  # 输出切面 φ (°)
    save_cut: bool = True                     # 是否保存 .cut 文件

    # ---- 副面与主面自适应网格（0 = 按 GRASP §4.2.1.3.1 式 4.108-4.109 自动确定）----
    po_safety_margin: float = 1.25            # 双反自动网格安全余量倍数（压低远旁瓣求积本底）
    sub_po1: int = 0                          # 副面径向总求积点数（0=自动）
    sub_po2: int = 0                          # 副面外缘方位点数（0=自动）
    sub_gl_order: int = 3                     # 副面径向每区间 GL 阶数
    sub_fpo_n_sub: int = 8                    # 副面 FPO 子域划分 (n_sub × n_sub)
    sub_to_main_k_rho: int = 0               # 副面->主面极坐标径向 Chebyshev 粗节点数
    sub_to_main_k_phi: int = 0               # 副面->主面极坐标环向周期粗节点数

    main_po1: int = 0                         # 主面径向总求积点数（0=按远场公式+副面绕射波纹公式自动确定）
    main_po2: int = 0                         # 主面外缘方位点数（0=自动）
    main_gl_order: int = 3                    # 主面径向每区间 GL 阶数
    main_fpo_n_sub: int = 8                   # 主面远场 FPO 子域划分
    fpo_oversample: float = 2.5               # 远场 FPO 过采样倍数
    use_neumaier: bool = True

    # ---- Spillover 与自检开关 ----
    calc_spillover: bool = True               # 按 GRASP 式 (4.115)-(4.118) 统计副面/主面溢出损耗
    verify_sub_to_main: bool = True           # 抽样校验极坐标近场 FPO 相对直接近场 PO 的精度
    run_self_check: bool = False

    # ---- 主面 FPO-GBMA 参数 ----
    sub_gbma_w_spot_lam: float = 4.0         # 副面局域窄光斑半宽 (λ)
    gbma_w_scale: float = 1.25                # 方向 4：主面光斑缩放倍数（压缩 500λ 波束数）
    gbma_dtheta_factor: float = 0.80
    gbma_cone_margin: float = 1.15
    gbma_n_beams_min: int = 75
    gbma_reg: float = 1e-6
    gbma_main_mode: str = 'local_sparse'     # 'local_sparse'(局域窄光斑+稀疏CG) | 'waist_f1'
    gbma_theta_nyq_deg: float = 0.0          # 0=按 1.05*theta_max_scan 自动确定主面奈奎斯特截止角
    fpo_gbma_cheb_nodes: int = 32
    full_gbma_interp_k_rho: int = 56          # 副面->主面极坐标径向插值节点（解析副面绕射波纹）
    full_gbma_interp_k_phi: int = 12          # 副面->主面极坐标环向插值节点（偏馈时建议 24-32）

    @property
    def lam(self) -> float:
        return C0 / self.freq

    @property
    def k(self) -> float:
        return 2.0 * np.pi * self.freq / C0


def grasp_po_grid_sizes(D: float, lam: float, theta_max_deg: float) -> tuple[int, int]:
    """GRASP §4.2.1.3.1 式 (4.108)-(4.109): 圆形口径聚焦反射面 PO 网格 (po1, po2)。"""
    z = 1.09 * np.pi * (D / lam) * np.sin(np.deg2rad(theta_max_deg)) + 10.0
    po1 = max(12, int(round(z / 2.4)))
    po2 = max(24, int(round(z)))
    return po1, po2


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
                                    po1: int, po2: int, gl_order: int = 3):
    """生成副双曲面 z = z0 + a_h*sqrt(1 + rho^2/b_h^2) 的 GRASP 面积型全局 Gauss-Legendre 极坐标求积。"""
    po1 = max(2, int(po1))
    na_max = max(16, int(np.ceil(po2 / 8.0)) * 8)
    t_gl, w_gl = np.polynomial.legendre.leggauss(po1)
    u_nodes = 0.5 * (t_gl + 1.0)
    r_nodes = rho_max * np.sqrt(u_nodes)
    w_area_r = 0.25 * (rho_max * rho_max) * w_gl

    x_list, y_list, wp_list = [], [], []
    for rq, wr_area in zip(r_nodes, w_area_r):
        na_r = min(na_max, max(16, int(np.ceil((na_max * (rq / rho_max) + 16.0) / 8.0)) * 8))
        dphi = 2.0 * np.pi / na_r
        phi = (np.arange(na_r, dtype=float) + 0.5) * dphi
        x_list.append(rq * np.cos(phi))
        y_list.append(rq * np.sin(phi))
        wp_list.append(np.full(na_r, wr_area * dphi))

    x = np.concatenate(x_list)
    y = np.concatenate(y_list)
    wp = np.concatenate(wp_list)
    sq = np.sqrt(1.0 + (x * x + y * y) / (b_h * b_h))
    z = z0 + a_h * sq
    dz_dx = (a_h / (b_h * b_h)) * x / sq
    dz_dy = (a_h / (b_h * b_h)) * y / sq
    jac = np.sqrt(1.0 + dz_dx ** 2 + dz_dy ** 2)
    normals = np.stack([dz_dx / jac, dz_dy / jac, -1.0 / jac], axis=-1)
    positions = np.stack([x, y, z], axis=-1)
    return positions, normals, wp * jac, po1, na_max


class VirtualFeedGBExpansion:
    """以主焦点 F1 为虚源相心，对副面散射场做复高斯波束展开并装配主面 BatchChouPathakSolver。"""

    def __init__(self, cfg: DualReflectorConfig, geom: dict, fpo_sub: dict,
                 feed: ComplexGaussianFeed):
        self.k = cfg.k
        self.refl = ParabolicReflector(geom['F_main'], geom['D_main'], 0.0, 0.0)
        W = self.refl.focus()
        zf_hat = np.array([0.0, 0.0, -1.0])
        df = geom['F_main']

        theta_rim = self.refl.theta_extent(W, zf_hat)
        theta_max = float(theta_rim * cfg.gbma_cone_margin)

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

        # 使用极坐标近场 FPO 批量求测试点副面散射场（彻底告别慢速逐点 PO）
        a_test = float(np.max(np.hypot(pts_test[:, 0], pts_test[:, 1])))
        _, H_sub_on_test, _ = compute_fpo_near_field_polar(
            fpo_sub, pts_test,
            z_func=lambda x, y: (x * x + y * y) / (4.0 * geom['F_main']),
            a_max=a_test,
            k_rho=cfg.sub_to_main_k_rho, k_phi=cfg.sub_to_main_k_phi,
            return_E=False, return_H=True,
        )
        _, e_h_test, _ = gff.feed_far_polarization(feed, S_test, zf_hat)
        H_scalar = np.sum(H_sub_on_test * e_h_test, axis=-1)
        F_target_complex = H_scalar * (self.k * r_test) * np.exp(1j * self.k * r_test)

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
    t_total0 = time.perf_counter()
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

    # 1. Task 1: 按 GRASP 式 (4.108)-(4.109) 自适应离散副面（θ_0 = θ_m）并计算副面电流与 Spillover
    t0 = time.perf_counter()
    auto_sub_po1, auto_sub_po2 = grasp_po_grid_sizes(geom['D_sub'], cfg.lam, geom['theta_m_deg'])
    mrg = max(1.0, float(cfg.po_safety_margin))
    sub_po1 = cfg.sub_po1 if cfg.sub_po1 > 0 else int(np.ceil(mrg * auto_sub_po1))
    sub_po2 = cfg.sub_po2 if cfg.sub_po2 > 0 else int(np.ceil(mrg * auto_sub_po2))

    pos_sub, norm_sub, w_sub, sub_nr_eff, sub_na_eff = generate_hyperboloid_quadrature(
        geom['a_h'], geom['b_h'], geom['z0_hyp'], geom['rho_sub_max'],
        po1=sub_po1, po2=sub_po2, gl_order=cfg.sub_gl_order,
    )
    E_inc_sub, H_inc_sub = feed.fields(pos_sub, focus_feed, feed_axis)
    fpo_sub = build_fpo_subdomains(
        pos_sub, norm_sub, w_sub, H_inc_sub, cfg.k, geom['D_sub'], n_sub=cfg.sub_fpo_n_sub
    )
    dt_task1 = time.perf_counter() - t0
    print(f"\n[Task 1 副面电流] PO1={sub_nr_eff}, PO2={sub_na_eff} -> M_sub={len(w_sub)} 点 "
          f"(子域 {fpo_sub['n_sub_active']} 个), 耗时 {dt_task1:.3f} s")
    if cfg.calc_spillover:
        p_sub, sp_sub = compute_spillover(E_inc_sub, H_inc_sub, norm_sub, w_sub, cfg.k)
        print(f"                  Relative power hitting subreflector: {p_sub:.6f}  |  Spillover: {sp_sub:.4f} dB")

    theta_scan = np.linspace(*cfg.theta_scan_deg)
    theta_max_scan = float(np.max(np.abs(theta_scan)))
    header = (f"\n{'算法':<12}{'切面':<8}{'CO峰(dBi)':>12}{'CX峰(dBi)':>12}"
              f"{'CX峰θ(°)':>10}{'主瓣XPD(dB)':>12}{'max|E_far|':>13}{'max|H_far|':>13}")

    # 2. Task 2 & 3: 两级极坐标 FPO 级联
    fpo_results = {}
    if cfg.run_fpo:
        t0 = time.perf_counter()
        auto_m_po1, auto_m_po2 = grasp_po_grid_sizes(geom['D_main'], cfg.lam, theta_max_scan)
        # 双反主面径向需同时解析远场扫描角与副面边缘绕射波纹
        sub_ripple_po1 = int(round(7.5 * (geom['D_sub'] / cfg.lam) * np.sin(np.deg2rad(geom['theta_m_deg']))))
        m_po1 = cfg.main_po1 if cfg.main_po1 > 0 else int(np.ceil(mrg * auto_m_po1 + sub_ripple_po1))
        # 方位向留足安全余量，避免 -70 dB 以下远旁瓣出现环向混叠
        m_po2 = cfg.main_po2 if cfg.main_po2 > 0 else max(int(np.ceil(mrg * auto_m_po2)), sub_po2)
        pos_main, norm_main, w_main, m_po1_eff = generate_parabolic_quadrature(
            geom['F_main'], geom['D_main'],
            N_radial=m_po1, N_azimuth=m_po2,
            mesh_mode='polar_ring',
        )
        E_inc_main, H_inc_main, (kr, kp) = compute_fpo_near_field_polar(
            fpo_sub, pos_main,
            z_func=lambda x, y: (x * x + y * y) / (4.0 * geom['F_main']),
            a_max=0.5 * geom['D_main'],
            k_rho=cfg.sub_to_main_k_rho, k_phi=cfg.sub_to_main_k_phi,
            return_E=cfg.calc_spillover, return_H=True,
        )
        dt_task2 = time.perf_counter() - t0
        print(f"\n[Task 2 主面电流 (极坐标 2D 近场 FPO)] PO1={m_po1_eff}, PO2={m_po2} "
              f"-> M_main={len(w_main)} 点, 粗网格 {kr}×{kp}={kr*kp} 点, 耗时 {dt_task2:.2f} s")
        if cfg.calc_spillover:
            p_main, sp_main = compute_spillover(E_inc_main, H_inc_main, norm_main, w_main, cfg.k)
            print(f"                  Relative power hitting main reflector: {p_main:.6f}  |  Spillover: {sp_main:.4f} dB")

        if cfg.verify_sub_to_main:
            r_chk = np.linspace(0.0, 0.5 * geom['D_main'], 11)
            phi_chk = np.deg2rad(23.0)
            pts_chk = np.stack([r_chk * np.cos(phi_chk), r_chk * np.sin(phi_chk), r_chk**2 / (4.0 * geom['F_main'])], axis=-1)
            _, H_chk_po = compute_po_near_field(
                pos_sub, norm_sub, w_sub, H_inc_sub, cfg.k, pts_chk, return_E=False, return_H=True
            )
            _, H_chk_fpo, _ = compute_fpo_near_field_polar(
                fpo_sub, pts_chk,
                z_func=lambda x, y: (x * x + y * y) / (4.0 * geom['F_main']),
                a_max=0.5 * geom['D_main'],
                k_rho=cfg.sub_to_main_k_rho, k_phi=cfg.sub_to_main_k_phi,
                return_E=False, return_H=True,
            )
            err_s2m = 20.0 * np.log10(
                np.max(np.abs(H_chk_fpo - H_chk_po)) / np.max(np.abs(H_chk_po)) + 1e-30
            )
            print(f"                  [精度自检] 极坐标 2D 近场 FPO vs 直接近场 PO 误差 = {err_s2m:.1f} dB")

        t1 = time.perf_counter()
        fpo_main = build_fpo_subdomains(
            pos_main, norm_main, w_main, H_inc_main, cfg.k, geom['D_main'], n_sub=cfg.main_fpo_n_sub
        )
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
        dt_task3 = time.perf_counter() - t1
        print(f"[Task 3 主面远场 FPO] 耗时 {dt_task3:.3f} s (Chebyshev 节点 K={k_ff}/{len(theta_scan)})")
        print(f"[Dual-FPO 总耗时] {dt_task1 + dt_task2 + dt_task3:.2f} s")

    # 3. 虚源复 GB 展开 + 主面 FPO-GBMA（可选）
    if cfg.run_fpo_gbma:
        t0 = time.perf_counter()
        v_exp = VirtualFeedGBExpansion(cfg, geom, fpo_sub, feed)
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

    # 4. 双级全 GBMA（副面凸双曲面近场 GBMA -> 主面虚源复展开 FPO-GBMA，全程零数值面元积分）
    if cfg.run_full_gbma:
        t0 = time.perf_counter()
        hyp_refl = HyperboloidReflector(
            geom['a_h'], geom['b_h'], geom['z0_hyp'],
            geom['rho_sub_max'], geom['z_F2'], geom['z_sub_rim'],
        )
        sub_gbma = SubreflectorGBMA(
            feed, hyp_refl,
            w_spot_lam=cfg.sub_gbma_w_spot_lam,
            cone_margin=cfg.gbma_cone_margin,
            reg=cfg.gbma_reg,
        )
        dt_s1 = time.perf_counter() - t0

        t1 = time.perf_counter()
        th_nyq_auto = cfg.gbma_theta_nyq_deg if cfg.gbma_theta_nyq_deg > 0 else max(2.0, 1.05 * theta_max_scan)
        dual_gb = DualStageGBMAExpansion(
            sub_gbma, geom, feed,
            main_w_scale=cfg.gbma_w_scale,
            main_dtheta_factor=cfg.gbma_dtheta_factor,
            cone_margin=cfg.gbma_cone_margin,
            n_beams_min=cfg.gbma_n_beams_min,
            reg=cfg.gbma_reg,
            interp_k_rho=cfg.full_gbma_interp_k_rho,
            interp_k_phi=cfg.full_gbma_interp_k_phi,
            main_mode=cfg.gbma_main_mode,
            theta_nyq_deg=th_nyq_auto,
        )
        dt_s2 = time.perf_counter() - t1

        print(f"\n[双级全 GBMA] Stage1 副面 GBMA: M_sub={len(sub_gbma.beams)} (w_spot={sub_gbma.w_spot*1e3:.1f}mm, "
              f"LSQ={sub_gbma.lsq_rel_err:.2e}, {dt_s1*1e3:.0f} ms)")
        print(f"              Stage2 主面展开 [{dual_gb.main_mode}]: M_main={len(dual_gb.beams)} "
              f"(w={dual_gb.w_refl*1e3:.1f}mm, θ_Nyq={dual_gb.theta_nyq_deg:.2f}°, "
              f"nnz/行={dual_gb.nnz_per_row:.0f}, CG={dual_gb.cg_iters}步, "
              f"LSQ={dual_gb.lsq_rel_err:.2e}, {dt_s2:.2f} s)")

        t2 = time.perf_counter()
        print(header)
        k_used = 0
        max_rel = 0.0
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far, k_used = compute_fpo_gbma_far_field(
                dual_gb, theta_scan, phi, n_cheb_nodes=cfg.fpo_gbma_cheb_nodes
            )
            _summarize_cut(
                "Full-GBMA", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "Dual_Full_GBMA", cfg.save_cut,
            )
            if phi in fpo_results:
                E_ref = fpo_results[phi][0]
                rel = np.max(np.abs(E_far - E_ref)) / np.max(np.abs(E_ref))
                max_rel = max(max_rel, float(rel))
        dt_ff = time.perf_counter() - t2
        msg = (f"[双级全 GBMA] 主面远场 {dt_ff*1e3:.1f} ms (K={k_used}/{len(theta_scan)}), "
               f"全链路总耗时 {dt_s1 + dt_s2 + dt_ff:.2f} s")
        if fpo_results:
            msg += f", 相对 Dual-FPO 最大误差 {max_rel:.2e} = {20*np.log10(max(max_rel,1e-30)):.1f} dB"
        print(msg)


if __name__ == "__main__":
    config = DualReflectorConfig(
        run_fpo=True,
        run_fpo_gbma=False,
        run_full_gbma=True,
        freq=15.0e9,
        D_main=10.0,
        f_over_D=0.6,
        foci_dist_rel=0.5,
        sub_eccentricity=1.5,
        edge_taper_db=-12.0,
        feed_pol_deg=0.0,
        pol_type='ludwig3',
        theta_scan_deg=(-5.0, 5.0, 1001),
        phi_list=(0.0,),
        save_cut=True,
        calc_spillover=True,
        verify_sub_to_main=True,
    )
    run_dual_analysis(config)