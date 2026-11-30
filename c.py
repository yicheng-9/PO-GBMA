"""抛物面天线 PO / FPO / GBMA / FPO-GBMA(方式1) / 孔径场法 远场极化分析 —— 计算主入口。

目录模块：
    ticra_field.py      TICRA §4.1 归一化单位、极化投影与 .cut 输出
    feed_csp.py         精确复源点（CSP）Huygens 高斯波束馈源
    mesh_parabolic.py   抛物面网格与 7 点高斯求积点生成
    po_solver.py        三维曲面矢量 PO 远场求解器
    fpo_solver.py       Boag 区域分解 + Chebyshev 相位插值快速 PO (FPO) 求解器
    gb_farfield.py      Chou et al. (2001) §II 馈源远场高斯波束六边形格点展开
    gb_single.py        Chou & Pathak (1997/2001) 单束高斯波束反射与边缘绕射一致渐近闭合解（含一阶无散纵场修正）
    gbma.py             张量向量化 GBMA 与 方式 1（FPO 相位剥离 + Chebyshev 插值加速 GBMA）
    aperture_solver.py  矢量惠更斯孔径场法（GO + 可分离 2D DFT）求解器

运行方式：
    python c.py
"""
from dataclasses import dataclass
import time
import numpy as np

from ticra_field import C0, project_polarization, safe_db, save_cut_file
from feed_csp import ComplexGaussianFeed, verify_feed_physics
from mesh_parabolic import generate_parabolic_quadrature, po_mesh_sizes
from po_solver import compute_po_far_field
from fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from gbma import (
    build_gbma_expansion,
    compute_gbma_far_field,
    compute_fpo_gbma_far_field,
)
from aperture_solver import build_aperture_field, compute_aperture_far_field


@dataclass
class AntennaConfig:
    # ---- 算法开关 ----
    run_po: bool = True                       # 三维曲面矢量 PO（基准）
    run_fpo: bool = True                      # Boag 区域分解 + 相位插值快速 PO (FPO)
    run_gbma: bool = True                     # Chou-Pathak 向量化高斯波束渐近闭合解 (GBMA)
    run_fpo_gbma: bool = True                 # 方式 1：FPO 相位剥离 + Chebyshev 插值加速 GBMA
    run_aperture: bool = True                 # 矢量惠更斯孔径场法（主瓣快速对比）

    # ---- 几何与电参数 ----
    freq: float = 12e9                        # 工作频率 (Hz)
    D: float = 1.0                            # 抛物面口径直径 (m)
    F: float = 0.6                            # 焦距 (m)
    offset_x: float = 0.5                     # 口径中心 x 偏置 (m)，0 为正馈
    offset_y: float = 0.0                     # 口径中心 y 偏置 (m)
    edge_angle_deg: float = 45.0              # 馈源边缘照射角 α (°)
    edge_taper_db: float = -12.0              # 馈源边缘锥削电平 (dB, 负值)

    # ---- 馈源极化 ----
    feed_pol_deg: float = 0.0                 # 馈源极化绕波束轴转角 φp (°)
    pol_type: str = 'ludwig3'                 # 'ludwig3' | 'thetaphi' | 'circular'

    # ---- 扫描与输出切面 ----
    theta_scan_deg: tuple = (0.0, 40.0, 361)  # (起始°, 终止°, 点数)
    phi_list: tuple = (0.0, 45.0, 90.0)       # 输出切面 φ (°)
    save_cut: bool = True                     # 是否保存 .cut 文件

    # ---- PO 数值积分设置 ----
    quad_order: int = 7                       # 7 = 7 点高斯求积（推荐）；1 = 形心单点
    po_n_radial: int = 0                      # 0 = 自动定网格
    po_n_azimuth: int = 0                     # 0 = 自动定网格
    po_max_step_lam: float = 0.5              # 网格步长上限 (λ)
    use_neumaier: bool = True                 # Neumaier 补偿求和

    # ---- Boag 快速 PO (FPO) 设置 ----
    fpo_n_sub: int = 8                        # 子域划分维度 (n_sub × n_sub)
    fpo_oversample: float = 2.5               # 局部带宽 Chebyshev 过采样倍数
    fpo_min_nodes: int = 10                   # 每个切面最少粗采样点数

    # ---- Chou-Pathak 高斯波束法 (GBMA & FPO-GBMA) 设置 ----
    gbma_beam_mode: str = 'multi'             # 'multi' 多束展开 | 'single' 单束 | 'auto'
    gbma_w_rel: float = 0.25                  # 式 (19) 光斑半径窗口内相对位置 [0, 1]
    gbma_cone_margin: float = 1.15            # 覆盖圆锥半张角余量倍数
    gbma_n_beams_min: int | None = 55         # 最小波束数（论文 §II 推荐 ~45-60 束）
    gbma_reg: float = 1e-8                    # 远场最小二乘 Tikhonov 正则化系数
    fpo_gbma_cheb_nodes: int = 28             # FPO-GBMA 每切面 Chebyshev 粗角度节点数

    # ---- 孔径场法设置 ----
    aperture_samples_per_lambda: float = 2.0  # 口径面采样密度 (点/λ)

    # ---- 自检开关 ----
    run_self_check: bool = True

    @property
    def lam(self) -> float:
        return C0 / self.freq

    @property
    def k(self) -> float:
        return 2.0 * np.pi * self.freq / C0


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
    print(f"{label:<10}φ={phi:<6g}{peak_co:>12.2f}{peak_cx:>12.2f}"
          f"{theta_scan[i_cx]:>10.2f}{xpd_worst:>12.2f}"
          f"{max_e:>13.3e}{max_h:>13.3e}")

    if save_cut:
        save_cut_file(f"{prefix}_CO_phi{phi:g}.cut", theta_scan, E1, None, phi_deg=phi)
        save_cut_file(f"{prefix}_CX_phi{phi:g}.cut", theta_scan, E2, None, phi_deg=phi)
    return E_far, E1, E2


def run_analysis(cfg: AntennaConfig):
    feed = ComplexGaussianFeed(
        cfg.freq, edge_angle_deg=cfg.edge_angle_deg,
        edge_taper_db=cfg.edge_taper_db, pol_angle_deg=cfg.feed_pol_deg,
    )
    focus = np.array([0.0, 0.0, cfg.F])
    z_center = (cfg.offset_x ** 2 + cfg.offset_y ** 2) / (4.0 * cfg.F)
    feed_axis = np.array([cfg.offset_x, cfg.offset_y, z_center]) - focus
    feed_axis /= np.linalg.norm(feed_axis)

    if cfg.run_self_check:
        verify_feed_physics(feed, focus, feed_axis)

    print(f"配置: f={cfg.freq/1e9:g} GHz (λ={cfg.lam*1e3:.2f} mm), D={cfg.D:g} m, "
          f"F={cfg.F:g} m, offset=({cfg.offset_x:g}, {cfg.offset_y:g})")

    theta_scan = np.linspace(*cfg.theta_scan_deg)
    header = (f"\n{'算法':<10}{'切面':<8}{'CO峰(dBi)':>12}{'CX峰(dBi)':>12}"
              f"{'CX峰θ(°)':>10}{'主瓣XPD(dB)':>12}{'max|E_far|':>13}{'max|H_far|':>13}")

    pos = norms = weights = E_inc = H_inc = None
    if cfg.run_po or cfg.run_fpo:
        nr, na = po_mesh_sizes(
            cfg.D, cfg.lam, theta_max_deg=float(np.max(np.abs(theta_scan))),
            n_radial=cfg.po_n_radial, n_azimuth=cfg.po_n_azimuth,
            max_step_lam=cfg.po_max_step_lam,
        )
        pos, norms, weights, n_tris = generate_parabolic_quadrature(
            cfg.F, cfg.D, nr, na, offset_x=cfg.offset_x, offset_y=cfg.offset_y,
            quad_order=cfg.quad_order,
        )
        E_inc, H_inc = feed.fields(pos, focus, feed_axis)
        print(f"[曲面采样] 网格 {nr}×{na} ({n_tris} 三角形, {cfg.quad_order} 点求积 → {len(weights)} 点)")
        print(f"           入射场 |E_inc|∈[{np.linalg.norm(E_inc,axis=1).min():.3e}, "
              f"{np.linalg.norm(E_inc,axis=1).max():.3e}], "
              f"|H_inc|∈[{np.linalg.norm(H_inc,axis=1).min():.3e}, "
              f"{np.linalg.norm(H_inc,axis=1).max():.3e}]")

    po_results = {}
    if cfg.run_po:
        t0 = time.perf_counter()
        print(header)
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far = compute_po_far_field(
                pos, norms, weights, H_inc, cfg.k, theta_scan, phi,
                use_neumaier=cfg.use_neumaier,
            )
            po_results[phi] = _summarize_cut(
                "PO", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "PO", cfg.save_cut,
            )
        dt_po = time.perf_counter() - t0
        print(f"[PO] 远场积分耗时 {dt_po:.3f} s")

    if cfg.run_fpo:
        t0 = time.perf_counter()
        fpo_data = build_fpo_subdomains(
            pos, norms, weights, H_inc, cfg.k, cfg.D,
            offset_x=cfg.offset_x, offset_y=cfg.offset_y, n_sub=cfg.fpo_n_sub,
        )
        print(f"\n[FPO] 区域分解: {fpo_data['n_sub_active']} 个非空子域 "
              f"(最大子域半径 {fpo_data['max_radius']/cfg.lam:.2f}λ)")
        print(header)
        n_coarse_used = 0
        max_rel_err = 0.0
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far, n_coarse_used = compute_fpo_far_field(
                fpo_data, theta_scan, phi,
                oversample=cfg.fpo_oversample, min_nodes=cfg.fpo_min_nodes,
                use_neumaier=cfg.use_neumaier,
            )
            _summarize_cut(
                "FPO", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "FPO", cfg.save_cut,
            )
            if phi in po_results:
                E_po = po_results[phi][0]
                rel = np.max(np.abs(E_far - E_po)) / np.max(np.abs(E_po))
                max_rel_err = max(max_rel_err, float(rel))
        dt_fpo = time.perf_counter() - t0
        msg = f"[FPO] 远场积分耗时 {dt_fpo:.3f} s (每切面仅算 {n_coarse_used}/{len(theta_scan)} 个 Chebyshev 节点"
        if po_results:
            msg += f", 相对 PO 最大误差 {max_rel_err:.2e} = {20*np.log10(max(max_rel_err,1e-30)):.1f} dB"
        print(msg + ")")

    gb_exp = None
    gbma_results = {}
    if cfg.run_gbma or cfg.run_fpo_gbma:
        print()
        t_exp0 = time.perf_counter()
        gb_exp = build_gbma_expansion(feed, cfg, verbose=True)
        dt_exp = time.perf_counter() - t_exp0
        print(f"       (馈源高斯波束展开与局部装配耗时 {dt_exp*1e3:.1f} ms)")

    if cfg.run_gbma:
        t0 = time.perf_counter()
        print(header)
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far = compute_gbma_far_field(gb_exp, theta_scan, phi)
            gbma_results[phi] = _summarize_cut(
                "GBMA", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "GBMA", cfg.save_cut,
            )
        dt_gbma = time.perf_counter() - t0
        print(f"[GBMA] 远场评估耗时 {dt_gbma*1e3:.1f} ms ({dt_gbma:.3f} s)")

    if cfg.run_fpo_gbma:
        t0 = time.perf_counter()
        print(header)
        k_used = 0
        max_rel_gb = 0.0
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far, k_used = compute_fpo_gbma_far_field(
                gb_exp, theta_scan, phi, n_cheb_nodes=cfg.fpo_gbma_cheb_nodes,
            )
            _summarize_cut(
                "FPO-GBMA", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "FPO_GBMA", cfg.save_cut,
            )
            if phi in gbma_results:
                E_gb = gbma_results[phi][0]
                rel = np.max(np.abs(E_far - E_gb)) / np.max(np.abs(E_gb))
                max_rel_gb = max(max_rel_gb, float(rel))
        dt_fgb = time.perf_counter() - t0
        msg = (f"[FPO-GBMA] 远场评估耗时 {dt_fgb*1e3:.1f} ms ({dt_fgb:.4f} s, "
               f"每切面仅算 {k_used}/{len(theta_scan)} 个 Chebyshev 节点")
        if gbma_results:
            msg += f", 相对直接 GBMA 最大误差 {max_rel_gb:.2e} = {20*np.log10(max(max_rel_gb,1e-30)):.1f} dB"
        print(msg + ")")

    if cfg.run_aperture:
        t0 = time.perf_counter()
        ap = build_aperture_field(
            feed, cfg.D, cfg.F, focus, feed_axis,
            offset_x=cfg.offset_x, offset_y=cfg.offset_y,
            samples_per_lambda=cfg.aperture_samples_per_lambda,
        )
        print(f"\n[孔径场] 网格 {ap['N']}×{ap['N']} (有效点 {int(np.sum(ap['mask']))}), "
              f"平面近似有效角区 θ ≤ {ap['theta_limit_deg']:.1f}°")
        print(header)
        for phi in cfg.phi_list:
            phi = float(phi)
            E_far, H_far = compute_aperture_far_field(ap, cfg.k, theta_scan, phi)
            _summarize_cut(
                "孔径场", phi, theta_scan, E_far, H_far,
                cfg.pol_type, "AP", cfg.save_cut,
            )
        print(f"[孔径场] 耗时 {time.perf_counter() - t0:.3f} s")


if __name__ == "__main__":
    config = AntennaConfig(
        # run_po=False,
        run_fpo=True,
        run_gbma=False,
        run_fpo_gbma=True,
        run_aperture=False,
        freq=12e9,
        D=1.0,
        F=0.6,
        offset_x=0.0,
        offset_y=0.0,
        edge_angle_deg=45.0,
        edge_taper_db=-12.0,
        feed_pol_deg=0.0,
        pol_type='ludwig3',
        theta_scan_deg=(0.0, 20.0, 181),
        phi_list=(0.0, 45.0, 90.0),
        quad_order=7,
        po_max_step_lam=0.5,
        fpo_n_sub=8,
        fpo_oversample=2.5,
        gbma_beam_mode='multi',
        gbma_w_rel=0.25,
        gbma_cone_margin=1.15,
        gbma_n_beams_min=55,
        fpo_gbma_cheb_nodes=28,
        aperture_samples_per_lambda=2.0,
        save_cut=True,
        run_self_check=True,
    )
    run_analysis(config)