"""抛物面天线 FPO + PTD 远场极化分析 —— 计算主入口。

目录模块：
    ticra_field.py      TICRA §4.1 归一化单位、极化投影与 .cut 输出
    feed_csp.py         精确复源点（CSP）Huygens 高斯波束馈源
    mesh_parabolic.py   优化抛物面网格（polar_ring / adaptive_tri / legacy_tri）与边缘求积生成
    fpo_solver.py       Boag 区域分解 + Chebyshev 相位插值快速 PO (FPO) 求解器
    ptd_solver.py       GRASP §4.2.2 (Shore & Yaghjian) 物理绕射理论 (PTD) 边缘修正求解器

运行方式：
    python c.py
"""
from dataclasses import dataclass
import time
import numpy as np

from ticra_field import C0, project_polarization, safe_db, save_cut_file
from feed_csp import ComplexGaussianFeed, verify_feed_physics
from mesh_parabolic import generate_parabolic_quadrature, po_mesh_sizes
from fpo_solver import build_fpo_subdomains, compute_fpo_far_field
from ptd_solver import prepare_ptd_edge_data, compute_ptd_far_field, verify_ptd_physics


@dataclass
class AntennaConfig:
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

    # ---- 曲面采样与网格模式设置 ----
    mesh_mode: str = 'polar_ring'             # 'polar_ring' (推荐) | 'adaptive_tri' | 'legacy_tri'
    po_gl_order: int = 3                      # 'polar_ring' 模式下每径向子区间 Gauss-Legendre 阶数
    quad_order: int = 7                       # 三角形模式下求积阶数: 7 = 7点Dunavant；1 = 形心单点
    po_n_radial: int = 0                      # 0 = 按 GRASP 式 (4.108) 自动定网格
    po_n_azimuth: int = 0                     # 0 = 按 GRASP 式 (4.108) 自动定网格
    po_max_step_lam: float = 0.5              # 网格有效步长上限 (λ)
    use_neumaier: bool = True                 # Neumaier 补偿求和

    # ---- Boag 快速 PO (FPO) 设置 ----
    fpo_n_sub: int = 8                        # 子域划分维度 (n_sub × n_sub)
    fpo_oversample: float = 2.5               # 局部带宽 Chebyshev 过采样倍数
    fpo_min_nodes: int = 10                   # 每个切面最少粗采样点数

    # ---- GRASP §4.2.2 PTD 边缘绕射可选设置 ----
    enable_ptd: bool = True                   # 是否启用 PTD 边缘条纹流一维线积分修正
    ptd_n_edge: int = 0                       # 0 = 按 GRASP 式 (4.112) 自动确定边缘积分点数
    ptd_ray_mode: str = 'poynting'            # 'poynting' (GRASP 式 4.124 默认) | 'geometric'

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
        if cfg.enable_ptd:
            verify_ptd_physics()

    print(f"配置: f={cfg.freq/1e9:g} GHz (λ={cfg.lam*1e3:.2f} mm), D={cfg.D:g} m, "
          f"F={cfg.F:g} m, offset=({cfg.offset_x:g}, {cfg.offset_y:g}), "
          f"mesh={cfg.mesh_mode}, PTD={'开启' if cfg.enable_ptd else '关闭'}")

    theta_scan = np.linspace(*cfg.theta_scan_deg)
    header = (f"\n{'算法':<10}{'切面':<8}{'CO峰(dBi)':>12}{'CX峰(dBi)':>12}"
              f"{'CX峰θ(°)':>10}{'主瓣XPD(dB)':>12}{'max|E_far|':>13}{'max|H_far|':>13}")

    # ---- 生成曲面采样点 ----
    nr, na = po_mesh_sizes(
        cfg.D, cfg.lam, theta_max_deg=float(np.max(np.abs(theta_scan))),
        n_radial=cfg.po_n_radial, n_azimuth=cfg.po_n_azimuth,
        max_step_lam=cfg.po_max_step_lam, mesh_mode=cfg.mesh_mode,
        quad_order=cfg.quad_order, gl_order=cfg.po_gl_order,
    )
    pos, norms, weights, n_elems = generate_parabolic_quadrature(
        cfg.F, cfg.D, nr, na, offset_x=cfg.offset_x, offset_y=cfg.offset_y,
        quad_order=cfg.quad_order, mesh_mode=cfg.mesh_mode, gl_order=cfg.po_gl_order,
    )
    E_inc, H_inc = feed.fields(pos, focus, feed_axis)
    elem_label = "极坐标环" if cfg.mesh_mode == 'polar_ring' else f"三角形 ({cfg.quad_order}点)"
    print(f"[曲面采样] 模式={cfg.mesh_mode}, 规模 {nr}×{na} ({n_elems} {elem_label} → {len(weights)} 求积点, "
          f"曲面总面积={weights.sum():.6f} m²)")
    print(f"           入射场 |E_inc|∈[{np.linalg.norm(E_inc,axis=1).min():.3e}, "
          f"{np.linalg.norm(E_inc,axis=1).max():.3e}], "
          f"|H_inc|∈[{np.linalg.norm(H_inc,axis=1).min():.3e}, "
          f"{np.linalg.norm(H_inc,axis=1).max():.3e}]")

    # ---- FPO (+ 可选 PTD) 求解 ----
    t0 = time.perf_counter()
    fpo_data = build_fpo_subdomains(
        pos, norms, weights, H_inc, cfg.k, cfg.D,
        offset_x=cfg.offset_x, offset_y=cfg.offset_y, n_sub=cfg.fpo_n_sub,
    )
    ptd_data = None
    if cfg.enable_ptd:
        ptd_data = prepare_ptd_edge_data(
            cfg.F, cfg.D, cfg.ptd_n_edge, feed, focus, feed_axis,
            offset_x=cfg.offset_x, offset_y=cfg.offset_y, ray_mode=cfg.ptd_ray_mode,
        )
        print(f"[PTD边缘]  离散点数={ptd_data['n_edge']} (受照点={int(ptd_data['illuminated'].sum())}, "
              f"外缘周长={ptd_data['dz_prime'].sum():.6f} m, 射线模式={cfg.ptd_ray_mode})")

    print(f"[FPO分解]  {fpo_data['n_sub_active']} 个非空子域 "
          f"(最大子域半径 {fpo_data['max_radius']/cfg.lam:.2f}λ)")
    print(header)

    n_coarse_used = 0
    results = {}
    for phi in cfg.phi_list:
        phi = float(phi)
        E_fpo, H_fpo, n_coarse_used = compute_fpo_far_field(
            fpo_data, theta_scan, phi,
            oversample=cfg.fpo_oversample, min_nodes=cfg.fpo_min_nodes,
            use_neumaier=cfg.use_neumaier,
        )
        _, e1_fpo, e2_fpo = _summarize_cut(
            "FPO", phi, theta_scan, E_fpo, H_fpo,
            cfg.pol_type, "FPO", cfg.save_cut,
        )
        results[('FPO', phi)] = (E_fpo, e1_fpo, e2_fpo)

        if cfg.enable_ptd and ptd_data is not None:
            E_ptd, H_ptd = compute_ptd_far_field(
                ptd_data, theta_scan, phi, use_neumaier=cfg.use_neumaier,
            )
            E_tot = E_fpo + E_ptd
            H_tot = H_fpo + H_ptd
            _, e1_tot, e2_tot = _summarize_cut(
                "FPO+PTD", phi, theta_scan, E_tot, H_tot,
                cfg.pol_type, "FPO_PTD", cfg.save_cut,
            )
            results[('FPO+PTD', phi)] = (E_tot, e1_tot, e2_tot)

    dt_total = time.perf_counter() - t0
    print(f"[耗时统计] 远场总耗时 {dt_total:.3f} s "
          f"(FPO 每切面仅算 {n_coarse_used}/{len(theta_scan)} 个 Chebyshev 节点)")
    return results


if __name__ == "__main__":
    config = AntennaConfig(
        freq=12e9,
        D=1.0,
        F=0.6,
        offset_x=0.5,
        offset_y=0.0,
        edge_angle_deg=45.0,
        edge_taper_db=-12.0,
        feed_pol_deg=0.0,
        pol_type='ludwig3',
        theta_scan_deg=(-10.0, 10.0, 201),
        phi_list=(0.0, 45.0, 90.0),
        mesh_mode='polar_ring',
        po_gl_order=3,
        quad_order=7,
        po_max_step_lam=0.5,
        fpo_n_sub=8,
        fpo_oversample=2.5,
        enable_ptd=True,
        ptd_n_edge=0,
        ptd_ray_mode='poynting',
        save_cut=True,
        run_self_check=True,
    )
    run_analysis(config)