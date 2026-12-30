"""双级全高斯波束分析法（Full 2-Stage GBMA / FPO-GBMA）模块，面向卡塞格伦双反射面天线。

职责收口：
- 复用 `pogbma.core.surface` 中的 `ParabolicReflector`、`HyperboloidReflector`、`LocalHyperboloidModel`；
- 集中维护 `build_cassegrain_geometry`、`SubreflectorGBMA`、`VirtualFeedGBExpansion`、`DualStageGBMAExpansion`，
  让 `scripts/run_dual_reflector.py` 回归干净的实验配置与运行入口。
"""
from __future__ import annotations
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from pogbma.core.surface import (
    ParabolicReflector,
    HyperboloidReflector,
    LocalSurfaceModel,
    LocalHyperboloidModel,
)
from pogbma.solvers.po.fpo_solver import _chebyshev_barycentric_matrix
from pogbma.solvers.po.fpo_nearfield import (
    _periodic_trig_interp_matrix,
    compute_fpo_near_field_polar,
)
from pogbma.solvers.gbma import gb_farfield as gff
from pogbma.solvers.gbma import gb_single as gs
from pogbma.solvers.gbma.farfield import GBBeamEntry, BatchChouPathakSolver
from pogbma.solvers.gbma.nearfield import BatchChouPathakNearFieldSolver, _eval_envelopes_chunked
from pogbma.solvers.gbma.vector_expand import (
    build_beam_pol_basis,
    fit_local_vector_gb_beams,
    fit_farfield_vector_gb_beams,
    fit_hex_fft_vector_gb_beams,
    apply_hex_fft_curved_defect_correction,
    make_hex_fft_spd_preconditioner,
    _eval_pair_basis,
)


def build_cassegrain_geometry(D_main: float, f_over_D: float,
                              foci_dist_rel: float, sub_eccentricity: float) -> dict:
    """解析计算轴对称卡塞格伦双反射面几何参数。"""
    F = float(f_over_D) * float(D_main)
    two_c = float(foci_dist_rel) * F
    c_hyp = 0.5 * two_c
    e = float(sub_eccentricity)
    if e <= 1.0:
        raise ValueError(f"卡塞格伦双曲面副面要求偏心率 e > 1，当前 e={e}")

    M_mag = (e + 1.0) / (e - 1.0)
    F_eq = M_mag * F
    theta_m = 2.0 * np.arctan(D_main / (4.0 * F))
    theta_s = 2.0 * np.arctan(np.tan(0.5 * theta_m) / M_mag)

    z_F1 = F
    z_F2 = F - two_c
    z0_hyp = 0.5 * (z_F1 + z_F2)
    a_h = c_hyp / e
    b_h = np.sqrt(c_hyp ** 2 - a_h ** 2)

    tan_m, tan_s = np.tan(theta_m), np.tan(theta_s)
    z_sub_rim = (z_F1 * tan_m + z_F2 * tan_s) / (tan_m + tan_s)
    rho_sub_max = (z_sub_rim - z_F2) * tan_s
    D_sub = 2.0 * rho_sub_max

    return {
        "F_main": F,
        "D_main": float(D_main),
        "two_c": two_c,
        "e_sub": e,
        "a_h": a_h,
        "b_h": b_h,
        "z0_hyp": z0_hyp,
        "z_F1": z_F1,
        "z_F2": z_F2,
        "z_sub_vertex": z0_hyp + a_h,
        "z_sub_rim": z_sub_rim,
        "rho_sub_max": rho_sub_max,
        "D_sub": D_sub,
        "M_mag": M_mag,
        "F_eq": F_eq,
        "theta_m_deg": float(np.rad2deg(theta_m)),
        "theta_s_deg": float(np.rad2deg(theta_s)),
    }


def subreflector_geometric_bandwidth_deg(geom: dict, n_radial: int = 65) -> float:
    """精确计算副面散射场剥离虚焦点球面相位后在弯曲主面上的几何空间带宽上限 θ_geo,max（度）。

    依据（零经验常数）：
        Φ(r; r') = -k (|r - r'| - |r - W|)
        k_⊥(r; r') / k = (u'_xy - u_{W,xy}) + (u'_z - u_{W,z}) ∇_xy z(x, y)
    沿主面子午线 r ∈ [0, a_main] 对副面边缘极值点 r' = (±r_sub, 0, z_sub_rim) 与顶点
    精确求最大横向空间频率 sin(θ_geo,max) = max |k_⊥| / k。
    """
    df = float(geom["F_main"])
    a_main = 0.5 * float(geom["D_main"])
    r_sub = 0.5 * float(geom["D_sub"])
    z_sr = float(geom["z_sub_rim"])
    z_sv = float(geom["z_sub_vertex"])

    rs = np.linspace(0.0, a_main, max(17, int(n_radial)))
    zs = (rs * rs) / (4.0 * df)
    dz_dr = rs / (2.0 * df)
    dW = np.hypot(rs, zs - df)
    proj_W = (rs + (zs - df) * dz_dr) / np.maximum(dW, 1e-15)

    sin_max = 0.0
    for x_s, z_s in ((-r_sub, z_sr), (r_sub, z_sr), (0.0, z_sv)):
        dx = rs - x_s
        dz = zs - z_s
        d = np.hypot(dx, dz)
        proj = (dx + dz * dz_dr) / np.maximum(d, 1e-15)
        sin_max = max(sin_max, float(np.max(np.abs(proj - proj_W))))
    return float(np.rad2deg(np.arcsin(min(sin_max, 0.95))))


def subreflector_spatial_bandwidth_deg(
    geom: dict,
    spacing_ratio: float = 0.80,
    alias_tol_db: float = -35.0,
) -> float:
    """按精确弯曲面几何带宽 + 泊松求和寄生混叠闭式上限计算主面展开 1D 采样截止角 θ_nyq,req（度）。

    零经验常数闭式推导：
      设六边形晶格间距 dx = λ/(2 sin θ_nyq)、重叠比 α = dx/w、最短倒格矢 |G| = 4π/(√3 dx)。
      在入射场真实物理带宽边缘 K_A = k sin(θ_geo,max) 处，相邻高斯谱引起的传递函数跌落与
      混叠寄生边带幅值比为：
          ε_edge = exp(-(4π²/(3α²)) (1 - √3 (dx/λ) sin θ_geo,max)) <= ε_tol
      反解 dx/λ 上限并代入 dx = λ/(2 sin θ_nyq) 得：
          sin θ_nyq,req = (√3 / 2) * sin(θ_geo,max) / (1 - (3α² / (4π²)) ln(1/ε_tol))
    """
    th_geo = subreflector_geometric_bandwidth_deg(geom)
    sin_geo = float(np.sin(np.deg2rad(th_geo)))
    alpha = float(spacing_ratio)
    ln_inv_tol = max(-float(alias_tol_db), 1.0) * float(np.log(10.0)) / 20.0
    denom = 1.0 - (3.0 * alpha * alpha / (4.0 * np.pi * np.pi)) * ln_inv_tol
    if denom <= 0.15:
        raise ValueError(
            f"重叠比 spacing_ratio={alpha} 与混叠容差 alias_tol_db={alias_tol_db} 不可行 (denom={denom:.3f})"
        )
    sin_nyq = (np.sqrt(3.0) / 2.0) * sin_geo / denom
    return float(np.rad2deg(np.arcsin(min(sin_nyq, 0.95))))


def compute_aperture_dof_metrics(
    a_main: float,
    lam: float,
    theta_bw_deg: float,
    n_beams_used: int,
    theta_cone_deg: float = 25.0,
    r_sub: float | None = None,
    alpha_sub_deg: float | None = None,
    eta_redundancy: float = 1.23,
) -> dict:
    """计算主面 Landau-Pollak 电磁自由度下界、光学扩展量与相对平面 4D Gabor 的压缩比。

    理论依据：
    - Bucci & Franceschetti (IEEE TAP 1989) & Martini & Maci (PIER 2015, §2 & §6)：
      * 主面口径空间-带宽积（独立双极化波束节点下界）：P_DoF = π² (a / λ)² sin²(θ_bw)
      * 平面 4D Gabor（不剥离球面波载波）原始下界：P_DoF,flat = π² (a / λ)² sin²(θ_cone)
      * 副面最小球限角锥 CSP 界（含 -20 dB 保护余角 δ ≈ 1.5√(2/(kb))）：
        P_DoF^Ω' = (k r_sub η)² [1 - cos(α + δ)] / 2
    """
    a_lam = float(a_main) / max(float(lam), 1e-30)
    sin_bw = float(np.sin(np.deg2rad(max(float(theta_bw_deg), 1e-3))))
    sin_cone = float(np.sin(np.deg2rad(max(float(theta_cone_deg), 1e-3))))
    p_dof_main = float((np.pi ** 2) * (a_lam ** 2) * (sin_bw ** 2))
    p_dof_flat = float((np.pi ** 2) * (a_lam ** 2) * (sin_cone ** 2))
    res = {
        "p_dof_main": p_dof_main,
        "n_dof_dual_pol": 2.0 * p_dof_main,
        "n_beams_used": int(n_beams_used),
        "redundancy_vs_dof": float(n_beams_used) / max(p_dof_main, 1.0),
        "p_dof_flat_4d": p_dof_flat,
        "dof_compression_vs_flat": p_dof_flat / max(p_dof_main, 1.0),
        "theta_bw_deg": float(theta_bw_deg),
    }
    if r_sub is not None and alpha_sub_deg is not None and float(r_sub) > 0.0:
        kr_sub = 2.0 * np.pi * float(r_sub) / max(float(lam), 1e-30)
        delta_rad = 1.5 * float(np.sqrt(2.0 / max(kr_sub, 1e-12)))
        alpha_tot = min(np.deg2rad(float(alpha_sub_deg)) + delta_rad, np.pi)
        p_sub_cone = ((kr_sub * float(eta_redundancy)) ** 2) * 0.5 * (1.0 - float(np.cos(alpha_tot)))
        res["p_dof_sub_cone"] = float(p_sub_cone)
        res["delta_guard_deg"] = float(np.rad2deg(delta_rad))
    return res


def estimate_envelope_bandwidth_from_grid(
    F_grid: np.ndarray,
    a_main: float,
    lam: float,
    threshold_db: float = -55.0,
    theta_min_deg: float = 1.5,
    theta_max_deg: float | None = None,
) -> dict:
    """对口径圆盘内去球面载波慢变包络的 2D 网格 (N, N, 3) 做径向 Blackman-Harris 2D-FFT 频谱诊断。

    采用旋转对称 4 项 Blackman-Harris 径向窗（r <= a_main，旁瓣 -92 dB，无矩形十字衍射伪影），
    自动找出归一功率谱跌破 `threshold_db`（默认 -55 dB）时的有效空间带宽角 θ_eff,BW（度）。
    """
    F_arr = np.asarray(F_grid, dtype=np.complex128)
    if F_arr.ndim != 3 or F_arr.shape[0] != F_arr.shape[1]:
        raise ValueError(f"F_grid 形状应为 (N, N, C)，当前为 {F_arr.shape}")
    N = int(F_arr.shape[0])
    a_m = float(a_main)
    lam_f = float(lam)
    coords = np.linspace(-a_m, a_m, N, endpoint=False) + (a_m / N)
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    t_rad = np.hypot(X, Y) / max(a_m, 1e-30)
    in_disk = t_rad <= 1.0
    t_c = np.where(in_disk, t_rad, 1.0)
    win = np.where(
        in_disk,
        0.35875 + 0.48829 * np.cos(np.pi * t_c) + 0.14128 * np.cos(2.0 * np.pi * t_c) + 0.01168 * np.cos(3.0 * np.pi * t_c),
        0.0,
    )
    Fw = F_arr * win[:, :, None]
    spec = np.fft.fftshift(np.fft.fft2(Fw, axes=(0, 1)), axes=(0, 1))
    pwr = np.sum(spec.real * spec.real + spec.imag * spec.imag, axis=-1)
    pwr_max = max(float(np.max(pwr)), 1e-30)
    pwr_db = 10.0 * np.log10(np.maximum(pwr / pwr_max, 1e-30))

    ds = (2.0 * a_m) / float(N)
    freqs = np.fft.fftshift(np.fft.fftfreq(N, d=ds))
    U, V = np.meshgrid(freqs * lam_f, freqs * lam_f, indexing="ij")
    sin_th = np.hypot(U, V)
    sin_nyq_axis = float(lam_f / (2.0 * ds))

    valid_k = sin_th <= min(sin_nyq_axis, 0.98)
    if theta_max_deg is not None and float(theta_max_deg) > 0.0:
        valid_k = valid_k & (sin_th <= float(np.sin(np.deg2rad(min(float(theta_max_deg), 85.0)))))
    above = valid_k & (pwr_db >= float(threshold_db))
    if np.any(above):
        sin_eff = float(np.max(sin_th[above]))
        th_raw = float(np.rad2deg(np.arcsin(min(sin_eff, 0.95))))
    else:
        th_raw = float(theta_min_deg)

    th_eff = max(th_raw, float(theta_min_deg))
    if theta_max_deg is not None and float(theta_max_deg) > 0.0:
        th_eff = min(th_eff, float(theta_max_deg))

    return {
        "theta_eff_bw_deg": float(th_eff),
        "theta_raw_deg": float(th_raw),
        "threshold_db": float(threshold_db),
        "n_grid": N,
        "theta_nyq_grid_deg": float(np.rad2deg(np.arcsin(min(sin_nyq_axis, 0.999)))),
    }


def estimate_envelope_bandwidth_deg(
    F_polar: np.ndarray,
    a_eval: float,
    a_main: float,
    lam: float,
    threshold_db: float = -55.0,
    n_grid: int | None = None,
    theta_min_deg: float = 1.5,
    theta_max_deg: float | None = None,
) -> dict:
    """直接复用极坐标粗包络 F_polar (k_rho, k_phi, 3) 毫秒级估计主面去载波有效空间带宽角 θ_eff,BW（度）。

    零额外 Stage 1 副面求值：要求 F_polar 定义在 `_chebyshev_barycentric_matrix(..., 0.0, a_eval, k_rho)`
    对应的第一类切比雪夫径向节点上，插值至圆盘内 2D 网格并做旋转对称 Blackman-Harris 2D-FFT。
    """
    t0 = time.perf_counter()
    F_p = np.asarray(F_polar, dtype=np.complex128)
    k_rho, k_phi, n_comp = F_p.shape
    a_ev = float(a_eval)
    a_m = float(a_main)
    lam_f = float(lam)

    if n_grid is None:
        cap_deg = 7.0 if (theta_max_deg is None or float(theta_max_deg) <= 0.0) else min(max(float(theta_max_deg), 5.5), 7.2)
        sin_cap = float(np.sin(np.deg2rad(cap_deg)))
        n_req = int(np.ceil(4.0 * (a_m / max(lam_f, 1e-30)) * sin_cap))
        n_pow2 = 64
        while n_pow2 < n_req and n_pow2 < 512:
            n_pow2 *= 2
        N = max(128, n_pow2)
    else:
        N = int(n_grid)

    coords = np.linspace(-a_m, a_m, N, endpoint=False) + (a_m / N)
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    R_g = np.hypot(X, Y)
    in_disk = R_g <= (a_m + 1e-12)
    r_in = np.minimum(R_g[in_disk], a_ev)
    phi_in = np.mod(np.arctan2(Y[in_disk], X[in_disk]), 2.0 * np.pi)

    _, W_rho = _chebyshev_barycentric_matrix(r_in, 0.0, a_ev, k_rho)
    _, W_phi = _periodic_trig_interp_matrix(phi_in, k_phi)
    tmp = (W_rho @ F_p.reshape(k_rho, -1)).reshape(r_in.size, k_phi, n_comp)
    F_in = np.einsum("np,npc->nc", W_phi, tmp)

    F_grid = np.zeros((N, N, n_comp), dtype=np.complex128)
    F_grid[in_disk] = F_in
    diag = estimate_envelope_bandwidth_from_grid(
        F_grid, a_m, lam_f,
        threshold_db=threshold_db,
        theta_min_deg=theta_min_deg,
        theta_max_deg=theta_max_deg,
    )
    diag["diag_time_ms"] = (time.perf_counter() - t0) * 1e3
    return diag


def _hex_disk_points(radius: float, dx: float) -> np.ndarray:
    """在圆盘 rho <= radius 上生成均匀六边形晶格点 (N, 2)，相邻间距严格等于 dx。"""
    dy = dx * np.sqrt(3.0) * 0.5
    ny = int(np.ceil(radius / dy)) + 1
    nx = int(np.ceil(radius / dx)) + 2
    pts = []
    r2_lim = (radius + 1e-12) ** 2
    for j in range(-ny, ny + 1):
        y = j * dy
        x_shift = 0.5 * dx if (j & 1) else 0.0
        xs = np.arange(-nx, nx + 1, dtype=float) * dx + x_shift
        r2 = xs * xs + y * y
        m = r2 <= r2_lim
        if np.any(m):
            pts.append(np.column_stack([xs[m], np.full(int(np.sum(m)), y)]))
    return np.vstack(pts) if pts else np.zeros((1, 2), dtype=float)


class SubreflectorGBMA:
    """第一级：馈源 -> 凸双曲面副面近场 GBMA（局域窄光斑 + 匹配球面波前曲率，默认双极化矢量展开）。"""

    def __init__(self, feed, hyp_refl: HyperboloidReflector,
                 w_spot_lam: float = 0.0,
                 spacing_ratio: float = 0.90,
                 cone_margin: float = 1.15,
                 reg: float = 1e-8,
                 dual_pol: bool = True,
                 match_mode: str = "H",
                 feed_pos: np.ndarray | None = None,
                 feed_axis: np.ndarray | None = None,
                 higher_order: bool = False,
                 ho_beam_model: str = "paraxial",
                 test_margin: float | None = None,
                 add_rim_test: bool | None = None):
        self.feed = feed
        self.k = float(feed.k)
        self.lam = float(feed.lam)
        self.refl = hyp_refl
        self.dual_pol = bool(dual_pol)
        self.match_mode = str(match_mode)
        self.higher_order = bool(higher_order)
        self.ho_beam_model = str(ho_beam_model)
        self.W = hyp_refl.focus() if feed_pos is None else np.asarray(feed_pos, dtype=float)
        zf_hat = (
            np.array([0.0, 0.0, 1.0], dtype=float)
            if feed_axis is None
            else np.asarray(feed_axis, dtype=float) / np.linalg.norm(feed_axis)
        )

        if float(w_spot_lam) <= 0.0:
            # 平衡副面高阶曲率偏差与旁轴衍射偏差的最优光斑半径（兼容凸双曲面、凹椭球面与任意光滑副面）：
            # 启用半平面高阶近场修正 (HP-HO-NF) 后四阶曲率误差已解析消除，可用略宽光斑减少波束数并提升拟合精度
            if hasattr(hyp_refl, "b_h") and hasattr(hyp_refl, "a_h"):
                R_sub = float((hyp_refl.b_h ** 2) / max(hyp_refl.a_h, 1e-12))
            elif hasattr(hyp_refl, "b_e") and hasattr(hyp_refl, "a_e"):
                R_sub = float((hyp_refl.b_e ** 2) / max(hyp_refl.a_e, 1e-12))
            else:
                lm_c = hyp_refl.local_model(hyp_refl.center())
                k_eff = max(abs(lm_c.kappa1), abs(lm_c.kappa2), 1e-6)
                R_sub = float(1.0 / k_eff)
            if self.higher_order:
                w_opt_lam = float(np.clip(0.74 * ((R_sub / self.lam) ** 0.375), 3.2, 5.5))
            else:
                w_opt_lam = float(np.clip(0.65 * ((R_sub / self.lam) ** 0.375), 3.0, 5.0))
            self.w_spot = float(min(w_opt_lam * self.lam, hyp_refl.D / 8.0))
        else:
            self.w_spot = float(min(float(w_spot_lam) * self.lam, hyp_refl.D / 8.0))
        df = float(np.linalg.norm(hyp_refl.center() - self.W))
        theta_rim = float(hyp_refl.theta_extent(self.W, zf_hat))
        theta_max = float(theta_rim * cone_margin)
        # 高阶 HP-HO-NF 模式下解耦外延支撑光环 (cone_margin) 与物理曲面测试域 (test_margin<=1.02) 并追加贴边环；
        # 零阶 CP97-NF 模式下保持测试域覆盖光环以约束外缘光环波束幅值、避免放大零阶四次曲率误差
        if test_margin is None:
            tm_eff = min(1.02, float(cone_margin)) if self.higher_order else float(cone_margin)
        else:
            tm_eff = float(test_margin)
        use_rim_test = self.higher_order if add_rim_test is None else bool(add_rim_test)
        theta_test_max = float(theta_rim * tm_eff)
        dtheta = float((self.w_spot * spacing_ratio) / df)
        self.dtheta_deg = float(np.rad2deg(dtheta))

        dirs_glob = gff.rotate_to_global(gff.hex_directions_chou2001(theta_max, dtheta), zf_hat)
        test_dirs = gff.rotate_to_global(gff.hex_directions_chou2001(theta_test_max, dtheta / 2.0), zf_hat)

        pts_test_all, _, valid_t = hyp_refl.hit_rays_batch(self.W, test_dirs, allow_negative=False)
        pts_test = pts_test_all[valid_t]
        test_dirs = test_dirs[valid_t]
        if use_rim_test:
            ax_s = float(getattr(hyp_refl, "ax", hyp_refl.a))
            ay_s = float(getattr(hyp_refl, "ay", hyp_refl.a))
            n_rim = max(36, int(np.ceil(2.0 * np.pi * max(ax_s, ay_s) / max(0.5 * self.w_spot * spacing_ratio, 1e-6))))
            ang_r = np.linspace(0.0, 2.0 * np.pi, n_rim, endpoint=False)
            xr = hyp_refl.ox + (0.998 * ax_s) * np.cos(ang_r)
            yr = hyp_refl.oy + (0.998 * ay_s) * np.sin(ang_r)
            pts_rim, _, _ = hyp_refl.surface_frame_global(xr, yr)
            pts_test = np.vstack([pts_test, pts_rim])
            d_rim = pts_rim - self.W[None, :]
            d_rim /= np.maximum(np.linalg.norm(d_rim, axis=-1, keepdims=True), 1e-30)
            test_dirs = np.vstack([test_dirs, d_rim])

        _, H_test_vec = feed.fields(pts_test, self.W, zf_hat)

        O_all, _, valid_b = hyp_refl.hit_rays_batch(self.W, dirs_glob, allow_negative=False)
        O_arr = O_all[valid_b]
        d_raw = dirs_glob[valid_b]
        M_b = len(O_arr)
        d_m_arr = np.linalg.norm(O_arr - self.W[None, :], axis=1)
        Q0_arr = (1.0 / d_m_arr) - 1j * (2.0 / (self.k * self.w_spot * self.w_spot))
        invQ_arr = 1.0 / Q0_arr
        L_arr = np.real(invQ_arr)
        b_arr = np.imag(invQ_arr)
        _, eh_ref_arr, _ = gff.feed_far_polarization(feed, d_raw, zf_hat)
        e1_arr, e2_arr, d_arr = build_beam_pol_basis(d_raw, eh_ref_arr)

        if self.dual_pol:
            pts_loc = hyp_refl.frame.point_to_local(pts_test)
            _, nrm_test, _ = hyp_refl.surface_frame_global(pts_loc[:, 0], pts_loc[:, 1])
            c_x, c_y, stats = fit_local_vector_gb_beams(
                O_arr, d_arr, e1_arr, e2_arr, L_arr, b_arr, self.k,
                pts_test, H_test_vec, normals_test=nrm_test,
                match_mode=self.match_mode, sparse=False, reg=reg,
                compute_h_err=(self.match_mode.strip().upper() != "J"),
            )
            self.lsq_rel_err = stats["lsq_rel_err"]
            self.h_rel_err = stats["h_rel_err"] if stats["h_rel_err"] is not None else stats["lsq_rel_err"]
            self.j_rel_err = stats["j_rel_err"]
            self.cx_power_ratio_db = stats["cx_power_ratio_db"]
        else:
            _, e_h_test, _ = gff.feed_far_polarization(feed, test_dirs, zf_hat)
            H_target = np.sum(H_test_vec * e_h_test, axis=-1)
            rows_s = np.repeat(np.arange(len(pts_test), dtype=np.int32), M_b)
            cols_s = np.tile(np.arange(M_b, dtype=np.int32), len(pts_test))
            g1_s, _ = _eval_pair_basis(
                pts_test, O_arr, d_arr, e1_arr, e2_arr, L_arr, b_arr, self.k, rows_s, cols_s, True
            )
            Psi = np.sum(g1_s.reshape(len(pts_test), M_b, 3) * e_h_test[:, None, :], axis=-1)

            G = Psi.conj().T @ Psi
            rhs = Psi.conj().T @ H_target
            if reg > 0.0:
                G.flat[:: M_b + 1] += reg * max(float(np.mean(np.real(np.diag(G)))), 1e-30)
                c_x = np.linalg.solve(G, rhs)
            else:
                c_x, *_ = np.linalg.lstsq(Psi, H_target, rcond=None)
            c_y = np.zeros(M_b, dtype=np.complex128)
            self.lsq_rel_err = float(
                np.linalg.norm(Psi @ c_x - H_target) / max(np.linalg.norm(H_target), 1e-30)
            )
            self.h_rel_err = self.lsq_rel_err
            self.j_rel_err = None
            self.cx_power_ratio_db = -400.0

        self.O_k = O_arr
        self.dirs_k = d_arr
        self.e1_k = e1_arr
        self.e2_k = e2_arr
        self.L_eff = L_arr
        self.b_eff = b_arr
        self.beams = [None] * M_b
        self.coeffs_x = c_x
        self.coeffs_y = c_y
        self.batch_solver = BatchChouPathakSolver.from_general_surface_arrays(
            hyp_refl, O_arr, d_arr, e1_arr, L_arr, b_arr, c_x, self.k,
            H0_y_arr=c_y if self.dual_pol else None,
        )
        if self.higher_order:
            self.batch_solver.enable_higher_order(
                surface=hyp_refl,
                beam_model=self.ho_beam_model,
                include_amp_lap=True,
            )
        self.nf_solver = BatchChouPathakNearFieldSolver(self.batch_solver)
        self.last_symmetry_reduction: tuple[int, int] = (0, 0)

    def _detect_polar_mirror_folding(
        self,
        phi_f: np.ndarray,
        r_min: float,
        r_max: float,
        z_func,
        ox: float,
        oy: float,
        return_E: bool,
        return_H: bool,
        skip_interior_edge: bool,
        include_nf_term: bool,
        tol: float = 1e-4,
    ):
        """黑盒自检精确 xz / yz 镜面对称性并将方位角数组 phi_f 折叠至唯一代表集合（零经验假设、零误判）。

        三层护栏：
        1. 几何前提：偏置与目标曲面 z_func 在测试点上严格满足 y->-y (xz) 或 x->-x (yz) 对称；
        2. 副面波束云对称：检查 O_k 反射后与自身点云吻合（< 0.1 ms，不对称构型立即退出）；
        3. 电磁场奇偶性实测探针：在非对称特征角 (r_p, 0.618 rad) 用 2~3 点直接实测物理 E/H 奇偶矢量，
           相对误差严格 < tol (-80 dB) 方启用折叠（实测轴对称达 -170 dB、偏馈达 -106 dB）。
        """
        kp = int(phi_f.size)
        if kp < 4 or r_max <= 1e-6:
            return None
        two_pi = 2.0 * np.pi
        phi_mod = np.mod(phi_f, two_pi)

        def _has_mirror_pairs(target_fn) -> bool:
            for a in phi_mod:
                b = float(np.mod(target_fn(a), two_pi))
                d = np.minimum(np.abs(phi_mod - b), two_pi - np.abs(phi_mod - b))
                if float(np.min(d)) < 1e-9 and abs(a - b) > 1e-9 and abs(abs(a - b) - two_pi) > 1e-9:
                    return True
            return False

        # 第 1 层：目标曲面几何对称性
        r_chk = np.array([0.25 * r_max + 0.75 * r_min, 0.60 * r_max + 0.40 * r_min, 0.92 * r_max + 0.08 * r_min])
        p_chk = np.array([0.37, 0.91, 1.33])
        x_c = ox + r_chk * np.cos(p_chk)
        y_c = oy + r_chk * np.sin(p_chk)
        z_0 = np.asarray(z_func(x_c, y_c), dtype=float)
        z_scale = max(float(np.max(np.abs(z_0))), 1.0)

        can_xz = (abs(oy) < 1e-10) and _has_mirror_pairs(lambda a: -a)
        if can_xz:
            z_my = np.asarray(z_func(x_c, -y_c), dtype=float)
            if float(np.max(np.abs(z_my - z_0))) > 1e-9 * z_scale:
                can_xz = False

        can_yz = (abs(ox) < 1e-10) and _has_mirror_pairs(lambda a: np.pi - a)
        if can_yz:
            z_mx = np.asarray(z_func(-x_c, y_c), dtype=float)
            if float(np.max(np.abs(z_mx - z_0))) > 1e-9 * z_scale:
                can_yz = False

        if not (can_xz or can_yz):
            return None

        # 第 2 层：副面波束云几何镜像不变性（精确直接差，零浮点抵消，< 0.1 ms）
        O_sub = self.nf_solver.bs.O
        o_scale = max(float(np.max(np.abs(O_sub))), 1.0)
        if can_xz:
            O_my = O_sub.copy()
            O_my[:, 1] = -O_my[:, 1]
            diff = O_sub[:, None, :] - O_my[None, :, :]
            d_min = np.min(diff[..., 0] ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2, axis=1)
            if float(np.sqrt(max(float(np.max(d_min)), 0.0))) > 1e-7 * o_scale:
                can_xz = False
        if can_yz:
            O_mx = O_sub.copy()
            O_mx[:, 0] = -O_mx[:, 0]
            diff = O_sub[:, None, :] - O_mx[None, :, :]
            d_min = np.min(diff[..., 0] ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2, axis=1)
            if float(np.sqrt(max(float(np.max(d_min)), 0.0))) > 1e-7 * o_scale:
                can_yz = False

        if not (can_xz or can_yz):
            return None

        # 第 3 层：2~3 点电磁场奇偶性实测校验（非晶格特征角 phi_p = 0.618 rad）
        r_p = 0.70 * r_max + 0.30 * r_min
        phi_p = 0.6180339887
        probe_angles = [phi_p]
        idx_xz = -1
        idx_yz = -1
        if can_xz:
            idx_xz = len(probe_angles)
            probe_angles.append(-phi_p)
        if can_yz:
            idx_yz = len(probe_angles)
            probe_angles.append(np.pi - phi_p)
        pa = np.asarray(probe_angles, dtype=float)
        xp = ox + r_p * np.cos(pa)
        yp = oy + r_p * np.sin(pa)
        obs_p = np.column_stack([xp, yp, np.asarray(z_func(xp, yp), dtype=float)])
        E_p, H_p = self.scattered_near_field(
            obs_p, return_E=return_E, return_H=return_H,
            skip_interior_edge=skip_interior_edge, include_nf_term=include_nf_term,
        )

        def _match_parity(idx_m: int, candidates):
            for sE, sH in candidates:
                ok = True
                if return_H:
                    nH = max(float(np.linalg.norm(H_p[0])), 1e-30)
                    if float(np.linalg.norm(H_p[idx_m] - sH * H_p[0])) / nH > tol:
                        ok = False
                if ok and return_E:
                    nE = max(float(np.linalg.norm(E_p[0])), 1e-30)
                    if float(np.linalg.norm(E_p[idx_m] - sE * E_p[0])) / nE > tol:
                        ok = False
                if ok:
                    return sE, sH
            return None

        xz_par = None
        if can_xz:
            xz_par = _match_parity(
                idx_xz,
                [
                    (np.array([1.0, -1.0, 1.0]), np.array([-1.0, 1.0, -1.0])),
                    (np.array([-1.0, 1.0, -1.0]), np.array([1.0, -1.0, 1.0])),
                ],
            )
        yz_par = None
        if can_yz:
            yz_par = _match_parity(
                idx_yz,
                [
                    (np.array([1.0, -1.0, -1.0]), np.array([-1.0, 1.0, 1.0])),
                    (np.array([-1.0, 1.0, 1.0]), np.array([1.0, -1.0, -1.0])),
                ],
            )

        if xz_par is None and yz_par is None:
            return None

        # 构建镜像群操作列表 (phi_map_fn, sE, sH)
        ones = np.ones(3, dtype=float)
        ops = []
        if xz_par is not None:
            ops.append((lambda a: -a, xz_par[0], xz_par[1]))
        if yz_par is not None:
            ops.append((lambda a: np.pi - a, yz_par[0], yz_par[1]))
        if xz_par is not None and yz_par is not None:
            ops.append((lambda a: a + np.pi, xz_par[0] * yz_par[0], xz_par[1] * yz_par[1]))

        # 将 phi_mod 折叠为代表元索引 rep_idx 与奇偶符号 (sE_map, sH_map)
        rep_phis: list[float] = []
        rep_idx = np.empty(kp, dtype=np.intp)
        sE_map = np.ones((kp, 3), dtype=float)
        sH_map = np.ones((kp, 3), dtype=float)
        for j, ang in enumerate(phi_mod):
            found = False
            for r_i, r_ang in enumerate(rep_phis):
                d0 = min(abs(ang - r_ang), two_pi - abs(ang - r_ang))
                if d0 < 1e-9:
                    rep_idx[j] = r_i
                    sE_map[j] = ones
                    sH_map[j] = ones
                    found = True
                    break
                for fn, sE_op, sH_op in ops:
                    cand = float(np.mod(fn(r_ang), two_pi))
                    dc = min(abs(ang - cand), two_pi - abs(ang - cand))
                    if dc < 1e-9:
                        rep_idx[j] = r_i
                        sE_map[j] = sE_op
                        sH_map[j] = sH_op
                        found = True
                        break
                if found:
                    break
            if not found:
                rep_idx[j] = len(rep_phis)
                rep_phis.append(float(phi_f[j]))
                sE_map[j] = ones
                sH_map[j] = ones

        if len(rep_phis) >= kp:
            return None
        return np.asarray(rep_phis, dtype=float), rep_idx, sE_map, sH_map

    def scattered_near_field(self, obs_points: np.ndarray,
                             chunk_size: int = 256,
                             return_E: bool = False, return_H: bool = True,
                             skip_interior_edge: bool = True,
                             include_nf_term: bool = False):
        """计算副面在观察点 obs_points (N, 3) 处的近场散射 (E_scat, H_scat)。"""
        obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
        N = obs.shape[0]
        E_out = np.zeros((N, 3), dtype=np.complex128) if return_E else None
        H_out = np.zeros((N, 3), dtype=np.complex128) if return_H else None

        for i0 in range(0, N, chunk_size):
            i1 = min(i0 + chunk_size, N)
            P_E, P_H, r_dist = self.nf_solver.evaluate_envelopes(
                obs[i0:i1], return_E=return_E, return_H=return_H,
                skip_interior_edge=skip_interior_edge,
                include_nf_term=include_nf_term,
            )
            phase = np.exp(-1j * self.k * r_dist)
            if return_E:
                E_out[i0:i1] = np.einsum("mn,mni->ni", phase, P_E)
            if return_H:
                H_out[i0:i1] = np.einsum("mn,mni->ni", phase, P_H)
        return E_out, H_out

    def scattered_near_field_polar(
        self,
        rho_grid: np.ndarray,
        phi_grid: np.ndarray,
        z_func,
        return_E: bool = False,
        return_H: bool = True,
        skip_interior_edge: bool = True,
        include_nf_term: bool = False,
        k_rho_beam: int = 0,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        auto_symmetry: bool = True,
    ):
        """单束径向相位剥离近场 FPO-GBMA：将副面近场加速 3–10× 重建到目标极坐标 (rho_grid × phi_grid) 曲面网格。

        原理：
        1. 整面副面总场在主面径向具有全副面口径带宽（如 129 节点），但单束副面高斯波束剥离自身
           exp(-j k r_m) 后的慢变包络仅具有单束光斑带宽（w_spot ≈ 3.5λ，约 24–26 节点），只需在极少径向粗节点
           求值 Chou-Pathak 边缘绕射，再经 BLAS 重心插值叠加精确相位即可无损重建（< -65 dB）；
        2. 启用 `auto_symmetry=True` 时，经几何+波束云+2~3点电磁场奇偶性三层黑盒实测自检，自动将
           轴对称（8→3 切面，-170 dB 精确）与偏馈对称面（32→17 切面，-106 dB 精确）折叠提速 2~3.9×，
           任意非对称 3D 构型则零风险自动回退全量求值。
        """
        ox, oy = float(offset_x), float(offset_y)
        rho_f = np.asarray(rho_grid, dtype=float)
        phi_f = np.asarray(phi_grid, dtype=float)
        kr, kp = rho_f.size, phi_f.size
        r_min, r_max = float(np.min(rho_f)), float(np.max(rho_f))

        sym_info = None
        if auto_symmetry and kp >= 4:
            sym_info = self._detect_polar_mirror_folding(
                phi_f, r_min, r_max, z_func, ox, oy,
                return_E=return_E, return_H=return_H,
                skip_interior_edge=skip_interior_edge,
                include_nf_term=include_nf_term,
            )

        if sym_info is not None:
            phi_eval, rep_idx, sE_map, sH_map = sym_info
            kp_e = int(phi_eval.size)
        else:
            phi_eval = phi_f
            rep_idx = sE_map = sH_map = None
            kp_e = kp
        self.last_symmetry_reduction = (kp_e, kp)

        Rf, Pf = np.meshgrid(rho_f, phi_eval, indexing="ij")
        Xf, Yf = ox + Rf * np.cos(Pf), oy + Rf * np.sin(Pf)
        Zf = z_func(Xf, Yf)
        obs_eval = np.stack([Xf.ravel(), Yf.ravel(), Zf.ravel()], axis=-1)

        O_sub = self.nf_solver.bs.O
        M_sub = O_sub.shape[0]
        if int(k_rho_beam) <= 0:
            r_mid = 0.5 * (r_min + r_max)
            p_mid = np.array([ox + r_mid, oy, float(z_func(ox + r_mid, oy))], dtype=float)
            dist_typ = max(float(np.mean(np.linalg.norm(p_mid[None, :] - O_sub, axis=1))), self.w_spot)
            w_eff = float(np.max(self.nf_solver.bs.w_beam)) if M_sub > 0 else self.w_spot
            n_nyq_b = (self.k * (1.35 * w_eff) / np.pi) * min(2.0, (r_max - r_min) / dist_typ)
            kb = max(20, int(np.ceil(1.8 * n_nyq_b)) + 10)
        else:
            kb = int(k_rho_beam)

        if kb >= kr or (r_max - r_min) <= 1e-12:
            E_ev, H_ev = self.scattered_near_field(
                obs_eval, return_E=return_E, return_H=return_H,
                skip_interior_edge=skip_interior_edge,
                include_nf_term=include_nf_term,
            )
            kb_ret = kr
        else:
            rho_b, W_rb = _chebyshev_barycentric_matrix(rho_f, r_min, r_max, kb)
            Rb, Pb = np.meshgrid(rho_b, phi_eval, indexing="ij")
            Xb, Yb = ox + Rb * np.cos(Pb), oy + Rb * np.sin(Pb)
            Zb = z_func(Xb, Yb)
            obs_b = np.stack([Xb.ravel(), Yb.ravel(), Zb.ravel()], axis=-1)

            P_E_b, P_H_b, _ = _eval_envelopes_chunked(
                self.nf_solver, obs_b, return_E=return_E, return_H=return_H,
                skip_interior_edge=skip_interior_edge,
                include_nf_term=include_nf_term,
            )

            N_ev = kr * kp_e
            m_chunk = max(32, int(200_000 // max(N_ev, 1)))
            E_ev = np.zeros((N_ev, 3), dtype=np.complex128) if return_E else None
            H_ev = np.zeros((N_ev, 3), dtype=np.complex128) if return_H else None
            for m0 in range(0, M_sub, m_chunk):
                m1 = min(m0 + m_chunk, M_sub)
                mb = m1 - m0
                d = obs_eval[None, :, :] - O_sub[m0:m1, None, :]
                r_sf = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
                ph = np.exp(-1j * self.k * r_sf)[..., None]
                if return_E:
                    pe_f = np.matmul(
                        W_rb[None, :, :], P_E_b[m0:m1].reshape(mb, kb, kp_e * 3)
                    ).reshape(mb, N_ev, 3)
                    E_ev += np.sum(ph * pe_f, axis=0)
                if return_H:
                    ph_f = np.matmul(
                        W_rb[None, :, :], P_H_b[m0:m1].reshape(mb, kb, kp_e * 3)
                    ).reshape(mb, N_ev, 3)
                    H_ev += np.sum(ph * ph_f, axis=0)
            kb_ret = kb

        if sym_info is None:
            return E_ev, H_ev, kb_ret

        E_out = None
        H_out = None
        if return_E:
            E_3d = E_ev.reshape(kr, kp_e, 3)
            E_out = (E_3d[:, rep_idx, :] * sE_map[None, :, :]).reshape(kr * kp, 3)
        if return_H:
            H_3d = H_ev.reshape(kr, kp_e, 3)
            H_out = (H_3d[:, rep_idx, :] * sH_map[None, :, :]).reshape(kr * kp, 3)
        return E_out, H_out, kb_ret

    def prepare_main_polar_cache(
        self,
        virtual_focus: np.ndarray,
        z_func,
        a_max: float,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        k_rho: int = 0,
        k_phi: int = 0,
        return_E: bool = False,
        return_H: bool = True,
        k_rho_beam: int = 0,
        auto_symmetry: bool = True,
        skip_interior_edge: bool = True,
        include_nf_term: bool = True,
        theta_bw_deg: float = 5.5,
    ) -> dict:
        """构建 100% 兼容 `eval_fpo_near_field_polar` 与 `auto_converge_main_reflector_po` 的副面 GBMA 极坐标近场缓存。

        核心优势：
        - 仅含单一虚焦点载波中心（M_sub=1），自动命中 `eval_fpo_near_field_polar` 中的同心极坐标环 1D-FFT 快路径；
        - 与逐点三角插值 16 位数学等价（零误差增量），但使主面自动收敛网格评估提速 5–10×，
          同时无缝对接 Boag FPO（少切面）与 Axial-Chebyshev 2D-NUFFT（2D 立体图）。
        """
        F1 = np.asarray(virtual_focus, dtype=float).ravel()
        ox, oy = float(offset_x), float(offset_y)
        a_m = float(a_max)

        if int(k_rho) <= 0:
            # 估算副面在主面口径上的真实空间视角带宽
            p_ctr = np.array([ox, oy, float(z_func(ox, oy))], dtype=float)
            sub_ctr = self.hyp_refl.center()
            dist_typ = max(float(np.linalg.norm(p_ctr - sub_ctr)), 0.5 * a_m)
            sin_bw = max(
                0.5 * float(self.hyp_refl.D) / dist_typ,
                float(np.sin(np.deg2rad(max(float(theta_bw_deg), 2.0)))),
            )
            kr_eff = max(64, int(np.ceil(1.35 * 0.5 * self.k * a_m * sin_bw)) + 16)
        else:
            kr_eff = int(k_rho)

        k_phi_auto = int(k_phi) <= 0
        kp_eff = 8 if k_phi_auto else int(k_phi)
        if kp_eff % 2 != 0:
            kp_eff += 1

        rho_c, _ = _chebyshev_barycentric_matrix(np.array([0.0]), 0.0, a_m, kr_eff)
        phi_c = (2.0 * np.pi / kp_eff) * np.arange(kp_eff, dtype=float)
        E_c, H_c, kb_used = self.scattered_near_field_polar(
            rho_c, phi_c, z_func=z_func,
            return_E=return_E, return_H=return_H,
            skip_interior_edge=skip_interior_edge,
            include_nf_term=include_nf_term,
            k_rho_beam=k_rho_beam,
            offset_x=ox, offset_y=oy,
            auto_symmetry=auto_symmetry,
        )

        Rc, Pc = np.meshgrid(rho_c, phi_c, indexing="ij")
        Xc, Yc = ox + Rc * np.cos(Pc), oy + Rc * np.sin(Pc)
        obs_c = np.stack([Xc.ravel(), Yc.ravel(), np.asarray(z_func(Xc, Yc), dtype=float).ravel()], axis=-1)
        r_c = np.linalg.norm(obs_c - F1[None, :], axis=-1)
        pref = -1j * self.k / (4.0 * np.pi)
        inv_sph = (r_c * np.exp(1j * self.k * r_c)) / pref

        E_env = (E_c * inv_sph[:, None]).reshape(1, kr_eff, kp_eff, 3) if (return_E and E_c is not None) else None
        H_env = (H_c * inv_sph[:, None]).reshape(1, kr_eff, kp_eff, 3) if (return_H and H_c is not None) else None

        # 自动方位角谐波护栏：若 8 切面下高频谐波占比超阈值，自动加密至 32 切面（兼容偏馈/非轴对称）
        if k_phi_auto and kp_eff == 8:
            ref_env = H_env if H_env is not None else E_env
            if ref_env is not None:
                F_hat = np.fft.fft(ref_env[0], axis=1)
                e_tot = float(np.sum(np.abs(F_hat) ** 2))
                e_hi = float(np.sum(np.abs(F_hat[:, 3:6, :]) ** 2))
                if np.sqrt(e_hi / max(e_tot, 1e-30)) > 3e-3:
                    return self.prepare_main_polar_cache(
                        virtual_focus=F1, z_func=z_func, a_max=a_m,
                        offset_x=ox, offset_y=oy, k_rho=kr_eff, k_phi=32,
                        return_E=return_E, return_H=return_H,
                        k_rho_beam=k_rho_beam, auto_symmetry=auto_symmetry,
                        skip_interior_edge=skip_interior_edge,
                        include_nf_term=include_nf_term, theta_bw_deg=theta_bw_deg,
                    )

        return {
            "k": float(self.k),
            "a_max": a_m,
            "offset_x": ox,
            "offset_y": oy,
            "k_rho": int(kr_eff),
            "k_phi": int(kp_eff),
            "r_m_all": F1[None, :].copy(),
            "E_env": E_env,
            "H_env": H_env,
            "kb_used": int(kb_used),
            "source": "sub_gbma",
        }


def solve_hybrid_dual_far_field(
    sub_gbma: SubreflectorGBMA,
    virtual_focus: np.ndarray,
    main_mesh_builder,
    z_func,
    D_main: float,
    lam: float,
    theta_deg: np.ndarray | None = None,
    phi_list: tuple[float, ...] | list[float] = (0.0,),
    u_1d: np.ndarray | None = None,
    v_1d: np.ndarray | None = None,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    k_rho: int = 0,
    k_phi: int = 0,
    field_accuracy_db: float = -80.0,
    n_sub: int = 8,
    prefer_2d_backend: str = "nufft",
) -> dict:
    """混合双反远场统一快算入口：Sub-GBMA 极坐标环 FFT 缓存 → 主面自动收敛 PO 电流 → Boag FPO (切面) / Axial-NUFFT (2D)。"""
    from pogbma.solvers.po.auto_converge import auto_converge_main_reflector_po
    from pogbma.solvers.po.fpo_solver import (
        build_fpo_subdomains,
        compute_fpo_far_field,
        compute_fpo_far_field_2d,
        compute_po_far_field_2d_nufft,
    )

    a_m = 0.5 * float(D_main)
    k = float(sub_gbma.k)
    th_max = 5.0
    if theta_deg is not None:
        th_arr = np.asarray(theta_deg, dtype=float).ravel()
        th_max = max(th_max, float(np.max(np.abs(th_arr))))
    else:
        th_arr = None
    if u_1d is not None and v_1d is not None:
        u_arr = np.asarray(u_1d, dtype=float).ravel()
        v_arr = np.asarray(v_1d, dtype=float).ravel()
        r_max_uv = min(0.9999, float(np.hypot(np.max(np.abs(u_arr)), np.max(np.abs(v_arr)))))
        th_max = max(th_max, float(np.rad2deg(np.arcsin(r_max_uv))))
    else:
        u_arr = v_arr = None

    t0 = time.perf_counter()
    nf_cache = sub_gbma.prepare_main_polar_cache(
        virtual_focus=virtual_focus, z_func=z_func, a_max=a_m,
        offset_x=offset_x, offset_y=offset_y,
        k_rho=k_rho, k_phi=k_phi, return_E=False, return_H=True,
        theta_bw_deg=max(th_max, 5.5),
    )
    t_cache = time.perf_counter() - t0

    t1 = time.perf_counter()
    main_conv = auto_converge_main_reflector_po(
        nf_cache=nf_cache,
        main_mesh_builder=main_mesh_builder,
        theta_max_deg=th_max,
        D_main=float(D_main),
        lam=float(lam),
        field_accuracy_db=float(field_accuracy_db),
        phi_list=tuple(float(p) for p in phi_list),
    )
    pm, nm, wm, Hm, po1, po2 = main_conv["payload"]
    t_conv = time.perf_counter() - t1

    cuts_out = {}
    t_cuts = 0.0
    fpo_main = None
    if th_arr is not None and len(phi_list) > 0:
        t2 = time.perf_counter()
        fpo_main = build_fpo_subdomains(
            pm, nm, wm, Hm, k, D=float(D_main),
            offset_x=float(offset_x), offset_y=float(offset_y), n_sub=int(n_sub),
        )
        for p in phi_list:
            Ef, Hf, _ = compute_fpo_far_field(fpo_main, th_arr, float(p))
            cuts_out[float(p)] = (Ef, Hf)
        t_cuts = time.perf_counter() - t2

    E_2d = H_2d = None
    info_2d = None
    t_2d = 0.0
    if u_arr is not None and v_arr is not None:
        t3 = time.perf_counter()
        if str(prefer_2d_backend).lower() == "fpo":
            if fpo_main is None:
                fpo_main = build_fpo_subdomains(
                    pm, nm, wm, Hm, k, D=float(D_main),
                    offset_x=float(offset_x), offset_y=float(offset_y), n_sub=int(n_sub),
                )
            E_2d, H_2d, k_uv = compute_fpo_far_field_2d(fpo_main, u_arr, v_arr)
            info_2d = {"backend": "fpo_2d", "K_uv": k_uv}
        else:
            E_2d, H_2d, info_2d = compute_po_far_field_2d_nufft(
                pm, nm, wm, Hm, k, u_arr, v_arr, prefer_backend="auto",
            )
        t_2d = time.perf_counter() - t3

    return {
        "cuts": cuts_out,
        "E_2d": E_2d,
        "H_2d": H_2d,
        "info_2d": info_2d,
        "nf_cache": nf_cache,
        "main_conv": main_conv,
        "main_po": (pm, nm, wm, Hm, po1, po2),
        "timings": {
            "t_cache_s": float(t_cache),
            "t_auto_converge_s": float(t_conv),
            "t_stage2_total_s": float(t_cache + t_conv),
            "t_cuts_s": float(t_cuts),
            "t_2d_s": float(t_2d),
        },
    }


class VirtualFeedGBExpansion:
    """混合模式（副面近场 FPO -> 主面虚源复 GB 展开 + FPO-GBMA，支持双极化矢量展开）。"""

    def __init__(self, cfg, geom: dict, fpo_sub: dict, feed, dual_pol: bool = True):
        self.k = cfg.k
        self.dual_pol = bool(dual_pol)
        self.refl = ParabolicReflector(geom["F_main"], geom["D_main"], 0.0, 0.0)
        W = self.refl.focus()
        zf_hat = np.array([0.0, 0.0, -1.0])
        df = geom["F_main"]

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

        a_test = float(np.max(np.hypot(pts_test[:, 0], pts_test[:, 1])))
        _, H_sub_on_test, _ = compute_fpo_near_field_polar(
            fpo_sub, pts_test,
            z_func=lambda x, y: (x * x + y * y) / (4.0 * geom["F_main"]),
            a_max=a_test,
            k_rho=cfg.sub_to_main_k_rho, k_phi=cfg.sub_to_main_k_phi,
            return_E=False, return_H=True,
        )
        _, e_h_all, _ = gff.feed_far_polarization(feed, dirs_glob, zf_hat)
        e1_all, e2_all, dirs_glob = build_beam_pol_basis(dirs_glob, e_h_all)

        if self.dual_pol:
            F_vec_target = H_sub_on_test * ((self.k * r_test) * np.exp(1j * self.k * r_test))[:, None]
            c_x_all, c_y_all, stats = fit_farfield_vector_gb_beams(
                dirs_glob, e1_all, e2_all, self.k, b, S_test, F_vec_target, reg=cfg.gbma_reg,
            )
            self.lsq_rel_err = stats["lsq_rel_err"]
            self.cx_power_ratio_db = stats["cx_power_ratio_db"]
        else:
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
            c_x_all, *_ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
            c_y_all = np.zeros(M_all, dtype=np.complex128)
            self.lsq_rel_err = float(
                np.linalg.norm(Psi_mat @ c_x_all - F_target_complex)
                / max(np.linalg.norm(F_target_complex), 1e-30)
            )
            self.cx_power_ratio_db = -400.0

        keep = [i for i, d in enumerate(dirs_glob) if self.refl.hit_ray(W, d) is not None]
        dirs_k = dirs_glob[keep]
        e1_k = e1_all[keep]
        cx_k = c_x_all[keep]
        cy_k = c_y_all[keep]

        beams = []
        for d, e1, cfx, cfy in zip(dirs_k, e1_k, cx_k, cy_k):
            O = self.refl.hit_ray(W, d)
            d_m = float(np.linalg.norm(O - W))
            lm = LocalSurfaceModel(self.refl.F, self.refl.D, 0.0, 0.0, O)
            to_loc = np.stack([lm.xhat, lm.yhat, lm.zhat])
            prop = np.exp(-1j * self.k * d_m) / (self.k * (d_m + 1j * b))
            h0_x = complex(cfx) * prop
            h0_y = complex(cfy) * prop
            bm = gs.GaussianBeam(b, d_m, to_loc @ d, to_loc @ e1, k=self.k,
                                 H0_complex=h0_x, H0_y_complex=h0_y)
            beams.append(GBBeamEntry(O, d_m, d, lm, bm, h0_x, self.refl.inside(O)))

        self.beams = beams
        self.batch_solver = BatchChouPathakSolver(beams, self.k)
        self.dtheta_deg = float(np.rad2deg(dtheta))
        self.n_test = len(pts_test)


class DualStageGBMAExpansion:
    """第二级：以主焦点 F1 为虚源相心，用副面近场 GBMA 输出构建主面 FPO-GBMA 展开（默认双极化矢量展开）。

    支持三种主面展开模式 (`main_mode`)：
    - `'hex_fft'`：基于抛物面等圆投影不变量的 0-CG 斜六边形 2D-FFT 双极化去卷积展开（零稀疏矩阵、~8 ms 求解）；
    - `'local_sparse'`：局域稀疏最小二乘 + 无矩阵 CSC 共轭梯度（默认配 SPD 六边形 FFT 谱预处理器，适配一般曲面与 `match_mode='J'`）；
    - `'farfield'`：Chou 2001 虚焦点远场稠密展开。
    """

    def __init__(self, sub_gbma: SubreflectorGBMA, geom: dict, feed,
                 main_w_scale: float = 1.25,
                 main_dtheta_factor: float = 0.80,
                 cone_margin: float = 1.12,
                 n_beams_min: int = 75,
                 reg: float = 1e-6,
                 use_polar_interp: bool = True,
                 interp_k_rho: int = 0,
                 interp_k_phi: int = 0,
                 main_mode: str = "hex_fft",
                 theta_nyq_deg: float | str = 2.2,
                 auto_bandwidth_db: float = -55.0,
                 spacing_ratio: float = 0.90,
                 test_spacing_ratio: float = 0.58,
                 rim_halo: float = 0.50,
                 cutoff_sigma: float = 3.3,
                 cg_rtol: float = 8e-5,
                 cg_maxiter: int = 600,
                 cg_precond: str = "hex_fft",
                 fft_keep_halo: float = 2.0,
                 fft_pad_width: float = 2.0,
                 fft_reg: float = 1e-4,
                 fft_defect_corr: bool = False,
                 dual_pol: bool = True,
                 match_mode: str = "H",
                 higher_order: bool = False):
        self.k = float(feed.k)
        self.lam = float(feed.lam)
        self.higher_order = bool(higher_order)
        self.main_mode = str(main_mode).strip().lower()
        if self.main_mode not in ("hex_fft", "local_sparse", "farfield"):
            raise ValueError(f"main_mode 只能为 'hex_fft'/'local_sparse'/'farfield'，当前为 {main_mode!r}")
        self.dual_pol = bool(dual_pol)
        self.match_mode = str(match_mode)
        self.cg_precond = str(cg_precond).strip().lower()
        self.fft_shape: tuple[int, int] | None = None
        self.fft_time_ms: float = 0.0
        self.refl = ParabolicReflector(geom["F_main"], geom["D_main"], 0.0, 0.0)
        W = self.refl.focus()
        zf_hat = np.array([0.0, 0.0, -1.0])
        df = geom["F_main"]
        a_main = 0.5 * geom["D_main"]
        theta_rim = self.refl.theta_extent(W, zf_hat)
        theta_max = float(theta_rim * cone_margin)

        w_min = float(np.sqrt(4.0 * df / self.k))
        w_max = float(self.refl.D / 4.0)
        self.bw_diag: dict | None = None
        self.dof_metrics: dict | None = None

        # 解析 theta_nyq_deg：支持固定数值、<=0（泊松几何上界）以及 'auto' / 'auto_compact'（包络 2D-FFT 自适应谱带宽）
        auto_spec_db: float | None = None
        if isinstance(theta_nyq_deg, str):
            mode_bw = theta_nyq_deg.strip().lower()
            if mode_bw in ("auto", "auto_spectrum"):
                auto_spec_db = float(auto_bandwidth_db)
            elif mode_bw in ("auto_compact", "compact"):
                auto_spec_db = -45.0
            elif mode_bw in ("auto_geo", "geometric"):
                theta_nyq_num = 0.0
            else:
                raise ValueError(
                    f"theta_nyq_deg 字符串模式仅支持 'auto'/'auto_spectrum'/'auto_compact'/'auto_geo'，当前为 {theta_nyq_deg!r}"
                )
        else:
            theta_nyq_num = float(theta_nyq_deg)

        precomputed_polar: tuple[np.ndarray, np.ndarray, int, int, int] | None = None

        if self.main_mode == "hex_fft":
            keep_halo = max(float(fft_keep_halo), 0.5)
            taper_start = max(keep_halo, 2.5)
            ext_halo = taper_start + max(float(fft_pad_width), 1.0)
            z_sub_v = float(geom.get("z_sub_vertex", df))
            th_geo_cap = subreflector_spatial_bandwidth_deg(geom, spacing_ratio=float(spacing_ratio))

            if auto_spec_db is not None and use_polar_interp:
                # 先仅用一次极坐标粗网格求副面去载波包络 F_vec_c（覆盖最大可能外扩半径），
                # 零额外副面求值同时完成：1) -55/-45 dB 包络 2D-FFT 谱带宽诊断；2) 后续插值复用！
                w_upper_est = 1.15 * w_min
                a_safe_probe = float(np.sqrt(max(4.0 * df * 0.85 * z_sub_v, (a_main + w_upper_est) ** 2)))
                a_probe = min(a_main + ext_halo * w_upper_est, a_safe_probe)
                r_sub_p = 0.5 * float(geom["D_sub"])
                z_rim_p = (a_main ** 2) / (4.0 * df)
                d_sub_p = max(
                    min(z_sub_v, float(np.hypot(max(a_main - r_sub_p, 0.0), float(geom["z_sub_rim"]) - z_rim_p))),
                    0.5 * df,
                )
                sin_bw_p = max(r_sub_p / d_sub_p, float(np.sin(np.deg2rad(max(th_geo_cap, 2.0)))))
                k_rho_p = (
                    int(interp_k_rho)
                    if int(interp_k_rho) > 0
                    else max(48, int(np.ceil(1.35 * 0.5 * self.k * a_probe * sin_bw_p)) + 16)
                )
                k_phi_auto_p = (int(interp_k_phi) <= 0)
                k_phi_p = 8 if k_phi_auto_p else int(interp_k_phi)
                rho_c_p, _ = _chebyshev_barycentric_matrix(np.array([0.0]), 0.0, a_probe, k_rho_p)
                z_main_fn_p = lambda x, y: (x * x + y * y) / (4.0 * df)

                def _eval_ring_probe(phi_arr: np.ndarray):
                    Rc_s, Pc_s = np.meshgrid(rho_c_p, phi_arr, indexing="ij")
                    Xc_s, Yc_s = Rc_s * np.cos(Pc_s), Rc_s * np.sin(Pc_s)
                    obs_s = np.stack([Xc_s.ravel(), Yc_s.ravel(), z_main_fn_p(Xc_s, Yc_s).ravel()], axis=-1)
                    if hasattr(sub_gbma, "scattered_near_field_polar"):
                        _, H_s, kb_s = sub_gbma.scattered_near_field_polar(
                            rho_c_p, phi_arr, z_func=z_main_fn_p, return_E=False, return_H=True,
                        )
                    else:
                        _, H_s = sub_gbma.scattered_near_field(obs_s, return_E=False, return_H=True)
                        kb_s = k_rho_p
                    r_s = np.linalg.norm(obs_s - W[None, :], axis=-1)
                    F_s = (H_s * (self.k * r_s * np.exp(1j * self.k * r_s))[:, None]).reshape(
                        k_rho_p, len(phi_arr), 3
                    )
                    return F_s, int(kb_s)

                phi_c_p = (2.0 * np.pi / k_phi_p) * np.arange(k_phi_p, dtype=float)
                F_vec_p, kb_p = _eval_ring_probe(phi_c_p)
                if k_phi_auto_p and k_phi_p == 8:
                    F_hat_p = np.fft.fft(F_vec_p, axis=1)
                    e_tot_p = float(np.sum(np.abs(F_hat_p) ** 2))
                    e_hi_p = float(np.sum(np.abs(F_hat_p[:, 3:6, :]) ** 2))
                    if np.sqrt(e_hi_p / max(e_tot_p, 1e-30)) > 3e-3:
                        F_odd_p, kb_odd_p = _eval_ring_probe(phi_c_p + (np.pi / 8.0))
                        kb_p = max(kb_p, kb_odd_p)
                        F_m_p = np.empty((k_rho_p, 16, 3), dtype=np.complex128)
                        F_m_p[:, 0::2, :] = F_vec_p
                        F_m_p[:, 1::2, :] = F_odd_p
                        F_vec_p = F_m_p
                        k_phi_p = 16

                self.bw_diag = estimate_envelope_bandwidth_deg(
                    F_vec_p, a_probe, a_main, self.lam,
                    threshold_db=auto_spec_db,
                    theta_min_deg=1.5,
                    theta_max_deg=th_geo_cap,
                )
                th_nyq = float(self.bw_diag["theta_eff_bw_deg"])
                precomputed_polar = (F_vec_p, float(a_probe), k_rho_p, k_phi_p, kb_p)
            else:
                th_nyq = (
                    th_geo_cap
                    if (auto_spec_db is not None or theta_nyq_num <= 0.0)
                    else max(theta_nyq_num, 0.5)
                )

            dx_target = self.lam / (2.0 * np.sin(np.deg2rad(th_nyq)))
            w_spot = float(np.clip(dx_target / spacing_ratio, 3.0 * self.lam, 1.15 * w_min))
            dx_eff = float(spacing_ratio * w_spot)

            # 安全钳制外扩半径，确保延拓抛物面始终严格低于副面顶点
            a_safe_max = float(np.sqrt(max(4.0 * df * 0.85 * z_sub_v, (a_main + w_spot) ** 2)))
            max_halo_safe = max((a_safe_max - a_main) / max(w_spot, 1e-12), keep_halo + 0.5)
            if ext_halo > max_halo_safe:
                ext_halo = max_halo_safe
                taper_start = min(taper_start, max(keep_halo, ext_halo - 1.0))

            xy_ext = _hex_disk_points(a_main + ext_halo * w_spot, dx_eff)
            if n_beams_min:
                n_keep_est = int(np.sum(np.hypot(xy_ext[:, 0], xy_ext[:, 1]) <= a_main + keep_halo * w_spot + 1e-12))
                if n_keep_est < int(n_beams_min):
                    scale_n = np.sqrt(max(n_keep_est, 1) / float(n_beams_min)) * 0.95
                    dx_eff *= max(scale_n, 0.2)
                    w_spot = dx_eff / spacing_ratio
                    xy_ext = _hex_disk_points(a_main + ext_halo * w_spot, dx_eff)

            O_ext = np.column_stack([
                xy_ext[:, 0], xy_ext[:, 1], (xy_ext[:, 0] ** 2 + xy_ext[:, 1] ** 2) / (4.0 * df)
            ])
            d_vec_ext = O_ext - W[None, :]
            d_m_ext = np.linalg.norm(d_vec_ext, axis=1)
            dirs_ext = d_vec_ext / d_m_ext[:, None]
            rho_ext = np.hypot(xy_ext[:, 0], xy_ext[:, 1])
            keep_mask = rho_ext <= (a_main + keep_halo * w_spot + 1e-12)

            # 将延拓波束中心直接作为近场插值评估点（免去 2.5 万级加密测试点）
            pts_test = O_ext
            r_test = d_m_ext
            S_test = dirs_ext
            O_k = O_ext[keep_mask]
            d_m_k = d_m_ext[keep_mask]
            dirs_k = dirs_ext[keep_mask]

            self.w_refl = w_spot
            self.dx_eff = dx_eff
            self.theta_nyq_deg = float(np.rad2deg(np.arcsin(min(self.lam / (2.0 * dx_eff), 0.999))))
            self.b = 0.0
            self.w0 = w_spot
            dtheta = float(dx_eff / df)
        elif self.main_mode == "local_sparse":
            # 抛物面精确几何恒等式：焦点发出的圆波束在口径平面 (x, y) 投影恒为严格圆斑 w_spot，
            # 因此直接在口径平面布均匀六边形晶格 + 0.5w 边缘环带，可消除边缘 sec²(θ_m/2) 拉伸失真并减少 ~20% 波束数
            th_nyq = (
                subreflector_spatial_bandwidth_deg(geom, spacing_ratio=float(spacing_ratio))
                if (auto_spec_db is not None or theta_nyq_num <= 0.0)
                else max(theta_nyq_num, 0.5)
            )
            dx_target = self.lam / (2.0 * np.sin(np.deg2rad(th_nyq)))
            w_spot = float(np.clip(dx_target / spacing_ratio, 3.0 * self.lam, 1.15 * w_min))
            dx_eff = float(spacing_ratio * w_spot)
            halo = max(float(rim_halo), 0.0)
            xy_b = _hex_disk_points(a_main + halo * w_spot, dx_eff)
            if n_beams_min and len(xy_b) < int(n_beams_min):
                scale_n = np.sqrt(len(xy_b) / float(n_beams_min)) * 0.95
                dx_eff *= max(scale_n, 0.2)
                w_spot = dx_eff / spacing_ratio
                xy_b = _hex_disk_points(a_main + halo * w_spot, dx_eff)

            O_k = np.column_stack([
                xy_b[:, 0], xy_b[:, 1], (xy_b[:, 0] ** 2 + xy_b[:, 1] ** 2) / (4.0 * df)
            ])
            d_vec = O_k - W[None, :]
            d_m_k = np.linalg.norm(d_vec, axis=1)
            dirs_k = d_vec / d_m_k[:, None]

            # 口径内均匀加密测试点 + 贴边采样环以锁定边缘绕射幅相
            dx_test = dx_eff * float(test_spacing_ratio)
            xy_t = _hex_disk_points(a_main, dx_test)
            n_rim = max(24, int(np.ceil(2.0 * np.pi * a_main / dx_test)))
            ang_r = np.linspace(0.0, 2.0 * np.pi, n_rim, endpoint=False)
            xy_rim = np.column_stack([
                (0.998 * a_main) * np.cos(ang_r), (0.998 * a_main) * np.sin(ang_r)
            ])
            xy_t = np.vstack([xy_t, xy_rim])
            pts_test = np.column_stack([
                xy_t[:, 0], xy_t[:, 1], (xy_t[:, 0] ** 2 + xy_t[:, 1] ** 2) / (4.0 * df)
            ])
            d_test_vec = pts_test - W[None, :]
            r_test = np.linalg.norm(d_test_vec, axis=1)
            S_test = d_test_vec / r_test[:, None]

            self.w_refl = w_spot
            self.dx_eff = dx_eff
            self.theta_nyq_deg = float(np.rad2deg(np.arcsin(min(self.lam / (2.0 * dx_eff), 0.999))))
            self.b = 0.0
            self.w0 = w_spot
            dtheta = float(dx_eff / df)
        else:
            w = float(np.clip(main_w_scale * w_min, w_min * 1.001, w_max))
            kw2_4 = self.k * (w ** 2) / 4.0
            b = float(kw2_4 - np.sqrt(max(kw2_4 ** 2 - df ** 2, 0.0)))
            self.b = b
            self.w0 = float(np.sqrt(2.0 * b / self.k))
            self.w_refl = w
            dtheta_13 = float(np.sqrt(8.0 * np.log(4.0) / (3.0 * self.k * b)))
            dtheta = dtheta_13 * float(np.clip(main_dtheta_factor, 0.2, 1.0))
            dirs_loc = gff.hex_directions_chou2001(theta_max, dtheta)
            if n_beams_min and len(dirs_loc) < int(n_beams_min):
                ratio = np.sqrt(len(dirs_loc) / float(n_beams_min))
                dtheta *= max(ratio * 0.95, 0.2)
                dirs_loc = gff.hex_directions_chou2001(theta_max, dtheta)
            dirs_glob = gff.rotate_to_global(dirs_loc, zf_hat)
            test_loc = gff.hex_directions_chou2001(theta_max, dtheta / 2.0)
            S_test_all = gff.rotate_to_global(test_loc, zf_hat)
            self.dx_eff = float(dtheta * df)
            self.theta_nyq_deg = float(np.rad2deg(np.arcsin(min(self.lam / (2.0 * self.dx_eff), 0.999))))

            pts_test, r_test, valid_test = [], [], []
            for idx_t, d_t in enumerate(S_test_all):
                O_t = self.refl.hit_ray(W, d_t)
                if O_t is not None:
                    pts_test.append(O_t)
                    r_test.append(float(np.linalg.norm(O_t - W)))
                    valid_test.append(idx_t)
            pts_test = np.asarray(pts_test, dtype=float)
            r_test = np.asarray(r_test, dtype=float)
            S_test = S_test_all[valid_test]

            keep = [i for i, d in enumerate(dirs_glob) if self.refl.hit_ray(W, d) is not None]
            dirs_k = dirs_glob[keep]
            O_k = np.array([self.refl.hit_ray(W, d) for d in dirs_k], dtype=float)
            d_m_k = np.linalg.norm(O_k - W[None, :], axis=1)

        # 按副面口径衍射空间带宽与目标扫描角自动确定极坐标径向 Chebyshev 节点数（杜绝宽角混叠）
        a_eval_span = float(np.max(np.hypot(pts_test[:, 0], pts_test[:, 1]))) if len(pts_test) else a_main
        if int(interp_k_rho) <= 0:
            r_sub = 0.5 * float(geom["D_sub"])
            z_main_rim = (a_main ** 2) / (4.0 * df)
            d_v = float(geom["z_sub_vertex"])
            d_r = float(np.hypot(max(a_main - r_sub, 0.0), float(geom["z_sub_rim"]) - z_main_rim))
            d_sub_main = max(min(d_v, d_r), 0.5 * df)
            sin_bw = max(r_sub / d_sub_main, float(np.sin(np.deg2rad(max(float(self.theta_nyq_deg), 2.0)))))
            k_rho_eff = max(48, int(np.ceil(1.35 * 0.5 * self.k * a_eval_span * sin_bw)) + 16)
        else:
            k_rho_eff = int(interp_k_rho)
        k_phi_auto = (int(interp_k_phi) <= 0)
        k_phi_eff = 8 if k_phi_auto else int(interp_k_phi)
        self.interp_k_rho = k_rho_eff
        self.interp_k_phi = k_phi_eff

        # 获取副面在主面测试点上的完整 3D 复矢量散射磁场 H_vec_test 与去相包络 F_vec_test
        if precomputed_polar is not None and float(np.max(np.hypot(pts_test[:, 0], pts_test[:, 1]))) <= float(precomputed_polar[1]) + 1e-9:
            F_vec_c, a_probe_max, k_rho_eff, k_phi_eff, kb_used = precomputed_polar
            self.interp_k_rho = k_rho_eff
            self.interp_k_phi = k_phi_eff
            rho_f = np.hypot(pts_test[:, 0], pts_test[:, 1])
            phi_f = np.mod(np.arctan2(pts_test[:, 1], pts_test[:, 0]), 2.0 * np.pi)
            _, W_rho = _chebyshev_barycentric_matrix(rho_f, 0.0, float(a_probe_max), k_rho_eff)
            _, W_phi = _periodic_trig_interp_matrix(phi_f, k_phi_eff)
            self.sub_k_rho_beam = int(kb_used)
            self.n_sub_eval = int(kb_used) * k_phi_eff
            tmp = (W_rho @ F_vec_c.reshape(k_rho_eff, -1)).reshape(len(pts_test), k_phi_eff, 3)
            F_vec_test = np.einsum("np,npc->nc", W_phi, tmp)
            H_vec_test = F_vec_test * (np.exp(-1j * self.k * r_test) / (self.k * r_test))[:, None]
        elif use_polar_interp and (k_rho_eff * k_phi_eff < len(pts_test)):
            rho_f = np.hypot(pts_test[:, 0], pts_test[:, 1])
            phi_f = np.mod(np.arctan2(pts_test[:, 1], pts_test[:, 0]), 2.0 * np.pi)
            a_test = float(np.max(rho_f))
            rho_c, W_rho = _chebyshev_barycentric_matrix(rho_f, 0.0, a_test, k_rho_eff)
            z_main_fn = lambda x, y: (x * x + y * y) / (4.0 * df)

            def _eval_ring_set(phi_arr: np.ndarray):
                Rc_s, Pc_s = np.meshgrid(rho_c, phi_arr, indexing="ij")
                Xc_s, Yc_s = Rc_s * np.cos(Pc_s), Rc_s * np.sin(Pc_s)
                obs_s = np.stack([Xc_s.ravel(), Yc_s.ravel(), z_main_fn(Xc_s, Yc_s).ravel()], axis=-1)
                if hasattr(sub_gbma, "scattered_near_field_polar"):
                    _, H_s, kb_s = sub_gbma.scattered_near_field_polar(
                        rho_c, phi_arr, z_func=z_main_fn, return_E=False, return_H=True,
                    )
                else:
                    _, H_s = sub_gbma.scattered_near_field(obs_s, return_E=False, return_H=True)
                    kb_s = k_rho_eff
                r_s = np.linalg.norm(obs_s - W[None, :], axis=-1)
                F_s = (H_s * (self.k * r_s * np.exp(1j * self.k * r_s))[:, None]).reshape(
                    k_rho_eff, len(phi_arr), 3
                )
                return F_s, int(kb_s)

            phi_c = (2.0 * np.pi / k_phi_eff) * np.arange(k_phi_eff, dtype=float)
            F_vec_c, kb_used = _eval_ring_set(phi_c)

            # 自适应方位带宽检验：从 k_phi=8 起步，若高阶方位 FFT 谐波 <= -50 dB 则直接收敛（提速 2×）；
            # 否则仅补算交错的 8 个奇方位角并交织升级至 k_phi=16（零浪费、100% 兼容偏馈与非对称赋形）
            if k_phi_auto and k_phi_eff == 8:
                F_hat = np.fft.fft(F_vec_c, axis=1)
                e_tot = float(np.sum(np.abs(F_hat) ** 2))
                e_hi = float(np.sum(np.abs(F_hat[:, 3:6, :]) ** 2))
                if np.sqrt(e_hi / max(e_tot, 1e-30)) > 3e-3:
                    phi_odd = phi_c + (np.pi / 8.0)
                    F_odd, kb_odd = _eval_ring_set(phi_odd)
                    kb_used = max(kb_used, kb_odd)
                    F_merged = np.empty((k_rho_eff, 16, 3), dtype=np.complex128)
                    F_merged[:, 0::2, :] = F_vec_c
                    F_merged[:, 1::2, :] = F_odd
                    F_vec_c = F_merged
                    k_phi_eff = 16
                    self.interp_k_phi = 16

            _, W_phi = _periodic_trig_interp_matrix(phi_f, k_phi_eff)
            self.sub_k_rho_beam = int(kb_used)
            self.n_sub_eval = int(kb_used) * k_phi_eff

            tmp = (W_rho @ F_vec_c.reshape(k_rho_eff, -1)).reshape(
                len(pts_test), k_phi_eff, 3
            )
            F_vec_test = np.einsum("np,npc->nc", W_phi, tmp)
            H_vec_test = F_vec_test * (np.exp(-1j * self.k * r_test) / (self.k * r_test))[:, None]
        else:
            _, H_vec_test = sub_gbma.scattered_near_field(pts_test, return_E=False, return_H=True)
            F_vec_test = H_vec_test * ((self.k * r_test) * np.exp(1j * self.k * r_test))[:, None]
            self.sub_k_rho_beam = len(pts_test)
            self.n_sub_eval = len(pts_test)

        if self.main_mode == "hex_fft":
            _, e_h_ext_raw, _ = gff.feed_far_polarization(feed, dirs_ext, zf_hat)
            e1_ext, e2_ext, dirs_ext = build_beam_pol_basis(dirs_ext, e_h_ext_raw)
            e1_k = e1_ext[keep_mask]
            e2_k = e2_ext[keep_mask]
            dirs_k = dirs_ext[keep_mask]
            M_b = len(dirs_k)

            # 在外扩环 [a_main + taper_start*w, a_main + ext_halo*w] 施加余弦光滑过渡窗消除圆边界吉布斯振铃
            win_ext = np.ones(len(O_ext), dtype=float)
            t_zone = rho_ext > (a_main + taper_start * self.w_refl)
            if np.any(t_zone):
                span_w = max((ext_halo - taper_start) * self.w_refl, 1e-12)
                u_t = np.clip((rho_ext[t_zone] - (a_main + taper_start * self.w_refl)) / span_w, 0.0, 1.0)
                win_ext[t_zone] = 0.5 * (1.0 + np.cos(np.pi * u_t))
            H_ext_win = H_vec_test * win_ext[:, None]

            t_fft0 = time.perf_counter()
            if fft_defect_corr:
                c_x0, c_y0, stats = fit_hex_fft_vector_gb_beams(
                    xy_ext, d_m_ext, e1_ext, e2_ext, H_ext_win,
                    dx=self.dx_eff, w_spot=self.w_refl, k=self.k,
                    reg_rel=float(fft_reg), keep_mask=None,
                    dual_pol=self.dual_pol,
                )
                Q0_ext = (1.0 / d_m_ext) - 1j * (2.0 / (self.k * self.w_refl * self.w_refl))
                invQ_ext = 1.0 / Q0_ext
                L_ext_arr = np.real(invQ_ext)
                b_ext_arr = np.imag(invQ_ext)
                c_x, c_y, stats = apply_hex_fft_curved_defect_correction(
                    xy_ext, O_ext, d_m_ext, dirs_ext, e1_ext, e2_ext,
                    L_ext_arr, b_ext_arr, c_x0, c_y0,
                    dx=self.dx_eff, w_spot=self.w_refl, k=self.k,
                    win_ext=win_ext, reg_rel=float(fft_reg),
                    keep_mask=keep_mask, dual_pol=self.dual_pol,
                )
                L_eff_arr = L_ext_arr[keep_mask]
                b_eff_arr = b_ext_arr[keep_mask]
            else:
                c_x, c_y, stats = fit_hex_fft_vector_gb_beams(
                    xy_ext, d_m_ext, e1_ext, e2_ext, H_ext_win,
                    dx=self.dx_eff, w_spot=self.w_refl, k=self.k,
                    reg_rel=float(fft_reg), keep_mask=keep_mask,
                    dual_pol=self.dual_pol,
                )
                Q0_arr = (1.0 / d_m_k) - 1j * (2.0 / (self.k * self.w_refl * self.w_refl))
                invQ_arr = 1.0 / Q0_arr
                L_eff_arr = np.real(invQ_arr)
                b_eff_arr = np.imag(invQ_arr)
            self.fft_time_ms = (time.perf_counter() - t_fft0) * 1e3

            # 在主口径内快速抽样 <= 128 点校验真实 3D 弯曲抛物面矢量场残差（免 cKDTree 构树，耗时 < 3 ms）
            in_idx = np.where(rho_ext[keep_mask] <= a_main + 1e-12)[0]
            if len(in_idx) > 0:
                stride = max(1, len(in_idx) // 128)
                chk_idx = in_idx[::stride]
                pts_chk = O_k[chk_idx]
                H_ref_chk = H_vec_test[keep_mask][chk_idx]
                r_chk_lim2 = (float(cutoff_sigma) * self.w_refl) ** 2
                p2_c = np.sum(pts_chk * pts_chk, axis=1, keepdims=True)
                o2_c = np.sum(O_k * O_k, axis=1)[None, :]
                d2_c = p2_c + o2_c - 2.0 * (pts_chk @ O_k.T)
                r_chk, c_chk = np.where(d2_c <= r_chk_lim2)
                if r_chk.size > 0:
                    g1_chk, g2_chk = _eval_pair_basis(
                        pts_chk, O_k, dirs_k, e1_k, e2_k, L_eff_arr, b_eff_arr, self.k, r_chk, c_chk, True
                    )
                    contrib = c_x[c_chk, None] * g1_chk + c_y[c_chk, None] * g2_chk
                    H_fit_chk = np.zeros_like(H_ref_chk)
                    for comp in range(3):
                        H_fit_chk[:, comp] = (
                            np.bincount(r_chk, weights=contrib[:, comp].real, minlength=len(chk_idx))
                            + 1j * np.bincount(r_chk, weights=contrib[:, comp].imag, minlength=len(chk_idx))
                        )
                    h_err_chk = float(
                        np.linalg.norm(H_fit_chk - H_ref_chk)
                        / max(np.linalg.norm(H_ref_chk), 1e-30)
                    )
                else:
                    h_err_chk = 0.0
            else:
                h_err_chk = 0.0

            self.fft_shape = stats["fft_shape"]
            self.cg_iters = 0
            self.nnz_per_row = 0.0
            self.lsq_rel_err = h_err_chk
            self.h_rel_err = h_err_chk
            self.j_rel_err = None
            self.cx_power_ratio_db = stats["cx_power_ratio_db"]

            self.O_k = O_k
            self.d_m_k = d_m_k
            self.dirs_k = dirs_k
            self.e_h_k = e1_k
            self.e2_k = e2_k
            self.L_eff = L_eff_arr
            self.b_eff = b_eff_arr
            self.coeffs = c_x
            self.coeffs_x = c_x
            self.coeffs_y = c_y
            self.batch_solver = BatchChouPathakSolver.from_parabolic_arrays(
                self.refl.F, self.refl.D, 0.0, 0.0,
                O_k, dirs_k, e1_k, L_eff_arr, b_eff_arr, c_x, self.k,
                H0_y_arr=c_y if self.dual_pol else None,
                higher_order=self.higher_order,
            )
            self.beams = [None] * M_b
        elif self.main_mode == "local_sparse":
            _, e_h_k_raw, _ = gff.feed_far_polarization(feed, dirs_k, zf_hat)
            e1_k, e2_k, dirs_k = build_beam_pol_basis(dirs_k, e_h_k_raw)
            M_b = len(dirs_k)
            Q0_arr = (1.0 / d_m_k) - 1j * (2.0 / (self.k * self.w_refl * self.w_refl))
            invQ_arr = 1.0 / Q0_arr
            L_eff_arr = np.real(invQ_arr)
            b_eff_arr = np.imag(invQ_arr)

            if self.dual_pol:
                _, nrm_test, _ = self.refl.surface_frame_global(pts_test[:, 0], pts_test[:, 1])
                c_x, c_y, stats = fit_local_vector_gb_beams(
                    O_k, dirs_k, e1_k, e2_k, L_eff_arr, b_eff_arr, self.k,
                    pts_test, H_vec_test, normals_test=nrm_test,
                    match_mode=self.match_mode, sparse=True,
                    cutoff_radius=float(cutoff_sigma) * self.w_refl,
                    reg=reg, cg_rtol=cg_rtol, cg_maxiter=cg_maxiter,
                    preconditioner=self.cg_precond,
                    hex_dx=self.dx_eff, w_spot=self.w_refl, d_m=d_m_k,
                )
                self.cg_iters = stats["cg_iters"]
                self.nnz_per_row = stats["nnz_per_row"]
                self.lsq_rel_err = stats["lsq_rel_err"]
                self.h_rel_err = stats["h_rel_err"]
                self.j_rel_err = stats["j_rel_err"]
                self.cx_power_ratio_db = stats["cx_power_ratio_db"]
            else:
                _, e_h_test, _ = gff.feed_far_polarization(feed, S_test, zf_hat)
                H_target_complex = np.sum(H_vec_test * e_h_test, axis=-1)

                tree = cKDTree(pts_test)
                near_lists = tree.query_ball_point(O_k, r=float(cutoff_sigma) * self.w_refl)
                lengths = np.fromiter((len(lst) for lst in near_lists), dtype=np.int32, count=M_b)
                total_nnz = int(np.sum(lengths))

                # 直接分块构建 CSC + 无矩阵正规方程 CG（避免组装高填充 G_sp = Ψ^H Ψ 引发 OOM）
                use_c64 = float(cg_rtol) >= 5e-5
                sp_dtype = np.complex64 if use_c64 else np.complex128
                idx_dtype = np.int32 if (total_nnz < 2_000_000_000) else np.int64
                indptr = np.empty(M_b + 1, dtype=idx_dtype)
                indptr[0] = 0
                np.cumsum(lengths.astype(idx_dtype, copy=False), out=indptr[1:])
                indices = np.empty(total_nnz, dtype=np.int32)
                data = np.empty(total_nnz, dtype=sp_dtype)
                diag_raw = np.zeros(M_b, dtype=float)

                chunk_pairs_lim = 300_000
                m0 = 0
                p_off = 0
                while m0 < M_b:
                    m1 = m0
                    acc = 0
                    while m1 < M_b and (acc == 0 or acc + int(lengths[m1]) <= chunk_pairs_lim):
                        acc += int(lengths[m1])
                        m1 += 1
                    if acc > 0:
                        rows_c = np.concatenate([np.asarray(lst, dtype=np.int32) for lst in near_lists[m0:m1] if lst])
                        cols_c = np.repeat(np.arange(m0, m1, dtype=np.int32), lengths[m0:m1])
                        dr = pts_test[rows_c] - O_k[cols_c]
                        d_c = dirs_k[cols_c]
                        eh_c = e1_k[cols_c]
                        eh_t = e_h_test[rows_c]
                        zi = np.einsum("ij,ij->i", dr, d_c)
                        xi = np.einsum("ij,ij->i", dr, eh_c)
                        r2_perp = np.maximum(np.einsum("ij,ij->i", dr, dr) - zi * zi, 0.0)

                        L_c = L_eff_arr[cols_c]
                        b_c = b_eff_arr[cols_c]
                        denom = (L_c + zi) + 1j * b_c
                        Qz = 1.0 / denom
                        amp = (L_c + 1j * b_c) * Qz
                        ph = -1j * self.k * (zi + 0.5 * Qz * r2_perp)
                        pol_proj = np.einsum("ij,ij->i", eh_c, eh_t) - (Qz * xi) * np.einsum("ij,ij->i", d_c, eh_t)
                        vals_c = amp * np.exp(ph) * pol_proj

                        indices[p_off : p_off + acc] = rows_c
                        data[p_off : p_off + acc] = vals_c.astype(sp_dtype, copy=False)
                        diag_raw[m0:m1] = np.bincount(
                            cols_c - m0, weights=vals_c.real ** 2 + vals_c.imag ** 2, minlength=m1 - m0
                        )
                        p_off += acc
                    m0 = m1

                Psi_sp = sp.csc_matrix((data, indices, indptr), shape=(len(pts_test), M_b), copy=False)
                Psi_T = Psi_sp.T
                diag_mean = float(np.mean(diag_raw)) if M_b > 0 else 1.0
                reg_eff = (float(reg) * max(diag_mean, 1e-30)) if reg > 0.0 else 0.0
                M_pre = None
                if self.cg_precond == "hex_fft":
                    M_pre = make_hex_fft_spd_preconditioner(
                        O_k[:, :2], d_m_k, diag_raw, None, reg_eff,
                        dx=self.dx_eff, w_spot=self.w_refl, k=self.k,
                    )
                if M_pre is None:
                    inv_diag = 1.0 / np.maximum(diag_raw + reg_eff, 1e-30)
                    M_pre = spla.LinearOperator((M_b, M_b), matvec=lambda x: inv_diag * x, dtype=np.complex128)

                if use_c64:
                    rhs = np.conj(Psi_T.dot(np.conj(H_target_complex).astype(np.complex64))).astype(np.complex128)

                    def _normal_matvec(x: np.ndarray) -> np.ndarray:
                        px = Psi_sp.dot(x.astype(np.complex64))
                        y = np.conj(Psi_T.dot(np.conj(px))).astype(np.complex128)
                        if reg_eff > 0.0:
                            y = y + reg_eff * x
                        return y
                else:
                    rhs = np.conj(Psi_T.dot(np.conj(H_target_complex)))

                    def _normal_matvec(x: np.ndarray) -> np.ndarray:
                        px = Psi_sp.dot(x)
                        y = np.conj(Psi_T.dot(np.conj(px)))
                        if reg_eff > 0.0:
                            y = y + reg_eff * x
                        return y

                A_op = spla.LinearOperator((M_b, M_b), matvec=_normal_matvec, dtype=np.complex128)
                cg_it = [0]
                c_x, _ = spla.cg(
                    A_op, rhs, M=M_pre, rtol=float(cg_rtol), maxiter=int(cg_maxiter),
                    callback=lambda _: cg_it.__setitem__(0, cg_it[0] + 1),
                )
                c_y = np.zeros(M_b, dtype=np.complex128)
                self.cg_iters = cg_it[0]
                self.nnz_per_row = float(Psi_sp.nnz) / max(len(pts_test), 1)
                fit_sc = Psi_sp.dot(c_x.astype(sp_dtype)).astype(np.complex128) if use_c64 else Psi_sp.dot(c_x)
                self.lsq_rel_err = float(
                    np.linalg.norm(fit_sc - H_target_complex)
                    / max(np.linalg.norm(H_target_complex), 1e-30)
                )
                self.h_rel_err = self.lsq_rel_err
                self.j_rel_err = None
                self.cx_power_ratio_db = -400.0

            self.O_k = O_k
            self.d_m_k = d_m_k
            self.dirs_k = dirs_k
            self.e_h_k = e1_k
            self.e2_k = e2_k
            self.L_eff = L_eff_arr
            self.b_eff = b_eff_arr
            self.coeffs = c_x
            self.coeffs_x = c_x
            self.coeffs_y = c_y
            self.batch_solver = BatchChouPathakSolver.from_parabolic_arrays(
                self.refl.F, self.refl.D, 0.0, 0.0,
                O_k, dirs_k, e1_k, L_eff_arr, b_eff_arr, c_x, self.k,
                H0_y_arr=c_y if self.dual_pol else None,
                higher_order=self.higher_order,
            )
            self.beams = [None] * M_b
        else:
            _, e_h_k_raw, _ = gff.feed_far_polarization(feed, dirs_k, zf_hat)
            e1_k, e2_k, dirs_k = build_beam_pol_basis(dirs_k, e_h_k_raw)
            M_b = len(dirs_k)
            if self.dual_pol:
                _, e_h_all, _ = gff.feed_far_polarization(feed, dirs_glob, zf_hat)
                e1_all, e2_all, dirs_glob = build_beam_pol_basis(dirs_glob, e_h_all)
                c_x_all, c_y_all, stats = fit_farfield_vector_gb_beams(
                    dirs_glob, e1_all, e2_all, self.k, self.b, S_test, F_vec_test, reg=reg,
                )
                self.cg_iters = 0
                self.nnz_per_row = float(2 * len(dirs_glob))
                self.lsq_rel_err = stats["lsq_rel_err"]
                self.h_rel_err = stats["lsq_rel_err"]
                self.j_rel_err = None
                self.cx_power_ratio_db = stats["cx_power_ratio_db"]
                prop = np.exp(-1j * self.k * d_m_k) / (self.k * (d_m_k + 1j * self.b))
                h0_x_arr = c_x_all[keep] * prop
                h0_y_arr = c_y_all[keep] * prop
            else:
                _, e_h_test, _ = gff.feed_far_polarization(feed, S_test, zf_hat)
                F_target_complex = np.sum(F_vec_test * e_h_test, axis=-1)
                cos_gamma = np.clip(S_test @ dirs_glob.T, -1.0, 1.0)
                Psi_mat = np.exp(-0.5 * self.k * self.b * (1.0 - cos_gamma ** 2))
                M_all = len(dirs_glob)
                if reg > 0.0:
                    scale = np.linalg.norm(Psi_mat) / np.sqrt(max(Psi_mat.size, 1))
                    gram = Psi_mat.conj().T @ Psi_mat
                    gram.flat[:: M_all + 1] += reg * (scale * scale)
                    rhs = Psi_mat.conj().T @ F_target_complex
                    c_far_all = np.linalg.solve(gram, rhs)
                else:
                    c_far_all, *_ = np.linalg.lstsq(Psi_mat, F_target_complex, rcond=None)
                self.cg_iters = 0
                self.nnz_per_row = float(M_all)
                self.lsq_rel_err = float(
                    np.linalg.norm(Psi_mat @ c_far_all - F_target_complex)
                    / max(np.linalg.norm(F_target_complex), 1e-30)
                )
                self.h_rel_err = self.lsq_rel_err
                self.j_rel_err = None
                self.cx_power_ratio_db = -400.0
                c_k = c_far_all[keep]
                h0_x_arr = c_k * np.exp(-1j * self.k * d_m_k) / (self.k * (d_m_k + 1j * self.b))
                h0_y_arr = np.zeros(M_b, dtype=np.complex128)

            b_arr = np.full(M_b, self.b, dtype=float)
            self.O_k = O_k
            self.d_m_k = d_m_k
            self.dirs_k = dirs_k
            self.e_h_k = e1_k
            self.e2_k = e2_k
            self.L_eff = d_m_k
            self.b_eff = b_arr
            self.coeffs = h0_x_arr
            self.coeffs_x = h0_x_arr
            self.coeffs_y = h0_y_arr
            self.batch_solver = BatchChouPathakSolver.from_parabolic_arrays(
                self.refl.F, self.refl.D, 0.0, 0.0,
                O_k, dirs_k, e1_k, d_m_k, b_arr, h0_x_arr, self.k,
                H0_y_arr=h0_y_arr if self.dual_pol else None,
                higher_order=self.higher_order,
            )
            self.beams = [None] * M_b
        self.dtheta_deg = float(np.rad2deg(dtheta))
        self.n_test = len(pts_test)
        # 计算并挂接辐射场物理自由度 N_DoF 与压缩比诊断（Bucci & Franceschetti 1989 / Martini & Maci 2015）
        th_bw_for_dof = (
            float(self.bw_diag["theta_eff_bw_deg"])
            if self.bw_diag is not None
            else float(self.theta_nyq_deg)
        )
        self.dof_metrics = compute_aperture_dof_metrics(
            a_main=a_main,
            lam=self.lam,
            theta_bw_deg=th_bw_for_dof,
            n_beams_used=len(self.O_k),
            theta_cone_deg=float(geom.get("theta_m_deg", 25.0)),
            r_sub=0.5 * float(geom["D_sub"]) if "D_sub" in geom else None,
            alpha_sub_deg=float(geom.get("theta_m_deg", 25.0)) if "D_sub" in geom else None,
        )

    def propagate_to_surface(
        self,
        target_surface,
        allow_negative: bool = True,
        higher_order: bool | None = None,
        check_curvature: bool = False,
    ):
        """零重展开：将当前已展开的冻结 3D 自由空间高斯波束集解析射线推进至任意赋形/目标反射面。"""
        from pogbma.solvers.gbma.virtual_aux import analytically_shift_beams_to_surface

        return analytically_shift_beams_to_surface(
            target_surface=target_surface,
            O_aux=self.O_k,
            dirs=self.dirs_k,
            e1=self.e_h_k,
            e2=self.e2_k,
            L_aux=self.L_eff,
            b_aux=self.b_eff,
            c_x_aux=self.coeffs_x,
            c_y_aux=self.coeffs_y,
            k=self.k,
            dual_pol=self.dual_pol,
            allow_negative=allow_negative,
            higher_order=self.higher_order if higher_order is None else bool(higher_order),
            dx_eff=self.dx_eff,
            check_curvature=bool(check_curvature),
        )
