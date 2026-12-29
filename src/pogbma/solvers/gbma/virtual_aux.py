"""虚拟等圆辅助面 0-CG 斜六边形 2D-FFT 展开 + 解析射线推进至任意目标反射面。

核心物理思想（彻底解耦“来波场展开”与“下游物理反射面几何”）：
1. 级间重展开的物理对象是上一级反射面（或馈源）辐射到三维自由空间中的入射场 H_inc(r)，
   与下游目标反射面 S_real 的具体形状（抛物面 / 赋形面 / 双曲面 / 椭球面 / 倾斜平面镜）无关；
2. 因此一律在与来波波前匹配的【虚拟等圆辅助面 S_aux】上做 0-CG 斜六边形 2D-FFT 去卷积展开（~10 ms）：
   - 来波具近似相心/虚焦点 W（球面波主导）：S_aux 取以 W 为焦点的虚拟抛物面，其上恒满足 θ_i ≡ β，
     波束投影严格等圆（偏差 < 0.08%）；
   - 来波为准直波束（W -> ∞，如毫米波 BWG 中继段）：S_aux 退化为垂直于中心波轴的虚拟平面（0% 严格等圆）；
3. 展开得到的三维自由空间高斯波束集完全冻结。面对任意物理反射面 S_real（或在主面赋形优化、
   重力/热变形、蒙特卡洛公差分析的数百轮迭代中），只需毫秒级向量化牛顿求交 Δs_m 并解析推进：
       O'_m = O_aux,m + Δs_m * ŝ_m
       L'_m = L_aux,m + Δs_m,   b'_m = b_aux,m
       H'_{0,m} = H_{0,m} * ((L_aux,m + j b_aux,m) / (L'_m + j b'_m)) * exp(-j k Δs_m)
   即可在不改变三维自由空间波束场的前提下，将波束精确落位至任意光滑/赋形反射面并调用通用
   `BatchChouPathakSolver.from_general_surface_arrays` 解析求远/近场——全程零重展开、零矩阵组装、零 CG。
"""
from __future__ import annotations
import time
import numpy as np
from scipy.spatial import cKDTree

from pogbma.core.coordinates import CoordinateFrame
from pogbma.core.surface import ReflectorSurface
from pogbma.solvers.po.fpo_solver import _chebyshev_barycentric_matrix
from pogbma.solvers.po.fpo_nearfield import _periodic_trig_interp_matrix
from pogbma.solvers.gbma.farfield import BatchChouPathakSolver
from pogbma.solvers.gbma.vector_expand import (
    build_beam_pol_basis,
    fit_hex_fft_vector_gb_beams,
    _eval_pair_basis,
)


def _hex_disk_xy(radius: float, dx: float, ox: float = 0.0, oy: float = 0.0) -> np.ndarray:
    """在圆盘 (x - ox)^2 + (y - oy)^2 <= radius^2 上生成均匀六边形晶格点 (N, 2)。"""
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
            pts.append(np.column_stack([xs[m] + ox, np.full(int(np.sum(m)), y + oy)]))
    return np.vstack(pts) if pts else np.zeros((1, 2), dtype=float)


def analytically_shift_beams_to_surface(
    target_surface: ReflectorSurface,
    O_aux: np.ndarray,
    dirs: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    L_aux: np.ndarray,
    b_aux: np.ndarray,
    c_x_aux: np.ndarray,
    c_y_aux: np.ndarray,
    k: float,
    dual_pol: bool = True,
    allow_negative: bool = True,
    higher_order: bool = False,
    dx_eff: float | None = None,
) -> "PropagatedSurfaceGBMA":
    """将已冻结的 3D 自由空间高斯波束集沿各自射线解析推进至任意光滑/赋形反射面并构建批量求解器。"""
    t0 = time.perf_counter()
    O_hit, ds, valid = target_surface.hit_rays_batch(O_aux, dirs, allow_negative=allow_negative)
    if not np.all(valid):
        O_hit = O_hit[valid]
        ds = ds[valid]
        dirs = dirs[valid]
        e1 = e1[valid]
        e2 = e2[valid]
        L_aux = L_aux[valid]
        b_aux = b_aux[valid]
        c_x_aux = c_x_aux[valid]
        c_y_aux = c_y_aux[valid]

    L_new = L_aux + ds
    b_new = b_aux.copy()
    prop = ((L_aux + 1j * b_aux) / (L_new + 1j * b_new)) * np.exp(-1j * float(k) * ds)
    cx_new = c_x_aux * prop
    cy_new = (c_y_aux * prop) if dual_pol else np.zeros_like(cx_new)

    batch_solver = BatchChouPathakSolver.from_general_surface_arrays(
        target_surface,
        O_hit, dirs, e1, L_new, b_new, cx_new, float(k),
        H0_y_arr=cy_new if dual_pol else None,
        higher_order=bool(higher_order),
    )
    dt_ms = (time.perf_counter() - t0) * 1e3

    b_safe = np.maximum(b_aux, 1e-30)
    w_aux = np.sqrt(2.0 * (L_aux ** 2 + b_safe ** 2) / (float(k) * b_safe))
    w_new = np.sqrt(2.0 * (L_new ** 2 + b_safe ** 2) / (float(k) * b_safe))
    z_R_arr = 0.5 * float(k) * (w_aux ** 2)

    return PropagatedSurfaceGBMA(
        refl=target_surface,
        batch_solver=batch_solver,
        k=float(k),
        O_k=O_hit,
        dirs_k=dirs,
        e1_k=e1,
        e2_k=e2,
        L_eff=L_new,
        b_eff=b_new,
        coeffs_x=cx_new,
        coeffs_y=cy_new,
        ds_shift=ds,
        max_abs_ds=float(np.max(np.abs(ds))) if len(ds) else 0.0,
        max_ds_over_zR=float(np.max(np.abs(ds) / np.maximum(z_R_arr, 1e-30))) if len(ds) else 0.0,
        max_w_ratio=float(np.max(w_new / np.maximum(w_aux, 1e-30))) if len(ds) else 1.0,
        ray_shift_time_ms=dt_ms,
        dual_pol=dual_pol,
        dx_eff=dx_eff,
    )


class PropagatedSurfaceGBMA:
    """由虚拟等圆辅助面解析射线推进得到的目标反射面 GBMA 求解对象（兼容远/近场全部求解接口）。"""

    def __init__(
        self,
        refl: ReflectorSurface,
        batch_solver: BatchChouPathakSolver,
        k: float,
        O_k: np.ndarray,
        dirs_k: np.ndarray,
        e1_k: np.ndarray,
        e2_k: np.ndarray,
        L_eff: np.ndarray,
        b_eff: np.ndarray,
        coeffs_x: np.ndarray,
        coeffs_y: np.ndarray,
        ds_shift: np.ndarray,
        max_abs_ds: float,
        max_ds_over_zR: float,
        max_w_ratio: float,
        ray_shift_time_ms: float,
        dual_pol: bool = True,
        dx_eff: float | None = None,
    ):
        self.refl = refl
        self.batch_solver = batch_solver
        self.k = float(k)
        self.O_k = O_k
        self.dirs_k = dirs_k
        self.e_h_k = e1_k
        self.e1_k = e1_k
        self.e2_k = e2_k
        self.L_eff = L_eff
        self.b_eff = b_eff
        self.coeffs = coeffs_x
        self.coeffs_x = coeffs_x
        self.coeffs_y = coeffs_y
        self.ds_shift = ds_shift
        self.max_abs_ds = float(max_abs_ds)
        self.max_ds_over_zR = float(max_ds_over_zR)
        self.max_w_ratio = float(max_w_ratio)
        self.ray_shift_time_ms = float(ray_shift_time_ms)
        self.dual_pol = bool(dual_pol)
        self.dx_eff = None if dx_eff is None else float(dx_eff)
        self.beams = [None] * len(O_k)


class VirtualAuxHexFFTExpansion:
    """独立于下游镜面的【虚拟等圆辅助面 0-CG 斜六边形 2D-FFT】自由空间波束展开器。

    支持两种虚拟等圆辅助面 (`aux_type`)：
    - `'paraboloid'`：用于具近似虚焦点/相心 W 的球面发散/汇聚来波（如副面散射场），
      在局部系 z_aux = (x^2 + y^2) / (4 F_aux) 上严格满足 θ_i ≡ β，口径投影等圆；
    - `'plane'`：用于准直/准平面来波（如 BWG 中继段），在局部系 z_aux = 0 平面上投影严格 0% 等圆。

    用法示例（双反主面赋形优化，全程零重展开）：
        aux_exp = VirtualAuxHexFFTExpansion.from_subreflector_gbma(sub_gbma, geom, feed, theta_nyq_deg=5.5)
        for zernike_coeffs in optimization_loop:
            shaped_refl = ShapedParabolicReflector(F, D, zernike_terms=zernike_coeffs)
            surf_gb = aux_exp.propagate_to_surface(shaped_refl)   # < 10 ms，零重展开！
            E_far, H_far, _ = compute_fpo_gbma_far_field(surf_gb, theta, phi)
    """

    def __init__(
        self,
        k: float,
        aperture_radius: float,
        field_eval_fn,
        aux_type: str = "paraboloid",
        F_aux: float | None = None,
        aux_frame: CoordinateFrame | None = None,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        beam_dir_sign: float = -1.0,
        theta_nyq_deg: float = 5.5,
        w_spot: float | None = None,
        spacing_ratio: float = 0.90,
        fft_keep_halo: float = 2.0,
        fft_pad_width: float = 2.0,
        fft_reg: float = 1e-4,
        pol_ref_fn=None,
        dual_pol: bool = True,
        z_safe_max: float | None = None,
    ):
        self.k = float(k)
        self.lam = float(2.0 * np.pi / self.k)
        self.a_aperture = float(aperture_radius)
        self.aux_type = str(aux_type).strip().lower()
        if self.aux_type not in ("paraboloid", "plane"):
            raise ValueError(f"aux_type 只能为 'paraboloid' 或 'plane'，当前为 {aux_type!r}")
        if self.aux_type == "paraboloid" and (F_aux is None or float(F_aux) <= 0.0):
            raise ValueError("aux_type='paraboloid' 必须提供正焦距 F_aux")

        self.F_aux = float(F_aux) if F_aux is not None else float("inf")
        self.aux_frame = aux_frame if aux_frame is not None else CoordinateFrame.identity()
        self.ox = float(offset_x)
        self.oy = float(offset_y)
        self.beam_dir_sign = 1.0 if float(beam_dir_sign) >= 0.0 else -1.0
        self.dual_pol = bool(dual_pol)

        # 1. 确定光斑半径与斜六边形晶格步长
        if w_spot is None or float(w_spot) <= 0.0:
            th_nyq = max(float(theta_nyq_deg), 0.5)
            dx_target = self.lam / (2.0 * np.sin(np.deg2rad(th_nyq)))
            w_upper = (
                1.15 * float(np.sqrt(4.0 * self.F_aux / self.k))
                if self.aux_type == "paraboloid"
                else 0.5 * self.a_aperture
            )
            w_eff = float(np.clip(dx_target / float(spacing_ratio), 3.0 * self.lam, max(w_upper, 3.0 * self.lam)))
        else:
            w_eff = float(w_spot)
        dx_eff = float(spacing_ratio) * w_eff
        self.w_spot = w_eff
        self.dx_eff = dx_eff
        self.z_R = float(0.5 * self.k * w_eff * w_eff)
        self.theta_nyq_deg = float(np.rad2deg(np.arcsin(min(self.lam / (2.0 * dx_eff), 0.999))))

        # 2. 在虚拟等圆辅助面上构建延拓六边形晶格
        keep_halo = max(float(fft_keep_halo), 0.5)
        taper_start = max(keep_halo, 2.5)
        ext_halo = taper_start + max(float(fft_pad_width), 1.0)
        if self.aux_type == "paraboloid" and z_safe_max is not None:
            r_off = float(np.hypot(self.ox, self.oy))
            a_safe = float(np.sqrt(max(4.0 * self.F_aux * float(z_safe_max), (self.a_aperture + w_eff) ** 2))) - r_off
            max_halo_safe = max((a_safe - self.a_aperture) / max(w_eff, 1e-12), keep_halo + 0.5)
            if ext_halo > max_halo_safe:
                ext_halo = max_halo_safe
                taper_start = min(taper_start, max(keep_halo, ext_halo - 1.0))

        xy_ext = _hex_disk_xy(self.a_aperture + ext_halo * w_eff, dx_eff, ox=self.ox, oy=self.oy)
        rho_ext = np.hypot(xy_ext[:, 0] - self.ox, xy_ext[:, 1] - self.oy)
        keep_mask = rho_ext <= (self.a_aperture + keep_halo * w_eff + 1e-12)

        if self.aux_type == "paraboloid":
            z_ext_loc = (xy_ext[:, 0] ** 2 + xy_ext[:, 1] ** 2) / (4.0 * self.F_aux)
            O_ext_loc = np.column_stack([xy_ext[:, 0], xy_ext[:, 1], z_ext_loc])
            O_ext = self.aux_frame.point_to_global(O_ext_loc)
            W_glob = self.aux_frame.point_to_global(np.array([0.0, 0.0, self.F_aux], dtype=float))
            d_vec = O_ext - W_glob[None, :]
            d_m_ext = np.linalg.norm(d_vec, axis=1)
            dirs_ext = d_vec / np.maximum(d_m_ext[:, None], 1e-30)
            self.focus_W = W_glob
        else:
            O_ext_loc = np.column_stack([xy_ext[:, 0], xy_ext[:, 1], np.zeros(len(xy_ext), dtype=float)])
            O_ext = self.aux_frame.point_to_global(O_ext_loc)
            d_const = self.aux_frame.vec_to_global(np.array([0.0, 0.0, self.beam_dir_sign], dtype=float))
            d_const = d_const / np.linalg.norm(d_const)
            dirs_ext = np.broadcast_to(d_const[None, :], (len(O_ext), 3)).copy()
            d_m_ext = np.zeros(len(O_ext), dtype=float)
            self.focus_W = None

        # 3. 构造双极化正交横基并评估虚拟辅助面上的 3D 复矢量来波磁场
        pol_ref = pol_ref_fn(dirs_ext) if pol_ref_fn is not None else None
        e1_ext, e2_ext, dirs_ext = build_beam_pol_basis(dirs_ext, pol_ref)

        t_f0 = time.perf_counter()
        H_ext = np.asarray(field_eval_fn(O_ext), dtype=np.complex128)
        self.field_eval_time_ms = (time.perf_counter() - t_f0) * 1e3

        # 4. 在外扩环施加余弦光滑过渡窗后执行单次 0-CG 斜六边形 2D-FFT 去卷积
        win = np.ones(len(O_ext), dtype=float)
        t_zone = rho_ext > (self.a_aperture + taper_start * w_eff)
        if np.any(t_zone):
            span_w = max((ext_halo - taper_start) * w_eff, 1e-12)
            u_t = np.clip((rho_ext[t_zone] - (self.a_aperture + taper_start * w_eff)) / span_w, 0.0, 1.0)
            win[t_zone] = 0.5 * (1.0 + np.cos(np.pi * u_t))
        H_ext_win = H_ext * win[:, None]

        # 局部平移偏移不影响六边形整数网格索引（扣除 (ox, oy) 保证原点对齐）
        xy_rel = np.column_stack([xy_ext[:, 0] - self.ox, xy_ext[:, 1] - self.oy])
        t_fft0 = time.perf_counter()
        c_x, c_y, stats = fit_hex_fft_vector_gb_beams(
            xy_rel, d_m_ext, e1_ext, e2_ext, H_ext_win,
            dx=dx_eff, w_spot=w_eff, k=self.k,
            reg_rel=float(fft_reg), keep_mask=keep_mask,
            dual_pol=self.dual_pol,
        )
        self.fft_time_ms = (time.perf_counter() - t_fft0) * 1e3

        self.O_aux = O_ext[keep_mask]
        self.d_m_aux = d_m_ext[keep_mask]
        self.dirs = dirs_ext[keep_mask]
        self.e1 = e1_ext[keep_mask]
        self.e2 = e2_ext[keep_mask]
        self.coeffs_x = c_x
        self.coeffs_y = c_y

        if self.aux_type == "paraboloid":
            Q0 = (1.0 / self.d_m_aux) - 1j * (2.0 / (self.k * w_eff * w_eff))
            invQ = 1.0 / Q0
            self.L_aux = np.real(invQ)
            self.b_aux = np.imag(invQ)
        else:
            self.L_aux = np.zeros(len(self.O_aux), dtype=float)
            self.b_aux = np.full(len(self.O_aux), self.z_R, dtype=float)

        self.M = len(self.O_aux)
        self.fft_shape = stats["fft_shape"]
        self.cx_power_ratio_db = stats["cx_power_ratio_db"]

        # 快速抽样 <= 128 个虚拟面内点检验真实 3D 自由空间矢量场残差
        in_idx = np.where(rho_ext[keep_mask] <= self.a_aperture + 1e-12)[0]
        if len(in_idx) > 0:
            chk_idx = in_idx[:: max(1, len(in_idx) // 128)]
            H_ref_chk = H_ext[keep_mask][chk_idx]
            H_fit_chk = self.evaluate_field(self.O_aux[chk_idx], cutoff_sigma=3.3)
            self.fit_rel_err = float(
                np.linalg.norm(H_fit_chk - H_ref_chk) / max(np.linalg.norm(H_ref_chk), 1e-30)
            )
        else:
            self.fit_rel_err = 0.0

    @classmethod
    def from_subreflector_gbma(
        cls,
        sub_gbma,
        geom: dict,
        feed,
        theta_nyq_deg: float = 5.5,
        use_polar_interp: bool = True,
        interp_k_rho: int = 0,
        interp_k_phi: int = 16,
        spacing_ratio: float = 0.90,
        fft_keep_halo: float = 2.0,
        fft_pad_width: float = 2.0,
        fft_reg: float = 1e-4,
        dual_pol: bool = True,
    ) -> "VirtualAuxHexFFTExpansion":
        """快捷工厂：以卡塞格伦副面 GBMA 为来波源，在虚焦点 F1 对应的虚拟抛物面上执行 0-CG 2D-FFT 展开。"""
        from pogbma.solvers.gbma import gb_farfield as gff

        df = float(geom["F_main"])
        a_main = 0.5 * float(geom["D_main"])
        W = np.array([0.0, 0.0, df], dtype=float)
        zf_hat = np.array([0.0, 0.0, -1.0], dtype=float)
        k = float(feed.k)

        def _pol_ref(dirs: np.ndarray) -> np.ndarray:
            return gff.feed_far_polarization(feed, dirs, zf_hat)[1]

        def _eval_sub_field(pts_3d: np.ndarray) -> np.ndarray:
            if not use_polar_interp:
                return sub_gbma.scattered_near_field(pts_3d, return_E=False, return_H=True)[1]
            rho_f = np.hypot(pts_3d[:, 0], pts_3d[:, 1])
            phi_f = np.mod(np.arctan2(pts_3d[:, 1], pts_3d[:, 0]), 2.0 * np.pi)
            a_eval = float(np.max(rho_f))
            if int(interp_k_rho) <= 0:
                r_sub = 0.5 * float(geom["D_sub"])
                z_rim = (a_main ** 2) / (4.0 * df)
                d_sub_m = max(
                    min(float(geom["z_sub_vertex"]), float(np.hypot(max(a_main - r_sub, 0.0), float(geom["z_sub_rim"]) - z_rim))),
                    0.5 * df,
                )
                sin_bw = max(r_sub / d_sub_m, float(np.sin(np.deg2rad(max(float(theta_nyq_deg), 2.0)))))
                k_rho = max(48, int(np.ceil(1.35 * 0.5 * k * a_eval * sin_bw)) + 16)
            else:
                k_rho = int(interp_k_rho)
            k_phi_auto = (int(interp_k_phi) <= 0)
            k_phi = 8 if k_phi_auto else int(interp_k_phi)
            rho_c, W_rho = _chebyshev_barycentric_matrix(rho_f, 0.0, a_eval, k_rho)
            z_fn = lambda x, y: (x * x + y * y) / (4.0 * df)

            def _eval_ring_set(phi_arr: np.ndarray) -> np.ndarray:
                Rc_s, Pc_s = np.meshgrid(rho_c, phi_arr, indexing="ij")
                Xc_s, Yc_s = Rc_s * np.cos(Pc_s), Rc_s * np.sin(Pc_s)
                obs_s = np.stack([Xc_s.ravel(), Yc_s.ravel(), z_fn(Xc_s, Yc_s).ravel()], axis=-1)
                _, H_s, _ = sub_gbma.scattered_near_field_polar(
                    rho_c, phi_arr, z_func=z_fn, return_E=False, return_H=True,
                )
                r_s = np.linalg.norm(obs_s - W[None, :], axis=-1)
                return (H_s * (k * r_s * np.exp(1j * k * r_s))[:, None]).reshape(k_rho, len(phi_arr), 3)

            phi_c = (2.0 * np.pi / k_phi) * np.arange(k_phi, dtype=float)
            F_c = _eval_ring_set(phi_c)
            if k_phi_auto and k_phi == 8:
                F_hat = np.fft.fft(F_c, axis=1)
                e_tot = float(np.sum(np.abs(F_hat) ** 2))
                e_hi = float(np.sum(np.abs(F_hat[:, 3:6, :]) ** 2))
                if np.sqrt(e_hi / max(e_tot, 1e-30)) > 3e-3:
                    F_odd = _eval_ring_set(phi_c + np.pi / 8.0)
                    F_merged = np.empty((k_rho, 16, 3), dtype=np.complex128)
                    F_merged[:, 0::2, :] = F_c
                    F_merged[:, 1::2, :] = F_odd
                    F_c = F_merged
                    k_phi = 16

            _, W_phi = _periodic_trig_interp_matrix(phi_f, k_phi)
            tmp = (W_rho @ F_c.reshape(k_rho, -1)).reshape(len(pts_3d), k_phi, 3)
            F_t = np.einsum("np,npc->nc", W_phi, tmp)
            r_t = np.linalg.norm(pts_3d - W[None, :], axis=-1)
            return F_t * (np.exp(-1j * k * r_t) / (k * r_t))[:, None]

        z_safe = 0.85 * float(geom["z_sub_vertex"]) if "z_sub_vertex" in geom else None
        return cls(
            k=k,
            aperture_radius=a_main,
            field_eval_fn=_eval_sub_field,
            aux_type="paraboloid",
            F_aux=df,
            theta_nyq_deg=theta_nyq_deg,
            spacing_ratio=spacing_ratio,
            fft_keep_halo=fft_keep_halo,
            fft_pad_width=fft_pad_width,
            fft_reg=fft_reg,
            pol_ref_fn=_pol_ref,
            dual_pol=dual_pol,
            z_safe_max=z_safe,
        )

    def evaluate_field(self, obs_points: np.ndarray, cutoff_sigma: float = 4.0) -> np.ndarray:
        """利用冻结的三维自由空间高斯波束集，稀疏重构空间任意点 obs_points (N, 3) 处的复磁场 H(r)。"""
        obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
        N = obs.shape[0]
        H_out = np.zeros((N, 3), dtype=np.complex128)
        if self.M == 0 or N == 0:
            return H_out

        # 按点到射线垂距（考虑沿射线推进引起的少量光斑展宽）做球邻域筛选
        tree = cKDTree(self.O_aux)
        # 保守包含可能轴向偏移的邻域半径：取 max(cutoff*w, max点距虚拟面偏离 + cutoff*w)
        dists_nn, _ = tree.query(obs)
        r_search = float(cutoff_sigma) * self.w_spot + float(np.max(dists_nn))
        near = tree.query_ball_point(obs, r=r_search)
        lengths = np.fromiter((len(lst) for lst in near), dtype=np.int32, count=N)
        total = int(np.sum(lengths))
        if total == 0:
            return H_out

        # 分块计算，避免大量观察点内存峰值
        chunk_lim = 250_000
        i0 = 0
        while i0 < N:
            i1, acc = i0, 0
            while i1 < N and (acc == 0 or acc + int(lengths[i1]) <= chunk_lim):
                acc += int(lengths[i1])
                i1 += 1
            if acc > 0:
                rows = np.repeat(np.arange(i0, i1, dtype=np.int32), lengths[i0:i1])
                cols = np.concatenate([np.asarray(lst, dtype=np.int32) for lst in near[i0:i1] if lst])
                g1, g2 = _eval_pair_basis(
                    obs, self.O_aux, self.dirs, self.e1, self.e2,
                    self.L_aux, self.b_aux, self.k, rows, cols, True,
                )
                contrib = self.coeffs_x[cols, None] * g1 + self.coeffs_y[cols, None] * g2
                rloc = rows - i0
                n_loc = i1 - i0
                for comp in range(3):
                    H_out[i0:i1, comp] = (
                        np.bincount(rloc, weights=contrib[:, comp].real, minlength=n_loc)
                        + 1j * np.bincount(rloc, weights=contrib[:, comp].imag, minlength=n_loc)
                    )
            i0 = i1
        return H_out

    def propagate_to_surface(
        self,
        target_surface: ReflectorSurface,
        allow_negative: bool = True,
        higher_order: bool = False,
    ) -> PropagatedSurfaceGBMA:
        """免重展开：将冻结波束沿各自射线解析推进至任意光滑/赋形反射面 target_surface（< 10 ms）。"""
        return analytically_shift_beams_to_surface(
            target_surface=target_surface,
            O_aux=self.O_aux,
            dirs=self.dirs,
            e1=self.e1,
            e2=self.e2,
            L_aux=self.L_aux,
            b_aux=self.b_aux,
            c_x_aux=self.coeffs_x,
            c_y_aux=self.coeffs_y,
            k=self.k,
            dual_pol=self.dual_pol,
            allow_negative=allow_negative,
            higher_order=bool(higher_order),
            dx_eff=self.dx_eff,
        )
