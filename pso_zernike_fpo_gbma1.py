# -*- coding: utf-8 -*-
"""
pso_zernike_fpo_gbma.py
=======================
基于复源点馈源 (`feed_csp.ComplexGaussianFeed`)、带极化与纵向场修正的高斯波束方法
(`gbma.BatchChouPathakSolver` / `fpo_gbma`)、正交 Zernike 曲面表征及粒子群优化 (PSO) 的
偏馈反射面天线国土轮廓波束赋形快速综合算法。

核心架构与模块栈（全部基于本工程自研模块，不依赖外部旧版馈源）：
1. 馈源模型 (`feed_csp.ComplexGaussianFeed`)：
   - 精确复源点（CSP）Huygens 偶极子高斯波束馈源，总辐射功率严格归一化至 4π W（TICRA 单位 watt^(1/2)），
     远场方向性增益直接由 D(ŝ) = |E_far(ŝ)|² 给出。
   - 各高斯子波束的发射极化由 `feed.far_field_polarization(d_m, feed_axis)` 严格按馈源局部 Ludwig-3 极化提取。
2. 正向电磁求解引擎 (`ShapedReflectorGBMAEngine`)：
   - 复用并动态更新 `gbma.BatchChouPathakSolver` 的曲面几何张量（各束交点 O_m、Weingarten 主曲率半径 R_1, R_2、
     切平面主方向 x̂_m, ŷ_m, ẑ_m、边缘投影椭圆参数及 Lax-Louisell 一阶纵向磁场修正）。
   - 同时支持两种前向计算模式：
     * `method="gbma"`：在全部目标方向 S_dirs 上直接调用 `BatchChouPathakSolver.evaluate_all_beams`；
     * `method="fpo_gbma"`：利用每束散射核 P_m^s(ŝ) 已剥离反射点 O_m 快变相位的慢变带限特性，
       仅在 K_u × K_v 个二维第一类 Chebyshev 粗节点上调用 `BatchChouPathakSolver.evaluate_all_beams`，
       再通过 `fpo_solver._chebyshev_barycentric_matrix` 构造的二维重心插值算子一步还原至全部方向并乘回
       精确快变相位 exp(j k O_m · ŝ)。
   - 独立全波物理光学验证 (`evaluate_po`)：直接调用 `feed_csp.ComplexGaussianFeed.incident_field`
     在赋形曲面上计算精确近场入射 (E_inc, H_inc) 并完成数值 PO 积分校核。
3. 地理疆域几何轮廓与价值函数 (`GeoFootprintTarget` & `PSOContourShapingOptimizer`)：
   - 支持地球静止轨道（GEO）星下点球面几何投影（如 105°E 中国疆域轮廓）、矩形平顶波束及任意多边形轮廓；
   - 按方向余弦平面 (u, v) 鞋带公式计算目标区立体角 Ω，自适应确定能量守恒目标平台增益 G_tar、保底门限 G_floor 与旁瓣门限 G_SLL；
   - 支持 Ludwig-3 主极化 (`pol="co"`)、交叉极化 (`pol="cx"`) 或总场 (`pol="total"`) 赋形评估，并自动生成 `contour_shaping.png`。
"""

from __future__ import annotations
import os
import time
from dataclasses import dataclass
import numpy as np

from ticra_field import C0, safe_db, project_polarization
from feed_csp import ComplexGaussianFeed
import gb_farfield as gff
import gb_single as gs
import gbma
from fpo_solver import _chebyshev_barycentric_matrix

_PI = np.pi


# =============================================================================
# 1. 正交 Zernike 曲面基函数库（笛卡尔坐标解析求导，涵盖 n=1..5 偶对称与奇对称模式）
# =============================================================================
ZERNIKE_MODE_LABELS = (
    # 前 8 项：关于 y=0 偶对称模式 (cos mφ)
    "Z1(2,0) Defocus",
    "Z2(2,+2) Astigmatism-0",
    "Z3(3,+1) Coma-X",
    "Z4(3,+3) Trefoil-X",
    "Z5(4,0) Spherical",
    "Z6(4,+2) Sec-Astigmatism-0",
    "Z7(4,+4) Quadrafoil-0",
    "Z8(5,+1) Sec-Coma-X",
    # 后 6 项：奇对称与倾角模式 (sin mφ / Tilt)，用于非对称地理疆域
    "Z9(1,+1) Tilt-X",
    "Z10(1,-1) Tilt-Y",
    "Z11(2,-2) Astigmatism-45",
    "Z12(3,-1) Coma-Y",
    "Z13(3,-3) Trefoil-Y",
    "Z14(4,-4) Quadrafoil-45",
)


def evaluate_zernike_basis_and_hessian(ux: np.ndarray, uy: np.ndarray, coeffs: np.ndarray):
    """在归一化口径坐标 (ux, uy) 上解析计算 Zernike 形变 Δz 及其一阶、二阶偏导数。"""
    c_in = np.asarray(coeffs, dtype=float).ravel()
    c = np.zeros(14, dtype=float)
    c[:min(len(c_in), 14)] = c_in[:14]

    ux = np.asarray(ux, dtype=float)
    uy = np.asarray(uy, dtype=float)
    ux2, uy2 = ux * ux, uy * uy
    ux3, uy3 = ux2 * ux, uy2 * uy
    ux4, uy4 = ux2 * ux2, uy2 * uy2
    r2 = ux2 + uy2
    r4 = r2 * r2
    one = np.ones_like(ux)
    zero = np.zeros_like(ux)

    active = [idx for idx in range(14) if abs(c[idx]) > 0.0]
    if not active:
        return zero, zero, zero, zero, zero, zero

    Z = (
        2.0 * r2 - 1.0,
        ux2 - uy2,
        (3.0 * r2 - 2.0) * ux,
        ux3 - 3.0 * ux * uy2,
        6.0 * r4 - 6.0 * r2 + 1.0,
        (4.0 * r2 - 3.0) * (ux2 - uy2),
        ux4 - 6.0 * ux2 * uy2 + uy4,
        (10.0 * r4 - 12.0 * r2 + 3.0) * ux,
        ux,
        uy,
        2.0 * ux * uy,
        (3.0 * r2 - 2.0) * uy,
        3.0 * ux2 * uy - uy3,
        4.0 * ux * uy * (ux2 - uy2),
    )
    Zx = (
        4.0 * ux,
        2.0 * ux,
        9.0 * ux2 + 3.0 * uy2 - 2.0,
        3.0 * (ux2 - uy2),
        24.0 * r2 * ux - 12.0 * ux,
        16.0 * ux3 - 6.0 * ux,
        4.0 * ux * (ux2 - 3.0 * uy2),
        50.0 * ux4 + 60.0 * ux2 * uy2 + 10.0 * uy4 - 36.0 * ux2 - 12.0 * uy2 + 3.0,
        one,
        zero,
        2.0 * uy,
        6.0 * ux * uy,
        6.0 * ux * uy,
        12.0 * ux2 * uy - 4.0 * uy3,
    )
    Zy = (
        4.0 * uy,
        -2.0 * uy,
        6.0 * ux * uy,
        -6.0 * ux * uy,
        24.0 * r2 * uy - 12.0 * uy,
        -16.0 * uy3 + 6.0 * uy,
        4.0 * uy * (uy2 - 3.0 * ux2),
        ux * uy * (40.0 * r2 - 24.0),
        zero,
        one,
        2.0 * ux,
        3.0 * ux2 + 9.0 * uy2 - 2.0,
        3.0 * (ux2 - uy2),
        4.0 * ux3 - 12.0 * ux * uy2,
    )
    Zxx = (
        4.0 * one,
        2.0 * one,
        18.0 * ux,
        6.0 * ux,
        24.0 * (3.0 * ux2 + uy2) - 12.0,
        48.0 * ux2 - 6.0,
        12.0 * (ux2 - uy2),
        ux * (200.0 * ux2 + 120.0 * uy2 - 72.0),
        zero,
        zero,
        zero,
        6.0 * uy,
        6.0 * uy,
        24.0 * ux * uy,
    )
    Zxy = (
        zero,
        zero,
        6.0 * uy,
        -6.0 * uy,
        48.0 * ux * uy,
        zero,
        -24.0 * ux * uy,
        uy * (120.0 * ux2 + 40.0 * uy2 - 24.0),
        zero,
        zero,
        2.0 * one,
        6.0 * ux,
        6.0 * ux,
        12.0 * (ux2 - uy2),
    )
    Zyy = (
        4.0 * one,
        -2.0 * one,
        6.0 * ux,
        -6.0 * ux,
        24.0 * (ux2 + 3.0 * uy2) - 12.0,
        -48.0 * uy2 + 6.0,
        12.0 * (uy2 - ux2),
        ux * (40.0 * ux2 + 120.0 * uy2 - 24.0),
        zero,
        zero,
        zero,
        18.0 * uy,
        -6.0 * uy,
        -24.0 * ux * uy,
    )

    dz = sum(c[i] * Z[i] for i in active)
    dzu = sum(c[i] * Zx[i] for i in active)
    dzv = sum(c[i] * Zy[i] for i in active)
    dzuu = sum(c[i] * Zxx[i] for i in active)
    dzuv = sum(c[i] * Zxy[i] for i in active)
    dzvv = sum(c[i] * Zyy[i] for i in active)
    return dz, dzu, dzv, dzuu, dzuv, dzvv


# =============================================================================
# 2. 地理疆域与几何目标轮廓表示 (`GeoFootprintTarget`)
# =============================================================================
CHINA_BORDER_LONLAT = np.array([
    [121.5, 53.3], [125.0, 53.0], [127.5, 50.0], [131.0, 48.5], [134.7, 48.3],
    [134.0, 45.0], [131.2, 42.8], [128.0, 41.5], [124.3, 40.0],
    [121.2, 38.9], [119.5, 39.8], [118.0, 38.5], [122.7, 37.4], [120.5, 36.0],
    [121.9, 31.5], [122.2, 29.8], [121.5, 27.5], [120.5, 25.3],
    [121.9, 25.0], [121.0, 22.0], [119.5, 23.0],
    [117.0, 23.3], [114.2, 22.2], [110.3, 20.0], [109.5, 18.2], [108.6, 19.0],
    [108.0, 21.5], [106.0, 22.8], [103.0, 22.5], [101.2, 21.5], [98.5, 24.0],
    [97.5, 28.0], [92.0, 27.8], [88.9, 27.3], [85.0, 28.2], [81.0, 30.2],
    [78.5, 32.5], [76.0, 35.8], [73.7, 39.4], [75.5, 40.5], [79.9, 42.2],
    [80.5, 45.0], [83.0, 47.2], [87.8, 49.2], [90.5, 48.0], [96.5, 43.0],
    [101.0, 42.5], [105.0, 42.0], [111.5, 43.5], [116.5, 45.0], [115.6, 48.0],
    [119.5, 50.2], [121.5, 53.3],
], dtype=float)

CHINA_CITIES_LONLAT = {
    "北京": (116.40, 39.90), "上海": (121.47, 31.23), "广州": (113.26, 23.13),
    "成都": (104.06, 30.67), "西安": (108.94, 34.34), "武汉": (114.30, 30.60),
    "哈尔滨": (126.53, 45.80), "乌鲁木齐": (87.62, 43.82), "拉萨": (91.11, 29.65),
    "海口": (110.32, 20.03), "台北": (121.50, 25.05), "喀什": (75.99, 39.47),
}


def project_geo_to_satellite_view(lon_deg: np.ndarray, lat_deg: np.ndarray,
                                  sat_lon_deg: float = 105.0) -> tuple[np.ndarray, np.ndarray]:
    """将地面经纬度 (lon, lat) 投影为地球静止轨道 (GEO, R_geo=42164 km) 卫星视线角 (theta_x, theta_y) (deg)。"""
    r_earth = 6378.137
    r_geo = 42164.0
    dlon = np.deg2rad(np.asarray(lon_deg, dtype=float) - float(sat_lon_deg))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))

    xs = r_earth * np.cos(lat) * np.sin(dlon)
    ys = r_earth * np.sin(lat)
    zs = r_geo - r_earth * np.cos(lat) * np.cos(dlon)
    r_norm = np.sqrt(xs * xs + ys * ys + zs * zs)
    return np.rad2deg(np.arcsin(xs / r_norm)), np.rad2deg(np.arcsin(ys / r_norm))


def _ray_cast_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """向量化射线法判定二维点集 pts (N, 2) 是否在闭合多边形 poly (K, 2) 内。"""
    px, py = pts[:, 0:1], pts[:, 1:2]
    v0, v1 = poly[:-1], poly[1:]
    x0, y0 = v0[:, 0][None, :], v0[:, 1][None, :]
    x1, y1 = v1[:, 0][None, :], v1[:, 1][None, :]
    cross_y = (y0 > py) != (y1 > py)
    dy = np.where(np.abs(y1 - y0) > 1e-15, y1 - y0, 1e-15)
    x_hit = (x1 - x0) * (py - y0) / dy + x0
    return (np.sum(cross_y & (px < x_hit), axis=1) % 2) == 1


def _distance_to_polygon_boundary(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """向量化计算点集 pts (N, 2) 到多边形边界各线段的最短距离。"""
    v0, v1 = poly[:-1], poly[1:]
    seg = v1 - v0
    len2 = np.maximum(np.sum(seg * seg, axis=1), 1e-15)
    diff = pts[:, None, :] - v0[None, :, :]
    t = np.clip(np.sum(diff * seg[None, :, :], axis=-1) / len2[None, :], 0.0, 1.0)
    proj = v0[None, :, :] + t[..., None] * seg[None, :, :]
    return np.sqrt(np.min(np.sum((pts[:, None, :] - proj) ** 2, axis=-1), axis=1))


class GeoFootprintTarget:
    """目标疆域轮廓几何与自适应能量守恒门限建模器"""

    def __init__(self, vertices_deg: np.ndarray, name: str = "Target Footprint",
                 symmetric_y: bool = False, cities_deg: dict | None = None):
        verts = np.asarray(vertices_deg, dtype=float)
        if np.linalg.norm(verts[0] - verts[-1]) > 1e-9:
            verts = np.vstack([verts, verts[0]])
        self.vertices_deg = verts
        self.name = str(name)
        self.symmetric_y = bool(symmetric_y)
        self.cities_deg = cities_deg or {}

        # 鞋带公式计算方向余弦平面 (u, v) 中的立体角面积 Ω
        uv = np.sin(np.deg2rad(self.vertices_deg))
        self.solid_angle_sr = float(0.5 * abs(np.sum(uv[:-1, 0] * uv[1:, 1] - uv[1:, 0] * uv[:-1, 1])))
        self.g_ideal_dbi = float(10.0 * np.log10(4.0 * _PI / max(self.solid_angle_sr, 1e-9)))
        self.recommended_g_target = round(self.g_ideal_dbi - 2.0, 2)
        self.recommended_g_floor = round(self.recommended_g_target - 1.5, 2)
        self.recommended_sll_cap = round(self.recommended_g_target - 12.5, 2)

    @classmethod
    def from_rectangle(cls, width_deg: float = 7.0, height_deg: float = 4.4) -> GeoFootprintTarget:
        hx, hy = 0.5 * float(width_deg), 0.5 * float(height_deg)
        verts = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]], dtype=float)
        return cls(verts, name=f"Rectangle ({width_deg:g}°×{height_deg:g}°)", symmetric_y=True)

    @classmethod
    def from_china_geo(cls, sat_lon_deg: float = 105.0, scale: float = 0.85) -> GeoFootprintTarget:
        tx, ty = project_geo_to_satellite_view(CHINA_BORDER_LONLAT[:, 0], CHINA_BORDER_LONLAT[:, 1], sat_lon_deg)
        verts = np.stack([tx, ty], axis=-1)
        uv = np.sin(np.deg2rad(verts[:-1]))
        x0, y0 = uv[:, 0], uv[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        cross = x0 * y1 - x1 * y0
        area6 = 3.0 * np.sum(cross)
        cx_deg = float(np.rad2deg(np.arcsin(np.sum((x0 + x1) * cross) / area6)))
        cy_deg = float(np.rad2deg(np.arcsin(np.sum((y0 + y1) * cross) / area6)))
        verts_c = (verts - np.array([[cx_deg, cy_deg]])) * float(scale)

        cities = {}
        for cname, (lon, lat) in CHINA_CITIES_LONLAT.items():
            ctx, cty = project_geo_to_satellite_view(lon, lat, sat_lon_deg)
            cities[cname] = ((float(ctx) - cx_deg) * scale, (float(cty) - cy_deg) * scale)

        return cls(
            verts_c,
            name=f"China Territory (GEO {sat_lon_deg:g}°E, scale={scale:g})",
            symmetric_y=False,
            cities_deg=cities,
        )

    @classmethod
    def from_polygon_deg(cls, vertices_deg: np.ndarray, name: str = "Polygon",
                         symmetric_y: bool = False) -> GeoFootprintTarget:
        return cls(vertices_deg, name=name, symmetric_y=symmetric_y)

    def build_sampling_grid(self, n_grid: int = 25, guard_deg: float = 1.35,
                            edge_band_deg: float = 0.75) -> dict:
        """构建覆盖区内部点 Ω_in、内侧边界等弧长控制环带 Ω_edge 及区外旁瓣抑制区 Ω_out。"""
        vmax = float(np.max(np.abs(self.vertices_deg)))
        lim_deg = vmax + guard_deg * 1.85
        tx_1d = np.linspace(-lim_deg, lim_deg, n_grid)
        ty_1d = (np.linspace(0.0, lim_deg, (n_grid + 1) // 2)
                 if self.symmetric_y else np.linspace(-lim_deg, lim_deg, n_grid))

        TX, TY = np.meshgrid(tx_1d, ty_1d, indexing="xy")
        pts_grid = np.stack([TX.ravel(), TY.ravel()], axis=-1)
        in_mask = _ray_cast_in_polygon(pts_grid, self.vertices_deg)
        dist_grid = _distance_to_polygon_boundary(pts_grid, self.vertices_deg)

        v0, v1 = self.vertices_deg[:-1], self.vertices_deg[1:]
        seg_lens = np.linalg.norm(v1 - v0, axis=1)
        cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        bnd_pts = []
        for s_val in np.linspace(0.0, cum_s[-1], 48, endpoint=False):
            idx = int(np.clip(np.searchsorted(cum_s, s_val, side="right") - 1, 0, len(seg_lens) - 1))
            frac = (s_val - cum_s[idx]) / max(seg_lens[idx], 1e-12)
            pt = ((1.0 - frac) * v0[idx] + frac * v1[idx]) * 0.94
            if not self.symmetric_y or pt[1] >= -1e-6:
                bnd_pts.append(pt)
        bnd_pts = np.asarray(bnd_pts, dtype=float)

        in_pts = np.vstack([pts_grid[in_mask], bnd_pts])
        in_dist = np.concatenate([dist_grid[in_mask], np.zeros(len(bnd_pts))])
        out_pts = pts_grid[(~in_mask) & (dist_grid >= guard_deg)]

        all_pts = np.vstack([in_pts, out_pts])
        n_in = len(in_pts)
        u_act = np.sin(np.deg2rad(all_pts[:, 0]))
        v_act = np.sin(np.deg2rad(all_pts[:, 1]))
        w_act = np.sqrt(np.maximum(1.0 - u_act * u_act - v_act * v_act, 0.0))
        S_dirs = np.stack([u_act, v_act, w_act], axis=-1)

        return {
            "S_dirs": S_dirs,
            "pts_deg": all_pts,
            "in_idx": np.arange(n_in),
            "edge_idx": np.where(in_dist <= edge_band_deg)[0],
            "out_idx": np.arange(n_in, len(all_pts)),
            "lim_deg": lim_deg,
        }


# =============================================================================
# 3. 基于 `feed_csp` 与 `gbma.BatchChouPathakSolver` 的赋形面 GBMA / FPO-GBMA 求解引擎
# =============================================================================
class ShapedReflectorGBMAEngine:
    """将复源点馈源 (`ComplexGaussianFeed`) 与张量向量化 `gbma.BatchChouPathakSolver` 耦合：
    - 馈源远场 GB 展开 (`gb_farfield.decompose_feed_farfield`) 仅在初始化时执行一次；
    - 每次给定新的 Zernike 系数 c 时，解析更新 `BatchChouPathakSolver` 内部的曲面几何与波束张量；
    - 同时支持 `method='gbma'`（逐方向精确求解）与 `method='fpo_gbma'`（相位剥离 + 二维 Chebyshev 重心插值加速）。
    """

    def __init__(
        self,
        feed: ComplexGaussianFeed,
        F: float = 0.6,
        D: float = 1.0,
        offset_x: float = 0.5,
        offset_y: float = 0.0,
        w_rel: float = 0.40,
        cone_margin: float = 1.10,
        n_beams_min: int | None = 31,
    ):
        self.feed = feed
        self.k = float(feed.k)
        self.F = float(F)
        self.D = float(D)
        self.a = 0.5 * self.D
        self.ox = float(offset_x)
        self.oy = float(offset_y)

        # 使用 gbma.FarFieldGBExpansion 在基准抛物面上完成一次馈源远场展开与 BatchChouPathakSolver 初始化
        self.base_refl = gbma.ParabolicReflector(F, D, offset_x, offset_y)
        self.expansion = gbma.FarFieldGBExpansion(
            feed, self.base_refl, w_rel=w_rel, cone_margin=cone_margin,
            n_beams_min=n_beams_min, verbose=False
        ).build()

        self.W = self.expansion.W
        self.ax = self.expansion.ax
        self.decomp = self.expansion.decomp
        self.b = float(self.decomp.b)
        self.w0 = float(self.decomp.w0)
        self.dirs = np.asarray(self.decomp.dirs, dtype=float)
        self.e_h_dirs = np.asarray(self.decomp.e_h_dirs, dtype=float)
        self.c_far = np.asarray(self.decomp.c_far, dtype=complex)
        self.M = len(self.dirs)

        # 复用 gbma.BatchChouPathakSolver 实例，后续迭代直接原位更新其曲面几何张量
        self.batch_solver: gbma.BatchChouPathakSolver = self.expansion.batch_solver
        self.t_init = np.linalg.norm(self.batch_solver.O - self.W[None, :], axis=1)

        t_rim = np.linspace(0.0, 2.0 * _PI, 64, endpoint=False)
        self.rim_cos = np.cos(t_rim)
        self.rim_sin = np.sin(t_rim)
        self.rim_x = self.ox + self.a * self.rim_cos
        self.rim_y = self.oy + self.a * self.rim_sin
        self._cheb2d_cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def eval_surface(self, x: np.ndarray, y: np.ndarray, coeffs: np.ndarray):
        """计算 Zernike 赋形面高度 z(x, y) 及其一阶、二阶偏导数。"""
        ux = (x - self.ox) / self.a
        uy = (y - self.oy) / self.a
        dz, dzu, dzv, dzuu, dzuv, dzvv = evaluate_zernike_basis_and_hessian(ux, uy, coeffs)
        inv_a = 1.0 / self.a
        inv_a2 = inv_a * inv_a
        z = (x * x + y * y) / (4.0 * self.F) + dz
        zx = x / (2.0 * self.F) + dzu * inv_a
        zy = y / (2.0 * self.F) + dzv * inv_a
        zxx = 1.0 / (2.0 * self.F) + dzuu * inv_a2
        zxy = dzuv * inv_a2
        zyy = 1.0 / (2.0 * self.F) + dzvv * inv_a2
        return z, zx, zy, zxx, zxy, zyy

    def _update_batch_solver_geometry(self, coeffs: np.ndarray) -> np.ndarray:
        """根据候选 Zernike 系数向量化更新 `BatchChouPathakSolver` 中的局部曲面曲率与波束张量。"""
        t = self.t_init.copy()
        for _ in range(4):
            P = self.W[None, :] + t[:, None] * self.dirs
            z_val, zx, zy, _, _, _ = self.eval_surface(P[:, 0], P[:, 1], coeffs)
            g = P[:, 2] - z_val
            dg = self.dirs[:, 2] - zx * self.dirs[:, 0] - zy * self.dirs[:, 1]
            t = t - g / np.where(np.abs(dg) > 1e-12, dg, 1.0)
        O_m = self.W[None, :] + t[:, None] * self.dirs
        d_m = np.linalg.norm(O_m - self.W[None, :], axis=1)

        # Weingarten 曲率张量特征分解提取主曲率半径 (R1, R2) 与主方向 (xhat, yhat, zhat)
        _, zx, zy, zxx, zxy, zyy = self.eval_surface(O_m[:, 0], O_m[:, 1], coeffs)
        norm_n = np.sqrt(1.0 + zx * zx + zy * zy)
        zhat = np.stack([-zx, -zy, np.ones_like(zx)], axis=-1) / norm_n[:, None]

        s1 = np.sqrt(1.0 + zx * zx)
        e1 = np.stack([np.ones_like(zx), np.zeros_like(zx), zx], axis=-1) / s1[:, None]
        e2 = np.cross(zhat, e1)

        def _ii_form(u, v):
            return (zxx * u[:, 0] * v[:, 0]
                    + zxy * (u[:, 0] * v[:, 1] + u[:, 1] * v[:, 0])
                    + zyy * u[:, 1] * v[:, 1]) / norm_n

        k11, k12, k22 = _ii_form(e1, e1), _ii_form(e1, e2), _ii_form(e2, e2)
        half_tr = 0.5 * (k11 + k22)
        disc_k = np.hypot(0.5 * (k11 - k22), k12)
        km, ka = half_tr + disc_k, half_tr - disc_k
        alpha = 0.5 * np.arctan2(2.0 * k12, k11 - k22)
        ca, sa = np.cos(alpha)[:, None], np.sin(alpha)[:, None]
        xhat = ca * e1 + sa * e2
        yhat = -sa * e1 + ca * e2

        R1 = -1.0 / np.where(np.abs(km) > 1e-12, km, 1e-12)
        R2 = -1.0 / np.where(np.abs(ka) > 1e-12, ka, 1e-12)

        # 切平面边缘投影椭圆参数
        rim_z = self.eval_surface(self.rim_x, self.rim_y, coeffs)[0]
        rim_pts = np.stack([self.rim_x, self.rim_y, rim_z], axis=-1)
        dP = rim_pts[None, :, :] - O_m[:, None, :]
        ex = np.einsum("mki,mi->mk", dP, xhat)
        ey = np.einsum("mki,mi->mk", dP, yhat)

        xo = np.mean(ex, axis=1)
        yo = np.mean(ey, axis=1)
        A1_raw = 2.0 * np.mean(ex * self.rim_cos[None, :], axis=1)
        A2_raw = 2.0 * np.mean(ex * self.rim_sin[None, :], axis=1)
        B1_raw = 2.0 * np.mean(ey * self.rim_cos[None, :], axis=1)
        B2_raw = 2.0 * np.mean(ey * self.rim_sin[None, :], axis=1)

        det_M = A1_raw * B2_raw - A2_raw * B1_raw
        jac = np.abs(det_M)
        Minv00, Minv01 = B2_raw / det_M, -A2_raw / det_M
        Minv10, Minv11 = -B1_raw / det_M, A1_raw / det_M

        uv0_u = -(Minv00 * xo + Minv01 * yo)
        uv0_v = -(Minv10 * xo + Minv11 * yo)
        rho0 = np.hypot(uv0_u, uv0_v)
        phi0 = np.where(rho0 > 1e-12, np.arctan2(uv0_v, uv0_u), 0.0)
        cs0, sn0 = np.cos(phi0), np.sin(phi0)

        # 将更新后的赋形面张量写回 gbma.BatchChouPathakSolver
        bs = self.batch_solver
        bs.O = O_m
        bs.Rl = np.stack([xhat, yhat, zhat], axis=1)
        bs.R1 = R1[:, None]
        bs.R2 = R2[:, None]
        bs.xo = xo[:, None]
        bs.yo = yo[:, None]
        bs.A1 = (A1_raw * cs0 + A2_raw * sn0)[:, None]
        bs.A2 = (-A1_raw * sn0 + A2_raw * cs0)[:, None]
        bs.B1 = (B1_raw * cs0 + B2_raw * sn0)[:, None]
        bs.B2 = (-B1_raw * sn0 + B2_raw * cs0)[:, None]
        bs.jac = jac[:, None]
        bs.Mmat = np.stack([
            np.stack([A1_raw, A2_raw], axis=-1),
            np.stack([B1_raw, B2_raw], axis=-1),
        ], axis=1)
        bs.Minv = np.stack([
            np.stack([Minv00, Minv01], axis=-1),
            np.stack([Minv10, Minv11], axis=-1),
        ], axis=1)

        bs.L = d_m[:, None]
        bs.Q0 = 1.0 / (bs.L + 1j * bs.b)
        zi_l = np.einsum("mij,mj->mi", bs.Rl, self.dirs)
        pol_l = np.einsum("mij,mj->mi", bs.Rl, self.e_h_dirs)
        pol_l = pol_l - np.sum(pol_l * zi_l, axis=1, keepdims=True) * zi_l
        xi_l = pol_l / np.linalg.norm(pol_l, axis=1, keepdims=True)
        yi_l = np.cross(zi_l, xi_l)
        bs.C = np.stack([xi_l, yi_l, zi_l], axis=1)
        bs.xi_dir = xi_l[:, None, :]
        bs.zi_dir = zi_l[:, None, :]
        # TICRA 无量纲单位 (watt^(1/2)) 下交点复幅度
        bs.H0_scalar = (self.c_far * np.exp(-1j * self.k * d_m) / (self.k * (d_m + 1j * self.b)))[:, None]
        return O_m

    def _get_2d_chebyshev_interpolator(self, S: np.ndarray, n_cheb_u: int = 11, n_cheb_v: int = 11):
        """使用 `fpo_solver._chebyshev_barycentric_matrix` 构建二维方向余弦 (u, v) 重心插值算子。"""
        u_fine, v_fine = S[:, 0], S[:, 1]
        u_min, u_max = float(np.min(u_fine)) - 1e-4, float(np.max(u_fine)) + 1e-4
        v_min, v_max = float(np.min(v_fine)) - 1e-4, float(np.max(v_fine)) + 1e-4
        key = (len(S), round(u_min, 5), round(u_max, 5), round(v_min, 5), round(v_max, 5),
               int(n_cheb_u), int(n_cheb_v), round(float(np.sum(u_fine[:5])), 6))
        if key in self._cheb2d_cache:
            return self._cheb2d_cache[key]

        u_coarse, Wu = _chebyshev_barycentric_matrix(u_fine, u_min, u_max, int(n_cheb_u))
        v_coarse, Wv = _chebyshev_barycentric_matrix(v_fine, v_min, v_max, int(n_cheb_v))

        UU, VV = np.meshgrid(u_coarse, v_coarse, indexing="ij")
        WW = np.sqrt(np.maximum(1.0 - UU * UU - VV * VV, 0.0))
        S_coarse = np.stack([UU.ravel(), VV.ravel(), WW.ravel()], axis=-1)
        self._cheb2d_cache[key] = (S_coarse, Wu, Wv)
        return S_coarse, Wu, Wv

    def evaluate_far_field(
        self,
        zernike_coeffs: np.ndarray,
        S_dirs: np.ndarray,
        method: str = "fpo_gbma",
        n_cheb_2d: int = 11,
        newton_iters: int = 6,
    ) -> np.ndarray:
        """计算赋形反射面在方向集 S_dirs (N, 3) 上的归一化远场矢量 E_far (N, 3) (watt^(1/2))。

        method:
          - 'gbma'     : 直接在全部 N 个方向上调用 `BatchChouPathakSolver.evaluate_all_beams`
          - 'fpo_gbma' : 仅在 n_cheb_2d × n_cheb_2d 个二维 Chebyshev 粗节点上调用闭合解，
                         通过二维重心插值算子 (Wu, Wv) 还原并乘回精确中心相位 exp(j k O_m · S)
        """
        S = np.atleast_2d(np.asarray(S_dirs, dtype=float))
        O_m = self._update_batch_solver_geometry(zernike_coeffs)
        phase_fine = np.exp(1j * self.k * (O_m @ S.T))  # (M, N)

        m_name = method.strip().lower()
        K_total = int(n_cheb_2d) * int(n_cheb_2d)
        if m_name == "fpo_gbma" and len(S) > K_total:
            S_coarse, Wu, Wv = self._get_2d_chebyshev_interpolator(S, n_cheb_2d, n_cheb_2d)
            # 1) 在 (K_u * K_v, 3) 粗节点上调用 BatchChouPathakSolver
            P_coarse = self.batch_solver.evaluate_all_beams(S_coarse, newton_iters=newton_iters)
            P_grid = P_coarse.reshape(self.M, int(n_cheb_u := n_cheb_2d), int(n_cheb_v := n_cheb_2d), 3)
            # 2) 分离式二维重心插值 + 跨波束中心相位相干叠加
            P_interp = np.einsum("np,nq,mpqi->mni", Wu, Wv, P_grid, optimize=True)
            E_far = np.einsum("mn,mni->ni", phase_fine, P_interp, optimize=True)
        elif m_name in ("gbma", "fpo_gbma"):
            P_glob = self.batch_solver.evaluate_all_beams(S, newton_iters=newton_iters)
            E_far = np.einsum("mn,mni->ni", phase_fine, P_glob, optimize=True)
        else:
            raise ValueError(f"未知求解方法: {method!r}（仅支持 'gbma' 或 'fpo_gbma'）")
        return E_far

    def evaluate_dBi(
        self,
        zernike_coeffs: np.ndarray,
        S_dirs: np.ndarray,
        method: str = "fpo_gbma",
        n_cheb_2d: int = 11,
        pol: str = "total",
    ) -> np.ndarray:
        """计算方向性增益 (dBi)。由于 `ComplexGaussianFeed` 已归一化至 4π W，D(ŝ) = |E_far(ŝ)|²。"""
        S = np.atleast_2d(np.asarray(S_dirs, dtype=float))
        E_far = self.evaluate_far_field(zernike_coeffs, S, method=method, n_cheb_2d=n_cheb_2d)
        pol_key = pol.strip().lower()
        if pol_key in ("co", "cx"):
            th_deg = np.rad2deg(np.arccos(np.clip(S[:, 2], -1.0, 1.0)))
            ph_deg = np.rad2deg(np.arctan2(S[:, 1], S[:, 0]))
            E_co, E_cx = project_polarization(E_far, th_deg, ph_deg, kind="ludwig3")
            return safe_db(E_co if pol_key == "co" else E_cx)
        return 10.0 * np.log10(np.sum(np.abs(E_far) ** 2, axis=-1) + 1e-30)

    def evaluate_po_dBi(
        self,
        zernike_coeffs: np.ndarray,
        S_dirs: np.ndarray,
        n_rr: int = 80,
        n_ph: int = 240,
        pol: str = "total",
    ) -> np.ndarray:
        """采用 `feed_csp.ComplexGaussianFeed.incident_field` 的全口径数值物理光学（PO）独立校核器。"""
        S = np.atleast_2d(np.asarray(S_dirs, dtype=float))
        nodes, wts = np.polynomial.legendre.leggauss(n_rr)
        rr = 0.5 * self.a * (nodes + 1.0)
        wr = 0.5 * self.a * wts
        pp = 2.0 * _PI * np.arange(n_ph) / n_ph
        R_grid, P_grid = np.meshgrid(rr, pp, indexing="ij")
        X = self.ox + R_grid * np.cos(P_grid)
        Y = self.oy + R_grid * np.sin(P_grid)
        Z, zx, zy, _, _, _ = self.eval_surface(X, Y, zernike_coeffs)

        positions = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
        nv = np.stack([-zx, -zy, np.ones_like(zx)], axis=-1)
        norm_nv = np.linalg.norm(nv, axis=-1)
        normals = (nv / norm_nv[..., None]).reshape(-1, 3)
        weights = (norm_nv * R_grid * (wr[:, None] * (2.0 * _PI / n_ph))).ravel()

        # 直接调用 feed_csp.ComplexGaussianFeed.incident_field 计算精确 CSP 近场入射 H_inc
        _, H_inc = self.feed.fields(positions, self.W, self.ax)
        Js_w = 2.0 * np.cross(normals, H_inc) * weights[:, None]

        I_tot = np.zeros((len(S), 3), dtype=np.complex128)
        step = 32
        for i0 in range(0, len(S), step):
            Si = S[i0:i0 + step]
            ph = np.exp(1j * self.k * (Si @ positions.T))
            I_tot[i0:i0 + step] = ph @ Js_w

        s_dot_I = np.sum(I_tot * S, axis=-1, keepdims=True)
        I_trans = I_tot - S * s_dot_I
        E_po = -1j * (self.k * self.k) / (4.0 * _PI) * I_trans

        pol_key = pol.strip().lower()
        if pol_key in ("co", "cx"):
            th_deg = np.rad2deg(np.arccos(np.clip(S[:, 2], -1.0, 1.0)))
            ph_deg = np.rad2deg(np.arctan2(S[:, 1], S[:, 0]))
            E_co, E_cx = project_polarization(E_po, th_deg, ph_deg, kind="ludwig3")
            return safe_db(E_co if pol_key == "co" else E_cx)
        return 10.0 * np.log10(np.sum(np.abs(E_po) ** 2, axis=-1) + 1e-30)


# =============================================================================
# 4. 基于 PSO 与 `feed_csp` + `gbma` / `fpo_gbma` 的国土轮廓赋形优化器
# =============================================================================
class PSOContourShapingOptimizer:
    """结合 `ComplexGaussianFeed`、`ShapedReflectorGBMAEngine` (`gbma` / `fpo_gbma`) 与多目标价值函数的
    偏馈反射面轮廓波束赋形粒子群优化器。
    """

    def __init__(
        self,
        feed: ComplexGaussianFeed,
        target: GeoFootprintTarget,
        F: float = 0.6,
        D: float = 1.0,
        offset_x: float = 0.5,
        offset_y: float = 0.0,
        n_beams_min: int | None = 31,
        n_grid: int = 25,
        method: str = "fpo_gbma",
        n_cheb_2d: int = 11,
        g_target: float | None = None,
        g_floor: float | None = None,
        sll_cap: float | None = None,
        weights: tuple[float, float, float, float] = (1.5, 2.5, 2.0, 0.8),
    ):
        self.feed = feed
        self.target = target
        self.method = str(method)
        self.n_cheb_2d = int(n_cheb_2d)
        self.engine = ShapedReflectorGBMAEngine(
            feed, F=F, D=D, offset_x=offset_x, offset_y=offset_y, n_beams_min=n_beams_min
        )
        self.grid = target.build_sampling_grid(n_grid=n_grid)
        self.dim = 8 if target.symmetric_y else 14
        self.g_target = target.recommended_g_target if g_target is None else float(g_target)
        self.g_floor = target.recommended_g_floor if g_floor is None else float(g_floor)
        self.sll_cap = target.recommended_sll_cap if sll_cap is None else float(sll_cap)
        self.weights = weights

    def evaluate_cost(self, gain_dbi: np.ndarray) -> tuple[float, dict]:
        """多目标赋形价值函数 J(c)：
        J = w1 * L_flat(平顶偏离) + w2 * L_floor(最低增益保底) + w3 * Var_edge(边界等值线保形) + w4 * L_sll(区外旁瓣抑制)
        """
        g_in = gain_dbi[self.grid["in_idx"]]
        g_edge = gain_dbi[self.grid["edge_idx"]]
        g_out = gain_dbi[self.grid["out_idx"]]
        w1, w2, w3, w4 = self.weights

        g_min = float(np.min(g_in))
        g_max = float(np.max(g_in))
        g_mean = float(np.mean(g_in))
        edge_std = float(np.std(g_edge))

        under_tar = np.maximum(0.0, self.g_target - g_in)
        over_tar = np.maximum(0.0, g_in - (self.g_target + 1.2))
        l_flat = float(np.mean(under_tar ** 2) + 0.6 * np.mean(over_tar ** 2))
        l_floor = float(max(0.0, self.g_floor - g_min) ** 2)
        l_edge = edge_std ** 2
        l_sll = float(np.mean(np.maximum(0.0, g_out - self.sll_cap) ** 2))

        cost = w1 * l_flat + w2 * l_floor + w3 * l_edge + w4 * l_sll
        return cost, {
            "cost": cost,
            "g_min": g_min,
            "g_max": g_max,
            "g_mean": g_mean,
            "edge_std": edge_std,
            "max_sll": float(np.max(g_out)) if len(g_out) else 0.0,
        }

    def optimize(
        self,
        n_particles: int = 32,
        n_iters: int = 45,
        seed: int = 42,
        verify_po: bool = True,
        plot_path: str | None = "contour_shaping.png",
        verbose: bool = True,
    ) -> dict:
        rng = np.random.default_rng(seed)
        lam = self.feed.lam
        full_bounds = np.array([
            0.45, 0.25, 0.20, 0.15, 0.20, 0.12, 0.22, 0.10,
            0.22, 0.22, 0.22, 0.18, 0.15, 0.18,
        ]) * lam
        bounds = full_bounds[:self.dim]
        lb, ub = -bounds, bounds

        dBi_init = self.engine.evaluate_dBi(
            np.zeros(self.dim), self.grid["S_dirs"], method=self.method, n_cheb_2d=self.n_cheb_2d
        )
        _, met_init = self.evaluate_cost(dBi_init)
        if verbose:
            print(f"=== [CSP Feed + {self.method.upper()} + PSO] 赋形目标: {self.target.name} ===")
            print(f"  立体角 Ω = {self.target.solid_angle_sr:.5f} sr | G_tar = {self.g_target:.2f} dBi, "
                  f"G_floor = {self.g_floor:.2f} dBi | Zernike 维数 = {self.dim}")
            print(f"  赋形前抛物面: G_min = {met_init['g_min']:.2f} dBi, G_mean = {met_init['g_mean']:.2f} dBi, "
                  f"G_max = {met_init['g_max']:.2f} dBi, σ_edge = {met_init['edge_std']:.2f} dB")

        X = rng.uniform(lb, ub, size=(n_particles, self.dim))
        X[0] = 0.0
        seed_defocus = np.zeros(self.dim)
        seed_defocus[0] = 0.25 * lam
        seed_defocus[1] = 0.05 * lam
        seed_defocus[6] = -0.05 * lam
        X[1] = seed_defocus
        V = rng.uniform(-0.2 * (ub - lb), 0.2 * (ub - lb), size=(n_particles, self.dim))

        pbest_X = X.copy()
        pbest_val = np.full(n_particles, np.inf)
        gbest_X = X[0].copy()
        gbest_val = np.inf
        gbest_metrics = {}
        history = []

        t0 = time.perf_counter()
        n_evals = 0
        for it in range(n_iters):
            w_inertia = 0.78 - 0.38 * (it / max(n_iters - 1, 1))
            for i in range(n_particles):
                dBi = self.engine.evaluate_dBi(
                    X[i], self.grid["S_dirs"], method=self.method, n_cheb_2d=self.n_cheb_2d
                )
                n_evals += 1
                cost, met = self.evaluate_cost(dBi)
                if cost < pbest_val[i]:
                    pbest_val[i] = cost
                    pbest_X[i] = X[i].copy()
                if cost < gbest_val:
                    gbest_val = cost
                    gbest_X = X[i].copy()
                    gbest_metrics = met

            history.append({
                "iter": it,
                "best_cost": float(gbest_val),
                "g_min": gbest_metrics["g_min"],
                "edge_std": gbest_metrics["edge_std"],
            })
            if verbose and (it % 10 == 0 or it == n_iters - 1):
                print(f"  [Iter {it:02d}/{n_iters-1:02d}] J={gbest_val:.2f} | "
                      f"G_min={gbest_metrics['g_min']:.2f} dBi, "
                      f"G_mean={gbest_metrics['g_mean']:.2f} dBi, "
                      f"σ_edge={gbest_metrics['edge_std']:.2f} dB")

            if it < n_iters - 1:
                r1 = rng.random((n_particles, self.dim))
                r2 = rng.random((n_particles, self.dim))
                V = w_inertia * V + 1.65 * r1 * (pbest_X - X) + 1.65 * r2 * (gbest_X[None, :] - X)
                v_max = 0.25 * (ub - lb)
                V = np.clip(V, -v_max, v_max)
                # 吸收壁边界约束：越界粒子截断至边界且对应速度分量归零
                X_next = X + V
                hit_bound = (X_next < lb) | (X_next > ub)
                V = np.where(hit_bound, 0.0, V)
                X = np.clip(X_next, lb, ub)

        total_time = time.perf_counter() - t0
        ms_per_eval = 1e3 * total_time / max(n_evals, 1)

        result = {
            "best_coeffs": gbest_X,
            "best_metrics": gbest_metrics,
            "init_metrics": met_init,
            "history": history,
            "total_time_s": total_time,
            "time_per_eval_ms": ms_per_eval,
        }

        if verify_po:
            t_p0 = time.perf_counter()
            dBi_po = self.engine.evaluate_po_dBi(gbest_X, self.grid["S_dirs"])
            t_po = time.perf_counter() - t_p0
            _, met_po = self.evaluate_cost(dBi_po)
            dBi_gb_exact = self.engine.evaluate_dBi(gbest_X, self.grid["S_dirs"], method="gbma")
            dBi_fpo_gb = self.engine.evaluate_dBi(
                gbest_X, self.grid["S_dirs"], method="fpo_gbma", n_cheb_2d=self.n_cheb_2d
            )
            in_idx = self.grid["in_idx"]
            rms_gb_po = float(np.sqrt(np.mean((dBi_gb_exact[in_idx] - dBi_po[in_idx]) ** 2)))
            rms_fpo_gb = float(np.sqrt(np.mean((dBi_fpo_gb[in_idx] - dBi_gb_exact[in_idx]) ** 2)))
            result["po_metrics"] = met_po
            result["po_rms_in_db"] = rms_gb_po
            result["fpo_vs_gbma_rms_db"] = rms_fpo_gb
            result["po_time_s"] = t_po
            if verbose:
                print(f"  [验证] 区内 GBMA vs 数值 PO RMS = {rms_gb_po:.3f} dB | "
                      f"FPO-GBMA vs 直接 GBMA RMS = {rms_fpo_gb:.4f} dB")
                print(f"  [耗时] {self.method.upper()} 单次耗时 = {ms_per_eval:.2f} ms vs "
                      f"数值 PO 单次耗时 = {t_po*1e3:.1f} ms")

        if plot_path:
            self.plot_contour_summary(gbest_X, plot_path)
        return result

    def plot_contour_summary(self, best_coeffs: np.ndarray, path: str, n_2d: int = 61):
        """绘制赋形前抛物面、赋形后 (FPO-GBMA) 与赋形后 (数值 PO) 的二维等值线对比图并保存至 path。"""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        lim = float(np.max(np.abs(self.target.vertices_deg))) * 1.45
        th = np.linspace(-lim, lim, n_2d)
        TX, TY = np.meshgrid(th, th, indexing="xy")
        U = np.sin(np.deg2rad(TX))
        V = np.sin(np.deg2rad(TY))
        W = np.sqrt(np.maximum(1.0 - U * U - V * V, 0.0))
        S_2d = np.stack([U.ravel(), V.ravel(), W.ravel()], axis=-1)

        d_init = self.engine.evaluate_dBi(
            np.zeros(self.dim), S_2d, method=self.method, n_cheb_2d=self.n_cheb_2d
        ).reshape(n_2d, n_2d)
        d_gbma = self.engine.evaluate_dBi(
            best_coeffs, S_2d, method=self.method, n_cheb_2d=self.n_cheb_2d
        ).reshape(n_2d, n_2d)
        d_po = self.engine.evaluate_po_dBi(best_coeffs, S_2d, n_rr=75, n_ph=220).reshape(n_2d, n_2d)

        fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), constrained_layout=True)
        levels = np.arange(14, 42, 2)
        vx, vy = self.target.vertices_deg[:, 0], self.target.vertices_deg[:, 1]

        for ax, data, ttl in zip(
            axes,
            [d_init, d_gbma, d_po],
            ["(a) Unshaped Paraboloid", f"(b) Shaped ({self.method.upper()})", "(c) Shaped (Numerical PO)"],
        ):
            cf = ax.contourf(TX, TY, np.clip(data, 14.0, 41.5), levels=levels, cmap="viridis", extend="both")
            cs = ax.contour(TX, TY, data, levels=[22, 25, 27, 29], colors="white", linewidths=0.75, alpha=0.85)
            ax.clabel(cs, inline=True, fontsize=7, fmt="%d")
            ax.plot(vx, vy, "r-", lw=1.6, label="Target Territory Border")
            if self.target.cities_deg:
                cx = [p[0] for p in self.target.cities_deg.values()]
                cy = [p[1] for p in self.target.cities_deg.values()]
                ax.scatter(cx, cy, c="yellow", s=14, edgecolors="k", linewidths=0.5, zorder=5)
            ax.set_title(ttl, fontweight="bold")
            ax.set_xlabel(r"$\theta_x$ (deg, East)")
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.grid(True, ls=":", alpha=0.35, color="white")

        axes[0].set_ylabel(r"$\theta_y$ (deg, North)")
        axes[0].legend(loc="lower left", fontsize=7.5, framealpha=0.85)
        cbar = fig.colorbar(cf, ax=axes, shrink=0.92, pad=0.015)
        cbar.set_label("Directivity (dBi)")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"  [可视化] 轮廓赋形对比图已保存至: {os.path.abspath(path)}")


if __name__ == "__main__":
    # 采用本工程自研的复源点馈源 feed_csp.ComplexGaussianFeed (12 GHz, 45° 边缘锥削 -12 dB)
    feed_csp_inst = ComplexGaussianFeed(freq=30e9, edge_angle_deg=45.0, edge_taper_db=-12.0, pol_angle_deg=0.0)

    # 算例 1：7.0° × 4.4° 长方形区域平顶赋形 (输出 rect_contour_shaping.png)
    # target_rect = GeoFootprintTarget.from_rectangle(width_deg=7.0, height_deg=4.4)
    # opt_rect = PSOContourShapingOptimizer(
    #     feed_csp_inst, target_rect, F=0.6, D=1.0, offset_x=0.5, offset_y=0.0,
    #     n_beams_min=31, n_grid=25, method="fpo_gbma", n_cheb_2d=11
    # )
    # res_rect = opt_rect.optimize(
    #     n_particles=32, n_iters=45, seed=42, verify_po=True, plot_path="rect_contour_shaping.png"
    # )

    # 算例 2：105°E 静止轨道中国疆域轮廓波束赋形 (输出 contour_shaping.png)
    target_china = GeoFootprintTarget.from_china_geo(sat_lon_deg=105.0, scale=0.85)
    opt_china = PSOContourShapingOptimizer(
        feed_csp_inst, target_china, F=0.6, D=1.0, offset_x=0.5, offset_y=0.0,
        n_beams_min=80, n_grid=25, method="fpo_gbma", n_cheb_2d=11
    )
    res_china = opt_china.optimize(
        n_particles=32, n_iters=100, seed=42, verify_po=True, plot_path="contour_shaping.png"
    )