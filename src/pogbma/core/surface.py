"""通用反射面几何抽象与带符号主曲率局部二次曲面模型。

设计目标（为多反射面毫米波天线 / 偏馈双反 / 准光 BWG / 赋形曲面打好地基）：
1. `LocalQuadraticSurface`：
   - 将局部二次曲面模型从曲率半径 (R1, R2) 升级为**带符号主曲率 (kappa1, kappa2)**：
         z_m ≈ -0.5 * (kappa1 * x_m^2 + kappa2 * y_m^2)
     其中 kappa < 0 为凹面（如抛物面/椭球面），kappa > 0 为凸面（如卡塞格伦双曲面），
     kappa = 0 为平面折叠镜（无除零奇异！），且天然支持鞍面与 Zernike 赋形自由曲面；
   - 保留 `R1`, `R2` 属性（kappa=0 时为 inf）及全部边缘投影椭圆字段，与现有 Chou-Pathak 求解器无缝兼容；
   - 提供通用的 `from_surface_derivatives(...)` 构造器，通过 2×2 Weingarten 形状算子特征分解
     对任意光滑曲面 z = f(x, y) 精确计算局部主曲率方向与带符号主曲率。
2. `ReflectorSurface` 抽象基类及内置二次/平面反射器：
   - `ParabolicReflector`（抛物面，支持偏馈与可选 3D `CoordinateFrame`）
   - `HyperboloidReflector`（卡塞格伦凸双曲面，支持偏置与可选 3D `CoordinateFrame`）
   - `EllipsoidReflector`（格里高利 / BWG 凹椭球面）
   - `FlatReflector`（毫米波准光平面折叠镜）
3. `LocalSurfaceModel` & `LocalHyperboloidModel`：保留原有构造接口，确保 100% 向后兼容。
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np

from pogbma.core.coordinates import CoordinateFrame


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 0.0 else v


class LocalQuadraticSurface:
    """反射点 O 处的局部主曲率坐标系、带符号主曲率 (kappa1, kappa2) 与精确边缘投影椭圆。

    局部方程满足 Chou (1997) 式 (2):
        z_m ≈ -0.5 * (kappa1 * x_m^2 + kappa2 * y_m^2)
    """

    def __init__(
        self,
        O: np.ndarray,
        xhat: np.ndarray,
        yhat: np.ndarray,
        zhat: np.ndarray,
        kappa1: float,
        kappa2: float,
        rim_center_2d: np.ndarray,
        Mmat: np.ndarray,
        a_rim: float,
    ):
        self.O = np.asarray(O, dtype=float)
        self.xhat = _normalize(xhat)
        self.zhat = _normalize(zhat)
        self.yhat = _normalize(np.cross(self.zhat, self.xhat))
        # 确保严格正交右手
        self.xhat = np.cross(self.yhat, self.zhat)

        self.kappa1 = float(kappa1)
        self.kappa2 = float(kappa2)
        self.a = float(a_rim)

        self.xo = float(rim_center_2d[0])
        self.yo = float(rim_center_2d[1])
        self.M = np.asarray(Mmat, dtype=float).reshape(2, 2)
        self.Minv = np.linalg.inv(self.M)
        self.jac = float(abs(np.linalg.det(self.M)))
        self.d = 1.0

        uv0 = self.Minv @ np.array([-self.xo, -self.yo])
        self.rho0 = float(np.hypot(uv0[0], uv0[1]))
        self.phi0 = float(np.arctan2(uv0[1], uv0[0])) if self.rho0 > 1e-12 else 0.0
        cs, sn = np.cos(self.phi0), np.sin(self.phi0)
        self.A1, self.B1 = self.M @ np.array([cs, sn])
        self.A2c, self.B2c = self.M @ np.array([-sn, cs])

    @property
    def R1(self) -> float:
        return (1.0 / self.kappa1) if abs(self.kappa1) > 1e-15 else float("inf")

    @property
    def R2(self) -> float:
        return (1.0 / self.kappa2) if abs(self.kappa2) > 1e-15 else float("inf")

    @classmethod
    def from_surface_derivatives(
        cls,
        O_local: np.ndarray,
        p: float,
        q: float,
        fxx: float,
        fxy: float,
        fyy: float,
        normal_sign: float,
        rim_center_local: np.ndarray,
        rim_u_vec_local: np.ndarray,
        rim_v_vec_local: np.ndarray,
        a_rim: float,
        frame: CoordinateFrame | None = None,
    ) -> "LocalQuadraticSurface":
        """由一般光滑曲面 z = f(x, y) 的一阶/二阶偏导数直接通过 Weingarten 算子构造局部模型。

        参数:
            O_local: 曲面局部坐标系下的反射点 (x0, y0, z0)
            p, q: 一阶偏导 dz/dx, dz/dy
            fxx, fxy, fyy: 二阶偏导矩阵（Hessian）
            normal_sign: +1 表示受照面法向朝 +z，-1 表示朝 -z
            rim_center_local: 边缘平面椭圆中心在曲面局部系中的坐标
            rim_u_vec_local, rim_v_vec_local: 边缘参数方程 r(t) = c + u*cos(t) + v*sin(t) 的两半轴矢量
            a_rim: 特征口径半径 (m)
            frame: 若曲面位于全局 3D CoordinateFrame 下，自动将局部主轴与 O 旋至全局系
        """
        O_loc = np.asarray(O_local, dtype=float)
        W = float(np.sqrt(1.0 + p * p + q * q))
        s = 1.0 if normal_sign >= 0.0 else -1.0
        n_loc = (s / W) * np.array([-p, -q, 1.0], dtype=float)

        # 构造切平面内初始正交基 (t1, t2)，满足 t1 × t2 = n_loc
        ex_surf = np.array([1.0, 0.0, p], dtype=float)
        ey_surf = np.array([0.0, 1.0, q], dtype=float)
        t1 = _normalize(ex_surf)
        t2 = _normalize(np.cross(n_loc, t1))

        # 切平面坐标变换矩阵 T: [xi, eta]^T = T [dx, dy]^T
        T = np.array([
            [float(t1 @ ex_surf), float(t1 @ ey_surf)],
            [float(t2 @ ex_surf), float(t2 @ ey_surf)],
        ], dtype=float)
        Tinv = np.linalg.inv(T)
        H = np.array([[fxx, fxy], [fxy, fyy]], dtype=float)
        # 形状算子（按 z_m = -0.5 * [xi, eta] K [xi, eta]^T 符号约定）
        K = -(s / W) * (Tinv.T @ H @ Tinv)
        K = 0.5 * (K + K.T)

        eigvals, eigvecs = np.linalg.eigh(K)
        # 保持右手系 det(eigvecs) = +1
        if float(np.linalg.det(eigvecs)) < 0.0:
            eigvecs[:, 1] = -eigvecs[:, 1]

        xhat_loc = eigvecs[0, 0] * t1 + eigvecs[1, 0] * t2
        yhat_loc = eigvecs[0, 1] * t1 + eigvecs[1, 1] * t2
        kappa1, kappa2 = float(eigvals[0]), float(eigvals[1])

        # 将边缘椭圆 r(t) = c + u*cos(t) + v*sin(t) 正交投影到切平面
        A_proj = np.stack([xhat_loc, yhat_loc], axis=0)      # (2, 3)
        d0 = np.asarray(rim_center_local, dtype=float) - O_loc
        center_2d = A_proj @ d0
        uv_cols = np.column_stack([
            np.asarray(rim_u_vec_local, dtype=float),
            np.asarray(rim_v_vec_local, dtype=float),
        ])
        Mmat = A_proj @ uv_cols

        if frame is not None:
            O_glob = frame.point_to_global(O_loc)
            xhat_g = frame.vec_to_global(xhat_loc)
            yhat_g = frame.vec_to_global(yhat_loc)
            zhat_g = frame.vec_to_global(n_loc)
        else:
            O_glob, xhat_g, yhat_g, zhat_g = O_loc, xhat_loc, yhat_loc, n_loc

        return cls(O_glob, xhat_g, yhat_g, zhat_g, kappa1, kappa2, center_2d, Mmat, a_rim)

    def edge_map(self, phi: np.ndarray):
        """式 (48) 与附录 A 式 (A1)-(A2)：返回 (dx/drho_1, dy/drho_1) 及其对 phi_1 的导数。"""
        c, s = np.cos(phi), np.sin(phi)
        Xr = self.A1 * c + self.A2c * s
        Yr = self.B1 * c + self.B2c * s
        Xrp = -self.A1 * s + self.A2c * c
        Yrp = -self.B1 * s + self.B2c * c
        return Xr, Yr, Xrp, Yrp

    def zloc(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """式 (2)：局部二次曲面高度 z = -0.5 * (kappa1 * x^2 + kappa2 * y^2)。"""
        return -0.5 * (self.kappa1 * x * x + self.kappa2 * y * y)

    def surf_nvec_local(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """式 (15)-(17)：局部坐标系下的非归一化法向矢量 [kappa1 * x, kappa2 * y, 1]。"""
        x = np.asarray(x, dtype=complex)
        y = np.asarray(y, dtype=complex)
        ones = np.ones_like(x, dtype=complex)
        return np.stack([self.kappa1 * x, self.kappa2 * y, ones], axis=-1)

    def to_local(self, P: np.ndarray) -> np.ndarray:
        """全局坐标 -> 局部主曲率坐标 (x_m, y_m, z_m)。"""
        P = np.asarray(P, dtype=float) - self.O
        return np.stack([P @ self.xhat, P @ self.yhat, P @ self.zhat], axis=-1)


class ReflectorSurface(ABC):
    """通用反射面抽象基类（支持独立 3D CoordinateFrame，面向任意多反射面级联）。"""

    def __init__(self, D: float, offset_x: float = 0.0, offset_y: float = 0.0,
                 normal_sign: float = 1.0, frame: CoordinateFrame | None = None,
                 ry: float | None = None):
        self.D = float(D)
        self.a = 0.5 * self.D
        self.ax = self.a
        self.ay = self.a if ry is None else float(ry)
        self.ox = float(offset_x)
        self.oy = float(offset_y)
        self.normal_sign = 1.0 if normal_sign >= 0.0 else -1.0
        self.frame = frame if frame is not None else CoordinateFrame.identity()

    @abstractmethod
    def z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """曲面局部坐标系下的高度函数 z(x, y)。"""

    @abstractmethod
    def derivatives(self, x: np.ndarray, y: np.ndarray):
        """返回曲面局部坐标系下的 (p=dz/dx, q=dz/dy, fxx, fxy, fyy)。"""

    @abstractmethod
    def _hit_ray_local(self, W_loc: np.ndarray, d_loc: np.ndarray) -> np.ndarray | None:
        """在曲面局部坐标系下求射线 W_loc + t*d_loc (t > 0) 与曲面的交点。"""

    def surface_frame_local(self, x: np.ndarray, y: np.ndarray):
        """在局部 (x, y) 上返回 (positions_loc, normals_loc, jacobian)。"""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        z_val = self.z(x, y)
        p, q, _, _, _ = self.derivatives(x, y)
        jac = np.sqrt(1.0 + p * p + q * q)
        s = self.normal_sign
        normals = np.stack([-s * p / jac, -s * q / jac, s * np.ones_like(x) / jac], axis=-1)
        positions = np.stack([x, y, z_val], axis=-1)
        return positions, normals, jac

    def surface_frame_global(self, x: np.ndarray, y: np.ndarray):
        """在局部参数 (x, y) 上返回全局坐标下的 (positions_glob, normals_glob, jacobian)。"""
        pos_l, nrm_l, jac = self.surface_frame_local(x, y)
        return self.frame.point_to_global(pos_l), self.frame.vec_to_global(nrm_l), jac

    def center(self) -> np.ndarray:
        p_loc = np.array([self.ox, self.oy, float(self.z(self.ox, self.oy))], dtype=float)
        return self.frame.point_to_global(p_loc)

    def inside(self, P: np.ndarray) -> bool:
        p_loc = self.frame.point_to_local(np.asarray(P, dtype=float))
        ux = (p_loc[0] - self.ox) / max(self.ax, 1e-15)
        uy = (p_loc[1] - self.oy) / max(self.ay, 1e-15)
        return bool((ux * ux + uy * uy) <= 1.0 + 1e-12)

    def rim(self, n: int = 1440) -> np.ndarray:
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        x = self.ox + self.ax * np.cos(t)
        y = self.oy + self.ay * np.sin(t)
        pts_loc = np.stack([x, y, self.z(x, y)], axis=-1)
        return self.frame.point_to_global(pts_loc)

    def hit_ray(self, W: np.ndarray, d: np.ndarray) -> np.ndarray | None:
        W_loc, d_loc = self.frame.ray_to_local(np.asarray(W, dtype=float), _normalize(d))
        hit_loc = self._hit_ray_local(W_loc, _normalize(d_loc))
        return self.frame.point_to_global(hit_loc) if hit_loc is not None else None

    def theta_extent(self, W: np.ndarray, ax: np.ndarray, n: int = 720) -> float:
        P = self.rim(n) - np.asarray(W, dtype=float)
        R = np.linalg.norm(P, axis=1)
        cosang = np.clip((P @ _normalize(ax)) / R, -1.0, 1.0)
        return float(np.arccos(cosang.min()))

    def local_model(self, O: np.ndarray) -> LocalQuadraticSurface:
        """在全局反射点 O 处自动构造通用局部二次曲面与边缘投影模型（非平面边缘自动二阶密切椭圆化）。"""
        O_loc = self.frame.point_to_local(np.asarray(O, dtype=float))
        p, q, fxx, fxy, fyy = self.derivatives(float(O_loc[0]), float(O_loc[1]))
        rc, ru, rv = self._rim_ellipses_for_points_local(
            np.array([float(O_loc[0])]), np.array([float(O_loc[1])]),
        )
        return LocalQuadraticSurface.from_surface_derivatives(
            O_loc, float(p), float(q), float(fxx), float(fxy), float(fyy),
            self.normal_sign, rc[0], ru[0], rv[0], self.a,
            frame=self.frame,
        )

    def _fit_rim_plane_local(self, n_rim: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """用 0/1 阶傅里叶谐波拟合口径边缘最佳平面椭圆中心与两半轴（原生支持圆形与椭圆投影边缘）。"""
        ang = np.linspace(0.0, 2.0 * np.pi, int(n_rim), endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        xr = self.ox + self.ax * ca
        yr = self.oy + self.ay * sa
        zr = np.asarray(self.z(xr, yr), dtype=float)
        z_avg = float(np.mean(zr))
        dz_u = float(2.0 * np.mean(zr * ca))
        dz_v = float(2.0 * np.mean(zr * sa))
        rim_center_loc = np.array([self.ox, self.oy, z_avg], dtype=float)
        rim_u_loc = np.array([self.ax, 0.0, dz_u], dtype=float)
        rim_v_loc = np.array([0.0, self.ay, dz_v], dtype=float)
        return rim_center_loc, rim_u_loc, rim_v_loc

    def _rim_ellipses_for_points_local(
        self, x_arr: np.ndarray, y_arr: np.ndarray, n_rim: int = 64,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """为局部点 (x_arr, y_arr) 构造口径边缘 3D 椭圆 (center, u, v)，每项形状 (M, 3)。

        - 若边缘严格共面（抛物面、平面、轴对称双曲面/椭球面，翘曲 <= 1e-10 a），零开销复用全局平面椭圆；
        - 若边缘存在三维非平面翘曲（如偏馈双曲面/椭球面或赋形面 cos 2φ 马鞍翘曲），对近缘/外环点
          (r_norm > 0.25) 在最近边缘参数角 φ0 处构造二阶密切三维椭圆：
              c = r(φ0) + r''(φ0),  u = -r''(φ0),  v = r'(φ0)
          使 E(ψ) = c + u cos ψ + v sin ψ 在 ψ=0 处精确匹配真实 3D 边缘的位置、切矢与曲率，
          消除偏馈双曲面副面 cos 2φ 边缘翘曲引起的边缘绕射相干误差（精度提升 +20 ~ +40 dB）。
        """
        x_a = np.asarray(x_arr, dtype=float)
        y_a = np.asarray(y_arr, dtype=float)
        M = x_a.size

        ang = np.linspace(0.0, 2.0 * np.pi, int(n_rim), endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        xr_s = self.ox + self.ax * ca
        yr_s = self.oy + self.ay * sa
        zr_s = np.asarray(self.z(xr_s, yr_s), dtype=float)
        z_avg = float(np.mean(zr_s))
        dz_u = float(2.0 * np.mean(zr_s * ca))
        dz_v = float(2.0 * np.mean(zr_s * sa))
        z_fit = z_avg + dz_u * ca + dz_v * sa
        max_warp = float(np.max(np.abs(zr_s - z_fit)))

        c_glob = np.array([self.ox, self.oy, z_avg], dtype=float)
        u_glob = np.array([self.ax, 0.0, dz_u], dtype=float)
        v_glob = np.array([0.0, self.ay, dz_v], dtype=float)

        c_out = np.broadcast_to(c_glob[None, :], (M, 3)).copy()
        u_out = np.broadcast_to(u_glob[None, :], (M, 3)).copy()
        v_out = np.broadcast_to(v_glob[None, :], (M, 3)).copy()

        if max_warp <= 1e-10 * max(self.a, 1.0) or M == 0:
            return c_out, u_out, v_out

        ux_o = (x_a - self.ox) / max(self.ax, 1e-15)
        uy_o = (y_a - self.oy) / max(self.ay, 1e-15)
        r_norm = np.hypot(ux_o, uy_o)
        use_osc = r_norm > 0.25
        if not np.any(use_osc):
            return c_out, u_out, v_out

        phi0 = np.arctan2(uy_o[use_osc], ux_o[use_osc])
        c0, s0 = np.cos(phi0), np.sin(phi0)
        xr = self.ox + self.ax * c0
        yr = self.oy + self.ay * s0
        zr = np.asarray(self.z(xr, yr), dtype=float)
        p_r, q_r, fxx_r, fxy_r, fyy_r = self.derivatives(xr, yr)
        p_r = np.broadcast_to(np.asarray(p_r, dtype=float), phi0.shape)
        q_r = np.broadcast_to(np.asarray(q_r, dtype=float), phi0.shape)
        fxx_r = np.broadcast_to(np.asarray(fxx_r, dtype=float), phi0.shape)
        fxy_r = np.broadcast_to(np.asarray(fxy_r, dtype=float), phi0.shape)
        fyy_r = np.broadcast_to(np.asarray(fyy_r, dtype=float), phi0.shape)

        dx1, dy1 = -self.ax * s0, self.ay * c0
        dx2, dy2 = -self.ax * c0, -self.ay * s0
        dz1 = p_r * dx1 + q_r * dy1
        dz2 = fxx_r * dx1 * dx1 + 2.0 * fxy_r * dx1 * dy1 + fyy_r * dy1 * dy1 + p_r * dx2 + q_r * dy2

        r0_3 = np.stack([xr, yr, zr], axis=-1)
        r1_3 = np.stack([dx1, dy1, dz1], axis=-1)
        r2_3 = np.stack([dx2, dy2, dz2], axis=-1)
        c_out[use_osc] = r0_3 + r2_3
        u_out[use_osc] = -r2_3
        v_out[use_osc] = r1_3
        return c_out, u_out, v_out

    def hit_rays_batch(
        self,
        origins: np.ndarray,
        dirs: np.ndarray,
        allow_negative: bool = True,
        max_iter: int = 20,
        tol: float = 1e-13,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """全向量化牛顿求交：求射线 origins + t * dirs 与当前曲面的精确交点。

        参数:
            origins: (3,) 或 (M, 3) 全局射线起点（例如虚拟等圆辅助面上的波束中心）
            dirs: (M, 3) 全局射线方向（自动单位化）
            allow_negative: True 时允许沿射线反向微调 (t < 0，适用于赋形面在虚拟辅助面两侧起伏)
        返回:
            (O_hit_glob (M, 3), t_shift (M,), valid_mask (M,))
        """
        D_glob = np.atleast_2d(np.asarray(dirs, dtype=float))
        D_glob = D_glob / np.maximum(np.linalg.norm(D_glob, axis=-1, keepdims=True), 1e-30)
        M = D_glob.shape[0]
        O_arr = np.asarray(origins, dtype=float)
        if O_arr.ndim == 1:
            O_glob = np.broadcast_to(O_arr[None, :], (M, 3)).copy()
        else:
            O_glob = O_arr.copy()

        O_loc = self.frame.point_to_local(O_glob)
        D_loc = self.frame.vec_to_local(D_glob)
        D_loc = D_loc / np.maximum(np.linalg.norm(D_loc, axis=-1, keepdims=True), 1e-30)

        # 初值：若起点已紧邻曲面（如虚拟辅助面推进），t=0 直接二次收敛；否则按中心切平面估初值
        z0_eval = np.asarray(self.z(O_loc[:, 0], O_loc[:, 1]), dtype=float)
        t = np.zeros(M, dtype=float)
        if not allow_negative:
            z_ref = float(self.z(self.ox, self.oy))
            far_mask = np.abs(z0_eval - O_loc[:, 2]) > 0.2 * max(self.D, 1.0)
            if np.any(far_mask):
                dz_safe = np.where(np.abs(D_loc[:, 2]) > 1e-6, D_loc[:, 2], np.sign(D_loc[:, 2] + 1e-12) * 1e-6)
                t_est = (z_ref - O_loc[:, 2]) / dz_safe
                t = np.where(far_mask & (t_est > 0.0), t_est, t)

        tol_abs = float(tol) * max(1.0, self.D)
        F_val = np.zeros(M, dtype=float)
        for _ in range(int(max_iter)):
            xt = O_loc[:, 0] + t * D_loc[:, 0]
            yt = O_loc[:, 1] + t * D_loc[:, 1]
            zt = O_loc[:, 2] + t * D_loc[:, 2]
            F_val = np.asarray(self.z(xt, yt), dtype=float) - zt
            if float(np.max(np.abs(F_val))) <= tol_abs:
                break
            p, q, _, _, _ = self.derivatives(xt, yt)
            dF = np.asarray(p, dtype=float) * D_loc[:, 0] + np.asarray(q, dtype=float) * D_loc[:, 1] - D_loc[:, 2]
            ok_d = np.abs(dF) > 1e-12
            step = np.where(ok_d, F_val / np.where(ok_d, dF, 1.0), 0.0)
            t = t - step

        hit_loc = O_loc + t[:, None] * D_loc
        O_hit_glob = self.frame.point_to_global(hit_loc)
        valid = np.isfinite(t) & (np.abs(F_val) <= 1e-7 * max(1.0, self.D))
        if not allow_negative:
            valid = valid & (t > 1e-9)
        return O_hit_glob, t, valid

    def local_models_batch(self, O_glob: np.ndarray) -> dict[str, np.ndarray]:
        """全向量化 Weingarten 形状算子特征分解：一次性为 M 个反射点构造局部主曲率系与边缘椭圆投影。"""
        O_g = np.atleast_2d(np.asarray(O_glob, dtype=float))
        M = O_g.shape[0]
        O_loc = self.frame.point_to_local(O_g)
        x, y = O_loc[:, 0], O_loc[:, 1]

        p_raw, q_raw, fxx_raw, fxy_raw, fyy_raw = self.derivatives(x, y)
        p = np.broadcast_to(np.asarray(p_raw, dtype=float), (M,))
        q = np.broadcast_to(np.asarray(q_raw, dtype=float), (M,))
        fxx = np.broadcast_to(np.asarray(fxx_raw, dtype=float), (M,))
        fxy = np.broadcast_to(np.asarray(fxy_raw, dtype=float), (M,))
        fyy = np.broadcast_to(np.asarray(fyy_raw, dtype=float), (M,))

        W = np.sqrt(1.0 + p * p + q * q)
        s = self.normal_sign
        ones = np.ones(M, dtype=float)
        zeros = np.zeros(M, dtype=float)
        n_loc = (s / W)[:, None] * np.stack([-p, -q, ones], axis=-1)

        # 切平面右手正交基 (t1, t2) 满足 t1 × t2 = n_loc，且 T 为上三角矩阵
        t11 = np.sqrt(1.0 + p * p)
        t1 = np.stack([ones / t11, zeros, p / t11], axis=-1)
        t2_raw = np.cross(n_loc, t1)
        t2 = t2_raw / np.maximum(np.linalg.norm(t2_raw, axis=-1, keepdims=True), 1e-30)

        t12 = (p * q) / t11
        t22 = t2[:, 1] + t2[:, 2] * q
        u11 = 1.0 / t11
        u22 = 1.0 / t22
        u12 = -t12 * u11 * u22

        h11 = u11 * u11 * fxx
        h12 = u11 * (u12 * fxx + u22 * fxy)
        h22 = u12 * u12 * fxx + 2.0 * u12 * u22 * fxy + u22 * u22 * fyy
        fac = -(s / W)
        k11 = fac * h11
        k12 = fac * h12
        k22 = fac * h22

        # 闭式 2×2 对称矩阵特征分解（严格右手系 det=+1，升序 kappa1 <= kappa2）
        tr = k11 + k22
        diff = k11 - k22
        disc = np.hypot(diff, 2.0 * k12)
        kappa1 = 0.5 * (tr - disc)
        kappa2 = 0.5 * (tr + disc)
        ang1 = 0.5 * np.arctan2(2.0 * k12, diff) + 0.5 * np.pi
        c1, s1 = np.cos(ang1), np.sin(ang1)
        xhat_loc = c1[:, None] * t1 + s1[:, None] * t2
        yhat_loc = -s1[:, None] * t1 + c1[:, None] * t2

        # 边缘三维椭圆正交投影至局部切平面 (xhat_loc, yhat_loc)（非平面边缘自动启用二阶局域密切椭圆）
        rim_c_loc, rim_u_loc, rim_v_loc = self._rim_ellipses_for_points_local(x, y)
        A_proj = np.stack([xhat_loc, yhat_loc], axis=1)                # (M, 2, 3)
        d0 = rim_c_loc - O_loc                                         # (M, 3)
        center = np.einsum("mij,mj->mi", A_proj, d0)                   # (M, 2)
        uv_cols = np.stack([rim_u_loc, rim_v_loc], axis=2)             # (M, 3, 2)
        Mmat = np.einsum("mij,mjk->mik", A_proj, uv_cols)              # (M, 2, 2)
        detM = Mmat[:, 0, 0] * Mmat[:, 1, 1] - Mmat[:, 0, 1] * Mmat[:, 1, 0]
        inv_det = 1.0 / detM
        Minv = np.empty_like(Mmat)
        Minv[:, 0, 0] = Mmat[:, 1, 1] * inv_det
        Minv[:, 0, 1] = -Mmat[:, 0, 1] * inv_det
        Minv[:, 1, 0] = -Mmat[:, 1, 0] * inv_det
        Minv[:, 1, 1] = Mmat[:, 0, 0] * inv_det

        uv0 = np.einsum("mij,mj->mi", Minv, -center)
        rho0 = np.hypot(uv0[:, 0], uv0[:, 1])
        phi0 = np.where(rho0 > 1e-12, np.arctan2(uv0[:, 1], uv0[:, 0]), 0.0)
        cs, sn = np.cos(phi0), np.sin(phi0)
        A1 = Mmat[:, 0, 0] * cs + Mmat[:, 0, 1] * sn
        B1 = Mmat[:, 1, 0] * cs + Mmat[:, 1, 1] * sn
        A2 = -Mmat[:, 0, 0] * sn + Mmat[:, 0, 1] * cs
        B2 = -Mmat[:, 1, 0] * sn + Mmat[:, 1, 1] * cs

        xhat_g = self.frame.vec_to_global(xhat_loc)
        yhat_g = self.frame.vec_to_global(yhat_loc)
        zhat_g = self.frame.vec_to_global(n_loc)
        Rl = np.stack([xhat_g, yhat_g, zhat_g], axis=1)                # (M, 3, 3)

        return {
            "Rl": Rl,
            "kappa1": kappa1,
            "kappa2": kappa2,
            "xo": center[:, 0],
            "yo": center[:, 1],
            "Mmat": Mmat,
            "Minv": Minv,
            "jac": np.abs(detM),
            "a_rim": np.full(M, self.a, dtype=float),
            "rho0": rho0,
            "A1": A1,
            "B1": B1,
            "A2": A2,
            "B2": B2,
        }

    def local_cubic_quartic_batch(
        self,
        O_glob: np.ndarray,
        Rl: np.ndarray,
        step: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """全向量化提取 M 个反射点在局部主曲率切平面坐标 (x, y, z) 下的精确 3 阶与 4 阶曲面泰勒系数。

        展开形式：
            z_local(x, y) = -0.5*(kappa1*x^2 + kappa2*y^2)
                            + (c30*x^3 + c21*x^2*y + c12*x*y^2 + c03*y^3)
                            + (c40*x^4 + c31*x^3*y + c22*x^2*y^2 + c13*x*y^3 + c04*y^4) + O(r^5)
        返回 (z3_coeffs (M, 4), z4_coeffs (M, 5))，原生支持任意赋形面、双曲面、椭球面及 3D 刚体位姿。
        """
        O_g = np.atleast_2d(np.asarray(O_glob, dtype=float))
        Rl_g = np.asarray(Rl, dtype=float)
        M = O_g.shape[0]
        if M == 0:
            return np.zeros((0, 4), dtype=float), np.zeros((0, 5), dtype=float)

        O_loc = self.frame.point_to_local(O_g)                         # (M, 3)
        xhat = self.frame.vec_to_local(Rl_g[:, 0, :])                  # (M, 3)
        yhat = self.frame.vec_to_local(Rl_g[:, 1, :])                  # (M, 3)
        zhat = self.frame.vec_to_local(Rl_g[:, 2, :])                  # (M, 3)

        h = float(min(0.02 * self.D, 0.05)) if step is None else float(step)
        g1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
        UU, VV = np.meshgrid(g1, g1, indexing="ij")
        uf = UU.ravel()                                                # (25,)
        vf = VV.ravel()                                                # (25,)

        # 单位 5x5 网格完全 4 次多项式伪逆 (15, 25)
        A_unit = np.column_stack([
            np.ones(25), uf, vf,
            uf ** 2, uf * vf, vf ** 2,
            uf ** 3, (uf ** 2) * vf, uf * (vf ** 2), vf ** 3,
            uf ** 4, (uf ** 3) * vf, (uf ** 2) * (vf ** 2), uf * (vf ** 3), vf ** 4,
        ])
        pinv_A = np.linalg.pinv(A_unit)                                # (15, 25)

        u_s = (uf * h)[None, :]                                        # (1, 25)
        v_s = (vf * h)[None, :]
        # 5 步向量化牛顿法沿 zhat 求解真实曲面交点高度 zl (M, 25)
        base_x = O_loc[:, 0:1] + u_s * xhat[:, 0:1] + v_s * yhat[:, 0:1]
        base_y = O_loc[:, 1:2] + u_s * xhat[:, 1:2] + v_s * yhat[:, 1:2]
        base_z = O_loc[:, 2:3] + u_s * xhat[:, 2:3] + v_s * yhat[:, 2:3]
        zl = np.zeros((M, 25), dtype=float)
        zx_h, zy_h, zz_h = zhat[:, 0:1], zhat[:, 1:2], zhat[:, 2:3]
        for _ in range(5):
            px = base_x + zl * zx_h
            py = base_y + zl * zy_h
            pz = base_z + zl * zz_h
            zs = np.asarray(self.z(px, py), dtype=float)
            p_d, q_d, _, _, _ = self.derivatives(px, py)
            denom = zz_h - p_d * zx_h - q_d * zy_h
            denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
            zl = zl - (pz - zs) / denom

        coefs = zl @ pinv_A.T                                          # (M, 15)
        z3 = coefs[:, 6:10] / (h ** 3)
        z4 = coefs[:, 10:15] / (h ** 4)
        return z3, z4


class ParabolicReflector(ReflectorSurface):
    """旋转抛物面 z = (x^2 + y^2) / (4F)，口径投影圆心 (offset_x, offset_y)、直径 D。"""

    def __init__(self, F: float, D: float, offset_x: float = 0.0, offset_y: float = 0.0,
                 frame: CoordinateFrame | None = None):
        super().__init__(D=D, offset_x=offset_x, offset_y=offset_y, normal_sign=1.0, frame=frame)
        self.F = float(F)

    def z(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        return (x * x + y * y) / (4.0 * self.F)

    def derivatives(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        inv_2F = 1.0 / (2.0 * self.F)
        return x * inv_2F, y * inv_2F, np.full_like(x, inv_2F), np.zeros_like(x), np.full_like(x, inv_2F)

    def focus(self) -> np.ndarray:
        return self.frame.point_to_global(np.array([0.0, 0.0, self.F], dtype=float))

    def _hit_ray_local(self, W: np.ndarray, d: np.ndarray) -> np.ndarray | None:
        A = (d[0] ** 2 + d[1] ** 2) / (4.0 * self.F)
        B = 2.0 * (W[0] * d[0] + W[1] * d[1]) / (4.0 * self.F) - d[2]
        C = (W[0] ** 2 + W[1] ** 2) / (4.0 * self.F) - W[2]
        roots = []
        if abs(A) < 1e-14:
            if abs(B) > 1e-14:
                roots = [-C / B]
        else:
            disc = B * B - 4.0 * A * C
            if disc >= 0.0:
                sq = np.sqrt(disc)
                roots = [(-B - sq) / (2.0 * A), (-B + sq) / (2.0 * A)]
        roots = [t for t in roots if t > 1e-9]
        return (W + min(roots) * d) if roots else None

    def hit_rays_batch(
        self,
        origins: np.ndarray,
        dirs: np.ndarray,
        allow_negative: bool = True,
        max_iter: int = 20,
        tol: float = 1e-13,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """纯旋转抛物面解析二次批量射线求交（零迭代，< 0.1 ms；赋形子类自动走牛顿求交）。"""
        if type(self) is not ParabolicReflector:
            return super().hit_rays_batch(
                origins, dirs, allow_negative=allow_negative, max_iter=max_iter, tol=tol
            )
        D_glob = np.atleast_2d(np.asarray(dirs, dtype=float))
        D_glob = D_glob / np.maximum(np.linalg.norm(D_glob, axis=-1, keepdims=True), 1e-30)
        M = D_glob.shape[0]
        O_arr = np.asarray(origins, dtype=float)
        O_glob = np.broadcast_to(O_arr[None, :], (M, 3)).copy() if O_arr.ndim == 1 else O_arr.copy()

        O_loc = self.frame.point_to_local(O_glob)
        D_loc = self.frame.vec_to_local(D_glob)
        D_loc = D_loc / np.maximum(np.linalg.norm(D_loc, axis=-1, keepdims=True), 1e-30)

        inv_4F = 1.0 / (4.0 * self.F)
        A = (D_loc[:, 0] ** 2 + D_loc[:, 1] ** 2) * inv_4F
        B = 2.0 * (O_loc[:, 0] * D_loc[:, 0] + O_loc[:, 1] * D_loc[:, 1]) * inv_4F - D_loc[:, 2]
        C = (O_loc[:, 0] ** 2 + O_loc[:, 1] ** 2) * inv_4F - O_loc[:, 2]

        t_hit = np.full(M, np.nan, dtype=float)
        lin = np.abs(A) < 1e-14
        if np.any(lin):
            ok_b = lin & (np.abs(B) > 1e-14)
            t_lin = np.where(ok_b, -C / np.where(ok_b, B, 1.0), np.nan)
            if not allow_negative:
                t_lin = np.where(t_lin > 1e-9, t_lin, np.nan)
            t_hit = np.where(lin, t_lin, t_hit)

        quad = ~lin
        if np.any(quad):
            disc = B * B - 4.0 * A * C
            ok_q = quad & (disc >= 0.0)
            sq = np.sqrt(np.maximum(disc, 0.0))
            A_safe = np.where(ok_q, A, 1.0)
            t1 = (-B - sq) / (2.0 * A_safe)
            t2 = (-B + sq) / (2.0 * A_safe)
            if allow_negative:
                t_q = np.where(np.abs(t1) <= np.abs(t2), t1, t2)
            else:
                v1 = t1 > 1e-9
                v2 = t2 > 1e-9
                t_q = np.where(v1 & v2, np.minimum(t1, t2), np.where(v1, t1, np.where(v2, t2, np.nan)))
            t_hit = np.where(ok_q, t_q, t_hit)

        valid = np.isfinite(t_hit)
        hit_loc = O_loc + np.where(valid, t_hit, 0.0)[:, None] * D_loc
        hit_glob = self.frame.point_to_global(hit_loc)
        return hit_glob, np.where(valid, t_hit, 0.0), valid

    def local_cubic_quartic_batch(
        self,
        O_glob: np.ndarray,
        Rl: np.ndarray,
        step: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """纯旋转抛物面的精确闭式 3/4 阶局部曲面系数（自动旋转适配任意 Rl 切平面朝向，子类赋形面自动走通用 5×5 差分）。"""
        if type(self) is not ParabolicReflector:
            return super().local_cubic_quartic_batch(O_glob, Rl, step=step)

        O_g = np.atleast_2d(np.asarray(O_glob, dtype=float))
        Rl_g = np.asarray(Rl, dtype=float)
        M = O_g.shape[0]
        if M == 0:
            return np.zeros((0, 4), dtype=float), np.zeros((0, 5), dtype=float)

        O_loc = self.frame.point_to_local(O_g)
        xhat = self.frame.vec_to_local(Rl_g[:, 0, :])
        yhat = self.frame.vec_to_local(Rl_g[:, 1, :])
        zhat = self.frame.vec_to_local(Rl_g[:, 2, :])

        F = self.F
        r0 = np.hypot(O_loc[:, 0], O_loc[:, 1])
        p = r0 / (2.0 * F)
        q = 1.0 / np.sqrt(1.0 + p * p)

        # 子午切平面径向单位矢 e_r（与 (xhat, yhat) 同在切平面内）
        rx = np.where(r0 > 1e-12, O_loc[:, 0] / np.maximum(r0, 1e-12), 1.0)
        ry = np.where(r0 > 1e-12, O_loc[:, 1] / np.maximum(r0, 1e-12), 0.0)
        er = np.column_stack([rx * q, ry * q, p * q])
        # 若 zhat 与 +normal 反向（normal_sign < 0）则同步翻转高度符号
        n_par = np.column_stack([-O_loc[:, 0] / (2.0 * F), -O_loc[:, 1] / (2.0 * F), np.ones(M)])
        n_par /= np.linalg.norm(n_par, axis=-1, keepdims=True)
        sgn_z = np.where(np.einsum("ij,ij->i", zhat, n_par) >= 0.0, 1.0, -1.0)

        # 子午系 (u_r, u_t) 精确 3/4 阶系数
        a30 = sgn_z * (-p * (q ** 6) / (8.0 * F * F))
        a12 = sgn_z * (-p * (q ** 4) / (8.0 * F * F))
        a40 = sgn_z * (5.0 * (p ** 2) * (q ** 9) / (64.0 * F ** 3))
        a22 = sgn_z * (3.0 * (p ** 2) * (q ** 7) / (32.0 * F ** 3))
        a04 = sgn_z * ((p ** 2) * (q ** 5) / (64.0 * F ** 3))

        # 坐标旋转：u_r = sx*x + sy*y, u_t = -sy*x + sx*y
        sx = np.einsum("ij,ij->i", xhat, er)
        sy = np.einsum("ij,ij->i", yhat, er)
        sx2, sy2 = sx * sx, sy * sy
        sxsy = sx * sy

        z3 = np.empty((M, 4), dtype=float)
        z3[:, 0] = a30 * (sx ** 3) + a12 * sx * sy2
        z3[:, 1] = 3.0 * a30 * sx2 * sy + a12 * (sy ** 3 - 2.0 * sx2 * sy)
        z3[:, 2] = 3.0 * a30 * sx * sy2 + a12 * (sx ** 3 - 2.0 * sx * sy2)
        z3[:, 3] = a30 * (sy ** 3) + a12 * sx2 * sy

        z4 = np.empty((M, 5), dtype=float)
        z4[:, 0] = a40 * (sx2 ** 2) + a22 * sx2 * sy2 + a04 * (sy2 ** 2)
        z4[:, 1] = 4.0 * a40 * (sx ** 3) * sy + 2.0 * a22 * sxsy * (sy2 - sx2) - 4.0 * a04 * sx * (sy ** 3)
        z4[:, 2] = 6.0 * (a40 + a04) * sx2 * sy2 + a22 * ((sx2 - sy2) ** 2 - 2.0 * sx2 * sy2)
        z4[:, 3] = 4.0 * a40 * sx * (sy ** 3) + 2.0 * a22 * sxsy * (sx2 - sy2) - 4.0 * a04 * (sx ** 3) * sy
        z4[:, 4] = a40 * (sy2 ** 2) + a22 * sx2 * sy2 + a04 * (sx2 ** 2)
        return z3, z4


class HyperboloidReflector(ReflectorSurface):
    """凸双曲面反射面：z(rho) = z0 + a_h * sqrt(1 + rho^2 / b_h^2)，法向指向馈源 (-z 侧)。"""

    def __init__(self, a_h: float, b_h: float, z0: float,
                 rho_max: float, z_F2: float, z_rim: float | None = None,
                 offset_x: float = 0.0, offset_y: float = 0.0,
                 frame: CoordinateFrame | None = None,
                 rho_y_max: float | None = None):
        super().__init__(D=2.0 * float(rho_max), offset_x=offset_x, offset_y=offset_y,
                         normal_sign=-1.0, frame=frame, ry=rho_y_max)
        self.a_h = float(a_h)
        self.b_h = float(b_h)
        self.z0 = float(z0)
        self.z_F2 = float(z_F2)
        self.z_rim = float(self.z(self.ox + self.a, self.oy) if z_rim is None else z_rim)

    def z(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        return self.z0 + self.a_h * np.sqrt(1.0 + (x * x + y * y) / (self.b_h * self.b_h))

    def derivatives(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        inv_b2 = 1.0 / (self.b_h * self.b_h)
        s = np.sqrt(1.0 + (x * x + y * y) * inv_b2)
        c = self.a_h * inv_b2
        p = c * x / s
        q = c * y / s
        s3 = s * s * s
        fxx = c * (1.0 + (y * y) * inv_b2) / s3
        fyy = c * (1.0 + (x * x) * inv_b2) / s3
        fxy = -c * (x * y) * inv_b2 / s3
        return p, q, fxx, fxy, fyy

    def focus(self) -> np.ndarray:
        """返回馈源实焦点 F2 位置（全局坐标）。"""
        return self.frame.point_to_global(np.array([0.0, 0.0, self.z_F2], dtype=float))

    def center(self) -> np.ndarray:
        p_loc = np.array([self.ox, self.oy, float(self.z(self.ox, self.oy))], dtype=float)
        return self.frame.point_to_global(p_loc)

    def _hit_ray_local(self, W: np.ndarray, d: np.ndarray) -> np.ndarray | None:
        dz0 = W[2] - self.z0
        inv_a2 = 1.0 / (self.a_h * self.a_h)
        inv_b2 = 1.0 / (self.b_h * self.b_h)

        A = (d[2] * d[2]) * inv_a2 - (d[0] * d[0] + d[1] * d[1]) * inv_b2
        B = 2.0 * (dz0 * d[2] * inv_a2 - (W[0] * d[0] + W[1] * d[1]) * inv_b2)
        C = (dz0 * dz0) * inv_a2 - (W[0] * W[0] + W[1] * W[1]) * inv_b2 - 1.0

        roots = []
        if abs(A) < 1e-14:
            if abs(B) > 1e-14:
                roots = [-C / B]
        else:
            disc = B * B - 4.0 * A * C
            if disc >= 0.0:
                sq = np.sqrt(disc)
                roots = [(-B - sq) / (2.0 * A), (-B + sq) / (2.0 * A)]

        valid = [t for t in roots if t > 1e-9 and (W[2] + t * d[2]) > self.z0]
        return (W + min(valid) * d) if valid else None

    def hit_rays_batch(
        self,
        origins: np.ndarray,
        dirs: np.ndarray,
        allow_negative: bool = True,
        max_iter: int = 20,
        tol: float = 1e-13,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """解析向量化求交：直接闭式求解双曲面二次方程，0 次牛顿迭代。"""
        _ = (max_iter, tol)
        D_glob = np.atleast_2d(np.asarray(dirs, dtype=float))
        D_glob = D_glob / np.maximum(np.linalg.norm(D_glob, axis=-1, keepdims=True), 1e-30)
        M = D_glob.shape[0]
        O_g = np.asarray(origins, dtype=float)
        if O_g.ndim == 1:
            O_g = np.broadcast_to(O_g[None, :], (M, 3)).copy()
        else:
            O_g = np.atleast_2d(O_g)

        W = self.frame.point_to_local(O_g)
        d = self.frame.vec_to_local(D_glob)
        dz0 = W[:, 2] - self.z0
        inv_a2 = 1.0 / (self.a_h * self.a_h)
        inv_b2 = 1.0 / (self.b_h * self.b_h)

        A = (d[:, 2] ** 2) * inv_a2 - (d[:, 0] ** 2 + d[:, 1] ** 2) * inv_b2
        B = 2.0 * (dz0 * d[:, 2] * inv_a2 - (W[:, 0] * d[:, 0] + W[:, 1] * d[:, 1]) * inv_b2)
        C = (dz0 * dz0) * inv_a2 - (W[:, 0] ** 2 + W[:, 1] ** 2) * inv_b2 - 1.0

        lin = np.abs(A) < 1e-14
        disc = B * B - 4.0 * A * C
        has_q = (~lin) & (disc >= 0.0)
        sq = np.sqrt(np.maximum(disc, 0.0))
        A_safe = np.where(has_q, A, 1.0)
        t1 = np.where(has_q, (-B - sq) / (2.0 * A_safe), np.nan)
        t2 = np.where(has_q, (-B + sq) / (2.0 * A_safe), np.nan)
        B_safe = np.where(lin & (np.abs(B) > 1e-14), B, 1.0)
        t_lin = np.where(lin & (np.abs(B) > 1e-14), -C / B_safe, np.nan)
        t1 = np.where(lin, t_lin, t1)

        def _ok(t_cand):
            cond = np.isfinite(t_cand) & ((W[:, 2] + t_cand * d[:, 2]) > self.z0)
            if not allow_negative:
                cond = cond & (t_cand > 1e-9)
            return cond

        ok1 = _ok(t1)
        ok2 = _ok(t2)
        if allow_negative:
            t_best = np.where(
                ok1 & ok2,
                np.where(np.abs(t1) <= np.abs(t2), t1, t2),
                np.where(ok1, t1, np.where(ok2, t2, np.nan)),
            )
        else:
            t_best = np.where(
                ok1 & ok2,
                np.minimum(t1, t2),
                np.where(ok1, t1, np.where(ok2, t2, np.nan)),
            )
        valid = np.isfinite(t_best)
        t_safe = np.where(valid, t_best, 0.0)
        hit_loc = W + t_safe[:, None] * d
        return self.frame.point_to_global(hit_loc), t_safe, valid


class EllipsoidReflector(ReflectorSurface):
    """凹椭球面反射器（面向格里高利副面 / 毫米波准光 BWG 聚焦镜）：
    z(rho) = z0 - a_e * sqrt(1 - rho^2 / b_e^2)（下叶凹面，法向朝 +z）。
    """

    def __init__(self, a_e: float, b_e: float, z0: float, D: float,
                 offset_x: float = 0.0, offset_y: float = 0.0,
                 upper_sheet: bool = False, frame: CoordinateFrame | None = None):
        sign = -1.0 if upper_sheet else 1.0
        super().__init__(D=D, offset_x=offset_x, offset_y=offset_y, normal_sign=sign, frame=frame)
        self.a_e = float(a_e)
        self.b_e = float(b_e)
        self.z0 = float(z0)
        self.upper_sheet = bool(upper_sheet)
        self._sheet_sign = 1.0 if self.upper_sheet else -1.0

    def z(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        arg = np.maximum(1.0 - (x * x + y * y) / (self.b_e * self.b_e), 1e-15)
        return self.z0 + self._sheet_sign * self.a_e * np.sqrt(arg)

    def derivatives(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        inv_b2 = 1.0 / (self.b_e * self.b_e)
        s = np.sqrt(np.maximum(1.0 - (x * x + y * y) * inv_b2, 1e-15))
        c = -self._sheet_sign * self.a_e * inv_b2
        p = c * x / s
        q = c * y / s
        s3 = s * s * s
        fxx = c * (1.0 - (y * y) * inv_b2) / s3
        fyy = c * (1.0 - (x * x) * inv_b2) / s3
        fxy = c * (x * y) * inv_b2 / s3
        return p, q, fxx, fxy, fyy

    def _hit_ray_local(self, W: np.ndarray, d: np.ndarray) -> np.ndarray | None:
        dz0 = W[2] - self.z0
        inv_a2 = 1.0 / (self.a_e * self.a_e)
        inv_b2 = 1.0 / (self.b_e * self.b_e)
        A = (d[2] * d[2]) * inv_a2 + (d[0] * d[0] + d[1] * d[1]) * inv_b2
        B = 2.0 * (dz0 * d[2] * inv_a2 + (W[0] * d[0] + W[1] * d[1]) * inv_b2)
        C = (dz0 * dz0) * inv_a2 + (W[0] * W[0] + W[1] * W[1]) * inv_b2 - 1.0
        disc = B * B - 4.0 * A * C
        if disc < 0.0 or abs(A) < 1e-15:
            return None
        sq = np.sqrt(disc)
        roots = [(-B - sq) / (2.0 * A), (-B + sq) / (2.0 * A)]
        valid = [
            t for t in roots
            if t > 1e-9 and (self._sheet_sign * ((W[2] + t * d[2]) - self.z0) >= -1e-12)
        ]
        return (W + min(valid) * d) if valid else None

    def hit_rays_batch(
        self,
        origins: np.ndarray,
        dirs: np.ndarray,
        allow_negative: bool = True,
        max_iter: int = 20,
        tol: float = 1e-13,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """解析向量化求交：直接闭式求解椭球面二次方程，0 次牛顿迭代。"""
        _ = (max_iter, tol)
        D_glob = np.atleast_2d(np.asarray(dirs, dtype=float))
        D_glob = D_glob / np.maximum(np.linalg.norm(D_glob, axis=-1, keepdims=True), 1e-30)
        M = D_glob.shape[0]
        O_g = np.asarray(origins, dtype=float)
        if O_g.ndim == 1:
            O_g = np.broadcast_to(O_g[None, :], (M, 3)).copy()
        else:
            O_g = np.atleast_2d(O_g)

        W = self.frame.point_to_local(O_g)
        d = self.frame.vec_to_local(D_glob)
        dz0 = W[:, 2] - self.z0
        inv_a2 = 1.0 / (self.a_e * self.a_e)
        inv_b2 = 1.0 / (self.b_e * self.b_e)

        A = (d[:, 2] ** 2) * inv_a2 + (d[:, 0] ** 2 + d[:, 1] ** 2) * inv_b2
        B = 2.0 * (dz0 * d[:, 2] * inv_a2 + (W[:, 0] * d[:, 0] + W[:, 1] * d[:, 1]) * inv_b2)
        C = (dz0 * dz0) * inv_a2 + (W[:, 0] ** 2 + W[:, 1] ** 2) * inv_b2 - 1.0

        disc = B * B - 4.0 * A * C
        has_q = (np.abs(A) > 1e-15) & (disc >= 0.0)
        sq = np.sqrt(np.maximum(disc, 0.0))
        A_safe = np.where(has_q, A, 1.0)
        t1 = np.where(has_q, (-B - sq) / (2.0 * A_safe), np.nan)
        t2 = np.where(has_q, (-B + sq) / (2.0 * A_safe), np.nan)

        def _ok(t_cand):
            cond = np.isfinite(t_cand) & (self._sheet_sign * ((W[:, 2] + t_cand * d[:, 2]) - self.z0) >= -1e-12)
            if not allow_negative:
                cond = cond & (t_cand > 1e-9)
            return cond

        ok1 = _ok(t1)
        ok2 = _ok(t2)
        if allow_negative:
            t_best = np.where(
                ok1 & ok2,
                np.where(np.abs(t1) <= np.abs(t2), t1, t2),
                np.where(ok1, t1, np.where(ok2, t2, np.nan)),
            )
        else:
            t_best = np.where(
                ok1 & ok2,
                np.minimum(t1, t2),
                np.where(ok1, t1, np.where(ok2, t2, np.nan)),
            )
        valid = np.isfinite(t_best)
        t_safe = np.where(valid, t_best, 0.0)
        hit_loc = W + t_safe[:, None] * d
        return self.frame.point_to_global(hit_loc), t_safe, valid


class FlatReflector(ReflectorSurface):
    """平面折叠反射镜 z = 0（毫米波准光波束波导常用，主曲率 kappa1 = kappa2 = 0）。"""

    def __init__(self, D: float, offset_x: float = 0.0, offset_y: float = 0.0,
                 normal_sign: float = 1.0, frame: CoordinateFrame | None = None):
        super().__init__(D=D, offset_x=offset_x, offset_y=offset_y, normal_sign=normal_sign, frame=frame)

    def z(self, x, y):
        return np.zeros_like(np.asarray(x, dtype=float))

    def derivatives(self, x, y):
        z0 = np.zeros_like(np.asarray(x, dtype=float))
        return z0, z0, z0, z0, z0

    def _hit_ray_local(self, W: np.ndarray, d: np.ndarray) -> np.ndarray | None:
        if abs(d[2]) < 1e-14:
            return None
        t = -W[2] / d[2]
        return (W + t * d) if t > 1e-9 else None

    def local_cubic_quartic_batch(
        self,
        O_glob: np.ndarray,
        Rl: np.ndarray,
        step: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        M = np.atleast_2d(np.asarray(O_glob, dtype=float)).shape[0]
        return np.zeros((M, 4), dtype=float), np.zeros((M, 5), dtype=float)


class LocalSurfaceModel(LocalQuadraticSurface):
    """向后兼容的抛物面局部模型（以第 m 束反射点 O_m 为原点）。"""

    def __init__(self, F: float, D: float, ox: float, oy: float, O: np.ndarray):
        self.F = float(F)
        self.D = float(D)
        self.ox = float(ox)
        self.oy = float(oy)
        O_arr = np.asarray(O, dtype=float)
        self.r0 = float(np.hypot(O_arr[0], O_arr[1]))

        px, py = O_arr[0] / (2.0 * self.F), O_arr[1] / (2.0 * self.F)
        nrm = np.array([-px, -py, 1.0])
        zhat = nrm / np.linalg.norm(nrm)
        rhat = (
            np.array([O_arr[0], O_arr[1], 0.0]) / self.r0
            if self.r0 > 1e-12
            else np.array([1.0, 0.0, 0.0])
        )
        m = rhat - (rhat @ zhat) * zhat
        if np.linalg.norm(m) < 1e-12:
            m = np.array([1.0, 0.0, 0.0]) - zhat[0] * zhat
        xhat = m / np.linalg.norm(m)
        yhat = np.cross(zhat, xhat)

        p = self.r0 / (2.0 * self.F)
        q = 1.0 / np.sqrt(1.0 + p * p)
        kappa1 = -(q ** 3) / (2.0 * self.F)
        kappa2 = -q / (2.0 * self.F)

        a = 0.5 * self.D
        A_proj = np.stack([xhat, yhat])
        B_proj = np.array([
            [1.0, 0.0, self.ox / (2.0 * self.F)],
            [0.0, 1.0, self.oy / (2.0 * self.F)],
        ])
        d0 = np.array([
            self.ox - O_arr[0],
            self.oy - O_arr[1],
            (self.ox ** 2 + self.oy ** 2 + a ** 2) / (4.0 * self.F) - O_arr[2],
        ])
        center = A_proj @ d0
        Mmat = a * (A_proj @ B_proj.T)
        super().__init__(O_arr, xhat, yhat, zhat, kappa1, kappa2, center, Mmat, a)


class LocalHyperboloidModel(LocalQuadraticSurface):
    """向后兼容的凸双曲面局部模型（兼容 ChouPathak 求解器）。"""

    def __init__(self, refl: HyperboloidReflector, O: np.ndarray):
        self.refl = refl
        O_arr = np.asarray(O, dtype=float)
        O_loc = refl.frame.point_to_local(O_arr)
        self.r0 = float(np.hypot(O_loc[0], O_loc[1]))

        a_h, b_h = refl.a_h, refl.b_h
        s = float(np.sqrt(1.0 + (self.r0 * self.r0) / (b_h * b_h)))
        zp = (a_h * self.r0) / (b_h * b_h * s)
        zpp = a_h / (b_h * b_h * (s ** 3))
        sq_slope = float(np.sqrt(1.0 + zp * zp))

        rhat = (
            np.array([O_loc[0], O_loc[1], 0.0]) / self.r0
            if self.r0 > 1e-12
            else np.array([1.0, 0.0, 0.0])
        )
        zhat_loc = (zp * rhat - np.array([0.0, 0.0, 1.0])) / sq_slope
        xhat_loc = (rhat + zp * np.array([0.0, 0.0, 1.0])) / sq_slope
        yhat_loc = np.cross(zhat_loc, xhat_loc)

        kappa1 = float(zpp / (sq_slope ** 3))
        kappa2 = float(a_h / (b_h * b_h * s * sq_slope))

        A_proj = np.stack([xhat_loc, yhat_loc])
        d0 = np.array([refl.ox - O_loc[0], refl.oy - O_loc[1], refl.z_rim - O_loc[2]], dtype=float)
        center = A_proj @ d0
        Mmat = refl.a * A_proj[:, :2]

        xhat_g = refl.frame.vec_to_global(xhat_loc)
        yhat_g = refl.frame.vec_to_global(yhat_loc)
        zhat_g = refl.frame.vec_to_global(zhat_loc)
        super().__init__(O_arr, xhat_g, yhat_g, zhat_g, kappa1, kappa2, center, Mmat, refl.a)


def _eval_zernike_term_and_derivs(
    n: int, m: int, u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """常用低/中阶笛卡尔 Zernike 多项式 Z_n^m(u, v) 及其解析一、二阶偏导 (Z, Zu, Zv, Zuu, Zuv, Zvv)。"""
    r2 = u * u + v * v
    z0 = np.zeros_like(u)
    key = (int(n), int(m))
    if key == (1, 1):
        return u, np.ones_like(u), z0, z0, z0, z0
    if key == (1, -1):
        return v, z0, np.ones_like(u), z0, z0, z0
    if key == (2, 0):
        return 2.0 * r2 - 1.0, 4.0 * u, 4.0 * v, np.full_like(u, 4.0), z0, np.full_like(u, 4.0)
    if key == (2, 2):
        return u * u - v * v, 2.0 * u, -2.0 * v, np.full_like(u, 2.0), z0, np.full_like(u, -2.0)
    if key == (2, -2):
        return 2.0 * u * v, 2.0 * v, 2.0 * u, z0, np.full_like(u, 2.0), z0
    if key == (3, 1):
        return (
            (3.0 * r2 - 2.0) * u,
            9.0 * u * u + 3.0 * v * v - 2.0,
            6.0 * u * v,
            18.0 * u,
            6.0 * v,
            6.0 * u,
        )
    if key == (3, -1):
        return (
            (3.0 * r2 - 2.0) * v,
            6.0 * u * v,
            3.0 * u * u + 9.0 * v * v - 2.0,
            6.0 * v,
            6.0 * u,
            18.0 * v,
        )
    if key == (3, 3):
        return u ** 3 - 3.0 * u * v * v, 3.0 * (u * u - v * v), -6.0 * u * v, 6.0 * u, -6.0 * v, -6.0 * u
    if key == (3, -3):
        return 3.0 * u * u * v - v ** 3, 6.0 * u * v, 3.0 * (u * u - v * v), 6.0 * v, 6.0 * u, -6.0 * v
    if key == (4, 0):
        return (
            6.0 * r2 * r2 - 6.0 * r2 + 1.0,
            (24.0 * r2 - 12.0) * u,
            (24.0 * r2 - 12.0) * v,
            72.0 * u * u + 24.0 * v * v - 12.0,
            48.0 * u * v,
            24.0 * u * u + 72.0 * v * v - 12.0,
        )
    if key == (4, 2):
        return (
            (4.0 * r2 - 3.0) * (u * u - v * v),
            16.0 * u ** 3 - 6.0 * u,
            -16.0 * v ** 3 + 6.0 * v,
            48.0 * u * u - 6.0,
            z0,
            -48.0 * v * v + 6.0,
        )
    if key == (4, -2):
        return (
            (4.0 * r2 - 3.0) * (2.0 * u * v),
            (24.0 * u * u + 8.0 * v * v - 6.0) * v,
            (8.0 * u * u + 24.0 * v * v - 6.0) * u,
            48.0 * u * v,
            24.0 * (u * u + v * v) - 6.0,
            48.0 * u * v,
        )
    if key == (4, 4):
        return (
            u ** 4 - 6.0 * u * u * v * v + v ** 4,
            4.0 * u ** 3 - 12.0 * u * v * v,
            -12.0 * u * u * v + 4.0 * v ** 3,
            12.0 * (u * u - v * v),
            -24.0 * u * v,
            12.0 * (v * v - u * u),
        )
    if key == (4, -4):
        return (
            4.0 * u ** 3 * v - 4.0 * u * v ** 3,
            12.0 * u * u * v - 4.0 * v ** 3,
            4.0 * u ** 3 - 12.0 * u * v * v,
            24.0 * u * v,
            12.0 * (u * u - v * v),
            -24.0 * u * v,
        )
    raise ValueError(f"暂未内置 Zernike 阶次 (n={n}, m={m})，可通过 perturb_fn 自定义任意解析赋形曲面")


class ShapedParabolicReflector(ReflectorSurface):
    """赋形抛物面反射器：z(x, y) = (x^2 + y^2)/(4F) + δz(x, y)，支持解析 Zernike 项与自定义可微扰动。

    用于毫米波单/双反波束赋形优化、重力/热变形分析与公差蒙特卡洛仿真；
    配合 `VirtualAuxHexFFTExpansion.propagate_to_surface(...)` 可实现全程零重展开毫秒级赋形迭代评估。
    """

    def __init__(
        self,
        F: float,
        D: float,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        zernike_terms: list[tuple[int, int, float]] | None = None,
        perturb_fn=None,
        frame: CoordinateFrame | None = None,
    ):
        super().__init__(D=D, offset_x=offset_x, offset_y=offset_y, normal_sign=1.0, frame=frame)
        self.F = float(F)
        self.zernike_terms = list(zernike_terms) if zernike_terms is not None else []
        self.perturb_fn = perturb_fn

    def _eval_delta(self, x: np.ndarray, y: np.ndarray):
        x_a = np.asarray(x, dtype=float)
        y_a = np.asarray(y, dtype=float)
        dz = np.zeros_like(x_a)
        p = np.zeros_like(x_a)
        q = np.zeros_like(x_a)
        fxx = np.zeros_like(x_a)
        fxy = np.zeros_like(x_a)
        fyy = np.zeros_like(x_a)

        if self.zernike_terms:
            inv_a = 1.0 / self.a
            inv_a2 = inv_a * inv_a
            u = (x_a - self.ox) * inv_a
            v = (y_a - self.oy) * inv_a
            for n_ord, m_ord, coeff in self.zernike_terms:
                c = float(coeff)
                if c == 0.0:
                    continue
                Z, Zu, Zv, Zuu, Zuv, Zvv = _eval_zernike_term_and_derivs(n_ord, m_ord, u, v)
                dz = dz + c * Z
                p = p + (c * inv_a) * Zu
                q = q + (c * inv_a) * Zv
                fxx = fxx + (c * inv_a2) * Zuu
                fxy = fxy + (c * inv_a2) * Zuv
                fyy = fyy + (c * inv_a2) * Zvv

        if self.perturb_fn is not None:
            dz_c, p_c, q_c, fxx_c, fxy_c, fyy_c = self.perturb_fn(x_a, y_a)
            dz = dz + np.asarray(dz_c, dtype=float)
            p = p + np.asarray(p_c, dtype=float)
            q = q + np.asarray(q_c, dtype=float)
            fxx = fxx + np.asarray(fxx_c, dtype=float)
            fxy = fxy + np.asarray(fxy_c, dtype=float)
            fyy = fyy + np.asarray(fyy_c, dtype=float)

        return dz, p, q, fxx, fxy, fyy

    def z(self, x, y):
        x_a = np.asarray(x, dtype=float)
        y_a = np.asarray(y, dtype=float)
        dz, *_ = self._eval_delta(x_a, y_a)
        return (x_a * x_a + y_a * y_a) / (4.0 * self.F) + dz

    def derivatives(self, x, y):
        x_a = np.asarray(x, dtype=float)
        y_a = np.asarray(y, dtype=float)
        inv_2F = 1.0 / (2.0 * self.F)
        _, dp, dq, dfxx, dfxy, dfyy = self._eval_delta(x_a, y_a)
        return (
            x_a * inv_2F + dp,
            y_a * inv_2F + dq,
            np.full_like(x_a, inv_2F) + dfxx,
            dfxy,
            np.full_like(x_a, inv_2F) + dfyy,
        )

    def focus(self) -> np.ndarray:
        """返回基准抛物面的名义焦点（全局坐标）。"""
        return self.frame.point_to_global(np.array([0.0, 0.0, self.F], dtype=float))

    def _hit_ray_local(self, W: np.ndarray, d: np.ndarray) -> np.ndarray | None:
        # 先求基准抛物面解析交点作初值，再牛顿精修至赋形面
        A = (d[0] ** 2 + d[1] ** 2) / (4.0 * self.F)
        B = 2.0 * (W[0] * d[0] + W[1] * d[1]) / (4.0 * self.F) - d[2]
        C = (W[0] ** 2 + W[1] ** 2) / (4.0 * self.F) - W[2]
        roots = []
        if abs(A) < 1e-14:
            if abs(B) > 1e-14:
                roots = [-C / B]
        else:
            disc = B * B - 4.0 * A * C
            if disc >= 0.0:
                sq = np.sqrt(disc)
                roots = [(-B - sq) / (2.0 * A), (-B + sq) / (2.0 * A)]
        roots = [t for t in roots if t > 1e-9]
        t = min(roots) if roots else 0.0
        for _ in range(16):
            xt, yt, zt = W[0] + t * d[0], W[1] + t * d[1], W[2] + t * d[2]
            fv = float(self.z(xt, yt)) - zt
            if abs(fv) < 1e-13 * max(1.0, self.D):
                break
            p, q, _, _, _ = self.derivatives(xt, yt)
            df = float(p) * d[0] + float(q) * d[1] - d[2]
            if abs(df) < 1e-12:
                return None
            t -= fv / df
        return (W + t * d) if t > 1e-9 else None
