"""GRASP 风格三维刚体局部坐标系（CoordinateFrame）基础模块。

面向多反射面天线（偏馈双反、三反/四反准光波束波导 BWG、倾斜馈源与折叠镜）提供统一的
局部↔全局刚体变换接口，矩阵行向量约定与 GBMA 求解器保持完全一致：
    R = [x̂; ŷ; ẑ] ∈ SO(3)   （每一行为局部基矢量在全局坐标系下的分量）
    p_local  = (p_global - origin) @ R.T
    p_global = origin + p_local @ R
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n <= 1e-15:
        raise ValueError("无法对零向量归一化")
    return v / n


@dataclass(frozen=True)
class CoordinateFrame:
    """三维右手正交坐标系（原点 origin + 行基矩阵 R = [x̂; ŷ; ẑ]）。"""

    origin: np.ndarray
    R: np.ndarray

    def __post_init__(self):
        ori = np.asarray(self.origin, dtype=float).reshape(3)
        mat = np.asarray(self.R, dtype=float).reshape(3, 3)
        err_orth = float(np.max(np.abs(mat @ mat.T - np.eye(3))))
        det = float(np.linalg.det(mat))
        if err_orth > 1e-6 or abs(det - 1.0) > 1e-6:
            raise ValueError(f"R 必须是右手正交矩阵 (orth_err={err_orth:.2e}, det={det:.6f})")
        object.__setattr__(self, "origin", ori)
        object.__setattr__(self, "R", mat)

    @property
    def x_hat(self) -> np.ndarray:
        return self.R[0]

    @property
    def y_hat(self) -> np.ndarray:
        return self.R[1]

    @property
    def z_hat(self) -> np.ndarray:
        return self.R[2]

    @classmethod
    def identity(cls, origin=(0.0, 0.0, 0.0)) -> "CoordinateFrame":
        return cls(np.asarray(origin, dtype=float), np.eye(3, dtype=float))

    @classmethod
    def from_axes(cls, origin, x_hat, y_hat, z_hat) -> "CoordinateFrame":
        x = _normalize(x_hat)
        z = _normalize(z_hat)
        y = _normalize(np.cross(z, x))
        x = np.cross(y, z)
        return cls(np.asarray(origin, dtype=float), np.stack([x, y, z], axis=0))

    @classmethod
    def from_z_axis(cls, origin, z_axis, ref_x=None) -> "CoordinateFrame":
        """由指向轴 z_axis 与参考方向 ref_x 构建右手系（兼容馈源轴系定义）。"""
        zf = _normalize(z_axis)
        candidates = (
            [np.asarray(ref_x, dtype=float)]
            if ref_x is not None
            else [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
        )
        xf = None
        for ref in candidates:
            p = ref - float(np.dot(ref, zf)) * zf
            n = float(np.linalg.norm(p))
            if n > 1e-9:
                xf = p / n
                break
        if xf is None:
            p = np.array([0.0, 1.0, 0.0]) - zf[1] * zf
            xf = _normalize(p)
        yf = np.cross(zf, xf)
        return cls(np.asarray(origin, dtype=float), np.stack([xf, yf, zf], axis=0))

    @classmethod
    def from_euler_zyz(cls, origin, theta_deg: float = 0.0,
                       phi_deg: float = 0.0, psi_deg: float = 0.0) -> "CoordinateFrame":
        """按 TICRA GRASP 标准 Z-Y-Z 欧拉角 (φ, θ, ψ) 构建坐标系。

        先绕 z 转 φ，再绕新 y 转 θ，最后绕新 z 转 ψ（与 GRASP Euler Angles 定义一致）。
        """
        ph, th, ps = np.deg2rad([phi_deg, theta_deg, psi_deg])
        cph, sph = np.cos(ph), np.sin(ph)
        cth, sth = np.cos(th), np.sin(th)
        cps, sps = np.cos(ps), np.sin(ps)

        Rz1 = np.array([[cph, -sph, 0.0], [sph, cph, 0.0], [0.0, 0.0, 1.0]])
        Ry = np.array([[cth, 0.0, sth], [0.0, 1.0, 0.0], [-sth, 0.0, cth]])
        Rz2 = np.array([[cps, -sps, 0.0], [sps, cps, 0.0], [0.0, 0.0, 1.0]])
        # 列向量为局部轴在全局下的表示 -> 转置为行基矩阵 R
        M_cols = Rz1 @ Ry @ Rz2
        return cls(np.asarray(origin, dtype=float), M_cols.T)

    @classmethod
    def from_axis_angle(cls, origin, axis, angle_deg: float) -> "CoordinateFrame":
        """Rodrigues 绕任意轴旋转构建坐标系。"""
        u = _normalize(axis)
        a = np.deg2rad(float(angle_deg))
        ca, sa = np.cos(a), np.sin(a)
        K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
        M_cols = ca * np.eye(3) + (1.0 - ca) * np.outer(u, u) + sa * K
        return cls(np.asarray(origin, dtype=float), M_cols.T)

    def point_to_local(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=float)
        return (pts - self.origin) @ self.R.T

    def point_to_global(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=float)
        return self.origin + pts @ self.R

    def vec_to_local(self, vecs: np.ndarray) -> np.ndarray:
        vecs = np.asarray(vecs)
        return vecs @ self.R.T

    def vec_to_global(self, vecs: np.ndarray) -> np.ndarray:
        vecs = np.asarray(vecs)
        return vecs @ self.R

    def ray_to_local(self, ray_origin: np.ndarray, ray_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.point_to_local(ray_origin), self.vec_to_local(ray_dir)

    def ray_to_global(self, ray_origin: np.ndarray, ray_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.point_to_global(ray_origin), self.vec_to_global(ray_dir)

    def compose(self, child_in_local: "CoordinateFrame") -> "CoordinateFrame":
        """将定义在本坐标系内的子坐标系 child_in_local 复合到全局坐标系。"""
        new_origin = self.point_to_global(child_in_local.origin)
        new_R = child_in_local.R @ self.R
        return CoordinateFrame(new_origin, new_R)

    def inverse(self) -> "CoordinateFrame":
        """返回逆变换坐标系（全局在本坐标系下的表示）。"""
        inv_R = self.R.T
        inv_origin = -(self.origin @ self.R.T)
        return CoordinateFrame(inv_origin, inv_R)
