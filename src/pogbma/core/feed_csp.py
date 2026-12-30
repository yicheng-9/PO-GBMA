"""精确复源点（CSP）Huygens 高斯波束馈源（TICRA 手册 §4.5.1）。

无需转换到近轴近似或远场 1/(kr) 近似，直接以复距离 R = sqrt(x² + y² + (z + jb)²)
计算电+磁偶极子完整矢量近/远场，输出归一化单位 watt^(1/2) 下的同量级 (E, H)。
同时提供远场幅度 far_field_amplitude(theta) 与 Ludwig-3 极化单位矢量，供 GBMA 展开调用。
"""
from __future__ import annotations
import numpy as np
from pogbma.core.ticra_field import C0


def build_feed_frame(feed_axis, ref_vec=None):
    """构建右手正交馈源局部坐标系 (x̂_f, ŷ_f, ẑ_f)。"""
    zf = np.asarray(feed_axis, dtype=float)
    zf = zf / np.linalg.norm(zf)
    candidates = (
        [np.asarray(ref_vec, dtype=float)]
        if ref_vec is not None
        else [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
    )
    xf = None
    for ref in candidates:
        p = ref - np.dot(ref, zf) * zf
        n = np.linalg.norm(p)
        if n > 1e-9:
            xf = p / n
            break
    if xf is None:
        p = np.array([0.0, 1.0, 0.0]) - zf[1] * zf
        xf = p / np.linalg.norm(p)
    yf = np.cross(zf, xf)
    return xf, yf, zf


class ComplexGaussianFeed:
    """复源点（CSP）Huygens 高斯波束馈源，总辐射功率解析归一化至 4π W。"""

    def __init__(self, freq: float, edge_angle_deg: float = 45.0,
                 edge_taper_db: float = -12.0, pol_angle_deg: float = 0.0):
        self.freq = float(freq)
        self.lam = C0 / self.freq
        self.k = 2.0 * np.pi / self.lam
        self.edge_angle_deg = float(edge_angle_deg)
        self.edge_taper_db = float(edge_taper_db)
        self.pol_angle_deg = float(pol_angle_deg)
        self.pol_angle_rad = np.deg2rad(self.pol_angle_deg)

        a = np.deg2rad(self.edge_angle_deg)
        log10e = np.log10(np.e)
        num = 20.0 * np.log10((1.0 + np.cos(a)) / 2.0) - self.edge_taper_db
        den = (1.0 - np.cos(a)) * 20.0 * self.k * log10e
        self.b = num / den
        self.w0 = np.sqrt(2.0 * self.b / self.k)
        self.kb = self.k * self.b

        x = self.kb
        if x > 1e-4:
            denom = 8.0 * x * x - 4.0 * x - np.expm1(-4.0 * x)
            self.norm_const = 2.0 * x * np.sqrt(2.0 * x / denom)
        else:
            self.norm_const = np.sqrt(0.75) * (1.0 + 0.5 * x)

    def far_field_amplitude(self, theta_rad):
        """远场标量方向图 |E_far(θ_f)|（watt^(1/2)，满足 ∮|E_far|² dΩ = 4π）。"""
        th = np.asarray(theta_rad, dtype=float)
        return self.norm_const * np.exp(self.kb * (np.cos(th) - 1.0)) * (1.0 + np.cos(th))

    def far_field_polarization(self, k_hat, feed_axis, ref_vec=None):
        """计算方向 k_hat 上的馈源远场电场极化单位矢量 e_E 与磁场极化单位矢量 e_H = k_hat × e_E。

        严格遵循 TICRA §4.1.5.1 式 (4.42) 馈源局部坐标系下的 Ludwig-3 定义：
            e_E = θ̂_f cos(φ_f - φ_p) - φ̂_f sin(φ_f - φ_p)
            e_H = k̂ × e_E = θ̂_f sin(φ_f - φ_p) + φ̂_f cos(φ_f - φ_p)
        """
        k_hat = np.atleast_2d(np.asarray(k_hat, dtype=float))
        k_hat = k_hat / np.linalg.norm(k_hat, axis=-1, keepdims=True)
        xf, yf, zf = build_feed_frame(feed_axis, ref_vec=ref_vec)

        ct = np.clip(k_hat @ zf, -1.0, 1.0)
        theta_f = np.arccos(ct)
        phi_f = np.arctan2(k_hat @ yf, k_hat @ xf)

        st = np.sin(theta_f)[:, None]
        ctp = ct[:, None]
        sp = np.sin(phi_f)[:, None]
        cp = np.cos(phi_f)[:, None]

        th_hat = cp * ctp * xf + sp * ctp * yf - st * zf
        ph_hat = -sp * xf + cp * yf

        ang = phi_f - self.pol_angle_rad
        ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
        e_E = ca * th_hat - sa * ph_hat
        e_H = sa * th_hat + ca * ph_hat
        return e_E, e_H, theta_f

    def fields(self, positions, focus, feed_axis, ref_vec=None):
        """计算空间点 positions 处的精确归一化解 (E, H)（watt^(1/2)）。"""
        positions = np.atleast_2d(np.asarray(positions, dtype=float))
        focus = np.asarray(focus, dtype=float)
        xf, yf, zf = build_feed_frame(feed_axis, ref_vec=ref_vec)

        d = positions - focus
        x = d @ xf
        y = d @ yf
        z = d @ zf

        rho2 = x * x + y * y
        # 在束腰平面 z≈0 且支割圆盘内 (ρ < b) 显式固定 z = 0+ 分支，防止 IEEE-754 负零 (-0.0) 触发
        # sqrt(ρ²-b²+j2bz) 在 +j√(b²-ρ²) 与 -j√(b²-ρ²) 之间符号跳变（Heyman & Felsen 2001 Beam Cut）。
        z_eff = np.where((np.abs(z) < 1e-14) & (rho2 < self.b * self.b), 0.0, z)
        z_c = z_eff + 1j * self.b
        R2 = rho2 + z_c * z_c
        # 确保圆盘内虚部非负零，强制选定正向外行波分支 Re(R) >= 0 且 z=0+, ρ<b 时 Im(R) > 0
        R2 = np.where(
            (np.abs(z_eff) < 1e-14) & (rho2 < self.b * self.b),
            (rho2 - self.b * self.b) + 0.0j,
            R2,
        )
        R = np.sqrt(R2)
        flip_branch = (R.real < 0.0) | ((np.abs(R.real) < 1e-14) & (R.imag < 0.0) & (z_eff >= 0.0))
        if np.any(flip_branch):
            R = np.where(flip_branch, -R, R)
        if np.any(np.abs(R) < 1e-12):
            raise ValueError("采样点落入复源点奇异环 (z_f=0, ρ_f=b)")

        R_hat = (
            (x / R)[:, None] * xf[None, :]
            + (y / R)[:, None] * yf[None, :]
            + (z_c / R)[:, None] * zf[None, :]
        )

        kR = self.k * R
        u = np.exp(-1j * kR - self.kb) / kR
        tau = -1j / kR
        f1 = 1.0 + tau
        f2 = 1.0 + tau + tau * tau
        f3 = 1.0 + 3.0 * tau + 3.0 * tau * tau

        cp, sp = np.cos(self.pol_angle_rad), np.sin(self.pol_angle_rad)
        pe = cp * xf + sp * yf
        pm = -sp * xf + cp * yf

        pe_dot_R = np.sum(R_hat * pe[None, :], axis=1)[:, None]
        pm_dot_R = np.sum(R_hat * pm[None, :], axis=1)[:, None]
        R_cross_pe = np.cross(R_hat, pe[None, :])
        R_cross_pm = np.cross(R_hat, pm[None, :])

        scale = (self.norm_const * u)[:, None]
        E = scale * (
            f2[:, None] * pe[None, :] - f3[:, None] * pe_dot_R * R_hat
            - f1[:, None] * R_cross_pm
        )
        H = scale * (
            f2[:, None] * pm[None, :] - f3[:, None] * pm_dot_R * R_hat
            + f1[:, None] * R_cross_pe
        )
        return E, H

    def check_scatterer_clearance(self, positions, focus, feed_axis, safety_factor: float = 2.0) -> dict:
        """检查散射体/采样点与复源点支割圆盘 (z_f=0, ρ<=b) 的几何净空约束 (建议 d_min > 2b)。"""
        positions = np.atleast_2d(np.asarray(positions, dtype=float))
        focus = np.asarray(focus, dtype=float)
        xf, yf, zf = build_feed_frame(feed_axis)
        d = positions - focus
        x = d @ xf
        y = d @ yf
        z = d @ zf
        rho = np.hypot(x, y)
        r_dist = np.sqrt(rho * rho + z * z)
        # 到圆盘 (z=0, ρ<=b) 的精确欧氏距离
        radial_excess = np.maximum(rho - self.b, 0.0)
        dist_to_disc = np.hypot(radial_excess, z)
        min_center_dist = float(np.min(r_dist))
        min_disc_dist = float(np.min(dist_to_disc))
        b_safe = max(self.b, 1e-30)
        return {
            "b": float(self.b),
            "min_center_dist": min_center_dist,
            "min_disc_dist": min_disc_dist,
            "clearance_ratio": min_center_dist / b_safe,
            "is_safe": bool(min_center_dist > float(safety_factor) * self.b and min_disc_dist > 0.5 * self.b),
        }


def verify_feed_physics(feed: ComplexGaussianFeed, focus, feed_axis, verbose: bool = True) -> dict:
    """验证复源点近场满足 ∇×E = -jkH、∇×H = jkE 及 4π 功率归一化。"""
    p0 = focus + 0.5 * feed_axis + np.array([0.12, -0.07, 0.0])
    eps = 1e-6
    pts = [p0]
    for ax in range(3):
        dp = np.zeros(3)
        dp[ax] = eps
        pts.extend([p0 + dp, p0 - dp])
    E_pts, H_pts = feed.fields(np.array(pts), focus, feed_axis)
    E0, H0 = E_pts[0], H_pts[0]

    dE = [(E_pts[1 + 2 * i] - E_pts[2 + 2 * i]) / (2.0 * eps) for i in range(3)]
    dH = [(H_pts[1 + 2 * i] - H_pts[2 + 2 * i]) / (2.0 * eps) for i in range(3)]
    curl_E = np.array([dE[1][2] - dE[2][1], dE[2][0] - dE[0][2], dE[0][1] - dE[1][0]])
    curl_H = np.array([dH[1][2] - dH[2][1], dH[2][0] - dH[0][2], dH[0][1] - dH[1][0]])

    err_faraday = float(np.linalg.norm(curl_E + 1j * feed.k * H0) / np.linalg.norm(1j * feed.k * H0))
    err_ampere = float(np.linalg.norm(curl_H - 1j * feed.k * E0) / np.linalg.norm(1j * feed.k * E0))

    u, w = np.polynomial.legendre.leggauss(256)
    th = np.arccos(u)
    r_far = 1000.0
    xf, _, zf = build_feed_frame(feed_axis)
    pts_far = focus + r_far * (
        np.sin(th)[:, None] * xf[None, :] + np.cos(th)[:, None] * zf[None, :]
    )
    Ef_n, Hf_n = feed.fields(pts_far, focus, feed_axis)
    Ef = Ef_n * (feed.k * r_far)
    Hf = Hf_n * (feed.k * r_far)
    P_tot = float(2.0 * np.pi * np.sum(w * np.sum(np.abs(Ef) ** 2, axis=1)))
    eh_ratio_far = float(np.max(np.abs(np.linalg.norm(Hf, axis=1) / np.linalg.norm(Ef, axis=1) - 1.0)))

    if verbose:
        print(f"[自检] 近场麦克斯韦旋度相对误差: ∇×E+jkH={err_faraday:.2e}, ∇×H-jkE={err_ampere:.2e}")
        print(f"[自检] 馈源总功率 P_tot={P_tot:.10f} (4π={4*np.pi:.10f}, 相对差={P_tot/(4*np.pi)-1:+.2e})")
        print(f"[自检] 远场 |H|/|E|-1 最大偏差: {eh_ratio_far:.2e}")

    return {
        "err_faraday": err_faraday,
        "err_ampere": err_ampere,
        "P_tot": P_tot,
        "power_rel_err": abs(P_tot / (4.0 * np.pi) - 1.0),
        "eh_ratio_err": eh_ratio_far,
    }
