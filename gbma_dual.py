"""
gbma_dual.py
============
双级全高斯波束分析法（Full 2-Stage GBMA / FPO-GBMA）模块，面向卡塞格伦双反射面天线。

架构（吸收 Rieckmann 2002 的多反射面模块化级联思想 + Chou & Pathak 1997/2001 双曲率曲边闭式解）：
1. 凸双曲面副反射面几何与局部曲面模型 (`HyperboloidReflector`, `LocalHyperboloidModel`)：
   - 对外暴露与 `gb_single.LocalSurfaceModel` 完全一致的接口（含凸面正主曲率半径 R1>0, R2>0、
     指向馈源半空间的单位法向 zhat、精确投影边缘椭圆映射 M），零改动直接复用
     `gbma_nearfield.BatchChouPathakNearFieldSolver`；
2. 第一级（馈源 -> 凸双曲面副面近场 GBMA，`SubreflectorGBMA`）：
   - 针对卡塞格伦副面“焦距远大于副面口径（d_f >> D_sub）且曲率大”的特点，若把束腰放在馈源 F2，
     受衍射下限 w_min = sqrt(4*d_f/k) 限制光斑过大，会导致凸双曲面三次曲率相位误差；
   - 本模块采用**副面局域窄光斑 + 匹配球面波前曲率**策略：在反射点 O_m 处令
         Q^i(0) = 1 / d_m - j * 2 / (k * w_spot^2)
     既严格匹配馈源球面波前曲率 1/d_m，又将光斑半宽控制在 w_spot ≈ 4.5λ（相当于把等效束腰置于
     副面前方，与 Rieckmann 2002 输入平面思想一致但无需 2D FFT），将三次曲面误差压低一个量级以上；
3. 第二级（副面散射场虚源复 GB 重展开 -> 主抛物面远场 FPO-GBMA，`DualStageGBMAExpansion`）：
   - 以主焦点 F1 为虚源相心，对第一级副面 GBMA 输出的复磁场做复最小二乘 GB 展开，
     并通过 `main_w_scale`（方向 4，默认 1.75）压缩 500λ 主面波束数，最后直接调用
     `gbma.compute_fpo_gbma_far_field` 快速输出主面远场。
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

import gb_farfield as gff
import gb_single as gs
from gbma import ParabolicReflector, GBBeamEntry, BatchChouPathakSolver
from gbma_nearfield import BatchChouPathakNearFieldSolver
from fpo_solver import _chebyshev_barycentric_matrix
from fpo_nearfield import _periodic_trig_interp_matrix


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0.0 else v


class HyperboloidReflector:
    """轴对称卡塞格伦凸双曲面副反射面：z(rho) = z0 + a_h * sqrt(1 + rho^2 / b_h^2)。"""

    def __init__(self, a_h: float, b_h: float, z0: float,
                 rho_max: float, z_F2: float, z_rim: float | None = None):
        self.a_h = float(a_h)
        self.b_h = float(b_h)
        self.z0 = float(z0)
        self.a = float(rho_max)
        self.D = 2.0 * self.a
        self.ox = 0.0
        self.oy = 0.0
        self.z_F2 = float(z_F2)
        self.z_rim = float(self.z(self.a, 0.0) if z_rim is None else z_rim)

    def z(self, x, y):
        rho2 = np.asarray(x, dtype=float) ** 2 + np.asarray(y, dtype=float) ** 2
        return self.z0 + self.a_h * np.sqrt(1.0 + rho2 / (self.b_h * self.b_h))

    def focus(self) -> np.ndarray:
        """返回馈源实焦点 F2 位置。"""
        return np.array([0.0, 0.0, self.z_F2], dtype=float)

    def center(self) -> np.ndarray:
        """返回副面顶点位置。"""
        return np.array([0.0, 0.0, self.z0 + self.a_h], dtype=float)

    def inside(self, P: np.ndarray) -> bool:
        return bool((P[0] ** 2 + P[1] ** 2) <= self.a ** 2 + 1e-12)

    def rim(self, n: int = 720) -> np.ndarray:
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        x = self.a * np.cos(t)
        y = self.a * np.sin(t)
        return np.stack([x, y, np.full_like(x, self.z_rim)], axis=-1)

    def hit_ray(self, W: np.ndarray, d: np.ndarray) -> np.ndarray | None:
        """求从点 W 沿方向 d 的射线与双曲面上叶 (z > z0) 的交点。"""
        W = np.asarray(W, dtype=float)
        d = _normalize(d)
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

    def theta_extent(self, W: np.ndarray, ax: np.ndarray, n: int = 720) -> float:
        P = self.rim(n) - np.asarray(W, dtype=float)
        R = np.linalg.norm(P, axis=1)
        cosang = np.clip((P @ _normalize(ax)) / R, -1.0, 1.0)
        return float(np.arccos(cosang.min()))


class LocalHyperboloidModel:
    """凸双曲面反射点 O 处的局部主曲率坐标系与精确边缘投影椭圆（兼容 ChouPathak 求解器）。

    局部曲面方程满足 Chou (1997) 式 (2):
        z_m ≈ -0.5 * (x_m^2 / R1 + y_m^2 / R2)
    因法向 zhat 指向馈源 (-z 侧)，双曲面朝 -zhat 弯曲，故两个主曲率半径均为正值 (R1 > 0, R2 > 0)。
    """

    def __init__(self, refl: HyperboloidReflector, O: np.ndarray):
        self.refl = refl
        self.a = refl.a
        self.O = np.asarray(O, dtype=float)
        self.r0 = float(np.hypot(self.O[0], self.O[1]))

        a_h, b_h = refl.a_h, refl.b_h
        s = float(np.sqrt(1.0 + (self.r0 * self.r0) / (b_h * b_h)))
        zp = (a_h * self.r0) / (b_h * b_h * s)               # dz / drho
        zpp = a_h / (b_h * b_h * (s ** 3))                   # d^2z / drho^2
        sq_slope = float(np.sqrt(1.0 + zp * zp))

        # 1. 受照面单位法向 zhat（指向馈源 -z 侧）
        rhat = (np.array([self.O[0], self.O[1], 0.0]) / self.r0
                if self.r0 > 1e-12 else np.array([1.0, 0.0, 0.0]))
        self.zhat = (zp * rhat - np.array([0.0, 0.0, 1.0])) / sq_slope
        # 2. 主曲率方向: xhat 沿子午线切向, yhat = zhat × xhat 沿纬线切向
        self.xhat = (rhat + zp * np.array([0.0, 0.0, 1.0])) / sq_slope
        self.yhat = np.cross(self.zhat, self.xhat)

        # 3. 凸双曲面主曲率半径 (R1 > 0, R2 > 0)
        self.R1 = float((sq_slope ** 3) / zpp)               # 子午面主曲率半径
        self.R2 = float((b_h * b_h * s * sq_slope) / a_h)    # 弧矢面主曲率半径

        # 4. 副面圆形外缘 (z = z_rim, rho = a) 在局部切平面 z_m = 0 上的精确椭圆投影
        A_proj = np.stack([self.xhat, self.yhat])            # (2, 3)
        d0 = np.array([-self.O[0], -self.O[1], refl.z_rim - self.O[2]], dtype=float)
        center = A_proj @ d0
        Mmat = self.a * A_proj[:, :2]

        self.xo, self.yo = float(center[0]), float(center[1])
        self.M = np.asarray(Mmat, dtype=float)
        self.Minv = np.linalg.inv(self.M)
        self.jac = float(abs(np.linalg.det(self.M)))
        self.d = 1.0

        uv0 = self.Minv @ np.array([-self.xo, -self.yo])
        self.rho0 = float(np.hypot(uv0[0], uv0[1]))
        self.phi0 = float(np.arctan2(uv0[1], uv0[0])) if self.rho0 > 1e-12 else 0.0
        cs, sn = np.cos(self.phi0), np.sin(self.phi0)
        self.A1, self.B1 = self.M @ np.array([cs, sn])
        self.A2c, self.B2c = self.M @ np.array([-sn, cs])

    def edge_map(self, phi: np.ndarray):
        c, s = np.cos(phi), np.sin(phi)
        Xr = self.A1 * c + self.A2c * s
        Yr = self.B1 * c + self.B2c * s
        Xrp = -self.A1 * s + self.A2c * c
        Yrp = -self.B1 * s + self.B2c * c
        return Xr, Yr, Xrp, Yrp

    def zloc(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return -0.5 * (x * x / self.R1 + y * y / self.R2)

    def surf_nvec_local(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=complex)
        y = np.asarray(y, dtype=complex)
        return np.stack([x / self.R1, y / self.R2, np.ones_like(x, dtype=complex)], axis=-1)

    def to_local(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=float) - self.O
        return np.stack([P @ self.xhat, P @ self.yhat, P @ self.zhat], axis=-1)


class SubreflectorGBMA:
    """第一级：馈源 -> 凸双曲面副面近场 GBMA（局域窄光斑 + 匹配球面波前曲率）。"""

    def __init__(self, feed, hyp_refl: HyperboloidReflector,
                 w_spot_lam: float = 4.0,
                 spacing_ratio: float = 0.90,
                 cone_margin: float = 1.15,
                 reg: float = 1e-8):
        self.feed = feed
        self.k = float(feed.k)
        self.lam = float(feed.lam)
        self.refl = hyp_refl
        self.W = hyp_refl.focus()
        zf_hat = np.array([0.0, 0.0, 1.0], dtype=float)

        # 副面局域光斑半宽 w_spot（限制不超过 D_sub/8 以抑制凸双曲面三次曲率相位误差）
        self.w_spot = float(min(w_spot_lam * self.lam, hyp_refl.D / 8.0))
        df = float(np.linalg.norm(hyp_refl.center() - self.W))
        theta_max = float(hyp_refl.theta_extent(self.W, zf_hat) * cone_margin)
        dtheta = float((self.w_spot * spacing_ratio) / df)
        self.dtheta_deg = float(np.rad2deg(dtheta))

        dirs_glob = gff.rotate_to_global(gff.hex_directions_chou2001(theta_max, dtheta), zf_hat)
        test_dirs = gff.rotate_to_global(gff.hex_directions_chou2001(theta_max, dtheta / 2.0), zf_hat)

        pts_test, keep_t = [], []
        for i, d in enumerate(test_dirs):
            O_t = hyp_refl.hit_ray(self.W, d)
            if O_t is not None:
                pts_test.append(O_t)
                keep_t.append(i)
        pts_test = np.asarray(pts_test, dtype=float)
        test_dirs = test_dirs[keep_t]

        # 在副面测试点直接拟合精确馈源入射磁场 H_inc
        _, H_test_vec = feed.fields(pts_test, self.W, zf_hat)
        _, e_h_test, _ = gff.feed_far_polarization(feed, test_dirs, zf_hat)
        H_target = np.sum(H_test_vec * e_h_test, axis=-1)

        beam_infos = []
        for d in dirs_glob:
            O = hyp_refl.hit_ray(self.W, d)
            if O is None:
                continue
            d_m = float(np.linalg.norm(O - self.W))
            # Q^i(0) = 1/d_m - j * 2/(k * w_spot^2) -> 等效 (L_eff, b_eff)
            Q0 = (1.0 / d_m) - 1j * (2.0 / (self.k * self.w_spot * self.w_spot))
            invQ = 1.0 / Q0
            L_eff, b_eff = float(np.real(invQ)), float(np.imag(invQ))
            lm = LocalHyperboloidModel(hyp_refl, O)
            to_loc = np.stack([lm.xhat, lm.yhat, lm.zhat])
            _, e_h, _ = gff.feed_far_polarization(feed, d, zf_hat)
            bm_unit = gs.GaussianBeam(b_eff, L_eff, to_loc @ d, to_loc @ e_h[0],
                                      k=self.k, H0_complex=1.0 + 0.0j)
            beam_infos.append((O, d_m, d, lm, bm_unit, L_eff, b_eff, e_h[0]))

        M_b = len(beam_infos)
        Psi = np.zeros((len(pts_test), M_b), dtype=np.complex128)
        for j, (_, _, _, lm, bm_u, _, _, _) in enumerate(beam_infos):
            Rl = np.stack([lm.xhat, lm.yhat, lm.zhat])
            H_j = bm_u.H(lm.to_local(pts_test)) @ Rl
            Psi[:, j] = np.sum(H_j * e_h_test, axis=-1)

        if reg > 0.0:
            scale = np.linalg.norm(Psi) / np.sqrt(max(Psi.size, 1))
            A_aug = np.vstack([Psi, np.sqrt(reg) * scale * np.eye(M_b)])
            b_aug = np.concatenate([H_target, np.zeros(M_b, dtype=complex)])
        else:
            A_aug, b_aug = Psi, H_target
        coeffs, *_ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
        self.lsq_rel_err = float(
            np.linalg.norm(Psi @ coeffs - H_target) / max(np.linalg.norm(H_target), 1e-30)
        )

        beams = []
        for (O, d_m, d, lm, _, L_eff, b_eff, e_h), c0 in zip(beam_infos, coeffs):
            to_loc = np.stack([lm.xhat, lm.yhat, lm.zhat])
            bm = gs.GaussianBeam(b_eff, L_eff, to_loc @ d, to_loc @ e_h,
                                 k=self.k, H0_complex=complex(c0))
            beams.append(GBBeamEntry(O, d_m, d, lm, bm, complex(c0), hyp_refl.inside(O)))

        self.beams = beams
        self.batch_solver = BatchChouPathakSolver(beams, self.k)
        self.nf_solver = BatchChouPathakNearFieldSolver(self.batch_solver)

    def scattered_near_field(self, obs_points: np.ndarray,
                             chunk_size: int = 256,
                             return_E: bool = False, return_H: bool = True):
        """计算副面在观察点 obs_points (N, 3) 处的近场散射 (E_scat, H_scat)。"""
        obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
        N = obs.shape[0]
        E_out = np.zeros((N, 3), dtype=np.complex128) if return_E else None
        H_out = np.zeros((N, 3), dtype=np.complex128) if return_H else None

        for i0 in range(0, N, chunk_size):
            i1 = min(i0 + chunk_size, N)
            P_E, P_H, r_dist = self.nf_solver.evaluate_envelopes(
                obs[i0:i1], return_H=return_H
            )
            phase = np.exp(-1j * self.k * r_dist)
            if return_E:
                E_out[i0:i1] = np.einsum('mn,mni->ni', phase, P_E)
            if return_H:
                H_out[i0:i1] = np.einsum('mn,mni->ni', phase, P_H)
        return E_out, H_out


class DualStageGBMAExpansion:
    """第二级：以主焦点 F1 为虚源相心，用副面近场 GBMA 输出构建主面 FPO-GBMA 展开。

    支持两种主面波束展开模式（main_mode）：
    - 'local_sparse'（推荐默认，方式 2）：主面局域窄光斑 + 匹配球面波前曲率
      Q^i(0) = 1/d_m - j * 2/(k * w_spot^2)，按目标奈奎斯特截止角 theta_nyq_deg 确定间距
      Δx = λ / (2 sin θ_Nyq)，并用 cKDTree 构造稀疏矩阵 Ψ 与 Jacobi 预处理共轭梯度（CG）
      将求解复杂度从稠密 O(M^3) 降至准 O(M)；
    - 'waist_f1'（方式 1，兼容旧版）：束腰置于主焦点 F1，受衍射下限 w_min = sqrt(4F/k) 约束。
    """

    def __init__(self, sub_gbma: SubreflectorGBMA, geom: dict, feed,
                 main_w_scale: float = 1.25,
                 main_dtheta_factor: float = 0.80,
                 cone_margin: float = 1.12,
                 n_beams_min: int = 75,
                 reg: float = 1e-6,
                 use_polar_interp: bool = True,
                 interp_k_rho: int = 64,
                 interp_k_phi: int = 12,
                 main_mode: str = 'local_sparse',
                 theta_nyq_deg: float = 2.2,
                 spacing_ratio: float = 0.90,
                 cutoff_sigma: float = 4.0,
                 cg_rtol: float = 1e-5,
                 cg_maxiter: int = 500):
        self.k = float(feed.k)
        self.lam = float(feed.lam)
        self.main_mode = str(main_mode)
        self.refl = ParabolicReflector(geom['F_main'], geom['D_main'], 0.0, 0.0)
        W = self.refl.focus()
        zf_hat = np.array([0.0, 0.0, -1.0])
        df = geom['F_main']
        theta_rim = self.refl.theta_extent(W, zf_hat)
        theta_max = float(theta_rim * cone_margin)

        w_min = float(np.sqrt(4.0 * df / self.k))
        w_max = float(self.refl.D / 4.0)

        if self.main_mode == 'local_sparse':
            # 按目标奈奎斯特截止角确定主面波束间距 Δx 与局域窄光斑 w_spot
            th_nyq = max(float(theta_nyq_deg), 0.5)
            dx_target = self.lam / (2.0 * np.sin(np.deg2rad(th_nyq)))
            w_spot = float(np.clip(dx_target / spacing_ratio, 3.0 * self.lam, 1.15 * w_min))
            dx_eff = float(spacing_ratio * w_spot)
            dtheta = float(dx_eff / df)
            self.w_refl = w_spot
            self.dx_eff = dx_eff
            self.theta_nyq_deg = float(np.rad2deg(np.arcsin(min(self.lam / (2.0 * dx_eff), 0.999))))
            self.b = 0.0
            self.w0 = w_spot

            dirs_loc = gff.hex_directions_chou2001(theta_max, dtheta)
            if n_beams_min and len(dirs_loc) < int(n_beams_min):
                ratio = np.sqrt(len(dirs_loc) / float(n_beams_min))
                dtheta *= max(ratio * 0.95, 0.2)
                dirs_loc = gff.hex_directions_chou2001(theta_max, dtheta)
            dirs_glob = gff.rotate_to_global(dirs_loc, zf_hat)
            test_loc = gff.hex_directions_chou2001(theta_max, dtheta * 0.58)
            S_test_all = gff.rotate_to_global(test_loc, zf_hat)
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

        # 筛选落盘测试点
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

        # 第一级副面近场 GBMA -> 主面测试点（虚焦点 F1 相位剥离 + 极坐标插值）
        _, e_h_test, _ = gff.feed_far_polarization(feed, S_test, zf_hat)
        if use_polar_interp and (interp_k_rho * interp_k_phi < len(pts_test)):
            rho_f = np.hypot(pts_test[:, 0], pts_test[:, 1])
            phi_f = np.mod(np.arctan2(pts_test[:, 1], pts_test[:, 0]), 2.0 * np.pi)
            a_test = float(np.max(rho_f))
            rho_c, W_rho = _chebyshev_barycentric_matrix(rho_f, 0.0, a_test, int(interp_k_rho))
            phi_c, W_phi = _periodic_trig_interp_matrix(phi_f, int(interp_k_phi))
            Rc, Pc = np.meshgrid(rho_c, phi_c, indexing='ij')
            Xc, Yc = Rc * np.cos(Pc), Rc * np.sin(Pc)
            Zc = (Xc * Xc + Yc * Yc) / (4.0 * geom['F_main'])
            obs_c = np.stack([Xc.ravel(), Yc.ravel(), Zc.ravel()], axis=-1)

            _, H_c = sub_gbma.scattered_near_field(obs_c, return_E=False, return_H=True)
            r_c = np.linalg.norm(obs_c - W[None, :], axis=-1)
            F_vec_c = (H_c * (self.k * r_c * np.exp(1j * self.k * r_c))[:, None]).reshape(
                int(interp_k_rho), int(interp_k_phi), 3
            )
            tmp = (W_rho @ F_vec_c.reshape(int(interp_k_rho), -1)).reshape(
                len(pts_test), int(interp_k_phi), 3
            )
            F_vec_test = np.einsum('np,npc->nc', W_phi, tmp)
            F_target_complex = np.sum(F_vec_test * e_h_test, axis=-1)
            H_target_complex = F_target_complex * (np.exp(-1j * self.k * r_test) / (self.k * r_test))
            self.n_sub_eval = int(interp_k_rho) * int(interp_k_phi)
        else:
            _, H_sub_on_test = sub_gbma.scattered_near_field(pts_test, return_E=False, return_H=True)
            H_target_complex = np.sum(H_sub_on_test * e_h_test, axis=-1)
            F_target_complex = H_target_complex * (self.k * r_test) * np.exp(1j * self.k * r_test)
            self.n_sub_eval = len(pts_test)

        keep = [i for i, d in enumerate(dirs_glob) if self.refl.hit_ray(W, d) is not None]
        dirs_k = dirs_glob[keep]
        O_k = np.array([self.refl.hit_ray(W, d) for d in dirs_k], dtype=float)
        d_m_k = np.linalg.norm(O_k - W[None, :], axis=1)
        _, e_h_k, _ = gff.feed_far_polarization(feed, dirs_k, zf_hat)
        M_b = len(dirs_k)

        if self.main_mode == 'local_sparse':
            # cKDTree 局域邻域搜索 + 全向量化稀疏矩阵 CSR 组装（零逐束局部坐标系循环，与 bm_u.H 逐位一致）
            tree = cKDTree(pts_test)
            near_lists = tree.query_ball_point(O_k, r=float(cutoff_sigma) * self.w_refl)
            lengths = np.fromiter((len(lst) for lst in near_lists), dtype=np.int32, count=M_b)
            total_nnz = int(np.sum(lengths))
            rows = (np.concatenate([np.asarray(lst, dtype=np.int32) for lst in near_lists])
                    if total_nnz else np.empty(0, dtype=np.int32))
            cols = np.repeat(np.arange(M_b, dtype=np.int32), lengths)

            Q0_arr = (1.0 / d_m_k) - 1j * (2.0 / (self.k * self.w_refl * self.w_refl))
            invQ_arr = 1.0 / Q0_arr
            L_eff_arr = np.real(invQ_arr)
            b_eff_arr = np.imag(invQ_arr)

            # 全局坐标系直接计算波束轴向投影 zi、横向距离平方 r2_perp 与一阶纵向分量 xi
            dr = pts_test[rows] - O_k[cols]
            d_c = dirs_k[cols]
            eh_c = e_h_k[cols]
            eh_t = e_h_test[rows]
            zi = np.einsum('ij,ij->i', dr, d_c)
            xi = np.einsum('ij,ij->i', dr, eh_c)
            r2_perp = np.maximum(np.einsum('ij,ij->i', dr, dr) - zi * zi, 0.0)

            L_c = L_eff_arr[cols]
            b_c = b_eff_arr[cols]
            denom = (L_c + zi) + 1j * b_c
            Qz = 1.0 / denom
            amp = (L_c + 1j * b_c) / denom
            ph = -1j * self.k * (zi + 0.5 * Qz * r2_perp)
            pol_proj = np.einsum('ij,ij->i', eh_c, eh_t) - (Qz * xi) * np.einsum('ij,ij->i', d_c, eh_t)
            vals = amp * np.exp(ph) * pol_proj

            Psi_sp = sp.csr_matrix(
                (vals, (rows, cols)), shape=(len(pts_test), M_b), dtype=np.complex128,
            )
            # 稀疏 Hermitian 正定正规方程 + Jacobi 预处理共轭梯度 (准 O(M))
            G_sp = (Psi_sp.conj().T @ Psi_sp).tocsr()
            rhs = Psi_sp.conj().T @ H_target_complex
            if reg > 0.0:
                diag_mean = float(np.mean(np.real(G_sp.diagonal())))
                G_sp = G_sp + (reg * diag_mean) * sp.eye(M_b, format='csr', dtype=np.complex128)
            inv_diag = 1.0 / np.maximum(np.real(G_sp.diagonal()), 1e-30)
            M_pre = spla.LinearOperator((M_b, M_b), matvec=lambda x: inv_diag * x, dtype=np.complex128)
            cg_it = [0]
            c_loc, _ = spla.cg(
                G_sp, rhs, M=M_pre, rtol=float(cg_rtol), maxiter=int(cg_maxiter),
                callback=lambda _: cg_it.__setitem__(0, cg_it[0] + 1),
            )
            self.cg_iters = cg_it[0]
            self.nnz_per_row = float(G_sp.nnz) / max(M_b, 1)
            self.lsq_rel_err = float(
                np.linalg.norm(Psi_sp @ c_loc - H_target_complex)
                / max(np.linalg.norm(H_target_complex), 1e-30)
            )

            # 直接批量数组构造 BatchChouPathakSolver，零 Python 对象循环（并保存原始数组供后续赋形复用）
            self.O_k = O_k
            self.d_m_k = d_m_k
            self.dirs_k = dirs_k
            self.e_h_k = e_h_k
            self.L_eff = L_eff_arr
            self.b_eff = b_eff_arr
            self.coeffs = c_loc
            self.batch_solver = BatchChouPathakSolver.from_parabolic_arrays(
                self.refl.F, self.refl.D, 0.0, 0.0,
                O_k, dirs_k, e_h_k, L_eff_arr, b_eff_arr, c_loc, self.k,
            )
            self.beams = [None] * M_b  # 保持 len(self.beams) 接口兼容
        else:
            cos_gamma = np.clip(S_test @ dirs_glob.T, -1.0, 1.0)
            Psi_mat = np.exp(-0.5 * self.k * self.b * (1.0 - cos_gamma ** 2))
            M_all = len(dirs_glob)
            if reg > 0.0:
                scale = np.linalg.norm(Psi_mat) / np.sqrt(max(Psi_mat.size, 1))
                gram = Psi_mat.conj().T @ Psi_mat
                gram.flat[::M_all + 1] += reg * (scale * scale)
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
            c_k = c_far_all[keep]
            h0_arr = c_k * np.exp(-1j * self.k * d_m_k) / (self.k * (d_m_k + 1j * self.b))
            b_arr = np.full(M_b, self.b, dtype=float)
            self.O_k = O_k
            self.d_m_k = d_m_k
            self.dirs_k = dirs_k
            self.e_h_k = e_h_k
            self.L_eff = d_m_k
            self.b_eff = b_arr
            self.coeffs = h0_arr
            self.batch_solver = BatchChouPathakSolver.from_parabolic_arrays(
                self.refl.F, self.refl.D, 0.0, 0.0,
                O_k, dirs_k, e_h_k, d_m_k, b_arr, h0_arr, self.k,
            )
            self.beams = [None] * M_b
        self.dtheta_deg = float(np.rad2deg(dtheta))
        self.n_test = len(pts_test)