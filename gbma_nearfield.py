"""
gbma_nearfield.py
=================
基于 Chou & Pathak (1997) 式 (25)-(36) 与 Chou et al. (2001) 式 (27)-(37) 的
近场（菲涅耳区）高斯波束分析法（GBMA）与近场 FPO-GBMA 求解器（TICRA 归一化单位 watt^(1/2)）。

核心公式（在每束反射点 O_m 的局部坐标系 (x_m, y_m, z_m) 下，观察点局部坐标为 r_loc = (x_m, y_m, z_m)，
距离 r = |r_loc| = sqrt(x_m^2 + y_m^2 + z_m^2)）：
1. 菲涅耳区相位二次系数（Chou 1997 式 28-32 / Chou 2001 式 32-36）：
       a0 = 0.5 * [ (z_m/r - c33)/R1 + (1 - x_m^2/r^2)/r + (c11^2 + c21^2)*Q0 ]
       a1 = 0.5 * [ (z_m/r - c33)/R2 + (1 - y_m^2/r^2)/r + (c12^2 + c22^2)*Q0 ]
       b0 = x_m/r - c31
       b1 = y_m/r - c32
       c  = 0.5 * [ (c11*c12 + c21*c22)*Q0 - x_m*y_m / r^3 ]
2. 相位剥离与慢变包络：
       f(x', y') = -r + \tilde{f}(x', y')
   将快变球面波中心相位 exp(-j k r) 剥离到外层：
   - 驻定相位点处的包络 P_r^{env}、边缘绕射点处的包络 P_d^{env} 以及统一过渡函数 T(S_a)
     均仅依赖慢变的 \tilde{f} 与 1/R；
   - 因此与远场 `compute_fpo_gbma_far_field` 一样，只需在 K 个 Chebyshev 粗节点上求解
     M 束的慢变近场包络 P_coarse^{env} (M, K, 3)，再通过重心插值矩阵 W_interp 还原到全部
     精细近场点，最后乘回精确中心相位 exp(-j k |r_obs - O_m|) 相干叠加，即可实现近场 FPO-GBMA。
"""
from __future__ import annotations
import numpy as np
from scipy.special import erf
import gb_single as gs
from fpo_solver import _chebyshev_barycentric_matrix

_PI = np.pi
_SQRT2PI = np.sqrt(2.0 * np.pi)
_SQRTPI = np.sqrt(np.pi)


class BatchChouPathakNearFieldSolver:
    """将已有 GBMA 展开（expansion.batch_solver）直接用于菲涅耳近场张量并行求解。"""

    def __init__(self, batch_solver):
        self.bs = batch_solver

    def _fbar_nf(self, x: np.ndarray, y: np.ndarray, rl: np.ndarray, return_H: bool = False):
        """Chou 2001 式 (28) 在 TICRA 归一化单位下的近场 F_bar(x', y')（可选同步计算 H）。"""
        bs = self.bs
        zp = -0.5 * (x * x / bs.R1 + y * y / bs.R2)
        r_surf = np.stack([x, y, zp], axis=-1)                 # (M, K, 3)
        ri = np.einsum('mkj,mij->mki', r_surf, bs.C)
        xi, zi = ri[..., 0], ri[..., 2]

        Qz = 1.0 / ((bs.L + zi) + 1j * bs.b)
        amp = ((bs.L + 1j * bs.b) * Qz) * bs.H0_scalar
        vec = bs.xi_dir - (Qz * xi)[..., None] * bs.zi_dir if bs.inc_long else bs.xi_dir
        Hm = amp[..., None] * vec

        nvl = np.stack([x / bs.R1, y / bs.R2, np.ones_like(x)], axis=-1)
        J = np.cross(nvl, Hm)

        R_vec = rl - r_surf                                    # (M, K, 3)
        R_len = np.sqrt(np.sum(R_vec ** 2, axis=-1))           # (M, K)
        R_hat = R_vec / R_len[..., None]

        pref = 1j * bs.k / (2.0 * _PI * R_len)
        FE = pref[..., None] * np.cross(R_hat, np.cross(R_hat, J))
        if not return_H:
            return FE, None
        FH = (-pref)[..., None] * np.cross(R_hat, J)
        return FE, FH

    def evaluate_envelopes(self, obs_points: np.ndarray, newton_iters: int = 12,
                           return_H: bool = True):
        """在 K 个全局近场观察点 obs_points (K, 3) 上，计算剥离 exp(-jkr_m) 后的慢变包络。

        返回:
            P_E_env: (M, K, 3) 剥离中心相位 exp(-j k |r - O_m|) 后的近场电矢量包络
            P_H_env: (M, K, 3) 或 None
            r_dist:  (M, K) 各束反射点 O_m 到观察点的欧氏距离 |r - O_m|
        """
        bs = self.bs
        obs = np.atleast_2d(np.asarray(obs_points, dtype=float))  # (K, 3)
        d_global = obs[None, :, :] - bs.O[:, None, :]             # (M, K, 3)
        r = np.linalg.norm(d_global, axis=-1)                     # (M, K)
        rl = np.einsum('mkj,mij->mki', d_global, bs.Rl)           # (M, K, 3)
        xm, ym, zm = rl[..., 0], rl[..., 1], rl[..., 2]

        c11, c12 = bs.C[:, 0, 0:1], bs.C[:, 0, 1:2]
        c21, c22 = bs.C[:, 1, 0:1], bs.C[:, 1, 1:2]
        c31, c32, c33 = bs.C[:, 2, 0:1], bs.C[:, 2, 1:2], bs.C[:, 2, 2:3]

        # Chou 2001 式 (32)-(36): 含有限距离 1/r 项的二次相位系数
        inv_r = 1.0 / r
        a0 = 0.5 * ((zm * inv_r - c33) / bs.R1 + (1.0 - (xm * inv_r) ** 2) * inv_r
                    + (c11 ** 2 + c21 ** 2) * bs.Q0)
        a1 = 0.5 * ((zm * inv_r - c33) / bs.R2 + (1.0 - (ym * inv_r) ** 2) * inv_r
                    + (c12 ** 2 + c22 ** 2) * bs.Q0)
        b0 = xm * inv_r - c31
        b1 = ym * inv_r - c32
        cc = 0.5 * ((c11 * c12 + c21 * c22) * bs.Q0 - (xm * ym) * (inv_r ** 3))

        den = a0 * a1 - cc ** 2
        xs = (a1 * b0 - b1 * cc) / (2.0 * den)
        ys = (a0 * b1 - b0 * cc) / (2.0 * den)
        # 剥离 -r 后的驻定相位增量 \tilde{f}_s
        fs_tilde = (a1 * b0 ** 2 + a0 * b1 ** 2 - 2.0 * b1 * b0 * cc) / (4.0 * den)

        # 1. 反射场包络
        Fs_E, Fs_H = self._fbar_nf(xs, ys, rl, return_H=return_H)
        w1 = gs.spim(-1j * bs.k * a1)
        w2 = gs.spim(-1j * bs.k * den / a1)
        refl_fac = (-_PI / (w1 * w2)) * np.exp(1j * bs.k * fs_tilde)
        Pr_E = refl_fac[..., None] * Fs_E
        Pr_H = refl_fac[..., None] * Fs_H if return_H else None

        # 2. 边缘鞍点初值（三次闭式解）与向量化阻尼复牛顿迭代
        X, Y = bs.xo - xs, bs.yo - ys
        H1 = 4.0 * (a0 * bs.A1 * bs.A2 + a1 * bs.B1 * bs.B2
                    + cc * (bs.A2 * bs.B1 + bs.B2 * bs.A1))
        H2 = 2.0 * (a0 * (bs.A1 ** 2 - bs.A2 ** 2) + a1 * (bs.B1 ** 2 - bs.B2 ** 2)
                    + 2.0 * cc * (bs.A1 * bs.B1 - bs.A2 * bs.B2))
        H3 = 2.0 * (a0 * bs.A1 * X + a1 * bs.B1 * Y + cc * (bs.A1 * Y + bs.B1 * X))
        H4 = -2.0 * (a0 * bs.A2 * X + a1 * bs.B2 * Y + cc * (bs.A2 * Y + bs.B2 * X))
        H5 = -0.5 * H1

        deg = (np.abs(H1) + np.abs(H2)) < 1e-12 * (np.abs(H3) + np.abs(H4) + 1.0)
        ok_h3 = np.abs(H3) > 1e-14
        phi_deg = np.where(ok_h3, np.arctan(-H4 / np.where(ok_h3, H3, 1.0 + 0.0j)), 0.0 + 0.0j)

        H2_safe = np.where(np.abs(H2) > 1e-14, H2, 1.0 + 0.0j)
        al1 = (H4 - 2.0 * H1) / H2_safe
        al2 = -2.0 * (H2 + H3) / H2_safe
        al3 = -2.0 * (H4 + H5) / H2_safe
        Q = (3.0 * al2 - al1 ** 2) / 9.0
        R_cb = (9.0 * al1 * al2 - 27.0 * al3 - 2.0 * al1 ** 3) / 54.0
        Sst = gs.cbrt_complex(R_cb + np.sqrt(Q ** 3 + R_cb ** 2))
        Sst_safe = np.where(np.abs(Sst) > 1e-30, Sst, 1.0 + 0.0j)
        Tst = np.where(np.abs(Sst) > 1e-30, -Q / Sst_safe, 0.0 + 0.0j)
        cand = np.stack([
            Sst + Tst - al1 / 3.0,
            -0.5 * (Sst + Tst) - al1 / 3.0 + 0.5j * np.sqrt(3.0) * (Sst - Tst),
            -0.5 * (Sst + Tst) - al1 / 3.0 - 0.5j * np.sqrt(3.0) * (Sst - Tst),
        ], axis=0)
        z_init = np.take_along_axis(cand, np.argmin(np.abs(cand), axis=0)[None, ...], axis=0)[0]
        phi = np.where(deg, phi_deg, np.arcsin(np.asarray(z_init, dtype=complex)))
        phi = np.where(np.isfinite(phi), phi, 0.0 + 0.0j)

        with np.errstate(all="ignore"):
            for _ in range(newton_iters):
                _, _, _, _, _, _, _, _, D_val, dD = bs._edge_terms_batch(phi, a0, a1, cc, xs, ys)
                Dabs = np.abs(D_val)
                if np.max(Dabs) < 1e-13:
                    break
                good = np.isfinite(Dabs) & np.isfinite(dD) & (np.abs(dD) > 1e-300)
                step = np.where(good, D_val / np.where(good, dD, 1.0), 0.0)
                mag = np.abs(step)
                step = step * np.where(mag > 0.3, 0.3 / np.maximum(mag, 1e-300), 1.0)
                trial = phi - step
                _, _, _, _, _, _, _, _, Dt, _ = bs._edge_terms_batch(trial, a0, a1, cc, xs, ys)
                phi = np.where(np.isfinite(Dt) & (np.abs(Dt) < Dabs), trial, phi - 0.5 * step)

        bad = ~np.isfinite(phi) | (np.abs(np.imag(phi)) > 3.0) | (np.abs(np.real(phi)) > _PI)
        phi1se = np.where(bad, 0.0 + 0.0j, phi)

        # 3. 边缘绕射场包络与过渡函数 T(S_a)
        x_e, y_e, fx_e, fy_e, Xr, Yr, Xrp, Yrp, _, _ = bs._edge_terms_batch(
            phi1se, a0, a1, cc, xs, ys
        )
        gpd = fx_e * Xr + fy_e * Yr
        gpp_phi_e = (-2.0 * a0 * Xrp ** 2 - 4.0 * cc * Xrp * Yrp - 2.0 * a1 * Yrp ** 2
                     - fx_e * Xr - fy_e * Yr)
        f_se_tilde = (fs_tilde - a0 * (x_e - xs) ** 2 - a1 * (y_e - ys) ** 2
                      - 2.0 * cc * (x_e - xs) * (y_e - ys))
        Fe_E, Fe_H = self._fbar_nf(x_e, y_e, rl, return_H=return_H)

        with np.errstate(all="ignore"):
            coef_d = np.where(np.isfinite(bs.jac / (1j * bs.k * gpd)),
                              bs.jac / (1j * bs.k * gpd), 0.0)
            tail_raw = 1j * _SQRT2PI * np.exp(1j * bs.k * f_se_tilde) / gs.spim(1j * bs.k * gpp_phi_e)
            tail_d = np.where(np.isfinite(tail_raw), tail_raw, 0.0)
        diff_fac = coef_d * tail_d
        Pd_E = diff_fac[..., None] * Fe_E
        Pd_H = diff_fac[..., None] * Fe_H if return_H else None

        dxs, dys = xs - bs.xo, ys - bs.yo
        u_s = bs.Minv[:, 0, 0:1] * dxs + bs.Minv[:, 0, 1:2] * dys
        v_s = bs.Minv[:, 1, 0:1] * dxs + bs.Minv[:, 1, 1:2] * dys
        rho_1s = gs.srep(u_s * u_s + v_s * v_s)

        rho_nz = np.abs(rho_1s) > 1e-14
        rho_safe = np.where(rho_nz, rho_1s, 1.0 + 0.0j)
        cos_psi = np.where(rho_nz, u_s / rho_safe, 1.0 + 0.0j)
        sin_psi = np.where(rho_nz, v_s / rho_safe, 0.0 + 0.0j)

        X_phi_s = bs.Mmat[:, 0, 0:1] * (-sin_psi) + bs.Mmat[:, 0, 1:2] * cos_psi
        Y_phi_s = bs.Mmat[:, 1, 0:1] * (-sin_psi) + bs.Mmat[:, 1, 1:2] * cos_psi
        gpp_phi_s_norm = -2.0 * (a0 * X_phi_s ** 2 + 2.0 * cc * X_phi_s * Y_phi_s + a1 * Y_phi_s ** 2)
        gpp_rho_1s = (4.0 * (bs.jac ** 2) * den) / gpp_phi_s_norm

        sa_taylor = gs.srep(-0.5j * bs.k * gpp_rho_1s) * (1.0 - rho_1s)
        sa_exact = np.sqrt(1j * bs.k * (fs_tilde - f_se_tilde))
        sa_exact = np.where(np.real(sa_exact) * np.real(sa_taylor) < 0.0, -sa_exact, sa_exact)
        Sa = np.where((np.abs(sa_exact) < bs.taylor_sa_thresh) & rho_nz, sa_taylor, sa_exact)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            half_erfc = 0.5 * (1.0 + erf(Sa))
            T = half_erfc + np.exp(-Sa ** 2) / (2.0 * _SQRTPI * Sa)
            pos_re = np.real(Sa) > 0.0
            half_erfc = np.where(np.isfinite(half_erfc), half_erfc, np.where(pos_re, 1.0, 0.0))
            T = np.where(np.isfinite(T), T, np.where(pos_re, 1.0, 0.0))

            Pr_E = np.where(np.isfinite(Pr_E), Pr_E, 0.0)
            Pd_E = np.where(np.isfinite(Pd_E), Pd_E, 0.0)
            Ps_E_lit = Pr_E * T[..., None] + Pd_E
            at_pole = (np.abs(Sa) < bs.pole_cancel_eps) | (~np.isfinite(Ps_E_lit).all(axis=-1))
            Ps_E = np.where(at_pole[..., None], Pr_E * half_erfc[..., None], Ps_E_lit)
            P_E_env = np.einsum('mki,mij->mkj', Ps_E, bs.Rl)

            if return_H:
                Pr_H = np.where(np.isfinite(Pr_H), Pr_H, 0.0)
                Pd_H = np.where(np.isfinite(Pd_H), Pd_H, 0.0)
                Ps_H_lit = Pr_H * T[..., None] + Pd_H
                Ps_H = np.where(at_pole[..., None], Pr_H * half_erfc[..., None], Ps_H_lit)
                P_H_env = np.einsum('mki,mij->mkj', Ps_H, bs.Rl)
            else:
                P_H_env = None

        return P_E_env, P_H_env, r


def compute_gbma_near_field(expansion, obs_points: np.ndarray, return_H: bool = True):
    """逐点精确近场 GBMA，返回归一化单位 watt^(1/2) 下的 (E_near, H_near)。"""
    nf_solver = BatchChouPathakNearFieldSolver(expansion.batch_solver)
    P_E_env, P_H_env, r_dist = nf_solver.evaluate_envelopes(obs_points, return_H=return_H)
    phase = np.exp(-1j * expansion.k * r_dist)
    E_near = np.einsum('mn,mni->ni', phase, P_E_env)
    H_near = np.einsum('mn,mni->ni', phase, P_H_env) if return_H else None
    return E_near, H_near


def compute_fpo_gbma_near_field_cut(expansion, obs_points: np.ndarray,
                                    scan_coord: np.ndarray | None = None,
                                    n_cheb_nodes: int = 36,
                                    return_H: bool = True):
    """一维近场切面 FPO-GBMA（剥离各束 exp(-jkr_m) + Chebyshev 重心插值加速）。"""
    obs = np.atleast_2d(np.asarray(obs_points, dtype=float))
    N = obs.shape[0]
    if scan_coord is None:
        axis = int(np.argmax(np.ptp(obs, axis=0)))
        t_fine = obs[:, axis]
    else:
        t_fine = np.asarray(scan_coord, dtype=float)

    t_min, t_max = float(np.min(t_fine)), float(np.max(t_fine))
    K = min(int(n_cheb_nodes), N)
    t_coarse, W_interp = _chebyshev_barycentric_matrix(t_fine, t_min, t_max, K)

    order = np.argsort(t_fine)
    t_sorted = t_fine[order]
    obs_sorted = obs[order]
    obs_coarse = np.column_stack([
        np.interp(t_coarse, t_sorted, obs_sorted[:, c]) for c in range(3)
    ])

    nf_solver = BatchChouPathakNearFieldSolver(expansion.batch_solver)
    P_E_c, P_H_c, _ = nf_solver.evaluate_envelopes(obs_coarse, return_H=return_H)

    r_fine = np.linalg.norm(obs[None, :, :] - expansion.batch_solver.O[:, None, :], axis=-1)
    phase_fine = np.exp(-1j * expansion.k * r_fine)

    E_near = np.einsum('mn,nk,mki->ni', phase_fine, W_interp, P_E_c, optimize=True)
    H_near = (np.einsum('mn,nk,mki->ni', phase_fine, W_interp, P_H_c, optimize=True)
              if return_H else None)
    return E_near, H_near, K


def compute_fpo_gbma_near_field_2d(expansion, x_grid: np.ndarray, y_grid: np.ndarray,
                                   z_val: float, nx_cheb: int = 24, ny_cheb: int = 24,
                                   return_H: bool = True):
    """二维 z = z_val 平面近场 FPO-GBMA（可分离二维 Chebyshev 插值，适合双反射面副面->主面映射）。

    返回:
        E_grid: (Nx, Ny, 3), H_grid: (Nx, Ny, 3) 或 None, (Kx, Ky)
    """
    xg = np.asarray(x_grid, dtype=float)
    yg = np.asarray(y_grid, dtype=float)
    Nx, Ny = xg.size, yg.size
    Kx, Ky = min(int(nx_cheb), Nx), min(int(ny_cheb), Ny)

    xc, Wx = _chebyshev_barycentric_matrix(xg, float(xg.min()), float(xg.max()), Kx)
    yc, Wy = _chebyshev_barycentric_matrix(yg, float(yg.min()), float(yg.max()), Ky)
    Xc, Yc = np.meshgrid(xc, yc, indexing='ij')
    obs_coarse = np.stack([Xc.ravel(), Yc.ravel(), np.full(Kx * Ky, float(z_val))], axis=-1)

    Xf, Yf = np.meshgrid(xg, yg, indexing='ij')
    obs_fine = np.stack([Xf.ravel(), Yf.ravel(), np.full(Nx * Ny, float(z_val))], axis=-1)

    nf_solver = BatchChouPathakNearFieldSolver(expansion.batch_solver)
    P_E_c, P_H_c, _ = nf_solver.evaluate_envelopes(obs_coarse, return_H=return_H)
    M = P_E_c.shape[0]
    P_E_c4 = P_E_c.reshape(M, Kx, Ky, 3)

    r_fine = np.linalg.norm(obs_fine[None, :, :] - expansion.batch_solver.O[:, None, :], axis=-1)
    phase_fine = np.exp(-1j * expansion.k * r_fine).reshape(M, Nx, Ny)

    E_near = np.einsum('mij,ix,jy,mxyc->ijc', phase_fine, Wx, Wy, P_E_c4, optimize=True)
    if return_H:
        P_H_c4 = P_H_c.reshape(M, Kx, Ky, 3)
        H_near = np.einsum('mij,ix,jy,mxyc->ijc', phase_fine, Wx, Wy, P_H_c4, optimize=True)
    else:
        H_near = None
    return E_near, H_near, (Kx, Ky)