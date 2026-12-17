"""面向轴对称卡塞格伦双反射面天线的 SBR（GO-PO）副面射线追踪求解器。

- 副反射面（凸双曲面）：采用几何光学（GO）射线追踪 + 通用 3D 曲面波前曲率矩阵
  （Deschamps / Kouyoumjian-Pathak 散度因子）与理想导体（PEC）反射边界条件；
- 主反射面（抛物面）：在主面求积点上将入射 GO 磁场转为 PO 感应电流 J = 2 n × H^GO，
  再调用 FPO 远场积分计算远场方向图（对应运行脚本见 `scripts/run_sbr_comparison.py`）。
"""
from __future__ import annotations
import numpy as np


def sbr_go_subreflector_to_main(feed, geom: dict, pos_main: np.ndarray):
    """对主面求积点 pos_main (M, 3) 执行精确 GO 射线追踪 (F2 -> 副面 r_s -> 主面 r_m)。

    返回:
        (E_go, H_go, lit_mask, cur_check_err)
    """
    a_h, b_h, z0 = geom["a_h"], geom["b_h"], geom["z0_hyp"]
    rho_sub_max = geom["rho_sub_max"]
    F1 = np.array([0.0, 0.0, geom["z_F1"]], dtype=float)
    F2 = np.array([0.0, 0.0, geom["z_F2"]], dtype=float)
    feed_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    k = feed.k

    # 1. 射线 F1 -> r_m 与双曲面上叶求交（确定副面反射点 r_s）
    d_vec = pos_main - F1[None, :]
    r_m_F1 = np.linalg.norm(d_vec, axis=1)
    s_r = d_vec / r_m_F1[:, None]

    dz0 = F1[2] - z0
    inv_a2 = 1.0 / (a_h * a_h)
    inv_b2 = 1.0 / (b_h * b_h)
    A = (s_r[:, 2] ** 2) * inv_a2 - (s_r[:, 0] ** 2 + s_r[:, 1] ** 2) * inv_b2
    B = 2.0 * (dz0 * s_r[:, 2] * inv_a2)
    C = (dz0 * dz0) * inv_a2 - 1.0
    disc = np.maximum(B * B - 4.0 * A * C, 0.0)
    sq_disc = np.sqrt(disc)
    t1 = (-B - sq_disc) / (2.0 * A)
    t2 = (-B + sq_disc) / (2.0 * A)
    t_hit = np.where((t1 > 0.0) & ((t1 < t2) | (t2 <= 0.0)), t1, t2)

    r_s = F1[None, :] + t_hit[:, None] * s_r
    rho_s = np.hypot(r_s[:, 0], r_s[:, 1])
    lit = (t_hit > 0.0) & (r_s[:, 2] > z0) & (rho_s <= rho_sub_max + 1e-12)

    # 2. 副面反射点处的法向与主曲率（Deschamps / Kouyoumjian-Pathak 散度因子）
    sq = np.sqrt(1.0 + (rho_s ** 2) / (b_h * b_h))
    zp = (a_h * rho_s) / (b_h * b_h * sq)
    zpp = a_h / (b_h * b_h * (sq ** 3))
    sq_slope = np.sqrt(1.0 + zp * zp)

    rx = np.where(rho_s > 1e-12, r_s[:, 0] / np.maximum(rho_s, 1e-12), 1.0)
    ry = np.where(rho_s > 1e-12, r_s[:, 1] / np.maximum(rho_s, 1e-12), 0.0)
    n_hat = np.stack([zp * rx / sq_slope, zp * ry / sq_slope, -1.0 / sq_slope], axis=-1)

    kappa1 = zpp / (sq_slope ** 3)
    kappa2 = a_h / (b_h * b_h * sq * sq_slope)

    v_i = r_s - F2[None, :]
    r_2 = np.linalg.norm(v_i, axis=1)
    s_i = v_i / r_2[:, None]
    cos_ti = np.einsum("ij,ij->i", -s_i, n_hat)

    rho1_r = 1.0 / (1.0 / r_2 + 2.0 * kappa1 / cos_ti)
    rho2_r = 1.0 / (1.0 / r_2 + 2.0 * kappa2 * cos_ti)
    cur_err = (
        float(np.max(np.abs(rho1_r[lit] - t_hit[lit]))),
        float(np.max(np.abs(rho2_r[lit] - t_hit[lit]))),
    )

    # 3. 传播散度因子与相位因子
    s_prop = np.linalg.norm(pos_main - r_s, axis=1)
    df_go = np.sqrt((rho1_r * rho2_r) / ((rho1_r + s_prop) * (rho2_r + s_prop)))
    phase_prop = np.exp(-1j * k * s_prop)

    # 4. 馈源入射场在副面做 PEC 反射
    E_i, H_i = feed.fields(r_s, F2, feed_axis)
    E_r0 = -E_i + 2.0 * np.einsum("ij,ij->i", n_hat, E_i)[:, None] * n_hat
    H_r0 = H_i - 2.0 * np.einsum("ij,ij->i", n_hat, H_i)[:, None] * n_hat

    factor = (df_go * phase_prop * lit.astype(float))[:, None]
    return E_r0 * factor, H_r0 * factor, lit, cur_err
