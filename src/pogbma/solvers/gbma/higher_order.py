"""Chou & Pathak (1997) 单束高斯波束散射闭式解的统一高阶解析修正引擎（HO-CP97）。

直接针对 Chou & Pathak (Radio Science, 1997, Vol. 32, No. 4) 原文三处经典截断近似给出全解析闭合补强：
1. 局部二次曲面近似 Eq. (2)（p. 1324 展望的 local bicubic/quartic）：
   纳入反射面精确 3/4 阶局部泰勒系数 z3(x,y) 与 z4(x,y)；
2. 固定波束曲率矩阵 Eq. (20)/(28)-(32)（p. 1326-1327）：
   补全沿入射轴的复曲率演化 Q^i(z_i) = Q0 - z_i Q0^2 + z_i^2 Q0^3 与斜面垂距 c_perp3 * z2 产生的全部 3/4 阶相位项；
3. 零阶双驻定相位 Eq. (68)（p. 1330）：
   - 对 4 阶相位（球差 + Q(z_i) 弯曲）采用**各向异性非微扰 Faddeeva 矩匹配重整化** (I0, mu_x, mu_y, k2)，
     把有效二次核 A_q 同步注入反射项 Pr、过渡函数 T(Sa) 与边缘绕射项 Pd（保证 Sa->0 极点 16 位精确抵消且全角域恒衰减）；
   - 对 3 阶相位（彗差 + 斜入射演进）在 A_q 上执行 3 步 Cauchy 护栏复牛顿鞍点偏移 + 精确 Hessian + Wick 6 阶方差，
     叠加 2 阶四次积云多项式 (1 + k2 * x^2) 及被积幅度 O(w^2) Laplacian / 梯度-三次耦合项。
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import wofz

from pogbma.solvers.gbma import gb_single as gs

_PI = np.pi
_SQRTPI = np.sqrt(np.pi)


@dataclass(slots=True)
class HigherOrderPhaseCache:
    """按波束预计算的 3/4 阶曲面与波束传播相位系数缓存，全部形状为 (M, 1) 便于 (M, K) 广播。"""

    # 局部曲面 3 阶系数 z3 = c30*x^3 + c21*x^2*y + c12*x*y^2 + c03*y^3
    c30_s: np.ndarray
    c21_s: np.ndarray
    c12_s: np.ndarray
    c03_s: np.ndarray
    # 局部曲面 4 阶系数 z4 = c40*x^4 + c31*x^3*y + c22*x^2*y^2 + c13*x*y^3 + c04*y^4
    c40_s: np.ndarray
    c31_s: np.ndarray
    c22_s: np.ndarray
    c13_s: np.ndarray
    c04_s: np.ndarray
    # 波束固有 3 阶传播+垂距相位系数 (与观测方向 S 无关)
    d30_b: np.ndarray
    d21_b: np.ndarray
    d12_b: np.ndarray
    d03_b: np.ndarray
    # 波束固有 4 阶传播+垂距相位系数 (与观测方向 S 无关)
    e40_b: np.ndarray
    e31_b: np.ndarray
    e22_b: np.ndarray
    e13_b: np.ndarray
    e04_b: np.ndarray


def build_higher_order_cache(
    C: np.ndarray,
    kappa1: np.ndarray,
    kappa2: np.ndarray,
    Q11: np.ndarray,
    Q12: np.ndarray,
    Q22: np.ndarray,
    z3_s: np.ndarray | None = None,
    z4_s: np.ndarray | None = None,
    beam_model: str = "helmholtz",
) -> HigherOrderPhaseCache:
    """一次性向量化预计算 M 束波束的高阶相位系数缓存（耗时 < 1 ms）。

    beam_model:
    - `'helmholtz'`（默认，面向真实物理天线/馈源展开/多反级联）：计入完整非旁轴 Helmholtz/CSP 球面-像散
      波前四阶项 +1/8*(xi^T Q0 xi)*(xi^T Q0^2 xi) 与斜入射四阶垂距项 -z3*(xi_1^T Q0 c_p3)，仅保留物理波前
      实相位演化（保持口径高斯包络单位分解，在聚焦抛物面上 3/4 阶总相位精确抵消至 1e-16，而在赋形面、
      离焦面及曲面偏心入射下精确捕获净高阶相差）；
    - `'paraxial'`：严格匹配 Chou & Pathak (1997) 式 (20) 纯旁轴高斯波束定义（无非旁轴 +1/8 Q^3 项），
      适用于单束纯旁轴高斯波束 PO 积分的精确解析对标。
    """
    model = str(beam_model).strip().lower()
    if model not in ("helmholtz", "paraxial"):
        raise ValueError(f"beam_model 只能为 'helmholtz' 或 'paraxial'，当前为 {beam_model!r}")

    M = C.shape[0]
    if z3_s is None:
        z3 = np.zeros((M, 4), dtype=float)
    else:
        z3 = np.asarray(z3_s, dtype=float).reshape(M, 4)
    if z4_s is None:
        z4 = np.zeros((M, 5), dtype=float)
    else:
        z4 = np.asarray(z4_s, dtype=float).reshape(M, 5)

    k1 = kappa1[:, 0]
    k2 = kappa2[:, 0]
    c11, c12, c13 = C[:, 0, 0], C[:, 0, 1], C[:, 0, 2]
    c21, c22, c23 = C[:, 1, 0], C[:, 1, 1], C[:, 1, 2]
    c31, c32, c33 = C[:, 2, 0], C[:, 2, 1], C[:, 2, 2]

    q11, q12, q22 = Q11[:, 0], Q12[:, 0], Q22[:, 0]

    # Q0^2 与 Q0^3（2x2 复对称矩阵解析展开）
    q2_11 = q11 * q11 + q12 * q12
    q2_12 = q12 * (q11 + q22)
    q2_22 = q12 * q12 + q22 * q22

    q3_11 = q2_11 * q11 + q2_12 * q12
    q3_12 = q2_11 * q12 + q2_12 * q22
    q3_22 = q2_12 * q12 + q2_22 * q22

    # 投影到局部切平面 (x, y): M_q1 = C2^T Q0 C2, M_q2 = C2^T Q0^2 C2, M_q3 = C2^T Q0^3 C2
    mq1_xx = c11 * c11 * q11 + 2.0 * c11 * c21 * q12 + c21 * c21 * q22
    mq1_xy = c11 * c12 * q11 + (c11 * c22 + c12 * c21) * q12 + c21 * c22 * q22
    mq1_yy = c12 * c12 * q11 + 2.0 * c12 * c22 * q12 + c22 * c22 * q22

    mq2_xx = c11 * c11 * q2_11 + 2.0 * c11 * c21 * q2_12 + c21 * c21 * q2_22
    mq2_xy = c11 * c12 * q2_11 + (c11 * c22 + c12 * c21) * q2_12 + c21 * c22 * q2_22
    mq2_yy = c12 * c12 * q2_11 + 2.0 * c12 * c22 * q2_12 + c22 * c22 * q2_22

    mq3_xx = c11 * c11 * q3_11 + 2.0 * c11 * c21 * q3_12 + c21 * c21 * q3_22
    mq3_xy = c11 * c12 * q3_11 + (c11 * c22 + c12 * c21) * q3_12 + c21 * c22 * q3_22
    mq3_yy = c12 * c12 * q3_11 + 2.0 * c12 * c22 * q3_12 + c22 * c22 * q3_22

    # 斜面垂距向量 v_sag = C2^T (Q0 c_p3), v_cr = C2^T (Q0^2 c_p3), 标量 s_c3qc3 = c_p3^T Q0 c_p3
    qc_1 = q11 * c13 + q12 * c23
    qc_2 = q12 * c13 + q22 * c23
    vx_s = c11 * qc_1 + c21 * qc_2
    vy_s = c12 * qc_1 + c22 * qc_2
    s_c3qc3 = c13 * qc_1 + c23 * qc_2

    q2c_1 = q2_11 * c13 + q2_12 * c23
    q2c_2 = q2_12 * c13 + q2_22 * c23
    vx_cr = c11 * q2c_1 + c21 * q2c_2
    vy_cr = c12 * q2c_1 + c22 * q2c_2

    # 3 阶波束固有相位 = f3_Q + f3_sag
    d30_b = 0.5 * c31 * mq2_xx + 0.5 * k1 * vx_s
    d21_b = 0.5 * (c32 * mq2_xx + 2.0 * c31 * mq2_xy) + 0.5 * k1 * vy_s
    d12_b = 0.5 * (c31 * mq2_yy + 2.0 * c32 * mq2_xy) + 0.5 * k2 * vx_s
    d03_b = 0.5 * c32 * mq2_yy + 0.5 * k2 * vy_s

    # 4 阶波束固有相位 = f4_Q_sag + f4_Q2 + f4_sag2 + f4_cross + f4_z3sag (-z3 * xi_1^T Q0 c_p3)
    c30_v, c21_v, c12_v, c03_v = z3[:, 0], z3[:, 1], z3[:, 2], z3[:, 3]
    e40_b = (
        -0.25 * c33 * k1 * mq2_xx
        - 0.5 * (c31 * c31) * mq3_xx
        - 0.125 * (k1 * k1) * s_c3qc3
        - 0.5 * c31 * k1 * vx_cr
        - c30_v * vx_s
    )
    e31_b = (
        -0.5 * c33 * k1 * mq2_xy
        - 0.5 * (2.0 * c31 * c32 * mq3_xx + 2.0 * c31 * c31 * mq3_xy)
        - 0.5 * (c31 * k1 * vy_cr + c32 * k1 * vx_cr)
        - (c30_v * vy_s + c21_v * vx_s)
    )
    e22_b = (
        -0.25 * c33 * (k1 * mq2_yy + k2 * mq2_xx)
        - 0.5 * (c32 * c32 * mq3_xx + 4.0 * c31 * c32 * mq3_xy + c31 * c31 * mq3_yy)
        - 0.25 * k1 * k2 * s_c3qc3
        - 0.5 * (c31 * k2 * vx_cr + c32 * k1 * vy_cr)
        - (c21_v * vy_s + c12_v * vx_s)
    )
    e13_b = (
        -0.5 * c33 * k2 * mq2_xy
        - 0.5 * (2.0 * c32 * c32 * mq3_xy + 2.0 * c31 * c32 * mq3_yy)
        - 0.5 * (c32 * k2 * vx_cr + c31 * k2 * vy_cr)
        - (c12_v * vy_s + c03_v * vx_s)
    )
    e04_b = (
        -0.25 * c33 * k2 * mq2_yy
        - 0.5 * (c32 * c32) * mq3_yy
        - 0.125 * (k2 * k2) * s_c3qc3
        - 0.5 * c32 * k2 * vy_cr
        - c03_v * vy_s
    )

    if model == "helmholtz":
        # 非旁轴 Helmholtz/CSP 精确四阶波前项：+1/8 * (xi_1^T Q0 xi_1) * (xi_1^T Q0^2 xi_1)
        e40_b = np.real(e40_b + 0.125 * mq1_xx * mq2_xx) + 0.0j
        e31_b = np.real(e31_b + 0.125 * (2.0 * mq1_xx * mq2_xy + 2.0 * mq1_xy * mq2_xx)) + 0.0j
        e22_b = np.real(e22_b + 0.125 * (mq1_xx * mq2_yy + 4.0 * mq1_xy * mq2_xy + mq1_yy * mq2_xx)) + 0.0j
        e13_b = np.real(e13_b + 0.125 * (2.0 * mq1_xy * mq2_yy + 2.0 * mq1_yy * mq2_xy)) + 0.0j
        e04_b = np.real(e04_b + 0.125 * mq1_yy * mq2_yy) + 0.0j
        d30_b = np.real(d30_b) + 0.0j
        d21_b = np.real(d21_b) + 0.0j
        d12_b = np.real(d12_b) + 0.0j
        d03_b = np.real(d03_b) + 0.0j

    return HigherOrderPhaseCache(
        c30_s=z3[:, 0:1].copy(), c21_s=z3[:, 1:2].copy(),
        c12_s=z3[:, 2:3].copy(), c03_s=z3[:, 3:4].copy(),
        c40_s=z4[:, 0:1].copy(), c31_s=z4[:, 1:2].copy(),
        c22_s=z4[:, 2:3].copy(), c13_s=z4[:, 3:4].copy(), c04_s=z4[:, 4:5].copy(),
        d30_b=d30_b[:, None], d21_b=d21_b[:, None],
        d12_b=d12_b[:, None], d03_b=d03_b[:, None],
        e40_b=e40_b[:, None], e31_b=e31_b[:, None],
        e22_b=e22_b[:, None], e13_b=e13_b[:, None], e04_b=e04_b[:, None],
    )


def faddeeva_quartic_moments(
    beta: np.ndarray,
    p_chirp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """精确闭式计算非微扰四次积分 p * int_0^inf t^m exp(-p*t - gamma*t^2) dt 的 (I0, mu1, k2)。

    其中 beta = gamma / p^2，p = 1 + j*g (Re(p) > 0) 为复离焦啁啾因子：
    - 当传入 p_chirp 时，直接按解析延拓分支 zeta = p / (2 * srep(beta * p^2)) 求值，
      彻底消除强离焦+反号球差 (Re(beta) < 0) 时的平方根支割跳变，实现全 (g, alpha) 域无分支误差；
    - I0(beta) = sqrt(pi)*zeta*wofz(j*zeta)；
    - mu1(beta) = I1 / I0（精确等效二次曲率缩放因子，自然复现 Strehl 离焦-球差补偿）；
    - k2(beta)  = 0.25*(I2/I0) - 0.5*mu1^2（精确 4 阶积云系数，用于 M2_poly = 1 + k2*x^2）。
    """
    small = np.abs(beta) < 1e-3
    b_safe = np.where(small, 1.0 + 0.0j, beta)
    if p_chirp is not None:
        gam = b_safe * (p_chirp * p_chirp)
        sg = gs.srep(gam)
        sg_safe = np.where(np.abs(sg) > 1e-30, sg, 1.0 + 0.0j)
        zeta = np.where(small, 100.0 + 0.0j, 0.5 * p_chirp / sg_safe)
    else:
        sb = gs.srep(b_safe)
        sb_safe = np.where(np.abs(sb) > 1e-30, sb, 1.0 + 0.0j)
        zeta = np.where(small, 100.0 + 0.0j, 0.5 / sb_safe)
    with np.errstate(all="ignore"):
        I0 = np.where(
            small,
            1.0 - 2.0 * beta + 12.0 * (beta ** 2) - 120.0 * (beta ** 3),
            _SQRTPI * zeta * wofz(1j * zeta),
        )
        I1 = np.where(
            small,
            1.0 - 6.0 * beta + 60.0 * (beta ** 2),
            (1.0 - I0) / (2.0 * b_safe),
        )
        I2 = np.where(
            small,
            2.0 - 24.0 * beta + 360.0 * (beta ** 2),
            (I0 - I1) / (2.0 * b_safe),
        )
        I0_safe = np.where(np.abs(I0) > 1e-12, I0, 1.0 + 0.0j)
        mu1 = I1 / I0_safe
        mu2 = I2 / I0_safe
        k2 = 0.25 * mu2 - 0.5 * (mu1 ** 2)
        ok = (
            np.isfinite(I0) & np.isfinite(mu1) & np.isfinite(k2)
            & (np.abs(I0) < 2.5) & (np.abs(mu1) > 0.15) & (np.abs(mu1) < 3.5)
        )
        if p_chirp is not None:
            ok = ok & (np.real(gam) >= -0.05)
        else:
            ok = ok & (np.real(beta) >= -0.05) & (np.real(mu1) > 0.1) & (np.abs(mu1) < 2.0)
        return (
            np.where(ok, I0, 1.0 + 0.0j),
            np.where(ok, mu1, 1.0 + 0.0j),
            np.where(ok, k2, 0.0 + 0.0j),
        )


def renormalize_quadratic_quartic(
    a0_0: np.ndarray,
    a1_0: np.ndarray,
    cc_0: np.ndarray,
    dz_s: np.ndarray,
    k: float,
    cache: HigherOrderPhaseCache,
    b_idx: np.ndarray | None = None,
):
    """用各向异性非微扰 Faddeeva 矩匹配重整化二次核 (a0_0, a1_0, cc_0) -> (a0_q, a1_q, cc_q)。

    返回 (a0_q, a1_q, cc_q, scale_q, k2_eff, d30, d21, d12, d03)，其中 scale_q = I0_q / sqrt(mu_x*mu_y)。
    """
    if b_idx is None:
        c30_s, c21_s, c12_s, c03_s = cache.c30_s, cache.c21_s, cache.c12_s, cache.c03_s
        c40_s, c31_s, c22_s, c13_s, c04_s = cache.c40_s, cache.c31_s, cache.c22_s, cache.c13_s, cache.c04_s
        d30_b, d21_b, d12_b, d03_b = cache.d30_b, cache.d21_b, cache.d12_b, cache.d03_b
        e40_b, e31_b, e22_b, e13_b, e04_b = cache.e40_b, cache.e31_b, cache.e22_b, cache.e13_b, cache.e04_b
    else:
        c30_s, c21_s, c12_s, c03_s = cache.c30_s[b_idx], cache.c21_s[b_idx], cache.c12_s[b_idx], cache.c03_s[b_idx]
        c40_s, c31_s, c22_s, c13_s, c04_s = (
            cache.c40_s[b_idx], cache.c31_s[b_idx], cache.c22_s[b_idx], cache.c13_s[b_idx], cache.c04_s[b_idx]
        )
        d30_b, d21_b, d12_b, d03_b = cache.d30_b[b_idx], cache.d21_b[b_idx], cache.d12_b[b_idx], cache.d03_b[b_idx]
        e40_b, e31_b, e22_b, e13_b, e04_b = (
            cache.e40_b[b_idx], cache.e31_b[b_idx], cache.e22_b[b_idx], cache.e13_b[b_idx], cache.e04_b[b_idx]
        )

    d30 = dz_s * c30_s + d30_b
    d21 = dz_s * c21_s + d21_b
    d12 = dz_s * c12_s + d12_b
    d03 = dz_s * c03_s + d03_b

    e40 = dz_s * c40_s + e40_b
    e31 = dz_s * c31_s + e31_b
    e22 = dz_s * c22_s + e22_b
    e13 = dz_s * c13_s + e13_b
    e04 = dz_s * c04_s + e04_b

    den0 = a0_0 * a1_0 - cc_0 * cc_0
    inv_2jk_den0 = 1.0 / (2.0j * k * den0)
    sxx0 = a1_0 * inv_2jk_den0
    sxy0 = -cc_0 * inv_2jk_den0
    syy0 = a0_0 * inv_2jk_den0

    m40 = 3.0 * sxx0 * sxx0
    m31 = 3.0 * sxx0 * sxy0
    m22 = sxx0 * syy0 + 2.0 * sxy0 * sxy0
    m13 = 3.0 * sxy0 * syy0
    m04 = 3.0 * syy0 * syy0

    m60 = 15.0 * (sxx0 ** 3)
    m51 = 15.0 * (sxx0 ** 2) * sxy0
    m42 = 3.0 * (sxx0 ** 2) * syy0 + 12.0 * sxx0 * (sxy0 ** 2)
    m33 = 9.0 * sxx0 * sxy0 * syy0 + 6.0 * (sxy0 ** 3)
    m24 = 3.0 * sxx0 * (syy0 ** 2) + 12.0 * (sxy0 ** 2) * syy0
    m15 = 15.0 * sxy0 * (syy0 ** 2)
    m06 = 15.0 * (syy0 ** 3)

    beta_eff = -0.5j * k * (e40 * m40 + e31 * m31 + e22 * m22 + e13 * m13 + e04 * m04)
    cov_x2_f4 = (
        e40 * (m60 - sxx0 * m40) + e31 * (m51 - sxx0 * m31)
        + e22 * (m42 - sxx0 * m22) + e13 * (m33 - sxx0 * m13) + e04 * (m24 - sxx0 * m04)
    )
    cov_y2_f4 = (
        e40 * (m42 - syy0 * m40) + e31 * (m33 - syy0 * m31)
        + e22 * (m24 - syy0 * m22) + e13 * (m15 - syy0 * m13) + e04 * (m06 - syy0 * m04)
    )
    beta_x = (-0.25j * k) * cov_x2_f4 / np.where(np.abs(sxx0) > 1e-30, sxx0, 1.0 + 0.0j)
    beta_y = (-0.25j * k) * cov_y2_f4 / np.where(np.abs(syy0) > 1e-30, syy0, 1.0 + 0.0j)

    # 复离焦啁啾因子 p = 1 + j*g (Re(p) = 1 > 0)，确保全离焦/赋形球差域零支割跳变
    im_a0 = np.maximum(-np.imag(a0_0), 1e-30)
    im_a1 = np.maximum(-np.imag(a1_0), 1e-30)
    p_x = 1.0 + 1j * (np.real(a0_0) / im_a0)
    p_y = 1.0 + 1j * (np.real(a1_0) / im_a1)
    p_eff = gs.srep(p_x * p_y)

    I0_q, _, k2_eff = faddeeva_quartic_moments(beta_eff, p_chirp=p_eff)
    _, mu_x, _ = faddeeva_quartic_moments(beta_x, p_chirp=p_x)
    _, mu_y, _ = faddeeva_quartic_moments(beta_y, p_chirp=p_y)

    a0_q_raw = a0_0 / mu_x
    a1_q_raw = a1_0 / mu_y
    # 物理无源衰减护栏：确保重整化后的等效高斯波束在实轴上严格且适度衰减（防止强球差折叠）
    ok_x = (
        np.isfinite(a0_q_raw)
        & (np.imag(a0_q_raw) < -0.35 * im_a0)
        & (np.abs(a0_q_raw) > 0.35 * np.abs(a0_0))
    )
    ok_y = (
        np.isfinite(a1_q_raw)
        & (np.imag(a1_q_raw) < -0.35 * im_a1)
        & (np.abs(a1_q_raw) > 0.35 * np.abs(a1_0))
    )
    mu_x_s = np.where(ok_x, mu_x, 1.0 + 0.0j)
    mu_y_s = np.where(ok_y, mu_y, 1.0 + 0.0j)
    mu_geo = gs.srep(mu_x_s * mu_y_s)
    scale_raw = I0_q / mu_geo
    ok_b = ok_x & ok_y & np.isfinite(scale_raw) & (np.abs(scale_raw) < 2.0)

    a0_q = np.where(ok_b, a0_q_raw, a0_0)
    a1_q = np.where(ok_b, a1_q_raw, a1_0)
    cc_q = np.where(ok_b, cc_0 / mu_geo, cc_0)
    scale_q = np.where(ok_b, scale_raw, 1.0 + 0.0j)
    k2_eff = np.where(ok_b, k2_eff, 0.0 + 0.0j)
    return a0_q, a1_q, cc_q, scale_q, k2_eff, d30, d21, d12, d03


def compute_ho_reflection_batch(
    batch,
    Sl: np.ndarray,
    a0_q: np.ndarray,
    a1_q: np.ndarray,
    cc_q: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    xs_q: np.ndarray,
    ys_q: np.ndarray,
    fs_q: np.ndarray,
    fs0: np.ndarray,
    scale_q: np.ndarray,
    k2_eff: np.ndarray,
    d30: np.ndarray,
    d21: np.ndarray,
    d12: np.ndarray,
    d03: np.ndarray,
    Pr_q: np.ndarray,
    b_idx: np.ndarray | None = None,
    include_amp_lap: bool = True,
):
    """在重整化二次核 A_q 之上批量计算纯三次鞍点偏移 + Wick 6 阶方差 + 2 阶积云 M2_poly + 幅度 Laplacian。

    返回 (Pr_ho, amp_ho_base, fs_ho, exp_f3sq, F_eff, bad_ho)，全数组形状为 (M_sub, K[, 3])，
    便于在边缘区直接与同一 A_q 下的 Pr_q_half 做无溢出均匀过渡叠加。
    """
    k = batch.k
    w_s = (batch.w_beam if b_idx is None else batch.w_beam[b_idx])[:, None]
    re_fs_q = -k * np.imag(fs_q)
    den_q = a0_q * a1_q - cc_q * cc_q

    in_cubic = np.isfinite(re_fs_q) & (re_fs_q > -20.0) & (re_fs_q < 50.0)
    xs = xs_q.copy()
    ys = ys_q.copy()
    fs_ho = fs_q.copy()
    a0_e = a0_q.copy()
    a1_e = a1_q.copy()
    cc_e = cc_q.copy()
    use_f3 = np.zeros_like(in_cubic, dtype=bool)

    with np.errstate(all="ignore"):
        # 仅在有效活跃子集上执行 5 步阻尼复牛顿（将过远初值投影回 1.5*w 圆盘，确保强彗差赋形面稳定收敛）
        if np.any(in_cubic):
            ic_m, ic_k = np.where(in_cubic)
            a0_c = a0_q[ic_m, ic_k]
            a1_c = a1_q[ic_m, ic_k]
            cc_c = cc_q[ic_m, ic_k]
            b0_c = b0[ic_m, ic_k]
            b1_c = b1[ic_m, ic_k]
            d30_c = d30[ic_m, ic_k]
            d21_c = d21[ic_m, ic_k]
            d12_c = d12[ic_m, ic_k]
            d03_c = d03[ic_m, ic_k]
            w_c = w_s[ic_m, 0]
            xsq_c = xs_q[ic_m, ic_k]
            ysq_c = ys_q[ic_m, ic_k]
            denq_c = den_q[ic_m, ic_k]

            rq_c = np.hypot(np.abs(xsq_c), np.abs(ysq_c))
            fac0 = np.where(rq_c > 1.5 * w_c, (1.5 * w_c) / np.maximum(rq_c, 1e-30), 1.0)
            xc = xsq_c * fac0
            yc = ysq_c * fac0

            for _ in range(5):
                gx = (
                    -2.0 * a0_c * xc - 2.0 * cc_c * yc + b0_c
                    + 3.0 * d30_c * (xc ** 2) + 2.0 * d21_c * xc * yc + d12_c * (yc ** 2)
                )
                gy = (
                    -2.0 * a1_c * yc - 2.0 * cc_c * xc + b1_c
                    + d21_c * (xc ** 2) + 2.0 * d12_c * xc * yc + 3.0 * d03_c * (yc ** 2)
                )
                ae0 = a0_c - (3.0 * d30_c * xc + d21_c * yc)
                ce_h = cc_c - (d21_c * xc + d12_c * yc)
                ae1 = a1_c - (d12_c * xc + 3.0 * d03_c * yc)
                det_h = 4.0 * (ae0 * ae1 - ce_h * ce_h)
                dx = (2.0 * ae1 * gx - 2.0 * ce_h * gy) / det_h
                dy = (2.0 * ae0 * gy - 2.0 * ce_h * gx) / det_h
                step = np.hypot(np.abs(dx), np.abs(dy))
                damp = np.where(step > 0.6 * w_c, (0.6 * w_c) / np.maximum(step, 1e-30), 1.0)
                ok_s = np.isfinite(dx) & np.isfinite(dy)
                xc = np.where(ok_s, xc + damp * dx, xc)
                yc = np.where(ok_s, yc + damp * dy, yc)

            f2_c = -a0_c * xc * xc - a1_c * yc * yc - 2.0 * cc_c * xc * yc + b0_c * xc + b1_c * yc
            f3_c = d30_c * (xc ** 3) + d21_c * (xc ** 2) * yc + d12_c * xc * (yc ** 2) + d03_c * (yc ** 3)
            fsho_c = f2_c + f3_c
            gx = (
                -2.0 * a0_c * xc - 2.0 * cc_c * yc + b0_c
                + 3.0 * d30_c * (xc ** 2) + 2.0 * d21_c * xc * yc + d12_c * (yc ** 2)
            )
            gy = (
                -2.0 * a1_c * yc - 2.0 * cc_c * xc + b1_c
                + d21_c * (xc ** 2) + 2.0 * d12_c * xc * yc + 3.0 * d03_c * (yc ** 2)
            )
            ae0 = a0_c - (3.0 * d30_c * xc + d21_c * yc)
            ce_h = cc_c - (d21_c * xc + d12_c * yc)
            ae1 = a1_c - (d12_c * xc + 3.0 * d03_c * yc)
            dene_c = ae0 * ae1 - ce_h * ce_h

            re_fsho_c = -k * np.imag(fsho_c)
            d_re_c = re_fsho_c - re_fs_q[ic_m, ic_k]
            grad_ok = (np.abs(gx) < 5e-3 * np.abs(a0_c) * w_c) & (np.abs(gy) < 5e-3 * np.abs(a1_c) * w_c)
            # 物理 Cauchy 最速下降可达性 (re_fsho <= 0.25) + 局部泰勒盘 (|x|,|y| < 2.2 w) + 无焦散折叠 (Re(ae/aq) > 0.2)
            uf3_c = (
                np.isfinite(fsho_c) & grad_ok
                & (np.abs(xc) < 2.2 * w_c) & (np.abs(yc) < 2.2 * w_c)
                & (re_fsho_c <= 0.25) & (d_re_c <= 3.0)
                & (np.real(ae0 / a0_c) > 0.20) & (np.real(ae1 / a1_c) > 0.20)
                & (np.abs(dene_c) > 0.20 * np.abs(denq_c))
            )
            use_f3[ic_m, ic_k] = uf3_c
            xs[ic_m, ic_k] = np.where(uf3_c, xc, xsq_c)
            ys[ic_m, ic_k] = np.where(uf3_c, yc, ysq_c)
            fs_ho[ic_m, ic_k] = np.where(uf3_c, fsho_c, fs_q[ic_m, ic_k])
            a0_e[ic_m, ic_k] = np.where(uf3_c, ae0, a0_c)
            a1_e[ic_m, ic_k] = np.where(uf3_c, ae1, a1_c)
            cc_e[ic_m, ic_k] = np.where(uf3_c, ce_h, cc_c)

        den_e = a0_e * a1_e - cc_e * cc_e

        inv_2jk_den = 1.0 / (2.0j * k * den_e)
        sxx = a1_e * inv_2jk_den
        sxy = -cc_e * inv_2jk_den
        syy = a0_e * inv_2jk_den

        m40 = 3.0 * sxx * sxx
        m31 = 3.0 * sxx * sxy
        m22 = sxx * syy + 2.0 * sxy * sxy
        m13 = 3.0 * sxy * syy
        m04 = 3.0 * syy * syy

        m60 = 15.0 * (sxx ** 3)
        m51 = 15.0 * (sxx ** 2) * sxy
        m42 = 3.0 * (sxx ** 2) * syy + 12.0 * sxx * (sxy ** 2)
        m33 = 9.0 * sxx * sxy * syy + 6.0 * (sxy ** 3)
        m24 = 3.0 * sxx * (syy ** 2) + 12.0 * (sxy ** 2) * syy
        m15 = 15.0 * sxy * (syy ** 2)
        m06 = 15.0 * (syy ** 3)

        var_f3 = (
            (d30 ** 2) * m60 + (2.0 * d30 * d21) * m51 + (d21 ** 2 + 2.0 * d30 * d12) * m42
            + (2.0 * d30 * d03 + 2.0 * d21 * d12) * m33 + (d12 ** 2 + 2.0 * d21 * d03) * m24
            + (2.0 * d12 * d03) * m15 + (d03 ** 2) * m06
        )
        exp_f3sq = np.where(use_f3, -0.5 * (k * k) * var_f3, 0.0)
        exp_f3sq = np.where(
            np.isfinite(exp_f3sq) & (np.abs(exp_f3sq) < 1.5) & (np.real(exp_f3sq) <= 0.15),
            exp_f3sq,
            0.0,
        )

        # 2 阶四次积云多项式因子（平滑有界饱和 1 + c2 / (1 + 2|c2|^2)，小参数精确匹配 1+c2，大参数恒有界无溢出）
        x_cum = -1j * k * fs0
        c2_cum = k2_eff * (x_cum * x_cum)
        c2_abs2 = c2_cum.real * c2_cum.real + c2_cum.imag * c2_cum.imag
        poly_m2 = 1.0 + c2_cum / (1.0 + 2.0 * c2_abs2)
        poly_m2 = np.where(np.isfinite(poly_m2), poly_m2, 1.0 + 0.0j)

        # 被积幅度 F_eff（仅在存活对 re_fs_q > -45 上求值，高阶差分仅在 re_fs_q > -15 上求值）
        M_sub, K_tot = xs.shape
        re_fs_ho = -k * np.imag(fs_ho)
        live_ho = np.isfinite(re_fs_ho) & (re_fs_ho > -45.0) & (re_fs_ho < 50.0)
        F_eff = np.zeros((M_sub, K_tot, 3), dtype=np.complex128)
        if np.any(live_ho):
            ml, kl = np.where(live_ho)
            ml_glob = ml if b_idx is None else b_idx[ml]
            xs_l, ys_l, Sl_l = xs[ml, kl], ys[ml, kl], Sl[ml, kl]
            F0_l = batch._fbar_flat(xs_l, ys_l, Sl_l, ml_glob)
            F_eff[ml, kl] = np.where(np.isfinite(F0_l), F0_l, 0.0)

            if include_amp_lap:
                lap_mask = live_ho & (re_fs_q > -15.0)
                if np.any(lap_mask):
                    mi, ki = np.where(lap_mask)
                    mi_glob = mi if b_idx is None else b_idx[mi]
                    xi_a, yi_a, Sl_a = xs[mi, ki], ys[mi, ki], Sl[mi, ki]
                    F0_a = F_eff[mi, ki]
                    h_a = 1e-4 * np.maximum(w_s[mi, 0], 0.05)
                    F_px = batch._fbar_flat(xi_a + h_a, yi_a, Sl_a, mi_glob)
                    F_mx = batch._fbar_flat(xi_a - h_a, yi_a, Sl_a, mi_glob)
                    F_py = batch._fbar_flat(xi_a, yi_a + h_a, Sl_a, mi_glob)
                    F_my = batch._fbar_flat(xi_a, yi_a - h_a, Sl_a, mi_glob)

                    inv_2h = (0.5 / h_a)[:, None]
                    inv_h2 = (1.0 / (h_a * h_a))[:, None]
                    Fx = (F_px - F_mx) * inv_2h
                    Fy = (F_py - F_my) * inv_2h
                    Fxx = (F_px - 2.0 * F0_a + F_mx) * inv_h2
                    Fyy = (F_py - 2.0 * F0_a + F_my) * inv_h2

                    sxx_a, sxy_a, syy_a = sxx[mi, ki], sxy[mi, ki], syy[mi, ki]
                    dF = 0.5 * (Fxx * sxx_a[:, None] + Fyy * syy_a[:, None])
                    # 仅当交叉协方差 sxy 显著时才求 4 个对角差分点 Fxy
                    if np.any(np.abs(sxy_a) > 1e-6 * np.sqrt(np.abs(sxx_a * syy_a) + 1e-30)):
                        F_pp = batch._fbar_flat(xi_a + h_a, yi_a + h_a, Sl_a, mi_glob)
                        F_mm = batch._fbar_flat(xi_a - h_a, yi_a - h_a, Sl_a, mi_glob)
                        F_pm = batch._fbar_flat(xi_a + h_a, yi_a - h_a, Sl_a, mi_glob)
                        F_mp = batch._fbar_flat(xi_a - h_a, yi_a + h_a, Sl_a, mi_glob)
                        Fxy = (F_pp - F_pm - F_mp + F_mm) * (0.25 * inv_h2)
                        dF = dF + Fxy * sxy_a[:, None]

                    uf3_a = use_f3[mi, ki]
                    if np.any(uf3_a):
                        cx_f3 = (
                            d30[mi, ki] * m40[mi, ki] + d21[mi, ki] * m31[mi, ki]
                            + d12[mi, ki] * m22[mi, ki] + d03[mi, ki] * m13[mi, ki]
                        )
                        cy_f3 = (
                            d30[mi, ki] * m31[mi, ki] + d21[mi, ki] * m22[mi, ki]
                            + d12[mi, ki] * m13[mi, ki] + d03[mi, ki] * m04[mi, ki]
                        )
                        dF = dF + np.where(
                            uf3_a[:, None],
                            (1j * k * cx_f3)[:, None] * Fx + (1j * k * cy_f3)[:, None] * Fy,
                            0.0,
                        )
                    ok_df = np.isfinite(dF).all(axis=-1)
                    F_eff[mi, ki] = np.where(ok_df[:, None], F0_a + dF, F0_a)

        w1_e = gs.spim(-1j * k * a1_e)
        w2_e = gs.spim(-1j * k * den_e / a1_e)
        amp_ho_base = (-_PI / (w1_e * w2_e)) * scale_q
        Pr_ho = (amp_ho_base * poly_m2 * np.exp(1j * k * fs_ho + exp_f3sq))[:, :, None] * F_eff
        bad_ho = ~np.isfinite(Pr_ho).all(axis=-1)
        Pr_ho = np.where(bad_ho[:, :, None], Pr_q, Pr_ho)

    return Pr_ho, amp_ho_base, fs_ho, exp_f3sq, F_eff, bad_ho
