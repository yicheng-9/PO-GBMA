"""物理光学（PO）三维曲面电流远场积分器（归一化单位 watt^(1/2)）。

优化说明：
利用线性代数恒等式 ∑_i [J_i - (J_i·ŝ)ŝ] w_i exp(jk r_i·ŝ) = I(ŝ) - (I(ŝ)·ŝ)ŝ，
先通过 BLAS 矩阵乘法计算矢量电流谱 I(ŝ) = exp(jk S·r^T) @ (J * w)，
再在远场统一做横向投影 [I - (I·ŝ)ŝ]，完全消除 (M, N, 3) 三维广播临时数组。
"""
import numpy as np
from ticra_field import neumaier_sum, spherical_hats


def compute_po_far_field(positions, normals, weights, H_inc, k: float,
                         theta_deg, phi_deg: float, use_neumaier: bool = True):
    """计算归一化远场 E_far 与 H_far（watt^(1/2)），满足 |H_far| ≡ |E_far|。

    J     = 2 n̂ × H_inc
    E_far = -j k²/(4π) ∬ [J - (J·ŝ)ŝ] exp(j k ŝ·r') dS'
    H_far = ŝ × E_far    (§4.1.2 式 4.17)
    """
    S, _, _ = spherical_hats(theta_deg, phi_deg)    # (N, 3)
    S_T = S.T                                       # (3, N)
    Js_w = 2.0 * np.cross(normals, H_inc) * weights[:, None]  # (M, 3)

    M, N = Js_w.shape[0], S.shape[0]
    chunk = max(1, min(M, int(1.5e8 // max(N * 16, 1))))
    n_chunks = (M + chunk - 1) // chunk

    if use_neumaier:
        stack = np.empty((n_chunks, N, 3), dtype=np.complex128)
    else:
        I_total = np.zeros((N, 3), dtype=np.complex128)

    for idx, c0 in enumerate(range(0, M, chunk)):
        c1 = min(c0 + chunk, M)
        dot_n_s = normals[c0:c1] @ S_T              # (c, N)
        phase = np.exp(1j * k * (positions[c0:c1] @ S_T))
        if not np.all(dot_n_s > 0.0):
            phase = np.where(dot_n_s > 0.0, phase, 0.0)

        # BLAS 矩阵乘: (N, c) @ (c, 3) -> (N, 3)
        part = phase.T @ Js_w[c0:c1]
        if use_neumaier:
            stack[idx] = part
        else:
            I_total += part

    if use_neumaier:
        I_total = neumaier_sum(stack, axis=0)

    s_dot_I = np.sum(I_total * S, axis=-1, keepdims=True)
    I_trans = I_total - S * s_dot_I
    E_far = -1j * (k * k) / (4.0 * np.pi) * I_trans
    H_far = np.cross(S, E_far)
    return E_far, H_far