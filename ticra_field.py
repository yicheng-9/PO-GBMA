"""TICRA/GRASP §4.1 归一化场单位（watt^(1/2)）、极化投影与数值安全工具。"""
import numpy as np

# 仅用于 f -> k = 2πf/C0 的唯一物理常数；场方程中不含 c, ε, μ, ζ
C0 = 299792458.0
DB_FLOOR = -400.0


def safe_db(x, floor_db: float = DB_FLOOR):
    """20*log10|x|，带明确 dB 下限，避免 +1e-30 污染或 -inf/nan。"""
    a = np.abs(np.asarray(x))
    out = np.full(a.shape, float(floor_db), dtype=float)
    ok = np.isfinite(a) & (a > 0.0)
    np.log10(a, out=out, where=ok)
    out[ok] *= 20.0
    np.maximum(out, floor_db, out=out)
    return float(out) if out.ndim == 0 else out


def neumaier_sum(x, axis: int = 0):
    """Neumaier 补偿求和，降低大项相消（如交叉极化积分）的舍入误差。"""
    x = np.moveaxis(np.asarray(x, dtype=np.complex128), axis, 0)
    s = np.zeros(x.shape[1:], dtype=np.complex128)
    c = np.zeros(x.shape[1:], dtype=np.complex128)
    for i in range(x.shape[0]):
        xi = x[i]
        t = s + xi
        bigger = np.abs(s) >= np.abs(xi)
        c = c + np.where(bigger, (s - t) + xi, (xi - t) + s)
        s = t
    return s + c


def spherical_hats(theta_deg, phi_deg):
    """§4.1.5 式 (4.56): 观测方向单位矢量 r̂, θ̂, φ̂。"""
    th = np.deg2rad(np.atleast_1d(np.asarray(theta_deg, dtype=float)))
    ph = np.deg2rad(np.atleast_1d(np.asarray(phi_deg, dtype=float)))
    th, ph = np.broadcast_arrays(th, ph)
    st, ct = np.sin(th), np.cos(th)
    sp, cp = np.sin(ph), np.cos(ph)
    z = np.zeros_like(th)
    r_hat = np.stack([st * cp, st * sp, ct], axis=-1)
    t_hat = np.stack([ct * cp, ct * sp, -st], axis=-1)
    p_hat = np.stack([-sp, cp, z], axis=-1)
    return r_hat, t_hat, p_hat


def project_polarization(E_far, theta_deg, phi_deg, kind: str = 'ludwig3'):
    """§4.1.5.1 式 (4.36)-(4.45): E1 = E·ê1*, E2 = E·ê2*。"""
    _, t_hat, p_hat = spherical_hats(theta_deg, phi_deg)
    ph = np.deg2rad(np.atleast_1d(np.asarray(phi_deg, dtype=float)))
    if ph.size == 1 and t_hat.shape[0] > 1:
        ph = np.broadcast_to(ph, (t_hat.shape[0],))
    sp, cp = np.sin(ph)[:, None], np.cos(ph)[:, None]

    kind_n = kind.strip().lower().replace('-', '').replace('_', '')
    if kind_n in ('thetaphi', 'tp'):
        e1, e2 = t_hat, p_hat
    elif kind_n in ('ludwig3', 'linear'):
        e1 = cp * t_hat - sp * p_hat
        e2 = sp * t_hat + cp * p_hat
    elif kind_n in ('circular', 'circ'):
        e_lx = cp * t_hat - sp * p_hat
        e_ly = sp * t_hat + cp * p_hat
        inv_s2 = 1.0 / np.sqrt(2.0)
        e1 = inv_s2 * (e_lx - 1j * e_ly)   # ê_rhc
        e2 = inv_s2 * (e_lx + 1j * e_ly)   # ê_lhc
    else:
        raise ValueError(f"未知极化类型: {kind!r}")

    E1 = np.sum(E_far * np.conj(e1), axis=-1)
    E2 = np.sum(E_far * np.conj(e2), axis=-1)
    return E1, E2


def save_cut_file(file_path: str, theta_deg, e1, e2=None, phi_deg: float = 0.0):
    """按 GRASP .cut 格式保存切面场。"""
    th = np.asarray(theta_deg, dtype=float)
    e1 = np.asarray(e1)
    e2 = np.zeros_like(e1) if e2 is None else np.asarray(e2)
    if th[0] > th[-1]:
        th, e1, e2 = th[::-1], e1[::-1], e2[::-1]
    step = th[1] - th[0] if th.size > 1 else 0.0
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write("Field data in cuts\n")
        f.write(f"{th[0]:.6f} {step:.6f} {len(th)} {phi_deg}\n")
        for a, b in zip(e1, e2):
            f.write(f"{a.real:.8e} {a.imag:.8e} {b.real:.8e} {b.imag:.8e}\n")