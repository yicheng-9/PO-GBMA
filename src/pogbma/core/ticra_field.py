"""TICRA/GRASP §4.1 归一化场单位（watt^(1/2)）、极化投影、.cut 读写与 GRASP 误差定量评估。"""
from __future__ import annotations
from pathlib import Path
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


def project_polarization(E_far, theta_deg, phi_deg, kind: str = "ludwig3"):
    """§4.1.5.1 式 (4.36)-(4.45): E1 = E·ê1*, E2 = E·ê2*。"""
    _, t_hat, p_hat = spherical_hats(theta_deg, phi_deg)
    ph = np.deg2rad(np.atleast_1d(np.asarray(phi_deg, dtype=float)))
    if ph.size == 1 and t_hat.shape[0] > 1:
        ph = np.broadcast_to(ph, (t_hat.shape[0],))
    sp, cp = np.sin(ph)[:, None], np.cos(ph)[:, None]

    kind_n = kind.strip().lower().replace("-", "").replace("_", "")
    if kind_n in ("thetaphi", "tp"):
        e1, e2 = t_hat, p_hat
    elif kind_n in ("ludwig3", "linear"):
        e1 = cp * t_hat - sp * p_hat
        e2 = sp * t_hat + cp * p_hat
    elif kind_n in ("circular", "circ"):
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


def save_cut_file(file_path: str | Path, theta_deg, e1, e2=None, phi_deg: float = 0.0,
                  icomp: int = 3, icut: int = 1, ncomp: int = 2):
    """按 GRASP .cut 格式保存单个切面场（支持同时写入 CO/e1 与 CX/e2）。"""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    th = np.asarray(theta_deg, dtype=float)
    e1 = np.asarray(e1, dtype=np.complex128)
    e2 = np.zeros_like(e1) if e2 is None else np.asarray(e2, dtype=np.complex128)
    if th.size > 1 and th[0] > th[-1]:
        th, e1, e2 = th[::-1], e1[::-1], e2[::-1]
    step = th[1] - th[0] if th.size > 1 else 0.0
    with path.open("w", encoding="utf-8") as f:
        f.write("Field data in cuts\n")
        f.write(f"{th[0]:.6f} {step:.6f} {len(th)} {phi_deg} {icomp} {icut} {ncomp}\n")
        for a, b in zip(e1, e2):
            f.write(f"{a.real:.8e} {a.imag:.8e} {b.real:.8e} {b.imag:.8e}\n")


def save_combined_cut_file(file_path: str | Path, cuts: list[dict],
                           icomp: int = 3, icut: int = 1, ncomp: int = 2):
    """将多个 φ 切面的 CO (e1) 与 CX (e2) 合并保存为标准 GRASP 多切面 .cut 文件。

    cuts 中每个 dict 需包含: 'theta', 'phi', 'e1', 可选 'e2'。
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in cuts:
            th = np.asarray(c["theta"], dtype=float)
            e1 = np.asarray(c["e1"], dtype=np.complex128)
            e2 = np.zeros_like(e1) if c.get("e2") is None else np.asarray(c["e2"], dtype=np.complex128)
            phi_deg = float(c.get("phi", 0.0))
            if th.size > 1 and th[0] > th[-1]:
                th, e1, e2 = th[::-1], e1[::-1], e2[::-1]
            step = th[1] - th[0] if th.size > 1 else 0.0
            f.write("Field data in cuts\n")
            f.write(f"{th[0]:.6f} {step:.6f} {len(th)} {phi_deg} {icomp} {icut} {ncomp}\n")
            for a, b in zip(e1, e2):
                f.write(f"{a.real:.8e} {a.imag:.8e} {b.real:.8e} {b.imag:.8e}\n")


def load_cut_file(file_path: str | Path) -> list[dict]:
    """解析标准 GRASP .cut 文件，完整保留复场 e1 (CO)、e2 (CX) 及分通道 dBi 增益。

    返回 list[dict]，每项包含:
        'theta'    : (N,) 角度数组 (deg)
        'phi'      : float 切面方位角 (deg)
        'e1'       : (N,) complex128 主极化/第一分量复场
        'e2'       : (N,) complex128 交叉极化/第二分量复场
        'co_dbi'   : (N,) float 20*log10|e1|
        'cx_dbi'   : (N,) float 20*log10|e2|
        'total_dbi': (N,) float 10*log10(|e1|^2 + |e2|^2)
        'gain_dbi' : (N,) float 与旧接口兼容，默认等于 co_dbi（仅分离 CO，不再混入 CX）
    """
    path = Path(file_path)
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    cuts: list[dict] = []
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        line = lines[i].strip()
        if line.startswith("Field data in cuts"):
            i += 1
            if i >= n_lines:
                break
            param = lines[i].split()
            start_angle = float(param[0])
            step = float(param[1])
            num_points = int(param[2])
            phi_angle = float(param[3])
            theta = start_angle + np.arange(num_points, dtype=float) * step

            e1 = np.zeros(num_points, dtype=np.complex128)
            e2 = np.zeros(num_points, dtype=np.complex128)
            for k_idx in range(num_points):
                row_idx = i + 1 + k_idx
                if row_idx >= n_lines:
                    break
                vals = lines[row_idx].split()
                if len(vals) >= 4:
                    e1[k_idx] = float(vals[0]) + 1j * float(vals[1])
                    e2[k_idx] = float(vals[2]) + 1j * float(vals[3])
                elif len(vals) >= 2:
                    e1[k_idx] = float(vals[0]) + 1j * float(vals[1])

            co_dbi = safe_db(e1)
            cx_dbi = safe_db(e2)
            total_dbi = safe_db(np.hypot(np.abs(e1), np.abs(e2)))
            cuts.append({
                "theta": theta,
                "phi": phi_angle,
                "e1": e1,
                "e2": e2,
                "co_dbi": co_dbi,
                "cx_dbi": cx_dbi,
                "total_dbi": total_dbi,
                "gain_dbi": co_dbi,
            })
            i += num_points + 1
        else:
            i += 1
    return cuts


def compare_pattern_cuts(ref_cut: dict, test_cut: dict,
                         component: str = "co",
                         theta_window: tuple[float, float] | None = None) -> dict:
    """在公共角度网格上定量对比两条切面方向图（如 GRASP 基准 vs GBMA/FPO）。

    当两曲线采样步长不同时，自动将基准复场插值到待测曲线位于重叠窗口内的角度点上。
    返回峰值增益差、幅度相对误差（最大/RMS, dB）与相位对齐后的复矢量相对误差（最大/RMS, dB）。
    """
    comp = component.strip().lower()
    if comp in ("co", "e1"):
        f_ref_all = np.asarray(ref_cut["e1"], dtype=np.complex128)
        f_tst_all = np.asarray(test_cut["e1"], dtype=np.complex128)
    elif comp in ("cx", "e2"):
        f_ref_all = np.asarray(ref_cut["e2"], dtype=np.complex128)
        f_tst_all = np.asarray(test_cut["e2"], dtype=np.complex128)
    else:
        raise ValueError(f"component 只能是 'co'/'e1' 或 'cx'/'e2'，当前为 {component!r}")

    th_ref = np.asarray(ref_cut["theta"], dtype=float)
    th_tst = np.asarray(test_cut["theta"], dtype=float)
    if th_ref[0] > th_ref[-1]:
        th_ref, f_ref_all = th_ref[::-1], f_ref_all[::-1]
    if th_tst[0] > th_tst[-1]:
        th_tst, f_tst_all = th_tst[::-1], f_tst_all[::-1]

    lo = max(float(th_ref[0]), float(th_tst[0]))
    hi = min(float(th_ref[-1]), float(th_tst[-1]))
    if theta_window is not None:
        lo = max(lo, float(theta_window[0]))
        hi = min(hi, float(theta_window[1]))
    mask = (th_tst >= lo - 1e-9) & (th_tst <= hi + 1e-9)
    if not np.any(mask):
        raise ValueError(f"两条方向图在 [{lo}, {hi}]° 内无重叠角度点")

    th_eval = th_tst[mask]
    f_tst = f_tst_all[mask]
    f_ref = (
        np.interp(th_eval, th_ref, f_ref_all.real)
        + 1j * np.interp(th_eval, th_ref, f_ref_all.imag)
    )

    amp_ref = np.abs(f_ref)
    amp_tst = np.abs(f_tst)
    pk_ref = float(np.max(amp_ref))
    pk_tst = float(np.max(amp_tst))
    pk_norm = max(pk_ref, 1e-30)

    # 1. 幅度误差（对全局常数相位/坐标原点偏移不敏感）
    amp_diff = np.abs(amp_tst - amp_ref) / pk_norm
    max_amp_err_db = float(safe_db(np.max(amp_diff)))
    rms_amp_err_db = float(safe_db(np.sqrt(np.mean(amp_diff ** 2))))

    # 2. 全局最优常相位对齐后的复场相对误差（消除 180° 符号约定或参考点平移）
    inner = np.vdot(f_tst, f_ref)
    phase_align = inner / abs(inner) if abs(inner) > 1e-30 else 1.0 + 0.0j
    cplx_diff = np.abs(f_tst * phase_align - f_ref) / pk_norm
    max_cplx_err_db = float(safe_db(np.max(cplx_diff)))
    rms_cplx_err_db = float(safe_db(np.sqrt(np.mean(cplx_diff ** 2))))

    peak_ref_dbi = float(safe_db(pk_ref))
    peak_tst_dbi = float(safe_db(pk_tst))
    return {
        "n_points": int(th_eval.size),
        "theta_range": (float(th_eval[0]), float(th_eval[-1])),
        "peak_ref_dbi": peak_ref_dbi,
        "peak_test_dbi": peak_tst_dbi,
        "peak_diff_db": peak_tst_dbi - peak_ref_dbi,
        "max_amp_err_db": max_amp_err_db,
        "rms_amp_err_db": rms_amp_err_db,
        "max_complex_err_db": max_cplx_err_db,
        "rms_complex_err_db": rms_cplx_err_db,
    }
