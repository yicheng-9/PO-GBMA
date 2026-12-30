"""Chou, Pathak & Burkholder (2001) §II 馈源远场高斯波束六边形格点展开模块。

关键高频精度保护（切勿回退）：
- 频率自适应光斑 w = clip(w_scale * sqrt(4*d_f/k), ...)（默认 w_scale=1.25），抑制高频四次近轴相位误差；
- 固定过采样角间距 dtheta_factor=0.78，消除高频口径周期波纹与虚假旁瓣；
- Psi_mat 中不乘额外倾斜因子 0.5*(1+cos_gamma)。
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.linalg as sla


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0.0 else v


def orthobasis(ax: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """给定馈源指向轴 z_f，构建正交右手基 (x_f, y_f, z_f)，使 x_f 与全局 x 轴共面。"""
    zf = _normalize(ax)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(ref, zf)) > 0.95:
        ref = np.array([0.0, 1.0, 0.0])
    xf = ref - np.dot(ref, zf) * zf
    xf = _normalize(xf)
    yf = np.cross(zf, xf)
    return xf, yf, zf


def feed_far_amplitude(feed, theta_rad):
    """获取馈源远场方向图幅度 |E_far(θ_f)|（watt^(1/2)）。"""
    if hasattr(feed, "far_field_amplitude"):
        return np.asarray(feed.far_field_amplitude(theta_rad), dtype=float)
    th = np.asarray(theta_rad, dtype=float)
    return feed.norm_const * np.exp(feed.kb * (np.cos(th) - 1.0)) * (1.0 + np.cos(th))


def feed_far_polarization(feed, k_hat, feed_axis):
    """获取方向 k_hat 上的馈源远场 (e_E, e_H, theta_f)。"""
    if hasattr(feed, "far_field_polarization"):
        return feed.far_field_polarization(k_hat, feed_axis)
    k_hat = np.atleast_2d(np.asarray(k_hat, dtype=float))
    k_hat = k_hat / np.linalg.norm(k_hat, axis=-1, keepdims=True)
    xf, yf, zf = orthobasis(feed_axis)

    ct = np.clip(k_hat @ zf, -1.0, 1.0)
    theta_f = np.arccos(ct)
    phi_f = np.arctan2(k_hat @ yf, k_hat @ xf)

    st = np.sin(theta_f)[:, None]
    ctp = ct[:, None]
    sp = np.sin(phi_f)[:, None]
    cp = np.cos(phi_f)[:, None]

    th_hat = cp * ctp * xf + sp * ctp * yf - st * zf
    ph_hat = -sp * xf + cp * yf

    pol_rad = float(getattr(feed, "pol_angle_rad", 0.0))
    ang = phi_f - pol_rad
    ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
    e_E = ca * th_hat - sa * ph_hat
    e_H = sa * th_hat + ca * ph_hat
    return e_E, e_H, theta_f


def hex_directions_chou2001(theta_max: float, dtheta: float) -> np.ndarray:
    """按 Chou et al. (2001) 式 (5)-(12) 在 (theta_x, theta_y) 空间生成严格对称的六边形格点方向。"""
    dtheta_y = float(dtheta)
    dtheta_x = dtheta_y * np.sin(np.pi / 3.0)
    P = int(theta_max / dtheta_y) + 1

    dirs = []
    for p in range(-P, P + 1):
        tx = p * dtheta_x
        rem = theta_max ** 2 - tx ** 2
        if rem < 0.0:
            continue
        Qp = int(np.sqrt(rem) / dtheta_y) + 1
        if p % 2 == 0:
            tys = [q * dtheta_y for q in range(-Qp, Qp + 1)]
        else:
            tys = [(q - 0.5) * dtheta_y for q in range(-Qp + 1, Qp + 1)]
        for ty in tys:
            tf = float(np.hypot(tx, ty))
            if tf <= theta_max + 1e-12:
                phi_f = float(np.arctan2(ty, tx)) if tf > 1e-15 else 0.0
                dirs.append([
                    np.sin(tf) * np.cos(phi_f),
                    np.sin(tf) * np.sin(phi_f),
                    np.cos(tf),
                ])

    dirs_arr = np.asarray(dirs, dtype=float)
    order = np.argsort(-dirs_arr[:, 2])
    return dirs_arr[order]


def rotate_to_global(dirs_local: np.ndarray, zf_hat: np.ndarray) -> np.ndarray:
    """将馈源局部坐标系下的方向矢量 (M, 3) 旋转到全局反射面坐标系。"""
    xf, yf, zf = orthobasis(zf_hat)
    return (
        dirs_local[:, 0:1] * xf
        + dirs_local[:, 1:2] * yf
        + dirs_local[:, 2:3] * zf
    )


def illumination_footprint(feed, reflector, frac: float = 0.99,
                           n_r: int = 161, n_ph: int = 96) -> dict:
    """统计馈源在反射面上的照射脚印（功率加权）。"""
    W = reflector.focus()
    ax = _normalize(reflector.center() - W)

    u = (np.arange(n_r) + 0.5) / n_r
    r = reflector.a * np.sqrt(u)
    ph = 2.0 * np.pi * (np.arange(n_ph) + 0.5) / n_ph
    R_, P_ = np.meshgrid(r, ph, indexing="ij")
    X = reflector.ox + R_ * np.cos(P_)
    Y = reflector.oy + R_ * np.sin(P_)
    Z = reflector.z(X, Y)
    pts_loc = np.stack([X, Y, Z], axis=-1)
    pts_glob = reflector.frame.point_to_global(pts_loc) if hasattr(reflector, "frame") else pts_loc

    V = pts_glob - W
    dist = np.linalg.norm(V, axis=-1)
    khat = V / dist[..., None]
    theta = np.arccos(np.clip(khat @ ax, -1.0, 1.0))

    amp = feed_far_amplitude(feed, theta) / (feed.k * dist)
    wgt = amp ** 2
    wgt = wgt / max(wgt.sum(), 1e-300)

    flat_th = theta.ravel()
    order = np.argsort(flat_th)
    cum = np.cumsum(wgt.ravel()[order])
    idx = int(np.searchsorted(cum, float(np.clip(frac, 0.0, 1.0))))
    theta_eff = float(flat_th[order[min(idx, len(order) - 1)]])

    cx = float((wgt * X).sum())
    cy = float((wgt * Y).sum())
    rho = np.hypot(X - cx, Y - cy)
    rho_eff = float(np.sqrt((wgt * rho ** 2).sum()))
    return {
        "theta_eff": theta_eff,
        "rho_eff": rho_eff,
        "rho_centroid": np.array([cx - reflector.ox, cy - reflector.oy]),
        "theta_max_on_dish": float(flat_th.max()),
    }


@dataclass
class FarFieldDecompositionResult:
    """Chou (2001) §II 远场 GB 展开参数与系数结果。"""
    b: float
    w0: float
    w_refl: float
    w_window: tuple[float, float]
    dtheta_eq13: float
    dtheta: float
    theta_max: float
    dirs: np.ndarray
    e_h_dirs: np.ndarray
    c_far: np.ndarray
    lsq_rel_err: float
    eq19_satisfied: bool
    w_over_a: float = 0.0
    spot_mode: str = "w_scale"
    paraxial_floor_hit: bool = False


_ACCURACY_TIER_W_OVER_A = {
    "standard": 0.30,   # -45 ~ -55 dB (Chou-Pathak 论文图级, ~31-61 束, O(1) 频率无关)
    "high": 0.20,       # -60 ~ -65 dB (高精度工程级, ~85-150 束)
    "reference": 0.13,  # -70 dB+ (复场基准级, ~220-400 束)
}


def decompose_feed_farfield(
    feed,
    reflector,
    w_rel: float = 0.25,
    cone_margin: float = 1.15,
    n_beams_min: int | None = 55,
    reg: float = 1e-8,
    oversample: float = 2.0,
    w_scale: float | None = 1.25,
    dtheta_factor: float = 0.78,
    spot_mode: str = "w_scale",
    accuracy_tier: str = "high",
    w_over_a: float | None = None,
) -> FarFieldDecompositionResult:
    """执行 Chou et al. (2001) 第 II 节的馈源远场高斯波束展开。

    spot_mode:
    - `'w_scale'`（默认，100% 向后兼容）：按 `w_scale * w_min` 或 `w_rel` 在 Chou (2001) 窗口内选斑；
    - `'geometry_ratio'` / `'accuracy_tier'`：按口径几何比 `w / a`（配合 $w \\ge 3\\lambda$ 旁轴硬下界）
      自动选斑，使标准焦点抛物面在 50–100 GHz 超电大口径上保持 $M = O(1)$ 频率无关。
    """
    k = float(feed.k)
    lam = float(2.0 * np.pi / k)
    W = reflector.focus()
    O_c = reflector.center()
    zf_vec = O_c - W
    df = float(np.linalg.norm(zf_vec))
    zf_hat = zf_vec / df

    theta_rim = reflector.theta_extent(W, zf_hat)
    theta_max = float(theta_rim * cone_margin)

    a_refl = 0.5 * float(reflector.D)
    w_min = float(np.sqrt(4.0 * df / k))
    w_max = float(reflector.D / 4.0)
    w_parax_min = 3.0 * lam
    eq19_ok = (w_min <= w_max)
    sm = str(spot_mode).strip().lower()
    paraxial_floor_hit = False

    if sm in ("geometry_ratio", "accuracy_tier"):
        if w_over_a is not None:
            ratio = float(w_over_a)
        else:
            tier_key = str(accuracy_tier).strip().lower()
            if tier_key not in _ACCURACY_TIER_W_OVER_A:
                raise ValueError(
                    f"accuracy_tier 只能为 {tuple(_ACCURACY_TIER_W_OVER_A)}，当前为 {accuracy_tier!r}"
                )
            ratio = _ACCURACY_TIER_W_OVER_A[tier_key]
        w_target = ratio * a_refl
        w_lower = max(w_min * 1.001, w_parax_min)
        if w_target < w_parax_min:
            paraxial_floor_hit = True
        w = float(np.clip(w_target, w_lower, max(w_max, w_lower)))
    elif sm == "w_scale":
        if eq19_ok:
            if w_scale is not None:
                w = float(np.clip(float(w_scale) * w_min, w_min * 1.001, w_max))
            else:
                w = w_min + float(np.clip(w_rel, 0.0, 1.0)) * (w_max - w_min)
        else:
            w = w_min * 1.001
        paraxial_floor_hit = bool(w < w_parax_min)
    else:
        raise ValueError(f"spot_mode 只能为 'w_scale'/'geometry_ratio'/'accuracy_tier'，当前为 {spot_mode!r}")

    kw2_4 = k * (w ** 2) / 4.0
    disc = max(kw2_4 ** 2 - df ** 2, 0.0)
    b = float(kw2_4 - np.sqrt(disc))
    w0 = float(np.sqrt(2.0 * b / k))

    dtheta_13 = float(np.sqrt(8.0 * np.log(4.0) / (3.0 * k * b)))
    dtheta = dtheta_13 * float(np.clip(dtheta_factor, 0.2, 1.0))
    dirs_loc = hex_directions_chou2001(theta_max, dtheta)

    if n_beams_min is not None and len(dirs_loc) < int(n_beams_min):
        ratio = np.sqrt(len(dirs_loc) / float(n_beams_min))
        dtheta = dtheta * max(ratio * 0.95, 0.2)
        dirs_loc = hex_directions_chou2001(theta_max, dtheta)

    dirs_glob = rotate_to_global(dirs_loc, zf_hat)

    M_all = len(dirs_glob)
    test_loc = hex_directions_chou2001(theta_max, dtheta / max(float(oversample), 1.0))
    S_test = rotate_to_global(test_loc, zf_hat)
    cos_gamma = np.clip(S_test @ dirs_glob.T, -1.0, 1.0)
    Psi_mat = np.exp(-0.5 * k * b * (1.0 - cos_gamma ** 2))

    theta_test = np.arccos(np.clip(S_test @ zf_hat, -1.0, 1.0))
    F_target = feed_far_amplitude(feed, theta_test)

    if reg > 0.0:
        scale = float(np.linalg.norm(Psi_mat) / np.sqrt(max(Psi_mat.size, 1)))
        gram = Psi_mat.T @ Psi_mat
        gram.flat[:: M_all + 1] += float(reg) * (scale * scale)
        rhs = Psi_mat.T @ F_target
        try:
            c_fac, lower = sla.cho_factor(gram, lower=True, check_finite=False)
            c_far_all = sla.cho_solve((c_fac, lower), rhs, check_finite=False)
        except sla.LinAlgError:
            c_far_all = np.linalg.solve(gram, rhs)
    else:
        c_far_all, *_ = np.linalg.lstsq(Psi_mat, F_target, rcond=None)
    lsq_rel = float(
        np.linalg.norm(Psi_mat @ c_far_all - F_target)
        / max(np.linalg.norm(F_target), 1e-30)
    )

    if hasattr(reflector, "hit_rays_batch"):
        _, _, valid_mask = reflector.hit_rays_batch(W, dirs_glob, allow_negative=False)
        keep = np.where(valid_mask)[0]
    else:
        keep = [i for i, d in enumerate(dirs_glob) if reflector.hit_ray(W, d) is not None]
    dirs_kept = dirs_glob[keep]
    c_far_kept = c_far_all[keep]
    _, e_h_beams, _ = feed_far_polarization(feed, dirs_kept, zf_hat)

    return FarFieldDecompositionResult(
        b=b,
        w0=w0,
        w_refl=w,
        w_window=(w_min, w_max),
        dtheta_eq13=dtheta_13,
        dtheta=dtheta,
        theta_max=theta_max,
        dirs=dirs_kept,
        e_h_dirs=e_h_beams,
        c_far=c_far_kept,
        lsq_rel_err=lsq_rel,
        eq19_satisfied=eq19_ok,
        w_over_a=float(w / max(a_refl, 1e-30)),
        spot_mode=sm,
        paraxial_floor_hit=paraxial_floor_hit,
    )
