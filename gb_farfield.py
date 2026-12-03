"""
gb_farfield.py
==============
Chou, Pathak & Burkholder (2001), IEEE Trans. Antennas Propag., Vol. 49, No. 6, pp. 880-893:
Section II: "GB Expansion for the Feed Antenna Radiation"

严格按照论文第 II 节实现馈源远场方向图的高斯波束（GB）展开（单发射点 N=1 位于馈源相位中心 O_f）：
1. 覆盖反射面的圆锥半张角 theta_max（图 3）
2. 波束参数选取规则（式 (13)-(19)）：
   - 反射面光斑半径窗口（式 19）：4 * d_f / k <= w^2 <= D^2 / 16
   - 高频自适应光斑半径：默认按 w = min(w_scale * w_min, w_max)（w_scale ≈ 1.25）选取，
     使光斑宽度随频率按 f^(-1/2) 收缩，避免高频下旁轴四次相位误差 k*d_f*gamma^4/8 放大
     （若显式传入 w_scale=None，则回退至按 w_rel 在 [w_min, w_max] 线性插值）
   - 束腰共焦参数（式 15 小根）：b = (k*w^2/4) - sqrt((k*w^2/4)^2 - d_f^2)
   - 波束间角间距（式 13 + 固定过采样）：Delta_theta = dtheta_factor * sqrt(8 * ln(4) / (3 * k * b))
     按论文 p.885 说明保持 b 不变而对式 (13) 施加与频率无关的角间距过采样（默认 dtheta_factor=0.78），
     避免高频下仅靠固定 n_beams_min 失效而产生口径六边形波纹与虚假旁瓣
3. 球面角空间 (theta_x, theta_y) 的等角距六边形格点排布（式 (5)-(12)，图 4）
4. 远场方向图点匹配 / 最小二乘求解展开系数 C_{1m}（式 (2)-(4)），
   各波束的发射极化 e_m^H 严格按式 (4) 取馈源在该波束轴向 r_f = z_fm 处的真实磁场极化矢量，
   并由式 (23) 在 TICRA 无量纲单位（watt^(1/2)）下换算为反射面交点 O_m 处的入射磁场复幅度：
       H_m^i(O_m) = e_m^H * c_far_m * exp(-j * k * d_m) / (k * (d_m + j*b))

兼容性说明：内置 `_feed_far_amp` 与 `_feed_far_pol` 辅助函数，即使本地使用的是未更新的旧版
`feed_csp.py`（缺少 `far_field_amplitude` 或 `far_field_polarization` 方法），也能直接利用
`feed.norm_const`、`feed.kb`、`feed.pol_angle_rad` 完成计算，绝不抛出 AttributeError。
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0.0 else v


def orthobasis(ax: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """给定馈源指向轴 z_f，构建正交右手基 (x_f, y_f, z_f)，使 x_f 与全局 x 轴共面"""
    zf = _normalize(ax)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(ref, zf)) > 0.95:
        ref = np.array([0.0, 1.0, 0.0])
    xf = ref - np.dot(ref, zf) * zf
    xf = _normalize(xf)
    yf = np.cross(zf, xf)
    return xf, yf, zf


def feed_far_amplitude(feed, theta_rad):
    """兼容获取馈源远场方向图幅度 |E_far(θ_f)|（watt^(1/2)），兼容新旧版 ComplexGaussianFeed。"""
    if hasattr(feed, "far_field_amplitude"):
        return np.asarray(feed.far_field_amplitude(theta_rad), dtype=float)
    th = np.asarray(theta_rad, dtype=float)
    return feed.norm_const * np.exp(feed.kb * (np.cos(th) - 1.0)) * (1.0 + np.cos(th))


def feed_far_polarization(feed, k_hat, feed_axis):
    """兼容获取方向 k_hat 上的馈源远场 (e_E, e_H, theta_f)，兼容新旧版 ComplexGaussianFeed。"""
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
    """按 Chou et al. (2001) 式 (5)-(12) 在 (theta_x, theta_y) 空间生成严格对称的六边形格点方向"""
    dtheta_y = float(dtheta)
    dtheta_x = dtheta_y * np.sin(np.pi / 3.0)                   # 式 (6)
    P = int(theta_max / dtheta_y) + 1                           # 式 (7)

    dirs = []
    for p in range(-P, P + 1):
        tx = p * dtheta_x                                       # 式 (8)
        rem = theta_max ** 2 - tx ** 2
        if rem < 0.0:
            continue
        Qp = int(np.sqrt(rem) / dtheta_y) + 1                   # 式 (9)
        if p % 2 == 0:
            tys = [q * dtheta_y for q in range(-Qp, Qp + 1)]    # 式 (10)
        else:
            tys = [(q - 0.5) * dtheta_y for q in range(-Qp + 1, Qp + 1)]  # 式 (11)
        for ty in tys:
            tf = float(np.hypot(tx, ty))                        # 式 (12)
            if tf <= theta_max + 1e-12:
                phi_f = float(np.arctan2(ty, tx)) if tf > 1e-15 else 0.0  # 式 (5)
                dirs.append([
                    np.sin(tf) * np.cos(phi_f),
                    np.sin(tf) * np.sin(phi_f),
                    np.cos(tf),
                ])

    dirs_arr = np.asarray(dirs, dtype=float)
    order = np.argsort(-dirs_arr[:, 2])
    return dirs_arr[order]


def rotate_to_global(dirs_local: np.ndarray, zf_hat: np.ndarray) -> np.ndarray:
    """将馈源局部坐标系下的方向矢量 (M, 3) 旋转到全局反射面坐标系"""
    xf, yf, zf = orthobasis(zf_hat)
    return (dirs_local[:, 0:1] * xf
            + dirs_local[:, 1:2] * yf
            + dirs_local[:, 2:3] * zf)


def illumination_footprint(feed, reflector, frac: float = 0.99,
                           n_r: int = 161, n_ph: int = 96) -> dict:
    """统计馈源在反射面上的照射脚印（功率加权）"""
    F = float(reflector.F)
    W = reflector.focus()
    ax = _normalize(reflector.center() - W)

    u = (np.arange(n_r) + 0.5) / n_r
    r = reflector.a * np.sqrt(u)
    ph = 2.0 * np.pi * (np.arange(n_ph) + 0.5) / n_ph
    R_, P_ = np.meshgrid(r, ph, indexing="ij")
    X = reflector.ox + R_ * np.cos(P_)
    Y = reflector.oy + R_ * np.sin(P_)
    Z = (X * X + Y * Y) / (4.0 * F)

    V = np.stack([X - W[0], Y - W[1], Z - W[2]], axis=-1)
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
    """Chou (2001) §II 远场 GB 展开参数与系数结果"""
    b: float                        # 束腰共焦参数 b (m)，式 (15)
    w0: float                       # 发射端束腰半径 w_0 = sqrt(2b/k) (m)
    w_refl: float                   # 反射面中心处波束半宽 w (m)，式 (14)
    w_window: tuple[float, float]   # 式 (19) 允许的 [w_min, w_max] 窗口 (m)
    dtheta_eq13: float              # 式 (13) 给出的基准角间距 (rad)
    dtheta: float                   # 实际采用的角间距 (rad)
    theta_max: float                # 覆盖圆锥半张角 (rad)
    dirs: np.ndarray                # (M, 3) 全局坐标系下各波束发射方向单位矢量
    e_h_dirs: np.ndarray            # (M, 3) 各波束发射方向上的磁场极化单位矢量 e_m^H (式 4)
    c_far: np.ndarray               # (M,) 远场匹配系数（watt^(1/2) 归一化单位）
    lsq_rel_err: float              # 远场方向图拟合相对残差
    eq19_satisfied: bool            # 是否满足式 (19) 窗口条件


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
) -> FarFieldDecompositionResult:
    """执行 Chou et al. (2001) 第 II 节的馈源远场高斯波束展开。

    参数说明（新增两项高频精度改进，完全兼容原有调用接口）：
        w_scale: 相对式 (19) 下界 w_min = sqrt(4*d_f/k) 的缩放倍数（默认 1.25），
            即 w = min(w_scale * w_min, w_max)，使光斑随频率按 f^(-1/2) 自动收窄，
            抑制高频旁轴四次相位误差；传入 None 时回退为按 w_rel 在 [w_min, w_max] 线性插值。
        dtheta_factor: 对式 (13) 基准角间距的固定过采样因子（默认 0.78，范围 (0, 1]），
            保持 b 不变而加密六边形格点，消除高频下口径周期照度波纹与虚假旁瓣。
    """
    k = float(feed.k)
    W = reflector.focus()
    O_c = reflector.center()
    zf_vec = O_c - W
    df = float(np.linalg.norm(zf_vec))
    zf_hat = zf_vec / df

    theta_rim = reflector.theta_extent(W, zf_hat)
    theta_max = float(theta_rim * cone_margin)

    w_min = float(np.sqrt(4.0 * df / k))
    w_max = float(reflector.D / 4.0)
    eq19_ok = (w_min <= w_max)
    if eq19_ok:
        if w_scale is not None:
            w = float(np.clip(float(w_scale) * w_min, w_min * 1.001, w_max))
        else:
            w = w_min + float(np.clip(w_rel, 0.0, 1.0)) * (w_max - w_min)
    else:
        w = w_min * 1.001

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
        scale = np.linalg.norm(Psi_mat) / np.sqrt(max(Psi_mat.size, 1))
        A_aug = np.vstack([Psi_mat, np.sqrt(reg) * scale * np.eye(M_all)])
        b_aug = np.concatenate([F_target, np.zeros(M_all)])
    else:
        A_aug, b_aug = Psi_mat, F_target

    c_far_all, *_ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
    lsq_rel = float(np.linalg.norm(Psi_mat @ c_far_all - F_target)
                    / max(np.linalg.norm(F_target), 1e-30))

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
    )