"""GRASP 风格物理光学（PO）网格自动收敛引擎（§4.2.1.3.2 Automatic Convergence）。

设计目标：
- 彻底取代针对特定双反/单反构型的手写波纹经验公式，统一适用于正馈/偏馈、单反/双反/多反、
  赋形面与离焦系统；
- 按径向 `po1` 与方位向 `po2` **解耦自适应加密**（粗攀升 1.42× + 临近收敛精着陆 1.22× + 交叉复核），
  避免对“径向密、方位疏”的双反主面做无谓的等比例过度加密；
- 对双反主面（Task 2），结合 `prepare_fpo_near_field_polar` / `eval_fpo_near_field_polar` 复用一次性
  预计算的副面近场粗网格包络，在 ~20 个最恶劣远场探测方向上仅用磁场 `H` 快速测试收敛，并直接返回
  收敛网格上的 `(pos, norm, wts, H_inc)` 载荷供主流程零重复复用。
"""
from __future__ import annotations
import numpy as np

from pogbma.core.ticra_field import spherical_hats
from pogbma.mesh.quadrature import grasp_po_grid_sizes
from pogbma.solvers.po.fpo_nearfield import compute_po_near_field, eval_fpo_near_field_polar


def build_farfield_probe_dirs(
    theta_max_deg: float,
    phi_list: tuple[float, ...] | list[float] | None = None,
) -> np.ndarray:
    """构造覆盖主瓣峰与多方位最恶劣大扫角的远场收敛探测单位方向向量 (N_probe, 3)。"""
    th_max = max(float(theta_max_deg), 0.5)
    # 必含 4 个代表方位角（兼顾偏馈与非轴对称赋形面）及用户请求的切面方位角
    phis = [0.0, 45.0, 90.0, 135.0]
    if phi_list is not None:
        for p in phi_list:
            pf = float(p) % 180.0
            if all(abs(pf - q) > 1e-3 for q in phis):
                phis.append(pf)

    # 覆盖主瓣峰值 (0°)、中段 (±0.65 θ_max) 与最高振荡边缘 (±θ_max)
    pts = [np.array([0.0, 0.0, 1.0], dtype=float)]
    th_probe = np.array([-th_max, -0.65 * th_max, 0.65 * th_max, th_max], dtype=float)
    for phi_deg in phis:
        S_cut, _, _ = spherical_hats(th_probe, phi_deg)
        pts.append(S_cut)
    return np.vstack(pts)


def build_nearfield_probe_points(
    z_func,
    a_max: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> np.ndarray:
    """在下游目标反射面上构造覆盖中心、中环与外缘 8 方位的近场收敛探测点 (25, 3)。"""
    ox, oy = float(offset_x), float(offset_y)
    a_max = float(a_max)
    xs = [ox]
    ys = [oy]
    phis = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    for frac in (0.35, 0.70, 1.0):
        r = frac * a_max
        xs.extend((ox + r * np.cos(phis)).tolist())
        ys.extend((oy + r * np.sin(phis)).tolist())
    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    z_arr = np.asarray(z_func(x_arr, y_arr), dtype=float)
    return np.column_stack([x_arr, y_arr, z_arr])


def eval_po_far_field_probes(
    positions: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray,
    H_inc: np.ndarray,
    k: float,
    S_probe: np.ndarray,
) -> np.ndarray:
    """在少量远场探测方向 S_probe (K, 3) 上精确向量化求 PO 远场 E_far (K, 3)（TICRA 归一化）。"""
    # GRASP §4.2.1.2 式 (4.105): E_far = (-j k^2 / (4 pi)) * int (J - (J·s) s) exp(j k r'·s) dS, J = 2 n × H
    Jw = 2.0 * np.cross(normals, H_inc) * weights[:, None]  # (M, 3)
    phase = np.exp(1j * float(k) * (S_probe @ positions.T))  # (K, M)
    I_vec = phase @ Jw  # (K, 3)
    s_dot_I = np.sum(S_probe * I_vec, axis=-1, keepdims=True)
    return (-1j * (float(k) ** 2) / (4.0 * np.pi)) * (I_vec - s_dot_I * S_probe)


def _rel_err_db(F_new: np.ndarray, F_old: np.ndarray) -> float:
    """按 GRASP §4.2.1.3.2 峰归一化场误差准则计算最大复矢量相对误差 (dB)。"""
    pk = float(np.max(np.linalg.norm(F_new, axis=-1)))
    diff = float(np.max(np.linalg.norm(F_new - F_old, axis=-1)))
    return float(20.0 * np.log10(diff / max(pk, 1e-30) + 1e-30))


def _next_grid_size(cur: int, err_db: float | None, tol_db: float, cap: int, min_step: int = 4) -> int:
    """自适应加密步长：远离收敛时 1.22× 稳健攀升，临近目标精度 30 dB 内切至 1.14× 精着陆避免谱陡降过冲。"""
    if err_db is None or err_db > tol_db + 30.0:
        factor = 1.22
    else:
        factor = 1.14
    nxt = max(cur + min_step, int(np.ceil(cur * factor)))
    return min(nxt, cap)


def _initial_nyquist_scales(field_accuracy_db: float) -> tuple[float, float]:
    """按目标精度选取距 GRASP 奈奎斯特下界 (est1, est2) 的起步缩放系数，兼顾粗精度省点与高精度少试算。"""
    tol = float(field_accuracy_db)
    if tol <= -75.0:
        return 0.85, 0.95
    if tol <= -55.0:
        return 0.72, 0.82
    return 0.60, 0.65


def auto_converge_po_grid(
    evaluator,
    po1_init: int,
    po2_init: int,
    field_accuracy_db: float = -80.0,
    po1_max: int = 1200,
    po2_max: int = 1200,
    max_steps_per_axis: int = 12,
) -> dict:
    """通用解耦 (po1, po2) PO 网格自动收敛核心引擎。

    Parameters
    ----------
    evaluator : callable(po1: int, po2: int) -> tuple[np.ndarray, Any]
        给定候选 (po1, po2)，返回 (F_probe (K, 3), payload)。
        payload 为该网格上已算好的网格/电流缓存，收敛后直接返回给调用方零重复复用。
    po1_init, po2_init : int
        起步网格规模（建议取物理下界，如基础公式的 0.55–0.65×）。
    field_accuracy_db : float
        GRASP 风格目标场收敛精度（dB，负值，如 -60.0 / -80.0 / -100.0）。
    """
    tol = float(field_accuracy_db)
    po1 = max(8, min(int(po1_init), int(po1_max)))
    po2 = max(16, min(int(po2_init), int(po2_max)))

    history: list[tuple[str, int, int, float]] = []
    cache_eval: dict[tuple[int, int], tuple[np.ndarray, object]] = {}

    def _run(p1: int, p2: int):
        key = (int(p1), int(p2))
        if key not in cache_eval:
            cache_eval[key] = evaluator(int(p1), int(p2))
        return cache_eval[key]

    F_cur, pay_cur = _run(po1, po2)

    # ---- 阶段 1：固定起步 po1，先收敛方位向 po2 ----
    # 数学关键：固定 po1 时所有径向节点 r_q 严格不动，ΔF(po2) 是纯粹的方位向积分误差（不受径向混叠污染），
    # 且起步 po1 很小，试算极快；先消除方位混叠后，阶段 2 改变 po1 才不会被内/外环方位混叠噪声卡住！
    err_po2_db = np.inf
    last_err: float | None = None
    conv_po2 = False
    for _ in range(int(max_steps_per_axis)):
        if po2 >= po2_max:
            break
        po2_nxt = _next_grid_size(po2, last_err, tol, po2_max, min_step=8)
        if po2_nxt <= po2:
            break
        F_nxt, pay_nxt = _run(po1, po2_nxt)
        err_db = _rel_err_db(F_nxt, F_cur)
        history.append(("po2", po1, po2, err_db))
        err_po2_db = err_db
        last_err = err_db
        if err_db <= tol:
            conv_po2 = True
            break
        po2, F_cur, pay_cur = po2_nxt, F_nxt, pay_nxt

    # ---- 阶段 2：在已无方位混叠的 po2* 上独立收敛径向 po1 ----
    po1_start = po1
    err_po1_db = np.inf
    last_err = None
    conv_po1 = False
    for _ in range(int(max_steps_per_axis)):
        if po1 >= po1_max:
            break
        po1_nxt = _next_grid_size(po1, last_err, tol, po1_max, min_step=6)
        if po1_nxt <= po1:
            break
        F_nxt, pay_nxt = _run(po1_nxt, po2)
        err_db = _rel_err_db(F_nxt, F_cur)
        history.append(("po1", po1, po2, err_db))
        err_po1_db = err_db
        last_err = err_db
        if err_db <= tol:
            conv_po1 = True
            break
        po1, F_cur, pay_cur = po1_nxt, F_nxt, pay_nxt

    # ---- 阶段 3：若 po1 显著加密（最外环半径 r_max 更贴近边缘 a），对 po2 做一次交叉复核 ----
    if po1 > int(1.5 * po1_start) and po2 < po2_max:
        last_err = None
        for _ in range(int(max_steps_per_axis)):
            po2_chk = _next_grid_size(po2, last_err, tol, po2_max, min_step=8)
            if po2_chk <= po2:
                break
            F_chk, pay_chk = _run(po1, po2_chk)
            err_db = _rel_err_db(F_chk, F_cur)
            history.append(("po2_recheck", po1, po2, err_db))
            err_po2_db = err_db
            last_err = err_db
            if err_db <= tol:
                conv_po2 = True
                break
            po2, F_cur, pay_cur = po2_chk, F_chk, pay_chk

    return {
        "po1": int(po1),
        "po2": int(po2),
        "err_po1_db": float(err_po1_db),
        "err_po2_db": float(err_po2_db),
        "converged": bool(conv_po1 and conv_po2),
        "n_evals": int(len(cache_eval)),
        "history": history,
        "payload": pay_cur,
    }


def auto_converge_subreflector_po(
    feed,
    sub_mesh_builder,
    target_probe_pts: np.ndarray,
    feed_pos: np.ndarray,
    feed_axis: np.ndarray,
    D_sub: float,
    theta_m_deg: float,
    field_accuracy_db: float = -80.0,
    po1_max: int = 400,
    po2_max: int = 600,
) -> dict:
    """Task 1 副面 PO 网格自动收敛（以下游主面近场探测点 H 场收敛为判据，耗时 ~30–60 ms）。"""
    est1, est2 = grasp_po_grid_sizes(D_sub, feed.lam, theta_m_deg)
    s1, s2 = _initial_nyquist_scales(field_accuracy_db)
    po1_0 = max(12, int(round(s1 * est1)))
    po2_0 = max(24, int(round(s2 * est2)))

    def _eval(p1: int, p2: int):
        pos, nrm, wts, nr_eff, na_eff = sub_mesh_builder(p1, p2)
        E_inc, H_inc = feed.fields(pos, feed_pos, feed_axis)
        _, H_probe = compute_po_near_field(
            pos, nrm, wts, H_inc, feed.k, target_probe_pts,
            return_E=False, return_H=True, use_neumaier=False,
        )
        return H_probe, (pos, nrm, wts, E_inc, H_inc, nr_eff, na_eff)

    return auto_converge_po_grid(
        _eval, po1_0, po2_0,
        field_accuracy_db=field_accuracy_db,
        po1_max=po1_max, po2_max=po2_max,
    )


def auto_converge_main_reflector_po(
    nf_cache: dict,
    main_mesh_builder,
    theta_max_deg: float,
    D_main: float,
    lam: float,
    field_accuracy_db: float = -80.0,
    phi_list: tuple[float, ...] | list[float] | None = None,
    po1_max: int = 1000,
    po2_max: int = 1000,
) -> dict:
    """Task 2 主面 PO 网格自动收敛（复用已预计算的副面近场粗包络 nf_cache，零重复副面 PO 积分）。"""
    k = float(nf_cache["k"])
    S_probe = build_farfield_probe_dirs(theta_max_deg, phi_list=phi_list)
    est1, est2 = grasp_po_grid_sizes(D_main, lam, max(float(theta_max_deg), 1.0))
    # 从远场单面奈奎斯特下界起步，完全不依赖任何手写双反波纹经验系数
    s1, s2 = _initial_nyquist_scales(field_accuracy_db)
    po1_0 = max(20, int(round(s1 * est1)))
    po2_0 = max(32, int(round(s2 * est2)))

    def _eval(p1: int, p2: int):
        pos, nrm, wts, po1_eff = main_mesh_builder(p1, p2)
        _, H_inc = eval_fpo_near_field_polar(nf_cache, pos, return_E=False, return_H=True)
        E_probe = eval_po_far_field_probes(pos, nrm, wts, H_inc, k, S_probe)
        return E_probe, (pos, nrm, wts, H_inc, po1_eff, int(p2))

    return auto_converge_po_grid(
        _eval, po1_0, po2_0,
        field_accuracy_db=field_accuracy_db,
        po1_max=po1_max, po2_max=po2_max,
    )


def auto_converge_single_reflector_po(
    feed,
    mesh_builder,
    theta_max_deg: float,
    feed_pos: np.ndarray,
    feed_axis: np.ndarray,
    D: float,
    field_accuracy_db: float = -80.0,
    phi_list: tuple[float, ...] | list[float] | None = None,
    po1_max: int = 1000,
    po2_max: int = 1000,
) -> dict:
    """单反射面（正馈/偏馈/赋形/离焦通用）PO 网格自动收敛。"""
    S_probe = build_farfield_probe_dirs(theta_max_deg, phi_list=phi_list)
    est1, est2 = grasp_po_grid_sizes(D, feed.lam, max(float(theta_max_deg), 1.0))
    s1, s2 = _initial_nyquist_scales(field_accuracy_db)
    po1_0 = max(16, int(round(s1 * est1)))
    po2_0 = max(24, int(round(s2 * est2)))

    def _eval(p1: int, p2: int):
        res = mesh_builder(p1, p2)
        pos, nrm, wts = res[0], res[1], res[2]
        E_inc, H_inc = feed.fields(pos, feed_pos, feed_axis)
        E_probe = eval_po_far_field_probes(pos, nrm, wts, H_inc, feed.k, S_probe)
        return E_probe, (pos, nrm, wts, E_inc, H_inc)

    return auto_converge_po_grid(
        _eval, po1_0, po2_0,
        field_accuracy_db=field_accuracy_db,
        po1_max=po1_max, po2_max=po2_max,
    )
