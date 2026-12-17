"""统一的 GRASP .cut 方向图可视化与定量对标模块（替代原重复的 p.py / dp.py）。

核心改进：
1. 复用 `pogbma.core.ticra_field.load_cut_file`，正确分离 CO (e1)、CX (e2) 与总功率通道，
   修复原脚本将 |e1|²+|e2|² 混合绘制导致 φ=45° 或偏馈场景下 CO/CX 混淆的隐患；
2. 支持按 φ 切面角或索引选取切面，兼容多切面 GRASP .cut 文件；
3. 内置 `print_grasp_comparison_report`，输出峰值偏差、幅度/相位对齐复场误差（最大/RMS）。
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np

from pogbma.core.ticra_field import load_cut_file, compare_pattern_cuts


def select_cut(cuts: list[dict], phi_deg: float | None = None, cut_index: int = 0) -> dict:
    """从多切面列表按 φ 角（若指定）或索引选取目标切面。"""
    if not cuts:
        raise ValueError("切面列表为空")
    if phi_deg is None:
        return cuts[min(max(int(cut_index), 0), len(cuts) - 1)]
    diffs = [abs(float(c["phi"]) - float(phi_deg)) for c in cuts]
    return cuts[int(np.argmin(diffs))]


def plot_cut_files(
    file_list,
    labels=None,
    title: str = "方向图对比",
    linestyles=None,
    xlabel: str = "θ (度)",
    ylabel: str = "方向性系数 (dBi)",
    xlim=None,
    ylim=None,
    save_path: str | Path | None = None,
    show: bool = True,
    db_shifts=None,
    colors=None,
    components=None,
    phi_deg: float | None = None,
    font_size: int = 14,
):
    """读取一个或多个 .cut 文件并绘制方向图对比曲线。

    参数:
        components: 每条曲线绘制的极化通道 ('co' | 'cx' | 'total')，默认全部 'co'。
        phi_deg: 若文件包含多个切面，自动匹配最接近 phi_deg 的切面；None 取第 0 个切面。
    """
    if not show or os.environ.get("NO_SHOW"):
        import matplotlib
        matplotlib.use("Agg")
        show = False
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    if isinstance(file_list, (str, Path)):
        file_list = [file_list]
    n = len(file_list)

    if labels is None:
        labels = [Path(f).stem for f in file_list]
    if db_shifts is None:
        db_shifts = [0.0] * n
    elif np.isscalar(db_shifts):
        db_shifts = [float(db_shifts)] * n
    if linestyles is None:
        linestyles = ["-"] * n
    if colors is None:
        colors = [None] * n
    if components is None:
        components = ["co"] * n
    elif isinstance(components, str):
        components = [components] * n

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = font_size

    fig, ax = plt.subplots(figsize=(10, 6))
    key_map = {"co": "co_dbi", "e1": "co_dbi", "cx": "cx_dbi", "e2": "cx_dbi", "total": "total_dbi"}

    for idx, (fname, label) in enumerate(zip(file_list, labels)):
        cuts = load_cut_file(fname)
        if not cuts:
            print(f"警告: {fname} 中未找到有效数据")
            continue
        cut = select_cut(cuts, phi_deg=phi_deg)
        comp = str(components[idx]).strip().lower()
        key = key_map.get(comp, "co_dbi")
        shift = float(db_shifts[idx])
        gain = cut[key] + shift
        ax.plot(
            cut["theta"], gain, label=label, linewidth=1.6,
            linestyle=linestyles[idx], color=colors[idx],
        )
        tag = f"  {shift:+.2f} dB" if shift != 0.0 else ""
        print(f"已加载 {str(fname):<34} (φ={cut['phi']:g}°, {comp.upper()})  "
              f"峰值 {np.max(cut[key]):8.3f} dBi{tag}")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.4)
    ax.legend()
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.xaxis.set_minor_locator(MultipleLocator(0.5))
    ax.grid(True, axis="x", which="minor", linestyle=":", alpha=0.35)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"图片已保存至 {out}")

    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def print_grasp_comparison_report(
    ref_file: str | Path,
    test_items: list[tuple[str, str | Path]],
    phi_deg: float = 0.0,
    component: str = "co",
    theta_window: tuple[float, float] | None = None,
) -> list[dict]:
    """打印多组求解结果相对 GRASP 基准 .cut 文件的定量误差报表。"""
    ref_cuts = load_cut_file(ref_file)
    ref_cut = select_cut(ref_cuts, phi_deg=phi_deg)

    win_str = f"[{theta_window[0]:g}°, {theta_window[1]:g}°]" if theta_window else "全重叠角区"
    print(f"\n=== GRASP 基准定量对标 (参考: {Path(ref_file).name}, φ={ref_cut['phi']:g}°, {component.upper()}, {win_str}) ===")
    print(f"{'算法':<18}{'峰值(dBi)':>11}{'峰偏(dB)':>10}{'最大幅差(dB)':>14}{'RMS幅差(dB)':>13}{'复场RMS(dB)':>13}")
    print("-" * 80)

    reports = []
    for name, fpath in test_items:
        p = Path(fpath)
        if not p.exists():
            print(f"{name:<18} [跳过: 文件不存在 {p}]")
            continue
        t_cut = select_cut(load_cut_file(p), phi_deg=phi_deg)
        m = compare_pattern_cuts(ref_cut, t_cut, component=component, theta_window=theta_window)
        m["name"] = name
        reports.append(m)
        print(
            f"{name:<18}{m['peak_test_dbi']:>11.3f}{m['peak_diff_db']:>+10.4f}"
            f"{m['max_amp_err_db']:>14.2f}{m['rms_amp_err_db']:>13.2f}{m['rms_complex_err_db']:>13.2f}"
        )
    return reports
