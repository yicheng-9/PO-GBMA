"""统一方向图绘图与 GRASP 定量对比入口（合并替代原 p.py 与 dp.py）。

运行方式：
    python scripts/plot_cuts.py --mode dual --no-show
    python scripts/plot_cuts.py --mode single --no-show
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path

from _bootstrap import CUTS_DUAL_DIR, CUTS_SINGLE_DIR, FIGURES_DIR, GRASP_REF_DIR  # noqa: F401
from pogbma.viz.cut_compare import plot_cut_files, print_grasp_comparison_report


def run_dual_plot(show: bool = True):
    curves = [
        (GRASP_REF_DIR / "dual_grasp1.cut", "GRASP SE 24.0 (φ=0°)", "-", "co"),
        (CUTS_DUAL_DIR / "Dual_FPO_CO_phi0.cut", "Dual-FPO (φ=0°)", "--", "co"),
        (CUTS_DUAL_DIR / "Dual_Full_GBMA_CO_phi0.cut", "Full-GBMA (φ=0°)", "-.", "co"),
        # (CUTS_DUAL_DIR / "Dual_ABCD_GBMA_CO_phi0.cut", "ABCD-GBMA (φ=0°)", "-.", "co"),

    ]
    valid = [(p, lbl, ls, comp) for p, lbl, ls, comp in curves if p.exists()]
    if not valid:
        raise SystemExit("未找到双反射面 .cut 文件")

    ref = GRASP_REF_DIR / "dual_grasp1.cut"
    if ref.exists():
        print_grasp_comparison_report(
            ref,
            [
                ("Dual-FPO", CUTS_DUAL_DIR / "Dual_FPO_CO_phi0.cut"),
                ("Dual-FPO-GBMA", CUTS_DUAL_DIR / "Dual_FPO_GBMA_CO_phi0.cut"),
                ("Full-GBMA", CUTS_DUAL_DIR / "Dual_Full_GBMA_CO_phi0.cut"),
            ],
            phi_deg=0.0,
            theta_window=(-2.0, 2.0),
        )
        print_grasp_comparison_report(
            ref,
            [
                ("Dual-FPO", CUTS_DUAL_DIR / "Dual_FPO_CO_phi0.cut"),
                ("Full-GBMA", CUTS_DUAL_DIR / "Dual_Full_GBMA_CO_phi0.cut"),
            ],
            phi_deg=0.0,
            theta_window=(-5.0, 5.0),
        )

    plot_cut_files(
        file_list=[v[0] for v in valid],
        labels=[v[1] for v in valid],
        linestyles=[v[2] for v in valid],
        components=[v[3] for v in valid],
        title="双反射面天线远场方向图对标（GRASP vs Dual-FPO vs Full-GBMA）",
        save_path=FIGURES_DIR / "pattern_comparison.png",
        show=show,
    )


def run_single_plot(show: bool = True):
    curves = [
        (CUTS_SINGLE_DIR / "FPO_CO_phi0.cut", "FPO CO (φ=0°)", "-", "co"),
        (CUTS_SINGLE_DIR / "FPO_GBMA_CO_phi0.cut", "FPO-GBMA CO (φ=0°)", "--", "co"),
        # (CUTS_SINGLE_DIR / "AP_CO_phi0.cut", "孔径场法 CO (φ=0°)", ":", "co"),
    ]
    valid = [(p, lbl, ls, comp) for p, lbl, ls, comp in curves if p.exists()]
    if not valid:
        raise SystemExit("未找到单反射面 .cut 文件")

    plot_cut_files(
        file_list=[v[0] for v in valid],
        labels=[v[1] for v in valid],
        linestyles=[v[2] for v in valid],
        components=[v[3] for v in valid],
        title="单反射面天线远场方向图对比",
        # xlim=(0, 30),
        ylim=(-40, 60),
        save_path=FIGURES_DIR / "single_pattern_comparison.png",
        show=show,
    )


def main():
    parser = argparse.ArgumentParser(description="方向图 .cut 可视化与 GRASP 对标工具")
    parser.add_argument("--mode", choices=("dual", "single"), default="dual")
    parser.add_argument("--no-show", action="store_true", help="仅保存图像与打印报表，不弹窗")
    args = parser.parse_args()
    show = (not args.no_show) and (not os.environ.get("NO_SHOW"))
    if args.mode == "dual":
        run_dual_plot(show=show)
    else:
        run_single_plot(show=show)


if __name__ == "__main__":
    main()
