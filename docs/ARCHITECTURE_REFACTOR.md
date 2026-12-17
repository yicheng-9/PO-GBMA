# 工程整理与架构优化说明（地基搭建阶段）

> **目标**：面向**毫米波多反射面天线的 GBMA 快速分析与 TICRA GRASP 对标**研究，将原有平铺在根目录的原型脚本与零散输出文件重构为分层清晰、可扩展、可自动化验证的 Python 电磁计算工程包 `pogbma`。

---

## 1. 重构前后对比与目录架构

重构前，根目录平铺混放了 55 个文件（20 个 `.py` 源码/脚本、36 个 `.cut` 结果与 GRASP 参考文件、2 篇 PDF 文献、2 张对比图），模块边界不清、存在重复绘图代码与硬编码路径，且几何实现紧耦合于轴对称卡塞格伦双反。

重构后的标准分层目录如下：

```text
pogbma-geminni/
├── readme.md                          # 工程主说明文档与快速上手指南
├── pyproject.toml                     # 标准 Python 包配置（支持 pip install -e .）
├── .gitignore                         # Git 忽略规则（缓存、构建产物等）
├── .vscode/settings.json              # VS Code Python 路径（src）与 unittest 集成配置
├── docs/
│   ├── ARCHITECTURE_REFACTOR.md       # 本文档：架构重构与地基完善说明
│   └── references/                    # 核心理论文献（chou1997.pdf, hsi-tsengchou2001.pdf）
├── data/
│   └── grasp_ref/                     # GRASP 软件基准参考 .cut（只读真值数据）
│       ├── grasp.cut
│       ├── dual_grasp.cut
│       └── dual_grasp1.cut
├── outputs/                           # 仿真生成结果与绘图输出（与源码彻底隔离）
│   ├── cuts/
│   │   ├── single/                    # 单反射面 PO / FPO / GBMA / FPO-GBMA / FPO-PTD 输出
│   │   └── dual/                      # 双反射面 Dual-FPO / Dual-FPO-GBMA / Full-GBMA 输出
│   └── figures/                       # 方向图与口径场对比图
├── src/pogbma/                        # 可复用核心电磁计算库
│   ├── core/                          # 物理规范、3D 坐标系、馈源、通用反射面抽象
│   │   ├── ticra_field.py             # TICRA 场单位、极化投影、.cut 读写与 GRASP 定量对比
│   │   ├── coordinates.py             # [新增] GRASP 风格 3D 刚体局部坐标系 CoordinateFrame
│   │   ├── feed_csp.py                # 复源点（CSP）Huygens 高斯波束馈源与物理自检
│   │   └── surface.py                 # [新增] 通用反射面基类与带符号主曲率局部二次曲面模型
│   ├── mesh/
│   │   └── quadrature.py              # [收口] GRASP 面积型极坐标求积（抛物面/双曲面/通用面/PTD 边缘）
│   ├── solvers/
│   │   ├── po/                        # PO / FPO / 近场 FPO / PTD / 孔径场法基准求解器
│   │   ├── gbma/                      # GBMA 核心（馈源展开、单束、远场、近场、双级级联）
│   │   └── sbr/                       # 双反射面 SBR（GO-PO）射线追踪求解器
│   └── viz/
│       └── cut_compare.py             # [新增] 统一方向图绘图与 GRASP 误差报表模块
├── scripts/                           # 可直接运行的实验入口脚本
│   ├── _bootstrap.py                  # 免安装路径引导与统一目录常量
│   ├── run_single_reflector.py        # 单反射面多算法对比（原 c.py）
│   ├── run_single_fpo_ptd.py          # 单反射面 FPO + PTD 分析（原 cp.py）
│   ├── run_nearfield_demo.py          # 1D/2D 近场验证演示（原 run_nearfield_demo.py）
│   ├── run_dual_reflector.py          # 双反射面 Dual-FPO / Full-GBMA 求解（原 dual_reflector_main.py）
│   ├── run_sbr_comparison.py          # 双反射面 SBR vs Dual-FPO vs Full-GBMA 对比与出图
│   └── plot_cuts.py                   # 统一 .cut 绘图与 GRASP 对比工具（合并替代原 p.py / dp.py）
└── tests/                             # [新增] 自动化物理自检与回归测试套件（unittest）
    ├── test_core_physics.py
    ├── test_single_gbma.py
    └── test_dual_and_nearfield.py
```

### 模块依赖架构

```mermaid
flowchart TD
    Scripts["scripts/* (实验入口与绘图 CLI)"]
    Tests["tests/* (物理自检与回归测试)"]
    Viz["pogbma.viz (绘图与 GRASP 误差报表)"]
    GBMA["pogbma.solvers.gbma (远场 / 近场 / 双级级联)"]
    PO["pogbma.solvers.po (PO / FPO / 近场 FPO / PTD / 孔径场)"]
    SBR["pogbma.solvers.sbr (GO-PO 射线追踪)"]
    Mesh["pogbma.mesh (GRASP 面积型极坐标求积与 PTD 边缘)"]
    Core["pogbma.core (TICRA 规范 / 3D 坐标系 / CSP 馈源 / 通用反射面)"]

    Scripts --> Viz
    Scripts --> GBMA
    Scripts --> PO
    Scripts --> SBR
    Tests --> GBMA
    Tests --> PO
    Tests --> SBR
    Tests --> Core
    Viz --> Core
    GBMA --> PO
    GBMA --> Core
    PO --> Mesh
    PO --> Core
    SBR --> Core
    Mesh --> Core
```

---

## 2. 旧文件迁移映射表

| 原文件（根目录） | 现位置 | 变更说明 |
| :--- | :--- | :--- |
| `ticra_field.py` | `src/pogbma/core/ticra_field.py` | 补齐 `.cut` 读取（CO/CX 分离）、多切面合并写出与 GRASP 误差对比函数 |
| `feed_csp.py` | `src/pogbma/core/feed_csp.py` | 迁移至 `core`，`verify_feed_physics` 返回结构化误差字典供单测断言 |
| `mesh_parabolic.py` | `src/pogbma/mesh/quadrature.py` | 与双曲面求积、`grasp_po_grid_sizes` 及通用曲面求积统一收口 |
| `po_solver.py` / `fpo_solver.py` / `fpo_nearfield.py` / `ptd_solver.py` / `aperture_solver.py` | `src/pogbma/solvers/po/` | 统一归口为 PO/FPO/PTD 参考求解器子包 |
| `gb_farfield.py` / `gb_single.py` / `gbma.py` / `gbma_nearfield.py` / `gbma_dual.py` | `src/pogbma/solvers/gbma/` (`farfield.py`, `nearfield.py`, `dual_stage.py`) | 曲面几何抽离至 `core/surface.py`，全面升级为带符号主曲率；近场补齐内区剪枝 |
| `sbr_dual.py` | `src/pogbma/solvers/sbr/sbr_dual.py` + `scripts/run_sbr_comparison.py` | 拆分为纯算法库与对比脚本，彻底清除硬编码 Linux 路径 |
| `c.py` / `cp.py` / `run_nearfield_demo.py` / `dual_reflector_main.py` | `scripts/run_single_reflector.py` 等 4 个入口脚本 | 输出统一写往 `outputs/cuts/`，双反入口支持自动打印 GRASP 误差报表 |
| `p.py` / `dp.py` | `src/pogbma/viz/cut_compare.py` + `scripts/plot_cuts.py` | 合并消除高度重复代码，修复 CO/CX 混算问题 |
| `grasp.cut`, `dual_grasp*.cut` | `data/grasp_ref/` | 与仿真输出隔离，作为只读对标基准 |
| `PO_*.cut`, `FPO_*.cut`, `Dual_*.cut`, `*.png` | `outputs/cuts/{single,dual}/`, `outputs/figures/` | 统一归档管理 |
| `chou1997.pdf`, `hsi-tsengchou2001.pdf` | `docs/references/` | 文献资料归档 |

---

## 3. 本次“打地基”主要完善的 7 项实质内容

### 3.1 引入 GRASP 风格三维刚体坐标系（`src/pogbma/core/coordinates.py`）
- 新增 `CoordinateFrame(origin, R)`，支持 `from_euler_zyz`（对应 TICRA GRASP 标准 Z-Y-Z 欧拉角）、`from_axis_angle`、`from_z_axis`、坐标系父子复合 `compose()` 与逆变换 `inverse()`。
- 矩阵行向量约定 `R = [x̂; ŷ; ẑ]` 与 GBMA 求解器 `Rl` 保持一致，为后续**偏馈卡塞格伦、倾斜副面、三反/四反毫米波准光波束波导（BWG）**的任意 3D 装配做好底层坐标树准备。

### 3.2 通用光滑反射面抽象与带符号主曲率升级（`src/pogbma/core/surface.py`）
- **升级主曲率表示**：将 `LocalSurfaceModel` 与 `BatchChouPathakSolver` / `BatchChouPathakNearFieldSolver` 内部的曲率半径倒数 `1/R1, 1/R2` 全面升级为**带符号主曲率 `kappa1, kappa2`**（同时保留 `R1, R2` 兼容属性）。
  - 凹面（抛物面、椭球面）：$\kappa < 0$；
  - 凸面（卡塞格伦双曲面）：$\kappa > 0$；
  - **平面折叠镜**：$\kappa_1 = \kappa_2 = 0$，彻底消除 $1/R \to 1/\infty$ 除零奇异，已通过单测验证 45° 斜入射平面镜的镜面反射；
  - 天然兼容鞍面与未来 Zernike / 修正 Jacobi 自由赋形曲面。
- **Weingarten 形状算子通用构造**：`LocalQuadraticSurface.from_surface_derivatives(...)` 仅需任意光滑曲面 $z=f(x,y)$ 的一阶与二阶偏导，即可自动特征分解出精确局部主方向与带符号主曲率。
- **新增多反射面常用几何**：在保留 `ParabolicReflector`、`HyperboloidReflector` 接口的同时，新增 `EllipsoidReflector`（格里高利/BWG 椭球聚焦镜）和 `FlatReflector`（平面折叠镜），全部支持绑定 3D `CoordinateFrame`。

### 3.3 统一求积网格模块收口（`src/pogbma/mesh/quadrature.py`）
- 将原本分散在 `mesh_parabolic.py` 与 `dual_reflector_main.py` 中的 `grasp_po_grid_sizes`、`generate_parabolic_quadrature`、`generate_hyperboloid_quadrature` 统一收口，并新增 `generate_surface_quadrature(surface, po1, po2)`，可对任意 `ReflectorSurface`（含 3D 倾角位姿）直接生成 GRASP 面积型极坐标求积点。
- **严格保留避坑规范**：极坐标内环方位点数继续保留 `+16` 常数安全余量，避免远旁瓣环向混叠。

### 3.4 修复 `.cut` 读取 CO/CX 混淆问题并建立 GRASP 定量对标引擎
- **修复隐患**：原 `p.py`/`dp.py` 的 `load_cut_file` 将 `|e1|² + |e2|²` 相加作为增益，在 $\phi=45^\circ$ 或偏馈场景下会把交叉极化混入主极化。现已在 `ticra_field.load_cut_file` 中严格分离 `e1`/`e2` 复场及 `co_dbi`、`cx_dbi`、`total_dbi`。
- **支持 GRASP 标准合并导出**：新增 `save_combined_cut_file`，可将多切面的 CO 与 CX 写入单个 `.cut` 文件，与 GRASP 输出格式一致。
- **新增定量误差评估**：`compare_pattern_cuts` 与 `print_grasp_comparison_report` 支持异构角度网格（如 GRASP 1001 点 vs GBMA 501 点）自动插值对齐，输出峰值偏差、幅度最大/RMS 相对误差与全局相位对齐后的复矢量误差。

### 3.5 GBMA 近场剪枝加速与远场节点自适应
- **近场 GBMA 内区边缘剪枝**（`src/pogbma/solvers/gbma/nearfield.py`）：将远场已验证的 `skip_interior_edge=True`（跳过远离外缘 $>5w_m$ 的内区波束复牛顿迭代）同步至 `BatchChouPathakNearFieldSolver`，在多反射面级间近场传播中可省去大量冗余迭代（实测与关闭剪枝差异 $< -100\text{ dB}$）；同时提供可选 `include_nf_term` 开关以在紧凑毫米波近距镜间补全 $1/(jkR)$ 项。
- **远场 FPO-GBMA 自适应节点数**（`src/pogbma/solvers/gbma/farfield.py`）：`compute_fpo_gbma_far_field` 支持传入 `n_cheb_nodes=0` 按扫描方向余弦跨度与波束光斑自动确定 Chebyshev 节点数（传入正整数则保持旧行为不变）。

### 3.6 清除遗留缺陷与标准化工程配置
- 移除原 `sbr_dual.py` 中的硬编码 Linux `sys.path` 路径，拆分为算法模块与 `scripts/run_sbr_comparison.py`。
- 新增 `pyproject.toml`、`.gitignore`、更新 `.vscode/settings.json`（自动识别 `src` 与 `tests`），并在 `scripts/_bootstrap.py` 中支持免安装直接运行任意脚本。

### 3.7 建立自动化物理自检与回归测试套件（`tests/`）
新增 9 项自动化单元测试，确保后续扩展多反射面新特性时不引入数值回退：
- `test_core_physics.py`：复源点馈源麦克斯韦旋度与 $4\pi$ 功率守恒、PTD+PO 还原 Sommerfeld 精确解、`CoordinateFrame` 3D 复合/逆变换往返、Weingarten 通用主曲率对标抛物面/双曲面/椭球面/平面镜、`.cut` CO/CX 分离与定量对比；
- `test_single_gbma.py`：12 GHz 单反射面 PO vs FPO vs GBMA vs FPO-GBMA（定节点与自适应节点）一致性、平面折叠镜 45° 镜面反射无奇异验证；
- `test_dual_and_nearfield.py`：近场 PO/FPO/GBMA 及近场内区剪枝一致性、SBR 曲率解析自检、15 GHz 双反射面 Full-GBMA 实算对标 `data/grasp_ref/dual_grasp.cut`。

---

## 4. 本次重构验证结果

1. **自动化测试**：`python -m unittest discover -s tests -v` **全部 9/9 通过**（含物理自检、平面镜验证、近场剪枝精度验证与双反 GRASP 基准回归）。
2. **双反 GRASP 定量对标**（`python scripts/plot_cuts.py --mode dual --no-show`，参考真值 `data/grasp_ref/dual_grasp1.cut`）：

| 对比窗口 | 算法 | 峰值 (dBi) | 峰偏 (dB) | 最大幅差 (dB) | RMS 幅差 (dB) | 相位对齐复场 RMS (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| $[-2^\circ, 2^\circ]$ | Dual-FPO | 62.770 | +0.0000 | -111.70 | -122.44 | -119.89 |
| $[-2^\circ, 2^\circ]$ | Dual-FPO-GBMA | 62.773 | +0.0034 | -55.32 | -66.12 | -61.01 |
| $[-2^\circ, 2^\circ]$ | Full-GBMA | 62.799 | +0.0298 | -47.82 | -58.77 | -57.53 |
| $[-5^\circ, 5^\circ]$ | Dual-FPO | 62.770 | +0.0000 | -104.71 | -122.29 | -118.28 |
| $[-5^\circ, 5^\circ]$ | Full-GBMA | 62.799 | +0.0298 | -47.82 | -62.67 | -61.40 |

---

## 5. 常用运行命令速查

```powershell
# 运行全部自动化测试
python -m unittest discover -s tests -v

# 运行双反射面仿真与 GRASP 自动对标
python scripts/run_dual_reflector.py

# 运行单反射面多算法对比 / FPO+PTD / 近场验证 / SBR 对比
python scripts/run_single_reflector.py
python scripts/run_single_fpo_ptd.py
python scripts/run_nearfield_demo.py
python scripts/run_sbr_comparison.py

# 绘制并打印 GRASP 误差报表（--no-show 跳过弹窗）
python scripts/plot_cuts.py --mode dual --no-show
python scripts/plot_cuts.py --mode single --no-show

# （可选）以可编辑模式安装 pogbma 包
pip install -e . --no-build-isolation --no-deps
```

---

## 6. 下一阶段多反射面研究推进路线（基于新地基）

1. **通用多反射面级联引擎（`pogbma/solvers/gbma/multi_stage.py`）**：基于 `CoordinateFrame` + `ReflectorSurface`，抽象 `Feed → Mirror_1 → Mirror_2 → ... → Mirror_K → FarField` 任意级联流水线，摆脱卡塞格伦虚焦点 $F_1$ 强先验。
2. **双极化矢量展开**：将级间单极化标量投影升级为正交双极化 $(\hat{e}_{h1}, \hat{e}_{h2})$ 同步展开，准确捕获偏馈多反射面的交叉极化（CX / XPD）并与 GRASP 全面对标。
3. **毫米波典型多反射面算例对标**：构建 Ka/W/G 波段（30–300 GHz）偏馈双反（Mizuguchi 条件）及三反/四反准光波束波导（BWG）算例，系统对比 GBMA 与 GRASP 在精度与计算加速比上的标度规律。
