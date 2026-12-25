# pogbma-geminni — 毫米波单/多反射面天线 FPO / GBMA / SBR 快速电磁计算工程

面向电大尺寸毫米波单/多反射面天线的 Python 快速高频仿真与优化框架，严格遵循 **TICRA GRASP** 场归一化约定（$\text{watt}^{1/2}$，馈源总辐射功率为 $4\pi\text{ W}$），已完成与 **TICRA GRASP SE 24.0** 的基准对标。

> **工程文档导航**：
> - 架构重构与核心底座：[docs/ARCHITECTURE_REFACTOR.md](docs/ARCHITECTURE_REFACTOR.md)
> - 双极化矢量高斯波束展开：[docs/DUAL_POL_VECTOR_GBMA.md](docs/DUAL_POL_VECTOR_GBMA.md)
> - 宽角远旁瓣精度与近场 GBMA 性能优化：[docs/WIDE_ANGLE_AND_NEARFIELD_GBMA.md](docs/WIDE_ANGLE_AND_NEARFIELD_GBMA.md)
> - PO 网格自动收敛、同心环 FFT 近场 FPO 与 `Full-GBMA` V2 总结：[docs/FPO_AUTOCONV_AND_FULL_GBMA_V2.md](docs/FPO_AUTOCONV_AND_FULL_GBMA_V2.md)
> - 论文三大创新点核心公式推导、符号表与文献对标手册：[docs/THESIS_INNOVATIONS_AND_FORMULAS.md](docs/THESIS_INNOVATIONS_AND_FORMULAS.md)
> - 斜六边形 0-CG 2D-FFT 双极化波束反卷积原理详解：[docs/HEX_2D_FFT_DECONVOLUTION_GUIDE.md](docs/HEX_2D_FFT_DECONVOLUTION_GUIDE.md)
> - Stage 3 高速远场引擎（内区低秩核分离 + 零 Cardano 鞍点 + 统一 2D/多切面引擎）：[docs/STAGE3_FAST_FARFIELD_ENGINE.md](docs/STAGE3_FAST_FARFIELD_ENGINE.md)

## 1. 目录结构

```text
pogbma-geminni/
├── pyproject.toml                  # Python 包配置（src 布局）
├── src/pogbma/
│   ├── core/                       # ticra_field / coordinates / feed_csp / surface
│   ├── mesh/                       # quadrature（GRASP 面积型极坐标求积与 PTD 边缘）
│   ├── solvers/
│   │   ├── po/                     # PO / FPO / 近场 FPO / PO 自动收敛 / PTD / 孔径场法
│   │   ├── gbma/                   # 馈源展开 / 单束 / 远场 / 近场 / 双级级联
│   │   └── sbr/                    # 双反 SBR (GO-PO)
│   └── viz/                        # cut_compare（统一绘图与 GRASP 误差报表）
├── scripts/                        # 实验运行与绘图入口
├── tests/                          # unittest 物理自检与回归测试套件
├── data/grasp_ref/                 # GRASP 基准参考 .cut 文件
├── outputs/                        # 仿真 .cut 输出与对比图
└── docs/                           # 架构说明与参考论文 PDF
```

## 2. 快速运行

无需预先安装，在项目根目录直接运行即可：

```powershell
# 1. 运行自动化物理自检与回归测试（41 项）
python -m unittest discover -s tests -v

# 2. 双反射面 Dual-FPO / Full-GBMA 求解与 GRASP 自动对标
python scripts/run_dual_reflector.py

# 3. 方向图绘图与 GRASP 定量误差报表
python scripts/plot_cuts.py --mode dual --no-show

# 4. 其他实验入口
python scripts/run_offset_dual_50ghz.py --no-show
python scripts/run_single_reflector.py
python scripts/run_single_fpo_ptd.py
python scripts/run_nearfield_demo.py
python scripts/run_sbr_comparison.py
```

## 3. 核心算法路线与关键技术决策

1. **极坐标 2D 近场 FPO 与 GRASP 风格 PO 网格自动收敛（`auto_converge.py`）**
   - 在主面极坐标下采用「一次性粗包络缓存（`prepare_fpo_near_field_polar`）+ 同心圆环批量径向 Chebyshev + 环向 1D-FFT / 闭式 Dirichlet 核（`eval_fpo_near_field_polar`）」重构副面散射近场，支持正馈与偏馈目标口径；1D/2D 平面近场 FPO 在极近场粗节点饱和时自动直算免插值（回归 `-259 dB` 机精），配套近场 GBMA 亦采用 L3 分块 2 线程流式规约（50–150 GHz 极近/中近场 2D 较 FPO 快 `5.5×–14.3×`）。
   - 默认启用 **GRASP §4.2.1.3.2 风格解耦 PO 网格自动收敛**（`po_auto_converge=True, po_field_accuracy_db=-80.0`，先固定起步 `po1` 消除方位混叠收敛 `po2`，再独立收敛径向 `po1` 与交叉复核），彻底取代特定双反手写波纹经验公式，统一适用于正馈/偏馈、单反/双反/多反、Zernike 赋形与离焦系统。
   - 在 15 GHz 双反基准下，`-80 dB` 自动收敛自动选中副面 `41×133`（`3,940` 点，4 次试算）与主面 `69×151`（`7,436` 点，4 次试算，因全局 Gauss-Legendre 谱精度较 GRASP 的 `295×150 = 29,257` 点少 **3.9×**），全链路 **`4.51 s`**（较单线程 GRASP SE `9.23 s` 快 **2.05×**），Spillover `0.923293` 6 位严格一致，$[-2^\circ, 2^\circ]$ 最大/复场 RMS 差达 **$-113.55 / -118.46\text{ dB}$**，$[-5^\circ, 5^\circ]$ 达 **$-84.58 / -102.10\text{ dB}$**（调至 `-100 dB` 时主面 `79×185 = 10,239` 点即达 `-104.67 / -117.82 dB`）。
2. **单/双反射面统一 0-CG 2D-FFT 全 GBMA（`HexFFTSingleGBExpansion` & `Full-GBMA`）与双向 2D-FFT 全频域闭环**
   - **单反射面统一引擎（`HexFFTSingleGBExpansion`, `mode="hex_fft"`）**：将抛物面一阶等圆投影 0-CG 斜六边形 2D-FFT 双极化展开推广至单反射面，直接采样馈源精确三维复磁场（或任意强交叉/椭圆极化 `field_fn`），同时将经典 Chou-2001 (`mode="multi"`) 升级为 Cholesky + 解析向量化求交（提速 `6.3×`）。在 50 GHz $500\lambda$ 偏馈单反上，0-CG 2D-FFT 展开耗时由原版 `1,573 ms` 压至 **`57.7 ms`**（**`27.3×`**，FFT 仅 `3.9 ms`），CO/CX 精度提升 **`+9~10 dB`**（`-64.8 / -81.0 dB` 与 `-88.3 dB`），并直接解锁 Stage 3 `sheared_hex_2d_fft`（`151×151` 立体图 `2.18 s`，2D/1D 一致性 `-108.7 dB`）及零重展开赋形推进接口。
   - **双反第一级（副面）**：采用**曲率自适应局域窄光斑 + 匹配球面波前曲率**策略 $Q^i(0)=1/d_m - j\,2/(k w_{\text{spot}}^2)$、外延支撑光环与物理测试域解耦（`test_margin=1.02` + 贴边锁定环）的切向电流 $\mathbf{J}$ **2D 正交基满秩降维**（`(3N,2M) → (2N,2M)`，零拷贝 `zherk` + Cholesky 提速 `2.4×`，拟合残差 `3.04e-5`），以及默认启用的**无极点半平面条件高斯高阶近场闭式解（`Zero-Pole HP-HO-NF`）**（含 3 层零误判镜像对称折叠、死对紧缩、逐列分块不变高阶门控与 L3 缓存 2 线程并行，50 GHz 偏馈副面近场传播提速 `3.13×` 至 `975 ms`）。
   - **双反第二级（主面）与 Stage 3 远场引擎**：叠加第一级副面波束、剥离虚焦点 $F_1$ 球面相位后按副面衍射带宽与**自适应方位 FFT 带宽检验（`k_phi=8 -> 16` 自动升级）**选定极坐标插值网格；主面晶格间距按**零经验常数闭式泊松求和公式** $\sin\theta_{\text{nyq,req}} = \frac{\sqrt{3}}{2}\frac{\sin\theta_{\text{geo,max}}}{1 - \frac{3\alpha^2}{4\pi^2}\ln(1/\varepsilon_{\text{tol}})}$ 封顶（大扫角跨栅瓣区自动切换重叠比 $\alpha=0.80$ 将周期栅瓣压至 $-179\text{ dB}$，扫至 $20^\circ$ 仍锁定 `~9,900` 束、跨栅瓣 $[10^\circ,15^\circ]$ 误差 $< -125\text{ dB}$），经纯 0-CG 斜六边形 2D-FFT 去卷积（`~6.7–18 ms`，控制变量下 $F/D=0.6$ 三维矢量拟合误差已达 `-64.7 dB`）与 Stage 3 统一高速远场引擎（内区 2D Chebyshev QR 低秩分离 + 零 Cardano 切线初值鞍点 + 多切面并行 1D-NUFFT / 密集多切面与 2D 立体图自动切换居中斜六边形 2D-FFT），15 GHz 全链路 **`1.04 s`** 对标 GRASP 达 `-0.0010 dB` 峰偏与 **`-77.4 / -89.8 dB`**（$[-5^\circ, 5^\circ]$ 最大/复场 RMS）；50 GHz 偏馈 3 切面全链路 **`1.70 s`**（较 Dual-FPO 快 **`4.69×`**），CO 复场 RMS `-77.1 ~ -81.4 dB`、CX 峰偏 `-0.0016 ~ -0.0042 dB`。
3. **带符号主曲率、3D 坐标系与统一高阶闭式解（`HO-CP97`）**
   - `LocalQuadraticSurface` 与批量 GBMA 远/近场求解器均采用带符号主曲率 $(\kappa_1, \kappa_2)$，统一支持抛物面、双曲面、椭球面、**平面折叠镜（$\kappa=0$）**及 Zernike 赋形面；配合 `CoordinateFrame` 支持 GRASP 风格 3D 刚体位姿。
   - 新增可选统一高阶闭式解 `HO-CP97`（`higher_order=True`，含局部 3/4 阶曲面、Helmholtz/Paraxial 波前演化、无支割离焦 Faddeeva 非微扰四次重整化与阻尼三次鞍点）及常驻 **Cauchy Stokes 护栏**（杜绝高长宽比椭圆边缘束反鞍点爆炸），在 50 GHz 强赋形 Zernike 少束反射面上相对原版 CP97 提升 `+8.9 ~ +12.7 dB`，单束极限宽波束提升 `+10.7 ~ +24.0 dB`，且默认 `higher_order=False` 路径保持零开销。
4. **SBR（GO-PO）定位**
   - 副面用 3D 曲面 GO（Deschamps 散度因子），主面用 FPO。速度极快（13 ms），但因忽略副面边缘绕射，系统性丢失主面菲涅尔波纹与约 $5.3\text{ dB}$ 边缘滚降。

## 4. 已验证的基准数据

### 4.1 单反射面宽频 GBMA 精度（$D=1.0\text{ m}, F=0.6\text{ m}, \phi=0^\circ, \theta\in[0^\circ, 50^\circ]$）

| 频率 | 电尺寸 | 波束数 $M$ | FPO 峰值 (dBi) | GBMA 峰偏 (dB) | 最大误差 (dB) | RMS 误差 (dB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 12 GHz | $40.0\lambda$ | 73 | 40.922 | -0.0252 | -42.2 | -57.8 |
| 20 GHz | $66.7\lambda$ | 121 | 45.359 | -0.0094 | -46.5 | -64.1 |
| 40 GHz | $133.4\lambda$ | 241 | 51.380 | -0.0032 | -52.4 | -72.3 |
| 50 GHz | $166.8\lambda$ | 301 | 53.318 | -0.0035 | -54.0 | -74.9 |
| 60 GHz | $200.1\lambda$ | 367 | 54.902 | -0.0022 | -55.7 | -77.6 |

### 4.2 卡塞格伦双反射面综合对比（15 GHz, $D=10\text{ m}=500\lambda, F/D=0.6, 2c/F=0.5, e=1.5, D_{\text{sub}}=43.2\lambda$）

测试基准：TICRA GRASP SE 24.0（`data/grasp_ref/dual_grasp1.cut`，$\phi=0^\circ$）。

| 方法 | 耗时 | 主瓣增益 (dBi) | 峰值偏差 | $[-2^\circ, 2^\circ]$ 最大幅差 | $[-2^\circ, 2^\circ]$ RMS 幅差 | 主面截获功率 / Spillover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GRASP SE 24.0** | 9.23 s（单线程，3 切面） | 62.770 | 基准 | 基准 | 基准 | `0.923293` (0.3466 dB) |
| **Dual-FPO（默认 `-80 dB` 自动收敛 + 环 FFT）** | **4.51 s**（副 `41×133` / 主 `69×151` = 7,436 点） | **62.770** | **+0.0000 dB** | **-113.55 dB** | **-121.81 dB**（$[-5^\circ,5^\circ]$ `-84.58 / -106.00 dB`；`-100 dB` 档 `-104.67 / -117.82 dB`） | `0.923293` (0.3466 dB) |
| **Dual-FPO-GBMA** | — | **62.773** | **+0.0034 dB** | **-55.32 dB** | **-66.12 dB** | — |
| **Full-GBMA V2（2D 切向 + 镜像折叠 `HP-HO-NF` + 纯 0-CG `hex_fft` + Stage 3 引擎，默认）** | **1.04 s**（较 GRASP 快 **8.9×**） | **62.769** | **-0.0010 dB** | **-77.36 dB** | **-88.83 dB**（$[-5^\circ,5^\circ]$ `-92.72 dB` / 复RMS `-89.79 dB`，$\phi=45^\circ$ CX `+0.025 dB / -54.8 dB`） | — |
| **ABCD-GBMA（直接追踪，零重展开）** | **0.83 s（235 束）** | **62.783** | **+0.0135 dB** | **-46.57 dB** | **-53.21 dB**（注：强照射小副面下旁瓣偏低 1–5 dB，适低溢漏镜） | — |
| **SBR (GO-PO)** | **0.013 s**（精简） | **63.01** | **+0.241 dB** | **-27.60 dB** | **-41.74 dB** | `0.934252` (0.2954 dB) |

## 5. 关键避坑记录（修改时切勿回退）

1. **禁止将 GBMA 束腰钉死在 `w_rel=0.25`**：高频（如 50 GHz）会导致四次近轴相位滞后，必须保持频率自适应 `w = clip(w_scale * sqrt(4*df/k), ...)`，且不要在 `Psi_mat` 中乘额外 `0.5*(1+cos_gamma)` 倾斜因子。
2. **极坐标近场 FPO 环向节点数 `k_phi` 不可硬编码偏小**：需由带宽公式自动决定，校验精度时必须测试离网方位角（如 $\phi=23^\circ$）。
3. **极坐标内环方位点数保留 `+12`（4 倍对齐）常数余量**：不可完全置零按 `rq/a` 缩放，否则副面/主面中心内环（$r \to 0$）会出现方位混叠导致 Spillover 偏差及 $-48\text{ dB}$ 级误差本底。
4. **副面 GBMA 不能在单波束层面直接做极坐标插值**：必须先叠加全部副面波束、统一剥离相心球面相位后再插值。
5. **多反射面复杂度认识**：多级 PO 逐层串联复杂度为 $O((K-1)f^4)$，GBMA 的核心优势在于将单级 $O(f^4)$ 降至准解析级数求和，毫米波频段越高、面数与优化迭代越多，加速比越显著。

## 6. 下一步扩展路线

1. **通用多反射面 GBMA 级联（$K \ge 2$）**：基于 `CoordinateFrame` 与 `ReflectorSurface` 构建通用多级流水线，支持偏馈双反（Mizuguchi 条件）、三反/四反毫米波准光波束波导（BWG）及无理想虚焦点场景。
2. **毫米波赋形与多保真度优化**：在 `LocalQuadraticSurface` 上接入 Zernike / 修正 Jacobi 自由曲面，构建 **Full-GBMA 快速寻优 + Dual-FPO / GRASP 复核** 闭环。
