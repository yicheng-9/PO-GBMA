# pogbma-geminni — 反射面天线 FPO / GBMA / SBR 快速电磁计算工程

面向电大尺寸单/双反射面天线的 Python 快速高频仿真与赋形优化前置工程，严格遵循 **TICRA GRASP** 场归一化约定（$\text{watt}^{1/2}$，馈源总辐射功率为 $4\pi\text{ W}$），已完成与 **TICRA GRASP SE 24.0** 的基准对标。

## 1. 工程定位与全局约定

- **物理单位与约定**：远场与近场均采用 TICRA 规范；Ludwig-3 极化投影（`ticra_field.py`）；输出标准 GRASP `.cut` 文件。
- **当前计算范围**：聚焦单/双反射面 **PO / FPO（快速物理光学）**、**GBMA（高斯波束分析法）**、**FPO-GBMA 混合法** 与 **SBR（GO-PO）** 的精度与速度对比；**双反射面当前暂不引入 PTD 边缘绕射项**，也不含副面遮挡。
- **兼容性**：保留原有单反射面脚本 `c.py`、`gbma.py`、`gb_single.py`、`ticra_field.py` 的接口约定（注：`c.py` 中引用的 `po_solver.py` 和 `aperture_solver.py` 属于外部未同步模块）。

## 2. 模块清单与职责

| 文件 | 状态 | 核心职责 |
| :--- | :---: | :--- |
| `ticra_field.py` | 基础 | 光速 `C0`、Ludwig-3/球面/圆极化投影 `project_polarization`、`safe_db`、`.cut` 读写 |
| `feed_csp.py` | 基础 | 复源点高斯馈源 `ComplexGaussianFeed`（功率严格归一化至 $4\pi\text{ W}$） |
| `fpo_solver.py` | 基础 | 远场 FPO 子域划分 `build_fpo_subdomains` 与 Chebyshev 远场插值 `compute_fpo_far_field` |
| `gb_single.py` / `gbma.py` | 基础 | 局部二次曲面模型 `LocalSurfaceModel`、单/批量 Chou-Pathak 远场 GBMA 求解器 |
| `mesh_parabolic.py` | 已升级 | 抛物面极坐标求积升级为 GRASP 面积型全局 Gauss-Legendre（$u=(\rho/a)^2$）+ 对称环向采样 + 内环 `+16` 常数安全余量 |
| `gb_farfield.py` | 已修复 | 频率自适应光斑 `w_scale=1.25`、固定间距 `dtheta_factor=0.78`、移除冗余倾斜因子，消除 50 GHz 旁瓣误差与峰偏 |
| `fpo_nearfield.py` | 新增 | GRASP §4.2.1.2 完整近场核（含 $1/(jkR)$ 项）、`compute_spillover`、直接近场 PO、1D/2D/极坐标 2D 近场 FPO |
| `gbma_nearfield.py` | 新增 | Chou 1997/2001 有限距离近场 GBMA 求解器 `BatchChouPathakNearFieldSolver` 与近场 FPO-GBMA |
| `gbma_dual.py` | 新增 | 凸双曲面 `HyperboloidReflector` / `LocalHyperboloidModel`、第一级局域窄光斑副面 `SubreflectorGBMA`、第二级虚源复展开 `DualStageGBMAExpansion` |
| `dual_reflector_main.py` | 新增 | 15 GHz 卡塞格伦双反射面主入口：串联 `Dual-FPO`、`Dual-FPO-GBMA`、`Full-GBMA`，含自适应网格、Spillover、离网自检与 `.cut` 导出 |
| `sbr_dual.py` | 新增 | 双反射面 SBR（副面 3D 曲面 GO 射线追踪 + Deschamps 散度因子 + 主面 FPO）及三方法对比绘图脚本 |
| `run_nearfield_demo.py` | 新增 | 12 GHz / 50 GHz 近场（$z=1.5\text{ m}$）1D 切面与 2D 平面 PO/FPO/GBMA 验证入口 |

## 3. 核心算法路线与关键技术决策

1. **极坐标 2D 近场 FPO（副面 $\to$ 主面级联）**
   - 依据 [Bucci & Franceschetti (1987)](https://www.semanticscholar.org/paper/23abd00a11b7d693f5f5acc2ba96b262c02a0d5b) 空间带宽理论与 [Letrou & Boag (2006)](https://usncursi.org/archive/aps-ursi/2006/papers/1192.pdf) 双反射面 FPO 思路，在主面极坐标下采用「径向 Chebyshev + 环向周期三角插值」重构副面散射近场，相对直接近场 PO 误差达 **$-88.9\text{ dB}$**。
   - 双反射面主面径向网格需同时解析远场扫描角与副面边缘绕射波纹，采用自适应公式 `main_po1 = ceil(margin * auto_m_po1 + round(7.5 * (D_sub/lam) * sin(theta_m)))`（默认 `po_safety_margin = 1.25`）。
2. **双级全 GBMA（`Full-GBMA`）**
   - **第一级（副面）**：卡塞格伦副面焦距远大于口径且凸曲率大，若将束腰放在馈源 $F_2$ 会因衍射下限导致光斑过大并引发三次曲率相位误差。现采用**局域窄光斑 + 匹配球面波前曲率**策略：$Q^i(0)=1/d_m - j\,2/(k w_{\text{spot}}^2)$（`w_spot_lam=4.0`），兼顾窄光斑与精确波前曲率。
   - **第二级（主面）**：先叠加第一级副面高斯波束，剥离虚焦点 $F_1$ 的球面波相位 $e^{-jkr_{F1}}/(kr_{F1})$ 后做极坐标粗网格插值（`interp_k_rho=56, interp_k_phi=12`），再用 Hermitian 正定正规方程做主面复最小二乘 GB 展开（`main_w_scale=1.25`），全程零数值面元积分。
3. **SBR（GO-PO）定位**
   - 副面用通用 3D 曲面 GO（Deschamps / Kouyoumjian-Pathak 波前曲率矩阵，双曲面上与解析虚焦点距离 $r_1$ 吻合至 $1.2\times 10^{-15}\text{ m}$），主面用 FPO。速度极快（13 ms），但因忽略副面有限口径边缘绕射，系统性丢失主面径向菲涅尔波纹与约 $5.3\text{ dB}$ 边缘滚降。
4. **论文理论表述边界（GBMA vs Gabor）**
   - 经典临界采样 Gabor（$\Delta x\Delta k_x=2\pi$）在 $L^2$ 完备但受 Balian–Low 定理制约数值病态，工程需过采样形成超完备框架；GBMA 借助主波前光滑先验将 4D 相空间降维为 2D 过采样非正交展开。**论文中 Gabor 仅在绪论作背景对比，正文不展开、不推 Gabor 闭式解**，重点呈现 Chou & Pathak 局部曲面闭式框架及本工程在自适应束腰、双反级联与赋形上的改进。

## 4. 已验证的基准数据

### 4.1 单反射面宽频 GBMA 精度（$D=1.0\text{ m}, F=0.6\text{ m}, \phi=0^\circ, \theta\in[0^\circ, 50^\circ]$）

| 频率 | 电尺寸 | 波束数 $M$ | FPO 峰值 (dBi) | GBMA 峰偏 (dB) | 最大误差 (dB) | RMS 误差 (dB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 12 GHz | $40.0\lambda$ | 73 | 40.922 | -0.0252 | -42.2 | -57.8 |
| 20 GHz | $66.7\lambda$ | 121 | 45.359 | -0.0094 | -46.5 | -64.1 |
| 40 GHz | $133.4\lambda$ | 241 | 51.380 | -0.0032 | -52.4 | -72.3 |
| 50 GHz | $166.8\lambda$ | 301 | 53.318 | -0.0035 | -54.0 | -74.9 |
| 60 GHz | $200.1\lambda$ | 367 | 54.902 | -0.0022 | -55.7 | -77.6 |

### 4.2 卡塞格伦双反射面综合对比（15 GHz, $D=10\text{ m}, F/D=0.6, 2c/F=0.5, e=1.5, D_{\text{sub}}=43.2\lambda$）

测试范围：$\phi=0^\circ,\ \theta\in[-2^\circ, 2^\circ]$（401 点）；GRASP 基准为 TICRA GRASP SE 24.0 单线程运行结果。

| 方法 | 耗时 | 主瓣增益 (dBi) | 峰值偏差 | 最大误差 | RMS 误差 | 主面截获功率 / Spillover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GRASP SE 24.0** | 9.29 s（3 切面） | — | — | 基准 | 基准 | `0.923292` (0.3466 dB) |
| **Dual-FPO** | 9.30 s | **62.77** | 基准 | 与 GRASP $[3^\circ, 4.8^\circ]$ 差 $\le 0.008\text{ dB}$ | — | `0.923295` (0.3466 dB) |
| **Full-GBMA** | **1.26 s** | **62.80** | **+0.029 dB** | **-41.32 dB** | **-52.21 dB** | — |
| **SBR (GO-PO)** | **0.013 s**（精简） | **63.01** | **+0.241 dB** | **-27.60 dB** | **-41.74 dB** | `0.934252` (0.2954 dB) |

- **关键旁瓣表现**：SL#6–8（$0.81^\circ\text{–}1.09^\circ$）处存在副面绕射引起的菲涅尔凹陷，Full-GBMA 准确复现（误差 $0.00\text{–}0.75\text{ dB}$），而 SBR 因忽略副面衍射出现 $+2.38\text{–}2.88\text{ dB}$ 系统性偏高（主面入射场 $H$ 的 RMS 误差达 10.10%）。

## 5. 关键避坑记录（接手修改时切勿回退）

1. **禁止将 GBMA 束腰钉死在 `w_rel=0.25`**：50 GHz 时会导致四次近轴相位滞后，必须保持频率自适应 `w = clip(w_scale * sqrt(4*df/k), ...)`，且不要在 `Psi_mat` 中乘额外的 `0.5*(1+cos_gamma)` 倾斜因子。
2. **极坐标近场 FPO 环向节点数 `k_phi` 不可硬编码偏小**：先前 `k_phi=28` 在 $\phi=0^\circ$（恰为粗节点）隐藏了混叠误差，离网角 $\phi=23^\circ$ 才暴露。现已由 `2*(oversample * k * R_sub * sin(theta_max) + 6)` 自动决定，校验精度时必须测离网方位角。
3. **抛物面极坐标内环方位点数保留 `+16` 常数余量**：不能把安全余量乘以 `rq/a` 缩放掉，否则 $[3^\circ, 5^\circ]$ 远旁瓣会出现 $-70\text{ dB}$ 级环向混叠本底。
4. **副面 GBMA 不能在单波束层面直接做极坐标插值**：副面边缘绕射中心偏移会导致单波束插值需要 $>720$ 点；必须先叠加全部副面波束、再统一剥离虚焦点 $F_1$ 球面波相位后插值。
5. **多反射面复杂度认识**：多级 PO 是按反射面数量 $K$ 逐层串联计算，复杂度为 $O((K-1)f^4)$（线性随面数增加，非指数维数灾难），GBMA 的核心优势在于将单级 $O(f^4)$ 降至准解析级数求和，频段越高、迭代赋形次数越多，加速越显著。

## 6. 下一步扩展路线

1. **偏馈卡塞格伦（Mizuguchi 条件）**：在 `HyperboloidReflector` 与 `DualStageGBMAExpansion` 中引入副面刚体倾角 $\beta$、倾斜主面虚源轴 `zf_hat`，并将极坐标插值环向节点 `full_gbma_interp_k_phi` 提高至 `24–32`。
2. **反射面赋形与多保真度优化**：将 `LocalSurfaceModel` 由曲率半径 $(R_1, R_2)$ 推广为带符号主曲率 $(\kappa_1, \kappa_2)$（支持 Zernike / 修正 Jacobi 多项式自由曲面及局域二次曲面最小二乘拟合），构建 **Full-GBMA 快速寻优 + Dual-FPO 精确复核** 的波束赋形闭环。
3. **工程细节**：在 `ticra_field.py` 中可选支持将 CO 与 CX 合并写入单个 GRASP `.cut` 文件，减少 I/O 文件数。
