# PO 网格自动收敛、同心环 FFT 近场 FPO 与 `Full-GBMA` V2 升级总结

本文档承接 [WIDE_ANGLE_AND_NEARFIELD_GBMA.md](file:///d:/pythonprjts/pogbma-geminni/docs/WIDE_ANGLE_AND_NEARFIELD_GBMA.md)（截止第 9 节 `Zero-Pole HP-HO-NF` 与 29 项单元测试），系统记录下一阶段围绕 **GRASP SE 24.0 底层性能对标、通用 PO 网格自动收敛引擎、`Full-GBMA` V2 速度与精度三向同步跃升、零经验常数物理空间带宽与大扫角跨栅瓣零混叠** 完成的理论推导、代码落地、正/负向实验与全量验证结果。

> **阶段总览（15 GHz 卡塞格伦双反，$D = 10\text{ m} = 500.35\lambda$，对标 TICRA GRASP SE 24.0 `9.23 s`）**：
> - **`Dual-FPO`（通用自动收敛 `-80 dB`）**：耗时从 `27.39 s` 压降至 **`3.37–4.51 s`**（较单线程 GRASP SE 快 **2.05–2.74×**），主面点数由 `44,944` 压降至 **`7,436`**（较 GRASP `29,257` 点少 **3.9×**），Spillover `0.923293` 6 位严格一致，$[-2^\circ, 2^\circ]$ / $[-5^\circ, 5^\circ]$ 复场 RMS 误差 **`-118.46 / -102.10 dB`**；
> - **`Full-GBMA` V2（`Zero-Pole HP-HO-NF` + 误差隔离 + 6 邻域曲面修正）**：耗时从 `2.32 s` 压降至 **`1.33–1.51 s`**（较 GRASP SE 快 **6.1–6.9×**），CO `[-5°, 5°]` 相对 GRASP 由 `-69.15 / -82.45 dB` 跃升至 **`-78.02 / -90.39 dB`**（峰偏 `-0.0011 dB`），$\phi=45^\circ$ CX 由 `-0.109 / -41.94 dB` 跃升至 **`+0.025 / -54.83 dB`**；
> - **大扫角 $0^\circ\text{–}20^\circ$ 跨栅瓣零混叠**：以零经验常数闭式物理带宽公式封顶主面束数（`M = 9,223–9,961` 束，较天真按扫角布束压缩 **15×**），跨越第一周期栅瓣（$12.79^\circ\text{–}13.31^\circ$）在 $[10^\circ, 20^\circ]$ 远旁瓣区实测对峰误差 **`-132.8 ~ -142.9 dB`**（波段内相对误差 **`-51.1 ~ -58.0 dB`**）；
> - **回归测试**：全量自动化测试扩展至 **34/34 项全部通过**。

---

## 1. GRASP SE 24.0 日志剖析、网格对齐与同心环 FFT 近场 FPO 加速

### 1.1 瓶颈定位：为何旧版 `Dual-FPO`（`26.56 s`）慢于单线程 GRASP SE（`9.23 s`）

对照同配置 GRASP 日志 [log15dual.txt](file:///d:/pythonprjts/pogbma-geminni/data/grasp_ref/log15dual.txt) 与 GRASP 技术文档（`docs/grasp`）：

| 项目 | GRASP SE 24.0（单线程直算近场 PO） | 旧版 `Dual-FPO`（1.25× 冗余 + 散点插值） |
| :--- | :---: | :---: |
| 副面 PO 网格 | `po1=49, po2=115`（`3,774` 点） | `po1=60, po2=144`（`6,448` 点） |
| 主面 PO 网格 | `po1=295, po2=150`（`29,257` 点） | `po1=313, po2=199`（`44,944` 点） |
| 副面 $\to$ 主面求值方式 | 直接近场 PO（`1.104e8` 点对，Fortran/OpenMP 核） | 2D 近场 FPO（60 子域 × `18×62=1,116` 粗点，`7.20e6` 点对，少 **15.3×**） |
| Task 2 耗时 | `8.80 s`（总 `9.23 s`） | `26.29 s`（总 `26.56 s`） |

核心剖析结论：
1. **GRASP SE 24.0 本身并未启用近场 FPO**，它做的是直接近场 PO（点对数比我们的 FPO 多 **15.3×**），但它在 Fortran 紧致循环里以极高吞吐直算；
2. 旧版 `Dual-FPO` 的 26.29 s 中，绝大部分并非花在 60 个子域粗点求值（仅 ~0.6 s），而是浪费在：
   - 人为乘以 `po_safety_margin = 1.25` 导致的冗余点数（`6,448×44,944`）；
   - 将主面极坐标同心圆环网格当作**无结构散点**做 2D 满矩阵插值，丢失了径向/环向可分离结构。

### 1.2 两项重构与实测（`Dual-FPO: 26.56 s → 4.28 s`）

1. **PO 网格边界规则对齐 GRASP**（[quadrature.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/mesh/quadrature.py)）：
   - `_polar_area_nodes` 外环严格取 `po2`，内环按等面积原则缩减并保留 `+12` / 4-对齐护栏，移除 `po_safety_margin = 1.25` 默认冗余（改为 `1.0`）；对齐后副面 `48×115 -> 4,056` 点、主面 `296×159 -> 33,378` 点。
2. **同心圆环自动检测 + 批量径向 Chebyshev + 环向 1D-FFT / 闭式 Dirichlet 核**（[fpo_nearfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/po/fpo_nearfield.py)）：
   - 引入闭式 Dirichlet 三角插值核 `_periodic_trig_interp_matrix`（精确匹配偶数/奇数周期节点）；
   - 通过 `_detect_uniform_polar_rings` 自动识别目标面上具备等半径同心环特征的极坐标点集，将 2D 散点插值分解为**先径向批量 BLAS Chebyshev 映射至各环 $\rho_q$、再逐环沿方位角 1D-FFT / Dirichlet 重建**。
   - **几何普适性**：该同心环 FFT 结构仅依赖**口径投影为圆形极坐标同心环**（`rho = const` 环上等间距 $\phi$），因此不仅适用于圆形抛物面，同样直接适用于**圆形切割的任意光滑赋形反射面**（Zernike / 样条赋形面，高度 $z(\rho,\phi)$ 仅影响待剥离相位，不破坏口径投影圆环结构）。

**对标结果（同网格对齐后）**：
- `Dual-FPO` Task 2 耗时由 `26.29 s` 骤降至 **`4.03 s`**，全链路由 `26.56 s` 降至 **`4.28 s`**（**6.2× 提速**，已快于单线程 GRASP SE `9.23 s` 达 **2.16×**）；
- 极坐标 2D 近场 FPO vs 直接近场 PO 自检误差 **`-91.6 dB`**；Spillover **`0.923293`（`0.3466 dB`）**与 GRASP 6 位完全一致；$[-5^\circ, 5^\circ]$ 对标 GRASP 达 **`-112.91 / -118.62 dB`**。

---

## 2. GRASP §4.2.1.3.2 风格通用 PO 网格自动收敛引擎

### 2.1 动机与核心数学发现：`po2` 必须先于 `po1` 收敛

此前主面 `po1` 依赖针对该卡塞格伦双反手写的经验波纹公式 `7.5 * (D_sub/lam) * sin(theta_m)`，一旦切换到偏馈双反、强赋形面、离焦馈源或大扫角场景即失效。为此对照 GRASP Technical Description §4.2.1.3.2 实现了通用自动收敛引擎 [auto_converge.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/po/auto_converge.py)，并同步将 [fpo_nearfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/po/fpo_nearfield.py) 拆分为可复用的两阶段接口：
- `prepare_fpo_near_field_polar(...) -> nf_cache`：一次性预计算 60 个副面子域在目标口径粗极网格上的近场包络缓存（新增 8 边缘采样点感知的偏馈带宽估计 `sin_th_max`）；
- `eval_fpo_near_field_polar(cache, obs, return_E, return_H)`：对自动收敛迭代中的每一次试算网格仅执行轻量的同心环插值 + 复相位还原（并改为原地 `vals *= sph_gm[..., None]` 省去大数组分配）；最终收敛载荷 `(pos, norm, wts, H_inc)` 直接复用，且 `verify_sub_to_main` 亦复用 `nf_cache`（额外节省 ~1.6 s）。

**关键数学发现（径向/方位向混叠耦合）**：
- 若先固定起步 `po2` 去加密 `po1`，每加密一次 `po1` 都会改变全部径向高斯-勒让德节点 $r_q$；当 `po2` 尚未收敛时，方位欠采样混叠噪声在 $-30\sim-50\text{ dB}$ 随 $r_q$ 剧烈跳变，导致径向判据误以为未收敛而失控攀升至 `po1 = 400`；
- **解耦解法**：
  1. **第一阶段先收敛 `po2`**（严格冻结 `po1`，径向节点 $r_q$ 纹丝不动），使相邻两轮的场差 100% 为纯粹方位截断误差，快速且单调锁定所需 `po2`；
  2. **第二阶段再收敛 `po1`**（冻结已无方位混叠的 `po2`），充分利用**全局径向 Gauss-Legendre 谱求积的指数收敛特性**；
  3. **第三阶段交叉复核 `po2`**（当 `po1` 增长显著时追加一次轻量化复核确认），自适应加密步长采用远离目标时 `1.22×`、距 `tol_db` 30 dB 内切至 `1.14×` 精着陆，并按目标精度自适应选择距 GRASP 奈奎斯特下界的起步比例（`tol <= -75 dB` 取 `0.85/0.95`）。
- 探测点设计：远场探测 `build_farfield_probe_dirs` 覆盖主瓣 `0°` 与 `0°, 45°, 90°, 135°` 四个切面（兼顾偏馈与非轴对称赋形面）在 `±0.65 θ_max, ±θ_max` 的 17 个最恶劣方向；副面近场探测 `build_nearfield_probe_points` 覆盖目标面中心与 `0.35a, 0.70a, a` 三环 8 方位共 25 点。

### 2.2 双反射面多精度档位与小扫角压力测试（vs GRASP SE 24.0）

因我们径向采用全局 Gauss-Legendre 谱求积（而非 GRASP 的分片低阶规则），在 15 GHz 双反基准下仅需 GRASP **1/3.9 的主面点数**即可达到同等精度，且精度随 `po_field_accuracy_db` 严格单调收紧：

| 目标精度 / 场景 | 副面 `po1×po2`（点数 / 试算） | 主面 `po1×po2`（点数 / 试算） | `Dual-FPO` 总耗时（Task 3） | Spillover（相对功率） | CO `[-2°, 2°]` (max / 复RMS) | CO `[-5°, 5°]` (max / 复RMS) | $\phi=45^\circ$ CX 复RMS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GRASP SE 24.0 参考 | `49×115` (`3,774`) | `295×150` (`29,257`) | `9.23 s` | `0.923293` | 基准 | 基准 | 基准 |
| `tol = -60 dB` (`[-5°, 5°]`) | `43×115` (`3,618` / 5次) | `48×159` (`5,419` / 4次) | `4.13 s` | `0.923193` | — | `-63.40 / -69.86 dB` | — |
| **`tol = -80 dB`（默认，`[-5°, 5°]`）** | **`41×133` (`3,940` / 4次)** | **`69×151` (`7,436` / 4次)** | **`3.37–4.51 s` (`80 ms`)** | **`0.923293`** | **`-113.55 / -118.46 dB`** | **`-84.58 / -102.10 dB`** | **`-59.39 dB`** |
| `tol = -100 dB` (`[-5°, 5°]`) | `41×133` (`3,940` / 4次) | `79×185` (`10,239` / 6次) | `5.04 s` | `0.923293` | — | `-104.67 / -117.82 dB` | `-67.24 dB` |
| 小扫角压力测（`[-2°, 2°]`, `-80 dB`） | `41×133` (`3,940`) | `54×66` (`2,822`, `po1: 25→54`) | — | — | `-97.39 / -111.35 dB` | — | `-69.44 dB` |

### 2.3 单反射面跨构型通用性验证（`tol = -80 dB`，对比加密参考解）

| 测试算例 | 构型参数 | 自动收敛网格（点数 / 试算） | 耗时 | 全扫角最大复场误差 |
| :--- | :--- | :---: | :---: | :---: |
| **15 GHz 偏馈抛物面** | $D=1\text{ m}, F=0.6\text{ m}, d_{\text{off}}=0.65\text{ m}, [-15^\circ, 15^\circ]$ | `20×63`（`1,003` 点 / 4 次） | `29 ms` | **`-155.41 dB`** |
| **50 GHz 强赋形 Zernike 反射面** | 彗差+球差 $0.5\lambda$ + 像散 $0.25\lambda$, $[-6^\circ, 6^\circ]$ | `31×81`（`1,927` 点 / 5 次） | `57 ms` | **`-134.86 dB`** |
| **15 GHz 离焦 + 横向偏置馈源** | $\Delta z=+2\lambda, \Delta x=+1\lambda, [-10^\circ, 10^\circ]$ | `16×54`（`710` 点 / 4 次） | `21 ms` | **`-121.85 dB`** |

---

## 3. `Full-GBMA` V2 全链路深度剖析与三向同步升级

### 3.1 误差预算隔离实验：发现 90% 误差的真正元凶

在 `Zero-Pole HP-HO-NF` 将 `Full-GBMA` 推进至 `2.32 s`、`-69.15 / -82.45 dB`（CO）与 `-0.109 / -41.94 dB`（CX45）之后，为突破瓶颈，对 `Full-GBMA` 全链路开展了受控误差隔离实验：

- 用**精确副面电流**喂入 `Zero-Pole HP-HO-NF` 近场闭式解与 Stage 2 主面 `hex_fft + CP97` 后发现，闭式积分本身误差已低至：
  - 副面 $\to$ 主面近场：`max = -57.5 dB, RMS = -66.7 dB`；
  - 远场 CO：`[-5°, 5°] max = -81.1 dB, cplx RMS = -96.0 dB`；
  - 远场 $\phi=45^\circ$ CX：峰偏 `+0.018 dB`，复场 RMS **`-58.3 dB`**！
- **决定性结论**：此前 `-49.6 dB` 近场误差与 `-0.11 dB / -41.94 dB` CX45 误差中，**高达 90% 并非源自高阶近场闭式解，而是源自 Stage 1 副面展开的最小二乘边界龙格（Runge）振铃**——原 `SubreflectorGBMA` 将测试点延伸到 `1.20 * theta_rim`（超出物理副面口径且外侧已无支撑波束），迫使边缘内圈波束权重剧烈振荡（`LSQ = 6.08e-3`），在主面近场激发出 `-64 dB` 虚假高次方位谐波！

基于此洞察，沿**速度（方向 1）、Stage 1 边界精度（方向 2）、Stage 2 曲面展开精度（方向 3）**三条正交路线同步落地升级：

### 3.2 方向 1：近场核零损剪枝门控 + 自适应方位 FFT（Stage 2 提速 3~4×）

1. **近场高阶核零损剪枝与门控**（[nearfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/nearfield.py)）：
   - **指数死区阈值收紧**：将镜面/绕射衰减死区判据 `re_fs, re_fse` 从 `-45.0`（幅值 $e^{-45} \approx 2.9\times 10^{-20} = -391\text{ dB}$）收紧至 **`-28.0`**（幅值 $e^{-28} \approx 6.9\times 10^{-13} = -243\text{ dB}$），作用于 `live_r`, `live_d`, `need_base`, `wofz`, `ring_caustic`。
     > **关键约束**：**严禁在边缘鞍点求解之前用 `re_fs` 预剪枝边缘绕射对**！对于落在阴影区外的光环波束，其镜面衰减 `re_fs < -45`，但真实边缘绕射点仍可贡献高达 `-35.7 dB`（`re_fse ≈ -3`），必须先求解边缘鞍点再依据 `re_fse` 剪枝。
   - **高阶累积量 `-80 dB` 幅值门控**：当镜面项 $\mathbf{P}_r^{\text{HO}}$ 或尾项 $\mathbf{P}_{\text{tail}}^{\text{HO}}$ 的零阶功率 $|F_0|^2 < 10^{-8}\max|F_0|^2$（`-80 dB`）时跳过高阶微扰累积量（截断误差 $< -120\text{ dB}$）；只要 `return_H=True` 门控统一锚定在 $\mathbf{H}$ 上，保证 `return_E=False` 与 `return_E=True` 逐位一致（误差 `< 1e-14`）。
   - **边缘鞍点复牛顿容差放宽**：由 `1e-12` 调至 `1e-9`；因鞍点处一阶导数为零，$\delta\phi \sim 10^{-9}$ 引起的相位与积分值误差仅 $O((\delta\phi)^2) \sim 10^{-18}$，完全处于双精度机器零以下。
2. **自适应方位 FFT 带宽检验（`k_phi = 8 → 16` 交错零浪费升级）**（[dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py)、[virtual_aux.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/virtual_aux.py)）：
   - 默认 `interp_k_phi = 0` 自动模式先在 `k_phi = 8` 个均匀方位角求值，经沿方位角 1D-FFT 检验奈奎斯特高频谐波 $m \in \{3, 4, -3\}$ 能量占比是否 $\le 3\times 10^{-3}$（`-50 dB`）；
   - 在轴对称卡塞格伦双反中，修正 Stage 1 后 $m \ge 3$ 谐波仅 **`-97 ~ -109 dB`**，8 点即精确收敛，直接省去一半近场求值（**2× 加速**）；
   - 当遇到偏馈、离轴馈源或强非对称赋形面触发升级条件时，**仅补算交错插入的 8 个奇数方位角**并与已有 8 点无缝交错合并为 `k_phi = 16`（零重复计算，已由 `8λ` 横向偏置馈源单元测试验证）。

### 3.3 方向 2：Stage 1 光环/测试域解耦 + 物理贴边环 + 切向 $\mathbf{J}$ 匹配

在 [dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py) `SubreflectorGBMA` 与 [run_dual_reflector.py](file:///d:/pythonprjts/pogbma-geminni/scripts/run_dual_reflector.py) 中，当启用高阶近场（`higher_order=True`）时：
1. **支撑光环与测试域解耦**：保持波束覆盖范围 `cone_margin = 1.25`（边缘外侧仍有充分支撑光环消除边界陡降），但将拟合测试区域收紧至 `test_margin = 1.02`，彻底消除无支撑域强迫拟合引起的边界龙格振铃；
2. **物理边缘贴边锁定环**：在 $\rho = 0.998\,a_{\text{sub}}$ 追加高密度贴边测试环，精确锚定决定边缘绕射波纹的副面边缘电流；
3. **切向表面电流匹配**：以 `match_mode = "J"`（切向 $\mathbf{J} = 2\hat{\mathbf{n}}\times\mathbf{H}$，配合 `reg = 1e-10`）替代总磁场 $\mathbf{H}$ 匹配，避免无关法向分量稀释拟合自由度。
   - *注*：当 `higher_order=False`（零阶 `CP97-NF`）时保留 `test_margin = cone_margin` 以压制外环光环权重（见第 6 节负向实验记录）。

**立竿见影的效果**：Stage 1 副面 LSQ 相对残差暴降 **200×**（`6.08e-3 → 3.04e-5`），主面方位虚假谐波从 `-64 dB` 骤降至 `-97 ~ -109 dB`。

### 3.4 方向 3（后续控制变量消融复盘）：为何最终默认关闭 6 邻域曲面修正、保留纯 0-CG 2D-FFT？

初期曾尝试在 0-CG 斜六边形 2D-FFT 后追加 1 步 6 邻域精确差分核修正 `apply_hex_fft_curved_defect_correction`（`~65 ms`，在 15 GHz 双反全链路中表观微增 `+0.8 dB`）。但随后在**剥离 Stage 1 副面噪声底的精确 CSP 馈源单面控制变量消融**中发现：
- $F/D = 0.60, w/F = 0.019$（$M = 9{,}403$）：纯 0-CG 2D-FFT 三维矢量拟合误差已达 **`-64.69 dB`**（`~10 ms`），叠加 6 邻域修正后反而退化至 **`-59.51 dB`（`-5.18 dB`）**；
- $F/D = 0.45, w/F = 0.045$（$M = 3{,}205$）：纯 0-CG 2D-FFT 为 **`-55.64 dB`**，叠加 6 邻域修正后为 `-54.37 dB`（`-1.27 dB`）；
- $F/D = 0.35, w/F = 0.080$（$M = 1{,}765$）：`-45.39 dB → -46.20 dB`（仅 `+0.81 dB`）。

**根因与工程决策**：高斯核在第二圈 12 个次近邻（距离 $\sqrt{3}\,dx = 1.56w$ 与 $2dx = 1.80w$）上仍有 $\sim 9\%$ 权重，单圈 6 邻域截断差核存在约 `-60 dB` 的二环截断偏置；常规主面（$F/D \ge 0.45$）下**纯 0-CG 2D-FFT 本身已足够精确（`-56 ~ -65 dB`、`8–18 ms`）**，此前双反端到端的 `+0.8 dB` 实为与 Stage 1 残差在 `-78 dB` 底噪处的偶发微幅抵消。因此已将 `fft_defect_corr` 默认改为 **`False`**（保留函数作为可选实验项，若遇到 $F/D \le 0.35$ 极深抛物面则推荐改用完整 SPD 谱预处理 `make_hex_fft_spd_preconditioner` + 1–2 步稀疏 PCG）。

### 3.5 `Full-GBMA` V1 $\to$ V2 端到端对标演进表（15 GHz 双反 vs GRASP SE 24.0）

| 算法版本 | 总耗时（Stage 1/2/3） | 较 GRASP 提速 | Stage 1 LSQ | CO 峰偏 | CO `[-2°, 2°]` (max / 复RMS) | CO `[-5°, 5°]` (max / 复RMS) | $\phi=45^\circ$ CX (峰偏 / 复RMS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原版 `Full-GBMA` (`CP97-NF`) | `2.78 s` | `3.3×` | `6.65e-3` | `+0.0230 dB` | `-51.06 / -61.96 dB` | `-51.06 / -65.92 dB` | `+2.989 dB / -23.70 dB` |
| `Full-GBMA` V1 (`Zero-Pole HP-HO-NF`) | `2.32 s` (`220/1750/345 ms`) | `4.0×` | `6.08e-3` | `-0.0005 dB` | `-69.15 / -78.52 dB` | `-69.15 / -82.45 dB` | `-0.109 dB / -41.94 dB` |
| **`Full-GBMA` V2（三向同步升级）** | **`1.33–1.51 s` (`220/720/410 ms`)** | **`6.1–6.9×`** | **`3.04e-5`** *(200×↓)* | **`-0.0011 dB`** | **`-78.02 / -86.54 dB`** | **`-78.02 / -90.39 dB`** | **`+0.025 dB / -54.83 dB`** |
| 6 邻域修正净收益对比（开 vs 关） | `+65 ms` | — | — | — | CO `-78.02 → -78.83` / `-90.49 dB` | — | CX45 `-54.00 → -54.83 dB` |

---

## 4. 零经验常数闭式物理空间带宽与大扫角跨栅瓣零混叠理论

### 4.1 为何“内区宽波束 + 边缘窄波束环”在 `[-5°, 5°]` 上被证伪

针对“能否在主面内区放 $w = 12\lambda$ 宽波束（压至 $M \sim 2,000$ 束）、仅在口径边缘补窄波束环”的设想，对主面纯内区 $x, y \in [-4, 4]\text{ m}$（严格排除主面物理边缘）上的副面照射场做 Hann 窗 2D-FFT 频谱分析，实测显示：
- 即使完全远离主面边缘，直径 $43.2\lambda$ 的副面产生的菲涅耳绕射波纹在主面内区仍携带有 **`-34.7 dB`（在 $4.0^\circ$）** 与 **`-43.2 dB`（在 $5.0^\circ$）** 的空间频谱分量，随后在 **`6.0^\circ` 处断崖跌落至 `-88.1 dB`**！
- 因此，若主面内区晶格截止角低于该真实物理带宽，即使完全不存在均匀晶格栅瓣，也会因内区基底本身欠采样而直接抹掉主面内区副面绕射波纹；反之，**一旦主面晶格满足副面真实空间带宽，即使远场观测角 $\theta_{\text{obs}}$ 远大于主面晶格奈奎斯特角（甚至直接扫过第一周期栅瓣！），也不会产生栅瓣误差！**

### 4.2 零经验常数闭式推导（[dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py)）

彻底去除任何拍脑袋经验系数（如旧实验中的 `+ 0.85 λ / D_sub`），给出两条纯几何与傅里叶分析闭式定理：

1. **精确弯曲主面几何空间带宽上限 $\theta_{\text{geo,max}}$**（`subreflector_geometric_bandwidth_deg`）：
   副面任意点 $\mathbf{r}'$ 发出的球面波在剥离虚焦点 $\mathbf{W} = (0,0,F)$ 球面相位后，在弯曲主面 $z = z(x, y)$ 上的残余相位为 $\Phi(\mathbf{r};\mathbf{r}') = -k(|\mathbf{r}-\mathbf{r}'| - |\mathbf{r}-\mathbf{W}|)$。沿主面切向投影到口径 $(x,y)$ 平面的精确局部空间频率为：
   $$\frac{\mathbf{k}_\perp(\mathbf{r};\mathbf{r}')}{k} = \bigl(\hat{\mathbf{u}}'_{xy} - \hat{\mathbf{u}}_{W,xy}\bigr) + \bigl(\hat{u}'_z - \hat{u}_{W,z}\bigr)\nabla_{xy} z(x, y)$$
   沿主面子午线 $r \in [0, a_{\text{main}}]$ 对副面极值点（边缘 $\pm R_{\text{sub}}$ 与顶点）求最大模长 $\sin\theta_{\text{geo,max}} = \max |\mathbf{k}_\perp|/k$。在 15 GHz 卡塞格伦双反中，由于弯曲面倾角项 $\nabla_{xy} z$ 的切向投影放大，最大值不在顶点（`4.430°`），而精确出现在 $r = 2.70\text{ m}$ 处，得 **`θ_geo,max = 5.312°`**。

2. **泊松求和寄生混叠闭式上限 $\theta_{\text{nyq,req}}$**（`subreflector_spatial_bandwidth_deg`）：
   在间距为 $dx = \lambda/(2\sin\theta_{\text{nyq}})$、重叠比 $\alpha = dx / w$ 的均匀六边形晶格上，最短倒格矢 $|\mathbf{G}_1| = 4\pi/(\sqrt{3}\,dx)$。按泊松求和，在物理带宽边缘 $K_A = k\sin\theta_{\text{geo,max}}$ 处，相邻倒格矢高斯谱混叠引发的寄生边带幅值比满足：
   $$\varepsilon_{\text{edge}} = \exp\!\left[-\frac{4\pi^2}{3\alpha^2}\left(1 - \sqrt{3}\,\frac{dx}{\lambda}\sin\theta_{\text{geo,max}}\right)\right] \le \varepsilon_{\text{tol}}$$
   反解 $dx/\lambda$ 上限并代入 $dx = \lambda/(2\sin\theta_{\text{nyq}})$，得**零经验常数 1D 采样截止角**：
   $$\sin\theta_{\text{nyq,req}} = \frac{\sqrt{3}}{2}\cdot\frac{\sin\theta_{\text{geo,max}}}{1 - \dfrac{3\alpha^2}{4\pi^2}\ln(1/\varepsilon_{\text{tol}})}$$

### 4.3 四类带宽/角度层级关系与 $0^\circ\text{–}20^\circ$ 跨栅瓣零混叠实测

在 15 GHz 双反、大扫角自动切换重叠比 $\alpha = 0.80$ 与 $\varepsilon_{\text{tol}} = -35\text{ dB}$ 时，四类物理角严格满足如下层级关系：

| 物理角名称 | 符号 / 来源 | 15 GHz 双反数值 | 物理含义 |
| :--- | :---: | :---: | :--- |
| **物理几何上限带宽** | $\theta_{\text{geo,max}}$ | **`5.312°`**（在 $r=2.70\text{ m}$） | 副面边缘绕射波在弯曲主面 $(x,y)$ 上的真实空间频率硬截止 |
| **1D 采样截止角（封顶值）** | $\theta_{\text{nyq,req}}$ | **`5.722°`** | `run_dual_reflector.py` 主面晶格间距封顶依据；`M_main` 封顶 **`9,961` 束** |
| **2D 六边形真实 Nyquist 半宽** | $\arcsin\!\bigl(\frac{2}{\sqrt{3}}\sin\theta_{\text{nyq,req}}\bigr)$ | **`6.611°`** | 六边形晶格布里渊区半宽，宽于 $\theta_{\text{geo,max}}$ 达 $1.30^\circ$ 保护带 |
| **第一周期栅瓣位置** | $\arcsin\!\bigl(\frac{4}{\sqrt{3}}\sin\theta_{\text{nyq,req}}\bigr)$ | **`13.313°`** | 栅瓣本底被单束高斯谱 $\exp(-4\pi^2/(3\alpha^2))$ 压制 **`-178.6 dB`** |
| **远场观测角** | $\theta_{\text{obs}}$ | **任意大扫角（实测至 `20°`）** | 彻底与晶格间距解耦：`th_nyq_auto = min(max(2.0, 1.10*θ_scan), θ_nyq,req)` |

**$0^\circ\text{–}20^\circ$ 跨越第一栅瓣（$12.79^\circ\text{–}13.31^\circ$）端到端实测（对标精确主面 PO）**：
- 若按传统 $\theta_{\text{nyq}} = 1.1\theta_{\text{obs}} = 22^\circ$ 布束，主面需 **`~140,000` 束**；采用本闭式封顶理论仅需 **`M = 9,223–9,961` 束（压缩 15×）**；
- 跨越栅瓣波段 **`[10°, 15°]`**：相对主瓣峰值误差 **`-132.8 dB（最大）/ -139.0 dB（RMS）`**，波段内相对误差 **`-51.8 / -58.0 dB`**；
- 远旁瓣波段 **`[15°, 20°]`**：相对主瓣峰值误差 **`-137.7 dB（最大）/ -142.9 dB（RMS）`**，波段内相对误差 **`-51.1 / -56.4 dB`**（零栅瓣鼓包）。

---

## 5. 核心物理澄清与工程路线定位

1. **偏馈/赋形双反中 FPO 环 FFT 与 GBMA 2D-FFT 的适用边界**：
   - **同心环 FFT 近场 FPO**：仅要求目标口径边界为圆形切割，因此正馈圆抛物面、**偏馈圆形切割反射面**以及**圆形切割 Zernike 赋形面**均可原样享用径向 Chebyshev + 环向 1D-FFT 加速（`prepare_fpo_near_field_polar` 已通过 8 边缘采样点自动兼容偏馈相位带宽）。
   - **抛物面等圆投影不变量与 GBMA 副面展开的物理解耦**：
     - 焦点出射的圆形高斯波束射向轴对称抛物面时，表面沿径向拉伸 $1/\cos\theta_i$，投影回口径平面乘 $\cos\beta$；因抛物面反射角恒满足 $\theta_i \equiv \beta$，两因子严格抵消（$a_{\text{ap}} = w\cos\beta/\cos\theta_i \equiv w$），使得任意半径处口径投影均为严格等大正圆——这是**轴对称抛物面主面直接用 2D-FFT** 的几何前提；
     - 但对于**副面散射场的自由空间高斯波束展开**，它本质上与下游主面形状无关！当下游是**偏馈或强赋形主面**时，利用 [virtual_aux.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/virtual_aux.py) 中的**虚拟等圆参考球面 / 辅助面 2D-FFT 展开 + 解析射线推进**，即可彻底解耦展开面与真实反射面，使 0-CG 2D-FFT 展开在任意偏馈/强赋形多反上同样可用，且**在主面赋形迭代优化循环中，副面展开与辅助面波束群完全无需重算**。
2. **SBR、Dual-FPO 与 Full-GBMA 的工程定位互补**：
   - **SBR（GO-PO）**之所以仍见于双反优化论文，主要用于极大 $D_{\text{sub}}/\lambda$（深边缘锥削、波纹可忽略）、多反弹/馈源支架遮挡 CAD 场景，或作为 **Space Mapping / 多保真度优化**的粗代理模型；但对中等电尺寸副面（如 $43.2\lambda$），SBR 无法计入副面边缘绕射波纹；
   - **`Dual-FPO`（自动收敛）**：作为本工程最高精度的物理光学真值参考（`-85 ~ -118 dB` vs GRASP，`3.4–4.5 s`）；
   - **`Full-GBMA` V2**：填补 SBR 速度与 PO 绕射精度之间的黄金空白——`1.33 s`（比 GRASP SE 快 **6.9×**）、同时给出 `-78 / -90 dB` CO 与 `-55 dB` CX45，并具备跨大扫角 `15×` 束数压缩与赋形复用潜力。

---

## 6. 关键负向实验与避坑记录汇总

为避免后续迭代重踩深坑，将本阶段经严格消融证伪的 6 条经验固化如下：

1. **PO 自动收敛禁止先收敛 `po1` 后收敛 `po2`**：未收敛的 `po2` 会随 $r_q$ 变动产生 `-30..-50 dB` 方位混叠噪声，导致 `po1` 误判死飙至 `400`；必须**先锁 `po1` 收敛 `po2`**，再独立收敛 `po1`。
2. **近场 GBMA 严禁在边缘鞍点求解前按 `re_fs` 预剪枝绕射对**：阴影区光环波束虽镜面衰减 `re_fs < -45`，但其物理边缘绕射点仍可贡献 `-35.7 dB`（`re_fse ≈ -3`）；必须求完边缘鞍点再依 `re_fse` 剪枝。
3. **主面 0-CG 2D-FFT 后严禁使用任意有限半径截断的 1 步曲面残差修正**：若直接截断完整 $A_{\text{3D}}$（`r = 2.2w..3.3w`）作差，圆截断伪影会把 CO 从 `-78 dB` 恶化至 `-39.6 ~ -71.3 dB`；即便改用 6 最近邻差核 $-(A_{\text{3D}} - A_{\text{2D}})\mathbf{c}^{(0)}$，剥离 Stage 1 底噪的精确控制变量消融仍证实其存在约 `-60 dB` 的二环截断偏置，使 $F/D = 0.60$ 的纯 0-CG 2D-FFT 拟合精度从 **`-64.69 dB` 倒退至 `-59.51 dB`**。因此默认关闭 `fft_defect_corr=False`（常规 $F/D \ge 0.45$ 直接用 `8–18 ms` 纯 0-CG 2D-FFT；仅极深 $F/D \le 0.35$ 建议走完整 SPD 谱预处理 PCG）。
4. **零阶 `CP97-NF`（`higher_order=False`）不可解耦 `test_margin = 1.02`**：放开外光环约束会放大零阶 `CP97-NF` 的四阶曲率误差，使 `[3°, 5°]` 远旁瓣由 `-99.1 dB` 退化至 `-92.5 dB`；仅在 `higher_order=True` 时默认启用 `test_margin=1.02 + 贴边环`。
5. **内区宽波束（$w=12\lambda, M\sim 2,000$）+ 边缘窄环在 `[-5°, 5°]` 不可行**：纯内区 `[-4, 4] m` 仍存在 `-34.7 dB`（$4^\circ$）与 `-43.2 dB`（$5^\circ$）副面菲涅耳绕射频谱，物理下限已由 $\theta_{\text{geo,max}} = 5.312^\circ$ 锁定；束数红利真正出现在大扫角 $\theta_{\text{obs}} > \theta_{\text{nyq,req}}$（如 `10°–20°+` 压缩 `15×`）。
6. **避免经验带宽补丁 `+ 0.85 λ / D_sub`**：该系数本质上只是对顶点 vs 弯曲面 $r=2.70\text{ m}$ 投影增量的拟合，已彻底替换为无经验常数的弯曲面梯度 $\theta_{\text{geo,max}}$ + 泊松求和公式 $\theta_{\text{nyq,req}}$。

---

## 7. 变更文件清单、自动化测试与下一阶段计划

### 7.1 本阶段核心新增与修改文件
- **新增模块与测试**：
  - [src/pogbma/solvers/po/auto_converge.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/po/auto_converge.py) — GRASP §4.2.1.3.2 风格通用解耦 PO 网格自动收敛引擎；
  - [tests/test_po_auto_converge.py](file:///d:/pythonprjts/pogbma-geminni/tests/test_po_auto_converge.py) — 双反与偏馈/强赋形/离焦单反 PO 自动收敛单元测试（3 项）。
- **核心升级模块**：
  - [src/pogbma/mesh/quadrature.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/mesh/quadrature.py) — GRASP 对齐极坐标面积求积网格；
  - [src/pogbma/solvers/po/fpo_nearfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/po/fpo_nearfield.py) — 同心环 FFT / 闭式 Dirichlet 核与可复用 `prepare/eval_fpo_near_field_polar` 缓存；
  - [src/pogbma/solvers/gbma/nearfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/nearfield.py) — 指数死区 `-28`、`-80 dB` 高阶幅值门控与 `1e-9` 鞍点容差；
  - [src/pogbma/solvers/gbma/vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py) — 6 邻域精确差分核 1 步曲面缺陷修正 `apply_hex_fft_curved_defect_correction`；
  - [src/pogbma/solvers/gbma/dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py) — Stage 1 光环/测试域解耦 + 贴边环 + 切向 `J` 匹配、自适应方位 FFT `k_phi=8→16`、零经验常数闭式带宽函数 `subreflector_geometric_bandwidth_deg` / `subreflector_spatial_bandwidth_deg`；
  - [src/pogbma/solvers/gbma/virtual_aux.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/virtual_aux.py) — 同步接入自适应方位 FFT；
  - [scripts/run_dual_reflector.py](file:///d:/pythonprjts/pogbma-geminni/scripts/run_dual_reflector.py) — 全链路集成 PO 自动收敛与 `Full-GBMA` V2 默认最优配置；
  - [tests/test_higher_order_gbma.py](file:///d:/pythonprjts/pogbma-geminni/tests/test_higher_order_gbma.py) — 新增 `test_adaptive_kphi_upgrades_on_asymmetric_feed` 与 `test_wide_angle_grating_lobe_free_subreflector_bandwidth`。

### 7.2 自动化回归测试状态
运行 `python -m unittest discover -s tests -v`：**34/34 项全部通过（`51.222 s`, `OK`）**，覆盖坐标/曲率、馈源展开、单/双反 PO/FPO/PTD、PO 自动收敛、双极化矢量展开、`HO-CP97`、`Zero-Pole HP-HO-NF`、自适应方位 FFT 与跨栅瓣大扫角零混叠全部核心链路。

### 7.3 下一阶段演进方向
1. **统一 `VirtualAuxHexFFTExpansion` 进主双反/赋形工作流**：支持在主面 Zernike 赋形优化迭代中零重展开复用副面散射波束群，评估闭环优化单步耗时与精度；
2. **推广至偏馈卡塞格伦 / 格里高利双反与三反级联**：验证 `auto_converge` + 自适应 `k_phi=8→16` + 虚拟辅助面 2D-FFT 在强非对称偏馈多反射面及更高频毫米波（W / D 波段）下的对标表现。
