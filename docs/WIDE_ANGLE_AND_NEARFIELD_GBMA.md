# 宽角 / 远旁瓣精度优化与近场 GBMA 性能细节升级说明

本文档记录 `pogbma-geminni` 在完成双极化矢量展开后，针对**毫米波宽角远旁瓣精度（$[-5^\circ, 5^\circ]$ 对标 GRASP SE 24.0）**与**近/远场 GBMA 计算加速及内存安全**开展的根因定位、算法升级与实测验证。

---

## 1. 宽角远旁瓣误差根因与四项精度升级

在 15 GHz 卡塞格伦双反射面（$D = 10\text{ m} = 500\lambda, F/D = 0.6, e = 1.5, D_{\text{sub}} = 43.2\lambda$）对标 TICRA GRASP SE 24.0（`data/grasp_ref/dual_grasp1.cut`，$\theta \in [-5^\circ, 5^\circ]$）时，原配置在 $[3^\circ, 5^\circ]$ 远旁瓣波段存在显著偏差（$\theta = -4.9^\circ$ 处 $|E|$ 为 `0.440` vs GRASP `0.785`，波段最大误差 `-10.77 dB`、RMS `-19.38 dB`）。通过分阶段控制变量排查，定位到四个独立根因并逐一解决：

1. **级间极坐标插值径向欠采样（贡献 +7.1 dB 改善）**
   - 原先硬编码 `interp_k_rho = 56` 低于副面边缘绕射波在主面 $[0, a_{\text{main}}]$ 上形成的 Chebyshev 奈奎斯特下限（$\frac{1}{2} k a_{\text{main}} \sin\theta_{\text{bw}} \approx 75$），导致副面边缘绕射波纹混叠。
   - 升级为 `interp_k_rho <= 0` 自动带宽公式（`src/pogbma/solvers/gbma/dual_stage.py`）：
     $$\sin\theta_{\text{bw}} = \max\!\left(\frac{R_{\text{sub}}}{d_{\text{sub}\to\text{main}}},\ \sin\theta_{\text{Nyq}}\right), \qquad K_{\rho,\text{auto}} = \max\!\left(48,\ \left\lceil 1.35 \cdot \frac{1}{2} k a_{\text{main}} \sin\theta_{\text{bw}} \right\rceil + 16\right)$$
     在 15 GHz 双反场景自动选取 `118 × 16`，完全消除径向混叠。
2. **抛物面边缘投影拉伸失真与均匀口径六边形晶格 + `0.5w` 边缘环带（贡献 +17 dB 远旁瓣改善）**
   - 原先按等角步长 $\Delta\theta = \Delta x / F$ 布束，在抛物面边缘（$\theta_m = 45.24^\circ$）口径间距被拉伸 $\sec^2(\theta_m/2) = 1.173\times$，使边缘局部奈奎斯特角跌至 $4.47^\circ < 4.9^\circ$。
   - 利用抛物面精确几何恒等式（焦点出射圆波束在表面沿径向伸长 $1/\cos(\theta/2)$、投影回口径面再乘 $\cos(\theta/2)$，两者严格抵消，因此口径投影恒为半径 $w_{\text{spot}}$ 的正圆），在 `local_sparse` 模式下改为**直接在口径平面 $(x, y)$ 布置均匀六边形晶格**并增加 `rim_halo = 0.5 * w_spot` 跨边环带 + 口径贴边测试环。不仅**减少约 20% 所需波束数**，还将拟合残差降至 `1.00e-3`，由 Chou-Pathak 解析边缘绕射在 $\rho = a$ 处精确截断。
3. **副面曲率自适应最优光斑半径（副面近场 RMS 提升 +9.1 dB）**
   - 在凸双曲面副面上，局部二次近似的四阶曲率误差 $\propto k w^4 / R_{\text{sub}}^3$ 与窄光斑旁轴衍射误差 $\propto (\lambda / w)^4$ 存在解析平衡点：
     $$\frac{w_{\text{opt}}}{\lambda} = \operatorname{clip}\!\left(0.65\left(\frac{R_{\text{sub}}}{\lambda}\right)^{3/8},\ 2.8,\ 5.0\right), \qquad R_{\text{sub}} = \frac{b_h^2}{a_h}$$
   - `SubreflectorGBMA(w_spot_lam=0.0)` 自动为 $R_{\text{sub}} = 62.5\lambda$ 的副面选定 $w = 3.06\lambda$（61.3 mm），使副面到主面近场 RMS 误差由 `-36.8 dB` 降至 `-45.9 dB`，双反主瓣峰偏由 `+0.05 dB` 压至 `+0.027 dB`。
4. **直接分块 CSC 组装 + 混合精度无矩阵 CG + 单束径向相位剥离近场加速**
   - 在 `src/pogbma/solvers/gbma/vector_expand.py` 与 `dual_stage.py` 中，利用 `cKDTree.query_ball_point` 天然按波束列分组的特性，按极化分块 `[c_x; c_y]` 直接分块写入 `csc_matrix`（零 COO 拷贝与排序峰值内存），并通过零拷贝转置视图运行 $2\times 2$ 块 Jacobi 预处理无矩阵 CG；当 `cg_rtol >= 5e-5`（默认 `8e-5`）时自动采用 `complex64` SpMV + `complex128` 外层 CG，配合截断半径 `3.3w`，主面展开 CG 由 254 步（`17.5 s`）降至 45 步（`~1.7 s`），彻底消除大口径 OOM。
   - 在 `SubreflectorGBMA.scattered_near_field_polar` 中引入**单束径向相位剥离近场 FPO-GBMA**：利用单束副面波束光斑仅 $3.06\lambda$（总副面口径的 $1/14$）的特性，仅在 `23 × 16` 个径向粗节点求值 Chou-Pathak 边缘绕射，再经 BLAS 重心插值叠加各自精确球面相位重建到 `118 × 16` 主面极网格（相对直算误差 `-66.9 dB`，提速 **3.8×**）。

---

## 2. 近/远场 GBMA 性能与精度细节升级

针对 `src/pogbma/solvers/gbma/nearfield.py` 与 `src/pogbma/solvers/gbma/farfield.py` 的共享边缘鞍点与矢量场求值核心，实施了五项底层优化：

1. **二维逐对 `(m, k)` 内区边缘剪枝（远/近场共享）**：将原先按整行 `max_k` 判断改为 `(m, k)` 逐对判断，使宽角扫描下不再退化为 0% 剪枝；默认 `edge_sigma = 4.5`（实测与未剪枝误差 `< -200 dB`）。
2. **缓存 `(D, dD)` 活动掩码阻尼复牛顿迭代（`_solve_edge_saddle_active`）**：每轮仅对未收敛对（$|D| \ge 10^{-12}$）继续迭代，且将已接受试验步的 `(Dt, dDt)` 直接复用到下一轮，减少约 50% 复三角函数求值开销，与全量牛顿保持同等收敛精度。
3. **指数衰减死对剔除 + BAC-CAB 向量化 + BLAS 批矩阵乘**：跳过 $-k\,\mathrm{Im}(\tilde{f}_s) < -45$ 与 $-k\,\mathrm{Im}(\tilde{f}_{se}) < -45$（幅值 $< 3\times 10^{-20}$）的无贡献反射/绕射矢量场求值；利用 $\hat{R}\times(\hat{R}\times\mathbf{J}) = (\hat{R}\cdot\mathbf{J})\hat{R} - \mathbf{J}$ 消除双重 `np.cross`；用 `np.matmul` 替代高开销复杂 `einsum`。
4. **二维近场 FPO-GBMA 可分离 BLAS 重建 + 自适应 Chebyshev 节点**：彻底消除原 4D `einsum("mij,ix,jy,mxyc->ijc")` 的组合爆炸（12 GHz $61\times 61$ 平面重建耗时由 `59.1 s` 降至 `1.40 s`，**提速 42×**），并支持 `n_cheb_nodes <= 0` / `nx_cheb <= 0` 按单束光斑空间带宽自动定节点及分块求值（远场 `compute_fpo_gbma_far_field` 与近场 FPO `fpo_nearfield.py` 同步加入分块内存保护）。
5. **完整近场 $1/(jkR)$ 核选项（`include_nf_term=True`）**：补齐 GRASP §4.2.1.2 近距 $1/(jkR)$ 与 $1/(jkR)^2$ 项，适用于紧凑毫米波准光近距镜分析。

---

## 3. 实测基准汇总

### 3.1 15 GHz 卡塞格伦双反射面 $[-5^\circ, 5^\circ]$ 对标 GRASP SE 24.0（`dual_grasp1.cut`, $\phi=0^\circ$）

| 配置 | 主面波束数 $M$ | 极插值（副面粗点） | 全链路耗时 | 主瓣峰偏 (dB) | $[0^\circ, 2^\circ]$ 最大 / RMS | $[3^\circ, 5^\circ]$ 相对峰值最大 / RMS | $[3^\circ, 5^\circ]$ 波段内最大 / RMS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 升级前默认（等角网格） | 8569 | `56 × 16` | — | `+0.030` | `-47.8 / -58.8 dB` | `-70.5 / -79.1 dB` | `-10.77 / -19.38 dB` |
| 仅宽角精度升级（`rtol=1e-6`） | 8533 | `118 × 16`（直算） | `26.74 s` | `+0.027` | `-49.95 / -60.98 dB` | `-94.51 / -101.35 dB` | `-34.78 / -41.62 dB` |
| **宽角精度 + Stage 2 全面提速** | **8533** | **`118 × 16`（`23 × 16`）** | **`7.07 s`** | **`+0.027`** | **`-50.07 / -61.10 dB`** | **`-93.90 / -100.12 dB`** | **`-34.17 / -40.40 dB`** |

> Stage 2 提速后，主面展开耗时由 `24.48 s` 降至 **`4.85 s`**（**5.0× 提速**），双级全 GBMA 全链路仅 **`7.07 s`**（较 Dual-FPO `27.39 s` 快 **3.9×**），同时保持 $[-5^\circ, 5^\circ]$ 全区复场 RMS **`-65.06 dB`**。

### 3.2 50 GHz 单反射面宽角 $[0^\circ, 45^\circ]$ 对标 GRASP（`grasp.cut`, $M = 301, N_\theta = 3601$）

| 算法 | 耗时 | 相对直算 GBMA 误差 | 相对 GRASP $[0^\circ, 45^\circ]$ 峰偏 / 最大 / RMS |
| :--- | :---: | :---: | :---: |
| Direct GBMA（未剪枝） | `10.23 s` | 基准 | `+0.0021 dB / -67.54 dB / -88.43 dB` |
| Direct GBMA（2D 逐对剪枝） | `8.90 s`（活动对 83.0%） | **`-227.0 dB`** | 同上 |
| **FPO-GBMA（自动 $K=145/3601$）** | **`1.25 s`** | **`-115.0 dB`** | **`+0.0021 dB / -67.54 dB / -88.43 dB`** |

### 3.3 近场 1D 切面（$N = 201$）与 2D 平面（$61\times 61 = 3721$ 点，$z = 1.5\text{ m}$）性能与精度对比

| 频段与任务 | 近场 PO | 近场 FPO | 近场 GBMA（升级前 $\to$ 升级后） | 近场 FPO-GBMA（自动节点） | 相对 PO / FPO 最大误差 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **12 GHz 1D 切面** ($M=73$) | `3692.5 ms` | `114.3 ms` ($K=20$) | `95.9 ms` | **`19.2 ms`** ($K=33$, 相对 GBMA `-88.1 dB`) | `-28.2 dB` |
| **12 GHz 2D 平面** ($61\times 61$) | — | `2823.8 ms` ($23^2$) | — | **`1402.0 ms`** ($39^2$，较 4D `einsum` `59.1 s` 提速 **42×**) | `-28.2 dB` |
| **50 GHz 1D 切面** ($M=301$) | `362.9 s` | `2687.0 ms` ($K=58$) | `1634.5 ms` $\to$ **`360.6 ms`** (**4.5×**) | **`139.4 ms`** ($K=57$, 相对 GBMA `-64.6 dB`, 较 FPO **19.3×**) | **`-40.2 dB`** |
| **50 GHz 2D 平面** ($61\times 61$) | — | `234.9 s` ($61^2$) | — | **`10.86 s`** ($61^2$, 较 2D FPO **21.6×**) | **`-40.7 dB`** |
| **12 GHz 紧凑近距** ($z=0.8\text{ m}$) | 基准 | — | 标准核 `-28.36 dB` $\to$ `include_nf_term=True` **`-29.04 dB`** | — | $E/H$ 均提升 `+0.67 dB` |

---

## 4. 双反直接波束追踪（3D 像散 ABCD 曲率映射，零级间重展开）

在 [abcd_dual.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/abcd_dual.py) 中实现了基于一般 3D 像散高斯波束复曲率矩阵的直接追踪引擎（`DirectABCDDualGBMA`），并同步将 `GaussianBeam`、`ChouPathakSingle`、`BatchChouPathakSolver` 与 `BatchChouPathakNearFieldSolver` 全面升级支持任意对称 $2\times 2$ 复曲率矩阵 $\mathbf{Q}_0$、Faddeeva `wofz` 无溢出过渡函数以及轴向环形焦散 16 点精确周期梯形积分保护：

1. **广义 3D Deschamps 复曲率反射公式**：
   $$\mathbf{Q}^r(0) = \mathbf{T}_r^{-T}\!\left(\mathbf{T}_i^T \mathbf{Q}^i(0) \mathbf{T}_i + 2\cos\theta_i\,\mathbf{K}_s\right)\mathbf{T}_r^{-1}$$
   配以 PEC 磁场反射 $\mathbf{H}^r = \mathbf{H}^i - 2(\hat{n}\cdot\mathbf{H}^i)\hat{n}$ 与自由空间焦散连续 Gouy 相位传播 $A(s) = \frac{\sqrt{\lambda_1}}{\sqrt{\lambda_1+s}}\frac{\sqrt{\lambda_2}}{\sqrt{\lambda_2+s}}e^{-jks}$（$\mathrm{Im}\,\lambda_j > 0$）。
2. **副面物理口径截断（`sub_truncation='hard'`）的菲涅耳滚降效应**：
   仅追踪落点在副面物理口径内的有限光斑高斯波束（$M = 235$），边缘波束向主面传播时自动发生菲涅耳绕射滚降，无需级间近场与稀疏重展开即消除了 SBR 硬截断引起的 $+0.24\text{ dB}$ 主瓣增益过冲。
3. **15 GHz 卡塞格伦（$500\lambda$）四档方法实测对比**（对标 GRASP SE 24.0 `dual_grasp1.cut`，$\phi=0^\circ$）：

| 方法 | 波束 / 网格规模 | 全链路耗时 | 主瓣峰偏 | $[-2^\circ, 2^\circ]$ 最大 / RMS | $[-5^\circ, 5^\circ]$ 最大 / 复场 RMS | 全 35 旁瓣误差 / $[3^\circ,5^\circ]$ | 适用定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Dual-FPO** | $6448 \to 44944$ 面元 | `27.39 s` | `+0.0000 dB` | `-111.7 / -122.4 dB` | `-104.7 / -118.3 dB` | `≤ 0.02 dB` / `-104.7 dB` | 精确数值基准 |
| **Full-GBMA (`hex_fft`, 默认)** | $269 \to 9121$ 束（0 CG） | **`3.90 s`** *(Stage 2 `~1.8 s`, 主面远场 `0.53 s` 热 / `0.82 s` 冷)* | **`+0.0230 dB`** | **`-51.06 / -62.24 dB`** | **`-51.06 / -65.92 dB`** | **`≤ 0.27 dB`** / **`-98.7 dB`** | 宽角全旁瓣、超低 CX（$\phi=0^\circ$ `-254.7 dBi`）与赋形冻结展开 |
| **Full-GBMA (`local_sparse`)** | $269 \to 8533$ 束（SPD FFT 预处理 CG 15 步） | `~6.0 s` | `+0.0268 dB` | `-50.07 / -61.35 dB` | `-50.07 / -65.06 dB` | `≤ 0.26 dB` / `-95.1 dB` | 一般非抛物面/赋形面高精度展开（支持 `match_mode='J'`） |
| **ABCD-GBMA（零重展开）** | `235` 束直接追踪 | **`1.49 s`** | `+0.0135 dB` | `-46.57 / -53.21 dB` | `-46.57 / -54.01 dB` | `1–5 dB`（近/远旁瓣偏低） | 仅适主瓣初评与低溢漏（$<-20\text{ dB}$）准光 BWG 中继镜 |
| **SBR (GO-PO)** | GO + 主面 FPO | `0.21 s` | `+0.2413 dB` | `-31.00 / -45.36 dB` | `-31.00 / -49.30 dB` | `2–4.5 dB`（缺副面绕射波纹） | 粗估（零绕射物理上限） |

> **旁瓣精度诚实说明**：在 `-12 dB` 强边缘照射、$43.2\lambda$ 小副面卡塞格伦上，`ABCD-GBMA` 相对主瓣峰值 `-46.57 dB` 对应绝对误差约 `+16.2 dBi`，导致实际旁瓣（SL1–SL35）相对 GRASP 偏低 `1–5 dB`（根因：缺少副面绕射菲涅耳波纹 + `trunc='hard'` 边缘过滚降 + 宽束 $w_2 \approx 0.95\text{ m}$ 引起的近轴与 Chou-Pathak 局部二次面误差）。因此**对旁瓣有精度要求的强照射多反射面必须采用 `Full-GBMA`（`hex_fft` / `local_sparse`）**。

---

## 5. 斜六边形 2D-FFT 0-CG 无矩阵展开与 SPD 谱预处理

在 [vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py) 与 [dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py) 中正式合入了两项加速机制：

1. **`main_mode="hex_fft"`（0-CG 零稀疏矩阵 2D-FFT 去卷积，现为默认模式）**：
   - 利用抛物面焦点照射的精确口径等圆恒等式（$\theta_i \equiv \beta \Rightarrow w_{\rho,\text{proj}} = w\cos\beta/\cos\theta_i \equiv w$），在斜六边形整数晶格 $\mathbf{x}_{p,q} = (p + \frac{1}{2}q)\Delta x\,\hat{\mathbf{x}} + \frac{\sqrt{3}}{2}q\Delta x\,\hat{\mathbf{y}}$ 上剥离球面相位 $e^{-jk d_m}$ 并施加余弦光滑外扩窗，经单次 `140×140` 2D-FFT 频域正则化去卷积即可在 **`~10 ms`** 内求得全部双极化基模系数（免去 `25,343` 测试点插值、`692` 万非零元稀疏矩阵组装与 CG 迭代）。
   - 15 GHz 双反实测：Stage 2 总耗时由 `24.48 s → 4.85 s →` **`1.80 s`**（纯展开计算提速 **43×–450×**），全链路仅 **`5.03 s`**；因对称晶格 FFT 严格保持镜像对称性，$\phi=0^\circ$ 数值交叉极化噪底从 `-71.7 dBi` 降至 **`-254.8 dBi`**，且 $[-5^\circ, 5^\circ]$ 复场 RMS 反超至 **`-65.92 dB`**、$[3^\circ, 5^\circ]$ 远旁瓣优于 **`-98.7 dB`**。
2. **`cg_precond="hex_fft"`（严格 SPD 对角归一化斜六边形 FFT 谱预处理器）**：
   - 面向一般非抛物面/赋形面（$\cos\beta/\cos\theta_i \ne 1$）仍走 `local_sparse` 稀疏最小二乘的场景，算子 $M_{\text{FFT}} = D S^{-1} R^T \mathcal{F}^{-1} \mathrm{diag}(1/\hat{K}_G) \mathcal{F} R S^{-1} D^H$ 经单元测试验证满足严格 Hermitian 对称正定（对称误差 $< 10^{-13}$），可将稀疏 CG 迭代步数从 `45` 步压至 `15` 步（配 FFT 热启动可压至 `8–9` 步）。
3. **测试验证**：`python -m unittest discover -s tests -v` 共 **19/19 项全部通过**（含 `test_hex_fft_zero_cg_and_spd_precond_vs_grasp` 与 `test_virtual_aux_hex_fft_and_shaped_ray_shift_vs_po`，并同步将 [farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py) 中 `compute_fpo_gbma_far_field` 默认 `n_cheb_nodes` 改为 `0` 自适应模式，防止宽光斑默认调用出现插值混叠）。

---

## 6. 虚拟等圆辅助面 0-CG 2D-FFT 展开 + 解析射线推进（任意光滑/赋形反射面零重展开）

为了将来波展开与下游物理反射面几何彻底解耦，新增了：
- [surface.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/core/surface.py)：`ReflectorSurface.hit_rays_batch`（全向量化牛顿求交，支持正负双向推进）、`ReflectorSurface.local_models_batch`（闭式向量化 2×2 Weingarten 形状算子特征分解与 0/1 阶傅里叶边缘平面拟合），以及内置 14 项解析一/二阶偏导 Zernike 多项式与自定义扰动回调的 `ShapedParabolicReflector`；
- [farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py)：`BatchChouPathakSolver.from_general_surface_arrays`（向量化通用光滑曲面求解器，在抛物面上与专用解析版一致至 **`-282.14 dB`**）；
- [virtual_aux.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/virtual_aux.py)：`VirtualAuxHexFFTExpansion`（支持 `aux_type="paraboloid"` 球面来波与 `aux_type="plane"` 准直来波两类虚拟等圆辅助面）及 `propagate_to_surface(target_surface)` 解析射线推进（同步挂载至 `DualStageGBMAExpansion.propagate_to_surface`）。

### 实测验证结果

| 验证场景 | 虚拟面展开（一次性） | 射线推进 + 通用求解器构建 | 对标参考（精确 PO / GRASP） | 峰偏 (dB) | 最大幅差 / 复场 RMS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **15 GHz 双反未赋形基准面** | `paraboloid`, `M=9121`, `FFT=11.7 ms` | **`21.8 ms`**（零重展开） | GRASP `[-5°, 5°]` | **`+0.0230`** | **`-51.06 / -65.92 dB`** |
| **15 GHz 强 2D 非轴对称 Zernike 赋形双反** *(散焦+像散+球差+$+2.5\lambda$平移，主瓣展宽 -14 dB，max $\|\Delta s\|=3.21\lambda$)* | 复用上行冻结波束（**0 ms**） | **`37.7 ms`**（零重展开） | 精确两级数值 PO（$\phi=0^\circ / 90^\circ$，`[-5°, 5°]`） | **`+0.0231 / +0.0190`** | **`-47.93 / -57.27 dB`**（$\phi=0^\circ$）<br>**`-44.43 / -55.44 dB`**（$\phi=90^\circ$） |
| **30 GHz 准直波束 $\to$ 弯曲抛物面** ($D=1.2\text{ m}, F=4\text{ m}$) | `plane`, `M=745`, `FFT=9.7 ms` | **`3.0 ms`**（$\max|\Delta s|=30.8\text{ mm}$） | 精确 PO `[-10°, 10°]` | **`+0.0002`** | **`-78.37 / -77.96 dB`** |

---

## 7. 主面远场 FPO-GBMA 6.7× 提速（1D 零排序 CSC NUFFT + 内/外区双通道分流 + 4 系数傅里叶牛顿）

针对 `M = 9121` 束主面远场原耗时 `2.03 s` 的计算热点，在 [farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py) 中分两阶段完成无损加速：

1. **零排序 CSC 1D-NUFFT 相位合成**（`_reconstruct_fpo_gbma_1d_nufft` / `_reconstruct_farfield_subset`）：将轴向慢变相位 $e^{j k (z_m - z_{\text{mid}})\cos\theta_q}$ 吸收到粗节点包络，横向 1D 非均匀傅里叶求和经 Greengard-Lee 1D 高斯网格化（零排序 CSC 矩阵 + `1D FFT` + 8 点拉格朗日插值，空间过采样 `4.0×`）完成，相位合成阶段由 `888.5 ms` 压至 **`37.2 ms`（Ch1 `19.2 ms` + Ch2 `18.0 ms`，精度 `-113.0 dB`）**；小规模或强轴向带宽切面自动回退交换次序 BLAS `zgemm`。
2. **内/外区双通道 Chebyshev 分流**（`evaluate_interior_pr_subset` + `compute_fpo_gbma_far_field(..., split_interior_edge=True)`）：
   - **通道 1（纯内区波束，77.2%，`7,039 / 9,121` 束）**：仅算纯反射驻相包络 $\mathbf{P}_r$，按复高斯 Bernstein-Chebyshev 精确阶数（显式计入离焦/赋形波前啁啾因子 $g = |\operatorname{Re}(a)/\operatorname{Im}(a)|$，跨零扫描取奇数节点锁定 $\theta=0^\circ$ 主瓣轴向）在稀疏节点 `K_int = 11` 上求值（`106.1 ms`），并执行精确驻相点逃逸自检，任何越入边缘区的波束自动升格至通道 2。
   - **通道 2（边缘/光环/逃逸波束，22.8%，`2,082 / 9,121` 束）**：在满节点 `K_edge = 17` 上走零拷贝连续快路径计算完整 Chou-Pathak 反射 + `wofz` 过渡 + 边缘绕射（`177.7 ms`），两条通道各自经 1D-NUFFT 合成后叠加。
3. **4 系数三角傅里叶牛顿鞍点求解 + 缓存预计算**（`_edge_D_dD_H` / `_solve_edge_saddle_active(..., return_trig=True)` / `_init_fbar_cache`）：复牛顿环直接复用 Cardano 阶段已算出的 $(H_1, H_2, H_3, H_4)$ 以 4 项傅里叶式求 $(D, D')$ 并直接返回 $(\cos\phi_{1se}, \sin\phi_{1se}, g''_\phi)$，彻底消除环内 14 数组椭圆重算与环外重复三角求值；同时预缓存波束二次相位系数、$\mathbf{H}_t$ 与 $L+jb$ 并以分量级无 3D 临时数组实现 `_fbar_batch` / `_fbar_flat`。

> **综合效果（15 GHz 双反 `run_dual_reflector.py` 实测）**：
> - 主面远场（`M=9,121, N=501, [-5°, 5°]`）：`2,027 ms` $\to$ **`301.0 ms`（热态 6.7× 提速）/ `364.1 ms`（端到端冷启动 5.6× 提速）**；双通道 vs 单通道最大复场差 **`-105.64 dB`**，对标 GRASP 精度零损失（`+0.0230 dB, -51.06 / -65.92 dB`, `Far[3°,5°] = -98.77 dB`）。
> - `Full-GBMA` 全链路总耗时：`26.74 s` $\to$ **`2.53 s`**（较 `Dual-FPO` `27.81 s` 快 **11.0×**）。
> - 单轮冻结赋形迭代（`38 ms` 解析射线推进 + `301 ms` 热态远场）：仅 **`~0.34 s / 轮`**。
> - 50 GHz 宽角单反（`[0°, 45°], N=3601, K=211`）：`1,058 ms` $\to$ **`858.8 ms`**（一致性 `-400 dB`）；30 GHz 离焦虚拟平面 $\to$ 抛物面自动触发啁啾保护 `K_int = 23`（精度 `-78.37 / -77.96 dB` vs PO）。

---

## 8. Chou & Pathak (1997) 单束闭式解统一高阶解析升级（`HO-CP97`）与常驻 Cauchy Stokes 护栏

针对 Chou & Pathak (*Radio Science*, Vol. 32, No. 4, 1997) 原文的三处经典截断近似及附录 B 边缘复鞍点奇异隐患，新增独立向量化引擎 [higher_order.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/higher_order.py)，并在 [surface.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/core/surface.py)、[farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py)、[virtual_aux.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/virtual_aux.py)、[dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py) 与 [abcd_dual.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/abcd_dual.py) 中以零默认开销方式（`higher_order=False` 时零计算开销）全链路贯通：

### 8.1 四项核心理论与算法突破

1. **精确局部 3/4 阶反射面几何（突破 Eq. (2) 局部二次面截断）**：
   - 在 [surface.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/core/surface.py) 中为 `ReflectorSurface` 新增向量化 5×5 牛顿投影多项式伪逆接口 `local_cubic_quartic_batch(O_glob, Rl)`，原生支持 Zernike 赋形面、双曲面、椭球面与任意 3D 刚体位姿；
   - 为 `ParabolicReflector` 推导了任意局部切平面旋转下的精确闭式解析表达式，与 5×5 数值模板最大偏差仅 `2.20e-8`（3 阶）/ `1.35e-9`（4 阶）；`FlatReflector` 恒返回零。
2. **完整 3/4 阶波束曲率演化与 Helmholtz/CSP 非旁轴波前精确抵消（突破 Eq. (20)/(28)-(32) 固定 $Q^i$ 截断）**：
   - 补齐沿入射轴曲率演化 $Q^i(z_i) = Q_0 - z_i Q_0^2 + z_i^2 Q_0^3$、斜面垂距 $-z_2 \boldsymbol{\xi}_1^T Q_0 \mathbf{c}_{\perp 3}$、四阶斜入射垂距 $-z_3 \boldsymbol{\xi}_1^T Q_0 \mathbf{c}_{\perp 3}$ 与交叉项；
   - **关键物理发现（`beam_model="helmholtz"` vs `"paraxial"`）**：纯旁轴高斯波束在聚焦抛物面上存在 $-\frac{r^4}{8 F^3}$ 虚假旁轴球差，而真实物理馈源/CSP 球面波满足精确 Helmholtz 程函方程，自带 $+\frac{1}{8}(\boldsymbol{\xi}_1^T Q_0 \boldsymbol{\xi}_1)(\boldsymbol{\xi}_1^T Q_0^2 \boldsymbol{\xi}_1)$ 非旁轴波前项。默认 `beam_model="helmholtz"` 将该项与 $-z_3$ 垂距项合并，使聚焦抛物面上 3/4 阶总相位精确抵消至 **`1.95e-18` / `7.45e-20`**（消除强宽光斑聚焦抛物面 `-1.46 dB` 虚假增益跌落），同时在赋形面、离焦面与斜入射像散面上完整保留净高阶像差；`beam_model="paraxial"` 则保留严格纯旁轴定义（含 $O(w^2)$ 幅度 Laplacian）用于纯旁轴单束 PO 解析对标。
3. **无支割离焦 Faddeeva 各向异性非微扰四次重整化 + 阻尼三次鞍点与平滑有界积云（突破 Eq. (68) 零阶驻相截断）**：
   - 传统四次微扰在 $w = 1.0\text{ m}$ 时即发散。新引擎引入带复离焦啁啾因子 $p = 1 + j g$ 的解析延拓闭式 Faddeeva 矩 `faddeeva_quartic_moments(beta, p_chirp)`（$\zeta = \frac{p}{2\operatorname{srep}(\beta p^2)}$，彻底消除强离焦+反号球差 $\operatorname{Re}(\beta) < 0$ 时的支割跳变，自然复现光学 Strehl 离焦-球差补偿），求得各向异性 $(I_0, \mu_x, \mu_y, \kappa_2)$ 并将重整化二次核 $\mathbf{A}_q$ **同步注入** $\mathbf{P}_r$、$T(S_a)$ 与 $\mathbf{P}_d$，保持 $S_a \to 0$ 极点 16 位精确抵消与全角域无源衰减；
   - 在 $\mathbf{A}_q$ 上对纯三次相位 $f_3$ 执行活跃子集 5 步阻尼复牛顿（受物理 Cauchy 界 $\operatorname{Re}(j k f_{s,\text{ho}}) \le 0.25$ 与无焦散折叠界保护）+ Wick 6 阶方差 + 平滑有界 2 阶积云因子 $1 + \frac{c_2}{1 + 2|c_2|^2}$（严格仅作用于指数衰减内区 $\mathbf{P}_r$，绝不放大边缘项 `pr_ho_se`）。
4. **常驻 Cauchy 最速下降 Stokes 可达性护栏（修复附录 B Eq. (B14)-(B18) 反鞍点发散）**：
   - 任意被动高斯波束在实边缘上恒满足 $\operatorname{Re}(j k f) \le 0$。原版附录 B 三次方程在高长宽比椭圆/像散边缘束大偏角处可能跳至 $\operatorname{Re}(j k f_{se}) > 0$ 的非物理反鞍点引发 `+157 dB` 爆炸；
   - 在 `evaluate_all_beams` 中常驻 `re_fse > 0.5` 拦截与 Nyquist 自适应局部实边缘梯形积分回退（计数暴露于 `batch.last_n_stokes`），正常圆/轻像散束零触发、零开销，高长宽比椭圆边缘束零发散。

### 8.2 实测基准验证汇总

| 验证场景 | 参考基准 | 原版 CP97 (max / RMS) | 升级 `HO-CP97` (max / RMS) | 精度增益 / 说明 |
| :--- | :--- | :---: | :---: | :--- |
| **单束-1：轴上超宽波束** ($w=1.0\text{ m}, r=0$) | 精确 2D 数值 PO | `-11.13 / -23.05 dB` | **`-29.31 / -38.32 dB`** | **`+18.18 / +15.26 dB`** (`paraxial`) |
| **单束-2：斜入射宽波束** ($r=3.0\text{ m}, w=0.65\text{ m}$) | 精确 2D 数值 PO | `-24.36 / -34.85 dB` | **`-48.40 / -56.59 dB`** | **`+24.04 / +21.74 dB`** (`paraxial`) |
| **单束-3：强 Zernike 赋形面** (彗差+球差+像散, $w=0.65\text{ m}$) | 精确 2D 数值 PO | `-16.69 / -21.03 dB` | **`-27.35 / -37.51 dB`** | **`+10.66 / +16.49 dB`** (`paraxial`) |
| **单束-4：近边缘宽像散束** ($r=4.2\text{ m}, w=0.90/0.75\text{ m}$) | 精确 2D 数值 PO | `-19.60 / -29.60 dB` | **`-31.13 / -38.68 dB`** | **`+11.54 / +9.08 dB`** (`paraxial`) |
| **单束-5：准直束照弯曲抛物面** ($r=2.0\text{ m}, w=0.50\text{ m}$) | 精确 2D 数值 PO | `-35.37 / -40.15 dB` | **`-49.29 / -63.13 dB`** | **`+13.92 / +22.98 dB`** (`paraxial`) |
| **50 GHz 强赋形 Zernike 单反** (`0.25λ`, 少束 `M=127`, `w=105mm`) | 精确 2D 数值 PO | `pk -0.689`, `-19.14 / -31.35 dB` | **`pk -0.247`, `-28.00 / -39.20 dB`** | **`+8.87 / +7.84 dB`** (`helmholtz` 默认, `67–78 ms`) |
| **50 GHz 强赋形 Zernike 单反** (`0.50λ`, 少束 `M=127`, `w=105mm`) | 精确 2D 数值 PO | `pk -1.873`, `-14.04 / -25.80 dB` | **`pk -0.150`, `-26.68 / -35.83 dB`** | **`+12.65 / +10.03 dB`**, 峰偏缩小 **12.5×** |
| **50 GHz 强赋形 Zernike 单反** (`0.80λ`, 少束 `M=127`, `w=105mm`) | 精确 2D 数值 PO | `pk -1.962`, `-9.78 / -18.63 dB` | **`pk -0.398`, `-21.05 / -29.30 dB`** | **`+11.27 / +10.68 dB`**, 双通道差 `-320 dB` |
| **50 / 100 GHz 聚焦抛物面少束** (`M=61`, 零回归检验) | 精确 FPO | `-38.83 / -42.73 dB` | **`-38.73 / -42.59 dB`** | 零增益跌落（`pk -0.066 / -0.016 dB`） |
| **15 GHz 双反 `DirectABCDDualGBMA`** (`M=235`, $w_2\approx 0.95\text{ m}$) | 精确 235 束数值 PO | `-18.33 / -36.50 dB` | **`-43.39 / -61.17 dB`** | **`+25.06 / +24.67 dB`** (`paraxial`) |
| **高长宽比椭圆边缘束 Stokes 护栏** ($w=0.90/0.055\text{ m}, r=4.85\text{ m}$) | 精确 2D 数值 PO | `+157 dB` 反鞍点爆炸 | **`-25.85 / -37.45 dB`** | 拦截 `16/41` 反鞍点，完全有限精准 |
| **15 GHz `Full-GBMA` 默认路径零开销回归** (`M=9,121, N=501`) | GRASP `[-5°, 5°]` | `301 ms`, `-51.06 / -65.92 dB` | **`289.6 ms`, `-51.06 / -65.92 dB`** | 零开销、零回归、`stokes=0` |

> **测试覆盖**：新增专项测试 [test_higher_order_gbma.py](file:///d:/pythonprjts/pogbma-geminni/tests/test_higher_order_gbma.py)（10 项，涵盖远场 `HO-CP97` 与近场 `Zero-Pole HP-HO-NF`），全工程单元测试增至 **29/29 项全部通过**。

---

## 9. 双反 `Full-GBMA` 全链路无损提速与副面无极点半平面高阶近场升级（`Zero-Pole HP-HO-NF`）

基于对 [run_dual_reflector.py](file:///d:/pythonprjts/pogbma-geminni/scripts/run_dual_reflector.py) 中 `Full-GBMA` 全链路的逐阶段耗时剖析与四级误差归因（将 Stage 1 替换为精确副面 PO 后主面 `hex_fft + CP97` 误差已达 `-77.6 / -91.4 dB`、$\phi=45^\circ$ CX 误差仅 `+0.01 dB / -57.9 dB`，证实原 `Full-GBMA` 的 `-51.06 dB` CO 与 `+2.99 dB` CX45 误差 **99.9% 源自第一级强曲率凸双曲面副面的零阶 `CP97-NF` 截断**），分两步落地了全链路速度与精度的同步跃升：

### 9.1 第一步：Stage 1 / Stage 2 无损架构提速（零精度漂移）

1. **解析双曲面批量射线求交**（[surface.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/core/surface.py) `HyperboloidReflector.hit_rays_batch`）：以闭式二次方程求根向量化替代 `SubreflectorGBMA` 中 269× 逐束 Python 循环，与逐条 `hit_ray` 误差 `< 1e-13`，耗时 `< 0.1 ms`；同步复用 `BatchChouPathakSolver.from_general_surface_arrays` 批量组装局部副面模型。
2. **零拷贝下三角 Hermitian BLAS + Cholesky 稠密最小二乘**（[vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py) `fit_local_vector_gb_beams(sparse=False)`）：先以 BLAS 平方距离矩阵跳过 $> 4.8w$ 的极小基元（$< 10^{-10}$），再通过 `scipy.linalg.blas.zherk(1.0, Psi_mat.T, trans=0, lower=1).conj()` 零拷贝直算下三角 Gram 矩阵并配合 `scipy.linalg.cho_factor/cho_solve` 求解。Stage 1 副面展开由 `836 ms` 降至 **`220–240 ms`（3.7× 提速）**，`ABCD-GBMA` 全链路亦顺带由 `1.30 s` 提速至 **`0.83 s`**。
3. **近场 `CP97-NF` 与 Stage 2 极插值精简**（[nearfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/nearfield.py)、[dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py)）：
   - 为 `BatchChouPathakNearFieldSolver.evaluate_envelopes` 与 `_eval_envelopes_chunked` 贯通 `return_E=False` 分支，副面打主面仅求磁场 $\mathbf{H}$ 时彻底跳过全部电场核；
   - 接入 4 系数傅里叶复牛顿 `_solve_edge_saddle_active(..., return_trig=True)`、分量级无 3D 临时数组 `_fbar_nf_flat/_fbar_nf_2d`、常驻 Cauchy Stokes 护栏，并以 BLAS 距离矩阵替代 Stage 2 `hex_fft` 128 点自检中的 `cKDTree` 构建；
   - **纯无损提速实测（`sub_gbma_higher_order=False`）**：`Full-GBMA` 全链路由 `2.78 s` 降至 **`1.58 s`**（Stage 1 `226 ms` + Stage 2 `996 ms` + 远场 `360 ms`，较 `Dual-FPO` `26.56 s` 快 **16.8×**），与 GRASP 精度逐位一致。

### 9.2 第二步：无极点半平面条件高斯高阶近场解（`Zero-Pole HP-HO-NF`）

针对强曲率凸双曲面副面（$R_{\text{sub}} \approx 0.80\text{ m}$）单束误差（内区 $-37.7\text{ dB}$、近缘 $-33.8\text{ dB}$、边缘 $-29.9\text{ dB}$、口径外光环 $-21.0\text{ dB}$），剖析发现关键机理：
- 边缘/光环波束在截断圆盘 $\rho \le 1$ 上不再对称，斜入射 paraxial $Q(z_i)$ 三次项、双曲面 $z_3(x,y)$ 与有限距菲涅耳 $-R_3(x,y)$ 在半平面上产生非零奇数矩 $\langle x'^3 \rangle_{\text{half}} \ne 0$，且局部曲面精确法向含 $-\nabla(z_3 + z_4)$ 修正；
- 若直接除以截断归一化因子 $I_0 = 1 - \frac{1}{2}e^{-S_a^2}W(i S_a)$ 计算半平面条件矩，会在每次镜面-边缘相消干涉零点（$I_0 \to 0$）处引入虚假极点，导致径向 Chebyshev 插值出现 `-45 dB` 吉布斯振荡与远旁瓣退化。

**核心解析突破（无极点加性尾部分解）**：
利用复分析定理——Faddeeva 函数 $W(z) = e^{-z^2}\operatorname{erfc}(-iz)$ 在整个闭上半复平面 $\operatorname{Im}(z) \ge 0$ 上**严格无零点**——将 Chou-Pathak 近场散射分解为两项独立求高阶累积量：
1. **全平面镜面项 $\mathbf{P}_r^{\text{HO}}$（分母 $\equiv 1$）**：基于精确 3/4 阶曲面高度与法向 $-\nabla(z_3+z_4)$、有限距菲涅耳 $-R_3/-R_4$，应用全平面 1/2 阶累积量与单次收集 4 点幅度拉普拉斯（`_fbar_nf_laplacian_4pt`）；
2. **边缘/尾项 $\mathbf{P}_{\text{tail}}^{\text{HO}}$（分母仅为 $W(\pm i S_a)$，$\operatorname{Im}(\pm i S_a) \ge 0$ 严格非零）**：按固定椭圆外法向 $\mathbf{l} = \operatorname{sgn}(\det\mathbf{M})(Y_\phi, -X_\phi)$ 与主支平方根 $s_u = \operatorname{srep}(2\sigma_u^2)$ 构造条件正交分解 $\mathbf{t} = \mathbf{v}u + \mathbf{t}_\perp$，以无极点矩比 $r_{\text{tail}} = \pm s_u / (\sqrt{\pi} W(\pm i S_a))$ 给出 1–4 阶截断条件矩及二阶线性方差，由全方差公式在阴影边界 $\operatorname{Re}(S_a)=0$ 处自动光滑衔接至 $O(k^4 d_{\text{odd}}^4)$。

### 9.3 15 GHz 双反 `run_dual_reflector.py` 端到端对标汇总（vs TICRA GRASP SE 24.0）

| 模式 / 算法 | $M_{\text{sub}}$ | Stage 1 / 2 / 3 耗时 | 总耗时 | 相对 `Dual-FPO` 最大误差 | CO 峰偏 | CO `[-2°, 2°]` (max / cplx) | CO `[-5°, 5°]` (max / RMS幅 / 复RMS) | `[3°, 5°]` 复RMS | $\phi=45^\circ$ CX (峰偏 / max / 复RMS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **原版 `Full-GBMA` (`CP97-NF`)** | 269 | `836 / 1551 / 390 ms` | `2.78 s` | `-49.8 dB` | `+0.0230 dB` | `-51.06 / -61.96 dB` | `-51.06 / -66.21 / -65.92 dB` | `-44.63 dB` | `+2.989 dB / -7.23 / -23.70 dB` |
| **第一步：无损提速 `CP97-NF`** (`ho=False`) | 269 | `226 / 996 / 360 ms` | **`1.58 s`** *(16.8× vs FPO)* | `-49.8 dB` | `+0.0230 dB` | `-51.06 / -61.96 dB` | `-51.06 / -66.21 / -65.92 dB` | `-44.63 dB` | `+2.989 dB / -7.23 / -23.70 dB` |
| **第二步：`Zero-Pole HP-HO-NF`** (`ho=True`, 默认) | **253** | **`220 / 1750 / 345 ms`** | **`2.32 s`** *(11.4× vs FPO)* | **`-69.1 dB`** *(`+19.3 dB`)* | **`-0.0005 dB`** *(46×↓)* | **`-69.15 / -78.52 dB`** | **`-69.15 / -84.67 / -82.45 dB`** | **`-43.31 dB`** | **`-0.109 dB / -31.96 / -41.94 dB`** |

> **关键亮点**：
> - 离网 $\phi=23^\circ$ 主面近场径向 Chebyshev 插值误差 **`-65.71 dB`**（零吉布斯振荡），副面散射近场对标精确副面 PO 同步提升至 **`E = -55.26 dB, H = -55.32 dB`**；
> - CO `[-5°, 5°]` 相对 GRASP 提升 **`+18.1 dB`（最大幅差）/ `+16.5 dB`（复场 RMS）**，峰值偏差由 `+0.0230 dB` 降至 **`-0.0005 dB`**；$\phi=45^\circ$ 交叉极化峰值偏差由 `+2.989 dB` 压至 **`-0.109 dB`**、复场 RMS 提升 **`+18.2 dB`**，且全链路总耗时 `2.32 s` 仍快于原版零阶 `Full-GBMA`（`2.78 s`）。




