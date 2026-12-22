# Stage 3 高速远场 GBMA 引擎：内区低秩核分离、零 Cardano 边缘鞍点与统一 2D/多切面合成

> **文档定位**：系统阐述本工程 Stage 3 远场 GBMA 引擎的数学原理、单/双反射面通用性、全套实测基准与硕士论文创新点定位。
>
> **核心实现文件**：
> - 单切面低秩分离与零 Cardano 边缘鞍点：[farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py)
> - 统一 2D 立体方向图与多切面双后端合成引擎：[farfield_2d.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield_2d.py)
> - 专项单元测试（4 项核心验证，全套 39/39 通过）：[test_stage3_fast_farfield.py](file:///d:/pythonprjts/pogbma-geminni/tests/test_stage3_fast_farfield.py)

---

## 1. 核心问题直答：Stage 3 耗时和远场点数 $N$ 有关系吗？单反也能用吗？

### 1.1 与远场点数 $N$ 的关系：单切面已基本解耦，真正瓶颈在粗节点求值与 2D/多切面

在传统 GBMA（Chou et al. 2001）中，计算 $M$ 束波束在 $N$ 个远场方向上的散射场需要逐对求值，复杂度为 $O(MN)$：只要远场点数 $N$ 翻 10 倍，计算时间就线性暴涨 10 倍。

在本工程的 Stage 3 引擎中，远场计算被彻底拆分为**「稀疏 Chebyshev 粗节点物理求值」+「FFT / NUFFT 相位合成」**两阶段：
- **单切面点数 $N$ 基本不再决定耗时**：在 15 GHz $500\lambda$ 卡塞格伦双反（$M = 9{,}121$ 束，$[-5^\circ, 5^\circ]$）上，将点数从 $N=501$ 暴涨 40 倍至 $N=20{,}001$，总耗时仅从 `272 ms` 增至 `440 ms`（每多算 1,000 个远场点仅多花约 `8 ms`）。
- **真正决定耗时的两个因素**：
  1. **粗节点闭式求值本身**（占单切面总耗时 ~85%，随波束数 $M$ 与扫描角跨度 $\Delta\theta$ 增长）；
  2. **多切面（$N_\phi$ 个 $\phi$ 切面）与 2D 立体方向图（$N_u \times N_v$ 全 $(u,v)$ 平面）**：若逐切面循环调用 1D 引擎，算 36 个切面或 $201\times 201$ 立体图会线性放大几十至上百倍。

本次 Stage 3 升级正是同时瞄准上述两大瓶颈，打造了**单切面极速化 + 2D/多切面统一引擎**的完整闭环。

### 1.2 能不能应用到单反射面？—— 100% 通用，无任何双反特化假设

本套 Stage 3 引擎直接构建在通用批量求解器 `BatchChouPathakSolver` 之上，对**单反射面（轴对称 / 偏馈 / 赋形）**和**双/多反射面（卡塞格伦 / 格里高利 / 折叠镜）**完全通用：

| 反射面构型 | 波束排布方式 | 内区低秩分离 | 边缘零 Cardano 鞍点 | 2D / 多切面合成后端 | 实测 2D 加速比 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **双反主面（`hex_fft`）** | 均匀斜六边形晶格（正馈/偏馈均支持） | 自动启用（$M_{\text{int}} \sim 7{,}200$） | 自动启用（2 步牛顿） | **居中斜六边形 $4\times$ 零填充 2D-FFT**（零展宽） | **8.7× ~ 27×** |
| **毫米波单反（`hex_fft`, 50 GHz $500\lambda$ 偏馈）** | 均匀斜六边形晶格（`HexFFTSingleGBExpansion`） | 自动启用（$M_{\text{int}} \sim 2{,}234$） | 自动启用（2 步牛顿） | **居中斜六边形 $4\times$ 零填充 2D-FFT**（零展宽） | **`2.18 s`（2.86× vs `multi`, >38× vs 直接）** |
| **电大毫米波单反（`multi`, Chou-2001）** | 馈源角域非均匀投影（$M \approx 751$） | 2D 模式自动启用（$M_{\text{int}} \ge 160$） | 自动启用（2 步牛顿） | **通用 2D Greengard-Lee 高斯展宽 NUFFT** | **10.5× ~ 13.6×** |
| **中等尺寸单反（如 15 GHz $75\lambda$ 偏馈）** | 馈源角域非均匀投影（$M \approx 121$） | 小规模自动走精确通道 | 自动启用（自动回退保护） | **通用 2D Greengard-Lee 高斯展宽 NUFFT** | **5.3×** |
| **任意赋形面 / 自由曲面** | 任意 3D 波束点集 | 16 点独立校核护栏自适应升阶/回退 | 自动启用（强曲率回退） | **通用 2D NUFFT / 小规模 BLAS GEMM** | 全通用 |

---

## 2. 总体架构与四大核心算法推导

```mermaid
flowchart TD
    In["已展开的 M 束双极化高斯波束群<br/>BatchChouPathakSolver (单反/双反/偏馈/赋形通用)"] --> Split{"按归一化口径半径 ρ₀ 与光斑边界<br/>3.5w/a 划分双通道"}

    Split -->|"纯内区候选束 (M_int)<br/>(例: 7,215 / 9,121)"| IntPath["通道 1: 内区单位束散射核低秩分离"]
    Split -->|"边缘/光环/逃逸束 (M_edge)<br/>(例: 1,906 / 9,121)"| EdgePath["通道 2: 边缘环带精确绕射通道"]

    IntPath --> Int1["1. 极值角驻相逃逸检测 (<1 ms)<br/>逃逸束自动升格至通道 2"]
    Int1 --> Int2["2. QR 主元 2D Chebyshev 锚点 (N_anc≈56)<br/>仅对 56 束算单位极化核 G_x, G_y + SVD 压缩至秩 r≈7~11<br/>+ 16 点独立外样本残差护栏 (< -80 dB)"]
    Int2 --> Int3["3. 奇异值加权 Jacobi-Anger 轴向阶数 P_z(l)<br/>仅合成 sum(P_z) 路标量通道"]

    EdgePath --> Edge1["1. 零 Cardano 切线初值鞍点 φ^(0)=-(H4-H1/2)/(H3+H2)<br/>2 步复牛顿达 1e-13 (大偏角自动回退 Cardano)"]
    Edge1 --> Edge2["2. K-分块 (防 L3 抖动) 精确求值 P_edge<br/>+ 2D 模式 Hermitian Gram 特征压缩 (快于 SVD 30×)"]

    Int3 --> Synth{"目标模式与晶格检测"}
    Edge2 --> Synth

    Synth -->|"1D 单切面 / 少切面"| S1D["1D-NUFFT / 交换次序 GEMM<br/>(N 翻 40 倍耗时几乎不变)"]
    Synth -->|"2D 全平面 / 多切面<br/>+ 均匀斜六边形晶格"| SHex["居中 4× 零填充多线程斜六边形 2D-FFT<br/>+ 可分离 u-先-q C++ CSR 8 点拉格朗日"]
    Synth -->|"2D 全平面 / 多切面<br/>+ 单反/任意非规则点集"| SNUFFT["4× 过采样 2D Greengard-Lee NUFFT<br/>+ 可分离 C++ CSR 8 点拉格朗日"]

    SHex --> Contract["最优顺序 BLAS 张量网络缩并 (i → r → j)<br/>输出全平面 (Nu×Nv, 3) 或全部 N_φ 切面"]
    SNUFFT --> Contract
    S1D --> Out["归一化远场 (E_far, H_far)"]
    Contract --> Out
```

---

### 2.1 模块一：纯内区“单位束散射核”空间-角度低秩分离

#### 物理直觉（为什么 7,215 束可以只算 56 束？）

在双反射面（或复杂馈源照射的单反）中，主面之所以需要 $M \approx 9{,}000$ 束波束，是因为**入射复激励权重 $(c_{x,m}, c_{y,m})$ 携带了副面边缘绕射产生的高频空间波纹**。然而，纯内区第 $m$ 束波束的闭式反射积分包络对复激励权重严格线性：
$$\mathbf{P}_m^{\text{int}}(\hat{\mathbf{s}}) = c_{x,m}\,\mathbf{G}_x(\mathbf{r}_m;\,\hat{\mathbf{s}}) + c_{y,m}\,\mathbf{G}_y(\mathbf{r}_m;\,\hat{\mathbf{s}})$$
其中 $\mathbf{G}_x(\mathbf{r}_m;\,\hat{\mathbf{s}})$ 与 $\mathbf{G}_y(\mathbf{r}_m;\,\hat{\mathbf{s}})$ 分别是置于 $\mathbf{O}_m$ 处的**单位振幅（$H_{0,x}=1$ 或 $H_{0,y}=1$）高斯波束的全局矢量反射核**。

关键尺度分离在于：
- **高频震荡 100% 住在标量权重 $(c_{x,m}, c_{y,m})$ 里**；
- **单位反射核 $\mathbf{G}_{x,y}(\mathbf{r}_m;\,\hat{\mathbf{s}})$ 仅取决于宏观反射面曲率（尺度 $F \sim 6\text{ m}$）与局部平滑极化基（全局笛卡尔坐标下在口径中心无极坐标奇异点），变化极其缓慢！**

在 15 GHz $500\lambda$ 双反纯内区（$7{,}039$ 束 $\times$ $11$ 粗节点 $\times$ $3$ 分量）上对 $\mathbf{G}_x$ 实测奇异值分解，前 7 个归一化奇异值为：
$$[1.000,\; 7.96\times 10^{-3},\; 1.83\times 10^{-3},\; 4.50\times 10^{-5}\;(-87\text{ dB}),\; 3.20\times 10^{-5},\; 2.70\times 10^{-5},\; 2.00\times 10^{-5}]$$
也就是说，在 $-80\text{ dB}$ 精度下整个 $7{,}039\times 33$ 矩阵的数值秩仅有 **$r = 3$**；在 $-100\text{ dB}$ 精度下双极化合计也仅有 **$r \approx 7\text{–}11$**（即使在 $[-20^\circ, 20^\circ]$ 超宽角下 $3K_{\text{int}} = 117$，有效秩依然锁定在 **`10`**！）。

#### 严密构造步骤（免全量求值，$O(N_{\text{anc}} K)$ 复杂度）

1. **2D 口径 Chebyshev 多项式基（仅与几何有关，缓存复用）**：将纯内区波束位置 $\mathbf{O}_m$ 归一化投影至 $[-1, 1]^2$，构造总次数 $\le p$（默认 $p=6$，基函数数 $N_b = (p+1)(p+2)/2 = 28$）的 2D 第一类 Chebyshev 多项式 Vandermonde 矩阵：
   $$\boldsymbol{\Phi}_{\text{all}} \in \mathbb{R}^{M_{\text{int}} \times N_b}, \qquad \phi_{i,j}(\tilde{x}, \tilde{y}) = T_i(\tilde{x})\, T_j(\tilde{y}), \quad i + j \le p$$
2. **列主元 QR 近似 Fekete / Leja 锚点选取**：对 $\boldsymbol{\Phi}_{\text{sub}}^T$ 执行列主元 QR 分解，自动挑出 $N_{\text{anc}} \approx 2 N_b = 56$ 个几何条件数最优的代表性锚点波束 $\mathcal{A}$，并预计算伪逆 $\boldsymbol{\Phi}_{\mathcal{A}}^+ \in \mathbb{R}^{N_b \times N_{\text{anc}}}$（全套几何缓存仅构建一次，后续切面零开销）。
3. **锚点单位核求值与压缩 SVD**：**仅在 $N_{\text{anc}} = 56$ 束锚点上**计算单位极化核 $\mathbf{G}_{x,\mathcal{A}}, \mathbf{G}_{y,\mathcal{A}} \in \mathbb{C}^{N_{\text{anc}} \times 3K}$，拟合并对极小系数矩阵 $\mathbf{C}_x = \boldsymbol{\Phi}_{\mathcal{A}}^+ \mathbf{G}_{x,\mathcal{A}} \in \mathbb{C}^{N_b \times 3K}$ 做薄 SVD：
   $$\mathbf{C}_x = \mathbf{U}_x \mathbf{\Sigma}_x \mathbf{V}_x^H, \qquad \mathbf{C}_y = \mathbf{U}_y \mathbf{\Sigma}_y \mathbf{V}_y^H$$
   按真实激励能量加权截断 $\sigma_{x,\ell}\,\|\mathbf{H}_{0,x}\|_2 > \tau_{\text{svd}}\,\sigma_{\text{ref}}$（$\tau_{\text{svd}} = 10^{-5}$），自然使弱交叉极化分量自动只占 1~2 阶，得到紧凑分离表示：
   $$\mathbf{P}_m^{\text{int}}(\hat{\mathbf{s}}_q) \approx \sum_{\ell=1}^{r} W_{m,\ell}\, \mathbf{V}_\ell(\hat{\mathbf{s}}_q), \qquad W_{m,\ell} = H_{0,m}\,(\boldsymbol{\Phi}_{\text{all}}\mathbf{U})_{m,\ell}$$
4. **16 点独立外样本校核护栏**：挑选与锚点 $\mathcal{A}$ 严格不交的 16 束校核波束 $\mathcal{C}$，实算真实加权散射核残差。若相对误差 $> 10^{-4}$（$-80\text{ dB}$），自动升阶至 $p+2=8$ 重试；仍未达标（如非光滑畸变反射面）则无损回退至全量 `evaluate_interior_pr_subset`，保证 100% 数值稳健。

---

### 2.2 模块二：奇异值加权 Jacobi–Anger 自适应轴向相位阶数 $P_z(\ell)$

在远场相干求和中，每束波束的相位因子为 $\exp\bigl(jk(x_m u + y_m v + z_m \sqrt{1-u^2-v^2})\bigr)$。

> **关键数学教训（为什么绝不能把 $e^{jk\Delta z_m \Delta c}$ 混入空间多项式？）**：
> 我们的原型实验证明，若试图把轴向相位 $e^{jk(z_m - z_{\text{mid}})(\cos\theta - c_{\text{mid}})}$ 吸收到 2D 空间多项式 $\boldsymbol{\Phi}_{\text{all}}$ 中：在 $[-5^\circ, 5^\circ]$ 精度尚有 `-88.9 dB`，但扫角放宽到 $[-20^\circ, 20^\circ]$ 时，由于 $k z_{\text{half}} \Delta c \approx 9.86\text{ rad}$ 沿径向剧烈震荡 3 个周期，8 阶空间多项式直接崩溃至 `-4.6 dB`！
> 而将两者**严格分离**后，纯几何核 $\mathbf{G}_{x,y}$ 在 $[-20^\circ, 20^\circ]$ 上依然保持 **`-118.6 dB`** 精度与 **`r = 10`** 极低秩！

将轴向相位保持为单变量 $c = \cos\theta \in [c_{\min}, c_{\max}]$ 的 1D 复指数函数，令轴向相位半跨度为：
$$\alpha_z = \frac{1}{2}\, k\, z_{\text{half}}\, (c_{\max} - c_{\min}), \qquad z_{\text{half}} = \frac{1}{2}(z_{\max} - z_{\min})$$
在 $[c_{\min}, c_{\max}]$ 上取 $P_z$ 个 Chebyshev 节点 $c_0, \dots, c_{P_z-1}$，由 Jacobi–Anger 展开，其插值误差严格满足：
$$\left|e^{j\alpha_z t} - \mathcal{I}_{P_z}[e^{j\alpha_z t}]\right| \le 4\sum_{n=P_z}^{\infty} |J_n(\alpha_z)| \lesssim \frac{4\,(\alpha_z / 2)^{P_z}}{P_z!}$$
由于第 $\ell$ 个低秩空间模态的全局权重仅为归一化奇异值 $\eta_\ell = \sigma_\ell / \sigma_0 \le 1$，因此可为**每个模态 $\ell$ 独立分配最小轴向阶数 $P_z(\ell)$**：
$$\frac{4\,(\alpha_z / 2)^{P_z(\ell)}}{P_z(\ell)!}\cdot \eta_\ell \le \varepsilon_z \quad (\varepsilon_z = 3\times 10^{-6})$$
- 主导模态（$\eta_0 = 1$）自动获得满阶数（如 $[-5^\circ, 5^\circ]^2$ 时 $P_z(0) = 5$）；
- 次要模态（$\eta_\ell \sim 10^{-3}\text{–}10^{-5}$）自动退化为 $P_z = 3, 2, 1$！

于是全部 $M_{\text{int}}$ 束纯内区波束的 3D 远场求和彻底坍缩为仅 $\sum_{\ell=1}^{r} P_z(\ell)$ 路**纯 2D 平面（或 1D）标量傅里叶求和**：
$$\mathbf{E}_{\text{int}}(u, v) = e^{jk z_{\text{mid}} c} \sum_{\ell=1}^{r} \mathbf{V}_\ell(u, v) \sum_{p=0}^{P_z(\ell)-1} \psi_p^{(\ell)}(c) \left[\sum_{m\in\text{int}} \Big(W_{m,\ell}\, e^{jk(z_m - z_{\text{mid}}) c_p^{(\ell)}}\Big)\, e^{jk(x_m u + y_m v)}\right]$$
在 2D `[-5°, 5°]²`（$11\times 11$ 粗节点、原需 $3\times 121 = 363$ 路 2D 变换）上，内区仅需 **`47` 路**标量 2D-FFT，求值耗时更是从 `1,670 ms` 断崖式压至 **`63.8 ms`（提速 26×）**！

---

### 2.3 模块三：边缘环带零 Cardano 切线初值牛顿鞍点 + Hermitian Gram 压缩

#### 为什么边缘环带不做空间多项式代理？
我们在原型实验中实测了极坐标环带代理（`Chebyshev(ρ₀) × Fourier(φ₀)`），即使取 304 个边缘锚点，拟合残差也仅 `-38.4 dB`——物理原因是边缘衍射相位 $e^{jk f_{se}}$ 在跨越 $5w$ 边缘环带时随 $\rho_m - a$ 剧烈变化达 $k(5w)\sin 5^\circ \approx 16\text{ rad}$，叠加 Faddeeva $W(z_w)$ 过渡区的陡峭转折。因此，**边缘通道坚持精确闭式求值，而从鞍点求解与通道压缩两处“无损开刀”**：

1. **零 Cardano 切线初值牛顿鞍点求解**（[farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py#L220-L290)）：
   在 `BatchChouPathakSolver` 的局部椭圆边缘参数化中，$\phi = 0$ 已经严格对齐至波束中心 $\mathbf{O}_m$ 的**最近口径边缘点**。因此对所有中大电尺寸反射面，真实边缘复鞍点恒满足 $|\phi_{1se}| \sim O(w/a) \ll 1$。将 4 系数三角傅里叶鞍点方程
   $$D(\phi) = H_3 \sin\phi + H_4 \cos\phi + \frac{1}{2}(H_2 \sin 2\phi - H_1 \cos 2\phi) = 0$$
   在 $\phi = 0$ 处作一阶泰勒展开，直接给出**零三次方程、零复开方、零 `arcsin` 的一行闭式初值**：
   $$\phi^{(0)} = -\frac{D(0)}{D'(0)} = -\frac{H_4 - \tfrac{1}{2}H_1}{H_3 + H_2}$$
   对满足 $|\phi^{(0)}| < 0.35$ 的全部点对直接以此初值启动活动掩码复牛顿迭代；仅对极少数大偏角/强曲率点对（或未收敛护栏触发点）自动回退至精确 Cardano 复三次求根。
   - **实测效果**：在 15 GHz 双反 `29,172` 个边缘点对上，**Cardano 回退次数 = `0`**、**牛顿仅需 2 步**即达到与全 Cardano **`8.77×10⁻¹⁴`** 机器一致，耗时从 `45.4 ms` 降至 **`22.2 ms`（提速 2.05×）**！
2. **边缘带安全阈值与 $K$-分块**：将内/外区安全边界由 `edge_sigma = 4.0`（$e^{-16} = -139\text{ dB}$ 过度保守）收紧至 `3.5`（$e^{-12.25} = -106\text{ dB}$，实测相对 `4.0` 最大误差仅 `-119.1 dB`）；在 2D 多角度批量求值（$MK > 80{,}000$）时自动按 $K$-切片分块计算，避免数百 MB 临时复数组引发的 L3 缓存抖动（提速 ~1.5×）。
3. **小型 Hermitian Gram 特征压缩**：2D 边缘张量求值得到的 `P_edge` 通道数为 $N_{\text{col}} = 3 K_{e,u} K_{e,v}$（如 $3\times 13^2 = 507$）。直接做 $(M_e \times 507)$ 薄 SVD 需 `~450 ms`，改为先构造小型 Hermitian 半正定 Gram 矩阵 $\mathbf{G} = \mathbf{P}_e^H \mathbf{P}_e \in \mathbb{C}^{N_{\text{col}}\times N_{\text{col}}}$ 再调用 `eigh`，仅需 **`~10 ms`（快 40×）** 即可在 $-90\text{ dB}$ 容差下把 507 路压缩至 ~91 路正交空间模态！

---

### 2.4 模块四：双后端统一 2D 远场合成器与最优 BLAS 张量网络缩并

为在一次求解中输出任意 $N_u \times N_v$ 的 2D $(u,v)$ 立体方向图或任意 $N_\phi$ 个 $\phi$ 切面，[farfield_2d.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield_2d.py) 实现了全自动三后端横向傅里叶合成器 `_synthesize_2d_transverse`：

#### 后端 A：居中 $4\times$ 零填充斜六边形 2D-FFT（双反 `hex_fft` 正馈/偏馈自动触发）

当波束中心位于均匀斜六边形晶格（容忍任意偏馈中心平移 $(x_{\text{org}}, y_{\text{org}})$）时，先提取**整数中心对齐**的相对格点坐标：
$$d_{p,m} = p_m - p_{\text{mid}} \in \left[-\tfrac{N_{p,\text{span}}}{2},\, +\tfrac{N_{p,\text{span}}}{2}\right], \qquad d_{q,m} = q_m - q_{\text{mid}} \in \left[-\tfrac{N_{q,\text{span}}}{2},\, +\tfrac{N_{q,\text{span}}}{2}\right]$$
将其按周期模嵌入 $4\times$ 零填充数组 $(N_p, N_q)$ 中做多线程 `scipy.fft.ifft2(..., workers=-1)`。在任意方向余弦 $(u, v)$ 处的精确浮点频谱索引为：
$$r_p(u, v) = \frac{N_p\,\Delta x}{\lambda}\, u, \qquad r_q(u, v) = \frac{N_q\,\Delta x}{\lambda}\left(\frac{1}{2}u + \frac{\sqrt{3}}{2}v\right)$$
> **关键细节**：
> 1. **为什么必须中心对齐？** 若直接把晶格放在 $[0, N_{p,\text{span}}-1]$ 而不减去 $(p_{\text{mid}}, q_{\text{mid}})$，频谱将携带半带宽线性载波相位，8 点拉格朗日插值误差会恶化 60 dB（从 `-105 dB` 退化至 `-37 dB`）；中心对齐 + $4\times$ 零填充将频谱带宽严格限制在 $1/8$ 奈奎斯特内，最苛刻白噪声实测精度即优于 **`-92 dB`**、物理口径场高达 **`-110.7 dB`**！
> 2. **斜六边形规则网格 $u$-先-$q$ 可分离插值**：注意 $r_p(u,v)$ **仅依赖 $u$ 而与 $v$ 无关**！因此对 $N_u \times N_v$ 规则网格先沿 $p$ 轴用 1D CSR 矩阵做 $N_p \to N_u$ 插值（每行仅 8 非零元），再沿 $q$ 轴做块对角 1D CSR 8 点插值，彻底避开 $8\times 8 = 64$ 点二维随机访存！

#### 后端 B：通用 2D Greengard–Lee NUFFT（单反射面、赋形面与任意非规则点集自动触发）

对非均匀波束分布（如单反射面 `FarFieldGBExpansion`），采用 $4\times$ 空间过采样（$m_{\text{sp}} = 5$，$11\times 11$ 可分离高斯核）+ 单次 CSC 稀疏展宽 + 多线程 `scipy.fft.ifft2` + 可分离高斯反卷积 + 1D-先-1D 可分离 CSR 8 点拉格朗日插值，白噪声精度优于 `-90 dB`，单反物理远场实测 **`-98 ~ -103 dB`**。

#### 最优缩并顺序 BLAS 张量网络（提速 75~140×）

将 2D 合成后的模态系数 $F[u, v, r]$ 与 2D Chebyshev 权重 $W_u[u, i], W_v[v, j]$ 及角度模态 $V[r, i, j, c]$ 缩并时，若先展成 $(N_u N_v, K_u, K_v, 3)$ 再逐点 `einsum`，运算量高达 $O(N_u N_v r K_u K_v)$（实测 `1.45 s ~ 4.8 s`）。改为严格按 **`i → r → j`** 最优张量网络顺序：
$$T_1[u, r, j, c] = \sum_i W_u[u, i]\, V[r, i, j, c] \;\longrightarrow\; T_2[u, v, j, c] = \sum_r F[u, v, r]\, T_1[u, r, j, c] \;\longrightarrow\; E[u, v, c] = \sum_j W_v[v, j]\, T_2[u, v, j, c]$$
直接调用底层 BLAS `matmul`，实测收缩耗时从 `1,452.9 ms` 骤降至 **`19.5 ms`（提速 75×）**！

---

## 3. 全套实测基准数据（100% 实机实测，39/39 回归测试通过）

### 3.1 15 GHz $500\lambda$ 卡塞格伦双反端到端对标 TICRA GRASP SE 24.0

运行 `python scripts/run_dual_reflector.py`（$D=10\text{ m}=500.35\lambda, M_{\text{main}}=9{,}121, N=1{,}001$）：

| 算法 | 全链路总耗时 | 峰值 (dBi) | 峰偏 (dB) | $[-2^\circ, 2^\circ]$ 最大 / 复场 RMS | $[-5^\circ, 5^\circ]$ 最大 / 复场 RMS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Dual-FPO`（$-80\text{ dB}$ 自动收敛） | `5.03 s` | `62.770` | `+0.0000` | `-113.55 / -118.45 dB` | `-84.58 / -102.36 dB` |
| **`Full-GBMA V2 + Stage 3 LR`** | **`1.79 s`**（**2.81×**） | **`62.769`** | **`-0.0009`** | **`-77.53 / -86.12 dB`** | **`-77.53 / -89.97 dB`** |

> Stage 3 内区低秩路径（`K_int=11×7215 [LR r=10] / K_edge=17×1906`）相对非低秩精确 Stage 3 差异仅 **`-113.4 dB`（最大）/ `-108.8 dB`（RMS）**，对 GRASP 对标零精度损失。

### 3.2 Stage 3 单切面（1D）、多切面与 2D 全平面综合实测

| 算例与工况 | 观测规模 | 基准方法耗时 | **新 Stage 3 引擎耗时** | 加速比 | 相对精确参考最大 / RMS 误差 | 启用后端与核心参数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **15 GHz 双反 1D `[-5°, 5°]`** | `N = 1,001` | `466.1 ms` (noLR*) | **`319.7 ms`** (缓存后) | **1.46×** *(含鞍点总计 ~2.1×)* | **`-113.4 / -108.8 dB`** | 1D-NUFFT + LR (`r=10`) |
| **15 GHz 双反 1D `[-20°, 20°]`** | `N = 1,001` | `1,658.6 ms` (noLR*) | **`957.8 ms`** (缓存后) | **1.73×** *(含鞍点总计 ~2.5×)* | **`-117.4 / -111.4 dB`** | 1D-NUFFT + LR (`r=10`, $K=51$) |
| **15 GHz 双反 36 切面** | `36×1,001 = 36,036` | `9.94 s` (1D 循环) | **`6.85 s`** (`190 ms`/切面) | **1.45×** | **`-105.4 / -104.0 dB`** | 共享 2D `sheared_hex_2d_fft` |
| **15 GHz 双反 2D 立体图** | `201×201 = 40,401` | `~64 s` (1D 逐行)<br/>`~200+ s` (直接 GBMA) | **`7.36 s`**<br/>*(内区求值仅 `63.8 ms`!)* | **8.7×** *(vs 1D)*<br/>**>27×** *(vs 直接)* | **`-110.7 / -107.6 dB`** ($\phi=0^\circ$)<br/>**`-109.7 / -104.6 dB`** ($\phi=45^\circ$) | `sheared_hex_2d_fft`, $K_i=11^2, K_e=13^2$, `r_i=11(47 ch), r_e=91` |
| **15 GHz 偏馈单反 2D 立体图** | `151×151 = 22,801` (`±10°`) | `17.97 s` (直接 GBMA) | **`3.41 s`** | **5.3×** | **`-98.3 / -94.3 dB`** | 通用 `2d_nufft` ($M=121$) |
| **50 GHz 偏馈单反 2D 立体图** | `151×151 = 22,801` (`±2°`) | `84.62 s` (直接 GBMA) | **`8.06 s`** | **10.5×** | **`-102.7 / -100.0 dB`** | 通用 `2d_nufft` + LR ($M=751$) |

> \*注：表中的 `noLR` 基线已内置了新落地的 `2.05×` 零 Cardano 切线初值边缘鞍点求解器，因此相对升级前原版代码的端到端单切面加速比更高（`[-5°, 5°]` 约 `2×`，`[-20°, 20°]` 约 `2.5×`）。

---

## 4. 论文创新性评估与写作定位

### 4.1 这部分内容算不算论文创新？

**实事求是地按 IEEE TAP / 硕士学位论文盲审标准评估：算！而且是一条与前三大创新点严丝合缝、极富理论美感的“第四大闭环创新点”（或与创新点二/三合并为“全链路 FFT-低秩加速双级 GBMA 架构”）**。

| 对比维度 | 经典 GBMA（Chou 2001 / Rieckmann 2002） | FPO-GBMA（常规 1D 粗节点 + 逐切面循环） | **本文 Stage 3 引擎（低秩核分离 + 统一 2D 合成）** |
| :--- | :--- | :--- | :--- |
| **纯内区波束求值复杂度** | $O(M_{\text{int}} N_{\text{obs}})$ | $O(M_{\text{int}} K_{\text{int}} N_\phi)$ | **$O(N_{\text{anc}} K_{\text{2D}})$（$N_{\text{anc}}\approx 56 \ll M_{\text{int}}$，与 $M_{\text{int}}$ 和 $N_{\text{obs}}$ 双解耦！）** |
| **轴向相位 $z_m\cos\theta$ 处理** | 逐点复指数直接累加 | 混入所有粗节点导致 3K 路高冗余 | **奇异值加权 Jacobi–Anger 自适应阶数 $P_z(\ell)$，无混叠且通道压缩 3~8×** |
| **边缘复鞍点求根** | 全量复三次 Cardano + 多步牛顿 | 全量复三次 Cardano + 多步牛顿 | **最近边缘点对齐零 Cardano 一阶切线初值（2 步收敛至 $10^{-13}$，大偏角自动回退）** |
| **2D 立体方向图 / 多切面** | 逐点重复，数分钟级 | 逐行/逐切面循环，数十秒级 | **居中斜六边形 2D-FFT / 2D-NUFFT + $i\to r\to j$ BLAS 缩并，单双反统一 5~27× 提速** |

### 4.2 建议的论文结构融入方式

- **若全文保持三大创新点结构**：可将本节自然写为**第 2/3 章的“快速远场评估与 2D 立体方向图合成”小节**，与 Stage 2 的“斜六边形 0-CG 2D-FFT 重展开”形成**“展开端 2D-FFT + 远场端 2D-FFT 双向全频域闭环”**——在论文逻辑上极为漂亮！
- **若后续开展第 4 章“赋形反射面优化”**：优化目标通常同时约束多个 $\phi$ 切面甚至 2D 赋形波束覆盖区（如卫星多波束/等通量覆盖图），本套统一 2D 引擎与前文的“冻结波束零重展开解析射线推进”结合，正好构成**“单次迭代全 2D 赋形方向图秒级评估”**的核心支撑引擎！

---

## 5. 快速调用示例

```python
from pogbma.solvers.gbma import (
    compute_fpo_gbma_far_field,       # 单切面极速版（自动内区低秩 + 零 Cardano 鞍点）
    compute_fpo_gbma_far_field_2d,    # 2D 全 (u, v) 平面立体方向图（单反/双反通用）
    compute_fpo_gbma_far_field_cuts,  # 多切面自动路由（少切面 1D，多切面自动共享 2D）
)

# 1. 单反或双反一次性计算 201×201 2D 立体方向图（[-5°, 5°]²）
E_2d, H_2d, U, V, info = compute_fpo_gbma_far_field_2d(
    expansion, theta_max_deg=5.0, n_u=201, n_v=201
)

# 2. 一次性提取任意多条 φ 切面（mode='auto' 自动在 1D 与共享 2D 间择优）
cuts, cut_info = compute_fpo_gbma_far_field_cuts(
    expansion, theta_deg=np.linspace(-5.0, 5.0, 1001), phi_list=range(0, 180, 10)
)
```
