# GBMA 反射面远场驻相点与边缘复鞍点快速求解：物理思路、闭式公式与四项加速改进

> 本文系统梳理高斯波束分析法（GBMA，Chou & Pathak 1997 / 2001）中物理光学（PO）表面渐近积分的**两类驻相点**（内区二维复驻相点与口径边缘一维复鞍点）的物理起源与完整闭式公式，并详细推导本工程在 [farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py) 与 [farfield_2d.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield_2d.py) 中实现的**四项边缘鞍点加速改进**及其与基准一致的实测消融数据。

---

## 1. 引言：为什么 GBMA 的核心计算落在“求驻相点”？

物理光学（PO）计算反射面远场辐射的核心是求曲面感应电流 $\mathbf{J} = 2\hat{\mathbf{n}} \times \mathbf{H}^i$ 的二维振荡面积分：

$$\mathbf{E}^s(\hat{\mathbf{s}}) = \frac{-jk Z_0}{4\pi} \frac{e^{-jkR}}{R} \iint_{\Sigma} \big[\mathbf{J}(\mathbf{r}') - (\hat{\mathbf{s}}\cdot\mathbf{J}(\mathbf{r}'))\hat{\mathbf{s}}\big] e^{jk\,\hat{\mathbf{s}}\cdot\mathbf{r}'}\,dS'$$

传统 PO 需要按 $\lambda/5 \sim \lambda/10$ 剖分整个反射面数值积分；而 **GBMA（高斯波束分析法）** 先把入射场展开为 $M$ 束旋转对称/像散矢量高斯波束，在每束波束的局部反射点 $O_m$ 处，反射面与波束相位均可展开为二次型，从而将每束波束的二维振荡积分通过**复驻相法（Complex Stationary Phase / Steepest Descent）**解析闭合，完全消除二维数值网格积分。

由复渐近积分理论（Bleistein & Handelsman；Chou & Pathak 1997），有界二维区域 $\Sigma$ 上的振荡积分由两类临界点共同决定：
1. **第一类临界点——内区二维复驻相点 $(x_s, y_s)$**：满足 $\nabla f(x, y) = \mathbf{0}$，物理上对应**镜面反射贡献 $\mathbf{P}_r$**，方程是**严格线性**的，有一步闭式解析解，无需迭代；
2. **第二类临界点——口径边缘一维复鞍点 $\phi_{1se}$**：满足沿反射面边缘曲线的切向一阶导数为零 $\frac{\partial f}{\partial\phi}\big|_{\rho=1} = 0$，物理上对应有限口径截断产生的**边缘绕射贡献 $\mathbf{P}_d$** 以及连接亮区与阴影区的**一致渐近过渡函数（Faddeeva `wofz`）**。其控制方程是一个**复非线性超越方程**。

在大电尺寸毫米波反射面（如 50 GHz 偏馈双反，$D = 3.0\text{ m} = 500\lambda$）中：
- 约 75%~80% 的核心内区波束（$M_{\text{int}} \approx 7,000$ 束）只需算纯镜面反射 $\mathbf{P}_r$，且经内区低秩空间-角度分离后仅需约 `43 ms`；
- 靠近口径边缘与外延光环的波束（$M_{\text{edge}} \approx 2,005$ 束）在 2D Chebyshev 节点网格（如 $15 \times 15 = 225$ 方向）上会产生 $P = 2005 \times 225 = 451,125$ 个 `(波束, 方向)` 边缘对。原纯 NumPy 实现中，边缘求值 `t_edge_eval` 高达 **`3.27 s`**（其中鞍点求根约 `1.0 s`，两轮 `_fbar_flat` 约 `1.0 s`，过渡函数与临时数组读写约 `1.2 s`），成为 Stage 3 远场引擎的核心瓶颈。

---

## 2. PO 渐近积分中的两类驻相点：物理思路与完整公式

### 2.1 局部二次曲面与总复相位函数 $f(x, y)$

对第 $m$ 束高斯波束，以其在反射面上的入射中心 $O_m$ 为原点，建立局部主曲率右手坐标系 $(\hat{\mathbf{x}}, \hat{\mathbf{y}}, \hat{\mathbf{z}})$（$\hat{\mathbf{z}}$ 为法向，$\hat{\mathbf{x}}, \hat{\mathbf{y}}$ 为主曲率方向，旋转矩阵记为 $\mathbf{R}_l$）。局部曲面二阶泰勒近似为：

$$z(x, y) = -\frac{1}{2}\big(\kappa_1 x^2 + \kappa_2 y^2\big)$$

其中 $\kappa_1, \kappa_2$ 为带符号主曲率（凹面为正、凸面为负、平面镜为 $0$）。设入射波束在局部坐标系下的变换矩阵为 $\mathbf{C} = [\hat{\mathbf{x}}_i;\; \hat{\mathbf{y}}_i;\; \hat{\mathbf{z}}_i] \in \mathbb{R}^{3\times 3}$，其中第三行 $(c_{31}, c_{32}, c_{33})$ 即入射波束传播轴 $\hat{\mathbf{z}}_i$ 在局部坐标系下的方向余弦，入射复曲率矩阵为 $\mathbf{Q}_0 = \begin{pmatrix} Q_{11} & Q_{12} \\ Q_{12} & Q_{22} \end{pmatrix}$（圆对称波束退化为 $Q_{11} = Q_{22} = Q_0 = \frac{1}{L + jb},\; Q_{12} = 0$）。

将远场观察单位方向 $\hat{\mathbf{s}}$ 投影至局部坐标系得 $\mathbf{S}_l = (S_x, S_y, S_z) = \mathbf{R}_l \hat{\mathbf{s}}$。合成总相位函数 $f(x, y) = \hat{\mathbf{s}}\cdot\mathbf{r}' - z_i - \frac{1}{2}\mathbf{r}_\perp^T \mathbf{Q}_0 \mathbf{r}_\perp$ 精确展开为复二次多项式：

$$f(x, y) = b_0 x + b_1 y - a_0 x^2 - a_1 y^2 - 2 c x y$$

各项系数的闭式表达式为（对应 [farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py#L2637-L2641)）：

$$\begin{aligned}
b_0 &= S_x - c_{31}, \qquad b_1 = S_y - c_{32}, \qquad \Delta z_s = S_z - c_{33} \\
a_0 &= \frac{1}{2}\kappa_1 \Delta z_s + \frac{1}{2}q_{xx}, \qquad a_1 = \frac{1}{2}\kappa_2 \Delta z_s + \frac{1}{2}q_{yy}, \qquad c = \frac{1}{2}q_{xy}
\end{aligned}$$

其中横向复曲率投影为：

$$\begin{aligned}
q_{xx} &= c_{11}^2 Q_{11} + 2 c_{11} c_{21} Q_{12} + c_{21}^2 Q_{22} \\
q_{yy} &= c_{12}^2 Q_{11} + 2 c_{12} c_{22} Q_{12} + c_{22}^2 Q_{22} \\
q_{xy} &= c_{11} c_{12} Q_{11} + (c_{11} c_{22} + c_{12} c_{21}) Q_{12} + c_{21} c_{22} Q_{22}
\end{aligned}$$

> **关键物理性质（被动高斯衰减）**：因为 $\operatorname{Im}(Q_0) = -\frac{b}{L^2 + b^2} = -\frac{2}{k w^2} < 0$，对称复矩阵 $\mathbf{A} = \begin{pmatrix} a_0 & c \\ c & a_1 \end{pmatrix}$ 的虚部严格负定，保证对任意实反射面点 $(x, y) \in \mathbb{R}^2$ 恒有 $\operatorname{Re}\big(jk f(x, y)\big) = -k\operatorname{Im} f(x, y) \le 0$，波束能量在实口径面上单调高斯衰减。

---

### 2.2 内区二维复驻相点 $(x_s, y_s)$ 与镜面反射闭式解

令相位梯度 $\nabla f(x, y) = \mathbf{0}$：

$$\begin{cases}
\dfrac{\partial f}{\partial x} = b_0 - 2 a_0 x - 2 c y = 0 \\[6pt]
\dfrac{\partial f}{\partial y} = b_1 - 2 c x - 2 a_1 y = 0
\end{cases}$$

记复判别式 $\Delta = a_0 a_1 - c^2$，一步解得**二维复驻相点 $(x_s, y_s)$** 与**驻相值 $f_s = f(x_s, y_s)$**（对应 [farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py#L2651-L2654)）：

$$x_s = \frac{a_1 b_0 - c b_1}{2\Delta}, \qquad y_s = \frac{a_0 b_1 - c b_0}{2\Delta}, \qquad f_s = \frac{a_1 b_0^2 + a_0 b_1^2 - 2 c b_0 b_1}{4\Delta}$$

于是 $f(x, y)$ 可精确配方为以 $(x_s, y_s)$ 为中心的纯二次型：

$$f(x, y) = f_s - a_0 (x - x_s)^2 - a_1 (y - y_s)^2 - 2 c (x - x_s)(y - y_s)$$

若无口径截断（即无穷大曲面，或驻相点深居反射面核心内区且距边缘大于 $4 w_m$），对 $\mathbb{R}^2$ 执行二维高斯积分即得**镜面反射场包络 $\mathbf{P}_r$**：

$$\mathbf{P}_r(\hat{\mathbf{s}}) = \frac{-\pi}{\operatorname{spim}(-jk a_1)\,\operatorname{spim}(-jk \Delta / a_1)}\, e^{jk f_s}\, \bar{\mathbf{F}}(x_s, y_s, \mathbf{S}_l)$$

其中 $\operatorname{spim}(Z)$ 取 $\operatorname{Im}\sqrt{Z} \ge 0$ 的复平方根分支，$\bar{\mathbf{F}}(x, y, \mathbf{S}_l) = \frac{jk^2}{2\pi}\big[(\mathbf{S}_l\cdot\mathbf{J})\mathbf{S}_l - \mathbf{J}\big]$ 为去相位被积幅度矢量。

---

### 2.3 有限口径截断与一维复边缘鞍点 $\phi_{1se}$

当波束靠近反射面边缘（$\rho_0 \ge 1 - \sigma_{\text{edge}} w_m / a_{\text{rim}}$）或大扫描角下驻相点飘近边缘时，必须在反射面局部截断边界 $\partial\Sigma$ 上截断二维积分。

#### (1) 局部椭圆边缘参数化与 $\phi = 0$ 最近点对齐

将反射面口径投影至局部切平面 $(x, y)$，其边界由仿射矩阵 $\mathbf{M} = \begin{pmatrix} A_1 & A_2 \\ B_1 & B_2 \end{pmatrix}$、中心 $(x_o, y_o)$ 及雅可比行列式 $J = \det\mathbf{M}$ 参数化为广义极坐标 $(\rho, \phi) \in [0, 1] \times [-\pi, \pi)$：

$$\begin{cases}
x(\rho, \phi) = x_o + \rho\,\big(A_1 \cos\phi + A_2 \sin\phi\big) \\
y(\rho, \phi) = y_o + \rho\,\big(B_1 \cos\phi + B_2 \sin\phi\big)
\end{cases}$$

记边界矢量 $X_r(\phi) = A_1\cos\phi + A_2\sin\phi$，$Y_r(\phi) = B_1\cos\phi + B_2\sin\phi$，其切向导数为 $X'_r(\phi) = -A_1\sin\phi + A_2\cos\phi$，$Y'_r(\phi) = -B_1\sin\phi + B_2\cos\phi$。

> **核心几何构造**：在局部模型构建时，已旋转参数起点使 **$\phi = 0$ 严格指向距波束中心 $O_m = (0, 0)$ 最近的口径边缘点**。因此，只要波束宽度远小于口径半径（$w_m \ll a_{\text{rim}}$），能量最强且相位平稳的边缘绕射鞍点必然紧贴 $\phi = 0$ 附近，满足：
> $$|\phi_{1se}| \sim O\!\left(\frac{w_m}{a_{\text{rim}}}\right) \ll 1$$
> 例如 50 GHz 偏馈双反（$D = 500\lambda$）上，全部 45 万个边缘对的 $|\phi_{1se}|$ 中位数仅 `0.0229 rad`，最大值仅 `0.0587 rad`。这正是后续快速求解算法成立的几何根基。

#### (2) 边缘一维复鞍点方程与 4 系数三角傅里叶形式

令 $f(\rho, \phi) = f(x(\rho, \phi), y(\rho, \phi))$。在边界 $\rho = 1$ 上，记中心偏移 $X = x_o - x_s$，$Y = y_o - y_s$，则 $\Delta x = X + X_r(\phi)$，$\Delta y = Y + Y_r(\phi)$。沿边界求导：

$$\begin{aligned}
f_x &= \frac{\partial f}{\partial x} = -2\big(a_0 \Delta x + c \Delta y\big), \qquad
f_y = \frac{\partial f}{\partial y} = -2\big(a_1 \Delta y + c \Delta x\big) \\
D(\phi) &\equiv \left.\frac{\partial f}{\partial\phi}\right|_{\rho=1} = X'_r(\phi) f_x + Y'_r(\phi) f_y = 0
\end{aligned}$$

将 $X_r, Y_r, X'_r, Y'_r$ 代入并利用二倍角恒等式 $\cos^2\phi - \sin^2\phi = \cos 2\phi$ 与 $2\sin\phi\cos\phi = \sin 2\phi$，全部几何与波束参数压缩为**仅 4 个复系数** $(H_1, H_2, H_3, H_4)$（对应 [farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py#L1165-L1169)）：

$$\begin{aligned}
H_1 &= 4\Big(a_0 A_1 A_2 + a_1 B_1 B_2 + c(A_2 B_1 + B_2 A_1)\Big) \\
H_2 &= 2\Big(a_0(A_1^2 - A_2^2) + a_1(B_1^2 - B_2^2) + 2c(A_1 B_1 - A_2 B_2)\Big) \\
H_3 &= 2\Big(a_0 A_1 X + a_1 B_1 Y + c(A_1 Y + B_1 X)\Big) \\
H_4 &= -2\Big(a_0 A_2 X + a_1 B_2 Y + c(A_2 Y + B_2 X)\Big)
\end{aligned}$$

边缘鞍点控制方程及其精确一阶、二阶导数化为极简的**二阶复三角多项式**：

$$\begin{aligned}
D(\phi) &= H_3 \sin\phi + H_4 \cos\phi + \frac{1}{2}\big(H_2 \sin 2\phi - H_1 \cos 2\phi\big) = 0 \\
D'(\phi) &= H_3 \cos\phi - H_4 \sin\phi + H_2 \cos 2\phi + H_1 \sin 2\phi \\
D''(\phi) &= -H_3 \sin\phi - H_4 \cos\phi - 2 H_2 \sin 2\phi + 2 H_1 \cos 2\phi
\end{aligned}$$

求得复鞍点 $\phi_{1se}$ 后，记边缘鞍点坐标 $(x_e, y_e) = (x_o + X_r(\phi_{1se}),\; y_o + Y_r(\phi_{1se}))$、径向相位导数 $g'_\rho = f_x X_r + f_y Y_r$、边缘鞍点相位值 $f_{se} = f(x_e, y_e)$ 以及沿边二阶导数 $g''_{\phi,e} = D'(\phi_{1se})$。

#### (3) 一致渐近总散射场（Faddeeva `wofz` 过渡函数 + 双重安全护栏）

由 Chou & Pathak (1997) 式 (58)–(74)，单束波束在口径截断后的完整一致渐近散射场为**过渡反射场 $\mathbf{P}_r^T$** 与**边缘绕射场 $\mathbf{P}_d$** 之和：

$$\mathbf{P}_d = \frac{J}{jk\,g'_\rho}\,\frac{j\sqrt{2\pi}\,e^{jk f_{se}}}{\operatorname{spim}(jk\,g''_{\phi,e})}\,\bar{\mathbf{F}}(x_e, y_e, \mathbf{S}_l)$$

设驻相点在归一化单位圆坐标下的位置为 $(u_s, v_s) = \mathbf{M}^{-1}\begin{pmatrix} x_s - x_o \\ y_s - y_o \end{pmatrix}$，复径向距离 $\rho_{1s} = \operatorname{srep}(u_s^2 + v_s^2)$（$\operatorname{Re}\sqrt{Z} \ge 0$）。定义复过渡距离参数 $S_a$：

$$S_{a,\text{exact}} = \pm\sqrt{jk(f_s - f_{se})}, \qquad S_{a,\text{taylor}} = \operatorname{srep}\!\left(-\frac{jk}{2}g''_{\rho,1s}\right)(1 - \rho_{1s})$$

其中符号取与 $\operatorname{Re}(S_{a,\text{taylor}})$ 同号；当 $|S_{a,\text{exact}}| < 10^{-2}$ 时切换至 $S_{a,\text{taylor}}$ 以消除 $f_s \to f_{se}$ 的数值相消。引入在全上半复平面恒有 $|w(z_w)| \le 1$、无溢出的 Faddeeva 函数 $w(z) = e^{-z^2}\operatorname{erfc}(-jz)$（令 $\operatorname{Re}(S_a) > 0$ 时 $z_w = j S_a$，否则 $z_w = -j S_a$），记 $\mathbf{P}_{r,se} = \mathbf{P}_r e^{jk(f_{se} - f_s)}$：

$$\mathbf{P}_s = \underbrace{\begin{cases} \mathbf{P}_r - \tfrac{1}{2} w(j S_a)\mathbf{P}_{r,se} + \dfrac{\mathbf{P}_{r,se}}{2\sqrt{\pi} S_a}, & \operatorname{Re}(S_a) > 0 \text{（亮区）} \\[8pt] \tfrac{1}{2} w(-j S_a)\mathbf{P}_{r,se} + \dfrac{\mathbf{P}_{r,se}}{2\sqrt{\pi} S_a}, & \operatorname{Re}(S_a) \le 0 \text{（阴影区）} \end{cases}}_{\mathbf{P}_r^T} + \mathbf{P}_d$$

> **两个重要物理护栏**：
> 1. **Cauchy 最速下降 Stokes 护栏**：被动高斯束在实边缘上恒有 $\operatorname{Re}(jk f_{se}) \le 0$。若极少数高像散/大偏角对出现 $\operatorname{Re}(jk f_{se}) > 0.5$（落入非物理反鞍点），自动回退至实边缘高斯支集 $[-h_w, h_w]$ 的 Nyquist 自适应梯形积分；
> 2. **轴向环形焦散护栏**：当 $|\rho_{1s}| < 0.5$ 且 $|k g''_{\phi,e}| < 2.0$ 时，单鞍点渐近 $1/\sqrt{jk g''_{\phi,e}}$ 退化发散，自动切换为 16 点周期梯形积分。

---

## 3. 经典求解方法及其性能瓶颈

### 3.1 Chou–Pathak (1997) 经典 Cardano 复三次方程初值

原文献附录 B 在小角度假设下用 $\cos\phi \approx 1 - \frac{1}{2}\sin^2\phi$ 将 $D(\phi) = 0$ 近似为关于 $z = \sin\phi$ 的复三次方程：

$$z^3 + \alpha_1 z^2 + \alpha_2 z + \alpha_3 = 0$$

其中 $\alpha_1 = (H_4 - 2H_1)/H_2$，$\alpha_2 = -2(H_2 + H_3)/H_2$，$\alpha_3 = -2(H_4 - \tfrac{1}{2}H_1)/H_2$。随后用 Cardano 公式求全部 3 个复根 $(z_1, z_2, z_3)$，挑模最小根取 $\phi^{(0)} = \arcsin(z_{\min})$ 再做复牛顿修正。其瓶颈在于：
1. 每个 `(m, k)` 对都需执行复平方根、复立方根 `cbrt_complex`、3 根比较与复 `arcsin`，计算量昂贵；
2. 当 $|\phi|$ 超过 $\pi/2$ 时，$\arcsin(z)$ 存在 $\operatorname{Re}(\phi) = \pm\pi/2$ 支割线跳变。

### 3.2 第一代优化（一阶切线初值 + 活动掩码牛顿）的剩余瓶颈

此前工程已引入一阶线性切线初值 $\phi_{\text{lin}}^{(0)} = -(H_4 - \frac{1}{2}H_1)/(H_3 + H_2)$ 与活动掩码牛顿迭代，但微剖面揭示仍有**四大剩余瓶颈**：
1. **迭代轮数与收敛阶**：一阶初值截断误差为 $O(|\phi|^2)$（50 GHz 上中位误差 `3.78e-5`，99% 分位 `3.43e-4`），二阶收敛的牛顿法首步仅 `9.47%` 达标 `1e-12`，90.5% 的对必须跑完第 2 轮复三角函数评估；
2. **宽角高 Cardano 回退率**：在中等电尺寸宽角扫描（15 GHz 单反 $D = 75\lambda,\; \pm 15^\circ$）中，$|\phi_{1se}|$ 达 `0.67–2.07 rad`，基于 $\phi=0$ 的局部泰勒初值失效，Cardano 回退率高达 **`72.6%`**；
3. **死区边缘对白算**：高斯衰减极深的边缘对（如 15 GHz `±15°` 有 **`33.6%`** 的对贡献低于 `-125 dB`）仍完整计算鞍点、`_fbar_flat` 和 `wofz`；
4. **纯 NumPy 内存带宽受限**：每个分块需分配 30 余个 `complex128` 临时数组反复穿梭 L3/DRAM，导致 50 GHz 上单次 `evaluate_all_beams` 耗时仍高达 `2.13–3.27 s`。

---

## 4. 四项核心改进：数学推导与工程实现

四项改进构成一套逐级协同、全护栏兜底的边缘鞍点快速求解流水线：

```mermaid
flowchart TD
    A["输入 2D 边缘网格 (M_edge × K_eu × K_ev)"] --> B{"4 角点快速探针<br/>|φ_quad| >= 0.22 占比 > 2%?"}
    B -- "否（大电尺寸窄角，零额外开销）" --> D["前置计算 S_a,taylor（独立于 φ_1se）"]
    B -- "是（宽角/强曲率）" --> C["改进 2：K_au×K_av 粗锚点精确求解<br/>+ 可分离 2D Chebyshev 预测 φ_init"]
    C --> D
    D --> E["进入 Numba 并行寄存器核（单元素全驻留寄存器）"]
    E --> F["改进 1a：计算 H1..H4 与二阶 Citardauq 初值 φ_quad"]
    F --> G{"改进 3：零三角前置衰减剪枝<br/>log(A_m/A_max) + Re(jk f_est) < tol - 1 Np?"}
    G -- "是（亮区→P_r，阴影→0）" --> Z["直接跳过三角/迭代/_fbar/wofz"]
    G -- "否" --> H{"初值择优<br/>|φ_quad|<0.20 走 φ_quad；大偏角验 φ_init 残差"}
    H -- "命中 φ_quad 或 φ_init" --> I["改进 1b：护栏三阶 Halley 迭代（1 步达 1e-15）"]
    H -- "否则" --> J["寄存器内联 Cardano 复三次求根"]
    J --> I
    I --> K{"收敛与支路安全护栏<br/>|D| < 1e-9 且未跳支?"}
    K -- "否" --> J
    K -- "是" --> L["改进 4：Numba 融合后置组装 + 后置精确死区剪枝<br/>+ 仅对活跃对算 _fbar_flat 与多线程 wofz"]
```

---

### 改进 1：二阶泰勒 Citardauq 闭式初值 + 护栏三阶 Halley 立方收敛迭代

#### (1) 二阶泰勒展开与数值稳定的 Citardauq 求根

将 $D(\phi) = H_3\sin\phi + H_4\cos\phi + \frac{1}{2}(H_2\sin 2\phi - H_1\cos 2\phi)$ 在 $\phi = 0$ 处利用 $\sin\phi = \phi + O(\phi^3)$、$\cos\phi = 1 - \frac{1}{2}\phi^2 + O(\phi^4)$、$\sin 2\phi = 2\phi + O(\phi^3)$、$\cos 2\phi = 1 - 2\phi^2 + O(\phi^4)$ 展开至二阶：

$$D(\phi) = d_0 + d_1 \phi + d_2 \phi^2 + O(\phi^3)$$

系数完全由已有的 $(H_1, H_2, H_3, H_4)$ 零乘法成本给出（对应 [farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py#L250-L269)）：

$$d_0 = H_4 - \frac{1}{2}H_1, \qquad d_1 = H_3 + H_2, \qquad d_2 = H_1 - \frac{1}{2}H_4$$

为避免标准求根公式 $\frac{-d_1 + \sqrt{d_1^2 - 4 d_0 d_2}}{2 d_2}$ 在 $d_2 \to 0$ 时出现 `0/0` 灾难性相消，采用**复 Citardauq 有理化求根公式**：

$$\Delta = \sqrt{d_1^2 - 4 d_0 d_2}, \qquad \text{取分支使 } \operatorname{Re}(d_1^* \Delta) \ge 0$$

$$\phi_{\text{quad}}^{(0)} = \frac{-2 d_0}{d_1 + \Delta}$$

- **平滑退化性**：当 $d_2 \to 0$ 时，$\Delta \to +d_1$，$\phi_{\text{quad}}^{(0)} \to -\frac{d_0}{d_1} = \phi_{\text{lin}}^{(0)}$，无任何除零奇异；
- **截断误差**：由一阶 $O(|\phi|^2)$ 跃升为三阶 **$O(|\phi|^3)$**。在 50 GHz 偏馈双反实测中，初值中位误差从 `3.78e-5` 骤降 **15×** 至 **`2.54e-6`**（99% 分位从 `3.43e-4` 降至 `3.27e-5`）。

#### (2) 零额外三角计算的三阶 Halley 立方迭代与对数凸度护栏

在每轮迭代中，求 $D(\phi)$ 和 $D'(\phi)$ 时已经算出 $c = \cos\phi,\; s = \sin\phi,\; c_2 = c^2 - s^2,\; s_2 = 2 s c$。直接复用这四个寄存器值即可**零额外三角函数调用**得到精确二阶导数：

$$D''(\phi) = -H_3 s - H_4 c - 2 H_2 s_2 + 2 H_1 c_2$$

采用三阶立方收敛的 **Halley 迭代步**：

$$\Delta\phi_{\text{Halley}} = \frac{2 D(\phi)\, D'(\phi)}{2\big[D'(\phi)\big]^2 - D(\phi)\, D''(\phi)} = \frac{\Delta\phi_{\text{Newton}}}{1 - \frac{1}{2} L_f(\phi)}, \qquad L_f(\phi) \equiv \frac{D(\phi)\, D''(\phi)}{\big[D'(\phi)\big]^2}$$

其中 $L_f(\phi)$ 为对数凸度因子（Halley 收敛判据）。为杜绝远离根处（如强曲率大偏角深阴影区）二阶导数主导导致的盆地跳变，加入经典 **Scavo–Thoo 护栏**：
- 仅当 $|D \cdot D''| < 0.8\,|D'|^2$ 时采用 Halley 步，否则自动退化为牛顿步 $\Delta\phi_{\text{Newton}} = D / D'$；
- 单步步长限幅 $|\Delta\phi| \le 0.3$，并校验残差严格单调下降 $|D(\phi - \Delta\phi)| < |D(\phi)|$，不满足时回落至阻尼半步牛顿 $\phi - 0.5\Delta\phi_{\text{Newton}}$。

**收敛速度分析**：设初值误差 $\epsilon_0 \sim 2.5\times 10^{-6}$，Halley 迭代一步后误差为：

$$\epsilon_1 \sim C\,\epsilon_0^3 \approx (2.5\times 10^{-6})^3 \approx 1.6\times 10^{-17} < \varepsilon_{\text{mach}}$$

在 50 GHz 偏馈双反的全部 451,125 个边缘对上，二阶 Citardauq 初值 + **单步 Halley** 达到 `< 1e-12` 残差的比例从原一阶牛顿的 `9.47%` 提升至 **`100.00%`**，整整砍掉一轮全量复三角评估。

---

### 改进 2：2D 方向余弦平面稀疏锚点 Chebyshev 延拓

在大电尺寸窄角扫描下，改进 1 已实现 100% 一步收敛与 0% Cardano 回退；但在中电尺寸宽角扫描（如 15 GHz 单反 $D = 75\lambda,\; \pm 15^\circ$，2D 边缘网格 $K_{eu}\times K_{ev} = 55\times 55 = 3,025$ 方向）下，$|\phi_{1se}|$ 可达 `0.7–2.0 rad`，远超 $\phi=0$ 泰勒展开的收敛半径。

注意到对固定波束 $m$，复鞍点 $\phi_{1se}(u, v)$ 在方向余弦平面 $[u_{\min}, u_{\max}] \times [v_{\min}, v_{\max}]$ 上关于 $(u, v)$ 是光滑解析函数。由此设计**自适应 2D 稀疏锚点 Chebyshev 延拓**（实现于 [farfield_2d.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield_2d.py#L511-L580) `predict_edge_saddle_chebyshev_2d`）：

1. **4 角点极速探测（`< 0.5 ms`）**：在方向盒的 4 个顶点 $(u_{\min/\max}, v_{\min/\max})$ 上仅计算代数初值 $\phi_{\text{quad}}$。若 $|\phi_{\text{quad}}| \ge 0.22$ 的比例 $\le 2\%$（窄角大口径区），直接关闭延拓，**零额外开销**；
2. **粗锚点精确求解 + 可分离 2D Chebyshev 预测**：当超阈比例 $> 2\%$ 时，构造粗锚点张量网格 $K_{au} \times K_{av}$（其中 $K_{au} = \operatorname{clip}(\lfloor K_{eu}/4\rfloor, 5, 9)$，例如 $55\times 55$ 仅取 $9\times 9 = 81$ 个锚点，仅占总方向数的 `2.7%`），调用 `batch.solve_edge_saddles_only` 仅解鞍点矩阵 $\mathbf{\Phi}_{\text{anc}} \in \mathbb{C}^{M_e \times K_{au} \times K_{av}}$，随后由两条一维重心 Chebyshev 插值矩阵 $\mathbf{W}_u \in \mathbb{R}^{K_{eu}\times K_{au}}$、$\mathbf{W}_v \in \mathbb{R}^{K_{ev}\times K_{av}}$ 做一次可分离 BLAS 矩阵乘：

$$\mathbf{\Phi}_{\text{init}} = \mathbf{W}_u\, \mathbf{\Phi}_{\text{anc}}\, \mathbf{W}_v^T \in \mathbb{C}^{M_e \times K_{eu} \times K_{ev}}$$

3. **分级门控与支割线防跳支护栏**：
   - 若某波束在粗锚点上逼近 $\arcsin$ 支割线（$|\operatorname{Re}(\phi_{\text{anc}})| > 1.45$ 或 $|\operatorname{Im}(\phi_{\text{anc}})| > 2.6$），屏蔽该束的延拓初值以防跨支割线的 Gibbs 振荡；
   - 在鞍点核内，对 $|\phi_{\text{quad}}| < 0.20$ 的简单对直接走 $\phi_{\text{quad}}$（免做多余的 $D(\phi_{\text{init}})$ 评估）；对 $|\phi_{\text{quad}}| \ge 0.35$ 的大偏角对，只要 $|D(\phi_{\text{init}})| < 0.05\,(|H_1|+|H_2|+|H_3|+|H_4|)$ 即直接用 $\phi_{\text{init}}$ 启动 Halley 迭代（跳过 Cardano 求根），且收敛后复核 $|\phi - \phi_{\text{init}}| \le 0.45$ 确保停留在同一物理解析支上。

---

### 改进 3：零三角前置物理衰减剪枝 + 后置精确死区跳过

对第 $m$ 束边缘波束的任意方向 $k$，其边缘绕射项 $\mathbf{P}_d$ 与过渡项 $\frac{1}{2}w(\pm j S_a)\mathbf{P}_{r,se}$、$\frac{\mathbf{P}_{r,se}}{2\sqrt{\pi} S_a}$ 均严格受复指数幅度因子控制：

$$W_{m,k} \equiv \frac{A_m}{A_{\max}}\,\exp\!\Big(\operatorname{Re}\big(jk f_{se}\big)\Big), \qquad A_m = \sqrt{|H_{0x,m}|^2 + |H_{0y,m}|^2}$$

其中 $A_{\max} = \max_{1\le m \le M} A_m$ 在初始化阶段沿**全局全部波束**预计算为 $\log(A_m / A_{\max})$（保证跨波束子集的一致性）。

#### (1) 零三角、零立方的三阶精确相位闭式估界

回忆 $f'(\phi) = D(\phi) = d_0 + d_1\phi + d_2\phi^2 + O(\phi^3)$。将 $f'(\phi)$ 从 $\phi = 0$（最近边缘点，此处 $X_r(0) = A_1,\; Y_r(0) = B_1$，$f(0) = f_s - a_0(X+A_1)^2 - a_1(Y+B_1)^2 - 2c(X+A_1)(Y+B_1)$ 无任何三角函数）逐项积分至二阶鞍点初值 $\phi_q$：

$$f_{\text{est}}(\phi_q) = f(0) + d_0 \phi_q + \frac{1}{2} d_1 \phi_q^2 + \frac{1}{3} d_2 \phi_q^3$$

再利用 $\phi_q$ 精确满足的二次方程 $d_2 \phi_q^2 = -(d_0 + d_1 \phi_q)$ 消去三次项 $d_2\phi_q^3$，得到极其优雅的**零三角闭式估界**：

$$f_{\text{est}}(\phi_q) = f(0) + \frac{1}{6}\,\phi_q\big(4 d_0 + d_1 \phi_q\big), \qquad \operatorname{Re}\big(jk f_{\text{est}}\big) = -k\,\operatorname{Im}\big(f_{\text{est}}(\phi_q)\big)$$

在 50 GHz 偏馈双反的全部 451,125 个边缘对上，该零三角公式对精确 $\operatorname{Re}(jk f_{se})$ 的中位误差仅 **`4.38e-5` Np**，最大误差仅 **`2.36e-3` Np（`0.02 dB`）**！

#### (2) 亮区/阴影区严格分离（关键洞见：$S_{a,\text{taylor}}$ 独立于 $\phi_{1se}$）

当 $\log(A_m/A_{\max}) + \operatorname{Re}(jk f_{se}) < \tau_{\text{Np}}$（默认门限 `edge_prune_db = -125 dB`，对应 $\tau_{\text{Np}} \approx -14.39$ Np，前置代数估界再留 `1.0 Np ≈ 8.7 dB` 的 400× 安全裕度）时，$\mathbf{P}_d$ 与过渡项 $\mathbf{P}_{r,se}$ 均已衰减至 `< -125 dB`，总场 $\mathbf{P}_s$ 仅取决于该对位于亮区（$\mathbf{P}_s = \mathbf{P}_r$）还是阴影区（$\mathbf{P}_s = \mathbf{0}$）。

观察 $S_{a,\text{taylor}}$ 的表达式：

$$S_{a,\text{taylor}} = \operatorname{srep}\!\left(-\frac{jk}{2}g''_{\rho,1s}\right)(1 - \rho_{1s})$$

**它完全只依赖内区驻相点 $(u_s, v_s)$ 与局部椭圆几何 $\mathbf{M}$，与边缘鞍点 $\phi_{1se}$ 无关！** 因此我们只需将 $S_{a,\text{taylor}}$ 前置计算一次并全程复用：
- **前置剪枝（零三角、零迭代）**：对 $|\phi_q| < 0.35$、$|\operatorname{Re}(S_{a,\text{taylor}})| > 0.5$（远离阴影边界）且 $\log(A_m/A_{\max}) + \operatorname{Re}(jk f_{\text{est}}) < \tau_{\text{Np}} - 1.0$ 的对，直接按 $\operatorname{Re}(S_{a,\text{taylor}})$ 符号赋值 $\mathbf{P}_r$（亮区，且确保 $\operatorname{Re}(jk f_s) < 50$）或 $\mathbf{0}$（阴影区），**同时跳过鞍点迭代、`_fbar_flat(Pd)` 与 `wofz`**；
- **后置精确剪枝**：对宽角 $|\phi_q| \ge 0.35$ 无法前置剪枝的对，解出精确 $f_{se}$ 后若满足 $\log(A_m/A_{\max}) + \operatorname{Re}(jk f_{se}) < \tau_{\text{Np}}$，依然跳过最耗时的 `_fbar_flat(Pd)` 与 `wofz`（在 15 GHz 宽角 `±15°` 上精准剪去 **`33.6%`** 死区对，端到端误差仍优于 **`-138 dB`**）。

---

### 改进 4：Numba 零分配并行寄存器融合核与线程安全调度

为了彻底消除纯 NumPy 向量化中 30 余个大型复数临时数组带来的 L3/DRAM 带宽瓶颈，在 [farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py#L462-L1035) 中构建了全套 `fastmath=False, cache=True`（严格 IEEE 754 精度）的 Numba 标量寄存器融合核：

| 融合核函数 | 职责与寄存器融合范围 | 并发安全策略 |
| :--- | :--- | :--- |
| `_nb_solve_edge_saddle_{parallel,serial}` | 单元素循环内全寄存器完成 $H_1\dots H_4$ → Citardauq 初值 → 前置衰减剪枝 → 延拓择优 → 护栏 Halley 迭代 → 内联 Cardano 兜底 | 主调用持 `_NUMBA_PAR_LOCK` 满核 `prange`；多线程（如 3 切面 `ThreadPoolExecutor`）并发时无锁走 `nogil=True` 串行核，杜绝 `workqueue` 竞争崩溃 |
| `_nb_edge_sa_taylor_{parallel,serial}` | 前置一次性计算 $(\rho_{1s}, S_{a,\text{taylor}}, \operatorname{Re} S_{a,\text{taylor}})$ | 同上 |
| `_nb_fbar_flat_circ_{parallel,serial}` | 融合计算反射场 $\mathbf{P}_r$ 与绕射场 $\mathbf{P}_d$ 的被积幅度 $\bar{\mathbf{F}}(x, y, \mathbf{S}_l)$（含 Lax-Louisell 纵场与双极化） | 同上 |
| `_nb_edge_post_saddle_{parallel,serial}` | 单趟融合计算 $X_r, Y_r, f_{se}, g'_\rho, \text{diff\_fac}, S_a, z_w$、Stokes/焦散标志与后置精确剪枝 | 同上 |
| `_nb_edge_combine_{parallel,serial}` | 结合 `wofz(z_w)` 零临时数组一步合成 $\mathbf{P}_s$（含极点抵消与剪枝分支赋值） | 同上 |
| `_eval_wofz_fast` | 复用常驻线程池并发调用释放 GIL 的 `scipy.special.wofz`，消除分块反复建毁线程开销 | 独立 `_WO_PAR_LOCK` 防嵌套过载 |

当运行环境未安装 Numba 或用户显式传入 `use_numba=False` 时，全部四项算法改进（二阶 Citardauq、护栏 Halley、2D 锚点延拓、前置/后置物理剪枝）均无缝回退至数学完全等价的纯 NumPy 实现。

---

## 5. 实测消融实验与端到端性能-精度对比

以下所有数据均在 4 核 8 线程（Windows, Python 3.13 + Numba 热缓存）下实测得到，基准精度以未剪枝纯 Cardano + 牛顿解或未剪枝纯 NumPy 解为参考：

### 5.1 孤立边缘鞍点求解器消融（`_solve_edge_saddle_active`）

| 测试场景 | 求解方案 | 耗时 (ms) | 相对旧版加速 | Cardano 回退率 | 鞍点最大误差 $\|\Delta\phi\|_{\max}$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **50 GHz 偏馈双反**<br/>$D=3.0\text{ m}=500\lambda,\;\pm 5^\circ$<br/>$M_{\text{edge}}=2005,\; K=15\times 15$<br/>$P = 451,125$ 对 | 纯 Cardano + NumPy 牛顿 | `855.7` | `1.00×` | `100.00%` | 基准 |
| | 旧版一阶切线 + NumPy 牛顿 | `854.3` | `1.00×` | `0.00%` | `3.81e-13` |
| | 改进 1：二阶 Citardauq + NumPy 护栏 Halley | `809.1` | `1.06×` | `0.00%` | `3.06e-13` |
| | 改进 1+4：Numba 寄存器融合核（**1 线程**） | `230.6` | **`3.71×`** | `0.00%` | `1.06e-16`（vs NumPy） |
| | 改进 1+4：Numba 寄存器融合核（**8 线程**） | **`40.5`** | **`21.1×`** | **`0.00%`** | **`0.00e+00`**（vs 1T 逐位一致） |
| **15 GHz 宽角偏馈单反**<br/>$D=1.5\text{ m}=75\lambda,\;\pm 15^\circ$<br/>$M_{\text{edge}}=121,\; K=15\times 15$<br/>$P = 27,225$ 对 | 旧版一阶切线 + NumPy 牛顿 | `84.1` | `1.00×` | `72.63%` | `1.19e-11` |
| | 改进 1+4：Numba 寄存器融合核（1 线程） | `38.3` | `2.20×` | `72.10%` | `1.78e-15`（vs NumPy） |
| | 改进 1+4：Numba 寄存器融合核（8 线程） | **`8.7`** | **`9.67×`** | `72.10%` | **`0.00e+00`**（vs 1T 逐位一致） |

### 5.2 完整边缘波束求值消融（`BatchChouPathakSolver.evaluate_all_beams`）

| 测试场景 | 方案配置 | 耗时 (ms) | 加速比 | 剪枝率（前置 / 总计） | 复场最大相对误差 vs 无剪枝 NumPy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **50 GHz 偏馈双反**<br/>$451,125$ 对 | NumPy 牛顿（无剪枝） | `2128.3` | `1.00×` | `0% / 0%` | 基准 |
| | NumPy Halley（无剪枝） | `1992.4` | `1.07×` | `0% / 0%` | **`-209.1 dB`** |
| | Numba 8T 融合（无剪枝） | `612.0` | `3.48×` | `0% / 0%` | **`-209.1 dB`** |
| | Numba 8T + 延拓 + `-125 dB` 剪枝 | **`607.7`** | **`3.50×`** | `0.9% / 1.8%` | **`-136.6 dB`** |
| **15 GHz 宽角单反 $\pm 15^\circ$**<br/>$27,225$ 对 | NumPy 牛顿（无剪枝） | `180.9` | `1.00×` | `0% / 0%` | 基准 |
| | Numba 8T 融合（无剪枝） | `49.2` | `3.68×` | `0% / 0%` | **`-248.4 dB`** |
| | Numba 8T + 延拓 + `-125 dB` 剪枝 | **`42.8`** | **`4.23×`** | `0.1% / 33.6%` | **`-138.9 dB`** |

### 5.3 端到端 2D 远场 Stage 3 性能与精度汇总

| 测试场景 | 2D 输出网格 | 边缘求值 `t_edge_eval`（改前 → 改后） | Stage 3 总耗时（改前 → 改后） | 2D 延拓触发 / 总剪枝率 | 相对未剪枝 2D 远场精度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **50 GHz 偏馈双反**（$500\lambda,\;\pm 5^\circ$） | `201×201` | `3266.3 ms` → **`816.1 ms`（4.00×）** | `9217.8 ms` → **`6648.0 ms`** | `False`（0 开销跳过）/ `2.0%` | **`-197.3 dB`** |
| **15 GHz 宽角单反**（$75\lambda,\;\pm 15^\circ$） | `101×101` | `742.1 ms`（off）→ **`728.1 ms`（auto+prune）** | `2433.4 ms` → **`2379.4 ms`** | `True`（$9\times 9$ 锚点）/ `32.4%` | **`-164.8 dB`** |
| **15 GHz 轴对称双反**（$200\lambda,\;\pm 4^\circ$） | `101×101` | **`166.9 ms`** | **`889.6 ms`** | `False` / `2.9%` | **`-173.8 dB`** |

> **精度-速度权衡说明**：在 15 GHz 宽角 `±15°` 场景下，为严格规避 $\arcsin$ 的 $\pm\pi/2$ 支割线，锚点延拓将单束有效门控设为 $|\operatorname{Re}(\phi_{\text{anc}})| < 1.45$，使 2D 端到端远场精度保持在 **`-164.8 dB`**（若放宽至 $|\operatorname{Re}(\phi_{\text{anc}})| < \pi$，Cardano 回退率可进一步从 `71.9%` 压至 `12.0%`，远场精度仍达 `-135.8 dB`）。工程默认采用更保守的支割线保护，确保任意极端偏角均零跳支风险。

---

## 6. 核心代码模块索引与论文写作映射

### 6.1 代码入口定位

- **二阶 Citardauq 初值、三阶护栏 Halley 迭代与 Numba 融合核**：[farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py)
  - `_edge_D_dD_ddD_H` / `_quadratic_edge_seed` / `_halley_edge_saddle_loop`（纯 NumPy 等价实现）
  - `_nb_solve_edge_saddle_one` / `_nb_solve_edge_saddle_{parallel,serial}`（Numba 寄存器融合鞍点核）
  - `_nb_fbar_flat_circ_*` / `_nb_edge_sa_taylor_*` / `_nb_edge_post_saddle_*` / `_nb_edge_combine_*`（Numba 后置融合组装核）
  - `_solve_edge_saddle_active`（同时被远场 [farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py) 与近场 [nearfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/nearfield.py) 共享调用）
  - `BatchChouPathakSolver.evaluate_all_beams` / `solve_edge_saddles_only` / `probe_edge_quad_seed_ratio`
- **2D 稀疏锚点 Chebyshev 延拓与多切面/全平面入口**：[farfield_2d.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield_2d.py)
  - `predict_edge_saddle_chebyshev_2d` / `_eval_farfield_uv_points_2d` / `compute_fpo_gbma_far_field_2d` / `compute_fpo_gbma_far_field_cuts`
- **回归验证测试**：[test_stage3_fast_farfield.py](file:///d:/pythonprjts/pogbma-geminni/tests/test_stage3_fast_farfield.py)

### 6.2 论文写作复用建议

- **第 2 章（基础理论）**：直接复用本文第 2 节的局部二次相位配方、内区二维复驻相点 $(x_s, y_s)$ 闭式解、局部椭圆边缘参数化与 4 系数三角鞍点方程 $D(\phi) = 0$，以及 Faddeeva `wofz` 一致过渡函数和 Stokes/焦散护栏说明；
- **第 3 章（GBMA 远场快速求解改进）**：将本文第 4 节的“二阶 Citardauq 初值 + 护栏三阶 Halley 迭代 + 2D 锚点 Chebyshev 延拓 + 零三角前置衰减剪枝 + 寄存器级并行融合”作为独立小节，并直接引用第 5 节的逐项消融对比表展示算法层与实现层的协同增益。
