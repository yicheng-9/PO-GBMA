# 毫米波单/多反射面天线快速 GBMA 分析：核心创新点数学推导、符号表与文献对标手册

> **文档定位**：本手册面向硕士学位论文（开题报告、正文第 2–4 章、答辩 PPT）与 IEEE 期刊论文（TAP / AWPL / OJAP）写作，系统梳理本工程中已实现并经 **TICRA GRASP SE 24.0** 与精确 PO/FPO 严格对标的**三大核心创新点**（含**单/双反射面统一的 0-CG 2D-FFT 展开框架**及 **Stage 2/3「展开端 + 远场端」双向 2D-FFT 全频域闭环**）。
>
> **写作原则**：考虑到评委与读者未必专攻高斯波束分析法（GBMA），每一项创新点均按照**「物理直觉（大学生可读）→ 经典文献与失效痛点 → 从出发点积分式开始的逐步严密推导 → 计算复杂度与消融实验 → 代码映射」**五步展开，不跳过任何关键代数步骤，且所列参考文献均附真实核实的 DOI。

---

## 目录

- [第 0 章 预备知识与全局统一符号表](#第-0-章-预备知识与全局统一符号表)
- [第 1 章 创新点一：强曲率副面无极点半平面条件高斯高阶近场闭式解与边界误差隔离](#第-1-章-创新点一强曲率副面无极点半平面条件高斯高阶近场闭式解与边界误差隔离)
- [第 2 章 创新点二：单/双反射面统一 0-CG 斜六边形 2D-FFT 矢量展开、虚拟等圆辅助面与双向 2D-FFT 闭环](#第-2-章-创新点二单双反射面统一-0-cg-斜六边形-2d-fft-矢量展开虚拟等圆辅助面与双向-2d-fft-闭环)
- [第 3 章 创新点三：零经验常数闭式物理空间带宽与大扫角跨栅瓣零混叠理论](#第-3-章-创新点三零经验常数闭式物理空间带宽与大扫角跨栅瓣零混叠理论)
- [第 4 章 权威文献全景对标矩阵与标准引用格式](#第-4-章-权威文献全景对标矩阵与标准引用格式)
- [第 5 章 盲审 / 答辩高频追问 Q&A 速查](#第-5-章-盲审--答辩高频追问-qa-速查)

---

## 第 0 章 预备知识与全局统一符号表

### 0.1 一图看懂：为什么毫米波多反射面需要 GBMA？

在毫米波波段（如 $f = 15\text{–}300\text{ GHz}$），双反射面天线（如卡塞格伦天线的副面与主面）的物理口径往往达到数百甚至数千个波长（$D/\lambda \gg 1$）。传统高频算法面临“精度与速度不可兼得”的两难：

- **物理光学法（PO）**：将反射面切成按波长缩放的极密网格（每波长约 4–10 个采样点），在每个点上算一次电磁散射并累加。在双反射面中，若副面有 $N_{\text{sub}}$ 个点、主面有 $N_{\text{main}}$ 个点，计算“副面打主面”的近场交互需要 $O(N_{\text{sub}} N_{\text{main}})$ 次运算（例如 GRASP 在 15 GHz 下需 $3{,}774 \times 29{,}257 \approx 1.1 \times 10^8$ 次点对运算）；频率翻倍，计算量暴涨 $16\times$（$O(f^4)$）！
- **弹跳射线法（SBR / GO-PO）**：把电磁波当成无限细的“几何光射线”追踪，速度极快，但它完全丢掉了副面有限口径边缘产生的**绕射波纹**，在中等电尺寸副面或低副瓣设计中误差显著。
- **高斯波束分析法（GBMA）**：把入射波拆解成有限束“横截面呈高斯钟形分布的细光束（Gaussian Beams, GB）”。神奇的是：**单束高斯波束打在光滑带边曲面上产生的物理光学面积分，竟然可以直接写出解析闭式解（无需逐点数值积分！）**。这样就把原本几十万个网格点上的面积分，压缩成几百到几千束波束的解析累加！

```mermaid
flowchart LR
    Feed["馈源辐射场\n(CSP / 任意 3D 矢量场)"] -->|"双反 Stage 1: 双极化切向 J 展开\n(创新点一: 光环/测试域解耦)"| SubGB["副面高斯波束群\nM_sub ≈ 253–277 束"]
    SubGB -->|"创新点一: Zero-Pole HP-HO-NF\n无极点高阶近场解析散射"| NF["副面散射近场\n(含边缘绕射波纹)"]
    NF -->|"创新点二: 自适应方位 FFT\n+ 0-CG 斜六边形 2D-FFT\n创新点三: 物理带宽封顶"| MainGB["主面均匀斜六边形波束群\n(单反/双反共享同一数据结构)"]
    Feed -->|"单反直连 (创新点二统一框架):\n0-CG 斜六边形 2D-FFT 双极化展开\n(3.5–3.9 ms，兼容任意偏馈/交叉极化)"| MainGB
    MainGB -->|"Stage 3 统一高速远场引擎:\n内区 QR 低秩 + 零 Cardano 鞍点\n+ 并行 1D-NUFFT / 居中斜六边形 2D-FFT"| FF["任意大扫角 1D/多切面\n与 2D 全平面立体方向图"]
```

### 0.2 四条必须先认清的数学与物理约定

为了保证正文所有公式符号完全自洽，同时与商业标杆软件 **TICRA GRASP** 及本工程代码逐位一致，全篇采用如下四条基础约定：

1. **谐波时间因子**：采用工程惯例 $e^{+j\omega t}$，因此向外传播的球面波相位因子为 $e^{-jkr}/r$，自由空间波数 $k = 2\pi/\lambda$。
2. **TICRA 归一化场单位（$\text{watt}^{1/2}$）**：遵循 GRASP Technical Description §4.1，将电场 $\mathbf{E}$ 与磁场 $\mathbf{H}$ 归一化至同一量纲，使自由空间波阻抗 $\eta_0$ 吸收进场定义中，馈源总辐射功率归一化为 $4\pi\text{ W}$。此时远场增益与方向性系数满足 $D(\theta, \phi) = |\mathbf{E}_{\text{far}}(\theta, \phi)|^2$（单位：$\text{dBi} = 10\log_{10} D$）。
3. **三维旁轴高斯波束及其复曲率矩阵**：沿局部轴 $\hat{\mathbf{z}}_i$ 传播的一束圆对称高斯波束，在横截面坐标 $\boldsymbol{\xi} = (x_i, y_i)^T$、轴向传播距离 $z_i$ 处的磁场形式为：
   $$\mathbf{H}^{\text{inc}}(x_i, y_i, z_i) = \mathbf{H}_0 \cdot \frac{L_0 + j b}{L_0 + z_i + j b} \exp\!\left(-j k z_i - \frac{j k}{2} Q^i(z_i)(x_i^2 + y_i^2)\right)$$
   其中复曲率参数定义为：
   $$Q^i(z_i) = \frac{1}{L_0 + z_i + j b} = \underbrace{\frac{1}{R(z_i)}}_{\text{波前曲率（实部）}} - j\,\underbrace{\frac{2}{k w^2(z_i)}}_{\text{高斯光斑衰减（虚部）}}$$
   - **本科生直觉**：把 $Q^i$ 拆成实部和虚部来看，实部 $1/R$ 决定“波面像多大的球面一样弯曲”，虚部 $-2/(kw^2)$ 乘以 $-jk/2$ 恰好等于实数衰减 $-r_\perp^2 / w^2$，即经典的横截面高斯钟形包络 $\exp\bigl(-(x_i^2+y_i^2)/w^2\bigr)$！其中 $w$ 就是场幅值跌落到 $1/e$ 处的**光斑半径**，$b = \frac{1}{2} k w_0^2$ 是瑞利长度。
4. **Faddeeva 函数 $W(z)$ 的“神性质”**：
   $$W(z) \triangleq e^{-z^2}\operatorname{erfc}(-j z) = \frac{2}{\sqrt{\pi}} e^{-z^2} \int_{-jz}^{\infty} e^{-t^2}\,dt$$
   在复变函数中，有一个极重要的定理：**$W(z)$ 在整个闭上半复平面 $\operatorname{Im}(z) \ge 0$ 上严格解析且没有任何零点（即 $W(z) \neq 0,\ \forall \operatorname{Im}(z) \ge 0$）**。创新点一的“彻底消灭虚假极点”正是建立在这条定理之上！

### 0.3 全局统一符号表（Master Symbol Table）

| 符号 | 物理含义与单位 | 符号 | 物理含义与单位 |
| :--- | :--- | :--- | :--- |
| $k, \lambda$ | 自由空间波数 $k=2\pi/\lambda$ ($\text{rad/m}$) 与波长 ($\text{m}$) | $\mathbf{r}, \mathbf{r}'$ | 观察点位置矢量与反射面源点位置矢量 ($\text{m}$) |
| $\mathbf{J}_s = 2\hat{\mathbf{n}}\times\mathbf{H}^{\text{inc}}$ | 物理光学表面感应电流 ($\text{watt}^{1/2}$) | $\hat{\mathbf{n}}$ | 反射面外法向单位矢量 |
| $\mathbf{O}_m, \hat{\mathbf{s}}_m$ | 第 $m$ 束高斯波束在反射面上的入射点与传播方向 | $w_{\text{spot}}, b$ | 波束在反射面处光斑半径 ($\text{m}$) 与瑞利参数 $b$ ($\text{m}$) |
| $Q^i(z_i), \mathbf{Q}_0$ | 入射高斯波束复曲率标量 / $2\times 2$ 复曲率矩阵 ($\text{m}^{-1}$) | $\mathbf{C} = [c_{ij}]$ | 局部主曲率坐标系 $(x,y,z)$ 到波束坐标系 $(x_i,y_i,z_i)$ 的旋转矩阵 |
| $\kappa_1, \kappa_2$ | 反射面在波束入射点 $\mathbf{O}_m$ 处的两个主曲率 ($\text{m}^{-1}$) | $z_3(x,y), z_4(x,y)$ | 局部曲面泰勒展开的三阶与四阶高度余项 ($\text{m}$) |
| $R(x,y), r_m$ | 观察点到面元 $(x,y,z_p)$ 及到波束中心 $\mathbf{O}_m$ 的距离 ($\text{m}$) | $\hat{\mathbf{u}}=(u_x,u_y,u_z)$ | 从波束中心指向观察点的局部单位方向矢量 |
| $\tilde{f}(x,y), \tilde{f}_2(x,y)$ | 剥离 $e^{-jkr_m}$ 后的精确复相位函数与二阶截断相位 ($\text{m}$) | $(x_s, y_s), \tilde{f}_s$ | 二阶复相位驻相点（复鞍点）坐标与鞍点复相位值 |
| $a_0, a_1, c, d$ | 二阶复相位二次型系数，$d = a_0 a_1 - c^2$ | $\mathbf{\Sigma}$ | 2D 复高斯核的等效协方差矩阵 $\mathbf{\Sigma} = \frac{1}{2jkd}\begin{pmatrix}a_1 & -c\\-c & a_0\end{pmatrix}$ |
| $(x_e, y_e), \tilde{f}_{se}$ | 反射面椭圆边缘上的复绕射鞍点坐标与复相位值 | $S_a$ | 一致渐近过渡参数 $S_a = \pm\sqrt{jk(\tilde{f}_s - \tilde{f}_{se})}$ |
| $W(z)$ | Faddeeva 复误差函数 $e^{-z^2}\operatorname{erfc}(-jz)$ | $\mathbf{l}, \mathbf{v}, \sigma_u^2, \mathbf{P}_\perp$ | 边缘外法向、条件回归矢量、法向方差与正交协方差矩阵 |
| $dx, \alpha$ | 六边形波束晶格相邻间距 ($\text{m}$) 与重叠比 $\alpha = dx / w_{\text{spot}}$ | $\mathbf{G}_1$ | 六边形晶格最短倒格矢，$|\mathbf{G}_1| = 4\pi/(\sqrt{3}\,dx)$ |
| $A_{\text{3D}}, A_{\text{2D}}$ | 弯曲主面精确 3D 展开算子与口径 2D 平坦卷积核 | $\delta z_{\text{curv}}, w/F$ | 主面相对切平面的曲率矢高 $\Delta\rho^2/(4F)$ 与有限光斑无量纲比 |
| $\theta_{\text{geo,max}}$ | 弯曲主面上副面散射场的精确几何横向空间带宽上限 ($^\circ$) | $\theta_{\text{nyq,req}}$ | 泊松求和零经验常数 1D 采样截止角 ($^\circ$) |
| $\varepsilon_{\text{tol}}$ | 物理带宽边缘允许的寄生混叠边带幅值容差（如 $-35\text{ dB}$） | $\theta_{\text{obs}}$ | 远场方向图观测扫角 ($^\circ$) |
| $s_w, w_{\min}$ | 单反 0-CG 光斑尺度因子（默认 $0.58$）与 Chou-2001 下界 $\sqrt{4d_f/k}$ | $(u, v)$ | 远场方向余弦平面坐标 $u=\sin\theta\cos\phi,\ v=\sin\theta\sin\phi$ |
| $r_p, r_q$ | 居中 $4\times$ 零填充斜六边形 2D-FFT 远场浮点频谱索引 | $P_z(\ell), \phi^{(0)}$ | 第 $\ell$ 个内区低秩模态的 Jacobi–Anger 轴向阶数与边缘鞍点切线初值 |

---

## 第 1 章 创新点一：强曲率副面无极点半平面条件高斯高阶近场闭式解与边界误差隔离

> **一句话直觉**：
> 经典 Chou–Pathak (1997) 公式假设“每个光斑下面的反射面像一块很平的碗底（二阶二次曲面），并且光斑内波面不畸变”。打在平缓大主面上这很准，但打在**又小又弯的凸双曲面副面**上就会丢掉 3/4 阶像差与不对称边缘效应；如果强行给截断光斑做高阶修正，常规做法会在分母里除以“镜面波+边缘波”的干涉和，每逢两者相消为零时结果就会除零爆炸。**我们的核心突破在于：把积分精准拆成“分母恒为 1 的全平面项”与“分母只含上半平面 Faddeeva 函数 $W(\pm j S_a)$ 的边缘尾项”，借助复变函数定理彻底消灭极点，再把副面展开的拟合域与光环域解耦，精度直接暴涨 +27 dB（同极化）与 +31 dB（交叉极化）！**

### 1.1 文献基准与失效机理剖析

经典单束高斯波束散射闭式解由 **Chou & Pathak (1997)** [*Radio Science*, `10.1029/97RS00713`] 提出，并在 **Chou, Pathak & Burkholder (2001)** [*IEEE TAP*, `10.1109/8.931145`] 中用于电大单反射面分析。将其直接应用于双反射面中的**强曲率凸双曲面副面**（以 15 GHz 卡塞格伦双反为例：$D_{\text{sub}} = 43.2\lambda$，顶点曲率半径仅 $R_{\text{sub}} \approx 62.5\lambda$）近场计算时，存在四重误差源：

1. **曲面局部截断误差**：原文式 (2) 仅将曲面展开到二阶 $z_p \approx -\frac{1}{2}(\kappa_1 x^2 + \kappa_2 y^2)$，忽略了高曲率副面的三阶（彗差类）与四阶（球差类）高度项 $z_3, z_4$ 及对应法向修正 $-\nabla(z_3 + z_4)$；
2. **近场菲涅耳球面波高阶误差**：副面到主面是有限距离近场（$r_m \approx 5\text{–}7\text{ m}$），球面距离 $R(x,y)$ 存在不可忽略的三、四阶泰勒残差 $R_3, R_4$；
3. **截断边缘波束的不对称奇次矩与极点崩溃**：在副面边缘和口径外光环处，光斑被反射面物理边界截掉一半。原本在全平面上积分为零的奇次相位项 $\langle x^3 \rangle_{\text{full}} = 0$，在半平面上变成巨大的非零数 $\langle x^3 \rangle_{\text{half}} \neq 0$！如果按教科书直接对截断积分归一化因子 $I_0 = 1 - \frac{1}{2}e^{-S_a^2}W(j S_a)$ 取条件期望，在主面径向扫过每一个镜面波与边缘波相消干涉零点（$I_0 \to 0$）时，公式都会出现**虚假极点**，使插值曲线剧烈震荡（吉布斯效应）；
4. **Stage 1 边界龙格（Runge）振铃**：副面最小二乘展开时，若将测试点延伸到物理口径之外的无支撑区（如 `1.20 * theta_rim`），最小二乘矩阵会被迫在边缘制造正负剧烈震荡的波束系数，使主面近场激发大量虚假高次方位谐波。

---

### 1.2 从精确近场物理光学（PO）面积分出发

考虑第 $m$ 束入射高斯波束在副面入射点 $\mathbf{O}_m$ 处的局部主曲率直角坐标系 $(x, y, z)$（原点位于 $\mathbf{O}_m$，$z$ 轴沿外法向 $\hat{\mathbf{n}}_m$，$x, y$ 轴沿两个主曲率方向）。在任意近场观察点 $\mathbf{r}_l = (x_m, y_m, z_m)$（距离 $r_m = |\mathbf{r}_l|$，单位方向 $\hat{\mathbf{u}} = \mathbf{r}_l / r_m$）处，根据精确物理光学近场辐射公式（GRASP §4.2.1.2 式 4.99–4.100），剥离中心球面波因子 $e^{-j k r_m}$ 后的慢变散射磁场（电场同理）面积分为：
$$\mathbf{P}_s(\mathbf{r}_l) = \iint_{\Sigma_{\text{sub}}} \overline{\mathbf{F}}(x, y)\, e^{j k \tilde{f}(x, y)}\, dx\, dy \tag{1.1}$$
其中：
- 慢变矢量幅度核（含近场 $1/(jkR)$ 感应项及精确曲面法向 $\mathbf{n} = (\kappa_1 x - \partial_x(z_3+z_4),\ \kappa_2 y - \partial_y(z_3+z_4),\ 1)^T$）：
  $$\overline{\mathbf{F}}_H(x, y) = -\frac{j k}{2\pi R}\left(1 + \frac{1}{j k R}\right)\hat{\mathbf{R}}\times\bigl(2\mathbf{n}\times\mathbf{H}_{\text{env}}^{\text{inc}}(x, y)\bigr) \tag{1.2}$$
  这里已将面元雅可比 $\sqrt{1 + z_x^2 + z_y^2}$ 与单位法向分母精准抵消，并包含旁轴波束的纵向磁场分量 $H_{z_i} = -\mathbf{Q}^i(z_i)\boldsymbol{\xi}\cdot \mathbf{H}_t$（保证满足 $\nabla\cdot\mathbf{H}=0$，对交叉极化至关重要）。
- 精确总复相位函数：
  $$\tilde{f}(x, y) = -\bigl(R(x, y) - r_m\bigr) - z_i(x, y) - \frac{1}{2}\boldsymbol{\xi}^T \mathbf{Q}^i(z_i)\boldsymbol{\xi} \tag{1.3}$$
  其中 $(x_i, y_i, z_i)^T = \mathbf{C}(x, y, z_p)^T$ 是从表面局部坐标旋转到入射波束坐标的映射。

---

### 1.3 四阶精确相位展开（曲面 + 有限距菲涅耳 + 波束演进）

将式 (1.3) 中的三部分分别精确展开到 $(x, y)$ 的四阶项：

1. **反射面局部四阶高度展开**：
   $$z_p(x, y) = \underbrace{-\frac{1}{2}(\kappa_1 x^2 + \kappa_2 y^2)}_{z_2(x,y)} + \underbrace{\sum_{p+q=3} c_{pq}^{(s)} x^p y^q}_{z_3(x,y)} + \underbrace{\sum_{p+q=4} c_{pq}^{(s)} x^p y^q}_{z_4(x,y)} \tag{1.4}$$
2. **有限距近场距离 $R(x, y)$ 的四阶菲涅耳展开**：
   记面元位矢 $\boldsymbol{\rho} = (x, y, z_p)^T$，则：
   $$R(x, y) = |\mathbf{r}_l - \boldsymbol{\rho}| = r_m \sqrt{1 - \frac{2\hat{\mathbf{u}}\cdot\boldsymbol{\rho}}{r_m} + \frac{|\boldsymbol{\rho}|^2}{r_m^2}}$$
   利用本科微积分二项式展开 $\sqrt{1 + \epsilon} = 1 + \frac{1}{2}\epsilon - \frac{1}{8}\epsilon^2 + \frac{1}{16}\epsilon^3 - \frac{5}{128}\epsilon^4 + \cdots$，代入 $z_p = z_2 + z_3 + z_4$ 并按 $(x, y)$ 齐次阶数合并，立即得到：
   $$-\bigl(R(x, y) - r_m\bigr) = (u_x x + u_y y) + u_z z_2 - \frac{x^2 + y^2 - (u_x x + u_y y)^2}{2 r_m} + u_z(z_3 + z_4) - R_3(x, y) - R_4(x, y) \tag{1.5}$$
   其中三、四阶近场菲涅耳残差（$-R_3, -R_4$）完全由 $(u_x, u_y, u_z, r_m, \kappa_1, \kappa_2)$ 闭式给出。
3. **波束轴向复曲率演进与非旁轴修正**：
   沿着入射波束轴 $z_i = c_{31}x + c_{32}y + c_{33}z_p$，复曲率矩阵的精确级数演进为：
   $$\mathbf{Q}^i(z_i) = \bigl(\mathbf{Q}_0^{-1} + z_i \mathbf{I}\bigr)^{-1} = \mathbf{Q}_0 - z_i \mathbf{Q}_0^2 + z_i^2 \mathbf{Q}_0^3 - \cdots \tag{1.6}$$
   代入 $-\frac{1}{2}\boldsymbol{\xi}^T \mathbf{Q}^i(z_i)\boldsymbol{\xi}$，并计入真实 Helmholtz / 复源点（CSP）波前的非旁轴四阶实相位项 $+\frac{1}{8}(\boldsymbol{\xi}_1^T\mathbf{Q}_0\boldsymbol{\xi}_1)(\boldsymbol{\xi}_1^T\mathbf{Q}_0^2\boldsymbol{\xi}_1)$（保证在聚焦抛物面上高阶像差精确抵消至 $10^{-16}$），把全部与 $(x, y)$ 同次幂的系数合并，总相位精准写成：
   $$\tilde{f}(x, y) = \underbrace{b_0 x + b_1 y - a_0 x^2 - 2 c x y - a_1 y^2}_{\tilde{f}_2(x, y)\text{（经典二阶相位）}} + \underbrace{\sum_{p+q=3} d_{pq} x^p y^q}_{f_3(x, y)\text{（总三阶相位）}} + \underbrace{\sum_{p+q=4} d_{pq} x^p y^q}_{f_4(x, y)\text{（总四阶相位）}} \tag{1.7}$$
   其中二阶系数显式为：
   $$b_0 = u_x - c_{31},\qquad b_1 = u_y - c_{32}$$
   $$a_0 = \frac{u_z - c_{33}}{2}\kappa_1 + \frac{1 - u_x^2}{2 r_m} + \frac{1}{2}q_{xx},\qquad a_1 = \frac{u_z - c_{33}}{2}\kappa_2 + \frac{1 - u_y^2}{2 r_m} + \frac{1}{2}q_{yy},\qquad c = c_0 - \frac{u_x u_y}{2 r_m} \tag{1.8}$$

---

### 1.4 复高斯配方与经典零阶解（极点问题的根源）

对二阶相位 $\tilde{f}_2(x, y)$ 做**中学代数就能看懂的二元配方**：令一阶导数为零求驻相点（复鞍点） $(x_s, y_s)$：
$$d \triangleq a_0 a_1 - c^2, \qquad x_s = \frac{a_1 b_0 - c b_1}{2 d}, \qquad y_s = \frac{a_0 b_1 - c b_0}{2 d}, \qquad \tilde{f}_s = \frac{a_1 b_0^2 + a_0 b_1^2 - 2 c b_0 b_1}{4 d} \tag{1.9}$$
引入以复鞍点为原点的偏移矢量 $\mathbf{t} = (t_x, t_y)^T \triangleq (x - x_s,\ y - y_s)^T$，于是二阶指数核瞬间化为一个标准的**二维复高斯概率密度核**：
$$e^{j k \tilde{f}_2(x, y)} = e^{j k \tilde{f}_s}\,\exp\!\left(-\frac{1}{2}\mathbf{t}^T \mathbf{\Sigma}^{-1}\mathbf{t}\right) \tag{1.10}$$
其中等效二维复协方差矩阵 $\mathbf{\Sigma}$ 显式为：
$$\mathbf{\Sigma}^{-1} = 2 j k \begin{pmatrix} a_0 & c \\ c & a_1 \end{pmatrix} \quad \Longrightarrow \quad \mathbf{\Sigma} = \begin{pmatrix} v_x & v_{xy} \\ v_{xy} & v_y \end{pmatrix} = \frac{1}{2 j k d} \begin{pmatrix} a_1 & -c \\ -c & a_0 \end{pmatrix} \tag{1.11}$$

在经典 **Chou & Pathak (1997)** 零阶公式中，忽略 $f_3 + f_4$、冻结幅度核，将有限椭圆口径 $\Sigma_{\text{sub}}$（参数化为 $x = x_o + A_1\cos\phi + A_2\sin\phi,\ y = y_o + B_1\cos\phi + B_2\sin\phi$）上的积分表达为一致渐近形式：
$$\mathbf{P}_s^{(0)} = \begin{cases} \mathbf{P}_r^{(0)} - \frac{1}{2}W(j S_a)\mathbf{P}_{r,se} + \frac{1}{2\sqrt{\pi} S_a}\mathbf{P}_{r,se} + \mathbf{P}_d^{(0)}, & \operatorname{Re}(S_a) > 0\text{（照亮区）} \\[6pt] +\frac{1}{2}W(-j S_a)\mathbf{P}_{r,se} + \frac{1}{2\sqrt{\pi} S_a}\mathbf{P}_{r,se} + \mathbf{P}_d^{(0)}, & \operatorname{Re}(S_a) \le 0\text{（阴影区）} \end{cases} \tag{1.12}$$
其中：
- $\mathbf{P}_r^{(0)} = \overline{\mathbf{F}}(x_s, y_s)\,\frac{-\pi}{w_1 w_2}e^{j k \tilde{f}_s}$ 是全平面高斯积分（镜面反射项），$w_1 = \operatorname{spim}(-j k a_1),\ w_2 = \operatorname{spim}(-j k d / a_1)$；
- $\mathbf{P}_{r,se} = \mathbf{P}_r^{(0)} e^{j k(\tilde{f}_{se} - \tilde{f}_s)}$ 是把镜面项重缩放至边缘复鞍点 $(x_e, y_e)$ 处相位的值；
- $\mathbf{P}_d^{(0)}$ 是边缘绕射鞍点项；
- 过渡参数 $S_a = \pm\sqrt{j k (\tilde{f}_s - \tilde{f}_{se})}$（符号与近边缘泰勒展开一致），当 $S_a \to 0$ 时 $\frac{1}{2\sqrt{\pi}S_a}\mathbf{P}_{r,se}$ 与 $\mathbf{P}_d^{(0)}$ 中的一阶极点严格相消。

> **为什么传统高阶修正会崩溃？**
> 在照亮区（$\operatorname{Re}(S_a)>0$），式 (1.12) 的前两项合并为 $\mathbf{P}_r^{(0)}\cdot\bigl[1 - \frac{1}{2}e^{-S_a^2}W(j S_a)\bigr] \equiv \mathbf{P}_r^{(0)}\cdot I_0(S_a)$。如果我们直接把整个截断盘上的高阶期望写成 $\mathbb{E}_{\text{disk}}[\cdot] = \frac{\text{分子}}{I_0(S_a)}$，由于复数 $1$ 和复数 $\frac{1}{2}e^{-S_a^2}W(j S_a)$ 具有不同相位，当两者反相且等幅时就会出现 **$I_0(S_a) = 0$（镜面波与边缘绕射波相消干涉零点）**！于是分子非零、分母为零，直接炸出虚假奇点！

---

### 1.5 核心突破：无极点加性尾部分解（`Zero-Pole HP-HO-NF`）

观察式 (1.12) 的几何本质：任何被直线/椭圆边界截断的积分 $\iint_{\text{盘内}}$，都可以严格写成**“整个无穷平面积分”减去“盘外尾区积分”**：
$$\iint_{\text{盘内}} (\cdots)\,dx\,dy = \underbrace{\iint_{\mathbb{R}^2} (\cdots)\,dx\,dy}_{\text{全平面镜面项 }\mathbf{P}_r^{\text{HO}}\text{（分母}\equiv 1\text{）}} - \underbrace{\iint_{\text{盘外}} (\cdots)\,dx\,dy}_{\text{半平面尾项 }\mathbf{P}_{\text{tail}}^{\text{HO}}\text{（分母仅含 }W(\pm j S_a)\text{）}} \tag{1.13}$$
由于两个积分分别做各自的归一化累积量展开：
- 全平面项的归一化分母恒等于 **$1$**；
- 盘外尾项（及阴影区盘内项）的归一化分母只包含 **$W(\pm j S_a)$**，且根据 $\operatorname{Re}(S_a)$ 符号取 $z_W = +j S_a$（当 $\operatorname{Re}(S_a)>0$）或 $z_W = -j S_a$（当 $\operatorname{Re}(S_a)\le 0$），**永远满足 $\operatorname{Im}(z_W) = |\operatorname{Re}(S_a)| \ge 0$**！由第 0.2 节的复变函数定理，**$W(z_W)$ 在整个复平面上绝不可能为零——虚假极点在数学上被根除！**

下面分别推导这两项的闭式表达式：

#### (A) 全平面镜面高阶项 $\mathbf{P}_r^{\text{HO}}$（Wick 定理 + 2 阶累积量 + 4 点拉普拉斯）

在全平面复高斯分布 $\mathbf{t} \sim \mathcal{N}_{\mathbb{C}}(\mathbf{0}, \mathbf{\Sigma})$ 下，高阶相位扰动 $\delta f = f_3 + f_4$ 的期望值由**累积量展开（Cumulant Expansion）**给出（本科概率论：$\ln \mathbb{E}[e^{j k X}] = j k \mathbb{E}[X] - \frac{k^2}{2}\operatorname{Var}(X) + \cdots$）：
$$\mathbb{E}_{\text{full}}\!\left[e^{j k(f_3 + f_4)}\right] \approx \exp\!\left(j k\bigl(\mathbb{E}_0[f_3] + \mathbb{E}_0[f_4]\bigr) - \frac{k^2}{2}\operatorname{Var}_0(f_3)\right) \tag{1.14}$$
由于 $\mathbf{t}$ 是零均值高斯随机矢量，利用 **Wick 定理**（偶数阶高斯矩 = 所有两两配对协方差之和，奇数阶中心矩 = 0），将 $x = x_s + t_x,\ y = y_s + t_y$ 二项式展开，立刻写出全部 3 阶与 4 阶精确期望（如）：
$$\mathbb{E}_0[x^3] = x_s^3 + 3 x_s v_x, \qquad \mathbb{E}_0[x^2 y] = x_s^2 y_s + y_s v_x + 2 x_s v_{xy}$$
$$\mathbb{E}_0[x^4] = x_s^4 + 6 x_s^2 v_x + 3 v_x^2, \qquad \mathbb{E}_0[x^2 y^2] = x_s^2 y_s^2 + y_s^2 v_x + 4 x_s y_s v_{xy} + x_s^2 v_y + (v_x v_y + 2 v_{xy}^2) \tag{1.15}$$
同样由 Wick 6 阶配对精确得到三阶相位方差 $\operatorname{Var}_0(f_3) = \sigma_{\text{lin}}^2 + \sigma_{\text{quad}}^2 + \sigma_{\text{cub}}^2 + 2\nabla f_3(\mathbf{x}_s)\cdot\operatorname{Cov}_0(\mathbf{t}, f_{3,\text{cub}})$。

此外，计及被积幅度核 $\overline{\mathbf{F}}(x, y)$ 在复鞍点周围的二阶曲率变化（二元泰勒展开到二阶并取高斯期望 $\mathbb{E}_0[\mathbf{t}\mathbf{t}^T] = \mathbf{\Sigma}$）及幅度梯度与三阶相位的交叉协方差：
$$\mathbf{P}_r^{\text{HO}} = \left[\mathbf{P}_r^{(0)} + \frac{1}{2}\bigl(v_x \overline{\mathbf{F}}_{xx} + 2 v_{xy}\overline{\mathbf{F}}_{xy} + v_y \overline{\mathbf{F}}_{yy}\bigr)R_{\text{fac}} + j k\,\bigl(\operatorname{Cov}_0(t_x, f_3)\overline{\mathbf{F}}_x + \operatorname{Cov}_0(t_y, f_3)\overline{\mathbf{F}}_y\bigr)R_{\text{fac}}\right]\exp\!\left(j k\mathbb{E}_0[f_3+f_4] - \frac{k^2}{2}\operatorname{Var}_0(f_3)\right) \tag{1.16}$$
其中 $\overline{\mathbf{F}}_{xx}, \overline{\mathbf{F}}_{yy}, \overline{\mathbf{F}}_x, \overline{\mathbf{F}}_y$ 仅通过 4 点中心差分（步长 $h = 10^{-4}w$，复用已知中心点 $\overline{\mathbf{F}}(x_s, y_s)$）一次性求得。

#### (B) 无极点半平面尾项 $\mathbf{P}_{\text{tail}}^{\text{HO}}$（条件正交分解 + 分部积分手推 1–4 阶截断矩）

在边缘绕射鞍点 $(x_e, y_e)$ 处，将局部椭圆边界线性化为半平面，其由椭圆定向行列式 $\det\mathbf{M} = A_1 B_2 - A_2 B_1$ 唯一锁定符号的**外法向矢量**为：
$$\mathbf{l} = \operatorname{sgn}(\det\mathbf{M})\begin{pmatrix} Y_{\phi,e} \\ -X_{\phi,e} \end{pmatrix}, \qquad \begin{pmatrix} X_{\phi,e} \\ Y_{\phi,e} \end{pmatrix} = \begin{pmatrix} -A_1\sin\phi_e + A_2\cos\phi_e \\ -B_1\sin\phi_e + B_2\cos\phi_e \end{pmatrix} \tag{1.17}$$
沿外法向定义一维标量投影 $u \triangleq \mathbf{l}^T \mathbf{t}$。这是多元正态分布里最经典的一步——**施密特/条件正交分解**：
$$\sigma_u^2 \triangleq \mathbf{l}^T \mathbf{\Sigma} \mathbf{l}, \qquad \mathbf{v} \triangleq \frac{\mathbf{\Sigma}\mathbf{l}}{\sigma_u^2}, \qquad \mathbf{P}_\perp \triangleq \mathbf{\Sigma} - \sigma_u^2 \mathbf{v}\mathbf{v}^T \tag{1.18}$$
把二维随机矢量 $\mathbf{t}$ 拆成相互独立的两个部分：
$$\mathbf{t} = \mathbf{v}\,u + \mathbf{t}_\perp, \qquad \text{其中 } \mathbf{t}_\perp \sim \mathcal{N}_{\mathbb{C}}(\mathbf{0}, \mathbf{P}_\perp)\ \text{严格独立于 } u\text{（因为 }\operatorname{Cov}(\mathbf{t}_\perp, u) = \mathbf{\Sigma}\mathbf{l} - \sigma_u^2\mathbf{v} \equiv \mathbf{0}\text{）!} \tag{1.19}$$
这一分解的威力在于：**半平面截断条件 $\{u > u_e\}$（照亮区盘外）或 $\{u < u_e\}$（阴影区盘内）只作用在一维标量 $u$ 上，横向分量 $\mathbf{t}_\perp$ 仍然是完全无截断的零均值高斯分布！**

记主支平方根 $s_u \triangleq \operatorname{srep}(2\sigma_u^2)$（恒有 $\operatorname{Re}(s_u) > 0$），则半平面截断边界坐标为 $u_e = S_a s_u$。对一维截断高斯密度 $p(u) \propto \exp(-u^2/(2\sigma_u^2))$ 在 $[u_e, +\infty)$（或 $(-\infty, u_e]$）上直接用**大一微积分的分部积分法**，立得精确闭式归一化比：
$$r_1 \triangleq \mathbb{E}_{\text{tail}}[u] = \frac{\int_{u_e}^{\infty} u\, e^{-u^2/(2\sigma_u^2)}\,du}{\int_{u_e}^{\infty} e^{-u^2/(2\sigma_u^2)}\,du} = \frac{\sigma_u^2 e^{-S_a^2}}{\frac{\sqrt{\pi}}{2} s_u \operatorname{erfc}(S_a)} = \frac{s_u}{\sqrt{\pi}\,W(j S_a)} \quad (\operatorname{Re}(S_a) > 0) \tag{1.20}$$
阴影区（$\operatorname{Re}(S_a) \le 0$）对称地给出 $r_1 = \frac{-s_u}{\sqrt{\pi}\,W(-j S_a)}$，合并写作：
$$r_1 = \frac{\pm s_u}{\sqrt{\pi}\, W(\pm j S_a)}, \qquad \text{取 } + \text{ 当 } \operatorname{Re}(S_a) > 0,\quad \text{取 } - \text{ 当 } \operatorname{Re}(S_a) \le 0 \tag{1.21}$$
再连续做三次分部积分（$\int u^n e^{-u^2/(2\sigma_u^2)}du = \sigma_u^2 u_e^{n-1} e^{-u_e^2/(2\sigma_u^2)} + (n-1)\sigma_u^2 \int u^{n-2} e^{-u^2/(2\sigma_u^2)}du$），瞬间得到**截断高斯的精确 1–4 阶闭式矩**：
$$\begin{aligned}
\mathbb{E}[u] &= r_1 \\
\mathbb{E}[u^2] &= \sigma_u^2 + u_e r_1 \\
\mathbb{E}[u^3] &= (2\sigma_u^2 + u_e^2)\, r_1 \\
\mathbb{E}[u^4] &= 3\sigma_u^4 + (3\sigma_u^2 u_e + u_e^3)\, r_1
\end{aligned} \tag{1.22}$$
将式 (1.19) 代入，利用 $u$ 与 $\mathbf{t}_\perp$ 统计独立，立刻展开全部二维条件矩 $\mathbb{E}_{\text{tail}}[t_x^p t_y^q]$（$p+q \le 4$），例如：
$$\mathbb{E}_{\text{tail}}[t_x] = v_x \mathbb{E}[u], \qquad \mathbb{E}_{\text{tail}}[t_x^2] = v_x^2 \mathbb{E}[u^2] + P_{\perp,xx}, \qquad \mathbb{E}_{\text{tail}}[t_x^3] = v_x^3 \mathbb{E}[u^3] + 3 v_x P_{\perp,xx}\mathbb{E}[u] \tag{1.23}$$
平移回 $(x, y) = (x_s + t_x,\ y_s + t_y)$ 即得尾区精确期望 $\mathbb{E}_{\text{tail}}[f_3],\ \mathbb{E}_{\text{tail}}[f_4]$ 与条件协方差 $\mathbf{V}_{\text{tail}} = \mathbb{E}_{\text{tail}}[\mathbf{t}\mathbf{t}^T] - \mathbb{E}_{\text{tail}}[\mathbf{t}]\mathbb{E}_{\text{tail}}[\mathbf{t}]^T$，进而给出尾项高阶修正因子：
$$\Delta_{\text{tail}} = j k\bigl(\mathbb{E}_{\text{tail}}[f_3] + \mathbb{E}_{\text{tail}}[f_4]\bigr) - \frac{k^2}{2}\,\nabla f_3(\overline{\mathbf{x}})^T \mathbf{V}_{\text{tail}} \nabla f_3(\overline{\mathbf{x}}) \tag{1.24}$$
最终，无极点半平面条件高斯高阶近场总解闭合为：
$$\mathbf{P}_s^{\text{HO}} = \begin{cases} \mathbf{P}_r^{\text{HO}} + \Bigl(-\frac{1}{2}W(j S_a)\mathbf{P}_{r,se} + \frac{1}{2\sqrt{\pi} S_a}\mathbf{P}_{r,se} + \mathbf{P}_d^{(0)}\Bigr)e^{\Delta_{\text{tail}}}, & \operatorname{Re}(S_a) > 0 \\[8pt] \Bigl(+\frac{1}{2}W(-j S_a)\mathbf{P}_{r,se} + \frac{1}{2\sqrt{\pi} S_a}\mathbf{P}_{r,se} + \mathbf{P}_d^{(0)}\Bigr)e^{\Delta_{\text{tail}}}, & \operatorname{Re}(S_a) \le 0 \end{cases} \tag{1.25}$$

> **连续性自检（为何阴影边界不跳变？）**：
> 在阴影边界 $S_a = 0$ 处，$W(0) = 1$，$u_e = 0$，左右两侧 $\mp \frac{1}{2}W$ 发生 $+1$ 的跳变，恰好抵消 $\mathbf{P}_r^{\text{HO}}$ 的消失；同时一阶矩 $r_1$ 由 $+\frac{s_u}{\sqrt{\pi}}$ 变为 $-\frac{s_u}{\sqrt{\pi}}$，使 $\frac{1}{2}e^{+jk\mathbb{E}_{\text{odd}}} + \frac{1}{2}e^{-jk\mathbb{E}_{\text{odd}}} = \cosh(j k\mathbb{E}_{\text{odd}}) = 1 - O(k^2 \mathbb{E}_{\text{odd}}^2)$，与全平面项的偶数阶方差项自然衔接至高阶光滑！

#### (C) 副面 2D 切向满秩展开、3 层镜像折叠与近场高阶核零损加速
1. **Stage 1 光环/测试域解耦 + 切向 $\mathbf{J}$ 2D 正交基满秩降维**：
   - 保持副面波束布放范围 `cone_margin = 1.25`（保留口径外支撑光环消除边界突变），将最小二乘测试点收紧至物理口径附近 `test_margin = 1.02` 并在 $\rho = 0.998\,a_{\text{sub}}$ 布置贴边锁定环，直接匹配物理光学感应电流 $\mathbf{J} = 2\hat{\mathbf{n}}\times\mathbf{H}$（正则化 $\lambda_{\text{reg}} = 10^{-10}$）；
   - 在每个测试点构造与表面法向 $\hat{\mathbf{n}}$ 严格正交的 2D 单位切向基 $(\hat{\mathbf{u}}_t, \hat{\mathbf{v}}_t)$，利用精确等距恒等式：
     $$\|\hat{\mathbf{n}}\times\mathbf{v}\|_2^2 \equiv |\hat{\mathbf{u}}_t\cdot\mathbf{v}|^2 + |\hat{\mathbf{v}}_t\cdot\mathbf{v}|^2 \tag{1.26}$$
     将稠密最小二乘矩阵由 `(3N, 2M)` 严格无损压缩为满秩 `(2N, 2M)`，配合 $4.3w$（$-161\text{ dB}$）活跃对截断与零拷贝下三角 `blas.zherk` + Cholesky 求解，Gram 矩阵乘提速 **`2.4×`** 且无精度损失。
2. **副面近场 3 层零误判精确镜像对称折叠**：
   - 在副面散射近场的极坐标网格 $(\rho_i, \phi_j)$ 求值前，自动执行三层严格校验：① 目标主面 $z(x, y)$ 与偏置 $(x_{\text{off}}, y_{\text{off}})$ 几何镜像对称；② 副面波束云 $\mathbf{O}_m$ 镜像重合精度（直接差值范数 $< 10^{-15}$）；③ 在无理方位角 $\phi_0 = 0.618\text{ rad}$ 上抽测 2–3 点黑盒电磁宇称误差（要求 $\mathbf{E}, \mathbf{H}$ 均 $< -80\text{ dB}$）。
   - 验证通过后仅对唯一代表方位切面求值并按严格电磁镜像宇称展开（15 GHz 轴对称 $8\to 3$ 切面、宇称误差 `-170.0 dB`；50 GHz 偏馈 $32\to 17$ 切面、宇称误差 `-106.1 dB`）；对任意三维非对称构型零风险自动回退至全切面。
3. **Zero-Pole HP-HO-NF 近场核死对紧缩、逐列分块不变门控与 L3 缓存并行**：
   - 指数死区收紧至 `_NF_DEAD = -20`（$-174\text{ dB}$），但**严格禁止在边缘鞍点求解之前用镜面衰减 `re_fs` 预剪枝边缘绕射对**（阴影区光环波束虽有 `re_fs < -45`，但其真实边缘绕射点仍可贡献高达 `-35.7 dB`）；在边缘鞍点求解后通过 `e_act_mask` 紧缩跳过镜面与边缘均低于 `-174 dB` 的非 Stokes 死对后续全部 `rho_1s / Sa / wofz / tail` 运算；
   - 高阶 3/4 阶累积量门控采用**按各观察点 $k$ 逐列局部最强波束幅值** $P_{\text{col}}^2[k] = \max_m |\mathbf{P}_r(m, k)|^2$（阈值 `_HO_GATE = 1e-7`，$-70\text{ dB}$；幅度拉普拉斯门控 `re_fs > -10`，$-87\text{ dB}$），既保证严格的分块无关性与镜像折叠不变性，又避免主面边缘 `-12 dB` 锥削区被全局峰值过剪；边缘鞍点复牛顿容差设为 $10^{-9}$（相位误差仅 $O(10^{-18})$）；
   - 预缓存 1D 连续波束与高阶曲面参数（消除热循环 2D 跨步索引），并按 L3 友好粒度 `max_pairs = 24,000` 配 2 线程 `ThreadPoolExecutor` 并发执行释放 GIL 的 NumPy/SciPy `wofz` 核，使 50 GHz 偏馈副面近场传播由 `3,047 ms` 压至 **`975 ms`**（提速 **`3.13×`**）。

---

### 1.6 复杂度、消融实测与源码映射

- **计算复杂度**：每对（副面波束 $m$, 主面插值粗点 $k$）的高阶求值均为 $O(1)$ 闭式初等运算，叠加精确镜像折叠后的活跃总对数为 $O(M_{\text{sub}} K_{\text{coarse}}^{\text{fold}})$（15 GHz 轴对称仅 `277 × (26 × 3) ≈ 2.16 × 10^4` 对），较直接近场 PO（GRASP 的 $1.1 \times 10^8$ 次）降低 **3–4 个数量级**。
- **表 1.1：15 GHz 正馈卡塞格伦双反消融对标（$D=500\lambda$，vs TICRA GRASP SE 24.0）**：

| 消融配置 | Stage 1 LSQ | Stage 1/2/3 总耗时 | CO 峰偏 | CO `[-5°, 5°]` (max / 复RMS) | $\phi=45^\circ$ CX (峰偏 / 复RMS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 原版零阶 `CP97-NF` (Chou–Pathak 1997) | `6.65e-3` | `2.78 s` | `+0.0230 dB` | `-51.06 / -65.92 dB` | `+2.989 dB / -23.70 dB` |
| 仅开 `Zero-Pole HP-HO-NF`（无边界解耦） | `6.08e-3` | `2.32 s` | `-0.0005 dB` | `-69.15 / -82.45 dB` | `-0.109 dB / -41.94 dB` |
| `HP-HO-NF` + 边界解耦 + 初版剪枝 | `3.04e-5` | `1.33 s` *(6.9× vs GRASP)* | `-0.0011 dB` | `-78.02 / -90.39 dB` | `+0.025 dB / -54.83 dB` |
| **完整 Stage 1 优化（2D 切向 + 镜像折叠 + 逐列门控 + L3 并行）** | **`3.04e-5`** *(200×↓)* | **`1.04 s`** *(**8.9×** vs GRASP / **5.44×** vs Dual-FPO)* | **`-0.0010 dB`** | **`-77.36 / -89.79 dB`** *(+27 dB)* | **`+0.025 dB / -54.8 dB`** *(+31 dB)* |

- **表 1.2：50 GHz 毫米波零遮挡偏馈卡塞格伦双反端到端实测（$D=3.0\text{ m}=500\lambda, x_{\text{off}}=2.05\text{ m}$，3 切面 $\phi=0^\circ, 45^\circ, 90^\circ$，vs `-80 dB` 自动收敛 Dual-FPO）**：

| 阶段 / 指标 | Stage 1 优化前 | 本次完整优化后 | 对比基准（Dual-FPO） |
| :--- | :---: | :---: | :---: |
| **Stage 1 副面展开**（`M_sub=277`） | `~380 ms` | **`210.0 ms`**（`LSQ=2.56e-05`） | `521 ms`（9,544 点） |
| **Stage 2 副面近场 + 0-CG 2D-FFT**（`201×32`, `kb=23`） | `3,047 ms + 12 ms` | **`975 ms`（3.13×↑）+ `10.0 ms` = `1.024 s`** | `7.256 s`（10,239 点） |
| **Stage 3 主面远场（3 切面）** | `0.948 s`（串行） | **`0.470 s`**（`mode=1D并行`, 2.02×↑） | `0.223 s` |
| **全链路总耗时（3 切面 / 单切面参考）** | `~4.6 s / ~3.8 s` | **`1.704 s / 1.391 s`**（提速 **`4.69×` / `5.65×`**） | `8.000 s / 7.852 s` |
| **CO 峰偏 & `[-5°, +5°]` 最大差 / 复场 RMS** | `-0.0045 / -63.3 / -77.8~-81.2 dB` | **`-0.0045 dB` / `-63.29~-65.10 dB` / `-77.08~-81.41 dB`** | 基准（近场自检 `-106.2 dB`） |
| **CX（$\phi=45^\circ, 90^\circ$）峰偏 & `[-2°, +2°]` 复 RMS** | `-0.0042 / -0.0017 dB` | **`-0.0042 / -0.0016 dB`**，复 RMS **`-69.17 / -73.06 dB`** | 基准 |

- **源码映射**：[nearfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/nearfield.py)（`BatchChouPathakNearFieldSolver.evaluate_envelopes`, `_eval_envelopes_chunked`）、[vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py)（2D 切向 `fit_local_vector_gb_beams`）、[higher_order.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/higher_order.py)（`build_higher_order_cache`）、[dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py)（`SubreflectorGBMA`, `_detect_polar_mirror_folding`）。

---

## 第 2 章 创新点二：单/双反射面统一 0-CG 斜六边形 2D-FFT 矢量展开、虚拟等圆辅助面与双向 2D-FFT 闭环

> **一句话直觉**：
> 无论是**双反射面里副面照到主面的近场**，还是**单反射面里馈源直接照到抛物面的三维复矢量场**，只要来波以抛物面焦点（或虚焦点）为波前曲率中心，传统做法都要么列一个“几万×几万”的大线性方程组用共轭梯度（CG）迭代几百步（双反耗时 `24.5 s`），要么在馈源球面角域做稠密最小二乘（Chou-2001 单反 50 GHz 耗时 `1.57 s`，且在偏馈面上投影畸变严重）。我们证明：**对焦抛物面满足一阶切平面等圆投影几何不变量——焦点射出的圆波束在一阶局部切平面近似下（$w/F \ll 1$）投影到口径平面上都是严格等大的正圆！** 由此三维弯曲展开算子的主部严格退化为图像学里的“平移不变去模糊（2D 反卷积）”，**用一次二维快速傅里叶变换（2D-FFT）0 步迭代即可同时求解单反与双反的全部双极化波束权重（双反从 `24.5 s` 压到 `8–18 ms`，单反 50 GHz 从 `1,573 ms` 压到 `57.7 ms` 且 CO/CX 精度反升 `+9~10 dB`）**；更妙的是，均匀斜六边形波束晶格顺势打通了 **Stage 3 居中斜六边形 2D-FFT 远场引擎**，构成**「展开端 2D-FFT + 远场端 2D-FFT」双向全频域闭环**，并结合**虚拟等圆辅助面 + 毫秒级解析射线推进**统一推广至任意偏馈与强赋形优化！

### 2.1 文献基准与传统级间重展开瓶颈

将复杂辐射场展开为局域高斯波束群的经典路线源自 **Maciel & Felsen (1989/1990)** [*IEEE TAP*, `10.1109/8.29383`, `10.1109/8.59774`] 的 Gabor 级数以及 **Lugara, Letrou, Shlivinski, Heyman & Boag (2003)** [*Radio Science*, `10.1029/2001rs002593`] 的过完备 Gabor 框架。但将其搬到电大尺寸弯曲双反射面级间重展开时存在三大痛点：
1. **相空间维度爆炸**：Gabor 框架在平面口径上对（空间 2D × 角度 2D）做四维展开，波束数量庞大；
2. **弯曲面最小二乘迭代耗时**：若只按局部射线方向布置 2D 基模高斯波束，在弯曲主面上用双极化最小二乘匹配：
   $$\min_{\mathbf{c}_x, \mathbf{c}_y} \left\| \mathbf{A}_{\text{3D}} \begin{pmatrix}\mathbf{c}_x \\ \mathbf{c}_y\end{pmatrix} - \mathbf{H}_{\text{inc}} \right\|_2^2 + \lambda_{\text{reg}}\|\mathbf{c}\|_2^2 \tag{2.1}$$
   在 $D = 500\lambda$ 主面上对应近两万维稀疏线性系统，无矩阵 CG 仍需数百步（本工程早期测试 254 步、`24.48 s`）；
3. **几何耦合束缚**：即便针对标准抛物面找到快速展开，一旦遇到偏馈主面、Zernike 赋形面或主面优化循环，常规做法仍需逐轮重做三维场展开。

#### 2.1.1 物理必要性定量诊断：为何不能用零重展开 ABCD 直接追踪绕过级间重展开？

在提出快速 0-CG 重展开之前，必须回答一个核心质疑：**能否直接把副面的 235 束高斯波束按 3D 像散 Deschamps/ABCD 曲率公式反射并自由传播至主面（`DirectABCDDualGBMA`，零重展开，耗时 `0.83 s`）？**

我们在 15 GHz 卡塞格伦双反（$D_{\text{main}}=10\text{ m},\ D_{\text{sub}}=43.2\lambda,\ R_{\text{sub}}=62.5\lambda,\ s=5.5\text{ m}$）上对 [abcd_dual.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/abcd_dual.py) 做了单束与整面定量拆解，首先验证单束 ABCD 反射在轴线上（含 $10^\circ$ 斜入射）相对精确双曲面 PO 的误差高达 **`-55.4 ~ -59.7 dB`（幅差 `0.003–0.006 dB`，相差 `0.04°–0.10°`）**，彻底排除公式或代码实现误差。然而整面双反结果仍受制于**三条不可靠调参消除的硬核物理机理**（与 Chou & Pathak 1997 第 1322/1330 页及 Rieckmann et al. 2002 第 160 页的理论预警完全吻合）：

1. **完全丢失副面边缘绕射波（$\mathbf{P}_d$ 与 $T(S_a)$ 菲涅耳过渡）**：
   - 卡塞格伦副面边缘照射高达 `-12 dB`（场幅值 `25%`）。对比有限副面 PO 与无限大双曲面 PO，副面边缘绕射在主面内区激起 $\pm 0.5\text{ dB}$ 菲涅耳波纹，并在主面外缘 $\rho = 5\text{ m}$ 处产生额外 **`-4.85 dB`** 阴影滚降（PO `-16.73 dB` vs SBR `-11.88 dB`）。
   - ABCD 若保留外环波束（`sub_truncation="none"`），会直接退化为无限副面 GO（主瓣过冲 `+0.319 dB`，总误差 `-28.55 dB`）；若硬删副面外束（`sub_truncation="hard"`），仅靠宽达 `0.97 m` 的残留边缘高斯束粗暴抹平主面边缘（`-14.78 dB`，且无绕射相位波纹），直接导致对口径边缘最敏感的 $3^\circ\text{–}5^\circ$ 远旁瓣出现 `1–5 dB` 偏差（整体误差止步 `-46.57 dB`）。
2. **强凸副面“光学放大–衍射”测不准下界触发傍轴四次相位崩塌**：
   - 强凸双曲面（等效虚焦距 $R_{\text{eff}} = 0.5\text{ m}$、光学放大率 $m = (e+1)/(e-1) = 5$）向 $s = 5.5\text{ m}$ 远主面投影时，无论副面初始光斑 $w_{\text{sub}}$ 取宽还是取窄，主面光斑半径存在无法逾越的物理下界：
     $$w_{\text{main,min}} \approx \sqrt{\frac{2\lambda s}{\pi}\left(1 + \frac{s}{R_{\text{eff}}}\right)} \approx 0.92\text{ m} \qquad (\text{实测 } 0.931\text{ m}) \tag{2.1a}$$
   - 副面调宽（`3.07λ → 6λ → 10.8λ`）被几何放大至 `0.93 → 1.47 → 2.53 m`；副面调窄（`3.07λ → 1.5λ`）则因衍射发散角剧增反而反弹至 `1.221 m`。在如此巨大的光斑内，偏离轴线 $1.0\text{–}1.5\text{ m}$（$1.0\text{–}1.6\,w_{\text{main}}$）处相对虚焦点 $F_1$ 张角已达 $10^\circ\text{–}25^\circ$，球面波傍轴四次相位误差 $-\frac{k\rho_\perp^4}{8 R^3}$ 与凸面非傍轴像差高达 **`-11° ~ -64°`**，导致即便在**无边缘无限大双曲面**上，多束 ABCD 波束在主面叠加仍产生 `-1.1 dB`（`3.07λ`）至 `-6.8 dB`（`10.8λ`）的相干相消误差！
3. **主面晶格被放大至粗间距，破坏宽角无混叠与小光斑前提**：
   - 经副面 $5\times$ 光学放大，主面相邻波束中心间距扩至 $dx_{\text{main}} = 0.625\text{ m}$（$31.25\lambda$），对应奈奎斯特无混叠角仅 $\theta_{\text{Nyq}} = \arcsin(\lambda/(2\,dx_{\text{main}})) \approx \mathbf{0.92^\circ}$，且单束光斑占主面口径 `10%–25%`，违背 Chou–Pathak (2001) 式 (19) 小光斑与局部二次曲面假设。

| ABCD-GBMA 诊断配置（15 GHz 双反） | 副面光斑 $w_{\text{sub}}$ | 主面光斑 $w_{\text{main}}$ | 主面外缘衰减（PO `-16.73` / SBR `-11.88 dB`） | 主面内区 vs 无限双曲面 PO | $[-5^\circ, 5^\circ]$ vs GRASP（峰偏 / Max / cRMS） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `local none`（313 束，不删外束） | `3.07λ` | `0.99 m` | `-11.37 dB` | `-17.7 / -20.4 dB` | `+0.319 dB / -28.55 / -46.40 dB` |
| **`local hard`（235 束，默认）** | **`3.07λ`** | **`0.97 m`** | **`-14.78 dB`** | `-17.7 / -20.4 dB` | **`+0.0135 dB / -46.57 / -54.01 dB`** |
| `local hard`（547 束，极细） | `2.00λ` | `1.12 m`（衍射反弹） | `-16.36 dB` | `-22.6 / -24.5 dB` | `+0.0585 dB / -43.41 / -56.82 dB` |
| `farfield none`（55 束） | `10.80λ` | `2.53 m` | `-20.23 dB` | `-0.8 / -4.2 dB` | `+0.542 dB / -23.83 / -42.46 dB` |
| `single`（1 束） | `17.86λ` | `4.27 m` | `-15.76 dB` | `+4.1 / -1.7 dB` | `-1.388 dB / -16.51 / -34.43 dB` |
| **本文 Full-GBMA V2（0-CG 2D-FFT 重展开）** | `3.5λ`（副面） | **`0.116 m`**（主面重展） | **`-16.73 dB`（精确复现）** | — | **`-0.0010 dB / -77.36 / -89.79 dB`**（`1.04 s`） |

> **适用边界结论**：纯 ABCD 追踪仅适用于**边缘照射极低（$< -25\text{ dB}$）且镜面曲率平缓/放大率接近 1**的准光波束波导（BWG）或平面折叠镜；对于强凸、紧凑照射（$-12\text{ dB}$）的双反射面天线，**级间重展开在物理上是必需的**——而下文 0-CG 斜六边形 2D-FFT 将重展开耗时压至 `~10 ms`，使全链路（`1.04 s`）仅比 ABCD（`0.83 s`）慢 `0.21 s`，精度却分别提升 **`+30.8 dB`（最大误差）与 `+35.8 dB`（复场 RMS）**！

---

### 2.2 抛物面一阶等圆投影几何不变量与有限光斑 $O(w/F)$ 弯曲微扰分析

考虑焦距为 $F$ 的旋转抛物面主面 $z(x, y) = \frac{x^2 + y^2}{4F}$，焦点位于 $\mathbf{W} = (0, 0, F)$。从焦点射向主面格点 $\mathbf{O}_m = (x_m, y_m, z_m)$ 的波束焦距为 $d_m = F + z_m$，波轴单位矢量为：
$$\hat{\mathbf{s}}_m = \frac{\mathbf{O}_m - \mathbf{W}}{d_m} = \frac{1}{d_m}\bigl(x_m,\ y_m,\ z_m - F\bigr) \tag{2.2}$$

#### (A) 三行严格证明：一阶切平面近似下（$w/F \to 0$）严格等圆
在口径平面偏离 $(\Delta x, \Delta y)$（记 $\Delta\rho^2 = \Delta x^2 + \Delta y^2$），落在 $\mathbf{O}_m$ 处**局部切平面**上的高度增量为 $\Delta z_{\text{tan}} = \frac{x_m\Delta x + y_m\Delta y}{2F}$。计算该切平面位移沿波束轴 $\hat{\mathbf{s}}_m$ 的轴向投影 $\Delta s_{\parallel,\text{tan}}$：
$$d_m\,\Delta s_{\parallel,\text{tan}} = (x_m\Delta x + y_m\Delta y) + (z_m - F)\frac{x_m\Delta x + y_m\Delta y}{2F} = (x_m\Delta x + y_m\Delta y)\frac{F + z_m}{2F} = d_m\,\Delta z_{\text{tan}}$$
消去 $d_m$ 得恒等式 $\Delta s_{\parallel,\text{tan}} \equiv \Delta z_{\text{tan}}$！因此切平面上该点到波束轴的**垂直距离平方**为：
$$r_{\perp,\text{tan}}^2 = \bigl(\Delta x^2 + \Delta y^2 + \Delta z_{\text{tan}}^2\bigr) - \Delta s_{\parallel,\text{tan}}^2 \equiv \Delta x^2 + \Delta y^2 \tag{2.3}$$
这等价于光学视角下的结论：抛物面入射角恒等于曲面倾角（$\theta_i \equiv \beta$），切向拉伸 $1/\cos\theta_i$ 与口径投影 $\cos\beta$ 严格抵消（$a_{\text{ap}} = w_{\text{spot}}\cos\beta/\cos\theta_i \equiv w_{\text{spot}}$）。只要各波束保持恒定局部光斑半径 $w_{\text{spot}}$，其一阶主项在口径 $(x, y)$ 平面上就是**平移不变的等大正圆高斯核** $\exp(-\Delta\rho^2 / w_{\text{spot}}^2)$！

#### (B) 严谨误差界：有限光斑半径 $w > 0$ 与弯曲主面引入的 $O(w/F)$ 微扰
真实弯曲主面上，邻点 $\mathbf{O}_n$ 相对切平面向上翘起了一个抛物面曲率矢高 $\delta z_{\text{curv}} = \frac{\Delta\rho^2}{4F}$。将其与高斯波束斜入射轴向发散 $w(\Delta s_\parallel)^2 \approx w_{\text{spot}}^2\bigl(1 + \frac{2\Delta s_{\parallel,\text{tan}}}{d_m}\bigr)$ 一并代入精确三维坐标，可得：
$$r_\perp^2 = \Delta\rho^2 + \frac{\mathbf{r}_m\cdot\Delta\mathbf{r}}{2 F d_m}\,\Delta\rho^2 + \sin^2\theta_m\frac{\Delta\rho^4}{16 F^2}, \qquad \frac{r_\perp^2}{w(\Delta s_\parallel)^2} \approx \frac{\Delta\rho^2}{w_{\text{spot}}^2}\left(1 - \frac{\mathbf{r}_m\cdot\Delta\mathbf{r}}{2 F d_m}\right) \tag{2.4}$$
由此明确了真实三维算子 $A_{\text{3D}}$ 与平坦二维卷积核 $A_{\text{2D}}$ 之间微小残差的全部四项物理来源（均源自**主面自身弯曲与有限光斑 $w$**，而非副面）：
1. **主面曲率矢高畸变**（$O(w/F)$，使大光斑呈极微弱“蛋形”偏离）；
2. **斜入射轴向传播演化**（波束近侧略窄略强、远侧略宽略弱）；
3. **残余三阶球面相位差**（精确焦距差 $d_n - d_m$ vs 旁轴二次相位）；
4. **弯曲主面上相邻波束的三维极化基旋转与纵向分量 $H_{z_i}$ 耦合**（夹角 $\Delta\theta \approx dx/d_m$）。

在常规毫米波电大主面（如 $F/D = 0.6, w/F = 0.019$）下，边缘最大相对畸变 $\frac{\rho_{\max} w}{2 F d_m} \approx 0.69\%$，因此纯 0-CG 2D-FFT 的三维拟合残差本身已低至 **`-64.7 dB`**（见第 2.4 节控制变量消融表）。

---

### 2.3 斜六边形晶格上的 0-CG 2D-FFT 周期反卷积

在口径圆盘及外延过渡环（$\rho \le a_{\text{main}} + 2.5 w_{\text{spot}}$，配柔和余弦窗抑制截断吉布斯）上布置紧堆积的**均匀六边形晶格**（相比矩形晶格节省 $1 - \sqrt{3}/2 \approx 13.4\%$ 波束数）。任何一个六边形格点都可由整数索引 $(p, q) \in \mathbb{Z}^2$ 双射到斜坐标基：
$$\mathbf{r}_{pq} = p\,\mathbf{e}_a + q\,\mathbf{e}_b = dx\begin{pmatrix} p + \frac{1}{2}q \\ \frac{\sqrt{3}}{2}q \end{pmatrix} \tag{2.5}$$
其欧氏距离平方为平移不变二次型：
$$|\mathbf{r}_{p_1 q_1} - \mathbf{r}_{p_2 q_2}|^2 = dx^2\Bigl[(\Delta p)^2 + \Delta p\,\Delta q + (\Delta q)^2\Bigr], \qquad \Delta p = p_1 - p_2,\ \Delta q = q_1 - q_2 \tag{2.6}$$

在主面格点 $\mathbf{O}_m$ 处，剥离虚焦点球面相位 $e^{-j k d_m}$ 并投影到双极化正交横基 $(\hat{\mathbf{e}}_{1,m}, \hat{\mathbf{e}}_{2,m})$ 上，记慢变复包络 $h_{\nu}[p, q] \triangleq e^{+j k d_{pq}}\,\hat{\mathbf{e}}_{\nu,pq}\cdot\mathbf{H}_{\text{inc}}(\mathbf{O}_{pq})$（$\nu \in \{x, y\}$），慢变展开系数 $\tilde{c}_{\nu}[p, q] \triangleq e^{+j k d_{pq}} c_{\nu}[p, q]$。由式 (2.3) 与式 (2.6)，方程组 (2.1) 在索引空间 $(p, q)$ 上退化为一个标准的**二维离散卷积方程**：
$$h_{\nu}[p, q] \approx \sum_{p', q'} K_1[p - p',\ q - q']\,\tilde{c}_{\nu}[p', q'], \qquad K_1[\Delta p, \Delta q] = \exp\!\left(-\frac{dx^2}{w_{\text{spot}}^2}\bigl(\Delta p^2 + \Delta p\Delta q + \Delta q^2\bigr)\right) \tag{2.7}$$
利用**卷积定理**（空域卷积 $\Longleftrightarrow$ 频域相乘），在零填充尺寸 $(N_p, N_q)$ 上一次 2D-FFT 即直接写出 **0 步 CG 迭代闭式解**：
$$\hat{K}_1(u, v) = \operatorname{FFT}_2(K_1), \qquad \tilde{c}_{\nu}^{(0)} = \operatorname{IFFT}_2\!\left(\frac{\operatorname{FFT}_2(h_{\nu})}{\hat{K}_1(u, v) + \lambda_{\text{reg}}\max|\hat{K}_1|}\right), \qquad c_{\nu}^{(0)} = e^{-j k d_{pq}}\,\tilde{c}_{\nu}^{(0)} \tag{2.8}$$

---

### 2.4 控制变量消融：为何常规主面直接采用纯 0-CG 2D-FFT（而弃用截断式曲面残差修正）？

为了检验弯曲主面 $O(w/F)$ 残差的实际量级以及额外“1 步截断残差修正”的真实有效性，我们**剥离 Stage 1 副面误差底**，直接用精确光滑的 CSP 馈源照射不同深浅（$F/D$）和不同相对光斑（$w/F$）的弯曲抛物面，在口径内 256 个测试点上精确评估三维矢量重构相对误差 $20\log_{10}(\|\mathbf{H}_{\text{rec}} - \mathbf{H}_{\text{inc}}\|_2 / \|\mathbf{H}_{\text{inc}}\|_2)$：

| 抛物面深浅 $F/D$ | 相对光斑 $w/F$ | 波束数 $M$ | **纯 0-CG 2D-FFT（`~10 ms`）** | 试探：+1 步 6 邻域差核修正（`+65 ms`） | 净收益与结论 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.60`（标准卡塞格伦主面）** | `0.019` | `9,403` | **`-64.69 dB`** | `-59.51 dB` | **`-5.18 dB`（倒退！弃用）** |
| **`0.45`（中深抛物面）** | `0.045` | `3,205` | **`-55.64 dB`** | `-54.37 dB` | **`-1.27 dB`（倒退！弃用）** |
| **`0.35`（极深抛物面）** | `0.080` | `1,765` | `-45.39 dB` | `-46.20 dB` | `+0.81 dB`（极微弱） |

**严谨机理结论（写进论文消融节极有说服力）**：
1. **纯 0-CG 2D-FFT 本身已足够精确**：在常规 $F/D \in [0.45, 0.80]$ 毫米波主面上，纯 0-CG 2D-FFT 仅耗时 **`8–18 ms`** 即已达到 **`-55.6 ~ -64.7 dB`** 三维矢量拟合精度（远优于 Stage 1 副面近场误差底），完全印证了式 (2.4) 的 $O(w/F)$ 小量估计；
2. **为何任何有限半径截断的 1 步残差修正均不划算**：
   - 若直接截断完整三维矩阵 $A_{\text{3D}}$（$r \le 3.3w$）作差，有限圆截断与无穷支撑 2D-FFT 不匹配，会激发严重振铃（CO 恶化至 `-39.6 ~ -71.3 dB`）；
   - 即便改用 6 最近邻差分核 $-(A_{\text{3D}} - A_{\text{2D}})\mathbf{c}^{(0)}$ 消除了主项截断振铃，但在第二圈 12 个次近邻（距离 $\sqrt{3}\,dx = 1.56w$ 与 $2dx = 1.80w$）上高斯权重仍有 $\sim 9\%$，单圈截断引入约 `-60 dB` 的二环偏置，反使 $F/D = 0.60$ 下的 `-64.7 dB` 退化至 `-59.5 dB`；此前在双反全链路中观察到的 `±0.8 dB` 起伏本质上只是与 Stage 1 残差在 `-78 dB` 底噪附近的随机抵消；
3. **极深抛物面（$F/D \le 0.35$）的正确精修路径**：若确实遇到大 $w/F$ 极深反射面需要突破 `-45 dB`，应直接使用本工程已实现的 **2D-FFT SPD 谱预处理器（`make_hex_fft_spd_preconditioner`）+ 1~2 步完整稀疏 PCG**，保证无截断偏置且单调收敛；常规 $F/D \ge 0.45$ 场景**默认采用纯 0-CG 2D-FFT（`fft_defect_corr=False`）**，既更快又更准！

---

### 2.5 自适应方位 FFT 带宽检测（`k_phi = 8 → 16` 交错零浪费升级）

在将 Stage 1 副面散射近场插值到主面万级晶格点之前，需先在主面极坐标粗环（$K_\rho \times K_\phi$）上调用创新点一求值。对于轴对称构型，高次方位谐波极弱；而对于偏馈/离轴馈源构型，方位谐波丰富。为此设计**自适应方位 FFT 带宽判据**（[dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py)）：
1. 始终先在 $K_\phi = 8$ 个均匀方位角 $\phi_n = \frac{2\pi n}{8}$ 上求值，沿方位角做 1D-FFT 得到各次谐波谱 $\hat{H}_m(\rho)$；
2. 检验最高奈奎斯特谐波集合 $m \in \{3, 4, -3\}$ 的能量占比：
   $$\eta_{\text{Nyq}} \triangleq \frac{\|\hat{H}_{m \in \{3, 4, -3\}}\|_F}{\|\hat{H}_{\text{all}}\|_F} \le 3\times 10^{-3}\quad (-50\text{ dB}) \tag{2.9}$$
3. 若满足（15 GHz 卡塞格伦双反实测 $m \ge 3$ 仅 `-97 ~ -109 dB`），**立即收敛停止（近场求值直接提速 2×）**；
4. 若超标（如偏馈或横向偏置馈源），**仅补算交错插入的 8 个奇数方位角** $\phi_{n+1/2} = \frac{2\pi(n + 0.5)}{8}$ 并交错合并成 $K_\phi = 16$（**零废弃计算**）。

---

### 2.6 虚拟等圆辅助面解耦 + 解析射线推进（推广至任意偏馈/赋形主面与第 4 章优化）

> **核心物理洞察**：副面散射到三维自由空间中的入射场 $\mathbf{H}_{\text{inc}}(\mathbf{r})$，在物理上**根本不知道下游主面长什么样**！

因此，面对**偏馈反射面、强赋形 Zernike 反射面**或**主面赋形迭代优化循环**时，无需放弃 0-CG 2D-FFT：
1. **离线一次展开并冻结**：在主面附近构造一个与来波视在相心 $\mathbf{W}$ 共焦的**虚拟标准抛物面（或准直来波用虚拟平面）** $\Sigma_{\text{aux}}$，在 $\Sigma_{\text{aux}}$ 上满足式 (2.3) 严格等圆不变量，用 0-CG 2D-FFT 一次展开出三维自由空间波束群 $\{\mathbf{O}_{\text{aux},m}, \hat{\mathbf{s}}_m, L_{\text{aux},m}, b_{\text{aux},m}, \mathbf{c}_{\text{aux},m}\}$ 并**永久冻结**；
2. **毫秒级解析射线推进至任意目标面 $\Sigma_{\text{real}}$**（[virtual_aux.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/virtual_aux.py) `analytically_shift_beams_to_surface`）：
   向量化牛顿法求每条波轴与新曲面 $\Sigma_{\text{real}}$ 的有向步长 $\Delta s_m$，严格按自由空间高斯波束传播定律解析更新波束参数（三维场完全不变！）：
   $$\begin{aligned}
   \mathbf{O}'_m &= \mathbf{O}_{\text{aux},m} + \Delta s_m\,\hat{\mathbf{s}}_m \\
   L'_m &= L_{\text{aux},m} + \Delta s_m, \qquad b'_m = b_{\text{aux},m} \\
   \mathbf{c}'_m &= \mathbf{c}_{\text{aux},m}\cdot \frac{L_{\text{aux},m} + j b_{\text{aux},m}}{L'_m + j b'_m}\, e^{-j k \Delta s_m}
   \end{aligned} \tag{2.10}$$
   在主面赋形优化的数百次迭代中，**无需重算副面近场、无需重新展开，仅执行式 (2.10) 与主面远场 1D-NUFFT / 2D-FFT 合成**！

---

### 2.7 单/双反射面统一 0-CG 2D-FFT 展开框架与双向 2D-FFT 全频域闭环

前面第 2.2–2.6 节最初由双反射面级间重展开（Stage 2）提炼而来，但深入审视物理本质会发现：**双反射面主面接收的是“以虚焦点 $\mathbf{W}$ 为视在相心的副面散射近场”，而单反射面接收的是“以实焦点 $\mathbf{W}$ 为相心的馈源直接辐射场”——两者在弯曲抛物面上满足完全同一条一阶等圆投影几何不变量（式 2.3）！** 因此，本节将单反射面直接 GBMA 纳入同一套 **0-CG 斜六边形 2D-FFT 双极化展开框架**（`HexFFTSingleGBExpansion`），彻底克服经典单反 GBMA 的固有瓶颈，并打通**“展开端 2D-FFT + 远场端 2D-FFT”双向全频域闭环**。

#### 2.7.1 经典单反 GBMA（Chou et al. 2001）的四大结构性天花板

经典单反 GBMA 标杆方法 **Chou, Pathak & Burkholder (2001)** [*IEEE TAP*, `10.1109/8.931145`] 在馈源远场球面角域 $(\theta, \phi)$ 上布置等角六边形射线阵列，并用远场标量幅度拟合馈源方向图。将其用于现代毫米波偏馈单反、任意复杂馈源及 2D 立体方向图评估时，暴露出四个本质短板：
1. **远场标量近似丢失近场与真实交叉极化**：仅匹配馈源远场标量函数 $F(\theta)$，忽略近场 $1/(kr)$ 感应项，也无法直接输入任意带交叉极化/椭圆极化的全波测算馈源磁场 $\mathbf{H}_{\text{inc}}(\mathbf{r})$；
2. **偏馈投影严重非均匀与光斑过大**：馈源角域上的等角射线斜射到偏馈抛物面上，近焦端极密、远焦端稀疏且光斑被迫满足远场下界 $w_{\min} = \sqrt{4 d_f / k}$。在 50 GHz（$D=500\lambda, x_{\text{off}}=2.05\text{ m}$）偏馈单反上，Chou-2001 外缘光斑高达 $w_{\text{beam}} = 31.0\lambda$，既放大了局部二次曲面截断误差，也导致单切面远场 Chebyshev 节点翻倍（$K=35$ vs $17$）、2D 节点暴涨 $4\times$；
3. **稠密最小二乘耗时高**：原版 SVD 最小二乘复杂度为 $O(M_{\text{test}} M^2)$（50 GHz 实测 `1,573 ms`；即便经本工程升级为 BLAS Gram + Cholesky + 解析向量化求交 `hit_rays_batch` 提速 `6.3×`，仍需 `249.2 ms`）；
4. **非均匀落点锁死下游 2D-FFT 通道**：角域射线投影到口径后是非规则点阵，无法触发 Stage 3 零展宽斜六边形 2D-FFT 远场引擎，2D 立体图被迫退回 `2d_nufft`（50 GHz $\pm 2^\circ$ $151\times 151$ 耗时 `6.22 s`）。

#### 2.7.2 单/双反射面统一 0-CG 斜六边形 2D-FFT 数学公式

在单反射面（含任意偏馈 $(x_{\text{off}}, y_{\text{off}})$ 及任意 3D 复矢量馈源回调 $\mathbf{H}_{\text{inc}}(\mathbf{r})$）上，直接复用式 (2.5)–(2.8) 构建统一展开框架：

1. **紧致局域光斑与匹配球面波前曲率选型**：
   记馈源焦点到反射面口径中心的基准焦距为 $d_f = |\mathbf{O}_c - \mathbf{W}|$，取紧致光斑半径与六边形晶格步距：
   $$w_{\text{spot}} = \operatorname{clip}\!\left(s_w \sqrt{\frac{4 d_f}{k}},\ 2.5\lambda,\ \frac{D}{8}\right), \qquad dx = \alpha\, w_{\text{spot}} \quad (\text{默认 } s_w = 0.58,\ \alpha = 0.85) \tag{2.11}$$
   在口径圆盘及三层同心延拓环 $\rho_{\text{rel}} \triangleq \sqrt{(x - x_{\text{off}})^2 + (y - y_{\text{off}})^2} \le a + 3.2\,w_{\text{spot}}$（其中保留区为 $\rho_{\text{rel}} \le a + 1.8\,w_{\text{spot}}$，外环 $a + 1.8\,w_{\text{spot}} < \rho_{\text{rel}} \le a + 3.2\,w_{\text{spot}}$ 施加余弦光滑窗）上生成均匀六边形晶格点 $(x_m, y_m)$，直接解析抬升至反射面 $\mathbf{O}_m = \bigl(x_m, y_m, z(x_m, y_m)\bigr)$（**零射线求交迭代**）。每束波束的传播轴 $\hat{\mathbf{s}}_m = (\mathbf{O}_m - \mathbf{W}) / d_m$ 指向实焦点 $\mathbf{W}$，入射点复曲率**精确匹配真实球面波前曲率与紧致光斑**：
   $$Q_m^i(0) = \frac{1}{d_m} - j\,\frac{2}{k w_{\text{spot}}^2} \;\Longleftrightarrow\; L_m = \operatorname{Re}\!\left(\frac{1}{Q_m^i(0)}\right),\quad b_m = \operatorname{Im}\!\left(\frac{1}{Q_m^i(0)}\right) \tag{2.12}$$
2. **精确三维复矢量磁场采样与 0-CG 双极化 2D-FFT 求解**：
   直接在曲面点 $\mathbf{O}_m$ 处求取馈源精确三维复磁场 $\mathbf{H}_{\text{inc}}(\mathbf{O}_m)$（完整保留近场 $1/(kr)$ 项与任意交叉/椭圆极化分量），构造右手正交横极化基 $(\hat{\mathbf{e}}_{1,m}, \hat{\mathbf{e}}_{2,m}, \hat{\mathbf{s}}_m)$，剥离精确焦距相位 $e^{+j k d_m}$ 并投影，经式 (2.7)–(2.8) **一次 2D-FFT（`3.5–3.9 ms`，0 步 CG 迭代）**同时反解全部双极化复振幅 $(c_{m,x}, c_{m,y})$：
   $$\tilde{c}_\nu = \operatorname{IFFT}_2\!\left(\frac{\operatorname{FFT}_2\bigl(W_{\text{cos}}\,e^{+jk d}\,(\hat{\mathbf{e}}_\nu\cdot\mathbf{H}_{\text{inc}})\bigr)}{\max(\hat{K}_1, 0) + \lambda_{\text{reg}}\max(\hat{K}_1)}\right), \qquad c_{m,\nu} = e^{-jk d_m}\,\tilde{c}_\nu[p_m, q_m], \quad \nu \in \{x, y\} \tag{2.13}$$
3. **关键物理机理：平坦 2D-FFT 核与零阶 `CP97` 积分的“一阶自洽误差对消”**：
   在 12 GHz（$40\lambda$）与 50 GHz（$500\lambda$）偏馈单反的对比实验中，我们发现一个颇具理论深度的现象：**直接采用纯 0-CG 平坦 2D-FFT 权重，不仅比在弯曲曲面上额外做精确 3D CG 精修快 17×，最终远场方向图精度反而高出 `2–4 dB`！** 机理如下：
   - 经典零阶 Chou–Pathak (1997) 远场面积分在波束入射点冻结了复曲率 $Q_m^i(0)$（忽略光斑内沿斜入射轴向 $z_i$ 的光斑发散 $w(z_i)$ 演化）；
   - 若在展开端强行按精确演化后的 $Q_m^i(z_i)$ 在弯曲面上拟合（如曲面 CG 精修），而在积分端使用冻结的 $Q_m^i(0)$，两者之间会残留一个 $O\bigl(w^2/(F d_m)\bigr)$ 量级的等效光斑宽度失配，表现为 $+0.10\text{–}+0.30\text{ dB}$ 的主瓣增益过冲；
   - 相反，0-CG 斜六边形 2D-FFT 所用的平坦高斯核 $K_1[\Delta p, \Delta q]$ **恰好与冻结 $Q_m^i(0)$ 积分核严格自洽匹配**，天然抵消了一阶斜入射过冲！残余的微弱轴向主瓣相移来源于 $\hat{\mathbf{n}}\times\mathbf{H}$ 中的偶次交叉项 $\langle \kappa_1 x (-Q_0 x)\rangle$，量级严格满足：
     $$\Delta\phi_0 \approx -\frac{1}{k F} \tag{2.14}$$
     在 12 GHz（$40\lambda, F=0.6\text{ m}$）下仅 $-0.38^\circ$（主瓣峰偏仅 `+0.034 dB`；若开启 `HO-CP97` `paraxial` 模式更可压至 `+0.007 dB`），在 50 GHz 毫米波（$500\lambda, F=2.4\text{ m}$）下自动衰减至 $-0.023^\circ$（CO 精度 `-64.8 / -81.0 dB`、CX 精度 `-88.3 dB`、峰偏 `+0.0015 dB`）！

#### 2.7.3 “展开端 2D-FFT + 远场端 2D-FFT”双向全频域闭环（Stage 3 统一联动）

因为单反 `HexFFTSingleGBExpansion` 与双反 `DualStageGBMAExpansion` 输出**完全同构的均匀斜六边形波束晶格（均暴露晶格步距 `dx_eff`）**，两者无缝共享本工程的 **Stage 3 统一高速远场引擎**（完整推导见 [STAGE3_FAST_FARFIELD_ENGINE.md](file:///d:/pythonprjts/pogbma-geminni/docs/STAGE3_FAST_FARFIELD_ENGINE.md)）：

```mermaid
flowchart LR
    A["输入三维入射场 H_inc\n(单反馈源 / 双反副面近场)"] -->|"前向 2D-FFT 展开 (3.5–18 ms)\n0-CG 斜六边形双极化反卷积"| B["均匀斜六边形波束群\nO_m = (p_m+q_m/2, √3/2 q_m) dx"]
    B -->|"通道 1: 纯内区 QR 锚点低秩\n(N_anc≈56 束, 秩 r≈8–11)\n+ Jacobi-Anger 阶数 P_z(l)"| C["居中 4× 零填充斜六边形 2D-FFT\n+ u-先-q 可分离 C++ CSR 8 点插值\n+ i→r→j BLAS 缩并"]
    B -->|"通道 2: 边缘环带绕射\n零 Cardano 切线初值鞍点 φ^(0)\n+ Hermitian Gram 压缩"| C
    C --> D["2D 全 (u,v) 立体方向图\n(50 GHz 500λ 22,801 点仅 2.18 s\n2D/1D 误差 -108.7 dB)"]
```

1. **展开端（空域场 $\to$ 斜六边形晶格权重）**：式 (2.13) 一次 `fft2/ifft2`，复杂度 $O(M\log M)$，单反 50 GHz 仅 `3.9 ms`、双反 15 GHz 仅 `6.7–18 ms`；
2. **远场端（斜六边形晶格权重 $\to$ 2D 方向余弦平面 $(u, v)$）**：
   - **纯内区低秩分离**：在 2D Chebyshev 锚点网格上仅抽取 $N_{\text{anc}} \approx 56$ 束锚点波束计算单位极化核，SVD 压缩至极低秩 $r \approx 8\text{–}11$，再按奇异值加权 Jacobi–Anger 界为第 $\ell$ 模态分配最小轴向阶数 $P_z(\ell)$，将内区求值复杂度从 $O(M_{\text{int}} K_{2\text{D}})$ 降至与 $M_{\text{int}}$ 无关的 $O(N_{\text{anc}} K_{2\text{D}})$（实测 `53–93 ms`）；
   - **边缘零 Cardano 切线初值鞍点**：将局部边缘参数对准驻相最近点 $\phi=0$，用一阶线性化切线初值 $\phi^{(0)} = -(H_4 - \tfrac{1}{2}H_1)/(H_3 + H_2)$ 经 2 步复牛顿即达 $10^{-13}$ 精度（提速 `2.05×`，大偏角自动回退 Cardano）；
   - **居中 $4\times$ 零填充斜六边形 2D-FFT 合成**：将晶格整数坐标零中心对齐 $d_{p,m} = p_m - p_{\text{mid}},\ d_{q,m} = q_m - q_{\text{mid}}$ 后零展宽嵌入 $(N_p, N_q)$ 做多线程 `ifft2`，再在精确频谱浮点索引：
     $$r_p(u, v) = \frac{N_p\,dx}{\lambda}\,u, \qquad r_q(u, v) = \frac{N_q\,dx}{\lambda}\left(\frac{1}{2}u + \frac{\sqrt{3}}{2}v\right) \tag{2.15}$$
     处利用 $r_p$ 仅依赖 $u$ 的结构做 **$u$-先-$q$ 两步可分离 C++ CSR 8 点拉格朗日插值**与 $i \to r \to j$ BLAS 缩并（较直接 2D 评估提速 `8.7×–27×`，2D/1D 一致性达 `-108.7 ~ -110.7 dB`）！
   - **多切面自适应 1D/2D 切换（`compute_fpo_gbma_far_field_cuts`, `mode="auto"`）**：少量主切面（如 $n_\phi = 2\text{–}12$）下，1D 切面仅需 $n_\phi K_{1\text{D}}$ 个边缘节点，远低于 2D 网格的 $K_{eu}K_{ev}$ 及偏馈倾斜带来的高维轴向通道数，因此自动路由至**线程安全的多切面并行 1D 低秩 + 1D-NUFFT 路径**（50 GHz 偏馈 3 切面仅 **`0.470 s`**，较串行提速 `2.02×`）；当切面密集（$n_\phi \ge 20$）或计算全 2D $(u, v)$ 立体图时，自动切换至**居中 $4\times$ 零填充斜六边形 2D-FFT 合成**（单次 2D-FFT 覆盖全平面，2D/1D 误差 `-105 ~ -110 dB`）！
3. **单/双反赋形优化完全统一**：单反 `HexFFTSingleGBExpansion.propagate_to_surface(target_surface)` 与双反 `VirtualAuxHexFFTExpansion` 共享式 (2.10) 解析射线推进，任意单/双反 Zernike 赋形优化循环均可**永久冻结展开、每轮仅执行毫秒级射线推进与秒级 2D 方向图评估**！

---

### 2.8 复杂度对比与单/双反射面全套实测性能

#### 表 2.1 双反射面级间展开对比（15 GHz 卡塞格伦 $D=500\lambda$，对标 TICRA GRASP SE 24.0）

| 级间展开方案 | 计算复杂度 | 主面展开耗时 ($M \approx 9{,}121$) | 控制变量 3D 拟合误差 ($F/D=0.6$) | 双反端到端精度（vs GRASP） |
| :--- | :---: | :---: | :---: | :--- |
| 传统稀疏最小二乘 + 无矩阵 CG（254 步） | $O(N_{\text{iter}}\cdot M\cdot \text{nnz})$ | `24.48 s`（混合精度 45 步：`1.7 s`） | 基线 | 基线 |
| **0-CG 斜六边形 2D-FFT（本文默认）** | **$O(M\log M)$** | **`~6.7–18 ms`** *(提速 **1,300×~3,600×**)* | **`-64.69 dB`** | **CO `-77.5 ~ -78.0 / -90.0 ~ -90.4 dB`, CX45 `-54.0 dB`** |
| 负向对照：+1 步 6 邻域截断差核修正 | $O(M\log M) + O(6M)$ | `~85 ms` *(慢 5×)* | `-59.51 dB` *(-5.2 dB 倒退)* | 仅属噪声底偶发抵消（已默认关闭） |
| 负向对照：+1 步截断完整 $A_{\text{3D}}$ | $O(M\cdot \text{nnz})$ | `~220 ms` | 严重振铃 | CO 恶化至 `-39.6 ~ -71.3 dB` |

#### 表 2.2 单反射面偏馈算例实测对比（对标精确 FPO / PO）

| 算例与方案 | 波束数 $M$ | 展开/装配耗时 | 3 切面远场耗时 | 峰偏 (dB) | $\phi=0^\circ$ CO (max / RMS) | $\phi=90^\circ$ CX max | 2D 立体图 ($\pm 2^\circ, 151\times 151$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **12 GHz 偏馈 ($40\lambda, \theta\in[0^\circ, 45^\circ]$)** | | | | | | | |
| 原版 Chou-2001 (`multi`) | 73 | `95.2 ms` | — | `+0.1102` | `-35.1 / -49.6 dB` | `-50.1 dB` | `2d_nufft` |
| **本文 `HexFFT-Single` (`hex_fft`)** | 499 | **`39.4 ms`** *(FFT `3.5 ms`)* | `608.6 ms` ($1801$ 点) | **`+0.0342`** *(HO: `+0.0072`)* | **`-41.4 / -56.4 dB`** *(+6.3 dB)* | **`-60.9 dB`** *(+10.8 dB)* | **`sheared_hex_2d_fft`** |
| **50 GHz 毫米波偏馈 ($500\lambda, \theta\in[0^\circ, 5^\circ]$)** | | | | | | | |
| 原版 Chou-2001 (SVD 逐束循环) | 751 | `1,573 ms` | `~474 ms` ($K=35$) | `+0.0072` | `-56.5 / -72.7 dB` | `-77.1 dB` | — |
| 升级 Chou-2001 (Cholesky + 向量化) | 751 | **`249.2 ms`** *(**6.3×**)* | `460.3 ms` ($K=35$) | `+0.0057` | `-55.7 / -72.2 dB` | `-78.3 dB` | `6.22 s` (`2d_nufft`, 2D/1D `-77.4 dB`) |
| **本文 `HexFFT-Single` (`hex_fft`)** | 3,571 | **`57.7 ms`** *(**27.3×**, FFT `3.9 ms`)* | `510.7 ms` ($K=17$) | **`+0.0015`** | **`-64.8 / -81.0 dB`** *(+8.3~9.1 dB)* | **`-88.3 dB`** *(+10.0~11.2 dB)* | **`2.18 s`** *(**2.86×**, `sheared_hex_2d_fft`, 2D/1D **`-108.7 dB`**)* |

- **源码映射**：[vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py)（`hex_disk_points`, `fit_hex_fft_vector_gb_beams`, `make_hex_fft_spd_preconditioner`）、[farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py)（`HexFFTSingleGBExpansion`, `FarFieldGBExpansion`, `BatchChouPathakSolver`）、[farfield_2d.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield_2d.py)（`compute_fpo_gbma_far_field_2d`, `compute_fpo_gbma_far_field_cuts`）、[gb_farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/gb_farfield.py)（Cholesky 版 `decompose_feed_farfield`）、[surface.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/core/surface.py)（`ParabolicReflector.hit_rays_batch`）、[virtual_aux.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/virtual_aux.py)（`VirtualAuxHexFFTExpansion`, `analytically_shift_beams_to_surface`）、[dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py)。

---

## 第 3 章 创新点三：零经验常数闭式物理空间带宽与大扫角跨栅瓣零混叠理论

> **一句话直觉**：
> 大学学过《信号与系统》的人都知道**奈奎斯特采样定理**：采样间隔取决于**信号本身有多高频（信号带宽）**，而不是你想看多宽的频谱窗口！
> 在主面布置高斯波束晶格，本质上是在对“副面照在主面上的电磁场分布”做空间采样；而远场方向图的角度 $\sin\theta$，就是这个空间分布的**空间频率**！传统做法误以为“远场要扫到 $20^\circ$，主面波束间距就必须密到 $20^\circ$ 不出栅瓣”，导致波束数暴增到 14 万束。我们从弯曲主面精确相位梯度与六边形晶格泊松求和严格推导出：**副面照射场自身的物理带宽在 $5.312^\circ$ 就硬截止了；只要晶格间距满足零经验常数闭式采样上限 $\theta_{\text{nyq,req}} = 5.722^\circ$ 且取重叠比 $\alpha = 0.80$，第一栅瓣就会被高斯窗狠压 $-178.6\text{ dB}$——哪怕远场直接扫到 $20^\circ$（硬跨过 $13.3^\circ$ 栅瓣区），主面也只需 $< 10{,}000$ 束（压缩 15×），且零栅瓣误差！**

### 3.1 文献痛点与“宽内区+窄边环”设想的物理证伪

在经典 GBMA 文献（**Chou et al. 2001**、`10.1109/8.931145`；**Maciel & Felsen 1989**、`10.1109/8.29383`）中，晶格间距 $dx$ 通常要么凭经验系数选取，要么按 $\sin\theta_{\text{nyq}} = \lambda/(2 dx) > \sin\theta_{\text{obs}}$ 随最大观测角 $\theta_{\text{obs}}$ 加密，导致波束总数 $M \propto \sin^2\theta_{\text{obs}}$ 在大扫角下急剧爆炸。

另一方面，直觉上容易猜想：“主面中心区域场很平滑，能不能在内区放 $w = 12\lambda$ 的超宽波束（压缩到 $M \sim 2{,}000$ 束），只在主面外边缘补一圈窄波束？”我们对 15 GHz 双反主面纯内区 $x, y \in [-4, 4]\text{ m}$（严格剔除主面物理边缘）上的副面照射场做了 Hann 窗 2D-FFT 频谱检验，实测结果直接给出了物理裁决：
- 即使完全远离主面边缘，直径 $43.2\lambda$ 的副面边缘绕射波纹在主面内区仍存在高达 **`-34.7 dB`（在 $4.0^\circ$）**与 **`-43.2 dB`（在 $5.0^\circ$）**的真实空间频谱，直到 **$6.0^\circ$ 处才断崖跌落至 `-88.1 dB`**！
- **双重启示**：① 主面晶格间距**存在不可逾越的物理上限**（不能低于副面真实空间带宽，否则必然抹掉内区绕射波纹）；② 一旦满足该物理带宽上限，**晶格间距就彻底与远场观测角 $\theta_{\text{obs}}$ 脱钩**，这才是大扫角下波束数压缩 15× 的真正物理红利！

---

### 3.2 弯曲主面精确横向空间频率上限 $\theta_{\text{geo,max}}$ 推导

设副面上任意源点 $\mathbf{r}' = (x_s, y_s, z_s)$ 辐射的球面波打在弯曲主面 $\mathbf{r}(x, y) = \bigl(x, y, z(x, y)\bigr)$ 上。在主面展开前，我们已剥离虚焦点 $\mathbf{W} = (0, 0, F)$ 的基准球面相位，因此待展开慢变包络在弯曲主面上的残余相位为：
$$\Phi(x, y;\,\mathbf{r}') = -k\Bigl(|\mathbf{r}(x, y) - \mathbf{r}'| - |\mathbf{r}(x, y) - \mathbf{W}|\Bigr) \tag{3.1}$$
用多元微积分的**链式法则**，对口径平面坐标 $(x, y)$ 求精确梯度，即得该球面波在口径 $(x, y)$ 平面上的瞬时横向空间角频率矢量 $\mathbf{k}_\perp \triangleq -\nabla_{xy}\Phi$：
$$\frac{\mathbf{k}_\perp(\mathbf{r};\,\mathbf{r}')}{k} = \nabla_{xy}\bigl|\mathbf{r} - \mathbf{r}'\bigr| - \nabla_{xy}\bigl|\mathbf{r} - \mathbf{W}\bigr| = \bigl(\hat{\mathbf{u}}'_{xy} - \hat{\mathbf{u}}_{W,xy}\bigr) + \bigl(\hat{u}'_z - \hat{u}_{W,z}\bigr)\,\nabla_{xy} z(x, y) \tag{3.2}$$
其中单位方向矢量 $\hat{\mathbf{u}}' = \frac{\mathbf{r} - \mathbf{r}'}{|\mathbf{r} - \mathbf{r}'|}$、$\hat{\mathbf{u}}_W = \frac{\mathbf{r} - \mathbf{W}}{|\mathbf{r} - \mathbf{W}|}$，对旋转抛物面主面有 $\nabla_{xy} z = \frac{1}{2F}(x, y)^T$。

> **为什么不能只算主面顶点 $(r=0)$ 的张角？**
> 在主面顶点处 $\nabla_{xy} z = \mathbf{0}$，式 (3.2) 退化为副面半径除焦距的几何张角 $\arcsin(R_{\text{sub}}/d_0) = 4.430^\circ$；但在弯曲主面中段，第二项 $(\hat{u}'_z - \hat{u}_{W,z})\nabla_{xy} z$ 不可忽略！沿主面子午线 $r \in [0, a_{\text{main}}]$ 对副面物理极值点 $\mathbf{r}' \in \{(\pm R_{\text{sub}}, 0, z_{\text{sub,rim}}),\ (0, 0, z_{\text{sub,v}})\}$ 求精确上确界：
> $$\sin\theta_{\text{geo,max}} \triangleq \max_{r \in [0, a_{\text{main}}],\ \mathbf{r}' \in \partial\Sigma_{\text{sub}}} \frac{\bigl|\mathbf{k}_\perp(\mathbf{r};\,\mathbf{r}')\bigr|}{k} \tag{3.3}$$
> 在 15 GHz 卡塞格伦双反中，最大值精确出现在主面中段 **$r = 2.70\text{ m}$** 处，得 **$\theta_{\text{geo,max}} = 5.312^\circ$**（比顶点张角宽出 $0.88^\circ$，完全无需任何经验常数补丁！）。

---

### 3.3 六边形晶格泊松求和与零经验常数采样公式 $\theta_{\text{nyq,req}}$

下面用本科傅里叶分析中的**二维泊松求和公式（Poisson Summation Formula）**，严格推导在主面空间频率带宽 $K_A \triangleq k\sin\theta_{\text{geo,max}}$ 下，周期六边形高斯展开的寄生混叠（栅瓣）幅值闭式上界！

#### 步骤 1：写出六边形晶格的正格矢与倒格矢
由式 (2.5)，六边形实空间晶格的基矢矩阵为 $\mathbf{B} = dx\begin{pmatrix}1 & 1/2 \\ 0 & \sqrt{3}/2\end{pmatrix}$，单胞面积 $\Omega = |\det\mathbf{B}| = \frac{\sqrt{3}}{2}dx^2$。根据固体物理/二维采样定理，其倒易晶格基矢矩阵为 $\mathbf{G} = 2\pi (\mathbf{B}^{-1})^T = \frac{2\pi}{dx}\begin{pmatrix}1 & 0 \\ -1/\sqrt{3} & 2/\sqrt{3}\end{pmatrix}$。因此，距离原点最近的 6 个**第一布里渊区倒格矢**模长完全相等：
$$|\mathbf{G}_1| = \frac{4\pi}{\sqrt{3}\,dx} \tag{3.4}$$
由此直接读出两个物理特征角：
- **2D 六边形真实布里渊区半宽（2D Nyquist 角）**：$\sin\theta_{\text{Nyq,2D}} = \frac{|\mathbf{G}_1|/2}{k} = \frac{\lambda}{\sqrt{3}\,dx} = \frac{2}{\sqrt{3}}\sin\theta_{\text{nyq}}$（其中 $\sin\theta_{\text{nyq}} \triangleq \frac{\lambda}{2 dx}$ 是 1D 标称采样截止角）；
- **第一周期栅瓣中心位置**：$\sin\theta_{\text{grating}} = \frac{|\mathbf{G}_1|}{k} = \frac{2\lambda}{\sqrt{3}\,dx} = \frac{4}{\sqrt{3}}\sin\theta_{\text{nyq}}$。

#### 步骤 2：计算高斯窗在频域的传递函数与寄生混叠比
单束高斯波束口径包络 $g(\mathbf{r}_\perp) = \exp(-|\mathbf{r}_\perp|^2 / w^2)$ 的二维傅里叶变换仍为高斯函数：
$$\hat{g}(\mathbf{K}) = \pi w^2 \exp\!\left(-\frac{w^2 |\mathbf{K}|^2}{4}\right) \tag{3.5}$$
用连续带限入射场 $H(\mathbf{r}_\perp)$（其频谱严格支撑在 $|\mathbf{K}| \le K_A$ 内）做六边形晶格采样并与高斯波束重构时，由**二维泊松求和公式**，重构场的远场空间频谱 $\hat{H}_{\text{rec}}(\mathbf{K})$ 等于真实频谱 $\hat{H}(\mathbf{K})$ 及其所有倒格矢周期延拓 $\hat{H}(\mathbf{K} - \mathbf{G}_{mn})$ 乘以高斯滤波器 $\hat{g}(\mathbf{K})$ 后的叠加：
$$\hat{H}_{\text{rec}}(\mathbf{K}) = \frac{\hat{g}(\mathbf{K})}{\hat{K}_{\text{eff}}(\mathbf{K})}\,\hat{H}(\mathbf{K}) + \sum_{\mathbf{G}_{mn}\neq \mathbf{0}} \underbrace{\frac{\hat{g}(\mathbf{K})}{\hat{K}_{\text{eff}}(\mathbf{K} - \mathbf{G}_{mn})}}_{\text{第 }(m,n)\text{ 阶寄生栅瓣权重}}\,\hat{H}(\mathbf{K} - \mathbf{G}_{mn}) \tag{3.6}$$

分两种情况评估式 (3.6) 中的误差（记晶格重叠比 $\alpha \triangleq dx / w$，则 $w = dx / \alpha$）：

1. **第一周期栅瓣本底（在 $\mathbf{K} = \mathbf{G}_1$ 处，对应大扫角跨栅瓣区）**：
   真实主瓣峰值搬移至 $\mathbf{K} = \mathbf{G}_1$ 处时，其能量被单束高斯远场方向图直接衰减的倍数为：
   $$\varepsilon_{\text{grating}} = \frac{\hat{g}(\mathbf{G}_1)}{\hat{g}(\mathbf{0})} = \exp\!\left(-\frac{w^2 |\mathbf{G}_1|^2}{4}\right) = \exp\!\left(-\frac{1}{4}\cdot\frac{dx^2}{\alpha^2}\cdot\frac{16\pi^2}{3 dx^2}\right) = \exp\!\left(-\frac{4\pi^2}{3\alpha^2}\right) \tag{3.7}$$
   **看一眼这个惊人的纯数字结果（与波长、口径全无关！）**：
   - 若 $\alpha = 1.00$，栅瓣仅被压至 $\exp(-4\pi^2/3) = -114.3\text{ dB}$；
   - 若 **$\alpha = 0.80$**，栅瓣本底瞬间被压至 **$\exp(-4\pi^2/(3\times 0.64)) = 1.17\times 10^{-9} = -178.6\text{ dB}$**（完全低于双精度浮点机器噪底）！
2. **物理带宽边缘 $|\mathbf{K}| = K_A$ 处的最恶劣寄生混叠比**：
   在真实带宽边界 $\mathbf{K}_{\text{edge}}$ 沿着倒格矢 $\mathbf{G}_1$ 方向处，最邻近倒格矢镜像位于 $|\mathbf{K}_{\text{edge}} - \mathbf{G}_1| = |\mathbf{G}_1| - K_A$。其寄生混叠相对误差幅值比为：
   $$\varepsilon_{\text{edge}} = \frac{\hat{g}(|\mathbf{G}_1| - K_A)}{\hat{g}(K_A)} = \exp\!\left(-\frac{w^2}{4}\Bigl[(|\mathbf{G}_1| - K_A)^2 - K_A^2\Bigr]\right) = \exp\!\left(-\frac{w^2 |\mathbf{G}_1|^2}{4}\left(1 - \frac{2 K_A}{|\mathbf{G}_1|}\right)\right) \tag{3.8}$$
   把 $\frac{w^2 |\mathbf{G}_1|^2}{4} = \frac{4\pi^2}{3\alpha^2}$ 和 $\frac{2 K_A}{|\mathbf{G}_1|} = \frac{2\cdot (2\pi/\lambda)\sin\theta_{\text{geo,max}}}{4\pi/(\sqrt{3}\,dx)} = \sqrt{3}\,\frac{dx}{\lambda}\sin\theta_{\text{geo,max}}$ 代入式 (3.8)，要求寄生混叠严格小于容差 $\varepsilon_{\text{tol}}$（默认 $\varepsilon_{\text{tol}} = -35\text{ dB}$）：
   $$\exp\!\left[-\frac{4\pi^2}{3\alpha^2}\left(1 - \sqrt{3}\,\frac{dx}{\lambda}\sin\theta_{\text{geo,max}}\right)\right] \le \varepsilon_{\text{tol}} \tag{3.9}$$
   两边取自然对数并反解 $\frac{dx}{\lambda}$，再代入 1D 标称采样截止角定义 $\sin\theta_{\text{nyq}} = \frac{\lambda}{2 dx}$，**一行代数直接导出零经验常数闭式采样公式**：
   $$\sin\theta_{\text{nyq,req}} = \frac{\sqrt{3}}{2}\cdot\frac{\sin\theta_{\text{geo,max}}}{1 - \dfrac{3\alpha^2}{4\pi^2}\ln\!\bigl(1/\varepsilon_{\text{tol}}\bigr)} \tag{3.10}$$

---

### 3.4 四类物理角度的严格层级关系与 $0^\circ\text{–}20^\circ$ 跨栅瓣实测

在主流程 [run_dual_reflector.py](file:///d:/pythonprjts/pogbma-geminni/scripts/run_dual_reflector.py) 中，主面晶格的自动采样角由式 (3.10) 实施物理封顶：
$$\theta_{\text{nyq,auto}} = \min\!\Bigl(\max(2.0^\circ,\ 1.10\,\theta_{\text{obs,max}}),\ \theta_{\text{nyq,req}}\Bigr) \tag{3.11}$$
并且当观测扫角跨越 $\theta_{\text{nyq,req}}$ 时自动收紧重叠比至 $\alpha = 0.80$。在 15 GHz 卡塞格伦双反基准下，四类角度的精确数值与物理角色如下：

| 层级 | 物理角名称 | 闭式表达式 | 15 GHz 实测值 | 物理作用 |
| :---: | :--- | :---: | :---: | :--- |
| ① | **物理几何上限带宽** | $\theta_{\text{geo,max}}$（式 3.3） | **`5.312°`** | 副面照射场在弯曲主面上的真实空间频谱截止边界 |
| ② | **1D 采样封顶角** | $\theta_{\text{nyq,req}}$（式 3.10） | **`5.722°`** | 决定晶格间距 $dx = \lambda/(2\sin\theta_{\text{nyq,req}})$，束数封顶 **`9,961` 束** |
| ③ | **2D 六边形 Nyquist 半宽** | $\arcsin\!\bigl(\frac{2}{\sqrt{3}}\sin\theta_{\text{nyq,req}}\bigr)$ | **`6.611°`** | 六边形布里渊区半宽，留出 $1.30^\circ$ 物理无混叠保护带 |
| ④ | **第一周期栅瓣位置** | $\arcsin\!\bigl(\frac{4}{\sqrt{3}}\sin\theta_{\text{nyq,req}}\bigr)$ | **`13.313°`** | 栅瓣本底被高斯谱压制 **`-178.6 dB`**（式 3.7） |
| ⑤ | **远场观测扫角** | $\theta_{\text{obs}}$（独立输入） | **实测至 `20.0°`** | 与晶格彻底解耦，跨越栅瓣零失真！ |

**$0^\circ\text{–}20^\circ$ 跨越第一栅瓣（$12.79^\circ\text{–}13.31^\circ$）端到端实测（对标精确主面 PO）**：

| 扫角波段 | 传统按扫角布束（$\theta_{\text{nyq}}=22^\circ$） | 本文物理带宽封顶（式 3.10） | 相对主瓣峰值误差 (max / RMS) | 波段内相对误差 (max / RMS) |
| :--- | :---: | :---: | :---: | :---: |
| **`[10°, 15°]`（正跨第一栅瓣）** | `~140,000` 束（内存/算力爆炸） | **`9,223–9,961` 束（压缩 15×）** | **`-132.8 / -139.0 dB`** | **`-51.8 / -58.0 dB`** |
| **`[15°, 20°]`（远旁瓣区）** | `~140,000` 束 | **`9,223–9,961` 束（压缩 15×）** | **`-137.7 / -142.9 dB`** | **`-51.1 / -56.4 dB`** |

- **源码映射**：[dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py)（`subreflector_geometric_bandwidth_deg`, `subreflector_spatial_bandwidth_deg`）、[test_higher_order_gbma.py](file:///d:/pythonprjts/pogbma-geminni/tests/test_higher_order_gbma.py)（`test_wide_angle_grating_lobe_free_subreflector_bandwidth`）。

---

## 第 4 章 权威文献全景对标矩阵与标准引用格式

### 4.1 文献对比总表（论文第 1 章综述 & 第 3 章对比专用）

| 代表文献 / 工具 | 核心方法 | 针对电大毫米波多反射面的主要局限 | 本文对应的超越与改进 |
| :--- | :--- | :--- | :--- |
| **Deschamps (1971)** | 复源点（CSP）与高斯波束复射线理论 | 奠基理论，未涉及有边曲面绕射与级间重展开 | 为本文复曲率矩阵 $Q^i(z_i)$ 与非旁轴 Helmholtz 相位修正提供源头依据 |
| **Chou & Pathak (1997)** | 光滑带边曲面单束 GB 一致渐近闭式解 | 局部二阶曲面、二阶近场菲涅耳截断；强曲率凸副面交叉极化误差达 `+2.99 dB`；直接条件矩含干涉零点极点 | **创新点一**：提出 `Zero-Pole HP-HO-NF` 无极点加性尾部分解 + Stage 1 边界解耦，CO 提升 `+27 dB`、CX 提升 `+31 dB` |
| **Chou, Pathak & Burkholder (2001)** | 单反射面馈源角域标量 GBMA 框架 | 馈源远场标量近似、偏馈口径投影非均匀且光斑偏大、稠密 LSQ 耗时高；缺乏多反级间 $O(M\log M)$ 快速矢量重展开与 2D 远场 FFT 闭环 | **创新点一+二+三**：单反升级至统一 0-CG 斜六边形 2D-FFT（50 GHz 展开提速 `27.3×`、CO/CX 升 `+9~10 dB`、2D 立体图快 `2.86×`）；双反 15 GHz 全链路 `1.04 s`（`-77.4 / -89.8 dB`），50 GHz 偏馈 3 切面 `1.70 s`（`-77 ~ -81 dB`） |
| **Rieckmann, Rayner, Parini, Martin & Donnan (2002)** | 模块化平面过采样加窗傅里叶（Gabor）2D-FFT 衍射高斯波束法（DGBA） | 在平坦 $z=0$ 输入/输出面上做 **4D 相空间（空间 2D × 角度 2D）展开**，需执行 $M^2$ 次 $N\times N$ 2D-FFT 并产生 $(MN)^2$ 束波束；反射采用圆波束 GO 近似、衍射用平直 Kirchhoff 半平面近似 | **创新点一+二**：利用抛物面共焦一阶等圆投影不变量，将 4D 相空间压缩为 **2D 紧致斜六边形晶格**，仅需 **1 次** 0-CG 2D-FFT 反卷积（`3.5–18 ms`），零角谱扇出爆炸，且保留精确双曲率/高阶曲面绕射与全三维双极化交叉极化 |
| **Maciel & Felsen (1989, 1990)** | 扩展平面口径 Gabor 高斯波束离散展开 | 针对平面口径的 4D 相空间展开，双正交对偶窗奇异性强且束数多 | **创新点二**：利用抛物面等圆不变量 + 虚拟等圆辅助面实现 2D 紧致 0-CG 2D-FFT 展开，束数少、无奇异对偶窗 |
| **Lugara, Letrou, Shlivinski, Heyman & Boag (2003)** | 过完备 Gabor 框架波束叠加法 | 需 4D 过完备相空间框架，电大弯曲曲面束数与计算开销高 | **创新点二**：基于抛物面一阶等圆投影不变量的 2D 紧致斜六边形 0-CG 2D-FFT（`8–18 ms`、`-64.7 dB`）+ 虚拟等圆辅助面解析推进，兼顾任意偏馈/赋形与 $O(M\log M)$ 速度 |
| **McEwan & Goldsmith (1989)** | 准光高斯波束照明双反射面设计 | 基于单模/低阶准光近似，无法精确给出多反有限口径宽角远旁瓣与精细交叉极化 | **创新点一+三**：完整计入副面边缘绕射波纹与交叉极化，精确复现 $0^\circ\text{–}20^\circ$ 全角域方向图 |
| **Chou & Pathak (2004)** | 基于 GBMA 的单反射面赋形波束快速综合 | 面向单反射面；双反赋形中若直接用 PO/常规 GBMA，每步迭代需重算副面近场与级间展开 | **创新点二延伸（第 4 章桥梁）**：虚拟等圆辅助面冻结展开 + 毫秒级解析射线推进，实现双反**零重展开**快速赋形优化 |
| **Boag & Letrou (2003, 2005, 2012)** | 快速物理光学（FPO / MLPO） | 依赖面元数值求积网格，随电尺寸与级数增加仍需较长近场重构耗时 | 本工程同时实现同心环 FFT 近场 FPO + GRASP 风格解耦自动收敛（15 GHz `4.5–5.7 s` / 50 GHz 偏馈 `8.0 s`）作为高精度真值基准，而 `Full-GBMA` V2 进一步快至 `1.04 s` / `1.70 s` |
| **TICRA GRASP SE 24.0** | 商业级直接近场 PO + 自动网格收敛 | 单线程 15 GHz 双反 `9.23 s`，电尺寸增大时 $O(f^4)$ 增长 | 作为独立第三方黄金真值验证基准：本文 `Dual-FPO` 快 **1.6–2.1×**（`-85 ~ -118 dB`），`Full-GBMA` V2 快 **8.9×**（`1.04 s`, `-77.4 / -89.8 dB`） |

---

### 4.2 标准参考文献条目（全部已核实真实 DOI，可直接复制到论文）

#### IEEE 格式（适合投 IEEE TAP / AWPL / OJAP）

1. G. A. Deschamps, "Gaussian beam as a bundle of complex rays," *Electron. Lett.*, vol. 7, no. 23, pp. 684–685, Nov. 1971, doi: `10.1049/el:19710467`.
2. N. J. McEwan and P. F. Goldsmith, "Gaussian beam techniques for illuminating reflector antennas," *IEEE Trans. Antennas Propag.*, vol. 37, no. 3, pp. 297–304, Mar. 1989, doi: `10.1109/8.18725`.
3. J. J. Maciel and L. B. Felsen, "Systematic study of fields due to extended apertures by Gaussian beam discretization," *IEEE Trans. Antennas Propag.*, vol. 37, no. 7, pp. 884–892, Jul. 1989, doi: `10.1109/8.29383`.
4. J. J. Maciel and L. B. Felsen, "Gaussian beam analysis of propagation from an extended plane aperture distribution through dielectric layers. I. Plane layer," *IEEE Trans. Antennas Propag.*, vol. 38, no. 10, pp. 1607–1617, Oct. 1990, doi: `10.1109/8.59774`.
5. H.-T. Chou and P. H. Pathak, "Uniform asymptotic solution for electromagnetic reflection and diffraction of an arbitrary Gaussian beam by a smooth surface with an edge," *Radio Sci.*, vol. 32, no. 4, pp. 1319–1336, Jul.–Aug. 1997, doi: `10.1029/97RS00713`.
6. H.-T. Chou, P. H. Pathak, and R. J. Burkholder, "Novel Gaussian beam method for the rapid analysis of large reflector antennas," *IEEE Trans. Antennas Propag.*, vol. 49, no. 6, pp. 880–893, Jun. 2001, doi: `10.1109/8.931145`.
7. C. Rieckmann, M. R. Rayner, C. G. Parini, D. H. Martin, and R. S. Donnan, "Novel modular approach based on Gaussian beam diffraction for analysing quasi-optical multi-reflector antennas," *IEE Proc. Microw. Antennas Propag.*, vol. 149, no. 3, pp. 160–167, Jun. 2002, doi: `10.1049/ip-map:20020390`.
8. D. Lugara, C. Letrou, A. Shlivinski, E. Heyman, and A. Boag, "Frame-based Gaussian beam summation method: Theory and applications," *Radio Sci.*, vol. 38, no. 2, pp. VIC 27/1–VIC 27/15, Apr. 2003, doi: `10.1029/2001RS002593`.
9. A. Boag and C. Letrou, "Fast radiation pattern evaluation for lens and reflector antennas," *IEEE Trans. Antennas Propag.*, vol. 51, no. 5, pp. 1063–1068, May 2003, doi: `10.1109/TAP.2003.811498`.
10. H.-T. Chou and P. H. Pathak, "Fast Gaussian beam based synthesis of shaped reflector antennas for contoured beam applications," *IEE Proc. Microw. Antennas Propag.*, vol. 151, no. 1, pp. 13–20, Feb. 2004, doi: `10.1049/ip-map:20040250`.
11. A. Boag and C. Letrou, "Multilevel fast physical optics algorithm for radiation from non-planar apertures," *IEEE Trans. Antennas Propag.*, vol. 53, no. 6, pp. 2064–2072, Jun. 2005, doi: `10.1109/TAP.2005.848502`.
12. C. Letrou and A. Boag, "Generalized multilevel physical optics (MLPO) for comprehensive analysis of reflector antennas," *IEEE Trans. Antennas Propag.*, vol. 60, no. 2, pp. 1182–1186, Feb. 2012, doi: `10.1109/TAP.2011.2173118`.
13. K. Pontoppidan (Ed.), *GRASP Technical Description*, TICRA Engineering Consultants, Copenhagen, Denmark.

#### 国标 GB/T 7714-2015 格式（适合中文硕士学位论文）

- `[1]` DESCHAMPS G A. Gaussian beam as a bundle of complex rays[J]. Electronics Letters, 1971, 7(23): 684-685. DOI: 10.1049/el:19710467.
- `[2]` MCEWAN N J, GOLDSMITH P F. Gaussian beam techniques for illuminating reflector antennas[J]. IEEE Transactions on Antennas and Propagation, 1989, 37(3): 297-304. DOI: 10.1109/8.18725.
- `[3]` MACIEL J J, FELSEN L B. Systematic study of fields due to extended apertures by Gaussian beam discretization[J]. IEEE Transactions on Antennas and Propagation, 1989, 37(7): 884-892. DOI: 10.1109/8.29383.
- `[4]` CHOU H T, PATHAK P H. Uniform asymptotic solution for electromagnetic reflection and diffraction of an arbitrary Gaussian beam by a smooth surface with an edge[J]. Radio Science, 1997, 32(4): 1319-1336. DOI: 10.1029/97RS00713.
- `[5]` CHOU H T, PATHAK P H, BURKHOLDER R J. Novel Gaussian beam method for the rapid analysis of large reflector antennas[J]. IEEE Transactions on Antennas and Propagation, 2001, 49(6): 880-893. DOI: 10.1109/8.931145.
- `[6]` RIECKMANN C, RAYNER M R, PARINI C G, et al. Novel modular approach based on Gaussian beam diffraction for analysing quasi-optical multi-reflector antennas[J]. IEE Proceedings - Microwaves, Antennas and Propagation, 2002, 149(3): 160-167. DOI: 10.1049/ip-map:20020390.
- `[7]` LUGARA D, LETROU C, SHLIVINSKI A, et al. Frame-based Gaussian beam summation method: Theory and applications[J]. Radio Science, 2003, 38(2): VIC 27/1-VIC 27/15. DOI: 10.1029/2001RS002593.
- `[8]` BOAG A, LETROU C. Fast radiation pattern evaluation for lens and reflector antennas[J]. IEEE Transactions on Antennas and Propagation, 2003, 51(5): 1063-1068. DOI: 10.1109/TAP.2003.811498.
- `[9]` CHOU H T, PATHAK P H. Fast Gaussian beam based synthesis of shaped reflector antennas for contoured beam applications[J]. IEE Proceedings - Microwaves, Antennas and Propagation, 2004, 151(1): 13-20. DOI: 10.1049/ip-map:20040250.
- `[10]` BOAG A, LETROU C. Multilevel fast physical optics algorithm for radiation from non-planar apertures[J]. IEEE Transactions on Antennas and Propagation, 2005, 53(6): 2064-2072. DOI: 10.1109/TAP.2005.848502.
- `[11]` LETROU C, BOAG A. Generalized multilevel physical optics (MLPO) for comprehensive analysis of reflector antennas[J]. IEEE Transactions on Antennas and Propagation, 2012, 60(2): 1182-1186. DOI: 10.1109/TAP.2011.2173118.

---

## 第 5 章 盲审 / 答辩高频追问 Q&A 速查

面对非 GBMA 专业背景的答辩委员，以下 7 个问题出现频率最高，建议直接采用本口径作答：

1. **Q1：为什么不能直接把副面的 253 束高斯波束按几何光学 ABCD 矩阵直接反射打到主面（零重展开），而非要在主面上重展开一次？**
   - **标准答复**：我们已通过单束校验（单束 ABCD 轴上相对精确双曲面 PO 误差 `-55 ~ -60 dB`，确认无实现误差）与整面消融定量锁定了纯 ABCD 在强凸紧凑双反上的**三条不可逾越的物理硬界**（见第 2.1.1 节）：① **丢失副面边缘绕射**（$-12\text{ dB}$ 照射下缺失主面内区 $\pm 0.5\text{ dB}$ 菲涅耳波纹与外缘 `-4.85 dB` 真实阴影滚降，硬删外束导致 $3^\circ\text{–}5^\circ$ 远旁瓣偏低 `1–5 dB`）；② **强凸副面放大–衍射测不准下界** $w_{\text{main,min}} \approx \sqrt{\frac{2\lambda s}{\pi}(1 + s/R_{\text{eff}})} \approx 0.92\text{ m}$（实测 `0.931 m`，调细反而因衍射反弹至 `1.22 m`），大光斑在 $1\text{–}1.5\,w$ 处产生 `-11° ~ -64°` 傍轴四次相位误差，即便在无限大无边缘双曲面上叠加也会产生 `-1.1 ~ -6.8 dB` 干涉相消；③ **主面波束间距被放大至 `0.625 m`（$\theta_{\text{Nyq}} = 0.92^\circ$）**，无法分辨宽角旁瓣。因此级间重展开在物理上不可回避；而本文用 0-CG 斜六边形 2D-FFT 将重展开压到 `8–18 ms`，全链路仅 **`1.04 s`**（只比 ABCD `0.83 s` 多 `0.21 s`），最大误差与复场 RMS 却分别从 `-46.57 / -54.01 dB` 跃升 `+30.8 / +35.8 dB` 至 **`-77.36 / -89.79 dB`**。

2. **Q2：你的 2D-FFT 级间展开依赖“抛物面等圆投影”，如果主面是偏馈的或者赋形曲面，这个方法岂不是失效了？**
   - **标准答复**：不会失效。我们在物理上严格区分了“三维自由空间来波场展开”与“下游物理反射面几何”——副面辐射的自由空间场本身与主面形状无关。针对偏馈或赋形主面，我们在与来波共焦的**虚拟等圆参考辅助面**上执行 0-CG 2D-FFT 展开，再按式 (2.10) 解析推进至任意偏馈/赋形主面，全过程仍保持零 CG、零矩阵组装，且在后续主面赋形优化中可冻结波束群实现零重展开复用（已在 50 GHz 偏馈卡塞格伦与偏馈格里高利双反上验证达 `-77 ~ -86 dB` CO 与 `-70 ~ -77 dB` CX 精度）。

3. **Q3：抛物面焦点出射的圆波束在口径上的投影真的是绝对严格正圆吗？与高斯波束半径 $w$ 有关吗？为什么最终不需要额外曲面修正？**
   - **标准答复**：在一阶局部切平面近似下（$w/F \to 0$），我们证明了 $\Delta s_{\parallel,\text{tan}} \equiv \Delta z_{\text{tan}}$，从而 $r_{\perp,\text{tan}}^2 \equiv \Delta x^2 + \Delta y^2$ **严格等圆**；对于有限光斑半径 $w > 0$ 的真实弯曲主面，确实存在与 $w/F$ 成正比的 $O(\rho_m w / (2 F d_m))$ 高阶曲率与发散微扰（如 $F/D=0.6, w/F=0.019$ 时外缘仅约 $0.69\%$）。但控制变量消融实测表明，**纯 0-CG 2D-FFT 在 $F/D=0.60$ 下三维矢量拟合误差本身已低至 `-64.69 dB`（仅耗时 `~10 ms`）**，远低于第一级副面近场误差底；反而任何单圈截断式残差修正（如仅取 6 邻域）都会因二环截断偏置把 `-64.69 dB` 拉低至 `-59.51 dB`，因此常规 $F/D \ge 0.45$ 主面直接用纯 0-CG 2D-FFT 是速度与精度的全局最优，仅在极深 $F/D \le 0.35$ 场景才需改用完整 2D-FFT SPD 谱预处理 PCG。

4. **Q4：远场扫到 $20^\circ$ 已经超过了你主面波束晶格的栅瓣角度（$13.3^\circ$），为什么没有像相控阵天线那样冒出巨大的栅瓣？**
   - **标准答复**：相控阵的单元间距如果超过半波长，单元方向图很宽（类似各向同性），栅瓣压不住；但我们的“阵列单元”是宽度 $w = dx / 0.80$ 的平滑重叠高斯波束，其单束远场方向图本身是一个极窄的高斯低通滤波器！按泊松求和式 (3.7)，当重叠比 $\alpha = 0.80$ 时，单束高斯方向图在第一栅瓣角度处直接将栅瓣衰减了 $\exp(-4\pi^2/(3\alpha^2)) = -178.6\text{ dB}$；同时副面入射场自身空间带宽在 $5.312^\circ$ 就截止了，两者互不混叠，因此跨栅瓣扫到 $20^\circ$ 依然保持 `-133 ~ -143 dB` 的极高精度。

5. **Q5：你们的近场高阶公式看起来很复杂，计算开销会不会大到抵消掉 GBMA 的速度优势？**
   - **标准答复**：不会。第一，所有 1–4 阶截断矩与累积量全是无积分、无迭代的纯代数闭式公式（式 1.15–1.25）；第二，我们配合了副面 2D 切向满秩降维、3 层精确镜像对称折叠（15 GHz $8\to 3$ / 50 GHz 偏馈 $32\to 17$）、指数死对紧缩（$-20$）、逐列分块不变高阶门控（$-70\text{ dB}$）与 L3 分块 2 线程并行，使 15 GHz Stage 2 仅需 **`0.46 s`**、全链路 **`1.04 s`**（比零阶原版 `2.78 s` 快 `2.7×`，比单线程 Fortran 商业软件 GRASP SE 24.0 的 `9.23 s` 快 **`8.9×`**），50 GHz 偏馈 3 切面全链路仅 **`1.70 s`**（较 `-80 dB` Dual-FPO 快 **`4.69×`**）。

6. **Q6：为什么你们的算法和 GRASP 对标在 $15\text{ GHz}$ 精度这么高，到毫米波（如 $94\text{ GHz}$ 以上）还会保持优势吗？**
   - **标准答复**：高频化正是 GBMA 的绝对主场。PO 的计算复杂度随频率按 $O(f^4)$ 增长（副面点数 $\propto f^2$、主面点数 $\propto f^2$），而 GBMA 属于高频渐近方法，波长越短，局部曲率半径相对波长 $R_{\text{sub}}/\lambda$ 越大，高阶渐近误差反倒进一步缩小，同时波束压缩比随电尺寸增大持续扩大，提速比会从 15 GHz 的 `8.9×` 进一步跃升至数十倍量级。

7. **Q7：你们的 0-CG 2D-FFT 只是针对双反级间的特例，还是也能用于经典单反射面？与 Rieckmann (2002) 的平面 Gabor 2D-FFT、Chou (2001) 的单反角域展开有什么本质区别？**
   - **标准答复**：完全统一适用于单反射面与双反射面，且与两类经典工作存在本质差异：① **对比 Rieckmann et al. (2002)**：该文在平坦 $z=0$ 平面上做 **4D 相空间过采样加窗傅里叶展开**，需要执行 $M^2$ 次 2D-FFT 并产生 $(MN)^2$ 束波束，且仅用圆波束 GO 反射与直边 Kirchhoff 绕射；而本文利用抛物面共焦一阶等圆投影不变量，在弯曲曲面上把 4D 展开降维至 **2D 紧致斜六边形晶格**，全口径仅需 **1 次** 0-CG 2D-FFT 反卷积（`3.5–18 ms`），零角谱扇出；② **对比 Chou et al. (2001)**：该文在馈源角域做远场标量稠密最小二乘（偏馈口径落点极不均匀且丢失近场/矢量交叉极化）；本文 `HexFFTSingleGBExpansion` 直接对精确三维复磁场做 0-CG 双极化 2D-FFT 展开，在 50 GHz $500\lambda$ 偏馈单反上展开提速 **27.3×**（`1,573 ms → 57.7 ms`）、CO/CX 精度提升 **`+9~10 dB`**（达 `-64.8 / -81.0 dB` 与 `-88.3 dB`），并且与双反共享均匀斜六边形晶格，直接解锁 Stage 3 居中斜六边形 2D-FFT 远场引擎，使 `151×151` 全 2D 立体图提速 **`2.86×`**（`2.18 s`，2D/1D 误差 **`-108.7 dB`**）。
