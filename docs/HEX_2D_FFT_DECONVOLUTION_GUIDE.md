# 从 `24.5 s`（254 步 CG）到 `6.7 ms`（0 步迭代）：抛物面斜六边形 2D-FFT 双极化波束反卷积原理详解

> **阅读目标**：用本科《线性代数》《信号与系统》《电磁场与电磁波》的基础知识，从零讲透本工程如何把**三维弯曲主面上 `18,242` 个未知数（`9,121` 束 × 双极化）的稀疏线性方程组**，化简成一次 **`140 × 140` 的二维快速傅里叶变换（2D-FFT）反卷积**，在 **`6.7 ms`** 内实现 0 步迭代求解，并达到 **`-64.7 dB`** 的三维矢量场拟合精度。
>
> **对应核心源码**：[vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py#L26-L210)（`hex_xy_to_sheared_ij`、`build_hex_gaussian_fft_kernel`、`fit_hex_fft_vector_gb_beams`）与 [dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py#L591-L890)。

---

## 1. 一分钟建立物理直觉：为什么波束展开 = 图像“去模糊”？

先看我们在 15 GHz 卡塞格伦双反射面（$D = 10\text{ m} = 500\lambda,\ F = 6\text{ m}$）主面上要解决的问题：

1. **目标已知**：Stage 1 副面散射近场已经算出主面上每个位置副面照过来的真实三维复矢量磁场 $\mathbf{H}_{\text{sub}}(\mathbf{r})$（含副面边缘绕射波纹）。
2. **波束怎么摆**：俯视主面 10 米口径圆盘（$x\text{–}y$ 平面），我们铺满一层紧致**蜂窝（均匀六边形晶格）**，相邻格点水平间距 $dx = 104.2\text{ mm}$，再把每个格点垂直贴到抛物面大锅表面 $z_m = (x_m^2+y_m^2)/(4F)$ 上，得到 **`M = 9,121` 个落点 $\mathbf{O}_m$**。
3. **这 9,121 束高斯波束的物理样子（常见误区澄清）**：
   - 每一束波束的**传播方向 $\hat{\mathbf{s}}_m$** 和打在主面时的**波前曲率中心**，都严格指向/源自抛物面焦点 $\mathbf{W} = (0, 0, F)$（半径 $R_m = d_m = |\mathbf{O}_m - \mathbf{W}|$），这样反射后立刻准直为沿 $+z$ 轴的平面波；
   - **但它们的束腰（物理发射“灯头”）不在 $6\text{ m}$ 远的焦点上**，而是悬在各自落点 $\mathbf{O}_m$ 往回退仅 $L_{\text{eff}} \approx 0.66\text{ m}$ 处（由 $Q_0 = \frac{1}{d_m} - j\frac{2}{k w_{\text{spot}}^2}$ 反求 $\frac{1}{Q_0} = L_{\text{eff}} + j b_{\text{eff}} \approx 0.66 + j\,1.88\text{ m}$）。它们是一排贴近主面的“**等效高清小手电筒阵列**”，所以能打出极细的光斑 $w_{\text{spot}} = 115.8\text{ mm}$（突破焦点直照衍射极限 $276\text{ mm}$）来精细复刻副面绕射波纹。
4. **为什么必须解方程（而不能直接把近场值当权重）？**
   因为每束波束的光斑半径 $w_{\text{spot}} = 115.8\text{ mm}$ **大于**相邻格点间距 $dx = 104.2\text{ mm}$，相邻光斑严重重叠：
   - 距离 1 格（6 个最近邻）：光斑重叠幅值 $e^{-(104.2/115.8)^2} = e^{-0.81} \approx \mathbf{0.445}$；
   - 距离 $\sqrt{3}$ 格（6 个次近邻）：重叠幅值 $e^{-3\times 0.81} \approx \mathbf{0.088}$；
   - 距离 2 格（6 个第三近邻）：重叠幅值 $e^{-4\times 0.81} \approx \mathbf{0.039}$。
   如果你直接拿某点近场值当作波束权重 $c_m$，9,121 束叠加起来后，每个格点都会被四周邻居的光斑尾巴“叠高好几倍”，并且把副面的精细菲涅耳波纹彻底“高斯模糊”掉！

   用图像处理的语言翻译：
   - **正问题（模糊化）**：把每个手电筒的未知复亮度 $\mathbf{c}$ 与高斯光斑核 $K_1$ 做卷积，得到主面上实际叠出来的总场 $\mathbf{H}_{\text{sub}} = K_1 * \mathbf{c}$；
   - **逆问题（去模糊 / 反卷积）**：已知目标清晰场 $\mathbf{H}_{\text{sub}}$ 和已知光斑核 $K_1$，反求每个手电筒的复权重 $\mathbf{c}$！

   这在数学上就是求解一个 $2M \times 2M = 18{,}242 \times 18{,}242$ 阶联立复线性方程组：
   $$\sum_{n=1}^{M} \Bigl[c_{n,x}\,\mathbf{g}_{n,1}(\mathbf{O}_m) + c_{n,y}\,\mathbf{g}_{n,2}(\mathbf{O}_m)\Bigr] = \mathbf{H}_{\text{sub}}(\mathbf{O}_m), \qquad m = 1, \dots, M \tag{1}$$

---

## 2. 为什么原本不能直接用 2D-FFT？——三大数学障碍与三步精确化解

如果你直接盯着式 (1)，会觉得它**绝对不可能**用 2D-FFT 求解，因为横在面前有**三座大山**：

| 障碍 | 表面上为什么不能做 2D-FFT？ | 我们的数学化解钥匙 |
| :--- | :--- | :--- |
| **障碍 ①：剧烈相位振荡** | 不同位置到焦点的距离 $d_m \in [6.0, 7.04]\text{ m}$ 差了 50 多个波长，$e^{-jk z_i}$ 随位置剧烈震荡，完全不平移不变 | **焦距球面相位剥离**：两边同乘 $e^{+jk d_m}$，快速振荡相位与波束自身传播相位严格抵消！ |
| **障碍 ②：三维弯曲抛物面** | 主面是个深度 1 米多、边缘倾角 $45^\circ$ 的三维大锅，斜射光斑被拉成椭圆，看似不同半径处卷积核形状都不一样 | **抛物面一阶等圆投影不变量**：证明切向拉伸 $1/\cos\theta_i$ 与口径投影 $\cos\beta$ 严格抵消，口径投影恒为等大正圆！ |
| **障碍 ③：蜂窝六边形非矩形** | `fft2` 只能处理矩形二维数组 `A[i, j]`，而蜂窝六边形的奇数行比偶数行错开半格，怎么放进 `fft2`？ | **斜坐标系整数映射**：把六边形晶格双射到非负整数矩阵 `(ip, iq)`，欧氏距离在整数网格上依然严格只依赖索引差 $(\Delta p, \Delta q)$！ |

下面把这三步化简**一步不跳地**推给你看：

---

### 化简 ①：焦距球面相位剥离（把剧烈振荡的电磁波变成纯实数高斯核）

看第 $n$ 束波束在相邻格点 $\mathbf{O}_m$ 处产生的场（[vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py#L6-L7)）：
$$\mathbf{g}_{n,\nu}(\mathbf{O}_m) = \frac{L_n + j b_n}{L_n + \Delta s_\parallel + j b_n}\exp\!\left(-j k \Delta s_\parallel - \frac{j k}{2} Q_n(\Delta s_\parallel)\, r_\perp^2\right)\Bigl(\hat{\mathbf{e}}_{\nu,n} - Q_n \xi_\nu \hat{\mathbf{s}}_n\Bigr) \tag{2}$$
其中 $\Delta s_\parallel = (\mathbf{O}_m - \mathbf{O}_n)\cdot\hat{\mathbf{s}}_n$ 是从 $\mathbf{O}_n$ 到 $\mathbf{O}_m$ 沿第 $n$ 束波轴的轴向距离，$r_\perp^2 = |\mathbf{O}_m - \mathbf{O}_n|^2 - \Delta s_\parallel^2$ 是垂直于波轴的横距平方。

把复曲率 $Q_n(0) = \frac{1}{d_n} - j\frac{2}{k w_{\text{spot}}^2}$ 代入式 (2) 的指数项，拆开**虚部（相位）**与**实部（高斯幅度衰减）**：
$$\exp\!\left(-j k \Delta s_\parallel - \frac{j k}{2}\left(\frac{1}{d_n} - j\frac{2}{k w_{\text{spot}}^2}\right) r_\perp^2\right) = \underbrace{\exp\!\left(-j k\left[\Delta s_\parallel + \frac{r_\perp^2}{2 d_n}\right]\right)}_{\text{纯相位项（以焦点 }\mathbf{W}\text{ 为中心的球面波！）}} \cdot \underbrace{\exp\!\left(-\frac{r_\perp^2}{w_{\text{spot}}^2}\right)}_{\text{纯实数高斯衰减项}} \tag{3}$$

现在看那个纯相位项里的几何量 $\Delta s_\parallel + \frac{r_\perp^2}{2 d_n}$！从焦点 $\mathbf{W}$ 看向 $\mathbf{O}_m$ 和 $\mathbf{O}_n$，用勾股定理展开精确焦距 $d_m = |\mathbf{O}_m - \mathbf{W}|$：
$$d_m = \sqrt{(d_n + \Delta s_\parallel)^2 + r_\perp^2} = (d_n + \Delta s_\parallel)\sqrt{1 + \frac{r_\perp^2}{(d_n + \Delta s_\parallel)^2}} \approx d_n + \Delta s_\parallel + \frac{r_\perp^2}{2 d_n}$$
移项立得：
$$\Delta s_\parallel + \frac{r_\perp^2}{2 d_n} \approx d_m - d_n \quad \Longrightarrow \quad \exp\!\left(-j k\left[\Delta s_\parallel + \frac{r_\perp^2}{2 d_n}\right]\right) \approx e^{-j k d_m} \cdot e^{+j k d_n} \tag{4}$$

**神奇的事情发生了！** 把式 (4) 代回方程组 (1)，并在方程组两边**同时乘以 $e^{+j k d_m}$**，同时定义两个“剥离了球面相位后的慢变复数”：
- **慢变目标场**：$h_\nu[m] \triangleq e^{+j k d_m}\bigl(\mathbf{H}_{\text{sub}}(\mathbf{O}_m)\cdot \hat{\mathbf{e}}_{\nu,m}\bigr)$（对应代码 `hx_env = np.sum(H_at_beams * e1_ext, axis=1) * ph_pos`）
- **慢变波束权重**：$\tilde{c}_\nu[n] \triangleq e^{+j k d_n}\, c_{n,\nu}$

于是 $e^{+j k d_m}$ 与 $e^{-j k d_m}$ 精确相消，$e^{+j k d_n}$ 吸收进 $\tilde{c}_\nu[n]$，相邻波束间极化基近似平行（$\hat{\mathbf{e}}_{\nu,n}\cdot\hat{\mathbf{e}}_{\mu,m} \approx \delta_{\nu\mu}$），剧烈振荡的电磁波方程瞬间脱胎换骨为**纯实数核方程**（且 $x, y$ 两个极化通道自然解耦！）：
$$h_\nu[m] \approx \sum_{n=1}^{M} \exp\!\left(-\frac{r_\perp^2(\mathbf{O}_m, \mathbf{O}_n)}{w_{\text{spot}}^2}\right)\,\tilde{c}_\nu[n], \qquad \nu \in \{x, y\} \tag{5}$$

---

### 化简 ②：抛物面一阶等圆投影不变量（把三维垂距 $r_\perp^2$ 变成口径平面平移不变距离 $\Delta\rho^2$）

现在看式 (5) 里的三维垂距平方 $r_\perp^2(\mathbf{O}_m, \mathbf{O}_n)$：在普通曲面上，它既依赖 $\mathbf{O}_m$ 的位置（倾角不同拉伸不同），又依赖方向，仍然不是平移不变的。**但抛物面有独一无二的几何巧合！**

设 $\mathbf{O}_n = (x_n, y_n, z_n)$ 在抛物面 $z = (x^2+y^2)/(4F)$ 上，焦距 $d_n = F + z_n$，射线方向 $\hat{\mathbf{s}}_n = \frac{1}{d_n}(x_n, y_n, z_n - F)$。当邻点在口径面偏离 $(\Delta x, \Delta y) = (x_m - x_n, y_m - y_n)$ 时，落在 $\mathbf{O}_n$ 处**一阶局部切平面**上的高度增量为：
$$\Delta z_{\text{tan}} = \frac{\partial z}{\partial x}\Delta x + \frac{\partial z}{\partial y}\Delta y = \frac{x_n\Delta x + y_n\Delta y}{2F}$$
计算它沿波轴 $\hat{\mathbf{s}}_n$ 的投影 $\Delta s_{\parallel,\text{tan}}$：
$$d_n\,\Delta s_{\parallel,\text{tan}} = x_n\Delta x + y_n\Delta y + (z_n - F)\frac{x_n\Delta x + y_n\Delta y}{2F} = (x_n\Delta x + y_n\Delta y)\frac{F + z_n}{2F} = d_n\,\Delta z_{\text{tan}}$$
消去 $d_n$，得到**严格恒等式**：
$$\Delta s_{\parallel,\text{tan}} \equiv \Delta z_{\text{tan}} \tag{6}$$
代入垂直距离平方公式，两个 $\Delta z_{\text{tan}}^2$ **一正一负精确抵消**：
$$r_{\perp,\text{tan}}^2 = \bigl(\Delta x^2 + \Delta y^2 + \Delta z_{\text{tan}}^2\bigr) - \Delta s_{\parallel,\text{tan}}^2 \equiv \mathbf{(x_m - x_n)^2 + (y_m - y_n)^2} \tag{7}$$

**物理意义**：无论你在抛物面中心（$0^\circ$）还是 $45^\circ$ 最外缘，焦点射出的圆波束打在切面上沿径向拉长 $1/\cos\theta_i$、垂直投影回口径面再缩短 $\cos\beta$；因为抛物面恒满足入射角等于坡角 $\theta_i \equiv \beta$，两者严格抵消！
> *严谨注记*：对于有限光斑 $w > 0$，真实抛物面相对切平面还有曲率矢高 $\delta z_{\text{curv}} = \Delta\rho^2/(4F)$ 与斜入射轴向发散，共同带来 $O\bigl(\frac{\rho w}{2 F d_n}\bigr)$ 量级的微小残差（在 $F/D=0.6, w/F=0.019$ 时仅 $\sim 0.69\%$，整面拟合误差低至 **`-64.7 dB`**）。

把式 (7) 代入式 (5)，方程立刻化为**口径平面上的严格平移不变二维卷积**：
$$h_\nu(x_m, y_m) \approx \sum_{n=1}^{M} \exp\!\left(-\frac{(x_m - x_n)^2 + (y_m - y_n)^2}{w_{\text{spot}}^2}\right)\,\tilde{c}_\nu(x_n, y_n) \tag{8}$$

---

### 化简 ③：斜坐标系整数映射（如何把“蜂窝六边形”塞进矩形 `fft2`？）

这是很多初学者最容易卡住的地方：**蜂窝六边形的奇数行比偶数行右移半格，根本不是正方形网格，怎么用标准的矩形 `np.fft.fft2`？**

秘密在于用线性代数的**斜基底**（[vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py#L26-L51) `hex_xy_to_sheared_ij`）：
选两条夹角 $60^\circ$ 的晶格基矢：
$$\mathbf{a}_1 = \begin{pmatrix} dx \\ 0 \end{pmatrix}, \qquad \mathbf{a}_2 = \begin{pmatrix} \frac{1}{2}dx \\ \frac{\sqrt{3}}{2}dx \end{pmatrix} \tag{9}$$
那么**蜂窝上的任意一个格点 $(x, y)$，都可以唯一表示成一对整数 $(p, q) \in \mathbb{Z}^2$ 的线性组合**：
$$\begin{cases}
x = \bigl(p + \frac{1}{2}q\bigr)\,dx \\
y = \frac{\sqrt{3}}{2}q\,dx
\end{cases} \quad \Longleftrightarrow \quad
\begin{cases}
q = \operatorname{round}\!\left(\dfrac{y}{\frac{\sqrt{3}}{2}dx}\right) \\[8pt]
p = \operatorname{round}\!\left(\dfrac{x - \frac{1}{2}q\,dx}{dx}\right)
\end{cases} \tag{10}$$

```text
  物理口径面 (x, y) 的蜂窝晶格（60° 斜排）           整数数组索引 (ip, iq)（标准矩形矩阵！）
                                                         iq
      ●     ●     ●     ●    (q=2, x 移 1.0dx)            2 |  ●   ●   ●   ●
        ●     ●     ●     ●  (q=1, x 移 0.5dx)   ====>    1 |  ●   ●   ●   ●
      ●     ●     ●     ●    (q=0, x 移 0.0dx)            0 |  ●   ●   ●   ●
                                                            +-----------------> ip
                                                               0   1   2   3
```

现在检验最关键的一步：**把蜂窝“拉直”成普通矩形二维数组 `grid[ip, iq]` 之后，两点间的真实物理距离平方还满足平移不变性吗？**
直接把式 (10) 相减，记索引差 $\Delta p = p_m - p_n,\ \Delta q = q_m - q_n$：
$$\begin{aligned}
(x_m - x_n)^2 + (y_m - y_n)^2 &= \left[\left(\Delta p + \frac{1}{2}\Delta q\right)dx\right]^2 + \left[\frac{\sqrt{3}}{2}\Delta q\,dx\right]^2 \\
&= dx^2\Bigl(\Delta p^2 + \Delta p\,\Delta q + \frac{1}{4}\Delta q^2 + \frac{3}{4}\Delta q^2\Bigr) \\
&= dx^2\Bigl(\mathbf{\Delta p^2 + \Delta p\,\Delta q + \Delta q^2}\Bigr)
\end{aligned} \tag{11}$$
**只依赖于索引差 $(\Delta p, \Delta q)$，与绝对位置 $(p_m, q_m)$ 完全无关！！**

这就意味着：**物理空间里蜂窝六边形上的二维高斯叠加，在整数数组 `grid[ip, iq]` 上就是 100% 标准的矩形二维离散卷积**！
$$h_\nu[p, q] = \sum_{p', q'} K_1[p - p',\ q - q']\,\tilde{c}_\nu[p', q'], \qquad K_1[\Delta p, \Delta q] = \exp\!\left(-\frac{dx^2}{w_{\text{spot}}^2}\bigl(\Delta p^2 + \Delta p\,\Delta q + \Delta q^2\bigr)\right) \tag{12}$$

由《信号与系统》最经典的**二维离散卷积定理**：空域循环卷积 $\Longleftrightarrow$ 频域逐点相乘：
$$\operatorname{FFT}_2(h_\nu) = \operatorname{FFT}_2(K_1) \odot \operatorname{FFT}_2(\tilde{c}_\nu)$$
移项做一次逐点复数除法，再做一次逆 2D-FFT，**0 步迭代直接解出全部 9,121 束波束的双极化复权重**！
$$\tilde{c}_\nu = \operatorname{IFFT}_2\!\left(\frac{\operatorname{FFT}_2(h_\nu)}{\hat{K}_1 + \lambda_{\text{reg}}\max(\hat{K}_1)}\right), \qquad c_{m,\nu} = e^{-j k d_m}\,\tilde{c}_\nu[p_m, q_m] \tag{13}$$

---

## 3. 工程成败的 4 个魔鬼细节（如何保证零振铃、高精度、不爆炸？）

如果只照搬式 (13) 而不处理下面 4 个细节，FFT 结果会在圆盘边缘剧烈震荡甚至直接发散。工程中通过 4 个设计彻底解决：

### 细节 ①：三层同心圆延拓 + 余弦光滑窗（消灭圆边界吉布斯振铃）
2D-FFT 的数学前提是**周期延拓**。如果在主面物理半径 $a_{\text{main}} = 5.0\text{ m}$ 处突然把场一刀切零（阶跃跳变），FFT 频域除完后会在主面边缘激发出剧烈的吉布斯振铃！因此 [dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py#L603-L638) 设计了三层同心区域：
1. **核心保留区（$\rho \le a_{\text{main}} + 2.0\,w_{\text{spot}}$，`keep_mask`）**：覆盖 10 米物理主面 + 外扩 $2w$ 边缘绕射光环（恰好是 `9,121` 束有效波束），内部窗值恒为 **`1.0`（零畸变）**；
2. **缓冲平台区（$a_{\text{main}} + 2.0w < \rho \le a_{\text{main}} + 2.5w$）**：继续保持窗值为 `1.0`，把外圈余弦衰减与有效区物理隔离；
3. **余弦衰减过渡区（$a_{\text{main}} + 2.5w < \rho \le a_{\text{main}} + 4.5w$）**：施加 $w_{\text{win}}(\rho) = \frac{1}{2}\bigl(1 + \cos(\pi u)\bigr)$ 将入射场光滑压到 `0`（总延拓格点约 `11,500` 个），消除跳变；FFT 解完后用 `keep_mask` 把最外圈丢弃，只留内部毫无振铃的 `9,121` 束！

### 细节 ②：周期卷绕核与零填充 `pad = 16`（`140 × 140` 怎么算出来的？）
- 在 15 GHz 主面上，延拓圆盘在斜整数坐标 `(ip, iq)` 上的跨度约为 `120 × 120`；
- 加上防循环卷积首尾混叠的零填充缓冲 `pad = 16`，再经 `scipy.fft.next_fast_len(120 + 16)` 向上取整到因子仅含 $2, 3, 5, 7$ 的最快 FFT 长度，就得到了 **`Np × Nq = 140 × 140`**（$140 = 2^2 \times 5 \times 7$）！
- 构造卷积核 $K_1[\Delta p, \Delta q]$ 时，负偏移必须按周期卷绕放到数组末尾（否则相位会移位！），代码 [vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py#L68-L75) 仅用两行优雅实现：
  ```python
  dp = np.where(dp <= Np // 2, dp, dp - Np)   # 0, 1, ..., 70, -69, ..., -1
  dq = np.where(dq <= Nq // 2, dq, dq - Nq)
  ```
- 由于 $K_1[-\Delta p, -\Delta q] \equiv K_1[\Delta p, \Delta q]$ 是严格的**中心偶对称实函数**，其二维傅里叶变换 $\hat{K}_1(u, v)$ 在理论上**严格为实偶函数**，因此代码直接取 `np.real(np.fft.fft2(K))`，省去一半复数运算。

### 细节 ③：Tikhonov / Wiener 正则化（`reg_rel = 1e-4`）
因为六边形重叠比 $\alpha = dx / w = 0.90$，高斯核频谱 $\hat{K}_1(u, v)$ 在布里渊区最高频角落会衰减到峰值的 $\sim 10^{-2}$ 甚至更小；如果直接硬除以 $\hat{K}_1$，任何极微小的数值噪声或弯曲面残差都会在高频被放大几百倍。加上相对下界：
$$\hat{K}_{1,\text{reg}}(u, v) = \max\bigl(\hat{K}_1(u, v),\, 0\bigr) + 10^{-4}\max(\hat{K}_1) \tag{14}$$
这等价于求解带最优 Tikhonov 正则项 $\min \|\mathbf{A}_{\text{2D}}\tilde{\mathbf{c}} - \mathbf{h}\|_2^2 + \lambda\|\tilde{\mathbf{c}}\|_2^2$ 的闭式 Wiener 反卷积：在有效物理带宽内 $\hat{K}_1 \gg 10^{-4}\max(\hat{K}_1)$ 几乎零失真，在高频噪底处自动稳健压噪、绝不除零。

### 细节 ④：双极化一步批量并行求解
代码 [vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py#L179-L186) 开辟一个三维张量 `grid = np.zeros((2, 140, 140), dtype=complex128)`：
- `grid[0, ip, iq] = hx_env`（主极化通道）
- `grid[1, ip, iq] = hy_env`（交叉极化通道）
两层共享同一张实频谱 `K1_hat`，用一次批量 `np.fft.ifft2(np.fft.fft2(grid, axes=(1, 2)) / K1_hat[None, :, :], axes=(1, 2))` 同时解出 `c_x` 和 `c_y`！

---

## 4. 算一笔账：为什么能从 `24.5 s`（254 步 CG）暴降到 `6.7 ms`（快 3,600×）？

以 15 GHz 双反（`M = 9,121` 束，双极化 `18,242` 未知数）为例，逐行对照两种算法的工作量：

```mermaid
flowchart TD
    subgraph Old["传统曲面稀疏最小二乘 + CG (24.48 s)"]
        O1["cKDTree 邻域搜索 + 构建 25,000×18,242 稀疏矩阵 (~3.5 s)"] --> O2["254 步共轭梯度迭代：每步 2 次大规模复稀疏矩阵乘 SpMV (~21.0 s)"]
    end
    subgraph New["本文 0-CG 斜六边形 2D-FFT (6.7 ms)"]
        N1["hex_xy_to_sheared_ij 整数映射 (0.4 ms)"] --> N2["构造 140×140 核频谱 K1_hat (0.8 ms)"]
        N2 --> N3["填表 + 2层批量 fft2 / 逐点除法 / ifft2 (4.8 ms)"]
        N3 --> N4["恢复 exp(-jk d_m) + keep_mask 截留 9,121 束 (0.7 ms)"]
    end
```

| 指标 | 传统稀疏最小二乘 + CG (`local_sparse`) | 本文 0-CG 斜六边形 2D-FFT (`hex_fft`) | 加速 / 压缩倍数 |
| :--- | :---: | :---: | :---: |
| **测试点数** | `~25,000` 点（需 `0.58×` 加密测试网 + 贴边环） | `~11,500` 点（直接在延拓波束中心求值） | 减少 **2.2×** |
| **矩阵内存占用** | `> 200 MB` 稀疏矩阵（25,000 行 × ~102 非零元 × 双极化） | **`0.6 MB`**（仅一张 `2×140×140` 复数组，**零矩阵组装**） | 节省 **> 300×** |
| **迭代步数** | 254 步 CG（每步 `A v` + `A^H r` 两次全矩阵乘） | **0 步迭代**（单次非迭代闭式解） | $\infty$ |
| **浮点运算量** | $254 \times 2 \times 2.5\times 10^6 \times 4 \approx 5\times 10^9$ FLOPs | $2 \times 2 \times 140^2 \log_2(140^2) \approx 1.1\times 10^6$ FLOPs | 减少 **~4,500×** |
| **实测墙钟耗时** | **`24.48 s`**（混合精度优化后仍需 `1.70 s`） | **`6.7 ms`** | 提速 **3,650×**（较混合精度 **254×**） |

---

## 5. 精度边界与工程推广：它有多准？偏馈/赋形主面还能用吗？

### 5.1 剥离 Stage 1 噪声底的控制变量三维精度实测

用精确光滑 CSP 馈源直接照射不同焦径比 $F/D$ 的弯曲抛物面，检验纯 `0-CG 2D-FFT` 重构三维弯曲矢量场的真实精度：

| 抛物面深浅 $F/D$ | 相对光斑 $w/F$ | 波束数 $M$ | 纯 0-CG 2D-FFT 3D 拟合误差 | 说明 |
| :---: | :---: | :---: | :---: | :--- |
| **`0.60`（标准卡塞格伦主面）** | `0.019` | `9,403` | **`-64.69 dB`** (`5.8e-4`) | 远优于 Stage 1 副面误差底，无需任何额外修正 |
| **`0.45`（中深抛物面）** | `0.045` | `3,205` | **`-55.64 dB`** | 纯 0-CG 2D-FFT 依然高精度成立 |
| **`0.35`（极深抛物面）** | `0.080` | `1,765` | `-45.39 dB` | 若需更高精度，可启用 `make_hex_fft_spd_preconditioner` 谱预处理跑 1–2 步完整 PCG |

> **为什么不再默认叠加“6 邻域曲面缺陷修正”？** 控制变量消融证实，高斯核在第二圈 12 个次近邻上仍有约 $9\%$ 权重，仅截取第一圈 6 最近邻作差会引入约 `-60 dB` 的二环截断偏置，使 $F/D=0.60$ 下的 `-64.69 dB` 反而倒退至 `-59.51 dB`，且多花 `65 ms`。因此默认直接采用纯 0-CG 2D-FFT，既最快又最准！

### 5.2 偏馈主面与任意赋形主面如何照样享用 `6.7 ms` 2D-FFT？

1. **偏馈抛物面（已实测 50 GHz 偏馈卡塞格伦 & 偏馈格里高利）**：
   抛物面的一阶等圆投影不变量 $\Delta s_{\parallel,\text{tan}} \equiv \Delta z_{\text{tan}}$ 对**整个父抛物面处处成立**（不要求口径圆心在原点！）。只需在 `hex_xy_to_sheared_ij` 前减去口径偏置 `(ox, oy)` 对齐整数原点，0-CG 2D-FFT **原封不动直接适用**（50 GHz 偏馈双反中实测仅 **`6.6–8.5 ms`**！）。
2. **任意赋形反射面（Zernike / B 样条赋形面，[virtual_aux.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/virtual_aux.py)）**：
   利用“副面散射到自由空间的来波场与下游主面形状无关”的物理事实，先在共焦的**虚拟标准抛物面 $\Sigma_{\text{aux}}$** 上做 `~7 ms` 0-CG 2D-FFT 展开并冻结 9,121 束波束，再沿各波束轴向解析推进 $\Delta s_m$ 落位到任意赋形主面（`< 5 ms`）——**不仅让赋形面也用上 2D-FFT，还在主面赋形优化循环中省掉了全部副面近场重算与重展开！**
