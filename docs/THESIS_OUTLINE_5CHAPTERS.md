# 硕士学位论文五章细化写作提纲（v2.0）：《毫米波反射面系统的电磁特性快速分析方法研究》

> **适用对象**：西安电子科技大学 · 电子工程学院 · 电磁场与微波技术硕士学位论文  
> **版本说明（v2.0 全面升级）**：在初版五章均衡架构基础上，系统融入了近期全部硬核研究进展与关键原文献对标——包括 **Martini & Maci (PIER 2015)** 辐射场物理自由度 $N_{\text{DoF}}$ / 光学扩展量守恒与 SWE→CSP 理论、**Rieckmann et al. (IEE MAP 2002)** 模块化双反 DGBA 四维度直接对标、**Jacobi-Bessel / Sørensen 二阶 FFT / TICRA 多层 MLPO** 谱系定位、**四重物理束数上限与 `-55 dB` 自适应包络谱选束判据**、**四级边缘复鞍点极速求解器**、**Hybrid GBMA–FPO 场景自适应选型矩阵**，以及**曲率监控多保真度（Multi-Fidelity）零重展开赋形**。  
> **配套推导与代码映射**：本提纲与 [THESIS_INNOVATIONS_AND_FORMULAS.md](file:///d:/pythonprjts/pogbma-geminni/docs/THESIS_INNOVATIONS_AND_FORMULAS.md)、[EDGE_SADDLE_POINT_FAST_SOLVER.md](file:///d:/pythonprjts/pogbma-geminni/docs/EDGE_SADDLE_POINT_FAST_SOLVER.md)、[GBMA_BEAM_COUNT_EVALUATION.md](file:///d:/pythonprjts/pogbma-geminni/docs/GBMA_BEAM_COUNT_EVALUATION.md) 及工程各模块严格一一对应；全篇以**“毫米波单/多反射面高精度快速电磁分析方法”**为绝对主轴（占比 $> 90\%$），将**主面赋形优化**精准收束为第 4.4 节工程闭环验证（占 ~5 页），既完整兑现开题承诺，又杜绝结构拼盘与头重脚轻。

---

## 0. 全文顶层架构与篇幅均衡预算

### 0.1 全文递进逻辑主线

```mermaid
flowchart LR
    C1["第1章 绪论\n(背景·PO/MLPO/JB与三派GBS谱系·科学问题)"] --> C2["第2章 理论基础与数值基准\n(微分几何·惠更斯CSP·自适应FPO/PTD·经典GBMA/LG/ABCD瓶颈)"]
    C2 --> C3["第3章 统一快速展开、束数律与远近场快算\n(虚拟辅助面0-CG 2D-FFT·DoF与四重束数律·四级鞍点·混合GBMA-FPO)"]
    C3 --> C4["第4章 强曲率双反高精度级联与赋形验证\n(Zero-Pole HP-HO-NF·Stage1加速·对标GRASP/Rieckmann·多保真度赋形)"]
    C4 --> C5["第5章 总结与展望\n(四大创新·适用边界·SWE-CSP/GSM等前沿延伸)"]
```

### 0.2 五章实际篇幅与公式/实验负载预算（目标正文 65–72 页，约 3.3–3.9 万字）

| 章节 | 建议章标题 | 核心定位 | 预计页数 | 篇幅占比 | 当前实验/代码就绪度 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **第 1 章** | 绪论 | 选题背景、PO/MLPO/JB 与三派 GBS/CSP 文献谱系、直接对标标杆与四大科学问题 | 8–9 页 | ~13% | ✅ 文献与原文已核实 |
| **第 2 章** | 毫米波反射面 FPO 与 GBMA 基础理论及数值基准 | 通用微分几何、惠更斯 CSP 馈源、**改进 FPO 精确基准（含 $dS\to dx\,dy$ + 轴向 Chebyshev + 2D-NUFFT 与自动收敛）**、经典 GBMA/LG/ABCD 瓶颈诊断 | 13–14 页 | ~19% | ✅ 代码与 GRASP 对标就绪 |
| **第 3 章** | 统一快速 0-CG 2D-FFT 展开、物理束数律与远/近场快算引擎 | 虚拟等圆辅助面 0-CG 2D-FFT、$N_{\text{DoF}}$ 与四重束数律 + `-55 dB` 自适应谱判据、四级边缘复鞍点与 GBMA 远/近场快算、单反全场景验证 | 20–21 页 | **~30%** | ✅ 全频段远/近场/离焦/鞍点/束数数据就绪 |
| **第 4 章** | 强曲率双反射面高精度级联 GBMA 与多保真度赋形验证 | 副面无极点高阶近场与倾斜椭圆口径、Stage 1 加速、双反全构型扫频与 Rieckmann 对标、曲率监控多保真度零重展开赋形 | 20–22 页 | **~31%** | ✅ 4.1–4.3 就绪；🔧 4.4.2 闭环优化算例待补 |
| **第 5 章** | 总结与展望 | 核心学术创新凝练（算法加速与并行工程解耦）、客观适用边界、SWE→CSP 与 CSP-GSM 等前沿展望 | 4–5 页 | ~7% | ✅ 可随初稿直接成文 |
| **合计** | — | **第 3、4 章严格对称（各 ~21 页），快速分析主轴占 >90%** | **65–71 页** | **100%** | — |

### 0.3 四大核心学术创新与开题闭环映射表

> **写作铁律（防审稿质疑）**：严格将**数学/物理算法创新**与**底层数值并行工程（Numba / 多线程 1T vs 8T 消融）**解耦表述——核心创新归于模型与复杂度降阶，多线程与向量化仅作为单/多核消融验证展示。

| 创新点 / 开题项 | 核心内容与突破指标 | 正文对应位置 | 学术定位（区别于现有方法） |
| :--- | :--- | :---: | :--- |
| **创新点 1（强曲率副面高精度）**<br/>对应开题研究内容 2 & 关键问题 2 | **无极点半平面条件高斯高阶近场闭式解（`Zero-Pole HP-HO-NF`）** + 倾斜椭圆口径投影 + 2D 正交切向基/光环解耦 + 三层零误判镜像折叠；CO 提精 `+27 dB`、CX `+31 dB`，副面传播提速 `3.13×` | 第 4.1–4.2 节 | 突破 Chou–Pathak (1997) 二阶截断与 Rieckmann (2002) 舍弃像散/直边半平面局限；定量证明纯 ABCD 三条硬物理边界 |
| **创新点 2（统一快展与信息论束数律）**<br/>对应开题关键问题 3 | **虚拟等圆辅助面 0-CG 斜六边形 2D-FFT 展开 + 射线推进**（`24.5 s → 4–15 ms`, `1,600×+`）+ **基于 $N_{\text{DoF}}$ / 光学扩展量的四重物理束数律与 `-55 dB` 包络谱自适应选束**（束数 `-43.8% ~ -81.8%` 无损） | 第 3.1–3.2 节 | 剥离球面波载波将平面 4D Gabor 自由度压缩 **~35×**；在临界 Gabor / 过采样框架 / 最小二乘三代演进中开辟 $O(M\log M)$ 降维解析反演；统一解释“数十束 vs 数千束”之谜 |
| **创新点 3（远/近场四级鞍点与混合引擎）**<br/>对应开题研究内容 1–2 | **内区 2D Chebyshev QR 低秩模态压缩** + **四级边缘复鞍点极速求解器**（二次解析初值 + 安全三阶 Halley + 2D 锚点延拓 + 零三角鞍前预剪枝 + Numba 寄存器融合，独立鞍点 `21.1×` / 1T `3.7×`）+ **双反 Hybrid GBMA–FPO 路由**（复用第 2.2.2 节后端） | 第 2.2.2 节、第 3.3 节、第 4.3 节 | 攻克大口径高动态范围下边缘复超越方程求解瓶颈；破解双反 2D 立体图束数–节点守恒律，实现全场景自适应路由 |
| **创新点 4（工程闭环：多保真度零重展开赋形）**<br/>对应开题研究内容 3 | **冻结级间展开的射线推进 + 局部三阶曲率监控护栏 $\eta_{\text{curv}}$ + Multi-Fidelity 双反赋形框架**（单轮迭代提速 `7.1×–9.8×`、含收敛 `12×–17×`，Dual-FPO 独立复核） | 第 3.1.3 节、第 4.4 节 | 相对 Jacobi-Bessel 免去每轮二维曲面重积分，相对传统固定腰宽 GB 综合增设曲率失真护栏与精确 FPO 锚定 |
| **基准闭环（开题研究内容 1 & 关键问题 1）** | **全面改进的 GRASP 风格自动收敛 FPO/PTD 精确基准**（极坐标环 FFT 近场 + 饱和零插值 + `$dS\to dx\,dy$` 轴向 Chebyshev 2D-NUFFT 远场 + 解耦自动收敛），明确区分单层/环 FFT FPO 与 GRASP 多层 MLPO，15 GHz 双反对标 GRASP 差值 `-113.5 dB`、提速 `2.05×` | 第 2.2 节 | 一次性收口全部 FPO 改进，既回应第 1 章 FFT/Jacobi-Bessel 历史局限，又为后文提供透明基准标尺与 Hybrid 远场后端 |

---

## 第 1 章 绪论（预计 8–9 页）

> **本章定位**：以毫米波/亚太赫兹高增益反射面与紧缩场（CATR）近场测量为工程牵引，精准梳理**高频 PO 加速脉络（含 FFT/FHT/Jacobi-Bessel/MLPO）**与**三派高斯波束/复源点技术谱系**，重点确立 **Rieckmann (2002)** 为模块化双反直接标杆，客观划清各派适用边界（不贬低前人，靠物理适用域说话），顺理成章引出本文四大科学问题。

### 1.1 研究背景与意义（~1.8 页）
- **核心写作要点**：
  1. 通信、深空探测与遥感向毫米波（30–300 GHz）及亚太赫兹拓展，高增益单/双反射面天线（卡塞格伦、格里高利、偏馈赋形）与紧缩场（CATR）多镜准光系统电尺寸普遍达 $100\lambda \sim 1000\lambda+$。
  2. 全波方法（MoM/FEM/HO-MLFMM）在百波长以上存储与耗时不可承受；传统直接 PO/PTD 在双反射面级间近场面临 $O(N_{\text{sub}} N_{\text{main}}) \sim O(f^4)$ 维数灾难，而在紧缩场 2D 静区扫描与数百轮赋形迭代中算力开销极大；GO/UTD 虽快但在焦散区与多面级联模块化上天然受限。
  3. 引出高斯波束分析法（GBMA）的独特价值：单束解析闭式积分解放表面网格加密压力，兼具高频可扩展性、焦散区无奇异性与边缘绕射表征能力。

### 1.2 国内外研究现状（~5.2 页）
- **1.2.1 高频物理光学与主流加速方法研究进展（~2.0 页）**
  - **经典直接积分与商业基准**：Macdonald (1913) PO → Ufimtsev PTD / Michaeli EEC → Gordon/Ludwig 三角面片解析积分 → 贴体极坐标高斯-勒让德求积（TICRA GRASP 黄金标准）。
  - **为什么常规 2D-FFT / FHT / Jacobi-Bessel 难以通吃通用双反射面**：
    1. **FFT 与二阶 FFT（Sørensen, Lumholt & Viskum, TICRA 2001）**：三维曲面纵向相位 $e^{jkz'\cos\theta}$ 破坏标准 FFT 结构，强赋形或大离轴角下泰勒级数崩溃，圆/椭圆边缘存在矩形阶梯混叠，且格林函数 $e^{-jk|\mathbf{r}-\mathbf{r}'|}/|\mathbf{r}-\mathbf{r}'|$ **根本无法处理双反级间近场与 CATR**；FHT（汉克尔/哈特莱变换）受限于半无限区或轴对称假设，工程极少采用。
    2. **Jacobi-Bessel 全局谱展开（Galindo-Israel, Mittra & Rahmat-Samii, 1979–1981）**：虽借助单位圆盘修正 Jacobi 多项式（等价 Zernike 径向多项式）消除圆口径阶梯误差，但在无量纲纵向参数 $\Delta = k|z'_{\max}-z'_{\min}||\cos\theta-\cos\theta_0| > 1$ 时纵向泰勒项大数相消崩溃，**纯属远场算法无法用于双反级间近场**，且赋形迭代每改一次曲面都需重做二维面积分。
    3. **多层快速物理光学（MLPO / Fast-PO）**：Boag & Letrou (2003/2005) 提出多层非均匀网格相位剥离聚合，将复杂度压至 $O(N\log N)$ 并通吃远近场，随后被 TICRA 引入 GRASP 10.4+（Borries, Meincke, Jørgensen et al., EuCAP 2015）。但在反复赋形优化、高密度 CATR 极近场与超宽频级联中，仍需每轮更新大规模曲面电流。
  - *（关键伏笔：在此主动向审稿人厘清——本文第 2.2.2 节的 `$dS\to dx\,dy$` 无根号投影 + 轴向 Chebyshev + 2D-NUFFT 面向 PO 远场积分，直接克服上述泰勒发散与矩形阶梯双重硬伤；而第 3 章的 `0-CG 2D-FFT` 则是面向虚拟等圆辅助面的高斯波束展开系数频域反卷积，二者物理定位截然不同。）*
- **1.2.2 高斯波束电磁分析方法（GBMA / GBS / CSP）技术谱系（~2.4 页）**
  - 引入 **Martini & Maci (PIER 2015)** 的七类电磁波束分类与**“物理展开位置（入射场 / 表面电流 / 射线弹跳）× 数学基底”**双轴视图，客观划分并评述三派高斯波束路线：
    1. **第一派：单轴高阶正交模 GBMA（HG / LG）**——Wylde (1984)、Goldsmith (1998)、Murphy & Withington (1995/1996)、Trappe et al. (TAP 2005)、北邮陈天洋/余俊生/陈晓东团队（Electronics 2021, AWPL 2022）：围绕单一光轴以正交模匹配传播，在细长低边缘照射波束波导（BWG）中毫秒级高效；但受限于旁轴麦克斯韦近似（Martini & Maci 2015 明确指出其在远轴旁瓣处收敛极慢），在大口径硬截断、宽角偏馈与副面菲涅耳绕射波纹下高阶模易在转折点崩溃。
    2. **第二派：多轴相空间框架与精确复源点展开（FB-GBS / Gabor / CSP）**——Deschamps (1971)、Felsen (1975)、Einziger (1986) 临界 Gabor（Bastiaans 对偶窗奇异）→ Lugara & Letrou (1998) / Heyman & Felsen (JOSA A 2001) / Shlivinski, Heyman & Boag (TAP 2004/2005) 过采样 Gabor 窗傅里叶框架 → Tap, Pathak & Burkholder (TAP 2011) 与 **Martini & Maci (Radio Sci. 2011, PIER 2015)** 精确非近轴复源点（CSP）展开（受辐射场自由度 $N_{\text{DoF}} = 2(kr_{\min})^2$ 支配，SWE 可闭式转 CSP，无近轴误差）→ 近年超宽带/运动目标拓展（Chopde/Heyman/Boag 2024–2025）。但传统 4D 平面框架在大口径双反上自由度庞大，而单 CSP 经弯曲/赋形面反射后变为像散波束，强行复射线追踪（CRT，如谢苏隆/钟鹰 2011）在复杂赋形面与双反上易生虚假复根与支割切换。
    3. **第三派：局域基模波束群 + 有限口径 PO 闭式散射（Chou–Pathak GBMA / Rieckmann DGBA）**——Burkholder & Pathak (1991)、Chou & Pathak (Radio Sci. 1997)、Chou, Pathak & Burkholder (TAP 2001, IEE MAP 2003)、**Rieckmann, Rayner, Parini et al. (IEE MAP 2002)**。其中 Chou–Pathak 给出了任意像散波束打在带边缘光滑曲面上的 PO 一致渐近闭式解，最契合毫米波电大反射面；**Rieckmann (2002)** 率先将其推进到 30 GHz 偏馈双反模块化级联，但受限于四处硬妥协（平面 4D 窗傅里叶展开不剥离球面波、Eq. 14 强行舍弃像散等效为圆波束、直边近正入射半平面绕射、仅测 $100\lambda$ 宽松准光近场且交叉极化在 `-40 ~ -50 dB` 已有明显偏差）。
  - **梳理多轴展开系数求解的三代瓶颈**：临界 Gabor（对偶窗病态）→ 4D 过采样窗傅里叶框架（大口径自由度爆炸）→ 非均匀最小二乘/点匹配（$O(M^3)$ 病态求逆，大口径展开比 PO 还慢）——精准预留本文 0-CG 2D-FFT 的切入点。
- **1.2.3 毫米波反射面赋形与快速优化研究现状（~0.8 页）**
  - 梳理 Zernike/B-spline 参数化赋形与主流正演引擎对比：直接 PO/Fast-PO 精准但单步昂贵；Jacobi-Bessel 虽免除观察点遍历但每轮仍需重积分曲面电流且仅限远场；Chou & Pathak (IEE MAP 2004) 提出免表面网格积分的 GB 赋形综合，但在强局部曲率下受波束足迹与曲率尺度竞争制约。由此引出**带曲率监控的多保真度混合优化（Multi-Fidelity / Surrogate-Assisted Shaping）**趋势与近年可微/伴随 PO（Balasubramanian TAP 2023, Tao TAP 2024）方向。
- **规划表**：
  - `表 1-1` 高频 PO 加速（Direct PO / MLPO / 2nd-order FFT / Jacobi-Bessel）与三派高斯波束方法（单轴 HG/LG、相空间 FB-GBS/CSP、局域 PO GBMA/DGBA）全景特性对标表

### 1.3 本文主要研究内容与结构安排（~1.5 页）
- 凝练四大核心科学问题与对应创新点，配全文章节逻辑结构框图（`图 1-1`）。

---

## 第 2 章 毫米波反射面 FPO 与 GBMA 基础理论及数值基准（预计 12–13 页）

> **本章定位**：拒绝纯教科书堆砌！建立全篇统一符号、微分几何与经 **GRASP §4.5 官方背书的惠更斯 CSP 馈源模型**；构建经 **TICRA GRASP SE 24.0 / 19.0 专业版严格校验的自适应收敛 FPO/PTD 精确基准**（兑现开题研究内容 1）；并通过定量实验把**同轴 LG 转折点崩溃、纯 ABCD 三条硬物理边界与经典 Chou–Pathak / Rieckmann 四大痛点**全部钉死，为第 3、4 章建立不可辩驳的物理动机。

### 2.1 反射面天线几何建模与复源点（CSP）精确矢量馈源模型（~3.2 页）
- **核心写作要点**：
  1. 谐波时间因子 $e^{+j\omega t}$、**TICRA GRASP §4.1 归一化场单位（$\text{watt}^{1/2}$）**、Ludwig-III 极化投影与方向性系数 $D = |\mathbf{E}_{\text{far}}|^2$ 约定。
  2. 刚体三维局部坐标系变换（`CoordinateFrame`）与通用光滑反射面局部主曲率微分几何（Weingarten 映射、带符号主曲率 $\kappa_1, \kappa_2$：统一兼容抛物面、凸双曲面、凹椭球面、平面镜 $\kappa=0$ 与 Zernike 赋形面）。
  3. **正交惠更斯复源点（Huygens CSP）精确矢量场与支割面物理机理**（结合 [4.5 Gaussian Beam Theory.pdf](file:///d:/pythonprjts/pogbma-geminni/docs/grasp/4.5%20Gaussian%20Beam%20Theory.pdf)、Heyman & Felsen 2001、Bulygin et al. TAP 2013、Martini & Maci PIER 2015）：
     - 推导复位置 $\tilde{\mathbf{r}}_s = \mathbf{r}_0 - j b \hat{\mathbf{b}}$、代数无共轭复距离 $\tilde{R} = \sqrt{\tilde{\mathbf{R}}\cdot\tilde{\mathbf{R}}}$、防溢出归一化因子 $e^{-jk(\tilde{R}-jb)}$ 与精确近/远场电/磁复偶极子矢量公式；
     - 阐明正交惠更斯对（$\mathbf{p}_e = I_0\hat{\mathbf{e}}_1, \mathbf{p}_m = \eta I_0\hat{\mathbf{e}}_2$）的三大优良性质：轴向同相叠加、后向 $(1+\cos\theta)$ 抵消及**全空域零 Ludwig-3 交叉极化**；
     - 明确**圆盘支割（Beam Cut, $\operatorname{Re}(\tilde{R}) \ge 0$）**与外部支割（Oblate Cut）的物理区分，引用 GRASP §4.5.1.0.2（Fig. 4-77–4-79）给出定量依据：即使 $b = 2\lambda$ 且 $\rho = 0.99999b$，奇异环因子 `220` 亦被指数衰减 `3.5e-6` 完全淹没，且单惠更斯 CSP 在距离 $5\lambda$ 波纹喇叭仅 $5\lambda$ 近场内主瓣至 `-15 dB` 锥削区吻合良好；
     - 简述面向任意实测喇叭/阵列馈源的 **Martini & Maci (Radio Sci. 2011 / PIER 2015 §5) 球面波展开（SWE）→ 闭式多 CSP 转换接口**（为后续通用馈源扩展提供严格理论通道）。
- **对应代码**：[coordinates.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/core/coordinates.py)、[surface.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/core/surface.py)、[feed_csp.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/core/feed_csp.py)、[ticra_field.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/core/ticra_field.py)
- **规划图**：`图 2-1` 单/双反射面（正馈/偏馈卡塞格伦与格里高利）全局坐标系、主曲率局部系与惠更斯 CSP 支割圆盘示意图。

### 2.2 物理光学（PO/PTD）与改进快速物理光学（FPO）精确基准算法（~5.5 页，*集中收口全部 FPO 改进*）
- **2.2.1 精确近/远场 PO 积分公式与 PTD 边缘绕射贡献量化**
  - GRASP §4.2.1.2 精确近场公式（含 $1/(jkR)$、$1/(jkR)^2$ 感应项）与远场公式，溢出损耗（Spillover）定义；简述 Michaeli/Ufimtsev PTD 边缘线积分，并给出单/双反上 PTD 对主极化与交叉极化（CX）的实测量级边界，说明电大焦区与主/近旁瓣中 PO 与 PO+PTD 差异极小。
- **2.2.2 面向远/近场的四项 FPO 核心改进（1D/2D 远场、极坐标环 FFT 近场与饱和修复）**
  - 客观界定算法层级：本文基准在单层 Boag 区域分解 FPO 基础上集中完成以下四项改进，并明确区分于商业 GRASP 10.4+ 的**多层非均匀网格 MLPO（Boag; Borries et al., EuCAP 2015）**：
    1. **1D/2D 区域分解 Chebyshev 重心插值远场 FPO**：面向单/多切面快速精准远场评估；
    2. **双反级间同心极坐标环 1D-FFT / 闭式 Dirichlet 核近场 FPO**：自动识别同心圆环，兼容偏馈口径，零误差提速 ~7×；
    3. **极近场粗节点饱和零插值修复**：解决 1D/2D 平面极近场 `K_req >= N` 饱和时重采样引入 `-67.2 dB` 截断误差的隐患，切换零插值直算恢复至 `-259.3 dB` 双精度机精；
    4. **曲面无根号投影 $dS \to dx\,dy$ + 轴向 Chebyshev 深度分离 + 紧致 2D-NUFFT（2D 远场快算）**：利用微分几何恒等式 $\mathbf{J}_s\,dS \equiv 2[(-z_x,-z_y,1)\times\mathbf{H}_i]\,dx\,dy$ 对任意单值光滑/赋形面实现零误差平面投影，再按真实深度跨度 $z_{\text{half}}$ 动态确定 Chebyshev 极小极大阶数 $P_z = \lceil 2.2\alpha + 5\rceil$ 并配紧致拉格朗日 2D-NUFFT（相对精确 2D FPO 误差 `< -104 dB Max / -131 dB RMS`、2D `201×201` 提速 `5×+`）——直接回应第 1.2.1 节 Sørensen 二阶 FFT 与 Jacobi-Bessel 的纵向泰勒发散与矩形阶梯局限，并**为第 4.3 节 `Hybrid GBMA–FPO` 预置免重复推导的 2D 远场后端算子**。
- **2.2.3 GRASP 风格解耦 PO 网格自动收敛算法**
  - 遵循 GRASP §4.2.1.3.2 解耦收敛 `(po1, po2)`，先消方位混叠收敛 `po2`，再独立收敛 `po1` 并作外环交叉复核，复用副面近场粗包络缓存，摒弃手写经验公式。
- **2.2.4 与 TICRA GRASP SE 24.0 / 19.0 专业版的远/近场精度与单/多核耗时对标**
  - 15 GHz 卡塞格伦双反（$D = 10\text{ m} = 500\lambda$）：`-80 dB` 自动收敛选出副面 `41×133`（`3,940` 点）+ 主面 `69×151`（`7,436` 点，较 GRASP `295×150 = 29,257` 点少 `3.9×`），Spillover `0.923293` 6 位完全一致，$[-2^\circ, 2^\circ]$ 相对 GRASP 差值 `-113.55 / -118.46 dB`，全链路 `4.51 s`（较 GRASP `9.23 s` 快 `2.05×`）；
  - 补充 GRASP 19.0 专业版单核（`1T`）与 8 核（`8T`）在 15 GHz 轴对称/偏馈双反 2D 近场（$z = 10\text{ m}$）及主面电流 `.cur` 对标，建立透明公平的跨软件、同核数评测规范。
- **对应代码**：[fpo_solver.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/po/fpo_solver.py)、[fpo_nearfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/po/fpo_nearfield.py)、[auto_converge.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/po/auto_converge.py)、[ptd_solver.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/po/ptd_solver.py)
- **规划图表**：
  - `表 2-1` 15 GHz 双反自动收敛 FPO（`-60 / -80 / -100 dB` 档）与 GRASP 远/近场网格规模、Spillover、误差及 1T/8T 耗时对比表
  - `图 2-2` 15 GHz 双反 Dual-FPO 与 GRASP 远场及 2D 近场方向图与误差对标图

### 2.3 经典高斯波束分析法原理与多派方法瓶颈定量诊断（~4.5 页）
- **2.3.1 三维旁轴矢量高斯波束与 Chou–Pathak (1997/2001) 一致渐近闭式散射解**
  - 复曲率矩阵 $\mathbf{Q}(z_i)$ 与 Lax–Louisell 一阶无散纵向磁场修正 $H_{z_i} = -\mathbf{Q}^i \boldsymbol{\xi}\cdot\mathbf{H}_t$（交叉极化关键）；
  - 局部二阶二次曲面近似 $\tilde{f}_2(x, y)$ → 内区二维复驻相点镜面反射项 $\mathbf{P}_r$ + 椭圆边界一维复绕射鞍点项 $\mathbf{P}_d$ + 过渡函数 $T(S_a)$（式 $\mathbf{P}^s \sim \mathbf{P}_r T(S_a) + \mathbf{P}_d$）。
- **2.3.2 传统高斯波束方案在毫米波双反上的五大定量瓶颈（实测复现，直击第 3、4 章）**
  1. **单轴高阶模（同轴 LG）远轴转折点失准**：实测即便堆至 $p=250$ 阶同轴 LG 模，在偏馈或超过转折角后方向图骤降崩溃（定量印证 Martini & Maci 2015 关于 GLB/GHB 旁轴局限）；
  2. **级间零重展开 ABCD 追踪的三条硬物理死锁**（见 [THESIS_INNOVATIONS_AND_FORMULAS.md](file:///d:/pythonprjts/pogbma-geminni/docs/THESIS_INNOVATIONS_AND_FORMULAS.md) 第 2.1.1 节）：虽单束轴上反射吻合 `-55 ~ -60 dB`，但在紧凑强凸卡塞格伦双反（`-12 dB` 边照、`5×` 放大）上整体止步 **`-46.57 dB`**（$3^\circ\text{–}5^\circ$ 远旁瓣差 `1–5 dB`），根源在于：① 缺失副面边缘绕射菲涅耳波纹与外缘 `-4.85 dB` 阴影滚降；② 凸副面“放大–衍射”测不准下界 $w_{\text{main,min}} \approx \sqrt{\frac{2\lambda s}{\pi}(1+s/R_{\text{eff}})} \approx 0.92\text{ m}$（实测 `0.931 m`）引入 `-11° ~ -64°` 四次相位像差；③ 主面束距拉大至 `0.625 m`（$\theta_{\text{Nyq}} = 0.92^\circ$）破坏宽角采样——由此**严格证明级间重展开在物理上不可或缺**；
  3. **展开瓶颈**：传统稀疏矩阵组装 + CG 迭代（254 步）在主面需 `24.5 s`，比 FPO 还慢；
  4. **束数判据与边缘鞍点求值瓶颈**：波束数选取缺乏信息论与物理准则，且数千束边缘波束在多切面/2D 网格上产生数十万次复超越方程求根（纯 NumPy 边缘求值占 `3.27 s`）；
  5. **强曲率副面二阶近场瓶颈**：经典二阶 CP97 在强凸双曲副面上近场误差仅 `-45 ~ -49 dB`（交叉极化仅 `-35 dB`），而 Rieckmann (2002) 舍弃像散+直边半平面近似进一步限制了紧凑强偏馈双反精度。
- **规划图表**：
  - `图 2-3` 15 GHz 双反同轴 LG 转折点崩溃图 + SBR / ABCD-GBMA 与 GRASP 主面径向入射场轮廓及 $[-5^\circ, 5^\circ]$ 远场误差机理对比图
  - `表 2-2` 经典 GBMA / 同轴 LG / ABCD / Rieckmann 五大瓶颈定量拆解与后文改进章节映射表

---

## 第 3 章 统一快速 0-CG 2D-FFT 展开、物理束数律与远/近场快算引擎（预计 21–22 页）

> **本章定位**：**全篇“展开降维 + 信息论束数律 + 极速评估引擎”核心章节**。按“怎么极速展开 → 到底该展多少束 → 展完怎么极速求远/近场 → 单反全场景验证”四步递进，为第 4 章双反主面直接复用打好全部地基。

### 3.1 虚拟等圆辅助面与 0-CG 斜六边形 2D-FFT 双极化矢量展开（~5.5 页）
- **参考公式**：[THESIS_INNOVATIONS_AND_FORMULAS.md](file:///d:/pythonprjts/pogbma-geminni/docs/THESIS_INNOVATIONS_AND_FORMULAS.md) 第 2 章、[HEX_2D_FFT_DECONVOLUTION_GUIDE.md](file:///d:/pythonprjts/pogbma-geminni/docs/HEX_2D_FFT_DECONVOLUTION_GUIDE.md)
- **3.1.1 抛物面焦点一阶等圆投影不变量证明**
  - 几何恒等式 $\theta_i(\mathbf{r}) \equiv \beta(\mathbf{r})$ 导致口径投影半长轴 $w_\parallel = w\cos\beta/\cos\theta_i \equiv w$、半短轴 $w_\perp \equiv w$，全口径严格一阶等圆（$F/D=0.6$ 下高阶矢高偏差 $< 0.08\%$，控制变量下 3D 矢量拟合已达 `-64.7 dB`）。
- **3.1.2 斜六边形晶格双极化 2D-FFT 反卷积（0 步 CG）**
  - 阐明在多轴展开三代演进中的学术定位：以过采样六边形晶格（$\alpha \in [0.80, 0.90]$，重叠本底 $< -212\text{ dB}$）经坐标剪切映射 $(x_m, y_m) \to (i_m, j_m) \in \mathbb{Z}^2$，配外扩余弦光滑窗抑制吉布斯截断，在 2D 频域一步正则化反卷积：
    $$\hat{C}_p(\mathbf{u}) = \frac{\hat{K}^*(\mathbf{u})\hat{H}_p(\mathbf{u})}{|\hat{K}(\mathbf{u})|^2 + \lambda_{\text{reg}} \hat{K}_{\max}^2}$$
    彻底消除了 Bastiaans 对偶窗病态与 $O(M^3)$ 最小二乘矩阵求逆，把主面展开耗时由 254 步 CG `24.5 s` 压至 **`4–15 ms`**（提速 **`1,600×+`**）。
  - *（明确辨析：本节 2D-FFT 仅用于等圆辅助面上的展开系数反卷积，而非直接对弯曲反射面 PO 积分做 2D-FFT。）*
- **3.1.3 虚拟等圆辅助面与解析射线推进（解耦来波展开与下游几何）**
  - 物理本质与 GRASP §4.5 `ray_output='spherical'` 同源：先在虚焦点/相心虚拟抛物面（球面波）或虚拟平面（准直波）上剥离主导载波完成 0-CG 展开，再沿每束中心射线向量化牛顿求交 $\Delta s_m$ 并解析推进 $(O'_m, L'_m, H'_{0,m})$；
  - 结合 **Strategy C + $4\times 4$ 功率加权最小二乘相心估计**，一举兼容**大横向/轴向离焦（$\Delta x = 20\lambda$ 仍保 `-50.6 / -60.4 dB`）**与**任意赋形面（零重展开，单次推进 `22–72 ms`）**。
- **对应代码**：[vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py)、[virtual_aux.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/virtual_aux.py)、[farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py) (`HexFFTSingleGBExpansion`)
- **规划图表**：
  - `图 3-1` 抛物面焦点等圆投影几何不变量与斜六边形剪切 2D-FFT 映射示意图
  - `图 3-2` 虚拟等圆辅助面 0-CG 展开 + 解析射线推进至离焦/赋形目标面原理框图
  - `表 3-1` 稀疏矩阵 CG（254 步）、SPD 预条件 CG 与 0-CG 斜六边形 2D-FFT 展开耗时及精度消融表

### 3.2 电磁场自由度下界、四重物理束数律与自适应包络谱选束判据（~5.0 页，*重大理论升级*）
- **参考公式**：[GBMA_BEAM_COUNT_EVALUATION.md](file:///d:/pythonprjts/pogbma-geminni/docs/GBMA_BEAM_COUNT_EVALUATION.md)、[THESIS_INNOVATIONS_AND_FORMULAS.md](file:///d:/pythonprjts/pogbma-geminni/docs/THESIS_INNOVATIONS_AND_FORMULAS.md) 第 3 章、Bucci & Franceschetti (TAP 1989)、Martini & Maci (PIER 2015 §2, §6)
- **3.2.1 辐射场物理自由度 $N_{\text{DoF}}$ 与光学扩展量（Étendue）守恒下界**
  - 引入全空域辐射场自由度 $N_{\text{DoF}} = 2(kr_{\min})^2$ 与限角锥自由度 $N_{\text{DoF}}^{\Omega'} \approx N_{\text{DoF}}\,\eta^2\left[\frac{1-\cos(\alpha+\delta)}{2}\right]$（保护角 $\delta \approx 1.5\sqrt{2/(kb)}$，Martini & Maci 2015），并与主面 Landau–Pollak 空间带宽积 $P_{\text{DoF}} = \pi^2(a/\lambda)^2\sin^2\theta_{\text{BW}}$ 联立互证：
    - 在 50 GHz 偏馈双反（$a=250\lambda,\; r_{\text{sub}}\approx 30\lambda,\; \theta_{\text{BW}}=4.05^\circ$）上，主面端 $P_{\text{DoF}} \approx 3,077$ 与副面最小球限角锥端 $P^{\Omega'} \approx 3,310\text{–}4,500$ 双向吻合（光学扩展量守恒 $A_{\text{main}}\Omega_{\text{sub}} \equiv A_{\text{sub}}\Omega_{\text{main}}$）；
    - **严格证明两条关键结论**：① 任何线性非自适应波束基在 `500λ` 双反主面上都无法突破 $N_{\text{DoF}}$ 信息论下界，本文 `5,125` 束（约 `1.66 × N_DoF`）已逼近理论压缩极限；② 虚拟等圆抛物面剥离球面波载波，把 **Rieckmann (2002) 平面 4D Gabor** 的原始自由度（`~110,000`）直接压缩了约 **`35×`**！
- **3.2.2 展开波束数量 $M$ 的四重统一物理边界**
  - 建立光斑半径统一控制律 $w_{\text{parax,min}}(\approx 3\lambda) \le w_{\text{opt}} = \min\!\big(w_{\text{rim}},\; w_{\text{curv}},\; w_{\text{BW}}\big)$ 及 $M \approx \frac{2\pi}{\sqrt{3}\alpha^2}(a_{\text{eff}}/w_{\text{opt}})^2$，一举解开“经典论文仅需数十束 vs 双反需数千束”之谜：
    1. **旁轴硬下界 $w_{\text{parax,min}} \approx 3\lambda$**：低于 $3\lambda$ 时发散角 $> 6^\circ$ 破坏旁轴方程，导致精度掉头恶化（U 型曲线）；
    2. **口径几何界 $w_{\text{rim}} \approx (0.15\text{–}0.35)a$**：标准焦点抛物面 + 光滑馈源时高阶相位精确抵消，**$M = O(1)$ 与频率无关**（实测 10 GHz `50λ` `M=61 → -49.3 dB`；50 GHz `500λ` `M=85 → -56.6 dB`；100 GHz `1000λ` `M=37 → -60.7 dB`、`M=91 → -65.9 dB` 且 `57.5 ms` 快于 FPO `2.2×`）；
    3. **曲率/赋形高阶相位界 $w_{\text{curv}}$**：二阶 CP97 满足 $w_{\text{curv}} \propto (k|z'''|)^{-1/3}$，而本文高阶修正（`HO-Helmholtz` / `HP-HO-NF`）推后至五阶 $(k|z^{(5)}|)^{-1/5}$，同精度下可压缩束数 `2–4×`；
    4. **入射包络空间带宽界 $w_{\text{BW}} = \lambda/(2\alpha\sin\theta_{\text{eff,BW}})$**：支配双反主面菲涅耳绕射波纹重展开。
- **3.2.3 零经验常数泊松求和封顶与 `-55 dB` 包络 2D-FFT 谱自适应选束**
  - 推导斜六边形倒格矢 $|\mathbf{G}_1| = 4\pi/(\sqrt{3}dx)$ 泊松求和无经验常数封顶公式：
    $$\sin\theta_{\text{nyq,req}} = \frac{\sqrt{3}}{2}\,\frac{\sin\theta_{\text{eff,BW}}}{1 - \dfrac{3\alpha^2}{4\pi^2}\ln(1/\varepsilon_{\text{tol}})}$$
    跨栅瓣大扫角时收紧至 $\alpha=0.80$ 把寄生边带压至 `-179 dB`（实测 $[10^\circ, 15^\circ]$ 栅瓣区误差 `< -125 dB`）；
  - 提出**主面去球面载波包络 Blackman-Harris 2D-FFT 空间谱 `-55 dB` 有效带宽自适应判据**（解决纯几何角 $\theta_{\text{geo,max}} = 9.05^\circ$ 过度保守问题）：实测在 50 GHz 偏馈双反上识别出副面波纹主能量峰在 `~3.5° (-52 dB)`、`-55 dB` 截断角为 `4.05°`，将主面束数由 `9,121` 降至 **`5,125`（`-43.8%`）**而 CO/CX 精度几乎零损失（`-66.3 / -89.5 dB`）；紧凑档（`2.20°`, `1,663` 束, **`-81.8%`**）仍保 `-62.9 / -83.4 dB`。
- **规划图表**：
  - `图 3-3` 四重物理束数边界决策流图与 50 GHz 偏馈双反去载波包络 2D-FFT 空间谱（标出 `3.5°` 波纹峰、`-55 dB` 截断角 `4.05°` 与 $\theta_{\text{geo}} = 9.05^\circ$）
  - `图 3-4` 跨栅瓣大扫角（$0^\circ \to 20^\circ$）误差曲线与 10/50/100 GHz 标准单反 $M=O(1)$ 频率无关验证图
  - `表 3-2` 四类典型构型（标准单反 / Zernike 赋形面 / 凸双曲副面 / 50 GHz 偏馈双反主面）实测束数 $M$、$N_{\text{DoF}}$ 比值与精度汇总表

### 3.3 Stage 3 GBMA 远/近场统一高速评估引擎（~5.0 页，*纯粹聚焦波束群求值*）
- **参考公式**：[EDGE_SADDLE_POINT_FAST_SOLVER.md](file:///d:/pythonprjts/pogbma-geminni/docs/EDGE_SADDLE_POINT_FAST_SOLVER.md)、[STAGE3_FAST_FARFIELD_ENGINE.md](file:///d:/pythonprjts/pogbma-geminni/docs/STAGE3_FAST_FARFIELD_ENGINE.md)
- **3.3.1 远场内/外区双通道分离与内区 2D Chebyshev QR 低秩模态压缩**
  - 驻相点逃逸快速检测无损分离纯内区（~75–80% 波束）与边缘/光环区；内区用 2D Chebyshev 枢轴 QR 选出 ~56 个锚点 + SVD 压缩为 $r \approx 4\text{–}10$ 个空间-角度主模态（配 16 点独立校核护栏），将内区求值压至 `~43 ms`。
- **3.3.2 四级边缘复鞍点极速求解器（攻克 Stage 3 核心热核）**
  - 系统推导 4 项协同加速改进（保证与复 Cardano 基准一致度 `max|dphi| = 3.06e-13`，且自动共享加速近场模块）：
    1. **二阶 Citardauq 解析初值 + Scavo–Thoo 对数凸性保护三阶 Halley 迭代**：初值中位误差降 `15×`（`3.78e-5 → 2.54e-6`），对数凸性护栏 $|D\cdot D''| < 0.8|D'|^2$ + 阻尼牛顿回退杜绝深阴影区跳盆，50 GHz 偏馈 `451,125` 边缘对达到 **`100.00%` 一步收敛 `< 1e-12`**；
    2. **2D 稀疏锚点 Chebyshev 延拓（`mode="auto"`）**：`< 0.5 ms` 四角探针自适应启停（窄角大口径零开销跳过，宽角网格启用 `5×5–9×9` 锚点插值），辅以 $|\operatorname{Re}(\phi_{\text{anc}})| < 1.45$ 避开 $\pm\pi/2$ 支割翻转；
    3. **零三角函数鞍前物理衰减预剪枝 + 鞍后精确剪枝**：利用二次拟合估计 $f_{\text{est}}(\phi_q) = f(0) + \frac{1}{6}\phi_q(4d_0 + d_1\phi_q)$（451k 对最大误差仅 `0.02 dB`）配合无鞍点依赖的 $S_{a,\text{taylor}}$ 区分亮区（$\mathbf{P}_s = \mathbf{P}_r$）与深影区（$\mathbf{P}_s = \mathbf{0}$），在 `-125 dB` 默认阈值下直接跳过鞍点、`_fbar_flat(Pd)` 与 `wofz`（15 GHz $\pm 15^\circ$ 剪枝 `33.6%`，偏差 `-138.9 dB`）；
    4. **Numba 零分配寄存器融合并行核与持久线程池**：严格 `fastmath=False` 保持 IEEE-754 精度，单核（1T）与 8 核（8T）完全数值一致（`0.00e+00`）：50 GHz 偏馈独立鞍点 `854.3 ms → 40.5 ms`（**`21.1×`**，纯单核算法+寄存器融合 `230.6 ms = 3.7×`），`evaluate_all_beams` **`3.5×–4.2×`**，2D `t_edge_eval` **`4.0×`**，50 GHz 偏馈 3 切面热态 Stage 3 压至 **`0.25–0.29 s`**。
- **3.3.3 GBMA 波束群轴向相位分离与 1D-NUFFT / 斜六边形 2D-FFT 双向闭环**
  - 面向波束中心点 $(x_m, y_m, z_m)$ 的复散射包络合成：采用 Jacobi–Anger 自适应轴向阶数 $P_z(\ell)$（完美支撑 220 GHz $\pm 15^\circ$ 深口径）；少切面走线程安全多切面并行 1D-NUFFT，密集多切面与 2D 全平面 $(u,v)$ 自动切换居中 $4\times$ 零填充斜六边形 2D-FFT，实现“展开端 + 远场端”双向 2D-FFT 闭环；
  - 简要交代 2D 大网格下波束数 $M$ 与角度节点数 $K_{\text{edge}} \propto w\Delta u$ 的守恒权衡（为第 4.3.2 节复用第 2.2.2 节后端构建 `Hybrid GBMA–FPO` 做铺垫）。
- **3.3.4 近场 2D 逐对剪枝与 L3 分块多线程流式规约**
  - 观察点逐对剪枝内区绕射；1D/2D 菲涅耳近场自适应 Chebyshev 插值，极近场饱和时走 L3 分块（`24,000` 对）流式规约，内存压至 MB 级。
- **对应代码**：[farfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield.py)、[farfield_2d.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/farfield_2d.py)、[nearfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/nearfield.py)
- **规划图表**：
  - `图 3-5` Stage 3 GBMA 内区低秩 + 四级边缘复鞍点求解器 + 1D-NUFFT / 居中斜六边形 2D-FFT 统一流程图
  - `表 3-3` 四级边缘鞍点改进消融表（严格拆分 1T 算法提速 vs 8T 并行提速，含 50 GHz 偏馈与 15 GHz 宽角数据）

### 3.4 单反射面远场、近场（紧缩场静区）与离焦/形变综合验证（~5.5 页）
- **3.4.1 单反射面宽频远场对标 GRASP 与 FPO（10–220 GHz）**
  - 50 GHz $500\lambda$ 偏馈单反：0-CG 展开 `57.7 ms`（FFT `3.9 ms`，较原版 Chou-2001 快 `27.3×`），CO/CX 精度 `-64.8 / -81.0 dB`；
  - 给出**多频段（30 → 220 GHz）与扫描角（$\pm 5^\circ$ vs $\pm 15^\circ$）客观速度边界**：窄角低中频单反 FPO 更快；宽角 $\pm 15^\circ$ 下 `HexFFT 0.80` 在 `94 GHz` 反超 FPO，`150 GHz` 达 **`3.4×/5.9×`**，`220 GHz`（$1101\lambda$）达 **`4.5×/6.1×`**（`1.47 s` vs `6.68 / 8.98 s`，误差 **`-70.0 / -91.3 dB`**）。
- **3.4.2 单反射面菲涅耳近场与紧缩场静区（2D 平面）对比验证**
  - 12 / 50 / 150 GHz 多距离（$z = 2\text{ m}, 5\text{ m}, 20\text{ m}$）1D 与 2D 静区验证：
    - 50 GHz 极近场（$z = 2\text{ m} = 0.89D$）：1D 较 FPO 快 **`8.6×`**（含收敛 `17.6×`），2D（`61×61`）较 FPO（`85.7 s`）快 **`6.9×–14.3×`**（`5.9–12.4 s`，RMS `-57 ~ -60 dB`）；
    - 50 GHz 紧缩场典型静区（$z = 5\text{ m} = 2.89D$）：2D 较 FPO（`32.9 s`）快 **`5.5×`**（`5.98 s`，RMS `-62.5 dB`，CX `-68.3 dB`）；
    - 150 GHz（$750\lambda$）：1D 中近场快 **`6.5×`**（含收敛 `14.7×`），2D 快 **`2.4×`**，RMS 精度跃升至 **`-65 ~ -73 dB`**。
- **3.4.3 馈源大离焦（$\Delta x, \Delta z \le 20\lambda$）与单反 Zernike 形变零重展开验证**
  - Strategy C 虚拟偏移抛物面在 $20\lambda$ 离焦下保 `+0.012 dB / -50.6 dB`；常规单反 Zernike 形变（`PV = 0.42λ ~ 5.4λ`）免重展开 CO RMS `-49 ~ -80 dB`。
- **规划图表**：
  - `表 3-4` 单反射面 30–220 GHz 远场与 12 / 50 / 150 GHz 1D/2D 近场（CATR）综合对比表
  - `图 3-6` 50 GHz 偏馈单反 $z = 5\text{ m}$ 2D 静区幅度/相位及误差分布云图
  - `图 3-7` 220 GHz 宽角 $\pm 15^\circ$ 单反远场方向图与离焦 Strategy A/B/C 误差对比图

---

## 第 4 章 强曲率双反射面高精度级联 GBMA 与多保真度赋形验证（预计 20–22 页）

> **本章定位**：**全篇“双反高精度突破 + 全链路收官”核心章节**。主面展开、束数判据与 Stage 3 引擎直接承接第 3 章，本章集中火力攻克强曲率凸副面**无极点高阶近场解与倾斜椭圆口径（创新点 1）**及 **Stage 1 加速**，在卡塞格伦、50 GHz 偏馈、格里高利及 30–220 GHz 全频段完成对标 GRASP / Dual-FPO / **Rieckmann (2002)** 的全面验证并给出统一场景选型矩阵，最后在第 4.4 节用 ~5 页以**曲率监控多保真度零重展开赋形**完成工程闭环。

### 4.1 强曲率副面无极点半平面条件高斯高阶近场闭式解与倾斜椭圆口径（~6.5 页）
- **参考公式**：[THESIS_INNOVATIONS_AND_FORMULAS.md](file:///d:/pythonprjts/pogbma-geminni/docs/THESIS_INNOVATIONS_AND_FORMULAS.md) 第 1 章
- **4.1.1 强曲率双曲面副面近场四重误差机理与倾斜椭圆口径截断**
  - 局部曲面 3/4 阶高度像差 $z_3, z_4$ 与法向修正 $-\nabla(z_3+z_4)$；有限距离菲涅耳球面波距离泰勒余项 $R_3, R_4$；偏馈双反副面倾斜椭圆口径局部仿射投影（彻底解决强偏馈近似圆口径带来的边缘相位误差）；截断边缘波束半平面奇次矩非零效应与传统条件期望 $I_0 \to 0$ 虚假极点崩溃机理。
- **4.1.2 全平面主项与半平面边缘尾项的无极点精确分解**
  - 代数分裂 $\mathbf{P}_s = \mathbf{P}_r^{\text{full}} + \mathbf{P}_{\text{tail}}$，利用 Faddeeva 函数 $W(z) \neq 0\ (\forall \operatorname{Im}(z) \ge 0)$ 的复变无零点定理，证明尾项条件矩比 $r_1 = \pm s_u / (\sqrt{\pi} W(\pm j S_a))$ 在整个上半复平面严格解析无极点。
- **4.1.3 半平面条件高斯 1–4 阶矩闭式递推与累积量指数重整化**
  - 正交分解（边缘外法向 $\mathbf{l}$、条件回归矢量 $\mathbf{v}$、切向正交协方差 $\mathbf{P}_\perp$），推导 1–4 阶截断条件矩 $(E_{pq})$、二阶累积量方差重整化与幅度拉普拉斯修正；并简述推广至单面强赋形的 `HO-CP97` 与 Cauchy Stokes 护栏。
- **4.1.4 副面单束高阶近场消融与光斑 U 型曲线验证**
  - 内区/近缘/边缘/光环四类波束较原版 CP97 提精 `+15 ~ +27 dB`，径向包络恢复 $C^\infty$ 光滑性；
  - 50 GHz 强凸副面（$D_{\text{sub}} = 59.7\lambda$）扫 $w/\lambda$ 实测 U 型精度曲线：`HP-HO-NF` 在 $w = 4\lambda$（$M=391$）达峰值 **`-66.0 dB`**（较 CP97 `-44.9 dB` 高 `+21.1 dB`），强行缩至 $w = 2.2\lambda$（$M=1279$）反退化至 `-59.5 dB`——直接佐证第 3.2 节的 $w \ge 3\lambda$ 旁轴硬下界。
- **对应代码**：[nearfield.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/nearfield.py)、[higher_order.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/higher_order.py)
- **规划图表**：
  - `图 4-1` 强曲率副面倾斜椭圆截断光斑半平面正交分解与 Faddeeva 复平面无极点区域示意图
  - `图 4-2` 副面散射近场径向包络（传统虚假极点 vs `Zero-Pole HP-HO-NF`）及 $w/\lambda$ U 型精度曲线对比图

### 4.2 Stage 1 副面展开边界误差隔离与近场传播加速（~3.5 页）
- **4.2.1 2D 正交切向基满秩降维与光环/测试域解耦**
  - 证明 $\|\hat{\mathbf{n}}\times\mathbf{v}\|^2 \equiv |\hat{\mathbf{u}}_t\cdot\mathbf{v}|^2 + |\hat{\mathbf{v}}_t\cdot\mathbf{v}|^2$，将最小二乘矩阵由 `(3N, 2M)` 无损压缩为 `(2N, 2M)`（`blas.zherk` 提速 `2.4×`）；外延光环支撑（`cone_margin=1.25`）与物理测试域（`test_margin=1.02` + 贴边锁定环）解耦，彻底消除副面边缘龙格振铃（LSQ 残差 `3.04e-5`）。
- **4.2.2 三层零误判精确镜像对称折叠与逐列峰值门控**
  - 几何对称 + 副面坐标镜像距离 $< 10^{-15}$ + 黄金角黑盒奇偶校验（$< -80\text{ dB}$）三层防护：15 GHz 轴对称 `8 -> 3` 切面（`-170 dB` 精确），50 GHz 偏馈 `32 -> 17` 切面（`-106 dB` 精确），3D 非对称自动零风险回退；
  - 结合逐列峰值高阶门控（严格分块/折叠不变）与 L3 分块多线程，50 GHz 偏馈副面近场传播由 `3,047 ms` 压至 **`975 ms`**（提速 **`3.13×`**），并列出 1T/多核消融明细。
- **对应代码**：[dual_stage.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/dual_stage.py)、[vector_expand.py](file:///d:/pythonprjts/pogbma-geminni/src/pogbma/solvers/gbma/vector_expand.py)
- **规划图表**：
  - `表 4-1` Stage 1 各项优化（光环解耦、2D 切向基、三层镜像折叠、逐列门控与 1T/多核消融）逐项耗时与精度表

### 4.3 双反射面全链路级联验证、与 Rieckmann (2002) 对标及场景选型矩阵（~6.0 页）
- **4.3.1 15 GHz 卡塞格伦双反对标 TICRA GRASP SE 24.0**
  - 同极化与 $\phi=45^\circ$ 交叉极化全对比：`Full-GBMA V2` 全链路 **`1.04 s`**（较 Dual-FPO `4.51–5.66 s` 快 `4.3×–5.4×`，**较 GRASP `9.23 s` 快 `8.9×`**），$[-5^\circ, 5^\circ]$ 主瓣峰偏 `-0.0010 dB`、最大幅差 `-77.36 dB`、复场 RMS **`-89.79 dB`**（$\phi=45^\circ$ CX 峰偏 `+0.025 dB` / RMS `-54.8 dB`）。
- **4.3.2 50 GHz 偏馈卡塞格伦双反（含 `-55 dB` 自适应束数、四级鞍点、Hybrid 2D 立体图）与格里高利验证**
  - 50 GHz 偏馈 3 切面（$\phi = 0^\circ, 45^\circ, 90^\circ$）：旧保守配置全链路 `1.70 s` vs `-80 dB` Dual-FPO `8.00 s`（`4.69×`）；叠加第 3.2 节 `-55 dB` 包络谱自适应选束（`5,125` 束）与第 3.3 节四级鞍点求解器后，Stage 3 3 切面热态压至 **`0.253 s`**，CO RMS **`-66.3 dB`**、CX RMS **`-89.5 dB`**（紧凑档 `1,663` 束仅 `0.243 s`，`-62.9 / -83.4 dB`）；
  - 50 GHz 偏馈 2D `201×201` 全立体图与 `Hybrid GBMA–FPO` 协同加速：针对 Full-GBMA 2D 大网格耗时守恒在 `~6.2–6.9 s` 的权衡，直接将 Stage 1+2 GBMA 毫秒级算得的主面切向电流接入**第 2.2.2 节已构建的 `$dS\to dx\,dy$` + 轴向 Chebyshev (`Pz=7`) + 2D-NUFFT 远场引擎**（零重复推导），2D `201×201` 总耗时直降至 **`2.85 s`**（较 `Full-GBMA V2` 再提速 `2.2×–2.4×`）；
  - 格里高利凹椭球副面双反验证（证明带符号主曲率与无极点高阶近场天然支持凸/凹两类副面，穿越级间焦散无奇异）。
- **4.3.3 30–220 GHz 多频段计算复杂度扩展验证（$150\lambda \to 1101\lambda$）**
  - 加速比随频率单调攀升：**`1.63× (30 GHz) → 2.43× (50 GHz) → 3.52× (94 GHz) → 5.26× (150 GHz) → 10.16× (220 GHz)`**（220 GHz 下 `2.19 s` vs Dual-FPO `22.26 s`，精度 `-0.0086 dB / -59.9 / -67.5 dB`），实证打破 PO $O(f^4)$ 维数灾难。
- **4.3.4 与经典模块化双反 DGBA（Rieckmann 2002）四维度直接对标及统一场景选型矩阵**
  - 逐项对比 Rieckmann (2002) 与本文在**展开面维度（平面 4D 窗傅里叶 vs 虚拟抛物面 2D `0-CG` 压降 35× DoF）、像散保留（化圆近似 vs 全 $2\times 2$ 复像散）、边缘绕射（直边近正入射 vs 倾斜弯曲椭圆四级鞍点）与规模精度（$100\lambda$ `-40 ~ -50 dB` CX 近场 vs $500\lambda$ `-66.3 / -89.5 dB` 远/近场）**的代际跨越；
  - 汇总 **FPO / Full-GBMA V2 / Hybrid GBMA–FPO / GRASP** 统一工程选型矩阵（低中频窄角单反 → FPO；宽频/宽角多切面、极近场 CATR、赋形迭代 → `Full-GBMA V2`；双反大范围 2D 全立体图 → `Hybrid GBMA–FPO`）。
- **对应脚本**：[run_dual_reflector.py](file:///d:/pythonprjts/pogbma-geminni/scripts/run_dual_reflector.py)、[run_offset_dual_50ghz.py](file:///d:/pythonprjts/pogbma-geminni/scripts/run_offset_dual_50ghz.py)
- **规划图表**：
  - `表 4-2` 15 GHz 卡塞格伦全方法（GRASP / Dual-FPO / Full-GBMA V2 / ABCD-GBMA / SBR）及 50 GHz 偏馈双反 3 切面/2D 立体图全景对比表
  - `表 4-3` 本文双反 GBMA 与 Rieckmann (2002) 四维度直接对标表及统一场景选型决策矩阵
  - `图 4-3` 15 GHz 双反（CO & $\phi=45^\circ$ CX）及 50 GHz 偏馈双反 $\phi=45^\circ$ 自适应选束方向图与误差对比图
  - `图 4-4` 30–220 GHz 双反射面 Dual-FPO 与 Full-GBMA 耗时及加速比随频率变化双坐标曲线图

### 4.4 曲率监控多保真度零重展开双反射面主面赋形验证（~5.0 页，*工程应用收尾*）
- **4.4.1 冻结级间展开的 Zernike 主面形变精度边界与局部曲率监控机理**
  - 调用第 3.1.3 节虚拟等圆辅助面 `propagate_to_surface`（冻结 Stage 1 + Stage 2，单次射线推进 `22–72 ms`），在 50 GHz 偏馈双反上测试 4 档 Zernike 赋形幅度（`PV = 0.42λ, 1.84λ, 5.40λ, 10.43λ`）：
    - CO 峰偏 `-0.006 ~ +0.047 dB`，CO 复场 RMS **`-75.5 / -63.3 / -50.6 / -44.7 dB`**，CX RMS `-65.4 ~ -37.0 dB`；
    - 单轮迭代总耗时仅 **`0.44–0.63 s`**，较 Dual-FPO（`4.31–4.57 s`，含自动收敛 `~7.5 s`）提速 **`7.1×–9.8×`**（含收敛 **`12×–17×`**）；
  - 与 **Jacobi-Bessel（每轮必须重算二维曲面电流积分且不支持双反近场）** 和 **Chou & Pathak (2004)** 固定腰宽 GB 综合对比，提出基于第 3.2.2 节 $w_{\text{curv}}$ 判据的**实时三阶曲率监控护栏** $\eta_{\text{curv}} = \max_m \frac{k}{6}|z'''_m| w_m^3$，量化何时可放心零重展开推进、何时触发高保真度切换。
- **4.4.2 50 GHz 偏馈双反射面多保真度（Multi-Fidelity）主面赋形优化闭环算例**（🔧 *待后续独立固化脚本*）
  - 设定清晰具工程代表性的单一核心任务（如 **50 GHz 偏馈双反 8–12 阶 Zernike 低副瓣/波束赋形综合**）：
    1. 全局搜索阶段全程以冻结零重展开 GBMA + 曲率护栏驱动优化器（DE/PSO 或 L-BFGS-B）；
    2. 末段精修与验收锚定至 **Hybrid GBMA–FPO / Dual-FPO** 做独立复核（Multi-Fidelity 范式）；
  - 给出收敛曲线、主面形变云图、赋形前后方向图对比、代理与精确复核误差及总耗时提速收益。
- **规划图表**：
  - `表 4-4` 不同 Zernike 形变幅值（`0.42λ ~ 10.43λ`）下零重展开 GBMA 精度、$\eta_{\text{curv}}$ 指标与单轮迭代提速表
  - `图 4-5` 50 GHz 偏馈双反多保真度赋形优化收敛曲线、主面形变云图及最终方向图（优化前 vs GBMA 优化解 vs Dual-FPO 独立复核）

---

## 第 5 章 总结与展望（预计 4–5 页）

### 5.1 全文工作总结（~2.5 页）
- 严格围绕四大核心学术创新逐条定量回扣（明确算法降阶贡献与多线程工程消融边界）：
  1. **强曲率副面无极点高阶近场解与 Stage 1 加速**：`Zero-Pole HP-HO-NF` + 倾斜椭圆口径 + 2D 切向基/光环解耦 + 三层镜像折叠，CO `+27 dB`、CX `+31 dB`，副面传播提速 `3.13×`；
  2. **虚拟等圆辅助面 0-CG 2D-FFT 展开与信息论四重物理束数律**：剥离球面波载波压缩平面 4D 自由度 **~35×**，展开提速 `1,600×+`（`24.5 s → 4–15 ms`），建立以 $N_{\text{DoF}}$ 为下界的四重束数律与 `-55 dB` 包络谱自适应选束（束数 `-43.8% ~ -81.8%` 无损，跨栅瓣误差 `< -125 dB`）；
  3. **四级边缘复鞍点快算与 Hybrid GBMA–FPO 统一引擎**：独立鞍点提速 `21.1×`（1T `3.7×`），单反宽角提速 `3.4×–6.1×`、CATR 2D 静区提速 `5.5×–14.3×`，15 GHz 双反较 GRASP 快 `8.9×`，220 GHz 双反较 Dual-FPO 快 `10.2×`，50 GHz 双反 2D 立体图 `Hybrid GBMA–FPO` 仅 `2.85 s`；
  4. **曲率监控多保真度零重展开双反主面赋形**：冻结级间展开免网格推进，单轮提速 `7×–17×`，兼顾全局搜索效率与 Dual-FPO 末段精度锚定。

### 5.2 方法适用边界与未来研究展望（~1.5–2.0 页）
- **客观界定适用边界**（答辩核心加分项）：
  1. 单反窄角中低频（$< 100\lambda$）下自动收敛 FPO 仍快于 GBMA，本体系优势聚焦在**双/多反射面级联、毫米波/亚太赫兹宽角、极近场/紧缩场 2D 扫描与反复赋形迭代**；大角度双反 2D 全立体图则优先走 **Hybrid GBMA–FPO**；
  2. 零重展开 ABCD 追踪仅适用于低边照（$< -25\text{ dB}$）、弱曲率/低放大率准光 BWG 或平面折叠镜，而紧凑强凸双反因光斑测不准下界与边缘绕射必须结合级间 0-CG 2D-FFT 重展开；
  3. 0-CG 2D-FFT 依赖主导准球面/准平面波前，在无单一相心的极端多焦散场或剧烈遮挡场景下需引入更广义的相空间/域分解混合机制。
- **未来四条高价值前沿延伸方向**（深度衔接最新国际文献）：
  1. **任意实测喇叭与阵列馈源无缝接入（SWE → 闭式多 CSP + 4D 框架）**：引入 **Martini & Maci (Radio Sci. 2011 / PIER 2015 §5, Eq. 15)** 从 GRASP 球面波展开（SWE）到精确矢量多 CSP 的闭式解析转换（彻底摆脱宽角副面入射近轴误差），并在极端多焦散源侧衔接 4D 过完备相空间框架（FB-GBS）；
  2. **复杂载体、支架遮挡与多镜互耦域分解（CSP-GSM 混合框架）**：借鉴 **Martini & Maci (PIER 2015 §7, Eq. 16)** 的 CSP 广义散射矩阵（GSM）与解析互阻抗传输矩阵 $Z^{(1,2)} = \underline{\underline{\mathbf{G}}}_{EJ}(\mathbf{r}_1^{(c)} - \mathbf{r}_2^{(c)})\cdot\hat{\mathbf{u}}_1\cdot\hat{\mathbf{u}}_2$，将本文反射面 GBMA 模块嵌入域分解网络，解决多镜多次弹跳、副面撑杆与天线罩散射问题；
  3. **太赫兹多镜系统与 C++/OpenMP 热核下沉**：将 Stage 1 副面展开矩阵进一步层次化稀疏压缩，并将 `nearfield` 与 `farfield` 四级鞍点紧凑热核下沉至 `pybind11 + C++/OpenMP`（面向 300+ GHz 与 $K \ge 3$ 镜 BWG）；
  4. **百维 B-spline 赋形与端到端可微/伴随解析梯度 GBMA**：利用虚拟辅助面解析射线推进与 Stage 3 闭式表达式的天然光滑可微性，构建伴随解析梯度优化引擎，对接近年 Differentiable PO 趋势。

---

## 附录：正文写作规范、核心核验文献清单与开题纠偏

1. **必须修正的开题笔误**：
   - 开题进度表第 12 页 `2022.4-2026.7` → 正文/答辩材料中核清时间线；
   - 开题文献 `[20]` 作者误写为 `C R, MR R, CG P` → 标准格式为 `C. Rieckmann, M. R. Rayner, C. G. Parini, D. H. Martin, and R. S. Donnan, "Novel modular approach based on Gaussian beam diffraction for analysing quasi-optical multi-reflector antennas," IEE Proc. Microw. Antennas Propag., vol. 149, no. 3, pp. 160–167, Jun. 2002`（DOI: `10.1049/ip-map:20020390`）。
2. **本次 v2.0 新增重点核验英文文献（均已核对原刊/原文或官网信息）**：
   - **辐射场自由度与 CSP 展开总纲**：
     - O. M. Bucci and G. Franceschetti, *"On the degrees of freedom of scattered fields,"* *IEEE Trans. Antennas Propag.*, vol. 37, no. 7, pp. 918–926, Jul. 1989 (`10.1109/8.29386`).
     - E. Heyman and L. B. Felsen, *"Gaussian beam and pulsed-beam dynamics: complex-source and complex-spectrum formulations within and beyond paraxial asymptotics,"* *J. Opt. Soc. Am. A*, vol. 18, no. 7, pp. 1588–1611, Jul. 2001.
     - K. Tap, P. H. Pathak, and R. J. Burkholder, *"Exact complex source point beam expansions for electromagnetic fields,"* *IEEE Trans. Antennas Propag.*, vol. 59, no. 9, pp. 3379–3390, Sep. 2011 (`10.1109/TAP.2011.2161438`).
     - E. Martini and S. Maci, *"A closed-form conversion from spherical-wave- to complex-point-source-expansion,"* *Radio Sci.*, vol. 46, RS0E22, 2011 (`10.1029/2011RS004665`).
     - E. Martini and S. Maci, *"Generation of complex source point expansions from radiation integrals (Invited Paper),"* *Progress In Electromagnetics Research (PIER)*, vol. 152, pp. 17–31, 2015 (`10.2528/PIER15011702`)（已归档至 `docs/references/`）.
   - **惠更斯 CSP 反射面馈源与 GB 赋形综合**：
     - V. S. Bulygin, T. M. Benson, Y. V. Gandel, and A. I. Nosich, *"Full-wave analysis and optimization of a TARA-like shield-assisted paraboloidal reflector antenna using a Nystrom-type method,"* *IEEE Trans. Antennas Propag.*, vol. 61, no. 10, pp. 4981–4989, Oct. 2013.
     - H.-T. Chou and P. H. Pathak, *"Fast Gaussian beam based synthesis of shaped reflector antennas for contoured beam applications,"* *IEE Proc. Microw. Antennas Propag.*, vol. 151, no. 1, pp. 13–20, Feb. 2004.
   - **TICRA PO / 二阶 FFT / 多层 Fast-PO 与 Jacobi-Bessel**：
     - S. B. Sørensen, M. Lumholt, and H.-H. Viskum, *"On the use of FFT in surface shaping of contoured beam antennas,"* *IEEE AP-S Int. Symp.*, Boston, Jul. 2001.
     - O. Borries, H. H. Viskum, P. Meincke, E. Jørgensen, P. C. Hansen, and C. H. Schmidt, *"Analysis of electrically large antennas using Fast Physical Optics,"* *EuCAP 2015*, Lisbon, Apr. 2015.
     - V. Galindo-Israel, R. Mittra, and A. G. Cha, *"Aperture amplitude and phase control of offset dual reflectors,"* / R. Mittra, Y. Rahmat-Samii, V. Galindo-Israel, and R. Norman, *"An efficient technique for the computation of vector secondary patterns of offset paraboloid reflectors,"* *IEEE Trans. Antennas Propag.*, vol. 27, no. 3, pp. 294–304, May 1979（引用前建议核对最终页码与 DOI）.
3. **学术表达与符号统一**（落实开题专家第 1 条意见）：
   - 全文严格沿用 [THESIS_INNOVATIONS_AND_FORMULAS.md](file:///d:/pythonprjts/pogbma-geminni/docs/THESIS_INNOVATIONS_AND_FORMULAS.md) 第 0.3 节《全局统一符号表》（主曲率 $\kappa_1, \kappa_2$，波束数 $M$，观察点数 $N$，Chebyshev 粗节点 $K$，辐射场自由度 $N_{\text{DoF}}$，复偏移参数 $b$）；
   - 杜绝口语化措辞，并严禁照抄二手网页打印 PDF 中丢失根号 $\sqrt{\cdot}$ 的公式（全部以原文 PDF 与代码推导复核为准）。
4. **后续实验与出图排期建议**：
   - 第 4.4.2 节 50 GHz 偏馈双反多保真度赋形优化闭环脚本与全文论文级高清配图批量生成，可等第 1–3 章正文文字推进到位后再集中固化，避免反复重画。
