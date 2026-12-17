# 双极化矢量高斯波束展开（Dual-Pol Vector GBMA）实现与验证报告

## 1. 物理动机与核心原理

原单极化标量 GBMA 在每一级反射面展开时，都将入射矢量磁场投影到单一理想标量极化基 $\hat{e}_h$ 上，直接丢弃正交交叉极化分量。在**多反射面去极化、偏馈反射面、离焦扫描或任意极化馈源**场景下，这会导致交叉极化（CX / XPD）严重失真（例如 15 GHz 卡塞格伦双反 $\phi=45^\circ$ 对标 GRASP SE 24.0 时，原标量法 CX 峰值偏低达 $-22.39\text{ dB}$）。

### 1.1 双极化无散矢量高斯波束模型（零额外散射几何开销）
在波束局部右手正交系 $(\hat{x}_i, \hat{y}_i, \hat{z}_i)$（$\hat{x}_i\times\hat{y}_i = \hat{z}_i$）下，每束高斯波束同时携带两个正交复振幅 $(H_{0,x}, H_{0,y})$，由 Lax–Louisell 旁轴无散条件 $\nabla\cdot\mathbf{H} = 0$ 导出统一三维矢量入射磁场：
$$\mathbf{H}_m^i(x_i, y_i, z_i) = \sqrt{\frac{\det\mathbf{Q}(z_i)}{\det\mathbf{Q}(0)}}\, e^{-jk\left(z_i + \frac{1}{2}Q(z_i)(x_i^2 + y_i^2)\right)} \Big[ H_{0,x}\hat{x}_i + H_{0,y}\hat{y}_i - Q(z_i)\big(H_{0,x}x_i + H_{0,y}y_i\big)\hat{z}_i \Big]$$
由于正交双极化共享完全相同的传播轴、反射点 $\mathbf{O}_m$、局部曲率 $(\kappa_1, \kappa_2)$ 与相位函数，在 Chou–Pathak 远场/近场批量求解器中**无需倍增波束数，零额外牛顿迭代与复误差函数调用**，仅在幅度函数 `_fbar_batch` / `_fbar_nf` 中合并计算双极化矢量电流，几乎零额外散射耗时即可完整保留交叉极化。

### 1.2 全矢量最小二乘展开（`vector_expand.py`）
新增 [src/pogbma/solvers/gbma/vector_expand.py](../src/pogbma/solvers/gbma/vector_expand.py)：
- `fit_local_vector_gb_beams`：支持全 3D 磁场匹配（`match_mode='H'`）与 PO 表面电流匹配（`match_mode='J'`，匹配 $\hat{n}\times\mathbf{H}$），摆脱对先验理想极化基的依赖；
- 大规模主面采用 `cKDTree` 局部邻域 + $3N \times 2M$ 稀疏 CSR + **$2\times 2$ 块对角 Jacobi 预处理共轭梯度（CG）**（精确求逆每束 $(c_x, c_y)$ 耦合子块）；
- `fit_farfield_vector_gb_beams`：基于 Lax–Louisell 远场横波极化基 $\mathbf{p}_{m,q}(\hat{s}) = \hat{e}_{q,m} - \frac{\hat{s}\cdot\hat{e}_{q,m}}{\hat{s}\cdot\hat{d}_m}\hat{d}_m$，支持任意极化远场方向图矢量展开。

---

## 2. 四组递进验证结果（运行 `python scripts/verify_dual_pol_gbma.py`）

对比图已保存至 [outputs/figures/dual_pol_verification.png](../outputs/figures/dual_pol_verification.png)。

### Case 1：15 GHz 卡塞格伦双反 $\phi=45^\circ$ 超低电平 CX（$-66.8\text{ dB}$）对标 TICRA GRASP SE 24.0
GRASP 基准（`dual_grasp.cut`）：$\phi=45^\circ$ CO 峰 $= 62.770\text{ dBi}$，CX 峰 $= -4.064\text{ dBi}$（低于主瓣 $66.8\text{ dB}$）。

| 方法 | $\phi=45^\circ$ CO 峰偏 | $\phi=45^\circ$ CO 最大幅差 | $\phi=45^\circ$ CX 峰值 | CX 峰偏 (vs GRASP) | CX RMS 误差 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dual-FPO (PO 基准)** | $+0.000\text{ dB}$ | $-111.7\text{ dB}$ | $-4.069\text{ dBi}$ | $-0.006\text{ dB}$ | $-70.10\text{ dB}$ |
| **PO 副面 + 双极化 GBMA 主面** | — | — | **$-4.373\text{ dBi}$** | **$-0.310\text{ dB}$** | **$-27.54\text{ dB}$** |
| **Scalar Full-GBMA (旧版)** | $+0.044\text{ dB}$ | $-44.97\text{ dB}$ | $-26.452\text{ dBi}$ | **$-22.388\text{ dB}$** | $-9.94\text{ dB}$ |
| **Dual-Pol Vec-H Full-GBMA** | $+0.044\text{ dB}$ | $-44.97\text{ dB}$ | **$-1.841\text{ dBi}$** | **$+2.223\text{ dB}$** | **$-22.69\text{ dB}$** |
| **Dual-Pol Vec-J Full-GBMA** | $+0.044\text{ dB}$ | $-44.98\text{ dB}$ | **$-1.821\text{ dBi}$** | **$+2.243\text{ dB}$** | **$-21.93\text{ dB}$** |

> **物理解析（对毫米波研究尤为重要）**：
> 在超低电平 $-66.8\text{ dB}$ 交叉极化下，对第一级副面局域光斑半宽 $w_{\text{spot}}$ 扫描（$2.5\lambda\to 5.4\lambda$）发现明显的**双机制权衡**：
> - $w_{\text{spot}}$ 过窄（$2.5\lambda$）时，$(kw_{\text{spot}})^{-2}$ 二阶非旁轴四极交叉极化误差放大（CX 峰偏 $+3.20\text{ dB}$）；
> - $w_{\text{spot}}$ 增大至 $5\lambda\text{–}5.4\lambda$ 时，CX 峰偏收敛至 $+1.64\text{ dB}$（RMS $-25.2\text{ dB}$），但凸双曲面三次曲率误差使 CO 误差略抬升；
> - 在更高毫米波频段（60–300 GHz，$D_{\text{sub}} \gg 100\lambda$），允许选取更大的 $w_{\text{spot}}/\lambda$ 同时远小于 $D_{\text{sub}}/8$，两种误差将同步衰减。

### Case 2–4：偏馈、椭圆极化馈源与非对称双反射面强交叉极化对标

| 算例 | 基准 (CO / CX 峰) | Scalar 旧版 CX 峰偏 | Dual-Pol Vec-H CO 最大/RMS 误差 | Dual-Pol Vec-H CX 峰偏 | Dual-Pol Vec-H CX 最大/RMS 误差 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Case 2**：30 GHz 偏馈单抛物面 $\phi=90^\circ$ (vs FPO) | $48.84 / 27.89\text{ dBi}$ | $+0.046\text{ dB}$ | $-44.91 / -55.97\text{ dB}$ | **$+0.066\text{ dB}$** | **$-42.25 / -52.46\text{ dB}$** |
| **Case 3**：30 GHz 椭圆极化复合馈源偏馈单反 (vs PO) | $46.92 / 32.94\text{ dBi}$ | **$-121.90\text{ dB}$ (失效)** | $-42.68 / -53.52\text{ dB}$ | **$+0.060\text{ dB}$** | **$-42.67 / -53.51\text{ dB}$** |
| **Case 4**：15 GHz 偏置+35° 旋转极化双反 (vs Dual-FPO) | $60.13 / 57.03\text{ dBi}$ | **$-66.65\text{ dB}$ (失效)** | $-43.57 / -55.49\text{ dB}$ | **$+0.050\text{ dB}$** | **$-43.56 / -55.45\text{ dB}$** |

---

## 3. 涉及修改与新增文件

- **核心求解器**：[gb_single.py](../src/pogbma/solvers/gbma/gb_single.py)、[farfield.py](../src/pogbma/solvers/gbma/farfield.py)、[nearfield.py](../src/pogbma/solvers/gbma/nearfield.py)（原生双极化 `H0_x / H0_y` 与无散纵场项）
- **矢量展开模块**：[vector_expand.py](../src/pogbma/solvers/gbma/vector_expand.py)（新建）
- **双反级联与入口**：[dual_stage.py](../src/pogbma/solvers/gbma/dual_stage.py)、[run_dual_reflector.py](../scripts/run_dual_reflector.py)（默认启用 `dual_pol=True`）
- **验证与单测**：[verify_dual_pol_gbma.py](../scripts/verify_dual_pol_gbma.py)、[test_dual_pol_gbma.py](../tests/test_dual_pol_gbma.py)
