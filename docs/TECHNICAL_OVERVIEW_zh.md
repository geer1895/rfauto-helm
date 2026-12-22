# `rfauto-helm` 核心架构与技术细节概览

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/helm-architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/helm-architecture-zh-light.svg" />
    <img alt="rfauto-helm 内部架构与加速管线" src="../assets/helm-architecture-zh-light.svg" width="100%" />
  </picture>
</p>

本文用通俗清晰的语言，介绍 **`rfauto-helm` 是如何做到兼顾高速扫频与全波物理精度**的整体架构与关键技术细节。完整公式推导见 [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md)，跨求解器对标与已知边界见 [`FIDELITY.md`](FIDELITY.md)。

---

## 1. 为什么常规扫频慢？核心提速思路是什么？

传统频域全波求解器通常需要在每一个频点 $f_i$（例如 101–401 个频点）上重新分解一次大型复数稀疏矩阵 $A(f_i)$，耗时绝大部分消耗在矩阵分解上。

`rfauto-helm` 利用麦克斯韦 / 亥姆霍兹离散算子的**半仿射结构** $A(f) = \sum_q c_q(f) A_q$：

1. **只分解少量锚点频点**：通常仅在全频段选取约 **5–15%** 的关键锚点做对称对角均衡（$D_r A D_c$）与稀疏 LU 分解。
2. **零额外分解提取导数快照**：复用同一次锚点分解，直接算出 **Hermite 1/2 阶频率导数向量**并加入正交降阶基。
3. **大部分频点免求解直出**：通过降阶空间快速评估与误差认证，避免重复执行昂贵的稀疏分解。

## 2. 守住高 Q 精度的两条数学规则

- **非共轭双线性内积（$A^T = A \neq A^H$）**：含 PML 或介质损耗的互易麦克斯韦矩阵满足复对称而非厄米共轭对称。端口投影、变分门控与互易伴随一律使用无共轭的 `bilin_dot(u, v)`（$\sum_i u_i v_i$），而 Krylov 正交化保持标准厄米范数，严禁混用；遇铁氧体等非互易材料自动切为显式转置伴随求解。
- **Roussopoulos 双绝对门控（防零点除零、防漏谐振峰）**：在传输零点附近 $|S_{21}| \approx 0$，相对误差会失真除零。只有**同时满足**以下两条门禁，频点才会被直接接受（变分跳过）：
  1. 变分绝对误差门：$|\tilde{y}^T r_i| \le \tau_{\text{abs}}$（默认 `1e-3`，对应 `-60 dB` 复绝对误差）；
  2. 全局残差熔断门：$\|r_i\|_2 / \|b_i\|_2 \le \tau_{\text{res}}$（默认 `2e-2`），防止正交抵消漏判。

## 3. 回收式迭代精修与确定性熔断

未通过门控的少数频点（例如尖锐谐振峰附近）会进入回收式 **`Block-GCRO-DR`**，外层残差与解累加严格保持双精度 `complex128`（内层可选用 `complex64` 锚点因子并在 3 步未达标时自动回退双精度）。正交化按 **`CholeskyQR2` → `Shifted CholeskyQR3` → Householder QR** 三级自适应执行。内置 **Roofline 确定性熔断器**会实时追踪收敛率 $\rho_t$，一旦预计迭代开销接近重新分解代价，立即熔断并重锚。

## 4. 可移植纯 Rust 计算核（`helm_core`，零 OpenMP）

核心算力模块采用净室 Rust（`PyO3` + `rayon` + `faer`）编写，**严禁 C/C++ OpenMP**（杜绝 Windows 上 `libiomp5md.dll` 冲突），也**不绑定 `-C target-cpu=native`**（兼容 Intel、AMD、ARM64 与 Apple Silicon）：

- **Hilbert 重排与零原子加 Gather-by-DOF 组装**：加速 3D `p=1` 与 20 自由度分层 `p=2` Nédélec 四面体有限元及匹配的 2D `H(curl) × H^1` 模态波端口。
- **PEC/PMC 奇偶模自动对称折叠**：即使端口激励完全非对称，只要几何与材料满足 1/2/3 个镜面对称面，即可拆成解耦子问题并行求解再精确叠加。
- **运行期后端自动路由**：自动探测并按 `cuDSS`（可选 GPU）→ `MKL PARDISO`（可选 CPU Pro）→ 纯 Rust `faer_sparse` → `SciPy SuperLU` 顺序调度。

## 5. 精确伴随灵敏度与 33 项插件分层

- **精确参数伴随灵敏度（`geometric_adjoint.py`）**：基于非共轭双线性方程一次求得几何/材料参数导数（对照中心有限差分相对误差 $10^{-8}$–$10^{-10}$）；未支持的算例诚实标注，绝不拿频导 `dS/df` 冒充参数导数。
- **6 通用默认开 + 27 专属按需开**：6 项无损/带兜底的通用加速默认开启；27 项特定场景扩展（协调 3D Red-Green AMR、`p=3` 静凝聚、曲面 10 节点四面体、ORAS/BLR 区域分解、FE-BI 辐射截断、低频混合 `E-phi` 等）默认严格关闭，按需开启。

## 6. 设计边界与诚实性承诺

- 导出为**原始物理 S 参数**，绝不静默做无源强制或互易修正。
- 每次求解均附带冻结的 `AccuracyCertificate`（`schema_version: "3.0"`），并遵守 `#314` `measured_mask` 部分激励纪律。
- 始终保持**纯确定性全波物理求解器**定位（不退化为黑盒正向代理、零大模型运行期依赖、零 GPL/AGPL 代码）。
