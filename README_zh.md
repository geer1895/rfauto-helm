[English](README.md) | [简体中文](README_zh.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rfauto-ecosystem-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/rfauto-ecosystem-zh-light.svg" />
    <img alt="RFAuto 射频自动化开源生态架构图" src="assets/rfauto-ecosystem-zh-light.svg" width="100%" />
  </picture>
</p>

<h1 align="center">rfauto-helm</h1>

<p align="center">
  <img alt="Version: 4.0.0rc1" src="https://img.shields.io/badge/Version-4.0.0rc1-EA580C?style=flat-square" />
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-EA580C?style=flat-square" />
  <img alt="Python + Rust" src="https://img.shields.io/badge/Python%20%2B%20Rust-PyO3%20%2F%20rayon%20%2F%20faer-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-Compute%20Plane-EA580C?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-EA580C?style=flat-square" />
</p>

## 30 秒看懂：它是干什么的？

可以把 **`rfauto-helm`** 理解成**高速、无商业许可证墙的开源频域电磁扫频引擎**：基于 Apache-2.0 净室实现的麦克斯韦/亥姆霍兹求解器（Python + Rust `PyO3`/`rayon`/`faer`），内置可移植运行时硬件探测与路由，自动适配 Intel、AMD、Apple Silicon、ARM64、NVIDIA CUDA 与 AMD ROCm 服务器。

- 输入半仿射算子（或内置 6 类典型射频器件）与扫频频点表；
- 自动路由最优后端（`cuDSS -> mkl_pardiso -> faer_sparse -> scipy`），仅在极少数均衡锚点执行矩阵分解并附带 Hermite 导数快照，其余频点经精确 $O(r^2)$ QR 无抵消非共轭 Roussopoulos 双绝对门控判定，难频点交由回收 `Block-GCRO-DR` 精修；
- 输出原始物理 `SParamData` / `SolveReceipt`（严格保留 `#314` `measured_mask` 与 `v3.0` `AccuracyCertificate`）、标准 Touchstone `.sNp` 与 Zero-CDN `Loop Bench v3.1` 双主题 HTML 报告。

> **无需安装全家桶。** 本仓库属于 **RFAuto** 开源生态，**100% 独立可用**：纯数学物理引擎，零 `rfauto` 依赖、零大模型依赖、零 GPL/AGPL 传染。

### 本仓库在 RFAuto 家族中的位置

| 仓库 / 包名 | 架构分层 | 一句话说清做什么 | 能否独立安装 |
| :--- | :--- | :--- | :--- |
| `rfauto` | 编排与智能体层 | 统筹 AI Agent、优化闭环与仿真器调度 | 可选宿主 |
| `rfauto-kb`（`design-kb`） | 记忆与先验层 | 本地离线沉淀历史电路资产与热启动先验 | 可以（`MCP / JSON`） |
| `rfauto-contract`（`rf-contract`） | 法典与验收层 | 算物理极限、做 `.sNp` 体检、验 YAML 契约 | 可以（零求解器、零大模型） |
| **`rfauto-helm`** | **物理算力层** | **本仓库** — 开源频域麦克斯韦/亥姆霍兹电磁加速引擎 | **可以（零大模型、零 GPL）** |

> **用 AI Coding Agent 操作本仓库？** 请先让 Agent 阅读仓库根目录的 [AGENTS.md](AGENTS.md)、[skills/rfauto-helm/SKILL.md](skills/rfauto-helm/SKILL.md) 与 [llms.txt](llms.txt)，以获取命令表、退出码和安全红线。

---

## 核心架构与技术实现

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/helm-architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/helm-architecture-zh-light.svg" />
    <img alt="rfauto-helm 内部架构与加速管线" src="assets/helm-architecture-zh-light.svg" width="100%" />
  </picture>
</p>

- **半仿射锚点复用**：仅对约 5–15% 的关键锚点频点执行均衡稀疏分解，零额外分解成本提取 Hermite 1/2 阶导数快照构建降阶基。
- **高 Q 诚实门控**：严格区分非共轭双线性内积（`bilin_dot`，$A^T = A$）与厄米 Krylov 范数，通过 Roussopoulos 双绝对门控同时防除零与漏谐振。
- **可移植纯 Rust 核心（零 OpenMP）**：包含 Hilbert 重排、零原子加 3D `p=2` 组装、PEC/PMC 奇偶模折叠与运行期自动路由（`cuDSS` → `MKL PARDISO` → 纯 Rust `faer` → `SciPy`）。
- **延伸阅读**：查看图文版 [核心架构与技术细节概览](docs/TECHNICAL_OVERVIEW_zh.md)（完整推导见 [MATHEMATICAL_SPEC.md](docs/MATHEMATICAL_SPEC.md) 与 [FIDELITY.md](docs/FIDELITY.md)）。

---

## 跨求解器 3D 精度与速度双账本基准（AMD Ryzen 7 7700，8C/16T CPU）

为确保加速不以牺牲精度为代价，所有 3D 实测严格按两本独立账本披露：
- **Layer A（同网格纯算法加速比）**：完全相同网格下对比 `rfauto-helm` 与直接 FP64 `mkl_pardiso`，汇报全频最坏扫频误差 $E_{\text{sweep}} = \max |S_{\text{fast}} - S_{\text{direct FP64}}|$。
- **Layer B（进程外跨求解器对决）**：对比真机 **Ansys HFSS 2025 R1**、**COMSOL 6.3**、**openEMS 0.37.0 (FDTD)**、**NGSolve 6.2.2607** 及解析解，汇报最坏复数绝对误差 $\max |\Delta S|$、幅相偏差与端到端墙钟（明确拆分组装 + 扫频）。

| 3D 算例（频点网格） | 参考 / 对比引擎 | 耗时（组装 + 扫频） | Layer-A 同网格 | 精度 vs 参考（`max\|dS\|` / 关键指标） | `E_sweep` (FP64) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 平行板 TEM（`1–10 GHz`, `51f`） | HFSS 2025 R1 / COMSOL 6.3 / NGSolve 6.2 | `38.70 s` / `17.18 s` / `93.58 s` | — | `2.66e-3` / `2.22e-7` / `1.56e-6` vs ABCD | — |
| | **`rfauto-helm` `high_accuracy`（`2,896` DOFs）** | **`0.109 s`**（`0.035+0.074 s`, `3/51` 锚点） | **`9.5×`**（`dir=0.70 s`） | **`2.35e-4`**（`d\|S21\|=0.000 dB`, `dPh=0.01°`） | **`9.59e-14`** |
| WR-90 氧化铝介质板（`8.2–12.4 GHz`, `101f`） | HFSS 2025 R1 / COMSOL 6.3（`42,925` 四面体） | `32.35 s` / `185.38 s` | — | `5.37e-3` / `2.56e-4` vs ABCD | — |
| | **`rfauto-helm` `high_accuracy`（`25,336` DOFs）** | **`1.101 s`**（`0.240+0.860 s`, `3/101` 锚点） | **`18.6×`**（`dir=16.03 s`） | **`1.10e-3`**（`d\|S21\|=0.002 dB`, `dPh=0.04°`） | **`5.33e-10`** |
| WR-90 感应膜片滤波器（`8.2–12.4 GHz`, `101f`） | HFSS 2025 R1 / COMSOL 6.3（`36,656` 四面体） | `75.09 s` / `136.70 s` | — | `f0=10.0058` / `10.0129 GHz`（`d\|S21\|=0.276 dB`） | — |
| | **`rfauto-helm` `x-fine`（`42,722` DOFs, v2.3 双面折叠）** | **`1.678 s`**（`0.352+0.258+1.068 s`, `4` 子空间） | — | **`f0=10.0076 GHz`**（`+1.8 MHz`, `d\|S21\|=0.074 dB`, `dPh=0.81°`, **vs HFSS `44.8×`**） | `2.65e-13` *(`fine`)* |
| 50 Ω RO4350B 微带 `mline`（`1–5 GHz`, `41f`） | HFSS 2025 R1 / openEMS 0.37（`L_eff=86.67 mm`） | `71.78 s` / `28.09 s` | — | `eps_eff=2.9163` / `2.9343`（HJ `2.8526`） | — |
| | **`rfauto-helm` v2.3.0（`20,984` DOFs, 不折叠 / 双面折叠）** | **`1.743 s` / `3.587 s`**（`v2.0: 1.396 s`, **vs HFSS `41.2×`**） | **`6.6×`** | **`eps_eff=2.8786`**（vs HJ `+0.91%`, vs HFSS `-1.29%`） | **`4.80e-13`**（`fold=7.58e-13`） |
| 35 µm SISL 悬置带线（`10–40 GHz`, `41f`） | HFSS 2025 R1（`MaxDeltaS=0.005`） | `45.95 s` | — | `eps_eff=1.6013`, `IL=0.0176..0.0815 dB` | — |
| | **`rfauto-helm` v2.3.0（`25,522` DOFs, 不折叠 / 双面折叠）** | **`2.128 s` / `4.993 s`**（`v2.0: 1.986 s`, **vs HFSS `21.6×`**） | **`5.2×`** | **`eps_eff=1.5842`**（`-1.06%`）, **`dIL=0.0022 dB`** | **`6.23e-14`**（`fold=6.23e-14`） |
| SISL 线 MKL 线程治理折叠（`10–40 GHz`, `61f`） | **`rfauto-helm` v3.0.0（`16,886` DOFs, 不折叠 / 双面折叠）** | **`0.817 s` → `0.521 s`**（`3` / `6` 锚点，**折叠提速 `1.57×`**） | — | 不折叠 vs 折叠 `max\|dS\|=3.36e-10` | *(一致)* |
| 24×16 35 µm 实体铜像素 SISL BPF（`10–30 GHz`, `41f`） | **`rfauto-helm` v3.0.0（`67,662` DOFs, `5/41` 锚点）** | **`1.41 + 5.28 s`**（挖除 `846` 铜四面体） | — | vs HFSS 8-pass 通带 `mean\|dS21\|=0.849 dB`（`max=1.702 dB`） | `passive=True`, `KK=0.999` |
| | **`rfauto-helm` v3.0.0（`105,762` DOFs, `5/41` 锚点）** | **`16.11 + 9.91 s`**（挖除 `846` 铜四面体） | — | vs HFSS 8-pass 通带 `mean\|dS21\|=0.815 dB`（`max=1.665 dB`） | `recip=5.66e-13`, `KK=0.999` |

*其他 v3.0.0a1 专项实测亮点*：
- **50 组 3D 像素化 SISL 重构扫频（`LocalPatchSchur3D`，`2,384` DOFs, `16` 像素, `21f`）**：预计算 `693.4 ms` + **50 组完整 21 频点全波扫频总计 `882.8 ms`（`17.66 ms/设计`）**，与单体 3D FEM 精确误差 **`2.563e-15`**。
- **外部 `Gmsh` 闭环 AMR（WR-90 膜片滤波器）**：严格单调加密 `1,814 → 2,020 → 2,802 → 4,052` 四面体（`rel_eta: 0.216 → 0.169`，`max|dS vs HFSS|: 0.273 → 0.237`，每轮均仅 `3` 锚点）。
- **3D `SubdomainSchur3D`（`9,932` DOFs, `gamma=1,693`）**：初始化精确误差 `2.941e-14`，单子域局部修改精确误差 `5.363e-15`。
- *完整实验方法、COMSOL 单频点 `BoundaryModeAnalysis` 异常记录与端口极性说明均透明公开于 [docs/FIDELITY.md](docs/FIDELITY.md)。*

## 本机算法级 CPU 实测基准（单颗 AMD Ryzen 7 7700，8C/16T，AVX-512，无 GPU）

所有二进制均采用可移植编译（严禁 `target-cpu=native`），SIMD 核（`AVX-512` / `AVX2+FMA` / `NEON` / 标量）与稀疏后端在运行期自动探测并分发。

| 基准算例 | 自由度 | 工作量 | SuperLU FP64 | `rfauto-helm` v1.0.0 | 加速比（vs SuperLU） | 最坏误差 $E_{\max}^{\text{dB}}$ / 相对误差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次扫频（`mkl_pardiso`, H=1, 6/402 锚点） | 28,800 | 201 频点 | 113.56 s *(5 点)* | **193.65 ms** | **586.4×** | **-93.77 dB** *(5 点)* |
| 单次扫频（`mkl_pardiso`, H=2, 6/402 锚点） | 28,800 | 201 频点 | 113.56 s *(5 点)* | **273.89 ms** | **414.6×** | **-221.90 dB** *(5 点)* |
| 单次扫频（`faer_sparse` 纯 Rust, H=1） | 28,800 | 201 频点 | 113.56 s *(5 点)* | **295.90 ms** | **383.8×** | **-93.77 dB** *(5 点)* |
| `ParametricSweepSession`（12 锚点, 19/25 零锚） | 28,800 | 25 × 201f | 2,839.0 s *(推算)* | **0.674 s** *(v1.1)* | **4,210×** | **-130.35 dB** *(3 点)* |
| `BroadbandAPFEngine`（`exact` / `adaptive_aaa`） | 12,800 | 50 × 201f | 1,200.2 s *(推算)* | **1.68 s / 1.22 s** | **715× / 981×** | **exact / AAA** |
| 15 轮 `L-BFGS-B`（`BroadbandOptimizerBridge`） | 8 优化量 | 9 迭代 | — | **3.16 ms** | 零额外求解 | 损失 `0.6604 -> 0.5519` |
| 4 腔稀疏 Schur 级联（`2/4` 瓦片分解） | 4 × 1,200 | 单腔修改 | 7.92 ms *(整体)* | **6.04 ms / 2.66 ms** | **2.98×** *(修改)* | `9.87e-16` |
| 3D `p=2` Nédélec 组装（162 四面体） | 1,314 | 单次组装 | 102.84 ms *(py)* | **1.37 ms** *(Rust)* | **75.3×** | `1.08e-15` |
| 无矩阵 3D Helmholtz / 2.5D PML | 32,768 / 28,800 | 单次乘积 | — | **0.088 / 0.064 ms** | 零 CSR 内存 | `<= 1e-12` vs CSR |

*注*：28.8k DOFs × 201f 下稳态调优 MKL PARDISO `phase=22` 复用基线约 `2.39 s`。**进程外真机 3D `p=2` 对决 `NGSolve 6.2.2607`（51 频点，经 `rfauto-contract` 仲裁 `PASS`）**：WR-90 `50 Ω`（`6,260` 自由度）`rfauto-helm` **`0.183 s`**（仅 3/51 锚点，`max|dS|=1.02e-3`）vs `NGSolve` `214.78 s`（`5.71e-4`，**1,171×**）；失配平行板 TEM（`Z0≈30.1 vs 50 Ω`）`rfauto-helm` **`0.056 s`**（`1,786` 自由度，`5.68e-4`，**1,682×**）/ **`0.123 s`**（`4,588` 自由度，`3.19e-5`，**761×**）vs `NGSolve` `93.58 s`（`1.56e-6`）。注：`NGSolve` 默认适配器走逐频 `umfpack` 且网格更密，对比已同时列明自由度与误差口径。

## 通用默认开启 vs 专属按需插件架构（v1.0.0 — 共 33 项）

对**所有器件通用**的优化默认开启（数学无损或带自动精确回退）；`27` 项针对特定器件或工作流的专用插件默认严格**关闭（Opt-In）**，可通过只读推荐检测器 `recommend_plugins(ProblemDescriptor)` 或 `rfauto-helm plugins --json` 查看并显式启用。

| 分类 | 插件名称 | 默认状态 | 说明 |
| :--- | :--- | :---: | :--- |
| 通用 | `fast_sparse_waveport` | **开启** | 残差门控稀疏 Shift-Invert 2D `p=2` 波端口与截面去重（组装提速 `10×–14×`） |
| 通用 | `multimode_bordered_waveport` | **开启** | 稀疏 bordered rank-1 多模波端口耦合（零稠密填充） |
| 通用 | `p2_mirror_symmetry_folding` | **开启** | 带代数不变门控（`<= 1e-10`）的 3D `p=2` 1/2/3 面 PEC/PMC 折叠（自动跳过铁氧体与非对称网格） |
| 通用 | `rust_p2_topology_axpby` | **开启** | 可移植 Rust `rayon` `p=2` 拓扑提取、CSR 切片与分实虚 SoA `axpby`（`<= 1e-13`） |
| 通用 | `guarded_fp32_anchor_auto` | **开启** | `>= 40k` DOFs 自动启用 `complex64` 锚点 + FP64 IR（3 步未达标自动回退 `complex128`） |
| 通用 | `p2_hierarchical_self_audit` | **开启** | 零额外求解的 `p=2` 分层高阶电能占比自检 |
| 专属 | `goal_oriented_dwr_amr` | 关闭 | 主/伴随对偶加权残差（DWR）外部 `.pos` AMR 加密 |
| 专属 | `implicit_krylov_schur_ddm` | 关闭 | 无稠密接口块的隐式 Krylov-Schur 区域分解 |
| 专属 | `differentiable_pixel_topology` | 关闭 | SIMP + Heaviside 延拓与密度滤波（离散损失 `7.45 -> 0.29`） |
| 专属 | `low_freq_stabilization` | 关闭 | 混合 `E-phi` 散度约束 FEM，稳定下探至 `1 kHz` |
| 专属 | `passive_macromodel_tdr` | 关闭 | 标量/矩阵 Vector Fitting、哈密顿无源修正、SPICE `.subckt` 与 TDR/眼图 |
| 专属 | `huray_conductor_loss` | 关闭 | Huray 雪球表面粗糙度与有限厚度 `coth` 导体阻抗 |
| 专属 | `active_circuit_cosim` | 关闭 | Schur 内部端口、Bosma 噪声、单音 HB Load-Pull 与双音 HB IM3/OIP3（`8.5 ms`） |
| 专属 | `radiation_ntff_3d` | 关闭 | 3D 惠更斯盒 NTFF 远场、方向性系数、轴比与相控阵有源扫描 `S` |
| 专属 | `electro_thermal_ale_coupling` | 关闭 | 同网格 Rust `P1` 热传导 + `ALE-CBF` 零重网格温漂（`5.0 ms` / `4,320` 四面体） |
| 专属 | `speculative_multifidelity` | 关闭 | 批量候选草算-精验推测筛选器（零未核验放行） |
| 专属 | `layout_neutral_bridge` | 关闭 | 净室 JSON Layout IR + 纯标准库 GDSII / KiCad `.kicad_pcb` 导入器 |
| 专属 | `adaptive_hp_local` | 关闭 | 协调混合 `p=1/p=2` 子空间切片（`25,522 -> 9,453` DOFs，`-63.0%` / `18.4 ms`） |
| 专属 | `multiaxis_tensor_ale` | 关闭 | 多区域三轴坐标拉伸 ALE 与解析导数 `dA/ds`（`<= 1e-7` vs 有限差分） |
| 专属 | `scalable_ams_preconditioner` | 关闭 | 对称乘性 Hiptmair-Xu AMS-lite 辅助空间 Maxwell 预条件器 |
| 专属 | `floquet_dispersion_3d` | 关闭 | 3D Bloch 周期 `Gamma->X->M->Gamma` 色散与 EBG 带隙扫描（`8.7 ms` / 10 点） |
| 专属 | `tolerance_yield` | 关闭 | 伴随驱动 1,000 次蒙特卡洛良率评估（`2.1 ms`）与最坏角点精确复核 |
| 专属 | `gsm_brick_cache` | 关闭 | 磁盘复用多模 GSM 砖块缓存（`.npz`/`.json`）与 Redheffer 星积级联 |
| 专属 | `static_condensed_p3_fem` | 关闭 | 带单元级内部气泡静态凝聚的分层 `p=3` Nédélec 四面体 |
| 专属 | `curved_isoparametric_tet` | 关闭 | 面向曲面几何的 10 节点二阶等参四面体单元 |
| 专属 | `subcell_anisotropic_smoothing` | 关闭 | 亚网格介质界面的各向异性算术/调和张量平滑 |
| 专属 | `oras_robin_ddm_3d` | 关闭 | 重叠限制加性 Schwarz（ORAS）Robin 区域分解求解器 |
| 专属 | `blr_interface_precond` | 关闭 | 面向 DDM 界面的分块低秩（BLR）SVD 压缩预条件 |
| 专属 | `febi_radiation_truncation` | 关闭 | 自由空间 EFIE 格林函数边界积分辐射截断算子 |
| 专属 | `epr_loss_analysis` | 关闭 | 能量参与比（EPR）与介质/表面损耗 `Q_d` 分解 |
| 专属 | `nitsche_nonconforming_stitch` | 关闭 | 跨非协调网格的对称 Nitsche 弱切向连续耦合 |
| 专属 | `nonlinear_dispersive_eigen` | 关闭 | Chebyshev 线性化 CORK 风格非线性色散/有损本征求解器 |
| 专属 | `broadband_ephi_p2_gauge` | 关闭 | 二阶混合 `E-phi` 散度稳定 FEM，消除低频击穿 |

*v2.3.0 扩展插件实测*：**Heaviside 像素延拓（`16 px`, `4/11` 锚点）**：`loss_cont=0.1318`, `loss_disc=0.2921`（无延拓基线 `7.4458`）；**双音 HB（`max_order=3`）**：`8.47 ms`（`res=5.72e-14`, `IM3=-25.85 dBc`, `OIP3=23.17 dBm`）；**1,000 次伴随良率 MC**：`2.10 ms`；**Floquet 3D（10 k 点）**：`8.7 ms`；**混合 `p=1/p=2`（砍掉 `63.0%` DOFs）**：`18.4 ms`；**MultiAxisALE `dA/dsz`**：`113.5 ms`。

## v4.0.0rc1 核心能力
- **Q6 候选版总收敛与 8 张 18M 双语双主题 SVG 刷新（`v4.0.0rc1` / Cargo `4.0.0-rc.1`）**：将 `W7–W21` 全部 18 个月净室算力栈（稀疏张量 IR、`tet_wild_3d`、黎曼各向异性重剖、曲边 P2 贴体、混合 `H(curl)`、9 标量非互易铁氧体、Floquet/TFSF/RWG CMA、因果色散与 Gradient SIBC、6 链全伴随、3D `P2` 热弹 FEA、微放电/巴申、超导量子 EPR/Q3D PDN、DGTD/LTS、SBR-PO/UTD、`hp`-DWR、`p=2..6` 和因子分解/LOR、GPU 常驻/`wgpu`/`[mpi]`、`[diff]` 隐式 AD/包络·ISF/3D 拓扑·ILT·STEP/`[data]` 工厂、STEP AP214 B-Rep 统一管线、13 族精度双账本与 Q5 零泄漏卫生门禁）统一收敛至 Python PEP 440（`4.0.0rc1`）↔ Cargo SemVer（`4.0.0-rc.1`），全量刷新 8 张零外链双语双主题 SVG（4 张生态图与家族公开仓逐字节一致），并新增 `tests/test_v400rc1_w22_convergence.py` 守护全部收敛不变量。
- **Q5 里程碑：全仓卫生与告警清零、资源句柄零泄漏与核心性能回归快照（`v3.9.0`）**：新增 **`tests/test_v390_w21_hygiene_and_perf_guard.py`** 审计全部 `137` 个 Python + `36` 个 Rust 源码文件（**`0`** 处可执行 `.vdot` 调用、**`0`** 处 `with` 外裸 `open()`、**`0`** 盘符字面量、**`0`** `-C target-cpu=native`、**`0`** OpenMP、**`STRAY_PYDS=0`**、SuiteSparse GPL AST **`137` 文件 `0` 违规**），实证 `PDSessionPool` 零残留 OS `SharedMemory`、`MKLPardiso64Backend` OOC 零污染工作目录、`.rfpack.zip v3` 零句柄锁且 **`0` `ResourceWarning`**，并记录实测 CPU 核心性能回归快照（`cavity_2p5d 51f`: **`118.36 ms`**、峰值 **`8.54 MB`**、`max_sv=0.999211`；`SparseTensorIR 512×512`: **`0.32 ms`**、误差 `0.00`；Kirby-Logg `p=2` `576` 四面体: **`7.30 ms`**、`err_K=1.40e-15`、`err_M=1.53e-15`）。
- **端到端 13 大能力族精度-速度-内存-盲区双账本与防漂移门禁（`v3.8.0`）**：升级 [`docs/FIDELITY.md`](docs/FIDELITY.md)，清零全部滞后 `v3.2.0` 标题并结构化固化 `W7–W19` 全部 13 大能力族（`F01`–`F13`）的真实仓内 `.py`/`.rs` 模块路径、实测定量误差、速度/内存/CPU 回退诚实披露（离散 GPU 与多节点 MPI 绝不虚报加速比）及明确盲区边界；新增 `tests/test_v380_w20_fidelity_double_ledger.py` 实现每次 CI 自动文档防漂移与代表性内核活体数值核验（`SparseTensorIR <= 1e-13`、非互易转置伴随守卫 `<= 1e-8`、BCS `T -> 0+` 与单模 Transmon `|alpha| = E_C/h <= 1e-14`、`sbr_po_utd` 亚波长 `OUT_OF_ASYMPTOTIC_REGIME_WARNING` 及全仓 SuiteSparse AST `violations = 0`）。
- **净室 ISO-10303-21 STEP AP214 B-Rep 拓扑导入与多材料曲边 3D 一键直通管线（`v3.7.0`）**：新增 100% Apache-2.0 净室 **`io/step_brep_importer.py`**（零 GPL `CGAL`/零 LGPL `OpenCASCADE`），解析 ISO-10303-21 `MANIFOLD_SOLID_BREP` / `CLOSED_SHELL` / `ADVANCED_FACE` / `PLANE` / `CYLINDRICAL_SURFACE` / `SPHERICAL_SURFACE`，往返 W18 `.step` 误差 **`v_err=0.0`**、**`vol_err=1.96e-16`**（`watertight=True, chi=2`），精确提取解析圆柱半径（误差 `0.0`），对悬空引用或非闭合壳抛 `StepImportError`；新增 **`fem/unified_cad_pipeline.py`**（`run_csg_to_curved_3d_solve_pipeline`）并加固 `crates/helm_core/src/curved_snap.rs` 多轮不动点安全曲率回退，端到端贯通 `多材料 CSG/STEP -> tet_wild_3d -> mixed_hcurl -> curved_snap -> 曲边 3D p=2 求解`（`1,920` 四面体 / `11,494` 自由度、`n_materials=2`、**`n_inverted=0, n_hanging_nodes=0, mixed_hcurl_sym_err=0.0`**、`n_snapped=108/104`、**`n_invalid_curved_tets=0, min_det_keast11=6.01e-11/1.09e-10 > 0`**、严格无源 **`max_sv=0.998967/0.998785 <= 1.0`**、互易 `<= 2.89e-14` 并导出 `.rfpack.zip v3`；全仓 SuiteSparse AST 审查 **`137` 文件 `0` 违规**）。
- **可选 `[diff]` 隐式 AD 桥、包络瞬态与 ISF 相噪、3D 多材料拓扑/ILT/悬垂 DRC/STEP 与 Zarr·Parquet 物理数据工厂（`v3.6.0`）**：新增可选 **`[diff]`**（`fem/diff_bridge.py`：`jax.custom_vjp`、`torch.autograd.Function` 与连续伴随 RK4 ODE 钩子，严格封装非共轭双线性伴随，对照中心有限差分误差：对称 **`2.55e-10`**、非互易 **`2.19e-10`**、ODE **`5.74e-9`**，零 `.vdot`、零新增必选依赖，硬门控红牌 #19 拒绝展开 Krylov/LU 与 `wp.Tape`）；新增 **`active/envelope_phase_noise.py`**（Crank–Nicolson/BDF2 慢变复包络瞬态对照失谐 RLC 阶跃解析解误差 **`5.79e-6`**，非线性 PA 检出 ACPR `-85.45 -> -21.60 dBc`，以及 Poincaré-Floquet Hajimiri–Lee ISF **`gamma_rms_sq=0.500030`**、`corr=0.999963`、精确 Leeson 斜率 **`-20.0000 dB/dec`**）；新增 **`fem/volume_topology_ilt.py`**（3D 多材料 SIMP 非共轭伴随误差 **`2.99e-9`**、L-BFGS-B `loss: 6.86 -> 5.05`、曲边 ILT `R_min=18.42 µm / MFS=120.0 µm`、`>= 45°` 悬垂 DRC 检出 `0.0°` 悬臂、零 OpenCASCADE 净室 ISO-10303-21 STEP AP214 导出 `255` 实体 `chi=2`）；新增可选 **`[data]`**（`io/physics_data_factory.py`：中性 `rfauto.physics_factory.v1` Zarr v3 + JSONL/Parquet 数据工厂与 SHA-256 防篡改守卫，直连 `rfauto-kb 2.6.0`，配良构 `.vtu`、零外链 glTF 2.0 `.gltf` 与局部/1g/10g SAR `1.076923 W/kg` 精确误差 `<= 1e-12`；全仓 SuiteSparse AST 审查 **`135` 文件 `0` 违规**）。
- **零 PCIe 往返 GPU 常驻扫频、`wgpu`/Metal 跨平台原型与可选 `[mpi]` 分布式 DDM（`v3.5.0`）**：新增 **`backends/gpu_resident_backend.py`**（`DeviceBuffer`、`GpuResidentWorkspace`、`run_gpu_resident_sweep`），将预上传、零扫频期主机-设备搬运（`h2d=11`、`host_device_transfers_in_sweep=0`、`d2h=1`，非法搬运立即抛 `RuntimeError`）、严格非共轭 `B^T X` 端口提取与确定性 `cpu_resident_mirror` 回退融为一体，对照 SciPy FP64 黄金参考误差 **`rel_y=5.16e-14`**、**`rel_s=2.45e-17`**、严格无源 **`max_sv=0.999723 <= 1.0`**（零钳位、零 `.vdot`）；新增可选 **`[gpu-wgpu]`**（`backends/wgpu_metal_backend.py`，面向 Metal/Vulkan/DX12 的净室 WGSL 分离 SoA SpMV 与非共轭双线性点积着色器，含诚实 FP64 探测与 Rust/NumPy CPU 透明回退：**`spmv=0.00`**、**`dot=2.61e-16`** vs 错误 `.vdot` **`2.076`**）；新增可选 **`[mpi]`**（`backends/distributed_ddm.py`，内置宽松 BSD/MIT/Apache-2.0 白名单 `local_rayon_ddm`/`petsc`/`slepc`/`hypre`/`trilinos`/`scalapack` 与硬性 GPL 拦截 `DistributedDDMLicenseError`，经 `LocalMPICommunicator` 封装纯 Rust `rayon` `ORASDDMSolver3D`：**`n_ranks=2` 误差 `1.32e-14`**、**`n_ranks=4` 误差 `1.08e-14`**；全仓 SuiteSparse AST 审查 **`131` 文件 `0` 违规**）。
- **高阶 `p=2..6` $H(\text{curl})$ 和因子分解 + LOR、可选 `[gpu-triton]` 融合核与 SuiteSparse 许可铁墙（`v3.4.0`）**：新增纯 Rust `rayon` 六面体 $Q_p^{\text{curl}}$（`p=2..6`）和因子分解（`matrix_free.rs`、`fem/matrix_free_hcurl.py`：对照显式 FP64 CSR 黄金误差 **`3.56e-16`–`7.86e-16`**，LOR `p=1` 预条件将 `p=4` 损耗 GMRES 迭代由 **`874` 压至 `30`**，`p=5/6` 省内存 **`389.6×` / `625.2×`**）、可选 **`[gpu-triton]`** 分离 SoA 核（`backends/triton_kernels.py`，CPU 回退 `<= 3.21e-17`，零 `.vdot`）及 SuiteSparse 许可隔离墙（`backends/suitesparse_adapter.py`：仅允许 Apache-2.0 `graphblas` 与 BSD-3 `amd`/`colamd`，运行期与 AST 硬拒 GPL `umfpack`/`spqr`/`cholmod`）。
- **3D 节点 DGTD + 多速率 LTS + 匹配 UPML、电大尺寸 SBR-PO + UTD 与目标导向 `hp`-DWR AMR（`v3.3.0`）**：新增纯 Rust `rayon` 3D `p=1/p=2` 节点 DGTD + 两级 LTS（`dgtd_lts.rs`、`timedomain/dgtd_lts.py`：对照 FP64 黄金 `<= 2.11e-16`，PEC 腔能量 `1.000000000000`，LTS `2.18e-5` / 粗单元 RHS 减半 `50.0%`，X 波段 WR-90 宽带脉冲 `max|dS|=0.00356`、`max_sv=1.000338`）、净室 AABB BVH 多跳 SBR-PO + Kouyoumjian–Pathak UTD（`radiation/sbr_po_utd.py`：$6\lambda$ 平板与 90° 二面角误差 `0.0000 dB`，UTD `F(X)` `7.53e-15`，强制附带诚实 `asymptotic_validity` 提示）及严格非共轭双线性 `hp`-DWR 自适应加密（`dwr_hp_amr.rs`、`fem/dwr_hp_amr.py`：对照黄金 `2.08e-16`，10 GHz WR-90 膜片腔以 `3.09×` 更少自由度超越均匀 `p=1`，曲面 P2 `n_invalid_curved_tets=0`）。
- **低温超导量子 EPR/BBQ 物理模块与纯 Rust `rayon` 3D Q3D / PDN / IR-Drop 提取器（`v3.2.0`）**：新增净室 **`quantum/superconducting_epr.py`**，落地 BCS / Mattis–Bardeen 表面阻抗与薄层动态电感（内置 `Al`/`Nb`/`Ta`/`NbTiN`，$T\to 0^+$ 精确收敛至 $\hbar R_\square/(\pi\Delta_0)$ 误差 **`0.00`**，`Al 0.579`–`NbTiN 11.407 pH/sq`，随 $T\uparrow T_c^-$ 单调递增，经无溢出 `k0e` 保证 $\operatorname{Re}(Z_s)\ge 0$ 严格无源）、三界面 `MS`/`MA`/`SA` TLS 能量参与比（支持直连 3D `p=2` FEM 场解或平面 CPW 边界连续性解析缩放，`sum_p=1.0`、`Q_TLS=1.35e6`、`T1_TLS=42.97 µs`）及 Minev/Nigg EPR-BBQ 约瑟夫森 Kerr 与非谐性（单模 Transmon 极限 `|\alpha|=E_C/h=242.1279 MHz` 误差 **`2.35e-16`**，2 模耦合 `chi_qr=-10.017 MHz`、`T1_P=99.47 µs`、`n_crit=156.25`，校验 Foster 和法则并导出 §15.1 `quantum_epr.json`）；新增纯 Rust `rayon` **`crates/helm_core/src/q3d_pdn.rs`** 与 **`sipi/q3d_pdn.py`**（零 OpenMP、零 GPL `FastCap`/`FastHenry`），实现对称伽辽金 Wilton (1984) 3D 面板 BEM RLCG 与精确镜像地平面（相对纯 NumPy FP64 黄金参考误差 **`rel_P=1.84e-16`、`rel_C=1.00e-16`、`rel_L=9.63e-16`**、镜像地 **`1.01e-15`**，双耦合微带 `Z0=53.22 Ω`）、零原子加 2D P1 直流 IR-Drop（1D 均匀铜带解析误差 **`4.69e-15`**）以及宽带 VRM + 3 组去耦电容 + Q3D 电源地平面 PDN 签核，直出严格无源 2 端口 Shunt-Thru `.s2p`（**`max_sv=1.000000000000`**，零钳位）与 §15.1 `pdn_signoff.json`（`source="3d_q3d_pdn_ir_drop"`）。
- **3D `P2` 热-力结构 FEA、瞬态/辐射/CHT 传热与真空微放电 / 巴申电晕评估（`v3.1.0`）**：新增零原子加纯 Rust `rayon` 10 节点 `P2` 11 点 Keast 线性热-弹性刚度/热载荷组装与 Cauchy/von Mises 应力评估核（`crates/helm_core/src/thermo_elastic_p2.rs`、`multiphysics/thermo_elastic_p2.py`，零 OpenMP），相对纯 NumPy Voigt `B^T D B` FP64 黄金参考误差 **`7.83e-16`（`K`）/ `1.67e-15`（`f_th`）/ `1.92e-16`（`sigma`）/ `3.72e-16`（`vm`）**，通过精确 6 自由度增广刚体消除保证无约束自由热膨胀残余应力低至 **`2.18e-12 MPa`**（应变误差 `2.82e-12`），单轴约束 `96.525 MPa`（误差 **`2.65e-15`**）、静水压约束 `-301.641 MPa`（误差 **`0.00`**），并计算面积加权表面均方根变形 `surface_rms_um` 与 §15.1 `.rfpack.zip` `multiphysics_stress.json`；升级 `multiphysics/electro_thermal.py`，新增后向欧拉瞬态传热（相对解析指数冷却误差 **`2.29e-3`**）、阻尼 Newton–Raphson Stefan–Boltzmann 辐射传热（`1358.53 -> 401.18 °C`，`6` 步收敛）与共轭传热 CHT 回调（`cht_flux_hook`，降至 `147.30 °C`），并将 `ElectroThermalCoupler` 默认切换至真实 3D `P2` FEA（`use_3d_p2_fea=True`）；新增净室真空微放电与巴申气体电晕评估模块（`multiphysics/multipactor.py`）：内置 6 种宇航/射频金属 Vaughan (1989) SEY（含低 SEY 氮化钛 `titanium_nitride`）、3D `p=2` 峰值电场包络提取、Hatch–Williams/Woo `f*d` 微放电阈值及巴申气体击穿（空气 `pd_min = 0.5668 Torr·cm / V_min = 327.01 V` 及 `n2`/`sf6`），低于 `0 dB` 诚实报告 `HARD_VIOLATION`（零钳位），10 GHz WR-90 宇航滤波器端到端直出 SHA-256 校验的 `multiphysics_stress.json` 与 `multipactor_margin.json`。
- **`MaterialSpec` 色散材料库、Gold-Helmreich Gradient 粗糙度 SIBC 贯通与 6 链路全链非共轭伴随（`v3.0.0a1` / Cargo `3.0.0-alpha.1`）**：在 `fem/materials.py` 新增 64 层 Darlington/Brune 严格正实 **`GradientRoughnessConductor`** 导体粗糙度模型（$R_q \to 0$ 光滑 Leontovich 极限误差 `4.80e-9` / `7.16e-8`，10 GHz 铜表面电阻 `0.02609 -> 0.04166 -> 0.08306 Ω/sq`，严格无源因果 $\operatorname{Re}(Z_s)>0, \operatorname{Im}(Z_s)>0$）与 **`validate_material_passivity_causality`** 无源因果审查器（零钳位，诚实拦截有源/负损材料），并将 4 类因果色散模型（`Djordjevic-Sarkar`、`Debye`、`Lorentz`、`Drude`）及 `Gradient`/`Huray`/`Leontovich` SIBC 直接接入 `MaterialSpec`/`BoundarySpec` 半仿射 3D 组装（4 类色散 3D `p=2` 波导扫频严格无源 `sigma_max <= 0.980034 <= 1.0`，Gradient 粗糙度 3D 导体插损随 `0 / 0.5 / 1.5 µm` 单调递增 `0.00174 -> 0.00278 -> 0.00553 dB`）；新增 **`solver/full_chain_adjoint.py`** 补齐全部 6 条非共轭转置伴随链路（严格 $A^T$ 绝不用 $A^H$、零 `.vdot(`、零有限差分雅可比），对照中心有限差分误差全部达到 `1.98e-11`–`9.14e-8`（`<< 1e-5`）：① 端口激励与观测导数 `dB`/`dC`/`dD`（`9.44e-10`，遗漏端口导数对照误差 `5.53e-2`）；② 曲面 10 节点 `P2` 铁氧体（`6.87e-9`）与 `p=3` 非对称静凝聚（互易几何 `8.82e-10`，Polder 铁氧体 `6.46e-9` vs 错误互易捷径 `3.91e-1`）；③ 前向解析切线 Gradient/Huray SIBC 伴随（`1.16e-8`–`9.14e-8`）；④ 7 点 Dunavant 惠更斯远场方向性伴随（线性算子 `7.31e-15`，`dU`/`dD`/`dD_dBi` 误差 `2.04e-9`–`3.94e-9`）；⑤ 稳态耦合电-热热点伴随（`1.32e-10`–`4.12e-8`）；⑥ 单/多端口解析转换矩阵谐波平衡伴随（`dP_out = 2.54e-10`、`dHD3 = 1.98e-11`）。
- **3D `p=2` 驱动式 `floquet_port`、主从 Bloch 周期边界、扫描盲区、TFSF 散射 RCS 与 3D RWG 特征模分析（`v2.9.0`）**：新增 **`fem/floquet_port_3d.py`** 并升级 **`fem/floquet_dispersion_3d.py`**（100% 保留旧版 `scan_floquet_dispersion_3d` 向后兼容），落地无共轭 `p=2` 主从 Bloch 周期投影（斜入射下满足 $A_{\text{red}}(\mathbf{k}_t)^T = A_{\text{red}}(-\mathbf{k}_t)$）与 7 点 Dunavant `TE_{mn}/TM_{mn}` 驱动式 Floquet 端口：10 GHz 有耗介质板正入射（`0°`）、斜入射（`30°`）及双端口透射（`25°`）相对解析 Fresnel 闭式解误差 **`1.06e-4`–`6.22e-4`**（严格无源零钳位），有耗 `p=2` 复色散精确给出 `Q = 50.005`，接地 `eps_r = 10.2` 周期阵列准确检出 `TM_0` 扫描盲区角 **`33.162°`**（与解析表面波 Floquet 根 **`33.162°`** 一致，`beta_sw/k0=1.4516`，`|S00|_blind=0.9601 <= 1.0` vs 盲区外 `0.5151`，反射相位曲线摆动 `74.7°`）；实现精确背景相减离散 TFSF 平面波散射（空背景散射场泄漏 **`2.29e-13`**，7 点 Dunavant 惠更斯 PEC 方板 `-28.37 dBsm`、前向/后向对称差 `0.08%`、90° 掠射零点 `-290.5 dBsm`，PEC 立方体 `-36.33 dBsm`）；新增纯 Rust `rayon` **`crates/helm_core/src/rwg_cma.rs`** 与 **`radiation/rwg_cma.py`** 组装复对称 RWG EFIE `Z = R + j X`（相对纯 NumPy FP64 黄金参考误差 **`2.50e-16`**、对称误差 `0.0`、零 `.vdot(`），基于良态导纳算子 `Z^{-1} R` 求解特征模（免秩亏 `R` 截断，两遍 MGS2 `R`-正交误差 `2.70e-14`）并采用匈牙利二分匹配去跳支跟踪（`30×4 mm` 半波 PEC 条实测 `f0 = 4.4504 GHz`、**`MS_1(f0) = 0.999984 >= 0.98`**、`min_corr = 0.999928`；`30×26 mm` 近方板 `min_corr = 0.999967`、`R`-正交 `6.36e-15`）。
- **全 9 标量非互易/双各向异性纯 Rust 组装核、强制转置伴随守卫与真 3D 磁化 Polder 铁氧体环行器（`v2.8.0`）**：将 **`assembly_p2.rs`**（L1 常驻 `T_mass[9][400]`、`T_curl[9][196]`、`T_cross_ce[9][280]`）、**`curved_p2.rs`**（11 点 Keast 曲面二阶）与 **`nedelec_p3.rs`**（非对称 `6×6` 内部气泡静态凝聚 $A_{cc} = A_{ee} - A_{ei} A_{ii}^{-1} A_{ie}$ 且 $A_{ei} \ne A_{ie}^T$，含伴随气泡回代）三大纯 Rust `rayon` 组装核全面扩展至完整非对称 $3\times 3$ 复张量 $\bar{\bar{\varepsilon}}$、Polder 铁氧体 $\bar{\bar{\mu}}^{-1}$ 及手性 Pasteur / Tellegen $\bar{\bar{\xi}}, \bar{\bar{\zeta}}$，对照纯 NumPy FP64 黄金参考误差 **`3.83e-16`–`5.43e-16`**（`<= 1e-13`），同时保持原有 6 标量对称快速路径位兼容；加固 `solver/adjoint.py`（`compute_s_sensitivities` / `compute_s_sensitivities_audited`）无条件核查 $\|A - A^T\|_F / \|A\|_F > 10^{-12}$（不可被调用方 `is_complex_symmetric=True` 绕过），自动禁用互易捷径并显式求解非共轭转置伴随 $A^T Y = C$（严禁 `.vdot(` 与 $A^H$）；新增真 3D 全波 `p=2` 磁化 Polder 铁氧体 Y 结环行器基准（`fem/devices/ferrite_circulator.py`，保留旧版 `build_ferrite_circulator_3port` 向后兼容）：10 GHz 商用 X 波段 Al-YIG（`G-1210`，`270` 四面体 / `1,334` 自由度，`rel_asym = 0.1091`）实测正向传输 **`S21 = S32 = S13 = -0.07 dB`**、反向隔离 **`S12 = S23 = S31 = -26.01 dB`**、回波损耗 `S11 = -25.99 dB`、严格无源 **`sigma_max = 0.997065 <= 1.0`**（零钳位）、精确 `C_3` 对称误差 **`6.09e-15`**、偏置反转 `-H0` 转置误差 **`9.95e-15`**，且非互易转置伴随对照中心有限差分误差 **`8.17e-10`（`H0`）/ `1.29e-9`（`kappa`）/ `5.72e-10`（`eps_r`）**（对比错误互易捷径误差高达 `1.15` / `1.55` / `0.95`）。
- **净室黎曼度量各向异性 3D 重剖、Barrier/Winslow 曲边 P2 贴体与共形混合 $H(\text{curl})$ 单元族（`v2.6.0`）**：新增 100% Apache-2.0 纯 Rust `rayon` **`aniso_remesh_3d.rs`**（零 LGPL `MMG3D`/GPL `Gmsh`/`CGAL` 拷码；3×3 SPD 度量校验、对数-欧氏插值、防抵消 `L_M(e)` 误差 **`2.84e-16`**，分裂/塌缩/2-3 翻转/松弛循环使 20:1 边界层 `L_M_max` 由 `7.76` 收敛至 `3.63`、`L_M_mean` 由 `2.77` 收敛至 `1.03` 且 `n_inverted=0, n_hanging_nodes=0`）；新增 **`curved_snap.rs`**（圆柱/球面/环面端点匹配 P2 边中点投影 + Winslow 扩散 + Garanzha-Kaporin Log-Barrier 解缠 + 安全回退，确保全部 11 个 Keast 积分点 $\det(J) > 0$ 且误差 **`3.08e-15`**，强行缠结的 P2 网格由 `3` 反转解缠至 `0` 反转，曲边同轴直通 `curved_p2.rs` 10 GHz 求解达到严格无源 **`sigma_max=0.999698`**、`|S11|=-62.7 dB`、互易 `8.08e-16`）；新增 **`mixed_hcurl.rs`**（Tet + Hex + Prism + Pyramid 四类一阶共形 $H(\text{curl})$ 单元组装相对纯 NumPy FP64 高斯积分黄金参考误差 **`4.65e-16`–`2.38e-15`**、位精确复对称 `0.0`、零 `.vdot(`；在 `17 µm` 薄铜微带强制对比基准中相对同网格纯 Tet 削减 **`-46.4%`** 自由度（`120` vs `224`）、降低最大纵横比 **`145.32 -> 117.65`**、改善条件数 **`2.72×`**（`3.41e4` vs `9.25e4`），零反转零悬空节点且严格无源 `sigma_max=0.999639`、互易 `4.16e-17`）。
- **净室 3D `tet_wild_3d.rs`（GWN + 浮点包络四面体化）与层次化 GDSII / OASIS / 完整 KiCad S-expr AST（`v2.4.0`）**：新增 100% Apache-2.0 净室纯 Rust `rayon` 稳健 3D 四面体网格生成器 `tet_wild_3d.rs`（零 MPL/GPL 拷码），集成 Van Oosterom-Strackee 解析立体角广义缠绕数 GWN（对照 FP64 黄金参考误差 `<= 5.33e-15`）、纯 Rust AABB BVH 精确最近点查询、Bey Red-Green 协调细化、多材料布尔分类（`union_priority`/`difference`/`intersection`）及带 `det(J) > 0` / 最小二面角 / 边界自接触 T-junction 硬守卫的包络贴合——在水密盒（`192` 四面体，`sigma_max=1.000000`）、缺面裂口+自交非水密表面（`1,534` 四面体，`sigma_max=1.000000`）与多材料盒+嵌入式介质圆柱布尔域（`1,920` 四面体，`sigma_max=0.997701`，互易 `2.07e-14`）三类基准上全部实现 `n_inverted=0, n_hanging_nodes=0` 并直通无源 3D `p=2` 求解；全面升级纯 stdlib `io/layout_importers.py`，支持层次化 GDSII（`SREF` 镜像/缩放/旋转、`AREF` 二维阵列、`PATH` 转闭合 `TracePoly` + 循环引用/炸弹守卫）、SEMI P39 OASIS 二进制子集（`%SEMI-OASIS` + LEB128）及带深度守卫的完整 KiCad `.kicad_pcb` S-expr AST（`segment`、三点圆弧 `arc`/`gr_arc`、`zone` `filled_polygon`、SMD/THT `pad` 与通孔/盲孔/埋孔 `via`），全部支持直通 `spade` CDT 与 `tet_wild_3d`（`build_layout_3d_system(..., mesher=...)`）。
- **净室格式无关稀疏张量 IR、Mosaic 代价模型绑定器、统一 6 路扫频中心、`pardiso_64` + OOC 与 `.rfpack.zip v3`（`v2.2.0`）**：新增借鉴 TACO 思想的纯 Rust `rayon` 格式无关稀疏张量 IR（`sparse_tensor_ir.rs`，无损支持 `CSR`/`BCSR`/`SELL-C-σ` 自动切换，不规则 `p=2` FEM 上 `SELL-C-σ` 零填充仅 `6.98%`，三格式 SpMV/SpMM/严格非共轭双线性缩并 $u^T A v$ 相对 SciPy FP64 黄金参考误差 `<= 5.62e-16`）；新增屋顶线代价模型算子绑定器 `hardware/mosaic_binder.py`（声明式 `KernelCandidate` 注册表，拦截全部 21 项数值红牌，超 `2.14e9 nnz` 自动切 `i64`、内存吃紧自动切 OOC）；在 `sweep_engine.py` 建立统一 6 路扫频调度中心（`direct_anchor`/`febi`/`oras_ddm`/`ams`/`p3_static_cond`/`ephi_low_freq`）并将 `mesh_solver_3d.sweep_febi` 直接委托接入；升级 `mkl_bridge.rs` 支持 64 位 `pardiso_64`（`i64`）+ 核外 OOC（`iparm[59]=0/1/2`，可控隔离临时目录，实测 IC/OOC 与严格非共轭转置 $A^T$ 误差 `<= 5.70e-16`，缺 MKL 无痛回退纯 Rust `faer` 误差 `<= 4.09e-16`）；并完整注册 `.rfpack.zip v3` §15.1 全部 10 项可选载荷键与未知键透传（保持 `manifest.schema_version="1.0"`）。
- **`v2.0` 候选版总收敛封板（`v2.0.0-rc.1` / Python `2.0.0rc1`）**：将 W1–W5 全系列求解、多物理场、全矢量 FE-BI、高阶 `p=3`/`hp`、场-路解析 HB 与 SI/PI 宏模型能力统一收敛至 Python PEP 440（`2.0.0rc1`）↔ Cargo SemVer（`2.0.0-rc.1`）版本锁，在 `self-test --json` 中通过 PEP 440 归一化自动核验双端版本一致性，刷新全部 8 张零外链双语双主题生态/架构 SVG（4 张生态图与家族公开仓逐字节一致，且 8 张均收录入 sdist），持续保持 `AccuracyCertificate`（`schema_version: "3.0"`）与 `.rfpack.zip v2`（`schema_version: "1.0"`）向后兼容，并同步完善 Agent 工具包（`AGENTS.md`、逐字节双镜像 `SKILL.md`、`llms.txt`）。
- **Rust `p=3` 静态凝聚、共形 `hp`、2D `p=3` 波端口、解析转换矩阵 HB、哈密顿 Foster RLGC 与诚实 FP64 笼中可学习预条件试验（`v1.8.0`）**：将 44 自由度分层 `p=3` 四面体组装与逐单元 `6×6` 内部气泡静凝聚下沉至无 GIL Rust `rayon`（`nedelec_p3.rs`，提速 **`11.6×`**、相对 FP64 黄金参考误差 **`6.61e-16`**、复对称 `1.53e-18`），同步扩展共形 `hp`（`p=1/2/3`，零悬空节点、削减 `-60.6%` DOFs）与 2D `p=3` 矢量波端口（4 三角 WR-90 `TE10` 精度较 `p=2` 提升 **`27.6×`**）；在 `circuit_cosim.py` 落地联立 3D 内部端口的多端口解析转换矩阵谐波平衡 `MultiPortHarmonicBalanceSolver`（淘汰稠密有限差分雅可比，解析雅可比误差 `1.13e-10`，`7` 步二次收敛至 `2.82e-16`）；在 `macromodel_tdr.py` 落地带内 Gramian 加权 Grivet-Talocia 哈密顿特征值微扰无源化（清除全部纯虚轴特征值，带内失真较全局缩放降低 **`9.67×`**，严守互易性）与纯二端 Foster RLGC SPICE `.subckt` 综合（MNA 频响误差 `1.61e-10`，**严格仅限 opt-in `.subckt` 导出，绝不篡改 `.sNp`**）；并新增纯 NumPy 试验性 FP64 笼中可学习热启/预条件器与 SPD 各向异性网格度量接口（默认禁用 `DEFAULT_LEARNED_PRECOND_ENABLED=False`，强制外层 `<= 1e-11` FP64 残差与黑名单 #7 防线，完整诚实红牌基准见 [docs/LEARNED_PRECOND_BENCHMARK.md](docs/LEARNED_PRECOND_BENCHMARK.md)）。
- **全矢量 RWG FE-BI ACA/$\mathcal{H}^2$、GPU 生产闭环、可微 SDF/CSG 与 `±15 µm` 刻蚀鲁棒拓扑优化（`v1.5.0`）**：将 `febi_aca.py` 与新增 Rust `febi_aca.rs` 升级为含 Wilton (1984)/Duffy 奇异积分与 `rayon` 八叉树 ACA/$\mathcal{H}^2$ 压缩的全矢量切向 RWG/Nédélec EFIE/CFIE（对照 FP64 黄金参考误差 `8.82e-16` / `3.18e-16`，复对称性 `<= 4.53e-16`），以 `bc_kind="febi"` 耦合进 3D `p=2` FEM，使 10 GHz RO4350B 贴片天线空气盒四面体砍掉 **`63.4%`**、总自由度降低 **`56.9%`**（`60,706 -> 26,174`，ACA 压缩 `2.38×`，`f0=9.400 GHz`、`min|S11|=-22.80 dB`、`max|S11|=0.8827 <= 1.0`、7 点 Dunavant 远场 `D0=6.36 dBi @ 0°`）；补齐 GPU 生产闭环——`cuDSS 1.0` 真实参数透传（`ozaki2_fp64_emulation`、`hybrid_memory_mode`、`matching_algorithm`、黑名单 #3 拦截）与 `CuDSSSymbolicPool`、`ROCm` 缓存 GPU CSR 拓扑与因子复用、NVIDIA Warp `p=2` Kirby-Logg `STRICT` SoA GPU 核 + CUDA Graph（透明 CPU 回退精度 `1.82e-15`）；新增 `fem/sdf_csg.py`（7 类可微隐式 3D 射频几何原语与平滑 CSG/倒圆/倒角，解析 `param_deriv` 误差 `5.66e-13`，`mesh_sdf_csg_domain` 生成 `3,965` 四面体且 `n_inverted=0`）；并在 `diff_pixel_schur.py` 新增 `±15 µm` 三场侵蚀-膨胀极小极大拓扑优化与 CBF MFS/DRC 硬约束（非共轭伴随误差 `9.61e-7`，`-15 / 0 / +15 µm` 三工艺角同时满足严格无源 `max_sv=0.9956`、`min|S21|=-0.07 dB`、`max|S11|=-28.21 dB`、`DRC=True`）。
- **稀疏 CORK/FEAST（10 万+ DOF）、真 `p=2` 分层 AMS/AMG、二阶 Robin ORAS+GenEO（32.4 万 DOF）与 `iSAM2` 局域重分析（`v1.4.0`）**：彻底淘汰稠密 `nonlinear_eigen.py`，落地紧致稀疏隐式 Krylov-CORK 与围道积分 FEAST（`100,000` DOF 有耗色散腔仅 `0.497 s` / `0.452 s`，$f_0$/$Q_u$ 误差 `< 1e-6`）；将 `ams_precond.py` 升级为真 `p=2` 分层 Hiptmair-Xu AMS + 纯代数聚合 AMG V-cycle + Rust 对称 Gauss-Seidel 平滑核并接入 `block_gcro_dr_solve`（`preconditioner="ams_p2"`，`24` 步收敛 `res=8.55e-10` vs Jacobi `96` 步不收敛，严守外层 FP64 与 `m<=40, k<=16`）；将 `ddm_3d.py` + `oras_ddm.rs` 升级为无 GIL `rayon` 并行真重叠双通道二阶 Robin ORAS-DDM + GenEO 粗空间（16 子域迭代由 `17` 降至 `10`；31 GB 本机内存分阶实测冲破 **`324,800` DOFs，总耗时 `9.15 s`、峰值 RSS `3.56 GB`**，`res=5.10e-8`）；并新增严守黑名单 #16 的确定性 `rf_mesher.rs` GSM 砖缓存、`iSAM2` 脏子树消元树重分析（`EliminationTreeSchur3D` 单子域更新提速 **`24.3×`**、误差 `4.66e-15`；`LocalPatchSchur3D.eval_mask_incremental` `<= 1e-12`）、磁盘持久化 `RadixOperatorTree`、`faer`/`MKL` 缓存 `HarmonicALEMorpher` 与迭代式 `ParametricMorphSession`（`3` 次 vs `9` 次 LU 分解）。
- **纯 Rust 曲面 `p=2` 四面体、任意 `tagged_mesh` 低频 `E-phi` + AL-Schur、双向电-热-ALE 与常驻 `PDSessionPool`（`v1.3.0`）**：将 11 点 Keast 10 节点曲面 `p=2` 体/7 点曲面表面质量矩阵卸载至 `rayon` 并行 Rust（`curved_p2.rs`，提速 **21.3×**、误差 `4.70e-16`，按需 `curved_geometry=True` 接入 `mesh_solver_3d.py`，使 8 边形圆柱腔 `TM010` 频率误差由 `6.236%` 骤降至 `0.0402%`，几何精度提升 **155.0×**）；将 `p=1`/`p=2` `E-phi` 散度矩阵卸载至 Rust（`ephi_asm.rs`，`<= 1e-12`），扩展至任意多材料多端口 `tagged_mesh` 并引入 Benzi-Olshanskii 增广拉格朗日块 Schur 预条件，在 **`1 Hz`–`1 GHz`** 九个量级内仅 `4–10` 次 GMRES 迭代即收敛（残差 `<= 2.9e-13`，双线性端口反应矩阵误差 `<= 6.84e-15`）；新增 Rust Robin 对流边界核（`thermal_cpu.rs`）与双向 3D 电-热-ALE 不动点温漂与冷态预畸变（`100 W` WR-90 腔 `2` 轮收敛，`dT=+8.94 °C`，`df0=+0.394 MHz`，`.rfpack.zip` `thermal_drift.json`）；并将 `PDSessionPool` 升级为零泄漏常驻 `spawn` 进程池（热复用提速 **297.6×**，`280.8 ms -> 0.94 ms`）。
- **纯 Rust `spade` 2D CDT + Ruppert + Dompierre、任意多边形/圆柱过孔 Layout IR、Rust 卸载核与 `.rfpack.zip v2`（`v1.2.0`）**：引入零 GPL 的 `spade = "2.15"`（`MIT OR Apache-2.0`，Shewchuk 精确谓词）2D 约束 Delaunay 三角剖分 + Ruppert 质量加密并与 Dompierre 3D 挤出融通（`triangulate_pslg_2d_rs`、`extrude_pslg_dompierre_3d_rs`），原生支持 45° 斜切多边形走线 `TracePoly`、圆形反焊盘 `CircularAntipad` 与真实 16 边形圆柱 `ViaCyl`（零 Gmsh，`n_inverted=0`、`n_hanging=0`、`min_2d_angle=20.31°`，同步升级 GDSII/KiCad 斜向走线导入）；新增 `surface_asm.rs` 三项 `rayon` 并行 Rust 卸载核——2D 波端口模态右端项（**57.2×**，`2.81e-16`）、7 点 Dunavant 惠更斯电流提取（**168.2×**，`1.77e-15`）与 4 点 Keast EPR 能量参与比（**3,103.5×**，`3.04e-16`）；扩展 `.rfpack.zip v2` 可选载荷键（`farfield`、`budget_context`、`thermal_drift`、`calibration_profile`、`causal_receipt`，保持 `schema_version: "1.0"` 向后兼容）。
- **Kirby-Logg 参考张量 `p=2` 收缩与融合 Rust 核（`assembly_p2.rs`、`surface_asm.rs`、`simd_kernels.rs`）**：L1 常驻参考张量（`T_mass` `6×210`、`T_curl` `6×105`）、栈数组零堆分配与运行期 AVX-512/AVX2+FMA/NEON 跨单元 SIMD 打包，在 `1,728` 四面体 / `12,304` DOFs 上实测相对 Python 36 点 Duffy 黄金参考提速 **59.2×**（`18.29 ms` MT vs `1082.19 ms`，误差 `<= 1e-13`）；同步落地解析 6 标量 3D `p=2` 形状导数、Rust 3D 表面质量矩阵与单遍融合 SymCSR 双门控核。
- **自主净室射频网格器（`rf_mesher.rs`）与 3D 微带贴片天线验真**：零 GPL 纯 Rust 网格覆盖 4 类典型射频结构——镜面对称波导/膜片腔、`17–35 µm` 薄铜多层微带/SISL + 真实 `ViaCyl` 金属过孔壁（Dompierre 三棱柱拆 3 四面体，`tag=15`）、CFD 蝶形 O-Grid 同轴/过孔（`max|S11|=-65.56 dB`, `min|S21|=1.000000`）与 10 GHz 3D 矩形微带贴片天线（`min|S11|=-28.14 dB`、`f0` 与 Balanis 偏差 `4–5%` 且网格加密单调收敛、`max|S11|<=0.917` 严格无源零钳位、7 点 Dunavant 惠更斯远场 `D0=7.16–7.90 dBi @ 0°` + 4×4 相控阵波束扫描）。任意复杂 3D STEP CAD 装配仍通过外部 Gmsh v4.1 `.msh` 接口接入。
- **调和 PDE ALE 伴随、ACA FE-BI、Ozaki-II 路由与新 CLI**：反体积刚化 `L_harm u = 0` 形变由 Rust ALE-CBF（`min_det >= 0.25`）与铁律 8 守护，跨几何步复用不变稀疏模式符号 LU（`symbolic_reuses > 0`），精确非共轭双线性 `p=2` 形状伴随误差达 `1.57e-8`；空间八叉树 + ACA 分块低秩 FE-BI 内存压缩 `2.33×–2.57×`（相对误差 `~2.5e-7`）；新增 `ozaki2_fp64_emulation` RTX/Blackwell 精确 CRT FP64 路由与显式红牌守卫、CLI `mesh-gen` / `solve-geom` 及 `.rfpack.zip` `C-110-1`（可选 `mesh_quality.json` 与 `geometry_spec.json`，`schema_version: "1.0"`）。
- **家族中性交换契约（`v1.0`）、外部网格/角点/去嵌 CLI 与可选 MCP**：新增 `solve-mesh`（外部标签化 Gmsh v4.1 `.msh` + `ports.json`）、`corners`（高斯角点与 `corner_manifest.json`）、`deembed`（逐端口相位去嵌 `S' = D S D`，零静默无源强制）、`solver/contract_mask.py`（`contract_mask.json`、频移不变 FSI 早杀与 `solver_hints.json` 建议锚点/插件）、`io/rfpack.py`（`gradients.json`、ParaView `.vtk` 与带 SHA-256/防穿越校验的 `.rfpack.zip`）、`report_html.py` 参数灵敏度排序 SVG、惰性零 LLM `mcp_server.py`（5 项工具 + `rfauto-helm mcp`）、`examples/public_arena_60s.py` 及四平台（含 Linux `manylinux_2_28`）GitHub Release 工作流（永不发 PyPI）。
- **v3.0.1 家族 SPI 对齐、协作取消/进度回调与真实 3D 几何伴随**：在 `run_frequency_sweep` 贯通 `cancel_token`（`SweepCancelledError`）与 `progress_cb`；新增 `geometric_adjoint.py`（严格非共轭双线性、零 `.vdot(`），支持 `wr90_3d_fem`/`parallel_plate_3d` 精确 Laurent z-缩放 `dS/d(length_m)` 与解析 `dS/d(eps_r)`（对照中心有限差分相对误差 `10^-8`–`10^-10`）、`cavity_2p5d` `dS/d(iris_eps)`/`dS/d(a_m)` 及通用 `exact_operator_adjoint`；未实现算例诚实标注（不以 `dS/df` 冒充参数伴随）；修复极小 `n < k` 矩阵 `PradoveraMRI` 回退 QR；补全 201 行标准 Apache-2.0 `LICENSE` 与 PEP 639 元数据。
- **v3.0.0 精度加固、协调 3D AMR、签核与集成契约**：落地 17 项精度缺陷修复（Petrov-Galerkin 对偶残差界、3D 预解极点扫描、Kurokawa 实/复阻抗重归一、常右端复对称 Affine-POD 波端口、EIM-CFS-PML、`DjordjevicSarkarMaterial`/`MultiPoleDebyeMaterial`/`CausalHurayConductor`、简并 `TE10/TE01` 追踪、`complex64` IR 自动升阶），净室 Bey (1995) 协调 3D Red-Green AMR（`amr_nvb.rs`）与 HFSS 风格 `MaxDeltaS` 闭环，7 点融合 Rust 2D 端口组装（`surface_asm.rs`），`mkl_local_threads` 线程治理，TRL/开短路/混合模/Kramers-Kronig 签核（`rf_signoff.py`），以及冻结 `AccuracyCertificate`（`schema_version: "3.0"`）与 CLI `audit-snp` / `benchmark --manifest`。
- **通用标签化 3D FEM 与任意截面 2D 波端口**（`mesh_solver_3d.py`、`waveport_2d_fem.py`）：纯 Rust Gmsh v4.1 标签网格读取（`$PhysicalNames`、`$Entities`、自动正雅可比翻转）、对角复各向异性与 UPML Rust `p=2` 组装（`assembly_p2.rs`）、Silver-Müller `abc`、无源 Leontovich `sibc`、集总端口，以及与 3D 迹空间精确匹配的 `p=2` 2D `H(curl) × H^1` 波端口（稀疏 bordered rank-1 模态耦合，零稠密填充，无损 SISL 严格幺正 `1.000000`，含精确同质/3 点准 TEM 色散）。
- **求解器侧误差估计、外部 AMR 协议与 3D 区域分解**：Rust `rayon` 并行 `H(curl)` 跳跃误差估计（`error_est.rs`）与波长分辨率守卫、中性 `.pos` 背景尺寸场导出（`amr_protocol.py`）、代数子域 Schur 分解 `SubdomainSchur3D`（`ddm_3d.py`）与 3D 像素化局部补丁 Schur 重构 `LocalPatchSchur3D`（`pixel_schur_3d.py`）。
- **跨硬件自动路由**：`rfauto-helm info --json` 自动探测 CPU 厂商/核数/指令集（`AVX-512`/`AVX2+FMA`/`NEON`/标量）、NVIDIA CUDA、AMD ROCm、Intel MKL 与纯 Rust MIT `faer` 稀疏 LU 符号复用池，零 `target-cpu=native` 绑定。
- **5 类通用物理算子**（`rfauto_helm.fem.operators`）：因果色散 `DjordjevicSarkar`/`Debye`/`Lorentz`/`Drude`（含解析一/二阶频导）、含 Hammerstad 粗糙度的 `LeontovichSIBC`、多模 2D 波端口去嵌与集总端口/RLC 负载、`FloquetPeriodicOperator`（斜入射自动切非互易伴随）及 `NTFF` 远场 / 复本征模 `Q_u` / 损耗密度。
- **6 类射频基准器件**（`rfauto_helm.fem.devices`）：3D WR-90 腔（`p=1/p=2`）、梳状谐振腔滤波器（SIBC）、微带阶梯阻抗滤波器（Djordjevic-Sarkar）、4 端口差分封装过孔（混合模 `Sdd`/`Scd`）、3 端口磁化铁氧体环行器（无源非互易）与周期性 FSS 贴片阵列。
- **3D 高阶单元、变形与无矩阵**：20 自由度分层 `p=2` Nédélec 四面体（精确 36 点 `4×3×3` Duffy-Gauss-Legendre 积分 + Rust 零原子加组装）、`ALE-CBF` 雅可比防翻转网格变形（严守铁律 8 规范拉回不变性 + 分段仿射几何会话）与无矩阵 2.5D PML / 3D Helmholtz 算子。
- **底层与系统级加速**：运行期 SIMD 融合 CGS2、SymCSR 上三角 SpMM、无 GIL Rust `batch_roussopoulos_r2_qr_complex128`、动态 `libloading` `RustMklSymbolicPool`、Hermite 1/2 阶导数快照、MLA 潜基、`RadixOperatorTree`、谐振汇点 POD、零额外求解宽带梯度 + 自适应强迫容差 `L-BFGS-B` 桥、`GSMCascadeNetwork`（Redheffer 星积 + 瓦片实例化）、`PartitionedChainSolver`（稀疏 Schur）与 `PDSessionPool`（零拷贝 `SharedMemory`）。

## 快速开始

```bash
# 0. 从 GitHub Release 预编译 wheel 或源码安装（永不发布至 PyPI）
# pip install https://github.com/geer1895/rfauto-helm/releases/download/v4.0.0rc1/rfauto_helm-4.0.0rc1-cp311-abi3-win_amd64.whl
# 或本地编译 Rust 核心扩展（可移植 CPU 栈，零 OpenMP）
maturin develop --release

# 1. 探测硬件/后端并运行内置自检
rfauto-helm info --json
rfauto-helm self-test --json

# 2. 生成净室 3D 射频网格，或端到端求解 10 GHz 3D 微带贴片天线（含远场与伴随梯度）
rfauto-helm mesh-gen --archetype coax_ogrid --out coax.msh --quality-out qa.json --json
rfauto-helm solve-geom --archetype patch_antenna --n-freqs 21 --out patch.s1p --farfield ff.json --adjoint --gradients-out g.json --rfpack patch.rfpack.zip --json

# 3. 执行 101 频点高 Q 扫频并导出 .s2p、伴随梯度、rfpack 与 HTML 报告
rfauto-helm benchmark --case cavity_2p5d --n-freqs 101 --out out.s2p --report report.html --adjoint --gradients-out gradients.json --rfpack bundle.rfpack.zip --json

# 4. 求解外部 Gmsh v4.1 网格、生成角点扫描或逐端口相位去嵌
rfauto-helm solve-mesh model.msh --ports ports.json --f-start 8.2e9 --f-stop 12.4e9 --n-freqs 21 --out mesh.s2p --json
rfauto-helm corners --case wr90_3d_fem --n-corners 5 --sigma-frac 0.02 --out-dir corners_out --json
rfauto-helm deembed out.s2p --delay-ps 12.5 --out out_deembed.s2p --json

# 5. 运行 60 秒公开擂台基准或进程外基准沙盒
python examples/public_arena_60s.py
python examples/oop_benchmark_runner.py --case cavity_2p5d --n-freqs 101

# 可选：从 GitHub 安装物理裁判 rfauto-contract（未发布至 PyPI）
# pip install "rfauto-contract @ git+https://github.com/geer1895/rfauto-contract.git@v3.0.0rc1"
```

## 文档索引
- [核心架构与技术细节概览](docs/TECHNICAL_OVERVIEW_zh.md)（[English](docs/TECHNICAL_OVERVIEW.md)）
- [架构总览](docs/ARCHITECTURE.md)
- [数学规范](docs/MATHEMATICAL_SPEC.md)
- [物理保真度与已知局限](docs/FIDELITY.md) · [笼中可学习预条件诚实基准](docs/LEARNED_PRECOND_BENCHMARK.md)
- [进程外基准沙盒规范](docs/BENCHMARKS_HARNESS_SPEC.md)
- [更新日志](CHANGELOG.md) · [参与贡献](CONTRIBUTING.md) · [安全策略](SECURITY.md) · [第三方许可证](THIRD_PARTY_LICENSES.md)

## 更新日志

更新日志：本次更新了 Q6 候选版收敛守护单测 `tests/test_v400rc1_w22_convergence.py` 与全部 8 张刷新后的 18M 双语双主题零外链 SVG 资产（4 张生态图 `rfauto-ecosystem{,-zh}-{light,dark}.svg` 逐字节对齐家族公开仓权威 SHA-256，4 张架构图 `helm-architecture{,-zh}-{light,dark}.svg` 同步呈现全栈算力）；优化了 `tests/test_v390_w21_hygiene_and_perf_guard.py` 经 `_normalize_version_pep440` 兼容预发布版归约并完整保留 `docs/FIDELITY.md` 13 族双账本与 Q5 零泄漏基准；以及对于 Python PEP 440（`4.0.0rc1`）↔ Cargo SemVer（`4.0.0-rc.1`）版本锁、`rfauto-contract@v3.0.0rc1` 引用以及全套中英文技术文档、`AGENTS.md`、`llms.txt` 与逐字节双镜像 `SKILL.md` 实现了更改（保持零 PyPI、`.github/workflows/ci.yml` `@v0.6.0` 锁定与 `AccuracyCertificate 3.0` / `.rfpack.zip v3 1.0` 兼容）。目前版本 v4.0.0rc1。
