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
  <img alt="Version: 2.17.0" src="https://img.shields.io/badge/Version-2.17.0-EA580C?style=flat-square" />
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-EA580C?style=flat-square" />
  <img alt="Python + Rust" src="https://img.shields.io/badge/Python%20%2B%20Rust-PyO3%20%2F%20rayon%20%2F%20faer-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-Compute%20Plane-EA580C?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-EA580C?style=flat-square" />
</p>

<p align="center">
  <strong>技术白皮书：</strong> <a href="docs/TECHNICAL_OVERVIEW_zh.md">论文式图文技术白皮书（架构 · 实测 · 成功与证伪复盘）</a> · <a href="docs/TECHNICAL_OVERVIEW.md">Technical Monograph (EN)</a> · <a href="AGENTS.md">AGENTS.md</a>
</p>

## 30 秒看懂：它是干什么的？

可以把 **`rfauto-helm`** 理解成**算得准、计时准、无商业许可证墙的开源频域电磁求解器**（Python + 可移植 Rust `PyO3`/`rayon`/`faer`，Apache-2.0，零 OpenMP）。它同时覆盖高频电磁全波扫频、多器件非线性谐波平衡和加工前 CAD/CAM 等价校验。

- 支持宽带高 Q 扫频、**精确 Woodbury Anchor-Schur FE-BI 开放辐射贴片**（`60,422` DOFs 仅 `4.09 s/频点`，`max_rel_res = 2.08e-13`）、**3D 任意 N 端口版图**（`wilkinson`、`branchline`、`patch`、集总 `R`/`L`/`C` 贴片与过孔背钻）、**2.5D 板级 FEM**（自动 `c32`→`c64` GMRES-IR）以及**多器件 OSDI v0.3/v0.4 谐波平衡与 Platzker NDF 稳定性导出**。
- 所有核心路径均经外部独立求解器（`openEMS`、`ngspice-46`、HFSS、COMSOL、NGSolve）进程外盲测核验，默认导出原始无篡改 `.s<N>p`、`37 × 72` 全球面远场 JSON、真实端到端墙钟计时（`t_total_e2e_s`）与位级 `--deterministic` 结果。

> **无需安装全家桶。** 本仓库属于 **RFAuto** 开源生态，**100% 独立可用**：纯数学物理引擎，零 `rfauto` 依赖、零大模型依赖、零 GPL/AGPL 传染。

### 本仓库在 RFAuto 家族中的位置

| 仓库 / 包名 | 架构分层 | 一句话说清做什么 | 能否独立安装 |
| :--- | :--- | :--- | :--- |
| `rfauto` | 编排与智能体层 | 统筹 AI Agent、优化闭环与仿真器调度 | 可选宿主 |
| `rfauto-kb`（`design-kb`） | 记忆与先验层 | 本地离线沉淀历史电路资产与热启动先验 | 可以（`MCP / JSON`） |
| `rfauto-contract`（`rf-contract`） | 法典与验收层 | 算物理极限、做 `.sNp` 体检、验 YAML 契约 | 可以（零求解器、零大模型） |
| **`rfauto-helm`** | **物理算力层** | **本仓库** — 开源频域麦克斯韦/亥姆霍兹电磁加速引擎 | **可以（零大模型、零 GPL）** |

> **用 AI Coding Agent 操作本仓库？** 请先让 Agent 阅读仓库根目录的 [AGENTS.md](AGENTS.md)、[skills/rfauto-helm/SKILL.md](skills/rfauto-helm/SKILL.md)、[llms.txt](llms.txt)，或运行 `rfauto-helm schema --target all` 与参考 `examples/specs/` 最小可运行模板，以获取精确 `--spec` Schema、退出码和安全红线。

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
- **可移植纯 Rust 核心（33 个 `.rs` 文件、77 项活跃 PyO3 导出：70 个函数 + 7 个类，零 OpenMP）**：
  - **3D FEM 与曲面几何**：Hilbert 重排、Kirby-Logg L1 参考张量 3D `p=2` 组装（6 标量对称与 9 标量非互易/双各向异性）、正权重 24 点 6 阶曲面 `p=2` 四面体与 12 点 Dunavant 6 阶曲面质量。
  - **网格与 CAD/CAM 清洗**：自主 `spade` + `i_overlay` 整数版图布尔清洗与 CAD-vs-CAM 精确多边形 XOR/边界 Hausdorff/多层镀通孔直流连通性 LVS（`layout_boolean.rs`）、并行 3D Delaunay/CDT-3D（`delaunay_3d.rs`）、Voronoi LFS 与 Dompierre 射频网格器。
  - **板级 2.5D 与 FE-BI**：共形三棱柱 FEM（逐端口 Kurokawa `Z0` 重整化 2D QTEM 端口、跨走线全宽 P2 竖直电流片、厚空气层 `p_z=2`、`max_tris` 上限保护）、双面 GSTC 薄铜、Ruiz `c32`/`c64` GMRES-IR、Woodbury/Schur 热盒，以及融合 `(L, K)` 组装与跨频 Wilton/Gram/八叉树复用的全矢量 RWG FE-BI ACA/$\mathcal{H}^2$（`febi_aca.rs`）。
  - **非线性 HB 与求解器路由**：多端口单/双音分块谐波平衡与净室 OSDI v0.3/v0.4 动态加载（`osdi_ffi.rs`）及史密斯圆图 Load-Pull（`hb_kernel.rs`）、有界 LRU `faer` 符号池（`sparse_lu_faer.rs`）、树-余树/离散上同调 `beta_1` 割集核（`ephi_asm.rs`）、PEC/PMC 奇偶模折叠与运行期自动路由（`cuDSS` → `MKL PARDISO` `i64`/OOC/`iparm[35]` → 纯 Rust `faer` → `SciPy`）。
- **延伸阅读**：查看图文版 [核心架构与技术细节概览](docs/TECHNICAL_OVERVIEW_zh.md)（完整推导见 [MATHEMATICAL_SPEC.md](docs/MATHEMATICAL_SPEC.md) 与 [FIDELITY.md](docs/FIDELITY.md)）。

---

## v2.4.0 外部独立盲测汇总（零拟合、进程外）

| 盲测算例 | `rfauto-helm`（`2.4.0`） | 外部独立参考 | 关键偏差与无源核验 |
| :--- | :--- | :--- | :--- |
| 10 GHz 3D 贴片（`FE-BI`，`60,422` DOFs，`2,886` RWG） | `f0 = 9.2728 GHz`，`D = 7.023 dBi`，`F/B = 14.93 dB`，`4.09 s/频点`，`res = 2.08e-13` | `openEMS v0.37` + `nf2ff.exe`：`f0 = 9.3631 GHz`，`D = 6.868 dBi`，`F/B = 14.68 dB` | **`\|df0\|/f0 = 0.96%`**，**`\|dD\| = 0.155 dB`**，**`\|dF/B\| = 0.25 dB`**，`contract PASS` |
| 3D `wilkinson`（`layout_ir`，3 端口 + `100 Ω` R） | `S11 = -44.71`，`S21 = S31 = -3.64`，`S32 = -19.79..-25.36 dB` | `openEMS v0.37` 细网格：`S11 = -35.63`，`S21 = S31 = -3.36`，`S32 = -25.76 dB` | 双臂差 `0.00–0.01 dB`，`max_sv = 0.957`，`contract exit=0` |
| 3D `branchline`（`layout_ir`，4 端口正交电桥） | `f0 = 2.150 GHz`，`S21 = -3.51`，`S31 = -3.15`，`S41 = -29.57 dB`，`dph = 90.2°` | `openEMS v0.37` 细网格：`f0 = 2.1677 GHz`，`S21 = -3.50`，`S31 = -3.04`，`S41 = -30.78 dB`，`dph = 90.1°` | **`0.8%` `f0`**，**`0.01 dB` `S21`**，**`0.1°` 相位**，`contract PASS` |
| 3D `patch`（`layout_ir`，单端口探针 + ABC） | `f0 = 2.200 GHz`，`S11 = -10.60 dB`，`max_sv = 0.993` | `openEMS v0.37` 细网格：`f0 = 2.2024 GHz`，`S11 = -17.21 dB` | **`\|df0\|/f0 = 0.11%`**，`contract exit=0` |
| 3D 过孔背钻（`3.50 mm` 残桩 vs `0.10 mm`） | 残桩陷波 `10.500 GHz`（`-8.57 dB`）；背钻后 `-0.65 dB` | `openEMS v0.37` 细网格：`10.4523 GHz`；背钻后 `-0.46 dB` | **`\|df_notch\|/f0 = 0.46%`**，`contract PASS` |
| 3D 集总 RLC（`100 Ω` / `2 nH` / `0.5 pF`） | 原始复反射系数 $\Gamma(f)$ | 解析反射公式 | **`-148.2` 至 `-151.2 dB`** 误差 |
| 双 `asmhemt.osdi` 推挽功放（单音 `+10 dBm`） | `Pout = 25.569 dBm`，`PAE = 32.536%` | `ngspice-46`：`Pout = 25.574 dBm`，`PAE = 32.564%` | **`0.004 dB` `Pout`**，**`0.028%` `PAE`** |
| 双 `asmhemt.osdi` 推挽功放（双音 `+6 dBm/音`, 9 阶） | `IM3 = -12.569 / -12.581 dBc`，`Pf1 = 22.222 dBm` | `ngspice-46` 瞬态：`IM3 = -12.628 / -12.704 dBc`，`Pf1 = 22.285 dBm` | **`0.059 / 0.123 dB` `IM3`**，**`0.063 dB` `Pf1`** |
| 二极管混频器变频增益与 Platzker NDF | `CG = -11.209 dB`，`NDF PASS`（`min_dist = 0.991`） | `ngspice-46`：`CG = -11.215 dB` | **`0.0055 dB` `CG`**，`ndf-stability exit=0` |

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
| | **`rfauto-helm` `x-fine`（`42,722` DOFs, 双面折叠）** | **`1.678 s`**（`0.352+0.258+1.068 s`, `4` 子空间） | — | **`f0=10.0076 GHz`**（`+1.8 MHz`, `d\|S21\|=0.074 dB`, `dPh=0.81°`, **vs HFSS `44.8×`**） | `2.65e-13` *(`fine`)* |
| 50 Ω RO4350B 微带 `mline`（`1–5 GHz`, `41f`） | HFSS 2025 R1 / openEMS 0.37（`L_eff=86.67 mm`） | `71.78 s` / `28.09 s` | — | `eps_eff=2.9163` / `2.9343`（HJ `2.8526`） | — |
| | **`rfauto-helm`（`20,984` DOFs, 不折叠 / 双面折叠）** | **`1.743 s` / `3.587 s`**（**vs HFSS `41.2×`**） | **`6.6×`** | **`eps_eff=2.8786`**（vs HJ `+0.91%`, vs HFSS `-1.29%`） | **`4.80e-13`**（`fold=7.58e-13`） |
| 35 µm SISL 悬置带线（`10–40 GHz`, `41f`） | HFSS 2025 R1（`MaxDeltaS=0.005`） | `45.95 s` | — | `eps_eff=1.6013`, `IL=0.0176..0.0815 dB` | — |
| | **`rfauto-helm`（`25,522` DOFs, 不折叠 / 双面折叠）** | **`2.128 s` / `4.993 s`**（**vs HFSS `21.6×`**） | **`5.2×`** | **`eps_eff=1.5842`**（`-1.06%`）, **`dIL=0.0022 dB`** | **`6.23e-14`**（`fold=6.23e-14`） |
| SISL 线 MKL 线程治理折叠（`10–40 GHz`, `61f`） | **`rfauto-helm`（`16,886` DOFs, 不折叠 / 双面折叠）** | **`0.817 s` → `0.521 s`**（`3` / `6` 锚点，**折叠提速 `1.57×`**） | — | 不折叠 vs 折叠 `max\|dS\|=3.36e-10` | *(一致)* |
| 24×16 35 µm 实体铜像素 SISL BPF（`10–30 GHz`, `41f`） | **`rfauto-helm`（`67,662` / `105,762` DOFs, `5/41` 锚点）** | **`1.41+5.28 s`** / **`16.11+9.91 s`**（挖除 `846` 铜四面体） | — | vs HFSS 8-pass 通带 `mean\|dS21\|=0.849 / 0.815 dB` | `passive=True`, `KK=0.999` |

*其他 3D 专项实测亮点*：
- **50 组 3D 像素化 SISL 重构扫频（`LocalPatchSchur3D`，`2,384` DOFs, `16` 像素, `21f`）**：预计算 `693.4 ms` + **50 组完整 21 频点全波扫频总计 `882.8 ms`（`17.66 ms/设计`）**，与单体 3D FEM 精确误差 **`2.563e-15`**。
- **外部 `Gmsh` 闭环 AMR（WR-90 膜片滤波器）**：严格单调加密 `1,814 → 2,020 → 2,802 → 4,052` 四面体（`rel_eta: 0.216 → 0.169`，`max|dS vs HFSS|: 0.273 → 0.237`，每轮均仅 `3` 锚点）。
- **3D `SubdomainSchur3D`（`9,932` DOFs, `gamma=1,693`）**：初始化精确误差 `2.941e-14`，单子域局部修改精确误差 `5.363e-15`。
- *完整实验方法、COMSOL 单频点 `BoundaryModeAnalysis` 异常记录与端口极性说明均透明公开于 [docs/FIDELITY.md](docs/FIDELITY.md)。*

## 本机算法级 CPU 实测基准（单颗 AMD Ryzen 7 7700，8C/16T，AVX-512，无 GPU）

所有二进制均采用可移植编译（严禁 `target-cpu=native`），SIMD 核（`AVX-512` / `AVX2+FMA` / `NEON` / 标量）与稀疏后端在运行期自动探测并分发。

| 基准算例 | 自由度 | 工作量 | SuperLU FP64 | `rfauto-helm` | 加速比（vs SuperLU） | 最坏误差 $E_{\max}^{\text{dB}}$ / 相对误差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单次扫频（`mkl_pardiso`, H=1, 6/402 锚点） | 28,800 | 201 频点 | 113.56 s *(5 点)* | **193.65 ms** | **586.4×** | **-93.77 dB** *(5 点)* |
| 单次扫频（`mkl_pardiso`, H=2, 6/402 锚点） | 28,800 | 201 频点 | 113.56 s *(5 点)* | **273.89 ms** | **414.6×** | **-221.90 dB** *(5 点)* |
| 单次扫频（`faer_sparse` 纯 Rust, H=1） | 28,800 | 201 频点 | 113.56 s *(5 点)* | **295.90 ms** | **383.8×** | **-93.77 dB** *(5 点)* |
| Kirby-Logg Rust `p=2` 组装（`1,728` 四面体） | 12,304 | 单次组装 | 1,082.19 ms *(py)* | **18.29 ms** *(Rust)* | **59.2×** | `<= 1e-13` |

*注*：28.8k DOFs × 201f 下稳态调优 MKL PARDISO `phase=22` 复用基线约 `2.39 s`。**进程外真机 3D `p=2` 对决 `NGSolve 6.2.2607`（51 频点，经 `rfauto-contract` 仲裁 `PASS`）**：WR-90 `50 Ω`（`6,260` 自由度）`rfauto-helm` **`0.183 s`**（仅 3/51 锚点，`max|dS|=1.02e-3`）vs `NGSolve` `214.78 s`（`5.71e-4`，**1,171×**）；失配平行板 TEM（`Z0≈30.1 vs 50 Ω`）`rfauto-helm` **`0.056 s`**（`1,786` 自由度，`5.68e-4`，**1,682×**）/ **`0.123 s`**（`4,588` 自由度，`3.19e-5`，**761×**）vs `NGSolve` `93.58 s`（`1.56e-6`）。

## 通用默认开启 vs 专属按需插件架构（v2.17.0 — 共 19 项）

对**所有器件通用**的优化默认开启（数学无损或带自动精确回退）；`14` 项针对特定器件或工作流的专用插件默认严格**关闭（Opt-In）**，可通过只读推荐检测器 `recommend_plugins(ProblemDescriptor)` 或 `rfauto-helm plugins --json` 查看并显式启用。

| 分类 | 插件名称 | 默认状态 | 说明 |
| :--- | :--- | :---: | :--- |
| 通用 | `fast_sparse_waveport` | **开启** | 稀疏 Shift-Invert 2D `p=2` 波端口特征求解与截面去重 |
| 通用 | `multimode_bordered_waveport` | **开启** | 稀疏 bordered rank-1 多模波端口耦合（零稠密填充） |
| 通用 | `p2_mirror_symmetry_folding` | **开启** | 带代数不变门控的 3D `p=2` 1/2/3 面 PEC/PMC 奇偶对称折叠 |
| 通用 | `rust_p2_topology_axpby` | **开启** | 可移植 Rust `rayon` `p=2` 拓扑提取、CSR 切片与分实虚 SoA `axpby` |
| 通用 | `guarded_fp32_anchor_auto` | **开启** | 自动 `complex64` 锚点分解 + FP64 IR，未达标自动回退 `complex128` |
| 专属 | `goal_oriented_dwr_amr` | 关闭 | 级联 `p=1->p=2` 互易 DWR 与多轮 `MaxDeltaS` 驱动的协调 3D NVB 网格加密 |
| 专属 | `huray_conductor_loss` | 关闭 | Huray 雪球表面粗糙度与有限厚度 `coth` 导体阻抗 |
| 专属 | `radiation_ntff_3d` | 关闭 | 3D 惠更斯盒 NTFF 远场、方向性系数、实现增益与轴比 |
| 专属 | `layout_neutral_bridge` | 关闭 | 净室 GDSII/OASIS/KiCad/IPC-2581/Gerber/DXF -> `LayoutDesignIR` -> `spade` 2D CDT + Dompierre 3D |
| 专属 | `adaptive_hp_local` | 关闭 | 热点四面体周边协调混合 `p=1/p=2` `H(curl)` 子空间切片 |
| 专属 | `curved_isoparametric_tet` | 关闭 | 10 节点曲面二阶等参四面体（正权 24 点 6 阶体求积 + 12 点曲面积分） |
| 专属 | `febi_radiation_truncation` | 关闭 | 全矢量切向 RWG FE-BI 与 `rayon` 八叉树 ACA（`H2` 门控 `>= 8000` 边）辐射截断 |
| 专属 | `nonlinear_dispersive_eigen` | 关闭 | 稀疏 Krylov-CORK 与围道积分 FEAST 非线性色散/有损特征模 |
| 专属 | `prism_2p5d_board_solver` | 关闭 | 板级 2.5D 共形三棱柱 FEM（Snap-Rounding、Voronoi LFS、GSTC 薄铜、Ruiz `c32/c64` GMRES-IR、`.rfjit`） |
| 专属 | `affine_rational_krylov_rom` | 关闭 | DC 锚点实正交仿射有理 Krylov 扫频 + 在线复坡印廷自检 + 无源 SPICE `.subckt` |
| 专属 | `piecewise_harmonic_balance` | 关闭 | 多端口单/双音分块谐波平衡（OSDI v0.3/v0.4、Doherty/平衡功放、自治振荡器）+ Load-Pull 与伴随 |
| 专属 | `pixel_schur_3d` | 关闭 | 精确 3D 局部补丁与可微像素 Schur 重分析引擎（`solve-pixel`，支持精确非互易伴随） |
| 专属 | `electro_thermal` | 关闭 | 同网格纯 Rust `P1` 稳态/瞬态/辐射电热传导与 Robin 对流（`solve-thermal`） |
| 专属 | `ddm_3d` | 关闭 | 3D 区域分解（`SubdomainSchur3D`、平衡 `ORASDDMSolver3D`、`EliminationTreeSchur3D`，`solve-ddm`） |

## v2.17.0 核心能力

| 模块（`v2.17.0`） | 核心升级 |
| :--- | :--- |
| **Agent-Native、v3.4 物理可信与 RX 9070 XT 审计修复（`v2.17.0`）** | 新增 Rust 线程预算硬隔离、`limits.py` 错误/载荷信封、PID+UUID 原子 LRU `.rfjit.op`、`--dry-run`、`batch-eval --stream-ndjson`、MCP `--profile compact`（5 工具，`92.4%` 瘦身）、`--contract-mask` 闭环、`loss_waterfall`、`model_validity` 雷达、`--worst-case-corner` 与 `--baseline` `regression_diff`；修复 v3.4 H1–H5/X1/X2/Gold-7、干净 wheel 打包、内置 specs 回退、FE-BI/board `--backend`、TE `--renorm-ohm`、按需 `--order 1|mixed|2`、Windows 核数、Linux `libmkl_rt.so.3` 以及 STRUMPACK `disable_gpu` / 默认 `none`+`complex128` / 尾部残差刷新 / `libstrumpack.so.8.1` / MKL 优先级（`cargo test 62/62`、`pytest 351/351`）。 |
| **CI 加固、边界细缝修复与无锁 `.rfjit.op` 缓存（`v2.16.1`）** | 将 `clean_layout_polygons_rs` 的 `grid_m` 从 `1e-6` 对齐至 `1e-9` 并对 PSLG 亚微米边界顶点执行贴墙吸附（保留真实 `>= 10 µm` 间隙），无 MKL `kicad_blind_via`（`spade`）从 `6,477` 三角形 / `116,626` 四面体 / OOM 降至 **`262` 三角形 / `4,638` 四面体 / `1,636.6 MB` 峰值 RSS / `5.14 s`**（`max_sv=0.997836`）；加固跨平台 `--deterministic`（`spla.eigs` `rng` 守护、确定性两遍 MGS `symmetry_p2` 投影、`sweep_engine.py` 串行化、统一 8 键线程锁 + `openblas_*64_`、Windows CLI 发现与 `cli/__main__.py`）；新增无锁 `.rfjit.op` 热盒伴随缓存（无 MKL 热命中 **`1,932.05 ms -> 43.29 ms`**，`rel_s=rel_x=0.0`），并迁移 CI/Release runner 至 `macos-15`。 |
| **FE-BI 60k 加速与共形 Floquet 网格（`v2.16.0`）** | 消除 MKL-vs-`rayon` `matvec` 争用（`n_edges <= 8192` 顺序无分配累加、`kr.sin_cos()`），新增贪婪降阶基 + 二阶 Galerkin-Roussopoulos 对偶门控跳过（`bw_frac <= 0.26` 护栏、尾系数认证实轴 Chebyshev `Delta_Y11` 配合 `5/5` 种子算子缓存命中、最差跳过频点精确算子复核）：无竞争 60,422 自由度 21f `8.5–10.5 GHz` **`48.00 s -> 21.41 s`**（`2.24×` vs 暴力解 / `2.36×` vs `50.56 s`，`exact=6, skip=15`，`E_max_dB=-123.05 dB`，`var_s=5.25e-4`，`peak_rss=2670.3 MB`），`9.0–10.0 GHz` **`45.28 s -> 18.12 s`**（`2.50×`，`E_max_dB=-147.46 dB`）；`floquet.py` 新增 `conformal_patch_grid=True`（`ms_ring_patch` `ring_w=0.4910 mm`，`inv=0, unmatch=0, max_sv <= 1 + 1e-12`）；修复 `combline_cavity`/`fdfd_2p5d` Z 镜面对称（`FSV_GDM: 0.548 -> 0.017`，`E_max_dB: -1.31 -> -24.45 dB`）。 |
| **四大插件注册表与重型物理插件（`v2.15.0`–`v2.15.1`）** | 新增 4 大懒加载 `entry_points` 注册表（`backends`、`importers`、`hb_devices`、`solvers`），零急切 GPU/MKL 导入，坏 EP 显式告警、对齐 CAM 扩展名、工厂函数 `is_available()` 探测，模块化 `rfauto_helm.cli/`，以及 `solve-pixel`/`solve-thermal`/`solve-ddm` 与诚实 `strumpack_rocm`（`available=False`、`interface_only=True`）。 |
| **Rust 边界安全、非互易伴随与热/DDM 加固（`v2.15.1`）** | `oras_ddm.rs` 与 `strumpack_bridge.rs` 增加完整 CSR/CSC 边界检查（返回 `PyValueError`，零 panic）；`diff_pixel_schur.py` 修复非互易 `G_bp` 前向与精确伴随梯度；`electro_thermal.py` 透传 `use_rust`、跳过零体积四面体并拒收纯 Neumann 奇异边界；统一 `ORASDDMSolver3D.apply_precond` 1D/2D 平衡两层公式，修复重建丢失参数与非 0 标签 `KeyError`；加固 CLI 校验并统一 `allow_nan=False` JSON（`schema_version: "3.0"`）。 |
| **2.5D 端口 / FE-BI / Coax 精度与加速（`v2.14.0`）** | 全宽 P2 分布竖直电流片、外边界齐平 2D QTEM 边端口复用、厚空气层 `p_z=2` 与铜面薄过渡层、`max_tris` 上限；FE-BI 四重无损加速（P0–P3）；同轴 `curved_p2=True` 奇偶子空间门限 `1e-11` 与 Floquet `patch_rects_xz` 多矩形/环形贴片。 |

### 前序版本亮点（`v2.12.0`–`v2.13.0`）
| **多轮 `MaxDeltaS` 3D AMR 与 `layout_ir` 三连修复（`v2.12.0`）** | 新增 `run_adaptive_max_delta_s_3d()`（`solve-geom --max-delta-s --max-amr-passes`）复用 Rust `H(curl)` + NVB；在 `from_json` 与 `plugin.py` 透传 `port_kind`/`orientation`/`ref_y_m`，补齐 `schema --target geom`，在 2D PSLG 约束水平集总端口矩形并在厚铜下扣铜，未命中 `lumped_rlc` 显式抛 `ValueError`。 |
| **曲面 `tet10` `Z0` 重整化与向量化雅可比（`v2.12.0`）** | 修复 `CoaxOGridSpec(z_ref_ohm=..., curved_p2=True)`，计算真实曲面同轴模阻抗并开启 `port_renorm_enabled=(True, True)` 输出真实 Kurokawa 失配反射；向量化 24 点 6 阶 `(N, 24, 3, 3)` 雅可比检测（误差 `< 1e-14`）。 |
| **FE-BI 加速、材料审计与 13 项 MCP 对齐（`v2.12.0`–`v2.13.0`）** | 将 `build_h2_nested_representation` 门控至 `n_edges >= 8000`；锁定锚点缓存免受 LRU 淘汰；将 `validate_material_passivity_causality` 接入 3D/2.5D 色散/粗糙度构造（零静默钳制）；新增 `benchmark --f-start --f-stop`；重命名 `recognized_plugins`；清理 ~1,180 行死代码（`UNUSED_PYO3=0`）；对齐全部 `13` 项 MCP 工具参数。 |

### 前序版本亮点（`v2.7.0`–`v2.9.0`）
| **Windows 非 ASCII/中文路径全流程加固（`IO-01`）** | `write_matrix_market`/`read_matrix_market` 与 `write_sparse_hdf5`/`read_sparse_hdf5` 改用 Python 二进制文件对象；`mkl_bridge.rs:configure_ooc_env` 增加 Win32 `GetShortPathNameW` 与 ASCII 临时目录回退；`mesh_io.rs` 自动剥离 UTF-8 BOM `\u{feff}`。 |
| **诚实分阶段计时与分块秩截断降阶基（`EM-01`）** | `SweepAccounting` 新增 `t_template_setup_s`/`t_anchor_solve_s`/`t_hermite_s`/`t_rb_update_s`/`t_pole_scan_s`/`t_postprocess_s`；64 列 Fortran 分块取代 2 倍倍增缓冲；Gram/列主元 QR 截断丢弃线性相关冗余列（`sigma <= 1e-13 * sigma_max`）；实值 CSR 走多线程 Rust `csr_spmm_soa_complex128`；复用 `inv_norm_est` 消除 96 次稠密 SVD；增量 RHS 缓存与 `live_cap=1` MKL 符号池淘汰瘦身。 |
| **外部 `.msh` 多端口可用性与 `0.0 Hz` 直流端口修复（`EM-01`/`EM-02`）** | `waveport_2d_fem.py` 过滤非有限特征值消除除零警告；下限夹紧 `f_lo_port = max(f_lo, 1e-3 * f_hi, 1e6)`；`align_dir=None` 下仍按信号导体岛质心执行规范多极性对齐；按外边界边拓扑识别地/信号岛并暴露 `z_consistency_rel`；`solve-mesh` 集成 `terminate_lumped_ports` Schur 级联与 `audit_external_mesh_and_ports` 诊断。 |
| **严格配置解析、高频外推告警与 CLI `--json` 规范化** | 新增 `coerce_bool` 与 `SolverConfig` 字段校验；`piecewise_hb.py` 与 `smd_schur_cascade.py` 增加单调频轴校验与 `hf_extrapolated` 告警；修复 `--help --json` 返回 `ok: true`、异常信封兜底、`pid_raw >= 1`、更新任意 N 端口 `layout_ir` Schema 并新增 `schema --target mesh`。 |

### 前序里程碑要点（`v2.4.0`–`v2.6.0`）
- **有界 FE-BI LRU 与稀疏镶边 `MKLPardisoBorderedSchur`、RWG CMA、解析曲面 `p=2`、128 端口 TIMOR、Twiss-Bosma 噪声、Doherty/Balanced PA Load-Pull + PTV 噪声与声明式 3D 伴随（`v2.6.0`）**：`60,422` DOFs 贴片锚点提速 **2.47×**（`rel_err = 5.50e-14`），`cma_rwg.py`（`--cma`），`--curved-p2`（`n_inverted == 0`），`solve-board --noise-out`，`solve-hb --noise-out`，`plugin.py` `mode="hb"` 与 `spec["adjoint_modes"]`。

### 前序里程碑要点（`v2.4.0`–`v2.5.0`）
- **多步对称 Ruiz 平衡与粘性 `complex128`（`v2.5.0`）**：分解前 `dyn_ratio > 1e11` 静默升阶（`n_fp64_promotions`），回收 FE-BI Krylov（MKL **`1.69×`** / `faer` **`2.17×`**），共形 `--hybrid-hp`（DOFs `-25.14%`），5 开放壁惠更斯 `+y -> +z` 远场及相位参考 PHD / X 参数（`--xparam-out`）。
- **精确 Woodbury Anchor-Schur FE-BI、3D 任意 N 端口、RLC/背钻与位级 `--deterministic`（`v2.4.0`）**：`60,422` DOFs 贴片（较 `openEMS v0.37` `f0` 差 `0.96%`、`D` 差 `0.155 dB`、`F/B` 差 `0.25 dB`），局部 PMC 端口套环，`i_overlay` 联合加密环（`102k–134k -> 12.9k–14.1k`），自动 `c32_gmres_ir`（净堆 `-27.4%`），双 `asmhemt.osdi` 推挽功放（较 `ngspice-46` IM3 差 `0.059 / 0.123 dB`）与 Platzker NDF（`--ndf-out`）。

### 前序里程碑要点（`v2.3.0` 及更早）
- **净室 CAM 矢量多边形重构（Gerber RS-274X/X2、Excellon `.drl`、ASCII DXF）、`i_overlay` 精确 CAD-vs-CAM 等价性校验（`cam-equiv`）、Kurokawa `Z0` 重整化、纯标准 SPICE 宏模型、全球面天线远场与 13 项 MCP 对齐（`v2.3.0`，`C-230HELM-CAM-EQUIV`）**：
  - **零栅格化 CAM 矢量重构与 `cam-equiv` 几何 + 直流 LVS 终审（`layout_boolean.rs`、`layout_importers.py`、`cli.py`、`mcp_server.py`）**：新增纯 Rust `i_overlay` 核 `polygon_xor_and_hausdorff_rs` 与 `extract_dc_net_connectivity_rs`（共 `74` 项活跃 PyO3 导出零未使用）；净室解析 **Gerber RS-274X/X2**（`%ADD` `C/R/O/P`、`ast` 安全 `%AM` 宏、顺序 `%LPD*%`/`%LPC*%` 抗焊盘扣洞、`G74` 四候选单象限与 `G75` 多象限圆弧、`G36/G37` 区域、`.gbrjob` 叠层）、**Excellon `.drl`**（PTH/NPTH + `G85` 铣槽）与 **ASCII DXF** 闭合环（`$INSUNITS`、凸度 `LWPOLYLINE`、首尾链合 `LINE`+`ARC` 与孔洞分解）并全量接入 `solve-board`、`mesh-gen`、`solve-geom` 与 `eigen --layout-file`；提供 CLI `rfauto-helm cam-equiv` 与 MCP `helm_verify_cam_equiv`，精准拦截 `25.4x`/`1000x` 单位失配、镜像翻转（`det = -1`）、漏层、超容差边界 Hausdorff 偏移与跨层镀通孔直流短路/断路/端口互换。
  - **物理精度、标准 SPICE 互操作、诚实命名、精简去重与 13 项 MCP 对齐（`H-1`..`H-5`、`H-F1`/`H-F2`）**：在 `PrismBoardModel` 施加精确 Kurokawa 功率波参考阻抗缩放（`port_modal_z0_ohms -> port_z0_ohms`/`port_z0_ohm`，`95 Ω` 失配线准确报告 `|S11| ~ -9.8 dB` 且与 `0 Hz` 直流连续、严格保持复坡印廷能量守恒）；`build_prism_stripline_50ohm` 建模有限宽中心带线横向边缘场并支持 `b_ground_spacing_m` 别名；`export_passive_spice_subckt` 输出纯标准 Berkeley SPICE（仅用 `R`、`C` 与 4 节点线性 `G` VCCS，零 PSpice `VALUE={...}`，`D != 0` 下 MNA 精度 `< -100 dB`），并将哈密顿无源检验诚实命名为 `check_hamiltonian_passivity`（`2n x 2n` `h_full`）；`compute_antenna_farfield_metrics` 在 `37 × 72` 2D `(theta, phi)` 全球面搜索峰值方向性并以 `>= 120°` 背锥最大值计算 `front_to_back_db`；移除旧版 KiCad pre-`i_overlay` 分支与 `AffineGramResidualCertifier` 惰性 `5.58 GB` `gram_blocks`/`w_blocks` 属性；MCP 工具扩充至 **12 项**（新增 `helm_mesh_gen`、`helm_solve_geom`、`helm_verify_cam_equiv`，并为 `helm_solve_board` 补齐 `spec` 与 `etch_corners_um`）。
- **Q1 数量级内存/速度回收与 Q2 多导体 QTEM、通用 N 端口 `.sNp` Kurokawa Schur、双音 `--z-bb-ohm`/`opt_imd3`、`D != 0` 无源 SPICE 宏模型、`eigen` CORK/FEAST 与净室 IPC-2581 Rev B/C XML（`v2.2.0`，`C-220HELM-12M`）**：
  - **流式 `~0 MB` 板级 Krylov（`Q <= 11`）、未填充 KiCad `(zone ...)` `i_overlay` 自动覆铜、RF-Net/ROI 裁剪与 Woodbury 稀疏端口求解（`affine_rational_krylov.py`、`prism_board_solver.py`、`layout_importers.py`、`prism_2p5d.rs`）**：将未调谐双端 SMD `R`/`L`/`C` 合并为 `<= 3` 个仿射块并合并等相位常数端口（`Q <= 11` 替代 `185+`），以 `~0 MB` 分块流式残差认证消除 `5.58 GB` 4D `gram_blocks` 与 `2.24 GB` `w_blocks`，`n_freqs <= 5` 时自动跳过 `dx_a` 与 ROM 投影，经 `i_overlay` 自动填充未展开 KiCad `(zone ...)` 覆铜并配合 RF-Net/ROI 裁剪，非 PML 板级模型省略 24 个方向层向量，2D QTEM 端口拉普拉斯纯稀疏单次求解，并以精确秩-$P$ Woodbury 消除稠密端口团填充——`kicad_four_channel_rf_frontend` 由 `5,582.9 MB / 35.47 s` 降至 **`< 350 MB` RSS / `< 3.0 s`**，`microstrip_50ohm` 进程内由 `627.9 MB / 2.48 s` 降至 **`~215 MB` RSS（`< 220 MB`）/ `~0.62 s`（`< 0.70 s`）**。
  - **镜像 Kuhn 3D 贴片 H 面对称、MKL 有界 LRU 与零额外 LU `--farfield`（`rf_mesher.py`、`symmetry_p2.py`、`mkl_pardiso_backend.py`、`sweep_engine.py`、`cli.py`）**：跨 `y = 0` 镜像 Kuhn 六面体拆 6 四面体对角线使 3D 贴片严格满足 H 面对称折叠（`2` 子空间），向量化边界面提取（`1.48 s -> ms`），消除 `_SemiAffineSubspaceTemplate` 4 份重复 `(Q, nnz)` 数组（`-304 MB`），为 `MKLPardisoSymbolicPool` 增加有界 LRU 槽淘汰，并在 `solve-geom --farfield` 直接复用已解扫频场（零额外 `FaerSparseBackend` LU）——`patch_antenna`（含 `--farfield`）由 `1,398.8–7,112.0 MB / 9.42–19.63 s` 降至 **`~426 MB` RSS（`< 450 MB`）/ `~1.7 s`（`< 2.0 s`）**。
  - **多导体 QTEM（`cpwg_50ohm`、`diff_microstrip_100ohm`）、通用 N 端口 `.sNp` Kurokawa Schur 级联与净室 IPC-2581 Rev B/C XML（`prism_board_solver.py`、`smd_schur_cascade.py`、`layout_importers.py`）**：新增共面地 `cpwg_50ohm` 与 4 端口 `diff_microstrip_100ohm` QTEM 模；`--smd-bind` 推广至任意 N 端口 `.sNp` 并支持逐端口 Kurokawa `Z0` 重整化与 `"smd_pad"` 集总导纳缩放；新增防 XXE 纯标准库 **IPC-2581 Rev B/C XML** 版图导入器（全量接入 `solve-board`、`mesh-gen`、`solve-geom`、`eigen --layout-file`）。
  - **双音 `--z-bb-ohm` / `opt_imd3` / `raw2`、`D != 0` 无源 SPICE 宏模型、`eigen` CLI 与第 9 项 MCP `helm_extract_poles_q`（`piecewise_hb.py`、`passive_spice_rom.py`、`nonlinear_eigen.py`、`cli.py`、`mcp_server.py`）**：新增双音基带包络终端 `--z-bb-ohm`、`imd3_asymmetry_db`、Load-Pull `opt_imd3` 与 `two_tone_summary`（`raw2`）及自定义 `y_em` `solve-hb --rfpack`；`build_passive_spice_rom` 支持真直通项 `D != 0` 与哈密顿无源认证；将稀疏 CORK/FEAST 接入 `rfauto-helm eigen` 与第 9 项 MCP 工具 `helm_extract_poles_q`，并在 `helm_solve_board` 暴露 `layout_ports`/`gradients_path`。
- **RFExam 物理精修、内存回收、扰动 3D 退化四面体消除、毫秒 SMD Schur 调谐、电-热 OSDI 与可微 KiCad 补丁（`v2.1.0`，`C-210HELM-RFEXAM`）**：
  - **边奇异性加密微带对标 `openEMS v0.37` 与板级 2 面 PEC/PMC 对称折叠（`IDEA-21`/`77`/`83`，`prism_board_solver.py`、`prism_2p5d.rs`）**：走线边缘奇异性加密 + 4 层 Z 向分级栈消除 `microstrip_50ohm` 与盲测 `openEMS v0.37` 偏差（**`E_max = -36.09 dB <= -20 dB`**，**`RFBench FSV GDM = 0.5856 <= 0.60`**，`ADM = 0.0021`）；代数门控板级 PEC/PMC 镜像折叠将有效子空间从 `4` 减至 `2`（提速 **`2.78×`**，`fold_diff = 1.64e-13`）。
  - **WR-90 内存与墙钟回收（`IDEA-29`，`fdfd_2p5d.py`、`sweep_engine.py`）**：2 面（`z` + `x`）镜像对称配合零激励子空间跳过与紧凑 MKL 符号池，将 `wr90_waveguide` 峰值 RSS 从 `401.7 MB` 降至 **`129.2 MB`**（**`3.11×`**）、墙钟压至 **`0.632 s`**，同时保持 **`E_max = -57.07 dB <= -55 dB`**。
  - **扰动点云 3D Delaunay 退化四面体消除（`IDEA-27`，`delaunay_3d.rs`）**：活动集非光滑最大-最小二面角光顺 + 共面 2-2/2-3/3-2/4-4/SPR 翻转，将随机扰动 3D 点云 `min_dihedral` 从 `14.44°` 提升至 **`> 20°`**（`20.4°–22.0°`，`n_inverted = 0`，`n_hanging_nodes = 0`）并保持 **`144k–186k tet/s`**。
  - **KiCad 真实 SMD `.s2p` 级联、毫秒 N 端口 Schur 调谐与可微版图补丁（`IDEA-23`/`78`/`22`，`smd_schur_cascade.py`、`layout_importers.py`、`prism_board_solver.py`）**：`solve-board --layout-file --smd-bind --smd-tune` 将双端 SMD 绑定到真实厂商 `.s2p` 或可调 R/L/C，通过 N 端口 Schur 补在零额外 EM 重算下毫秒完成匹配调谐（解析梯度 `dS/d(R,L,C)` 5 点 FD `< 1e-7`）；`--emit-layout-patch` 输出受 DRC 约束的逐走线段线宽/长度微调 JSON 并配套无损副本应用器 `apply_kicad_layout_patch`。
  - **电-热 OSDI 谐波平衡与 Load-Pull（`IDEA-24`，`osdi_ffi.rs`、`hb_kernel.rs`、`piecewise_hb.py`）**：`solve-hb --rth-k-per-w --t-amb-c --cth --thermal-topology {foster,cauer}` 将第 5 自热节点 `t` 耦合至紧凑 Foster/Cauer 热网络，支持 `asmhemt.osdi`（与 `ngspice-46` 盲测 DC `|ddT| = 2.71e-7 K`、1 GHz RF `|ddT| = 1.89e-3 K`）与内置 `angelov_hemt`，输出自热结温 `T_j`、降额 `PAE`/`Pout` 与单次 LU 电-热伴随（5 点 FD `9.67e-14..2.63e-10 < 1e-5`）。
  - **完整天线远场、`--deterministic` 与 `.s<N>p` 自动后缀一致化（`IDEA-82`/`80`/`52`，`huygens_ntff_3d.py`、`neutral_contract.py`、`rfpack.py`）**：`solve-geom --farfield` 输出 `gain_dbi`、`realized_gain_dbi`、`rad_efficiency`（10 GHz RO4350B 贴片实测 `D=7.16 dBi`、`G=6.88 dBi`、`eta_rad=0.9366`、`F/B=14.43 dB`、`AR=60.11 dB`）、`front_to_back_db` 与 `axial_ratio_db` 并写入 `.rfpack.zip`（保持 `manifest.schema_version = "1.0"`）；`--deterministic` 保证位级复现哈希；错配 `--out foo.s2p` 在磁盘与 `.rfpack.zip` 内自动规范为 `.s<N>p`。
- **净室 OSDI v0.3/v0.4 动态紧凑模型加载、外部 `.sNp`、史密斯圆图 Load-Pull 与 FAER 有界 LRU（`v2.0.0` Wave B，`osdi_ffi.rs`、`hb_kernel.rs`、`sparse_lu_faer.rs`、`piecewise_hb.py`、`report_html.py`）**：基于 `libloading` 的 Apache-2.0 `#[repr(C)]` 动态加载器（`inspect_osdi_library_rs`，`72` 项活跃 PyO3 导出零未使用，零复制 SemiMod/OpenVAF 代码），兼容 `v0.3/240B`、`v0.4/312B`、`v0.4/328B` 描述符、`OSDI_LOG` 日志汇接、可折叠内部节点、可选自热端与收敛点 `lim_rhs == 0` 精确雅可比守卫，通过统一 `HbDeviceEvaluator` 特征直通 `--osdi-lib`、`--osdi-model`、`--osdi-params` 与 `--em-snp`。向外 BFS + 切线延拓史密斯圆图 Load-Pull（`solve_hb_load_pull_rs`）稳定收敛至 `|Gamma_L| = 0.90`，单次 LU 完整计算含 `dG_L/d(Re/Im Gamma_L)` 的 `grad_{Gamma_L}`（5 点 FD `< 1e-5`），新增第 8 个 MCP 工具 `helm_load_pull`、`.rfpack.zip` `load_pull_receipt.json` 与零 CDN Loop Bench 内联 SVG 史密斯圆图 HTML 报告（`--load-pull --report`）。`FaerSparseSymbolicPool` 引入有界 LRU 槽淘汰（`max_live_slots = 2`，多锚点 3D 扫频 RSS 降 `>= 4×`），并修复 `prism_board_solver.py` 跨锚点符号 LU 与 `(x, dx)` 数值 LU 复用。
- **脏版图 `i_overlay` 整数精确布尔清洗、SMD `R`/`L`/`C`、自动端口、并行 3D Delaunay/CDT-3D、仅边界曲面 `P2` 与 QTEM/WR-90 物理修复（`v2.0.0` Wave C，`layout_boolean.rs`、`delaunay_3d.rs`、`curved_tet_p2.py`、`layout_importers.py`、`prism_board_solver.py`、`fdfd_2p5d.py`）**：纯 Rust `i_overlay = "9.5"`（`i64` 纳米网格）清洗原始 KiCad v5–v10 脏版图（按 `(layer, net)` 精确并集、嵌套孔洞分解、圆帽走线/圆弧展开、禁布区与非同网过孔抗焊盘差集、双端 SMD `R`/`L`/`C` 集总加载、网络感知自动端口直通 `solve-board --layout-file --ports-out` 与 `.rfpack.zip` `layout_ports.json`，共 `17` 项载荷，保持 `manifest.schema_version = "1.0"`，3 块真实开源射频 KiCad PCB 零手动修改全通过 + `rfauto-contract` 审计）。零 `unsafe` `rayon` + `robust 1.2` 并行 3D Delaunay/CDT-3D（`tetrahedralize_3d_delaunay_rs`，3D Hilbert 分桶、CDT 边界恢复、2-3/3-2/SPR 翻转 + 法向光顺，`min_dihedral > 15°`、`n_inverted = 0`、`O(N)` 体素悬挂点审计 `n_hanging_nodes = 0`、WR-90 `< -50 dB`）配套严格仅边界柱面/平面 `P2` 投影（圆柱腔误差降 `>= 10×`、零内部节点直接投影、正权 24 点 6 阶 `det(J) > 0` 护栏）。精确非均匀 2D QTEM 端口模彻底消除 `microstrip_50ohm` 低频反射（`1..10 GHz` `max|S11| < -22 dB`，`min|S21| > -0.10 dB`），加密 `wr90_waveguide` 实测 `E_max = -57.24 dB < -50 dB`。
- **纯 Rust 树-余树（Tree-Cotree）生成森林与相对离散上同调 `beta_1` 割集（`v1.8.1` Wave 3 / `ABS-001b`，`ephi_asm.rs`、`solver/tree_cotree.py`、`affine_rational_krylov.py`）**：净室 `compute_tree_cotree_gauge_rs`（零 Gmsh/GPL/OpenMP）基于 PEC 锚定并查集生成森林 $T$ 与 $\mathbb{F}_p$（$p = 10^9 + 7$）稀疏 Markowitz 消元提取相对上同调 $H^1(K, K_{\text{PEC}})$ 有符号整数 1-上闭链基 $h_k$（含有理重构回退、精确 `i128` 验证 $d_1 h_k = 0$ 与负索引守卫），在 CLI `solve-board --json` 与 MCP `helm_solve_board` 输出 `dc_topology`（`stripline_50ohm` `0.046 ms`）。
- **净室多端口分块谐波平衡与单次求解大信号版图伴随（`v1.8.0` Wave 2 / `C-180-HB`，`hb_kernel.rs`、`piecewise_hb.py`）**：将实测 `PrismBoardModel` 匹配网络（直流直取 `dc_s_matrix()`）或 `--spec <json>` 提供的含 `k=0` 直流锚点导纳阵 `Y_EM(k*omega_0)`（单音 `k=0..H` 与真双音准周期 `k1*f1 + k2*f2`，严格拦截缺失 `k=0`）耦合至内置解析 Shockley 肖特基二极管（SPICE 一致耗尽层电容 `C_j`、串联电阻 `R_s`）与双端口 Angelov tanh HEMT（精确电荷非线性 `C_gs`/`C_gd`、栅极钳位、端口 `R_s`）及净室 OSDI v0.3/v0.4 动态紧凑模型（`--osdi-lib`，自 `v2.0.0` 引入），经联合 Source Stepping + 阻尼牛顿 + 残差护栏型 Anderson 加速收敛至 `<= 1e-11`（解析转换矩阵雅可比 5 点 FD 误差 `3.15e-11`；`hemt_pa_match` `0.62 ms`、`diode_mixer_match` `0.14 ms`；X 波段 Class-AB 功放 `Gain = 15.16 dB`、`PAE = 27.62%`、`P1dB = 17.48 dBm`），在收敛雅可比上单次转置线性求解反传 `dPout/dp`（`1.97e-8`）、`dPAE/dp`（`1.93e-8`）、`dP1dB/dp`（`2.08e-8`）与 `dIMD3/dp`（`2.33e-8`，均 `< 1e-5`，含奇异雅可比非有限守卫），直通 CLI `rfauto-helm solve-hb`、第 7 个 MCP 工具 `helm_solve_hb` 与 `.rfpack.zip` `hb_receipt.json`（`manifest.schema_version = "1.0"`）。
- **纯数学与几何收敛加速（`v1.7.0` Wave 1，`v1.8.1` 红队精修）**：纯 Rust `O(N^2)` 半间隙 + 关联外接圆半径 Step-0 尺寸场（`compute_voronoi_lfs_sizing_rs`，`0.283 ms`，狭缝/远场 `44.3×` 对比度，面积比 `117.95× → 143.80×` 且最小角 `22.12°`，非 Amenta-Bern 中轴；`ABS-013` 因零求解器消费已于 `v1.8.1` 裁剪）、`p=1→p=2` 级联嵌套细化 + 互易 DWR（$A^T=A$ 跳过粗网 `p=2` LU、零额外伴随 LU，`extra_adjoint_lu_count = 0`，严格 `bilin_dot` + Rust NVB，相对均匀细网 `p=2` 提速 **`2.47–2.72×`**、DOF 降 **`-73.4%`**，`max|dS| = 0.0211` 较粗网 `0.0821` 降误差 `3.89×`）、精确仿射 `r×r` Gram/QR 全阶残差认证（`200f` 耗时 `15.90 ms` vs SpMM `328.95 ms` 提速 **`20.69×`**，误差 `2.87e-12 < 1e-11`）+ Loewner/无源违约选锚 + 5 频点预探测固定拓扑 `prefix_v_real` 前缀复用（带状线提速 **`2.54×`** `0/4` 分解；`[V(p0),V(p1)]` 档案 `70%` 命中 `1/4` 分解；高介电硅频偏过期前缀自动丢弃由 `5.45×` 慢化降至 `1.13×`）、零额外求解互易伴随区域敏感度归因排序（`12` 区域 `89.06 ms`、求和一致性 `5.60e-14`、5 点 FD `3.64e-8`）、高 Q 复频人工阻尼同伦退火（一致阻尼梯度 + 严格退火至 `alpha = 0` + 实频 Poynting 终审 `7.63e-13`，`|S11|^2: 0.7308 → 0.2417`）、2.5D 连续几何 DRC + Rust ALE-CBF 雅可比护栏（`det_ratio >= 0.25`）、`±15 µm` 3 角点刻蚀极小极大与 3 份独立重建网格终验（`0.9702 → 0.9683`，输出 `corner_manifest.json`），以及 `solver_hints.json` 锚点热启与宽窗 FSI 早杀全量接入 CLI/MCP/`sweep_engine.py`。
- **板级 2.5D 三棱柱 FEM、双面 GSTC 薄铜、Ruiz `c32`/`c64` GMRES-IR 与 Schur 热盒（`prism_2p5d.rs`、`gstc_thin_copper.rs`、`csc_ruiz.rs`、`schur_hotbox.rs`、`prism_board_solver.py`，`T01`–`T10`）**：跨层 2D Snap-Rounding（`2 µm` 容差自动吸附 `0.8 µm` 错位，最小角 `22.74° >= 22°`，`q = 1.8` 铜边几何加密）共形挤出 `(p_xy=2, p_z=1)`/`(p_xy=2, p_z=2)` 三棱柱与精确裂隙流形离散 de Rham（`2.19e-16`）；`1e-3 Hz..100 GHz` 零抵消奇偶解耦双面 GSTC 与非对称因果 Huray 粗糙度（`1.99e-14`）；严格上三角复对称 CSC（`||A - A^T||_inf == 0.0`）+ 对称 Ruiz 均衡 + `c32`/`c64` GMRES-IR（`cond = 1.06e22` 仅 `1` 步达 `3.13e-25`）；解析相位误差 `0.157%`（带状线）/ `0.255%`（WR-90，均 `< 0.3%`）；零额外求解缓冲层精确复对称梯度（`3.65e-8` vs 5 点中心差分）；Woodbury（`1.43e-14`）与 `mkl_pardiso_iparm35`/`faer_sparse_schur` 热盒（`<= 3.71e-14`）；`0 Hz..20 GHz` Djordjevic-Sarkar（`f_a = 1 kHz`）DC 锚点实正交 Krylov（仅 `6` 次分解、`201` 频点在线 `31.8 ms`、未锚中点误差 `2.98e-14`）；在线复坡印廷能量守恒自检（`7.17e-15`，`poynting_audit.json`，可捕获薄 PML 泄漏 `0.185`）；以及显式可选半尺寸哈密顿认证无源一阶 `G-C` SPICE `.subckt` 导出（拟合 `1.01%`、`0` 违约、`max_sv = 0.9963`，非线性二极管瞬态稳定，绝不修改 `.sNp`）。全量接入 `rfauto-helm solve-board`、MCP `helm_solve_board` 与 `sweep_engine.py`（`prism_krylov`）。
- **Kirby-Logg 参考张量 `p=2` 收缩与 9 标量非互易纯 Rust 组装核（`assembly_p2.rs`、`curved_p2.rs`、`surface_asm.rs`）**：L1 常驻参考张量（`T_mass` `6×210`、`T_curl` `6×105`，并完整支持 9 标量非对称复 $3\times 3$ 张量，误差 `<= 5.43e-16`）、栈数组零堆分配与运行期 AVX-512/AVX2+FMA/NEON 分发，在 `1,728` 四面体 / `12,304` DOFs 上相对 Python 36 点 Duffy 黄金参考提速 **59.2×**（`18.29 ms` MT vs `1082.19 ms`，`<= 1e-13`）；配套解析 6 标量 3D `p=2` 形状导数、24 点 6 阶正权曲面等参四面体（提速 `21.3×`，圆柱腔 `TM010` 误差骤降 `155.0×`），以及 3D 表面质量矩阵、2D 波端口模态右端项（**57.2×**）、7 点 Dunavant 惠更斯电流提取（**168.2×**）与 4 点 Keast EPR（**3,103.5×**）纯 Rust 卸载。
- **自主净室射频网格器（`rf_mesher.rs`）与纯标准库 GDSII/OASIS/KiCad CLI 直通（`io/layout_importers.py`）**：零 GPL 纯 Rust 网格融合 `spade = "2.15"`（`MIT OR Apache-2.0`）2D CDT + Ruppert 与 Dompierre 三棱柱拆 3 四面体挤出，原生支持镜面对称波导/膜片腔、`17–35 µm` 薄铜多层微带/SISL + 45° 斜切 `TracePoly` + `CircularAntipad` + 16 边形圆柱 `ViaCyl`、CFD 蝶形 O-Grid 同轴（`max|S11|=-65.56 dB`、`min|S21|=1.000000`）与 10 GHz 3D 矩形微带贴片天线（`min|S11|=-28.14 dB`、`f0` 与 Balanis 偏差 `4–5%` 且网格加密单调收敛、`D0=7.16–7.90 dBi @ 0°` + 4×4 波束扫描）。层次化 GDSII、SEMI P39 OASIS 子集与 KiCad `.kicad_pcb` 已直通 `rfauto-helm mesh-gen --layout-file` 与 `solve-geom --layout-file`。任意复杂 3D STEP/IGES 机械 CAD 仍通过外部 Gmsh v4.1 `.msh`（`rfauto-helm solve-mesh`）接入。
- **全矢量 RWG FE-BI ACA/$\mathcal{H}^2$、大规模稀疏求解与 `pardiso_64` + OOC**：Rust `rayon` Wilton/Duffy RWG FE-BI（`febi_aca.rs`、`bc_kind="febi"`）将 10 GHz 贴片天线空气盒四面体砍掉 **`63.4%`**、总自由度降低 **`56.9%`**（`60,706 -> 26,174`，`D0=6.36 dBi @ 0°`）；双通道二阶 Robin ORAS-DDM + GenEO（`oras_ddm.rs`）实测 **`324,800` DOFs 耗时 `9.15 s`、峰值 RSS `3.56 GB`**；稀疏 CORK/FEAST 在 `< 0.5 s` 内求解 `100,000` DOF 色散腔；`iSAM2` 脏子树消元树单子域更新提速 **`24.3×`**（`4.66e-15`）；动态 64 位 `pardiso_64`（`i64`）+ 核外 OOC（`iparm[59]=2`，`<= 5.70e-16`）缺 MKL 时自动无痛回退纯 Rust `faer`（`<= 4.09e-16`）。
- **调和 PDE ALE 伴随、因果色散/粗糙度 SIBC、双向电-热-ALE 与刻蚀鲁棒拓扑**：`harmonic_ale.py` 在 Rust ALE-CBF（`min_det >= 0.25`）与铁律 8 守护下复用不变 CSR/CSC 符号 LU（`symbolic_reuses > 0`），精确计算非共轭双线性 `p=2` 形状伴随（`1.57e-8` vs FD，含无条件非互易 $A^T Y = C$ 守卫）；`fem/materials.py` 将 4 类因果色散模型（`Djordjevic-Sarkar`、`Debye`、`Lorentz`、`Drude`）与 64 层严格正实 `GradientRoughnessConductor` / `CausalHurayConductor` SIBC 直接接入 3D 扫频（`sigma_max <= 0.980034`）；`electro_thermal.py` 实现双向 3D 电-热-ALE + Robin/瞬态/辐射/CHT（`100 W` WR-90 `dT=+8.94 °C`、`df0=+0.394 MHz`）；`diff_pixel_schur.py` 实现 `±15 µm` 三场刻蚀鲁棒拓扑优化（`9.61e-7` 伴随、`DRC=True`）。
- **内置射频原型、统一 `sweep_engine.py`、原子 `.rfjit.op` 缓存与中性交换包**：内置 3D/2.5D 原型（`rect_waveguide_iris`、`multilayer_microstrip`、`coax_ogrid`、`patch_antenna`、`layout_ir`、`floquet_unit_cell`），2 路统一扫频调度插件（`febi`、`prism_krylov`）配合核心 `run_frequency_sweep`，多进程原子 LRU `.rfjit.op` 伴随缓存（`rfjit_cache.py`，热命中 `43.29 ms`），可选零 LLM stdio MCP 服务（`rfauto-helm mcp --profile {full,compact}`，13 全量 / 5 精简工具含 `helm_solve_hb`、`helm_load_pull`、`helm_extract_poles_q`、`helm_mesh_gen`、`helm_solve_geom`、`helm_verify_cam_equiv`、`helm_deembed`），以及带 SHA-256 校验的 `.rfpack.zip`（`manifest.schema_version = "1.0"`，17 项已注册载荷，含 `poynting_audit.json`、`hb_receipt.json`、`load_pull_receipt.json` 与 `layout_ports.json`）与 `AccuracyCertificate`（`schema_version = "3.0"`）。

## 快速开始

```bash
# 0. 从 GitHub Release 预编译 wheel 或源码安装（永不发布至 PyPI）
# pip install https://github.com/geer1895/rfauto-helm/releases/download/v2.17.0/rfauto_helm-2.17.0-cp311-abi3-win_amd64.whl
# x86_64 CPU 强烈建议安装 Intel oneMKL（3D p=2 提速 2x-6x、60k+ DOF 可达 9.4x、内存降 3x-6x，对比默认纯 Rust faer_sparse；极小 <5k DOF 有约 1.9 s MKL 加载税）。
# Windows（mkl_rt.3.dll）与 Linux（libmkl_rt.so.3）均自动探测：
# pip install "rfauto-helm[cpu-mkl] @ https://github.com/geer1895/rfauto-helm/releases/download/v2.17.0/rfauto_helm-2.17.0-cp311-abi3-win_amd64.whl"
# pip install "rfauto-helm[cpu-mkl] @ git+https://github.com/geer1895/rfauto-helm.git@v2.17.0"
# 可选 NVIDIA CUDA GPU（nvmath-python cuDSS 稀疏直解；用 `rfauto-helm info --json` 核验当前实际后端）：
# pip install "rfauto-helm[gpu] @ git+https://github.com/geer1895/rfauto-helm.git@v2.17.0"
# 或本地编译 Rust 核心扩展（可移植 CPU 栈，零 OpenMP）
maturin develop --release

# 3D 基函数阶数与对齐 HFSS 建议：
#   --order 1      快速粗预估（仅一阶 Whitney 棱边元；谐振贴片误差大）
#   --order mixed  按需真混合 p=1/p=2 组装（别名 --hybrid-hp；介质/端口保留 p=2，远场空气仅 p=1）
#   --order 2      全二阶签核（默认）；对齐 HFSS 建议搭配 --max-delta-s 0.02 --renorm-ohm 50
#   注：patch_antenna 默认 enclosure_kind='abc'（f0 比 'febi' 约高 2%）；--adjoint / AMR 耗时与内存显著增加
#   （例如 4 轮贴片 AMR：[cpu-mkl] 约 46 s / 4.1 GB，纯 faer_sparse 可超 50 GB RAM）。

# 1. 探测硬件/后端、查看插件、导出 --spec JSON Schema 并运行内置自检
rfauto-helm info --json
rfauto-helm plugins --json
rfauto-helm schema --target all
rfauto-helm self-test --json

# 2. 板级 2.5D 三棱柱扫频（wheel 空目录下也可直接回退到包内内置示例模板）
rfauto-helm solve-board --case stripline_50ohm --f-start 0 --f-stop 20e9 --n-freqs 51 --out board.s2p --poynting-out poynting_audit.json --spice-out board.subckt --adjoint --deterministic --rfpack board.rfpack.zip --json
rfauto-helm solve-board --spec examples/specs/board_microstrip_min.json --f-start 0 --f-stop 10e9 --n-freqs 11 --json
# 如有自有 KiCad PCB 与器件 .s2p：
# rfauto-helm solve-board --layout-file board.kicad_pcb --smd-bind C1=cap.s2p --smd-bind L1=3.3nH --smd-tune --adjoint --sensitivity-map sens.json --emit-layout-patch patch.json --f-start 0 --f-stop 6e9 --n-freqs 11 --ports-out layout_ports.json --rfpack board.rfpack.zip --json

# 3. 净室多端口分块谐波平衡（--pin-sweep 与 --load-pull 为独立模式，不可同用）
# 功率扫描 + 双音 + 伴随梯度：
rfauto-helm solve-hb --case hemt_pa_match --f0-ghz 3.5 --n-harmonics 5 --pin-dbm 6.0 --rth-k-per-w 25 --t-amb-c 27 --cth 1e-7 --pin-sweep -16:18:4 --two-tone-df-mhz 10 --adjoint --rfpack hb.rfpack.zip --json
# 史密斯圆图 Load-Pull + HTML 报告（自动计算切线伴随灵敏度）：
rfauto-helm solve-hb --case hemt_pa_match --f0-ghz 3.5 --n-harmonics 5 --pin-dbm 6.0 --rth-k-per-w 25 --t-amb-c 27 --cth 1e-7 --two-tone-df-mhz 10 --load-pull --report load_pull.html --rfpack hb_lp.rfpack.zip --json
# 或加载内置最小自定义 Y_EM 模板：
rfauto-helm solve-hb --spec examples/specs/hb_diode_min.json --json

# 4. 生成净室 3D 射频网格或端到端求解 3D 几何 / 10 GHz 贴片天线
rfauto-helm mesh-gen --archetype coax_ogrid --out coax.msh --quality-out qa.json --json
rfauto-helm solve-geom --spec examples/specs/geom_waveguide_min.json --n-freqs 9 --json
rfauto-helm solve-geom --archetype patch_antenna --n-freqs 21 --out patch.s1p --farfield ff.json --rfpack patch.rfpack.zip --json
# 需要精确 ALE 灵敏度时再加 --adjoint --gradients-out g.json（建议搭配 [cpu-mkl]）。
# 如有自有版图 / CAM 目录：
# rfauto-helm mesh-gen --layout-file board.kicad_pcb --out board.msh --quality-out board_qa.json --json
# rfauto-helm cam-equiv board.kicad_pcb cam_gerber_dir/ --tol-hausdorff-um 5.0 --out equiv.json --json

# 5. 执行 101 频点高 Q 扫频，或用稀疏 CORK/FEAST 提取复特征频率与无载 Q_u
rfauto-helm benchmark --case cavity_2p5d --n-freqs 101 --out out.s2p --report report.html --adjoint --gradients-out gradients.json --rfpack bundle.rfpack.zip --json
rfauto-helm eigen --case cavity_2p5d --f-start 8.2e9 --f-stop 12.4e9 --n-modes 4 --method cork --out eigen.json --json

# 6. 求解外部 Gmsh v4.1 网格、生成角点扫描或逐端口相位去嵌
rfauto-helm solve-mesh model.msh --ports ports.json --f-start 8.2e9 --f-stop 12.4e9 --n-freqs 21 --out mesh.s2p --json
rfauto-helm corners --case wr90_3d_fem --n-corners 5 --sigma-frac 0.02 --out-dir corners_out --json
rfauto-helm deembed out.s2p --delay-ps 12.5 --out out_deembed.s2p --json

# 7. 运行 60 秒公开擂台基准、进程外沙盒或硬件/插件探测
python examples/public_arena_60s.py
python examples/oop_benchmark_runner.py --case cavity_2p5d --n-freqs 101
rfauto-helm info --json
rfauto-helm plugins --json

# 可选：从 GitHub 安装物理裁判 rfauto-contract（未发布至 PyPI）
# pip install "rfauto-contract @ git+https://github.com/geer1895/rfauto-contract.git@v1.9.1"
```

## 文档索引
- [核心架构与技术细节概览](docs/TECHNICAL_OVERVIEW_zh.md)（[English](docs/TECHNICAL_OVERVIEW.md)）
- [架构总览](docs/ARCHITECTURE.md)
- [数学规范](docs/MATHEMATICAL_SPEC.md)
- [物理保真度与已知局限](docs/FIDELITY.md)
- [进程外基准沙盒规范](docs/BENCHMARKS_HARNESS_SPEC.md)
- [更新日志](CHANGELOG.md) · [参与贡献](CONTRIBUTING.md) · [安全策略](SECURITY.md) · [第三方许可证](THIRD_PARTY_LICENSES.md)

## 更新日志

更新日志：`rfauto-helm v2.17.0`（Cargo `2.17.0`）交付 Agent-Native 真金加固（Rust 线程预算、`limits.py`、原子 LRU `.rfjit.op`、`--dry-run`、`batch-eval --stream-ndjson`、5 工具精简 MCP、`--close-to-contract`、`loss_waterfall`、`model_validity`、`--worst-case-corner`、`--baseline`）、v3.4 物理可信修复（`H1–H5`、`X1/X2`、`Gold-7`）以及 RX 9070 XT Round 2/3 与 Route B STRUMPACK 修复（干净 wheel 打包、内置 specs 回退、FE-BI/board `--backend`、TE `--renorm-ohm`、按需 `--order 1|mixed|2`、Windows 核数、Linux `libmkl_rt.so.3`、`STRUMPACK_disable_gpu`、默认 `none`/`complex128`、IR 尾部残差刷新与 1 基 `ir_iters`、`libstrumpack.so.8.1` 以及 `mkl_pardiso` 优先于 `strumpack_rocm`）。当前版本：`v2.17.0`（`77` 项 PyO3 导出：`70` 函数 + `7` 类；`19` 项插件 `5+14`；`13` 全量 / `5` 精简 MCP 工具；`cargo test 62/62`、`pytest 351/351`）。
