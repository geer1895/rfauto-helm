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

- **3D 节点 DGTD + 多速率 LTS、电大尺寸 SBR-PO + UTD 与目标导向非共轭 `hp`-DWR AMR（`v3.3.0`）**：`crates/helm_core/src/dgtd_lts.rs` 与 `timedomain/dgtd_lts.py` 新增纯 Rust `rayon` 3D `p=1/p=2` 节点 DGTD（Hesthaven–Warburton Eq. 10.5 迎风通量对照 FP64 黄金误差 `rhs=2.11e-16`、`LSERK4=2.02e-16`；PEC 腔 600 步能量单调不增 `1.000000000000`、`f101` 误差 `0.087%`；`2.62:1` 两级 LTS 误差 `2.18e-5` 且粗单元 RHS 减半 `50.0%`；WR-90 单次宽带脉冲 `8.2–12.4 GHz` 误差 `max|dS|=0.00356`、`max_sv=1.000338` 零钳位）；`radiation/sbr_po_utd.py` 实现净室 AABB BVH 多跳 SBR-PO + Gordon PO + 介质天线罩 Fresnel（`6λ` 平板与 `5λ×4λ` 90° 二面角误差 `0.0000 dB`，二面角 2 跳较 1 跳 PO 高 `+40.03 dB`）及 Kouyoumjian–Pathak (1974) UTD（$F(X)$ 对照数值积分 `7.53e-15`，ISB/RSB 总场连续跳变仅 `5.66e-5`–`9.97e-4`），并强制附带诚实 `asymptotic_validity` 边界报告；`crates/helm_core/src/dwr_hp_amr.rs` 与 `fem/dwr_hp_amr.py` 实现严格非共轭双线性 `hp`-DWR 自适应加密（零 `.vdot`、严格求解 $A^T z = c$，对照 FP64 黄金 `2.08e-16`，在 10 GHz WR-90 膜片腔以 `3.09×` 更少自由度超越均匀 `p=1` 加密，叠加曲面 P2 重投影 `n_invalid_curved_tets=0` 并直出 `.rfpack.zip` `mesh_quality.json`）。
- **低温超导量子 EPR/BBQ 与纯 Rust `rayon` 3D Q3D / PDN / IR-Drop（`v3.2.0`）**：`quantum/superconducting_epr.py` 实现 BCS/Mattis–Bardeen 表面阻抗与动态电感（内置 `Al`/`Nb`/`Ta`/`NbTiN`，$T\to 0^+$ 极限 `0.00` 误差，借助无溢出 `k0e` 严格无源 $\text{Re}(Z_s)\ge 0$）、三界面 `MS`/`MA`/`SA` TLS 参与比（直连 3D `p=2` FEM 或解析 CPW 边界连续性，`sum_p=1.0`、`Q_TLS=1.35e6`、`T1_TLS=42.97 µs`）及 Minev/Nigg EPR-BBQ 约瑟夫森 Kerr、非谐性（单模 Transmon `|\alpha|=E_C/h` 误差 `2.35e-16`）、Purcell `T1` 与 `n_crit` 并导出 §15.1 `quantum_epr.json`；`crates/helm_core/src/q3d_pdn.rs` 与 `sipi/q3d_pdn.py` 新增净室 Wilton (1984) 伽辽金 3D 面板 BEM RLCG（对照 FP64 黄金误差 `<= 1.01e-15`，支持精确镜像地平面，耦合微带 `Z0=53.22 Ω`）、零原子加 2D P1 直流 IR-Drop（1D 铜带解析误差 `4.69e-15`）及宽带去耦 PDN，导出严格无源 2 端口 Shunt-Thru `.s2p`（`max_sv=1.000000000000`）与 §15.1 `pdn_signoff.json`。
- **3D `P2` 热-力结构 FEA、瞬态/辐射/CHT 传热与真空微放电 / 巴申电晕评估（`v3.1.0`）**：`crates/helm_core/src/thermo_elastic_p2.rs` 与 `multiphysics/thermo_elastic_p2.py` 实现零原子加纯 Rust `rayon` 10 节点 `P2` 11 点 Keast 线性热-弹性刚度/热载荷组装与 Cauchy/von Mises 应力评估（相对纯 NumPy Voigt `B^T D B` FP64 黄金参考误差 `<= 1.67e-15`）、精确 6 自由度增广刚体消除（自由热膨胀残余应力仅 `2.18e-12 MPa`，单轴 `2.65e-15`，静水压 `0.00`）、面积加权 `surface_rms_um` 及 §15.1 `multiphysics_stress.json`；`multiphysics/electro_thermal.py` 扩展后向欧拉瞬态传热（误差 `2.29e-3`）、非线性 Stefan–Boltzmann 辐射传热（`6` 步 Newton 收敛）与 CHT 共轭传热回调（`cht_flux_hook`），并默认启用 `ElectroThermalCoupler(use_3d_p2_fea=True)`；`multiphysics/multipactor.py` 落地 Vaughan (1989) 6 金属 SEY（含低 SEY `titanium_nitride`）、3D `p=2` 峰值电场提取、Hatch–Williams/Woo 真空微放电与巴申气体电晕（`air` `pd_min=0.5668 Torr·cm / V_min=327.01 V`，`< 0 dB` 诚实报 `HARD_VIOLATION` 零钳位）并直出 §15.1 `.rfpack.zip` `multipactor_margin.json`。
- **`MaterialSpec` 色散库、Gradient 粗糙度 SIBC 贯通与 6 链路全链非共轭伴随（`v3.0.0a1`）**：`fem/materials.py`、`fem/operators/dispersive.py` 与 `fem/mesh_solver_3d.py` 将 4 类因果色散模型（`Djordjevic-Sarkar`、`Debye`、`Lorentz`、`Drude`）与 64 层严格正实 Gold-Helmreich `GradientRoughnessConductor` / `CausalHurayConductor` SIBC 直接接入半仿射 3D 组装，配套 `validate_material_passivity_causality` 严审无源因果（零钳位；4 类色散 3D 扫频 `sigma_max <= 0.980034`，Gradient 粗糙度 3D 插损随 `0/0.5/1.5 µm` 单调递增 `0.00174 -> 0.00278 -> 0.00553 dB`）；`solver/full_chain_adjoint.py` 补齐 6 条非共轭转置伴随链路（端口 `dB`/`dC`/`dD`、曲面 `P2` 与非对称 `p=3` 静凝聚含 Polder 铁氧体、Gradient/Huray SIBC、7 点 Dunavant 惠更斯远场方向性、稳态耦合电-热热点、以及零有限差分雅可比的单/多端口解析转换矩阵谐波平衡），全部对照中心有限差分精度达 `1.98e-11`–`9.14e-8`（严禁 `.vdot(` 与 $A^H$）。
- **3D `p=2` 驱动式 `floquet_port`、TFSF 散射 RCS 与 3D RWG 特征模分析（`v2.9.0`）**：`fem/floquet_port_3d.py` 与升级后的 `fem/floquet_dispersion_3d.py` 实现无共轭 `p=2` 主从 Bloch 周期投影 `P(-k_t)^T A P(+k_t)`（严格保持介质损耗，斜入射下满足 $A_{\text{red}}(\mathbf{k}_t)^T = A_{\text{red}}(-\mathbf{k}_t)$）与 7 点 Dunavant `TE_{mn}/TM_{mn}` Floquet 驱动端口（10 GHz 有耗介质板正/斜入射及双端口反射/透射相对解析 Fresnel 误差 `1.06e-4`–`6.22e-4`；接地 `eps_r=10.2` 周期阵列准确检出 `TM_0` 扫描盲区角 `33.162°` 与解析值 `33.162°` 吻合、`|S00|=0.9601 <= 1.0` 且反射相位摆动 `74.7°`；有耗 `p=2` 复色散 `Q=50.005`），并实现精确背景相减离散 TFSF 平面波散射（空背景泄漏 `2.29e-13`，7 点 Dunavant 惠更斯 PEC 板/立方体双站与单站 RCS）；新增纯 Rust `rayon` `crates/helm_core/src/rwg_cma.rs` 与 `radiation/rwg_cma.py` 特征模分析（复对称 RWG EFIE 对照 FP64 黄金参考误差 `2.50e-16`、对称误差 `0.0`、零 `.vdot(`；基于良态导纳算子 `Z^{-1} R` 的特征求解器避免截断秩亏 `R`，30×4 mm 半波 PEC 条实测 `f0=4.4504 GHz`、`MS_1=0.999984`、`R`-正交误差 `2.70e-14`，匈牙利去跳支跟踪 `min_corr=0.999928`–`0.999967`）。
- **全 9 标量非互易与双各向异性纯 Rust 组装核与真 3D 铁氧体环行器（`v2.8.0`）**：`assembly_p2.rs`（`T_mass[9][400]`、`T_curl[9][196]`、`T_cross_ce[9][280]`）、`curved_p2.rs`（11 点 Keast）与 `nedelec_p3.rs`（非对称 $6\times 6$ 内部气泡静凝聚 $A_{cc} = A_{ee} - A_{ei} A_{ii}^{-1} A_{ie}$ 且 $A_{ei} \ne A_{ie}^T$）全面支持任意 $3\times 3$ 复张量 $\bar{\bar{\varepsilon}}$、Polder 铁氧体 $\bar{\bar{\mu}}^{-1}$ 及手性 Pasteur / Tellegen $\bar{\bar{\xi}}, \bar{\bar{\zeta}}$（对照 FP64 黄金参考误差 `<= 5.43e-16`），并保持既有 6 标量对称快速路径位兼容。无条件 $\|A - A^T\|_F / \|A\|_F > 10^{-12}$ 检测强制关闭互易捷径并显式求解非共轭转置伴随 $A^T Y = C$（`solver/adjoint.py`，严禁 `.vdot(` 与 $A^H$），在 10 GHz 商用 G-1210 Al-YIG 真 3D `p=2` 铁氧体 Y 结环行器上实测正向 `S21 = -0.07 dB`、反向隔离 `-26.01 dB`、严格无源 `sigma_max = 0.997065 <= 1.0`、`-H0` 反转转置精度 `9.95e-15`、转置伴随对照 FD 误差 `<= 1.29e-9`（错误互易捷径误差达 `0.95`–`1.55`）。
- **净室格式无关稀疏张量 IR（`sparse_tensor_ir.rs`, `v2.2.0`）与 Mosaic 代价模型算子绑定器（`hardware/mosaic_binder.py`）**：借鉴 TACO 思想实现无损 `CSR`/`BCSR`/`SELL-C-σ` 存储与确定性自动切换（不规则 `p=2` FEM 上 `SELL-C-σ` 零填充仅 `6.98%`，SpMV/SpMM/非共轭双线性缩并 $u^T A v$ 相对 FP64 黄金参考误差 `<= 5.62e-16`），配合屋顶线代价模型注册表绑定器（强制拦截 21 项数值红牌、超 `2.14e9 nnz` 自动切 `i64`、内存吃紧自动切 OOC）、统一 `sweep_engine.py` 6 路扫频调度中心（`direct_anchor`/`febi`/`oras_ddm`/`ams`/`p3_static_cond`/`ephi_low_freq`），以及动态 64 位 `pardiso_64`（`i64`）+ 核外 OOC（`iparm[59]=0/1/2`）分解桥接（`mkl_bridge.rs`，IC/OOC 与严格非共轭转置 $A^T$ 误差 `<= 5.70e-16`，缺 MKL 自动无痛回退纯 Rust `faer`）。
- **Kirby-Logg 参考张量收缩与 `rayon` 纯 Rust 卸载核（`v1.1.0–v2.2.0`）**：L1 常驻参考张量 `T_mass`（`6×210`）与 `T_curl`（`6×105`，利用 6 个梯度边基函数零旋度特性），每单元仅与 6 个对称度量标量收缩并结合跨单元 SIMD 打包（运行期 AVX-512/AVX2+FMA/NEON 分发），相对 Python 36 点 Duffy 黄金参考实测提速 **59.2×**（误差 `<= 1e-13`）；同步落地解析 6 标量 3D `p=2` 形状导数、单遍融合 SymCSR 双门控核（`simd_kernels.rs`）、`surface_asm.rs` 中的 3D 表面质量矩阵 / 2D 波端口模态右端项（**57.2×**，`2.81e-16`）/ 7 点 Dunavant 惠更斯电流提取（**168.2×**，`1.77e-15`）/ 4 点 Keast EPR（**3,103.5×**，`3.04e-16`）、**11 点 Keast 曲面二阶等参四面体体/面组装（`curved_p2.rs`，`21.3×`，圆柱腔 `TM010` 几何误差降低 `155.0×`）**、**任意 `tagged_mesh` 低频混合 `E-phi` `C_eps`（`ephi_asm.rs`）**、**`P1` Robin 对流边界核（`thermal_cpu.rs`）**、**无 GIL 的 `rayon` 并行 ORAS 子域池（`OrasSubdomainPool`）与复数对称 Gauss-Seidel 平滑核（`oras_ddm.rs`）**、**全矢量 Wilton (1984)/Duffy 奇异 RWG EFIE/MFIE + `rayon` 八叉树 ACA/$\mathcal{H}^2$ 核（`febi_aca.rs`，与 FP64 黄金参考误差 `8.82e-16` / `3.18e-16`，复对称性 `<= 4.53e-16`）**，以及 **无 GIL Rust `rayon` 分层 `p=3` 44 自由度静态凝聚核（`nedelec_p3.rs`，提速 `11.6×`、误差 `6.61e-16`，配合共形 `hp` `p=1/2/3` 与 2D `p=3` 波端口 `27.6×` 精度提升）**。
- **自主净室射频网格器（`rf_mesher.rs`、`tet_wild_3d.rs`、`aniso_remesh_3d.rs`、`curved_snap.rs`、`mixed_hcurl.rs`，零 GPL/LGPL/MPL）与全格式版图导入（`v1.1.0–v2.6.0`）**：集成纯 Rust `spade` 2D CDT + Dompierre 挤出、**`tet_wild_3d.rs`**（Van Oosterom-Strackee GWN `<= 5.33e-15` 与浮点包络贴合，水密/缺面自交/多材料复合域全 `n_inverted=0, n_hanging_nodes=0`）、**`aniso_remesh_3d.rs`**（3×3 SPD 度量校验、对数-欧氏插值、防抵消 `L_M(e)` 误差 `2.84e-16` 与分裂/塌缩/2-3 翻转/松弛循环，20:1 边界层收敛且 `n_inverted=0, n_hanging_nodes=0`）、**`curved_snap.rs`**（圆柱/球面/环面端点匹配 P2 边中点投影 + Winslow 扩散 + Log-Barrier 解缠 + 安全回退，确保全部 11 个 Keast 积分点 $\det(J) > 0$ 且误差 `3.08e-15`，直通 `curved_p2.rs` 无源求解 `sigma_max=0.999698`），以及 **`mixed_hcurl.rs`**（Tet + Hex + Prism + Pyramid 四类一阶共形 $H(\text{curl})$ 组装误差 `<= 2.38e-15`、精确复对称 `0.0`，在 `17 µm` 薄铜微带基准上相对纯 Tet 削减 `-46.4%` 自由度、降低最大纵横比 `145.3 -> 117.6` 并改善条件数 `2.72×`）；配套纯 stdlib 层次化 GDSII、SEMI P39 OASIS 子集及深度守卫 KiCad `.kicad_pcb` S-expr AST 与 7 类可微 SDF/CSG 原语（`param_deriv` `5.66e-13`）。任意复杂 3D STEP/IGES 机械 CAD 仍通过外部 Gmsh v4.1 `.msh` 接口接入。
- **PEC/PMC 奇偶模自动对称折叠**：即使端口激励完全非对称，只要几何与材料满足 1/2/3 个镜面对称面，即可拆成解耦子问题并行求解再精确叠加。
- **运行期后端、GPU 生产闭环与 Ozaki-II FP64 自动路由**：自动按 `cuDSS`（可选 GPU，真实透传 `ozaki2_fp64_emulation` / `hybrid_memory_mode` / `matching_algorithm` 与常驻 `CuDSSSymbolicPool`）→ `ROCm`（缓存 GPU CSR 拓扑与因子复用）→ `MKL PARDISO`（可选 CPU Pro）→ 纯 Rust `faer_sparse` → `SciPy SuperLU` 调度，并配备 NVIDIA Warp `p=2` Kirby-Logg `STRICT` SoA GPU 核 + CUDA Graph（透明 CPU 回退精度 `1.82e-15`），在运行期/CI 显式拉黑有损 FP8/INT8 LU、高 Q/外层 FP64 中的 Gauss 3M 复乘及稀疏 FEM 循环内的 laser-omega / AlphaEvolve 48-mult。

## 5. 调和 ALE 精确伴随、ACA FE-BI 与 33 项插件分层

- **调和 PDE ALE 与精确 `p=2` 形状伴随（`harmonic_ale.py`、`geometric_adjoint.py`）**：基于反体积刚化离散拉普拉斯方程 `L_harm u = 0` 生成平滑线性形变模态 `V_k = dv/dtheta_k`，由 Rust ALE-CBF（`min_det_ratio >= 0.25`）与铁律 8 规范拉回不变性守护，跨几何步复用不变 CSR/CSC 符号 LU（`symbolic_reuses > 0`），结合解析 6 标量 Rust 导数以非共轭双线性公式计算 `dS/dtheta = -Y^T (dA/dtheta) X`（有损膜片腔相对有限差分误差 `1.57e-8`）。未支持算例诚实标注，绝不以 `dS/df` 冒充参数导数。
- **全矢量 RWG FE-BI ACA/$\mathcal{H}^2$ 与 `±15 µm` 刻蚀鲁棒拓扑优化（`febi_aca.rs`、`febi_aca.py`、`diff_pixel_schur.py`）**：将全矢量 RWG/Nédélec EFIE/CFIE 边界积分通过 `bc_kind="febi"` 耦合进 3D `p=2` FEM，使 10 GHz 微带贴片天线空气盒四面体砍掉 `63.4%`、总自由度降低 `56.9%`（`60,706 -> 26,174`，ACA 压缩 `2.38×`，`f0=9.400 GHz`、`min|S11|=-22.80 dB`、`D0=6.36 dBi @ 0°`）；光子学三场（`-15 / 0 / +15 µm`）侵蚀-膨胀极小极大拓扑优化叠加 CBF 最小线宽/DRC 硬约束，非共轭伴随误差达 `9.61e-7` 并三工艺角全通过（`DRC=True`，严格无源）。
- **6 通用默认开 + 27 专属按需开与大规模稀疏算法突破（`v1.3.0–v2.0.0-rc.1`）**：6 项无损/带兜底的通用加速默认开启；27 项特定场景扩展默认严格关闭按需开启，包括协调 3D Red-Green AMR、Rust `rayon` `p=3` 静凝聚 + 共形 `hp`（`p=1/2/3`）+ 2D `p=3` 波端口、Rust 11 点 Keast 曲面 10 节点四面体（`curved_geometry=True`）、稀疏隐式 Krylov-CORK 与围道积分 FEAST（`10 万` DOF 仅 `< 0.5 s`，$f_0$/$Q_u$ 精度 `< 1e-6`）、真 `p=2` 分层 Hiptmair-Xu AMS + 纯代数聚合 AMG 接入 `block_gcro_dr_solve`（`preconditioner="ams_p2"`）、真双通道二阶 Robin ORAS-DDM + GenEO 粗空间（`324.8k` DOF 仅 `9.15 s`、峰值 RSS `3.56 GB`）、`iSAM2` 脏子树消元树局部重分析（提速 **`24.3×`**，误差 `4.66e-15`）、确定性 `rf_mesher.rs` GSM 砖缓存与磁盘持久化 `RadixOperatorTree`、迭代式 `ParametricMorphSession`、任意 `tagged_mesh` `E-phi` + AL-Schur、双向 3D 电-热-ALE（`thermal_drift.json`）、零泄漏常驻 `PDSessionPool`（`297.6×`）、耦合全矢量 RWG FE-BI（`bc_kind="febi"`）、可微 SDF/CSG 网格化、`±15 µm` 刻蚀鲁棒拓扑优化、多端口解析转换矩阵谐波平衡（`1.13e-10` 解析雅可比，零有限差分）、Grivet-Talocia 哈密顿特征值微扰无源化与纯二端 Foster RLGC `.subckt` 综合（严格仅限 opt-in SPICE 导出，绝不篡改 `.sNp`），以及试验性 FP64 笼中可学习预条件器与 SPD 各向异性网格度量（默认禁用，诚实红牌基准见 [`LEARNED_PRECOND_BENCHMARK.md`](LEARNED_PRECOND_BENCHMARK.md)）。

## 6. 设计边界与诚实性承诺

- 导出为**原始物理 S 参数**，绝不静默做无源强制或互易修正。
- 每次求解均附带冻结的 `AccuracyCertificate`（`schema_version: "3.0"`），并遵守 `#314` `measured_mask` 部分激励纪律；中性 `.rfpack.zip v3` 包完整注册 24 项可选载荷键并严格保持 `manifest.schema_version = "1.0"`。
- 发布版本严格对齐 Python（`3.3.0`）与 Cargo（`3.3.0`），并在 `rfauto-helm self-test --json` 中自动核验两端一致性。
- 始终保持**纯确定性全波物理求解器**定位（不退化为黑盒正向代理、零大模型运行期依赖、零 GPL/AGPL 代码）。
