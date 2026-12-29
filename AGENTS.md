# AGENTS.md — rfauto-helm 架构宪法与工程铁律

## AI Coding Agent 快速入口
- **定位**：RFAuto 开源家族的物理算力层（`v2.17.0`，Apache-2.0，100% 独立可用，零 `import rfauto`，零 LLM，零 GPL/AGPL，零死孤岛）。
- **常用命令（建议优先带 `--json`）**：

| 任务 | 命令 |
| :--- | :--- |
| 探测环境、ISA 与可用后端 | `rfauto-helm info --json` |
| 查看通用默认（5）与专属按需（14）插件及 4 大 `entry_points` 注册表（`backends`/`importers`/`hb_devices`/`solvers`） | `rfauto-helm plugins --json` |
| 导出 CLI `--spec` 的 JSON Schema 与最小可运行样例（含 `examples/specs/` 模板） | `rfauto-helm schema --target {board,hb,geom,mesh,all} [--out spec_schema.json]` |
| 运行数学与物理内置自检 | `rfauto-helm self-test --json` |
| 审计 Touchstone `.sNp` 无源/互易/因果 | `rfauto-helm audit-snp out.s2p --json` |
| 板级 2.5D 三棱柱 FEM + 多导体 2D QTEM 端口（`microstrip_50ohm`、`cpwg_50ohm`、`diff_microstrip_100ohm`，逐端口 Kurokawa `Z0` 重整化）+ PEC/PMC 奇偶对称折叠 + 脏版图 `i_overlay` 布尔清洗/未填铜区自动填充/RF-Net ROI 自动裁剪/N 端口 `.sNp` 与可调 R/L/C 毫秒 Schur 级联（`--smd-bind`/`--smd-tune`）/可微 KiCad 走线边缘敏感度补丁（`--emit-layout-patch`）/KiCad·IPC-2581 Rev B/C XML·Gerber RS-274X/X2+Excellon CAM·DXF·GDSII·OASIS 导入（`--layout-file`）+ 流式零开销 Gram 残差认证 + Poynting 自检 + 纯标准 `R`/`C`/4 节点 `G`（含 `D != 0` 直通项）无源 SPICE `.subckt`（模板见 `examples/specs/board_microstrip_min.json`） | `rfauto-helm solve-board [--case {microstrip_50ohm,stripline_50ohm,coupled_filter,waveguide_prism,cpwg_50ohm,diff_microstrip_100ohm}] [--layout-file board.kicad_pcb\|board.xml\|cam_dir] [--ports-out layout_ports.json] [--smd-bind C1=cap.s2p --smd-bind U1=part.s3p --smd-bind L1=3.3nH --smd-tune] [--emit-layout-patch patch.json] [--spec spec.json] --f-start 0 --f-stop 20e9 --n-freqs 51 --out out.s2p [--use-voronoi-lfs --poynting-out poynting_audit.json --spice-out rom.subckt --adjoint --gradients-out g.json --sensitivity-map sens.json --optimize --homotopy-alpha 1.5e9 --etch-corners-um 15 --etch-out-dir etch_out --solver-hints hints.json --contract-mask mask.json --deterministic --rfpack out.rfpack.zip] --json` |
| 净室多端口/多器件分块谐波平衡（内置解析 Shockley 二极管 / Angelov HEMT + 净室 OSDI v0.3/v0.4 动态加载 `--osdi-lib` + 四阶 `Gmin -> 0` 强过驱延拓 + 双边转换矩阵与 Platzker NDF 导出 `--ndf-out` + 相位参考 PHD / X 参数导出 `--xparam-out` + 电-热自热第 5 节点 `t` 与紧凑 Foster/Cauer `Rth`/`Cth` 耦合 + 外部 `.sNp` `--em-snp` + 双音基带包络阻抗 `--z-bb-ohm` 与 `imd3_asymmetry_db`）+ 史密斯圆图 Load-Pull + 单次求解伴随 | `rfauto-helm solve-hb --case {diode_mixer_match,hemt_pa_match,doherty_pa_match,balanced_pa_match} [--spec spec.json] [--osdi-lib model.osdi --osdi-model name --osdi-params p.json] [--rth-k-per-w 25 --t-amb-c 27 --cth 1e-7 --thermal-topology {foster,cauer}] [--em-snp net.s2p] [--f0-ghz 3.5 --n-harmonics 5] --pin-dbm 6.0 [--pin-sweep -16:18:4 \| --load-pull --report load_pull.html] [--two-tone-df-mhz 10 --z-bb-ohm 25 --ndf-out ndf.json --xparam-out xparam.json --adjoint --deterministic --rfpack hb.rfpack.zip] --json` |
| 零稠密稀疏 Krylov-CORK 与复频椭圆围道积分 FEAST 非线性特征值提取（复谐振频率 $f_n$ 与无载品质因数 $Q_u$） | `rfauto-helm eigen [--case {cavity_2p5d,wr90_waveguide,combline_cavity,microstrip_filter,wr90_3d_fem,parallel_plate_3d}] [--archetype {rect_waveguide_iris,multilayer_microstrip,coax_ogrid,patch_antenna,layout_ir}] [--spec spec.json] [--layout-file board.xml] [--f-start 8.2e9 --f-stop 12.4e9] --n-modes 4 --method {auto,cork,feast} [--out eigen.json] --json` |
| 执行 2.5D PML / 器件扫频并导出报告、梯度、rfpack 与清单（支持 `--f-start/--f-stop` 与 `--deterministic` 位级复现） | `rfauto-helm benchmark --case {cavity_2p5d,wr90_waveguide,combline_cavity,microstrip_filter,wr90_3d_fem,parallel_plate_3d} [--f-start 8.2e9 --f-stop 12.4e9] --n-freqs 101 --out out.s2p --report report.html --manifest run.json [--adjoint --gradients-out g.json --rfpack out.rfpack.zip --contract-mask mask.json --solver-hints hints.json --deterministic] --json` |
| 净室 CAD-vs-CAM 精确多边形 XOR、边界 Hausdorff（`µm`）、单位缩放/镜像手性（`det = ±1`）与多层镀通孔直流连通性 LVS 等价校验（支持 `--copper-layers` 与 `--emit-cam-signoff` 桥接） | `rfauto-helm cam-equiv <ref_layout> <cand_cam> [--stackup spec.json] [--copper-layers TOP,BOT] [--tol-hausdorff-um 5.0] [--tol-xor-ratio 1e-3] [--emit-cam-signoff manifest.json] [--out equiv.json] --json` |
| 生成并质检净室 3D 射频四面体网格（4 类原型 / Layout IR / `.gds`·`.oas`·`.kicad_pcb`·`.xml`[IPC-2581]·Gerber CAM·`.dxf` / 并行 3D Delaunay CDT-3D 扰动点云消除退化四面体 `min_dihedral > 20°`，可选 Voronoi LFS；模板见 `examples/specs/geom_waveguide_min.json`） | `rfauto-helm mesh-gen [--archetype {rect_waveguide_iris,multilayer_microstrip,coax_ogrid,patch_antenna,layout_ir}] [--spec spec.json] [--layout-file board.gds\|cam_dir\|board.dxf] [--use-voronoi-lfs] --out model.msh --quality-out qa.json --json` |
| 端到端参数化 3D 射频几何或任意 N 端口版图求解（多步对称 Ruiz 平衡 + 病态低频粘性 `complex128` 直通、精确 Woodbury Anchor-Schur FE-BI 跨频子空间回收、多轮 `MaxDeltaS` AMR `--max-delta-s/--max-amr-passes`、协调混合阶 `--hybrid-hp`、探针端口朝向/宽度与开放顶空气缓冲、色散/Huray SIBC 与 3D 版图伴随、`37×72` 全球面方向性与 `>=120°` 背锥前后比 `+y→+z` 惠更斯远场、诚实端到端计时 `t_total_e2e_s` 与位级 `--deterministic`） | `rfauto-helm solve-geom [--archetype {rect_waveguide_iris,multilayer_microstrip,coax_ogrid,patch_antenna,layout_ir,floquet_unit_cell}] [--spec spec.json] [--layout-file board.kicad_pcb\|cam_dir\|board.dxf] [--cascadic-dwr \| --max-delta-s 0.02 --max-amr-passes 4] [--order {1,mixed,2} --hybrid-hp --curved-p2 --renorm-ohm 50\|modal --cma 4 --use-voronoi-lfs --deterministic] --n-freqs 21 --out out.s1p [--farfield ff.json --adjoint --gradients-out g.json --rfpack out.rfpack.zip] --json` |
| 求解外部标签化 Gmsh v4.1 网格（支持 `--deterministic`） | `rfauto-helm solve-mesh model.msh --ports ports.json --f-start 8.2e9 --f-stop 12.4e9 --n-freqs 21 --out out.s2p [--deterministic] --json` |
| 生成名义 + 高斯角点 `.s2p` 与 `corner_manifest.json` | `rfauto-helm corners --case wr90_3d_fem --n-corners 5 --sigma-frac 0.02 --out-dir corners_out --json` |
| 逐端口相位去嵌（零静默无源强制） | `rfauto-helm deembed in.s2p --delay-ps 12.5 --out out.s2p --json` |
| 可选零 LLM stdio MCP 服务（13 项工具，含 `helm_solve_hb`、`helm_load_pull`、`helm_extract_poles_q`、`helm_mesh_gen`、`helm_solve_geom`、`helm_verify_cam_equiv`、`helm_deembed`） | `rfauto-helm mcp` |
| 重型按需物理插件 CLI（经 `rfauto_helm.solvers` entry_points 派发）：3D 像素/可微 Schur、同网格 P1 稳态电热、3D DDM/ORAS-GenEO | `rfauto-helm solve-pixel --json` / `rfauto-helm solve-thermal --json` / `rfauto-helm solve-ddm --json` |
| 60 秒公开擂台基准 / 进程外沙盒 | `python examples/public_arena_60s.py` / `python examples/oop_benchmark_runner.py --case cavity_2p5d --n-freqs 101` |
| 安装与可选扩展（永不发 PyPI，仅 GitHub Release `.whl` / 源码） | `pip install "rfauto-helm @ git+https://github.com/geer1895/rfauto-helm.git@v2.17.0"`（可选 `rfauto-contract @ git+https://github.com/geer1895/rfauto-contract.git@v1.9.1`；可选 extra：`[cpu-mkl]`、`[gpu]`、`[mcp]`） |
| 并发批量漏斗 / Agent-Native 预检与闭环（`v2.17.0`） | `rfauto-helm batch-eval --input cands.jsonl [--workers 0 --threads-per-worker 1 --max-rss-mb N --contract-mask m.json --top-k K --stream-ndjson out.ndjson --state-out batch_state.json --detail verdict] --json`；`solve-board`/`solve-geom`/`solve-hb` 均支持 `--dry-run`（`<20 ms`）、`--threads`、`--max-rss-mb`、`--detail {full,verdict,diagnostic}`、`--contract-mask`；`solve-board`/`solve-geom`/`benchmark` 支持 `--baseline prev.sNp`；`solve-board` 支持 `--close-to-contract --verify-full-cold --worst-case-corner`；`rfauto-helm mcp --profile {full,compact}`（13 / 5 工具） |
| 全量校验 | `cargo clippy --all-targets -- -D warnings`、`cargo test --workspace`、`ruff check python tests examples scripts`、`mypy python`、`pytest -v` |

- **退出码契约**：`0` 成功 / 自检通过；`1` 自检数值或完整性失败；`2` CLI 参数非法。
- **最小 Python API**：
  ```python
  import numpy as np
  from rfauto_helm.plugin import rfauto_helm_solver

  rec = rfauto_helm_solver.solve({"case": "cavity_2p5d", "freqs_hz": np.linspace(8.2e9, 12.4e9, 101)})
  ```
- **技能卡**：详见 `skills/rfauto-helm/SKILL.md`（镜像 `.agents/skills/rfauto-helm/SKILL.md`）。
- **渐进式参考索引（Progressive Reference Map）**：
  - 面向 LLM/Agent 的仓库索引：[`llms.txt`](llms.txt)
  - 图文版核心架构与技术细节概览：[`docs/TECHNICAL_OVERVIEW.md`](docs/TECHNICAL_OVERVIEW.md) · [`docs/TECHNICAL_OVERVIEW_zh.md`](docs/TECHNICAL_OVERVIEW_zh.md)
  - 架构与数学规范：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/MATHEMATICAL_SPEC.md`](docs/MATHEMATICAL_SPEC.md)
  - 物理保真度与诚实边界：[`docs/FIDELITY.md`](docs/FIDELITY.md)
  - 进程外基准沙盒规范：[`docs/BENCHMARKS_HARNESS_SPEC.md`](docs/BENCHMARKS_HARNESS_SPEC.md)

---

## 0. 项目定位与净室合规红线
- **项目名称**：`rfauto-helm`（Apache-2.0 协议，100% 净室独立开发）。
- **核心定位**：面向高频多频点、高 Q 谐振、百轮参数优化与 AI 并发的纯数学频域电磁加速引擎。零 `rfauto` Agent 强依赖，零 LLM 运行期依赖，零离线神经网络预训练税。
- **GPL/AGPL 绝对隔离（法务一票否决）**：
  - 严禁在 `rfauto-helm` 仓库任何源码、测试或 `pyproject.toml` 中 `import emerge`、`import sparta_solver`、`import corvid` 或链接任何 GPL/AGPL 代码。
  - 所有与 `EMerge`/`SPARTA` 的基准对标只能在独立仓库 `rfauto-helm-benchmarks` 中以进程外（Out-of-Process）子进程 + HDF5/`.mtx`/`.sNp` 文件契约执行。
- **Windows 无 OpenMP 冲突底线**：
  - `crates/helm_core` 一律使用 Rust `rayon` 实现多核并行，严禁引入 C/C++ OpenMP 运行时（防止与 `libiomp5md.dll` 冲突）。

---

## 1. 永久拉黑清单（21 项红牌禁区：严禁以任何变体重新引入）
以下 21 项机制已通过红队数值反例证伪（其中 #3/#20/#21 由 `config.validate_numerical_redcard` 与 CI 自动门控），**严禁编写或建议引入**：
1. `Muon` / Newton-Schulz 复数 Krylov 正交化（破坏 Arnoldi 上三角旗形 62.1% 泄漏，高条件数发散）
2. `MoD` 空间子域残差冻结（波动方程中形成人工 PEC 反射墙，残差卡死在 6.25e-3）
3. `Blockwise MXFP8` / `FP8` / `INT8` 有损稀疏 LU/ILU 预条件（2–3 位尾数在不定矩阵上导致迭代暴增 25x–167x；区别于无损精确 CRT `ozaki2_fp64_emulation`）
4. 分式 `Schwinger` 变分泛函（高 Q 传输零点触发分母除零崩溃）
5. `Complex-Detour` 复频率绕道扫频（波端口截止分支点与查表色散致精度跌落 57–126 dB）
6. `Pole-Tracking` 非线性特征值同伦主循环（EP 奇异点发散、避免交叉静默跳支、PML 伪模）
7. `Coarse-to-Fine` 1–2 步流匹配/薛定谔桥（2% 相速误差在 20 波长反相干涉，误差 1.238 劣于全零初值）
8. `sGMRES` 与随机相位多端口哈希（满秩 S 矩阵投影基底噪声淹没 -60 dB 隔离度）
9. 原始 (omega, theta) 空间 `TCI-Sweep`（高 Q 斜脊与差分调谐致键维饱和爆炸）
10. `ReSTIR-Yield` 高维跨代重采样（15–20D 有效样本量 ESS 崩塌至 0.28%–0.33%）
11. 二值 0/1 合格指示器 PCE 与高维欠定 PCE
12. `Paged-Matrix CoW` 虚拟页表稀疏矩阵（零读带宽收益，统一使用 A_0 SpMM + 稀疏差分 Delta A_c）
13. 离散点 `Think-Time` 预取（高维连续空间命中率 0%）
14. 在线 `Contextual Bandit` 成本路由（小锚点扫频冷启动税净亏）
15. `Loop-Behind` GPU 后台全空间 SpMV 深提纯（争抢 HBM 带宽，仅允许 CPU 异步解 m×m 投影特征问题）
16. 全域体矩阵 `Physics-Nix` Merkle 哈希（Gmsh 非确定性与拓扑翻转击穿缓存）
17. `Walk-on-Spheres (WoS)` 端口/过孔提取（无法无偏处理多介质突变，远逊 2D 端口 FEM）
18. `DAPO`/`RLVR` 训练物理编译器、节点级 `MCTS` 消元排序、`egg`/`egglog`、`Subspace-JEPA`
19. `wp.Tape` 自动微分穿越稀疏求解器或 GPU Tile 核函数
20. 稀疏 FEM 组装/Krylov 主循环内的 `laser-omega` / `AlphaEvolve 48-mult` 变体矩阵乘（破坏稀疏局部性且恶化小块数值稳定性）
21. 外层 FP64 残差与高 Q 低损系统中的 `Gauss 3M` 复数乘法（实部/虚部数量级悬殊时产生灾难性相消，实测相对误差 > 50%）

---

## 2. Top 10 架构铁律（每一条均绑定自动化 CI 断言）

### 铁律 1：严守“非共轭双线性”与“厄米正交”两套内积边界
- **DO**：含 PML 或损耗介质的麦克斯韦矩阵满足复对称 A^T = A != A^H。Roussopoulos 变分门控、互易伴随梯度、端口反应积分一律调用 `rfauto_helm.solver.bilin.bilin_dot(u, v)`（严格无共轭 sum(u_i * v_i)）。Krylov 基正交化（Q^H Q = I）与残差二范数 ||r||_2 使用标准厄米内积，二者物理语义严禁混用。
- **DON'T**：严禁在 `roussopoulos_gate.py`、伴随模块或端口投影中调用 `np.vdot` / `torch.vdot` / `cp.vdot`。矩阵接入时必查 ||A - A^T||_F / ||A||_F；若大于 `1e-12`（非互易介质），自动关闭互易捷径并显式求解转置伴随 A^T lambda = c。

### 铁律 2：Roussopoulos 加性泛函 + 双绝对门控（防零点除零与暗模漏峰）
- **DO**：投机跳过必须同时通过双绝对门控（AND 逻辑）：
  1. 变分绝对门：|y_tilde^T r_i| <= tau_abs（默认 `1e-3`，对应 -60 dB 复绝对误差）；
  2. 全局场防正交抵消熔断门：||r_i||_2 / ||b_i||_2 <= tau_res（默认 `2e-2`）。
- **DON'T**：严禁使用分式 Schwinger 泛函，严禁在传输零点附近使用相对误差 |Delta S_21| / |S_21| 作为跳过判据。

### 铁律 3：分离实虚 SoA + 无 FP64 原子争用（零 C/C++ OpenMP）
- **DO**：有限元组装与稀疏核使用分离实虚 SoA 数组（`val_re`, `val_im`），配合 Rust 生成的 Gather-by-DOF 映射与 `rayon` 无原子归约消除 `float64` 串行争用；若未来扩展 GPU 组装核，须强制严格越界检查且禁止 `float64` 热点原子加。
- **DON'T**：严禁用热点 `float64` 原子加做组装；严禁开启自动微分 Tape 穿越稀疏求解。

### 铁律 4：cuDSS 1.0 强制列主序（F-order）与对称均衡选主元校验
- **DO**：向 `cuDSS` / `nvmath.sparse.advanced.DirectSolver` 传入多端口 RHS 矩阵前必须硬断言 `B.flags.f_contiguous`（`CUDSS_LAYOUT_COL_MAJOR`）；锚点分解前必须执行对称对角平衡 D_r A D_c，分解后必须执行单次残差抽检，超阈自动回退 `matching_algorithm` 或 `ALG_1`；复用 `CUDSS_MTYPE_SYMMETRIC` 处理复对称矩阵。
- **DON'T**：严禁传入 C-order 多右端项（会导致返回 `SUCCESS` 却静默输出相对误差 1.613 的错解）；严禁在开启 `cuDSS` 混合主机/设备内存模式时调用批处理 API。

### 铁律 5：外层 FP64 残差死守 + 三级自适应 CholeskyQR 正交流水线
- **DO**：`Block-GCRO-DR` 的残差计算 r = b - A x 与解向量累加严格保持 `complex128`（FP64），仅内层预条件使用缓存的 `complex64` 锚点因子；瘦高复数基批正交严格按 `CholeskyQR2` -> 失败或正交误差超 `1e-13` 自动切 `Shifted CholeskyQR3` -> 极端线性相关兜底 `cuSOLVER`/SciPy Householder QR 执行；批迭代仅执行列级（频点/端口级）Active-Set 冻结。
- **DON'T**：严禁重启维数上限失控（锁定最大重启维数 m <= 40、回收维数 k <= 16 防显存膨胀）；严禁执行空间子域冻结。

### 铁律 6：零探索确定性 Roofline 迟滞熔断器
- **DO**：首锚点标定硬件实测耗时 (t_fact, t_iter, t_verify)；实时追踪收敛因子 rho_t = ||r_t|| / ||r_{t-1}||，当已耗加预估剩余时间超过 `0.65 * t_fact` 或连续 3 步 rho_t > 0.92 时立即熔断重锚；连续 2 频点熔断触发滞回直通保护。
- **DON'T**：严禁使用带冷启动探索税的在线 Bandit 路由。

### 铁律 7：确定性 PEC/PMC 奇偶模自动对称折叠（含非对称激励）
- **DO**：对满足正交镜面对称（1/2/3 个对称面）的几何与材料，即使端口激励完全非对称，也须按 b_even/odd = 0.5 * (b +/- P b) 拆解为解耦的 PMC（自然边界）与 PEC（本质边界）子问题分别求解再精确叠加。
- **DON'T**：严禁假设“只有激励对称才能折叠”；严禁引入 `egg`/`egglog` 做重写。

### 铁律 8：Nédélec 棱边元拉回不变性定理
- **DO**：明确标注基函数归一化约定。对于规范 Whitney 1-形式（线积分 DOF），固定拓扑网格变形后保持 DOF 系数不变即已精确实现协变 Piola 变换 E_new = J^{-T} E_old；仅边长归一化基需施加对角缩放 c_tilde_new = c_tilde_old * (|e_old| / |e_new|)。所有变形接口必须保留薄层刚体约束与全单元 det(J_K) / CBF-QP 防翻转门控签名。
- **DON'T**：严禁对规范 Nédélec DOF 重复乘以 J^{-T}（造成双重 Piola 变换破坏热启动）。

### 铁律 9：全项互易伴随 + 自适应强迫容差 + FSI 频移不变早杀
- **DO**：凡预留梯度与 `rf-contract` 扩展接口，必须显式包含端口激励与观察导数项（db/dtheta, dc/dtheta）或刚性端口缓冲段标记；L-BFGS 强迫容差绑定外层梯度范数；Tier-1 剪枝接口必须基于扩展频窗的 FSI 频移不变指标与 `Contract-Masked` 动态容差。
- **DON'T**：严禁在 L-BFGS 接口中允许静态 `1e-2`/`1e-3` 粗糙伴随；严禁在粗筛选阶段用固定带内掩模杀高 Q 候选。

### 铁律 10：黄金参考先行 + 零隐瞒端到端总账
- **DO**：每一个 Rust 数值核函数，必须先实现一份纯 NumPy/SciPy FP64 黄金参考函数；单元测试必须验证核函数与黄金参考相对误差不超过 `1e-12`（FP64 路径）。所有性能基准必须从网格/矩阵读入计时至 `.sNp` 落盘，并汇报全频段最坏复数绝对误差 E_max_dB = max 20*log10(|S - S_ref|)。
- **DON'T**：严禁跳过黄金参考直接写底层优化核；严禁仅汇报单步热启动迭代时间或通带平均幅值误差。

---

## 3. 代码质量与开发工作流约束
- Python 最低版本 `3.11+`，全面使用 `typing` / `Protocol` / `dataclass(slots=True)`。
- Rust 使用 `edition = "2021"`，`cargo clippy -- -D warnings` 零警告，`cargo test` 全通过。
- 每个 Milestone 完成后，必须运行 `pytest` 与 `cargo test` 并将真实命令输出与数值指标写入阶段汇报，未验证通过绝不进入下一阶段。

---

## 4. 物理可信、反例驱动与防退化纪律
- **反例先行与角色分离**：任何新功能或加速机制立项/修复前，必须先提交最小独立失败反例并冻结独立物理期望值（解析解/直接求解/独立参考），再最小实现转绿并长期保留回归；高风险任务保持“反例构造—实现—独立审计”分离，禁止自行放宽验收阈值。
- **运行完成 ≠ 收敛 ≠ 签核**：严格区分执行成功、数值收敛、证据完整与签核资格。GMRES/迭代 solver 非零 `info` 不得计入收敛计数；RB/Krylov/FE-BI 等近似或降阶加速必须同时提交误差账（最坏复数 S 误差、最坏余量误差、翻判数 `N_verdict_flip`）、时间账、内存账与适用域，不得仅凭小残差或小变分修正冒充全波签核，风险点与关键频点必须独立直解复算。
- **跨边界物理语义完整**：禁止把裸数字当物理指标传递；所有端口、频率单位、参考阻抗、`metric`、比较符与 `evidence_kind`（直解/互易推导/代理预测）必须显式携带——严禁把 `s_mag` 当 `limit_db`，外部多端口 Touchstone 须按逐端口参考阻抗正确执行 `S→Y` 与回归差分重归一化，互易推导项必须标注 `inferred_by_reciprocity` 不得冒充独立测量。
- **变形测试与证据无损**：核心求解与后处理须覆盖变形测试（参考阻抗变换、端口重排同步映射、规格顺序交换、冷热缓存与单/多线程一致性）；封包与缓存必须完整保留 `measured_mask`、参考阻抗、收敛证据、精度证书与梯度，缓存只省算力、绝不提升证据等级。
- **停止扩张红线与冷备分级**：存在未修的直接相关 P0 正确性缺陷时，暂停新增求解器变体、降阶开关或低 ROI 扩展；面向外部下载者的可选高级/硬件插件维持按需懒加载与诚实能力分级（无环境或未真机对拍时如实标明边界），不得以虚假“已支持”误导用户。
