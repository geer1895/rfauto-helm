# HANDOFF_PROMPT.md — `rfauto-helm` v0.1 Phase 1 开发交接指令

## 1. 任务目标与当前起点
本压缩包已初始化 `rfauto-helm` v0.1 净室仓库骨架，包含：
- `AGENTS.md` / `.cursorrules`（含 Top 10 铁律与 19 项红牌禁令）
- 可立即运行的纯 Python 黄金铁律模块与单测：`bilin.py`、`equilibration.py`、`ortho.py`（`CholeskyQR2 -> Shifted CholeskyQR3`）、`roussopoulos_gate.py`、`protocols/{apf,morphing,contract}.py`、`tests/test_cleanroom_legal.py`、`tests/test_iron_rules_math.py`
- Rust `crates/helm_core/` 骨架（含已实现的 `roofline_fsm.rs` 及其他 6 个模块的接口契约）

你的任务是先运行 `pytest` 确认初始绿灯基线，随后严格按照以下 4 个 Milestone 补全全部核心实现，并将 `tests/` 中标注 `xfail`/`skip` 的全部 13 道门禁（T-01 至 T-13）转正为 100% PASS。

## 2. 分阶段执行计划（每步必跑测试验收）

### Milestone 1：Rust `helm_core` 底座（希尔伯特重排、单元着色、CPU 列式组装、PEC/PMC 对称折叠）
- **目标文件**：`crates/helm_core/src/{mesh_io,hilbert,coloring,assembly_cpu,symmetry,small_dense,lib}.rs`、`python/rfauto_helm/fem/nedelec_ref.py`
- **实现要求**：
  1. 先实现纯 NumPy/SciPy 的 `nedelec_ref.py`（一阶规范 Whitney 1-形式四面体刚度 $K$ 与质量 $M$ 组装黄金参考）。
  2. 在 Rust 中完成 `hilbert.rs`（3D 希尔伯特曲线排序）、`coloring.rs`（确定性无竞争单元图着色 + Gather-by-DOF 映射）、`assembly_cpu.rs`（`rayon` 延迟物化列式组装 + 复数 CSR SpMV）、`symmetry.rs`（1/2/3 正交对称面检测与 PEC/PMC 奇偶模折叠，含非对称激励叠加）、`small_dense.rs`（`faer` 求解微型 $m\times m$ 复数投影特征问题）。
  3. 暴露 PyO3 接口至 `rfauto_helm._helm_core`，运行 `maturin develop --release`。
- **验收门禁**：`cargo clippy -- -D warnings` 零警告、`cargo test` 全绿；转正并跑通 **T-01、T-07（非对称激励 PEC/PMC 重构误差 <= 1e-14）、T-08（Rust 列式组装 vs `nedelec_ref.py` <= 1e-12 且 5 次运行比特一致）、T-11（Rust Roofline FSM）**。

### Milestone 2：四大纯数学核心支柱（Runtime 求解引擎）
- **目标文件**：`python/rfauto_helm/solver/{block_gcro_dr,pradovera_mri,sweep_engine}.py`、`python/rfauto_helm/backends/{mkl_pardiso_backend,cudss_backend}.py`
- **实现要求**：
  1. 完善 `mkl_pardiso_backend.py`（动态探测 oneMKL，复对称 `mtype=6` 与单精度锚点，缺失时优雅降级）与 `cudss_backend.py`（适配 `nvmath-python >= 1.1` / `cuDSS 1.0`，强制 F-order 断言、对称均衡、`SYMMETRIC` 模式与分解后残差抽检自动回退）。
  2. 实现 `block_gcro_dr.py`：外层残差与解累加死守 `complex128`，内层调 `complex64` 锚点预条件；限制 $m \le 40, k \le 16$；使用 `ortho.py` 三级 CholeskyQR 流水线；支持频点/端口列级 Active-Set 冻结；独立 CPU 线程异步调用 `small_dense` 解 $m\times m$ 谐波 Ritz 特征问题。
  3. 实现 `pradovera_mri.py`（实轴重心有理插值草稿 + 被动分母极点提取）与 `sweep_engine.py`（串联四支柱 + PEC/PMC 对称折叠 + Roofline FSM）。
- **验收门禁**：转正并跑通 **T-02 至 T-06、T-10、T-11**。

### Milestone 3：2.5D FDFD 测床 + NVIDIA Warp GPU 半仿射组装 + 2D 波端口 FEM + IO
- **目标文件**：`python/rfauto_helm/fem/{fdfd_2p5d,warp_assembler,waveport_2d}.py`、`python/rfauto_helm/io/{neutral_contract,gmsh_bridge}.py`
- **实现要求**：
  1. 实现 `fdfd_2p5d.py`：复对称 PML 2.5D FDFD 测床（支持高 Q 膜片谐振腔、传输零点与薄介质高跨度算例）。
  2. 实现 `warp_assembler.py`：延迟导入 `warp` 后首行锁定 `STRICT`；分离实虚 SoA 半仿射组件组装 + 着色/Gather 无原子加；支持 Warp CPU/GPU 设备单测。
  3. 实现 `waveport_2d.py`（2D 精确色散波端口 FEM 广义特征值 + 逐端口 Rayleigh-Ritz 约化基）与 `neutral_contract.py`（HDF5/MTX + Touchstone `.sNp` 导出）。
- **验收门禁**：转正并跑通 **T-09（Warp STRICT + SoA 对齐黄金参考 <= 1e-12）** 与 **T-13（101 频点高 Q 扫频锚点 < 20%、最坏复数误差 <= -55 dB、无源/互易达标）**。

### Milestone 4：端到端 Demo 与进程外基准沙盒完善
- **目标文件**：`examples/quick_sweep_2p5d.py`、`tests/test_iron_rules_math.py`（确认 APF 小矩阵等价测试 + T-12 全绿）
- **实现要求**：
  1. 编写 `examples/quick_sweep_2p5d.py`，打印完整端到端分项墙钟总账（组装、平衡、锚点分解、验证、迭代、总耗时、锚点率、最坏复数误差 dB）。
  2. 最终全量回归 `cargo clippy -- -D warnings && cargo test && pytest -v`，确保零 `xfail` 残留、零警告。

## 3. 每阶段汇报模板
每完成一个 Milestone，必须输出：
1. 已创建/修改文件清单；
2. 真实执行的构建与测试命令及退出状态；
3. 对应 `T-xx` 门禁的实测误差值与阈值对照表；
4. 当前机器探测到的可选硬件/库状态（CUDA / Warp / nvmath / MKL）。
