# Contributing to `rfauto-helm`

Thank you for contributing to `rfauto-helm`!

1. **Clean-Room & License Rule**: All contributions must be 100% Apache-2.0 clean-room code. Never copy or import GPL/AGPL solvers (`emerge`, `sparta_solver`, `corvid`, etc.) or `rfauto` internals.
2. **No OpenMP in Rust**: Use `rayon` in `crates/helm_core` to avoid Windows `libiomp5md.dll` conflicts.
3. **Architecture Constitution**: Read `AGENTS.md` before proposing solver changes. Do not reintroduce any of the 19 permanently banned mechanisms.
4. **Golden Reference First**: Any new Rust or Warp numerical kernel requires a pure NumPy/SciPy FP64 golden reference verified to `<= 1e-12` relative error.
5. **Checks Before PR**:
   ```bash
   cargo clippy --all-targets -- -D warnings
   cargo test --workspace
   ruff check python tests examples
   mypy python
   pytest -v
   rfauto-helm self-test --json
   ```
