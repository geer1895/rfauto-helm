"""Zero-CDN Loop Bench v3.1 dual-theme (Bench Dark / Lab Paper) bilingual HTML sweep report."""

from __future__ import annotations

import html
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.config import SweepAccounting
from rfauto_helm.spi import SolveReceipt

_GLOSSARY_TERMS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "anchor",
        "锚点（Anchor）",
        "Anchor",
        "实际执行稀疏矩阵分解（LU）并建立降阶基的少量关键频点；其余频点优先通过降阶核验复用。",
        "A small subset of key frequencies where a sparse LU factorization is computed to build "
        "the reduced basis reused across the sweep.",
    ),
    (
        "skip",
        "变分跳过（Variational Skip）",
        "Variational Skip",
        "经双绝对门控核验误差达标后，直接采用 Roussopoulos 修正结果而免于再做线性求解的频点。",
        "A frequency certified by the dual-absolute gate so its Roussopoulos-corrected S-matrix "
        "is accepted without another linear solve.",
    ),
    (
        "emax",
        "最坏复数误差 E_max_dB",
        "Worst Complex Error (E_max_dB)",
        "全频段各端口复数 S 参数差值最大模长的分贝值 20*log10(max|S - S_ref|)；越负表示越精确。",
        "Worst-case complex difference across all frequencies and ports in dB: "
        "20*log10(max|S - S_ref|). More negative means closer to reference.",
    ),
    (
        "sens",
        "参数伴随灵敏度",
        "Parameter Adjoint Sensitivity",
        "利用非共轭双线性伴随方程一次求得 S 参数与目标函数对几何/材料参数的精确一阶导数 |dJ/dp|。",
        "Exact first-order derivative |dJ/dp| of the objective with respect to geometry or "
        "material parameters via non-conjugate bilinear adjoint solves.",
    ),
    (
        "sym",
        "互易复对称（A^T = A）",
        "Reciprocal Symmetry (A^T = A)",
        "含 PML 或损耗的互易麦克斯韦矩阵满足转置相等而非共轭转置相等，可直接复用前向解作伴随解。",
        "Reciprocal lossy/PML Maxwell matrices satisfy A^T = A (not A^H), allowing the forward "
        "solution to double as the adjoint solution at zero extra cost.",
    ),
    (
        "fold",
        "PEC/PMC 奇偶模折叠",
        "PEC/PMC Parity Folding",
        "对镜面对称结构把激励拆为电壁（PEC）与磁壁（PMC）子问题分别求解再叠加，即便激励非对称也严格等价。",
        "Splits mirror-symmetric structures into decoupled PEC and PMC sub-problems before "
        "superposition; exact even when port excitations are asymmetric.",
    ),
    (
        "res",
        "最大外层相对残差",
        "Max Outer Rel. Residual",
        "所有已接受或精修频点在双精度（FP64）下验证的 ||b - Ax||_2 / ||b||_2 最大值。",
        "Maximum FP64-checked relative residual ||b - Ax||_2 / ||b||_2 across all solved or "
        "refined frequency points.",
    ),
    (
        "fsm",
        "Roofline 熔断",
        "Roofline Fuse",
        "当迭代收敛变慢或预估耗时接近重新分解代价时，立即停止迭代并转入新锚点分解或直通求解的保护机制。",
        "Deterministic cost guard that aborts slow iterative refinement and triggers a fresh "
        "anchor factorization or direct solve when cost approaches a refactorization.",
    ),
)

_TERM_MAP: dict[str, tuple[str, str, str, str]] = {
    key: (zh_name, en_name, zh_desc, en_desc)
    for key, zh_name, en_name, zh_desc, en_desc in _GLOSSARY_TERMS
}


def _term_tip(key: str) -> str:
    zh_name, _en_name, zh_desc, _en_desc = _TERM_MAP[key]
    zh_title = f"{zh_name}：{zh_desc}"
    return (
        f'<span class="term-tip" tabindex="0" role="note" '
        f'title="{html.escape(zh_title)}" '
        f'data-i18n-title="tip_{key}" '
        f'aria-label="{html.escape(zh_title)}">?</span>'
    )


def _svg_line_path(xs: np.ndarray, ys: np.ndarray) -> str:
    if xs.size == 0:
        return ""
    pts = [f"{xs[i]:.2f},{ys[i]:.2f}" for i in range(xs.size)]
    return "M " + " L ".join(pts)


def _build_sparam_svg(receipt: SolveReceipt) -> str:
    freqs_ghz = np.asarray(receipt.s_params.freqs_hz, dtype=np.float64) / 1e9
    s_mat = np.asarray(receipt.s_params.s_matrix, dtype=np.complex128)
    if freqs_ghz.size == 0 or s_mat.size == 0:
        return '<div class="timing-note">No S-parameter frequency samples available.</div>'
    n_ports = int(s_mat.shape[1])

    w, h = 760, 290
    pad_l, pad_r, pad_t, pad_b = 58, 42, 24, 38
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    f_min = float(freqs_ghz[0])
    f_max = float(freqs_ghz[-1]) if freqs_ghz.size > 1 else f_min + 1.0
    f_span = max(f_max - f_min, 1e-12)

    traces: list[tuple[str, str, np.ndarray]] = [
        ("S11", "var(--s11)", s_mat[:, 0, 0]),
    ]
    if n_ports >= 2:
        traces.append(("S21", "var(--s21)", s_mat[:, 1, 0]))
        traces.append(("S12", "var(--s12)", s_mat[:, 0, 1]))
        traces.append(("S22", "var(--s22)", s_mat[:, 1, 1]))

    trace_dbs: list[np.ndarray] = []
    max_data_db = 0.0
    for _, _, vals in traces:
        mag = np.abs(vals)
        mag = np.where(np.isfinite(mag), mag, 1e-6)
        db = 20.0 * np.log10(np.maximum(mag, 1e-6))
        trace_dbs.append(db)
        if db.size > 0:
            max_data_db = max(max_data_db, float(np.max(db)))

    y_min = -60.0
    # Expand ceiling when |S| > +2 dB so active/violating responses are never silently clipped
    y_max = max(2.0, float(np.ceil(max_data_db / 5.0) * 5.0))
    y_span = max(y_max - y_min, 1.0)

    xs = pad_l + (freqs_ghz - f_min) / f_span * pw

    def to_y(db_vals: np.ndarray) -> np.ndarray:
        clipped = np.clip(db_vals, y_min, y_max)
        return pad_t + (y_max - clipped) / y_span * ph

    grid_lines: list[str] = []
    grid_ticks = [-60, -45, -30, -15, 0]
    if y_max > 5.0:
        grid_ticks.append(int(round(y_max)))
    for y_db in grid_ticks:
        yy = float(to_y(np.array([float(y_db)]))[0])
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--bezel)" stroke-width="1" stroke-dasharray="3 3" />'
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" '
            f'fill="var(--t3)" font-size="11">{y_db} dB</text>'
        )

    for k in range(5):
        frac = k / 4.0
        xx = pad_l + frac * pw
        fv = f_min + frac * f_span
        grid_lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{h - pad_b}" '
            f'stroke="var(--bezel)" stroke-width="0.6" opacity="0.5" />'
            f'<text x="{xx:.1f}" y="{h - pad_b + 18}" text-anchor="middle" '
            f'fill="var(--t3)" font-size="11">{fv:.2f} GHz</text>'
        )

    paths_svg: list[str] = []
    legend_svg: list[str] = []
    for idx, ((label, color, _vals), db) in enumerate(zip(traces, trace_dbs, strict=True)):
        d_str = _svg_line_path(xs, to_y(db))
        dash = ' stroke-dasharray="5 3"' if label in ("S12", "S22") else ""
        paths_svg.append(
            f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="2"{dash} />'
        )
        lx = pad_l + idx * 82
        legend_svg.append(
            f'<line x1="{lx}" y1="12" x2="{lx + 18}" y2="12" stroke="{color}" stroke-width="2.5" />'
            f'<text x="{lx + 24}" y="16" fill="var(--t2)" font-size="11">'
            f'{html.escape(label)}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="S-parameter magnitude plot">'
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" '
        f'fill="var(--plot)" stroke="var(--bezel)" stroke-width="1" />'
        + "".join(grid_lines)
        + "".join(paths_svg)
        + "".join(legend_svg)
        + "</svg>"
    )


def _build_timing_section(acc: SweepAccounting) -> str:
    items = [
        ("t_asm", "矩阵组装", acc.t_assemble_s * 1000.0),
        ("t_equ", "对角均衡", acc.t_equilibrate_s * 1000.0),
        ("t_fac", "锚点分解", acc.t_anchor_factor_s * 1000.0),
        ("t_dft", "降阶草算", acc.t_draft_s * 1000.0),
        ("t_ver", "变分核验", acc.t_verify_s * 1000.0),
        ("t_itr", "迭代精修", acc.t_iter_s * 1000.0),
    ]
    max_ms = max((v for _, _, v in items), default=0.0)
    if max_ms < 0.005 and acc.t_total_e2e_s > 0.0:
        return (
            '<div class="timing-note" data-i18n="timing_only_total">'
            f"本次运行仅记录了端到端总耗时（{acc.t_total_e2e_s * 1000.0:.2f} ms），"
            "未拆分各子阶段墙钟耗时，已隐藏空柱状图以避免误导。"
            "</div>"
        )
    max_ms = max(max_ms, 1e-3)
    w, h = 760, 178
    pad_l, bar_h, gap = 110, 18, 8
    max_bar_w = w - pad_l - 95

    rows: list[str] = []
    for idx, (i18n_key, label_zh, ms) in enumerate(items):
        y = 14 + idx * (bar_h + gap)
        bw = max((ms / max_ms) * max_bar_w, 2.0 if ms > 0.0 else 0.0)
        rows.append(
            f'<text x="{pad_l - 10}" y="{y + 13}" text-anchor="end" '
            f'fill="var(--t2)" font-size="11" data-i18n="{i18n_key}">'
            f'{html.escape(label_zh)}</text>'
            f'<rect x="{pad_l}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="3" '
            f'fill="var(--accent)" />'
            f'<text x="{pad_l + bw + 8:.1f}" y="{y + 13}" '
            f'fill="var(--t1)" font-size="11">{ms:.2f} ms</text>'
        )
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="End-to-end wall time breakdown">'
        + "".join(rows)
        + "</svg>"
    )


def _build_sensitivity_section(gradients: Mapping[str, Any] | None) -> str:
    """Render an optional Zero-CDN SVG Parameter Sensitivity Ranking horizontal bar chart."""
    if not gradients:
        return ""
    items: list[tuple[str, float]] = []
    for k, v in gradients.items():
        if k in ("dS_df_max_abs", "n_freqs"):
            continue
        if isinstance(v, (int, float)) and np.isfinite(float(v)):
            items.append((str(k), abs(float(v))))
    if not items:
        return ""
    items.sort(key=lambda pair: pair[1], reverse=True)
    max_val = max((v for _, v in items), default=1.0)
    max_val = max(max_val, 1e-30)

    w = 760
    pad_l, bar_h, gap = 140, 20, 8
    max_bar_w = w - pad_l - 120
    h = 20 + len(items) * (bar_h + gap)
    rows: list[str] = []
    for idx, (label, val) in enumerate(items):
        y = 10 + idx * (bar_h + gap)
        bw = max((val / max_val) * max_bar_w, 2.0 if val > 0.0 else 0.0)
        rows.append(
            f'<text x="{pad_l - 10}" y="{y + 14}" text-anchor="end" '
            f'fill="var(--t2)" font-size="11">{html.escape(label)}</text>'
            f'<rect x="{pad_l}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="3" '
            f'fill="var(--int)" />'
            f'<text x="{pad_l + bw + 8:.1f}" y="{y + 14}" '
            f'fill="var(--t1)" font-size="11">{val:.3e}</text>'
        )
    svg = (
        f'<svg viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="Parameter sensitivity ranking chart">'
        + "".join(rows)
        + "</svg>"
    )
    return (
        '\n  <section class="card panel">\n'
        '    <h2><span data-i18n="h_sens">参数伴随灵敏度排序（|dJ/dp|）</span>'
        f" {_term_tip('sens')}</h2>\n"
        f"    {svg}\n"
        "  </section>"
    )


def _build_hotspot_canvas_section(
    field_hotspots: tuple[np.ndarray, np.ndarray] | None,
) -> str:
    """Render an optional interactive Zero-CDN Canvas 3D rotatable field-hotspot viewer."""
    if field_hotspots is None:
        return ""
    pts_raw, val_raw = field_hotspots
    pts = np.asarray(pts_raw, dtype=np.float64).reshape(-1, 3)
    vals = np.asarray(val_raw, dtype=np.float64).ravel()
    if pts.shape[0] == 0 or pts.shape[0] != vals.size:
        return ""
    # Drop non-finite coordinates/values so JS array literals never emit nan/inf
    finite_mask = np.all(np.isfinite(pts), axis=1) & np.isfinite(vals)
    pts = pts[finite_mask]
    vals = vals[finite_mask]
    if pts.shape[0] == 0:
        return ""
    if pts.shape[0] > 800:
        idx = np.argsort(-vals)[:800]
        pts, vals = pts[idx], vals[idx]
    center = pts.mean(axis=0)
    span = max(float(np.max(np.abs(pts - center))), 1e-12)
    pn = (pts - center) / span
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    vspan = max(vmax - vmin, 1e-30)
    vn = (vals - vmin) / vspan
    js_pts = ",".join(
        f"[{pn[i, 0]:.4f},{pn[i, 1]:.4f},{pn[i, 2]:.4f},{vn[i]:.4f}]"
        for i in range(pn.shape[0])
    )
    return f"""
  <section class="card panel">
    <h2 data-i18n="h_hotspot">三维场热点视图（拖拽旋转，零外部 CDN Canvas）</h2>
    <canvas id="hsCanvas" width="760" height="300" style="width:100%;height:auto;
      background:var(--plot);border:1px solid var(--bezel);border-radius:6px;cursor:grab"></canvas>
    <script>
      (function() {{
        const DATA = [{js_pts}];
        const cv = document.getElementById("hsCanvas");
        if (!cv) return;
        const ctx = cv.getContext("2d");
        let yaw = 0.6, pitch = 0.35, dragging = false, lx = 0, ly = 0;
        function draw() {{
          ctx.clearRect(0, 0, cv.width, cv.height);
          const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
          const cx = cv.width * 0.5, cy0 = cv.height * 0.5;
          const scale = Math.min(cv.width, cv.height) * 0.42;
          const proj = DATA.map((p) => {{
            const x1 = cy * p[0] - sy * p[2], z1 = sy * p[0] + cy * p[2];
            const y2 = cp * p[1] - sp * z1, z2 = sp * p[1] + cp * z1;
            return [cx + x1 * scale, cy0 - y2 * scale, z2, p[3]];
          }});
          proj.sort((a, b) => a[2] - b[2]);
          for (const q of proj) {{
            const t = Math.max(0, Math.min(1, q[3]));
            const r = Math.round(77 + t * 178);
            const g = Math.round(157 - t * 60);
            const b = Math.round(255 - t * 200);
            ctx.fillStyle = `rgba(${{r}},${{g}},${{b}},${{(0.35 + 0.65 * t).toFixed(2)}})`;
            ctx.beginPath();
            ctx.arc(q[0], q[1], 2.0 + 3.5 * t, 0, Math.PI * 2);
            ctx.fill();
          }}
        }}
        cv.addEventListener("pointerdown", (e) => {{
          dragging = true; lx = e.clientX; ly = e.clientY;
        }});
        window.addEventListener("pointerup", () => {{ dragging = false; }});
        window.addEventListener("pointermove", (e) => {{
          if (!dragging) return;
          yaw += (e.clientX - lx) * 0.01;
          pitch += (e.clientY - ly) * 0.01;
          lx = e.clientX; ly = e.clientY;
          draw();
        }});
        draw();
      }})();
    </script>
  </section>"""


def _build_glossary_section() -> str:
    rows: list[str] = []
    for key, zh_name, _en_name, zh_desc, _en_desc in _GLOSSARY_TERMS:
        rows.append(
            f'<div class="gloss-item">'
            f'<dt data-i18n="g_t_{key}">{html.escape(zh_name)}</dt>'
            f'<dd data-i18n="g_d_{key}">{html.escape(zh_desc)}</dd>'
            f"</div>"
        )
    return (
        '\n  <details class="card panel glossary">\n'
        '    <summary data-i18n="h_glossary">术语说明（点击展开 / 收起）</summary>\n'
        '    <dl class="gloss-grid">\n      '
        + "\n      ".join(rows)
        + "\n    </dl>\n  </details>"
    )


def render_sweep_report_html(
    receipt: SolveReceipt,
    accounting: SweepAccounting,
    *,
    title: str = "rfauto-helm Sweep Report",
    baseline_wall_s: float | None = None,
    field_hotspots: tuple[np.ndarray, np.ndarray] | None = None,
    gradients: Mapping[str, Any] | None = None,
) -> str:
    """Render a self-contained Zero-CDN Loop Bench v3.1 dual-theme bilingual HTML report."""
    safe_title = html.escape(title)
    sparam_svg = _build_sparam_svg(receipt)
    timing_html = _build_timing_section(accounting)
    eff_grads: Mapping[str, Any] | None = gradients
    if eff_grads is None:
        raw_g = receipt.artifacts.get("gradients")
        if isinstance(raw_g, Mapping):
            eff_grads = raw_g
    sens_html = _build_sensitivity_section(eff_grads)
    hotspot_html = _build_hotspot_canvas_section(field_hotspots)
    glossary_html = _build_glossary_section()

    if baseline_wall_s is not None and baseline_wall_s > 0.0:
        speedup_val = f"{baseline_wall_s / max(accounting.t_total_e2e_s, 1e-9):.2f}x"
        speedup_html = f'<div class="kpi-val ok">{html.escape(speedup_val)}</div>'
    else:
        speedup_html = '<div class="kpi-val muted" data-i18n="v_no_base">无基线</div>'

    if accounting.e_max_db is not None:
        e_max_html = f'<div class="kpi-val ok">{accounting.e_max_db:.2f} dB</div>'
    else:
        e_max_html = '<div class="kpi-val muted" data-i18n="v_no_ref">无参考解</div>'

    safe_src = html.escape(receipt.s_params.source)
    safe_backend = html.escape(accounting.backend_name or receipt.engine_identity.engine)
    sym_key = "v_sym_yes" if accounting.is_complex_symmetric else "v_sym_no"
    sym_zh = "是（复对称 A^T = A）" if accounting.is_complex_symmetric else "否（非互易）"
    total_ms_str = f"{accounting.t_total_e2e_s * 1000.0:.2f}"

    import json as _json

    zh_dict: dict[str, str] = {
        "hdr_badge": "零外部 CDN · 原始物理输出",
        "opt_dark": "Bench Dark（深色台）",
        "opt_light": "Lab Paper（浅色纸）",
        "lang_btn": "EN",
        "k_total": "端到端总耗时",
        "k_speed": "实测加速比",
        "k_anchor": "锚点数 / 频点数",
        "k_skip": "变分跳过数",
        "k_err": "最坏复数误差 E_max_dB",
        "v_no_base": "无基线",
        "v_no_ref": "无参考解",
        "h_sparam": "S 参数幅值响应（原始物理输出，零静默无源强制）",
        "h_time": "端到端分项墙钟总账",
        "t_asm": "矩阵组装",
        "t_equ": "对角均衡",
        "t_fac": "锚点分解",
        "t_dft": "降阶草算",
        "t_ver": "变分核验",
        "t_itr": "迭代精修",
        "timing_only_total": (
            f"本次运行仅记录了端到端总耗时（{total_ms_str} ms），"
            "未拆分各子阶段墙钟耗时，已隐藏空柱状图以避免误导。"
        ),
        "h_sens": "参数伴随灵敏度排序（|dJ/dp|）",
        "h_hotspot": "三维场热点视图（拖拽旋转，零外部 CDN Canvas）",
        "h_meta": "求解与数值门禁元数据",
        "m_be": "后端",
        "m_sym": "互易复对称",
        "m_sub": "PEC/PMC 奇偶模折叠",
        "m_res": "最大外层相对残差",
        "m_var": "最大变分绝对修正",
        "m_fsm": "Roofline 熔断 / 直通",
        "v_sym_yes": "是（复对称 A^T = A）",
        "v_sym_no": "否（非互易）",
        "v_sub_unit": " 个子空间",
        "h_glossary": "术语说明（点击展开 / 收起）",
        "footer_note": (
            "由 rfauto-helm 生成 · 纯确定性频域电磁求解器 · 零外部 CDN · "
            "原始物理输出未做静默无源强制"
        ),
    }
    en_dict: dict[str, str] = {
        "hdr_badge": "Zero-CDN · Raw Physics",
        "opt_dark": "Bench Dark",
        "opt_light": "Lab Paper",
        "lang_btn": "中文",
        "k_total": "End-to-End Time",
        "k_speed": "Measured Speedup",
        "k_anchor": "Anchors / Freqs",
        "k_skip": "Variational Skips",
        "k_err": "Worst Complex Error (E_max_dB)",
        "v_no_base": "No baseline",
        "v_no_ref": "No ref",
        "h_sparam": (
            "S-Parameter Magnitude (raw physical output, zero silent passivity enforcement)"
        ),
        "h_time": "Itemized End-to-End Wall-Time Breakdown",
        "t_asm": "Assemble",
        "t_equ": "Equilibrate",
        "t_fac": "Anchor LU",
        "t_dft": "Draft",
        "t_ver": "Verify",
        "t_itr": "GCRO-DR",
        "timing_only_total": (
            f"Only total wall-clock time ({total_ms_str} ms) was recorded for this run; "
            "per-stage timings were omitted to avoid misleading 0.00 ms bars."
        ),
        "h_sens": "Parameter Adjoint Sensitivity Ranking (|dJ/dp|)",
        "h_hotspot": "3D Field-Hotspot Explorer (drag to rotate, zero-CDN Canvas)",
        "h_meta": "Solver & Numerical Gate Metadata",
        "m_be": "Backend",
        "m_sym": "Reciprocal Symmetry",
        "m_sub": "PEC/PMC Parity Folding",
        "m_res": "Max Outer Rel. Residual",
        "m_var": "Max Variational Correction",
        "m_fsm": "Roofline Fuses / Passthroughs",
        "v_sym_yes": "Yes (A^T = A)",
        "v_sym_no": "No (Non-reciprocal)",
        "v_sub_unit": " subspace" if accounting.n_subspaces == 1 else " subspaces",
        "h_glossary": "Glossary (click to expand / collapse)",
        "footer_note": (
            "Generated by rfauto-helm · Pure deterministic frequency-domain EM solver · "
            "Zero external CDN · Raw physics without silent passivity enforcement"
        ),
    }
    for key, zh_name, en_name, zh_desc, en_desc in _GLOSSARY_TERMS:
        zh_dict[f"tip_{key}"] = f"{zh_name}：{zh_desc}"
        en_dict[f"tip_{key}"] = f"{en_name}: {en_desc}"
        zh_dict[f"g_t_{key}"] = zh_name
        en_dict[f"g_t_{key}"] = en_name
        zh_dict[f"g_d_{key}"] = zh_desc
        en_dict[f"g_d_{key}"] = en_desc

    i18n_json = _json.dumps({"zh": zh_dict, "en": en_dict}, ensure_ascii=False, allow_nan=False)

    return f"""<!DOCTYPE html>
<html lang="zh" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta http-equiv="Content-Security-Policy" content="default-src 'self' 'unsafe-inline'" />
<title>{safe_title}</title>
<style>
  :root, [data-theme="dark"] {{
    color-scheme: dark;
    --canvas: #0B0F16;
    --surface: #121924;
    --raised: #1A2331;
    --plot: #070A10;
    --bezel: #2B384B;
    --t1: #EEF3F9;
    --t2: #A9B6C8;
    --t3: #8C9BB1;
    --accent: #FB923C;
    --int: #4D9DFF;
    --pass: #3DD68C;
    --s11: #F7E54A;
    --s22: #FF8A4C;
    --s21: #5CBCF5;
    --s12: #7BA6FF;
  }}
  [data-theme="light"] {{
    color-scheme: light;
    --canvas: #F1F3F6;
    --surface: #FFFFFF;
    --raised: #F5F7FA;
    --plot: #FFFFFF;
    --bezel: #D4DCE6;
    --t1: #0F141B;
    --t2: #48546A;
    --t3: #5E6B79;
    --accent: #EA580C;
    --int: #1565D8;
    --pass: #0B6E46;
    --s11: #8A7600;
    --s22: #D25A00;
    --s21: #1B82C2;
    --s12: #006DAA;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px; background: var(--canvas); color: var(--t1);
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }}
  .wrap {{ max-width: 980px; margin: 0 auto; }}
  header {{
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    border-bottom: 1px solid var(--bezel); padding-bottom: 12px; margin-bottom: 18px;
    flex-wrap: wrap;
  }}
  .brand {{ border-left: 4px solid var(--accent); padding-left: 12px; }}
  .brand h1 {{ margin: 0; font-size: 20px; }}
  .brand small {{ color: var(--t3); display: block; margin-top: 2px; }}
  .controls {{ display: flex; gap: 8px; align-items: center; }}
  button, select {{
    background: var(--raised); color: var(--t1); border: 1px solid var(--bezel);
    border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer;
  }}
  select option {{ background: var(--raised); color: var(--t1); }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
    gap: 10px; margin-bottom: 16px;
  }}
  .card {{
    background: var(--surface); border: 1px solid var(--bezel);
    border-radius: 8px; padding: 14px;
  }}
  .kpi-label {{
    color: var(--t3); font-size: 11px; margin-bottom: 4px;
    display: flex; align-items: center; gap: 5px;
  }}
  .kpi-val {{ font-size: 20px; font-weight: 600; color: var(--accent); }}
  .kpi-val.ok {{ color: var(--pass); }}
  .kpi-val.muted {{ color: var(--t3); font-size: 15px; font-weight: 500; }}
  .panel {{ margin-bottom: 16px; }}
  .panel h2 {{
    margin: 0 0 10px 0; font-size: 14px; color: var(--t2);
    display: flex; align-items: center; gap: 6px;
  }}
  .term-tip {{
    display: inline-flex; align-items: center; justify-content: center;
    width: 15px; height: 15px; border-radius: 50%;
    border: 1px solid var(--bezel); background: var(--raised); color: var(--t2);
    font-size: 10px; font-weight: 600; cursor: help; flex-shrink: 0;
  }}
  .term-tip:hover, .term-tip:focus-visible {{
    border-color: var(--accent); color: var(--accent); outline: none;
  }}
  .timing-note {{
    padding: 12px; border: 1px dashed var(--bezel); border-radius: 6px;
    background: var(--plot); color: var(--t2); font-size: 12px; line-height: 1.5;
  }}
  svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--bezel); }}
  th {{ color: var(--t3); font-weight: 500; width: 42%; }}
  .th-wrap {{ display: inline-flex; align-items: center; gap: 5px; }}
  .glossary summary {{
    cursor: pointer; font-size: 13px; font-weight: 600; color: var(--t2);
    list-style-position: inside;
  }}
  .gloss-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 10px 16px; margin: 12px 0 0 0;
  }}
  .gloss-item dt {{ font-size: 12px; font-weight: 600; color: var(--t1); margin-bottom: 2px; }}
  .gloss-item dd {{ margin: 0; font-size: 11px; line-height: 1.5; color: var(--t2); }}
  footer {{
    margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--bezel);
    color: var(--t3); font-size: 11px; text-align: center;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>{safe_title}</h1>
      <small>
        rfauto-helm · Apache-2.0 · <span data-i18n="hdr_badge">零外部 CDN · 原始物理输出</span>
        · {safe_src}
      </small>
    </div>
    <div class="controls">
      <select id="themeSel" aria-label="Theme">
        <option value="dark" data-i18n="opt_dark">Bench Dark（深色台）</option>
        <option value="light" data-i18n="opt_light">Lab Paper（浅色纸）</option>
      </select>
      <button id="langBtn" type="button" data-i18n="lang_btn">EN</button>
    </div>
  </header>

  <section class="kpis">
    <div class="card"><div class="kpi-label"><span data-i18n="k_total">端到端总耗时</span></div>
      <div class="kpi-val">{accounting.t_total_e2e_s * 1000.0:.2f} ms</div></div>
    <div class="card"><div class="kpi-label"><span data-i18n="k_speed">实测加速比</span></div>
      {speedup_html}</div>
    <div class="card"><div class="kpi-label">
      <span data-i18n="k_anchor">锚点数 / 频点数</span> {_term_tip("anchor")}</div>
      <div class="kpi-val">{accounting.n_anchors} / {accounting.n_freqs}</div></div>
    <div class="card"><div class="kpi-label">
      <span data-i18n="k_skip">变分跳过数</span> {_term_tip("skip")}</div>
      <div class="kpi-val ok">{accounting.n_variational_skips}</div></div>
    <div class="card"><div class="kpi-label">
      <span data-i18n="k_err">最坏复数误差 E_max_dB</span> {_term_tip("emax")}</div>
      {e_max_html}</div>
  </section>

  <section class="card panel">
    <h2 data-i18n="h_sparam">S 参数幅值响应（原始物理输出，零静默无源强制）</h2>
    {sparam_svg}
  </section>

  <section class="card panel">
    <h2 data-i18n="h_time">端到端分项墙钟总账</h2>
    {timing_html}
  </section>{sens_html}
  {hotspot_html}

  <section class="card panel">
    <h2 data-i18n="h_meta">求解与数值门禁元数据</h2>
    <table>
      <tr><th><span class="th-wrap"><span data-i18n="m_be">后端</span></span></th>
        <td>{safe_backend}</td></tr>
      <tr><th><span class="th-wrap"><span data-i18n="m_sym">互易复对称</span>
        {_term_tip("sym")}</span></th>
        <td data-i18n="{sym_key}">{html.escape(sym_zh)}</td></tr>
      <tr><th><span class="th-wrap"><span data-i18n="m_sub">PEC/PMC 奇偶模折叠</span>
        {_term_tip("fold")}</span></th>
        <td>{accounting.n_subspaces}<span data-i18n="v_sub_unit"> 个子空间</span></td></tr>
      <tr><th><span class="th-wrap"><span data-i18n="m_res">最大外层相对残差</span>
        {_term_tip("res")}</span></th>
        <td>{accounting.max_rel_residual:.3e}</td></tr>
      <tr><th><span class="th-wrap"><span data-i18n="m_var">最大变分绝对修正</span></span></th>
        <td>{accounting.max_var_correction:.3e}</td></tr>
      <tr><th><span class="th-wrap"><span data-i18n="m_fsm">Roofline 熔断 / 直通</span>
        {_term_tip("fsm")}</span></th>
        <td>{accounting.n_fsm_fuses} / {accounting.n_passthroughs}</td></tr>
    </table>
  </section>{glossary_html}

  <footer data-i18n="footer_note">
    由 rfauto-helm 生成 · 纯确定性频域电磁求解器 · 零外部 CDN · 原始物理输出未做静默无源强制
  </footer>
</div>
<script>
  const I18N = {i18n_json};
  let lang = "zh";
  document.getElementById("themeSel").addEventListener("change", (e) => {{
    document.documentElement.setAttribute("data-theme", e.target.value);
  }});
  document.getElementById("langBtn").addEventListener("click", () => {{
    lang = lang === "zh" ? "en" : "zh";
    document.documentElement.setAttribute("lang", lang);
    const dict = I18N[lang];
    document.querySelectorAll("[data-i18n]").forEach((el) => {{
      const k = el.getAttribute("data-i18n");
      if (k && dict[k]) el.textContent = dict[k];
    }});
    document.querySelectorAll("[data-i18n-title]").forEach((el) => {{
      const k = el.getAttribute("data-i18n-title");
      if (k && dict[k]) {{
        el.setAttribute("title", dict[k]);
        el.setAttribute("aria-label", dict[k]);
      }}
    }});
  }});
</script>
</body>
</html>
"""


def write_sweep_report_html(
    path: str | Path,
    receipt: SolveReceipt,
    accounting: SweepAccounting,
    *,
    title: str = "rfauto-helm Sweep Report",
    baseline_wall_s: float | None = None,
    field_hotspots: tuple[np.ndarray, np.ndarray] | None = None,
    gradients: Mapping[str, Any] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        render_sweep_report_html(
            receipt,
            accounting,
            title=title,
            baseline_wall_s=baseline_wall_s,
            field_hotspots=field_hotspots,
            gradients=gradients,
        ),
        encoding="utf-8",
    )
    return target


# ---------------------------------------------------------------------------
# ENH-03: Zero-CDN Loop Bench Smith-Chart Load-Pull / Source-Pull HTML Report
# ---------------------------------------------------------------------------


def _triangulate_smith_points(pts: list[Mapping[str, Any]]) -> list[tuple[int, int, int]]:
    """Deterministic triangulation of Smith points (polar ring connectivity or Delaunay)."""
    n = len(pts)
    if n < 3:
        return []
    coords = np.array([[float(p["gamma_re"]), float(p["gamma_im"])] for p in pts], dtype=np.float64)
    try:
        from scipy.spatial import Delaunay

        tri = Delaunay(coords)
        return [(int(a), int(b), int(c)) for a, b, c in tri.simplices]
    except Exception:
        return []


def _marching_triangles_segments(
    coords: np.ndarray,
    values: np.ndarray,
    tris: list[tuple[int, int, int]],
    level: float,
) -> list[tuple[float, float, float, float]]:
    """Extract exact iso-contour line segments for `level` across a 2D triangulation."""
    segs: list[tuple[float, float, float, float]] = []
    for i0, i1, i2 in tris:
        idx = (i0, i1, i2)
        vs = (float(values[i0]), float(values[i1]), float(values[i2]))
        if not (np.isfinite(vs[0]) and np.isfinite(vs[1]) and np.isfinite(vs[2])):
            continue
        cross: list[tuple[float, float]] = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            va, vb = vs[a], vs[b]
            if (va < level <= vb) or (vb < level <= va):
                denom = vb - va
                if abs(denom) > 1.0e-30:
                    t = (level - va) / denom
                    xa, ya = float(coords[idx[a], 0]), float(coords[idx[a], 1])
                    xb, yb = float(coords[idx[b], 0]), float(coords[idx[b], 1])
                    cross.append((xa + t * (xb - xa), ya + t * (yb - ya)))
        if len(cross) == 2:
            segs.append((cross[0][0], cross[0][1], cross[1][0], cross[1][1]))
    return segs


def _build_smith_chart_layers(
    points: list[Mapping[str, Any]],
    *,
    cx: float = 280.0,
    cy: float = 270.0,
    radius: float = 225.0,
) -> dict[str, Any]:
    """Precompute inline-SVG contours & adjoint gradient arrow data for PAE/Pout/Gain/IMD3."""
    coords = np.array(
        [[float(p["gamma_re"]), float(p["gamma_im"])] for p in points], dtype=np.float64
    )
    tris = _triangulate_smith_points(points)

    def to_px(gx: float, gy: float) -> tuple[float, float]:
        return cx + gx * radius, cy - gy * radius

    metric_specs: list[tuple[str, str, str, str, str, list[float]]] = [
        ("pae_pct", "PAE (%)", "d_pae_dre", "d_pae_dim", "%", [1.0, 3.0, 6.0, 10.0, 15.0]),
        (
            "p_out_dbm",
            "Pout (dBm)",
            "d_pout_dbm_dre",
            "d_pout_dbm_dim",
            "dBm",
            [0.5, 1.0, 2.0, 3.0, 5.0],
        ),
        (
            "gain_db",
            "Gain (dB)",
            "d_pout_dbm_dre",
            "d_pout_dbm_dim",
            "dB",
            [0.5, 1.0, 2.0, 3.0, 5.0],
        ),
    ]
    if any(p.get("imd3_dbc") is not None for p in points):
        metric_specs.append(
            (
                "imd3_dbc",
                "IMD3 (dBc)",
                "d_imd3_dre",
                "d_imd3_dim",
                "dBc",
                [2.0, 4.0, 6.0, 10.0, 15.0],
            )
        )

    layers: dict[str, Any] = {}
    palette = ["#FB923C", "#F59E0B", "#3DD68C", "#5CBCF5", "#818CF8"]
    for mkey, mlabel, gx_k, gy_k, unit, offsets in metric_specs:
        vals = np.array(
            [float(p[mkey]) if p.get(mkey) is not None else np.nan for p in points],
            dtype=np.float64,
        )
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            continue
        is_lower_better = mkey == "imd3_dbc"
        best_val = float(np.min(finite)) if is_lower_better else float(np.max(finite))
        worst_val = float(np.max(finite)) if is_lower_better else float(np.min(finite))
        best_idx = int(np.nanargmin(vals) if is_lower_better else np.nanargmax(vals))

        contour_groups: list[dict[str, Any]] = []
        for c_idx, off in enumerate(offsets):
            lvl = best_val + off if is_lower_better else best_val - off
            if (is_lower_better and lvl > worst_val) or (not is_lower_better and lvl < worst_val):
                continue
            segs = _marching_triangles_segments(coords, vals, tris, lvl)
            if not segs:
                continue
            d_parts: list[str] = []
            for x0, y0, x1, y1 in segs:
                px0, py0 = to_px(x0, y0)
                px1, py1 = to_px(x1, y1)
                d_parts.append(f"M{px0:.1f},{py0:.1f}L{px1:.1f},{py1:.1f}")
            contour_groups.append(
                {
                    "level": round(lvl, 3),
                    "label": f"{lvl:.1f} {unit}",
                    "color": palette[c_idx % len(palette)],
                    "path": "".join(d_parts),
                }
            )

        # Normalized adjoint gradient arrows (pointing uphill for PAE/Pout/Gain, downhill for IMD3)
        raw_grads = []
        for p in points:
            gxr = float(p.get(gx_k) or 0.0)
            gyi = float(p.get(gy_k) or 0.0)
            if is_lower_better:
                gxr, gyi = -gxr, -gyi
            raw_grads.append((gxr, gyi))
        mags = [float(np.hypot(gx, gy)) for gx, gy in raw_grads]
        med_mag = max(float(np.percentile(mags, 75)) if mags else 1.0, 1.0e-12)
        arrows: list[dict[str, float]] = []
        step = max(1, len(points) // 48)
        for idx_p in range(0, len(points), step):
            gx, gy = raw_grads[idx_p]
            mag = float(np.hypot(gx, gy))
            if mag <= 1.0e-12:
                continue
            # Arrow length bounded cleanly in Smith coordinates
            alen = min(0.11, 0.03 + 0.07 * min(mag / med_mag, 1.5))
            ux, uy = gx / mag, gy / mag
            x0, y0 = float(coords[idx_p, 0]), float(coords[idx_p, 1])
            px0, py0 = to_px(x0, y0)
            px1, py1 = to_px(x0 + alen * ux, y0 + alen * uy)
            arrows.append(
                {
                    "x0": round(px0, 1),
                    "y0": round(py0, 1),
                    "x1": round(px1, 1),
                    "y1": round(py1, 1),
                }
            )

        bx, by = to_px(float(coords[best_idx, 0]), float(coords[best_idx, 1]))
        layers[mkey] = {
            "label": mlabel,
            "unit": unit,
            "best_val": round(best_val, 4),
            "best_idx": best_idx,
            "best_px": [round(bx, 1), round(by, 1)],
            "contours": contour_groups,
            "arrows": arrows,
        }
    return layers


def render_load_pull_report_html(
    load_pull_out: Mapping[str, Any],
    *,
    title: str = "rfauto-helm Smith-Chart Load-Pull Report",
) -> str:
    """Render a self-contained Zero-CDN Loop Bench dual-theme bilingual Smith-Chart HTML report."""
    import json as _json

    safe_title = html.escape(title)
    points: list[Mapping[str, Any]] = list(load_pull_out.get("points") or [])
    opt_pae = dict(load_pull_out.get("opt_pae") or {})
    opt_pout = dict(load_pull_out.get("opt_pout") or {})
    pull_mode = str(load_pull_out.get("pull_mode", "load"))
    f0_ghz = float(load_pull_out.get("f0_hz", 3.5e9)) / 1.0e9
    z0_ohm = float(load_pull_out.get("z0_ohm", 50.0))
    n_pts = int(load_pull_out.get("n_points", len(points)))
    n_conv = int(load_pull_out.get("n_converged", n_pts))
    gmax = float(load_pull_out.get("gamma_max", 0.90))
    wall_ms = float(load_pull_out.get("wall_time_ms", 0.0))
    max_res = float(load_pull_out.get("max_rel_residual", 0.0))
    dev_kind = html.escape(str(load_pull_out.get("device_kind", "")))
    case_name = html.escape(str(load_pull_out.get("case", "")))

    cx, cy, radius = 280.0, 270.0, 225.0
    layers = _build_smith_chart_layers(points, cx=cx, cy=cy, radius=radius)

    # Constant resistance & constant reactance circles clipped to |Gamma| <= 1
    r_circles: list[str] = []
    for r_val in (0.2, 0.5, 1.0, 2.0, 5.0):
        rcx = cx + (r_val / (1.0 + r_val)) * radius
        rr = (1.0 / (1.0 + r_val)) * radius
        r_circles.append(
            f'<circle cx="{rcx:.1f}" cy="{cy:.1f}" r="{rr:.1f}" '
            f'fill="none" stroke="var(--bezel)" stroke-width="0.9" opacity="0.75" />'
        )
    x_circles: list[str] = []
    for x_val in (0.2, 0.5, 1.0, 2.0, 5.0):
        xr = (1.0 / x_val) * radius
        for sgn in (1.0, -1.0):
            xcy = cy - sgn * xr
            x_circles.append(
                f'<circle cx="{cx + radius:.1f}" cy="{xcy:.1f}" r="{xr:.1f}" '
                f'fill="none" stroke="var(--bezel)" stroke-width="0.8" '
                f'stroke-dasharray="3 3" opacity="0.65" />'
            )

    # Pre-render default PAE contours & arrows into static SVG for static HTML viewers
    def_key = "pae_pct" if "pae_pct" in layers else next(iter(layers), "p_out_dbm")
    init_layer = layers.get(def_key, {"contours": [], "arrows": [], "best_px": [cx, cy]})
    init_contours_svg = "".join(
        f'<path d="{c["path"]}" fill="none" stroke="{c["color"]}" stroke-width="2" />'
        for c in init_layer.get("contours", [])
    )
    init_arrows_svg = "".join(
        f'<line x1="{a["x0"]}" y1="{a["y0"]}" x2="{a["x1"]}" y2="{a["y1"]}" '
        f'stroke="var(--int)" stroke-width="1.4" marker-end="url(#gradArrow)" opacity="0.85" />'
        for a in init_layer.get("arrows", [])
    )

    pts_js_list = [
        {
            "px": round(cx + float(p["gamma_re"]) * radius, 1),
            "py": round(cy - float(p["gamma_im"]) * radius, 1),
            "gr": round(float(p["gamma_re"]), 4),
            "gi": round(float(p["gamma_im"]), 4),
            "zr": round(float(p["z_re_ohm"]), 2),
            "zi": round(float(p["z_im_ohm"]), 2),
            "pae": round(float(p["pae_pct"]), 3),
            "pout": round(float(p["p_out_dbm"]), 3),
            "gain": round(float(p["gain_db"]), 3),
            "imd3": None if p.get("imd3_dbc") is None else round(float(p["imd3_dbc"]), 3),
            "dpae_r": round(float(p["d_pae_dre"]), 3),
            "dpae_i": round(float(p["d_pae_dim"]), 3),
            "dpout_r": round(float(p["d_pout_dbm_dre"]), 3),
            "dpout_i": round(float(p["d_pout_dbm_dim"]), 3),
            "ok": bool(p["converged"]),
        }
        for p in points
    ]

    z_pae_str = (
        f"{opt_pae.get('z_re_ohm', z0_ohm):.2f} "
        f"{'+' if opt_pae.get('z_im_ohm', 0.0) >= 0 else '-'} "
        f"j{abs(opt_pae.get('z_im_ohm', 0.0)):.2f} Ω"
    )
    z_pout_str = (
        f"{opt_pout.get('z_re_ohm', z0_ohm):.2f} "
        f"{'+' if opt_pout.get('z_im_ohm', 0.0) >= 0 else '-'} "
        f"j{abs(opt_pout.get('z_im_ohm', 0.0)):.2f} Ω"
    )

    i18n_lp = _json.dumps(
        {
            "zh": {
                "hdr_badge": "零外部 CDN · 史密斯圆图 Load-Pull / 伴随梯度",
                "opt_dark": "Bench Dark（深色台）",
                "opt_light": "Lab Paper（浅色纸）",
                "lang_btn": "EN",
                "k_pae": "最大 PAE",
                "k_pout": "最大输出功率 Pout",
                "k_zpae": "最优 PAE 阻抗 Z_opt",
                "k_zpout": "最优 Pout 阻抗 Z_opt",
                "k_conv": "收敛点数 / 耗时",
                "h_smith": "史密斯圆图等高线与伴随梯度矢量场（悬停采样点查看详情）",
                "lbl_arrows": "显示伴随梯度箭头",
                "h_summary": "最优点与求解元数据",
                "hover_hint": "悬停史密斯圆图上的任意采样点查看 Γ、Z_L、PAE、Pout 与精确伴随梯度。",
                "footer_note": (
                    "由 rfauto-helm 生成 · 切线延拓 + 单次 LU 伴随 Load-Pull · 零外部 CDN"
                ),
            },
            "en": {
                "hdr_badge": "Zero-CDN · Smith-Chart Load-Pull & Adjoint Gradients",
                "opt_dark": "Bench Dark",
                "opt_light": "Lab Paper",
                "lang_btn": "中文",
                "k_pae": "Peak PAE",
                "k_pout": "Peak Output Power",
                "k_zpae": "Optimal Z_opt (PAE)",
                "k_zpout": "Optimal Z_opt (Pout)",
                "k_conv": "Converged / Wall Time",
                "h_smith": "Smith-Chart Contours & Adjoint Gradient Vector Field (hover points)",
                "lbl_arrows": "Show Adjoint Gradient Arrows",
                "h_summary": "Optima & Continuation Metadata",
                "hover_hint": (
                    "Hover any Smith-chart sample to inspect Gamma, Z_L, PAE, Pout, "
                    "and adjoint gradient."
                ),
                "footer_note": (
                    "Generated by rfauto-helm · Tangent-Continuation + "
                    "Single-LU Adjoint Load-Pull · Zero CDN"
                ),
            },
        },
        ensure_ascii=False,
        allow_nan=False,
    )
    layers_json = _json.dumps(layers, allow_nan=False)
    pts_json = _json.dumps(pts_js_list, allow_nan=False)
    metric_btns = "".join(
        f'<button type="button" class="m-btn{" active" if mk == def_key else ""}" '
        f'data-metric="{mk}">{html.escape(layers[mk]["label"])}</button>'
        for mk in layers
    )
    bx0, by0 = init_layer["best_px"]

    g_pae_str = (
        f"{float(opt_pae.get('gamma_re', 0.0)):+.4f} "
        f"{float(opt_pae.get('gamma_im', 0.0)):+.4f}j"
    )
    g_pout_str = (
        f"{float(opt_pout.get('gamma_re', 0.0)):+.4f} "
        f"{float(opt_pout.get('gamma_im', 0.0)):+.4f}j"
    )

    return f"""<!DOCTYPE html>
<html lang="zh" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta http-equiv="Content-Security-Policy" content="default-src 'self' 'unsafe-inline'" />
<title>{safe_title}</title>
<style>
  :root, [data-theme="dark"] {{
    color-scheme: dark;
    --canvas: #0B0F16; --surface: #121924; --raised: #1A2331; --plot: #070A10;
    --bezel: #2B384B; --t1: #EEF3F9; --t2: #A9B6C8; --t3: #8C9BB1;
    --accent: #FB923C; --int: #4D9DFF; --pass: #3DD68C;
  }}
  [data-theme="light"] {{
    color-scheme: light;
    --canvas: #F1F3F6; --surface: #FFFFFF; --raised: #F5F7FA; --plot: #FFFFFF;
    --bezel: #D4DCE6; --t1: #0F141B; --t2: #48546A; --t3: #5E6B79;
    --accent: #EA580C; --int: #1565D8; --pass: #0B6E46;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px; background: var(--canvas); color: var(--t1);
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }}
  .wrap {{ max-width: 1020px; margin: 0 auto; }}
  header {{
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    border-bottom: 1px solid var(--bezel); padding-bottom: 12px; margin-bottom: 16px;
    flex-wrap: wrap;
  }}
  .brand {{ border-left: 4px solid var(--accent); padding-left: 12px; }}
  .brand h1 {{ margin: 0; font-size: 20px; }}
  .brand small {{ color: var(--t3); display: block; margin-top: 2px; }}
  .controls {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
  button, select {{
    background: var(--raised); color: var(--t1); border: 1px solid var(--bezel);
    border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer;
  }}
  .m-btn.active {{ border-color: var(--accent); color: var(--accent); font-weight: 600; }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px; margin-bottom: 16px;
  }}
  .card {{
    background: var(--surface); border: 1px solid var(--bezel);
    border-radius: 8px; padding: 14px;
  }}
  .kpi-label {{ color: var(--t3); font-size: 11px; margin-bottom: 4px; }}
  .kpi-val {{ font-size: 18px; font-weight: 600; color: var(--accent); }}
  .kpi-val.ok {{ color: var(--pass); }}
  .smith-grid {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 14px; align-items: start; }}
  @media (max-width: 820px) {{ .smith-grid {{ grid-template-columns: 1fr; }} }}
  .panel {{ margin-bottom: 16px; }}
  .panel h2 {{ margin: 0 0 10px 0; font-size: 14px; color: var(--t2); }}
  .toolbar {{ display: flex; gap: 8px; align-items: center; margin-bottom: 10px; flex-wrap: wrap; }}
  .legend {{
    display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px;
    color: var(--t2); margin-top: 8px;
  }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .leg-swatch {{ width: 14px; height: 3px; border-radius: 2px; display: inline-block; }}
  .inspector {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
    background: var(--plot); border: 1px solid var(--bezel); border-radius: 6px;
    padding: 10px; line-height: 1.65; color: var(--t2); min-height: 150px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 10px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--bezel); }}
  th {{ color: var(--t3); font-weight: 500; }}
  svg {{ width: 100%; height: auto; display: block; }}
  footer {{
    margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--bezel);
    color: var(--t3); font-size: 11px; text-align: center;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>{safe_title}</h1>
      <small>
        rfauto-helm · {case_name} ({dev_kind}) · {pull_mode.upper()}-PULL @ {f0_ghz:.3f} GHz
        · Z0={z0_ohm:.1f} Ω · <span data-i18n="hdr_badge">
          零外部 CDN · 史密斯圆图 Load-Pull / 伴随梯度
        </span>
      </small>
    </div>
    <div class="controls">
      <select id="themeSel" aria-label="Theme">
        <option value="dark" data-i18n="opt_dark">Bench Dark（深色台）</option>
        <option value="light" data-i18n="opt_light">Lab Paper（浅色纸）</option>
      </select>
      <button id="langBtn" type="button" data-i18n="lang_btn">EN</button>
    </div>
  </header>

  <section class="kpis">
    <div class="card"><div class="kpi-label" data-i18n="k_pae">最大 PAE</div>
      <div class="kpi-val ok">{float(opt_pae.get("pae_pct", 0.0)):.2f}%</div></div>
    <div class="card"><div class="kpi-label" data-i18n="k_pout">最大输出功率 Pout</div>
      <div class="kpi-val">{float(opt_pout.get("p_out_dbm", 0.0)):.2f} dBm</div></div>
    <div class="card"><div class="kpi-label" data-i18n="k_zpae">最优 PAE 阻抗 Z_opt</div>
      <div class="kpi-val" style="font-size:15px">{html.escape(z_pae_str)}</div></div>
    <div class="card"><div class="kpi-label" data-i18n="k_zpout">最优 Pout 阻抗 Z_opt</div>
      <div class="kpi-val" style="font-size:15px">{html.escape(z_pout_str)}</div></div>
    <div class="card"><div class="kpi-label" data-i18n="k_conv">收敛点数 / 耗时</div>
      <div class="kpi-val ok">{n_conv}/{n_pts} · {wall_ms:.1f} ms</div></div>
  </section>

  <section class="card panel">
    <h2 data-i18n="h_smith">史密斯圆图等高线与伴随梯度矢量场（悬停采样点查看详情）</h2>
    <div class="toolbar">
      {metric_btns}
      <label style="font-size:12px;color:var(--t2);
          display:inline-flex;align-items:center;gap:5px">
        <input id="arrowChk" type="checkbox" checked />
        <span data-i18n="lbl_arrows">显示伴随梯度箭头</span>
      </label>
    </div>
    <div class="smith-grid">
      <div>
        <svg id="smithSvg" viewBox="0 0 560 540" role="img"
          aria-label="Smith chart load-pull contours">
          <defs>
            <clipPath id="smithClip">
              <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" />
            </clipPath>
            <marker id="gradArrow" viewBox="0 0 8 8" refX="6" refY="4"
              markerWidth="5" markerHeight="5" orient="auto">
              <path d="M0,1 L7,4 L0,7 Z" fill="var(--int)" />
            </marker>
          </defs>
          <rect x="0" y="0" width="560" height="540" fill="var(--plot)" rx="8" />
          <g clip-path="url(#smithClip)">
            {"".join(r_circles)}
            {"".join(x_circles)}
            <line x1="{cx - radius:.1f}" y1="{cy:.1f}" x2="{cx + radius:.1f}" y2="{cy:.1f}"
              stroke="var(--bezel)" stroke-width="1" />
            <g id="contourLayer">{init_contours_svg}</g>
            <g id="arrowLayer">{init_arrows_svg}</g>
          </g>
          <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}"
            fill="none" stroke="var(--t2)" stroke-width="1.5" />
          <g id="ptsLayer"></g>
          <g id="optMarker" transform="translate({bx0:.1f},{by0:.1f})">
            <polygon points="0,-9 3,-3 9,0 3,3 0,9 -3,3 -9,0 -3,-3"
              fill="var(--accent)" stroke="var(--t1)" stroke-width="1.2" />
          </g>
          <text x="{cx + radius + 6:.1f}" y="{cy + 4:.1f}"
            fill="var(--t3)" font-size="11">∞</text>
          <text x="{cx - radius - 14:.1f}" y="{cy + 4:.1f}"
            fill="var(--t3)" font-size="11">0</text>
          <text x="{cx:.1f}" y="{cy - radius - 8:.1f}" text-anchor="middle"
            fill="var(--t3)" font-size="11">+j1</text>
          <text x="{cx:.1f}" y="{cy + radius + 16:.1f}" text-anchor="middle"
            fill="var(--t3)" font-size="11">-j1</text>
        </svg>
        <div id="contourLegend" class="legend"></div>
      </div>
      <div>
        <div id="hoverBox" class="inspector" data-i18n="hover_hint">
          悬停史密斯圆图上的任意采样点查看 Γ、Z_L、PAE、Pout 与精确伴随梯度。
        </div>
        <table>
          <tr><th>|Γ|_max</th><td>{gmax:.3f}</td></tr>
          <tr><th>Max Rel Residual</th><td>{max_res:.3e}</td></tr>
          <tr><th>Γ_opt (PAE)</th><td>{g_pae_str}</td></tr>
          <tr><th>Γ_opt (Pout)</th><td>{g_pout_str}</td></tr>
        </table>
      </div>
    </div>
  </section>

  <footer data-i18n="footer_note">
    由 rfauto-helm 生成 · 切线延拓 + 单次 LU 伴随 Load-Pull · 零外部 CDN
  </footer>
</div>
<script>
  const I18N = {i18n_lp};
  const LAYERS = {layers_json};
  const POINTS = {pts_json};
  let lang = "zh";
  let curMetric = "{def_key}";
  const ns = document.getElementById("smithSvg").namespaceURI;

  function renderMetric(mkey) {{
    curMetric = mkey;
    const layer = LAYERS[mkey];
    if (!layer) return;
    const cGrp = document.getElementById("contourLayer");
    const aGrp = document.getElementById("arrowLayer");
    const leg = document.getElementById("contourLegend");
    cGrp.innerHTML = "";
    aGrp.innerHTML = "";
    leg.innerHTML = "";
    for (const c of layer.contours) {{
      const p = document.createElementNS(ns, "path");
      p.setAttribute("d", c.path);
      p.setAttribute("fill", "none");
      p.setAttribute("stroke", c.color);
      p.setAttribute("stroke-width", "2");
      cGrp.appendChild(p);
      const sp = document.createElement("span");
      sp.className = "leg-item";
      sp.innerHTML = `<span class="leg-swatch" style="background:${{c.color}}"></span>${{c.label}}`;
      leg.appendChild(sp);
    }}
    const showArrows = document.getElementById("arrowChk").checked;
    aGrp.style.display = showArrows ? "" : "none";
    for (const a of layer.arrows) {{
      const ln = document.createElementNS(ns, "line");
      ln.setAttribute("x1", a.x0); ln.setAttribute("y1", a.y0);
      ln.setAttribute("x2", a.x1); ln.setAttribute("y2", a.y1);
      ln.setAttribute("stroke", "var(--int)");
      ln.setAttribute("stroke-width", "1.4");
      ln.setAttribute("marker-end", "url(#gradArrow)");
      ln.setAttribute("opacity", "0.85");
      aGrp.appendChild(ln);
    }}
    const mk = document.getElementById("optMarker");
    mk.setAttribute("transform", `translate(${{layer.best_px[0]}},${{layer.best_px[1]}})`);
    document.querySelectorAll(".m-btn").forEach((b) => {{
      b.classList.toggle("active", b.getAttribute("data-metric") === mkey);
    }});
  }}

  const pGrp = document.getElementById("ptsLayer");
  const hBox = document.getElementById("hoverBox");
  for (const pt of POINTS) {{
    const c = document.createElementNS(ns, "circle");
    c.setAttribute("cx", pt.px); c.setAttribute("cy", pt.py); c.setAttribute("r", "3.2");
    c.setAttribute("fill", pt.ok ? "var(--t2)" : "#EF4444");
    c.setAttribute("opacity", "0.75");
    c.style.cursor = "pointer";
    c.addEventListener("mouseenter", () => {{
      const imdLine = pt.imd3 !== null ? `\\nIMD3 : ${{pt.imd3}} dBc` : "";
      hBox.textContent =
        `Gamma: ${{pt.gr >= 0 ? "+" : ""}}${{pt.gr}} ${{pt.gi >= 0 ? "+" : ""}}${{pt.gi}}j\\n` +
        `Z_L  : ${{pt.zr}} ${{pt.zi >= 0 ? "+" : "-"}} j${{Math.abs(pt.zi).toFixed(2)}} Ohm\\n` +
        `PAE  : ${{pt.pae}} %   (grad: ${{pt.dpae_r}}, ${{pt.dpae_i}})\\n` +
        `Pout : ${{pt.pout}} dBm (grad: ${{pt.dpout_r}}, ${{pt.dpout_i}})\\n` +
        `Gain : ${{pt.gain}} dB${{imdLine}}`;
    }});
    pGrp.appendChild(c);
  }}

  document.querySelectorAll(".m-btn").forEach((btn) => {{
    btn.addEventListener("click", () => renderMetric(btn.getAttribute("data-metric")));
  }});
  document.getElementById("arrowChk").addEventListener("change", () => renderMetric(curMetric));
  document.getElementById("themeSel").addEventListener("change", (e) => {{
    document.documentElement.setAttribute("data-theme", e.target.value);
  }});
  document.getElementById("langBtn").addEventListener("click", () => {{
    lang = lang === "zh" ? "en" : "zh";
    document.documentElement.setAttribute("lang", lang);
    const dict = I18N[lang];
    document.querySelectorAll("[data-i18n]").forEach((el) => {{
      const k = el.getAttribute("data-i18n");
      if (k && dict[k]) el.textContent = dict[k];
    }});
  }});
  renderMetric(curMetric);
</script>
</body>
</html>
"""


def write_load_pull_report_html(
    path: str | Path,
    load_pull_out: Mapping[str, Any],
    *,
    title: str = "rfauto-helm Smith-Chart Load-Pull Report",
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_load_pull_report_html(load_pull_out, title=title), encoding="utf-8")
    return target


__all__ = [
    "render_load_pull_report_html",
    "render_sweep_report_html",
    "write_load_pull_report_html",
    "write_sweep_report_html",
]
