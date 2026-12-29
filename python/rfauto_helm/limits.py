"""Single source of truth for resource/timing limits, error envelopes, and detail compaction.

Provides:
- :class:`ResourceLimits`, :func:`parse_duration_s`, and :func:`load_limits`
- :func:`get_thread_budget`, :func:`set_thread_budget` (wired to Rust `_helm_core`)
- :func:`resource_guard` context manager reusing `determinism._apply_blas_thread_quota`
- :func:`check_memory_budget` reusing `memory_estimator.estimate_peak_memory`
- :class:`HelmStructuredError`, :class:`ResourceLimitExceeded`, :func:`format_error_envelope`
- :func:`compact_payload` (`full`, `verdict` < 500 B, `diagnostic` < 2 KB with disk offload)
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import tempfile
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rfauto_helm.backends.determinism import (
    _apply_blas_thread_quota,
    _restore_blas_thread_quota,
)
from rfauto_helm.solver.memory_estimator import MemoryEstimate, estimate_peak_memory

ERROR_ENVELOPE_SCHEMA = "error_envelope_v1"
_GUARD_LOCK = threading.RLock()
_DURATION_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(ms|s|sec|secs|m|min|mins|h|hr|hrs)?\s*$",
    re.IGNORECASE,
)


class HelmStructuredError(ValueError):
    """Structured error carrying machine-readable code, field, expectation, and remediation."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "INVALID_INPUT",
        field: str | None = None,
        received: Any = None,
        expected: str | None = None,
        remediation: str | None = None,
        exit_code: int = 2,
    ) -> None:
        super().__init__(message)
        self.error_code = str(error_code)
        self.field = field
        self.received = received
        self.expected = expected
        self.remediation = remediation
        self.exit_code = int(exit_code)


class ResourceLimitExceeded(HelmStructuredError):
    """Raised when a solve violates an explicit thread, memory, cache, or timeout cap."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "RESOURCE_LIMIT_EXCEEDED",
        field: str | None = "max_rss_mb",
        received: Any = None,
        expected: str | None = None,
        remediation: str | None = None,
        exit_code: int = 2,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            field=field,
            received=received,
            expected=expected,
            remediation=remediation,
            exit_code=exit_code,
        )


def parse_duration_s(value: str | float | int) -> float:
    """Parse duration string (`'30s'`, `'10min'`, `'2h'`, `'500ms'`) or seconds into float."""
    if isinstance(value, bool):
        raise HelmStructuredError(
            f"Duration cannot be boolean: {value!r}",
            error_code="INVALID_DURATION",
            field="duration",
            received=value,
            expected="non-negative finite number or duration string (e.g. '30s', '10min', '2h')",
        )
    if isinstance(value, (int, float)):
        secs = float(value)
    elif isinstance(value, str):
        m = _DURATION_RE.match(value)
        if not m:
            raise HelmStructuredError(
                f"Invalid duration string: {value!r}",
                error_code="INVALID_DURATION",
                field="duration",
                received=value,
                expected="'30s', '10min', '2h', '500ms', or numeric seconds",
                remediation="Pass a numeric value in seconds or add suffix ms/s/min/h.",
            )
        mag = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        scale = {
            "ms": 1.0e-3,
            "s": 1.0,
            "sec": 1.0,
            "secs": 1.0,
            "m": 60.0,
            "min": 60.0,
            "mins": 60.0,
            "h": 3600.0,
            "hr": 3600.0,
            "hrs": 3600.0,
        }[unit]
        secs = mag * scale
    else:
        raise HelmStructuredError(
            f"Unsupported duration type: {type(value).__name__}",
            error_code="INVALID_DURATION",
            field="duration",
            received=str(value),
            expected="float, int, or str",
        )
    if not math.isfinite(secs) or secs < 0.0:
        raise HelmStructuredError(
            f"Duration must be finite and >= 0, got {value!r}",
            error_code="INVALID_DURATION",
            field="duration",
            received=value,
            expected="finite duration >= 0s",
        )
    return secs


@dataclass(slots=True, frozen=True)
class ResourceLimits:
    """Centralized capacity & timing configuration (single source of truth)."""

    default_threads: int = 0
    max_rss_mb: float | None = None
    batch_workers: int = 0
    tool_timeout_s: float = 600.0
    turn_wait_budget_s: float = 120.0
    rfjit_cache_max_gb: float = 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_threads": int(self.default_threads),
            "max_rss_mb": float(self.max_rss_mb) if self.max_rss_mb is not None else None,
            "batch_workers": int(self.batch_workers),
            "tool_timeout_s": float(self.tool_timeout_s),
            "turn_wait_budget_s": float(self.turn_wait_budget_s),
            "rfjit_cache_max_gb": float(self.rfjit_cache_max_gb),
        }


def _parse_optional_positive_float(raw: Any, field: str) -> float | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        raise HelmStructuredError(
            f"{field} cannot be boolean: {raw!r}",
            error_code="INVALID_LIMIT",
            field=field,
            received=raw,
            expected="positive finite float or null",
        )
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise HelmStructuredError(
            f"Invalid {field}: {raw!r}",
            error_code="INVALID_LIMIT",
            field=field,
            received=raw,
            expected="positive finite float or null",
        ) from exc
    if not math.isfinite(val) or val <= 0.0:
        raise HelmStructuredError(
            f"{field} must be finite and > 0, got {raw!r}",
            error_code="INVALID_LIMIT",
            field=field,
            received=raw,
            expected="positive finite float",
        )
    return val


def _parse_non_negative_int(raw: Any, field: str) -> int:
    if isinstance(raw, bool):
        raise HelmStructuredError(
            f"{field} cannot be boolean: {raw!r}",
            error_code="INVALID_LIMIT",
            field=field,
            received=raw,
            expected="integer >= 0",
        )
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise HelmStructuredError(
                f"{field} must be an exact integer >= 0, got {raw!r}",
                error_code="INVALID_LIMIT",
                field=field,
                received=raw,
                expected="integer >= 0",
            )
        val = int(raw)
    else:
        try:
            val = int(raw)
        except (TypeError, ValueError) as exc:
            raise HelmStructuredError(
                f"Invalid {field}: {raw!r}",
                error_code="INVALID_LIMIT",
                field=field,
                received=raw,
                expected="integer >= 0",
            ) from exc
    if val < 0:
        raise HelmStructuredError(
            f"{field} must be >= 0, got {raw!r}",
            error_code="INVALID_LIMIT",
            field=field,
            received=raw,
            expected="integer >= 0",
        )
    return val


def load_limits(overrides: Mapping[str, Any] | None = None) -> ResourceLimits:
    """Load :class:`ResourceLimits` from `RFAUTO_HELM_*` env vars plus optional overrides."""
    ov = dict(overrides) if overrides else {}

    def _pick(key: str, env_name: str, default: Any) -> Any:
        if key in ov and ov[key] is not None:
            return ov[key]
        env_val = os.environ.get(env_name)
        if env_val is not None and env_val.strip() != "":
            return env_val
        return default

    default_threads = _parse_non_negative_int(
        _pick("default_threads", "RFAUTO_HELM_THREADS", 0), "default_threads"
    )
    max_rss_mb = _parse_optional_positive_float(
        _pick("max_rss_mb", "RFAUTO_HELM_MAX_RSS_MB", None), "max_rss_mb"
    )
    batch_workers = _parse_non_negative_int(
        _pick("batch_workers", "RFAUTO_HELM_BATCH_WORKERS", 0), "batch_workers"
    )
    tool_timeout_s = parse_duration_s(
        _pick("tool_timeout_s", "RFAUTO_HELM_TOOL_TIMEOUT_S", 600.0)
    )
    turn_wait_budget_s = parse_duration_s(
        _pick("turn_wait_budget_s", "RFAUTO_HELM_TURN_WAIT_BUDGET_S", 120.0)
    )
    rfjit_raw = _pick("rfjit_cache_max_gb", "RFAUTO_HELM_RFJIT_CACHE_MAX_GB", 2.0)
    rfjit_cache_max_gb = _parse_optional_positive_float(rfjit_raw, "rfjit_cache_max_gb")
    assert rfjit_cache_max_gb is not None

    return ResourceLimits(
        default_threads=default_threads,
        max_rss_mb=max_rss_mb,
        batch_workers=batch_workers,
        tool_timeout_s=tool_timeout_s,
        turn_wait_budget_s=turn_wait_budget_s,
        rfjit_cache_max_gb=rfjit_cache_max_gb,
    )


def get_thread_budget() -> int:
    """Query the Rust core thread budget (`0` = unrestricted/auto, `>= 1` = explicit cap)."""
    try:
        from rfauto_helm import _helm_core

        return int(_helm_core.get_num_threads_rs())
    except (ImportError, AttributeError):
        raw = os.environ.get("RAYON_NUM_THREADS", "0").strip()
        try:
            return max(0, int(raw))
        except ValueError:
            return 0


def set_thread_budget(n_threads: int) -> int:
    """Set the Rust core thread budget (`0` = auto, `>= 1` = capped pool). Returns previous."""
    target = _parse_non_negative_int(n_threads, "threads")
    try:
        from rfauto_helm import _helm_core

        return int(_helm_core.set_num_threads_rs(target))
    except (ImportError, AttributeError):
        prev = get_thread_budget()
        if target == 0:
            os.environ.pop("RAYON_NUM_THREADS", None)
        else:
            os.environ["RAYON_NUM_THREADS"] = str(target)
        return prev


@contextlib.contextmanager
def resource_guard(
    *,
    threads: int | None = None,
    max_rss_mb: float | None = None,
    deterministic: bool = False,
) -> Iterator[ResourceLimits]:
    """Apply thread budget across Rust + BLAS/OpenBLAS/MKL and restore cleanly on exit.

    Respects `deterministic=True` (forces 1 thread regardless of `threads` or env vars).
    """
    eff_threads_raw = 1 if deterministic else (
        threads if threads is not None else load_limits().default_threads
    )
    eff_threads = _parse_non_negative_int(eff_threads_raw, "threads")
    eff_max_rss = (
        _parse_optional_positive_float(max_rss_mb, "max_rss_mb")
        if max_rss_mb is not None
        else load_limits().max_rss_mb
    )
    limits = load_limits(
        {"default_threads": eff_threads, "max_rss_mb": eff_max_rss}
    )

    if eff_threads == 0:
        yield limits
        return

    with _GUARD_LOCK:
        prev_rust = get_thread_budget()
        set_thread_budget(eff_threads)
        quota_state = _apply_blas_thread_quota(eff_threads, lock_cbwr=bool(deterministic))
        mkl_ctx: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            from rfauto_helm.backends.mkl_pardiso_backend import mkl_local_threads

            mkl_ctx = mkl_local_threads(eff_threads)
        try:
            with mkl_ctx:
                yield limits
        finally:
            _restore_blas_thread_quota(quota_state)
            set_thread_budget(prev_rust)


def check_memory_budget(
    n_dofs: int,
    nnz: int = 0,
    max_rss_mb: float | None = None,
    **kwargs: Any,
) -> MemoryEstimate:
    """Estimate peak RSS and raise :class:`ResourceLimitExceeded` if over `max_rss_mb`."""
    est = estimate_peak_memory(n_dofs, nnz=nnz, **kwargs)
    cap = (
        _parse_optional_positive_float(max_rss_mb, "max_rss_mb")
        if max_rss_mb is not None
        else load_limits().max_rss_mb
    )
    if cap is not None and est.est_peak_total_mb > cap:
        rec_text = (
            " ".join(est.recommendations)
            if est.recommendations
            else "Enable --ooc, use --anchor-precision complex64, or raise --max-rss-mb."
        )
        raise ResourceLimitExceeded(
            f"Estimated peak memory {est.est_peak_total_mb:.1f} MiB exceeds "
            f"max_rss_mb={cap:.1f} MiB (n_dofs={est.n_dofs}, nnz={est.nnz}).",
            error_code="MEMORY_BUDGET_EXCEEDED",
            field="max_rss_mb",
            received=round(est.est_peak_total_mb, 3),
            expected=f"<= {cap:.1f} MiB",
            remediation=rec_text,
            exit_code=2,
        )
    return est


def format_error_envelope(
    exc: BaseException,
    *,
    exit_code: int = 2,
    error_code: str | None = None,
    field: str | None = None,
    received: Any = None,
    expected: str | None = None,
    remediation: str | None = None,
) -> dict[str, Any]:
    """Build a standardized `error_envelope_v1` dict preserving `ok`, `error`, and `exit_code`."""
    if isinstance(exc, HelmStructuredError):
        eff_code = error_code or exc.error_code
        eff_field = field if field is not None else exc.field
        eff_received = received if received is not None else exc.received
        eff_expected = expected if expected is not None else exc.expected
        eff_rem = remediation if remediation is not None else exc.remediation
        eff_exit = int(exc.exit_code)
        msg = str(exc)
    else:
        msg = f"{type(exc).__name__}: {exc}"
        eff_code = error_code or type(exc).__name__.upper()
        eff_field = field
        eff_received = received
        eff_expected = expected
        eff_rem = remediation
        eff_exit = int(exit_code)
    if eff_rem is None:
        if isinstance(exc, FileNotFoundError):
            eff_code = error_code or "FILE_NOT_FOUND"
            eff_rem = "Verify the file path exists and is readable."
        elif isinstance(exc, json.JSONDecodeError):
            eff_code = error_code or "INVALID_JSON"
            eff_rem = "Fix JSON syntax; run `rfauto-helm schema` to inspect valid spec templates."
        elif "freq" in msg.lower():
            eff_rem = "Specify frequencies in Hz with 0 <= f_start < f_stop and n_freqs >= 2."
        elif "unknown" in msg.lower() and "key" in msg.lower():
            eff_rem = "Run `rfauto-helm schema --target all --json` to list allowed keys."
        else:
            eff_rem = "Inspect the error message and run with `--dry-run` or `rfauto-helm schema`."

    return {
        "schema_version": ERROR_ENVELOPE_SCHEMA,
        "ok": False,
        "error": msg,
        "error_code": str(eff_code),
        "field": eff_field,
        "received": eff_received,
        "expected": eff_expected,
        "remediation": eff_rem,
        "exit_code": eff_exit,
    }


def _sanitize_json_value(val: Any) -> Any:
    """Replace non-finite floats (NaN/Inf) with None recursively so allow_nan=False succeeds."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(x) for x in val]
    return val


def _offload_json_artifact(
    artifact_dir: Path,
    key: str,
    value: Any,
) -> dict[str, Any]:
    import time
    import uuid

    artifact_dir.mkdir(parents=True, exist_ok=True)
    safe_val = _sanitize_json_value(value)
    raw = json.dumps(
        safe_val, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    safe_key = re.sub(r"[^a-zA-Z0-9_-]", "_", key)[:40] or "blob"
    out_path = artifact_dir / f"{safe_key}_{digest[:12]}.json"
    if out_path.is_file():
        with contextlib.suppress(OSError):
            if hashlib.sha256(out_path.read_bytes()).hexdigest() == digest:
                return {"path": str(out_path), "sha256": digest, "bytes": len(raw)}
    tmp = out_path.with_name(f"{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(raw)
        last_err: PermissionError | None = None
        for attempt in range(4):
            try:
                os.replace(tmp, out_path)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                if out_path.is_file():
                    with contextlib.suppress(OSError):
                        if hashlib.sha256(out_path.read_bytes()).hexdigest() == digest:
                            last_err = None
                            break
                if attempt < 3:
                    time.sleep(0.01 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
    return {
        "path": str(out_path),
        "sha256": digest,
        "bytes": len(raw),
    }


def _compact_size(obj: Mapping[str, Any]) -> int:
    return len(json.dumps(obj, allow_nan=False, separators=(",", ":")).encode("utf-8"))


def compact_payload(
    payload: Mapping[str, Any],
    detail: str = "full",
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compact solver/audit payload according to `detail` (`full`, `verdict`, `diagnostic`).

    - `full`: returns payload unchanged (100% backward compatible).
    - `verdict`: returns `< 500 B` compact status JSON.
    - `diagnostic`: returns `< 2 KB` compact JSON, offloading oversized entries to disk with
      `{path, sha256, bytes}` pointers.
    """
    mode = str(detail or "full").strip().lower()
    if mode == "full":
        return dict(payload)
    if mode not in ("verdict", "diagnostic"):
        raise HelmStructuredError(
            f"Unsupported detail level {detail!r}; expected 'full', 'verdict', or 'diagnostic'",
            error_code="INVALID_DETAIL",
            field="detail",
            received=detail,
            expected="'full' | 'verdict' | 'diagnostic'",
        )

    if mode == "verdict":
        keep_keys = (
            "ok",
            "error_code",
            "case",
            "archetype",
            "target",
            "mode",
            "n_free_dofs",
            "n_dofs",
            "n_ports",
            "n_freqs",
            "n_factorizations",
            "converged",
            "amr_converged",
            "backend_name",
            "warnings",
            "passivity_max_sv",
            "max_rel_residual",
            "rel_residual",
            "t_total_e2e_s",
            "wall_time_ms",
            "engine_version",
        )
        out: dict[str, Any] = {"detail": "verdict"}
        for k in keep_keys:
            if k in payload and payload[k] is not None:
                v = payload[k]
                if isinstance(v, (bool, int, float, str)):
                    out[k] = (
                        None
                        if isinstance(v, float) and not math.isfinite(v)
                        else (round(v, 6) if isinstance(v, float) else v)
                    )
        if "ok" not in out:
            out["ok"] = bool(payload.get("ok", True))
        if isinstance(payload.get("error"), str) and not out.get("ok", True):
            out["error"] = payload["error"][:140]
        if isinstance(payload.get("metrics"), Mapping):
            m = payload["metrics"]
            for mk in ("p_out_dbm", "gain_db", "pae_pct"):
                if mk in m and isinstance(m[mk], (int, float)):
                    out[mk] = round(float(m[mk]), 4)
        # Guarantee strictly < 500 bytes
        while _compact_size(out) >= 500 and len(out) > 2:
            drop_key = next(
                (k for k in reversed(list(out.keys())) if k not in ("ok", "detail")),
                None,
            )
            if drop_key is None:
                break
            out.pop(drop_key, None)
        return out

    # diagnostic (< 2 KB with disk offload for large blobs)
    art_dir = (
        Path(artifact_dir)
        if artifact_dir is not None
        else Path(tempfile.gettempdir()) / "rfauto_helm_artifacts"
    )
    inline_limits = {
        "regression_diff": 1024,
        "loss_waterfall": 400,
        "model_validity": 400,
    }
    protected_keys = frozenset(
        (
            "ok",
            "detail",
            "case",
            "archetype",
            "command",
            "n_free_dofs",
            "n_ports",
            "n_freqs",
            "error_code",
            "error",
            "artifacts_on_disk",
            "regression_diff",
            "model_validity",
            "loss_waterfall",
        )
    )
    out_diag: dict[str, Any] = {"detail": "diagnostic"}
    offloaded: dict[str, dict[str, Any]] = {}
    large_keys: list[tuple[int, str, Any]] = []
    for k, v in payload.items():
        if v is None:
            continue
        if isinstance(v, (bool, int, float, str)):
            out_diag[k] = (
                None
                if isinstance(v, float) and not math.isfinite(v)
                else (round(v, 8) if isinstance(v, float) else v)
            )
            continue
        v_safe = _sanitize_json_value(v)
        try:
            blob_sz = len(
                json.dumps(v_safe, allow_nan=False, separators=(",", ":")).encode("utf-8")
            )
        except (TypeError, ValueError):
            out_diag[k] = str(v)[:120]
            continue
        limit_sz = inline_limits.get(k, 220)
        if blob_sz > limit_sz:
            offloaded[k] = _offload_json_artifact(art_dir, k, v_safe)
        else:
            out_diag[k] = v_safe
            if k not in inline_limits:
                large_keys.append((blob_sz, k, v_safe))

    if offloaded:
        out_diag["artifacts_on_disk"] = offloaded

    # Phase B: offload largest non-signoff nested fields first (keeping §64 summaries inline)
    large_keys.sort(reverse=True)
    for _sz, k, v in large_keys:
        if _compact_size(out_diag) < 2048:
            break
        out_diag.pop(k, None)
        offloaded[k] = _offload_json_artifact(art_dir, k, v)
        out_diag["artifacts_on_disk"] = offloaded

    # Phase C: shed low-priority verbose scalar telemetry (longest first) before touching §64 keys
    if _compact_size(out_diag) >= 2048:
        shed_cands = sorted(
            (
                (len(json.dumps(v, allow_nan=False, separators=(",", ":")).encode("utf-8")), k)
                for k, v in out_diag.items()
                if k not in protected_keys
            ),
            reverse=True,
        )
        for _sz_s, k_s in shed_cands:
            if _compact_size(out_diag) < 2048:
                break
            out_diag.pop(k_s, None)

    # Phase D: collapse multiple non-signoff offloaded pointers into one direct bundle pointer
    # (never moves inline regression_diff/model_validity/loss_waterfall behind _index!)
    if _compact_size(out_diag) >= 2048 and len(offloaded) > 1:
        idx_ptr = _offload_json_artifact(art_dir, "verbose_artifacts", offloaded)
        out_diag["artifacts_on_disk"] = {"verbose_bundle": idx_ptr}

    # Phase E: last-resort offload of inline §64 keys only if still >= 2048 bytes
    if _compact_size(out_diag) >= 2048:
        for k in ("loss_waterfall", "model_validity", "regression_diff"):
            if _compact_size(out_diag) < 2048:
                break
            if k in out_diag:
                v_s = out_diag.pop(k)
                offloaded[k] = _offload_json_artifact(art_dir, k, v_s)
                b_ptr = _offload_json_artifact(art_dir, "verbose_artifacts", offloaded)
                out_diag["artifacts_on_disk"] = {"verbose_bundle": b_ptr}

    if _compact_size(out_diag) >= 2048:
        while _compact_size(out_diag) >= 2048 and len(out_diag) > 3:
            drop_k = next(
                (
                    k
                    for k in reversed(list(out_diag.keys()))
                    if k not in ("ok", "detail", "artifacts_on_disk")
                ),
                None,
            )
            if drop_k is None:
                break
            out_diag.pop(drop_k, None)
    return out_diag


__all__ = [
    "ERROR_ENVELOPE_SCHEMA",
    "HelmStructuredError",
    "ResourceLimitExceeded",
    "ResourceLimits",
    "check_memory_budget",
    "compact_payload",
    "format_error_envelope",
    "get_thread_budget",
    "load_limits",
    "parse_duration_s",
    "resource_guard",
    "set_thread_budget",
]
