"""Default-on float64 GPU acceleration for CrystalShift XRD (Cmcm 4c).

Default policy ``"auto"`` selects discrete NVIDIA GPUs first (CuPy CUDA
``float64``, then PyOpenCL ``cl_khr_fp64`` on discrete NVIDIA ``0x10DE`` while
deprioritizing integrated unified-memory iGPUs such as AMD ``gfx1036``), with
automatic ``float64`` NumPy CPU fallback when GPU runtimes are absent or OOM.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pymatgen.analysis.diffraction.xrd import ATOMIC_SCATTERING_PARAMS
from pymatgen.core.periodic_table import Element

from orthoxrd.constants import SCATTERING_FACTOR_COEFFICIENT
from orthoxrd.models import ElementFraction, ProfileKind
from orthoxrd.scattering import normalize_composition

DEFAULT_ENV_DEVICE = "ORTHOXRD_DEVICE"
DEFAULT_ENV_GPU_FLAG = "ORTHOXRD_GPU"
DEFAULT_ENV_SYNRAD_GPU = "SYNRAD_GPU"
DEFAULT_ENV_SILX_OPENCL = "SILX_OPENCL"
_DISABLE_TOKENS = frozenset({"0", "false", "no", "off", "none", "disable", "disabled", "cpu"})
NVIDIA_VENDOR_ID = 0x10DE
_MAX_VRAM_FRACTION = 0.60
_MAX_CHUNK_BYTES = 1536 * 1024 * 1024
_DEFAULT_VRAM_BYTES = 1536 * 1024 * 1024
_VALIDATION_ERRORS = (ValueError, TypeError, KeyError, IndexError, FileNotFoundError)
_VALID_PROFILE_KINDS = frozenset({"gaussian", "lorentzian", "pseudo_voigt"})
# Empirical crossovers on RTX 5060 Ti vs 32T CPU: tiny kernels stay on CPU.
_FORM_FACTOR_GPU_MIN_ELEMENTS = 8_192
_CMCM_4C_GPU_MIN_EVALS = 16_384
_UNIT_F2_GPU_MIN_EVALS = 32_768
_SPECTRA_GPU_MIN_WORK = 4_096
_FIT_CHI2_GPU_MIN_ELEMENTS = 32_768

_thread_state = threading.local()
_init_lock = threading.RLock()
_opencl_exec_lock = threading.RLock()
_cupy_state: dict[str, Any] | None = None
_opencl_state: dict[str, Any] | None = None
_cp: Any = None
_cl: Any = None
_cupy_import_attempted = False
_opencl_import_attempted = False


def _ensure_cupy() -> Any:
    """Lazily import cupy on demand without touching CUDA DLLs during CPU-only runs."""
    global _cp, _cupy_import_attempted
    if _cp is not None:
        return _cp
    with _init_lock:
        if _cp is not None:
            return _cp
        if _cupy_import_attempted and sys.modules.get("cupy") is None:
            return None
        _cupy_import_attempted = True
        try:
            import cupy as cp_mod  # type: ignore[import-not-found]
        except Exception:
            _cp = None
        else:
            _cp = cp_mod
        return _cp


def _ensure_opencl() -> Any:
    """Lazily import pyopencl on demand without touching OpenCL DLLs during CPU-only runs."""
    global _cl, _opencl_import_attempted
    if _cl is not None:
        return _cl
    with _init_lock:
        if _cl is not None:
            return _cl
        if _opencl_import_attempted and sys.modules.get("pyopencl") is None:
            return None
        _opencl_import_attempted = True
        try:
            import pyopencl as cl_mod  # type: ignore[import-not-found]
        except Exception:
            _cl = None
        else:
            _cl = cl_mod
        return _cl


def clear_gpu_cache() -> None:
    """Release cached GPU memory pools without triggering CUDA/OpenCL DLL imports."""
    cp = sys.modules.get("cupy")
    if cp is not None:
        with contextlib.suppress(Exception):
            cp.get_default_memory_pool().free_all_blocks()
        with contextlib.suppress(Exception):
            cp.get_default_pinned_memory_pool().free_all_blocks()


def _is_explicit_gpu_request(requested: str) -> bool:
    return requested in {"cuda", "opencl", "gpu"}


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    cp = sys.modules.get("cupy")
    if cp is not None:
        oom_cls = getattr(
            getattr(getattr(cp, "cuda", None), "memory", None),
            "OutOfMemoryError",
            None,
        )
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    cl = sys.modules.get("pyopencl")
    if cl is not None:
        cl_mem_err = getattr(cl, "MemoryError", None)
        if cl_mem_err is not None and isinstance(exc, cl_mem_err):
            return True
    msg = str(exc).lower()
    return "out of memory" in msg or "mem_object_allocation_failure" in msg


@dataclass(frozen=True, slots=True)
class BackendInfo:
    backend: str
    device_name: str
    platform_name: str
    vendor_id: int
    compute_units: int
    dedicated_memory_bytes: int
    supports_fp64: bool
    requested: str


def _normalize_device_token(raw: str) -> str:
    token = raw.strip().lower()
    if token in {"", "auto", "default"}:
        return "auto"
    if token in {"gpu", "cuda", "cupy"}:
        return "cuda" if token == "cupy" else token
    if token in {"opencl", "cl", "pyopencl"}:
        return "opencl"
    if token in {"cpu", "numpy", "none", "off", "0", "false"}:
        return "cpu"
    raise ValueError(
        f"Unsupported compute device {token!r}; expected auto, cuda, opencl, or cpu"
    )


def _is_silx_opencl_disabled() -> bool:
    val = os.environ.get(DEFAULT_ENV_SILX_OPENCL, "").strip().lower()
    return val in _DISABLE_TOKENS


def _resolve_env_device() -> str:
    env_dev = os.environ.get(DEFAULT_ENV_DEVICE, "").strip().lower()
    env_flag = os.environ.get(DEFAULT_ENV_GPU_FLAG, "").strip().lower()
    env_synrad = os.environ.get(DEFAULT_ENV_SYNRAD_GPU, "").strip().lower()

    if env_dev:
        normalized = _normalize_device_token(env_dev)
        if normalized != "auto":
            return normalized

    if env_flag:
        if env_flag in _DISABLE_TOKENS:
            return "cpu"
        if env_flag in {"1", "true", "yes", "on", "gpu"}:
            return "auto"
        if env_flag not in {"auto", "default"}:
            return _normalize_device_token(env_flag)

    if env_synrad:
        if env_synrad in _DISABLE_TOKENS:
            return "cpu"
        if env_synrad in {"1", "true", "yes", "on", "gpu", "auto", "default"}:
            return "auto"
        return _normalize_device_token(env_synrad)

    return "auto"


def _normalize_requested_device(device: str | None = None) -> str:
    if device is not None:
        if not isinstance(device, str):
            raise TypeError(f"device must be a string or None; got {type(device).__name__}")
        normalized = _normalize_device_token(device)
        if normalized != "auto":
            return normalized
        return _resolve_env_device()

    override = getattr(_thread_state, "device_override", None)
    if override is not None:
        normalized = _normalize_device_token(str(override))
        if normalized != "auto":
            return normalized
    return _resolve_env_device()


@contextlib.contextmanager
def device_context(device: str | None) -> Iterator[None]:
    """Override the active CrystalShift XRD compute device within a thread block."""
    previous = getattr(_thread_state, "device_override", None)
    if device is None:
        next_override: str | None = None
    else:
        if not isinstance(device, str):
            raise TypeError(f"device must be a string or None; got {type(device).__name__}")
        next_override = _normalize_device_token(device)
    _thread_state.device_override = next_override
    try:
        yield
    finally:
        _thread_state.device_override = previous


def score_opencl_device(platform: Any, device: Any) -> tuple[int, int, int, int, int]:
    """Rank OpenCL GPU devices: discrete NVIDIA >> dedicated GPU >> integrated iGPU."""
    plat_name = str(getattr(platform, "name", "") or "").upper()
    dev_name = str(getattr(device, "name", "") or "").upper()
    dev_vendor = str(getattr(device, "vendor", "") or "").upper()
    vendor_id = int(getattr(device, "vendor_id", 0) or 0)
    unified_mem = bool(getattr(device, "host_unified_memory", False))
    compute_units = int(getattr(device, "max_compute_units", 0) or 0)
    global_mem = int(getattr(device, "global_mem_size", 0) or 0)
    extensions = str(getattr(device, "extensions", "") or "")
    double_cfg = int(getattr(device, "double_fp_config", 0) or 0)
    supports_fp64 = int("cl_khr_fp64" in extensions or double_cfg != 0)

    is_nvidia = (
        vendor_id == NVIDIA_VENDOR_ID
        or "NVIDIA" in plat_name
        or "NVIDIA" in dev_name
        or "NVIDIA" in dev_vendor
        or "RTX" in dev_name
        or "GEFORCE" in dev_name
    )
    is_igpu = (
        unified_mem
        or "GFX1036" in dev_name
        or ("RADEON(TM) GRAPHICS" in dev_name and compute_units <= 4)
        or "UHD GRAPHICS" in dev_name
    )
    discrete_tier = 2 if (is_nvidia and not unified_mem) else (1 if not is_igpu else 0)
    nvidia_tier = 1 if is_nvidia else 0
    capped_mem_mib = min(global_mem // (1024 * 1024), 32 * 1024)
    return (supports_fp64, discrete_tier, nvidia_tier, compute_units, capped_mem_mib)


def select_opencl_device(
    platforms: Sequence[Any] | None = None,
) -> tuple[Any, Any, int, int, tuple[int, ...]] | None:
    """Select the highest-ranked fp64-capable discrete OpenCL GPU device."""
    cl = _ensure_opencl() if platforms is None else _cl
    if platforms is None:
        if cl is None:
            return None
        try:
            platforms = list(cl.get_platforms())
        except Exception:
            return None

    candidates: list[tuple[tuple[int, ...], int, int, Any, Any]] = []
    for p_idx, plat in enumerate(platforms):
        try:
            devices = (
                plat.get_devices(device_type=cl.device_type.GPU)
                if cl is not None
                else plat.get_devices()
            )
        except Exception:
            try:
                devices = plat.get_devices()
            except Exception:
                continue
        for d_idx, dev in enumerate(devices):
            score = score_opencl_device(plat, dev)
            if score[0] <= 0 or score[1] <= 0:
                continue
            candidates.append((score, p_idx, d_idx, plat, dev))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], -item[1], -item[2]), reverse=True)
    score, p_idx, d_idx, plat, dev = candidates[0]
    return plat, dev, p_idx, d_idx, score


def _init_cupy() -> dict[str, Any]:
    global _cupy_state
    if _cupy_state is not None:
        return _cupy_state
    with _init_lock:
        if _cupy_state is not None:
            return _cupy_state
        cp = _ensure_cupy()
        if cp is None:
            _cupy_state = {"available": False, "reason": "cupy not installed"}
            return _cupy_state
        try:
            count = int(cp.cuda.runtime.getDeviceCount())
            if count <= 0:
                _cupy_state = {"available": False, "reason": "no CUDA devices"}
                return _cupy_state
            ranked: list[tuple[tuple[int, int, int], int, dict[str, Any]]] = []
            for idx in range(count):
                props = cp.cuda.runtime.getDeviceProperties(idx)
                raw_name = props.get("name", b"")
                name = (
                    raw_name.decode("utf-8", errors="replace")
                    if isinstance(raw_name, bytes)
                    else str(raw_name)
                )
                integrated = int(props.get("integrated", 0) or 0)
                sms = int(props.get("multiProcessorCount", 0) or 0)
                total_mem = int(props.get("totalGlobalMem", 0) or 0)
                upper = name.upper()
                is_nv = (
                    1
                    if (
                        ("NVIDIA" in upper or "RTX" in upper or "GEFORCE" in upper)
                        and integrated == 0
                    )
                    else 0
                )
                key = (1 - integrated, is_nv, sms * 10_000 + (total_mem // (1024 * 1024)))
                ranked.append((
                    key,
                    idx,
                    {
                        "name": name,
                        "sms": sms,
                        "total_mem": total_mem,
                    },
                ))
            ranked.sort(key=lambda item: item[0], reverse=True)
            last_exc: Exception | None = None
            for _key, cand_idx, cand_props in ranked:
                try:
                    with cp.cuda.Device(cand_idx):
                        probe = cp.asarray([1.0, 2.0], dtype=cp.float64)
                        if float(cp.sum(probe).get()) != 3.0:
                            raise RuntimeError("CUDA float64 probe failed")
                    _cupy_state = {
                        "available": True,
                        "device_index": cand_idx,
                        "device_name": cand_props["name"],
                        "compute_units": cand_props["sms"],
                        "total_mem": cand_props["total_mem"],
                    }
                    return _cupy_state
                except Exception as exc:
                    last_exc = exc
            _cupy_state = {
                "available": False,
                "reason": str(last_exc) if last_exc else "CUDA probe failed",
            }
        except Exception as exc:
            _cupy_state = {"available": False, "reason": str(exc)}
        return _cupy_state


_OPENCL_KERNEL_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__kernel void eval_cmcm_4c_f64(
    __global const int* hkls,
    __global const double* y_vals,
    __global const double* form_factors,
    const int n_hkl,
    __global double* out_re,
    __global double* out_im,
    __global double* out_f2
) {
    const int gid = get_global_id(0);
    const int state_idx = gid / n_hkl;
    const int hkl_idx = gid % n_hkl;
    const double h = (double)hkls[hkl_idx * 3 + 0];
    const double k = (double)hkls[hkl_idx * 3 + 1];
    const double l = (double)hkls[hkl_idx * 3 + 2];
    const double y = y_vals[state_idx];
    const double ff = form_factors[gid];
    const double two_pi = 6.28318530717958647692;

    const double p0 = two_pi * (k * y + 0.25 * l);
    const double p1 = two_pi * (-k * y + 0.75 * l);
    const double p2 = two_pi * (0.5 * h + k * (0.5 + y) + 0.25 * l);
    const double p3 = two_pi * (0.5 * h + k * (0.5 - y) + 0.75 * l);

    const double re = ff * (cos(p0) + cos(p1) + cos(p2) + cos(p3));
    const double im = ff * (sin(p0) + sin(p1) + sin(p2) + sin(p3));
    double f2 = re * re + im * im;
    if (fabs(f2) < 1e-12) {
        f2 = 0.0;
    }
    out_re[gid] = re;
    out_im[gid] = im;
    out_f2[gid] = f2;
}

__kernel void eval_powder_spectra_f64(
    __global const double* x_grid,
    __global const double* centers_2d,
    __global const double* weights_2d,
    const int n_points,
    const int n_peaks,
    const double fwhm_deg,
    const double inv_sigma,
    const double inv_gamma,
    const int kind_code,
    const double eta,
    __global double* out_spectra
) {
    const int gid = get_global_id(0);
    const int frame_idx = gid / n_points;
    const int pt_idx = gid % n_points;
    const double x = x_grid[pt_idx];
    if (isnan(x)) {
        out_spectra[gid] = x;
        return;
    }
    const int base_off = frame_idx * n_peaks;
    const double cutoff = 20.0 * fwhm_deg;
    const double one_minus_eta = 1.0 - eta;
    double acc = 0.0;

    for (int k = 0; k < n_peaks; ++k) {
        const double w = weights_2d[base_off + k];
        if (!(w > 0.0)) {
            continue;
        }
        const double delta = x - centers_2d[base_off + k];
        if (!(fabs(delta) <= cutoff)) {
            continue;
        }
        double prof = 0.0;
        if (kind_code == 0) {
            const double u = delta * inv_sigma;
            prof = exp(-0.5 * u * u);
        } else if (kind_code == 1) {
            const double v = delta * inv_gamma;
            prof = 1.0 / (1.0 + v * v);
        } else {
            const double u = delta * inv_sigma;
            const double v = delta * inv_gamma;
            const double g = exp(-0.5 * u * u);
            const double lor = 1.0 / (1.0 + v * v);
            prof = eta * lor + one_minus_eta * g;
        }
        acc += w * prof;
    }
    out_spectra[gid] = acc;
}
"""


def _init_opencl() -> dict[str, Any]:
    global _opencl_state
    if _opencl_state is not None:
        return _opencl_state
    with _init_lock:
        if _opencl_state is not None:
            return _opencl_state
        cl = _ensure_opencl()
        if cl is None:
            _opencl_state = {"available": False, "reason": "pyopencl not installed"}
            return _opencl_state
        try:
            selected = select_opencl_device()
            if selected is None:
                _opencl_state = {"available": False, "reason": "no fp64 OpenCL GPU device"}
                return _opencl_state
            plat, dev, p_idx, d_idx, score = selected
            ctx = cl.Context([dev])
            queue = cl.CommandQueue(ctx)
            prg = cl.Program(ctx, _OPENCL_KERNEL_SRC).build()
            _opencl_state = {
                "available": True,
                "platform_index": p_idx,
                "device_index": d_idx,
                "platform_name": str(getattr(plat, "name", "")),
                "device_name": str(getattr(dev, "name", "")),
                "vendor_id": int(getattr(dev, "vendor_id", 0) or 0),
                "compute_units": int(getattr(dev, "max_compute_units", 0) or 0),
                "global_mem": int(getattr(dev, "global_mem_size", 0) or 0),
                "unified_mem": bool(getattr(dev, "host_unified_memory", False)),
                "score": score,
                "context": ctx,
                "queue": queue,
                "sf_kernel": cl.Kernel(prg, "eval_cmcm_4c_f64"),
                "spec_kernel": cl.Kernel(prg, "eval_powder_spectra_f64"),
            }
        except Exception as exc:
            _opencl_state = {"available": False, "reason": str(exc)}
        return _opencl_state


def resolve_backend(device: str | None = None) -> BackendInfo:
    """Resolve active CrystalShift XRD compute backend with graceful CPU fallback."""
    requested = _normalize_requested_device(device)
    if requested == "cpu":
        return BackendInfo(
            backend="cpu",
            device_name="CPU (NumPy float64)",
            platform_name="Python/NumPy",
            vendor_id=0,
            compute_units=os.cpu_count() or 1,
            dedicated_memory_bytes=0,
            supports_fp64=True,
            requested=requested,
        )

    if requested in {"auto", "gpu", "cuda"}:
        cu = _init_cupy()
        if cu.get("available"):
            return BackendInfo(
                backend="cuda",
                device_name=str(cu["device_name"]),
                platform_name="NVIDIA CUDA (CuPy)",
                vendor_id=NVIDIA_VENDOR_ID,
                compute_units=int(cu["compute_units"]),
                dedicated_memory_bytes=int(cu["total_mem"]),
                supports_fp64=True,
                requested=requested,
            )
        if requested == "cuda":
            return BackendInfo(
                backend="cpu",
                device_name="CPU fallback (CUDA unavailable)",
                platform_name="Python/NumPy",
                vendor_id=0,
                compute_units=os.cpu_count() or 1,
                dedicated_memory_bytes=0,
                supports_fp64=True,
                requested=requested,
            )

    if requested in {"auto", "gpu", "opencl"}:
        if requested in {"auto", "gpu"} and _is_silx_opencl_disabled():
            cl_info: dict[str, Any] = {"available": False, "reason": "SILX_OPENCL disabled"}
        else:
            cl_info = _init_opencl()
        if cl_info.get("available"):
            return BackendInfo(
                backend="opencl",
                device_name=str(cl_info["device_name"]),
                platform_name=str(cl_info["platform_name"]),
                vendor_id=int(cl_info["vendor_id"]),
                compute_units=int(cl_info["compute_units"]),
                dedicated_memory_bytes=(
                    0 if cl_info["unified_mem"] else int(cl_info["global_mem"])
                ),
                supports_fp64=True,
                requested=requested,
            )
        if requested == "opencl":
            return BackendInfo(
                backend="cpu",
                device_name="CPU fallback (OpenCL unavailable)",
                platform_name="Python/NumPy",
                vendor_id=0,
                compute_units=os.cpu_count() or 1,
                dedicated_memory_bytes=0,
                supports_fp64=True,
                requested=requested,
            )

    return BackendInfo(
        backend="cpu",
        device_name="CPU (NumPy float64)",
        platform_name="Python/NumPy",
        vendor_id=0,
        compute_units=os.cpu_count() or 1,
        dedicated_memory_bytes=0,
        supports_fp64=True,
        requested=requested,
    )


def get_gpu_status(device: str | None = None) -> dict[str, Any]:
    """Return active backend and hardware capability metadata without probing disabled backends."""
    active = resolve_backend(device)
    if active.requested == "cpu":
        cu: dict[str, Any] = {"available": False}
        cl_info: dict[str, Any] = {"available": False}
    else:
        probe_cuda = active.requested in {"auto", "gpu", "cuda"} or _resolve_env_device() != "cpu"
        probe_opencl = active.requested == "opencl" or (
            not _is_silx_opencl_disabled()
            and (active.requested in {"auto", "gpu"} or _resolve_env_device() != "cpu")
        )
        cu = _init_cupy() if probe_cuda else {"available": False}
        cl_info = _init_opencl() if probe_opencl else {"available": False}
    return {
        "default_policy": "auto",
        "active_backend": active.backend,
        "device_name": active.device_name,
        "platform_name": active.platform_name,
        "compute_units": active.compute_units,
        "dedicated_memory_bytes": active.dedicated_memory_bytes,
        "supports_fp64": active.supports_fp64,
        "cuda_available": bool(cu.get("available", False)),
        "opencl_available": bool(cl_info.get("available", False)),
    }


def gpu_info(device: str | None = None) -> dict[str, Any]:
    """Alias for ``get_gpu_status``."""
    return get_gpu_status(device)


def _vram_budget_bytes(backend: str) -> int:
    if backend == "cuda":
        cu = _init_cupy()
        cp = _ensure_cupy()
        if cu.get("available") and cp is not None:
            try:
                with cp.cuda.Device(int(cu["device_index"])):
                    free_b, _total_b = cp.cuda.runtime.memGetInfo()
                return max(
                    64 * 1024 * 1024,
                    min(int(free_b * _MAX_VRAM_FRACTION), _MAX_CHUNK_BYTES),
                )
            except Exception:
                pass
    if backend == "opencl":
        cl_info = _init_opencl()
        if cl_info.get("available"):
            mem = int(cl_info.get("global_mem", _DEFAULT_VRAM_BYTES))
            return max(
                64 * 1024 * 1024,
                min(int(mem * _MAX_VRAM_FRACTION), _MAX_CHUNK_BYTES),
            )
    return _DEFAULT_VRAM_BYTES


def prepare_composition_params(
    composition: Sequence[ElementFraction],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Pre-extract Cromer-Mann tables for normalized composition elements."""
    normalized = normalize_composition(composition)
    fractions: list[float] = []
    zs: list[float] = []
    cromer_a: list[list[float]] = []
    cromer_b: list[list[float]] = []
    for item in normalized:
        if item.symbol not in ATOMIC_SCATTERING_PARAMS:
            raise ValueError(f"no XRD scattering parameters for {item.symbol}")
        pairs = ATOMIC_SCATTERING_PARAMS[item.symbol]
        a_row = [float(pair[0]) for pair in pairs[:4]]
        b_row = [float(pair[1]) for pair in pairs[:4]]
        while len(a_row) < 4:
            a_row.append(0.0)
            b_row.append(0.0)
        fractions.append(float(item.fraction))
        zs.append(float(Element(item.symbol).Z))
        cromer_a.append(a_row)
        cromer_b.append(b_row)
    return (
        np.ascontiguousarray(fractions, dtype=np.float64),
        np.ascontiguousarray(zs, dtype=np.float64),
        np.ascontiguousarray(cromer_a, dtype=np.float64),
        np.ascontiguousarray(cromer_b, dtype=np.float64),
    )


def _coerce_hkls_int32(
    hkls: NDArray[np.int32] | Sequence[tuple[int, int, int]],
) -> NDArray[np.int32]:
    arr = np.asarray(hkls, dtype=np.int32)
    if arr.size == 0:
        if arr.ndim == 2 and arr.shape[1] not in (0, 3):
            raise ValueError(f"hkls must have shape (M, 3), got {arr.shape}")
        if arr.ndim > 2:
            raise ValueError(f"hkls must be 1D or 2D with 3 columns, got {arr.shape}")
        return np.zeros((0, 3), dtype=np.int32)
    if arr.ndim == 1:
        if arr.shape[0] != 3:
            raise ValueError(f"1D hkls must have length 3, got {arr.shape[0]}")
        return np.ascontiguousarray(arr.reshape(1, 3), dtype=np.int32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"hkls must have shape (M, 3), got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.int32)


def _composition_form_factors_xp(
    xp: Any,
    s_flat: NDArray[np.float64],
    fracs: NDArray[np.float64],
    zs: NDArray[np.float64],
    ca: NDArray[np.float64],
    cb: NDArray[np.float64],
) -> Any:
    s2 = xp.asarray(s_flat, dtype=xp.float64) ** 2
    fr = xp.asarray(fracs, dtype=xp.float64)
    z = xp.asarray(zs, dtype=xp.float64)
    ca_d = xp.asarray(ca, dtype=xp.float64)
    cb_d = xp.asarray(cb, dtype=xp.float64)
    exp_d = xp.exp(-s2[:, None, None] * cb_d[None, :, :])
    sum_ab = xp.sum(ca_d[None, :, :] * exp_d, axis=2)
    f_elem = z[None, :] - SCATTERING_FACTOR_COEFFICIENT * s2[:, None] * sum_ab
    return f_elem @ fr


def evaluate_composition_form_factors(
    composition: Sequence[ElementFraction],
    s_values: NDArray[np.float64],
    *,
    device: str | None = None,
    prepared: tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]
    | None = None,
) -> NDArray[np.float64]:
    """Evaluate effective X-ray form factors f_eff(s) in float64 on GPU or CPU."""
    requested = _normalize_requested_device(device)
    s_arr = np.ascontiguousarray(s_values, dtype=np.float64)
    if np.any(~np.isfinite(s_arr)) or np.any(s_arr < 0.0):
        raise ValueError("s must be non-negative")
    orig_shape = s_arr.shape
    s_flat = s_arr.reshape(-1)
    if s_flat.size == 0:
        return np.zeros(orig_shape, dtype=np.float64)

    fracs, zs, ca, cb = (
        prepare_composition_params(composition) if prepared is None else prepared
    )
    if requested == "cpu" or s_flat.size < _FORM_FACTOR_GPU_MIN_ELEMENTS:
        return _composition_form_factors_xp(np, s_flat, fracs, zs, ca, cb).reshape(orig_shape)

    info = resolve_backend(device)
    if info.backend == "cuda":
        cu = _init_cupy()
        cp = _ensure_cupy()
        if cu.get("available") and cp is not None:
            try:
                with cp.cuda.Device(int(cu["device_index"])):
                    out = cp.asnumpy(_composition_form_factors_xp(cp, s_flat, fracs, zs, ca, cb))
                    return out.reshape(orig_shape)
            except _VALIDATION_ERRORS:
                raise
            except Exception as exc:
                if _is_oom_error(exc):
                    clear_gpu_cache()
                elif _is_explicit_gpu_request(info.requested):
                    raise

    return _composition_form_factors_xp(np, s_flat, fracs, zs, ca, cb).reshape(orig_shape)


def _cmcm_4c_cpu(
    hkls_arr: NDArray[np.int32],
    y_arr: NDArray[np.float64],
    ff_2d: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    h = hkls_arr[:, 0].astype(np.float64)[np.newaxis, :]
    k = hkls_arr[:, 1].astype(np.float64)[np.newaxis, :]
    l = hkls_arr[:, 2].astype(np.float64)[np.newaxis, :]
    y = y_arr[:, np.newaxis]
    two_pi = 2.0 * math.pi
    p0 = two_pi * (k * y + 0.25 * l)
    p1 = two_pi * (-k * y + 0.75 * l)
    p2 = two_pi * (0.5 * h + k * (0.5 + y) + 0.25 * l)
    p3 = two_pi * (0.5 * h + k * (0.5 - y) + 0.75 * l)
    re = ff_2d * (np.cos(p0) + np.cos(p1) + np.cos(p2) + np.cos(p3))
    im = ff_2d * (np.sin(p0) + np.sin(p1) + np.sin(p2) + np.sin(p3))
    f2 = re * re + im * im
    f2 = np.where(np.abs(f2) < 1e-12, 0.0, f2)
    return re, im, f2


def evaluate_cmcm_4c_batch(
    hkls: NDArray[np.int32] | Sequence[tuple[int, int, int]],
    y_values: NDArray[np.float64] | Sequence[float],
    form_factors: NDArray[np.float64] | float = 1.0,
    *,
    device: str | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate Cmcm 4c (re, im, F^2) across (N_states, M_hkl) in float64."""
    requested = _normalize_requested_device(device)
    hkls_arr = _coerce_hkls_int32(hkls)
    y_raw = np.asarray(y_values, dtype=np.float64)
    if y_raw.ndim > 1:
        raise ValueError(f"y_values must be 1D, got shape {y_raw.shape}")
    y_arr = np.ascontiguousarray(y_raw.reshape(-1), dtype=np.float64)
    n_states = y_arr.shape[0]
    n_hkl = hkls_arr.shape[0]
    if n_states == 0 or n_hkl == 0:
        empty = np.zeros((n_states, n_hkl), dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    ff_arr = np.asarray(form_factors, dtype=np.float64)
    if ff_arr.ndim == 0:
        ff_2d = np.full((n_states, n_hkl), float(ff_arr), dtype=np.float64)
    elif ff_arr.ndim == 1:
        if ff_arr.shape[0] != n_hkl:
            raise ValueError(
                f"1D form_factors length ({ff_arr.shape[0]}) must match hkls length ({n_hkl})"
            )
        ff_2d = np.ascontiguousarray(np.broadcast_to(ff_arr[np.newaxis, :], (n_states, n_hkl)))
    elif ff_arr.ndim == 2 and ff_arr.shape == (n_states, n_hkl):
        ff_2d = np.ascontiguousarray(ff_arr, dtype=np.float64)
    else:
        raise ValueError(
            f"form_factors must be scalar, ({n_hkl},), or ({n_states}, {n_hkl}); got {ff_arr.shape}"
        )

    total_evals = n_states * n_hkl
    if requested == "cpu" or total_evals < _CMCM_4C_GPU_MIN_EVALS:
        return _cmcm_4c_cpu(hkls_arr, y_arr, ff_2d)

    info = resolve_backend(device)
    if info.backend == "cuda":
        cu = _init_cupy()
        cp = _ensure_cupy()
        if cu.get("available") and cp is not None:
            try:
                with cp.cuda.Device(int(cu["device_index"])):
                    state_chunk = max(
                        1,
                        _vram_budget_bytes("cuda") // max(64, n_hkl * 8 * 10),
                    )
                    h_d = cp.asarray(hkls_arr[:, 0], dtype=cp.float64)[None, :]
                    k_d = cp.asarray(hkls_arr[:, 1], dtype=cp.float64)[None, :]
                    l_d = cp.asarray(hkls_arr[:, 2], dtype=cp.float64)[None, :]
                    out_re = np.empty((n_states, n_hkl), dtype=np.float64)
                    out_im = np.empty((n_states, n_hkl), dtype=np.float64)
                    out_f2 = np.empty((n_states, n_hkl), dtype=np.float64)
                    two_pi = 2.0 * math.pi
                    pos = 0
                    while pos < n_states:
                        try:
                            end = min(n_states, pos + state_chunk)
                            y_d = cp.asarray(y_arr[pos:end], dtype=cp.float64)[:, None]
                            ff_d = cp.asarray(ff_2d[pos:end], dtype=cp.float64)
                            p0 = two_pi * (k_d * y_d + 0.25 * l_d)
                            p1 = two_pi * (-k_d * y_d + 0.75 * l_d)
                            p2 = two_pi * (0.5 * h_d + k_d * (0.5 + y_d) + 0.25 * l_d)
                            p3 = two_pi * (0.5 * h_d + k_d * (0.5 - y_d) + 0.75 * l_d)
                            re_d = ff_d * (cp.cos(p0) + cp.cos(p1) + cp.cos(p2) + cp.cos(p3))
                            im_d = ff_d * (cp.sin(p0) + cp.sin(p1) + cp.sin(p2) + cp.sin(p3))
                            f2_d = re_d * re_d + im_d * im_d
                            f2_d = cp.where(cp.abs(f2_d) < 1e-12, 0.0, f2_d)
                            out_re[pos:end] = cp.asnumpy(re_d)
                            out_im[pos:end] = cp.asnumpy(im_d)
                            out_f2[pos:end] = cp.asnumpy(f2_d)
                            pos = end
                        except Exception as exc:
                            if not _is_oom_error(exc):
                                raise
                            clear_gpu_cache()
                            if state_chunk <= 1:
                                raise
                            state_chunk //= 2
                    return out_re, out_im, out_f2
            except _VALIDATION_ERRORS:
                raise
            except Exception as exc:
                if _is_oom_error(exc):
                    clear_gpu_cache()
                elif _is_explicit_gpu_request(info.requested):
                    if (
                        info.requested == "gpu"
                        and not _is_silx_opencl_disabled()
                        and _init_opencl().get("available")
                    ):
                        info = BackendInfo(
                            backend="opencl",
                            device_name=info.device_name,
                            platform_name=info.platform_name,
                            vendor_id=info.vendor_id,
                            compute_units=info.compute_units,
                            dedicated_memory_bytes=info.dedicated_memory_bytes,
                            supports_fp64=info.supports_fp64,
                            requested="opencl",
                        )
                    else:
                        raise

    if info.backend == "opencl":
        cl_info = _init_opencl()
        cl = _ensure_opencl()
        if cl_info.get("available") and cl is not None:
            try:
                with _opencl_exec_lock:
                    ctx = cl_info["context"]
                    queue = cl_info["queue"]
                    kern = cl_info["sf_kernel"]
                    mf = cl.mem_flags
                    hkls_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=hkls_arr)
                    state_chunk = max(
                        1,
                        _vram_budget_bytes("opencl") // max(64, n_hkl * 8 * 6),
                    )
                    out_re = np.empty((n_states, n_hkl), dtype=np.float64)
                    out_im = np.empty((n_states, n_hkl), dtype=np.float64)
                    out_f2 = np.empty((n_states, n_hkl), dtype=np.float64)
                    for pos in range(0, n_states, state_chunk):
                        end = min(n_states, pos + state_chunk)
                        count = (end - pos) * n_hkl
                        y_sub = np.ascontiguousarray(y_arr[pos:end], dtype=np.float64)
                        ff_sub = np.ascontiguousarray(ff_2d[pos:end], dtype=np.float64)
                        y_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=y_sub)
                        ff_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=ff_sub)
                        re_b = cl.Buffer(ctx, mf.WRITE_ONLY, size=count * 8)
                        im_b = cl.Buffer(ctx, mf.WRITE_ONLY, size=count * 8)
                        f2_b = cl.Buffer(ctx, mf.WRITE_ONLY, size=count * 8)
                        kern(
                            queue,
                            (count,),
                            None,
                            hkls_b,
                            y_b,
                            ff_b,
                            np.int32(n_hkl),
                            re_b,
                            im_b,
                            f2_b,
                        )
                        cl.enqueue_copy(queue, out_re[pos:end], re_b)
                        cl.enqueue_copy(queue, out_im[pos:end], im_b)
                        cl.enqueue_copy(queue, out_f2[pos:end], f2_b).wait()
                    return out_re, out_im, out_f2
            except _VALIDATION_ERRORS:
                raise
            except Exception as exc:
                if _is_explicit_gpu_request(info.requested) and not _is_oom_error(exc):
                    raise

    return _cmcm_4c_cpu(hkls_arr, y_arr, ff_2d)


def _unit_f2_xp(
    xp: Any,
    hkls_arr: NDArray[np.int32],
    y_arr: NDArray[np.float64],
    allowed: NDArray[np.bool_],
) -> Any:
    k_d = xp.asarray(hkls_arr[:, 1], dtype=xp.float64)[:, None]
    l_d = xp.asarray(hkls_arr[:, 2], dtype=xp.float64)[:, None]
    y_d = xp.asarray(y_arr, dtype=xp.float64)[None, :]
    allow_d = xp.asarray(allowed)[:, None]
    angle = 2.0 * math.pi * k_d * y_d - 0.5 * math.pi * l_d
    return xp.where(allow_d, 16.0 * (xp.cos(angle) ** 2), 0.0)


def evaluate_unit_f2_grid(
    hkls: Sequence[tuple[int, int, int]],
    y_values: Sequence[float] | NDArray[np.float64],
    *,
    device: str | None = None,
) -> NDArray[np.float64]:
    """Evaluate analytic unit F^2 across (M_hkl, N_y) in float64 on GPU or CPU."""
    requested = _normalize_requested_device(device)
    hkls_arr = _coerce_hkls_int32(hkls)
    y_raw = np.asarray(y_values, dtype=np.float64)
    if y_raw.ndim > 1:
        raise ValueError(f"y_values must be 1D, got shape {y_raw.shape}")
    y_arr = np.ascontiguousarray(y_raw.reshape(-1), dtype=np.float64)
    n_hkl = hkls_arr.shape[0]
    n_y = y_arr.shape[0]
    if n_hkl == 0 or n_y == 0:
        return np.zeros((n_hkl, n_y), dtype=np.float64)

    allowed = ((hkls_arr[:, 0] + hkls_arr[:, 1]) % 2) == 0
    if requested == "cpu" or n_hkl * n_y < _UNIT_F2_GPU_MIN_EVALS:
        return _unit_f2_xp(np, hkls_arr, y_arr, allowed)

    info = resolve_backend(device)
    if info.backend == "cuda":
        cu = _init_cupy()
        cp = _ensure_cupy()
        if cu.get("available") and cp is not None:
            try:
                with cp.cuda.Device(int(cu["device_index"])):
                    y_chunk = max(
                        1,
                        _vram_budget_bytes("cuda") // max(64, n_hkl * 8 * 8),
                    )
                    out = np.empty((n_hkl, n_y), dtype=np.float64)
                    pos = 0
                    while pos < n_y:
                        try:
                            end = min(n_y, pos + y_chunk)
                            out[:, pos:end] = cp.asnumpy(
                                _unit_f2_xp(cp, hkls_arr, y_arr[pos:end], allowed)
                            )
                            pos = end
                        except Exception as exc:
                            if not _is_oom_error(exc):
                                raise
                            clear_gpu_cache()
                            if y_chunk <= 1:
                                raise
                            y_chunk //= 2
                    return out
            except _VALIDATION_ERRORS:
                raise
            except Exception as exc:
                if _is_oom_error(exc):
                    clear_gpu_cache()
                elif _is_explicit_gpu_request(info.requested):
                    raise

    return _unit_f2_xp(np, hkls_arr, y_arr, allowed)


def _spectra_chunk_xp(
    xp: Any,
    x_d: Any,
    c_d: Any,
    w_d: Any,
    cutoff: float,
    sigma: float,
    gamma: float,
    kind_code: int,
    pseudo_voigt_eta: float,
) -> Any:
    delta = x_d[None, None, :] - c_d
    mask = (w_d > 0.0) & (xp.abs(delta) <= cutoff)
    if kind_code == 0:
        prof = xp.where(mask, xp.exp(-0.5 * (delta / sigma) ** 2), 0.0)
    elif kind_code == 1:
        prof = xp.where(mask, 1.0 / (1.0 + (delta / gamma) ** 2), 0.0)
    else:
        g = xp.exp(-0.5 * (delta / sigma) ** 2)
        lor = 1.0 / (1.0 + (delta / gamma) ** 2)
        prof = xp.where(
            mask,
            pseudo_voigt_eta * lor + (1.0 - pseudo_voigt_eta) * g,
            0.0,
        )
    summed = xp.sum(w_d * prof, axis=1)
    return xp.where(xp.isnan(x_d)[None, :], xp.nan, summed)


def _spectra_cpu(
    x_grid: NDArray[np.float64],
    centers_2d: NDArray[np.float64],
    weights_2d: NDArray[np.float64],
    fwhm_deg: float,
    kind_code: int,
    pseudo_voigt_eta: float,
) -> NDArray[np.float64]:
    n_frames, n_peaks = weights_2d.shape
    n_points = x_grid.shape[0]
    if n_peaks == 0:
        out_empty = np.zeros((n_frames, n_points), dtype=np.float64)
        return np.where(np.isnan(x_grid)[np.newaxis, :], np.nan, out_empty)
    cutoff = 20.0 * fwhm_deg
    sigma = fwhm_deg / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    gamma = fwhm_deg / 2.0
    out = np.zeros((n_frames, n_points), dtype=np.float64)
    frame_chunk = max(1, (64 * 1024 * 1024) // max(16, n_peaks * n_points * 8))
    for f0 in range(0, n_frames, frame_chunk):
        f1 = min(n_frames, f0 + frame_chunk)
        out[f0:f1] = _spectra_chunk_xp(
            np,
            x_grid,
            centers_2d[f0:f1, :, np.newaxis],
            weights_2d[f0:f1, :, np.newaxis],
            cutoff,
            sigma,
            gamma,
            kind_code,
            pseudo_voigt_eta,
        )
    return out


def synthesize_spectra_batch(
    two_theta_grid: NDArray[np.float64],
    centers_2d: NDArray[np.float64],
    weights_2d: NDArray[np.float64],
    *,
    fwhm_deg: float,
    profile_kind: ProfileKind,
    pseudo_voigt_eta: float,
    device: str | None = None,
) -> NDArray[np.float64]:
    """Synthesize (N_frames, N_points) powder patterns in float64 on GPU or CPU."""
    requested = _normalize_requested_device(device)
    if not math.isfinite(fwhm_deg) or fwhm_deg <= 0:
        raise ValueError("FWHM must be positive")
    if profile_kind not in _VALID_PROFILE_KINDS:
        raise ValueError(f"Unsupported profile_kind {profile_kind!r}")
    if profile_kind == "pseudo_voigt" and (
        not math.isfinite(pseudo_voigt_eta) or pseudo_voigt_eta < 0 or pseudo_voigt_eta > 1
    ):
        raise ValueError("pseudo-Voigt eta must be between 0 and 1")

    x_arr = np.ascontiguousarray(two_theta_grid, dtype=np.float64).reshape(-1)
    c_raw = np.asarray(centers_2d, dtype=np.float64)
    w_raw = np.asarray(weights_2d, dtype=np.float64)
    if w_raw.ndim not in (1, 2) or c_raw.shape != w_raw.shape:
        raise ValueError(
            f"centers_2d {c_raw.shape} and weights_2d {w_raw.shape} must have matching 1D/2D shapes"
        )
    squeeze_1d = w_raw.ndim == 1
    c_arr = np.ascontiguousarray(c_raw.reshape(1, -1) if squeeze_1d else c_raw, dtype=np.float64)
    w_arr = np.ascontiguousarray(w_raw.reshape(1, -1) if squeeze_1d else w_raw, dtype=np.float64)

    n_frames, n_peaks = w_arr.shape
    n_points = x_arr.shape[0]
    if n_peaks == 0 or n_frames == 0 or n_points == 0:
        zeros = np.zeros((n_frames, n_points), dtype=np.float64)
        if n_frames > 0 and n_points > 0:
            zeros = np.where(np.isnan(x_arr)[np.newaxis, :], np.nan, zeros)
        return zeros[0] if squeeze_1d else zeros

    sigma = fwhm_deg / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    gamma = fwhm_deg / 2.0
    cutoff = 20.0 * fwhm_deg
    kind_code = 0 if profile_kind == "gaussian" else (1 if profile_kind == "lorentzian" else 2)

    if requested == "cpu" or n_frames * n_peaks * n_points < _SPECTRA_GPU_MIN_WORK:
        out_cpu = _spectra_cpu(
            x_arr, c_arr, w_arr, fwhm_deg, kind_code, pseudo_voigt_eta
        )
        return out_cpu[0] if squeeze_1d else out_cpu

    info = resolve_backend(device)
    if info.backend == "cuda":
        cu = _init_cupy()
        cp = _ensure_cupy()
        if cu.get("available") and cp is not None:
            try:
                with cp.cuda.Device(int(cu["device_index"])):
                    budget = _vram_budget_bytes("cuda")
                    bytes_per_frame = max(64, n_peaks * n_points * 8 * 3)
                    frame_chunk = max(1, budget // bytes_per_frame)
                    x_d = cp.asarray(x_arr, dtype=cp.float64)
                    out = np.empty((n_frames, n_points), dtype=np.float64)
                    pos = 0
                    while pos < n_frames:
                        try:
                            end = min(n_frames, pos + frame_chunk)
                            c_d = cp.asarray(c_arr[pos:end], dtype=cp.float64)[:, :, None]
                            w_d = cp.asarray(w_arr[pos:end], dtype=cp.float64)[:, :, None]
                            chunk_d = _spectra_chunk_xp(
                                cp,
                                x_d,
                                c_d,
                                w_d,
                                cutoff,
                                sigma,
                                gamma,
                                kind_code,
                                pseudo_voigt_eta,
                            )
                            out[pos:end] = cp.asnumpy(chunk_d)
                            pos = end
                        except Exception as exc:
                            if not _is_oom_error(exc):
                                raise
                            clear_gpu_cache()
                            if frame_chunk <= 1:
                                raise
                            frame_chunk //= 2
                    return out[0] if squeeze_1d else out
            except _VALIDATION_ERRORS:
                raise
            except Exception as exc:
                if _is_oom_error(exc):
                    clear_gpu_cache()
                elif _is_explicit_gpu_request(info.requested):
                    if (
                        info.requested == "gpu"
                        and not _is_silx_opencl_disabled()
                        and _init_opencl().get("available")
                    ):
                        info = BackendInfo(
                            backend="opencl",
                            device_name=info.device_name,
                            platform_name=info.platform_name,
                            vendor_id=info.vendor_id,
                            compute_units=info.compute_units,
                            dedicated_memory_bytes=info.dedicated_memory_bytes,
                            supports_fp64=info.supports_fp64,
                            requested="opencl",
                        )
                    else:
                        raise

    if info.backend == "opencl":
        cl_info = _init_opencl()
        cl = _ensure_opencl()
        if cl_info.get("available") and cl is not None:
            try:
                with _opencl_exec_lock:
                    ctx = cl_info["context"]
                    queue = cl_info["queue"]
                    kern = cl_info["spec_kernel"]
                    mf = cl.mem_flags
                    x_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=x_arr)
                    frame_chunk = max(
                        1,
                        _vram_budget_bytes("opencl") // max(64, (n_points + n_peaks * 2) * 8),
                    )
                    out = np.empty((n_frames, n_points), dtype=np.float64)
                    for pos in range(0, n_frames, frame_chunk):
                        end = min(n_frames, pos + frame_chunk)
                        b_count = end - pos
                        total_items = b_count * n_points
                        c_sub = np.ascontiguousarray(c_arr[pos:end], dtype=np.float64)
                        w_sub = np.ascontiguousarray(w_arr[pos:end], dtype=np.float64)
                        c_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=c_sub)
                        w_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=w_sub)
                        out_b = cl.Buffer(ctx, mf.WRITE_ONLY, size=total_items * 8)
                        kern(
                            queue,
                            (total_items,),
                            None,
                            x_b,
                            c_b,
                            w_b,
                            np.int32(n_points),
                            np.int32(n_peaks),
                            np.float64(fwhm_deg),
                            np.float64(1.0 / sigma),
                            np.float64(1.0 / gamma),
                            np.int32(kind_code),
                            np.float64(pseudo_voigt_eta),
                            out_b,
                        )
                        cl.enqueue_copy(queue, out[pos:end], out_b).wait()
                    return out[0] if squeeze_1d else out
            except _VALIDATION_ERRORS:
                raise
            except Exception as exc:
                if _is_explicit_gpu_request(info.requested) and not _is_oom_error(exc):
                    raise

    out_cpu = _spectra_cpu(
        x_arr, c_arr, w_arr, fwhm_deg, kind_code, pseudo_voigt_eta
    )
    return out_cpu[0] if squeeze_1d else out_cpu


def _fit_chi2_xp(
    xp: Any,
    m_arr: NDArray[np.float64],
    obs_arr: NDArray[np.float64],
    w_arr: NDArray[np.float64],
) -> tuple[Any, Any]:
    m_d = xp.asarray(m_arr, dtype=xp.float64)
    o_d = xp.asarray(obs_arr, dtype=xp.float64)[None, :]
    w_d = xp.asarray(w_arr, dtype=xp.float64)[None, :]
    num = xp.sum(w_d * o_d * m_d, axis=1)
    den = xp.sum(w_d * m_d * m_d, axis=1)
    scale_d = xp.where(den > 0.0, num / xp.where(den > 0.0, den, 1.0), 0.0)
    scale_d = xp.maximum(scale_d, 0.0)
    res = o_d - scale_d[:, None] * m_d
    chi2_d = xp.sum(w_d * res * res, axis=1)
    return scale_d, chi2_d


def evaluate_fit_chi2_grid(
    model_matrix: NDArray[np.float64],
    i_obs: Sequence[float],
    weights: Sequence[float],
    *,
    device: str | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate optimal non-negative scale S(y) and chi^2(y) across y_grid."""
    requested = _normalize_requested_device(device)
    m_arr = np.ascontiguousarray(model_matrix, dtype=np.float64)
    obs_arr = np.ascontiguousarray(i_obs, dtype=np.float64).reshape(-1)
    w_arr = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    if m_arr.ndim != 2:
        raise ValueError(f"model_matrix must be 2D, got shape {m_arr.shape}")
    if m_arr.shape[1] != obs_arr.shape[0] or obs_arr.shape[0] != w_arr.shape[0]:
        raise ValueError(
            "model_matrix columns, i_obs length, and weights length must match"
        )
    n_rows, n_cols = m_arr.shape
    if n_rows == 0:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, empty.copy()

    if requested == "cpu" or m_arr.size < _FIT_CHI2_GPU_MIN_ELEMENTS:
        return _fit_chi2_xp(np, m_arr, obs_arr, w_arr)

    info = resolve_backend(device)
    if info.backend == "cuda":
        cu = _init_cupy()
        cp = _ensure_cupy()
        if cu.get("available") and cp is not None:
            try:
                with cp.cuda.Device(int(cu["device_index"])):
                    row_chunk = max(
                        1,
                        _vram_budget_bytes("cuda") // max(64, n_cols * 8 * 6),
                    )
                    out_scale = np.empty((n_rows,), dtype=np.float64)
                    out_chi2 = np.empty((n_rows,), dtype=np.float64)
                    pos = 0
                    while pos < n_rows:
                        try:
                            end = min(n_rows, pos + row_chunk)
                            scale_d, chi2_d = _fit_chi2_xp(cp, m_arr[pos:end], obs_arr, w_arr)
                            out_scale[pos:end] = cp.asnumpy(scale_d)
                            out_chi2[pos:end] = cp.asnumpy(chi2_d)
                            pos = end
                        except Exception as exc:
                            if not _is_oom_error(exc):
                                raise
                            clear_gpu_cache()
                            if row_chunk <= 1:
                                raise
                            row_chunk //= 2
                    return out_scale, out_chi2
            except _VALIDATION_ERRORS:
                raise
            except Exception as exc:
                if _is_oom_error(exc):
                    clear_gpu_cache()
                elif _is_explicit_gpu_request(info.requested):
                    raise

    return _fit_chi2_xp(np, m_arr, obs_arr, w_arr)
