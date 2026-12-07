"""End-to-end GPU-vs-CPU parity and throughput benchmark for CrystalShift XRD.

Measures full end-to-end wall time (host prep + H2D/D2H + compute + output
assembly), peak CUDA VRAM pool usage when active, backend device metadata, and
strict float64 numerical parity against ``device="cpu"`` across:
1. ``generate_2d_parameter_grid`` (20x20 = 400 states, 4096 points)
2. ``generate_sweep`` (151 steps along shuffle_magnitude, 4096 points)
3. ``run_discrete_peak_fit`` (5001 grid points, refine=True, 15 reflections)
4. ``generate_live_preview`` (201 frames, 1600 preview points)

Usage::

    py -3 benchmarks/benchmark_gpu_vs_cpu.py --repeats 5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from orthoxrd import (  # noqa: E402
    ElementFraction,
    LatticeParameters,
    ParameterGrid2DConfig,
    RadiationLine,
    SweepConfig,
    generate_2d_parameter_grid,
    generate_sweep,
    gpu,
)
from orthoxrd.config import SimulationConfig  # noqa: E402
from orthoxrd.fit import run_discrete_peak_fit  # noqa: E402
from orthoxrd.fit_models import FitOptions, PeakObservation  # noqa: E402
from orthoxrd.live import LivePreviewConfig, generate_live_preview  # noqa: E402
from orthoxrd.simulation import calculate_simulation  # noqa: E402


def _simulation_config() -> SimulationConfig:
    return SimulationConfig(
        lattice=LatticeParameters(a=3.15, b=4.85, c=4.65),
        y=0.20,
        lines=(RadiationLine("80 keV", 0.15498, 1.0),),
        scattering_mode="composition",
        composition=(ElementFraction("Ti", 0.75), ElementFraction("Nb", 0.25)),
        two_theta_min=1.0,
        two_theta_max=15.0,
        hkl_max=6,
        min_peak=0.0,
        profile_kind="pseudo_voigt",
        fwhm_deg=0.03,
        pseudo_voigt_eta=0.4,
        spectrum_points=4096,
        include_lorentz_polarization=True,
        include_multiplicity=True,
        include_cell_volume=True,
    )


def _fit_observations(config: SimulationConfig) -> tuple[PeakObservation, ...]:
    sim_ref = calculate_simulation(config, device="cpu")
    non_extinct = [pk for pk in sim_ref.peaks if pk.reflection.intensity_model > 1.0][:15]
    if len(non_extinct) < 15:
        raise RuntimeError(f"Expected >= 15 reflections, got {len(non_extinct)}")
    return tuple(
        PeakObservation(
            row=idx + 1,
            h=pk.reflection.h,
            k=pk.reflection.k,
            l=pk.reflection.l,
            I_obs=pk.reflection.intensity_model * 3.5,
        )
        for idx, pk in enumerate(non_extinct)
    )


def _cuda_peak_vram_mib(active_backend: str, fn: Callable[[], Any]) -> tuple[Any, float | None]:
    if active_backend != "cuda":
        return fn(), None
    cp = sys.modules.get("cupy")
    if cp is None:
        return fn(), None
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    free_before, _total = cp.cuda.runtime.memGetInfo()
    out = fn()
    cp.cuda.runtime.deviceSynchronize()
    free_after, _total = cp.cuda.runtime.memGetInfo()
    pool_bytes = int(pool.total_bytes())
    delta_bytes = max(0, int(free_before - free_after))
    return out, round(max(pool_bytes, delta_bytes) / (1024 * 1024), 3)


def _time_workload(
    fn: Callable[[], Any],
    *,
    warmup: int,
    repeats: int,
    active_backend: str,
) -> tuple[Any, dict[str, Any]]:
    result = None
    for _ in range(warmup):
        result = fn()

    peak_vram_mib: float | None = None
    elapsed: list[float] = []
    for run_idx in range(repeats):
        if run_idx == 0 and active_backend == "cuda":
            t0 = time.perf_counter()
            result, peak_vram_mib = _cuda_peak_vram_mib(active_backend, fn)
            elapsed.append(time.perf_counter() - t0)
        else:
            t0 = time.perf_counter()
            result = fn()
            if active_backend == "cuda":
                cp = sys.modules.get("cupy")
                if cp is not None:
                    cp.cuda.runtime.deviceSynchronize()
            elapsed.append(time.perf_counter() - t0)

    return result, {
        "min_s": round(min(elapsed), 6),
        "median_s": round(statistics.median(elapsed), 6),
        "max_s": round(max(elapsed), 6),
        "peak_vram_mib": peak_vram_mib,
    }


def _max_rel_diff(actual: np.ndarray, expected: np.ndarray) -> float:
    denom = np.maximum(np.abs(expected), 1e-30)
    return float(np.max(np.abs(actual - expected) / denom))


def run_benchmarks(*, repeats: int, warmup: int, backends: list[str]) -> dict[str, Any]:
    cfg = _simulation_config()
    grid_cfg = ParameterGrid2DConfig(
        base=cfg,
        axis1="shuffle_magnitude",
        start1=0.0,
        stop1=0.30,
        points1=20,
        axis2="energy_keV",
        start2=65.0,
        stop2=95.0,
        points2=20,
        tracked_hkls=((1, 1, 0), (0, 2, 0), (0, 2, 1), (1, 3, 1), (2, 0, 0), (1, 1, 2)),
    )
    sweep_cfg = SweepConfig.from_simulation(
        cfg,
        axis="shuffle_magnitude",
        start=0.0,
        stop=0.30,
        step=0.002,
    )
    observations = _fit_observations(cfg)
    fit_opts = FitOptions(y_start=0.05, y_stop=0.35, grid_points=5001, refine=True)
    live_cfg = LivePreviewConfig(
        base=cfg,
        axis="shuffle_magnitude",
        start=0.0,
        stop=0.30,
        step=0.0015,
        preview_points=1600,
    )

    report: dict[str, Any] = {
        "repeats": repeats,
        "warmup": warmup,
        "gpu_info_auto": gpu.gpu_info("auto"),
        "backends": {},
    }

    cpu_refs: dict[str, Any] = {}
    if "cpu" not in backends:
        backends = ["cpu", *backends]

    for dev in backends:
        info = gpu.resolve_backend(dev)
        status = gpu.gpu_info(dev)
        if dev != "cpu" and info.backend == "cpu":
            report["backends"][dev] = {
                "skipped": True,
                "reason": f"{dev} resolved to CPU fallback ({info.device_name})",
                "status": status,
            }
            continue

        grid_res, grid_stats = _time_workload(
            lambda d=dev: generate_2d_parameter_grid(grid_cfg, device=d),
            warmup=warmup,
            repeats=repeats,
            active_backend=info.backend,
        )
        sweep_res, sweep_stats = _time_workload(
            lambda d=dev: generate_sweep(sweep_cfg, device=d),
            warmup=warmup,
            repeats=repeats,
            active_backend=info.backend,
        )
        fit_res, fit_stats = _time_workload(
            lambda d=dev: run_discrete_peak_fit(cfg, observations, fit_opts, device=d),
            warmup=warmup,
            repeats=repeats,
            active_backend=info.backend,
        )
        live_res, live_stats = _time_workload(
            lambda d=dev: generate_live_preview(live_cfg, device=d),
            warmup=warmup,
            repeats=repeats,
            active_backend=info.backend,
        )

        if dev == "cpu":
            cpu_refs = {
                "grid": grid_res,
                "sweep": sweep_res,
                "fit": fit_res,
                "live": live_res,
                "stats": {
                    "grid_2d": grid_stats,
                    "sweep_1d": sweep_stats,
                    "discrete_fit": fit_stats,
                    "live_preview": live_stats,
                },
            }
            parity: dict[str, Any] = {"reference": True}
            speedups: dict[str, float] = {
                "grid_2d": 1.0,
                "sweep_1d": 1.0,
                "discrete_fit": 1.0,
                "live_preview": 1.0,
            }
        else:
            ref_grid = cpu_refs["grid"]
            ref_sweep = cpu_refs["sweep"]
            ref_fit = cpu_refs["fit"]
            ref_live = cpu_refs["live"]

            np.testing.assert_allclose(
                grid_res.structure_factor_squared,
                ref_grid.structure_factor_squared,
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                grid_res.intensity_model,
                ref_grid.intensity_model,
                rtol=1e-12,
                atol=1e-12,
            )
            sweep_mat = sweep_res.spectrum_matrix("model")
            ref_sweep_mat = ref_sweep.spectrum_matrix("model")
            np.testing.assert_allclose(
                sweep_mat,
                ref_sweep_mat,
                rtol=1e-12,
                atol=1e-12,
            )
            y_diff = abs(fit_res.best.y - ref_fit.best.y)
            s_rel = abs(fit_res.best.scale_s - ref_fit.best.scale_s) / max(
                1e-30, abs(ref_fit.best.scale_s)
            )
            if y_diff > 1e-10:
                raise AssertionError(f"fit.best.y mismatch on {dev}: abs diff={y_diff}")
            if s_rel > 1e-10:
                raise AssertionError(f"fit.best.scale_s mismatch on {dev}: rel diff={s_rel}")
            np.testing.assert_allclose(
                live_res.intensity_model,
                ref_live.intensity_model,
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                live_res.local_maxima,
                ref_live.local_maxima,
                rtol=1e-12,
                atol=1e-12,
            )

            parity = {
                "pass": True,
                "grid_f2_max_abs": float(
                    np.max(
                        np.abs(
                            grid_res.structure_factor_squared
                            - ref_grid.structure_factor_squared
                        )
                    )
                ),
                "grid_spec_max_rel": _max_rel_diff(
                    grid_res.intensity_model, ref_grid.intensity_model
                ),
                "sweep_spec_max_rel": _max_rel_diff(sweep_mat, ref_sweep_mat),
                "fit_y_abs": float(y_diff),
                "fit_scale_rel": float(s_rel),
                "live_spec_max_rel": _max_rel_diff(
                    live_res.intensity_model, ref_live.intensity_model
                ),
            }
            ref_stats = cpu_refs["stats"]
            speedups = {
                "grid_2d": round(ref_stats["grid_2d"]["median_s"] / grid_stats["median_s"], 2),
                "sweep_1d": round(ref_stats["sweep_1d"]["median_s"] / sweep_stats["median_s"], 2),
                "discrete_fit": round(
                    ref_stats["discrete_fit"]["median_s"] / fit_stats["median_s"], 2
                ),
                "live_preview": round(
                    ref_stats["live_preview"]["median_s"] / live_stats["median_s"], 2
                ),
            }

        report["backends"][dev] = {
            "resolved": {
                "backend": info.backend,
                "device_name": info.device_name,
                "platform_name": info.platform_name,
                "compute_units": info.compute_units,
                "dedicated_memory_bytes": info.dedicated_memory_bytes,
                "supports_fp64": info.supports_fp64,
            },
            "workloads": {
                "grid_2d": {**grid_stats, "speedup_vs_cpu": speedups["grid_2d"]},
                "sweep_1d": {**sweep_stats, "speedup_vs_cpu": speedups["sweep_1d"]},
                "discrete_fit": {**fit_stats, "speedup_vs_cpu": speedups["discrete_fit"]},
                "live_preview": {**live_stats, "speedup_vs_cpu": speedups["live_preview"]},
            },
            "parity": parity,
        }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5, help="Measured repeats per workload")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per workload")
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["cpu", "auto", "opencl"],
        help="Device backends to benchmark",
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        raise SystemExit("--repeats must be >= 1 and --warmup must be >= 0")
    payload = run_benchmarks(repeats=args.repeats, warmup=args.warmup, backends=args.backends)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
