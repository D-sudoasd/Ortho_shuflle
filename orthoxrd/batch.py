from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from orthoxrd import gpu
from orthoxrd.batch_models import (
    BatchPeak,
    ParameterGrid2DConfig,
    ParameterGrid2DResult,
    ShuffleBranch,
    StepResult,
    SweepAxis,
    SweepConfig,
    SweepResult,
    SweepStep,
    TrajectoryConfig,
    TrajectoryIssue,
    TrajectoryValidationError,
)
from orthoxrd.config import SimulationConfig
from orthoxrd.models import LatticeParameters, RadiationLine, Reflection
from orthoxrd.powder import (
    calculate_reflections,
    energy_kev_to_wavelength_a,
)
from orthoxrd.profiles import calculate_spectrum_arrays
from orthoxrd.structure_factor import (
    normalized_shuffle_from_y,
    signed_shuffle_from_y,
    y_from_shuffle_magnitude,
)
from orthoxrd.sweep_limits import MAX_PEAK_ROWS, validate_sweep_preflight
from orthoxrd.trajectory import parse_trajectory_csv

_AXIS_LIMITS: dict[SweepAxis, tuple[float, float]] = {
    "y": (0.0, 0.5),
    "shuffle": (0.0, 0.5),
    "shuffle_magnitude": (0.0, 0.5),
    "a_A": (1.0, 20.0),
    "b_A": (1.0, 20.0),
    "c_A": (1.0, 20.0),
    "energy_keV": (1.0, 200.0),
    "wavelength_A": (0.05, 5.0),
}


def generate_sweep(
    config: SweepConfig | TrajectoryConfig,
    *,
    device: str | None = None,
) -> SweepResult:
    if device is not None:
        with gpu.device_context(device):
            return generate_sweep(config)
    match config:
        case SweepConfig():
            steps = _build_range_steps(config)
            base = config.base_config()
        case TrajectoryConfig():
            steps = config.steps
            base = config.base
        case unreachable:
            raise AssertionError(f"unreachable sweep config: {unreachable}")
    validate_sweep_preflight(steps, base)
    peaks_per_step = tuple(_calculate_peaks(base, step) for step in steps)
    peak_count = sum(len(peaks) for peaks in peaks_per_step)
    if peak_count > MAX_PEAK_ROWS:
        raise ValueError("sweep exceeds the 1,000,000 peak-row limit")

    x_grid = np.linspace(
        base.two_theta_min,
        base.two_theta_max,
        base.spectrum_points,
        dtype=np.float64,
    )
    n_steps = len(steps)
    max_peaks = max((len(peaks) for peaks in peaks_per_step), default=0)
    centers_2d = np.zeros((n_steps, max_peaks), dtype=np.float64)
    weights_2d = np.zeros((n_steps, max_peaks), dtype=np.float64)
    for s_idx, peaks in enumerate(peaks_per_step):
        for p_idx, peak in enumerate(peaks):
            centers_2d[s_idx, p_idx] = peak.reflection.two_theta_deg
            weights_2d[s_idx, p_idx] = peak.reflection.intensity_model
    spectra_2d = gpu.synthesize_spectra_batch(
        x_grid,
        centers_2d,
        weights_2d,
        fwhm_deg=base.fwhm_deg,
        profile_kind=base.profile_kind,
        pseudo_voigt_eta=base.pseudo_voigt_eta,
    )
    step_results: list[StepResult] = []
    for s_idx, (step, peaks) in enumerate(zip(steps, peaks_per_step, strict=True)):
        model_row = spectra_2d[s_idx].copy()
        row_max = float(np.max(model_row, initial=0.0))
        rel_row = model_row / row_max * 100.0 if row_max > 0.0 else model_row.copy()
        step_results.append(
            StepResult(
                step=step,
                peaks=peaks,
                two_theta_deg=x_grid.copy(),
                intensity_model=model_row,
                intensity_rel_local=rel_row,
            )
        )
    step_tuple = tuple(step_results)
    peak_max = max(
        (peak.reflection.intensity_model for result in step_tuple for peak in result.peaks),
        default=0.0,
    )
    spectrum_max = float(np.max(spectra_2d, initial=0.0))
    return SweepResult(
        config=config,
        steps=step_tuple,
        peak_global_max=peak_max,
        spectrum_global_max=spectrum_max,
    )


def _build_range_steps(config: SweepConfig) -> tuple[SweepStep, ...]:
    _validate_range(config)
    if config.sweep_step <= 0:
        raise ValueError("sweep step must be positive")
    if config.sweep_stop < config.sweep_start:
        raise ValueError("sweep stop must be greater than or equal to start")
    values: list[float] = []
    current = config.sweep_start
    tolerance = config.sweep_step * 1e-9
    while current <= config.sweep_stop + tolerance:
        values.append(round(current, 12))
        if len(values) > config.max_steps:
            raise ValueError("sweep has too many steps")
        current += config.sweep_step
    return tuple(_range_step(config, index, value) for index, value in enumerate(values))


def _validate_range(config: SweepConfig) -> None:
    values = (config.sweep_start, config.sweep_stop, config.sweep_step)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("sweep start, stop, and step must be finite")
    minimum, maximum = _AXIS_LIMITS[config.sweep_axis]
    if not minimum <= config.sweep_start <= maximum:
        raise ValueError(f"sweep start for {config.sweep_axis} must be within {minimum}-{maximum}")
    if not minimum <= config.sweep_stop <= maximum:
        raise ValueError(f"sweep stop for {config.sweep_axis} must be within {minimum}-{maximum}")


def _range_step(config: SweepConfig, index: int, value: float) -> SweepStep:
    lattice = config.lattice
    y_value = config.base_y
    lines = config.lines
    match config.sweep_axis:
        case "y":
            y_value = value
        case "shuffle" | "shuffle_magnitude":
            y_value = y_from_shuffle_magnitude(
                value,
                upper_branch=config.shuffle_branch == "upper",
            )
        case "a_A":
            lattice = LatticeParameters(value, lattice.b, lattice.c)
        case "b_A":
            lattice = LatticeParameters(lattice.a, value, lattice.c)
        case "c_A":
            lattice = LatticeParameters(lattice.a, lattice.b, value)
        case "energy_keV":
            lines = (RadiationLine(f"{value:g} keV", energy_kev_to_wavelength_a(value), 1.0),)
        case "wavelength_A":
            lines = (RadiationLine(f"{value:g} A", value, 1.0),)
        case unreachable:
            raise AssertionError(f"unreachable sweep axis: {unreachable}")
    shuffle_signed = signed_shuffle_from_y(y_value)
    return SweepStep(
        index=index,
        step_id=f"step_{index:04d}",
        label=f"{config.sweep_axis}={value:.8g}",
        axis=config.sweep_axis,
        axis_value=value,
        lattice=lattice,
        y=y_value,
        shuffle_signed=shuffle_signed,
        shuffle_magnitude=abs(shuffle_signed),
        normalized_shuffle=normalized_shuffle_from_y(y_value),
        lines=lines,
    )


def _calculate_step(base: SimulationConfig, step: SweepStep) -> StepResult:
    peaks = _calculate_peaks(base, step)
    model_reflections = tuple(
        replace(peak.reflection, intensity_scaled=peak.reflection.intensity_model) for peak in peaks
    )
    arrays = calculate_spectrum_arrays(
        model_reflections,
        two_theta_min=base.two_theta_min,
        two_theta_max=base.two_theta_max,
        points=base.spectrum_points,
        fwhm_deg=base.fwhm_deg,
        profile_kind=base.profile_kind,
        pseudo_voigt_eta=base.pseudo_voigt_eta,
    )
    return StepResult(
        step=step,
        peaks=peaks,
        two_theta_deg=arrays.two_theta_deg,
        intensity_model=arrays.intensity_model,
        intensity_rel_local=arrays.intensity_rel_local,
    )


def _calculate_peaks(
    base: SimulationConfig,
    step: SweepStep,
) -> tuple[BatchPeak, ...]:
    weighted: list[tuple[int, RadiationLine, Reflection, float]] = []
    for line_index, line in enumerate(step.lines):
        reflections = calculate_reflections(
            lattice=step.lattice,
            y=step.y,
            wavelength_a=line.wavelength_a,
            two_theta_min=base.two_theta_min,
            two_theta_max=base.two_theta_max,
            hkl_max=base.hkl_max,
            scattering_mode=base.scattering_mode,
            composition=base.composition,
            include_lorentz_polarization=base.include_lorentz_polarization,
            include_multiplicity=base.include_multiplicity,
            include_cell_volume=base.include_cell_volume,
        )
        for reflection in reflections:
            weighted.append(
                (line_index, line, reflection, reflection.intensity_model * line.weight)
            )
    maximum = max((item[3] for item in weighted), default=0.0)
    peaks = tuple(
        BatchPeak(
            step=step,
            line_id=f"line_{line_index:02d}",
            line_label=line.label,
            wavelength_a=line.wavelength_a,
            line_weight=line.weight,
            reflection=_weighted_reflection(reflection, intensity, maximum),
        )
        for line_index, line, reflection, intensity in weighted
    )
    return tuple(sorted(peaks, key=lambda peak: peak.reflection.two_theta_deg))


def _weighted_reflection(
    reflection: Reflection,
    intensity: float,
    maximum: float,
) -> Reflection:
    scaled = intensity / maximum * 100.0 if maximum > 0 else 0.0
    return replace(
        reflection,
        intensity_raw=intensity,
        intensity_scaled=scaled,
    )


def _apply_axis_state(
    lattice: LatticeParameters,
    y_value: float,
    lines: tuple[RadiationLine, ...],
    axis: SweepAxis,
    value: float,
    shuffle_branch: ShuffleBranch,
) -> tuple[LatticeParameters, float, tuple[RadiationLine, ...]]:
    match axis:
        case "y":
            return lattice, value, lines
        case "shuffle" | "shuffle_magnitude":
            return (
                lattice,
                y_from_shuffle_magnitude(value, upper_branch=shuffle_branch == "upper"),
                lines,
            )
        case "a_A":
            return LatticeParameters(value, lattice.b, lattice.c), y_value, lines
        case "b_A":
            return LatticeParameters(lattice.a, value, lattice.c), y_value, lines
        case "c_A":
            return LatticeParameters(lattice.a, lattice.b, value), y_value, lines
        case "energy_keV":
            return (
                lattice,
                y_value,
                (RadiationLine(f"{value:g} keV", energy_kev_to_wavelength_a(value), 1.0),),
            )
        case "wavelength_A":
            return lattice, y_value, (RadiationLine(f"{value:g} A", value, 1.0),)
        case unreachable:
            raise AssertionError(f"unreachable sweep axis: {unreachable}")


def generate_2d_parameter_grid(
    config: ParameterGrid2DConfig,
    *,
    device: str | None = None,
) -> ParameterGrid2DResult:
    """Evaluate 2D (axis1, axis2) Cmcm 4c F^2 maps and full powder pattern grid."""
    if device is not None:
        with gpu.device_context(device):
            return generate_2d_parameter_grid(config)
    if config.points1 < 1 or config.points2 < 1:
        raise ValueError("grid points1 and points2 must be positive")
    total_states = config.points1 * config.points2
    if total_states > config.max_states:
        raise ValueError(f"2D grid exceeds max_states ({config.max_states})")
    for ax, lo, hi in (
        (config.axis1, config.start1, config.stop1),
        (config.axis2, config.start2, config.stop2),
    ):
        min_lim, max_lim = _AXIS_LIMITS[ax]
        if not math.isfinite(lo) or not math.isfinite(hi) or hi < lo:
            raise ValueError(f"invalid 2D grid bounds for {ax}")
        if not min_lim <= lo <= max_lim or not min_lim <= hi <= max_lim:
            raise ValueError(f"2D grid bounds for {ax} must stay within {min_lim}-{max_lim}")

    axis1_vals = np.linspace(config.start1, config.stop1, config.points1, dtype=np.float64)
    axis2_vals = np.linspace(config.start2, config.stop2, config.points2, dtype=np.float64)
    base = config.base
    steps: list[SweepStep] = []
    idx = 0
    for v1 in axis1_vals:
        for v2 in axis2_vals:
            lat, y_val, lines = _apply_axis_state(
                base.lattice,
                base.y,
                base.lines,
                config.axis1,
                float(v1),
                config.shuffle_branch1,
            )
            lat, y_val, lines = _apply_axis_state(
                lat,
                y_val,
                lines,
                config.axis2,
                float(v2),
                config.shuffle_branch2,
            )
            sh_signed = signed_shuffle_from_y(y_val)
            steps.append(
                SweepStep(
                    index=idx,
                    step_id=f"grid_{idx:05d}",
                    label=f"{config.axis1}={v1:.6g},{config.axis2}={v2:.6g}",
                    axis=f"{config.axis1}x{config.axis2}",
                    axis_value=float(v1),
                    lattice=lat,
                    y=y_val,
                    shuffle_signed=sh_signed,
                    shuffle_magnitude=abs(sh_signed),
                    normalized_shuffle=normalized_shuffle_from_y(y_val),
                    lines=lines,
                )
            )
            idx += 1

    peaks_per_state = tuple(_calculate_peaks(base, st) for st in steps)
    x_grid = np.linspace(
        base.two_theta_min,
        base.two_theta_max,
        base.spectrum_points,
        dtype=np.float64,
    )
    max_peaks = max((len(p) for p in peaks_per_state), default=0)
    centers_2d = np.zeros((total_states, max_peaks), dtype=np.float64)
    weights_2d = np.zeros((total_states, max_peaks), dtype=np.float64)
    for s_idx, peaks in enumerate(peaks_per_state):
        for p_idx, pk in enumerate(peaks):
            centers_2d[s_idx, p_idx] = pk.reflection.two_theta_deg
            weights_2d[s_idx, p_idx] = pk.reflection.intensity_model

    spectra_flat = gpu.synthesize_spectra_batch(
        x_grid,
        centers_2d,
        weights_2d,
        fwhm_deg=base.fwhm_deg,
        profile_kind=base.profile_kind,
        pseudo_voigt_eta=base.pseudo_voigt_eta,
    )

    n_tracked = len(config.tracked_hkls)
    f2_map = np.zeros((total_states, n_tracked), dtype=np.float64)
    tt_map = np.full((total_states, n_tracked), np.nan, dtype=np.float64)
    if n_tracked > 0:
        tracked_arr = np.asarray(config.tracked_hkls, dtype=np.int32)
        hf = tracked_arr[:, 0].astype(np.float64)[np.newaxis, :]
        kf = tracked_arr[:, 1].astype(np.float64)[np.newaxis, :]
        lf = tracked_arr[:, 2].astype(np.float64)[np.newaxis, :]
        a_s = np.asarray([st.lattice.a for st in steps], dtype=np.float64)[:, np.newaxis]
        b_s = np.asarray([st.lattice.b for st in steps], dtype=np.float64)[:, np.newaxis]
        c_s = np.asarray([st.lattice.c for st in steps], dtype=np.float64)[:, np.newaxis]
        wl_s = np.asarray([st.lines[0].wavelength_a for st in steps], dtype=np.float64)[
            :, np.newaxis
        ]
        y_s = np.asarray([st.y for st in steps], dtype=np.float64)
        inv_d2 = (hf / a_s) ** 2 + (kf / b_s) ** 2 + (lf / c_s) ** 2
        d_mat = 1.0 / np.sqrt(inv_d2)
        arg_mat = wl_s / (2.0 * d_mat)
        valid_tt = arg_mat <= 1.0
        tt_map = np.where(
            valid_tt,
            np.degrees(2.0 * np.arcsin(np.clip(arg_mat, 0.0, 1.0))),
            np.nan,
        )
        s_mat = 1.0 / (2.0 * d_mat)
        ff_mat = (
            np.ones_like(s_mat)
            if base.scattering_mode == "unit"
            else gpu.evaluate_composition_form_factors(base.composition, s_mat)
        )
        _re, _im, f2_map = gpu.evaluate_cmcm_4c_batch(tracked_arr, y_s, ff_mat)

    n1, n2 = config.points1, config.points2
    spectra_3d = spectra_flat.reshape(n1, n2, base.spectrum_points)
    return ParameterGrid2DResult(
        config=config,
        axis1_values=axis1_vals,
        axis2_values=axis2_vals,
        two_theta_deg=x_grid,
        tracked_hkls=config.tracked_hkls,
        structure_factor_squared=f2_map.reshape(n1, n2, n_tracked),
        peak_two_theta_deg=tt_map.reshape(n1, n2, n_tracked),
        intensity_model=spectra_3d,
        spectrum_global_max=float(np.max(spectra_3d, initial=0.0)),
        backend=gpu.resolve_backend().backend,
    )


__all__ = [
    "BatchPeak",
    "ParameterGrid2DConfig",
    "ParameterGrid2DResult",
    "ShuffleBranch",
    "StepResult",
    "SweepAxis",
    "SweepConfig",
    "SweepResult",
    "SweepStep",
    "TrajectoryConfig",
    "TrajectoryIssue",
    "TrajectoryValidationError",
    "generate_2d_parameter_grid",
    "generate_sweep",
    "parse_trajectory_csv",
]
