from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from orthoxrd import gpu
from orthoxrd.constants import HC_KEV_ANGSTROM
from orthoxrd.models import ElementFraction, LatticeParameters, Reflection, ScatteringMode
from orthoxrd.scattering import effective_form_factor
from orthoxrd.structure_factor import cmcm_4c_structure_factor, validate_y


def energy_kev_to_wavelength_a(energy_kev: float) -> float:
    if not math.isfinite(energy_kev) or energy_kev <= 0:
        raise ValueError("energy must be positive")
    return HC_KEV_ANGSTROM / energy_kev


def wavelength_a_to_energy_kev(wavelength_a: float) -> float:
    if not math.isfinite(wavelength_a) or wavelength_a <= 0:
        raise ValueError("wavelength must be positive")
    return HC_KEV_ANGSTROM / wavelength_a


def d_spacing_orthorhombic(h: int, k: int, l: int, lattice: LatticeParameters) -> float:
    if h == 0 and k == 0 and l == 0:
        raise ValueError("000 is not a valid reflection")
    reciprocal = (h * h) / (lattice.a * lattice.a)
    reciprocal += (k * k) / (lattice.b * lattice.b)
    reciprocal += (l * l) / (lattice.c * lattice.c)
    return 1.0 / math.sqrt(reciprocal)


def bragg_two_theta_deg(d_spacing_a: float, wavelength_a: float) -> float | None:
    if d_spacing_a <= 0 or wavelength_a <= 0:
        raise ValueError("d-spacing and wavelength must be positive")
    argument = wavelength_a / (2.0 * d_spacing_a)
    if argument > 1.0:
        return None
    return math.degrees(2.0 * math.asin(argument))


def multiplicity_orthorhombic(h: int, k: int, l: int) -> int:
    non_zero = sum(1 for value in (h, k, l) if value != 0)
    return 2**non_zero


def lorentz_polarization_factor(two_theta_deg: float) -> float:
    theta = math.radians(two_theta_deg / 2.0)
    denominator = math.sin(theta) ** 2 * math.cos(theta)
    if denominator <= 1e-12:
        return 0.0
    return (1.0 + math.cos(2.0 * theta) ** 2) / denominator


def _form_factor(
    scattering_mode: ScatteringMode,
    composition: Sequence[ElementFraction],
    s_a_inv: float,
) -> float:
    if scattering_mode == "unit":
        return 1.0
    return effective_form_factor(composition, s_a_inv)


def calculate_model_peak_intensity(
    structure_factor_squared: float,
    *,
    applied_multiplicity: float,
    applied_lorentz_polarization: float,
    applied_volume_factor: float,
    line_weight: float = 1.0,
) -> float:
    """Apply the shared model peak-intensity factor contract."""
    return max(
        structure_factor_squared
        * applied_multiplicity
        * applied_lorentz_polarization
        * applied_volume_factor
        * line_weight,
        0.0,
    )


def _calculate_reflection_for_hkl(
    *,
    h: int,
    k: int,
    l: int,
    lattice: LatticeParameters,
    y: float,
    wavelength_a: float,
    two_theta_min: float,
    two_theta_max: float,
    scattering_mode: ScatteringMode,
    composition: Sequence[ElementFraction],
    include_lorentz_polarization: bool,
    include_multiplicity: bool,
    include_cell_volume: bool,
) -> Reflection | None:
    if h == 0 and k == 0 and l == 0:
        raise ValueError("000 is not a valid reflection")
    d_spacing = d_spacing_orthorhombic(h, k, l, lattice)
    two_theta = bragg_two_theta_deg(d_spacing, wavelength_a)
    if two_theta is None or two_theta < two_theta_min or two_theta > two_theta_max:
        return None
    s_value = 1.0 / (2.0 * d_spacing)
    form_factor = _form_factor(scattering_mode, composition, s_value)
    structure_factor = cmcm_4c_structure_factor(h, k, l, y, form_factor)
    structure_factor_squared = float((structure_factor * structure_factor.conjugate()).real)
    if abs(structure_factor_squared) < 1e-12:
        structure_factor_squared = 0.0
    multiplicity = multiplicity_orthorhombic(h, k, l)
    lp_factor = lorentz_polarization_factor(two_theta)
    applied_multiplicity = float(multiplicity) if include_multiplicity else 1.0
    applied_lp = lp_factor if include_lorentz_polarization else 1.0
    applied_volume_factor = 1.0 / lattice.volume_a3 if include_cell_volume else 1.0
    intensity = calculate_model_peak_intensity(
        structure_factor_squared,
        applied_multiplicity=applied_multiplicity,
        applied_lorentz_polarization=applied_lp,
        applied_volume_factor=applied_volume_factor,
    )
    return Reflection(
        h=h,
        k=k,
        l=l,
        d_spacing_a=d_spacing,
        two_theta_deg=two_theta,
        q_a_inv=2.0 * math.pi / d_spacing,
        multiplicity=multiplicity,
        structure_factor_squared=structure_factor_squared,
        lorentz_polarization=lp_factor,
        intensity_raw=intensity,
        intensity_scaled=0.0,
        form_factor_effective=form_factor,
        structure_factor_real=float(structure_factor.real),
        structure_factor_imag=float(structure_factor.imag),
        applied_multiplicity=applied_multiplicity,
        applied_lorentz_polarization=applied_lp,
        applied_volume_factor=applied_volume_factor,
        cell_volume_a3=lattice.volume_a3,
    )


def calculate_reflection_for_hkl(
    *,
    h: int,
    k: int,
    l: int,
    lattice: LatticeParameters,
    y: float,
    wavelength_a: float,
    two_theta_min: float,
    two_theta_max: float,
    scattering_mode: ScatteringMode = "composition",
    composition: Sequence[ElementFraction] = (),
    include_lorentz_polarization: bool = True,
    include_multiplicity: bool = True,
    include_cell_volume: bool = True,
) -> Reflection | None:
    """Calculate one unscaled reflection using the forward-model contract."""
    validate_y(y)
    if wavelength_a <= 0:
        raise ValueError("wavelength must be positive")
    if two_theta_min < 0 or two_theta_max <= two_theta_min:
        raise ValueError("two-theta range is invalid")
    if h < 0 or k < 0 or l < 0:
        raise ValueError("single-HKL calculation requires non-negative indices")
    return _calculate_reflection_for_hkl(
        h=h,
        k=k,
        l=l,
        lattice=lattice,
        y=y,
        wavelength_a=wavelength_a,
        two_theta_min=two_theta_min,
        two_theta_max=two_theta_max,
        scattering_mode=scattering_mode,
        composition=composition,
        include_lorentz_polarization=include_lorentz_polarization,
        include_multiplicity=include_multiplicity,
        include_cell_volume=include_cell_volume,
    )


@lru_cache(maxsize=32)
def _nonnegative_hkl_grid(hkl_max: int) -> NDArray[np.int32]:
    axes = np.arange(0, hkl_max + 1, dtype=np.int32)
    hh, kk, ll = np.meshgrid(axes, axes, axes, indexing="ij")
    grid = np.stack((hh.ravel(), kk.ravel(), ll.ravel()), axis=1)
    return np.ascontiguousarray(grid[1:], dtype=np.int32)


def calculate_reflections(
    *,
    lattice: LatticeParameters,
    y: float,
    wavelength_a: float,
    two_theta_min: float,
    two_theta_max: float,
    hkl_max: int,
    scattering_mode: ScatteringMode = "composition",
    composition: Sequence[ElementFraction] = (),
    include_lorentz_polarization: bool = True,
    include_multiplicity: bool = True,
    include_cell_volume: bool = True,
    min_scaled_intensity: float = 0.0,
    device: str | None = None,
) -> tuple[Reflection, ...]:
    validate_y(y)
    if wavelength_a <= 0:
        raise ValueError("wavelength must be positive")
    if two_theta_min < 0 or two_theta_max <= two_theta_min:
        raise ValueError("two-theta range is invalid")
    if hkl_max < 1:
        raise ValueError("hkl_max must be at least 1")

    hkls = _nonnegative_hkl_grid(hkl_max)
    hf = hkls[:, 0].astype(np.float64)
    kf = hkls[:, 1].astype(np.float64)
    lf = hkls[:, 2].astype(np.float64)
    inv_d2 = (
        (hf * hf) / (lattice.a * lattice.a)
        + (kf * kf) / (lattice.b * lattice.b)
        + (lf * lf) / (lattice.c * lattice.c)
    )
    d_all = 1.0 / np.sqrt(inv_d2)
    arg_all = wavelength_a / (2.0 * d_all)
    in_sphere = arg_all <= 1.0
    if not np.any(in_sphere):
        return ()

    hkls_sp = hkls[in_sphere]
    d_sp = d_all[in_sphere]
    two_theta_sp = np.degrees(2.0 * np.arcsin(arg_all[in_sphere]))
    in_win = (two_theta_sp >= two_theta_min) & (two_theta_sp <= two_theta_max)
    if not np.any(in_win):
        return ()

    hkls_w = np.ascontiguousarray(hkls_sp[in_win], dtype=np.int32)
    d_w = np.ascontiguousarray(d_sp[in_win], dtype=np.float64)
    tt_w = np.ascontiguousarray(two_theta_sp[in_win], dtype=np.float64)
    s_w = 1.0 / (2.0 * d_w)
    ff_w = (
        np.ones_like(s_w)
        if scattering_mode == "unit"
        else gpu.evaluate_composition_form_factors(composition, s_w, device=device)
    )
    re_2d, im_2d, f2_2d = gpu.evaluate_cmcm_4c_batch(
        hkls_w,
        np.asarray([y], dtype=np.float64),
        ff_w,
        device=device,
    )
    re_w = re_2d[0]
    im_w = im_2d[0]
    f2_w = f2_2d[0]

    nonzero_cnt = (hkls_w[:, 0] != 0).astype(np.int32) + (
        hkls_w[:, 1] != 0
    ).astype(np.int32) + (hkls_w[:, 2] != 0).astype(np.int32)
    mult_w = np.left_shift(1, nonzero_cnt)
    theta_rad = np.radians(tt_w * 0.5)
    denom = (np.sin(theta_rad) ** 2) * np.cos(theta_rad)
    lp_w = np.where(
        denom > 1e-12,
        (1.0 + np.cos(2.0 * theta_rad) ** 2) / np.where(denom > 1e-12, denom, 1.0),
        0.0,
    )
    vol = lattice.volume_a3
    app_mult = mult_w.astype(np.float64) if include_multiplicity else np.ones_like(f2_w)
    app_lp = lp_w if include_lorentz_polarization else np.ones_like(f2_w)
    app_vol = 1.0 / vol if include_cell_volume else 1.0
    raw_w = np.maximum(f2_w * app_mult * app_lp * app_vol, 0.0)
    maximum = float(np.max(raw_w, initial=0.0))
    order = np.lexsort((hkls_w[:, 2], hkls_w[:, 1], hkls_w[:, 0], tt_w))

    reflections: list[Reflection] = []
    for idx in order:
        raw_val = float(raw_w[idx])
        scaled = raw_val / maximum * 100.0 if maximum > 0.0 else 0.0
        if scaled < min_scaled_intensity:
            continue
        d_val = float(d_w[idx])
        reflections.append(
            Reflection(
                h=int(hkls_w[idx, 0]),
                k=int(hkls_w[idx, 1]),
                l=int(hkls_w[idx, 2]),
                d_spacing_a=d_val,
                two_theta_deg=float(tt_w[idx]),
                q_a_inv=2.0 * math.pi / d_val,
                multiplicity=int(mult_w[idx]),
                structure_factor_squared=float(f2_w[idx]),
                lorentz_polarization=float(lp_w[idx]),
                intensity_raw=raw_val,
                intensity_scaled=scaled,
                form_factor_effective=float(ff_w[idx]),
                structure_factor_real=float(re_w[idx]),
                structure_factor_imag=float(im_w[idx]),
                applied_multiplicity=float(app_mult[idx]),
                applied_lorentz_polarization=float(app_lp[idx]),
                applied_volume_factor=app_vol,
                cell_volume_a3=vol,
            )
        )
    return tuple(reflections)
