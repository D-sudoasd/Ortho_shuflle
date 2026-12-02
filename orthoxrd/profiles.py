from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orthoxrd import gpu
from orthoxrd.models import ProfileKind, Reflection, SpectrumPoint


@dataclass(frozen=True, slots=True)
class SpectrumArrays:
    two_theta_deg: NDArray[np.float64]
    intensity_model: NDArray[np.float64]
    intensity_rel_local: NDArray[np.float64]


def profile_value(
    x_value: float,
    center: float,
    fwhm: float,
    kind: ProfileKind,
    pseudo_voigt_eta: float,
) -> float:
    if not math.isfinite(fwhm) or fwhm <= 0:
        raise ValueError("FWHM must be positive")
    delta = x_value - center
    if kind == "gaussian":
        sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        return math.exp(-0.5 * (delta / sigma) ** 2)
    if kind == "lorentzian":
        gamma = fwhm / 2.0
        return 1.0 / (1.0 + (delta / gamma) ** 2)
    if not math.isfinite(pseudo_voigt_eta) or pseudo_voigt_eta < 0 or pseudo_voigt_eta > 1:
        raise ValueError("pseudo-Voigt eta must be between 0 and 1")
    gaussian = profile_value(x_value, center, fwhm, "gaussian", pseudo_voigt_eta)
    lorentzian = profile_value(x_value, center, fwhm, "lorentzian", pseudo_voigt_eta)
    return pseudo_voigt_eta * lorentzian + (1.0 - pseudo_voigt_eta) * gaussian


def calculate_spectrum(
    reflections: Sequence[Reflection],
    *,
    two_theta_min: float,
    two_theta_max: float,
    points: int,
    fwhm_deg: float,
    profile_kind: ProfileKind,
    pseudo_voigt_eta: float,
    normalize: bool = True,
    device: str | None = None,
) -> tuple[SpectrumPoint, ...]:
    arrays = calculate_spectrum_arrays(
        reflections,
        two_theta_min=two_theta_min,
        two_theta_max=two_theta_max,
        points=points,
        fwhm_deg=fwhm_deg,
        profile_kind=profile_kind,
        pseudo_voigt_eta=pseudo_voigt_eta,
        device=device,
    )
    intensities = arrays.intensity_rel_local if normalize else arrays.intensity_model
    return tuple(
        SpectrumPoint(two_theta_deg=float(x_value), intensity=float(intensity))
        for x_value, intensity in zip(arrays.two_theta_deg, intensities, strict=True)
    )


def calculate_spectrum_arrays(
    reflections: Sequence[Reflection],
    *,
    two_theta_min: float,
    two_theta_max: float,
    points: int,
    fwhm_deg: float,
    profile_kind: ProfileKind,
    pseudo_voigt_eta: float,
    device: str | None = None,
) -> SpectrumArrays:
    if points < 2:
        raise ValueError("points must be at least 2")
    if two_theta_max <= two_theta_min:
        raise ValueError("two-theta range is invalid")
    if not math.isfinite(fwhm_deg) or fwhm_deg <= 0:
        raise ValueError("FWHM must be positive")
    if profile_kind == "pseudo_voigt" and (
        not math.isfinite(pseudo_voigt_eta) or pseudo_voigt_eta < 0 or pseudo_voigt_eta > 1
    ):
        raise ValueError("pseudo-Voigt eta must be between 0 and 1")
    x_values = np.linspace(two_theta_min, two_theta_max, points, dtype=np.float64)
    if not reflections:
        zeros = np.zeros(points, dtype=np.float64)
        return SpectrumArrays(
            two_theta_deg=x_values,
            intensity_model=zeros,
            intensity_rel_local=zeros.copy(),
        )
    centers = np.asarray(
        [reflection.two_theta_deg for reflection in reflections], dtype=np.float64
    )
    weights = np.asarray(
        [reflection.intensity_scaled for reflection in reflections], dtype=np.float64
    )
    intensity_model = gpu.synthesize_spectra_batch(
        x_values,
        centers,
        weights,
        fwhm_deg=fwhm_deg,
        profile_kind=profile_kind,
        pseudo_voigt_eta=pseudo_voigt_eta,
        device=device,
    )
    maximum = float(np.max(intensity_model, initial=0.0))
    intensity_rel_local = (
        intensity_model / maximum * 100.0 if maximum > 0 else intensity_model.copy()
    )
    return SpectrumArrays(
        two_theta_deg=x_values,
        intensity_model=intensity_model,
        intensity_rel_local=intensity_rel_local,
    )
