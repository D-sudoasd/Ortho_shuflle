from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from orthoxrd import (
    ElementFraction,
    LatticeParameters,
    ParameterGrid2DConfig,
    RadiationLine,
    SweepConfig,
    generate_2d_parameter_grid,
    generate_sweep,
    gpu,
)
from orthoxrd.config import SimulationConfig
from orthoxrd.fit import run_discrete_peak_fit
from orthoxrd.fit_models import FitOptions, PeakObservation
from orthoxrd.simulation import calculate_simulation


def _sample_config() -> SimulationConfig:
    return SimulationConfig(
        lattice=LatticeParameters(a=3.15, b=4.85, c=4.65),
        y=0.20,
        lines=(RadiationLine("80 keV", 0.15498, 1.0),),
        scattering_mode="composition",
        composition=(ElementFraction("Ti", 0.75), ElementFraction("Nb", 0.25)),
        two_theta_min=1.0,
        two_theta_max=10.0,
        hkl_max=5,
        min_peak=0.0,
        profile_kind="pseudo_voigt",
        fwhm_deg=0.03,
        pseudo_voigt_eta=0.4,
        spectrum_points=800,
        include_lorentz_polarization=True,
        include_multiplicity=True,
        include_cell_volume=True,
    )


def test_opencl_scoring_prefers_discrete_nvidia_over_36gib_igpu() -> None:
    nv_plat = SimpleNamespace(name="NVIDIA CUDA")
    nv_dev = SimpleNamespace(
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor="NVIDIA Corporation",
        vendor_id=0x10DE,
        host_unified_memory=False,
        max_compute_units=36,
        global_mem_size=int(15.90 * 1024**3),
        extensions="cl_khr_fp64",
        double_fp_config=63,
    )
    amd_plat = SimpleNamespace(name="AMD Accelerated Parallel Processing")
    amd_igpu = SimpleNamespace(
        name="gfx1036",
        vendor="Advanced Micro Devices, Inc.",
        vendor_id=0x1002,
        host_unified_memory=True,
        max_compute_units=1,
        global_mem_size=int(36.03 * 1024**3),
        extensions="cl_khr_fp64",
        double_fp_config=63,
    )
    assert gpu.score_opencl_device(nv_plat, nv_dev) > gpu.score_opencl_device(
        amd_plat, amd_igpu
    )

    p0 = SimpleNamespace(name="AMD", get_devices=lambda **_kw: [amd_igpu])
    p1 = SimpleNamespace(name="NVIDIA CUDA", get_devices=lambda **_kw: [nv_dev])
    selected = gpu.select_opencl_device([p0, p1])
    assert selected is not None
    assert selected[1] is nv_dev
    assert (selected[2], selected[3]) == (1, 0)


def test_default_auto_selects_gpu_and_supports_clean_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ORTHOXRD_DEVICE", raising=False)
    monkeypatch.delenv("ORTHOXRD_GPU", raising=False)
    info = gpu.resolve_backend()
    if info.backend in {"cuda", "opencl"}:
        assert "RTX" in info.device_name.upper() or "NVIDIA" in info.device_name.upper()
    assert info.supports_fp64 is True

    monkeypatch.setenv("ORTHOXRD_GPU", "0")
    assert gpu.resolve_backend().backend == "cpu"

    monkeypatch.delenv("ORTHOXRD_GPU", raising=False)
    monkeypatch.setenv("ORTHOXRD_DEVICE", "cpu")
    assert gpu.resolve_backend().backend == "cpu"


def test_simulation_and_1d_sweeps_match_across_cpu_cuda_and_opencl() -> None:
    cfg = _sample_config()
    sim_cpu = calculate_simulation(cfg, device="cpu")
    sim_gpu = calculate_simulation(cfg, device="auto")
    np.testing.assert_allclose(
        sim_gpu.spectrum.intensity_model,
        sim_cpu.spectrum.intensity_model,
        rtol=1e-12,
        atol=1e-12,
    )

    status = gpu.get_gpu_status()
    if status["opencl_available"]:
        sim_cl = calculate_simulation(cfg, device="opencl")
        np.testing.assert_allclose(
            sim_cl.spectrum.intensity_model,
            sim_cpu.spectrum.intensity_model,
            rtol=1e-12,
            atol=1e-12,
        )

    for axis, start, stop, step in (
        ("shuffle_magnitude", 0.0, 0.20, 0.05),
        ("b_A", 4.75, 4.95, 0.05),
        ("energy_keV", 70.0, 90.0, 5.0),
    ):
        sw_cfg = SweepConfig.from_simulation(
            cfg, axis=axis, start=start, stop=stop, step=step
        )
        sw_cpu = generate_sweep(sw_cfg, device="cpu")
        sw_gpu = generate_sweep(sw_cfg, device="auto")
        np.testing.assert_allclose(
            sw_gpu.spectrum_matrix("model"),
            sw_cpu.spectrum_matrix("model"),
            rtol=1e-12,
            atol=1e-12,
        )


def test_2d_parameter_grid_and_discrete_fit_gpu_cpu_equivalence() -> None:
    cfg = _sample_config()
    grid_cfg = ParameterGrid2DConfig(
        base=cfg,
        axis1="shuffle_magnitude",
        start1=0.0,
        stop1=0.20,
        points1=6,
        axis2="energy_keV",
        start2=65.0,
        stop2=85.0,
        points2=5,
        tracked_hkls=((1, 1, 0), (0, 2, 0), (0, 2, 1), (1, 3, 1)),
    )
    grid_cpu = generate_2d_parameter_grid(grid_cfg, device="cpu")
    grid_gpu = generate_2d_parameter_grid(grid_cfg, device="auto")
    assert grid_gpu.intensity_model.shape == (6, 5, cfg.spectrum_points)
    assert grid_gpu.structure_factor_squared.shape == (6, 5, 4)
    np.testing.assert_allclose(
        grid_gpu.structure_factor_squared,
        grid_cpu.structure_factor_squared,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        grid_gpu.intensity_model,
        grid_cpu.intensity_model,
        rtol=1e-12,
        atol=1e-12,
    )

    sim_ref = calculate_simulation(cfg, device="cpu")
    non_extinct = [pk for pk in sim_ref.peaks if pk.reflection.intensity_model > 1.0][:6]
    obs = [
        PeakObservation(
            row=idx + 1,
            h=pk.reflection.h,
            k=pk.reflection.k,
            l=pk.reflection.l,
            I_obs=pk.reflection.intensity_model * 3.5,
        )
        for idx, pk in enumerate(non_extinct)
    ]
    opts = FitOptions(y_start=0.10, y_stop=0.25, grid_points=301)
    fit_cpu = run_discrete_peak_fit(cfg, obs, opts, device="cpu")
    fit_gpu = run_discrete_peak_fit(cfg, obs, opts, device="auto")
    assert fit_gpu.best.y == pytest.approx(fit_cpu.best.y, abs=1e-10)
    assert fit_gpu.best.scale_s == pytest.approx(fit_cpu.best.scale_s, rel=1e-10)
