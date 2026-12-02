from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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
from orthoxrd.profiles import calculate_spectrum_arrays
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


def test_opencl_scoring_rejects_gfx1036_and_synrad_env_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
        host_unified_memory=False,
        max_compute_units=1,
        global_mem_size=int(36.03 * 1024**3),
        extensions="cl_khr_fp64",
        double_fp_config=63,
    )
    assert gpu.score_opencl_device(nv_plat, nv_dev) > gpu.score_opencl_device(
        amd_plat, amd_igpu
    )

    monkeypatch.delenv("ORTHOXRD_DEVICE", raising=False)
    monkeypatch.delenv("ORTHOXRD_GPU", raising=False)
    monkeypatch.setenv("SYNRAD_GPU", "0")
    assert gpu.resolve_backend().backend == "cpu"

    monkeypatch.setenv("ORTHOXRD_DEVICE", "bad_backend_token")
    with pytest.raises(ValueError, match="bad_backend_token"):
        gpu.resolve_backend()


@pytest.mark.parametrize("dev", ["cpu", "auto", "opencl"])
def test_gpu_edge_cases_empty_single_nan_noncontiguous_readonly_and_grids(
    dev: str,
) -> None:
    status = gpu.get_gpu_status()
    if dev == "opencl" and not status["opencl_available"]:
        pytest.skip("OpenCL not available")

    # Empty arrays must never trigger INVALID_GLOBAL_WORK_SIZE or crash.
    re_e, im_e, f2_e = gpu.evaluate_cmcm_4c_batch(
        np.zeros((0, 3), dtype=np.int32), [0.2], 1.0, device=dev
    )
    assert re_e.shape == (1, 0) and im_e.shape == (1, 0) and f2_e.shape == (1, 0)
    sp_e = gpu.synthesize_spectra_batch(
        np.linspace(1.0, 5.0, 10),
        np.zeros((2, 0)),
        np.zeros((2, 0)),
        fwhm_deg=0.05,
        profile_kind="pseudo_voigt",
        pseudo_voigt_eta=0.5,
        device=dev,
    )
    assert sp_e.shape == (2, 10)
    np.testing.assert_array_equal(sp_e, np.zeros((2, 10)))

    # 1-element, non-contiguous negative-stride, read-only, and int dtypes.
    hkls_ro = np.array([[1, 1, 0], [0, 2, 0], [0, 2, 1], [1, 3, 1]], dtype=np.int16)[::-2]
    hkls_ro.setflags(write=False)
    y_ro = np.array([0.1, 0.2, 0.3], dtype=np.float64)[::-2]
    y_ro.setflags(write=False)
    _, _, f2_cpu = gpu.evaluate_cmcm_4c_batch(hkls_ro, y_ro, 1.0, device="cpu")
    _, _, f2_dev = gpu.evaluate_cmcm_4c_batch(hkls_ro, y_ro, 1.0, device=dev)
    np.testing.assert_allclose(f2_dev, f2_cpu, rtol=1e-12, atol=1e-12)

    x_1 = np.array([4.5], dtype=np.float64)
    x_1.setflags(write=False)
    sp_1_cpu = gpu.synthesize_spectra_batch(
        x_1,
        np.array([4.5]),
        np.array([10.0]),
        fwhm_deg=0.05,
        profile_kind="gaussian",
        pseudo_voigt_eta=0.5,
        device="cpu",
    )
    sp_1_dev = gpu.synthesize_spectra_batch(
        x_1,
        np.array([4.5]),
        np.array([10.0]),
        fwhm_deg=0.05,
        profile_kind="gaussian",
        pseudo_voigt_eta=0.5,
        device=dev,
    )
    np.testing.assert_allclose(sp_1_dev, sp_1_cpu, rtol=1e-12, atol=1e-12)

    # All-NaN two_theta_grid and NaN peak centers behave identically across CPU/CUDA/OpenCL.
    x_nan = np.full(8, np.nan, dtype=np.float64)
    sp_nan = gpu.synthesize_spectra_batch(
        x_nan,
        np.array([[3.0, 4.0]]),
        np.array([[10.0, 5.0]]),
        fwhm_deg=0.05,
        profile_kind="pseudo_voigt",
        pseudo_voigt_eta=0.5,
        device=dev,
    )
    assert np.all(np.isnan(sp_nan))

    x_fin = np.linspace(2.0, 6.0, 16, dtype=np.float64)
    sp_nan_center_cpu = gpu.synthesize_spectra_batch(
        x_fin,
        np.array([[np.nan, 4.0]]),
        np.array([[10.0, 5.0]]),
        fwhm_deg=0.05,
        profile_kind="lorentzian",
        pseudo_voigt_eta=0.5,
        device="cpu",
    )
    sp_nan_center_dev = gpu.synthesize_spectra_batch(
        x_fin,
        np.array([[np.nan, 4.0]]),
        np.array([[10.0, 5.0]]),
        fwhm_deg=0.05,
        profile_kind="lorentzian",
        pseudo_voigt_eta=0.5,
        device=dev,
    )
    np.testing.assert_allclose(sp_nan_center_dev, sp_nan_center_cpu, rtol=1e-12, atol=1e-12)

    # Single-point (1x1) & zero-peak 2D parameter grids.
    zero_peak_cfg = SimulationConfig(
        lattice=LatticeParameters(a=3.15, b=4.85, c=4.65),
        y=0.20,
        lines=(RadiationLine("80 keV", 0.15498, 1.0),),
        scattering_mode="unit",
        composition=(),
        two_theta_min=0.01,
        two_theta_max=0.05,
        hkl_max=2,
        min_peak=0.0,
        profile_kind="pseudo_voigt",
        fwhm_deg=0.03,
        pseudo_voigt_eta=0.4,
        spectrum_points=32,
        include_lorentz_polarization=True,
        include_multiplicity=True,
        include_cell_volume=True,
    )
    grid_1x1 = generate_2d_parameter_grid(
        ParameterGrid2DConfig(
            base=zero_peak_cfg,
            axis1="y",
            start1=0.20,
            stop1=0.20,
            points1=1,
            axis2="a_A",
            start2=3.15,
            stop2=3.15,
            points2=1,
            tracked_hkls=(),
        ),
        device=dev,
    )
    assert grid_1x1.intensity_model.shape == (1, 1, 32)
    assert grid_1x1.structure_factor_squared.shape == (1, 1, 0)
    np.testing.assert_array_equal(grid_1x1.intensity_model, np.zeros((1, 1, 32)))


def test_validation_errors_not_swallowed_by_gpu_fallback() -> None:
    # 0-peak spectrum with invalid FWHM must still raise ValueError.
    with pytest.raises(ValueError, match="FWHM"):
        calculate_spectrum_arrays(
            (),
            two_theta_min=1.0,
            two_theta_max=10.0,
            points=10,
            fwhm_deg=0.0,
            profile_kind="gaussian",
            pseudo_voigt_eta=0.5,
        )
    with pytest.raises(ValueError, match="FWHM"):
        gpu.synthesize_spectra_batch(
            np.linspace(1.0, 5.0, 10),
            np.array([2.0]),
            np.array([1.0]),
            fwhm_deg=float("nan"),
            profile_kind="gaussian",
            pseudo_voigt_eta=0.5,
            device="auto",
        )
    with pytest.raises(ValueError, match="profile_kind"):
        gpu.synthesize_spectra_batch(
            np.linspace(1.0, 5.0, 10),
            np.array([2.0]),
            np.array([1.0]),
            fwhm_deg=0.05,
            profile_kind="voigt_invalid",  # type: ignore[arg-type]
            pseudo_voigt_eta=0.5,
            device="auto",
        )
    with pytest.raises(ValueError, match="matching"):
        gpu.synthesize_spectra_batch(
            np.linspace(1.0, 5.0, 10),
            np.ones((2, 3)),
            np.ones((2, 4)),
            fwhm_deg=0.05,
            profile_kind="gaussian",
            pseudo_voigt_eta=0.5,
            device="auto",
        )
    with pytest.raises(ValueError, match="shape"):
        gpu.evaluate_cmcm_4c_batch(np.zeros((3, 2), dtype=np.int32), [0.2], 1.0, device="auto")
    with pytest.raises(ValueError, match="form_factors"):
        gpu.evaluate_cmcm_4c_batch(
            [(1, 1, 0), (0, 2, 0)], [0.1, 0.2], np.ones((1, 4)), device="auto"
        )
    with pytest.raises(ValueError, match="match"):
        gpu.evaluate_fit_chi2_grid(np.ones((4, 3)), [1.0, 2.0], [1.0, 1.0], device="auto")
    with pytest.raises(ValueError, match="000"):
        generate_2d_parameter_grid(
            ParameterGrid2DConfig(
                base=_sample_config(),
                axis1="y",
                start1=0.1,
                stop1=0.2,
                points1=2,
                axis2="a_A",
                start2=3.1,
                stop2=3.2,
                points2=2,
                tracked_hkls=((0, 0, 0),),
            ),
            device="auto",
        )


def test_concurrent_multithreaded_gpu_and_opencl_execution() -> None:
    status = gpu.get_gpu_status()
    backends = ["auto"]
    if status["opencl_available"]:
        backends.append("opencl")

    hkls = np.array(
        [[1, 1, 0], [0, 2, 0], [0, 2, 1], [1, 3, 1], [2, 0, 0], [1, 1, 2]],
        dtype=np.int32,
    )
    y_vals = np.linspace(0.05, 0.45, 25, dtype=np.float64)
    x_grid = np.linspace(1.0, 10.0, 300, dtype=np.float64)
    centers = np.tile(np.array([2.5, 4.1, 5.8, 7.2], dtype=np.float64), (4, 1))
    weights = np.tile(np.array([10.0, 25.0, 15.0, 8.0], dtype=np.float64), (4, 1))

    _, _, ref_f2 = gpu.evaluate_cmcm_4c_batch(hkls, y_vals, 1.0, device="cpu")
    ref_spec = gpu.synthesize_spectra_batch(
        x_grid,
        centers,
        weights,
        fwhm_deg=0.04,
        profile_kind="pseudo_voigt",
        pseudo_voigt_eta=0.4,
        device="cpu",
    )

    for backend in backends:
        def _worker(idx: int, dev: str = backend) -> tuple[np.ndarray, np.ndarray]:
            scale = 1.0 + 0.2 * (idx % 4)
            _, _, f2 = gpu.evaluate_cmcm_4c_batch(hkls, y_vals, 1.0, device=dev)
            spec = gpu.synthesize_spectra_batch(
                x_grid,
                centers,
                weights * scale,
                fwhm_deg=0.04,
                profile_kind="pseudo_voigt",
                pseudo_voigt_eta=0.4,
                device=dev,
            )
            return f2, spec / scale

        with ThreadPoolExecutor(max_workers=8) as pool:
            outputs = list(pool.map(_worker, range(24)))
        for f2, spec in outputs:
            np.testing.assert_allclose(f2, ref_f2, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(spec, ref_spec, rtol=1e-12, atol=1e-12)
