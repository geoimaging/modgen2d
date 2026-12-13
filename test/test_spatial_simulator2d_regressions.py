"""Compare valid simulations with the numerical transformations in v1.0.0."""

import gstools as gs
import numpy as np
import pytest

from modgen2d.spatial_simulator2d import (
    ConstantSimulator,
    CovarianceDecompositionSimulator,
    GSToolsSimulator,
    SpatialSimulator2DAbstract,
)

from .test_spatial_simulator2d_base import make_lithological_domain, property_dictionary


@pytest.fixture
def points():
    return np.array([[0.0, 0.5], [1.25, 1.5], [2.5, 3.75], [4.0, 0.125]])


def test_cmd_seeded_depth_trend_matches_original_equation(points):
    seed = 812
    theta_x, theta_z = 4.0, 2.0
    mean, slope, sigma = 4.25, -2.0, 1.75
    dx = np.abs(points[:, 0, None] - points[:, 0])
    dz = np.abs(points[:, 1, None] - points[:, 1])
    correlation = np.exp(-2 * dx / theta_x) * np.exp(-2 * dz / theta_z)
    innovations = np.random.default_rng(seed).standard_normal(len(points))
    expected = mean + slope * points[:, 1] + (np.linalg.cholesky(correlation) @ innovations) * sigma

    simulator = CovarianceDecompositionSimulator(theta_x, theta_z, rng=np.random.default_rng(seed))
    np.testing.assert_array_equal(simulator.simulate(points, [mean, slope], sigma), expected)


def test_gstools_seeded_depth_trend_matches_original_equation(points):
    seed = 812
    theta_x, theta_z = 4.0, 2.0
    mean, slope, sigma = 4.25, -2.0, 1.75
    mode_no = 64
    field_seed = int(np.random.default_rng(seed).integers(0, np.iinfo(np.uint32).max, dtype=np.uint32))
    model = gs.Exponential(dim=2, var=1.0, len_scale=[theta_x / 2, theta_z / 2], angles=0.0)
    field = gs.SRF(model, mean=0.0, seed=field_seed, generator="RandMeth", mode_no=mode_no)
    deviations = field.unstructured((points[:, 0], points[:, 1]))
    expected = mean + slope * points[:, 1] + sigma * deviations

    simulator = GSToolsSimulator(theta_x, theta_z, mode_no=mode_no, rng=np.random.default_rng(seed))
    np.testing.assert_array_equal(simulator.simulate(points, [mean, slope], sigma), expected)


@pytest.mark.parametrize("backend", [CovarianceDecompositionSimulator, GSToolsSimulator])
def test_zero_variance_preserves_integer_trend_and_rng_state(backend):
    points = np.array([[0, 0], [2, 1], [4, 3]], dtype=np.int64)
    simulator = backend(4.0, 2.0, rng=np.random.default_rng(812))
    rng_state = simulator.rng.bit_generator.state
    expected = 7 - 3 * points[:, 1]

    result = simulator.simulate(points, [7, -3], sigma=0)

    np.testing.assert_array_equal(result, expected)
    assert result.dtype == expected.dtype
    assert simulator.rng.bit_generator.state == rng_state


def test_constant_simulator_supports_omitted_and_explicit_none_sigma(points):
    simulator = ConstantSimulator(rng=np.random.default_rng(812))
    rng_state = simulator.rng.bit_generator.state
    expected = 4.25 - 2.0 * points[:, 1]

    np.testing.assert_array_equal(simulator.simulate(points, [4.25, -2.0]), expected)
    np.testing.assert_array_equal(simulator.simulate(points, [4.25, -2.0], sigma=None), expected)
    assert simulator.rng.bit_generator.state == rng_state


@pytest.mark.parametrize("backend", [CovarianceDecompositionSimulator, GSToolsSimulator])
def test_stochastic_simulators_reject_none_sigma_before_drawing(points, backend):
    simulator = backend(4.0, 2.0, rng=np.random.default_rng(812))
    rng_state = simulator.rng.bit_generator.state

    with pytest.raises(TypeError, match="sigma"):
        simulator.simulate(points, sigma=None)

    assert simulator.rng.bit_generator.state == rng_state


def test_lithological_transform_matches_original_wet_dry_and_sentinel_equations():
    lithology = make_lithological_domain(include_ignored_cells=True)
    layers = lithology.lithological_matrix.copy()
    layers[: len(layers) // 2, :] = "0"
    layers[len(layers) // 2 :, :] = "1"
    layers[0, 0] = layers[-1, -1] = "X"
    lithology.lithological_matrix = layers
    depths = lithology.domain.z_centers
    groundwater_depth = depths[2]
    lithology.gwt_depth = groundwater_depth
    sentinel = -12345
    standardized = np.linspace(-1.375, 2.25, layers.size).reshape(layers.shape)
    standardized[layers == "X"] = sentinel

    properties = {
        "0": {
            "dry": {
                "mean": 6.0, "mean_slope_with_depth": -0.5, "stdev_or_cov": 0.0, "stdev_type": "stdev",
            },
            "wet": {
                "mean": 20.0, "mean_slope_with_depth": 3.0, "stdev_or_cov": 0.2, "stdev_type": "cov",
            },
        },
        "1": {
            "both": {
                "mean": 10.0, "mean_slope_with_depth": 1.25, "stdev_or_cov": 2.0, "stdev_type": "stdev",
            },
        },
    }

    # Evaluate the prior per-cell equations independently, including cells at
    # the water table and the dry cells that ignore nonzero fluctuations.
    expected = np.full(layers.shape, sentinel, dtype=float)
    for (x, z), layer in np.ndenumerate(layers):
        depth = depths[z]
        if layer == "0" and depth < groundwater_depth:
            expected[x, z] = 6.0 - 0.5 * depth
        elif layer == "0":
            expected[x, z] = 20.0 + 3.0 * depth + (0.2 * 20.0) * standardized[x, z]
        elif layer == "1":
            expected[x, z] = 10.0 + 1.25 * depth + 2.0 * standardized[x, z]

    simulator = CovarianceDecompositionSimulator(
        4.0, 2.0, simulated_val_for_ignored_lit_property=sentinel, rng=np.random.default_rng(812)
    )
    rng_state = simulator.rng.bit_generator.state
    result = simulator.simulate_profile_from_zvals_lit_profile(
        standardized, lithology, properties, gwt_depth=groundwater_depth
    )

    np.testing.assert_array_equal(result, expected)
    assert simulator.rng.bit_generator.state == rng_state


def test_integer_mean_field_broadcasts_multiple_means_and_slopes():
    mean = np.array([[10], [20]], dtype=np.int16)
    slope = np.array([[-2], [3]], dtype=np.int16)
    depth = np.array([0, 1, 2], dtype=np.int16)

    result = SpatialSimulator2DAbstract._mean_field(mean, slope, depth)

    np.testing.assert_array_equal(result, [[10, 8, 6], [20, 23, 26]])
    assert result.dtype == np.int16


def test_integer_mean_field_preserves_exact_uint64_values():
    limit = np.iinfo(np.uint64).max
    mean = np.array([limit - 1, limit - 2], dtype=np.uint64)
    slope = np.uint64(1)
    depth = np.array([1, 0], dtype=np.uint64)

    result = SpatialSimulator2DAbstract._mean_field(mean, slope, depth)

    np.testing.assert_array_equal(result, np.array([limit, limit - 2], dtype=np.uint64))
    assert result.dtype == np.uint64


def test_integer_mean_field_retains_representable_results_after_cancellation():
    mean = np.array([-100, 100], dtype=np.int8)
    slope = np.array([100, -100], dtype=np.int8)
    depth = np.array([2, 2], dtype=np.int8)

    result = SpatialSimulator2DAbstract._mean_field(mean, slope, depth)

    np.testing.assert_array_equal(result, np.array([100, -100], dtype=np.int8))
    assert result.dtype == np.int8


@pytest.mark.parametrize(("mean", "slope", "depth"), [
    (np.array([120, 0], dtype=np.int8), np.int8(10), np.array([1, 0], dtype=np.int8)),
    (np.array([0, -120], dtype=np.int8), np.int8(-10), np.array([0, 1], dtype=np.int8)),
    (np.int16(0), np.array([100, 0], dtype=np.int8), np.array([2, 0], dtype=np.int8)),
    (0.0, np.array([100, 0], dtype=np.int8), np.array([2, 0], dtype=np.int8)),
    (np.uint64(0), np.uint64(np.iinfo(np.uint64).max), np.array([2], dtype=np.uint64)),
])
def test_integer_mean_field_reports_overflow(mean, slope, depth):
    with pytest.raises(ValueError, match="depth-dependent mean field exceeds the integer range"):
        SpatialSimulator2DAbstract._mean_field(mean, slope, depth)


def test_simulator_reports_extreme_mean_and_sigma():
    simulator = ConstantSimulator()

    with pytest.raises(ValueError, match="mean and its slope.*range"):
        simulator.simulate([[0, 2]], mean=10**400)
    with pytest.raises(ValueError, match="sigma must be finite and nonnegative"):
        simulator.simulate([[0, 2]], sigma=10**400)


def test_lithological_transform_reports_overflow_in_scaled_fluctuations():
    lithology = make_lithological_domain()
    standardized = np.full(lithology.domain.shape, 2.0)
    properties = property_dictionary(lithology, mean=1.0, stdev=1e308)

    with pytest.raises(ValueError, match="simulated property field contains nonfinite values"):
        ConstantSimulator().simulate_profile_from_zvals_lit_profile(
            standardized, lithology, properties
        )
