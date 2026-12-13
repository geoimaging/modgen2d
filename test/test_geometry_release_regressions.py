"""Regression coverage for geometry errors found during the v1.0.0 audit."""

import numpy as np
import pytest
from scipy.signal import savgol_filter

from modgen2d import (
    DiscretizedDomain2D,
    GlobalSoilInterfaceConfig,
    LithologicalDomain2D,
    LithologicalDomain2DFromObstruction2D,
    Obstruction2D,
)
from modgen2d.interface import DiscretizedInterfaces2D, DiscretizedInterfaces2DFromDict
from modgen2d.interface.depth_updaters import OneBoreholeDepthUpdater
from modgen2d.interface.interface_smoother import SavGol2DSmoother
from modgen2d.interface.rough_interface_generator import UniformInterfaceGen


def make_interface(domain, depths, *, surface=False, rng=None):
    depths = np.asarray(depths, dtype=float)
    if depths.ndim == 1:
        depths = np.tile(depths, (domain.interface_shape[0], 1))
    interface = DiscretizedInterfaces2D(
        domain, depths.shape[1], surface, rng=rng or np.random.default_rng(0)
    )
    interface.set_interfaces_matrix(depths)
    return interface


@pytest.fixture
def activate_surface():
    GlobalSoilInterfaceConfig.reset()

    def activate(domain, depths, *, surface=False):
        interface = make_interface(domain, depths, surface=surface)
        interface.adjust_top_of_surface_interface_to_zero()
        GlobalSoilInterfaceConfig.set_soil_interface(interface, force_set=True)
        return interface

    yield activate
    GlobalSoilInterfaceConfig.reset()


def rectangle(dl=1, lx=1, lz=1, obstruction_id=1):
    shape = Obstruction2D(dl, ["o", "o"])
    shape.rectangle_2d(lx, lz, obstruction_id)
    return shape


def test_minimum_domain_preserves_offset_coordinates():
    domain = DiscretizedDomain2D(4, 4, 1, 1, origin_x=2)
    minimum = DiscretizedDomain2D.get_minimum_domain(
        [domain, domain.remesh(0.5, 0.5)]
    )
    np.testing.assert_array_equal(minimum.origins, [2, 0])
    np.testing.assert_array_equal(minimum.x_centers, np.arange(2.25, 6, 0.5))


def test_minimum_domain_selects_each_axis_independently():
    fine_vertical = DiscretizedDomain2D(6, 6, 2, 0.5)
    fine_horizontal = DiscretizedDomain2D(6, 6, 1, 2)
    for domains in [(fine_vertical, fine_horizontal), (fine_horizontal, fine_vertical)]:
        minimum = DiscretizedDomain2D.get_minimum_domain(domains)
        np.testing.assert_array_equal(minimum.dhs, [1, 0.5])


def test_minimum_domain_rejects_empty_or_incompatible_domains():
    with pytest.raises(ValueError, match="at least one"):
        DiscretizedDomain2D.get_minimum_domain([])
    domain = DiscretizedDomain2D(4, 4, 1, 1)
    offset = DiscretizedDomain2D(4, 4, 1, 1, origin_x=2)
    with pytest.raises(ValueError, match="spans, origins"):
        DiscretizedDomain2D.get_minimum_domain([domain, offset])


@pytest.mark.parametrize(
    "before, expected",
    [
        ([0, 3, 2, 4], [0, 2, 2, 4]),
        ([3, 5, 2, 1], [3, 3, 3, 3]),
        ([2], [2]),
    ],
)
def test_reverse_erosion_resolves_overlaps_without_moving_surface(before, expected):
    domain = DiscretizedDomain2D(4, 6, 1, 1)
    old_values = np.tile(before, (domain.interface_shape[0], 1)).astype(float)
    interface = make_interface(domain, old_values, surface=True)
    interface.apply("reverse_erosion")
    np.testing.assert_array_equal(
        interface.interfaces_matrix, np.tile(expected, (domain.interface_shape[0], 1))
    )
    np.testing.assert_array_equal(
        old_values, np.tile(before, (domain.interface_shape[0], 1))
    )
    assert not interface.check_if_overlapping_interfaces()[0]


@pytest.mark.parametrize("command", ["erosion", "reverse_erosion"])
def test_locked_interfaces_reject_reassignment_and_operations(command):
    domain = DiscretizedDomain2D(4, 6, 1, 1)
    interface = make_interface(domain, [0, 2, 4])
    pre_lock_array = interface.interfaces_matrix
    interface.lock_interfaces()

    locked_depths = interface.interfaces_matrix
    with pytest.raises(ValueError):
        locked_depths[0, 1] = 5
    with pytest.raises(ValueError):
        locked_depths[:, 1:] = 5
    with pytest.raises(ValueError):
        locked_depths.setflags(write=True)
    with pytest.raises(ValueError):
        locked_depths[:, 1:].flags.writeable = True
    with pytest.raises(SystemError):
        interface.interfaces_matrix = np.zeros_like(interface.interfaces_matrix)
    with pytest.raises(SystemError):
        interface.set_interfaces_matrix(np.zeros_like(interface.interfaces_matrix))
    with pytest.raises(SystemError):
        interface.apply(command)
    with pytest.raises(SystemError):
        interface.resolving_overlapped_interfaces(command)

    pre_lock_array[0, 1] = 5
    np.testing.assert_array_equal(interface.interfaces_matrix[0], [0, 2, 4])
    refined = interface.remesh_interface(0.5)
    with pytest.raises(ValueError):
        refined.interfaces_matrix[0, 1] = 5


def test_locked_interface_matrix_header_is_independent():
    interface = make_interface(DiscretizedDomain2D(4, 6, 1, 1), [0, 2, 4])
    interface.lock_interfaces()
    first_view = interface.interfaces_matrix
    second_view = interface.interfaces_matrix
    # Read-only bytes can be shared as long as each read has its own array header.
    assert first_view is not second_view
    assert np.shares_memory(first_view, second_view)
    assert first_view.dtype == second_view.dtype == np.dtype(float)
    assert first_view.shape == second_view.shape == interface.shape


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("remesh", [False, True], ids=["clone", "remesh"])
def test_interface_copies_own_matrix_domain_metadata_and_rng(locked, remesh):
    domain = DiscretizedDomain2D(4, 6, 1, 1)
    rng = np.random.Generator(np.random.Philox(71))
    interface = make_interface(domain, [0, 2, 4], rng=rng)
    interface.apply(UniformInterfaceGen(0, False, [0, 2, 3]))
    interface.apply(OneBoreholeDepthUpdater([0, 2, 4], ref_x=1.5))
    interface.apply("reverse_erosion")
    if locked:
        interface.lock_interfaces()
    rng.integers(0, 2**32, size=3, dtype=np.uint32)
    untouched_rng = np.random.Generator(np.random.Philox(71))
    untouched_rng.bit_generator.state = rng.bit_generator.state
    original_depths = interface.interfaces_matrix.copy()
    original_centers = domain.x_centers.copy()

    if remesh:
        with pytest.raises(ValueError):
            interface.remesh_interface(0.3)
    result = interface.remesh_interface(0.5, 0.5) if remesh else interface.clone()
    assert type(result) is type(interface)
    assert result.get_config["locked"] is locked
    assert result.get_config["ref_x"] == 1.5
    assert result.get_config["overlap_resolving_technique"] == "reverse_erosion"
    assert result.get_config["adjust_top_surface_zero"] is False
    assert result.remesh_interp_method == interface.remesh_interp_method
    assert result.domain is not domain
    assert result.domain.length_config == domain.length_config
    assert not np.shares_memory(result.interfaces_matrix, interface.interfaces_matrix)
    assert result.interfaces_matrix.flags.writeable == (not locked)
    np.testing.assert_allclose(result.interfaces_matrix, np.tile([0, 2, 4], (result.shape[0], 1)))
    np.testing.assert_array_equal(result.get_config["adj_roughness_multipliers"], [0, 2, 3])
    assert isinstance(result.rng.bit_generator, np.random.Philox)
    assert result.rng is not rng
    expected_draws = untouched_rng.integers(0, 2**32, size=7, dtype=np.uint32)
    np.testing.assert_array_equal(result.rng.integers(0, 2**32, size=7, dtype=np.uint32), expected_draws)
    np.testing.assert_array_equal(rng.integers(0, 2**32, size=7, dtype=np.uint32), expected_draws)
    result.domain.x_centers[0] += 0.1
    result.get_config["adj_roughness_multipliers"][1] = 99
    if not locked:
        result.interfaces_matrix[0, 1] = 99

    assert interface.get_config["locked"] is locked
    np.testing.assert_array_equal(interface.interfaces_matrix, original_depths)
    np.testing.assert_array_equal(interface.domain.x_centers, original_centers)
    np.testing.assert_array_equal(interface.get_config["adj_roughness_multipliers"], [0, 2, 3])


@pytest.mark.parametrize("remesh", [False, True], ids=["clone", "remesh"])
def test_drawing_from_a_copy_does_not_change_seeded_source_generation(remesh):
    domain = DiscretizedDomain2D(4, 6, 1, 1)
    generator = UniformInterfaceGen(0.3, True, [1, 1, 1])
    source = DiscretizedInterfaces2D(domain, 3, True, rng=np.random.default_rng(2))
    control = DiscretizedInterfaces2D(domain, 3, True, rng=np.random.default_rng(2))
    source.apply(generator)
    control.apply(generator)
    initial_depths = source.interfaces_matrix.copy()
    initial_state = source.rng.bit_generator.state

    derived = source.remesh_interface(0.5) if remesh else source.clone()
    derived.apply(generator)
    np.testing.assert_array_equal(source.interfaces_matrix, initial_depths)
    assert source.rng.bit_generator.state == initial_state

    source.apply(generator)
    control.apply(generator)
    np.testing.assert_array_equal(source.interfaces_matrix, control.interfaces_matrix)
    assert source.rng.bit_generator.state == control.rng.bit_generator.state


@pytest.mark.parametrize("relative_to_surface", [False, True])
@pytest.mark.parametrize("locked", [False, True])
def test_split_interfaces_preserve_independent_matrix_and_metadata(relative_to_surface, locked):
    domain = DiscretizedDomain2D(4, 6, 1, 1)
    surface_depths = np.arange(domain.interface_shape[0]) / 10
    depths = surface_depths[:, None] + [0, 2, 4]
    rng = np.random.default_rng(91)
    interface = make_interface(domain, depths, surface=True, rng=rng)
    interface._adj_roughness_multipliers = np.array([1., 2., 3.])
    interface.apply(OneBoreholeDepthUpdater([0, 2, 4], ref_x=1.5))
    interface.apply("reverse_erosion")
    interface.adjust_top_of_surface_interface_to_zero()
    if locked:
        interface.lock_interfaces()
    original_depths = interface.interfaces_matrix.copy()

    soil, surface = interface.get_surface_and_subsurface_interfaces(relative_to_surface)
    expected_soil = original_depths.copy()
    if relative_to_surface:
        expected_soil -= original_depths[:, :1]
    expected_soil[:, 0] = 0
    np.testing.assert_array_equal(soil.interfaces_matrix, expected_soil)
    np.testing.assert_array_equal(surface.interfaces_matrix, original_depths[:, :1])
    np.testing.assert_array_equal(soil.get_config["adj_roughness_multipliers"], [0, 2, 3])
    np.testing.assert_array_equal(surface.get_config["adj_roughness_multipliers"], [1])
    assert soil.get_config["ref_x"] == 1.5
    assert soil.get_config["overlap_resolving_technique"] == "reverse_erosion"
    assert surface.get_config["adjust_top_surface_zero"] is True
    assert not soil.generate_surface
    assert surface.generate_surface
    assert soil.n_soil_soil_interfaces == 2
    assert surface.n_soil_soil_interfaces == 0

    for part in (soil, surface):
        assert part.get_config["locked"] is locked
        assert part.remesh_interp_method == interface.remesh_interp_method
        assert not np.shares_memory(part.interfaces_matrix, interface.interfaces_matrix)
        assert part.domain == interface.domain
        assert part.domain is not interface.domain
        assert part.rng is not rng
    assert soil.domain is not surface.domain
    assert soil.rng is not surface.rng
    soil.domain.x_centers[0] += 0.1
    np.testing.assert_array_equal(surface.domain.x_centers, interface.domain.x_centers)
    assert soil.domain.x_centers[0] != interface.domain.x_centers[0]
    expected_draws = np.random.default_rng(91).random(5)
    np.testing.assert_array_equal(soil.rng.random(5), expected_draws)
    np.testing.assert_array_equal(surface.rng.random(5), expected_draws)
    np.testing.assert_array_equal(rng.random(5), expected_draws)
    soil.get_config["adj_roughness_multipliers"][1] = 90
    surface.get_config["adj_roughness_multipliers"][0] = 80
    assert interface.get_config["locked"] is locked
    np.testing.assert_array_equal(interface.get_config["adj_roughness_multipliers"], [1, 2, 3])
    np.testing.assert_array_equal(interface.interfaces_matrix, original_depths)


def test_borehole_update_does_not_mutate_depth_inputs_and_can_be_reused():
    domain = DiscretizedDomain2D(4, 6, 1, 1)
    depths = np.array([0.0, 2.0])
    updater = OneBoreholeDepthUpdater(depths)
    interface = make_interface(domain, [1, 4], surface=True)

    updated, _ = updater.update_interfaces_depths(interface)
    np.testing.assert_array_equal(updated[0], [1, 3])
    np.testing.assert_array_equal(interface.interfaces_matrix[0], [1, 4])
    np.testing.assert_array_equal(depths, [0, 2])
    for _ in range(2):
        interface.apply(updater)
        np.testing.assert_array_equal(interface.interfaces_matrix[0], [1, 3])
        np.testing.assert_array_equal(depths, [0, 2])


def test_surface_validator_checks_the_signed_surface_column():
    domain = DiscretizedDomain2D(4, 6, 1, 1)
    assert not make_interface(domain, [-0.001, 2], surface=True).check_if_surface_is_okay()
    assert make_interface(domain, [0, -1], surface=True).check_if_surface_is_okay()


@pytest.mark.parametrize(
    "depth, accepted",
    [(0., True), (-1e-12, True), (-1e-10, True), (-2e-10, False), (-1e-3, False),
     (np.nan, False), (np.inf, False), (-np.inf, False)],
)
def test_surface_validator_allows_only_finite_depths_within_tolerance(depth, accepted):
    interface = make_interface(DiscretizedDomain2D(4, 6, 1, 1), [0, 2], surface=True)
    interface.interfaces_matrix[0, 0] = depth
    assert interface.check_if_surface_is_okay() is accepted


def test_seeded_surface_generation_can_keep_or_adjust_its_vertical_datum():
    domain = DiscretizedDomain2D(4, 6, 1, 1)

    def generate(adjust):
        settings = {
            "generate_surface": True,
            "rough_interface_generator_instance": UniformInterfaceGen(0.3, True, [1, 1, 1]),
            "savgol2d_smoother_settings": {"filter_window_length": 0},
            "interfaces_depths_updater": "equidistant",
            "interfaces_depth_reference_point_x": None,
            "adjust_surface_top_to_zero": adjust,
        }
        return DiscretizedInterfaces2DFromDict(domain, 3, settings, rng=np.random.default_rng(2))

    with pytest.warns(UserWarning, match="not adjusted to zero"):
        signed = generate(False)
    normalized = generate(True)
    min_depth = signed.interfaces_matrix[:, 0].min()

    assert signed._locked and normalized._locked
    assert min_depth < -1e-10
    assert not signed.check_if_surface_is_okay()
    assert normalized.check_if_surface_is_okay()
    assert normalized.interfaces_matrix[:, 0].min() == 0
    np.testing.assert_array_equal(normalized.interfaces_matrix, signed.interfaces_matrix - min_depth)
    assert signed.rng.bit_generator.state == normalized.rng.bit_generator.state


def test_locked_signed_surface_can_be_restored_and_classified():
    domain = DiscretizedDomain2D(4, 6, 1, 1)
    signed_depths = np.column_stack(([-1, -1, -1, 1, 1, 1], np.full(6, 3)))
    interface = make_interface(domain, signed_depths, surface=True)
    GlobalSoilInterfaceConfig.reset()
    try:
        with pytest.warns(UserWarning, match="not adjusted to zero"):
            GlobalSoilInterfaceConfig.set_soil_interface(interface)
        with pytest.warns(UserWarning, match="not adjusted to zero"):
            restored = DiscretizedInterfaces2D.from_config(interface.get_config)
        np.testing.assert_array_equal(interface.interfaces_matrix, signed_depths)
        np.testing.assert_array_equal(restored.interfaces_matrix, signed_depths)
        assert restored._locked
        lithology = LithologicalDomain2D(domain)
        np.testing.assert_array_equal(lithology.lithological_matrix[:, 0], ["1", "1", "0", "0"])
    finally:
        GlobalSoilInterfaceConfig.reset()


def test_default_smoother_adapts_to_short_interfaces():
    domain = DiscretizedDomain2D(4, 6, 1, 1)
    samples = np.array([0, 2, 6, 4, 3, 5], dtype=float)
    interface = make_interface(domain, np.column_stack((samples, samples + 2)), surface=True)
    expected = savgol_filter(interface.interfaces_matrix, 5, 3, axis=0)
    interface.apply(SavGol2DSmoother())
    np.testing.assert_allclose(interface.interfaces_matrix, expected)


def test_smoother_handles_the_smallest_grid_and_validates_explicit_windows():
    domain = DiscretizedDomain2D(1, 3, 1, 1)
    interface = make_interface(domain, [0, 1])
    original = interface.interfaces_matrix.copy()
    interface.apply(SavGol2DSmoother()).apply(SavGol2DSmoother(0))
    np.testing.assert_array_equal(interface.interfaces_matrix, original)
    with pytest.raises(ValueError, match="filter_window_length.*3 interface points"):
        interface.apply(SavGol2DSmoother(7, 1))


def test_single_layer_host_accepts_an_obstruction(activate_surface):
    domain = DiscretizedDomain2D(4, 4, 1, 1)
    activate_surface(domain, [0])
    obstructions = LithologicalDomain2DFromObstruction2D(domain)
    obstructions.add_obstruction2D(rectangle(), [1, 1], "Pipe")
    np.testing.assert_array_equal(
        np.argwhere(obstructions.lithological_matrix == "Pipe_1"), [[1, 1]]
    )


def test_offset_obstruction_coordinates_ignore_input_dtype_and_preserve_input(activate_surface):
    domain = DiscretizedDomain2D(6, 6, 1, 0.25)
    surface = np.r_[0.0, np.full(7, 0.75)]
    activate_surface(domain, np.c_[surface, surface + 3], surface=True)
    shape = rectangle(0.25, 1, 0.25)
    for coordinates in [np.array([2, 1]), np.array([2.0, 1.0])]:
        obstructions = LithologicalDomain2DFromObstruction2D(domain)
        obstructions.add_obstruction2D(shape, coordinates, "Pipe")
        np.testing.assert_array_equal(coordinates, [2, 1])
        np.testing.assert_array_equal(
            np.argwhere(obstructions.lithological_matrix == "Pipe_1"), [[2, 7]]
        )


@pytest.mark.parametrize("mode", ["original", "round_trip", "legacy"])
def test_obstruction_refresh_applies_the_current_surface_once(activate_surface, mode):
    domain = DiscretizedDomain2D(6, 6, 1, 1)
    surface = np.r_[0.0, np.ones(7)]
    activate_surface(domain, np.c_[surface, surface + 3], surface=True)
    obstructions = LithologicalDomain2DFromObstruction2D(domain)
    obstructions.add_obstruction2D(rectangle(), [2, 1], "Pipe")

    if mode != "original":
        config = obstructions.get_config
        if mode == "legacy":
            config["obstruction2d_dict_list"]["0"].pop("relative_shift_ref2d_to_xy", None)
        obstructions = LithologicalDomain2DFromObstruction2D.from_config(config)

    np.testing.assert_array_equal(
        np.argwhere(obstructions.lithological_matrix == "Pipe_1"), [[2, 2]]
    )
    obstructions.refresh()
    np.testing.assert_array_equal(
        np.argwhere(obstructions.lithological_matrix == "Pipe_1"), [[2, 2]]
    )
    activate_surface(domain, np.c_[2 * surface, 2 * surface + 3], surface=True)
    with pytest.warns(UserWarning, match="Lithological"):
        obstructions.refresh()
    np.testing.assert_array_equal(
        np.argwhere(obstructions.lithological_matrix == "Pipe_1"), [[2, 3]]
    )


def test_legacy_refresh_preserves_applied_integer_truncated_coordinates(activate_surface):
    domain = DiscretizedDomain2D(6, 6, 1, 0.25)
    surface = np.r_[0.0, np.full(7, 0.75)]
    activate_surface(domain, np.c_[surface, surface + 3], surface=True)
    obstructions = LithologicalDomain2DFromObstruction2D(domain)
    obstructions.add_obstruction2D(rectangle(0.25, 1, 0.25), [2.0, 0.25], "Pipe")
    config = obstructions.get_config
    legacy = config["obstruction2d_dict_list"]["0"]
    legacy.pop("relative_shift_ref2d_to_xy", None)
    legacy["shift_ref2d_to_xy"] = np.array([2, 1])

    loaded = LithologicalDomain2DFromObstruction2D.from_config(config)
    loaded.refresh()
    np.testing.assert_array_equal(loaded.lithological_matrix, obstructions.lithological_matrix)


def test_obstruction_config_restores_numeric_insertion_order(activate_surface):
    domain = DiscretizedDomain2D(4, 4, 1, 1)
    activate_surface(domain, [0, 2])
    obstructions = LithologicalDomain2DFromObstruction2D(domain)
    for obstruction_id in range(1, 12):
        obstructions.add_obstruction2D(rectangle(obstruction_id=obstruction_id), [1, 1], "Pipe")
    config = obstructions.get_config
    config["obstruction2d_dict_list"] = dict(sorted(config["obstruction2d_dict_list"].items()))

    loaded = LithologicalDomain2DFromObstruction2D.from_config(config)
    loaded.refresh()
    assert loaded.lithological_matrix[1, 1] == "Pipe_11"


def test_vertical_only_lithology_remesh_preserves_layer_boundaries(activate_surface):
    domain = DiscretizedDomain2D(6, 6, 1, 1, origin_x=2)
    activate_surface(domain, [0, 2, 4])
    lithology = LithologicalDomain2D(domain)
    refined = lithology.remeshing_lithological_matrix(1, 0.5, replace=False)
    assert refined.domain.shape == (6, 12)
    np.testing.assert_array_equal(refined.domain.origins, [2, 0])
    np.testing.assert_array_equal(
        refined.lithological_matrix, np.repeat(lithology.lithological_matrix, 2, axis=1)
    )
    assert lithology.domain.shape == (6, 6)


@pytest.mark.parametrize("replace", [True, False])
def test_identical_grid_keeps_lithology_metadata(activate_surface, replace):
    domain = DiscretizedDomain2D(6, 6, 1, 1)
    activate_surface(domain, [0, 2, 4])
    lithology = LithologicalDomain2D(domain)
    result = lithology.remeshing_lithological_matrix(1, 1, replace=replace)
    if replace:
        assert result is None
        result = lithology
    else:
        assert result is not lithology
        assert not np.shares_memory(result.lithological_matrix, lithology.lithological_matrix)
    assert result.lm_type == "from_interface_config"
    assert result.init_domain is None


def test_default_lithological_domain_uses_active_domain(activate_surface):
    domain = DiscretizedDomain2D(6, 6, 1, 1, origin_x=2)
    activate_surface(domain, [0, 2, 4])
    lithology = LithologicalDomain2D()
    assert lithology.domain == domain
    np.testing.assert_array_equal(lithology.lithological_matrix[0], list("112233"))


def test_merge_obstructions_overlays_only_occupied_cells():
    earlier = rectangle(1, 2, 2, obstruction_id=4)
    later = Obstruction2D(1, ["o", "o"])
    later.circle_2d(3, 7)
    later.shift_grid_one_axis("x", 2)
    later_before = later.grid2d.copy()

    earlier.merge_shapes(later)
    assert np.count_nonzero(earlier.grid2d == 4) == 4
    assert np.count_nonzero(earlier.grid2d == 7) == 9
    np.testing.assert_array_equal(later.grid2d, later_before)


@pytest.mark.parametrize("bit_generator", [np.random.MT19937, np.random.Philox])
def test_interface_restore_preserves_nondefault_random_stream(bit_generator):
    domain = DiscretizedDomain2D(4, 6, 1, 1)
    generator = np.random.Generator(bit_generator(19))
    interface = make_interface(domain, [0, 2], rng=generator)
    generator.random(13)

    restored = DiscretizedInterfaces2D.from_config(interface.get_config)
    assert type(restored.rng.bit_generator) is bit_generator
    np.testing.assert_array_equal(restored.rng.random(20), interface.rng.random(20))
