"""Regression tests for property generation and release API validation."""

import warnings
from importlib import import_module
from pathlib import Path
import re

import numpy as np
import pytest

import modgen2d as mg
from modgen2d.interface import DiscretizedInterfaces2D
from modgen2d.random_generators import Constant, DiscreteChoice, LogUniform, Normal, Uniform
from modgen2d.spatial_simulator2d import (
    ConstantSimulator,
    CovarianceDecompositionSimulator,
    GSToolsSimulator,
)


@pytest.fixture
def make_layered_collection():
    mg.GlobalSoilInterfaceConfig.reset()
    yield layered_collection
    mg.GlobalSoilInterfaceConfig.reset()


def layered_collection(*, sentinel=-99999, overflow=False):
    domain = mg.DiscretizedDomain2D(6, 3, .5, .5)
    interfaces = DiscretizedInterfaces2D(domain, 2, False)
    interfaces.set_interfaces_matrix(np.tile([0., 1.5], (14, 1)))
    mg.GlobalSoilInterfaceConfig.set_soil_interface(interfaces)

    features = mg.FeaturesConfig()
    prop_materials = (("def", "sand", 35), ("U", "stone", 37), ("V", "pipe", 38))
    for feature, material, _ in prop_materials:
        features.add_feature(feature, Constant(material))
    lithologies = mg.LithologicalDomain2DCollection(features.get_feature_ids())
    lithologies.add_lithological_domain_from_soil_interface_config(
        mg.LithologicalDomain2D(domain, gwt_depth=1.2)
    )
    for feature, name, order in (("U", "z_earlier", 1), ("V", "a_later", 2)):
        shape = mg.Obstruction2D(.5, ["o", "o"])
        shape.rectangle_2d(1, 1, 1)
        layer = mg.LithologicalDomain2DFromObstruction2D(domain, name)
        layer.add_obstruction2D(shape, [1., 1.], feature)
        lithologies.add_lithological_domain_from_obstruction2d(name, layer, lit_order=order)
    lithologies.lock()

    materials = mg.MainPropertiesConfig(features)
    prop = mg.MainProperty("strength", features)
    for feature, material, mean in prop_materials:
        distribution = mg.PropertyDistribution("strength", Constant(mean))
        if overflow and feature == "V":
            distribution = mg.PropertyDistribution(
                "strength", Constant(1e308), Constant(0), "stdev", Constant(1e308)
            )
        prop.add_material_property_of_feature(feature, material, distribution)
    materials.add_main_property(prop)
    materials.lock_and_generate_sample_properties(lithologies)
    simulator = CovarianceDecompositionSimulator(
        4, 2, simulated_val_for_ignored_lit_property=sentinel, rng=np.random.default_rng(71260)
    )
    return mg.GeneratedProfileCollection2D(materials, lithologies, simulator)


@pytest.mark.parametrize("sentinel", [-99999, -12345])
def test_clipped_overlap_retains_background_and_priority(make_layered_collection, tmp_path, sentinel):
    collection = make_layered_collection(sentinel=sentinel)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        collection.simulate_property_profile("strength", min_val=30, max_val=40)

    merged = collection.merged_generated_model2d
    expected = np.full((12, 6), 35.)
    expected[2:4, 2:4] = 38.
    np.testing.assert_array_equal(merged.simulated_profiles["strength"], expected)
    assert not recorded
    for name, inside in (("z_earlier", 37), ("a_later", 38)):
        model = collection.get_generated_model2d(name)
        np.testing.assert_array_equal(
            model.simulated_profiles["strength"],
            np.where(model.lit_domain.lithological_matrix == "X", sentinel, inside),
        )
    collection.check()
    output = tmp_path / "overlap.h5"
    collection.save_to_hdf5(output)
    assert output.is_file()


def test_generation_uses_lithological_priority_even_if_sets_are_reordered(make_layered_collection):
    collection = make_layered_collection()
    sets = collection.generated_model2d_set
    reordered = {name: sets[name] for name in ("def", "a_later", "z_earlier")}
    sets.clear()
    sets.update(reordered)
    collection.simulate_property_profile("strength")
    values, counts = np.unique(
        collection.merged_generated_model2d.simulated_profiles["strength"],
        return_counts=True,
    )
    np.testing.assert_array_equal(values, [35, 38])
    np.testing.assert_array_equal(counts, [68, 4])


@pytest.mark.parametrize("min_val,max_val", [(3., 2.), (float("nan"), None), (None, np.inf)])
def test_invalid_clip_bounds_raise(min_val, max_val):
    with pytest.raises(ValueError):
        mg.GeneratedProfileCollection2D.clip_simulated_profile([1., 4.], min_val, max_val)


def test_clip_preserves_an_entirely_ignored_profile_and_fractional_bounds():
    clip = mg.GeneratedProfileCollection2D.clip_simulated_profile
    np.testing.assert_array_equal(clip(np.array([-99]), min_val=0, simulated_val_for_ignored_lit_property=-99), [-99])
    np.testing.assert_array_equal(clip(np.array([0, 2]), min_val=.5), [.5, 2.])
    with pytest.raises(ValueError, match="ignored lithology"):
        clip(np.array([-100.]), min_val=-99, simulated_val_for_ignored_lit_property=-99)


def test_overflow_keeps_profiles_and_rng_unchanged(make_layered_collection):
    collection = make_layered_collection(overflow=True)
    prior = collection.spatial_simulator2d_instance.rng.bit_generator.state
    with pytest.raises(ValueError, match="nonfinite"):
        collection.simulate_property_profile("strength")
    assert collection.spatial_simulator2d_instance.rng.bit_generator.state == prior
    for model in [*collection.generated_model2d_set.values(), collection.merged_generated_model2d]:
        assert model.simulated_profiles == {}


@pytest.mark.parametrize("failure_stage", ["clipping", "standardized merge", "property merge"])
def test_failed_generation_preserves_existing_profiles_and_seeded_retry(
    make_layered_collection, monkeypatch, tmp_path, failure_stage,
):
    sentinel = 99
    collection = make_layered_collection(sentinel=sentinel)
    existing = "___z_vals_0"
    collection.simulate_zvals_property_profile(existing)
    path = tmp_path / "before_generation.h5"
    collection.save_to_hdf5(path)
    control = mg.read_hdf5_file(path)
    models = [*collection.generated_model2d_set.values(), collection.merged_generated_model2d]
    snapshots = [(model.simulated_profiles, model.simulated_profiles[existing].copy()) for model in models]
    sampled = collection.sampled_properties
    rng = collection.spatial_simulator2d_instance.rng
    prior = rng.bit_generator.state

    if failure_stage == "clipping":
        with pytest.raises(ValueError, match="Clipping maps valid values to the ignored lithology sentinel"):
            collection.simulate_property_profile("strength", min_val=sentinel)
    else:
        merge = collection.get_merged_simulated_profile
        calls_until_failure = 2
        if failure_stage == "property merge":
            calls_until_failure += len(collection.generated_model2d_set)

        def fail_during_merge(*args, **kwargs):
            nonlocal calls_until_failure
            calls_until_failure -= 1
            if calls_until_failure == 0:
                assert rng.bit_generator.state != prior
                raise RuntimeError(failure_stage)
            return merge(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(mg.GeneratedProfileCollection2D, "get_merged_simulated_profile",
                          staticmethod(fail_during_merge))
            with pytest.raises(RuntimeError, match=failure_stage):
                collection.simulate_property_profile("strength")

    assert collection.spatial_simulator2d_instance.rng is rng
    assert rng.bit_generator.state == prior
    assert collection.sampled_properties is sampled
    assert sampled == control.sampled_properties
    for model, (profiles, expected) in zip(models, snapshots):
        assert model.simulated_profiles is profiles
        assert profiles.keys() == {existing}
        np.testing.assert_array_equal(profiles[existing], expected)

    for model_collection in (collection, control):
        model_collection.simulate_property_profile("strength")
        model_collection.simulate_zvals_property_profile("next")
    for name in (*collection.generated_model2d_set, None):
        actual = collection.get_simulated_profiles(name)
        expected = control.get_simulated_profiles(name)
        assert actual.keys() == {existing, "strength", "next"}
        for field in expected:
            np.testing.assert_array_equal(actual[field], expected[field])


def test_generated_model_remesh_preserves_profiles_and_metadata(make_layered_collection):
    collection = make_layered_collection()
    collection.simulate_property_profile("strength")
    model = collection.get_generated_model2d("a_later")
    refined = model.remesh(.5, .25)
    assert model.lit_domain.domain.shape == (12, 6)
    assert refined.lit_domain.domain.shape == (12, 12)
    assert refined.lit_order == model.lit_order
    assert refined.gwt_depth == model.gwt_depth
    assert refined.simulated_val_for_ignored_lit_property == model.simulated_val_for_ignored_lit_property
    np.testing.assert_array_equal(
        refined.simulated_profiles["strength"],
        np.repeat(model.simulated_profiles["strength"], 2, axis=1),
    )
    refined.check()


def test_manually_added_infinite_profile_fails_model_validation(make_layered_collection):
    collection = make_layered_collection()
    collection.simulate_property_profile("strength")
    model = collection.get_generated_model2d("def")
    model.simulated_profiles["strength"][0, 0] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        model.check()


@pytest.mark.parametrize(("factory", "args"), [
    (Uniform, (1, np.inf)),
    (Uniform, (-1e308, 1e308)),
    (LogUniform, (1, np.inf)),
    (Normal, (0, -1)),
    (Normal, (0, np.inf)),
    (Normal, (np.inf, 1)),
    (DiscreteChoice, ([0, 1], [-.1, 1.1])),
    (DiscreteChoice, ([0, 1], [np.nan, 0.])),
    (DiscreteChoice, ([],)),
    (DiscreteChoice, ([0, np.inf],)),
])
def test_invalid_generators_fail_at_construction(factory, args):
    with pytest.raises(ValueError):
        factory(*args)


def test_discrete_categories_are_validated_before_numpy_coercion():
    with pytest.raises(TypeError, match="all numbers or all strings"):
        DiscreteChoice([1, "sand"])
    draws = DiscreteChoice(np.array([1, 2], dtype=object), [0, 1]).generate(5)
    np.testing.assert_array_equal(draws, [2] * 5)


@pytest.mark.parametrize("simulator", [
    ConstantSimulator,
    lambda: CovarianceDecompositionSimulator(4, 2),
    lambda: GSToolsSimulator(4, 2),
])
def test_simulator_rejects_invalid_coordinates_means_and_spreads(simulator):
    simulator = simulator()
    with pytest.raises(ValueError, match="finite"):
        simulator.simulate([[0, 0], [1, np.nan]])
    with pytest.raises(ValueError, match="finite"):
        simulator.simulate([[0, 0]], mean=np.inf)
    for sigma in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="sigma"):
            simulator.simulate([[0, 0]], sigma=sigma)
    with pytest.raises(ValueError, match="nonfinite"):
        simulator.simulate([[0, 2]], mean=[1e308, 1e308], sigma=0)


def test_cmd_duplicate_points_report_coordinate_problem():
    simulator = CovarianceDecompositionSimulator(4, 2)
    with pytest.raises(ValueError, match="duplicate coordinates"):
        simulator.simulate([[0, 0], [0, 0]])
    np.testing.assert_array_equal(simulator.simulate([[0, 0], [0, 0]], mean=5, sigma=0), [5, 5])


@pytest.mark.parametrize(("simulator_type", "diagonal"), [
    (CovarianceDecompositionSimulator, np.exp(-1.5)),
    (GSToolsSimulator, np.exp(-np.hypot(.5, 1.))),
])
def test_spatial_ensemble_retains_mean_variance_and_anisotropy(simulator_type, diagonal):
    points = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    simulator = simulator_type(4, 2, rng=np.random.default_rng(71260))
    draws = np.array([simulator.simulate(points, [10., 3.], 2.) for _ in range(480)])
    np.testing.assert_allclose(draws.mean(axis=0), [10., 10., 13., 13.], rtol=0, atol=.32)
    np.testing.assert_allclose(draws.var(axis=0, ddof=1), [4.] * 4, rtol=0, atol=.85)
    np.testing.assert_allclose(
        np.corrcoef(draws, rowvar=False)[0, 1:],
        [np.exp(-.5), np.exp(-1.), diagonal],
        rtol=0, atol=.14,
    )


def test_public_exports_and_wildcard_import():
    namespace = {}
    exec("from modgen2d import *", namespace)
    for name in mg.__all__:
        assert namespace[name] is getattr(mg, name)
    from modgen2d.spatial_simulator2d import SpatialSimulator2DAbstract
    assert mg.spatial_simulator2d.SpatialSimulator2DAbstract is SpatialSimulator2DAbstract


def test_documented_api_imports():
    docs = Path(__file__).resolve().parents[1] / "docs" / "api"
    files = sorted(docs.glob("*.rst"))
    if not files:
        pytest.skip("API documentation must be staged beside the tests.")
    directive = re.compile(r"^\.\. (currentmodule|automodule|autoclass|autofunction):: (\S+)", re.M)
    for file in files:
        current = None
        for kind, target in directive.findall(file.read_text(encoding="utf-8")):
            if kind in {"currentmodule", "automodule"}:
                current = import_module(target)
            else:
                if "." in target:
                    path, name = target.rsplit(".", 1)
                    documented = getattr(import_module(path), name)
                else:
                    documented = getattr(current, target)
                assert callable(documented), f"{file.name} documents a noncallable {target}"
