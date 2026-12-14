"""Release regressions for lossless HDF5 output and model continuation."""

import itertools
import warnings

import h5py
import numpy as np
import pytest

import modgen2d as mg
from modgen2d.general_functions import restore_rng
from modgen2d.generated_model2d.b_collection_main import save_dict_to_hdf5
from modgen2d.interface import DiscretizedInterfaces2D
from modgen2d.random_generators import Constant
from modgen2d.spatial_simulator2d import (
    CovarianceDecompositionSimulator,
    GSToolsSimulator,
    load_simulator_from_config,
)

BIT_GENERATORS = (
    np.random.PCG64, np.random.PCG64DXSM, np.random.MT19937, np.random.Philox, np.random.SFC64,
)


@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.MT19937, np.random.Philox])
def test_restore_rng_continues_serialized_sequence(tmp_path, engine):
    original = np.random.Generator(engine(12345))
    # An odd number of 32-bit draws exercises cached words on 64-bit engines.
    original.integers(0, 2**32, size=5, dtype=np.uint32)

    path = tmp_path / "rng.h5"
    with h5py.File(path, "w") as output:
        save_dict_to_hdf5({"rng_state": original.bit_generator.state}, output)
    with h5py.File(path, "r") as saved:
        restored = restore_rng(mg.load_dict_from_hdf5(saved)["rng_state"])

    assert type(restored.bit_generator) is engine
    np.testing.assert_array_equal(
        restored.integers(0, 2**32, size=13, dtype=np.uint32),
        original.integers(0, 2**32, size=13, dtype=np.uint32),
    )
    np.testing.assert_array_equal(restored.random(20), original.random(20))


@pytest.fixture(autouse=True)
def isolated_global_interface():
    mg.GlobalSoilInterfaceConfig.reset()
    yield
    mg.GlobalSoilInterfaceConfig.reset()


def make_collection(
    simulator=CovarianceDecompositionSimulator, engine=np.random.PCG64,
    *, property_names=("strength",), label="Sand", stddev=0.0, sentinel=-99999, later_feature="V"
):
    domain = mg.DiscretizedDomain2D(6, 3, 0.5, 0.5)
    interface = DiscretizedInterfaces2D(
        domain, 2, False, rng=np.random.Generator(engine(311)),
    )
    interface.set_interfaces_matrix(np.tile([0.0, 1.5], (14, 1)))
    interface.apply("adjust_surface_top_to_zero")
    mg.GlobalSoilInterfaceConfig.set_soil_interface(interface)

    materials = [("def", label, 35), ("U", "Stone", 37), (later_feature, "Pipe", 38)]
    features = mg.FeaturesConfig()
    for feature, material, _ in materials:
        features.add_feature(feature, Constant(material))

    domains = mg.LithologicalDomain2DCollection(features.get_feature_ids())
    domains.add_lithological_domain_from_soil_interface_config(
        mg.LithologicalDomain2D(domain, gwt_depth=1.2, name="base")
    )
    # Lexical HDF5 ordering disagrees with the chronological anomaly order.
    for feature, name, order in [("U", "z_earlier", 1), (later_feature, "a_later", 2)]:
        shape = mg.Obstruction2D(0.5, ["o", "o"])
        shape.rectangle_2d(1, 1, 1)
        anomaly = mg.LithologicalDomain2DFromObstruction2D(domain, name)
        anomaly.add_obstruction2D(shape, [1.0, 1.0], feature)
        domains.add_lithological_domain_from_obstruction2d(name, anomaly, lit_order=order)
    domains.lock()

    properties = mg.MainPropertiesConfig(features)
    for property_name in property_names:
        prop = mg.MainProperty(property_name, features)
        for feature, material, mean in materials:
            prop.add_material_property_of_feature(
                feature, material, mg.PropertyDistribution(
                    property_name, Constant(mean), Constant(stddev), "stdev"
                )
            )
        properties.add_main_property(prop)
    properties.lock_and_generate_sample_properties(domains)
    gs_kwargs = {"mode_no": 24} if simulator is GSToolsSimulator else {}
    return mg.GeneratedProfileCollection2D(
        properties, domains, simulator(
            4, 2, rng=np.random.Generator(engine(312)),
            simulated_val_for_ignored_lit_property=sentinel, **gs_kwargs,
        ),
    )


def assert_model_equal(original, loaded):
    assert loaded.gwt_depth == original.gwt_depth
    assert loaded.lit_order == original.lit_order
    assert loaded.lit_domain.domain == original.lit_domain.domain
    assert loaded.lit_domain.interface_config_revision_id == (
        original.lit_domain.interface_config_revision_id
    )
    assert loaded.simulated_val_for_ignored_lit_property == (
        original.simulated_val_for_ignored_lit_property
    )
    assert loaded.lit_id2material_dict.keys() == original.lit_id2material_dict.keys()
    for key in original.lit_id2material_dict:
        np.testing.assert_array_equal(loaded.lit_id2material_dict[key],
                                      original.lit_id2material_dict[key])
    np.testing.assert_array_equal(loaded.lit_domain.lithological_matrix,
                                  original.lit_domain.lithological_matrix)
    assert loaded.simulated_profiles.keys() == original.simulated_profiles.keys()
    for key in original.simulated_profiles:
        np.testing.assert_array_equal(loaded.simulated_profiles[key],
                                      original.simulated_profiles[key])


@pytest.mark.parametrize(
    "simulator,engine",
    tuple(itertools.product((CovarianceDecompositionSimulator, GSToolsSimulator), BIT_GENERATORS)),
)
def test_editable_round_trip_and_continuation(tmp_path, simulator, engine):
    collection = make_collection(simulator, engine, stddev=0.5)
    interface = mg.GlobalSoilInterfaceConfig.get_interface_instance()
    collection.simulate_property_profile("strength")
    path = tmp_path / "edit.h5"
    collection.save_to_hdf5(path)
    mg.GlobalSoilInterfaceConfig.reset()

    restored = mg.read_hdf5_file(path)
    assert isinstance(restored.spatial_simulator2d_instance, simulator)
    assert isinstance(restored.spatial_simulator2d_instance.rng.bit_generator, engine)
    result_interface = mg.GlobalSoilInterfaceConfig.get_interface_instance()
    np.testing.assert_array_equal(result_interface.interfaces_matrix, interface.interfaces_matrix)
    np.testing.assert_array_equal(result_interface.rng.bit_generator.random_raw(8),
                                  interface.rng.bit_generator.random_raw(8))
    assert restored.sampled_properties == collection.sampled_properties
    assert restored.main_properties_unique_code == collection.main_properties_unique_code
    assert_model_equal(collection.merged_generated_model2d, restored.merged_generated_model2d)
    for name, model in collection.generated_model2d_set.items():
        assert_model_equal(model, restored.generated_model2d_set[name])

    for model_collection in (collection, restored):
        model_collection.simulate_zvals_property_profile("next")
        model_collection.check()
    assert_model_equal(collection.merged_generated_model2d, restored.merged_generated_model2d)
    for name, model in collection.generated_model2d_set.items():
        assert_model_equal(model, restored.generated_model2d_set[name])


def test_anomaly_priority_survives_alphabetical_hdf5_group_order(tmp_path):
    collection = make_collection()
    sets = collection.generated_model2d_set
    sets["z_earlier"] = sets.pop("z_earlier")
    assert list(sets) == ["def", "a_later", "z_earlier"]
    collection.simulate_property_profile("strength")
    path = tmp_path / "order.h5"
    collection.save_to_hdf5(path)
    restored = mg.read_hdf5_file(path)
    assert list(restored.generated_model2d_set) == ["def", "z_earlier", "a_later"]
    expected = np.full((12, 6), 35.0)
    expected[2:4, 2:4] = 38.0
    np.testing.assert_array_equal(restored.merged_generated_model2d.simulated_profiles["strength"], expected)
    np.testing.assert_array_equal(collection.merged_generated_model2d.simulated_profiles["strength"], expected)
    for model_collection in (collection, restored):
        model_collection.simulate_zvals_property_profile("next")
    assert_model_equal(collection.merged_generated_model2d, restored.merged_generated_model2d)


def test_custom_sentinel_survives_generation_and_loading(tmp_path):
    collection = make_collection(sentinel=-5111)
    collection.simulate_property_profile("strength")
    path = tmp_path / "sentinel.h5"
    collection.save_to_hdf5(path)
    restored = mg.read_hdf5_file(path)
    assert restored.spatial_simulator2d_instance.simulated_val_for_ignored_lit_property == -5111
    restored.simulate_zvals_property_profile("next")
    restored.check()
    for name, model in restored.generated_model2d_set.items():
        assert model.simulated_val_for_ignored_lit_property == -5111
        profile = model.simulated_profiles["strength"]
        np.testing.assert_array_equal(profile == -5111, model.lit_domain.lithological_matrix == "X")
    assert restored.merged_generated_model2d.simulated_val_for_ignored_lit_property == -5111


def test_model_sentinel_can_only_change_before_generation():
    collection = make_collection()
    model = collection.generated_model2d_set["z_earlier"]
    model.simulated_val_for_ignored_lit_property = -5111
    assert model.simulated_val_for_ignored_lit_property == -5111
    model.simulated_profiles["strength"] = np.ones(model.lit_domain.domain.shape)
    with pytest.raises(AttributeError, match="already been generated"):
        model.simulated_val_for_ignored_lit_property = -5112


@pytest.mark.parametrize("merged_only,include_interface", tuple(itertools.product((False, True), repeat=2)))
def test_read_only_round_trip(tmp_path, merged_only, include_interface):
    collection = make_collection()
    collection.simulate_property_profile("strength")
    path = tmp_path / "readonly.h5"
    collection.save_to_hdf5_read_only(
        path, save_merged_only=merged_only, save_interface=include_interface,
    )
    mg.GlobalSoilInterfaceConfig.reset()
    with pytest.raises(ValueError, match="read_only"):
        mg.read_hdf5_file(path)
    restored = mg.read_hdf5_file(path, read_only=True, check_merged=True)
    assert not hasattr(restored, "simulate_property_profile")
    assert isinstance(restored.merged_generated_model2d.lit_domain, mg.LithologicalDomain2DReadOnly)
    assert_model_equal(collection.merged_generated_model2d, restored.merged_generated_model2d)
    interface = mg.GlobalSoilInterfaceConfig.get_interface_instance()
    assert (interface is not None) is include_interface
    if include_interface:
        np.testing.assert_array_equal(interface.interfaces_matrix, np.tile([0.0, 1.5], (14, 1)))
    if merged_only:
        assert restored.generated_model2d_set == {}
    else:
        assert restored.generated_model2d_set.keys() == collection.generated_model2d_set.keys()
        for name, model in collection.generated_model2d_set.items():
            assert_model_equal(model, restored.generated_model2d_set[name])


def test_read_only_can_be_saved_again_without_an_interface(tmp_path):
    collection = make_collection()
    collection.simulate_property_profile("strength")
    path = tmp_path / "readonly.h5"
    mg.GlobalSoilInterfaceConfig.reset()
    collection.save_to_hdf5_read_only(path)
    restored = mg.read_hdf5_file(path, read_only=True)
    restored.save_to_hdf5_read_only(tmp_path / "again.h5")
    np.testing.assert_array_equal(restored.get_simulated_profiles(None)["strength"],
                                  collection.merged_generated_model2d.simulated_profiles["strength"])


@pytest.mark.parametrize(
    "merged_only,include_interface,include_lithology,include_metadata",
    tuple(itertools.product((False, True), repeat=4)),
)
def test_array_only_export_flags(tmp_path, merged_only, include_interface, include_lithology, include_metadata):
    collection = make_collection()
    collection.simulate_property_profile("strength")
    path = tmp_path / "arrays.h5"
    collection.save_to_hdf5_numpy(
        path, save_merged_only=merged_only, save_interface=include_interface,
        save_lithological_domain=include_lithology, save_properties_metadata=include_metadata,
        hdf5_compression_level=1,
    )
    with h5py.File(path) as saved:
        assert ("interfaces_matrix" in saved) is include_interface
        if include_interface:
            np.testing.assert_array_equal(saved["interfaces_matrix"][()], np.tile([0.0, 1.5], (14, 1)))
        group = saved["gen_model_2d_collection"]
        assert ("properties_metadata" in group) is include_metadata
        assert ("_generated_model2d_set" not in group) is merged_only

        merged = group["_merged_generated_model2d"]
        models = [(merged, collection.merged_generated_model2d)]
        if not merged_only:
            models.extend(
                (group["_generated_model2d_set"][name], model)
                for name, model in collection.generated_model2d_set.items()
            )
        for group, model in models:
            assert ("lit_domain" in group) is include_lithology
            assert ("properties_metadata" in group) is include_metadata
            profile = group["simulated_profiles"]["strength"]
            np.testing.assert_array_equal(profile[()], model.simulated_profiles["strength"])
            assert profile.compression == "gzip"


@pytest.mark.parametrize("label,property_name", [("argilé 岩", "strength"), ("Sand", "state"), ("Sand", "inc")])
def test_hdf5_values_are_decoded_by_type_not_property_name(tmp_path, label, property_name):
    collection = make_collection(property_names=(property_name,), label=label, stddev=0.5)
    collection.simulate_property_profile(property_name)
    path = tmp_path / "typed.h5"
    collection.save_to_hdf5(path)
    restored = mg.read_hdf5_file(path)
    assert_model_equal(collection.merged_generated_model2d, restored.merged_generated_model2d)
    assert set(restored.lit_id2material_dict["1"]) == {"def", label}


@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.MT19937])
def test_editable_round_trip_with_unicode_ids_state_profile_and_custom_sentinel(tmp_path, engine):
    collection = make_collection(
        engine=engine, property_names=("state",), stddev=0.5, sentinel=-5111, later_feature="岩",
    )
    collection.simulate_property_profile("state")
    path = tmp_path / "typed_collection.h5"
    collection.save_to_hdf5(path)
    restored = mg.read_hdf5_file(path)

    assert isinstance(restored.spatial_simulator2d_instance.rng.bit_generator, engine)
    merged = restored.merged_generated_model2d
    assert "岩_1" in merged.lit_domain.lithological_matrix
    assert_model_equal(collection.merged_generated_model2d, merged)
    for name, model in restored.generated_model2d_set.items():
        assert_model_equal(collection.generated_model2d_set[name], model)
        np.testing.assert_array_equal(model.simulated_profiles["state"] == -5111,
                                      model.lit_domain.lithological_matrix == "X")

    for model_collection in (collection, restored):
        model_collection.simulate_zvals_property_profile("next")
    assert_model_equal(collection.merged_generated_model2d, merged)
    for name, model in restored.generated_model2d_set.items():
        assert_model_equal(collection.generated_model2d_set[name], model)


def test_supported_gstools_load_without_simulator_type_warning(tmp_path):
    collection = make_collection(GSToolsSimulator)
    path = tmp_path / "gstools.h5"
    collection.save_to_hdf5(path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        restored = mg.read_hdf5_file(path)
    assert isinstance(restored.spatial_simulator2d_instance, GSToolsSimulator)
    assert not caught


@pytest.mark.parametrize("engine", BIT_GENERATORS)
def test_simulator_restores_numpy_bit_generator(engine):
    simulator = CovarianceDecompositionSimulator(4, 2, rng=np.random.Generator(engine(3)))
    simulator.rng.bit_generator.random_raw(3)
    restored = load_simulator_from_config(simulator.get_config)
    assert isinstance(restored.rng.bit_generator, engine)
    np.testing.assert_array_equal(restored.rng.bit_generator.random_raw(16),
                                  simulator.rng.bit_generator.random_raw(16))


def test_get_simulated_profiles_accepts_set_name():
    collection = make_collection()
    collection.simulate_property_profile("strength")
    assert collection.get_simulated_profiles("def") is collection.generated_model2d_set["def"].simulated_profiles
    assert collection.get_simulated_profiles(None) is collection.merged_generated_model2d.simulated_profiles


@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.SFC64])
def test_load_legacy_rng_state_encoding_and_model_without_sentinel(tmp_path, engine):
    collection = make_collection(engine=engine, stddev=0.5)
    collection.simulate_property_profile("strength")
    path = tmp_path / "v100.h5"
    collection.save_to_hdf5(path)
    interface = mg.GlobalSoilInterfaceConfig.get_interface_instance()

    # Reproduce v1.0.0's disk encoding and omitted model metadata.
    with h5py.File(path, "r+") as saved:
        group = saved["gen_model_2d_collection"]
        rng_paths = (
            saved["global_interface_config/_discretized_interface2d_instance/rng_state/state"],
            group["_spatial_simulator2d_instance/rng_state/state"],
        )
        model_rng = collection.spatial_simulator2d_instance.rng
        for rng_group, rng in zip(rng_paths, (interface.rng, model_rng)):
            for key, value in rng.bit_generator.state["state"].items():
                del rng_group[key]
                rng_group.create_dataset(key, data=str(value))

        for model in [group["_merged_generated_model2d"], *group["_generated_model2d_set"].values()]:
            metadata = model["properties_metadata"]
            if "simulated_val_for_ignored_lit_property" in metadata:
                del metadata["simulated_val_for_ignored_lit_property"]

    restored = mg.read_hdf5_file(path, check_merged=True)
    assert_model_equal(collection.merged_generated_model2d, restored.merged_generated_model2d)
    for model_collection in (collection, restored):
        model_collection.simulate_zvals_property_profile("continued")
    assert_model_equal(collection.merged_generated_model2d, restored.merged_generated_model2d)


def test_legacy_lossy_property_text_is_explicitly_rejected(tmp_path):
    collection = make_collection(property_names=("state",), stddev=0.5)
    collection.simulate_property_profile("state")
    path = tmp_path / "invalid_v100.h5"
    collection.save_to_hdf5(path)
    with h5py.File(path, "r+") as saved:
        profiles = saved["gen_model_2d_collection/_merged_generated_model2d/simulated_profiles"]
        array = profiles["state"][()]
        del profiles["state"]
        profiles.create_dataset("state", data=str(array))
    with pytest.raises(ValueError, match="formatted array string"):
        mg.read_hdf5_file(path)


def test_editable_loading_validates_saved_merge_by_default(tmp_path):
    collection = make_collection()
    collection.simulate_property_profile("strength")
    path = tmp_path / "corrupt.h5"
    collection.save_to_hdf5(path)
    interface = mg.GlobalSoilInterfaceConfig.get_interface_instance()
    with h5py.File(path, "r+") as saved:
        models = saved["gen_model_2d_collection"]
        earlier = models["_generated_model2d_set/z_earlier/simulated_profiles/strength"]
        merged = models["_merged_generated_model2d/simulated_profiles/strength"]
        merged[2:4, 2:4] = earlier[2:4, 2:4]
        config = mg.load_dict_from_hdf5(models)
    with pytest.raises(ValueError, match="differs from its ordered sets"):
        mg.GeneratedProfileCollection2D.from_config(config)
    with pytest.raises(ValueError, match="differs from its ordered sets"):
        mg.read_hdf5_file(path)
    assert mg.GlobalSoilInterfaceConfig.get_interface_instance() is interface
    for inspected in (mg.read_hdf5_file(path, check_merged=False), mg.read_hdf5_file(path, read_only=True)):
        assert inspected.get_simulated_profiles(None)["strength"][2, 2] == 37
    with pytest.raises(ValueError, match="differs from its ordered sets"):
        mg.read_hdf5_file(path, read_only=True, check_merged=True)


def test_serialization_distinguishes_types_with_legacy_sentinel_text(tmp_path):
    path = tmp_path / "types.h5"
    data = {"text": "__None__", "unset": None, "wide_integer": 2**103}
    with h5py.File(path, "w") as saved:
        save_dict_to_hdf5(data, saved)
    with h5py.File(path) as saved:
        assert mg.load_dict_from_hdf5(saved) == data


@pytest.mark.parametrize("damaged", ["not_hdf5", "truncated", "missing_configuration"])
def test_invalid_hdf5_preserves_active_interface(tmp_path, damaged):
    collection = make_collection()
    active_interface = mg.GlobalSoilInterfaceConfig.get_interface_instance()
    path = tmp_path / "damaged.h5"
    if damaged == "missing_configuration":
        with h5py.File(path, "w") as saved:
            saved.create_dataset("unrelated", data=[1])
        with pytest.raises(ValueError, match="no restorable ModGen2D model configuration"):
            mg.read_hdf5_file(path)
    else:
        if damaged == "truncated":
            collection.save_to_hdf5(path)
            with path.open("rb") as saved:
                header = saved.read(64)
            path.write_bytes(header)
        else:
            path.write_bytes(b"not an HDF5 file")
        with pytest.raises(OSError):
            mg.read_hdf5_file(path)
    assert mg.GlobalSoilInterfaceConfig.get_interface_instance() is active_interface


def test_failed_save_preserves_previous_hdf5_file(tmp_path):
    collection = make_collection()
    collection.simulate_property_profile("strength")
    path = tmp_path / "model.h5"
    collection.save_to_hdf5(path)
    original = path.read_bytes()

    collection.sampled_properties["invalid"] = object()
    with pytest.raises(TypeError):
        collection.save_to_hdf5(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
