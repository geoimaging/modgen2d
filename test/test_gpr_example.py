import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

import modgen2d as mg
from modgen2d.interface import DiscretizedInterfaces2D
from modgen2d.random_generators import Constant
from modgen2d.spatial_simulator2d import CovarianceDecompositionSimulator


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GPR = EXAMPLES / "example2_electromagnetic_model_GPR"


@pytest.fixture(scope="module")
def helper():
    path = GPR / "example2_helper_functions.py"
    if not path.is_file():
        pytest.skip("The example source is available from the repository checkout.")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def feature_config():
    config = mg.FeaturesConfig()
    config.add_feature("def", Constant("sand"))
    config.add_feature("U", Constant("PVC"))
    return config


@pytest.fixture
def domains(feature_config):
    mg.GlobalSoilInterfaceConfig.reset()
    try:
        domain = mg.DiscretizedDomain2D(4, 2, 0.25, 0.25)
        interface = DiscretizedInterfaces2D(domain, 2, False, rng=np.random.default_rng(81))
        interface.set_interfaces_matrix(np.tile([0, 0.75], (domain.shape[0] + 2, 1)))
        mg.GlobalSoilInterfaceConfig.set_soil_interface(interface)

        domains = mg.LithologicalDomain2DCollection(
            feature_config.get_feature_ids(), interface_set_name="soil"
        )
        domains.add_lithological_domain_from_soil_interface_config(
            mg.LithologicalDomain2D(domain, gwt_depth=1.25)
        )
        utility = mg.Obstruction2D(0.25, ["o", "o"])
        utility.rectangle_2d(0.5, 0.5, 1)
        utility_domain = mg.LithologicalDomain2DFromObstruction2D(domain)
        utility_domain.add_obstruction2D(utility, [1.0, 0.5], "U")
        domains.add_lithological_domain_from_obstruction2d("utility", utility_domain)
        domains.lock()
        yield domains
    finally:
        mg.GlobalSoilInterfaceConfig.reset()


def test_gpr_bivariate_uses_supplied_generator(helper):
    def draw(seed):
        generator = helper.CorrelatedUniformBivariateXLogY(
            20, 30, 0.1, 1, 0.78, np.random.default_rng(seed)
        )
        return generator.generate(100)

    np.testing.assert_array_equal(draw(17), draw(17))
    assert not np.array_equal(draw(17), draw(19))


def test_gpr_bivariate_correlation_targets_log_conductivity(helper):
    generator = helper.CorrelatedUniformBivariateXLogY(
        20, 30, 0.1, 1, 0.78, np.random.default_rng(17), correlation_type="pearson"
    )
    dc, ec = generator.generate(100_000).T
    log_ec = np.log10(ec)
    assert dc.min() >= 20 and dc.max() <= 30
    assert ec.min() >= 0.1 and ec.max() <= 1
    assert np.mean(dc) == pytest.approx(25, abs=0.05)
    assert np.var(dc) == pytest.approx(100 / 12, abs=0.10)
    assert np.mean(log_ec) == pytest.approx(-0.5, abs=0.005)
    assert np.var(log_ec) == pytest.approx(1 / 12, abs=0.002)
    assert np.corrcoef(dc, log_ec)[0, 1] == pytest.approx(0.78, abs=0.008)


def test_gpr_bivariate_defaults_to_gaussian_correlation(helper):
    generator = helper.CorrelatedUniformBivariateXLogY
    default = generator(20, 30, 0.1, 1, 0.78, np.random.default_rng(17))
    gaussian = generator(20, 30, 0.1, 1, 0.78, np.random.default_rng(17), correlation_type="gaussian")
    assert default.correlation_type == "gaussian"
    np.testing.assert_array_equal(default.generate(100), gaussian.generate(100))


@pytest.mark.parametrize("mode", ["gaussian", "pearson"])
@pytest.mark.parametrize("coefficient", [-0.999, -0.65, 0.0, 0.78, 0.999])
def test_gpr_bivariate_empirical_correlation_for_each_mode(helper, mode, coefficient):
    generator = helper.CorrelatedUniformBivariateXLogY(
        20, 30, 0.1, 1, coefficient, np.random.default_rng(274), correlation_type=mode
    )
    dc, ec = generator.generate(100_000).T
    expected = 6 * np.arcsin(coefficient / 2) / np.pi if mode == "gaussian" else coefficient
    assert np.corrcoef(dc, np.log10(ec))[0, 1] == pytest.approx(expected, abs=0.008)


@pytest.mark.parametrize("mode", ["gaussian", "pearson"])
@pytest.mark.parametrize("bounds,constant_axis,constant", [
    ((20, 20, 0.1, 1), 0, 20), ((20, 30, 0.01, 0.01), 1, 0.01),
])
def test_gpr_bivariate_constant_marginal_preserves_other_draws(helper, mode, bounds, constant_axis, constant):
    generator = helper.CorrelatedUniformBivariateXLogY(
        *bounds, 0.78, np.random.default_rng(17), correlation_type=mode
    )
    samples = generator.generate(1_000)
    assert np.isfinite(samples).all()
    np.testing.assert_array_equal(samples[:, constant_axis], constant)
    assert np.ptp(samples[:, 1 - constant_axis]) > 0


def test_gpr_bivariate_rejects_unknown_correlation_mode(helper):
    with pytest.raises(ValueError, match="correlation_type"):
        helper.CorrelatedUniformBivariateXLogY(20, 30, 0.1, 1, 0.78, correlation_type="rank")


def test_gpr_bivariate_produces_a_finite_y_at_the_float_limit(helper):
    maximum = np.finfo(float).max
    generator = helper.CorrelatedUniformBivariateXLogY(
        20, 30, maximum, maximum, 0.78, np.random.default_rng(17)
    )
    with np.errstate(over="raise"):
        np.testing.assert_array_equal(generator.generate(10)[:, 1], maximum)


def test_gpr_bivariate_reports_overflowing_x_range(helper):
    generator = helper.CorrelatedUniformBivariateXLogY(
        -1e308, 1e308, 0.1, 1, 0.78, np.random.default_rng(17)
    )
    with pytest.raises(ValueError, match="X bounds produce nonfinite samples"):
        generator.generate(10)


@pytest.mark.parametrize(
    "bounds",
    [(20, 30, 0.0, 1), (20, 30, 1, 0.1), (30, 20, 0.1, 1), (np.nan, 30, 0.1, 1)],
)
def test_gpr_bivariate_validates_bounds(helper, bounds):
    with pytest.raises(ValueError):
        helper.CorrelatedUniformBivariateXLogY(*bounds, 0.78)


def test_csv_helper_reads_wet_dry_and_both_cases(helper, feature_config, domains, tmp_path):
    csv = tmp_path / "materials.csv"
    csv.write_text(
        "material,dc_wet_a,dc_wet_b,ec_wet_a,ec_wet_b,dc_dry_a,dc_dry_b,ec_dry_a,ec_dry_b\n"
        "sand,24,24,0.4,0.4,4,4,0.01,0.01\n"
        "PVC,3.5,3.5,0.001,0.001,,,,\n",
        encoding="utf-8",
    )
    materials = pd.read_csv(csv, index_col="material")
    dc = mg.MainProperty("dc", feature_config)
    ec = mg.MainProperty("ec", feature_config)
    rng = np.random.default_rng(17)
    for mat, feature in (("sand", "def"), ("PVC", "U")):
        helper.add_features_from_pd(rng, ec, dc, 0.78, feature, materials.loc[[mat]])

    config = mg.MainPropertiesConfig(feature_config)
    config.add_main_property(dc)
    config.add_main_property(ec)
    sampled = helper.sample_gpr_properties(config, domains)

    for lit_id, (feature, _) in config.lit_id2material_dict.items():
        expected = {"wet": (24, 0.4), "dry": (4, 0.01)} if feature == "def" else {
            "both": (3.5, 0.001)
        }
        assert set(sampled["dc"][lit_id]) == set(sampled["ec"][lit_id]) == set(expected)
        for case, (dielectric, conductivity) in expected.items():
            assert sampled["dc"][lit_id][case]["mean"] == dielectric
            assert sampled["ec"][lit_id][case]["mean"] == pytest.approx(conductivity)


def test_csv_helper_reports_partial_dry_bounds(helper, feature_config):
    ec = mg.MainProperty("ec", feature_config)
    dc = mg.MainProperty("dc", feature_config)
    materials = pd.DataFrame(
        {"dc_wet_a": [20], "dc_wet_b": [30], "ec_wet_a": [0.1], "ec_wet_b": [1], "dc_dry_a": [3]},
        index=["sand"],
    )
    with pytest.raises(ValueError, match="four dry bounds"):
        helper.add_features_from_pd(np.random.default_rng(17), ec, dc, 0.78, "def", materials)


def test_gpr_maps_one_field_to_both_properties(helper, feature_config, domains, tmp_path):
    config = helper.create_gpr_property_config(feature_config, np.random.default_rng(17))
    sampled = helper.sample_gpr_properties(config, domains)
    collection = mg.GeneratedProfileCollection2D(
        config, domains, CovarianceDecompositionSimulator(4, 1, rng=np.random.default_rng(10))
    )
    helper.simulate_gpr_profiles(collection)
    assert set(collection.get_simulated_properties) == {"dc", "ec"}
    soil = collection.generated_model2d_set["soil"]
    wet = soil.lit_domain.domain.z_centers >= soil.gwt_depth
    expected = {"wet": ((20, 30), (0.1, 1)), "dry": ((3, 5), (0.01, 0.01))}
    for layer in np.unique(soil.lit_domain.lithological_matrix):
        for name, membership in (("wet", wet), ("dry", ~wet)):
            dc_mean = sampled["dc"][layer][name]["mean"]
            ec_mean = sampled["ec"][layer][name]["mean"]
            expected_dc, expected_ec = expected[name]
            assert expected_dc[0] <= dc_mean <= expected_dc[1]
            assert expected_ec[0] <= ec_mean <= expected_ec[1]
            mask = (soil.lit_domain.lithological_matrix == layer) & membership[None, :]
            z_dc = (soil.simulated_profiles["dc"][mask] / dc_mean - 1) / 0.05
            z_ec = (soil.simulated_profiles["ec"][mask] / ec_mean - 1) / 0.05
            np.testing.assert_allclose(z_dc, z_ec, atol=1e-12, rtol=0)
            if z_dc.size:
                assert np.std(z_dc) > 0

    merged = collection.merged_generated_model2d
    pvc = merged.lit_domain.lithological_matrix == "U_1"
    assert pvc.any()
    assert np.all((merged.simulated_profiles["dc"][pvc] >= 3) & (merged.simulated_profiles["dc"][pvc] <= 5))
    np.testing.assert_allclose(merged.simulated_profiles["ec"][pvc], 0.001)
    path = tmp_path / "gpr.h5"
    collection.save_to_hdf5(path)
    loaded = mg.read_hdf5_file(path, check_merged=True)
    for name in ("dc", "ec"):
        np.testing.assert_array_equal(
            loaded.merged_generated_model2d.simulated_profiles[name], merged.simulated_profiles[name]
        )


@pytest.mark.parametrize(
    ("folder", "notebook", "module_name"),
    [
        ("example1_undrained_shear_strength", "detailed_undrained_strength_generation", "example1_helper_functions"),
        ("example1_undrained_shear_strength", "multiple_undrained_strength_generation", "example1_helper_functions"),
        ("example2_electromagnetic_model_GPR", "detailed_em_generation", "example2_helper_functions"),
        ("example2_electromagnetic_model_GPR", "multiple_electromagnetic_generation", "example2_helper_functions"),
        ("example3_large_geology", "example_large_geology", "example3_helper_functions"),
    ],
)
def test_notebook_setup_creates_output_directory(folder, notebook, module_name, tmp_path, monkeypatch):
    path = EXAMPLES / folder / f"{notebook}.ipynb"
    if not path.is_file():
        pytest.skip("The example notebooks are available from the repository checkout.")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    setup_cell = next("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    notebook_dir = tmp_path / "example"
    notebook_dir.mkdir()
    module = ModuleType(module_name)
    module.__file__ = str(notebook_dir / f"{module_name}.py")
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.chdir(tmp_path)
    exec(compile(setup_cell, str(path), "exec"), {})
    assert (notebook_dir / "generated_h5_files").is_dir()
