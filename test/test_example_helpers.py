"""Exercise reusable example helpers outside their notebooks."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import modgen2d as mg
from modgen2d.interface import DiscretizedInterfaces2D
from modgen2d.random_generators import Constant


def load_helper(folder, module_name):
    source = Path(__file__).resolve().parents[1] / "examples" / folder / f"{module_name}.py"
    if not source.is_file():
        pytest.skip("The example files must be staged beside the tests.")
    spec = importlib.util.spec_from_file_location(module_name, source)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def test_shear_strength_helper_can_plot_logarithmic_scale():
    helper = load_helper("example1_undrained_shear_strength", "example1_helper_functions")
    domain = mg.DiscretizedDomain2D(2, 2, 1, 1)
    values = np.array([[1., 2.], [3., 4.]])
    model = SimpleNamespace(
        simulated_profiles={"su": values},
        lit_domain=SimpleNamespace(domain=domain, gwt_depth=None),
    )
    figure, axes = plt.subplots()
    try:
        helper.plot_profile(model, "su", values, ax=axes, vlog=True, legend=False)
        figure.canvas.draw()
        assert isinstance(axes.images[0].norm, LogNorm)
    finally:
        plt.close(figure)


def test_geology_helper_csv_registers_wet_and_dry_properties(monkeypatch):
    # Make the baseline's unrelated eager optional import succeed.
    monkeypatch.setitem(sys.modules, "fbm", SimpleNamespace(FBM=object))
    helper = load_helper("example3_large_geology", "example3_helper_functions")
    features = mg.FeaturesConfig()
    features.add_feature("def", Constant("sand"))
    prop = mg.MainProperty("vs", features)
    table = pd.DataFrame(
        {"vs_wet_a": [150], "vs_wet_b": [150], "vs_dry_a": [100], "vs_dry_b": [100]},
        index=["sand"],
    )
    assert helper.add_features_from_pd(
        np.random.default_rng(17), prop, "vs", "def", table
    ) is prop


def test_geology_helper_imports_without_optional_fbm(monkeypatch):
    monkeypatch.setitem(sys.modules, "fbm", None)
    helper = load_helper("example3_large_geology", "example3_helper_functions")
    assert hasattr(helper, "ManualObstruction2D")


def test_fractional_brownian_helper_imports_backend_in_generator(monkeypatch):
    fake_backend = ModuleType("fbm")

    class FakeFBM:
        def __init__(self, n, hurst, length, method):
            assert (hurst, length, method) == (0.6, 4, "daviesharte")
            self.n = n

        def fbm(self):
            return np.arange(self.n + 1)

    fake_backend.FBM = FakeFBM
    monkeypatch.setitem(sys.modules, "fbm", fake_backend)
    helper = load_helper("example3_large_geology", "example3_helper_functions")
    interface = DiscretizedInterfaces2D(mg.DiscretizedDomain2D(4, 6, 1, 1), 2, False)
    generator = helper.FBMInterfaceGen(0.6, 4, "daviesharte", False, [0, 2])
    interface.apply(generator)
    np.testing.assert_array_equal(interface.interfaces_matrix, np.c_[np.zeros(6), 2 * np.arange(6)])
