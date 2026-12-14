"""Material sampling and spatial simulation for the electromagnetic examples."""

from numbers import Integral, Real

import modgen2d as mg2d
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm


def add_features_from_pd(
    rng,
    ec_main_property_instance,
    dc_main_property_instance,
    corr_coeff,
    feature_id,
    pd_dataframe,
    cov_distribution=None,
    cov_type="cov",
):
    """Set joint dielectric and conductivity mean distributions from a table.

    Rows are indexed by material name. The `dc_wet_a`, `dc_wet_b`, `ec_wet_a`
    and `ec_wet_b` columns give bounds for dimensionless relative permittivity
    and conductivity in mS/m. Supply all four corresponding `*_dry_*`
    bounds to distinguish dry material, or omit them to use one case for
    both moisture conditions. Use `sample_gpr_properties` to sample both means
    together for each lithological ID.
    """
    if ec_main_property_instance.main_property_name != "ec":
        raise ValueError("The conductivity property must be named 'ec'.")
    if dc_main_property_instance.main_property_name != "dc":
        raise ValueError("The relative permittivity property must be named 'dc'.")

    columns = {
        case: [f"{prop}_{case}_{bound}" for prop in ("dc", "ec") for bound in ("a", "b")]
        for case in ("wet", "dry")
    }
    for material_name, row in pd_dataframe.iterrows():
        wet_bounds = row.reindex(columns["wet"])
        dry_bounds = row.reindex(columns["dry"])
        if wet_bounds.isna().any():
            raise ValueError(f"{material_name}: all four wet bounds are required.")
        if dry_bounds.isna().any() and not dry_bounds.isna().all():
            raise ValueError(f"{material_name}: supply all four dry bounds or omit them.")

        available_bounds = [wet_bounds]
        if not dry_bounds.isna().all():
            available_bounds.append(dry_bounds)
        dc_distributions = []
        ec_distributions = []
        for bounds in available_bounds:
            joint_mean = CorrelatedUniformBivariateXLogY(
                *bounds.astype(float), corr_coeff, rng
            )
            dc_distributions.append(
                mg2d.PropertyDistribution("dc", joint_mean, cov_distribution, stdev_type=cov_type)
            )
            # The second mean from the joint draw replaces this scalar during sampling.
            ec_distributions.append(
                mg2d.PropertyDistribution(
                    "ec", mg2d.random_generators.Constant(0), cov_distribution, stdev_type=cov_type
                )
            )

        dc_main_property_instance.add_material_property_of_feature(
            feature_id, material_name, *dc_distributions
        )
        ec_main_property_instance.add_material_property_of_feature(
            feature_id, material_name, *ec_distributions
        )

    return ec_main_property_instance, dc_main_property_instance


def create_gpr_property_config(features_config, rng):
    """Build the two example properties and their sand and PVC distributions."""
    dc = mg2d.MainProperty("dc", features_config, description="Relative permittivity (dimensionless)")
    ec = mg2d.MainProperty("ec", features_config, description="Electrical conductivity (mS/m)")
    config = mg2d.MainPropertiesConfig(features_config)

    sand = pd.DataFrame(
        {
            "dc_wet_a": [20], "dc_wet_b": [30],
            "ec_wet_a": [0.1], "ec_wet_b": [1],
            "dc_dry_a": [3], "dc_dry_b": [5],
            "ec_dry_a": [0.01], "ec_dry_b": [0.01],
        },
        index=["sand"],
    )
    pvc = pd.DataFrame(
        {"dc_wet_a": [3], "dc_wet_b": [5], "ec_wet_a": [0.001], "ec_wet_b": [0.001]},
        index=["PVC"],
    )
    add_features_from_pd(
        rng, ec, dc, 0.78, "def", sand, mg2d.random_generators.Constant(0.05)
    )
    add_features_from_pd(rng, ec, dc, 0.78, "U", pvc)
    config.add_main_property(dc)
    config.add_main_property(ec)
    return config


def sample_gpr_properties(config, lithological_domains):
    """Sample one joint mean per lithological ID and moisture case."""
    config.lock_and_generate_sample_properties(lithological_domains)
    sampled = config.sampled_properties
    for lit_id, cases in sampled["dc"].items():
        for case in cases.keys():
            # The custom random generator returns a pair: [dc, ec].
            dc, ec = sampled["dc"][lit_id][case]["mean"][0]  
            sampled["dc"][lit_id][case]["mean"] = float(dc)
            sampled["ec"][lit_id][case]["mean"] = float(ec)
    return sampled


def simulate_gpr_profiles(collection):
    """Apply one standardized spatial field to both electromagnetic properties."""
    standardized_field = "_gpr_standardized"
    collection.simulate_zvals_property_profile(standardized_field)
    try:
        for property_name in ("dc", "ec"):
            collection.simulate_profile_from_zvals_property_profile(
                property_name, standardized_field
            )
    finally:
        collection.delete_simulated_property_profile(standardized_field)


class CorrelatedUniformBivariateXLogY(mg2d.random_generators.RandomGeneratorAbstract):
    """Draw paired values with uniform X and uniform log10(Y).

        The interpretation of `r_x_logy` depends on `correlation_type`:

        - "gaussian" (default): `r_x_logy` is the latent Gaussian copula
        correlation, preserving the original implementation.
        - "pearson": `r_x_logy` is the target Pearson correlation between
        X and log10(Y). The latent Gaussian correlation is calibrated as
        `2 * sin(pi * r_x_logy / 6)`.

        Pearson correlation is undefined when either marginal is constant.
        The optional NumPy generator controls SciPy's random draws.
    """

    def __init__(self, u_low_x, u_high_x, u_low_logy, u_high_logy, r_x_logy, rng=None, correlation_type="gaussian"):
        super().__init__(rng)
        if not np.isfinite((u_low_x, u_high_x, u_low_logy, u_high_logy)).all():
            raise ValueError("Both sets of bounds must be finite.")
        if u_low_x > u_high_x:
            raise ValueError("X bounds must be ordered.")
        if not 0 < u_low_logy <= u_high_logy:
            raise ValueError("Y bounds must be positive and ordered.")
        if not isinstance(r_x_logy, Real):
            raise TypeError("Correlation coefficient must be a real number.")
        if not -1 <= r_x_logy <= 1:
            raise ValueError("Correlation coefficient must be between -1 and 1.")

        if correlation_type not in ("gaussian", "pearson"):
            raise ValueError(
                "correlation_type must be 'gaussian' or 'pearson'."
            )

        self.u_low_x = u_low_x
        self.u_high_x = u_high_x
        self.u_low_logy = u_low_logy
        self.u_high_logy = u_high_logy
        self.r_x_logy = r_x_logy
        self.correlation_type = correlation_type
        
    def generate(self, size=1):
        if not isinstance(size, Integral):
            raise TypeError("size must be an integer.")
        if size < 0:
            raise ValueError("size must be nonnegative.")

        if self.correlation_type == "pearson":
            latent_correlation = 2 * np.sin(np.pi * self.r_x_logy / 6)
        else:
            latent_correlation = self.r_x_logy

        covariance = [
            [1, latent_correlation],
            [latent_correlation, 1],
        ]
        z = multivariate_normal.rvs(
            mean=[0, 0], cov=covariance, size=size, random_state=self.rng
        )
        uniform = norm.cdf(z).reshape(-1, 2)
        try:
            with np.errstate(over="raise", invalid="raise"):
                x = self.u_low_x + (self.u_high_x - self.u_low_x) * uniform[:, 0]
        except FloatingPointError as exc:
            raise ValueError("The X bounds produce nonfinite samples.") from exc
        if not np.isfinite(x).all():
            raise ValueError("The X bounds produce nonfinite samples.")
        min_logy, max_logy = np.log10([self.u_low_logy, self.u_high_logy])
        logy = min_logy + (max_logy - min_logy) * uniform[:, 1]
        # Keep the inverse transform within its finite bounds at float limits.
        with np.errstate(over="ignore", under="ignore"):
            y = np.clip(10 ** logy, self.u_low_logy, self.u_high_logy)
        return np.column_stack((x, y))


class Discrete2ContinuousPDF(mg2d.random_generators.DiscreteChoice):
    """
    Convert a discrete probability distribution into a continuous-like PDF
    using linear interpolation.
    """
    def __init__(self, x, p, new_del_x:float, new_x_min:float=None, new_x_max:float=None, incr_x_init:float=0, rng=None):
        """
        Refine a discrete PDF into a continuous approximation by linear interpolation at each of new_x_array.

        Parameters
        ----------
        x : array-like
            Discrete support values (numeric only).
        p : array-like
            Probabilities associated with ``x`` (must sum to 1). If provided empty list; then uniform distribution over all x
        new_del_x : float
            Step size for the refined continuous grid.
        new_x_min : float, optional
            Minimum bound of the refined grid.
        new_x_max : float, optional
            Maximum bound of the refined grid.
        incr_x_init : float, optional
            Constant shift applied to ``x`` before interpolation.
        rng : numpy.random.Generator, optional
            Random number generator.
        refines discrete pdf to more of continuous one by linear interpolation at each of new_x_array
        
        Example
        -------
        x = [0,1,5]; p = [0, 0.2, 0.4] -> means p(0) = 0; p(1) = 0.2; p[5]=0.4
           
        if new_del_x = 0.5
        then, {0:0, 0.5:0.1, 1:0.2, 1.5:0.225, 2:0.25 .... ,5:0.4}. i.e. linear interpolation in between
        then, pdf_values readjusted such that sum is 1.
        """
        # Convert to numpy array if not already
        x = np.asarray(x, dtype=float)
        p = np.asarray(p, dtype=float) if p is not None else np.ones_like(x) / len(x)
        assert not np.isnan(p).any(), "p contains NaN values"
        
        # Ensure both x and p are 1D
        if x.ndim != 1 or p.ndim != 1:
            raise ValueError("Both x and p must be 1D lists or 1D numpy arrays.")

        # Ensure all elements in `x` are numbers only
        if not np.issubdtype(x.dtype, np.number):
            raise TypeError("All elements in x must be numeric (int or float).")

        # Apply shift to x
        x = x+incr_x_init

        if new_x_max is None:
            new_x_max = np.max(x)
        if new_x_min is None:
            new_x_min = np.min(x)

        # Ensure x_min ≤ min(x) and x_max ≥ max(x)
        if new_x_min > np.min(x):
            raise ValueError(f"x_min ({new_x_min}) must be less than or equal to the minimum value in shifted x ({x}).")
        if new_x_max < np.max(x):
            raise ValueError(f"x_max ({new_x_max}) must be greater than or equal to the maximum value in shifted x ({x}).")

        new_x_array = np.arange(new_x_min, new_x_max + new_del_x, new_del_x)
        new_p = np.interp(new_x_array, x, p)
        
        # Normalize probabilities so they sum to 1
        new_p = new_p / np.sum(new_p)
        
        super().__init__(x = new_x_array, p = new_p, rng=rng)
