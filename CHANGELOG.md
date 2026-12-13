# Changelog

## 1.0.1 (proposed)

### Bug fixes

- Preserve background and ignored cells during clipping. Apply overlapping lithological sets in their recorded priority order, including after reload.
- Restore editable HDF5 models with the simulation state needed to continue. Support read-only exports with optional interfaces, Unicode labels, and ordinary properties named `state` or `inc`. Preserve the previous file when a path-based write fails before completion.
- Fix remesh origins and vertical spacing, reverse erosion, one-layer anomaly placement, repeated anomaly refresh, coordinate input mutation, and shape overlays.
- Raise clear errors for invalid sampling and clipping parameters, nonfinite coordinates and fields, and duplicate coordinates in stochastic CMD.
- Require `numpy.random.Generator` or `None` for distribution RNGs. Reject nonfinite numeric constants and continue to accept string material labels.

### API behavior

- `get_simulated_profiles(set_name)` is callable. Pass `None` for the merged profile dictionary.
- `save_to_hdf5_numpy(..., save_lithological_domain=...)` follows the flag. Pass `True` to include lithology.
- Editable loads check stored profiles against per-set data in lithological priority order. Pass `check_merged=False` to inspect the saved arrays and labels in a legacy file with a merge-order mismatch. Legacy text-encoded `state` or `inc` profiles can require regeneration from the original inputs.
- Locked interfaces expose read-only views whose shape and dtype changes stay local to the view. Clone, remesh, and surface/soil separation give each result its own domain, roughness metadata, and RNG. Each RNG starts from the original state and advances independently.
- Surface validation accepts finite depths down to `-1e-10` in the domain's physical length units. Configurations restore the NumPy bit-generator type as well as its state.

### Scientific-output corrections

- Both ground-penetrating radar notebooks use `dc` for relative permittivity and `ec` for conductivity in mS/m. They reuse the same standardized spatial field for both properties and seed the bivariate material draws.
- The bivariate helper calibrates the latent Gaussian correlation for the requested Pearson correlation of relative permittivity and log10 conductivity when both marginals vary. The prescribed marginal ranges are retained. Corrected example outputs differ from v1.0.0 outputs. Exact reproduction of submitted manuscript Figure 11 remains unverified.

### Documentation and packaging

- Update installation and citation metadata, distinguish maintainer and authors, and document the model ID expected by the loader notebook.
- Create example output directories on first use and include example source and input files, API documentation, and citation metadata in the source distribution.
- Fix the shear-strength helper's logarithmic plotting branch and the complex-geology CSV helper. Load the optional `fbm` package only when the fractional Brownian interface generator is called.
