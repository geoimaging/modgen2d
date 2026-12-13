# ModGen2D

ModGen2D generates two-dimensional subsurface models for geotechnical and
geophysical applications. It supports rough interfaces, layered lithological
domains, embedded utilities, and spatially correlated material properties.

## Installation

ModGen2D requires Python 3.11 or later. Install the published package from PyPI.

```bash
python -m pip install modgen2d
```

To install from the GitHub repository, clone it and run pip from the repository root.

```bash
git clone https://github.com/geoimaging/modgen2d.git
cd modgen2d
python -m pip install .
```

## Quick start

Generate a rough surface and two subsurface interfaces on a small grid. The
seed makes the uniform roughness reproducible.

```python
import numpy as np

from modgen2d import DiscretizedDomain2D
from modgen2d.interface import DiscretizedInterfaces2D
from modgen2d.interface.depth_updaters import EquidistantDepthUpdater
from modgen2d.interface.rough_interface_generator import UniformInterfaceGen

domain = DiscretizedDomain2D(span_x=5, span_z=4, dx=1, dz=1)
interfaces = DiscretizedInterfaces2D(
    domain, n_soil_layers=3, generate_surface=True, rng=np.random.default_rng(2)
)
generator = UniformInterfaceGen(
    max_dz_per_unit_length=0.2,
    generate_surface=True,
    roughness_multipliers=[1, 1, 1],
)
interfaces.apply(generator).apply(EquidistantDepthUpdater())
print(interfaces.interfaces_matrix.shape)  # (7, 3)
```

For class and method details, see the [API reference and documentation](https://modgen2d.readthedocs.io/en/latest/).

## Example notebooks

Install JupyterLab in the same Python environment with `python -m pip install jupyterlab`.
Use the notebook and its companion helper and data files from the same
source checkout. For reproducible results, use the checkout matching your
installed ModGen2D version. Open the notebook from its example directory in
JupyterLab. The writer notebooks create `generated_h5_files/` there as needed.

1. **Undrained shear strength.** Generate individual and batch geotechnical
   models and export them to HDF5. Run the batch notebook before opening
   `load_models.ipynb`, which uses batch model 1.
   [Example 1 notebooks](https://github.com/geoimaging/modgen2d/tree/main/examples/example1_undrained_shear_strength)
2. **Ground-penetrating radar.** Generate electromagnetic models with
   relative permittivity (`dc`) and electrical conductivity (`ec`, mS/m).
   The detailed and batch notebooks use correlated material means and a
   shared standardized spatial field. The source distribution's
   `CHANGELOG.md` describes the corrections to the v1.0.0 notebooks.
   [Example 2 notebooks](https://github.com/geoimaging/modgen2d/tree/main/examples/example2_electromagnetic_model_GPR)
3. **Large-scale geology.** Generate a larger geologic section with spatially
   correlated shear-wave velocity. For the helper's optional fractional
   Brownian interface generator, install `fbm` with `python -m pip install fbm`.
   [Example 3 notebook](https://github.com/geoimaging/modgen2d/tree/main/examples/example3_large_geology)

## Citation

If you use ModGen2D in research or consulting, please cite the companion manuscript.

**Software DOI (all versions):**
<https://doi.org/10.5281/zenodo.25102033>

**Archived v1.0.0 release:**
<https://doi.org/10.5281/zenodo.25102034>

> Bhochhibhoya, S. and Vantassel, J. P. (2026). “Advancing Subsurface Simulation
> with ModGen2D: An Open-Source Python Package for the Stochastic Generation of
> Complex Geologic Models.” Manuscript under review at GeoRisk.

## License

ModGen2D is distributed under GPL-3.0-only. [License text](https://github.com/geoimaging/modgen2d/blob/main/LICENSE.txt)
