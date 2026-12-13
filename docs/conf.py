project = 'modgen2d'
author = 'Sanish Bhochhibhoya and Joseph P. Vantassel'
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "h5py": ("https://docs.h5py.org/en/stable/", None),
}

add_module_names = False

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_preprocess_types = True
napoleon_type_aliases = {
    "array-like": ":py:data:`numpy.typing.ArrayLike`",
    "array_like": ":py:data:`numpy.typing.ArrayLike`",
    "Boolean": "bool",
    "boolean": "bool",
    "Colormap": "matplotlib.colors.Colormap",
    "np.ndarray": "numpy.ndarray",
    "sequence": "collections.abc.Sequence",
    "AbstractDepthUpdater": "~modgen2d.interface.depth_updaters.AbstractDepthUpdater",
    "AbstractRoughInterfaceGenerator": "~modgen2d.interface.rough_interface_generator.AbstractRoughInterfaceGenerator",
    "AbstractSmoother": "~modgen2d.interface.interface_smoother.AbstractSmoother",
    "DiscretizedDomain2D": "~modgen2d.discretized_domain2d.DiscretizedDomain2D",
    "DiscretizedInterfaces2D": "~modgen2d.interface._main.DiscretizedInterfaces2D",
    "DiscretizedInterfaces2DReadOnly": "~modgen2d.interface._read_only.DiscretizedInterfaces2DReadOnly",
    "FeaturesConfig": "~modgen2d.features_config.FeaturesConfig",
    "GeneratedModel2D": "~modgen2d.generated_model2d.a_each.GeneratedModel2D",
    "GeneratedProfileCollection2D": "~modgen2d.generated_model2d.b_collection_main.GeneratedProfileCollection2D",
    "GeneratedProfileCollection2DReadOnly": "~modgen2d.generated_model2d.b_collection_main.GeneratedProfileCollection2DReadOnly",
    "LengthConfig": "~modgen2d.length_config.LengthConfig",
    "LithologicalDomain2D": "~modgen2d.lithological_domain2d.a_from_interface.LithologicalDomain2D",
    "LithologicalDomain2DCollection": "~modgen2d.lithological_domain2d.b_collection.LithologicalDomain2DCollection",
    "LithologicalDomain2DFromObstruction2D": "~modgen2d.lithological_domain2d.a_from_obs2d.LithologicalDomain2DFromObstruction2D",
    "LithologicalDomain2DReadOnly": "~modgen2d.lithological_domain2d.a_base.LithologicalDomain2DReadOnly",
    "MainPropertiesConfig": "~modgen2d.main_properties.MainPropertiesConfig",
    "MainProperty": "~modgen2d.main_property_each.MainProperty",
    "Obstruction2D": "~modgen2d.obstruction2d.Obstruction2D",
    "PropertyDistribution": "~modgen2d.property_distribution.PropertyDistribution",
    "RandomGeneratorAbstract": "~modgen2d.random_generators.RandomGeneratorAbstract",
    "SpatialSimulator2DAbstract": "~modgen2d.spatial_simulator2d.a_abstract.SpatialSimulator2DAbstract",
    "_Obstruction2DShapeFunctions": "~modgen2d.obstruction2d._Obstruction2DShapeFunctions",
}

autodoc_member_order = "bysource"
autodoc_preserve_defaults = True
autodoc_typehints = "description"
autodoc_class_signature = "mixed"

html_theme = "sphinx_rtd_theme"
