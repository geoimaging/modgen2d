# This file is part of ModGen2D, a Python package for 2D subsurface model generation.
# Copyright (C) 2025 Joseph P. Vantassel (joseph.p.vantassel@gmail.com)
# SPDX-License-Identifier: GPL-3.0-only

"""
Public API for the 'modgen2d.interface' generated model subpackage.
"""

# PUBLIC API — this is the only file users ever see

from . import rough_interface_generator, interface_smoother, depth_updaters
from ._read_only import DiscretizedInterfaces2DReadOnly
from ._main import DiscretizedInterfaces2D
from ._from_dict import DiscretizedInterfaces2DFromDict
from .global_soil_interface_config import GlobalSoilInterfaceConfig

__all__ = [
    "rough_interface_generator", "interface_smoother", "depth_updaters",
    "DiscretizedInterfaces2D", "DiscretizedInterfaces2DReadOnly", "DiscretizedInterfaces2DFromDict", 
    "GlobalSoilInterfaceConfig",
]