# This file is part of ModGen2D, a Python package for 2D subsurface model generation.
# Copyright (C) 2025 Joseph P. Vantassel (joseph.p.vantassel@gmail.com)
# SPDX-License-Identifier: GPL-3.0-only

"""
Public API for the 'modgen2d' generated model subpackage.

This module defines the user-facing interface for accessing generated
2D subsurface models and collections. Only the classes imported and
exported here are considered part of the stable public API.

Classes
-------
GeneratedModel2D
    Represents a single generated 2D subsurface model.
GeneratedProfileCollection2DReadOnly
    Read-only collection of generated 2D profiles.
GeneratedProfileCollection2D
    Mutable collection of generated 2D profiles.
GeneratedModel2DMerged
    Merged representation of multiple generated 2D models.
"""

# PUBLIC API — this is the only file users ever see

from .a_each import GeneratedModel2D
from .a_merged import GeneratedModel2DMerged
from .b_collection_main import GeneratedProfileCollection2DReadOnly, GeneratedProfileCollection2D

__all__ = [
    "GeneratedModel2D",
    "GeneratedProfileCollection2DReadOnly",
    "GeneratedProfileCollection2D",
    "GeneratedModel2DMerged",
]