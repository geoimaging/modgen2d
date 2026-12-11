# This file is part of ModGen2D, a Python package for 2D subsurface model generation.
# Copyright (C) 2025 Joseph P. Vantassel (joseph.p.vantassel@gmail.com)
# SPDX-License-Identifier: GPL-3.0-only

"""Metadata for modgen2d."""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("modgen2d")
except PackageNotFoundError:
    __version__ = "unknown"
