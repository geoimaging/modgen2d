# This file is part of ModGen2D, a Python package for 2D subsurface model generation.
# Copyright (C) 2025 Sanish Bhochhibhoya and Joseph P. Vantassel (joseph.p.vantassel@gmail.com)
# SPDX-License-Identifier: GPL-3.0-only

import warnings

import h5py
import numpy as np
import modgen2d.interface.global_soil_interface_config as global_soil_interface_config
from modgen2d.generated_model2d import GeneratedProfileCollection2D, GeneratedProfileCollection2DReadOnly
from modgen2d.metadata import __version__

def _decode_legacy_rng_value(dataset, text):
    """Recover v1.0.0 RNG integers stored as text under rng_state/state."""
    state = dataset.parent
    rng_state = state.parent
    if (
        dataset.name.rsplit('/', 1)[-1] not in ('state', 'inc')
        or state.name.rsplit('/', 1)[-1] != 'state'
        or rng_state.name.rsplit('/', 1)[-1] != 'rng_state'
        or 'bit_generator' not in rng_state
    ):
        return text
    generator = rng_state['bit_generator'].asstr()[()]
    if generator in ('PCG64', 'PCG64DXSM'):
        return int(text)
    if generator == 'SFC64' and text.startswith('[') and text.endswith(']'):
        values = [int(word) for word in text[1:-1].split()]
        if len(values) == 4 and all(0 <= value < 2**64 for value in values):
            return values
    return text

def load_dict_from_hdf5(group):
    """
    Recursively loads the contents of an HDF5 group into a Python dictionary.

    Parameters
    ----------
    group : h5py.Group
        HDF5 group object to load.

    Returns
    -------
    dict
        Nested dictionary containing the data from the HDF5 group. 
        Supports integers, floats, strings, arrays, and nested groups.
    """
    loaded_dict = {}
    for key in group:
        item = group[key]
        if isinstance(item, h5py.Group):
            loaded_dict[key] = load_dict_from_hdf5(item)
        elif isinstance(item, h5py.Dataset):
            if h5py.check_string_dtype(item.dtype) is not None:
                data = item.asstr(encoding='utf-8')[()]
                if isinstance(data, str):
                    encoding = item.attrs.get('modgen2d_encoding')
                    if encoding == 'python_integer':
                        data = int(data)
                    elif encoding == 'none' or (encoding is None and data == '__None__'):
                        data = None
                    elif encoding is None:
                        data = _decode_legacy_rng_value(item, data)
                else:
                    data = data.astype(str)
            else:
                data = item[()]

            if isinstance(data, np.ndarray) and data.ndim == 1:
                data = data.tolist()
            elif isinstance(data, np.generic):
                data = data.item()
            loaded_dict[key] = data
    return loaded_dict

def read_hdf5_file(to_file, read_only=False, check_merged=None):
    """
    Reads a saved HDF5 file containing a modgen2d model collection and reconstructs
    the corresponding Python objects.

    Parameters
    ----------
    to_file : str
        Path to the HDF5 file to read.
    read_only : bool, default False
        Whether to load the model collection in read-only mode. Raises an error if the file
        was saved with read-only but read_only=False is requested.
    check_merged : bool or None, optional
        Validate the saved merged profiles against the individual sets in
        lithological priority order. If None, validate editable loads by default.
        Pass False to inspect files with historical merge-order differences.

    Returns
    -------
    GeneratedProfileCollection2D or GeneratedProfileCollection2DReadOnly
        Loaded model collection instance corresponding to the saved HDF5 data.

    Raises
    ------
    ValueError
        If a read-only file is opened with read_only=False, or if merge validation
        detects an inconsistent saved merge.
    """
    if check_merged is None:
        check_merged = not read_only
    with h5py.File(to_file, 'r') as hf:
        if 'save_read_only' not in hf:
            raise ValueError("This HDF5 file has no restorable ModGen2D model configuration. "
                             "Open array-only exports directly with h5py.")
        full_config = load_dict_from_hdf5(hf)
    
    read_only_flag = full_config['save_read_only']
    version = full_config['modgen2d_version']
    
    if read_only_flag and not read_only:
        raise ValueError("The hdf5 file was saved with read_only purpose, but attempted to open with non-read only purpose (i.e., read_only=False).")
    
    if version != __version__:
        warnings.warn(
            f"The modgen2d version mismatch. Saved at version {version}, "
            f"but attempting loading at version {__version__}.",
            stacklevel=2,
        )

    interface_config = full_config.get('global_interface_config')
    if interface_config is None and not read_only:
        raise ValueError("Editable loading requires a saved soil interface configuration.")
    if read_only:
        collection = GeneratedProfileCollection2DReadOnly.from_config(
            full_config['gen_model_2d_collection'], read_only=True, check_merged=check_merged,
        )
    else:
        collection = GeneratedProfileCollection2D.from_config(
            full_config['gen_model_2d_collection'], check_merged=check_merged,
        )
    if interface_config is not None:
        global_soil_interface_config.GlobalSoilInterfaceConfig.set_soil_interface_from_config(interface_config)
    return collection
