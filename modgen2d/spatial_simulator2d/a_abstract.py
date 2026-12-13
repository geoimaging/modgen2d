"""Abstract spatial simulation utilities for 2D lithological domains."""

import numpy as np
from abc import ABC, abstractmethod
from ..lithological_domain2d import LithologicalDomain2D
from .. import general_functions as f
import warnings
import pandas as pd

class SpatialSimulator2DAbstract(ABC):
    """
    Initialize a spatial simulator.

    Parameters
    ----------
    params : dict
        Simulator-specific parameters. Every value must be a finite float or a boolean.
        An empty dictionary is allowed.
    simulated_val_for_ignored_lit_property : int, default=-99999
        Constant value assigned to ignored lithological IDs.
    rng : numpy.random.Generator, optional
        Random number generator.
    verbose : bool, default False
        Flag if print current stage of spatial simulation and if warn stdev_inconsistencies.
    """
    def __init__(self, params, simulated_val_for_ignored_lit_property=-99999, rng=None, verbose=False):
        """
        Initialize a spatial simulator.
        """
        # Validate params is a dict
        if not isinstance(params, dict):
            raise TypeError("params must be a dictionary.")
             
        invalid_keys = [
            key
            for key, value in params.items()
            if not isinstance(value, (bool, int, float, np.number))
            or not np.isfinite(value)
        ]
        
        if invalid_keys:
            raise TypeError(
                "All values in params must be finite numeric values or booleans. "
                f"Invalid parameters: {invalid_keys}."
            )

        self.params = {
            key: value if isinstance(value, (bool, np.bool_)) else float(value)
            for key, value in params.items()
        }

        if rng is None:
            rng = np.random.default_rng()
        elif not isinstance(rng, np.random.Generator):
            raise TypeError(
                "rng must be a numpy.random.Generator or None."
            )

        self.simulated_val_for_ignored_lit_property = int(simulated_val_for_ignored_lit_property) #integer check in generated profiles 
        self.rng = rng
        self.allow_simulation = True #False when issue with loading.
        self.verbose = verbose

    @abstractmethod
    def simulate(self, points, mean=0, sigma=1):
        """
        Simulate field values at given points.

        Parameters
        ----------
        points : array-like
            Coordinates with shape ``(n, 2)`` in ``(x, z)`` order.

        mean : float or sequence of float, default 0
            Constant mean ``a_m`` or the two values ``[a_m, b_m]`` for
            ``a_m + b_m * z``.

        sigma : float or None
            Standard deviation of the noise across the field. The covariance
            decomposition and GSTools simulators require a finite, nonnegative
            scalar. ``ConstantSimulator`` accepts ``None`` and uses only the mean.

        Returns
        -------
        numpy.ndarray
            Simulated field values with shape ``(n,)``.
        """
        pass

    def _invalid_simulation_message(self):
        return (
            "The saved simulator could not be fully restored and/or is not "
            "currently allowed to simulate because `allow_simulation` is False. "
            "Replace it using "
            "`.change_spatial_simulator_type(new_simulator)`. "
            f"Previously saved simulator type: "
            f"{self.__class__.__name__}; "
            f"parameters: {self.params}."
        )

    def simulate_zvals_lit_profile_from_lithological_domain(self, lithologicalDomain_class:LithologicalDomain2D, gwt_depth=None, 
                                                        generate_non_spatial_profile=False, 
                                                        ignore_lithological_ids=['X'],
                                                        ):
        """
        Simulate standardized spatial fluctuations for a lithological domain.

        Parameters
        ----------
        lithologicalDomain_class : LithologicalDomain2D
            Lithological domain definition.
        gwt_depth : float, optional
            Groundwater table depth.
        generate_non_spatial_profile : bool, default=False
            If True, generates zero-variance (non-spatial) fluctuations.
        ignore_lithological_ids : list of str, optional
            Lithological IDs to ignore. Defaults to ``["X"]``.

        Returns
        -------
        numpy.ndarray
            2D array of standardized simulated values.
        """
        if not self.allow_simulation:
            raise RuntimeError(self._invalid_simulation_message())
        
        #if porcessed_property_dict is None: Then simulated profiles with mean 0 and standard dev 1.

        layer_mat = lithologicalDomain_class.lithological_matrix
        xcoord = lithologicalDomain_class.domain.x_centers
        zcoord = lithologicalDomain_class.domain.z_centers
        simulated_val_for_ignored_lit_property = self.simulated_val_for_ignored_lit_property
        _ , gwt_z = np.meshgrid(xcoord, zcoord, indexing='ij')
        
        if gwt_depth is None:
            gwt_z = np.zeros_like(layer_mat, dtype=bool)
        else:
            if lithologicalDomain_class.gwt_depth is not None and gwt_depth!=lithologicalDomain_class.gwt_depth:
                raise ValueError(f"Gwt depth provided {gwt_depth} does not match with gwt_depth from lithological domain {lithologicalDomain_class.gwt_depth}.")

            gwt_z = gwt_z >= gwt_depth  # Use y or z based on your case
            
        if gwt_z.shape != layer_mat.shape:
            raise TypeError(f"The shapes does not match: {gwt_z.shape} != {layer_mat.shape}. Check x_ranges, z_ranges, layer_mat of lithological_domain2d_instance.")         
        
        # Convert matrix value into a standarized format
        vectorized_format = np.vectorize(f.format_value)
        layer_mat = vectorized_format(layer_mat)
        unique_layers = np.unique(layer_mat)
        
        simulated_pd = pd.DataFrame()
        
        for layer_id in unique_layers:
            x_idx, z_idx = np.where(layer_mat == layer_id)
            if z_idx.size == 0:
                continue
                # skip the remaining step if no matches.
            
            if layer_id in ignore_lithological_ids:
                a_m, b_m, sigma = simulated_val_for_ignored_lit_property, 0, 0
            else:
                if generate_non_spatial_profile:
                    if self.verbose: 
                        print("Z-vals: Non-spatial-zero-sigma")
                    a_m, b_m, sigma = 0, 0, 0
                else:    
                    if self.verbose: 
                        print("Z-vals: spatial-with-sigma")
                    a_m, b_m, sigma = 0, 0, 1
                
            if self.verbose: 
                print(f"Simulating z-vals for Layer ID: {layer_id}")
            
            coordinates = [[x,z] for z,x in zip(zcoord[z_idx], xcoord[x_idx])]
            simulated_pd_each = pd.DataFrame(coordinates, columns=['x', 'z'])
            simulated_pd_each['simulated_val'] = self.simulate(points=coordinates, mean=[a_m, b_m], sigma=sigma)
            simulated_pd=pd.concat([simulated_pd,simulated_pd_each], ignore_index=True)

        simulated_2d = simulated_pd.pivot(index='x', columns='z', values='simulated_val')
        simulated_2d = simulated_2d.to_numpy()
        # print(simulated_2d.to_numpy().shape)
        
        if simulated_2d.shape != layer_mat.shape:
            raise ValueError(
                f"ERROR: Pivoted matrix shape mismatch. Check if all coordinates are covered."
                f"Expected {layer_mat.shape}, got {simulated_2d.shape}"
            )
        if not np.isfinite(simulated_2d).all():
            raise ValueError("Standardized simulation produced nonfinite values.")
        if np.any((simulated_2d == simulated_val_for_ignored_lit_property)
                  & ~np.isin(layer_mat, ignore_lithological_ids)):
            raise ValueError("A standardized value equals the ignored lithology sentinel.")
        return simulated_2d
   
    def simulate_profile_from_zvals_lit_profile(self, simulated_zvals_lit_profile:np.ndarray, lithologicalDomain_class:LithologicalDomain2D,
                                                  processed_property_dict:dict, gwt_depth=None,
                                                  ignore_lithological_ids=['X']):
        """
        Generate a spatial property field from standardized fluctuations.

        Parameters
        ----------
        simulated_zvals_lit_profile : numpy.ndarray
            Standardized spatial fluctuations.
        lithologicalDomain_class : LithologicalDomain2D
            Lithological domain definition.
        processed_property_dict : dict
            Dictionary mapping layer IDs to their mean and stddev (wet/dry or both) properties.
        gwt_depth : float, optional
            Groundwater table depth (used for wet/dry classification).
        ignore_lithological_ids : list of str, optional
            Lithological IDs to ignore. Defaults to ``["X"]``.

        Returns
        -------
        numpy.ndarray
            A 2D array representing the simulated spatially correlated random field.
        """
        if not self.allow_simulation:
            raise RuntimeError(self._invalid_simulation_message())
        #if porcessed_property_dict is None: Then simulated profiles with mean 0 and standard dev 1.

        layer_mat = lithologicalDomain_class.lithological_matrix
        xcoord = lithologicalDomain_class.domain.x_centers
        zcoord = lithologicalDomain_class.domain.z_centers
        simulated_val_for_ignored_lit_property=self.simulated_val_for_ignored_lit_property
        
        _, z_coord_mat = np.meshgrid(xcoord, zcoord, indexing='ij')
        
        if gwt_depth is None:
            gwt_z = np.zeros_like(z_coord_mat, dtype=bool)
        else:
            if lithologicalDomain_class.gwt_depth is not None and gwt_depth!=lithologicalDomain_class.gwt_depth:
                raise ValueError(f"Gwt depth provided {gwt_depth} does not match with gwt_depth from lithological domain {lithologicalDomain_class.gwt_depth}.")

            gwt_z = z_coord_mat >= gwt_depth  # Use y or z based on your case
            
        if gwt_z.shape != layer_mat.shape:
            raise TypeError("The shapes does not match. Check x_ranges, z_ranges, layer_mat of lithological_domain2d_instance.")      
        
        if gwt_z.shape != simulated_zvals_lit_profile.shape:
            raise TypeError("The shapes does not match. Provided simulated_zvals matrix does not match with provided lithological_domain2d_instance.")      
        if not np.isfinite(simulated_zvals_lit_profile).all():
            raise ValueError("The standardized profile contains nonfinite values.")
        
        # Convert matrix value into a standarized format
        vectorized_format = np.vectorize(f.format_value)
        layer_mat = vectorized_format(layer_mat)
        unique_layers = np.unique(layer_mat)
        # print(unique_layers)
        
        mean_matrix = np.full_like(layer_mat, np.nan, dtype=float)
        mean_slope_with_depth_matrix = np.full_like(layer_mat, np.nan, dtype = float)
        stdev_matrix = np.full_like(layer_mat, np.nan, dtype = float)
        
        # Validate processed_property_dict
        processed_property_dict = f.validate_processed_property_dict(processed_property_dict)
        unique_layers = set(unique_layers)
        ignore_ids = set(ignore_lithological_ids)

        # Layers requiring data
        required_ids = unique_layers - ignore_ids

        # 1. Check missing required keys
        missing = required_ids - set(processed_property_dict)
        if missing:
            raise ValueError(f"Missing keys in processed_property_dict: {missing}")

        # 2. Check forbidden keys present
        forbidden = set(processed_property_dict) & ignore_ids
        if forbidden:
            raise KeyError(f"Forbidden (To ignore) lithological IDs present in processed_property_dict: {forbidden}")

        # # 3. Warn for extra keys #Hidden as there will always be extra in case of lithological by lithological generations.
        # extra = set(processed_property_dict) - unique_layers
        # if extra:
        #     warnings.warn(f"Extra keys in processed_property_dict ignored: {extra}")

        for layer_id in unique_layers:
            if layer_id in ignore_lithological_ids:
                
                mask = (layer_mat == layer_id)
                mean_matrix[mask]    = simulated_val_for_ignored_lit_property
                mean_slope_with_depth_matrix[mask] = 0
                stdev_matrix[mask]   = 0

                # --- Check simulated values---
                wrong_mask = simulated_zvals_lit_profile[mask] != simulated_val_for_ignored_lit_property

                if np.any(wrong_mask):
                    total = mask.sum()
                    wrong = wrong_mask.sum()
                    pct   = (wrong / total) * 100

                    raise ValueError(
                        f"Issue with provided simulated_zvals_lit_profile, for ignored lithological ID {layer_id},"
                        f" {pct:.2f}% do not match the required constant: {simulated_val_for_ignored_lit_property}."
                        f" Make sure same constant and ignored lit ID list were used during simulating z_vals."
                    )
                
            else:
                if 'both' in processed_property_dict[layer_id].keys():
                    both = processed_property_dict[layer_id]['both']
                    a_m = both['mean']  
                    b_m = both['mean_slope_with_depth']
                    sigma = both['stdev_or_cov']
                    if both['stdev_type'] == 'cov':
                        sigma*=a_m
                    
                    mask = (layer_mat == layer_id)
                    mean_matrix[mask] = a_m
                    mean_slope_with_depth_matrix[mask] = b_m
                    stdev_matrix[mask] = sigma
                    
                    if self.verbose:                 
                        sim_values = simulated_zvals_lit_profile[mask]
                        if sigma == 0 and np.any(sim_values != 0):
                            warnings.warn(
                                f"Layer {layer_id}: sigma=0 but {np.sum(sim_values != 0)} z-values are non-zero."
                            )
                        elif sigma != 0 and np.all(sim_values == 0):
                            warnings.warn(
                                f"Layer {layer_id}: sigma={sigma} (i.e. non-zero) but all simulated z-values are zero."
                            )                    
                else:
                    wet = processed_property_dict[layer_id]['wet']
                    dry = processed_property_dict[layer_id]['dry']
                    
                    # Convert cov → stdev if needed
                    a_wet,  b_wet  = wet['mean'],  wet['mean_slope_with_depth']
                    a_dry,  b_dry  = dry['mean'],  dry['mean_slope_with_depth']

                    s_wet  = wet['stdev_or_cov'] *  (a_wet if  wet['stdev_type'] == 'cov' else 1)
                    s_dry  = dry['stdev_or_cov'] *  (a_dry if  dry['stdev_type'] == 'cov' else 1)

                    mask = (layer_mat == layer_id)

                    # Wet / dry masks
                    mask_wet = mask & gwt_z
                    mask_dry = mask & ~gwt_z

                    # Assign mean, mean_slope_with_depth, and stdev
                    mean_matrix[mask_wet]    = a_wet
                    mean_matrix[mask_dry]    = a_dry

                    mean_slope_with_depth_matrix[mask_wet] = b_wet
                    mean_slope_with_depth_matrix[mask_dry] = b_dry

                    stdev_matrix[mask_wet]   = s_wet
                    stdev_matrix[mask_dry]   = s_dry

                    if self.verbose:
                        # Check wet portion
                        sim_values_wet = simulated_zvals_lit_profile[mask_wet]
                        if s_wet == 0 and np.any(sim_values_wet != 0):
                            warnings.warn(
                                f"Layer {layer_id} (wet): sigma=0 but {np.sum(sim_values_wet != 0)} values are non-zero."
                            )
                        elif s_wet != 0 and sim_values_wet.size and np.all(sim_values_wet == 0):
                            warnings.warn(
                                f"Layer {layer_id} (wet): sigma={s_wet} but all simulated values are zero."
                            )

                        # Check dry portion
                        sim_values_dry = simulated_zvals_lit_profile[mask_dry]
                        if s_dry == 0 and np.any(sim_values_dry != 0):
                            warnings.warn(
                                f"Layer {layer_id} (dry): sigma=0 but {np.sum(sim_values_dry != 0)} values are non-zero."
                            )
                        elif s_dry != 0 and sim_values_dry.size and np.all(sim_values_dry == 0):
                            warnings.warn(
                                f"Layer {layer_id} (dry): sigma={s_dry} but all simulated values are zero."
                            )

        if not all(np.isfinite(matrix).all() for matrix in (
            mean_matrix, mean_slope_with_depth_matrix, stdev_matrix
        )):
            raise ValueError("Property means, depth trends and standard deviations contain nonfinite values.")
        if np.any(stdev_matrix < 0):
            raise ValueError("Calculated property standard deviations must be nonnegative.")
        mean_field = self._mean_field(mean_matrix, mean_slope_with_depth_matrix, z_coord_mat)
        simulated_2d = self._add_fluctuations(mean_field, stdev_matrix, simulated_zvals_lit_profile)
        if np.any((simulated_2d == simulated_val_for_ignored_lit_property)
                  & ~np.isin(layer_mat, ignore_lithological_ids)):
            raise ValueError("A generated property value equals the ignored lithology sentinel.")
        return simulated_2d

    def simulate_profile_from_lithological_domain(self, lithologicalDomain_class:LithologicalDomain2D,  
                                                  processed_property_dict=None, gwt_depth=None,
                                                  ignore_lithological_ids=['X']):
        """
        Simulate a full spatial property field from a lithological domain.

        Parameters
        ----------
        lithologicalDomain_class : LithologicalDomain2D
            Lithological domain definition.
        processed_property_dict : dict, optional
            Dictionary mapping layer IDs to their mean and stddev (wet/dry or both) properties.
        gwt_depth : float, optional
            Groundwater table depth (used for wet/dry classification).
        ignore_lithological_ids : list of str, optional
            Lithological IDs to ignore. Defaults to ``["X"]``.

        Returns
        -------
        numpy.ndarray
            A 2D array representing the simulated spatially correlated random field.
        """
        if not self.allow_simulation:
            raise RuntimeError(self._invalid_simulation_message())
        simulated_zvals_lit_profile = self.simulate_zvals_lit_profile_from_lithological_domain(
            lithologicalDomain_class=lithologicalDomain_class, gwt_depth=gwt_depth,
            generate_non_spatial_profile=False, ignore_lithological_ids=ignore_lithological_ids)
        
        simulated_profile = self.simulate_profile_from_zvals_lit_profile(
            simulated_zvals_lit_profile, lithologicalDomain_class=lithologicalDomain_class,
            processed_property_dict=processed_property_dict, gwt_depth=gwt_depth,
            ignore_lithological_ids = ignore_lithological_ids)
        
        return simulated_profile
    
    @staticmethod
    def get_means_am_bm(mean):
        """
        Extract linear mean parameters.

        Parameters
        ----------
        mean : float or sequence of float
            Scalar mean or the two values ``[a_m, b_m]``.

        Returns
        -------
        tuple of float
            ``(a_m, b_m)``
        """
        if np.isscalar(mean):
            # Use constant mean
            a_m = mean
            b_m = 0
        else:
            # Expect list/tuple/array of length 2 → [a_m, b_m] for mean = a_m + b_m * z
            mean = np.asarray(mean)
            if mean.shape != (2,):
                raise ValueError("mean must be a scalar or a sequence of length 2")
            a_m = mean[0]
            b_m = mean[1]
        if any(not isinstance(value, (int, float, np.integer, np.floating))
               for value in (a_m, b_m)):
            raise TypeError("mean and its slope must be real numbers.")
        try:
            finite = np.isfinite(a_m) and np.isfinite(b_m)
        except TypeError as exc:
            raise ValueError("mean and its slope must be in the supported numeric range.") from exc
        if not finite:
            raise ValueError("mean and its slope must be finite.")
        return a_m, b_m
    
    @staticmethod
    def check_points(points):
        """
        Validate and normalize input coordinates.

        Parameters
        ----------
        points : array-like
            Coordinate array with shape ``(n, 2)``.

        Returns
        -------
        numpy.ndarray
            Validated coordinate array.
        """
        # Convert to array
        pts = np.asarray(points)

        # Must be an array of shape (N, 2)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("points must be an (N, 2) numeric array.")

        # Must be numeric
        if not (np.issubdtype(pts.dtype, np.integer) or np.issubdtype(pts.dtype, np.floating)):
            raise TypeError("points array must contain only numeric values (int or float).")
        if not np.isfinite(pts).all():
            raise ValueError("points must contain only finite coordinates.")

        return pts

    @staticmethod
    def _check_sigma(sigma):
        if isinstance(sigma, (bool, np.bool_)) or not isinstance(
            sigma, (int, float, np.integer, np.floating)
        ):
            raise TypeError("sigma must be a real numeric scalar.")
        try:
            sigma = float(sigma)
        except OverflowError as exc:
            raise ValueError("sigma must be finite and nonnegative.") from exc
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("sigma must be finite and nonnegative.")
        return sigma

    @staticmethod
    def _mean_field(mean, slope, depth):
        try:
            with np.errstate(over="raise", invalid="raise"):
                product = np.multiply(slope, depth)
                field = np.add(mean, product)
        except OverflowError as exc:
            raise ValueError("The depth-dependent mean field exceeds the integer range.") from exc
        except FloatingPointError as exc:
            raise ValueError("The depth-dependent mean field contains nonfinite values.") from exc
        if np.issubdtype(product.dtype, np.integer) and field.size:
            # Python integers make the comparison exact even when NumPy wraps.
            exact_product = np.asarray(slope).astype(object) * np.asarray(depth).astype(object)
            if np.issubdtype(field.dtype, np.integer):
                exact_field = np.asarray(mean).astype(object) + exact_product
                overflowed = not np.array_equal(field.astype(object), exact_field)
            else:
                # Promotion to a floating field can hide an already-wrapped product.
                overflowed = not np.array_equal(product.astype(object), exact_product)
            if overflowed:
                raise ValueError("The depth-dependent mean field exceeds the integer range.")
        if not np.isfinite(field).all():
            raise ValueError("The depth-dependent mean field contains nonfinite values.")
        return field

    @staticmethod
    def _add_fluctuations(mean, sigma, standardized):
        try:
            with np.errstate(over="raise", invalid="raise"):
                field = mean + sigma * standardized
        except FloatingPointError as exc:
            raise ValueError("The simulated property field contains nonfinite values.") from exc
        if not np.isfinite(field).all():
            raise ValueError("The simulated property field contains nonfinite values.")
        return field
    
    @property
    def get_config(self):
        """
        Export simulator configuration.

        Returns
        -------
        dict
            Serializable simulator configuration.
        """
        return {
            'params': self.params,
            'simulated_val_for_ignored_lit_property': self.simulated_val_for_ignored_lit_property,
            'rng_state': self.rng.bit_generator.state,
            'allow_simulation': self.allow_simulation,
            'verbose': self.verbose,
            'simulator_type_name':self.__class__.__name__
        }
        
    @classmethod
    def from_config(cls, config_dict):
        """
        Reconstruct a simulator from a configuration dictionary.

        Parameters
        ----------
        config_dict : dict
            Simulator configuration.

        Returns
        -------
        SpatialSimulator2DAbstract
            Reconstructed simulator instance.
        """
        if not isinstance(config_dict, dict):
            raise TypeError("Expected a dictionary.")
        try:
            # Support both the current nested format and the previous flat format.
              
            params = config_dict['params']
            simulated_val_for_ignored_lit_property = config_dict['simulated_val_for_ignored_lit_property']
            rng = f.restore_rng(config_dict['rng_state'])

            allow_simulation = config_dict['allow_simulation']
            verbose = config_dict['verbose']

            obj = cls.__new__(cls) #Note cannot be used with ABC but works with any subclasses.
            obj.params = params
            obj.simulated_val_for_ignored_lit_property = simulated_val_for_ignored_lit_property
            obj.rng = rng
            obj.allow_simulation = allow_simulation
            obj.verbose = verbose

            return obj
        
        except (KeyError, TypeError) as e:
            raise ValueError(f"Invalid config dictionary: {e}")
        
