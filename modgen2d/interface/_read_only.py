"""
Discretized 2D geological interfaces.

Defines utilities for generating, processing, remeshing,
and visualizing soil and surface interfaces over a
discretized 2D domain.
"""

from copy import deepcopy
import warnings

import numpy as np
from modgen2d.discretized_domain2d import DiscretizedDomain2D
import modgen2d.general_functions as f
import matplotlib.pyplot as plt

class DiscretizedInterfaces2DReadOnly:
    """
    ReadOnly class for Discretized 2D soil and surface interfaces. (all but apply.)

    Interfaces are defined on a discretized 2D domain and may represent soil–soil or surface–soil boundaries.

    Locking makes the interface depth matrix immutable.
    
    Parameters
    ----------
    domain : DiscretizedDomain2D
        The DiscretizedDomain2D instance describing the spans and dhs of the domain.
    n_soil_layers: int
        Number of soil layers.
    generate_surface:bool
        Whether a surface interface is present.
    roughness_multiplier : list, optional
        Roughness scaling factors per interface.
    remesh_interp_method : str, optional
        Interpolation method used during remeshing. (default: 'linear')
    rng : numpy.random.Generator, optional
        Random number generator.
        
    Attributes
    ----------
    domain : DiscretizedDomain2D
        Domain associated with the interfaces.
    interfaces_matrix : numpy.ndarray
        Interface depth matrix of shape
        ``(n_interface_x_points, n_soil_layers)``.
    n_soil_layers : int
        Number of soil layers.
    n_soil_soil_interfaces : int
        Number of soil-soil interfaces.
    generate_surface : bool
        Whether a surface interface is present.
    remesh_interp_method : str
        Interpolation method used during remeshing.
    rng : numpy.random.Generator
        Random number generator.
    """
    
    def __init__(self, domain: DiscretizedDomain2D, n_soil_layers: int, generate_surface:bool, remesh_interp_method = 'linear', rng=None):
        """
        Initializes the 'InterfaceCreator' class instance. 
        """
        if rng is None:
            rng = np.random.default_rng()
        n_soil_layers = int(n_soil_layers)
        blank_interfaces = np.ones((domain.interface_shape[0], 
                                     n_soil_layers,
                                     )) * np.nan
        
        self.domain = domain
        self._locked = False
        self.interfaces_matrix = blank_interfaces
        # check shape of interfaces is compatible
        if domain.interface_shape[:-2] != self.interfaces_matrix.shape[:-2]:
            msg = f"Shape of domain {domain.interface_shape[:-2]} and "
            msg += f"interfaces {self.interfaces_matrix.shape[:-2]} are not the same."
            raise ValueError(msg)
        
        self.n_soil_layers = n_soil_layers
        self.generate_surface = generate_surface
        self.n_soil_soil_interfaces = n_soil_layers-1
        self.remesh_interp_method = remesh_interp_method
        self.rng = rng
        self._ref_x = None #Reference point x used during updating interfaces,
        self._overlap_resolving_technique = 'erosion' # Default: Changed as per arg. in .processing_interface(simulate_erosion=____)
        self._adjust_top_surface_zero = False # Sent to True if used .adjust_top_of_surface_interface_to_zero is used ever.
        self._adj_roughness_multipliers = [1.] # Replaced with actual adj. multiplier once rough generator is used.

    @property
    def interfaces_matrix(self):
        """Interface depths as a read-only view after locking."""
        if self._locked:
            if self._interfaces_matrix.flags.writeable:
                # NumPy deep copies of read-only arrays can be writable.
                self._freeze_matrix()
            return self._interfaces_matrix.view()
        return self._interfaces_matrix

    @interfaces_matrix.setter
    def interfaces_matrix(self, matrix):
        if self._locked:
            raise SystemError("This instance is fixed; no modifications allowed.")
        self._interfaces_matrix = np.array(matrix, copy=True)

    def _freeze_matrix(self):
        matrix = self._interfaces_matrix
        # An immutable backing buffer also prevents re-enabling writes.
        self._interfaces_matrix = np.frombuffer(matrix.tobytes(), dtype=matrix.dtype).reshape(matrix.shape)

    @property
    def shape(self):
        """
        tuple[int, int]
            Shape of the interface matrix as
            ``(n_interface_x_points, n_soil_layers)``.
        """
        return (len(self.domain.get_interface_x_centers), self.n_soil_layers)

    def is_surface_interface(self):
        """
        Check whether the object contains only a surface interface.

        Returns
        -------
        bool
            True if the object contains exactly one interface.
        """
        return self.n_soil_layers==1
    
    def check_if_surface_is_okay(self):
        """
        Check whether the surface fits a nonnegative depth datum.

        Returns
        -------
        bool
            True if the surface depths are finite and at least -1e-10 in
            the domain's physical length units.

        Notes
        -----
        This check is optional. Rough surfaces may have negative depths
        relative to the chosen datum, including after locking.
        """
        surface = self.interfaces_matrix[:, 0]
        return bool(np.isfinite(surface).all() and np.all(surface >= -1e-10))
    
    def lock_interfaces(self):
        """
        Lock the interfaces to prevent further modification.

        Signed depths are valid. Locking preserves the vertical datum unless
        zero adjustment was requested. Use
        ``adjust_top_of_surface_interface_to_zero()`` before locking to put
        the shallowest surface point at zero.

        Raises
        ------
        ValueError
            If interface depths contain nonfinite values.
        """
        if self._locked:
            return
        if not np.isfinite(self.interfaces_matrix).all():
            raise ValueError("Interfaces_matrix contains nonfinite values.")
        if self.check_if_overlapping_interfaces()[0]:
            warnings.warn(f"Overlapping interfaces exist. Using .resolving_overlapped_interfaces(overlap_resolving_technique = {self._overlap_resolving_technique})")
            self.resolving_overlapped_interfaces() 
        
        if self._adjust_top_surface_zero:
            self.adjust_top_of_surface_interface_to_zero()
        else:
            if self.generate_surface:
                warnings.warn("The top of surface_interface is not adjusted to zero. RECOMMENDED to use .adjust_top_of_surface_interface_to_zero().")
        
        self._freeze_matrix()
        self._locked = True
    
    def print(self):
        """Prints the dimensions of the boundary array and its content."""
        print(f"N_x_coord (includes 2 extra points at the edges) = {self.interfaces_matrix.shape[0]}, N_interfaces = {self.interfaces_matrix.shape[1]}")
        print("Interface Matrix (Transposed) \n", self.interfaces_matrix.T) #Transpose as formatted already in x,z. Numpy pretty prints for z,x

    def set_interfaces_matrix(self, interfaces_matrix: np.ndarray):
        """
        Set the interface depth matrix.

        Parameters
        ----------
        interfaces_matrix : numpy.ndarray
            Interface depth matrix of shape
            ``(n_x_interface, n_soil_layers)``.

        Raises
        ------
        SystemError
            If the instance is locked.
        ValueError
            If shape, NaNs, or surface constraints are violated.
        """
        if self._locked:
            raise SystemError("This instance is fixed; no modifications allowed.")

        if isinstance(interfaces_matrix, list):
            interfaces_matrix = np.array(interfaces_matrix, dtype=float)

        if interfaces_matrix.shape != (len(self.domain.get_interface_x_centers), self.n_soil_layers):
            raise ValueError(f"Matrix shape mismatch. Note: x_centers_interfaces includes all x_centers in domain + 2 edges of x (i.e., 0 and x_span). Expected: {(len(self.domain.get_interface_x_centers), self.n_soil_layers)}. Got {interfaces_matrix.shape}")
        
        if not np.isfinite(interfaces_matrix).all():
            raise ValueError("Interfaces_matrix contains nonfinite values.")
        
        surface_is_zero = np.allclose(interfaces_matrix[:, 0], 0.0)
        if not self.generate_surface and not surface_is_zero:
            raise ValueError("When generate_surface=False, the surface interface must be zero everywhere.")

        self.interfaces_matrix = interfaces_matrix

    def resolving_overlapped_interfaces(self, overlap_resolving_technique=None):
        """
        Post-process interfaces to remove overlaps.

        Parameters
        ----------
        overlap_resolving_technique : 'erosion' or 'reverse_erosion'
        """
        if self._locked:
            raise SystemError("This instance is fixed; no modifications allowed.")
        if overlap_resolving_technique is None:
            overlap_resolving_technique = self._overlap_resolving_technique

        depths = self.interfaces_matrix.copy()
        if overlap_resolving_technique == "erosion":
            np.maximum.accumulate(depths, axis=1, out=depths)
        elif overlap_resolving_technique == "reverse_erosion":
            # Move shallower subsurface interfaces up without crossing the surface.
            reverse_subsurface = depths[:, :0:-1]
            np.minimum.accumulate(reverse_subsurface, axis=1, out=reverse_subsurface)
            np.maximum(depths[:, 1:], depths[:, :1], out=depths[:, 1:])
        else:
            raise ValueError(
                f"overlap_resolving_technique must be 'erosion' or 'reverse_erosion'. "
                f"Got {overlap_resolving_technique!r}."
            )

        self.set_interfaces_matrix(depths)
        self._overlap_resolving_technique = overlap_resolving_technique
    
    def check_if_overlapping_interfaces(self):
        """
        Detect overlapping interfaces.

        Overlap occurs when a deeper interface becomes shallower
        than the interface above it.

        Returns
        -------
        has_overlap : bool
            True if overlapping interfaces exist.
        min_abs_diff : float
            Minimum absolute separation between adjacent interfaces.
        """
        diffs = np.diff(self.interfaces_matrix)

        # Not enough interfaces → no overlap possible
        if diffs.size == 0:
            return False, 0

        has_overlap = np.any(diffs < 0)      # zero is NOT overlap
        min_abs_diff = np.min(np.abs(diffs))

        return has_overlap, min_abs_diff

    def adjust_top_of_surface_interface_to_zero(self):
        """
        Shift all interfaces vertically so that the shallowest point
        of the surface interface is located at zero depth.

        Raises
        ------
        ValueError
            If the resulting surface is invalid.
        """
        interfaces_matrix = self.interfaces_matrix
        top_depth = interfaces_matrix[:, 0].min()
        self.set_interfaces_matrix(interfaces_matrix - top_depth)
        self._adjust_top_surface_zero = True
    
    def remesh_interface(self, new_dx, new_dz=None):
        """
        Return a remeshed copy of the interfaces.

        Parameters
        ----------
        new_dx : float
            New discretization in x-direction.
        new_dz : float, optional
            New discretization in z-direction.

        Returns
        -------
        DiscretizedInterfaces2DReadOnly
            Independent remeshed interface with the original lock state
            and a copy of the original random number generator state.
        """
        new = self.clone()
        source_domain = new.domain
        if new_dz is None:
            new_dz = source_domain.dhs[1]
        new.domain = source_domain.remesh(new_dx, new_dz)
        locked = new._locked
        new._locked = False

        if new.n_soil_layers != 0:
            zs = range(new.n_soil_layers)
            new.interfaces_matrix = f.remeshing_2D_matrix(
                x_old=source_domain.get_interface_x_centers,
                x_new=new.domain.get_interface_x_centers,
                z_old=zs,
                z_new=zs,
                matrix_2d=new.interfaces_matrix,
                interp_method=new.remesh_interp_method,
            )

        if locked:
            overlap, min_gap = new.check_if_overlapping_interfaces()
            if overlap:
                new.resolving_overlapped_interfaces()
                if min_gap > 1e-5:
                    warnings.warn(
                        "Overlapping interfaces found after remesh. "
                        f"Applied {new._overlap_resolving_technique} to correct them.",
                        stacklevel=2,
                    )
            new._freeze_matrix()
            new._locked = True
        return new
     
    def plot(self, ax=None, plot_extents=True, legend=False, **kwargs):
        """
        Plot all interfaces.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes on which to draw the interfaces.
        plot_extents : bool, default=True
            Plot domain top and bottom boundaries.
        legend : bool, default=False
            Display interface legend.
        **kwargs
            Additional keyword arguments passed to
            ``matplotlib.axes.Axes.plot``.

        Returns
        -------
        matplotlib.axes.Axes
            Axes containing the interface plot.
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=[8,8])

        n_soil_layers = self.n_soil_layers
        x_ranges = self.domain.get_interface_x_centers
        span_z = self.domain.spans[1]
        span_x = self.domain.spans[0]
        
        remesh_tech = self.remesh_interp_method
        if remesh_tech == 'nearest':
            drawstyle = 'steps-mid'
        elif remesh_tech == 'linear':
            drawstyle = 'default'
        else:
            warnings.warn(f"Interfaces might not reflect the exact interpolation in the plots except for 'linear' and 'nearest'. Provided {remesh_tech}.")
        
        
        for i in np.arange(0, n_soil_layers):
            if i == 0:
                linestyle = '-'
                legend_label = 'Interface 0 (Surface)'
            else:
                linestyle = '-'
                legend_label = f'Interface {i}'
            ax.plot(self.domain.get_interface_x_centers,
                    self.interfaces_matrix[:, i],label=legend_label,
                    linestyle=linestyle,
                    drawstyle=drawstyle,
                    **kwargs,
                   # color=color_code[i],
                   )

        if plot_extents:
            ax.plot([0,span_x], [0,0], 'k--',[0,span_x], [span_z, span_z],'k--')
        ax.set(ylim=[span_z, 0],
               xlim=[self.domain.get_interface_x_centers[0],self.domain.get_interface_x_centers[-1]],
               xlabel='Distance',
               ylabel='Depth',
               )

        if legend:
            ax.legend()
        ax.axis('scaled')
        return ax

    def clone(self):
        """
        Copy the interface, its metadata, and its random number generator.

        Returns
        -------
        DiscretizedInterfaces2DReadOnly
            Independent copy of the same type and lock state. Its generator
            starts from the same state and advances independently.
        """
        new = deepcopy(self)
        if new._locked:
            new._freeze_matrix()
        return new

    def get_surface_and_subsurface_interfaces(self, relative_to_surface=False) -> "DiscretizedInterfaces2DReadOnly":
        """
        Separate surface and subsurface interfaces into independent objects.

        Parameters
        ----------
        relative_to_surface : bool, default=False
            If True, subsurface interfaces are converted to depths
            relative to the surface interface.

        Returns
        -------
        tuple
            soil_interface_instance :
                Soil-soil interfaces with the original borehole reference, if
                present, and a flat surface placeholder.
            surface_interface_instance :
                Interface object containing only the surface interface.

        Raises
        ------
        ValueError
            If no soil-soil interfaces exist.
        """
        if self.n_soil_layers == 1:
            raise ValueError("Surface interface cannot be seperated, provided the interface class has no soil-soil interfaces. Need at least one to seperate.")
        
        depths = self.interfaces_matrix
        surface_interface_instance = DiscretizedInterfaces2DReadOnly(
            deepcopy(self.domain), 1, generate_surface=True,
            remesh_interp_method=self.remesh_interp_method, rng=deepcopy(self.rng),
        )
        surface_interface_instance.set_interfaces_matrix(depths[:, :1])
        surface_interface_instance._adj_roughness_multipliers = [self._adj_roughness_multipliers[0]]
        surface_interface_instance._adjust_top_surface_zero = self._adjust_top_surface_zero
        
        new_scale = self._adj_roughness_multipliers.copy()
        new_scale[0] = 0
        soil_interface_instance = DiscretizedInterfaces2DReadOnly(
            deepcopy(self.domain), self.n_soil_layers, generate_surface=False,
            remesh_interp_method=self.remesh_interp_method, rng=deepcopy(self.rng),
        )
        soil_depths = np.zeros_like(depths)
        soil_depths[:, 1:] = depths[:, 1:] - depths[:, :1] if relative_to_surface else depths[:, 1:]

        soil_interface_instance.set_interfaces_matrix(soil_depths)
        soil_interface_instance._adj_roughness_multipliers = new_scale
        soil_interface_instance._ref_x = self._ref_x
        soil_interface_instance._overlap_resolving_technique = self._overlap_resolving_technique
        
        if self._locked:
            soil_interface_instance.lock_interfaces()
            surface_interface_instance.lock_interfaces()
            
        return soil_interface_instance, surface_interface_instance
    
    @property
    def get_config(self):
        """Return class configuration."""
        domain_config = self.domain.get_config
        return {
            'domain': domain_config,
            'generate_surface': self.generate_surface,
            'n_soil_layers':self.n_soil_layers,
            'interfaces_matrix': self.interfaces_matrix,
            'remesh_interp_method':self.remesh_interp_method,
            'adj_roughness_multipliers':self._adj_roughness_multipliers,
            'rng_state':self.rng.bit_generator.state,
            'locked':self._locked,
            'ref_x': self._ref_x,
            'overlap_resolving_technique':self._overlap_resolving_technique,
            'adjust_top_surface_zero': self._adjust_top_surface_zero
        }
        
    @classmethod
    def from_config(cls, config_dict):
        """Create 'DiscretizedInterfaces2DReadOnly' class instance from a configuration dictionary."""
        if not isinstance(config_dict, dict):
            raise TypeError("Expected a dictionary.")
        try:
            discretizedDomain2D = DiscretizedDomain2D.from_config(config_dict['domain'])
            interfaces_matrix = np.array(config_dict['interfaces_matrix'])
            n_soil_layers, generate_surface = config_dict['n_soil_layers'], config_dict['generate_surface']
            remesh_interp_method = config_dict['remesh_interp_method']

            rng = f.restore_rng(config_dict['rng_state'])

            obj = cls(discretizedDomain2D, n_soil_layers, generate_surface, 
                       remesh_interp_method, rng)
            obj.set_interfaces_matrix(interfaces_matrix)
            obj._ref_x = config_dict['ref_x']
            obj._overlap_resolving_technique = config_dict['overlap_resolving_technique']
            obj._adj_roughness_multipliers = config_dict['adj_roughness_multipliers']
            obj._adjust_top_surface_zero = config_dict['adjust_top_surface_zero']
            
            if config_dict['locked']:
                obj.lock_interfaces()
            return obj
        
        except (KeyError, TypeError) as e:
            raise ValueError(f"Invalid config dictionary: {e}")
        
    # def __eq__(self, other, gen_params_check=False):
    #     if not isinstance(other, DiscretizedInterfaces2DReadOnly):
    #         return NotImplemented
        
    #     domain_check  = self.domain == other.domain
    #     interfaces_check = f.safe_equal(self.interfaces_matrix, other.interfaces_matrix)
    #     n_soils_check    = f.safe_equal(self.n_soil_layers, other.n_soil_layers)
    #     n_soil_if_check  = f.safe_equal(self.n_soil_soil_interfaces, other.n_soil_soil_interfaces)
    #     remesh_check     = f.safe_equal(self.remesh_interp_method, other.remesh_interp_method)
    #     rough_check      = f.safe_equal(self.roughness_multiplier, other.roughness_multiplier)
    #     ref_check        = f.safe_equal(self._ref_x, other._ref_x)
    #     lock_check       = f.safe_equal(self._locked, other._locked)
    #     rng_check = self.rng.bit_generator.state == other.rng.bit_generator.state

    #     params_check = (rough_check and ref_check and lock_check and rng_check)
    #     if not gen_params_check:
    #         params_check = True
        
    #     return (
    #         domain_check
    #         and interfaces_check
    #         and n_soils_check
    #         and n_soil_if_check
    #         and remesh_check
    #         and params_check
    #     )
