"""
Smoothing generation utilities.

This module defines abstract and concrete classes for generating
smoothing interfaces using different smoothing techniques.
"""
from abc import ABC, abstractmethod
from numbers import Integral
from scipy.signal import savgol_filter

class AbstractSmoother(ABC):
    """
    Abstract base class for smoothing interfaces.

    Concrete subclasses must implement the generate_smooth_interfaces method.
    
    Parameters
    ----------
    generator_params : dict
        Dictionary containing parameters specific to the interface
        smoothing method.
        
    Attributes
    ----------
    generator_params : dict
        Dictionary containing parameters specific to the interface
        smoothing method.
    """
    def __init__(self, generator_params:dict):
        """
        Initialize the rough interface generator.
        """
        self.generator_params = generator_params
    
    @abstractmethod #Main Purpose to not allow user to use this method directly
    def generate_smooth_interfaces(self, discretized_interface2d_instance, **kwargs):
        """
        Generate smooth interfaces.

        Parameters
        ----------
        discretized_interface2d_instance:DiscretizedInterfaces2D
            Initial DiscretizedInterfaces2D.
       
        Returns
        -------
        numpy.ndarray
            Array of shape ''(nx, n_interfaces)'' containing smooth interface
            elevations.
        """
        pass
    
class SavGol2DSmoother(AbstractSmoother):
    """
    Applies a Savitzky-Golay filter to smooth the interface.

    """
    def __init__(self, filter_window_length=None, filter_polyorder=3):
        """
        Configure the smoothing filter.

        Parameters
        ----------
        filter_window_length : int or None
            Explicit window size. Zero disables smoothing. The default uses
            up to 21 points and shortens to an odd window on a short grid.
        filter_polyorder : int
            Nonnegative polynomial order. The default window leaves the
            interface unchanged if too few points support this order.
        """
        if not isinstance(filter_polyorder, Integral) or filter_polyorder < 0:
            raise ValueError("filter_polyorder must be a nonnegative integer.")
        self._adaptive_window = filter_window_length is None
        if self._adaptive_window:
            filter_window_length = 21
        if not isinstance(filter_window_length, Integral) or filter_window_length < 0:
            raise ValueError("filter_window_length must be a nonnegative integer.")
        generator_params = {'filter_window_length': filter_window_length,
                            'filter_polyorder':filter_polyorder,
                            }
        super().__init__(generator_params)
       
    def generate_smooth_interfaces(self, discretized_interface2d_instance):
        """
        Smooth depths along the horizontal axis.

        Parameters
        ----------
        discretized_interface2d_instance:DiscretizedInterfaces2D
            Initial DiscretizedInterfaces2D.
       
            
        Returns
        -------
        numpy.ndarray
            Interface elevation matrix of same shape as init_interfaces_matrix.
        """
        depths = discretized_interface2d_instance.interfaces_matrix
        point_count = depths.shape[0]
        window = self.generator_params["filter_window_length"]
        order = self.generator_params["filter_polyorder"]
        if window == 0:
            return depths.copy()
        if self._adaptive_window:
            window = min(window, point_count if point_count % 2 else point_count - 1)
            # if window <= order:
            #     return depths.copy()
        if window > point_count:
            raise ValueError(f"filter_window_length {window} exceeds {point_count} interface points.")
        if window <= order:
            raise ValueError("filter_window_length must exceed filter_polyorder.")
        return savgol_filter(depths, window_length=window, polyorder=order, axis=0)
