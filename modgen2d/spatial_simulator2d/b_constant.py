"""Concrete spatial simulators for 2D lithological domains."""

from .a_abstract import SpatialSimulator2DAbstract

class ConstantSimulator(SpatialSimulator2DAbstract):
    """
    Deterministic non-spatial simulator.

    Produces values using only the specified mean function.

    Parameters
    ----------
    simulated_val_for_ignored_lit_property : int, default=-99999
        Constant value assigned to ignored lithological IDs.
    rng : numpy.random.Generator, optional
        Random number generator.
    """
    def __init__(self, simulated_val_for_ignored_lit_property=-99999, rng=None, verbose=False):
        super().__init__({}, simulated_val_for_ignored_lit_property, rng, verbose)
    
    def simulate(self, points, mean=0, sigma=None):
        """Evaluate the mean at each point. ``sigma`` may be omitted or ``None``."""
        if not self.allow_simulation:
            raise RuntimeError(self._invalid_simulation_message())
            
        if sigma is not None:
            self._check_sigma(sigma)
        a_m, b_m = self.get_means_am_bm(mean)
        pts = self.check_points(points)
        return self._mean_field(a_m, b_m, pts[:, 1])
