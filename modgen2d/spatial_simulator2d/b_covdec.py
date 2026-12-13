"""Concrete spatial simulators for 2D lithological domains."""

import numpy as np
from .a_abstract import SpatialSimulator2DAbstract

class CovarianceDecompositionSimulator(SpatialSimulator2DAbstract):
    """
    Spatial simulator using covariance decomposition.

    Generates Gaussian random fields using exponential correlation
    functions and Cholesky decomposition.
    
    Parameters
    ----------
    theta_x : float or None
        Correlation length in the x-direction.
    theta_z : float or None
        Correlation length in the z-direction.
    simulated_val_for_ignored_lit_property : int, default=-99999
        Constant value assigned to ignored lithological IDs.
    rng : numpy.random.Generator, optional
        Random number generator.
    """
    def __init__(self, theta_x, theta_z, simulated_val_for_ignored_lit_property=-99999, rng=None, verbose=False):
        
        # Validate theta_x and theta_z
        for name, value in {
            "theta_x": theta_x,
            "theta_z": theta_z,
        }.items():
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise TypeError(
                    f"{name} must be a numeric scalar."
                )
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and greater than zero.")
            
        params = {'theta_x': theta_x,
                  'theta_z': theta_z,
                 }
        
        super().__init__(params, simulated_val_for_ignored_lit_property, rng, verbose)
    
    def _compute_correlation_matrix(self, points):
        """
        Compute the Cholesky factor of correlation matrix R. Note: C = sigma^2 * R,
        where R is the correlation matrix determined by theta_x/theta_z.
        Returns L such that C = L @ L.T
        """
        pts = self.check_points(points).astype(float, copy=False)
        
        x = pts[:, 0][:, None]  # (N,1)
        z = pts[:, 1][:, None]  # (N,1)

        # Pairwise separations
        dx = np.abs(x - x.T)
        dz = np.abs(z - z.T)

        theta_x = self.params['theta_x']
        theta_z = self.params['theta_z']

        # Correlation matrix (σ=1)
        R = np.exp(-2 * dx / theta_x) * np.exp(-2 * dz / theta_z)

        # Cholesky of correlation matrix
        L_R = np.linalg.cholesky(R)
        
        return L_R

    def simulate(self, points, mean=0, sigma=1):
        """
        mean : float or sequence of float, default 0
            Constant mean or the two values ``[a_m, b_m]`` for
            ``a_m + b_m * z``.
            
        sigma : float
            Standard deviation scaling for the field.
        """
        if not self.allow_simulation:
            raise RuntimeError(self._invalid_simulation_message())
            
        # Step 1: Compute linear mean trend
        pts = self.check_points(points)
        
        a_m, b_m = self.get_means_am_bm(mean)
        sigma = self._check_sigma(sigma)
        z = pts[:, 1]
        mean_vector = self._mean_field(a_m, b_m, z)
        
        if sigma==0:
            return mean_vector
        if np.unique(pts, axis=0).shape[0] != pts.shape[0]:
            raise ValueError("CMD requires unique points. Found duplicate coordinates.")
        
        # Step 2: Compute Cholesky of correlation/covariance
        L = self._compute_correlation_matrix(pts)  # shape (N,N)

        # Step 3: Generate standard normal vector
        u = self.rng.standard_normal(pts.shape[0])   # shape (N,)

        # Step 4: Multiply to get correlated deviations
        correlated_field = L @ u                        # shape (N,)

        # Step 5: Scale by sigma and add mean trend
        #simulated_vector =  Mean + correlated_field * sigma
        return self._add_fluctuations(mean_vector, sigma, correlated_field)
