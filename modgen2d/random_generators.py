# Used by Modules: Generating_Vs_Profile, General_Functions, Spatial_Vs
# 6/27/2023: Added discrete2continous_pdf
# 3/27/2025: Cleaned

"""Random number generator utilities."""

from abc import ABC, abstractmethod
from decimal import Decimal

import matplotlib.pyplot as plt
import numpy as np

class RandomGeneratorAbstract(ABC):
    """
    Abstract base class for random generators.

    All random generators must implement the ``generate`` method.
    
    Parameters
    ----------
    rng : numpy.random.Generator, optional
        NumPy random number generator instance. If None, a default
        generator is created.
    """
    def __init__(self, rng=None):
        """
        Initializes the random generator.
        """
        if rng is None:
            rng = np.random.default_rng()
        elif not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator or None.")
        self.rng = rng

    @abstractmethod
    def generate(self, size=None):
        """
        Generate random samples.

        Parameters
        ----------
        size : int or tuple of int, optional
            Output shape. If None, a single value is returned.

        Returns
        -------
        object or numpy.ndarray
            Generated random value(s).
        """
        pass

    def plot_pmf(self, ax=None, n=1000000, bins=100):
        """
        Plot the probability mass or density function.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axis to plot on. If None, a new figure is created.
        n : int, optional
            Number of samples used for estimating the distribution.
        bins : int, optional
            Number of bins for histogram-based plots.

        Returns
        -------
        matplotlib.axes.Axes
            Axis containing the plot.
        """
        if ax is None:
            fig, ax = plt.subplots()
        
        data = self.generate(size=(n,))
        
        # Continuous distributions
        if isinstance(self, (Uniform, LogUniform, Normal)):
            ax.hist(data, bins=bins, density=True)
            ax.set_xlabel('x')
            ax.set_ylabel('Density')
            ax.set_title(f'{self.__class__.__name__} PDF')
        # Constant
        elif isinstance(self, Constant):
            ax.bar([self.value], [1])
            ax.set_xlabel('x')
            ax.set_ylabel('P(x)')
            ax.set_title('Constant PMF')
        # Discrete distributions
        # see DiscreteChoice below (as an example for overriding)
        else:
            raise NotImplementedError("Plotting not implemented for this class.")

        return ax
    
class Constant(RandomGeneratorAbstract):
    """
    Constant-valued random generator.

    Always returns the same value.
    
    Parameters
    ----------
    val : numbers.Number or str
        Value to return. Numeric values must be finite. Strings can be used
        as material labels.
    rng : numpy.random.Generator, optional
        Random generator (unused but kept for interface consistency).
    """
    def __init__(self, val, rng=None):
        """
        Initialize a constant generator.
        """
        super().__init__(rng)
        
        if val is None:
            raise ValueError("A constant value cannot be None.")

        if isinstance(val, Decimal):
            finite = val.is_finite()
        elif isinstance(val, (float, complex, np.inexact, np.ndarray)):
            numeric = np.asarray(val)
            finite = not np.issubdtype(numeric.dtype, np.inexact) or np.isfinite(numeric).all()
        else:
            finite = True
        if not finite:
            raise ValueError("Numeric constant values must be finite.")
        
        self.value = val
    
    def generate(self, size=None):
        """
        Generate constant samples.

        Parameters
        ----------
        size : int or tuple of int, optional
            Output shape. If None, a single value is returned.

        Returns
        -------
        object or numpy.ndarray
            Constant value(s).
        """
        # If size is None, return a single value instead of an array
        single_value = size is None
        size = (1,) if single_value else size

        gen = np.full(size, self.value, dtype=object)

        return gen[0] if single_value else gen
        

class Uniform(RandomGeneratorAbstract):
    """
    Uniform random generator.
    
    Parameters
    ----------
    low : float
        Lower bound of the distribution.
    high : float
        Upper bound of the distribution.
    rng : numpy.random.Generator, optional
        Random number generator.
    """
    def __init__(self, low: float, high: float, rng=None):
        """
        Initialize a uniform distribution.
        """
        super().__init__(rng)
    
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(
            x, (int, float, np.integer, np.floating)
        ) for x in (low, high)):
            raise TypeError("low and high must be real numbers.")
        low, high = float(low), float(high)
        if not np.isfinite(low) or not np.isfinite(high):
            raise ValueError("low and high must be finite.")
        
        if low>high:
            raise ValueError(f"low cannot be higher than high. Provided {low} and {high}")
        if not np.isfinite(high - low):
            raise ValueError("The range between low and high must be finite.")
        
        self.low = low
        self.high = high
    
    def generate(self, size=None):
        """
        Generate uniformly distributed samples.

        Parameters
        ----------
        size : int or tuple of int, optional
            Output shape. If None, a single value is returned.

        Returns
        -------
        object or numpy.ndarray
            Generated samples.
        """
        single_value = size is None
        size = (1,) if single_value else size

        gen = np.array(self.rng.uniform(self.low, self.high, size=size).tolist(), dtype=object)
        return gen[0] if single_value else gen
    
class LogUniform(Uniform):
    """
    Log-uniform random generator.
    
    Parameters
    ----------
    low : float
        Lower bound of the distribution.
    high : float
        Upper bound of the distribution.
    rng : numpy.random.Generator, optional
        Random number generator.
    """
    def __init__(self, low: float, high:float, rng=None):
        """
        Initialize a LogUniform distribution.
        """
        super().__init__(low, high, rng)
        
        if low<=0 or high<=0:
            raise ValueError("Lows and/or highs cannot be zero or negative")

    def generate(self, size=None):
        """
        Generate log-uniformly distributed samples.

        Parameters
        ----------
        size : int or tuple of int, optional
            Output shape. If None, a single value is returned.

        Returns
        -------
        object or numpy.ndarray
            Generated samples.
        """
        # If size is None, return a single value instead of an array
        single_value = size is None
        size = (1,) if single_value else size

        log_samples = self.rng.uniform(np.log10(self.low), np.log10(self.high), size=size)
        # Round-off in the inverse transform can cross the bounds at float limits.
        with np.errstate(over="ignore", under="ignore"):
            gen = np.clip(10 ** log_samples, self.low, self.high)
        gen = np.array(gen.tolist(), dtype=object)  

        return gen[0] if single_value else gen

class Normal(RandomGeneratorAbstract):
    """
    Normal (Gaussian) random generator.
    
    Parameters
    ----------
    mean : float
        Mean of the distribution.
    stdev : float
        Standard deviation of the distribution.
    rng : numpy.random.Generator, optional
        Random number generator.
    """
    def __init__(self, mean:float, stdev: float, rng=None):
        """
        Initialize a normal distribution.
        """
        super().__init__(rng)
        
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(
            x, (int, float, np.integer, np.floating)
        ) for x in (mean, stdev)):
            raise TypeError("mean and stdev must be real numbers.")
        mean, stdev = float(mean), float(stdev)
        if not np.isfinite(mean) or not np.isfinite(stdev) or stdev < 0:
            raise ValueError("mean must be finite and stdev must be finite and nonnegative.")
        
        self.mean = mean
        self.stdev = stdev

    def generate(self, size=None):
        """
        Generate normally distributed samples.

        Parameters
        ----------
        size : int or tuple of int, optional
            Output shape. If None, a single value is returned.

        Returns
        -------
        object or numpy.ndarray
            Generated samples.
        """
        # If size is None, return a single value instead of an array
        single_value = size is None
        size = (1,) if single_value else size

        gen = self.rng.normal(self.mean, self.stdev, size=size)
        if not np.isfinite(gen).all():
            raise ValueError("Normal sampling produced nonfinite values.")
        gen = np.array(gen.tolist(), dtype=object)  

        return gen[0] if single_value else gen
    
class DiscreteChoice(RandomGeneratorAbstract):
    """
    Discrete random choice generator.
    
    Parameters
    ----------
    x : array-like
        Possible discrete values. Use all strings or finite numeric values,
        including complex values for categorical sampling.
    p : array-like, optional
        Probabilities associated with each value. Must sum to 1.
        If None, a uniform distribution is used.
    rng : numpy.random.Generator, optional
        Random number generator.
    """
    def __init__(self, x, p = None, rng=None):
        """
        Initialize a discrete choice distribution.
        """
        super().__init__(rng)
        
        # Object conversion preserves the types of mixed Python inputs.
        categories = np.asarray(x, dtype=object)
        if categories.ndim != 1 or not categories.size:
            raise ValueError("x must be a nonempty one-dimensional array.")
        if all(isinstance(value, str) for value in categories):
            pass
        elif all(
            not isinstance(value, (bool, np.bool_))
            and isinstance(value, (int, float, complex, np.number))
            for value in categories
        ):
            if not all(np.isfinite(value) for value in categories):
                raise ValueError("Numeric categories must be finite.")
        else:
            raise TypeError("x must contain either all numbers or all strings.")

        weights = np.asarray(p, dtype=float) if p is not None else np.full(categories.size, 1 / categories.size)
        if weights.ndim != 1:
            raise ValueError("p must be a one-dimensional array.")
        if categories.size != weights.size:
            raise TypeError(f"x and p must have the same length. Got {categories.size} and {weights.size}.")
        if not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
            raise ValueError("Probabilities must be finite and between zero and one.")
        total = weights.sum()
        if not np.isclose(total, 1, atol=1e-8, rtol=0):
            raise ValueError("Probabilities must sum to one.")

        self.x = np.asarray(categories.tolist())
        self.p = weights / total
    
    def generate(self, size=None):
        """
        Generate discrete samples.

        Parameters
        ----------
        size : int or tuple of int, optional
            Output shape. If None, a single value is returned.

        Returns
        -------
        object or numpy.ndarray
            Generated samples.
        """
        # If size is None, return a single value instead of an array
        single_value = size is None
        size = (1,) if single_value else size

        gen = self.rng.choice(self.x, size=size, p=self.p)
        gen = np.array(gen.tolist(), dtype=object)  

        return gen[0] if single_value else gen
        
    def plot_pmf(self, ax=None, n=1000000):
        """
        Plot the probability mass function.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axis to plot on. If None, a new figure is created.
        n : int, optional
            Number of samples used for estimating probabilities.

        Returns
        -------
        matplotlib.axes.Axes
            Axis containing the plot.
        """
        if ax is None:
            fig, ax = plt.subplots()
        
        data = self.generate(size=(n,))
        categories = np.unique(self.x)
        counts = [np.sum(data == cat)/len(data) for cat in categories]
        ax.bar([str(c) for c in categories], counts)
        ax.set_xlabel('x')
        ax.set_ylabel('P(x)')
        ax.set_title('Discrete PMF')
        ax.set_ylim(0, 1)
        return ax
    
