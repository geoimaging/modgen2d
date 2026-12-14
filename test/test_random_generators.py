# This file is part of ModGen2D, a Python package for 2D subsurface model generation.
# Copyright (C) 2025 Joseph P. Vantassel (joseph.p.vantassel@gmail.com)
# SPDX-License-Identifier: GPL-3.0-only

"Create basic sanity checks for project."

from decimal import Decimal

import numpy as np
from .testing_tools import unittest, TestCase
from modgen2d import random_generators

class TestDomain2D(TestCase):
    @classmethod
    def setUp(self):
        self.seed = 42
        self.rng = np.random.default_rng(self.seed)

    def test_constant_generate(self):
        val = 5.0
        c = random_generators.Constant(val, rng=self.rng)
        self.assertEqual(c.value, val)
        result = c.generate(size=(10,))
        self.assertTrue(np.all(result == val))
        self.assertEqual(result.shape, (10,))

    def test_constant_invalid(self):
        with self.assertRaises(ValueError):
            random_generators.Constant(None)
        for value in (float('nan'), np.inf, -np.inf, np.float32('nan'), np.float32('inf'),
                      np.clongdouble(complex(1, np.inf)), Decimal('NaN'), Decimal('Infinity'),
                      np.array(np.inf)):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                random_generators.Constant(value)

    def test_constant_preserves_finite_values_and_labels_without_drawing(self):
        for value in ("sand", np.float32(1.5), 10**400, Decimal('1e400'), 1 + 2j):
            with self.subTest(value=value):
                distribution = random_generators.Constant(value, rng=self.rng)
                self.assertEqual(distribution.generate(), value)
                np.testing.assert_array_equal(distribution.generate((2, 2)), [[value, value]] * 2)
        expected_rng = np.random.default_rng(self.seed)
        self.assertEqual(self.rng.integers(1000), expected_rng.integers(1000))

    def test_rng_defaults_to_a_new_generator_and_retains_supplied_generator(self):
        self.assertIsInstance(random_generators.Constant(5).rng, np.random.Generator)
        self.assertIsNot(random_generators.Constant(5).rng, random_generators.Constant(5).rng)
        rng = np.random.Generator(np.random.Philox(self.seed))
        self.assertIs(random_generators.Uniform(0, 1, rng=rng).rng, rng)

    def test_invalid_rng_is_rejected_at_construction(self):
        for factory, args in (
            (random_generators.Constant, (5,)),
            (random_generators.Uniform, (0, 1)),
            (random_generators.LogUniform, (1, 2)),
            (random_generators.Normal, (0, 1)),
            (random_generators.DiscreteChoice, ([0, 1],)),
        ):
            for rng in (0, False, object(), np.random.RandomState(self.seed), np.random.PCG64()):
                with self.subTest(factory=factory, rng=rng), self.assertRaisesRegex(TypeError, "rng must be"):
                    factory(*args, rng=rng)

    def test_fixed_seed_samples_and_next_draw_match_numpy(self):
        categories = [1, 2, 3]
        cases = (
            (random_generators.Uniform, (-2.5, 7.0), lambda rng, size: rng.uniform(-2.5, 7.0, size=size)),
            (random_generators.LogUniform, (0.1, 100), lambda rng, size: 10 ** rng.uniform(-1, 2, size=size)),
            (random_generators.Normal, (-2.0, 3.5), lambda rng, size: rng.normal(-2.0, 3.5, size=size)),
            (random_generators.Normal, (2.0, 0), lambda rng, size: rng.normal(2.0, 0, size=size)),
            (random_generators.DiscreteChoice, (categories, [0.0, 0.25, 0.75]),
             lambda rng, size: rng.choice(categories, size=size, p=[0.0, 0.25, 0.75])),
            (random_generators.DiscreteChoice, (categories,),
             lambda rng, size: rng.choice(categories, size=size, p=[1 / 3] * 3)),
        )
        for factory, args, sample in cases:
            with self.subTest(factory=factory, args=args):
                rng = np.random.default_rng(self.seed)
                reference = np.random.default_rng(self.seed)
                distribution = factory(*args, rng=rng)
                self.assertEqual(distribution.generate(), sample(reference, (1,))[0])
                self.assertArrayEqual(distribution.generate((4, 5)), sample(reference, (4, 5)).astype(object))
                self.assertEqual(rng.integers(1000), reference.integers(1000))

    def test_uniform(self):
        low, high = 1.0, 3.0
        u = random_generators.Uniform(low, high, rng=self.rng)
        result = u.generate(size=(10000,))
        self.assertTrue(np.all((result >= 1) & (result <= 3)))
        self.assertEqual(result.shape, (10000,))

        self.assertEqual(u.low, low)
        self.assertEqual(u.high, high)
        
    def test_uniform_invalid(self):
        self.assertRaises(ValueError, random_generators.Uniform, 5, 2)
        self.assertRaises(TypeError, random_generators.Uniform, 'a', 2)
        self.assertRaises(TypeError, random_generators.Uniform, 2, 'a')
        self.assertRaises(ValueError, random_generators.Uniform, np.nan, 2)
        self.assertRaises(ValueError, random_generators.Uniform, 2,  np.nan)
        self.assertRaises(ValueError, random_generators.Uniform, 2, np.inf)
        self.assertRaises(ValueError, random_generators.Uniform, -1e308, 1e308)
    
    def test_loguniform_generate(self):
        lu = random_generators.LogUniform(1, 10, rng=self.rng)
        result = lu.generate(size=(10000,))
        self.assertTrue(np.all((result >= 1) & (result <= 10)))
        self.assertEqual(lu.low, 1)
        self.assertEqual(lu.high, 10)
        self.assertEqual(result.shape, (10000,))

    def test_loguniform_invalid(self):
        self.assertRaises(ValueError, random_generators.LogUniform, 0, 2)
        self.assertRaises(ValueError, random_generators.LogUniform, -1, 2)
        self.assertRaises(ValueError, random_generators.LogUniform, 5, 2)
        self.assertRaises(ValueError, random_generators.LogUniform, np.nan, 2)
        self.assertRaises(ValueError, random_generators.LogUniform, 2,  np.nan)

    def test_loguniform_preserves_finite_bounds_at_float_limits(self):
        for bound in (np.nextafter(0.0, 1.0), np.finfo(float).max):
            with self.subTest(bound=bound), np.errstate(over="raise", under="raise"):
                generator = random_generators.LogUniform(bound, bound, rng=self.rng)
                np.testing.assert_array_equal(generator.generate(10), bound)

    def test_normal_generate(self):
        mean = 1
        stdev = 3
        n = random_generators.Normal(mean=mean, stdev=stdev, rng=self.rng)
        result = n.generate(size=(10000,))
        self.assertEqual(result.shape, (10000,))

        self.assertEqual(n.mean, mean)
        self.assertEqual(n.stdev, stdev)
        
        self.assertAlmostEqual(np.mean(result), mean, delta=0.1)
        self.assertAlmostEqual(np.std(result), stdev, delta=0.1)

    def test_normal_invalid(self):
        self.assertRaises(TypeError, random_generators.Normal, 'a', 2)
        self.assertRaises(TypeError, random_generators.Normal, 0, 'a')
        self.assertRaises(ValueError, random_generators.Normal, np.nan, 2)
        self.assertRaises(ValueError, random_generators.Normal, 2, np.nan)
        self.assertRaises(ValueError, random_generators.Normal, 2, -1)
        self.assertRaises(ValueError, random_generators.Normal, 2, np.inf)

    def test_normal_rejects_nonfinite_samples_from_extreme_parameters(self):
        distribution = random_generators.Normal(1e308, 1e308, rng=self.rng)
        with self.assertRaisesRegex(ValueError, "sampling produced nonfinite"):
            distribution.generate(10)
        
        
    def test_discrete_choice_generate(self):
        x = ['a', '2', 'c']
        p = [0.2, 0.3, 0.5]
        d = random_generators.DiscreteChoice(x, p, rng=self.rng)
        self.assertArrayEqual(d.x, x)
        self.assertArrayAlmostEqual(d.p, p)
        
        result = d.generate(size=(10000,))
        self.assertTrue(set(result).issubset(set(np.asarray(x))))
        
        # Check if probabilities roughly match
        counts = [np.sum(result == xi)/len(result) for xi in np.asarray(x)]
        for c, expected in zip(counts, p):
            self.assertAlmostEqual(c, expected, delta=0.02)
            
    def test_discrete_choice_uniform_prob(self):
        x = [1, 2, 3]
        d = random_generators.DiscreteChoice(x, rng=self.rng)
        result = d.generate(size=(10000,))
        self.assertTrue(set(result).issubset(set(x)))

        self.assertArrayEqual(d.x, x)
        self.assertArrayAlmostEqual(d.p, np.ones(3)/3)

        # Check if probabilities roughly match
        counts = [np.sum(result == xi)/len(result) for xi in x]
        
        p=[1/3, 1/3, 1/3]
        for c, expected in zip(counts, p):
            self.assertAlmostEqual(c, expected, delta=0.02)
            
    def test_discrete_choice_invalid(self):
        x = [1, 2]
        p = [0.5, 0.4]  # does not sum to 1
        with self.assertRaises(ValueError):
            random_generators.DiscreteChoice(x, p)
        
        p = [1, np.nan]
        with self.assertRaises(ValueError):
            random_generators.DiscreteChoice(x, p)
            
        x = [1, 2]
        p = [1]  # does not sum to 1
        with self.assertRaises(TypeError):
            random_generators.DiscreteChoice(x, p)

        for probabilities in ([-0.1, 1.1], [np.inf, 0.0], [0.0, 0.0], [[0.5, 0.5]], [0.5, 0.5000001]):
            with self.subTest(probabilities=probabilities), self.assertRaises(ValueError):
                random_generators.DiscreteChoice(x, probabilities)

    def test_discrete_choice_normalizes_roundoff_in_probability_total(self):
        categories = [1, 2]
        weights = np.array([0.25, 0.750000001])
        distribution = random_generators.DiscreteChoice(categories, weights, rng=self.rng)
        expected_weights = weights / weights.sum()
        self.assertArrayEqual(distribution.p, expected_weights)
        expected = np.random.default_rng(self.seed).choice(categories, size=100, p=expected_weights)
        self.assertArrayEqual(distribution.generate(100), expected.astype(object))

    def test_discrete_choice_supports_finite_complex_categories(self):
        distribution = random_generators.DiscreteChoice([1 + 2j, 2 + 3j], [0, 1], rng=self.rng)
        self.assertEqual(distribution.generate(), 2 + 3j)
        with self.assertRaisesRegex(ValueError, "categories must be finite"):
            random_generators.DiscreteChoice([complex(np.inf, 0)])

if __name__ == "__main__":
    unittest.main()
