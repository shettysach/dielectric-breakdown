import unittest

import jax
import numpy as np

from dielectric_breakdown import off_lattice as dbm
from dielectric_breakdown.cli import timed_run


class TimedRunTests(unittest.TestCase):
    def test_compiled_run_preserves_growth(self):
        state = dbm.initialize(129, seed=7)
        options = dict(steps=8, candidates=8, walkers=8, max_hops=128)
        expected_state, expected_history = jax.block_until_ready(
            dbm.simulate(state, **options)
        )
        actual_state, actual_history, _, _ = timed_run(
            dbm.simulate, state, options, warmup=True
        )
        np.testing.assert_array_equal(actual_state.positions, expected_state.positions)
        np.testing.assert_array_equal(actual_state.parents, expected_state.parents)
        np.testing.assert_array_equal(actual_state.count, expected_state.count)
        np.testing.assert_array_equal(actual_state.active, expected_state.active)
        np.testing.assert_array_equal(
            jax.random.key_data(actual_state.key),
            jax.random.key_data(expected_state.key),
        )
        for actual, expected in zip(actual_history, expected_history):
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
