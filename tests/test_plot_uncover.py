'''
===============================================================================
test_plot_uncover.py
tests for the redshift statistics in plot_uncover.py
===============================================================================
- test_redshift_stats_perfect: exact photo-z gives zero nmad, outliers, and bias
- test_redshift_stats_outlier_and_bias: one catastrophic object counts as an outlier; a shift is the bias

usage:
    python -m pytest tests/
===============================================================================
'''
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import plot_uncover as pu


def test_redshift_stats_perfect():
    z = np.array([0.3, 1.0, 2.0, 5.0])
    stats = pu.redshift_stats(z, z)
    assert stats['nmad'] == 0 and stats['outlier'] == 0 and stats['bias'] == 0 and stats['n'] == 4


def test_redshift_stats_outlier_and_bias():
    z_spec = np.array([1.0, 1.0, 1.0, 1.0])
    z_phot = np.array([1.02, 1.02, 1.02, 3.0])
    stats = pu.redshift_stats(z_phot, z_spec)
    assert np.isclose(stats['outlier'], 0.25)
    assert np.isclose(stats['bias'], 0.01)
