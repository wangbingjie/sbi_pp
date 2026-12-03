'''
===============================================================================
test_run_uncover.py
tests for the catalog conversion and chain storage in run_uncover.py
===============================================================================
- test_asinh_mag_matches_pogson_when_bright: bright fluxes give the usual ab magnitude
- test_asinh_mag_finite_for_negative_flux: negative fluxes give finite magnitudes
- test_asinh_mag_error_matches_derivative: the error is |dm/df| times the flux error
- test_asinh_mag_nan_is_missing: nan fluxes stay nan, so sbi_pp marks them missing
- test_select_spec_sample: keeps use_phot = 1 objects with z_spec > 0, bands in the given order
- test_bands_match_training_order: catalog bands are read in the band order of the training set
- test_catalog_is_required: the catalog path has no default; running without --catalog fails
- test_fixed_draws_timeout_keeps_full_width: a timed-out chain (array([nan])) stores as all-nan (nkeep, ntheta)
- test_fixed_draws_empty_chain_keeps_full_width: an empty chain stores as all-nan (nkeep, ntheta)
- test_fixed_draws_returns_chain_rows: a good chain returns nkeep of its own rows
- test_fixed_draws_timeout_stacks_with_normal_chains: failed and good objects stack into one array

usage:
    python -m pytest tests/
===============================================================================
'''
import os, subprocess, sys
import numpy as np

import run_uncover as ut

# band order of the training set: filternames in create_sed_pbeta.py and create_full_h5.ipynb,
# github.com/wangbingjie/sbi_uncover (branch apjl)
TRAINING_BANDS = ['f435w', 'f606w', 'f814w', 'f105w', 'f125w', 'f140w',
                  'f150w', 'f160w', 'f200w', 'f277w', 'f356w', 'f444w']


def test_asinh_mag_matches_pogson_when_bright():
    flux = np.array([1e3, 1e4])  # 10 njy units, zp 28.9
    mag, _ = ut.asinh_mag(flux, flux * 0.01)
    np.testing.assert_allclose(mag, 28.9 - 2.5 * np.log10(flux), atol=1e-6)


def test_asinh_mag_finite_for_negative_flux():
    mag, err = ut.asinh_mag(np.array([-0.5]), np.array([1.0]))
    assert np.all(np.isfinite(mag)) and np.all(np.isfinite(err))
    assert mag[0] > 35.0


def test_asinh_mag_error_matches_derivative():
    flux, dflux = np.array([0.3, 5.0, 200.0]), 1e-6
    mag, err = ut.asinh_mag(flux, np.full(3, dflux))
    slope = (ut.asinh_mag(flux + dflux, np.ones(3))[0] - mag) / dflux
    np.testing.assert_allclose(err, np.abs(slope) * dflux, rtol=1e-3)


def test_asinh_mag_nan_is_missing():
    mag, err = ut.asinh_mag(np.array([np.nan, 10.0]), np.array([np.nan, 1.0]))
    assert np.isnan(mag[0]) and np.isnan(err[0])
    assert np.isfinite(mag[1]) and np.isfinite(err[1])


def test_select_spec_sample():
    table = {'id': np.array([1, 2, 3, 4]), 'use_phot': np.array([1, 0, 1, 1]),
             'z_spec': np.array([0.5, 1.0, np.nan, 2.0]),
             'f_a': np.array([10.0, 20.0, 30.0, 40.0]), 'e_a': np.ones(4),
             'f_b': np.array([1.0, 2.0, 3.0, 4.0]), 'e_b': np.ones(4)}
    ids, z_spec, flux, err = ut.select_spec_sample(table, ['b', 'a'])
    np.testing.assert_array_equal(ids, [1, 4])
    np.testing.assert_array_equal(z_spec, [0.5, 2.0])
    np.testing.assert_array_equal(flux, [[1.0, 10.0], [4.0, 40.0]])
    assert err.shape == (2, 2)


def test_catalog_is_required():
    script = os.path.abspath(ut.__file__)
    out = subprocess.run([sys.executable, script, '--out', 'unused'], capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 2 and '--catalog' in out.stderr


def test_bands_match_training_order():
    assert ut.BANDS == TRAINING_BANDS


def test_fixed_draws_timeout_keeps_full_width():
    draws = ut.fixed_draws(np.atleast_2d(np.array([np.nan])), 5, 18, np.random.default_rng(0))
    assert draws.shape == (5, 18) and np.all(np.isnan(draws))


def test_fixed_draws_empty_chain_keeps_full_width():
    draws = ut.fixed_draws(np.empty((0, 18)), 5, 18, np.random.default_rng(0))
    assert draws.shape == (5, 18) and np.all(np.isnan(draws))


def test_fixed_draws_returns_chain_rows():
    chain = np.arange(30.0).reshape(10, 3)
    draws = ut.fixed_draws(chain, 4, 3, np.random.default_rng(0))
    assert draws.shape == (4, 3)
    assert all(any(np.array_equal(row, cc) for cc in chain) for row in draws)


def test_fixed_draws_timeout_stacks_with_normal_chains():
    rng = np.random.default_rng(0)
    rows = [ut.fixed_draws(np.atleast_2d(np.array([np.nan])), 5, 18, rng),
            ut.fixed_draws(np.zeros((10, 18)), 5, 18, rng)]
    assert np.array(rows).shape == (2, 5, 18)
