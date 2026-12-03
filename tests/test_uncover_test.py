'''
===============================================================================
test_uncover_test.py
tests for the catalog conversion in uncover_test.py
===============================================================================
- test_asinh_mag_matches_pogson_when_bright: bright fluxes give the usual ab magnitude
- test_asinh_mag_finite_for_negative_flux: negative fluxes give finite magnitudes
- test_asinh_mag_error_matches_derivative: the error is |dm/df| times the flux error
- test_asinh_mag_nan_is_missing: nan fluxes stay nan, so sbi_pp marks them missing
- test_select_spec_sample: keeps use_phot = 1 objects with z_spec > 0, bands in the given order
- test_bands_match_training_order: catalog bands are read in the band order of the training set
- test_catalog_is_required: the catalog path has no default; running without --catalog fails

usage:
    python -m pytest tests/
===============================================================================
'''
import os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import uncover_test as ut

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
    script = os.path.join(os.path.dirname(ut.__file__), 'uncover_test.py')
    out = subprocess.run([sys.executable, script, '--out', 'unused'], capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 2 and '--catalog' in out.stderr


def test_bands_match_training_order():
    assert ut.BANDS == TRAINING_BANDS
