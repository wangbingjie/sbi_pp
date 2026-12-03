'''
===============================================================================
test_validation_lowsn.py
tests for the low-s/n band setup in validation_lowsn.py
===============================================================================
- test_choose_lowsn_bands_only_detected: bands are drawn among bands brighter than the cut
- test_choose_lowsn_bands_distinct_and_sorted: n distinct bands, in increasing order
- test_choose_lowsn_bands_too_few: fewer detected bands than requested returns none
- test_make_lowsn_obs_flux: the bands are blanked in mags; each flux scatters about the truth
  with its requested s/n
- test_make_lowsn_obs_limit: a band becomes 0 +/- f_true / snr
- test_censor_undetected_threshold: fluxes below nsig times their uncertainty become 0, the rest
  and the uncertainties are unchanged, nan stays nan
- test_censor_undetected_pure: the input array is not modified
- test_lowsn_best_fit_uses_lowsn_band: the low-s/n flux breaks a tie between training seds
  that match equally in the measured bands

usage:
    python -m pytest tests/
===============================================================================
'''

import numpy as np

import sbi_pp
import validation_lowsn as vc

NBANDS = 4


def test_choose_lowsn_bands_only_detected():
    mags = np.array([25.0, 33.0, 26.0, 34.0])
    picks = {tuple(vc.choose_lowsn_bands(mags, np.random.default_rng(ii), 1, detect_mag=31.0))
             for ii in range(200)}
    assert picks == {(0,), (2,)}


def test_choose_lowsn_bands_distinct_and_sorted():
    mags = np.full(12, 25.0)
    for ii in range(50):
        bands = vc.choose_lowsn_bands(mags, np.random.default_rng(ii), 3, detect_mag=31.0)
        assert len(bands) == 3 and len(set(bands)) == 3
        assert np.all(np.diff(bands) > 0)


def test_choose_lowsn_bands_too_few():
    mags = np.array([25.0, 33.0, 26.0, 34.0])
    assert len(vc.choose_lowsn_bands(mags, np.random.default_rng(0), 3, detect_mag=31.0)) == 0


def test_make_lowsn_obs_flux():
    mags, uncs = np.array([25.0, 27.0, 26.0, 24.0]), np.full(NBANDS, 0.05)
    bands, snrs = np.array([1, 3]), np.array([2.0, 1.0])
    f_true = sbi_pp.asinh_mag_to_maggies(mags[bands], vc.MAG_FLOOR)
    fluxes = []
    for ii in range(4000):
        mags_obs, uncs_obs, flux, flux_unc = vc.make_lowsn_obs(mags, uncs, bands, snrs, 'flux',
                                                                   np.random.default_rng(ii))
        fluxes.append(flux[bands])
    fluxes = np.array(fluxes)
    assert np.all(np.isnan(mags_obs[bands])) and np.all(np.isnan(uncs_obs[bands]))
    np.testing.assert_array_equal(mags_obs[[0, 2]], mags[[0, 2]])
    assert np.all(np.isnan(flux[[0, 2]])) and np.all(np.isnan(flux_unc[[0, 2]]))
    np.testing.assert_allclose(flux_unc[bands], f_true / snrs)
    np.testing.assert_allclose(fluxes.mean(axis=0), f_true, rtol=0.05)
    np.testing.assert_allclose(fluxes.std(axis=0), f_true / snrs, rtol=0.05)


def test_make_lowsn_obs_limit():
    mags, uncs = np.array([25.0, 27.0, 26.0, 24.0]), np.full(NBANDS, 0.05)
    bands, snrs = np.array([1]), np.array([2.0])
    f_true = sbi_pp.asinh_mag_to_maggies(27.0, vc.MAG_FLOOR)
    _, _, flux, flux_unc = vc.make_lowsn_obs(mags, uncs, bands, snrs, 'limit', np.random.default_rng(0))
    assert flux[1] == 0.0
    np.testing.assert_allclose(flux_unc[1], f_true / 2.0)


def test_censor_undetected_threshold():
    flux = np.array([np.nan, 1.9, 2.0, -0.5, 5.0])
    flux_unc = np.array([np.nan, 1.0, 1.0, 1.0, 1.0])
    out = vc.censor_undetected(flux, flux_unc, 2.0)
    np.testing.assert_array_equal(out, [np.nan, 0.0, 2.0, 0.0, 5.0])


def test_censor_undetected_pure():
    flux, flux_unc = np.array([1.0, 3.0]), np.array([1.0, 1.0])
    vc.censor_undetected(flux, flux_unc, 2.0)
    np.testing.assert_array_equal(flux, [1.0, 3.0])


def test_lowsn_best_fit_uses_lowsn_band():
    # rows 0 and 1 match band 0 equally; only row 1 is faint in the low-s/n band 1
    y_train = np.array([[25.0, 24.0, 26.0, 26.0],
                        [25.0, 30.0, 26.0, 26.0],
                        [28.0, 30.0, 26.0, 26.0]])
    y_train = np.hstack([y_train, np.full_like(y_train, 0.05)])
    mags_obs = np.array([25.0, np.nan, 26.0, 26.0])
    uncs_obs = np.array([0.05, np.nan, 0.05, 0.05])
    flux = np.array([np.nan, 0.0, np.nan, np.nan])
    flux_unc = np.array([np.nan, sbi_pp.asinh_mag_to_maggies(28.0, vc.MAG_FLOOR), np.nan, np.nan])
    best = vc.lowsn_best_fit(y_train, mags_obs, uncs_obs, flux, flux_unc)
    np.testing.assert_array_equal(best, y_train[1, :NBANDS])
