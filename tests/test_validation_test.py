'''
===============================================================================
test_validation_test.py
tests for the helpers in validation_test.py
===============================================================================
- test_choose_bands_noisy: one noisy band, no missing band
- test_choose_bands_missing: one missing band, no noisy band
- test_choose_bands_both: one of each, never the same band
- test_make_bad_obs: noisy band gets the inflated uncertainty, missing band becomes nan, others untouched
- test_recording_mc_inputs: captures the inputs mc_posterior used and restores the original afterwards
- test_nn_best_fit: returns the training row with the lowest chi^2 over the valid bands
- test_pad_rows: pads or truncates to a fixed number of rows with nan

usage:
    python -m pytest tests/
===============================================================================
'''
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import sbi_pp
import validation_test as vt


def test_choose_bands_noisy():
    noisy, missing = vt.choose_bands(12, 'noisy', np.random.default_rng(0))
    assert len(noisy) == 1 and len(missing) == 0 and 0 <= noisy[0] < 12


def test_choose_bands_missing():
    noisy, missing = vt.choose_bands(12, 'missing', np.random.default_rng(0))
    assert len(noisy) == 0 and len(missing) == 1


def test_choose_bands_both():
    rng = np.random.default_rng(1)
    for _ in range(50):
        noisy, missing = vt.choose_bands(3, 'both', rng)
        assert len(noisy) == 1 and len(missing) == 1 and noisy[0] != missing[0]


def test_make_bad_obs():
    mags, uncs = np.full(4, 25.0), np.full(4, 0.1)
    meds_sigs = lambda mm: np.full(np.shape(mm), 0.1)
    bad_mags, bad_uncs = vt.make_bad_obs(mags, uncs, np.array([1]), np.array([3]), 5.0, meds_sigs,
                                         np.random.default_rng(0))
    np.testing.assert_allclose(bad_uncs[1], 0.5)
    assert bad_mags[1] != 25.0
    assert np.isnan(bad_mags[3]) and np.isnan(bad_uncs[3])
    np.testing.assert_array_equal(bad_mags[[0, 2]], mags[[0, 2]])
    np.testing.assert_array_equal(mags, 25.0)


def test_recording_mc_inputs(monkeypatch):
    original = lambda draw_inputs, hatp_x_y, run_params: ([], draw_inputs(3), False, 3)
    monkeypatch.setattr(sbi_pp, 'mc_posterior', original)
    store = []
    with vt.recording_mc_inputs(store):
        sbi_pp.mc_posterior(lambda nn: np.ones((nn, 2)), None, {})
    assert sbi_pp.mc_posterior is original
    assert len(store) == 1 and store[0].shape == (3, 2)


def test_nn_best_fit():
    y_train = np.array([[20.0, 21.0, 22.0, 0.1, 0.1, 0.1],
                        [25.0, 26.0, 27.0, 0.1, 0.1, 0.1],
                        [25.0, 26.0, 30.0, 0.1, 0.1, 0.1]])
    mags, uncs = np.array([25.1, 26.1, np.nan]), np.array([0.1, 0.1, np.nan])
    np.testing.assert_array_equal(vt.nn_best_fit(y_train, mags, uncs), [25.0, 26.0, 27.0])


def test_pad_rows():
    np.testing.assert_array_equal(vt.pad_rows(np.ones((2, 3)), 4)[2:], np.full((2, 3), np.nan))
    assert vt.pad_rows(np.ones((5, 3)), 4).shape == (4, 3)
    assert vt.pad_rows(np.empty((0, 3)), 2).shape == (2, 3)
