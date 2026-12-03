'''
===============================================================================
test_run_validation.py
tests for the helpers in run_validation.py
===============================================================================
- test_choose_bands_noisy: one noisy band, no missing band
- test_choose_bands_missing: one missing band, no noisy band
- test_choose_bands_both: one of each, never the same band
- test_make_bad_obs: noisy band gets the inflated uncertainty, missing band becomes nan, others untouched
- test_recording_mc_inputs: captures the inputs mc_posterior used and restores the original afterwards
- test_nn_best_fit: returns the training row with the lowest chi^2 over the valid bands
- test_pad_rows: pads or truncates to a fixed number of rows with nan
- test_fixed_draws_timeout_keeps_full_width: a timed-out chain (array([nan])) stores as all-nan (nkeep, ntheta)
- test_fixed_draws_empty_chain_keeps_full_width: an empty chain stores as all-nan (nkeep, ntheta)
- test_fixed_draws_returns_chain_rows: a good chain returns nkeep of its own rows
- test_fixed_draws_timeout_stacks_with_normal_chains: failed and good objects stack into one array

usage:
    python -m pytest tests/
===============================================================================
'''

import numpy as np

import sbi_pp
import run_validation as vt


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


def test_fixed_draws_timeout_keeps_full_width():
    draws = vt.fixed_draws(np.atleast_2d(np.array([np.nan])), 5, 18, np.random.default_rng(0))
    assert draws.shape == (5, 18) and np.all(np.isnan(draws))


def test_fixed_draws_empty_chain_keeps_full_width():
    draws = vt.fixed_draws(np.empty((0, 18)), 5, 18, np.random.default_rng(0))
    assert draws.shape == (5, 18) and np.all(np.isnan(draws))


def test_fixed_draws_returns_chain_rows():
    chain = np.arange(30.0).reshape(10, 3)
    draws = vt.fixed_draws(chain, 4, 3, np.random.default_rng(0))
    assert draws.shape == (4, 3)
    assert all(any(np.array_equal(row, cc) for cc in chain) for row in draws)


def test_fixed_draws_timeout_stacks_with_normal_chains():
    rng = np.random.default_rng(0)
    rows = [vt.fixed_draws(np.atleast_2d(np.array([np.nan])), 5, 18, rng),
            vt.fixed_draws(np.zeros((10, 18)), 5, 18, rng)]
    assert np.array(rows).shape == (2, 5, 18)
