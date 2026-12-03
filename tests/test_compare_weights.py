'''
===============================================================================
test_compare_weights.py
tests for the estimator comparison in compare_weights.py
===============================================================================
- test_mixture_equal_weights_is_mean: equal weights give the log of the mean density
- test_mixture_dominant_weight_picks_component: one dominant weight returns that component
- test_ess_limits: equal weights give m; one dominant weight gives 1
- test_weighted_rank_limits: truth above or below every sample gives rank 1 or 0
- test_weighted_median: equal weights give the sample median; a dominant weight gives its sample
- test_make_noisy_obs_adds_matching_noise: extra noise brings the scatter to the new uncertainty
- test_component_logprob_matches_sbi: leakage-corrected log probs match sbi's log_prob
- test_draw_inputs_noisy_touches_only_noisy_bands: other bands keep their observed values
- test_draw_resampled_inputs_follow_density: resampled noisy draws move to the density peak
- test_equal_weight_samples_dominant: a dominant component supplies every plotted sample
- test_draw_inputs_missing_gives_finite_weights: missing-band weights are finite

usage:
    python -m pytest tests/
===============================================================================
'''
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import compare_weights as cw
import sbi_pp

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
NBANDS = 4


@pytest.fixture(autouse=True)
def seed_everything():
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.fixture(scope='module')
def legacy():
    data = np.load(os.path.join(DATA_DIR, 'legacy_sbi021.npz'))
    posterior = sbi_pp.load_posterior(os.path.join(DATA_DIR, 'legacy_sbi021.pt'), data['x_train'],
                                      data['y_train'], 8, 2, device='cpu')
    flat = lambda flux: np.full_like(np.asarray(flux, dtype=float), 0.05)
    sbi_params = dict(y_train=data['y_train'], hatp_x_y=posterior,
                      toynoise_meds_sigs=flat, toynoise_stds_sigs=flat)
    return dict(x_train=data['x_train'], y_train=data['y_train'], posterior=posterior,
                sbi_params=sbi_params)


def test_mixture_equal_weights_is_mean():
    log_comp = np.log([0.1, 0.3, 0.8])
    assert np.isclose(cw.mixture_logprob(log_comp, np.zeros(3)), np.log(0.4))


def test_mixture_dominant_weight_picks_component():
    log_comp = np.log([0.1, 0.3, 0.8])
    assert np.isclose(cw.mixture_logprob(log_comp, np.array([0.0, 500.0, 0.0])), np.log(0.3))


def test_ess_limits():
    assert np.isclose(cw.effective_sample_size(np.zeros(50)), 50)
    assert np.isclose(cw.effective_sample_size(np.array([0.0, -1e3, -1e3])), 1)


def test_weighted_rank_limits():
    samples = np.random.normal(size=(100, 2))
    ranks = cw.weighted_rank(samples, np.zeros(100), np.array([10.0, -10.0]))
    np.testing.assert_allclose(ranks, [1.0, 0.0])


def test_weighted_median():
    samples = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    np.testing.assert_allclose(cw.weighted_median(samples, np.zeros(5)), [3.0])
    log_w = np.array([0.0, 0.0, 0.0, 0.0, 50.0])
    np.testing.assert_allclose(cw.weighted_median(samples, log_w), [5.0])


def test_make_noisy_obs_adds_matching_noise():
    rng = np.random.default_rng(0)
    flat = lambda flux: np.full_like(flux, 0.05)
    mags, uncs = np.full(NBANDS, 25.0), np.full(NBANDS, 0.05)
    draws = np.array([cw.make_noisy_obs(mags, uncs, np.array([1]), 5.0, flat, rng)[0]
                      for _ in range(4000)])
    _, new_uncs = cw.make_noisy_obs(mags, uncs, np.array([1]), 5.0, flat, rng)
    assert np.isclose(new_uncs[1], 0.25)
    np.testing.assert_array_equal(draws[:, [0, 2, 3]], 25.0)
    # observed scatter = sqrt(sig_new^2 - sig_old^2), since mags here are noiseless
    assert np.isclose(draws[:, 1].std(), np.sqrt(0.25 ** 2 - 0.05 ** 2), rtol=0.05)


def test_component_logprob_matches_sbi(legacy):
    theta = legacy['x_train'][0]
    inputs = legacy['y_train'][:3]
    ours = cw.component_logprob(legacy['posterior'], theta, inputs, nleak=5000)
    ref = [legacy['posterior'].log_prob(torch.as_tensor(theta[None], dtype=torch.float32),
                                        x=torch.as_tensor(xx, dtype=torch.float32)).item()
           for xx in inputs]
    np.testing.assert_allclose(ours, ref, atol=0.05)


def test_draw_inputs_noisy_touches_only_noisy_bands(legacy):
    mags, uncs = legacy['y_train'][1, :NBANDS].copy(), np.full(NBANDS, 0.05)
    uncs[2] = 0.5
    inputs, log_w, _ = cw.draw_inputs(mags, uncs, np.array([2]), 'noisy', 20, legacy['sbi_params'],
                                      lambda xx: np.zeros(len(xx)))
    others = [0, 1, 3]
    np.testing.assert_array_equal(inputs[:, others], np.broadcast_to(mags[others], (20, 3)))
    assert np.all(inputs[:, NBANDS + 2] == 0.05)
    assert inputs[:, 2].std() > 0


def test_draw_inputs_missing_gives_finite_weights(legacy):
    mags, uncs = cw.make_missing_obs(legacy['y_train'][1, :NBANDS], np.full(NBANDS, 0.05),
                                     np.array([1]))
    inputs, log_w, _ = cw.draw_inputs(mags, uncs, np.array([1]), 'missing', 20, legacy['sbi_params'],
                                      lambda xx: np.zeros(len(xx)))
    assert np.all(np.isfinite(inputs))
    assert np.all(np.isfinite(log_w))


def test_draw_resampled_inputs_follow_density(legacy):
    band2 = legacy['y_train'][:, 2]
    row = int(np.argmin(np.abs(band2 - np.median(band2))))
    mags, uncs = legacy['y_train'][row, :NBANDS].copy(), np.full(NBANDS, 0.05)
    uncs[2] = 0.5
    peak = mags[2] + 0.4
    inputs, n_unique = cw.draw_resampled_inputs(mags, uncs, np.array([2]), 50, 5000, legacy['sbi_params'],
                                                lambda xx: -0.5 * ((xx[:, 2] - peak) / 0.02) ** 2)
    assert inputs.shape == (50, 2 * NBANDS)
    assert abs(np.median(inputs[:, 2]) - peak) < 0.05
    assert 1 <= n_unique <= 50


def test_equal_weight_samples_dominant():
    samples = np.stack([np.zeros((10, 2)), np.ones((10, 2))])
    out = cw.equal_weight_samples(samples, np.array([0.0, 100.0]), 30, np.random.default_rng(0))
    assert out.shape == (30, 2)
    np.testing.assert_array_equal(out, 1.0)
