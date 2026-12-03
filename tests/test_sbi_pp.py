'''
===============================================================================
test_sbi_pp.py
regression tests for model loading and every sbi++ branch under current sbi
===============================================================================
- test_upgrade_state_dict_*: legacy keys gain the "net." prefix; current keys pass through
- test_load_posterior_matches_sbi021_reference: a checkpoint trained with sbi 0.21.0
  reproduces the log probs recorded under sbi 0.21.0
- test_load_posterior_rejects_wrong_architecture: a mismatched architecture raises
- assert_success (helper): a full finite chain with use_res = 1 and no timeout; the success tests below
  use it, so a regression that always flags failure is caught
- test_clean_obs_uses_baseline: clean photometry takes the baseline branch and succeeds
- test_sbi_missingband_runs: missing band, imputed by one scalar kde draw per slot
- test_missingband_exact_training_match: zero neighbor distance gives finite weights
- test_nan_uncertainty_is_missing: a finite mag with nan uncertainty is imputed
- test_one_noisy_band: the noisy-band limits keep one entry per band
- test_noisy_band_outside_training_range_finishes: noise draws never stall
- test_missing_and_noisy_nn_fallback_flags_failure: failed neighbor search returns use_res=0
- test_missingband_fallback_uses_nearest_rows: a failed neighbor search keeps the 100 lowest-chi^2 rows
- test_baseline_timeout_sets_use_res_zero: a sampling timeout is flagged as unusable
- test_sampling_error_propagates: non-timeout errors are raised, not swallowed
- test_draw_posterior_batch_shape_and_support: batched draws have shape (n, nsamples, ntheta), inside the prior
- test_draw_posterior_batch_matches_single: batched and one-at-a-time draws agree in mean and spread
- test_draw_posterior_batch_timeout_drops_unfinished: inputs unfinished at the time limit are flagged
- test_draw_posterior_batch_slow_input_does_not_block: one input with no draws inside the prior
  does not stop the others
- test_mc_posterior_redraws_unfinished_inputs: inputs that time out are replaced by new draws
- test_mc_posterior_uses_one_batch: without a timeout, all mc inputs go through one batched call
- test_draw_noisy_pool_respects_limits: pool rows vary only noisy bands, inside the limits
- test_resample_by_density_follows_density: zero-density candidates are never picked
- test_mcnoise_joint_draws_follow_density: with log_mag_density, noisy draws move to the density peak
- test_mcnoise_joint_runs: the joint branch returns a full chain
- test_draw_missing_pool_returns_kde_logpdf: filled bands come with their summed kde log density
- test_missing_and_noisy_joint_divides_out_proposal: with log_mag_density, missing draws follow
  p(x*) rather than p(x*) times the kde, and noisy draws move to the density peak
- test_missing_and_noisy_joint_runs: the joint branch returns a full chain
- test_mag_density_recovers_gaussian: the flow fits a known gaussian density
- test_import_from_thread: importing the module installs no signal handler
- test_seeded_runs_identical: seeding numpy and torch makes sbi_pp reproducible
- test_mc_posterior_passes_time_limits: each input gets tmax_per_obj, the batch the time left in tmax_all
- test_mc_posterior_stuck_input_is_replaced: an input with no draws inside the prior is dropped after
  about tmax_per_obj and replaced; the object neither times out nor loses an input
- test_mc_posterior_respects_tmax_all: with every input stuck, the run stops near tmax_all and flags it
- test_mc_posterior_complete_batch_past_tmax_all_is_not_timeout: a batch that finishes every input
  after tmax_all is not flagged as a timeout
- test_mcnoise_joint_low_ess_flags_failure: a degenerate joint pool gives use_res = 0
- test_missing_and_noisy_joint_low_ess_flags_failure: same for missing and noisy bands together
- test_weighted_draw_inputs_ess_threshold: the ess check follows min_ess, default MIN_ESS
- test_weighted_draw_inputs_ignores_invalid_weights: nan and +/-inf log weights get zero weight;
  those rows are never drawn, and the ess counts only the valid rows
- test_weighted_draw_inputs_all_invalid_flags_failure: with no valid weight, draws still come back
  (uniform over the pool) and the ess check fails
- test_resample_by_density_ignores_invalid: nan and inf log densities are never picked
- test_mcnoise_joint_nan_density_runs: a density that returns nan for some rows does not crash
- test_draw_truncated_noise_degenerate_limits: a band with equal lower and upper limits returns that value
- test_noisy_sig_boundary: an uncertainty exactly noisy_sig sigma above the toy model is noisy, below is not
- test_inf_magnitude_is_missing: an infinite magnitude is treated as a missing band
- test_noisy_limits_fallback_flags_failure: a failed limit search inside the training range gives
  use_res = use_res_noisy = 0 and still a full chain
- test_mc_timeout_flags_failure: a timeout in the mc step gives use_res = 0 in every sbi++ branch
- test_missing_and_noisy_fills_sub_flags: the combined branch reports use_res_missing, use_res_noisy,
  nsamp_missing and nsamp_noisy, on success and on a failed neighbor search
- test_use_res_flags_are_int: every use_res flag is a python int, in every branch
- test_baseline_timeout_returns_array: the baseline returns a nan array on timeout, like the other branches
- test_draw_truncated_noise_stays_inside_limits: draws stay inside the limits, even with loc outside
- test_redraw_noisy_bands_copies_and_sets_uncertainty: only noisy bands change, the input is not mutated

usage:
    python -m pytest tests/
===============================================================================
'''
import importlib, os, threading, time
import numpy as np
import pytest
import torch
from scipy import stats
from sbi.inference import DirectPosterior
from sbi.utils import BoxUniform

import sbi_pp

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
LEGACY_PT = os.path.join(DATA_DIR, 'legacy_sbi021.pt')
LEGACY_NPZ = os.path.join(DATA_DIR, 'legacy_sbi021.npz')
NHIDDEN, NBLOCKS, NBANDS, NPARAM = 8, 2, 4, 2
RUN_PARAMS = dict(nmc=3, nposterior=5, np_baseline=5, ini_chi2=5, max_chi2=500,
                  noisy_sig=3, tmax_per_obj=60, tmax_all=5, verbose=False)
CLEAN_UNC = 0.05
# the 300-row fixture has ~10 training seds within chi^2 500 of an observation; the neighbor search needs 30
NEIGHBOR_CHI2 = 5000
NOISY_UNC = 0.5


@pytest.fixture(autouse=True)
def seed_everything():
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.fixture(scope='module')
def legacy():
    data = np.load(LEGACY_NPZ)
    posterior = sbi_pp.load_posterior(anpe_fname=LEGACY_PT, x_train=data['x_train'],
                                      y_train=data['y_train'], nhidden=NHIDDEN,
                                      nblocks=NBLOCKS, device='cpu')
    return dict(x_train=data['x_train'], y_train=data['y_train'],
                ref_logprob=data['ref_logprob'], posterior=posterior)


def flat_noise(flux):
    return np.full_like(np.asarray(flux, dtype=float), CLEAN_UNC)


def make_sbi_params(legacy, posterior=None):
    return dict(y_train=legacy['y_train'],
                hatp_x_y=legacy['posterior'] if posterior is None else posterior,
                toynoise_meds_sigs=flat_noise, toynoise_stds_sigs=flat_noise)


def make_obs(legacy, row=1, offset=0.01):
    return dict(mags=legacy['y_train'][row, :NBANDS] + offset,
                mags_unc=np.full(NBANDS, CLEAN_UNC))


def run(legacy, obs, posterior=None, **overrides):
    return sbi_pp.sbi_pp(obs=obs, run_params=dict(RUN_PARAMS, **overrides),
                         sbi_params=make_sbi_params(legacy, posterior))


def assert_full_chain(chain):
    assert chain.shape == (RUN_PARAMS['nmc'] * RUN_PARAMS['nposterior'], NPARAM)
    assert np.all(np.isfinite(chain))


def assert_success(chain, flags):
    assert_full_chain(chain)
    assert flags['use_res'] == 1 and not flags['timeout']


def test_upgrade_state_dict_adds_prefix():
    legacy_state = {'_transform.a': 1, '_embedding_net.b': 2}
    assert sbi_pp.upgrade_state_dict(legacy_state) == {'net._transform.a': 1,
                                                       'net._embedding_net.b': 2}


def test_upgrade_state_dict_passes_current_through():
    current_state = {'net._transform.a': 1}
    assert sbi_pp.upgrade_state_dict(current_state) == current_state


def test_load_posterior_matches_sbi021_reference(legacy):
    theta = torch.as_tensor(legacy['x_train'][:5], dtype=torch.float32)
    x_obs = torch.as_tensor(legacy['y_train'][0], dtype=torch.float32)
    # norm_posterior=False skips the monte carlo leakage correction
    logprob = legacy['posterior'].log_prob(theta, x=x_obs, norm_posterior=False)
    np.testing.assert_allclose(logprob.numpy(), legacy['ref_logprob'], rtol=0, atol=1e-5)


def test_load_posterior_rejects_wrong_architecture(legacy):
    with pytest.raises(RuntimeError):
        sbi_pp.load_posterior(anpe_fname=LEGACY_PT, x_train=legacy['x_train'],
                              y_train=legacy['y_train'], nhidden=NHIDDEN + 1, nblocks=NBLOCKS)


def test_sbi_missingband_runs(legacy):
    obs = make_obs(legacy)
    obs['mags'][1] = np.nan
    obs['mags_unc'][1] = np.nan
    chain, _, flags = run(legacy, obs, max_chi2=NEIGHBOR_CHI2)
    assert flags['missing_data'] and not flags['noisy_data']
    assert_success(chain, flags)


def test_clean_obs_uses_baseline(legacy):
    chain, _, flags = run(legacy, make_obs(legacy))
    assert not flags['missing_data'] and not flags['noisy_data']
    assert flags['use_res'] == 1 and not flags['timeout']
    assert chain.shape == (RUN_PARAMS['np_baseline'], NPARAM) and np.all(np.isfinite(chain))


@pytest.mark.parametrize('key, delta', [('mags', 1), ('mags', -1), ('mags_unc', 1)])
def test_band_count_mismatch_raises(legacy, key, delta):
    obs = make_obs(legacy)
    obs[key] = np.resize(obs[key], NBANDS + delta)
    with pytest.raises(ValueError, match=f'{NBANDS + delta} values.*trained on {NBANDS} bands'):
        run(legacy, obs)


def test_missingband_exact_training_match(legacy):
    obs = make_obs(legacy, offset=0.0)
    obs['mags'][1] = np.nan
    obs['mags_unc'][1] = np.nan
    chain, _, flags = run(legacy, obs, max_chi2=NEIGHBOR_CHI2)
    assert_success(chain, flags)


def test_nan_uncertainty_is_missing(legacy):
    obs = make_obs(legacy)
    obs['mags_unc'][2] = np.nan
    chain, obs_out, flags = run(legacy, obs, max_chi2=NEIGHBOR_CHI2)
    assert flags['missing_data']
    assert obs_out['missing_mask'][2]
    assert_success(chain, flags)


def test_one_noisy_band(legacy):
    obs = make_obs(legacy)
    obs['mags_unc'][2] = NOISY_UNC
    chain, _, flags = run(legacy, obs)
    assert flags['noisy_data'] and not flags['missing_data']
    assert_success(chain, flags)


def test_noisy_band_outside_training_range_finishes(legacy):
    obs = make_obs(legacy)
    obs['mags'][2] = legacy['y_train'][:, 2].max() + 5.0
    obs['mags_unc'][2] = NOISY_UNC
    chain, _, flags = run(legacy, obs, tmax_all=0.1)
    assert flags['nsamp_noisy'] == RUN_PARAMS['nmc']
    assert flags['use_res'] == 0
    assert_full_chain(chain)


def test_missing_and_noisy_nn_fallback_flags_failure(legacy):
    obs = make_obs(legacy)
    obs['mags'][1] = np.nan
    obs['mags_unc'][1] = np.nan
    obs['mags_unc'][2] = NOISY_UNC
    chain, _, flags = run(legacy, obs, ini_chi2=1e-6, max_chi2=1e-5)
    assert flags['missing_data'] and flags['noisy_data']
    assert flags['use_res'] == 0
    assert_full_chain(chain)


def missing_and_noisy_obs(legacy):
    obs = make_obs(legacy)
    obs['mags'][1] = np.nan
    obs['mags_unc'][1] = np.nan
    obs['mags_unc'][2] = NOISY_UNC
    return obs


def test_missing_and_noisy_fills_sub_flags(legacy):
    _, _, flags = run(legacy, missing_and_noisy_obs(legacy), max_chi2=NEIGHBOR_CHI2)
    assert flags['use_res'] == 1 and flags['use_res_missing'] == 1 and flags['use_res_noisy'] == 1
    assert flags['nsamp_missing'] == flags['nsamp_noisy'] == RUN_PARAMS['nmc']
    _, _, flags = run(legacy, missing_and_noisy_obs(legacy), ini_chi2=1e-6, max_chi2=1e-5)
    assert flags['use_res'] == 0 and flags['use_res_missing'] == 0 and flags['use_res_noisy'] == 0


def branch_obs(legacy, branch):
    obs = make_obs(legacy)
    if branch in ('missing', 'both'):
        obs['mags'][1] = np.nan
        obs['mags_unc'][1] = np.nan
    if branch in ('noisy', 'both'):
        obs['mags_unc'][2] = NOISY_UNC
    return obs


@pytest.mark.parametrize('branch', ['missing', 'noisy', 'both'])
def test_mc_timeout_flags_failure(legacy, monkeypatch, branch):
    def timed_out(draw_inputs, hatp_x_y, run_params):
        xs = draw_inputs(2)
        return [np.zeros((run_params['nposterior'], NPARAM))] * 2, xs, True, 2
    monkeypatch.setattr(sbi_pp, 'mc_posterior', timed_out)
    chain, _, flags = run(legacy, branch_obs(legacy, branch), max_chi2=NEIGHBOR_CHI2)
    assert flags['timeout'] and flags['use_res'] == 0
    assert chain.shape == (2 * RUN_PARAMS['nposterior'], NPARAM)


@pytest.mark.parametrize('branch', ['clean', 'missing', 'noisy', 'both'])
def test_use_res_flags_are_int(legacy, branch):
    _, _, flags = run(legacy, branch_obs(legacy, branch), max_chi2=NEIGHBOR_CHI2)
    for key in ['use_res', 'use_res_missing', 'use_res_noisy']:
        assert type(flags[key]) is int, (key, type(flags[key]))


def test_noisy_sig_boundary(legacy):
    # meds and stds of 0.25 are exact in binary, so 1.0 sits exactly at (1.0 - 0.25) / 0.25 = 3 sigma
    sbi_params = make_sbi_params(legacy)
    sbi_params['toynoise_meds_sigs'] = sbi_params['toynoise_stds_sigs'] = lambda flux: np.full_like(
        np.asarray(flux, dtype=float), 0.25)
    for unc, noisy in [(1.0, True), (0.99, False)]:
        obs = make_obs(legacy)
        obs['mags_unc'][2] = unc
        _, obs_out, flags = sbi_pp.sbi_pp(obs=obs, run_params=dict(RUN_PARAMS, noisy_sig=3),
                                          sbi_params=sbi_params)
        assert obs_out['noisy_mask'][2] == noisy and flags['noisy_data'] == noisy


def test_inf_magnitude_is_missing(legacy):
    obs = make_obs(legacy)
    obs['mags'][1] = np.inf
    chain, obs_out, flags = run(legacy, obs, max_chi2=NEIGHBOR_CHI2)
    assert flags['missing_data'] and obs_out['missing_mask'][1]
    assert_success(chain, flags)


def test_noisy_limits_fallback_flags_failure(legacy):
    # row 0, unlike row 1, is inside the training range in band 2
    obs = make_obs(legacy, row=0, offset=0.0)
    obs['mags_unc'][2] = NOISY_UNC
    assert legacy['y_train'][:, 2].min() < obs['mags'][2] < legacy['y_train'][:, 2].max()
    chain, _, flags = run(legacy, obs, ini_chi2=1e-6, max_chi2=1e-5)
    assert flags['noisy_data'] and flags['use_res'] == 0 and flags['use_res_noisy'] == 0
    assert_full_chain(chain)


def test_missingband_fallback_uses_nearest_rows(legacy):
    y_train = legacy['y_train']
    obs_row = y_train[250]
    obs = dict(mags_sbi=obs_row[:NBANDS].copy(), mags_unc_sbi=np.full(NBANDS, CLEAN_UNC),
               missing_mask=np.array([False, True, False, False]))
    obs['mags_sbi'][1] = np.nan
    run_params = dict(RUN_PARAMS, ini_chi2=1e-6, max_chi2=1e-5)
    kdes, use_res = sbi_pp.gauss_approx_missingband(obs, run_params, dict(y_train=y_train))
    valid_idx = [0, 2, 3]
    chi2 = sbi_pp.chi2dof(y_train[:, valid_idx], obs['mags_sbi'][valid_idx],
                          obs['mags_unc_sbi'][valid_idx])
    nearest = np.argsort(chi2)[:100]
    assert not use_res
    np.testing.assert_array_equal(np.sort(kdes[0].dataset[0]), np.sort(y_train[nearest, 1]))


def test_baseline_timeout_sets_use_res_zero(legacy):
    # a prior box far from the posterior mass rejects every draw
    unreachable = BoxUniform(low=torch.full((NPARAM,), 100.0), high=torch.full((NPARAM,), 101.0))
    posterior = DirectPosterior(legacy['posterior'].posterior_estimator, unreachable)
    chain, _, flags = run(legacy, make_obs(legacy), posterior=posterior, tmax_per_obj=1)
    assert flags['timeout']
    assert flags['use_res'] == 0
    assert np.all(np.isnan(chain))


def test_baseline_timeout_returns_array(legacy):
    unreachable = BoxUniform(low=torch.full((NPARAM,), 100.0), high=torch.full((NPARAM,), 101.0))
    posterior = DirectPosterior(legacy['posterior'].posterior_estimator, unreachable)
    chain, _, _ = run(legacy, make_obs(legacy), posterior=posterior, tmax_per_obj=1)
    assert isinstance(chain, np.ndarray)


def test_sampling_error_propagates(legacy, monkeypatch):
    def broken_sample(*args, **kwargs):
        raise ValueError('broken sampler')
    posterior = DirectPosterior(legacy['posterior'].posterior_estimator, legacy['posterior'].prior)
    monkeypatch.setattr(posterior, 'sample', broken_sample)
    with pytest.raises(ValueError, match='broken sampler'):
        run(legacy, make_obs(legacy), posterior=posterior)


def noisy_obs_for_mcnoise(legacy):
    # a row mid-range in band 2, so the truncation alone does not shift the draws
    band2 = legacy['y_train'][:, 2]
    obs = make_obs(legacy, row=int(np.argmin(np.abs(band2 - np.median(band2)))))
    obs['mags_unc'][2] = NOISY_UNC
    obs['mags_sbi'], obs['mags_unc_sbi'] = obs['mags'], obs['mags_unc']
    obs['missing_mask'] = np.zeros(NBANDS, dtype=bool)
    obs['noisy_mask'] = np.array([False, False, True, False])
    return obs


def batch_recorder(seen):
    def record(hatp_x_y, xs, nsamples, tmax, **kwargs):
        seen.extend(np.copy(xs))
        return np.zeros((len(xs), nsamples, NPARAM)), np.ones(len(xs), dtype=bool)
    return record


def test_draw_posterior_batch_shape_and_support(legacy):
    xs = legacy['y_train'][:3]
    thetas, done = sbi_pp.draw_posterior_batch(legacy['posterior'], xs, 40, 60)
    assert done.all() and thetas.shape == (3, 40, NPARAM)
    lows, highs = legacy['x_train'].min(axis=0), legacy['x_train'].max(axis=0)
    assert np.all((thetas >= lows) & (thetas <= highs))


def test_draw_posterior_batch_matches_single(legacy):
    xs = legacy['y_train'][[1, 7]]
    thetas, _ = sbi_pp.draw_posterior_batch(legacy['posterior'], xs, 4000, 60)
    for ii, xx in enumerate(xs):
        single = sbi_pp.draw_posterior(legacy['posterior'], xx, 4000, 60)
        scale = single.std(axis=0)
        np.testing.assert_allclose(thetas[ii].mean(axis=0), single.mean(axis=0), atol=0.1 * scale.max())
        np.testing.assert_allclose(thetas[ii].std(axis=0), scale, rtol=0.1)


def test_draw_posterior_batch_timeout_drops_unfinished(legacy):
    # 5000 draws for 50 inputs need several rounds; a zero time limit stops after the first
    thetas, done = sbi_pp.draw_posterior_batch(legacy['posterior'], legacy['y_train'][:50], 5000, 0.0)
    assert not done.any() and thetas.shape == (0, 5000, NPARAM)


def test_draw_posterior_batch_slow_input_does_not_block(legacy, monkeypatch):
    # an input whose draws never land in the prior must not stop the others from finishing
    posterior = legacy['posterior']
    real_sample = posterior.sample_batched

    def leaky(sample_shape, x, **kwargs):
        theta = real_sample(sample_shape, x=x, **kwargs)
        theta[:, 0] = 1e6
        return theta
    monkeypatch.setattr(posterior, 'sample_batched', leaky)
    thetas, done = sbi_pp.draw_posterior_batch(posterior, legacy['y_train'][:4], 20, 2.0)
    np.testing.assert_array_equal(done, [False, True, True, True])
    assert thetas.shape == (3, 20, NPARAM)


def test_mc_posterior_redraws_unfinished_inputs(legacy, monkeypatch):
    calls = []

    def half_done(hatp_x_y, xs, nsamples, tmax, **kwargs):
        calls.append(len(xs))
        done = np.arange(len(xs)) % 2 == 0 if len(calls) == 1 else np.ones(len(xs), dtype=bool)
        return np.zeros((done.sum(), nsamples, NPARAM)), done
    monkeypatch.setattr(sbi_pp, 'draw_posterior_batch', half_done)
    draw_inputs = lambda nn: np.tile(legacy['y_train'][1], (nn, 1))
    run_params = dict(RUN_PARAMS, nmc=6)
    ave_theta, inputs, timeout_flag, cnt = sbi_pp.mc_posterior(draw_inputs, legacy['posterior'], run_params)
    assert calls == [6, 3]
    assert cnt == 6 and len(ave_theta) == 6 and inputs.shape == (6, 2 * NBANDS) and not timeout_flag


def test_mc_posterior_uses_one_batch(legacy, monkeypatch):
    seen = []
    monkeypatch.setattr(sbi_pp, 'draw_posterior_batch', batch_recorder(seen))
    ave_theta, _, _, cnt = sbi_pp.mc_posterior(lambda nn: np.tile(legacy['y_train'][1], (nn, 1)),
                                               legacy['posterior'], RUN_PARAMS)
    assert cnt == RUN_PARAMS['nmc'] and len(seen) == RUN_PARAMS['nmc']
    assert ave_theta[0].shape == (RUN_PARAMS['nposterior'], NPARAM)


def test_draw_noisy_pool_respects_limits(legacy):
    obs = noisy_obs_for_mcnoise(legacy)
    observed = np.concatenate([obs['mags'], obs['mags_unc']])
    lims = [np.array([obs['mags'][2] - 0.3]), np.array([obs['mags'][2] + 0.2])]
    pool = sbi_pp.draw_noisy_pool(observed, np.array([2]), NBANDS, obs['mags'][[2]], np.array([NOISY_UNC]),
                                  lims, 500, make_sbi_params(legacy), RUN_PARAMS)
    assert pool.shape == (500, 2 * NBANDS)
    assert np.all((pool[:, 2] > lims[0][0]) & (pool[:, 2] < lims[1][0]))
    np.testing.assert_array_equal(pool[:, [0, 1, 3]], np.broadcast_to(obs['mags'][[0, 1, 3]], (500, 3)))
    np.testing.assert_allclose(pool[:, NBANDS + 2], CLEAN_UNC)


def test_resample_by_density_follows_density():
    pool = np.arange(100, dtype=float)[:, None]
    log_density = np.where(pool[:, 0] < 50, 0.0, -1e9)
    picks = sbi_pp.resample_by_density(pool, log_density, 200)
    assert picks.shape == (200, 1)
    assert np.all(picks[:, 0] < 50)


def test_mcnoise_joint_draws_follow_density(legacy, monkeypatch):
    obs = noisy_obs_for_mcnoise(legacy)
    peak = obs['mags'][2] + 0.4
    seen = []

    monkeypatch.setattr(sbi_pp, 'draw_posterior_batch', batch_recorder(seen))
    sbi_params = make_sbi_params(legacy)
    sbi_params['log_mag_density'] = lambda mags: -0.5 * ((mags[:, 2] - peak) / 0.02) ** 2
    sbi_pp.sbi_mcnoise(obs, dict(RUN_PARAMS, nmc=50, max_chi2=5000), sbi_params)
    drawn = np.array(seen)[:, 2]
    assert abs(np.median(drawn) - peak) < 0.05


def test_mcnoise_joint_runs(legacy):
    obs = make_obs(legacy)
    obs['mags_unc'][2] = NOISY_UNC
    sbi_params = make_sbi_params(legacy)
    sbi_params['log_mag_density'] = lambda mags: np.zeros(len(mags))
    chain, _, flags = sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=sbi_params)
    assert flags['noisy_data']
    assert_success(chain, flags)


def test_draw_missing_pool_returns_kde_logpdf(legacy):
    observed = np.concatenate([legacy['y_train'][1, :NBANDS], np.full(NBANDS, CLEAN_UNC)])
    observed[1] = np.nan
    kdes = [stats.gaussian_kde(np.random.normal(25.0, 1.0, 500))]
    pool, log_proposal = sbi_pp.draw_missing_pool(observed, kdes, np.array([1]), NBANDS, 200,
                                                  make_sbi_params(legacy), RUN_PARAMS)
    assert pool.shape == (200, 2 * NBANDS)
    assert np.all(np.isfinite(pool))
    np.testing.assert_allclose(log_proposal, kdes[0].logpdf(pool[:, 1]))
    np.testing.assert_allclose(pool[:, NBANDS + 1], CLEAN_UNC)
    np.testing.assert_array_equal(pool[:, [0, 2, 3]], np.broadcast_to(observed[[0, 2, 3]], (200, 3)))


def test_missing_and_noisy_joint_divides_out_proposal(legacy, monkeypatch):
    obs = noisy_obs_for_mcnoise(legacy)
    obs['mags'][1] = np.nan
    obs['missing_mask'][1] = True
    peak = obs['mags'][2] + 0.4
    # proposal for the missing band is n(0, 1); the density wants n(1, 0.7) there.
    # dividing out the proposal gives mean 1; forgetting it gives the product, mean 0.67
    kde = stats.gaussian_kde(np.random.normal(0.0, 1.0, 20000))
    monkeypatch.setattr(sbi_pp, 'gauss_approx_missingband', lambda *args, **kwargs: ([kde], True))
    seen = []

    monkeypatch.setattr(sbi_pp, 'draw_posterior_batch', batch_recorder(seen))
    sbi_params = make_sbi_params(legacy)
    sbi_params['log_mag_density'] = lambda mags: (-0.5 * ((mags[:, 1] - 1.0) / 0.7) ** 2
                                                  - 0.5 * ((mags[:, 2] - peak) / 0.02) ** 2)
    sbi_pp.sbi_missing_and_noisy(obs, dict(RUN_PARAMS, nmc=400, max_chi2=5000, npool=20000), sbi_params)
    drawn = np.array(seen)
    assert abs(np.mean(drawn[:, 1]) - 1.0) < 0.12
    assert abs(np.median(drawn[:, 2]) - peak) < 0.05


def test_missing_and_noisy_joint_runs(legacy):
    obs = make_obs(legacy)
    obs['mags'][1] = np.nan
    obs['mags_unc'][1] = np.nan
    obs['mags_unc'][2] = NOISY_UNC
    sbi_params = make_sbi_params(legacy)
    sbi_params['log_mag_density'] = lambda mags: np.zeros(len(mags))
    chain, _, flags = sbi_pp.sbi_pp(obs=obs, run_params=dict(RUN_PARAMS, max_chi2=NEIGHBOR_CHI2),
                                    sbi_params=sbi_params)
    assert flags['missing_data'] and flags['noisy_data']
    assert_success(chain, flags)


def test_mag_density_recovers_gaussian():
    rng = np.random.default_rng(0)
    mags = rng.normal([25.0, 26.0], [0.5, 1.0], size=(4000, 2))
    log_density = sbi_pp.train_mag_density(mags, epochs=30)
    points = np.array([[25.0, 26.0], [25.5, 25.0]])
    truth = stats.norm.logpdf(points, [25.0, 26.0], [0.5, 1.0]).sum(axis=1)
    np.testing.assert_allclose(log_density(points), truth, atol=0.15)


def test_import_from_thread():
    errors = []

    def reload_module():
        try:
            importlib.reload(sbi_pp)
        except Exception as err:
            errors.append(err)

    worker = threading.Thread(target=reload_module)
    worker.start()
    worker.join()
    assert errors == []


def test_seeded_runs_identical(legacy):
    obs = make_obs(legacy)
    obs['mags'][1] = np.nan
    obs['mags_unc'][1] = np.nan
    obs['mags_unc'][2] = NOISY_UNC
    chains = []
    for _ in range(2):
        np.random.seed(100)
        torch.manual_seed(100)
        chains.append(run(legacy, {kk: vv.copy() for kk, vv in obs.items()})[0])
    np.testing.assert_array_equal(chains[0], chains[1])


def test_mc_posterior_passes_time_limits(legacy, monkeypatch):
    seen = []

    def record(hatp_x_y, xs, nsamples, tmax, tmax_batch):
        seen.append((len(xs), tmax, tmax_batch))
        return np.zeros((len(xs), nsamples, NPARAM)), np.ones(len(xs), dtype=bool)
    monkeypatch.setattr(sbi_pp, 'draw_posterior_batch', record)
    sbi_pp.mc_posterior(lambda nn: np.tile(legacy['y_train'][1], (nn, 1)), legacy['posterior'],
                        dict(RUN_PARAMS, nmc=7, tmax_per_obj=2.0, tmax_all=1.0))
    assert len(seen) == 1 and seen[0][:2] == (7, 2.0)
    assert 59.0 < seen[0][2] <= 60.0


def leaky_posterior(legacy, monkeypatch, is_stuck):
    # draws of the inputs selected by is_stuck(x) never land inside the prior
    posterior = legacy['posterior']
    real_sample = posterior.sample_batched

    def leaky(sample_shape, x, **kwargs):
        theta = real_sample(sample_shape, x=x, **kwargs)
        theta[:, is_stuck(x)] = 1e6
        return theta
    monkeypatch.setattr(posterior, 'sample_batched', leaky)
    return posterior


def test_mc_posterior_stuck_input_is_replaced(legacy, monkeypatch):
    stuck_value = 99.0
    posterior = leaky_posterior(legacy, monkeypatch, lambda x: x[:, 0] == stuck_value)
    calls = []

    def draw_inputs(nn):
        calls.append(nn)
        xs = np.tile(legacy['y_train'][1], (nn, 1))
        if len(calls) == 1:
            xs[0, 0] = stuck_value
        return xs
    tic = time.time()
    _, _, timeout_flag, cnt = sbi_pp.mc_posterior(draw_inputs, posterior,
                                                  dict(RUN_PARAMS, nmc=5, tmax_per_obj=1.0, tmax_all=0.05))
    assert not timeout_flag and cnt == 5 and calls == [5, 1]
    assert time.time() - tic < 3.0


def test_mc_posterior_respects_tmax_all(legacy, monkeypatch):
    posterior = leaky_posterior(legacy, monkeypatch, lambda x: torch.ones(len(x), dtype=torch.bool))
    tic = time.time()
    ave_theta, inputs, timeout_flag, cnt = sbi_pp.mc_posterior(
        lambda nn: np.tile(legacy['y_train'][1], (nn, 1)), posterior,
        dict(RUN_PARAMS, nmc=3, tmax_per_obj=10.0, tmax_all=0.02))
    assert timeout_flag and cnt == 0 and len(ave_theta) == 0 and inputs.shape == (0, 2 * NBANDS)
    assert time.time() - tic < 2.5


def test_mc_posterior_complete_batch_past_tmax_all_is_not_timeout(legacy, monkeypatch):
    record = batch_recorder([])

    def slow_but_complete(*args, **kwargs):
        time.sleep(1.5)
        return record(*args, **kwargs)

    monkeypatch.setattr(sbi_pp, 'draw_posterior_batch', slow_but_complete)
    ave_theta, _, timeout_flag, cnt = sbi_pp.mc_posterior(
        lambda nn: np.tile(legacy['y_train'][1], (nn, 1)), legacy['posterior'],
        dict(RUN_PARAMS, nmc=3, tmax_all=0.02))
    assert not timeout_flag and cnt == 3 and len(ave_theta) == 3


def degenerate_density(mags):
    # one pool row carries all the weight: the effective sample size is ~1
    log_density = np.full(len(mags), -1e6)
    log_density[0] = 0.0
    return log_density


def test_mcnoise_joint_low_ess_flags_failure(legacy, monkeypatch):
    monkeypatch.setattr(sbi_pp, 'draw_posterior_batch', batch_recorder([]))
    sbi_params = dict(make_sbi_params(legacy), log_mag_density=degenerate_density)
    _, use_res, _, _ = sbi_pp.sbi_mcnoise(noisy_obs_for_mcnoise(legacy), dict(RUN_PARAMS, max_chi2=5000),
                                          sbi_params)
    assert not use_res


def test_missing_and_noisy_joint_low_ess_flags_failure(legacy, monkeypatch):
    monkeypatch.setattr(sbi_pp, 'draw_posterior_batch', batch_recorder([]))
    obs = make_obs(legacy)
    obs['mags'][1] = np.nan
    obs['mags_unc'][2] = NOISY_UNC
    sbi_params = dict(make_sbi_params(legacy), log_mag_density=degenerate_density)
    _, _, flags = sbi_pp.sbi_pp(obs=obs, run_params=dict(RUN_PARAMS, max_chi2=5000), sbi_params=sbi_params)
    assert flags['missing_data'] and flags['noisy_data']
    assert flags['use_res'] == 0


def test_weighted_draw_inputs_ess_threshold():
    pool = np.arange(200, dtype=float)[:, None]
    draw_inputs, ok = sbi_pp.weighted_draw_inputs(pool, np.zeros(200), dict(min_ess=150))
    assert ok and draw_inputs(5).shape == (5, 1)
    _, ok = sbi_pp.weighted_draw_inputs(pool, np.zeros(200), dict(min_ess=250))
    assert not ok
    _, ok = sbi_pp.weighted_draw_inputs(pool, np.zeros(200), {})
    assert ok == (200 >= sbi_pp.MIN_ESS)


def test_weighted_draw_inputs_ignores_invalid_weights():
    pool = np.arange(6, dtype=float)[:, None]
    log_weight = np.array([0.0, np.nan, 0.0, np.inf, -np.inf, 0.0])
    draw_inputs, ok = sbi_pp.weighted_draw_inputs(pool, log_weight, dict(min_ess=3))
    assert ok
    assert set(draw_inputs(500)[:, 0]) == {0.0, 2.0, 5.0}
    _, ok = sbi_pp.weighted_draw_inputs(pool, log_weight, dict(min_ess=3.5))
    assert not ok


def test_weighted_draw_inputs_all_invalid_flags_failure():
    pool = np.arange(4, dtype=float)[:, None]
    draw_inputs, ok = sbi_pp.weighted_draw_inputs(pool, np.full(4, np.nan), dict(min_ess=1))
    assert not ok
    assert set(draw_inputs(400)[:, 0]) == {0.0, 1.0, 2.0, 3.0}


def test_resample_by_density_ignores_invalid():
    pool = np.arange(4, dtype=float)[:, None]
    picks = sbi_pp.resample_by_density(pool, np.array([0.0, np.nan, np.inf, 0.0]), 300)
    assert set(picks[:, 0]) == {0.0, 3.0}


def test_mcnoise_joint_nan_density_runs(legacy):
    obs = make_obs(legacy)
    obs['mags_unc'][2] = NOISY_UNC
    sbi_params = make_sbi_params(legacy)
    sbi_params['log_mag_density'] = lambda mags: np.where(np.arange(len(mags)) % 10 == 0, np.nan, 0.0)
    chain, _, flags = sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=sbi_params)
    assert_success(chain, flags)


def test_draw_truncated_noise_degenerate_limits():
    lims = [np.array([24.0, 20.0]), np.array([24.0, 21.0])]
    draws = sbi_pp.draw_truncated_noise(np.array([24.3, 20.5]), np.array([0.5, 0.1]), lims, size=(500, 2))
    assert np.all(draws[:, 0] == 24.0)
    assert np.all((draws[:, 1] >= 20.0) & (draws[:, 1] <= 21.0)) and np.unique(draws[:, 1]).size == 500


def test_draw_truncated_noise_stays_inside_limits():
    # loc far outside the limits: draws still land inside, without stalling
    lims = [np.array([24.0, 20.0]), np.array([25.0, 21.0])]
    draws = sbi_pp.draw_truncated_noise(np.array([30.0, 20.5]), np.array([0.5, 0.1]), lims, size=(2000, 2))
    assert draws.shape == (2000, 2)
    assert np.all((draws >= lims[0]) & (draws <= lims[1]))
    assert np.mean(draws[:, 0]) > 24.9
    assert abs(np.mean(draws[:, 1]) - 20.5) < 0.01


def test_redraw_noisy_bands_copies_and_sets_uncertainty(legacy):
    pool = np.tile(np.concatenate([legacy['y_train'][1, :NBANDS], np.full(NBANDS, 9.0)]), (300, 1))
    original = pool.copy()
    lims = [np.array([pool[0, 3] - 0.5]), np.array([pool[0, 3] + 0.5])]
    new = sbi_pp.redraw_noisy_bands(pool, np.array([3]), NBANDS, pool[0, [3]], np.array([NOISY_UNC]), lims,
                                    make_sbi_params(legacy), RUN_PARAMS)
    np.testing.assert_array_equal(pool, original)
    np.testing.assert_array_equal(new[:, [0, 1, 2, 4, 5, 6]], original[:, [0, 1, 2, 4, 5, 6]])
    assert np.unique(new[:, 3]).size == 300
    np.testing.assert_allclose(new[:, NBANDS + 3], CLEAN_UNC)
