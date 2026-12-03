'''
===============================================================================
test_lowsn.py
tests for low-s/n bands: low s/n fluxes and upper limits, weighted in flux space
===============================================================================
- test_asinh_mag_to_maggies_inverts_asinh_mag: the inverse recovers maggies, negative ones included
- test_log_lowsn_likelihood_peaks_at_observed_flux: the band likelihood peaks where the
  drawn mag maps to the observed flux
- test_log_lowsn_likelihood_zero_flux_prefers_faint: a non-detection favors fainter mags,
  and the log likelihood sums over low-s/n bands
- test_lowsn_band_routes_to_lowsn_branch: a low-s/n band is flagged, never marked noisy, weights the
  draws by its flux likelihood (lowsn_draw_inputs runs), and returns a full chain
- test_lowsn_flux_with_bad_unc_raises: a low-s/n flux whose uncertainty is nan, inf, zero, or negative
  is rejected
- test_lowsn_wrong_length_raises: a low-s/n flux or uncertainty that is a scalar or has the wrong
  number of bands is rejected with the band counts in the message
- test_lowsn_draws_follow_kde_times_likelihood: drawn mags follow the neighbor kde times the
  flux-space likelihood
- test_lowsn_draws_follow_prior_times_likelihood: on a toy training set with a known gaussian
  conditional p, the resampled low-s/n band follows p * L, not p * L^2 (the neighbor search uses
  the low-s/n chi^2, and the pool is reweighted by L; this checks L is not counted twice)
- test_all_bands_lowsn_uses_lowsn_chi2: with no plain band, neighbors come from the low-s/n
  chi^2 alone, and the kde centers on the truth
- test_no_observed_band_raises: an observation with every band missing and none low-s/n is rejected
- test_lowsn_draws_fainter_than_missing: a non-detection moves draws fainter than the
  missing-band treatment
- test_neighbor_search_uses_lowsn_band: neighbors that violate the limit lose kde mass
- test_lowsn_low_ess_flags_failure: a likelihood that contradicts the neighbors gives use_res=0
- test_lowsn_and_noisy_runs: low-s/n and noisy bands together return a full chain
- test_lowsn_missing_and_noisy_runs: a low-s/n band, a missing band, and a noisy band together give a
  full chain with all three flags set
- test_joint_and_lowsn_low_ess_fails_both_flags: with joint weighting and a low-s/n band, one
  pool carries both weights, so a low ess fails both use_res_missing and use_res_noisy
- test_sbi_pp_leaves_caller_obs_unchanged: sbi_pp adds its working keys to the returned obs only,
  and the caller's dict keeps its keys, types and values
- test_finite_mag_in_lowsn_band_raises: a band given both a finite magnitude and a low-s/n flux
  is rejected, not silently treated as a low-s/n flux
- test_lowsn_lists_are_accepted: low-s/n fluxes given as lists run like arrays
- test_lowsn_without_mag_floor_raises: low-s/n bands without sbi_params['mag_floor'] are rejected
- test_lowsn_with_bad_mag_floor_raises: a mag_floor that is none, nan, or not a number is rejected
- test_lowsn_chi2_matches_hand_value: the flux-space chi^2 equals a hand computation
- test_lowsn_draw_inputs_weights_and_ess: resampling keeps only likely rows, and the
  min_ess threshold sets the returned ok flag

low-s/n bands are given as obs['lowsn_flux'] and obs['lowsn_flux_unc'] in maggies,
nan for the other bands; the asinh softening is set by sbi_params['mag_floor'].

usage:
    python -m pytest tests/test_lowsn.py
===============================================================================
'''
import os
import numpy as np
import pytest
import torch
from scipy import stats

import sbi_pp
import validation_lowsn

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
LEGACY_PT = os.path.join(DATA_DIR, 'legacy_sbi021.pt')
LEGACY_NPZ = os.path.join(DATA_DIR, 'legacy_sbi021.npz')
NHIDDEN, NBLOCKS, NBANDS, NPARAM = 8, 2, 4, 2
MAG_FLOOR = 35.0
RUN_PARAMS = dict(nmc=3, nposterior=5, np_baseline=5, ini_chi2=5, max_chi2=500,
                  noisy_sig=3, tmax_per_obj=60, tmax_all=5, verbose=False,
                  npool=4000, min_ess=50)
CLEAN_UNC = 0.05
NOISY_UNC = 0.5
LOWSN_BAND = 1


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
    return dict(y_train=data['y_train'], posterior=posterior)


def flat_noise(flux):
    return np.full_like(np.asarray(flux, dtype=float), CLEAN_UNC)


def make_sbi_params(legacy):
    return dict(y_train=legacy['y_train'], hatp_x_y=legacy['posterior'],
                toynoise_meds_sigs=flat_noise, toynoise_stds_sigs=flat_noise,
                mag_floor=MAG_FLOOR)


def mag_to_maggies_ref(mags):
    '''reference inverse built by interpolating the forward map, independent of sbi_pp'''
    flux_grid = np.linspace(-1e-10, 1e-8, 200001)
    mag_grid, _ = validation_lowsn.asinh_mag(flux_grid, np.ones_like(flux_grid), zp=0.0, floor=MAG_FLOOR)
    order = np.argsort(mag_grid)
    return np.interp(mags, mag_grid[order], flux_grid[order])


def maggies_at(mag):
    return 10 ** (-0.4 * mag)


def lowsn_obs(legacy, row=1, flux=0.0, flux_unc=None):
    '''band LOWSN_BAND carries a flux-space measurement; the others are clean'''
    obs = dict(mags=legacy['y_train'][row, :NBANDS] + 0.01,
               mags_unc=np.full(NBANDS, CLEAN_UNC),
               lowsn_flux=np.full(NBANDS, np.nan),
               lowsn_flux_unc=np.full(NBANDS, np.nan))
    obs['mags'][LOWSN_BAND] = np.nan
    obs['mags_unc'][LOWSN_BAND] = np.nan
    obs['lowsn_flux'][LOWSN_BAND] = flux
    obs['lowsn_flux_unc'][LOWSN_BAND] = maggies_at(28.0) if flux_unc is None else flux_unc
    return obs


def batch_recorder(seen):
    def record(hatp_x_y, xs, nsamples, tmax, **kwargs):
        seen.extend(np.copy(xs))
        return np.zeros((len(xs), nsamples, NPARAM)), np.ones(len(xs), dtype=bool)
    return record


def recorded_draws(legacy, monkeypatch, obs, kde, **overrides):
    '''runs sbi_pp with a fixed neighbor kde; returns the sbi inputs that reached the posterior'''
    seen = []
    monkeypatch.setattr(sbi_pp, 'gauss_approx_missingband', lambda *args, **kwargs: ([kde], True))
    monkeypatch.setattr(sbi_pp, 'draw_posterior_batch', batch_recorder(seen))
    sbi_pp.sbi_pp(obs=obs, run_params=dict(RUN_PARAMS, **overrides), sbi_params=make_sbi_params(legacy))
    return np.array(seen)


def assert_full_chain(chain):
    assert chain.shape == (RUN_PARAMS['nmc'] * RUN_PARAMS['nposterior'], NPARAM)
    assert np.all(np.isfinite(chain))


def test_asinh_mag_to_maggies_inverts_asinh_mag():
    maggies = np.array([-3e-14, 0.0, 1e-15, 1e-12, 1e-9])
    mags, _ = validation_lowsn.asinh_mag(maggies, np.ones_like(maggies), zp=0.0, floor=MAG_FLOOR)
    recovered = sbi_pp.asinh_mag_to_maggies(mags, mag_floor=MAG_FLOOR)
    np.testing.assert_allclose(recovered, maggies, rtol=1e-8, atol=1e-20)


def test_log_lowsn_likelihood_peaks_at_observed_flux():
    mag_grid = np.linspace(24.0, 30.0, 601)
    mags = np.tile([22.0, 0.0, 22.0, 22.0], (len(mag_grid), 1))
    mags[:, LOWSN_BAND] = mag_grid
    flux_obs = np.array([np.nan, maggies_at(26.0), np.nan, np.nan])
    flux_unc = np.array([np.nan, maggies_at(28.0), np.nan, np.nan])
    loglike = sbi_pp.log_lowsn_likelihood(mags, flux_obs, flux_unc, mag_floor=MAG_FLOOR)
    assert loglike.shape == (len(mag_grid),)
    assert abs(mag_grid[np.argmax(loglike)] - 26.0) < 0.02


def test_log_lowsn_likelihood_zero_flux_prefers_faint():
    mags = np.array([[22.0, 24.0, 22.0, 24.0],
                     [22.0, 27.0, 22.0, 27.0],
                     [22.0, 30.0, 22.0, 30.0]])
    flux_obs = np.array([np.nan, 0.0, np.nan, 0.0])
    flux_unc = np.array([np.nan, maggies_at(28.0), np.nan, maggies_at(28.0)])
    loglike = sbi_pp.log_lowsn_likelihood(mags, flux_obs, flux_unc, mag_floor=MAG_FLOOR)
    assert np.all(np.diff(loglike) > 0)
    per_band = [sbi_pp.log_lowsn_likelihood(mags, np.where(np.arange(NBANDS) == jj, flux_obs, np.nan),
                                               flux_unc, mag_floor=MAG_FLOOR) for jj in (1, 3)]
    np.testing.assert_allclose(loglike, per_band[0] + per_band[1])


def test_lowsn_band_routes_to_lowsn_branch(legacy, monkeypatch):
    calls = []
    weighted = sbi_pp.lowsn_draw_inputs
    monkeypatch.setattr(sbi_pp, 'lowsn_draw_inputs', lambda *args, **kwargs: calls.append(1) or weighted(*args, **kwargs))
    chain, obs, flags = sbi_pp.sbi_pp(obs=lowsn_obs(legacy), run_params=RUN_PARAMS,
                                      sbi_params=make_sbi_params(legacy))
    assert calls == [1]
    assert flags['lowsn_data']
    assert not flags['noisy_data']
    np.testing.assert_array_equal(obs['lowsn_mask'], [False, True, False, False])
    assert not obs['noisy_mask'][LOWSN_BAND]
    assert_full_chain(chain)


@pytest.mark.parametrize('bad_unc', [np.nan, np.inf, 0.0, -1e-10])
def test_lowsn_flux_with_bad_unc_raises(legacy, bad_unc):
    obs = lowsn_obs(legacy)
    obs['lowsn_flux_unc'][LOWSN_BAND] = bad_unc
    with pytest.raises(ValueError, match='finite, positive'):
        sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=make_sbi_params(legacy))


@pytest.mark.parametrize('key', ['lowsn_flux', 'lowsn_flux_unc'])
@pytest.mark.parametrize('shape', ['scalar', 'short', 'long'])
def test_lowsn_wrong_length_raises(legacy, key, shape):
    obs = lowsn_obs(legacy)
    nbands = len(obs['mags'])
    obs[key] = {'scalar': obs[key][LOWSN_BAND], 'short': obs[key][:-1],
                'long': np.append(obs[key], np.nan)}[shape]
    nvalues = {'scalar': 1, 'short': nbands - 1, 'long': nbands + 1}[shape]
    with pytest.raises(ValueError, match=f'{key}.*{nvalues} values.*trained on {nbands} bands'):
        sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=make_sbi_params(legacy))


def test_lowsn_draws_follow_kde_times_likelihood(legacy, monkeypatch):
    kde = stats.gaussian_kde(np.random.normal(26.5, 1.5, 20000))
    flux_obs, flux_unc = 0.0, maggies_at(28.0)
    drawn = recorded_draws(legacy, monkeypatch, lowsn_obs(legacy, flux=flux_obs, flux_unc=flux_unc),
                           kde, nmc=1000, npool=40000)
    mag_grid = np.linspace(20.0, 34.0, 4001)
    target = kde.pdf(mag_grid) * stats.norm.pdf(flux_obs, loc=mag_to_maggies_ref(mag_grid), scale=flux_unc)
    expected_mean = np.sum(mag_grid * target) / np.sum(target)
    assert abs(np.mean(drawn[:, LOWSN_BAND]) - expected_mean) < 0.1
    np.testing.assert_allclose(drawn[:, NBANDS + LOWSN_BAND], CLEAN_UNC)


def test_lowsn_draws_fainter_than_missing(legacy, monkeypatch):
    kde = stats.gaussian_kde(np.random.normal(26.5, 1.5, 20000))
    lowsn = recorded_draws(legacy, monkeypatch, lowsn_obs(legacy), kde, nmc=500)
    missing_obs = lowsn_obs(legacy)
    missing_obs['lowsn_flux'][:] = np.nan
    missing_obs['lowsn_flux_unc'][:] = np.nan
    missing = recorded_draws(legacy, monkeypatch, missing_obs, kde, nmc=500)
    three_sigma_lim = 28.0 - 2.5 * np.log10(3.0)
    assert np.mean(lowsn[:, LOWSN_BAND]) > np.mean(missing[:, LOWSN_BAND]) + 0.5
    assert np.mean(lowsn[:, LOWSN_BAND] < three_sigma_lim - 0.5) < 0.01


def test_neighbor_search_uses_lowsn_band(legacy):
    # only band 0 is measured, so the neighbors spread widely in band 1
    band1 = legacy['y_train'][:, LOWSN_BAND]
    row = int(np.argmin(np.abs(band1 - np.median(band1))))
    lim_mag = np.median(band1)
    obs = lowsn_obs(legacy, row=row, flux=0.0, flux_unc=maggies_at(lim_mag + 1.0))
    for jj in (2, 3):
        obs['mags'][jj] = np.nan
        obs['mags_unc'][jj] = np.nan
    obs['mags_sbi'], obs['mags_unc_sbi'] = obs['mags'], obs['mags_unc']
    obs['lowsn_mask'] = np.isfinite(obs['lowsn_flux'])
    obs['missing_mask'] = ~np.isfinite(obs['mags'])
    run_params = dict(RUN_PARAMS, max_chi2=5000)
    sbi_params = make_sbi_params(legacy)
    lowsn_kdes, _ = sbi_pp.gauss_approx_missingband(obs, run_params, sbi_params)

    plain = dict(obs, lowsn_mask=np.zeros(NBANDS, dtype=bool))
    plain_kdes, _ = sbi_pp.gauss_approx_missingband(plain, run_params, sbi_params)

    # kde order follows the missing bands; band 1 is the first of (1, 2, 3)
    bright_mass = lambda kde: kde.integrate_box_1d(-np.inf, lim_mag - 1.0)
    assert bright_mass(lowsn_kdes[0]) < 0.5 * bright_mass(plain_kdes[0])


def test_lowsn_low_ess_flags_failure(legacy, monkeypatch):
    # neighbors say band 1 is bright; a tight non-detection says it is faint
    kde = stats.gaussian_kde(np.random.normal(23.0, 0.3, 20000))
    monkeypatch.setattr(sbi_pp, 'gauss_approx_missingband', lambda *args, **kwargs: ([kde], True))
    obs = lowsn_obs(legacy, flux=0.0, flux_unc=maggies_at(30.0))
    _, _, flags = sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=make_sbi_params(legacy))
    assert flags['lowsn_data']
    assert flags['use_res'] == 0


def test_lowsn_and_noisy_runs(legacy):
    obs = lowsn_obs(legacy)
    obs['mags_unc'][2] = NOISY_UNC
    chain, _, flags = sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=make_sbi_params(legacy))
    assert flags['lowsn_data'] and flags['noisy_data']
    assert_full_chain(chain)


def test_lowsn_missing_and_noisy_runs(legacy):
    obs = lowsn_obs(legacy)
    obs['mags'][0], obs['mags_unc'][0] = np.nan, np.nan
    obs['mags_unc'][2] = NOISY_UNC
    chain, obs, flags = sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=make_sbi_params(legacy))
    assert flags['lowsn_data'] and flags['noisy_data'] and flags['missing_data']
    np.testing.assert_array_equal(obs['missing_mask'], [True, True, False, False])
    np.testing.assert_array_equal(obs['lowsn_mask'], [False, True, False, False])
    assert_full_chain(chain)


def test_joint_and_lowsn_low_ess_fails_both_flags(legacy, monkeypatch):
    def one_row_density(mags):
        log_density = np.full(len(mags), -1e6)
        log_density[0] = 0.0
        return log_density

    # the 300-row fixture fails the neighbor kde on its own; a working kde leaves the ess as the only cause
    kde = stats.gaussian_kde(np.random.normal(26.0, 0.3, 2000))
    monkeypatch.setattr(sbi_pp, 'gauss_approx_missingband', lambda *args, **kwargs: ([kde], True))
    obs = lowsn_obs(legacy)
    obs['mags_unc'][2] = NOISY_UNC
    sbi_params = dict(make_sbi_params(legacy), log_mag_density=one_row_density)
    _, _, flags = sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=sbi_params)
    assert flags['use_res'] == 0
    assert flags['use_res_missing'] == 0 and flags['use_res_noisy'] == 0


def test_sbi_pp_leaves_caller_obs_unchanged(legacy):
    obs = lowsn_obs(legacy)
    obs['lowsn_flux'] = list(obs['lowsn_flux'])
    before = {kk: np.copy(vv) for kk, vv in obs.items()}
    _, obs_out, _ = sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=make_sbi_params(legacy))
    assert set(obs) == set(before) and isinstance(obs['lowsn_flux'], list)
    assert all(np.array_equal(obs[kk], before[kk], equal_nan=True) for kk in before)
    assert 'missing_mask' in obs_out and 'lowsn_mask' in obs_out


def test_finite_mag_in_lowsn_band_raises(legacy):
    obs = lowsn_obs(legacy)
    obs['mags'][LOWSN_BAND] = 28.0
    obs['mags_unc'][LOWSN_BAND] = CLEAN_UNC
    with pytest.raises(ValueError, match='both a magnitude and a low-s/n flux'):
        sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=make_sbi_params(legacy))


def test_lowsn_lists_are_accepted(legacy):
    obs = lowsn_obs(legacy)
    obs['lowsn_flux'] = list(obs['lowsn_flux'])
    obs['lowsn_flux_unc'] = list(obs['lowsn_flux_unc'])
    chain, _, flags = sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=make_sbi_params(legacy))
    assert flags['lowsn_data']
    assert_full_chain(chain)


def test_lowsn_without_mag_floor_raises(legacy):
    sbi_params = make_sbi_params(legacy)
    del sbi_params['mag_floor']
    with pytest.raises(ValueError, match='mag_floor'):
        sbi_pp.sbi_pp(obs=lowsn_obs(legacy), run_params=RUN_PARAMS, sbi_params=sbi_params)


@pytest.mark.parametrize('bad_floor', [None, np.nan, 'abc'])
def test_lowsn_with_bad_mag_floor_raises(legacy, bad_floor):
    sbi_params = dict(make_sbi_params(legacy), mag_floor=bad_floor)
    with pytest.raises(ValueError, match='mag_floor'):
        sbi_pp.sbi_pp(obs=lowsn_obs(legacy), run_params=RUN_PARAMS, sbi_params=sbi_params)


def test_lowsn_chi2_matches_hand_value():
    mags = np.array([[22.0, 27.0, 22.0, 30.0],
                     [22.0, 29.0, 22.0, 26.0]])
    obs = dict(lowsn_mask=np.array([False, True, False, True]),
               lowsn_flux=np.array([np.nan, maggies_at(28.0), np.nan, 0.0]),
               lowsn_flux_unc=np.array([np.nan, maggies_at(29.0), np.nan, maggies_at(28.5)]))
    chi2, ncens = sbi_pp.lowsn_chi2(mags, obs, MAG_FLOOR)
    flux = sbi_pp.asinh_mag_to_maggies(mags[:, [1, 3]], MAG_FLOOR)
    expected = (((flux[:, 0] - maggies_at(28.0)) / maggies_at(29.0)) ** 2 +
                (flux[:, 1] / maggies_at(28.5)) ** 2)
    assert ncens == 2
    np.testing.assert_allclose(chi2, expected)


def test_lowsn_draw_inputs_weights_and_ess():
    nbands = NBANDS
    pool = np.tile(np.concatenate([np.full(nbands, 22.0), np.full(nbands, CLEAN_UNC)]), (400, 1))
    pool[:, LOWSN_BAND] = np.where(np.arange(400) < 200, 24.0, 30.0)
    obs = dict(lowsn_mask=np.arange(nbands) == LOWSN_BAND,
               lowsn_flux=np.where(np.arange(nbands) == LOWSN_BAND, 0.0, np.nan),
               lowsn_flux_unc=np.where(np.arange(nbands) == LOWSN_BAND, maggies_at(28.0), np.nan))
    sbi_params = dict(mag_floor=MAG_FLOOR)
    draw_inputs, ok = sbi_pp.lowsn_draw_inputs(pool, np.zeros(400), obs, sbi_params, dict(verbose=False,
                                                                                            min_ess=150))
    assert ok
    assert np.all(draw_inputs(100)[:, LOWSN_BAND] == 30.0)
    _, ok = sbi_pp.lowsn_draw_inputs(pool, np.zeros(400), obs, sbi_params, dict(verbose=False, min_ess=250))
    assert not ok


def gaussian_moments(grid, log_weight):
    weight = np.exp(log_weight - log_weight.max())
    weight /= weight.sum()
    mean = np.sum(weight * grid)
    return mean, np.sqrt(np.sum(weight * (grid - mean) ** 2))


def test_lowsn_draws_follow_prior_times_likelihood():
    rng = np.random.default_rng(0)
    unc, sig_b, ntrain = 0.05, 0.5, 40000
    base = rng.normal(27.0, 1.0, ntrain)
    mags = np.column_stack([base, base + rng.normal(0, unc, ntrain), base + rng.normal(0, sig_b, ntrain)])
    flat = lambda flux: np.full_like(np.asarray(flux, dtype=float), unc)
    sbi_params = dict(y_train=np.hstack([mags, np.full_like(mags, unc)]), toynoise_meds_sigs=flat,
                      toynoise_stds_sigs=flat, mag_floor=MAG_FLOOR)
    run_params = dict(ini_chi2=5, max_chi2=500, verbose=False, npool=30000)
    f_unc = sbi_pp.asinh_mag_to_maggies(27.0, MAG_FLOOR) / 3
    f_obs = sbi_pp.asinh_mag_to_maggies(27.0, MAG_FLOOR) - 0.4 * f_unc
    obs = dict(mags_sbi=np.array([27.0, 27.0, np.nan]), mags_unc_sbi=np.array([unc, unc, np.nan]),
               missing_mask=np.array([False, False, True]), lowsn_mask=np.array([False, False, True]),
               lowsn_flux=np.array([np.nan, np.nan, f_obs]), lowsn_flux_unc=np.array([np.nan, np.nan, f_unc]))
    kdes, _ = sbi_pp.gauss_approx_missingband(obs, run_params, sbi_params, chi2_step=10)
    pool, _ = sbi_pp.draw_missing_pool(np.concatenate([obs['mags_sbi'], obs['mags_unc_sbi']]), kdes,
                                      np.array([2]), 3, run_params['npool'], sbi_params, run_params)
    draw_inputs, _ = sbi_pp.lowsn_draw_inputs(pool, np.zeros(len(pool)), obs, sbi_params, run_params)
    drawn = draw_inputs(20000)[:, 2]

    grid = np.linspace(24, 31, 20001)
    log_p = -0.5 * ((grid - 27.0) / sig_b) ** 2
    log_l = -0.5 * ((sbi_pp.asinh_mag_to_maggies(grid, MAG_FLOOR) - f_obs) / f_unc) ** 2
    mean_pl, std_pl = gaussian_moments(grid, log_p + log_l)
    _, std_pl2 = gaussian_moments(grid, log_p + 2 * log_l)
    assert abs(drawn.mean() - mean_pl) < 0.02
    assert abs(drawn.std() - std_pl) < 0.02
    assert abs(drawn.std() - std_pl2) > 0.04


def toy_training_set(ntrain, unc, rng):
    base = rng.normal(27.0, 1.0, ntrain)
    mags = np.column_stack([base, base + rng.normal(0, 0.1, ntrain), base + rng.normal(0, 0.1, ntrain)])
    flat = lambda flux: np.full_like(np.asarray(flux, dtype=float), unc)
    return dict(y_train=np.hstack([mags, np.full_like(mags, unc)]), toynoise_meds_sigs=flat,
                toynoise_stds_sigs=flat, mag_floor=MAG_FLOOR)


def test_all_bands_lowsn_uses_lowsn_chi2():
    sbi_params = toy_training_set(40000, 0.05, np.random.default_rng(0))
    f_true = sbi_pp.asinh_mag_to_maggies(np.array([26.0, 26.0, 26.0]), MAG_FLOOR)
    obs = dict(mags_sbi=np.full(3, np.nan), mags_unc_sbi=np.full(3, np.nan),
               missing_mask=np.ones(3, dtype=bool), lowsn_mask=np.ones(3, dtype=bool),
               lowsn_flux=f_true, lowsn_flux_unc=f_true / 10)
    kdes, use_res = sbi_pp.gauss_approx_missingband(obs, dict(ini_chi2=5, max_chi2=500, verbose=False),
                                                    sbi_params)
    assert use_res
    assert all(abs(kk.resample(5000)[0].mean() - 26.0) < 0.15 for kk in kdes)


def test_no_observed_band_raises():
    sbi_params = toy_training_set(1000, 0.05, np.random.default_rng(0))
    obs = dict(mags_sbi=np.full(3, np.nan), mags_unc_sbi=np.full(3, np.nan),
               missing_mask=np.ones(3, dtype=bool), lowsn_mask=np.zeros(3, dtype=bool),
               lowsn_flux=np.full(3, np.nan), lowsn_flux_unc=np.full(3, np.nan))
    with pytest.raises(ValueError, match='no observed band'):
        sbi_pp.gauss_approx_missingband(obs, dict(ini_chi2=5, max_chi2=500, verbose=False), sbi_params)
