'''
===============================================================================
sbi_pp.py
sbi++: posteriors from a trained npe for photometry with ood noise or missing bands
===============================================================================
- upgrade_state_dict: returns a state_dict with the "net." prefix of current sbi
- load_posterior: reads a saved maf state_dict, returns the npe posterior
- prior_from_train: returns per-parameter min or max of the training set
- toy_noise: returns flux, median and 1 sigma of the toy noise model at that flux
- draw_posterior: returns posterior draws for one input, or None on timeout
- draw_posterior_batch: returns posterior draws for many inputs, batched, and which inputs finished
- mc_posterior: draws the mc inputs and their posteriors in batches, replacing inputs that time out
- chi2dof: returns the reduced chi^2 of each training sed against the observation
- asinh_mag_to_maggies: returns maggies for asinh magnitudes with a given floor
- log_lowsn_likelihood: returns the flux-space gaussian log likelihood of low-s/n bands per row
- lowsn_chi2: returns the flux-space chi^2 of low-s/n bands per training sed, and their number
- valid_log_weight: returns log weights with nan and +/-inf set to -inf (zero weight)
- effective_sample_size: returns (sum w)^2 / sum(w^2) of importance weights; 0 if none is valid
- weighted_draw_inputs: returns a resampler of pool rows by weight (uniform if no weight is valid),
  and whether the ess reaches min_ess
- lowsn_draw_inputs: returns a resampler weighted by the low-s/n band likelihood, and an ess check
- finite_number: returns true if a value converts to a finite float
- gauss_approx_missingband: returns per-band kdes of the missing bands from neighbors; raises when no
  band is observed or given as a low-s/n flux
- draw_missing_pool: returns copies of the input with missing bands drawn, and their kde log density
- sbi_missingband: returns the mc-averaged posterior for missing bands (ignores log_mag_density)
- lim_of_noisy_guass: returns the range within which noisy bands are drawn
- draw_truncated_noise: returns truncated gaussian draws per noisy band; a band with equal limits
  returns its limit
- redraw_noisy_bands: returns a copy of a pool with the noisy bands redrawn
- draw_noisy_pool: returns copies of the input with the noisy bands redrawn
- resample_by_density: returns pool rows, picked in proportion to p(x*); invalid densities get zero weight
- train_mag_density: fits a maf to training magnitudes, returns log p(mags)
- sbi_mcnoise: returns the mc-averaged posterior for ood uncertainties;
  with sbi_params['log_mag_density'], draws follow p(x* | x_obs) (joint weighting)
- sbi_missing_and_noisy: returns the mc-averaged posterior for both cases;
  with sbi_params['log_mag_density'], draws follow p(x* | x_obs) (joint weighting)
- sbi_baseline: returns the standard sbi posterior, ignoring ood noise
- sbi_pp: validates the observation, picks the branch, returns posterior, a copy of obs with the
  working keys, and flags

usage:
    hatp_x_y = sbi_pp.load_posterior(anpe_fname, x_train, y_train, nhidden=500, nblocks=15)
    sbi_params = dict(y_train=y_train, hatp_x_y=hatp_x_y,
                      toynoise_meds_sigs=meds_sigs, toynoise_stds_sigs=stds_sigs)
    chain, obs, flags = sbi_pp.sbi_pp(obs=obs, run_params=run_params, sbi_params=sbi_params)
===============================================================================
'''
import os, time, warnings
os.environ['KMP_DUPLICATE_LIB_OK']='True'
import numpy as np
from scipy import stats

# torch
import torch
from sbi.inference import DirectPosterior
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform
from sbi.utils.sbiutils import within_support

if torch.cuda.is_available():
    device = 'cuda'
else:
    device = 'cpu'

# floor on neighbor distances, in the units of the photometry;
# keeps the inverse-distance weight finite when a training sed matches exactly
MIN_NEIGHBOR_DIST = 1e-3
# network draws per rejection round in draw_posterior_batch, summed over inputs
MAX_DRAWS_PER_ROUND = 100000

# a resampled pool (joint weighting or low-s/n bands) with a smaller effective sample size is flagged unusable
MIN_ESS = 50

def upgrade_state_dict(state):
    '''returns a state_dict in the current sbi layout, where the flow sits under "net.";
    checkpoints saved with sbi 0.21 lack this prefix; current ones pass through unchanged
    '''
    if all(key.startswith('net.') for key in state):
        return state
    return {'net.' + key: value for key, value in state.items()}

def load_posterior(anpe_fname, x_train, y_train, nhidden, nblocks, device=device):
    '''rebuilds the trained maf npe saved by sbi_train.py and returns its posterior;
    the prior is a box spanning the training set, as only its bounds are used.
    naming is the reverse of sbi: x_train holds the parameters (sbi's theta),
    y_train holds the photometry, mags then uncertainties (sbi's x)
    '''
    theta = torch.as_tensor(x_train, dtype=torch.float32)
    x = torch.as_tensor(y_train, dtype=torch.float32)
    estimator = posterior_nn('maf', hidden_features=nhidden, num_transforms=nblocks)(theta, x)
    state = torch.load(anpe_fname, map_location='cpu')
    estimator.load_state_dict(upgrade_state_dict(state))
    estimator.to(device).eval()

    low = torch.tensor(prior_from_train('ll', x_train=x_train), dtype=torch.float32)
    high = torch.tensor(prior_from_train('ul', x_train=x_train), dtype=torch.float32)
    prior = BoxUniform(low=low, high=high, device=device)
    return DirectPosterior(estimator, prior, device=device)

def prior_from_train(ll_or_ul, x_train):
    '''returns the per-parameter lower ('ll') or upper ('ul') limit of the training set;
    only these bounds are passed to sbi as the prior
    '''
    assert ll_or_ul in ['ll', 'ul']
    if ll_or_ul == 'll':
        return list(np.min(x_train, axis=0))
    return list(np.max(x_train, axis=0))

def toy_noise(flux, meds_sigs, stds_sigs, verbose=False, **extra):
    '''toy noise; must be the same as the noise model used when generating the training set;
    gaussian noise in magnitude space.
    flux: photometry
    meds_sigs: median of the uncertainty at that magnitude
    stds_sigs: 1 sigma width of the uncertainty at that magnitude
    '''
    return flux, meds_sigs(flux), np.clip(stds_sigs(flux), a_min=0.001, a_max=None)

def draw_posterior(hatp_x_y, x, nsamples, tmax):
    '''returns nsamples posterior draws given input x, as a numpy array;
    returns None when rejection sampling inside the prior exceeds tmax seconds
    '''
    estimator_device = next(hatp_x_y.posterior_estimator.parameters()).device
    x_tensor = torch.as_tensor(np.asarray(x, dtype=np.float32), device=estimator_device)
    try:
        theta = hatp_x_y.sample((nsamples,), x=x_tensor, show_progress_bars=False,
                                max_sampling_time=tmax)
    except RuntimeError as err:
        # sbi signals a timeout only through the message of a RuntimeError
        if 'max_sampling_time' not in str(err):
            raise
        return None
    return theta.detach().cpu().numpy()

def draw_posterior_batch(hatp_x_y, xs, nsamples, tmax, tmax_batch=np.inf):
    '''rejection-samples nsamples posterior draws inside the prior for each row of xs, all rows in one
    network call per round; a row leaves the batch once it has its draws, so a row with heavy leakage
    outside the prior does not hold up the others. each round's time is shared among its active rows;
    a row is dropped once its share exceeds tmax seconds, and the batch stops after tmax_batch seconds.
    returns the draws of finished rows, shape (nfinished, nsamples, ntheta), and the finished mask
    '''
    estimator_device = next(hatp_x_y.posterior_estimator.parameters()).device
    xs_tensor = torch.as_tensor(np.asarray(xs, dtype=np.float32), device=estimator_device)
    accepted = [[] for _ in range(len(xs))]
    counts = np.zeros(len(xs), dtype=int)
    charged = np.zeros(len(xs))
    active = np.arange(len(xs))
    st = time.time()
    with torch.no_grad():
        while len(active) > 0:
            round_start = time.time()
            # sbi caps a round at 1e5 network draws over all rows
            nprop = max(1, min(MAX_DRAWS_PER_ROUND // len(active), 4 * nsamples))
            with warnings.catch_warnings():
                # the leakage warning is moot: draws outside the prior are rejected below
                warnings.filterwarnings('ignore', message='.*lie outside the prior support.*')
                # sbi caps its internal batch size and warns on every round; the cap does not change the draws
                warnings.filterwarnings('ignore', message='.*Capping max_sampling_batch_size.*')
                theta = hatp_x_y.sample_batched((nprop,), x=xs_tensor[active], reject_outside_prior=False,
                                                show_progress_bars=False)
            inside = within_support(hatp_x_y.prior, theta.reshape(-1, theta.shape[-1])).reshape(nprop, len(active))
            for jj, kk in enumerate(active):
                accepted[kk].append(theta[inside[:, jj], jj])
                counts[kk] += int(inside[:, jj].sum())
            charged[active] += (time.time() - round_start) / len(active)
            active = active[(counts[active] < nsamples) & (charged[active] <= tmax)]
            if time.time() - st > tmax_batch:
                break
    done = counts >= nsamples
    ntheta = theta.shape[-1]
    if not done.any():
        return np.empty((0, nsamples, ntheta)), done
    thetas = torch.stack([torch.cat(accepted[kk])[:nsamples] for kk in np.where(done)[0]])
    return thetas.cpu().numpy(), done

def mc_posterior(draw_inputs, hatp_x_y, run_params):
    '''draws run_params['nmc'] sbi inputs with draw_inputs(n) -> (n, 2*nbands), and posterior draws for each,
    in batches; inputs that time out (see draw_posterior_batch) are replaced by new draws, within tmax_all.
    each input gets tmax_per_obj seconds of sampling; a batch gets the time left in tmax_all.
    returns the per-input posterior draws, the inputs used, a timeout flag, and the number of inputs used
    '''
    st = time.time()
    nmc = run_params['nmc']
    ave_theta, used = [], []
    while len(ave_theta) < nmc:
        xs = draw_inputs(nmc - len(ave_theta))
        tmax_left = 60 * run_params['tmax_all'] - (time.time() - st)
        thetas, done = draw_posterior_batch(hatp_x_y, xs, run_params['nposterior'], run_params['tmax_per_obj'],
                                           tmax_batch=tmax_left)
        ave_theta.extend(thetas)
        used.extend(xs[done])
        if run_params['verbose'] and not done.all():
            print(f'{np.sum(~done)} mc inputs timed out; drawing replacements')
        if len(ave_theta) < nmc and (time.time() - st) / 60 > run_params['tmax_all']:
            return ave_theta, np.reshape(used, (-1, xs.shape[1])), True, len(ave_theta)
    return ave_theta, np.array(used), False, nmc

def chi2dof(mags, obsphot, obsphot_unc):
    '''reduced chi^2
    '''
    chi2 = np.nansum(((mags-obsphot)/obsphot_unc)**2, axis=1)
    return chi2 / np.sum(np.isfinite(obsphot))

def asinh_mag_to_maggies(mags, mag_floor):
    '''inverse of the asinh magnitude (lupton et al. 1999) with softening b = 10^(-0.4 mag_floor);
    returns maggies, negative where the magnitude lies beyond the floor
    '''
    softening = 10 ** (-0.4 * mag_floor)
    return 2 * softening * np.sinh(-np.asarray(mags) * np.log(10) / 2.5 - np.log(softening))

def log_lowsn_likelihood(mags, flux_obs, flux_unc, mag_floor):
    '''returns, per row of mags (n, nbands), the gaussian log likelihood in flux of the low-s/n
    bands (finite flux_obs), summed over those bands; flux_obs and flux_unc are in maggies
    '''
    lowsn_idx = np.where(np.isfinite(flux_obs))[0]
    flux_model = asinh_mag_to_maggies(mags[:, lowsn_idx], mag_floor)
    return np.sum(stats.norm.logpdf(flux_obs[lowsn_idx], loc=flux_model, scale=flux_unc[lowsn_idx]), axis=1)

def lowsn_chi2(mags, obs, mag_floor):
    '''returns, per row of mags (n, nbands), the flux-space chi^2 of the low-s/n bands, and their number
    '''
    flux_obs = np.where(obs['lowsn_mask'], obs['lowsn_flux'], np.nan)
    lowsn_idx = np.where(obs['lowsn_mask'])[0]
    flux_model = asinh_mag_to_maggies(mags[:, lowsn_idx], mag_floor)
    resid = (flux_model - flux_obs[lowsn_idx]) / obs['lowsn_flux_unc'][lowsn_idx]
    return np.sum(resid ** 2, axis=1), len(lowsn_idx)

def valid_log_weight(log_weight):
    '''returns log_weight as floats with nan and +/-inf set to -inf, i.e. zero weight;
    an infinite density is a failure of the density model, not a certain draw
    '''
    log_weight = np.asarray(log_weight, dtype=float)
    return np.where(np.isfinite(log_weight), log_weight, -np.inf)

def effective_sample_size(log_weight):
    '''returns (sum w)^2 / sum(w^2) for weights w = exp(log_weight); invalid weights count as zero,
    and the result is 0 when no weight is valid
    '''
    log_weight = valid_log_weight(log_weight)
    if not np.any(np.isfinite(log_weight)):
        return 0.0
    weights = np.exp(log_weight - np.max(log_weight))
    return weights.sum() ** 2 / np.sum(weights ** 2)

def weighted_draw_inputs(pool, log_weight, run_params):
    '''returns a resampler draw_inputs(n) of pool rows in proportion to exp(log_weight),
    and whether the effective sample size reaches run_params['min_ess'] (default MIN_ESS).
    with no valid weight, the resampler draws uniformly and the check fails
    '''
    ess = effective_sample_size(log_weight)
    if run_params.get('verbose'):
        print(f'resampled pool: effective sample size {ess:.1f} of {len(pool)}')
    if ess == 0:
        log_weight = np.zeros(len(pool))
    return (lambda nn: resample_by_density(pool, log_weight, nn)), bool(ess >= run_params.get('min_ess', MIN_ESS))

def lowsn_draw_inputs(pool, log_weight, obs, sbi_params, run_params):
    '''adds the low-s/n band likelihood to the pool log weight; returns a resampler draw_inputs(n),
    and whether the effective sample size reaches run_params['min_ess']
    '''
    nbands = pool.shape[1] // 2
    flux_obs = np.where(obs['lowsn_mask'], obs['lowsn_flux'], np.nan)
    log_weight = log_weight + log_lowsn_likelihood(pool[:, :nbands], flux_obs, obs['lowsn_flux_unc'],
                                                      sbi_params['mag_floor'])
    return weighted_draw_inputs(pool, log_weight, run_params)

def gauss_approx_missingband(obs, run_params, sbi_params, chi2_step=5):
    '''nearest neighbor approximation of missing bands;
    see sec. 4.1.2 for details.
    returns one kde per missing band, and whether enough neighbors were found;
    raises ValueError when no band is observed or given as a low-s/n flux
    '''
    y_train = sbi_params['y_train']

    y_obs = np.copy(obs['mags_sbi'])
    sig_obs = np.copy(obs['mags_unc_sbi'])
    invalid_mask = np.copy(obs['missing_mask'])
    y_obs_valid_only = y_obs[~invalid_mask]
    valid_idx = np.where(~invalid_mask)[0]
    not_valid_idx = np.where(invalid_mask)[0]

    has_lowsn = bool(np.any(obs.get('lowsn_mask', False)))
    if len(valid_idx) == 0 and not has_lowsn:
        raise ValueError('no observed band: every band is missing and none has a low-s/n flux')
    # reduced chi^2 over the plain bands, plus the flux-space chi^2 of the low-s/n bands
    chi2_sum, nterms = np.zeros(len(y_train)), len(valid_idx)
    if len(valid_idx) > 0:
        chi2_sum += chi2dof(mags=y_train[:, valid_idx], obsphot=y_obs[valid_idx],
                            obsphot_unc=sig_obs[valid_idx]) * len(valid_idx)
    if has_lowsn:
        chi2_cens, ncens = lowsn_chi2(y_train[:, :len(y_obs)], obs, sbi_params['mag_floor'])
        chi2_sum, nterms = chi2_sum + chi2_cens, nterms + ncens
    chi2_nei = chi2_sum / nterms

    _chi2_thres = run_params['ini_chi2'] * 1
    use_res = True
    while _chi2_thres <= run_params['max_chi2']:
        idx_chi2_selected = np.where(chi2_nei<=_chi2_thres)[0]
        if len(idx_chi2_selected) >= 30:
            break
        _chi2_thres += chi2_step

    if _chi2_thres > run_params['max_chi2']:
        use_res = False
        # fall back to the 100 training seds with the lowest chi^2
        idx_nearest = np.argsort(chi2_nei)[:100]
        chi2_selected = y_train[:,valid_idx][idx_nearest]
        guess_ndata = y_train[:,not_valid_idx][idx_nearest]
        if run_params['verbose']:
            print('Failed to find sufficient number of nearest neighbors!')
            print('_chi2_thres {} > max_chi2 {}'.format(_chi2_thres, run_params['max_chi2']), len(guess_ndata))
    else:
        chi2_selected = y_train[:,valid_idx][idx_chi2_selected]
        # get distribution of the missing band
        guess_ndata = y_train[:,not_valid_idx][idx_chi2_selected]
    dists = np.linalg.norm(y_obs_valid_only-chi2_selected, axis=1)
    neighs_weights = 1/np.maximum(dists, MIN_NEIGHBOR_DIST)

    kdes = []
    for ii in range(guess_ndata.shape[1]):
        kdes.append(stats.gaussian_kde(guess_ndata.T[ii], 0.2, weights=neighs_weights))

    return kdes, use_res

def draw_missing_pool(x, kdes, not_valid_idx, nbands, npool, sbi_params, run_params):
    '''returns npool copies of the sbi input x with each missing band drawn from its kde,
    its uncertainty set to the median of the toy noise model at that magnitude,
    and the log kde density of each row summed over the missing bands
    '''
    pool = np.tile(x, (npool, 1))
    log_proposal = np.zeros(npool)
    for jj in range(len(not_valid_idx)):
        draws = kdes[jj].resample(size=npool)[0]
        pool[:, not_valid_idx[jj]] = draws
        pool[:, not_valid_idx[jj] + nbands] = toy_noise(flux=draws,
                                                        meds_sigs=sbi_params['toynoise_meds_sigs'],
                                                        stds_sigs=sbi_params['toynoise_stds_sigs'],
                                                        verbose=run_params['verbose'])[1]
        log_proposal += kdes[jj].logpdf(draws)
    return pool, log_proposal

def sbi_missingband(obs, run_params, sbi_params):
    '''used when observations have missing data;
    see sec. 4.1.2 of for details.
    sbi_params['log_mag_density'] is not used here: missing bands follow the neighbor kde
    '''
    if run_params['verbose']:
        print('sbi missing bands')

    hatp_x_y = sbi_params['hatp_x_y']
    y_train = sbi_params['y_train']

    y_obs = np.copy(obs['mags_sbi'])
    sig_obs = np.copy(obs['mags_unc_sbi'])
    observed = np.concatenate([y_obs, sig_obs])
    not_valid_idx = np.where(obs['missing_mask'])[0]
    nbands = y_train.shape[1]//2 # total number of bands

    # nearest neighbor approximation of missing bands; see sec. 4.1 for details
    kdes, use_res = gauss_approx_missingband(obs, run_params, sbi_params, chi2_step=10)

    # draw monte carlo samples from the nearest neighbor approximation;
    # later we average over the monte-carlo posterior samples to attain the final posterior estimation
    if np.any(obs.get('lowsn_mask', False)):
        # low-s/n bands: kde draws resampled by their flux-space likelihood
        pool, _ = draw_missing_pool(observed, kdes, not_valid_idx, nbands,
                                    run_params.get('npool', 10000), sbi_params, run_params)
        draw_inputs, ess_ok = lowsn_draw_inputs(pool, np.zeros(len(pool)), obs, sbi_params, run_params)
        use_res = use_res and ess_ok
    else:
        draw_inputs = lambda nn: draw_missing_pool(observed, kdes, not_valid_idx, nbands, nn, sbi_params, run_params)[0]
    ave_theta, all_x, timeout_flag, cnt = mc_posterior(draw_inputs, hatp_x_y, run_params)
    if timeout_flag:
        use_res = False

    if len(all_x) > 0:
        y_guess = np.concatenate([np.median(all_x.T[:nbands], axis=1), np.median(all_x.T[nbands:], axis=1)])
    else:
        y_guess = np.full_like(observed, np.nan)

    return ave_theta, y_guess, use_res, timeout_flag, cnt

def lim_of_noisy_guass(obs, run_params, sbi_params):
    '''restrict the range over which we monte carlo the noise based on similar seds in the training set;
    see sec. 4.1.1 for details.
    returns [lower, upper] with one entry per noisy band, and whether enough neighbors were found
    '''
    use_res = 1

    y_train = sbi_params['y_train']

    y_obs = np.copy(obs['mags_sbi'])
    sig_obs = np.copy(obs['mags_unc_sbi'])
    noisy_idx = np.where(obs['noisy_mask'])[0]

    look_in_training = y_train[:,noisy_idx]
    chi2_nei = chi2dof(mags=look_in_training, obsphot=y_obs[noisy_idx], obsphot_unc=sig_obs[noisy_idx])

    _chi2_thres = run_params['ini_chi2'] * 1
    while True:
        idx_chi2_selected = np.where(chi2_nei<=_chi2_thres)[0]
        if len(idx_chi2_selected) >= 10:
            chi2_nei_selected = y_train[idx_chi2_selected][:,noisy_idx]
            lims = [np.min(chi2_nei_selected, axis=0), np.max(chi2_nei_selected, axis=0)]
            if np.all((lims[0] - y_obs[noisy_idx])<0) and np.all((lims[1] - y_obs[noisy_idx])>0):
                break
        _chi2_thres += 5
        if _chi2_thres > run_params['max_chi2']:
            if run_params['verbose']:
                print('Failed to find sufficient number of nearest neighbors!')
                print('Clipping the Gaussian, from which we MC noise, to be within the min & max of the magnitude at that band in the training set')
            use_res = 0
            # clip by the min & max of the magnitude at that band in the training set
            lims = [np.min(y_train[:,noisy_idx], axis=0), np.max(y_train[:,noisy_idx], axis=0)]
            break

    return lims, use_res

def draw_truncated_noise(loc, scale, lims, size=None):
    '''returns draws per noisy band from a gaussian (loc, scale) truncated to (lims[0], lims[1]);
    same distribution as redrawing until every band lands inside lims, but never stalls.
    a band with lims[0] == lims[1] (a constant training band) returns that value
    '''
    lower, upper = np.asarray(lims[0], dtype=float), np.asarray(lims[1], dtype=float)
    degenerate = upper <= lower
    low = (lower - loc) / scale
    high = (np.where(degenerate, lower + scale, upper) - loc) / scale
    draws = stats.truncnorm.rvs(low, high, loc=loc, scale=scale, size=size)
    return np.where(degenerate, lower, draws)

def redraw_noisy_bands(pool, noisy_idx, nbands, loc, scale, lims, sbi_params, run_params):
    '''returns a copy of pool (n, 2*nbands) with the noisy bands redrawn within lims,
    and their uncertainties set to the median of the toy noise model at that magnitude
    '''
    pool = np.copy(pool)
    pool[:, noisy_idx] = draw_truncated_noise(loc, scale, lims, size=(len(pool), len(noisy_idx)))
    pool[:, noisy_idx+nbands] = toy_noise(flux=pool[:, noisy_idx],
                                          meds_sigs=sbi_params['toynoise_meds_sigs'],
                                          stds_sigs=sbi_params['toynoise_stds_sigs'],
                                          verbose=run_params['verbose'])[1]
    return pool

def draw_noisy_pool(x, noisy_idx, nbands, loc, scale, lims, npool, sbi_params, run_params):
    '''returns npool copies of the sbi input x, each with the noisy bands redrawn; see redraw_noisy_bands
    '''
    return redraw_noisy_bands(np.tile(x, (npool, 1)), noisy_idx, nbands, loc, scale, lims,
                              sbi_params, run_params)

def resample_by_density(pool, log_density, size):
    '''returns size rows of pool, picked with replacement with probability proportional to exp(log_density);
    nan and +/-inf densities get zero probability
    '''
    log_density = valid_log_weight(log_density)
    probs = np.exp(log_density - np.max(log_density))
    return pool[np.random.choice(len(pool), size, p=probs/probs.sum())]

def train_mag_density(mags, epochs=20, batch_size=512, lr=1e-3, seed=0):
    '''fits an unconditional maf to training magnitudes (nrows, nbands);
    returns a function mapping magnitudes (n, nbands) to log p(mags)
    '''
    import zuko
    torch.manual_seed(seed)
    mean, std = mags.mean(axis=0), mags.std(axis=0)
    data = torch.as_tensor((mags - mean) / std, dtype=torch.float32)
    flow = zuko.flows.MAF(features=mags.shape[1], transforms=5, hidden_features=[128, 128])
    optimizer = torch.optim.Adam(flow.parameters(), lr=lr)
    for _ in range(epochs):
        for batch in data[torch.randperm(len(data))].split(batch_size):
            loss = -flow().log_prob(batch).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    flow.eval()
    log_jacobian = -np.sum(np.log(std))

    def log_density(mags_eval):
        scaled = torch.as_tensor((np.atleast_2d(mags_eval) - mean) / std, dtype=torch.float32)
        with torch.no_grad():
            return flow().log_prob(scaled).numpy() + log_jacobian
    return log_density

def sbi_mcnoise(obs, run_params, sbi_params):
    '''used when observations have out-of-distribution uncertainties;
    see sec. 4.1.1 for details.
    with sbi_params['log_mag_density'], a pool resampled by p(x*) whose effective sample size is below
    run_params['min_ess'] (default MIN_ESS) returns use_res = 0
    '''
    if run_params['verbose']:
        print('sbi mc noise')

    hatp_x_y = sbi_params['hatp_x_y']
    y_train = sbi_params['y_train']

    y_obs = np.copy(obs['mags_sbi'])
    sig_obs = np.copy(obs['mags_unc_sbi'])
    observed = np.concatenate([y_obs, sig_obs])
    nbands = y_train.shape[1]//2 # total number of bands
    noisy_idx = np.where(obs['noisy_mask'])[0]

    lims, use_res = lim_of_noisy_guass(obs=obs, run_params=run_params, sbi_params=sbi_params)
    loc = y_obs[noisy_idx]
    scale = sig_obs[noisy_idx]

    # joint weighting: draws follow the truncated gaussian times p(x*), by resampling a pool by p(x*)
    log_mag_density = sbi_params.get('log_mag_density')
    if log_mag_density is not None:
        pool = draw_noisy_pool(observed, noisy_idx, nbands, loc, scale, lims,
                               run_params.get('npool', 10000), sbi_params, run_params)
        draw_inputs, ess_ok = weighted_draw_inputs(pool, log_mag_density(pool[:, :nbands]), run_params)
        use_res = use_res and ess_ok
    else:
        # draw monte carlo samples from a truncated norm dist centered at x_obs, 1 sigma = observed uncertainty;
        # later we average over those "noisy" posterior samples to attain the final posterior estimation
        draw_inputs = lambda nn: draw_noisy_pool(observed, noisy_idx, nbands, loc, scale, lims, nn,
                                                 sbi_params, run_params)
    ave_theta, _, timeout_flag, cnt = mc_posterior(draw_inputs, hatp_x_y, run_params)
    if timeout_flag:
        use_res = False

    return ave_theta, use_res, timeout_flag, cnt

def sbi_missing_and_noisy(obs, run_params, sbi_params):
    '''used when observations have missing data and out-of-distribution uncertainties.
    fill in the missing bands first using the nearest neighbor approximation;
    then mc the noisy bands.
    with sbi_params['log_mag_density'] or low-s/n bands, a resampled pool whose effective sample size
    is below run_params['min_ess'] (default MIN_ESS) returns use_res = 0
    '''
    if run_params['verbose']:
        print('sbi missing and noisy bands')

    hatp_x_y = sbi_params['hatp_x_y']
    y_train = sbi_params['y_train']

    y_obs = np.copy(obs['mags_sbi'])
    sig_obs = np.copy(obs['mags_unc_sbi'])
    observed = np.concatenate([y_obs, sig_obs])
    nbands = y_train.shape[1]//2
    noisy_idx = np.where(obs['noisy_mask'])[0]
    not_valid_idx = np.where(obs['missing_mask'])[0]

    kdes, use_res_missing = gauss_approx_missingband(obs, run_params, sbi_params)

    lims, use_res_noisy = lim_of_noisy_guass(obs=obs, run_params=run_params, sbi_params=sbi_params)
    loc = y_obs[noisy_idx]
    scale = sig_obs[noisy_idx]

    # joint weighting: the pool proposes missing bands from the kdes and noisy bands from the
    # truncated gaussian; resampling by p(x*) / kde(x_missing) makes draws follow p(x* | x_obs)
    log_mag_density = sbi_params.get('log_mag_density')
    has_lowsn = np.any(obs.get('lowsn_mask', False))
    if log_mag_density is not None or has_lowsn:
        pool, log_proposal = draw_missing_pool(observed, kdes, not_valid_idx, nbands,
                                               run_params.get('npool', 10000), sbi_params, run_params)
        pool = redraw_noisy_bands(pool, noisy_idx, nbands, loc, scale, lims, sbi_params, run_params)
        if log_mag_density is not None:
            pool_log_weight = log_mag_density(pool[:, :nbands]) - log_proposal
        else:
            pool_log_weight = np.zeros(len(pool))
        if has_lowsn:
            # low-s/n bands: the pool is further weighted by their flux-space likelihood
            draw_inputs, ess_ok = lowsn_draw_inputs(pool, pool_log_weight, obs, sbi_params, run_params)
        else:
            draw_inputs, ess_ok = weighted_draw_inputs(pool, pool_log_weight, run_params)
        # one pool carries both weights: a low ess fails every branch whose weight it includes
        if log_mag_density is not None:
            use_res_noisy = use_res_noisy and ess_ok
        if has_lowsn:
            use_res_missing = use_res_missing and ess_ok
    else:
        # first, fill in the missing bands; second, deal with ood noise
        draw_inputs = lambda nn: redraw_noisy_bands(
            draw_missing_pool(observed, kdes, not_valid_idx, nbands, nn, sbi_params, run_params)[0],
            noisy_idx, nbands, loc, scale, lims, sbi_params, run_params)
    ave_theta, _, timeout_flag, cnt = mc_posterior(draw_inputs, hatp_x_y, run_params)

    use_res_missing = int(bool(use_res_missing) and not timeout_flag)
    use_res_noisy = int(bool(use_res_noisy) and not timeout_flag)
    use_res = use_res_missing * use_res_noisy

    return ave_theta, use_res, use_res_missing, use_res_noisy, timeout_flag, cnt

def sbi_baseline(obs, run_params, sbi_params):
    '''standard sbi on the observation as is; wrong for ood noise, impossible for missing bands
    '''
    if run_params['verbose']:
        print('baseline sbi')

    flags = {'use_res' : 0, # 1 if sbi++ succeeds; 0 if otherwise.
             # below are for bookkeeping
             'timeout' : False,
             'use_res_missing' : 0, # 1 if sbi++ for missing bands succeeds
             'use_res_noisy' : 0, # 1 if sbi++ for noisy bands succeeds
             'noisy_data' : False, # true if sbi++ (noisy data) is called
             'missing_data' : False, # true if sbi++ (missing data) is called
             'lowsn_data' : False, # true if any band is given as a low-s/n flux
             'nsamp_missing' : -99, # number of mc samples drawn
             'nsamp_noisy' : -99, # number of mc samples drawn
            }

    y_obs = np.copy(obs['mags'])
    sig_obs = np.copy(obs['mags_unc'])
    # copy the observed data to be used by sbi
    obs['mags_sbi'] = y_obs
    obs['mags_unc_sbi'] = sig_obs

    x = np.concatenate([y_obs, sig_obs])
    ave_theta = draw_posterior(sbi_params['hatp_x_y'], x, run_params['np_baseline'], run_params['tmax_per_obj'])
    if ave_theta is None:
        flags['timeout'] = True
        ave_theta = np.array([np.nan])
        if run_params['verbose']:
            print('timeout!')
    else:
        flags['use_res'] = 1

    return ave_theta, obs, flags

def finite_number(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False

def sbi_pp(obs, run_params, sbi_params):
    '''wrapper for sbi++; this should be the only function needed to be called outside this script under normal circumstances

    obs: a dictionary at least containing
        - "mags": observed photometry, unit must match the training set
        - "mags_unc": observed uncertainty, unit must match the training set
        a band whose mag or uncertainty is not finite is treated as missing
      optionally, for upper limits and low s/n fluxes:
        - "lowsn_flux", "lowsn_flux_unc": per band flux and 1 sigma in maggies, nan for the other bands;
          a low-s/n band is imputed from neighbors and weighted by its gaussian likelihood in flux;
          an n-sigma upper limit f_lim can be given as 0 +/- f_lim / n.
          a low-s/n band must have a nan mag. needs sbi_params["mag_floor"], the asinh magnitude
          floor of the training set
      every array has one entry per training band, or ValueError is raised
    run_params: a dictionary at least containing
        - "nmc", "nposterior", "np_baseline", "ini_chi2", "max_chi2", "noisy_sig",
          "tmax_per_obj" (secs per mc input's posterior draws), "tmax_all" (mins per object), "verbose"
        - optionally "npool" (pool size for resampling) and "min_ess" (effective sample size below
          which a resampled fit, joint weighting or low-s/n, is flagged use_res = 0; default MIN_ESS)
    returns the posterior draws, a copy of obs with the working keys added (masks, sbi inputs),
    and the flags; the caller's obs is not changed
    '''
    obs = dict(obs) # working keys go into the returned copy; the caller's dict is left as given
    y_obs = np.copy(obs['mags'])
    sig_obs = np.copy(obs['mags_unc'])
    nbands = sbi_params['y_train'].shape[1]//2 # total number of bands
    # low-s/n bands carry a flux-space measurement in place of a magnitude
    lowsn_flux = np.asarray(obs.get('lowsn_flux', np.full(nbands, np.nan)), dtype=float)
    lowsn_flux_unc = np.asarray(obs.get('lowsn_flux_unc', np.full(nbands, np.nan)), dtype=float)
    for key, values in (('mags', y_obs), ('mags_unc', sig_obs), ('lowsn_flux', lowsn_flux),
                        ('lowsn_flux_unc', lowsn_flux_unc)):
        if np.ndim(values) != 1 or len(values) != nbands:
            raise ValueError(f'obs["{key}"] has {np.size(values)} values, the model was trained on {nbands} bands')
    lowsn_mask = np.isfinite(lowsn_flux)
    if np.any(lowsn_mask & ~(np.isfinite(lowsn_flux_unc) & (lowsn_flux_unc > 0))):
        raise ValueError('every low-s/n flux needs a finite, positive lowsn_flux_unc')
    if np.any(lowsn_mask & np.isfinite(y_obs)):
        raise ValueError('a band has both a magnitude and a low-s/n flux; set its mag to nan')
    if np.any(lowsn_mask) and not finite_number(sbi_params.get('mag_floor')):
        raise ValueError('low-s/n bands need sbi_params["mag_floor"], the asinh magnitude floor, as a finite number')
    obs['lowsn_flux'] = lowsn_flux
    obs['lowsn_flux_unc'] = lowsn_flux_unc
    obs['lowsn_mask'] = lowsn_mask

    # decide if we need to deal with missing bands; low-s/n bands are imputed like missing ones
    missing_mask = ~np.isfinite(y_obs) | ~np.isfinite(sig_obs) | lowsn_mask
    # decide if we need to deal with noisy bands
    noisy_mask = np.zeros_like(y_obs, dtype=bool)
    for jj in range(nbands):
        _toynoise = toy_noise(flux=y_obs[jj],
                              meds_sigs=sbi_params['toynoise_meds_sigs'],
                              stds_sigs=sbi_params['toynoise_stds_sigs'],
                              verbose=run_params['verbose'])
        noisy_mask[jj] = (sig_obs[jj]-_toynoise[1])/_toynoise[2] >= run_params['noisy_sig']
    noisy_mask &= ~missing_mask
    obs['missing_mask'] = missing_mask
    obs['noisy_mask'] = noisy_mask

    if not np.any(missing_mask) and not np.any(noisy_mask):
        return sbi_baseline(obs=obs, run_params=run_params, sbi_params=sbi_params)

    flags = {'use_res' : 0, # 1 if sbi++ succeeds; 0 if otherwise.
             # below are for bookkeeping
             'timeout' : False,
             'use_res_missing' : 0, # 1 if sbi++ for missing bands succeeds
             'use_res_noisy' : 0, # 1 if sbi++ for noisy bands succeeds
             'noisy_data' : bool(np.any(noisy_mask)), # true if sbi++ (noisy data) is called
             'missing_data' : bool(np.any(missing_mask)), # true if sbi++ (missing data) is called
             'lowsn_data' : bool(np.any(lowsn_mask)), # true if any band is given as a low-s/n flux
             'nsamp_missing' : -99, # number of mc samples drawn
             'nsamp_noisy' : -99, # number of mc samples drawn
            }

    # copy the observed data to be used by sbi; missing bands are filled in later
    obs['mags_sbi'] = y_obs
    obs['mags_unc_sbi'] = sig_obs

    if flags['missing_data'] and flags['noisy_data']:
        # one mc serves both: nsamp_missing and nsamp_noisy are the same count
        (ave_theta, flags['use_res'], flags['use_res_missing'], flags['use_res_noisy'], flags['timeout'],
         flags['nsamp_noisy']) = sbi_missing_and_noisy(obs=obs, run_params=run_params, sbi_params=sbi_params)
        flags['nsamp_missing'] = flags['nsamp_noisy']

    if flags['missing_data'] and not flags['noisy_data']:
        ave_theta, y_guess, use_res, flags['timeout'], flags['nsamp_missing'] = sbi_missingband(obs=obs, run_params=run_params, sbi_params=sbi_params)
        flags['use_res'] = flags['use_res_missing'] = int(bool(use_res))

    if not flags['missing_data'] and flags['noisy_data']:
        # mc the noisy bands
        ave_theta, use_res, flags['timeout'], flags['nsamp_noisy'] = sbi_mcnoise(obs=obs, run_params=run_params, sbi_params=sbi_params)
        flags['use_res'] = flags['use_res_noisy'] = int(bool(use_res))

    if len(ave_theta) == 0:
        return np.array([np.nan]), obs, flags
    return np.concatenate(ave_theta), obs, flags
