r'''
===============================================================================
compare_weights.py
compares equal-weight and joint-weight sbi++ mc estimators on a validation set
===============================================================================
equal weights (the code): q(theta) = (1/m) \sum_j p(theta | x*_j)
joint weights (the paper equation): q(theta) \propto \sum_j p(theta | x*_j) w_j, with
    noisy bands:   w_j = p(x*_j), so each term is p(theta, x*_j)
    missing bands: w_j = p(x*_j) / Q(x*_m,j), Q being the neighbor kde the draws come from
joint resampled (sbi_mcnoise with log_mag_density): x*_j resampled from a pool by p(x*), equal weights
p(x*) is a density over the magnitudes only, fit by an unconditional flow on y_train.

- component_logprob: returns log p(theta | x*_j) for every draw, corrected for prior leakage
- mixture_logprob: returns log q(theta) from per-draw log probs and log weights
- effective_sample_size: returns the kish effective sample size of a set of log weights
- weighted_rank: returns the weighted fraction of posterior samples below the truth, per parameter
- weighted_median: returns the weighted posterior median, per parameter
- weighted_std: returns the weighted posterior standard deviation, per parameter
- make_noisy_obs: inflates the uncertainty of chosen bands and adds the matching extra noise
- make_missing_obs: blanks chosen bands
- draw_inputs: returns m sbi++ inputs and their log weights for one observation
- draw_resampled_inputs: returns m inputs resampled from a truncated-gaussian pool by p(x*), and the unique count
- equal_weight_samples: returns equally weighted posterior samples drawn from a weighted mixture
- score_object: returns log q(theta_true), ranks, widths, and median errors for one estimator
- summarize: prints mean and median log q, 68% and 95% coverage, median width ratio, and median ess
  of one estimator; for the resampled estimator the ess column is the number of distinct mc inputs
- main: reads the model and data, scores every estimator, prints a table, saves per-object results

usage:
    python experiments/compare_weights.py --model data/anpe_i20.pt --train data/train.i20.npz \
        --test data/test.i20.npz --noise data/toy_noise_xy.i20.txt --mode noisy
===============================================================================
'''
import argparse
import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.special import logsumexp

import sbi_pp

RUN_PARAMS = dict(ini_chi2=5, max_chi2=500, verbose=False)


def component_logprob(posterior, theta, inputs, nleak=1000):
    estimator = posterior.posterior_estimator
    xs = torch.as_tensor(inputs, dtype=torch.float32)
    theta_rep = torch.as_tensor(theta, dtype=torch.float32).expand(len(xs), -1).unsqueeze(0)
    with torch.no_grad():
        log_prob = estimator.log_prob(theta_rep, xs)[0].numpy()
        samples = estimator.sample((nleak,), xs)
    accept = posterior.prior.support.check(samples).float().mean(dim=0).numpy()
    # floor of one accepted draw keeps the correction finite
    return log_prob - np.log(np.maximum(accept, 1.0 / nleak))


def mixture_logprob(log_comp, log_weights):
    return logsumexp(log_weights + log_comp) - logsumexp(log_weights)


def effective_sample_size(log_weights):
    weights = np.exp(log_weights - np.max(log_weights))
    return weights.sum() ** 2 / np.sum(weights ** 2)


def weighted_rank(samples, sample_log_weights, theta):
    weights = np.exp(sample_log_weights - logsumexp(sample_log_weights))
    return np.sum(weights[:, None] * (samples < theta[None, :]), axis=0)


def weighted_median(samples, sample_log_weights):
    weights = np.exp(sample_log_weights - logsumexp(sample_log_weights))
    order = np.argsort(samples, axis=0)
    cdf = np.cumsum(weights[order], axis=0)
    first_above = np.argmax(cdf >= 0.5, axis=0)
    columns = np.arange(samples.shape[1])
    return samples[order[first_above, columns], columns]


def weighted_std(samples, sample_log_weights):
    weights = np.exp(sample_log_weights - logsumexp(sample_log_weights))
    mean = np.sum(weights[:, None] * samples, axis=0)
    return np.sqrt(np.sum(weights[:, None] * (samples - mean) ** 2, axis=0))


def make_noisy_obs(mags, uncs, bands, inflate, meds_sigs, rng):
    sig_new = inflate * meds_sigs(mags[bands])
    mags, uncs = mags.copy(), uncs.copy()
    mags[bands] += rng.normal(0, np.sqrt(np.maximum(sig_new ** 2 - uncs[bands] ** 2, 0)))
    uncs[bands] = sig_new
    return mags, uncs


def make_missing_obs(mags, uncs, bands):
    mags, uncs = mags.copy(), uncs.copy()
    mags[bands] = np.nan
    uncs[bands] = np.nan
    return mags, uncs


def draw_inputs(mags, uncs, bad_bands, mode, nmc, sbi_params, log_mag_density):
    nbands = len(mags)
    obs = dict(mags_sbi=mags, mags_unc_sbi=uncs,
               missing_mask=~np.isfinite(mags), noisy_mask=np.zeros(nbands, dtype=bool))
    observed = np.concatenate([mags, uncs])
    if mode == 'noisy':
        noisy_idx = np.sort(bad_bands)
        obs['noisy_mask'][noisy_idx] = True
        lims, use_res = sbi_pp.lim_of_noisy_guass(obs, RUN_PARAMS, sbi_params)
        inputs = sbi_pp.draw_noisy_pool(observed, noisy_idx, nbands, mags[noisy_idx], uncs[noisy_idx], lims,
                                        nmc, sbi_params, RUN_PARAMS)
        log_weights = log_mag_density(inputs[:, :nbands])
    else:
        missing_idx = np.where(obs['missing_mask'])[0]
        kdes, use_res = sbi_pp.gauss_approx_missingband(obs, RUN_PARAMS, sbi_params, chi2_step=10)
        inputs, log_q = sbi_pp.draw_missing_pool(observed, kdes, missing_idx, nbands, nmc, sbi_params, RUN_PARAMS)
        log_weights = log_mag_density(inputs[:, :nbands]) - log_q
    return inputs, log_weights, use_res


def draw_resampled_inputs(mags, uncs, bad_bands, nmc, npool, sbi_params, log_mag_density):
    nbands = len(mags)
    noisy_idx = np.sort(bad_bands)
    obs = dict(mags_sbi=mags, mags_unc_sbi=uncs, missing_mask=np.zeros(nbands, dtype=bool),
               noisy_mask=np.isin(np.arange(nbands), noisy_idx))
    lims, _ = sbi_pp.lim_of_noisy_guass(obs, RUN_PARAMS, sbi_params)
    pool = sbi_pp.draw_noisy_pool(np.concatenate([mags, uncs]), noisy_idx, nbands, mags[noisy_idx],
                                  uncs[noisy_idx], lims, npool, sbi_params, RUN_PARAMS)
    pool_log_density = log_mag_density(pool[:, :nbands])
    inputs = sbi_pp.resample_by_density(pool, pool_log_density, nmc)
    return inputs, len(np.unique(inputs[:, noisy_idx[0]]))


def equal_weight_samples(samples, log_weights, nsample, rng):
    nmc, nposterior = samples.shape[:2]
    flat = samples.reshape(nmc * nposterior, -1)
    probs = np.exp(np.repeat(log_weights, nposterior) - np.max(log_weights))
    return flat[rng.choice(len(flat), nsample, p=probs / probs.sum())]


def score_object(log_comp, log_weights, samples, theta):
    nmc, nposterior = samples.shape[:2]
    flat = samples.reshape(nmc * nposterior, -1)
    sample_log_weights = np.repeat(log_weights, nposterior)
    return dict(log_q=mixture_logprob(log_comp, log_weights),
                rank=weighted_rank(flat, sample_log_weights, theta),
                width=weighted_std(flat, sample_log_weights),
                median_err=weighted_median(flat, sample_log_weights) - theta,
                ess=effective_sample_size(log_weights))


def summarize(name, rows, ref_width):
    log_q = np.array([rr['log_q'] for rr in rows])
    rank = np.array([rr['rank'] for rr in rows])
    width = np.array([rr['width'] for rr in rows]) / ref_width
    ess = np.array([rr['ess'] for rr in rows])
    print(f'{name:24s} {log_q.mean():9.3f} {np.median(log_q):9.3f} '
          f'{np.mean(np.abs(rank - 0.5) < 0.34):6.3f} {np.mean(np.abs(rank - 0.5) < 0.475):6.3f} '
          f'{np.median(width):8.2f} {np.median(ess):6.1f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--train', required=True)
    parser.add_argument('--test', required=True)
    parser.add_argument('--noise', required=True)
    parser.add_argument('--nhidden', type=int, default=500)
    parser.add_argument('--nblocks', type=int, default=15)
    parser.add_argument('--mode', choices=['noisy', 'missing'], default='noisy')
    parser.add_argument('--nbands_bad', type=int, default=3)
    parser.add_argument('--inflate', type=float, default=5.0)
    parser.add_argument('--nobj', type=int, default=200)
    parser.add_argument('--nmc', type=int, default=100)
    parser.add_argument('--nposterior', type=int, default=50)
    parser.add_argument('--density_epochs', type=int, default=20)
    parser.add_argument('--density_nmax', type=int, default=200000)
    parser.add_argument('--nleak', type=int, default=1000)
    parser.add_argument('--npool', type=int, default=10000)
    parser.add_argument('--nsave', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='compare_weights.npz')
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train, test = np.load(args.train), np.load(args.test)
    x_train, y_train = train['x'], train['y']
    nbands = y_train.shape[1] // 2
    posterior = sbi_pp.load_posterior(args.model, x_train, y_train, args.nhidden, args.nblocks,
                                      device='cpu')
    noise_x, noise_y = np.loadtxt(args.noise, dtype=float, unpack=True)
    meds_sigs = interp1d(noise_x, noise_y, kind='slinear', fill_value='extrapolate')
    sbi_params = dict(y_train=y_train, hatp_x_y=posterior,
                      toynoise_meds_sigs=meds_sigs, toynoise_stds_sigs=meds_sigs)
    density_rows = rng.permutation(len(y_train))[:args.density_nmax]
    log_mag_density = sbi_pp.train_mag_density(y_train[density_rows, :nbands], epochs=args.density_epochs)
    print('magnitude density trained', flush=True)

    names = ['clean sbi (reference)', 'equal weights (code)', 'joint weights (paper)']
    if args.mode == 'noisy':
        names.append('resampled joint (new)')
    saved = dict(theta=[], mags_clean=[], uncs_clean=[], mags_obs=[], uncs_obs=[], bands=[],
                 **{f'samples_{nn.split()[0]}': [] for nn in names},
                 inputs_equal=[], log_joint=[], inputs_resampled=[])
    results = {nn: [] for nn in names}
    use_res = []
    for ii in range(min(args.nobj, len(test['x']))):
        theta = test['x'][ii]
        mags, uncs = test['y'][ii, :nbands], test['y'][ii, nbands:]
        bands = rng.choice(nbands, args.nbands_bad, replace=False)
        if args.mode == 'noisy':
            mags_bad, uncs_bad = make_noisy_obs(mags, uncs, bands, args.inflate, meds_sigs, rng)
        else:
            mags_bad, uncs_bad = make_missing_obs(mags, uncs, bands)

        clean_input = test['y'][ii][None, :]
        clean_samples = posterior.sample_batched((args.nmc * args.nposterior // 10,),
                                                 x=torch.as_tensor(clean_input, dtype=torch.float32),
                                                 show_progress_bars=False).numpy()[:, 0][None]
        results[names[0]].append(score_object(component_logprob(posterior, theta, clean_input, args.nleak),
                                              np.zeros(1), clean_samples, theta))

        inputs, log_joint, ok = draw_inputs(mags_bad, uncs_bad, bands, args.mode, args.nmc,
                                            sbi_params, log_mag_density)
        use_res.append(ok)
        log_comp = component_logprob(posterior, theta, inputs, args.nleak)
        samples = posterior.sample_batched((args.nposterior,), x=torch.as_tensor(inputs, dtype=torch.float32),
                                           show_progress_bars=False).numpy().transpose(1, 0, 2)
        results[names[1]].append(score_object(log_comp, np.zeros(args.nmc), samples, theta))
        results[names[2]].append(score_object(log_comp, log_joint, samples, theta))
        if args.mode == 'noisy':
            inputs_rs, n_unique = draw_resampled_inputs(mags_bad, uncs_bad, bands, args.nmc, args.npool,
                                                        sbi_params, log_mag_density)
            samples_rs = posterior.sample_batched((args.nposterior,),
                                                  x=torch.as_tensor(inputs_rs, dtype=torch.float32),
                                                  show_progress_bars=False).numpy().transpose(1, 0, 2)
            row = score_object(component_logprob(posterior, theta, inputs_rs, args.nleak),
                               np.zeros(args.nmc), samples_rs, theta)
            row['ess'] = n_unique
            results[names[3]].append(row)

        if ii < args.nsave:
            for key, val in zip(['theta', 'mags_clean', 'uncs_clean', 'mags_obs', 'uncs_obs', 'bands'],
                                [theta, mags, uncs, mags_bad, uncs_bad, np.sort(bands)]):
                saved[key].append(val)
            nplot = args.nmc * args.nposterior
            saved['samples_clean'].append(clean_samples[0])
            saved['samples_equal'].append(equal_weight_samples(samples, np.zeros(args.nmc), nplot, rng))
            saved['samples_joint'].append(equal_weight_samples(samples, log_joint, nplot, rng))
            saved['inputs_equal'].append(inputs)
            saved['log_joint'].append(log_joint)
            if args.mode == 'noisy':
                saved['samples_resampled'].append(equal_weight_samples(samples_rs, np.zeros(args.nmc), nplot, rng))
                saved['inputs_resampled'].append(inputs_rs)
        if (ii + 1) % 20 == 0:
            print(f'{ii + 1} objects done', flush=True)

    ref_width = np.array([rr['width'] for rr in results[names[0]]])
    print(f'\nmode={args.mode} nbands_bad={args.nbands_bad} inflate={args.inflate} '
          f'nobj={len(use_res)} nmc={args.nmc} neighbor search ok: {np.mean(use_res):.2f}')
    print(f'{"estimator":24s} {"<log q>":>9s} {"med logq":>9s} {"cov68":>6s} {"cov95":>6s} '
          f'{"w/w_clean":>8s} {"ess":>6s}')
    for nn in names:
        summarize(nn, results[nn], ref_width)
    np.savez(args.out, **{f'{nn.split()[0]}_{key}': np.array([rr[key] for rr in results[nn]])
                          for nn in names for key in ['log_q', 'rank', 'width', 'ess', 'median_err']})
    print(f'per-object results: {args.out}')
    posterior_out = args.out.replace('.npz', '_posteriors.npz')
    np.savez(posterior_out, **{key: np.array(val) for key, val in saved.items() if len(val)})
    print(f'saved posteriors for plotting: {posterior_out}')


if __name__ == '__main__':
    main()
