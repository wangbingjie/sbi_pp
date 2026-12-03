r'''
===============================================================================
run_validation.py
runs sbi++ on the simulated test set with one noisy band, one missing band, or both,
following the validation tests of wang+23 (sec. 4.2)
===============================================================================
- choose_bands: returns the indices of the noisy and missing bands for one object, per mode
- make_bad_obs: inflates the uncertainty of the noisy bands (adding the matching extra noise)
  and blanks the missing bands; returns new arrays
- recording_mc_inputs: context manager that appends the sbi inputs each mc_posterior call used to a list
- nn_best_fit: returns the training sed with the lowest reduced chi^2 over the valid bands
- pad_rows: returns an array with exactly n rows, truncated or padded with nan
- fixed_draws: returns nkeep rows of a chain, for storage; a failed fit (timeout, empty, or non-finite)
  returns an all-nan (nkeep, ntheta) block, so every object stores the same shape
- run_object: returns chains, flags, run times, and mc inputs of every estimator for one object
- main: runs objects [start, stop) of the test set, writes an npz

estimators: clean (baseline on the unperturbed photometry, the reference for delta_sigma),
naive (baseline on the perturbed photometry; noisy mode only), equal (sbi++ as in the paper),
resampled (sbi++ with the joint p(x*) resampling; modes with a noisy band only).

the paper inflates "the noise by 5 sigma in a random band"; here the noisy band gets
sigma_o = inflate * (toy-noise median at its magnitude), inflate = 5 by default. this reading
of the paper's wording is an interpretation.

usage:
    python experiments/run_validation.py --mode noisy --start 0 --stop 50 --out results/validation/noisy_chunk0
===============================================================================
'''
import argparse, contextlib, os, time
import numpy as np
import torch
from scipy.interpolate import interp1d
import sbi_pp
from compare_weights import make_noisy_obs, make_missing_obs

NKEEP = 1000
RUN_PARAMS = dict(nmc=100, nposterior=50, np_baseline=NKEEP, ini_chi2=5, max_chi2=500, noisy_sig=3,
                  tmax_per_obj=120, tmax_all=30, verbose=False, npool=10000)


def choose_bands(nbands, mode, rng):
    picks = rng.choice(nbands, 2, replace=False)
    noisy = picks[:1] if mode in ['noisy', 'both'] else picks[:0]
    missing = picks[1:] if mode in ['missing', 'both'] else picks[:0]
    return noisy, missing


def make_bad_obs(mags, uncs, noisy_idx, missing_idx, inflate, meds_sigs, rng):
    if len(noisy_idx):
        mags, uncs = make_noisy_obs(mags, uncs, noisy_idx, inflate, meds_sigs, rng)
    return make_missing_obs(mags, uncs, missing_idx)


@contextlib.contextmanager
def recording_mc_inputs(store):
    original = sbi_pp.mc_posterior

    def recorder(draw_inputs, hatp_x_y, run_params):
        out = original(draw_inputs, hatp_x_y, run_params)
        store.append(np.asarray(out[1]))
        return out

    sbi_pp.mc_posterior = recorder
    try:
        yield store
    finally:
        sbi_pp.mc_posterior = original


def nn_best_fit(y_train, mags, uncs):
    nbands = len(mags)
    valid = np.where(np.isfinite(mags))[0]
    chi2 = sbi_pp.chi2dof(y_train[:, valid], mags[valid], uncs[valid])
    return y_train[np.argmin(chi2), :nbands]


def pad_rows(arr, nrows):
    arr = np.asarray(arr, dtype=float).reshape(-1, arr.shape[-1])[:nrows]
    return np.vstack([arr, np.full((nrows - len(arr), arr.shape[1]), np.nan)])


def fixed_draws(chain, nkeep, ntheta, rng):
    chain = np.atleast_2d(chain)
    if chain.shape[1] != ntheta or len(chain) == 0 or not np.all(np.isfinite(chain)):
        return np.full((nkeep, ntheta), np.nan, dtype=np.float32)
    rows = rng.choice(len(chain), nkeep, replace=len(chain) < nkeep)
    return chain[rows].astype(np.float32)


def run_object(mags, uncs, mags_bad, uncs_bad, has_noisy, mode, sbi_params, log_mag_density, seed, rng):
    plan = [('clean', mags, uncs, {}), ('equal', mags_bad, uncs_bad, {})]
    if mode == 'noisy':
        plan.append(('naive', mags_bad, uncs_bad, {}))
    if has_noisy:
        plan.append(('resampled', mags_bad, uncs_bad, dict(log_mag_density=log_mag_density)))
    out = {}
    for name, mm, uu, extra in plan:
        np.random.seed(seed)
        torch.manual_seed(seed)
        obs = dict(mags=mm.copy(), mags_unc=uu.copy())
        store = []
        tic = time.time()
        with recording_mc_inputs(store):
            if name == 'naive':
                chain, obs, flags = sbi_pp.sbi_baseline(obs=obs, run_params=RUN_PARAMS, sbi_params=sbi_params)
            else:
                chain, obs, flags = sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS,
                                                  sbi_params=dict(sbi_params, **extra))
        inputs = store[-1] if store else np.full((1, 2 * len(mags)), np.nan)
        ntheta = sbi_params['hatp_x_y'].prior.event_shape[0]
        out[name] = dict(chain=fixed_draws(chain, NKEEP, ntheta, rng), use_res=int(flags.get('use_res', 1)),
                         seconds=time.time() - tic, inputs=pad_rows(inputs, RUN_PARAMS['nmc']))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['noisy', 'missing', 'both'], required=True)
    parser.add_argument('--model', default='data/anpe_i20.pt')
    parser.add_argument('--train', default='data/train.i20.npz')
    parser.add_argument('--test', default='data/test.i20.npz')
    parser.add_argument('--noise', default='data/toy_noise_xy.i20.txt')
    parser.add_argument('--inflate', type=float, default=5.0)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int, default=50)
    parser.add_argument('--nsave', type=int, default=5)
    parser.add_argument('--density_nmax', type=int, default=200000)
    parser.add_argument('--density_epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    train, test = np.load(args.train), np.load(args.test)
    x_train, y_train = train['x'], train['y']
    nbands = y_train.shape[1] // 2
    posterior = sbi_pp.load_posterior(args.model, x_train, y_train, 500, 15, device='cpu')
    noise_x, noise_y = np.loadtxt(args.noise, dtype=float, unpack=True)
    meds_sigs = interp1d(noise_x, noise_y, kind='slinear', fill_value='extrapolate')
    sbi_params = dict(y_train=y_train, hatp_x_y=posterior,
                      toynoise_meds_sigs=meds_sigs, toynoise_stds_sigs=meds_sigs)
    rng = np.random.default_rng(args.seed)
    density_rows = rng.permutation(len(y_train))[:args.density_nmax]
    log_mag_density = sbi_pp.train_mag_density(y_train[density_rows, :nbands], epochs=args.density_epochs)

    index = np.arange(args.start, min(args.stop, len(test['x'])))
    out = {kk: [] for kk in ['theta', 'mags_clean', 'uncs_clean', 'mags_obs', 'uncs_obs', 'noisy_band',
                             'missing_band', 'bestfit_mags']}
    for ii in index:
        obj_rng = np.random.default_rng([args.seed, ii])
        mags, uncs = test['y'][ii, :nbands], test['y'][ii, nbands:]
        noisy_idx, missing_idx = choose_bands(nbands, args.mode, obj_rng)
        mags_bad, uncs_bad = make_bad_obs(mags, uncs, noisy_idx, missing_idx, args.inflate, meds_sigs, obj_rng)
        results = run_object(mags, uncs, mags_bad, uncs_bad, len(noisy_idx) > 0, args.mode, sbi_params,
                             log_mag_density, args.seed + ii, obj_rng)
        for key, val in zip(['theta', 'mags_clean', 'uncs_clean', 'mags_obs', 'uncs_obs'],
                            [test['x'][ii], mags, uncs, mags_bad, uncs_bad]):
            out[key].append(val)
        out['noisy_band'].append(noisy_idx[0] if len(noisy_idx) else -1)
        out['missing_band'].append(missing_idx[0] if len(missing_idx) else -1)
        out['bestfit_mags'].append(nn_best_fit(y_train, mags_bad, uncs_bad))
        for name, res in results.items():
            for key in ['chain', 'use_res', 'seconds'] + (['inputs'] if ii - args.start < args.nsave else []):
                out.setdefault(f'{key}_{name}', []).append(res[key])
        print(f'{ii} z_true {test["x"][ii, 0]:.3f} ' +
              ' '.join(f'{nn} {np.nanmedian(rr["chain"][:, 0]):.3f}' for nn, rr in results.items()) +
              f' {sum(rr["seconds"] for rr in results.values()):.0f} s', flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, index=index, mode=args.mode, inflate=args.inflate,
             **{kk: np.array(vv) for kk, vv in out.items()})
    print(f'saved {os.path.abspath(args.out)}.npz')


if __name__ == '__main__':
    main()
