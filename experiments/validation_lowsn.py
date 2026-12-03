r'''
===============================================================================
validation_lowsn.py
runs sbi++ on the simulated test set with low-s/n bands (low s/n fluxes or upper limits)
===============================================================================
- asinh_mag: converts flux and its error to asinh magnitudes with the given zero point and floor
- choose_lowsn_bands: returns nlowsn distinct random bands brighter than detect_mag, sorted;
  empty if fewer are detected
- make_lowsn_obs: blanks the bands in mags and returns their flux-space measurements in maggies;
  'flux' scatters each true flux by f_true / snr, 'limit' reports 0 +/- f_true / snr
- censor_undetected: returns the fluxes with every value below nsig times its uncertainty set to 0
  (a non-detection entered as 0 +/- sigma); uncertainties are unchanged
- lowsn_best_fit: returns the training sed with the lowest reduced chi^2, the low-s/n bands
  entering through their flux-space chi^2
- run_object: returns chains, flags, run times, and mc inputs of every estimator for one object
- main: runs objects [start, stop) of the test set, writes an npz

estimators: clean (baseline on the unperturbed photometry, the reference for delta_sigma),
missing (the bands dropped, sbi++ missing-band branch), flux (the bands as low s/n fluxes),
limit (the bands as 1 sigma upper limits, 0 +/- f_true / snr), detect (the flux draw, with every
band measured below DETECT_NSIG sigma replaced by 0 +/- sigma; a realistic non-detection).
all five share the object, the bands, and the s/n. snr is drawn uniform in SNR_RANGE, per band.
the training set is assumed to use asinh magnitudes with a 35 mag floor (wang+23, sec. 1).

--seed fixes the objects' band and s/n draws; --mc_seed (default --seed) fixes the mc draws,
so a repeat with another --mc_seed measures the mc noise at fixed setup.
--estimators runs a subset; the inputs of each estimator do not depend on which others run.

usage:
    python experiments/validation_lowsn.py --start 0 --stop 50 --out results/lowsn/chunk0
    python experiments/validation_lowsn.py --nlowsn 3 --start 0 --stop 50 --out results/lowsn_n3/chunk0
    python experiments/validation_lowsn.py --estimators detect --start 0 --stop 50 --out results/lowsn_detect/chunk0
===============================================================================
'''
import argparse, os, time
import numpy as np
import torch
from scipy.interpolate import interp1d
import sbi_pp
from run_validation import recording_mc_inputs, nn_best_fit, pad_rows, fixed_draws

NKEEP = 1000
MAG_FLOOR = 35.0
DETECT_MAG = 31.0
SNR_RANGE = (0.5, 3.0)
DETECT_NSIG = 2.0
ESTIMATORS = ['clean', 'missing', 'flux', 'limit', 'detect']
RUN_PARAMS = dict(nmc=100, nposterior=50, np_baseline=NKEEP, ini_chi2=5, max_chi2=500, noisy_sig=3,
                  tmax_per_obj=120, tmax_all=30, verbose=False, npool=10000, min_ess=50)


def asinh_mag(flux, flux_err, zp, floor=MAG_FLOOR):
    softening = 10 ** (-0.4 * floor)
    maggies = np.asarray(flux, dtype=float) * 10 ** (-0.4 * zp)
    maggies_err = np.asarray(flux_err, dtype=float) * 10 ** (-0.4 * zp)
    pogson = 2.5 / np.log(10)
    mag = -pogson * (np.arcsinh(maggies / (2 * softening)) + np.log(softening))
    mag_err = pogson * maggies_err / np.sqrt(maggies ** 2 + 4 * softening ** 2)
    return mag, mag_err


def choose_lowsn_bands(mags, rng, nlowsn, detect_mag=DETECT_MAG):
    candidates = np.where(mags < detect_mag)[0]
    if len(candidates) < nlowsn:
        return np.array([], dtype=int)
    return np.sort(rng.choice(candidates, nlowsn, replace=False))


def make_lowsn_obs(mags, uncs, bands, snrs, mode, rng):
    f_true = sbi_pp.asinh_mag_to_maggies(mags[bands], MAG_FLOOR)
    mags_obs, uncs_obs = mags.copy(), uncs.copy()
    mags_obs[bands], uncs_obs[bands] = np.nan, np.nan
    flux, flux_unc = np.full(len(mags), np.nan), np.full(len(mags), np.nan)
    flux_unc[bands] = f_true / snrs
    flux[bands] = f_true + rng.normal(0, flux_unc[bands]) if mode == 'flux' else 0.0
    return mags_obs, uncs_obs, flux, flux_unc


def censor_undetected(flux, flux_unc, nsig):
    return np.where(flux < nsig * flux_unc, 0.0, flux)


def lowsn_best_fit(y_train, mags_obs, uncs_obs, flux, flux_unc):
    nbands = len(mags_obs)
    valid = np.where(np.isfinite(mags_obs))[0]
    obs = dict(lowsn_mask=np.isfinite(flux), lowsn_flux=flux, lowsn_flux_unc=flux_unc)
    chi2 = sbi_pp.chi2dof(y_train[:, valid], mags_obs[valid], uncs_obs[valid]) * len(valid)
    chi2_cens, ncens = sbi_pp.lowsn_chi2(y_train[:, :nbands], obs, MAG_FLOOR)
    return y_train[np.argmin((chi2 + chi2_cens) / (len(valid) + ncens)), :nbands]


def run_object(plan, sbi_params, seed, rng):
    out = {}
    for name, obs_in in plan:
        np.random.seed(seed)
        torch.manual_seed(seed)
        obs = {kk: vv.copy() for kk, vv in obs_in.items()}
        store = []
        tic = time.time()
        with recording_mc_inputs(store):
            chain, obs, flags = sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=sbi_params)
        inputs = store[-1] if store else np.full((1, 2 * len(obs['mags'])), np.nan)
        ntheta = sbi_params['hatp_x_y'].prior.event_shape[0]
        out[name] = dict(chain=fixed_draws(chain, NKEEP, ntheta, rng), use_res=int(flags.get('use_res', 1)),
                         seconds=time.time() - tic, inputs=pad_rows(inputs, RUN_PARAMS['nmc']))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='data/anpe_i20.pt')
    parser.add_argument('--train', default='data/train.i20.npz')
    parser.add_argument('--test', default='data/test.i20.npz')
    parser.add_argument('--noise', default='data/toy_noise_xy.i20.txt')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int, default=50)
    parser.add_argument('--nsave', type=int, default=5)
    parser.add_argument('--nlowsn', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--mc_seed', type=int, default=None, help='seed of the sbi++ mc draws; defaults to --seed')
    parser.add_argument('--estimators', nargs='+', default=ESTIMATORS, choices=ESTIMATORS)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    train, test = np.load(args.train), np.load(args.test)
    x_train, y_train = train['x'], train['y']
    nbands = y_train.shape[1] // 2
    posterior = sbi_pp.load_posterior(args.model, x_train, y_train, 500, 15, device='cpu')
    noise_x, noise_y = np.loadtxt(args.noise, dtype=float, unpack=True)
    meds_sigs = interp1d(noise_x, noise_y, kind='slinear', fill_value='extrapolate')
    sbi_params = dict(y_train=y_train, hatp_x_y=posterior, mag_floor=MAG_FLOOR,
                      toynoise_meds_sigs=meds_sigs, toynoise_stds_sigs=meds_sigs)

    out = {}
    index = []
    for ii in range(args.start, min(args.stop, len(test['x']))):
        obj_rng = np.random.default_rng([args.seed, ii])
        mags, uncs = test['y'][ii, :nbands], test['y'][ii, nbands:]
        bands = choose_lowsn_bands(mags, obj_rng, args.nlowsn)
        if len(bands) == 0:
            print(f'{ii} skipped: fewer than {args.nlowsn} bands brighter than {DETECT_MAG}', flush=True)
            continue
        snr = obj_rng.uniform(*SNR_RANGE, size=args.nlowsn)
        mags_obs, uncs_obs, flux_f, flux_unc = make_lowsn_obs(mags, uncs, bands, snr, 'flux', obj_rng)
        _, _, flux_l, _ = make_lowsn_obs(mags, uncs, bands, snr, 'limit', obj_rng)
        flux_d = censor_undetected(flux_f, flux_unc, DETECT_NSIG)
        plan = [('clean', dict(mags=mags, mags_unc=uncs)),
                ('missing', dict(mags=mags_obs, mags_unc=uncs_obs)),
                ('flux', dict(mags=mags_obs, mags_unc=uncs_obs, lowsn_flux=flux_f, lowsn_flux_unc=flux_unc)),
                ('limit', dict(mags=mags_obs, mags_unc=uncs_obs, lowsn_flux=flux_l, lowsn_flux_unc=flux_unc)),
                ('detect', dict(mags=mags_obs, mags_unc=uncs_obs, lowsn_flux=flux_d, lowsn_flux_unc=flux_unc))]
        plan = [(nn, oo) for nn, oo in plan if nn in args.estimators]
        mc_seed = args.seed if args.mc_seed is None else args.mc_seed
        results = run_object(plan, sbi_params, mc_seed + ii, obj_rng)

        index.append(ii)
        row = dict(theta=test['x'][ii], mags_clean=mags, uncs_clean=uncs, mags_obs=mags_obs, uncs_obs=uncs_obs,
                   lowsn_bands=bands, snr=snr, flux_flux=flux_f[bands], flux_limit=flux_l[bands],
                   flux_detect=flux_d[bands],
                   flux_unc=flux_unc[bands],
                   bestfit_missing=nn_best_fit(y_train, mags_obs, uncs_obs),
                   bestfit_flux=lowsn_best_fit(y_train, mags_obs, uncs_obs, flux_f, flux_unc),
                   bestfit_limit=lowsn_best_fit(y_train, mags_obs, uncs_obs, flux_l, flux_unc),
                   bestfit_detect=lowsn_best_fit(y_train, mags_obs, uncs_obs, flux_d, flux_unc))
        for key, val in row.items():
            out.setdefault(key, []).append(val)
        for name, res in results.items():
            for key in ['chain', 'use_res', 'seconds'] + (['inputs'] if len(index) <= args.nsave else []):
                out.setdefault(f'{key}_{name}', []).append(res[key])
        print(f'{ii} z_true {test["x"][ii, 0]:.3f} bands {bands} snr {np.round(snr, 2)} ' +
              ' '.join(f'{nn} {np.nanmedian(rr["chain"][:, 0]):.3f}/{rr["use_res"]}' for nn, rr in results.items()) +
              f' {sum(rr["seconds"] for rr in results.values()):.0f} s', flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, index=np.array(index), **{kk: np.array(vv) for kk, vv in out.items()})
    print(f'saved {os.path.abspath(args.out)}.npz')


if __name__ == '__main__':
    main()
