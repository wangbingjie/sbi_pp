r'''
===============================================================================
run_uncover.py
runs sbi++ with equal weights and with joint resampling on uncover objects with z_spec
===============================================================================
- asinh_mag: converts catalog fluxes (10 njy, zp 28.9) to asinh ab magnitudes with a 35 mag floor,
  returns magnitudes and their errors; nan fluxes stay nan (treated as missing by sbi_pp)
- select_spec_sample: returns ids, z_spec, fluxes, and errors of use_phot = 1 objects with z_spec > 0
- fixed_draws: returns nkeep rows of a chain, for storage; a failed fit (timeout, empty, or non-finite)
  returns an all-nan (nkeep, ntheta) block, so every object stores the same shape
- main: runs each object in [start, stop), writes chains and flags to an npz

the band order of the trained model is that of the training set: filternames in create_sed_pbeta.py
and create_full_h5.ipynb (github.com/wangbingjie/sbi_uncover, branch apjl), with f150w before f160w.
the noise-free missing-only branch has no joint option, so objects that are in distribution or only
miss bands are run once and copied to both estimators.

usage:
    python experiments/run_uncover.py --catalog path/to/uncover_catalog.fits --start 0 --stop 100 --out results/uncover/chunk0
===============================================================================
'''
import argparse, os, time
import numpy as np
import torch
from astropy.table import Table
from scipy.interpolate import interp1d
import sbi_pp

BANDS = ['f435w', 'f606w', 'f814w', 'f105w', 'f125w', 'f140w', 'f150w',
         'f160w', 'f200w', 'f277w', 'f356w', 'f444w']
ZP = 28.9
MAG_FLOOR = 35.0
NKEEP = 1000
RUN_PARAMS = dict(nmc=100, nposterior=50, np_baseline=NKEEP, ini_chi2=5, max_chi2=500, noisy_sig=3,
                  tmax_per_obj=120, tmax_all=30, verbose=False, npool=10000)


def asinh_mag(flux, flux_err, zp=ZP, floor=MAG_FLOOR):
    softening = 10 ** (-0.4 * floor)
    maggies = np.asarray(flux, dtype=float) * 10 ** (-0.4 * zp)
    maggies_err = np.asarray(flux_err, dtype=float) * 10 ** (-0.4 * zp)
    pogson = 2.5 / np.log(10)
    mag = -pogson * (np.arcsinh(maggies / (2 * softening)) + np.log(softening))
    mag_err = pogson * maggies_err / np.sqrt(maggies ** 2 + 4 * softening ** 2)
    return mag, mag_err


def select_spec_sample(table, bands):
    z_spec = np.asarray(table['z_spec'], dtype=float)
    keep = (np.asarray(table['use_phot']) == 1) & np.isfinite(z_spec) & (z_spec > 0)
    flux = np.stack([np.asarray(table['f_' + bb], dtype=float)[keep] for bb in bands], axis=1)
    err = np.stack([np.asarray(table['e_' + bb], dtype=float)[keep] for bb in bands], axis=1)
    return np.asarray(table['id'])[keep], z_spec[keep], flux, err


def fixed_draws(chain, nkeep, ntheta, rng):
    chain = np.atleast_2d(chain)
    if chain.shape[1] != ntheta or len(chain) == 0 or not np.all(np.isfinite(chain)):
        return np.full((nkeep, ntheta), np.nan, dtype=np.float32)
    rows = rng.choice(len(chain), nkeep, replace=len(chain) < nkeep)
    return chain[rows].astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--catalog', required=True, help='uncover dr photometric catalog (fits)')
    parser.add_argument('--model', default='data/anpe_i20.pt')
    parser.add_argument('--train', default='data/train.i20.npz')
    parser.add_argument('--noise', default='data/toy_noise_xy.i20.txt')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int, default=None)
    parser.add_argument('--density_nmax', type=int, default=200000)
    parser.add_argument('--density_epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    train = np.load(args.train)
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

    ids, z_spec, flux, err = select_spec_sample(Table.read(args.catalog), BANDS)
    mags, uncs = asinh_mag(flux, err)
    stop = len(ids) if args.stop is None else min(args.stop, len(ids))
    index = np.arange(args.start, stop)

    out = {kk: [] for kk in ['chain_equal', 'chain_resampled', 'noisy_data', 'missing_data',
                             'use_res_equal', 'use_res_resampled', 'seconds_equal', 'seconds_resampled']}
    for ii in index:
        results = {}
        for name, extra in [('equal', {}), ('resampled', dict(log_mag_density=log_mag_density))]:
            np.random.seed(args.seed + ii)
            torch.manual_seed(args.seed + ii)
            obs = dict(mags=mags[ii].copy(), mags_unc=uncs[ii].copy())
            tic = time.time()
            chain, obs, flags = sbi_pp.sbi_pp(obs=obs, run_params=RUN_PARAMS, sbi_params=dict(sbi_params, **extra))
            draws = fixed_draws(chain, NKEEP, x_train.shape[1], rng)[:, :3]
            results[name] = (draws, flags, time.time() - tic)
            if not np.any(obs['noisy_mask']):
                # no noisy band: the joint option is not used, so both estimators coincide
                results['resampled'] = (draws, flags, 0.0)
                break
        for name, (draws, flags, seconds) in results.items():
            out[f'chain_{name}'].append(draws)
            out[f'use_res_{name}'].append(int(flags.get('use_res', 1)))
            out[f'seconds_{name}'].append(seconds)
        out['noisy_data'].append(bool(np.any(obs['noisy_mask'])))
        out['missing_data'].append(bool(np.any(obs['missing_mask'])))
        print(f'{ii} id {ids[ii]} z_spec {z_spec[ii]:.3f} noisy {out["noisy_data"][-1]} '
              f'missing {out["missing_data"][-1]} '
              f'z_equal {np.nanmedian(out["chain_equal"][-1][:, 0]):.3f} '
              f'z_resampled {np.nanmedian(out["chain_resampled"][-1][:, 0]):.3f} '
              f'{out["seconds_equal"][-1] + out["seconds_resampled"][-1]:.0f} s', flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, index=index, id=ids[index], z_spec=z_spec[index], mags=mags[index],
             uncs=uncs[index], bands=np.array(BANDS), **{kk: np.array(vv) for kk, vv in out.items()})
    print(f'saved {os.path.abspath(args.out)}.npz')


if __name__ == '__main__':
    main()
