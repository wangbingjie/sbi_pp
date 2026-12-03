'''
===============================================================================
plot_uncover.py
photo-z vs spec-z figures and statistics for the uncover run of run_uncover.py
===============================================================================
- load_chunks: reads chunk*.npz and concatenates them
- redshift_stats: returns nmad, outlier fraction (|dz|/(1+z) > 0.15), and bias of median z
- plot_zz: plots median photo-z against z_spec, per estimator, split by branch
- plot_paired: plots the resampled |dz| against the equal-weight |dz| for objects with noisy bands
- finish: applies the house style and saves to figs/uncover when savefig is true

usage:
    python experiments/plot_uncover.py --runs results/uncover --savefig
===============================================================================
'''
import argparse, glob, os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

savefig = False

sns.set(rc={'figure.dpi': 130, 'savefig.dpi': 300})
sns.set_context('notebook', font_scale=1.25, rc={'lines.linewidth': 1.})
sns.set_style('ticks')
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['mathtext.fontset'] = 'dejavuserif'
mpl.rcParams['text.usetex'] = True
mpl.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'

LABEL_SZ = 14
TICK_SZ = 12
ANNOT_SZ = 8
LEG_SZ = 9

color_dict = {
    'equal': 'C1',
    'resampled': 'C2',
    'other': '0.35',
    'ref': 'k',
}
label_dict = {
    'equal': 'equal weights (code)',
    'resampled': 'joint, resampled (new)',
}
FIG_DIR = 'figs/uncover'
OUTLIER_CUT = 0.15


def load_chunks(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, 'chunk*.npz')))
    runs = [np.load(ff) for ff in files]
    return {kk: np.concatenate([rr[kk] for rr in runs]) for kk in runs[0].files if kk != 'bands'}


def redshift_stats(z_phot, z_spec):
    dz = (z_phot - z_spec) / (1 + z_spec)
    nmad = 1.48 * np.median(np.abs(dz - np.median(dz)))
    return dict(nmad=nmad, outlier=np.mean(np.abs(dz) > OUTLIER_CUT), bias=np.median(dz), n=len(dz))


def finish(fig, stem):
    for ax in fig.axes:
        ax.minorticks_on()
        ax.tick_params(labelsize=TICK_SZ)
    if savefig:
        os.makedirs(FIG_DIR, exist_ok=True)
        path = os.path.abspath(os.path.join(FIG_DIR, f'{stem}.png'))
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f'saved {path}')
    plt.close(fig)


def plot_zz(run):
    z_spec = run['z_spec']
    zmax = 1.05 * max(z_spec.max(), 8.0)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6), sharex=True, sharey=True)
    for ax, kk in zip(axes, ['equal', 'resampled']):
        chain_z = run[f'chain_{kk}'][:, :, 0]
        med = np.nanmedian(chain_z, axis=1)
        lo, hi = np.nanpercentile(chain_z, [16, 84], axis=1)
        noisy = run['noisy_data']
        ax.errorbar(z_spec[~noisy], med[~noisy], yerr=[med[~noisy] - lo[~noisy], hi[~noisy] - med[~noisy]],
                    fmt='o', ms=4.2, color=color_dict['other'], mec='k', mew=0.7, capsize=1.3, lw=0.7,
                    alpha=0.7, zorder=9, label='no noisy band (same for both)')
        ax.errorbar(z_spec[noisy], med[noisy], yerr=[med[noisy] - lo[noisy], hi[noisy] - med[noisy]],
                    fmt='o', ms=5.5, color=color_dict[kk], mec='k', mew=0.7, capsize=1.3, lw=0.7,
                    alpha=0.8, zorder=10, label=label_dict[kk] + ', noisy bands')
        grid = np.linspace(0, zmax, 50)
        ax.plot(grid, grid, color=color_dict['ref'], lw=1.5, zorder=6)
        for sign in [-1, 1]:
            ax.plot(grid, grid + sign * OUTLIER_CUT * (1 + grid), color=color_dict['ref'], lw=1.5, ls='--',
                    alpha=0.7, zorder=6)
        stats = redshift_stats(med[noisy], z_spec[noisy])
        ax.text(0.04, 0.96, fr"noisy: $\sigma_{{\rm NMAD}}={stats['nmad']:.3f}$, "
                            fr"$f_{{\rm out}}={stats['outlier']:.2f}$", transform=ax.transAxes,
                va='top', fontsize=ANNOT_SZ + 2,
                bbox=dict(boxstyle='round,pad=0.20', fc='white', ec='none', alpha=0.85))
        ax.set_xlim(0, zmax)
        ax.set_ylim(0, zmax)
        ax.set_xlabel(r'$z_{\rm spec}$', fontsize=LABEL_SZ)
        ax.legend(loc='lower right', frameon=False, fontsize=LEG_SZ)
    axes[0].set_ylabel(r'$z_{\rm phot}$ (posterior median)', fontsize=LABEL_SZ)
    fig.tight_layout()
    finish(fig, 'zphot_vs_zspec')


def plot_paired(run):
    noisy = run['noisy_data']
    z_spec = run['z_spec'][noisy]
    err = {kk: np.abs(np.nanmedian(run[f'chain_{kk}'][noisy, :, 0], axis=1) - z_spec) / (1 + z_spec)
           for kk in ['equal', 'resampled']}
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    floor = 1e-3
    ax.loglog(np.maximum(err['equal'], floor), np.maximum(err['resampled'], floor), 'o', ms=5.5,
              color=color_dict['resampled'], mec='k', mew=0.7, alpha=0.8, zorder=9)
    lims = [floor, 3]
    ax.plot(lims, lims, color=color_dict['ref'], lw=1.5, zorder=6)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r'$|\Delta z|/(1+z_{\rm spec})$, equal weights', fontsize=LABEL_SZ)
    ax.set_ylabel(r'$|\Delta z|/(1+z_{\rm spec})$, resampled', fontsize=LABEL_SZ)
    finish(fig, 'dz_paired')


def main():
    global savefig, FIG_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', default='results/uncover')
    parser.add_argument('--savefig', action='store_true')
    parser.add_argument('--figdir', default=FIG_DIR)
    args = parser.parse_args()
    savefig = savefig or args.savefig
    FIG_DIR = args.figdir

    run = load_chunks(args.runs)
    for subset, mask in [('all', np.ones(len(run['z_spec']), bool)), ('noisy', run['noisy_data']),
                         ('noisy, z_spec > 1', run['noisy_data'] & (run['z_spec'] > 1))]:
        for kk in ['equal', 'resampled']:
            med = np.nanmedian(run[f'chain_{kk}'][mask, :, 0], axis=1)
            stats = redshift_stats(med, run['z_spec'][mask])
            print(f"{subset:18s} {kk:10s} n={stats['n']:3d} nmad={stats['nmad']:.3f} "
                  f"outlier={stats['outlier']:.3f} bias={stats['bias']:+.3f}")
    plot_zz(run)
    plot_paired(run)


if __name__ == '__main__':
    main()
