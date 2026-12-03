'''
===============================================================================
plot_compare_weights.py
diagnostic figures for the estimator comparison written by compare_weights.py
===============================================================================
- load_runs: reads inflate*.npz and inflate*_posteriors.npz, returns them keyed by inflation
- plot_corner: overlays clean, equal, joint, and resampled posteriors for one object, all parameters,
  with the truth
- plot_sed: shows the clean and inflated photometry, and the noisy-band draws of each estimator
- plot_errors: shows |posterior median - truth| and 95% coverage against the inflation factor
- plot_ranks: shows the rank (pit) histograms of the truth, per estimator and inflation
- finish: applies the house style and saves to figs/weights when savefig is true
- estimators: returns the estimators that have scores in a run
- main: reads every inflation run and makes all figures

usage:
    python experiments/plot_compare_weights.py --runs results/weights --savefig [--figdir figs/weights]
===============================================================================
'''
import argparse, glob, os, re
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from plot_validation import overlay_corner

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
    'clean': '0.35',
    'equal': 'C1',
    'joint': 'C0',
    'resampled': 'C2',
    'truth': 'k',
    'obs': 'k',
    'measured': '0.5',
}
label_dict = {
    'clean': 'SBI, clean data',
    'equal': 'equal weights (code)',
    'joint': 'joint weights',
    'resampled': 'joint, resampled (new)',
}
PARAM_LABELS = [r'$z$', r'$\log M\,[M_\odot]$', r'$\log Z\,[Z_\odot]$']
NPARAM_PLOT = len(PARAM_LABELS)
FIG_DIR = 'figs/weights'
INFLATE_TICKS = [5, 10, 15, 20]


def load_runs(run_dir):
    runs = {}
    for fname in glob.glob(os.path.join(run_dir, 'inflate*.npz')):
        match = re.search(r'inflate(\d+)\.npz$', fname)
        if match is None:
            continue
        inflate = int(match.group(1))
        runs[inflate] = dict(scores=np.load(fname),
                             posteriors=np.load(fname.replace('.npz', '_posteriors.npz')))
    return dict(sorted(runs.items()))


def estimators(scores):
    return [kk for kk in ['clean', 'equal', 'joint', 'resampled'] if f'{kk}_rank' in scores]


def finish(fig, stem):
    for ax in fig.axes:
        ax.minorticks_on()
        ax.tick_params(labelsize=TICK_SZ)
    for ax in fig.axes:
        if ax.get_xlabel() == r'$\sigma$ inflation':
            ax.set_xticks(INFLATE_TICKS)
    if savefig:
        os.makedirs(FIG_DIR, exist_ok=True)
        path = os.path.abspath(os.path.join(FIG_DIR, f'{stem}.png'))
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f'saved {path}')
    plt.close(fig)


def plot_corner(posteriors, index, inflate):
    keys = [kk for kk in ['clean', 'equal', 'joint', 'resampled'] if f'samples_{kk}' in posteriors]
    chains = {kk: posteriors[f'samples_{kk}'][index] for kk in keys}
    fig = overlay_corner(chains, posteriors['theta'][index], color_dict, label_dict, color_dict['truth'])
    if fig is not None:
        finish(fig, f'corner_inflate{inflate}_obj{index}')


def plot_sed(posteriors, index, inflate):
    nbands = len(posteriors['mags_clean'][index])
    band = np.arange(nbands)
    noisy = posteriors['bands'][index]
    fig, ax = plt.subplots(figsize=(4.6, 5.6))
    jitter = 0.12
    draws_equal = posteriors['inputs_equal'][index][:, noisy]
    log_joint = posteriors['log_joint'][index]
    weight = np.exp(log_joint - log_joint.max())
    top = np.argsort(weight)[::-1][:max(1, int(np.ceil(np.sum(weight) ** 2 / np.sum(weight ** 2))))]
    for jj, bb in enumerate(noisy):
        ax.plot(np.full(len(draws_equal), bb - jitter), draws_equal[:, jj], 'o', ms=4.2,
                color=color_dict['equal'], alpha=0.7, zorder=9,
                label=label_dict['equal'] + ' draws' if jj == 0 else None)
        ax.plot(np.full(len(top), bb - jitter), draws_equal[top, jj], 'o', ms=8.5, mfc='none',
                mec=color_dict['joint'], mew=1.5, alpha=0.9, zorder=12,
                label='joint: draws carrying the weight' if jj == 0 else None)
        if 'inputs_resampled' in posteriors:
            draws_rs = posteriors['inputs_resampled'][index][:, noisy]
            ax.plot(np.full(len(draws_rs), bb + jitter), draws_rs[:, jj], 'o', ms=4.2,
                    color=color_dict['resampled'], alpha=0.7, zorder=10,
                    label=label_dict['resampled'] + ' draws' if jj == 0 else None)
    plain = ~np.isin(band, noisy)
    ax.errorbar(band[plain], posteriors['mags_obs'][index][plain], yerr=posteriors['uncs_obs'][index][plain],
                fmt='o', ms=5.5, color=color_dict['measured'], mec='none', ecolor=color_dict['measured'],
                capsize=3, lw=1.5, alpha=0.9, zorder=12, label='measured bands')
    ax.errorbar(band[noisy], posteriors['mags_obs'][index][noisy], yerr=posteriors['uncs_obs'][index][noisy],
                fmt='s', ms=8.5, color='w', mec=color_dict['obs'], mew=0.7, ecolor=color_dict['obs'],
                capsize=3, lw=1.5, alpha=0.9, zorder=11, label='inflated bands')
    ax.plot(band, posteriors['mags_clean'][index], '*', ms=8.5, color=color_dict['truth'],
            mec='k', mew=0.7, alpha=0.9, zorder=11, label='clean')
    ax.invert_yaxis()
    ax.set_xlabel('band index', fontsize=LABEL_SZ)
    ax.set_ylabel('magnitude', fontsize=LABEL_SZ)
    fig.legend(loc='upper center', bbox_to_anchor=(0.5, 1.03), frameon=False, fontsize=LEG_SZ, ncol=2)
    finish(fig, f'sed_inflate{inflate}_obj{index}')


def plot_errors(runs):
    inflates = np.array(list(runs))
    keys = estimators(next(iter(runs.values()))['scores'])
    fig, axes = plt.subplots(1, NPARAM_PLOT + 1, figsize=(9.4, 3.2))
    for kk in keys:
        med_err = np.array([np.median(np.abs(run['scores'][f'{kk}_median_err'][:, :NPARAM_PLOT]), axis=0)
                            for run in runs.values()])
        cov95 = np.array([np.mean(np.abs(run['scores'][f'{kk}_rank'][:, :NPARAM_PLOT] - 0.5) < 0.475)
                          for run in runs.values()])
        for pp in range(NPARAM_PLOT):
            axes[pp].plot(inflates, med_err[:, pp], 'o-', ms=5.5, lw=1.6, mec='k', mew=0.7,
                          color=color_dict[kk], alpha=0.9, zorder=9, label=label_dict[kk])
        axes[-1].plot(inflates, cov95, 'o-', ms=5.5, lw=1.6, mec='k', mew=0.7,
                      color=color_dict[kk], alpha=0.9, zorder=9)
    axes[-1].axhline(0.95, color='k', lw=1.5, zorder=6)
    for pp in range(NPARAM_PLOT):
        axes[pp].set_ylabel(r'median $|\hat{\theta} - \theta_{\rm true}|$ for ' + PARAM_LABELS[pp],
                            fontsize=LABEL_SZ - 3)
    axes[-1].set_ylabel('95\\% coverage, 3 params', fontsize=LABEL_SZ - 3)
    for ax in axes:
        ax.set_xlabel(r'$\sigma$ inflation', fontsize=LABEL_SZ)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.08), frameon=False,
               fontsize=LEG_SZ, ncol=len(keys))
    fig.tight_layout()
    finish(fig, 'errors_vs_inflation')


def plot_ranks(runs, param=0):
    keys = estimators(next(iter(runs.values()))['scores'])
    fig, axes = plt.subplots(len(runs), len(keys), figsize=(9.4, 6.4), sharex=True, sharey=True,
                             squeeze=False)
    bins = np.linspace(0, 1, 11)
    for ii, (inflate, run) in enumerate(runs.items()):
        for jj, kk in enumerate(keys):
            ax = axes[ii, jj]
            ranks = run['scores'][f'{kk}_rank'][:, param]
            ax.hist(ranks, bins=bins, color=color_dict[kk], alpha=0.8, zorder=3)
            ax.axhline(len(ranks) / (len(bins) - 1), color='k', lw=1.5, zorder=6)
            if jj == 0:
                ax.set_ylabel(fr'$\times{inflate}$: count', fontsize=LABEL_SZ - 2)
            if ii == len(runs) - 1:
                ax.set_xlabel('rank of truth in ' + PARAM_LABELS[param], fontsize=LABEL_SZ - 2)
    handles = [mpl.patches.Patch(color=color_dict[kk], alpha=0.8, label=label_dict[kk]) for kk in keys]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.04), frameon=False,
               fontsize=LEG_SZ, ncol=len(keys))
    fig.tight_layout()
    finish(fig, f'ranks_param{param}')


def main():
    global savefig, FIG_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', default='results/weights')
    parser.add_argument('--savefig', action='store_true')
    parser.add_argument('--nobj', type=int, default=10)
    parser.add_argument('--figdir', default=FIG_DIR)
    args = parser.parse_args()
    savefig = savefig or args.savefig
    FIG_DIR = args.figdir

    runs = load_runs(args.runs)
    plot_errors(runs)
    for param in range(NPARAM_PLOT):
        plot_ranks(runs, param)
    for inflate, run in runs.items():
        for index in range(min(args.nobj, len(run['posteriors']['theta']))):
            plot_corner(run['posteriors'], index, inflate)
            plot_sed(run['posteriors'], index, inflate)


if __name__ == '__main__':
    main()
