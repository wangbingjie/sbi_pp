r'''
===============================================================================
plot_validation.py
wang+23-style figures and statistics for the test-set runs of run_validation.py
===============================================================================
- load_mode: reads {mode}_chunk*.npz and returns them through concat_chunks
- nan_padded: returns one key over all chunks, nan where a chunk lacks it or has fewer rows
- concat_chunks: concatenates chunk runs over every key of every chunk; mc inputs (saved for the first
  nsave objects of each chunk) are placed at their object's row, nan elsewhere, and 'saved' marks those
  rows; a key missing from a chunk is nan there; raises if no chunk has fitted objects
- paper_stats: returns nmad = 1.48 median|dz|, outlier fraction (|dz| > 0.15), and mbe = mean(dz),
  dz = (z_phot - z_true) / (1 + z_true), as defined in wang+23 (baseline sbi section)
- delta_med: returns (posterior median - truth) / ((p84 - p16) / 2), per object and parameter
- delta_sigma: returns (sigma_o - sigma_ref) / sigma_ref, sigma being the posterior standard deviation
- pit: returns the fraction of posterior draws below the truth, per object and parameter
- plot_deltas: histograms of delta_med and delta_sigma per mode (wang+23 fig. 4 analog)
- plot_pp: p-p plot of the redshift pit per mode (wang+23 fig. 2b analog)
- plot_zz: posterior median redshift against the truth per mode (wang+23 fig. 2c analog); statistics
  are in print_table
- plot_sed: photometry, mc draws of the perturbed bands, and the nearest-neighbor best-fit sed
  for one object (wang+23 fig. 1 analog, in photometry only; no forward model is run)
- corner_ranges: returns a padded (low, high) per parameter spanning the 0.5-99.5 percentiles of the
  pooled chains and the truth
- overlay_corner: returns a corner figure of all parameters, one color per chain, with the truth;
  None when no chain is finite
- plot_corner: overlays the posteriors of every estimator for one object, all parameters, with the truth
- finish: applies the house style and saves to figs/validation when savefig is true
- present: returns the estimators that have chains in a run
- print_table: prints nmad, outlier fraction, mbe, |delta_med|, delta_sigma, success rate, and run time
  per mode and estimator (the z-z statistics go here, not on the panels)
- main: reads every mode, prints the table, and makes all figures

the band pivot wavelengths are approximate; the band order is that of the training set: filternames in create_sed_pbeta.py and create_full_h5.ipynb
(github.com/wangbingjie/sbi_uncover, branch apjl), with f150w before f160w.
THETA_LABELS follows the 18-parameter prospector-beta model of the training set (wang+23, sbi++ sec. 3).
the order is inferred from the prior ranges in the training set, matched to wang+23 (apj 944, l58, table 1);
u_min and log gamma_e (the last two) are not in that table and are inferred from their ranges.

usage:
    python experiments/plot_validation.py --runs results/validation --savefig
===============================================================================
'''
import argparse, glob, os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import corner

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
    'naive': 'C3',
    'equal': 'C1',
    'resampled': 'C2',
    'truth': 'k',
    'obs': 'k',
    'measured': '0.5',
    'bestfit': 'C0',
    'missing': 'C4',
    'ref': 'k',
}
label_dict = {
    'clean': 'SBI, unperturbed data',
    'naive': 'SBI, naive',
    'equal': r'SBI$^{++}$ (paper)',
    'resampled': r'SBI$^{++}$, joint resampled',
}
ESTIMATORS = ['clean', 'naive', 'equal', 'resampled']
MODES = ['noisy', 'missing', 'both']
MODE_LABELS = {'noisy': 'one noisy band', 'missing': 'one missing band', 'both': 'one noisy + one missing band'}
THETA_LABELS = ([r'$z$', r'$\log M$', r'$\log Z_\star$'] +
                [r'$\log r_{\rm SFR,' + str(ii) + '}$' for ii in range(1, 7)] +
                [r'$\hat\tau_2$', r'$n$', r'$\hat\tau_1/\hat\tau_2$', r'$\log f_{\rm AGN}$',
                 r'$\log \tau_{\rm AGN}$', r'$\log Z_{\rm gas}$', r'$q_{\rm PAH}$', r'$U_{\rm min}$',
                 r'$\log \gamma_e$'])
PARAM_LABELS = THETA_LABELS[:3]
CORNER_IN_PER_PARAM = 1.3
BANDS = ['F435W', 'F606W', 'F814W', 'F105W', 'F125W', 'F140W', 'F150W',
         'F160W', 'F200W', 'F277W', 'F356W', 'F444W']
WAVE_UM = np.array([0.433, 0.596, 0.806, 1.055, 1.249, 1.392, 1.501, 1.537, 1.988, 2.776, 3.566, 4.401])
FIG_DIR = 'figs/validation'
OUTLIER_CUT = 0.15


def load_mode(run_dir, mode):
    files = sorted(glob.glob(os.path.join(run_dir, f'{mode}_chunk*.npz')))
    if not files:
        return None
    return concat_chunks([np.load(ff) for ff in files])


def nan_padded(runs, nobj, key):
    # each chunk's rows of key, nan-filled where the chunk lacks the key or has fewer rows
    shape = next(rr[key].shape[1:] for rr in runs if key in rr)
    parts = []
    for nn, rr in zip(nobj, runs):
        block = np.full((nn,) + shape, np.nan)
        if key in rr:
            block[:len(rr[key])] = rr[key]
        parts.append(block)
    return np.concatenate(parts)


def concat_chunks(runs):
    # a chunk whose objects were all skipped holds only its index
    runs = [rr for rr in runs if 'theta' in rr]
    if not runs:
        raise ValueError('no chunk has fitted objects')
    keys = sorted({kk for rr in runs for kk in rr if np.ndim(rr[kk]) > 0})
    input_keys = [kk for kk in keys if kk.startswith('inputs_')]
    nobj = [len(rr['theta']) for rr in runs]
    run = {}
    for kk in keys:
        if kk in input_keys or not all(kk in rr for rr in runs):
            run[kk] = nan_padded(runs, nobj, kk)
        else:
            run[kk] = np.concatenate([rr[kk] for rr in runs])
    # mc inputs are saved for the first nsave objects of each chunk; nan_padded places them at their object's row
    nsaved = [max([len(rr[kk]) for kk in input_keys if kk in rr], default=0) for rr in runs]
    run['saved'] = np.concatenate([np.arange(nn) < ss for nn, ss in zip(nobj, nsaved)])
    return run


def paper_stats(z_phot, z_true):
    dz = (z_phot - z_true) / (1 + z_true)
    return dict(nmad=1.48 * np.median(np.abs(dz)), outlier=np.mean(np.abs(dz) > OUTLIER_CUT),
                mbe=np.mean(dz), n=len(dz))


def delta_med(chain, truth):
    lo, med, hi = np.nanpercentile(chain, [16, 50, 84], axis=1)
    return (med - truth) / ((hi - lo) / 2)


def delta_sigma(chain, chain_ref):
    sig_ref = np.nanstd(chain_ref, axis=1)
    return (np.nanstd(chain, axis=1) - sig_ref) / sig_ref


def pit(chain, truth):
    frac = np.mean(chain < truth[:, None, :], axis=1)
    return np.where(np.all(np.isfinite(chain), axis=1), frac, np.nan)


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


def present(run):
    return [kk for kk in ESTIMATORS if f'chain_{kk}' in run]


def plot_deltas(runs, param=0):
    modes = [mm for mm in MODES if runs.get(mm) is not None]
    fig, axes = plt.subplots(len(modes), 2, figsize=(7.0, 2.4 * len(modes) + 0.6), squeeze=False)
    bins_med, bins_sig = np.linspace(-5, 5, 31), np.linspace(-1, 3, 31)
    grid = np.linspace(-5, 5, 200)
    for ii, mode in enumerate(modes):
        run = runs[mode]
        for kk in present(run):
            dmed = delta_med(run[f'chain_{kk}'], run['theta'])[:, param]
            axes[ii, 0].hist(np.clip(dmed, -5, 5), bins=bins_med, density=True, histtype='step', lw=1.6,
                             color=color_dict[kk], alpha=0.9, zorder=9, label=label_dict[kk])
            if kk != 'clean':
                dsig = delta_sigma(run[f'chain_{kk}'], run['chain_clean'])[:, param]
                axes[ii, 1].hist(np.clip(dsig, -1, 3), bins=bins_sig, density=True, histtype='step', lw=1.6,
                                 color=color_dict[kk], alpha=0.9, zorder=9)
        axes[ii, 0].plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), color=color_dict['ref'], lw=1.5,
                         ls=':', zorder=6)
        axes[ii, 1].axvline(0, color=color_dict['ref'], lw=1.5, ls=':', zorder=6)
        axes[ii, 0].set_ylabel(MODE_LABELS[mode] + '\ndensity', fontsize=LABEL_SZ - 3)
    axes[-1, 0].set_xlabel(r'$\delta_{\rm med}$ for ' + PARAM_LABELS[param], fontsize=LABEL_SZ)
    axes[-1, 1].set_xlabel(r'$\delta_{\sigma}$ for ' + PARAM_LABELS[param], fontsize=LABEL_SZ)
    handles = [mpl.lines.Line2D([], [], color=color_dict[kk], lw=1.8, label=label_dict[kk]) for kk in ESTIMATORS]
    handles.append(mpl.lines.Line2D([], [], color=color_dict['ref'], lw=1.5, ls=':', label='unit gaussian'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.06), frameon=False,
               fontsize=LEG_SZ, ncol=3)
    fig.tight_layout()
    finish(fig, f'deltas_param{param}')


def plot_pp(runs):
    modes = [mm for mm in MODES if runs.get(mm) is not None]
    fig, axes = plt.subplots(1, len(modes), figsize=(9.4, 3.4), squeeze=False, sharey=True)
    for ax, mode in zip(axes[0], modes):
        run = runs[mode]
        for kk in present(run):
            vals = np.sort(pit(run[f'chain_{kk}'], run['theta'])[:, 0])
            vals = vals[np.isfinite(vals)]
            ax.plot(vals, np.arange(1, len(vals) + 1) / len(vals), color=color_dict[kk], lw=1.6, alpha=0.9,
                    zorder=9, label=label_dict[kk])
        ax.plot([0, 1], [0, 1], color=color_dict['ref'], lw=1.5, ls='--', zorder=6)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel(r'predicted CDF of $z$' + '\n' + MODE_LABELS[mode], fontsize=LABEL_SZ - 2)
    axes[0, 0].set_ylabel('empirical CDF', fontsize=LABEL_SZ)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.08), frameon=False,
               fontsize=LEG_SZ, ncol=len(ESTIMATORS))
    fig.tight_layout()
    finish(fig, 'pp_z')


def plot_zz(runs):
    modes = [mm for mm in MODES if runs.get(mm) is not None]
    keys = ['naive', 'equal', 'resampled']
    zmax = 1.05 * max(runs[mm]['theta'][:, 0].max() for mm in modes)
    fig, axes = plt.subplots(len(keys), len(modes), figsize=(9.4, 9.0), squeeze=False, sharex=True, sharey=True)
    grid = np.linspace(0, zmax, 50)
    for jj, mode in enumerate(modes):
        run = runs[mode]
        z_true = run['theta'][:, 0]
        for ii, kk in enumerate(keys):
            ax = axes[ii, jj]
            ax.plot(grid, grid, color=color_dict['ref'], lw=1.5, zorder=6)
            for sign in [-1, 1]:
                ax.plot(grid, grid + sign * OUTLIER_CUT * (1 + grid), color=color_dict['ref'], lw=1.5, ls='--',
                        alpha=0.7, zorder=6)
            if f'chain_{kk}' not in run:
                ax.set_visible(False)
                continue
            med = np.nanmedian(run[f'chain_{kk}'][:, :, 0], axis=1)
            ax.plot(z_true, med, 'o', ms=4.2, color=color_dict[kk], mec='k', mew=0.7, alpha=0.8, zorder=9)
        axes[-1, jj].set_xlabel(r'$z_{\rm true}$' + '\n' + MODE_LABELS[mode], fontsize=LABEL_SZ - 2)
    for ii, kk in enumerate(keys):
        axes[ii, 0].set_ylabel(label_dict[kk] + '\n' + r'$z_{\rm phot}$', fontsize=LABEL_SZ - 2)
    axes[0, 0].set_xlim(0, zmax)
    axes[0, 0].set_ylim(0, zmax)
    fig.tight_layout()
    finish(fig, 'zphot_vs_ztrue')


def plot_sed(run, mode, index):
    order = np.argsort(WAVE_UM)
    wave = WAVE_UM
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    missing, noisy = run['missing_band'][index], run['noisy_band'][index]
    if missing >= 0:
        ax.axvspan(wave[missing] / 1.04, wave[missing] * 1.04, color=color_dict['missing'], alpha=0.25, zorder=3,
                   label='missing band')
    bad = [bb for bb in [missing, noisy] if bb >= 0]
    for kk, shift in [('equal', 0.985), ('resampled', 1.015)]:
        if f'inputs_{kk}' not in run:
            continue
        draws = run[f'inputs_{kk}'][index][:, bad]
        draws = draws[np.all(np.isfinite(draws), axis=1)]
        if len(draws) < 2:
            continue
        parts = ax.violinplot([draws[:, jj] for jj in range(len(bad))], positions=wave[bad] * shift,
                              widths=0.05 * wave[bad], showextrema=False)
        for body in parts['bodies']:
            body.set_facecolor(color_dict[kk])
            body.set_edgecolor('k')
            body.set_alpha(0.7)
            body.set_zorder(4)
        ax.plot([], [], 's', ms=8.5, color=color_dict[kk], alpha=0.7, label=label_dict[kk] + ', mc draws')
    ax.plot(wave * 1.03, run['bestfit_mags'][index], 'D', ms=5.5, color=color_dict['bestfit'], mec='k', mew=0.7,
            alpha=0.9, zorder=10, label='nearest-neighbor best fit (training set)')
    ax.plot(wave[order], run['mags_clean'][index][order], '*', ms=8.5, color=color_dict['truth'], mec='k',
            mew=0.7, alpha=0.9, zorder=12, label='unperturbed')
    plain = np.ones(len(wave), dtype=bool)
    plain[bad] = False
    ax.errorbar(wave[plain], run['mags_obs'][index][plain], yerr=run['uncs_obs'][index][plain], fmt='o', ms=5.5,
                color=color_dict['measured'], mec='none', ecolor=color_dict['measured'], capsize=3, lw=1.5,
                alpha=0.9, zorder=12, label='measured bands')
    if noisy >= 0:
        ax.errorbar(wave[noisy], run['mags_obs'][index][noisy], yerr=run['uncs_obs'][index][noisy], fmt='o',
                    ms=8.5, color='w', mec=color_dict['obs'], mew=0.7, ecolor=color_dict['obs'], capsize=3,
                    lw=1.5, alpha=0.9, zorder=11, label='noisy band (perturbed)')
    ax.set_xscale('log')
    ax.set_xticks([0.5, 1, 2, 4])
    ax.set_xticklabels(['0.5', '1', '2', '4'])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.invert_yaxis()
    ax.set_xlabel(r'observed wavelength [$\mu$m]', fontsize=LABEL_SZ)
    ax.set_ylabel('asinh magnitude', fontsize=LABEL_SZ)
    fig.legend(loc='lower center', bbox_to_anchor=(0.5, 0.97), frameon=False, fontsize=LEG_SZ, ncol=2)
    fig.tight_layout()
    finish(fig, f'sed_{mode}_obj{index}')


def corner_ranges(chains, truth, pad=0.05, tail=0.5):
    # percentiles, not min/max: a few outlier draws would otherwise squash the posterior to one bin
    pooled = np.vstack(list(chains))
    lows = np.minimum(np.nanpercentile(pooled, tail, axis=0), truth)
    highs = np.maximum(np.nanpercentile(pooled, 100 - tail, axis=0), truth)
    widths = np.where(highs > lows, highs - lows, 1.0)
    return list(zip(lows - pad * widths, highs + pad * widths))


def overlay_corner(chains, truth, colors, labels, truth_color='k'):
    keys = [kk for kk, cc in chains.items() if np.all(np.isfinite(cc))]
    if not keys:
        return None
    ndim = chains[keys[0]].shape[1]
    ranges = corner_ranges([chains[kk] for kk in keys], truth)
    fig = None
    for kk in keys:
        fig = corner.corner(chains[kk], fig=fig, color=colors[kk], range=ranges, bins=25, smooth=1.0,
                            levels=(0.68, 0.95), plot_datapoints=False, plot_density=False,
                            hist_kwargs=dict(density=True, lw=1.6, alpha=0.9),
                            contour_kwargs=dict(linewidths=1.5, alpha=0.9),
                            labels=THETA_LABELS[:ndim], label_kwargs=dict(fontsize=LABEL_SZ),
                            max_n_ticks=3, labelpad=0.25)
    corner.overplot_lines(fig, truth[:ndim], color=truth_color, lw=1.5)
    handles = [mpl.lines.Line2D([], [], color=colors[kk], lw=1.8, label=labels[kk]) for kk in keys]
    handles.append(mpl.lines.Line2D([], [], color=truth_color, lw=1.5, label='truth'))
    fig.set_size_inches(CORNER_IN_PER_PARAM * ndim, CORNER_IN_PER_PARAM * ndim)
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.98, 0.98), frameon=False,
               fontsize=LEG_SZ)
    return fig


def plot_corner(run, mode, index):
    chains = {kk: run[f'chain_{kk}'][index] for kk in present(run)}
    fig = overlay_corner(chains, run['theta'][index], color_dict, label_dict, color_dict['truth'])
    if fig is not None:
        finish(fig, f'corner_{mode}_obj{index}')


def print_table(runs):
    print(f'{"mode":8s} {"estimator":10s} {"n":>4s} {"nmad":>6s} {"f_out":>6s} {"mbe":>7s} '
          f'{"|dmed|":>7s} {"dsig":>6s} {"ok":>5s} {"sec":>5s}')
    for mode in MODES:
        run = runs.get(mode)
        if run is None:
            continue
        for kk in present(run):
            med = np.nanmedian(run[f'chain_{kk}'][:, :, 0], axis=1)
            stats = paper_stats(med, run['theta'][:, 0])
            dmed = np.nanmedian(np.abs(delta_med(run[f'chain_{kk}'], run['theta'])[:, 0]))
            dsig = np.nanmedian(delta_sigma(run[f'chain_{kk}'], run['chain_clean'])[:, 0])
            print(f'{mode:8s} {kk:10s} {stats["n"]:4d} {stats["nmad"]:6.3f} {stats["outlier"]:6.3f} '
                  f'{stats["mbe"]:+7.3f} {dmed:7.2f} {dsig:+6.2f} {np.mean(run[f"use_res_{kk}"]):5.2f} '
                  f'{np.median(run[f"seconds_{kk}"]):5.0f}')


def main():
    global savefig, FIG_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', default='results/validation')
    parser.add_argument('--savefig', action='store_true')
    parser.add_argument('--figdir', default=FIG_DIR)
    args = parser.parse_args()
    savefig = savefig or args.savefig
    FIG_DIR = args.figdir

    runs = {mm: load_mode(args.runs, mm) for mm in MODES}
    print_table(runs)
    for param in range(len(PARAM_LABELS)):
        plot_deltas(runs, param)
    plot_pp(runs)
    plot_zz(runs)
    for mode, run in runs.items():
        if run is None:
            continue
        for index in np.where(run['saved'])[0]:
            plot_sed(run, mode, index)
            plot_corner(run, mode, index)


if __name__ == '__main__':
    main()
