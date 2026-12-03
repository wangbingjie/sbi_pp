r'''
===============================================================================
plot_lowsn.py
wang+23-style figures and statistics for the low-s/n band test-set runs of validation_lowsn.py
===============================================================================
- load_runs: reads chunk*.npz in a directory and concatenates them (concat_chunks: mc inputs at their
  object's row, 'saved' marks those rows); keys saved as 'censored' are read as 'lowsn'
- normalize_run: gives one-band runs the per-band layout (nobj, nlowsn) of multi-band runs
- present: returns the estimators that have a chain in the run, in the given order
- merge_runs: adds the estimators of a run on the same objects and inputs (a --estimators subset run)
- width_ratio: returns the posterior standard deviation of one chain over another, per object and parameter
- limit_mag: returns the asinh magnitude of nsig times the flux uncertainty
- legend_handles: returns legend entries for the given estimators, with an optional reference line
- draw_upper_limits: draws each limit as an arrow from the limit toward fainter magnitudes; returns the arrows
- plot_deltas: histograms of delta_med and delta_sigma per parameter (wang+23 fig. 4 analog);
  delta_sigma needs the clean run
- plot_pp: p-p plot of the redshift pit (wang+23 fig. 1b analog)
- plot_zz: posterior median redshift against the truth per estimator (wang+23 fig. 1c analog);
  statistics are in print_table
- plot_vs_snr: posterior width relative to the missing-band run, and delta_med, against the median s/n;
  skipped without a missing-band run
- plot_sed: photometry, the low-s/n bands, mc draws of those bands, and the nearest-neighbor
  best-fit seds for one object (wang+23 fig. 2 analog, in photometry only; no forward model is run)
- plot_corner: overlays the posteriors of every estimator for one object, all parameters, with the truth
- mc_noise_summary: from two runs that differ only in the mc seed, returns the scatter of
  log(sigma_missing) between seeds (mc noise), the scatter of log(sigma_kk / sigma_missing) (signal),
  and the correlation of sigma_kk / sigma_missing between seeds
- plot_mc_noise: sigma / sigma_missing in one seed against the other, per parameter
- print_table: nmad, outlier fraction, mbe, |delta_med|, delta_sigma, use_res and runtime per estimator;
  nan where the clean or missing run is absent
- finish: applies the house style and saves to figs/lowsn when savefig is true
- main: loads the runs (merging --extra if given), prints the table, and draws the figures

statistics and band wavelengths come from plot_validation.py. parameter labels follow tutorial.ipynb.

usage:
    python experiments/plot_lowsn.py --runs results/lowsn --savefig
    python experiments/plot_lowsn.py --runs results/lowsn --repeat results/lowsn_mc1 --savefig
    python experiments/plot_lowsn.py --runs results/lowsn_n3 --extra results/lowsn_detect_n3 \
        --figdir figs/lowsn_detect_n3 --savefig
===============================================================================
'''
import argparse, glob, os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from plot_validation import concat_chunks, paper_stats, delta_med, delta_sigma, pit, overlay_corner, WAVE_UM, PARAM_LABELS
from validation_lowsn import asinh_mag, MAG_FLOOR, DETECT_NSIG

savefig = False

LABEL_SZ = 14
TICK_SZ = 12
ANNOT_SZ = 8
LEG_SZ = 9

color_dict = {
    'clean': '0.35',
    'missing': 'C4',
    'flux': 'C0',
    'limit': 'C1',
    'detect': 'C2',
    'truth': 'k',
    'obs': '0.5',
    'lowsn_data': 'k',
    'ref': 'k',
}
label_dict = {
    'clean': 'SBI, complete data',
    'missing': r'SBI$^{++}$, band missing',
    'flux': r'SBI$^{++}$, low S/N flux',
    'limit': r'SBI$^{++}$, $1\sigma$ upper limit',
    'detect': fr'SBI$^{{++}}$, flux; limit if $<{DETECT_NSIG:.0f}\sigma$',
}
shift_dict = {'missing': 0.94, 'flux': 0.98, 'limit': 1.02, 'detect': 1.06} # x offset per estimator in sed plots
ESTIMATORS = ['clean', 'missing', 'flux', 'limit', 'detect']
LOWSN = ['missing', 'flux', 'limit', 'detect']
SUPPLIED = ['flux', 'limit', 'detect']
BEST_FIT_KEYS = ['missing', 'flux', 'limit']
FIG_DIR = 'figs/lowsn'
OUTLIER_CUT = 0.15
LIMIT_NSIG = 3.0


def load_runs(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, 'chunk*.npz')))
    run = concat_chunks([np.load(ff) for ff in files])
    # runs saved before the rename call the low-s/n bands 'censored'
    return normalize_run({kk.replace('censored', 'lowsn'): vv for kk, vv in run.items()})


def normalize_run(run):
    run = dict(run)
    if 'lowsn_band' in run:
        run['lowsn_bands'] = run.pop('lowsn_band')[:, None]
        for key in ['snr', 'flux_flux', 'flux_limit', 'flux_detect', 'flux_unc']:
            if key in run:
                run[key] = run[key][:, None]
    return run


def present(run, keys):
    return [kk for kk in keys if f'chain_{kk}' in run]


def merge_runs(run, extra):
    for key in ['index', 'lowsn_bands', 'snr', 'flux_flux', 'flux_unc']:
        assert np.array_equal(run[key], extra[key]), f'runs differ in {key}'
    merged = {**extra, **run}
    if 'saved' in run and 'saved' in extra:
        merged['saved'] = run['saved'] | extra['saved']
    return merged


def width_ratio(chain, chain_ref):
    return np.nanstd(chain, axis=1) / np.nanstd(chain_ref, axis=1)


def limit_mag(flux_unc, nsig=LIMIT_NSIG):
    return asinh_mag(nsig * np.asarray(flux_unc), np.ones_like(flux_unc), zp=0.0, floor=MAG_FLOOR)[0]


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


def legend_handles(keys, ref_label=None, ref_ls=':'):
    handles = [mpl.lines.Line2D([], [], color=color_dict[kk], lw=1.8, label=label_dict[kk]) for kk in keys]
    if ref_label:
        handles.append(mpl.lines.Line2D([], [], color=color_dict['ref'], lw=1.5, ls=ref_ls, label=ref_label))
    return handles


def plot_deltas(run):
    nparam = len(PARAM_LABELS)
    fig, axes = plt.subplots(nparam, 2, figsize=(7.0, 2.3 * nparam + 0.6), squeeze=False)
    bins_med, bins_sig = np.linspace(-5, 5, 31), np.linspace(-1, 3, 31)
    grid = np.linspace(-5, 5, 200)
    for pp in range(nparam):
        for kk in present(run, ESTIMATORS):
            dmed = delta_med(run[f'chain_{kk}'], run['theta'])[:, pp]
            axes[pp, 0].hist(np.clip(dmed, -5, 5), bins=bins_med, density=True, histtype='step', lw=1.6,
                             color=color_dict[kk], alpha=0.9, zorder=9)
            if kk != 'clean' and 'chain_clean' in run:
                dsig = delta_sigma(run[f'chain_{kk}'], run['chain_clean'])[:, pp]
                axes[pp, 1].hist(np.clip(dsig, -1, 3), bins=bins_sig, density=True, histtype='step', lw=1.6,
                                 color=color_dict[kk], alpha=0.9, zorder=9)
        axes[pp, 0].plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), color=color_dict['ref'], lw=1.5,
                         ls=':', zorder=6)
        axes[pp, 1].axvline(0, color=color_dict['ref'], lw=1.5, ls=':', zorder=6)
        axes[pp, 0].set_xlabel(r'$\delta_{\rm med}$ for ' + PARAM_LABELS[pp], fontsize=LABEL_SZ)
        axes[pp, 1].set_xlabel(r'$\delta_{\sigma}$ for ' + PARAM_LABELS[pp], fontsize=LABEL_SZ)
        axes[pp, 0].set_ylabel('density', fontsize=LABEL_SZ)
    fig.legend(handles=legend_handles(present(run, ESTIMATORS), 'unit gaussian'), loc='upper center',
               bbox_to_anchor=(0.5, 1.07), frameon=False, fontsize=LEG_SZ, ncol=3)
    fig.tight_layout()
    finish(fig, 'deltas')


def plot_pp(run):
    fig, ax = plt.subplots(figsize=(4.0, 4.3))
    for kk in present(run, ESTIMATORS):
        vals = np.sort(pit(run[f'chain_{kk}'], run['theta'])[:, 0])
        vals = vals[np.isfinite(vals)]
        ax.plot(vals, np.arange(1, len(vals) + 1) / len(vals), color=color_dict[kk], lw=1.6, alpha=0.9, zorder=9)
    ax.plot([0, 1], [0, 1], color=color_dict['ref'], lw=1.5, ls='--', zorder=6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r'predicted CDF of $z$', fontsize=LABEL_SZ)
    ax.set_ylabel('empirical CDF', fontsize=LABEL_SZ)
    fig.legend(handles=legend_handles(present(run, ESTIMATORS)), loc='upper center', bbox_to_anchor=(0.55, 1.15),
               frameon=False, fontsize=LEG_SZ, ncol=2)
    fig.tight_layout()
    finish(fig, 'pp_z')


def plot_zz(run):
    keys = present(run, ESTIMATORS)
    fig, axes = plt.subplots(1, len(keys), figsize=(9.4, 9.4 / len(keys) + 0.65), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes[0]
    z_true = run['theta'][:, 0]
    zmax = 1.05 * z_true.max()
    grid = np.linspace(0, zmax, 50)
    for ax, kk in zip(axes, keys):
        med = np.nanmedian(run[f'chain_{kk}'][:, :, 0], axis=1)
        ax.plot(z_true, med, 'o', ms=4.2, color=color_dict[kk], mec='k', mew=0.7, alpha=0.8, zorder=9)
        ax.plot(grid, grid, color=color_dict['ref'], lw=1.5, zorder=6)
        for sign in [-1, 1]:
            ax.plot(grid, grid + sign * OUTLIER_CUT * (1 + grid), color=color_dict['ref'], lw=1.5, ls='--',
                    alpha=0.7, zorder=6)
        ax.text(0.04, 0.96, label_dict[kk], transform=ax.transAxes, va='top', fontsize=ANNOT_SZ,
                bbox=dict(boxstyle='round,pad=0.20', fc='white', ec='none', alpha=0.85), zorder=13)
        ax.set_xlim(0, zmax)
        ax.set_ylim(0, zmax)
        ax.set_xlabel(r'$z_{\rm true}$', fontsize=LABEL_SZ)
    axes[0].set_ylabel(r'$z_{\rm phot}$', fontsize=LABEL_SZ)
    fig.tight_layout()
    finish(fig, 'zphot_vs_ztrue')


def plot_vs_snr(run):
    if 'chain_missing' not in run:
        return
    nparam = 2
    fig, axes = plt.subplots(nparam, 2, figsize=(7.0, 5.6), sharex=True, squeeze=False)
    snr = np.median(run['snr'], axis=1)
    for pp in range(nparam):
        for kk in present(run, SUPPLIED):
            ratio = width_ratio(run[f'chain_{kk}'], run['chain_missing'])[:, pp]
            dmed = delta_med(run[f'chain_{kk}'], run['theta'])[:, pp]
            for ax, val in zip(axes[pp], [ratio, dmed]):
                ax.plot(snr, val, 'o', ms=4.2, color=color_dict[kk], mec='k', mew=0.7, alpha=0.8, zorder=9)
        axes[pp, 0].axhline(1, color=color_dict['ref'], lw=1.5, ls=':', zorder=6)
        axes[pp, 1].axhline(0, color=color_dict['ref'], lw=1.5, ls=':', zorder=6)
        axes[pp, 0].set_ylabel(r'$\sigma / \sigma_{\rm missing}$ for ' + PARAM_LABELS[pp], fontsize=LABEL_SZ - 2)
        axes[pp, 1].set_ylabel(r'$\delta_{\rm med}$ for ' + PARAM_LABELS[pp], fontsize=LABEL_SZ - 2)
        axes[pp, 1].set_ylim(-5, 5)
    for ax in axes[-1]:
        ax.set_xlabel('S/N of the low-S/N band' + ('s (median)' if run['snr'].shape[1] > 1 else ''),
                      fontsize=LABEL_SZ)
    fig.legend(handles=legend_handles(present(run, SUPPLIED)), loc='upper center', bbox_to_anchor=(0.5, 1.04),
               frameon=False, fontsize=LEG_SZ, ncol=3)
    fig.tight_layout()
    finish(fig, 'vs_snr')


def draw_upper_limits(ax, wave, lim, length, color):
    # errorbar limit carets are drawn in display space and point the wrong way on an inverted axis
    ax.plot(wave, lim, '_', ms=8.5, mew=1.8, color=color, alpha=0.9, zorder=11)
    return [ax.annotate('', xy=(xx, yy + length), xytext=(xx, yy), zorder=13,
                        arrowprops=dict(arrowstyle='-|>', color=color, lw=1.8, alpha=0.9, shrinkA=0, shrinkB=0))
            for xx, yy in zip(wave, lim)]


def plot_sed(run, index):
    order = np.argsort(WAVE_UM)
    bands = run['lowsn_bands'][index]
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for kk in present(run, LOWSN):
        shift = shift_dict[kk]
        if f'inputs_{kk}' not in run:
            continue
        draws = run[f'inputs_{kk}'][index][:, bands]
        draws = draws[np.all(np.isfinite(draws), axis=1)]
        if len(draws) < 2:
            continue
        parts = ax.violinplot([draws[:, jj] for jj in range(len(bands))], positions=WAVE_UM[bands] * shift,
                              widths=0.04 * WAVE_UM[bands], showextrema=False)
        for body in parts['bodies']:
            body.set_facecolor(color_dict[kk])
            body.set_edgecolor('k')
            body.set_alpha(0.7)
            body.set_zorder(3)
    for kk in BEST_FIT_KEYS:
        ax.plot(WAVE_UM * shift_dict[kk], run[f'bestfit_{kk}'][index], 'D', ms=5.5, color=color_dict[kk],
                mec='k', mew=0.7, alpha=0.9, zorder=10)
    ax.plot(WAVE_UM[order], run['mags_clean'][index][order], '*', ms=8.5, color=color_dict['truth'], mec='k',
            mew=0.7, alpha=0.9, zorder=11)
    ax.errorbar(WAVE_UM, run['mags_obs'][index], yerr=run['uncs_obs'][index], fmt='o', ms=5.5,
                color=color_dict['obs'], mec='none', ecolor=color_dict['obs'], capsize=3, lw=1.5, alpha=0.9,
                zorder=12)
    flux_mag, flux_mag_err = asinh_mag(run['flux_flux'][index], run['flux_unc'][index], zp=0.0, floor=MAG_FLOOR)
    ax.errorbar(WAVE_UM[bands] * 1.05, flux_mag, yerr=flux_mag_err, fmt='s', ms=8.5, color=color_dict['lowsn_data'],
                mec='k', mew=0.7, ecolor=color_dict['lowsn_data'], capsize=3, lw=1.5, alpha=0.9, zorder=11)
    lim = limit_mag(run['flux_unc'][index])
    draw_upper_limits(ax, WAVE_UM[bands] * 1.1, lim, 0.4, color_dict['lowsn_data'])
    ax.set_xscale('log')
    ax.set_xticks([0.5, 1, 2, 4])
    ax.set_xticklabels(['0.5', '1', '2', '4'])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.invert_yaxis()
    ax.set_xlabel(r'observed wavelength [$\mu$m]', fontsize=LABEL_SZ)
    ax.set_ylabel('asinh magnitude', fontsize=LABEL_SZ)
    handles = [mpl.lines.Line2D([], [], marker='*', ls='none', ms=8.5, color=color_dict['truth'], label='truth'),
               mpl.lines.Line2D([], [], marker='o', ls='none', ms=5.5, color=color_dict['obs'], mec='none',
                                label='measured bands'),
               mpl.lines.Line2D([], [], marker='s', ls='none', ms=8.5, color=color_dict['lowsn_data'], mec='k',
                                label='low-S/N flux, S/N $= ' + ', '.join(f'{vv:.1f}' for vv in run['snr'][index]) + '$'),
               mpl.lines.Line2D([], [], marker='v', ls='none', ms=8.5, color=color_dict['lowsn_data'], mec='k',
                                label=fr'${LIMIT_NSIG:.0f}\sigma$ limit of the low-S/N bands')]
    handles += [mpl.lines.Line2D([], [], marker='D', ls='none', ms=5.5, color=color_dict[kk], mec='k', mew=0.7,
                                 label=label_dict[kk] + ': best fit, mc draws') for kk in BEST_FIT_KEYS]
    if 'chain_detect' in run:
        handles.append(mpl.patches.Patch(fc=color_dict['detect'], ec='k', alpha=0.7,
                                         label=label_dict['detect'] + ': mc draws'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.97), frameon=False, fontsize=LEG_SZ,
               ncol=2)
    fig.tight_layout()
    finish(fig, f'sed_obj{index}')


def plot_corner(run, index):
    chains = {kk: run[f'chain_{kk}'][index] for kk in present(run, ESTIMATORS)}
    fig = overlay_corner(chains, run['theta'][index], color_dict, label_dict, color_dict['truth'])
    if fig is not None:
        finish(fig, f'corner_obj{index}')


def mc_noise_summary(run_a, run_b, kk, param):
    noise = np.log(width_ratio(run_a['chain_missing'], run_b['chain_missing'])[:, param])
    ratio_a = width_ratio(run_a[f'chain_{kk}'], run_a['chain_missing'])[:, param]
    ratio_b = width_ratio(run_b[f'chain_{kk}'], run_b['chain_missing'])[:, param]
    return dict(noise=np.nanstd(noise), signal=np.nanstd(np.log(ratio_a)),
                corr=np.corrcoef(ratio_a, ratio_b)[0, 1])


def plot_mc_noise(run_a, run_b):
    nparam = 2
    fig, axes = plt.subplots(1, nparam, figsize=(7.0, 3.6))
    for pp, ax in enumerate(axes):
        lims = []
        for kk in ['flux', 'limit']:
            ratio_a = width_ratio(run_a[f'chain_{kk}'], run_a['chain_missing'])[:, pp]
            ratio_b = width_ratio(run_b[f'chain_{kk}'], run_b['chain_missing'])[:, pp]
            ax.plot(ratio_a, ratio_b, 'o', ms=4.2, color=color_dict[kk], mec='k', mew=0.7, alpha=0.8, zorder=9)
            lims += [np.nanmin([ratio_a, ratio_b]), np.nanmax([ratio_a, ratio_b])]
        grid = np.array([min(lims), max(lims)])
        ax.plot(grid, grid, color=color_dict['ref'], lw=1.5, zorder=6)
        ax.axhline(1, color=color_dict['ref'], lw=1.5, ls=':', zorder=6)
        ax.axvline(1, color=color_dict['ref'], lw=1.5, ls=':', zorder=6)
        ax.set_xlabel(r'$\sigma / \sigma_{\rm missing}$ for ' + PARAM_LABELS[pp] + ', seed 1', fontsize=LABEL_SZ - 2)
        ax.set_ylabel(r'$\sigma / \sigma_{\rm missing}$ for ' + PARAM_LABELS[pp] + ', seed 2', fontsize=LABEL_SZ - 2)
    fig.legend(handles=legend_handles(['flux', 'limit']), loc='upper center', bbox_to_anchor=(0.5, 1.06),
               frameon=False, fontsize=LEG_SZ, ncol=2)
    fig.tight_layout()
    finish(fig, 'mc_noise')


def print_table(run):
    print(f'{"estimator":10s} {"n":>4s} {"nmad":>6s} {"f_out":>6s} {"mbe":>7s} {"|dmed|":>7s} {"dsig":>6s} '
          f'{"w/miss":>7s} {"ok":>5s} {"sec":>5s}')
    for kk in present(run, ESTIMATORS):
        med = np.nanmedian(run[f'chain_{kk}'][:, :, 0], axis=1)
        stats = paper_stats(med, run['theta'][:, 0])
        dmed = np.nanmedian(np.abs(delta_med(run[f'chain_{kk}'], run['theta'])[:, 0]))
        dsig = (np.nanmedian(delta_sigma(run[f'chain_{kk}'], run['chain_clean'])[:, 0])
                if 'chain_clean' in run else np.nan)
        ratio = (np.nanmedian(width_ratio(run[f'chain_{kk}'], run['chain_missing'])[:, 0])
                 if 'chain_missing' in run else np.nan)
        print(f'{kk:10s} {stats["n"]:4d} {stats["nmad"]:6.3f} {stats["outlier"]:6.3f} {stats["mbe"]:+7.3f} '
              f'{dmed:7.2f} {dsig:+6.2f} {ratio:7.2f} {np.mean(run[f"use_res_{kk}"]):5.2f} '
              f'{np.median(run[f"seconds_{kk}"]):5.0f}')


def main():
    global savefig, FIG_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', default='results/lowsn')
    parser.add_argument('--savefig', action='store_true')
    parser.add_argument('--figdir', default=FIG_DIR)
    parser.add_argument('--repeat', default=None, help='a run of the same setup with another mc seed')
    parser.add_argument('--extra', default=None, help='a run of other estimators on the same objects and inputs')
    args = parser.parse_args()
    savefig = savefig or args.savefig
    FIG_DIR = args.figdir

    run = load_runs(args.runs)
    if args.extra:
        run = merge_runs(run, load_runs(args.extra))
    print_table(run)
    plot_deltas(run)
    plot_pp(run)
    plot_zz(run)
    plot_vs_snr(run)
    for index in np.where(run['saved'])[0]:
        plot_sed(run, index)
        plot_corner(run, index)
    if args.repeat:
        repeat = load_runs(args.repeat)
        assert np.array_equal(run['index'], repeat['index']), 'repeat must cover the same objects'
        for pp in range(2):
            for kk in ['flux', 'limit']:
                out = mc_noise_summary(run, repeat, kk, pp)
                print(f'{PARAM_LABELS[pp]:10s} {kk:6s} mc noise {out["noise"]:.3f}  signal {out["signal"]:.3f}  '
                      f'seed-to-seed corr {out["corr"]:.2f}')
        plot_mc_noise(run, repeat)


if __name__ == '__main__':
    main()
