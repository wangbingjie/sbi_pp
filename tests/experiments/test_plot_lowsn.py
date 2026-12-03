'''
===============================================================================
test_plot_lowsn.py
tests for the statistics in plot_lowsn.py
===============================================================================
- test_width_ratio: one for identical posteriors, two for a posterior twice as wide
- test_limit_mag: the 3 sigma limit of a 1 sigma flux at 30 mag is 2.5 log10(3) brighter,
  where the asinh softening is negligible
- test_normalize_run_single_band: a one-band run (scalar band and s/n per object) gains the
  per-band layout of multi-band runs
- test_present_keeps_order_and_skips_absent: only estimators with a chain are kept, in order
- test_merge_runs_adds_estimator: a detect-only run adds its keys without touching the base run
- test_merge_runs_rejects_mismatch: runs on other objects or other inputs are refused
- test_mc_noise_summary_identical: identical repeats give zero noise and unit correlation
- test_mc_noise_summary_pure_noise: repeats differing only by width noise give the injected scatter
- test_load_runs_aligns_inputs_with_objects: mc inputs saved for the first nsave objects of each chunk
  sit at their own object's row, and only those rows are marked saved
- test_upper_limit_arrows_point_fainter: on the inverted magnitude axis, each limit arrow runs from the
  limit to a larger (fainter) magnitude
- test_plot_sed_without_saved_inputs: an estimator merged without mc inputs is drawn without its violins
- test_detect_only_run_draws: a run of the detect estimator alone prints its table and draws its
  figures without the clean or missing chains
- test_plot_functions_run: every figure is drawn from a small fake run without error, with and
  without the detect estimator

usage:
    python -m pytest tests/
===============================================================================
'''

import numpy as np

import plot_lowsn as pc
import sbi_pp


def test_width_ratio():
    ref = np.random.default_rng(0).normal(0, 1, size=(1, 100000, 1))
    np.testing.assert_allclose(pc.width_ratio(ref, ref), [[1.0]])
    np.testing.assert_allclose(pc.width_ratio(2 * ref, ref), [[2.0]])


def test_limit_mag():
    flux_unc = sbi_pp.asinh_mag_to_maggies(30.0, pc.MAG_FLOOR)
    np.testing.assert_allclose(pc.limit_mag(np.array([flux_unc])), [30.0 - 2.5 * np.log10(3.0)], atol=1e-3)


def test_normalize_run_single_band():
    run = dict(lowsn_band=np.array([3, 5]), snr=np.array([1.0, 2.0]), flux_flux=np.array([1.0, 2.0]),
               flux_limit=np.zeros(2), flux_unc=np.ones(2))
    out = pc.normalize_run(run)
    np.testing.assert_array_equal(out['lowsn_bands'], [[3], [5]])
    for key in ['snr', 'flux_flux', 'flux_limit', 'flux_unc']:
        assert out[key].shape == (2, 1)
    multi = dict(lowsn_bands=np.array([[1, 3]]), snr=np.ones((1, 2)))
    assert pc.normalize_run(multi)['snr'].shape == (1, 2)


def test_present_keeps_order_and_skips_absent():
    run = {'chain_limit': 0, 'chain_clean': 0}
    assert pc.present(run, pc.ESTIMATORS) == ['clean', 'limit']


def test_merge_runs_adds_estimator():
    base = fake_run(estimators=['clean', 'missing', 'flux', 'limit'])
    extra = fake_run(estimators=['detect'])
    merged = pc.merge_runs(base, extra)
    assert 'chain_detect' in merged and 'chain_detect' not in base
    np.testing.assert_array_equal(merged['chain_flux'], base['chain_flux'])


def test_merge_runs_rejects_mismatch():
    base = fake_run(estimators=['clean'])
    for key in ['index', 'flux_flux']:
        extra = fake_run(estimators=['detect'])
        extra[key] = extra[key] + 1
        try:
            pc.merge_runs(base, extra)
        except AssertionError:
            continue
        raise AssertionError(f'mismatched {key} was accepted')


def test_mc_noise_summary_identical():
    run = fake_run()
    out = pc.mc_noise_summary(run, run, 'flux', 0)
    np.testing.assert_allclose(out['noise'], 0.0, atol=1e-12)
    np.testing.assert_allclose(out['corr'], 1.0)


def test_mc_noise_summary_pure_noise():
    run_a, run_b = fake_run(nobj=400), fake_run(nobj=400)
    scale = np.exp(np.random.default_rng(1).normal(0, 0.1, size=(400, 1, 1)))
    run_b['chain_missing'] = run_a['chain_missing'] * scale
    out = pc.mc_noise_summary(run_a, run_b, 'flux', 0)
    np.testing.assert_allclose(out['noise'], 0.1, rtol=0.15)


def fake_run(nobj=6, nbands=12, nkeep=200, nparam=3, nmc=20, estimators=pc.ESTIMATORS):
    rng = np.random.default_rng(0)
    theta = rng.uniform(0.5, 3.0, size=(nobj, nparam))
    mags = rng.uniform(24, 28, size=(nobj, nbands))
    bands = np.tile([3, 7], (nobj, 1))
    run = dict(index=np.arange(nobj), theta=theta, mags_clean=mags, uncs_clean=np.full_like(mags, 0.05),
               snr=rng.uniform(0.5, 3, size=(nobj, 2)), lowsn_bands=bands,
               flux_unc=np.full((nobj, 2), sbi_pp.asinh_mag_to_maggies(28.0, 35.0)))
    run['mags_obs'] = mags.copy()
    run['mags_obs'][:, [3, 7]] = np.nan
    run['uncs_obs'] = np.where(np.isfinite(run['mags_obs']), 0.05, np.nan)
    run['flux_flux'] = run['flux_unc'] * run['snr']
    run['flux_limit'] = np.zeros((nobj, 2))
    run['flux_detect'] = np.where(run['snr'] < 2, 0.0, run['flux_flux'])
    for kk in estimators:
        run[f'chain_{kk}'] = theta[:, None, :] + rng.normal(0, 0.2, size=(nobj, nkeep, nparam))
        run[f'use_res_{kk}'] = np.ones(nobj)
        run[f'seconds_{kk}'] = np.ones(nobj)
        run[f'inputs_{kk}'] = np.tile(np.hstack([mags, np.full_like(mags, 0.05)])[:2, None, :], (1, nmc, 1))
    for kk in pc.LOWSN:
        run[f'bestfit_{kk}'] = mags
    return run


def test_plot_functions_run():
    for estimators in [pc.ESTIMATORS, ['clean', 'missing', 'flux', 'limit']]:
        draw_all(fake_run(estimators=estimators))


def draw_all(run):
    pc.print_table(run)
    pc.plot_deltas(run)
    pc.plot_pp(run)
    pc.plot_zz(run)
    pc.plot_vs_snr(run)
    pc.plot_sed(run, 0)
    pc.plot_corner(run, 0)
    pc.plot_mc_noise(run, fake_run())


def test_load_runs_aligns_inputs_with_objects(tmp_path):
    nobj, nsave, nmc, ncol = 3, 2, 4, 6
    for cc in range(2):
        base = fake_run(nobj=nobj, estimators=['detect'])
        base['theta'] = np.arange(nobj)[:, None] + 10.0 * cc + np.zeros((1, 3))
        base['inputs_detect'] = np.stack([np.full((nmc, ncol), 10.0 * cc + jj) for jj in range(nsave)])
        np.savez(tmp_path / f'chunk{cc}.npz', **base)
    run = pc.load_runs(str(tmp_path))
    assert list(run['saved']) == [True, True, False, True, True, False]
    for row in np.where(run['saved'])[0]:
        assert np.all(run['inputs_detect'][row] == run['theta'][row, 0])
    assert np.all(np.isnan(run['inputs_detect'][~run['saved']]))


def test_detect_only_run_draws():
    run = fake_run(estimators=['detect'])
    pc.print_table(run)
    pc.plot_deltas(run)
    pc.plot_pp(run)
    pc.plot_zz(run)
    pc.plot_vs_snr(run)
    pc.plot_sed(run, 0)
    pc.plot_corner(run, 0)


def test_upper_limit_arrows_point_fainter():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.invert_yaxis()
    arrows = pc.draw_upper_limits(ax, np.array([1.0, 2.0]), np.array([25.0, 27.0]), 0.4, 'k')
    for arrow, lim in zip(arrows, [25.0, 27.0]):
        assert arrow.xy[1] == lim + 0.4 and arrow.xyann[1] == lim
    plt.close(fig)


def test_plot_sed_without_saved_inputs():
    run = fake_run(estimators=['clean', 'missing', 'flux', 'limit', 'detect'])
    del run['inputs_detect']
    pc.plot_sed(run, 0)
