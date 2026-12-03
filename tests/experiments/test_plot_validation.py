'''
===============================================================================
test_plot_validation.py
tests for the statistics in plot_validation.py
===============================================================================
- test_paper_stats: nmad, outlier fraction, and mbe follow the definitions in wang+23 (baseline sbi section)
- test_delta_med: (median - truth) / half the 16-84 width
- test_delta_sigma: zero for identical posteriors, one for a posterior twice as wide
- test_pit: fraction of draws below the truth, nan for a nan chain
- test_bands_match_training_order: band names follow the training set; f150w (1.50 um) sits before
  f160w (1.54 um), with the wavelengths in the same order
- test_theta_labels_cover_all_parameters: one label per parameter of the 18-parameter model
- test_corner_ranges_cover_chains_and_truth: each range spans the bulk of the pooled chains and the
  truth, with padding, but not rare outlier draws; a dimension with no spread still gets a nonzero range
- test_overlay_corner_all_parameters: an 18-parameter overlay draws an 18 x 18 grid, even with a
  constant parameter, and ignores non-finite chains
- test_overlay_corner_legend_uses_leg_sz: the legend font follows LEG_SZ
- test_overlay_corner_no_finite_chain_returns_none: with no finite chain there is no figure, not a crash
- test_load_mode_aligns_inputs_with_objects: mc inputs saved for the first nsave objects of each chunk
  sit at their own object's row, nan elsewhere, and only those rows are marked saved
- test_concat_chunks_skips_empty_chunk: a chunk whose objects were all skipped (index only) is ignored
- test_concat_chunks_uses_every_chunks_input_keys: an inputs key missing from some chunks is filled
  with nan there, not dropped and not a KeyError
- test_concat_chunks_keeps_rows_aligned_when_a_chunk_lacks_a_key: a per-object key missing from one
  chunk is nan-filled there, so it stays row-aligned with theta; a key only in later chunks is kept
- test_concat_chunks_without_fitted_objects_raises: every chunk skipped gives a clear error
- test_sed_truth_star_above_noisy_marker: the small truth star is drawn over the larger noisy-band circle

usage:
    python -m pytest tests/
===============================================================================
'''

import numpy as np
import matplotlib
matplotlib.use('Agg')

import plot_validation as pv

# band order of the training set: filternames in create_sed_pbeta.py and create_full_h5.ipynb,
# github.com/wangbingjie/sbi_uncover (branch apjl)
TRAINING_BANDS = ['f435w', 'f606w', 'f814w', 'f105w', 'f125w', 'f140w',
                  'f150w', 'f160w', 'f200w', 'f277w', 'f356w', 'f444w']


def test_paper_stats():
    z_true = np.array([1.0, 1.0, 1.0, 1.0])
    z_phot = np.array([1.2, 1.0, 0.8, 2.0])  # dz = 0.1, 0, -0.1, 0.5
    stats = pv.paper_stats(z_phot, z_true)
    np.testing.assert_allclose(stats['nmad'], 1.48 * 0.1)
    np.testing.assert_allclose(stats['outlier'], 0.25)
    np.testing.assert_allclose(stats['mbe'], 0.125)


def test_delta_med():
    chain = np.random.default_rng(0).normal(1.0, 2.0, size=(1, 200000, 1))
    np.testing.assert_allclose(pv.delta_med(chain, np.array([[0.0]])), [[0.5]], atol=0.01)


def test_delta_sigma():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, size=(1, 200000, 1))
    np.testing.assert_allclose(pv.delta_sigma(ref, ref), [[0.0]])
    np.testing.assert_allclose(pv.delta_sigma(2 * ref, ref), [[1.0]])


def test_pit():
    chain = np.arange(10.0).reshape(1, 10, 1)
    np.testing.assert_allclose(pv.pit(chain, np.array([[2.5]])), [[0.3]])
    assert np.isnan(pv.pit(np.full((1, 10, 1), np.nan), np.array([[2.5]])))[0, 0]


def test_theta_labels_cover_all_parameters():
    assert len(pv.THETA_LABELS) == 18 and len(set(pv.THETA_LABELS)) == 18
    assert pv.PARAM_LABELS == pv.THETA_LABELS[:3]


def test_corner_ranges_cover_chains_and_truth():
    rng = np.random.default_rng(0)
    chain = np.column_stack([rng.uniform(0, 1, 10000), np.full(10000, 5.0)])
    chain[0, 0] = -100.0
    ranges = pv.corner_ranges([chain, chain + [0.5, 0.0]], np.array([2.0, 5.0]))
    lo, hi = ranges[0]
    assert -0.1 < lo < 0.0 and 2.0 < hi < 2.2
    lo, hi = ranges[1]
    assert lo < 5.0 < hi


def test_overlay_corner_all_parameters():
    rng = np.random.default_rng(0)
    chain = rng.normal(size=(300, 18))
    chain[:, 5] = 1.0
    chains = {'clean': chain, 'equal': chain + 0.1, 'resampled': np.full((300, 18), np.nan)}
    fig = pv.overlay_corner(chains, np.zeros(18), {'clean': 'k', 'equal': 'C0', 'resampled': 'C1'},
                            {'clean': 'a', 'equal': 'b', 'resampled': 'c'})
    assert len(fig.axes) == 18 * 18
    assert len(fig.legends[0].get_texts()) == 3


def test_bands_match_training_order():
    assert [bb.lower() for bb in pv.BANDS] == TRAINING_BANDS
    assert pv.WAVE_UM[TRAINING_BANDS.index('f150w')] < pv.WAVE_UM[TRAINING_BANDS.index('f160w')]


def test_overlay_corner_legend_uses_leg_sz():
    chain = np.random.default_rng(0).normal(size=(300, 3))
    fig = pv.overlay_corner({'clean': chain}, np.zeros(3), {'clean': 'k'}, {'clean': 'a'})
    assert all(tt.get_fontsize() == pv.LEG_SZ for tt in fig.legends[0].get_texts())


def test_overlay_corner_no_finite_chain_returns_none():
    chains = {'clean': np.full((300, 3), np.nan), 'equal': np.full((300, 3), np.nan)}
    assert pv.overlay_corner(chains, np.zeros(3), {'clean': 'k', 'equal': 'C0'},
                             {'clean': 'a', 'equal': 'b'}) is None


def test_load_mode_aligns_inputs_with_objects(tmp_path):
    nobj, nsave, nmc, ncol = 3, 2, 4, 6
    for cc in range(2):
        theta = np.arange(nobj)[:, None] + 10.0 * cc
        inputs = np.stack([np.full((nmc, ncol), 10.0 * cc + jj) for jj in range(nsave)])
        np.savez(tmp_path / f'noisy_chunk{cc}.npz', index=np.arange(nobj) + nobj * cc, mode='noisy',
                 theta=theta, inputs_equal=inputs, chain_equal=np.zeros((nobj, 5, 1)))
    run = pv.load_mode(str(tmp_path), 'noisy')
    assert run['inputs_equal'].shape == (2 * nobj, nmc, ncol)
    assert list(run['saved']) == [True, True, False, True, True, False]
    for row in np.where(run['saved'])[0]:
        assert np.all(run['inputs_equal'][row] == run['theta'][row, 0])
    assert np.all(np.isnan(run['inputs_equal'][~run['saved']]))


def fake_chunk(nobj, offset, inputs=None):
    chunk = dict(index=np.arange(nobj) + offset, theta=np.zeros((nobj, 1)) + offset, chain_equal=np.zeros((nobj, 5, 1)))
    chunk.update(inputs or {})
    return chunk


def test_concat_chunks_skips_empty_chunk():
    runs = [fake_chunk(3, 0, {'inputs_equal': np.zeros((2, 4, 6))}), dict(index=np.array([]))]
    run = pv.concat_chunks(runs)
    assert len(run['theta']) == 3 and list(run['saved']) == [True, True, False]


def test_concat_chunks_uses_every_chunks_input_keys():
    runs = [fake_chunk(3, 0, {'inputs_equal': np.ones((2, 4, 6))}),
            fake_chunk(3, 3, {'inputs_equal': np.ones((1, 4, 6)), 'inputs_resampled': np.ones((1, 4, 6))})]
    run = pv.concat_chunks(runs)
    assert run['inputs_resampled'].shape == (6, 4, 6)
    assert np.all(np.isnan(run['inputs_resampled'][:3])) and np.all(run['inputs_resampled'][3] == 1)
    assert list(run['saved']) == [True, True, False, True, False, False]


def test_sed_truth_star_above_noisy_marker(monkeypatch):
    figs = []
    monkeypatch.setattr(pv, 'finish', lambda fig, stem: figs.append(fig))
    nbands = len(pv.WAVE_UM)
    mags = np.full((1, nbands), 26.0)
    run = dict(missing_band=np.array([-1]), noisy_band=np.array([2]), mags_clean=mags, mags_obs=mags,
               uncs_obs=np.full((1, nbands), 0.1), bestfit_mags=mags,
               inputs_equal=np.full((1, 10, 2 * nbands), 26.0))
    pv.plot_sed(run, 'noisy', 0)
    ax = figs[0].axes[0]
    star = [ll for ll in ax.lines if ll.get_marker() == '*'][0]
    noisy = [ll for ll in ax.lines if ll.get_marker() == 'o' and ll.get_markerfacecolor() in ('w', (1, 1, 1, 1))
             and ll.get_markersize() > star.get_markersize() - 1][0]
    assert star.get_zorder() > noisy.get_zorder()


def test_concat_chunks_keeps_rows_aligned_when_a_chunk_lacks_a_key():
    first = fake_chunk(2, 0)
    second = dict(fake_chunk(2, 2), chain_x=np.ones((2, 3)))
    run = pv.concat_chunks([first, second])
    assert run['chain_x'].shape == (4, 3)
    assert np.all(np.isnan(run['chain_x'][:2])) and np.all(run['chain_x'][2:] == 1)
    first = dict(fake_chunk(2, 0), chain_x=np.ones((2, 3)))
    run = pv.concat_chunks([first, fake_chunk(2, 2)])
    assert run['chain_x'].shape == (4, 3) and np.all(np.isnan(run['chain_x'][2:]))


def test_concat_chunks_without_fitted_objects_raises():
    import pytest
    with pytest.raises(ValueError, match='no chunk'):
        pv.concat_chunks([dict(index=np.array([])), dict(index=np.array([]))])
