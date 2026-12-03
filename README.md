# SBI++

A complete methodology based on simulation-based (likelihood-free) inference that is customized for astronomical applications. Specifically, SBI++ retains the fast inference speed of ~1 sec for objects in the observational training set distribution, and additionally permits parameter inference outside of the trained noise and data at ~1 min per object.

## Installation

```
git clone https://github.com/wangbingjie/sbi_pp.git
cd sbi_pp
pip install -e ".[density]"
```

SBI++ uses the [sbi](https://github.com/sbi-dev/sbi) package, tested with v0.27.0. Models trained with sbi v0.21.0 still load; `sbi_pp.load_posterior` converts them. The algorithms in `sbi_pp.py` are not specific to sbi. The `density` extra installs [zuko](https://github.com/probabilists/zuko), which is needed only for the optional joint weighting (`train_mag_density`).

## Data

The trained model, the training and test sets, and the noise model used in Wang et al. (2023) are on Zenodo: [10.5281/zenodo.24783921](https://doi.org/10.5281/zenodo.24783921). Download them into `data/`:

```
data/anpe_i20.pt           trained model (state_dict)
data/train.i20.npz         training set
data/test.i20.npz          test set
data/toy_noise_xy.i20.txt  noise model
data/anpe_i20.p            training summary (optional; not read by the code)
```

## Contents

* `sbi_pp.py`: all the functions implementing SBI++
* `sbi_train.py`: how to train an SBI model
* `tutorial.ipynb`: a short tutorial showing how SBI++ works
* `experiments/`: validation runs on the simulated test set; see `experiments/README.md`
* `tests/`: unit tests; they use a small model in `tests/data`, not the Zenodo data

## Changes in v0.3

* Low-S/N bands and upper limits: a band can be given in flux instead of magnitude, as a measured flux (e.g., from forced photometry) or as an upper limit. See [Low-S/N bands and upper limits](#low-sn-bands-and-upper-limits).
* Inputs are checked up front: every array in `obs` must match the number of training bands, each low-S/N uncertainty must be finite and positive, and `mag_floor` must be a finite number.
* `sbi_pp()` no longer adds working keys (`mags_sbi`, `missing_mask`, ...) to the caller's `obs`. They are in the `obs` it returns.

## Changes in v0.2

* Runs on sbi v0.27.0, and loads models trained with sbi v0.21.0.
* Posterior draws for the Monte Carlo inputs are made in batches. Each input gets `tmax_per_obj` seconds, and the whole object gets `tmax_all` minutes.
* Optional joint weighting: with `sbi_params['log_mag_density']`, the Monte Carlo inputs follow p(x* | x_obs) instead of the truncated Gaussian alone. Fits whose resampled pool is too small are flagged `use_res = 0`.
  * Joint weighting is recommended when the observed uncertainties are well above the training noise model, roughly 10 times or more. On the simulated test set, it gives posteriors close to the clean fit. Equal weights give broad or multimodal redshift posteriors, with spurious modes away from the truth.
  * At high inflation, the effective sample size of the default pool (`npool = 10000`) often falls below `min_ess`. Raise `run_params['npool']` (e.g., to 100000) if many fits are flagged `use_res = 0`.
* Bug fixes in the combined missing and noisy branch, for a single noisy band, for exact neighbor matches, and for timeouts. Every `use_res` flag is an integer.

## Low-S/N bands and upper limits

How to enter a band depends on what the catalog gives for it:

| case | `mags`, `mags_unc` | `lowsn_flux`, `lowsn_flux_unc` |
|---|---|---|
| detected band | magnitude and its uncertainty | NaN |
| low-S/N or undetected band, with a measured flux (forced photometry) | NaN | flux and its $1\sigma$ uncertainty, in maggies |
| undetected band, with only an $n\sigma$ upper limit $f_{\rm lim}$ | NaN | 0 and $f_{\rm lim}/n$, in maggies |
| no data | NaN | NaN |

A band with no data is treated as missing, as before. A band given as a low-S/N flux is imputed from the nearest neighbors in the training set. The draws are then weighted by the Gaussian likelihood of the flux. Any band given in flux needs `sbi_params['mag_floor']`, the asinh magnitude floor of the training set. A band cannot have both a magnitude and a low-S/N flux.

### Measured flux (forced photometry)

SBI++ can also take the measured flux of a low-S/N or undetected band, as given by forced photometry. The flux can be below $1\sigma$ or negative.

```python
lowsn_flux = np.full(nbands, np.nan)
lowsn_flux_unc = np.full(nbands, np.nan)
lowsn_flux[jj], lowsn_flux_unc[jj] = flux_jj, flux_unc_jj   # in maggies
mags[jj], mags_unc[jj] = np.nan, np.nan
obs = dict(mags=mags, mags_unc=mags_unc, lowsn_flux=lowsn_flux, lowsn_flux_unc=lowsn_flux_unc)
sbi_params['mag_floor'] = 35.0
chain, obs, flags = sbi_pp.sbi_pp(obs, run_params, sbi_params)
```

### Upper limit

An upper limit is entered as a flux of zero with a $1\sigma$ uncertainty. For an $n\sigma$ upper limit $f_{\rm lim}$, the uncertainty is $f_{\rm lim}/n$. For a $3\sigma$ limit of 28.5 AB mag in band `jj`:

```python
f_lim = 10 ** (-0.4 * 28.5)       # 3-sigma limit in maggies
lowsn_flux[jj] = 0.0
lowsn_flux_unc[jj] = f_lim / 3    # 1-sigma
mags[jj], mags_unc[jj] = np.nan, np.nan
```

### Notes

Tests of both cases on the simulated test set are in `experiments/README.md`.

The neighbor search uses every band with data, including the low-S/N fluxes, with the usual $\chi^2$ cut. When most bands are low-S/N, this cut also trims the tail of the flux likelihood. The missing and low-S/N bands are drawn from per-band KDEs. Without joint weighting, the flux likelihood reweights the low-S/N band, but not other missing bands that correlate with it.

If the weighted pool is too small (effective sample size below `min_ess`), the fit is flagged `use_res = 0`. Raise `run_params['npool']` in that case.

## Tests

```
pip install -e ".[experiments,test]"
python -m pytest
```

The plotting tests need a LaTeX installation, because the figures use `text.usetex`.

## Citations

If you find this code useful in your research, please cite [Wang et al., 2023](https://ui.adsabs.harvard.edu/abs/2023ApJ...952L..10W/abstract):

```
@ARTICLE{2023ApJ...952L..10W,
       author = {{Wang}, Bingjie and {Leja}, Joel and {Villar}, V. Ashley and {Speagle}, Joshua S.},
        title = "{SBI$^{++}$: Flexible, Ultra-fast Likelihood-free Inference Customized for Astronomical Applications}",
      journal = {\apjl},
     keywords = {Algorithms, Astrostatistics, Computational astronomy, 1883, 1882, 293, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Astrophysics of Galaxies},
         year = 2023,
        month = jul,
       volume = {952},
       number = {1},
          eid = {L10},
        pages = {L10},
          doi = {10.3847/2041-8213/ace361},
archivePrefix = {arXiv},
       eprint = {2304.05281},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2023ApJ...952L..10W},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

If using the code as is, please also cite the following:

The sbi package
```
@article{tejero-cantero2020sbi,
  doi = {10.21105/joss.02505},
  url = {https://doi.org/10.21105/joss.02505},
  year = {2020},
  publisher = {The Open Journal},
  volume = {5},
  number = {52},
  pages = {2505},
  author = {Alvaro Tejero-Cantero and Jan Boelts and Michael Deistler and Jan-Matthis Lueckmann and Conor Durkan and Pedro J. Gonçalves and David S. Greenberg and Jakob H. Macke},
  title = {sbi: A toolkit for simulation-based inference},
  journal = {Journal of Open Source Software}
}
```

and the SNPE_C algorithm
```
@ARTICLE{2019arXiv190507488G,
       author = {{Greenberg}, David S. and {Nonnenmacher}, Marcel and {Macke}, Jakob H.},
        title = "{Automatic Posterior Transformation for Likelihood-Free Inference}",
      journal = {arXiv e-prints},
     keywords = {Computer Science - Machine Learning, Statistics - Machine Learning},
         year = 2019,
        month = may,
          eid = {arXiv:1905.07488},
        pages = {arXiv:1905.07488},
          doi = {10.48550/arXiv.1905.07488},
archivePrefix = {arXiv},
       eprint = {1905.07488},
 primaryClass = {cs.LG},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2019arXiv190507488G},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```
