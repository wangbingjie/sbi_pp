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
* `experiments/`: validation runs on the simulated test set and on UNCOVER; see `experiments/README.md`
* `tests/`: unit tests; they use a small model in `tests/data`, not the Zenodo data

## Changes in v0.2

* Runs on sbi v0.27.0, and loads models trained with sbi v0.21.0.
* Posterior draws for the Monte Carlo inputs are made in batches. Each input gets `tmax_per_obj` seconds, and the whole object gets `tmax_all` minutes.
* Optional joint weighting: with `sbi_params['log_mag_density']`, the Monte Carlo inputs follow p(x* | x_obs) instead of the truncated Gaussian alone. Fits whose resampled pool is too small are flagged `use_res = 0`.
  * Joint weighting is recommended when the observed uncertainties are well above the training noise model, roughly 10 times or more. On the simulated test set, it gives posteriors close to the clean fit. Equal weights give broad or multimodal redshift posteriors, with spurious modes away from the truth.
  * At high inflation, the effective sample size of the default pool (`npool = 10000`) often falls below `min_ess`. Raise `run_params['npool']` (e.g., to 100000) if many fits are flagged `use_res = 0`.
* Bug fixes in the combined missing and noisy branch, for a single noisy band, for exact neighbor matches, and for timeouts. Every `use_res` flag is an integer.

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
