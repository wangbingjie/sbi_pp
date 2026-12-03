# Experiments

Validation runs for SBI++. They are not needed to use `sbi_pp.py`. They reproduce the checks behind the features added in v0.2.

Run every command from the repository root, after `pip install -e ".[experiments]"`. The data come from Zenodo (see the main README) and go in `data/`. Outputs go to `results/` and figures to `figs/`; both are git-ignored.

The runs take hours on a CPU. Split them into chunks with `--start` and `--stop`, and run the chunks in parallel.

## Simulated test set

`run_validation.py` runs SBI++ on the simulated test set with one noisy band, one missing band, or both. This follows the validation tests of Wang et al. (2023, Sec. 4.2).

```
python experiments/run_validation.py --mode noisy --start 0 --stop 50 --out results/validation/noisy_chunk0
python experiments/plot_validation.py --runs results/validation --savefig
```

`plot_validation.py` makes the P-P plot, the photo-z plot, the delta_med and delta_sigma histograms, and a corner plot of all 18 parameters per object.

## Equal vs. joint weights

`compare_weights.py` compares the equal-weight Monte Carlo average used in the code with the joint weighting by p(x*), on the simulated test set.

```
python experiments/compare_weights.py --model data/anpe_i20.pt --train data/train.i20.npz \
    --test data/test.i20.npz --noise data/toy_noise_xy.i20.txt --mode noisy --out results/weights/inflate5.npz
python experiments/plot_compare_weights.py --runs results/weights --savefig
```

## Low-S/N bands

`validation_lowsn.py` replaces `--nlowsn` random bands of each test-set object with low-S/N fluxes. The S/N is drawn uniformly between 0.5 and 3, per band. Each object is fit five ways:

* `clean`: the unperturbed photometry (the reference);
* `missing`: the bands dropped;
* `flux`: the bands as measured fluxes, $f \pm \sigma$;
* `limit`: the bands as $1\sigma$ upper limits, $0 \pm \sigma$;
* `detect`: the measured flux, or $0 \pm \sigma$ if it is below $2\sigma$.

The statistics below use objects 0 to 149, run in three chunks of 50:

```
python experiments/validation_lowsn.py --nlowsn 3 --start 0 --stop 50 --out results/lowsn_n3/chunk0
python experiments/validation_lowsn.py --nlowsn 3 --start 50 --stop 100 --out results/lowsn_n3/chunk1
python experiments/validation_lowsn.py --nlowsn 3 --start 100 --stop 150 --out results/lowsn_n3/chunk2
python experiments/plot_lowsn.py --runs results/lowsn_n3 --savefig
```

`plot_lowsn.py` makes the same figures as `plot_validation.py`, plus the posterior width against S/N and an SED plot per object. It also prints the statistics table. An object with fewer detected bands than `--nlowsn` is skipped.

Redshift statistics ($\sigma_{\rm NMAD}$, $f_{\rm out}$, $\delta_{\rm MBE}$):

| fit | one low-S/N band (150 objects) | three low-S/N bands (149 objects) |
|---|---|---|
| clean | 0.091, 0.187, +0.010 | 0.091, 0.188, +0.010 |
| missing | 0.092, 0.187, +0.009 | 0.126, 0.282, +0.020 |
| flux | 0.095, 0.193, +0.012 | 0.106, 0.262, +0.010 |
| limit | 0.083, 0.207, +0.021 | 0.124, 0.302, +0.038 |
| detect | 0.085, 0.180, +0.015 | 0.117, 0.289, +0.020 |
