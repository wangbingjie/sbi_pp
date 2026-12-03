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

## UNCOVER

`run_uncover.py` runs SBI++ on UNCOVER objects with spectroscopic redshifts, with equal weights and with joint resampling. It needs the UNCOVER photometric catalog, which is not part of this repository.

```
python experiments/run_uncover.py --catalog path/to/uncover_catalog.fits --start 0 --stop 100 --out results/uncover/chunk0
python experiments/plot_uncover.py --runs results/uncover --savefig
```
