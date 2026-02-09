# Iterated posterior linearization and Hamiltonian Monte Carlo for log-Gaussian gamma process inference

This repository contains scripts for running Bayesian inference of log-Gaussian gamma process models using **iterated posterior linearization** and **Hamiltonian Monte Carlo (HMC)**. Inference results are saved automatically and can be visualized using the provided plotting utilities.

### Create and activate the conda environment

```bash
conda create -c conda-forge -n ipl_hmc_lggp_env "pymc>=5"
conda activate ipl_hmc_lggp_env
```

## Running Inference

After activating the environment, run inference using `python3` with any of the following scripts:

- `estimateLGGP_modulus.py`
- `estimateLGGP_modulus_plex.py`
- `estimateLGGP_raman.py`
- `estimateLGGP_raman_plex.py`
- `estimateLGGP_synthetic.py`
- `estimateLGGP_synthetic_plex.py`

### Example

```bash
python3 estimateLGGP_synthetic.py
```

All results are saved to the `results/` directory.

## Visualizing Results

To visualize the inference results, define the file paths in plots/resultPlots.py and run:

```bash
python3 plots/resultPlots.py
```
