# DownWithTheThickness
Code to perform mock observations of given sky models using CASA (tested for ALMA band 1, 3, &amp; 7). Then the mock observation can go through a visibility MCMC-regression to find the best-fit YSO disk parameters. Single disk diagnostic figures and sample-wide analysis plots are also available. 

Refer to Columba et al. (2027) (https://arxiv.org/abs/2611.40876) if you found this code useful and for a practical application example. 
Feel free to contact me for any inquiries!

NOTE: this README is for the "classy" branch (soon to be merged on the main).

## Code functionalities

1. **Mock observation** (`mockobs.py`): simulate an observation of the sky model with CASA (`simobserve`/`simanalyze`) for the chosen band, exposure time and ALMA configuration.
2. **Visibilities MCMC regression** (`mcmc_regress.py`, `visibfit_functions.py`, GALARIO, emcee): sample the disk parameters in the visibility space to find the best-fit parameters.
3. **Plots** (`diskplots.py`): best-fit and MCMC figures for the given disk, produced by `diskfit_trigger.py`.

4. **Analysis** (`analysis.py`): collect results across targets and compare them with the simulation truths.


## Usage

Example for running the full pipeline for one target from the command line:

```bash
python diskfit_trigger.py  disk17_xy 3000 -Texp 3600 -config 11.7 -nsteps 5000
```

This runs the mock observation, the MCMC fit and produces the best-fit plots for `disk17_xy` at 3000 µm (3 mm). The 3600s exposure, the 11.7 configuration and 5000 MCMC steps are set explicitly here; they match the defaults.

**Positional arguments**

- `diskname`: target name (`diskNN_xx`), its index in the disk list, or `all` to run every disk sequentially.
- `wle_um`: observing wavelength in µm (e.g. `3000` for 3 mm).

**Optional arguments**

- `-Texp`: exposure time in seconds (default `3600`).
- `-config`: ALMA antenna configuration (default `11.7`).
- `-nsteps`: number of MCMC steps (default `5000`).
- `-two_comp`: fit the two-component model (gauss disc + plummer envelope. default off).
- `-replot_only`: only regenerate the best-fit figures, skipping the mock observation and MCMC.
- `-nRMS`: threshold, in RMS units, for detecting and removing extra sources (default `10`).
- `-compact_conf`: add a compact-configuration observation to the data (default off).

Run `python diskfit_trigger.py -h` to see the same list from the command line.



## Requirements

- Python >=3.8 (with `numpy`, `pandas`, `matplotlib`, `astropy`, `scipy`, `scikit-image`, `emcee`, `galario`, `uvplot`)
- CASA, providing `casatools` and `casatasks` (as python modules installed in the given environment)


## Configuration

Copy the example below into `./data/local_variables.py` and adjust the paths to your machine. Its settings are imported by all the other scripts.

### example of local_variables.py

```python
import os
os.environ["OMP_NUM_THREADS"] = "9" 	# set the desired number of threads to use for galario

data_prefix =    '/Users/gcolumba/PostDoc_Mac/PostProc/simulations/'        # directory with RT sky models in the given band
savedir_prefix = '/Users/gcolumba/PostDoc_Mac/PostProc/testruns/'           # local
ptgfile = '/Users/gcolumba/PostDoc_Mac/PostProc/Scripts/DownWithTheThickness/data/pointing_single1x.ptg.txt'
truth_path = '/Users/gcolumba/PostDoc_Mac/PostProc/Scripts/DownWithTheThickness/data/simulation_truths.dat'

Ncpu = None 	    # should detect automatically
progbar = True      # progress bar 
Nwalkers = 60		# mcmc walkers number
thin_f = 1			# thinning factor for the MCMC chains
fig_ext = '.png'
```

Key settings:

- `data_prefix`: directory with the simulated sky models (FITS files) for the chosen band.
- `savedir_prefix`: directory where run folders and results are written.
- `ptgfile`: pointing file used for the mock observation.
- `truth_path`: table of the simulation truths used in the analysis.
- `Nwalkers`: number of emcee walkers.
- `fig_ext`: extension for the matplotlib figures.


## Input files

- `pointing_single1x.ptg.txt`: ALMA pointing file for the mock observations (an example is provided).
- `simulation_truths.dat`: true parameters of each simulated disk, used to compare with the fitted values.

The numerical sky models to mock-observe are not provided in this repository, but they could be shared upon reasonable request to the authors of Columba+(2027) (https://arxiv.org/abs/2611.40876).


## Outputs

Each observing target's products are saved in its own folder at path `savedir_prefix/wavelength/run_name/disk_name/`. It contains the simulated visibilities, the MCMC chains, and the best-fit figures. 
