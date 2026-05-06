# TTProjections

Sea-level rise (SLR) trend analysis and future projection toolkit for Trinidad and Tobago, focused on the Prickly Bay tide gauge station.

## What it does

The package downloads and preprocesses tide gauge records from the [University of Hawaii Sea Level Center (UHSLC)](https://uhslc.soest.hawaii.edu) and co-located satellite altimetry, then:

1. **Cleans and deseasonal-izes** the observations — removing outliers, monthly resampling, and stripping annual/semiannual harmonic cycles.
2. **Fits linear and quadratic trends** with full uncertainty quantification, including corrections for autocorrelated residuals via Generalized Least Squares (AR(1)).
3. **Projects future sea level** under SSP climate scenarios, computing prediction intervals that propagate both fitting uncertainty and residual variance.
4. **Visualizes** regional SLR rates on cartographic maps and compares altimetry to tide gauge time series.

Analysis notebooks in `notebooks/` reproduce the figures for a manuscript on local SLR at Trinidad and Tobago, including supplementary station comparisons (Port of Spain, Pointe-à-Pitre) and vertical land motion (VLM) estimates.

## Structure

```
src/TTProjections/
    utils.py    — data download, date conversion, harmonic removal, map colorbar
    utils1.py   — polynomial fitting, uncertainty estimation, SSP/observation loading
notebooks/
    results.ipynb             — main manuscript figures (Figs 1–4, 6)
    discussion.ipynb          — discussion section figures
    supplement.ipynb          — supplementary analysis and additional stations
    compare_uncertainty.ipynb — uncertainty methodology comparison
```

## Installation

```bash
conda create -n TTProj python=3 pip
conda activate TTProj
pip install -e .
```
## Dependencies

Core: `numpy`, `pandas`, `xarray`, `scipy`, `statsmodels`
Geospatial/plotting: `geopandas`, `cartopy`, `matplotlib`, `seaborn`, `cmcrameri`, `cmocean`
Data access: `podaac-data-subscriber`, `rioxarray`
