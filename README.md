# TTProjections

Sea-level rise (SLR) trend analysis and future projection toolkit for Trinidad and Tobago, focused on the Prickly Bay tide gauge station.

## What it does

The package downloads and preprocesses tide gauge records from the [University of Hawaii Sea Level Center (UHSLC)](https://uhslc.soest.hawaii.edu) and co-located satellite altimetry, then:

1. **Cleans and deseasonal-izes** the observations — removing outliers, monthly resampling, and stripping annual/semiannual harmonic cycles.
2. **Fits linear and quadratic trends** with full uncertainty quantification, including corrections for autocorrelated residuals via Generalized Least Squares (AR(1)).
3. **Projects future sea level** under SSP climate scenarios, computing prediction intervals that propagate both fitting uncertainty and residual variance.
4. **Visualizes** regional SLR rates on cartographic maps and compares altimetry to tide gauge time series.

Analysis notebooks in `notebooks/` reproduce the figures for a manuscript on local SLR at Trinidad and Tobago, including supplementary station comparisons (Port of Spain, Pointe-à-Pitre) and vertical land motion (VLM) estimates.

## Data used in the paper

The notebooks read the saved copies in `data/`, so they reproduce the paper's figures without downloading new data (only the map backgrounds are fetched):

- **Altimetry:** NASA-SSH grids from 2 November 1992 to 27 April 2026 (`NASAssh_199210_202604.nc`). The grids for 17 and 24 June 2019 did not download correctly and are not included; adding them does not change the reported results.
- **Prickly Bay tide gauge:** `d789.csv`, from 11 May 2011 to 31 March 2026.
- **Projections and observation extrapolation:** `sealevel_global_explorer_data_mrg_id_8420.xlsx`, from the [Sea Level Explorer](https://earth.gov/sealevel).

`results.ipynb` makes Figs 1-4 and `supplement.ipynb` makes Fig S1. The inundation maps (Fig 5) are not made by this code. Fig 6 (`discussion.ipynb`) also needs an ICESat-2 ATL23 file that is too large to include here, and plotting helpers (`bbPlot`) that are not part of this package.

To use newer data, set a later `en` in `results.ipynb` (altimetry) and pass `local=False` to `dl_fmt_uhslc`, `load_ssp`, `load_obse` or `load_explorer`. Results will then differ from the paper. `data/` also keeps two shorter altimetry files, ending in July and August 2025.

## Structure

```
src/TTProjections/
    utils.py    — data download, date conversion, harmonic removal, polynomial fitting,
                  uncertainty estimation, SSP/observation loading, map helpers
notebooks/
    results.ipynb             — main manuscript figures (Figs 1–4)
    discussion.ipynb          — discussion section figures (Fig 6)
    supplement.ipynb          — supplementary analysis and additional stations (Fig S1)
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
