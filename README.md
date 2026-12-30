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

By default the notebooks use the data behind the paper's figures, saved in `data/`:

- **Altimetry:** NASA-SSH grids from 2 November 1992 to 7 July 2025 (`NASAssh_199210_202507.nc`). The files for 4 and 11 November 2002 were unreadable when the analysis was run and are not included.
- **Prickly Bay tide gauge:** `d789.csv`, from 11 May 2011 to 30 September 2025 for Figs 2-4 and to 31 October 2025 for Fig 1.

`results.ipynb` makes Figs 1-4 and `supplement.ipynb` makes Fig S1. The inundation maps (Fig 5) are not made by this code. Fig 6 (`discussion.ipynb`) also needs an ICESat-2 ATL23 file that is too large to include here, and plotting helpers (`bbPlot`) that are not part of this package.

`data/` also has altimetry through August 2025 and April 2026. To use newer data, change `en` in `results.ipynb` and call `dl_fmt_uhslc` with `en=None, local=False` to download the latest tide gauge record. Results will differ slightly from the paper: with altimetry through August 2025, the mean 2050 projection from altimetry is 20.5 ± 4.4 cm instead of 21.0 ± 4.5 cm.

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
