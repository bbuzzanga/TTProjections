# for sys
import os
import os.path as op
import logging
import warnings
from pathlib import Path
from datetime import datetime, date, timedelta
from collections.abc import Iterable
from dateutil.relativedelta import relativedelta

# for calc
import numpy as np
import pandas as pd
import seaborn as sns
import xarray as xr
import scipy.stats as ss

# for geometry
from shapely.geometry import box
import geopandas as gpd

# for plotting
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec
import cmcrameri
import cmocean
import string

import cartopy.crs as ccrs
from cartopy.io import img_tiles as cimgt
import cartopy.feature as cfeature
# also requires pip install podaac-data-subscriber
# also requires rioxarray


class bbWarning(UserWarning):
    pass


class bbError(Exception):
    pass


class _ColorFormatter(logging.Formatter):
    _COLORS = {
        logging.INFO:     '\033[94m',
        logging.WARNING:  '\x1b[33;21m',
        logging.ERROR:    '\x1b[31;21m',
        logging.CRITICAL: '\x1b[31;1m',
    }
    _RESET = '\x1b[0m'

    def formatMessage(self, record):
        msg = super().formatMessage(record)
        if record.levelno >= logging.WARNING:
            msg = f'{record.levelname}: {msg}'
        color = self._COLORS.get(record.levelno, '')
        if color and os.sys.stdout.isatty():
            msg = f'{color}{msg}{self._RESET}'
        return msg


log = logging.getLogger('TTProjections')
log.setLevel(logging.INFO)
if not log.handlers:
    _handler = logging.StreamHandler(os.sys.stdout)
    _handler.setFormatter(_ColorFormatter(
        '  {funcName}:{lineno:<6} [{asctime}] {message}',
        datefmt='%b %d, %H:%M:%S',
        style='{',
    ))
    log.addHandler(_handler)

mpl.rcParams['figure.figsize']    = (10, 4)
mpl.rcParams['patch.facecolor']   = 'dimgray'
mpl.rcParams['axes.grid']         = True
mpl.rcParams['grid.color']        = 'k'
mpl.rcParams['grid.linestyle']    = '--'
mpl.rcParams['grid.alpha']        = 0.1
mpl.rcParams['figure.dpi']        = 100
mpl.rcParams['savefig.dpi']       = 300
mpl.rcParams['figure.autolayout'] = True

# global variables

PATH_WD = Path(__file__).parents[2] / 'data'
PATH_WD.mkdir(exist_ok=True)
PATH_FIGS = PATH_WD / 'Figures'

DCT_SCALE_LEN = {'m': 1, 'dm': 10, 'cm': 100, 'mm': 1000}
PROJP = ccrs.PlateCarree()

BASEMAP = cimgt.GoogleTiles(url='https://www.google.cn/maps/vt?lyrs=s@189&gl=cn&x={x}&y={y}&z={z}')
BASEMAP_D = cimgt.GoogleTiles(url='https://server.arcgisonline.com/ArcGIS/rest/services/Elevation/World_Hillshade_Dark/MapServer/tile/{z}/{y}/{x}.jpg')

REGION = 'Trinidad_Tobago'

S, N, W, E = [9.75, 12.37, -62.85, -60.15] # bounding box
BBOX = box(W, S, E, N) # shape

# TG, JASL ID, lat/lon, color, label
# obtained from : University of Hawaii Sea Level Center (https://uhslc.soest.hawaii.edu/)
DCT_TG_META = {'Prickly_Bay': ['789', (12.0, -61.767), 'firebrick', 'Prickly Bay'], # grenada
              'Point_Fortin': ['728a', (10.1, -61.417), 'gold', 'Point Fortin'],
              'Portf_Spain': ['248a', (10.65,-61.517), '#0077FF', 'Port of Spain'],
              'Pointe_Pitre': ['272a', (16.225, -61.532), 'darkgreen', 'Pointe-à-Pitre']}