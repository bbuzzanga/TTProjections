from TTProjections import *
import scipy.stats as ss
import statsmodels.api as sm
from mpl_toolkits.axes_grid1 import make_axes_locatable
import cartopy


# --- download ---

def dl_fmt_uhslc(tg_id, en='202412312300', freq='MS', remove_ann=True, qH=0.99, units='mm', local=True):
    """ Get tide gauge data from UHSLC then
        remove outliers and resample to monthly

        By default this reads the daily copy saved in data/ (used for the paper).
        local=False downloads instead; UHSLC revises and extends its fast-delivery
        records over time, so results will change
    """
    from urllib.error import HTTPError

    scale = DCT_SCALE_LEN[units]
    tstep = 'hourly' if freq == 'h' else 'daily'
    qual = 'fast' if len(tg_id) == 3 else 'rqds/atlantic'
    url = f'https://uhslc.soest.hawaii.edu/data/csv/{qual}/{tstep}/{tstep[0]}{tg_id}.csv'

    cols = f'Year Month Day Hour {tg_id}'.split()
    cols.remove('Hour') if tstep != 'hourly' else ''
    local_path = Path(__file__).parent.parent.parent / 'data' / Path(url).name
    if local:
        if not local_path.exists():
            raise FileNotFoundError(f'No saved copy of {local_path.name}; use local=False to download it')
        df0 = pd.read_csv(local_path, header=None, names=cols)
    else:
        try:
            df0 = pd.read_csv(url, header=None, names=cols)
        except HTTPError as e:
            print(f"HTTP error: {e.code} - {e.reason}, falling back to local file")
            df0 = pd.read_csv(local_path, header=None, names=cols)

    dt = pd.to_datetime(df0[df0.columns[:-1]])
    ser_tg_in = pd.Series(df0[tg_id].to_numpy(), index=dt, name=tg_id)
    ser_tg_in = ser_tg_in.astype(np.float32).where(ser_tg_in>-1e4).dropna()
    try:
        ser_tg_in = ser_tg_in.loc[:en].dropna()
    except:
        pass

    assert (ser_tg_in>0).all(), 'Negative values?'
    print(f'Got TG {tg_id} from {ser_tg_in.index[0].date()} to {ser_tg_in.index[-1].date()}')

    if qH:
        q_low, q_high = ser_tg_in.quantile([1-qH, qH])
        ser_tg_in1 = ser_tg_in[(ser_tg_in >= q_low) & (ser_tg_in <= q_high)].dropna()
    else:
        ser_tg_in1 = ser_tg_in

    if remove_ann:
        ser_tg_in1 = rm_ann(ser_tg_in1.index, ser_tg_in1)[0]

    ser_tg_in1_mon = ser_tg_in1.resample(freq).mean().dropna()
    return ser_tg_in1_mon * (scale/1000)


# --- summary ---

def da_mmm(da, fmt='.2f', units='', prefix=''):
    """ Print the min, mean and max of a DataArray """
    units = da.attrs.get('units', units)
    mi, mu, ma = [float(i) for i in (da.min(), da.mean(), da.max())]
    print(f'{prefix}Min | Mean | Max: {mi:{fmt}} | {mu:{fmt}} | {ma:{fmt}} ({units})')


# --- time conversion ---

def date2dec(lst_dates):
    """
    Convert a list (or one) datetimes to decimal years.
    Dates should contain hours for correct accuracy.
    """
    if not isinstance(lst_dates, Iterable):
        lst_dates = [lst_dates]
    if isinstance(lst_dates, (pd.Series, pd.DataFrame)):
        assert not lst_dates.empty, 'No datetimes!'
    assert not isinstance(lst_dates[0], str), 'Convert strings to datetimes'

    if isinstance(lst_dates, xr.DataArray):
        lst_dates = pd.to_datetime(lst_dates)

    lst_dt_dec = []
    for dt in lst_dates:
        year_start = datetime(dt.year, 1, 1)
        year_end = year_start.replace(year=dt.year+1)
        sec_in_year = float((year_end - year_start).total_seconds())
        lst_dt_dec.append(dt.year + ((dt-year_start).total_seconds()/sec_in_year))

    return np.array(lst_dt_dec)


def dec2date(lst_decyr, t0=False):
    """
    Convert an iterable (or single) list of decimal dates to datetimes.
    """
    from collections.abc import Iterable
    if not isinstance(lst_decyr, Iterable): lst_decyr = [lst_decyr]
    assert isinstance(lst_decyr[0], float), 'Must provide array of floats!'
    assert lst_decyr[0] > 0 or t0, 'Must give first year if dec start at 0'
    if lst_decyr[0] > 0 and t0: raise bbError('First date is good, t0 should be false')

    if t0:
        try: t0.hour > 0
        except: warnings.warn('Specify hours of ref time to prevent mistakes', bbWarning)
        t0        = date2dec(t0) if not isinstance(t0, (np.float64, np.ndarray)) else t0
        lst_decyr = np.array(lst_decyr) + t0

    lst_dates = []
    for decyr in lst_decyr:
        year  = int(decyr)
        begyr = datetime(year, 1, 1)
        endyr = begyr.replace(year=begyr.year+1)
        rem   = round((decyr-year) * (endyr-begyr).total_seconds())
        lst_dates.append(begyr + timedelta(seconds=rem))
    return np.array(lst_dates)


def rm_ann(x, y):
    """Remove annual + semiannual harmonic components from y(t), preserving mean and trend."""
    x = date2dec(x)
    t = x - np.mean(x)

    X = np.column_stack([
        np.ones_like(t),
        t,
        np.cos(2*np.pi*x),
        np.sin(2*np.pi*x),
        np.cos(4*np.pi*x),
        np.sin(4*np.pi*x)
    ])

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    seasonal = (beta[2]*np.cos(2*np.pi*x) +
                beta[3]*np.sin(2*np.pi*x) +
                beta[4]*np.cos(4*np.pi*x) +
                beta[5]*np.sin(4*np.pi*x))

    return y - seasonal, seasonal


def rm_ann_xr(da, st=None, en=None, min_valid_pct=50):
    """Remove annual cycle using linear fit; returns (deseasoned, seasonal)."""
    tdim = 'time'
    da = da.sel({tdim: slice(st, en)})
    dt = pd.to_datetime(da[tdim])
    decyr = date2dec(dt)
    mu = decyr.mean()
    t = decyr - mu

    min_valid = int(len(da[tdim]) * min_valid_pct / 100)
    valid = da.notnull().sum(tdim)
    dam = da.where(valid >= min_valid)
    n_invalid = dam.isnull().all(tdim).sum().item()
    n_times = len(dam[tdim].dropna(tdim))
    if n_invalid > 0:
        log.warning(f'Masking {n_invalid} grid cells with < {min_valid_pct}% data points in timeseries.')

    arr = dam.values
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    elif arr.ndim == 3:
        arr = arr.reshape(len(da[tdim]), -1)

    A = np.vstack([np.ones_like(t), t, np.cos(2 * np.pi * t), np.sin(2 * np.pi * t),
                   np.cos(4 * np.pi * t), np.sin(4 * np.pi * t)]).T

    coeffs_list = []
    for i in range(arr.shape[1]):
        valid_mask = ~np.isnan(arr[:, i])
        A_valid = A[valid_mask]
        arr_valid = arr[valid_mask, i]
        if len(arr_valid) >= A.shape[1]:
            coeffs, _, _, _ = np.linalg.lstsq(A_valid, arr_valid, rcond=None)
        else:
            coeffs = np.full(A.shape[1], np.nan)
        coeffs_list.append(coeffs)

    coeffs = np.array(coeffs_list)
    if arr.shape[1] == 1:
        coeffs = coeffs[0]

    seasonal_cols = [0, 2, 3, 4, 5]

    if da.ndim == 1:
        fit_vals = A[:, seasonal_cols] @ coeffs[seasonal_cols].T
    else:
        seasonal_fit = A[:, seasonal_cols] @ coeffs[:, seasonal_cols].T
        fit_vals = seasonal_fit.reshape(da.shape)

    da_fit = xr.DataArray(fit_vals, coords=da.coords, dims=da.dims, name='Seasonal')

    attrs = {**da.attrs, 'st': str(dt[0]), 'en': str(dt[-1]),
             'n': n_times, 'center_time': mu}

    da_cln = (dam - da_fit).assign_attrs(attrs)
    return da_cln, da_fit.assign_attrs(attrs)


# --- cartopy / plotting ---

def cartopy_cbar(im, xlabel='', orient='vertical', fontsize=13, labelsize=13, **plot_kws):
    im = im.get_children()[0] if isinstance(im, cartopy.mpl.geoaxes.GeoAxesSubplot) else im
    dct_ps = dict(ylabel='', size='5%', pad=0.15, ticks=None, pack_start=False)
    dct_ps.update(**plot_kws)

    extend = dct_ps.get('extend', 'neither')

    divider = make_axes_locatable(im.axes)
    if orient == 'vertical':
        cbar_ax = divider.new_horizontal(size=dct_ps['size'], pad=dct_ps['pad'],
                            axes_class=plt.Axes, pack_start=dct_ps['pack_start'])
    else:
        cbar_ax = divider.new_vertical(size=dct_ps['size'], pad=dct_ps['pad'],
                            axes_class=plt.Axes, pack_start=dct_ps['pack_start'])

    cbar_ax = im.get_figure().add_axes(cbar_ax)
    cbar_ax.set_xlabel(xlabel) if isinstance(xlabel, str) else cbar_ax.set_xlabel(xlabel[0], size=xlabel[1], labelpad=12)
    cbar_ax.tick_params(labelsize=labelsize)

    cbar = plt.colorbar(im, cax=cbar_ax, ticks=dct_ps['ticks'], spacing='uniform', extend=extend)
    cbar.set_label(dct_ps['ylabel'], color=dct_ps.get('color', 'k'), rotation=270,
                   labelpad=dct_ps.get('labelpad', 20), fontsize=fontsize)
    cbar_ax.set_yscale('linear')
    return cbar


# --- fitting ---

def fit_lsq(da, tdim='time', min_valid_pct=50, deg=1):
    """Fit linear/quadratic polynomial using xarray and calculate uncertainty."""
    decyr = date2dec(da[tdim])
    mu = decyr.mean()
    decyr = decyr - mu

    min_valid = int(len(da[tdim]) * min_valid_pct / 100)
    valid = da.notnull().sum(tdim)
    dam = da.where(valid >= min_valid).copy()
    n_invalid = dam.isnull().all(tdim).sum().item()
    n_times = len(dam[tdim].dropna(tdim))
    if n_invalid > 0:
        log.warning(f'Masking {n_invalid} grid cells with < {min_valid_pct}% data points in timeseries.')

    ds = dam.assign_coords({tdim: decyr}).polyfit(tdim, deg, cov=True)

    da_coeffs = ds['polyfit_coefficients']
    assert deg == da_coeffs.isel(degree=0).degree, \
        'Coefficients are in an unexpected order; cant get cov'
    da_cov = ds['polyfit_covariance']

    da_fit = xr.polyval(dam.assign_coords({tdim: decyr})[tdim],
                        da_coeffs).assign_coords({tdim: dam[tdim]})

    attrs = da.attrs.copy()
    attrs['units'] = f"{attrs.get('units', '')}/yr"
    return da_coeffs.assign_attrs({**attrs, 'n': n_times, 'center_time': mu}), da_cov, da_fit


def fit_lsq_quad_rates(da_in, tdim='time', min_valid_pct=50):
    """Fit a quadratic, but return the tangent rate at each time."""
    da_coeffs = fit_lsq(da_in.copy(), tdim, min_valid_pct, deg=2)[0]
    center_time = da_coeffs.attrs['center_time']
    t_centered = date2dec(da_in['time']) - center_time
    da_times = xr.DataArray(t_centered, dims=tdim, coords={tdim: da_in[tdim]})
    da_rates = 2*da_coeffs.sel(degree=2) * da_times + da_coeffs.sel(degree=1)
    return da_rates.rename('rate').assign_attrs(da_coeffs.attrs)


def unc_lsq(da_coeffs, da_cov, deg, alpha=0.05):
    """Estimate the uncertainty of the 'deg' coefficient.

    Args:
        da_coeffs: xarray.DataArray of polynomial coefficients (from polyfit)
        da_cov: xarray.DataArray or np.ndarray, covariance matrix of coefficients
        deg: int, which coefficient (1 for slope, 2 for acceleration)
        alpha: float, significance level (0.05 for 95%, 0.34 for ~66%, None for SE)
    """
    assert deg in [1, 2], 'Only 1 or 2 polynomials are supported'

    da_var_diag = xr.apply_ufunc(
        np.diagonal, da_cov,
        input_core_dims=[['cov_i', 'cov_j']],
        output_core_dims=[['degree']],
        vectorize=True).assign_coords(degree=da_coeffs.degree)

    da_se = np.sqrt(da_var_diag)

    coeff = da_coeffs.sel(degree=deg) * deg
    coeff_se = da_se.sel(degree=deg) * deg
    unc = coeff_se

    if alpha is not None:
        assert 'n' in da_coeffs.attrs.keys(), 'Needs n from "fit_lsq"'
        df = da_coeffs.attrs['n'] - (deg + 1)
        tcrit = ss.t.ppf(1 - alpha/2, df)
        ci_low = coeff - tcrit * coeff_se
        ci_high = coeff + tcrit * coeff_se
        unc = (0.5*(ci_high - ci_low))

    return unc


def unc_glsar(da, tdim='time'):
    """Calculate the uncertainty of parameters accounting for autocorrelation."""
    decyr = date2dec(da[tdim])
    mu = decyr.mean()
    t = decyr - mu
    n_times = len(da[tdim])

    dat = da.to_numpy().reshape(n_times, -1)
    dat_res = np.full_like(dat, np.nan)
    for i in range(dat.shape[1]):
        ser_ts0 = pd.Series(dat[:, i], index=t)
        ser_ts  = ser_ts0.dropna()
        t_valid = ser_ts.index.to_numpy()

        t_mu = t_valid.mean()
        t_center = t_valid - t_mu
        X = np.column_stack((0.5 * t_center**2, t_center, np.ones_like(t_center)))
        model = sm.GLSAR(ser_ts.to_numpy(), X, rho=1)
        res = model.iterative_fit(maxiter=10)

        C = res.cov_params()
        var_p2 = C[0, 0]
        var_b  = C[1, 1]
        cov_p2b = C[0, 1]

        var_a  = 4 * var_p2
        cov_ab = 2 * cov_p2b

        rate_var_valid = (t_center**2)*var_a + var_b + 2*t_center*cov_ab
        rate_se_valid = np.sqrt(rate_var_valid)

        dat_res[np.isin(t, t_valid), i] = rate_se_valid

    da_res = da.copy().rename('tangent_rate_se')
    da_res.data = dat_res.reshape(da.shape)
    return da_res.assign_attrs(da.attrs)


def pred_int_lsq_1D(da_obs, decyr_targets, *, tdim='time', deg=2, alpha=0.05, min_valid_pct=50):
    """
    Compute prediction intervals at target times for a polyfit model.

    PI(decyr*) = yhat(decyr*) ± tcrit * sqrt( sigma2 + v^T C_beta v )

    Args
    ----
    da_obs : xr.DataArray
        Observations to fit (with time dimension `tdim`).
    decyr_targets : array-like of datetimes or decimal years
    tdim : str
    deg : int, polynomial degree (1 or 2)
    alpha : float, significance level (0.05 -> 95% PI)
    min_valid_pct : float

    Returns
    -------
    xr.Dataset with variables: fit, unc, unc_low, unc_high, and coordinate 'decyr'
    """
    da_coeffs, da_cov, da_fit = fit_lsq(da_obs, tdim, min_valid_pct=min_valid_pct, deg=deg)

    try:
        decyr_targets = pd.to_datetime(decyr_targets)
        decyr = xr.DataArray(date2dec(decyr_targets), dims=('decyr',))
    except:
        decyr = xr.DataArray(decyr_targets, dims=('decyr',))

    mu = float(da_coeffs.attrs['center_time'])
    t = decyr - mu
    dt0 = dec2date(decyr.to_numpy())

    comps = [xr.ones_like(t), t]
    if deg == 2:
        comps.append(t**2)
    v = xr.concat(comps, dim='degree').assign_coords(degree=np.arange(deg+1))
    v = v.sortby('degree', ascending=False)

    C = da_cov.rename(cov_i='degree_i', cov_j='degree_j')

    Cv = np.dot(C, v)
    h = (v * Cv).sum('degree')

    yhat = xr.polyval(t, da_coeffs)

    resid = da_obs - da_fit
    rss = (resid**2).sum(tdim, skipna=True)
    n = da_coeffs.attrs['n']
    p = deg + 1
    df = max(1, n - p)
    sigma2 = rss / df

    tcrit = ss.t.ppf(1 - alpha/2, df)
    se_pred = np.sqrt(h + sigma2)
    pi_half = tcrit * se_pred

    dct_res = dict(
        fit=yhat,
        unc=pi_half,
        unc_low=yhat - pi_half,
        unc_high=yhat + pi_half,
        decyr=decyr
    )
    return xr.Dataset(dct_res, coords={'time': dt0})


# --- data loading ---

URL_SLE = 'https://d3qt3aobtsas2h.cloudfront.net/edge/ws/search/sealevelgovglobal?mrg_id=8420&format=csv'
PATH_SLE = Path(__file__).parent.parent.parent / 'data' / 'sealevel_global_explorer_data_mrg_id_8420.xlsx'


def load_explorer(sheet_name, local=True):
    """Load a sheet of the Sea Level Explorer data (earth.gov) for Trinidad and Tobago.

    By default this reads the copy saved in data/ (used for the paper); local=False downloads.
    """
    return pd.read_excel(PATH_SLE if local else URL_SLE, sheet_name=sheet_name)


def load_ssp(scenarios='126 245 585'.split(), units='mm', local=True):
    scale = DCT_SCALE_LEN[units]
    df_proj_total0 = load_explorer('Future-Total', local)
    df_proj_total = df_proj_total0[df_proj_total0['confidence'] == 'medium'].copy()
    scenarios = [f'ssp{scen}' for scen in scenarios]
    data_cols = df_proj_total.filter(like='2').columns
    df_proj_total.loc[:, data_cols] *= (scale/1000)
    return df_proj_total[df_proj_total['scenario'].isin(scenarios)]


def load_obse(units='mm', local=True):
    """Load the observation extrapolation from earth.gov."""
    scale = DCT_SCALE_LEN[units]
    df_proj_extrap0 = load_explorer('Observations-Extrapolation', local).set_index('Year')
    df_proj_extrap0.index = pd.to_datetime(df_proj_extrap0.index, format='%Y')
    df_proj_extrap = df_proj_extrap0.dropna()

    df_proj_extrap_dat = (df_proj_extrap.T.loc[df_proj_extrap.T.index.astype(str).str.startswith('Obs')]).T
    df_proj_extrap_dat.columns = [17, 50, 83]

    ser_extrap = df_proj_extrap0['Observation Extrapolation 50th'].rename('sl')

    lst_sers = []
    lst_accels = []
    for p in '17th 83rd 50th'.split():
        ser_extrapi = df_proj_extrap0[f'Observation Extrapolation {p}'].dropna()
        coeffs_obse = fit_lsq(ser_extrapi.rename_axis('time').to_xarray(), deg=2)[0]
        accel_obse = 2*coeffs_obse.sel(degree=2)

        poly = np.poly1d(coeffs_obse)
        iyears = pd.date_range(df_proj_extrap0.index.min(), '21000101', freq='MS')
        ct = coeffs_obse.attrs['center_time']

        ser_new = pd.Series(poly(date2dec(iyears)-ct), index=iyears, name=p)
        lst_sers.append(ser_new)
        lst_accels.append(accel_obse.item())

    df_obse = pd.DataFrame(lst_sers).T * (scale / 1000)
    accel_obse_low, accel_obse_high, accel_obse = np.array(lst_accels) * (scale/1000)
    accel_obse_ci = 0.5 * (accel_obse_high - accel_obse_low)

    st, en = ser_extrap.index.min().year, ser_extrap.index.max().year
    print(f'Acceleration of observation extrapolation ({st} to {en})={accel_obse:.3f}+/-{accel_obse_ci:.3f} {units}/yr2')
    return df_obse, (accel_obse, accel_obse_ci)


# --- mapping utilities ---

def _adjust_llbounds(WESN, factor, SNWE=False):
    """Expand or contract lat/lon bounds by factor degrees."""
    WESN = list(WESN[2:] + WESN[:2]) if SNWE else list(WESN)
    if not factor:
        return WESN
    if factor == -1:
        return [-179.99, 179.99, -89.99, 89.99]
    factor = [factor] * 2 if isinstance(factor, (int, float)) else list(factor)
    wA, sA = factor[:2]
    eA, nA = (factor[2], factor[3]) if len(factor) == 4 else (wA, sA)
    WESN = [WESN[0]-wA, WESN[1]+eA, WESN[2]-sA, WESN[3]+nA]
    WESN[0] = max(WESN[0], -179.99); WESN[1] = min(WESN[1],  179.99)
    WESN[2] = max(WESN[2],  -89.99); WESN[3] = min(WESN[3],   79.99)
    return WESN


def fmt_gridlines(gl, bottom=False, top=False, left=True, right=False, size=10):
    """Configure cartopy gridline label visibility and style."""
    gl.top_labels    = top
    gl.bottom_labels = bottom
    gl.left_labels   = left
    gl.right_labels  = right
    gl.xlines = False
    gl.ylines = False
    gl.xlabel_style = {'color': 'black', 'size': size}
    gl.ylabel_style = {'color': 'black', 'size': size}
    return gl


def plot_dfll(df, namecol=None, zoom=5, axes=None, adj_fact=(0.5, 0.5),
              cbar=False, dct_name={}, draw_grid=True, **plot_kws):
    """Plot lat/lon points on a satellite basemap. DataFrame must have lat/lon columns."""
    if 'GeoDataFrame' in type(df).__name__:
        lats, lons = df.geometry.y.tolist(), df.geometry.x.tolist()
    else:
        if isinstance(df, pd.Series):
            df = df.to_frame().T
        lat_col = next(c for c in df.columns if c.lower() in ('lat', 'latitude'))
        lon_col = next(c for c in df.columns if c.lower() in ('lon', 'longitude'))
        lats, lons = df[lat_col].values, df[lon_col].values

    WESN = _adjust_llbounds([np.nanmin(lons), np.nanmax(lons), np.nanmin(lats), np.nanmax(lats)], adj_fact)
    url = ('https://server.arcgisonline.com/arcgis/rest/services/Canvas/'
           'World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}.jpg'
           if plot_kws.pop('use_dark', False)
           else 'https://www.google.cn/maps/vt?lyrs=s@189&gl=cn&x={x}&y={y}&z={z}')
    basemap = cimgt.GoogleTiles(url=url)

    if axes is None:
        fig, axes = plt.subplots(figsize=(12, 9), subplot_kw={'projection': basemap.crs})
        axes.set_extent(WESN, crs=ccrs.PlateCarree())
    else:
        fig = axes.get_figure()

    try:
        axes.add_image(basemap, zoom)
    except Exception:
        print('Could not load basemap (offline?)')

    sty = dict(marker='.', s=10, c='black', cmap='coolwarm', zorder=10, vmin=None, vmax=None)
    sty.update(**plot_kws)
    if 'alpha' in df.columns:
        sty['alpha'] = df['alpha']
        df = df.sort_values('alpha', ascending=False)
    if isinstance(sty.get('c'), str):
        sty['cmap'] = None
    sty = {k: v for k, v in sty.items() if v is not None}

    s = axes.scatter(lons, lats, transform=ccrs.PlateCarree(), **sty)
    if cbar:
        try:
            cartopy_cbar(s, pad=0.15)
        except Exception:
            pass

    sty_name = dict(facecolor='sandybrown', alpha=0.3, boxstyle='round')
    sty_name.update(dct_name)
    try:
        names = df[namecol].astype(str).values
        for i, name in enumerate(names):
            geo_t = ccrs.PlateCarree()._as_mpl_transform(axes)
            text_t = mpl.transforms.offset_copy(geo_t, units='dots', y=5+i)
            axes.text(lons[i], lats[i], name.strip(), transform=text_t,
                      verticalalignment='center', horizontalalignment='right',
                      zorder=20, bbox=sty_name)
    except Exception as e:
        if namecol is not None:
            print('Could not apply names:', e)

    if 'lcc' not in axes.projection.to_string() and draw_grid:
        fmt_gridlines(axes.gridlines(draw_labels=True), bottom=True)

    return fig, axes
