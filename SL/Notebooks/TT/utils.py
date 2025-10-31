from SL import *
import scipy.stats as ss
from scipy.optimize import curve_fit

from mpl_toolkits.axes_grid1 import make_axes_locatable
import cartopy


# def calc_fit_unc(
#     da,
#     tdim='time',
#     alpha=0.05,
#     degree=2,
#     min_valid=4,
#     use_t=False,
#     prediction=False,
#     t_pred=None
# ):
#     """
#     Fit a polynomial (default quadratic) to a sea-level time series and compute
#     confidence or prediction intervals.

#     Parameters
#     ----------
#     da : xarray.DataArray
#         Time series of sea level (1D along `tdim`).
#     tdim : str, default 'time'
#         Name of the time dimension in `da`.
#     alpha : float, default 0.05
#         Two-sided significance level (e.g., 0.05 → 95% interval).
#         For 66% (≈17th–83rd percentiles), set `alpha=0.34`.
#     degree : int, default 2
#         Polynomial degree to fit (2 = quadratic).
#     min_valid : int, default 4
#         Minimum number of non-missing observations required to fit.
#     use_t : bool, default False
#         If True, use Student-t critical values with appropriate degrees of freedom.
#         Otherwise, use normal approximation.
#     prediction : bool, default False
#         If True, compute **prediction intervals** (mean fit variance + residual variance).
#         If False, compute **confidence intervals** (uncertainty in the mean fit).
#     t_pred : array-like of datetime64, optional
#         Times at which to evaluate the fitted curve and intervals.
#         If None, results are returned at the observed times.

#     Returns
#     -------
#     fit : pandas.Series
#         Fitted polynomial values at `t_pred` (or observed times).
#     lower : pandas.Series
#         Lower bound of the confidence/prediction interval.
#     upper : pandas.Series
#         Upper bound of the confidence/prediction interval.
#     se : pandas.Series
#         Standard error of the mean fit (not including residual variance if `prediction=True`).

#     Notes
#     -----
#     - Uses `xarray.polyfit(..., cov=True)` to obtain polynomial coefficients and
#       their covariance matrix.
#     - Interval bounds are computed by error propagation:
#       var(ŷ) = x^T Cov β x.
#     - For prediction intervals, residual variance is added.
#     - To project into the future (e.g. yearly to 2050), pass a `t_pred` array
#       spanning those datetimes.
#     """

#     # observed time -> decimal years, centered
#     dt_obs = pd.to_datetime(da[tdim].to_numpy())
#     t_obs = bbTS.date2dec(dt_obs)
#     mu = t_obs.mean()
#     t_obs = t_obs - mu

#     # mask sparse series
#     valid = da.notnull().sum(tdim)
#     dam = da.where(valid >= min_valid)

#     # polyfit with covariance
#     ds = dam.assign_coords({tdim: t_obs}).polyfit(tdim, degree, cov=True)

#     coeff = ds['polyfit_coefficients'].to_numpy()
#     cov   = ds['polyfit_covariance'].to_numpy()
#     deg   = coeff.shape[0] - 1

#     # ensure ascending order [0..deg]
#     deg_coord = ds['polyfit_coefficients'].coords['degree'].to_numpy()
#     if np.array_equal(deg_coord, np.arange(deg, -1, -1)):
#         coeff = coeff[::-1, ...]
#         cov   = cov[::-1, ::-1, ...]
#     elif not np.array_equal(deg_coord, np.arange(0, deg+1)):
#         raise ValueError(f'unexpected degree coord: {deg_coord}')

#     # times to evaluate
#     if t_pred is None:
#         dt_eval = dt_obs
#         t_eval = t_obs
#     else:
#         dt_eval = pd.to_datetime(t_pred)
#         t_eval = bbTS.date2dec(dt_eval)
#         # center using same mean as observed
#         t_eval = t_eval - mu

#     # design matrix at eval times
#     X_eval = np.vstack([t_eval**p for p in range(deg+1)]).T

#     # fitted curve
#     fit = np.tensordot(X_eval, coeff, axes=(1, 0))

#     # variance of mean fit
#     var_fit = np.einsum('ti,ij...,tj->t...', X_eval, cov, X_eval)
#     se_fit = np.sqrt(var_fit)

#     # critical value
#     n = np.isfinite(da.to_numpy()).sum()
#     dof = max(n - (deg + 1), 1)
#     q = 1 - alpha/2
#     crit = float(st.t.ppf(q, dof)) if use_t else float(st.norm.ppf(q))

#     # confidence band
#     lower = fit - crit * se_fit
#     upper = fit + crit * se_fit

#     if prediction:
#         # estimate residual variance
#         resid = (da.to_numpy() - np.tensordot(
#             np.vstack([t_obs**p for p in range(deg+1)]).T, coeff, axes=(1, 0)))
#         mask = np.isfinite(resid)
#         sigma2 = np.nanmean(resid[mask]**2)
#         se_pred = np.sqrt(var_fit + sigma2)
#         lower = fit - crit * se_pred
#         upper = fit + crit * se_pred

#     # compute percentile labels from alpha
#     p_lo = int(round(100 * (alpha/2)))
#     p_hi = int(round(100 * (1 - alpha/2)))

#     df = pd.DataFrame(
#         {
#             f'{p_lo}': lower,
#             '50':     fit,
#             f'{p_hi}': upper,
#             'se':     ser_se_fit if 'ser_se_fit' in locals() else se_fit,
#         },
#         index=pd.DatetimeIndex(dt_eval, name=tdim)
#     )

#     # optional: enforce a nice column order
#     cols = [f'{p_lo}', '50', f'{p_hi}', 'se']
#     df = df[cols]
#     return df


# download functions
def dl_fmt_uhslc(tg_id, en='202412312300', freq='MS', rm_ann=True, qH=0.99, units='mm'):
    """ Download tide gauge data from UHSLC then
        remove outliers and resample to monthly
    """
    from urllib.error import HTTPError

    scale = DCT_SCALE_LEN[units]
    tstep = 'hourly' if freq == 'h' else 'daily'
    qual = 'fast' if len(tg_id) == 3 else 'rqds/atlantic'
    url = f'https://uhslc.soest.hawaii.edu/data/csv/{qual}/{tstep}/{tstep[0]}{tg_id}.csv'

    cols = f'Year Month Day Hour {tg_id}'.split()
    cols.remove('Hour') if tstep != 'hourly' else ''
    try:
        df0 = pd.read_csv(url, header=None, names=cols)
    except HTTPError as e:
        print(f'HTTP error occurred: {e.code} - {e.reason} for URL: {url}')
        return

    # format and check TG
    dt = pd.to_datetime(df0[df0.columns[:-1]])
    ser_tg_in = pd.Series(df0[tg_id].to_numpy(), index=dt, name=tg_id)
    ser_tg_in = ser_tg_in.astype(np.float32).where(ser_tg_in>-1e4).dropna()
    # optionally slice to enddate
    try:
        ser_tg_in = ser_tg_in.loc[:en].dropna()
    except:
        pass

    assert (ser_tg_in>0).all(), 'Negative values?'
    print (f'Got TG {tg_id} from {ser_tg_in.index[0].date()} to {ser_tg_in.index[-1].date()}')

    # remove outliers
    if qH:
        q_low, q_high = ser_tg_in.quantile([1-qH, qH])
        ser_tg_in1 = ser_tg_in[(ser_tg_in >= q_low) & (ser_tg_in <= q_high)].dropna()
    else:
        ser_tg_in1 = ser_tg_in

    # remove annual if specified
    if rm_ann:
        ser_tg_in1 = remove_seasonal(ser_tg_in1.index, ser_tg_in1)[0]

    # resample
    ser_tg_in1_mon = ser_tg_in1.resample(freq).mean().dropna()

    return ser_tg_in1_mon * (scale/1000)

# 1D numpy/pandas functions
def date2dec(lst_dates):
    """
    Convert a list (or one) datetimes to decimal years
    DO NOT ALTER TO DO ACCEPT STRINGS; may have unintended consequences
    dates should contain HOURS for correct accuray (can be off by a day otherwise)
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
        # Convert a single date to decimal years
        year_start = date(dt.year,1,1) if isinstance(dt, date) else datetime(dt.year,1,1)
        year_start = datetime(dt.year, 1, 1)
        year_end = year_start.replace(year=dt.year+1)
        sec_in_year  = float((year_end - year_start).total_seconds())
        lst_dt_dec.append(dt.year + ((dt-year_start).total_seconds()/sec_in_year))

    return np.array(lst_dt_dec)


def dec2date(lst_decyr, t0=False):
    """
    Convert an iterable (or single) list of decimal dates to datetimes
    t0 should contain HOURS for correct accuray (can be off by a day otherwise)
    """
    from collections.abc import Iterable
    if not isinstance(lst_decyr, Iterable): lst_decyr = [lst_decyr]
    assert isinstance(lst_decyr[0], float), 'Must provide array of floats!'
    assert lst_decyr[0] > 0 or t0, 'Must give first year if dec start at 0'
    if lst_decyr[0] > 0 and t0: raise bbError('First date is good, t0 should be false')

    if t0:
        try: t0.hour > 0
        except: warnings.warn('Specify hours of ref time to prevent mistakes', bbWarning)
        t0        = date2dec(t0) if not isinstance(t0, (np.float, np.ndarray)) else t0
        lst_decyr = np.array(lst_decyr) + t0

    lst_dates = []

    for decyr in lst_decyr:
        year  = int(decyr)
        begyr = date(year,1,1) if isinstance(decyr, date) else datetime(year,1,1)
        endyr = begyr.replace(year=begyr.year+1)
        rem   = round((decyr-year) * (endyr-begyr).total_seconds()) # MUST round to nearest sec
        lst_dates.append(begyr + timedelta(seconds=rem))
    return np.array(lst_dates)


def remove_seasonal(x, y):
    """
    Remove the annual (1 cycle/year) harmonic component from y(t),
    preserving trend and other variability.

    Parameters:
    - x: array-like, time in decimal years
    - y: array-like, values corresponding to x

    Returns:
    - y_deseasoned: array-like, y with annual cycle removed
    - y_fit: array-like, the fitted annual component
    """
    x = date2dec(x)

    fit_model = lambda t, A0, B, C1, phi1, C2, phi2: (
        A0 + B*t + C1*np.cos(2*np.pi*t + phi1) + C2*np.cos(4*np.pi*t + phi2)
    )

    popt, _ = curve_fit(fit_model, x, y)
    y_fit = fit_model(x, *popt)

    # Keep bias and trend: remove just the harmonic components
    bias_trend = popt[0] + popt[1]*x
    seasonal_component = y_fit - bias_trend
    y_deseasoned = y - seasonal_component

    return y_deseasoned, seasonal_component


# def fit_ts(x, y):
#     """ Fit a trend to a timeseries """
#     x = date2dec(x)
#     coeffs, cov = np.polyfit(x, y, 1, cov=True)
#     se = np.sqrt(np.diag(cov))[0]
#     fit = np.polyval(coeffs, x)
#     return coeffs, fit, se

# # N-D xarray functions
# def fit_xr_old(da, st=None, en=None, degree=1, ret_sem=False, ret_coeffs=False, min_valid=4):
#     """ Linear fit to xarray dataset including standard error of rate

#     This can handle nans since it uses xarray
#     """
#     da = da.sel(time=slice(st, en))
#     dt = pd.to_datetime(da.time)
#     decyr = bbTS.date2dec(dt)

#     # Mask where fewer than 4 valid values
#     tdim = 'time'
#     da_valid = da.notnull().sum(tdim)
#     da_masked = da.where(da_valid >= min_valid)
#     n_masked = (da_valid < min_valid).sum().item()
#     if n_masked > 0:
#         log.warning(f'Masked {n_masked} grid cells with < {min_valid} data points in timeseries.')

#     # Add cov=True to polyfit
#     da_coeffs = da_masked.assign_coords({tdim:decyr}).polyfit(tdim, degree, cov=True)

#     # Extract fit values
#     da_fit = xr.polyval(da_masked.assign_coords({tdim:decyr})[tdim],
#                        da_coeffs['polyfit_coefficients']).assign_coords({tdim:da_masked[tdim]})

#     # Extract rates (slope coefficients)
#     da_rates = da_coeffs.sel(degree=degree)['polyfit_coefficients']

#     # Extract covariance matrix
#     da_cov = da_coeffs['polyfit_covariance'].isel(cov_i=0, cov_j=0)

#     # Set attributes
#     attrs = {**da.attrs, 'st': dt[0], 'en': dt[-1]}
#     if 'units' in attrs.keys():
#         scale = 'yr²' if degree == 2 else 'yr'
#         attrs['units'] = f"{attrs['units']}/{scale}"

#     # Get rid of tiny values in rates
#     da_rates = da_rates.where(np.abs(da_rates)>1e-8).assign_attrs(attrs)
#     da_fit = da_fit.assign_attrs(attrs)
#     da_cov = da_cov.assign_attrs(attrs)
#     da_sem = da_rates.copy()
#     da_sem.data = np.sqrt(da_cov.data)

#     # return based on input args
#     ret = [da_rates, da_fit]
#     if ret_sem:
#         ret.append(da_sem)
#     if ret_coeffs:
#         ret.append(da_coeffs['polyfit_coefficients'])

#     return ret

# # N-D xarray functions
# def fit_xr(da, st=None, en=None, degree=1, ret_sem=False, ci=None, ret_coeffs=False, min_valid=4):
    """
    Fit a polynomial (degree 1=linear slope, degree 2=quadratic) along 'time' with xarray.polyfit,
    returning the selected coefficient ('rates'), the fitted series, and optionally:
      - SEM of the *physical* quantity (slope for deg=1; acceleration = 2a for deg=2)
      - a confidence interval for that physical quantity at level `ci` (e.g., 0.66 -> 17/83)

    Notes
    -----
    - Time is converted to decimal years and **centered at its mean** for numerical stability.
      Centering does not change the slope or quadratic coefficient, but it improves their SEs.
    - The returned `rates` is the raw polynomial coefficient for `degree`:
        * deg=1 -> slope (units/yr)
        * deg=2 -> a (quadratic term, units/yr^2)
      The returned SEM (if requested) is for the **physical quantity**:
        * deg=1 -> SEM(slope)
        * deg=2 -> SEM(2a)  (acceleration)
    - If `ci` is provided (0<ci<1), a Dataset with 'lo'/'hi' bounds is appended for the same quantity.
    """
    # select time window
    da = da.sel(time=slice(st, en))

    # time -> decimal years, then center (improves covariance conditioning)
    tdim = 'time'
    dt = pd.to_datetime(da[tdim])
    decyr = bbTS.date2dec(dt)
    # decyr_c = decyr - np.nanmean(decyr)
    decyr_c = decyr

    # mask sparse series
    da_valid = da.notnull().sum(tdim)
    da_masked = da.where(da_valid >= min_valid)
    n_masked = (da_valid < min_valid).sum().item()
    if n_masked > 0:
        log.warning(f'Masked {n_masked} grid cells with < {min_valid} data points in timeseries.')

    # fit with covariance
    da_coeffs = da_masked.assign_coords({tdim: decyr_c}).polyfit(tdim, degree, cov=True)

    # fitted values back on original time axis
    da_fit = xr.polyval(
        da_masked.assign_coords({tdim: decyr_c})[tdim],
        da_coeffs['polyfit_coefficients']
    ).assign_coords({tdim: da_masked[tdim]})

    # coefficient of interest (deg=1 -> slope; deg=2 -> a)
    da_rates = da_coeffs['polyfit_coefficients'].sel(degree=degree)

    # ----- covariance element for that coefficient (robust to dim names) -----
    cov_all = da_coeffs['polyfit_covariance']

    if {'cov_i', 'cov_j'}.issubset(set(cov_all.dims)):
        da_var_coeff = cov_all.sel(cov_i=degree, cov_j=degree)
    else:
        d0, d1 = cov_all.dims[:2]
        da_var_coeff = cov_all.sel({d0: degree, d1: degree})

    # attributes / units
    attrs = {**da.attrs, 'st': dt[0], 'en': dt[-1]}
    if 'units' in attrs:
        scale_u = 'yr²' if degree == 2 else 'yr'
        attrs['units'] = f"{attrs['units']}/{scale_u}"

    # clean tiny rates, attach attrs
    da_rates = da_rates.where(np.abs(da_rates) > 1e-8).assign_attrs(attrs)
    da_fit = da_fit.assign_attrs(attrs)
    da_cov = da_var_coeff.assign_attrs(attrs)

    # ---- SEM for the *physical* quantity ----
    # SEM of coefficient (sqrt of variance element)
    da_sem_coeff = xr.apply_ufunc(np.sqrt, da_var_coeff)

    # scale to physical quantity: slope (x1) or acceleration (2*a)
    scale_phys = 2.0 if degree == 2 else 1.0
    da_sem_phys = (da_sem_coeff * scale_phys).assign_attrs(
        {**attrs, 'sem_of': 'slope (dY/dt)' if degree == 1 else 'acceleration (2*a = d^2Y/dt^2)'}
    )

    # package core returns
    ret = [da_rates, da_fit]

    if ret_sem:
        ret.append(da_sem_phys)

    if ci is not None:
        # confidence interval for the same physical quantity, normal approx
        if not (0 < ci < 1):
            raise ValueError("`ci` must be in (0,1), e.g., 0.66 for 17/83 or 0.95 for 95%.")
        from scipy.stats import norm
        q = 0.5 + ci / 2.0
        crit = float(norm.ppf(q))  # ≈0.954 for 0.66; ≈1.96 for 0.95

        # physical value (slope or 2*a)
        da_value_phys = da_rates * scale_phys
        ci_lo = (da_value_phys - crit * da_sem_phys).assign_attrs(attrs)
        ci_hi = (da_value_phys + crit * da_sem_phys).assign_attrs(attrs)
        conf_int = xr.Dataset({'lo': ci_lo, 'hi': ci_hi})
        conf_int.attrs.update({'ci_level': ci, 'quantity': 'slope' if degree == 1 else 'acceleration (2a)'})
        ret.append(conf_int)

    if ret_coeffs:
        ret.append(da_coeffs['polyfit_coefficients'])

    return ret


def rm_ann_xr(da, st=None, en=None, min_valid_pct=50,):
    """"
    Just remove an annual cycle using linear fit, returning deseasoned data.
    Includes bias; checked by removing ann then fitting trend, good.
    """
    tdim = 'time'
    da = da.sel({tdim: slice(st, en)})
    dt = pd.to_datetime(da[tdim])
    decyr = date2dec(dt)  # Assuming bbTS is your module
    mu = decyr.mean()
    t = decyr - mu

    # mask sparse series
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

    # Fit per column with loop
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

    coeffs = np.array(coeffs_list)  # Shape: (n_grid, n_features)
    if arr.shape[1] == 1:
        coeffs = coeffs[0]

    # Seasonal components (exclude mean and trend: cols 0, 1)
    seasonal_cols = [0, 2, 3, 4, 5]  # cos/sin for annual and semiannual

    if da.ndim == 1:
        fit_vals = A[:, seasonal_cols] @ coeffs[seasonal_cols].T
    else:
        seasonal_fit = A[:, seasonal_cols] @ coeffs[:, seasonal_cols].T  # Shape: (n_time, n_grid)
        fit_vals = seasonal_fit.reshape(da.shape)

    # Create seasonal DataArray
    da_fit = xr.DataArray(fit_vals, coords=da.coords, dims=da.dims, name='Seasonal')

    # Attributes
    attrs = {**da.attrs, 'st': str(dt[0]), 'en': str(dt[-1]),
            'n': n_times, 'center_time':mu}

    # Deseasoned data
    da_cln = (dam - da_fit).assign_attrs(attrs)

    return da_cln, da_fit.assign_attrs(attrs)


# plotting
def cartopy_cbar(im, xlabel='', orient='vertical', fontsize=13, labelsize=13, **plot_kws):
    # if passing an axes, try to get children; doesnt work yet
    # im     = im.get_children()[0] if 'GeoAxes' in type(im) else im
    im = im.get_children()[0] if isinstance(im, cartopy.mpl.geoaxes.GeoAxesSubplot) else im
    dct_ps = dict(ylabel='', size='5%', pad=0.15, ticks=None, pack_start=False)
    dct_ps.update(**plot_kws)

    # extend0 = get_extend(im.get_array(), im.norm.vmin, im.norm.vmax)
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

    cbar    = plt.colorbar(im, cax=cbar_ax, ticks=dct_ps['ticks'], spacing='uniform', extend=extend)
    cbar.set_label(dct_ps['ylabel'], color=dct_ps.get('color', 'k'), rotation=270, labelpad=dct_ps.get('labelpad', 20), fontsize=fontsize)
    cbar_ax.set_yscale('linear')

    return cbar

