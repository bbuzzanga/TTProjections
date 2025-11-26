from  BZ import *
from BZ.bbPlot import *
from SL import *
import utils as ut
import scipy.stats as ss
import statsmodels.api as sm


def fit_lsq(da, tdim='time', min_valid_pct=50, deg=1):
    """
    Fit linear/quadratic polynomial using xarray and calculate uncertainty
    """
    # Convert time to numeric
    decyr = ut.date2dec(da[tdim])
    mu = decyr.mean()
    decyr = decyr - mu

    # mask sparse series
    min_valid = int(len(da[tdim]) * min_valid_pct / 100)
    valid = da.notnull().sum(tdim)
    dam = da.where(valid >= min_valid).copy()
    n_invalid = dam.isnull().all(tdim).sum().item()
    n_times = len(dam[tdim].dropna(tdim))
    if n_invalid > 0:
        log.warning(f'Masking {n_invalid} grid cells with < {min_valid_pct}% data points in timeseries.')

    # polyfit with covariance
    ds = dam.assign_coords({tdim: decyr}).polyfit(tdim, deg, cov=True)

    da_coeffs = ds['polyfit_coefficients']
    assert deg == da_coeffs.isel(degree=0).degree, \
        'Coefficients are in an unexpected order; cant get cov'
    da_cov  = ds['polyfit_covariance']

    da_fit = xr.polyval(dam.assign_coords({tdim:decyr})[tdim],
                        da_coeffs).assign_coords({tdim:dam[tdim]})

    attrs = da.attrs.copy()
    attrs['units'] = f"{attrs.get('units', '')}/yr"
    return da_coeffs.assign_attrs({**attrs, 'n': n_times, 'center_time':mu}), da_cov, da_fit


def fit_lsq_quad_rates(da_in, tdim='time', min_valid_pct=50):
    """ Fit a quadratic, but return the tangent rate at each time """
    da_coeffs = fit_lsq(da_in.copy(), tdim, min_valid_pct, deg=2)[0]
    center_time = da_coeffs.attrs['center_time']
    t_centered =  bbTS.date2dec(da_in['time']) - center_time
    da_times = xr.DataArray(t_centered, dims=tdim, coords={tdim: da_in[tdim]})
    da_rates = 2*da_coeffs.sel(degree=2) * da_times + da_coeffs.sel(degree=1)

    return da_rates.rename('rate').assign_attrs(da_coeffs.attrs)


def unc_lsq(da_coeffs, da_cov, deg, alpha=0.05):
    """ Estimate the uncertainty of the 'deg' coefficient
    Estimate the uncertainty (standard error or confidence interval) of the specified polynomial coefficient.
    Args:
        da_coeffs: xarray.DataArray of polynomial coefficients (from polyfit)
        da_cov: xarray.DataArray or np.ndarray, covariance matrix of coefficients
        deg: int, which coefficient (1 for slope, 2 for acceleration)
        alpha: float, significance level for confidence interval (default 0.05)
            - 0.05 for 95% (97.5, 2.5)
            - 0.34 for ~66% (17th, 83rd)
            - None (standard error)
    Returns:
        unc: physically meaningful standard error of the 'deg' coefficient
    """
    assert deg in [1, 2], 'Only 1 or 2  polynomials are supported'
    ## standard errors are sqrt of parameters; make sure we are organized

    da_var_diag = xr.apply_ufunc(
        np.diagonal, da_cov,
        input_core_dims=[['cov_i','cov_j']],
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
    """ Calculate the uncertainty of the parameters accounting for autocorrelation """
    # using this globally but realyl should do for each timeseries
    decyr = ut.date2dec(da[tdim])
    mu = decyr.mean()
    t = decyr - mu
    n_times = len(da[tdim])

    dat = da.to_numpy().reshape(n_times, -1)
    dat_res = np.full_like(dat, np.nan)
    # iterate over each timeseries; works for 1D
    for i in range(dat.shape[1]):
        ser_ts0 = pd.Series(dat[:, i], index=t)      # t is full time vector
        ser_ts  = ser_ts0.dropna()                   # valid points only
        t_valid = ser_ts.index.to_numpy()

        # Center on observed times
        t_mu = t_valid.mean()
        t_center = t_valid - t_mu
        X = np.column_stack((0.5 * t_center**2, t_center, np.ones_like(t_center)))
        model = sm.GLSAR(ser_ts.to_numpy(), X, rho=1)
        res = model.iterative_fit(maxiter=10)  # estimates AR(1) rho iteratively

        # Covariance of parameters (already AR(1)-robust)
        C = res.cov_params()
        var_p2 = C[0, 0]
        var_b  = C[1, 1]
        cov_p2b = C[0, 1]

        var_a  = 4 * var_p2
        cov_ab = 2 * cov_p2b

        # --- Reconstruct rate SE on full time grid ---
        # Compute SE only for the valid indices
        rate_var_valid = (t_center**2)*var_a + var_b + 2*t_center*cov_ab
        rate_se_valid = np.sqrt(rate_var_valid)

        # Fill back into full-length array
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
        Times at which to predict. If datetimes, converted via ut.date2dec.
    tdim : str
        Name of the time dimension in da_obs.
    deg : int
        Polynomial degree (1 or 2).
    alpha : float
        Significance level (0.05 -> 95% PI).
    min_valid_pct : float
        Minimum percentage of valid data points required for the fit.

    Returns
    -------
    xr.Dataset with variables:
        yhat, pi_half, pi_low, pi_high
        and coordinate 'decyr' for target times.
    """

    # --- Fit using your existing helper ---
    da_coeffs, da_cov, da_fit = fit_lsq(da_obs, tdim, min_valid_pct=min_valid_pct, deg=deg)

    # --- Convert targets to decimal years ---
    try:
        decyr_targets = pd.to_datetime(decyr_targets)
        decyr = xr.DataArray(ut.date2dec(decyr_targets), dims=('decyr',))
    # already decyr
    except:
        decyr = xr.DataArray(decyr_targets, dims=('decyr',))

    # --- Centered time: decyr - mu ---
    mu = float(da_coeffs.attrs['center_time'])
    t = decyr - mu
    dt0 = ut.dec2date(decyr.to_numpy())

    # --- Design Matrix v = [1, (decyr-mu), (decyr-mu)^2] ---
    comps = [xr.ones_like(t), t]
    if deg == 2:
        comps.append(t**2)
    v = xr.concat(comps, dim='degree').assign_coords(degree=np.arange(deg+1))
    v = v.sortby('degree', ascending=False) # align with covariance

    # --- Coefficient covariance with matching names ---
    C = da_cov.rename(cov_i='degree_i', cov_j='degree_j')

    # h(decyr*) = v^T C v
    # h is the variance contribution from coefficient uncertainty at each target time
    Cv = np.dot(C, v)       # (degree, decyr, ...)
    h = (v * Cv).sum('degree')               # (decyr, ...)

    # --- Expected prediction at target times ---
    yhat = xr.polyval(t, da_coeffs)

    # --- Residual variance from fit ---
    # This captures the “noise” not explained by the fit;
    # widens prediction intervals beyond just coefficient uncertainty.
    resid = da_obs - da_fit
    rss = (resid**2).sum(tdim, skipna=True)
    n = da_coeffs.attrs['n']
    p = deg + 1
    df = max(1, n - p)
    sigma2 = rss / df

    # --- Prediction interval half-width ---
    tcrit = ss.t.ppf(1 - alpha/2, df)
    # propagate the variance
    se_pred = np.sqrt(h + sigma2)
    pi_half = tcrit * se_pred

    dct_res = dict(
            fit=yhat,
            unc=pi_half,
            unc_low=yhat - pi_half,
            unc_high=yhat + pi_half,
            decyr = decyr
    )
    return xr.Dataset(dct_res, coords={'time': dt0})


### Get the SSP projections
def load_ssp(scenarios='126 245 585'.split(), units='mm'):
    scale = DCT_SCALE_LEN[units]
    df_proj_total0 = pd.read_excel('https://d3qt3aobtsas2h.cloudfront.net/edge/ws/search/sealevelgovglobal?mrg_id=8420&format=csv', sheet_name='Future-Total')
    df_proj_total = df_proj_total0[df_proj_total0['confidence'] == 'medium'].copy()
    # scenarios = [scen for scen in df_proj_total['scenario'].unique() if scen.startswith('ssp')]
    # scenarios = 'ssp126 ssp245 ssp370'.split()
    scenarios = [f'ssp{scen}' for scen in scenarios] # just use these three for visualization
    data_cols = df_proj_total.filter(like='2').columns
    # df_proj_total = df_proj_total.copy()
    df_proj_total.loc[:, data_cols] *= (scale/1000)
    return df_proj_total[df_proj_total['scenario'].isin(scenarios)]


def load_obse(units='mm'):
    """ Load the observation extrapolation from earth.gov"""
    scale = DCT_SCALE_LEN[units]
    df_proj_extrap0 = pd.read_excel('https://d3qt3aobtsas2h.cloudfront.net/edge/ws/search/sealevelgovglobal?mrg_id=8420&format=csv',
                                    sheet_name='Observations-Extrapolation').set_index('Year')
    df_proj_extrap0.index = pd.to_datetime(df_proj_extrap0.index, format='%Y')
    df_proj_extrap = df_proj_extrap0.dropna()

    df_proj_extrap_dat = (df_proj_extrap.T.loc[df_proj_extrap.T.index.astype(str).str.startswith('Obs')]).T
    df_proj_extrap_dat.columns = [17, 50, 83]

    # historical observation extrapolation
    ser_extrap = df_proj_extrap0['Observation Extrapolation 50th'].rename('sl')

    ## interpolate the quadratics backward and forward in time to monthly timesteps
    # use the acceleration of each directly ; there is no uncertainty on the parameters since there already polynomials
    lst_sers = []
    lst_accels = []
    for p in '17th 83rd 50th'.split():
        ser_extrapi = df_proj_extrap0[f'Observation Extrapolation {p}'].dropna()
        coeffs_obse  = fit_lsq(ser_extrapi.rename_axis('time').to_xarray(), deg=2)[0]
        accel_obse = 2*coeffs_obse.sel(degree=2)

        poly = np.poly1d(coeffs_obse) # descending order
        # iyears = pd.date_range(df_proj_extrap0.index.min(), df_proj_extrap0.index.max(), freq='MS')
        iyears = pd.date_range(df_proj_extrap0.index.min(), '21000101', freq='MS')
        ct = coeffs_obse.attrs['center_time']

        ser_new = pd.Series(poly(ut.date2dec(iyears)-ct), index=iyears, name=p)
        lst_sers.append(ser_new)
        lst_accels.append(accel_obse.item())

    df_obse = pd.DataFrame(lst_sers).T * (scale / 1000) # native units are mm
    accel_obse_low, accel_obse_high, accel_obse = np.array(lst_accels) * (scale/1000)
    accel_obse_ci = 0.5 * (accel_obse_high - accel_obse_low)

    st, en = ser_extrap.index.min().year, ser_extrap.index.max().year
    print (f'Acceleration of observation extrapolation ({st} to {en})={accel_obse:.3f}+/-{accel_obse_ci:.3f} {units}/yr2')
    return df_obse, (accel_obse, accel_obse_ci)


if __name__ == '__main__':
    # df_proj_total = load_ssp(units='mm')
    df_proj_obse = load_obse()
    breakpoint()

