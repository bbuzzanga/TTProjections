# from  BZ import *
# from BZ.bbPlot import *
# from SL import *
from TTProjections import *
from TTProjections import utils as ut
import re
import scipy.stats as ss
import statsmodels.api as sm
from mpl_toolkits.axes_grid1 import make_axes_locatable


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
    t_centered = ut.date2dec(da_in['time']) - center_time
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


# ---------------------------------------------------------------------------
# Plotting utilities (ported from BZ.bbPlot)
# ---------------------------------------------------------------------------

def savefigs(path, figures=False, overwrite=False, extend='', alpha=0, **plot_kws):
    """Save all open figures to path. If figures=True, saves into path/Figures/."""
    path_figdir = op.join(path, 'Figures') if figures else path
    ext_fmt = plot_kws.get('fmt', mpl.rcParams['savefig.format'])
    os.makedirs(path_figdir, exist_ok=True)
    for fig in map(plt.figure, plt.get_fignums()):
        fig.patch.set_alpha(alpha)
        label = fig.get_label() or 'tmp'
        path_fig = op.join(path_figdir, f'{label}.{ext_fmt}')
        i = 1
        while op.exists(path_fig) and not overwrite:
            base, ext = op.splitext(path_fig)
            if re.search(r'\d+$', base):
                base = base.rsplit('-', 1)[0]
            path_fig = f'{base}-{i}{ext}'
            label = op.splitext(op.basename(path_fig))[0]
            i += 1
        if extend:
            label += str(extend)
        dst = op.join(path_figdir, f'{label.replace(".", "-")}.{ext_fmt}')
        dpi = plot_kws.get('dpi', fig.dpi)
        kws = dict(dpi=dpi, bbox_inches='tight', pad_inches=0.025, transparent=False,
                   edgecolor=fig.get_edgecolor())
        kws.update(plot_kws)
        fig.savefig(dst, **kws)
        log.info('Saved figure: %s', dst)
        if 'SSH_CONNECTION' in os.environ:
            plt.close(fig)


def get_extend(data, vmin, vmax):
    """Return the matplotlib colorbar extend kwarg based on data range."""
    below = np.nanmin(data) < vmin
    above = np.nanmax(data) > vmax
    if below and above:
        return 'both'
    if below:
        return 'min'
    if above:
        return 'max'
    return 'neither'


def imshow_cbar(im, xlabel='', visible=True, **plot_kws):
    """Attach a colorbar to an imshow axes using make_axes_locatable."""
    dct_ps = dict(size='5%', pad=0.15, ticks=None, ylabel='')
    dct_ps.update(**plot_kws)
    extend = dct_ps.get('extend', get_extend(im.get_array(), im.norm.vmin, im.norm.vmax))
    divider = make_axes_locatable(im.axes)
    cbar_ax = divider.append_axes('right', size=dct_ps['size'], pad=dct_ps['pad'])
    if isinstance(xlabel, str):
        cbar_ax.set_xlabel(xlabel)
    else:
        cbar_ax.set_xlabel(xlabel[0], size=xlabel[1], labelpad=15)
    cbar_ax.set_yscale('linear')
    cbar = plt.colorbar(im, cax=cbar_ax, extend=extend)
    cbar.set_label(dct_ps['ylabel'], color=dct_ps.get('color', 'k'), rotation=270,
                   labelpad=dct_ps.get('labelpad', 20), fontsize=13)
    if not visible:
        cbar_ax.set_visible(True)
        cbar.solids.set_visible(False)
        cbar_ax.tick_params(label1On=False, label2On=False)
        cbar_ax.set_facecolor('none')
        for spine in cbar_ax.spines.values():
            spine.set_visible(False)
        cbar.set_label('')
        cbar_ax.set_xlabel('')
    return cbar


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


def global_feat(axes, kind, color='gray', proj=ccrs.PlateCarree(), draw_labels=False, stock_img=False):
    """Add land or ocean feature to cartopy axes and draw coastlines."""
    assert kind in ('ocean', 'land'), f'Invalid feature {kind!r}, choose ocean or land'
    feat = cfeature.OCEAN if kind == 'land' else cfeature.LAND
    axes_arr, single = (np.array(axes), True) if not isinstance(axes, Iterable) else (np.atleast_1d(axes), False)
    for ax in axes_arr.ravel():
        ax.set_global()
        if stock_img:
            ax.stock_img()
        ax.add_feature(feat, zorder=1, color=color, edgecolor='k')
        ax.gridlines(proj, color='k', linestyle='--', linewidth=0.5,
                     draw_labels=draw_labels, alpha=0.25, zorder=10)
        ax.coastlines(color='k', zorder=12, linewidth=0.25)
    return axes_arr.item() if single else axes_arr


def set_zoom(SNWE=None, WESN=None, epsg=4326):
    """Return a sensible tile zoom level for a bounding box."""
    assert SNWE is not None or WESN is not None, 'Pass SNWE or WESN'
    s, n, w, e = SNWE if SNWE is not None else [*WESN[2:], *WESN[:2]]
    gser = gpd.GeoSeries(box(w, s, e, n), crs=epsg).to_crs(4087)
    area_m2 = gser.area.item()
    if area_m2 <= 1e9:
        return 13
    elif area_m2 <= 10e9:
        return 9
    elif area_m2 <= 100e9:
        return 7
    return 5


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
            ut.cartopy_cbar(s, pad=0.15)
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


def hist_stats(ser, ax, **plot_kws):
    """Add mean, std, and n as text to a histogram axes."""
    try:
        avg, std, sem = ser.mean().squeeze(), ser.std().squeeze(), ser.sem().squeeze()
    except Exception:
        avg, std, sem = ser.mean(), ser.std(), ser.sem()
    dct = {'x': 0.01, 'y': 0.97, 'f': 11, 't': ax.transAxes, 'c': 'k'}
    dct.update(**plot_kws)
    ax.text(dct['x'], dct['y'],      f'$\\mu$ = {avg:.2f} $\\pm$ {sem:.2f}', zorder=100,
            transform=dct['t'], fontsize=dct['f'], color=dct['c'])
    ax.text(dct['x'], dct['y']-0.05, f'$\\sigma$ = {std:.2f}', zorder=100,
            transform=dct['t'], fontsize=dct['f'], color=dct['c'])
    ax.text(dct['x'], dct['y']-0.10, f'n = {len(ser.dropna())}', zorder=100,
            transform=dct['t'], fontsize=dct['f'], color=dct['c'])
    return ax


def create_colors(vals, cm, norm=None, vmin=None, vmax=None):
    """Map vals to colors using cm and optional norm/vmin/vmax."""
    vmin = np.nanmin(vals) if vmin is None else vmin
    vmax = np.nanmax(vals) if vmax is None else vmax
    if norm is None:
        norm = mpl.colors.Normalize(vmin, vmax)
    return cm(norm(vals))


def lighten_color(color, amount=0.5):
    """Lighten a matplotlib color string, hex, or RGB tuple."""
    import matplotlib.colors as mc
    import colorsys
    try:
        c = mc.cnames[color]
    except Exception:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])


def rand_jitter(arr, std=0.01):
    """Add random jitter to an array (useful for overlapping scatter points)."""
    return arr + np.random.randn(len(arr)) * (std * np.ptp(arr))


def plot_one2one(axes, **plot_kws):
    """Add a 1:1 dashed reference line to axes."""
    lims = [min(axes.get_xlim()[0], axes.get_ylim()[0]),
            max(axes.get_xlim()[1], axes.get_ylim()[1])]
    dct = dict(c='dimgray', linestyle='--', alpha=1, zorder=0)
    dct.update(**plot_kws)
    axes.plot(lims, lims, **dct)
    axes.set_aspect('equal')
    axes.set_xlim(lims); axes.set_ylim(lims)


def move_hist_legend(ax, new_loc, **kws):
    """Move a seaborn histogram legend to new_loc."""
    old = ax.legend_
    handles = old.legendHandles
    labels  = [t.get_text() for t in old.get_texts()]
    title   = old.get_title().get_text()
    ax.legend(handles, labels, loc=new_loc, title=title, **kws)
    return ax


def label_line(ax, line, label, color='0.5', fs=14, halign='left'):
    """Annotate a Line2D with a rotated label placed along the line."""
    xdata, ydata = line.get_data()
    if halign.startswith('l'):
        xx, halign = xdata[0], 'left'
    elif halign.startswith('r'):
        xx, halign = xdata[-1], 'right'
    else:
        xx, halign = 0.5 * (xdata[0] + xdata[-1]), 'center'
    yy   = np.interp(xx, xdata, ydata)
    ylim = ax.get_ylim()
    text = ax.annotate(label, xy=(xx, yy), xytext=(0, 0), textcoords='offset points',
                       size=fs, color=color, zorder=1,
                       horizontalalignment=halign, verticalalignment='center_baseline')
    sp1 = ax.transData.transform_point((xdata[0],  ydata[0]))
    sp2 = ax.transData.transform_point((xdata[-1], ydata[-1]))
    text.set_rotation_mode('anchor')
    text.set_rotation(np.degrees(np.arctan2(sp2[1]-sp1[1], sp2[0]-sp1[0])))
    ax.set_ylim(ylim)
    return text


def adaptive_xticks(dates, freq1=None):
    """Choose x-tick density based on the time span of dates."""
    if isinstance(dates[0], str):
        dates = [datetime.strptime(d, '%Y%m%d') for d in dates]
    st  = datetime(min(dates).year, 1, 1)
    en  = max(dates) + relativedelta(months=1)
    elap = (en - min(dates)).days
    if len(dates) == 2 or elap <= 365 * 2.5:
        st = min(dates).replace(day=1)
        freq = freq1 or 'MS'
    elif elap <= 365 * 5.5:
        freq = '3MS'
    elif elap <= 365 * 8.5:
        freq = '6MS'
    else:
        freq = 'AS'
    if freq1 is not None:
        freq = freq1
    labels = pd.date_range(st, en, freq=freq)
    while en > labels[-1]:
        labels = labels.union([labels[-1] + labels.freq])
    return [x.toordinal() for x in labels], labels


if __name__ == '__main__':
    # df_proj_total = load_ssp(units='mm')
    df_proj_obse = load_obse()
    breakpoint()

