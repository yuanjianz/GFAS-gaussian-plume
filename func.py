import numpy as np
import xarray as xr
import xesmf as xe
from numba import guvectorize, float32
import scipy.special as sc
import numba_scipy
from datetime import datetime


@guvectorize([(float32, float32[:], float32[:], float32[:])], '(),(n),(n)->(n)')
def calc_ple(ps, ap, bp, ple):
    for i in range(ap.shape[0]):
        ple[i] = ap[i] + bp[i] * ps


def get_daily_ple(ds, Ap, Bp):
    ple = xr.apply_ufunc(
        calc_ple,
        ds.PS.mean(dim='time').compute(),
        Ap,
        Bp,
        input_core_dims=[[], ["lev"], ["lev"]],
        output_core_dims=[["lev"]],
    ).compute()
    ple['lev'] = np.arange(1, 74)
    return ple.transpose('lev', 'lat', 'lon')


def calc_tv(t, sphu):
    AIRMW = 28.9644  # Molecular weight of dry air [g/mol]
    H2OMW = 18.016   # Molecular weight of water vapor [g/mol]
    AVGW = AIRMW * sphu / (H2OMW * (1.0 - sphu))  # Water vapor mixing ratio [kg/kg dry air]
    xh2o = AVGW / (1.0 + AVGW)                    # Mole fraction of water vapor
    return t / (1.0 - xh2o * (1.0 - H2OMW / AIRMW))


def get_daily_tv(ds):
    return xr.apply_ufunc(
        calc_tv, ds.T.mean(dim='time'), ds.QV.mean(dim='time'), dask='allowed'
    ).compute()


def get_bxheight(tv, ple):
    """Compute layer thickness (box height) in meters using the hypsometric equation.

    Args:
        tv  (xr.DataArray): Virtual temperature [K], daily mean.
        ple (xr.DataArray): Pressure at layer edges (interfaces) [Pa], on 73-level hybrid sigma grid.

    Returns:
        xr.DataArray: Thickness of each of the 72 model layers [m].
    """
    Rdg0 = 287.0 / 9.80665  # R_dry / g0 [m/K]; R_dry = 287 J/kg/K, g0 = 9.80665 m/s²
    pedge_top = ple.sel(lev=slice(2, 73))
    pedge_top['lev'] = np.arange(1, 73)
    return Rdg0 * tv * np.log(ple.sel(lev=slice(1, 72)) / pedge_top)


def get_gaussian_parameters(gfas, needle_leaf):
    """Derive Gaussian injection parameters from GFAS data.

    For grid cells where the evergreen needleleaf fraction exceeds 10% (needle_leaf == 1),
    mami is doubled to represent deeper smoke injection in dense-canopy fires.

    three_sigma is defined as min(apt - mami, mami) and represents the 3-sigma half-width
    of the Gaussian distribution [m]. Values <= 0 (e.g., when apt < mami due to missing
    data) are clamped to 0, which causes calc_smoke_fraction to place all emission at mami.

    Args:
        gfas        (xr.Dataset):   GFAS daily dataset; must contain 'mami' [m] and 'apt' [m].
        needle_leaf (xr.DataArray): Binary mask (1 = evergreen needleleaf >= 10%) on 0.1x0.1 grid.

    Returns:
        mami        (xr.DataArray): Effective mean altitude of maximum injection [m].
        three_sigma (xr.DataArray): 3-sigma half-width of the Gaussian plume [m].
    """
    mami = xr.where(needle_leaf.values == 0, gfas.mami, 2 * gfas.mami)  # double mami for evergreen needle leaf
    three_sigma = np.minimum(gfas.apt - gfas.mami, mami)  # preserve original three_sigma
    three_sigma = three_sigma.where(three_sigma > 0, np.float32(0.0))  # in case of apt < mami or nan
    return mami, three_sigma


@guvectorize([(float32[:], float32, float32, float32[:])], '(n),(),()->(n)')
def calc_smoke_fraction(BxTopHeight, mami, three_sigma, fraction):
    # Distribute fire emissions vertically across model levels using a Gaussian CDF.
    #
    # The smoke plume is modeled as a normal distribution N(mami, sigma) where
    # sigma = three_sigma / 3. The fraction assigned to level i is the integral of that
    # Gaussian between the level's bottom and top altitudes, computed via the error function.
    #
    # Special cases:
    #   - mami is NaN      -> all emission placed at the surface (level 0).
    #   - three_sigma == 0 -> all emission placed in the first level whose top exceeds mami.
    #   - last level       -> absorbs any remaining fraction to ensure the total sums to 1.
    #
    # Args:
    #   BxTopHeight (float32[n]): Cumulative altitude of model level tops above ground [m].
    #   mami        (float32):    Mean altitude of maximum injection [m].
    #   three_sigma (float32):    3-sigma half-width of the plume [m]; sigma = three_sigma / 3.
    #   fraction    (float32[n]): Output — fraction of total emission per level (sums to 1).
    fraction[:] = np.float32(0.0)
    if np.isnan(mami):
        fraction[0] = np.float32(1.0)  # assume all at surface
        return
    apb, actual_apt = (mami - three_sigma), (mami + three_sigma)
    fraction_under = np.float32(0.0)  # cumulative fraction already assigned to lower levels
    for i in range(BxTopHeight.shape[0]):
        bxheight_top = BxTopHeight[i]
        if bxheight_top < apb:
            continue
        else:
            if three_sigma == np.float32(0.0):
                fraction[i] = np.float32(1.0)
                return
            if bxheight_top >= actual_apt:
                fraction[i] = np.float32(1.0) - np.sum(fraction)
                return
            fraction[i] = (
                np.float32(0.5)
                * (
                    np.float32(1.0)
                    + sc.erf(
                        (bxheight_top - mami)
                        / (three_sigma / 3 * np.sqrt(np.float32(2.0)))
                    )
                )
                - fraction_under
            )
            fraction_under += fraction[i]


def get_smoke_fraction(bxtopheight, mami, three_sigma):
    return xr.apply_ufunc(
        calc_smoke_fraction,
        bxtopheight,
        mami,
        three_sigma,
        input_core_dims=[['lev'], [], []],
        output_core_dims=[['lev']],
    )


@guvectorize([(float32, float32[:], float32[:])], '(),(n)->(n)')
def calc_smoke(emis, smoke_fraction, flux):
    for i in range(smoke_fraction.shape[0]):
        flux[i] = smoke_fraction[i] * emis


def get_smoke(emis, smoke_fraction):
    return xr.apply_ufunc(
        calc_smoke,
        emis,
        smoke_fraction,
        input_core_dims=[[], ["lev"]],
        output_core_dims=[["lev"]],
    )


def format_smoke_for_output(smoke, emis, gfas, vert_frac):
    for varname in list(emis.data_vars):
        smoke[varname].attrs = emis[varname].attrs
    for varname in list(gfas.data_vars):
        if varname not in list(emis.data_vars):
            smoke[varname] = gfas[varname]
    smoke = smoke.expand_dims('time').transpose('time', 'lev', 'lat', 'lon')
    smoke = smoke[list(gfas.data_vars)]  # order smoke as the same sequence as gfas
    smoke['vert_frac'] = vert_frac
    smoke = format_for_COARDS(smoke)
    smoke.attrs['title'] = (
        'CAMS GFAS Inventory with gaussian vertical distribution 1-36 model levels - {}'.format(
            np.datetime_as_string(smoke.time[0], unit='D')
        )
    )
    smoke.attrs['comment'] = 'The mami and apt are doubled for regions where MODIS evergreen needle leaf fraction >= 10% only when deriving vertical profile. The mami and apt variables in this file keep the original records of CAMS GFAS. To save space, only emissions needed for current version of GEOS-Chem (v14.6.0) are distributed vertically.'
    smoke.attrs['conventions'] = 'COARDS'
    now = datetime.now().strftime("%Y-%m-%d at %H:%M:%S")
    smoke.attrs['history'] = f"Created by ACAG, Washington University in St. Louis on {now}"
    smoke.attrs['credits'] = 'Original GFAS files retrieved from WACL, University of York, Guassian vertical distribution designed by Inderjeet Singh; Codes developed by Yuanjian Zhang'
    return smoke


def write_compress(smoke, path, compmethod, complevel):
    def chunk_pattern(ds, dim_name):
        if dim_name in ['time', 'lev']:
            return 1
        else:
            return ds[dim_name].size

    encoding = {
        varname: {
            'compression': compmethod,
            'complevel': complevel,
            'chunksizes': tuple(
                chunk_pattern(smoke, dim) for dim in smoke[varname].dims
            ),
        }
        for varname in list(smoke.data_vars)
    }
    smoke.to_netcdf(path, encoding=encoding, unlimited_dims='time')


def format_for_COARDS(ds):
    ds.lon.attrs = {'units': 'degrees_east', 'axis': 'X', 'long_name': 'longitude'}
    ds.lat.attrs = {'units': 'degrees_north', 'axis': 'Y', 'long_name': 'latitude'}
    if 'lev' in ds.dims:
        ds.lev.attrs = {
            'units': 'level',
            'axis': 'Z',
            'long_name': 'level',
            'positive': 'up',
        }
    ds.time.attrs = {'axis': 'T', 'long_name': 'time'}
    return ds


def read_hybrid_sigma(path):
    return xr.DataArray(
        data=np.loadtxt(path, dtype=np.float32),
        coords={'lev': np.arange(1, 74)},
        dims=('lev'),
    )


def gfas_create_regridder(ds_in_path, ds_out_path, weights=None):
    ds_in = xr.open_dataset(ds_in_path)
    ds_out = xr.open_dataset(ds_out_path)
    ds_out = format_gfas(ds_out)
    regridder = xe.Regridder(
        ds_in,
        ds_out,
        "conservative",
        weights=weights,
    )
    ds_in.close()
    ds_out.close()
    return regridder


def format_gfas(gfas):
    gfas['lon'] = (gfas['lon'].values + 180) % 360 - 180
    gfas = gfas.sortby('lon')
    return format_for_COARDS(gfas)
