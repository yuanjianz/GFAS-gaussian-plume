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
    AIRMW = 28.9644
    H2OMW = 18.016
    AVGW = AIRMW * sphu / (H2OMW * (1.0 - sphu))
    xh2o = AVGW / (1.0 + AVGW)
    return t / (1.0 - xh2o * (1.0 - H2OMW / AIRMW))


def get_daily_tv(ds):
    return xr.apply_ufunc(
        calc_tv, ds.T.mean(dim='time'), ds.QV.mean(dim='time'), dask='allowed'
    ).compute()


def get_bxheight(tv, ple):
    Rdg0 = 287.0 / 9.80665
    pedge_top = ple.sel(lev=slice(2, 73))
    pedge_top['lev'] = np.arange(1, 73)
    return Rdg0 * tv * np.log(ple.sel(lev=slice(1, 72)) / pedge_top)


def get_guassian_parameters(gfas, needle_leaf):
    mami = xr.where(needle_leaf.values == 0, gfas.mami, 2 * gfas.mami) # double mami for evergreen needle leaf
    three_sigma = np.minimum(gfas.apt - gfas.mami, mami) # preserve original three_sigma
    three_sigma = three_sigma.where(three_sigma > 0, np.float32(0.0)) # in case of apt < mami or nan
    return mami, three_sigma


@guvectorize([(float32[:], float32, float32, float32[:])], '(n),(),()->(n)')
def calc_smoke_fraction(BxTopHeight, mami, three_sigma, fraction):
    fraction[:] = np.float32(0.0)
    if np.isnan(mami):
        fraction[0] = np.float32(1.0)  # assume all at surface
        return
    apb, actual_apt = (mami - three_sigma), (mami + three_sigma)
    fraction_under = np.float32(0.0)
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
        'CAMS GFAS Inventory with guassian vertical distribution 1-36 model levels - {}'.format(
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
        varname: {  # **hdf5plugin.Blosc(cname='blosclz', shuffle=1),
            # **hdf5plugin.Zstd(),
            'compression': compmethod,
            'complevel': complevel,
            #'compression': 'zlib', 'complevel': 1, # zlib compression takes two times longer
            #'compression': 'blosc', # blosc seems to not directly working with netcdf-c
            'chunksizes': tuple(
                [chunk_pattern(smoke, dim) for dim in smoke[varname].dims]
            ),
        }
        for varname in list(smoke.data_vars)
    }
    smoke.to_netcdf(
        path, encoding=encoding, unlimited_dims='time'
    )  # , engine='h5netcdf')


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
