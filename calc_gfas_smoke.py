import xarray as xr
import sys
import os
import numpy as np
import calendar
from func import *
from dask.distributed import Client, LocalCluster


def split_date_int(date_int):
    year = date_int // 10000
    month = (date_int // 100) % 100
    day = date_int % 100
    return year, month, day


def process_gfas_guassian_daily(
    met: xr.Dataset, gfas: xr.Dataset, needle_leaf: xr.Dataset, regridder, emis_species, Ap, Bp
):
    """Calculate daily gfas guassian distribution
    Args:
        met (xr.DataSet): 0.5x0.625 meteorology I3 field for a day.
        gfas (xr.DataSet): 0.1x0.1 GFAS input file for a day.
        needle_leaf (xr.DataSet): 0.1x0.1 evergreen needle leaf fraction > 10 (1 or 0) for a year.
        regridder (xemsf regridder): 0.5x0.625 to 0.1x0.1 regridder.
        emis_species (str): species used in HEMCO.
        Ap (xr.DataArray): Ap hybrid sigma parameters.
        Bp (xr.DataArray): Bp hybrid sigma parameters.

    Returns:
        smoke (xr.Dataset): 0.1x0.1 3D species distribution (only species used in HEMCO).
    """
    # BXTOPHEIGHT ~10s
    ple = get_daily_ple(met, Ap, Bp)
    tv = get_daily_tv(met)
    bxheight = get_bxheight(tv, ple)
    bxtopheight = bxheight.cumsum(dim='lev').sel(lev=slice(1, 36))  # select 1-36 level
    bxtopheight_01 = regridder(bxtopheight)
    # GFAS ~1s
    gfas_1day = gfas.compute()
    mami, three_sigma = get_guassian_parameters(gfas_1day, needle_leaf)
    smoke_fraction = get_smoke_fraction(bxtopheight_01, mami, three_sigma)
    # SMOKE ~10s
    emis = gfas_1day[emis_species]
    smoke = get_smoke(emis, smoke_fraction)
    smoke = format_smoke_for_output(smoke, emis, gfas_1day, smoke_fraction)
    return smoke


if __name__ == "__main__":
    cluster = LocalCluster(n_workers=16)
    client = Client(cluster)

    if len(sys.argv) < 3:
        print(
            "Usage: python calc_gfas_smoke.py <start_date YYYYMMDD> <end_date YYYYMMDD>"
        )
        sys.exit(1)
    start_date = int(sys.argv[1])
    end_date = int(sys.argv[2])
    start_yyyy, start_mm, start_dd = split_date_int(start_date)
    end_yyyy, end_mm, end_dd = split_date_int(end_date)

    GEOS_DIR = '/ExtData/ExtData/GEOS_0.5x0.625/GEOS_IT'
    # GEOS_DIR = '/Projects/GEOS_IT/processed/0.5x0.625'
    GFAS_DIR = '/ExtData/ExtData/HEMCO/GFAS/v2018-09'
    OUTPUT_DIR = '/Projects/GFAS/GFAS-needleleaf-2x-zlib'

    regridder = gfas_create_regridder(
        f'{GEOS_DIR}/{start_yyyy}/01/GEOSIT.{start_yyyy}0101.I3.05x0625.nc',
        f'{GFAS_DIR}/{start_yyyy}/GFAS_{start_yyyy}01.nc',
        'configs/conservative_361x576_1800x3600.nc',
    )

    Ap = read_hybrid_sigma('configs/Ap.txt')
    Bp = read_hybrid_sigma('configs/Bp.txt')
    needle_leaf = xr.open_dataset('MODISLandType/Evergreen_Needleleaf_over10_2001_2023.nc4')['Evergreen_Needleleaf_over10']
    emis_species = np.loadtxt('configs/emis_list.txt', dtype=str)

    for year in range(start_yyyy, end_yyyy + 1):
        if year >= 2023:
            needle_leaf_year = needle_leaf.sel(time=str(2023)).squeeze()
        else:
            needle_leaf_year = needle_leaf.sel(time=str(year)).squeeze()
        os.makedirs(f'{OUTPUT_DIR}/{year}', exist_ok=True)

        for month in range(1, 13):
            if (year == start_yyyy) & (month < start_mm):
                continue
            if (year == end_yyyy) & (month > end_mm):
                break
            os.makedirs(f'{OUTPUT_DIR}/{year}/{month:02}', exist_ok=True)
            num_days = calendar.monthrange(year, month)[1]
            gfas = xr.open_dataset(
                f'{GFAS_DIR}/{year}/GFAS_{year}{month:02}.nc',
                chunks={'time': 1},
            )
            gfas = format_gfas(gfas)
            for day in range(1, num_days + 1):
                if (year == start_yyyy) & (month == start_mm) & (day < start_dd):
                    continue
                if (year == end_yyyy) & (month == end_mm) & (day > end_dd):
                    break
                print(f'processing {year}{month:02}{day:02}')

                met = xr.open_dataset(
                    f'{GEOS_DIR}/{year}/{month:02}/GEOSIT.{year}{month:02}{day:02}.I3.05x0625.nc',
                    chunks={'time': 1, 'lev': 1},
                )
                # ~ 20s
                smoke = process_gfas_guassian_daily(
                    met, gfas.isel(time=day - 1), needle_leaf_year, regridder, emis_species, Ap, Bp
                ).compute()
                # ~ 1min
                write_compress(
                    smoke,
                    f'{OUTPUT_DIR}/{year}/{month:02}/GFAS-smoke-{year}{month:02}{day:02}.nc',
                    'zlib',
                    5,
                )
                met.close()
            gfas.close()

    client.close()
