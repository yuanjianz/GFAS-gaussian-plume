import xarray as xr
import sys
import os
import numpy as np
from datetime import datetime, date, timedelta
from func import (
    format_gfas,
    format_smoke_for_output,
    gfas_create_regridder,
    get_bxheight,
    get_daily_ple,
    get_daily_tv,
    get_gaussian_parameters,
    get_smoke,
    get_smoke_fraction,
    read_hybrid_sigma,
    write_compress,
)
from dask.distributed import Client, LocalCluster


def _iter_dates(start: date, end: date):
    """Yield each date in [start, end] inclusive."""
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def process_gfas_gaussian_daily(
    met: xr.Dataset, gfas: xr.Dataset, needle_leaf: xr.Dataset, regridder, emis_species, Ap, Bp
):
    """Calculate daily GFAS gaussian distribution.

    Args:
        met         (xr.Dataset):  0.5x0.625 meteorology I3 field for a day.
        gfas        (xr.Dataset):  0.1x0.1 GFAS input file for a day.
        needle_leaf (xr.Dataset):  0.1x0.1 evergreen needle leaf fraction > 10 (1 or 0) for a year.
        regridder   (xe.Regridder): 0.5x0.625 to 0.1x0.1 regridder.
        emis_species (np.ndarray): species names used in HEMCO.
        Ap          (xr.DataArray): Ap hybrid sigma parameters.
        Bp          (xr.DataArray): Bp hybrid sigma parameters.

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
    mami, three_sigma = get_gaussian_parameters(gfas_1day, needle_leaf)
    smoke_fraction = get_smoke_fraction(bxtopheight_01, mami, three_sigma)
    # SMOKE ~10s
    emis = gfas_1day[emis_species]
    smoke = get_smoke(emis, smoke_fraction)
    smoke = format_smoke_for_output(smoke, emis, gfas_1day, smoke_fraction)
    return smoke


def main():
    # ====== CONFIGURATION ======
    # Input data paths
    GEOS_DIR         = '/ExtData/ExtData/GEOS_0.5x0.625/GEOS_IT'
    GFAS_DIR         = '/ExtData/ExtData/HEMCO/GFAS/v2018-09'
    OUTPUT_DIR       = '/Projects/GFAS/GFAS-needleleaf-2x-zlib'

    # Static config files (relative to script directory)
    REGRID_WEIGHTS   = 'configs/conservative_361x576_1800x3600.nc'
    NEEDLE_LEAF_FILE = 'MODISLandType/Evergreen_Needleleaf_over10_2001_2023.nc4'
    AP_FILE          = 'configs/Ap.txt'
    BP_FILE          = 'configs/Bp.txt'
    EMIS_LIST        = 'configs/emis_list.txt'

    # Computation settings
    N_WORKERS       = 16    # number of parallel Dask workers (should not exceed allocated CPU cores)
    COMPRESS_METHOD = 'zlib'  # compression method: 'zlib' or 'zstd' (see configs/compression_notes.md)
    COMPRESS_LEVEL  = 5     # compression level: 1 (fast/large) to 9 (slow/small)
    # ==========================

    # --- CLUSTER SETUP ---
    cluster = LocalCluster(n_workers=N_WORKERS)
    client = Client(cluster)

    if len(sys.argv) < 3:
        print(
            "Usage: python calc_gfas_smoke.py <start_date YYYYMMDD> <end_date YYYYMMDD>"
        )
        sys.exit(1)
    start_date = datetime.strptime(sys.argv[1], "%Y%m%d").date()
    end_date = datetime.strptime(sys.argv[2], "%Y%m%d").date()

    # --- ONE-TIME SETUP: regridder, hybrid sigma coefficients, land type mask ---
    regridder = gfas_create_regridder(
        f'{GEOS_DIR}/{start_date.year}/01/GEOSIT.{start_date.year}0101.I3.05x0625.nc',
        f'{GFAS_DIR}/{start_date.year}/GFAS_{start_date.year}01.nc',
        REGRID_WEIGHTS,
    )

    Ap = read_hybrid_sigma(AP_FILE)
    Bp = read_hybrid_sigma(BP_FILE)
    needle_leaf = xr.open_dataset(NEEDLE_LEAF_FILE)['Evergreen_Needleleaf_over10']
    emis_species = np.loadtxt(EMIS_LIST, dtype=str)

    # --- MAIN LOOP: iterate over days in the requested date range ---
    current_year = None
    current_year_month = None
    gfas = None

    for d in _iter_dates(start_date, end_date):
        year, month, day = d.year, d.month, d.day

        if year != current_year:
            needle_leaf_year = needle_leaf.sel(time=str(min(year, 2023))).squeeze()
            os.makedirs(f'{OUTPUT_DIR}/{year}', exist_ok=True)
            current_year = year

        if (year, month) != current_year_month:
            os.makedirs(f'{OUTPUT_DIR}/{year}/{month:02}', exist_ok=True)
            if gfas is not None:
                gfas.close()
            gfas = xr.open_dataset(
                f'{GFAS_DIR}/{year}/GFAS_{year}{month:02}.nc',
                chunks={'time': 1},
            )
            gfas = format_gfas(gfas)
            current_year_month = (year, month)

        print(f'processing {year}{month:02}{day:02}')

        met = xr.open_dataset(
            f'{GEOS_DIR}/{year}/{month:02}/GEOSIT.{year}{month:02}{day:02}.I3.05x0625.nc',
            chunks={'time': 1, 'lev': 1},
        )
        # ~ 20s
        smoke = process_gfas_gaussian_daily(
            met, gfas.isel(time=day - 1), needle_leaf_year, regridder, emis_species, Ap, Bp
        ).compute()
        # ~ 1min
        write_compress(
            smoke,
            f'{OUTPUT_DIR}/{year}/{month:02}/GFAS-smoke-{year}{month:02}{day:02}.nc',
            COMPRESS_METHOD,
            COMPRESS_LEVEL,
        )
        met.close()

    if gfas is not None:
        gfas.close()
    client.close()


if __name__ == "__main__":
    main()
