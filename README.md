# GFAS 3D Smoke Vertical Distribution

This script takes ECMWF CAMS GFAS fire emission inventories — which are 2D surface fields
(kg/m²/s per species) — and distributes them vertically across 36 GEOS model layers using a
Gaussian plume fitted to each fire's reported injection height. The output is a series of daily
netCDF4 files in HEMCO/COARDS format, ready for ingestion by GEOS-Chem v14.6.0.

**Output grid:** 0.1° × 0.1°, 36 model levels, one file per day.

---

## Required Input Data

### 1. GFAS fire emissions
- **Path:** `/ExtData/ExtData/HEMCO/GFAS/v2018-09/{year}/GFAS_{year}{month:02}.nc`
- Monthly netCDF4 files from ECMWF CAMS. Each file contains daily 2D surface emission fluxes
  for all species, plus the vertical injection height variables `mami` and `apt`.
- To download new data, see `download/` directory.

### 2. GEOS-IT meteorology
- **Path:** `/ExtData/ExtData/GEOS_0.5x0.625/GEOS_IT/{year}/{month:02}/GEOSIT.{year}{month:02}{day:02}.I3.05x0625.nc`
- Daily instantaneous 3-hourly (I3) files on a 0.5° × 0.625° grid. Provides 3D temperature (`T`),
  specific humidity (`QV`), and surface pressure (`PS`) to compute daily layer thicknesses.

### 3. MODIS evergreen needleleaf mask
- **Path:** `MODISLandType/Evergreen_Needleleaf_over10_2001_2023.nc4`
- Annual binary mask (1 = evergreen needleleaf forest fraction > 10%) on the 0.1° × 0.1° grid.
  Data for years after 2023 use the 2023 map.

### 4. Config files (do not modify unless you know what you are doing)
| File | Description |
|------|-------------|
| `configs/Ap.txt` | 73 hybrid sigma A-coefficients for GEOS-IT pressure levels [Pa] |
| `configs/Bp.txt` | 73 hybrid sigma B-coefficients (unitless) |
| `configs/emis_list.txt` | Species names to include in output (one per line, must match GFAS variable names) |
| `configs/conservative_361x576_1800x3600.nc` | Pre-computed conservative regridding weights from 0.5°×0.625° met grid to 0.1°×0.1° GFAS grid |

---

## How to Run

### Basic usage
```bash
python calc_gfas_smoke.py <start_date> <end_date>
```
Dates are in `YYYYMMDD` format. Both endpoints are inclusive.

**Examples:**
```bash
# Process the full year 2016
python calc_gfas_smoke.py 20160101 20161231

# Process a single day (useful for testing)
python calc_gfas_smoke.py 20150601 20150601

# Process a custom range spanning multiple years
python calc_gfas_smoke.py 20100101 20121231
```

### Cluster submission (WashU HPC)
Use the provided LSF script, which requests 32 cores and 80 GB memory and runs inside
the `yuanjianz/numba-scipy:latest` Docker container:
```bash
bash launch_numba_scipy.sh 20160101 20161231
```
Progress is logged to `GFAS-{start}-{end}.log` in the project directory.

### Expected runtime
- ~30–60 seconds per day on 16+ cores
- A full year (~365 days) takes roughly 3–5 hours wall time

---

## Output Files

**Default location:** `/Projects/GFAS/GFAS-needleleaf-2x-zlib/{year}/{month:02}/`

**Naming:** `GFAS-smoke-{year}{month:02}{day:02}.nc` — one file per day.

### Dimensions
| Dimension | Size | Description |
|-----------|------|-------------|
| `time` | 1 | Date of the file (unlimited) |
| `lev` | 36 | Model levels 1–36 (surface = 1) |
| `lat` | 1800 | 0.1° resolution, –90° to 90° |
| `lon` | 3600 | 0.1° resolution, –180° to 180° |

### Key variables
| Variable | Dims | Description |
|----------|------|-------------|
| `cofire`, `noxfire`, … | time, lev, lat, lon | Vertically distributed emission fluxes [same units as GFAS source, e.g. kg/m²/s] |
| `vert_frac` | time, lev, lat, lon | Vertical fraction profile — fraction of total emission in each level; sums to 1 over levels |
| `mami` | time, lat, lon | Original (unmodified) mean altitude of maximum injection from GFAS [m] |
| `apt` | time, lat, lon | Original altitude of plume top from GFAS [m] |
| Other GFAS 2D vars | time, lat, lon | Carried through unchanged (e.g. `bfire`) |

Global attributes (`title`, `comment`, `history`, `credits`) are embedded in each file for provenance.

---

## The Gaussian Injection Approach

### Why not surface emissions?
Fires inject smoke at altitude. Treating all fire emissions as surface sources leads to
overestimated surface concentrations, too-rapid wet removal, and incorrect long-range transport.

### The Gaussian model
Each grid cell's emission is distributed vertically as a **normal distribution** centered
at `mami` (mean altitude of maximum injection, provided by GFAS). The standard deviation is:

```
sigma = three_sigma / 3
```

where `three_sigma = min(apt − mami, mami)`. This limits the plume spread to at most `mami`
meters in each direction, preventing the distribution from extending below the surface.

The fraction of total emission assigned to each model level is the integral of this Gaussian
between the level's bottom and top altitude, evaluated using the error function (`erf`), so
fractions always sum exactly to 1.

### Evergreen needleleaf adjustment
In grid cells where MODIS reports > 10% evergreen needleleaf forest cover, `mami` is
**doubled** before computing the vertical profile. This accounts for the taller canopy and
more intense crown fires typical of boreal and temperate needleleaf forests (as designed by
Inderjeet Singh). The original `mami` and `apt` values from GFAS are preserved as-is in
the output files.

### Edge cases
| Condition | Behaviour |
|-----------|-----------|
| `mami` is missing (NaN) | All emission placed at the surface (level 1) |
| `three_sigma == 0` | All emission placed in the first model level whose top exceeds `mami` |
| `apt < mami` (data quality issue) | `three_sigma` is clamped to 0; same as above |

### Meteorology coupling
Layer thicknesses are recomputed each day from GEOS-IT temperature and pressure fields
using the hypsometric equation, so the vertical binning adapts to the actual atmospheric
state rather than using a fixed pressure-level lookup table.

---

## Configuration Options

All user-facing settings are collected in the `# ====== CONFIGURATION ======` block at
the top of `main()` in `calc_gfas_smoke.py`. Edit only this block:

```python
# ====== CONFIGURATION ======
GEOS_DIR         = '/ExtData/ExtData/GEOS_0.5x0.625/GEOS_IT'  # GEOS met data
GFAS_DIR         = '/ExtData/ExtData/HEMCO/GFAS/v2018-09'      # GFAS emissions
OUTPUT_DIR       = '/Projects/GFAS/GFAS-needleleaf-2x-zlib'   # where to write output

REGRID_WEIGHTS   = 'configs/conservative_361x576_1800x3600.nc'
NEEDLE_LEAF_FILE = 'MODISLandType/Evergreen_Needleleaf_over10_2001_2023.nc4'
AP_FILE          = 'configs/Ap.txt'
BP_FILE          = 'configs/Bp.txt'
EMIS_LIST        = 'configs/emis_list.txt'

N_WORKERS       = 16     # CPU cores for Dask (do not exceed job allocation)
COMPRESS_METHOD = 'zlib' # 'zlib' or 'zstd' — see configs/compression_notes.md
COMPRESS_LEVEL  = 5      # 1 = fast/large, 9 = slow/small
# ==========================
```

**To change the output species:** edit `configs/emis_list.txt` — one GFAS variable name per line.

---

## Key Intermediate Variables (for debugging)

| Variable | Description |
|----------|-------------|
| `ple` | Pressure at layer interfaces [Pa], computed from surface pressure and Ap/Bp. 73 values per column (edges of 72 layers). |
| `tv` | Virtual temperature [K]: actual temperature corrected for water vapor. Used in the hypsometric equation. |
| `bxheight` | Thickness of each model layer [m], from the hypsometric equation. |
| `bxtopheight` | Cumulative altitude of the top of each model layer above the surface [m], for layers 1–36. |
| `bxtopheight_01` | Same as above, regridded from 0.5°×0.625° to 0.1°×0.1° using conservative remapping. |
| `mami` (processed) | Effective mean altitude of maximum injection [m], after needleleaf doubling is applied. |
| `three_sigma` | 3-sigma half-width of the Gaussian plume [m]; sigma = this value / 3. |
| `smoke_fraction` | 4D array of per-level fractions; each column sums to 1. Saved as `vert_frac` in output. |
| `smoke` | Final 4D emission dataset [same units as GFAS source], distributed vertically. |
