# Compression Options for GFAS Smoke Output

The `write_compress` function in `func.py` accepts any compression method supported by
the netCDF-c library. The active method is set via `COMPRESS_METHOD` and `COMPRESS_LEVEL`
in the configuration block at the top of `main()` in `calc_gfas_smoke.py`.

## Active default: zlib level 5

Balanced speed and file size. Compatible with all standard netCDF4 readers.

```python
COMPRESS_METHOD = 'zlib'
COMPRESS_LEVEL  = 5
```

---

## Alternatives tested during development

### zlib level 1 (faster write, larger files)
```python
COMPRESS_METHOD = 'zlib'
COMPRESS_LEVEL  = 1
# Note: zlib compression at higher levels takes roughly twice as long to write.
```

### Zstd (faster decompression, requires h5netcdf engine)
```python
COMPRESS_METHOD = 'zstd'
COMPRESS_LEVEL  = 5
# Requires: pip install hdf5plugin
# Also requires passing engine='h5netcdf' to smoke.to_netcdf() in write_compress.
# Zstd offers faster reads at similar compression ratios to zlib.
```

### Blosc with blosclz (experimental, not directly supported by netCDF-c)
```python
# compressor = hdf5plugin.Blosc(cname='blosclz', shuffle=1)
# Blosc requires the hdf5plugin library and h5netcdf engine.
# It does not work directly with the standard netCDF-c backend.
# Faster compression/decompression than zlib, but less portable.
```

---

## h5netcdf engine

To use Zstd or Blosc, switch the write engine in `write_compress`:
```python
smoke.to_netcdf(path, encoding=encoding, unlimited_dims='time', engine='h5netcdf')
```
Standard zlib works with the default engine and does not require this change.
