# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Load model data from Parquet-format kerchunk reference stores.

Handles IFS-FESOM2 hist-1950 ensemble members (e.g. r2i1p1f1, r3i1p1f1)
whose data is stored as kerchunk parquet references to raw GRIB/FESOM files.

Store layout (auto-detected under ``{root}/{variant}/``)::

    atmos/gr025/2D_monthly_0.25deg_atmos_avg.parq   # 2-D sfc monthly
    atmos/gr025/3D_monthly_0.25deg_atmos_avg.parq   # 3-D pl monthly
    atmos/gr025/2D_daily_0.25deg_atmos_min.parq     # 2-D sfc daily minimum (tasmin)
    atmos/gr025/2D_daily_0.25deg_atmos_max.parq     # 2-D sfc daily maximum (tasmax)
    ocean/gr025/2D_daily_avg_*.parq                  # ocean 2-D daily

Grid conventions
----------------
* Atmos: flat ``(time, value=1038240)`` with 1-D ``lat``/``lon`` coordinate
  arrays (lat 90→-90 north-first, lon 0→179.75 then -180→-0.25).
  Reshaped to ``(time, lat=721, lon=1440)`` and sorted to standard
  ascending lat (-90→90) and 0→360 lon ordering.
* Ocean: proper ``(time, depth=1, lat=721, lon=1440)``.  The singleton
  depth dimension is squeezed and the daily time series is resampled to
  monthly means.

Requires ``kerchunk``, ``fastparquet``, ``fsspec``, and ``gribscan`` in the
Python environment.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from feather import provenance
from feather.config import FeatherConfig
from feather.data.variables import get_var

logger = logging.getLogger(__name__)

# Stores already checked by warn_stale_references() in this process.
_STALE_CHECKED: set[str] = set()


def stale_reference_files(
    store: Path | str, time_budget: float = 5.0,
) -> list[tuple[str, float | None]]:
    """Files a parquet reference store points at that changed after it was built.

    A kerchunk store records byte ranges inside its source files. If a source
    file is rewritten later (e.g. the IFS-FESOM2 r2/r3 ocean dailies of 2012 and
    1999, rewritten 2026-11 to fill missing days), the ranges point at the wrong
    bytes: reads fail with codec errors ("Zstd decompression error") or, worse,
    decode to wrong data. Returns ``(path, mtime)`` for every referenced file
    modified after the earliest reference file of the store, and
    ``(path, None)`` for referenced files that no longer exist. Only the
    directory (``{store}/{var}/refs.*.parq``) layout is inspected.

    Best effort within *time_budget* seconds: the NetCDF-backed stores (a few
    hundred files, ~1 ms per ``stat``) are checked completely, while the FDB
    archives behind the IFS atmosphere stores (up to ~2 million files, 30-70 ms
    per ``stat``) are sampled, spread evenly over the store.
    """
    import os
    import time

    deadline = time.monotonic() + time_budget
    store = Path(store)
    if not store.is_dir():
        return []
    ref_files = sorted(store.glob("*/refs.*.parq"))
    if not ref_files:
        return []
    built = min(p.stat().st_mtime for p in ref_files)

    paths: set[str] = set()
    n_read = 0
    for rf in ref_files:
        if time.monotonic() > deadline:
            break
        n_read += 1
        try:
            col = pd.read_parquet(rf, columns=["path"])["path"]
        except Exception:  # unreadable/odd schema: not our concern here
            continue
        paths.update(p for p in col.dropna().unique() if isinstance(p, str) and p)

    ordered = sorted(paths)
    # Golden-ratio permutation: any prefix is spread evenly over the store.
    spread = np.argsort((np.arange(len(ordered)) * 0.6180339887498949) % 1.0)
    stale: list[tuple[str, float | None]] = []
    n_stat = 0
    for i in spread:
        if time.monotonic() > deadline:
            break
        p = ordered[i]
        local = p[len("file://"):] if p.startswith("file://") else p
        if "://" in local:  # remote reference: cannot stat
            continue
        n_stat += 1
        try:
            mtime = os.stat(local).st_mtime
        except OSError:
            stale.append((local, None))
            continue
        if mtime > built:
            stale.append((local, mtime))
    if n_read < len(ref_files) or n_stat < len(ordered):
        logger.debug(
            "Stale-reference check of %s sampled %d/%d reference files and "
            "%d/%d source files within %.0f s",
            store, n_read, len(ref_files), n_stat, len(ordered), time_budget,
        )
    stale.sort()
    return stale


def stale_check_seconds(config: FeatherConfig) -> float:
    """``data_source.kerchunk_stale_check_seconds`` (default 5; 0 disables)."""
    try:
        return float((config.data_source or {}).get("kerchunk_stale_check_seconds", 5.0))
    except (TypeError, ValueError, AttributeError):
        return 5.0


def warn_stale_references(
    store: Path | str, time_budget: float = 5.0, max_listed: int = 5,
) -> None:
    """Log a warning (once per store) if :func:`stale_reference_files` finds any.

    ``time_budget <= 0`` disables the check (config:
    ``data_source.kerchunk_stale_check_seconds``).
    """
    import datetime as _dt

    key = str(store)
    if time_budget <= 0 or key in _STALE_CHECKED:
        return
    _STALE_CHECKED.add(key)
    try:
        stale = stale_reference_files(store, time_budget=time_budget)
    except Exception:  # never let the check break a load
        logger.debug("Stale-reference check failed for %s", store, exc_info=True)
        return
    if not stale:
        return

    def _fmt(item):
        path, mtime = item
        when = "missing" if mtime is None else (
            "modified " + _dt.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d"))
        return f"{path} ({when})"

    listed = "; ".join(_fmt(s) for s in stale[:max_listed])
    more = f"; … and {len(stale) - max_listed} more" if len(stale) > max_listed else ""
    logger.warning(
        "Kerchunk store %s references %d source file(s) changed after the store "
        "was built — reads from them can fail (e.g. 'Zstd decompression error') "
        "or return wrong data until the references are regenerated: %s%s",
        store, len(stale), listed, more,
    )

# ---------------------------------------------------------------------------
# Variable mapping: CMOR canonical name → (store, kerchunk_name, scale)
#
# store: "atmos2d" | "atmos3d" | "ocean2d"
# scale: multiply the raw values by this factor; use negative to flip sign
# ---------------------------------------------------------------------------

# Atmos 2-D (monthly) variables
_ATMOS2D: dict[str, tuple[str, float]] = {
    # Temperature
    "tas":     ("mean2t",   1.0),     # K
    "ts":      ("mskt",     1.0),     # K (skin temperature)
    # Pressure
    "psl":     ("mmsl",     1.0),     # Pa
    "ps":      ("msp",      1.0),     # Pa
    # Wind
    "uas":     ("m10u",     1.0),     # m/s
    "vas":     ("m10v",     1.0),     # m/s
    "sfcWind": ("mean10ws", 1.0),     # m/s
    # Precipitation/evaporation (m/s → kg/m²/s = ×1000)
    "pr":      ("tprate",   1000.0),
    "prc":     ("cprate",   1000.0),
    "evspsbl": ("erate",    1000.0),  # m of water equiv./s → kg/m²/s
    # Cloud cover (0-1 fraction → %)
    "clt":     ("meantcc",  100.0),
    # Surface heat fluxes — IFS positive-downward → CMOR positive-upward → ×(-1)
    "hfss":    ("msshf",   -1.0),
    "hfls":    ("mslhf",   -1.0),
    # Surface downwelling radiation (W/m², positive downward)
    "rsds":    ("msdwswrf", 1.0),
    "rlds":    ("msdwlwrf", 1.0),
    # Surface net radiation (W/m², positive downward = feather convention)
    "rss":     ("msnswrf",  1.0),     # feather name for surface net SW
    "rls":     ("msnlwrf",  1.0),     # feather name for surface net LW
    "rsscs":   ("msnswrfcs", 1.0),
    "rlscs":   ("msnlwrfcs", 1.0),
    # TOA radiation (W/m²)
    "rsdt":    ("mtdwswrf", 1.0),     # TOA incident SW
    "rst":     ("mtnswrf",  1.0),     # feather name for TOA net SW
    "rlt":     ("mtnlwrf",  1.0),     # feather name for TOA net LW
    "rstcs":   ("mtnswrfcs", 1.0),
    "rltcs":   ("mtnlwrfcs", 1.0),
    # Total-column water / clouds
    "prw":     ("mtcwv",    1.0),     # total column water vapour (kg/m²)
    "clwvi":   ("mtclw",    1.0),     # total column liquid water (kg/m²)
    "clivi":   ("mtciw",    1.0),     # total column ice water (kg/m²)
    # Wind stress (N/m²)
    "tauu":    ("metss",    1.0),
    "tauv":    ("mntss",    1.0),
}

# Radiation variables that must be derived from two atmos-2D fields.
# Each entry: CMOR name → (field_a, scale_a, field_b, scale_b)
# Result = scale_a * a  +  scale_b * b
_DERIVED: dict[str, tuple[str, float, str, float]] = {
    # rsut = rsdt - (net TOA SW) = mtdwswrf - mtnswrf
    "rsut":  ("rsdt",  1.0, "rst",  -1.0),
    # rlut = OLR = -(net TOA LW) = -mtnlwrf
    "rlut":  ("rlt",  -1.0, "rlt",   0.0),   # rlut = -rlt (b term zeroed)
    # rsus = rsds - rss = msdwswrf - msnswrf
    "rsus":  ("rsds",  1.0, "rss",  -1.0),
    # rlus = rlds - rls = msdwlwrf - msnlwrf
    "rlus":  ("rlds",  1.0, "rls",  -1.0),
}

# Atmos 3-D (pressure-level, monthly)
_ATMOS3D: dict[str, tuple[str, float]] = {
    "ta":   ("mt", 1.0),
    "hus":  ("mq", 1.0),
    "ua":   ("mu", 1.0),
    "va":   ("mv", 1.0),
    "zg":   ("mz", 1.0),
    "wap":  ("mw", 1.0),
}

#: CMOR table names that mean "daily" (see ``load_var(table=...)``).
_DAILY_TABLES = frozenset({"day", "daily", "1d", "oday"})

# Atmos 2-D daily minimum variables (e.g. from 2D_daily_0.25deg_atmos_min.parq)
_ATMOS2D_DAILY_MIN: dict[str, tuple[str, float]] = {
    "tasmin": ("mn2t24", 1.0),   # K, daily minimum 2 m temperature
}

# Atmos 2-D daily maximum variables (e.g. from 2D_daily_0.25deg_atmos_max.parq)
_ATMOS2D_DAILY_MAX: dict[str, tuple[str, float]] = {
    "tasmax": ("mx2t24", 1.0),   # K, daily maximum 2 m temperature
}

# Ocean 2-D variables (daily → resampled to monthly in loader)
# Raw tos is in K; subtract 273.15 to match CMORLoader (°C).
_OCEAN2D: dict[str, tuple[str, float, float]] = {
    # (kerchunk_name, scale, offset)  → result = raw * scale + offset
    "tos":      ("avg_tos",      1.0, -273.15),   # K → °C
    "siconc":   ("avg_siconc", 100.0,  0.0),      # raw fraction 0-1 → % 0-100
    "sithick":  ("avg_sithick",  1.0,  0.0),      # m
    "sisnthick":("avg_sisnthick",1.0,  0.0),      # m
    "sos":      ("avg_sos",      1.0,  0.0),      # g/kg ≈ PSU
    "zos":      ("avg_zos",      1.0,  0.0),      # m
    "mlotst":   ("avg_mlotst125",1.0,  0.0),      # m (125 m threshold)
}

# Ocean fill value sentinel (large negative float)
_OCEAN_FILL_THRESHOLD = -1e30
# Atmos fill value
_ATMOS_FILL_VALUE = 9999.0

# Standard IFS regridded 0.25° grid (gr025): 721 lats × 1440 lons, flattened
# row-major north-first (lat 90→-90; lon per row 0→179.75 then -180→-0.25).
# Some "batched" reference stores omit the lat/lon coordinate arrays, so the
# grid is reconstructed from the flat ``value`` dimension length.
_GR025_NLAT = 721
_GR025_NLON = 1440


class KerchunkParquetLoader:
    """Load model data from parquet-format kerchunk reference stores.

    Parameters
    ----------
    config : FeatherConfig
        Pipeline config.  Must provide ``data_source.root`` pointing at the
        base directory that contains ``{variant}/atmos/`` and
        ``{variant}/ocean/`` sub-trees.
    """

    def __init__(self, config: FeatherConfig):
        self._config = config
        self._root = Path(config.data_source.get("root", ""))
        # Cache opened xarray datasets keyed by (model, store_type)
        self._store_cache: dict[tuple, xr.Dataset] = {}
        # Cache loaded lat/lon grids keyed by model
        self._grid_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Store path per (model, store_type), the stores touched by the
        # current load (a derived variable can read several), and the
        # provenance records built from them.
        self._store_paths: dict[tuple, Path] = {}
        self._touched: list[Path] = []
        self._prov: dict[tuple, tuple] = {}

    # ------------------------------------------------------------------
    # Public API (matches CMORLoader)
    # ------------------------------------------------------------------

    def load_var(
        self,
        model: str,
        variable: str,
        *,
        table: str | None = None,
        period: tuple[str, str] | None = None,
        time_mean: bool = False,
    ) -> xr.DataArray:
        """Load *variable* for *model*.

        Parameters
        ----------
        model, variable : str
            Model name and CMOR variable name.
        table : str, optional
            ``"day"`` returns an atmos-2D average field (e.g. ``pr``) at its
            native daily cadence from the daily-average store; ``"day"`` or
            ``"Oday"`` returns ocean 2-D fields (e.g. ``tos``) daily instead
            of resampled to monthly means.  Any other
            value keeps the monthly behaviour.  ``tasmin``/``tasmax`` are
            daily whatever the table.
        period : (start, end), optional
            Year strings for time slicing.
        time_mean : bool
            Return temporal mean if True.
        """
        self._touched = []
        if self._is_native_atmos(model) and (
            variable in _ATMOS2D_DAILY_MIN or variable in _ATMOS2D_DAILY_MAX
            or (variable in _ATMOS2D and table is not None
                and table.lower() in _DAILY_TABLES)
        ):
            raise KeyError(
                f"{variable!r} (table {table!r}): only monthly means are read "
                f"on the native Gaussian grid ({model})")
        daily = table is not None and table.lower() in _DAILY_TABLES
        if daily and variable in _ATMOS2D:
            kname, scale = _ATMOS2D[variable]
            da = self._load_atmos2d_flat_lazy(
                model, variable, kname, scale, "atmos2d_daily_avg",
            )
        elif daily and variable in _OCEAN2D:
            da = self._load_ocean_var(model, variable, daily=True)
        else:
            da = self._load_raw(model, variable)

        touched = list(dict.fromkeys(self._touched))
        provenance.record_read(
            self._prov, (model, variable), period=period,
            role="model", backend=type(self).__name__, variable=variable,
            paths=touched, data=da,
            **provenance.model_fields(self._config, model),
        )

        if period and "time" in da.dims:
            da = da.sel(time=slice(period[0], period[1]))
        if time_mean and "time" in da.dims:
            da = da.mean("time")
        return da

    def load_coords(self, model: str, variable: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lon, lat)`` 1-D coordinate arrays for *model*."""
        try:
            vinfo = get_var(variable)
            use_ocean = vinfo.domain in ("o2d", "o3d")
        except KeyError:
            use_ocean = False

        if use_ocean:
            ds = self._open_store(model, "ocean2d")
            return np.asarray(ds["lon"]), np.asarray(ds["lat"])

        if self._is_native_atmos(model) and variable not in _ATMOS3D:
            ds = self._open_store(model, "atmos2d_native")
            return np.asarray(ds["lon"]) % 360.0, np.asarray(ds["lat"])

        lon, lat = self._get_atmos_grid(model)
        return lon, lat

    def _is_native_atmos(self, model: str) -> bool:
        """True when *model*'s surface fields are read on the native grid.

        Selected with ``grids: {sfc: gaussian}``.  Pressure-level and ocean
        fields keep the 0.25° stores.
        """
        mc = self._config.model_configs.get(model)
        return (getattr(mc, "grids", None) or {}).get("sfc") == "gaussian"

    # ------------------------------------------------------------------
    # Internal dispatch
    # ------------------------------------------------------------------

    def _load_raw(self, model: str, variable: str) -> xr.DataArray:
        """Load without period/time_mean filtering."""
        if variable in _OCEAN2D:
            return self._load_ocean_var(model, variable)

        if variable in _ATMOS3D:
            return self._load_atmos3d_var(model, variable)

        if variable in _ATMOS2D_DAILY_MIN:
            mc = self._config.model_configs.get(model)
            if mc and mc.data_source_type == "kerchunk_native":
                return self._load_atmos2d_daily_min_var(
                    model, variable, store_type="atmos2d_native_daily_min"
                )
            return self._load_atmos2d_daily_min_var(model, variable)

        if variable in _ATMOS2D_DAILY_MAX:
            mc = self._config.model_configs.get(model)
            if mc and mc.data_source_type == "kerchunk_native":
                return self._load_atmos2d_daily_max_var(
                    model, variable, store_type="atmos2d_native_daily_max"
                )
            return self._load_atmos2d_daily_max_var(model, variable)

        if variable in _ATMOS2D:
            return self._load_atmos2d_var(model, variable)

        if variable in _DERIVED:
            return self._load_derived_var(model, variable)

        raise KeyError(
            f"Variable {variable!r} not supported by KerchunkParquetLoader. "
            f"Known: {sorted(_ATMOS2D) + sorted(_ATMOS2D_DAILY_MIN) + sorted(_ATMOS2D_DAILY_MAX) + sorted(_OCEAN2D) + sorted(_DERIVED)}"
        )

    # ------------------------------------------------------------------
    # Atmos 2-D
    # ------------------------------------------------------------------

    def _load_atmos2d_var(self, model: str, variable: str) -> xr.DataArray:
        kname, scale = _ATMOS2D[variable]
        if self._is_native_atmos(model):
            return self._load_atmos2d_native(model, variable, kname, scale)
        ds = self._open_store(model, "atmos2d")

        # Batched gr025 publishes the average-type 2-D fields daily only.
        # When the opened atmos2d store has sub-monthly cadence, load it
        # lazily and resample to monthly (avoids materialising the full daily
        # archive).  Cadence is read from the dataset itself so this works
        # regardless of the store filename.
        if self._is_submonthly(ds):
            return self._load_atmos2d_flat_lazy(
                model, variable, kname, scale, "atmos2d",
                resample_monthly=True,
            )

        raw = ds[kname]

        # Replace GRIB fill value (exact equality: 9999.0 is the GRIB sentinel,
        # never a real value even for Pa-unit fields like psl ~100 000 Pa)
        data = raw.values.copy().astype(np.float32)
        data[data == _ATMOS_FILL_VALUE] = np.nan
        if scale != 1.0:
            data *= np.float32(scale)

        time = ds["time"].values
        lat, lon, data_3d = self._reshape_atmos_flat(data, ds)
        da = xr.DataArray(
            data_3d,
            dims=["time", "lat", "lon"],
            coords={"time": time, "lat": lat, "lon": lon},
            name=variable,
            attrs={"units": raw.attrs.get("units", ""), "long_name": variable},
        )
        return da

    def _load_atmos2d_native(
        self, model: str, variable: str, kname: str, scale: float,
    ) -> xr.DataArray:
        """Monthly 2-D field on the native reduced Gaussian grid, lazily.

        Dims ``(time, values)`` with per-cell ``longitude``/``latitude``, the
        layout of the HEALPix sources.  TCo1279 has 6.6 M cells, so a
        480-month field (12 GB) must never be materialised here.
        """
        ds = self._open_store(model, "atmos2d_native")
        raw = ds[kname]
        data = raw.data.astype(np.float32)
        da = xr.DataArray(
            data, dims=("time", "values"),
            coords={
                "time": ds["time"].values,
                "longitude": ("values", np.asarray(ds["lon"]) % 360.0),
                "latitude": ("values", np.asarray(ds["lat"])),
            },
            name=variable,
        )
        da = da.where(da != np.float32(_ATMOS_FILL_VALUE))
        if scale != 1.0:
            da = da * np.float32(scale)
        da.attrs = {"units": raw.attrs.get("units", ""), "long_name": variable}
        return da

    def _load_atmos2d_daily_min_var(
        self,
        model: str,
        variable: str,
        *,
        store_type: str = "atmos2d_daily_min",
    ) -> xr.DataArray:
        """Load a daily-minimum atmos variable lazily from the dedicated min store.

        Unlike the monthly atmos2d loader, this method does NOT call .values so
        the full (n_days × n_cells) array is never pulled into memory.  All
        transformations (fill-value masking, reshape, lat/lon reordering) stay
        as lazy dask operations, keeping memory usage proportional to one chunk.

        *store_type* selects between the 0.25° gridded store
        (``"atmos2d_daily_min"``) and the native-resolution store
        (``"atmos2d_native_daily_min"``).
        """
        import dask.array as dsa

        kname, scale = _ATMOS2D_DAILY_MIN[variable]
        ds = self._open_store(model, store_type)
        raw = ds[kname]  # dask-backed: shape (n_time, n_cells)

        # --- grid coordinates (tiny, safe to materialise) ---
        lat_flat = ds["lat"].values
        lon_flat = ds["lon"].values
        n_lat, n_lon = self._detect_grid_shape(lat_flat)

        lat_2d = lat_flat.reshape(n_lat, n_lon)
        lon_2d = lon_flat.reshape(n_lat, n_lon)
        lat_1d = lat_2d[:, 0]
        lon_1d = lon_2d[0, :]
        lon_1d = np.where(lon_1d < 0, lon_1d + 360.0, lon_1d)

        lat_sort = np.argsort(lat_1d)
        lon_sort = np.argsort(lon_1d)
        lat_1d = lat_1d[lat_sort]
        lon_1d = lon_1d[lon_sort]

        # --- lazy transforms on the dask array ---
        data = raw.data.astype(np.float32)           # keep lazy
        data = dsa.where(data == _ATMOS_FILL_VALUE, np.nan, data)
        if scale != 1.0:
            data = data * np.float32(scale)

        # Reshape flat spatial dim → (time, lat, lon) then reorder axes
        n_time = data.shape[0]
        data = data.reshape(n_time, n_lat, n_lon)
        data = data[:, lat_sort, :][:, :, lon_sort]

        time = ds["time"].values
        da = xr.DataArray(
            data,
            dims=["time", "lat", "lon"],
            coords={"time": time, "lat": lat_1d, "lon": lon_1d},
            name=variable,
            attrs={"units": raw.attrs.get("units", ""), "long_name": variable},
        )
        return da

    def _load_atmos2d_daily_max_var(
        self,
        model: str,
        variable: str,
        *,
        store_type: str = "atmos2d_daily_max",
    ) -> xr.DataArray:
        """Load a daily-maximum atmos variable lazily from the dedicated max store."""
        import dask.array as dsa

        kname, scale = _ATMOS2D_DAILY_MAX[variable]
        ds = self._open_store(model, store_type)
        raw = ds[kname]

        lat_flat = ds["lat"].values
        lon_flat = ds["lon"].values
        n_lat, n_lon = self._detect_grid_shape(lat_flat)

        lat_2d = lat_flat.reshape(n_lat, n_lon)
        lon_2d = lon_flat.reshape(n_lat, n_lon)
        lat_1d = lat_2d[:, 0]
        lon_1d = lon_2d[0, :]
        lon_1d = np.where(lon_1d < 0, lon_1d + 360.0, lon_1d)

        lat_sort = np.argsort(lat_1d)
        lon_sort = np.argsort(lon_1d)
        lat_1d = lat_1d[lat_sort]
        lon_1d = lon_1d[lon_sort]

        data = raw.data.astype(np.float32)
        data = dsa.where(data == _ATMOS_FILL_VALUE, np.nan, data)
        if scale != 1.0:
            data = data * np.float32(scale)

        n_time = data.shape[0]
        data = data.reshape(n_time, n_lat, n_lon)
        data = data[:, lat_sort, :][:, :, lon_sort]

        time = ds["time"].values
        da = xr.DataArray(
            data,
            dims=["time", "lat", "lon"],
            coords={"time": time, "lat": lat_1d, "lon": lon_1d},
            name=variable,
            attrs={"units": raw.attrs.get("units", ""), "long_name": variable},
        )
        return da

    def _load_derived_var(self, model: str, variable: str) -> xr.DataArray:
        """Compute a CMOR radiation component from two base fields."""
        a_name, scale_a, b_name, scale_b = _DERIVED[variable]
        a = self._load_raw(model, a_name)
        if scale_b == 0.0:
            da = a * scale_a
        else:
            b = self._load_raw(model, b_name)
            da = a * scale_a + b * scale_b
        return da.rename(variable)

    # ------------------------------------------------------------------
    # Atmos 3-D
    # ------------------------------------------------------------------

    def _load_atmos3d_var(self, model: str, variable: str) -> xr.DataArray:
        kname, scale = _ATMOS3D[variable]
        ds = self._open_store(model, "atmos3d")
        raw = ds[kname]

        # Geometry from the (small) flat coordinate arrays.
        lat_flat = ds["lat"].values
        lon_flat = ds["lon"].values
        n_lat, n_lon = self._detect_grid_shape(lat_flat)
        lat_1d = lat_flat.reshape(n_lat, n_lon)[:, 0]
        lon_1d = lon_flat.reshape(n_lat, n_lon)[0, :]
        lon_1d = np.where(lon_1d < 0, lon_1d + 360.0, lon_1d)
        lat_sort = np.argsort(lat_1d)
        lon_sort = np.argsort(lon_1d)
        lat_1d = lat_1d[lat_sort]
        lon_1d = lon_1d[lon_sort]

        time = ds["time"].values
        levels = ds["level"].values

        # Keep the array LAZY (dask).  Materialising the full
        # (time, level, lat, lon) field here — as ``raw.values`` did — OOMs
        # for monthly 0.25° 3-D atmos data (tens of GB).  Downstream consumers
        # (e.g. the QBO index, which needs a single pressure level) then pull
        # only the slice they require.  ``_open_store`` opens with ``chunks={}``
        # so ``raw`` is already dask-backed; we only collapse the flat spatial
        # ("value") dimension into one chunk so the reshape can split it into
        # (lat, lon), and rely on the store's native (per-timestep) time
        # chunking to bound memory.
        value_dim = raw.dims[-1]
        arr = raw.chunk({value_dim: -1}).data.astype("float32")
        n_time, n_lev = arr.shape[0], arr.shape[1]
        arr = arr.reshape(n_time, n_lev, n_lat, n_lon)
        arr = arr[:, :, lat_sort, :][:, :, :, lon_sort]

        da = xr.DataArray(
            arr,
            dims=["time", "level", "lat", "lon"],
            coords={"time": time, "level": levels, "lat": lat_1d, "lon": lon_1d},
            name=variable,
            attrs={"units": raw.attrs.get("units", ""), "long_name": variable},
        )
        # Lazy fill-value masking + scaling (was eager numpy before).
        da = da.where(da < _ATMOS_FILL_VALUE)
        if scale != 1.0:
            da = da * np.float32(scale)
        return da

    # ------------------------------------------------------------------
    # Ocean 2-D (daily → monthly)
    # ------------------------------------------------------------------

    def _load_ocean_var(self, model: str, variable: str,
                        daily: bool = False) -> xr.DataArray:
        """Ocean 2-D field: monthly means, or the store's daily values."""
        kname, scale, offset = _OCEAN2D[variable]
        ds = self._open_store(model, "ocean2d")
        raw = ds[kname]

        # Squeeze singleton depth/lev dimension
        data = raw.squeeze(drop=True)

        # Mask fill values
        fill = raw.attrs.get("missing_value", None)
        if fill is not None and np.isfinite(fill):
            data = data.where(data > _OCEAN_FILL_THRESHOLD)
        else:
            data = data.where(data > _OCEAN_FILL_THRESHOLD)

        if scale != 1.0:
            data = data * scale
        if offset != 0.0:
            # Guard against double-conversion when xarray's zarr backend has
            # already applied add_offset via CF decoding.  The netcdf backend
            # moves the attribute to raw.encoding after decode, but the zarr
            # backend does NOT — so we cannot rely on raw.encoding.  Instead
            # we use a value-based heuristic: for the K→°C offset (-273.15)
            # a single-timestep mean that is already < 100 means the data is
            # in °C (zarr decoded it), so we skip the explicit subtraction.
            already_decoded = raw.encoding.get("add_offset", None) == offset
            if not already_decoded and offset == -273.15:
                try:
                    sample = float(data.isel(time=0, drop=True).mean().compute().values)
                    if np.isfinite(sample) and sample < 100.0:
                        already_decoded = True
                        logger.debug(
                            "K→°C for %s skipped (value-based): sample=%.2f already °C",
                            variable, sample,
                        )
                except Exception as exc:
                    logger.debug(
                        "K→°C sample check failed for %s (%s); applying offset", variable, exc
                    )
            if already_decoded:
                logger.debug(
                    "Skipping explicit offset %.4f for %s — already applied by zarr decode",
                    offset, variable,
                )
            else:
                data = data + offset

        if not daily:
            # Resample daily → monthly mean (label on month start)
            data = (
                data
                .resample(time="MS")
                .mean(skipna=True)
            )
        data = data.rename(variable)
        # After the K→°C offset is applied (either explicitly or via CF
        # decode), set units="degC" so _needs_celsius_conversion returns False
        # and avoids a spurious extra subtraction of 273.15 downstream.
        out_units = "degC" if offset == -273.15 else raw.attrs.get("units", "")
        data.attrs.update(
            units=out_units,
            long_name=raw.attrs.get("long_name", variable),
        )
        return data

    # ------------------------------------------------------------------
    # Store helpers
    # ------------------------------------------------------------------

    def _open_store(self, model: str, store_type: str) -> xr.Dataset:
        """Open (and cache) the xarray dataset for *model*/*store_type*."""
        key = (model, store_type)
        if key in self._store_cache:
            if key in self._store_paths:
                self._touched.append(self._store_paths[key])
            return self._store_cache[key]

        import fsspec

        path = self._store_path(model, store_type)
        self._store_paths[key] = path
        self._touched.append(path)
        logger.debug("Opening kerchunk store %s for %s/%s", path, model, store_type)
        warn_stale_references(path, stale_check_seconds(self._config))
        fs = fsspec.filesystem("reference", fo=str(path), remote_protocol="file", lazy=True)
        ds = xr.open_dataset(
            fs.get_mapper(""),
            engine="zarr",
            consolidated=False,
            chunks={},
            mask_and_scale=False,  # raw values only; we apply offsets explicitly
        )
        self._store_cache[key] = ds
        return ds

    def _store_path(self, model: str, store_type: str) -> Path:
        """Resolve the parquet file path for *model* and *store_type*."""
        mc = self._config.model_configs.get(model)
        variant = mc.variant if mc and mc.variant else "r1i1p1f1"
        # Per-model data_root overrides global root (needed in composite configs
        # where the global root is the CMOR tree, not the kerchunk base).
        root = Path(mc.data_root) if (mc and mc.data_root) else self._root
        base = root / variant
        # A data_root may already point at the member/version directory (e.g.
        # the intake-catalogue layout ``…/hist-1950/v20240304`` which has no
        # ``{variant}`` level).  Detect that and use ``root`` directly.
        if not self._has_store_layout(base) and self._has_store_layout(root):
            base = root

        # "Batched" layout: flat files ``{domain}_{grid}_{...}.parq`` directly
        # under the version dir, with no ``atmos/gr025/`` sub-tree (e.g.
        # ``…/kerchunks_pp_batched/…/atmos_gr025_2D_daily_avg.parq``).  At
        # gr025 the average-type 2-D fields (incl. radiation) are published
        # only daily here — the loader resamples them to monthly on read.
        if not (base / "atmos").is_dir() and list(base.glob("atmos_gr025_2D_*.parq")):
            p = self._batched_store_path(base, store_type)
        elif store_type == "atmos2d":
            p = self._pick_store_file(
                base / "atmos" / "gr025",
                ["2D_monthly_0.25deg_atmos_avg.parq", "2D_monthly_avg.parq"],
                "2D_monthly*avg.parq",
            )
        elif store_type == "atmos2d_daily_avg":
            p = self._pick_store_file(
                base / "atmos" / "gr025",
                ["2D_daily_0.25deg_atmos_avg.parq", "2D_daily_avg.parq"],
                "2D_daily*avg.parq",
            )
        elif store_type == "atmos2d_daily_min":
            p = self._pick_store_file(
                base / "atmos" / "gr025",
                ["2D_daily_0.25deg_atmos_min.parq", "2D_daily_min.parq"],
                "2D_daily*min.parq",
            )
        elif store_type == "atmos2d_daily_max":
            p = self._pick_store_file(
                base / "atmos" / "gr025",
                ["2D_daily_0.25deg_atmos_max.parq", "2D_daily_max.parq"],
                "2D_daily*max.parq",
            )
        elif store_type == "atmos2d_native":
            p = self._pick_store_file(
                base / "atmos" / "native",
                ["2D_monthly_native_atmos_avg.parq", "2D_monthly_avg.parq"],
                "2D_monthly*avg.parq",
            )
        elif store_type == "atmos2d_native_daily_min":
            p = base / "atmos" / "native" / "2D_daily_native_atmos_min.parq"
        elif store_type == "atmos2d_native_daily_max":
            p = base / "atmos" / "native" / "2D_daily_native_atmos_max.parq"
        elif store_type == "atmos3d":
            p = self._pick_store_file(
                base / "atmos" / "gr025",
                ["3D_monthly_0.25deg_atmos_avg.parq", "3D_monthly_avg.parq"],
                "3D_monthly*avg.parq",
            )
        elif store_type == "ocean2d":
            ocean_dir = base / "ocean" / "gr025"
            matches = sorted(ocean_dir.glob("2D_daily_avg*.parq"))
            if not matches:
                raise FileNotFoundError(
                    f"No ocean daily parquet found in {ocean_dir}"
                )
            p = matches[0]
        else:
            raise ValueError(f"Unknown store_type: {store_type!r}")

        if not p.exists():
            raise FileNotFoundError(f"Kerchunk store not found: {p}")
        return p

    @staticmethod
    def _has_store_layout(directory: Path) -> bool:
        """True if *directory* looks like a parquet store base.

        Recognises both the ``atmos/gr025/…`` sub-tree layout (r2/r3, intake)
        and the flat ``atmos_gr025_2D_*.parq`` batched layout.
        """
        return (directory / "atmos").is_dir() or bool(
            list(directory.glob("atmos_gr025_2D_*.parq"))
        )

    def _batched_store_path(self, base: Path, store_type: str) -> Path:
        """Resolve a flat-layout ('batched') parquet store file.

        The average-type 2-D atmos fields are daily-only at gr025 in this
        layout; the monthly-average name is tried first for forward
        compatibility, then the daily-average store (which the loader
        resamples to monthly).
        """
        gr = "atmos_gr025_2D"
        if store_type == "atmos2d":
            return self._pick_store_file(
                base, [f"{gr}_monthly_avg.parq", f"{gr}_daily_avg.parq"],
                f"{gr}_*avg.parq",
            )
        if store_type == "atmos2d_daily_avg":
            return self._pick_store_file(
                base, [f"{gr}_daily_avg.parq"], f"{gr}_daily_avg.parq",
            )
        if store_type == "atmos2d_daily_min":
            return self._pick_store_file(
                base, [f"{gr}_daily_min.parq"], f"{gr}_daily_min.parq",
            )
        if store_type == "atmos2d_daily_max":
            return self._pick_store_file(
                base, [f"{gr}_daily_max.parq"], f"{gr}_daily_max.parq",
            )
        if store_type == "atmos3d":
            return self._pick_store_file(
                base, ["atmos_gr025_3D_monthly_avg.parq",
                       "atmos_gr025_3D_daily_avg.parq"],
                "atmos_gr025_3D_*avg.parq",
            )
        raise FileNotFoundError(
            f"store_type {store_type!r} not available in batched layout at {base}"
        )

    @staticmethod
    def _pick_store_file(directory: Path, candidates: list[str],
                         glob_pattern: str) -> Path:
        """Resolve a parquet store file tolerant of naming conventions.

        Tries each explicit *candidate* filename in *directory* first (the
        ``…_0.25deg_atmos_…`` kerchunk convention used by the r2/r3 stores),
        then falls back to *glob_pattern* to accommodate the intake-catalogue
        layout (e.g. ``2D_monthly_avg.parq``).  Raises ``FileNotFoundError``
        if nothing matches.
        """
        for name in candidates:
            p = directory / name
            if p.exists():
                return p
        # ``*_slk.parq`` are tape/HSM sidecar reference stores — never the
        # primary disk store — so exclude them from the glob fallback.
        matches = [
            m for m in sorted(directory.glob(glob_pattern))
            if not m.name.endswith("_slk.parq")
        ]
        if matches:
            return matches[0]
        raise FileNotFoundError(
            f"No kerchunk store matching {candidates} or {glob_pattern!r} "
            f"in {directory}"
        )

    # ------------------------------------------------------------------
    # Grid reshaping helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_submonthly(ds: xr.Dataset) -> bool:
        """True if the dataset's time axis has sub-monthly (e.g. daily) cadence.

        Uses the median spacing between the first few timestamps so the check
        is cheap and independent of the store filename.  Monthly stores
        (~28–31 day spacing) return False; daily stores (~1 day) return True.
        """
        if "time" not in ds.dims and "time" not in ds.coords:
            return False
        t = np.asarray(ds["time"].values)
        if t.size < 2:
            return False
        deltas = np.diff(t[: min(t.size, 8)])
        try:
            med_days = float(np.median(deltas) / np.timedelta64(1, "D"))
        except (TypeError, ValueError):
            # Non-datetime (e.g. cftime) — fall back to treating as monthly.
            return False
        return med_days < 20.0

    @staticmethod
    def _reconstruct_gr025_flat(n_value: int) -> tuple[np.ndarray, np.ndarray]:
        """Rebuild the flat (lat, lon) coordinate arrays for the gr025 grid.

        Used when a reference store omits ``lat``/``lon`` (the batched
        layout).  Returns row-major north-first arrays matching the stored
        ``value`` ordering: lat 90→-90 repeated per row; lon per row
        0→179.75 then -180→-0.25.  Raises ``ValueError`` if *n_value* is not
        the expected 721×1440.
        """
        if n_value != _GR025_NLAT * _GR025_NLON:
            raise ValueError(
                f"Cannot reconstruct gr025 grid: value dim {n_value} "
                f"!= {_GR025_NLAT}×{_GR025_NLON}"
            )
        lat_row = 90.0 - 0.25 * np.arange(_GR025_NLAT)
        lon_row = ((0.25 * np.arange(_GR025_NLON) + 180.0) % 360.0) - 180.0
        lat_flat = np.repeat(lat_row, _GR025_NLON)
        lon_flat = np.tile(lon_row, _GR025_NLAT)
        return lat_flat, lon_flat

    def _atmos_flat_coords(self, ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
        """Return flat ``(lat, lon)`` arrays for an atmos store.

        Uses the store's own ``lat``/``lon`` when present, otherwise
        reconstructs the standard gr025 grid from the ``value`` dim length.
        """
        if "lat" in ds and "lon" in ds:
            return ds["lat"].values, ds["lon"].values
        n_value = int(ds.sizes["value"])
        return self._reconstruct_gr025_flat(n_value)

    def _load_atmos2d_flat_lazy(
        self,
        model: str,
        variable: str,
        kname: str,
        scale: float,
        store_type: str,
        *,
        resample_monthly: bool = False,
    ) -> xr.DataArray:
        """Lazily load a flat ``(time, value)`` atmos-2D field to (time, lat, lon).

        Keeps the array dask-backed throughout (no ``.values``) so daily
        full-period stores are never materialised.  Grid coordinates come
        from the store or are reconstructed (batched layout).  When
        *resample_monthly* is True the daily series is averaged to monthly
        means — used for the batched gr025 average store, whose radiation
        fields are published daily only.
        """
        import dask.array as dsa

        ds = self._open_store(model, store_type)
        raw = ds[kname]

        lat_flat, lon_flat = self._atmos_flat_coords(ds)
        n_lat, n_lon = self._detect_grid_shape(lat_flat)
        lat_1d = lat_flat.reshape(n_lat, n_lon)[:, 0]
        lon_1d = lon_flat.reshape(n_lat, n_lon)[0, :]
        lon_1d = np.where(lon_1d < 0, lon_1d + 360.0, lon_1d)
        lat_sort = np.argsort(lat_1d)
        lon_sort = np.argsort(lon_1d)
        lat_1d = lat_1d[lat_sort]
        lon_1d = lon_1d[lon_sort]

        data = raw.data.astype(np.float32)  # stays lazy
        data = dsa.where(data == _ATMOS_FILL_VALUE, np.nan, data)
        if scale != 1.0:
            data = data * np.float32(scale)

        n_time = data.shape[0]
        data = data.reshape(n_time, n_lat, n_lon)
        data = data[:, lat_sort, :][:, :, lon_sort]

        da = xr.DataArray(
            data,
            dims=["time", "lat", "lon"],
            coords={"time": ds["time"].values, "lat": lat_1d, "lon": lon_1d},
            name=variable,
            attrs={"units": raw.attrs.get("units", ""), "long_name": variable},
        )
        if resample_monthly:
            da = da.resample(time="MS").mean(skipna=True)
        return da

    @staticmethod
    def _detect_grid_shape(lat_flat: np.ndarray) -> tuple[int, int]:
        """Infer (n_lat, n_lon) from the flat latitude coordinate array.

        The IFS atmos grid is stored row-major (north-first): the same
        latitude value repeats n_lon times before the next row begins.
        We detect n_lon as the first index where the lat value changes,
        then derive n_lat from total cell count.
        """
        n_total = len(lat_flat)
        first_lat = lat_flat[0]
        change_idx = np.argmax(lat_flat != first_lat)
        # argmax returns 0 if no change found (all same lat) — guard against that
        n_lon = int(change_idx) if change_idx > 0 else n_total
        n_lat = n_total // n_lon
        return n_lat, n_lon

    def _get_atmos_grid(self, model: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (lon_1d, lat_1d) for the atmos grid of *model*."""
        if model in self._grid_cache:
            return self._grid_cache[model]

        mc = self._config.model_configs.get(model)
        if mc and mc.data_source_type == "kerchunk_native":
            candidate_stores = ("atmos2d_native_daily_min", "atmos2d_native_daily_max")
        else:
            candidate_stores = ("atmos2d", "atmos2d_daily_min", "atmos2d_daily_max")
        for store_type in candidate_stores:
            try:
                ds = self._open_store(model, store_type)
                break
            except FileNotFoundError:
                continue
        else:
            raise FileNotFoundError(
                f"No atmos store found for {model!r} to derive grid coordinates"
            )
        lat_flat, lon_flat = self._atmos_flat_coords(ds)

        n_lat, n_lon = self._detect_grid_shape(lat_flat)
        lat_2d = lat_flat.reshape(n_lat, n_lon)
        lon_2d = lon_flat.reshape(n_lat, n_lon)
        lat_1d = lat_2d[:, 0]
        lon_1d = lon_2d[0, :]

        # Normalise lon to 0–360
        lon_1d = np.where(lon_1d < 0, lon_1d + 360.0, lon_1d)

        # Sort lat ascending (-90 → 90)
        lat_sort = np.argsort(lat_1d)
        lat_1d = lat_1d[lat_sort]
        # Sort lon ascending (0 → 359.75)
        lon_sort = np.argsort(lon_1d)
        lon_1d = lon_1d[lon_sort]

        self._grid_cache[model] = (lon_1d, lat_1d)
        return lon_1d, lat_1d

    def _reshape_atmos_flat(
        self,
        data: np.ndarray,
        ds: xr.Dataset,
        has_level: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reshape flat spatial dim to proper (lat, lon) grid.

        Returns ``(lat_1d, lon_1d, data_nd)`` where the spatial axes are
        sorted to ascending lat (-90→90) and lon (0→360).

        Parameters
        ----------
        data : np.ndarray
            Raw array from the store.
            Shape ``(time, value)`` for 2-D or ``(time, level, value)`` for 3-D.
        has_level : bool
            True for 3-D pressure-level data.
        """
        lat_flat = ds["lat"].values
        lon_flat = ds["lon"].values
        n_lat, n_lon = self._detect_grid_shape(lat_flat)

        lat_2d = lat_flat.reshape(n_lat, n_lon)
        lon_2d = lon_flat.reshape(n_lat, n_lon)
        lat_1d = lat_2d[:, 0]
        lon_1d = lon_2d[0, :]
        lon_1d = np.where(lon_1d < 0, lon_1d + 360.0, lon_1d)

        # Argsort for ascending lat and lon
        lat_sort = np.argsort(lat_1d)
        lon_sort = np.argsort(lon_1d)
        lat_1d = lat_1d[lat_sort]
        lon_1d = lon_1d[lon_sort]

        if has_level:
            n_time, n_lev, _ = data.shape
            data = data.reshape(n_time, n_lev, n_lat, n_lon)
            data = data[:, :, lat_sort, :][:, :, :, lon_sort]
        else:
            n_time, _ = data.shape
            data = data.reshape(n_time, n_lat, n_lon)
            data = data[:, lat_sort, :][:, :, lon_sort]

        return lat_1d, lon_1d, data
