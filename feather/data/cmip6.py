# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""CMIP6 data loader for multi-model mean comparisons.

Loads CMIP6 historical data from per-variable zarr files, regrids to a
common regular grid using nereus RegridInterpolator, and computes
multi-model mean (MMM) fields.

Design principles:
- Per-variable zarr loading (no intake at load time) — avoids staggered-grid conflicts
- Models missing variables are silently skipped (load_var returns None)
- Uses nereus RegridInterpolator (KDTree NN + influence radius) for MMM regridding
- Calendar normalization inside load_var before time slicing
- Two ensemble modes: "one_per_model" and "all_members"
"""

import logging
import os
from pathlib import Path

import nereus as nr
import numpy as np
import pandas as pd
import xarray as xr

from feather import provenance
from feather.data.variables import VARIABLE_REGISTRY, get_var

logger = logging.getLogger(__name__)

#: Depth dimension names of the CMIP6/HighResMIP ocean stores.
_DEPTH_DIMS = ("lev", "depth", "deptht", "olevel")


class CMIP6Loader:
    """Load CMIP6 data and compute multi-model mean on a common grid."""

    def __init__(self, config, cmip6_cfg: dict | None = None):
        """Initialize from a FeatherConfig (or an explicit benchmark config).

        Parameters
        ----------
        config : FeatherConfig
            Pipeline config (used for fallbacks).
        cmip6_cfg : dict, optional
            Benchmark/CMIP6 config block.  Defaults to ``config.cmip6``.
            May carry ``zarr_dir`` (explicit cache dir), ``experiment``,
            ``models`` (a dict, or the string ``"auto"`` to discover models
            from the zarr cache), ``label`` and ``color``.
        """
        self._cfg = cmip6_cfg if cmip6_cfg is not None else config.cmip6
        self._zarr_dir = self._resolve_zarr_dir()
        self._area_cache: dict[str, xr.DataArray] = {}
        self._interp_cache: dict[str, nr.RegridInterpolator] = {}
        self._auto_models: dict | None = None

    # ── Properties ────────────────────────────────────────────────────

    @property
    def label(self) -> str:
        """Display label for this benchmark (e.g. ``'CMIP6 MMM'``)."""
        return self._cfg.get("label", "CMIP6 MMM")

    @property
    def color(self):
        """Plot color for this benchmark (or None to use the default)."""
        return self._cfg.get("color")

    @property
    def models(self) -> dict:
        """Configured models dict.

        When ``models: auto`` is set, models are discovered from the zarr
        cache (one variant per model) and cached for the loader's lifetime.
        """
        configured = self._cfg.get("models", {})
        if configured == "auto":
            if self._auto_models is None:
                self._auto_models = self._discover_models_from_zarr()
            return self._auto_models
        return configured if isinstance(configured, dict) else {}

    @property
    def zarr_dir(self) -> str:
        """Directory containing per-variable zarr stores."""
        return self._zarr_dir

    # ── Public API ────────────────────────────────────────────────────

    def load_var(
        self,
        cmip6_var: str,
        model: str,
        *,
        variant: str | None = None,
        table: str | None = None,
        period: tuple[str, str] | None = None,
        season: str | None = None,
        time_mean: bool = True,
        require_full_coverage: bool = False,
        surface: bool = False,
    ) -> xr.DataArray | None:
        """Load a single CMIP6 variable for one model+variant.

        Parameters
        ----------
        cmip6_var : str
            CMIP6 variable name (e.g. "tas").
        model : str
            CMIP6 model name (e.g. "MIROC6").
        variant : str, optional
            Variant label. If None, uses first configured variant.
        table : str, optional
            CMIP6 table (e.g. "Amon"). If None, inferred from registry.
        period : tuple of str, optional
            (start, end) date strings for time slicing (e.g. ("1990-01", "2010-12")).
        season : str, optional
            Season filter ("DJF", "MAM", "JJA", "SON").
        time_mean : bool
            If True (default), return time-mean 2D field. If False, return
            the full time series after period/season filtering.
        require_full_coverage : bool
            If True and *period* is given, return ``None`` unless the model's
            time series spans the entire requested period (first year at or
            before ``period[0]`` and last year at or after ``period[1]``).
            Used by the multi-model mean so partial-coverage models do not
            bias the ensemble. Default False (individual loads keep whatever
            overlap exists).
        surface : bool
            If True, keep only the shallowest level of a full-depth ocean
            field.  Selected before anything is computed, so the other
            levels never have to fit in memory.

        Returns
        -------
        xr.DataArray or None
            Time-mean 2D field (or full time series if ``time_mean=False``),
            or None if data not found (or coverage incomplete when
            ``require_full_coverage=True``).
        """
        if variant is None:
            model_cfg = self.models.get(model, {})
            variants = self._get_variants(model_cfg)
            if not variants:
                logger.warning("No variants configured for model %s", model)
                self._record_member(cmip6_var, model, None, "no_variant_configured")
                return None
            variant = variants[0]

        if table is None:
            table = self._infer_table(cmip6_var)

        da = self._open_stitched(cmip6_var, model, variant, table)
        if da is None:
            self._record_member(cmip6_var, model, variant, "no_store", table=table)
            return None
        if surface:
            da = self._shallowest_level(da)
        coverage = (provenance.time_coverage(da)
                    if provenance.current_run() is not None else {})

        # Reject partial-coverage members before slicing (e.g. a model whose
        # data starts in 2001 cannot enter a 1980–2014 ensemble mean).
        if (
            require_full_coverage
            and period is not None
            and "time" in da.dims
            and not self._covers_period(da, period)
        ):
            logger.info(
                "Skipping %s/%s — does not cover full period %s–%s",
                model, cmip6_var, period[0], period[1],
            )
            self._record_member(cmip6_var, model, variant, "partial_coverage",
                                table=table, period=list(period), **coverage)
            return None

        # Normalize time coordinate
        if "time" in da.dims:
            # Period filtering
            if period is not None:
                start, end = period
                da = da.sel(time=slice(start, end))

            # Season filtering
            if season is not None:
                da = da.sel(time=da["time.season"] == season)

            if da.sizes.get("time", 0) == 0:
                logger.debug("No timesteps after filtering for %s/%s", model, cmip6_var)
                self._record_member(cmip6_var, model, variant, "no_timesteps_in_period",
                                    table=table, period=list(period) if period else None,
                                    season=season, **coverage)
                return None

            # Normalize siconc
            if cmip6_var == "siconc":
                da = self._normalise_siconc(da)

            # Time mean (skip if caller wants the full time series)
            if time_mean:
                da = da.mean("time")
        else:
            # No time dimension — static field
            if cmip6_var == "siconc":
                da = self._normalise_siconc(da)

        # Drop members on unstructured/reduced grids (a single non-time
        # spatial dimension that is not lat/lon, e.g. ICON's ``ncells``/``i``).
        # The global-mean and regrid machinery expect rectilinear or
        # curvilinear (2-D) lat/lon, so these cannot be used for the MMM.
        if not self._is_griddable(da):
            logger.warning(
                "Skipping %s/%s — unstructured grid (dims %s) not supported",
                model, cmip6_var, tuple(da.dims),
            )
            self._record_member(cmip6_var, model, variant, "unstructured_grid",
                                table=table, dims=list(da.dims))
            return None

        self._record_member(cmip6_var, model, variant, None, table=table,
                            **coverage)
        return da.compute()

    @staticmethod
    def _shallowest_level(da: xr.DataArray) -> xr.DataArray:
        """Select the level closest to the surface (no-op without depth)."""
        depth = next((d for d in da.dims if str(d).lower() in _DEPTH_DIMS), None)
        if depth is None:
            return da
        index = 0
        if depth in da.coords:
            index = int(np.argmin(np.abs(da[depth].values)))
        return da.isel({depth: index}, drop=True)

    def _record_member(
        self, cmip6_var: str, model: str, variant: str | None,
        excluded: str | None, **fields,
    ) -> None:
        """Provenance record of one benchmark member's selection verdict.

        ``excluded`` is the reason a member was dropped, or ``None`` when it
        was used.  Figure sidecars collapse these into one ``benchmark``
        summary per benchmark and variable.
        """
        if provenance.current_run() is None:
            return
        stores = []
        if variant is not None and fields.get("table"):
            for exp in self._get_experiments():
                path = self._zarr_path(model, variant, fields["table"],
                                       cmip6_var, experiment=exp)
                if os.path.exists(path):
                    stores.append(path)
        provenance.emit(
            "benchmark_member", benchmark=self.label, variable=cmip6_var,
            model=model, variant=variant,
            status="excluded" if excluded else "used", reason=excluded,
            stores=stores or None,
            **{k: v for k, v in fields.items() if v is not None},
        )

    @staticmethod
    def _covers_period(da: xr.DataArray, period: tuple[str, str]) -> bool:
        """True when *da*'s time axis spans the whole requested *period*.

        Compares calendar years only: the first available year must be at or
        before ``period[0]`` and the last at or after ``period[1]``. Works for
        both ``cftime`` objects (non-standard calendars) and ``datetime64``.
        Returns True when there is nothing to check (no time dim / empty).
        """
        if "time" not in da.dims or da.sizes.get("time", 0) == 0:
            return True

        def _year(t) -> int:
            if hasattr(t, "year"):
                return int(t.year)
            return int(str(t)[:4])

        times = da["time"].values
        first_year = _year(np.min(times))
        last_year = _year(np.max(times))
        start_year = int(str(period[0])[:4])
        end_year = int(str(period[1])[:4])
        return first_year <= start_year and last_year >= end_year

    @staticmethod
    def _is_griddable(da: xr.DataArray) -> bool:
        """True when *da* has lat/lon dims/coords usable for regridding.

        Accepts:
        - rectilinear (≥2 spatial dims, or a single lat/lon-named dim);
        - curvilinear (2-D lat/lon coordinates, e.g. ORCA ``nav_lat``);
        - unstructured grids carrying 1-D lat/lon cell-centre coordinates on
          their single spatial dim (e.g. ICON's triangular ``i``/``ncells``).
          ``nereus.regrid`` treats these as scattered points, exactly like the
          HEALPix data the rest of feather already regrids.

        Rejects fields whose only spatial dimension is a bare index with no
        lat/lon coordinates (reduced Gaussian / truly unstructured-without-coords).
        """
        lat_names = {"lat", "latitude", "nav_lat", "y"}
        lon_names = {"lon", "longitude", "nav_lon", "x"}
        spatial_dims = [d for d in da.dims if d != "time"]
        if len(spatial_dims) >= 2:
            return True
        # Single (or zero) spatial dim: OK if it is itself a lat/lon axis.
        if any(str(d).lower() in lat_names | lon_names for d in spatial_dims):
            return True
        # Curvilinear collapsed onto an index dim but with 2-D lat/lon coords.
        has_lat_2d = any(str(c).lower() in lat_names and da[c].ndim >= 2
                         for c in da.coords)
        has_lon_2d = any(str(c).lower() in lon_names and da[c].ndim >= 2
                         for c in da.coords)
        if has_lat_2d and has_lon_2d:
            return True
        # Unstructured grid with 1-D lat/lon coords on the lone spatial dim.
        if len(spatial_dims) == 1:
            sdim = spatial_dims[0]
            has_lat_1d = any(str(c).lower() in lat_names and da[c].dims == (sdim,)
                             for c in da.coords)
            has_lon_1d = any(str(c).lower() in lon_names and da[c].dims == (sdim,)
                             for c in da.coords)
            if has_lat_1d and has_lon_1d:
                return True
        return False

    def load_var_for_model_var(
        self,
        model_var: str,
        model: str,
        **kwargs,
    ) -> xr.DataArray | None:
        """Load CMIP6 data mapped from a feather model variable name.

        Maps e.g. "tas" (or legacy "avg_2t") -> CMIP6 "tas" / "Amon"
        via VARIABLE_REGISTRY.

        Parameters
        ----------
        model_var : str
            Feather variable name (CMOR or DestinE, e.g. "tas").
        model : str
            CMIP6 model name.
        **kwargs
            Passed to :meth:`load_var` (variant, period, season, surface).

        Returns
        -------
        xr.DataArray or None
        """
        try:
            vinfo = get_var(model_var)
        except KeyError:
            return None
        if not vinfo.cmip6_variable:
            return None
        return self.load_var(
            vinfo.cmip6_variable,
            model,
            table=vinfo.cmip6_table or None,
            **kwargs,
        )

    def load_multi_model_mean(
        self,
        cmip6_var: str,
        *,
        table: str | None = None,
        period: tuple[str, str] | None = None,
        season: str | None = None,
        ensemble_mode: str | None = None,
    ) -> tuple[xr.DataArray | None, dict]:
        """Compute multi-model mean on a common regular grid.

        Each member is loaded on its native grid, regridded to a common
        lat/lon grid via ``nereus.regrid()`` (KDTree NN with influence
        radius masking), then averaged.

        Parameters
        ----------
        cmip6_var : str
            CMIP6 variable name.
        table : str, optional
            CMIP6 table. If None, inferred.
        period : tuple of str, optional
            (start, end) for time slicing.
        season : str, optional
            Season filter.
        ensemble_mode : str, optional
            "one_per_model" or "all_members". Overrides config default.

        Returns
        -------
        (mmm, info) : tuple
            mmm: DataArray on common grid, or None if no data.
            info: dict with n_members, models_used, models_skipped.
        """
        if table is None:
            table = self._infer_table(cmip6_var)

        member_pairs = self._get_member_pairs(ensemble_mode)
        logger.info(
            "Computing CMIP6 MMM for %s (%s) — %d members",
            cmip6_var, table, len(member_pairs),
        )

        resolution = self._cfg.get("regrid_resolution", 1.0)
        influence_radius = self._cfg.get("influence_radius", 80_000.0)
        # Only average models that cover the full analysis period (default on;
        # opt out with ``require_full_coverage: false`` in the benchmark config).
        require_full_coverage = self._cfg.get("require_full_coverage", True)

        regridded_fields = []
        models_used = []
        models_skipped = []

        for model, variant in member_pairs:
            member_label = f"{model}/{variant}"

            da = self.load_var(
                cmip6_var, model,
                variant=variant, table=table,
                period=period, season=season,
                require_full_coverage=require_full_coverage,
            )
            if da is None:
                models_skipped.append(member_label)
                continue

            # Find lat/lon
            try:
                lat, lon = self._find_lat_lon(da)
            except ValueError as e:
                logger.warning("Cannot find lat/lon for %s: %s", member_label, e)
                self._record_member(cmip6_var, model, variant, "no_lat_lon",
                                    table=table)
                models_skipped.append(member_label)
                continue

            # For regular grids (1D lat + 1D lon), meshgrid to scattered.
            # Detect a regular grid by data size (n_lat × n_lon), not by
            # n_lat != n_lon — the latter misclassifies square grids (e.g.
            # 96×96) as already-scattered, leaving 1D coords against the
            # raveled 2D field.
            if (lat.ndim == 1 and lon.ndim == 1
                    and da.values.size == len(lat) * len(lon)):
                lon_2d, lat_2d = np.meshgrid(lon, lat)
                lon_flat = lon_2d.ravel()
                lat_flat = lat_2d.ravel()
            else:
                lon_flat = lon.ravel()
                lat_flat = lat.ravel()

            # Cache interpolator per model+grid (persists across calls)
            cache_key = f"{model}_{table}_{resolution}_{len(lon_flat)}"
            if cache_key not in self._interp_cache:
                logger.info("  Regridding %s (building interpolator)", member_label)
                regridded, interpolator = nr.regrid(
                    da.values.ravel(),
                    lon=lon_flat, lat=lat_flat,
                    resolution=resolution,
                    influence_radius=influence_radius,
                    lon_bounds=(0.0, 360.0),
                    as_xarray=True,
                )
                self._interp_cache[cache_key] = interpolator
            else:
                logger.info("  Regridding %s (cached interpolator)", member_label)
                interpolator = self._interp_cache[cache_key]
                regridded_np = interpolator(da.values.ravel())
                regridded = xr.DataArray(
                    regridded_np, dims=("lat", "lon"),
                    coords={
                        "lat": interpolator.target_lat[:, 0],
                        "lon": interpolator.target_lon[0, :],
                    },
                )
            regridded_fields.append(regridded)
            models_used.append(member_label)

        info = {
            "n_members": len(models_used),
            "models_used": models_used,
            "models_skipped": models_skipped,
        }

        if not regridded_fields:
            logger.info("  No CMIP6 data available for %s", cmip6_var)
            return None, info

        stacked = xr.concat(regridded_fields, dim="member")
        mmm = stacked.mean("member")
        logger.info(
            "  CMIP6 MMM computed: %d members used, %d skipped",
            len(models_used), len(models_skipped),
        )

        return mmm, info

    def load_mmm_for_model_var(
        self,
        model_var: str,
        **kwargs,
    ) -> tuple[xr.DataArray | None, dict]:
        """Convenience: load MMM mapped from a feather variable name.

        Parameters
        ----------
        model_var : str
            Feather variable name (CMOR or DestinE, e.g. "tas").
        **kwargs
            Passed to :meth:`load_multi_model_mean`.

        Returns
        -------
        (mmm, info) : tuple
        """
        try:
            vinfo = get_var(model_var)
        except KeyError:
            return None, {"n_members": 0, "models_used": [], "models_skipped": []}
        if not vinfo.cmip6_variable:
            return None, {"n_members": 0, "models_used": [], "models_skipped": []}
        return self.load_multi_model_mean(
            vinfo.cmip6_variable,
            table=vinfo.cmip6_table or None,
            **kwargs,
        )

    def load_area(
        self,
        model: str,
        variant: str | None = None,
        table: str = "Amon",
    ) -> xr.DataArray | None:
        """Load areacella / areacello weights for a model.

        Parameters
        ----------
        model : str
            CMIP6 model name.
        variant : str, optional
            Variant label. If None, uses first configured variant.
        table : str
            "Amon" (atmosphere) → areacella, "Omon"/"SImon" (ocean) → areacello.

        Returns
        -------
        xr.DataArray or None
        """
        if variant is None:
            model_cfg = self.models.get(model, {})
            variants = self._get_variants(model_cfg)
            if not variants:
                return None
            variant = variants[0]

        cache_key = f"{model}_{variant}_{table}"
        if cache_key in self._area_cache:
            return self._area_cache[cache_key]

        zarr_path = self._area_zarr_path(model, variant, table)
        if not os.path.exists(zarr_path):
            logger.debug("Area zarr not found: %s", zarr_path)
            self._area_cache[cache_key] = None
            return None

        ds = self._open_zarr_robust(zarr_path)
        if ds is None:
            self._area_cache[cache_key] = None
            return None

        # Find the area variable
        for var_name in ("areacella", "areacello"):
            if var_name in ds.data_vars:
                area = ds[var_name].compute()
                self._area_cache[cache_key] = area
                return area

        self._area_cache[cache_key] = None
        return None

    def get_member_pairs(
        self, ensemble_mode: str | None = None,
    ) -> list[tuple[str, str]]:
        """Public API: list of (model, variant) tuples.

        Parameters
        ----------
        ensemble_mode : str, optional
            "one_per_model" or "all_members". If None, uses config default.
        """
        return self._get_member_pairs(ensemble_mode)

    def available_models(
        self,
        cmip6_var: str,
        table: str | None = None,
    ) -> list[str]:
        """List models that have zarr data for a given variable.

        Parameters
        ----------
        cmip6_var : str
            CMIP6 variable name.
        table : str, optional
            CMIP6 table. If None, inferred.

        Returns
        -------
        list of str
            Model names with data on disk.
        """
        if table is None:
            table = self._infer_table(cmip6_var)

        result = []
        for model in self.models:
            model_cfg = self.models[model]
            variants = self._get_variants(model_cfg)
            if not variants:
                continue
            zarr_path = self._zarr_path(model, variants[0], table, cmip6_var)
            if os.path.exists(zarr_path):
                result.append(model)
        return result

    def available_members(
        self,
        cmip6_var: str,
        table: str | None = None,
    ) -> list[tuple[str, str]]:
        """List all (model, variant) pairs with data for a variable.

        Parameters
        ----------
        cmip6_var : str
            CMIP6 variable name.
        table : str, optional
            CMIP6 table. If None, inferred.

        Returns
        -------
        list of (model, variant) tuples
        """
        if table is None:
            table = self._infer_table(cmip6_var)

        result = []
        for model in self.models:
            model_cfg = self.models[model]
            for variant in self._get_variants(model_cfg):
                zarr_path = self._zarr_path(model, variant, table, cmip6_var)
                if os.path.exists(zarr_path):
                    result.append((model, variant))
        return result

    def available_models_for_model_var(self, model_var: str) -> list[str]:
        """Convenience: available models mapped from a feather variable name."""
        try:
            vinfo = get_var(model_var)
        except KeyError:
            return []
        if not vinfo.cmip6_variable:
            return []
        return self.available_models(
            vinfo.cmip6_variable,
            table=vinfo.cmip6_table or None,
        )

    # ── Private helpers ───────────────────────────────────────────────

    def _resolve_zarr_dir(self) -> str:
        """Derive zarr directory.

        Prefers an explicit ``zarr_dir`` (benchmark cache), then falls back
        to deriving it from ``catalog_path``.
        """
        explicit = self._cfg.get("zarr_dir", "")
        if explicit:
            return str(explicit)

        catalog_path = self._cfg.get("catalog_path", "")
        if not catalog_path:
            return ""

        # Try to extract from catalog YAML
        try:
            import yaml

            with open(catalog_path) as f:
                cat_data = yaml.safe_load(f)
            for source in cat_data.get("sources", {}).values():
                urlpath = source.get("args", {}).get("urlpath", "")
                if isinstance(urlpath, list):
                    urlpath = urlpath[0] if urlpath else ""
                if urlpath and urlpath.endswith(".zarr"):
                    return str(Path(urlpath).parent)
        except Exception:
            pass

        # Fallback: sibling "zarr" directory
        return str(Path(catalog_path).parent / "zarr")

    def _discover_models_from_zarr(self) -> dict:
        """Discover ``{model: {"variant": variant}}`` from the zarr cache.

        Scans ``{zarr_dir}/{model}_{experiment}_{variant}_{table}_{var}.zarr``
        for the first configured experiment, taking one variant per model
        (the lowest, matching the converter's member preference).  CMIP6
        ``source_id`` / ``experiment_id`` never contain underscores, so the
        filename splits unambiguously on ``_``.
        """
        import re
        from pathlib import Path

        if not self._zarr_dir or not os.path.isdir(self._zarr_dir):
            logger.warning("Zarr dir not found for auto-discovery: %s",
                           self._zarr_dir)
            return {}

        experiment = self._get_experiments()[0]
        pattern = re.compile(
            rf"^(?P<model>.+?)_{re.escape(experiment)}_"
            r"(?P<variant>[^_]+)_(?P<table>[^_]+)_(?P<var>.+)\.zarr$"
        )
        found: dict[str, set[str]] = {}
        for entry in sorted(Path(self._zarr_dir).glob(f"*_{experiment}_*.zarr")):
            m = pattern.match(entry.name)
            if not m:
                continue
            found.setdefault(m.group("model"), set()).add(m.group("variant"))

        models = {}
        for model, variants in sorted(found.items()):
            models[model] = {"variant": sorted(variants)[0]}
        logger.info("Auto-discovered %d benchmark models for %s from %s",
                    len(models), experiment, self._zarr_dir)
        return models

    def _zarr_path(
        self, model: str, variant: str, table: str, var: str,
        experiment: str = "historical",
    ) -> str:
        """Build path to a per-variable zarr store.

        Format: {zarr_dir}/{Model}_{experiment}_{variant}_{table}_{var}.zarr
        """
        return (
            f"{self._zarr_dir}/{model}_{experiment}_{variant}_{table}_{var}.zarr"
        )

    @staticmethod
    def _open_zarr_robust(zarr_path: str) -> xr.Dataset | None:
        """Open a zarr store, tolerating missing consolidated metadata.

        Tries ``consolidated=True`` first (fast path), then falls back to
        ``consolidated=False`` for stores written without consolidated
        metadata (common with zarr v3).  Returns ``None`` on failure.
        """
        for consolidated in (True, False):
            try:
                return xr.open_zarr(zarr_path, consolidated=consolidated)
            except Exception:  # noqa: BLE001
                continue
        logger.warning("Failed to open zarr %s (consolidated and plain)",
                       zarr_path)
        return None

    def _get_experiments(self) -> list[str]:
        """Ordered list of CMIP6 experiments to stitch along time.

        Set via ``cmip6.experiments`` (e.g. ``["historical", "ssp370"]``).
        Defaults to ``["historical"]`` for backward compatibility.
        """
        exps = self._cfg.get("experiments")
        if exps:
            return [str(e) for e in exps]
        single = self._cfg.get("experiment")
        if single:
            return [str(single)]
        return ["historical"]

    @staticmethod
    def _space_sizes(da: xr.DataArray) -> dict[str, int]:
        """Sizes of all dimensions except time."""
        return {str(d): n for d, n in da.sizes.items() if d != "time"}

    @classmethod
    def _same_grid(cls, a: xr.DataArray, b: xr.DataArray) -> bool:
        """True when two segments share their non-time dimensions and sizes."""
        return cls._space_sizes(a) == cls._space_sizes(b)

    def _open_stitched(
        self, cmip6_var: str, model: str, variant: str, table: str,
    ) -> xr.DataArray | None:
        """Open a variable across all configured experiments, stitched in time.

        Each experiment (e.g. historical, ssp370) is a separate zarr store
        for the same ``variant``. Missing experiments are skipped (a model
        with no ssp370 for the configured variant simply ends at the
        historical period), and so are experiments published on another grid
        than the first one. Surviving segments with a ``time`` dimension are
        time-normalized, concatenated, sorted and de-duplicated. Returns the
        raw (un-sliced) DataArray, or ``None`` if nothing is available.
        """
        segments: list[xr.DataArray] = []
        for experiment in self._get_experiments():
            zarr_path = self._zarr_path(
                model, variant, table, cmip6_var, experiment=experiment,
            )
            if not os.path.exists(zarr_path):
                logger.debug("Zarr not found: %s", zarr_path)
                continue
            ds = self._open_zarr_robust(zarr_path)
            if ds is None:
                continue
            if cmip6_var not in ds.data_vars:
                logger.warning("Variable %s not in %s", cmip6_var, zarr_path)
                continue
            da = ds[cmip6_var]
            if "time" in da.dims:
                da = self._normalize_time(da)
                if da is None:
                    continue
            if segments and not self._same_grid(segments[0], da):
                # Concatenating would broadcast one grid against the other
                # (MIROC-ES2L thetao: 13 TB for the surface level alone).
                logger.warning(
                    "%s/%s: %s is on a different grid (%s) than the preceding "
                    "experiment (%s) - not joined, series ends there",
                    model, cmip6_var, experiment,
                    self._space_sizes(da), self._space_sizes(segments[0]),
                )
                continue
            segments.append(da)

        if not segments:
            return None
        if len(segments) == 1:
            return segments[0]

        # Static (time-less) fields: take the first available segment.
        if "time" not in segments[0].dims:
            return segments[0]

        combined = xr.concat(segments, dim="time")
        combined = combined.sortby("time")
        _, keep = np.unique(combined["time"].values, return_index=True)
        if keep.size != combined.sizes["time"]:
            combined = combined.isel(time=np.sort(keep))
        return combined

    def _area_zarr_path(
        self, model: str, variant: str, table: str,
    ) -> str:
        """Build path to an area-weight zarr store.

        Atmosphere tables → areacella (fx), ocean tables → areacello (Ofx).
        The experiment token matches the first configured experiment so
        benchmarks other than ``historical`` (e.g. ``hist-1950``) resolve.
        """
        exp = self._get_experiments()[0]
        if table in ("Omon", "SImon", "Ofx"):
            return f"{self._zarr_dir}/{model}_{exp}_{variant}_Ofx_areacello.zarr"
        return f"{self._zarr_dir}/{model}_{exp}_{variant}_fx_areacella.zarr"

    @staticmethod
    def _get_variants(model_cfg: dict) -> list[str]:
        """Get variant list from a model config entry (backward-compatible).

        Supports both ``variants: [list]`` and legacy ``variant: str`` format.
        """
        if "variants" in model_cfg:
            return list(model_cfg["variants"])
        if "variant" in model_cfg:
            return [model_cfg["variant"]]
        return []

    def _get_member_pairs(
        self, ensemble_mode: str | None = None,
    ) -> list[tuple[str, str]]:
        """Build flat list of (model, variant) pairs based on ensemble mode.

        Parameters
        ----------
        ensemble_mode : str, optional
            "one_per_model" or "all_members". If None, uses config default.
        """
        mode = ensemble_mode or self._cfg.get("ensemble_mode", "one_per_model")
        pairs = []
        for model, model_cfg in self.models.items():
            variants = self._get_variants(model_cfg)
            if mode == "one_per_model":
                if variants:
                    pairs.append((model, variants[0]))
            else:  # all_members
                for v in variants:
                    pairs.append((model, v))
        return pairs

    @staticmethod
    def _normalize_time(da: xr.DataArray) -> xr.DataArray | None:
        """Normalize time coordinate to first-of-month pandas timestamps.

        Different CMIP6 models use different calendars (360_day, noleap,
        standard) with different mid-month day conventions. This converts
        all to a common representation.
        """
        if "time" not in da.dims:
            return da

        try:
            times = da.time.values
            if len(times) == 0:
                return None

            t0 = times[0]
            if hasattr(t0, "year") and not isinstance(t0, (np.datetime64,)):
                # cftime object — extract year/month manually
                new_times = pd.to_datetime([
                    f"{t.year:04d}-{t.month:02d}-01" for t in times
                ])
            else:
                # numpy datetime64 — convert via pandas
                new_times = (
                    pd.to_datetime(times).to_period("M").to_timestamp()
                )

            return da.assign_coords(time=new_times)
        except Exception as e:
            logger.warning("Failed to normalize time coordinate: %s", e)
            return None

    @staticmethod
    def _find_lat_lon(da: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
        """Find latitude and longitude arrays from a DataArray.

        Tries common coordinate naming conventions:
        lat/lon, latitude/longitude, nav_lat/nav_lon.
        """
        # Check coords first, then dims
        for lat_name, lon_name in [
            ("lat", "lon"),
            ("latitude", "longitude"),
            ("nav_lat", "nav_lon"),
        ]:
            if lat_name in da.coords and lon_name in da.coords:
                return (
                    np.asarray(da.coords[lat_name]),
                    np.asarray(da.coords[lon_name]),
                )

        raise ValueError(
            f"Cannot find lat/lon coordinates in {list(da.coords)}."
        )

    @staticmethod
    def _normalise_siconc(da: xr.DataArray) -> xr.DataArray:
        """Normalise sea-ice concentration to 0-1 fraction if stored as %."""
        max_val = float(da.max())
        if max_val > 10.0:
            return da / 100.0
        return da

    @staticmethod
    def _infer_table(cmip6_var: str) -> str:
        """Infer the CMIP6 table from the variable name.

        Checks VARIABLE_REGISTRY first, then uses heuristics.
        """
        # Check registry
        for vinfo in VARIABLE_REGISTRY.values():
            if vinfo.cmip6_variable == cmip6_var and vinfo.cmip6_table:
                return vinfo.cmip6_table

        # Heuristics
        ocean_vars = {"tos", "sos", "zos", "thetao", "so", "mlotst", "msftmz"}
        seaice_vars = {"siconc", "sithick", "sivol", "siarea"}
        if cmip6_var in ocean_vars:
            return "Omon"
        if cmip6_var in seaice_vars:
            return "SImon"
        return "Amon"
