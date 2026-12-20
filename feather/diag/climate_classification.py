# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Köppen–Trewartha (KT14) climate classification diagnostic.

Classifies the monthly climatology of near-surface temperature (``tas``)
and precipitation (``pr``) into the 14 Köppen–Trewartha climate types
(see :mod:`feather.util.koeppen_trewartha`).  The classification is
restricted to **land** using the Berkeley Earth land mask and is computed
on a shared regular lat/lon grid (``nereus.resolution``, default 0.25°) so
that the per-type area fractions are directly comparable across sources.

Sources classified:

- every model in the config (model ``tas`` + ``pr``),
- **ERA5** (``t2m`` + ``tp``),
- **Berkeley Earth HR + MSWEP** (BE-HR temperature + MSWEP precipitation),
- the **EERIE ensemble mean and median** (per-cell mean/median of the model
  ``tas`` and ``pr`` climatologies, then classified),
- the **CMIP6 multi-model mean** (when ``cmip6.enabled``).

Outputs (all in ``{output_dir}/climate_classification/``):

- ``{source}_clim_{period}.nc`` — monthly ``tas`` (°C) and ``pr`` (mm/month)
  climatology per source (global + land-only), on the common grid, for ERA5,
  Berkeley Earth HR, MSWEP, every EERIE model, every CMIP6 model, the EERIE
  ensemble mean/median, and the CMIP6 MMM,
- ``{source}_kt_{period}.nc`` — integer ``kt_code`` field (land only) per
  classified source,
- a CSV of % land area per KT type per source,
- a multi-panel discrete classification map, an ensemble-comparison map, a
  grouped bar chart, and a summary table.
"""

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from feather.diag import _berkeley
from feather.diag.base import DiagnosticBase
from feather.diag.registry import register
from feather.util.koeppen_trewartha import (
    KT_CODES,
    KT_COLORS,
    KT_DESCRIPTIONS,
    KT_LABELS,
    area_percent_by_type,
    classify_kt,
)
from feather.util.spatial import compute_latlon_areas
from feather.diag.netcdf_export import write_netcdf

logger = logging.getLogger(__name__)

# Well-known Levante Berkeley Earth file carrying a 0.25° ``land_mask``.
_BE_LAND_PATHS = [
    Path("/work/bm1344/AWI/OBS/berkeleyearth/zenodo_20428381/Global_TAVG_Gridded_0p25deg.nc"),
    Path("/work/bm1344/AWI/OBS/berkeleyearth/Land_TMIN_Gridded_0p25deg.nc"),
]

_K_TO_C = 273.15
# kg m-2 s-1 → mm/month uses seconds-per-day (days_in_month applied per step)
_SEC_PER_DAY = 86400.0

# Source labels
_ERA5 = "ERA5"
_BE_HR = "Berkeley Earth HR"
_MSWEP = "MSWEP"
_BE_MSWEP = "BE-HR + MSWEP"
_CMIP6_MMM = "CMIP6 MMM"

# Regional target-grid bounds (lon in -180..180 when min < 0).
_REGIONS: dict[str, dict] = {
    "africa": {"lon_bounds": (-26.0, 60.0), "lat_bounds": (-48.0, 44.0)},
}


@register
class KTClimateClassification(DiagnosticBase):
    """Köppen–Trewartha (KT14) land climate classification."""

    name = "climate_classification"
    title = "Köppen–Trewartha Climate Classification"
    domain = "sfc"
    variables = ["tas", "pr"]
    group = "climate_classification"

    def __init__(
        self,
        model_loader,
        obs_loader,
        config,
        *,
        cmip6_loader=None,
        benchmarks: list | None = None,
        experiment: str = "baseline_hist",
        period: tuple[str, str] = ("1990", "2014"),
    ):
        super().__init__(model_loader, obs_loader, config,
                         cmip6_loader=cmip6_loader, benchmarks=benchmarks)
        self.experiment = experiment
        self.period = period
        self._res = float(self.config.nereus.get("resolution", 0.25))
        self._ir = float(self.config.nereus.get("influence_radius", 80_000.0))
        # Region → target-grid bounds.  Global default keeps the historical
        # 0..360 convention; a named region uses its (possibly negative) bounds.
        self._region = str(self.config.project.get("region", "")).lower()
        bounds = _REGIONS.get(self._region)
        if bounds:
            self._lon_bounds = tuple(bounds["lon_bounds"])
            self._lat_bounds = tuple(bounds["lat_bounds"])
        else:
            self._lon_bounds = (0.0, 360.0)
            self._lat_bounds = (-90.0, 90.0)
        # Common target grid (populated on first regrid)
        self._tlat: np.ndarray | None = None
        self._tlon: np.ndarray | None = None
        self._land_mask: xr.DataArray | None = None  # cached once grid is known
        self._reuse_cache: bool = True  # reuse saved NetCDFs when re-plotting

    # ── Paths ─────────────────────────────────────────────────────────

    @property
    def nc_dir(self) -> Path:
        """Directory for per-source KT NetCDF files (outside figures tree)."""
        return Path(self.config.output_dir) / "climate_classification"

    @staticmethod
    def _safe(source: str) -> str:
        s = source.replace("/", "_").replace(" ", "_").replace("+", "")
        return "_".join(filter(None, s.split("_")))

    def _nc_path(self, source: str) -> Path:
        start, end = self.period
        return self.nc_dir / f"{self._safe(source)}_kt_{start}_{end}.nc"

    def _clim_path(self, source: str) -> Path:
        start, end = self.period
        return self.nc_dir / f"{self._safe(source)}_clim_{start}_{end}.nc"

    def _csv_path(self) -> Path:
        start, end = self.period
        return self.nc_dir / f"kt_area_percent_{start}_{end}.csv"

    def _be_land_file(self) -> Path | None:
        cfg = self.config.obs_datasets.get("BERKELEY_EARTH_HR", {})
        path = cfg.get("path", "")
        fname = cfg.get("variables", {}).get("temperature", "")
        if path and fname:
            p = Path(path.replace("{obs_root}", self.config.obs_root)) / fname
            if p.exists():
                return p
        for p in _BE_LAND_PATHS:
            if p.exists():
                return p
        return None

    # ── Orchestration ─────────────────────────────────────────────────

    def run(self, skip_existing: bool = True) -> list[tuple[Path, Path]]:
        logger.info("Running diagnostic: %s", self.name)
        saved: list[tuple[Path, Path]] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)

        fig_ids = [
            "kt_classification_maps",
            "kt_classification_ensemble",
            "kt_area_bar",
            "kt_area_table",
        ]
        if skip_existing and all(self._figure_exists(f) for f in fig_ids):
            logger.info("  All KT figures exist — skipping")
            return saved

        self._reuse_cache = skip_existing
        results = self.compute()
        for fig, meta in self.plot(results):
            saved.append(self._save(fig, meta, meta["figure_id"]))
            plt.close(fig)

        logger.info("Diagnostic %s complete — %d figure(s)", self.name, len(saved))
        return saved

    # ── Compute ────────────────────────────────────────────────────────

    def compute(self) -> dict[str, Any]:
        """Collect per-source climatologies, classify, persist, return results.

        Returns
        -------
        dict with keys:

        - ``codes``     : dict[source → DataArray(lat, lon)] (land-only KT code)
        - ``area_pct``  : dict[source → dict[label → percent]]
        - ``models``    : list[str] — EERIE model sources only
        - ``sources``   : list[str] — classified sources
        - ``ens_mean``/``ens_median`` : DataArray | None — ensemble KT codes
        - ``lat``/``lon``: common grid coordinates
        """
        # Fast path: reuse the saved classification NetCDFs (e.g. when only
        # re-plotting after a figure tweak) instead of recomputing from data.
        if self._reuse_cache:
            cached = self._load_cached_results()
            if cached is not None:
                logger.info(
                    "  Reusing %d cached classification NetCDF(s) — skipping "
                    "recomputation (delete %s to force a full recompute)",
                    len(cached["codes"]), self.nc_dir,
                )
                return cached

        # Regridded monthly climatology per source: tas in °C, pr in cm/month.
        clims_tas: dict[str, xr.DataArray] = {}
        clims_pr: dict[str, xr.DataArray] = {}
        # Sources whose climatology came from a saved NetCDF (not rewritten).
        self._reused_clims: set[str] = set()

        # ── EERIE models (tas + pr) ────────────────────────────────────
        model_sources: list[str] = []
        for model in self.config.models:
            try:
                tmon, pmon = self._cached_clim(model, need=("tas", "pr"))
                if tmon is None:
                    tmon, pmon = self._model_clim(model)
            except (KeyError, FileNotFoundError, ValueError) as exc:
                logger.warning("  %s: skipping — %s", model, exc)
                continue
            clims_tas[model] = tmon
            clims_pr[model] = pmon
            model_sources.append(model)

        # ── ERA5 (tas + pr) ────────────────────────────────────────────
        try:
            t_c, p_c = self._cached_clim(_ERA5, need=("tas", "pr"))
            if t_c is not None:
                clims_tas[_ERA5], clims_pr[_ERA5] = t_c, p_c
            else:
                tas = self._load_obs_var("tas", self.period)
                pr = self._load_obs_var("pr", self.period)
                clims_tas[_ERA5] = self._regrid_monthly(self._clim_tas(tas), self._ir)
                clims_pr[_ERA5] = self._regrid_monthly(self._clim_pr(pr), self._ir)
        except Exception as exc:
            logger.warning("  ERA5: skipping — %s", exc)

        # ── Berkeley Earth HR (tas only) ───────────────────────────────
        try:
            t_c, _ = self._cached_clim(_BE_HR, need=("tas",))
            clims_tas[_BE_HR] = t_c if t_c is not None else self._regrid_monthly(
                self._be_hr_monthly_clim(), self._ir,
            )
        except Exception as exc:
            logger.warning("  Berkeley Earth HR: skipping — %s", exc)

        # ── MSWEP (pr only) ────────────────────────────────────────────
        try:
            _, p_c = self._cached_clim(_MSWEP, need=("pr",))
            if p_c is not None:
                clims_pr[_MSWEP] = p_c
            else:
                pr = self.obs_loader.load_mswep(self.period)
                clims_pr[_MSWEP] = self._regrid_monthly(self._clim_pr(pr), self._ir)
        except Exception as exc:
            logger.warning("  MSWEP: skipping — %s", exc)

        if self._tlat is None:
            logger.warning("KTClimateClassification: no data classified")
            return {"codes": {}, "area_pct": {}, "models": [], "sources": [],
                    "ensembles": {}, "ensemble_codes": {}, "lat": None, "lon": None}

        self.nc_dir.mkdir(parents=True, exist_ok=True)

        # ── CMIP6 members (tas + pr) — save each, accumulate MMM ────────
        cmip6_sum_t = cmip6_sum_p = None
        cmip6_n = 0
        if self._cmip6_source() is not None:
            cmip6_sum_t, cmip6_sum_p, cmip6_n = self._collect_cmip6_clims()

        # ── Per-family ensembles (mean/median of member climatologies) ──
        # Members are grouped by their config `ensemble` label, so a mixed
        # config yields e.g. CORDEX / CMIP5 / CMIP6 ensembles.
        # In per-family mode they are grouped by model family instead and
        # summarised by their mean only (see feather.diag._families).
        groups = self._ensemble_groups(model_sources)

        ensembles: dict[str, dict] = {}        # label → {"mean": name, "median": name}
        ensemble_names: list[str] = []
        for label, members in groups.items():
            if len(members) < 2:
                continue
            stack_t = xr.concat([clims_tas[m] for m in members], dim="member")
            stack_p = xr.concat([clims_pr[m] for m in members], dim="member")
            names = self._ensemble_names(label)
            clims_tas[names["mean"]] = stack_t.mean("member")
            clims_pr[names["mean"]] = stack_p.mean("member")
            if "median" in names:
                clims_tas[names["median"]] = stack_t.median("member")
                clims_pr[names["median"]] = stack_p.median("member")
            ensembles[label] = {**names, "members": members}
            ensemble_names += list(names.values())

        # CMIP6 multi-model mean from the zarr CMIP6 loader (global/legacy path)
        cmip6_members = list(getattr(self, "_cmip6_members", []))
        if cmip6_n > 0:
            clims_tas[_CMIP6_MMM] = cmip6_sum_t / cmip6_n
            clims_pr[_CMIP6_MMM] = cmip6_sum_p / cmip6_n

        # ── Classification (maps/table set) ────────────────────────────
        codes: dict[str, xr.DataArray] = {}
        for src in model_sources:
            codes[src] = self._classify_from(clims_tas[src], clims_pr[src])
        if _ERA5 in clims_tas and _ERA5 in clims_pr:
            codes[_ERA5] = self._classify_from(clims_tas[_ERA5], clims_pr[_ERA5])
        if _BE_HR in clims_tas and _MSWEP in clims_pr:
            codes[_BE_MSWEP] = self._classify_from(clims_tas[_BE_HR], clims_pr[_MSWEP])
        if _CMIP6_MMM in clims_tas:
            codes[_CMIP6_MMM] = self._classify_from(
                clims_tas[_CMIP6_MMM], clims_pr[_CMIP6_MMM],
            )

        # Ensemble KT codes (classified from the ensemble climatology)
        ensemble_codes: dict[str, xr.DataArray] = {
            name: self._classify_from(clims_tas[name], clims_pr[name])
            for name in ensemble_names
        }

        # ── Area percentages ───────────────────────────────────────────
        area_np = compute_latlon_areas(self._tlat, self._tlon)
        area_da = xr.DataArray(
            area_np, dims=("lat", "lon"),
            coords={"lat": self._tlat, "lon": self._tlon},
        )
        area_pct = {
            src: area_percent_by_type(code, area_da) for src, code in codes.items()
        }
        # Ensembles appear in the bar chart and table (and the ensemble map).
        for name, code in ensemble_codes.items():
            area_pct[name] = area_percent_by_type(code, area_da)

        # ── Persistence ────────────────────────────────────────────────
        for src in set(clims_tas) | set(clims_pr):
            if src in self._reused_clims:
                continue
            self._save_clim_nc(src, clims_tas.get(src), clims_pr.get(src))
        for src, code in codes.items():
            extra = ({"cmip6_members": ",".join(cmip6_members)}
                     if src == _CMIP6_MMM else None)
            self._save_nc(src, code, extra_attrs=extra)
        for name, code in ensemble_codes.items():
            self._save_nc(name, code)
        self._write_csv(area_pct)

        return {
            "codes": codes,
            "area_pct": area_pct,
            "models": model_sources,
            "sources": list(codes.keys()),
            "ensembles": ensembles,            # label → {"mean","median","members"}
            "ensemble_codes": ensemble_codes,  # name → KT code field
            "cmip6_members": cmip6_members,
            "lat": self._tlat,
            "lon": self._tlon,
        }

    def _load_cached_results(self) -> dict[str, Any] | None:
        """Reconstruct results from saved ``{source}_kt`` NetCDFs + the CSV.

        Returns None when the cache is absent or incomplete, so the caller
        falls back to a full recomputation.
        """
        csv = self._csv_path()
        if not csv.exists():
            return None

        codes: dict[str, xr.DataArray] = {}
        for src in list(self.config.models) + [_ERA5, _BE_MSWEP, _CMIP6_MMM]:
            p = self._nc_path(src)
            if p.exists():
                codes[src] = xr.open_dataset(p)["kt_code"]
        if not codes:
            return None
        if self._cmip6_source() is not None and _CMIP6_MMM not in codes:
            logger.info(
                "  Cached classification has no %s but the benchmark is "
                "enabled — reclassifying (saved climatologies are reused)",
                _CMIP6_MMM,
            )
            return None

        # Members of the cached CMIP6 MMM, re-recorded for provenance. A cache
        # written before the list was stored cannot say which members it
        # holds, so it is reclassified (saved climatologies are reused).
        cmip6_members: list[str] = []
        if _CMIP6_MMM in codes:
            attr = codes[_CMIP6_MMM].attrs.get("cmip6_members")
            if attr is None:
                with xr.open_dataset(self._nc_path(_CMIP6_MMM)) as ds:
                    attr = ds.attrs.get("cmip6_members")
            if not attr:
                logger.info(
                    "  Cached %s does not list its members — reclassifying "
                    "(saved climatologies are reused)", _CMIP6_MMM,
                )
                return None
            cmip6_members = attr.split(",")
            loader = self._cmip6_source()
            if loader is not None:
                for model in cmip6_members:
                    self._record_cmip6_reuse(loader, model)

        df = pd.read_csv(csv, index_col=0)
        area_pct = {
            col: {lbl: float(df.loc[lbl, col]) for lbl in KT_LABELS if lbl in df.index}
            for col in df.columns
        }

        # Reconstruct per-family ensembles from config groups + saved kt files.
        groups = self._ensemble_groups(
            [m for m in self.config.models if m in codes])
        ensembles: dict[str, dict] = {}
        ensemble_codes: dict[str, xr.DataArray] = {}
        for label, members in groups.items():
            if len(members) < 2:
                continue
            names = self._ensemble_names(label)
            paths = {k: self._nc_path(n) for k, n in names.items()}
            if all(p.exists() for p in paths.values()):
                for k, p in paths.items():
                    ensemble_codes[names[k]] = xr.open_dataset(p)["kt_code"]
                ensembles[label] = {**names, "members": members}

        # Force a full recompute when the config expects ensembles the cache
        # cannot supply (e.g. a stale cache from a previous ensemble layout).
        expected = {label for label, members in groups.items() if len(members) >= 2}
        if expected and not expected.issubset(ensembles):
            logger.info(
                "  Cached ensembles stale/incomplete (have %s, need %s) — recomputing",
                sorted(ensembles), sorted(expected),
            )
            return None

        ref = next(iter(codes.values()))
        self._tlat = np.asarray(ref["lat"].values)
        self._tlon = np.asarray(ref["lon"].values)

        return {
            "codes": codes,
            "area_pct": area_pct,
            "models": [m for m in self.config.models if m in codes],
            "sources": list(codes.keys()),
            "ensembles": ensembles,
            "ensemble_codes": ensemble_codes,
            "cmip6_members": cmip6_members,
            "lat": self._tlat,
            "lon": self._tlon,
        }

    # ── Per-source climatology collection ──────────────────────────────

    def _model_clim(
        self, model: str, period: tuple[str, str] | None = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Regridded monthly tas (°C) + pr (cm/month) climatology for a model."""
        period = period or self.period
        logger.info("  %s: climatology %s", model, period)
        tas = self._load_model_var(model, "tas", period=period)
        pr = self._load_model_var(model, "pr", period=period)
        ir = self._model_influence_radius(model)
        tmon = self._regrid_monthly(self._clim_tas(tas), ir)
        pmon = self._regrid_monthly(self._clim_pr(pr), ir)
        return tmon, pmon

    def _model_influence_radius(self, model: str) -> float:
        """Influence radius for regridding a model to the common grid.

        Coarse global models (CMIP5/CMIP6, ~1–2°) need a larger radius than
        the default (tuned for high-res sources) so a fine target grid is not
        left with NaN gaps between source points.
        """
        try:
            src = self.config.get_model_data_source_type(model)
        except Exception:
            src = ""
        if src in ("cmip5", "cmip6_nc"):
            return max(self._ir, 250_000.0)
        return self._ir

    def _cmip6_source(self):
        """The CMIP6 benchmark loader, or None when no CMIP6 benchmark is on.

        Only the CMIP6 benchmark is classified (as ``CMIP6 MMM``); other
        benchmarks (e.g. HighResMIP) are ignored here.  Falls back to the
        legacy ``cmip6_loader`` when ``cmip6.enabled`` is set.
        """
        if self.cmip6_loader is None:
            return None
        explicit = getattr(self, "_benchmarks_explicit", False)
        for b in (getattr(self, "benchmarks", []) or []) if explicit else []:
            if getattr(b, "label", "") == _CMIP6_MMM:
                return b
        if self.config.cmip6.get("enabled", False):
            return self.cmip6_loader
        return None

    def _cached_clim(
        self, source: str, need: tuple[str, ...] = ("tas", "pr"),
    ) -> tuple[xr.DataArray | None, xr.DataArray | None]:
        """Reuse a saved ``{source}_clim`` NetCDF (tas °C, pr cm/month).

        Returns ``(None, None)`` when reuse is off (``--no-skip-existing``),
        the file is missing, lacks a needed variable, or is on a different
        grid from the configured resolution / bounds / sources so far.
        """
        if not getattr(self, "_reuse_cache", False):
            return None, None
        path = self._clim_path(source)
        if not path.exists():
            return None, None
        try:
            ds = xr.open_dataset(path)
            keys = {"tas": "tas_clim", "pr": "pr_clim"}
            if any(keys[v] not in ds for v in need):
                return None, None
            lat = np.asarray(ds["lat"].values)
            lon = np.asarray(ds["lon"].values)
            if not self._grid_matches(lat, lon):
                logger.info("  %s: saved climatology on another grid — recomputing",
                            source)
                return None, None
            tas = ds["tas_clim"].astype("float64").load() if "tas" in need else None
            pr = (ds["pr_clim"].astype("float64") / 10.0).load() if "pr" in need else None
            ds.close()
        except Exception as exc:
            logger.warning("  %s: cannot reuse %s (%s) — recomputing", source, path, exc)
            return None, None
        if self._tlat is None:
            self._tlat, self._tlon = lat, lon
        for da in (tas, pr):
            if da is not None:
                da.attrs = {}
        if not hasattr(self, "_reused_clims"):
            self._reused_clims = set()
        self._reused_clims.add(source)
        logger.info("  %s: reusing saved climatology %s", source, path.name)
        return tas, pr

    def _grid_matches(self, lat: np.ndarray, lon: np.ndarray) -> bool:
        if self._tlat is not None:
            return (lat.shape == self._tlat.shape and lon.shape == self._tlon.shape
                    and np.allclose(lat, self._tlat) and np.allclose(lon, self._tlon))
        if len(lat) < 2 or len(lon) < 2:
            return False
        if not (np.isclose(abs(lat[1] - lat[0]), self._res)
                and np.isclose(abs(lon[1] - lon[0]), self._res)):
            return False
        return (self._lat_bounds[0] - self._res <= lat.min()
                and lat.max() <= self._lat_bounds[1] + self._res
                and self._lon_bounds[0] - self._res <= lon.min()
                and lon.max() <= self._lon_bounds[1] + self._res)

    def _collect_cmip6_clims(self):
        """Save each CMIP6 member's climatology; return (sum_tas, sum_pr, n).

        The running sums (in classification units) feed the CMIP6 MMM, while
        each member's climatology is persisted to NetCDF as it is computed so
        member fields need not all be held in memory.
        """
        from feather.data.variables import get_var

        ir = max(self._ir, 250_000.0)  # coarse-grid floor for CMIP6
        tas_info = get_var("tas")
        pr_info = get_var("pr")

        loader = self._cmip6_source()
        sum_t = sum_p = None
        n = 0
        n_reused = 0
        self._cmip6_members = []
        for model in loader.models:
            tmon, pmon = self._cached_clim(f"CMIP6 {model}", need=("tas", "pr"))
            if tmon is not None:
                sum_t = tmon if sum_t is None else sum_t + tmon
                sum_p = pmon if sum_p is None else sum_p + pmon
                n += 1
                n_reused += 1
                self._cmip6_members.append(model)
                self._record_cmip6_reuse(loader, model)
                continue
            tas = loader.load_var(
                tas_info.cmip6_variable, model,
                table=tas_info.cmip6_table or None,
                period=self.period, time_mean=False,
            )
            pr = loader.load_var(
                pr_info.cmip6_variable, model,
                table=pr_info.cmip6_table or None,
                period=self.period, time_mean=False,
            )
            if tas is None or pr is None:
                continue
            tmon = self._regrid_monthly(self._clim_tas(tas), ir)
            pmon = self._regrid_monthly(self._clim_pr(pr), ir)
            self._save_clim_nc(f"CMIP6 {model}", tmon, pmon)
            sum_t = tmon if sum_t is None else sum_t + tmon
            sum_p = pmon if sum_p is None else sum_p + pmon
            n += 1
            self._cmip6_members.append(model)

        if n == 0:
            logger.info("  CMIP6: no members available")
        else:
            logger.info("  CMIP6: %d member(s) in the MMM (%d from saved "
                        "climatologies)", n, n_reused)
        return sum_t, sum_p, n

    def _record_cmip6_reuse(self, loader, model: str) -> None:
        """Provenance for a CMIP6 member taken from its saved climatology.

        A reused member is never loaded, so the loader emits no
        ``benchmark_member`` event for it; without this the run record would
        list only the members computed in this run.
        """
        from feather import provenance

        if provenance.current_run() is None:
            return
        from feather.data.cmip6 import CMIP6Loader

        try:
            variants = CMIP6Loader._get_variants(loader.models.get(model) or {})
        except Exception:
            variants = []
        path = str(self._clim_path(f"CMIP6 {model}"))
        for var in ("tas", "pr"):
            provenance.emit(
                "benchmark_member", benchmark=getattr(loader, "label", "CMIP6"),
                variable=var, model=model,
                variant=variants[0] if variants else None,
                status="used", reason=None, stores=[path],
                source="saved_climatology",
            )

    def _classify_from(
        self, tmon: xr.DataArray, pmon: xr.DataArray,
    ) -> xr.DataArray:
        """Classify a (tas °C, pr cm) climatology pair, return land-only code."""
        lat_da = xr.DataArray(self._tlat, dims="lat", coords={"lat": self._tlat})
        code = classify_kt(tmon, pmon, lat_da)
        return self._apply_land_mask(code)

    # ── Climatology helpers ────────────────────────────────────────────

    @staticmethod
    def _clim_tas(da: xr.DataArray) -> xr.DataArray:
        """Monthly climatology of temperature in °C, dims (month, lat, lon)."""
        if "time" not in da.dims:
            raise ValueError("tas has no time dimension")
        clim = da.groupby("time.month").mean("time")
        # Auto-detect Kelvin (BE-HR is already °C and handled separately).
        if float(clim.max()) > 100.0:
            clim = clim - _K_TO_C
        return clim.compute()

    @staticmethod
    def _clim_pr(da: xr.DataArray) -> xr.DataArray:
        """Monthly climatology of precipitation in cm/month.

        Accepts ``pr`` in kg m-2 s-1 (CF standard, used by ERA5/MSWEP/models
        in this framework) and converts to cm/month using calendar-aware
        month lengths.
        """
        if "time" not in da.dims:
            raise ValueError("pr has no time dimension")
        # kg m-2 s-1 → mm/month (per timestep) → cm
        pr_mm = da * (_SEC_PER_DAY * da["time"].dt.days_in_month)
        clim_mm = pr_mm.groupby("time.month").mean("time")
        return (clim_mm / 10.0).compute()

    def _be_hr_monthly_clim(self) -> xr.DataArray:
        """Berkeley Earth HR monthly temperature climatology (°C).

        Reconstructs absolute monthly temperature as ``anomaly +
        climatology[month]`` over the analysis period, returns the 12-month
        climatology with dims ``(month, lat, lon)`` on the native BE grid.
        """
        path = self._be_land_file()
        if path is None:
            raise FileNotFoundError("Berkeley Earth HR file not found")
        ds = xr.open_dataset(path, chunks="auto")

        dec = ds["time"].values
        years = dec.astype(int)
        months = np.clip(np.floor((dec - years) * 12).astype(int) + 1, 1, 12)
        times = pd.to_datetime([f"{y:04d}-{m:02d}-01" for y, m in zip(years, months)])
        ds = ds.assign_coords(time=times)
        _berkeley.record_read(ds, Path(path), "BERKELEY_EARTH_HR", self.period)

        start, end = self.period
        anom = ds["temperature"].sel(time=slice(start, end))
        clim = ds["climatology"]                       # (month_number, lat, lon)
        midx = anom.time.dt.month.values - 1
        clim_matched = clim.values[midx]
        abs_t = anom + xr.DataArray(clim_matched, dims=anom.dims, coords=anom.coords)

        tmon = abs_t.groupby("time.month").mean("time")
        rename = {}
        if "latitude" in tmon.dims:
            rename["latitude"] = "lat"
        if "longitude" in tmon.dims:
            rename["longitude"] = "lon"
        if rename:
            tmon = tmon.rename(rename)
        return tmon.compute()

    # ── Regridding / masking ───────────────────────────────────────────

    def _regrid_monthly(self, clim: xr.DataArray, ir: float) -> xr.DataArray:
        """Regrid a (month, lat, lon) climatology to the common grid.

        All sources are regridded with the same ``resolution`` and
        ``lon_bounds`` so they land on an identical target grid.
        """
        import nereus as nr

        lat_name = "lat" if "lat" in clim.coords else "latitude"
        lon_name = "lon" if "lon" in clim.coords else "longitude"
        latv = np.asarray(clim[lat_name].values)
        lonv = self._to_target_lon_convention(np.asarray(clim[lon_name].values))

        lat_dims = clim[lat_name].dims
        unstructured = (
            lonv.ndim == 1 and lat_dims == clim[lon_name].dims
            and lat_dims[0] not in (lat_name, lon_name)
        )
        if unstructured:
            # Unstructured grid (e.g. ICON's triangular cells on one dim
            # ``i``/``ncells``, 1-D lat/lon per cell): scattered points.
            if clim.dims != ("month", lat_dims[0]):
                clim = clim.transpose("month", lat_dims[0])
            lon2d, lat2d = lonv, latv
        elif lonv.ndim == 1:
            # Regular grid: sort columns by longitude (so the source matches
            # the target lon convention and no hemisphere is dropped).
            order = np.argsort(lonv)
            lonv = lonv[order]
            clim = clim.isel({lon_name: order})
            lon2d, lat2d = np.meshgrid(lonv, latv)
        else:
            # 2-D (rotated-pole) grid: pass coordinate arrays as-is.
            lon2d, lat2d = lonv, latv

        interp = None
        out = []
        for i in range(clim.sizes["month"]):
            field = np.asarray(clim.isel(month=i).values).ravel()
            if interp is None:
                _, interp = nr.regrid(
                    field, lon=lon2d, lat=lat2d,
                    resolution=self._res, influence_radius=ir,
                    lon_bounds=self._lon_bounds, lat_bounds=self._lat_bounds,
                    as_xarray=True,
                )
                if self._tlat is None:
                    self._tlat = np.asarray(interp.target_lat[:, 0])
                    self._tlon = np.asarray(interp.target_lon[0, :])
            out.append(np.asarray(interp(field)))

        arr = np.stack(out, axis=0)
        return xr.DataArray(
            arr, dims=("month", "lat", "lon"),
            coords={
                "month": np.asarray(clim["month"].values),
                "lat": self._tlat, "lon": self._tlon,
            },
        )

    def _to_target_lon_convention(self, lon: np.ndarray) -> np.ndarray:
        """Convert longitudes to the target grid's convention.

        Regional grids use -180..180 (so a negative ``lon_bounds`` like Africa
        maps the western part correctly); the global grid keeps 0..360.
        """
        if self._lon_bounds[0] < 0:
            return ((lon + 180.0) % 360.0) - 180.0
        return np.mod(lon, 360.0)

    def _apply_land_mask(self, code: xr.DataArray) -> xr.DataArray:
        mask = self._get_land_mask()
        if mask is not None:
            code = code.where(mask)
        return code

    def _get_land_mask(self) -> xr.DataArray | None:
        """Berkeley Earth land mask on the common grid (bool), cached."""
        if self._land_mask is not None:
            return self._land_mask
        path = self._be_land_file()
        if path is None:
            return None
        try:
            ds = xr.open_dataset(path)
            mask = ds["land_mask"]
            rename = {}
            if "latitude" in mask.dims:
                rename["latitude"] = "lat"
            if "longitude" in mask.dims:
                rename["longitude"] = "lon"
            if rename:
                mask = mask.rename(rename)
            # Match the target grid's longitude convention before interpolation.
            mask = mask.assign_coords(
                lon=self._to_target_lon_convention(np.asarray(mask.lon.values)),
            ).sortby("lon")
            mask_i = mask.interp(
                lat=xr.DataArray(self._tlat, dims="lat"),
                lon=xr.DataArray(self._tlon, dims="lon"),
                method="nearest", kwargs={"fill_value": 0.0},
            )
            self._land_mask = mask_i > 0.5
            return self._land_mask
        except Exception as exc:
            logger.warning("  Could not load BE land mask: %s", exc)
            return None

    # ── Persistence ────────────────────────────────────────────────────

    def _save_nc(
        self, source: str, code: xr.DataArray, extra_attrs: dict | None = None,
    ) -> None:
        start, end = self.period
        out = code.astype("float32").rename("kt_code")
        ds = xr.Dataset(
            {"kt_code": out},
            attrs={
                "Conventions": "CF-1.8",
                "title": f"Köppen–Trewartha classification — {source} ({start}–{end})",
                "institution": "Feather climate evaluation framework",
                "source": "feather/diag/climate_classification.py",
                "source_dataset": source,
                "period_start": start,
                "period_end": end,
                "land_only": "True — ocean pixels are NaN",
                "kt_mapping_json": json.dumps(KT_CODES),
                "reference": "Trewartha & Horn (1980); Belda et al. (2014)",
                **(extra_attrs or {}),
            },
        )
        path = self._nc_path(source)
        write_netcdf(ds, path)
        logger.info("  Saved KT NetCDF: %s", path)

    def _save_clim_nc(
        self,
        source: str,
        tas: xr.DataArray | None,
        pr: xr.DataArray | None,
    ) -> None:
        """Persist monthly tas (°C) / pr (mm/month) climatology for one source.

        Saves both the full global field and a land-only version, on the
        common grid.  ``tas`` is expected in °C and ``pr`` in cm/month
        (classification units); pr is converted to mm/month on write.
        """
        start, end = self.period
        mask = self._get_land_mask()
        data: dict[str, xr.DataArray] = {}

        if tas is not None:
            t = tas.astype("float32")
            data["tas_clim"] = t.assign_attrs(
                long_name="Monthly climatology of 2m air temperature", units="degC",
            )
            if mask is not None:
                data["tas_clim_land"] = t.where(mask).assign_attrs(
                    long_name="Monthly tas climatology (land only)", units="degC",
                )
        if pr is not None:
            p = (pr * 10.0).astype("float32")  # cm/month → mm/month
            data["pr_clim"] = p.assign_attrs(
                long_name="Monthly climatology of precipitation", units="mm/month",
            )
            if mask is not None:
                data["pr_clim_land"] = p.where(mask).assign_attrs(
                    long_name="Monthly pr climatology (land only)", units="mm/month",
                )
        if not data:
            return

        ds = xr.Dataset(
            data,
            attrs={
                "Conventions": "CF-1.8",
                "title": f"Monthly climatology — {source} ({start}–{end})",
                "institution": "Feather climate evaluation framework",
                "source": "feather/diag/climate_classification.py",
                "source_dataset": source,
                "period_start": start,
                "period_end": end,
                "grid": "common regular lat/lon (nereus.resolution)",
                "note": (
                    "tas_clim/pr_clim are global; *_land are masked to land "
                    "(Berkeley Earth land mask)."
                ),
            },
        )
        path = self._clim_path(source)
        write_netcdf(ds, path)
        logger.info("  Saved climatology NetCDF: %s", path)

    def _write_csv(self, area_pct: dict[str, dict[str, float]]) -> None:
        df = pd.DataFrame(area_pct).reindex(KT_LABELS)
        df.index.name = "kt_type"
        df.to_csv(self._csv_path())
        logger.info("  Saved KT area-percent CSV: %s", self._csv_path())

    # ── Plot ───────────────────────────────────────────────────────────

    def plot(self, results: dict[str, Any]) -> list[tuple[plt.Figure, dict]]:
        figs: list[tuple[plt.Figure, dict]] = []
        if not results["sources"]:
            logger.warning("KTClimateClassification: no sources — no figures")
            return figs
        figs.append(self._plot_maps(results))
        ensemble = self._plot_ensemble_maps(results)
        if ensemble is not None:
            figs.append(ensemble)
        figs.append(self._plot_bar(results))
        figs.append(self._plot_table(results))
        return figs

    def _ordered_sources(self, results: dict) -> list[str]:
        """Panel/source order: observations, then EERIE models, then CMIP6 MMM."""
        codes = results["codes"]
        order = [s for s in (_ERA5, _BE_MSWEP) if s in codes]
        order += [m for m in results["models"] if m in codes]
        if _CMIP6_MMM in codes:
            order.append(_CMIP6_MMM)
        order += [s for s in codes if s not in order]   # any stragglers
        return order

    def _table_sources(self, results: dict) -> list[str]:
        """Source order for the bar chart / table: maps order, then the
        per-family ensemble means/medians (ahead of the CMIP6 MMM)."""
        order = self._ordered_sources(results)
        extra = [n for n in results.get("ensemble_codes", {})
                 if n in results["area_pct"]]
        if not extra:
            return order
        if _CMIP6_MMM in order:
            i = order.index(_CMIP6_MMM)
            return order[:i] + extra + order[i:]
        return order + extra

    @staticmethod
    def _kt_cmap_norm():
        from matplotlib.colors import BoundaryNorm, ListedColormap
        cmap = ListedColormap([KT_COLORS[lbl] for lbl in KT_LABELS])
        cmap.set_bad("0.85")
        norm = BoundaryNorm(np.arange(0.5, 15.5, 1.0), cmap.N)
        return cmap, norm

    def _render_kt_maps(
        self,
        panels: list[tuple[str, xr.DataArray]],
        lon: np.ndarray,
        lat: np.ndarray,
        suptitle: str,
    ) -> plt.Figure:
        """Render labelled KT-code panels with a shared discrete colorbar."""
        import math

        import cartopy.crs as ccrs

        cmap, norm = self._kt_cmap_norm()
        # Remap longitudes from 0..360 to -180..180 (and reorder columns) so
        # that pcolormesh on a Robinson axis centred at 0° renders the full
        # globe — a 0..360 array otherwise drops the eastern hemisphere.
        lon = np.asarray(lon)
        lon_plot = np.where(lon > 180.0, lon - 360.0, lon)
        col_order = np.argsort(lon_plot)
        lon_plot = lon_plot[col_order]

        n = len(panels)
        ncols = min(3, n)
        nrows = math.ceil(n / ncols)
        # Zoom to the region when one is configured; else global Robinson.
        regional = bool(self._region)
        if regional:
            proj = ccrs.PlateCarree()
            extent = [self._lon_bounds[0], self._lon_bounds[1],
                      self._lat_bounds[0], self._lat_bounds[1]]
            panel_w, panel_h = 4.6, 4.6
        else:
            proj = ccrs.Robinson(central_longitude=0)
            extent = None
            panel_w, panel_h = 6.5, 3.6
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(panel_w * ncols, panel_h * nrows),
            subplot_kw={"projection": proj},
        )
        axes = np.atleast_1d(axes).ravel()

        mesh = None
        for ax, (label, code) in zip(axes, panels):
            mesh = ax.pcolormesh(
                lon_plot, lat, code.values[:, col_order],
                transform=ccrs.PlateCarree(), cmap=cmap, norm=norm,
                shading="auto",
            )
            ax.coastlines(linewidth=0.4)
            if regional:
                ax.set_extent(extent, crs=ccrs.PlateCarree())
            else:
                ax.set_global()
            ax.set_title(label, fontsize=10)
        for ax in axes[n:]:
            ax.axis("off")

        fig.suptitle(suptitle, fontsize=13)
        cbar = fig.colorbar(
            mesh, ax=axes.tolist(), orientation="horizontal",
            fraction=0.04, pad=0.04, ticks=np.arange(1, 15),
        )
        cbar.ax.set_xticklabels(KT_LABELS, fontsize=8)
        return fig

    # ── Figure statistics (sidecar ``summary_statistics``) ─────────────

    def _area_stats(self, results: dict, sources: list[str]) -> dict[str, dict]:
        """% land area per KT type per source, plus the difference from ERA5.

        Keys per source: ``{type}_pct`` and, for every source other than the
        reference when ERA5 is available, ``{type}_minus_ERA5_pct``.
        """
        area_pct = results["area_pct"]
        ref = area_pct.get(_ERA5)
        stats: dict[str, dict] = {}
        for src in sources:
            pct = area_pct[src]
            entry = {f"{lbl}_pct": round(float(pct[lbl]), 3) for lbl in KT_LABELS}
            if ref is not None and src != _ERA5:
                entry.update({
                    f"{lbl}_minus_{_ERA5}_pct": round(float(pct[lbl] - ref[lbl]), 3)
                    for lbl in KT_LABELS
                })
            stats[src] = entry
        for src, n in self._member_counts(results).items():
            if src in stats:
                stats[src]["n_members"] = n
        return stats

    @staticmethod
    def _member_counts(results: dict) -> dict[str, int]:
        """Number of members behind each multi-member summary source."""
        counts: dict[str, int] = {}
        members = results.get("cmip6_members") or []
        if members:
            counts[_CMIP6_MMM] = len(members)
        for info in results.get("ensembles", {}).values():
            for key in ("mean", "median"):
                if info.get(key):
                    counts[info[key]] = len(info.get("members", []))
        return counts

    @staticmethod
    def _area_note() -> str:
        return (
            "summary_statistics: per source, {type}_pct = % of classified land "
            "area in each KT type (sums to 100); {type}_minus_ERA5_pct = that "
            "% minus ERA5's (percentage points); n_members = number of "
            "members averaged into a multi-member mean (CMIP6 MMM, family means)."
        )

    @staticmethod
    def _agreement_note() -> str:
        return (
            "summary_statistics: per panel, agreement_with_ERA5_pct = "
            "area-weighted % of land classified in both the source and ERA5 "
            "where the KT type equals ERA5's; classified_land_pct_of_ERA5 = "
            "the source's classified land area as % of ERA5's; n_members = "
            "number of members averaged into a multi-member mean (CMIP6 MMM, "
            "family means)."
        )

    def _agreement_stats(
        self, results: dict, panels: list[tuple[str, xr.DataArray]],
    ) -> dict[str, dict]:
        """Area-weighted categorical agreement of each panel with ERA5.

        ``agreement_with_ERA5_pct``: % of the land area classified in both the
        source and ERA5 where the two KT types are equal.
        ``classified_land_pct_of_ERA5``: classified area of the source as a %
        of ERA5's (coverage check for the agreement denominator).
        Empty when ERA5 is not among the sources.
        """
        codes = results["codes"]
        if _ERA5 not in codes:
            return {}
        area = compute_latlon_areas(
            np.asarray(results["lat"]), np.asarray(results["lon"]))
        ref = np.asarray(codes[_ERA5].values, dtype=float)
        ref_ok = np.isfinite(ref) & (ref >= 1) & (ref <= 14)
        ref_area = float(area[ref_ok].sum())
        stats: dict[str, dict] = {}
        for name, code in panels:
            if name == _ERA5:
                continue
            c = np.asarray(code.values, dtype=float)
            ok = np.isfinite(c) & (c >= 1) & (c <= 14)
            both = ok & ref_ok
            denom = float(area[both].sum())
            if denom <= 0:
                continue
            agree = float(area[both & (c == ref)].sum())
            stats[name] = {
                f"agreement_with_{_ERA5}_pct": round(100.0 * agree / denom, 3),
                f"classified_land_pct_of_{_ERA5}": round(
                    100.0 * float(area[ok].sum()) / ref_area, 3) if ref_area > 0 else None,
            }
        for src, n in self._member_counts(results).items():
            if src in stats:
                stats[src]["n_members"] = n
        return stats

    def _plot_maps(self, results: dict) -> tuple[plt.Figure, dict]:
        """Multi-panel discrete KT classification maps (one panel per source)."""
        sources = self._ordered_sources(results)
        panels = [(s, results["codes"][s]) for s in sources]
        fig = self._render_kt_maps(
            panels, results["lon"], results["lat"],
            f"{self.title} (land only, {self.period[0]}–{self.period[1]})",
        )
        meta = self._build_metadata(
            title=f"{self.title} — Maps",
            figure_id="kt_classification_maps",
            models=results["models"],
            description=(
                "Köppen–Trewartha (KT14) climate type per grid cell, land only, "
                "on a common 0.25° grid. Panels are ordered ERA5, Berkeley Earth "
                "HR + MSWEP, the EERIE models, then the CMIP6 multi-model mean."
            ),
            computation_notes=self._agreement_note(),
            period=self.period,
            plot_type="map",
            summary_statistics=self._agreement_stats(results, panels),
        )
        return fig, meta

    def _ensemble_groups(self, models) -> dict[str, list[str]]:
        """Members grouped for the ensemble summaries.

        Pooled mode groups by the config ``ensemble`` label (a mixed config
        yields e.g. CORDEX / CMIP5 / CMIP6); per-family mode by model family.
        """
        if self._per_family:
            return self.config.get_model_families(list(models))
        groups: dict[str, list[str]] = {}
        for m in models:
            mc = self.config.model_configs.get(m)
            label = mc.ensemble if mc and mc.ensemble else ""
            if label:
                groups.setdefault(label, []).append(m)
        return groups

    def _ensemble_names(self, label: str) -> dict[str, str]:
        """Source names of a group's summaries (``{"mean"[, "median"]}``)."""
        if self._per_family:
            return {"mean": f"{label} Mean"}
        return {"mean": f"{label} Ensemble Mean",
                "median": f"{label} Ensemble Median"}

    def _plot_ensemble_maps(self, results: dict) -> tuple[plt.Figure, dict] | None:
        """Observations + each family's ensemble mean/median (+ CMIP6 MMM)."""
        ensemble_codes = results.get("ensemble_codes", {})
        if not ensemble_codes:
            return None
        codes = results["codes"]
        panels: list[tuple[str, xr.DataArray]] = []
        for s in (_ERA5, _BE_MSWEP):
            if s in codes:
                panels.append((s, codes[s]))
        # Each family's mean then median, in family order. In per-family mode
        # a single-member family (e.g. HadGEM3-GC5) is shown as the member.
        ensembles = results.get("ensembles", {})
        singles: list[str] = []
        for label, members in self._ensemble_groups(results["models"]).items():
            info = ensembles.get(label)
            if info:
                for key in ("mean", "median"):
                    name = info.get(key)
                    if name in ensemble_codes:
                        panels.append((name, ensemble_codes[name]))
            elif self._per_family and len(members) == 1 and members[0] in codes:
                panels.append((members[0], codes[members[0]]))
                singles.append(members[0])
        if _CMIP6_MMM in codes:
            panels.append((_CMIP6_MMM, codes[_CMIP6_MMM]))

        labels = ", ".join(ensembles.keys())
        singles_note = (
            f" Single-member families ({', '.join(singles)}) are shown as "
            "that member." if singles else ""
        )
        fig = self._render_kt_maps(
            panels, results["lon"], results["lat"],
            f"{self.title} — Observations vs Ensembles "
            f"({self.period[0]}–{self.period[1]})",
        )
        meta = self._build_metadata(
            title=f"{self.title} — Ensemble Comparison",
            figure_id="kt_classification_ensemble",
            models=results["models"],
            description=(
                (
                    "Köppen–Trewartha classification: observations alongside "
                    f"the mean of each model family ({labels}), each "
                    "classified from the per-cell mean of the member tas and "
                    "pr climatologies. Families are summarised separately and "
                    "not pooled into one ensemble. Land only, common grid."
                    + singles_note
                ) if self._per_family else (
                    "Köppen–Trewartha classification: observations alongside "
                    f"the ensemble mean and median of each model family "
                    f"({labels}), each classified from the per-cell "
                    "mean/median of the member tas and pr climatologies. "
                    "Land only, common grid."
                )
            ),
            computation_notes=self._agreement_note(),
            period=self.period,
            plot_type="map",
            summary_statistics=self._agreement_stats(results, panels),
        )
        return fig, meta

    def _plot_bar(self, results: dict) -> tuple[plt.Figure, dict]:
        """Grouped bar chart of % land area per KT type per source."""
        sources = self._table_sources(results)
        area_pct = results["area_pct"]
        x = np.arange(len(KT_LABELS))
        width = 0.8 / max(len(sources), 1)

        fig, ax = plt.subplots(figsize=(max(12, len(KT_LABELS)), 5))
        for i, src in enumerate(sources):
            vals = [area_pct[src][lbl] for lbl in KT_LABELS]
            color = self.config.get_model_color(src) if src in results["models"] else None
            ax.bar(x + i * width, vals, width, label=src, color=color)
        ax.set_xticks(x + 0.4 - width / 2)
        ax.set_xticklabels(KT_LABELS)
        ax.set_ylabel("% of land area")
        ax.set_xlabel("Köppen–Trewartha type")
        ax.set_title(f"{self.title} — Land Area Fraction by Type")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()

        meta = self._build_metadata(
            title=f"{self.title} — Area Fraction Bar Chart",
            figure_id="kt_area_bar",
            models=results["models"],
            description=(
                "Percentage of classified land area in each Köppen–Trewartha "
                "type, grouped by type with one bar per source."
            ),
            computation_notes=self._area_note(),
            period=self.period,
            plot_type="bar",
            summary_statistics=self._area_stats(results, sources),
        )
        return fig, meta

    def _plot_table(self, results: dict) -> tuple[plt.Figure, dict]:
        """Heatmap-style summary table of % land area per type per source."""
        sources = self._table_sources(results)
        area_pct = results["area_pct"]
        data = np.array(
            [[area_pct[src][lbl] for lbl in KT_LABELS] for src in sources]
        )

        fig, ax = plt.subplots(
            figsize=(1.0 * len(KT_LABELS) + 3, 0.5 * len(sources) + 2)
        )
        im = ax.imshow(data, aspect="auto", cmap="YlGnBu", vmin=0)
        ax.set_xticks(np.arange(len(KT_LABELS)))
        ax.set_xticklabels(
            [f"{lbl}\n{KT_DESCRIPTIONS[lbl]}" for lbl in KT_LABELS],
            fontsize=7, rotation=90,
        )
        ax.set_yticks(np.arange(len(sources)))
        ax.set_yticklabels(sources, fontsize=8)
        for i in range(len(sources)):
            for j in range(len(KT_LABELS)):
                v = data[i, j]
                ax.text(
                    j, i, f"{v:.1f}", ha="center", va="center", fontsize=6,
                    color="white" if v > data.max() * 0.6 else "black",
                )
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="% of land area")
        ax.set_title(f"{self.title} — % Land Area per Type ({self.period[0]}–{self.period[1]})")
        fig.tight_layout()

        meta = self._build_metadata(
            title=f"{self.title} — Area Summary Table",
            figure_id="kt_area_table",
            models=results["models"],
            description=(
                "Summary table: percentage of classified land area in each "
                "Köppen–Trewartha type for every source (each source sums to "
                "100 %). Also written to kt_area_percent CSV."
            ),
            computation_notes=self._area_note(),
            period=self.period,
            plot_type="table",
            summary_statistics=self._area_stats(results, sources),
            extra={"area_percent": area_pct},   # kept for back-compatibility
        )
        return fig, meta
