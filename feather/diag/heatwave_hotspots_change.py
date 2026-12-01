# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Heatwave Hotspots — climate-change signal of the extreme-heat tail width.

Same metric as :mod:`feather.diag.heatwave_hotspots` (yearly P99 and P87.5 of
daily ``tasmax`` and the tail width ``D = P99 − P87.5``), but instead of the
1980–2014 trend it gives the SSP2-4.5 change between two 20-year windows,
``project.climate_change.future_period`` (default 2031–2050) minus
``reference_period`` (default 1981–2000), plus the linear trend of D over the
SSP years (``heatwave_hotspots_change.trend_period``, default
``ssp_load_period``, 2015–2050).

Inputs
------
* Historical yearly percentiles: the ``heatwave_hotspots`` caches
  ``{output}/heatwave_hotspots/[cmip6_]{model}_percs_{period}.nc`` (the
  analysis period, 1980–2014), computed when missing.
* SSP2-4.5 yearly percentiles: ``ssp245_{model}_percs_{y0}_{y1}.nc`` for the
  EERIE members, loaded with the ``project.climate_change.models`` loaders
  (same blocks as ``temp_extremes_change``; ``future_only_to`` shortens the
  window), and ``cmip6_ssp245_{model}_percs_{y0}_{y1}.nc`` for CMIP6.
* ERA5 is extended to ``climate_change.obs_end_year`` (2015–2023 cache) for
  the regional time series; it has no future, so it only enters the
  reference panels and the time series.
* CMIP6: the change uses the models whose member has daily tasmax in both
  experiments (``discover_daily_models(require_also=(future,))``); the
  reference panels use those plus every other historical model of the
  ``heatwave_hotspots`` envelope.  A member that differs from the cached
  historical member gets its own cache (``cmip6_{variant}_…``).

Members whose SSP run stops before the end of the future window are drawn in
the time series only; the change maps, family means and regional change
summaries use the members that cover both windows.

All fields are on the common 0.25° grid of ``heatwave_hotspots`` and shown
over land (land fraction > 25 %), without the P87.5-trend mask of the trend
figures (that mask is an observed 1980–2014 criterion).  Significance: Welch
t-test of the 20 yearly values per window (members and family means, hatched
where p ≥ 0.05); CMIP6 MMM hatched where fewer than 2/3 of the models agree
on the sign.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import xarray as xr

from feather.diag._extremes_obs import obs_ref_label, obs_ref_model_name
from feather.diag._families import family_label
from feather.diag.heatwave_hotspots import (
    _LOWER_Q,
    _UPPER_Q,
    HeatwaveHotspotsDiag,
    region_title,
)
from feather.diag.netcdf_export import write_netcdf
from feather.diag.registry import register
from feather.util.spatial import compute_latlon_areas

logger = logging.getLogger(__name__)

#: Fields whose change is mapped: tail width and the two percentiles.
_FIELDS = ("d", "p99", "p875")
_FIELD_LABEL = {
    "d": f"tail width P{_UPPER_Q:g}−P{_LOWER_Q:g}",
    "p99": f"P{_UPPER_Q:g}",
    "p875": f"P{_LOWER_Q:g}",
}
#: A window counts when at least this fraction of its years is present.
_MIN_WINDOW_FRACTION = 0.9
#: CMIP6 MMM sign agreement needed to leave a cell unhatched.
_AGREEMENT = 2.0 / 3.0
_ALPHA = 0.05


def _welch_pvalue(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Two-sided Welch t-test p-value along axis 0 (NaN where undefined)."""
    from scipy import stats

    with np.errstate(divide="ignore", invalid="ignore"), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = stats.ttest_ind(b, a, axis=0, equal_var=False)
    return np.asarray(res.pvalue, dtype=np.float32)


@register
class HeatwaveHotspotsChangeDiag(HeatwaveHotspotsDiag):
    """SSP2-4.5 change of the extreme-heat tail width (P99 − P87.5 of daily Tx)."""

    name = "heatwave_hotspots_change"
    title = "Heatwave Hotspots — Climate Change Signal (SSP2-4.5)"
    group = "extremes"

    def __init__(
        self,
        model_loader,
        obs_loader,
        config,
        *,
        cmip6_loader=None,
        experiment: str = "hist-1950",
        period: tuple[str, str] = ("1980", "2014"),
        variables=None,
        save_netcdf: bool = False,
    ):
        super().__init__(model_loader, obs_loader, config,
                         cmip6_loader=cmip6_loader, experiment=experiment,
                         period=period, variables=variables)
        self.save_netcdf = save_netcdf
        cc = config.project.get("climate_change", {}) or {}
        self.ref_period = tuple(str(y) for y in cc.get("reference_period",
                                                       ["1981", "2000"]))
        self.fut_period = tuple(str(y) for y in cc.get("future_period",
                                                       ["2031", "2050"]))
        self.ssp_load_period = tuple(str(y) for y in cc.get(
            "ssp_load_period", [str(int(period[1]) + 1), self.fut_period[1]]))
        self.obs_end_year = str(cc.get("obs_end_year", period[1]))
        own = config.project.get("heatwave_hotspots_change", {}) or {}
        self.trend_period = tuple(str(y) for y in own.get(
            "trend_period", list(self.ssp_load_period)))
        self.future_tag = own.get("future_tag", "ssp245")
        self._cc_models: dict = cc.get("models", {}) or {}

        from feather.diag.temp_extremes_change import TempExtremesChangeDiag
        # Its SSP loader factories (CMOR / kerchunk / ICON kerchunk) are reused.
        self._cc = TempExtremesChangeDiag(model_loader, obs_loader, config,
                                          period=self.ref_period)
        self._cmip6_cc_loader = None
        self._cmip6_cc_variants: dict[str, str] = {}
        self._init_cmip6_change()

    # ── CMIP6 future set ───────────────────────────────────────────────

    def _init_cmip6_change(self) -> None:
        """Models with daily tasmax for the same member in hist + future."""
        cfg = getattr(self.config, "cmip6_daily", {}) or {}
        if not cfg.get("enabled", False):
            return
        from feather.data.cmip6_nc_loader import (
            CMIP6NCLoader, discover_daily_models,
        )

        root = cfg.get("root", "/work/ik1017/CMIP6/data/CMIP6")
        hist_exp = cfg.get("experiment", "historical")
        fut_exp = cfg.get("future_experiment", "ssp245")
        try:
            found = discover_daily_models(
                root, experiment=hist_exp, table=cfg.get("table", "day"),
                variable="tasmax", member=cfg.get("member", "r1i1p1f1"),
                exclude=tuple(cfg.get("exclude", [])),
                require_also=(fut_exp,),
            )
        except Exception as exc:  # pragma: no cover - defensive (FS walk)
            logger.warning("CMIP6 %s discovery failed (%s) — no CMIP6 change",
                           fut_exp, exc)
            return
        wanted = cfg.get("models", "auto")
        if isinstance(wanted, (list, tuple, set)):
            found = [m for m in found if m.name in set(wanted)]
        if not found:
            logger.warning("CMIP6: no models with daily tasmax in %s + %s",
                           hist_exp, fut_exp)
            return
        for mc in found:
            mc.experiments = [hist_exp, fut_exp]
        self._cmip6_cc_loader = CMIP6NCLoader.for_models(self.config, found,
                                                         root=root)
        self._cmip6_cc_variants = {m.name: m.variant for m in found}
        logger.info("CMIP6 %s + %s: %d model(s) — %s", hist_exp, fut_exp,
                    len(found), ", ".join(f"{m.name}({m.variant})" for m in found))

    # ── Orchestration ──────────────────────────────────────────────────

    def _expected_ids(self) -> list[str]:
        p = "heatwave_hotspots_change"
        ids = [f"{p}_{f}_members" for f in _FIELDS]
        ids += [f"{p}_{f}_family" for f in _FIELDS]
        ids += [f"{p}_reference", f"{p}_regions", f"{p}_regions_timeseries",
                f"{p}_trend_members", f"{p}_trend_family", f"{p}_pdf"]
        return ids

    def run(self, skip_existing: bool = True) -> list[tuple[Path, Path]]:
        logger.info("Running diagnostic: %s", self.name)
        saved: list[tuple[Path, Path]] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ids = self._expected_ids()
        if skip_existing and all(self._figure_exists(f) for f in ids):
            logger.info("  All heatwave_hotspots_change figures exist — skipping")
            return saved
        results = self.compute()
        for fig, meta in self.plot(results):
            saved.append(self._save(fig, meta, meta["figure_id"]))
            plt.close(fig)
        if self.save_netcdf:
            self._export_netcdf(results)
        logger.info("Diagnostic %s complete — %d figure(s)", self.name, len(saved))
        return saved

    # ── Compute ────────────────────────────────────────────────────────

    def compute(self) -> dict[str, Any]:
        self._target_lats = None
        self._target_lons = None
        self._interp_cache = {}
        self._masks_ready = False
        # Like heatwave_hotspots: the configured reference, else the first model.
        ref_name = obs_ref_model_name(self.config) or (
            self.config.models[0] if self.config.models else None)

        # Reference reanalysis: historical cache + extension to obs_end_year.
        obs = None
        if ref_name in self.config.models:
            segs = self._percs_segments(ref_name, [
                dict(period=self.period),
                dict(period=(str(int(self.period[1]) + 1), self.obs_end_year)),
            ])
            if segs:
                obs = self._safe_summarise(ref_name, segs, keep_stacks=False)

        # EERIE members.
        members: dict[str, dict] = {}
        for m in self.config.models:
            if m == ref_name:
                continue
            hist = self._percs_segments(m, [dict(period=self.period)])
            if not hist:
                continue
            fut = self._future_segment(m)
            s = self._safe_summarise(m, hist + fut, keep_stacks=True)
            if s is not None:
                members[m] = s
        if obs is None and not members:
            logger.warning("heatwave_hotspots_change: no data loaded")
            return {"members": {}}

        # CMIP6: reference set (historical envelope ∪ future set), change set.
        cmip6: dict[str, dict] = {}
        names = list(dict.fromkeys(list(self._cmip6_models)
                                   + list(self._cmip6_cc_variants)))
        for m in names:
            s = self._cmip6_summary(m)
            if s is not None:
                cmip6[m] = s

        lats, lons = self._target_lats, self._target_lons
        results: dict[str, Any] = {
            "lat": lats, "lon": lons,
            "areas": compute_latlon_areas(lats, lons),
            "land_mask": self._land,
            "ref_model": ref_name if obs is not None else None,
            "obs": obs,
            "members": members,
            "cmip6": cmip6,
            "cmip6_label": self._cmip6_label,
        }
        results["full_members"] = [m for m, s in members.items()
                                   if s["change"] is not None]
        results["cmip6_ref"] = [m for m, s in cmip6.items() if s["ref"] is not None]
        results["cmip6_change"] = [m for m, s in cmip6.items()
                                   if s["change"] is not None]
        self._family_summaries(results)
        self._cmip6_aggregates(results)
        results["regions"] = self._region_summaries(results)
        return results

    def _percs_segments(self, model, specs, *, loader=None, tag="",
                        variant=None, load=None, grid_type=None) -> list[xr.Dataset]:
        """Yearly percentile datasets for each ``dict(period=…)`` in *specs*."""
        out = []
        for spec in specs:
            period = tuple(spec["period"])
            if int(period[1]) < int(period[0]):
                continue
            try:
                out.append(self._load_or_compute_percs(
                    model, loader, tag=spec.get("tag", tag), period=period,
                    variant=variant, load=spec.get("load", load)))
            except (KeyError, FileNotFoundError, ValueError, OSError,
                    RuntimeError) as exc:
                logger.warning("  %s %s–%s: skipped — %s", model, *period, exc)
        return out

    def _future_segment(self, model) -> list[xr.Dataset]:
        """SSP percentiles of an EERIE member (empty when it has no SSP run)."""
        cc_cfg = self._cc_models.get(model)
        if cc_cfg is None:
            return []
        try:
            loader = self._cc._make_fut_loader(model)
        except Exception as exc:  # noqa: BLE001 — a broken store must not kill the run
            logger.warning("  %s: no SSP loader — %s", model, exc)
            return []
        if loader is None:
            logger.info("  %s: no SSP run configured", model)
            return []
        y0, y1 = self.ssp_load_period
        if cc_cfg.get("future_only_to"):
            y1 = str(min(int(y1), int(cc_cfg["future_only_to"])))

        def load(period, _l=loader, _m=model):
            return self._cc._load_from_loader(_l, _m, "tasmax", period)

        return self._percs_segments(model, [dict(period=(y0, y1))],
                                    tag=self.future_tag, load=load)

    def _cmip6_summary(self, model) -> dict | None:
        cc_variant = self._cmip6_cc_variants.get(model)
        hist_variant = self._cmip6_variants.get(model)
        if cc_variant:
            loader = self._cmip6_cc_loader
            # The historical cache was made for the envelope's member; a
            # different member gets its own cache file.
            tag = ("cmip6" if hist_variant in (None, cc_variant)
                   else f"cmip6_{cc_variant}")
            segs = self._percs_segments(
                model, [dict(period=self.period, tag=tag),
                        dict(period=self.ssp_load_period,
                             tag=f"cmip6_{self.future_tag}")],
                loader=loader, variant=cc_variant)
        else:
            segs = self._percs_segments(model, [dict(period=self.period)],
                                        loader=self._cmip6_loader, tag="cmip6",
                                        variant=hist_variant)
        if not segs:
            return None
        s = self._safe_summarise(model, segs, keep_stacks=False,
                                 grid_type="latlon", pvalues=False)
        if s is None:
            return None
        s["variant"] = cc_variant or hist_variant
        return s

    # ── Per-dataset reduction ──────────────────────────────────────────

    def _window(self, years, y0, y1) -> np.ndarray | None:
        """Indices of *years* inside [y0, y1], or None if too few."""
        idx = np.where((years >= int(y0)) & (years <= int(y1)))[0]
        if idx.size < _MIN_WINDOW_FRACTION * (int(y1) - int(y0) + 1):
            return None
        return idx

    def _safe_summarise(self, model, segments, **kw) -> dict | None:
        try:
            return self._summarise(model, segments, **kw)
        except (ValueError, KeyError) as exc:
            logger.warning("  %s: skipped — %s", model, exc)
            return None

    def _summarise(self, model, segments, *, keep_stacks, grid_type=None,
                   pvalues=True) -> dict:
        """Regrid one dataset's yearly percentiles and reduce them.

        Returns window means, changes (+ Welch p-values), the D trend over the
        trend period (+ p-value) and regional yearly D series.  With
        *keep_stacks*, the yearly window fields are kept for family means.
        """
        # Each segment is regridded with its own grid's interpolator (the
        # historical and SSP stores need not share orientation or coords);
        # a year present in two segments is taken from the first.
        p99s, p875s, yrs = [], [], []
        seen: set[int] = set()
        for seg in segments:
            keep = [i for i, y in enumerate(np.asarray(seg["year"]))
                    if int(y) >= int(self.ref_period[0]) and int(y) not in seen]
            if not keep:
                continue
            seg = seg.isel(year=keep)
            seen.update(int(y) for y in np.asarray(seg["year"]))
            interp = self._interp_for(model, seg, grid_type)
            lats, lons = self._target_lats, self._target_lons
            p99s.append(self._regrid_stack(seg["p99"], interp, lats, lons).values)
            p875s.append(self._regrid_stack(seg["p875"], interp, lats, lons).values)
            yrs.append(np.asarray(seg["year"]))
        if not yrs:
            raise ValueError("no years from the reference period on")
        self._ensure_masks()
        lats, lons = self._target_lats, self._target_lons
        years = np.concatenate(yrs)
        order = np.argsort(years)
        years = years[order]
        p99 = np.concatenate(p99s)[order]
        p875 = np.concatenate(p875s)[order]
        stacks = {"p99": p99, "p875": p875, "d": p99 - p875}

        def _da(a):
            return xr.DataArray(a, dims=("lat", "lon"),
                                coords={"lat": lats, "lon": lons})

        out: dict[str, Any] = {"years": years, "ref": None, "change": None,
                               "pval": None, "trend": None, "trend_pval": None,
                               "series": self._series(stacks["d"])}
        ri = self._window(years, *self.ref_period)
        fi = self._window(years, *self.fut_period)
        ti = self._window(years, *self.trend_period)
        if ri is not None:
            out["ref"] = {f: _da(np.nanmean(stacks[f][ri], axis=0)) for f in _FIELDS}
        if ri is not None and fi is not None:
            out["change"] = {
                f: _da(np.nanmean(stacks[f][fi], axis=0) - out["ref"][f].values)
                for f in _FIELDS}
            if pvalues:
                out["pval"] = {f: _da(_welch_pvalue(stacks[f][ri], stacks[f][fi]))
                               for f in _FIELDS}
        if ti is not None:
            d_tr = xr.DataArray(stacks["d"][ti], dims=("year", "lat", "lon"),
                                coords={"year": years[ti], "lat": lats, "lon": lons})
            out["trend"], out["trend_pval"] = self._ols_trend_stats(d_tr)
        if keep_stacks and out["change"] is not None:
            out["_stacks"] = {
                "ref": {f: stacks[f][ri] for f in _FIELDS},
                "fut": {f: stacks[f][fi] for f in _FIELDS},
                "trend": stacks["d"][ti] if ti is not None else None,
                "trend_years": years[ti] if ti is not None else None,
            }
        logger.info("  %s: %d years %s–%s%s", model, years.size,
                    years.min(), years.max(),
                    "" if out["change"] is not None else " (no change window)")
        return out

    def _ensure_masks(self) -> None:
        """Land mask and per-region (cell index, area weight) on the grid."""
        if self._masks_ready:
            return
        lats, lons = self._target_lats, self._target_lons
        self._land = self._common_land_mask(lats, lons)
        areas = compute_latlon_areas(lats, lons)
        land = np.asarray(self._land.values, dtype=bool)
        self._region_cells = []
        for region, rmask in self._region_masks(lats, lons, self._land):
            sel = np.flatnonzero((np.asarray(rmask.values, dtype=bool)
                                  & land).ravel())
            self._region_cells.append((region, sel, areas.ravel()[sel]))
        self._masks_ready = True

    def _series(self, d_stack: np.ndarray) -> dict[str, np.ndarray]:
        """Area-weighted land mean of each yearly D field per region."""
        flat = d_stack.reshape(d_stack.shape[0], -1)
        out = {}
        for region, sel, w in self._region_cells:
            vals = flat[:, sel]
            ok = np.isfinite(vals)
            den = (ok * w).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[region["key"]] = np.where(
                    den > 0, (np.where(ok, vals, 0.0) * w).sum(axis=1) / den,
                    np.nan)
        return out

    # ── Ensemble summaries ─────────────────────────────────────────────

    def _ordered_families(self, members) -> dict[str, list[str]]:
        ordered = [m for m in self.config.models if m in members]
        ordered += [m for m in members if m not in ordered]
        return self.config.get_model_families(ordered) if ordered else {}

    def _family_summaries(self, results) -> None:
        """Family means of the members covering both windows (drops stacks)."""
        members = results["members"]
        lats, lons = results["lat"], results["lon"]
        fams = self._ordered_families(results["full_members"])
        results["families"] = fams
        results["families_all"] = self._ordered_families(list(members))
        fam_out: dict[str, dict] = {}

        def _da(a):
            return xr.DataArray(a, dims=("lat", "lon"),
                                coords={"lat": lats, "lon": lons})

        for fam, mems in fams.items():
            st = [members[m]["_stacks"] for m in mems]
            entry = {"ref": {}, "change": {}, "pval": {}}
            for f in _FIELDS:
                ref = np.mean([s["ref"][f] for s in st], axis=0)
                fut = np.mean([s["fut"][f] for s in st], axis=0)
                entry["ref"][f] = _da(np.nanmean(ref, axis=0))
                entry["change"][f] = _da(np.nanmean(fut, axis=0)
                                         - entry["ref"][f].values)
                entry["pval"][f] = _da(_welch_pvalue(ref, fut))
            tr = [s["trend"] for s in st if s["trend"] is not None]
            entry["trend"] = entry["trend_pval"] = None
            if len(tr) == len(st):
                d_tr = xr.DataArray(
                    np.mean(tr, axis=0), dims=("year", "lat", "lon"),
                    coords={"year": st[0]["trend_years"], "lat": lats, "lon": lons})
                entry["trend"], entry["trend_pval"] = self._ols_trend_stats(d_tr)
            fam_out[fam] = entry
        for s in members.values():
            s.pop("_stacks", None)
        results["family"] = fam_out

    def _cmip6_aggregates(self, results) -> None:
        cm = results["cmip6"]
        mmm: dict[str, Any] = {"ref": None, "change": None, "agree": None,
                               "trend": None, "trend_agree": None}

        def _stack(arrs):
            return xr.concat(arrs, dim="member")

        if results["cmip6_ref"]:
            mmm["ref"] = {f: _stack([cm[m]["ref"][f] for m in results["cmip6_ref"]])
                          .mean("member") for f in _FIELDS}
        ch = results["cmip6_change"]
        if ch:
            mmm["change"], mmm["agree"] = {}, {}
            for f in _FIELDS:
                ens = _stack([cm[m]["change"][f] for m in ch])
                mean = ens.mean("member")
                same = (np.sign(ens) == np.sign(mean)).mean("member")
                mmm["change"][f], mmm["agree"][f] = mean, same
            tr = [cm[m]["trend"] for m in ch if cm[m]["trend"] is not None]
            if tr:
                ens = _stack(tr)
                mean = ens.mean("member")
                mmm["trend"] = mean
                mmm["trend_agree"] = (np.sign(ens) == np.sign(mean)).mean("member")
        results["cmip6_mmm"] = mmm

    def _region_summaries(self, results) -> list[dict]:
        """Regional yearly D series and ΔD per dataset (from the series)."""
        def _dchange(s):
            ri = self._window(s["years"], *self.ref_period)
            fi = self._window(s["years"], *self.fut_period)
            if ri is None or fi is None:
                return None

            def get(key):
                with warnings.catch_warnings():  # all-NaN region → NaN
                    warnings.simplefilter("ignore", RuntimeWarning)
                    return float(np.nanmean(s["series"][key][fi])
                                 - np.nanmean(s["series"][key][ri]))
            return get

        getters = {m: _dchange(s) for m, s in results["members"].items()}
        cgetters = {m: _dchange(s) for m, s in results["cmip6"].items()}
        out = []
        for region, _sel, _w in self._region_cells:
            k = region["key"]
            out.append({
                "key": k, "title": region_title(region),
                "lat": region["lat"], "lon": region["lon"],
                "member_change": {m: g(k) for m, g in getters.items() if g},
                "cmip6_change": {m: g(k) for m, g in cgetters.items() if g},
            })
        return out

    # ── Plot ───────────────────────────────────────────────────────────

    def plot(self, results: dict[str, Any]) -> list[tuple[plt.Figure, dict]]:
        figs: list[tuple[plt.Figure, dict]] = []
        if not results.get("members") and results.get("obs") is None:
            logger.warning("heatwave_hotspots_change: no data — no figures")
            return figs
        has_change = bool(results["full_members"] or results["cmip6_change"])
        if has_change:
            for f in _FIELDS:
                figs.append(self._plot_change_members(results, f))
                figs.append(self._plot_change_family(results, f))
        if results.get("obs") is not None:
            figs.append(self._plot_reference(results))
        if has_change:
            figs.append(self._plot_region_changes(results))
        figs.append(self._plot_region_series(results))
        if any(results["members"][m]["trend"] is not None
               for m in results["full_members"]) or \
                results["cmip6_mmm"]["trend"] is not None:
            figs.append(self._plot_trend(results, family=False))
            figs.append(self._plot_trend(results, family=True))
        if has_change:
            figs.append(self._plot_pdf_change(results))
        return [f for f in figs if f is not None]

    # Map drawing ---------------------------------------------------------

    def _panel(self, ax, field, results, *, cmap, vmin, vmax, hatch=None):
        """Land-only Robinson panel; *hatch* (bool DataArray) is stippled."""
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        lats, lons = results["lat"], results["lon"]
        land = results["land_mask"]
        ax.set_global()
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4)
        lon_p = np.where(lons > 180, lons - 360, lons)
        order = np.argsort(lon_p)
        lon_s = lon_p[order]
        pc = ccrs.PlateCarree()
        shown = field.where(land).isel(lon=order)
        mesh = ax.pcolormesh(lon_s, lats, shown.values, transform=pc, cmap=cmap,
                             vmin=vmin, vmax=vmax, shading="auto", zorder=2,
                             rasterized=True)
        if hatch is not None:
            h = (hatch & land).isel(lon=order).astype(float).assign_coords(
                lon=lon_s)
            # Stipple on a ≤ 1° grid: per-cell hatching of 0.25° is unreadable
            # and slow.
            step = max(1, int(round(1.0 / max(abs(float(lats[1] - lats[0])),
                                               1e-6)))) if len(lats) > 1 else 1
            if step > 1:
                h = h.coarsen(lat=step, lon=step, boundary="trim").mean() > 0.5
                h = h.astype(float)
            if float(h.sum()) > 0:
                with plt.rc_context({"hatch.linewidth": 0.3,
                                     "hatch.color": "0.25"}):
                    ax.contourf(np.asarray(h["lon"]), np.asarray(h["lat"]),
                                h.values, levels=[0.5, 1.5],
                                colors="none", hatches=["...."], transform=pc,
                                zorder=3)
        for region in results["regions"]:
            self._draw_region_box(ax, region, pc)
        return mesh

    def _vmax(self, results, fields, default=1.0) -> float:
        land = results["land_mask"]
        vals = [np.asarray(f.where(land).values).ravel() for f in fields
                if f is not None]
        if not vals:
            return default
        v = np.abs(np.concatenate(vals))
        v = v[np.isfinite(v)]
        return (float(np.nanpercentile(v, 98)) if v.size else 0.0) or default

    def _grid_figure(self, results, panels, *, ncols, suptitle, cblabels):
        """Grid of Robinson panels.  *panels*: ``(title, field, hatch, scale)``;
        *cblabels*: ``{scale: (cmap, vmin, vmax, label)}``; one colourbar per
        scale under the panels that use it."""
        import cartopy.crs as ccrs

        nrows = int(np.ceil(len(panels) / ncols))
        fig = plt.figure(figsize=(4.6 * ncols, 2.7 * nrows + 1.2))
        axes_by_scale: dict[str, list] = {}
        mesh_by_scale: dict[str, Any] = {}
        for i, (title, field, hatch, scale) in enumerate(panels):
            ax = fig.add_subplot(nrows, ncols, i + 1,
                                 projection=ccrs.Robinson(central_longitude=0))
            if field is None:
                ax.axis("off")
                continue
            cmap, vmin, vmax, _ = cblabels[scale]
            mesh = self._panel(ax, field, results, cmap=cmap, vmin=vmin,
                               vmax=vmax, hatch=hatch)
            ax.set_title(title, fontsize=9)
            axes_by_scale.setdefault(scale, []).append(ax)
            mesh_by_scale.setdefault(scale, mesh)
        for scale, axes in axes_by_scale.items():
            cb = fig.colorbar(mesh_by_scale[scale], ax=axes, orientation="horizontal",
                              shrink=0.6, pad=0.04, fraction=0.04, extend="both")
            cb.set_label(cblabels[scale][3], fontsize=8)
            cb.ax.tick_params(labelsize=7)
        fig.suptitle(suptitle, y=0.995)
        return fig

    # Stats ---------------------------------------------------------------

    def _land_stats(self, results, field) -> dict:
        shown = field.where(results["land_mask"])
        return {"land_mean": self._area_mean(results, shown)}

    def _diff_stats(self, results, a, b) -> dict:
        land = results["land_mask"]
        a, b = a.where(land), b.where(land)
        diff = a - b
        msq = self._area_mean(results, diff ** 2)
        return {"mean_diff": self._area_mean(results, diff),
                "rmse": float(np.sqrt(msq)) if msq is not None else None,
                "pattern_corr": self._pattern_corr(results, a, b)}

    def _cmip6_tag(self, results, key="cmip6_change") -> str:
        return f"{results['cmip6_label']} MMM ({len(results[key])})"

    def _windows_text(self) -> str:
        return (f"{self.fut_period[0]}–{self.fut_period[1]} minus "
                f"{self.ref_period[0]}–{self.ref_period[1]}, SSP2-4.5")

    def _common_note(self) -> str:
        return (" Land only (land fraction > 25 %).  Members without an SSP run "
                f"reaching {self.fut_period[1]} are not included.")

    # Figures -------------------------------------------------------------

    def _plot_change_members(self, results, f):
        mm = results["cmip6_mmm"]
        panels, stats = [], {}
        for m in results["full_members"]:
            s = results["members"][m]
            panels.append((m, s["change"][f], s["pval"][f] >= _ALPHA, "c"))
            stats[m] = self._land_stats(results, s["change"][f])
        if mm["change"] is not None:
            panels.append((self._cmip6_tag(results), mm["change"][f],
                           mm["agree"][f] < _AGREEMENT, "c"))
            stats["cmip6_mmm"] = self._land_stats(results, mm["change"][f])
        vmax = self._vmax(results, [p[1] for p in panels])
        label = _FIELD_LABEL[f]
        fig = self._grid_figure(
            results, panels, ncols=3,
            suptitle=f"Heatwave hotspots — change in {label} of daily Tx, members"
                     f"\n({self._windows_text()})",
            cblabels={"c": ("RdBu_r", -vmax, vmax, f"Δ {label} [°C]")})
        meta = self._build_metadata(
            title=f"{self.title} — change in {label}, members",
            figure_id=f"heatwave_hotspots_change_{f}_members",
            models=results["full_members"] + results["cmip6_change"],
            description=(
                f"Change of the 20-year mean of the yearly {label} of daily "
                f"maximum temperature ({self._windows_text()}) for each EERIE "
                "member covering both windows, and the CMIP6 multi-model mean.  "
                "Members hatched where the change is not significant (Welch "
                "t-test of the yearly values, p ≥ 0.05); CMIP6 MMM hatched where "
                "fewer than 2/3 of the models agree on the sign."
                + self._common_note()),
            period=self.fut_period, plot_type="map",
            summary_statistics=stats,
            extra={"reference_period": list(self.ref_period),
                   "future_period": list(self.fut_period),
                   "field": f},
        )
        return fig, meta

    def _plot_change_family(self, results, f):
        mm = results["cmip6_mmm"]
        fams = results["families"]
        panels, stats = [], {}
        for fam, mems in fams.items():
            e = results["family"][fam]
            panels.append((family_label(fam, len(mems), bold=False),
                           e["change"][f], e["pval"][f] >= _ALPHA, "c"))
            stats[fam] = self._land_stats(results, e["change"][f])
        if mm["change"] is not None:
            panels.append((self._cmip6_tag(results), mm["change"][f],
                           mm["agree"][f] < _AGREEMENT, "c"))
            stats["cmip6_mmm"] = self._land_stats(results, mm["change"][f])
        ncols = max(len(panels), 1)
        vmax = self._vmax(results, [p[1] for p in panels])
        scales = {"c": ("RdBu_r", -vmax, vmax, f"Δ {_FIELD_LABEL[f]} [°C]")}
        if mm["change"] is not None and fams:
            diffs = []
            for fam, mems in fams.items():
                d = results["family"][fam]["change"][f] - mm["change"][f]
                diffs.append((f"{fam} − {results['cmip6_label']} MMM", d, None, "d"))
                stats[fam].update({f"vs_cmip6_{k}": v for k, v in self._diff_stats(
                    results, results["family"][fam]["change"][f],
                    mm["change"][f]).items()})
            diffs += [("", None, None, "d")] * (ncols - len(diffs))
            panels += diffs
            dv = self._vmax(results, [p[1] for p in diffs])
            scales["d"] = ("PuOr_r", -dv, dv,
                           f"family − {results['cmip6_label']} MMM [°C]")
        label = _FIELD_LABEL[f]
        fig = self._grid_figure(
            results, panels, ncols=ncols,
            suptitle=f"Heatwave hotspots — change in {label} of daily Tx, model-family "
                     f"means\n({self._windows_text()})",
            cblabels=scales)
        meta = self._build_metadata(
            title=f"{self.title} — change in {label}, family means",
            figure_id=f"heatwave_hotspots_change_{f}_family",
            models=results["full_members"] + results["cmip6_change"],
            description=(
                f"Top row: change of the 20-year mean yearly {label} of daily "
                f"maximum temperature ({self._windows_text()}) for each EERIE "
                "model family (mean of its members covering both windows) and "
                "the CMIP6 MMM; family means hatched where not significant "
                "(Welch t-test on the family-mean yearly values, p ≥ 0.05), "
                "CMIP6 MMM where fewer than 2/3 of the models agree on the sign.  "
                "Bottom row: family mean minus CMIP6 MMM change, with mean "
                "difference, RMSE and pattern correlation over land in the "
                "statistics." + self._common_note()),
            period=self.fut_period, plot_type="map",
            summary_statistics=stats,
            extra={"reference_period": list(self.ref_period),
                   "future_period": list(self.fut_period), "field": f,
                   "ensemble_mode": "per_family",
                   "model_families": {k: list(v) for k, v in fams.items()}},
        )
        return fig, meta

    def _plot_reference(self, results):
        obs = results["obs"]
        if obs["ref"] is None:
            return None
        obs_label = obs_ref_label(self.config, "tasmax")
        era5 = obs["ref"]["d"]
        mm = results["cmip6_mmm"]
        fams = self._ordered_families(
            [m for m, s in results["members"].items() if s["ref"] is not None])
        panels = [(f"{obs_label} {self.ref_period[0]}–{self.ref_period[1]}",
                   era5, None, "abs")]
        stats = {obs_label: self._land_stats(results, era5)}
        for fam, mems in fams.items():
            mean = xr.concat([results["members"][m]["ref"]["d"] for m in mems],
                             dim="member").mean("member")
            panels.append((f"{family_label(fam, len(mems), bold=False)} − "
                           f"{obs_label}", mean - era5, None, "bias"))
            stats[fam] = self._diff_stats(results, mean, era5)
        if mm["ref"] is not None:
            panels.append((f"{self._cmip6_tag(results, 'cmip6_ref')} − "
                           f"{obs_label}", mm["ref"]["d"] - era5, None, "bias"))
            stats["cmip6_mmm"] = self._diff_stats(results, mm["ref"]["d"], era5)
        hi = self._vmax(results, [era5])
        bv = self._vmax(results, [p[1] for p in panels[1:]] or [era5])
        label = _FIELD_LABEL["d"]
        fig = self._grid_figure(
            results, panels, ncols=min(len(panels), 3),
            suptitle=f"Heatwave hotspots — reference {label} "
                     f"({self.ref_period[0]}–{self.ref_period[1]}) and biases",
            cblabels={"abs": ("magma_r", 0.0, hi, f"{label} [°C]"),
                      "bias": ("RdBu_r", -bv, bv, f"bias [°C]")})
        meta = self._build_metadata(
            title=f"{self.title} — reference tail width and biases",
            figure_id="heatwave_hotspots_change_reference",
            models=list(results["members"]) + results["cmip6_ref"],
            description=(
                f"Mean yearly {label} of daily maximum temperature over "
                f"{self.ref_period[0]}–{self.ref_period[1]} in {obs_label}, and "
                "the biases of each EERIE model-family mean (all members with "
                "historical data) and of the CMIP6 MMM over every historical "
                "model with daily tasmax.  Statistics: mean bias, RMSE and "
                "pattern correlation over land.  Land only."),
            period=self.ref_period, plot_type="map",
            summary_statistics=stats,
        )
        return fig, meta

    def _family_color(self, mems):
        return self.config.get_model_color(mems[0])

    def _plot_region_changes(self, results):
        regions = results["regions"]
        fams = results["families"]
        label = results["cmip6_label"]
        ncols = 5
        nrows = int(np.ceil(len(regions) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.8 * nrows),
                                 squeeze=False)
        stats = {}
        names = list(fams) + ([f"{label}"] if results["cmip6_change"] else [])
        for i, r in enumerate(regions):
            ax = axes[i // ncols][i % ncols]
            st = {}
            for j, (fam, mems) in enumerate(fams.items()):
                vals = [r["member_change"][m] for m in mems
                        if r["member_change"].get(m) is not None]
                if not vals:
                    continue
                c = self._family_color(mems)
                ax.bar(j, np.mean(vals), color=c, alpha=0.45, width=0.6)
                ax.scatter(np.full(len(vals), j), vals, color=c, s=14, zorder=3,
                           edgecolor="k", linewidth=0.3)
                st[fam] = {"family_mean": float(np.mean(vals)),
                           "members": dict(zip([m for m in mems
                                                if r["member_change"].get(m) is not None],
                                               map(float, vals)))}
            cvals = [v for v in r["cmip6_change"].values() if v is not None
                     and np.isfinite(v)]
            if cvals:
                j = len(fams)
                ax.boxplot([cvals], positions=[j], widths=0.5, whis=(5, 95),
                           showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor="0.85"),
                           medianprops=dict(color="k"))
                ax.scatter([j], [np.mean(cvals)], marker="D", color="k", s=14,
                           zorder=4)
                st[label] = {"mmm": float(np.mean(cvals)),
                             "p05": float(np.percentile(cvals, 5)),
                             "p95": float(np.percentile(cvals, 95)),
                             "n": len(cvals)}
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
            ax.set_title(f"{chr(97 + i)}) {r['title']}", fontsize=9)
            ax.tick_params(axis="y", labelsize=7)
            ax.grid(True, axis="y", alpha=0.3)
            if i % ncols == 0:
                ax.set_ylabel("Δ P99−P87.5 [°C]", fontsize=8)
            stats[r["title"]] = st
        for j in range(len(regions), nrows * ncols):
            axes[j // ncols][j % ncols].axis("off")
        fig.suptitle(f"Heatwave hotspots — regional change in tail width "
                     f"({self._windows_text()})", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        meta = self._build_metadata(
            title=f"{self.title} — regional change in tail width",
            figure_id="heatwave_hotspots_change_regions",
            models=results["full_members"] + results["cmip6_change"],
            description=(
                "Change of the area-weighted regional (land) mean yearly "
                f"P99−P87.5 of daily Tx ({self._windows_text()}).  Per EERIE "
                "family: member dots and the family-mean bar.  CMIP6: box of "
                "the models (5–95 % whiskers) and the multi-model mean "
                "(diamond).  Regions with an elevation threshold use only cells "
                "above it." + self._common_note()),
            period=self.fut_period, plot_type="bar",
            summary_statistics=stats,
            extra={"ensemble_mode": "per_family",
                   "model_families": {k: list(v) for k, v in fams.items()}},
        )
        return fig, meta

    def _plot_region_series(self, results):
        regions = results["regions"]
        obs = results["obs"]
        obs_label = obs_ref_label(self.config, "tasmax")
        fams_all = results["families_all"]
        full = set(results["full_members"])
        label = results["cmip6_label"]
        ncols = 5
        nrows = int(np.ceil(len(regions) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows),
                                 squeeze=False)
        cm = results["cmip6"]
        cyears = np.arange(int(self.ref_period[0]), int(self.ssp_load_period[1]) + 1)
        stats = {}
        for i, r in enumerate(regions):
            ax = axes[i // ncols][i % ncols]
            k = r["key"]
            for y0, y1 in (self.ref_period, self.fut_period):
                ax.axvspan(int(y0) - 0.5, int(y1) + 0.5, color="khaki", alpha=0.25,
                           lw=0, zorder=0)
            rows = []
            for m in results["cmip6_change"]:
                s = cm[m]
                row = np.full(cyears.size, np.nan)
                pos = np.searchsorted(cyears, s["years"])
                ok = (pos < cyears.size) & (cyears[np.minimum(pos, cyears.size - 1)]
                                            == s["years"])
                row[pos[ok]] = s["series"][k][ok]
                rows.append(row)
            if rows:
                arr = np.vstack(rows)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    ax.fill_between(cyears, np.nanmin(arr, 0), np.nanmax(arr, 0),
                                    color="grey", alpha=0.25, lw=0, zorder=1,
                                    label=f"{label} range ({len(rows)})")
                    ax.plot(cyears, np.nanmean(arr, 0), color="grey", ls="--",
                            lw=1.4, zorder=2, label=f"{label} MMM")
            for fam, mems in fams_all.items():
                c = self._family_color(mems)
                for m in mems:
                    s = results["members"][m]
                    ax.plot(s["years"], s["series"][k], color=c, lw=0.7,
                            alpha=0.45, zorder=3)
                fm = [m for m in mems if m in full]
                if fm:
                    yrs = results["members"][fm[0]]["years"]
                    if all(np.array_equal(results["members"][m]["years"], yrs)
                           for m in fm):
                        mean = np.mean([results["members"][m]["series"][k]
                                        for m in fm], axis=0)
                        ax.plot(yrs, mean, color=c, lw=2.0, zorder=4,
                                label=family_label(fam, len(fm), bold=False))
            if obs is not None:
                ax.plot(obs["years"], obs["series"][k], color="tab:red", lw=1.8,
                        zorder=5, label=obs_label)
                in_ref = ((obs["years"] >= int(self.ref_period[0]))
                          & (obs["years"] <= int(self.ref_period[1])))
                vals = obs["series"][k][in_ref]
                stats[r["title"]] = {
                    "obs_last_year": int(obs["years"].max()),
                    "obs_mean_ref": (float(np.nanmean(vals))
                                     if np.isfinite(vals).any() else None),
                }
            ax.set_title(f"{chr(97 + i)}) {r['title']}", fontsize=9)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=7)
            if i % ncols == 0:
                ax.set_ylabel("P99−P87.5 Tx [°C]", fontsize=8)
        for j in range(len(regions), nrows * ncols):
            axes[j // ncols][j % ncols].axis("off")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.suptitle(f"Heatwave hotspots — regional tail width "
                     f"{self.ref_period[0]}–{self.ssp_load_period[1]} "
                     "(historical + SSP2-4.5)", y=0.995)
        fig.tight_layout(rect=[0, 0.07, 1, 0.97])
        fig.legend(handles, labels, loc="lower center",
                   ncol=min(6, max(len(labels), 1)), fontsize=8,
                   bbox_to_anchor=(0.5, 0.0))
        obs_end = int(obs["years"].max()) if obs is not None else None
        meta = self._build_metadata(
            title=f"{self.title} — regional tail-width time series",
            figure_id="heatwave_hotspots_change_regions_timeseries",
            models=list(results["members"]) + results["cmip6_change"],
            description=(
                "Area-weighted regional (land) mean yearly P99−P87.5 of daily "
                f"Tx, historical then SSP2-4.5.  {obs_label} in red"
                + (f" (to {obs_end})" if obs_end else "") +
                "; EERIE members thin (members whose SSP run stops early end "
                "there), family means of the members covering both windows "
                "thick; CMIP6 range (grey) and MMM (dashed).  Shaded: the "
                f"reference ({self.ref_period[0]}–{self.ref_period[1]}) and "
                f"future ({self.fut_period[0]}–{self.fut_period[1]}) windows."),
            period=(self.ref_period[0], self.ssp_load_period[1]),
            plot_type="timeseries",
            summary_statistics=stats,
            extra={"ensemble_mode": "per_family",
                   "model_families": {k: list(v) for k, v in fams_all.items()}},
        )
        return fig, meta

    def _plot_trend(self, results, *, family: bool):
        mm = results["cmip6_mmm"]
        panels, stats = [], {}
        if family:
            for fam, mems in results["families"].items():
                e = results["family"][fam]
                if e["trend"] is None:
                    continue
                panels.append((family_label(fam, len(mems), bold=False),
                               e["trend"], e["trend_pval"] >= _ALPHA, "t"))
                stats[fam] = self._land_stats(results, e["trend"])
        else:
            for m in results["full_members"]:
                s = results["members"][m]
                if s["trend"] is None:
                    continue
                panels.append((m, s["trend"], s["trend_pval"] >= _ALPHA, "t"))
                stats[m] = self._land_stats(results, s["trend"])
        if mm["trend"] is not None:
            panels.append((self._cmip6_tag(results), mm["trend"],
                           mm["trend_agree"] < _AGREEMENT, "t"))
            stats["cmip6_mmm"] = self._land_stats(results, mm["trend"])
        if not panels:
            return None
        vmax = self._vmax(results, [p[1] for p in panels], default=0.5)
        t0, t1 = self.trend_period
        kind = "model-family means" if family else "members"
        fig = self._grid_figure(
            results, panels, ncols=min(len(panels), 3 if not family else 4),
            suptitle=f"Heatwave hotspots — tail-width trend {t0}–{t1} "
                     f"(SSP2-4.5), {kind}",
            cblabels={"t": ("RdBu_r", -vmax, vmax, self._TREND_CBLABEL)})
        meta = self._build_metadata(
            title=f"{self.title} — tail-width trend {t0}–{t1}, {kind}",
            figure_id=("heatwave_hotspots_change_trend_family" if family
                       else "heatwave_hotspots_change_trend_members"),
            models=results["full_members"] + results["cmip6_change"],
            description=(
                f"Linear trend of the yearly P99−P87.5 of daily Tx over {t0}–{t1} "
                f"(SSP2-4.5) for the EERIE {kind} and the CMIP6 MMM "
                "(°C/decade).  Hatched where the trend is not significant "
                "(p ≥ 0.05; for the family means the trend of the family-mean "
                "series) or, for the CMIP6 MMM, where fewer than 2/3 of the "
                "models agree on the sign.  Unlike the 1980–2014 trend maps "
                "there is no P87.5-trend mask." + self._common_note()),
            period=self.trend_period, plot_type="map",
            summary_statistics=stats,
        )
        return fig, meta

    def _plot_pdf_change(self, results):
        land = results["land_mask"]
        w_all = xr.DataArray(results["areas"], dims=("lat", "lon"),
                             coords={"lat": results["lat"], "lon": results["lon"]})

        def _vals(field):
            ok = land & np.isfinite(field)
            return (np.asarray(field.where(ok).values).ravel(),
                    np.asarray(w_all.where(ok).values).ravel())

        curves = []
        for fam, mems in results["families"].items():
            curves.append((family_label(fam, len(mems), bold=False),
                           results["family"][fam]["change"]["d"],
                           self._family_color(mems), "-", 2.0))
        mm = results["cmip6_mmm"]
        if mm["change"] is not None:
            curves.append((self._cmip6_tag(results), mm["change"]["d"], "k", "--",
                           1.8))
        allv = np.concatenate([_vals(c[1])[0] for c in curves])
        allv = allv[np.isfinite(allv)]
        lim = float(np.nanpercentile(np.abs(allv), 99.5)) if allv.size else 1.0
        bins = np.linspace(-lim, lim, 81)
        centres = 0.5 * (bins[1:] + bins[:-1])
        fig, ax = plt.subplots(figsize=(8, 5))
        stats = {}
        for m in results["cmip6_change"]:
            v, w = _vals(results["cmip6"][m]["change"]["d"])
            ok = np.isfinite(v)
            h, _ = np.histogram(v[ok], bins=bins, weights=w[ok], density=True)
            ax.plot(centres, h, color="0.6", lw=0.5, alpha=0.6, zorder=1)
        for name, field, color, ls, lw in curves:
            v, w = _vals(field)
            ok = np.isfinite(v)
            if not ok.any():
                continue
            h, _ = np.histogram(v[ok], bins=bins, weights=w[ok], density=True)
            ax.plot(centres, h, color=color, ls=ls, lw=lw, label=name, zorder=3)
            mean = float(np.average(v[ok], weights=w[ok]))
            stats[name] = {"land_mean": mean,
                           "land_fraction_positive":
                               float(w[ok][v[ok] > 0].sum() / w[ok].sum())}
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("Δ P99−P87.5 of daily Tx [°C]")
        ax.set_ylabel("Area-weighted density (land)")
        ax.set_title(f"Heatwave hotspots — land distribution of the tail-width "
                     f"change\n({self._windows_text()}); thin grey: CMIP6 models",
                     fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        meta = self._build_metadata(
            title=f"{self.title} — land distribution of the tail-width change",
            figure_id="heatwave_hotspots_change_pdf",
            models=results["full_members"] + results["cmip6_change"],
            description=(
                "Area-weighted probability density over land of the change in "
                f"yearly P99−P87.5 of daily Tx ({self._windows_text()}) for each "
                "EERIE family mean, the CMIP6 MMM (dashed) and every CMIP6 model "
                "(thin grey).  Statistics: land mean and the land fraction with "
                "a widening tail." + self._common_note()),
            period=self.fut_period, plot_type="distribution",
            summary_statistics=stats,
        )
        return fig, meta

    # ── NetCDF export ──────────────────────────────────────────────────

    def _export_netcdf(self, results) -> None:
        try:
            out = {}

            def _put(prefix, entry):
                if entry.get("change") is not None:
                    for f in _FIELDS:
                        out[f"{prefix}_{f}_change"] = entry["change"][f]
                        if entry.get("pval") is not None:
                            out[f"{prefix}_{f}_change_pval"] = entry["pval"][f]
                if entry.get("ref") is not None:
                    out[f"{prefix}_d_ref"] = entry["ref"]["d"]
                if entry.get("trend") is not None:
                    out[f"{prefix}_d_trend"] = entry["trend"]

            if results.get("obs") is not None:
                _put("obs_" + results["ref_model"], results["obs"])
            for m, s in results["members"].items():
                _put(m, s)
            for fam, e in results["family"].items():
                _put(f"family_{fam}", e)
            mm = results["cmip6_mmm"]
            _put("cmip6_mmm", {"change": mm["change"], "ref": mm["ref"],
                               "trend": mm["trend"]})
            if mm["change"] is not None:
                out["cmip6_mmm_d_change_sign_agreement"] = mm["agree"]["d"]
            safe = {k.replace("/", "_").replace(" ", "_").replace("-", "_"): v
                    for k, v in out.items()}
            ds = xr.Dataset(safe).assign_coords(
                land_mask=results["land_mask"]).assign_attrs(
                title=f"{self.title} ({self._windows_text()})",
                reference_period=f"{self.ref_period[0]}-{self.ref_period[1]}",
                future_period=f"{self.fut_period[0]}-{self.fut_period[1]}",
                trend_period=f"{self.trend_period[0]}-{self.trend_period[1]}",
                units="degC (changes, reference), degC/decade (trends)",
                cmip6_change_models=", ".join(results["cmip6_change"]),
                cmip6_reference_models=", ".join(results["cmip6_ref"]),
            )
            path = (self._netcdf_dir /
                    f"hotspots_change_{self.ref_period[0]}-{self.ref_period[1]}_"
                    f"{self.fut_period[0]}-{self.fut_period[1]}.nc")
            path.parent.mkdir(parents=True, exist_ok=True)
            write_netcdf(ds, path)
            logger.info("  Saved %s", path)
        except Exception:  # noqa: BLE001 — export must not break the run
            logger.warning("NetCDF export failed for %s", self.name, exc_info=True)
