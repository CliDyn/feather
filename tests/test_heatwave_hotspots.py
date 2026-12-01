# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for HeatwaveHotspotsDiag — extreme-heat tail-widening (PNAS Fig 2–4)."""

import numpy as np
import pytest
import xarray as xr

from feather.config import FeatherConfig, ModelConfig
from feather.diag.registry import get_diagnostic, list_diagnostics
from feather.diag.heatwave_hotspots import HeatwaveHotspotsDiag, _REGIONS


# ── Fixtures / builders ──────────────────────────────────────────────────────

def _make_config(tmp_path, models=("ERA5", "ModelA", "ModelB")):
    return FeatherConfig(
        model_catalogs={},
        models=list(models),
        obs_root="",
        obs_datasets={},
        cmip6={"enabled": False},
        dask={},
        nereus={"influence_radius": 1_000_000, "resolution": 1.0},
        output_dir=str(tmp_path / "output"),
        data_source={"type": "cmor", "root": str(tmp_path)},
        project={"extremes_obs_reference": "ERA5", "period": ["1980", "1984"]},
        model_configs={
            m: ModelConfig(name=m, grids={"sfc": "latlon"}, color="#1f77b4")
            for m in models
        },
    )


def _make_daily_tasmax(n_years=5, base_k=300.0, seed=0):
    """Synthetic daily tasmax on a small lat/lon grid with a widening tail."""
    rng = np.random.default_rng(seed)
    lat = np.array([-45.0, -15.0, 15.0, 45.0], dtype=np.float32)
    lon = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0], dtype=np.float32)
    nlat, nlon = len(lat), len(lon)
    n_days = n_years * 365
    time = xr.cftime_range("1980-01-01", periods=n_days, freq="D", calendar="noleap")
    years = np.asarray(time.year)
    data = np.empty((n_days, nlat, nlon), dtype=np.float32)
    for i, yr in enumerate(years):
        spread = 5.0 + 2.0 * (yr - 1980)  # widening upper tail over time
        data[i] = base_k + rng.normal(0, spread, size=(nlat, nlon))
    return xr.DataArray(
        data, dims=["time", "lat", "lon"],
        coords={"time": time, "lat": lat, "lon": lon},
    )


class MockCMORLoader:
    def __init__(self, da):
        self._da = da

    def load_var(self, model, variable, *, table=None, period=None, time_mean=False):
        if variable == "sftlf":
            raise FileNotFoundError("no sftlf")
        da = self._da
        if period:
            da = da.sel(time=slice(period[0], period[1]))
        return da


class _FakeInterp:
    """Identity interpolator: source grid == target grid (small lat/lon)."""

    def __init__(self, lat, lon):
        self._shape = (len(lat), len(lon))
        self.target_lon, self.target_lat = np.meshgrid(lon, lat)

    def __call__(self, raveled):
        return np.asarray(raveled).reshape(self._shape)


@pytest.fixture
def diag(tmp_path, monkeypatch):
    cfg = _make_config(tmp_path)
    da = _make_daily_tasmax()
    d = HeatwaveHotspotsDiag(
        MockCMORLoader(da), None, cfg,
        period=("1980", "1984"), n_bootstrap=200,
    )
    # Stub nereus regridding with an identity interpolator on the small grid.
    lat = np.asarray(da["lat"]); lon = np.asarray(da["lon"])

    def _fake_probe(values, slon, slat, resolution, influence_radius):
        interp = _FakeInterp(lat, lon)
        return interp(values), interp

    monkeypatch.setattr(
        "feather.diag.heatwave_hotspots.nr_regrid_probe", _fake_probe,
    )
    # Force land-mask fallback to "all land" (avoid host-dependent Berkeley file).
    monkeypatch.setattr(
        "feather.diag.heatwave_hotspots._BE_LANDMASK_PATH",
        tmp_path / "no_such_landmask.nc",
    )
    return d


# ── Registration ─────────────────────────────────────────────────────────────

def test_registered():
    names = [d["name"] for d in list_diagnostics()]
    assert "heatwave_hotspots" in names
    cls = get_diagnostic("heatwave_hotspots")
    assert cls.variables == ["tasmax"]
    assert cls.group == "extremes"


def test_region_set_count():
    assert len(_REGIONS) == 20
    keys = {r["key"] for r in _REGIONS}
    assert keys >= {"europe", "siberia", "nafrica"}
    assert keys >= {"alps", "hma", "hma_high", "alaska", "kilikenya", "philippines",
                    "safrica", "congo", "laplata", "amazon"}
    elev = {r["key"]: r["min_elev"] for r in _REGIONS if "min_elev" in r}
    assert elev == {"alps": 1500, "hma_high": 3000, "alaska": 1000,
                    "kilikenya": 2000}
    hma = next(r for r in _REGIONS if r["key"] == "hma")
    assert hma["lat"] == (27, 42)  # includes the Tarim Basin, no threshold


# ── Percentile computation ───────────────────────────────────────────────────

def test_compute_percentiles_orders(diag):
    da = _make_daily_tasmax()
    ds = diag._compute_percentiles(da)
    assert set(ds.data_vars) == {"p99", "p875"}
    assert ds["p99"].dims == ("year", "lat", "lon")
    assert ds.sizes["year"] == 5
    # The 99th percentile is always >= the 87.5th percentile.
    assert bool((ds["p99"] >= ds["p875"]).all())


def test_compute_percentiles_empty_raises(diag):
    da = _make_daily_tasmax()
    diag.period = ("2050", "2051")  # no data in this window
    with pytest.raises(ValueError):
        diag._compute_percentiles(da.sel(time=slice("2050", "2051")))


# ── Trend statistics ─────────────────────────────────────────────────────────

def test_ols_trend_stats_recovers_slope():
    years = np.arange(1980, 1990)
    lat = np.array([0.0, 10.0]); lon = np.array([0.0, 20.0, 40.0])
    # D increases by 0.3 per year everywhere → 3.0 per decade.
    base = (years - 1980) * 0.3
    data = np.broadcast_to(base[:, None, None], (len(years), 2, 3)).astype(float)
    stack = xr.DataArray(
        data, dims=("year", "lat", "lon"),
        coords={"year": years, "lat": lat, "lon": lon},
    )
    slope, pval = HeatwaveHotspotsDiag._ols_trend_stats(stack)
    assert slope.dims == ("lat", "lon")
    np.testing.assert_allclose(slope.values, 3.0, atol=1e-6)
    assert bool((pval.values < 0.05).all())  # perfect trend → significant


def test_slope_nan_safe():
    assert np.isnan(HeatwaveHotspotsDiag._slope(np.array([1.0]), np.array([2.0])))
    s = HeatwaveHotspotsDiag._slope(np.arange(5.0), 2 * np.arange(5.0))
    assert abs(s - 2.0) < 1e-9


def test_bootstrap_ci_brackets_trend(diag):
    rng = np.random.default_rng(1)
    x = np.arange(1980.0, 2000.0)
    y = (x - 1980) * 0.5 + rng.normal(0, 0.05, size=len(x))
    lo, hi = diag._bootstrap_ci(x, y, rng)
    assert lo <= hi
    assert lo <= 0.5 <= hi  # CI brackets the true slope (~0.5/yr)


# ── Region geometry ──────────────────────────────────────────────────────────

def test_region_box_mask_prime_meridian(diag):
    lats = np.array([50.0, 55.0])
    lons = np.array([2.0, 8.0, 200.0, 358.0])  # 0..360 convention
    europe = next(r for r in _REGIONS if r["key"] == "europe")  # lon (-5, 12)
    mask = diag._region_box_mask(lats, lons, europe)
    # 2°E, 8°E, 358°E(=-2) inside; 200°E outside.
    assert bool(mask.sel(lon=2.0).all())
    assert bool(mask.sel(lon=358.0).all())
    assert not bool(mask.sel(lon=200.0).any())


def test_region_box_mask_simple(diag):
    lats = np.array([30.0, 60.0])
    lons = np.array([100.0, 300.0])
    china = next(r for r in _REGIONS if r["key"] == "china")  # lat(27,37) lon(95,110)
    mask = diag._region_box_mask(lats, lons, china)
    assert bool(mask.sel(lat=30.0, lon=100.0))
    assert not bool(mask.sel(lat=60.0, lon=300.0))


def test_regional_series_area_weighted(diag):
    lats = np.array([10.0, 20.0]); lons = np.array([100.0, 105.0])
    years = np.arange(1980, 1983)
    d = xr.DataArray(
        np.ones((3, 2, 2)) * 4.0, dims=("year", "lat", "lon"),
        coords={"year": years, "lat": lats, "lon": lons},
    )
    region_mask = xr.DataArray(np.ones((2, 2), bool), dims=("lat", "lon"),
                               coords={"lat": lats, "lon": lons})
    land = region_mask
    areas = np.ones((2, 2))
    series = diag._regional_series(d, region_mask, land, areas)
    np.testing.assert_allclose(series, 4.0)


# ── Land mask fallback ───────────────────────────────────────────────────────

def test_common_land_mask_all_land_fallback(diag):
    lats = np.array([0.0, 30.0]); lons = np.array([10.0, 200.0])
    mask = diag._common_land_mask(lats, lons)
    assert bool(mask.all())  # no sftlf, no Berkeley → all land


# ── End-to-end compute + plot (stubbed regridding) ───────────────────────────

def test_compute_and_plot_smoke(diag):
    results = diag.compute()
    assert results["ref_model"] == "ERA5"
    assert set(results["models"]) == {"ModelA", "ModelB"}
    # No ERA5_OROG configured → the 4 elevation-filtered regions are skipped.
    assert len(results["regions"]) == 16  # 20 - 4
    assert not any(r["min_elev"] for r in results["regions"])
    assert results["trend_d"]["ERA5"].dims == ("lat", "lon")
    # tail-widening trend should be positive (we built a widening distribution)
    assert float(np.nanmean(results["trend_d"]["ERA5"].values)) > 0

    figs = diag.plot(results)
    fig_ids = {meta["figure_id"] for _, meta in figs}
    assert fig_ids == set(HeatwaveHotspotsDiag._FIG_IDS)
    import matplotlib.pyplot as plt
    for fig, _ in figs:
        plt.close(fig)


def test_nc_checkpoint_roundtrip(diag, tmp_path):
    da = _make_daily_tasmax()
    ds = diag._compute_percentiles(da)
    diag._save_nc("ModelA", ds)
    assert diag._nc_path("ModelA").exists()
    reloaded = diag._load_or_compute_percs("ModelA")
    assert {"p99", "p875"}.issubset(reloaded.data_vars)
    np.testing.assert_allclose(reloaded["p99"].values, ds["p99"].values)


# ── Daily CMIP6 discovery + envelope ─────────────────────────────────────────

class _MultiLoader:
    """Loader serving a {model: daily DataArray} mapping (period-sliced)."""

    def __init__(self, mapping):
        self._m = mapping

    def load_var(self, model, variable, *, table=None, period=None,
                 time_mean=False):
        da = self._m[model]
        if period:
            da = da.sel(time=slice(period[0], period[1]))
        return da


def test_discover_daily_models(tmp_path):
    from feather.data.cmip6_nc_loader import discover_daily_models

    root = tmp_path / "CMIP6"
    base = (root / "CMIP" / "TEST-INST" / "TEST-MODEL" / "historical"
            / "r1i1p1f1" / "day" / "tasmax" / "gn" / "v20200101")
    base.mkdir(parents=True)
    (base / "tasmax_day_TEST-MODEL_historical_r1i1p1f1_gn_198001-201412.nc").touch()
    # A model that only has daily tas (no tasmax) must be skipped.
    other = (root / "CMIP" / "X" / "NO-TX" / "historical" / "r1i1p1f1"
             / "day" / "tas" / "gn" / "v1")
    other.mkdir(parents=True)
    (other / "tas.nc").touch()

    mcs = discover_daily_models(
        root, experiment="historical", table="day", variable="tasmax",
    )
    assert [m.name for m in mcs] == ["TEST-MODEL"]
    mc = mcs[0]
    assert mc.institution == "TEST-INST"
    assert mc.variant == "r1i1p1f1"
    assert mc.grid_dir == "gn"
    assert mc.grids == {"sfc": "latlon"}
    assert mc.experiments == ["historical"]


def test_discover_daily_models_exclude_and_cap(tmp_path):
    from feather.data.cmip6_nc_loader import discover_daily_models

    root = tmp_path / "CMIP6"
    for inst, model in [("I1", "M-AAA"), ("I2", "M-BBB"), ("I3", "M-CCC")]:
        d = (root / "CMIP" / inst / model / "historical" / "r1i1p1f1"
             / "day" / "tasmax" / "gn" / "v1")
        d.mkdir(parents=True)
        (d / "f.nc").touch()
    excl = discover_daily_models(
        root, experiment="historical", table="day", variable="tasmax",
        exclude=("M-BBB",),
    )
    assert [m.name for m in excl] == ["M-AAA", "M-CCC"]
    capped = discover_daily_models(
        root, experiment="historical", table="day", variable="tasmax",
        max_models=1,
    )
    assert len(capped) == 1


def test_for_models_factory_isolates_config(tmp_path):
    from feather.data.cmip6_nc_loader import CMIP6NCLoader

    cfg = _make_config(tmp_path)
    mcs = [ModelConfig(name="CM1", institution="I", variant="r1i1p1f1",
                       grids={"sfc": "latlon"}, experiments=["historical"])]
    loader = CMIP6NCLoader.for_models(cfg, mcs, root="/some/root")
    assert loader.model_names == ["CM1"]
    assert str(loader._root) == "/some/root"
    # The original config (and EERIE model list) must be untouched.
    assert "CM1" not in cfg.model_configs


def test_cmip6_nc_path_tagged(diag):
    p = diag._nc_path("CM1", tag="cmip6")
    assert p.name.startswith("cmip6_CM1_percs_")
    assert diag._nc_path("CM1").name.startswith("CM1_percs_")


def test_cmip6_envelope_compute_and_plot(diag):
    # Attach a synthetic daily CMIP6 ensemble on the same small grid so the
    # identity interpolator (monkeypatched in the fixture) applies.
    diag._cmip6_loader = _MultiLoader({
        "CM1": _make_daily_tasmax(seed=1),
        "CM2": _make_daily_tasmax(seed=2),
    })
    diag._cmip6_models = ["CM1", "CM2"]

    results = diag.compute()
    assert results["cmip6_models"] == ["CM1", "CM2"]
    assert results["cmip6_mmm_trend"].dims == ("lat", "lon")
    assert results["cmip6_env_min"] is not None
    assert results["cmip6_env_max"] is not None
    # Envelope brackets the MMM everywhere.
    assert bool((results["cmip6_env_min"] <= results["cmip6_mmm_trend"]).all())
    assert bool((results["cmip6_env_max"] >= results["cmip6_mmm_trend"]).all())
    # Per-region CMIP6 series + trends present.
    assert set(results["regions"][0]["cmip6_series"]) == {"CM1", "CM2"}
    assert set(results["regions"][0]["cmip6_trends"]) == {"CM1", "CM2"}

    # CMIP6 percentile checkpoints saved with the cmip6_ prefix.
    assert diag._nc_path("CM1", tag="cmip6").exists()

    figs = diag.plot(results)
    fig_ids = {meta["figure_id"] for _, meta in figs}
    assert {
        "heatwave_hotspots_cmip6_mmm_map",
        "heatwave_hotspots_cmip6_discrepancy",
        "heatwave_hotspots_eerie_vs_cmip6",
    } <= fig_ids
    import matplotlib.pyplot as plt
    for fig, _ in figs:
        plt.close(fig)


def test_no_cmip6_keeps_base_figures(diag):
    """Without a CMIP6 loader, only the 5 base figures are produced."""
    assert diag._cmip6_models == []
    results = diag.compute()
    assert results["cmip6_models"] == []
    fig_ids = {meta["figure_id"] for _, meta in diag.plot(results)}
    assert fig_ids == set(HeatwaveHotspotsDiag._FIG_IDS)
    import matplotlib.pyplot as plt
    plt.close("all")


# ── Per-family ensemble mode ─────────────────────────────────────────────────

_FAMILY_MODELS = ("ERA5", "FamA", "FamA-r2", "FamA-r3", "FamB", "FamB-r2", "Solo")


@pytest.fixture
def family_diag(tmp_path, monkeypatch):
    cfg = _make_config(tmp_path, models=_FAMILY_MODELS)
    cfg.project["ensemble_mode"] = "per_family"
    # Solo has no daily tasmax: skipped, so its family must not appear.
    data = {m: _make_daily_tasmax(seed=i) for i, m in enumerate(_FAMILY_MODELS)
            if m != "Solo"}

    class _Loader(_MultiLoader):
        def load_var(self, model, variable, **kw):
            if model not in self._m:
                raise FileNotFoundError(model)
            return super().load_var(model, variable, **kw)

    d = HeatwaveHotspotsDiag(_Loader(data), None, cfg,
                             period=("1980", "1984"), n_bootstrap=50)
    da = data["ERA5"]
    lat = np.asarray(da["lat"]); lon = np.asarray(da["lon"])

    def _fake_probe(values, slon, slat, resolution, influence_radius):
        interp = _FakeInterp(lat, lon)
        return interp(values), interp

    monkeypatch.setattr("feather.diag.heatwave_hotspots.nr_regrid_probe",
                        _fake_probe)
    monkeypatch.setattr("feather.diag.heatwave_hotspots._BE_LANDMASK_PATH",
                        tmp_path / "no_such_landmask.nc")
    return d


def _close(figs):
    import matplotlib.pyplot as plt
    for fig, _ in figs:
        plt.close(fig)


def test_family_fig_ids_suffixed(family_diag):
    ids = family_diag._expected_fig_ids
    assert "heatwave_hotspots_trend_map" in ids          # obs-only: unchanged
    assert "heatwave_hotspots_discrepancy_family" in ids
    assert "heatwave_hotspots_discrepancy" not in ids
    family_diag._cmip6_models = ["CM1"]
    ids = family_diag._expected_fig_ids
    assert "heatwave_hotspots_eerie_vs_cmip6_family" in ids
    assert "heatwave_hotspots_cmip6_mmm_map" in ids


def test_pooled_ids_unchanged(diag):
    assert diag._expected_fig_ids == HeatwaveHotspotsDiag._FIG_IDS


def test_family_compute_and_plot(family_diag):
    results = family_diag.compute()
    assert "Solo" not in results["models"]
    assert family_diag._families(results) == {
        "FamA": ["FamA", "FamA-r2", "FamA-r3"], "FamB": ["FamB", "FamB-r2"],
    }
    figs = family_diag.plot(results)
    by_id = {meta["figure_id"]: meta for _, meta in figs}
    assert set(by_id) == {family_diag._fig_id(i)
                          for i in HeatwaveHotspotsDiag._FIG_IDS}
    for fid, meta in by_id.items():
        if fid.endswith("_family"):
            assert meta["ensemble_mode"] == "per_family"
            assert set(meta["model_families"]) == {"FamA", "FamB"}

    # Box-whisker stats: family mean = mean of its members' regional trends.
    region = results["regions"][0]
    bw = by_id["heatwave_hotspots_boxwhisker_family"]["summary_statistics"]
    fam_a = bw[region["title"]]["families"]["FamA"]
    expect = np.mean([region["model_trends"][m]
                      for m in ("FamA", "FamA-r2", "FamA-r3")])
    assert fam_a["mean"] == pytest.approx(expect)
    assert fam_a["n_members"] == 3
    assert fam_a["min"] <= fam_a["mean"] <= fam_a["max"]

    # Discrepancy: two rows (range, mean) × two family columns.
    fig = next(f for f, m in figs
               if m["figure_id"] == "heatwave_hotspots_discrepancy_family")
    assert sum(1 for ax in fig.axes if hasattr(ax, "projection")) == 4
    _close(figs)


def test_family_trend_is_member_mean(family_diag):
    results = family_diag.compute()
    fam = family_diag._family_trend(results, ["FamB", "FamB-r2"])
    expect = (results["trend_d"]["FamB"] + results["trend_d"]["FamB-r2"]) / 2
    np.testing.assert_allclose(fam.values, expect.values)


def test_family_with_cmip6(family_diag):
    data = {"CM1": _make_daily_tasmax(seed=11), "CM2": _make_daily_tasmax(seed=12)}
    family_diag._cmip6_loader = _MultiLoader(data)
    family_diag._cmip6_models = list(data)
    results = family_diag.compute()
    figs = family_diag.plot(results)
    ids = {m["figure_id"] for _, m in figs}
    assert "heatwave_hotspots_eerie_vs_cmip6_family" in ids
    assert "heatwave_hotspots_cmip6_discrepancy" in ids
    assert ids == set(family_diag._expected_fig_ids)
    _close(figs)


# ── Multi-panel trend maps ───────────────────────────────────────────────────

def _geo_axes(fig):
    return [ax for ax in fig.axes if hasattr(ax, "projection")]


def test_trend_panel_figures(family_diag):
    data = {"CM1": _make_daily_tasmax(seed=11), "CM2": _make_daily_tasmax(seed=12)}
    family_diag._cmip6_loader = _MultiLoader(data)
    family_diag._cmip6_models = list(data)
    results = family_diag.compute()
    figs = {m["figure_id"]: (f, m) for f, m in family_diag.plot(results)}

    # ERA5 + 5 loaded members (Solo has no data) + CMIP6 MMM.
    fig, meta = figs["heatwave_hotspots_trend_maps_members"]
    assert len(_geo_axes(fig)) == 1 + 5 + 1
    assert len(meta["summary_statistics"]) == 7

    # ERA5 + 2 family means + CMIP6 MMM.
    fig, meta = figs["heatwave_hotspots_trend_maps_family"]
    assert len(_geo_axes(fig)) == 4
    assert set(meta["model_families"]) == {"FamA", "FamB"}

    # ERA5 + (2 families + CMIP6) minus ERA5; two colour scales.
    fig, meta = figs["heatwave_hotspots_trend_diff_family"]
    assert len(_geo_axes(fig)) == 4
    stats = meta["summary_statistics"]
    diff_keys = [k for k in stats if " − " in k]
    assert len(diff_keys) == 3
    for k in diff_keys:
        assert {"global_mean_bias", "rmse", "pattern_corr_with_era5"} <= set(stats[k])
    _close(list(figs.values()))


def test_trend_diff_matches_family_mean_minus_era5(family_diag):
    results = family_diag.compute()
    figs = {m["figure_id"]: (f, m) for f, m in family_diag.plot(results)}
    stats = figs["heatwave_hotspots_trend_diff_family"][1]["summary_statistics"]
    key = next(k for k in stats if k.startswith("FamB mean"))
    era5 = family_diag._trend_shown(results, results["trend_d"]["ERA5"])
    fam = family_diag._trend_shown(
        results, family_diag._family_trend(results, ["FamB", "FamB-r2"]))
    assert stats[key]["global_mean_bias"] == pytest.approx(
        family_diag._area_mean(results, fam - era5))
    # No CMIP6 configured → no CMIP6 panel.
    assert not any("MMM" in k for k in stats)
    _close(list(figs.values()))


def test_trend_panels_in_pooled_mode(diag):
    results = diag.compute()
    ids = {m["figure_id"] for _, m in diag.plot(results)}
    assert {"heatwave_hotspots_trend_maps_members",
            "heatwave_hotspots_trend_maps_family",
            "heatwave_hotspots_trend_diff_family"} <= ids
    import matplotlib.pyplot as plt
    plt.close("all")


class TestNearestPeriodic:
    """Land-mask lookup must not leave a gap at the prime meridian."""

    def test_seam_column_takes_nearest_across_360(self):
        import numpy as np
        import xarray as xr

        from feather.diag.heatwave_hotspots import _nearest_periodic

        src_lon = np.arange(0.0, 360.0, 0.25)          # 0 .. 359.75
        src_lat = np.array([-80.0, 0.0])
        src = xr.DataArray(np.full((2, src_lon.size), 100.0),
                           dims=("lat", "lon"),
                           coords={"lat": src_lat, "lon": src_lon})
        tgt_lon = np.arange(0.125, 360.0, 0.25)        # .. 359.875
        out = _nearest_periodic(src, xr.DataArray(src_lat, dims="lat"),
                                xr.DataArray(tgt_lon, dims="lon"))
        assert np.all(out.values == 100.0)             # no 0 column at 359.875

        # Plain interp (the old code) does leave that column at the fill value.
        old = src.interp(lat=src_lat, lon=tgt_lon, method="nearest",
                         kwargs={"fill_value": 0.0})
        assert old.values[0, -1] == 0.0


# ── Elevation-filtered regions ───────────────────────────────────────────────

_TEST_REGIONS = [
    {"key": "box", "title": "Box", "lat": (10, 50), "lon": (100, 190)},
    {"key": "high", "title": "High", "lat": (10, 50), "lon": (100, 190),
     "min_elev": 1000},
]


def _region_inputs():
    lats = np.array([-45.0, -15.0, 15.0, 45.0])
    lons = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
    years = np.arange(1980, 1985)
    vals = (np.arange(4)[:, None] * 10 + np.arange(6)[None, :]).astype(float)
    d = xr.DataArray(np.broadcast_to(vals, (5, 4, 6)).copy(),
                     dims=("year", "lat", "lon"),
                     coords={"year": years, "lat": lats, "lon": lons})
    orog = xr.DataArray(np.zeros((4, 6)), dims=("lat", "lon"),
                        coords={"lat": lats, "lon": lons})
    orog.loc[{"lat": 45.0, "lon": 120.0}] = 2000.0
    return d, lats, lons, orog


def test_elevation_filter_selects_high_cells(diag, monkeypatch):
    import feather.diag.heatwave_hotspots as hh

    d, lats, lons, orog = _region_inputs()
    monkeypatch.setattr(hh, "_REGIONS", _TEST_REGIONS)
    monkeypatch.setattr(hh, "_open_era5_orog", lambda cfg: orog)
    regions = diag._compute_regions(
        {"ERA5": d}, {}, "ERA5", [], lats, lons, np.ones((4, 6)))
    by_key = {r["key"]: r for r in regions}
    # Box: cells lat {15, 45} × lon {120, 180} → mean of 22, 23, 32, 33.
    np.testing.assert_allclose(by_key["box"]["obs_series"], 27.5)
    # High: only (45 N, 120 E) is >= 1000 m → value 32.
    np.testing.assert_allclose(by_key["high"]["obs_series"], 32.0)
    assert by_key["high"]["title"] == "High (≥1000 m)"
    assert by_key["high"]["min_elev"] == 1000
    assert by_key["box"]["min_elev"] is None


def test_elevation_region_skipped_without_orography(diag, monkeypatch):
    import feather.diag.heatwave_hotspots as hh

    d, lats, lons, _ = _region_inputs()
    monkeypatch.setattr(hh, "_REGIONS", _TEST_REGIONS)
    monkeypatch.setattr(hh, "_open_era5_orog", lambda cfg: None)
    regions = diag._compute_regions(
        {"ERA5": d}, {}, "ERA5", [], lats, lons, np.ones((4, 6)))
    assert [r["key"] for r in regions] == ["box"]


def test_elevation_region_skipped_when_no_cell_is_high(diag, monkeypatch):
    import feather.diag.heatwave_hotspots as hh

    d, lats, lons, orog = _region_inputs()
    monkeypatch.setattr(hh, "_REGIONS", _TEST_REGIONS)
    monkeypatch.setattr(hh, "_open_era5_orog", lambda cfg: orog * 0.0)
    regions = diag._compute_regions(
        {"ERA5": d}, {}, "ERA5", [], lats, lons, np.ones((4, 6)))
    assert [r["key"] for r in regions] == ["box"]


def test_era5_orog_opener(tmp_path):
    from feather.diag._extremes_obs import _open_era5_orog

    lon = np.array([-90.0, 0.0, 90.0, 180.0])
    da = xr.DataArray(np.arange(8.0).reshape(2, 4), dims=("latitude", "longitude"),
                      coords={"latitude": [-10.0, 10.0], "longitude": lon},
                      name="orog")
    da.to_dataset().to_netcdf(tmp_path / "orog.nc")
    cfg = _make_config(tmp_path)
    assert _open_era5_orog(cfg) is None
    cfg.obs_datasets["ERA5_OROG"] = {"path": str(tmp_path),
                                     "variables": {"orog": "orog.nc"}}
    out = _open_era5_orog(cfg)
    assert out.dims == ("lat", "lon")
    np.testing.assert_allclose(out.lon.values, [0.0, 90.0, 180.0, 270.0])


# ── Duplicate CMIP6 names / short year axes ──────────────────────────────────

def _drs(root, inst, model, member, var="tasmax"):
    d = (root / "CMIP" / inst / model / "historical" / member / "day" / var
         / "gr" / "v1")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{var}.nc").touch()


def test_discovery_keeps_one_entry_per_model_preferring_member(tmp_path):
    from feather.data.cmip6_nc_loader import discover_daily_models

    root = tmp_path / "CMIP6"
    # E3SM-1-0-like: preferred member under one institution, another
    # member under a second institution (listed first alphabetically or not).
    _drs(root, "E3SM-Project", "M1", "r1i1p1f1")
    _drs(root, "UCSB", "M1", "r1i2p2f1")
    _drs(root, "AAA", "M2", "r1i2p2f1")
    _drs(root, "ZZZ", "M2", "r1i1p1f1")
    # UKESM1-0-LL-like: neither is the preferred member → keep the first.
    _drs(root, "MOHC", "M3", "r1i1p1f2")
    _drs(root, "NIMS-KMA", "M3", "r13i1p1f2")

    found = discover_daily_models(root, experiment="historical", table="day",
                                  variable="tasmax", member="r1i1p1f1")
    by_name = {m.name: (m.institution, m.variant) for m in found}
    assert len(found) == len(by_name) == 3
    assert by_name["M1"] == ("E3SM-Project", "r1i1p1f1")
    assert by_name["M2"] == ("ZZZ", "r1i1p1f1")
    assert by_name["M3"] == ("MOHC", "r1i1p1f2")


class _PerModelLoader:
    def __init__(self, data):
        self._data = data

    def load_var(self, model, variable, *, table=None, period=None, time_mean=False):
        if variable == "sftlf":
            raise FileNotFoundError("no sftlf")
        da = self._data[model]
        if period:
            da = da.sel(time=slice(period[0], period[1]))
        return da


def test_model_with_short_year_axis_is_skipped(diag, caplog):
    full = _make_daily_tasmax()
    short = full.sel(time=slice("1980", "1982"))
    diag.model_loader = _PerModelLoader(
        {"ERA5": full, "ModelA": full, "ModelB": short})
    with caplog.at_level("WARNING"):
        results = diag.compute()
    assert results["models"] == ["ModelA"]
    assert "ModelB" not in results["trend_d"]
    for region in results["regions"]:
        assert set(region["model_series"]) == {"ModelA"}
    assert "do not match the reference" in caplog.text
