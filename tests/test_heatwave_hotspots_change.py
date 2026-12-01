# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for HeatwaveHotspotsChangeDiag — SSP change of the tail width."""

import matplotlib
import numpy as np
import pytest
import xarray as xr

from feather.config import FeatherConfig, ModelConfig
from feather.diag.heatwave_hotspots_change import (
    HeatwaveHotspotsChangeDiag,
    _welch_pvalue,
)
from feather.diag.registry import get_diagnostic

matplotlib.use("Agg")

MODELS = ("ERA5", "FamA", "FamA-r2", "FamB", "FamB-r2")
LAT = np.array([-45.0, -15.0, 15.0, 45.0], dtype=np.float32)
LON = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0], dtype=np.float32)


def _daily(seed, y0=1980, y1=1999, widen=0.3):
    """Daily tasmax whose upper tail widens by *widen* K of spread per year."""
    rng = np.random.default_rng(seed)
    time = xr.cftime_range(f"{y0}-01-01", f"{y1}-12-31", freq="D",
                           calendar="noleap")
    years = np.asarray(time.year)
    spread = 4.0 + widen * (years - y0)
    data = 295.0 + rng.normal(0, 1, (len(time), LAT.size, LON.size)) \
        * spread[:, None, None]
    return xr.DataArray(data.astype(np.float32), dims=("time", "lat", "lon"),
                        coords={"time": time, "lat": LAT, "lon": LON})


class _Loader:
    def __init__(self, data):
        self.data = data
        self.calls = []

    def load_var(self, model, variable, *, table=None, period=None,
                 time_mean=False):
        if model not in self.data:
            raise FileNotFoundError(model)
        self.calls.append((model, tuple(period) if period else None))
        da = self.data[model]
        if period:
            da = da.sel(time=slice(period[0], period[1]))
        return da


class _FakeInterp:
    def __init__(self):
        self.target_lon, self.target_lat = np.meshgrid(LON, LAT)

    def __call__(self, raveled):
        return np.asarray(raveled).reshape(LAT.size, LON.size)


def _config(tmp_path):
    return FeatherConfig(
        model_catalogs={}, models=list(MODELS), obs_root="", obs_datasets={},
        cmip6={"enabled": False}, dask={},
        nereus={"influence_radius": 1_000_000, "resolution": 1.0},
        output_dir=str(tmp_path / "output"),
        data_source={"type": "cmor", "root": str(tmp_path)},
        project={
            "extremes_obs_reference": "ERA5", "period": ["1980", "1989"],
            "ensemble_mode": "per_family",
            "climate_change": {
                "reference_period": ["1981", "1985"],
                "future_period": ["1995", "1999"],
                "ssp_load_period": ["1990", "1999"],
                "obs_end_year": "1992",
                "models": {"FamA": {}, "FamA-r2": {"future_only_to": "1993"},
                           "FamB": {}, "FamB-r2": {}},
            },
        },
        model_configs={m: ModelConfig(name=m, grids={"sfc": "latlon"},
                                      color="#1f77b4") for m in MODELS},
    )


@pytest.fixture
def diag(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    data = {m: _daily(i) for i, m in enumerate(MODELS)}
    d = HeatwaveHotspotsChangeDiag(_Loader(data), None, cfg,
                                   period=("1980", "1989"))
    fut = _Loader(data)
    monkeypatch.setattr(d._cc, "_make_fut_loader", lambda m: fut)
    d._fut_loader = fut

    def _probe(values, slon, slat, resolution, influence_radius):
        interp = _FakeInterp()
        return interp(values), interp

    monkeypatch.setattr("feather.diag.heatwave_hotspots.nr_regrid_probe", _probe)
    monkeypatch.setattr("feather.diag.heatwave_hotspots._BE_LANDMASK_PATH",
                        tmp_path / "none.nc")
    return d


def _with_cmip6(d, *, hist_variant_c1="r1i1p1f1"):
    cm = {f"C{i}": _daily(10 + i) for i in (1, 2, 3)}
    d._cmip6_loader = _Loader(cm)
    d._cmip6_models = ["C1", "C2", "C3"]
    d._cmip6_variants = {"C1": hist_variant_c1, "C2": "r1i1p1f1",
                         "C3": "r1i1p1f1"}
    d._cmip6_cc_loader = _Loader(cm)
    d._cmip6_cc_variants = {"C1": "r1i1p1f1", "C2": "r1i1p1f1"}
    return d


def _close(figs):
    import matplotlib.pyplot as plt
    for fig, _ in figs:
        plt.close(fig)


def test_registered_and_periods(diag):
    assert get_diagnostic("heatwave_hotspots_change") is HeatwaveHotspotsChangeDiag
    assert diag.ref_period == ("1981", "1985")
    assert diag.fut_period == ("1995", "1999")
    assert diag.trend_period == ("1990", "1999")
    assert diag.obs_end_year == "1992"


def test_welch_pvalue():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (20, 3))
    assert np.all(_welch_pvalue(a, a + 5.0) < 1e-6)
    assert np.all(_welch_pvalue(a, rng.normal(0, 1, (20, 3))) > 1e-3)


def test_compute_members_windows_and_caches(diag):
    r = diag.compute()
    nc = diag.nc_dir
    # Historical caches use the analysis period; SSP/ERA5 extension their own.
    assert (nc / "FamA_percs_1980_1989.nc").exists()
    assert (nc / "ssp245_FamA_percs_1990_1999.nc").exists()
    assert (nc / "ssp245_FamA-r2_percs_1990_1993.nc").exists()
    assert (nc / "ERA5_percs_1990_1992.nc").exists()
    assert r["full_members"] == ["FamA", "FamB", "FamB-r2"]
    short = r["members"]["FamA-r2"]
    assert short["change"] is None and short["years"].max() == 1993
    assert r["obs"]["years"].min() == 1981 and r["obs"]["years"].max() == 1992
    assert r["obs"]["change"] is None
    # The synthetic tail widens: positive change and positive trend.
    for m in r["full_members"]:
        s = r["members"][m]
        assert float(s["change"]["d"].mean()) > 0
        assert float(s["trend"].mean()) > 0
    assert set(r["families"]) == {"FamA", "FamB"}
    assert set(r["families_all"]["FamA"]) == {"FamA", "FamA-r2"}


def test_family_mean_is_member_mean(diag):
    r = diag.compute()
    fam = r["family"]["FamB"]["change"]["d"]
    mean = (r["members"]["FamB"]["change"]["d"]
            + r["members"]["FamB-r2"]["change"]["d"]) / 2
    np.testing.assert_allclose(fam.values, mean.values, rtol=1e-5, atol=1e-5)
    # Single full member: family = member.
    np.testing.assert_allclose(r["family"]["FamA"]["change"]["p99"].values,
                               r["members"]["FamA"]["change"]["p99"].values,
                               rtol=1e-6)


def test_cached_reload_skips_daily_reads(diag):
    diag.compute()
    n = len(diag.model_loader.calls) + len(diag._fut_loader.calls)
    diag.compute()
    assert len(diag.model_loader.calls) + len(diag._fut_loader.calls) == n


def test_cmip6_sets(diag):
    r = _with_cmip6(diag).compute()
    assert r["cmip6_change"] == ["C1", "C2"]
    assert set(r["cmip6_ref"]) == {"C1", "C2", "C3"}
    assert r["cmip6_mmm"]["change"] is not None
    agree = r["cmip6_mmm"]["agree"]["d"]
    assert float(agree.min()) >= 0 and float(agree.max()) <= 1
    nc = diag.nc_dir
    assert (nc / "cmip6_ssp245_C1_percs_1990_1999.nc").exists()
    assert not (nc / "cmip6_ssp245_C3_percs_1990_1999.nc").exists()
    assert xr.open_dataset(nc / "cmip6_ssp245_C1_percs_1990_1999.nc") \
        .attrs["variant"] == "r1i1p1f1"


def test_cmip6_other_member_gets_own_hist_cache(diag):
    r = _with_cmip6(diag, hist_variant_c1="r2i1p1f1").compute()
    assert "C1" in r["cmip6_change"]
    assert (diag.nc_dir / "cmip6_r1i1p1f1_C1_percs_1980_1989.nc").exists()


def test_cache_with_other_variant_is_recomputed(diag):
    _with_cmip6(diag).compute()
    path = diag.nc_dir / "cmip6_ssp245_C1_percs_1990_1999.nc"
    ds = xr.load_dataset(path)
    ds.attrs["variant"] = "r9i1p1f1"
    ds.to_netcdf(path)
    calls = len(diag._cmip6_cc_loader.calls)
    diag.compute()
    assert len(diag._cmip6_cc_loader.calls) > calls
    assert xr.open_dataset(path).attrs["variant"] == "r1i1p1f1"


def test_region_change_matches_series(diag):
    r = diag.compute()
    s = r["members"]["FamA"]
    yrs = s["years"]
    for reg in r["regions"]:
        k = reg["key"]
        ref = s["series"][k][(yrs >= 1981) & (yrs <= 1985)].mean()
        fut = s["series"][k][(yrs >= 1995) & (yrs <= 1999)].mean()
        got = reg["member_change"]["FamA"]
        if np.isfinite(ref):
            assert got == pytest.approx(fut - ref, rel=1e-6)
    assert "FamA-r2" not in r["regions"][0]["member_change"]


def test_plot_figure_ids(diag):
    r = _with_cmip6(diag).compute()
    figs = diag.plot(r)
    ids = [m["figure_id"] for _, m in figs]
    assert sorted(ids) == sorted(diag._expected_ids())
    meta = dict((m["figure_id"], m) for _, m in figs)
    ts = meta["heatwave_hotspots_change_regions_timeseries"]
    assert "(to 1992)" in ts["description"]
    _close(figs)


def test_plot_without_cmip6(diag):
    r = diag.compute()
    figs = diag.plot(r)
    assert len(figs) == len(diag._expected_ids())
    _close(figs)


def test_run_and_netcdf_export(diag):
    diag.save_netcdf = True
    _with_cmip6(diag)
    saved = diag.run(skip_existing=False)
    assert len(saved) == len(diag._expected_ids())
    files = list((diag._netcdf_dir).glob("hotspots_change_1981-1985_1995-1999.nc"))
    assert len(files) == 1
    ds = xr.open_dataset(files[0])
    assert "family_FamB_d_change" in ds and "cmip6_mmm_d_change" in ds
    assert "obs_ERA5_d_ref" in ds
    # Second run skips: every figure exists.
    assert diag.run(skip_existing=True) == []
