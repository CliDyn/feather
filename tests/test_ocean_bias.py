# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the shared ocean benchmark-bias module (feather.diag.ocean_bias).

Pure-function coverage only (no real data): grid construction, unit/grid
helpers, scattered regridding, and the export guard.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from feather.diag import ocean_bias as ob


def _latlon(value, lats, lons):
    return xr.DataArray(
        np.full((len(lats), len(lons)), value, dtype=float),
        dims=("lat", "lon"), coords={"lat": lats, "lon": lons},
    )


class TestGrid:
    def test_grid_resolution_from_config(self):
        cfg = SimpleNamespace(nereus={"resolution": 0.25})
        assert ob.grid_resolution(cfg) == 0.25

    def test_grid_resolution_fallback(self):
        cfg = SimpleNamespace(nereus={})
        assert ob.grid_resolution(cfg) == ob.OCEAN_RES == 0.25

    def test_common_grid_quarter_degree(self):
        cfg = SimpleNamespace(nereus={"resolution": 0.25})
        lat, lon = ob.common_grid(cfg)
        assert len(lat) == 720 and len(lon) == 1440
        assert lat[0] == pytest.approx(-89.875)
        assert lon[0] == pytest.approx(0.125)

    def test_common_grid_one_degree(self):
        lat, lon = ob.common_grid(res=1.0)
        assert len(lat) == 180 and len(lon) == 360


class TestFieldHelpers:
    def test_latlon_names_default(self):
        da = _latlon(1.0, [0, 1], [0, 1])
        assert ob.latlon_names(da) == ("lat", "lon")

    def test_latlon_names_curvilinear(self):
        da = xr.DataArray(
            np.zeros((2, 2)), dims=("y", "x"),
            coords={"nav_lat": (("y", "x"), np.zeros((2, 2))),
                    "nav_lon": (("y", "x"), np.zeros((2, 2)))},
        )
        assert ob.latlon_names(da) == ("nav_lat", "nav_lon")

    def test_surface_slice(self):
        da = xr.DataArray(
            np.arange(2 * 2 * 2).reshape(2, 2, 2).astype(float),
            dims=("lev", "lat", "lon"),
            coords={"lev": [0.0, 50.0], "lat": [0, 1], "lon": [0, 1]},
        )
        assert "lev" not in ob.surface_slice(da).dims
        assert float(ob.surface_slice(da).isel(lat=0, lon=0)) == 0.0

    def test_to_celsius_kelvin(self):
        da = _latlon(300.0, [0, 1], [0, 1])
        da.attrs["units"] = "K"
        assert float(ob.to_celsius_if_needed(da).max()) == pytest.approx(26.85, abs=1e-2)

    def test_to_celsius_heuristic(self):
        da = _latlon(290.0, [0, 1], [0, 1])  # no units, >150 => Kelvin
        assert float(ob.to_celsius_if_needed(da).max()) < 100.0

    def test_siconc_percent(self):
        da = _latlon(75.0, [0, 1], [0, 1])
        assert float(ob.siconc_to_fraction(da).max()) == pytest.approx(0.75)

    def test_sa_to_sp_noop_without_config_flag(self):
        cfg = SimpleNamespace(model_configs={})
        da = _latlon(35.0, [0, 1], [0, 1])
        assert float(ob.surface_sa_to_sp(cfg, da, "X").max()) == 35.0


class TestRegridScatter:
    def test_rectilinear_constant_preserved(self):
        src = _latlon(5.0, np.arange(-80, 81, 20.0), np.arange(10, 360, 20.0))
        tlat = np.arange(-89.5, 90, 1.0)
        tlon = np.arange(0.5, 360, 1.0)
        out = ob.regrid_scatter(src, tlat, tlon, 1.0, 1_000_000, {})
        assert out.shape == (len(tlat), len(tlon))
        assert float(np.nanmax(out.values)) == pytest.approx(5.0, abs=1e-6)

    def test_squeezes_singleton_time(self):
        # ESA-CCI timemean carries a length-1 time dim → must be squeezed.
        lats = np.arange(-80, 81, 20.0)
        lons = np.arange(10, 360, 20.0)
        da = xr.DataArray(
            np.full((1, len(lats), len(lons)), 5.0),
            dims=("time", "lat", "lon"),
            coords={"time": [0], "lat": lats, "lon": lons},
        )
        tlat = np.arange(-89.5, 90, 1.0)
        tlon = np.arange(0.5, 360, 1.0)
        out = ob.regrid_scatter(da, tlat, tlon, 1.0, 1_000_000, {})
        assert out.shape == (len(tlat), len(tlon))
        assert float(np.nanmax(out.values)) == pytest.approx(5.0, abs=1e-6)

    def test_curvilinear(self):
        ny, nx = 8, 10
        lat2d = np.tile(np.linspace(-70, 70, ny)[:, None], (1, nx))
        lon2d = np.tile(np.linspace(0, 330, nx)[None, :], (ny, 1))
        src = xr.DataArray(
            np.full((ny, nx), 2.0), dims=("y", "x"),
            coords={"nav_lat": (("y", "x"), lat2d),
                    "nav_lon": (("y", "x"), lon2d)},
        )
        tlat = np.arange(-89, 90, 2.0)
        tlon = np.arange(1, 360, 2.0)
        out = ob.regrid_scatter(src, tlat, tlon, 2.0, 2_000_000, {})
        assert out.shape == (len(tlat), len(tlon))


class TestCoarsen:
    def test_reduces_fine_rectilinear(self):
        lats = np.arange(0, 10, 0.05)   # 0.05° source (like ESA-CCI)
        lons = np.arange(0, 10, 0.05)
        da = xr.DataArray(
            np.ones((len(lats), len(lons))), dims=("lat", "lon"),
            coords={"lat": lats, "lon": lons},
        )
        out = ob._coarsen_rectilinear(da, 0.25)  # k = int(0.25/0.05) = 5
        assert out.sizes["lat"] == len(lats) // 5
        assert out.sizes["lon"] == len(lons) // 5

    def test_noop_when_source_coarser(self):
        lats = np.arange(-89.5, 90, 1.0)  # already 1°
        lons = np.arange(0.5, 360, 1.0)
        da = xr.DataArray(
            np.ones((len(lats), len(lons))), dims=("lat", "lon"),
            coords={"lat": lats, "lon": lons},
        )
        assert ob._coarsen_rectilinear(da, 0.25).sizes == da.sizes

    def test_noop_curvilinear(self):
        da = xr.DataArray(
            np.ones((4, 4)), dims=("y", "x"),
            coords={"nav_lat": (("y", "x"), np.zeros((4, 4))),
                    "nav_lon": (("y", "x"), np.zeros((4, 4)))},
        )
        assert ob._coarsen_rectilinear(da, 0.25).sizes == da.sizes


class TestExportGuard:
    def test_noop_without_save_netcdf(self):
        diag = SimpleNamespace(save_netcdf=False, benchmarks=[object()])
        assert ob.maybe_export_ocean_bias(diag, ["tos"]) == []

    def test_noop_without_benchmarks(self):
        diag = SimpleNamespace(save_netcdf=True, benchmarks=[])
        assert ob.maybe_export_ocean_bias(diag, ["tos"]) == []


class TestObsDiagMap:
    def test_matches_added_value_source(self):
        from feather.diag.added_value import AddedValueDiag
        for obs, diag_name in ob.OCEAN_OBS_DIAG.items():
            assert AddedValueDiag._OBS_NETCDF_SOURCE.get(obs) == diag_name


# ── ESA-CCI period alignment for tos ─────────────────────────────────


class _FakeEsaObs:
    def load_esa_cci(self, product, period=None):
        import numpy as np
        import pandas as pd
        import xarray as xr
        t = pd.date_range("1990-01-01", "2014-12-01", freq="MS")
        return xr.DataArray(
            np.ones((len(t), 2, 2)), dims=("time", "lat", "lon"),
            coords={"time": t, "lat": [0, 1], "lon": [0, 1]},
        )


class TestObsClimPeriod:
    def test_esa_cci_coverage_from_monthly(self):
        assert ob._esa_cci_coverage(_FakeEsaObs()) == ("1990", "2014")

    def test_tos_aligned_to_esa_cci_window(self):
        cfg = SimpleNamespace(nereus={})
        # config 1980-2014 ∩ ESA-CCI 1990-2014 → 1990-2014
        assert ob.obs_clim_period(
            _FakeEsaObs(), cfg, "tos", ("1980", "2014")) == ("1990", "2014")

    def test_non_tos_unchanged(self):
        cfg = SimpleNamespace(nereus={})
        obj = object()  # obs loader untouched for non-tos
        assert ob.obs_clim_period(
            obj, cfg, "thetao", ("1980", "2014")) == ("1980", "2014")
        assert ob.obs_clim_period(
            obj, cfg, "siconc", ("1980", "2014")) == ("1980", "2014")

    def test_tos_fallback_when_coverage_unknown(self):
        cfg = SimpleNamespace(nereus={})

        class _BadObs:
            def load_esa_cci(self, *a, **k):
                raise RuntimeError("no file")

        assert ob.obs_clim_period(
            _BadObs(), cfg, "tos", ("1980", "2014")) == ("1980", "2014")


# ── HadISST (second tos obs) ─────────────────────────────────────────


class _FakeHadObs:
    def load_hadisst(self, period=None):
        import numpy as np
        import pandas as pd
        import xarray as xr
        t = pd.date_range("1980-01-01", "2014-12-01", freq="MS")
        return xr.DataArray(
            np.full((len(t), 3, 4), 288.0), dims=("time", "lat", "lon"),
            coords={"time": t, "lat": [-30, 0, 30],
                    "lon": [0, 90, 180, 270]},
        )


class TestHadISST:
    def test_native_converts_to_celsius(self):
        out = ob._hadisst_native(_FakeHadObs(), ("1980", "2014"))
        assert "annual" in out and "DJF" in out and "JJA" in out
        assert float(out["annual"].max()) == pytest.approx(288.0 - 273.15, abs=1e-3)

    def test_obs_clim_period_hadisst_not_aligned(self):
        cfg = SimpleNamespace(nereus={})
        # HadISST spans the full window → model period unchanged.
        assert ob.obs_clim_period(
            _FakeHadObs(), cfg, "tos", ("1980", "2014"),
            obs_name="HADISST") == ("1980", "2014")

    def test_obs_diag_map_has_hadisst(self):
        assert ob.OCEAN_OBS_DIAG["HADISST"] == "sst_hadisst"


# ── Config-driven seasons (project.seasons) ──────────────────────────


class TestSeasons:
    def test_periods_default(self):
        cfg = SimpleNamespace()  # no get_seasons → default PERIODS
        assert ob.periods_for_config(cfg) == list(ob.PERIODS)

    def test_periods_from_config(self):
        cfg = SimpleNamespace(
            get_seasons=lambda: ["annual", "DJF", "MAM", "JJA", "SON"])
        assert ob.periods_for_config(cfg) == [
            "annual", "DJF", "MAM", "JJA", "SON"]

    def test_hadisst_native_default_seasons(self):
        out = ob._hadisst_native(_FakeHadObs(), ("1980", "2014"))
        assert set(out) == {"annual", "DJF", "JJA"}

    def test_hadisst_native_all_seasons(self):
        out = ob._hadisst_native(
            _FakeHadObs(), ("1980", "2014"),
            seasons=("DJF", "MAM", "JJA", "SON"))
        assert set(out) == {"annual", "DJF", "MAM", "JJA", "SON"}

    def test_esa_cci_native_all_seasons(self):
        class _FakeEsaYmon:
            def load_esa_cci(self, product, period=None):
                import numpy as np
                import xarray as xr
                if product == "timemean":
                    return xr.DataArray(
                        np.full((2, 2), 288.0), dims=("lat", "lon"),
                        coords={"lat": [0, 1], "lon": [0, 1]})
                # ymonmean: 12-month climatology
                return xr.DataArray(
                    np.full((12, 2, 2), 288.0), dims=("month", "lat", "lon"),
                    coords={"month": list(range(1, 13)),
                            "lat": [0, 1], "lon": [0, 1]})

        out = ob._esa_cci_native(
            _FakeEsaYmon(), target_res=1.0,
            seasons=("DJF", "MAM", "JJA", "SON"))
        assert set(out) == {"annual", "DJF", "MAM", "JJA", "SON"}


# ── Averaging of fine ocean sources (nereus.coarsen: box) ────────────


class TestBoxCoarsening:
    """Evaluated models much finer than the grid are averaged, others not."""

    RES = 10.0  # 648 target cells

    def _run(self, minimal_config, monkeypatch, coarsen):
        import dataclasses

        import healpy as hp
        import pandas as pd

        from feather.diag.ocean_sst import OceanSST

        time = pd.date_range("2000-01-01", periods=12, freq="MS")

        def healpix(nside):
            lon, lat = hp.pix2ang(nside, np.arange(12 * nside**2), lonlat=True)
            # Cell-to-cell noise of zero mean on top of a constant 10 degC.
            vals = 10.0 + np.where(np.arange(lon.size) % 2, 1.0, -1.0)
            vals[(lon > 40) & (lon < 80) & (np.abs(lat) < 20)] = np.nan  # land
            return xr.DataArray(
                np.broadcast_to(vals, (12, lon.size)).copy(),
                dims=("time", "values"), attrs={"units": "degC"},
                coords={"time": time, "longitude": ("values", lon),
                        "latitude": ("values", lat)})

        data = {"fine": healpix(32), "coarse": healpix(8)}  # 12288, 768
        cfg = dataclasses.replace(
            minimal_config, models=list(data),
            nereus={"resolution": self.RES, "influence_radius": 2_000_000,
                    "coarsen": coarsen})
        lat, lon = ob.common_grid(cfg)
        obs = _latlon(10.0, lat, lon)
        monkeypatch.setattr(
            ob, "load_ocean_obs_on_target",
            lambda *a, **k: {p: obs for p in ob.periods_for_config(cfg)})

        bench = SimpleNamespace(
            label="CMIP6 MMM", get_member_pairs=lambda: [("M", "r1")],
            load_var_for_model_var=lambda *a, **k: _latlon(11.0, lat, lon))
        diag = OceanSST(None, None, cfg)
        monkeypatch.setattr(
            diag, "_load_model_var", lambda m, v, period=None: data[m])
        out = ob.compute_ocean_fields(
            diag, "tos", ("2000", "2000"), benchmarks=[bench],
            obs_name="HADISST")
        return out["models"]

    def test_fine_source_averaged(self, minimal_config, monkeypatch):
        models = self._run(minimal_config, monkeypatch, "box")
        fine = models["fine"]
        for bias in (fine["annual_bias"], fine["seasonal_biases"]["DJF"]):
            mid = bias.sel(lat=slice(-60, 60))
            assert float(np.abs(mid).mean()) < 0.3  # noise averaged out
            assert np.isnan(bias.sel(lat=5, lon=65))  # land, on the 0-360 axis
            assert np.isfinite(bias.sel(lat=5, lon=295))
        # Coarser than 2x the grid: still a single source point per cell.
        coarse = models["coarse"]["annual_bias"].values
        np.testing.assert_allclose(
            np.abs(coarse[np.isfinite(coarse)]), 1.0, atol=1e-5)

    def test_off_by_default(self, minimal_config, monkeypatch):
        models = self._run(minimal_config, monkeypatch, "point")
        fine = models["fine"]["annual_bias"].values
        np.testing.assert_allclose(
            np.abs(fine[np.isfinite(fine)]), 1.0, atol=1e-5)


class TestBoxCoarseningFigures:
    """The maps of ocean_sst, sst_hadisst and sea_ice average the same way."""

    @staticmethod
    def _noisy(scale=1.0, base=10.0, trend=0.0):
        """24 months on nside 16 (3072 cells) with +-1 cell-to-cell noise."""
        import healpy as hp
        import pandas as pd

        lon, lat = hp.pix2ang(16, np.arange(3072), lonlat=True)
        noise = scale * np.where(np.arange(lon.size) % 2, 1.0, -1.0)
        years = np.arange(24)[:, None] / 12
        time = pd.date_range("2000-01-01", periods=24, freq="MS")
        da = xr.DataArray(
            base + noise + trend * noise * years, dims=("time", "values"),
            attrs={"units": "degC"},
            coords={"time": time, "longitude": ("values", lon),
                    "latitude": ("values", lat)})
        return da, lon, lat

    @staticmethod
    def _diag(cls, cfg, coarsen):
        import dataclasses

        cfg = dataclasses.replace(
            cfg, models=["m"],
            nereus={"resolution": 10.0, "influence_radius": 2_000_000,
                    "ocean_influence_radius": 2_000_000, "coarsen": coarsen})
        return cls(None, None, cfg, period=("2000", "2001"))

    @staticmethod
    def _spread(field):
        """Mean |value| between 60S and 60N."""
        return float(np.abs(field.sel(lat=slice(-60, 60))).mean())

    def _check(self, spread, coarsen, noise=1.0):
        if coarsen == "box":
            assert spread < 0.5 * noise
        else:
            assert spread == pytest.approx(noise, rel=1e-3)

    @pytest.mark.parametrize("coarsen", ["box", "point"])
    def test_sst_bias_maps(self, minimal_config, monkeypatch, coarsen):
        from feather.diag.ocean_sst import OceanSST

        d = self._diag(OceanSST, minimal_config, coarsen)
        da, lon, lat = self._noisy()
        # Observations finer than the grid (ESA-CCI) are averaged as well.
        olat, olon = np.arange(-89, 90, 2.0), np.arange(1, 360, 2.0)
        obs = _latlon(10.0, olat, olon)
        obs = obs + xr.DataArray(np.where(np.arange(180) % 2, 1.0, -1.0),
                                 dims="lon")
        monkeypatch.setattr(d, "_load_obs_timemean", lambda: obs)
        monkeypatch.setattr(d, "_load_obs_ymonmean", lambda: obs.expand_dims(
            month=np.arange(1, 13)))
        out = d._compute_bias_maps({"m": da}, {"m": (lon, lat)})
        obs_spread = self._spread(out["periods"]["annual"]["obs_common"] - 10)
        self._check(obs_spread, coarsen)
        for season in ("annual", "djf"):
            model = (out["models"]["m"][season]["bias"]
                     + out["periods"][season]["obs_common"] - 10)
            self._check(self._spread(model), coarsen)

    @pytest.mark.parametrize("coarsen", ["box", "point"])
    def test_hadisst_trends_and_taylor(
            self, minimal_config, monkeypatch, coarsen):
        from feather.diag import sst_hadisst as sh

        d = self._diag(sh.SSTHadISST, minimal_config, coarsen)
        da, lon, lat = self._noisy(trend=1.0)
        olat, olon = np.arange(-85, 90, 10.0), np.arange(5, 360, 10.0)
        obs = (_latlon(10.0, olat, olon)
               * xr.ones_like(da.isel(values=0, drop=True))
               ).transpose("time", "lat", "lon")
        shared = {"obs": obs, "model_monthly": {"m": da},
                  "model_coords": {"m": (lon, lat)}}

        trend = d._compute_trends(shared)["model_trends"]["m"]
        self._check(self._spread(trend), coarsen, noise=10.0)  # per decade

        seen = []
        monkeypatch.setattr(sh, "_pattern_correlation",
                            lambda m, o, a: seen.append(m) or 1.0)
        monkeypatch.setattr(sh, "_std_ratio", lambda m, o, a: 1.0)
        d._compute_taylor(shared)
        assert seen
        noise = 1.0 + 11.5 / 12  # noise amplitude averaged over 2 years
        self._check(self._spread(seen[0] - 10), coarsen, noise=noise)

    @pytest.mark.parametrize("coarsen", ["box", "point"])
    def test_sea_ice_bias(self, minimal_config, monkeypatch, coarsen):
        from feather.diag.sea_ice import SeaIceDiag

        d = self._diag(SeaIceDiag, minimal_config, coarsen)
        da, lon, lat = self._noisy(scale=0.4, base=0.5)
        olon, olat = np.meshgrid(np.arange(5, 360, 10.0),
                                 np.arange(55, 90, 10.0))
        monkeypatch.setattr(d, "_load_obs_spatial", lambda *a: (
            np.full(olat.shape, 0.5), olon, olat))
        monkeypatch.setattr(d, "_load_model_var", lambda *a, **k: da)
        monkeypatch.setattr(d, "_load_model_coords", lambda *a: (lon, lat))
        monkeypatch.setattr(d, "_validate_sea_ice_units", lambda m, x, v: x)
        _, biases, _, plat, _ = d._build_polar_bias_data("siconc", "np", [3])
        # The rows next to the pole hold too few points to average.
        spread = float(np.nanmean(np.abs(biases["m"][3][plat < 70])))
        self._check(spread, coarsen, noise=0.4)


class TestAbsoluteSalinity:
    CFG = SimpleNamespace(
        model_configs={"nemo": SimpleNamespace(absolute_salinity=True)})

    def test_healpix_points_not_meshed(self, monkeypatch):
        """HEALPix lat/lon are one pair per cell (IFS-NEMO in DestinE)."""
        gsw = pytest.importorskip("gsw")
        import healpy as hp

        nside = 8
        lon, lat = hp.pix2ang(nside, np.arange(12 * nside**2), lonlat=True)
        da = xr.DataArray(
            np.full((3, lon.size), 35.0), dims=("time", "values"),
            coords={"longitude": ("values", lon), "latitude": ("values", lat)})

        def no_mesh(*a, **k):
            raise AssertionError("HEALPix coordinates must not be meshed")

        monkeypatch.setattr(ob.np, "meshgrid", no_mesh)
        out = ob.surface_sa_to_sp(self.CFG, da, "nemo")
        assert out.dims == da.dims
        np.testing.assert_allclose(
            out.values[1], gsw.SP_from_SA(np.full(lon.size, 35.0), 0, lon, lat))

    def test_latlon_grid_still_meshed(self):
        gsw = pytest.importorskip("gsw")
        lats, lons = np.array([-40.0, 0.0, 40.0]), np.array([20.0, 200.0])
        out = ob.surface_sa_to_sp(self.CFG, _latlon(35.0, lats, lons), "nemo")
        assert float(out.sel(lat=40, lon=200)) == pytest.approx(
            float(gsw.SP_from_SA(35.0, 0, 200.0, 40.0)))


class TestBenchmarkClimatologies:
    def _bench(self, calls):
        import pandas as pd

        time = pd.date_range("2000-01-01", periods=24, freq="MS")
        series = xr.DataArray(
            np.arange(24.0)[:, None, None] * np.ones((1, 2, 2)),
            dims=("time", "lat", "lon"),
            coords={"time": time, "lat": [0.0, 1.0], "lon": [0.0, 1.0]})

        def load(var, model, *, variant, period, season=None, surface=False,
                 time_mean=True):
            calls.append((season, surface))
            da = series
            if season:
                da = da.sel(time=da["time.season"] == season)
            return da.mean("time") if time_mean else da

        return SimpleNamespace(load_var_for_model_var=load)

    def test_depth_variable_read_once_at_the_surface(self):
        depth, flat = [], []
        args = ("M", "r1", ("2000", "2001"), ["DJF", "JJA"])
        got = ob._benchmark_climatologies(self._bench(depth), "thetao", *args)
        want = ob._benchmark_climatologies(self._bench(flat), "tos", *args)
        assert depth == [(None, True)]
        assert flat == [(None, False), ("DJF", False), ("JJA", False)]
        assert set(got) == set(want) == {"annual", "DJF", "JJA"}
        for k in want:
            xr.testing.assert_allclose(got[k], want[k])

    def test_missing_member(self):
        bench = SimpleNamespace(load_var_for_model_var=lambda *a, **k: None)
        for var in ("thetao", "tos"):
            out = ob._benchmark_climatologies(
                bench, var, "M", "r1", ("2000", "2001"), ["DJF"])
            assert out["annual"] is None
