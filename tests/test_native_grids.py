# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Native reduced Gaussian grids, box coarsening, mixed-source conventions and
the original-grid figures of GlobalBiases."""

import dataclasses
import json
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from feather.config import FeatherConfig, ModelConfig
from feather.data.composite_loader import _DestinECatalogAdapter
from feather.data.kerchunk_loader import KerchunkParquetLoader
from feather.diag import _berkeley, _native_maps
from feather.diag.global_biases import GlobalBiases
from feather.util.regrid import BoxInterpolator, regrid
from feather.util.spatial import row_area_weights

CONFIG = "configs/ifs_fesom_eerie_destine.yaml"


def _octahedral(n=8):
    """Octahedral reduced grid with 2n rows (16, 20, … points per row)."""
    x, _ = np.polynomial.legendre.leggauss(2 * n)
    lats = np.rad2deg(np.arcsin(x))[::-1]
    lon, lat = [], []
    for i, la in enumerate(lats):
        k = min(i, 2 * n - 1 - i)
        m = 16 + 4 * k
        lon.append(np.arange(m) * 360.0 / m)
        lat.append(np.full(m, la))
    return np.concatenate(lon), np.concatenate(lat)


# ── Area weights ─────────────────────────────────────────────────────


class TestRowAreaWeights:
    def test_sum_to_one_and_equal_within_row(self):
        _, lat = _octahedral()
        w = row_area_weights(lat)
        assert w.sum() == pytest.approx(1.0)
        for la in np.unique(lat):
            assert np.ptp(w[lat == la]) == 0

    def test_mean_of_sin2_lat(self):
        """The global mean of sin²(lat) is 1/3; an unweighted mean misses it."""
        _, lat = _octahedral(64)
        f = np.sin(np.deg2rad(lat)) ** 2
        assert (row_area_weights(lat) * f).sum() == pytest.approx(1 / 3, abs=1e-3)
        assert abs(f.mean() - 1 / 3) > 5e-3

    def test_order_does_not_matter(self):
        _, lat = _octahedral()
        p = np.random.default_rng(0).permutation(lat.size)
        np.testing.assert_allclose(row_area_weights(lat)[p], row_area_weights(lat[p]))


# ── Box coarsening ───────────────────────────────────────────────────


class TestBoxInterpolator:
    KW = dict(resolution=10.0, influence_radius=2e6, lon_bounds=(0.0, 360.0))

    @staticmethod
    def _fine(step=2.0):
        lon = np.arange(step / 2, 360, step)
        lat = np.arange(-90 + step / 2, 90, step)
        return (a.ravel() for a in np.meshgrid(lon, lat))

    def test_equals_block_mean(self):
        lon, lat = self._fine()
        data = np.random.default_rng(1).normal(size=lon.size)
        out = BoxInterpolator(lon, lat, **self.KW)(data)
        expected = data.reshape(18, 5, 36, 5).mean(axis=(1, 3))
        np.testing.assert_allclose(out, expected, rtol=1e-6)

    def test_same_target_grid_as_nereus(self):
        lon, lat = self._fine()
        data = np.zeros(lon.size)
        _, box = regrid(data, lon=lon, lat=lat, method="box", **self.KW)
        _, near = regrid(data, lon=lon, lat=lat, method="nearest", **self.KW)
        np.testing.assert_array_equal(box.target_lat, near.target_lat)
        np.testing.assert_array_equal(box.target_lon, near.target_lon)

    def test_negative_longitudes(self):
        lon, lat = self._fine()
        data = np.random.default_rng(2).normal(size=lon.size)
        a = BoxInterpolator(lon, lat, **self.KW)(data)
        b = BoxInterpolator(np.where(lon > 180, lon - 360, lon), lat, **self.KW)(data)
        np.testing.assert_allclose(a, b)

    def test_empty_cells_take_nearest_point(self):
        """Reduced grids have fewer points per polar row than the target."""
        lon, lat = _octahedral(16)
        out = BoxInterpolator(lon, lat, **{**self.KW, "resolution": 5.0})(lat)
        assert np.isfinite(out).all()
        assert out[-1].min() > 80

    def test_beyond_radius_stays_nan(self):
        lon, lat = self._fine()
        keep = lat < 40
        out = BoxInterpolator(
            lon[keep], lat[keep], **{**self.KW, "influence_radius": 1e5}
        )(lat[keep])
        assert np.isfinite(out[:13]).all() and np.isnan(out[14:]).all()

    def test_nan_handling(self):
        lon, lat = self._fine()
        data = np.ones(lon.size).reshape(90, 180)
        data[:2, :5] = np.nan   # 10 of 25 points of cell (0, 0)
        data[:3, 5:10] = np.nan  # 15 of 25 points of cell (0, 1)
        out = BoxInterpolator(lon, lat, **self.KW)(data.ravel())
        assert out[0, 0] == 1.0 and np.isnan(out[0, 1])

    def test_rectilinear_and_as_xarray(self):
        lon = np.arange(1, 360, 2.0)
        lat = np.arange(-89, 90, 2.0)
        data = np.random.default_rng(3).normal(size=(90, 180))
        out, interp = regrid(data, lon=lon, lat=lat, method="box",
                             as_xarray=True, **self.KW)
        assert out.dims == ("lat", "lon") and out.shape == (18, 36)
        np.testing.assert_allclose(interp(data), out.values)
        np.testing.assert_allclose(interp(data.ravel()), out.values)


class TestMethodSelection:
    def _diag(self, cfg, **nereus):
        cfg = dataclasses.replace(cfg, nereus={**cfg.nereus, **nereus})
        return GlobalBiases(None, None, cfg)

    def test_off_by_default(self, minimal_config):
        d = self._diag(minimal_config)
        assert d._regrid_method_for(
            "tas", 12_582_912, resolution=0.25, default="nearest") == "nearest"

    @pytest.mark.parametrize("var", ["tas", "pr"])
    def test_only_for_finer_sources(self, minimal_config, var):
        d = self._diag(minimal_config, coarsen="box")
        pick = lambda n: d._regrid_method_for(  # noqa: E731
            var, n, resolution=0.25, default="nearest")
        assert pick(12_582_912) == "box"  # nside 1024
        assert pick(6_599_680) == "box"   # TCo1279
        assert pick(721 * 1440) != "box"  # 0.25° onto 0.25°

    def test_bad_value_rejected(self, minimal_config):
        with pytest.raises(ValueError, match="coarsen"):
            self._diag(minimal_config, coarsen="mean")._regrid_method_for(
                "tas", 12_582_912, resolution=0.25)


# ── Native kerchunk stores ───────────────────────────────────────────


@pytest.fixture
def native_loader(minimal_config, monkeypatch):
    lon, lat = _octahedral()
    lon = np.where(lon > 180, lon - 360, lon)
    time = pd.date_range("2000-01-15", periods=6, freq="MS")
    base = np.broadcast_to(280.0 + np.arange(6)[:, None], (6, lat.size))
    fill = base.copy()
    fill[0, 0] = 9999.0
    ds = xr.Dataset(
        {"mean2t": (("time", "value"), fill, {"units": "K"}),
         "mslhf": (("time", "value"), -base),
         "tprate": (("time", "value"), base * 1e-10),
         "mtdwswrf": (("time", "value"), base),
         "mtnswrf": (("time", "value"), base - 100)},
        coords={"time": time, "lat": ("value", lat), "lon": ("value", lon)},
    ).chunk({"time": 1})
    cfg = dataclasses.replace(
        minimal_config, models=["M"],
        data_source={"type": "kerchunk_parquet", "root": "/none"},
        model_configs={"M": ModelConfig(
            name="M", variant="r2i1p1f1",
            grids={"sfc": "gaussian", "o2d": "latlon"})})
    loader = KerchunkParquetLoader(cfg)
    opened = []

    def fake(model, store_type):
        opened.append(store_type)
        if store_type != "atmos2d_native":
            raise FileNotFoundError(store_type)
        return ds

    monkeypatch.setattr(loader, "_open_store", fake)
    return loader, cfg, opened, lon, lat


class TestNativeLoader:
    def test_lazy_healpix_like_layout(self, native_loader):
        loader, _, opened, lon, lat = native_loader
        da = loader.load_var("M", "tas")
        assert da.dims == ("time", "values") and da.chunks is not None
        assert set(opened) == {"atmos2d_native"}
        assert np.isnan(da.values[0, 0]) and np.isfinite(da.values[1:]).all()
        x, y = loader.load_coords("M", "tas")
        assert x.min() >= 0 and x.shape == y.shape == (lat.size,)
        np.testing.assert_allclose(da.latitude, lat)

    def test_scales_and_derived(self, native_loader):
        loader = native_loader[0]
        assert loader.load_var("M", "hfls").values[0, 0] == pytest.approx(280)
        assert loader.load_var("M", "pr").values[0, 0] == pytest.approx(2.8e-5)
        np.testing.assert_allclose(loader.load_var("M", "rsut").values, 100, atol=1e-4)

    def test_period(self, native_loader):
        assert native_loader[0].load_var(
            "M", "hfls", period=("2000-02", "2000-03")).sizes["time"] == 2

    @pytest.mark.parametrize("var,table", [("tasmin", None), ("pr", "day")])
    def test_daily_refused(self, native_loader, var, table):
        with pytest.raises(KeyError, match="native Gaussian"):
            native_loader[0].load_var("M", var, table=table)

    def test_latlon_model_unaffected(self, native_loader):
        loader, cfg, *_ = native_loader
        cfg.model_configs["M"].grids["sfc"] = "latlon"
        assert not loader._is_native_atmos("M")

    def test_store_path(self, minimal_config, tmp_path):
        d = tmp_path / "r2i1p1f1" / "atmos" / "native"
        (d / "2D_monthly_native_atmos_avg.parq").mkdir(parents=True)
        cfg = dataclasses.replace(
            minimal_config, data_source={"root": str(tmp_path)},
            model_configs={"M": ModelConfig(name="M", variant="r2i1p1f1")})
        p = KerchunkParquetLoader(cfg)._store_path("M", "atmos2d_native")
        assert p == d / "2D_monthly_native_atmos_avg.parq"

    def test_global_mean_is_area_weighted(self, native_loader):
        loader, cfg, _, _, lat = native_loader
        d = GlobalBiases(loader, None, cfg)
        da = loader.load_var("M", "hfls").isel(time=0)
        f = da.copy(data=np.sin(np.deg2rad(lat)) ** 2)
        assert float(d._model_global_mean(f, "M")) == pytest.approx(
            float((row_area_weights(lat) * f.values).sum()))


def test_berkeley_mask_on_gaussian_points():
    frac = xr.DataArray(
        np.array([[0.0, 1.0], [1.0, 0.0]]), dims=("lat", "lon"),
        coords={"lat": [-45.0, 45.0], "lon": [90.0, 270.0]})
    out = _berkeley.land_fraction_on_grid(
        frac, np.array([80.0, 280.0, 100.0]), np.array([-40.0, -50.0, 60.0]),
        "gaussian")
    np.testing.assert_array_equal(out, [0, 1, 1])


# ── DestinE conventions in a CMOR config ─────────────────────────────


class TestDestinEToCmor:
    def _load(self, minimal_config, var, value, units, source):
        cfg = dataclasses.replace(
            minimal_config, data_source={"type": source},
            model_configs={"D": ModelConfig(
                name="D", catalog_key="ifs-fesom", experiment="baseline_hist")})
        cat = SimpleNamespace(load_var=lambda key, v: xr.DataArray(
            np.full((2, 4), value), dims=("time", "values"), attrs={"units": units}))
        return _DestinECatalogAdapter(cfg, cat).load_var("D", var)

    @pytest.mark.parametrize("var,value,units,expected,out_units", [
        ("hfls", -90.0, "W m**-2", 90.0, "W m**-2"),
        ("hfss", -15.0, "W m**-2", 15.0, "W m**-2"),
        ("tos", 290.0, "K", 16.85, "degC"),
        ("thetao", 280.0, "K", 6.85, "degC"),
        ("tas", 290.0, "K", 290.0, "K"),
        ("rss", 160.0, "W m**-2", 160.0, "W m**-2"),
    ])
    def test_cmor_config(self, minimal_config, var, value, units, expected, out_units):
        da = self._load(minimal_config, var, value, units, "cmor")
        np.testing.assert_allclose(da.values, expected)
        assert da.attrs["units"] == out_units

    @pytest.mark.parametrize("var,value", [("hfls", -90.0), ("tos", 290.0)])
    def test_destine_config_unchanged(self, minimal_config, var, value):
        da = self._load(minimal_config, var, value, "K", "destine_catalog")
        np.testing.assert_allclose(da.values, value)


# ── Original-grid figures ────────────────────────────────────────────


class TestNativeMapsHelpers:
    def test_disabled_by_default(self, minimal_config):
        assert _native_maps.settings(minimal_config) is None
        assert _native_maps.figure_ids("tas", None) == []

    def test_no_regions(self):
        cfg = _native_maps.settings(SimpleNamespace(
            project={"native_maps": {"enabled": True, "regions": []}}))
        assert _native_maps.figure_ids("tas", cfg) == [
            "tas_annual_native_combined", "tas_djf_native_combined",
            "tas_jja_native_combined"]

    def test_grid_labels(self):
        assert _native_maps.grid_label(
            "healpix", np.zeros(12 * 1024**2), None) == "HEALPix nside 1024, ~6.4 km"
        assert "6,599,680 points, ~8.8 km" in _native_maps.grid_label(
            "gaussian", np.zeros(6_599_680), None)
        lon, lat = np.meshgrid(np.arange(0, 360, 0.25), np.linspace(-90, 90, 721))
        assert _native_maps.grid_label("latlon", lon, lat) == "lat/lon 0.25°"

    @pytest.mark.parametrize("extent", [(4, 17, 43, 49), (-10, 10, -5, 5),
                                        (170, 190, -20, 0)])
    def test_sample_region_picks_nearest_point(self, extent):
        lon, lat = (a.ravel() for a in np.meshgrid(
            np.arange(0, 360, 1.0), np.arange(-89.5, 90, 1.0)))
        idx, (ny, nx) = _native_maps.sample_region(lon, lat, extent, 0.5)
        assert (ny, nx) == ((extent[3] - extent[2]) * 2, (extent[1] - extent[0]) * 2)
        px = extent[0] + (np.arange(nx) + 0.5) * 0.5
        dlon = (lon[idx].reshape(ny, nx) - px + 180) % 360 - 180
        assert np.abs(dlon).max() <= 0.5 + 1e-9
        assert np.all(np.diff(lat[idx].reshape(ny, nx)[:, 0]) >= 0)


    def test_sample_globe(self):
        """Pixels show the nearest point; pixels off the globe are -1."""
        import cartopy.crs as ccrs

        lon, lat = (a.ravel() for a in np.meshgrid(
            np.arange(0, 360, 2.0), np.arange(-89, 90, 2.0)))
        idx, extent = _native_maps.sample_globe(lon, lat, ccrs.Robinson(), 5.0)
        ny, nx = idx.shape
        assert nx == 72 and extent[0] == -extent[1]
        assert (idx[0, [0, -1]] == -1).all() and (idx[-1, [0, -1]] == -1).all()
        mid = idx[ny // 2]
        assert (mid >= 0).all()
        # Equator, west to east: 180°W … 180°E.
        x = np.linspace(-180 + 2.5, 180 - 2.5, 72)
        assert np.abs((lon[mid] - x + 180) % 360 - 180).max() < 3
        assert lat[idx[-1, nx // 2]] >= 85 and lat[idx[0, nx // 2]] <= -85


class TestNativeFigures:
    IDS = ["tas_annual_native_combined", "tas_annual_native_regions"]

    def _cfg(self, base, enabled=True):
        return dataclasses.replace(base, project={
            **(base.project or {}),
            "native_maps": {
                "enabled": enabled, "periods": ["annual"], "resolution": 5.0,
                "zoom_resolution": 1.0,
                "regions": {"box": {"label": "Box", "extent": [-20, 40, 0, 40]}}}})

    def _figs(self, loader, obs, cfg):
        d = GlobalBiases(loader, obs, cfg, variables=["tas"], period=("1990", "1990"))
        res = d._compute_variable("tas")
        return d, res, d._plot_variable("tas", res)

    def test_native_first_with_unregridded_values(
            self, mock_model_loader, mock_obs_loader, minimal_config, synth_healpix):
        d, res, figs = self._figs(
            mock_model_loader, mock_obs_loader, self._cfg(minimal_config))
        ids = [m["figure_id"] for _, m in figs]
        assert ids[:2] == self.IDS
        assert ids[2] == "tas_annual_bias_combined"
        native = res["native"]
        assert list(native)[0] == "ERA5"
        model = d.config.models[0]
        assert native[model]["fields"]["annual"].size == 768
        np.testing.assert_allclose(
            native[model]["fields"]["annual"],
            synth_healpix["avg_2t"].mean("time").values, rtol=1e-6)
        meta = figs[0][1]
        assert "without remapping" in meta["description"]
        assert "HEALPix nside 8" in meta["description"]
        json.dumps(meta)

    def test_disabled_adds_nothing(
            self, mock_model_loader, mock_obs_loader, minimal_config):
        _, res, figs = self._figs(
            mock_model_loader, mock_obs_loader, self._cfg(minimal_config, False))
        assert res["native"] == {}
        assert not [m for _, m in figs if "native" in m["figure_id"]]

    def test_website_puts_native_first(self, tmp_path):
        from feather.website.generator import SiteGenerator

        names = ["tas_annual_bias_combined", "tas_annual_native_regions",
                 "tas_annual_native_combined", "psl_jja_bias_combined"]
        got = sorted((f"{n}.png" for n in names),
                     key=SiteGenerator._figure_sort_key)
        assert [g[:-4] for g in got] == [
            "psl_jja_bias_combined", "tas_annual_native_combined",
            "tas_annual_native_regions", "tas_annual_bias_combined"]


# ── Shipped config ───────────────────────────────────────────────────


class TestConfig:
    def test_loads(self):
        cfg = FeatherConfig.from_yaml(CONFIG)
        assert cfg.is_multi_source() and cfg.get_data_source_type() == "cmor"
        assert cfg.get_period() == ("1990", "2014")
        assert cfg.use_box_coarsening()
        assert {f: len(m) for f, m in cfg.get_model_families().items()} == {
            "IFS-FESOM DestinE": 1, "IFS-FESOM2-SR EERIE": 3}
        assert [cfg.get_grid_type(m, "sfc") for m in cfg.models] == [
            "healpix", "latlon", "gaussian", "gaussian"]
        assert {cfg.get_grid_type(m, "o2d") for m in cfg.models[1:]} == {"latlon"}
        assert "IFS-FESOM-DestinE" in cfg.ocean_3d["depth_levels"]
        assert _native_maps.settings(cfg)["periods"] == ["annual", "DJF", "JJA"]

