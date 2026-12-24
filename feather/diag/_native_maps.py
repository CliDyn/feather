# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Climatology maps of every dataset on its own grid, before any regridding.

The bias maps need a common grid; these figures show what went in.  Each panel
is drawn from the dataset's own points: a display pixel takes the value of the
nearest one, with no averaging or interpolation between points.

Two figures per variable and period:

* ``{var}_{period}_native_combined`` — global maps.  A panel is ~1000 pixels
  wide, so differences between kilometre-scale grids cannot be seen here.
* ``{var}_{period}_native_regions`` — zooms, where they can.

Off unless the config has::

    project:
      native_maps:
        enabled: true
        periods: [annual, DJF, JJA]
        resolution: 0.2          # display pixels of the global maps (degrees)
        zoom_resolution: 0.02    # display pixels of the zooms (degrees)
        regions:                 # [] / {} → no zoom figure
          alps: {label: "Alps", extent: [4, 17, 43, 49]}   # W, E, S, N
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_DEFAULT_REGIONS = {
    "alps": {"label": "Alps", "extent": [4, 17, 43, 49]},
    "borneo_sulawesi": {
        "label": "Borneo and Sulawesi", "extent": [108, 126, -6, 8]},
}
_EARTH_AREA_KM2 = 5.10065e8


def settings(config: Any) -> dict | None:
    """Resolved ``project.native_maps`` block, or None when disabled."""
    raw = (getattr(config, "project", None) or {}).get("native_maps") or {}
    if not raw.get("enabled", False):
        return None
    regions = raw.get("regions", _DEFAULT_REGIONS) or {}
    return {
        "periods": [str(p) for p in raw.get("periods", ["annual", "DJF", "JJA"])],
        "resolution": float(raw.get("resolution", 0.2)),
        "zoom_resolution": float(raw.get("zoom_resolution", 0.02)),
        "regions": regions,
    }


def figure_ids(var: str, cfg: dict | None) -> list[str]:
    """Figure ids expected for *var* (empty when disabled)."""
    if not cfg:
        return []
    kinds = ["combined"] + (["regions"] if cfg["regions"] else [])
    return [f"{var}_{p.lower()}_native_{k}" for p in cfg["periods"] for k in kinds]


def grid_label(grid_type: str, lon: np.ndarray, lat: np.ndarray) -> str:
    """Short description of a grid, e.g. ``HEALPix nside 1024, ~6.4 km``."""
    n = np.asarray(lon).size
    if grid_type == "latlon":
        step = abs(float(np.asarray(lat)[1, 0] - np.asarray(lat)[0, 0]))
        return f"lat/lon {step:g}°"
    km = f"~{math.sqrt(_EARTH_AREA_KM2 / n):.2g} km"
    if grid_type == "gaussian":
        return f"reduced Gaussian, {n:,} points, {km}"
    return f"HEALPix nside {int(round(math.sqrt(n / 12)))}, {km}"


def collect(clim, seasonal, lon, lat, grid_type: str, cfg: dict) -> dict:
    """Flattened native fields of one dataset for the configured periods."""
    fields = {}
    for period in cfg["periods"]:
        if period == "annual":
            da = clim
        elif period in seasonal:
            da = seasonal[period]
        else:
            continue
        fields[period] = np.asarray(da.values, dtype=np.float32).ravel()
    return {
        "lon": np.asarray(lon).ravel(), "lat": np.asarray(lat).ravel(),
        "label": grid_label(grid_type, lon, lat), "fields": fields,
    }


def sample_region(lon, lat, extent, resolution: float):
    """Nearest-point lookup table for a lon/lat box.

    Returns ``(index, shape)``: for each display pixel (rows south → north)
    the position of the nearest source point.  Longitudes are taken relative
    to the box centre, so boxes may cross the 0° or 180° meridian.
    """
    from scipy.spatial import cKDTree

    west, east, south, north = extent
    centre = 0.5 * (west + east)
    half = 0.5 * (east - west)
    x = (lon - centre + 180.0) % 360.0 - 180.0
    margin = 2.0  # degrees; wider than any grid spacing evaluated here
    near = np.flatnonzero(
        (np.abs(x) <= half + margin)
        & (lat >= south - margin) & (lat <= north + margin))
    if near.size == 0:
        raise ValueError(f"no grid points in {extent}")
    nx = max(1, int(round((east - west) / resolution)))
    ny = max(1, int(round((north - south) / resolution)))
    px = -half + (np.arange(nx) + 0.5) * (2 * half / nx)
    py = south + (np.arange(ny) + 0.5) * ((north - south) / ny)
    # Equidistant plane at the box's mean latitude.
    shrink = math.cos(math.radians(0.5 * (south + north)))
    gx, gy = np.meshgrid(px * shrink, py)
    tree = cKDTree(np.column_stack([x[near] * shrink, lat[near]]))
    _, j = tree.query(np.column_stack([gx.ravel(), gy.ravel()]))
    return near[j], (ny, nx)


def _xyz(lon, lat) -> np.ndarray:
    lo, la = np.deg2rad(lon), np.deg2rad(lat)
    return np.column_stack(
        [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def sample_globe(lon, lat, proj, resolution: float):
    """Nearest-point lookup table for the pixels of a global projected map.

    The map is sampled in projection space, so a source value is moved once
    only: from its grid point to the pixels nearest to it.  Returns
    ``(index, extent)``; *index* is −1 outside the globe outline.
    """
    import cartopy.crs as ccrs
    from scipy.spatial import cKDTree

    x0, x1 = proj.x_limits
    y0, y1 = proj.y_limits
    nx = max(2, int(round(360.0 / resolution)))
    ny = max(2, int(round(nx * (y1 - y0) / (x1 - x0))))
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx,
                         y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny)
    geo = ccrs.PlateCarree().transform_points(proj, gx, gy)
    plon, plat = geo[..., 0], geo[..., 1]
    on_globe = np.isfinite(plon) & np.isfinite(plat) & (np.abs(plon) <= 180.0)
    # The inverse projection may return a wrapped longitude beyond the
    # outline; such pixels do not project back onto themselves.
    back = proj.transform_points(
        ccrs.PlateCarree(), np.where(on_globe, plon, 0.0),
        np.where(on_globe, plat, 0.0))
    tol = (x1 - x0) / nx
    on_globe &= (np.abs(back[..., 0] - gx) < tol) & (np.abs(back[..., 1] - gy) < tol)

    index = np.full(gx.shape, -1, dtype=np.int64)
    _, j = cKDTree(_xyz(lon, lat)).query(_xyz(plon[on_globe], plat[on_globe]))
    index[on_globe] = j
    return index, (x0, x1, y0, y1)


def _percentiles(arrays) -> tuple[float, float]:
    vals = np.concatenate([a[np.isfinite(a)].ravel() for a in arrays])
    if vals.size == 0:
        return 0.0, 1.0
    return float(np.percentile(vals, 2)), float(np.percentile(vals, 98))


def _plot_global(panels, *, cmap, vmin, vmax, units, resolution, title, cache):
    import matplotlib.pyplot as plt
    from nereus.plotting import get_projection

    ncols = min(3, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    proj = get_projection("rob")
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(7 * ncols, 4.4 * nrows + 0.6), squeeze=False,
        subplot_kw={"projection": proj}, layout="constrained")
    flat = axes.ravel()
    for ax, (name, grid, values, lon, lat) in zip(flat, panels):
        # One lookup per grid: it is reused for every variable and period.
        key = (lon.size, *(round(float(a[i]), 4)
                           for a in (lon, lat) for i in (0, 1, -1)))
        if key not in cache:
            cache[key] = sample_globe(lon, lat, proj, resolution)
        index, extent = cache[key]
        image = np.where(index >= 0, values[index], np.nan)
        im = ax.imshow(image, origin="lower", extent=extent, transform=proj,
                       interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_global()
        ax.coastlines(linewidth=0.5)
        ax.set_title(f"{name}\n{grid}")
    for ax in flat[len(panels):]:
        ax.set_visible(False)
    fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.5,
                 aspect=40, pad=0.02, label=units)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    return fig


def _plot_regions(panels, regions, *, cmap, units, resolution, title,
                  zero_anchor):
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    nrows, ncols = len(regions), len(panels)
    fig = plt.figure(figsize=(4.6 * ncols, 3.7 * nrows + 0.4),
                     layout="constrained")
    for r, region in enumerate(regions.values()):
        west, east, south, north = (float(v) for v in region["extent"])
        centre = 0.5 * (west + east)
        proj = ccrs.PlateCarree(central_longitude=centre)
        images = []
        for _, _, values, lon, lat in panels:
            idx, shape = sample_region(
                lon, lat, (west, east, south, north), resolution)
            images.append(values[idx].reshape(shape))
        vmin, vmax = _percentiles(images)
        if zero_anchor is not None:
            vmin, vmax = zero_anchor(vmin, vmax)
        axes = []
        for c, (panel, image) in enumerate(zip(panels, images)):
            ax = fig.add_subplot(nrows, ncols, r * ncols + c + 1, projection=proj)
            im = ax.imshow(
                image, origin="lower", interpolation="nearest",
                extent=(west - centre, east - centre, south, north),
                transform=proj, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.coastlines("50m", linewidth=0.7)
            ax.set_title(
                f"{panel[0]}\n{panel[1]}" if r == 0 else panel[0], fontsize=9)
            if c == 0:
                ax.text(-0.04, 0.5, region.get("label", ""), rotation=90,
                        ha="right", va="center", transform=ax.transAxes,
                        fontsize=11, fontweight="bold")
            axes.append(ax)
        fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01, label=units)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    return fig


def plot(diag, var, var_info, native, period_key, period_label, *,
         scale, offset, cmap, vmin, vmax, units, zero_anchor=None) -> list:
    """``[(figure, metadata), …]`` for one variable and period."""
    cfg = diag._native_maps
    if not cfg or period_key not in cfg["periods"]:
        return []
    panels = [
        (name, d["label"], d["fields"][period_key] * scale + offset,
         d["lon"], d["lat"])
        for name, d in native.items() if period_key in d["fields"]
    ]
    if not panels:
        return []
    models = [p[0] for p in panels if p[0] != var_info.obs_dataset]
    grids = "; ".join(f"{p[0]}: {p[1]}" for p in panels)
    name = f"{var_info.long_name} {period_label}"
    fid = f"{var}_{period_key.lower()}_native"
    common = dict(models=models, variables=[var],
                  plot_type="combined_map", period=diag.period)

    out = [(
        _plot_global(
            panels, cmap=cmap, vmin=vmin, vmax=vmax, units=units,
            resolution=cfg["resolution"], title=f"{name} — original grids",
            cache=diag._native_lookup),
        diag._build_metadata(
            title=f"{name} on the original grids",
            figure_id=f"{fid}_combined",
            description=(
                f"{period_label} climatology of {var_info.long_name}, each "
                f"dataset on its own grid, without remapping to a common grid "
                f"({grids}). Full fields, not biases; one colour scale. "
                f"Each display pixel (~{cfg['resolution']:g}°) shows the nearest "
                f"source point."),
            **common),
    )]
    if cfg["regions"]:
        labels = ", ".join(
            r.get("label", k) for k, r in cfg["regions"].items())
        out.append((
            _plot_regions(
                panels, cfg["regions"], cmap=cmap, units=units,
                resolution=cfg["zoom_resolution"], zero_anchor=zero_anchor,
                title=f"{name} — original grids, regional detail"),
            diag._build_metadata(
                title=f"{name} on the original grids: {labels}",
                figure_id=f"{fid}_regions",
                description=(
                    f"{period_label} climatology of {var_info.long_name} over "
                    f"{labels}, each dataset on its own grid, without "
                    f"remapping to a common grid ({grids}). Full fields, not "
                    f"biases; one colour scale per region."),
                **common),
        ))
    return out
