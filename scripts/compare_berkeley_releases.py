#!/usr/bin/env python
# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Compare two builds of the Berkeley Earth 0.25 deg Global TAVG file over land.

Differences (NEW - OLD) of the annual/DJF/JJA climatology (K) and linear trend
(K/decade) of absolute temperature (anomaly + the file's own 1951-1980
climatology), on land cells (land_mask >= threshold in both files).

Definitions follow feather.util.temporal: the annual climatology is the plain
mean of all months; trends are OLS slopes of calendar-year means, or of seasonal
means with December counted in the next year. As there, the incomplete first and
last DJF are kept. Cells with a missing month in either file are excluded and
counted (feather itself would skip the missing months).

All of these are weighted sums over months, so months are streamed in parallel
processes and no time series is held in memory.

    python scripts/compare_berkeley_releases.py --out DIR [--workers 8]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import netCDF4
import numpy as np

ROOT = Path("/work/bm1344/AWI/OBS/berkeleyearth")
NAME = "Global_TAVG_Gridded_0p25deg.nc"
SEASONS = {"annual": range(1, 13), "DJF": (12, 1, 2), "JJA": (6, 7, 8)}
KINDS = ("clim", "trend")


def year_month(dec):
    """Decimal mid-month years -> integer (year, month)."""
    years = np.floor(dec).astype(int)
    return years, np.floor((dec - years) * 12).astype(int) + 1


def month_weights(years, months):
    """Weights (2 kinds * 3 seasons, n_months) turning monthly data into fields."""
    out = []
    for kind in KINDS:
        for season, members in SEASONS.items():
            use = np.isin(months, list(members))
            w = np.zeros(len(years))
            if kind == "clim":
                w[use] = 1.0 / use.sum()
            else:
                y = years + ((months == 12) if season == "DJF" else 0)
                uy, inv, n = np.unique(y[use], return_inverse=True, return_counts=True)
                if len(uy) < 2:
                    raise SystemExit("Trends need at least two years")
                if season == "annual":  # feather regresses on year-end dates
                    ends = np.array([f"{v}-12-31" for v in uy], "datetime64[D]")
                    x = (ends - ends[0]).astype(float) / 365.25
                else:
                    x = (uy - uy[0]).astype(float)
                x -= x.mean()
                w[use] = (10.0 * x / (x @ x) / n)[inv]
            out.append(w)
    return np.array(out)


def partial_sums(task):
    """Weighted sums of absolute temperature over some time indices of a file."""
    path, idx, months, weights = task
    with netCDF4.Dataset(path) as ds:
        clim = np.ma.filled(ds["climatology"][:].astype("f8"), np.nan)
        var = ds["temperature"]
        total = np.zeros((len(weights),) + clim.shape[1:])
        for t, m, w in zip(idx, months, weights.T):
            field = np.ma.filled(var[int(t)].astype("f8"), np.nan) + clim[m - 1]
            for k in range(len(w)):
                # Always add, also with zero weight: NaN months must propagate.
                total[k] += w[k] * field
    return total


def open_meta(path, y0, y1):
    with netCDF4.Dataset(path) as ds:
        years, months = year_month(np.asarray(ds["time"][:]))
        idx = np.where((years >= y0) & (years <= y1))[0]
        want = [(y, m) for y in range(y0, y1 + 1) for m in range(1, 13)]
        if list(zip(years[idx], months[idx])) != want:
            raise SystemExit(f"{path}: {y0}-{y1} is not a complete monthly series")
        return {
            "idx": idx, "years": years[idx], "months": months[idx],
            "lat": np.asarray(ds["latitude"][:]), "lon": np.asarray(ds["longitude"][:]),
            "land": np.ma.filled(ds["land_mask"][:], np.nan),
            "last": f"{years[-1]}-{months[-1]:02d}",
            "attrs": {a: str(getattr(ds, a, "")) for a in (
                "file_creation", "land_source_analysis_date",
                "ocean_source_analysis_date")},
        }


def weighted_quantile(v, w, q):
    order = np.argsort(v)
    cum = np.cumsum(w[order])
    return float(v[order][np.searchsorted(cum, q * cum[-1])])


def stats(old, new, w):
    d = new - old
    w = w / w.sum()
    a, b = old - w @ old, new - w @ new
    return {
        "old_mean": float(w @ old), "new_mean": float(w @ new),
        "diff_mean": float(w @ d), "diff_rms": float(np.sqrt(w @ d**2)),
        "diff_abs_p50": weighted_quantile(abs(d), w, 0.5),
        "diff_abs_p95": weighted_quantile(abs(d), w, 0.95),
        "diff_abs_max": float(abs(d).max()),
        "pattern_corr": float((w @ (a * b)) / np.sqrt((w @ a**2) * (w @ b**2))),
        "area_pct_absdiff_gt_0.1": float(100 * w[abs(d) > 0.1].sum()),
    }


def plot(lon, lat, diffs, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(17, 7), constrained_layout=True)
    ext = [lon[0], lon[-1], lat[0], lat[-1]]
    for r, (kind, unit) in enumerate(zip(KINDS, ("K", "K/decade"))):
        row = [diffs[f"{kind}_{s}"] for s in SEASONS]
        lim = max(np.nanpercentile(abs(np.stack(row)), 98), 1e-6)
        for ax, season, d in zip(axes[r], SEASONS, row):
            im = ax.imshow(d, origin="lower", extent=ext, cmap="RdBu_r",
                           vmin=-lim, vmax=lim, aspect="auto")
            ax.set_title(f"{kind} {season}, new - old")
        fig.colorbar(im, ax=axes[r], label=unit, extend="both")
    fig.suptitle(title)
    fig.savefig(path, dpi=130)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--old", type=Path, default=ROOT / NAME)
    p.add_argument("--new", type=Path, default=ROOT / "zenodo_20428381" / NAME)
    p.add_argument("--period", type=int, nargs=2, default=(1980, 2014))
    p.add_argument("--land-threshold", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    meta = {k: open_meta(f, *a.period) for k, f in (("old", a.old), ("new", a.new))}
    lat, lon = meta["old"]["lat"], meta["old"]["lon"]
    if not (np.array_equal(lat, meta["new"]["lat"])
            and np.array_equal(lon, meta["new"]["lon"])):
        raise SystemExit("The two files are on different grids")

    tasks, owner = [], []
    for key, f in (("old", a.old), ("new", a.new)):
        m = meta[key]
        weights = month_weights(m["years"], m["months"])
        for part in np.array_split(np.arange(len(m["idx"])), a.workers):
            if len(part):
                tasks.append((f, m["idx"][part], m["months"][part], weights[:, part]))
                owner.append(key)
    fields = {"old": 0.0, "new": 0.0}
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        for key, part in zip(owner, pool.map(partial_sums, tasks)):
            fields[key] = fields[key] + part

    land = {k: meta[k]["land"] >= a.land_threshold for k in meta}
    both = land["old"] & land["new"]
    valid = both & np.isfinite(fields["old"]).all(0) & np.isfinite(fields["new"]).all(0)
    if not valid.any():
        raise SystemExit("No land cell is valid in both files")
    area = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], both.shape)[valid]

    names = [f"{k}_{s}" for k in KINDS for s in SEASONS]
    result = {
        "old": {"path": str(a.old), "last_month": meta["old"]["last"], **meta["old"]["attrs"]},
        "new": {"path": str(a.new), "last_month": meta["new"]["last"], **meta["new"]["attrs"]},
        "period": list(a.period), "land_threshold": a.land_threshold,
        "land_cells_compared": int(valid.sum()),
        "land_cells_in_one_mask_only": int((land["old"] ^ land["new"]).sum()),
        "land_cells_excluded_missing_months": int((both & ~valid).sum()),
        "stats": {n: stats(fields["old"][i][valid], fields["new"][i][valid], area)
                  for i, n in enumerate(names)},
    }
    a.out.mkdir(parents=True, exist_ok=True)
    stem = f"berkeley_release_diff_{a.period[0]}-{a.period[1]}"
    (a.out / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")

    diffs = {}
    with netCDF4.Dataset(a.out / f"{stem}.nc", "w") as ds:
        for n, v, u in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
            ds.createDimension(n, len(v))
            c = ds.createVariable(n, "f8", (n,))
            c[:], c.units = v, u
        for i, n in enumerate(names):
            unit = "K" if n.startswith("clim") else "K/decade"
            diffs[n] = np.where(valid, fields["new"][i] - fields["old"][i], np.nan)
            for tag, v in (("old", fields["old"][i]), ("new", fields["new"][i]),
                           ("diff", diffs[n])):
                c = ds.createVariable(f"{n}_{tag}", "f4", ("lat", "lon"),
                                      zlib=True, fill_value=np.float32(np.nan))
                c[:] = np.where(valid, v, np.nan)
                # The climatologies are in degC; their difference is in K.
                c.units = "degC" if unit == "K" and tag != "diff" else unit
        ds.old_file, ds.new_file = str(a.old), str(a.new)
    plot(lon, lat, diffs, f"Berkeley Earth Global TAVG, land, {a.period[0]}-{a.period[1]}",
         a.out / f"{stem}.png")

    for k in ("old", "new"):
        print(k, result[k])
    for k in ("land_cells_compared", "land_cells_in_one_mask_only",
              "land_cells_excluded_missing_months"):
        print(f"{k}: {result[k]}")
    print("\nnew - old over land (clim in K, trend in K/decade)")
    cols = list(next(iter(result["stats"].values())))
    print(f"{'':14s}" + "".join(f"{c.replace('area_pct_absdiff', '%area|d|'):>16s}" for c in cols))
    for n, s in result["stats"].items():
        print(f"{n:14s}" + "".join(f"{s[c]:16.4f}" for c in cols))
    print(f"\nWrote {a.out / stem}.{{json,nc,png}}")


if __name__ == "__main__":
    main()
