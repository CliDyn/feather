#!/usr/bin/env python
# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Patch one month of a monthly FDB/GRIB kerchunk store after it was re-archived.

The native atmosphere stores of IFS-FESOM2 r2/r3 reference one GRIB file per
variable and month inside an FDB. When the data owner re-archives a month, the
files get new names and the store fails with ``ReferenceNotReachable`` (r3
1999-10, re-archived 2026-10-13).
A month still incomplete when the store was built has no record at all for some
variables; those read as missing values without an error and are filled in too.

This script copies the store and points the month's records at the new files.
Each record is matched by the GRIB metadata of its message (paramId, level type
and level, date, grid size), never by file order. It stops without
writing if a record has no match, or more than one.

    python scripts/kerchunk_patch_grib_month.py SRC.parq DST.parq --month 1999-10

Runs in the feather env (eccodes + pyarrow). ``--check`` compares every patched
field with the neighbouring months of the same variable.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import eccodes
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _messages(path: str):
    """Yield (offset, size, keys) for every GRIB message in *path*."""
    with open(path, "rb") as f:
        while (h := eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                yield (
                    eccodes.codes_get_message_offset(h),
                    eccodes.codes_get_message_size(h),
                    {k: eccodes.codes_get(h, k) for k in
                     ("paramId", "typeOfLevel", "level", "dataDate",
                      "numberOfPoints", "shortName")},
                )
            finally:
                eccodes.codes_release(h)


def _year_month(path: str) -> tuple[int, int]:
    """(year, month) from ``…:clmn:{year}[_bkp]/{month}:high:fc:sfc.….data``."""
    folder, name = os.path.split(path)
    return int(folder.rsplit(":", 1)[1][:4]), int(name.split(":", 1)[0])


def _field(path: str, offset: int, size: int) -> np.ndarray:
    with open(path, "rb") as f:
        f.seek(offset)
        h = eccodes.codes_new_from_message(f.read(size))
    try:
        eccodes.codes_set(h, "missingValue", 9999)
        v = eccodes.codes_get_values(h)
    finally:
        eccodes.codes_release(h)
    return np.where(v == 9999, np.nan, v)


def patch(src: Path, dst: Path, month: str, check: bool) -> None:
    if dst.exists():
        raise SystemExit(f"{dst} exists already")
    meta = json.loads((src / ".zmetadata").read_text())
    zarr, record_size = meta["metadata"], meta["record_size"]
    year, mon = (int(x) for x in month.split("-"))

    # Variables with one record per month, and the month's stale record.
    todo = {}
    for key, arr in zarr.items():
        if not key.endswith("/.zarray") or len(arr["shape"]) != 2:
            continue
        if arr["chunks"] != [1, arr["shape"][1]] or arr["shape"][0] > record_size:
            raise SystemExit(f"{key}: not one record per time step")
        var = key[: -len("/.zarray")]
        table = pq.read_table(src / var / "refs.0.parq")
        paths = table["path"].to_pylist()
        # Position in time, not file name: a month that was incomplete when the
        # store was built has no record at all and would read as missing values.
        y0, m0 = _year_month(paths[0])
        row = (year - y0) * 12 + mon - m0
        if not 0 < row < arr["shape"][0] - 1:
            raise SystemExit(f"{var}: {month} is not inside the store")
        for step in (-1, 1):
            y, m = _year_month(paths[row + step])
            if (y - year) * 12 + m - mon != step:
                raise SystemExit(f"{var}: records around {month} are out of order")
        if paths[row] and os.path.exists(paths[row]):
            raise SystemExit(f"{var}: the file of {month} still exists")
        todo[var] = (table, paths, row, arr["shape"][1])

    absent = sum(not p[r] for _, p, r, _ in todo.values())
    print(f"{month}: {absent} variables without a record, "
          f"{len(todo) - absent} with a deleted file")
    stem = os.path.dirname(next(iter(todo.values()))[1][0]).rsplit(":", 1)[0]
    folders = {f"{stem}:{year}"}
    kinds = {f"{mon}:" + os.path.basename(p[0]).split(".")[0].split(":", 1)[1]
             for _, p, _, _ in todo.values()}
    new = []
    for folder in folders:
        for name in sorted(os.listdir(folder)):
            if name.endswith(".data") and name.split(".")[0] in kinds:
                full = os.path.join(folder, name)
                new += [(full, *m) for m in _messages(full)]
    print(f"{len(todo)} variables, {len(new)} GRIB messages for {month}")

    found = {}
    for var, (_, paths, row, n) in todo.items():
        attrs = zarr[f"{var}/.zattrs"]
        ref = paths[row - 1]  # an intact neighbour gives level and date style
        off, size = (todo[var][0][c][row - 1].as_py() for c in ("offset", "size"))
        want = next(k for o, _, k in _messages(ref) if o == off)
        hits = [m for m in new
                if m[3]["paramId"] == attrs["paramId"] == want["paramId"]
                and m[3]["typeOfLevel"] == want["typeOfLevel"]
                and m[3]["level"] == want["level"]
                and m[3]["numberOfPoints"] == n
                and m[3]["dataDate"] // 100 == year * 100 + mon]
        if len(hits) != 1:
            raise SystemExit(f"{var}: {len(hits)} matching messages, expected 1")
        found[var] = hits[0]

    if check:
        for var, (table, paths, row, _) in todo.items():
            a = _field(*found[var][:3])
            nb = [_field(paths[r], table["offset"][r].as_py(), table["size"][r].as_py())
                  for r in (row - 1, row + 1)]
            ref = (nb[0] + nb[1]) / 2
            ok = np.isfinite(a) & np.isfinite(ref)
            same_mask = np.array_equal(np.isnan(a), np.isnan(nb[0]))
            sd = np.nanstd(ref[ok])
            corr = np.corrcoef(a[ok], ref[ok])[0, 1] if sd > 0 else np.nan
            print(f"{var:12s} mean {np.nanmean(a):12.5g}  neighbours "
                  f"{np.nanmean(nb[0]):12.5g} {np.nanmean(nb[1]):12.5g}  "
                  f"r {corr:6.3f}  mask {'same' if same_mask else 'DIFFERS'}")

    shutil.copytree(src, dst, copy_function=shutil.copyfile)
    for var, (table, paths, row, _) in todo.items():
        path, offset, size, _ = found[var]
        cols = {c: table[c].to_pylist() for c in ("path", "offset", "size")}
        cols["path"][row], cols["offset"][row], cols["size"][row] = path, offset, size
        for c, values in cols.items():
            i = table.schema.get_field_index(c)
            table = table.set_column(
                i, table.schema.field(i), pa.array(values, type=table.schema.field(i).type))
        target = dst / var / "refs.0.parq"
        pq.write_table(table, target, compression="zstd")
    print(f"wrote {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    patch(a.src, a.dst, a.month, a.check)
