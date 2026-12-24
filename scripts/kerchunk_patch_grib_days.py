#!/usr/bin/env python
# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Patch days of a daily or 6-hourly FDB/GRIB kerchunk store after re-archiving.

Companion of ``kerchunk_patch_grib_month.py`` for the sub-monthly atmosphere
stores of IFS-FESOM2 r2/r3 (one FDB folder per day). For every variable, level
and time step whose data date lies in ``--start`` … ``--end`` (inclusive):

* a record that points at an existing file is kept;
* a record that points at a deleted file, or is empty, gets the re-archived
  message with the same paramId, level, data date/time, step range and grid size;
* a time step the store lacks altogether is inserted into the time axis.

Check the result for continuity: a re-archived period may come from a rerun
(r3 1999-10 does) and then does not join smoothly to the days around it.

It stops without writing if a field has no match, or more than one.

    python scripts/kerchunk_patch_grib_days.py SRC.parq DST.parq \\
        --start 1999-10-02 --end 1999-11-01 [--index FILE.json]

``--index`` caches the GRIB headers of the day folders; stores with the same
FDB (all gr025, or all native) can share it. Runs in the feather env.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import eccodes
import numcodecs
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

COLS = ("path", "offset", "size", "raw")


def _headers(path: str) -> list:
    """``[paramId, level, date, time, step, points, path, offset, size]`` per message."""
    out = []
    with open(path, "rb") as f:
        while (h := eccodes.codes_grib_new_from_file(f, headers_only=True)) is not None:
            get = lambda k, t=int: eccodes.codes_get(h, k, t)  # noqa: E731
            out.append([get("paramId"), get("level"), get("dataDate"), get("dataTime"),
                        get("stepRange", str), get("numberOfPoints"), path,
                        get("offset"), get("totalLength")])
            eccodes.codes_release(h)
    return out


def build_index(stem: str, days, workers: int = 6) -> list:
    files = [e.path for d in days for e in os.scandir(f"{stem}:{d}")
             if e.name.endswith(".data")]
    with ProcessPoolExecutor(workers) as ex:
        return [m for part in ex.map(_headers, files, chunksize=32) for m in part]


def _load(store: Path, var: str, n: int) -> pa.Table:
    files = sorted((store / var).glob("refs.*.parq"),
                   key=lambda p: int(p.name.split(".")[1]))
    if [int(p.name.split(".")[1]) for p in files] != list(range(len(files))):
        raise SystemExit(f"{var}: reference files are not contiguous")
    table = pa.concat_tables([pq.read_table(f) for f in files])
    if table.num_rows < n:
        raise SystemExit(f"{var}: {table.num_rows} records, expected {n}")
    return table.slice(0, n)


def _rows(rows: list, schema: pa.Schema) -> pa.Table:
    return pa.Table.from_pylist(
        [dict(zip(COLS, r)) for r in rows],
        schema=pa.schema([("path", pa.string()), ("offset", pa.int64()),
                          ("size", pa.int64()), ("raw", pa.binary())]),
    ).select(schema.names).cast(schema)


def _write(store: Path, var: str, table: pa.Table, size: int) -> None:
    n = table.num_rows
    if n % size:
        table = pa.concat_tables(
            [table, _rows([(None, 0, 0, None)] * (size - n % size), table.schema)])
    for i in range(0, table.num_rows, size):
        target = store / var / f"refs.{i // size}.parq"
        pq.write_table(table.slice(i, size).combine_chunks(), target, compression="zstd")


def _inline(store: Path, zarr: dict, var: str) -> np.ndarray:
    """Values of a 1-D coordinate stored inline."""
    arr = zarr[f"{var}/.zarray"]
    raw = pq.read_table(store / var / "refs.0.parq")["raw"].to_pylist()
    codec = numcodecs.get_codec(arr["compressor"]) if arr["compressor"] else None
    parts = [np.frombuffer(codec.decode(b) if codec else b, arr["dtype"])
             for b in raw[: -(-arr["shape"][0] // arr["chunks"][0])]]
    return np.concatenate(parts)[: arr["shape"][0]]


def patch(src: Path, dst: Path, start: str, end: str, index: Path | None = None) -> dict:
    if dst.exists():
        raise SystemExit(f"{dst} exists already")
    meta = json.loads((src / ".zmetadata").read_text())
    zarr, rec = meta["metadata"], meta["record_size"]
    if not zarr["time/.zattrs"]["units"].startswith("seconds since 1970-01-01"):
        raise SystemExit("time units are not seconds since 1970-01-01")
    raw_time = _inline(src, zarr, "time")
    time = raw_time.astype("datetime64[s]")
    step = np.median(np.diff(raw_time)).astype("timedelta64[s]")
    levels = _inline(src, zarr, "level") if "level/.zarray" in zarr else None
    dims = {k[:-8]: a for k, a in zarr.items()
            if k.endswith("/.zarray") and a["shape"][0] == len(time)
            and len(a["shape"]) > 1}

    # Time stamp minus data time (0, 3 or 12 h) from an intact record.
    first = np.datetime64(start, "s")
    last = np.datetime64(end, "s") + np.timedelta64(1, "D") - step
    before = int(np.searchsorted(time, first)) - 1
    var0, arr0 = next(iter(dims.items()))
    per0 = arr0["shape"][1] if len(arr0["shape"]) == 3 else 1
    ref = _load(src, var0, len(time) * per0).slice(before * per0, 1).to_pylist()[0]
    h = next(m for m in _headers(ref["path"]) if m[7] == ref["offset"])
    data_time = np.datetime64(f"{h[2]:08d}"[:4] + "-" + f"{h[2]:08d}"[4:6] + "-"
                              + f"{h[2]:08d}"[6:], "s") + np.timedelta64(h[3] // 100, "h")
    shift, step_range = time[before] - data_time, h[4]

    full = np.arange(first + shift, last + shift + step, step)
    a, b = np.searchsorted(time, full[0]), np.searchsorted(time, full[-1], "right")
    position = {t: i for i, t in enumerate(time[a:b], a)}
    if not set(position) <= set(full):
        raise SystemExit("time stamps in the window do not follow the store's step")
    added = [t for t in full if t not in position]
    print(f"{src.name}: {len(dims)} variables, stamp - data time = {shift}, "
          f"window {full[0]} … {full[-1]}, new time steps {[str(t) for t in added]}")

    days = [str(d).replace("-", "") for d in
            np.arange(np.datetime64(start), np.datetime64(end) + 1)]
    stem = os.path.dirname(ref["path"]).rsplit(":", 1)[0]
    if index and index.exists():
        cached = json.loads(index.read_text())
        if cached["stem"] != stem or not set(days) <= set(cached["days"]):
            raise SystemExit(f"{index} was built for another FDB or period")
        messages = cached["messages"]
    else:
        messages = build_index(stem, days)
        if index:
            index.write_text(json.dumps({"stem": stem, "days": days, "messages": messages}))
    lookup = defaultdict(list)
    for m in messages:
        lookup[tuple(m[:6])].append(tuple(m[6:]))

    names: dict = {}
    def alive(path: str) -> bool:
        folder, name = os.path.split(path)
        if folder not in names:
            names[folder] = set(os.listdir(folder)) if os.path.isdir(folder) else set()
        return name in names[folder]

    count = dict(kept=0, deleted=0, empty=0, inserted=0)
    tables = {}
    for var, arr in dims.items():
        levelled = len(arr["shape"]) == 3
        if arr["chunks"] != [1] * (len(arr["shape"]) - 1) + arr["shape"][-1:]:
            raise SystemExit(f"{var}: not one record per field")
        per, points = arr["shape"][1] if levelled else 1, arr["shape"][-1]
        attrs = zarr[f"{var}/.zattrs"]
        old = _load(src, var, len(time) * per)
        win = old.slice(a * per, (b - a) * per).to_pylist()
        before_rows = old.slice(before * per, per)["path"].to_pylist()
        # 2-D fields: the level value of an intact message.
        lev = levels if levelled else [_headers_at(before_rows[0], old, before)]
        rows = []
        for t in full:
            d = str((t - shift).astype("datetime64[m]"))
            date, hhmm = int(d[:10].replace("-", "")), int(d[11:].replace(":", ""))
            for k in range(per):
                r = win[(position[t] - a) * per + k] if t in position else None
                if r and r["path"] and alive(r["path"]):
                    rows.append(tuple(r[c] for c in COLS))
                    count["kept"] += 1
                    continue
                key = (attrs["paramId"], int(lev[k]), date, hhmm, step_range, points)
                hits = lookup[key]
                if len(hits) != 1:
                    raise SystemExit(f"{var} {t} level {lev[k]}: {len(hits)} matching "
                                     f"messages, expected 1")
                rows.append((*hits[0], None))
                count["inserted" if r is None else "deleted" if r["path"] else "empty"] += 1
        tables[var] = pa.concat_tables(
            [old.slice(0, a * per), _rows(rows, old.schema), old.slice(b * per)])
        arr["shape"][0] += len(added)
        if tables[var].num_rows != arr["shape"][0] * per:
            raise SystemExit(f"{var}: wrong number of records")

    shutil.copytree(src, dst, copy_function=shutil.copyfile)
    for var, table in tables.items():
        _write(dst, var, table, rec)
    if added:
        new = np.sort(np.concatenate([time, added])).astype("int64").astype(
            zarr["time/.zarray"]["dtype"])
        codec = numcodecs.get_codec(zarr["time/.zarray"]["compressor"])
        schema = pq.read_schema(src / "time" / "refs.0.parq")
        _write(dst, "time", _rows([(None, 0, 0, bytes(codec.encode(new.tobytes())))],
                                  schema), rec)
        zarr["time/.zarray"].update(shape=[len(new)], chunks=[len(new)])
        (dst / ".zmetadata").write_text(json.dumps(meta))
    print(f"wrote {dst}: {count}")
    return count


def _headers_at(path: str, table: pa.Table, row: int) -> int:
    offset = table["offset"][row].as_py()
    return next(m[1] for m in _headers(path) if m[7] == offset)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--start", required=True, help="first data day, YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="last data day, YYYY-MM-DD")
    ap.add_argument("--index", type=Path, help="JSON cache of the GRIB headers")
    x = ap.parse_args()
    patch(x.src, x.dst, x.start, x.end, x.index)
