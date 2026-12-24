# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""scripts/kerchunk_patch_grib_days.py on a tiny daily GRIB archive."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

eccodes = pytest.importorskip("eccodes")
pa = pytest.importorskip("pyarrow")
import numcodecs  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

# On the path, not loaded by file: the header index uses worker processes.
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import kerchunk_patch_grib_days as mod  # noqa: E402

ZSTD = {"id": "zstd", "level": 0}
LEVELS = [500, 850]
SCHEMA = pa.schema([("path", pa.string()), ("offset", pa.int64()),
                    ("size", pa.int64()), ("raw", pa.binary())])


def _message(param, day, level=None):
    h = eccodes.codes_grib_new_from_samples(
        "regular_ll_sfc_grib2" if level is None else "regular_ll_pl_grib2")
    eccodes.codes_set(h, "paramId", param)
    if level is not None:
        eccodes.codes_set(h, "level", level)
    eccodes.codes_set(h, "dataDate", 19991000 + day)
    eccodes.codes_set(h, "dataTime", 0)
    n = eccodes.codes_get(h, "numberOfPoints")
    msg = eccodes.codes_get_message(h)
    eccodes.codes_release(h)
    return msg, n


def _save(store, var, rows):
    (store / var).mkdir(parents=True)
    rows = rows + [(None, 0, 0, None)] * (-len(rows) % 4)
    for i in range(0, len(rows), 4):  # record size 4
        pq.write_table(pa.Table.from_pylist(
            [dict(zip(SCHEMA.names, r)) for r in rows[i:i + 4]], schema=SCHEMA),
            store / var / f"refs.{i // 4}.parq")


@pytest.fixture
def archive(tmp_path):
    """Days 1-6; 3-4 re-archived, day 4 missing from the store's time axis."""
    fdb, src = tmp_path / "fdb:clte", tmp_path / "src.parq"
    days = [1, 2, 3, 5, 6]
    sfc, pl = [], []
    for d in range(1, 7):
        folder = Path(f"{fdb}:199910{d:02d}")
        folder.mkdir()
        tag = "new" if d in (3, 4) else "old"
        msg, n = _message(167, d)
        f = folder / f"sfc.{tag}.data"
        f.write_bytes(msg)
        both = [_message(130, d, lev) for lev in LEVELS]
        g = folder / f"pl.{tag}.data"
        g.write_bytes(both[0][0] + both[1][0])
        if d in days:
            gone = str(f).replace("new", "old")
            sfc.append((gone, 0, len(msg), None))
            size = len(both[0][0])
            pl += [(str(g).replace("new", "old"), 0, size, None),
                   (str(g).replace("new", "old"), size, len(both[1][0]), None)]
            if d == 3:
                pl[-1] = (None, 0, 0, None)  # never recorded
    _save(src, "t2", sfc)
    _save(src, "t", pl)
    enc = numcodecs.get_codec(ZSTD).encode
    time = np.array([np.datetime64(f"1999-10-{d:02d}T12", "s") for d in days]).astype("<i8")
    _save(src, "time", [(None, 0, 0, bytes(enc(time.tobytes())))])
    _save(src, "level", [(None, 0, 0, bytes(enc(np.array(LEVELS, "<i8").tobytes())))])
    meta = {
        "time/.zarray": {"shape": [5], "chunks": [5], "dtype": "<i8", "compressor": ZSTD},
        "time/.zattrs": {"units": "seconds since 1970-01-01T00:00:00"},
        "level/.zarray": {"shape": [2], "chunks": [2], "dtype": "<i8", "compressor": ZSTD},
        "t2/.zarray": {"shape": [5, n], "chunks": [1, n]},
        "t2/.zattrs": {"paramId": 167},
        "t/.zarray": {"shape": [5, 2, both[0][1]], "chunks": [1, 1, both[0][1]]},
        "t/.zattrs": {"paramId": 130},
    }
    (src / ".zmetadata").write_text(json.dumps({"metadata": meta, "record_size": 4}))
    return src, fdb


def test_repoints_fills_and_inserts(archive, tmp_path):
    src, fdb = archive
    dst = tmp_path / "dst.parq"
    count = mod.patch(src, dst, "1999-10-03", "1999-10-05", tmp_path / "index.json")
    # t2: day 3 deleted, 4 inserted, 5 kept; t: day 3 one deleted, one empty.
    assert count == dict(kept=3, deleted=2, empty=1, inserted=3)
    zarr = json.loads((dst / ".zmetadata").read_text())["metadata"]
    assert zarr["t2/.zarray"]["shape"][0] == zarr["t/.zarray"]["shape"][0] == 6
    time = mod._inline(dst, zarr, "time").astype("datetime64[s]")
    assert [int(str(t)[8:10]) for t in time] == [1, 2, 3, 4, 5, 6]
    for var, per in (("t2", 1), ("t", 2)):
        rows = mod._load(dst, var, 6 * per).to_pylist()
        for i, r in enumerate(rows):
            day, lev = i // per + 1, LEVELS[i % per] if per == 2 else None
            m = next(m for m in mod._headers(r["path"]) if m[7] == r["offset"])
            assert m[2] == 19991000 + day and m[8] == r["size"]
            assert m[0] == zarr[f"{var}/.zattrs"]["paramId"]
            if lev:
                assert m[1] == lev


@pytest.mark.parametrize("case, message", [("none", "0 matching"), ("twice", "2 matching")])
def test_stops_without_writing(archive, tmp_path, case, message):
    src, fdb = archive
    new = Path(f"{fdb}:19991003") / "sfc.new.data"
    if case == "none":
        new.unlink()
    else:
        (new.parent / "sfc.newer.data").write_bytes(new.read_bytes())
    with pytest.raises(SystemExit, match=message):
        mod.patch(src, tmp_path / "dst.parq", "1999-10-03", "1999-10-05")
    assert not (tmp_path / "dst.parq").exists()
