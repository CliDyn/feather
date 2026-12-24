# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""scripts/kerchunk_patch_grib_month.py on a tiny GRIB archive."""
import importlib.util
import json
from pathlib import Path

import pytest

eccodes = pytest.importorskip("eccodes")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "kerchunk_patch_grib_month",
    Path(__file__).parents[1] / "scripts" / "kerchunk_patch_grib_month.py")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

PARAMS = {"t2": 167, "msl": 151}


def _grib(path, param, month, value):
    h = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    eccodes.codes_set(h, "paramId", param)
    eccodes.codes_set(h, "dataDate", 19990001 + month * 100)
    n = eccodes.codes_get(h, "numberOfPoints")
    eccodes.codes_set_values(h, [value + i % 7 for i in range(n)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(eccodes.codes_get_message(h))
    eccodes.codes_release(h)
    return n


@pytest.fixture
def store(tmp_path):
    """Three months; month 2 re-archived: t2 file gone, msl never recorded."""
    fdb, src = tmp_path / "fdb:clmn:1999", tmp_path / "src.parq"
    meta = {}
    for var, param in PARAMS.items():
        rows = []
        for m in (1, 2, 3):
            f = fdb / f"{m}:high:fc:sfc.old.{var}.data"
            n = _grib(f, param, m, param + m)
            rows.append((str(f), 0, f.stat().st_size))
        Path(rows[1][0]).unlink()
        _grib(fdb / f"2:high:fc:sfc.new.{var}.data", param, 2, param + 2)
        if var == "msl":
            rows[1] = (None, 0, 0)
        (src / var).mkdir(parents=True)
        pq.write_table(pa.table({
            "path": [r[0] for r in rows], "offset": [r[1] for r in rows],
            "size": [r[2] for r in rows]}), src / var / "refs.0.parq")
        meta[f"{var}/.zarray"] = {"shape": [3, n], "chunks": [1, n]}
        meta[f"{var}/.zattrs"] = {"paramId": param}
    (src / ".zmetadata").write_text(json.dumps({"metadata": meta, "record_size": 10}))
    return src, fdb


def test_patches_deleted_and_absent_records(store, tmp_path):
    src, fdb = store
    mod.patch(src, tmp_path / "dst.parq", "1999-02", check=True)
    for var, param in PARAMS.items():
        old = pq.read_table(src / var / "refs.0.parq").to_pylist()
        new = pq.read_table(tmp_path / "dst.parq" / var / "refs.0.parq").to_pylist()
        assert new[0] == old[0] and new[2] == old[2]
        assert new[1]["path"] == str(fdb / f"2:high:fc:sfc.new.{var}.data")
        field = mod._field(new[1]["path"], new[1]["offset"], new[1]["size"])
        assert field[0] == pytest.approx(param + 2, abs=0.01)


@pytest.mark.parametrize("case, message", [
    ("none", "0 matching"), ("twice", "2 matching"), ("intact", "still exists")])
def test_stops_without_writing(store, tmp_path, case, message):
    src, fdb = store
    new = fdb / "2:high:fc:sfc.new.msl.data"
    if case == "none":
        new.unlink()
    elif case == "twice":
        (fdb / "2:high:fc:sfc.newer.msl.data").write_bytes(new.read_bytes())
    month = "1999-02"
    if case == "intact":
        (fdb / "2:high:fc:sfc.old.t2.data").write_bytes(b"x")
    with pytest.raises(SystemExit, match=message):
        mod.patch(src, tmp_path / "dst.parq", month, check=False)
    assert not (tmp_path / "dst.parq").exists()
