# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Private HPC paths are kept out of the generated website."""

import pytest

from feather.website.generator import SiteGenerator
from feather.website.paths import PathRedactor, PrivatePathError

from tests.test_website import _create_analysis, _create_figure, _make_config

CMOR = "/work/bm1344/DKRZ/CMOR/EERIE/HighResMIP/AWI/IFS-FESOM2-SR/hist-1950"
AQUA = "/work/bb1153/b382289/data_old/AQUA/datasets/ERA5/mon/x.nc"
ALIASES = {
    "/work/bm1344/DKRZ/CMOR/EERIE": "EERIE CMOR archive (DKRZ)",
    "/work/bm1344/DKRZ": "DKRZ",
}


class TestPublicPath:
    def test_alias_keeps_rest_of_path(self):
        r = PathRedactor(ALIASES)
        assert r.public_path(CMOR) == (
            "EERIE CMOR archive (DKRZ)/HighResMIP/AWI/IFS-FESOM2-SR/hist-1950"
        )

    def test_longest_alias_wins(self):
        r = PathRedactor(ALIASES)
        assert r.public_path("/work/bm1344/DKRZ/other/a.nc") == "DKRZ/other/a.nc"

    def test_alias_prefix_matches_whole_components(self):
        r = PathRedactor({"/work/bm1344/DKRZ": "DKRZ"})
        assert r.public_path("/work/bm1344/DKRZX/a.nc") == "…/a.nc"

    def test_unaliased_path_reduced_to_last_component(self):
        r = PathRedactor(ALIASES)
        assert r.public_path(AQUA) == "…/x.nc"
        assert r.public_path("/work/ab0995/a270088/zarr/") == "…/zarr"
        assert r.public_path("/home") == "…"

    @pytest.mark.parametrize("text", [
        "ERA5", "figures/work/a.png", "https://host/work/a.nc",
        "/workshop/a.nc", "/opt/feather/x.nc", "",
    ])
    def test_non_private_unchanged(self, text):
        assert PathRedactor(ALIASES).public_path(text) == text

    def test_none(self):
        assert PathRedactor().public_path(None) == ""

    def test_path_in_text_and_punctuation(self):
        r = PathRedactor()
        assert r.public_path(f"No such file: {AQUA}.") == "No such file: …/x.nc."

    def test_show_paths_disables(self):
        r = PathRedactor.from_website_config({"show_paths": True})
        assert r.public_path(AQUA) == AQUA
        assert r.redact_text(AQUA) == (AQUA, 0)

    def test_custom_roots(self):
        r = PathRedactor(roots=["gpfs"])
        assert r.public_path("/gpfs/u/me/a.nc") == "…/a.nc"
        assert r.public_path(AQUA) == AQUA


class TestRedactText:
    def test_label_is_escaped(self):
        r = PathRedactor({"/work/x": "<A&B>"})
        out, n = r.redact_text("<p>see /work/x/a.nc</p>")
        assert n == 1
        assert out == "<p>see &lt;A&amp;B&gt;/a.nc</p>"

    def test_strict_raises(self):
        r = PathRedactor(strict=True)
        with pytest.raises(PrivatePathError, match="page.html"):
            r.redact_text(f"<p>{AQUA}</p>", where="page.html")

    def test_strict_passes_clean_text(self):
        assert PathRedactor(strict=True).redact_text("<p>ok</p>") == ("<p>ok</p>", 0)


def _prov_meta(**extra):
    return {
        "title": "Bias", "group": "temperature",
        "provenance": {
            "run_id": "r1",
            "events": [
                {"step": "read", "name": "IFS-FESOM2-SR", "variable": "tas",
                 "n_files": 3, "root": CMOR},
                {"step": "read", "dataset": "ERA5", "first": AQUA,
                 "error": f"cannot open {AQUA}"},
            ],
            "truncated": True, "n_events": 99,
            "events_file": "/work/bm1344/AWI/EERIE/out/provenance/r1/x.json",
        },
        **extra,
    }


class TestSite:
    def _build(self, tmp_path, website_extra=None, analysis=None):
        cfg = _make_config(tmp_path)
        cfg.website.update(website_extra or {})
        out = tmp_path / "output"
        _create_figure(out / "figures", "global_biases", "tas_bias",
                       metadata=_prov_meta(computation_notes=f"from {CMOR}"))
        if analysis:
            _create_analysis(out / "analysis", "global_biases", "tas_bias",
                             analysis)
        site = SiteGenerator(cfg).build()
        return (site / "global_biases.html").read_text()

    def test_no_private_paths(self, tmp_path):
        page = self._build(
            tmp_path, {"path_aliases": ALIASES},
            analysis={"summary": f"Data read from {AQUA}"},
        )
        assert "/work/" not in page
        assert "EERIE CMOR archive (DKRZ)/HighResMIP/AWI" in page
        assert "…/x.nc" in page
        assert "…/x.json" in page

    def test_show_paths_keeps_them(self, tmp_path):
        page = self._build(tmp_path, {"show_paths": True})
        assert CMOR in page and AQUA in page

    def test_strict_paths_fails_on_free_text(self, tmp_path):
        # Inputs/events_file go through the filter; the computation note
        # holds a path in free text, which strict mode refuses.
        with pytest.raises(PrivatePathError):
            self._build(tmp_path, {"strict_paths": True})


class TestAliasFile:
    def test_mapping_and_file(self, tmp_path):
        from feather.website.paths import load_aliases

        f = tmp_path / "a.yaml"
        f.write_text('/work/x: "X"\n')
        assert load_aliases(str(f)) == {"/work/x": "X"}
        assert load_aliases({"/work/y": "Y"}) == {"/work/y": "Y"}
        assert load_aliases(None) == {}

    def test_not_a_mapping(self, tmp_path):
        from feather.website.paths import load_aliases

        f = tmp_path / "a.yaml"
        f.write_text("- /work/x\n")
        with pytest.raises(ValueError):
            load_aliases(str(f))

    def test_levante_file_from_any_cwd(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        r = PathRedactor.from_website_config(
            {"path_aliases": "configs/website_path_aliases_levante.yaml"}
        )
        assert r.public_path(CMOR).startswith("EERIE CMOR (DKRZ)/HighResMIP")
        # Personal directories are never aliased.
        assert r.public_path(AQUA) == "…/x.nc"
        assert all("/a27" not in p and "/b38" not in p for p, _ in r.aliases)

    @pytest.mark.parametrize("name", [
        "eerie_10_mems_cmip6", "eerie_10_mems_marine_heatwaves",
        "eerie_all_members_extremes", "eerie_10_mems_hotspots_change",
    ])
    def test_eerie_configs_use_it(self, name):
        from pathlib import Path

        from feather.config import FeatherConfig

        root = Path(__file__).resolve().parents[1]
        cfg = FeatherConfig.from_yaml(str(root / "configs" / f"{name}.yaml"))
        r = PathRedactor.from_website_config(cfg.website)
        assert r.public_path(CMOR).startswith("EERIE CMOR (DKRZ)")


class TestAliasFileLookup:
    def test_feather_root(self, tmp_path, monkeypatch):
        from feather.website.paths import load_aliases

        (tmp_path / "root" / "configs").mkdir(parents=True)
        (tmp_path / "root" / "configs" / "z_only_here.yaml").write_text(
            '/work/z: "Z"\n')
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("FEATHER_ROOT", str(tmp_path / "root"))
        assert load_aliases("configs/z_only_here.yaml") == {"/work/z": "Z"}

    def test_missing_file_is_an_error(self, tmp_path, monkeypatch):
        from feather.website.paths import load_aliases

        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError, match="path_aliases"):
            load_aliases("configs/nope.yaml")
