# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Static site generator for feather climate diagnostics.

Scans ``{output_dir}/figures/`` and ``{output_dir}/analysis/``, renders
Jinja2 templates, and writes a self-contained static HTML site to
``{output_dir}/site/``.

Figures from further output directories (``extra_outputs``) can be merged
into the same site, and a disclaimer written in a small Markdown subset
(``disclaimer``) is shown in full on the overview page and as a banner on
every diagnostic page.
"""

import html
import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader
from markupsafe import Markup

from feather.config import FeatherConfig
from feather.website.paths import PathRedactor

logger = logging.getLogger(__name__)


def _humanize(name: str) -> str:
    """Convert 'global_biases' -> 'Global Biases'."""
    return name.replace("_", " ").title()


# Legacy DestinE model names that should be displayed in uppercase
_LEGACY_UPPERCASE_MODELS = {"ifs-fesom", "ifs-nemo", "icon"}


def _model_display_name(name: str, config: "FeatherConfig | None" = None) -> str:
    """Return display-friendly model name.

    If *config* provides a ``ModelConfig`` for *name*, uses its stored
    display name.  Otherwise falls back to uppercasing known legacy
    DestinE model names and keeping everything else as-is.
    """
    if config and config.model_configs:
        mc = config.model_configs.get(name)
        if mc:
            return mc.name
    # Legacy fallback
    if name.lower() in _LEGACY_UPPERCASE_MODELS:
        return name.upper()
    return name


def _format_stat(value):
    """Format a statistic for display: scientific notation for tiny values."""
    if not isinstance(value, (int, float)):
        return str(value)
    if value != 0 and abs(value) < 0.01:
        return f"{value:.2e}"
    return f"{value:.2f}"


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file, returning empty dict on failure."""
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        logger.debug("Could not load JSON: %s", path)
        return {}


def _inline_markdown(text: str) -> str:
    """Escape *text* and render ``**bold**``, ``*italic*`` and ``code``."""
    out = html.escape(text, quote=False)
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", out)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    return out


def render_disclaimer(text: str) -> tuple[str, Markup]:
    """Render a disclaimer written in a small Markdown subset.

    Supported: a ``# Title`` line (returned separately), ``## Heading``,
    paragraphs separated by blank lines (consecutive lines are joined),
    ``- item`` / ``* item`` bullet lists, and ``**bold**``, ``*italic*``,
    ```code``` inline.  Everything else is escaped, so the file cannot
    inject HTML.

    Returns
    -------
    (title, body_html)
        *title* is ``""`` when the text has no ``# `` line.
    """
    title = ""
    parts: list[str] = []
    para: list[str] = []
    items: list[str] = []

    def flush() -> None:
        if para:
            parts.append(f"<p>{_inline_markdown(' '.join(para))}</p>")
            para.clear()
        if items:
            lis = "".join(f"<li>{_inline_markdown(i)}</li>" for i in items)
            parts.append(f"<ul>{lis}</ul>")
            items.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
        elif line.startswith("## "):
            flush()
            parts.append(f"<h3>{_inline_markdown(line[3:].strip())}</h3>")
        elif line.startswith("# "):
            flush()
            if not title:
                title = line[2:].strip()
            else:
                parts.append(f"<h3>{_inline_markdown(line[2:].strip())}</h3>")
        elif line[:2] in ("- ", "* "):
            if para:
                flush()
            items.append(line[2:].strip())
        elif items and raw[:1].isspace():
            items[-1] += " " + line  # continuation of a bullet
        else:
            if items:
                flush()
            para.append(line)
    flush()
    return title, Markup("\n".join(parts))


class SiteGenerator:
    """Build a static HTML site from diagnostic output.

    Parameters
    ----------
    config : FeatherConfig
        Feather configuration (for output paths and website settings).
    no_llm : bool
        Leave out all LLM-generated text.
    extra_outputs : list of path, optional
        Further feather output directories whose ``figures/`` and
        ``analysis/`` are merged into the site.  When a diagnostic exists
        in several sources, the first one (``config.output_dir`` first)
        wins.  Defaults to ``config.website["extra_outputs"]``.
    disclaimer : path, optional
        Markdown file (see :func:`render_disclaimer`) shown on every page.
        Defaults to ``config.website["disclaimer_file"]``.
    site_dir : path, optional
        Where to write the site (it is deleted and rebuilt).  Defaults to
        ``config.website["site_dir"]``, else ``{output_dir}/site``.
    """

    def __init__(
        self,
        config: FeatherConfig,
        *,
        no_llm: bool = False,
        extra_outputs: list[str | Path] | None = None,
        disclaimer: str | Path | None = None,
        site_dir: str | Path | None = None,
    ) -> None:
        self.config = config
        self.no_llm = no_llm
        ws = config.website or {}
        self.figures_dir = Path(config.output_dir) / "figures"
        self.analysis_dir = Path(config.output_dir) / "analysis"
        self.site_dir = Path(
            site_dir or ws.get("site_dir") or Path(config.output_dir) / "site"
        )
        if extra_outputs is None:
            extra_outputs = ws.get("extra_outputs") or []
        self.sources: list[tuple[Path, Path]] = [
            (self.figures_dir, self.analysis_dir)
        ] + [
            (Path(d) / "figures", Path(d) / "analysis") for d in extra_outputs
        ]
        self.disclaimer_path = (
            Path(disclaimer) if disclaimer
            else Path(ws["disclaimer_file"]) if ws.get("disclaimer_file")
            else None
        )

        template_dir = Path(__file__).parent / "templates"
        self.env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            autoescape=True,
        )
        # Bind config to the display name filter so templates get
        # config-driven model names automatically.
        self.env.filters["model_display_name"] = (
            lambda name: _model_display_name(name, config)
        )
        self.env.filters["format_stat"] = _format_stat
        # Private HPC paths (provenance inputs etc.) shown in public form.
        self.paths = PathRedactor.from_website_config(ws)
        self.env.filters["public_path"] = self.paths.public_path

    # ── Registry lookup ───────────────────────────────────────────────

    def _get_registry_info(self) -> dict[str, dict[str, Any]]:
        """Get title and group for each registered diagnostic."""
        info: dict[str, dict[str, Any]] = {}
        try:
            from feather.diag.registry import list_diagnostics

            for entry in list_diagnostics():
                info[entry["name"]] = {
                    "title": entry["title"],
                    "group": entry["group"],
                }
        except Exception:
            logger.warning(
                "Could not load diagnostic registry; using fallback names"
            )
        return info

    # ── Data collection ───────────────────────────────────────────────

    def collect_diagnostics(self) -> list[dict[str, Any]]:
        """Scan figures + analysis directories and build diagnostic dicts.

        Returns
        -------
        list of dict
            One dict per diagnostic with keys: name, title, group,
            figures, synthesis, thumbnail, has_analysis, has_cmip6,
            cmip6_info.
        """
        registry = self._get_registry_info()
        diagnostics = []
        seen: dict[str, Path] = {}

        for figures_dir, analysis_dir in self.sources:
            diagnostics.extend(
                self._collect_source(
                    figures_dir, analysis_dir, registry, seen
                )
            )
        return diagnostics

    @staticmethod
    def _figure_sort_key(name: str) -> str:
        """Alphabetical, except that maps on the original grids
        (``{var}_{period}_native_*``) lead their variable and period."""
        return name.replace("_native_", "_0native_")

    def _collect_source(
        self,
        figures_dir: Path,
        analysis_dir: Path,
        registry: dict[str, dict[str, Any]],
        seen: dict[str, Path],
    ) -> list[dict[str, Any]]:
        """Collect the diagnostics of one output directory."""
        diagnostics: list[dict[str, Any]] = []
        if not figures_dir.is_dir():
            logger.warning("No figures directory: %s", figures_dir)
            return diagnostics

        for diag_dir in sorted(figures_dir.iterdir()):
            if not diag_dir.is_dir():
                continue

            name = diag_dir.name
            if name in seen:
                if any(diag_dir.glob("*.png")):
                    logger.warning(
                        "Diagnostic %r in %s already taken from %s; skipped",
                        name, figures_dir, seen[name],
                    )
                continue
            reg = registry.get(name, {})

            pngs = sorted(
                diag_dir.glob("*.png"),
                key=lambda p: self._figure_sort_key(p.name),
            )
            if not pngs:
                continue

            figures = []
            first_meta_group = None

            for png_path in pngs:
                stem = png_path.stem
                meta_path = diag_dir / f"{stem}.json"
                metadata = _load_json(meta_path) if meta_path.exists() else {}

                if first_meta_group is None and metadata.get("group"):
                    first_meta_group = metadata["group"]

                if self.no_llm:
                    analysis = {}
                else:
                    analysis_path = (
                        analysis_dir / name / f"{stem}_analysis.json"
                    )
                    analysis = (
                        _load_json(analysis_path)
                        if analysis_path.exists()
                        else {}
                    )

                figures.append(
                    {
                        "filename": png_path.name,
                        "stem": stem,
                        "title": metadata.get("title", _humanize(stem)),
                        "metadata": metadata,
                        "analysis": analysis,
                        "analysis_stale": _analysis_is_stale(analysis, metadata),
                    }
                )

            # Load synthesis
            if self.no_llm:
                synthesis = {}
            else:
                synth_path = analysis_dir / name / "synthesis.json"
                synthesis = (
                    _load_json(synth_path) if synth_path.exists() else {}
                )

            # Extract CMIP6 info from figure metadata
            cmip6_info: dict[str, Any] = {}
            for fig in figures:
                if fig["metadata"].get("cmip6_info"):
                    cmip6_info = fig["metadata"]["cmip6_info"]
                    break

            # Extract unique CMIP6 model names
            cmip6_model_names: list[str] = []
            if cmip6_info:
                models_used = cmip6_info.get("models_used", {})
                if isinstance(models_used, dict):
                    first_var = next(iter(models_used), None)
                    if first_var:
                        cmip6_model_names = sorted(
                            set(
                                m.split("/")[0]
                                for m in models_used.get(first_var, [])
                            )
                        )
                elif isinstance(models_used, list):
                    cmip6_model_names = sorted(
                        set(m.split("/")[0] for m in models_used)
                    )

            # Determine group: registry > first figure metadata > "other"
            group = reg.get("group") or first_meta_group or "other"

            seen[name] = figures_dir
            diagnostics.append(
                {
                    "name": name,
                    "figures_dir": diag_dir,
                    "title": reg.get("title", _humanize(name)),
                    "group": group,
                    "figures": figures,
                    "synthesis": synthesis,
                    "thumbnail": pngs[0].name,
                    "has_analysis": bool(synthesis),
                    "has_cmip6": bool(cmip6_info),
                    "cmip6_info": cmip6_info,
                    "cmip6_model_names": cmip6_model_names,
                }
            )

        return diagnostics

    def _group_diagnostics(
        self, diagnostics: list[dict[str, Any]]
    ) -> list[tuple[str, str, list[dict[str, Any]]]]:
        """Group diagnostics by group field.

        Returns
        -------
        list of (group_key, group_label, diag_list)
            Ordered by ``config.website["group_order"]``, with any
            remaining groups appended alphabetically.
        """
        group_order = self.config.website.get("group_order", [])
        group_labels = self.config.website.get("group_labels", {})

        # Bucket diagnostics by group
        buckets: dict[str, list[dict[str, Any]]] = {}
        for diag in diagnostics:
            g = diag["group"]
            buckets.setdefault(g, []).append(diag)

        result: list[tuple[str, str, list[dict[str, Any]]]] = []
        seen: set[str] = set()

        # Ordered groups first
        for g in group_order:
            if g in buckets:
                label = group_labels.get(g, _humanize(g))
                result.append((g, label, buckets[g]))
                seen.add(g)

        # Remaining groups alphabetically
        for g in sorted(buckets):
            if g not in seen:
                label = group_labels.get(g, _humanize(g))
                result.append((g, label, buckets[g]))

        return result

    # ── Site building ─────────────────────────────────────────────────

    def build(self) -> Path:
        """Generate the static site.

        Returns
        -------
        Path
            The site output directory.
        """
        logger.info("Collecting diagnostics for website...")
        diagnostics = self.collect_diagnostics()
        logger.info("Found %d diagnostics with figures", len(diagnostics))

        groups = self._group_diagnostics(diagnostics)

        # Prepare output directory
        site_dir = self.site_dir
        if site_dir.exists():
            if any(site_dir.iterdir()) and not (site_dir / "index.html").exists():
                raise FileExistsError(
                    f"Refusing to replace {site_dir}: it is not empty and "
                    "holds no index.html, so it does not look like a site"
                )
            shutil.rmtree(site_dir)
        site_dir.mkdir(parents=True, exist_ok=True)

        # Copy static assets
        static_src = Path(__file__).parent / "static"
        static_dst = site_dir / "static"
        if static_src.is_dir():
            shutil.copytree(static_src, static_dst)
        else:
            static_dst.mkdir(parents=True, exist_ok=True)

        # Copy figure PNGs into site
        figures_dst = site_dir / "figures"
        figures_dst.mkdir(parents=True, exist_ok=True)
        for diag in diagnostics:
            diag_fig_src = diag["figures_dir"]
            diag_fig_dst = figures_dst / diag["name"]
            diag_fig_dst.mkdir(parents=True, exist_ok=True)
            for fig in diag["figures"]:
                src = diag_fig_src / fig["filename"]
                dst = diag_fig_dst / fig["filename"]
                shutil.copy2(src, dst)

        # Website config
        ws = self.config.website
        site_title = ws.get(
            "title", "Feather — Climate Model Evaluation"
        )
        site_subtitle = ws.get(
            "subtitle",
            "Climate Model Evaluation",
        )

        # Period from config
        period = self.config.get_period()
        period_str = f"{period[0]}\u2013{period[1]}"

        # Display-friendly model names
        display_models = [
            _model_display_name(m, self.config) for m in self.config.models
        ]

        # Common template context
        base_ctx = {
            "diagnostics": diagnostics,
            "groups": groups,
            "models": display_models,
            "period": period_str,
            "site_title": site_title,
            "site_subtitle": site_subtitle,
            "no_llm": self.no_llm,
            "disclaimer_title": "",
            "disclaimer_html": "",
        }
        if self.disclaimer_path is not None:
            title, body = render_disclaimer(
                self.disclaimer_path.read_text(encoding="utf-8")
            )
            base_ctx["disclaimer_title"] = title or "Disclaimer"
            base_ctx["disclaimer_html"] = body

        # Render index.html
        index_tpl = self.env.get_template("index.html")
        index_html = self._public_page(index_tpl.render(**base_ctx), "index.html")
        (site_dir / "index.html").write_text(index_html, encoding="utf-8")
        logger.info("Generated index.html")

        # Render per-diagnostic pages
        diag_tpl = self.env.get_template("diagnostic.html")
        for diag in diagnostics:
            page = f"{diag['name']}.html"
            html = self._public_page(diag_tpl.render(diag=diag, **base_ctx), page)
            (site_dir / f"{diag['name']}.html").write_text(
                html, encoding="utf-8"
            )

        logger.info(
            "Site generated: %s (%d pages)", site_dir, len(diagnostics) + 1
        )
        return site_dir

    def _public_page(self, text: str, page: str) -> str:
        """Redact private paths left in the free text of a rendered page."""
        text, n = self.paths.redact_text(text, where=page)
        if n:
            logger.warning(
                "%s: %d private path(s) in free text (error messages, notes "
                "or analyses) shown in public form", page, n,
            )
        return text


def _analysis_is_stale(analysis: dict, metadata: dict) -> bool:
    """Whether *analysis* was written against different figure metadata.

    Analyses predating interpretation provenance carry no digest and are
    never flagged.
    """
    from feather.provenance import sidecar_digest

    recorded = ((analysis or {}).get("provenance") or {}).get("sidecar_sha256")
    return bool(recorded) and recorded != sidecar_digest(metadata or {})
