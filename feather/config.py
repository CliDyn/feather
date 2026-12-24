# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""YAML configuration loading."""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

# Default palette for models without explicit colors
_DEFAULT_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]


@dataclass
class ModelConfig:
    """Per-model metadata.

    Attributes
    ----------
    name : str
        Display name for the model.
    institution : str
        Modelling centre (e.g. ``"ECMWF"``, ``"AWI"``).
    experiment : str
        Experiment identifier (e.g. ``"hist-1950"``).
    variant : str
        Variant label (e.g. ``"r1i1p1f1"``).
    grids : dict[str, str]
        Mapping of domain → grid type (``"healpix"``, ``"latlon"`` or
        ``"gaussian"``).
    color : str
        Hex color for plot lines/bars.
    """

    name: str
    institution: str = ""
    experiment: str = ""
    variant: str = ""
    grids: dict[str, str] = field(default_factory=dict)
    color: str = ""
    data_root: str = ""
    grid_label: str = ""
    variable_aliases: dict[str, str] = field(default_factory=dict)
    scale_factors: dict[str, float] = field(default_factory=dict)
    absolute_salinity: bool = False
    data_source_type: str = ""
    catalog_key: str = ""
    member: int = 1
    # Supplementary per-variable source used as a fallback when the primary
    # backend lacks a variable (e.g. a CMOR member whose tree omits radiation
    # fluxes, sourced instead from a kerchunk-parquet store).  Dict with keys
    # ``type`` (currently only ``"kerchunk_parquet"``), ``data_root`` (dir that
    # directly contains ``atmos/gr025/…``) and optional ``variant``.
    radiation_source: dict = field(default_factory=dict)
    # Regional / CMIP5 / CMIP6-tree fields
    gcm: str = ""            # driving GCM directory name (CORDEX) or GCM name
    rcm: str = ""            # regional model directory name (CORDEX)
    rcm_version: str = ""    # RCM version dir (e.g. v1/v0/r2); auto-detected if ""
    driving_gcm: str = ""    # short driving-GCM label (GWL lookup, Phase 2)
    experiments: list = field(default_factory=list)  # experiments to stitch
    grid_dir: str = ""       # CMOR grid label dir for CMIP6 tree (e.g. "gn"/"gr")
    ensemble: str = ""       # ensemble group label (e.g. CORDEX/CMIP5/CMIP6/EERIE)
    family: str = ""         # model family members belong to (e.g. IFS-FESOM2-SR
                             # for its r1/r2/r3); "" → name minus a trailing -rN


@dataclass
class FeatherConfig:
    """Feather configuration loaded from YAML."""

    model_catalogs: dict[str, str]
    models: list[str]
    obs_root: str
    obs_datasets: dict
    cmip6: dict
    dask: dict
    nereus: dict
    output_dir: str
    ocean_3d: dict = field(default_factory=dict)
    llm: dict = field(default_factory=dict)
    website: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)

    # New structured fields (Phase 2)
    project: dict = field(default_factory=dict)
    model_configs: dict[str, ModelConfig] = field(default_factory=dict)
    data_source: dict = field(default_factory=dict)

    # Benchmark ensembles (e.g. CMIP6, HighResMIP) — list of config dicts.
    benchmarks: list = field(default_factory=list)

    # Added Value diagnostic settings (region keep-set thresholds, AR6
    # reference datasets).  Consumed by feather.diag.added_value and its AR6
    # region companion; absent from most configs, hence the empty default.
    added_value: dict = field(default_factory=dict)

    # Daily-resolution CMIP6 envelope (read straight from the DRS NetCDF tree,
    # no zarr cache).  Consumed only by diagnostics that need daily fields
    # (e.g. heatwave_hotspots); kept separate from ``cmip6``/``benchmarks`` so
    # the monthly-zarr benchmark machinery is unaffected.
    cmip6_daily: dict = field(default_factory=dict)

    # ── Helper methods ─────────────────────────────────────────────────

    def get_benchmarks(self) -> list[dict]:
        """Return the ordered list of enabled benchmark config dicts.

        Sources, in priority order:

        1. A top-level ``benchmarks:`` list (new multi-benchmark format).
           Each entry is a dict (``name``/``label``/``zarr_dir``/
           ``experiment``/``models``/``color``); entries with
           ``enabled: false`` are dropped.
        2. Legacy fallback: a single ``cmip6:`` block with
           ``enabled: true`` is wrapped into one benchmark labelled
           ``"CMIP6 MMM"`` so existing configs keep working unchanged.

        Returns an empty list when no benchmark is configured/enabled.
        """
        if self.benchmarks:
            out = []
            for b in self.benchmarks:
                if not isinstance(b, dict):
                    continue
                if not b.get("enabled", True):
                    continue
                entry = dict(b)
                entry.setdefault("label", entry.get("name", "Benchmark") + " MMM"
                                 if entry.get("name") else "Benchmark MMM")
                out.append(entry)
            return out

        if self.cmip6.get("enabled", False):
            entry = dict(self.cmip6)
            entry.setdefault("label", "CMIP6 MMM")
            entry.setdefault("name", "CMIP6")
            return [entry]

        return []

    def get_grid_type(self, model: str, domain: str = "sfc") -> str:
        """Return grid type for a model/domain pair.

        Returns ``"healpix"``, ``"latlon"`` or ``"gaussian"`` (reduced
        Gaussian: one lon/lat pair per cell like HEALPix, but cells are not
        equal-area).  Falls back to ``"healpix"`` for legacy DestinE configs.
        """
        mc = self.model_configs.get(model)
        if mc and mc.grids:
            return mc.grids.get(domain, mc.grids.get("sfc", "healpix"))
        return "healpix"

    def get_model_color(self, model: str) -> str:
        """Return hex color for a model.

        Checks ``model_configs`` first, then assigns from a default
        palette based on position in ``models`` list.
        """
        mc = self.model_configs.get(model)
        if mc and mc.color:
            return mc.color
        # Fallback: index into default palette
        try:
            idx = self.models.index(model)
        except ValueError:
            idx = 0
        return _DEFAULT_PALETTE[idx % len(_DEFAULT_PALETTE)]

    def get_period(self) -> tuple[str, str]:
        """Return the default analysis period from project config.

        Falls back to ``("1990", "2014")`` for legacy configs.
        """
        period = self.project.get("period")
        if period and len(period) == 2:
            return (str(period[0]), str(period[1]))
        return ("1990", "2014")

    #: Canonical seasonal keys (match ``util.temporal.seasonal_climatology``).
    _VALID_SEASONS = ("DJF", "MAM", "JJA", "SON")

    def get_seasons(self) -> list[str]:
        """Ordered seasonal breakdown for the bias-map diagnostics.

        Returns ``"annual"`` first, followed by the requested meteorological
        seasons (subset/order of ``DJF, MAM, JJA, SON``).  Configured via
        ``project.seasons`` (case-insensitive, ``"annual"`` optional); defaults
        to ``["annual", "DJF", "JJA"]`` so existing configs are unchanged.
        Unknown entries are ignored with a warning.
        """
        raw = self.project.get("seasons")
        if not raw:
            return ["annual", "DJF", "JJA"]
        canon = {s.upper(): s for s in self._VALID_SEASONS}
        seasons: list[str] = []
        for entry in raw:
            key = str(entry).strip()
            if key.lower() == "annual":
                continue  # always emitted first, handled below
            up = key.upper()
            if up in canon and canon[up] not in seasons:
                seasons.append(canon[up])
            elif up not in canon:
                logger.warning(
                    "Ignoring unknown season %r in project.seasons "
                    "(valid: annual, %s)",
                    entry, ", ".join(self._VALID_SEASONS),
                )
        return ["annual", *seasons]

    def get_experiment(self) -> str:
        """Return the default experiment from project config.

        Falls back to ``"baseline_hist"`` for legacy DestinE configs.
        """
        return self.project.get("experiment", "baseline_hist")

    def get_experiments(self) -> list[str]:
        """Return the ordered list of experiments to stitch along time.

        When ``project.experiments`` is set (e.g.
        ``["baseline_hist", "projections_ssp3-7.0"]``), DestinE diagnostics
        concatenate those catalog entries along the time axis before
        slicing to the analysis period. Falls back to a single-element
        list containing :meth:`get_experiment` for legacy configs.
        """
        exps = self.project.get("experiments")
        if exps:
            return [str(e) for e in exps]
        return [self.get_experiment()]

    def get_timeseries_period(self) -> tuple[str, str]:
        """Return the period used by the timeseries diagnostic.

        Allows the time-series figures to extend beyond the main analysis
        period (e.g. to show each model's full projection continuation)
        via ``project.timeseries_period``. Falls back to
        :meth:`get_period`.
        """
        period = self.project.get("timeseries_period")
        if period and len(period) == 2:
            return (str(period[0]), str(period[1]))
        return self.get_period()

    def get_ensemble_mode(self) -> str:
        """How evaluated models are summarised in ensemble figures.

        ``"pooled"`` (default): one ensemble median/mean over all models.
        ``"per_family"``: one mean per model family (see
        :meth:`get_model_families`), for model sets whose members must not be
        pooled — e.g. EERIE, where ICON runs without a convection scheme.
        """
        mode = self.project.get("ensemble_mode", "pooled")
        if mode not in ("pooled", "per_family"):
            raise ValueError(
                f"project.ensemble_mode must be 'pooled' or 'per_family', got {mode!r}"
            )
        return mode

    def get_model_family(self, model: str) -> str:
        """Family of *model*: its ``family`` key, else its name minus ``-rN``."""
        mc = self.model_configs.get(model)
        if mc is not None and mc.family:
            return mc.family
        return re.sub(r"-r\d+$", "", model)

    def get_model_families(self, models: list[str] | None = None) -> dict[str, list[str]]:
        """Ordered ``{family: [members]}`` for *models* (default: all models).

        Families appear in the order of their first member in the config.
        """
        out: dict[str, list[str]] = {}
        for m in (self.models if models is None else models):
            out.setdefault(self.get_model_family(m), []).append(m)
        return out

    def get_comparison_type(self) -> str:
        """Return the comparison type for LLM prompt framing.

        One of ``"multi_model"`` (default), ``"resolution_sensitivity"``,
        ``"single_model"``, or ``"baseline_evaluation"``.
        """
        return self.project.get("comparison_type", "multi_model")

    def get_comparison_description(self) -> str:
        """Return optional free-text comparison description.

        Appended to LLM prompts for project-specific context.
        """
        return self.project.get("comparison_description", "")

    def use_conservative_fluxes(self) -> bool:
        """Whether flux/precipitation fields use area-conservative remapping.

        Point-interpolation schemes (nearest/linear) do not preserve an area
        integral, so coarsening precipitation or a radiative flux with them
        both biases the domain total and reports point values as box means.
        ``nereus.method`` still governs every non-flux variable.

        Requires a nereus build with ``method="conservative"``; falls back
        with a warning when unavailable.  Set ``nereus.conservative_fluxes:
        false`` to disable, or ``require`` to fail instead of falling back
        (see :meth:`require_conservative_fluxes`).
        """
        return self.nereus.get("conservative_fluxes", True) is not False

    def require_conservative_fluxes(self) -> bool:
        """Whether a missing conservative capability should be fatal.

        ``nereus.conservative_fluxes: require`` turns the silent fallback
        into an error at the first flux regrid.  Worth setting for
        production runs: the capability cannot be inferred from
        ``nereus.__version__`` (upstream did not bump it), so an environment
        rebuilt from a stale pin produces *different numbers* rather than an
        obvious failure, and the warning is easy to miss in a long log.
        """
        return str(self.nereus.get("conservative_fluxes", True)).lower() == "require"

    def get_conservative_max_points(self) -> int:
        """Source-grid size above which conservative remapping is skipped.

        Building conservative weights needs a spherical Voronoi tessellation
        and polygon overlaps, which is far costlier than a KD-tree and grows
        with source size.  Above this many source points the diagnostics fall
        back to ``nereus.method`` with a warning rather than stall (e.g.
        DestinE nside=1024 is 12.6M points).  Set
        ``nereus.conservative_max_points`` to raise or lower the guard.
        """
        return int(self.nereus.get("conservative_max_points", 2_000_000))

    def use_box_coarsening(self) -> bool:
        """Whether sources finer than the common grid are cell-averaged.

        ``nereus.coarsen: box`` averages all source points inside each target
        cell (:class:`feather.util.regrid.BoxInterpolator`) wherever the
        source has at least twice as many points as the target.  Default
        (``point``): the per-variable interpolation methods, unchanged.
        """
        mode = str(self.nereus.get("coarsen", "point")).lower()
        if mode not in ("point", "box"):
            raise ValueError(
                f"nereus.coarsen must be 'point' or 'box', not {mode!r}")
        return mode == "box"

    def get_precip_resolution(self, default: float) -> float:
        """Common-grid resolution (degrees) for the precipitation diagnostic.

        ``precipitation_mswep`` historically built its common grid at the
        MSWEP native 0.1°, which forces every model to be *refined* onto it.
        Evaluations whose models are coarser than the obs want a common grid
        at the model resolution instead (e.g. 0.25° for EERIE), while ~5 km
        DestinE runs are better served by the finer 0.1° grid.

        Returns ``nereus.precip_resolution`` when set, else *default* (the
        obs native resolution, preserving the original behaviour).
        """
        value = self.nereus.get("precip_resolution")
        return float(value) if value is not None else float(default)

    def get_data_source_type(self) -> str:
        """Return global data source type.

        One of ``"destine_catalog"``, ``"cmor"``, ``"netcdf_healpix"``,
        or ``"grib_healpix"``.
        """
        return self.data_source.get("type", "destine_catalog")

    def get_model_data_source_type(self, model: str) -> str:
        """Return data source type for a specific model.

        Uses per-model ``data_source_type`` if set, otherwise falls
        back to the global ``data_source.type``.
        """
        mc = self.model_configs.get(model)
        if mc and mc.data_source_type:
            return mc.data_source_type
        return self.get_data_source_type()

    def is_multi_source(self) -> bool:
        """True when models use different data source backends.

        This triggers the :class:`CompositeModelLoader` to route
        ``load_var()`` calls to the correct backend per model.
        """
        types = set()
        for model in self.models:
            types.add(self.get_model_data_source_type(model))
        return len(types) > 1

    # ── YAML loading ───────────────────────────────────────────────────

    @classmethod
    def from_yaml(cls, path: str) -> "FeatherConfig":
        """Load configuration from a YAML file.

        Supports two formats:

        **Legacy** (DestinE): ``models`` is a list of strings.
        Auto-populates ``model_configs`` with HEALPix grid defaults.

        **New** (structured): ``models`` is a dict mapping model names
        to metadata.  Builds ``ModelConfig`` instances and derives the
        ``models`` list from the dict keys.
        """
        with open(path) as f:
            raw = yaml.safe_load(f)

        obs_root = raw.get("obs_root", "")

        # Resolve {obs_root} placeholders in obs_datasets paths
        obs_datasets = raw.get("obs_datasets", {})
        for ds_cfg in obs_datasets.values():
            if "path" in ds_cfg and "{obs_root}" in ds_cfg["path"]:
                ds_cfg["path"] = ds_cfg["path"].replace("{obs_root}", obs_root)

        # Detect config format: list → legacy, dict → new structured
        raw_models = raw.get("models", [])
        project = raw.get("project", {})
        data_source = raw.get("data_source", {})

        if isinstance(raw_models, list):
            # Legacy format: models is a list of strings
            models = raw_models
            model_configs = _build_legacy_model_configs(models)
        else:
            # New structured format: models is a dict
            models = list(raw_models.keys())
            model_configs = _build_model_configs(raw_models)

        return cls(
            model_catalogs=raw.get("model_catalogs", {}),
            models=models,
            obs_root=obs_root,
            obs_datasets=obs_datasets,
            cmip6=raw.get("cmip6", {"enabled": False}),
            dask=raw.get("dask", {}),
            nereus=raw.get("nereus", {}),
            output_dir=raw.get("output_dir", "./output"),
            ocean_3d=raw.get("ocean_3d", {}),
            llm=raw.get("llm", {}),
            website=raw.get("website", {}),
            report=raw.get("report", {}),
            project=project,
            model_configs=model_configs,
            data_source=data_source,
            benchmarks=raw.get("benchmarks", []),
            added_value=raw.get("added_value", {}),
            cmip6_daily=raw.get("cmip6_daily", {}),
        )


def _build_legacy_model_configs(
    models: list[str],
) -> dict[str, ModelConfig]:
    """Build ModelConfig entries for legacy DestinE format.

    Assumes HEALPix grids for all domains.
    """
    from feather.plot.styles import MODEL_COLORS

    # NEMO-based models output absolute salinity (TEOS-10) — need SA→SP
    _NEMO_MODELS = {"ifs-nemo"}

    configs = {}
    for model in models:
        configs[model] = ModelConfig(
            name=model,
            grids={"sfc": "healpix", "o2d": "healpix",
                   "pl": "healpix", "o3d": "healpix"},
            color=MODEL_COLORS.get(model, ""),
            absolute_salinity=model in _NEMO_MODELS,
        )
    return configs


def _build_model_configs(
    raw_models: dict,
) -> dict[str, ModelConfig]:
    """Build ModelConfig entries from new structured YAML format."""
    configs = {}
    for name, cfg in raw_models.items():
        if cfg is None:
            cfg = {}
        grids = cfg.get("grids", {})
        configs[name] = ModelConfig(
            name=name,
            institution=cfg.get("institution", ""),
            experiment=cfg.get("experiment", ""),
            variant=cfg.get("variant", ""),
            grids=grids,
            color=cfg.get("color", ""),
            data_root=cfg.get("data_root", ""),
            grid_label=cfg.get("grid_label", ""),
            variable_aliases=cfg.get("variable_aliases", {}),
            scale_factors=cfg.get("scale_factors", {}),
            absolute_salinity=cfg.get("absolute_salinity", False),
            data_source_type=cfg.get("data_source_type", ""),
            catalog_key=cfg.get("catalog_key", ""),
            member=cfg.get("member", 1),
            radiation_source=cfg.get("radiation_source", {}),
            gcm=cfg.get("gcm", ""),
            rcm=cfg.get("rcm", ""),
            rcm_version=cfg.get("rcm_version", ""),
            driving_gcm=cfg.get("driving_gcm", ""),
            experiments=cfg.get("experiments", []),
            grid_dir=cfg.get("grid_dir", ""),
            ensemble=cfg.get("ensemble", ""),
            family=cfg.get("family", ""),
        )
    return configs
