# Feather — Development Guide

## What is this project?

Feather is a lightweight climate model evaluation framework supporting multiple model sets. It compares climate models against observations (ERA5, CERES, EN4, etc.) and generates a web dashboard with LLM-analyzed diagnostic figures.

Currently supported model sets:
- **DestinE**: IFS-FESOM, IFS-NEMO, ICON (~5 km, HEALPix grids, intake catalogs)
- **EERIE Ensemble**: IFS-FESOM2-SR, IFS-NEMO-ER, ICON-ESM-ER, HadGEM3-GC5 (~10-20 km atm, ~5-10 km ocean, 0.25° lat/lon output, CMOR directory tree). HadGEM3-GC5 is coarser (~20 km atm, ~8 km ocean) and follows the CMIP6 protocol (simulations from 1850), unlike the HighResMIP hist-1950 runs of the other models — hence "Ensemble" rather than "HighResMIP".
- **Custom NetCDF/HEALPix**: Per-year NetCDF files on HEALPix grid (e.g. IFS-FESOM T319)
- **GRIB**: IFS-FESOM TCO399/TCO319 (~25-35 km, regular lat/lon, GRIB files)
- **TerraDT**: IFS-FESOM, IFS-NEMO, ICON (~5 km, HEALPix, per-model ensemble members)
- **Combined multi-source**: Mix models from different backends (e.g. DestinE catalog + GRIB) via CompositeModelLoader

The framework is grid-agnostic: diagnostics automatically dispatch between HEALPix and regular lat/lon grids based on per-model config.

## Development environment

- **Machine:** DKRZ Levante HPC (`levante.dkrz.de`)
- **Conda env:** `nereus` — activate with `conda activate nereus`
- **Python:** 3.11+
- **Git root:** `/home/a/a270088/PYTHON/feather/feather/`
- **Install:** `pip install -e .` (editable install from `pyproject.toml`)

**IMPORTANT — Login node resource limits:**
We develop on a Levante login node. Do NOT run heavy computations (loading full-resolution model data, dask clusters, end-to-end diagnostic runs on real data). These require significant memory and CPU. If a task needs real data processing (e.g., end-to-end tests, running diagnostics on nside=1024 data, generating actual figures from catalogs), ask the user to run it — they will execute it in a dedicated compute environment (SLURM job or Jupyter on a compute node) with sufficient resources. Keep login-node work to: writing code, running unit tests with synthetic data, small integration tests that only open metadata/small slices.

## Running tests

```bash
conda activate nereus

# Unit tests (no real data needed)
pytest tests/ -v -m "not integration"

# Integration tests (requires Levante data access)
pytest tests/ -v -m "integration"

# All tests
pytest tests/ -v
```

Current test count: ~2741 tests (2726 unit + 15 integration). The unit suite takes ~1.5 h on a login node; the slowest tests (`TestAddedValueRun`, `precip_obs_comparison::TestRun`) take 60-150 s each and up to ~15 GB RSS.

**Note:** Unit tests use small synthetic data (nside=8, 768 cells) and are safe to run on the login node. Integration tests (`-m integration`) access real data files but only open metadata/small slices — they are also safe on the login node. For any end-to-end test that runs full diagnostics on real data (nside=1024, 12.6M cells), ask the user to execute it in a compute environment.

## Project structure

```
feather/                     # Package root
├── cli.py                   # CLI entry point (feather command)
├── run.py                   # Pipeline orchestration (run_pipeline)
├── __main__.py              # python -m feather support
├── config.py                # FeatherConfig dataclass + YAML loading
├── provenance.py            # Run-scoped provenance capture (run record, events, sidecar block)
├── provenance_cli.py        # `feather provenance` — inspect a figure's provenance
├── verify.py                # `feather verify` — check outputs against recorded provenance
├── prov_export.py           # W3C PROV-JSON export of a figure's provenance
├── data/
│   ├── loader.py            # MultiCatalogLoader (DestinE intake catalogs)
│   ├── cmor_loader.py       # CMORLoader (CMOR directory tree, e.g. EERIE)
│   ├── netcdf_loader.py     # NetCDFLoader (per-year NetCDF on HEALPix grid)
│   ├── grib_loader.py       # GRIBLoader (GRIB files on regular lat/lon grid)
│   ├── composite_loader.py  # CompositeModelLoader (multi-source per-model routing)
│   ├── obs.py               # ObsLoader (observations from config) + load_ceres()
│   ├── cmip6.py             # CMIP6Loader (multi-model mean from zarr)
│   └── variables.py         # VarInfo dataclass + VARIABLE_REGISTRY (33 vars, CMOR canonical names)
├── util/
│   ├── spatial.py           # zonal_mean, global_mean, regional_mean, latlon_global_mean, compute_latlon_areas, spatial_ttest, spatial_variance_ratio
│   ├── temporal.py          # climatology, anomaly, seasonal/monthly grouping
│   ├── eof.py               # EOF computation via SVD (teleconnections)
│   ├── spectrum.py           # Power spectrum via Welch (teleconnections)
│   └── units.py             # Unit conversion functions
├── plot/
│   ├── maps.py              # plot_combined_bias_map (multi-panel), plot_bias_map (3-panel), plot_single_map
│   ├── lines.py             # plot_timeseries, plot_seasonal_cycle, plot_zonal_profile, plot_budget_bars, plot_gregory
│   └── styles.py            # MODEL_COLORS, OBS_COLOR, apply_style
├── diag/
│   ├── base.py              # DiagnosticBase ABC (compute → plot → run)
│   ├── figure_meta.py       # save_figure_with_metadata, build_metadata
│   ├── registry.py          # @register decorator, get/list diagnostics
│   ├── global_biases.py     # GlobalBiases: climatology bias maps
│   ├── timeseries.py        # TimeseriesDiag: global-mean time series
│   ├── seasonal_cycle.py    # SeasonalCycleDiag: monthly climatological cycle
│   ├── radiation_budget.py  # RadiationBudget: TOA/surface radiation vs CERES
│   ├── sea_ice.py           # SeaIceDiag: sea ice area/extent/volume/spatial
│   ├── ocean_sst.py         # OceanSST: SST evaluation vs ESA-CCI
│   ├── ocean_en4.py         # OceanEN4: 3D ocean T/S evaluation vs EN4
│   ├── global_trends.py     # GlobalTrends: per-grid-point linear trends
│   ├── climate_variability.py # ClimateVariability: STD of deseasonalised, detrended fields
│   ├── precipitation_mswep.py # PrecipitationMSWEP: precip eval vs MSWEP v2.8
│   ├── temperature_berkeley.py # TemperatureBerkeley: T2m eval vs Berkeley Earth
│   ├── teleconnections.py    # TeleconnectionDiag: variability modes (ENSO, NAO, etc.)
│   ├── obs_comparison.py     # ObsComparisonDiag: ERA5 vs Berkeley Earth trends and biases
│   ├── precip_obs_comparison.py # PrecipObsComparisonDiag: ERA5 vs MSWEP precip trends and biases
│   ├── marine_heatwaves.py  # MarineHeatwavesDiag: Hobday MHWs in daily SST
│   ├── marine_heatwaves_subsurface.py # shallow vs deep MHWs on thetao model levels
│   └── ssh_variability.py   # SSH mean + std (raw/anomaly/high-pass) vs AVISO
├── llm/
│   ├── schemas.py           # FigureAnalysis, DiagnosticSynthesis (Pydantic)
│   ├── prompts.py           # System + user prompts for Gemini analysis
│   └── analyzer.py          # FigureAnalyzer: discover, analyze, synthesize
├── website/
│   ├── generator.py         # SiteGenerator: collect, group, build static site
│   ├── templates/           # Jinja2 templates (base, index, diagnostic)
│   └── static/style.css     # Dark theme CSS with group badges
└── export/
    ├── report.py            # ReportGenerator (OpenAI, 3-stage)
    ├── schemas.py           # ReportStructure, WrittenSection, SelectedFigure
    ├── prompts.py           # OpenAI prompts (curation + writing)
    ├── openai_client.py     # Thin OpenAI wrapper with retry
    ├── latex_builder.py     # LaTeX escaping, template rendering, PDF
    └── templates/           # Jinja2 LaTeX template
```

## Key files

| File | Purpose |
|------|---------|
| `configs/default.yaml` | DestinE configuration (legacy list format) |
| `configs/eerie.yaml` | EERIE Ensemble configuration (structured dict format) |
| `configs/eerie_10_mems_cmip6.yaml` | EERIE 10-member set (= `eerie_all_members_cmip6_highresmip.yaml` + ICON-ESM-ER r2/r3 via `icon_kerchunk`) |
| `configs/eerie_psl.yaml` | EERIE Ensemble + psl for HadGEM3 (symlinked from HadGEM3-GC5E-HH/historical) |
| `configs/terradt.yaml` | TerraDT baseline evaluation (per-model members) |
| `configs/destine_added_value.yaml` | DestinE Added Value 1990–2025 (stitches `baseline_hist` + `projections_ssp3-7.0`; timeseries extend to 2049/2044) |
| `configs/ifs_fesom_combined.yaml` | IFS-FESOM multi-resolution (mixed data sources) |
| `configs/eerie_10_mems_precip_extremes.yaml` | EERIE 10-member ETCCDI daily precipitation extremes, 1981–2000 + SSP2-4.5 2031–2050, vs daily CMIP6 and daily ERA5/MSWEP (`precip_extremes`) |
| `configs/eerie_all_members_extremes.yaml` | EERIE 10-member `heatwave_hotspots` (tail-widening, PNAS Fig 2–4) vs ERA5 + daily CMIP6 envelope, `per_family`; output `output_eerie_10_mems_temp_extremes` |
| `configs/eerie_all_members_indices.yaml` | EERIE 10-member daily temperature extremes vs ERA5: tropical nights, heatwaves (+ `_change`), `temp_extremes_change`, and the 14 ETCCDI `temp_extremes_indices` vs daily CMIP6 |
| `configs/eerie_10_mems_marine_heatwaves.yaml` | EERIE 10 members (7 with daily SST) — `marine_heatwaves` (Hobday 2016 / de Toma et al. 2026) 1982–2014 vs OISST v2.1 + ERA5 daily SST and daily CMIP6 Oday/tos, `per_family`; `marine_heatwaves_subsurface` on FESOM r1 + ICON r1 daily thetao |
| `configs/eerie_10_mems_ssh.yaml` | EERIE 10 members — `ssh_variability` 1993–2014 vs AVISO: daily (8 members with daily `zos`) and monthly (10 members + CMIP6 `Omon/zos` on 1°), `per_family` |
| `configs/ifs_fesom_eerie_destine.yaml` | IFS-FESOM DestinE (1 run) vs EERIE (r1 0.25°, r2/r3 native Gaussian atmosphere), 1990–2014, CMIP6 + HighResMIP benchmarks, original-grid figures |
| `configs/obs_only.yaml` | Observation-only intercomparison (ERA5/Berkeley/MSWEP/CHIRPS/CRU; no models) |
| `Dockerfile`, `docker/` | Container image (Docker + Singularity); `docker/README.md` for usage |
| `.github/workflows/docker.yml` | Build, smoke-test, push image to GHCR (`:latest` from main, `:sha-<short>`) |
| `feather/cli.py` | CLI entry point — `feather` command (argparse) |
| `feather/run.py` | Pipeline orchestration — `run_pipeline()` |
| `feather/config.py` | FeatherConfig + ModelConfig dataclasses, dual-format YAML loading |
| `feather/data/variables.py` | Central variable registry (CMOR canonical names) |
| `feather/data/cmor_loader.py` | CMORLoader — load from CMOR directory tree (EERIE etc.) |
| `feather/data/netcdf_loader.py` | NetCDFLoader — load per-year NetCDF on HEALPix grid |
| `feather/data/grib_loader.py` | GRIBLoader — load GRIB files on regular lat/lon grid |
| `feather/data/icon_kerchunk_loader.py` | ICONKerchunkLoader — load ICON-ESM-ER r2/r3 from gr025 kerchunk stores |
| `feather/data/composite_loader.py` | CompositeModelLoader — multi-source per-model routing |
| `feather/diag/base.py` | Base class — grid-agnostic helpers (`_load_model_var`, `_model_global_mean`) |
| `feather/diag/registry.py` | `@register` decorator for diagnostic auto-discovery |
| `feather/data/cmip6.py` | CMIP6Loader — load zarr, compute multi-model mean |
| `feather/llm/analyzer.py` | FigureAnalyzer — Gemini-based, comparison-type aware |
| `feather/llm/schemas.py` | Pydantic models for structured LLM output |
| `feather/export/report.py` | ReportGenerator — LaTeX report via OpenAI (3-stage) |
| `feather/website/generator.py` | SiteGenerator — static HTML dashboard from figures + analysis |
| `tests/conftest.py` | Synthetic HEALPix/obs/CMIP6 fixtures, mock loaders, minimal_config |

## Configuration

`FeatherConfig` is loaded from YAML via `FeatherConfig.from_yaml("configs/eerie.yaml")`.

### Dual-format config loading

The `models` key determines the config format:
- **List** → legacy DestinE format: `models: [ifs-fesom, ifs-nemo, icon]`. Auto-populates `model_configs` with HEALPix grid defaults.
- **Dict** → structured format: `models: {ModelA: {institution: ..., grids: ...}}`. Builds `ModelConfig` instances.

### Structured config format (EERIE-style)

```yaml
project:
  name: "EERIE"
  description: "EERIE Ensemble evaluation"
  experiment: "hist-1950"
  period: ["1980", "2014"]
  resolution: "high-resolution (~10-20 km atm, ~5-10 km ocean)"  # used in LLM prompts
  comparison_type: "multi_model"      # multi_model | resolution_sensitivity | single_model | baseline_evaluation
  comparison_description: ""          # optional free-text for LLM prompt framing

data_source:
  type: "cmor"                        # "cmor" | "destine_catalog" | "netcdf_healpix" | "grib"
  root: "/path/to/CMOR/tree"

models:
  IFS-FESOM2-SR:
    institution: AWI
    experiment: hist-1950
    variant: r1i1p1f1
    grids:
      sfc: latlon                     # "healpix" or "latlon" per domain
      o2d: latlon
      o3d: latlon
    color: "#1f77b4"                  # hex color for plots
  IFS-NEMO-ER:
    institution: BSC
    # ...
```

### FeatherConfig helpers

| Method | Returns | Default |
|--------|---------|---------|
| `get_grid_type(model, domain)` | `"healpix"`, `"latlon"` or `"gaussian"` | `"healpix"` |
| `get_model_color(model)` | hex color string | palette cycle |
| `get_period()` | `(start, end)` tuple | `("1990", "2014")` |
| `get_experiment()` | experiment string | `"baseline_hist"` |
| `get_experiments()` | ordered list of experiments to stitch along time | `[get_experiment()]` |
| `get_timeseries_period()` | `(start, end)` for the timeseries diagnostic | `get_period()` |
| `get_data_source_type()` | `"cmor"`, `"netcdf_healpix"`, `"grib"`, or `"destine_catalog"` | `"destine_catalog"` |
| `get_model_data_source_type(model)` | per-model backend (falls back to global) | global type |
| `is_multi_source()` | `True` when models use different backends | `False` |
| `get_comparison_type()` | LLM prompt framing type | `"multi_model"` |
| `get_comparison_description()` | free-text comparison context | `""` |

### ModelConfig dataclass

```python
@dataclass
class ModelConfig:
    name: str           # Display name
    institution: str    # Modelling centre
    experiment: str     # e.g. "hist-1950"
    variant: str        # e.g. "r1i1p1f1"
    grids: dict         # domain → "healpix"|"latlon"
    color: str          # Hex color for plots
    data_root: str      # Per-model data path override (HadGEM3)
    grid_label: str     # CMOR grid label override (default "gr")
    variable_aliases: dict  # CMOR var name → on-disk name (e.g. thetao→thetao-con)
    scale_factors: dict     # var → multiplier (e.g. clt: 100 for fraction→%)
    absolute_salinity: bool # True if model outputs SA (TEOS-10) instead of SP (EOS-80)
    data_source_type: str   # Per-model backend override (e.g. "grib" for mixed-source)
    catalog_key: str        # Catalog entry name when different from model name
    member: int             # Ensemble member index (default 1)
```

### Other config fields
- `model_catalogs` — paths to intake catalog YAML files (DestinE only)
- `obs_root` — root path for observation data
- `obs_datasets` — nested dict mapping dataset → variables → filenames
- `cmip6` — CMIP6 comparison config (enabled by default)
- `output_dir` — where figures/analysis/site are written
- `llm` — LLM provider config (per-purpose: `figure_analysis` uses Gemini)
- `report` — report generation config (model, max_tokens, temperature, api_key_env, n_highlights)
- `website` — site title, subtitle, group ordering
- `nereus` — nereus interpolation settings: `projection`, `resolution`, `influence_radius`, `ocean_influence_radius`, `method` (interpolation method: `"nearest"`, `"idw"`, `"linear"`, `"cubic"` — used for CMIP6 regridding only)

The `{obs_root}` placeholder in obs dataset paths is resolved at load time.

### Variable naming: CMOR canonical

Variables use CMOR names as canonical IDs (e.g., `"tas"` not `"avg_2t"`). The `VARIABLE_REGISTRY` in `feather/data/variables.py` maps each variable:
- `name` — CMOR canonical name (registry key)
- `destine_variable` — DestinE name for backward compat (e.g., `"avg_2t"`)
- `cmip6_variable` / `cmip6_table` — CMIP6 lookup
- `obs_variable` — observation file key
- `cmor_obs_sign` — sign flip for CMOR vs ERA5 conventions (default 1.0, set to -1.0 for `hfss`/`hfls`)

`get_var()` accepts both CMOR and DestinE names via `_DESTINE_TO_CANONICAL` fallback.

## Data paths on Levante

### DestinE model data (intake catalogs)
- 2D: `/work/ab0995/a270088/DestinE/GENERATION2_joint/2D/catalog.yaml`
- 3D: `/work/ab0995/a270088/DestinE/GENERATION2_joint/3D/catalog.yaml`
- Format: zarr, HEALPix grid, dim `values` (1D), coords `latitude`/`longitude`/`time`
- Catalog key: `{experiment}_2_{model}_{member}_0001_clmn_{high|standard}_{domain}`
  - 2D domains (sfc, o2d) use `clmn_high` (nside=1024, 12.6M cells)
  - 3D domains (pl, o3d) use `clmn_standard` (nside=128, 196K cells)

### EERIE model data (CMOR directory tree)
- Root: `/work/bm1344/DKRZ/CMOR/EERIE/HighResMIP/`
- Path pattern: `{root}/{institution}/{model}/hist-1950/r1i1p1f1/{table}/{variable}/gr/v*/`
- Format: NetCDF, 0.25° regular lat/lon (721×1440), standard dims `(time, lat, lon)`
- Tables: Amon (atmosphere), Omon (ocean), SImon (sea ice)
- 3 models: IFS-FESOM2-SR (AWI), IFS-NEMO-ER (BSC), ICON-ESM-ER (MPI-M)
- Period: 1950–2014 (config uses 1980–2014)
- CMORLoader in `feather/data/cmor_loader.py` handles path construction and file discovery

### Custom NetCDF/HEALPix model data (NetCDFLoader)
- Data source type: `"netcdf_healpix"` in config
- Root: configurable per-project (e.g. `/work/ab0995/a270135/MN5/projt319/netcdf`)
- Path pattern: `{root}/{dir_name}/{dir_name}_{year}.nc` (per-year files)
- Grid: HEALPix 1D, dim named `gsize` (renamed to `values` on load)
- Coordinates: derived from `healpy.pix2ang(nside, ...)` and attached as `longitude`/`latitude`
- nside auto-detected from `gsize` dim size, or overridden via `data_source.nside` config
- Singleton dims (`height`, `depth`) squeezed automatically
- Variable mapping: `variable_aliases` in ModelConfig maps CMOR names → on-disk dir names
- Fallback: `destine_variable` from `VARIABLE_REGISTRY`, then canonical name
- Scale factors and caching work identically to CMORLoader
- IFS conventions: positive-downward fluxes (same as ERA5/DestinE, NOT CMOR)
- NetCDFLoader in `feather/data/netcdf_loader.py`
- Config: `configs/himansu_319.yaml` (IFS-FESOM T319 example)

### Observations
- Root (`obs_root`): `/work/bm1344/AWI/OBS/aqua/` — a copy (`scripts/copy_obs_to_bm1344.sh`, 2026-11) of what feather reads from b382289's unsupported pre-DVC AQUA tree (`/work/bb1153/b382289/data_old/AQUA/datasets/`) plus ESA-CCI SST from a270088. The old root `…/b382289/data/aqua-dvc/datasets/` was deleted ~2026-10-14; the versions it had and the copy lacks are listed in `{obs_root}/README.txt`.
- ERA5: `ERA5/mon/ERA5_*_mon_full_sfc_1940-2025.nc` (23 surface vars)
- CERES: `CERES/EBAF_v4.2/` (Ed4.2: TOA 2000-03→2023-01, surface 2000-03→2022-03; aqua-dvc had Ed4.2.1 to 2025-06)
- EN4: `EN4/1950-2022/{thetao,so}-1950_2022.nc` (thetao stored in K; aqua-dvc had v4.2.2 to 2024)
- PIOMAS/GIOMAS: `PSC/{PIOMAS,GIOMAS}/sivol_*_197901-202212_*.new.nc` — CMIP6 `sivol` (cell-mean thickness), renamed to `sithick` by `ObsLoader.load_psc()`
- MSWEP: `MSWEP/v2.8/zarr/mswep280.past-nrt.monthly.zarr`; Berkeley Earth 1°: `BERKELEY-EARTH/aqua-filled/`; ESA-CCI SST: `ESA-CCI-L4/v3.0.1/`
- Berkeley Earth HR 0.25° (outside `obs_root`): `/work/bm1344/AWI/OBS/berkeleyearth/Global_TAVG_Gridded_0p25deg.nc` is a **preliminary build** (created 12 Mar 2026); `…/berkeleyearth/zenodo_20428381/` holds the April 2026 release (doi:10.5281/zenodo.20428381), used by every config with `BERKELEY_EARTH_HR` (Land TMAX/TMIN stay in the parent directory: same data as the release). Over 1980–2014 land they agree inland (0.04 K RMS excl. Antarctica) but differ by ~1 K RMS within 3 cells of water (`scripts/compare_berkeley_releases.py`). Both have the same file name: the build dates are recorded in the provenance `read` events (`_berkeley.record_read`).
- OSI-SAF: `OSI-SAF/v3p0/monthly/ice_conc_{nh,sh}_ease2-250_cdr-icdr-v3p0_monthly_1979-2024.nc` — derived by `scripts/osisaf_derive_siconc_monthly.sh` from the ICDC daily files (`/pool/data/ICDC/ice_and_snow/osisaf_iceconc/DATA`; OSI-450-a CDR v3.0 to 2020, OSI-430-a ICDR v3.0 from 2021): plain mean of the daily `ice_conc` (%, EASE2 25 km, 2-D lat/lon), stamped the 15th 12:00. Months with < 10 daily fields are **omitted, not NaN** (1986-04/05/06, 1987-01, 1987-12; list in `skipped_months.txt`); 1979–mid-1987 is SMMR every-other-day (~15 fields/month). The aqua-dvc monthly files it replaces were not in the old tree.

### CMIP6
- Catalog: `/home/a/a270088/PYTHON/DestinE/cmip6/cmip6_zarr_catalog.yaml` (593 entries)
- Data: `/work/ab0995/a270088/DestinE/cmip6/zarr/`
- Variable mapping: `feather/data/variables.py` has `cmip6_variable` and `cmip6_table` fields

## How to add a new diagnostic

1. Create `feather/diag/my_diagnostic.py`
2. Subclass `DiagnosticBase` and implement `compute()` and `plot()`
3. Decorate with `@register`
4. Use grid-agnostic base class helpers (not hardcoded loader calls)

```python
from feather.diag.base import DiagnosticBase
from feather.diag.registry import register

@register
class MyDiagnostic(DiagnosticBase):
    name = "my_diagnostic"           # unique ID, used in filenames
    title = "My Diagnostic"          # human-readable
    domain = "sfc"                   # sfc, o2d, pl, o3d
    variables = ["tas"]              # CMOR canonical variable names
    group = "temperature"            # dashboard nav group

    def compute(self):
        for model in self.config.models:
            mdata = self._load_model_var(model, "tas")
            ts = self._model_global_mean(mdata.data, model)
            # ...
        obs = self._load_obs_var("tas")
        return {"model_ts": ..., "obs_ts": ...}

    def plot(self, results):
        fig, ax = plt.subplots()
        meta = self._build_metadata(
            title="My Plot",
            figure_id="my_diagnostic_fig1",
            models=self.config.models,
            description="...",
            plot_type="timeseries",
        )
        return [(fig, meta)]
```

5. Import the module somewhere so `@register` fires (e.g., in `feather/diag/__init__.py`)
6. `_build_metadata()` auto-fills units, domain, group, obs info from `VARIABLE_REGISTRY`

## How to add a new variable

Add an entry to `VARIABLE_REGISTRY` in `feather/data/variables.py` (CMOR name as key):

```python
"tas": VarInfo(
    name="tas",                      # CMOR canonical name
    long_name="2m Temperature",
    units="K",
    domain="sfc",
    cmap="RdBu_r",
    obs_dataset="ERA5",
    obs_variable="t2m",
    destine_variable="avg_2t",       # DestinE catalog name (empty if N/A)
    cmip6_variable="tas",
    cmip6_table="Amon",
    group="temperature",
),
```

## How to add a new model set

1. Create a config YAML using the structured format (see `configs/eerie.yaml` as template)
2. Set `data_source.type` to `"cmor"`, `"destine_catalog"`, `"netcdf_healpix"`, or `"grib"`
3. Define `models` as a dict with per-model `institution`, `experiment`, `variant`, `grids`, `color`
4. Set `project.name`, `project.period`, `project.experiment`
5. Optionally set `project.comparison_type` for LLM prompt framing
6. For mixed data sources: set per-model `data_source_type` to route via `CompositeModelLoader`
7. For `"netcdf_healpix"`: add `variable_aliases` mapping CMOR names → on-disk directory names (see `configs/himansu_319.yaml`)
8. Run: `feather --config configs/my_project.yaml --diagnostics timeseries --variables tas -v`

If your data format is not supported, create a new loader class (see `GRIBLoader`, `NetCDFLoader`, or `CMORLoader` as templates) and add a dispatch case in `feather/run.py:_create_model_loader()`.

## Important patterns and gotchas

### HEALPix data
- Model data is 1D on `values` dimension, not 2D lat/lon
- Use `nr.plot(data, lon, lat)` for map plotting — nereus handles NN interpolation to a regular grid
- Zonal means: use `feather.util.spatial.zonal_mean()` with `np.digitize` lat-band binning (no regridding)
- For synthetic test data, use nside=8 (768 cells) with ≥10° lat bins — 1° bins leave polar bins empty at low nside

### ERA5 variable naming and units
- File keys in config (e.g., `t2m`) differ from NetCDF internal names (e.g., `T2M`)
- `ObsLoader._find_variable()` handles this with case-insensitive fallback
- ERA5 radiation/flux variables are stored as **daily accumulations** (J/m²/day), not W/m². Divide by 86400 to get W/m².
- ERA5 precipitation (`TP`) is in m/day. Multiply by `1000/86400` to get kg/m²/s.
- ERA5 cloud cover (`TCC`) is 0-1 fraction; DestinE `avg_tcc` is 0-100%. Multiply by 100.
- Unit conversions are defined via `obs_unit_factor` in `VARIABLE_REGISTRY` (`feather/data/variables.py`)

### Sign conventions (ERA5 vs CMOR)
- ERA5 & DestinE (IFS): surface heat fluxes **positive downward** (into surface)
- CMOR/CMIP6/EERIE: surface heat fluxes **positive upward** (away from surface)
- `VarInfo.cmor_obs_sign` field: default 1.0, set to -1.0 for `hfss` and `hfls`
- `DiagnosticBase._load_obs_var()` applies sign flip when `data_source == "cmor"`
- Diagnostics use `_load_obs_var()` instead of direct `obs_loader.load_for_model_var()`

### Grid-agnostic base class helpers
- `_load_model_var(model, var)` → `ModelData` — dispatches to correct loader (intake vs CMOR)
- `_load_model_coords(model)` → `(lon, lat)` — coordinate arrays for any grid type
- `_model_global_mean(da, model)` → area-weighted mean (HEALPix: simple `.mean()`, latlon: cos-weighted)
- `_load_obs_var(var)` → obs DataArray with sign convention handling
- Error handling: `except (KeyError, FileNotFoundError)` for all model loads (CMOR raises FileNotFoundError, DestinE raises KeyError)

### Metadata sidecar pattern
- Every saved figure gets a companion `.json` with full metadata
- `build_metadata()` auto-fills from `VARIABLE_REGISTRY`
- `save_figure_with_metadata()` appends `generated_at` timestamp without mutating input dict
- The metadata JSON is the contract between diagnostics → LLM analyzer → dashboard

### CMIP6 data
- `CMIP6Loader` loads per-variable zarr files directly (no intake at load time) — avoids staggered-grid conflicts
- Two ensemble modes: `"one_per_model"` (first variant per model) or `"all_members"` (all variants)
- Config supports both `variants: [list]` (new) and `variant: str` (legacy) format
- `load_var()` returns `None` for missing data — diagnostics should handle gracefully
- Full-depth ocean stores (`thetao`; `so` has stores but no `cmip6_variable` yet): pass `surface=True` to select the shallowest level before anything is computed. `ocean_bias._benchmark_climatologies()` reads each member once and forms all seasons from that series (chunks span many levels, so every pass decompresses the water column)
- Calendar normalization (360_day, noleap, standard) → first-of-month pandas timestamps
- Sea ice (`siconc`): auto-normalized from percentage (0-100) to fraction (0-1) if needed
- All 7 diagnostics (timeseries, seasonal_cycle, global_biases, radiation_budget, sea_ice, ocean_sst, ocean_en4) integrated — CMIP6 MMM lines/bias maps added when `cmip6.enabled: true`
- `get_member_pairs()` public API for listing (model, variant) tuples

### GlobalBiases diagnostic
- Produces **combined multi-panel figures**: 1 obs panel + N bias panels per variable per period
- `plot_combined_bias_map()` in `plot/maps.py` handles layout with `max_cols` overflow to extra rows
- 18 validated DestinE↔ERA5 surface variables (temperature, pressure, wind, clouds, precipitation, radiation, heat fluxes)
- Gracefully skips models missing a variable (e.g., ICON lacks `avg_tcc`) with a warning
- `--cmip6-individual` CLI flag enables individual CMIP6 model bias panels **plus** MMM (both computed together)
- Without the flag, only CMIP6 MMM is shown (default behavior)
- `--variables` CLI flag intersects with diagnostic's supported list; warns about unsupported variables
- **CMIP6 interpolation method**: configurable via `nereus.method` (default `"nearest"`, recommended `"linear"` for smoother CMIP6 maps). Only applies to CMIP6 regridding; model/obs stay nearest neighbor.
- **Ensemble summary mode** (`project.ensemble_mode`): `pooled` (default) draws `{var}_{period}_ens_bias_combined` (ensemble median + mean over all models + benchmark MMMs). `per_family` instead draws `{var}_{period}_family_mean_bias_combined`: obs + one panel per model family (mean of its members, label carries the member count; single-member families shown as is) + benchmark MMMs, and exports `family_{name}_mean[_bias]` to NetCDF instead of `ens_mean`/`ens_median`. Families come from `ModelConfig.family`, else the model name minus a trailing `-rN` (`FeatherConfig.get_model_families()`). EERIE (`eerie_10_mems_cmip6.yaml`) uses `per_family` because ICON-ESM-ER runs without a parameterised convection scheme, so its members must not be pooled with the IFS/HadGEM runs. Shared pieces live in `feather/diag/_families.py` (`family_mean_fields`, `compute_family_stats`, `family_mean_series`, `plot_family_bias_figure`, `plot_family_lines`); `DiagnosticBase._per_family` / `_line_families()`. Every diagnostic that drew a pooled ensemble honours the mode:
  - **Bias maps** (`global_biases`, `precipitation_mswep`, `temperature_berkeley`, `ocean_sst`/`sst_hadisst`): `{var}_{period}_family_mean_bias_combined` replaces `_ens_bias_combined` (ocean_sst uses `sst_` as prefix); `--ensemble-only` then plots the family figure. `ocean_bias` NetCDFs carry `family_*` fields instead of `ens_*`.
  - **Time series** (`timeseries`, the `_ts_panel` envelope/anomaly figures of `temperature_berkeley`/`precipitation_mswep`, `ocean_sst`): no pooled mean/median; each multi-member family's mean is a thick line in its first member's colour, members drawn thinner. Computed at plot time from the member series, so `--replot-from-netcdf` works on old NetCDFs.
  - **Added Value**: summaries are `family_<name>` etypes (`{var}_{period}_family_<name>_av.nc`, label in the `summary_label` attr) built as the mean of the member *biases* read from the bias NetCDFs (equal to the family-mean bias, obs being shared), so the pooled `ens_*_bias` fields are not required. Obs-stats JSON gets `families.{name}` and no `eerie_mean`/`eerie_median`/`cmip6_mean`; the ensemble bar chart has one bar per family; the CMIP6-mean bar and the `--cmip6-individual` benchmark-member panels (both scored against the pooled mean) are dropped. Ocean AV likewise.
  - **AR6**: summary rows `family_<name>_mean` (from the NetCDF field, else the mean of member biases); the map figure id becomes `{var}_annual_ar6_av_family_min{N}`. Keep-sets still count individual members across all families.
  - `sea_ice` skips its pooled `{var}_ens_summary` (its `*_family_bias` figures already exist; note it groups by name regex, not `ModelConfig.family`); `climate_classification` groups by family (mean only, `"<family> Mean"`) instead of the `ensemble` label.
  - `heatwave_hotspots`: regions/discrepancy/boxwhisker/pdf/eerie_vs_cmip6 get per-family versions with a `_family` id suffix (`_fig_id()`, `_ENSEMBLE_FIG_IDS`): family-mean lines over thin members; discrepancy as 2 rows (obs − family member range, obs − family mean) × one column per family; member dots + family-mean bar (no box for 3 members), CMIP6 box kept; family-mean densities + per-family CDF differences; family mean − CMIP6 MMM per family. Families come from the members that loaded (`_families()` → `_line_families`). Trend map and CMIP6-only maps unchanged. `configs/eerie_all_members_extremes.yaml` (10 members) uses it. In both modes three multi-panel figures (`_trend_panel_figure`, ERA5 land + P87.5>0 mask in every panel): `heatwave_hotspots_trend_maps_members` (ERA5 + members + CMIP6 MMM), `_trend_maps_family` (ERA5 + family means + CMIP6 MMM), `_trend_diff_family` (ERA5 on its own scale + family means and CMIP6 MMM minus ERA5 on a shared scale; `_latlon_bias_stats` + pattern correlation).
  - `heatwave_hotspots` regions: the 10 paper boxes + 10 added (European Alps ≥1500 m, High Mountain Asia + Tarim 27–42N 70–95E, the same box ≥3000 m as "High Mountain Asia", Alaska–Yukon ≥1000 m, Kilimanjaro–Mt Kenya ≥2000 m, Philippines, Southern Africa, Congo Basin, La Plata Basin, Amazon). Optional per-region `min_elev` (m) keeps only land cells whose ERA5 `orog` (`obs_datasets.ERA5_OROG`, `scripts/era5_derive_orog.sh` → `…/era5_derived/CMOR/…/fx/orog/`) on the common grid reaches it — same cells for ERA5, models and CMIP6; thresholds are set on ERA5's smoothed 0.25° orography (Kilimanjaro ≈ 2100 m). No `ERA5_OROG` → those regions are skipped with a warning. Land mask and orography are sampled with `_nearest_periodic()` (wraps the 0/360 seam; the plain `xarray.interp` left the 359.875° column as ocean → white line down 0° E on every map).
  - Not converted (not run by the EERIE configs): `climate_shifts`.
  Tests: `tests/test_global_biases_families.py`, `tests/test_ensemble_families.py`, plus `TestFamilyBias`/`TestFamilyMode` in the precipitation_mswep, temperature_berkeley and ocean_sst test modules.
- CMIP6 source lons converted to -180..180 before interpolation to avoid NaN stripe at prime meridian (Delaunay triangulation gap)
- MMM computed as "regrid each model individually then average" — when `cmip6_individual=True`, MMM reuses already-regridded individual fields (`_mmm_from_individual()`) to avoid double interpolation
- **Statistical significance tests**: per-model paired t-test (area-weighted, Kish's effective sample size) tests whether mean spatial bias differs significantly from zero (`t_test_statistic`, `t_test_p_value` in JSON metadata). Variance ratio F-test (population variance, ddof=0, area-weighted) computes F = Var(model) / Var(obs) — F=1 means equal spatial variability, F>1 model more variable, F<1 model smoother (`variance_ratio`, `variance_ratio_p_value`). Both computed for evaluated models, CMIP6 MMM, and individual CMIP6 models. Utility functions: `spatial_ttest()` and `spatial_variance_ratio()` in `feather/util/spatial.py`. Website uses `_format_stat` Jinja2 filter for scientific notation on small p-values.

### Timeseries & SeasonalCycle diagnostics
- Both share the same 18-variable list as GlobalBiases (temperature, pressure, wind, clouds, precipitation, radiation, heat fluxes)
- Both support `cmip6_individual=True` for individual CMIP6 model lines + MMM
- 4-layer plotting: individual CMIP6 (background, semi-transparent) → MMM (dashed) → evaluated models (foreground) → Obs (top)
- Gracefully skip models missing a variable via `try/except (KeyError, FileNotFoundError)`
- Per-variable `try/except Exception` in `run()` — one missing variable doesn't kill the diagnostic
- Group is `"evaluation"` (spans multiple physical domains)
- CMIP6 individual series come from `_cmip6_global_mean_timeseries(return_individual=True)` on `DiagnosticBase`

### RadiationBudget diagnostic
- 4th diagnostic: computes derived radiation quantities and produces budget bars (two-panel: full budget + TOA Net zoom), Gregory plot, imbalance time series, and bias maps
- Uses CERES EBAF as primary obs (not ERA5) — satellite gold standard for radiation, loaded via `ObsLoader.load_ceres()`
- CERES files contain many variables per file — bypasses `VARIABLE_REGISTRY`, uses `config.obs_datasets["CERES_EBAF"]` with `toa`/`surface` file keys
- Sign conventions: DestinE uses positive-downward (net into system); CERES OLR (`toa_lw_all_mon`) is positive upward — corrected via `ceres_sign=-1.0` in `_BUDGET_COMPONENTS`
- CMIP6 net TOA is derived: `rsdt - rsut - rlut` (3 vars combined, no single CMIP6 variable)
- Gregory plot uses two obs datasets: CERES for TOA radiation + ERA5 for T2m
- Per-figure-group incremental saving (not per-variable like other diagnostics)
- Imbalance time series: monthly as semi-transparent background, annual means as thick foreground; x-axis set to model range, each series starts from its own data start
- Error handling: catches `AttributeError` alongside `KeyError`/`FileNotFoundError` for obs loaders lacking `load_ceres()`
- `cmip6_individual` support: individual CMIP6 scatter on Gregory plot (gray dots) + MMM regression (dashed)
- 50 dedicated tests in `tests/test_radiation_budget.py`

### SeaIceDiag diagnostic
- 5th diagnostic: sea ice area, extent, volume evaluation against OSI-SAF and PIOMAS/GIOMAS
- 13 figures across 4 groups: time series (A), seasonal cycles (B), March/September trends (C), spatial maps (D)
- Uses nereus ice functions directly: `nr.ice_area_nh/sh()`, `nr.ice_extent_nh/sh()`, `nr.ice_volume_nh/sh()`
- Spatial maps use `nr.plot(ax=ax, projection="np"/"sp")` for polar stereographic
- Obs: OSI-SAF (EASE2 grid, concentration), PIOMAS/GIOMAS (curvilinear, thickness/volume)
- CMIP6 integration: custom `_compute_cmip6_timeseries()` loads `siconc`/`sithick` from SImon table, computes hemisphere-specific metrics (not global-mean like base class helper)
- CMIP6 data sanitization: fill values (1e20, 9.97e36) in siconc/sithick/areacello must be ZEROED not clipped — clipping converts land fill values to fake 100% ice. Uses `np.where(vals > threshold, 0.0, vals)` pattern.
- Auto-detects siconc still in percentage (0-100) and re-normalizes to fraction (0-1)
- `_CMIP6_SEA_ICE_EXCLUDE` blocklist: models with known unrealistic sea ice (currently FGOALS-g3) are skipped with WARNING-level log
- Post-computation validation: models with any metric > 1e14 are excluded from MMM
- Per-model diagnostic logging: prints mean/max of each metric in plot units for outlier detection
- CMIP6 only on Groups A-C (time series/seasonal/trends); Group D (spatial maps) excluded — CMIP6 ~100km resolution too coarse for polar stereo alongside 5km DestinE
- `cmip6_individual` support: individual CMIP6 model lines + MMM with 4-layer plotting convention
- 106 dedicated tests in `tests/test_sea_ice.py`

### OceanSST diagnostic
- 6th diagnostic: SST evaluation against ESA-CCI L4 v3.0.1 satellite observations
- 6 figures in 4 groups (A: 3 bias maps, B: timeseries, C: seasonal cycle, D: zonal mean)
- K→°C conversion: CMOR model `tos` is already in °C (skip conversion), DestinE `tos` is in K (convert). ESA-CCI obs always in K (always convert).
- Obs global mean uses cos(lat) weights (avoids 25.9M-cell mesh for 0.05° grid)
- `ocean_influence_radius` (20km default) avoids coast contamination for ESA-CCI's 0.05° grid
- `land=True` passed to `plot_combined_bias_map()` for ocean-only display
- 104 dedicated tests in `tests/test_ocean_sst.py`

### OceanEN4 diagnostic
- 7th diagnostic: 3D ocean T/S evaluation against EN4 v4.2.2 (temperature + salinity)
- 12 figures in 8 groups: A-B surface bias maps (3+3), C-F Hovmoller diagrams (1 combined each), G-H depth-layer time series (1 each)
- Hovmoller figures are combined: EN4 + all models as subpanels with shared symmetric colorbar
- Two anomaly types: anom1 (each minus own first timestep) and anomref (all minus EN4 first timestep)
- Uses `nr.hovmoller()` with integer time indices (datetime64 buffer workaround), `nr.mesh_from_arrays()` for EN4 areas, `nr.volume_mean()` for depth-layer averaging
- Depth levels: auto-detected from `lev`/`depth`/`deptht` coordinate when not in config. Config levels take priority (needed for DestinE integer-indexed depth dim). NEMO-based models (HadGEM3) use `deptht` as depth dimension name instead of `lev`.
- `nr.hovmoller()` and `nr.volume_mean()` are dask-friendly — pass DataArrays directly, never `.values`
- For latlon 4D data: `.stack(space=(lat_dim, lon_dim))` before `nr.volume_mean()` (needs 3D input)
- K→°C conversion: `_get_convert(var)` for model (skips for CMOR), `_get_convert(var, for_obs=True)` for EN4 (always converts). EN4 thetao on Levante is stored in Kelvin, CMOR model thetao is in °C.
- **SA→SP salinity conversion**: NEMO-based models (IFS-NEMO-ER, HadGEM3-GC5) output absolute salinity (TEOS-10, g/kg) instead of practical salinity (EOS-80, PSU). `_apply_sa_to_sp()` converts using `gsw.SP_from_SA(SA, p, lon, lat)` for models with `absolute_salinity: true` in config. Uses `xr.apply_ufunc` with `dask='parallelized'` — stays lazy.
- EN4 observations use practical salinity — no conversion needed for obs
- EN4 influence radius: 200km default (`en4_influence_radius`) for 1° grid; model uses standard 80km
- 118 dedicated tests in `tests/test_ocean_en4.py`

### PrecipitationMSWEP diagnostic
- 11th diagnostic: dedicated precipitation evaluation against MSWEP v2.8
- 8 figures in 6 groups: A (3 absolute bias maps), B (1 relative bias %), C (1 timeseries), D (1 seasonal cycle), E (1 zonal mean), F (1 intensity PDF)
- MSWEP v2.8: merged gauge+satellite+reanalysis precipitation (0.1°, zarr, mm/month)
- `ObsLoader.load_mswep()`: converts mm/month → kg/m²/s (time-varying days_in_month), shifts lons from -180..180 → 0..360
- Relative bias: masked where obs < 0.1 mm/day threshold to avoid division artifacts in deserts
- Intensity PDF: area-weighted histogram with log-scale bins, shows drizzle bias and heavy precip representation
- Zonal mean: shows ITCZ position, subtropical dry zones, extratropical storm tracks
- Enhanced statistics: pattern correlation, STD ratio, RMSE, tropical (30S-30N) and extratropical mean bias
- CMIP6 support: MMM + individual model biases via `_regrid_to_target()`, `_mmm_from_individual()`
- Per-group incremental saving (groups A-F independently saveable)
- 102 dedicated tests in `tests/test_precipitation_mswep.py`

### TemperatureBerkeley diagnostic
- 12th diagnostic: 2m temperature evaluation against Berkeley Earth Land+Ocean (independent station-based dataset)
- 10 figures in 6 groups: A (3 bias maps: annual/DJF/JJA), B (1 timeseries), C (1 seasonal cycle), D (1 zonal mean), E (3 warming trend maps: global + Arctic/Antarctic polar stereo), F (1 Taylor diagram)
- Berkeley Earth data: 1° lat/lon, degC, dims `latitude`/`longitude`, lons -180..180, var name `2t`
- Path: `/work/bm1344/AWI/OBS/aqua/BERKELEY-EARTH/aqua-filled/Berkeley-Earth_aqua-filled_1x1_1979-2024.nc`
- `_load_berkeley_earth()`: renames dims (latitude→lat, longitude→lon), shifts lons (-180..180 → 0..360), converts degC→K (+273.15)
- All spatial bias/trend computations done on common nereus 0.25° grid (both model and obs regridded)
- Trend maps: `linear_trend()` × 10 for K/decade, symmetric colorbar (centered on zero)
- Polar trend maps: cartopy `NorthPolarStereo()`/`SouthPolarStereo()`, `nr.plot(projection="np"/"sp")`
- Taylor diagram: `plot_taylor_diagram()` in `plot/lines.py`, polar axes with `theta=arccos(corr)`, `r=std_ratio`, CRMS contour circles
- Statistics: area-weighted pattern correlation, normalised STD ratio, RMSE, regional mean bias
- CMIP6 trends: regrid each model individually to common grid, then average (never `xr.align()` on native grids)
- **Land-only by default**: Berkeley Earth Land+Ocean reports **SST over the ocean**, not 2 m air temperature, so a global cell-by-cell comparison against model `tas` is not like-for-like (worst over sea ice and western boundary currents). `feather/diag/_berkeley.py` masks the obs with the file's own `land_mask` (land fraction >= `project.berkeley_land_threshold`, default 0.5) and masks the model side with the model's own `sftlf` (>50 %) where published, falling back to the Berkeley `land_mask` sampled onto the model grid. ERA5 overlay, benchmark (CMIP6/HighResMIP) series and benchmark trend maps are masked to the same domain — the benchmark series via the new `field_hook` argument on `DiagnosticBase._benchmark_timeseries` / `_cmip6_global_mean_timeseries`. Disable with `project.berkeley_land_only: false`. Only applies when `BERKELEY_EARTH_HR` is configured (the legacy 1 deg file carries no land mask). Obs labels gain "(land)".
- 81 dedicated tests in `tests/test_temperature_berkeley.py`
- 34 dedicated tests in `tests/test_berkeley_land_only.py` (shared loader, masking helpers, both diagnostics)

### TeleconnectionDiag diagnostic
- 13th diagnostic: large-scale climate variability modes (ENSO, NAO, SAM, AO, IOD, PDO, QBO)
- 7 modes × 4 figure types = up to 28 figures: index time series, spatial pattern map, power spectrum, seasonal variance profile
- Mode registry: `ModeDefinition` dataclass with method (box_mean, box_diff, eof, zonal_mean), region, sign convention
- ENSO: Nino 3.4 box mean (190-240E, 5S-5N) of deseasonalised SST anomalies
- NAO/SAM/AO: EOF1 of regional SLP anomalies (NAO: N. Atlantic, SAM: SH, AO: NH)
- IOD: western IO box mean minus eastern IO box mean (SST)
- PDO: EOF1 of N. Pacific SST with global-mean SST removed
- QBO: equatorial zonal-mean zonal wind at 50 hPa (gracefully skips if no pressure levels)
- Spatial patterns: EOF loading (EOF modes) or regression map (box-index modes) — shows teleconnection footprint
- Power spectrum: `feather/util/spectrum.py` wraps `scipy.signal.welch()`, returns periods in years
- EOF utility: `feather/util/eof.py` uses `np.linalg.svd` with cos-lat weighting, sign convention fixing
- No regridding for index computation (box means on native grid, EOF on native regional subset)
- CMIP6: per-model indices → aligned + averaged for MMM; `cmip6_individual` for individual model overlay
- 4-layer z-order for time series: CMIP6 individual → models → obs (no MMM for variability modes — averaging smears signal)
- `_field_global_mean()` uses cos-lat weighting directly (grid-config-independent), used for PDO global SST removal
- **Curvilinear CMIP6 ocean grids** (ORCA, tripolar): `_find_latlon()` detects `nav_lat`/`nav_lon` etc.; `_get_latlon_arrays()` wraps `nereus.extract_coordinates()` with validation (falls back to named coords when nereus returns integer dim indices). Box means use `nr.subset_by_bbox()` on flattened coord arrays. EOF on curvilinear grids uses `_compute_eof_flat()` (returns PC index only, no spatial pattern). Regression patterns work on any grid shape.
- **Pattern display**: all patterns (obs, model, CMIP6) regridded to common 1° grid via `_regrid_patterns_to_common()`. Rectilinear uses `xr.DataArray.interp()`, curvilinear uses `nr.regrid()` with explicit lon/lat arrays. All panels rendered with `method="linear"` in `nr.plot()` for smooth display.
- **Dateline seam** (white stripe along 180° in AO/PDO/... pattern maps): the common 1° grid runs −180..180 but sources stop short of one edge (0.25° → −179.75..180, HadISST → ±179.5) and `xarray.interp` gives NaN outside the source range even with `nearest`; `_interp_lon_periodic()` copies the columns within 2° of the seam to the other side first (narrow, so regional boxes are not extrapolated). Separately, nereus folds plot longitudes into [−180, 180), so `_plot_pattern` moves the +180 column to 179.999 — otherwise it lands on −180 and the display cells east of 179° fall outside the linear triangulation.
- 92 dedicated tests across `tests/test_eof.py` (13), `tests/test_spectrum.py` (9), `tests/test_teleconnections.py` (70)

### ObsComparisonDiag diagnostic
- 15th diagnostic: ERA5 vs Berkeley Earth comparison for global trends and climatological biases
- Obs-only: no model data loaded — purely observational dataset intercomparison
- Compares two periods: **1980–2014** (model-comparable) and **1980–2024** (full record)
- Variable: `tas` (2m temperature)
- 10 figures across 4 groups:
  - **A** (×3 annual/DJF/JJA): 4-panel trend maps — ERA5 1980–2014, ERA5 1980–2024, BE 1980–2014, BE 1980–2024
  - **B** (×3): 4-panel trend differences — ERA5 period diff, BE period diff, ERA5−BE for each period
  - **C** (×1): global mean annual time series for both datasets (1980–2024)
  - **D** (×3): 5-panel maps — ERA5 ref, Berkeley Earth ref, ERA5 period diff, ERA5−BE (short), ERA5−BE (long)
- Trend: `linear_trend(annual_mean(da)) * 10` for annual; `seasonal_annual_mean` for DJF/JJA
- Common grid: ERA5 0.25°, bilinear via `xr.DataArray.interp` with lon wraparound padding (avoids white line at 0°/360° seam in Robinson maps)
- All display units: **°C** (subtract 273.15 at plot time; stored as K internally); trends are °C/decade
- Berkeley Earth loading: same as `TemperatureBerkeley._load_berkeley_earth()` — renames dims, shifts lons to 0..360, converts degC→K
- Requires `BERKELEY_EARTH` in `obs_datasets` config (path same as used by `temperature_berkeley`)
- Climatological bias range fixed at **±3°C** for difference panels
- 70 dedicated tests in `tests/test_obs_comparison.py`

### PrecipObsComparisonDiag diagnostic
- 16th diagnostic: ERA5 vs MSWEP v2.8 precipitation comparison for trends and biases
- Obs-only: no model data loaded — purely observational dataset intercomparison
- Compares two periods: **1980–2014** (model-comparable) and **1980–2023** (MSWEP near-real-time coverage)
- Variable: `pr` (total precipitation)
- 13 figures across 5 groups:
  - **A** (×3 annual/DJF/JJA): 4-panel trend maps — ERA5 1980–2014, ERA5 1980–2023, MSWEP 1980–2014, MSWEP 1980–2023
  - **B** (×3): 4-panel trend differences — ERA5 period diff, MSWEP period diff, ERA5−MSWEP (short), ERA5−MSWEP (long)
  - **C** (×1): global mean annual time series for both datasets (mm/day)
  - **D** (×3): 5-panel maps — ERA5 ref, MSWEP ref, ERA5 period diff, ERA5−MSWEP (short), ERA5−MSWEP (long)
  - **E** (×3): relative bias (ERA5 − MSWEP) / MSWEP × 100 %, masked where MSWEP < 0.1 mm/day
- Common grid: **ERA5 native 0.25°** — MSWEP (0.1°) regridded to ERA5 coordinates
- MSWEP loaded via `obs_loader.load_mswep(period)` → kg/m²/s; ERA5 via `_load_obs_var("pr")` → kg/m²/s
- All display units: **mm/day** (× 86400 at plot time; kg/m²/s internally); trends are mm/day/decade
- Colormaps: `cmo.tarn` for absolute precipitation and trends; `BrBG` for biases and differences
- Lon wraparound padding in `_interp_to_era5()` avoids white line at 0°/360° seam
- Requires `MSWEP` in `obs_datasets` config (already present in `eerie.yaml`)
- 73 dedicated tests in `tests/test_precip_obs_comparison.py`
- **Extra secondary datasets (CHIRPS, CRU)**: when configured, `_run_extra_secondaries()` layers additional ERA5-vs-CHIRPS and ERA5-vs-CRU figure sets (figure ids `pr_chirps_*`, `pr_cru_*`) via the shared engine on a **0.5° land-masked** grid over **1981–2014 / 1981–2023**. Skipped silently if the dataset key is absent from `obs_datasets`, so existing MSWEP-only configs/tests are unaffected. CHIRPS comparisons clipped to 60°N–60°S. Primary ERA5/MSWEP clim+diff also exported to NetCDF.

### Observational-comparison engine (`_obs_compare_common.py`)
- Shared pairwise obs-vs-obs comparison engine used by `obs_comparison` (CRU `tmp` secondary), `precip_obs_comparison` (CHIRPS + CRU `pre` secondaries), `cloud_obs_comparison`, and `temp_extremes_obs_comparison`
- `CompareSpec` declares display units/factor/offset, colormaps, `land_only`, `relative_bias`, `extent`; `PairwiseObsComparison` does compute → figures → `export_netcdf`
- Common grid **0.5° land-masked** (`common_grid_05()`); reference (often global ERA5/Berkeley) masked to the land-only secondary's valid cells when `land_only=True`
- `compute_trend()`: annual uses `annual_mean`→`dim="time"`; seasonal uses `seasonal_annual_mean`→`dim="year"` (mismatching these raises `KeyError: 'year'`)
- `area_weighted_annual_series()`: cos-lat weighted, NaN-aware (land-only safe); re-indexes year-end time → integer `year`
- NetCDF written to `{output_dir}/netcdf/{diag}/{var}_{token}_{period}_clim_diff.nc` in canonical units

### CloudObsComparisonDiag + TempExtremesObsComparisonDiag
- `cloud_obs_comparison` (group `clouds`): ERA5 `tcc`→`clt` (%) vs CRU `cld`; trend/trend-diff/clim figures + land-mean timeseries
- `temp_extremes_obs_comparison` (group `temperature`): Berkeley Earth **Land** TMAX/TMIN vs CRU `tmx`/`tmn` for `tasmax`/`tasmin` (registry entries added); reference = Berkeley, both land-only 0.25°
- Berkeley Land TMAX/TMIN share the Global TAVG HR format (decimal-year time, anomaly + 12-month climatology) → loaded by the generalized `ObsLoader.load_berkeley_hr(dataset_key, period)`

### ERA5 derived daily/monthly tasmin/tasmax
- Source: ERA5 hourly 2 m temperature (code 167) at `/pool/data/ERA5/E5/sf/an/1H/167/E5sf00_1H_YYYY-MM-DD_167.grb` (24 steps/day, native reduced-Gaussian 1D grid)
- `scripts/era5_derive_tasminmax.sh` (SLURM array over years): per-day `cdo daymin`/`daymax` of the 24 hourly values → regridded to **regular 0.25° lat/lon** (`r1440x721`, K) using cached bilinear weights (reduced-Gaussian needs `-setgridtype,regular` before `remapbil`). Default period **1980–2023**. `mergetime` must run standalone (not chained inside `-setattribute`); units set in a separate `setattribute` pass.
- **ERA5 land-sea mask**: `scripts/era5_derive_landmask.sh` derives `sftlf` (CMOR `fx`, land area %) from the invariant ERA5 LSM (code 172, `/pool/data/ERA5/E5/sf/an/IV/172/E5sf00_IV_INVARIANT_172.grb`) via conservative remap → `…/era5_derived/CMOR/ECMWF/ERA5/era5/r1i1p1f1/fx/sftlf/gr/v1/sftlf_fx_ERA5_era5_r1i1p1f1_gr.nc`. Light single field (login-node OK). Registry gained `sftlf` (group `fixed`).
- **Land masking in `tropical_nights`/`heatwave`**: `_load_land_mask(model, lat, lon)` now prefers the model's own `sftlf` (fx, land>50%) via `_load_model_land_mask()`, falling back to the Berkeley Earth `land_mask` when the model has no `sftlf` (most EERIE models). So the ERA5 run is masked by ERA5's own LSM.
- Daily output is a **CMOR tree** so `CMORLoader` reads it via `table="day"`: `/work/bm1344/AWI/OBS/era5_derived/CMOR/ECMWF/ERA5/era5/r1i1p1f1/day/{tasmin,tasmax}/gr/v1/{var}_day_ERA5_era5_r1i1p1f1_gr_{YYYY}.nc`
- Monthly means of the daily extremes → `/work/bm1344/AWI/OBS/era5_derived/mon/ERA5_{tasmin_daymin,tasmax_daymax}_mon_1981-2023.nc` (merged by `scripts/era5_derive_finalize.sh`)
- `configs/era5_indices.yaml`: ERA5 as a single CMOR "model" → runs `tropical_nights`/`heatwave` on the derived daily data (Berkeley Land TMIN/TMAX for bias maps)
- `temp_extremes_obs_comparison` adds **ERA5 as a second secondary** (alongside CRU) when `ERA5_TMINMAX` is in `obs_datasets` (monthly files); figure ids `tasmax_era5_*`/`tasmin_era5_*`. Each secondary is loaded independently so a missing ERA5 file doesn't drop the CRU comparison.

### Configurable extremes obs reference (ERA5 vs Berkeley)
- `feather/diag/_extremes_obs.py`: when `project.extremes_obs_reference: "ERA5"` and `ERA5_TMINMAX` is in `obs_datasets`, the tropical-nights/heatwave diagnostics (+ their `_change` variants) use the derived ERA5 monthly tasmin/tasmax as the obs reference instead of Berkeley Earth Land TMIN/TMAX
- `use_era5_obs()`, `obs_ref_label()`, `era5_mean_available()`, `load_era5_mean()` (period-mean K on model grid), `era5_approx_exceedance_series()` (approx obs-TN series from monthly means, land-masked via `ERA5_SFTLF`)
- ERA5 monthly tasmin/tasmax are absolute K on regular 0.25° — period mean is a plain time average (no anomaly+climatology reconstruction); Berkeley path unchanged (default)
- `configs/eerie_all_members_indices.yaml`: single combined config for the temperature-extreme diagnostics (incl. `temp_extremes_change` and `temp_extremes_indices`) — flat `models` (the 10 EERIE members incl. ICON r2/r3 via `icon_kerchunk`, + ERA5 as a CMOR "model" reading its derived daily tree) for base TN/heatwave, plus a `climate_change` block for the `_change` diagnostics. ERA5 participates in the base diagnostics (daily indices, masked by its own `sftlf`) AND is the obs reference everywhere. ERA5 is not in `climate_change.models` (no future scenario).
- 9 dedicated tests in `tests/test_extremes_obs.py`

### CRU TS / CHIRPS loaders (`ObsLoader`)
- `load_cru(variable, period)`: globs per-decade `cru_ts4.09.*.{var}.dat.nc`, `open_mfdataset`, drops aux vars (`stn`/`mae`/`maea`); units → canonical (`pre` mm/month→kg/m²/s, `tmp`/`tmn`/`tmx` °C→K, `cld` % unchanged); land-only (ocean NaN); lons → 0..360
- `load_chirps(period)`: single 0.05° file (60°N–60°S land), `precip` mm/month→kg/m²/s, `-9999`→NaN, dims renamed lat/lon, lons → 0..360
- 30 dedicated tests in `tests/test_obs_cru_chirps.py` (loaders + engine + both new diagnostics)
### PrecipExtremesDiag diagnostic (`precip_extremes`)
- Nine ETCCDI indices from **daily** pr (C3S `sis-extreme-indices-cmip6` definitions): R1mm, R10mm, R20mm (days), PRCPTOT, R95p, R99p (mm), SDII (mm/day), Rx1day, Rx5day (mm). Wet day = RR ≥ 1 mm. Pure-numpy maths in `feather/util/precip_indices.py`.
- Units: every loader returns pr in kg m-2 s-1 → ×86400 mm/day (skipped only when the `units` attr already says mm/day). Each model's first year is checked: global mean outside 0.3–20 mm/day → model skipped with an error. The FESOM kerchunk daily store keeps `units: "m s**-1"` on the attr although the loader has already scaled it ×1000, so the attr is not trusted.
- R95p/R99p thresholds: each model's own wet-day percentiles over `project.precip_extremes.base_period` (default = `climate_change.reference_period`, 1981–2000; ETCCDI's 1961–1990 is not covered by the 1975-start members), held fixed for the future. Computed exactly but streamed: `WetDayPercentiles` keeps only the top-k wet days per cell (k ≈ 5 % of base days), so memory is k × cells, not days × cells.
- Streams one year at a time on the native grid (threads scheduler, cells in 262k chunks); Rx5day carries the previous year's last 4 days; a cell-year with < 350 valid days is NaN.
- Periods from `project.climate_change` (shared with the `*_change` diagnostics); historical data from the flat `models` loader, future from `climate_change.models` via `TempExtremesChangeDiag`'s loader factories.
- CMIP6 from `cmip6_daily` (DRS NetCDF, one member each; only models whose hist member also has `future_experiment` day/pr). MMM on a 1° grid; EERIE family means on 0.25° (`_to_grid`, bilinear, lon-seam padded).
- Checkpoints: `{output}/precip_extremes/[cmip6/]{model}_{hist|ssp}_{y0}_{y1}.nc` (annual indices, native grid; hist adds `rr95`/`rr99`). **Open with `decode_timedelta=False`** — count indices have `units = "days"`, which xarray otherwise decodes to timedelta64.
- Figures per index: `{idx}_reference`, `{idx}_change` (counts and R95p/R99p absolute; PRCPTOT/SDII/Rx1day/Rx5day in %, masked below a reference floor), `{idx}_diff_cmip6` (EERIE family − CMIP6 MMM, reference period), `{idx}_timeseries`. Group `precipitation_extremes`. `--save-netcdf` writes `{idx}_{ref0}-{fut1}_summary.nc`.
- Loader support added for it: `KerchunkParquetLoader.load_var(table="day")` serves atmos-2D averages (pr) from `2D_daily_0.25deg_atmos_avg.parq` without monthly resampling; `ICONKerchunkLoader` daily stores (from `feature/eerie-10-mems-extremes`) plus a −12 h shift, because those stores stamp day D at D+1 00:00.
- **Observations** (`project.precip_extremes.obs`, name → `{data_root, experiment, color}`): daily datasets laid out as CMOR trees (`{data_root}/{experiment}/r1i1p1f1/day/pr/gr/v*/`), read by `CMORLoader` via `_make_obs_loader()` and processed exactly like a hist member (own base-period percentiles; window `precip_extremes.obs_load_period`, default `hist_load_period`). Checkpoints `{output}/precip_extremes/obs/{name}_hist_{y0}_{y1}.nc`. Adds `{idx}_bias_{obs}` figures (family − obs, CMIP6 MMM − obs, other obs − obs; `_latlon_bias_stats` per panel), obs panels first in `{idx}_reference`, obs lines in `{idx}_timeseries`, `obs_{name}_ref` in the summary NetCDF. No obs configured → behaviour unchanged.
- **Daily obs inputs** (EERIE config): ERA5 from `/pool/data/ERA5/E5/sf/fc/1D/228` (daily totals, m, N320 reduced Gaussian) via `scripts/era5_derive_pr_daily.sh` → `/work/bm1344/AWI/OBS/era5_derived/CMOR/ECMWF/ERA5/era5/…/day/pr/`; MSWEP v2.8 from the ICDC copy `/pool/data/ICDC/atmosphere/mswep_precipitation/DATA` (0.1°, **3-hourly**, one file per step; the `obs_root` MSWEP is monthly only) via `scripts/mswep_derive_pr_daily.sh` → `/work/bm1344/AWI/OBS/mswep_derived/CMOR/GloH2O/MSWEP/mswep/…/day/pr/`. Both: area-conservative `remapcon` to r1440x721, kg m-2 s-1, 12:00 stamps, one file per year. Reduced Gaussian has no corners → `setgridtype,regular` before `gencon`. MSWEP days with < 8 steps are skipped, not summed short. cdo 2.2.2 has no `delattribute`; an empty `setattribute,var@att=` deletes.
- **Seasons** (`precip_extremes.seasons`, any of DJF/MAM/JJA/SON; EERIE config: all four): same definitions over the season's days (`util/precip_indices.py:season_blocks`, valid-day minimum `season_min_valid_days` = nominal length × 350/365), annual R95p/R99p thresholds, Rx5day windows ending in the season. DJF of year Y = Dec Y−1 + Jan–Feb Y: `_stream_indices` carries the last `CARRY_DAYS` (35) days across years, and into the SSP segment only when the hist run ends in December of the year before (otherwise DJF of the first SSP year is NaN). Field keys are `{idx}` (annual) and `{idx}_{season}`; figure ids `{idx}_{season}_{reference|change|diff_cmip6|bias_<obs>|timeseries}`, sidecar `season`. PRCPTOT percent-change floor ×0.25 for seasons. Seasonal checkpoints `…_seasons.nc` next to the annual ones: adding seasons to a finished run keeps the annual files (and their thresholds) and re-reads the daily data once; a season missing from an existing `_seasons.nc` triggers a seasons-only recompute.
- **CMIP6 member choice**: `discover_daily_models(..., require_also=("ssp245",))` picks the first member (`r1i1p1f1` preferred) with day/pr in *both* experiments, searching every institution (`experiment_dirs()`); the old "r1i1p1f1 else lowest, then check ssp245" rule dropped CESM2 (r1 lacks ssp245 day/pr → r4), CAMS-CSM1-0 (only r2 has day/pr) and MPI-ESM1-2-HR (historical under MPI-M, ssp245 under DKRZ). 32 → 35 models. Without `require_also` the old selection is unchanged (heatwave_hotspots). `CMIP6NCLoader._var_dir` now falls back to other institutions when the configured one lacks the experiment.
- 58 tests in `tests/test_precip_extremes.py`.
- Subclass hooks (defaults keep precip output unchanged): `_cmip6_sources`, `_obs_indices`, `_figure_fns`, `_bias_wanted`, `_ref_cmap_for`, `_ref_vmin`, `_ref_definition`, `_change_cmap`, `_change_note`, `_obs_processing_note`, `_more`, class attrs `_ref_cmap`/`_diff_cmap`/`_quantity`/`_domain`/`_obs_variable`. Used by `temp_extremes_indices`.

### TempExtremesIndicesDiag diagnostic (`temp_extremes_indices`)
- Fourteen ETCCDI indices from daily `tasmax`/`tasmin` (C3S `sis-extreme-indices-cmip6`): TXx, TNx, TXn, TNn, DTR (°C), FD, ID (days), TX10p, TX90p, TN10p, TN90p (% of days), WSDI, CSDI, GSL (days). Pure-numpy maths in `feather/util/temp_indices.py`; `NEEDS` says which variable(s) each index uses — a member lacking one variable still gets the other's indices.
- Subclass of `PrecipExtremesDiag`: shares periods (`project.climate_change`), family means, CMIP6 MMM, summaries, figures, `--save-netcdf` export; overrides the daily-data side. Config block `project.temp_extremes_indices` (`indices`, `base_period`, `seasons`, `obs`, `obs_load_period`, `percentile_memory_gb`). Group `temperature_extremes`.
- **Land only**: cells with land-area fraction > 50 % (own `sftlf` fx; else `obs_datasets.ERA5_SFTLF`, nearest-neighbour; no mask at all → every cell, with a warning). Only land cells are read into memory and computed; checkpoints keep the full grid with ocean NaN. No EERIE member publishes `sftlf`. Time series are land means (`_domain = "land-only"`).
- Units: first-year mean > 100 → K → °C; then the land mean must be −60…50 °C or the model is skipped.
- Percentiles: calendar-day 10th/90th over the base period (default reference period 1981–2000), 5-day centred window wrapping the year end, `np.quantile(method="median_unbiased")` (Hyndman–Fan 8, as climdex), **no bootstrap**. Feb 29 shares Feb 28's slot; 360-day calendars keep 360 slots. In-base exceedance rates are below 10 % for small bases (3 years → exactly 1/15 = 6.7 %; 20 years → ≈ 9.7 %), so TX10p…TN90p get only `_change` + `_timeseries` figures. Thresholds are not checkpointed (≈ 1 GB per 0.25° member): an SSP-only recompute re-reads the historical base years. Memory: `percentile_memory_gb` (default 12) splits the land cells into groups.
- WSDI/CSDI/GSL annual only (spells do not span years). GSL: TG = (TX+TN)/2, NH Jan–Dec with the cold run searched from 1 July (and not before the season start), SH July(Y−1)–June(Y) labelled Y — the first year of a run is NaN in the SH unless the previous year was carried (hist→SSP only when contiguous).
- Seasons via `precip_indices.season_blocks` on the TX, TN and doy arrays; the carry between years is the previous July–December (DJF needs December, SH GSL needs Jul–Dec).
- A flat model also listed under `temp_extremes_indices.obs` (ERA5 in the EERIE config) is not an ensemble member here.
- CMIP6: `discover_daily_models(variable="tasmax", require_also=("ssp245",))`, then the same member must have tasmin in both experiments; 31 models (2026-10). `_cmip6_sftlf()` finds the model's fx/sftlf in the DRS tree.
- Checkpoints `{output}/temp_extremes_indices/[cmip6/|obs/]{model}_{hist|ssp}_{y0}_{y1}.nc` (+ `_seasons.nc`); open with `decode_timedelta=False`. A seasons file lacking a configured season triggers a full recompute of that segment.
- 54 tests in `tests/test_temp_extremes_indices.py`.

### HeatwaveHotspotsChangeDiag diagnostic (`heatwave_hotspots_change`)
- SSP2-4.5 change of the `heatwave_hotspots` tail width: 20-year means of the yearly D = P99 − P87.5 of daily tasmax (and of P99, P87.5), `climate_change.future_period` (2031–2050) minus `reference_period` (1981–2000), plus the D trend over `heatwave_hotspots_change.trend_period` (default `ssp_load_period`, 2015–2050). Subclass of `HeatwaveHotspotsDiag` (same regions, common grid, land mask > 25 %, **no** P87.5-trend mask). Config `configs/eerie_10_mems_hotspots_change.yaml`, same `output_dir` as `eerie_all_members_extremes.yaml`.
- Inputs: historical yearly percentiles from the `heatwave_hotspots` caches (`{output}/heatwave_hotspots/[cmip6_]{model}_percs_{project.period}.nc`, 1980–2014); SSP caches `ssp245_{model}_percs_{y0}_{y1}.nc` via the `climate_change.models` loaders (reuses `TempExtremesChangeDiag._make_fut_loader`/`_load_from_loader`; `future_only_to` shortens the window); CMIP6 SSP caches `cmip6_ssp245_{model}_…`; ERA5 extended to `climate_change.obs_end_year` (`ERA5_percs_2015_2023.nc`) for the regional time series. Each segment is regridded with its own grid's interpolator.
- Members: change maps/family means/regional changes use members covering both windows (FESOM r1, NEMO r1–r3, ICON r1); FESOM r2 and ICON r2/r3 (SSP to 2030) only in the time series; FESOM r3 (no SSP) in the reference panel; HadGEM3-GC5 has no daily tasmax.
- CMIP6: change set = `discover_daily_models(require_also=(cmip6_daily.future_experiment,))` (32 models 2026-11-30, CAMS-CSM1-0 via r2i1p1f1); reference panels also use the other historical envelope models (47 + CAMS). A change-set member that differs from the envelope's cached member gets its own historical cache `cmip6_{variant}_…`; caches now record `variant` (a cache with another variant is recomputed; old caches without the attr are trusted).
- Significance: Welch t-test of the yearly values per window (members, family means — on the family-mean yearly fields), hatched where p ≥ 0.05; CMIP6 MMM hatched where < 2/3 of the models agree on the sign. Trend maps: OLS p-value / sign agreement.
- Memory: each dataset is reduced (window means, p-values, trend, regional series) right after regridding; only the window stacks of full EERIE members are kept until the family means are formed.
- Figures `heatwave_hotspots_change_{d,p99,p875}_{members,family}` (family: top row family means + CMIP6 MMM, bottom row family − MMM), `_reference` (ERA5 D 1981–2000, family − ERA5, MMM − ERA5), `_regions` (ΔD member dots + family bars + CMIP6 box), `_regions_timeseries` (1981–2050, ERA5 to 2023), `_trend_members`, `_trend_family`, `_pdf`. `--save-netcdf` → `netcdf/heatwave_hotspots_change/hotspots_change_{ref}_{fut}.nc`.
- Base refactor for it: `_load_or_compute_percs(period=, variant=, load=)`, `_nc_path(period=)`, `_interp_for()`, `_region_masks()`, `_cmip6_variants`.
- 12 tests in `tests/test_heatwave_hotspots_change.py`.

### MarineHeatwavesDiag diagnostic (`marine_heatwaves`)
- Hobday et al. (2016) marine heatwaves in **daily** SST, following the surface analysis of de Toma et al. (2026, EGUsphere-2026-5747; ROHAN code) with the EERIE members in place of the GREP reanalyses. Branch `feature/marine-heatwaves` (off `feature/temp-extremes-indices`).
- `feather/util/mhw.py`: Oliver's `marineHeatWaves.detect` vectorised over cells — `calendar_slots` (366 slots + Feb 29 filled from neighbours for Gregorian; 365/360/366 otherwise), `climatology` (90th pct of ±5-day window over base years, window may reach outside the base as in Oliver; 31-day periodic smoothing; percentile via `np.percentile` for gap-free rows, sort-based for rows with NaN), `detect_events` (run-length on the exceedance mask, ≥ 5 days, gaps ≤ 2 joined; metrics with `ufunc.reduceat` over the flattened (cell, day) array; category from the max (T−thr)/(thr−clim) of the event, onset/decline over the half day outside the event, ≥ 1-day denominator at the record ends), `cell_metrics` (per-cell maps `METRICS` + yearly MHW days/events). `tests/test_mhw.py` checks it against a per-cell port of Oliver's code.
- Inputs: `table="Oday"` `tos`. `KerchunkParquetLoader` serves ocean 2-D fields daily for `table in {day, Oday}` (monthly resample otherwise); both kerchunk loaders accept `"oday"` as a daily table. IFS-NEMO-ER r1 must use the DKRZ CMOR root (the AWI copy has only atmos `day`). IFS-NEMO r2/r3 (Omon only) and HadGEM3 (Oday store: `zos` only) are skipped → 7 members.
- Obs (`marine_heatwaves.obs`, first or `reference_obs` = reference): `scripts/oisst_derive_tos_daily.sh` (ICDC OISST v2.1 daily → r1440x721 bilinear) and `scripts/era5_derive_tos_daily.sh` (ERA5 1D/034 → r1440x721 `remapbil`; precomputed weights are ignored by cdo because of the land mask). Output CMOR trees under `/work/bm1344/AWI/OBS/{oisst,era5}_derived/CMOR/…/Oday/tos/gr/v1/`. OISST files keep a singleton `zlev` (squeezed by the diagnostic).
- CMIP6: `discover_daily_models(table="Oday", variable="tos")`, native grid → 1° by a sparse box average (`_box_matrix`; empty 1° cells take the nearest point within 1°), then detection on 1°.
- Streaming: `_row_blocks` sizes latitude-row blocks so block + `workers × cell_chunk × days × BYTES_PER_CELL_DAY` fit `memory_gb`; each block reads every year of its rows; `_detect_cells` runs chunks on a thread pool. Missing days are inserted as NaN on a complete calendar axis (`_full_axis`, `_positions`); K inputs detected from the first day's mean.
- Checkpoints `{output}/marine_heatwaves/[obs/|cmip6/]{name}_{y0}_{y1}.nc` store the detection settings as attrs; mismatch → recompute. Figures: `mhw_{metric}_{maps,members,bias,spread}`, `mhw_zonal_means`, `mhw_days_timeseries`, `mhw_regions_{region}` (paper Table 2 areas); cells with OISST climatology < `ice_mask_sst` (−1 °C) masked; maps block-averaged to `plot_resolution` for display only. Group `marine_heatwaves`; config `configs/eerie_10_mems_marine_heatwaves.yaml`.
- Subsurface part: `marine_heatwaves_subsurface` (below).
- 14 tests in `tests/test_marine_heatwaves.py`, 13 in `tests/test_mhw.py`.

### MarineHeatwavesSubsurfaceDiag diagnostic (`marine_heatwaves_subsurface`)
- Subsurface part of de Toma et al. (2026) §2.4/3.3: Hobday MHWs detected **independently on every model level** of daily `thetao` (`table: HROday`) down to `max_depth` (210 m, so ICON's 201.8 m level counts; paper: 0.5–200 m), then grouped **shallow** (depth ≤ `shallow_max_depth`, 50 m) vs **deep**. Subclass of `MarineHeatwavesDiag`; settings = `project.marine_heatwaves` overridden by `project.marine_heatwaves_subsurface` (`_CONFIG_BLOCKS`). Group `marine_heatwaves_subsurface`.
- Group maps (`pool_levels`): event means pooled over all events of the levels (per-level means weighted by event frequency), `intensity_max_max`/`category_max` = max over levels, frequency/MHW-day % / climatology = mean over levels. No vertical interpolation — each model on its own levels.
- Daily thetao (1982–2014): IFS-FESOM2-SR r1 (2.5, 12.5 | 97.5, 195 m), ICON-ESM-ER r1 (1 | 50.55, 201.8 m — 50.55 m falls just below the divide). ICON r2/r3 load from the new `ocean5lev_day` kerchunk store (`ICONKerchunkLoader`, `thetao`/`so` with a `depth` axis, daily tables now include `hroday`) but it ends 2000 (r2 lacks 1979/1981/1987), so the 90 % coverage check skips them for 1982–2014. IFS-NEMO, FESOM r2/r3, HadGEM3: no daily thetao.
- `_detect_levels(da, zdim, zidx)` (now also behind the surface `_detect_regular`): all requested levels of a latitude-row block are read in one pass — the CMOR files chunk (1 day, 3–4 levels, 361, 720), so level-by-level reads would decompress each chunk once per level. ~120 GB float32 per FESOM member → `memory_gb: 200`.
- No daily subsurface obs on Levante for 1982–2014 (ICDC ORAS5 monthly; ARMOR3D weekly 2014–15 only; GLORYS12 Arctic only). The surface run's checkpoints (`{output}/marine_heatwaves/[obs/]…`, settings must match) give the 0 m reference: obs stars + members' `tos` circles on the profiles, OISST ice mask. Mixed-layer depth from `Omon/mlotst` (annual mean, deepest monthly climatology; `mld_table`).
- Checkpoints `{output}/marine_heatwaves_subsurface/{model}_z{depth}m_{y0}_{y1}.nc` (attr `depth`), only missing levels recomputed; `{model}_mld_{y0}_{y1}.nc`.
- Figures: `mhwz_{m}_layers` (rows families × shallow/deep), `mhwz_{m}_deep_minus_shallow`, `mhwz_{m}_levels` (every member level), `mhwz_profiles_{global|region}` (area means vs depth over cells that are ocean on every level of every member), `mhwz_zonal_means`, `mhwz_days_timeseries`, `mhwz_regions_{region}` (shallow/deep violins per member, paper Fig. 17). Named-event time–depth sections (paper Figs. 14–16) not reproduced: free-running models do not have the observed events.
- 15 tests in `tests/test_marine_heatwaves_subsurface.py`.

### SSHVariabilityDiag diagnostic (`ssh_variability`)
- From `/work/bm1344/AWI/EERIE/science/zos_multimodel_std.ipynb`: per-cell `mean` (minus its area mean over the cells all datasets cover — reference levels differ), `std_raw`, `std_anom` (seasonal climatology — calendar-day means smoothed over 31 days, monthly means for monthly data — and linear trend removed) and, daily only, `std_hp` (anomaly minus its centred `hp_window_days` = 91-day running mean; a step needs half its window valid). Maths in `feather/util/ssh_stats.py`. Subclass of `MarineHeatwavesDiag` (block reading, `_box_matrix`, `_map_grid`, families); config block `project.ssh_variability`. Group `sea_level`. Display: std in cm, mean in m. AVISO `adt` has the dynamic atmospheric correction removed (stated in the computation notes); `ssh_variability.notes` appends config caveats to the notes — the EERIE config flags ICON-ESM-ER's daily high-pass std (1.8× AVISO, basin-wide, probably barotropic/inverse-barometer signal in its `zos`, not eddies; unverified).
- Two comparisons (`daily`, `monthly` flags), period 1993–2014. **Daily**: 8 members — `daily_tables` tried in order (`Oday`, `HROday`), a table returning non-daily data is skipped (the FESOM kerchunk loader serves `HROday` as monthly). **Monthly** (`Omon`): all 10 members + CMIP6 `Omon/zos` via `discover_daily_models(table="Omon", variable="zos")` (55 models; duplicate names, e.g. UKESM1-0-LL under two institutions, dropped). CMIP6 has **no daily zos** on the pool.
- HadGEM3-GC5 `zos` (Oday + Omon, `gr1`) is only in `/work/bm1344/DKRZ/MOHC/HadGEM3-GC5-EERIE-N640-ORCA12` → `data_root` override in the config. IFS-NEMO-ER r2/r3 need `data_root: …/BSC/IFS-NEMO-ER` (hist-1975).
- AVISO: `scripts/aviso_derive_zos_daily.sh` — DUACS DT2024 allsat L4 `adt` from `/work/uc0928/FUTURE_DATA/aviso_allsat/DATA/YYYY/MM/` (the files behind intake `dkrz.disk.observations.AVISO.ssh-L4.daily_multi`, kerchunk `/work/bm1344/k202193/Kerchunk/Obs/aviso_allsat.parq`; the GitHub intake catalogue cannot be opened from the feather env — no aiohttp) → `cdo remapcon` r1440x721 → `/work/bm1344/AWI/OBS/aviso_derived/CMOR/CMEMS/AVISO/aviso/r1i1p1f1/{Oday,Omon}/zos/gr/v1/`. cdo `setattribute` values must not contain commas, parentheses or `;`. For the CMIP6 comparison AVISO is box-averaged onto 1° **before** its statistics (checkpoint `obs/AVISO_1deg_monthly_…`).
- Mask: cells where the reference covers < `min_valid_fraction` (0.9) of the steps.
- Checkpoints `{output}/ssh_variability/[obs/|cmip6/]{name}_{daily|monthly}_{y0}_{y1}.nc` (attrs `period`, `hp_window_days`, `smooth_width`; mismatch → recompute). Units checked: |area mean| of the first step must be ≤ 5 m.
- Figures `ssh_{stat}_{daily|monthly}_{maps|members|bias}`, `ssh_{f}_zonal_means`, `ssh_{f}_regions` (boundary currents, Drake Passage, equatorial Pacific, ocean 60°S–60°N); `--save-netcdf` writes `ssh_{stat}_{f}_{p0}-{p1}.nc` (+ `_1deg_` with CMIP6).
- `CMORLoader._data_files`: when a version directory holds CMOR-named files (`{var}_{table}_*.nc`), other `.nc` files are ignored with a warning — the IFS-NEMO-ER r1 `HROday/zos` directory contains hand-merged `zos_merged_*.nc` (one broken).
- 16 tests in `tests/test_ssh_variability.py`.

### AddedValueDiag diagnostic
- 14th diagnostic: Dosio et al. (2015) Added Value (AV) of EERIE ensemble vs CMIP6 MMM
- AV = (sq_err_CMIP6 - sq_err_EERIE) / max(sq_err_CMIP6, sq_err_EERIE), bounded [-1, 1]
- AV > 0: EERIE reduces squared error vs obs compared to CMIP6 MMM (EERIE adds value)
- 18 surface variables (same list as GlobalBiases); 3 periods per variable: annual, DJF, JJA
- **Figure 1** (`{var}_{period}_added_value`): 2-panel — AV of EERIE ensemble mean + ensemble median
- **Figure 2** (`{var}_{period}_added_value_models`): one panel per EERIE model (vs CMIP6 MMM) + one per CMIP6 model (vs EERIE mean)
- **Colormap**: `cmo.tarn` cropped 50% both ends via `cmocean.tools.crop_by_percent` (module-level `_AV_CMAP`; AV > 0 = teal/green = EERIE adds value; AV < 0 = brown = CMIP6 better)
- **Alternative obs datasets**: `tas` uses Berkeley Earth 0.25° HR (`BERKELEY_EARTH_HR` in config) instead of ERA5; `pr` uses MSWEP v2.8 (`MSWEP` in config); all other variables use ERA5. Falls back to ERA5 if the preferred dataset is not in config.
- **`pr` units**: mm/day — MSWEP (kg/m²/s) and all model `pr` fields multiplied by 86400 before AV computation. AV is dimensionless so values are unaffected; units are consistent.
- `_OBS_ALT_DATASETS` class dict maps variable → preferred obs dataset name
- `_UNIT_FACTORS` class dict maps variable → unit conversion factor (pr: 86400.0)
- `_load_obs_for_var()`: dispatches to `_load_berkeley_earth_for_av()`, `_load_mswep_for_av()`, or `_load_obs_var()`
- `_load_berkeley_earth_for_av()`: decimal-year time → datetime, anomaly + climatology reconstruction, degC→K (same logic as ObsComparisonDiag)
- NC checkpoint: 2 etypes × 3 periods = 6 files per variable (`{var}_{period}_{etype}_av.nc`)
- NC path only reconstructs Figure 1; Figure 2 requires full recomputation (per-model data not persisted)
- EERIE models regridded with per-grid interpolator cache (same pattern as GlobalBiases)
- CMIP6 models regridded via `_regrid_to_target()` with 250 km floor on influence_radius
- `_compute_av(m1, m2, ref)`: static, handles denom=0 via `np.errstate` + `np.where`
- **Land-only `tas` reference**: the Berkeley Earth reference is land-masked (see `temperature_berkeley` above), so ocean cells are NaN. `_compute_av`/`_av_from_biases` now share `_av_ratio()`, which **preserves NaN** instead of collapsing undefined cells to 0.0 — a fake "neither model is better" value that would drag the domain-mean AV toward zero.
- 24 dedicated tests in `tests/test_added_value.py`

### AR6 reference-region Added Value
- `--added-value-regions` is now `nargs="*"`: bare (`--added-value-regions`) still means the CORDEX-14 bars, so old invocations are unchanged; `ar6` selects the 58 IPCC AR6 / Iturbide et al. (2020) reference regions (46 land + 15 ocean, 3 shared → 58). `feather/diag/added_value.py:_region_sets()` normalises bool/str/list.
- `feather/util/ar6_regions.py` — polygons from `regionmask.defined_regions.ar6.all` (vendors the SantanderMetGroup/ATLAS reference shapefiles). **`regionmask>=0.13` is a hard dependency** (pulls geopandas + rasterio); unlike the CORDEX catalogue there is no baked-in corner table, because AR6 shapes are genuine multi-vertex polygons. `ar6_mask()` caches by grid signature — the 58-polygon point-in-polygon test costs ~3 s on a 0.25° grid and is reused across every variable, period and member.
- Regions **tile the globe** (99.998 % of 0.25° cells) and there is no land/ocean sub-masking: an ocean region such as `NAO` is averaged over its whole polygon.
- `feather/diag/_ar6_added_value.py` — reads the **bias NetCDFs the bias-map diagnostics already wrote** (`{output}/netcdf/{global_biases,precipitation_mswep,temperature_berkeley}/{var}_{period}_{p0}-{p1}.nc`, fields `{member}_bias` + `{benchmark}_MMM_bias`) instead of recomputing. Prerequisite: run those with `--save-netcdf`. A missing file warns and skips — it deliberately does **not** fall back to a silent multi-hour recompute.
- AV is computed **per grid cell then area-averaged per region** (cos-lat weighted, NaN-aware), not from region-mean biases — otherwise a warm half cancelling a cold half would score as skill. Reuses `AddedValueDiag._av_from_biases`.
- **Keep-sets**: a region qualifies when ≥N *individual* members (ens mean/median excluded — they are summaries, not evidence) have positive regional AV. Two thresholds from `added_value.region_thresholds` (default `[6, 3]` = majority of 10, and the looser "helps a subset" view). With two references the keep-set is the **union**, so map outlines match the table columns exactly. The reference analysis used 5-of-8 and 3-of-8.
- **References** per variable via `added_value.ar6_references`; defaults `tas: [ERA5]`, `pr: [ERA5, MSWEP]`. Berkeley (`BE`) is available but not a `tas` default — it is land-only, so it cannot score the 15 ocean regions.
- Figures land in `figures/added_value_ar6/` with metadata `group="ar6_regions"` (own nav page, badge in `style.css`): region×member heatmap tables for every configured season (all regions + one per keep-set; two references render as split diagonal cells, boxed = positive), annual gridded AV maps with AR6 outlines one panel per member per reference, and annual ensemble mean/median maps outlining the keep-set. Plus `{var}_ar6_av_per_member{bench}.csv`.
- 31 tests in `tests/test_ar6_regions.py`, 49 in `tests/test_ar6_added_value.py`

### Provenance
- Captures *how* each figure was produced, not just what it shows. Design: `/work/bm1344/AWI/EERIE/science/feather_provenance_design.md`; this implementation deviates from it on purpose in two places (below).
- **Events, not `attrs`**: choke points call `provenance.emit(step, **fields)` into a run scope held in a `ContextVar`. Data arrays are never touched. The design's `DataArray.attrs` carrier was rejected: it needs global `keep_attrs=True`, which makes derived fields inherit stale `units` attrs that `ocean_sst`/`ocean_bias` read to decide on K→°C, and it would not survive the nereus interpolators (numpy out) or reach `_build_metadata` (which receives no arrays) without editing every diagnostic.
- **Outside a run scope everything is a no-op** — diagnostics called from tests/notebooks write byte-identical sidecars. Every capture path swallows its own errors (degrades to an `{"error": ...}` event); provenance can never fail a run.
- Scopes: `run_pipeline` → `provenance.run_scope()` (writes `{output}/provenance/run_{run_id}.json`: git commit/dirty, argv, options, **fully resolved config** with secrets redacted, package versions, nereus conservative probe, hash policy); `_run_diagnostics` → `diagnostic_scope(name)` per diagnostic (writes `{output}/provenance/{run_id}/{diag}.json`, incl. full input path lists).
- `save_figure_with_metadata` adds `run_id` + a `provenance` block to every sidecar: events filtered to the figure (variable-tagged events match `variables_used` or a `{var}_` figure-id prefix, for derived keys like radiation_budget's `dq_key`; untagged events apply to all figures of the diagnostic), benchmark members collapsed into one `benchmark` summary, `paths` dropped, capped at `MAX_FIGURE_EVENTS` (50). Prompt builders pick fields by name, so the block costs no LLM tokens.
- Event steps: `read` (all model loaders incl. intake/kerchunk + `ObsLoader._cached`; files, `stat`/`content`/`none` fingerprint, actual `time_coverage` vs `declared_experiment`, `n_per_month`/`missing_months` within the requested period), `regrid_method` (`DiagnosticBase._regrid_method_for`: requested vs used + reason — catches the silent conservative fallback), `regrid` (conservative weight build + pole points merged, `util/regrid.py`), `convert` (obs unit factor/offset, CMOR sign flip), `benchmark_member` (`CMIP6Loader.load_var` verdicts: used / `no_store` / `partial_coverage` / `no_timesteps_in_period` / `unstructured_grid` / `no_lat_lon`), `diagnostic` (ok/failed).
- Loaders cache opened stores and are shared across diagnostics, so `provenance.record_read(memo, key, ...)` memoises the record per run and **re-emits it on cache hits** — otherwise only the first diagnostic to touch a variable would list its inputs.
- DestinE zarr stores are fingerprinted by their consolidated metadata only (`.zmetadata`), not by walking ~10⁵ chunks. Kerchunk stores fingerprint the reference files, not the archive they point at.
- CLI: `--provenance-hash {none,stat,content}` (default `stat`), `--provenance-hash-obs` (default: same). The design suggested `content` as the obs default; not adopted because full ERA5 per-variable files are several GB each.
- LLM: each `*_analysis.json` / `synthesis.json` gets a `provenance` block (model, tokens, finish reason, attempts + failures, JSON repairs applied, prompt SHA-256s, `sidecar_sha256` + `figure_sha256`). `sidecar_digest()` ignores `generated_at`/`run_id`/`provenance`, so re-saving an unchanged figure is not "stale". Provenance blocks are stripped before analyses/syntheses are fed back into a prompt. `analyze_figure`/`synthesize_diagnostic` keep their return types; `*_with_provenance` variants return `(result, record)`. `skip_existing` warns on stale analyses; the dashboard flags them.
- NetCDF: `write_netcdf` stamps `feather_run_id`, `feather_provenance` (JSON string) and appends a CF `history` line.
- Commands: `feather provenance --figure DIAG/FIGURE_ID [--full] [--json] [--export prov-json]`, `feather provenance --runs`, `feather verify [--checks inputs analyses regrid coverage code] [--no-content] [--strict] [--json]`. `verify` re-fingerprints inputs, flags stale/orphaned analyses, regrid fallbacks and capability changes, data that starts after its declared experiment (`EXPERIMENT_START_YEAR`) or misses months, and figures from other commits / dirty trees / without provenance.
- Dashboard: collapsible "Provenance" panel per figure (inputs, regridding with fallback badge, benchmark exclusions).
- Not done (deferred from the design): deriving sidecar `units` from the conversion chain (needs per-diagnostic edits); routing the ~22 direct `nr.regrid` call sites (non-flux, nearest) through `util.regrid`; feeding provenance fields into the LLM prompt.
- 84 tests across `tests/test_provenance.py` (33), `test_provenance_inputs.py` (17), `test_provenance_llm.py` (11), `test_provenance_verify.py` (17), `test_provenance_outputs.py` (6) — incl. a sidecar-equality check that `global_biases`/`timeseries`/`seasonal_cycle` produce identical results with recording on and off.

### Container image
- **conda-forge only**: `environment.yml` lists `conda-forge` + `nodefaults` (no Anaconda `defaults`, which falls under the Anaconda ToS; reviewer request on the Docker PR). The Dockerfile installs with `--override-channels -c conda-forge`; `smoke_test.sh` fails if any conda package is not from conda-forge (pip packages show as channel `pypi`; micromamba ≥2.x may wrap the list as `{"packages": [...]}`).
- `Dockerfile` (micromamba + `environment.yml`, so nereus comes from the pinned commit) + TeX Live for `report`; feather installed non-editable at `/opt/feather` with `tests/` and `configs/`. One image for Docker and Singularity (Levante has only `module load singularity`, no Docker — build on GitHub or a local machine).
- Tags: `:latest` tracks main, `:sha-<short>` per build, `:<version>` for `v*` tags. `.github/workflows/docker.yml` builds PRs (no push), runs `docker/smoke_test.sh`, pushes from main.
- Offline: `docker/fetch_offline_data.py` bakes cartopy Natural Earth (coastline/land/ocean, 110m + 50m) and regionmask AR6 polygons into `/opt/feather-cache`. `CARTOPY_DATA_DIR` is cartopy's *read-only* `pre_existing_data_dir` — downloads go to `config["data_dir"]`, so the script sets that explicitly. regionmask uses pooch → `XDG_CACHE_HOME`.
- No `.git` in the image: `provenance.git_info()` falls back to `FEATHER_GIT_COMMIT`/`_BRANCH`/`_DIRTY` (build args).
- Package data (templates, CSS) declared in `[tool.setuptools.package-data]`: setuptools-scm's git file finder finds nothing without `.git`.
- `docker/entrypoint.sh`: args starting with `-` → `feather`, else exec the command; sets a per-user `MPLCONFIGDIR` (Singularity image is read-only). Under `singularity exec` the micromamba activation is bypassed, so `PATH`/`PROJ_DATA`/`GDAL_DATA` are set via `ENV`. Singularity also passes the host environment in and host values beat the image `ENV`: a Levante conda setup's `GDAL_DATA`/`PROJ_LIB`/`LD_LIBRARY_PATH` broke the regionmask (pyogrio) import. `docker/env.sh`, sourced by the entrypoint and `smoke_test.sh`, unsets those and re-pins the image paths; always run through the entrypoint (or `--cleanenv`).
- pip-only packages go in `environment.yml` under `pip:` (they show as channel `pypi`). `gribscan` is one: the IFS-FESOM2 r2/r3 kerchunk stores need its `gribscan.rawgrib` codec, it is not on conda-forge, and the smoke test checks zarr can resolve the codec.
- Data paths in configs are absolute Levante paths → bind `/work,/pool,/scratch,/home` at the same paths.

### LLM analysis
- `FigureAnalyzer` scans `{output_dir}/figures/` for PNG+JSON pairs, sends to Gemini, saves to `{output_dir}/analysis/`
- No dependency on xarray/dask/healpy — works entirely on already-generated figures
- **Config-driven prompts**: system prompts are parameterized with model names, project name, and resolution from config. Functions accept `models=`, `project_name=`, `resolution=` kwargs with DestinE defaults.
- Config uses per-purpose providers: `llm.figure_analysis` (Gemini), future `llm.report_generation` (OpenAI, etc.)
- API key from env var (`VERTEX_API_KEY` by default) or passed directly
- **Vertex AI on a Cloud project** instead of a key: set `llm.figure_analysis.gcp_project` (or env `FEATHER_GCP_PROJECT`, or `--gcp-project`); location `vertex_location` / `FEATHER_VERTEX_LOCATION` / `--vertex-location`, default `global`. Billed to the project (no AI Studio prepaid credits, which ran out 2026-11 with a 402), authenticated by Application Default Credentials. Levante has no gcloud: copy `~/.config/gcloud/application_default_credentials.json` from a machine that ran `gcloud auth application-default login`, or set `GOOGLE_APPLICATION_CREDENTIALS`. Credentials are checked at init (the genai client resolves them lazily). Analysis provenance records `backend` (`vertex_project` / `gemini_api_key`). A project may not have access to every model in the catalogue (new projects get 404 for `gemini-2.5-flash`); pick one with `llm.figure_analysis.model` or `--gemini-model`. Client errors (4xx except 408/429) are not retried, and 401/402/403/404 stop the analyze step at the first figure instead of failing all of them.
- `_parse_json_response()` handles markdown fencing and LaTeX escape sequences (`\Delta`, `\degree`)
- `skip_existing` (default true) enables incremental re-runs
- Run via: `feather --steps analyze --api-key $VERTEX_API_KEY -v`

### Report generation (OpenAI)
- `ReportGenerator` produces a LaTeX report from LLM analysis output via OpenAI
- 3-stage pipeline: curation (select/group figures) → section writing (per-section prose) → LaTeX assembly
- **Config-driven prompts**: curation and section system prompts use config-derived model names, project name, resolution, and period
- Pydantic schemas: `ReportStructure`, `WrittenSection`, `SelectedFigure`, `ReportSection`
- `escape_latex()` preserves `\ref{}` via placeholder pattern, escapes LaTeX specials + Unicode
- LaTeX template uses custom Jinja2 delimiters (`<< >>`, `<% %>`) to avoid LaTeX `{}` conflicts
- Caching: `publication/structure.json` and `publication/sections/{id}.json` for resumable runs
- `OpenAIClient` has retry logic (3 attempts) and handles markdown-fenced JSON + LaTeX escapes in responses
- Stage 1 prompt budget: `report.max_prompt_tokens` (default 200k, below GPT-5's 272k input limit; for models with a smaller known context, e.g. `gpt-4o` at 128k — the fallback when a config has no `report:` block — the default is that window minus `max_tokens` and an 8k system-prompt margin, `default_curation_budget()`). Over budget, `build_curation_prompt()` shortens figure entries step by step (drop models list + spatial patterns → truncate findings/summary → id + title); syntheses stay verbatim. The EERIE 10-member run (721 figures) needs level 2 (~130k tokens vs 530k at full detail). A 400 Bad Request (incl. `context_length_exceeded`) is not retried.
- Run via: `feather --steps report --openai-api-key $OPENAI_API_KEY -v`

### GRIBLoader
- `feather/data/grib_loader.py`: loads GRIB files on regular lat/lon grid
- Uses `xr.open_mfdataset()` with `engine="cfgrib"` and `preprocess=_normalise_ocean_layers()`
- Ocean depth levels: configurable per model via dict format `depth_levels: {model_name: [depths]}`
- `_normalise_ocean_layers()`: fixes inconsistent `oceanModelLayer` indices across GRIB files (even vs odd numbering) by normalizing to sequential 0..N-1
- Variable mapping: CMOR → GRIB short name via `_GRIB_VAR_MAP` (e.g., `tas → 2t`, `pr → tp`)
- Grid: regular lat/lon, standard `(time, latitude, longitude)` dims
- Config: `configs/tco_grib.yaml`, also used as secondary backend in `configs/ifs_fesom_combined.yaml`

### ICONKerchunkLoader
- `feather/data/icon_kerchunk_loader.py`: loads ICON-ESM-ER hist-1950 members **r2/r3**, which the EERIE CMOR tree does not publish (only r1 is CMOR'd)
- Source: kerchunk parquet reference stores under `/work/bm1344/DKRZ/kerchunks_batched/ICON/phase2/hist-1950/v20240618/{2,3}/` (the intake catalogues at `/work/bm1344/DKRZ/intake/disk/phase2-model-output/icon-esm-er/hist-1950/r{2,3}i1p1f1/` point at these; the loader reads them directly, bypassing intake)
- Reads only the two gr025 monthly stores: `{atmos,ocean}_native_2d_monthly_mean_remap025.parq`. DKRZ dropped the old `erc2023_` prefix around 2026-10-14 (r3 on all stores, r2 only on the `_remap025` ones); `_store_path` tries the current name, then `erc2023_` + name
- Config: per-model `data_source_type: "icon_kerchunk"`, `data_root` = the version dir, `member` = store sub-directory (`2` → r2i1p1f1, `3` → r3i1p1f1) → routed via `CompositeModelLoader`
- Grid already matches CMOR output: 0.25° lat/lon, lat −90→90 (721), lon 0→359.75 (1440), monthly 1975-01 → 2014-12 (480 months, stamped at the last second of each month). No regridding or reordering
- **Distinct from `KerchunkParquetLoader`** (IFS-FESOM2 r2/r3): that one handles a flat `value` dim, GRIB short names and 9999 fill; the ICON stores are rectilinear with near-CMOR names, so the two share nothing
- **Fill-value gotcha**: the ocean stores declare a zarr-level `fill_value: 0.0` alongside the real `missing_value: -9e33`. Letting xarray mask automatically turns every genuine zero (open-water `conc`, `hi`) into NaN. Stores are opened with `mask_and_scale=False` and masked explicitly on the `-1e30` sentinel
- Conversions to CMOR conventions: `clt` and `conc` fraction → % (×100); `hfls`/`hfss` ICON down-positive → CMOR up-positive (×−1). Radiation components (`rlut`, `rsut`, `rsds`, `rlus`, …) are already CMOR-signed and pass through. `to`/`so` are already °C/PSU — ICON is not a TEOS-10 model, so no `absolute_salinity`
- Singleton `height`/`height_2`/`height_3`/`lev`/`depth` dims are squeezed; `sfcwind` → `sfcWind`, `hur` → `hurs`, `hus2m` → `huss`
- **Deliberately not provided**: net radiation (`rss`/`rls`/`rst`/`rlt` + clear-sky) is *not* derived from the up/down components, even though the store has them — `CMORLoader` does not derive them for ICON r1 either, and deriving here would put r2/r3 into radiation panels r1 is absent from, skewing ensemble statistics. Deriving nets belongs in `CMORLoader` so r1 gains them at the same time
- **Native-grid fallback**: r2's daily *maximum* exists only on the native R2B8 grid (`erc2023_atmos_native_2d_daily_max.parq`, 5,242,880 cells; no `_remap025`). When a remapped daily store is missing but its native counterpart exists (`_NATIVE_FALLBACK`), `_load_native_regridded()` applies the CDO first-order conservative weights that made the published `_remap025` stores (`DEFAULT_REMAP_WEIGHTS`, path in their `history` attr; override `data_source.icon_remap_weights`) lazily, 8 days per dask block, as a scipy CSR matvec. Verified: applied to r2's native daily min they reproduce its `_remap025` field exactly. Native stamps are 23:59:59 of the day itself (the remapped ones 00:00 of the next day) — both centred to 12:00 by `_center_daily_time`. The native `lat`/`lon` in the store are in broken units (≈ degrees × 57.3); the weights file's geometry is used instead. r2's remapped daily-min store ends 2014-12-30, the native max 2014-12-31.
- **Not available**: 3-D ocean (r2 has no model-level store; r3's covers only 90 months) and 3-D atmosphere → `ocean_en4` and the `teleconnections` QBO mode skip these members via the usual `KeyError` path
- **ssp245 (`highres-future-ssp245/v20240618/{2,3}`)**: same gr025 stores, 2015-01 → 2030-12 only (monthly + daily). Used by the climate-change diagnostics via `future_data_source: icon_kerchunk` + `future_data_root` (and `hist_data_source: icon_kerchunk` + `hist_data_root` for the `*_change` diagnostics), built by `icon_kerchunk_loader.loader_for_root()`; `future_only_to: "2030"` → SSP time series but no 2031–2050 change maps (like FESOM r2). Configured in `eerie_10_mems_precip_extremes.yaml` and `eerie_all_members_indices.yaml`. Daily stamps of the renamed stores are 23:59:59 of the day (handled by `_center_daily_time`); r2 now publishes `daily_max_remap025`, so the native-grid fallback is no longer hit. Tests: `tests/test_icon_kerchunk_change_sources.py`.
- Ocean/sea-ice archive gaps (atmosphere is complete): r2 missing 1996-02..06, r3 missing 1982-08..12 and 1993-04..1994-03
- 57 dedicated tests in `tests/test_icon_kerchunk_loader.py` (+ 4 native-fallback tests in `tests/test_temp_extremes_indices.py`), plus `TestEerie10MembersConfig` in `tests/test_composite_loader.py`

### Stale kerchunk references (IFS-FESOM2 r2/r3)
- A kerchunk store records byte ranges inside its source files; when a source is rewritten later the ranges point at wrong bytes → `Zstd decompression error` (or silently wrong data). Hit 2026-11: a270228 rewrote yearly ocean dailies after the DKRZ stores (k202193, built 2026-02) — hist r2 2012 (+7 missing days 02-23..29), hist r3 1999 (+8 days 10-24..31), ssp245 r2 2015–2021 (offsets only).
- **Patched copies**: `/work/bm1344/AWI/EERIE/kerchunks_patched/IFS-FESOM2/{hist-1950,ssp245}` — only those `ocean/gr025/2D_daily_avg_*.parq` are copies (hist time axes now 14610 days); `atmos/`, `land/` and other members are symlinks to the DKRZ originals. All EERIE configs point their FESOM r2/r3 `data_root`/`hist_data_root`/`future_data_root` there. README in the tree; drop it once DKRZ rebuilds the stores.
- `scripts/kerchunk_patch_rewritten_years.py SRC DST --year Y [Y …]` (needs h5py, e.g. the `aqua` env): copies a store, rebuilds the year's references from the HDF5 chunk index (per variable, so differing gaps per variable work), re-splices inline `time`/`time_2`, fixes `.zmetadata` shapes, and repeats a per-file constant record (`lev_bnds`) from a neighbouring year; `--check` decodes every patched chunk and compares samples with the file.
- **r3 October 1999 atmosphere** (re-archived 2026-10-13 under new FDB file names): the DKRZ native monthly store pointed at deleted files for 12 variables (`ReferenceNotReachable`) and had no record at all for the other 31 (silently missing values). Patched copy in `kerchunks_patched/…/r3i1p1f1/atmos/native/2D_monthly_native_atmos_avg.parq` (`atmos/` is now a directory; its other stores are still links), made by `scripts/kerchunk_patch_grib_month.py SRC DST --month 1999-10 --check` (feather env; matches GRIB metadata, `tests/test_kerchunk_patch_grib_month.py`). The daily and 6-hourly atmosphere stores (gr025 + native, 2-D + 3-D) are patched for 1999-10-02…31 by `scripts/kerchunk_patch_grib_days.py` (also inserts time steps the store lacks; `tests/test_kerchunk_patch_grib_days.py`). Left as is: gr025 monthly stores skip the month (479 months), native 3-D monthly is broken for it, instantaneous fields at 1999-11-01 00:00 do not exist. r2 is complete (checked 2026-12-24).
- **r3 October 1999 is a rerun** from the 1999-08-31 restart that had drifted from the first run by October; only October was replaced (atmosphere from 10-02, ocean from 10-01). Weather, SST and sea ice jump at both edges (SLP day-to-day change 2× normal, SST 4–5×): irrelevant for climatologies, percentiles and trends, but events and multi-day totals spanning the edges are artefacts.
- **Data caveat**: in the rewritten hist r2 2012 files, 2012-02-20..29 are inconsistent with the surrounding days (global-mean SST −0.46 °C, siconc +7 %, back on 03-01) — served as is; needs the data owner.
- **Loader check**: `KerchunkParquetLoader` and `ICONKerchunkLoader` call `warn_stale_references()` when opening a store: one warning per store listing referenced files newer than the store (or missing). Best effort within `data_source.kerchunk_stale_check_seconds` (default 5, 0 disables): complete for the NetCDF-backed stores (~440 files, <1 s), sampled (golden-ratio spread) for the FDB-backed IFS atmosphere stores (up to ~2 M files at 30–70 ms per `stat`). 14 tests in `tests/test_kerchunk_stale_refs.py`.

### CompositeModelLoader
- `feather/data/composite_loader.py`: routes `load_var()` and `load_coords()` to the correct backend per model
- Triggered when `config.is_multi_source()` returns `True` (models have different `data_source_type`)
- Groups models by backend type, instantiates one loader per type
- `_DestinECatalogAdapter`: wraps `MultiCatalogLoader` with the unified `load_var(model, variable)` API
- Uses `catalog_key` from ModelConfig to map model names to catalog entries (when they differ)
- Uses `member` from ModelConfig for ensemble member selection in catalog keys
- `DiagnosticBase._load_model_var()` detects `CompositeModelLoader` and delegates directly (bypasses old dispatch logic)

### Comparison-type LLM prompts
- LLM prompts adapt to four comparison types: `multi_model`, `resolution_sensitivity`, `single_model`, `baseline_evaluation`
- Set via `project.comparison_type` in config YAML
- `project.comparison_description` adds optional free-text context
- Affects figure analysis (Gemini), synthesis, report curation, and section writing (OpenAI)
- Prompts are composed from reusable blocks: shared figure-type descriptions + type-specific focus sections
- `build_figure_analysis_system()`, `build_synthesis_system()` in `llm/prompts.py`
- `build_curation_system()`, `build_section_system()` in `export/prompts.py`

### Experiment stitching (DestinE + CMIP6)
- No single DestinE experiment spans 1990–2025: `baseline_hist` ends 2014, `projections_ssp3-7.0` runs 2015→2049 (IFS-FESOM/IFS-NEMO) or 2015→2044 (ICON). The framework concatenates them **along the time axis**.
- Enabled via `project.experiments: ["baseline_hist", "projections_ssp3-7.0"]` (ordered list). `FeatherConfig.get_experiments()` returns it (falls back to `[get_experiment()]` for single-experiment/legacy configs, so existing configs are unaffected).
- `DiagnosticBase._load_destine_stitched()` builds a `make_key` per experiment, loads each segment, `xr.concat(dim="time")`, sorts, and **de-duplicates** overlapping months (first experiment in the list wins). Missing segments (a model that did not run an experiment) are skipped via `except (KeyError, FileNotFoundError)`; raises `KeyError` only if **all** are absent. `_load_model_coords()` uses the first available experiment (coords are time-invariant).
- Period slicing happens **after** concatenation, so a single stitched series serves both the 1990–2025 analysis window and the full-range timeseries.
- **CMIP6 is stitched symmetrically**: `cmip6.experiments: ["historical", "ssp370"]` → `CMIP6Loader._open_stitched()` concatenates per `(model, variant)`, falling back to historical-only when a model lacks `ssp370` for its configured variant. `_zarr_path()` takes an `experiment` arg (default `"historical"`, so legacy behavior is unchanged). A scenario store on another grid than the historical one is not joined (warning; the series ends in 2014): MIROC-ES2L `thetao`/`so`, CNRM-ESM2-1 `tos`/`sos` and CNRM-CM6-1 `sos` are regridded for historical but native for ssp370, and concatenating broadcasts one grid against the other (13 TB for MIROC-ES2L's surface level).
- **Extended timeseries**: `project.timeseries_period` (e.g. `["1990", "2050"]`) lets the `timeseries` diagnostic plot each model to its native end while all other diagnostics use `project.period`. `run.py` passes `config.get_timeseries_period()` only to the `timeseries` diagnostic; obs/CMIP6 truncate to their own availability.
- Gotcha: ssp370 variant labels can differ from historical (e.g. CanESM5 ssp370 is `r1i1p2f1`, not `r1i1p1f1`); the configured variant must exist for **both** experiments or the model drops back to historical-only.

### Conservative remapping of fluxes and precipitation
- Point-interpolation schemes (`nearest`/`linear`) do **not** preserve an area integral. Coarsening precipitation or a radiative flux with them biases the domain total *and* reports point values as box means, badly overstating extremes. Flux fields are therefore remapped area-conservatively.
- **Requires nereus from `main`** — `method="conservative"` was added in PR #12 (merged 2026-08-19) but is **not in the 0.4.1 PyPI release**, and `nereus.__version__` was not bumped, so it reads `0.4.1` either way. Install with `pip install --no-deps --force-reinstall git+https://github.com/koldunovn/nereus@main`. All its deps (incl. `shapely>=2.0`, now a hard requirement) are already in the `feather` env.
- Capability is **probed at runtime**, never inferred from the version: `DiagnosticBase._conservative_available()` inspects the `method` Literal on `nr.RegridInterpolator`. Result cached on `DiagnosticBase` (not `cls`, or every subclass gets its own copy). Missing support → warn + fall back to `nereus.method`.
- `feather/data/variables.py:is_flux_variable()` classifies by registry `group` (`precipitation`, `surface_fluxes`, `radiation`) plus `_EXTRA_FLUX_VARS` (`evspsbl`, `prc`, `prsn`, `hfds`). Group-based so new flux variables are picked up automatically. Covers `pr`, `hfss`, `hfls`, `rsds`, `rlds`, `rss`, `rls`, `rsscs`, `rlscs`, `rst`, `rlt`, `rstcs`, `rltcs` — and nothing else.
- `DiagnosticBase._regrid_method_for(var, n_source=None, *, is_flux=None, resolution=None, default=None)` picks the method. **`default=` is not cosmetic**: the model and obs regrids historically passed no `method=` at all, i.e. nearest, and `nereus.method` was documented as governing benchmark regridding only. Those 13 call sites must pass `default="nearest"`. Routing them through `nereus.method` instead switches every non-flux variable to Delaunay interpolation, which cannot close the 0/360 longitude seam and leaves a one-cell NaN stripe rendering as a white line down the prime meridian (seen in clt/psl/uas/vas bias maps; `_regrid_to_target` avoids it for benchmarks by converting to −180..180 first, which the model/obs path does not do). `is_flux=True` forces it where the field is keyed by a derived-quantity name instead of a CMOR variable (`radiation_budget` uses `dq_key`).
- Wired into the **regrid** call sites of `global_biases`, `precipitation_mswep`, `added_value`, `global_trends`, `climate_variability`, `radiation_budget`. **Plotting** call sites (`plot_combined_map`/`plot_combined_bias_map`, which pass `method=` to `nr.plot` for display rasterisation) deliberately keep `self._regrid_method` — conservative there is meaningless and slow.
- Config: `nereus.conservative_fluxes` (default `true`) and `nereus.conservative_max_points` (default 2,000,000). Building conservative weights needs a spherical Voronoi tessellation + polygon overlaps and is far costlier than a KD-tree.
- `conservative_max_points` budgets **source + target together** (pass `resolution=` at call sites so the target side is counted). Per-dimension limits cannot distinguish 6.5M→1M (affordable) from 6.5M→6.5M (not); the sum can. Over budget → warn + fall back to `nereus.method`.
- **Measured cost** (onto a 0.25° target = 1,036,800 cells, one core): there is a large fixed cost set by the *target* tessellation, plus a source term.

  | source pts | weight build | apply |
  |---|---|---|
  | 4,050 | 220 s | 0.07 s |
  | 16,200 | 258 s | 0.01 s |
  | 64,800 | 333 s | 0.01 s |
  | 259,200 | 497 s | 0.01 s |
  | 1,039,682 | **905 s (15 min)** | 0.01 s |
  | 6,480,000 (MSWEP 0.1°) | **3,073 s (51 min)**, peak RSS **13.6 GB** | 0.18 s |

  Applying cached weights is free (~0.01 s), so the cost is one-off **per source grid** and amortises across every variable, season and period. This is what makes the per-grid `_interp_cache` load-bearing rather than just an optimisation. The 13.6 GB peak is in the *main* process (not a dask worker), so size the job's memory accordingly — `dask.memory_limit` does not bound it.
- **`conservative_max_points` must clear the obs grid, not just the models.** MSWEP is 0.1° = **6,480,000 points**; with the 2M default the MSWEP→0.25° *coarsening* — the step that most needs conserving — silently falls back to linear while the near-identity 0.25°→0.25° model regrid gets conservative, i.e. exactly backwards. `configs/eerie_10_mems_cmip6.yaml` therefore sets `conservative_max_points: 8000000`.
- Still excluded by the budget: anything onto a **0.1° common grid** (6.48M target cells alone) and **DestinE nside=1024 sources** (12.6M points). So DestinE precipitation uses `linear`. Raise the limit to override, but measure that grid first — extrapolating from smaller grids understates the fixed target cost badly (a 4,050-point source still costs 220 s onto a 0.25° target).
- `added_value` evaluates `pr` against MSWEP, so it honours `nereus.precip_resolution` too. Without that its target would be the MSWEP native 0.1° — a 6.48M→6.48M conservative build, far beyond the measured 51 min / 13.6 GB case.
- `climate_variability` remaps a *standard deviation* field. Area-conservative is the correct area-averaging operator for it, but "conservation" there is not budget conservation in the physical sense.
- Not converted: `precip_obs_comparison` coarsens MSWEP 0.1° → ERA5 0.25° with `xr.DataArray.interp` (bilinear), a separate mechanism from nereus. Still a candidate.
- **Pole-inclusive grids break conservative remapping** without a workaround. A regular lat/lon grid spanning −90→90 collapses every longitude to one point at each pole, handing `scipy.spatial.SphericalVoronoi` 1440 duplicate generators per pole: `ValueError: … Duplicate generators present`. EERIE CMOR, the ICON kerchunk stores and ERA5 are all 721×1440 spanning ±90, so this hits essentially every model and obs grid (MSWEP, at −89.95→89.95, is a rare exception). `feather/util/regrid.py:regrid()` is a drop-in for `nr.regrid` that collapses coincident source points first and averages data over each group. **The merge must use scipy's own threshold, not exact equality**: `SphericalVoronoi` rejects any pair within `threshold * radius` (default 1e-6 ≈ 6.4 m on Earth), so a curvilinear CMIP6 grid with pole points a nanodegree apart passes exact matching and still trips scipy. Points within `_MERGE_RADIUS` are grouped transitively via `cKDTree.query_pairs` + `connected_components`, which guarantees no surviving pair is within the threshold. Cost is ~1 s at 1M points, ~6 s at 6.5M — negligible beside the weight build (`DedupedInterpolator` does the collapse on each call, so cached interpolators keep taking full-length arrays). It delegates unchanged for every non-conservative method, and is used at all 23 regrid call sites in the six flux diagnostics. This is a consumer-side workaround; the durable fix is for nereus to deduplicate generators itself.
- Beware when benchmarking: `linspace(-89.75, 89.75)` avoids the poles and will not reproduce the failure — the real grids include them.
- **The general (non-pole) merge is insurance, not dead code.** A scan of all 329 unique benchmark grids found coincident points away from the poles on **82 grids across 30 models** — every one an unstructured/curvilinear ocean grid (Ofx 23, Omon 31, SImon 28; 24-13,088 points each, median 1,888), the tripolar/ORCA fold. **Zero rectilinear atmosphere grids** were flagged. Since every flux variable feather currently evaluates is `Amon` (rectilinear), those ocean grids are not on the conservative path today — but they would be the moment an ocean flux such as `hfds` is evaluated. Upstream's `_split_pole_cell` handles poles only, so this merge is what would cover them.
- 13 CMIP6 `SImon` grids publish lat/lon as the netCDF fill value (9.97e36). `cKDTree.query_pairs` on those returns hundreds of millions of "coincident" pairs and exhausts memory, so `dedupe_points` skips any grid with non-finite or out-of-range coordinates and warns.
- `nereus.conservative_fluxes` accepts `true` (default), `false`, or **`require`** — the last turns the silent fallback into a `RuntimeError`. Worth setting for production runs: the capability cannot be read from `nereus.__version__` (upstream did not bump it), so a stale environment yields *different numbers* rather than an obvious failure.
- 69 dedicated tests in `tests/test_conservative_regrid.py`, 27 in `tests/test_regrid_dedupe.py`

### Precipitation common-grid resolution
- `precipitation_mswep` historically built its common grid at the MSWEP native 0.1°, forcing every model to be *refined* onto it regardless of model resolution.
- `nereus.precip_resolution` now sets it; unset → obs native (original behaviour). `FeatherConfig.get_precip_resolution(default)`.
- **EERIE configs use 0.25°** (models are 0.25°, so this compares like with like and coarsens MSWEP conservatively rather than refining models). **DestinE configs use 0.1°** (runs are ~5 km, finer than the obs).
- Note this is deliberately *not* `nereus.resolution` — every config declares that as 0.25, so it cannot distinguish the two cases.

### Native Gaussian grids, box coarsening, original-grid figures
- **Grid type `gaussian`** (`grids: {sfc: gaussian}`): one lon/lat per cell like HEALPix (dim `values`, coords `latitude`/`longitude`) but not equal-area. Global/zonal means and the precipitation PDF use `util/spatial.py:row_area_weights()`. In diagnostics test `grid_type == "latlon"` (needs a meshgrid) or `!= "latlon"` (point list), **not** `"healpix"`. Supported by the atmosphere diagnostics (`global_biases`, `global_trends`, `climate_variability`, `temperature_berkeley`, `precipitation_mswep`, `radiation_budget`, `timeseries`, `seasonal_cycle`, `added_value`); the ocean/sea-ice ones still know HEALPix and lat/lon only.
- `KerchunkParquetLoader` then reads `atmos/native/2D_monthly_native_atmos_avg.parq` lazily (TCo1279, 6,599,680 cells; 480 months = 12 GB). Monthly means only: daily tables and `tasmin`/`tasmax` raise `KeyError`; pressure levels and ocean stay on gr025.
- **EERIE IFS-FESOM2-SR native output**: atmosphere for r2/r3 only. The r1 native atmosphere stores under `kerchunks_pp_batched` still exist but their source files (`/work/kd0956/transfer/IFS-FESOM2/…/atmos_native_2D_*_avg`) are deleted (2026-12). r1 native ocean covers 1950–1969; r2/r3 have none.
- **`nereus.coarsen: box`** (default `point` = old behaviour): sources with ≥ 2× the points of the target are averaged over each target cell (`util/regrid.py:BoxInterpolator`, method name `"box"` out of `_regrid_method_for`, for flux and non-flux variables). 1–2 s for 6.6–12.6 M points. Approximately conservative (points assigned by centre): global-mean `tas` changes by < 0.001 K. Cells without a point (poles) take the nearest one; < 50 % valid points → NaN. 0.25° sources are unaffected. Also used by the ocean: evaluated models in `diag/ocean_bias.py` (the bias NetCDFs behind the ocean Added Value), the bias maps of `ocean_sst` (models and ESA-CCI) and `sea_ice`, and the trend maps and Taylor diagram of `sst_hadisst` (the Taylor diagram works on HadISST's 1° grid, so 0.25° models are averaged there too). Maps of a single dataset drawn directly on the page (`nr.plot`) are not affected.
- **Mixed DestinE + CMOR configs**: set `data_source.type: cmor`; `_DestinECatalogAdapter._to_cmor()` negates DestinE `hfss`/`hfls` and converts `tos`/`thetao` to °C, because the diagnostics take one convention per config. With `destine_catalog` as the default nothing is converted (`ifs_fesom_combined.yaml`).
- **`project.native_maps`** (`diag/_native_maps.py`, off by default): `global_biases` adds `{var}_{period}_native_combined` (global) and `_native_regions` (zooms) with every dataset on its own grid; each display pixel shows the nearest source point. Sorted ahead of the bias maps on the website (`SiteGenerator._figure_sort_key`).
- Tests: `tests/test_native_grids.py`.

### Per-grid interpolator cache
- When models have different grid sizes (e.g., nside=1024 vs nside=128, or different lat/lon resolutions), each grid needs its own nereus interpolator
- `_interp_cache: dict[int, Any]` caches interpolators keyed by `n_src` (number of source points)
- Applied across 7 bias-map diagnostics: global_biases, global_trends, climate_variability, ocean_en4, precipitation_mswep, radiation_budget, temperature_berkeley
- Essential for multi-resolution evaluations via `CompositeModelLoader`

### Pipeline runner
- `feather` CLI command registered via `[project.scripts]` in `pyproject.toml`
- Also available as `python -m feather`
- 4-stage pipeline: `diagnostics → analyze → report → website`
- Each step independently runnable via `--steps`; default is `all`
- `--cmip6-individual` flag plots individual CMIP6 model lines/biases + MMM (passed only to diagnostics that accept it via `inspect.signature()`; supported by `GlobalBiases`, `SeasonalCycleDiag`, `TimeseriesDiag`, `RadiationBudget`, `SeaIceDiag`, `OceanSST`, `OceanEN4`)
- `--no-llm` flag generates a figures-only website without LLM content: skips the `analyze` step entirely and suppresses synthesis boxes, analysis panels, headline findings, and AI Analysis badges in the HTML output. Metadata tables remain visible. Useful for quick dashboards without running LLM analysis.
- Website step options (CLI flag / `website.*` config key): `--site-extra-output DIR…` / `extra_outputs` merges figures + analyses from further output dirs (first source wins on a duplicate diagnostic name); `--disclaimer FILE` / `disclaimer_file` renders a Markdown subset (`#`, `##`, `- `, `**`, `*`, backticks; all else escaped) in full at the top of the overview and as a banner on every diagnostic page (`configs/disclaimers/eerie_10_mems.md`); `--site-title`/`--site-subtitle` override `website.title`/`subtitle`; `--site-dir DIR` / `site_dir` writes the site elsewhere than `OUTPUT/site` (refuses to wipe a non-empty dir without `index.html`)
- **Private paths hidden on the website** (`feather/website/paths.py`, `PathRedactor`): provenance Inputs used to print ~6,600 Levante paths (colleagues' `/work/<project>/<user>` dirs). Paths under `/work`, `/pool`, `/scratch`, `/home` (`website.private_path_roots`) are shown as `<alias label>/<rest>` for a prefix in `website.path_aliases` (mapping, or a YAML file, relative paths also tried under `$FEATHER_ROOT` (`/opt/feather` in the image) — EERIE configs use `configs/website_path_aliases_levante.yaml`, shared archive dirs only, never personal ones), else as `…/<last component>`. Two layers: the `public_path` Jinja filter on the Inputs/events-file fields, and a pass over each rendered page for paths in free text (errors, method notes, LLM analyses; logged as a warning, or `PrivatePathError` with `website.strict_paths: true`). `website.show_paths: true` disables it for internal sites. Sidecars, provenance JSONs and `feather verify` keep the full paths. Tests: `tests/test_website_paths.py`.
- `run_pipeline()` returns summary dict: `{"figures": N, "analyses": N, ...}`
- All `scripts/` files are legacy thin wrappers delegating to `feather.cli:main()`

### Test fixtures
- `synth_healpix` in `conftest.py`: nside=8, 768 cells, 12 timesteps, temperature gradient pole→equator
- `synth_obs` in `conftest.py`: 5° regular lat/lon grid, matching temperature field
- `synth_cmip6` in `conftest.py`: 5° lat/lon grid, 12 timesteps, `tas` + `areacella`
- `MockCMIP6Loader` in `conftest.py`: follows real CMIP6Loader API with synthetic data
- Registry tests use `autouse` fixture to save/restore `_REGISTRY` global state

## Dependencies

Core: xarray, dask, distributed, numpy, scipy, matplotlib, cartopy, intake, intake-xarray, healpy, nereus, regionmask (AR6 regions; pulls geopandas + rasterio), pyyaml, netcdf4, zarr, cmocean, nbformat, pydantic, google-generativeai, openai, jinja2

Dev: pytest, pytest-cov

## Reference implementation

The existing climate diagnostics pipeline (more complex, climate change focus) is at:
`/home/a/a270088/PYTHON/DestinE/phase2/climate_change_analysis/climate_diagnostics/`

Useful modules to reference:
- `climate_diag/llm_analysis/` — LLM analysis with Gemini (schemas, prompts, analyzer)
- `climate_diag/website/` — static HTML dashboard (Jinja2 templates, dark-theme CSS)
- `climate_diag/plot_helpers.py` — multi-model map panels, envelope plots
- `climate_diag/cmip6_loader.py` — CMIP6 data loading with calendar normalization
- `climate_diag/cmip6_variables.py` — 25-variable CMIP6↔DestinE mapping
