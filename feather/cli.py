# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Command-line interface for the feather pipeline.

Entry points::

    feather --steps report -v                     # installed console script
    python -m feather --steps analyze report -v   # module invocation
    feather provenance --figure global_biases/tas_annual_bias  # inspect
    feather verify --config configs/eerie.yaml    # check against provenance
"""

import argparse
import logging
import sys

from feather.config import FeatherConfig
from feather.run import run_pipeline


def main(argv: list[str] | None = None):
    """Main CLI entry point for the feather pipeline."""
    args_in = sys.argv[1:] if argv is None else list(argv)
    if args_in and args_in[0] == "provenance":
        from feather.provenance_cli import main as provenance_main

        return provenance_main(args_in[1:])
    if args_in and args_in[0] == "verify":
        from feather.verify import main as verify_main

        return verify_main(args_in[1:])

    parser = argparse.ArgumentParser(
        prog="feather",
        description="Feather — climate model evaluation pipeline "
                    "(diagnostics → analyze → report → website)",
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to config YAML (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["all"],
        choices=["all", "diagnostics", "analyze", "report", "website"],
        help="Pipeline steps to run (default: all)",
    )
    parser.add_argument(
        "--diagnostics",
        nargs="+",
        default=None,
        help="Only run these diagnostics (default: all registered)",
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        default=None,
        help="Only run diagnostics using these variables",
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help="Model experiment key (default: from config, or baseline_hist)",
    )
    parser.add_argument(
        "--period",
        nargs=2,
        default=None,
        metavar=("START", "END"),
        help="Time period (default: from config, or 1990 2014)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory (overrides config)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Vertex AI API key for the analyze step",
    )
    parser.add_argument(
        "--gcp-project",
        default=None,
        help="Google Cloud project for the analyze step: Gemini via Vertex "
             "AI, billed to the project, authenticated with Application "
             "Default Credentials (no API key). Overrides "
             "llm.figure_analysis.gcp_project and FEATHER_GCP_PROJECT.",
    )
    parser.add_argument(
        "--gemini-model",
        default=None,
        help="Gemini model for the analyze step (overrides "
             "llm.figure_analysis.model)",
    )
    parser.add_argument(
        "--vertex-location",
        default=None,
        help="Vertex AI location for --gcp-project (default: global)",
    )
    parser.add_argument(
        "--openai-api-key",
        default=None,
        help="OpenAI API key for the report step",
    )
    parser.add_argument(
        "--cmip6-individual",
        action="store_true",
        help="Plot individual CMIP6 model biases (plus MMM) instead of MMM only",
    )
    parser.add_argument(
        "--added-value-regions",
        nargs="*",
        default=None,
        metavar="SET",
        choices=["cordex14", "ar6"],
        help="Compute and plot per-region Added Value (added_value "
             "diagnostic). Off by default: only the global-domain Added "
             "Value figures are produced. Pass the flag bare for the "
             "CORDEX-14 bar charts (the original behaviour), or name the "
             "sets: 'cordex14', 'ar6' (58 IPCC AR6 / Iturbide et al. 2020 "
             "reference regions -> gridded AV maps + region x member "
             "tables). The 'ar6' set reads the bias NetCDFs written by "
             "global_biases / precipitation_mswep, so run those with "
             "--save-netcdf first.",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=None,
        help="Only use these benchmark ensembles by name (e.g. CMIP6 "
             "HighResMIP); default: all enabled in the config",
    )
    parser.add_argument(
        "--save-netcdf",
        action="store_true",
        help="Also write per-source diagnostic NetCDF files (obs, models, "
             "CMIP6/HighResMIP MMM) under {output}/netcdf/{diag}/; filenames "
             "include the analysis period. Skips files already present. "
             "Supported by global_biases, temperature_berkeley, "
             "precipitation_mswep, global_trends, climate_variability, "
             "ocean_sst, ocean_en4, radiation_budget, sea_ice, timeseries, "
             "seasonal_cycle, and teleconnections. (The obs-comparison and "
             "extremes/classification diagnostics write NetCDF unconditionally.)",
    )
    parser.add_argument(
        "--individual-netcdf-only",
        action="store_true",
        help="Export NetCDF for each individual CMIP6/HighResMIP benchmark "
             "member (regridded climatology + bias, one file per period under "
             "{output}/netcdf/{diag}/{var}_{period}_individual_*.nc) WITHOUT "
             "rendering any figures. Implies --save-netcdf. Supported by the "
             "bias-map diagnostics global_biases, temperature_berkeley, and "
             "precipitation_mswep.",
    )
    parser.add_argument(
        "--ensemble-only",
        action="store_true",
        help="Plot ONLY the ensemble bias-summary figures "
             "({var}_{period}_ens_bias_combined: obs + ensemble median/mean + "
             "benchmark MMM(s) with member counts; with project.ensemble_mode: "
             "per_family, {var}_{period}_family_mean_bias_combined instead) "
             "and skip the per-model bias maps and all other figure groups. "
             "Supported by the bias-map diagnostics temperature_berkeley and "
             "precipitation_mswep.",
    )
    parser.add_argument(
        "--replot-from-netcdf",
        action="store_true",
        help="Rebuild figures from previously saved per-source NetCDF "
             "({output}/netcdf/{diag}/) instead of recomputing from source "
             "data. Cheap enough for a login node. Supported by the "
             "timeseries, temperature_berkeley, and precipitation_mswep "
             "diagnostics (main + envelope + anomaly time-series figures).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Generate website without LLM analysis (figures only)",
    )
    parser.add_argument(
        "--site-extra-output",
        nargs="+",
        default=None,
        metavar="DIR",
        help="Website step: further feather output directories whose "
             "figures and analyses are merged into the site (default: "
             "website.extra_outputs in the config)",
    )
    parser.add_argument(
        "--disclaimer",
        default=None,
        metavar="FILE",
        help="Website step: Markdown file shown in full on the overview "
             "page and as a banner on every diagnostic page (default: "
             "website.disclaimer_file in the config)",
    )
    parser.add_argument(
        "--site-dir",
        default=None,
        metavar="DIR",
        help="Website step: where to write the site (default: "
             "website.site_dir in the config, else OUTPUT/site)",
    )
    parser.add_argument(
        "--site-title",
        default=None,
        help="Website step: site title (overrides website.title)",
    )
    parser.add_argument(
        "--site-subtitle",
        default=None,
        help="Website step: site subtitle (overrides website.subtitle)",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-run steps even if output already exists",
    )
    parser.add_argument(
        "--compile-pdf",
        action="store_true",
        help="Compile LaTeX report to PDF (requires pdflatex)",
    )
    parser.add_argument(
        "--provenance-hash",
        default="stat",
        choices=["none", "stat", "content"],
        help="How input files are fingerprinted in the provenance record: "
             "'stat' (default) hashes path+size+mtime, 'content' hashes the "
             "bytes, 'none' records paths only",
    )
    parser.add_argument(
        "--provenance-hash-obs",
        default=None,
        choices=["none", "stat", "content"],
        help="Fingerprint policy for observation inputs (default: same as "
             "--provenance-hash). 'content' is affordable for most obs files "
             "and detects a dataset swapped in place",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v for INFO, -vv for DEBUG)",
    )
    args = parser.parse_args(argv)

    if args.verbose >= 2:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s %(name)s %(levelname)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    elif args.verbose >= 1:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )

    # Allow comma-separated values (e.g. --diagnostics ocean_sst,ocean_en4)
    def _split_csv(items):
        if items is None:
            return None
        out = []
        for item in items:
            out.extend(item.split(","))
        return out

    args.diagnostics = _split_csv(args.diagnostics)
    args.variables = _split_csv(args.variables)
    args.benchmarks = _split_csv(args.benchmarks)
    args.steps = [s for item in args.steps for s in item.split(",")]

    cfg = FeatherConfig.from_yaml(args.config)
    if args.gcp_project or args.vertex_location or args.gemini_model:
        fa = cfg.llm.setdefault("figure_analysis", {})
        if args.gemini_model:
            fa["model"] = args.gemini_model
        if args.gcp_project:
            fa["gcp_project"] = args.gcp_project
        if args.vertex_location:
            fa["vertex_location"] = args.vertex_location
    if args.output:
        cfg.output_dir = args.output
    if args.site_title:
        cfg.website["title"] = args.site_title
    if args.site_subtitle:
        cfg.website["subtitle"] = args.site_subtitle

    # Derive experiment and period from config if not set on CLI
    experiment = args.experiment or cfg.get_experiment()
    period = tuple(args.period) if args.period else cfg.get_period()

    project_name = cfg.project.get("name", "DestinE")
    print(f"Project:     {project_name}")
    print(f"Config:      {args.config}")
    print(f"Output:      {cfg.output_dir}")
    print(f"Steps:       {args.steps}")
    print(f"Diagnostics: {args.diagnostics or 'all'}")
    print()

    from feather.export.openai_client import OpenAIFatalError

    try:
        result = run_pipeline(
            cfg,
            steps=args.steps,
            diagnostics=args.diagnostics,
            variables=args.variables,
            experiment=experiment,
            period=period,
            api_key=args.api_key,
            openai_api_key=args.openai_api_key,
            skip_existing=not args.no_skip_existing,
            compile_pdf=args.compile_pdf,
            cmip6_individual=args.cmip6_individual,
            added_value_regions=args.added_value_regions,
            benchmarks=args.benchmarks,
            save_netcdf=args.save_netcdf,
            individual_netcdf_only=args.individual_netcdf_only,
            ensemble_only=args.ensemble_only,
            replot_from_netcdf=args.replot_from_netcdf,
            no_llm=args.no_llm,
            site_extra_outputs=args.site_extra_output,
            disclaimer=args.disclaimer,
            site_dir=args.site_dir,
            provenance_hash=args.provenance_hash,
            provenance_hash_obs=args.provenance_hash_obs,
        )
    except OpenAIFatalError as exc:
        print(f"\nReport step aborted: {exc}", file=sys.stderr)
        sys.exit(1)

    print()
    print("Pipeline complete:")
    print(f"  Figures:   {result['figures']}")
    print(f"  Analyses:  {result['analyses']}")
    print(f"  Syntheses: {result['syntheses']}")
    if result["report"]:
        print(f"  Report:    {result['report']}")
    if result["site_dir"]:
        print(f"  Site:      {result['site_dir']}")
