#!/bin/bash
# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
# ─────────────────────────────────────────────────────────────────────────────
# Derive the ERA5 surface altitude (CMOR orog, m) from the invariant ERA5
# surface geopotential (code 129, m2 s-2) and write it into the ERA5 CMOR fx
# tree next to sftlf.  Used by heatwave_hotspots for elevation-filtered
# regions (`min_elev`).
#
# Source : /pool/data/ERA5/E5/sf/an/IV/129/E5sf00_IV_INVARIANT_129.grb
# Output : $OUT/CMOR/ECMWF/ERA5/era5/r1i1p1f1/fx/orog/gr/v1/
#              orog_fx_ERA5_era5_r1i1p1f1_gr.nc   (regular 0.25°, m)
#
# Conservative remap (cell-mean altitude), like sftlf.  The reduced-Gaussian
# source has no cell corners, hence setgridtype,regular first.  ERA5's
# orography is already smooth: Kilimanjaro is ~2100 m at 0.25°.
#
# Single invariant field → light enough for a login node.
# Usage:  bash scripts/era5_derive_orog.sh
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
module load cdo 2>/dev/null || true

SRC=/pool/data/ERA5/E5/sf/an/IV/129/E5sf00_IV_INVARIANT_129.grb
OUT=/work/bm1344/AWI/OBS/era5_derived
GRID=r1440x721
FXDIR=$OUT/CMOR/ECMWF/ERA5/era5/r1i1p1f1/fx/orog/gr/v1
FILE=$FXDIR/orog_fx_ERA5_era5_r1i1p1f1_gr.nc

mkdir -p "$FXDIR"
cdo -s -f nc4 -setattribute,orog@units=m,orog@standard_name=surface_altitude \
    -setname,orog -divc,9.80665 -remapcon,"$GRID" -setgridtype,regular \
    "$SRC" "$FILE"

echo "Orography written:"
ls -la "$FILE"
