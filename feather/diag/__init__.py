# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Diagnostics modules.

Core infrastructure:
- :mod:`~feather.diag.figure_meta` — figure metadata sidecar system
- :mod:`~feather.diag.base` — :class:`DiagnosticBase` abstract base class
- :mod:`~feather.diag.registry` — ``@register`` decorator and discovery

Diagnostics (19 registered):
- :mod:`~feather.diag.global_biases` — climatology bias maps (18 variables)
- :mod:`~feather.diag.timeseries` — global-mean time series
- :mod:`~feather.diag.seasonal_cycle` — monthly climatological cycle
- :mod:`~feather.diag.global_trends` — per-grid-point linear trends
- :mod:`~feather.diag.climate_variability` — STD of deseasonalised, detrended fields
- :mod:`~feather.diag.radiation_budget` — radiation budget analysis vs CERES EBAF
- :mod:`~feather.diag.sea_ice` — sea ice evaluation vs OSI-SAF + PIOMAS/GIOMAS
- :mod:`~feather.diag.ocean_sst` — ocean SST evaluation vs ESA-CCI
- :mod:`~feather.diag.ocean_en4` — ocean 3D T/S evaluation vs EN4 v4.2.2
- :mod:`~feather.diag.precipitation_mswep` — precipitation evaluation vs MSWEP v2.8
- :mod:`~feather.diag.temperature_berkeley` — temperature evaluation vs Berkeley Earth
- :mod:`~feather.diag.teleconnections` — climate variability modes (ENSO, NAO, SAM, AO, IOD, PDO, QBO)
- :mod:`~feather.diag.obs_comparison` — ERA5 vs Berkeley Earth trends and biases
- :mod:`~feather.diag.precip_obs_comparison` — ERA5 vs MSWEP precipitation trends and biases
- :mod:`~feather.diag.tropical_nights` — Tropical Nights Index (TN > 20 °C, daily tasmin)
- :mod:`~feather.diag.heatwave` — Heatwave Indices (TX90: HWN, HWF, HWD, HWM, HWA)
- :mod:`~feather.diag.tropical_nights_change` — Tropical Nights climate change signal (SSP2-4.5)
- :mod:`~feather.diag.heatwave_change` — Heatwave climate change signal (Perkins & Alexander 2013, SSP2-4.5)
- :mod:`~feather.diag.precip_extremes` — ETCCDI daily precipitation extremes, present day + SSP2-4.5 change
- :mod:`~feather.diag.temp_extremes_indices` — ETCCDI daily temperature extremes (land), present day + SSP2-4.5 change
- :mod:`~feather.diag.marine_heatwaves` — Hobday marine heatwaves in daily SST vs OISST/ERA5 and daily CMIP6
- :mod:`~feather.diag.marine_heatwaves_subsurface` — the same on the model levels of daily thetao, shallow (≤ 50 m) vs deep events
- :mod:`~feather.diag.ssh_variability` — SSH mean and standard deviation (raw, anomaly, high-pass) vs AVISO, daily and monthly with CMIP6
"""

from feather.diag.base import DiagnosticBase
from feather.diag.figure_meta import build_metadata, save_figure_with_metadata
from feather.diag.registry import get_diagnostic, list_diagnostics, register

# Import diagnostics so @register decorators execute.
import feather.diag.global_biases  # noqa: F401
import feather.diag.timeseries  # noqa: F401
import feather.diag.seasonal_cycle  # noqa: F401
import feather.diag.radiation_budget  # noqa: F401
import feather.diag.sea_ice  # noqa: F401
import feather.diag.ocean_sst  # noqa: F401
import feather.diag.sst_hadisst  # noqa: F401
import feather.diag.ocean_en4  # noqa: F401
import feather.diag.global_trends  # noqa: F401
import feather.diag.climate_variability  # noqa: F401
import feather.diag.precipitation_mswep  # noqa: F401
import feather.diag.temperature_berkeley  # noqa: F401
import feather.diag.teleconnections  # noqa: F401
import feather.diag.obs_comparison  # noqa: F401
import feather.diag.precip_obs_comparison  # noqa: F401

import feather.diag.added_value  # noqa: F401
import feather.diag.tropical_nights  # noqa: F401
import feather.diag.heatwave  # noqa: F401
import feather.diag.heatwave_hotspots  # noqa: F401
import feather.diag.heatwave_hotspots_change  # noqa: F401
import feather.diag.tropical_nights_change  # noqa: F401
import feather.diag.heatwave_change  # noqa: F401
import feather.diag.temp_extremes_change  # noqa: F401
import feather.diag.precip_extremes  # noqa: F401
import feather.diag.temp_extremes_indices  # noqa: F401
import feather.diag.marine_heatwaves  # noqa: F401
import feather.diag.marine_heatwaves_subsurface  # noqa: F401
import feather.diag.ssh_variability  # noqa: F401
import feather.diag.climate_classification  # noqa: F401
import feather.diag.climate_shifts  # noqa: F401
import feather.diag.cloud_obs_comparison  # noqa: F401
import feather.diag.temp_extremes_obs_comparison  # noqa: F401
