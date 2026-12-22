"""Shock and persistence XMY keep the exact simulations a warming-level query returns."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climakitae.core.constants import UNSET
from climakitae.explore.extreme_meteorological_year import persistence_XMY, shock_XMY

SIMULATIONS = [
    "WRF_EC-Earth3_r1i1p1f1",
    "WRF_MPI-ESM1-2-HR_r3i1p1f1",
    "WRF_TaiESM1_r1i1p1f1",
    "WRF_MIROC6_r1i1p1f1",
]


def _xmy(cls, warming_level):
    """An XMY object with only what _fetch_raw_variable reads."""
    xmy = cls.__new__(cls)
    xmy.warming_level = warming_level
    xmy.use_era5 = False
    xmy.simulations = list(SIMULATIONS)
    xmy.stn_lat, xmy.stn_lon = 33.56, -117.81
    xmy.start_year, xmy.end_year = 2001, 2001
    xmy._timezone_name = "UTC"
    return xmy


def _catalog_result(sims):
    """A ClimateData result for these simulations, each filled with its index."""
    time = pd.date_range("2001-01-01", periods=24, freq="h")
    values = np.repeat(np.arange(len(sims), dtype=float)[:, None], len(time), axis=1)
    return xr.DataArray(
        values, dims=("sim", "time"), coords={"sim": sims, "time": time}, name="t2"
    )


class _Query:
    """A ClimateData query whose every step returns itself, and get() the result."""

    def __init__(self, result):
        self._result = result

    def __getattr__(self, name):
        return lambda *args, **kwargs: self

    def get(self):
        return self._result


def _fetch(xmy, sims):
    query = _Query(_catalog_result(sims))
    with (
        patch(
            "climakitae.explore.extreme_meteorological_year.ClimateData",
            return_value=query,
        ),
        patch.object(type(xmy), "_get_utc_offset_hours", return_value=0),
    ):
        return xmy._fetch_raw_variable("t2")


# What a 4.0 °C query returns: MPI-ESM1-2-HR and MIROC6 have no window at that
# level, and EC-Earth3-Veg, which is not one of the four, comes first.
WARMING_LEVEL_4_RESULT = [
    "wrf_ucla_ec-earth3-veg_historical+ssp370_r1i1p1f1",
    "wrf_ucla_taiesm1_historical+ssp370_r1i1p1f1",
    "wrf_ucla_ec-earth3_historical+ssp370_r1i1p1f1",
]


@pytest.mark.parametrize("cls", [shock_XMY, persistence_XMY])
def test_warming_level_keeps_the_exact_simulations_it_returns(cls):
    data = _fetch(_xmy(cls, 4.0), WARMING_LEVEL_4_RESULT)

    assert list(data.simulation.values) == [
        "WRF_EC-Earth3_r1i1p1f1",
        "WRF_TaiESM1_r1i1p1f1",
    ]
    # EC-Earth3 is the exact simulation (index 2), never the -Veg look-alike (0)
    assert data.sel(simulation="WRF_EC-Earth3_r1i1p1f1").values[0] == 2
    assert data.sel(simulation="WRF_TaiESM1_r1i1p1f1").values[0] == 1


@pytest.mark.parametrize("cls", [shock_XMY, persistence_XMY])
def test_a_time_slice_query_still_needs_every_simulation(cls):
    with pytest.raises(ValueError, match="WRF_MPI-ESM1-2-HR_r3i1p1f1"):
        _fetch(_xmy(cls, UNSET), WARMING_LEVEL_4_RESULT)
