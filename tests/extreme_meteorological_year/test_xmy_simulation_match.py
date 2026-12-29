"""Shock and persistence XMY keep the exact simulations a warming-level query returns."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climakitae.core.constants import UNSET
from climakitae.explore.extreme_meteorological_year import persistence_XMY, shock_XMY
from climakitae.explore.typical_meteorological_year import TMY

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


# What a 4.0 °C query can return near the edge of a model's range: data, but
# none of it from the four simulations.
NO_CONFIGURED_SIMULATION = ["wrf_ucla_ec-earth3-veg_historical+ssp370_r1i1p1f1"]


@pytest.mark.parametrize("cls", [shock_XMY, persistence_XMY])
def test_warming_level_without_any_configured_simulation_raises(cls):
    with pytest.raises(ValueError, match="None of the simulations"):
        _fetch(_xmy(cls, 4.0), NO_CONFIGURED_SIMULATION)


HOURLY_VALUES = {
    "t2": 290.0,
    "q2": 0.005,
    "psfc": 101325.0,
    "u10": 3.0,
    "v10": 4.0,
    "swdnb": 200.0,
    "swddni": 150.0,
    "swddif": 50.0,
    "lwdnb": 300.0,
}


def _one_simulation_fetch(variable_id, table_id="1hr"):
    """What _fetch_raw_variable returns when a warming level leaves one simulation."""
    time = pd.date_range("2001-01-01", "2003-12-31 23:00", freq="1h")
    # a daily cycle, so that some hours stand out for persistence XMY
    values = HOURLY_VALUES.get(variable_id, 1.0) * (
        1 + 0.01 * np.sin(np.arange(len(time)) * 2 * np.pi / 24)
    )
    return xr.DataArray(
        values[:, None],
        dims=("time", "simulation"),
        coords={"time": time, "simulation": ["WRF_TaiESM1_r1i1p1f1"]},
        name=variable_id,
    )


def _loader(cls):
    if cls is TMY:
        return TMY(warming_level=2.0, latitude=33.56, longitude=-117.81)
    if cls is shock_XMY:
        return shock_XMY(
            extreme="hot", warming_level=2.0, latitude=33.56, longitude=-117.81
        )
    return persistence_XMY(0.9, warming_level=2.0, latitude=33.56, longitude=-117.81)


@pytest.mark.parametrize("cls", [TMY, shock_XMY, persistence_XMY])
def test_one_remaining_simulation_keeps_its_name_after_cleanup(cls):
    loader = _loader(cls)
    with patch.object(loader, "_fetch_raw_variable", side_effect=_one_simulation_fetch):
        loader.load_all_variables()

    for data in (loader.all_vars, loader._hourly_data):
        assert "simulation" in data.dims
        assert list(data.simulation.values) == ["WRF_TaiESM1_r1i1p1f1"]


def test_persistence_selected_hours_carry_the_one_remaining_simulation():
    xmy = _loader(persistence_XMY)
    with patch.object(xmy, "_fetch_raw_variable", side_effect=_one_simulation_fetch):
        xmy.load_all_variables()
    xmy.set_top_hours()

    assert set(xmy.top_hours["simulation"]) == {"WRF_TaiESM1_r1i1p1f1"}
