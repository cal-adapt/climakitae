"""Fixtures shared by the processor test modules."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tests.new_core.processors.synthetic_climate_data import TestDataFactory


@pytest.fixture
def one_in_x_da_with_sim():
    """Create a DataArray with simulation dimension for 1-in-X testing.

    Returns
    -------
    xr.DataArray
        DataArray with dims (time, sim, lat, lon) containing random data
        suitable for extreme value analysis testing.
    """
    np.random.seed(42)
    n_time = 365 * 30  # 30 years of daily data
    n_sims = 4
    n_lat = 3
    n_lon = 3

    # Generate data with some realistic extreme value behavior
    data = np.random.gumbel(loc=20, scale=5, size=(n_time, n_sims, n_lat, n_lon))

    time_coords = pd.date_range("1990-01-01", periods=n_time, freq="D")
    sim_coords = [f"sim_{i}" for i in range(n_sims)]

    da = xr.DataArray(
        data,
        dims=["time", "sim", "lat", "lon"],
        coords={
            "time": time_coords,
            "sim": sim_coords,
            "lat": np.linspace(32, 42, n_lat),
            "lon": np.linspace(-124, -114, n_lon),
        },
        name="temperature",
        attrs={"frequency": "day"},
    )
    return da


@pytest.fixture
def one_in_x_ds_with_sim(one_in_x_da_with_sim):
    """Create a Dataset with simulation dimension for 1-in-X testing.

    Returns
    -------
    xr.Dataset
        Dataset wrapping the DataArray fixture.
    """
    return xr.Dataset({"temperature": one_in_x_da_with_sim})


@pytest.fixture
def scenario_dict_with_historical():
    """Create a dictionary with SSP and historical scenarios.

    Returns
    -------
    Dict[str, xr.DataArray]
        Dictionary with scenario data for testing time domain extension.
    """
    # Create historical data (1980-2014)
    hist_data = TestDataFactory.create_climate_dataset(
        time_periods=365 * 35, start_date="1980-01-01"  # 35 years
    )
    hist_data.attrs.update(
        {"experiment": "historical", "source": "CMIP6", "institution": "Test"}
    )

    # Create SSP245 data (2015-2100)
    ssp245_data = TestDataFactory.create_climate_dataset(
        time_periods=365 * 86, start_date="2015-01-01"  # 86 years
    )
    ssp245_data.attrs.update(
        {"experiment": "ssp245", "source": "CMIP6", "institution": "Test"}
    )

    # Create SSP370 data (2015-2100)
    ssp370_data = TestDataFactory.create_climate_dataset(
        time_periods=365 * 86, start_date="2015-01-01"
    )
    ssp370_data.attrs.update(
        {"experiment": "ssp370", "source": "CMIP6", "institution": "Test"}
    )

    return {
        "model1_ssp245_r1i1p1f1": ssp245_data,
        "model1_ssp370_r1i1p1f1": ssp370_data,
        "model1_historical_r1i1p1f1": hist_data,
        "model2_ssp245_r1i1p1f1": ssp245_data.copy(),
        "model2_historical_r1i1p1f1": hist_data.copy(),
    }
