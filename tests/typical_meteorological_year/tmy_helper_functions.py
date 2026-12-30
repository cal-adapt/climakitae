"""
Helper functions for test_tmy.py as well as extreme_meteorological_year/test_shock_xmy.py
and extreme_meteorological_year/test_persistence_xmy.py
"""

import numpy as np
import pandas as pd
import xarray as xr


def _make_np_time_da(start: str, end: str, step: np.timedelta64) -> xr.DataArray:
    """Generate an hourly time series with no leap day timestamps in numpy datetime64 format."""
    start_dt = np.datetime64(start, "ns")
    end_dt = np.datetime64(end, "ns")
    values = np.arange(start_dt, end_dt, step, dtype="datetime64[ns]")
    test_array = xr.DataArray(values, dims=["time"], coords={"time": values})
    test_array = test_array.sel(
        time=~((test_array.time.dt.month == 2) & (test_array.time.dt.day == 29))
    )
    return test_array


def _expected_non_leap_hours(start_year: int, end_year: int) -> pd.DatetimeIndex:
    """Return an hourly reference year with no hours during leap day."""
    idx = pd.date_range(
        start=f"{start_year}-01-01 00:00:00",
        end=f"{end_year}-12-31 23:00:00",
        freq="h",
    )
    return idx[~((idx.month == 2) & (idx.day == 29))]
