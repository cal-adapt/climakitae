"""
Helper functions for test_tmy.py as well as extreme_meteorological_year/test_shock_xmy.py
and extreme_meteorological_year/test_persistence_xmy.py
"""

import numpy as np
import pandas as pd
import xarray as xr


def _expected_non_leap_hours(start_year: int, end_year: int) -> pd.DatetimeIndex:
    """Return an hourly reference year with no hours during leap day."""
    idx = pd.date_range(
        start=f"{start_year}-01-01 00:00:00",
        end=f"{end_year}-12-31 23:00:00",
        freq="h",
    )
    return idx[~((idx.month == 2) & (idx.day == 29))]
