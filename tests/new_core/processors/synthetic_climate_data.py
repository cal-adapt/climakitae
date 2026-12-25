"""Synthetic climate datasets shared by the processor tests."""

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr


class TestDataFactory:
    """Factory for creating consistent test data."""

    @staticmethod
    def create_climate_dataset(
        variables=["tasmax"],
        time_periods=365,
        lat_points=5,
        lon_points=5,
        start_date="2020-01-01",
        frequency="d",
        with_dask=False,
        **kwargs,
    ) -> xr.DataArray:
        """Create standardized test dataset.

        Parameters
        ----------
        variables : list
            List of variable names to include
        time_periods : int
            Number of time periods
        lat_points : int
            Number of latitude points
        lon_points : int
            Number of longitude points
        start_date : str
            Start date for time dimension
        frequency : str
            Frequency for time dimension
        with_dask : bool
            Whether to create dask-backed data
        **kwargs : dict
            Additional attributes

        Returns
        -------
        xr.DataArray
            Test climate dataset
        """
        # Create realistic temperature data with seasonal cycle
        time = pd.date_range(start_date, periods=time_periods, freq=frequency)
        lat = np.linspace(32, 42, lat_points)
        lon = np.linspace(-124, -114, lon_points)

        # Create temperature data with realistic range and seasonal variation
        base_temp = 20 + 10 * np.sin(2 * np.pi * np.arange(time_periods) / 365)
        spatial_variation = np.random.normal(0, 2, (lat_points, lon_points))

        if with_dask:
            data_array = da.zeros((time_periods, lat_points, lon_points))
            for i in range(time_periods):
                noise = np.random.normal(0, 1, (lat_points, lon_points))
                data_array[i] = base_temp[i] + spatial_variation + noise
        else:
            data_array = np.zeros((time_periods, lat_points, lon_points))
            for i in range(time_periods):
                noise = np.random.normal(0, 1, (lat_points, lon_points))
                data_array[i] = base_temp[i] + spatial_variation + noise

        da_series = xr.DataArray(
            data_array,
            coords={"time": time, "lat": lat, "lon": lon},
            dims=["time", "lat", "lon"],
            name=variables[0],
            attrs={"units": "K", "long_name": f"{variables[0]} data", **kwargs},
        )

        # Set frequency attribute based on input frequency
        if frequency == "h":
            da_series.attrs["frequency"] = "1hr"
        elif frequency == "1hr" or frequency == "hourly":
            da_series.attrs["frequency"] = "hourly"

        return da_series

    @staticmethod
    def create_timeseries_dataset(
        time_periods=365,
        start_date="2020-01-01",
        frequency="D",
        with_dask=False,
        **kwargs,
    ) -> xr.DataArray:
        """Create standardized test timeseries dataset."""
        time = pd.date_range(start_date, periods=time_periods, freq=frequency)

        # Create realistic temperature timeseries with seasonal cycle
        base_temp = 20 + 10 * np.sin(2 * np.pi * np.arange(time_periods) / 365)
        noise = np.random.normal(0, 2, time_periods)

        if with_dask:
            data_array = da.from_array(base_temp + noise)
        else:
            data_array = base_temp + noise

        return xr.DataArray(
            data_array,
            coords={"time": time},
            dims=["time"],
            name="temperature",
            attrs={"units": "K", "long_name": "temperature data", **kwargs},
        )
