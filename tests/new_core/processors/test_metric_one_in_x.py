"""
Unit tests for the 1-in-X mode of the ``metric_calc`` processor.

``MetricCalc`` passes the ``one_in_x`` configuration to a ``ReturnPeriodFitter``.
These tests cover that delegation: ``execute``, ``update_context``, and
pickling for worker processes. Tests of the fitting itself are in
``test_one_in_x.py``.
"""

import pickle
import threading
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import xarray as xr

from climakitae.core.constants import _NEW_ATTRS_KEY
from climakitae.new_core.processors.metric_calc import MetricCalc


class TestMetricCalcOneInXWiring:
    """Test how MetricCalc holds its ReturnPeriodFitter."""

    def test_set_data_accessor(self):
        """Test set_data_accessor stores the catalog."""
        processor = MetricCalc({"metric": "mean"})
        mock_catalog = MagicMock()

        processor.set_data_accessor(mock_catalog)

        assert processor._catalog is mock_catalog

    def test_fitter_pickles_without_catalog(self):
        """Worker processes receive the fitter, not the unpicklable data catalog."""
        processor = MetricCalc(
            {"one_in_x": {"return_periods": [10], "bootstrap_seed": 1}}
        )
        processor._catalog = threading.Lock()

        restored = pickle.loads(pickle.dumps(processor.return_period_fitter))

        assert restored.bootstrap_seed == 1


class TestMetricCalcUpdateContextOneInX:
    """Test class for update_context method with 1-in-X configuration."""

    def test_update_context_with_one_in_x(self):
        """Test that update_context correctly describes 1-in-X calculations."""
        processor = MetricCalc(
            {
                "one_in_x": {
                    "return_periods": [10, 25, 50, 100],
                    "distribution": "gev",
                    "extremes_type": "max",
                    "event_duration": (1, "day"),
                }
            }
        )
        context: dict[str, Any] = {}
        processor.update_context(context)

        assert _NEW_ATTRS_KEY in context
        assert "metric_calc" in context[_NEW_ATTRS_KEY]
        description = context[_NEW_ATTRS_KEY]["metric_calc"]

        # Check that key information is in the description
        assert "1-in-X" in description
        assert "10, 25, 50, 100" in description
        assert "gev" in description
        assert "max" in description

    def test_update_context_with_different_distribution(self):
        """Test update_context with different distribution types."""
        processor = MetricCalc(
            {
                "one_in_x": {
                    "return_periods": [50],
                    "distribution": "gamma",
                    "extremes_type": "min",
                    "event_duration": (6, "hour"),
                }
            }
        )
        context: dict[str, Any] = {}
        processor.update_context(context)

        description = context[_NEW_ATTRS_KEY]["metric_calc"]
        assert "gamma" in description
        assert "min" in description
        assert "6 hour" in description


class TestMetricCalcExecuteOneInX:
    """Test class for execute method with 1-in-X configuration."""

    def test_execute_one_in_x_with_dataarray(self, one_in_x_da_with_sim):
        """Test execute method with 1-in-X on DataArray."""
        processor = MetricCalc(
            {
                "one_in_x": {
                    "return_periods": [10, 50],
                    "distribution": "gev",
                    "goodness_of_fit_test": False,
                }
            }
        )

        result = processor.execute(one_in_x_da_with_sim, context={})

        assert isinstance(result, xr.Dataset)
        assert "return_values" in result.data_vars
        assert result.coords["one_in_x"].attrs["long_name"] == "return period"
        assert result.coords["one_in_x"].attrs["units"] == "year"
        np.testing.assert_array_equal(result.coords["one_in_x"].values, [10, 50])

    def test_execute_one_in_x_with_dataset(self, one_in_x_ds_with_sim):
        """Test execute method with 1-in-X on Dataset."""
        processor = MetricCalc(
            {
                "one_in_x": {
                    "return_periods": [10, 50],
                    "distribution": "gev",
                    "goodness_of_fit_test": False,
                }
            }
        )

        result = processor.execute(one_in_x_ds_with_sim, context={})

        assert isinstance(result, xr.Dataset)
        assert "return_values" in result.data_vars

    def test_execute_one_in_x_with_dict(self, one_in_x_da_with_sim):
        """Test execute method with 1-in-X on dict of DataArrays."""
        processor = MetricCalc(
            {
                "one_in_x": {
                    "return_periods": [10],
                    "distribution": "gev",
                    "goodness_of_fit_test": False,
                }
            }
        )

        input_dict = {"temp": one_in_x_da_with_sim}
        result = processor.execute(input_dict, context={})

        assert isinstance(result, dict)
        assert "temp" in result
        assert isinstance(result["temp"], xr.Dataset)

    def test_execute_one_in_x_with_list(self, one_in_x_da_with_sim):
        """Test execute method with 1-in-X on list of DataArrays."""
        processor = MetricCalc(
            {
                "one_in_x": {
                    "return_periods": [10],
                    "distribution": "gev",
                    "goodness_of_fit_test": False,
                }
            }
        )

        input_list = [one_in_x_da_with_sim]
        result = processor.execute(input_list, context={})

        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(result[0], xr.Dataset)

    @pytest.mark.parametrize(
        "extra_config",
        [{}, {"event_duration": (3, "day")}],
        ids=["default_options", "event_duration_set"],
    )
    def test_execute_one_in_x_result_writes_netcdf(
        self, one_in_x_da_with_sim, tmp_path, extra_config
    ):
        """Test that the 1-in-X result has no attribute that netCDF rejects."""
        processor = MetricCalc(
            {
                "one_in_x": {
                    "return_periods": [10],
                    "goodness_of_fit_test": False,
                    **extra_config,
                }
            }
        )

        result = processor.execute(one_in_x_da_with_sim, context={})
        result.to_netcdf(tmp_path / "one_in_x.nc")

        assert (tmp_path / "one_in_x.nc").exists()
