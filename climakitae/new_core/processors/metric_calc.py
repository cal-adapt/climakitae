"""
DataProcessor MetricCalc
"""

import gc
import logging
import time as time_module
import warnings
from typing import Any, Iterable, Union

import numpy as np
import pandas as pd
import scipy.stats as stats
import xarray as xr
from joblib import Parallel, cpu_count, delayed
from pandas.errors import OutOfBoundsDatetime
from tqdm.auto import tqdm

from climakitae.core.constants import (
    _NEW_ATTRS_KEY,
    BYTES_TO_GB_FACTOR,
    BYTES_TO_MB_FACTOR,
    MEDIUM_ARRAY_THRESHOLD_BYTES,
    MIN_BOOTSTRAP_SUCCESS_FRACTION,
    MIN_VALID_DATA_POINTS,
    ONE_IN_X_PARALLEL_MIN_FITS,
    PERCENTILE_TO_QUANTILE_FACTOR,
    RETURN_VALUE_PRECISION,
    SMALL_ARRAY_THRESHOLD_BYTES,
    UNSET,
)
from climakitae.explore.threshold_tools import (
    _get_distr_func,
    _get_fitted_distr,
)
from climakitae.new_core.data_access.data_access import DataCatalog
from climakitae.new_core.processors.abc_data_processor import (
    DataProcessor,
    register_processor,
)
from climakitae.new_core.processors.processor_utils import _get_block_maxima_optimized
from climakitae.util.utils import add_dummy_time_to_wl

logger = logging.getLogger(__name__)


@register_processor("metric_calc", priority=7500)
class MetricCalc(DataProcessor):
    """
    Calculate metrics (min, max, mean, median), percentiles, and 1-in-X return values on data.

    This processor applies statistical operations to xarray datasets and data arrays,
    including percentile calculations, basic metrics like min, max, mean, and median,
    and extreme value analysis for 1-in-X return period calculations.
    Multiple calculation types can be performed simultaneously.

    **Multi-Variable Support**: Basic metrics and percentiles can be shared across
    selected variables or configured independently with ``by_variable``. Variables
    omitted from a targeted configuration remain unchanged. Percentile outputs use
    variable-specific names (``{variable}_percentiles``) and dimensions
    (``{variable}_percentile``), so different percentile lists do not align onto
    a union coordinate. Multi-variable queries support only basic metrics and
    percentiles; threshold and 1-in-X modes are rejected during validation.

    Parameters
    ----------
    value : dict[str, Any]
        Configuration dictionary with the following supported keys:

        Basic Metrics:
        - metric (str, optional): Metric to calculate. Supported values:
          "min", "max", "mean", "median", "sum". Default: "mean"
        - percentiles (list, optional): List of percentiles to calculate (0-100).
          Default: None
        - percentiles_only (bool, optional): If True and percentiles are specified,
          only calculate percentiles (skip metric). Default: False
        - dim (str or list, optional): Dimension(s) along which to calculate the metric/percentiles.
          Default: "time"
        - keepdims (bool, optional): Whether to keep the dimensions being reduced. Default: False
        - skipna (bool, optional): Whether to skip NaN values in calculations. Default: True
        - by_variable (dict, optional): Basic metric settings keyed by selected
          variable name. Per-variable settings override shared settings; if no
          shared basic settings are provided, unlisted variables remain unchanged.

        1-in-X Return Value Analysis:
        - one_in_x (dict, optional): Configuration for annual 1-in-X extreme value analysis.
          If provided, performs extreme value analysis instead of basic metrics. Only
          one of "return_periods" or "return_values" can be set at a time. Keys:
          - return_periods (list): List of return periods in years (e.g., [10, 25, 50, 100])
          - return_values (list): List of return values (e.g., [100, 105, 110])
          - distribution (str, optional): Distribution for fitting ("gev", "genpareto", "gamma"). Default: "gev"
          - extremes_type (str, optional): "max" or "min". Default: "max"
          - event_duration (tuple, optional): Event duration as (int, str). Default: (1, "day")
          - grouped_duration (tuple, optional): Rolling window as (int, "day"). Use with event_duration=(1, "day"). Default UNSET
          - block_size (int, optional): Block size in years. Default: 1
          - goodness_of_fit_test (bool, optional): Perform KS test. Default: True
          - alpha (float, optional): Alpha value used for determining confidence intervals (or UNSET to skip confidence intervals). Default UNSET
          - bootstrap_runs (int, optional): Number of bootstrap runs for confidence intervals. Default: 100
          - bootstrap_seed (int, optional): Seed for bootstrap resampling; set it for reproducible
            confidence intervals. Default: None (different intervals on each run)
          - n_workers (int or "auto", optional): Worker processes for fitting. "auto" uses all
            available CPUs once a job needs at least 2,000 distribution fits; 1 fits serially.
            Default: "auto"
          - print_goodness_of_fit (bool, optional): Print p-value results. Default: True
          - variable_preprocessing (dict, optional): Variable-specific preprocessing options
          - check_ess (bool, optional): Check the effective sample size. Default: TRUE

        Threshold Exceedance Count:
        - thresholds (dict, optional): Configuration for counting timesteps that exceed
          a fixed threshold per period. Mutually exclusive with one_in_x. Keys:
          - threshold_value (float, required): The threshold to compare against.
          - threshold_direction (str, required): "above" or "below".
          - period (tuple, optional): Resampling period as (int, str), e.g. (1, "year").
            Default: (1, "year")
          - duration (tuple, optional): Require this many consecutive exceedances, e.g.
            (3, "day"). Default: None (no consecutive filter applied)

    Examples
    --------
    Calculate mean over time:
    >>> metric_proc = MetricCalc({"metric": "mean"})

    Calculate 25th, 50th, 75th percentiles:
    >>> metric_proc = MetricCalc({"percentiles": [25, 50, 75]})

    Calculate 1-in-X return values:
    >>> metric_proc = MetricCalc({
    ...     "one_in_x": {
    ...         "return_periods": [10, 25, 50, 100],
    ...         "distribution": "gev",
    ...         "extremes_type": "max"
    ...     }
    ... })

    Calculate days exceeding a threshold per year:
    >>> metric_proc = MetricCalc({
    ...     "thresholds": {
    ...         "threshold_value": 305.0,
    ...         "threshold_direction": "above",
    ...         "period": (1, "year"),
    ...     }
    ... })

    Calculate both percentiles and mean:
    >>> metric_proc = MetricCalc({"metric": "mean", "percentiles": [25, 50, 75]})

    Calculate only percentiles (no metric):
    >>> metric_proc = MetricCalc({"percentiles": [25, 50, 75], "percentiles_only": True})

    Calculate max over simulation dimension:
    >>> metric_proc = MetricCalc({"metric": "max", "dim": "simulation"})

    Calculate median over multiple dimensions:
    >>> metric_proc = MetricCalc({"metric": "median", "dim": ["time", "simulation"]})

    Notes
    -----
    - By default, both percentiles (if specified) and metrics are calculated
    - Use percentiles_only=True to calculate only percentiles when both are specified
    - Percentiles are calculated using xarray's quantile method
    - The processor preserves all attributes and coordinates from the input data
    - Results maintain the same structure as input (Dataset/DataArray/Iterable)
    - When both percentiles and metrics are calculated, the results are combined into a single output
    - The 1-in-X return variable analysis uses a block size of 1 year
    """

    def __init__(self, value: dict[str, Any]):
        """
        Initialize the processor.

        Parameters
        ----------
        value : dict[str, Any]
            Configuration values for the metric calculation operation. Expected keys:
            - metric (str, optional): Metric to calculate ("min", "max", "mean", "median"). Default: "mean"
            - percentiles (list, optional): List of percentiles to calculate. Default: None
            - percentiles_only (bool, optional): If True and percentiles are specified,
              only calculate percentiles (skip metric). Default: False
            - dim (str or list, optional): Dimension(s) to reduce. Default: "time"
            - keepdims (bool, optional): Keep dimensions. Default: False
            - skipna (bool, optional): Skip NaN values. Default: True
            - by_variable (dict, optional): Basic metric settings keyed by variable name
            - one_in_x (dict, optional): 1-in-X extreme value analysis configuration

        Raises
        ------
        ValueError
            If invalid metric or percentile values are provided
        """
        self.value = value
        self.name = "metric_calc"
        self._catalog = UNSET  # Initialize catalog attribute

        # Basic metric parameters
        self.metric = value.get("metric", "mean")
        self.percentiles = value.get("percentiles", UNSET)
        self.percentiles_only = value.get("percentiles_only", False)
        self.by_variable = value.get("by_variable", UNSET)

        # Allow either `dim` or `dims` for flexibility
        self.dim = value.get("dims", value.get("dim", "time"))
        self.keepdims = value.get("keepdims", False)
        self.skipna = value.get("skipna", True)

        # 1-in-X parameters
        self.one_in_x_config = value.get("one_in_x", UNSET)
        if self.one_in_x_config is not UNSET:
            self._setup_one_in_x_parameters()

        # Threshold exceedance parameters
        self.thresholds = value.get("thresholds", UNSET)
        if self.thresholds is not UNSET:
            self._setup_threshold_parameters()

    def _setup_one_in_x_parameters(self):
        """Setup parameters for 1-in-X calculations."""
        # Type guard to ensure one_in_x_config is not None
        if self.one_in_x_config is UNSET:
            raise ValueError(
                "one_in_x_config cannot be UNSET when calling _setup_one_in_x_parameters"
            )

        # Required parameters - either return_periods or return_values must be set
        self.return_periods = self.one_in_x_config.get("return_periods", UNSET)
        self.return_values = self.one_in_x_config.get("return_values", UNSET)
        if self.return_periods is UNSET:
            if self.return_values is UNSET:
                raise ValueError(
                    "return_periods or return_values is required for 1-in-X calculations"
                )
        if self.return_periods is not UNSET:
            if self.return_values is not UNSET:
                raise ValueError(
                    "Only set one of return_periods or return_values for 1-in-X calculations"
                )

        # Setting up a helper function to convert the return_periods and return_values data
        def _data_to_np_array(
            data_to_convert: Union[list, tuple, np.ndarray],
        ) -> np.ndarray:
            """Take data in a list, tuple, or array format and return as a numpy array.

            Parameters
            ----------
            data_to_convert: list, tuple or np.ndarray
                Data to convert to numpy array format

            Returns
            -------
            np.ndarray
            """
            match data_to_convert:
                case np.ndarray():
                    return data_to_convert
                case float() | int():
                    return np.array([data_to_convert])
                case list() | tuple():
                    return np.array(data_to_convert)
                case _:
                    raise ValueError(
                        f"Expected type np.ndarray, list, or tuple. Got {type(data_to_convert)}."
                    )

        # Convert to numpy array for consistency
        if self.return_periods is not UNSET:
            self.return_periods = _data_to_np_array(self.return_periods)
        elif self.return_values is not UNSET:
            self.return_values = _data_to_np_array(self.return_values)

        # Optional parameters with defaults
        self.distribution = self.one_in_x_config.get("distribution", "gev")
        self.extremes_type = self.one_in_x_config.get("extremes_type", "max")
        self.event_duration = self.one_in_x_config.get("event_duration", (1, "day"))
        self.grouped_duration = self.one_in_x_config.get("grouped_duration", UNSET)
        self.block_size = self.one_in_x_config.get("block_size", 1)
        self.bootstrap_runs = self.one_in_x_config.get("bootstrap_runs", 100)
        self.bootstrap_seed = self.one_in_x_config.get("bootstrap_seed", None)
        self.n_workers = self.one_in_x_config.get("n_workers", "auto")
        self._reset_bootstrap_streams()
        self.goodness_of_fit_test = self.one_in_x_config.get(
            "goodness_of_fit_test", True
        )
        self.print_goodness_of_fit = self.one_in_x_config.get(
            "print_goodness_of_fit", True
        )
        self.variable_preprocessing = self.one_in_x_config.get(
            "variable_preprocessing", {}
        )
        self.check_ess = self.one_in_x_config.get("check_ess", True)

        # Confidence interval setting
        alpha = self.one_in_x_config.get("alpha", UNSET)
        if alpha is UNSET:
            self.conf_int_lower_bound = UNSET
            self.conf_int_upper_bound = UNSET
        else:
            self.conf_int_lower_bound = (
                alpha * 100.0
            ) / 2  # two-tailed confidence limit as percent
            self.conf_int_upper_bound = 100.0 - self.conf_int_lower_bound

    def _reset_bootstrap_streams(self) -> None:
        """Start a new family of per-series bootstrap random streams.

        Every fitted series draws from its own stream keyed by its position, so
        seeded results do not depend on worker count or batching.
        """
        if self.bootstrap_seed is None:
            self._bootstrap_entropy = np.random.SeedSequence().entropy
        else:
            self._bootstrap_entropy = self.bootstrap_seed
        self._next_series_index = 0

    def __getstate__(self) -> dict[str, Any]:
        """Return picklable state for worker processes.

        Returns
        -------
        dict[str, Any]
            Instance state without the data catalog, which holds live
            connections that cannot be pickled and is not needed for fitting.
        """
        state = self.__dict__.copy()
        state["_catalog"] = UNSET
        return state

    def _setup_threshold_parameters(self) -> None:
        """Validate and store threshold exceedance config."""
        cfg = self.thresholds
        if "threshold_value" not in cfg:
            raise ValueError("thresholds must include 'threshold_value'")
        if self.one_in_x_config is not UNSET:
            raise ValueError(
                "Cannot set both 'thresholds' and 'one_in_x' in metric_calc. "
                "Choose one output mode."
            )
        if "metric" in self.value:
            raise ValueError(
                "Cannot set both 'thresholds' and 'metric' in metric_calc. "
                "Choose one output mode."
            )
        if self.percentiles is not UNSET:
            raise ValueError(
                "Cannot set both 'thresholds' and 'percentiles' in metric_calc. "
                "Choose one output mode."
            )
        direction = cfg.get("threshold_direction")
        if direction not in ("above", "below"):
            raise ValueError(
                f"threshold_direction must be 'above' or 'below', got '{direction!r}'"
            )
        period = cfg.get("period", (1, "year"))
        _valid_period_units = ("year", "month")
        if not isinstance(period, tuple) or len(period) != 2:
            raise ValueError("period must be a tuple of (int, str), e.g. (1, 'year')")
        period_num, period_unit = period
        if not isinstance(period_num, int) or period_num <= 0:
            raise ValueError("period number must be a positive integer")
        if period_unit not in _valid_period_units:
            raise ValueError(
                f"period unit must be one of {_valid_period_units}, got {period_unit!r}"
            )
        self.thresholds = {
            "threshold_value": float(cfg["threshold_value"]),
            "threshold_direction": direction,
            "duration": cfg.get("duration", UNSET),
            "period": period,
        }

    def execute(
        self,
        result: xr.Dataset | xr.DataArray | Iterable[xr.Dataset | xr.DataArray],
        context: dict[str, Any],
    ) -> xr.Dataset | xr.DataArray | Iterable[xr.Dataset | xr.DataArray]:
        """
        Run the processor

        Parameters
        ----------
        result : xr.Dataset | xr.DataArray | Iterable[xr.Dataset | xr.DataArray]
            The data on which to calculate metrics.

        context : dict
            The context for the processor. This is not used in this
            implementation but is included for consistency with the
            DataProcessor interface.

        Returns
        -------
        xr.Dataset | xr.DataArray | Iterable[xr.Dataset | xr.DataArray]
            The data with calculated metrics. This can be a single Dataset/DataArray or
            an iterable of them.
        """
        # Select processing function based on configuration
        selected_variables = context.get("variable_id")
        if isinstance(selected_variables, str):
            selected_variables = [selected_variables]
        is_multi_variable_query = (
            isinstance(selected_variables, (list, tuple))
            and len(selected_variables) > 1
        )

        if self.thresholds is not UNSET:
            process_fn = self._calculate_threshold_single
        elif self.one_in_x_config is not UNSET:
            process_fn = self._calculate_one_in_x_single
        else:
            process_fn = lambda data: self._calculate_metrics_single(
                data,
                multi_variable=is_multi_variable_query,
                selected_variables=selected_variables,
            )

        ret = None

        match result:
            case xr.Dataset() | xr.DataArray():
                ret = process_fn(result)
            case dict():
                if not result:
                    raise ValueError(
                        "Metric calculation operation failed to produce valid results on empty arguments."
                    )
                ret = {key: process_fn(value) for key, value in result.items()}
            case list() | tuple():
                if not result:
                    raise ValueError(
                        "Metric calculation operation failed to produce valid results on empty arguments."
                    )
                processed_data = [
                    process_fn(item)
                    for item in result
                    if isinstance(item, (xr.Dataset, xr.DataArray))
                ]
                ret = type(result)(processed_data) if processed_data else None
            case _:
                raise TypeError(
                    f"Expected xr.Dataset, xr.DataArray, dict, list, or tuple, got {type(result)}"
                )

        if ret is None:
            raise ValueError(
                "Metric calculation operation failed to produce valid results."
            )

        self.update_context(context)
        return ret

    def _calculate_metrics_single(
        self,
        data: xr.Dataset | xr.DataArray,
        multi_variable: bool | None = None,
        selected_variables: list[str] | tuple[str, ...] | None = None,
    ) -> xr.Dataset | xr.DataArray:
        """
        Calculate metrics on a single Dataset or DataArray.

        Parameters
        ----------
        data : xr.Dataset | xr.DataArray
            The data on which to calculate metrics.

        Returns
        -------
        xr.Dataset | xr.DataArray
            The data with calculated metrics.
        """
        if isinstance(data, xr.Dataset):
            if multi_variable is None:
                multi_variable = len(data.data_vars) > 1
            if multi_variable:
                return self._calculate_metrics_multi_variable(data, selected_variables)

        # Check if dimensions exist in the data
        if isinstance(self.dim, str):
            dims_to_check = [self.dim]
        else:
            dims_to_check = self.dim

        if isinstance(data, xr.Dataset):
            # For datasets, check if dimensions exist in any data variable
            available_dims = set()
            for var in data.data_vars:
                available_dims.update(data[var].dims)
        else:
            # For data arrays
            available_dims = set(data.dims)

        # Filter out dimensions that don't exist
        valid_dims = [dim for dim in dims_to_check if dim in available_dims]

        if not valid_dims:
            logger.warning(
                "None of the specified dimensions %s exist in the data. "
                "Available dimensions: %s",
                dims_to_check,
                list(available_dims),
            )
            return data

        # Use valid dimensions for calculation
        calc_dim = valid_dims if len(valid_dims) > 1 else valid_dims[0]

        # Calculate percentiles if requested
        results = []
        if self.percentiles is not UNSET and self.percentiles is not None:
            percentile_result = data.quantile(
                [p / PERCENTILE_TO_QUANTILE_FACTOR for p in self.percentiles],
                dim=calc_dim,
                keep_attrs=True,
                skipna=self.skipna,
            )

            # Rename quantile coordinate to percentiles for clarity
            if "quantile" in percentile_result.coords:
                percentile_result = percentile_result.rename({"quantile": "percentile"})
                # Update coordinate values to be the original percentile values
                percentile_result = percentile_result.assign_coords(
                    percentile=self.percentiles
                )

            results.append(percentile_result)

        # Calculate single metric (unless percentiles_only is True)
        if not self.percentiles_only:
            metric_functions = {
                "min": lambda x: x.min(
                    dim=calc_dim, keep_attrs=True, skipna=self.skipna
                ),
                "max": lambda x: x.max(
                    dim=calc_dim, keep_attrs=True, skipna=self.skipna
                ),
                "mean": lambda x: x.mean(
                    dim=calc_dim, keep_attrs=True, skipna=self.skipna
                ),
                "median": lambda x: x.median(
                    dim=calc_dim, keep_attrs=True, skipna=self.skipna
                ),
                "sum": lambda x: x.sum(
                    dim=calc_dim, keep_attrs=True, skipna=self.skipna
                ),
            }

            metric_result = metric_functions[self.metric](data)
            results.append(metric_result)

        # Return combined results or single result
        if len(results) == 1:
            return results[0]
        elif len(results) == 2 and self.percentiles is not UNSET:
            # Combine percentiles and metric results
            percentile_result, metric_result = results

            # Create a combined dataset/dataarray
            if isinstance(data, xr.Dataset):
                # For datasets, we need to be more careful about combining
                combined_data = {}

                # Add percentile results
                for var_name in percentile_result.data_vars:
                    for i, p in enumerate(self.percentiles):
                        # Drop the percentile coordinate to avoid conflicts when combining
                        percentile_data = (
                            percentile_result[var_name]
                            .isel(percentile=i)
                            .drop_vars("percentile")
                        )
                        combined_data[f"{var_name}_p{p}"] = percentile_data

                # Add metric results
                for var_name in metric_result.data_vars:
                    combined_data[f"{var_name}_{self.metric}"] = metric_result[var_name]

                result = xr.Dataset(combined_data, attrs=data.attrs)

            else:
                # For DataArrays, create a new dimension for the different statistics
                stats_list = [f"p{p}" for p in self.percentiles] + [self.metric]

                # Stack percentile and metric results
                all_values = []
                for i in range(len(self.percentiles)):
                    # Drop the percentile coordinate to avoid conflicts when combining
                    val = percentile_result.isel(percentile=i)
                    if "percentile" in val.coords:
                        val = val.drop_vars("percentile")
                    all_values.append(val)
                all_values.append(metric_result)

                result = xr.concat(all_values, dim="statistic")
                result = result.assign_coords(statistic=stats_list)

            return result
        else:
            # Should not reach here, but return the first result as fallback
            return results[0] if results else data

    def _calculate_metrics_multi_variable(
        self,
        data: xr.Dataset,
        selected_variables: list[str] | tuple[str, ...] | None,
    ) -> xr.Dataset:
        """Calculate basic metrics independently for selected Dataset variables."""
        variable_names = list(data.data_vars)
        selected_names = (
            list(selected_variables)
            if selected_variables is not None
            else variable_names
        )
        missing_selected = set(selected_names) - set(variable_names)
        if missing_selected:
            raise ValueError(
                "Selected variables are missing from metric input: "
                f"{sorted(missing_selected)}."
            )

        by_variable = self.by_variable
        if by_variable is UNSET:
            by_variable = {}
        shared_keys = {
            "metric",
            "percentiles",
            "percentiles_only",
            "dim",
            "dims",
            "skipna",
        }
        shared_config = {
            key: value for key, value in self.value.items() if key in shared_keys
        }
        if by_variable and not shared_config:
            target_names = set(by_variable)
        else:
            target_names = set(selected_names)

        outputs: dict[str, xr.DataArray] = {}
        generated_names: set[str] = set()
        for variable_name in variable_names:
            if variable_name not in target_names:
                outputs[variable_name] = data[variable_name]
                continue

            variable_config = by_variable.get(variable_name, {})
            config = {**shared_config, **variable_config}
            metric = config.get("metric", "mean")
            percentiles = config.get("percentiles", UNSET)
            percentiles_only = config.get("percentiles_only", False)
            dims = config.get("dims", config.get("dim", "time"))
            dims = [dims] if isinstance(dims, str) else list(dims)
            skipna = config.get("skipna", True)

            variable_data = data[variable_name]
            missing_dims = set(dims) - set(variable_data.dims)
            if missing_dims:
                raise ValueError(
                    f"metric_calc dimensions {sorted(missing_dims)} are not present "
                    f"on variable '{variable_name}' (dimensions: "
                    f"{variable_data.dims})."
                )
            calc_dim = dims[0] if len(dims) == 1 else dims
            # The source variable may be replaced by its own metric output.
            taken = (set(data.variables) - {variable_name}, generated_names)

            has_percentiles = percentiles is not UNSET and percentiles is not None
            if has_percentiles:
                percentile_dim = f"{variable_name}_percentile"
                percentile_name = f"{variable_name}_percentiles"
                self._check_output_name_collision(
                    percentile_dim, data.variables, data.dims
                )
                self._check_output_name_collision(percentile_name, *taken)
                percentile_result = variable_data.quantile(
                    np.asarray(percentiles, dtype=float)
                    / PERCENTILE_TO_QUANTILE_FACTOR,
                    dim=calc_dim,
                    keep_attrs=True,
                    skipna=skipna,
                )
                percentile_result = percentile_result.rename(
                    {"quantile": percentile_dim}
                ).assign_coords({percentile_dim: percentiles})
                outputs[percentile_name] = percentile_result.rename(percentile_name)
                generated_names.add(percentile_name)

            if not percentiles_only:
                metric_result = getattr(variable_data, metric)(
                    dim=calc_dim, keep_attrs=True, skipna=skipna
                )
                metric_name = (
                    f"{variable_name}_{metric}" if has_percentiles else variable_name
                )
                self._check_output_name_collision(metric_name, *taken)
                outputs[metric_name] = metric_result.rename(metric_name)
                generated_names.add(metric_name)

        return xr.Dataset(outputs, attrs=data.attrs)

    @staticmethod
    def _check_output_name_collision(name: str, *taken: Iterable[str]) -> None:
        """
        Reject a generated output name that is already in use.

        Parameters
        ----------
        name : str
            Generated output variable or dimension name.
        *taken : Iterable[str]
            Collections of names that ``name`` must not collide with.

        Raises
        ------
        ValueError
            If ``name`` appears in any collection in ``taken``.
        """
        if any(name in names for names in taken):
            raise ValueError(
                f"metric_calc output name '{name}' collides with an existing "
                "input variable, coordinate, dimension, or generated output."
            )

    def _calculate_threshold_single(
        self, data: xr.Dataset | xr.DataArray
    ) -> xr.Dataset:
        """Count timesteps exceeding a threshold per period.

        Parameters
        ----------
        data : xr.Dataset | xr.DataArray
            Input climate data with a time dimension.

        Returns
        -------
        xr.Dataset
            One count value per period per grid cell / simulation.
        """
        cfg = self.thresholds

        # Add dummy time dimension if data came from warming-level processing
        # (which replaces the time axis with time_delta or *_from_center dims).
        # Use add_dummy_time_to_wl so leap-year handling matches the warming_level
        # processor, ensuring consistent year boundaries regardless of whether
        # add_dummy_time was set in the warming_level config.
        if isinstance(data, xr.Dataset):
            if "time" not in data.dims:
                data = xr.Dataset(
                    {var: add_dummy_time_to_wl(data[var]) for var in data.data_vars},
                    attrs=data.attrs,
                )
        elif isinstance(data, xr.DataArray) and "time" not in data.dims:
            data = add_dummy_time_to_wl(data)

        def _apply(da: xr.DataArray) -> xr.DataArray:
            # 1. Threshold comparison (preserve NaNs)
            if cfg["threshold_direction"] == "above":
                mask = (da > cfg["threshold_value"]).where(~da.isnull())
            else:
                mask = (da < cfg["threshold_value"]).where(~da.isnull())

            # 2. Optional consecutive-timestep filter (rolling min)
            #    e.g. duration=(3, "day") requires 3 consecutive exceedances.
            #    Convert the (n, unit) duration to an integer timestep count
            #    using the data's `frequency` attribute (always set by the
            #    time this processor runs).
            if cfg["duration"] is not UNSET:
                n, unit = cfg["duration"]
                _unit_to_secs = {
                    "hour": 3600,
                    "day": 86400,
                    "month": 30 * 86400,
                    "year": 365 * 86400,
                }
                # Map frequency strings to approximate seconds per timestep
                _freq_to_secs = {
                    "hour": 3600,
                    "3hr": 3 * 3600,
                    "6hr": 6 * 3600,
                    "day": 86400,
                    "mon": 30 * 86400,
                    "year": 365 * 86400,
                }
                freq = (da.attrs.get("frequency") or "day").lower()
                timestep_secs = _freq_to_secs.get(freq, 86400)
                duration_secs = n * _unit_to_secs[unit.lower()]
                n_steps = max(1, round(duration_secs / timestep_secs))
                mask = mask.rolling(time=n_steps, min_periods=n_steps).min("time")

            # 3. Count exceedances per period.
            #    min_count=1 ensures all-NaN periods return NaN rather than 0,
            #    so missing data is distinguishable from zero exceedances.
            n_period, unit = cfg["period"]
            # Map unit names to pandas offset aliases (use non-deprecated forms)
            _unit_to_freq = {
                "year": "YE",
                "month": "ME",
            }
            freq_code = _unit_to_freq[unit.lower()]
            freq = f"{n_period}{freq_code}"  # e.g. (1, "year") → "1YE"
            return mask.resample(time=freq).sum(min_count=1)

        if isinstance(data, xr.DataArray):
            return xr.Dataset({data.name or "exceedance_count": _apply(data)})
        return xr.Dataset({var: _apply(data[var]) for var in data.data_vars})

    def _calculate_one_in_x_single(self, data: xr.Dataset | xr.DataArray) -> xr.Dataset:
        """
        Calculate 1-in-X return values on a single Dataset or DataArray.

        Optimized version that processes simulations in vectorized batches where possible.

        Parameters
        ----------
        data : xr.Dataset | xr.DataArray
            The data on which to calculate 1-in-X return values.

        Returns
        -------
        xr.Dataset
            Dataset with return_value and p_values DataArrays. For multi-variable datasets,
            each variable's results are prefixed (e.g., `var1_return_values`, `var2_return_values`).
        """
        ### The DataArray may have missing gridcells, since the WRF grid is not lat/lon, or the clipping may have may this DataArray an irregular shape.
        ### To resolve this, we will select all the valid gridcells from `data`, pass them through the calculation, and then re-insert them back into the original grid shape with NaNs where appropriate.

        # Handle Dataset vs DataArray
        if isinstance(data, xr.Dataset):
            # Process all variables in the dataset
            var_names = list(data.data_vars)
            if len(var_names) == 0:
                raise ValueError("Dataset has no data variables")

            if len(var_names) == 1:
                # Single variable - process as before
                var_name = var_names[0]
                data_array = data[var_name]
            else:
                # Multiple variables - process each and merge results
                logger.info("Processing %d variables: %s", len(var_names), var_names)
                results = []
                for var_name in var_names:
                    logger.info("Processing variable: %s", var_name)
                    var_result = self._calculate_one_in_x_single(data[var_name])
                    # Rename variables to include source variable name
                    if self.return_periods is not UNSET:
                        var_result = var_result.rename(
                            {
                                "return_values": f"{var_name}_return_values",
                                "conf_int_lower_limit": f"{var_name}_conf_int_lower_limit",
                                "conf_int_upper_limit": f"{var_name}_conf_int_upper_limit",
                                "p_values": f"{var_name}_p_values",
                            }
                        )
                    else:
                        var_result = var_result.rename(
                            {
                                "return_periods": f"{var_name}_return_periods",
                                "conf_int_period_lower_limit": f"{var_name}_conf_int_period_lower_limit",
                                "conf_int_period_upper_limit": f"{var_name}_conf_int_period_upper_limit",
                                "conf_int_prob_lower_limit": f"{var_name}_conf_int_prob_lower_limit",
                                "conf_int_prob_upper_limit": f"{var_name}_conf_int_prob_upper_limit",
                                "p_values": f"{var_name}_p_values",
                            }
                        )
                    results.append(var_result)

                # Merge all results into a single dataset
                merged = xr.merge(results)
                logger.info("Merged %d variable results", len(var_names))
                return merged
        else:
            data_array = data
            var_name = str(data_array.name) if data_array.name else "data"

        # Check if we have a simulation dimension
        if "sim" not in data_array.dims:
            raise ValueError("Data must have a 'sim' dimension for 1-in-X calculations")

        # Smart memory management for Dask arrays
        if hasattr(data_array, "chunks") and data_array.chunks is not None:
            logger.info("Detected Dask array - using optimized chunked processing...")
            # Only compute if the array is small enough, otherwise process in chunks
            total_size = data_array.nbytes  # Estimate bytes (assuming float64)
            logger.info(
                "Total size of data array: %.2f MB",
                total_size / BYTES_TO_MB_FACTOR,
            )

            # Use different strategies based on data size
            if total_size < SMALL_ARRAY_THRESHOLD_BYTES:
                logger.info("Small array detected - loading into memory...")
                data_array = data_array.compute()
            elif total_size < MEDIUM_ARRAY_THRESHOLD_BYTES:
                logger.info(
                    "Medium array detected - using Dask-aware chunked processing..."
                )
            else:
                logger.info("Large array detected - using Dask optimization...")

        # Check if we have a time dimension, and add dummy time or frequency if needed
        if "time" not in data_array.dims:
            try:
                data_array = add_dummy_time_to_wl(data_array)
                # Frequency needed for _apply_duration_filter_vectorized later on
                data_array.attrs["frequency"] = "day"
            except OutOfBoundsDatetime:
                data_array = add_dummy_time_to_wl(data_array, freq_name="1hr")
                data_array.attrs["frequency"] = "1hr"
        else:
            # Check if we have a frequency
            if data_array.attrs.get("frequency", "") == "":
                # Check the time difference at first step
                diff = data_array.time[1] - data_array.time[0]
                if diff == np.timedelta64(1, "D"):
                    data_array.attrs["frequency"] = "day"
                elif diff == np.timedelta64(1, "h"):
                    data_array.attrs["frequency"] = "1hr"
                else:
                    # monthly is the third allowed option
                    data_array.attrs["frequency"] = "mon"

        # Apply variable-specific preprocessing
        data_array = self._preprocess_variable_for_one_in_x(data_array, var_name)

        if self.return_periods is not UNSET:
            logger.info(
                "Calculating 1-in-%s year return values using %s distribution...",
                self.return_periods,
                self.distribution,
            )
        else:
            logger.info(
                "Calculating return periods for return values %s using %s distribution...",
                self.return_values,
                self.distribution,
            )
        return self._calculate_one_in_x_vectorized(data_array)

    def _bootstrap(
        self,
        block_maxima_1d: np.ndarray,
        return_periods: np.ndarray = UNSET,
        return_values: np.ndarray = UNSET,
        distr: str = "gev",
        block_size: int = 1,
        extremes_type: str = "max",
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Function for making a bootstrap-calculated value from input array

        Determines a bootstrap-calculated value for relevant parameters from an
        input maximum series.

        Parameters
        ----------
        block_maxima_1d : np.ndarray
            Block maximum series
        return_periods : np.ndarray
            Array of return periods in years (e.g., [10, 25, 50, 100]).
        return_values : np.ndarray
            Array of return values in data units.
        distr : str, optional
            Distribution type for fitting. Options: "gev", "gumbel", "weibull",
            "pearson3", "genpareto", "gamma". Default: "gev".
        block_size : int, optional
            Block size in years. Default: 1
        extremes_type : str, optional
            Type of extremes: "max" for maxima, "min" for minima. Default: "max".
        rng : np.random.Generator, optional
            Random generator used for resampling. Default: a fresh unseeded one.

        Returns
        -------
        np.ndarray
            One bootstrap estimate per requested return period or value; all NaN
            if the fit failed.

        """
        n_outputs = len(
            return_periods if return_periods is not UNSET else return_values
        )
        valid_data = block_maxima_1d[~np.isnan(block_maxima_1d)]
        if len(valid_data) < MIN_VALID_DATA_POINTS:
            return np.full(n_outputs, np.nan)
        if rng is None:
            rng = np.random.default_rng()
        new_bms = rng.choice(valid_data, size=len(valid_data), replace=True)

        try:
            result, _ = self._fit_return_variable_1d(
                new_bms,
                return_periods,
                return_values,
                distr,
                block_size=block_size,
                extremes_type=extremes_type,
                get_p_value=False,
            )
        except (ValueError, ZeroDivisionError):
            result = np.full(n_outputs, np.nan)

        return result

    def _conf_int(
        self,
        block_maxima_1d: np.ndarray,
        return_periods: np.ndarray = UNSET,
        return_values: np.ndarray = UNSET,
        distr: str = "gev",
        bootstrap_runs: int = 100,
        conf_int_lower_bound: float = 2.5,
        conf_int_upper_bound: float = 97.5,
        block_size: int = 1,
        extremes_type: str = "max",
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Function for generating lower and upper limits of confidence interval

        Returns lower and upper limits of confidence interval given selected parameters.

        Parameters
        ----------
        block_maxima_1d : np.ndarray
            Block maximum series
        return_periods : np.ndarray
            Array of return periods in years (e.g., [10, 25, 50, 100]).
        return_values : np.ndarray
            Array of return values in data units.
        distr : str, optional
            Distribution type for fitting. Options: "gev", "gumbel", "weibull",
            "pearson3", "genpareto", "gamma". Default: "gev".
        bootstrap_runs : int
            Number of bootstrap samples
        conf_int_lower_bound : float
            Confidence interval lower bound
        conf_int_upper_bound : float
            Confidence interval upper bound
        block_size : int
            block size, in years, of the provided block maximum series
        extremes_type : str, optional
            Type of extremes: "max" for maxima, "min" for minima. Default: "max".
        rng : np.random.Generator, optional
            Random generator shared by all bootstrap runs. Default: a fresh
            unseeded one.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Tuple containing:
            - conf_int_lower_limit: Lower limit of confidence interval
            - conf_int_upper_limit: Upper limit of confidence interval

        Notes
        -----
        Failed bootstrap fits are ignored, but if fewer than
        MIN_BOOTSTRAP_SUCCESS_FRACTION of runs succeed for a return period or
        value, its limits are NaN.
        """
        bootstrap_values = []
        if rng is None:
            rng = np.random.default_rng()

        for _ in range(bootstrap_runs):
            result = self._bootstrap(
                block_maxima_1d,
                return_periods,
                return_values,
                distr,
                block_size,
                extremes_type,
                rng=rng,
            )
            bootstrap_values.append(result)

        bootstrap_values = np.stack(bootstrap_values, axis=0)

        # Failed fits are NaN; ignore them unless too many failed to trust the interval
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            conf_int_array = np.nanpercentile(
                bootstrap_values, [conf_int_lower_bound, conf_int_upper_bound], axis=0
            )
        n_successful = np.sum(~np.isnan(bootstrap_values), axis=0)
        too_few = n_successful < MIN_BOOTSTRAP_SUCCESS_FRACTION * bootstrap_runs
        conf_int_array[:, too_few] = np.nan

        conf_int_lower_limit = conf_int_array[0]
        conf_int_upper_limit = conf_int_array[1]

        return conf_int_lower_limit, conf_int_upper_limit

    def _fit_return_variable_1d(
        self,
        block_maxima_1d: np.ndarray,
        return_periods: np.ndarray = UNSET,
        return_values: np.ndarray = UNSET,
        distr: str = "gev",
        block_size: int = 1,
        extremes_type: str = "max",
        get_p_value: bool = False,
    ) -> tuple[np.ndarray, float]:
        """
        Fit a distribution to 1D block maxima and calculate return values.

        This function fits a statistical distribution to the block maxima series
        and calculates return values for the specified return periods.

        Parameters
        ----------
        block_maxima_1d : np.ndarray
            1D array of block maxima values (e.g., annual maxima).
        return_periods : np.ndarray
            Array of return periods in years (e.g., [10, 25, 50, 100]).
        return_values : np.ndarray
            Array of return values in data units.
        distr : str, optional
            Distribution type for fitting. Options: "gev", "gumbel", "weibull",
            "pearson3", "genpareto", "gamma". Default: "gev".
        block_size : int
            block size, in years, of the provided block maximum series
        extremes_type : str, optional
            Type of extremes: "max" for maxima, "min" for minima. Default: "max".
        get_p_value : bool, optional
            Whether to calculate and return p-value from KS test. Default: False.

        Returns
        -------
        tuple[np.ndarray, float]
            Tuple containing:
            - return_values or return_periods: Array of return values or periods for each return period
            - p_value: P-value from Kolmogorov-Smirnov test (np.nan if not calculated)

        Notes
        -----
        Requires at least MIN_VALID_DATA_POINTS (3) non-NaN values for fitting.
        Returns arrays of NaN if fitting fails.
        return_periods and return_values are mutually exclusive parameters. return_periods will be used if both are provided.
        """
        # Remove NaN values
        valid_data = block_maxima_1d[~np.isnan(block_maxima_1d)]

        # Need at least 3 valid data points for meaningful distribution fitting
        if len(valid_data) < MIN_VALID_DATA_POINTS:
            if return_periods is not UNSET:
                return np.full_like(return_periods, np.nan, dtype=float), np.nan
            else:
                return np.full_like(return_values, np.nan, dtype=float), np.nan

        try:
            # _get_fitted_distr works with array-like inputs (numpy or xarray)
            # and returns (dict[str, float], rv_continuous_frozen)
            # Type ignore needed because threshold_tools.py has incorrect type annotation
            result = _get_fitted_distr(
                valid_data, distr, _get_distr_func(distr)  # type: ignore[arg-type]
            )
            parameters: dict[str, float] = result[0]  # type: ignore[index, assignment]
            fitted_distr = result[1]  # type: ignore[index]

            match distr:
                case "gev":
                    cdf = "genextreme"
                    args = (parameters["c"], parameters["loc"], parameters["scale"])
                case "gumbel":
                    cdf = "gumbel_r"
                    args = (parameters["loc"], parameters["scale"])
                case "weibull":
                    cdf = "weibull_min"
                    args = (parameters["c"], parameters["loc"], parameters["scale"])
                case "pearson3":
                    cdf = "pearson3"
                    args = (parameters["skew"], parameters["loc"], parameters["scale"])
                case "genpareto":
                    cdf = "genpareto"
                    args = (parameters["c"], parameters["loc"], parameters["scale"])
                case "gamma":
                    cdf = "gamma"
                    args = (parameters["a"], parameters["loc"], parameters["scale"])
                case _:
                    raise ValueError(
                        'invalid distribution type. expected one of the following: ["gev", "gumbel", "weibull", "pearson3", "genpareto", "gamma"]'
                    )

            if get_p_value:
                ks = stats.kstest(valid_data, cdf, args=args)
                p_value = ks[1]

            # Calculate return values for each return period
            if return_periods is not UNSET:
                # Adjustment with block_size to get annual probability
                event_prob = block_size / return_periods
                if extremes_type == "max":
                    return_events = 1.0 - event_prob
                else:  # min
                    return_events = event_prob
                return_values = np.round(
                    fitted_distr.ppf(return_events), RETURN_VALUE_PRECISION  # type: ignore[union-attr]
                )

                if get_p_value:
                    return (
                        return_values,
                        p_value,
                    )
                else:
                    return (
                        return_values,
                        np.nan,
                    )

            elif return_values is not UNSET:
                # Use cumulative probability to get 1 year probability
                # cumulative probability = 1 - (1 - 1/X)**M
                # For example see https://journals.ametsoc.org/view/journals/atot/37/11/JTECH-D-20-0070.1.xml
                cdf_val = fitted_distr.cdf(return_values) ** (1 / block_size)
                if extremes_type == "max":
                    return_prob = 1.0 - cdf_val
                else:  # min
                    return_prob = cdf_val
                return_periods = 1.0 / return_prob

                if get_p_value:
                    return (
                        return_periods,
                        p_value,
                    )
                else:
                    return (
                        return_periods,
                        np.nan,
                    )

            else:
                raise ValueError("one of return_periods or return_values must be set")

        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            if return_periods is not UNSET:
                return (
                    np.full_like(return_periods, np.nan, dtype=float),
                    np.nan,
                )
            else:
                return (
                    np.full_like(return_values, np.nan, dtype=float),
                    np.nan,
                )

    def _calculate_one_in_x_vectorized(self, data_array: xr.DataArray) -> xr.Dataset:
        """
        Vectorized calculation of 1-in-X values with proper memory-safe batching.

        This method processes simulations in sequential batches to manage memory,
        while still using vectorized operations within each batch.
        """
        # Configure block maxima extraction
        kwargs = {
            "extremes_type": self.extremes_type,
            "block_size": self.block_size,
            "check_ess": self.check_ess,
        }

        if self.event_duration == (1, "day"):
            kwargs["groupby"] = self.event_duration
        elif self.event_duration[1] == "hour":
            kwargs["duration"] = self.event_duration
        kwargs["grouped_duration"] = self.grouped_duration

        self._reset_bootstrap_streams()

        # Calculate adaptive batch size based on available memory
        batch_size = self._calculate_adaptive_batch_size(data_array)

        n_sims = len(data_array.sim)
        sim_indices = np.arange(n_sims)

        # Split simulation indices into batches
        n_batches = int(np.ceil(n_sims / batch_size))
        sim_batches = np.array_split(sim_indices, n_batches)

        logger.info(
            "Processing %d simulations in %d sequential batches (batch size: %d)...",
            n_sims,
            n_batches,
            batch_size,
        )

        # Process each batch sequentially and collect results
        batch_results = []

        # Use tqdm progress bar when logger is too quiet to show INFO messages
        use_tqdm = logger.getEffectiveLevel() > logging.INFO
        batch_iter = (
            tqdm(enumerate(sim_batches), total=n_batches, desc="Processing batches")
            if use_tqdm
            else enumerate(sim_batches)
        )

        for batch_idx, batch_indices in batch_iter:
            logger.info(
                "Batch %d/%d: simulations %d-%d",
                batch_idx + 1,
                n_batches,
                batch_indices[0] + 1,
                batch_indices[-1] + 1,
            )

            # Select simulations for this batch
            batch_sims = data_array.sim.values[batch_indices]
            batch_data = data_array.sel(sim=batch_sims)

            # Process this batch (includes its own progress bar for dask operations)
            batch_result = self._process_simulation_batch(
                batch_data, kwargs, batch_idx + 1, n_batches
            )
            batch_results.append(batch_result)

            # Explicit garbage collection after each batch
            gc.collect()

        # Combine all batch results along the simulation dimension
        logger.info(
            "All batches complete. Combining %d batch results...", len(batch_results)
        )
        combined_ds = xr.concat(batch_results, dim="sim")
        logger.info("Final result shape: %s", dict(combined_ds.sizes))

        return combined_ds

    def _calculate_adaptive_batch_size(self, data_array: xr.DataArray) -> int:
        """
        Calculate adaptive batch size based on available memory and data size.

        Parameters
        ----------
        data_array : xr.DataArray
            Input data array to estimate memory requirements.

        Returns
        -------
        int
            Recommended batch size for simulation processing.
        """
        try:
            import psutil

            available_memory_gb = psutil.virtual_memory().available / BYTES_TO_GB_FACTOR

            # Get actual dimensions for memory estimation
            n_sims = len(data_array.sim)

            # Calculate actual size per simulation based on array shape
            # This accounts for clipped data (e.g., 1590 points instead of full grid)
            sim_dim_idx = data_array.dims.index("sim")
            shape_without_sim = list(data_array.shape)
            shape_without_sim.pop(sim_dim_idx)
            elements_per_sim = np.prod(shape_without_sim)

            # Determine actual dtype size (don't assume float32)
            dtype_size = data_array.dtype.itemsize

            # Check if data is dask-backed for more accurate estimation
            is_dask = hasattr(data_array.data, "chunks")

            # Memory per sim calculation:
            # 1. Input data: elements_per_sim * dtype_size
            # 2. Block maxima: ~1/365th of input (yearly blocks from daily data)
            # 3. Distribution fitting: small overhead for fitted parameters
            # 4. Intermediate arrays: 1-2x input size during computation

            input_size_per_sim_mb = (elements_per_sim * dtype_size) / BYTES_TO_MB_FACTOR

            # Block maxima is much smaller (time reduced from days to years)
            # Estimate time reduction factor
            time_size = data_array.sizes.get(
                "time", data_array.sizes.get("time_delta", 365)
            )
            block_reduction_factor = min(365, time_size) / max(1, time_size / 365)
            block_maxima_size_mb = input_size_per_sim_mb / block_reduction_factor

            # For dask arrays, input gets pulled in chunks during compute
            # GEV fitting is compute-heavy and needs substantial working memory
            # For non-dask, need input + block maxima + intermediates
            if is_dask:
                # Dask: input chunks + block maxima + GEV fitting working memory
                # GEV fitting can require significant working memory (3-5x block maxima)
                # Conservative estimate: ~2.5x input for compute-intensive fitting
                estimated_memory_per_sim_mb = (
                    input_size_per_sim_mb * 0.5 + block_maxima_size_mb * 3.0
                )  # Partial input + substantial fitting overhead
            else:
                # Non-dask: need input data + block maxima + intermediates
                estimated_memory_per_sim_mb = (
                    input_size_per_sim_mb + block_maxima_size_mb * 2.0
                )

            # Target using 50% of available memory for GEV fitting workloads
            # GEV is compute-intensive; leave headroom for OS and other processes
            target_memory_mb = available_memory_gb * 1000 * 0.5

            # Calculate batch size
            if estimated_memory_per_sim_mb > 0:
                estimated_batch_size = max(
                    1, int(target_memory_mb / estimated_memory_per_sim_mb)
                )
            else:
                estimated_batch_size = 1

            # Clamp to reasonable bounds
            # Increased cap from 20 to allow better memory utilization
            batch_size = max(
                1,  # At least 1 simulation
                min(
                    estimated_batch_size,
                    50,  # Cap at 50 simulations per batch (increased from 20)
                    n_sims,  # Don't exceed total simulations
                ),
            )

            logger.info(
                "Memory analysis: %.1fGB available, ~%d elements/sim, "
                "input=%.0fMB, block_maxima=%.0fMB, estimated_total=%.0fMB/sim, "
                "dask=%s, batch size: %d",
                available_memory_gb,
                elements_per_sim,
                input_size_per_sim_mb,
                block_maxima_size_mb,
                estimated_memory_per_sim_mb,
                is_dask,
                batch_size,
            )

            return batch_size

        except ImportError:
            # Fallback if psutil not available - use very conservative batch size
            logger.warning("psutil not available, using conservative batch size of 2")
            return min(2, len(data_array.sim))

    def _process_simulation_batch(
        self,
        batch_data: xr.DataArray,
        block_maxima_kwargs: dict,
        batch_num: int = 1,
        total_batches: int = 1,
    ) -> xr.Dataset:
        """
        Process a single batch of simulations for 1-in-X analysis.

        Parameters
        ----------
        batch_data : xr.DataArray
            Data array containing a subset of simulations.
        block_maxima_kwargs : dict
            Keyword arguments for block maxima extraction.
        batch_num : int
            Current batch number (for progress display).
        total_batches : int
            Total number of batches (for progress display).

        Returns
        -------
        xr.Dataset
            Dataset with return values and p-values for this batch.
        """
        import time as time_module

        batch_start = time_module.time()

        # Check if we need spatial batching (for clipped data with many points)
        # Must do this BEFORE computing block maxima to avoid OOM
        spatial_dim = None
        spatial_size_check = 0
        if "closest_cell" in batch_data.dims:
            spatial_dim = "closest_cell"
            spatial_size_check = batch_data.sizes["closest_cell"]
        elif "points" in batch_data.dims:
            spatial_dim = "points"
            spatial_size_check = batch_data.sizes["points"]

        # If we have many spatial points, process them in chunks BEFORE block maxima
        SPATIAL_BATCH_SIZE = 100  # Process 100 points at a time (reduced for safety)

        if spatial_dim and spatial_size_check > SPATIAL_BATCH_SIZE:
            # Process spatial chunks sequentially - this avoids loading all data at once
            return_data, conf_int_lower_limit, conf_int_upper_limit, p_values = (
                self._fit_with_early_spatial_batching(
                    batch_data, block_maxima_kwargs, spatial_dim, SPATIAL_BATCH_SIZE
                )
            )
        else:
            # Small enough to process all at once
            # Step 1: Extract block maxima (keep as dask if possible)
            logger.info("Extracting block maxima...")
            step_start = time_module.time()
            block_maxima = _get_block_maxima_optimized(
                batch_data, **block_maxima_kwargs
            )
            block_maxima = block_maxima.squeeze()
            logger.debug(
                "Block maxima extraction took %.1fs", time_module.time() - step_start
            )

            # Show block maxima shape (estimate without computing)
            n_years = block_maxima.sizes.get(
                "time", block_maxima.sizes.get("time_delta", 0)
            )
            spatial_size = np.prod(
                [
                    s
                    for d, s in block_maxima.sizes.items()
                    if d not in ["time", "time_delta", "sim"]
                ]
            )
            logger.info(
                "Block maxima shape: %s (%d years × %d gridcells)",
                dict(block_maxima.sizes),
                n_years,
                spatial_size,
            )

            # Determine the time dimension to reduce over
            time_dim = "time" if "time" in block_maxima.dims else "time_delta"

            # Step 2: Fit distributions
            n_fits = int(
                np.prod([s for d, s in block_maxima.sizes.items() if d != time_dim])
            )
            logger.info(
                "Fitting %s distributions to %d locations...",
                self.distribution.upper(),
                n_fits,
            )

            return_data, conf_int_lower_limit, conf_int_upper_limit, p_values = (
                self._fit_distributions_vectorized(block_maxima, time_dim)
            )

        # If goodness-of-fit test is not requested, set p_values to None
        if not self.goodness_of_fit_test:
            p_values = None

        # Assign return periods as coordinates
        if self.return_periods is not UNSET:
            return_data = return_data.assign_coords(one_in_x=self.return_periods)
            conf_int_lower_limit = conf_int_lower_limit.assign_coords(
                one_in_x=self.return_periods
            )
            conf_int_upper_limit = conf_int_upper_limit.assign_coords(
                one_in_x=self.return_periods
            )
        elif self.return_values is not UNSET:
            return_data = return_data.assign_coords(one_in_x=self.return_values)
            conf_int_lower_limit = conf_int_lower_limit.assign_coords(
                one_in_x=self.return_values
            )
            conf_int_upper_limit = conf_int_upper_limit.assign_coords(
                one_in_x=self.return_values
            )

        # Step 4: Create result dataset
        logger.info("Creating result dataset...")
        step_start = time_module.time()
        result_ds = self._create_one_in_x_result_dataset(
            return_data,
            conf_int_lower_limit,
            conf_int_upper_limit,
            p_values,
            batch_data,
        )
        logger.debug(
            "Result dataset creation took %.1fs", time_module.time() - step_start
        )

        # Batch summary
        batch_elapsed = time_module.time() - batch_start
        logger.info(
            "Batch %d/%d complete (%.1fs total)",
            batch_num,
            total_batches,
            batch_elapsed,
        )

        return result_ds

    def _fit_and_conf_int_1d(
        self,
        block_maxima_1d: np.ndarray,
        return_periods: np.ndarray = UNSET,
        return_values: np.ndarray = UNSET,
        block_size: int = 1,
        bootstrap_runs: int = 100,
        conf_int_lower_bound: float = 2.5,
        conf_int_upper_bound: float = 97.5,
        distr: str = "gev",
        extremes_type: str = "max",
        get_p_value: bool = False,
        compute_conf_int: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Fit one block maxima series and, optionally, bootstrap its confidence interval.

        Parameters
        ----------
        block_maxima_1d : np.ndarray
            1D array of block maxima values (e.g., annual maxima).
        return_periods : np.ndarray
            Array of return periods in years (e.g., [10, 25, 50, 100]).
        return_values : np.ndarray
            Array of return values in data units.
        block_size : int
            block size, in years, of the provided block maximum series
        bootstrap_runs : int
            Number of bootstrap samples
        conf_int_lower_bound : float
            Confidence interval lower bound
        conf_int_upper_bound : float
            Confidence interval upper bound
        distr : str, optional
            Distribution type for fitting. Options: "gev", "gumbel", "weibull",
            "pearson3", "genpareto", "gamma". Default: "gev".
        extremes_type : str, optional
            Type of extremes: "max" for maxima, "min" for minima. Default: "max".
        get_p_value : bool, optional
            Whether to calculate and return p-value from KS test. Default: False.
        compute_conf_int: bool, optional
            True to generate confidence intervals
        rng : np.random.Generator, optional
            Random generator for bootstrap resampling. Default: a fresh unseeded one.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray, float]
            Tuple containing:
            - return_values or return_periods: Array of return values or periods for each return period
            - conf_int_lower_limit: Lower limit of confidence interval
            - conf_int_upper_limit: Upper limit of confidence interval
            - p_value: P-value from Kolmogorov-Smirnov test (np.nan if not calculated)
        """
        return_data, p_value = self._fit_return_variable_1d(
            block_maxima_1d,
            return_periods=return_periods,
            return_values=return_values,
            distr=distr,
            block_size=block_size,
            extremes_type=extremes_type,
            get_p_value=get_p_value,
        )
        if not compute_conf_int or np.all(np.isnan(return_data)):
            nan_like = np.full_like(return_data, np.nan, dtype=float)
            return return_data, nan_like, nan_like, p_value

        ci_lower, ci_upper = self._conf_int(
            block_maxima_1d,
            return_periods=return_periods,
            return_values=return_values,
            distr=distr,
            bootstrap_runs=bootstrap_runs,
            conf_int_lower_bound=conf_int_lower_bound,
            conf_int_upper_bound=conf_int_upper_bound,
            block_size=block_size,
            extremes_type=extremes_type,
            rng=rng,
        )

        return return_data, ci_lower, ci_upper, p_value

    def _fit_distributions_vectorized(
        self, block_maxima: xr.DataArray, time_dim: str
    ) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
        """
        Fit distributions using vectorized apply_ufunc.

        Parameters
        ----------
        block_maxima : xr.DataArray
            Block maxima data with time dimension
        time_dim : str
            Name of the time dimension

        Returns
        -------
        tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]
            Return values, confidence intervals, and p-values arrays
        """
        # Compute block maxima to numpy first (small after yearly aggregation)
        if hasattr(block_maxima.data, "compute"):
            block_maxima = block_maxima.compute()

        return self._apply_fit(block_maxima, time_dim)

    def _apply_fit(
        self, block_maxima: xr.DataArray, time_dim: str
    ) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
        """
        Fit the configured distribution to every series in in-memory block maxima.

        Parameters
        ----------
        block_maxima : xr.DataArray
            Computed (non-dask) block maxima with a time dimension.
        time_dim : str
            Name of the time dimension to fit along.

        Returns
        -------
        tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]
            Return data, confidence interval lower and upper limits, and p-values.
        """
        return xr.apply_ufunc(
            self._fit_block_maxima_array,
            block_maxima,
            input_core_dims=[[time_dim]],
            output_core_dims=[["one_in_x"], ["one_in_x"], ["one_in_x"], []],
        )

    def _fit_block_maxima_array(
        self, block_maxima: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit every series of an N-D block maxima array, in parallel when worthwhile.

        Parameters
        ----------
        block_maxima : np.ndarray
            Block maxima with time as the last axis.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            Return data and confidence interval limits shaped
            (..., n_one_in_x), and p-values shaped (...).
        """
        leading_shape = block_maxima.shape[:-1]
        series = block_maxima.reshape(-1, block_maxima.shape[-1])
        n_series = series.shape[0]
        first_index = self._next_series_index
        self._next_series_index += n_series

        n_workers = self._resolve_n_workers(n_series)
        if n_workers == 1:
            results = self._fit_series(series, first_index)
        else:
            logger.info(
                "Fitting %d series on %d worker processes...", n_series, n_workers
            )
            groups = np.array_split(np.arange(n_series), min(n_series, n_workers * 4))
            parts = Parallel(n_jobs=n_workers)(
                delayed(self._fit_series)(series[idx], first_index + idx[0])
                for idx in groups
            )
            results = tuple(np.concatenate(arrays) for arrays in zip(*parts))

        return tuple(r.reshape(leading_shape + r.shape[1:]) for r in results)

    def _fit_series(
        self, series: np.ndarray, first_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit each row of a 2-D (series, time) block maxima array.

        Parameters
        ----------
        series : np.ndarray
            Block maxima with one series per row.
        first_index : int
            Position of the first row among all series fitted since the bootstrap
            streams were last reset; keys each row's random stream.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            Return data and confidence interval limits shaped
            (n_series, n_one_in_x), and p-values shaped (n_series,).
        """
        compute_conf_int = self.conf_int_lower_bound is not UNSET
        n_outputs = len(
            self.return_periods
            if self.return_periods is not UNSET
            else self.return_values
        )
        return_data = np.full((len(series), n_outputs), np.nan)
        lower = np.full_like(return_data, np.nan)
        upper = np.full_like(return_data, np.nan)
        p_values = np.full(len(series), np.nan)

        for i, block_maxima_1d in enumerate(series):
            rng = None
            if compute_conf_int:
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        self._bootstrap_entropy, spawn_key=(first_index + i,)
                    )
                )
            return_data[i], lower[i], upper[i], p_values[i] = self._fit_and_conf_int_1d(
                block_maxima_1d,
                return_periods=self.return_periods,
                return_values=self.return_values,
                block_size=self.block_size,
                bootstrap_runs=self.bootstrap_runs,
                conf_int_lower_bound=self.conf_int_lower_bound,
                conf_int_upper_bound=self.conf_int_upper_bound,
                distr=self.distribution,
                extremes_type=self.extremes_type,
                get_p_value=self.goodness_of_fit_test,
                compute_conf_int=compute_conf_int,
                rng=rng,
            )

        return return_data, lower, upper, p_values

    def _resolve_n_workers(self, n_series: int) -> int:
        """
        Choose how many worker processes to fit n_series with.

        Parameters
        ----------
        n_series : int
            Number of block maxima series to fit.

        Returns
        -------
        int
            Number of workers; 1 means fit serially in this process.
        """
        if self.n_workers != "auto":
            return max(1, min(self.n_workers, n_series))

        fits_per_series = 1
        if self.conf_int_lower_bound is not UNSET:
            fits_per_series += self.bootstrap_runs
        if n_series * fits_per_series < ONE_IN_X_PARALLEL_MIN_FITS:
            return 1
        return max(1, min(cpu_count(), n_series))

    def _fit_with_early_spatial_batching(
        self,
        batch_data: xr.DataArray,
        block_maxima_kwargs: dict,
        spatial_dim: str,
        batch_size: int,
    ) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
        """
        Fit distributions with EARLY spatial batching - before computing block maxima.

        This is critical for memory safety: we select a spatial chunk FIRST,
        then compute block maxima for just that chunk, then fit distributions.
        This avoids loading the entire raw dataset into memory.

        Parameters
        ----------
        batch_data : xr.DataArray
            Raw data (before block maxima) with spatial dimension
        block_maxima_kwargs : dict
            Keyword arguments for block maxima extraction
        spatial_dim : str
            Name of the spatial dimension to batch over
        batch_size : int
            Number of spatial points to process at once

        Returns
        -------
        tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]
            Return values, confidence intervals, and p-values arrays
        """
        n_spatial = batch_data.sizes[spatial_dim]
        n_batches = int(np.ceil(n_spatial / batch_size))

        logger.info(
            "Processing %d spatial points in %d chunks of %d (early spatial batching)...",
            n_spatial,
            n_batches,
            batch_size,
        )

        return_data_list = []
        conf_int_lower_limit_list = []
        conf_int_upper_limit_list = []
        p_values_list = []

        step_start = time_module.time()

        # Use tqdm progress bar when logger is too quiet to show INFO messages
        use_tqdm = logger.getEffectiveLevel() > logging.INFO
        spatial_iter = (
            tqdm(range(n_batches), desc="Spatial chunks")
            if use_tqdm
            else range(n_batches)
        )

        for i in spatial_iter:
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, n_spatial)

            # Step 1: Select spatial chunk BEFORE any computation
            chunk_data = batch_data.isel({spatial_dim: slice(start_idx, end_idx)})

            # Step 2: Compute block maxima for just this chunk (much smaller!)
            chunk_block_maxima = _get_block_maxima_optimized(
                chunk_data, **block_maxima_kwargs
            )
            chunk_block_maxima = chunk_block_maxima.squeeze()

            # Compute to memory (now it's small: e.g., 10 sims × 2 WL × 30 years × 100 points)
            if hasattr(chunk_block_maxima.data, "compute"):
                chunk_block_maxima = chunk_block_maxima.compute()

            # Determine time dimension
            time_dim = "time" if "time" in chunk_block_maxima.dims else "time_delta"

            # Step 3: Fit distributions for this spatial chunk
            (
                chunk_return_data,
                chunk_conf_int_lower_limit,
                chunk_conf_int_upper_limit,
                chunk_p_values,
            ) = self._apply_fit(chunk_block_maxima, time_dim)

            return_data_list.append(chunk_return_data)
            conf_int_lower_limit_list.append(chunk_conf_int_lower_limit)
            conf_int_upper_limit_list.append(chunk_conf_int_upper_limit)
            p_values_list.append(chunk_p_values)

            # Clean up chunk data
            del chunk_data, chunk_block_maxima
            gc.collect()

            # Progress update every 2 chunks or at the end
            if (i + 1) % 2 == 0 or i == n_batches - 1:
                elapsed = time_module.time() - step_start
                rate = (end_idx) / elapsed if elapsed > 0 else 0
                remaining = (n_spatial - end_idx) / rate if rate > 0 else 0
                logger.debug(
                    "Chunk %d/%d: %d/%d points (%.1fs elapsed, ~%.0fs remaining)",
                    i + 1,
                    n_batches,
                    end_idx,
                    n_spatial,
                    elapsed,
                    remaining,
                )

        # Concatenate results along spatial dimension
        logger.info("Concatenating %d chunk results...", n_batches)
        return_data = xr.concat(return_data_list, dim=spatial_dim)
        conf_int_lower_limit = xr.concat(conf_int_lower_limit_list, dim=spatial_dim)
        conf_int_upper_limit = xr.concat(conf_int_upper_limit_list, dim=spatial_dim)
        p_values = xr.concat(p_values_list, dim=spatial_dim)

        # Clean up
        del (
            return_data_list,
            conf_int_lower_limit_list,
            conf_int_upper_limit_list,
            p_values_list,
        )
        gc.collect()

        total_time = time_module.time() - step_start
        logger.info("Spatial processing complete (%.1fs total)", total_time)

        return return_data, conf_int_lower_limit, conf_int_upper_limit, p_values

    def _preprocess_variable_for_one_in_x(
        self, data: xr.DataArray, var_name: str
    ) -> xr.DataArray:
        """
        Apply variable-specific preprocessing for 1-in-X calculations.

        Parameters
        ----------
        data : xr.DataArray
            Input data array
        var_name : str
            Variable name for preprocessing logic

        Returns
        -------
        xr.DataArray
            Preprocessed data array
        """
        # Apply precipitation-specific preprocessing
        var_lower = var_name.lower()
        is_precipitation = "precipitation" in var_lower or var_lower == "pr"
        if is_precipitation:
            preprocessing = self.variable_preprocessing.get("precipitation", {})

            # Aggregate to daily if needed and requested
            if preprocessing.get("daily_aggregation", True) and (
                "1hr" in str(data.attrs.get("frequency", "")).lower()
                or "hourly" in str(data.attrs.get("frequency", "")).lower()
            ):
                data = data.resample(time="1D").sum()
                data.attrs["frequency"] = "day"

            # Remove trace precipitation
            if preprocessing.get("remove_trace", True):
                threshold = preprocessing.get("trace_threshold", 1e-10)
                data = data.where(data > threshold, drop=True)

        return data

    def update_context(self, context: dict[str, Any]) -> None:
        """
        Update the context with information about the transformation.

        Parameters
        ----------
        context : dict[str, Any]
            Parameters for processing the data.

        Note
        ----
        The context is updated in place. This method does not return anything.
        """
        if _NEW_ATTRS_KEY not in context:
            context[_NEW_ATTRS_KEY] = {}

        # Build description based on what was calculated
        description_parts = []

        if self.thresholds is not UNSET:
            # Threshold exceedance calculations
            cfg = self.thresholds
            duration_str = (
                f" with {cfg['duration'][0]} consecutive {cfg['duration'][1]}(s) required"
                if cfg["duration"] is not UNSET
                else ""
            )
            description_parts.append(
                f"Threshold exceedance count (value={cfg['threshold_value']}, "
                f"direction='{cfg['threshold_direction']}', "
                f"period={cfg['period']}){duration_str} was calculated"
            )
            transformation_description = (
                f"Process '{self.name}' applied to the data. "
                f"{' and '.join(description_parts)}."
            )
        elif self.one_in_x_config is not UNSET:
            # 1-in-X calculations
            if self.return_periods is not UNSET:
                return_periods_str = ", ".join(map(str, self.return_periods))
                description_parts.append(
                    f"1-in-X return values for periods [{return_periods_str}] were "
                    f"calculated using {self.distribution} distribution with "
                    f"{self.extremes_type} extremes over {self.event_duration[0]} {self.event_duration[1]} events"
                )
            elif self.return_values is not UNSET:
                return_values_str = ", ".join(map(str, self.return_values))
                description_parts.append(
                    f"1-in-X return periods for values [{return_values_str}] were "
                    f"calculated using {self.distribution} distribution with "
                    f"{self.extremes_type} extremes over {self.event_duration[0]} {self.event_duration[1]} events"
                )
            transformation_description = (
                f"Process '{self.name}' applied to the data. "
                f"{' and '.join(description_parts)}."
            )
        else:
            # Regular metric calculations
            if self.percentiles is not UNSET:
                description_parts.append(
                    f"Percentiles {self.percentiles} were calculated"
                )

            if not self.percentiles_only:
                description_parts.append(f"Metric '{self.metric}' was calculated")

            transformation_description = (
                f"Process '{self.name}' applied to the data. "
                f"{' and '.join(description_parts)} along dimension(s): {self.dim}."
            )

        context[_NEW_ATTRS_KEY][self.name] = transformation_description

    def set_data_accessor(self, catalog: DataCatalog) -> None:
        """
        Set the data accessor for the processor.

        Parameters
        ----------
        catalog : DataCatalog
            The data catalog to use for accessing data.

        Note
        ----
        This processor does not require data access, so this is a placeholder.
        """
        # This processor does not require data access
        self._catalog = catalog

    def _create_one_in_x_result_dataset(
        self,
        ret_vals: xr.DataArray,
        conf_int_lower_limit: xr.DataArray,
        conf_int_upper_limit: xr.DataArray,
        p_vals: xr.DataArray | None,
        data_array: xr.DataArray,
    ) -> xr.Dataset:
        """
        Create the final result dataset for 1-in-X calculations.

        Parameters
        ----------
        ret_vals : xr.DataArray
            Return values or periods DataArray
        conf_int_lower_limit : xr.DataArray
            Lower bound of return variable confidence interval
        conf_int_upper_limit: xr.DataArray
            Upper bound of return variable confidence interval
        p_vals : xr.DataArray | None
            P-values DataArray
        data_array : xr.DataArray
            Input data array for attributes

        Returns
        -------
        xr.Dataset
            Return levels have the source units, periods are in years, and
            probabilities and p-values are dimensionless. Confidence bounds
            have the same units as their estimates.
        """
        if self.return_periods is not UNSET:
            result = xr.Dataset(
                {
                    "return_values": ret_vals,
                    "conf_int_lower_limit": conf_int_lower_limit,
                    "conf_int_upper_limit": conf_int_upper_limit,
                }
            )
        elif self.return_values is not UNSET:
            result = xr.Dataset(
                {
                    "return_periods": ret_vals,
                    "conf_int_period_lower_limit": conf_int_lower_limit,
                    "conf_int_period_upper_limit": conf_int_upper_limit,
                    # Will return np.inf if demoninator is zero (often indicates
                    # a bad distribution fit)
                    "return_probabilities": 1.0 / ret_vals,
                    "conf_int_prob_lower_limit": 1.0 / conf_int_upper_limit,
                    "conf_int_prob_upper_limit": 1.0 / conf_int_lower_limit,
                }
            )

        if p_vals is not None:
            result["p_values"] = p_vals

        # Add attributes
        result.attrs.update(
            {
                "groupby": f"{self.event_duration[0]} {self.event_duration[1]}",
                "fitted_distr": self.distribution,
                "sample_size": len(data_array.time),
            }
        )

        if "one_in_x" in result.coords:
            if self.return_periods is not UNSET:
                result.coords["one_in_x"].attrs.update(
                    {
                        "long_name": "return period",
                        "description": (
                            "1-in-X return period in years for the fitted "
                            f"{self.distribution} extreme-value distribution"
                        ),
                        "units": "year",
                    }
                )
            elif self.return_values is not UNSET:
                result.coords["one_in_x"].attrs.update(
                    {
                        "long_name": "return value",
                        "description": (
                            "Threshold whose 1-in-X return period is estimated "
                            f"from the fitted {self.distribution} extreme-value "
                            "distribution"
                        ),
                    }
                )

        if self.conf_int_upper_bound is UNSET:
            # Do not return confidence limit variables
            conf_list = [
                "conf_int_period_lower_limit",
                "conf_int_prob_lower_limit",
                "conf_int_lower_limit",
                "conf_int_period_upper_limit",
                "conf_int_prob_upper_limit",
                "conf_int_upper_limit",
            ]
            result = result.drop_vars(conf_list, errors="ignore")
        else:
            # Add confidence level to attributes
            for dataarray in [
                "conf_int_period_lower_limit",
                "conf_int_prob_lower_limit",
                "conf_int_lower_limit",
            ]:
                if dataarray in result:
                    result[dataarray].attrs[
                        "confidence_interval_lower_bound"
                    ] = f"{self.conf_int_lower_bound}th percentile"
            for dataarray in [
                "conf_int_period_upper_limit",
                "conf_int_prob_upper_limit",
                "conf_int_upper_limit",
            ]:
                if dataarray in result:
                    result[dataarray].attrs[
                        "confidence_interval_upper_bound"
                    ] = f"{self.conf_int_upper_bound}th percentile"

        # Fitting can carry the source attributes onto unrelated statistics.
        source_units = data_array.attrs.get("units")
        units = {
            "return_values": source_units,
            "conf_int_lower_limit": source_units,
            "conf_int_upper_limit": source_units,
            "return_periods": "year",
            "conf_int_period_lower_limit": "year",
            "conf_int_period_upper_limit": "year",
            "return_probabilities": "1",
            "conf_int_prob_lower_limit": "1",
            "conf_int_prob_upper_limit": "1",
            "p_values": "1",
        }
        for name, variable in result.data_vars.items():
            if units[name] is None:
                variable.attrs.pop("units", None)
            else:
                variable.attrs["units"] = units[name]

        return result
