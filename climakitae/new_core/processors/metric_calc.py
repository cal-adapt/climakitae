"""
DataProcessor MetricCalc
"""

import logging
from typing import Any, Iterable

import numpy as np
import xarray as xr

from climakitae.core.constants import (
    _NEW_ATTRS_KEY,
    PERCENTILE_TO_QUANTILE_FACTOR,
    UNSET,
)
from climakitae.new_core.data_access.data_access import DataCatalog
from climakitae.new_core.processors._one_in_x import _OneInXMixin
from climakitae.new_core.processors.abc_data_processor import (
    DataProcessor,
    register_processor,
)
from climakitae.util.utils import add_dummy_time_to_wl

logger = logging.getLogger(__name__)


@register_processor("metric_calc", priority=7500)
class MetricCalc(_OneInXMixin, DataProcessor):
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
