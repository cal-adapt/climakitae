"""
Validator for parameters provided to MetricCalc Processor.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np

from climakitae.core.constants import UNSET
from climakitae.new_core.param_validation.abc_param_validation import (
    register_processor_validator,
)
from climakitae.new_core.param_validation.param_validation_tools import (
    _validate_option_keys,
)

# Module logger
logger = logging.getLogger(__name__)


@register_processor_validator("metric_calc")
def validate_metric_calc_param(
    value: dict[str, Any], **kwargs: Any
) -> bool:  # noqa: ARG001
    """
    Validate the parameters provided to the MetricCalc Processor.

    Parameters
    ----------
    value : dict[str, Any]
        Configuration dictionary with the following supported keys:

        Basic Metrics:
        - metric (str, optional): Metric to calculate. Supported values:
          "min", "max", "mean", "median". Default: "mean"
        - percentiles (list, optional): List of percentiles to calculate (0-100).
          Default: None
        - percentiles_only (bool, optional): If True and percentiles are specified,
          only calculate percentiles (skip metric). Default: False
        - dim (str or list, optional): Dimension(s) along which to calculate the metric/percentiles.
          Default: "time"
        - skipna (bool, optional): Whether to skip NaN values in calculations. Default: True
        - by_variable (dict, optional): Basic metric settings keyed by selected
          variable name, overriding shared settings.
        - thresholds, one_in_x: Not supported for multi-variable queries.

    Returns
    -------
    bool
        True if all parameters are valid, False otherwise
    """
    if not isinstance(value, dict):
        logger.warning(
            "\n\nMetricCalc Processor expects a dictionary configuration. "
            "\nPlease check the configuration."
        )
        return False

    if not _validate_option_keys(
        value,
        "metric_calc",
        {
            "metric",
            "percentiles",
            "percentiles_only",
            "dim",
            "dims",
            "keepdims",
            "skipna",
            "by_variable",
            "one_in_x",
            "thresholds",
        },
    ):
        return False

    # Extract parameters for validation
    metric = value.get("metric", "mean")
    percentiles = value.get("percentiles", UNSET)
    percentiles_only = value.get("percentiles_only", False)
    dim = value.get("dims", value.get("dim", "time"))
    skipna = value.get("skipna", True)
    by_variable = value.get("by_variable", UNSET)
    has_shared_percentiles = percentiles is not UNSET and percentiles is not None
    if isinstance(percentiles, (list, np.ndarray)):
        has_shared_percentiles = len(percentiles) > 0
    base_percentiles_only = percentiles_only
    if (
        isinstance(by_variable, Mapping)
        and by_variable
        and percentiles_only is True
        and not has_shared_percentiles
    ):
        base_percentiles_only = False

    if not _validate_basic_metric_parameters(
        metric, percentiles, base_percentiles_only, dim, skipna
    ):
        return False

    query = kwargs.get("query", {})
    selected_variables = query.get("variable_id") if isinstance(query, dict) else None
    if isinstance(selected_variables, str):
        selected_variables = [selected_variables]
    elif isinstance(selected_variables, (list, tuple)):
        selected_variables = list(selected_variables)
    else:
        selected_variables = None

    if by_variable is not UNSET:
        if not isinstance(by_variable, Mapping):
            logger.warning(
                "\n\n'by_variable' must map variable names to metric configs."
            )
            return False

        invalid_targets = [
            target
            for target in by_variable
            if not isinstance(target, str) or not target.strip()
        ]
        if invalid_targets:
            logger.warning(
                "\n\n'by_variable' keys must be non-empty variable names: %s.",
                sorted(invalid_targets, key=str),
            )
            return False

        if selected_variables is not None:
            unknown_targets = set(by_variable) - set(selected_variables)
            if unknown_targets:
                logger.warning(
                    "\n\n'by_variable' targets are not selected variables: %s.",
                    sorted(unknown_targets, key=str),
                )
                return False

        shared_config = {
            "metric": metric,
            "percentiles": percentiles,
            "percentiles_only": percentiles_only,
            "dim": dim,
            "skipna": skipna,
        }
        supported_variable_keys = set(shared_config)
        for variable_name, variable_config in by_variable.items():
            if not isinstance(variable_config, Mapping):
                logger.warning(
                    "\n\nMetricCalc configuration for variable '%s' must be a mapping.",
                    variable_name,
                )
                return False

            if not _validate_option_keys(
                variable_config,
                f"metric_calc.by_variable.{variable_name}",
                supported_variable_keys | {"dims"},
            ):
                return False

            config = {**shared_config, **variable_config}
            config["dim"] = variable_config.get(
                "dims", variable_config.get("dim", config["dim"])
            )
            if not _validate_basic_metric_parameters(
                config["metric"],
                config["percentiles"],
                config["percentiles_only"],
                config["dim"],
                config["skipna"],
            ):
                return False

    one_in_x_config = value.get("one_in_x", UNSET)
    thresholds_config = value.get("thresholds", UNSET)
    multi_variable_query = (
        isinstance(selected_variables, list) and len(selected_variables) > 1
    )

    if multi_variable_query and (
        one_in_x_config is not UNSET or thresholds_config is not UNSET
    ):
        logger.warning(
            "\n\nThreshold and one_in_x modes are not supported for multi-variable "
            "metric_calc queries."
        )
        return False

    if one_in_x_config is not UNSET and thresholds_config is not UNSET:
        logger.warning("\n\nCannot set both 'thresholds' and 'one_in_x'. Choose one.")
        return False

    if thresholds_config is not UNSET and "metric" in value:
        logger.warning("\n\nCannot set both 'thresholds' and 'metric'. Choose one.")
        return False

    if thresholds_config is not UNSET and percentiles is not UNSET:
        logger.warning(
            "\n\nCannot set both 'thresholds' and 'percentiles'. Choose one."
        )
        return False

    if one_in_x_config is not UNSET:
        if not _validate_one_in_x_parameters(one_in_x_config):
            return False

    if thresholds_config is not UNSET:
        if not _validate_threshold_parameters(thresholds_config):
            return False

    return True  # All parameters are valid


def _validate_basic_metric_parameters(
    metric: str,
    percentiles: list | None,
    percentiles_only: bool,
    dim: str | list,
    skipna: bool,
) -> bool:
    """Validate parameters for basic metric calculations."""
    valid_metrics = ["min", "max", "mean", "median", "sum"]

    # Validate metric
    if metric not in valid_metrics:
        logger.warning(
            f"\n\nInvalid metric '{metric}'. "
            f"\nSupported metrics are: {valid_metrics}"
        )
        return False

    # Validate percentiles
    if percentiles is not None and percentiles is not UNSET:
        if isinstance(percentiles, np.ndarray):
            percentiles = percentiles.tolist()
        if not isinstance(percentiles, list):
            logger.warning(
                f"\n\nPercentiles must be a list or numpy array, got {type(percentiles)}. "
                "\nPlease check the configuration."
            )
            return False

        for p in percentiles:
            if not isinstance(p, (int, float)) or not (0 <= p <= 100):
                logger.warning(
                    f"\n\nInvalid percentile value '{p}'. "
                    "\nPercentiles must be numbers between 0 and 100."
                )
                return False

    # Validate dim type
    if not isinstance(dim, (str, list)):
        logger.warning(
            f"\n\nParameter 'dim' must be a string or list, got {type(dim)}. "
            "\nPlease check the configuration."
        )
        return False

    if isinstance(dim, list):
        for d in dim:
            if not isinstance(d, str):
                logger.warning(
                    "\n\nAll dimension names must be strings. "
                    "\nPlease check the configuration."
                )
                return False

    # Validate boolean parameters
    for param_name, param_value in [
        ("percentiles_only", percentiles_only),
        ("skipna", skipna),
    ]:
        if not isinstance(param_value, bool):
            logger.warning(
                f"\n\nParameter '{param_name}' must be a boolean, got {type(param_value)}. "
                "\nPlease check the configuration."
            )
            return False

    # Validate percentiles_only logic
    if percentiles_only and (
        percentiles is None or percentiles is UNSET or percentiles == []
    ):
        logger.warning(
            "\n\npercentiles_only=True requires percentiles to be specified. "
            "\nPlease provide a list of percentiles or set percentiles_only=False."
        )
        return False

    return True


def _validate_one_in_x_parameters(one_in_x_config: dict) -> bool:
    """Validate parameters for 1-in-X calculations."""
    if not isinstance(one_in_x_config, dict):
        logger.warning(
            "\n\none_in_x configuration must be a dictionary. "
            "\nPlease check the configuration."
        )
        return False

    if not _validate_option_keys(
        one_in_x_config,
        "metric_calc.one_in_x",
        {
            "return_periods",
            "return_values",
            "distribution",
            "extremes_type",
            "event_duration",
            "grouped_duration",
            "block_size",
            "goodness_of_fit_test",
            "alpha",
            "bootstrap_runs",
            "bootstrap_seed",
            "n_workers",
            "print_goodness_of_fit",
            "variable_preprocessing",
            "check_ess",
        },
    ):
        return False

    # Extract parameters with defaults
    return_periods = one_in_x_config.get("return_periods")
    return_values = one_in_x_config.get("return_values")
    distribution = one_in_x_config.get("distribution", "gev")
    extremes_type = one_in_x_config.get("extremes_type", "max")
    event_duration = one_in_x_config.get("event_duration", (1, "day"))
    grouped_duration = one_in_x_config.get("grouped_duration", UNSET)
    block_size = one_in_x_config.get("block_size", 1)
    goodness_of_fit_test = one_in_x_config.get("goodness_of_fit_test", True)
    alpha = one_in_x_config.get("alpha", UNSET)
    bootstrap_runs = one_in_x_config.get("bootstrap_runs", 100)
    bootstrap_seed = one_in_x_config.get("bootstrap_seed", None)
    n_workers = one_in_x_config.get("n_workers", "auto")
    print_goodness_of_fit = one_in_x_config.get("print_goodness_of_fit", True)
    variable_preprocessing = one_in_x_config.get("variable_preprocessing", {})
    check_ess = one_in_x_config.get("check_ess", True)

    # Validate return_periods (required parameter)
    if return_periods is None and return_values is None:
        logger.warning(
            "\n\nEither return_periods or return_values is required for 1-in-X calculations."
            "\nPlease provide a list of return periods (e.g., [10, 25, 50, 100])"
            "\nor a list of return values (e.g. [90, 95, 100])."
        )
        return False

    if return_periods is not None and return_values is not None:
        logger.warning(
            "\n\nCannot set both 'return_periods' and 'return_values'. Choose one."
        )
        return False

    if return_periods is not None:
        return_param = return_periods
    elif return_values is not None:
        return_param = return_values

    # Check that parameter data type is one that can be converted to np.array
    match return_param:
        case np.ndarray():
            return_param = return_param
        case float() | int():
            return_param = np.array([return_param])
        case list() | tuple():
            return_param = np.array(return_param)

    if not isinstance(return_param, np.ndarray):
        logger.warning(
            "\n\nreturn_periods or return_values must be convertible to numpy array. "
            "\nPlease check the configuration."
        )
        return False

    # Check for valid return period entries (must be positive integer for # of years)
    # Skip this check if the return_param array contains return values, as return values
    # are allowed to be floats and/or negative values (for example, a negative temperature)
    if return_periods is not None:
        for rp in return_param:
            if not isinstance(rp, (int, float, np.integer, np.floating)) or rp < 1:
                logger.warning(
                    "\n\nAll return periods must be numbers >= 1, got %s (type: %s). "
                    "\nPlease check the configuration.",
                    rp,
                    type(rp),
                )
                return False

    # Validate distribution
    valid_distributions = ["gev", "genpareto", "gamma"]
    if distribution not in valid_distributions:
        logger.warning(
            "\n\nInvalid distribution '%s'. " "\nSupported distributions are: %s",
            distribution,
            valid_distributions,
        )
        return False

    # Validate extremes_type
    valid_extremes = ["max", "min"]
    if extremes_type not in valid_extremes:
        logger.warning(
            "\n\nInvalid extremes_type '%s'. " "\nSupported types are: %s",
            extremes_type,
            valid_extremes,
        )
        return False

    # Validate event_duration
    if not isinstance(event_duration, tuple) or len(event_duration) != 2:
        logger.warning(
            "\n\nevent_duration must be a tuple of (int, str). "
            "\nExample: (1, 'day') or (6, 'hour')"
        )
        return False

    duration_num, duration_unit = event_duration
    if not isinstance(duration_num, int) or duration_num <= 0:
        logger.warning(
            "\n\nevent_duration number must be a positive integer. "
            "\nPlease check the configuration."
        )
        return False

    if duration_unit not in ["hour", "day"]:
        logger.warning(
            "\n\nevent_duration unit must be 'hour' or 'day'. "
            "\nPlease check the configuration."
        )
        return False

    # Validate grouped_duration
    if grouped_duration is not UNSET:
        if not isinstance(grouped_duration, tuple) or len(grouped_duration) != 2:
            logger.warning(
                "\n\ngrouped_duration must be a tuple of (int, str). "
                "\nExample: (1, 'day')"
            )
            return False

        duration_num, duration_unit = grouped_duration
        if not isinstance(duration_num, int) or duration_num <= 0:
            logger.warning(
                "\n\ngrouped_duration number must be a positive integer. "
                "\nPlease check the configuration."
            )
            return False

        # Only implemented to group days
        if duration_unit not in ["day"]:
            logger.warning(
                "\n\ngrouped_duration unit must be 'day'. "
                "\nPlease check the configuration."
            )
            return False

        # Must be used with event_duration = (1,'day')
        if event_duration != (1, "day"):
            logger.warning(
                "\n\ngrouped_duration requires event_duration=(1,'day'). "
                "\nPlease check the configuration."
            )
            return False

    # Validate block_size
    if not isinstance(block_size, int) or block_size <= 0:
        logger.warning(
            "\n\nblock_size must be a positive integer. "
            "\nPlease check the configuration."
        )
        return False

    # Validate confidence interval parameters alpha and bootstrap_runs
    if alpha is not UNSET:
        if not isinstance(alpha, float) or alpha <= 0 or alpha >= 1:
            logger.warning(
                "\n\nalpha must be a positive float less than 1. "
                "\nPlease check the configuration."
            )
            return False

    if not isinstance(bootstrap_runs, int) or bootstrap_runs <= 0:
        logger.warning(
            "\n\nbootstrap_runs must be a positive integer. "
            "\nPlease check the configuration."
        )
        return False

    if bootstrap_seed is not None and (
        isinstance(bootstrap_seed, bool)
        or not isinstance(bootstrap_seed, (int, np.integer))
        or bootstrap_seed < 0
    ):
        logger.warning(
            "\n\nbootstrap_seed must be a non-negative integer or None. "
            "\nPlease check the configuration."
        )
        return False

    if n_workers != "auto" and (
        isinstance(n_workers, bool)
        or not isinstance(n_workers, (int, np.integer))
        or n_workers < 1
    ):
        logger.warning(
            "\n\nn_workers must be 'auto' or a positive integer. "
            "\nPlease check the configuration."
        )
        return False

    # Validate boolean parameters
    for param_name, param_value in [
        ("goodness_of_fit_test", goodness_of_fit_test),
        ("print_goodness_of_fit", print_goodness_of_fit),
        ("check_ess", check_ess),
    ]:
        if not isinstance(param_value, bool):
            logger.warning(
                "\n\nParameter '%s' must be a boolean, got %s. "
                "\nPlease check the configuration.",
                param_name,
                type(param_value),
            )
            return False

    # Validate variable_preprocessing
    if not isinstance(variable_preprocessing, dict):
        logger.warning(
            "\n\nvariable_preprocessing must be a dictionary. "
            "\nPlease check the configuration."
        )
        return False

    preprocessing_path = "metric_calc.one_in_x.variable_preprocessing"
    if not _validate_option_keys(
        variable_preprocessing, preprocessing_path, {"precipitation"}
    ):
        return False
    precipitation = variable_preprocessing.get("precipitation", {})
    if not isinstance(precipitation, Mapping):
        logger.warning(
            "processes.%s.precipitation must be a mapping.", preprocessing_path
        )
        return False
    return _validate_option_keys(
        precipitation,
        f"{preprocessing_path}.precipitation",
        {"daily_aggregation", "remove_trace", "trace_threshold"},
    )


def _validate_threshold_parameters(thresholds_config: dict) -> bool:
    """Validate parameters for threshold exceedance calculations."""
    if not isinstance(thresholds_config, dict):
        logger.warning(
            "\n\nthresholds configuration must be a dictionary. "
            "\nPlease check the configuration."
        )
        return False

    if not _validate_option_keys(
        thresholds_config,
        "metric_calc.thresholds",
        {"threshold_value", "threshold_direction", "period", "duration"},
    ):
        return False

    valid_period_units = ("year", "month")
    valid_duration_units = ("year", "month", "day", "hour")

    # Validate threshold_value (required)
    threshold_value = thresholds_config.get("threshold_value")
    if threshold_value is None:
        logger.warning(
            "\n\nthreshold_value is required for threshold calculations. "
            "\nPlease provide a numeric threshold value."
        )
        return False
    if not isinstance(threshold_value, (int, float)):
        logger.warning(
            "\n\nthreshold_value must be a number (int or float), got %s. "
            "\nPlease check the configuration.",
            type(threshold_value),
        )
        return False
    if np.isnan(threshold_value):
        logger.warning(
            "\n\nthreshold_value must not be NaN. "
            "\nPlease provide a finite numeric value."
        )
        return False

    # Validate threshold_direction (required)
    threshold_direction = thresholds_config.get("threshold_direction")
    if threshold_direction not in ("above", "below"):
        logger.warning(
            "\n\nInvalid threshold_direction %r. " "\nMust be 'above' or 'below'.",
            threshold_direction,
        )
        return False

    # Validate period (optional): tuple(int, str)
    period = thresholds_config.get("period")
    if period is not None:
        if not isinstance(period, tuple) or len(period) != 2:
            logger.warning(
                "\n\nperiod must be a tuple of (int, str), e.g. (1, 'year'). "
                "\nPlease check the configuration."
            )
            return False
        period_num, period_unit = period
        if not isinstance(period_num, int) or period_num <= 0:
            logger.warning(
                "\n\nperiod number must be a positive integer. "
                "\nPlease check the configuration."
            )
            return False
        if period_unit not in valid_period_units:
            logger.warning(
                "\n\nperiod unit must be one of %s, got '%s'. "
                "\nPlease check the configuration.",
                valid_period_units,
                period_unit,
            )
            return False

    # Validate duration (optional): tuple(int, str)
    duration = thresholds_config.get("duration")
    if duration is not None:
        if not isinstance(duration, tuple) or len(duration) != 2:
            logger.warning(
                "\n\nduration must be a tuple of (int, str), e.g. (3, 'day'). "
                "\nPlease check the configuration."
            )
            return False
        duration_num, duration_unit = duration
        if not isinstance(duration_num, int) or duration_num <= 0:
            logger.warning(
                "\n\nduration number must be a positive integer. "
                "\nPlease check the configuration."
            )
            return False
        if duration_unit not in valid_duration_units:
            logger.warning(
                "\n\nduration unit must be one of %s, got '%s'. "
                "\nPlease check the configuration.",
                valid_duration_units,
                duration_unit,
            )
            return False

    return True
