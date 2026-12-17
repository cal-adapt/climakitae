"""Parameter validator for BiasAdjustModelToStation processor.

This module provides validation for parameters used with the BiasAdjustModelToStation
processor, which applies Quantile Delta Mapping (QDM) bias adjustment to gridded
climate data using historical weather station observations from the HDP
(Historical Data Platform) catalog.

The validator ensures:
- Valid station selection from available HDP stations
- Proper time slice specification for bias adjustment
- Valid QDM parameters (window, nquantiles, group, kind)
- Station metadata availability
- Compatibility between selected stations and data variables

Functions
---------
validate_bias_adjustment_station_data_param
    Main validation function for station bias adjustment parameters.

Examples
--------
>>> # Valid station bias adjustment parameters
>>> params = {
...     "stations": ["KSAC", "KSFO"],
...     "time_slice": (2030, 2060),
...     "window": 2160,
...     "nquantiles": 20
... }
>>> validate_bias_adjustment_station_data_param(params)
True

>>> # Invalid station name
>>> params = {"stations": ["InvalidStation"], "time_slice": (2030, 2060)}
>>> validate_bias_adjustment_station_data_param(params)
False

Notes
-----
- Station observational coverage varies per HDP station
- Currently only supports 't2' (WRF's native 2m temperature variable,
  matched to HDP's 'tas') or 'dew_point' (WRF's native dewpoint variable,
  matched to HDP's 'tdps', or 'tdps_derived' where 'tdps' isn't available)
"""

import logging
from typing import Any, Dict

import pandas as pd
from climakitae.core.constants import HAS_TAS_NETWORKS, HAS_TDPS_NETWORKS, UNSET
from climakitae.new_core.data_access.data_access import DataCatalog
from climakitae.new_core.param_validation.abc_param_validation import (
    register_processor_validator,
)
from climakitae.new_core.processors.bias_adjust_model_to_station import (
    _VARIABLE_ID_TO_HDP_VARIABLE,
    _resolve_historical_slice,
)
from climakitae.new_core.processors.processor_utils import (
    is_station_identifier,
    resolve_airport_code_to_hdp_station_id,
    resolve_hdp_stations,
)

# Module logger
logger = logging.getLogger(__name__)

# Maps an HDP variable to the set of networks known to provide it, keyed by
# the HDP variable name (see _VARIABLE_ID_TO_HDP_VARIABLE for the gridded
# variable_id -> HDP variable mapping).
_HAS_VARIABLE_NETWORKS = {"tas": HAS_TAS_NETWORKS, "tdps": HAS_TDPS_NETWORKS}


def _get_station_metadata() -> pd.DataFrame:
    """Get HDP station metadata from DataCatalog singleton.

    Uses the DataCatalog singleton to access the HDP catalog dataframe,
    avoiding the need for module-level globals.

    Returns
    -------
    pd.DataFrame
        The HDP catalog dataframe, with 'network_id' and 'station_id' columns.
    """
    catalog = DataCatalog()
    return catalog.hdp.df


def _get_airport_code_lookup_table() -> pd.DataFrame:
    """Get the legacy airport-code lookup table from DataCatalog singleton.

    This table doubles as an airport-code lookup for HDP ASOSAWOS
    stations, since its numeric station id matches the numeric suffix of the
    corresponding HDP `station_id`. See `resolve_airport_code_to_hdp_station_id`.

    Returns
    -------
    pd.DataFrame
        The legacy station lookup dataframe, with 'ID', 'station', and
        'station id' columns.
    """
    catalog = DataCatalog()
    return catalog["stations"]


@register_processor_validator("bias_adjust_model_to_station")
def validate_bias_adjustment_station_data_param(
    value: Any,
    query: Dict[str, Any] | None = None,
    **kwargs: Any,  # noqa: ARG001
) -> bool:
    """Validate parameters for BiasAdjustModelToStation processor.

    This function validates all parameters required for station bias adjustment:
    - Station selection (must exist in the HDP catalog, all in one network)
    - Historical slice (optional, must be valid years if provided)
    - QDM parameters (window, nquantiles, group, kind)
    - Variable compatibility (currently only temperature variables supported)

    Parameters
    ----------
    value : Any
        Dictionary containing station bias adjustment parameters. Expected keys:
        - stations: list[str] - Station names or codes (REQUIRED)
        - historical_slice: dict, optional - Historical training period, as
          a dict with exactly one of {"time": (start_year, end_year)} or
          {"warming_level": gwl} (default: {"time": (1981, 2010)}); must
          resolve to exactly 30 years.
        - window: int, optional - Seasonal grouping window (default: 2160)
        - nquantiles: int, optional - Number of quantiles (default: 20)
        - group: str, optional - Temporal grouping (default: "time.dayofyear")
        - kind: str, optional - Adjustment kind (default: "+")
    query : Dict[str, Any], optional
        Full query dictionary for cross-validation with other parameters.
        Used to check variable compatibility.
    **kwargs : Any
        Additional keyword arguments (unused, for interface compatibility).

    Returns
    -------
    bool
        True if parameters are valid, False otherwise.

    Raises
    ------
    ValueError
        If parameters are invalid with specific error messages.
    TypeError
        If parameter types are incorrect.

    Examples
    --------
    >>> params = {
    ...     "stations": ["Sacramento (KSAC)"],
    ...     "window": 2160
    ... }
    >>> validate_bias_adjustment_station_data_param(params)
    True
    """
    logger.debug(
        "validate_bias_adjustment_station_data_param called with value: %s", value
    )

    # Handle None or UNSET values
    if value is None or value is UNSET:
        msg = (
            "Station bias adjustment parameters cannot be None. "
            "Please provide a dictionary with 'stations' key."
        )
        logger.warning(msg)
        return False

    # Validate it's a dictionary
    if not isinstance(value, dict):
        msg = (
            f"Station bias adjustment parameters must be a dictionary, "
            f"got {type(value).__name__}. "
            f"Example: {{'stations': ['Sacramento (KSAC)']}}"
        )
        logger.warning(msg)
        return False

    # Check if query is provided early - needed for cross-validation
    # This MUST come before station validation to avoid accessing DataCatalog
    # when we know the query is invalid
    if query is None:
        logger.debug("No query provided for cross-validation")
        return False

    if not _validate_no_clip(query):
        return False

    # Validate required keys
    required_keys = ["stations"]
    missing_keys = [key for key in required_keys if key not in value]
    if missing_keys:
        msg = (
            f"Missing required parameter(s): {', '.join(missing_keys)}. "
            f"Station bias adjustment requires 'stations' (list of station names)."
        )
        logger.warning(msg)
        return False

    # Validate stations parameter (only after confirming query is not None)
    if not _validate_stations(value["stations"], query):
        return False

    # Validate historical_slice parameter if provided
    if "historical_slice" in value and not _validate_historical_slice(
        value["historical_slice"]
    ):
        return False

    if (
        "historical_slice" in value
        and not _validate_historical_slice_experiment_id_compatibility(
            value["historical_slice"], query
        )
    ):
        return False

    # Validate optional QDM parameters if provided
    if "window" in value and not _validate_window(value["window"]):
        return False

    if "nquantiles" in value and not _validate_nquantiles(value["nquantiles"]):
        return False

    if "group" in value and not _validate_group(value["group"]):
        return False

    if "kind" in value and not _validate_kind(value["kind"]):
        return False

    # Cross-validate with query (already checked for None earlier)
    if not _validate_catalog_requirement(query):
        return False
    if not _validate_variable_compatibility(query):
        return False
    if not _validate_timescale_requirement(query):
        return False
    if not _validate_downscaling_method_requirement(query):
        return False
    if not _validate_resolution_requirement(query):
        return False
    if not _validate_scenario_resolution_compatibility(query):
        return False
    if not _validate_institution_id_requirement(query):
        return False

    logger.info(
        "Station bias adjustment parameters validated successfully for %d station(s)",
        len(value["stations"]),
    )
    return True


def _validate_stations(stations: Any, query: Dict[str, Any] | None = None) -> bool:
    """Validate station selection parameter.

    Accepts HDP `station_id` values (e.g. "ASOSAWOS_69007093217"), as well as
    legacy airport codes/names (e.g. "KSAC", "Sacramento (KSAC)") which are
    translated to their HDP ASOSAWOS `station_id` equivalent. Validates that
    all requested stations exist in the HDP catalog. If `query` is provided,
    also validates that every resolved station's network provides the HDP
    variable the query's `variable_id` needs (see `_HAS_VARIABLE_NETWORKS`).

    Parameters
    ----------
    stations : Any
        Station identifiers to validate.
    query : Dict[str, Any], optional
        Full query dictionary, used to check network/variable compatibility.

    Returns
    -------
    bool
        True if stations are valid, False otherwise.
    """
    # Check type
    if not isinstance(stations, list):
        msg = (
            f"'stations' must be a list of HDP station identifiers, "
            f"got {type(stations).__name__}. "
            f"Example: ['ASOSAWOS_69007093217', 'KSAC']"
        )
        logger.warning(msg)
        return False

    # Check not empty
    if not stations:
        msg = "Station list cannot be empty. Please select at least one station."
        logger.warning(msg)
        return False

    # Check all elements are strings
    if not all(isinstance(s, str) for s in stations):
        msg = "All station names must be strings."
        logger.warning(msg)
        return False

    # Translate any legacy airport code / name identifiers (e.g. "KSAC") to
    # their HDP ASOSAWOS station_id equivalent. Only fetch the legacy lookup
    # table if it's actually needed.
    # Load HDP catalog metadata
    hdp_df = _get_station_metadata()

    if any(is_station_identifier(s) for s in stations):
        legacy_stations_df = _get_airport_code_lookup_table()
        try:
            resolved_stations = [
                resolve_airport_code_to_hdp_station_id(s, legacy_stations_df, hdp_df)
                for s in stations
            ]
        except ValueError as e:
            logger.warning(str(e))
            return False
    else:
        resolved_stations = stations

    try:
        _, network_ids = resolve_hdp_stations(resolved_stations, hdp_df)
    except ValueError as e:
        logger.warning(str(e))
        return False

    # If the query specifies a variable_id we know how to map to an HDP
    # variable, reject any resolved network not known to provide it.
    if query is not None:
        variable_id = query.get("variable_id", None)
        variable_ids = variable_id if isinstance(variable_id, list) else [variable_id]
        for vid in variable_ids:
            hdp_variable = _VARIABLE_ID_TO_HDP_VARIABLE.get(vid)
            has_variable_networks = _HAS_VARIABLE_NETWORKS.get(hdp_variable)
            if has_variable_networks is None:
                continue
            not_included = sorted(
                n for n in network_ids if n not in has_variable_networks
            )
            if not_included:
                msg = (
                    f"HDP network(s) {not_included} do not provide '{hdp_variable}' "
                    f"observations, which are required for variable_id='{vid}', and cannot "
                    f"be used for station bias adjustment."
                )
                logger.warning(msg)
                return False

    logger.debug(
        "Station validation passed for %d station(s) across network(s): %s",
        len(stations),
        network_ids,
    )
    return True


def _validate_historical_slice(historical_slice: Any) -> bool:
    """Validate historical slice parameter for bias adjustment training period.

    Delegates shape validation and GWL resolution to
    `_resolve_historical_slice`. For a {"time": (start, end)} slice, also
    checks that the years are integers, properly ordered, and span exactly
    30 years. A {"warming_level": gwl} slice needs no further checks once
    it resolves successfully, since `_resolve_gwl_to_year_range` always
    produces an exact 30-year span.

    Parameters
    ----------
    historical_slice : Any
        Historical training period spec to validate.

    Returns
    -------
    bool
        True if historical slice is valid, False otherwise.
    """
    try:
        resolved = _resolve_historical_slice(historical_slice)
    except ValueError as e:
        logger.warning(str(e))
        return False

    if "warming_level" in historical_slice:
        logger.debug(
            "Historical slice (warming_level=%s) validation passed -> %s",
            historical_slice["warming_level"],
            resolved,
        )
        return True

    start_year, end_year = resolved

    # Check both are integers
    if not isinstance(start_year, int) or not isinstance(end_year, int):
        msg = (
            f"Historical slice years must be integers, "
            f"got start_year={type(start_year).__name__}, "
            f"end_year={type(end_year).__name__}"
        )
        logger.warning(msg)
        return False

    # Check proper ordering
    if start_year >= end_year:
        msg = (
            f"Start year ({start_year}) must be less than end year ({end_year}). "
            f"Please provide a valid time range."
        )
        logger.warning(msg)
        return False

    n_years = end_year - start_year + 1
    if n_years != 30:
        msg = (
            f"'historical_slice' spans {n_years} years ({start_year}-{end_year}), "
            f"but exactly 30 years are currently required. "
            f"{'Narrow' if n_years > 30 else 'Widen'} it to a 30-year window, "
            f"e.g. ({start_year}, {start_year + 29})."
        )
        logger.warning(msg)
        return False

    logger.debug("Historical slice validation passed: %s", historical_slice)
    return True


def _validate_historical_slice_experiment_id_compatibility(
    historical_slice: Any, query: Dict[str, Any]
) -> bool:
    """Reject a GWL-based historical_slice combined with a main-query experiment_id.

    GWL-based historical_slice translation always resolves against the
    Historical-or-SSP-3-7.0 ensemble mean (see `_resolve_gwl_to_year_range`),
    regardless of which SSP(s) the main query actually retrieves. Mixing
    SSP-specific data selection (`query['experiment_id']`) with GWL-based
    historical_slice translation is therefore rejected. This does not block
    a main query using the separate `warming_levels` processor alongside a
    GWL-based historical_slice, nor a {"time": ...} historical_slice
    combined with any experiment_id.

    Parameters
    ----------
    historical_slice : Any
        Historical training period spec (only dicts with a "warming_level"
        key trigger this check; anything else is a no-op).
    query : Dict[str, Any]
        Full query dictionary. This is the raw query dict built by
        `ClimateData` (not the UNSET-stripped `all_catalog_keys`) -- an
        unset 'experiment_id' is present with the `UNSET` sentinel value
        rather than absent or `None`, so `UNSET` is the correct default.

    Returns
    -------
    bool
        True if the combination is valid, False otherwise.
    """
    if (
        not isinstance(historical_slice, dict)
        or "warming_level" not in historical_slice
    ):
        return True

    experiment_id = query.get("experiment_id", UNSET)
    if experiment_id is not UNSET:
        msg = (
            f"\n\nhistorical_slice={{'warming_level': ...}} cannot be combined "
            f"with 'experiment_id' set on the main query (got "
            f"experiment_id={experiment_id!r}). GWL-based historical_slice "
            f"translation always resolves against the Historical-or-SSP "
            f"3-7.0 ensemble mean, regardless of which SSP(s) your query "
            f"actually retrieves -- mixing SSP-specific data selection "
            f"(experiment_id) with GWL-based historical_slice translation "
            f"is not supported. Either remove .experiment_id(...) from "
            f"your query, or use historical_slice={{'time': (start, end)}} "
            f"instead.\n\n"
        )
        logger.warning(msg)
        return False

    logger.debug(
        "historical_slice warming_level/experiment_id compatibility check passed"
    )
    return True


def _validate_window(window: Any) -> bool:
    """Validate window parameter for seasonal grouping.

    Parameters
    ----------
    window : Any
        Window size in hours.

    Returns
    -------
    bool
        True if window is valid, False otherwise.
    """
    if not isinstance(window, int):
        msg = f"'window' must be an integer, got {type(window).__name__}"
        logger.warning(msg)
        return False

    if window <= 0:
        msg = f"'window' must be positive, got {window}"
        logger.warning(msg)
        return False

    if window < 672:
        msg = (
            f"'window'={window} hours is shorter than recommended and will "
            "overfit to the observations' day-to-day variability (i.e., inject "
            "artificial day-to-day noise to the adjusted simulation data). "
            "We recommend a window of at least 672 hours (+/- 14 days) "
            "Re-run with an updated window or exercise caution when evaluating "
            "these results!"
        )
        logger.warning(msg)
        return True

    if window > 8760:
        msg = (
            f"'window' ({window} hours) exceeds one year (8760 hours). "
            "Typical values are 720-2160 hours (30-90 days) "
            "for seasonal grouping."
        )
        logger.warning(msg)
        return False

    logger.debug("Window validation passed: %d hours", window)
    return True


def _validate_nquantiles(nquantiles: Any) -> bool:
    """Validate nquantiles parameter for QDM.

    Parameters
    ----------
    nquantiles : Any
        Number of quantiles for QDM training.

    Returns
    -------
    bool
        True if nquantiles is valid, False otherwise.
    """
    if not isinstance(nquantiles, int):
        msg = f"'nquantiles' must be an integer, got {type(nquantiles).__name__}"
        logger.warning(msg)
        return False

    if nquantiles < 2:
        msg = f"'nquantiles' must be at least 2, got {nquantiles}"
        logger.warning(msg)
        return False

    if nquantiles > 100:
        logger.warning(
            "'nquantiles' (%d) is very high. This may increase computation time. "
            "Typical values are 10-30.",
            nquantiles,
        )

    logger.debug("Nquantiles validation passed: %d", nquantiles)
    return True


def _validate_group(group: Any) -> bool:
    """Validate group parameter for temporal grouping strategy.

    Parameters
    ----------
    group : Any
        Temporal grouping string.

    Returns
    -------
    bool
        True if group is valid, False otherwise.
    """
    if not isinstance(group, str):
        msg = f"'group' must be a string, got {type(group).__name__}"
        logger.warning(msg)
        return False

    valid_groups = ["time.dayofyear", "time.month", "time.season"]
    if group not in valid_groups:
        msg = (
            f"'group' must be one of {valid_groups}, got '{group}'. "
            f"'time.dayofyear' is recommended."
        )
        logger.warning(msg)
        return False

    logger.debug("Group validation passed: %s", group)
    return True


def _validate_kind(kind: Any) -> bool:
    """Validate kind parameter for adjustment type.

    Parameters
    ----------
    kind : Any
        Adjustment kind ("+" for additive, "*" for multiplicative).

    Returns
    -------
    bool
        True if kind is valid, False otherwise.
    """
    if not isinstance(kind, str):
        msg = f"'kind' must be a string, got {type(kind).__name__}"
        logger.warning(msg)
        return False

    valid_kinds = ["+", "*"]
    if kind not in valid_kinds:
        msg = (
            f"'kind' must be '+' (additive) or '*' (multiplicative), got '{kind}'. "
            f"Use '+' for temperature, '*' for precipitation."
        )
        logger.warning(msg)
        return False

    logger.debug("Kind validation passed: %s", kind)
    return True


def _validate_variable_compatibility(query: Dict[str, Any]) -> bool:
    """Validate that selected variable is compatible with station bias adjustment.

    Parameters
    ----------
    query : Dict[str, Any]
        Full query dictionary containing variable selection.

    Returns
    -------
    bool
        True if variable is compatible, False otherwise.
    """
    # Station bias adjustment supports WRF's 't2' (2m temperature, matched
    # to HDP's 'tas') and 'dew_point' (WRF's native dewpoint, matched to
    # HDP's 'tdps'). Derived from the processor's variable registry so the
    # two stay in sync.
    supported_variables = list(_VARIABLE_ID_TO_HDP_VARIABLE)

    variable_id = query.get("variable_id", None)
    if variable_id is None:
        # Can't validate without variable info, assume OK
        return True

    # Handle both string and list inputs
    if isinstance(variable_id, str):
        variable_ids = [variable_id]
    elif isinstance(variable_id, (list, tuple)):
        variable_ids = list(variable_id)
    else:
        return True  # Unknown format, skip validation

    # Check if any selected variable is unsupported
    unsupported = [v for v in variable_ids if v not in supported_variables]
    if unsupported:
        msg = (
            f"Station bias adjustment currently only supports temperature or "
            f"dewpoint variables ('t2' or 'dew_point'), but got: "
            f"{', '.join(unsupported)}. 't2' is matched to HDP's 'tas' "
            f"observations, and 'dew_point' is matched to HDP's 'tdps' "
            f"(or 'tdps_derived') observations."
        )
        logger.warning(msg)
        return False

    if len(variable_ids) > 1:
        logger.warning(
            "Station bias adjustment does not support multi-variable queries."
        )
        return False

    logger.debug("Variable compatibility check passed")
    return True


def _validate_timescale_requirement(query: Dict[str, Any]) -> bool:
    """Validate that timescale is set to hourly for station bias adjustment.

    Station bias adjustment requires hourly data to match HDP observational
    data resolution.

    Parameters
    ----------
    query : Dict[str, Any]
        Full query dictionary containing timescale selection.

    Returns
    -------
    bool
        True if timescale is valid, False otherwise.
    """
    table_id = query.get("table_id", None)

    if table_id is None:
        # Can't validate without table_id info, assume OK
        return True

    # Check if table_id is hourly (1hr or hr)
    if table_id not in ["1hr", "hr"]:
        msg = (
            f"\n\nStation bias adjustment requires hourly data (table_id='1hr' or '1hr'), "
            f"but got table_id='{table_id}'. HDP station observations are recorded hourly, "
            f"and bias adjustment can only match hourly model data to hourly observations. "
            f"Please use .table_id('1hr') in your query.\n\n"
        )
        logger.warning(msg)
        return False

    logger.debug("Timescale requirement validation passed: hourly data")
    return True


def _validate_downscaling_method_requirement(query: Dict[str, Any]) -> bool:
    """Validate that downscaling method is Dynamical (WRF) for station bias adjustment.

    Station bias adjustment only supports WRF dynamical downscaling because bias
    adjustment parameters were calibrated specifically for WRF data. This is a
    legacy constraint from the original implementation.

    Parameters
    ----------
    query : Dict[str, Any]
        Full query dictionary containing downscaling method selection.

    Returns
    -------
    bool
        True if downscaling method is valid, False otherwise.
    """
    activity_id = query.get("activity_id", None)

    if activity_id is None:
        # Can't validate without activity_id info, assume OK
        return True

    # Check if activity_id is WRF (Dynamical downscaling)
    if activity_id != "WRF":
        msg = (
            f"\n\nStation bias adjustment only supports WRF dynamical downscaling "
            f"(activity_id='WRF'), but got activity_id='{activity_id}'. Bias adjustment "
            f"parameters are calibrated for WRF data only. Please set activity_id='WRF' "
            f"or use .activity_id('WRF') in your query.\n\n"
        )
        logger.warning(msg)
        return False

    logger.debug("Downscaling method requirement validation passed: WRF")
    return True


def _validate_resolution_requirement(query: Dict[str, Any]) -> bool:
    """Validate that resolution is not 3km for station bias adjustment.

    Station bias adjustment does not support 3km resolution due to limitations
    in the original calibration. Only 9km and 45km resolutions are supported.
    This is a legacy constraint from the original implementation.

    Parameters
    ----------
    query : Dict[str, Any]
        Full query dictionary containing resolution selection.

    Returns
    -------
    bool
        True if resolution is valid, False otherwise.
    """
    grid_label = query.get("grid_label", None)

    if grid_label is None:
        # Can't validate without grid_label info, assume OK
        return True

    # Check if grid_label is 45km (d01)
    if grid_label == "d01":
        msg = (
            "\n\nStation bias adjustment does not support 45km resolution (grid_label='d01'). "
            "Only 9km (grid_label='d02') and 3km (grid_label='d03') resolutions are "
            "supported. Please use grid_label='d02' (9km) or grid_label='d03' (3km).\n\n"
        )
        logger.warning(msg)
        return False

    logger.debug("Resolution requirement validation passed: %s", grid_label)
    return True


def _validate_scenario_resolution_compatibility(query: Dict[str, Any]) -> bool:
    """Validate that 3km resolution is not used with SSP 2-4.5 or SSP 5-8.5 scenarios.

    This is a legacy constraint from the original implementation. While station
    bias adjustment already rejects 3km resolution entirely, this function provides
    more specific error messages when the incompatible combination is detected.

    Parameters
    ----------
    query : Dict[str, Any]
        Full query dictionary containing resolution and scenario selections.

    Returns
    -------
    bool
        True if combination is valid, False otherwise.
    """
    grid_label = query.get("grid_label", None)
    experiment_id = query.get("experiment_id", None)

    # Only validate if both parameters are present
    if grid_label is None or experiment_id is None:
        return True

    # Check if 3km resolution is combined with restricted SSP scenarios
    if grid_label == "d03":
        # Handle both string and list inputs for experiment_id
        if isinstance(experiment_id, str):
            experiment_ids = [experiment_id]
        elif isinstance(experiment_id, list):
            experiment_ids = experiment_id
        else:
            return True  # Unknown format, skip validation

        # SSP 2-4.5 and SSP 5-8.5 are not valid with 3km resolution
        restricted_scenarios = ["ssp245", "ssp585"]
        invalid_scenarios = [
            exp for exp in experiment_ids if exp in restricted_scenarios
        ]

        if invalid_scenarios:
            scenario_names = {"ssp245": "SSP 2-4.5", "ssp585": "SSP 5-8.5"}
            invalid_names = [scenario_names.get(s, s) for s in invalid_scenarios]
            msg = (
                f"\n\n3km resolution (grid_label='d03') is not compatible with "
                f"{', '.join(invalid_names)} scenario(s). Please use 9km (grid_label='d02') "
                f"or 45km (grid_label='d01') resolution for these scenarios.\n\n"
            )
            logger.warning(msg)
            return False

    logger.debug("Scenario-resolution compatibility validation passed")
    return True


def _validate_no_clip(query: Dict[str, Any]) -> bool:
    """Reject station bias adjustment combined with the clip processor.

    ``clip`` runs before ``bias_adjust_model_to_station`` and removes the grid
    that bias adjustment needs to select the grid cell nearest each station.
    Bias adjustment already subsets the data to the station locations.

    Parameters
    ----------
    query : Dict[str, Any]
        Full query dictionary containing the requested processes.

    Returns
    -------
    bool
        True if the query does not request ``clip``, False otherwise.
    """
    processes = query.get("processes") or {}
    if "clip" in processes:
        msg = (
            "\n\nStation bias adjustment cannot be combined with 'clip'. "
            "Bias adjustment selects the grid cell nearest each station, so "
            "remove 'clip' from .processes().\n\n"
        )
        logger.warning(msg)
        return False
    return True


def _validate_institution_id_requirement(query: Dict[str, Any]) -> bool:
    """Validate that institution_id is set for station bias adjustment.

    Station bias adjustment requires institution_id to ensure proper data
    access and provenance tracking.

    Parameters
    ----------
    query : Dict[str, Any]
        Full query dictionary containing institution_id selection.

    Returns
    -------
    bool
        True if institution_id is set, False otherwise.
    """
    institution_id = query.get("institution_id", None)

    if institution_id != "UCLA":
        msg = (
            "\n\nStation bias adjustment requires 'institution_id' to be set to 'UCLA' in the query. "
            "Please specify an institution_id using .institution_id('UCLA') "
            "in your query.\n\n"
        )
        logger.warning(msg)
        return False

    logger.debug("Institution ID requirement validation passed: %s", institution_id)
    return True


def _validate_catalog_requirement(query: Dict[str, Any]) -> bool:
    """Require query['catalog'] == 'cadcat' for station bias adjustment.

    Accepts a string or list of strings. Returns False if catalog is missing
    or any value is not 'cadcat'.
    """
    catalog = query.get("catalog", None)

    if catalog is None:
        msg = (
            "\n\nStation bias adjustment requires 'catalog' to be set to 'cadcat' in the query. "
            "Please specify .catalog('cadcat') in your query.\n\n"
        )
        logger.warning(msg)
        return False

    # Normalize to list for uniform checking
    if isinstance(catalog, str):
        catalogs = [catalog]
    elif isinstance(catalog, list):
        catalogs = catalog
    else:
        msg = f"'catalog' must be a string or list of strings, got {type(catalog).__name__}"
        logger.warning(msg)
        return False

    invalid = [c for c in catalogs if c != "cadcat"]
    if invalid:
        msg = (
            f"\n\nStation bias adjustment requires 'catalog' == 'cadcat', but got: "
            f"{', '.join(map(str, set(invalid)))}. Please set .catalog('cadcat').\n\n"
        )
        logger.warning(msg)
        return False

    logger.debug("Catalog requirement validation passed: %s", catalogs)
    return True
