"""Station Bias Adjustment Processor for ClimakitAE.

This module provides the BiasAdjustModelToStation processor for bias-adjusting
gridded climate model data to weather station locations using Quantile Delta
Mapping (QDM) with historical observational data from the HDP (Historical
Data Platform) weather station catalog.

The processor performs the following operations:
1. Loads HDP weather station observations from the HDP intake-esm catalog
2. Finds the closest gridcell in the climate model data to each station
3. Applies quantile delta mapping bias adjustment using historical overlap period
4. Returns bias-adjusted data at station locations with station metadata

Classes
-------
BiasAdjustModelToStation : DataProcessor
    Main processor for station-based bias adjustment using QDM method.

Examples
--------
>>> # Create processor for single station
>>> processor = BiasAdjustModelToStation(
...     stations=["ASOSAWOS_69007093217"],
...     historical_slice={"time": (1981, 2010)}
... )
>>> result = processor.execute(gridded_data, context)

>>> # Legacy airport codes are also accepted for ASOSAWOS stations
>>> processor = BiasAdjustModelToStation(
...     stations=["KSAC"],
...     historical_slice={"time": (1981, 2010)}
... )
>>> result = processor.execute(gridded_data, context)

>>> # Multiple stations with custom bias adjustment parameters
>>> processor = BiasAdjustModelToStation(
...     stations=["ASOSAWOS_69007093217", "ASOSAWOS_72384023155"],
...     historical_slice=(1980, 2014),
...     window=1440,  # 1440-hour (+/- 30 day) window instead of default 2160
...     nquantiles=30  # 30 quantiles instead of default 20
... )
>>> result = processor.execute(gridded_data, context)

>>> # Training period expressed as a Global Warming Level instead of years
>>> processor = BiasAdjustModelToStation(
...     stations=["KSAC"],
...     historical_slice={"warming_level": 1.5}
... )
>>> result = processor.execute(gridded_data, context)

Notes
-----
- The historical training period must be a 30-year period and must
  overlap with the station's actual record
- Requested stations may span multiple HDP networks in a single call
- Uses xclim's QuantileDeltaMapping for bias adjustment
- Converts all data to noleap calendar for consistency
- Final output is time-sliced to user's requested period after bias adjustment
"""

import logging
import re
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import pandas as pd
import xarray as xr
from climakitae.core.constants import _NEW_ATTRS_KEY, UNSET
from climakitae.new_core.data_access.data_access import DataCatalog
from climakitae.new_core.processors.abc_data_processor import (
    DataProcessor,
    register_processor,
)
from climakitae.util.unit_conversions import convert_units
from climakitae.util.utils import get_closest_gridcell
from climakitae.util.warming_levels import get_year_at_gwl
from xsdba import Grouper
from xsdba.adjustment import QuantileDeltaMapping

# Module logger
logger = logging.getLogger(__name__)

# Single source of truth for every gridded variable_id this processor
# supports: how it maps to its HDP station-side counterpart (and any
# alternate variable names a network may use for that counterpart), and the
# CF attrs to apply to the bias-adjusted output. Keep this in sync with the
# param validator's variable-compatibility check, which imports
# _VARIABLE_ID_TO_HDP_VARIABLE (derived below) rather than hardcoding its
# own list.
_VARIABLE_REGISTRY = {
    "t2": {
        "hdp_variable": "tas",
        "hdp_aliases": ["tas"],
        "standard_name": "air_temperature",
        "long_name": "Bias-Adjusted Air Temperature at 2m",
    },
    "dew_point": {
        "hdp_variable": "tdps",
        "hdp_aliases": ["tdps", "tdps_derived"],
        "standard_name": "dew_point_temperature",
        "long_name": "Bias-Adjusted Dewpoint Temperature at 2m",
    },
}

_VARIABLE_ID_TO_HDP_VARIABLE = {
    variable_id: meta["hdp_variable"]
    for variable_id, meta in _VARIABLE_REGISTRY.items()
}
_HDP_VARIABLE_ALIASES = {
    meta["hdp_variable"]: meta["hdp_aliases"]
    for meta in _VARIABLE_REGISTRY.values()
    if len(meta["hdp_aliases"]) > 1
}
_OUTPUT_VARIABLE_METADATA = {
    variable_id: {
        "standard_name": meta["standard_name"],
        "long_name": meta["long_name"],
    }
    for variable_id, meta in _VARIABLE_REGISTRY.items()
}

# HDP networks label Kelvin inconsistently (most use 'degree_Kelvin'; some,
# e.g. CW3E's 'tdps_derived', use the shorter 'K'). Checked against the live
# HDP catalog across all 28 networks: none report Celsius or Fahrenheit, so
# anything that doesn't map to Kelvin is rejected rather than guessed at.
_HDP_UNIT_ALIASES = {"degree_Kelvin": "K"}

# Spelled-out reminder of what "QDM" means, for the one user-facing
# (INFO-level) log line that announces a bias adjustment run.
_QDM_LOG_REFERENCE = (
    "QDM (Quantile Delta Mapping, see Cal-Adapt Guidance on Bias Adjustment "
    "for more info)"
)

_REQUIRED_TRAINING_YEARS = 30

# Fixed +/- window (in years) used to turn a GWL-derived centered_year into
# a (start_year, end_year) historical_slice, giving the required 30-year span.
_GWL_HISTORICAL_SLICE_WINDOW = 15


def _resolve_gwl_to_year_range(gwl: Union[int, float]) -> Tuple[int, int]:
    """Resolve a Global Warming Level to a fixed +/-15-year (start, end) window.

    Centers the window on the year the Historical ensemble mean first
    reaches `gwl` (`get_year_at_gwl(gwl, ssp="all").loc["Historical", "Mean"]`).
    If that GWL was never reached historically, falls back to the SSP 3-7.0
    ensemble mean. If neither reaches it (by 2100), raises `ValueError` --
    there is no further fallback.

    Parameters
    ----------
    gwl : int | float
        Global warming level in degrees C (e.g. 1.5).

    Returns
    -------
    tuple[int, int]
        (start_year, end_year), a 30-year span centered on the resolved year.

    Raises
    ------
    ValueError
        If `gwl` is never reached by 2100 under either the Historical or
        SSP 3-7.0 ensemble mean trajectory.
    """
    years = get_year_at_gwl(gwl, ssp="all")
    centered_year = years.loc["Historical", "Mean"]
    if pd.isna(centered_year):
        centered_year = years.loc["SSP 3-7.0", "Mean"]
    if pd.isna(centered_year):
        raise ValueError(
            f"Could not resolve historical_slice for warming_level={gwl}: "
            f"this GWL is never reached by 2100 under either the Historical "
            f"or SSP 3-7.0 ensemble mean trajectory. Try a lower "
            f"warming_level, or provide historical_slice={{'time': "
            f"(start, end)}} directly."
        )
    centered_year = int(centered_year)
    return (
        centered_year - _GWL_HISTORICAL_SLICE_WINDOW,
        centered_year + _GWL_HISTORICAL_SLICE_WINDOW - 1,
    )


def _resolve_historical_slice(historical_slice: Any) -> Tuple[int, int]:
    """Resolve a historical_slice spec dict into a plain (start_year, end_year) tuple.

    Accepts exactly one of:
    - ``{"time": (start_year, end_year)}`` -- returned as given (as a
      2-tuple). Years are NOT type/order/span-checked here; that remains
      the param validator's job
      (`bias_adjust_model_to_station_param_validator._validate_historical_slice`),
      exactly as today's bare-tuple input was never checked at construction
      time either.
    - ``{"warming_level": gwl}`` (int | float) -- resolved via
      `_resolve_gwl_to_year_range`.

    Parameters
    ----------
    historical_slice : Any
        The historical_slice value to resolve.

    Returns
    -------
    tuple[int, int]
        (start_year, end_year).

    Raises
    ------
    ValueError
        If `historical_slice` is not a dict, doesn't contain exactly one of
        'time'/'warming_level' (or contains extra keys), if 'time' isn't a
        2-element sequence, if 'warming_level' isn't a number, or if GWL
        resolution fails (see `_resolve_gwl_to_year_range`).
    """
    if not isinstance(historical_slice, dict):
        raise ValueError(
            f"'historical_slice' must be a dict with exactly one of 'time' "
            f"or 'warming_level' keys, got {type(historical_slice).__name__}. "
            f"Bare tuples are no longer supported -- wrap yours, e.g. "
            f"(1981, 2010) -> {{'time': (1981, 2010)}}."
        )

    has_time = "time" in historical_slice
    has_gwl = "warming_level" in historical_slice
    extra_keys = sorted(set(historical_slice) - {"time", "warming_level"})

    if has_time and has_gwl:
        raise ValueError(
            "'historical_slice' must contain exactly one of 'time' or "
            "'warming_level', not both."
        )
    if not has_time and not has_gwl:
        raise ValueError(
            "'historical_slice' must contain exactly one of 'time' or "
            "'warming_level' keys. Example: {'time': (1981, 2010)} or "
            "{'warming_level': 1.5}."
        )
    if extra_keys:
        raise ValueError(
            f"'historical_slice' contains unexpected key(s): {extra_keys}. "
            f"Only 'time' or 'warming_level' are allowed."
        )

    if has_time:
        time_value = historical_slice["time"]
        if not isinstance(time_value, (tuple, list)) or len(time_value) != 2:
            raise ValueError(
                f"historical_slice['time'] must be a (start_year, end_year) "
                f"tuple, got {time_value!r}."
            )
        start_year, end_year = time_value
        return (start_year, end_year)

    gwl = historical_slice["warming_level"]
    if not isinstance(gwl, (int, float)) or isinstance(gwl, bool):
        raise ValueError(
            f"historical_slice['warming_level'] must be a number (int or "
            f"float), got {type(gwl).__name__}."
        )
    return _resolve_gwl_to_year_range(gwl)


@register_processor("bias_adjust_model_to_station", priority=60)
class BiasAdjustModelToStation(DataProcessor):
    """Bias-adjust hourly gridded climate data to weather station locations using QDM.

    This processor applies Quantile Delta Mapping (QDM) bias adjustment to hourly
    gridded climate model data using historical observations from HDP (Historical
    Data Platform) weather stations. The method corrects for systematic biases in
    climate model output by aligning the statistical distribution of model data
    to observed data during a historical training period, then applying these
    adjustment factors to future projections.

    The processor handles:
    - Loading HDP station observations from the HDP intake-esm catalog
    - Preprocessing station data (unit validation, calendar conversions)
    - Finding closest gridcells to station locations
    - Training QDM bias adjustment on the historical overlap period
    - Applying corrections to user-specified time period
    - Preserving station metadata in output

    **Important**: This processor returns lazy dask arrays to maintain memory
    efficiency and pipeline composability. Users should call `.compute()` on the
    result when ready to load data into memory. This matches the behavior of the
    legacy interface and allows for efficient chaining of operations.

    Parameters
    ----------
    stations : list[str]
        List of HDP `station_id` values to process (e.g.,
        ["ASOSAWOS_69007093217"]). Legacy airport codes/names (e.g. "KSAC",
        "Sacramento (KSAC)") are also accepted and translated to their HDP
        ASOSAWOS `station_id` equivalent.
    historical_slice : dict, optional
        Historical training period, as a dict with exactly one of:
        - {"time": (start_year, end_year)} -- an explicit 30-year period.
        - {"warming_level": gwl} -- a Global Warming Level (e.g. 1.5),
          resolved to a 30-year period centered on the year it's reached
          (Historical ensemble mean, falling back to SSP 3-7.0 ensemble
          mean if never reached historically).
        Default: {"time": (1981, 2010)}. Bare tuples are no longer
        accepted. Must resolve to a 30-year period that overlaps station
        record data.
    window : int, optional
        Window size in hours for grouping (default: 2160, +/- 1080 hours). Used to pad
        the group with data from adjacent groups. Default setting in days is 90 +/- 45 days.
    nquantiles : int, optional
        Number of quantiles for QDM training (default: 20)
    group : str, optional
        Temporal grouping strategy for bias adjustment (default: "time.dayofyear")
    kind : str, optional
        Adjustment kind: "+" for additive (temperature) or "*" for multiplicative
        (precipitation) (default: "+")

    Attributes
    ----------
    stations : list[str]
        Station names to process
    historical_slice : tuple[int, int]
        Resolved historical training period, as a plain (start_year,
        end_year) tuple (default: (1981, 2010)); must span exactly 30
        years. Derived from the dict passed at construction (see
        `__init__`), regardless of whether it was given as a "time" range
        or a "warming_level"
    window : int
        Grouping window in hours
    nquantiles : int
        Number of quantiles for QDM
    group : str
        Temporal grouping strategy
    kind : str
        Adjustment kind (additive or multiplicative)
    name : str
        Processor name for context tracking
    catalog : DataCatalog
        Data catalog for accessing station metadata

    Methods
    -------
    execute(result, context)
        Apply station bias adjustment to gridded data
    update_context(context)
        Update context with bias adjustment operation metadata
    set_data_accessor(catalog)
        Set data catalog accessor (not used in this processor)

    See Also
    --------
    climakitae.util.utils.get_closest_gridcell : Find closest gridcell to point
    xsdba.adjustment.QuantileDeltaMapping : QDM bias adjustment implementation

    References
    ----------
    .. [1] Cannon, A. J., Sobie, S. R., & Murdock, T. Q. (2015). Bias correction of
       GCM precipitation by quantile mapping: How well do methods preserve changes
       in quantiles and extremes? Journal of Climate, 28(17), 6938-6959.
    """

    def __init__(self, value: Dict[str, Any]):
        """Initialize the station bias adjustment processor.

        Parameters
        ----------
        value : Dict[str, Any]
            Configuration dictionary containing:
            - stations : list[str]
                List of station names to process
            - historical_slice : dict, optional
                Historical training period, as a dict with exactly one of
                {"time": (start_year, end_year)} or {"warming_level": gwl}.
                Default to {"time": (1981, 2010)}. Must resolve to a
                30-year period that overlaps station record data. See the
                class docstring for full details.
            - window : int, optional
                Window size in hours for grouping (default: 2160)
            - nquantiles : int, optional
                Number of quantiles for QDM (default: 20)
            - group : str, optional
                Temporal grouping strategy (default: "time.dayofyear")
            - kind : str, optional
                Adjustment kind: "+" or "*" (default: "+")
        """
        # Validate input
        if not isinstance(value, dict):
            raise TypeError(
                "Expected dictionary for station bias adjustment configuration"
            )

        # Extract configuration parameters with defaults
        self.stations = value.get("stations", [])
        self.historical_slice = _resolve_historical_slice(
            value.get("historical_slice", {"time": (1981, 2010)})
        )
        self.window = value.get("window", 2160)
        self.nquantiles = value.get("nquantiles", 20)
        self.group = value.get("group", "time.dayofyear")
        self.kind = value.get("kind", "+")
        self.name = "bias_adjust_model_to_station"
        self.catalog: Union[DataCatalog, object] = UNSET
        self.needs_catalog = True

    def _preprocess_hdp(self, ds: xr.Dataset, hdp_variable: str = "tas") -> xr.Dataset:
        """Preprocess HDP station data for bias adjustment.

        This method prepares a single station's raw HDP dataset by:
        - Reading the station_id from the 'station' dimension coordinate
        - Looking up station name from metadata
        - Renaming data variable to the station_id
        - Converting temperature to Kelvin
        - Adding descriptive attributes (coordinates, elevation)
        - Dropping the station dimension

        Parameters
        ----------
        ds : xr.Dataset
            Raw HDP station dataset with a `hdp_variable` variable (or one of
            its accepted aliases, see `_HDP_VARIABLE_ALIASES`) and 'station'
            dim.
        hdp_variable : str, optional
            Name of the HDP data variable to bias-adjust against (default:
            "tas"). See `_VARIABLE_ID_TO_HDP_VARIABLE`.

        Returns
        -------
        xr.Dataset
            Preprocessed station dataset with the station_id as its only
            data variable (display name kept in its 'station_name' attr).

        Raises
        ------
        ValueError
            If the station does not have the requested variable (or one of
            its accepted aliases).
        """
        station_id = str(ds["station"].values.item())
        source_variable = next(
            (
                v
                for v in _HDP_VARIABLE_ALIASES.get(hdp_variable, [hdp_variable])
                if v in ds.data_vars
            ),
            None,
        )
        if source_variable is None:
            requested_variable = next(
                vid
                for vid, hdp_name in _VARIABLE_ID_TO_HDP_VARIABLE.items()
                if hdp_name == hdp_variable
            )
            raise ValueError(
                f"HDP station '{station_id}' does not have a '{requested_variable}' "
                "variable available for bias adjustment."
            )

        display_name = ds.attrs.get("station_name")
        if not display_name or (
            isinstance(display_name, float) and pd.isna(display_name)
        ):
            display_name = station_id

        # Normalize HDP's units label to Kelvin's canonical label. Anything
        # that doesn't map to Kelvin is rejected -- no HDP network has been
        # observed reporting Celsius or Fahrenheit, so there's nothing to
        # convert; guessing at an unverified label risks silently producing
        # wrong temperatures.
        units = ds[source_variable].attrs.get("units")
        normalized_units = _HDP_UNIT_ALIASES.get(units, units)
        if normalized_units != "K":
            raise ValueError(
                f"HDP station '{station_id}' {source_variable} units are "
                f"'{units}', expected Kelvin."
            )
        ds[source_variable].attrs["units"] = normalized_units

        # Capture coordinates/elevation before renaming/dropping variables.
        # `.values` computes any still-dask-backed data to numpy first
        # (dask arrays don't support `.item()` directly), then `.item()`
        # extracts the scalar.
        lat = float(ds["lat"].isel(time=0).values.item())
        lon = float(ds["lon"].isel(time=0).values.item())
        elevation = float(ds["elevation"].isel(time=0).values.item())
        elevation_units = ds["elevation"].attrs.get("units", "m")

        # Rename data variable to the station_id, which is unique across HDP
        # (display names are not guaranteed to be)
        ds = ds.rename({source_variable: station_id})

        # Assign descriptive attributes to the data variable
        ds[station_id] = ds[station_id].assign_attrs(
            {
                "station_name": display_name,
                "coordinates": (lat, lon),
                "elevation": f"{elevation} {elevation_units}",
                "units": "K",
            }
        )

        # Drop the station dimension (single station per file)
        ds = ds.squeeze("station", drop=True)[[station_id]]

        return ds

    @staticmethod
    def _resolve_hdp_variable(context: Dict[str, Any]) -> str:
        """Determine which HDP variable to load for this query's variable_id.

        Parameters
        ----------
        context : dict
            Processing context. In production this is the flat query
            dict itself (`context["variable_id"]`), as built by
            `Dataset.execute()`; a nested `context["query"]["variable_id"]`
            shape is also accepted for callers/tests that pass it that way.

        Returns
        -------
        str
            The HDP variable name to load (default: "tas" if variable_id is
            missing or unrecognized). See `_VARIABLE_ID_TO_HDP_VARIABLE`.
        """
        context = context or {}
        variable_id = None
        if isinstance(context.get("query"), dict):
            variable_id = context["query"].get("variable_id")
        if variable_id is None:
            variable_id = context.get("variable_id")
        if isinstance(variable_id, list):
            variable_id = variable_id[0] if variable_id else None
        return _VARIABLE_ID_TO_HDP_VARIABLE.get(variable_id, "tas")

    def _load_station_data(self, hdp_variable: str = "tas") -> xr.Dataset:
        """Load HDP station data from the HDP intake-esm catalog.

        Resolves the requested station identifiers against the HDP catalog
        and loads each station's hourly record for `hdp_variable`.

        Parameters
        ----------
        hdp_variable : str, optional
            Name of the HDP data variable to load (default: "tas"). See
            `_VARIABLE_ID_TO_HDP_VARIABLE`.

        Returns
        -------
        xr.Dataset
            Combined dataset with each station as a separate data variable

        Raises
        ------
        RuntimeError
            If station data cannot be loaded or catalog is not available.
        ValueError
            If any station identifier is invalid or not found.

        Notes
        -----
        Accepts legacy airport codes/names (e.g. "KSAC", "Sacramento (KSAC)")
        in addition to HDP station identifiers; these are translated to their
        HDP ASOSAWOS `station_id` equivalent via
        `resolve_airport_code_to_hdp_station_id`.
        """
        from climakitae.new_core.processors.processor_utils import (
            is_station_identifier,
            resolve_airport_code_to_hdp_station_id,
            resolve_hdp_stations,
        )

        hdp_catalog = self.catalog.hdp

        # Translate any legacy airport code / name identifiers (e.g. "KSAC")
        # to their HDP ASOSAWOS station_id equivalent. Only fetch the legacy
        # lookup table if it's actually needed.
        if any(is_station_identifier(s) for s in self.stations):
            legacy_stations_df = self.catalog["stations"]
            station_identifiers = [
                resolve_airport_code_to_hdp_station_id(
                    s, legacy_stations_df, hdp_catalog.df
                )
                for s in self.stations
            ]
        else:
            station_identifiers = self.stations

        # Validate all stations and resolve station_ids. Raises ValueError
        # with details if any station is invalid.
        station_ids, network_ids = resolve_hdp_stations(
            station_identifiers, hdp_catalog.df
        )

        logger.info(
            "Loading HDP station data for network(s) '%s', station(s): %s",
            ", ".join(network_ids),
            ", ".join(station_ids),
        )

        station_datasets = hdp_catalog.search(station_id=station_ids).to_dataset_dict(
            zarr_kwargs={"consolidated": None},
            storage_options={"anon": True},
            progressbar=False,
        )

        found = {str(ds["station"].values.item()) for ds in station_datasets.values()}
        missing = set(station_ids) - found
        if missing:
            raise ValueError(
                f"Could not load HDP data for the following station(s): "
                f"{', '.join(sorted(missing))}."
            )

        processed = [
            self._preprocess_hdp(ds, hdp_variable) for ds in station_datasets.values()
        ]
        station_ds = xr.merge(processed, join="outer")

        return station_ds

    def _bias_adjust_model_data(
        self,
        obs_da: xr.DataArray,
        gridded_da: xr.DataArray,
        historical_da: Optional[xr.DataArray] = None,
        station_names: Optional[list[str]] = None,
    ) -> xr.DataArray:
        """Apply Quantile Delta Mapping bias adjustment to model data.

        This method performs the core bias adjustment by:
        1. Converting units to match gridded data
        2. Rechunking data (QDM requires unchunked time dimension)
        3. Training QDM on a 30-year historical overlap period between the
           station's actual observational record and the gridded
           historical data
        4. Applying the correction to the full input data, so the output
           is not truncated to the training period

        Note: Data must be in noleap calendar before calling this method.
        Calendar conversion is handled by _process_single_dataset.

        Parameters
        ----------
        obs_da : xr.DataArray
            Observational station data (preprocessed, noleap calendar)
        gridded_da : xr.DataArray
            Climate model gridded data (noleap calendar)
        historical_da : xr.DataArray, optional
            Historical climate model data for training QDM (noleap calendar).
            If None, assumes gridded_da contains the historical period (legacy behavior).
        station_names : list[str], optional
            Station identifiers, used only to produce clearer error messages
            when `obs_da`/`gridded_da` are multi-station stacked arrays (whose
            `.name` is not station-identifying). Falls back to
            `str(obs_da.name)` when not provided.

        Returns
        -------
        xr.DataArray
            Bias-adjusted data (noleap calendar)

        Raises
        ------
        ValueError
            If the resulting training window covers fewer than
            `_REQUIRED_TRAINING_YEARS` calendar years.
        """
        logger.debug("=== Starting bias adjustment for station: %s ===", obs_da.name)
        # Avoid accessing .values for logging as it triggers computation
        logger.debug(
            "Input gridded_da time size: %s",
            gridded_da.sizes.get("time"),
        )
        if historical_da is not None:
            logger.debug(
                "Input historical_da time size: %s",
                historical_da.sizes.get("time"),
            )
        logger.debug(
            "Input obs_da time range: %s to %s",
            obs_da.time.values[0],
            obs_da.time.values[-1],
        )

        station_label = ", ".join(station_names) if station_names else str(obs_da.name)

        # Create grouper for seasonal window
        # Use 2160 hour window (+/- 45 days) to account for seasonality
        grouper = Grouper(self.group, window=self.window)
        logger.debug("Created grouper: group=%s, window=%s", self.group, self.window)

        # Convert units to match gridded data
        logger.debug(
            "Converting obs units from %s to %s", obs_da.units, gridded_da.units
        )
        obs_da = convert_units(obs_da, gridded_da.units)

        # Rechunk data - cannot be chunked along time dimension
        # Error raised by xclim: ValueError: Multiple chunks along the main
        # adjustment dimension time is not supported.
        logger.debug("Rechunking data along time dimension")
        gridded_da = gridded_da.chunk(chunks=dict(time=-1))
        obs_da = obs_da.chunk(chunks=dict(time=-1))
        if historical_da is not None:
            historical_da = historical_da.chunk(chunks=dict(time=-1))

        # Bound the training window to user-specified historical slice
        hist_start, hist_end = self.historical_slice
        training_slice = slice(f"{hist_start}-01-01", f"{hist_end}-12-31")

        if historical_da is not None:
            # Use provided historical data
            gridded_da_historical = historical_da.sel(time=training_slice)
        else:
            # Legacy approach: bound gridded_da itself to historical_slice
            gridded_da_historical = gridded_da.sel(time=training_slice)

        # Avoid accessing .values for logging
        logger.debug(
            "Gridded historical shape after historical_slice=(%s, %s): %s",
            hist_start,
            hist_end,
            gridded_da_historical.shape,
        )

        # Narrow obs data to roughly the (historical_slice-bounded) gridded
        # historical period first, so the alignment below only has to
        # compare a similarly-sized range.
        t_start = str(gridded_da_historical.time.values[0])
        t_end = str(gridded_da_historical.time.values[-1])
        obs_da = obs_da.sel(time=slice(t_start, t_end))

        # QDM requires `ref` (obs) and `hist` (gridded historical) to have
        # identical time coordinates (xsdba checks this with an elementwise
        # comparison, which itself raises a confusing numpy broadcast error
        # if the lengths differ). Align the two datasets to ensure they have
        # the same time coordinates.
        obs_da, gridded_da_historical = xr.align(
            obs_da, gridded_da_historical, join="inner"
        )
        logger.debug(
            "Final obs period shape: %s",
            obs_da.shape,
        )

        n_training_years = len(pd.unique(gridded_da_historical["time"].dt.year.values))
        if n_training_years < _REQUIRED_TRAINING_YEARS:
            raise ValueError(
                f"BiasAdjustModelToStation: station(s) {station_label} only "
                f"have {n_training_years} year(s) of overlapping data "
                f"({t_start} to {t_end}); {_REQUIRED_TRAINING_YEARS} are "
                f"required. Choose a different "
                f"{_REQUIRED_TRAINING_YEARS}-year historical_slice."
            )

        # Check if data has a 'sim' dimension from concatenation
        # QDM must be trained and applied separately for each simulation
        if "sim" in gridded_da.dims:
            logger.debug("Data has 'sim' dimension, using broadcasted QDM")

            # Rename 'sim' to 'simulation' to avoid conflict with xsdba internal naming
            # xsdba uses 'sim' internally for the simulated dataset
            data_sliced_renamed = gridded_da.rename({"sim": "simulation"})
            hist_renamed = gridded_da_historical.rename({"sim": "simulation"})

            logger.debug(
                "Training QDM with nquantiles=%s, kind=%s (broadcasted)",
                self.nquantiles,
                self.kind,
            )

            # Train QDM with broadcasting
            # obs_da is (time), hist_renamed is (simulation, time)
            # QDM will learn distributions for each simulation
            QDM = QuantileDeltaMapping.train(
                obs_da,
                hist_renamed,
                nquantiles=self.nquantiles,
                group=grouper,
                kind=self.kind,
            )

            # Apply QDM
            logger.debug("Applying QDM adjustment (broadcasted)")
            da_adj = QDM.adjust(data_sliced_renamed)

            # Rename 'simulation' back to 'sim'
            da_adj = da_adj.rename({"simulation": "sim"})
            da_adj.name = gridded_da_historical.name

        else:
            # No sim dimension - train and apply QDM once
            logger.debug(
                "Training QDM with nquantiles=%s, kind=%s", self.nquantiles, self.kind
            )
            QDM = QuantileDeltaMapping.train(
                obs_da,
                gridded_da_historical,
                nquantiles=self.nquantiles,
                group=grouper,
                kind=self.kind,
            )
            logger.debug("QDM training complete")
            # No sim dimension, process as single array
            logger.debug("Applying QDM adjustment to data_sliced")
            logger.debug("data_sliced time dtype before QDM: %s", gridded_da.time.dtype)
            logger.debug(
                "data_sliced is dask array: %s", hasattr(gridded_da.data, "dask")
            )

            da_adj = QDM.adjust(gridded_da)
            da_adj.name = gridded_da_historical.name

            logger.debug("QDM adjustment complete (lazy)")

        # Convert time back to datetime64 (from CFTime noleap)
        # This matches legacy behavior and ensures compatibility with downstream operations
        logger.debug("Converting time coordinate back to datetime64")
        try:
            time_index = da_adj.indexes["time"]
            if hasattr(time_index, "to_datetimeindex"):
                da_adj["time"] = time_index.to_datetimeindex(time_unit="ns")
            else:
                # Fallback if to_datetimeindex not available
                da_adj = da_adj.convert_calendar("standard", use_cftime=False)
        except Exception as e:
            logger.warning(
                "Could not convert time back to datetime64: %s. Leaving as-is.", e
            )

        # Rechunk to convert back to dask array for downstream processing
        # This maintains lazy evaluation for subsequent operations
        logger.debug("=== Bias adjustment complete for %s ===", da_adj.name)

        return da_adj  # type: ignore[return-value]

    def _process_single_dataset(
        self,
        result: Union[xr.Dataset, xr.DataArray],
        station_ds: xr.Dataset,
        context: Dict[str, Any],
        historical_da: Optional[xr.DataArray] = None,
    ) -> Union[xr.Dataset, xr.DataArray]:
        """Process a single dataset/dataarray.

        Parameters
        ----------
        result : xr.Dataset or xr.DataArray
            Input data to bias adjust
        station_ds : xr.Dataset
            Loaded station data
        context : Dict[str, Any]
            Processing context
        historical_da : xr.DataArray, optional
            Historical data for training QDM

        Returns
        -------
        xr.Dataset or xr.DataArray
            Bias-adjusted data
        """
        # Convert Dataset to DataArray if needed
        result_da: xr.DataArray
        if isinstance(result, xr.Dataset):
            # Get the data variable (should only be one for climate data)
            data_vars = list(result.data_vars)
            if len(data_vars) == 0:
                raise ValueError("Input Dataset has no data variables")
            if len(data_vars) > 1:
                logger.warning(
                    "Input Dataset has multiple data variables: %s. Using first: %s",
                    data_vars,
                    data_vars[0],
                )
            result_da = result[data_vars[0]]
            logger.info("Converted Dataset to DataArray: %s", result_da.name)
        elif isinstance(result, xr.DataArray):
            result_da = result
        else:
            raise TypeError(
                f"BiasAdjustModelToStation requires xr.DataArray or xr.Dataset input, "
                f"got {type(result)}"
            )

        # Ensure resolution attribute is present for get_closest_gridcell
        if "resolution" not in result_da.attrs:
            # Try to get from grid_label in attrs
            grid_label = result_da.attrs.get("grid_label")

            # If not in attrs, try context
            if not grid_label and context:
                if "query" in context:
                    grid_label = context["query"].get("grid_label")

                # If still not found, try context directly (flat structure)
                if not grid_label:
                    grid_label = context.get("grid_label")

            if grid_label:
                grid_mapping = {
                    "d01": "45 km",
                    "d02": "9 km",
                    "d03": "3 km",
                }
                if grid_label in grid_mapping:
                    result_da.attrs["resolution"] = grid_mapping[grid_label]
                    logger.debug(
                        "Inferred resolution %s from grid_label %s",
                        result_da.attrs["resolution"],
                        grid_label,
                    )
                else:
                    logger.warning(
                        "Could not infer resolution from grid_label: %s", grid_label
                    )
            else:
                logger.warning(
                    "Resolution attribute missing and no grid_label found to infer it."
                )

        # OPTIMIZATION: Load coordinates into memory to speed up get_closest_gridcell
        # This prevents triggering dask computations for every station search
        if "lat" in result_da.coords:
            result_da.coords["lat"].load()
        if "lon" in result_da.coords:
            result_da.coords["lon"].load()

        if historical_da is not None:
            if "lat" in historical_da.coords:
                historical_da.coords["lat"].load()
            if "lon" in historical_da.coords:
                historical_da.coords["lon"].load()

        logger.info(
            "Applying %s bias adjustment on models for %d station(s)",
            _QDM_LOG_REFERENCE,
            len(self.stations),
        )
        logger.debug("Input result_da name: %s", result_da.name)
        logger.debug("Input result_da shape: %s", result_da.shape)
        logger.debug("Input result_da dims: %s", result_da.dims)
        logger.debug("Input result_da time dtype: %s", result_da.time.dtype)
        logger.debug("Input result_da is dask: %s", hasattr(result_da.data, "dask"))

        # Vectorized processing: Collect data for all stations first
        station_names = list(station_ds.data_vars.keys())
        gridded_list = []
        historical_list = []

        # Pre-calculate station metadata to restore later
        station_metadata = {}

        for station_name in station_names:
            logger.debug("Extracting grid cell for station: %s", station_name)
            station_da = station_ds[station_name]
            station_lat, station_lon = station_da.attrs["coordinates"]
            station_metadata[station_name] = {
                "coordinates": (station_lat, station_lon),
                "elevation": station_da.attrs.get("elevation", "N/A"),
                "station_name": station_da.attrs.get("station_name", station_name),
            }

            # Extract model data
            gridded_da_closest = get_closest_gridcell(
                result_da, station_lat, station_lon, print_coords=False
            )

            if gridded_da_closest is None:
                raise ValueError(
                    f"Could not find closest gridcell at ({station_lat}, {station_lon})"
                )

            gridded_list.append(gridded_da_closest)

            # Extract historical data if present
            if historical_da is not None:
                historical_da_closest = get_closest_gridcell(
                    historical_da, station_lat, station_lon, print_coords=False
                )
                if historical_da_closest is None:
                    raise ValueError(
                        f"Could not find historical gridcell at ({station_lat}, {station_lon})"
                    )
                historical_list.append(historical_da_closest)

        # Stack data along 'station' dimension
        # Convert to object dtype to avoid pandas 2.2 StringDtype issues with xarray
        station_index = pd.Index(station_names, name="station", dtype=object)

        # Stack gridded data
        gridded_stacked = xr.concat(gridded_list, dim=station_index)

        # Stack historical data
        historical_stacked = None
        if historical_list:
            historical_stacked = xr.concat(historical_list, dim=station_index)

        # Stack station data
        # Use to_array to convert Dataset to DataArray with 'station' dim
        station_stacked = station_ds.to_array(dim="station", name="station_data")

        # Restore units (assuming all stations have same units, which they do: K)
        if station_names:
            first_station = station_ds[station_names[0]]
            if "units" in first_station.attrs:
                station_stacked.attrs["units"] = first_station.attrs["units"]

        # Preserve the model data units - these will be the output units
        # (bias adjustment converts obs to match gridded, so output has gridded units)
        output_units = gridded_stacked.attrs.get("units", "K")

        # Convert calendars to noleap (vectorized)
        gridded_stacked = gridded_stacked.convert_calendar("noleap")
        if historical_stacked is not None:
            historical_stacked = historical_stacked.convert_calendar("noleap")
        station_stacked = station_stacked.convert_calendar("noleap")

        # Apply Bias Adjustment (Vectorized)
        # This applies QDM once across all stations (broadcasting over 'station' dim)
        bias_adjusted_stacked = self._bias_adjust_model_data(
            station_stacked,
            gridded_stacked,
            historical_da=historical_stacked,
            station_names=station_names,
        )

        # Keep 'station' as an actual dimension on a single data variable,
        # rather than unstacking into one data variable per station. Per-
        # station metadata becomes coordinates along that dimension instead
        # of being duplicated into per-variable attrs.
        output_da = bias_adjusted_stacked.assign_coords(
            lat=(
                "station",
                [station_metadata[s]["coordinates"][0] for s in station_names],
            ),
            lon=(
                "station",
                [station_metadata[s]["coordinates"][1] for s in station_names],
            ),
            elevation=(
                "station",
                [station_metadata[s]["elevation"] for s in station_names],
            ),
            station_name=(
                "station",
                [station_metadata[s]["station_name"] for s in station_names],
            ),
        )
        output_da["station"].attrs = {
            "standard_name": "Historical Data Platform (HDP) weather station identifier",
            "units": "",
        }
        output_da["station_name"].attrs = {
            "long_name": "Historical Data Platform (HDP) weather station name",
        }
        output_da["lat"].attrs["units"] = "degrees_north"
        output_da["lon"].attrs["units"] = "degrees_east"

        # Preserve units from input model data for downstream processors, and
        # add metadata describing the bias-adjusted variable.
        output_da.attrs["units"] = output_units
        output_da.attrs.update(_OUTPUT_VARIABLE_METADATA.get(output_da.name, {}))
        output_da.attrs["description"] = (
            f"Bias-adjusted '{output_da.name}' data at HDP station location(s), "
            f"using QDM (Quantile Delta Mapping) trained on historical "
            f"observations from: {', '.join(station_names)}."
        )

        apply_output = output_da.to_dataset()

        # Coping over any global attributes from the input Dataset if present
        if isinstance(result, xr.Dataset):
            apply_output.attrs = dict(result.attrs)

        logger.info(
            "Station bias adjustment complete. Output shape: %s", apply_output.dims
        )
        logger.debug("Output data variable: %s", output_da.name)

        return apply_output

    def _execute_dict(
        self,
        result: Dict[str, Union[xr.Dataset, xr.DataArray]],
        context: Dict[str, Any],
    ) -> Dict[str, Union[xr.Dataset, xr.DataArray]]:
        """Execute bias adjustment on a dictionary of datasets.

        This method handles the pre-concatenation case where we have separate
        historical and SSP datasets. It pairs them up and applies bias adjustment
        using the historical data for training.

        Parameters
        ----------
        result : Dict[str, Union[xr.Dataset, xr.DataArray]]
            Dictionary of datasets/dataarrays
        context : Dict[str, Any]
            Processing context

        Returns
        -------
        Dict[str, Union[xr.Dataset, xr.DataArray]]
            Dictionary of bias-adjusted datasets
        """
        logger.debug("Loading station data from HDP...")
        hdp_variable = self._resolve_hdp_variable(context)
        station_ds = self._load_station_data(hdp_variable)
        logger.debug("Station data loaded. Variables: %s", list(station_ds.data_vars))

        ret = {}
        for key, data in result.items():
            historical_da = None

            if "ssp" in key:
                # Find corresponding historical data
                hist_key = re.sub(r"ssp.{3}", "historical", key)
                if hist_key in result:
                    historical_da = result[hist_key]
                    # Convert to DataArray if needed
                    if isinstance(historical_da, xr.Dataset):
                        historical_da_ds = historical_da
                        historical_da = historical_da_ds[
                            list(historical_da_ds.data_vars)[0]
                        ]
                else:
                    logger.warning(
                        f"No historical data found for {key} (expected {hist_key}). "
                        "Using SSP data itself for training (suboptimal)."
                    )
            elif "historical" in key:
                # Use itself as historical training data
                historical_da = data
                if isinstance(historical_da, xr.Dataset):
                    historical_da_ds = historical_da
                    historical_da = historical_da_ds[
                        list(historical_da_ds.data_vars)[0]
                    ]

            # Process
            ret[key] = self._process_single_dataset(
                data, station_ds, context, historical_da
            )

        return ret

    def execute(
        self,
        result: Union[
            xr.Dataset,
            xr.DataArray,
            Iterable[Union[xr.Dataset, xr.DataArray]],
            Dict[str, Union[xr.Dataset, xr.DataArray]],
        ],
        context: Dict[str, Any],
    ) -> Union[
        xr.Dataset,
        xr.DataArray,
        Iterable[Union[xr.Dataset, xr.DataArray]],
        Dict[str, Union[xr.Dataset, xr.DataArray]],
    ]:
        """Apply station bias adjustment to gridded climate data.

        This method orchestrates the complete bias adjustment workflow:
        1. Validates input data type (must be DataArray, Dataset, or Dict)
        2. Loads HDP station observational data
        3. Applies bias adjustment across all stations at once (vectorized QDM)
        4. Returns dataset with bias-adjusted data at station locations

        The output has a 'station' dimension (with 'lat'/'lon'/'elevation'
        coordinates along it) and a single data variable containing the
        bias-adjusted time series for every requested station.

        Parameters
        ----------
        result : xr.Dataset or xr.DataArray or Dict or Iterable
            Gridded climate model data to be bias-corrected. Can be:
            - xr.DataArray with the climate variable
            - xr.Dataset (will extract first data variable)
            - Dict of Datasets/DataArrays (pre-concatenation)
            Must have a time dimension overlapping the requested historical
            training period and each station's actual observational coverage.
        context : dict
            Processing context dictionary. Updated with information about the
            bias adjustment operation.

        Returns
        -------
        xr.Dataset or Dict
            Bias-adjusted data at station locations.

        Raises
        ------
        TypeError
            If input data is not an xr.DataArray, xr.Dataset, or Dict
        ValueError
            If input Dataset has no data variables or doesn't contain required time dimension

        Notes
        -----
        - The resulting training window must still cover exactly 30
          calendar years after intersecting with the model's and station's
          own coverage; otherwise a ValueError is raised
        - Station observational coverage varies per HDP station
        - All data is converted to noleap calendar for consistency
        - Final output is time-sliced to the user's requested period
        """
        if isinstance(result, dict):
            return self._execute_dict(result, context)

        # Load station observational data from HDP
        logger.debug("Loading station data from HDP...")
        hdp_variable = self._resolve_hdp_variable(context)
        station_ds = self._load_station_data(hdp_variable)
        logger.debug("Station data loaded. Variables: %s", list(station_ds.data_vars))

        if isinstance(result, (xr.Dataset, xr.DataArray)):
            return self._process_single_dataset(result, station_ds, context)
        else:
            raise TypeError(
                f"BiasAdjustModelToStation requires xr.DataArray, xr.Dataset, or Dict input, "
                f"got {type(result)}"
            )

    def update_context(self, context: Dict[str, Any]) -> None:
        """Update the context with information about the bias adjustment operation.

        This method adds metadata about the bias adjustment to the processing context,
        documenting the stations processed, historical training period, and QDM parameters used.

        Parameters
        ----------
        context : dict[str, Any]
            Processing context dictionary. Updated in place with bias adjustment metadata.

        Returns
        -------
        None
        """
        if _NEW_ATTRS_KEY not in context:
            context[_NEW_ATTRS_KEY] = {}

        # Build informative context message
        station_list = ", ".join(self.stations)
        context[_NEW_ATTRS_KEY][self.name] = (
            f"Station bias adjustment applied using Quantile Delta Mapping (QDM). "
            f"Stations: {station_list}. "
            f"Historical training period: {self.historical_slice[0]}-{self.historical_slice[1]}. "
            f"QDM parameters: window={self.window} hours, "
            f"nquantiles={self.nquantiles}, group='{self.group}', kind='{self.kind}'. "
            f"Observational data from HDP weather stations."
        )

    def set_data_accessor(self, catalog: DataCatalog) -> None:
        """Set the data catalog accessor for the processor.

        The processor requires access to the HDP catalog through the DataCatalog.

        Parameters
        ----------
        catalog : DataCatalog
            Data catalog for accessing station metadata.

        Returns
        -------
        None
        """
        self.catalog = catalog
