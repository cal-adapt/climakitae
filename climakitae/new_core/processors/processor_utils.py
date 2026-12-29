"""Utility functions for processing data arrays in climakitae."""

import logging
import re
from typing import Dict, Union

import numpy as np
import pandas as pd
import xarray as xr

# Module logger
logger = logging.getLogger(__name__)


def is_station_identifier(value: str) -> bool:
    """
    Check if a string looks like a station identifier.

    This function uses heuristics to determine if a string appears to be
    a weather station identifier based on common patterns.

    Parameters
    ----------
    value : str
        String to check

    Returns
    -------
    bool
        True if the value looks like a station code or station name

    Notes
    -----
    Recognizes two patterns:
    1. 4-character codes starting with 'K' (common US airport weather stations)
       Examples: KSAC (Sacramento), KBFL (Bakersfield), KSFO (San Francisco)
    2. Strings with parentheses containing a code with 'K'
       Examples: "Sacramento (KSAC)", "San Francisco International (KSFO)"

    Examples
    --------
    >>> is_station_identifier("KSAC")
    True
    >>> is_station_identifier("Sacramento (KSAC)")
    True
    >>> is_station_identifier("CA")
    False
    >>> is_station_identifier("Kern County")
    False
    """
    # Check if it's a 4-character code starting with 'K' (common US airport codes)
    if len(value) == 4 and value[0].upper() == "K" and value.isalnum():
        return True

    # Check if it contains parentheses with a code (e.g., "Sacramento (KSAC)")
    if "(" in value and ")" in value and "K" in value.upper():
        return True

    return False


def find_station_match(station_identifier: str, stations_df) -> "pd.DataFrame":
    """
    Find matching station(s) in the stations DataFrame.

    This function centralizes the station matching logic used by both the Clip
    processor and the clip parameter validator. It tries multiple matching strategies
    in order of specificity:
    1. Exact match on station ID column
    2. Exact match on station name column
    3. Partial match on station name column

    Parameters
    ----------
    station_identifier : str
        Station identifier to search for (e.g., "KSAC", "Sacramento (KSAC)", "Sacramento")
    stations_df : pd.DataFrame
        DataFrame containing station data with columns: ID, station, city, state, LAT_Y, LON_X

    Returns
    -------
    pd.DataFrame
        DataFrame containing matching station(s). May have 0, 1, or multiple rows:
        - Empty (len=0): No matches found
        - Single row (len=1): Exact match found
        - Multiple rows (len>1): Multiple stations match the identifier

    Notes
    -----
    The caller is responsible for:
    - Checking if stations_df is None or empty before calling
    - Handling the different match scenarios (no match, single match, multiple matches)
    - Providing appropriate error messages or warnings based on context

    Examples
    --------
    >>> # For validation (clip_param_validator.py)
    >>> match = find_station_match("KSAC", stations_df)
    >>> if len(match) == 0:
    ...     # Handle no match - provide suggestions
    >>> elif len(match) > 1:
    ...     # Handle multiple matches - ask user to be more specific
    >>> else:
    ...     # Valid single match
    ...     return True

    >>> # For coordinate extraction (clip.py)
    >>> match = find_station_match("KSAC", stations_df)
    >>> if len(match) == 0:
    ...     # Raise ValueError with suggestions
    >>> elif len(match) > 1:
    ...     # Raise ValueError asking for more specific identifier
    >>> else:
    ...     # Extract coordinates and metadata
    ...     lat = float(match.iloc[0]["LAT_Y"])
    ...     lon = float(match.iloc[0]["LON_X"])
    """
    # Normalize the input
    station_id_upper = station_identifier.upper().strip()

    # Handle empty string after normalization
    if not station_id_upper:
        # Return empty DataFrame with same structure
        return stations_df.iloc[0:0]

    # Try exact match on ID column
    match = stations_df[stations_df["ID"].str.upper() == station_id_upper]

    if len(match) == 0:
        # Try matching on station name (full station column)
        match = stations_df[stations_df["station"].str.upper() == station_id_upper]

    if len(match) == 0:
        # Try partial match on station name
        match = stations_df[
            stations_df["station"].str.upper().str.contains(station_id_upper, na=False)
        ]

    return match


def extend_time_domain(
    result: Dict[str, Union[xr.Dataset, xr.DataArray]],
) -> Union[xr.Dataset, xr.DataArray]:
    """Extend the time domain of the input data to cover 1980-2100.

    This method ensures that all SSP scenarios have historical data
    included in the time series, allowing for proper warming level calculations.
    This is handled by concatenating historical data with SSP data and updating
    the attributes to that of the SSP data. Historical data is expected to be
    available in the input dictionary with keys formatted the same as SSP keys
    but with "historical" instead of r"ssp.{3}" (e.g., "ssp245" becomes "historical").

    Parameters
    ----------
    result : Dict[str, Union[xr.Dataset | xr.DataArray]]
        A dictionary containing time-series data with keys representing different scenarios.

    Returns
    -------
    Union[xr.Dataset, xr.DataArray]
        The extended time-series data.

    Notes
    -----
    - By construction, this function will drop reanalysis data.

    """
    ret = {}

    # don't run twice, check if historical data was already prepended
    # this is to avoid unnecessary processing if the data has already been extended
    if any(v.attrs.get("historical_prepended", False) for v in result.values()):
        return result  # type: ignore

    logger.info(
        "Prepending historical data to SSP scenarios. This is the default concatenation strategy for retrieved data in climakitae. "
        "To change this behavior, set 'concat': 'sim' in your processes dictionary."
    )

    # Process SSP scenarios by finding and prepending historical data
    for key, data in result.items():
        if "ssp" not in key:
            # drop non-SSP data since historical gets prepended
            continue

        # Find corresponding historical key by replacing SSP pattern with "historical"
        hist_key = re.sub(r"ssp.{3}", "historical", key)

        if hist_key not in result:
            logger.warning(
                f"\n\nNo historical data found for {key} with key {hist_key}. "
                f"\nHistorical data is required for time domain extension. "
                f"\nKeeping original SSP data without historical extension.\n"
            )
            ret[key] = data
            continue

            # Concatenate historical and SSP data along time dimension
        try:
            hist_data = result[hist_key]
            # Use proper xr.concat with explicit typing and optimized settings
            # compat="override" skips expensive coordinate equality checks
            # coords="minimal" avoids duplicating coordinates
            concat_kwargs = {
                "dim": "time",
                "coords": "minimal",
                "compat": "override",
                "join": "outer",
            }
            hist_common = hist_data
            data_common = data

            if "member_id" in data.dims and "member_id" in hist_data.dims:
                # Find common member_ids between historical and SSP data
                common_members = np.intersect1d(
                    hist_data.member_id.values,
                    data.member_id.values,
                )

                # Select only matching members
                hist_common = hist_data.sel(member_id=common_members)
                data_common = data.sel(member_id=common_members)

            # Capture variable-level attrs and spatial coords BEFORE concat
            orig_var_attrs = {}
            orig_spatial_coords = {}
            if isinstance(data, xr.Dataset):
                orig_var_attrs = {var: dict(data[var].attrs) for var in data.data_vars}
                spatial_coord_names = ["Lambert_Conformal", "x", "y"]
                orig_spatial_coords = {
                    name: data.coords[name]
                    for name in spatial_coord_names
                    if name in data.coords
                }

            if isinstance(data, xr.Dataset) and isinstance(hist_common, xr.Dataset):
                extended_data = xr.concat([hist_common, data_common], **concat_kwargs)  # type: ignore
            elif isinstance(data, xr.DataArray) and isinstance(
                hist_common, xr.DataArray
            ):
                extended_data = xr.concat([hist_common, data_common], **concat_kwargs)  # type: ignore
            else:
                # Handle mixed types by converting to same type
                if isinstance(data_common, xr.Dataset):
                    if isinstance(hist_common, xr.DataArray):
                        hist_data = hist_common.to_dataset()
                    extended_data = xr.concat([hist_common, data_common], **concat_kwargs)  # type: ignore
                else:  # data is DataArray
                    if isinstance(hist_common, xr.Dataset):
                        data_common = data_common.to_dataset()
                    extended_data = xr.concat([hist_common, data], **concat_kwargs)  # type: ignore

            # Preserve SSP attributes (dataset-level)
            extended_data.attrs.update(data.attrs)

            # Restore variable-level attrs (including grid_mapping)
            if isinstance(extended_data, xr.Dataset):
                for var, var_attrs in orig_var_attrs.items():
                    if var in extended_data.data_vars:
                        extended_data[var].attrs.update(var_attrs)

            # Restore spatial coordinates (Lambert_Conformal, etc.)
            for coord_name, coord_val in orig_spatial_coords.items():
                if coord_name not in extended_data.coords:
                    extended_data = extended_data.assign_coords({coord_name: coord_val})
            # add key attr indicating historical data was prepended
            extended_data.attrs["historical_prepended"] = True
            ret[key] = extended_data

        except (ValueError, TypeError, KeyError, AttributeError) as e:
            logger.warning(
                f"\n\nFailed to concatenate historical and SSP data for {key}: {e}"
                f"\nSince no historical data is available, this data is dropped.\n"
            )

    return ret


def get_station_coordinates(
    station_identifier: str, catalog, stations_df=None
) -> tuple[float, float, dict]:
    """
    Get lat/lon coordinates and metadata for a station identifier.

    This function provides a centralized way to extract station coordinates
    from the catalog. It's used by both the Clip processor and the
    BiasAdjustModelToStation processor.

    Parameters
    ----------
    station_identifier : str
        Station code (e.g., "KSAC") or full station name (e.g., "Sacramento (KSAC)")
    catalog : DataCatalog
        Data catalog instance for accessing station metadata
    stations_df : pd.DataFrame, optional
        Pre-loaded stations DataFrame. If None, will be loaded from catalog.

    Returns
    -------
    tuple[float, float, dict]
        Latitude, longitude, and station metadata dictionary containing:
        - station_id: Station ID code
        - station_name: Full station name
        - city: City name
        - state: State abbreviation
        - elevation: Elevation value (if available)

    Raises
    ------
    RuntimeError
        If catalog is not set or station data is not available
    ValueError
        If station is not found or multiple matches exist

    Examples
    --------
    >>> lat, lon, metadata = get_station_coordinates("KSAC", catalog)
    >>> print(f"Sacramento station at ({lat}, {lon})")
    >>> print(f"Elevation: {metadata['elevation']}")
    """
    from climakitae.core.constants import UNSET
    from climakitae.new_core.data_access.data_access import DataCatalog

    # Validate catalog
    if catalog is UNSET or not isinstance(catalog, DataCatalog):
        raise RuntimeError("DataCatalog is not set. Cannot access station data.")

    # Load stations if not provided
    if stations_df is None:
        stations_df = catalog["stations"]

    if stations_df is None or len(stations_df) == 0:
        raise RuntimeError("Station data is not available in the catalog.")

    # Use the generalized matching logic
    match = find_station_match(station_identifier, stations_df)

    if len(match) == 0:
        # Station not found - provide suggestions
        all_stations = stations_df["ID"].tolist() + stations_df["station"].tolist()
        from climakitae.new_core.param_validation.param_validation_tools import (
            _get_closest_options,
        )

        suggestions = _get_closest_options(station_identifier, all_stations, cutoff=0.5)

        error_msg = f"Station '{station_identifier}' not found in station database."
        if suggestions:
            error_msg += "\n\nDid you mean one of these?\n  - " + "\n  - ".join(
                suggestions[:5]
            )
        error_msg += "\n\nTo see all available stations, use: cd.show_station_options()"

        raise ValueError(error_msg)

    if len(match) > 1:
        # Multiple matches found - show options
        station_list = match[["ID", "station", "city", "state"]].to_string(index=False)
        raise ValueError(
            f"Multiple stations match '{station_identifier}':\n{station_list}\n\n"
            f"Please use a more specific identifier."
        )

    # Extract coordinates and metadata
    station_row = match.iloc[0]
    lat = float(station_row["LAT_Y"])
    lon = float(station_row["LON_X"])

    metadata = {
        "station_id": station_row["ID"],  # 4-letter airport code (e.g., "KSAC")
        "station_id_numeric": station_row.get(
            "station id", None
        ),  # Numeric ID for HadISD files
        "station_name": station_row["station"],
        "city": station_row["city"],
        "state": station_row["state"],
        "elevation": station_row.get("elevation", None),
    }

    return lat, lon, metadata


def convert_stations_to_points(
    station_identifiers: list[str], catalog, stations_df=None
) -> tuple[list[tuple[float, float]], list[dict]]:
    """
    Convert a list of station identifiers to lat/lon coordinates.

    This function provides batch conversion of station identifiers to
    coordinates, used by processors that need to work with multiple stations.

    Parameters
    ----------
    station_identifiers : list[str]
        List of station codes or names
    catalog : DataCatalog
        Data catalog instance for accessing station metadata
    stations_df : pd.DataFrame, optional
        Pre-loaded stations DataFrame. If None, will be loaded from catalog.

    Returns
    -------
    tuple[list[tuple[float, float]], list[dict]]
        List of (lat, lon) tuples and list of metadata dictionaries

    Raises
    ------
    ValueError
        If any station is not found or if there are validation errors

    Examples
    --------
    >>> stations = ["KSAC", "KSFO", "KLAX"]
    >>> points, metadata = convert_stations_to_points(stations, catalog)
    >>> for (lat, lon), meta in zip(points, metadata):
    ...     print(f"{meta['station_name']}: ({lat}, {lon})")
    """
    # Load stations once if not provided
    if stations_df is None:
        from climakitae.core.constants import UNSET
        from climakitae.new_core.data_access.data_access import DataCatalog

        if catalog is UNSET or not isinstance(catalog, DataCatalog):
            raise RuntimeError("DataCatalog is not set. Cannot access station data.")
        stations_df = catalog["stations"]

    points = []
    metadata_list = []

    for station_id in station_identifiers:
        try:
            lat, lon, metadata = get_station_coordinates(
                station_id, catalog, stations_df
            )
            points.append((lat, lon))
            metadata_list.append(metadata)
        except ValueError as e:
            # Re-raise with context about which station failed
            raise ValueError(f"Error processing station '{station_id}': {str(e)}")

    return points, metadata_list


def resolve_hdp_stations(station_identifiers: list, hdp_df) -> tuple:
    """Resolve and validate HDP station identifiers against the HDP catalog.

    Validates that every requested station exists in the catalog. Stations
    may span multiple HDP networks in a single call.

    Parameters
    ----------
    station_identifiers : list[str]
        HDP `station_id` values.
    hdp_df : pd.DataFrame
        The HDP catalog dataframe (e.g. `DataCatalog().hdp.df`), with
        `network_id` and `station_id` columns.

    Returns
    -------
    tuple[list[str], list[str]]
        The validated `station_id` values (in input order) and the sorted
        list of distinct `network_id`s spanned by those stations.

    Raises
    ------
    ValueError
        If any station is not found.

    Examples
    --------
    >>> station_ids, network_ids = resolve_hdp_stations(
    ...     ["ASOSAWOS_69007093217"], DataCatalog().hdp.df
    ... )
    """
    station_ids = []
    missing = []
    networks_by_station: dict = {}

    for station_id in station_identifiers:
        match = hdp_df[hdp_df["station_id"] == station_id]

        if match.empty:
            missing.append(station_id)
            continue

        station_ids.append(station_id)
        networks_by_station[station_id] = set(match["network_id"].unique())

    if missing:
        raise ValueError(
            f"The following HDP station(s) were not found: {', '.join(missing)}. "
            "Use DataCatalog().hdp.df to browse available network_id/station_id "
            "combinations."
        )

    all_networks = sorted(
        {network for networks in networks_by_station.values() for network in networks}
    )

    return station_ids, all_networks


def resolve_airport_code_to_hdp_station_id(
    identifier: str, stations_df, hdp_df=None
) -> str:
    """Translate a legacy airport code/name into its HDP ASOSAWOS `station_id`.

    HDP's numeric `station_id` suffix for the `ASOSAWOS` network is the same
    USAF/WBAN identifier used by the legacy HadISD station lookup table
    (`catalog["stations"]`), so that table still doubles as an airport-code
    lookup for ASOS stations, e.g. "KSAC" or "Sacramento (KSAC)" resolves to
    "ASOSAWOS_72483023232".

    Some legacy stations (those with a placeholder WBAN of 99999) are not in
    HDP's ASOSAWOS network but are in OtherISD under the same numeric id.
    When `hdp_df` is provided and the ASOSAWOS id isn't in it, the OtherISD
    id is returned instead if it exists.

    Only strings that look like a legacy airport code/name (per
    `is_station_identifier`) are translated; anything else (an already-formed
    HDP `station_id`) is returned unchanged, so this is safe to apply
    unconditionally to HDP identifiers.

    Parameters
    ----------
    identifier : str
        Station identifier as provided by the user.
    stations_df : pd.DataFrame
        The legacy HadISD station lookup table (`catalog["stations"]`), with
        `ID`, `station`, and `station id` columns.
    hdp_df : pd.DataFrame, optional
        The HDP catalog dataframe (e.g. `DataCatalog().hdp.df`), with a
        `station_id` column. Used to fall back to the OtherISD network.

    Returns
    -------
    str
        The HDP `station_id` if `identifier` matched a known airport
        code/name, otherwise `identifier` unchanged.

    Raises
    ------
    ValueError
        If the identifier ambiguously matches more than one legacy station.

    Examples
    --------
    >>> resolve_airport_code_to_hdp_station_id("KSAC", stations_df)
    'ASOSAWOS_72483023232'
    >>> resolve_airport_code_to_hdp_station_id("ASOSAWOS_69007093217", stations_df)
    'ASOSAWOS_69007093217'
    """
    if not is_station_identifier(identifier):
        return identifier

    if stations_df is None or len(stations_df) == 0:
        return identifier

    match = find_station_match(identifier, stations_df)

    if len(match) == 0:
        return identifier

    if len(match) > 1:
        station_list = match[["ID", "station"]].to_string(index=False)
        raise ValueError(
            f"Multiple legacy stations match '{identifier}':\n{station_list}\n\n"
            "Please use a more specific identifier."
        )

    numeric_id = match.iloc[0].get("station id")
    if numeric_id is None or (isinstance(numeric_id, float) and pd.isna(numeric_id)):
        return identifier

    asos_id = f"ASOSAWOS_{numeric_id}"
    if hdp_df is not None:
        hdp_station_ids = set(hdp_df["station_id"])
        other_isd_id = f"OtherISD_{numeric_id}"
        if asos_id not in hdp_station_ids and other_isd_id in hdp_station_ids:
            return other_isd_id

    return asos_id
