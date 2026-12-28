"""
Validator for parameters provided to Clip Processor.
"""

from __future__ import annotations

import logging
import os
import pprint
from typing import Any, Callable, Tuple

from climakitae.core.constants import UNSET
from climakitae.new_core.data_access.data_access import DataCatalog
from climakitae.new_core.param_validation.abc_param_validation import (
    register_processor_validator,
)
from climakitae.new_core.param_validation.param_validation_tools import (
    _get_closest_options,
)
from climakitae.new_core.processors.clip_request import (
    ClipKind,
    ClipRequest,
    classify_clip_value,
)
from climakitae.new_core.processors.processor_utils import find_station_match

# Module logger
logger = logging.getLogger(__name__)


@register_processor_validator("clip")
def validate_clip_param(
    value: Any,
    **kwargs: Any,
) -> bool:
    """
    Validate parameter passed to Clip Processor.

    The value is first classified by its shape with
    :func:`~climakitae.new_core.processors.clip_request.classify_clip_value`,
    the same function that the ``Clip`` processor uses. This function then
    checks what the shape cannot show: that files exist, that stations and
    boundaries are known, that coordinates are in range, and that list items
    are unique.

    Parameters
    ----------
    value : Any
        Parameter value to validate: a boundary, station, or file string; a
        list of names or (lat, lon) points; a point or bounding-box tuple; a
        dict with ``boundaries`` or ``points``; or a GeoDataFrame.

    Returns
    -------
    bool
        True if the parameter is valid. False, with a logged warning,
        otherwise.
    """
    logger.debug("validate_clip_param called with value: %s", value)

    if value is None or value is UNSET:
        msg = "Clip parameter cannot be None. Please provide a valid boundary key, list of keys, file path, or coordinate bounds."
        logger.warning(msg)
        return False

    try:
        request = classify_clip_value(value)
    except ValueError as e:
        logger.warning("\n\nInvalid parameter for Clip processor. %s", e)
        return False

    if not _validate_request(request):
        return False

    if isinstance(value, dict):
        _warn_about_dict_options(value, request)
    return True


def _validate_request(request: ClipRequest) -> bool:
    """
    Check the parts of a classified clip request that need data or ranges.

    Parameters
    ----------
    request : ClipRequest
        The classified clip value.

    Returns
    -------
    bool
        True if the request is valid, False otherwise.
    """
    match request.kind:
        case ClipKind.FILE:
            return _validate_file_path(request.target)
        case ClipKind.STATION:
            return _validate_station_identifier(request.target)
        case ClipKind.BOUNDARY:
            return _validate_boundary_key_string(request.target)
        case ClipKind.STATIONS:
            return _validate_items(
                request.target, _validate_station_identifier, "station identifiers"
            )
        case ClipKind.BOUNDARIES:
            return _validate_items(
                request.target, _validate_boundary_key_string, "boundary keys"
            )
        case ClipKind.POINT:
            return _validate_single_point(request.target)
        case ClipKind.POINTS:
            return _validate_items(request.target, _validate_single_point, "points")
        case ClipKind.BBOX:
            return _validate_bbox(request.target)
        case ClipKind.GEODATAFRAME:
            return True
    return False


def _validate_file_path(path: str) -> bool:
    """
    Check that a geospatial file path exists.

    Parameters
    ----------
    path : str
        File path to check.

    Returns
    -------
    bool
        True if the path exists, False otherwise.
    """
    if os.path.exists(path):
        logger.info("Clip parameter is a valid file path: %s", path)
        return True
    logger.warning(
        "File path '%s' does not exist. Please provide a valid file path to a "
        "shapefile or other geospatial data.",
        path,
    )
    return False


def _validate_items(
    items: Tuple[Any, ...], validate_one: Callable[[Any], bool], label: str
) -> bool:
    """
    Validate each item of a clip list, then reject duplicates.

    Every item is checked, so the user sees a warning for each bad item.

    Parameters
    ----------
    items : tuple
        Normalized list items from the clip request.
    validate_one : Callable[[Any], bool]
        Validator for one item. It logs its own warning on failure.
    label : str
        Plural name of the items, for the duplicate warning.

    Returns
    -------
    bool
        True if all items are valid and unique, False otherwise.
    """
    results = [validate_one(item) for item in items]
    if not all(results):
        return False

    duplicates = sorted({item for item in items if items.count(item) > 1}, key=str)
    if duplicates:
        logger.warning(
            "Duplicate %s found in the clip list: %s. Please remove duplicates.",
            label,
            duplicates,
        )
        return False
    return True


def _warn_about_dict_options(value: dict, request: ClipRequest) -> None:
    """
    Warn about dict options that have no effect.

    Parameters
    ----------
    value : dict
        The raw clip dict.
    request : ClipRequest
        The classified clip value.
    """
    item = "point" if request.kind is ClipKind.POINTS else "boundary"
    if request.separated and len(request.target) == 1:
        logger.warning(
            "Using 'separated': True with a single %s has no effect. "
            "Consider removing the 'separated' option or adding more %ss.",
            item,
            item,
        )

    known_keys = {"points" if item == "point" else "boundaries", "separated", "persist"}
    unknown_keys = set(value) - known_keys
    if unknown_keys:
        logger.warning(
            "Unknown keys in clip dict parameter: %s. Valid keys are: %s",
            unknown_keys,
            known_keys,
        )


def _validate_single_point(point: Tuple[float, float]) -> bool:
    """
    Check that a (lat, lon) point is in range.

    Parameters
    ----------
    point : tuple of float
        The (lat, lon) point.

    Returns
    -------
    bool
        True if the point is valid, False otherwise
    """
    lat, lon = point
    if not (-90.0 <= lat <= 90.0):
        logger.warning("Latitude must be between -90 and 90 degrees. Got: %s", lat)
        return False

    if not (-180.0 <= lon <= 180.0):
        logger.warning("Longitude must be between -180 and 180 degrees. Got: %s", lon)
        return False

    return True


def _validate_bbox(
    bbox: Tuple[Tuple[float, float], Tuple[float, float]],
) -> bool:
    """
    Check that bounding-box coordinates are in range and ordered.

    Parameters
    ----------
    bbox : tuple
        ``((lat_min, lat_max), (lon_min, lon_max))`` as floats.

    Returns
    -------
    bool
        True if the bounds are valid, False otherwise.
    """
    for (min_val, max_val), name, limit in (
        (bbox[0], "latitude", 90.0),
        (bbox[1], "longitude", 180.0),
    ):
        if not (-limit <= min_val <= limit and -limit <= max_val <= limit):
            logger.warning(
                "\n\n%s values must be between -%s and %s degrees. "
                "\nGot %s bounds: (%s, %s)",
                name.capitalize(),
                limit,
                limit,
                name,
                min_val,
                max_val,
            )
            return False

        if min_val > max_val:
            logger.warning(
                "\n\nMinimum %s must be less than or equal to maximum %s. "
                "\nGot %s bounds: (%s, %s)",
                name,
                name,
                name,
                min_val,
                max_val,
            )
            return False

    return True


def _validate_station_identifier(value: str) -> bool:
    """
    Validate a station identifier string.

    Parameters
    ----------
    value : str
        Station identifier to validate

    Returns
    -------
    bool
        True if the station identifier is valid
    """
    logger.debug("Validating station identifier: %s", value)
    try:
        catalog = DataCatalog()
        stations_df = catalog.get("stations")

        if stations_df is None or len(stations_df) == 0:
            msg = "Station data is not available. Cannot validate station identifier."
            logger.warning(msg)
            return False

        # Use the generalized matching logic
        match = find_station_match(value, stations_df)

        if len(match) == 0:
            # Station not found - provide suggestions from both stations and boundaries
            all_stations = stations_df["ID"].tolist() + stations_df["station"].tolist()
            station_suggestions = _get_closest_options(value, all_stations, cutoff=0.5)

            # Also check if this might be a boundary key
            boundary_dict = DataCatalog().list_clip_boundaries()
            boundary_list = []
            for _, v in boundary_dict.items():
                boundary_list.extend(v)
            boundary_suggestions = _get_closest_options(
                value, boundary_list, cutoff=0.6
            )

            error_msg = f"Station '{value}' not found in station database."
            logger.warning(error_msg)

            if station_suggestions:
                error_msg += (
                    "\n\nDid you mean one of these stations?\n  - "
                    + "\n  - ".join(station_suggestions[:5])
                )

            if boundary_suggestions:
                error_msg += (
                    "\n\nOr did you mean one of these boundaries?\n  - "
                    + "\n  - ".join(boundary_suggestions[:5])
                )

            error_msg += (
                "\n\nTo see all available stations, use: cd.show_station_options()"
            )

            logger.warning(error_msg)
            return False

        if len(match) > 1:
            # Multiple matches found - show options
            station_list = (
                match[["ID", "station", "city", "state"]].head(5).to_string(index=False)
            )
            msg = (
                f"Multiple stations match '{value}':\n{station_list}\n"
                f"{'... and more' if len(match) > 5 else ''}\n\nPlease use a more specific identifier (4-character code like 'KSAC')."
            )
            logger.warning(msg)
            return False

        # Valid station found
        logger.info("Station identifier validated: %s", value)
        return True

    except Exception as e:
        logger.error("Error validating station identifier: %s", e, exc_info=True)
        return False


def _validate_boundary_key_string(value: str, raise_on_invalid: bool = True) -> bool:
    """
    Validate a boundary key string with case sensitivity handling.

    Parameters
    ----------
    value : str
        Boundary key to validate
    raise_on_invalid : bool, default True
        Whether to raise an exception on invalid keys

    Returns
    -------
    Union[str, None]
        Validated boundary key or None if invalid

    Raises
    ------
    ValueError
        If raise_on_invalid is True and the key appears invalid
    """
    logger.debug("Validating boundary key string: %s", value)
    # Basic validation - check for obviously invalid patterns
    if len(value) > 200:  # Unreasonably long boundary key
        logger.warning(
            f"\n\nBoundary key is too long ({len(value)} characters). "
            f"\nExpected keys like 'CA', 'Los Angeles County', etc."
        )
        return False

    # Check for invalid characters that would never be in boundary names
    invalid_chars = ["<", ">", "|", '"', "?", "*", "\n", "\r", "\t"]
    if any(char in value for char in invalid_chars):
        logger.warning(
            f"\n\nBoundary key contains invalid characters: '{value}'. "
            f"\nExpected keys like 'CA', 'Los Angeles County', 'PG&E', etc."
        )
        return False

    # For common case variations, provide helpful warnings
    result = _warn_about_case_sensitivity(value)
    logger.info("Boundary key '%s' validation result: %s", value, result)
    return result


def _warn_about_case_sensitivity(value: str) -> bool:
    """
    Provide warnings about potential case sensitivity issues.

    Parameters
    ----------
    value : str
        The boundary key value to check

    Returns
    -------
    bool
        True if the value is valid, False otherwise with warning
    """
    # Common case variations that users might try
    boundary_dict = DataCatalog().list_clip_boundaries()
    boundary_list = []
    for _, v in boundary_dict.items():
        boundary_list.extend(v)
    suggestions = _get_closest_options(value, boundary_list)

    # Handle case where suggestions is None
    if suggestions is None:
        suggestions = []

    if value in suggestions:
        # If the value is already in the suggestions, it is valid
        return True

    if not suggestions:
        msg = (
            f"Boundary key '{value}' does not match any known boundary keys. Please check the spelling or case of the boundary key. Boundary keys are typically case-sensitive."
            f"\n\n{pprint.pformat(boundary_list, indent=4, width=80)}"
        )
        logger.warning(msg)
        return False

    if suggestions:
        # Provide additional hints for common case issues
        hint = ""
        if value.islower() and len(value) <= 3:  # Probably a state abbreviation
            hint = f"\nNote: '{value}' is all lowercase. If this is a state abbreviation, it should probably be uppercase (e.g., '{value.upper()}')."
        elif "county" in value.lower() and not value.endswith("County"):
            hint = "\nNote: County names typically end with 'County' (e.g., 'Los Angeles County')."

        msg = f"Boundary key '{value}' may have case sensitivity issues. Did you mean any of the following options: {suggestions}. Boundary keys are typically case-sensitive. {hint}"
        logger.warning(msg)
        return False

    return False
