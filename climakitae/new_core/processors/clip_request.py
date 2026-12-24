"""
Classify the ``clip`` processor value into one request kind.

The ``clip`` validator and the ``Clip`` processor both read the same user value.
This module decides what that value asks for, so the two cannot disagree.
The decision uses only the shape of the value. It does not read the data
catalog, so it does not check that a boundary, station, or file exists.
The validator does those checks after classification.

Classes
-------
ClipKind
    The kinds of spatial selection that ``clip`` supports.
ClipRequest
    A classified ``clip`` value with its normalized target and options.

Functions
---------
classify_clip_value
    Classify a raw ``clip`` value, or raise ``ValueError`` for a bad shape.
"""

from __future__ import annotations

import enum
import numbers
import os
from dataclasses import dataclass
from typing import Any

import geopandas as gpd

from climakitae.new_core.processors.processor_utils import is_station_identifier

GEOSPATIAL_FILE_EXTENSIONS = (
    ".shp",
    ".geojson",
    ".gpkg",
    ".kml",
    ".kmz",
    ".gdb",
    ".zip",
)

_DICT_EXAMPLES = (
    "Examples:\n"
    "  {'boundaries': ['CA', 'OR', 'WA'], 'separated': True}\n"
    "  {'points': [(37.7749, -122.4194), (34.0522, -118.2437)], 'separated': True}"
)


class ClipKind(enum.Enum):
    """Kinds of spatial selection that the ``clip`` processor supports."""

    BOUNDARY = "boundary"
    BOUNDARIES = "boundaries"
    FILE = "file"
    STATION = "station"
    STATIONS = "stations"
    POINT = "point"
    POINTS = "points"
    BBOX = "bbox"
    GEODATAFRAME = "geodataframe"


@dataclass(frozen=True)
class ClipRequest:
    """A classified ``clip`` value.

    Parameters
    ----------
    kind : ClipKind
        The kind of spatial selection.
    target : Any
        The normalized selection target. Its type depends on ``kind``:

        - ``BOUNDARY``, ``FILE``, ``STATION``: ``str`` with surrounding
          whitespace removed
        - ``BOUNDARIES``, ``STATIONS``: ``tuple[str, ...]``
        - ``POINT``: ``(lat, lon)`` as floats
        - ``POINTS``: ``tuple`` of ``(lat, lon)`` float pairs
        - ``BBOX``: ``((lat_min, lat_max), (lon_min, lon_max))`` as floats
        - ``GEODATAFRAME``: the ``geopandas.GeoDataFrame``
    separated : bool, default False
        From the dict form. For ``BOUNDARIES``, clip each boundary separately.
        For ``POINTS``, extract the points along a ``points`` dimension.
    persist : bool or None, default None
        The ``persist`` value from the dict form, or None if not given.
    """

    kind: ClipKind
    target: Any
    separated: bool = False
    persist: bool | None = None


def is_file_path_like(value: str) -> bool:
    """Return True if ``value`` names a geospatial file.

    A string names a file if it exists on disk or ends with a known geospatial
    file extension. A path separator alone is not enough, because some
    boundary names contain one (for example ``"Burbank/Glendale"``).

    Parameters
    ----------
    value : str
        String to check.

    Returns
    -------
    bool
        True if the string names a geospatial file.
    """
    return value.lower().endswith(GEOSPATIAL_FILE_EXTENSIONS) or os.path.exists(value)


def _is_real(value: Any) -> bool:
    """Return True for a real number that is not a bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _as_pair(value: Any) -> tuple[float, float] | None:
    """Return ``value`` as a float pair, or None if it is not two numbers."""
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(_is_real(v) for v in value)
    ):
        return float(value[0]), float(value[1])
    return None


def _as_bbox(value: Any) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return ``value`` as a bounding box, or None if it is not two pairs."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return None
    lat_bounds, lon_bounds = _as_pair(value[0]), _as_pair(value[1])
    if lat_bounds is None or lon_bounds is None:
        return None
    return lat_bounds, lon_bounds


def _classify_string(value: str) -> ClipRequest:
    """Classify a string as a file, station, or boundary, in that order."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(
            "Empty or whitespace-only strings are not valid clip parameters. "
            "Please provide a valid boundary key (e.g., 'CA'), file path, "
            "station code (e.g., 'KSAC'), or coordinate bounds."
        )
    if is_file_path_like(cleaned):
        return ClipRequest(ClipKind.FILE, cleaned)
    if is_station_identifier(cleaned):
        return ClipRequest(ClipKind.STATION, cleaned)
    return ClipRequest(ClipKind.BOUNDARY, cleaned)


def _classify_names(values: list) -> ClipRequest:
    """Classify a list of strings as stations or boundaries."""
    cleaned = tuple(v.strip() for v in values)
    empty = [repr(v) for v, c in zip(values, cleaned) if not c]
    if empty:
        raise ValueError(
            f"Found {len(empty)} empty or whitespace-only items in the clip "
            f"list: {', '.join(empty)}."
        )
    if all(is_station_identifier(c) for c in cleaned):
        return ClipRequest(ClipKind.STATIONS, cleaned)
    return ClipRequest(ClipKind.BOUNDARIES, cleaned)


def _classify_list(value: list) -> ClipRequest:
    """Classify a list as stations, boundaries, or points."""
    if not value:
        raise ValueError(
            "Empty list is not valid for clip parameters. Please provide boundary "
            "keys (e.g., ['CA', 'OR']) or (lat, lon) points."
        )
    if all(isinstance(item, str) for item in value):
        return _classify_names(value)

    points = [_as_pair(item) for item in value]
    if all(p is not None for p in points):
        return ClipRequest(ClipKind.POINTS, tuple(points))

    if all(_as_bbox(item) is not None for item in value):
        raise ValueError(
            "A list of bounding boxes is not supported. Clip one bounding box "
            "((lat_min, lat_max), (lon_min, lon_max)) at a time, or use a list "
            "of (lat, lon) points."
        )
    types = sorted({type(item).__name__ for item in value})
    raise ValueError(
        "A clip list must contain only boundary or station names, or only "
        f"(lat, lon) points. Found item types: {', '.join(types)}."
    )


def _classify_tuple(value: tuple) -> ClipRequest:
    """Classify a tuple as one point or one bounding box."""
    point = _as_pair(value)
    if point is not None:
        return ClipRequest(ClipKind.POINT, point)
    bbox = _as_bbox(value)
    if bbox is not None:
        return ClipRequest(ClipKind.BBOX, bbox)
    raise ValueError(
        "A clip tuple must be a (lat, lon) point such as (35.0, -120.0), or "
        "bounds such as ((32.0, 42.0), (-125.0, -114.0)). "
        f"Got: {value!r}."
    )


def _classify_dict(value: dict) -> ClipRequest:
    """Classify the dict form, which holds ``boundaries`` or ``points``."""
    has_boundaries = "boundaries" in value
    has_points = "points" in value
    if has_boundaries and has_points:
        raise ValueError(
            "Dict parameter for Clip cannot contain both 'boundaries' and "
            "'points' keys. Please use only one. " + _DICT_EXAMPLES
        )
    if not has_boundaries and not has_points:
        raise ValueError(
            "Dict parameter for Clip must contain 'boundaries' or 'points' key. "
            + _DICT_EXAMPLES
        )

    separated = value.get("separated", False)
    if not isinstance(separated, bool):
        raise ValueError(
            "'separated' must be a boolean (True or False), got "
            f"{type(separated).__name__}."
        )
    persist = value.get("persist")

    if has_boundaries:
        boundaries = value["boundaries"]
        if not isinstance(boundaries, list) or not all(
            isinstance(b, str) for b in boundaries
        ):
            raise ValueError(
                "'boundaries' must be a list of boundary names. " + _DICT_EXAMPLES
            )
        if not boundaries:
            raise ValueError("'boundaries' must not be empty. " + _DICT_EXAMPLES)
        names = _classify_names(boundaries)
        return ClipRequest(names.kind, names.target, separated, persist)

    points = value["points"]
    if not isinstance(points, list) or not points:
        raise ValueError(
            "'points' must be a non-empty list of (lat, lon) pairs. " + _DICT_EXAMPLES
        )
    pairs = [_as_pair(p) for p in points]
    bad = [
        f"index {i}: {p!r}" for i, (p, q) in enumerate(zip(points, pairs)) if q is None
    ]
    if bad:
        raise ValueError(
            "Each item in 'points' must be two numbers (lat, lon). "
            f"Invalid points: {', '.join(bad)}."
        )
    return ClipRequest(ClipKind.POINTS, tuple(pairs), separated, persist)


def classify_clip_value(value: Any) -> ClipRequest:
    """Classify a raw ``clip`` value by its shape.

    Parameters
    ----------
    value : str | list | tuple | dict | geopandas.GeoDataFrame
        The value given to the ``clip`` processor.

    Returns
    -------
    ClipRequest
        The request kind, the normalized target, and the dict options.

    Raises
    ------
    ValueError
        If the value has a shape that ``clip`` does not support.

    Notes
    -----
    A string is a file if it exists or has a geospatial file extension. Else
    it is a station if it looks like a station code (``"KSAC"``) or name
    (``"Sacramento (KSAC)"``). Else it is a boundary key. A list of strings
    is a list of stations only if every item looks like a station.

    Examples
    --------
    >>> classify_clip_value("CA").kind
    <ClipKind.BOUNDARY: 'boundary'>
    >>> classify_clip_value((37.77, -122.42)).target
    (37.77, -122.42)
    >>> classify_clip_value({"points": [(34.0, -118.0)], "separated": True}).separated
    True
    """
    match value:
        case str():
            return _classify_string(value)
        case gpd.GeoDataFrame():
            return ClipRequest(ClipKind.GEODATAFRAME, value)
        case dict():
            return _classify_dict(value)
        case list():
            return _classify_list(value)
        case tuple():
            return _classify_tuple(value)
    raise ValueError(
        "Invalid value type for clipping. Expected str, list, tuple, dict, or "
        f"GeoDataFrame but got {type(value).__name__}. Valid examples: 'CA', "
        "['CA', 'OR'], (37.77, -122.42), ((32.0, 42.0), (-125.0, -114.0)), or "
        "{'boundaries': ['CA', 'OR'], 'separated': True}"
    )
