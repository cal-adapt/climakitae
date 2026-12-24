"""
Data processor to clip data based on spatial boundaries.

This module provides the `Clip` processor class for spatial data clipping operations
in the climakitae data processing pipeline. It supports multiple clipping modes
including boundary-based clipping, coordinate-based clipping, and point-based
gridcell extraction.

Classes
-------
Clip : DataProcessor
    Main processor class for clipping operations with support for:
    - Single and multiple boundary clipping using predefined boundaries
    - Coordinate bounding box clipping
    - Single and multiple point closest-gridcell extraction
    - Custom geometry clipping from shapefiles

Clipping Modes
--------------
1. **Boundary Clipping**: Clip data using predefined administrative or utility boundaries
   - Single boundary: `Clip("CA")` or `Clip("Los Angeles County")`
   - Multiple boundaries: `Clip(["CA", "OR", "WA"])` (combined using union)
   - Supports states, counties, cities, watersheds, utilities, and forecast zones

2. **Station Clipping**: Clip data to weather station locations
   - Single station by code: `Clip("KSAC")` - Sacramento station
   - Single station by name: `Clip("Sacramento (KSAC)")`
   - Multiple stations: `Clip(["KSAC", "KBFL", "KSFO"])` - returns closest gridcells

3. **Coordinate Clipping**: Clip data using lat/lon coordinate bounds
   - Bounding box: `Clip(((lat_min, lat_max), (lon_min, lon_max)))`
   - Single point: `Clip((lat, lon))` - returns closest gridcell
   - Multiple points: `Clip([(lat1, lon1), (lat2, lon2)])` - returns closest gridcells

4. **Custom Geometry**: Clip using custom shapefiles or GeoDataFrames
   - Shapefile path: `Clip("/path/to/shapefile.shp")`
   - GeoDataFrame: `Clip(gdf)` where ``gdf`` is a ``geopandas.GeoDataFrame``

Key Features
------------
- **Common-Cell Multi-Variable Selection**: For point-based multi-variable queries,
  selects cells by coordinates and applicable land masks without inspecting measurements
- **Single-Variable Fallback**: Retains the existing nearest-cell validity search and
  neighborhood averaging behavior
- **Efficient Multi-Point Processing**: Uses vectorized operations for multiple
  points to minimize computation time
- **Duplicate Filtering**: Automatically removes duplicate gridcells when multiple
  points map to the same location
- **Comprehensive Error Handling**: Provides detailed error messages and suggestions
  for invalid boundary keys
- **Context Tracking**: Records clipping operations in dataset attributes for
  reproducibility and provenance

Data Types Supported
--------------------
- xarray.Dataset
- xarray.DataArray
- Dictionary of datasets/arrays
- Lists/tuples of datasets/arrays

Dependencies
------------
- geopandas: For geometry operations and spatial data handling
- shapely: For geometric operations and coordinate transformations
- xarray: For multi-dimensional data array operations
- rioxarray: For rasterio-based clipping operations
- pyproj: For coordinate reference system transformations
- geopy: For geodesic distance calculations

Examples
--------
>>> # Single state boundary
>>> processor = Clip("CA")
>>> clipped_data = processor.execute(dataset, context)

>>> # Single city boundary
>>> processor = Clip("Los Angeles")
>>> clipped_data = processor.execute(dataset, context)

>>> # Multiple state boundaries (union)
>>> processor = Clip(["CA", "OR", "WA"])
>>> clipped_data = processor.execute(dataset, context)

>>> # Single station by code
>>> processor = Clip("KSAC")  # Sacramento station
>>> clipped_data = processor.execute(dataset, context)

>>> # Multiple stations
>>> processor = Clip(["KSAC", "KBFL", "KSFO"])  # Sacramento, Bakersfield, San Francisco
>>> clipped_data = processor.execute(dataset, context)

>>> # Coordinate bounding box
>>> processor = Clip(((32.0, 42.0), (-125.0, -114.0)))
>>> clipped_data = processor.execute(dataset, context)

>>> # Single point (closest gridcell)
>>> processor = Clip((37.7749, -122.4194))  # San Francisco
>>> clipped_data = processor.execute(dataset, context)

>>> # Multiple points (closest gridcells)
>>> points = [(37.7749, -122.4194), (34.0522, -118.2437)]  # SF and LA
>>> processor = Clip(points)
>>> clipped_data = processor.execute(dataset, context)

>>> # Custom shapefile
>>> processor = Clip("/path/to/custom_boundary.shp")
>>> clipped_data = processor.execute(dataset, context)

>>> # GeoDataFrame
>>> import geopandas as gpd
>>> gdf = gpd.read_file("/path/to/custom_boundary.shp")
>>> processor = Clip(gdf)
>>> clipped_data = processor.execute(dataset, context)

Notes
-----
- The processor requires a DataCatalog to access predefined boundary data
- Multi-variable point clipping selects a common coordinate cell for all variables and
  preserves NaNs; single-variable clipping retains its validity-based fallback
- Multi-point operations are optimized using vectorized calculations where possible
- All clipping operations preserve the original data's coordinate reference system
- Results include metadata about the clipping operation in the dataset attributes
"""

import logging
import os
from typing import Any, Dict, Iterable, Union

import geopandas as gpd
import pandas as pd
import pyproj
import xarray as xr

# geodesic distance not used in immediate-neighborhood search
from shapely.geometry import box, mapping

from climakitae.core.constants import _NEW_ATTRS_KEY, UNSET
from climakitae.new_core.data_access.data_access import DataCatalog
from climakitae.new_core.processors._clip_points import (
    _clip_data_to_point,
    _clip_data_to_points_as_mask,
    _clip_dict_to_point,
)
from climakitae.new_core.processors.abc_data_processor import (
    DataProcessor,
    register_processor,
)
from climakitae.new_core.processors.processor_utils import is_station_identifier
from climakitae.util.utils import (
    add_crs_to_downscaled_data,
)

# Module logger
logger = logging.getLogger(__name__)


@register_processor("clip", priority=2)
class Clip(DataProcessor):
    """
    Clip data based on spatial boundaries.

    This processor supports single and multiple boundary clipping operations.
    By default, multiple boundaries are combined using union operations.
    Use the ``separated`` option to keep boundaries as separate dimensions.
    For multi-variable point queries, all selected fields use one common
    geographic cell; missing measurements do not affect cell selection.

    Parameters
    ----------
    value : str | list | tuple | dict | gpd.GeoDataFrame
        The value(s) to clip the data by. Can be:
        - str: Single boundary key, file path, or coordinate specification
        - list: Multiple boundary keys of the same category OR list of (lat, lon) tuples
        - tuple: Coordinate bounds ((lat_min, lat_max), (lon_min, lon_max)) or single (lat, lon) point
        - dict: Configuration with ``boundaries`` or ``points`` key and optional flags
        - gpd.GeoDataFrame: Clip directly using a GeoDataFrame geometry

    Examples
    --------
    Single boundary:
    >>> clip = Clip("CA")  # Single state
    >>> clip = Clip("Los Angeles County")  # Single county

    Multiple boundaries (union, default):
    >>> clip = Clip(["CA", "OR", "WA"])  # Multiple states combined
    >>> clip = Clip(["Los Angeles County", "Orange County"])  # Multiple counties combined

    Multiple boundaries (separated):
    >>> clip = Clip({"boundaries": ["CA", "OR", "WA"], "separated": True})
    >>> # Returns data with a 'state' dimension containing each boundary

    Coordinate bounds:
    >>> clip = Clip(((32.0, 42.0), (-125.0, -114.0)))  # lat/lon bounds

    Single point (closest gridcell):
    >>> clip = Clip((37.7749, -122.4194))  # Single lat, lon point

    Multiple points as mask (default behavior):
    >>> clip = Clip([(37.7749, -122.4194), (34.0522, -118.2437)])
    >>> # Returns gridded data with NaN everywhere except selected points
    >>> # Points without data are filled with 3x3 neighborhood average

    Multiple points extracted to dimension:
    >>> clip = Clip({"points": [(37.7749, -122.4194), (34.0522, -118.2437)], "separated": True})
    >>> # Returns data with 'points' dimension containing each location's values

    GeoDataFrame:
    >>> import geopandas as gpd
    >>> gdf = gpd.read_file("/path/to/custom_boundary.shp")
    >>> clip = Clip(gdf)
    """

    def __init__(self, value, persist: bool = False):
        """
        Initialize the Clip processor.

        Parameters
        ----------
        value : str | list | tuple | dict | gpd.GeoDataFrame
            The value(s) to clip the data by. Can be:
            - str: Single boundary key, file path, station code/name, or coordinate specification
            - list: Multiple boundary keys, station codes/names, or (lat, lon) tuples for multiple points
            - tuple: Coordinate bounds ((lat_min, lat_max), (lon_min, lon_max)) or single (lat, lon) point
            - dict: Configuration dict with options:
              - ``boundaries`` (list): Boundary names for boundary clipping
              - ``points`` (list): List of (lat, lon) tuples for multi-point clipping
              - ``separated`` (bool): For boundaries, keep as separate dimensions.
                For points, extract along 'points' dimension instead of returning masked grid.
              - ``persist`` (bool): Compute data to memory after clipping (recommended for
                multi-point clipping with downstream computations like 1-in-X analysis)
            - gpd.GeoDataFrame: Clip directly using a GeoDataFrame geometry
        persist : bool, optional
            If True, compute the clipped data to memory after clipping. This collapses
            the Dask task graph, which is critical for efficient downstream operations
            like 1-in-X analysis. For multi-point clipping with many points, the task
            graph can become very large (millions of tasks), causing OOM errors during
            subsequent computations. Default is False for backward compatibility.
        """
        # Handle dict input: extract boundaries, separated flag, and persist option
        self.separated = False
        self.boundary_names: list[str] = []
        self.dimension_name: str | None = None
        self.persist = persist

        # Flag to extract individual points along a dimension (like old multi-point behavior)
        self.extract_points = False

        if isinstance(value, dict):
            # Check for persist in dict config
            if "persist" in value:
                self.persist = value.get("persist", False)

            if "boundaries" in value:
                self.separated = value.get("separated", False)
                self.boundary_names = list(value["boundaries"])
                # Store the boundaries list as the value for processing
                value = value["boundaries"]
            elif "points" in value:
                # Multi-point clipping with dict config
                # Check for separated flag - if True, extract points along a dimension
                self.extract_points = value.get("separated", False)
                value = value["points"]
            else:
                # No recognized key - raise error
                raise ValueError(
                    "Dict input to Clip must contain 'boundaries' or 'points' key. "
                    "Example: {'points': [(lat1, lon1), (lat2, lon2)], 'persist': True}"
                )

        self.value = value
        self.name = "clip"
        self.catalog: Union[DataCatalog, object] = UNSET
        self.needs_catalog = True

        # Station-related attributes
        self.is_station = False
        self.is_multi_station = False
        self.station_info = None  # Will store station metadata

        # Check if this is a list of lat/lon tuples
        self.is_multi_point = (
            isinstance(value, list)
            and len(value) > 0
            and all(
                isinstance(item, tuple)
                and len(item) == 2
                and all(isinstance(coord, (int, float)) for coord in item)
                for item in value
            )
        )

        if self.is_multi_point:
            self.point_list = [(float(lat), float(lon)) for lat, lon in value]
            self.multi_mode = False
            self.operation = None
        else:
            # Determine if this is a multi-boundary operation
            self.multi_mode = isinstance(value, list) and len(value) > 1
            # Only use union if not separated mode
            self.operation = (
                "union" if (self.multi_mode and not self.separated) else None
            )

        # Check if this is a single point operation and store coordinates
        self.is_single_point = (
            isinstance(value, tuple)
            and len(value) == 2
            and all(isinstance(coord, (int, float)) for coord in value)
        )
        if self.is_single_point:
            self.lat, self.lon = float(value[0]), float(value[1])
        # log initialization
        logger.debug(
            "Clip processor initialized value=%s multi_mode=%s is_multi_point=%s is_single_point=%s separated=%s",
            self.value,
            self.multi_mode,
            self.is_multi_point,
            getattr(self, "is_single_point", False),
            self.separated,
        )

    def execute(
        self,
        result: Union[
            xr.Dataset, xr.DataArray, Iterable[Union[xr.Dataset, xr.DataArray]]
        ],
        context: Dict[str, Any],
    ) -> Union[xr.Dataset, xr.DataArray, Iterable[Union[xr.Dataset, xr.DataArray]]]:
        """Apply the configured spatial selection.

        Parameters
        ----------
        result : xr.Dataset, xr.DataArray, or iterable
            Data to clip.
        context : dict
            Query context, including requested variables for multi-variable
            point selection.

        Returns
        -------
        xr.Dataset, xr.DataArray, or iterable
            Clipped data. Multi-variable point queries use a common selected
            cell across all requested fields and preserve missing measurements.
            For a dict, keys whose clip produced no data are dropped with a
            warning, so no value is None.

        Raises
        ------
        ValueError
            If clipping a dict produces no data for any key; for a single
            point, the nearest grid cell and its 3x3 neighborhood are all NaN
            (e.g. the point is over water or outside the dataset's domain). Also raised
            if ``value`` or ``result`` has an unsupported type, station
            clipping fails, no geometry can be created for a boundary clip,
            or clipping produces no result.
        """
        # Placeholder for data subsetting logic
        geom = UNSET
        match self.value:
            case str():
                # Check if this is a station identifier
                if is_station_identifier(self.value):
                    try:
                        self.lat, self.lon, self.station_info = (
                            self._get_station_coordinates(self.value)
                        )
                        self.is_station = True
                        self.is_single_point = True
                        geom = None  # Will be handled as single point
                    except (ValueError, RuntimeError) as e:
                        raise ValueError(f"Station clipping failed: {str(e)}")
                # check if string is path-like
                elif os.path.exists(self.value):
                    geom = gpd.read_file(self.value)
                else:
                    # try to find corresponding boundary key
                    geom = self._get_boundary_geometry(self.value)
            case list():
                # Check if this is a list of station identifiers
                if all(
                    isinstance(item, str) and is_station_identifier(item)
                    for item in self.value
                ):
                    try:
                        self.point_list, station_metadata_list = (
                            self._convert_stations_to_points(self.value)
                        )
                        self.is_multi_station = True
                        self.is_multi_point = True
                        self.station_info = station_metadata_list
                        geom = None  # Will be handled as multi-point
                    except (ValueError, RuntimeError) as e:
                        raise ValueError(f"Multi-station clipping failed: {str(e)}")
                # Handle multiple boundary keys (Phase 1) OR multiple lat/lon points
                elif self.is_multi_point:
                    geom = None  # Will be handled differently for multi-point
                elif self.separated:
                    # Separated mode: don't create union geometry, will clip each boundary separately
                    geom = None  # Will be handled in separated clipping
                else:
                    geom = self._get_multi_boundary_geometry(self.value)
            case tuple():
                # Check if this is a single (lat, lon) point or bounds ((lat_min, lat_max), (lon_min, lon_max))
                if len(self.value) == 2 and all(
                    isinstance(coord, (int, float)) for coord in self.value
                ):
                    # Single (lat, lon) point - use closest gridcell approach
                    geom = None  # Will be handled differently in clipping
                else:
                    # Coordinate bounds ((lat_min, lat_max), (lon_min, lon_max))
                    geom = gpd.GeoDataFrame(
                        geometry=[
                            box(
                                minx=self.value[1][0],
                                miny=self.value[0][0],
                                maxx=self.value[1][1],
                                maxy=self.value[0][1],
                            )
                        ],
                        crs=pyproj.CRS.from_epsg(4326),
                        # 4326 is WGS84 i.e. lat/lon
                    )
            case gpd.GeoDataFrame():
                geom = self.value
            case _:
                raise ValueError(
                    f"Invalid value type for clipping. Expected str, list, tuple, or GeoDataFrame but got {type(self.value)}."
                )

        if (
            geom is None
            and not self.is_single_point
            and not self.is_multi_point
            and not self.separated
        ):
            raise ValueError("Failed to create geometry for clipping operation.")

        ret = None
        logger.debug(
            "Clip.execute called with value=%s result_type=%s",
            self.value,
            type(result).__name__,
        )
        match result:
            case dict():
                # Clip each dataset in the dictionary
                if self.is_single_point:
                    ret = _clip_dict_to_point(result, self.lat, self.lon)
                elif self.is_multi_point:
                    ret = {
                        key: _clip_data_to_points_as_mask(
                            value, self.point_list, self.extract_points
                        )
                        for key, value in result.items()
                    }
                elif self.separated:
                    ret = {
                        key: self._clip_data_separated(value, self.value)
                        for key, value in result.items()
                    }
                else:
                    ret = {
                        key: self._clip_data_with_geom(value, geom)
                        for key, value in result.items()
                        if geom is not None
                    }
            case xr.Dataset() | xr.DataArray():
                # Clip the single dataset
                if self.is_single_point:
                    ret = _clip_data_to_point(result, self.lat, self.lon)
                elif self.is_multi_point:
                    ret = _clip_data_to_points_as_mask(
                        result, self.point_list, self.extract_points
                    )
                elif self.separated:
                    ret = self._clip_data_separated(result, self.value)
                elif geom is not None:
                    ret = self._clip_data_with_geom(result, geom)
            case list() | tuple():
                # return as passed type
                if self.is_single_point:
                    clipped_data = [
                        _clip_data_to_point(data, self.lat, self.lon) for data in result
                    ]
                    # Filter out None results
                    valid_data = [data for data in clipped_data if data is not None]
                    ret = type(result)(valid_data) if valid_data else None
                elif self.is_multi_point:
                    clipped_data = [
                        _clip_data_to_points_as_mask(
                            data, self.point_list, self.extract_points
                        )
                        for data in result
                    ]
                    # Filter out None results
                    valid_data = [data for data in clipped_data if data is not None]
                    ret = type(result)(valid_data) if valid_data else None
                elif self.separated:
                    ret = type(result)(
                        [self._clip_data_separated(data, self.value) for data in result]
                    )
                elif geom is not None:
                    ret = type(result)(
                        [self._clip_data_with_geom(data, geom) for data in result]
                    )

            case _:
                raise ValueError(
                    f"Invalid result type for clipping. Expected dict, xr.Dataset, xr.DataArray, or Iterable but got {type(result)}."
                )

        if isinstance(ret, dict):
            ret = self._drop_empty_results(ret)

        if ret is None:
            raise ValueError("Clipping operation failed to produce valid results.")

        # Persist to memory if requested - this collapses the Dask task graph
        # Critical for multi-point clipping where task graph can be very large
        if self.persist:
            logger.info(
                "Persisting clipped data to memory to collapse Dask task graph..."
            )
            if isinstance(ret, dict):
                ret = {
                    k: v.compute() if hasattr(v, "compute") else v
                    for k, v in ret.items()
                }
            elif hasattr(ret, "compute"):
                ret = ret.compute()
            logger.info("Clipped data persisted to memory successfully")

        self.update_context(context)
        return ret

    def update_context(self, context: Dict[str, Any]) -> None:
        """
        Update the context with information about the clipping operation, to be stored
        in the "new_attrs" attribute.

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

        # Add clipping information to the context
        if self.is_station and self.station_info:
            station_desc = f"{self.station_info['station_id']} - {self.station_info['station_name']}, {self.station_info['city']}, {self.station_info['state']}"
            context[_NEW_ATTRS_KEY][
                self.name
            ] = f"""Process '{self.name}' applied to the data. Station clipping was done using closest gridcell to station: {station_desc} at coordinates: ({self.lat:.4f}, {self.lon:.4f})."""
        elif self.is_multi_station and self.station_info:
            station_list = [
                f"{s['station_id']} - {s['station_name']}" for s in self.station_info
            ]
            context[_NEW_ATTRS_KEY][
                self.name
            ] = f"""Process '{self.name}' applied to the data. Multi-station clipping was done using closest gridcells to {len(self.station_info)} stations: {station_list}."""
        elif self.is_single_point:
            context[_NEW_ATTRS_KEY][
                self.name
            ] = f"""Process '{self.name}' applied to the data. Single point clipping was done using closest gridcell to coordinates: ({self.lat}, {self.lon})."""
        elif self.is_multi_point:
            if self.extract_points:
                context[_NEW_ATTRS_KEY][
                    self.name
                ] = f"""Process '{self.name}' applied to the data. Multi-point mask clipping was done: {len(self.point_list)} coordinate pairs were indexed to the grid, single-variable NaNs may use the 3x3 neighborhood fallback while multi-variable queries preserve NaNs, then extracted along 'points' dimension: {self.point_list}."""
            else:
                context[_NEW_ATTRS_KEY][
                    self.name
                ] = f"""Process '{self.name}' applied to the data. Multi-point mask clipping was done: {len(self.point_list)} coordinate pairs were indexed to the grid, single-variable NaNs may use the 3x3 neighborhood fallback while multi-variable queries preserve NaNs, non-selected grid cells were set to NaN. Coordinates: {self.point_list}."""
        elif self.separated:
            # Separated mode: boundaries are clipped individually along a dimension
            dim_name = self.dimension_name or "region"
            context[_NEW_ATTRS_KEY][
                self.name
            ] = f"""Process '{self.name}' applied to the data. Separated boundary clipping was done using {len(self.boundary_names)} boundaries along '{dim_name}' dimension: {self.boundary_names}."""
        elif self.multi_mode:
            context[_NEW_ATTRS_KEY][
                self.name
            ] = f"""Process '{self.name}' applied to the data. Multi-boundary clipping was done using {len(self.value)} boundaries with {self.operation} operation: {self.value}."""
        else:
            context[_NEW_ATTRS_KEY][
                self.name
            ] = f"""Process '{self.name}' applied to the data. Clipping was done using the following value: {self.value}."""

    def set_data_accessor(self, catalog: DataCatalog) -> None:
        """Set the data catalog for accessing boundary data."""
        self.catalog = catalog

    def _get_station_coordinates(
        self, station_identifier: str
    ) -> tuple[float, float, dict]:
        """
        Get lat/lon coordinates for a station identifier.

        This is a wrapper around the shared utility function in processor_utils.

        Parameters
        ----------
        station_identifier : str
            Station code (e.g., "KSAC") or full station name

        Returns
        -------
        tuple[float, float, dict]
            Latitude, longitude, and station metadata dictionary

        Raises
        ------
        ValueError
            If station is not found or catalog is not available
        """
        from climakitae.new_core.processors.processor_utils import (
            get_station_coordinates,
        )

        return get_station_coordinates(station_identifier, self.catalog)

    def _convert_stations_to_points(
        self, station_identifiers: list[str]
    ) -> tuple[list[tuple[float, float]], list[dict]]:
        """
        Convert a list of station identifiers to lat/lon coordinates.

        This is a wrapper around the shared utility function in processor_utils.

        Parameters
        ----------
        station_identifiers : list[str]
            List of station codes or names

        Returns
        -------
        tuple[list[tuple[float, float]], list[dict]]
            List of (lat, lon) tuples and list of metadata dictionaries
        """
        from climakitae.new_core.processors.processor_utils import (
            convert_stations_to_points,
        )

        return convert_stations_to_points(station_identifiers, self.catalog)

    @staticmethod
    def _clip_data_with_geom(data: xr.DataArray | xr.Dataset, gdf: gpd.GeoDataFrame):
        """
        Clip the data using a bounding box.

        Parameters
        ----------
        data : xr.Dataset | Iterable[xr.Dataset]
            The data to be clipped.
        gdf : gpd.GeoDataFrame
            The GeoDataFrame containing the geometry

        Returns
        -------
        xr.Dataset | Iterable[xr.Dataset]
            The clipped data.
        """
        # Ensure data has CRS set
        data = add_crs_to_downscaled_data(data)

        # Ensure GeoDataFrame has CRS set (boundaries are always in EPSG:4326)
        if gdf.crs is None:
            logger.warning(
                "GeoDataFrame does not have a CRS set. Assuming EPSG:4326 (WGS84)."
            )
            gdf.set_crs("epsg:4326", inplace=True)

        # If GeoDataFrame CRS differs from data CRS, reproject it to match data
        elif gdf.crs != data.rio.crs:
            gdf = gdf.to_crs(data.rio.crs)

        return data.rio.clip(
            gdf.geometry.apply(mapping),
            gdf.crs,
            drop=True,
            all_touched=True,
        )

    def _drop_empty_results(
        self, ret: Dict[str, xr.Dataset | xr.DataArray | None]
    ) -> Dict[str, xr.Dataset | xr.DataArray]:
        """Remove keys whose clip produced no data.

        Later steps such as ``concat`` expect every value to be a Dataset or
        DataArray, so a dict result never contains None. Log the dropped keys,
        and raise if no key has data.

        Raises
        ------
        ValueError
            If no key has data.
        """
        dropped = [key for key, value in ret.items() if value is None]
        if not dropped:
            return ret

        kept = {key: value for key, value in ret.items() if value is not None}
        if not kept:
            if self.is_single_point:
                raise ValueError(
                    f"No data found at or near point ({self.lat}, {self.lon}): "
                    "the nearest grid cell and its 3x3 neighborhood have no "
                    "valid values. The point may be over water or outside the "
                    "dataset's domain."
                )
            raise ValueError("Clipping produced no data for any dataset.")

        logger.warning(
            "Clipping produced no data for %d of %d datasets; dropping them: %s",
            len(dropped),
            len(ret),
            ", ".join(str(key) for key in dropped),
        )
        return kept

    def _clip_data_separated(
        self,
        data: xr.Dataset | xr.DataArray,
        boundary_keys: list[str],
    ) -> xr.Dataset | xr.DataArray:
        """
        Clip data to multiple boundaries, keeping each boundary as a separate dimension.

        Instead of merging all boundaries into one geometry (union), this method
        clips the data to each boundary individually and concatenates the results
        along a new dimension with a name inferred from the boundary category.

        Parameters
        ----------
        data : xr.Dataset | xr.DataArray
            The data to clip
        boundary_keys : list[str]
            List of boundary keys to clip to (e.g., ["CA", "OR", "WA"])

        Returns
        -------
        xr.Dataset | xr.DataArray
            Data with a new dimension for each boundary, containing the clipped data

        Raises
        ------
        ValueError
            If no valid clipped data is produced for any boundary
        """
        logger.info(
            "Clipping data to %d boundaries with separated mode", len(boundary_keys)
        )

        # Infer the dimension name from the first boundary
        if not self.dimension_name:
            self.dimension_name = self._infer_dimension_name(boundary_keys[0])
        dim_name = self.dimension_name

        logger.debug("Using dimension name: %s", dim_name)

        clipped_results = []
        valid_boundary_names = []

        for boundary_key in boundary_keys:
            try:
                # Get geometry for this boundary
                geom = self._get_boundary_geometry(boundary_key)

                # Clip the data
                clipped = self._clip_data_with_geom(data, geom)

                if clipped is not None:
                    clipped_results.append(clipped)
                    valid_boundary_names.append(boundary_key)
                    logger.debug(
                        "Successfully clipped data for boundary: %s", boundary_key
                    )
                else:
                    logger.warning(
                        "No valid data after clipping for boundary: %s", boundary_key
                    )

            except Exception as e:
                logger.error("Error clipping boundary '%s': %s", boundary_key, e)
                # Continue with other boundaries
                continue

        if not clipped_results:
            raise ValueError(
                f"No valid clipped data produced for any of the boundaries: {boundary_keys}"
            )

        # Concatenate all results along the new dimension
        try:
            concatenated = xr.concat(clipped_results, dim=dim_name)

            # Add the boundary names as coordinates
            concatenated = concatenated.assign_coords({dim_name: valid_boundary_names})

            logger.info(
                "Successfully created separated clip with %d boundaries along '%s' dimension",
                len(valid_boundary_names),
                dim_name,
            )

            # Store boundary names for context update
            self.boundary_names = valid_boundary_names

            return concatenated

        except Exception as e:
            raise ValueError(
                f"Failed to concatenate separated clip results: {e}"
            ) from e

    def _get_boundary_geometry(self, boundary_key: str) -> gpd.GeoDataFrame:
        """
        Get geometry data for a boundary key from the boundaries catalog.

        Parameters
        ----------
        boundary_key : str
            The boundary key to look up (e.g., "CA", "Los Angeles County", "PG&E")

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame containing the geometry for the specified boundary

        Raises
        ------
        ValueError
            If the boundary key is not found in any boundary category
        RuntimeError
            If the catalog is not set or boundaries are not available
        """
        if self.catalog is UNSET or not isinstance(self.catalog, DataCatalog):
            raise RuntimeError(
                "DataCatalog is not set. Cannot access boundary data for clipping."
            )

        # Get all available boundary categories and their lookup dictionaries
        try:
            boundary_dict = self.catalog.boundaries.boundary_dict()  # type: ignore
        except Exception as e:
            raise RuntimeError(f"Failed to access boundary data: {e}") from e

        # Search for the boundary key in all categories
        found_category = None
        found_index = None

        for category, lookups in boundary_dict.items():
            # Skip special categories that don't have actual boundary data
            if category in ["none", "lat/lon"]:
                continue

            # Check if the boundary key exists in this category's lookup
            if boundary_key in lookups:
                found_category = category
                found_index = lookups[boundary_key]
                break

        if found_category is None or found_index is None:
            # Provide helpful error message with available options
            available_keys = []
            for category, lookups in boundary_dict.items():
                if category not in ["none", "lat/lon"]:
                    available_keys.append(f"{category}: {list(lookups.keys())}")

            raise ValueError(
                f"Boundary key '{boundary_key}' not found in any boundary category. "
                f"Available boundary keys:\n" + "\n".join(available_keys)
            )

        # Get the appropriate DataFrame and extract the geometry
        return self._extract_geometry_from_category(found_category, found_index)

    def _extract_geometry_from_category(
        self, category: str, index: int
    ) -> gpd.GeoDataFrame:
        """
        Extract geometry from a specific boundary category at the given index.

        Parameters
        ----------
        category : str
            The boundary category name
        index : int
            The index of the boundary in the category's DataFrame

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame containing the geometry for the specified boundary
        """
        boundaries = self.catalog.boundaries  # type: ignore

        # Map category names to the appropriate DataFrame properties
        category_map = {
            "states": boundaries._states,
            "CA counties": boundaries._ca_counties,
            "CA cities": boundaries._ca_cities,
            "CA watersheds": boundaries._ca_watersheds,
            "CA Electric Load Serving Entities (IOU & POU)": boundaries._ca_utilities,
            "CA Electricity Demand Forecast Zones": boundaries._ca_forecast_zones,
            "CA Electric Balancing Authority Areas": boundaries._ca_electric_balancing_areas,
            "CA Census Tracts": boundaries._ca_census_tracts,
            "Tribal Areas": boundaries._tribal_areas,
        }

        if category not in category_map:
            raise ValueError(f"Unknown boundary category: {category}")

        # Get the DataFrame for this category
        df = category_map[category]

        # Extract the specific row as a GeoDataFrame
        if index not in df.index:
            raise ValueError(f"Index {index} not found in {category} data")

        geometry_row = df.loc[[index]]

        # Ensure it's a GeoDataFrame with proper CRS
        if not isinstance(geometry_row, gpd.GeoDataFrame):
            geometry_row = gpd.GeoDataFrame(geometry_row)

        # Set CRS if not already set (most boundary data should be in WGS84)
        if geometry_row.crs is None:
            geometry_row.set_crs(epsg=4326, inplace=True)

        return geometry_row

    def _infer_dimension_name(self, boundary_key: str) -> str:
        """
        Infer an appropriate dimension name based on the boundary category.

        This method determines the dimension name for separated clipping based
        on the category of the boundary key (e.g., "state" for US states,
        "county" for CA counties).

        Parameters
        ----------
        boundary_key : str
            A boundary key to determine the category from

        Returns
        -------
        str
            The inferred dimension name (e.g., "state", "county", "watershed")
        """
        # Map category names to dimension names
        category_to_dimension = {
            "states": "state",
            "CA counties": "county",
            "CA cities": "city",
            "CA watersheds": "watershed",
            "CA Electric Load Serving Entities (IOU & POU)": "utility",
            "CA Electricity Demand Forecast Zones": "forecast_zone",
            "CA Electric Balancing Authority Areas": "balancing_area",
            "CA Census Tracts": "census_tract",
            "Tribal Areas": "tribal_area",
        }

        # Get the category for this boundary key
        validation = self.validate_boundary_key(boundary_key)
        if validation.get("valid") and "category" in validation:
            category = validation["category"]
            return category_to_dimension.get(category, "region")

        # Default fallback
        return "region"

    def _get_boundary_category(self, boundary_key: str) -> str | None:
        """
        Get the category for a boundary key.

        Parameters
        ----------
        boundary_key : str
            The boundary key to look up

        Returns
        -------
        str | None
            The category name, or None if not found
        """
        validation = self.validate_boundary_key(boundary_key)
        if validation.get("valid"):
            return validation.get("category")
        return None

    def validate_boundary_key(self, boundary_key: str) -> Dict[str, Any]:
        """
        Validate if a boundary key exists and return information about it.

        Parameters
        ----------
        boundary_key : str
            The boundary key to validate

        Returns
        -------
        Dict[str, Any]
            Dictionary containing validation results:
            - 'valid': bool, whether the key is valid
            - 'category': str, the category if found
            - 'suggestions': list, similar keys if not found
        """
        if self.catalog is UNSET:
            return {
                "valid": False,
                "error": "DataCatalog is not set",
                "suggestions": [],
            }

        try:
            boundary_dict = self.catalog.boundaries.boundary_dict()  # type: ignore
        except Exception as e:
            return {
                "valid": False,
                "error": f"Failed to access boundary data: {e}",
                "suggestions": [],
            }

        # Check if key exists in any category
        for category, lookups in boundary_dict.items():
            if category not in ["none", "lat/lon"] and boundary_key in lookups:
                return {"valid": True, "category": category, "suggestions": []}

        # If not found, provide suggestions based on partial matches
        suggestions = []
        for category, lookups in boundary_dict.items():
            if category not in ["none", "lat/lon"]:
                for key, value in lookups.items():
                    # Check if search term matches key or value (case-insensitive)
                    key_match = (
                        boundary_key.lower() in key.lower()
                        or key.lower() in boundary_key.lower()
                    )
                    value_match = False
                    if isinstance(value, str):
                        value_match = (
                            boundary_key.lower() in value.lower()
                            or value.lower() in boundary_key.lower()
                        )

                    if key_match or value_match:
                        # Include both key and value in suggestion for clarity
                        if isinstance(value, str) and value != key:
                            suggestions.append(f"{category}: {key} ({value})")
                        else:
                            suggestions.append(f"{category}: {key}")

        return {
            "valid": False,
            "error": f"Boundary key '{boundary_key}' not found",
            "suggestions": suggestions[:10],  # Limit to top 10 suggestions
        }

    def _get_multi_boundary_geometry(self, boundary_keys: list) -> gpd.GeoDataFrame:
        """
        Get combined geometry for multiple boundary keys.

        This method handles multiple boundaries of the same category by:
        1. Validating each boundary key exists
        2. Retrieving individual geometries
        3. Combining them using union operation (default)

        Parameters
        ----------
        boundary_keys : list
            List of boundary keys to combine (e.g., ["CA", "OR", "WA"])

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame containing the combined geometry

        Raises
        ------
        ValueError
            If any boundary key is invalid
        RuntimeError
            If catalog is not available
        """
        if not boundary_keys:
            raise ValueError("Empty list provided for multi-boundary clipping")

        if len(boundary_keys) == 1:
            # If only one boundary, use single boundary method
            return self._get_boundary_geometry(boundary_keys[0])

        # Validate all boundary keys first
        invalid_keys = []
        valid_geometries = []

        for key in boundary_keys:
            validation = self.validate_boundary_key(key)
            if not validation["valid"]:
                invalid_keys.append(key)
            else:
                # Get the geometry for this valid key
                try:
                    geom = self._get_boundary_geometry(key)
                    valid_geometries.append(geom)
                except Exception:
                    invalid_keys.append(key)

        # Report any invalid keys
        if invalid_keys:
            suggestions = []
            for key in invalid_keys:
                validation = self.validate_boundary_key(key)
                suggestions.extend(validation.get("suggestions", []))

            error_msg = f"Invalid boundary keys: {invalid_keys}"
            if suggestions:
                error_msg += f"\nSuggestions: {suggestions[:5]}"  # Limit suggestions
            error_msg += "\nTo see all available boundaries, use: clip_processor.print_available_boundaries()"
            raise ValueError(error_msg)

        if not valid_geometries:
            raise ValueError("No valid geometries found for the provided boundary keys")

        # Combine all geometries using union operation
        return self._combine_geometries(valid_geometries, operation="union")

    def _combine_geometries(
        self, geometries: list, operation: str = "union"
    ) -> gpd.GeoDataFrame:
        """
        Combine multiple geometries using the specified operation.

        Parameters
        ----------
        geometries : list
            List of GeoDataFrames to combine
        operation : str, default "union"
            Operation to use for combining geometries ("union" supported in Phase 1)

        Returns
        -------
        gpd.GeoDataFrame
            Combined geometry as a GeoDataFrame

        Raises
        ------
        ValueError
            If operation is not supported or geometries list is empty
        """
        if not geometries:
            raise ValueError("No geometries provided for combination")

        if len(geometries) == 1:
            return geometries[0]

        if operation != "union":
            raise ValueError(
                f"Operation '{operation}' not supported in Phase 1. Only 'union' is supported."
            )

        # Ensure consistent CRS - use the CRS from the first geometry
        # Convert all geometries to reference CRS BEFORE concatenation
        reference_crs = geometries[0].crs
        if reference_crs is not None:
            normalized_geometries = []
            for geom in geometries:
                if geom.crs != reference_crs:
                    normalized_geometries.append(geom.to_crs(reference_crs))
                else:
                    normalized_geometries.append(geom)
        else:
            normalized_geometries = geometries

        # Concatenate all geometries
        try:
            combined_df = gpd.GeoDataFrame(
                pd.concat(normalized_geometries, ignore_index=True)
            )
        except Exception as e:
            raise ValueError(f"Failed to concatenate geometries: {e}")

        # Perform union operation
        try:
            if len(combined_df) > 1:
                # Use unary_union to combine all geometries
                union_geom = combined_df.unary_union
                result = gpd.GeoDataFrame(geometry=[union_geom], crs=combined_df.crs)
            else:
                result = combined_df
        except Exception as e:
            raise ValueError(f"Failed to perform union operation on geometries: {e}")

        return result
