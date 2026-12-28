"""Point selection helpers for the ``clip`` processor.

These functions pick the grid cell or cells nearest to requested
(lat, lon) points. They do not depend on ``Clip`` state.
"""

import functools
import logging
import operator
from typing import Any, Dict

import numpy as np
import pyproj
import xarray as xr

from climakitae.util.utils import (
    _average_gridcells_preserve_coords,
    _check_has_valid_data,
    _get_spatial_dims,
    _reduce_to_single_point,
    _transform_coords_to_data_crs,
    get_closest_gridcell,
)

# geodesic distance not used in immediate-neighborhood search


# Module logger
logger = logging.getLogger(__name__)


def _is_multivariable_dataset(dataset: xr.Dataset | xr.DataArray) -> bool:
    """Return whether a Dataset contains multiple measurement variables."""
    if not isinstance(dataset, xr.Dataset):
        return False
    measurement_vars = set(dataset.data_vars) - {"landmask"}
    return len(measurement_vars) > 1


def _get_common_grid_index(
    dataset: xr.Dataset, lat: float, lon: float
) -> tuple[str, int, str, int] | None:
    """Find the nearest coordinate cell, constrained by an explicit land mask."""
    if "y" in dataset.dims and "x" in dataset.dims:
        dim1, dim2 = "y", "x"
        target1, target2 = lat, lon
        data_crs = dataset.rio.crs
        if data_crs is not None:
            try:
                transformer = pyproj.Transformer.from_crs(
                    "epsg:4326", data_crs, always_xy=True
                )
                target2, target1 = transformer.transform(lon, lat)
            except (pyproj.exceptions.CRSError, ValueError):
                logger.warning(
                    "Could not transform point coordinates to the grid CRS; "
                    "using input coordinates."
                )
    elif "lat" in dataset.dims and "lon" in dataset.dims:
        dim1, dim2 = "lat", "lon"
        target1, target2 = lat, lon
    else:
        logger.warning(
            "Cannot select a common grid cell without x/y or lat/lon dimensions."
        )
        return None

    coord1 = np.asarray(dataset[dim1].values)
    coord2 = np.asarray(dataset[dim2].values)
    if coord1.ndim != 1 or coord2.ndim != 1:
        logger.warning("Common-cell selection requires 1D spatial axes.")
        return None

    nearest1 = int(np.abs(coord1 - target1).argmin())
    nearest2 = int(np.abs(coord2 - target2).argmin())

    if "landmask" not in dataset.coords and "landmask" not in dataset.data_vars:
        return dim1, nearest1, dim2, nearest2

    landmask = dataset["landmask"]
    for dim in tuple(landmask.dims):
        if dim not in (dim1, dim2):
            landmask = landmask.isel({dim: 0})

    if dim1 not in landmask.dims or dim2 not in landmask.dims:
        logger.warning(
            "Ignoring landmask because it does not share the dataset's "
            "spatial dimensions."
        )
        return dim1, nearest1, dim2, nearest2

    mask_values = np.asarray(landmask.transpose(dim1, dim2).values)
    valid_cells = np.argwhere(np.isfinite(mask_values) & (mask_values == 1))
    if valid_cells.size == 0:
        logger.warning("No valid cells found in the explicit landmask.")
        return None

    distances = (coord1[valid_cells[:, 0]] - target1) ** 2 + (
        coord2[valid_cells[:, 1]] - target2
    ) ** 2
    selected = valid_cells[int(distances.argmin())]
    return dim1, int(selected[0]), dim2, int(selected[1])


def _find_point_cells(
    dataset: xr.Dataset | xr.DataArray, lat: float, lon: float
) -> tuple[str, str, list[tuple[int, int]]] | None:
    """Find the grid cells that a single-variable point clip selects.

    Use the nearest cell if any sample has data. Otherwise, use the valid
    cells in the 3x3 neighborhood. Return indices so other datasets on
    the same grid can use the same selection.

    Validity is checked in at most two Dask computes: one time step of the
    nearest cell, then, only if that is NaN, every sample of the whole
    3x3 window in a single compute. Cells in the window usually share
    storage chunks, so one read of the window costs about the same as
    one read of a single cell.

    Returns
    -------
    tuple of (str, str, list of tuple of int) or None
        The spatial dimension names and the selected cell indices. The
        list is empty if the search ran and no cell has valid data. None
        means the nearest cell could not be found at all.
    """
    try:
        dim1, dim2 = _get_spatial_dims(dataset)
        target1, target2 = _transform_coords_to_data_crs(dataset, lat, lon, dim1, dim2)
        idx1 = dataset[dim1].to_index().get_indexer([target1], method="nearest")[0]
        idx2 = dataset[dim2].to_index().get_indexer([target2], method="nearest")[0]
    except Exception:  # pylint: disable=broad-except
        logger.debug("Could not find the nearest point cell", exc_info=True)
        return None
    if idx1 == -1 or idx2 == -1:
        return None

    # Fast path: one sample of the nearest cell. For a point with data
    # this is the only read.
    center = dataset.isel({dim1: idx1, dim2: idx2})
    if _check_has_valid_data(_reduce_to_single_point(center, dim1, dim2)):
        return dim1, dim2, [(int(idx1), int(idx2))]

    logger.info("Closest gridcell contains NaN values, searching nearby indices...")
    # Read the whole 3x3 window (smaller at the grid edges) once.
    i0, j0 = max(int(idx1) - 1, 0), max(int(idx2) - 1, 0)
    window = dataset.isel(
        {dim1: slice(i0, int(idx1) + 2), dim2: slice(j0, int(idx2) + 2)}
    )
    has_data = _window_has_data(window, dim1, dim2)

    # The nearest cell may have data even though the sampled step is NaN.
    # If so, keep the nearest cell alone.
    if has_data[int(idx1) - i0, int(idx2) - j0]:
        return dim1, dim2, [(int(idx1), int(idx2))]

    cells = [(i0 + int(a), j0 + int(b)) for a, b in np.argwhere(has_data)]
    if not cells:
        logger.warning("No valid gridcells found in immediate 3x3 neighborhood")
    return dim1, dim2, cells


def _window_has_data(
    window: xr.Dataset | xr.DataArray, dim1: str, dim2: str
) -> np.ndarray:
    """Return a (dim1, dim2) boolean array: True where a cell has any data.

    A cell has data if any variable has a non-null value at any index of
    the non-spatial dimensions. All variables are reduced lazily and
    computed together, so the window is read from storage once.
    """
    arrays = (
        [window[var] for var in window.data_vars]
        if isinstance(window, xr.Dataset)
        else [window]
    )
    per_var = [
        arr.notnull().any(dim=[d for d in arr.dims if d not in (dim1, dim2)])
        for arr in arrays
    ]
    # Start from an all-False (dim1, dim2) grid, so variables without
    # spatial dimensions broadcast over every cell.
    no_data = xr.zeros_like(window[dim1] * window[dim2], dtype=bool)
    combined = functools.reduce(operator.or_, per_var, no_data)
    return np.asarray(combined.transpose(dim1, dim2).values, dtype=bool)


def _select_point_cells(
    dataset: xr.Dataset | xr.DataArray,
    dim1: str,
    dim2: str,
    cells: list[tuple[int, int]],
) -> xr.Dataset | xr.DataArray | None:
    """Select one cell, or average several cells, from a dataset.

    Return None if ``cells`` is empty (no cell near the point has data).
    """
    if not cells:
        return None
    if len(cells) == 1:
        i, j = cells[0]
        return dataset.isel({dim1: i, dim2: j})
    averaged, _ = _average_gridcells_preserve_coords(
        [dataset.isel({dim1: i, dim2: j}) for i, j in cells], dim1, dim2
    )
    return averaged


def _same_spatial_grid(
    first: xr.Dataset | xr.DataArray,
    second: xr.Dataset | xr.DataArray,
    dims: tuple[str, str],
) -> bool:
    """Return whether two datasets have identical spatial coordinates."""
    return all(
        dim in second.dims
        and np.array_equal(
            np.asarray(first[dim].values), np.asarray(second[dim].values)
        )
        for dim in dims
    )


def _clip_dict_to_point(
    result: Dict[str, xr.Dataset | xr.DataArray], lat: float, lon: float
) -> Dict[str, xr.Dataset | xr.DataArray | None]:
    """Clip each dataset to one point with one selection per grid.

    ``clip`` runs before ``concat``, so each simulation is a separate key.
    For single-variable data, find the point cells once for each spatial
    grid and use them for all keys on that grid. This keeps one location
    for all simulations, as when the selection ran after concatenation.
    Multi-variable datasets use the nearest common cell, which is already
    the same for all keys on a grid.
    """
    clipped: Dict[str, xr.Dataset | xr.DataArray | None] = {}
    # Each entry is (reference dataset, dims, cells).
    selections: list[tuple[Any, tuple[str, str], list[tuple[int, int]]]] = []
    for key, value in result.items():
        if _is_multivariable_dataset(value) or not isinstance(
            value, (xr.Dataset, xr.DataArray)
        ):
            clipped[key] = _clip_data_to_point(value, lat, lon)
            continue

        selection = next(
            (
                (dims, cells)
                for reference, dims, cells in selections
                if _same_spatial_grid(reference, value, dims)
            ),
            None,
        )
        if selection is None:
            found = _find_point_cells(value, lat, lon)
            if found is None:
                # The nearest cell could not be found (e.g. unexpected
                # dims or CRS); try the original single-point method.
                clipped[key] = _clip_data_to_point(value, lat, lon)
                continue
            dim1, dim2, cells = found
            selection = ((dim1, dim2), cells)
            # Cache the selection even when ``cells`` is empty, so other
            # simulations on this grid do not repeat a search that found
            # no data. This can be done because all simulations share the
            # same spatial masks; if simulations have different landmasks,
            # this logic would fail.
            selections.append((value, (dim1, dim2), cells))

        (dim1, dim2), cells = selection
        clipped[key] = _select_point_cells(value, dim1, dim2, cells)
    return clipped


def _clip_data_to_point(dataset: xr.DataArray | xr.Dataset, lat: float, lon: float):
    """
    Clip data to a single point.

    Multi-variable Datasets use the nearest coordinate cell, constrained by an
    explicit landmask when available. They do not inspect measurements to move
    away from NaNs. For single-variable inputs, the nearest cell is valid if
    any sample has data. If every sample is NaN, this method returns the mean
    of valid cells in the immediate 3x3 neighborhood, if any exist.

    Parameters
    ----------
    dataset : xr.Dataset or xr.DataArray
        The dataset to clip
    lat : float
        Target latitude
    lon : float
        Target longitude

    Returns
    -------
    xr.Dataset or xr.DataArray or None
        Clipped dataset containing only the closest valid gridcell,
        or None if no valid gridcell found within search radius
    """

    if isinstance(dataset, xr.Dataset) and _is_multivariable_dataset(dataset):
        selection = _get_common_grid_index(dataset, lat, lon)
        if selection is None:
            return None
        dim1, idx1, dim2, idx2 = selection
        return dataset.isel({dim1: idx1, dim2: idx2})

    # First try the original method
    closest_gridcell = get_closest_gridcell(dataset, lat, lon, print_coords=False)

    if closest_gridcell is not None:
        # The gridcell has no data (e.g. a water cell) only if every sample
        # is NaN. One sample is not sufficient: an all-NaN slice (e.g. a
        # warming level that a simulation does not reach) can be first.
        first_var = next(iter(closest_gridcell.data_vars))
        test_data = closest_gridcell[first_var]

        spatial_dims = [d for d in test_data.dims if d in ["x", "y", "lat", "lon"]]

        if not test_data.isnull().all():
            # Log coordinates safely — not all selections will retain spatial dims
            try:
                if len(spatial_dims) >= 2:
                    coord0 = float(
                        closest_gridcell[spatial_dims[0]].values
                        if hasattr(closest_gridcell[spatial_dims[0]], "values")
                        else closest_gridcell[spatial_dims[0]]
                    )
                    coord1 = float(
                        closest_gridcell[spatial_dims[1]].values
                        if hasattr(closest_gridcell[spatial_dims[1]], "values")
                        else closest_gridcell[spatial_dims[1]]
                    )
                    logger.info(
                        "Found valid data at closest gridcell: %s=%0.4f, %s=%0.4f",
                        spatial_dims[0],
                        coord0,
                        spatial_dims[1],
                        coord1,
                    )
                elif (
                    "lat" in closest_gridcell.coords
                    and "lon" in closest_gridcell.coords
                ):
                    lat_val = float(closest_gridcell.coords["lat"].to_numpy().item())
                    lon_val = float(closest_gridcell.coords["lon"].to_numpy().item())
                    logger.info(
                        "Found valid data at closest gridcell: lat=%0.4f, lon=%0.4f",
                        lat_val,
                        lon_val,
                    )
                else:
                    logger.info(
                        "Found valid data at closest gridcell (coords unavailable)"
                    )
            except Exception:
                logger.info("Found valid data at closest gridcell")
            return closest_gridcell

    # If no valid data found at closest point, search neighboring grid cells
    # using index-based nearest-dimension ids (faster and more robust than
    # repeated lat/lon slicing). This approach finds the closest grid index
    # (using x/y or lat/lon coordinates) and expands in cell-space until a
    # valid (non-NaN) cell is found within a reasonable radius.
    logger.info("Closest gridcell contains NaN values, searching nearby indices...")

    # Determine spatial dimension names
    if "x" in dataset.dims and "y" in dataset.dims:
        dim1_name, dim2_name = "x", "y"

    elif "lat" in dataset.dims and "lon" in dataset.dims:
        dim1_name, dim2_name = "lat", "lon"
    else:
        # Unknown grid layout;
        logger.warning("Unknown spatial dims, cannot search for nearest gridcell")
        return None

    # Find nearest index along each spatial dim
    try:
        coord1_vals = dataset[dim1_name].to_index()
        coord2_vals = dataset[dim2_name].to_index()
        if dim1_name in ["lat", "y"]:
            coord1_target = lat
            coord2_target = lon
        else:
            # For x/y dims transform lat/lon -> x/y coordinates
            # dim1_name is "x", dim2_name is "y" here, so keep transform
            # output (x, y) in that same order.
            try:
                fwd_transformer = pyproj.Transformer.from_crs(
                    "epsg:4326", dataset.rio.crs, always_xy=True
                )
                coord1_target, coord2_target = fwd_transformer.transform(lon, lat)
            except Exception:
                # Fall back to lat/lon if transform fails
                coord1_target = lat
                coord2_target = lon

        idx1 = coord1_vals.get_indexer([coord1_target], method="nearest")[0]
        idx2 = coord2_vals.get_indexer([coord2_target], method="nearest")[0]
    except Exception as e:
        logger.error("Failed to determine nearest grid indices: %s", e, exc_info=True)
        return None

    # Only search the immediate 3x3 neighborhood around the nearest index
    max_i = dataset.sizes[dim1_name]
    max_j = dataset.sizes[dim2_name]

    center_i = int(idx1)
    center_j = int(idx2)
    logger.debug(
        "Searching immediate 3x3 neighborhood around indices (%d, %d)",
        center_i,
        center_j,
    )

    neighbor_cells = []

    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ni = center_i + di
            nj = center_j + dj
            # Skip out-of-bounds indices
            if ni < 0 or nj < 0 or ni >= max_i or nj >= max_j:
                continue
            try:
                cell = dataset.isel({dim1_name: ni, dim2_name: nj})

                # Determine a DataArray to test for NaNs
                if isinstance(cell, xr.Dataset):
                    sample_var = next(iter(cell.data_vars))
                    sample_da = cell[sample_var]
                else:
                    sample_da = cell

                if sample_da.isnull().all():
                    logger.debug("Skipping all-NaN cell at indices (%d, %d)", ni, nj)
                    continue

                neighbor_cells.append(cell)
                logger.debug("Including cell at indices (%d, %d)", ni, nj)
            except Exception:
                # Skip any candidate that raises (robust to missing coords)
                continue

    logger.debug("Found %d valid neighbor cells", len(neighbor_cells))
    if not neighbor_cells:
        logger.warning("No valid gridcells found in immediate 3x3 neighborhood")
        return None

    try:
        logger.debug("Averaging all valid neighbor cells")
        concat = xr.concat(neighbor_cells, dim="nearest_cell")
        averaged = concat.mean(dim="nearest_cell")

        # Try to set lat/lon to mean of selected cells if available
        try:
            if "lat" in concat.coords and "lon" in concat.coords:
                averaged = averaged.assign_coords(
                    lat=float(np.nanmean(concat["lat"].to_numpy())),
                    lon=float(np.nanmean(concat["lon"].to_numpy())),
                )
        except Exception:
            pass

        return averaged
    except Exception:
        # Fallback to returning the center cell if averaging fails
        logger.warning("Averaging failed", exc_info=True)
        try:
            return dataset.isel({dim1_name: center_i, dim2_name: center_j})
        except Exception:
            logger.warning("Returning center cell using isel failed", exc_info=True)
            try:
                logger.debug("Returning center cell using sel with lat/lon")
                return dataset.sel(
                    {
                        "lat": dataset["lat"][center_i],
                        "lon": dataset["lon"][center_j],
                    }
                )
            except Exception:
                logger.warning(
                    "No valid gridcells found in neighborhood", exc_info=True
                )
                return None


def _clip_data_to_points_as_mask(
    dataset: xr.DataArray | xr.Dataset,
    point_list: list[tuple[float, float]],
    extract_points: bool = False,
) -> xr.DataArray | xr.Dataset:
    """
    Apply a point-based mask to gridded data, preserving the grid structure.

    This method treats the list of lat/lon points as a spatial mask:
    1. Index each lat/lon to the closest grid cell, constrained by an explicit
       landmask when available
    2. Preserve NaNs for multi-variable Datasets; for single-variable inputs,
       fill selected cells that are NaN in every sample (e.g. water cells)
       with the mean of the valid values in their 3x3 neighborhood
    3. Set all non-selected grid cells to NaN
    4. Return the masked gridded dataset

    If extract_points=True, additionally collapses the spatial dimensions to
    a "points" dimension, returning the selected points as a 1D series.

    Parameters
    ----------
    dataset : xr.Dataset or xr.DataArray
        The dataset to mask
    point_list : list[tuple[float, float]]
        List of (lat, lon) tuples defining the mask
    extract_points : bool, optional
        If True, collapse spatial dimensions to a "points" dimension.
        Default is False (return masked gridded data).

    Returns
    -------
    xr.Dataset or xr.DataArray
        If extract_points=False: Masked gridded dataset with NaN for non-selected cells
        If extract_points=True: Dataset with 'points' dimension containing selected values
    """
    logger.info(
        "Applying point mask to data with %d points (extract_points=%s)",
        len(point_list),
        extract_points,
    )

    # Identify spatial dimensions
    if "x" in dataset.dims and "y" in dataset.dims:
        lat_dim, lon_dim = "y", "x"
    elif "lat" in dataset.dims and "lon" in dataset.dims:
        lat_dim, lon_dim = "lat", "lon"
    else:
        raise ValueError(
            f"Cannot identify spatial dimensions. Dataset has dims: {dataset.dims}"
        )
    multivariable = _is_multivariable_dataset(dataset)

    # Get coordinate arrays
    lat_coords = dataset[lat_dim].values
    lon_coords = dataset[lon_dim].values

    # Determine if we need to transform coordinates (for projected grids)
    needs_transform = lat_dim in ["y", "x"]
    if needs_transform:
        try:
            fwd_transformer = pyproj.Transformer.from_crs(
                "epsg:4326", dataset.rio.crs, always_xy=True
            )
        except Exception as e:
            logger.warning(
                "Could not create coordinate transformer: %s. Using lat/lon directly.",
                e,
            )
            needs_transform = False

    # Convert point coordinates and find nearest grid indices
    lat_indices = []
    lon_indices = []
    valid_points = []
    selected_point_coordinates = {}

    for lat, lon in point_list:
        if multivariable:
            selection = _get_common_grid_index(dataset, lat, lon)
            if selection is None:
                continue
            selected_dim1, lat_idx, selected_dim2, lon_idx = selection
            if (selected_dim1, selected_dim2) != (lat_dim, lon_dim):
                logger.warning(
                    "Common-cell selection returned incompatible spatial dimensions."
                )
                continue
        else:
            # Transform coordinates if needed
            if needs_transform:
                try:
                    x_target, y_target = fwd_transformer.transform(lon, lat)
                    lat_target, lon_target = y_target, x_target
                except Exception:
                    lat_target, lon_target = lat, lon
            else:
                lat_target, lon_target = lat, lon

            # Find nearest indices
            lat_idx = np.abs(lat_coords - lat_target).argmin()
            lon_idx = np.abs(lon_coords - lon_target).argmin()

        lat_indices.append(lat_idx)
        lon_indices.append(lon_idx)
        valid_points.append((lat, lon))
        selected_point_coordinates[(lat_idx, lon_idx)] = (lat, lon)

    if not lat_indices:
        logger.warning("No valid common gridcells found for the requested points.")
        return None

    # Create unique set of (lat_idx, lon_idx) pairs to avoid duplicates
    unique_indices = list(set(zip(lat_indices, lon_indices)))
    logger.debug(
        "Found %d unique grid cells from %d input points",
        len(unique_indices),
        len(point_list),
    )

    lat_size = len(lat_coords)
    lon_size = len(lon_coords)

    # Clip to bounding box of the selected points. The 1-cell padding keeps
    # the 3x3 neighbors of every selected cell available for the NaN fill.
    selected_lat_indices = [idx[0] for idx in unique_indices]
    selected_lon_indices = [idx[1] for idx in unique_indices]
    bbox_padding = 1
    lat_min_idx = max(0, min(selected_lat_indices) - bbox_padding)
    lat_max_idx = min(lat_size - 1, max(selected_lat_indices) + bbox_padding)
    lon_min_idx = max(0, min(selected_lon_indices) - bbox_padding)
    lon_max_idx = min(lon_size - 1, max(selected_lon_indices) + bbox_padding)
    bbox_data = dataset.isel(
        {
            lat_dim: slice(lat_min_idx, lat_max_idx + 1),
            lon_dim: slice(lon_min_idx, lon_max_idx + 1),
        }
    )

    mask = np.zeros((len(lat_coords), len(lon_coords)), dtype=bool)
    for lat_idx, lon_idx in unique_indices:
        mask[lat_idx, lon_idx] = True
    mask = mask[lat_min_idx : lat_max_idx + 1, lon_min_idx : lon_max_idx + 1]
    mask_da = xr.DataArray(
        mask,
        dims=[lat_dim, lon_dim],
        coords={lat_dim: bbox_data[lat_dim], lon_dim: bbox_data[lon_dim]},
    )

    # Set non-selected cells to NaN
    masked_data = bbox_data.where(mask_da)

    if not multivariable:
        # Single-variable inputs fill selected cells that are NaN in every
        # sample (e.g. water cells) with the mean of the valid values in
        # their 3x3 neighborhood. An all-NaN slice (e.g. a warming level
        # that a simulation does not reach) does not make a cell NaN in
        # every sample, and stays NaN because its neighbors are NaN too.
        non_spatial_dims = [d for d in bbox_data.dims if d not in (lat_dim, lon_dim)]
        no_data_cells = bbox_data.isnull().all(dim=non_spatial_dims)
        neighborhood_mean = bbox_data.rolling(
            {lat_dim: 3, lon_dim: 3}, center=True, min_periods=1
        ).mean()
        masked_data = masked_data.fillna(
            neighborhood_mean.where(no_data_cells).where(mask_da)
        )
        logger.debug("Filling selected cells with no data from 3x3 neighborhood means")

    logger.debug(
        "Clipped to bounding box: %s[%d:%d], %s[%d:%d]",
        lat_dim,
        lat_min_idx,
        lat_max_idx + 1,
        lon_dim,
        lon_min_idx,
        lon_max_idx + 1,
    )

    # If extract_points is True, collapse spatial dims to points dimension
    if extract_points:
        logger.info(
            "Extracting %d unique points along 'points' dimension",
            len(unique_indices),
        )

        # Extract values at each unique point from the ORIGINAL masked data
        # (before bbox clip) to get correct indices
        point_datasets = []
        point_coords_lat = []
        point_coords_lon = []

        # Use coordinate-based selection since we've clipped the data
        clipped_lat_coords = masked_data[lat_dim].values
        clipped_lon_coords = masked_data[lon_dim].values

        if multivariable:
            idx_to_latlon = selected_point_coordinates
        else:
            # Create a mapping from grid indices to the original points.
            idx_to_latlon = {}
            for lat, lon in point_list:
                if needs_transform:
                    try:
                        x_target, y_target = fwd_transformer.transform(lon, lat)
                        lat_target, lon_target = y_target, x_target
                    except Exception:
                        lat_target, lon_target = lat, lon
                else:
                    lat_target, lon_target = lat, lon

                lat_idx = np.abs(lat_coords - lat_target).argmin()
                lon_idx = np.abs(lon_coords - lon_target).argmin()
                idx_to_latlon[(lat_idx, lon_idx)] = (lat, lon)

        for lat_idx, lon_idx in unique_indices:
            target_grid_lat = lat_coords[lat_idx]
            target_grid_lon = lon_coords[lon_idx]
            point_data = masked_data.sel(
                {lat_dim: target_grid_lat, lon_dim: target_grid_lon},
                method="nearest",
            )
            point_datasets.append(point_data)

            # Use the original geographic lat/lon from point_list, not grid coordinates
            original_lat, original_lon = idx_to_latlon.get(
                (lat_idx, lon_idx), (target_grid_lat, target_grid_lon)
            )
            point_coords_lat.append(float(original_lat))
            point_coords_lon.append(float(original_lon))

        # Concatenate along new 'points' dimension
        result = xr.concat(point_datasets, dim="points")

        # Add coordinate information
        result = result.assign_coords(
            point_lat=("points", point_coords_lat),
            point_lon=("points", point_coords_lon),
            point_index=("points", list(range(len(unique_indices)))),
        )

        logger.info("Successfully extracted %d points", len(unique_indices))
        return result

    logger.info(
        "Successfully created masked grid with %d selected cells (bbox clipped)",
        len(unique_indices),
    )
    return masked_data
