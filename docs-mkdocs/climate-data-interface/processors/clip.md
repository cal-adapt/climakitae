# Processor: Clip

**Registry key:** `clip` &nbsp;|&nbsp; **Priority:** 2 &nbsp;|&nbsp; **Category:** Spatial Processing

Subset climate data to specific geographic regions, points, or boundaries. Extract data for counties, watersheds, weather stations, or custom lat/lon coordinates with automatic nearest-gridcell location and coordinate system handling.

## Algorithm

```mermaid
flowchart TD
    A["Input value\n(str / list / tuple / dict)"] --> B{Parse type}
    B -->|"Named string"| C["Load boundary or\nstation geometry"]
    B -->|"Point tuple"| D["Find closest\ngrid cell(s)"]
    B -->|"Bounding box"| E["Build bounding\nbox geometry"]
    B -->|"File path"| F["Load custom\nshapefile"]
    C & E & F --> G["Clip with rioxarray"]
    D --> H["Select nearest\ngrid point(s)"]
    G & H --> I{persist=True?}
    I -->|Yes| J["compute()\nDask graph"]
    I -->|No| K["Return lazy\nxarray result"]
    J --> K
```

`Clip` runs in two phases: first it parses `self.value` into a geometry (or routes to a point-based path), then it dispatches over the input data type and calls the appropriate clipper. See [Geometry Loading](#geometry-loading) and [Result Dispatch](#result-dispatch) in the Implementation Details section below.

## Input Modes

### Mode 1: Named Boundaries
Clip using predefined administrative, utility, or BIA tribal-area boundaries from the Cal-Adapt boundary catalog.

**Examples:**
```python
"Los Angeles"              # County name
"San Francisco Bay"        # Watershed
"CA"                       # State-wide
"CA_IOU"                   # Utility (IOU = Investor-Owned Utility)
"Tribal Area: Shingle Springs"  # BIA tribal area representation
```

The optional `Tribal Areas` category contains western-US BIA land-area
representations, supplemental representations, and Tribal statistical areas.
Selectors are qualified by area type, for example `Tribal Area: Shingle Springs`.
These source geometries are intended for illustrative, reference, statistical, and
consultation purposes; they are not legal or ownership boundaries.

### Mode 2: Weather Stations
Clip to specific weather station locations from the HadISD station network.

**Examples:**
```python
"KSAC"                     # Sacramento International Airport
"KSFO"                     # San Francisco International Airport  
"KLAX"                     # Los Angeles International Airport
```

### Mode 3: Single Point (Closest Valid Gridcell)
Extract data for a single geographic point. The processor first selects the geographically closest gridcell; if that cell is all-NaN (common in WRF data near coastlines/mountains/masked regions) it falls back to a **3×3 index-space neighborhood** around the nearest cell and returns the **mean of the valid (non-NaN) cells in that neighborhood**.

For a Dataset with two or more measurement fields, point selection instead
uses one common geographic cell for every field. This includes multi-variable
queries and the dependency fields of a derived variable (for example `tasmax`
and `tasmin` for `diurnal_temperature_range_loca`), because `clip` runs before
`derive_variables`. Selection is independent of field values and
request order: a missing measurement does not move the cell or trigger
neighbor averaging. An applicable explicit spatial mask is still honored.
Datasets with one measurement field keep the behavior described above.

`clip` runs before `concat`, so it receives one dataset per simulation. For
single-variable data, the processor finds the point cells once for each
spatial grid and uses the same cells for every simulation on that grid
(`_clip_dict_to_point`). The first simulation on each grid decides whether
the nearest cell is valid. If one sample is missing, the processor checks
the full series for that cell. It uses neighbors only if every sample is missing.
If the nearest cell and all of its 3×3 neighbors have no data, that result is
also kept for the grid: the search runs once, logs one warning, and `clip`
raises a `ValueError` instead of searching again for each simulation.

**Algorithm (`_clip_data_to_point`, single measurement field):**

1. Call `get_closest_gridcell(dataset, lat, lon)` and check if it has valid data on a sample slice.
2. If valid, return that cell.
3. If NaN, find the nearest grid index (`(idx1, idx2)`) along the spatial dims (`x`/`y` for WRF, `lat`/`lon` for LOCA2). For projected grids, lat/lon are first transformed to the dataset's CRS via `pyproj.Transformer`.
4. Iterate the 3×3 neighborhood `(di, dj) ∈ {-1, 0, 1}²`, skipping out-of-bounds and all-NaN cells.
5. If any valid neighbors exist, `xr.concat(neighbors, dim="nearest_cell").mean(dim="nearest_cell")` and reassign mean lat/lon coords; otherwise return `None`.
6. Fallback paths handle averaging failures by returning the center cell directly.

> The earlier docs described an expanding-radius search (0.01° → 0.05° → ... → 0.5°). That was never the implementation; the current behavior is the index-space 3×3 mean above.

**Example:**
```python
(37.7749, -122.4194)       # San Francisco: (lat, lon)
```

### Mode 4: Bounding Box
Clip data to a rectangular geographic region specified by latitude and longitude ranges.

**Example:**
```python
((36.0, 39.0), (-122.0, -118.0))   # ((lat_min, lat_max), (lon_min, lon_max))
```

### Mode 5: Custom File
Clip using geometry from shapefile or GeoJSON file.

**Example:**
```python
"/path/to/custom_region.shp"       # Shapefile with geometry
```

A string is a file path if it exists, or if it ends in a geospatial extension such as `.shp`, `.geojson`, `.gpkg`, or `.zip`. A file path is checked before station codes and boundary names.

## Multi-Input Handling

### Multiple Boundaries
When providing a list of boundary names, they are combined using **union** (OR logic):

```python
["Alameda", "Contra Costa", "Santa Clara"]  # All three counties combined
```

**With separation:**
```python
{"boundaries": ["Alameda", "Contra Costa"], "separated": True}
# Returns: Dict with separate Dataset for each county
```

### Multiple Points
When providing multiple point coordinates:

- Each point gets independent smart-gridcell search
- Results include `closest_cell` dimension with length = number of points
- Automatic duplicate filtering if multiple points map to same gridcell
- Points can be `(lat, lon)` tuples or `[lat, lon]` lists; duplicate points are rejected

### Input Limits

- A list must hold only names or only points. A mixed list is rejected.
- A list of bounding boxes is rejected. Use one bounding box for each query.
- A dict must contain `boundaries` or `points`, not both.

**Example:**
```python
[(37.7749, -122.4194), (34.0522, -118.2437), (32.7157, -117.1611)]
# Returns: Dataset with closest_cell dimension = 3 (SF, LA, San Diego)
```

## Spatial Processing Details

### Multi-variable Point Selection

Single- and multi-point clips of a Dataset with two or more measurement
fields (a multi-variable query, or the dependency fields of a derived
variable) share the same common-cell policy. All fields use the selected cell, and existing NaN
measurements remain NaN. The processor does not compute measurement arrays to
choose among cells.

### Coordinate System Handling
- **Data CRS detection** (`_clip_data_with_geom`): if `data.rio.crs` is unset, the processor detects WRF data by the presence of a `Lambert_Conformal` coordinate and writes the CRS from `spatial_ref` or CF-convention attributes; otherwise it assumes EPSG:4326 (LOCA2 lat/lon).
- **Boundary CRS**: boundaries are assumed to be EPSG:4326 (a warning is logged if no CRS is set).
- **Reprojection direction**: when `data.rio.crs != gdf.crs`, the **GeoDataFrame is reprojected to the data's CRS** — the data stays in its native projection (i.e., WRF output remains in Lambert Conformal).

### Masking Strategy
Geometry-based clipping uses `rioxarray`:

```python
data.rio.clip(gdf.geometry.apply(mapping), gdf.crs, drop=True, all_touched=True)
```

- `all_touched=True` includes cells that any part of the geometry touches.
- `drop=True` trims the bounding box to the clipped extent.

For multi-point clipping, `_clip_data_to_points_as_mask` either applies a points-mask in place or extracts along a new `points` dimension when `extract_points=True` (set by `{"points": [...], "separated": True}`).

### Persisting to Memory
When `persist=True` (constructor arg or `persist` key in dict input), the processor calls `.compute()` on the result before returning. This collapses the Dask task graph and is recommended for large multi-point clipping followed by 1-in-X analysis or other graph-heavy operations.

### Boundary Catalog Access
- Boundaries loaded lazily via `_get_boundary_geometry` / `_get_multi_boundary_geometry`.
- Sourced from S3 intake-esm catalog and cached for the process lifetime.

## Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `value` | str / list / tuple / dict | ✓ | — | Geometry specification (modes 1–5 above). For dict input, must contain `boundaries` *or* `points`. |
| `separated` | bool (in dict input) | | False | For boundaries: keep each as its own dataset entry. For points: extract along a new `points` dimension. |
| `persist` | bool (in dict input or constructor) | | False | Call `.compute()` after clipping to collapse the Dask task graph. Recommended for large multi-point workflows. |

## Code References

| Method | Link to Code | Purpose |
|--------|-------|---------|
| `__init__` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A__init__+path%3Aclip.py&type=code) | Classify `value` with `classify_clip_value`, set mode flags (`is_single_point`, `is_multi_point`, `separated`, `extract_points`, `persist`); keep any shape error for `execute` |
| `execute` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3Aexecute+path%3Aclip.py&type=code) | Two-phase: request kind → geom, then dispatch over result type; optional `.compute()` if `persist` |
| `update_context` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3Aupdate_context+path%3Aclip.py&type=code) | Record clipped-region metadata under `new_attrs["clip"]` |
| `set_data_accessor` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3Aset_data_accessor+path%3Aclip.py&type=code) | Receive `DataCatalog` reference for boundary/station lookups |
| `_get_station_coordinates` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_get_station_coordinates+path%3Aclip.py&type=code) | HadISD station code → (lat, lon, metadata) |
| `_convert_stations_to_points` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_convert_stations_to_points+path%3Aclip.py&type=code) | Multi-station list → point_list + metadata list |
| `_clip_data_with_geom` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_clip_data_with_geom+path%3Aclip.py&type=code) | CRS detection + `rio.clip(all_touched=True, drop=True)` |
| `_clip_data_to_point` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_clip_data_to_point+path%3A_clip_points.py&type=code) | Closest cell, fallback to 3×3 index-space neighborhood mean |
| `_clip_dict_to_point` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_clip_dict_to_point+path%3A_clip_points.py&type=code) | Single point over a dict; finds cells once for each spatial grid |
| `_clip_data_to_points_as_mask` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_clip_data_to_points_as_mask+path%3A_clip_points.py&type=code) | Mask-based multi-point clip; supports `extract_points` along new `points` dim |
| `_clip_data_separated` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_clip_data_separated+path%3Aclip.py&type=code) | Per-boundary clipping returning dict/list keyed by boundary |
| `_get_boundary_geometry` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_get_boundary_geometry+path%3Aclip.py&type=code) | Single boundary key → GeoDataFrame |
| `_get_multi_boundary_geometry` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_get_multi_boundary_geometry+path%3Aclip.py&type=code) | Multi-boundary union via `_combine_geometries` |
| `_combine_geometries` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_combine_geometries+path%3Aclip.py&type=code) | Geometry union helper |

## Examples

### Single County

```python
from climakitae import ClimateData

data = (ClimateData()
    .catalog("cadcat")
    .activity_id("WRF")
    .variable_id("t2max")
    .table_id("day")
    .grid_label("d03")
    .processes({
        "clip": "Alameda"
    })
    .get())
```

### Single Tribal Area

```python
from climakitae.new_core.user_interface import ClimateData

cd = ClimateData()
cd.show_boundary_options("Tribal Areas", show_n=10)

data = (cd
    .catalog("cadcat")
    .activity_id("LOCA2")
    .variable_id("tasmax")
    .table_id("mon")
    .grid_label("d03")
    .processes({
        "clip": "Tribal Area: Shingle Springs"
    })
    .get())
```

### Multiple Counties (Separated)

```python
# Get each county in separate dataset
data = (ClimateData()
    .catalog("cadcat")
    .activity_id("WRF")
    .variable_id("pr")
    .table_id("mon")
    .grid_label("d02")
    .processes({
        "clip": {
            "boundaries": ["Alameda", "Contra Costa", "Santa Clara"],
            "separated": True
        }
    })
    .get())

# data is dict: {"Alameda": ds1, "Contra Costa": ds2, "Santa Clara": ds3}
```

### Single Lat/Lon Point

```python
# Closest grid cell to San Francisco
data = (ClimateData()
    .catalog("cadcat")
    .activity_id("WRF")
    .variable_id("t2max")
    .table_id("day")
    .grid_label("d03")
    .processes({
        "clip": (37.7749, -122.4194)
    })
    .get())

# Scalar lat/lon coordinates (size 1)
```

### Multiple Points (Separated)

```python
# Time series for 3 cities
locations = [
    (34.05, -118.25),    # Los Angeles
    (37.77, -122.42),    # San Francisco
    (32.72, -117.16)     # San Diego
]

data = (ClimateData()
    .catalog("cadcat")
    .activity_id("WRF")
    .variable_id("t2max")
    .table_id("day")
    .grid_label("d03")
    .processes({
        "clip": {
            "boundaries": locations,
            "separated": True,
            "location_based_naming": True
        }
    })
    .get())

# data is dict with lat/lon in keys
```

### Bounding Box

```python
# Bay Area region (rough bbox)
data = (ClimateData()
    .catalog("cadcat")
    .activity_id("WRF")
    .variable_id("pr")
    .table_id("mon")
    .grid_label("d03")
    .processes({
        "clip": ((37.5, 38.5), (-123.0, -121.5))
    })
    .get())
```

### Weather Station

```python
# Sacramento airport observations reference point
data = (ClimateData()
    .catalog("cadcat")
    .activity_id("WRF")
    .variable_id("t2max")
    .table_id("day")
    .grid_label("d03")
    .processes({
        "clip": "KSAC"
    })
    .get())
```

### Chained: Clip → Warming Level → Export

```python
data = (ClimateData()
    .catalog("cadcat")
    .activity_id("WRF")
    .experiment_id("ssp245")
    .variable_id("t2max")
    .table_id("day")
    .grid_label("d03")
    .processes({
        "clip": "Los Angeles",
        "warming_level": {"warming_levels": [1.5, 2.0, 3.0]},
        "export": {
            "filename": "la_warming",
            "file_format": "NetCDF"
        }
    })
    .get())
```

## Implementation Details

### Geometry Loading

`classify_clip_value` in `clip_request.py` decides what `value` asks for, from its shape alone. Both the clip validator and `Clip.__init__` call it, so the two cannot disagree. It returns a `ClipRequest` with a `ClipKind`:

1. **String** → file path (`is_file_path_like`: an existing path or a geospatial file extension) → station (`is_station_identifier`: `KXXX` or `Name (KXXX)`) → boundary key. A `/` alone does not make a file path, so `"Burbank/Glendale"` is a boundary.
2. **List** → all strings: `STATIONS` if every item is a station, else `BOUNDARIES`; all `(lat, lon)` pairs: `POINTS`. Other lists are invalid.
3. **Tuple** → single `(lat, lon)` (`POINT`) or bbox `((lat_min, lat_max), (lon_min, lon_max))` (`BBOX`, builds `shapely.box` in EPSG:4326).
4. **Dict** → `boundaries` or `points` (not both), plus optional `separated` and `persist`.

If the shape is invalid, the validator warns and stops the query. `Clip` keeps the error and raises it in `execute`, because the factory builds processors before the validators run. `execute` then loads the geometry for the request kind. The validator checks that names exist and that coordinates are in range.

### Result Dispatch

The second `match` in `execute` routes the input data:

- **dict**: per-key clip; mode flag selects the clipper. `clip` runs before `concat`, so a gridded query usually arrives here as one dataset per simulation. A single point uses `_clip_dict_to_point`, which finds the cells once for each spatial grid and uses them for every key on that grid. This includes a search that finds no valid cells. Keys whose clip produced no data are dropped with a warning naming them, so the dict passed to `concat` never contains `None`. If no key has data, `execute` raises `ValueError`.
- **Dataset / DataArray**: single clip via the matching mode’s clipper.
- **list / tuple**: per-item clip, container type preserved; `None` results filtered out for point modes.

### Persist (`persist=True`)

After clipping, if `self.persist` is true the processor calls `.compute()` on the result (per-value for dicts, on the whole object otherwise). This collapses very large Dask task graphs that arise from multi-point clipping followed by quantile or block operations and prevents OOMs in downstream steps.

### Error Handling

- Invalid station code, missing boundary key, or unsupported `value` type → `ValueError`.
- All-NaN single point with no valid 3×3 neighbors → for a dict (the usual gridded case), keys without data are dropped with a warning; if no key has data, `clip` raises `ValueError` naming the point, which is probably over water or outside the dataset's domain. For a single Dataset or DataArray, `_clip_data_to_point` returns `None` and `execute` raises the generic "failed to produce valid results" `ValueError`. The list and tuple paths drop `None` items and raise only if none remain.
- Failed CRS detection on WRF data missing required CF attributes → `ValueError` with the missing key.

## Common Patterns

### County Loop

```python
import climakitae

counties = ["Alameda", "Contra Costa", "Santa Clara", "San Mateo"]
data_by_county = {}

for county in counties:
    data_by_county[county] = (ClimateData()
        .catalog("cadcat")
        .activity_id("WRF")
        .variable_id("t2max")
        .table_id("day")
        .grid_label("d03")
        .processes({"clip": county})
        .get())
```

### Urban Heat Island Study

```python
# Urban and rural points for comparison
urban_point = (37.7749, -122.4194)      # San Francisco downtown
rural_point = (37.5, -122.0)            # Sierra foothills

data = (ClimateData()
    .catalog("cadcat")
    .activity_id("WRF")
    .variable_id("t2max")
    .table_id("day")
    .grid_label("d03")
    .processes({
        "clip": {
            "boundaries": [urban_point, rural_point],
            "separated": True
        }
    })
    .get())

# data["urban_point"] vs data["rural_point"] comparison
```

## See Also

- [Processor Index](index.md)
- [Architecture → Spatial Subsetting](../architecture.md#spatial-subsetting)
- [How-To Guides → Clipping Data](../howto/clip.md)
- [CA Boundaries Reference](../concepts.md#available-boundaries)
