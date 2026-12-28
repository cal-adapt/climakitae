# Export Data to Files

Save your climate data in multiple formats for external analysis, GIS, or archival.

## Export to NetCDF (Default)

```python
from climakitae import ClimateData

cd = ClimateData()

# Simple export during query
data = (cd
    .catalog("cadcat")
    .activity_id("LOCA2")
    .table_id("mon")
    .grid_label("d03")
    .variable_id("tasmax")
    .processes({
        "time_slice": ("2015-01-01", "2015-12-31"),
        "clip": "Los Angeles County",
        "export": {
            "filename": "la_temperature_2015",
            "file_format": "NetCDF"
        }
    })
    .get())

# File saved as: la_temperature_2015.nc
# Retrieve as: data["tasmax"].compute()
```

## Export to Zarr (Cloud-Optimized, Scalable)

```python
# Zarr format: excellent for large datasets, cloud-native
data = (cd
    .catalog("cadcat")
    .activity_id("WRF")
    .institution_id("UCLA")
    .table_id("mon")
    .grid_label("d03")
    .variable_id("t2max")
    .processes({
        "time_slice": ("2015-01-01", "2050-12-31"),
        "export": {
            "filename": "long_term_temps",
            "file_format": "Zarr"
        }
    })
    .get())

# File saved as: long_term_temps.zarr
# Useful for: large multi-model ensembles, cloud storage (S3)
```

## Export to CSV (Tabular Data)

```python
# CSV export: for time series or point data
data = (cd
    .catalog("cadcat")
    .activity_id("LOCA2")
    .table_id("day")
    .grid_label("d03")
    .variable_id("tasmax")
    .processes({
        "clip": [(34.05, -118.25), (37.77, -122.42)],  # Two points
        "time_slice": ("2015-01-01", "2015-12-31"),
        "export": {
            "filename": "point_timeseries",
            "file_format": "CSV",
            "separated": True,  # Export each point separately
            "location_based_naming": True
        }
    })
    .get())

# Writes one .csv.gz file per point.
```

The `export` processor does not write GeoTIFF. For GIS rasters, see the
[Export processor format notes](../processors/export.md#parameters).

## Export with Compression and Checkpointing

```python
# Skip writing the Zarr store if it already exists.
data = (cd
    .catalog("cadcat")
    .activity_id("LOCA2")
    .table_id("mon")
    .grid_label("d03")
    .variable_id("tasmax")
    .processes({
        "time_slice": ("2015-01-01", "2050-12-31"),
        "export": {
            "filename": "long_term",
            "file_format": "Zarr",
            "export_method": "skip_existing"  # Don't re-process if exists
        }
    })
    .get())
```

## Best Practice: Chain Multiple Exports

```python
# Export intermediate results for different use cases
data = (cd
    .catalog("cadcat")
    .activity_id("LOCA2")
    .table_id("mon")
    .grid_label("d03")
    .variable_id("tasmax")
    .processes({
        "time_slice": ("2015-01-01", "2050-12-31"),
        "clip": "Los Angeles County",
        "export": {  # First export: full temporal data for analysis
            "filename": "la_full_timeseries",
            "file_format": "NetCDF"
        }
    })
    .get())

# Then compute aggregates for sharing
annual_mean = data["tasmax"].resample(time="YS").mean()
annual_mean.to_netcdf("la_annual_means.nc")  # Annual averages
```

---
