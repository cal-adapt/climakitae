# Batch Processing: Multiple Points or Scenarios

Efficiently process many geographic locations or climate scenarios.

## Process Multiple Points

```python
from climakitae import ClimateData

locations = {
    (34.05, -118.25): "Los Angeles",
    (37.77, -122.42): "San Francisco",
    (32.72, -117.16): "San Diego",
    (38.58, -121.49): "Sacramento",
}

cd = ClimateData()
data = (cd
    .catalog("cadcat")
    .activity_id("WRF")
    .institution_id("UCLA")
    .variable_id("t2max")
    .table_id("mon")
    .grid_label("d03")
    .processes({"clip": {"points": list(locations), "separated": True}})
    .get())

means = data["t2max"].mean(dim=["sim", "time"]).compute()
for lat, lon, mean in zip(means.point_lat.values, means.point_lon.values, means.values):
    print(f"{locations[lat, lon]}: {mean:.1f} K")
```

Use `point_lat` and `point_lon` to identify each location. The result can list the points in a different order.

## Process Multiple Scenarios

```python
data = (cd
    .catalog("cadcat")
    .activity_id("WRF")
    .institution_id("UCLA")
    .variable_id("t2max")
    .table_id("day")
    .grid_label("d03")
    .processes({
        "warming_level": {"warming_levels": [1.5, 2.0, 3.0]},
        "clip": "Los Angeles County",
    })
    .get())

# Select scenarios from the result, not in the warming-level query.
results = {}
for scenario in ("ssp245", "ssp370", "ssp585"):
    subset = data["t2max"].isel(sim=data["sim"].str.contains(f"_{scenario}_"))
    results[scenario] = subset.mean(dim=["x", "y"]).compute()

# Access the county means at 2°C with results["ssp585"].sel(warming_level=2.0).
```

## Large Batch with Progress Tracking

```python
from tqdm import tqdm

counties = ["Los Angeles County", "San Francisco County", "Sacramento County",
            "Fresno County", "San Diego County"]
results = {}

for county in tqdm(counties, desc="Processing counties"):
    data = (cd
        .catalog("cadcat")
        .activity_id("LOCA2")
        .table_id("mon")
        .grid_label("d03")
        .variable_id("tasmax")
        .processes({
            "time_slice": ("2030-01-01", "2060-12-31"),
            "clip": county,
        })
        .get())
    
    results[county] = data["tasmax"].mean(dim=["lat", "lon"]).compute()

print("✅ Batch processing complete")
```

## Parallel Batch Processing

```python
from multiprocessing import Pool
from climakitae import ClimateData

def query_county(county_name):
    """Query temperature for one county"""
    cd = ClimateData(verbosity=-1)  # Quiet mode
    data = (cd
        .catalog("cadcat")
        .activity_id("LOCA2")
        .table_id("mon")
        .grid_label("d03")
        .variable_id("tasmax")
        .processes({"clip": county_name})
        .get())
    return county_name, data["tasmax"].mean().compute()

counties = ["Los Angeles County", "San Francisco County", "Sacramento County", "Fresno County"]

with Pool(processes=4) as pool:
    results = dict(pool.map(query_county, counties))

# Results computed in parallel on 4 cores
```

## Distributed Computation with Coiled (AWS)

climakitae returns lazy [Dask](https://docs.dask.org)-backed xarray objects, so any Dask scheduler — including a [Coiled](https://coiled.io) cluster — takes over automatically when `.compute()` is called. No climakitae-specific integration is needed.

```python
import coiled
from climakitae import ClimateData

# Spin up a Coiled cluster in us-west-2 (same region as Cal-Adapt S3 data)
cluster = coiled.Cluster(
    n_workers=10,
    region="us-west-2",
    name="climakitae-batch",
)
client = cluster.get_client()  # Registers cluster as default Dask scheduler

# From here, all .compute() calls run on the cluster
cd = ClimateData(verbosity=-1)

results = {}
for scenario in ["ssp245", "ssp370", "ssp585"]:
    data = (cd
        .catalog("cadcat")
        .activity_id("LOCA2")
        .experiment_id(scenario)
        .variable_id("tasmax")
        .table_id("mon")
        .grid_label("d03")
        .processes({
            "time_slice": ("2020-01-01", "2060-12-31"),
            "clip": "Los Angeles County",
        })
        .get())
    # Computation is dispatched to Coiled workers
    results[scenario] = data["tasmax"].mean(dim=["lat", "lon"]).compute()

cluster.shutdown()
```

!!! tip "Region matters"
    Place your Coiled cluster in `us-west-2`. Cal-Adapt data lives in S3 `us-west-2`
    buckets, so workers co-located in the same region avoid egress costs and
    significantly reduce transfer latency.

## Best Practice: Cache Intermediate Results

```python
from pathlib import Path

# Store results to avoid re-querying
cache_dir = Path("climate_data_cache")
cache_dir.mkdir(exist_ok=True)

counties = ["Los Angeles County", "San Francisco County"]

for county in counties:
    cache_file = cache_dir / f"{county.lower().replace(' ', '_')}_2030_2060.nc"
    
    if cache_file.exists():
        # Load from cache
        import xarray as xr
        data = xr.open_dataset(cache_file)
    else:
        # Query and cache
        data = (cd
            .catalog("cadcat")
            .activity_id("WRF")
            .institution_id("UCLA")
            .table_id("mon")
            .grid_label("d03")
            .variable_id("t2max")
            .processes({
                "time_slice": ("2030-01-01", "2060-12-31"),
                "clip": county
            })
            .get())
        data.to_netcdf(cache_file)
    
    print(f"{county}: mean={data['t2max'].mean().values:.1f} K")
```

---
