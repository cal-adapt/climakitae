# Core Concepts

Understanding these three foundational concepts will help you use climakitae effectively:

1. **[Catalog Hierarchy](#catalog-hierarchy)** — how climate datasets are organized from broad collection down to individual variable, and how to navigate that hierarchy when building a query.
2. **[Lazy Evaluation with Dask and xarray](#lazy-evaluation-with-dask-and-xarray)** — why data isn't loaded until you explicitly compute it, and how to work with that model efficiently.
3. **[Global Warming Levels (GWL)](#global-warming-levels)** — a climate-science-meaningful way to define future time periods by degrees of global warming rather than calendar years.

---

## Catalog Hierarchy

Climate data is organized hierarchically by **increasing specificity**. Each level narrows down the dataset:

```
Catalog
  ↓ (which data collection?)
Activity ID
  ↓ (what downscaling method?)
Institution ID
  ↓ (which organization produced it?)
Source ID
  ↓ (which climate model?)
Experiment ID
  ↓ (which scenario/emissions path?)
Table ID
  ↓ (what time resolution?)
Grid Label
  ↓ (what spatial resolution?)
Variable ID
  ↓ (what climate quantity?)
```

### Example: Navigating the Hierarchy

For example, let's say you want monthly maximum temperature from WRF downscaling. Here's how that maps to the hierarchy:

```python
from climakitae import ClimateData

cd = ClimateData()

# Step 1: Choose catalog (data collection)
cd.catalog("cadcat")           # Cal-Adapt's main collection

# Step 2: Choose downscaling method
cd.activity_id("WRF")          # Dynamical downscaling (vs. "LOCA2" for statistical)

# Step 3: Choose the institution (required for WRF)
cd.institution_id("UCLA")      # UCLA produced these WRF runs

# Step 4: Choose emissions scenario
cd.experiment_id("ssp245")     # SSP 2-4.5 moderate emissions scenario

# Step 5: Choose time resolution
cd.table_id("mon")             # Monthly (vs. "day", "1hr")

# Step 6: Choose spatial resolution
cd.grid_label("d03")           # 3km fine-scale (vs. "d02" 9km, "d01" 45km)

# Step 7: Choose variable
cd.variable_id("t2max")           # Daily maximum temperature

# Execute the query
data = cd.get()
```

### Key Hierarchy Levels Explained

| Level | Purpose | Examples | Impact |
|-------|---------|----------|--------|
| **Catalog** | Data source collection | `"cadcat"`, `"renewable energy generation"`, `"hdp"`, `"sup3rcc"` | Determines what datasets exist |
| **Activity ID** | Downscaling method | `"WRF"` (dynamical), `"LOCA2"` (statistical) | Different variable names, coverage, bias |
| **Institution** | Data producer | `"UCLA"` (WRF), `"UCSD"` (LOCA2-Hybrid), `"ERA"` (ERA5 forcing) | Different model implementations, bias characteristics |
| **Source ID** | Climate model | `"CESM2"`, `"EC-Earth3"`, `"MIROC6"`, `"CNRM-ESM2-1"`, … | Different model physics; skill varies by region/variable |
| **Experiment** | Emissions scenario | `"historical"`, `"ssp245"`, `"ssp370"`, `"ssp585"` | Different futures; historical is observation-driven |
| **Table ID** | Time resolution | `"1hr"`, `"day"`, `"mon"` | Memory/processing trade-off |
| **Grid Label** | Spatial resolution | `"d01"` (45 km, WRF only), `"d02"` (9 km, WRF only), `"d03"` (3 km, both WRF and LOCA2-Hybrid) | Local detail vs. state-wide coverage |
| **Variable** | Climate quantity | WRF: `"t2max"`, `"t2min"`, `"prec"`, `"dew_point"`. LOCA2: `"tasmax"`, `"tasmin"`, `"pr"`. | What you're analyzing |

### Selecting Multiple Climate Models

Use `.source_id()` with a string to select one model, or with a list or tuple
of strings to include several models in one query. For example:

```python
from climakitae.new_core.user_interface import ClimateData

data = (
    ClimateData()
    .catalog("cadcat")
    .activity_id("LOCA2")
    .institution_id("UCSD")
    .source_id(["CESM2-LENS", "CNRM-ESM2-1", "MIROC6"])
    .experiment_id(["historical", "ssp370"])
    .table_id("day")
    .grid_label("d03")
    .variable_id("tasmax")
    .get()
)
```

Each selected source is included in the returned dataset as a simulation.
`source_id()` rejects empty lists and any list or tuple containing an empty or
non-string value. For available models, use `show_source_id_options()` on a
`ClimateData` instance after setting the relevant catalog and activity.

If any requested source is absent from the selected catalog, activity and institution,
`.get()` returns `None` instead of returning only the matching models. A warning
names the unavailable source IDs and lists available alternatives. Check for
typos or a model that is available for WRF but not LOCA2 (or vice versa).
Source-name validation is independent of variable, experiment and resolution
selections. An invalid variable does not make otherwise valid source IDs invalid;
the remaining query constraints are validated separately.

#### WRF bias-adjustment status

For WRF, `show_source_id_options()` separates sources with a-priori bias
adjustment from those without it. Reanalysis and other sources outside the
curated model groups appear separately.

The default `filter_unadjusted_models` processor excludes unadjusted WRF models.
If you explicitly request any of these sources, `.get()` rejects the entire
query and returns `None`, rather than silently dropping a requested model.
For example, `FGOALS-g3` is a valid WRF source, but it lacks a-priori bias
adjustment. To include it, disable filtering explicitly:

```python
data = (
    ClimateData()
    .catalog("cadcat")
    .activity_id("WRF")
    .institution_id("UCLA")
    .source_id(["MIROC6", "FGOALS-g3"])
    .experiment_id("historical")
    .table_id("1hr")
    .grid_label("d03")
    .variable_id("t2")
    .processes({"filter_unadjusted_models": "no"})
    .get()
)
```

Queries without an explicit `source_id()` selection keep the existing behavior:
unadjusted WRF models are removed by default. LOCA2 selections are unaffected.

### Why Hierarchy Matters

1. **Type safety**: Not all combinations are valid (e.g., can't mix WRF variables with LOCA2 experiment_id)
2. **Discovery**: Use `show_*_options()` to see what's available at each level
3. **Query building**: Chain selections to narrow the search space
4. **Error prevention**: The validator catches invalid combinations early

### Discovering Available Boundaries {#available-boundaries}

ClimateData provides multiple boundary types for spatial subsetting:

**California Divisions:**  
- `ca_counties`: Administrative counties (58 total)  
- `ca_watersheds`: Hydrologic units at HUC8 level  
- `ca_census_tracts`: Census block groups and tracts  

**Regional/National:**  
- `states`: Western US states (11 states)

**Infrastructure:**  
- `ious_pous`: California investor-owned (IOU) and publicly-owned (POU) utilities  
- `electric_balancing_areas`: California electric balancing authority areas  
- `forecast_zones`: California Electricity Demand Forecast Zones (used by the California Energy Commission)

```python
# Discover available boundaries
cd.show_boundary_options()                  # All types
cd.show_boundary_options("ca_counties")    # All CA counties
```

For spatial subsetting examples, see [How-To → Clip Data](howto/clip.md).

---

## Lazy Evaluation with Dask and xarray

ClimateData returns **lazy-loaded datasets** that don't consume memory or download data until you explicitly compute results.

### What Lazy Evaluation Means

```python
# This line does NOT download or load data into memory
data = (cd
    .catalog("cadcat").activity_id("LOCA2").table_id("mon").grid_label("d03")
    .variable_id("tasmax")
    .processes({"time_slice": ("2015-01-01", "2050-12-31")})
    .get())

print(f"Dataset size: {data.nbytes / 1e9:.2f} GB")  # Shows theoretical size without loading

# Data is still on disk or in S3 as "tasks" (a computation graph)
print(type(data["tasmax"].data))  # <class 'dask.array.core.Array'>
```

### Triggering Computation

Only these operations actually compute and load data:

```python
# Compute explicitly
result = data["tasmax"].mean(dim=["lat", "lon"]).compute()

# Or implicitly (common operations trigger compute)
plot = data["tasmax"].isel(sim=0, time=0).plot()
df = data.isel(sim=0, time=0).to_dataframe()
```

### Why Lazy Evaluation Matters

| Benefit | Impact |
|---------|--------|
| **Memory efficiency** | Process 100GB datasets on a laptop |
| **I/O optimization** | Only download/load what you use |
| **Parallel computing** | Dask distributes work across cores/clusters |
| **Exploration** | Quick schema inspection before heavy computation |

### Lazy Evaluation Best Practices

```python
# ✅ GOOD: Subset spatially BEFORE statistics
data_clipped = data.sel(lat=slice(34, 36), lon=slice(-120, -118))
temp_mean = data_clipped["tasmax"].mean().compute()

# ❌ INEFFICIENT: Compute full dataset then subset
data_full = data["tasmax"].compute()
temp_mean = data_full.sel(lat=slice(34, 36), lon=slice(-120, -118)).mean()

# ✅ GOOD: Use processors to subset in the query
data = (cd
    .catalog("cadcat").activity_id("LOCA2").table_id("mon").grid_label("d03")
    .variable_id("tasmax")
    .processes({"clip": ((34, 36), (-120, -118))})
    .get())
temp_mean = data["tasmax"].mean().compute()
```

### Dask and xarray Integration

ClimateData uses two complementary libraries:

- **xarray**: Multi-dimensional labeled arrays (the data structure)
    - Provides dimensions like `time`, `lat`, `lon`, `sim`
    - Preserves metadata (attributes, coordinates)
    - Works with both NumPy arrays and Dask arrays transparently

- **Dask**: Parallel computing (the execution engine)
    - Builds a task graph of pending operations
    - Distributes computation across CPU cores
    - Handles larger-than-memory datasets via chunking
    - Can be deployed to clusters (Kubernetes, HPC) for distributed computing

```python
# Both use the same API
data = (cd
    .catalog("cadcat").activity_id("LOCA2").table_id("mon").grid_label("d03")
    .variable_id("tasmax")
    .get())

# Inspect the task graph (shows pending operations)
print(data["tasmax"].data.dask)

# Control parallelism
import dask
dask.config.set(scheduler='threads', num_workers=4)  # 4-thread computation
data["tasmax"].mean().compute()

# Or use persistent clusters for long-running work
from dask.distributed import Client
client = Client(n_workers=8, threads_per_worker=2)
result = data["tasmax"].mean().compute()
```

---

## Global Warming Levels (GWL) {#global-warming-levels}

Global warming levels represent **future climate states defined by degrees of global warming**, rather than specific calendar years. This is more scientifically meaningful than time-based analysis.

### Why GWL Matters

Climate impacts scale with global temperature increase, not calendar years:

- **Time-based**: "In 2050, temperature will increase by X°C"
    - Problem: Different models warm at different rates; 2050 is very different across models

- **GWL-based**: "When Earth warms 2°C above pre-industrial, temperature will increase by Y°C"
    - Advantage: Consistent across all models; directly tied to climate impacts

### GWL Reference Periods

Warming is measured relative to a baseline (pre-industrial):

- **1850-1900 reference**: Pre-industrial baseline (most common for 1.5/2°C targets)
- **1981-2010 reference**: Recent observational baseline (useful for impact quantification)

```python
# GWL defined relative to 1850-1900
warming_1850_ref = 0.8  # Current warming vs. 1850-1900
warming_1850_ref = 2.0  # 2°C warming target (Paris Agreement)
```

### Using GWL in Queries

```python
from climakitae import ClimateData

cd = ClimateData()

# Query three global warming levels.
data = (cd
    .catalog("cadcat").activity_id("LOCA2").table_id("day").grid_label("d03")
    .variable_id("tasmax")
    .processes({
        "warming_level": {
            "warming_levels": [1.5, 2.0, 3.0],  # Multiple levels
            "warming_level_window": 15  # ±15 years around crossing
        }
    })
    .get())

# The time_delta dimension spans the window around each crossing.
print(data.sizes["time_delta"])
```

### GWL Advantages

| Aspect | Time-based | GWL-based |
|--------|-----------|-----------|
| **Alignment** | Each model uses different years | All models use same warming threshold |
| **Comparability** | Difficult to compare models | Direct model comparison |
| **Impact relevance** | Arbitrary calendar dates | Tied to climate sensitivity |
| **Policy alignment** | Less relevant to climate agreements | Direct link to Paris targets (1.5°C, 2°C) |

### GWL Availability

Not all model-scenario combinations reach all warming levels:

```python
# Query 4°C warming without setting experiment_id.
data = (cd
    .catalog("cadcat").activity_id("LOCA2").table_id("day").grid_label("d03")
    .variable_id("tasmax")
    .processes({"warming_level": {"warming_levels": [4.0]}})
    .get())

# Some scenarios have no simulations with a complete 4°C window.
if data is not None:
    ssp245 = data.isel(sim=data["sim"].str.contains("_ssp245_"))
    print(f"SSP2-4.5 simulations returned: {ssp245.sizes['sim']}")
```

### GWL Window Interpretation

The `warming_level_window` parameter defines a time window around the warming level crossing:

```python
"warming_level": {
    "warming_levels": [2.0],
    "warming_level_window": 15  # ±15 years
}
```

- Retrieves data for years when global warming = 2.0 ± 0.5°C
- Spans roughly 30-year window centered on crossing
- Larger window = more temporal data at target warming level
- Useful for capturing climate variability around the threshold

---

## Putting It Together: A Complete Example

Here's how all three concepts work in a real query:

```python
from climakitae import ClimateData
import matplotlib.pyplot as plt

# 1. Use hierarchy to specify the exact dataset
cd = ClimateData()
data = (cd
    .catalog("cadcat")           # Cal-Adapt data
    .activity_id("WRF")          # Dynamical downscaling
    .institution_id("UCLA")      # UCLA WRF runs
    .table_id("day")             # Daily data
    .grid_label("d03")           # 3km resolution
    .variable_id("t2max")           # WRF max temperature (LOCA2 uses 'tasmax')
    
    # 2. Use processors to subset (maintains lazy eval)
    .processes({
        "clip": "Los Angeles County",
        "warming_level": {       # Use GWL instead of calendar years
            "warming_levels": [2.0],
            "warming_level_window": 10
        }
    })
    .get())  # Still lazy at this point

# 3. Now compute what you need (triggers lazy evaluation)
# Calculate mean at 2°C warming
mean_temp = data["t2max"].mean(dim=["x", "y", "time_delta"]).compute()

# Plot one snapshot
data["t2max"].sel(warming_level=2.0, time_delta=0).isel(sim=0).plot(
    x="lon", y="lat", cmap="RdYlBu_r"
)
plt.title("Temperature at 2°C Global Warming - LA")
plt.show()
```

Key takeaways:  
- **Hierarchy**: Precise dataset selection → reduces ambiguity  
- **Lazy evaluation**: Efficient computation → explores 100GB datasets easily  
- **GWL**: Climate-science-meaningful analysis → policy-aligned results  

---

## Next Steps

- See [Getting Started](../getting-started.md) for a quick tutorial
- Review [Migration Guide](../migration/legacy-to-climate-data.md) if upgrading from legacy API
- Check [API Reference](../api/climate-data.md) for detailed parameter documentation
