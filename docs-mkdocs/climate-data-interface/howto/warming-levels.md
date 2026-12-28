# Warming Level-Based Analysis

Query climate data relative to global warming thresholds instead of calendar years.

## Query Around Multiple Warming Levels

```python
from climakitae import ClimateData

cd = ClimateData()

# Get data around 1.5°C, 2°C, and 3°C warming
data = (cd
    .catalog("cadcat")
    .activity_id("LOCA2")
    .table_id("day")
    .grid_label("d03")
    .variable_id("tasmax")
    .processes({
        "warming_level": {
            "warming_levels": [1.5, 2.0, 3.0],
            "warming_level_window": 15  # 15 years on each side of the crossing
        }
    })
    .get())

# time_delta indexes steps relative to the crossing.
print(data.sizes["time_delta"])
```

## Compare Multiple Models at Same Warming Level

```python
# All models show different years for 2°C warming
# But with GWL, we can compare apples-to-apples

# UCLA WRF source models (verify with cd.show_source_id_options())
models = ["TaiESM1", "EC-Earth3", "MPI-ESM1-2-HR"]
results = {}

for model in models:
    data = (cd
        .catalog("cadcat")
        .activity_id("WRF")
        .institution_id("UCLA")
        .source_id(model)
        .table_id("day")
        .grid_label("d03")
        .variable_id("prec")  # WRF precipitation (LOCA2 uses 'pr')
        .processes({
            "warming_level": {
                "warming_levels": [2.0],
                "warming_level_window": 10
            },
            "clip": "CA"
        })
        .get())
    
    results[model] = data["prec"].mean(keep_attrs=True).compute()

# Compare precipitation in windows centered on 2°C crossings.
for model, precip in results.items():
    print(f"{model}: {precip.item():.1f} {precip.attrs['units']}")
```

## Handle Models Without Target Warming Level

```python
# Some models don't reach certain warming levels in low-emission scenarios
data = (cd
    .catalog("cadcat")
    .activity_id("WRF")
    .institution_id("UCLA")
    .table_id("day")
    .grid_label("d03")
    .variable_id("t2max")
    .processes({
        "warming_level": {"warming_levels": [4.0]}  # Very high warming
    })
    .get())

# Select the scenario after the query.
if data is not None:
    data = data.isel(sim=data["sim"].str.contains("_ssp245_"))
if data is None or data.sizes["sim"] == 0 or data["t2max"].isnull().all().compute().item():
    print("No 4°C warming window is available for SSP2-4.5.")
```

## Warming Level Reference Periods

```python
# GWL measured relative to 1850-1900 (pre-industrial)
# This is the standard for climate policy (Paris Agreement)

# 1.5°C, 2°C targets → reference to 1850-1900
data = (cd
    .catalog("cadcat")
    .activity_id("WRF")
    .institution_id("UCLA")
    .table_id("day")
    .grid_label("d03")
    .variable_id("t2max")
    .processes({
        "warming_level": {"warming_levels": [1.5, 2.0]}
    })
    .get())

# For regional impact analysis, you can compute anomalies
# relative to 1981-2010 locally (from separate baseline data)
```

---
