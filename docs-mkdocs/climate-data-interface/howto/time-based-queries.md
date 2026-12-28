# Time-Based Queries

Query data using traditional calendar date ranges (alternative to warming level analysis).

## Date Range Subsetting

```python
from climakitae import ClimateData

cd = ClimateData()

# Specify exact date range
data = (cd
    .catalog("cadcat")
    .activity_id("LOCA2")
    .table_id("day")
    .grid_label("d03")
    .variable_id("tasmax")
    .processes({
        "time_slice": ("2030-01-01", "2060-12-31")
    })
    .get())

# Query by years only
data = (cd
    .catalog("cadcat")
    .activity_id("LOCA2")
    .table_id("day")
    .grid_label("d03")
    .variable_id("pr")
    .processes({
        "time_slice": (2050, 2100)  # 2050-2100
    })
    .get())

# Single time point
data = (cd
    .catalog("cadcat")
    .activity_id("LOCA2")
    .table_id("day")
    .grid_label("d03")
    .variable_id("tasmax")
    .processes({
        "time_slice": ("2050-07-15", "2050-07-15")  # One day
    })
    .get())
```

## When to Use Time-Based vs. Warming Level

**Time-Based**: Planning for specific calendar years, historical analysis  
**Warming Level**: Climate impact assessment, multi-model consistency, policy targets

For comparison and advanced usage, see [Warming Level Analysis](warming-levels.md).

---
