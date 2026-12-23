# Bias Adjustment: Localize WRF to Weather Stations

Use historical weather station observations to correct WRF model bias locally. Historical weather station data has gone through quality assurance (QA) and quality control (QC) protocols. More details about the data itself can be found at the [**Historical Data Platform (HDP)**](https://github.com/Eagle-Rock-Analytics/historical-obs-platform) repository.


## Basic Localization

```python
# ⚠️  Currently WRF + hourly temperature or dewpoint only
data = (cd
    .activity_id("WRF")
    .institution_id("UCLA")      # Specify WRF producer
    .variable_id("t2")             # Hourly temperature
    .table_id("1hr")             # Must be hourly
    .processes({
        "bias_adjust_model_to_station": {
            "stations": ["KSAC"]
        }
    })
    .get())

# Data now bias-adjusted to observations
```

## Choosing the Training Period

`reference_slice` sets the years used to train the bias adjustment. It must span exactly 30 years, and defaults to `(1981, 2010)`.

WRF historical runs end in 2014. For a window that runs past 2014, such as 1991–2020, add `ssp370` to `experiment_id` so the model data covers the whole window:

```python
data = (cd
    .activity_id("WRF")
    .institution_id("UCLA")
    .experiment_id(["historical", "ssp370"])  # historical through 2014, ssp370 after
    .variable_id("t2")
    .table_id("1hr")
    .processes({
        "bias_adjust_model_to_station": {
            "stations": ["KSAC", "KSFO"],
            "reference_slice": (1991, 2020),
        }
    })
    .get())
```

Every station needs 30 years of data overlapping the model within `reference_slice`. If any station falls short, the query stops with an error that names each short station and how many overlapping years it has. For example, querying only `historical` with `reference_slice=(1991, 2020)` gives about 24 years, so the query stops.

## Available Weather Stations

```python
# Browse the HDP catalog for available network_id/station_id combinations
from climakitae.new_core.data_access.data_access import DataCatalog
DataCatalog().hdp.df[["network_id", "station_id"]]

# Stations passed to bias_adjust_model_to_station in one call may span
# multiple network_ids.
data = (cd
    .processes({
        "bias_adjust_model_to_station": {
            "stations": ["KSAC", "ASOSAWOS_69007093217"]
        }
    })
    .get()
)
```

## How Bias Adjustment Works

- **Training**: Uses the 30-year `reference_slice` window (default 1981–2010), which must hold 30 years of overlapping station and model data for every station
- **Method**: Quantile delta mapping (preserves model trends while matching observations)
- **Result**: WRF temperature distribution matches local observations
- **Benefit**: Reduces systematic bias for climate projections

## Limitations

**Currently available for:**  
- ✅ WRF data only (not LOCA2 statistical downscaling)  
- ✅ Hourly temperature (t2) or dewpoint (dew_point)  
- ✅ HDP weather stations (not every network provides temperature)  

**Why these limitations?**

Bias adjustment requires:  
- **High-frequency observations** (hourly) to capture temperature variability that drives quantile mapping  
- **WRF hourly data** because WRF's fast-varying dynamics need point-wise calibration  
- **LOCA2 is already bias-adjusted** by design using quantile mapping to observations during downscaling (no bias adjustment needed)  
- **Weather station coverage** — stations are sourced from the HDP catalog, whose per-station time coverage and variable availability varies by network  

**For other scenarios:**  
- Use direct model output (LOCA2 is already bias-corrected)  
- Implement alternative bias adjustment method for daily/monthly aggregates  
- Contact support for custom approaches  

---
