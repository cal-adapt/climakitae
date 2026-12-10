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

## Training-Window Data Quality Checks

The midpoint year of `historical_slice` (the training reference window) is checked against a QA sheet for each requested station/variable before anything runs. This is focused on the quality of the *historical station record used to train the adjustment*, not the output period `time_slice`/`warming_level` requests. `total-time-window` is the only row that blocks the query; every other row (`window_missing_nans`, per-month, diurnal) is a non-blocking warning, named as the likely *reason* when `total-time-window` does fail. Either way, a suggested alternative year range where `total-time-window` passes is sent to the user.

`historical_slice` must span exactly 30 years (inclusive) -- e.g. `(1986, 2015)`, `(1982, 2011)` -- or the query is rejected before this check (or any data fetch) even runs, since the QA sheet's values are precomputed over 30-year windows.

```python
# Error: historical_slice=(1985, 2014) centers on 2000, where KSAN's tas
# record fails total-time-window itself, so the query is rejected before
# any data is fetched.
data = (cd
    .activity_id("WRF")
    .institution_id("UCLA")
    .variable_id("t2")
    .table_id("1hr")
    .processes({
        "time_slice": (2060, 2070),
        "bias_adjust_model_to_station": {
            "stations": ["KSAN"],
            "historical_slice": (1985, 2014),
        },
    })
    .get())
# -> None, with a logged error:
#    "Error: Too much missing data for station 'KSAN', variable 'tas', from
#    1985-2014. Related issues: Too many missing station values for
#    February, May, July, August, September, November, December. Closest
#    usable time ranges: 1984-2013 or 1986-2015"

# Warning: historical_slice=(1982, 2011) centers on 1997, where KSAN's t2
# record is missing July/August/September/November, but total-time-window
# itself is clear, so the query still runs.
data = (cd
    .activity_id("WRF")
    .institution_id("UCLA")
    .variable_id("t2")
    .table_id("1hr")
    .processes({
        "time_slice": (2060, 2070),
        "bias_adjust_model_to_station": {
            "stations": ["KSAN"],
            "historical_slice": (1982, 2011),
        },
    })
    .get())
# -> data is returned, with a logged warning: every flagged row is grouped
#    under one "Too many missing station values for ..." phrase, each with
#    its own nearest clear year(s), noting the resulting localized data may
#    be biased.
```

## How Bias Adjustment Works

- **Training**: Uses each station's actual historical observational overlap with the model's historical period (coverage varies per HDP station)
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
