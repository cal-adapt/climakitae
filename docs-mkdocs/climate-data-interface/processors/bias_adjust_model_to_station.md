# Processor: BiasAdjustModelToStation

**Registry key:** `bias_adjust_model_to_station` &nbsp;|&nbsp; **Priority:** 60 &nbsp;|&nbsp; **Category:** Data Refinement

Apply quantile delta mapping (QDM) bias adjustment to gridded climate model data using HDP (Historical Data Platform) weather station observations as the training reference. Output is bias-adjusted at the requested station locations, with a `station` dimension (and `lat`/`lon`/`elevation` coordinates along it) on a single data variable, rather than one data variable per station.

## Algorithm

```mermaid
flowchart TD
    Start([execute]) --> DictCheck{result is dict?}
    DictCheck -->|Yes| ExecDict[_execute_dict<br/>per-key recursion]
    DictCheck -->|No| LoadObs[_load_station_data<br/>HDP reference]
    LoadObs --> TypeCheck{Dataset / DataArray?}
    TypeCheck -->|Yes| ProcSingle[_process_single_dataset]
    TypeCheck -->|No| TypeErr[raise TypeError]

    ExecDict --> ProcSingle
    ProcSingle --> Preproc[_preprocess_hdp<br/>rename, unit check, attrs]
    Preproc --> BiasAdjust[_bias_adjust_model_data<br/>QDM via xclim]
    BiasAdjust --> UpdateCtx[update_context]
    UpdateCtx --> End([Output: Dataset with a 'station' dimension])

    click Start "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/bias_adjust_model_to_station.py" "execute"
    click ExecDict "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/bias_adjust_model_to_station.py" "_execute_dict"
    click LoadObs "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/bias_adjust_model_to_station.py" "_load_station_data"
    click ProcSingle "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/bias_adjust_model_to_station.py" "_process_single_dataset"
    click Preproc "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/bias_adjust_model_to_station.py" "_preprocess_hdp"
    click BiasAdjust "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/bias_adjust_model_to_station.py" "_bias_adjust_model_data"
    click UpdateCtx "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/bias_adjust_model_to_station.py" "update_context"
```

## Parameters

The processor takes a **dict**:

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `stations` | `list[str]` | `[]` | HDP `station_id` values to bias-adjust against (e.g. `"ASOSAWOS_69007093217"`). Required for non-trivial use. |
| `historical_slice` | `tuple[int, int]` | `(1981, 2010)` | Years used as the training period. Must span exactly 30 years (inclusive), matching the QA sheet's precomputed 30-year windows — any other width is rejected before any data is fetched. Must also overlap each station's actual observational coverage, which varies per HDP station. Its midpoint year is checked against the station QA sheet (see Requirements). |
| `window` | `int` | `90` | Window size (days) for seasonal grouping in QDM. |
| `nquantiles` | `int` | `20` | Number of quantiles for the QDM mapping. |
| `group` | `str` | `"time.dayofyear"` | Temporal grouping passed to `xclim` QDM. |
| `kind` | `str` | `"+"` | Adjustment kind: `"+"` (additive) or `"*"` (multiplicative). |

## Requirements

- **Activity ID**: WRF (dynamical downscaling). LOCA2 already includes statistical bias adjustment at the watershed level and is not the intended input.
- **Variable**: Designed for hourly `t2` (temperature, matched to HDP's `tas`) or `dew_point` (dewpoint, matched to HDP's `tdps`, or `tdps_derived` where `tdps` isn't available). Not every HDP network provides every variable — requesting a station from a network known not to provide the needed variable is rejected up front.
- **Time coverage**: Input must overlap the requested historical training period (default 1981–2010). HDP station coverage varies widely by station, from a few years to multiple decades.
- **Multiple networks**: Requested stations may span multiple HDP networks in a single call.
- **Calendar**: All inputs are converted to a `noleap` calendar internally for consistency.
- **`historical_slice` must span exactly 30 years (inclusive)**: e.g. `(1981, 2010)`, `(1986, 2015)`. Any other width is rejected before any data is fetched — this matches the QA sheet's precomputed 30-year windows (see below), so a differently-sized slice's center year wouldn't actually correspond to what the sheet is checking.
- **Training-window QA check**: the midpoint year of `historical_slice` (e.g. `(1985, 2014)` → 2000) is checked against a QA sheet for each requested station/variable (`climakitae/data/weather_station_qa.csv`, keyed by station `source-id`). Each column header is the center year of the 30-year window it describes (its start year is 15 years before it, its end year 14 years after). `total-time-window` is the sole row that blocks the query. If it's flagged for the requested center year, the query is rejected with a message like:

    ```
    Error: Too much missing data for station 'KSAN', variable 'tas', from 1985-2014.
    Related issues: Too many missing station values for February, May, July, August, September, November, December.
    Closest usable time ranges: 1984-2013 or 1986-2015
    ```

    naming any other flagged rows (`window_missing_nans`, the per-month/diurnal checks) as the likely reason — rows whose name ends in `_nans` are grouped under one "too many missing station values" phrase, since missing data is their common cause; any other kind of check (a future test type) is named on its own — and suggesting the nearest `historical_slice` range(s) of the same width, re-centered on the nearest year(s) where `total-time-window` itself is clear. If `total-time-window` passes but other rows are flagged, the query still proceeds with a warning naming those rows and their own nearest clear year(s). The resulting localized dataset may be biased but the query itself is not blocked.

## Example

```python
from climakitae import ClimateData

data = (ClimateData()
    .catalog("cadcat")
    .activity_id("WRF")
    .institution_id("UCLA")
    .variable_id("t2")
    .table_id("1hr")
    .grid_label("d03")
    .processes({
        "time_slice": ("1980-01-01", "2050-12-31"),
        "bias_adjust_model_to_station": {"stations": ["KSAC"]},
    })
    .get())

# Result: single data variable with a 'station' dimension, time-sliced to requested range.
```

## Code References

| Method | Link to Code | Purpose |
|--------|-------|---------|
| `__init__` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A__init__+path%3Abias_adjust_model_to_station.py&type=code) | Read configuration dict with defaults |
| `_preprocess_hdp` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_preprocess_hdp+path%3Abias_adjust_model_to_station.py&type=code) | Rename / unit-check / attribute the raw HDP station slice |
| `_load_station_data` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_load_station_data+path%3Abias_adjust_model_to_station.py&type=code) | Resolve station IDs against the HDP catalog, load HDP subset, return reference Dataset |
| `_bias_adjust_model_data` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_bias_adjust_model_data+path%3Abias_adjust_model_to_station.py&type=code) | Build QDM (`xclim`) train/adjust, vectorized across all stations at once |
| `_process_single_dataset` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_process_single_dataset+path%3Abias_adjust_model_to_station.py&type=code) | Load reference, run vectorized QDM across stations, return dataset with a `station` dimension |
| `_execute_dict` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_execute_dict+path%3Abias_adjust_model_to_station.py&type=code) | Recursive dict path |
| `execute` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3Aexecute+path%3Abias_adjust_model_to_station.py&type=code) | Dispatcher: dict / Dataset / DataArray |
| `update_context` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3Aupdate_context+path%3Abias_adjust_model_to_station.py&type=code) | Record stations and QDM parameters in `new_attrs` |
| `set_data_accessor` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3Aset_data_accessor+path%3Abias_adjust_model_to_station.py&type=code) | Receive `DataCatalog` reference (used by `_load_station_data`) |

> Earlier docs implied an early "activity_id == WRF" guard with line numbers in the 80–145 range. Those line numbers do not exist in the source — the file's first method (`__init__`) starts at line 148. The activity-id constraint is enforced by data availability rather than an explicit early-return check.

## See also

- [Processor index](index.md)
- [`climakitae/new_core/processors/bias_adjust_model_to_station.py`](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/bias_adjust_model_to_station.py)
- [How-To: bias adjustment](../howto/bias-adjustment.md)
