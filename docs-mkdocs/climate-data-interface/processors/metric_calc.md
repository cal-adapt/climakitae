# Processor: MetricCalc

**Registry key:** `metric_calc` &nbsp;|&nbsp; **Priority:** 7500 &nbsp;|&nbsp; **Category:** Analysis & Derived Variables

Reduce a dataset along one or more dimensions using a basic statistic (`min` / `max` / `mean` / `median` / `sum`), optionally compute percentiles alongside it, count threshold exceedances, or fit extreme-value distributions to estimate return periods. Basic metrics and percentiles can be configured independently for each variable in a multi-variable query. Threshold and return-period modes are limited to single-variable queries.

## Three calculation modes

`__init__` reads the value dict and chooses a mode at execute time based on which sub-config is present:

| Mode | Triggered by | Output |
|------|--------------|--------|
| **Basic / percentiles** | neither `thresholds` nor `one_in_x` | reduced Dataset/DataArray; single-variable naming is unchanged. For multi-variable queries, each percentile result is `<var>_percentiles` on its own `<var>_percentile` dimension; reductions retain the existing per-metric naming. |
| **Threshold exceedance** | `thresholds={...}` | counts of qualifying timesteps per period; single-variable queries only |
| **1-in-X extreme value** | `one_in_x={...}` | `return_values` or `return_periods` with `return_probabilities`, depending on the input; single-variable queries only |

> The earlier doc used the key `one_in_x_config`. The actual key is **`one_in_x`** (`__init__` calls `value.get("one_in_x", UNSET)`). Earlier doc also listed metrics like `hdd_cdd`, `heat_index`, `effective_temp`, `noaa_heat_index` — those live in `climakitae.tools.indices` / `derived_variables`, not in this processor. The supported `metric` values here are exactly `min`, `max`, `mean` (default), `median`, `sum`.

## Algorithm

```mermaid
flowchart TD
    Init([__init__]) --> ParseValue{which sub-config?}
    ParseValue -->|one_in_x| SetupOIX[ReturnPeriodFitter.__init__]
    ParseValue -->|thresholds| SetupTh[_setup_threshold_parameters]
    ParseValue -->|neither| Basic[Basic metric/percentiles only]

    SetupOIX --> Exec
    SetupTh --> Exec
    Basic --> Exec

    Exec([execute]) --> PickFn{Which fn?}
    PickFn -->|thresholds set| ThFn[_calculate_threshold_single]
    PickFn -->|one_in_x set| OIXFn[ReturnPeriodFitter.fit]
    PickFn -->|else| BasicFn[_calculate_metrics_single]

    ThFn --> Dispatch[Dispatch over result:<br/>Dataset/DataArray, dict, list, tuple]
    OIXFn --> Dispatch
    BasicFn --> Dispatch

    Dispatch --> UpdateCtx[update_context]
    UpdateCtx -->|one_in_x| DescribeOIX[ReturnPeriodFitter.describe]
    UpdateCtx -->|other modes| End([Output])
    DescribeOIX --> End

    click Init "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/metric_calc.py#L147" "__init__"
    click SetupOIX "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L57" "ReturnPeriodFitter.__init__"
    click SetupTh "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/metric_calc.py#L198" "_setup_threshold_parameters"
    click Exec "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/metric_calc.py#L241" "execute"
    click BasicFn "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/metric_calc.py#L320" "_calculate_metrics_single"
    click ThFn "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/metric_calc.py#L592" "_calculate_threshold_single"
    click OIXFn "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L171" "ReturnPeriodFitter.fit"
    click UpdateCtx "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/metric_calc.py#L675" "update_context"
    click DescribeOIX "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L138" "ReturnPeriodFitter.describe"
```

### Basic / percentiles flow

```mermaid
flowchart TD
    A([_calculate_metrics_single]) --> B[Resolve dim list;<br/>warn and skip if dim missing]
    B --> C{percentiles set?}
    C -->|Yes| D[Compute quantiles at percentiles/100;<br/>rename coord: quantile to percentile]
    C -->|No| E{percentiles_only?}
    D --> E
    E -->|Yes| F([Return percentile result])
    E -->|No| G[Reduce by self.metric:<br/>min / max / mean / median / sum]
    G --> H{Combine percentiles + metric?}
    H -->|Dataset + both| I[Rename vars: var_pN and var_metric]
    H -->|DataArray + both| J[concat along statistic dim]
    H -->|Single| K([Return as-is])
```

For multi-variable queries, shared basic settings apply to each selected variable.
Use `by_variable` to override settings for individual variables. When only
`by_variable` is supplied, variables omitted from it pass through unchanged.

```python
.processes({
    "metric_calc": {
        "percentiles_only": True,
        "by_variable": {
            "tasmax": {"percentiles": [5, 95]},
            "pr": {"percentiles": [50, 99]},
        },
    }
})
# Output: tasmax_percentiles(tasmax_percentile, ...),
#         pr_percentiles(pr_percentile, ...)
```

Reductions keep the existing metric output names, and string or one-element
selections keep single-variable formatting. `by_variable` may target only
selected variables, and `metric_calc` is not available for HDP. See the
[multi-variable design notes](https://github.com/cal-adapt/climakitae/blob/main/docs/design/multi-variable-queries.md) for why percentiles get per-variable
dimensions.

### Threshold flow (`_calculate_threshold_single`)

```mermaid
flowchart TD
    Start([_calculate_threshold_single]) --> Compare[Mask timesteps above or below threshold_value]
    Compare --> DurCheck{duration set?}
    DurCheck -->|Yes| Consec[Filter for consecutive runs<br/>of at least duration timesteps]
    DurCheck -->|No| Resamp
    Consec --> Resamp[Resample by period year or month;<br/>count qualifying timesteps]
    Resamp --> End([Output: count per period])

    click Start "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/metric_calc.py#L592" "_calculate_threshold_single"
```

`thresholds` config keys (validated in `_setup_threshold_parameters`):

| Key | Type | Default | Notes |
|-----|------|---------|-------|
| `threshold_value` | float | required | Comparison value (in data units). |
| `threshold_direction` | `"above"` / `"below"` | required | |
| `period` | `(int, str)` | `(1, "year")` | Aggregation period; unit must be `"year"` or `"month"`. |
| `duration` | optional | `UNSET` | Minimum consecutive timesteps qualifying as an event. |

Cannot be combined with `metric`, `percentiles`, or `one_in_x`.

### 1-in-X flow (`ReturnPeriodFitter.fit`)

Although the internal calculation supports iterating over Dataset variables,
query validation rejects this mode for multi-variable queries.

`MetricCalc` creates a `ReturnPeriodFitter` from the `one_in_x` settings and
calls `fit()` for each input dataset. The fitter manages bootstrap random
streams and worker selection. When fitting in parallel, worker processes receive
the fitter, not the processor or its data catalog.

```mermaid
flowchart TD
    Start([ReturnPeriodFitter.fit]) --> MultiVar{Dataset with\nmultiple variables?}
    MultiVar -->|Yes| Loop[Recurse once per variable;\nrename results with var prefix;\nxr.merge all]
    MultiVar -->|No| SimCheck{sim dim present?}
    Loop --> Done([Return merged Dataset])
    SimCheck -->|No| ErrSim[raise ValueError]
    SimCheck -->|Yes| MemCheck{Dask array size?}

    MemCheck -->|small| Load[Load into memory]
    MemCheck -->|medium or large| Keep[Keep as Dask]
    Load --> TimeCheck
    Keep --> TimeCheck

    TimeCheck{time dim present?} -->|No| DummyTime[add_dummy_time_to_wl\nset frequency attr]
    TimeCheck -->|Yes| FreqInfer[Infer frequency from\ntime delta if missing]
    DummyTime --> Preproc
    FreqInfer --> Preproc

    Preproc[_preprocess_variable_for_one_in_x] --> Vectorized

    Vectorized([_calculate_one_in_x_vectorized]) --> AdaptBatch[_calculate_adaptive_batch_size\nbased on array shape and memory]
    AdaptBatch --> SplitSims[Split sim indices into\nsequential batches]
    SplitSims --> BatchLoop[For each sim batch]

    BatchLoop --> SpatialCheck{many spatial\npoints?}
    SpatialCheck -->|Yes| SpatBatch[_fit_with_early_spatial_batching\n100 points at a time]
    SpatialCheck -->|No| BlockMax[_get_block_maxima_optimized\nextract block extrema]
    SpatBatch --> FitVec
    BlockMax --> FitVec[_fit_distributions_vectorized\nfit GEV / gamma / genpareto\nper pixel per sim]

    FitVec --> KSCheck{goodness_of_fit_test?}
    KSCheck -->|Yes| KS[KS test against the fitted distribution;\ncompute p_values]
    KSCheck -->|No| Assemble
    KS --> Assemble[Assemble estimates and\noptional diagnostics]
    Assemble --> GC[gc.collect after batch]
    GC --> BatchLoop

    BatchLoop -->|all batches done| Concat[xr.concat batch results\nalong sim dim]
    Concat --> End([Output: Dataset indexed by one_in_x])

    click Start "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L171" "ReturnPeriodFitter.fit"
    click Preproc "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L1328" "_preprocess_variable_for_one_in_x"
    click Vectorized "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L612" "_calculate_one_in_x_vectorized"
    click AdaptBatch "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L693" "_calculate_adaptive_batch_size"
    click SpatBatch "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L1200" "_fit_with_early_spatial_batching"
    click BlockMax "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_block_extremes.py#L42" "_get_block_maxima_optimized"
    click FitVec "https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L1032" "_fit_distributions_vectorized"
```

`one_in_x` settings (checked by query validation and read by `ReturnPeriodFitter`):

| Key | Type | Default | Notes |
|-----|------|---------|-------|
| `return_periods` | number, list, tuple, or NumPy array | one of these | Periods in years for which to estimate return values. |
| `return_values` | number, list, tuple, or NumPy array | one of these | Thresholds in the data units for which to estimate return periods and probabilities. |
| `distribution` | str | `"gev"` | `"gev"`, `"gamma"`, `"genpareto"`. |
| `extremes_type` | `"max"` / `"min"` | `"max"` | |
| `event_duration` | `(int, str)` | `(1, "day")` | Duration of the event, not of the block. Use `(1, "day")` for daily extremes or `(N, "hour")` with hourly data. |
| `grouped_duration` | `(int, "day")` | unset | Rolling window in days. Requires `event_duration=(1, "day")`. |
| `block_size` | int | `1` | Length of each block in years. |
| `check_ess` | bool | `True` | Check the effective sample size. |
| `goodness_of_fit_test` | bool | `True` | Run the Kolmogorov–Smirnov (KS) test against the fitted distribution. |
| `print_goodness_of_fit` | bool | `True` | |
| `variable_preprocessing` | dict | `{}` | Preprocessing config. |
| `alpha` | float in (0, 1) | unset | Enables bootstrap confidence intervals at the `1 - alpha` level (lower/upper limit outputs prefixed `conf_int_`). |
| `bootstrap_runs` | int | `100` | Bootstrap resamples per series. An interval is NaN when fewer than 90% of refits succeed. |
| `bootstrap_seed` | int or `None` | `None` | Set for reproducible intervals; results do not depend on `n_workers`. `np.random.seed` has no effect. |
| `n_workers` | int or `"auto"` | `"auto"` | Use `1` for serial fitting. `"auto"` uses multiple CPUs at 2,000 fits or more, up to the number of series. Count bootstrap refits only when `alpha` is set. |

Supply exactly one of `return_periods` or `return_values`:

- With `return_periods`, the dataset contains `return_values`. The `one_in_x` coordinate contains the requested periods in years.
- With `return_values`, the dataset contains `return_periods` and `return_probabilities`. The `one_in_x` coordinate contains the requested thresholds.

The dataset includes `p_values` only when `goodness_of_fit_test` is enabled.
Set `alpha` to include bootstrap confidence limits.

Block extraction omits the `duration`, `groupby`, and `grouped_duration`
attributes when their options are unset. This prevents NetCDF writes from
failing on the internal `UNSET` marker. The fitted dataset still records its
event duration in a separate `groupby` attribute.

## Top-level parameters (basic mode)

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `metric` | str | `"mean"` | `"min"`, `"max"`, `"mean"`, `"median"`, `"sum"`. |
| `percentiles` | list[float] | `UNSET` | Percentile values 0–100; single-variable output uses `percentile`, while multi-variable output uses a distinct `<var>_percentile` dimension per variable. |
| `percentiles_only` | bool | `False` | Skip the metric reduction. |
| `dim` (or `dims`) | str / list[str] | `"time"` | Dimensions to reduce over. Missing dimensions are filtered with a warning for single-variable data and rejected per target for multi-variable calculations. |
| `keepdims` | bool | `False` | (Reserved; passed through where supported.) |
| `skipna` | bool | `True` | Pass to underlying xarray reductions. |
| `by_variable` | dict[str, dict] | `UNSET` | Per-variable basic metric settings. Supports `metric`, `percentiles`, `percentiles_only`, `dim` / `dims`, and `skipna`. |

`thresholds` and `one_in_x` are rejected for multi-variable queries, including
when supplied inside a `by_variable` entry.

## Examples

### Basic mean + percentiles

```python
data = (ClimateData()
    .catalog("cadcat").activity_id("WRF").institution_id("UCLA")
    .variable_id("t2max").table_id("day").grid_label("d03")
    .processes({
        "time_slice": ("2015-01-01", "2015-12-31"),
        "metric_calc": {
            "metric": "mean",
            "percentiles": [10, 50, 90],
            "dim": "time",
        },
    })
    .get())
# Dataset variables: t2max_p10, t2max_p50, t2max_p90, t2max_mean
```

### Independent multi-variable percentiles

```python
data = (ClimateData()
    .catalog("cadcat").activity_id("LOCA2")
    .variable_id(["tasmax", "pr"]).table_id("day").grid_label("d03")
    .processes({
        "metric_calc": {
            "percentiles_only": True,
            "by_variable": {
                "tasmax": {"percentiles": [5, 95]},
                "pr": {"percentiles": [50, 99]},
            },
        }
    })
    .get())
# Dataset variables: tasmax_percentiles, pr_percentiles
# Dimensions include tasmax_percentile=[5, 95] and pr_percentile=[50, 99]
```

### Threshold exceedance (annual count of days above 35 °C, 3-day events)

```python
.processes({
    "metric_calc": {
        "thresholds": {
            "threshold_value": 35.0,
            "threshold_direction": "above",
            "period": (1, "year"),
            "duration": 3,
        }
    }
})
```

### Estimate return values from annual blocks

This example fits a distribution to annual maxima of daily extremes.
It returns estimates for the requested periods, including the 100-year return value.

```python
.processes({
    "metric_calc": {
        "one_in_x": {
            "return_periods": [2, 5, 10, 20, 50, 100],
            "distribution": "gev",
            "extremes_type": "max",
            "event_duration": (1, "day"),
            "block_size": 1,
        }
    }
})
```

## Code References

| Method | Link to Code | Purpose |
|--------|-------|---------|
| `__init__` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A__init__+path%3Ametric_calc.py&type=code) | Parse top-level + dispatch sub-config setup |
| `ReturnPeriodFitter.__init__` | [View on Github](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L57) | Validate periods/values, set distribution & defaults |
| `_setup_threshold_parameters` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_setup_threshold_parameters+path%3Ametric_calc.py&type=code) | Validate threshold dict, normalize period tuple |
| `execute` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3Aexecute+path%3Ametric_calc.py&type=code) | Pick `process_fn`, dispatch over result type |
| `_calculate_metrics_single` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_calculate_metrics_single+path%3Ametric_calc.py&type=code) | Quantile + min/max/mean/median/sum reductions |
| `_calculate_threshold_single` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3A_calculate_threshold_single+path%3Ametric_calc.py&type=code) | Threshold mask, optional duration filter, resample-sum |
| `ReturnPeriodFitter.fit` | [View on Github](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L171) | Drives 1-in-X analysis per simulation |
| `ReturnPeriodFitter.describe` | [View on GitHub](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L138) | Describe the calculation for dataset metadata |
| `_fit_return_variable_1d` | [View on GitHub](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L457) | Fit the distribution for one series |
| `_calculate_one_in_x_vectorized` | [View on GitHub](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L612) | Configure block extraction and run simulation batches |
| `_calculate_adaptive_batch_size` | [View on GitHub](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L693) | Select the simulation batch size |
| `_process_simulation_batch` | [View on GitHub](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L803) | Extract block extrema and fit one batch |
| `_fit_distributions_vectorized` | [View on GitHub](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L1032) | Fit distributions across the non-time dimensions |
| `_fit_with_early_spatial_batching` | [View on GitHub](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L1200) | Split large point collections before block extraction |
| `_preprocess_variable_for_one_in_x` | [View on GitHub](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/_one_in_x.py#L1328) | Apply user-supplied preprocessing |
| `update_context` | [View on Github](https://github.com/search?q=repo%3Acal-adapt%2Fclimakitae+symbol%3Aupdate_context+path%3Ametric_calc.py&type=code) | Tag `new_attrs` with computed metric metadata |

## See also

- [Processor index](index.md)
- [`climakitae/new_core/processors/metric_calc.py`](https://github.com/cal-adapt/climakitae/blob/main/climakitae/new_core/processors/metric_calc.py)
- For HDD/CDD, heat index, etc., see `climakitae.tools.indices` and `climakitae.tools.derived_variables` (separate modules, not invoked by `metric_calc`).
