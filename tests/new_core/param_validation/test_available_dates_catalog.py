"""Network-backed check that each catalog validator's available_dates matches its data.

``available_dates`` is a hand-written copy of the catalog's time ranges, used to
reject time slices that fall outside the data. When stores are added or
extended, the table can drift: valid queries get rejected, or out-of-range
queries get through and return no data. This test opens one store per
(activity_id, institution_id, experiment_id, table_id), plus one per model that
has its own entry, and fails if the data's first or last time differs from the
period ``available_dates`` gives it, or if an entry matches no store.
"""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
import xarray as xr

from climakitae.core.constants import (
    CATALOG_CADCAT,
    CATALOG_REN_ENERGY_GEN,
    CATALOG_SUP3RCC,
)
from climakitae.new_core.data_access.data_access import DataCatalog
from climakitae.new_core.param_validation.cadcat_param_validator import DataValidator
from climakitae.new_core.param_validation.renewables_param_validator import (
    RenewablesValidator,
)
from climakitae.new_core.param_validation.sup3rcc_param_validator import (
    Sup3rCCValidator,
)

_GROUP = ["activity_id", "institution_id", "experiment_id", "table_id"]

# Tables stamped once per period are compared at that resolution, e.g. monthly
# data covering through 2014-08-31 has its last stamp on 2014-08-01.
_RESOLUTION = {"mon": "M", "yrmax": "Y"}


def _stores_to_check(df: pd.DataFrame, validator) -> pd.DataFrame:
    """Pick one store per group, plus one per model with its own entry."""
    per_group = df.groupby(_GROUP).head(1)
    models = {key[4] for key in validator.available_dates if len(key) == 5}
    per_model = df[df["source_id"].isin(models)].groupby(_GROUP + ["source_id"]).head(1)
    return pd.concat([per_group, per_model]).drop_duplicates("path")


def _to_timestamp(value) -> pd.Timestamp:
    """Convert a numpy or cftime time value to a whole-day timestamp."""
    if hasattr(value, "isoformat"):  # cftime dates
        value = value.isoformat()
    return pd.Timestamp(value).normalize()


def _time_bounds(path: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the first and last time in a zarr store."""
    with xr.open_zarr(path, storage_options={"anon": True}) as ds:
        time = ds["time"].values
    return _to_timestamp(time[0]), _to_timestamp(time[-1])


@pytest.mark.advanced
@pytest.mark.parametrize(
    "catalog_name,validator",
    [
        (CATALOG_CADCAT, DataValidator),
        (CATALOG_REN_ENERGY_GEN, RenewablesValidator),
        (CATALOG_SUP3RCC, Sup3rCCValidator),
    ],
    ids=["cadcat", "renewables", "sup3rcc"],
)
def test_available_dates_cover_catalog_data(catalog_name, validator):
    """Every checked store's time range matches its available_dates period."""
    stores = _stores_to_check(DataCatalog()[catalog_name].df, validator)
    with ThreadPoolExecutor(max_workers=8) as pool:
        bounds = list(pool.map(_time_bounds, stores["path"]))

    problems = []
    used = set()
    for row, (first, last) in zip(stores.itertuples(), bounds):
        label = (
            f"{row.activity_id} {row.institution_id} {row.experiment_id} "
            f"{row.table_id} {row.source_id} ({row.path})"
        )
        data = f"{first.date()} to {last.date()}"
        period = validator._available_period(
            row.activity_id,
            [row.institution_id],
            [row.experiment_id],
            row.table_id,
            [row.source_id],
        )
        if period is None:
            problems.append(f"{label}: no available_dates entry; data covers {data}")
            continue
        used.update(
            key
            for key in validator.available_dates
            if key[:3] == (row.activity_id, row.institution_id, row.experiment_id)
            and key[3:4] in ((), (row.table_id,))
            and key[4:] in ((), (row.source_id,))
        )
        freq = _RESOLUTION.get(row.table_id, "D")
        if pd.Period(first, freq) != pd.Period(period[0], freq) or pd.Period(
            last, freq
        ) != pd.Period(period[1], freq):
            problems.append(
                f"{label}: data covers {data}, but available_dates gives "
                f"{period[0]} to {period[1]}"
            )
    problems.extend(
        f"{key}: available_dates entry matches no store in the catalog"
        for key in validator.available_dates
        if key not in used
    )

    assert not problems, (
        f"{validator.__name__}.available_dates no longer matches the "
        f"'{catalog_name}' catalog:\n" + "\n".join(problems)
    )
