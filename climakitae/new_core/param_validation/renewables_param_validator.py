"""Validator for renewable energy dataset parameters."""

from __future__ import annotations

import logging
from typing import Any, Dict

from climakitae.core.constants import CATALOG_REN_ENERGY_GEN, UNSET
from climakitae.new_core.data_access.data_access import DataCatalog
from climakitae.new_core.param_validation.abc_param_validation import (
    ParameterValidator,
    register_catalog_validator,
)

# Module logger
logger = logging.getLogger(__name__)


@register_catalog_validator(CATALOG_REN_ENERGY_GEN)
class RenewablesValidator(ParameterValidator):
    """Validator for renewable energy dataset parameters.

    Parameters
    ----------
    catalog : str
        path to the renewables dataset catalog

    """

    # Period covered by the data per (activity_id, institution_id, experiment_id).
    # Daily data starts a day before hourly data.
    available_dates = {
        ("WRF", "ERA", "historical"): ("1980-12-31", "2013-12-31"),
        ("WRF", "ERA", "historical", "1hr"): ("1981-01-01", "2013-12-31"),
        ("WRF", "ERA", "reanalysis"): ("1980-12-31", "2019-12-31"),
        ("WRF", "ERA", "reanalysis", "1hr"): ("1981-01-01", "2019-12-31"),
        ("WRF", "ERA", "ssp370"): ("2014-12-31", "2098-12-31"),
        ("WRF", "ERA", "ssp370", "1hr"): ("2015-01-01", "2098-12-31"),
    }

    def __init__(self, catalog: DataCatalog):
        """Initialize with  catalog of renewable energy datasets.

        Parameters
        ----------
        catalog : DataCatalog
            Catalog of datasets

        """
        super().__init__()
        self.all_catalog_keys = {
            "installation": UNSET,
            "activity_id": UNSET,
            "institution_id": UNSET,
            "source_id": UNSET,
            "experiment_id": UNSET,
            "table_id": UNSET,
            "grid_label": UNSET,
            "variable_id": UNSET,
        }
        self.catalog = catalog.renewables
        self.invalid_processors = []

        logger.debug("RenewablesValidator initialized for renewables catalog")

    def get_default_processors(self, query: Dict[str, Any]) -> Dict[str, Any]:
        """Get default processors for renewables catalog.

        Renewables data uses the same defaults as CADCAT since it's also
        climate model data.

        Parameters
        ----------
        query : Dict[str, Any]
            The current query containing user parameters

        Returns
        -------
        Dict[str, Any]
            Dictionary mapping processor names to their default configurations
        """
        defaults = super().get_default_processors(query)

        # Add default filtering for climate model data
        defaults["filter_unadjusted_models"] = "yes"

        # Drop leap days by default
        defaults["drop_leap_days"] = "yes"

        # Set default concatenation
        concat_dim = "time"

        # if experiment_id is a string, check if it contains "historical"
        experiment_id = query.get("experiment_id", UNSET)
        match experiment_id:
            case str():
                if (
                    "historical" in experiment_id.lower()
                    or "reanalysis" in experiment_id.lower()
                ):
                    # if it does, we can use "sim" as the default concat dimension
                    concat_dim = "sim"
            case list() | tuple():
                # if experiment_id is a list or tuple, check each element
                # if there are no elements with "ssp" in them then we use the sim approach
                if not any("ssp" in str(item).lower() for item in experiment_id):
                    concat_dim = "sim"

        defaults["concat"] = concat_dim
        return defaults

    def is_valid_query(self, query: Dict[str, Any]) -> Dict[str, Any] | None:
        """Catalog specific validation for the query.

        Rejects a time_slice that falls entirely outside the years available
        for the requested activity_id/experiment_id.

        Parameters
        ----------
        query : Dict[str, Any]
            The query to validate.

        Returns
        -------
        Dict[str, Any] | None
            The validated query if valid, None otherwise.
        """
        logger.debug("Validating renewables query: %s", query)
        if not self._check_time_slice_available(query, CATALOG_REN_ENERGY_GEN):
            return None
        result = super()._is_valid_query(query)
        logger.info("Renewables query validation result: %s", bool(result))
        return result
