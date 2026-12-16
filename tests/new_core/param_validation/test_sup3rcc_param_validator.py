"""
Unit tests for climakitae/new_core/param_validation/data_param_validator.py

This module contains comprehensive unit tests for the Sup3rCCValidator class
that validates data catalog parameters for CADCAT catalog.
"""

import warnings
from unittest.mock import MagicMock, patch

import pytest

from climakitae.core.constants import UNSET
from climakitae.new_core.param_validation.sup3rcc_param_validator import (
    Sup3rCCValidator,
)

# Suppress known external warnings that are not relevant to our tests
warnings.filterwarnings(
    "ignore",
    message="The 'shapely.geos' module is deprecated",
    category=DeprecationWarning,
)
warnings.filterwarnings(
    "ignore", message="pkg_resources is deprecated", category=DeprecationWarning
)


class TestSup3rCCValidator:
    """Test class for Sup3rCCValidator class."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create a mock DataCatalog
        mock_catalog = MagicMock()
        mock_sup3r_catalog = MagicMock()
        mock_catalog.sup3rcc = mock_sup3r_catalog

        # Create validator instance
        self.mock_catalog = mock_catalog
        self.validator = Sup3rCCValidator(mock_catalog)

    def test_init_successful(self):
        """Test successful initialization of Sup3rCCValidator.

        Tests that Sup3rCCValidator initializes correctly with proper
        all_catalog_keys and catalog assignment.
        """
        expected_keys = {
            "activity_id": UNSET,
            "institution_id": UNSET,
            "source_id": UNSET,
            "experiment_id": UNSET,
            "table_id": UNSET,
            "grid_label": UNSET,
            "variable_id": UNSET,
        }

        assert self.validator.all_catalog_keys == expected_keys
        assert self.validator.catalog == self.mock_catalog.sup3rcc

    def test_is_valid_query_calls_parent_when_checks_pass(self):
        """Test is_valid_query calls parent method when initial checks pass.

        Tests that is_valid_query calls the parent _is_valid_query method
        when all initial checks pass.
        """
        # Include all required keys: activity_id, institution_id, table_id, grid_label, variable_id
        query = {
            "activity_id": "Sup3rCC",
            "institution_id": "NLR",
            "table_id": "1hr",
            "grid_label": "conus4km",
            "variable_id": "t2",
        }  # No localize processor, should pass initial checks
        expected_result = query.copy()

        # Mock the parent class _is_valid_query method
        with patch(
            "climakitae.new_core.param_validation.abc_param_validation.ParameterValidator._is_valid_query",
            return_value=expected_result,
        ) as mock_parent:
            result = self.validator.is_valid_query(query)

            # Should call parent method once and return its result
            mock_parent.assert_called_once_with(query)
            assert result == expected_result

    def test_is_valid_query_defaults_activity_and_grid(self):
        """Test omitted activity and grid values receive Sup3rCC defaults."""
        query = {
            "table_id": "1hr",
            "variable_id": "t2",
        }
        expected_result = {
            **query,
            "activity_id": "Sup3rCC",
            "grid_label": "conus4km",
        }

        with patch(
            "climakitae.new_core.param_validation.abc_param_validation.ParameterValidator._is_valid_query",
            return_value=expected_result,
        ) as mock_parent:
            result = self.validator.is_valid_query(query)

        mock_parent.assert_called_once_with(expected_result)
        assert result == expected_result

    def test_is_valid_query_rejects_incompatible_activity(self):
        """Test an explicitly incompatible activity is rejected."""
        query = {
            "activity_id": "WRF",
            "table_id": "1hr",
            "grid_label": "conus4km",
            "variable_id": "t2",
        }

        assert self.validator.is_valid_query(query) is None

    def test_is_valid_query_allows_future_grid_values(self):
        """Test explicit grid values are passed to catalog validation."""
        query = {
            "activity_id": "Sup3rCC",
            "table_id": "1hr",
            "grid_label": "future-grid",
            "variable_id": "t2",
        }

        with patch(
            "climakitae.new_core.param_validation.abc_param_validation.ParameterValidator._is_valid_query",
            return_value=query,
        ) as mock_parent:
            result = self.validator.is_valid_query(query)

        mock_parent.assert_called_once_with(query)
        assert result == query

    def test_is_valid_query_rejects_unsupported_processors(self):
        """Test Sup3rCC rejects processors requiring unavailable metadata."""
        query = {
            "activity_id": "Sup3rCC",
            "table_id": "1hr",
            "grid_label": "conus4km",
            "variable_id": "t2",
            "processes": {"warming_level": {"warming_levels": [2.0]}},
        }

        assert self.validator.is_valid_query(query) is None

    def test_multi_variable_query_still_rejects_unsupported_catalog_processor(self):
        """Do not bypass the Sup3rCC processor gate for multiple variables."""
        query = {
            "activity_id": "Sup3rCC",
            "table_id": "1hr",
            "grid_label": "conus4km",
            "variable_id": ["t2", "wind_speed_10m"],
            "processes": {"warming_level": {"warming_levels": [2.0]}},
        }

        with patch(
            "climakitae.new_core.param_validation.sup3rcc_param_validator.logger"
        ) as logger:
            result = self.validator.is_valid_query(query)

        assert result is None
        logger.warning.assert_called_once()
        self.mock_catalog.sup3rcc.search.assert_not_called()

    def test_is_valid_query_allows_supported_concat_processor(self):
        """Test Sup3rCC allows the registered concat processor."""
        query = {
            "activity_id": "Sup3rCC",
            "table_id": "1hr",
            "grid_label": "conus4km",
            "variable_id": "t2",
            "processes": {"concat": "time"},
        }

        with patch(
            "climakitae.new_core.param_validation.abc_param_validation.ParameterValidator._is_valid_query",
            return_value=query,
        ) as mock_parent:
            result = self.validator.is_valid_query(query)

        mock_parent.assert_called_once_with(query)
        assert result == query

    def test_default_processors_with_empty_query(self):
        """Test get_default_processors with empty query.

        Tests that get_default_processors returns the correct defaults for CADCAT
        with no experiment_id specified.
        """
        query = {}
        defaults = self.validator.get_default_processors(query)

        # Check universal defaults from parent class
        assert defaults["update_attributes"] is UNSET

        # Check catalog-specific defaults
        assert defaults["drop_leap_days"] == "yes"
        assert defaults["concat"] == "time"  # Default when no experiment_id

    def test_default_processors_with_historical_experiment_id(self):
        """Test get_default_processors with historical experiment_id.

        Tests that concat dimension is set to 'sim' for historical data.
        """
        query = {"experiment_id": "historical"}
        defaults = self.validator.get_default_processors(query)

        # Check universal defaults
        assert defaults["update_attributes"] is UNSET

        # Check catalog-specific defaults
        assert defaults["drop_leap_days"] == "yes"
        assert defaults["concat"] == "sim"  # Changes to sim for historical

    def test_default_processors_with_ssp_experiment_id(self):
        """Test get_default_processors with SSP experiment_id.

        Tests that concat dimension remains 'time' for SSP scenarios.
        """
        query = {"experiment_id": "ssp245"}
        defaults = self.validator.get_default_processors(query)

        # Check universal defaults
        assert defaults["update_attributes"] is UNSET

        # Check catalog-specific defaults
        assert defaults["drop_leap_days"] == "yes"
        assert defaults["concat"] == "time"  # Stays time for SSP

    def test_default_processors_with_ssp_concat_to_historical(self):
        """Test get_default_processors to confirm historical is appended to ssp.

        Tests that concat is 'time' when experiment_id includes SSP scenarios.
        """
        query = {"experiment_id": ["historical", "ssp245"]}
        defaults = self.validator.get_default_processors(query)

        # Check universal defaults
        assert defaults["update_attributes"] is UNSET

        # Check catalog-specific defaults
        assert defaults["drop_leap_days"] == "yes"
        assert defaults["concat"] == "time"  # Stays time for SSP


class TestSup3rCCValidatorTimeSlice:
    """Tests for time_slice availability checks in the Sup3rCC validator."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_catalog = MagicMock()
        mock_catalog.sup3rcc = MagicMock()
        self.validator = Sup3rCCValidator(mock_catalog)

    @staticmethod
    def _query(time_slice, experiment_id="historical", table_id="1hr", source_id=None):
        # activity_id omitted: the validator fills in "Sup3rCC"
        query = {
            "experiment_id": [experiment_id],
            "table_id": table_id,
            "variable_id": "tas",
            "processes": {"time_slice": time_slice},
        }
        if source_id is not None:
            query["source_id"] = source_id
        return query

    @pytest.mark.parametrize(
        "experiment_id,time_slice",
        [("historical", (1980, 1999)), ("ssp245", (2000, 2010))],
    )
    def test_out_of_range_rejected(self, experiment_id, time_slice):
        """An out-of-range time_slice is rejected before the catalog search."""
        with patch(
            "climakitae.new_core.param_validation.abc_param_validation.ParameterValidator._is_valid_query"
        ) as mock_parent:
            assert (
                self.validator.is_valid_query(self._query(time_slice, experiment_id))
                is None
            )
        mock_parent.assert_not_called()

    @pytest.mark.parametrize(
        "experiment_id,time_slice",
        [("historical", (2000, 2014)), ("ssp245", (2050, 2060))],
    )
    def test_in_range_passes(self, experiment_id, time_slice):
        """An in-range time_slice proceeds to the catalog search."""
        with patch(
            "climakitae.new_core.param_validation.abc_param_validation.ParameterValidator._is_valid_query",
            return_value={"ok": True},
        ):
            assert self.validator.is_valid_query(
                self._query(time_slice, experiment_id)
            ) == {"ok": True}

    @pytest.mark.parametrize(
        "table_id,source_id,expected",
        [
            ("1hr", "TaiESM1", {"ok": True}),
            ("1hr", "GFDL-CM4", None),
            ("1hr", ["GFDL-CM4", "TaiESM1"], {"ok": True}),
            ("1hr", None, {"ok": True}),
            ("day", "TaiESM1", None),
            ("day", None, None),
        ],
        ids=["taiesm1", "gfdl", "both", "no_source", "taiesm1_day", "day"],
    )
    def test_ssp245_after_2059_depends_on_model(self, table_id, source_id, expected):
        """Only TaiESM1 hourly ssp245 data runs past 2059."""
        with patch(
            "climakitae.new_core.param_validation.abc_param_validation.ParameterValidator._is_valid_query",
            return_value={"ok": True},
        ):
            result = self.validator.is_valid_query(
                self._query((2060, 2070), "ssp245", table_id, source_id)
            )
        assert result == expected
