"""
Unit tests for climakitae/new_core/param_validation/data_param_validator.py

This module contains comprehensive unit tests for the DataValidator class
that validates data catalog parameters for CADCAT catalog.
"""

import warnings
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from climakitae.core.constants import UNSET
from climakitae.new_core.param_validation.cadcat_param_validator import DataValidator

# Suppress known external warnings that are not relevant to our tests
warnings.filterwarnings(
    "ignore",
    message="The 'shapely.geos' module is deprecated",
    category=DeprecationWarning,
)
warnings.filterwarnings(
    "ignore", message="pkg_resources is deprecated", category=DeprecationWarning
)


class TestDataValidator:
    """Test class for DataValidator class."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create a mock DataCatalog
        self.mock_catalog = MagicMock()
        self.mock_catalog.data = MagicMock()

        # Create validator instance
        self.validator = DataValidator(self.mock_catalog)

    def test_init_successful(self):
        """Test successful initialization of DataValidator.

        Tests that DataValidator initializes correctly with proper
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
        assert self.validator.catalog == self.mock_catalog.data

    @pytest.mark.parametrize(
        "sources",
        ["FGOALS-g3", ["MIROC6", "FGOALS-g3"], ("CESM2", "CNRM-ESM2-1")],
    )
    @pytest.mark.parametrize("processes", [{}, {"filter_unadjusted_models": "yes"}])
    def test_explicit_unadjusted_sources_reject_query(self, sources, processes):
        """Reject explicit unadjusted selections instead of returning a subset."""
        query = {
            "activity_id": "WRF",
            "institution_id": "UCLA",
            "source_id": sources,
            "table_id": "1hr",
            "grid_label": "d03",
            "variable_id": "t2",
            "processes": processes,
        }
        with patch(
            "climakitae.new_core.param_validation.cadcat_param_validator.logger"
        ) as logger:
            result = self.validator.is_valid_query(query)

        assert result is None
        warning = logger.warning.call_args_list[0]
        assert ".processes({'filter_unadjusted_models': 'no'})" in warning.args[0]
        expected = [sources] if isinstance(sources, str) else list(sources)
        assert warning.args[1] == [source for source in expected if source != "MIROC6"]
        self.mock_catalog.data.search.assert_not_called()

    def test_is_valid_query_with_localize_check_failure(self):
        """Test is_valid_query when initial checks fail.

        Tests that is_valid_query returns None when
        _check_query_for_wrf_and_localize returns False.
        """
        query = {
            "processes": {"localize": {}},
            "activity_id": "LOCA2",  # Not WRF, should fail
            "variable_id": "tas",
        }

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.validator.is_valid_query(query)

            assert result is None
            # Implementation logs the warning twice (duplicate logger.warning call)
            assert len(w) == 2
            assert "Localize processor is not supported for LOCA2 datasets" in str(
                w[0].message
            )

    @pytest.mark.parametrize(
        "selection",
        [
            {
                "source_id": ["MIROC6", "FGOALS-g3"],
                "processes": {"filter_unadjusted_models": "no"},
            },
            {"source_id": "MIROC6"},
            {},
            {"activity_id": "LOCA2", "source_id": "FGOALS-g3"},
            {"source_id": "ERA5"},
        ],
    )
    def test_explicit_source_filter_compatible_queries(self, selection):
        """Preserve opt-out, corrected, unspecified, LOCA2 and reanalysis queries."""
        query = {"activity_id": "WRF", **selection}
        with patch(
            "climakitae.new_core.param_validation.cadcat_param_validator.logger"
        ) as logger:
            result = self.validator._check_explicit_unadjusted_sources(query)

        assert result is True
        logger.warning.assert_not_called()

    def test_check_query_for_wrf_and_localize_valid_no_localize(self):
        """Test _check_query_for_wrf_and_localize with no localize processor.

        Tests that queries without the localize processor return True.
        """
        query = {"variable_id": "tas", "activity_id": "LOCA2"}

        result = self.validator._check_query_for_wrf_and_localize(query)

        assert result is True

    def test_check_query_for_wrf_and_localize_valid_with_wrf_and_t2(self):
        """Test _check_query_for_wrf_and_localize with valid localize configuration.

        Tests that queries with localize processor, WRF activity_id, and t2 variable
        return True.
        """
        query = {
            "processes": {"localize": {}},
            "activity_id": "WRF",
            "variable_id": "t2",
        }

        result = self.validator._check_query_for_wrf_and_localize(query)

        assert result is True

    def test_check_query_for_wrf_and_localize_invalid_no_wrf(self):
        """Test _check_query_for_wrf_and_localize with localize but no WRF.

        Tests that queries with localize processor but without WRF activity_id
        return False and emit proper warning.
        """
        query = {
            "processes": {"localize": {}},
            "activity_id": "LOCA2",
            "variable_id": "t2",
        }

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.validator._check_query_for_wrf_and_localize(query)

            assert result is False
            assert len(w) == 1
            assert "Localize processor is not supported for LOCA2 datasets" in str(
                w[0].message
            )
            assert "Please specify '.activity_id(WRF)'" in str(w[0].message)

    def test_check_query_for_wrf_and_localize_invalid_wrong_variable(self):
        """Test _check_query_for_wrf_and_localize with localize and wrong variable.

        Tests that queries with localize processor and WRF but wrong variable_id
        return False and emit proper warning.
        """
        query = {
            "processes": {"localize": {}},
            "activity_id": "WRF",
            "variable_id": "tas",  # Wrong variable, should be t2
        }

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.validator._check_query_for_wrf_and_localize(query)

            assert result is False
            assert len(w) == 1
            assert (
                "Localize processor is not supported for any variable other than 't2'"
                in str(w[0].message)
            )
            assert "Please specify '.variable_id('t2')'" in str(w[0].message)

    def test_is_valid_query_calls_parent_when_checks_pass(self):
        """Test is_valid_query calls parent method when initial checks pass.

        Tests that is_valid_query calls the parent _is_valid_query method
        when all initial checks pass.
        """
        # Include all required keys: activity_id, institution_id, table_id, grid_label, variable_id
        query = {
            "activity_id": "WRF",
            "institution_id": "UCLA",
            "table_id": "1hr",
            "grid_label": "d03",
            "variable_id": "tas",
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

    def test_is_valid_query_rejects_partially_available_variables(self, caplog):
        """Reject a multi-variable query when one field is unavailable."""
        self.validator.catalog.df = pd.DataFrame(
            {
                "activity_id": ["LOCA2"],
                "table_id": ["day"],
                "grid_label": ["d03"],
                "variable_id": ["tasmax"],
            }
        )
        self.validator.catalog.search.return_value = MagicMock(__len__=lambda self: 1)
        query = {
            "activity_id": "LOCA2",
            "table_id": "day",
            "grid_label": "d03",
            "variable_id": ["tasmax", "pr"],
        }

        result = self.validator.is_valid_query(query)

        assert result is None
        assert "pr" in caplog.text
        assert "table_id=day" in caplog.text
        assert "grid_label=d03" in caplog.text

    def test_is_valid_query_rejects_variables_missing_under_constraints(self, caplog):
        """Reject a field that exists only at a different temporal resolution."""
        self.validator.catalog.df = pd.DataFrame(
            {
                "activity_id": ["LOCA2", "LOCA2"],
                "table_id": ["day", "mon"],
                "grid_label": ["d03", "d03"],
                "variable_id": ["tasmax", "pr"],
            }
        )
        self.validator.catalog.search.return_value = MagicMock(__len__=lambda self: 1)
        query = {
            "activity_id": "LOCA2",
            "table_id": "day",
            "grid_label": "d03",
            "variable_id": ["tasmax", "pr"],
        }

        result = self.validator.is_valid_query(query)

        assert result is None
        assert "pr" in caplog.text
        assert "table_id=day" in caplog.text

    def test_is_valid_query_rejects_variable_missing_for_selected_source(self, caplog):
        """Require every requested field within the selected source group."""
        self.validator.catalog.df = pd.DataFrame(
            {
                "activity_id": ["LOCA2", "LOCA2"],
                "source_id": ["model_a", "model_b"],
                "table_id": ["day", "day"],
                "grid_label": ["d03", "d03"],
                "variable_id": ["tasmax", "pr"],
            }
        )
        query = {
            "activity_id": "LOCA2",
            "source_id": ["model_a"],
            "table_id": "day",
            "grid_label": "d03",
            "variable_id": ["tasmax", "pr"],
        }

        result = self.validator.is_valid_query(query)

        assert result is None
        assert "pr" in caplog.text
        assert "source_id=['model_a']" in caplog.text
        self.validator.catalog.search.assert_not_called()

    def test_is_valid_query_rejects_multi_variable_search_without_matches(self):
        """Reject a multi-variable query when the constrained search is empty."""
        self.validator.catalog.df = pd.DataFrame(
            {
                "activity_id": ["LOCA2", "LOCA2"],
                "table_id": ["day", "day"],
                "grid_label": ["d03", "d03"],
                "variable_id": ["tasmax", "pr"],
            }
        )
        self.validator.catalog.search.return_value = MagicMock(__len__=lambda self: 0)
        query = {
            "activity_id": "LOCA2",
            "table_id": "day",
            "grid_label": "d03",
            "variable_id": ["tasmax", "pr"],
        }

        result = self.validator.is_valid_query(query)

        assert result is None

    def test_is_valid_query_plans_shared_derived_dependencies(self):
        """Plan unique catalog fields for multiple derived requests."""
        self.validator.catalog.df = pd.DataFrame(
            {
                "activity_id": ["WRF", "WRF"],
                "institution_id": ["UCLA", "UCLA"],
                "table_id": ["1hr", "1hr"],
                "grid_label": ["d03", "d03"],
                "variable_id": ["u10", "v10"],
            }
        )
        self.validator.catalog.search.return_value = MagicMock(__len__=lambda self: 2)
        query = {
            "activity_id": "WRF",
            "institution_id": "UCLA",
            "table_id": "1hr",
            "grid_label": "d03",
            "variable_id": ["wind_speed_10m", "wind_direction_10m"],
        }
        original_query = query.copy()

        result = self.validator.is_valid_query(query)

        assert result["variable_id"] == [
            "wind_speed_10m",
            "wind_direction_10m",
        ]
        assert result["_requested_variables"] == query["variable_id"]
        assert result["_derived_variables"] == query["variable_id"]
        assert result["_source_variables"] == ["u10", "v10"]
        assert result["_catalog_variable_ids"] == ["u10", "v10"]
        self.validator.catalog.search.assert_called_once_with(
            activity_id="WRF",
            institution_id="UCLA",
            table_id="1hr",
            grid_label="d03",
            variable_id=["u10", "v10"],
        )
        assert query == original_query

    @pytest.mark.parametrize("variable_id", ["wind_speed_10m", ["wind_speed_10m"]])
    def test_is_valid_query_plans_single_derived_variable(self, variable_id):
        """Plan dependency retrieval for one derived variable."""
        self.validator.catalog.df = pd.DataFrame(
            {
                "activity_id": ["WRF", "WRF"],
                "institution_id": ["UCLA", "UCLA"],
                "table_id": ["1hr", "1hr"],
                "grid_label": ["d03", "d03"],
                "variable_id": ["u10", "v10"],
            }
        )
        self.validator.catalog.search.return_value = MagicMock(__len__=lambda self: 2)
        query = {
            "activity_id": "WRF",
            "institution_id": "UCLA",
            "table_id": "1hr",
            "grid_label": "d03",
            "variable_id": variable_id,
        }

        result = self.validator.is_valid_query(query)

        assert result["variable_id"] == variable_id
        assert result["_multi_variable_query"] is True
        assert result["_requested_variables"] == ["wind_speed_10m"]
        assert result["_derived_variables"] == ["wind_speed_10m"]
        assert result["_catalog_variable_ids"] == ["u10", "v10"]
        assert self.validator.catalog.search.call_args.kwargs["variable_id"] == [
            "u10",
            "v10",
        ]

    def test_is_valid_query_does_not_plan_single_native_variable(self):
        """Keep the existing path for one native variable."""
        self.validator.catalog.df = pd.DataFrame(
            {
                "activity_id": ["WRF"],
                "institution_id": ["UCLA"],
                "table_id": ["1hr"],
                "grid_label": ["d03"],
                "variable_id": ["u10"],
            }
        )
        self.validator.catalog.search.return_value = MagicMock(__len__=lambda self: 1)
        query = {
            "activity_id": "WRF",
            "institution_id": "UCLA",
            "table_id": "1hr",
            "grid_label": "d03",
            "variable_id": "u10",
        }

        result = self.validator.is_valid_query(query)

        assert "_multi_variable_query" not in result
        assert self.validator.catalog.search.call_args.kwargs["variable_id"] == "u10"

    def test_is_valid_query_rejects_missing_derived_dependencies_under_constraints(
        self, caplog
    ):
        """Reject derived outputs when a required source is missing at the resolution."""
        self.validator.catalog.df = pd.DataFrame(
            {
                "activity_id": ["WRF", "WRF"],
                "institution_id": ["UCLA", "UCLA"],
                "table_id": ["1hr", "day"],
                "grid_label": ["d03", "d03"],
                "variable_id": ["u10", "v10"],
            }
        )
        query = {
            "activity_id": "WRF",
            "institution_id": "UCLA",
            "table_id": "1hr",
            "grid_label": "d03",
            "variable_id": ["wind_speed_10m", "wind_direction_10m"],
        }

        result = self.validator.is_valid_query(query)

        assert result is None
        assert "v10" in caplog.text
        assert "table_id=1hr" in caplog.text
        self.validator.catalog.search.assert_not_called()

    def test_is_valid_query_retains_explicit_sources_with_derived_requests(self):
        """Keep explicitly requested source fields in the retrieval plan."""
        self.validator.catalog.df = pd.DataFrame(
            {
                "activity_id": ["WRF", "WRF", "WRF"],
                "institution_id": ["UCLA", "UCLA", "UCLA"],
                "table_id": ["1hr", "1hr", "1hr"],
                "grid_label": ["d03", "d03", "d03"],
                "variable_id": ["u10", "v10", "pr"],
            }
        )
        self.validator.catalog.search.return_value = MagicMock(__len__=lambda self: 3)
        query = {
            "activity_id": "WRF",
            "institution_id": "UCLA",
            "table_id": "1hr",
            "grid_label": "d03",
            "variable_id": ["u10", "wind_speed_10m", "pr"],
        }

        result = self.validator.is_valid_query(query)

        assert result["variable_id"] == ["u10", "wind_speed_10m", "pr"]
        assert result["_requested_variables"] == ["u10", "wind_speed_10m", "pr"]
        assert result["_catalog_variable_ids"] == ["u10", "v10", "pr"]
        assert result["_source_variables"] == ["u10", "v10"]
        self.validator.catalog.search.assert_called_once_with(
            activity_id="WRF",
            institution_id="UCLA",
            table_id="1hr",
            grid_label="d03",
            variable_id=["u10", "v10", "pr"],
        )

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
        assert defaults["filter_unadjusted_models"] == "yes"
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
        assert defaults["filter_unadjusted_models"] == "yes"
        assert defaults["concat"] == "sim"  # Changes to sim for historical

    def test_default_processors_with_ssp_experiment_id(self):
        """Test get_default_processors with SSP experiment_id.

        Tests that concat dimension remains 'time' for SSP scenarios.
        """
        query = {"experiment_id": "ssp370"}
        defaults = self.validator.get_default_processors(query)

        # Check universal defaults
        assert defaults["update_attributes"] is UNSET

        # Check catalog-specific defaults
        assert defaults["filter_unadjusted_models"] == "yes"
        assert defaults["concat"] == "time"  # Stays time for SSP

    def test_default_processors_with_ssp_concat_to_historical(self):
        """Test get_default_processors to confirm historical is appended to ssp.

        Tests that concat is 'time' when experiment_id includes SSP scenarios.
        """
        query = {"experiment_id": ["historical", "ssp370"]}
        defaults = self.validator.get_default_processors(query)

        # Check universal defaults
        assert defaults["update_attributes"] is UNSET

        # Check catalog-specific defaults
        assert defaults["filter_unadjusted_models"] == "yes"
        assert defaults["concat"] == "time"  # Stays time for SSP


class TestDataValidatorTimeSlice:
    """Tests for time_slice availability checks in the cadcat validator."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_catalog = MagicMock()
        mock_catalog.data = MagicMock()
        self.validator = DataValidator(mock_catalog)

    @staticmethod
    def _query(
        time_slice,
        activity_id="WRF",
        experiment_id="historical",
        table_id=None,
        institution_id="UCLA",
    ):
        if table_id is None:
            table_id = "1hr" if activity_id == "WRF" else "day"
        query = {
            "activity_id": activity_id,
            "institution_id": institution_id,
            "experiment_id": [experiment_id],
            "table_id": table_id,
            "grid_label": "d03",
            "variable_id": "t2",
            "processes": {"time_slice": time_slice},
        }
        if activity_id != "WRF":
            query.pop("institution_id")
        return query

    @pytest.mark.parametrize(
        "activity_id,experiment_id,time_slice",
        [
            ("WRF", "historical", (1902, 1904)),
            ("WRF", "historical", (2050, 2060)),
            ("WRF", "reanalysis", (2030, 2040)),
            ("WRF", "ssp370", (1990, 2000)),
            ("LOCA2", "historical", (1902, 1904)),
            ("LOCA2", "ssp245", (1990, 2000)),
        ],
    )
    def test_out_of_range_rejected_before_catalog_search(
        self, activity_id, experiment_id, time_slice
    ):
        """An out-of-range time_slice is rejected without searching the catalog."""
        with patch(
            "climakitae.new_core.param_validation.abc_param_validation.ParameterValidator._is_valid_query"
        ) as mock_parent:
            result = self.validator.is_valid_query(
                self._query(time_slice, activity_id, experiment_id)
            )
        assert result is None
        mock_parent.assert_not_called()

    @pytest.mark.parametrize(
        "activity_id,experiment_id,time_slice",
        [
            ("WRF", "historical", (2000, 2003)),
            ("WRF", "reanalysis", (2015, 2020)),
            ("WRF", "ssp370", (2050, 2060)),
            ("LOCA2", "historical", (1950, 1960)),
            ("LOCA2", "ssp585", (2090, 2100)),
        ],
    )
    def test_in_range_passes_to_catalog_search(
        self, activity_id, experiment_id, time_slice
    ):
        """An in-range time_slice proceeds to the catalog search."""
        with patch(
            "climakitae.new_core.param_validation.abc_param_validation.ParameterValidator._is_valid_query",
            return_value={"ok": True},
        ) as mock_parent:
            result = self.validator.is_valid_query(
                self._query(time_slice, activity_id, experiment_id)
            )
        assert result == {"ok": True}
        mock_parent.assert_called_once()

    @pytest.mark.parametrize(
        "institution_id,table_id,expected",
        [
            ("UCLA", "1hr", None),
            ("UCLA", "day", None),
            ("UCSD", "day", {"ok": True}),
        ],
        ids=["ucla_hourly", "ucla_daily", "ucsd_daily"],
    )
    def test_last_months_depend_on_institution(
        self, institution_id, table_id, expected
    ):
        """WRF historical from UCLA ends 2014-08-31; UCSD runs to 2014-12-31."""
        with patch(
            "climakitae.new_core.param_validation.abc_param_validation.ParameterValidator._is_valid_query",
            return_value={"ok": True},
        ):
            result = self.validator.is_valid_query(
                self._query(
                    ("2014-09-01", "2014-12-31"),
                    table_id=table_id,
                    institution_id=institution_id,
                )
            )
        assert result == expected
