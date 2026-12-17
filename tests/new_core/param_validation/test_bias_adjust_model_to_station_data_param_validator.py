"""
Unit tests for climakitae/new_core/param_validation/bias_adjust_model_to_station_param_validator.py

This module contains comprehensive unit tests for the BiasAdjustModelToStation processor
parameter validation functionality.
"""

import logging
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from climakitae.core.constants import UNSET
from climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator import (
    _get_airport_code_lookup_table,
    _get_station_metadata,
    _validate_catalog_requirement,
    _validate_downscaling_method_requirement,
    _validate_group,
    _validate_historical_slice,
    _validate_historical_slice_experiment_id_compatibility,
    _validate_institution_id_requirement,
    _validate_kind,
    _validate_nquantiles,
    _validate_resolution_requirement,
    _validate_scenario_resolution_compatibility,
    _validate_stations,
    _validate_timescale_requirement,
    _validate_variable_compatibility,
    _validate_window,
    validate_bias_adjustment_station_data_param,
)


@pytest.fixture
def mock_station_metadata():
    """Fixture providing mock HDP catalog dataframe."""
    return pd.DataFrame(
        {
            "network_id": ["ASOSAWOS", "ASOSAWOS", "ASOSAWOS", "SNOTEL"],
            "station_id": [
                "ASOSAWOS_72483023225",
                "ASOSAWOS_72494023234",
                "ASOSAWOS_72273003124",
                "SNOTEL_1000",
            ],
        }
    )


@pytest.fixture
def valid_query():
    """Fixture providing a valid query dictionary for cross-validation."""
    return {
        "catalog": "cadcat",
        "variable_id": "t2",
        "table_id": "1hr",
        "activity_id": "WRF",
        "grid_label": "d02",
        "experiment_id": "ssp370",
        "institution_id": "UCLA",
    }


class TestValidateBiasAdjustStationDataParam:
    """Test class for validate_bias_adjustment_station_data_param function."""

    def setup_method(self):
        """Set up test fixtures for each test method."""
        self.mock_station_metadata = pd.DataFrame(
            {
                "network_id": ["ASOSAWOS", "ASOSAWOS"],
                "station_id": ["ASOSAWOS_72483023225", "ASOSAWOS_72494023234"],
            }
        )

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    def test_valid_minimal_parameters(self, mock_get_metadata, valid_query):
        """Test validation with minimal valid parameters."""
        mock_get_metadata.return_value = self.mock_station_metadata

        value = {"stations": ["ASOSAWOS_72483023225"]}
        result = validate_bias_adjustment_station_data_param(value, query=valid_query)

        assert result is True

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    def test_valid_full_parameters(self, mock_get_metadata, valid_query):
        """Test validation with all optional parameters."""
        mock_get_metadata.return_value = self.mock_station_metadata

        value = {
            "stations": ["ASOSAWOS_72483023225"],
            "historical_slice": {"time": (1990, 2019)},
            "window": 2160,
            "nquantiles": 20,
            "group": "time.dayofyear",
            "kind": "+",
        }
        result = validate_bias_adjustment_station_data_param(value, query=valid_query)

        assert result is True

    @pytest.mark.parametrize(
        "value",
        [
            None,
            UNSET,
        ],
        ids=["none_value", "unset_value"],
    )
    def test_none_or_unset_value(self, value, valid_query):
        """Test validation with None or UNSET values."""
        with pytest.warns(
            UserWarning, match="Station bias adjustment parameters cannot be None"
        ):
            result = validate_bias_adjustment_station_data_param(
                value, query=valid_query
            )
        assert result is False

    @pytest.mark.parametrize(
        "value",
        [
            ["KSAC"],
            "KSAC",
            123,
            ("KSAC",),
        ],
        ids=["list", "string", "integer", "tuple"],
    )
    def test_invalid_type_not_dict(self, value, valid_query):
        """Test validation with non-dictionary input types."""
        with pytest.warns(UserWarning, match="must be a dictionary"):
            result = validate_bias_adjustment_station_data_param(
                value, query=valid_query
            )
        assert result is False

    def test_missing_required_stations_key(self, valid_query):
        """Test validation with missing 'stations' key."""
        value = {"window": 2160}
        with pytest.warns(UserWarning, match="Missing required parameter"):
            result = validate_bias_adjustment_station_data_param(
                value, query=valid_query
            )
        assert result is False

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._validate_stations"
    )
    def test_invalid_station_validation_fails(
        self, mock_validate_stations, valid_query
    ):
        """Test that station validation failure propagates."""
        mock_validate_stations.return_value = False

        value = {"stations": ["InvalidStation"]}
        result = validate_bias_adjustment_station_data_param(value, query=valid_query)

        assert result is False

    def test_query_none_returns_false(self):
        """Test that missing query returns False without calling station validation."""
        value = {"stations": ["KSAC"]}
        result = validate_bias_adjustment_station_data_param(value, query=None)
        assert result is False

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._validate_stations"
    )
    def test_clip_in_query_rejected(self, mock_validate_stations, valid_query):
        """Test that clip with bias adjustment is rejected before station lookup."""
        value = {"stations": ["KSAC"]}
        query = {
            **valid_query,
            "processes": {
                "clip": (38.5068, -121.4950),
                "bias_adjust_model_to_station": value,
            },
        }
        with pytest.warns(UserWarning, match="cannot be combined with 'clip'"):
            result = validate_bias_adjustment_station_data_param(value, query=query)
        assert result is False
        mock_validate_stations.assert_not_called()


class TestValidateStations:
    """Test class for _validate_stations function."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_station_metadata = pd.DataFrame(
            {
                "network_id": [
                    "ASOSAWOS",
                    "ASOSAWOS",
                    "ASOSAWOS",
                    "SNOTEL",
                    "VALLEYWATER",
                ],
                "station_id": [
                    "ASOSAWOS_72483023225",
                    "ASOSAWOS_72494023234",
                    "ASOSAWOS_72273003124",
                    "SNOTEL_1000",
                    "VALLEYWATER_BLB",
                ],
            }
        )

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    @pytest.mark.parametrize(
        "stations",
        [
            ["ASOSAWOS_72483023225"],
            ["ASOSAWOS_72483023225", "ASOSAWOS_72494023234"],
            ["ASOSAWOS_72483023225", "ASOSAWOS_72494023234", "ASOSAWOS_72273003124"],
        ],
        ids=[
            "single_bare_id",
            "multiple_ids",
            "three_stations",
        ],
    )
    def test_valid_stations(self, mock_get_metadata, stations):
        """Test validation with valid HDP station identifiers."""
        mock_get_metadata.return_value = self.mock_station_metadata

        result = _validate_stations(stations)
        assert result is True

    @pytest.mark.parametrize(
        "stations,error_match",
        [
            ("ASOSAWOS_72483023225", "'stations' must be a list"),
            ({"ASOSAWOS_72483023225"}, "'stations' must be a list"),
            (123, "'stations' must be a list"),
        ],
        ids=["string", "set", "integer"],
    )
    def test_invalid_type_not_list(self, stations, error_match):
        """Test validation with non-list input types."""
        with pytest.warns(UserWarning, match=error_match):
            result = _validate_stations(stations)
        assert result is False

    def test_invalid_empty_list(self):
        """Test validation with empty station list."""
        with pytest.warns(UserWarning, match="Station list cannot be empty"):
            result = _validate_stations([])
        assert result is False

    @pytest.mark.parametrize(
        "stations",
        [
            ["ASOSAWOS_72483023225", 123],
            [123, "ASOSAWOS_72494023234"],
            ["ASOSAWOS_72483023225", None, "ASOSAWOS_72494023234"],
        ],
        ids=["string_and_int", "int_first", "with_none"],
    )
    def test_invalid_non_string_elements(self, stations):
        """Test validation with non-string elements in list."""
        with pytest.warns(UserWarning, match="All station names must be strings"):
            result = _validate_stations(stations)
        assert result is False

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    def test_invalid_station_not_found(self, mock_get_metadata):
        """Test validation with invalid station identifier."""
        mock_get_metadata.return_value = self.mock_station_metadata

        with pytest.warns(UserWarning, match="were not found"):
            result = _validate_stations(["INVALIDSTATION"])
        assert result is False

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    def test_valid_multiple_networks(self, mock_get_metadata):
        """Test validation succeeds when stations span more than one network."""
        mock_get_metadata.return_value = self.mock_station_metadata

        result = _validate_stations(["ASOSAWOS_72483023225", "SNOTEL_1000"])
        assert result is True

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    def test_invalid_no_tas_network(self, mock_get_metadata):
        """Test validation fails for a network that doesn't provide tas."""
        mock_get_metadata.return_value = self.mock_station_metadata

        with pytest.warns(UserWarning, match="do not provide 'tas'"):
            result = _validate_stations(["VALLEYWATER_BLB"], {"variable_id": "t2"})
        assert result is False

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    def test_invalid_no_tdps_network(self, mock_get_metadata):
        """Test validation fails for a network that doesn't provide tdps."""
        mock_get_metadata.return_value = self.mock_station_metadata

        with pytest.warns(UserWarning, match="do not provide 'tdps'"):
            result = _validate_stations(["SNOTEL_1000"], {"variable_id": "dew_point"})
        assert result is False

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    def test_valid_network_variable_compatible(self, mock_get_metadata):
        """Test validation succeeds when the network provides the requested variable."""
        mock_get_metadata.return_value = self.mock_station_metadata

        assert (
            _validate_stations(["ASOSAWOS_72483023225"], {"variable_id": "t2"}) is True
        )
        assert (
            _validate_stations(["ASOSAWOS_72483023225"], {"variable_id": "dew_point"})
            is True
        )

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    def test_invalid_mixed_network_one_incompatible(self, mock_get_metadata):
        """Test validation fails if any resolved network lacks the variable."""
        mock_get_metadata.return_value = self.mock_station_metadata

        with pytest.warns(UserWarning, match="do not provide 'tas'"):
            result = _validate_stations(
                ["ASOSAWOS_72483023225", "VALLEYWATER_BLB"], {"variable_id": "t2"}
            )
        assert result is False

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    def test_valid_no_query_skips_network_variable_check(self, mock_get_metadata):
        """Test that omitting query skips the network/variable compatibility check."""
        mock_get_metadata.return_value = self.mock_station_metadata

        assert _validate_stations(["VALLEYWATER_BLB"]) is True
        assert _validate_stations(["VALLEYWATER_BLB"], {}) is True

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_airport_code_lookup_table"
    )
    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    def test_valid_airport_code_translated(
        self, mock_get_metadata, mock_get_legacy_metadata
    ):
        """Test that a legacy airport code is translated and validated."""
        mock_get_metadata.return_value = pd.DataFrame(
            {
                "network_id": ["ASOSAWOS"],
                "station_id": ["ASOSAWOS_72483023225"],
            }
        )
        mock_get_legacy_metadata.return_value = pd.DataFrame(
            {
                "ID": ["KSAC"],
                "station": ["Sacramento (KSAC)"],
                "station id": [72483023225],
            }
        )

        result = _validate_stations(["KSAC"])
        assert result is True
        mock_get_legacy_metadata.assert_called_once()

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_airport_code_lookup_table"
    )
    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator._get_station_metadata"
    )
    def test_valid_stations_skip_legacy_lookup(
        self, mock_get_metadata, mock_get_legacy_metadata
    ):
        """Test that raw HDP station_id inputs never touch the legacy lookup table."""
        mock_get_metadata.return_value = self.mock_station_metadata

        result = _validate_stations(["ASOSAWOS_72483023225"])
        assert result is True
        mock_get_legacy_metadata.assert_not_called()


def _fake_gwl_table(historical_mean=None, ssp370_mean=None):
    """Build a minimal get_year_at_gwl-shaped DataFrame for mocking."""
    df = pd.DataFrame(
        index=[
            "Historical",
            "SSP 1-1.9",
            "SSP 1-2.6",
            "SSP 2-4.5",
            "SSP 3-7.0",
            "SSP 5-8.5",
        ],
        columns=["5%", "Mean", "95%"],
    )
    df.loc["Historical", "Mean"] = (
        historical_mean if historical_mean is not None else pd.NA
    )
    df.loc["SSP 3-7.0", "Mean"] = ssp370_mean if ssp370_mean is not None else pd.NA
    return df


_GWL_PATCH_TARGET = (
    "climakitae.new_core.processors.bias_adjust_model_to_station.get_year_at_gwl"
)


class TestValidateHistoricalSlice:
    """Test class for _validate_historical_slice function."""

    @pytest.mark.parametrize(
        "historical_slice",
        [
            # No fixed HadISD-derived bound applies to HDP: coverage varies
            # per station and is validated at runtime against the actual
            # data. For now, only an exactly-30-year span is accepted here
            # (see test_invalid_historical_slices for non-30-year spans).
            {"time": (1981, 2010)},  # matches the processor's own default
            {"time": (1950, 1979)},
            {"time": (2015, 2044)},
        ],
        ids=[
            "default_span",
            "before_legacy_1980_bound",
            "after_legacy_2014_bound",
        ],
    )
    def test_valid_historical_slices(self, historical_slice):
        """Test validation with valid (exactly-30-year) historical periods."""
        result = _validate_historical_slice(historical_slice)
        assert result is True

    @pytest.mark.parametrize(
        "historical_slice,error_match",
        [
            ((1981, 2010), "must be a dict"),
            ({}, "exactly one of"),
            ({"time": (1980, 2014), "warming_level": 1.5}, "not both"),
            ({"time": (1980, 2009), "extra": 1}, "unexpected key"),
            ({"time": (1980,)}, "must be a .* tuple"),
            ({"time": (1980, 2000, 2014)}, "must be a .* tuple"),
            ({"time": ("1980", 2014)}, "must be integers"),
            ({"time": (1980, "2014")}, "must be integers"),
            ({"time": (2000, 2000)}, "must be less than"),
            ({"time": (2014, 1980)}, "must be less than"),
            ({"time": (1980, 2014)}, "exactly 30"),  # 35 years -- too long
            ({"time": (1990, 2010)}, "exactly 30"),  # 21 years -- too short
            ({"time": (1980, 2000)}, "exactly 30"),  # 21 years -- too short
            ({"time": (2000, 2014)}, "exactly 30"),  # 15 years -- too short
            ({"time": (1950, 1970)}, "exactly 30"),  # 21 years -- too short
            ({"time": (2015, 2022)}, "exactly 30"),  # 8 years -- too short
            ({"warming_level": "1.5"}, "must be a number"),
            ({"warming_level": True}, "must be a number"),
        ],
        ids=[
            "bare_tuple_rejected",
            "empty_dict",
            "both_keys",
            "unexpected_key",
            "too_short_tuple",
            "too_long_tuple",
            "start_string",
            "end_string",
            "equal_years",
            "reversed_years",
            "full_period_too_long",
            "partial_period_too_short",
            "early_period_too_short",
            "late_period_too_short",
            "before_legacy_1980_bound_too_short",
            "after_legacy_2014_bound_too_short",
            "warming_level_string",
            "warming_level_bool",
        ],
    )
    def test_invalid_historical_slices(self, historical_slice, error_match):
        """Test validation with invalid historical periods."""
        with pytest.warns(UserWarning, match=error_match):
            result = _validate_historical_slice(historical_slice)
        assert result is False

    @patch(_GWL_PATCH_TARGET)
    def test_valid_gwl_uses_historical_mean(self, mock_get_year_at_gwl):
        """A GWL reached historically resolves via the Historical mean year."""
        mock_get_year_at_gwl.return_value = _fake_gwl_table(historical_mean=2002)

        result = _validate_historical_slice({"warming_level": 0.8})

        assert result is True
        mock_get_year_at_gwl.assert_called_once_with(0.8, ssp="all")

    @patch(_GWL_PATCH_TARGET)
    def test_valid_gwl_falls_back_to_ssp370_mean(self, mock_get_year_at_gwl):
        """A GWL never reached historically falls back to the SSP 3-7.0 mean year."""
        mock_get_year_at_gwl.return_value = _fake_gwl_table(ssp370_mean=2031)

        result = _validate_historical_slice({"warming_level": 1.5})

        assert result is True

    @patch(_GWL_PATCH_TARGET)
    def test_invalid_gwl_never_reached(self, mock_get_year_at_gwl):
        """A GWL reached under neither Historical nor SSP 3-7.0 is rejected."""
        mock_get_year_at_gwl.return_value = _fake_gwl_table()

        with pytest.warns(UserWarning, match="never reached"):
            result = _validate_historical_slice({"warming_level": 4.0})
        assert result is False


class TestValidateHistoricalSliceExperimentIdCompatibility:
    """Test class for _validate_historical_slice_experiment_id_compatibility."""

    @pytest.mark.parametrize(
        "historical_slice,query",
        [
            ({"time": (1981, 2010)}, {"experiment_id": "ssp370"}),
            ({"time": (1981, 2010)}, {"experiment_id": ["historical", "ssp370"]}),
            ({"warming_level": 0.8}, {}),
            ({"warming_level": 0.8}, {"experiment_id": UNSET}),
            ({"warming_level": 0.8}, {"warming_levels": {"warming_level": [1.5]}}),
        ],
        ids=[
            "time_based_with_experiment_id",
            "time_based_with_experiment_id_list",
            "gwl_based_no_experiment_id",
            "gwl_based_with_experiment_id_explicitly_unset",
            "gwl_based_with_unrelated_warming_levels_process",
        ],
    )
    def test_valid_combinations(self, historical_slice, query):
        """Test combinations that should be allowed."""
        result = _validate_historical_slice_experiment_id_compatibility(
            historical_slice, query
        )
        assert result is True

    @pytest.mark.parametrize(
        "experiment_id",
        ["ssp370", ["historical", "ssp370"]],
        ids=["single", "list"],
    )
    def test_invalid_gwl_with_experiment_id(self, experiment_id):
        """Test that GWL-based historical_slice rejects a main-query experiment_id."""
        query = {"experiment_id": experiment_id}
        with pytest.warns(UserWarning, match="cannot be combined"):
            result = _validate_historical_slice_experiment_id_compatibility(
                {"warming_level": 1.5}, query
            )
        assert result is False


class TestValidateWindow:
    """Test class for _validate_window function."""

    @pytest.mark.parametrize(
        "window",
        [1, 720, 2160, 4320, 8760],
        ids=["minimum", "typical_30", "typical_90", "half_year", "maximum"],
    )
    def test_valid_windows(self, window):
        """Test validation with valid window values."""
        result = _validate_window(window)
        assert result is True

    @pytest.mark.parametrize(
        "window,error_match",
        [
            (90.5, "must be an integer"),
            ("90", "must be an integer"),
            (0, "must be positive"),
            (-30, "must be positive"),
            (9000, "exceeds one year"),
        ],
        ids=["float", "string", "zero", "negative", "too_large"],
    )
    def test_invalid_windows(self, window, error_match):
        """Test validation with invalid window values."""
        with pytest.warns(UserWarning, match=error_match):
            result = _validate_window(window)
        assert result is False


class TestValidateNquantiles:
    """Test class for _validate_nquantiles function."""

    @pytest.mark.parametrize(
        "nquantiles",
        [2, 10, 20, 30, 50],
        ids=["minimum", "low_typical", "default", "high_typical", "moderate_high"],
    )
    def test_valid_nquantiles(self, nquantiles):
        """Test validation with valid nquantiles values."""
        result = _validate_nquantiles(nquantiles)
        assert result is True

    def test_valid_high_nquantiles_with_warning(self, caplog):
        """Test validation with high but valid nquantiles value."""
        with caplog.at_level(logging.WARNING):
            result = _validate_nquantiles(150)
        assert result is True
        assert "very high" in caplog.text

    @pytest.mark.parametrize(
        "nquantiles,error_match",
        [
            (20.5, "must be an integer"),
            ("20", "must be an integer"),
            (0, "must be at least 2"),
            (1, "must be at least 2"),
            (-10, "must be at least 2"),
        ],
        ids=["float", "string", "zero", "one", "negative"],
    )
    def test_invalid_nquantiles(self, nquantiles, error_match):
        """Test validation with invalid nquantiles values."""
        with pytest.warns(UserWarning, match=error_match):
            result = _validate_nquantiles(nquantiles)
        assert result is False


class TestValidateGroup:
    """Test class for _validate_group function."""

    @pytest.mark.parametrize(
        "group",
        [
            "time.dayofyear",
            "time.month",
            "time.season",
        ],
        ids=["dayofyear", "month", "season"],
    )
    def test_valid_groups(self, group):
        """Test validation with valid group values."""
        result = _validate_group(group)
        assert result is True

    @pytest.mark.parametrize(
        "group,error_match",
        [
            (123, "must be a string"),
            ("time.week", "must be one of"),
            ("time.day_of_year", "must be one of"),
            ("", "must be one of"),
        ],
        ids=["integer", "unknown_group", "typo", "empty_string"],
    )
    def test_invalid_groups(self, group, error_match):
        """Test validation with invalid group values."""
        with pytest.warns(UserWarning, match=error_match):
            result = _validate_group(group)
        assert result is False


class TestValidateKind:
    """Test class for _validate_kind function."""

    @pytest.mark.parametrize("kind", ["+", "*"], ids=["additive", "multiplicative"])
    def test_valid_kinds(self, kind):
        """Test validation with valid kind values."""
        result = _validate_kind(kind)
        assert result is True

    @pytest.mark.parametrize(
        "kind,error_match",
        [
            (1, "must be a string"),
            ("-", "must be '\\+' .* or '\\*'"),
            ("/", "must be '\\+' .* or '\\*'"),
            ("", "must be '\\+' .* or '\\*'"),
        ],
        ids=["integer", "subtract", "divide", "empty_string"],
    )
    def test_invalid_kinds(self, kind, error_match):
        """Test validation with invalid kind values."""
        with pytest.warns(UserWarning, match=error_match):
            result = _validate_kind(kind)
        assert result is False


class TestValidateVariableCompatibility:
    """Test class for _validate_variable_compatibility function."""

    @pytest.mark.parametrize(
        "variable_id",
        [
            "t2",
            ["t2"],
            "dew_point",
            ["dew_point"],
        ],
        ids=["t2", "list_t2", "dew_point", "list_dew_point"],
    )
    def test_valid_temperature_variables(self, variable_id):
        """Test validation with valid temperature/dewpoint variables."""
        query = {"variable_id": variable_id}
        result = _validate_variable_compatibility(query)
        assert result is True

    @pytest.mark.parametrize(
        "query",
        [
            {},
            {"variable_id": None},
        ],
        ids=["no_variable_id", "variable_id_none"],
    )
    def test_no_variable_id_returns_true(self, query):
        """Test that missing variable_id returns True."""
        result = _validate_variable_compatibility(query)
        assert result is True

    @pytest.mark.parametrize(
        "variable_id",
        [
            "tas",
            "tdps",
            "pr",
            "huss",
            "tasmax",
            "tasmin",
            ["t2", "pr"],
            ["tasmax", "huss"],
        ],
        ids=[
            "tas",
            "tdps",
            "precipitation",
            "humidity",
            "tasmax",
            "tasmin",
            "mixed_t2_pr",
            "mixed_tasmax_huss",
        ],
    )
    def test_invalid_unsupported_variables(self, variable_id):
        """Test validation with unsupported variables."""
        query = {"variable_id": variable_id}
        with pytest.warns(
            UserWarning, match="only supports temperature or dewpoint variables"
        ):
            result = _validate_variable_compatibility(query)
        assert result is False

    @pytest.mark.parametrize(
        "variable_id",
        [["t2", "dew_point"], ("t2", "dew_point")],
        ids=["list", "tuple"],
    )
    def test_multi_variable_query_is_rejected(self, variable_id):
        """Test station bias adjustment rejects multiple supported variables."""
        with pytest.warns(UserWarning, match="does not support multi-variable"):
            result = _validate_variable_compatibility({"variable_id": variable_id})
        assert result is False


class TestValidateTimescaleRequirement:
    """Test class for _validate_timescale_requirement function."""

    @pytest.mark.parametrize("table_id", ["1hr", "hr"], ids=["1hr", "hr"])
    def test_valid_hourly_table_ids(self, table_id):
        """Test validation with valid hourly table IDs."""
        query = {"table_id": table_id}
        result = _validate_timescale_requirement(query)
        assert result is True

    @pytest.mark.parametrize(
        "query",
        [
            {},
            {"table_id": None},
        ],
        ids=["no_table_id", "table_id_none"],
    )
    def test_no_table_id_returns_true(self, query):
        """Test that missing table_id returns True."""
        result = _validate_timescale_requirement(query)
        assert result is True

    @pytest.mark.parametrize(
        "table_id", ["day", "mon", "3hr"], ids=["daily", "monthly", "3hourly"]
    )
    def test_invalid_non_hourly_table_ids(self, table_id):
        """Test validation with non-hourly table IDs."""
        query = {"table_id": table_id}
        with pytest.warns(UserWarning, match="requires hourly data"):
            result = _validate_timescale_requirement(query)
        assert result is False


class TestValidateDownscalingMethodRequirement:
    """Test class for _validate_downscaling_method_requirement function."""

    def test_valid_wrf_activity_id(self):
        """Test validation with valid WRF activity ID."""
        query = {"activity_id": "WRF"}
        result = _validate_downscaling_method_requirement(query)
        assert result is True

    @pytest.mark.parametrize(
        "query",
        [
            {},
            {"activity_id": None},
        ],
        ids=["no_activity_id", "activity_id_none"],
    )
    def test_no_activity_id_returns_true(self, query):
        """Test that missing activity_id returns True."""
        result = _validate_downscaling_method_requirement(query)
        assert result is True

    @pytest.mark.parametrize("activity_id", ["LOCA2", "CMIP6"], ids=["loca2", "cmip6"])
    def test_invalid_non_wrf_activity_ids(self, activity_id):
        """Test validation with non-WRF activity IDs."""
        query = {"activity_id": activity_id}
        with pytest.warns(UserWarning, match="only supports WRF"):
            result = _validate_downscaling_method_requirement(query)
        assert result is False


class TestValidateResolutionRequirement:
    """Test class for _validate_resolution_requirement function."""

    @pytest.mark.parametrize("grid_label", ["d02", "d03"], ids=["9km", "3km"])
    def test_valid_grid_labels(self, grid_label):
        """Test validation with valid grid labels."""
        query = {"grid_label": grid_label}
        result = _validate_resolution_requirement(query)
        assert result is True

    @pytest.mark.parametrize(
        "query",
        [
            {},
            {"grid_label": None},
        ],
        ids=["no_grid_label", "grid_label_none"],
    )
    def test_no_grid_label_returns_true(self, query):
        """Test that missing grid_label returns True."""
        result = _validate_resolution_requirement(query)
        assert result is True

    def test_invalid_45km_grid_label(self):
        """Test validation with 45km grid label."""
        query = {"grid_label": "d01"}
        with pytest.warns(UserWarning, match="does not support 45km resolution"):
            result = _validate_resolution_requirement(query)
        assert result is False


class TestValidateScenarioResolutionCompatibility:
    """Test class for _validate_scenario_resolution_compatibility function."""

    @pytest.mark.parametrize(
        "experiment_id",
        [
            "ssp245",
            "ssp585",
            "ssp370",
            ["ssp245", "ssp585"],
        ],
        ids=["ssp245_9km", "ssp585_9km", "ssp370_9km", "multiple_9km"],
    )
    def test_valid_9km_with_any_scenario(self, experiment_id):
        """Test validation with 9km and various scenarios."""
        query = {"grid_label": "d02", "experiment_id": experiment_id}
        result = _validate_scenario_resolution_compatibility(query)
        assert result is True

    @pytest.mark.parametrize(
        "query",
        [
            {"grid_label": "d03"},
            {"experiment_id": "ssp245"},
            {},
        ],
        ids=["no_experiment_id", "no_grid_label", "both_missing"],
    )
    def test_incomplete_query_returns_true(self, query):
        """Test that incomplete query returns True."""
        result = _validate_scenario_resolution_compatibility(query)
        assert result is True

    @pytest.mark.parametrize(
        "experiment_id",
        [
            "ssp245",
            "ssp585",
            ["ssp245", "ssp370"],
        ],
        ids=["ssp245_3km", "ssp585_3km", "mixed_with_ssp245"],
    )
    def test_invalid_3km_with_restricted_scenarios(self, experiment_id):
        """Test validation with 3km and restricted scenarios."""
        query = {"grid_label": "d03", "experiment_id": experiment_id}
        with pytest.warns(UserWarning, match="not compatible with"):
            result = _validate_scenario_resolution_compatibility(query)
        assert result is False


class TestValidateInstitutionIdRequirement:
    """Test class for _validate_institution_id_requirement function."""

    def test_valid_ucla_institution_id(self):
        """Test validation with valid UCLA institution ID."""
        query = {"institution_id": "UCLA"}
        result = _validate_institution_id_requirement(query)
        assert result is True

    @pytest.mark.parametrize(
        "institution_id",
        [
            "CNRM",
            "DWD",
            None,
        ],
        ids=["cnrm", "dwd", "none"],
    )
    def test_invalid_non_ucla_institution_ids(self, institution_id):
        """Test validation with non-UCLA institution IDs."""
        query = {"institution_id": institution_id}
        with pytest.warns(
            UserWarning, match="requires 'institution_id' to be set to 'UCLA'"
        ):
            result = _validate_institution_id_requirement(query)
        assert result is False

    def test_missing_institution_id_key(self):
        """Test validation with missing institution_id key."""
        query = {}
        with pytest.warns(
            UserWarning, match="requires 'institution_id' to be set to 'UCLA'"
        ):
            result = _validate_institution_id_requirement(query)
        assert result is False


class TestValidateCatalogRequirement:
    """Test class for _validate_catalog_requirement function."""

    @pytest.mark.parametrize(
        "catalog",
        [
            "cadcat",
            ["cadcat"],
        ],
        ids=["string", "list"],
    )
    def test_valid_cadcat_catalog(self, catalog):
        """Test validation with valid cadcat catalog."""
        query = {"catalog": catalog}
        result = _validate_catalog_requirement(query)
        assert result is True

    @pytest.mark.parametrize(
        "catalog,error_match",
        [
            ("climate", "requires 'catalog' == 'cadcat'"),
            ("renewables", "requires 'catalog' == 'cadcat'"),
            (["cadcat", "climate"], "requires 'catalog' == 'cadcat'"),
            (None, "requires 'catalog' to be set"),
            (123, "'catalog' must be a string or list"),
        ],
        ids=["climate", "renewables", "mixed_list", "none", "integer"],
    )
    def test_invalid_catalogs(self, catalog, error_match):
        """Test validation with invalid catalog values."""
        query = {"catalog": catalog}
        with pytest.warns(UserWarning, match=error_match):
            result = _validate_catalog_requirement(query)
        assert result is False

    def test_missing_catalog_key(self):
        """Test validation with missing catalog key."""
        query = {}
        with pytest.warns(UserWarning, match="requires 'catalog' to be set"):
            result = _validate_catalog_requirement(query)
        assert result is False


class TestGetStationMetadata:
    """Test class for _get_station_metadata function."""

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator.DataCatalog"
    )
    def test_returns_dataframe(self, mock_catalog_class):
        """Test that function returns the HDP catalog dataframe from DataCatalog."""
        mock_catalog_instance = MagicMock()
        mock_hdp_df = pd.DataFrame(
            {
                "network_id": ["ASOSAWOS"],
                "station_id": ["ASOSAWOS_72483023225"],
            }
        )
        mock_catalog_instance.hdp.df = mock_hdp_df
        mock_catalog_class.return_value = mock_catalog_instance

        result = _get_station_metadata()

        assert isinstance(result, pd.DataFrame)
        assert "station_id" in result.columns
        mock_catalog_class.assert_called_once()

    @patch(
        "climakitae.new_core.param_validation.bias_adjust_model_to_station_param_validator.DataCatalog"
    )
    def test_contains_required_columns(self, mock_catalog_class):
        """Test that returned DataFrame has required columns."""
        mock_catalog_instance = MagicMock()
        mock_hdp_df = pd.DataFrame(
            {
                "network_id": ["ASOSAWOS", "ASOSAWOS"],
                "station_id": ["ASOSAWOS_72483023225", "ASOSAWOS_72494023234"],
            }
        )
        mock_catalog_instance.hdp.df = mock_hdp_df
        mock_catalog_class.return_value = mock_catalog_instance

        result = _get_station_metadata()

        required_columns = ["network_id", "station_id"]
        for col in required_columns:
            assert col in result.columns
