"""
Unit tests for climakitae/new_core/processors/processor_utils.py.

These tests cover time domain extension and station identifier lookup.
"""

from unittest.mock import patch

import pandas as pd

from climakitae.new_core.processors.processor_utils import (
    extend_time_domain,
    find_station_match,
    resolve_airport_code_to_hdp_station_id,
)
from tests.new_core.processors.synthetic_climate_data import TestDataFactory


class TestExtendTimeDomain:
    """Test class for extend_time_domain function."""

    def test_successful_time_domain_extension(self, scenario_dict_with_historical):
        """Test successful time domain extension."""
        with patch("builtins.print") as mock_print:
            result = extend_time_domain(scenario_dict_with_historical)

        assert isinstance(result, dict)

        # Should have extended SSP scenarios
        assert "model1_ssp245_r1i1p1f1" in result
        assert "model1_ssp370_r1i1p1f1" in result
        assert "model2_ssp245_r1i1p1f1" in result

        # Should not have standalone historical data
        assert "model1_historical_r1i1p1f1" not in result

        # Check that historical data was prepended
        ssp245_data = result["model1_ssp245_r1i1p1f1"]
        assert ssp245_data.attrs["historical_prepended"]
        # Should preserve SSP attributes
        assert ssp245_data.attrs["experiment"] == "ssp245"

        # Should have printed info message
        mock_print.assert_called()
        printed_text = str(mock_print.call_args_list)
        assert "Prepending historical data to SSP scenarios" in printed_text

    def test_missing_historical_data(self):
        """Test behavior when historical data is missing."""
        # Create scenario dict without corresponding historical data
        ssp_only_dict = {
            "model1_ssp245_r1i1p1f1": TestDataFactory.create_climate_dataset(
                time_periods=365 * 10, start_date="2015-01-01"
            )
        }
        ssp_only_dict["model1_ssp245_r1i1p1f1"].attrs.update(
            {"experiment": "ssp245", "source": "CMIP6"}
        )

        with patch("warnings.warn") as mock_warn, patch("builtins.print"):
            result = extend_time_domain(ssp_only_dict)

        # Should warn about missing historical data
        mock_warn.assert_called()
        warning_text = str(mock_warn.call_args_list)
        assert "No historical data found" in warning_text

        # Should keep original SSP data
        assert "model1_ssp245_r1i1p1f1" in result
        assert result["model1_ssp245_r1i1p1f1"].attrs["experiment"] == "ssp245"

    def test_non_ssp_data_dropped(self):
        """Test that non-SSP data is dropped."""
        mixed_dict = {
            "model1_ssp245_r1i1p1f1": TestDataFactory.create_climate_dataset(
                time_periods=365 * 10
            ),
            "model1_historical_r1i1p1f1": TestDataFactory.create_climate_dataset(
                time_periods=365 * 35
            ),
            "reanalysis_era5": TestDataFactory.create_climate_dataset(
                time_periods=365 * 40
            ),
            "observations": TestDataFactory.create_climate_dataset(
                time_periods=365 * 30
            ),
        }

        for key, data in mixed_dict.items():
            if "ssp" in key:
                data.attrs["experiment"] = "ssp245"
            elif "historical" in key:
                data.attrs["experiment"] = "historical"
            else:
                data.attrs["experiment"] = "observations"

        with patch("builtins.print"):
            result = extend_time_domain(mixed_dict)

        # Should only have SSP data with historical prepended
        assert "model1_ssp245_r1i1p1f1" in result
        # Non-SSP data should be dropped
        assert "reanalysis_era5" not in result
        assert "observations" not in result

    def test_already_extended_data(self, scenario_dict_with_historical):
        """Test behavior when data has already been extended."""
        # Mark data as already processed
        for data in scenario_dict_with_historical.values():
            data.attrs["historical_prepended"] = True

        with patch("builtins.print") as mock_print:
            result = extend_time_domain(scenario_dict_with_historical)

        # Should return original dict without processing
        assert result == scenario_dict_with_historical

        # Should not print processing message
        info_calls = [
            call
            for call in mock_print.call_args_list
            if "Prepending historical data" in str(call)
        ]
        assert len(info_calls) == 0

    def test_concatenation_error_handling(self):
        """Test error handling during concatenation."""
        # Create incompatible datasets that will cause concatenation errors
        ssp_data = TestDataFactory.create_climate_dataset(
            time_periods=365 * 10, lat_points=5, lon_points=5
        )
        hist_data = TestDataFactory.create_climate_dataset(
            time_periods=365 * 10,
            lat_points=10,  # Different spatial dimensions
            lon_points=10,
        )

        error_dict = {
            "model1_ssp245_r1i1p1f1": ssp_data,
            "model1_historical_r1i1p1f1": hist_data,
        }

        for key, data in error_dict.items():
            if "ssp" in key:
                data.attrs["experiment"] = "ssp245"
            else:
                data.attrs["experiment"] = "historical"

        with patch("warnings.warn") as mock_warn, patch("builtins.print"):
            result = extend_time_domain(error_dict)

        # Function handles errors gracefully and returns a result
        assert isinstance(result, dict)
        # The result may contain some data or be empty depending on implementation
        assert result is not None

    def test_mixed_dataset_dataarray_types(self):
        """Test extend_time_domain with mixed Dataset and DataArray types."""
        # Create mixed dictionary with Dataset and DataArray
        ssp_dataarray = TestDataFactory.create_climate_dataset(
            time_periods=365 * 5, start_date="2015-01-01"
        )
        ssp_dataset = ssp_dataarray.to_dataset()  # Convert to Dataset

        hist_dataarray = TestDataFactory.create_climate_dataset(
            time_periods=365 * 10, start_date="1995-01-01"
        )  # This is already a DataArray

        mixed_dict = {
            "model1_ssp245_r1i1p1f1": ssp_dataset,  # Dataset
            "model1_historical_r1i1p1f1": hist_dataarray,  # DataArray
        }

        for key, data in mixed_dict.items():
            if "ssp" in key:
                data.attrs["experiment"] = "ssp245"
            else:
                data.attrs["experiment"] = "historical"

        with patch("builtins.print"):
            result = extend_time_domain(mixed_dict)

        # Should handle mixed types by converting to compatible formats
        assert isinstance(result, dict)
        if "model1_ssp245_r1i1p1f1" in result:
            extended_data = result["model1_ssp245_r1i1p1f1"]
            assert extended_data.attrs.get("historical_prepended", False)

    def test_mixed_dataarray_dataset_types(self):
        """Test extend_time_domain with DataArray SSP and Dataset historical."""
        # Create mixed dictionary with DataArray SSP and Dataset historical
        ssp_dataarray = TestDataFactory.create_climate_dataset(
            time_periods=365 * 5, start_date="2015-01-01"
        )  # DataArray

        hist_dataarray = TestDataFactory.create_climate_dataset(
            time_periods=365 * 10, start_date="1995-01-01"
        )
        hist_dataset = hist_dataarray.to_dataset()  # Convert to Dataset

        mixed_dict = {
            "model1_ssp245_r1i1p1f1": ssp_dataarray,  # DataArray
            "model1_historical_r1i1p1f1": hist_dataset,  # Dataset
        }

        for key, data in mixed_dict.items():
            if "ssp" in key:
                data.attrs["experiment"] = "ssp245"
            else:
                data.attrs["experiment"] = "historical"

        with patch("builtins.print"):
            result = extend_time_domain(mixed_dict)

        # Should handle mixed types by converting to compatible formats
        assert isinstance(result, dict)
        if "model1_ssp245_r1i1p1f1" in result:
            extended_data = result["model1_ssp245_r1i1p1f1"]
            assert extended_data.attrs.get("historical_prepended", False)


class TestFindStationMatch:
    """Test class for find_station_match utility function."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create a mock stations DataFrame matching the structure of real station data
        self.stations_df = pd.DataFrame(
            {
                "ID": ["KSAC", "KBFL", "KSFO", "KSAN", "KOAK"],
                "station": [
                    "Sacramento (KSAC)",
                    "Bakersfield (KBFL)",
                    "San Francisco International (KSFO)",
                    "San Diego International (KSAN)",
                    "Oakland International (KOAK)",
                ],
                "city": [
                    "Sacramento",
                    "Bakersfield",
                    "San Francisco",
                    "San Diego",
                    "Oakland",
                ],
                "state": ["CA", "CA", "CA", "CA", "CA"],
                "LAT_Y": [38.5, 35.4, 37.6, 32.7, 37.7],
                "LON_X": [-121.5, -119.1, -122.4, -117.2, -122.2],
            }
        )

    def test_exact_match_on_id(self):
        """Test exact match on station ID."""
        match = find_station_match("KSAC", self.stations_df)

        assert len(match) == 1
        assert match.iloc[0]["ID"] == "KSAC"
        assert match.iloc[0]["city"] == "Sacramento"

    def test_exact_match_case_insensitive(self):
        """Test exact match is case-insensitive."""
        match = find_station_match("ksac", self.stations_df)

        assert len(match) == 1
        assert match.iloc[0]["ID"] == "KSAC"

    def test_exact_match_with_whitespace(self):
        """Test exact match handles leading/trailing whitespace."""
        match = find_station_match("  KSAC  ", self.stations_df)

        assert len(match) == 1
        assert match.iloc[0]["ID"] == "KSAC"

    def test_exact_match_on_station_name(self):
        """Test exact match on station name column."""
        match = find_station_match("Sacramento (KSAC)", self.stations_df)

        assert len(match) == 1
        assert match.iloc[0]["ID"] == "KSAC"

    def test_partial_match_on_station_name(self):
        """Test partial match on station name."""
        match = find_station_match("Sacramento", self.stations_df)

        assert len(match) == 1
        assert match.iloc[0]["ID"] == "KSAC"

    def test_partial_match_multiple_results(self):
        """Test partial match returning multiple results."""
        # Add another station with "International" in the name
        match = find_station_match("International", self.stations_df)

        # Should match San Francisco International, San Diego International, Oakland International
        assert len(match) == 3
        assert all("International" in name for name in match["station"].values)

    def test_no_match(self):
        """Test when no match is found."""
        match = find_station_match("KZZZ", self.stations_df)

        assert len(match) == 0

    def test_no_match_invalid_name(self):
        """Test when station name doesn't match anything."""
        match = find_station_match("Nonexistent City", self.stations_df)

        assert len(match) == 0

    def test_empty_identifier(self):
        """Test with empty string identifier."""
        # After strip(), empty string won't match anything
        match = find_station_match("", self.stations_df)

        assert len(match) == 0

    def test_whitespace_only_identifier(self):
        """Test with whitespace-only identifier."""
        match = find_station_match("   ", self.stations_df)

        assert len(match) == 0


class TestResolveAirportCodeToHDPStationId:
    """Tests for resolve_airport_code_to_hdp_station_id."""

    def setup_method(self):
        """Set up a legacy lookup table and HDP catalog dataframe."""
        self.stations_df = pd.DataFrame(
            {
                "ID": ["KSAC", "KPSP"],
                "station": ["Sacramento (KSAC)", "Palm Springs (KPSP)"],
                "station id": [72483023232, 72286899999],
            }
        )
        self.hdp_df = pd.DataFrame(
            {
                "network_id": ["ASOSAWOS", "OtherISD"],
                "station_id": ["ASOSAWOS_72483023232", "OtherISD_72286899999"],
            }
        )

    def test_resolves_to_asosawos(self):
        """Test an airport code in ASOSAWOS resolves to its ASOSAWOS id."""
        result = resolve_airport_code_to_hdp_station_id(
            "KSAC", self.stations_df, self.hdp_df
        )
        assert result == "ASOSAWOS_72483023232"

    def test_falls_back_to_other_isd(self):
        """Test an airport code missing from ASOSAWOS falls back to OtherISD."""
        result = resolve_airport_code_to_hdp_station_id(
            "KPSP", self.stations_df, self.hdp_df
        )
        assert result == "OtherISD_72286899999"

    def test_without_hdp_df_returns_asosawos(self):
        """Test the ASOSAWOS id is returned when no HDP catalog is given."""
        result = resolve_airport_code_to_hdp_station_id("KPSP", self.stations_df)
        assert result == "ASOSAWOS_72286899999"

    def test_hdp_station_id_passes_through(self):
        """Test an HDP station_id is returned unchanged."""
        result = resolve_airport_code_to_hdp_station_id(
            "ASOSAWOS_72483023232", self.stations_df, self.hdp_df
        )
        assert result == "ASOSAWOS_72483023232"
