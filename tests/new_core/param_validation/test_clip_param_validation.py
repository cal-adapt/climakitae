"""
Unit tests for climakitae/new_core/param_validation/clip_param_validator.py

The validator classifies the clip value with ``classify_clip_value`` and then
checks what the shape cannot show. Shape rules have their own tests in
``tests/new_core/processors/test_clip_request.py``; these tests check that
the validator reports a shape error as a warning and runs the semantic checks:

- File paths exist
- Station identifiers and boundary keys are known
- Coordinates are in range and bounds are ordered
- List items are unique
- Dict options that have no effect produce a warning
"""

import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from climakitae.new_core.param_validation.clip_param_validator import (
    _validate_boundary_key_string,
    _validate_station_identifier,
    _warn_about_case_sensitivity,
    validate_clip_param,
)

_VALIDATOR = "climakitae.new_core.param_validation.clip_param_validator"


@pytest.fixture
def mock_boundaries():
    """Fixture providing mock boundary data for validation tests."""
    mock_boundary_dict = {
        "states": ["CA", "NV", "OR", "WA", "AZ"],
        "counties": ["Los Angeles County", "San Francisco County", "Kern"],
        "electric_utilities": ["PG&E", "SCE", "SDG&E"],
        "forecast_zones": ["Burbank/Glendale"],
        "tribal": ["Tribal Area: Maricopa (Ak-Chin)"],
    }

    with patch(f"{_VALIDATOR}.DataCatalog") as mock_catalog:
        mock_catalog_instance = MagicMock()
        mock_catalog.return_value = mock_catalog_instance
        mock_catalog_instance.list_clip_boundaries.return_value = mock_boundary_dict
        yield mock_boundary_dict


class TestValidateClipParam:
    """Test the validate_clip_param entry point for each value kind."""

    def test_validate_with_none_returns_false(self):
        """Test validate_clip_param with None returns False."""
        with pytest.warns(UserWarning, match="Clip parameter cannot be None"):
            assert validate_clip_param(None) is False

    def test_validate_with_invalid_type_returns_false(self):
        """Test a classifier error becomes a warning and False."""
        with pytest.warns(UserWarning, match="Invalid value type for clipping"):
            assert validate_clip_param(123) is False

    def test_validate_with_invalid_tuple_format_returns_false(self):
        """Test a flat 4-element tuple is rejected as a bad shape."""
        with pytest.warns(UserWarning, match="A clip tuple must be"):
            assert validate_clip_param((32.0, -124.0, 42.0, -114.0)) is False

    def test_validate_geodataframe_returns_true(self):
        """Test a GeoDataFrame needs no further checks."""
        import geopandas as gpd

        assert validate_clip_param(gpd.GeoDataFrame(geometry=[])) is True


class TestValidateStringValues:
    """Test string values: file paths, stations, and boundary keys."""

    def test_validate_empty_string_returns_false(self):
        """Test an empty string is rejected."""
        with pytest.warns(UserWarning, match="Empty or whitespace-only strings"):
            assert validate_clip_param("   ") is False

    def test_validate_valid_boundary_key_returns_true(self, mock_boundaries):
        """Test a known boundary key is valid."""
        assert validate_clip_param("CA") is True

    def test_validate_boundary_with_slash_returns_true(self, mock_boundaries):
        """Test a served boundary name with '/' is not treated as a file path."""
        assert validate_clip_param("Burbank/Glendale") is True

    def test_validate_boundary_with_parenthesized_k_returns_true(self, mock_boundaries):
        """Test a boundary name with '(K...)' text is not treated as a station."""
        with patch(f"{_VALIDATOR}._validate_station_identifier") as mock_station:
            assert validate_clip_param("Tribal Area: Maricopa (Ak-Chin)") is True
        mock_station.assert_not_called()

    def test_validate_existing_file_path_returns_true(self):
        """Test an existing file path is valid."""
        with tempfile.NamedTemporaryFile(suffix=".shp", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            assert validate_clip_param(tmp_path) is True
        finally:
            os.unlink(tmp_path)

    def test_validate_nonexistent_file_path_returns_false(self):
        """Test a missing file with a geospatial extension is rejected."""
        with pytest.warns(UserWarning, match="File path .* does not exist"):
            assert validate_clip_param("/nonexistent/path/to/file.shp") is False

    @patch(f"{_VALIDATOR}._validate_station_identifier", return_value=True)
    def test_validate_station_identifier_returns_true(self, mock_station):
        """Test a station code goes to the station lookup."""
        assert validate_clip_param("KSAC") is True
        mock_station.assert_called_once_with("KSAC")

    @patch(f"{_VALIDATOR}._validate_boundary_key_string")
    @patch(f"{_VALIDATOR}._validate_station_identifier", return_value=False)
    def test_validate_unknown_station_does_not_fall_back(
        self, mock_station, mock_boundary
    ):
        """Test an unknown station is rejected, with no boundary fallback."""
        assert validate_clip_param("KXYZ") is False
        mock_boundary.assert_not_called()


class TestValidateListValues:
    """Test list values: boundary keys, stations, and points."""

    def test_validate_list_with_valid_boundaries_returns_true(self, mock_boundaries):
        """Test a list of known boundary keys is valid."""
        assert validate_clip_param(["CA", "NV", "OR"]) is True

    def test_validate_list_with_mixed_types_returns_false(self):
        """Test a list that mixes names and numbers is rejected."""
        with pytest.warns(UserWarning, match="Found item types"):
            assert validate_clip_param(["CA", 123, "NV"]) is False

    def test_validate_list_with_whitespace_strings_returns_false(self):
        """Test a list with a whitespace-only item is rejected."""
        with pytest.warns(UserWarning, match="empty or whitespace-only items"):
            assert validate_clip_param(["CA", "   ", "NV"]) is False

    def test_validate_list_with_duplicates_returns_false(self, mock_boundaries):
        """Test duplicate boundary keys are rejected."""
        with pytest.warns(UserWarning, match="Duplicate boundary keys found"):
            assert validate_clip_param(["CA", "NV", "CA"]) is False

    def test_validate_list_with_unknown_boundary_returns_false(self, mock_boundaries):
        """Test one unknown boundary key fails the list, as it fails a string."""
        with pytest.warns(UserWarning, match="does not match any known boundary keys"):
            assert validate_clip_param(["CA", "INVALID_KEY", "NV"]) is False

    @patch(f"{_VALIDATOR}._validate_station_identifier")
    def test_validate_list_of_stations_checks_each(self, mock_station):
        """Test every station is looked up, and one miss fails the list."""
        mock_station.side_effect = [True, False, True]
        assert validate_clip_param(["KSAC", "KXYZ", "KSFO"]) is False
        assert mock_station.call_count == 3

    def test_validate_list_of_points_returns_true(self):
        """Test (lat, lon) tuples and [lat, lon] lists are both valid points."""
        assert validate_clip_param([(37.0, -122.0), [34.0, -118.0]]) is True

    def test_validate_list_of_points_out_of_range_returns_false(self):
        """Test a point with latitude out of range is rejected."""
        with pytest.warns(UserWarning, match="Latitude must be between"):
            assert validate_clip_param([(37.0, -122.0), (95.0, -118.0)]) is False

    def test_validate_list_of_duplicate_points_returns_false(self):
        """Test duplicate points are rejected."""
        with pytest.warns(UserWarning, match="Duplicate points found"):
            assert validate_clip_param([(37.0, -122.0), (37.0, -122.0)]) is False

    def test_validate_list_of_bboxes_returns_false(self):
        """Test a list of bounding boxes is rejected; Clip cannot use it."""
        with pytest.warns(UserWarning, match="list of bounding boxes"):
            result = validate_clip_param(
                [((32.0, 34.0), (-120.0, -118.0)), ((35.0, 37.0), (-122.0, -120.0))]
            )
        assert result is False


class TestValidateTupleValues:
    """Test tuple values: one point or one bounding box."""

    def test_validate_valid_bbox_returns_true(self):
        """Test a valid bounding box."""
        assert validate_clip_param(((32.0, 42.0), (-124.0, -114.0))) is True

    def test_validate_single_point_returns_true(self):
        """Test a valid (lat, lon) point."""
        assert validate_clip_param((37.0, -122.0)) is True

    def test_validate_single_point_out_of_range_returns_false(self):
        """Test a point with longitude out of range is rejected."""
        with pytest.warns(UserWarning, match="Longitude must be between"):
            assert validate_clip_param((37.0, -222.0)) is False

    @pytest.mark.parametrize(
        "value",
        [
            (("a", "b"), (-124.0, -114.0)),
            ((32.0, 42.0, 50.0), (-124.0, -114.0)),
            ({"invalid": "dict"}, (-124.0, -114.0)),
            (None, (-124.0, -114.0)),
            ((32.0, 42.0), -120.0),
        ],
    )
    def test_validate_bad_tuple_shape_returns_false(self, value):
        """Test tuples that are neither a point nor a bounding box."""
        with pytest.warns(UserWarning, match="A clip tuple must be"):
            assert validate_clip_param(value) is False

    @pytest.mark.parametrize(
        "value, message",
        [
            (((95.0, 100.0), (-124.0, -114.0)), "Latitude values must be between"),
            (((32.0, 42.0), (-250.0, -200.0)), "Longitude values must be between"),
            (((42.0, 32.0), (-124.0, -114.0)), "Minimum latitude must be less"),
            (((32.0, 42.0), (-114.0, -124.0)), "Minimum longitude must be less"),
        ],
    )
    def test_validate_bad_bbox_bounds_returns_false(self, value, message):
        """Test out-of-range or reversed bounding-box bounds."""
        with pytest.warns(UserWarning, match=message):
            assert validate_clip_param(value) is False


class TestValidateStationIdentifier:
    """Test class for _validate_station_identifier function.

    Tests validation of weather station identifiers with valid/invalid codes
    and cross-category suggestions for boundaries.
    """

    @patch("climakitae.new_core.param_validation.clip_param_validator.DataCatalog")
    def test_validate_valid_station_returns_true(self, mock_data_catalog_class):
        """Test _validate_station_identifier with valid station code returns True."""
        mock_catalog = MagicMock()
        mock_data_catalog_class.return_value = mock_catalog

        # Mock stations DataFrame via get("stations")
        mock_catalog.get.return_value = pd.DataFrame(
            {
                "station": ["SACRAMENTO EXECUTIVE AIRPORT"],
                "ID": ["KSAC"],
                "city": ["Sacramento"],
                "state": ["CA"],
            }
        )

        result = _validate_station_identifier("KSAC")
        assert result is True
        mock_catalog.get.assert_called_with("stations")

    @patch("climakitae.new_core.param_validation.clip_param_validator.DataCatalog")
    def test_validate_invalid_station_returns_false(self, mock_data_catalog_class):
        """Test _validate_station_identifier with invalid station code returns False."""
        mock_catalog = MagicMock()
        mock_data_catalog_class.return_value = mock_catalog

        # Mock stations DataFrame with at least one station so it's not empty
        mock_catalog.get.return_value = pd.DataFrame(
            {
                "station": ["SACRAMENTO EXECUTIVE AIRPORT"],
                "ID": ["KSAC"],
                "city": ["Sacramento"],
                "state": ["CA"],
            }
        )
        # Mock list_clip_boundaries to return empty dict
        mock_catalog.list_clip_boundaries.return_value = {}

        with pytest.warns(UserWarning, match="not found in station database"):
            result = _validate_station_identifier("KXYZ")
            assert result is False

    @patch("climakitae.new_core.param_validation.clip_param_validator.DataCatalog")
    def test_validate_invalid_station_with_boundary_suggestion(
        self, mock_data_catalog_class
    ):
        """Test _validate_station_identifier suggests matching boundaries when station not found."""
        mock_catalog = MagicMock()
        mock_data_catalog_class.return_value = mock_catalog
        # Need at least one station to pass the "data available" check
        mock_catalog.get.return_value = pd.DataFrame(
            {
                "station": ["SOME OTHER STATION"],
                "ID": ["KOTH"],
                "city": ["Other"],
                "state": ["CA"],
            }
        )

        # Mock list_clip_boundaries with "Kern County" which is similar enough to "Kern"
        mock_catalog.list_clip_boundaries.return_value = {
            "counties": ["Kern County", "Los Angeles County"]
        }

        # Use "Kern" which should match "Kern County"
        with pytest.warns(UserWarning, match="Or did you mean one of these boundaries"):
            result = _validate_station_identifier("Kern")
            assert result is False

    @patch("climakitae.new_core.param_validation.clip_param_validator.DataCatalog")
    def test_validate_station_no_data_available_returns_false(
        self, mock_data_catalog_class
    ):
        """Test _validate_station_identifier with no data available returns False."""
        mock_catalog = MagicMock()
        mock_data_catalog_class.return_value = mock_catalog
        # Return None for stations
        mock_catalog.get.return_value = None

        with pytest.warns(UserWarning, match="Station data is not available"):
            result = _validate_station_identifier("KSAC")
            assert result is False

    @patch("climakitae.new_core.param_validation.clip_param_validator.DataCatalog")
    def test_validate_station_multiple_matches_returns_false(
        self, mock_data_catalog_class
    ):
        """Test _validate_station_identifier with multiple matches returns False."""
        mock_catalog = MagicMock()
        mock_data_catalog_class.return_value = mock_catalog

        # Return multiple matching stations
        mock_catalog.get.return_value = pd.DataFrame(
            {
                "station": ["SACRAMENTO EXECUTIVE AIRPORT", "SACRAMENTO INTERNATIONAL"],
                "ID": ["KSAC", "KSAC2"],
                "city": ["Sacramento", "Sacramento"],
                "state": ["CA", "CA"],
            }
        )

        with pytest.warns(UserWarning, match="Multiple stations match"):
            result = _validate_station_identifier("SACRAMENTO")
            assert result is False

    @patch("climakitae.new_core.param_validation.clip_param_validator.DataCatalog")
    def test_validate_station_exception_returns_false(self, mock_data_catalog_class):
        """Test _validate_station_identifier with exception returns False."""
        mock_catalog = MagicMock()
        mock_data_catalog_class.return_value = mock_catalog

        # Raise exception during get
        mock_catalog.get.side_effect = Exception("Database error")

        with pytest.warns(UserWarning, match="Error validating station identifier"):
            result = _validate_station_identifier("KSAC")
            assert result is False


class TestValidateBoundaryKeyString:
    """Test class for _validate_boundary_key_string function.

    Tests validation of boundary keys including case sensitivity and
    invalid characters.
    """

    def test_validate_valid_boundary_key_returns_true(self, mock_boundaries):
        """Test _validate_boundary_key_string with valid key returns True."""
        result = _validate_boundary_key_string("CA")
        assert result is True

    def test_validate_too_long_boundary_key_returns_false(self):
        """Test _validate_boundary_key_string with excessively long key returns False."""
        long_key = "x" * 201
        with pytest.warns(UserWarning, match="Boundary key is too long"):
            result = _validate_boundary_key_string(long_key)
            assert result is False

    def test_validate_boundary_key_with_invalid_chars_returns_false(self):
        """Test _validate_boundary_key_string with invalid characters returns False."""
        with pytest.warns(UserWarning, match="contains invalid characters"):
            result = _validate_boundary_key_string("CA<>")
            assert result is False

    @patch(
        "climakitae.new_core.param_validation.clip_param_validator._warn_about_case_sensitivity"
    )
    def test_validate_boundary_key_calls_case_sensitivity_check(self, mock_warn):
        """Test _validate_boundary_key_string calls case sensitivity warning."""
        mock_warn.return_value = True
        result = _validate_boundary_key_string("ca")
        assert result is True
        mock_warn.assert_called_once_with("ca")


class TestWarnAboutCaseSensitivity:
    """Test class for _warn_about_case_sensitivity function.

    Tests case sensitivity warnings and suggestions for boundary keys.
    """

    @patch("climakitae.new_core.param_validation.clip_param_validator.DataCatalog")
    def test_warn_exact_match_returns_true(self, mock_data_catalog_class):
        """Test _warn_about_case_sensitivity with exact match returns True."""
        mock_catalog = MagicMock()
        mock_data_catalog_class.return_value = mock_catalog
        mock_catalog.list_clip_boundaries.return_value = {"states": ["CA", "NV"]}

        result = _warn_about_case_sensitivity("CA")
        assert result is True

    @patch("climakitae.new_core.param_validation.clip_param_validator.DataCatalog")
    def test_warn_case_mismatch_warns_and_returns_false(self, mock_data_catalog_class):
        """Test _warn_about_case_sensitivity with case mismatch warns."""
        mock_catalog = MagicMock()
        mock_data_catalog_class.return_value = mock_catalog
        mock_catalog.list_clip_boundaries.return_value = {"states": ["CA", "NV"]}

        with pytest.warns(UserWarning, match="Did you mean"):
            result = _warn_about_case_sensitivity("ca")
            assert result is False

    @patch("climakitae.new_core.param_validation.clip_param_validator.DataCatalog")
    def test_warn_no_match_warns_and_returns_false(self, mock_data_catalog_class):
        """Test _warn_about_case_sensitivity with no match warns."""
        mock_catalog = MagicMock()
        mock_data_catalog_class.return_value = mock_catalog
        mock_catalog.list_clip_boundaries.return_value = {"states": ["CA", "NV"]}

        with pytest.warns(UserWarning, match="does not match any known boundary keys"):
            result = _warn_about_case_sensitivity("INVALID")
            assert result is False

    @patch("climakitae.new_core.param_validation.clip_param_validator.DataCatalog")
    def test_warn_lowercase_state_abbreviation_adds_hint(self, mock_data_catalog_class):
        """Test _warn_about_case_sensitivity with lowercase state abbreviation adds hint to suggestion warning."""
        mock_catalog = MagicMock()
        mock_data_catalog_class.return_value = mock_catalog
        # Return boundaries list that doesn't include lowercase version
        mock_catalog.list_clip_boundaries.return_value = {"states": ["CA", "NV"]}

        with pytest.warns(
            UserWarning, match="all lowercase.*should probably be uppercase"
        ):
            result = _warn_about_case_sensitivity("ca")
            assert result is False

    @patch("climakitae.new_core.param_validation.clip_param_validator.DataCatalog")
    def test_warn_county_incorrect_capitalization_adds_hint(
        self, mock_data_catalog_class
    ):
        """Test _warn_about_case_sensitivity with incorrect county capitalization adds hint to suggestion warning."""
        mock_catalog = MagicMock()
        mock_data_catalog_class.return_value = mock_catalog
        # Return boundaries list that doesn't include the incorrect capitalization
        mock_catalog.list_clip_boundaries.return_value = {
            "counties": ["Los Angeles County", "San Diego County"]
        }

        with pytest.warns(UserWarning, match="County names typically end with"):
            result = _warn_about_case_sensitivity("los angeles county")
            assert result is False


class TestValidateDictValues:
    """Test dict values with 'boundaries' or 'points'."""

    @pytest.mark.parametrize("separated", [True, False, None])
    def test_validate_dict_boundaries_returns_true(self, mock_boundaries, separated):
        """Test a boundaries dict with and without 'separated'."""
        value = {"boundaries": ["CA", "OR"]}
        if separated is not None:
            value["separated"] = separated
        assert validate_clip_param(value) is True

    def test_validate_dict_missing_boundaries_or_points_key(self):
        """Test a dict without 'boundaries' or 'points' is rejected."""
        with pytest.warns(
            UserWarning, match="must contain 'boundaries' or 'points' key"
        ):
            assert validate_clip_param({"separated": True}) is False

    def test_validate_dict_both_boundaries_and_points(self):
        """Test a dict with both keys is rejected."""
        with pytest.warns(UserWarning, match="cannot contain both"):
            result = validate_clip_param(
                {"boundaries": ["CA"], "points": [(37.7749, -122.4194)]}
            )
        assert result is False

    @pytest.mark.parametrize(
        "value, message",
        [
            ({"boundaries": "CA"}, "'boundaries' must be a list"),
            ({"boundaries": [123, "CA"]}, "'boundaries' must be a list"),
            ({"boundaries": []}, "'boundaries' must not be empty"),
            ({"boundaries": ["CA"], "separated": "yes"}, "'separated' must be a"),
            ({"points": []}, "'points' must be a non-empty list"),
            ({"points": (37.7749, -122.4194)}, "'points' must be a non-empty list"),
            ({"points": [(37.7749, -122.4194, 100.0)]}, "must be two numbers"),
        ],
    )
    def test_validate_dict_bad_shape_returns_false(self, value, message):
        """Test dict shape errors become warnings."""
        with pytest.warns(UserWarning, match=message):
            assert validate_clip_param(value) is False

    def test_validate_dict_single_boundary_with_separated_warns(self, mock_boundaries):
        """Test separated=True with one boundary warns but is valid."""
        with pytest.warns(UserWarning, match="single boundary has no effect"):
            assert validate_clip_param({"boundaries": ["CA"], "separated": True})

    def test_validate_dict_single_point_with_separated_warns(self):
        """Test separated=True with one point warns but is valid."""
        with pytest.warns(UserWarning, match="single point has no effect"):
            assert validate_clip_param(
                {"points": [(37.7749, -122.4194)], "separated": True}
            )

    def test_validate_dict_unknown_keys_warns(self, mock_boundaries):
        """Test unknown keys warn but the value is still valid."""
        with pytest.warns(UserWarning, match="Unknown keys"):
            assert validate_clip_param(
                {"boundaries": ["CA", "OR"], "unknown_key": "value"}
            )

    def test_validate_dict_valid_points(self):
        """Test a points dict with numpy floats and [lat, lon] lists."""
        value = {
            "points": [
                (np.float64(37.7749), np.float64(-122.4194)),
                [34.0522, -118.2437],
            ],
            "separated": True,
        }
        assert validate_clip_param(value) is True

    def test_validate_dict_points_invalid_coordinate_values(self):
        """Test a points dict with latitude out of range."""
        with pytest.warns(UserWarning, match="Latitude must be between"):
            assert validate_clip_param({"points": [(100.0, -122.4194)]}) is False
