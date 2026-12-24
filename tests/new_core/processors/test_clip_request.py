"""
Unit tests for climakitae/new_core/processors/clip_request.py

The classifier decides what a ``clip`` value asks for by its shape only. Both
the clip validator and the ``Clip`` processor use it, so these tests hold the
shape rules in one place.
"""

import geopandas as gpd
import numpy as np
import pytest

from climakitae.new_core.processors.clip_request import (
    ClipKind,
    ClipRequest,
    classify_clip_value,
    is_file_path_like,
)


class TestClassifyStrings:
    """Test the file, station, then boundary order for strings."""

    @pytest.mark.parametrize(
        "value, kind",
        [
            ("CA", ClipKind.BOUNDARY),
            ("  Los Angeles County ", ClipKind.BOUNDARY),
            ("Burbank/Glendale", ClipKind.BOUNDARY),
            ("Tribal Area: Maricopa (Ak-Chin)", ClipKind.BOUNDARY),
            ("KSAC", ClipKind.STATION),
            ("Sacramento (KSAC)", ClipKind.STATION),
            ("data/boundaries.shp", ClipKind.FILE),
        ],
    )
    def test_string_kind(self, value, kind):
        """Test each string form, with surrounding whitespace removed."""
        assert classify_clip_value(value) == ClipRequest(kind, value.strip())

    def test_file_wins_over_station(self, tmp_path):
        """Test an existing path is a file even if its name looks like a station."""
        path = tmp_path / "KSAC"
        path.mkdir()
        assert classify_clip_value(str(path)).kind is ClipKind.FILE

    def test_empty_string_raises(self):
        """Test a whitespace-only string is a shape error."""
        with pytest.raises(ValueError, match="Empty or whitespace-only"):
            classify_clip_value("  ")


class TestClassifyListsAndTuples:
    """Test list and tuple shapes."""

    def test_names_are_boundaries_unless_all_stations(self):
        """Test a list is STATIONS only when every item looks like a station."""
        assert classify_clip_value(["KSAC", "KSFO"]).kind is ClipKind.STATIONS
        assert classify_clip_value(["KSAC", "CA"]).kind is ClipKind.BOUNDARIES

    def test_points_are_normalized_to_float_tuples(self):
        """Test tuple and list pairs, ints and numpy floats, become float tuples."""
        request = classify_clip_value([(37, -122), [np.float64(34.5), -118.0]])
        assert request == ClipRequest(ClipKind.POINTS, ((37.0, -122.0), (34.5, -118.0)))

    def test_point_and_bbox_tuples(self):
        """Test a pair of numbers is a point and a pair of pairs is a bbox."""
        assert classify_clip_value((37, -122)) == ClipRequest(
            ClipKind.POINT, (37.0, -122.0)
        )
        assert classify_clip_value(((32, 42), [-124, -114])) == ClipRequest(
            ClipKind.BBOX, ((32.0, 42.0), (-124.0, -114.0))
        )

    @pytest.mark.parametrize(
        "value, message",
        [
            ([], "Empty list"),
            (["CA", 1], "Found item types"),
            ([37.0, -122.0], "Found item types"),
            ([(True, False)], "Found item types"),
            ([((32, 42), (-124, -114))], "list of bounding boxes"),
            ((32.0, -124.0, 42.0), "A clip tuple must be"),
            (((32.0, 42.0), -120.0), "A clip tuple must be"),
            (123, "Invalid value type for clipping"),
            (None, "Invalid value type for clipping"),
        ],
    )
    def test_bad_shapes_raise(self, value, message):
        """Test shapes that Clip cannot use raise ValueError."""
        with pytest.raises(ValueError, match=message):
            classify_clip_value(value)


class TestClassifyDicts:
    """Test the dict form with 'boundaries' or 'points'."""

    def test_boundaries_dict_keeps_options(self):
        """Test separated and persist carry through from the dict."""
        request = classify_clip_value(
            {"boundaries": ["CA", "OR"], "separated": True, "persist": False}
        )
        assert request == ClipRequest(
            ClipKind.BOUNDARIES, ("CA", "OR"), separated=True, persist=False
        )

    def test_boundaries_dict_of_stations(self):
        """Test a boundaries dict of station codes becomes STATIONS."""
        request = classify_clip_value({"boundaries": ["KSAC", "KSFO"]})
        assert request.kind is ClipKind.STATIONS
        assert request.persist is None

    def test_points_dict_accepts_lists(self):
        """Test [lat, lon] lists in a points dict become float tuples."""
        request = classify_clip_value({"points": [[37, -122]], "separated": True})
        assert request == ClipRequest(
            ClipKind.POINTS, ((37.0, -122.0),), separated=True
        )

    @pytest.mark.parametrize(
        "value, message",
        [
            ({"separated": True}, "must contain 'boundaries' or 'points'"),
            ({"boundaries": ["CA"], "points": [(1, 2)]}, "cannot contain both"),
            ({"boundaries": ["CA"], "separated": "yes"}, "'separated' must be"),
            ({"boundaries": "CA"}, "'boundaries' must be a list"),
            ({"points": [(1, 2, 3)]}, "must be two numbers"),
        ],
    )
    def test_bad_dicts_raise(self, value, message):
        """Test dict shape errors raise ValueError."""
        with pytest.raises(ValueError, match=message):
            classify_clip_value(value)


class TestIsFilePathLike:
    """Test geospatial file detection."""

    @pytest.mark.parametrize(
        "value, expected",
        [
            ("data/boundaries.shp", True),
            ("REGIONS.GeoJSON", True),
            ("Burbank/Glendale", False),
            ("directory/file", False),
            ("Los Angeles County", False),
        ],
    )
    def test_extension_decides_for_missing_paths(self, value, expected):
        """Test a missing path is a file only with a geospatial extension."""
        assert is_file_path_like(value) is expected

    def test_existing_path_without_extension(self, tmp_path):
        """Test an existing path is a file without an extension."""
        assert is_file_path_like(str(tmp_path)) is True


def test_geodataframe_passes_through():
    """Test a GeoDataFrame is kept as the target."""
    gdf = gpd.GeoDataFrame(geometry=[])
    request = classify_clip_value(gdf)
    assert request.kind is ClipKind.GEODATAFRAME
    assert request.target is gdf
