"""
Unit tests for climakitae/new_core/param_validation/export_param_validator.py

This module contains comprehensive unit tests for the export parameter validation
functions that validate and normalize parameters for the Export processor.

Tests cover:

- Main validate_export_param function with various input types
- Filename parameter validation (type, empty, invalid characters)
- File format parameter validation with auto-correction
- Format inference from common variations and typos
- Mode parameter validation
- Export method parameter validation
- Boolean parameters validation
- Filename template validation
- Format/mode compatibility checks
"""

import logging
from unittest.mock import patch

import pytest

from climakitae.core.constants import UNSET
from climakitae.new_core.param_validation.export_param_validator import (
    _infer_file_format,
    _validate_boolean_params,
    _validate_export_method_param,
    _validate_file_format_param,
    _validate_filename_param,
    _validate_filename_template_param,
    _validate_format_mode_compatibility,
    _validate_mode_param,
    _validate_optional_filename_params,
    validate_export_param,
)


class TestValidateExportParam:
    """Test class for validate_export_param main entry point."""

    def test_validate_with_none_returns_true_with_warning(self, caplog):
        """Test validate_export_param with None returns True (uses defaults)."""
        with caplog.at_level(logging.WARNING):
            result = validate_export_param(None)
        assert result is True
        assert "Export parameters cannot be None" in caplog.text

    def test_validate_with_unset_returns_true_with_warning(self, caplog):
        """Test validate_export_param with UNSET returns True (uses defaults)."""
        with caplog.at_level(logging.WARNING):
            result = validate_export_param(UNSET)
        assert result is True
        assert "Export parameters cannot be None" in caplog.text

    def test_validate_with_non_dict_returns_false_with_warning(self, caplog):
        """Test validate_export_param with non-dict type returns False."""
        with caplog.at_level(logging.WARNING):
            result = validate_export_param("not a dict")
        assert result is False
        assert "Export parameters must be a dictionary" in caplog.text

    def test_validate_with_empty_dict_returns_true(self):
        """Test validate_export_param with empty dict uses defaults."""
        result = validate_export_param({})
        assert result is True

    def test_validate_with_valid_params_returns_true(self):
        """Test validate_export_param with valid parameters returns True."""
        params = {
            "filename": "test_output",
            "file_format": "NetCDF",
            "mode": "local",
            "export_method": "data",
        }
        result = validate_export_param(params)
        assert result is True

    def test_validate_with_invalid_params_returns_false(self, caplog):
        """Test validate_export_param with invalid parameters returns False."""
        params = {"file_format": "invalid_format_xyz"}
        with caplog.at_level(logging.WARNING):
            result = validate_export_param(params)
        assert result is False
        assert "Export parameter validation failed" in caplog.text


class TestValidateFilenameParam:
    """Test class for _validate_filename_param function."""

    def test_valid_filename(self):
        """Test with valid filename."""
        params = {"filename": "my_export_file"}
        # Should not raise
        _validate_filename_param(params)

    def test_default_filename_when_missing(self):
        """Test that default filename is used when not provided."""
        params = {}
        # Should not raise, uses default "dataexport"
        _validate_filename_param(params)

    def test_filename_non_string_raises_value_error(self):
        """Test that non-string filename raises ValueError."""
        params = {"filename": 12345}
        with pytest.raises(ValueError, match="filename must be a string"):
            _validate_filename_param(params)

    def test_filename_empty_string_raises_value_error(self):
        """Test that empty filename raises ValueError."""
        params = {"filename": ""}
        with pytest.raises(ValueError, match="filename cannot be empty"):
            _validate_filename_param(params)

    def test_filename_whitespace_only_raises_value_error(self):
        """Test that whitespace-only filename raises ValueError."""
        params = {"filename": "   "}
        with pytest.raises(ValueError, match="filename cannot be empty"):
            _validate_filename_param(params)

    @pytest.mark.parametrize(
        "invalid_char",
        ["<", ">", ":", '"', "|", "?", "*"],
        ids=["less_than", "greater_than", "colon", "quote", "pipe", "question", "star"],
    )
    def test_filename_with_invalid_characters_raises_value_error(self, invalid_char):
        """Test that filenames with invalid characters raise ValueError."""
        params = {"filename": f"test{invalid_char}file"}
        with pytest.raises(ValueError, match="filename contains invalid characters"):
            _validate_filename_param(params)

    def test_filename_with_path_separator_is_valid(self, caplog):
        """Test that a directory path is accepted without a warning."""
        params = {"filename": "path/to/file"}
        with caplog.at_level(logging.WARNING):
            _validate_filename_param(params)
        assert caplog.text == ""


class TestValidateFileFormatParam:
    """Test class for _validate_file_format_param function."""

    @pytest.mark.parametrize(
        "valid_format",
        ["netcdf", "NetCDF", "NETCDF", "zarr", "Zarr", "ZARR", "csv", "CSV"],
        ids=[
            "netcdf_lower",
            "netcdf_title",
            "netcdf_upper",
            "zarr_lower",
            "zarr_title",
            "zarr_upper",
            "csv_lower",
            "csv_upper",
        ],
    )
    def test_valid_file_formats(self, valid_format):
        """Test that valid file formats pass validation."""
        params = {"file_format": valid_format}
        # Should not raise
        _validate_file_format_param(params)

    def test_default_format_when_missing(self):
        """Test that default file format is used when not provided."""
        params = {}
        # Should not raise, uses default "NetCDF"
        _validate_file_format_param(params)

    def test_file_format_non_string_raises_value_error(self):
        """Test that non-string file_format raises ValueError."""
        params = {"file_format": 123}
        with pytest.raises(ValueError, match="file_format must be a string"):
            _validate_file_format_param(params)

    def test_invalid_format_raises_value_error(self):
        """Test that completely invalid format raises ValueError."""
        params = {"file_format": "invalid_format_xyz"}
        with pytest.raises(ValueError, match="is not valid"):
            _validate_file_format_param(params)

    def test_invalid_format_with_suggestion(self):
        """Test that invalid format with close match shows suggestion."""
        # Mock _infer_file_format to return None so we hit the suggestion branch
        with patch(
            "climakitae.new_core.param_validation.export_param_validator._infer_file_format",
            return_value=None,
        ):
            params = {"file_format": "netcdf2"}  # Close to netcdf
            with pytest.raises(ValueError, match="Did you mean"):
                _validate_file_format_param(params)

    @pytest.mark.parametrize(
        "typo_format,expected_corrected",
        [
            ("nc", "Netcdf"),
            ("nc4", "Netcdf"),
            ("hdf5", "Netcdf"),
            ("zar", "Zarr"),
            ("txt", "Csv"),
            ("comma", "Csv"),
        ],
        ids=["nc", "nc4", "hdf5", "zar", "txt", "comma"],
    )
    def test_format_auto_correction(self, typo_format, expected_corrected, caplog):
        """Test that common typos and variations are auto-corrected."""
        params = {"file_format": typo_format}
        with caplog.at_level(logging.INFO, logger="climakitae"):
            _validate_file_format_param(params)
        # Check that the params were updated in place
        assert params["file_format"] == expected_corrected
        assert "Interpreted" in caplog.text


class TestInferFileFormat:
    """Test class for _infer_file_format function."""

    @pytest.mark.parametrize(
        "input_format",
        ["netcdf", "netcdf4", "netcdf-4", "nc", "nc4", "ncdf", "hdf", "hdf5", "cdf"],
        ids=[
            "netcdf",
            "netcdf4",
            "netcdf-4",
            "nc",
            "nc4",
            "ncdf",
            "hdf",
            "hdf5",
            "cdf",
        ],
    )
    def test_infer_netcdf_formats(self, input_format):
        """Test inferring NetCDF format from various inputs."""
        result = _infer_file_format(input_format)
        assert result == "netcdf"

    @pytest.mark.parametrize(
        "input_format",
        ["zarr", "zar", "zarrs", "zarray", "z", "zr"],
        ids=["zarr", "zar", "zarrs", "zarray", "z", "zr"],
    )
    def test_infer_zarr_formats(self, input_format):
        """Test inferring Zarr format from various inputs."""
        result = _infer_file_format(input_format)
        assert result == "zarr"

    @pytest.mark.parametrize(
        "input_format",
        ["csv", "csv.gz", "comma", "txt", "text", "delimited"],
        ids=["csv", "csv.gz", "comma", "txt", "text", "delimited"],
    )
    def test_infer_csv_formats(self, input_format):
        """Test inferring CSV format from various inputs."""
        result = _infer_file_format(input_format)
        assert result == "csv"

    def test_infer_returns_none_for_unknown(self):
        """Test that unknown formats return None."""
        result = _infer_file_format("completely_unknown_format_xyz")
        assert result is None

    def test_infer_uses_fuzzy_matching(self):
        """Test that fuzzy matching works for close variations."""
        # netcdf_close should match netcdf via difflib fuzzy matching
        result = _infer_file_format("netcdf4classic")
        # Should match to netcdf via fuzzy matching on 'netcdf4' pattern
        assert result == "netcdf"


class TestValidateModeParam:
    """Test class for _validate_mode_param function."""

    @pytest.mark.parametrize(
        "valid_mode",
        ["local", "Local", "LOCAL", "s3", "S3"],
        ids=["local_lower", "local_title", "local_upper", "s3_lower", "s3_upper"],
    )
    def test_valid_modes(self, valid_mode):
        """Test that valid modes pass validation."""
        params = {"mode": valid_mode}
        # Should not raise
        _validate_mode_param(params)

    def test_default_mode_when_missing(self):
        """Test that default mode is used when not provided."""
        params = {}
        # Should not raise, uses default "local"
        _validate_mode_param(params)

    def test_mode_non_string_raises_value_error(self):
        """Test that non-string mode raises ValueError."""
        params = {"mode": 123}
        with pytest.raises(ValueError, match="mode must be a string"):
            _validate_mode_param(params)

    def test_invalid_mode_raises_value_error(self):
        """Test that invalid mode raises ValueError."""
        params = {"mode": "cloud"}
        with pytest.raises(ValueError, match="is not valid"):
            _validate_mode_param(params)

    def test_invalid_mode_with_suggestion(self):
        """Test that invalid mode with close match shows suggestion."""
        params = {"mode": "locl"}  # Close to local
        with pytest.raises(ValueError, match="Did you mean"):
            _validate_mode_param(params)


class TestValidateExportMethodParam:
    """Test class for _validate_export_method_param function."""

    @pytest.mark.parametrize(
        "valid_method",
        ["data", "raw", "calculate", "both", "skip_existing", "none"],
        ids=["data", "raw", "calculate", "both", "skip_existing", "none"],
    )
    def test_valid_export_methods(self, valid_method):
        """Test that valid export methods pass validation."""
        params = {"export_method": valid_method}
        # Should not raise
        _validate_export_method_param(params)

    def test_default_export_method_when_missing(self):
        """Test that default export_method is used when not provided."""
        params = {}
        # Should not raise, uses default "data"
        _validate_export_method_param(params)

    def test_export_method_non_string_raises_value_error(self):
        """Test that non-string export_method raises ValueError."""
        params = {"export_method": 123}
        with pytest.raises(ValueError, match="export_method must be a string"):
            _validate_export_method_param(params)

    def test_invalid_export_method_raises_value_error(self):
        """Test that invalid export_method raises ValueError."""
        params = {"export_method": "invalid"}
        with pytest.raises(ValueError, match="is not valid"):
            _validate_export_method_param(params)

    def test_invalid_export_method_with_suggestion(self):
        """Test that invalid export_method with close match shows suggestion."""
        params = {"export_method": "dat"}  # Close to data
        with pytest.raises(ValueError, match="Did you mean"):
            _validate_export_method_param(params)


class TestValidateBooleanParams:
    """Test class for _validate_boolean_params function."""

    @pytest.mark.parametrize(
        "param_name",
        ["separated", "location_based_naming"],
        ids=["separated", "location_based_naming"],
    )
    def test_valid_boolean_true(self, param_name):
        """Test that True boolean values pass validation."""
        params = {param_name: True}
        # Should not raise
        _validate_boolean_params(params)

    @pytest.mark.parametrize(
        "param_name",
        ["separated", "location_based_naming"],
        ids=["separated", "location_based_naming"],
    )
    def test_valid_boolean_false(self, param_name):
        """Test that False boolean values pass validation."""
        params = {param_name: False}
        # Should not raise
        _validate_boolean_params(params)

    @pytest.mark.parametrize(
        "param_name", ["separated", "location_based_naming", "fail_on_error"]
    )
    def test_none_boolean_raises_value_error(self, param_name):
        """Test that an explicit None is rejected, as the Export processor did."""
        with pytest.raises(ValueError, match=f"{param_name} must be a boolean"):
            _validate_boolean_params({param_name: None})

    @pytest.mark.parametrize(
        "param_name,invalid_value",
        [
            ("separated", "true"),
            ("separated", 1),
            ("location_based_naming", "false"),
            ("location_based_naming", 0),
        ],
        ids=["separated_string", "separated_int", "location_string", "location_int"],
    )
    def test_non_boolean_raises_value_error(self, param_name, invalid_value):
        """Test that non-boolean values raise ValueError."""
        params = {param_name: invalid_value}
        with pytest.raises(ValueError, match=f"{param_name} must be a boolean"):
            _validate_boolean_params(params)


class TestValidateFilenameTemplateParam:
    """Test class for _validate_filename_template_param function."""

    def test_valid_template_with_filename_placeholder(self):
        """Test valid template with {filename} placeholder."""
        params = {"filename_template": "{filename}_output"}
        # Should not raise
        _validate_filename_template_param(params)

    def test_valid_template_with_all_placeholders(self):
        """Test valid template with all supported placeholders."""
        params = {"filename_template": "{filename}_{name}_{lat}_{lon}"}
        # Should not raise
        _validate_filename_template_param(params)

    def test_none_template_is_valid(self):
        """Test that None template is valid (optional parameter)."""
        params = {"filename_template": None}
        # Should not raise
        _validate_filename_template_param(params)

    def test_missing_template_is_valid(self):
        """Test that missing template is valid."""
        params = {}
        # Should not raise
        _validate_filename_template_param(params)

    def test_template_non_string_raises_value_error(self):
        """Test that non-string template raises ValueError."""
        params = {"filename_template": 123}
        with pytest.raises(ValueError, match="filename_template must be a string"):
            _validate_filename_template_param(params)

    def test_empty_template_raises_value_error(self):
        """Test that empty template raises ValueError."""
        params = {"filename_template": ""}
        with pytest.raises(ValueError, match="filename_template cannot be empty"):
            _validate_filename_template_param(params)

    def test_whitespace_template_raises_value_error(self):
        """Test that whitespace-only template raises ValueError."""
        params = {"filename_template": "   "}
        with pytest.raises(ValueError, match="filename_template cannot be empty"):
            _validate_filename_template_param(params)

    @pytest.mark.parametrize(
        "template,match",
        [
            ("{filename}_{invalid_placeholder}", "unrecognized placeholders"),
            ("{filename}_{}", "unrecognized placeholders"),
            ("{filename", "not a valid template"),
            ("{filename}*{lat}", "filename_template contains invalid characters"),
        ],
        ids=["unknown_name", "positional", "unbalanced_brace", "invalid_char"],
    )
    def test_unformattable_template_raises_value_error(self, template, match):
        """Test that a template Export cannot fill or write is rejected early."""
        with pytest.raises(ValueError, match=match):
            _validate_filename_template_param({"filename_template": template})


class TestValidateOptionalFilenameParams:
    """Test class for _validate_optional_filename_params function."""

    @pytest.mark.parametrize("param_name", ["raw_filename", "calc_filename"])
    def test_invalid_characters_raise_value_error(self, param_name):
        """Test that raw/calc filenames follow the filename character rules."""
        with pytest.raises(
            ValueError, match=f"{param_name} contains invalid characters"
        ):
            _validate_optional_filename_params({param_name: "bad?name"})


class TestValidateFormatModeCompatibility:
    """Test class for _validate_format_mode_compatibility function."""

    def test_local_mode_with_netcdf_valid(self):
        """Test that local mode with NetCDF is valid."""
        params = {"mode": "local", "file_format": "NetCDF"}
        # Should not raise
        _validate_format_mode_compatibility(params)

    def test_local_mode_with_zarr_valid(self):
        """Test that local mode with Zarr is valid."""
        params = {"mode": "local", "file_format": "Zarr"}
        # Should not raise
        _validate_format_mode_compatibility(params)

    def test_local_mode_with_csv_valid(self):
        """Test that local mode with CSV is valid."""
        params = {"mode": "local", "file_format": "CSV"}
        # Should not raise
        _validate_format_mode_compatibility(params)

    def test_s3_mode_with_zarr_valid(self):
        """Test that S3 mode with Zarr is valid."""
        params = {"mode": "s3", "file_format": "Zarr"}
        # Should not raise
        _validate_format_mode_compatibility(params)

    def test_s3_mode_with_netcdf_raises_value_error(self):
        """Test that S3 mode with NetCDF raises ValueError."""
        params = {"mode": "s3", "file_format": "NetCDF"}
        with pytest.raises(ValueError, match="S3 export.*only supported with Zarr"):
            _validate_format_mode_compatibility(params)

    def test_s3_mode_with_csv_raises_value_error(self):
        """Test that S3 mode with CSV raises ValueError."""
        params = {"mode": "s3", "file_format": "CSV"}
        with pytest.raises(ValueError, match="S3 export.*only supported with Zarr"):
            _validate_format_mode_compatibility(params)


class TestValidatorRegistration:
    """Test class for validator registration."""

    def test_export_validator_is_registered(self):
        """Test that export validator is registered in the registry."""
        from climakitae.new_core.param_validation.abc_param_validation import (
            _PROCESSOR_VALIDATOR_REGISTRY,
        )

        assert "export" in _PROCESSOR_VALIDATOR_REGISTRY
        assert _PROCESSOR_VALIDATOR_REGISTRY["export"] is validate_export_param
