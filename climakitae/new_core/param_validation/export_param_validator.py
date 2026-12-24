"""
Validator for parameters provided to Export Processor.
"""

from __future__ import annotations

import logging
import string
from typing import Any, Dict

from climakitae.core.constants import UNSET
from climakitae.new_core.param_validation.abc_param_validation import (
    register_processor_validator,
)
from climakitae.new_core.param_validation.param_validation_tools import (
    _get_closest_options,
)

# Module logger
logger = logging.getLogger(__name__)

_INVALID_FILENAME_CHARS = ("<", ">", ":", '"', "|", "?", "*")
_TEMPLATE_PLACEHOLDERS = ("filename", "name", "lat", "lon")


@register_processor_validator("export")
def validate_export_param(
    value: Any,
    **_kwargs: Any,
) -> bool:
    """
    Validate parameters passed to Export Processor.

    The checks live in ``check_export_params``, which the Export processor
    also calls. File conflicts are handled when the file is written, by
    ``Export.export_single``.

    Parameters
    ----------
    value : Any
        Export configuration parameters (expected to be a dictionary)

    Returns
    -------
    bool
        True if parameters are valid, False otherwise

    Raises
    ------
    ValueError
        If parameters are invalid and cannot be corrected
    TypeError
        If parameter types are incorrect
    """

    if value is None or value is UNSET:
        logger.warning(
            "Export parameters cannot be None. Using default export configuration."
        )
        return True  # Will use defaults

    if not isinstance(value, dict):
        logger.warning(
            "Export parameters must be a dictionary, got %s.",
            type(value).__name__,
        )
        return False

    try:
        check_export_params(value)
    except (ValueError, TypeError) as e:
        logger.warning("Export parameter validation failed: %s", str(e))
        return False

    return True


def check_export_params(params: Dict[str, Any]) -> None:
    """
    Check and normalize Export processor parameters.

    This is the single definition of valid export settings. Both the
    registered ``export`` validator and the ``Export`` processor call it.

    Parameters
    ----------
    params : Dict[str, Any]
        Export parameters dictionary. A recognized variant of ``file_format``
        (for example ``"nc"``) is replaced in place with its canonical name.

    Raises
    ------
    ValueError
        If any parameter has an invalid type or value.
    """
    _validate_filename_param(params)
    _validate_file_format_param(params)
    _validate_mode_param(params)
    _validate_export_method_param(params)
    _validate_boolean_params(params)
    _validate_filename_template_param(params)
    _validate_optional_filename_params(params)
    _validate_format_mode_compatibility(params)


def _validate_filename_param(params: Dict[str, Any]) -> None:
    """
    Validate the filename parameter.

    Parameters
    ----------
    params : Dict[str, Any]
        Export parameters dictionary

    Raises
    ------
    ValueError
        If filename is invalid
    """
    filename = params.get("filename", "dataexport")

    if not isinstance(filename, str):
        raise ValueError(f"filename must be a string, got {type(filename).__name__}")

    if not filename.strip():
        raise ValueError("filename cannot be empty or whitespace-only")

    _check_filename_chars(filename, "filename")


def _check_filename_chars(name: str, param_name: str) -> None:
    """
    Reject characters that are not portable in output file names.

    Path separators are allowed: the Export processor writes to the full
    path, relative to the working directory.

    Parameters
    ----------
    name : str
        File name or path to check.
    param_name : str
        Name of the export parameter, used in the error message.

    Raises
    ------
    ValueError
        If ``name`` contains a character from ``_INVALID_FILENAME_CHARS``.
    """
    if any(char in name for char in _INVALID_FILENAME_CHARS):
        raise ValueError(
            f"{param_name} contains invalid characters. "
            f"Avoid: {', '.join(_INVALID_FILENAME_CHARS)}"
        )


def _validate_file_format_param(params: Dict[str, Any]) -> None:
    """
    Validate and auto-correct the file_format parameter.

    This function attempts to infer the intended file format from common
    variations, typos, and abbreviations. If a match is found, it updates
    the params dict in place and logs an informational message.

    Parameters
    ----------
    params : Dict[str, Any]
        Export parameters dictionary (modified in place if correction needed)

    Raises
    ------
    ValueError
        If file_format cannot be inferred
    """
    file_format = params.get("file_format", "NetCDF")
    valid_formats = ["netcdf", "zarr", "csv"]

    if not isinstance(file_format, str):
        raise ValueError(
            f"file_format must be a string, got {type(file_format).__name__}"
        )

    # Check if already valid (case-insensitive)
    if file_format.lower() in valid_formats:
        return

    # Try to infer the intended format
    inferred = _infer_file_format(file_format)

    if inferred:
        logger.info(
            "Interpreted file_format '%s' as '%s'.",
            file_format,
            inferred.upper(),
        )
        # Update params in place so the processor gets the corrected value
        params["file_format"] = inferred.capitalize()
        return

    # Could not infer - raise error with suggestions
    closest_options = _get_closest_options(file_format.lower(), valid_formats)
    error_msg = (
        f'file_format "{file_format}" is not valid. Valid options: {valid_formats}'
    )

    if closest_options:
        error_msg += f". Did you mean: {closest_options[0]}?"

    raise ValueError(error_msg)


def _infer_file_format(user_input: str) -> str | None:
    """
    Infer the intended file format from user input.

    Handles common variations, typos, abbreviations, and alternative names
    for supported file formats.

    Parameters
    ----------
    user_input : str
        The user-provided file format string

    Returns
    -------
    str | None
        The canonical format name ("netcdf", "zarr", or "csv") if inferred,
        None if no match could be determined
    """
    normalized = user_input.lower().strip()

    # NetCDF variations and common typos
    netcdf_patterns = [
        "netcdf",
        "netcdf4",
        "netcdf-4",
        "netcdf3",
        "netcdf-3",
        "nc",
        "nc4",
        "ncdf",
        "ntcdf",  # common typo
        "netcd",  # truncated
        "netcf",  # typo
        "necdf",  # typo
        "nectdf",  # typo
        "netcdf4",
        "net-cdf",
        "net_cdf",
        "cdf",
        "hdf",  # sometimes confused
        "hdf5",  # sometimes confused (netcdf4 uses hdf5)
    ]

    # Zarr variations
    zarr_patterns = [
        "zarr",
        "zar",  # truncated
        "zarrs",
        "zarray",
        "z",
        "zr",
        "zarrr",  # typo
        "zarr3",
        "zarr2",
    ]

    # CSV variations
    csv_patterns = [
        "csv",
        "csv.gz",
        "csvgz",
        "csv_gz",
        "csv-gz",
        "gzip",
        "gzipped",
        "comma",
        "commaseparated",
        "comma-separated",
        "comma_separated",
        "text",
        "txt",
        "tsv",  # close enough, we only support csv
        "delimited",
    ]

    if normalized in netcdf_patterns:
        return "netcdf"
    if normalized in zarr_patterns:
        return "zarr"
    if normalized in csv_patterns:
        return "csv"

    # Try fuzzy matching with difflib for anything else
    all_patterns = {
        "netcdf": netcdf_patterns,
        "zarr": zarr_patterns,
        "csv": csv_patterns,
    }

    # Check if input is similar to any pattern
    import difflib

    for canonical, patterns in all_patterns.items():
        matches = difflib.get_close_matches(normalized, patterns, n=1, cutoff=0.6)
        if matches:
            return canonical

    return None


def _validate_mode_param(params: Dict[str, Any]) -> None:
    """
    Validate the mode parameter.

    Parameters
    ----------
    params : Dict[str, Any]
        Export parameters dictionary

    Raises
    ------
    ValueError
        If mode is invalid
    """
    mode = params.get("mode", "local")
    valid_modes = ["local", "s3"]

    if not isinstance(mode, str):
        raise ValueError(f"mode must be a string, got {type(mode).__name__}")

    if mode.lower() not in valid_modes:
        closest_options = _get_closest_options(mode.lower(), valid_modes)
        error_msg = f'mode "{mode}" is not valid. Valid options: {valid_modes}'

        if closest_options:
            error_msg += f". Did you mean: {closest_options[0]}?"

        raise ValueError(error_msg)


def _validate_export_method_param(params: Dict[str, Any]) -> None:
    """
    Validate the export_method parameter.

    Parameters
    ----------
    params : Dict[str, Any]
        Export parameters dictionary

    Raises
    ------
    ValueError
        If export_method is invalid
    """
    export_method = params.get("export_method", "data")
    valid_methods = ["data", "raw", "calculate", "both", "skip_existing", "none"]

    if not isinstance(export_method, str):
        raise ValueError(
            f"export_method must be a string, got {type(export_method).__name__}"
        )

    if export_method.lower() not in valid_methods:
        closest_options = _get_closest_options(export_method.lower(), valid_methods)
        error_msg = f'export_method "{export_method}" is not valid. Valid options: {valid_methods}'

        if closest_options:
            error_msg += f". Did you mean: {closest_options[0]}?"

        raise ValueError(error_msg)


def _validate_boolean_params(params: Dict[str, Any]) -> None:
    """
    Validate boolean parameters.

    Parameters
    ----------
    params : Dict[str, Any]
        Export parameters dictionary

    Raises
    ------
    ValueError
        If boolean parameters are invalid
    """
    boolean_params = ["separated", "location_based_naming", "fail_on_error"]

    for param_name in boolean_params:
        if param_name not in params:
            continue
        value = params[param_name]
        if not isinstance(value, bool):
            raise ValueError(
                f"{param_name} must be a boolean, got {type(value).__name__}"
            )


def _validate_optional_filename_params(params: Dict[str, Any]) -> None:
    """
    Validate the optional raw_filename and calc_filename parameters.

    Parameters
    ----------
    params : Dict[str, Any]
        Export parameters dictionary

    Raises
    ------
    ValueError
        If raw_filename or calc_filename is set and is not a string, or
        contains invalid file name characters
    """
    for param_name in ["raw_filename", "calc_filename"]:
        value = params.get(param_name)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError(
                f"{param_name} must be a string or None, got {type(value).__name__}"
            )
        _check_filename_chars(value, param_name)


def _validate_filename_template_param(params: Dict[str, Any]) -> None:
    """
    Validate the filename_template parameter.

    Parameters
    ----------
    params : Dict[str, Any]
        Export parameters dictionary

    Raises
    ------
    ValueError
        If filename_template is not a string, is empty, cannot be formatted,
        uses a placeholder other than those in ``_TEMPLATE_PLACEHOLDERS``,
        or contains invalid file name characters
    """
    template = params.get("filename_template")

    if template is None:
        return  # Optional parameter

    if not isinstance(template, str):
        raise ValueError(
            f"filename_template must be a string, got {type(template).__name__}"
        )

    if not template.strip():
        raise ValueError("filename_template cannot be empty or whitespace-only")

    # Export fills the template with str.format, so anything format cannot
    # fill would fail only after the data is loaded.
    try:
        fields = [
            field
            for _, field, _, _ in string.Formatter().parse(template)
            if field is not None
        ]
    except ValueError as e:
        raise ValueError(f"filename_template is not a valid template: {e}") from e

    invalid_placeholders = [
        f"{{{field}}}" for field in fields if field not in _TEMPLATE_PLACEHOLDERS
    ]
    if invalid_placeholders:
        valid = ", ".join(f"{{{p}}}" for p in _TEMPLATE_PLACEHOLDERS)
        raise ValueError(
            f"filename_template contains unrecognized placeholders: "
            f"{', '.join(invalid_placeholders)}. Valid placeholders are: {valid}"
        )

    try:
        literal_text = template.format(**{p: "" for p in _TEMPLATE_PLACEHOLDERS})
    except ValueError as e:
        raise ValueError(f"filename_template is not a valid template: {e}") from e
    _check_filename_chars(literal_text, "filename_template")


def _validate_format_mode_compatibility(params: Dict[str, Any]) -> None:
    """
    Validate compatibility between file_format and mode parameters.

    Parameters
    ----------
    params : Dict[str, Any]
        Export parameters dictionary

    Raises
    ------
    ValueError
        If format and mode are incompatible
    """
    file_format = params.get("file_format", "NetCDF").lower()
    mode = params.get("mode", "local").lower()

    # S3 export only works with Zarr
    if mode == "s3" and file_format != "zarr":
        raise ValueError(
            'S3 export (mode="s3") is only supported with Zarr format. '
            'Use file_format="Zarr" or mode="local".'
        )
