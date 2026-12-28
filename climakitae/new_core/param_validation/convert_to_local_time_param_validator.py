"""
Validator for parameters provided to Convert to Local Time processor.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from climakitae.new_core.param_validation.abc_param_validation import (
    register_processor_validator,
)
from climakitae.new_core.param_validation.param_validation_tools import (
    _validate_option_keys,
)

# Module logger
logger = logging.getLogger(__name__)


@register_processor_validator("convert_to_local_time")
def validate_convert_to_local_time_param(
    value: Mapping[str, Any], **kwargs: Any
) -> bool:  # noqa: ARG001
    """Validate the parameters provided to the ConvertToLocalTime Processor.

    Parameters
    ----------
    value : Mapping[str, Any]
        The configuration dictionary to validate. Expected keys:
        - convert : str
            The value to control leap day dropping behavior. Supported values:
            "yes": Convert time to local time
            "no" (default): Keep original timezone
        - reindex_time_axis : str
            Set to "yes" to fix time stamps affected by daylight savings time.
            Default value is "no".

    Returns
    -------
    bool
        True if all parameters are valid, False otherwise

    """
    if not isinstance(value, Mapping):
        logger.warning("ConvertToLocalTime Processor expects a mapping.")
        return False
    if not _validate_option_keys(
        value, "convert_to_local_time", {"convert", "reindex_time_axis"}
    ):
        return False

    valid_values = ["yes", "no"]

    for setting in value:
        if not isinstance(value[setting], str):
            msg = (
                "\nConvertToLocalTime Processor expects string values. "
                "\nPlease check the configuration."
            )
            logger.warning(msg)
            return False

        if value[setting] not in valid_values:
            msg = (
                f"\n\nInvalid value '{value[setting]}' for ConvertToLocalTime Processor '{setting}' setting. "
                f"\nSupported values are: {valid_values}"
            )
            logger.warning(msg)
            return False

    return True  # All parameters are valid
