"""Parameter validation module for climakitae.

This module provides a comprehensive framework for validating query parameters
used throughout the climakitae package. It includes:

- Abstract base class for parameter validation (`ParameterValidator`)
- Registry system for catalog and processor validators
- Validation logic for dataset queries and processing parameters
- Helper functions for finding closest matching options when validation fails

The validation system operates on two levels:
1. **Catalog validation**: Ensures query parameters match available datasets
2. **Processor validation**: Validates processing parameters for data transformations

Classes
-------
ParameterValidator
    Abstract base class defining the parameter validation interface.
    Subclasses must implement `is_valid_query()` method.

Functions
---------
register_catalog_validator
    Decorator for registering catalog validator classes.
register_processor_validator
    Decorator for registering processor validator classes.

Module Variables
----------------
_CATALOG_VALIDATOR_REGISTRY : dict
    Registry mapping validator names to catalog validator classes.
_PROCESSOR_VALIDATOR_REGISTRY : dict
    Registry mapping validator names to processor validator classes.

Examples
--------
>>> @register_catalog_validator("my_catalog")
... class MyCatalogValidator(ParameterValidator):
...     def is_valid_query(self, query):
...         # Implementation here
...         pass

"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import pandas as pd

from climakitae.core.constants import PROC_KEY, UNSET
from climakitae.new_core.data_access.data_access import DataCatalog
from climakitae.new_core.param_validation.param_validation_tools import (
    _coerce_to_dates,
    _get_closest_options,
    _validate_experimental_id_param,
)

_CATALOG_VALIDATOR_REGISTRY = {}
_PROCESSOR_VALIDATOR_REGISTRY = {}

# Module logger
logger = logging.getLogger(__name__)


def register_catalog_validator(
    name: str,
) -> Callable[["Type[ParameterValidator]"], "Type[ParameterValidator]"]:
    """Decorator to register a catalog validator class in the global registry.

    This decorator allows validator classes to be registered for use with
    specific catalog types. Registered validators can be retrieved and
    instantiated by name from the global registry.

    Parameters
    ----------
    name : str
        Unique name to register the validator under. This name will be used
        to look up the validator class in the registry.

    Returns
    -------
    function
        Decorator function that registers the class and returns it unchanged.

    Examples
    --------
    >>> @register_catalog_validator("my_catalog")
    ... class MyCatalogValidator(ParameterValidator):
    ...     def is_valid_query(self, query):
    ...         return self._is_valid_query(query)

    >>> # Later retrieval:
    >>> validator_class = _CATALOG_VALIDATOR_REGISTRY["my_catalog"]
    >>> validator = validator_class()

    Notes
    -----
    The registered class is stored in the module-level
    `_CATALOG_VALIDATOR_REGISTRY` dictionary.

    """

    def decorator(cls: Type[ParameterValidator]) -> Type[ParameterValidator]:
        _CATALOG_VALIDATOR_REGISTRY[name] = cls
        return cls

    return decorator


def register_processor_validator(
    name: str,
) -> Callable[["Type[ParameterValidator]"], "Type[ParameterValidator]"]:
    """Decorator to register a processor validator function in the global registry.

    This decorator allows processor validation functions to be registered for
    use with specific processing parameters. Registered validators can be
    retrieved and called by name from the global registry.

    Parameters
    ----------
    name : str
        Unique name to register the processor validator under. This should
        match the processor parameter name that the validator handles.

    Returns
    -------
    function
        Decorator function that registers the validator function and returns it unchanged.

    Examples
    --------
    >>> @register_processor_validator("spatial_subset")
    ... def validate_spatial_subset(value, query=None):
    ...     # Validation logic for spatial_subset processor
    ...     return isinstance(value, dict) and 'bounds' in value

    >>> # Later retrieval and use:
    >>> validator_func = _PROCESSOR_VALIDATOR_REGISTRY["spatial_subset"]
    >>> is_valid = validator_func(subset_params, query=user_query)

    Notes
    -----
    - The registered function is stored in the module-level
      `_PROCESSOR_VALIDATOR_REGISTRY` dictionary
    - Processor validators should accept `value` and optional `query` parameters
    - Validators may modify the query in-place for parameter normalization

    """

    def decorator(cls: Type[ParameterValidator]) -> Type[ParameterValidator]:
        _PROCESSOR_VALIDATOR_REGISTRY[name] = cls
        return cls

    return decorator


class ParameterValidator(ABC):
    """Abstract base class for parameter validation in climakitae.

    This class provides a framework for validating user queries containing
    dataset selection parameters and processing parameters. It handles:

    - Catalog parameter validation (dataset selection)
    - Processor parameter validation (data transformations)
    - Error handling and user-friendly suggestions
    - Parameter conversion and normalization

    The validation process includes:
    1. Converting user input to catalog keys
    2. Searching for matching datasets in the catalog
    3. Providing suggestions for invalid parameters
    4. Validating processing parameters

    Attributes
    ----------
    catalog_path : str
        Path to the catalog CSV file.
    catalog : object
        Data catalog instance for dataset searching.
    all_catalog_keys : dict
        Dictionary of catalog keys populated from user query.
    catalog_df : pandas.DataFrame
        DataFrame containing catalog information.

    Methods
    -------
    is_valid_query(query)
        Abstract method to validate query parameters. Must be implemented by subclasses.
    populate_catalog_keys(query)
        Populate catalog keys from user query.
    load_catalog_df()
        Load the catalog DataFrame.

    Notes
    -----
    Subclasses must implement the `is_valid_query` method to define
    specific validation logic for their use case.

    Examples
    --------
    >>> class MyValidator(ParameterValidator):
    ...     def is_valid_query(self, query):
    ...         # Custom validation logic
    ...         return self._is_valid_query(query)

    """

    def __init__(self):
        """Initialize the ParameterValidator.

        Sets up the validator with default catalog path and initializes
        catalog-related attributes. Loads the catalog DataFrame upon instantiation.

        Attributes initialized:
        - catalog_path: Path to the catalog CSV file
        - catalog: Set to UNSET initially, populated by subclasses
        - all_catalog_keys: Set to UNSET initially, populated during validation
        - catalog_df: Loaded from DataCatalog

        """
        self.catalog_path = "climakitae/data/catalogs.csv"
        self.catalog = UNSET
        self.all_catalog_keys = UNSET
        self.load_catalog_df()

    def get_default_processors(self, query: Dict[str, Any]) -> Dict[str, Any]:
        """Get default processors for this catalog.

        This method returns a dictionary of default processor configurations
        that should be applied if not explicitly set by the user.

        Parameters
        ----------
        query : Dict[str, Any]
            The current query containing user parameters

        Returns
        -------
        Dict[str, Any]
            Dictionary mapping processor names to their default configurations

        Notes
        -----
        Subclasses should override this method to provide catalog-specific defaults.
        The default implementation returns only the universal defaults that apply
        to all catalogs.
        """
        # Universal default for all catalogs
        return {
            "update_attributes": UNSET,
        }

    # Period covered by the data ("YYYY-MM-DD" first and last day), keyed by
    # (activity_id, experiment_id). Optional table_id and source_id elements
    # override the period for that table or model.
    available_dates: Dict[Tuple[str, ...], Tuple[str, str]] = {}

    # Tables stamped on the first day of each period
    _PERIOD_START_TABLES = {"mon": "M", "yrmax": "Y"}

    @abstractmethod
    def is_valid_query(self, query: Dict[str, Any]) -> Dict[str, Any] | None:
        """Validate the query parameters (abstract method).

        This method must be implemented by subclasses to define specific
        validation logic for their use case. It should validate both
        catalog parameters (for dataset selection) and processing parameters.

        Parameters
        ----------
        query : Dict[str, Any]
            Query parameters to validate. Expected to contain:
            - Dataset selection parameters (e.g., variable, experiment_id, etc.)
            - Processing parameters under the 'processes' key
            - Any other relevant validation parameters

        Returns
        -------
        Dict[str, Any] | None
            Validated and processed query parameters if valid, None if invalid.
            When returning a dictionary, it should contain the cleaned and
            validated parameters ready for dataset retrieval.

        Notes
        -----
        Implementations typically call `_is_valid_query()` to leverage the
        common validation logic provided by the base class.

        Examples
        --------
        >>> def is_valid_query(self, query):
        ...     # Custom pre-processing
        ...     processed_query = self.preprocess_query(query)
        ...     # Use base class validation
        ...     return self._is_valid_query(processed_query)

        """

    def _check_derived_variable(
        self, variable_id: str | List[str]
    ) -> Tuple[bool, Optional[List[str]], Optional[str]]:
        """Check if a variable_id is a derived variable.

        Parameters
        ----------
        variable_id : str
            The variable ID to check.

        Returns
        -------
        Tuple[bool, Optional[List[str]], Optional[str]]
            A tuple of (is_derived, source_variables, derived_name):
            - is_derived: True if this is a derived variable
            - source_variables: List of source variable IDs needed, or None
            - derived_name: The name of the derived variable, or None

        """
        try:
            from climakitae.new_core.derived_variables import list_derived_variables

            derived_vars = list_derived_variables()
            if isinstance(variable_id, str):
                if variable_id in derived_vars:
                    info = derived_vars[variable_id]
                    return True, info.depends_on, variable_id

        except ImportError:
            pass
        return False, None, None

    def _build_multi_variable_plan(self) -> Dict[str, Any] | None:
        """Build a catalog-field plan for an ordered multi-variable request.

        Returns
        -------
        dict or None
            Query-local metadata for retrieval, or ``None`` when any requested
            native field or derived dependency is unavailable.
        """
        variable_ids = self.all_catalog_keys.get("variable_id", UNSET)
        if not isinstance(variable_ids, (list, tuple)) or len(variable_ids) < 2:
            return {}

        from climakitae.new_core.derived_variables import list_derived_variables

        derived_variables = list_derived_variables()
        requested_variables = list(variable_ids)
        derived_names = [
            variable
            for variable in requested_variables
            if variable in derived_variables
        ]
        source_variables = []
        catalog_variable_ids = []
        for variable in requested_variables:
            dependencies = (
                derived_variables[variable].depends_on
                if variable in derived_variables
                else [variable]
            )
            for dependency in dependencies:
                if dependency not in catalog_variable_ids:
                    catalog_variable_ids.append(dependency)
                if variable in derived_variables and dependency not in source_variables:
                    source_variables.append(dependency)

        catalog_df = getattr(self.catalog, "df", None)
        columns = getattr(catalog_df, "columns", ())
        if catalog_df is None or "variable_id" not in columns:
            logger.warning(
                "Cannot validate requested variables %s because the catalog does "
                "not expose variable_id metadata.",
                requested_variables,
            )
            return None

        constrained_df = catalog_df
        constraints = {}
        for key, value in self.all_catalog_keys.items():
            if key == "variable_id" or value is UNSET or key not in columns:
                continue
            values = value if isinstance(value, (list, tuple)) else [value]
            constrained_df = constrained_df[constrained_df[key].isin(values)]
            constraints[key] = value

        available_variables = set(constrained_df["variable_id"].unique())
        missing_catalog_variables = [
            variable
            for variable in catalog_variable_ids
            if variable not in available_variables
        ]
        if missing_catalog_variables:
            missing_requests = []
            for variable in requested_variables:
                dependencies = (
                    derived_variables[variable].depends_on
                    if variable in derived_variables
                    else [variable]
                )
                missing_dependencies = [
                    dependency
                    for dependency in dependencies
                    if dependency in missing_catalog_variables
                ]
                if missing_dependencies:
                    missing_requests.append(
                        f"{variable} (missing {', '.join(missing_dependencies)})"
                    )
            constraint_text = ", ".join(
                f"{key}={value}" for key, value in constraints.items()
            )
            logger.warning(
                "Requested variables %s require catalog fields %s that are "
                "unavailable under constraints %s. "
                "The entire query has been rejected.",
                missing_requests,
                missing_catalog_variables,
                constraint_text or "none",
            )
            return None

        return {
            "_multi_variable_query": True,
            "_requested_variables": requested_variables,
            "_derived_variables": derived_names,
            "_source_variables": source_variables,
            "_catalog_variable_ids": catalog_variable_ids,
        }

    def _is_valid_query(self, query: Dict[str, Any]) -> Dict[str, Any] | None:
        """Internal method to validate query parameters and provide user feedback.

        This method performs the core validation logic:
        1. Converts user query to catalog keys
        2. Searches for matching datasets in the catalog
        3. Provides detailed error messages and suggestions for invalid parameters
        4. Validates processing parameters

        Parameters
        ----------
        query : Dict[str, Any]
            Query parameters to validate, including dataset selection
            and processing parameters.

        Returns
        -------
        Dict[str, Any] | None
            Dictionary of validated catalog keys if successful, None if validation
            fails. When None is returned, appropriate warning messages are printed
            to guide the user.

        Raises
        ------
        ValueError
            When catalog search fails due to invalid query structure.

        Notes
        -----
        This method provides detailed user feedback including:
        - Number of matching datasets found
        - Suggestions for typos or close matches
        - Identification of conflicting parameters
        - Guidance on available options

        The method handles special cases like:
        - experiment_id parameters (which can be lists)
        - Parameter conflicts between dataset attributes
        - Missing or invalid catalog keys

        """
        # convert user input to keys
        self.populate_catalog_keys(query)

        variable_plan = self._build_multi_variable_plan()
        if variable_plan is None:
            return None
        self.all_catalog_keys.update(variable_plan)

        # Check if variable_id is a derived variable
        # For derived variables, we need to search for source variables in the catalog,
        # then compute the derived variable during data loading.
        derived_var_name = None
        source_vars = None
        original_variable_id = self.all_catalog_keys.get("variable_id", UNSET)
        if (
            original_variable_id is not UNSET
            and not self.all_catalog_keys.get("_multi_variable_query", False)
            and not self.all_catalog_keys.get("_hdp_variable_query", False)
        ):
            is_derived, source_vars, derived_name = self._check_derived_variable(
                original_variable_id
            )
            if is_derived:
                logger.info(
                    "Detected derived variable '%s' depending on %s",
                    derived_name,
                    source_vars,
                )
                derived_var_name = derived_name
                # Validate that all source variables exist in the catalog
                # with the user's table_id/activity_id constraints before proceeding.
                # This catches cases like querying a derived variable at a temporal
                # resolution where only some source vars exist (e.g., u10/v10 not
                # available at monthly resolution).
                try:
                    from climakitae.new_core.param_validation.derived_variable_param_validator import (
                        check_derived_variable_dependencies,
                    )

                    catalog_df = getattr(self.catalog, "df", None)
                    activity_id = self.all_catalog_keys.get("activity_id", UNSET)
                    table_id = self.all_catalog_keys.get("table_id", UNSET)
                    deps_ok = check_derived_variable_dependencies(
                        source_vars,
                        catalog_df,
                        activity_id=activity_id,
                        table_id=table_id,
                    )
                    if not deps_ok:
                        logger.warning(
                            "Cannot compute derived variable '%s': not all source "
                            "variables %s are available with the requested constraints "
                            "(activity_id=%s, table_id=%s). Check your query parameters.",
                            derived_name,
                            source_vars,
                            activity_id,
                            table_id,
                        )
                        return None
                except ImportError as e:
                    logger.debug("Could not check derived variable dependencies: %s", e)

                # Keep derived variable name as variable_id for catalog search
                # intake-esm registry will automatically expand to search for
                # all source variables via its query parameter
                logger.info(
                    "Searching catalog with derived variable '%s' (registry will expand)",
                    derived_name,
                )

        requested_sources = self.all_catalog_keys.get("source_id", UNSET)
        if requested_sources is not UNSET:
            requested_sources = (
                [requested_sources]
                if isinstance(requested_sources, str)
                else requested_sources
            )
            available = self.catalog.df
            for key, value in self.all_catalog_keys.items():
                if (
                    key not in ("activity_id", "institution_id")
                    or key not in available.columns
                ):
                    continue
                values = value if isinstance(value, (list, tuple)) else [value]
                available = available[available[key].isin(values)]
            available_sources = available["source_id"].unique().tolist()
            missing_sources = [
                source
                for source in requested_sources
                if source not in available_sources
            ]
            if missing_sources:
                logger.warning(
                    "Requested source_id values are unavailable under the selected "
                    "catalog, activity_id and institution_id: %s. Available source_id values: %s. "
                    "Check spelling and activity_id (WRF/LOCA2), or use "
                    "show_source_id_options(). The entire query has been rejected.",
                    missing_sources,
                    available_sources,
                )
                for source in missing_sources:
                    closest = _get_closest_options(source, available_sources)
                    if closest:
                        logger.warning(
                            "Did you mean one of these source IDs: %s?", closest
                        )
                return None

        # check if the catalog keys can be found
        subset = []
        search_keys = {
            key: value
            for key, value in self.all_catalog_keys.items()
            if not key.startswith("_")
            and not (
                key == "variable_id"
                and self.all_catalog_keys.get("_hdp_variable_query")
            )
        }
        if self.all_catalog_keys.get("_multi_variable_query", False):
            search_keys["variable_id"] = self.all_catalog_keys["_catalog_variable_ids"]
        try:
            subset = self.catalog.search(**search_keys)
        except ValueError as e:
            # no datasets found or invalid query
            logger.warning(
                f"Query did not match any datasets: {e}\n\nSearching for close matches..."
            )
        if len(subset) != 0:
            logger.info("Found %d datasets matching your query.", len(subset))
            logger.info("Checking processes ...")
            # Track derived variable for metadata/context
            if derived_var_name:
                self.all_catalog_keys["_derived_variable"] = derived_var_name
                self.all_catalog_keys["_source_variables"] = source_vars
                logger.info(
                    "Query will compute derived variable '%s' via intake-esm registry",
                    derived_var_name,
                )
            return self.all_catalog_keys if self._has_valid_processes(query) else None

        if self.all_catalog_keys.get("_multi_variable_query", False):
            constraints = {
                key: value for key, value in search_keys.items() if key != "variable_id"
            }
            logger.warning(
                "No catalog records matched all requested variables %s under "
                "constraints %s. The entire query has been rejected.",
                self.all_catalog_keys["_requested_variables"],
                constraints or "none",
            )
            return None

        # dataset not found
        # find closest match to each provided key
        logger.info("Checking for valid options...")
        df = self.catalog.df.copy()
        last_key = None
        for key, value in search_keys.items():
            # don't check unset values
            if value is UNSET:
                continue

            # check if the key is in the catalog
            if key not in df.columns:
                logger.warning(
                    f"Key {key} not found in catalog. Did you specify the correct catalog?"
                )
                continue  # skip to the next key

            if key == "experiment_id":
                # special case for experiment_id, since it can be a list of values
                if not _validate_experimental_id_param(
                    value, df[key].unique().tolist()
                ):
                    logger.warning(
                        f"Experiment ID {value} is not valid. "
                        "Please check the available options using `show_experiment_id_options()`."
                    )
                else:
                    self.all_catalog_keys[key] = value
                continue  # skip to the next key

            # subset the dataframe to the key
            remaining_key_values = df[key].unique()
            if key == "source_id" and isinstance(value, (list, tuple)):
                df = df[df[key].isin(value)]
            else:
                df = df[df[key] == value]
            if df.empty:
                # this means no datasets were found for this key.
                # this can happen for two reasons:
                # 1. the user made a typo in the key or value
                # 2. the requested dataset does not exist in the catalog

                # start by checking if the value is in the catalog
                valid_values = self.catalog.df[key].unique()
                requested_values = (
                    value
                    if key == "source_id" and isinstance(value, (list, tuple))
                    else [value]
                )
                invalid_values = [
                    requested_value
                    for requested_value in requested_values
                    if requested_value not in valid_values
                ]
                if invalid_values:
                    # the value is not in the catalog, check for closest options
                    for invalid_value in invalid_values:
                        logger.warning(
                            "Could not find any datasets with %s = %s",
                            key,
                            invalid_value,
                        )
                        closest_options = _get_closest_options(
                            invalid_value, valid_values
                        )
                        if closest_options is not None:
                            logger.warning(
                                f"\n\nDid you mean one of these options for {key}: {closest_options}?"
                            )
                        else:
                            logger.warning(
                                f"\n\nNo close matches found for {key} = {invalid_value}. "
                                "\nBased on your query, the available options for this key are: "
                                f"{remaining_key_values}."
                            )
                else:
                    # the value is in the catalog, but no datasets were found
                    logger.warning(
                        f"\n\nNo datasets found for {key} = {value}. "
                        f"\n\nMost likely, this is because the dataset you requested "
                        f"\n    does not exist in the catalog. "
                        f"\nThis most often happens when searching for conflicting time"
                        f"\n    or spatial resolutions"
                        f"\n\nIn this case, it appears that there is a conflict between {key} and {last_key}. "
                        f"\nYour options for {key} are: {remaining_key_values}. "
                        f"\nThis is constrained by the earlier key {last_key} = {self.all_catalog_keys[last_key]}. "
                        f"\nPlease check your query and try again. "
                        f"\n\nTo explore available options, "
                        f"\n please use the `show_*_options()` methods."
                    )
                break
            # else:
            # print(f"Found {len(df)} datasets with {key} = {value}.")
            last_key = key
            # check if the value is in the catalog
        if not df.empty:
            logger.info("Found up to %d datasets matching your query.", len(df))
            logger.info("Checking processes ...")
            # Track derived variable for metadata/context
            if derived_var_name:
                self.all_catalog_keys["_derived_variable"] = derived_var_name
                self.all_catalog_keys["_source_variables"] = source_vars
                logger.info(
                    "Query will compute derived variable '%s' via intake-esm registry",
                    derived_var_name,
                )
            return self.all_catalog_keys if self._has_valid_processes(query) else None
        return None

    def _has_valid_processes(self, query: Dict[str, Any]) -> bool:
        """Validate processor parameters using registered processor validators.

        This method loops through processing parameters in the query and validates
        each one using registered processor validators. If a processor is not
        registered, a warning is issued but validation continues.

        Parameters
        ----------
        query : Dict[str, Any]
            Query containing processing parameters under the PROC_KEY.
            The query may be modified in-place by processor validators.

        Returns
        -------
        bool
            True if all processor parameters are valid or no processors are specified,
            False if any processor validation fails.

        Notes
        -----
        - Processor validators are called with both the parameter value and the full query
        - Validators may modify the query in-place for parameter normalization
        - Unregistered processors generate warnings but don't fail validation
        - Missing processor registrations indicate incomplete validation coverage

        See Also
        --------
        register_processor_validator : Decorator for registering processor validators

        """

        # loop through keys in query['processes']
        # and check if they are in the processor validator registry
        # if they are, call the processor validator
        # otherwise warn the user that the processor input has not been validated
        for key, value in query.get(PROC_KEY, {}).items():
            if key in _PROCESSOR_VALIDATOR_REGISTRY:
                valid_value_for_processor = _PROCESSOR_VALIDATOR_REGISTRY[key](
                    value, query=query
                )  #! this call is allowed to modify the query in place
                if not valid_value_for_processor:
                    logger.warning(
                        f"\n\nProcessor {key} with value {value} is not valid. "
                        "\nPlease check the processor documentation for valid options."
                    )
                    return False
            else:
                logger.warning(
                    f"\n\nProcessor {key} is not registered. "
                    "\nThis processor input has not been validated."
                )

        return True

    def populate_catalog_keys(self, query: Dict[str, Any]) -> None:
        """Populate catalog keys from user query, filtering out unset values.

        This method extracts relevant catalog parameters from the user query
        and stores them in `self.all_catalog_keys`. Only parameters that are
        actually set (not UNSET) are retained.

        Parameters
        ----------
        query : Dict[str, Any]
            User query containing potential catalog parameters.

        Returns
        -------
        None
            Updates `self.all_catalog_keys` in-place.

        Notes
        -----
        This method assumes `self.all_catalog_keys` already contains the expected
        catalog parameter names (typically initialized by subclasses). The method:
        1. Maps query values to catalog keys
        2. Removes any UNSET values
        3. Stores the result in `self.all_catalog_keys`

        Side Effects
        ------------
        Modifies `self.all_catalog_keys` attribute.

        """
        # populate catalog keys with the values from the query
        for key in self.all_catalog_keys.keys():
            self.all_catalog_keys[key] = query.get(key, UNSET)

        # remove any unset values
        self.all_catalog_keys = {
            k: v for k, v in self.all_catalog_keys.items() if v is not UNSET
        }

    def load_catalog_df(self) -> None:
        """Load the data catalog DataFrame and assign to instance attribute.

        Creates a DataCatalog instance and extracts its catalog DataFrame
        for use in parameter validation. The DataFrame contains metadata
        about available datasets.

        Returns
        -------
        None
            Sets `self.catalog_df` attribute.

        Notes
        -----
        This method is called during initialization and provides access to
        the catalog data needed for parameter validation and suggestion generation.

        Side Effects
        ------------
        Sets `self.catalog_df` attribute with the loaded catalog DataFrame.

        """
        self.catalog_df = DataCatalog().catalog_df

    @staticmethod
    def _get_time_slice_dates(
        query: Dict[str, Any],
    ) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
        """Return the requested time_slice as (start, end) timestamps.

        Returns None when no time_slice is requested or when it is malformed
        or reversed; those cases are reported by the time_slice processor
        validator, so catalog-level checks skip them.

        Parameters
        ----------
        query : Dict[str, Any]
            The user query.

        Returns
        -------
        tuple of pd.Timestamp or None
            The (start, end) of the requested time slice.
        """
        processes = query.get(PROC_KEY, {})
        if not isinstance(processes, dict):
            return None
        time_slice = processes.get("time_slice", UNSET)
        if isinstance(time_slice, dict):
            time_slice = time_slice.get("dates", UNSET)
        if time_slice is UNSET or time_slice is None:
            return None
        try:
            start, end = _coerce_to_dates(time_slice)
        except (TypeError, ValueError):
            return None
        if start > end:
            return None
        return start, end

    @staticmethod
    def _check_dates_overlap(
        start: pd.Timestamp,
        end: pd.Timestamp,
        avail_start: pd.Timestamp,
        avail_end: pd.Timestamp,
        label: str,
        available: str,
    ) -> bool:
        """Check a requested time slice against an available period.

        Fails when the slice falls entirely outside the available period and
        warns when it only partially overlaps.

        Parameters
        ----------
        start, end : pd.Timestamp
            The requested time slice.
        avail_start, avail_end : pd.Timestamp
            The available period.
        label : str
            What the period describes, e.g. "WRF historical in 'cadcat'".
        available : str
            Human-readable available period, e.g. "1980-2014".

        Returns
        -------
        bool
            False if the slice does not overlap the available period.
        """
        start, end = start.normalize(), end.normalize()
        avail_start, avail_end = avail_start.normalize(), avail_end.normalize()
        requested = f"{start.date()} to {end.date()}"

        if start > avail_end or end < avail_start:
            logger.warning(
                "Time slice (%s) is outside the data available for %s, which "
                "covers %s. Please choose a time slice within the available range.",
                requested,
                label,
                available,
            )
            return False

        if start < avail_start or end > avail_end:
            logger.warning(
                "Time slice (%s) extends beyond the data available for %s (%s). "
                "Only the overlapping period will be returned.",
                requested,
                label,
                available,
            )
        return True

    def _last_timestamp(self, last: str, table_id: str) -> str:
        """Return the last timestamp in ``table_id`` for data covering up to ``last``."""
        freq = self._PERIOD_START_TABLES.get(table_id)
        if freq is None:
            return last
        return pd.Period(last, freq=freq).start_time.strftime("%Y-%m-%d")

    def _check_time_slice_available(
        self, query: Dict[str, Any], catalog_name: str
    ) -> bool:
        """Check the requested time_slice against ``available_dates``.

        Uses the most specific matching entry. Without a source_id, model
        overrides count towards the period. With several experiments, their combined period is used.
        Skipped when the query does not resolve to a known period.

        Parameters
        ----------
        query : Dict[str, Any]
            The user query.
        catalog_name : str
            Catalog name used in user-facing messages.

        Returns
        -------
        bool
            False if the time slice falls entirely outside the available data.
        """
        dates = self._get_time_slice_dates(query)
        if dates is None or not self.available_dates:
            return True

        activity_id = query.get("activity_id", UNSET)
        experiment_ids = query.get("experiment_id", UNSET)
        table_id = query.get("table_id", UNSET)
        source_ids = query.get("source_id", UNSET)
        if not isinstance(activity_id, str) or experiment_ids is UNSET:
            return True
        if isinstance(experiment_ids, str):
            experiment_ids = [experiment_ids]
        experiment_ids = [str(exp) for exp in experiment_ids]

        if isinstance(source_ids, str):
            source_ids = [source_ids]
        elif source_ids is UNSET or source_ids is None:
            source_ids = []

        ranges = []
        for exp in experiment_ids:
            if isinstance(table_id, str):
                table_key = (activity_id, exp, table_id)
                default = self.available_dates.get(
                    table_key
                ) or self.available_dates.get((activity_id, exp))
                if source_ids:
                    found = [
                        self.available_dates.get((*table_key, str(src)), default)
                        for src in source_ids
                    ]
                else:
                    found = [default] + [
                        rng
                        for key, rng in self.available_dates.items()
                        if len(key) == 4 and key[:3] == table_key
                    ]
                ranges.extend(
                    (rng[0], self._last_timestamp(rng[1], table_id))
                    for rng in found
                    if rng is not None
                )
            else:
                ranges.extend(
                    rng
                    for key, rng in self.available_dates.items()
                    if key[:2] == (activity_id, exp)
                )
        if not ranges:
            logger.debug(
                "No known time range for activity_id=%s experiment_id=%s "
                "table_id=%s; skipping time_slice availability check.",
                activity_id,
                experiment_ids,
                table_id,
            )
            return True

        first = min(r[0] for r in ranges)
        last = max(r[1] for r in ranges)
        described = f"{activity_id} {', '.join(experiment_ids)}"
        if isinstance(table_id, str):
            described += f" {table_id}"
        if len(source_ids) == 1:
            described += f" {source_ids[0]}"
        return self._check_dates_overlap(
            *dates,
            pd.Timestamp(first),
            pd.Timestamp(last),
            label=f"{described} in the '{catalog_name}' catalog",
            available=f"{first} to {last}",
        )
