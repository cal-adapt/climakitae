"""Derived Variables Module for ClimakitAE.

This module provides a registry system for derived climate variables that integrates
with intake-esm catalogs. Derived variables are computed on-the-fly from source
variables by the internal ``derive_variables`` processor, after ``clip``,
enabling users to query variables that don't exist in the raw data but can be
computed from available variables.

Key Features
------------
- **Registry Pattern**: Global singleton registry for derived variable definitions
- **Decorator API**: Simple `@register_derived` decorator for defining new variables
- **Runtime Registration**: Users can register custom functions at runtime
- **Fluent Integration**: Works seamlessly with ClimateData's fluent interface

Architecture
------------
Validation expands a requested derived variable into its catalog
dependencies, and retrieval returns only those dependency fields. The
``derive_variables`` processor (priority 3) then calls the registered function
after ``clip`` (priority 2), so the calculation uses only the clipped grid.
Registrations are also added to an intake-esm ``DerivedVariableRegistry`` that
is attached to the catalogs.

Example Usage
-------------
Using builtin derived variables:

    >>> from climakitae.new_core.user_interface import ClimateData
    >>> # Query wind_speed_10m, which uses u10 and v10.
    >>> data = (ClimateData()
    ...         .catalog("cadcat")
    ...         .activity_id("WRF")
    ...         .institution_id("UCLA")
    ...         .source_id("EC-Earth3")
    ...         .experiment_id("historical")
    ...         .table_id("1hr")
    ...         .grid_label("d03")
    ...         .variable_id("wind_speed_10m")
    ...         .processes({"time_slice": ("2000-01-01", "2000-01-02")})
    ...         .get())

Registering custom derived variables:

    >>> from climakitae.new_core.derived_variables import register_user_function
    >>>
    >>> def calc_temp_range(ds):
    ...     ds['temp_range'] = ds.tasmax - ds.tasmin
    ...     ds['temp_range'].attrs = {'units': 'K', 'long_name': 'Diurnal Temperature Range'}
    ...     return ds
    >>>
    >>> register_user_function('temp_range', ['tasmax', 'tasmin'], calc_temp_range)
    >>>
    >>> data = (ClimateData()
    ...         .catalog("cadcat")
    ...         .activity_id("LOCA2")
    ...         .table_id("day")
    ...         .grid_label("d03")
    ...         .variable_id("temp_range")
    ...         .get())

Using the decorator:

    >>> from climakitae.new_core.derived_variables import register_derived
    >>>
    >>> @register_derived(variable='my_index', query={'variable_id': ['t2', 'rh']})
    ... def calc_my_index(ds):
    ...     ds['my_index'] = ds.t2 * ds.rh / 100
    ...     return ds

See Also
--------
climakitae.tools.derived_variables : Lower-level functions for computing derived variables
climakitae.new_core.processors : Post-load processing (use for complex transformations)

"""

from climakitae.new_core.derived_variables.registry import (
    DerivedVariableInfo,
    get_registry,
    list_derived_variables,
    register_derived,
    register_user_function,
)

# Import builtin derived variables to register them
from climakitae.new_core.derived_variables import builtin  # noqa: F401

__all__ = [
    "get_registry",
    "register_derived",
    "register_user_function",
    "list_derived_variables",
    "DerivedVariableInfo",
]
