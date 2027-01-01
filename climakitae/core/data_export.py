import datetime
import os
import shutil
import urllib
import warnings
from importlib.metadata import version as _version
from math import prod
from typing import Tuple

import boto3
import botocore
import numpy as np
import pandas as pd
import pytz
import requests
import xarray as xr
from dask.diagnostics import ProgressBar
from timezonefinder import TimezoneFinder

from climakitae.core.constants import UNSET
from climakitae.core.paths import (
    EXPORT_S3_BUCKET,
    HADISD_STATIONS_URL,
    VARIABLE_DESCRIPTIONS_CSV_PATH,
)
from climakitae.util.utils import read_csv_file

xr.set_options(keep_attrs=True)
bytes_per_gigabyte = 1024 * 1024 * 1024


def remove_zarr(filename: str):
    """Remove Zarr directory structure helper function. As Zarr format is a directory
    tree it is not easily removed using JupyterHUB GUI. This function simply deletes
    an entire directory tree.

    Parameters
    ----------
    filename : str
        Path to a Zarr store, with or without its ``.zarr`` suffix. If the
        suffix is absent, it is appended to the entire path. For example,
        ``run.v2/heat.1.5C`` targets ``run.v2/heat.1.5C.zarr``.

    """
    if type(filename) is not str:
        raise Exception(
            (
                "Please pass a string"
                " (any characters surrounded by quotation marks)"
                " for your file name."
            )
        )
    dir_path = filename if filename.lower().endswith(".zarr") else filename + ".zarr"

    try:
        shutil.rmtree(dir_path)
        print(f"Zarr dataset '{dir_path}' deleted successfully.")
    except FileNotFoundError:
        print(f"Zarr dataset '{dir_path}' not found.")
    except OSError as e:
        print(f"Error deleting Zarr dataset '{dir_path}': {e}")


def _add_metadata(data: xr.Dataset):
    """Add attributes to xarray dataset in-place.

    Parameters
    ----------
    data : xr.Dataset

    """
    ds_attrs = data.attrs

    ct = datetime.datetime.now()
    ct_str = ct.strftime("%d-%b-%Y (%H:%M)")

    ck_attrs = {
        "Data_exported_from": "Cal-Adapt Analytics Engine",
        "Data_export_timestamp": ct_str,
        "Analysis_package_name": "climakitae",
        "Version": _version("climakitae"),
        "Author": "Cal-Adapt Analytics Engine Team",
        "Author_email": "analytics@cal-adapt.org",
        "Home_page": "https://github.com/cal-adapt/climakitae",
        "License": "BSD 3-Clause License",
    }

    ds_attrs.update(ck_attrs)
    data.attrs = ds_attrs


def _estimate_file_size(data: xr.DataArray | xr.Dataset, format: str) -> float:
    """Estimate uncompressed file size in gigabytes when exporting `data` in `format`.

    Parameters
    ----------
    data : xr.DataArray | xr.Dataset
        data to export to the specified `format`
    format : str
        file format ("Zarr", "NetCDF", "CSV")

    Returns
    -------
    float
        estimated file size in gigabytes

    """
    match format:
        case "NetCDF" | "Zarr":
            data_size = data.nbytes
            buffer_size = 100 * 1024 * 1024  # 100 MB for miscellaneous metadata
            est_file_size = data_size + buffer_size
        case "CSV":
            # Rough estimate of the number of chars per CSV line
            # Will overestimate uncompressed size by 10-20%
            chars_per_line = 150

            match data:
                case xr.DataArray():
                    est_file_size = data.size * chars_per_line
                case xr.Dataset():
                    est_file_size = prod(data.sizes.values()) * chars_per_line
        case _:
            raise Exception('format needs to be "NetCDF", "Zarr", "CSV"')

    return est_file_size / bytes_per_gigabyte


def _warn_large_export(file_size: float, file_size_threshold: float | int = 5):
    """Print warning message if predicted file size exceeds threshold.

    Parameters
    ----------
    file_size : float
        Predicted file size in GB.
    file_size_threshold : float | int
        Threshold size in GB for warning.

    """
    if file_size > file_size_threshold:
        print(
            "WARNING: Estimated file size is "
            + str(round(file_size, 2))
            + " GB. This might take a while!"
        )


def _update_encoding(data: xr.Dataset):
    """Update data encodings to prevent issues when exporting them to NetCDF.

    Drop `missing_value` encoding, if any, on `data` as well as its coordinates
    and data variables.

    Parameters
    ----------
    data : xr.Dataset

    Returns
    -------
    None

    Notes
    -----
    These encoding updates resolve errors raised when writing NetCDF files to
    S3.

    """

    def _unencode_missing_value(d: xr.Dataset):
        """Drop `missing_value` encoding, if any, on data object `d`.

        Parameters
        ----------
        d : xr.Dataset

        Returns
        -------
        None

        """
        for key in [
            "missing_value",
            "compressor",
            "filters",
            "chunks",
            "preferred_chunks",
        ]:
            try:
                del d.encoding[key]
            except:
                pass

    _unencode_missing_value(data)
    for coord in data.coords:
        _unencode_missing_value(data[coord])

    for data_var in data.data_vars:
        _unencode_missing_value(data[data_var])


def _fillvalue_encoding(data: xr.Dataset) -> dict[str, int | float | None]:
    """Creates FillValue encoding for each variable for export to NetCDF.

    Parameters
    ----------
    data : xr.Dataset

    Returns
    -------
    encoding : dict

    """
    fill = dict(_FillValue=None)
    filldict = {coord: fill for coord in data.coords}
    return filldict


def _compression_encoding(data: xr.Dataset) -> dict[str, int | float | None]:
    """Creates compression encoding for each variable for export to NetCDF.

    Parameters
    ----------
    data : xr.Dataset

    Returns
    -------
    encoding : dict

    """
    comp = dict(zlib=True, complevel=6)
    compdict = {var: comp for var in data.data_vars}
    return compdict


def _convert_da_to_ds(data: xr.DataArray | xr.Dataset) -> xr.Dataset:
    """Convert xarray data array to dataset.

    Parameters
    ----------
    data : xr.DataArray | xr.Dataset

    """
    match data:
        case xr.DataArray():
            if not data.name:
                # name it in order to call to_dataset on it
                data.name = "data"
            return data.to_dataset()
        case xr.Dataset():
            return data
        case _:
            raise Exception("Input must be either an Xarray DataArray or Dataset")


def _export_to_netcdf(data: xr.DataArray | xr.Dataset, save_name: str):
    """Export user-selected data to NetCDF format.

    Export the xarray DataArray or Dataset `data` to a NetCDF file `save_name`.
    If there is enough disk space, the function saves the file locally to the
    jupyter hub.


    Parameters
    ----------
    data : xr.DataArray | xr.Dataset
        data to export to NetCDF format
    save_name : str
        desired output file name, including the file extension

    Returns
    -------
    None

    """
    print("Exporting specified data to NetCDF...")

    # Convert xr.DataArray to xr.Dataset so that compression can be utilized
    _data = _convert_da_to_ds(data)

    est_file_size = _estimate_file_size(_data, "NetCDF")
    disk_space = shutil.disk_usage(os.path.expanduser("~"))[2] / bytes_per_gigabyte

    _warn_large_export(est_file_size)

    _add_metadata(_data)

    _update_encoding(_data)

    if disk_space <= est_file_size:
        raise Exception(
            "Data too large to save locally. Use the format='Zarr', mode='s3' options."
        )

    print("Saving file locally as NetCDF4...")
    path = os.path.join(os.getcwd(), save_name)

    if os.path.exists(path):
        raise Exception(
            (
                f"File {save_name} exists. "
                "Please either delete that file from the work space "
                "or specify a new file name here."
            )
        )
    encoding = _fillvalue_encoding(_data) | _compression_encoding(_data)

    # Recursively validate attribute types
    def validate_attrs(obj):
        """Recursively validate that all attributes are of allowed types."""
        allowed_types = (
            str,
            int,
            float,
            complex,
            np.ndarray,
            list,
            tuple,
            bytes,
            np.integer,
            np.floating,
            np.complexfloating,
        )

        if hasattr(obj, "attrs"):
            for key, value in list(obj.attrs.items()):
                # Explicitly handle boolean values which are subclasses of int but cause issues in NetCDF
                if isinstance(value, (bool, np.bool_)):
                    obj.attrs[key] = str(value)
                    continue

                if value is not None and not isinstance(value, allowed_types):
                    # Convert or remove problematic attributes
                    try:
                        obj.attrs[key] = str(value)
                    except:
                        del obj.attrs[key]

    # Validate dataset attributes
    validate_attrs(_data)

    # Validate coordinate attributes
    for coord in _data.coords:
        validate_attrs(_data[coord])

    # Validate data variable attributes
    for var in _data.data_vars:
        validate_attrs(_data[var])

    # Unify chunks
    _data = _data.unify_chunks()

    # Export to NetCDF with ProgressBar
    delayed_write = _data.to_netcdf(
        path, format="NETCDF4", engine="netcdf4", encoding=encoding, compute=False
    )
    with ProgressBar():
        delayed_write.compute()

    print(
        (
            "Saved! You can find your file in the panel to the left"
            " and download to your local machine from there."
        )
    )


def _export_to_zarr(data: xr.DataArray | xr.Dataset, save_name: str, mode: str):
    """Export user-selected data to Zarr format.
    Export the xarray DataArray or Dataset `data` to a Zarr dataset `save_name`.
    If `local` mode used it is saved to the HUB user partition. If `s3` mode used
    it is saved to the AWS S3 bucket `cadcat-tmp` and provides a URL for download.

    Parameters
    ----------
    data : xr.DataArray | xr.Dataset
        data to export to Zarr format
    save_name : str
        desired output Zarr directory name
    mode : str
        location logic for storing export file (`local`, `s3`)

    Returns
    -------
    None

    """
    print("Exporting specified data to Zarr...")

    # Convert xr.DataArray to xr.Dataset so that compression can be utilized
    _data = _convert_da_to_ds(data)

    # Unify chunks to avoid errors with inconsistent chunking
    _data = _data.unify_chunks()

    est_file_size = _estimate_file_size(_data, "Zarr")
    disk_space = shutil.disk_usage(os.path.expanduser("~"))[2] / bytes_per_gigabyte

    _warn_large_export(est_file_size)

    _add_metadata(_data)

    _update_encoding(_data)

    def _write_zarr(path: str, data: xr.Dataset):
        # Ensure encoding is clean
        for var in data.variables:
            # Clear all encoding that might cause issues
            data[var].encoding.clear()

        encoding = _fillvalue_encoding(data)
        chunks = {k: v[0] for k, v in data.chunks.items()}
        data = data.chunk(chunks)
        with ProgressBar():
            data.to_zarr(path, encoding=encoding)

    def _write_zarr_to_s3(
        display_path: str, path: str, save_name: str, data: xr.Dataset
    ):
        _write_zarr(path, data)

        print(
            (
                "Saved! To open the file in your local machine, "
                "open the following S3 URI using xarray:"
                "\n\n"
                f"{display_path}"
                "\n\n"
                "Example of opening and saving to netCDF:\n"
                "ds = xr.open_zarr('"
                + display_path
                + "', storage_options={'anon': True})\n"
                "comp = dict(zlib=True, complevel=6)\n"
                "compdict = {var: comp for var in ds.data_vars}\n"
                "ds.to_netcdf('"
                + save_name.rstrip(".zarr")
                + ".nc', encoding=compdict)\n"
                "\n\n"
                ""
                "Note: The URL will remain valid for 1 week."
            )
        )

    match mode:
        case "local":
            print("Saving file locally as Zarr...")
            if disk_space <= est_file_size:
                raise Exception(
                    "Data too large to save locally. Use the format='Zarr', mode='s3' options."
                )
            path = os.path.join(os.getcwd(), save_name)

            if os.path.exists(path):
                raise Exception(
                    (
                        f"File {save_name} exists. "
                        "Please either delete that file from the work space "
                        "or specify a new file name."
                    )
                )
            _write_zarr(path, _data)
        case "s3":
            print("Saving file to S3 scratch bucket as Zarr...")
            display_path = f"{os.environ['SCRATCH_BUCKET']}/{save_name}"
            path = "simplecache::" + display_path
            prefix = display_path.split(EXPORT_S3_BUCKET + "/")[-1]

            s3 = boto3.resource("s3")
            try:
                s3.Object(EXPORT_S3_BUCKET, prefix + "/.zattrs").load()
            except botocore.exceptions.ClientError as e:
                if e.response["Error"]["Code"] == "404":
                    # The object does not exist so go ahead and write to S3
                    _write_zarr_to_s3(display_path, path, save_name, _data)
                else:
                    # Something else has gone wrong.
                    raise
            else:
                # The object does exist
                raise Exception(f"File {save_name} exists. Specify a new file name.")
        case _:
            raise Exception("Correct mode not specified. Use either 'local' or 's3'.")


def _get_unit(dataarray: xr.DataArray) -> str:
    """Return unit of data variable in `dataarray`, if any, or an empty string.

    Parameters
    ----------
    dataarray : xr.DataArray

    Returns
    -------
    str

    """
    data_attrs = dataarray.attrs
    if "units" in data_attrs and data_attrs["units"] is not None:
        return data_attrs["units"]
    else:
        return ""


def _ease_access_in_R(column_name: str) -> str:
    """Return a copy of the input that can be used in R easily.

    Modify the `column_name` string so that when it is the name of an R data
    table column, the column can be accessed by $. The modified string contains
    no spaces or special characters, and starts with a letter or a dot.

    Parameters
    ----------
    column_name : str

    Returns
    -------
    str

    Notes
    -----
    The input is assumed to be a column name of a pandas DataFrame converted
    from an xarray DataArray or Dataset available on the Cal-Adapt Analytics
    Engine. The conversions are through the to_dataframe method.

    The function acts on one of the display names of the variables:
    https://github.com/cal-adapt/climakitae/blob/main/climakitae/data/variable_descriptions.csv
    or one of the station names:
    s3://cadcat/hadisd/hadisd_stations.csv

    """
    return (
        column_name.replace("(", "")
        .replace(")", "")
        .replace(" ", "_")
        .replace("-", "_")
    )


def _update_header(
    df: pd.DataFrame, variable_unit_map: list[tuple[str, str]]
) -> pd.DataFrame:
    """Update data table header to match the given variable names and units.

    Update the header of the DataFrame `df` so that name and unit of the data
    variable contained in each column are as specified in `variable_unit_map`.
    The resulting header starts with a row labeled "variable" holding variable
    names. A 2nd "unit" row include the units associated with the variables.


    Parameters
    ----------
    df : pd.DataFrame
        data table to update
    variable_unit_map : list[tuple[str, str]]
        list of tuples where each tuple contains the name and unit of the data
        variable in a column of the input data table

    Returns
    -------
    pd.DataFrame
        data table with updated header

    """
    df.columns = pd.MultiIndex.from_tuples(
        variable_unit_map,
        name=["variable", "unit"],
    )
    df.reset_index(inplace=True)  # simplifies header
    return df


def _dataarray_to_dataframe(dataarray: xr.DataArray) -> pd.DataFrame:
    """
    Prepare xarray DataArray for export as CSV file.

    Convert the xarray DataArray `dataarray` to a pandas DataFrame ready to be
    exported to CSV format. The DataArray is converted through its to_dataframe
    method. The DataFrame header is renamed as needed to ease the access of
    columns in R. It is also enriched with the unit associated with the data
    variable in the DataArray.

    Parameters
    ----------
    dataarray : xr.DataArray
        data to be prepared for export

    Returns
    -------
    pd.DataFrame
        data ready for export

    """
    if not dataarray.name:
        # name it in order to call to_dataframe on it
        dataarray.name = "data"

    df = dataarray.to_dataframe()

    variable = dataarray.name
    unit = _get_unit(dataarray)
    variable_unit_map = []
    for col in df.columns:
        if col == variable:
            variable_unit_map.append((_ease_access_in_R(col), unit))
        else:
            variable_unit_map.append((_ease_access_in_R(col), ""))

    df = _update_header(df, variable_unit_map)
    return df


def _dataset_to_dataframe(dataset: xr.Dataset) -> pd.DataFrame:
    """Prepare xarray Dataset for export as CSV file.

    Convert the xarray Dataset `dataset` to a pandas DataFrame ready to be
    exported to CSV format. The Dataset is converted through its to_dataframe
    method. The DataFrame header is renamed as needed to ease the access of
    columns in R. It is also enriched with the units associated with the data
    variables and other non-index variables in the Dataset. If the Dataset
    contains station data, the name of any climate variable associated with
    the station(s) is added to the header as well.

    Parameters
    ----------
    dataset : xr.Dataset
        data to be prepared for export

    Returns
    -------
    pd.DataFrame
        data ready for export

    """
    df = dataset.to_dataframe()

    variable_unit_map = [
        (var_name, _get_unit(dataset[var_name])) for var_name in df.columns
    ]
    df = _update_header(df, variable_unit_map)

    # Helpers for adding to header climate variable names associated w/ stations
    station_df = pd.read_csv(HADISD_STATIONS_URL)
    station_lst = list(station_df.station)

    def _is_station(name):
        """Return True if `name` is an HadISD station name."""
        return name in station_lst

    variable_description_df = read_csv_file(VARIABLE_DESCRIPTIONS_CSV_PATH)
    variable_ids = variable_description_df.variable_id.values

    def _variable_id_to_name(var_id: str) -> str:
        """Convert variable ID to variable name.

        Return the "display_name" associated with the "variable_id" in
        variable_descriptions.csv. If `var_id` is not a "variable_id" in the
        CSV file, return an empty string.

        Parameters
        ----------
        var_id : str

        Returns
        -------
        str

        """
        if var_id in variable_ids:
            var_name_series = variable_description_df.loc[
                variable_ids == var_id, "display_name"
            ]
            var_name = var_name_series.to_list()[0]
            return var_name
        else:
            return ""

    def _get_station_variable_name(dataset: xr.Dataset, station: str) -> str:
        """Get name of climate variable stored in `dataset` variable `station`.

        Return an empty string if that is not possible.

        Parameters
        ----------
        dataset : xr.Dataset
        station : str

        Returns
        -------
        var_name : str

        """
        try:
            station_da = dataset[station]  # DataArray
            data_attrs = station_da.attrs
            if "variable_id" in data_attrs and data_attrs["variable_id"] is not None:
                var_id = data_attrs["variable_id"]
                var_name = _variable_id_to_name(var_id)
                return var_name
            else:
                return ""
        except:
            return ""

    # Add to header: name of any climate variable associated with stations
    column_names = df.columns.get_level_values(0)
    climate_var_lst = []
    for name in column_names:
        if _is_station(name):
            climate_var = _get_station_variable_name(dataset, station=name)
        else:
            climate_var = ""
        climate_var_lst.append(climate_var)

    if set(climate_var_lst) != {""}:
        # Insert climate variable names to the 2nd row
        header_df = df.columns.to_frame()
        header_df.insert(1, "", climate_var_lst)
        # The 1st row was named "variable" by `_update_header`
        header_df.variable = header_df.variable.map(_ease_access_in_R)
        df.columns = pd.MultiIndex.from_frame(header_df)

    return df


def _metadata_to_file(ds: xr.DataArray | xr.Dataset, output_name: str):
    """Write NetCDF metadata to a txt file alongside an exported CSV.

    Users can still access attributes after exporting to CSV.

    Parameters
    ----------
    ds : xr.DataArray | xr.Dataset
        Data whose global, coordinate, and variable attributes are written.
    output_name : str
        Path of the CSV file; a trailing ``.csv.gz`` is replaced by
        ``_metadata.txt``.

    Returns
    -------
    None

    """

    def _rchop(s, suffix):
        if suffix and s.endswith(suffix):
            return s[: -len(suffix)]
        return s

    output_name = _rchop(output_name, ".csv.gz")

    if os.path.exists(output_name + "_metadata.txt"):
        os.remove(output_name + "_metadata.txt")

    print(
        "NOTE: File metadata will be written in "
        + output_name
        + (
            "_metadata.txt. We recommend you download this along with "
            "the CSV for your records."
        )
    )

    with open(output_name + "_metadata.txt", "w") as f:
        f.write("======== Metadata for CSV file " + output_name + " ========")
        f.write("\n")
        f.write("\n")
        f.write("\n")
        f.write("===== Global file attributes =====")
        if type(ds) == xr.core.dataarray.DataArray:
            f.write("\n")
            f.write("Name: " + ds.name)
        f.write("\n")
        for att_keys, att_values in ds.attrs.items():
            f.write(str(att_keys) + " : " + str(att_values))
            f.write("\n")

        f.write("\n")
        f.write("\n")
        f.write("===== Coordinate descriptions =====")
        f.write("\n")
        f.write("Note: coordinate values are in the CSV")
        f.write("\n")

        for coord in ds.coords:
            f.write("\n")
            f.write("== " + str(coord) + " ==")
            f.write("\n")
            for att_keys, att_values in ds[coord].attrs.items():
                f.write(str(att_keys) + " : " + str(att_values))
                f.write("\n")

        if type(ds) == xr.core.dataset.Dataset:
            f.write("\n")
            f.write("\n")
            f.write("===== Variable descriptions =====")
            f.write("\n")

            for var in ds.data_vars:
                f.write("\n")
                f.write("== " + str(var) + " ==")
                f.write("\n")
                for att_keys, att_values in ds[var].attrs.items():
                    f.write(str(att_keys) + " : " + str(att_values))
                    f.write("\n")


def _export_to_csv(data: xr.DataArray | xr.Dataset, save_name: str):
    """Export user-selected data to CSV format.

    Export the xarray DataArray or Dataset `data` to a CSV file at
    `output_path`.

    Parameters
    ----------
    data : xr.DataArray | xr.Dataset
        data to export to CSV format
    save_name : str
        desired export file prefix

    Returns
    -------
    None

    """
    # Check file size and avail workspace disk space
    # raise error for not enough space
    # and warning for large file
    est_file_size = _estimate_file_size(data, "CSV")
    disk_space = shutil.disk_usage(os.path.expanduser("~"))[2] / bytes_per_gigabyte

    if disk_space <= est_file_size:
        raise Exception(
            "Not enough disk space to export data! You need at least "
            + str(round(est_file_size, 2))
            + (
                " GB free in the hub directory, which has 10 GB total space."
                " Try smaller subsets of space, time, scenario, and/or"
                " simulation; pick a coarser spatial or temporal scale;"
                " or delete any exported datasets which you have already"
                " downloaded or do not want."
            )
        )

    # Check if export file already exists and exit if so
    output_path = os.path.join(os.getcwd(), save_name)
    if os.path.exists(output_path):
        raise Exception(
            (
                f"File {save_name} exists. "
                "Please either delete that file from the work space "
                "or specify a new file name here."
            )
        )

    print("Exporting specified data to CSV...")
    _warn_large_export(est_file_size, 1.0)

    match data:
        case xr.DataArray():
            df = _dataarray_to_dataframe(data)
        case xr.Dataset():
            df = _dataset_to_dataframe(data)
        case _:
            raise Exception("Input data needs to be an Xarray DataArray or Dataset")

    # Warn about exceedance of Excel row or column limit
    excel_row_limit = 1048576
    excel_column_limit = 16384
    csv_nrows, csv_ncolumns = df.shape
    if csv_nrows > excel_row_limit or csv_ncolumns > excel_column_limit:
        warnings.warn(
            f"Dataset exceeds Excel limits of {excel_row_limit} rows "
            f"and {excel_column_limit} columns.",
            stacklevel=999,
        )

    _metadata_to_file(data, output_path)
    df.to_csv(output_path, compression="gzip")
    print(
        (
            "Saved! You can find your file(s) in the panel to the left"
            " and download to your local machine from there."
        )
    )


def export(
    data: xr.DataArray | xr.Dataset,
    filename: str = "dataexport",
    format: str = "NetCDF",
    mode: str = "local",
):
    """Save xarray data as NetCDF, Zarr, or CSV in the current working directory, or if Zarr optionally
    stream the export file to an AWS S3 scratch bucket and give download URL. NetCDF can only be written
    to the HUB user partition if it will fit. Zarr can either be written to the HUB user partition or to
    S3 scratch bucket using the mode option.

    Parameters
    ----------
    data : xr.DataArray | xr.Dataset
        Data to export, as output by e.g. `DataParameters.retrieve()`.
    filename : str, optional
        Output path. A trailing ``.csv.gz``, ``.csv``, ``.nc`` or ``.zarr``
        (case-insensitive) is replaced with the chosen format's extension.
        Otherwise the extension is appended. CSV uses ``.csv.gz``.
        The default is "dataexport".
    format : str, optional
        File format ("Zarr", "NetCDF", "CSV"). The default is "NetCDF".
    mode : str, optional
        Save location logic for Zarr file ("local", "s3"). The default is "local"

    Returns
    -------
    None

    """
    ftype = type(data)

    if ftype not in [xr.core.dataset.Dataset, xr.core.dataarray.DataArray]:
        raise Exception(
            "Cannot export object of type "
            + str(ftype).strip("<class >")
            + ". Please pass an Xarray Dataset or DataArray."
        )

    if type(filename) is not str:
        raise Exception(
            (
                "Please pass a string"
                " (any characters surrounded by quotation marks)"
                " for your file name."
            )
        )
    req_format = format.lower()

    if req_format not in ["zarr", "netcdf", "csv"]:
        raise Exception('Please select "Zarr", "NetCDF" or "CSV" as the file format.')

    extension_dict = {"zarr": ".zarr", "netcdf": ".nc", "csv": ".csv.gz"}

    # Keep dots in parent directories and values such as heat.1.5C.
    for suffix in (*extension_dict.values(), ".csv"):
        if filename.lower().endswith(suffix):
            filename = filename[: -len(suffix)]
            break

    save_name = filename + extension_dict[req_format]

    if (mode == "s3") and (req_format != "zarr"):
        raise Exception('To export to AWS S3 you must use the format="Zarr" option.')

    # now here is where exporting actually begins
    # we will have different functions for each file type
    # to keep things clean-ish
    match req_format:
        case "zarr":
            _export_to_zarr(data, save_name, mode)
        case "netcdf":
            _export_to_netcdf(data, save_name)
        case "csv":
            _export_to_csv(data, save_name)
        case _:
            raise Exception(
                'Please select "Zarr", "NetCDF" or "CSV" as the file format.'
            )


## TMY export functions
def _grab_dem_elev_m(lat: float, lon: float) -> float:
    """Pulls elevation value from the USGS Elevation Point Query Service,
    lat lon must be in decimal degrees (which it is after cleaning)
    Modified from:
    https://gis.stackexchange.com/questions/338392/getting-elevation-for-multiple-lat-long-coordinates-in-python

    Note: This is breaking at present (2/29/2024) -- setting to pulling station elevation from csv, 0 for custom

    Parameters
    ----------
    lat : float
        latitude of point of interest
    lon : float
        longitude of point of interest

    Returns
    -------
    float
        elevation at point of interest

    """
    url = r"https://epqs.nationalmap.gov/v1/json?"

    # define rest query params
    params = {"output": "json", "x": lon, "y": lat, "units": "Meters"}

    # format query string and return value
    result = requests.get((url + urllib.parse.urlencode(params)))

    # error checking on api call
    if "value" not in result.json():
        print("Please re-run the current cell to re-try the API call")
    else:
        dem_elev_long = float(result.json()["value"])
        # make sure to round off lat-lon values so they are not improbably precise for our needs
        dem_elev_short = np.round(dem_elev_long, decimals=2)

    return dem_elev_short.astype("float")


def _epw_format_data(df: pd.DataFrame) -> pd.DataFrame:
    """Constructs TMY output file in specific order and missing data codes
    Source: EnergyPlus Version 23.1.0 Documentation

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    df : pd.DataFrame

    """
    # Normalize internal variable names to EPW column names.
    # The TMY pipeline uses short display names (e.g. "Air Temperature at 2m")
    # but EPW format expects names with units (e.g. "Air temperature at 2m (degC)").
    _internal_to_epw = {
        "Air Temperature at 2m": "Air temperature at 2m (degC)",
        "Dew point temperature": "Dew point temperature at 2m (degC)",
        "Relative humidity": "Relative humidity (0-100)",
        "Surface Pressure": "Surface pressure (Pa)",
        "Instantaneous downwelling shortwave flux at bottom": "Instantaneous downwelling shortwave flux at bottom (W/m2)",
        "Shortwave surface downward direct normal irradiance": "Shortwave surface downward direct normal irradiance (W/m2)",
        "Shortwave surface downward diffuse irradiance": "Shortwave surface downward diffuse irradiance (W/m2)",
        "Wind direction at 10m": "Wind direction at 10m (degrees)",
        "Wind speed at 10m": "Wind speed at 10m (m/s)",
        "Instantaneous downwelling longwave flux at bottom": "Instantaneous downwelling longwave flux at bottom (W/m2)",
    }
    df = df.rename(columns=_internal_to_epw)

    # set time col to datetime object for easy split
    df["time"] = pd.to_datetime(df["time"])
    df = df.assign(
        year=df["time"].dt.year,
        month=df["time"].dt.month,
        day=df["time"].dt.day,
        hour=df["time"].dt.hour + 1,  # 1-24, not 0-23
        minute=df["time"].dt.minute,
    )

    # set epw variable order, very specific -- manually set
    # Note: vars not provided by AE are noted as missing
    colnames = [
        "year",
        "month",
        "day",
        "hour",
        "minute",
        "data_source",  # missing, must be exactly 25 chars
        "Air temperature at 2m (degC)",
        "Dew point temperature at 2m (degC)",
        "Relative humidity (0-100)",
        "Surface pressure (Pa)",
        "exthorrad",  # missing - extraterrestrial horizontal radiation
        "extdirrad",  # missing - extraterrestrial direct normal radiation
        "Instantaneous downwelling longwave flux at bottom (W/m2)",
        "Instantaneous downwelling shortwave flux at bottom (W/m2)",
        "Shortwave surface downward direct normal irradiance (W/m2)",
        "Shortwave surface downward diffuse irradiance (W/m2)",
        "glohorillum",  # missing - global horizontal illuminance (lx)
        "dirnorillum",  # missing - direct normal illuminance (lx)
        "difhorillum",  # missing - diffuse horizontal illuminance (lx)
        "zenlum",  # missing - zenith luminnace (lx)
        "Wind direction at 10m (degrees)",
        "Wind speed at 10m (m/s)",
        "totskycvr",  # missing - total sky cover (tenths)
        "opaqskycvr",  # missing - opaque sky cover (tenths)
        "visibility",  # missing - visibility (km)
        "ceiling_hgt",  # missing - ceiling height (m)
        "presweathobs",  # missing - present weather observation
        "presweathcodes",  # missing - present weather codes
        "precip_wtr",  # missing - precipitatble water (mm)
        "aerosol_opt_depth",  # missing - aerosol optical depth (thousandths)
        "snowdepth",  # missing - snow depth (cm)
        "days_last_snow",  # missing - days since last snow
        "albedo",  # missing - albedo
        "liq_precip_depth",  # missing - liquid precip depth (mm)
        "liq_precip_rate",  # missing - liquid precip rate (h)
    ]

    # set specific missing data flags per variable
    for var in [
        "exthorrad",
        "extdirrad",
        "dirnorrad",
        "zenlum",
        "visibility",
    ]:
        df[var] = 9999
    for var in ["glohorillum", "dirnorillum", "difhorillum"]:
        df[var] = 999900
    for var in ["days_last_snow", "liq_precip_rate"]:
        df[var] = 99
    for var in ["precip_wtr", "snowdepth", "albedo", "liq_precip_depth"]:
        df[var] = 999
    df["ceiling_hgt"] = 99999
    df["aerosol_opt_depth"] = 0.999
    df["presweathobs"] = 9
    df["presweathcodes"] = 999999999

    # Note: Setting cloud cover to 5, per stakeholder recommendation, indicates 5/10ths skycover = 50% cloudy
    # Note: At present AE has no plans to provide cloud coverage data
    for var in ["totskycvr", "opaqskycvr"]:
        df[var] = 5

    # lastly set data source / uncertainty flag (section 2.13 of doc)
    # on AE: ? = var does not fit source options
    # on AE: 9 = uncertainty unknown
    # note: must be exactly 25 chars
    df["data_source"] = "?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9"

    # resets col order and drops any unnamed column from original df
    df = df.reindex(columns=colnames)

    return df


def _leap_day_fix(df: pd.DataFrame) -> pd.DataFrame:
    """Addresses leap day inclusion in TMY dataframe bug by removing the extra nan rows and resetting time index to Feb 28

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    df_leap : pd.DataFrame

    """
    df_leap = df.copy(deep=True)
    df_leap["time"] = pd.to_datetime(df["time"])  # set time to datetime
    df_leap = df_leap.dropna()  # drops extra rows

    # 3 models have leap days, 1 model does not -- handling for both
    # handling for TaiESM1 (no leap day natively)
    match df_leap.sim.unique()[0]:
        case "WRF_TaiESM1_r1i1p1f1":
            df_leap["time"] = np.where(
                (df_leap.time.dt.month == 2) & (df_leap.time.dt.day == 29),
                df_leap.time - pd.DateOffset(days=1),
                df_leap.time,
            )  # reset remaining feb 29 hours to feb 28

        # handling for 3 models with native leap days
        case _:
            df_leap["time"] = pd.to_datetime(df["time"])  # set time to datetime
            df_leap = df_leap.loc[
                ~((df_leap.time.dt.month == 2) & (df_leap.time.dt.day == 29))
            ]

    return df_leap


def _find_missing_val_month(df: pd.DataFrame) -> int:
    """Finds month that does not match expected hours

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    int

    """
    hrs_per_month = {
        1: 744,
        2: 672,
        3: 744,
        4: 720,
        5: 744,
        6: 720,
        7: 744,
        8: 744,
        9: 720,
        10: 744,
        11: 720,
        12: 744,
    }
    for m in range(1, 13, 1):
        df_month = df.loc[df.time.dt.month == m]
        if len(df_month) != hrs_per_month[m]:
            return m


def _missing_hour_fix(df: pd.DataFrame) -> pd.DataFrame:
    """Addresses missing hour in TMY dataframe bug by adding the missing hour at the appropriate spot and duplicating the previous hour's values

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    df_fixed : pd.DataFrame

    Notes
    -----
    Only fixes missing hour if missing hour is not the first or last hour of the month.

    """
    df_missing = df.copy(deep=True)
    df_missing["time"] = pd.to_datetime(df["time"])  # set time to datetime

    # first identify where missing hour is
    miss_month = _find_missing_val_month(
        df_missing
    )  # typically march or april when DST "goes forward an hour"

    # brute force way - as it is not a continuous time index (months are spliced together)
    df_prior = df_missing.loc[
        df_missing.time.dt.month < miss_month
    ]  # data prior to miss_month
    df_post = df_missing.loc[
        df_missing.time.dt.month > miss_month
    ]  # data after miss_month

    # fix missing hour
    df_bad = df_missing.loc[
        df_missing.time.dt.month == miss_month
    ]  # pulls out just the month with the missing hour
    df_bad.index = pd.to_datetime(df_bad.time)

    # set up correct df of month with all hours
    df_full = pd.DataFrame(
        pd.date_range(start=df_bad.index.min(), end=df_bad.index.max(), freq="h")
    )
    missing_cols = [col for col in df_bad.columns]
    df_full[missing_cols] = np.nan
    df_full["time"] = df_full[0]
    df_full.index = pd.to_datetime(df_full.time)

    df_month_fixed = pd.concat([df_bad, df_full.dropna(axis=1, how="all")])
    df_month_fixed = df_month_fixed.drop_duplicates(subset=["time"], keep="first")
    df_month_fixed = df_month_fixed.drop(columns=["time", 0])
    df_month_fixed = df_month_fixed.sort_values(by="time", ascending=True)
    df_month_fixed = df_month_fixed.reset_index()
    df_month_fixed = df_month_fixed.ffill()  # fill from previous days values

    # concat dfs together
    df_fixed = pd.concat([df_prior, df_month_fixed, df_post])
    return df_fixed


def _tmy_8760_size_check(df: pd.DataFrame) -> pd.DataFrame:
    """Checks the size of the TMY dataframe for export to ensure that it is explicitly 8760 in size.
    There are several scenarios where the input TMY dataframe would not be 8760 in size:
    (1) Size 8761, additional single hour due to time change for local time. Fix removes the duplicate row (typically in Nov.)
    (2) Size 8759, missing a single hour due to time change for local time. Fix adds the missing row (typically in Mar/Apr) by filling in from the previous hour.
    (3) Size 8784, 24 extra hours due to inclusion of a leap year February and specific models that retain leap days. Fix removes the additional rows.
    (4) Size 8783, 24 extra hours due to inclusion of a leap year February and a missing hour due to time change. Fix adds missing row and removes additional leap day rows.
    (5) Size 8758, missing two single hours due to time change for local time. Fix adds the missing row by filling in from the previous hour. Run twice.
        e.g. March 2008 and April 2000 are both time change months. Source: https://en.wikipedia.org/wiki/History_of_time_in_the_United_States

    Note: This is a bug introduced by the time zone correction to local time and should be addressed in the future.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe of TMY to export

    Returns
    -------
    df : pd.Dataframe
        Dataframe of TMY to export, explicitly 8760 in size

    """
    # first drop any duplicate time rows -- some df with 8760 are 8759 with duplicate rows, i.e., not a true 8760
    df_to_check = df.copy(deep=True)
    df_to_check = df_to_check.drop_duplicates(subset=["time"], keep="first")

    # fix cases
    match len(df_to_check):
        case 8760:
            # Find edge case where 8760 has partial 2-29
            return _leap_day_fix(df_to_check)
        case 8759:  # Missing hour, add missing row
            df_to_check = _missing_hour_fix(df_to_check)
            return df_to_check
        case 8784:  # Leap day added, remove Feb 29
            df_to_check = _leap_day_fix(df_to_check)
            return df_to_check
        case 8783:  # Leap day added and missing hour
            # remove leap day
            df_to_check = _leap_day_fix(df_to_check)
            # add missing hour
            df_to_check = _missing_hour_fix(df_to_check)
            return df_to_check
        case 8758:  # double missing hour
            df_to_check = _missing_hour_fix(df_to_check)  # march fix
            df_to_check = _missing_hour_fix(df_to_check)  # april fix
            return df_to_check
        case 8782:  # Leap day and double missing hour
            # remove leap day
            df_to_check = _leap_day_fix(df_to_check)
            # add missing hours
            df_to_check = _missing_hour_fix(df_to_check)  # march fix
            df_to_check = _missing_hour_fix(df_to_check)  # april fix
            return df_to_check
        case _:  # none of the above
            print(
                "Error: The size of the input dataframe ({}) does not comform to standard 8760 size. Please confirm.".format(
                    len(df)
                )
            )
            return None


def _tmy_reset_time_for_gwl(df: pd.DataFrame, years: Tuple[int, int]) -> pd.DataFrame:
    """
    Change dummy time in GWL data to start at year 0001
    for writing TMY results.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe of TMY data to export
    """

    gwl_years = range(years[0], years[1] + 1)

    def replace_year(datestr: str) -> str:
        """Get the corresponding year in the warming level"""
        year = int(datestr.split("-")[0])
        year_n = int(year - 2000)
        year_str = str(gwl_years[year_n])
        datestr = year_str + "-" + "-".join(datestr.split("-")[1:])
        return datestr

    cleaned_years = [replace_year(str(t)) for t in df["time"]]
    df["time"] = cleaned_years
    return df


def write_tmy_file(
    filename_to_export: str,
    df: pd.DataFrame,
    years: Tuple[int, int],
    location_name: str,
    station_code: int,
    stn_lat: float,
    stn_lon: float,
    stn_state: str,
    stn_elev: float = 0.0,
    file_ext: str = "epw",
    xmy_header: dict = UNSET,
):
    """Exports TMY data either as .epw, .csv, or .tmy file

    Parameters
    ----------
    filename_to_export : str
        Filename string, constructed with station name and simulation
    df : pd.DataFrame
        Dataframe of TMY data to export
    years : Tuple[int, int]
        Tuple containing climatology start and end years
    location_name : str
        Location name string, often station name
    station_code : int
        Station code
    stn_lat : float
        Station latitude
    stn_lon : float
        Station longitude
    stn_state : str
        State of station location
    stn_elev : float, optional
        Elevation of station, default is 0.0
    file_ext : str, optional
        File extension for export, default is .epw, options are "epw", "csv", and "tmy"
    xmy_header : dict, optional
        XMY header information. Contains "extremes_type" ("hot","cold", or int(percentile))
        and "xmy_type" ("shock" or "persistence"). Default UNSET for TMY case

    Returns
    -------
    None

    """
    station_df = pd.read_csv(HADISD_STATIONS_URL)

    # check that data passed is a DataFrame object
    if type(df) != pd.DataFrame:
        raise ValueError(
            "The function requires a pandas DataFrame object as the data input"
        )

    # normalize simulation column name
    if "simulation" in df.columns and "sim" not in df.columns:
        df = df.rename(columns={"simulation": "sim"})

    # size check on TMY dataframe
    df = _tmy_8760_size_check(df)

    # Normalize time format: fix functions in _tmy_8760_size_check may
    # convert time to datetime objects (with seconds).  Re-format to
    # consistent "%Y-%m-%d %H:%M" strings so downstream writers and
    # _tmy_reset_time_for_gwl see a uniform format.
    df["time"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d %H:%M")

    if "warming_level" in df.columns:
        # Convert time axis from dummy time to warming level specific years
        df = _tmy_reset_time_for_gwl(df, years)

    def _utc_offset_timezone(lat, lon):
        """Based on user input of lat lon, returns the UTC offset for that timezone

        Parameters
        ----------
        lat : float
            latitude of point of interest
        lon : float
            longitude of point of interest

        Returns
        -------
        str

        Modified from:
        https://stackoverflow.com/questions/5537876/get-utc-offset-from-time-zone-name-in-python

        """
        tf = TimezoneFinder()
        tzn = tf.timezone_at(lng=lon, lat=lat)

        time_now = datetime.datetime.now(pytz.timezone(tzn))
        tz_offset = time_now.utcoffset().total_seconds() / 60 / 60

        diff = "{:d}".format(int(tz_offset))

        return diff

    # custom location input handling
    match station_code:
        case str():  # custom code passed
            station_code = station_code
            state = stn_state
            timezone = _utc_offset_timezone(lon=stn_lon, lat=stn_lat)
            elevation = (
                stn_elev  # default of 0.0 on custom inputs if elevation is not provided
            )

        case int():  # hadisd station code passed
            # look up info
            if station_code in station_df["station id"].values:
                state = station_df.loc[station_df["station id"] == station_code][
                    "state"
                ].values[0]
                elevation = station_df.loc[station_df["station id"] == station_code][
                    "elevation"
                ].values[0]
                station_code = str(station_code)[:6]
                timezone = _utc_offset_timezone(lon=stn_lon, lat=stn_lat)
        case _:
            raise ValueError("station_code needs to be either str or int")

    def _gwl_or_time_str(filename: str) -> str:
        """Based on filename construction pass the appropriate approach to _tmy_header

        Parameters
        ----------
        filename : str
            name of TMY file to be exported

        Returns
        -------
        str
        """

        # string matching for GWL or Time-based approach
        gwl_str = {"warming", "present", "future", "century"}

        if any(word in filename for word in gwl_str):
            return "GWL"
        return "Time-based"

    def _tmy_header(
        filename: str,
        location_name: str,
        station_code: int,
        stn_lat: float,
        stn_lon: float,
        state: str,
        timezone: str,
        elevation: float,
        years: Tuple[int, int],
        df: pd.DataFrame,
    ) -> list[str]:
        """Constructs the header for the TMY output file in .tmy format

        Parameters
        ----------
        filename : str
        location_name : str
        station_code : int
        stn_lat : float
        stn_lon : float
        state : str
        timezone : str
        elevation : float
        years : Tuple[int, int]
        df : pd.DataFrame

        Returns
        -------
        headers : list[str]

        Source: https://www.docs.nlr.gov/docs/fy08osti/43156.pdf (pg. 3)

        """
        # custom filename approach handling
        gwl_or_time = _gwl_or_time_str(filename)

        # line 1 - site information
        # line 1: USAF, station name quote delimited, state, time zone, lat, lon, elev (m)
        line_1 = "{0},'{1}',{2},{3},{4},{5},{6},Generated on Cal-Adapt Analytics Engine, Simulation: {7},TMY data produced using {8}-{9} climatological period,Approach: {10},\n".format(
            station_code,
            location_name,
            state,
            timezone,
            stn_lat,
            stn_lon,
            elevation,
            df["sim"].values[0],
            years[0],
            years[1],
            gwl_or_time,
        )

        # line 2 - data field name and units, manually setting to ensure matches TMY3 labeling
        line_2 = (
            ",".join(
                [
                    "time",
                    "Air temperature at 2m (degC)",
                    "Dew point temperature at 2m (degC)",
                    "Relative humidity (0-100)",
                    "Instantaneous downwelling shortwave flux at bottom (W/m2)",
                    "Shortwave surface downward direct normal irradiance (W/m2)",
                    "Shortwave surface downward diffuse irradiance (W/m2)",
                    "Instantaneous downwelling longwave flux at bottom (W/m2)",
                    "Wind speed at 10m (m/s)",
                    "Wind direction at 10m (degrees)",
                    "Surface pressure (Pa)",
                ]
            )
            + "\n"
        )

        headers = [line_1, line_2]

        return headers

    def _epw_header(
        location_name: str,
        station_code: int,
        stn_lat: float,
        stn_lon: float,
        state: str,
        timezone: str,
        elevation: float,
        years: Tuple[int, int],
        df: pd.DataFrame,
        xmy_header: dict = UNSET,
    ) -> list[str]:
        """Constructs the header for the TMY output file in .epw format

        Parameters
        ----------
        location_name : str
        station_code : int
        stn_lat : float
        stn_lon : float
        state : str
        timezone : str
        elevation : float
        df : pd.DataFrame
        xmy_header : dict

        Returns
        -------
        headers : list[str]

        Source: EnergyPlus Version 23.1.0 Documentation

        """
        # line 1 - location, location name, state, country, WMO, lat, lon
        # line 1 - location, location name, state, country, weather station number (2 cols), lat, lon, time zone, elevation
        line_1 = f"LOCATION,{location_name.upper()},{state},USA,{'Custom_{}'.format(station_code)},{station_code},{stn_lat},{stn_lon},{timezone},{elevation}\n"

        # line 2 - design conditions, leave blank for now
        line_2 = "DESIGN CONDITIONS,0\n"

        # line 3 - typical/extreme periods, leave blank for now
        line_3 = "TYPICAL/EXTREME PERIODS,0\n"

        # line 4 - ground temperatures, leave blank for now
        line_4 = "GROUND TEMPERATURES,0\n"

        # line 5 - holidays/daylight savings, leap year (yes/no), daylight savings start, daylight savings end, num of holidays
        line_5 = "HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0\n"

        # Format the TMY/XMY comments details, especially for XMY types
        if xmy_header is UNSET:
            profile_type = "TMY"
            data_type = "data"
        else:
            profile_type = "XMY"
            xmy_type = xmy_header["xmy_type"].upper()
            extreme_type = xmy_header["extreme_type"]
            if xmy_type == "PERSISTENCE":
                extreme_type = f"p{extreme_type}"
            else:
                extreme_type = extreme_type.upper()
            data_type = f"{extreme_type} {xmy_type} data"

        # Write the comments, line 6 & 7
        if "warming_level" in df.columns:
            warming_level = df["warming_level"].values[0]
            simulation = df["sim"].values[0]
            # line 6 - comments 1, going to include simulation + warming level information here
            line_6 = f"COMMENTS 1,{profile_type} data produced on the Cal-Adapt Analytics Engine; Warming Level {warming_level}degC; Simulation {simulation}\n"
            # line 7 - comments 2, including date range here from which TMY calculated
            line_7 = f"COMMENTS 2,{profile_type} {data_type} produced using {warming_level}degC warming level; Model years for {warming_level}degC warming level in simulation {simulation} are {years[0]}-{years[1]}; Ground temps are not provided\n"
        else:
            # line 6 - comments 1, going to include simulation + scenario information here
            if "scenario" in df.columns:
                # get_data approach has a separate scenario column
                # the scenario is not included in the simulation name
                scenario = df["scenario"].values[0]
                line_6 = f"COMMENTS 1,{profile_type} data produced on the Cal-Adapt Analytics Engine; Simulation {df['sim'].values[0]}; Scenario {scenario}\n"
            else:
                # new core approach does not have a separate scenario column, scenario is included in simulation name
                # scenario information is included in the simulation name
                line_6 = f"COMMENTS 1,{profile_type} data produced on the Cal-Adapt Analytics Engine; Simulation {df['sim'].values[0]}\n"
            # line 7 - comments 2, including date range here from which TMY calculated
            line_7 = f"COMMENTS 2,{profile_type} {data_type} produced using {years[0]}-{years[1]} climatological period; Ground temps are not provided\n"

        # line 8 - data periods, num data periods, num records per hour, data period name, data period start day of week, data period start (Jan 1), data period end (Dec 31)
        line_8 = "DATA PERIODS,1,1,Data,Sunday,1/ 1,12/31\n"

        headers = [line_1, line_2, line_3, line_4, line_5, line_6, line_7, line_8]

        return headers

    # Get data type to display in file write confirmations
    if xmy_header is UNSET:
        data_type = "TMY"
    else:
        data_type = "XMY"

    # typical meteorological year format
    match file_ext:
        # .csv export files or identical to .tmy export files in all ways by the export extension
        case "tmy" | "csv":
            if file_ext == "tmy":
                path_to_file = filename_to_export + ".tmy"
            else:
                path_to_file = filename_to_export + ".csv"

            with open(path_to_file, "w") as f:
                f.writelines(
                    _tmy_header(
                        filename_to_export,
                        location_name,
                        station_code,
                        stn_lat,
                        stn_lon,
                        state,
                        timezone,
                        elevation,
                        years,
                        df,
                    )
                )  # writes required header lines
                # Keep only time + the 10 TMY variables, in the order
                # that matches the line-2 header written by _tmy_header.
                tmy_data_cols = [
                    "time",
                    "Air Temperature at 2m",
                    "Dew point temperature",
                    "Relative humidity",
                    "Instantaneous downwelling shortwave flux at bottom",
                    "Shortwave surface downward direct normal irradiance",
                    "Shortwave surface downward diffuse irradiance",
                    "Instantaneous downwelling longwave flux at bottom",
                    "Wind speed at 10m",
                    "Wind direction at 10m",
                    "Surface Pressure",
                ]
                tmy_data_cols_with_units = [
                    "time",
                    "Air temperature at 2m (degC)",
                    "Dew point temperature at 2m (degC)",
                    "Relative humidity (0-100)",
                    "Instantaneous downwelling shortwave flux at bottom (W/m2)",
                    "Shortwave surface downward direct normal irradiance (W/m2)",
                    "Shortwave surface downward diffuse irradiance (W/m2)",
                    "Instantaneous downwelling longwave flux at bottom (W/m2)",
                    "Wind speed at 10m (m/s)",
                    "Wind direction at 10m (degrees)",
                    "Surface pressure (Pa)",
                ]
                cols = (
                    tmy_data_cols
                    if tmy_data_cols[1] in df.columns
                    else tmy_data_cols_with_units
                )
                df = df[cols]
                dfAsString = df.to_csv(sep=",", header=False, index=False)
                f.write(dfAsString)  # writes data in TMY format
            print(
                f"{data_type} data exported to .{file_ext} format with filename {path_to_file}, with size {len(df)}"
            )
        # energy plus weather format
        case "epw":
            path_to_file = filename_to_export + ".epw"
            with open(path_to_file, "w") as f:
                f.writelines(
                    _epw_header(
                        location_name,
                        station_code,
                        stn_lat,
                        stn_lon,
                        state,
                        timezone,
                        elevation,
                        years,
                        df,
                        xmy_header,
                    )
                )  # writes required header lines
                # WL time change happens in _epw_format_data if needed
                df_string = _epw_format_data(df).to_csv(
                    sep=",", header=False, index=False
                )
                f.write(df_string)  # writes data in EPW format
            print(
                f"{data_type} data exported to .epw format with filename {filename_to_export}, with size {len(df)}"
            )
        case _:
            print(
                'Please pass either "tmy","epw", or "csv" as a file format for export.'
            )
