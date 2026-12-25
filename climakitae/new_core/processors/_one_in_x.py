"""1-in-X return-period workflow for the ``metric_calc`` processor."""

import gc
import logging
import time as time_module
import warnings
from typing import Union

import numpy as np
import scipy.stats as stats
import xarray as xr
from joblib import Parallel, cpu_count, delayed
from pandas.errors import OutOfBoundsDatetime
from tqdm.auto import tqdm

from climakitae.core.constants import (
    BYTES_TO_GB_FACTOR,
    BYTES_TO_MB_FACTOR,
    MEDIUM_ARRAY_THRESHOLD_BYTES,
    MIN_BOOTSTRAP_SUCCESS_FRACTION,
    MIN_VALID_DATA_POINTS,
    ONE_IN_X_PARALLEL_MIN_FITS,
    RETURN_VALUE_PRECISION,
    SMALL_ARRAY_THRESHOLD_BYTES,
    UNSET,
)
from climakitae.explore.threshold_tools import (
    _get_distr_func,
    _get_fitted_distr,
)
from climakitae.new_core.processors._block_extremes import _get_block_maxima_optimized
from climakitae.util.utils import add_dummy_time_to_wl

logger = logging.getLogger(__name__)


class ReturnPeriodFitter:
    """Fit extreme value distributions for 1-in-X return periods and values.

    The fitter owns the ``one_in_x`` settings of ``metric_calc``, the bootstrap
    random streams, and the worker count. :class:`MetricCalc` creates one fitter
    and calls :meth:`fit` on each dataset.

    Parameters
    ----------
    config : dict
        The ``one_in_x`` configuration. Exactly one of ``return_periods`` or
        ``return_values`` is required. See :class:`MetricCalc` for all keys.

    Raises
    ------
    ValueError
        If neither or both of ``return_periods`` and ``return_values`` are set,
        or if they are not a number, list, tuple, or array.
    """

    def __init__(self, config: dict):
        """Store the 1-in-X settings and start the bootstrap streams.

        Parameters
        ----------
        config : dict
            The ``one_in_x`` configuration.
        """
        # Required parameters - either return_periods or return_values must be set
        self.return_periods = config.get("return_periods", UNSET)
        self.return_values = config.get("return_values", UNSET)
        if self.return_periods is UNSET:
            if self.return_values is UNSET:
                raise ValueError(
                    "return_periods or return_values is required for 1-in-X calculations"
                )
        if self.return_periods is not UNSET:
            if self.return_values is not UNSET:
                raise ValueError(
                    "Only set one of return_periods or return_values for 1-in-X calculations"
                )

        # Setting up a helper function to convert the return_periods and return_values data
        def _data_to_np_array(
            data_to_convert: Union[list, tuple, np.ndarray],
        ) -> np.ndarray:
            """Take data in a list, tuple, or array format and return as a numpy array.

            Parameters
            ----------
            data_to_convert: list, tuple or np.ndarray
                Data to convert to numpy array format

            Returns
            -------
            np.ndarray
            """
            match data_to_convert:
                case np.ndarray():
                    return data_to_convert
                case float() | int():
                    return np.array([data_to_convert])
                case list() | tuple():
                    return np.array(data_to_convert)
                case _:
                    raise ValueError(
                        f"Expected type np.ndarray, list, or tuple. Got {type(data_to_convert)}."
                    )

        # Convert to numpy array for consistency
        if self.return_periods is not UNSET:
            self.return_periods = _data_to_np_array(self.return_periods)
        elif self.return_values is not UNSET:
            self.return_values = _data_to_np_array(self.return_values)

        # Optional parameters with defaults
        self.distribution = config.get("distribution", "gev")
        self.extremes_type = config.get("extremes_type", "max")
        self.event_duration = config.get("event_duration", (1, "day"))
        self.grouped_duration = config.get("grouped_duration", UNSET)
        self.block_size = config.get("block_size", 1)
        self.bootstrap_runs = config.get("bootstrap_runs", 100)
        self.bootstrap_seed = config.get("bootstrap_seed", None)
        self.n_workers = config.get("n_workers", "auto")
        self._reset_bootstrap_streams()
        self.goodness_of_fit_test = config.get("goodness_of_fit_test", True)
        self.print_goodness_of_fit = config.get("print_goodness_of_fit", True)
        self.variable_preprocessing = config.get("variable_preprocessing", {})
        self.check_ess = config.get("check_ess", True)

        # Confidence interval setting
        alpha = config.get("alpha", UNSET)
        if alpha is UNSET:
            self.conf_int_lower_bound = UNSET
            self.conf_int_upper_bound = UNSET
        else:
            self.conf_int_lower_bound = (
                alpha * 100.0
            ) / 2  # two-tailed confidence limit as percent
            self.conf_int_upper_bound = 100.0 - self.conf_int_lower_bound

    def describe(self) -> str:
        """Describe the 1-in-X calculation for dataset metadata.

        Returns
        -------
        str
            One sentence fragment that names the return periods or values,
            the distribution, the extremes type, and the event duration.
        """
        if self.return_periods is not UNSET:
            targets = ", ".join(map(str, self.return_periods))
            what = f"1-in-X return values for periods [{targets}]"
        else:
            targets = ", ".join(map(str, self.return_values))
            what = f"1-in-X return periods for values [{targets}]"
        return (
            f"{what} were calculated using {self.distribution} distribution with "
            f"{self.extremes_type} extremes over {self.event_duration[0]} "
            f"{self.event_duration[1]} events"
        )

    def _reset_bootstrap_streams(self) -> None:
        """Start a new family of per-series bootstrap random streams.

        Every fitted series draws from its own stream keyed by its position, so
        seeded results do not depend on worker count or batching.
        """
        if self.bootstrap_seed is None:
            self._bootstrap_entropy = np.random.SeedSequence().entropy
        else:
            self._bootstrap_entropy = self.bootstrap_seed
        self._next_series_index = 0

    def fit(self, data: xr.Dataset | xr.DataArray) -> xr.Dataset:
        """
        Calculate 1-in-X return values on a single Dataset or DataArray.

        Optimized version that processes simulations in vectorized batches where possible.

        Parameters
        ----------
        data : xr.Dataset | xr.DataArray
            The data on which to calculate 1-in-X return values.

        Returns
        -------
        xr.Dataset
            Dataset with return_value and p_values DataArrays. For multi-variable datasets,
            each variable's results are prefixed (e.g., `var1_return_values`, `var2_return_values`).
        """
        ### The DataArray may have missing gridcells, since the WRF grid is not lat/lon, or the clipping may have may this DataArray an irregular shape.
        ### To resolve this, we will select all the valid gridcells from `data`, pass them through the calculation, and then re-insert them back into the original grid shape with NaNs where appropriate.

        # Handle Dataset vs DataArray
        if isinstance(data, xr.Dataset):
            # Process all variables in the dataset
            var_names = list(data.data_vars)
            if len(var_names) == 0:
                raise ValueError("Dataset has no data variables")

            if len(var_names) == 1:
                # Single variable - process as before
                var_name = var_names[0]
                data_array = data[var_name]
            else:
                # Multiple variables - process each and merge results
                logger.info("Processing %d variables: %s", len(var_names), var_names)
                results = []
                for var_name in var_names:
                    logger.info("Processing variable: %s", var_name)
                    var_result = self.fit(data[var_name])
                    # Rename variables to include source variable name
                    if self.return_periods is not UNSET:
                        var_result = var_result.rename(
                            {
                                "return_values": f"{var_name}_return_values",
                                "conf_int_lower_limit": f"{var_name}_conf_int_lower_limit",
                                "conf_int_upper_limit": f"{var_name}_conf_int_upper_limit",
                                "p_values": f"{var_name}_p_values",
                            }
                        )
                    else:
                        var_result = var_result.rename(
                            {
                                "return_periods": f"{var_name}_return_periods",
                                "conf_int_period_lower_limit": f"{var_name}_conf_int_period_lower_limit",
                                "conf_int_period_upper_limit": f"{var_name}_conf_int_period_upper_limit",
                                "conf_int_prob_lower_limit": f"{var_name}_conf_int_prob_lower_limit",
                                "conf_int_prob_upper_limit": f"{var_name}_conf_int_prob_upper_limit",
                                "p_values": f"{var_name}_p_values",
                            }
                        )
                    results.append(var_result)

                # Merge all results into a single dataset
                merged = xr.merge(results)
                logger.info("Merged %d variable results", len(var_names))
                return merged
        else:
            data_array = data
            var_name = str(data_array.name) if data_array.name else "data"

        # Check if we have a simulation dimension
        if "sim" not in data_array.dims:
            raise ValueError("Data must have a 'sim' dimension for 1-in-X calculations")

        # Smart memory management for Dask arrays
        if hasattr(data_array, "chunks") and data_array.chunks is not None:
            logger.info("Detected Dask array - using optimized chunked processing...")
            # Only compute if the array is small enough, otherwise process in chunks
            total_size = data_array.nbytes  # Estimate bytes (assuming float64)
            logger.info(
                "Total size of data array: %.2f MB",
                total_size / BYTES_TO_MB_FACTOR,
            )

            # Use different strategies based on data size
            if total_size < SMALL_ARRAY_THRESHOLD_BYTES:
                logger.info("Small array detected - loading into memory...")
                data_array = data_array.compute()
            elif total_size < MEDIUM_ARRAY_THRESHOLD_BYTES:
                logger.info(
                    "Medium array detected - using Dask-aware chunked processing..."
                )
            else:
                logger.info("Large array detected - using Dask optimization...")

        # Check if we have a time dimension, and add dummy time or frequency if needed
        if "time" not in data_array.dims:
            try:
                data_array = add_dummy_time_to_wl(data_array)
                # Frequency needed for _apply_duration_filter_vectorized later on
                data_array.attrs["frequency"] = "day"
            except OutOfBoundsDatetime:
                data_array = add_dummy_time_to_wl(data_array, freq_name="1hr")
                data_array.attrs["frequency"] = "1hr"
        else:
            # Check if we have a frequency
            if data_array.attrs.get("frequency", "") == "":
                # Check the time difference at first step
                diff = data_array.time[1] - data_array.time[0]
                if diff == np.timedelta64(1, "D"):
                    data_array.attrs["frequency"] = "day"
                elif diff == np.timedelta64(1, "h"):
                    data_array.attrs["frequency"] = "1hr"
                else:
                    # monthly is the third allowed option
                    data_array.attrs["frequency"] = "mon"

        # Apply variable-specific preprocessing
        data_array = self._preprocess_variable_for_one_in_x(data_array, var_name)

        if self.return_periods is not UNSET:
            logger.info(
                "Calculating 1-in-%s year return values using %s distribution...",
                self.return_periods,
                self.distribution,
            )
        else:
            logger.info(
                "Calculating return periods for return values %s using %s distribution...",
                self.return_values,
                self.distribution,
            )
        return self._calculate_one_in_x_vectorized(data_array)

    def _bootstrap(
        self,
        block_maxima_1d: np.ndarray,
        return_periods: np.ndarray = UNSET,
        return_values: np.ndarray = UNSET,
        distr: str = "gev",
        block_size: int = 1,
        extremes_type: str = "max",
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Function for making a bootstrap-calculated value from input array

        Determines a bootstrap-calculated value for relevant parameters from an
        input maximum series.

        Parameters
        ----------
        block_maxima_1d : np.ndarray
            Block maximum series
        return_periods : np.ndarray
            Array of return periods in years (e.g., [10, 25, 50, 100]).
        return_values : np.ndarray
            Array of return values in data units.
        distr : str, optional
            Distribution type for fitting. Options: "gev", "gumbel", "weibull",
            "pearson3", "genpareto", "gamma". Default: "gev".
        block_size : int, optional
            Block size in years. Default: 1
        extremes_type : str, optional
            Type of extremes: "max" for maxima, "min" for minima. Default: "max".
        rng : np.random.Generator, optional
            Random generator used for resampling. Default: a fresh unseeded one.

        Returns
        -------
        np.ndarray
            One bootstrap estimate per requested return period or value; all NaN
            if the fit failed.

        """
        n_outputs = len(
            return_periods if return_periods is not UNSET else return_values
        )
        valid_data = block_maxima_1d[~np.isnan(block_maxima_1d)]
        if len(valid_data) < MIN_VALID_DATA_POINTS:
            return np.full(n_outputs, np.nan)
        if rng is None:
            rng = np.random.default_rng()
        new_bms = rng.choice(valid_data, size=len(valid_data), replace=True)

        try:
            result, _ = self._fit_return_variable_1d(
                new_bms,
                return_periods,
                return_values,
                distr,
                block_size=block_size,
                extremes_type=extremes_type,
                get_p_value=False,
            )
        except (ValueError, ZeroDivisionError):
            result = np.full(n_outputs, np.nan)

        return result

    def _conf_int(
        self,
        block_maxima_1d: np.ndarray,
        return_periods: np.ndarray = UNSET,
        return_values: np.ndarray = UNSET,
        distr: str = "gev",
        bootstrap_runs: int = 100,
        conf_int_lower_bound: float = 2.5,
        conf_int_upper_bound: float = 97.5,
        block_size: int = 1,
        extremes_type: str = "max",
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Function for generating lower and upper limits of confidence interval

        Returns lower and upper limits of confidence interval given selected parameters.

        Parameters
        ----------
        block_maxima_1d : np.ndarray
            Block maximum series
        return_periods : np.ndarray
            Array of return periods in years (e.g., [10, 25, 50, 100]).
        return_values : np.ndarray
            Array of return values in data units.
        distr : str, optional
            Distribution type for fitting. Options: "gev", "gumbel", "weibull",
            "pearson3", "genpareto", "gamma". Default: "gev".
        bootstrap_runs : int
            Number of bootstrap samples
        conf_int_lower_bound : float
            Confidence interval lower bound
        conf_int_upper_bound : float
            Confidence interval upper bound
        block_size : int
            block size, in years, of the provided block maximum series
        extremes_type : str, optional
            Type of extremes: "max" for maxima, "min" for minima. Default: "max".
        rng : np.random.Generator, optional
            Random generator shared by all bootstrap runs. Default: a fresh
            unseeded one.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Tuple containing:
            - conf_int_lower_limit: Lower limit of confidence interval
            - conf_int_upper_limit: Upper limit of confidence interval

        Notes
        -----
        Failed bootstrap fits are ignored, but if fewer than
        MIN_BOOTSTRAP_SUCCESS_FRACTION of runs succeed for a return period or
        value, its limits are NaN.
        """
        bootstrap_values = []
        if rng is None:
            rng = np.random.default_rng()

        for _ in range(bootstrap_runs):
            result = self._bootstrap(
                block_maxima_1d,
                return_periods,
                return_values,
                distr,
                block_size,
                extremes_type,
                rng=rng,
            )
            bootstrap_values.append(result)

        bootstrap_values = np.stack(bootstrap_values, axis=0)

        # Failed fits are NaN; ignore them unless too many failed to trust the interval
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            conf_int_array = np.nanpercentile(
                bootstrap_values, [conf_int_lower_bound, conf_int_upper_bound], axis=0
            )
        n_successful = np.sum(~np.isnan(bootstrap_values), axis=0)
        too_few = n_successful < MIN_BOOTSTRAP_SUCCESS_FRACTION * bootstrap_runs
        conf_int_array[:, too_few] = np.nan

        conf_int_lower_limit = conf_int_array[0]
        conf_int_upper_limit = conf_int_array[1]

        return conf_int_lower_limit, conf_int_upper_limit

    def _fit_return_variable_1d(
        self,
        block_maxima_1d: np.ndarray,
        return_periods: np.ndarray = UNSET,
        return_values: np.ndarray = UNSET,
        distr: str = "gev",
        block_size: int = 1,
        extremes_type: str = "max",
        get_p_value: bool = False,
    ) -> tuple[np.ndarray, float]:
        """
        Fit a distribution to 1D block maxima and calculate return values.

        This function fits a statistical distribution to the block maxima series
        and calculates return values for the specified return periods.

        Parameters
        ----------
        block_maxima_1d : np.ndarray
            1D array of block maxima values (e.g., annual maxima).
        return_periods : np.ndarray
            Array of return periods in years (e.g., [10, 25, 50, 100]).
        return_values : np.ndarray
            Array of return values in data units.
        distr : str, optional
            Distribution type for fitting. Options: "gev", "gumbel", "weibull",
            "pearson3", "genpareto", "gamma". Default: "gev".
        block_size : int
            block size, in years, of the provided block maximum series
        extremes_type : str, optional
            Type of extremes: "max" for maxima, "min" for minima. Default: "max".
        get_p_value : bool, optional
            Whether to calculate and return p-value from KS test. Default: False.

        Returns
        -------
        tuple[np.ndarray, float]
            Tuple containing:
            - return_values or return_periods: Array of return values or periods for each return period
            - p_value: P-value from Kolmogorov-Smirnov test (np.nan if not calculated)

        Notes
        -----
        Requires at least MIN_VALID_DATA_POINTS (3) non-NaN values for fitting.
        Returns arrays of NaN if fitting fails.
        return_periods and return_values are mutually exclusive parameters. return_periods will be used if both are provided.
        """
        # Remove NaN values
        valid_data = block_maxima_1d[~np.isnan(block_maxima_1d)]

        # Need at least 3 valid data points for meaningful distribution fitting
        if len(valid_data) < MIN_VALID_DATA_POINTS:
            if return_periods is not UNSET:
                return np.full_like(return_periods, np.nan, dtype=float), np.nan
            else:
                return np.full_like(return_values, np.nan, dtype=float), np.nan

        try:
            # _get_fitted_distr works with array-like inputs (numpy or xarray)
            # and returns (dict[str, float], rv_continuous_frozen)
            # Type ignore needed because threshold_tools.py has incorrect type annotation
            result = _get_fitted_distr(
                valid_data, distr, _get_distr_func(distr)  # type: ignore[arg-type]
            )
            parameters: dict[str, float] = result[0]  # type: ignore[index, assignment]
            fitted_distr = result[1]  # type: ignore[index]

            match distr:
                case "gev":
                    cdf = "genextreme"
                    args = (parameters["c"], parameters["loc"], parameters["scale"])
                case "gumbel":
                    cdf = "gumbel_r"
                    args = (parameters["loc"], parameters["scale"])
                case "weibull":
                    cdf = "weibull_min"
                    args = (parameters["c"], parameters["loc"], parameters["scale"])
                case "pearson3":
                    cdf = "pearson3"
                    args = (parameters["skew"], parameters["loc"], parameters["scale"])
                case "genpareto":
                    cdf = "genpareto"
                    args = (parameters["c"], parameters["loc"], parameters["scale"])
                case "gamma":
                    cdf = "gamma"
                    args = (parameters["a"], parameters["loc"], parameters["scale"])
                case _:
                    raise ValueError(
                        'invalid distribution type. expected one of the following: ["gev", "gumbel", "weibull", "pearson3", "genpareto", "gamma"]'
                    )

            if get_p_value:
                ks = stats.kstest(valid_data, cdf, args=args)
                p_value = ks[1]

            # Calculate return values for each return period
            if return_periods is not UNSET:
                # Adjustment with block_size to get annual probability
                event_prob = block_size / return_periods
                if extremes_type == "max":
                    return_events = 1.0 - event_prob
                else:  # min
                    return_events = event_prob
                return_values = np.round(
                    fitted_distr.ppf(return_events), RETURN_VALUE_PRECISION  # type: ignore[union-attr]
                )

                if get_p_value:
                    return (
                        return_values,
                        p_value,
                    )
                else:
                    return (
                        return_values,
                        np.nan,
                    )

            elif return_values is not UNSET:
                # Use cumulative probability to get 1 year probability
                # cumulative probability = 1 - (1 - 1/X)**M
                # For example see https://journals.ametsoc.org/view/journals/atot/37/11/JTECH-D-20-0070.1.xml
                cdf_val = fitted_distr.cdf(return_values) ** (1 / block_size)
                if extremes_type == "max":
                    return_prob = 1.0 - cdf_val
                else:  # min
                    return_prob = cdf_val
                return_periods = 1.0 / return_prob

                if get_p_value:
                    return (
                        return_periods,
                        p_value,
                    )
                else:
                    return (
                        return_periods,
                        np.nan,
                    )

            else:
                raise ValueError("one of return_periods or return_values must be set")

        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            if return_periods is not UNSET:
                return (
                    np.full_like(return_periods, np.nan, dtype=float),
                    np.nan,
                )
            else:
                return (
                    np.full_like(return_values, np.nan, dtype=float),
                    np.nan,
                )

    def _calculate_one_in_x_vectorized(self, data_array: xr.DataArray) -> xr.Dataset:
        """
        Vectorized calculation of 1-in-X values with proper memory-safe batching.

        This method processes simulations in sequential batches to manage memory,
        while still using vectorized operations within each batch.
        """
        # Configure block maxima extraction
        kwargs = {
            "extremes_type": self.extremes_type,
            "block_size": self.block_size,
            "check_ess": self.check_ess,
        }

        if self.event_duration == (1, "day"):
            kwargs["groupby"] = self.event_duration
        elif self.event_duration[1] == "hour":
            kwargs["duration"] = self.event_duration
        kwargs["grouped_duration"] = self.grouped_duration

        self._reset_bootstrap_streams()

        # Calculate adaptive batch size based on available memory
        batch_size = self._calculate_adaptive_batch_size(data_array)

        n_sims = len(data_array.sim)
        sim_indices = np.arange(n_sims)

        # Split simulation indices into batches
        n_batches = int(np.ceil(n_sims / batch_size))
        sim_batches = np.array_split(sim_indices, n_batches)

        logger.info(
            "Processing %d simulations in %d sequential batches (batch size: %d)...",
            n_sims,
            n_batches,
            batch_size,
        )

        # Process each batch sequentially and collect results
        batch_results = []

        # Use tqdm progress bar when logger is too quiet to show INFO messages
        use_tqdm = logger.getEffectiveLevel() > logging.INFO
        batch_iter = (
            tqdm(enumerate(sim_batches), total=n_batches, desc="Processing batches")
            if use_tqdm
            else enumerate(sim_batches)
        )

        for batch_idx, batch_indices in batch_iter:
            logger.info(
                "Batch %d/%d: simulations %d-%d",
                batch_idx + 1,
                n_batches,
                batch_indices[0] + 1,
                batch_indices[-1] + 1,
            )

            # Select simulations for this batch
            batch_sims = data_array.sim.values[batch_indices]
            batch_data = data_array.sel(sim=batch_sims)

            # Process this batch (includes its own progress bar for dask operations)
            batch_result = self._process_simulation_batch(
                batch_data, kwargs, batch_idx + 1, n_batches
            )
            batch_results.append(batch_result)

            # Explicit garbage collection after each batch
            gc.collect()

        # Combine all batch results along the simulation dimension
        logger.info(
            "All batches complete. Combining %d batch results...", len(batch_results)
        )
        combined_ds = xr.concat(batch_results, dim="sim")
        logger.info("Final result shape: %s", dict(combined_ds.sizes))

        return combined_ds

    def _calculate_adaptive_batch_size(self, data_array: xr.DataArray) -> int:
        """
        Calculate adaptive batch size based on available memory and data size.

        Parameters
        ----------
        data_array : xr.DataArray
            Input data array to estimate memory requirements.

        Returns
        -------
        int
            Recommended batch size for simulation processing.
        """
        try:
            import psutil

            available_memory_gb = psutil.virtual_memory().available / BYTES_TO_GB_FACTOR

            # Get actual dimensions for memory estimation
            n_sims = len(data_array.sim)

            # Calculate actual size per simulation based on array shape
            # This accounts for clipped data (e.g., 1590 points instead of full grid)
            sim_dim_idx = data_array.dims.index("sim")
            shape_without_sim = list(data_array.shape)
            shape_without_sim.pop(sim_dim_idx)
            elements_per_sim = np.prod(shape_without_sim)

            # Determine actual dtype size (don't assume float32)
            dtype_size = data_array.dtype.itemsize

            # Check if data is dask-backed for more accurate estimation
            is_dask = hasattr(data_array.data, "chunks")

            # Memory per sim calculation:
            # 1. Input data: elements_per_sim * dtype_size
            # 2. Block maxima: ~1/365th of input (yearly blocks from daily data)
            # 3. Distribution fitting: small overhead for fitted parameters
            # 4. Intermediate arrays: 1-2x input size during computation

            input_size_per_sim_mb = (elements_per_sim * dtype_size) / BYTES_TO_MB_FACTOR

            # Block maxima is much smaller (time reduced from days to years)
            # Estimate time reduction factor
            time_size = data_array.sizes.get(
                "time", data_array.sizes.get("time_delta", 365)
            )
            block_reduction_factor = min(365, time_size) / max(1, time_size / 365)
            block_maxima_size_mb = input_size_per_sim_mb / block_reduction_factor

            # For dask arrays, input gets pulled in chunks during compute
            # GEV fitting is compute-heavy and needs substantial working memory
            # For non-dask, need input + block maxima + intermediates
            if is_dask:
                # Dask: input chunks + block maxima + GEV fitting working memory
                # GEV fitting can require significant working memory (3-5x block maxima)
                # Conservative estimate: ~2.5x input for compute-intensive fitting
                estimated_memory_per_sim_mb = (
                    input_size_per_sim_mb * 0.5 + block_maxima_size_mb * 3.0
                )  # Partial input + substantial fitting overhead
            else:
                # Non-dask: need input data + block maxima + intermediates
                estimated_memory_per_sim_mb = (
                    input_size_per_sim_mb + block_maxima_size_mb * 2.0
                )

            # Target using 50% of available memory for GEV fitting workloads
            # GEV is compute-intensive; leave headroom for OS and other processes
            target_memory_mb = available_memory_gb * 1000 * 0.5

            # Calculate batch size
            if estimated_memory_per_sim_mb > 0:
                estimated_batch_size = max(
                    1, int(target_memory_mb / estimated_memory_per_sim_mb)
                )
            else:
                estimated_batch_size = 1

            # Clamp to reasonable bounds
            # Increased cap from 20 to allow better memory utilization
            batch_size = max(
                1,  # At least 1 simulation
                min(
                    estimated_batch_size,
                    50,  # Cap at 50 simulations per batch (increased from 20)
                    n_sims,  # Don't exceed total simulations
                ),
            )

            logger.info(
                "Memory analysis: %.1fGB available, ~%d elements/sim, "
                "input=%.0fMB, block_maxima=%.0fMB, estimated_total=%.0fMB/sim, "
                "dask=%s, batch size: %d",
                available_memory_gb,
                elements_per_sim,
                input_size_per_sim_mb,
                block_maxima_size_mb,
                estimated_memory_per_sim_mb,
                is_dask,
                batch_size,
            )

            return batch_size

        except ImportError:
            # Fallback if psutil not available - use very conservative batch size
            logger.warning("psutil not available, using conservative batch size of 2")
            return min(2, len(data_array.sim))

    def _process_simulation_batch(
        self,
        batch_data: xr.DataArray,
        block_maxima_kwargs: dict,
        batch_num: int = 1,
        total_batches: int = 1,
    ) -> xr.Dataset:
        """
        Process a single batch of simulations for 1-in-X analysis.

        Parameters
        ----------
        batch_data : xr.DataArray
            Data array containing a subset of simulations.
        block_maxima_kwargs : dict
            Keyword arguments for block maxima extraction.
        batch_num : int
            Current batch number (for progress display).
        total_batches : int
            Total number of batches (for progress display).

        Returns
        -------
        xr.Dataset
            Dataset with return values and p-values for this batch.
        """
        import time as time_module

        batch_start = time_module.time()

        # Check if we need spatial batching (for clipped data with many points)
        # Must do this BEFORE computing block maxima to avoid OOM
        spatial_dim = None
        spatial_size_check = 0
        if "closest_cell" in batch_data.dims:
            spatial_dim = "closest_cell"
            spatial_size_check = batch_data.sizes["closest_cell"]
        elif "points" in batch_data.dims:
            spatial_dim = "points"
            spatial_size_check = batch_data.sizes["points"]

        # If we have many spatial points, process them in chunks BEFORE block maxima
        SPATIAL_BATCH_SIZE = 100  # Process 100 points at a time (reduced for safety)

        if spatial_dim and spatial_size_check > SPATIAL_BATCH_SIZE:
            # Process spatial chunks sequentially - this avoids loading all data at once
            return_data, conf_int_lower_limit, conf_int_upper_limit, p_values = (
                self._fit_with_early_spatial_batching(
                    batch_data, block_maxima_kwargs, spatial_dim, SPATIAL_BATCH_SIZE
                )
            )
        else:
            # Small enough to process all at once
            # Step 1: Extract block maxima (keep as dask if possible)
            logger.info("Extracting block maxima...")
            step_start = time_module.time()
            block_maxima = _get_block_maxima_optimized(
                batch_data, **block_maxima_kwargs
            )
            block_maxima = block_maxima.squeeze()
            logger.debug(
                "Block maxima extraction took %.1fs", time_module.time() - step_start
            )

            # Show block maxima shape (estimate without computing)
            n_years = block_maxima.sizes.get(
                "time", block_maxima.sizes.get("time_delta", 0)
            )
            spatial_size = np.prod(
                [
                    s
                    for d, s in block_maxima.sizes.items()
                    if d not in ["time", "time_delta", "sim"]
                ]
            )
            logger.info(
                "Block maxima shape: %s (%d years × %d gridcells)",
                dict(block_maxima.sizes),
                n_years,
                spatial_size,
            )

            # Determine the time dimension to reduce over
            time_dim = "time" if "time" in block_maxima.dims else "time_delta"

            # Step 2: Fit distributions
            n_fits = int(
                np.prod([s for d, s in block_maxima.sizes.items() if d != time_dim])
            )
            logger.info(
                "Fitting %s distributions to %d locations...",
                self.distribution.upper(),
                n_fits,
            )

            return_data, conf_int_lower_limit, conf_int_upper_limit, p_values = (
                self._fit_distributions_vectorized(block_maxima, time_dim)
            )

        # If goodness-of-fit test is not requested, set p_values to None
        if not self.goodness_of_fit_test:
            p_values = None

        # Assign return periods as coordinates
        if self.return_periods is not UNSET:
            return_data = return_data.assign_coords(one_in_x=self.return_periods)
            conf_int_lower_limit = conf_int_lower_limit.assign_coords(
                one_in_x=self.return_periods
            )
            conf_int_upper_limit = conf_int_upper_limit.assign_coords(
                one_in_x=self.return_periods
            )
        elif self.return_values is not UNSET:
            return_data = return_data.assign_coords(one_in_x=self.return_values)
            conf_int_lower_limit = conf_int_lower_limit.assign_coords(
                one_in_x=self.return_values
            )
            conf_int_upper_limit = conf_int_upper_limit.assign_coords(
                one_in_x=self.return_values
            )

        # Step 4: Create result dataset
        logger.info("Creating result dataset...")
        step_start = time_module.time()
        result_ds = self._create_one_in_x_result_dataset(
            return_data,
            conf_int_lower_limit,
            conf_int_upper_limit,
            p_values,
            batch_data,
        )
        logger.debug(
            "Result dataset creation took %.1fs", time_module.time() - step_start
        )

        # Batch summary
        batch_elapsed = time_module.time() - batch_start
        logger.info(
            "Batch %d/%d complete (%.1fs total)",
            batch_num,
            total_batches,
            batch_elapsed,
        )

        return result_ds

    def _fit_and_conf_int_1d(
        self,
        block_maxima_1d: np.ndarray,
        return_periods: np.ndarray = UNSET,
        return_values: np.ndarray = UNSET,
        block_size: int = 1,
        bootstrap_runs: int = 100,
        conf_int_lower_bound: float = 2.5,
        conf_int_upper_bound: float = 97.5,
        distr: str = "gev",
        extremes_type: str = "max",
        get_p_value: bool = False,
        compute_conf_int: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Fit one block maxima series and, optionally, bootstrap its confidence interval.

        Parameters
        ----------
        block_maxima_1d : np.ndarray
            1D array of block maxima values (e.g., annual maxima).
        return_periods : np.ndarray
            Array of return periods in years (e.g., [10, 25, 50, 100]).
        return_values : np.ndarray
            Array of return values in data units.
        block_size : int
            block size, in years, of the provided block maximum series
        bootstrap_runs : int
            Number of bootstrap samples
        conf_int_lower_bound : float
            Confidence interval lower bound
        conf_int_upper_bound : float
            Confidence interval upper bound
        distr : str, optional
            Distribution type for fitting. Options: "gev", "gumbel", "weibull",
            "pearson3", "genpareto", "gamma". Default: "gev".
        extremes_type : str, optional
            Type of extremes: "max" for maxima, "min" for minima. Default: "max".
        get_p_value : bool, optional
            Whether to calculate and return p-value from KS test. Default: False.
        compute_conf_int: bool, optional
            True to generate confidence intervals
        rng : np.random.Generator, optional
            Random generator for bootstrap resampling. Default: a fresh unseeded one.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray, float]
            Tuple containing:
            - return_values or return_periods: Array of return values or periods for each return period
            - conf_int_lower_limit: Lower limit of confidence interval
            - conf_int_upper_limit: Upper limit of confidence interval
            - p_value: P-value from Kolmogorov-Smirnov test (np.nan if not calculated)
        """
        return_data, p_value = self._fit_return_variable_1d(
            block_maxima_1d,
            return_periods=return_periods,
            return_values=return_values,
            distr=distr,
            block_size=block_size,
            extremes_type=extremes_type,
            get_p_value=get_p_value,
        )
        if not compute_conf_int or np.all(np.isnan(return_data)):
            nan_like = np.full_like(return_data, np.nan, dtype=float)
            return return_data, nan_like, nan_like, p_value

        ci_lower, ci_upper = self._conf_int(
            block_maxima_1d,
            return_periods=return_periods,
            return_values=return_values,
            distr=distr,
            bootstrap_runs=bootstrap_runs,
            conf_int_lower_bound=conf_int_lower_bound,
            conf_int_upper_bound=conf_int_upper_bound,
            block_size=block_size,
            extremes_type=extremes_type,
            rng=rng,
        )

        return return_data, ci_lower, ci_upper, p_value

    def _fit_distributions_vectorized(
        self, block_maxima: xr.DataArray, time_dim: str
    ) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
        """
        Fit distributions using vectorized apply_ufunc.

        Parameters
        ----------
        block_maxima : xr.DataArray
            Block maxima data with time dimension
        time_dim : str
            Name of the time dimension

        Returns
        -------
        tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]
            Return values, confidence intervals, and p-values arrays
        """
        # Compute block maxima to numpy first (small after yearly aggregation)
        if hasattr(block_maxima.data, "compute"):
            block_maxima = block_maxima.compute()

        return self._apply_fit(block_maxima, time_dim)

    def _apply_fit(
        self, block_maxima: xr.DataArray, time_dim: str
    ) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
        """
        Fit the configured distribution to every series in in-memory block maxima.

        Parameters
        ----------
        block_maxima : xr.DataArray
            Computed (non-dask) block maxima with a time dimension.
        time_dim : str
            Name of the time dimension to fit along.

        Returns
        -------
        tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]
            Return data, confidence interval lower and upper limits, and p-values.
        """
        return xr.apply_ufunc(
            self._fit_block_maxima_array,
            block_maxima,
            input_core_dims=[[time_dim]],
            output_core_dims=[["one_in_x"], ["one_in_x"], ["one_in_x"], []],
        )

    def _fit_block_maxima_array(
        self, block_maxima: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit every series of an N-D block maxima array, in parallel when worthwhile.

        Parameters
        ----------
        block_maxima : np.ndarray
            Block maxima with time as the last axis.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            Return data and confidence interval limits shaped
            (..., n_one_in_x), and p-values shaped (...).
        """
        leading_shape = block_maxima.shape[:-1]
        series = block_maxima.reshape(-1, block_maxima.shape[-1])
        n_series = series.shape[0]
        first_index = self._next_series_index
        self._next_series_index += n_series

        n_workers = self._resolve_n_workers(n_series)
        if n_workers == 1:
            results = self._fit_series(series, first_index)
        else:
            logger.info(
                "Fitting %d series on %d worker processes...", n_series, n_workers
            )
            groups = np.array_split(np.arange(n_series), min(n_series, n_workers * 4))
            parts = Parallel(n_jobs=n_workers)(
                delayed(self._fit_series)(series[idx], first_index + idx[0])
                for idx in groups
            )
            results = tuple(np.concatenate(arrays) for arrays in zip(*parts))

        return tuple(r.reshape(leading_shape + r.shape[1:]) for r in results)

    def _fit_series(
        self, series: np.ndarray, first_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit each row of a 2-D (series, time) block maxima array.

        Parameters
        ----------
        series : np.ndarray
            Block maxima with one series per row.
        first_index : int
            Position of the first row among all series fitted since the bootstrap
            streams were last reset; keys each row's random stream.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            Return data and confidence interval limits shaped
            (n_series, n_one_in_x), and p-values shaped (n_series,).
        """
        compute_conf_int = self.conf_int_lower_bound is not UNSET
        n_outputs = len(
            self.return_periods
            if self.return_periods is not UNSET
            else self.return_values
        )
        return_data = np.full((len(series), n_outputs), np.nan)
        lower = np.full_like(return_data, np.nan)
        upper = np.full_like(return_data, np.nan)
        p_values = np.full(len(series), np.nan)

        for i, block_maxima_1d in enumerate(series):
            rng = None
            if compute_conf_int:
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        self._bootstrap_entropy, spawn_key=(first_index + i,)
                    )
                )
            return_data[i], lower[i], upper[i], p_values[i] = self._fit_and_conf_int_1d(
                block_maxima_1d,
                return_periods=self.return_periods,
                return_values=self.return_values,
                block_size=self.block_size,
                bootstrap_runs=self.bootstrap_runs,
                conf_int_lower_bound=self.conf_int_lower_bound,
                conf_int_upper_bound=self.conf_int_upper_bound,
                distr=self.distribution,
                extremes_type=self.extremes_type,
                get_p_value=self.goodness_of_fit_test,
                compute_conf_int=compute_conf_int,
                rng=rng,
            )

        return return_data, lower, upper, p_values

    def _resolve_n_workers(self, n_series: int) -> int:
        """
        Choose how many worker processes to fit n_series with.

        Parameters
        ----------
        n_series : int
            Number of block maxima series to fit.

        Returns
        -------
        int
            Number of workers; 1 means fit serially in this process.
        """
        if self.n_workers != "auto":
            return max(1, min(self.n_workers, n_series))

        fits_per_series = 1
        if self.conf_int_lower_bound is not UNSET:
            fits_per_series += self.bootstrap_runs
        if n_series * fits_per_series < ONE_IN_X_PARALLEL_MIN_FITS:
            return 1
        return max(1, min(cpu_count(), n_series))

    def _fit_with_early_spatial_batching(
        self,
        batch_data: xr.DataArray,
        block_maxima_kwargs: dict,
        spatial_dim: str,
        batch_size: int,
    ) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
        """
        Fit distributions with EARLY spatial batching - before computing block maxima.

        This is critical for memory safety: we select a spatial chunk FIRST,
        then compute block maxima for just that chunk, then fit distributions.
        This avoids loading the entire raw dataset into memory.

        Parameters
        ----------
        batch_data : xr.DataArray
            Raw data (before block maxima) with spatial dimension
        block_maxima_kwargs : dict
            Keyword arguments for block maxima extraction
        spatial_dim : str
            Name of the spatial dimension to batch over
        batch_size : int
            Number of spatial points to process at once

        Returns
        -------
        tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]
            Return values, confidence intervals, and p-values arrays
        """
        n_spatial = batch_data.sizes[spatial_dim]
        n_batches = int(np.ceil(n_spatial / batch_size))

        logger.info(
            "Processing %d spatial points in %d chunks of %d (early spatial batching)...",
            n_spatial,
            n_batches,
            batch_size,
        )

        return_data_list = []
        conf_int_lower_limit_list = []
        conf_int_upper_limit_list = []
        p_values_list = []

        step_start = time_module.time()

        # Use tqdm progress bar when logger is too quiet to show INFO messages
        use_tqdm = logger.getEffectiveLevel() > logging.INFO
        spatial_iter = (
            tqdm(range(n_batches), desc="Spatial chunks")
            if use_tqdm
            else range(n_batches)
        )

        for i in spatial_iter:
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, n_spatial)

            # Step 1: Select spatial chunk BEFORE any computation
            chunk_data = batch_data.isel({spatial_dim: slice(start_idx, end_idx)})

            # Step 2: Compute block maxima for just this chunk (much smaller!)
            chunk_block_maxima = _get_block_maxima_optimized(
                chunk_data, **block_maxima_kwargs
            )
            chunk_block_maxima = chunk_block_maxima.squeeze()

            # Compute to memory (now it's small: e.g., 10 sims × 2 WL × 30 years × 100 points)
            if hasattr(chunk_block_maxima.data, "compute"):
                chunk_block_maxima = chunk_block_maxima.compute()

            # Determine time dimension
            time_dim = "time" if "time" in chunk_block_maxima.dims else "time_delta"

            # Step 3: Fit distributions for this spatial chunk
            (
                chunk_return_data,
                chunk_conf_int_lower_limit,
                chunk_conf_int_upper_limit,
                chunk_p_values,
            ) = self._apply_fit(chunk_block_maxima, time_dim)

            return_data_list.append(chunk_return_data)
            conf_int_lower_limit_list.append(chunk_conf_int_lower_limit)
            conf_int_upper_limit_list.append(chunk_conf_int_upper_limit)
            p_values_list.append(chunk_p_values)

            # Clean up chunk data
            del chunk_data, chunk_block_maxima
            gc.collect()

            # Progress update every 2 chunks or at the end
            if (i + 1) % 2 == 0 or i == n_batches - 1:
                elapsed = time_module.time() - step_start
                rate = (end_idx) / elapsed if elapsed > 0 else 0
                remaining = (n_spatial - end_idx) / rate if rate > 0 else 0
                logger.debug(
                    "Chunk %d/%d: %d/%d points (%.1fs elapsed, ~%.0fs remaining)",
                    i + 1,
                    n_batches,
                    end_idx,
                    n_spatial,
                    elapsed,
                    remaining,
                )

        # Concatenate results along spatial dimension
        logger.info("Concatenating %d chunk results...", n_batches)
        return_data = xr.concat(return_data_list, dim=spatial_dim)
        conf_int_lower_limit = xr.concat(conf_int_lower_limit_list, dim=spatial_dim)
        conf_int_upper_limit = xr.concat(conf_int_upper_limit_list, dim=spatial_dim)
        p_values = xr.concat(p_values_list, dim=spatial_dim)

        # Clean up
        del (
            return_data_list,
            conf_int_lower_limit_list,
            conf_int_upper_limit_list,
            p_values_list,
        )
        gc.collect()

        total_time = time_module.time() - step_start
        logger.info("Spatial processing complete (%.1fs total)", total_time)

        return return_data, conf_int_lower_limit, conf_int_upper_limit, p_values

    def _preprocess_variable_for_one_in_x(
        self, data: xr.DataArray, var_name: str
    ) -> xr.DataArray:
        """
        Apply variable-specific preprocessing for 1-in-X calculations.

        Parameters
        ----------
        data : xr.DataArray
            Input data array
        var_name : str
            Variable name for preprocessing logic

        Returns
        -------
        xr.DataArray
            Preprocessed data array
        """
        # Apply precipitation-specific preprocessing
        var_lower = var_name.lower()
        is_precipitation = "precipitation" in var_lower or var_lower == "pr"
        if is_precipitation:
            preprocessing = self.variable_preprocessing.get("precipitation", {})

            # Aggregate to daily if needed and requested
            if preprocessing.get("daily_aggregation", True) and (
                "1hr" in str(data.attrs.get("frequency", "")).lower()
                or "hourly" in str(data.attrs.get("frequency", "")).lower()
            ):
                data = data.resample(time="1D").sum()
                data.attrs["frequency"] = "day"

            # Remove trace precipitation
            if preprocessing.get("remove_trace", True):
                threshold = preprocessing.get("trace_threshold", 1e-10)
                data = data.where(data > threshold, drop=True)

        return data

    def _create_one_in_x_result_dataset(
        self,
        ret_vals: xr.DataArray,
        conf_int_lower_limit: xr.DataArray,
        conf_int_upper_limit: xr.DataArray,
        p_vals: xr.DataArray | None,
        data_array: xr.DataArray,
    ) -> xr.Dataset:
        """
        Create the final result dataset for 1-in-X calculations.

        Parameters
        ----------
        ret_vals : xr.DataArray
            Return values or periods DataArray
        conf_int_lower_limit : xr.DataArray
            Lower bound of return variable confidence interval
        conf_int_upper_limit: xr.DataArray
            Upper bound of return variable confidence interval
        p_vals : xr.DataArray | None
            P-values DataArray
        data_array : xr.DataArray
            Input data array for attributes

        Returns
        -------
        xr.Dataset
            Final result dataset with return_value and p_values
        """
        if self.return_periods is not UNSET:
            result = xr.Dataset(
                {
                    "return_values": ret_vals,
                    "conf_int_lower_limit": conf_int_lower_limit,
                    "conf_int_upper_limit": conf_int_upper_limit,
                }
            )
        elif self.return_values is not UNSET:
            result = xr.Dataset(
                {
                    "return_periods": ret_vals,
                    "conf_int_period_lower_limit": conf_int_lower_limit,
                    "conf_int_period_upper_limit": conf_int_upper_limit,
                    # Will return np.inf if demoninator is zero (often indicates
                    # a bad distribution fit)
                    "return_probabilities": 1.0 / ret_vals,
                    "conf_int_prob_lower_limit": 1.0 / conf_int_upper_limit,
                    "conf_int_prob_upper_limit": 1.0 / conf_int_lower_limit,
                }
            )

        if p_vals is not None:
            result["p_values"] = p_vals

        # Add attributes
        result.attrs.update(
            {
                "groupby": f"{self.event_duration[0]} {self.event_duration[1]}",
                "fitted_distr": self.distribution,
                "sample_size": len(data_array.time),
            }
        )

        if "one_in_x" in result.coords:
            if self.return_periods is not UNSET:
                result.coords["one_in_x"].attrs.update(
                    {
                        "long_name": "return period",
                        "description": (
                            "1-in-X return period in years for the fitted "
                            f"{self.distribution} extreme-value distribution"
                        ),
                        "units": "year",
                    }
                )
            elif self.return_values is not UNSET:
                result.coords["one_in_x"].attrs.update(
                    {
                        "long_name": "return value",
                        "description": (
                            "Threshold whose 1-in-X return period is estimated "
                            f"from the fitted {self.distribution} extreme-value "
                            "distribution"
                        ),
                    }
                )

        if self.conf_int_upper_bound is UNSET:
            # Do not return confidence limit variables
            conf_list = [
                "conf_int_period_lower_limit",
                "conf_int_prob_lower_limit",
                "conf_int_lower_limit",
                "conf_int_period_upper_limit",
                "conf_int_prob_upper_limit",
                "conf_int_upper_limit",
            ]
            result = result.drop_vars(conf_list, errors="ignore")
        else:
            # Add confidence level to attributes
            for dataarray in [
                "conf_int_period_lower_limit",
                "conf_int_prob_lower_limit",
                "conf_int_lower_limit",
            ]:
                if dataarray in result:
                    result[dataarray].attrs[
                        "confidence_interval_lower_bound"
                    ] = f"{self.conf_int_lower_bound}th percentile"
            for dataarray in [
                "conf_int_period_upper_limit",
                "conf_int_prob_upper_limit",
                "conf_int_upper_limit",
            ]:
                if dataarray in result:
                    result[dataarray].attrs[
                        "confidence_interval_upper_bound"
                    ] = f"{self.conf_int_upper_bound}th percentile"

        return result
