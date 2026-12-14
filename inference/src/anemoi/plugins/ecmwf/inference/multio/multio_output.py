# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from datetime import datetime
from datetime import timedelta
from functools import cached_property
from typing import Any
from typing import Literal
from typing import get_args

import multio
import numpy as np
from anemoi.inference.context import Context
from anemoi.inference.decorators import main_argument
from anemoi.inference.decorators import supports_parallel_output
from anemoi.inference.metadata import Metadata
from anemoi.inference.output import Output
from anemoi.inference.post_processors.accumulate import Accumulate
from anemoi.inference.types import ProcessorConfig
from anemoi.inference.types import State
from anemoi.utils.grib import shortname_to_paramid
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator

from .archive import ArchiveCollector
from .archive import Config

CONVERT_PARAM_TO_PARAMID = True

LOG = logging.getLogger(__name__)


ENSEMBLE_TYPES = {"cf", "pf"}
"""MARS types (control and perturbed forecast) that always denote an ensemble run."""

STREAM_MAPPING = {
    "ensemble": {
        "oper": "enfo",
        "wave": "waef",
    },
    "hindcast": {
        "enfo": "enfh",
        "waef": "enwh",
    },
}


MISSING_VALUE = -9999.99


def _missing_value_for(dtype: np.dtype) -> float:
    """Return the missing value, rounded to be exactly representable in ``dtype``.

    ecCodes flags a point as missing by exact equality with ``missingValue`` (a double),
    while the field values are cast from their own dtype to double. ``-9999.99`` is not
    exactly representable in float32, so a float32 field filled with it would hold
    ``-9999.990234375``, never match, and no bitmap would be built.

    Parameters
    ----------
    dtype : np.dtype
        Floating point dtype of the field.

    Returns
    -------
    float
        The missing value as a Python float, identical to what ``dtype`` stores.
    """
    return float(np.asarray(MISSING_VALUE, dtype=dtype))


def _fill_missing(field: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Replace NaNs in ``field`` by the missing value and build the matching multio keys.

    The fill value and ``misc-missingValue`` are the same number, exact in the dtype of
    ``field``, so that ecCodes finds the missing points and builds a bitmap.

    Parameters
    ----------
    field : np.ndarray
        Field values, possibly containing NaNs.

    Returns
    -------
    tuple[np.ndarray, dict[str, Any]]
        The field with NaNs filled and the missing value / bitmap keys to pass to multio.
        The keys are empty when the field has no NaNs.
    """
    if not np.isnan(field).any():
        return field, {}

    missing_value = _missing_value_for(field.dtype)
    return np.nan_to_num(field, nan=missing_value), {  # type: ignore
        "misc-missingValue": missing_value,
        "missingValue": missing_value,  # Yes both keys are needed, multio...
        "misc-bitmapPresent": True,
    }


def _format_step(step: timedelta) -> int:
    """Format a forecast step as whole hours for multio/metkit.

    metkit interprets a numeric ``step`` as whole hours and does not support
    sub-hourly / non-hour-aligned steps, so we reject those with a clear Python
    error instead of passing a value the mtg2 encoder cannot handle.
    """
    total_seconds = int(step.total_seconds())
    if total_seconds % 3600 != 0:
        raise ValueError(
            f"Sub-hourly / non-hour-aligned step {step} is not supported by the "
            "multio mtg2 encoder (metkit requires whole-hour steps)."
        )
    return total_seconds // 3600


def _format_timespan(period: timedelta) -> int:
    """Format an accumulation / statistical time span as whole hours.

    The span is the period a field is accumulated (e.g. ``tp``) or statistically
    processed over (e.g. the wind gust ``10fg``). Like ``step`` it must be a
    whole number of hours; sub-hourly spans are rejected.
    """
    return _format_step(period)


ORIGIN = Literal["ORIGIN"]
originkey = get_args(ORIGIN)[0]


class UserDefinedMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stream: str | ORIGIN
    """Stream name, e.g. oper, enfo, or "ORIGIN" to get from variable metadata"""
    type: str
    """Type name, e.g. fc, an"""
    klass: str = Field(alias="class")
    """Class name, e.g. od, ai, ..."""
    expver: str | int
    """Experiment version, e.g. 0001"""
    model: str | None = None
    """Model name, e.g. aifs-single, ..."""
    number: int | None = None
    """Ensemble number, e.g. 0,1,2"""
    hindcast_reference_date: datetime | None = None
    """Hindcast reference date, e.g. 20200101
        If set, this will be used as the date in the output metadata instead of the state reference date,
        and the actual initial condition date will be written in the hdate key.
    """

    numberOfForecastsInEnsemble: int | None = Field(None, serialization_alias="misc-numberOfForecastsInEnsemble")
    """Number of ensembles in the forecast, e.g. 50"""
    generatingProcessIdentifier: int | None = Field(None, serialization_alias="misc-generatingProcessIdentifier")
    """Generating process identifier"""

    @model_validator(mode="after")
    def validate_number_of_forecasts(self):
        if isinstance(self.number, int) and not isinstance(self.numberOfForecastsInEnsemble, int):
            raise ValueError("numberOfForecastsInEnsemble must be an integer if number is provided")
        return self

    @field_validator("hindcast_reference_date", mode="before")
    def validate_hindcast_reference_date(cls, v):
        if isinstance(v, str):
            try:
                v = datetime.fromisoformat(v) if "-" in v else datetime(int(v[:4]), int(v[4:6]), int(v[6:8]))
            except ValueError as e:
                raise ValueError(
                    "hindcast_reference_date must be an 8-digit datetime string in the format YYYYMMDD"
                ) from e
        elif isinstance(v, int):
            v = datetime.fromisoformat(str(v))
        if v is not None and not isinstance(v, datetime):
            raise ValueError("hindcast_reference_date must be a datetime object")
        return v

    @field_validator("expver", mode="before")
    def validate_expver(cls, v):
        """Convert and validate the experiment version (expver).

        Ensures that the experiment version is a string by
        converting integers to a zero-padded 4-digit string.
        """
        if isinstance(v, int):
            v = f"{v:04d}"
        return v


class MultioMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    param: int
    """Param ID, e.g. 130"""
    levtype: str
    """Level type, e.g. sfc,pl,soil"""
    date: int
    """Reference date, e.g. 20220101"""
    time: int
    """Reference time, e.g. 1200"""
    step: int
    """Forecast step, whole hours.

    Expressed as an integer number of hours (interpreted as hours by
    metkit/mars2grib, e.g. 0, 6, 12, 24). Sub-hourly / non-hour-aligned steps
    are not supported by the mtg2 encoder and are rejected upstream in
    :func:`_format_step`.
    """
    grid: str
    """Grid name, e.g. n320, o96"""
    levelist: int | None = None
    """Level, e.g. 0,50,100"""
    hdate: int | None = None
    """Hindcast initial condition date, e.g. 20200101, only used if hindcast_reference_date is provided in the user metadata"""
    timespan: int | Literal["fs"] | None = None
    """Time span for accumulated or statistically-processed fields.

    - ``None`` for instantaneous fields (e.g. ``2t``, ``msl``): no time span.
    - ``"fs"`` ("from start") for fields accumulated from the start of the
      forecast (when an :class:`Accumulate` post-processor is active).
    - a whole-hour span as an ``int`` (metkit numeric = hours) for accumulations
      (e.g. ``tp``) and non-instantaneous statistical fields (e.g. the wind gust
      ``10fg``). Sub-hourly spans are unsupported by mtg2 and rejected upstream.
    """

    origin: str | None = None
    """Origin name, e.g. ecmf, ukmo"""
    packing: str | None = "ccsds"
    """Packing type, e.g. ccsds"""
    repres: str | None = None
    """Representation type"""

    @model_validator(mode="after")
    def set_repres(self):
        if self.repres is None:
            grid = self.grid.upper()
            if any(grid.startswith(prefix) for prefix in ["N", "O"]):
                self.repres = "gg"
            else:
                self.repres = "ll"
        return self


def _to_mars(metadata: MultioMetadata, user_metadata: UserDefinedMetadata) -> dict[str, Any]:
    """Convert MultioMetadata and UserDefinedMetadata to a MARS request dictionary for use with the ArchiveCollector."""
    mars_dict = {
        "levtype": metadata.levtype,
        "date": metadata.date,
        "time": metadata.time // 10000,
        "step": metadata.step,
        "param": metadata.param,
        "class": user_metadata.klass,
        "type": user_metadata.type,
        "stream": user_metadata.stream,
        "expver": str(user_metadata.expver),
    }
    if metadata.levelist is not None:
        mars_dict["levelist"] = metadata.levelist // 100
    if user_metadata.number is not None:
        mars_dict["number"] = user_metadata.number

    return mars_dict


class MultioOutputPlugin(Output):
    api_version = "1.0.0"
    schema = None

    source: str = "multio"
    _server: multio.Multio | None = None

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        plan: str | dict | multio.plans.Client | multio.plans.Server,
        *,
        variables: list[str] | None = None,
        post_processors: list[ProcessorConfig] | None = None,
        output_frequency: int | None = None,
        write_initial_state: bool | None = None,
        archive_requests: Config | None = None,
        initial_state_diagnostics_grib: str | None = None,
        **user_metadata: Any,
    ) -> None:
        super().__init__(
            context,
            metadata=metadata,
            variables=variables,
            post_processors=post_processors,
            output_frequency=output_frequency,
            write_initial_state=write_initial_state,
        )
        self._plan = plan
        self._archiver = ArchiveCollector(archive_requests) if archive_requests else None
        self._initial_state_diagnostics_grib = initial_state_diagnostics_grib

        try:
            self._user_defined_metadata = UserDefinedMetadata(**user_metadata)
        except TypeError as e:
            raise TypeError(f"Invalid user_metadata: {e}") from e

        dumped_plan = (
            self._plan.dump_yaml() if isinstance(self._plan, multio.plans.plans.MultioBaseModel) else self._plan
        )
        LOG.info("Using Multio plan:\n%s", dumped_plan)

    @cached_property
    def _is_accumulated_from_start(self) -> bool:
        return any(
            isinstance(x, Accumulate) for k in self.context.post_processors for x in self.context.post_processors[k]
        )  # type: ignore[reportAttributeAccessIssue]

    @property
    def is_ensemble(self) -> bool:
        """Whether the output is an ensemble: a member ``number`` is set or the ``type`` is an ensemble type."""
        return self._user_defined_metadata.number is not None or self._user_defined_metadata.type in ENSEMBLE_TYPES

    @property
    def is_hindcast(self) -> bool:
        return self._user_defined_metadata.hindcast_reference_date is not None

    def _timespan_for(self, variable: Any) -> int | Literal["fs"] | None:
        """Compute the multio ``timespan`` metadata for a variable.

        The time span describes the period a field represents:

        - Instantaneous fields (e.g. ``2t``, ``msl``) have no time span and
          return ``None``.
        - Accumulations (e.g. ``tp``) return ``"fs"`` when accumulated from the
          start of the forecast (an :class:`Accumulate` post-processor is
          active), otherwise the length of their accumulation period.
        - Non-instantaneous statistical fields (e.g. the 10 metre wind gust
          ``10fg``, a maximum over the preceding period) return the length of
          their processing period.

        When a field is accumulated or non-instantaneous but the checkpoint
        does not record an explicit ``period``, we fall back to the model
        timestep so the encoder still receives a sensible span rather than
        crashing on a missing period.
        """
        if variable.is_accumulation:
            if self._is_accumulated_from_start:
                return "fs"
            return _format_timespan(variable.period or self.metadata.timestep)

        if not variable.is_instantanous:
            return _format_timespan(variable.period or self.metadata.timestep)

        return None

    def open(self, state: State) -> None:
        if self._server is None:
            with multio.MultioPlan(self._plan):  # type: ignore
                self._server = multio.Multio()

        LOG.debug("Multio server initialized.")
        self._server.open_connections()
        user_metadata = self._user_defined_metadata.model_dump(exclude_none=True, by_alias=True)
        user_metadata.pop("hindcast_reference_date", None)

        if user_metadata.get("stream") == originkey:
            user_metadata.pop("stream")

        LOG.info(f"Writing parametrization with user metadata: {user_metadata}")
        self._server.write_parametrization(user_metadata)

    def write_initial_state(self, state: State) -> None:
        """Write the initial step of the state.

        Parameters
        ----------
        state : State
            The state object.
        """

        state = state.copy()
        state.setdefault("step", timedelta(0))

        if self._initial_state_diagnostics_grib:
            self._copy_initial_state_diagnostics(state)

        return self.write_step(state)

    def _copy_initial_state_diagnostics(self, state: State) -> None:
        import earthkit.data as ekd

        ds = ekd.from_source("file", self._initial_state_diagnostics_grib)
        namer = self.metadata.default_namer()

        LOG.info(f"Copying step 0 diagnostic fields from {self._initial_state_diagnostics_grib} to output:")
        for field in ds:  # type: ignore
            name = namer(field, field.metadata())
            if name in state["fields"]:
                raise ValueError(f"Field {name!r} already exists in the initial state.")
            state["fields"][name] = field.to_numpy()
            LOG.info(f"+ {name}")

    def write_step(self, state: State) -> None:
        """Write a step of the state with multio."""
        if self._server is None:
            raise RuntimeError("Multio server is not open, call `.open()` first.")

        reference_date = self.reference_date or self.context.reference_date
        href_date = self._user_defined_metadata.hindcast_reference_date

        if not isinstance(reference_date, datetime):
            raise ValueError("Reference date must be a datetime object.")

        reference_date, hdate = (
            (
                datetime.fromisoformat(f"{href_date.strftime('%Y%m%d')}T{reference_date.strftime('%H%M%S')}"),
                reference_date,
            )
            if href_date is not None
            else (reference_date, None)
        )

        step = state["step"]

        shared_metadata = {
            "step": _format_step(step),
            "grid": str(self.metadata.grid).upper(),
            "date": int(reference_date.strftime("%Y%m%d")),  # type: ignore
            "time": int(reference_date.strftime("%H%M")),  # type: ignore
            "hdate": int(hdate.strftime("%Y%m%d")) if hdate is not None else None,
        }

        for param, field in state["fields"].items():
            variable = self.typed_variables[param]
            if variable.is_computed_forcing or self.skip_variable(param):
                continue

            extra_keys = {}
            if self._user_defined_metadata.stream == originkey:
                stream = variable.grib_keys.get("stream", "oper")
                if self.is_ensemble:
                    stream = STREAM_MAPPING["ensemble"].get(stream, stream)
                if self.is_hindcast:
                    stream = STREAM_MAPPING["hindcast"].get(stream, stream)
                extra_keys["stream"] = stream

            param = variable.grib_keys.get("param", param)
            if CONVERT_PARAM_TO_PARAMID:
                param = shortname_to_paramid(param)

            levtype = variable.grib_keys.get("levtype")
            assert levtype is not None, f"levtype must be defined for variable {variable.name!r}"

            timespan = self._timespan_for(variable)

            metadata = MultioMetadata(
                param=param,
                levtype=levtype,
                levelist=variable.level if variable.level else None,
                timespan=timespan,
                **shared_metadata,
            )
            # Copy the field to ensure it is contiguous
            # Removes ValueError: ndarray is not C-contiguous
            # Replace NaNs with a missing value
            field, missing_value_keys = _fill_missing(field.copy(order="C"))
            if LOG.isEnabledFor(logging.DEBUG):
                LOG.debug(
                    f"Prepared field for writing with metadata: {dict(**metadata.model_dump(exclude_none=True, by_alias=True), **extra_keys)} and missing value keys: {missing_value_keys}"
                )
            self._server.write_field(
                {
                    **metadata.model_dump(exclude_none=True, by_alias=True),
                    **extra_keys,
                    **missing_value_keys,
                },
                field,
            )
            if self._archiver:
                self._archiver.add(_to_mars(metadata, self._user_defined_metadata))

    def close(self) -> None:
        if self._server is None:
            raise RuntimeError("Multio server is not open to close, call `.open()` first.")

        LOG.debug("Closing Multio server.")
        self._server.flush()
        self._server.close_connections()
        self._server = None

        if self._archiver:
            self._archiver.write(source=self.source, use_grib_paramid=self.context.use_grib_paramid)


def add_debug(locations: dict[int, str], plan: multio.plans.Plan) -> None:
    """Add debug print actions in place to a multio plan at specified locations.

    Parameters
    ----------
    locations : dict[int, str]
        A dictionary mapping action indices to debug prefixes.
    plan : multio.plans.Plan
        The multio plan to modify.
    """
    for index, prefix in sorted(locations.items(), reverse=True):
        plan.actions.insert(index, multio.plans.Print(stream="cout", prefix=prefix, only_fields=False))


@main_argument("path")
@supports_parallel_output("path")
class MultioOutputGribPlugin(MultioOutputPlugin):
    """Multio output plugin for GRIB files.

    This plugin uses the multio library to write GRIB files.
    It is a subclass of the MultioOutputPlugin class.
    """

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        *,
        path: str,
        append: bool = False,
        per_server: bool = False,
        debug: bool = False,
        **kwargs: Any,
    ) -> None:
        """Multio Grib Output Plugin.

        Parameters
        ----------
        context : Context
            Model Runner
        metadata : Metadata
            Metadata for the output plugin
        path : str
            Path to write to
        append : bool
            Whether to append to the file or not
        per_server : bool
            Whether to write to a separate file per server or not
        debug : bool, optional
            Whether to enable debug output or not, default is False
        """
        self.source = path

        plan = multio.plans.Client(
            plans=[
                multio.plans.Plan(
                    name="output-to-file",
                    actions=[
                        multio.plans.EncodeMTG(),
                        multio.plans.Sink(
                            sinks=[
                                multio.plans.sinks.File(
                                    append=append,
                                    per_server=per_server,
                                    path=path,
                                )
                            ]
                        ),
                    ],
                )
            ]
        )
        if debug:
            add_debug(
                {0: "MULTIO PRE-ENC DEBUG: ", 2: "MULTIO PST-ENC DEBUG: "},
                plan.plans[0],
            )

        super().__init__(context, metadata=metadata, plan=plan, **kwargs)


@main_argument("fdb_config")
@supports_parallel_output("-ignore-parallel-output-suffix")  # Used to ignore the suffix kwarg
class MultioOutputFDBPlugin(MultioOutputPlugin):
    """Multio output plugin to write to FDB.

    This plugin uses the multio library to write to FDB.
    It is a subclass of the MultioOutputPlugin class.
    """

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        fdb_config: str,
        *,
        debug: bool = False,
        **kwargs: Any,
    ) -> None:
        """Multio FDB Output Plugin.

        Parameters
        ----------
        context : Context
            Model Runner
        metadata : Metadata
            Metadata for the output plugin
        fdb_config : str
            FDB Configuration file
        debug : bool, optional
            Whether to enable debug output or not, default is False
        """
        self.source = "fdb_config"

        plan = multio.plans.Client(
            plans=[
                multio.plans.Plan(
                    name="output-to-fdb",
                    actions=[
                        multio.plans.EncodeMTG(),
                        multio.plans.Sink(
                            sinks=[
                                multio.plans.sinks.FDB(
                                    config=fdb_config,
                                )
                            ]
                        ),
                    ],
                )
            ]
        )
        if debug:
            add_debug(
                {0: "MULTIO PRE-ENC DEBUG: ", 2: "MULTIO PST-ENC DEBUG: "},
                plan.plans[0],
            )

        super().__init__(context, metadata=metadata, plan=plan, **kwargs)


@main_argument("plan")
@supports_parallel_output("-ignore-parallel-output-suffix")  # Used to ignore the suffix kwarg
class MultioOutputPlanPlugin(MultioOutputPlugin):
    """Multio output plugin to write with a plan."""

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        plan: str | dict,
        *,
        sinks: list[multio.plans.sinks.SINKS] | None = None,
        **kwargs: Any,
    ) -> None:
        """Multio FDB Output Plugin.

        Note: if using the parallel output, this plan can only sensibly write to an FDB, not a file.

        Parameters
        ----------
        context : Context
            Model Runner
        metadata : Metadata
            Metadata for the output plugin
        plan : str | dict
            Multio Plan
        sinks : list[multio.plans.sinks.SINKS] | None
            List of sinks to use in the plan, will be appended to the end of the plan.
            If the plan contains sinks and sinks is not None, an exception is raised
            default is None
        """
        if sinks:
            realised_plan = (
                multio.plans.Client(**plan) if isinstance(plan, dict) else multio.plans.Client.from_yamlfile(plan)
            )
            if any(isinstance(action, multio.plans.sinks.SINKS) for p in realised_plan.plans for action in p.actions):
                raise ValueError("The plan already contains sinks, cannot add additional sinks.")

            for p in realised_plan.plans:
                p.actions.append(multio.plans.Sink(sinks=sinks))
            plan = realised_plan  # type: ignore

        super().__init__(context, metadata=metadata, plan=plan, **kwargs)


class MultioDisambiguousOutputPlugin(MultioOutputPlugin):
    """Provide a class to delegate to the correct MultioOutputPlugin subclass based on arguments."""

    def __new__(cls, *args, **kwargs):
        plugins = [
            ("plan", MultioOutputPlanPlugin),
            ("path", MultioOutputGribPlugin),
            ("fdb_config", MultioOutputFDBPlugin),
        ]

        selected_plugins = [(key, plugin) for key, plugin in plugins if key in kwargs]

        if len(selected_plugins) != 1:
            raise ValueError(
                "Must provide exactly one of 'plan', 'path', or 'fdb_config' keyword arguments to delegate to the correct MultioOutputPlugin subclass."
            )

        _, plugin = selected_plugins[0]
        return plugin(*args, **kwargs)
