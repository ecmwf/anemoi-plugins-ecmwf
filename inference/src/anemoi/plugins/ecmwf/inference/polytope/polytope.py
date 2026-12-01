# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from typing import Any

from anemoi.inference.context import Context
from anemoi.inference.decorators import main_argument
from anemoi.inference.inputs.mars import MarsInput
from anemoi.inference.inputs.mars import postproc
from anemoi.inference.metadata import Metadata
from anemoi.inference.types import DataRequest
from anemoi.inference.types import Date

LOG = logging.getLogger(__name__)


def retrieve(
    collection: str,
    requests: list[dict[str, Any]],
    grid: str | list[float] | None,
    area: list[float] | str | None,
    patch: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Retrieve data from Polytope.

    Parameters
    ----------
    collection : str
        The polytope collection to use for retrieval.
    requests : List[Dict[str, Any]]
        The list of requests to be retrieved.
    grid : Optional[Union[str, List[float]]]
        The grid for the retrieval.
    area : Optional[Union[List[float], str]]
        The area for the retrieval.
    patch : Optional[Any], optional
        Optional patch for the request, by default None.
    **kwargs : Any
        Additional keyword arguments.

    Returns
    -------
    Any
        The retrieved data.
    """
    import earthkit.data as ekd
    from earthkit.data import concat

    def _(r: DataRequest) -> str:
        mars = r.copy()
        for k, v in r.items():
            if isinstance(v, (list, tuple)):
                mars[k] = "/".join(str(x) for x in v)
            else:
                mars[k] = str(v)

        return ",".join(f"{k}={v}" for k, v in mars.items())

    pproc = postproc(grid, area)

    result = ekd.from_source("empty").to_fieldlist()
    for r in requests:
        if r.get("class") in ("rd", "ea"):
            r["class"] = "od"

        # ECMWF operational data has stream oper for 00 and 12 UTC and scda for 06 and 18 UTC

        if r.get("type") == "fc" and r.get("stream") == "oper" and r["time"] in ("0600", "1800"):
            r["stream"] = "scda"

        r.update(pproc)
        r.update(kwargs)

        if patch:
            r = patch(r)

        LOG.debug("%s", _(r))

        # Temporarily disable debug logging in this context
        logging.disable(logging.DEBUG)  # Due to polytope spamming logs
        try:
            result = concat(result, ekd.from_source("polytope", collection, r, stream=False).to_fieldlist())
        finally:
            logging.disable(logging.NOTSET)
    return result


@main_argument("collection")
class PolytopeInputPlugin(MarsInput):
    """Get input fields from Polytope."""

    trace_name = "polytope"

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        *,
        collection: str = "ecmwf-mars",
        **kwargs: Any,
    ):
        """Initialise the Polytope input plugin.

        Parameters
        ----------
        context : Context
            The context for the input plugin.
        metadata : Metadata
            The metadata associated with the input plugin.
        collection : Optional[str], optional
            The collection to use for retrieval, by default 'ecmwf-mars'.
        **kwargs : Any
            Additional keyword arguments.
        """
        super().__init__(context, metadata, **kwargs)
        self.collection = collection

    def retrieve(self, variables: list[str], dates: list[Date]) -> Any:
        """Retrieve data for the given variables and dates.

        Parameters
        ----------
        variables : List[str]
            The list of variables to retrieve.
        dates : List[Any]
            The list of dates for which to retrieve the data.

        Returns
        -------
        Any
            The retrieved data.
        """
        requests = self.metadata.mars_requests(
            variables=variables,
            dates=dates,
            use_grib_paramid=self.context.use_grib_paramid,
            patch_request=self.patch_data_request,
        )

        if not requests:
            raise ValueError(f"No requests for {variables} ({dates})")

        kwargs = self.kwargs.copy()
        kwargs.setdefault("expver", "0001")

        kwargs.setdefault("grid", self.metadata.grid)
        kwargs.setdefault("area", self.metadata.area)
        kwargs.setdefault("stream", "oper")
        kwargs.setdefault("class", "od")
        kwargs.setdefault("step", 0)

        return retrieve(
            self.collection,
            requests,
            patch=self.patch,
            **kwargs,
        )
