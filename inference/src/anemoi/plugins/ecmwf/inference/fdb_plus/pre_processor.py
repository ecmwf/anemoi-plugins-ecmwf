# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
import time
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

import earthkit.data as ekd
import numpy as np
from anemoi.inference.context import Context
from anemoi.inference.metadata import Metadata
from anemoi.inference.processor import Processor
from anemoi.inference.types import DataRequest
from anemoi.inference.types import State
from earthkit.geo.grids import Grid

from anemoi.plugins.ecmwf.transform.regrid import MIRRegrid
from anemoi.plugins.ecmwf.transform.spectral import ShToGg
from anemoi.plugins.ecmwf.transform.spectral import VordivToUV

LOG = logging.getLogger(__name__)


@contextmanager
def profile(name: str):
    start = time.time()
    yield
    end = time.time()
    LOG.info(f"{name} took {end - start:.3f} seconds")


@lru_cache(maxsize=8)
def _grid_latlons(grid: str) -> tuple[np.ndarray, np.ndarray]:
    """Flat latitudes and longitudes (degrees) of a named grid, in the point order of the grid."""
    latitudes, longitudes = Grid(grid.upper()).to_latlons()
    latitudes = np.asarray(latitudes, dtype=np.float64)
    longitudes = np.asarray(longitudes, dtype=np.float64)
    return latitudes, longitudes


class FDBPlusPreProcessor(Processor):
    """Enhanced FDB pre-processor that handles optimised vorticity/divergence to u/v conversion and regridding of other fields."""

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        *,
        target_grid: str,
        spectral_backend: str | None = None,
    ) -> None:
        super().__init__(context, metadata)
        self.target_grid = target_grid

        self.regrid_processor = MIRRegrid(grid=self.target_grid, packing="simple", accuracy=16)
        self.vordiv_to_uv_processor = VordivToUV(transform_grid=self.target_grid, backend=spectral_backend)
        self.sh_to_gg_processor = ShToGg(transform_grid=self.target_grid, backend=spectral_backend)

    def process(self, state: State) -> Any:
        fields = state["fields"]

        if len(fields) == 0:
            raise ValueError("FDBPlusPreProcessor received no fields to process")

        with profile("Partitioning fields"):
            vor_div = []
            spectral_scalar = []
            gridpoint = []

            for f in fields:
                # Spectral fields have no geography, so the GRIB key is read
                grid_type = f.get("metadata.gridType")
                if grid_type == "sh":
                    param = f.get("parameter.variable")
                    if param in ("vo", "d"):
                        vor_div.append(f)
                    else:
                        spectral_scalar.append(f)
                else:
                    gridpoint.append(f)

            # Convert lists to FieldLists for downstream processors
            vor_div_fields = ekd.create_fieldlist(vor_div)
            spectral_fields = ekd.create_fieldlist(spectral_scalar)
            remaining_fields = ekd.create_fieldlist(gridpoint)

        # Convert vorticity/divergence to u/v fields on target grid directly
        with profile("Vordiv to UV conversion"):
            u_v_fields = self.vordiv_to_uv_processor.forward(vor_div_fields)

        # Transform all other spectral (spherical-harmonics) fields to the
        # target grid directly.
        with profile("Spectral to gridpoint conversion"):
            spectral_gg_fields = self.sh_to_gg_processor.forward(spectral_fields)

        # Regrid remaining (grid-point) fields to target grid
        with profile("Regridding remaining fields"):
            regridded_remaining_fields = self.regrid_processor.forward(remaining_fields)

        # combine u/v, spectral scalar and regridded remaining fields
        combined_fields = ekd.create_fieldlist([*u_v_fields, *spectral_gg_fields, *regridded_remaining_fields])
        state["fields"] = combined_fields

        if len(regridded_remaining_fields) > 0:
            latitudes, longitudes = next(iter(regridded_remaining_fields)).geography.latlons(flatten=True)
        else:
            # Spectral-only input: the transformed fields carry no geography, so the coordinates
            # of the target grid are computed directly.
            # Copies, as the cached arrays are shared between calls.
            latitudes, longitudes = (a.copy() for a in _grid_latlons(self.target_grid))
        state["latitudes"] = latitudes
        state["longitudes"] = longitudes

        return state

    def patch_data_request(self, data_request: DataRequest) -> DataRequest:
        data_request = self.vordiv_to_uv_processor.patch_data_request(data_request)
        return data_request
