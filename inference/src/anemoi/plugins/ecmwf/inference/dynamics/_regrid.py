# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from typing import Any

import numpy as np


def _as_grid_spec(grid: Any) -> dict[str, Any]:
    """Wrap a grid (e.g. ``"O96"`` or ``[0.25, 0.25]``) as an earthkit grid spec."""
    if isinstance(grid, dict):
        return grid
    if isinstance(grid, tuple):
        # The precomputed inventory only matches lists.
        grid = list(grid)
    return {"grid": grid}


def regrid_array(values: np.ndarray, in_grid: Any, out_grid: Any, method: str = "linear") -> np.ndarray:
    """Regrid a single array between two grids with earthkit-geo.

    This replaces ``earthkit.regrid.interpolate``. It uses the ``precomputed``
    backend of ``earthkit.geo.grids.array.regrid``, which reads the same
    inventory of precomputed MIR matrices as ``earthkit-regrid`` did, so the
    results are identical, and so is the set of supported grid pairs. The
    ``mir`` backend is not used as its results can differ from the matrices
    at the poles of a regular latitude/longitude target.

    Parameters
    ----------
    values : np.ndarray
        The values on ``in_grid``, flat or shaped like the grid.
    in_grid : Any
        The input grid, e.g. ``"N320"`` or ``[0.25, 0.25]``.
    out_grid : Any
        The output grid, e.g. ``"O96"``.
    method : str, optional
        The interpolation method, by default ``"linear"``.

    Returns
    -------
    np.ndarray
        The regridded values: 1-D for reduced Gaussian grids, 2-D for regular
        latitude/longitude grids.
    """
    from earthkit.geo.grids.array import regrid

    # The matrices are applied to float64 values; integer images (e.g. uint8) are not accepted by every backend.
    result, _ = regrid(
        np.asarray(values, dtype=np.float64),
        in_grid=_as_grid_spec(in_grid),
        out_grid=_as_grid_spec(out_grid),
        interpolation=method,
        backend="precomputed",
    )
    return result
