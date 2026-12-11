# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Unmocked check that regridding with earthkit-geo gives the same result as earthkit-regrid did.

The reference outputs in ``data/regrid_ref_*.npz`` were captured from ``earthkit-regrid==0.5.1`` (the
implementation used before the earthkit 1.0 migration) by ``data/capture_regrid_reference.py``, on the
grids used by the call sites in ``dynamics/``:

* ``regression_perturbation.py``: ``N320`` -> ``O96`` and ``N320`` -> a regular lat/lon grid
* ``array_overlay.py``: a 0.25 degree image (721x1440) -> ``O48``

The precomputed matrices are downloaded (and cached) by earthkit-geo on first use, so these tests need
network access the first time they run.

The tolerance is rtol=atol=1e-6 for all cases. The same precomputed matrices are applied, so the
differences are expected to be at floating point noise.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from pytest_mock import MockerFixture

from anemoi.plugins.ecmwf.inference.dynamics._regrid import regrid_array
from anemoi.plugins.ecmwf.inference.dynamics.array_overlay import ArrayOverlayPlugin
from anemoi.plugins.ecmwf.inference.dynamics.regression_perturbation import RegressionPerturbationPlugin

DATA = Path(__file__).parent / "data"
CASES = ["perturbation_N320_to_O96", "perturbation_N320_to_5deg", "overlay_025deg_to_O48"]

RTOL = 1e-6
ATOL = 1e-6


def make_input(shape, dtype, seed):
    """Deterministic input. Keep identical to ``make_input`` in ``data/capture_regrid_reference.py``."""
    rng = np.random.default_rng(seed)
    values = rng.random(shape)
    if np.dtype(dtype) == np.uint8:
        return (values * 255).astype(np.uint8)
    return values.astype(dtype)


def _grid(text: str):
    text = str(text)
    return json.loads(text) if text.startswith("[") else text


class Reference:
    """A reference case: the regenerated input, and the output of earthkit-regrid."""

    def __init__(self, name: str):
        ref = np.load(DATA / f"regrid_ref_{name}.npz")
        self.in_grid = _grid(ref["in_grid"])
        self.out_grid = _grid(ref["out_grid"])
        self.output = ref["output"]
        self.values = make_input(tuple(ref["in_shape"]), str(ref["in_dtype"]), int(ref["in_seed"]))
        # guard against the generator drifting away from the one used to capture the reference
        assert float(self.values.astype(np.float64).sum()) == pytest.approx(float(ref["in_checksum"]), rel=1e-12)


@pytest.fixture(params=CASES)
def reference(request) -> Reference:
    return Reference(request.param)


def test_regrid_array_matches_earthkit_regrid(reference: Reference):
    result = regrid_array(reference.values, reference.in_grid, reference.out_grid)

    assert result.shape == reference.output.shape
    assert result.dtype == reference.output.dtype
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, reference.output, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("name", ["perturbation_N320_to_O96", "perturbation_N320_to_5deg"])
def test_regression_perturbation_regrid_matches_earthkit_regrid(mocker: MockerFixture, name: str):
    """The call site in ``RegressionPerturbationPlugin._perturbation_map`` (unmocked regridding)."""
    reference = Reference(name)
    plugin = RegressionPerturbationPlugin(
        context=mocker.MagicMock(),
        metadata=mocker.MagicMock(),
        season="JAS",
        data_path="/nonexistent/",
        data_grid=reference.in_grid,
        ylat=15.0,
        xlon=320.0,
        xlev=5,
        locrad=1000.0,
        amp=-1.0,
        param_pl=["z"],
        level_pl=[500],
        param_sfc=["msl"],
        grid=reference.out_grid,
    )
    mocker.patch.object(plugin, "_compute_regression", return_value={("msl", None): reference.values})

    result = plugin._perturbation_map[("msl", None)]

    assert result.shape == reference.output.shape
    np.testing.assert_allclose(result, reference.output, rtol=RTOL, atol=ATOL)


def test_array_overlay_regrid_matches_earthkit_regrid(mocker: MockerFixture):
    """The call site in ``ArrayOverlayPlugin._overlay_to_array`` (unmocked regridding)."""
    reference = Reference("overlay_025deg_to_O48")
    plugin = ArrayOverlayPlugin(
        context=mocker.MagicMock(),
        metadata=mocker.MagicMock(),
        overlay="unused.npy",
        fields=[{"shortName": "2t"}],
    )

    # the overlay is already 721x1440, so resizing it to that size must leave it unchanged
    result = plugin._overlay_to_array(reference.values, reference.out_grid)

    assert result.shape == reference.output.shape
    np.testing.assert_allclose(result, reference.output, rtol=RTOL, atol=ATOL)
