# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "earthkit-regrid==0.5.1",
#     "numpy==2.2.6",
#     "scipy==1.15.3",
# ]
# ///
"""Capture reference regridding output from the pre-1.0 ``earthkit-regrid`` implementation.

Run in isolation (NOT in the repository environment), with network access to
download the precomputed MIR matrices from the earthkit-regrid inventory::

    uv run capture_regrid_reference.py

The script writes one ``.npz`` file per case into this directory. They are the
reference for ``test_regrid_equivalence.py``, which checks that the
``earthkit-geo`` code path used by the dynamics plugins gives the same result.

Each case mirrors a call site in ``inference/src/anemoi/plugins/ecmwf/inference/dynamics``:

* ``array_overlay.py``: ``ekr.interpolate(overlay, {"grid": (0.25, 0.25)}, {"grid": grid})`` with a
  ``(721, 1440)`` image array (``uint8``, as produced by Pillow) regridded to the checkpoint grid.
* ``regression_perturbation.py``: ``ekr.interpolate(arr, {"grid": data_grid}, {"grid": target_grid})``
  with a 1-D ``float64`` array on the ``data_grid`` (``N320``).

The inputs are deterministic pseudo-random values (``numpy.random.default_rng(seed)``). To keep the
fixtures small, only the seed, shape and dtype are stored together with a checksum of the input;
the test regenerates the identical input with ``make_input`` below (keep both copies in sync).
The reference outputs are stored in full (``float64``).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent

# name: (in_grid, in_shape, in_dtype, out_grid, seed)
CASES = {
    # regression_perturbation: data_grid N320 -> checkpoint grid O96 (reduced Gaussian, octahedral)
    "perturbation_N320_to_O96": ("N320", (542080,), "float64", "O96", 20260101),
    # regression_perturbation: data_grid N320 -> regular lat/lon (structured output, 2-D result)
    "perturbation_N320_to_5deg": ("N320", (542080,), "float64", [5, 5], 20260102),
    # array_overlay: 0.25 degree image (721x1440, uint8) -> O48
    "overlay_025deg_to_O48": ([0.25, 0.25], (721, 1440), "uint8", "O48", 20260103),
}


def make_input(shape, dtype, seed):
    """Deterministic input. Keep identical to ``make_input`` in ``test_regrid_equivalence.py``."""
    rng = np.random.default_rng(seed)
    values = rng.random(shape)
    if np.dtype(dtype) == np.uint8:
        return (values * 255).astype(np.uint8)
    return values.astype(dtype)


def main() -> int:
    import earthkit.regrid as ekr

    for name, (in_grid, shape, dtype, out_grid, seed) in CASES.items():
        values = make_input(shape, dtype, seed)
        # Same call as the plugins: grids are wrapped as {"grid": ...}, default method ("linear").
        result = ekr.interpolate(values, {"grid": in_grid}, {"grid": out_grid})
        result = np.asarray(result)
        path = HERE / f"regrid_ref_{name}.npz"
        np.savez_compressed(
            path,
            output=result,
            in_shape=np.array(shape),
            in_dtype=np.array(dtype),
            in_seed=np.array(seed),
            in_checksum=np.array(float(values.astype(np.float64).sum())),
            in_grid=np.array(str(in_grid)),
            out_grid=np.array(str(out_grid)),
            earthkit_regrid_version=np.array(ekr.__version__),
        )
        print(f"{name}: in {shape} {dtype} -> out {result.shape} {result.dtype}, {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
