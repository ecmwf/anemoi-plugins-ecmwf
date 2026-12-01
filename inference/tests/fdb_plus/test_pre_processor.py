# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests for ``FDBPlusPreProcessor.process`` with mixed spectral and gridpoint input.

The input fields are small synthetic GRIB messages built from eccodes samples:

* spectral fields at T31 (``sh_pl_grib2``)
* gridpoint fields on N32 (``reduced_gg_pl_32_grib2``, 6114 points)

The target grid is O32 (5248 points). The spectral transform (MIR backend) and the regridding (MIR) are
not mocked.

Contract checked here, for ``process``:

* spectral ``vo``/``d`` are converted to ``u``/``v`` (one ``u`` then one ``v`` per vo/d pair);
* every other spectral field is transformed to the target grid;
* every non-spectral field is regridded to the target grid;
* the output is ordered ``[u/v..., other spectral..., gridpoint...]``, each group keeping the input order;
* ``state["latitudes"]`` and ``state["longitudes"]`` are flat arrays of the target grid, also without
  gridpoint input;
* input without any field raises ``ValueError``.
"""

import earthkit.data as ekd
import eccodes
import numpy as np
import pytest
from anemoi.inference.types import State

pytest.importorskip("mir", reason="MIR not available")

from anemoi.plugins.ecmwf.inference.fdb_plus.pre_processor import FDBPlusPreProcessor  # noqa: E402
from anemoi.plugins.ecmwf.transform.spectral.backends import make_backend  # noqa: E402
from anemoi.plugins.ecmwf.transform.spectral.utils import grid_to_pl  # noqa: E402
from anemoi.plugins.ecmwf.transform.spectral.utils import nspec_from_trunc  # noqa: E402

TARGET_GRID = "O32"
TRUNC = 31  # truncation matching O32
N_O32 = int(grid_to_pl(TARGET_GRID).sum())  # 5248
N_N32 = 6114  # points of the reduced_gg_pl_32 sample

# ---- helpers to build synthetic fields ----


def _from_message(handle) -> ekd.Field:
    try:
        message = eccodes.codes_get_message(handle)
    finally:
        eccodes.codes_release(handle)
    return ekd.from_source("memory", message).to_fieldlist()[0]


def make_spectral(short_name: str, values: np.ndarray, *, level: int = 500, trunc: int = TRUNC) -> ekd.Field:
    """A spectral field (``gridType=sh``) on an isobaric level."""
    assert values.size == nspec_from_trunc(trunc)
    handle = eccodes.codes_grib_new_from_samples("sh_pl_grib2")
    for key in ("pentagonalResolutionParameterJ", "pentagonalResolutionParameterK", "pentagonalResolutionParameterM"):
        eccodes.codes_set(handle, key, trunc)
    eccodes.codes_set(handle, "packingType", "spectral_complex")
    for key in ("JS", "KS", "MS"):
        eccodes.codes_set(handle, key, trunc)
    eccodes.codes_set(handle, "date", 20200101)
    # set the level kind before shortName, otherwise the parameter is re-resolved for the sample's level
    eccodes.codes_set(handle, "typeOfLevel", "isobaricInhPa")
    eccodes.codes_set(handle, "level", level)
    eccodes.codes_set(handle, "shortName", short_name)
    eccodes.codes_set_values(handle, values.astype(np.float64))
    return _from_message(handle)


def make_gridpoint(short_name: str, values: np.ndarray, *, level: int | None = None) -> ekd.Field:
    """A gridpoint field on N32: mean sea level, or an isobaric level if ``level`` is given."""
    assert values.size == N_N32
    handle = eccodes.codes_grib_new_from_samples("reduced_gg_pl_32_grib2")
    eccodes.codes_set(handle, "date", 20200101)
    if level is None:
        eccodes.codes_set(handle, "typeOfLevel", "meanSea")
    else:
        eccodes.codes_set(handle, "typeOfLevel", "isobaricInhPa")
        eccodes.codes_set(handle, "level", level)
    eccodes.codes_set(handle, "shortName", short_name)
    eccodes.codes_set_values(handle, values.astype(np.float64))
    return _from_message(handle)


def constant_spectral(short_name: str, value: float, **kwargs) -> ekd.Field:
    """A spectral field whose gridpoint transform is the constant ``value`` (only the n=0, m=0 term is set)."""
    trunc = kwargs.get("trunc", TRUNC)
    coefficients = np.zeros(nspec_from_trunc(trunc))
    coefficients[0] = value
    return make_spectral(short_name, coefficients, **kwargs)


def random_spectral(short_name: str, seed: int, **kwargs) -> ekd.Field:
    """A spectral field with random coefficients scaled to realistic vorticity/divergence."""
    trunc = kwargs.get("trunc", TRUNC)
    rng = np.random.default_rng(seed)
    return make_spectral(short_name, rng.standard_normal(nspec_from_trunc(trunc)) * 1e-5, **kwargs)


def constant_gridpoint(short_name: str, value: float, **kwargs) -> ekd.Field:
    return make_gridpoint(short_name, np.full(N_N32, value), **kwargs)


# ---- helpers to inspect results ----


def params(fields) -> list[str]:
    return [f.get("parameter.variable") for f in fields]


def values(field) -> np.ndarray:
    return field.to_numpy(flatten=True)


def expected_o32_coordinates() -> tuple[np.ndarray, np.ndarray]:
    """Latitudes and longitudes of the O32 grid, from the Gaussian latitudes and the octahedral row lengths."""
    pl = grid_to_pl(TARGET_GRID)
    nlat = len(pl)
    sines, _ = np.polynomial.legendre.leggauss(nlat)
    row_lats = np.degrees(np.arcsin(sines))[::-1]  # north to south
    lats = np.repeat(row_lats, pl)
    lons = np.concatenate([np.arange(n) * 360.0 / n for n in pl])
    return lats, lons


# ---- fixtures ----


@pytest.fixture
def processor(mocker) -> FDBPlusPreProcessor:
    return FDBPlusPreProcessor(
        mocker.MagicMock(),
        mocker.MagicMock(),
        target_grid=TARGET_GRID,
        spectral_backend="mir",
    )


@pytest.fixture
def spy_forward(mocker, processor):
    """Spies (calling through) on the three transforms, to see which fields each one received."""
    return {
        "vordiv": mocker.spy(processor.vordiv_to_uv_processor, "forward"),
        "sh_to_gg": mocker.spy(processor.sh_to_gg_processor, "forward"),
        "regrid": mocker.spy(processor.regrid_processor, "forward"),
    }


@pytest.fixture
def mixed_fields() -> dict[str, ekd.Field]:
    """Spectral vo/d pair and a spectral t, plus gridpoint msl, in a deliberately interleaved order."""
    return {
        "msl": constant_gridpoint("msl", 100000.0),
        "vo": random_spectral("vo", seed=1),
        "t": constant_spectral("t", 280.0),
        "d": random_spectral("d", seed=2),
    }


def interleaved(fields: dict[str, ekd.Field]):
    return ekd.create_fieldlist([fields[name] for name in ("msl", "vo", "t", "d")])


# ---- (a) gridpoint-only input ----


class TestGridpointOnly:
    def test_passes_through_regridded(self, processor, spy_forward):
        msl = constant_gridpoint("msl", 100000.0)
        t2m = constant_gridpoint("2t", 285.0)

        state: State = {"fields": ekd.create_fieldlist([msl, t2m])}
        result = processor.process(state)

        assert params(result["fields"]) == ["msl", "2t"]
        for field, expected in zip(result["fields"], (100000.0, 285.0)):
            assert values(field).shape == (N_O32,)
            np.testing.assert_allclose(values(field), expected, rtol=1e-6)

        # nothing is spectral, so the spectral transforms receive nothing
        assert len(spy_forward["vordiv"].call_args.args[0]) == 0
        assert len(spy_forward["sh_to_gg"].call_args.args[0]) == 0
        assert params(spy_forward["regrid"].call_args.args[0]) == ["msl", "2t"]

    def test_flat_coordinates_of_the_right_size(self, processor):
        state: State = {"fields": ekd.create_fieldlist([constant_gridpoint("msl", 100000.0)])}
        result = processor.process(state)

        assert result["latitudes"].shape == (N_O32,)
        assert result["longitudes"].shape == (N_O32,)
        assert result["latitudes"].ndim == 1
        assert result["longitudes"].ndim == 1

    def test_spatial_pattern_is_kept(self, processor):
        """A latitude dependent field is interpolated, not just copied: max/min stay within the input range."""
        n32_lats, _ = make_gridpoint("msl", np.zeros(N_N32)).geography.latlons(flatten=True)
        field = make_gridpoint("msl", 1000.0 + n32_lats)

        result = processor.process({"fields": ekd.create_fieldlist([field])})

        out = values(result["fields"][0])
        assert out.shape == (N_O32,)
        # a field equal to latitude (plus an offset) regridded onto O32 follows the O32 latitudes
        np.testing.assert_allclose(out - 1000.0, result["latitudes"], atol=0.5)


# ---- (b) mixed input ----


class TestMixedInput:
    def test_output_fields_and_order(self, processor, mixed_fields):
        state: State = {"fields": interleaved(mixed_fields)}
        result = processor.process(state)

        # u/v first, then the other spectral fields, then the gridpoint fields; vo/d are gone
        assert params(result["fields"]) == ["u", "v", "t", "msl"]
        assert len(result["fields"]) == 4

    def test_all_fields_on_the_target_grid(self, processor, mixed_fields):
        result = processor.process({"fields": interleaved(mixed_fields)})

        for field in result["fields"]:
            assert values(field).shape == (N_O32,)
            assert np.isfinite(values(field)).all()

    def test_converted_scalar_and_gridpoint_values(self, processor, mixed_fields):
        result = processor.process({"fields": interleaved(mixed_fields)})
        by_param = {f.get("parameter.variable"): f for f in result["fields"]}

        # the n=0, m=0 coefficient is the global mean: a constant field on the target grid
        np.testing.assert_allclose(values(by_param["t"]), 280.0, rtol=1e-5)
        np.testing.assert_allclose(values(by_param["msl"]), 100000.0, rtol=1e-6)

    def test_levels_are_kept(self, processor, mixed_fields):
        result = processor.process({"fields": interleaved(mixed_fields)})
        by_param = {f.get("parameter.variable"): f for f in result["fields"]}

        for name in ("u", "v", "t"):
            assert by_param[name].get("vertical.level") == 500
        assert by_param["msl"].get("vertical.level_type") == "mean_sea"

    def test_uv_match_the_spectral_transform_of_vo_and_d(self, processor, mixed_fields):
        result = processor.process({"fields": interleaved(mixed_fields)})
        u, v = result["fields"][0], result["fields"][1]

        backend = make_backend(TARGET_GRID, TRUNC, order=["mir"])
        vo = mixed_fields["vo"].to_numpy(flatten=True)
        d = mixed_fields["d"].to_numpy(flatten=True)
        expected_u, expected_v = backend.vordiv_to_uv(vo, d)

        # random vo/d give a non trivial wind, so this cannot pass by accident
        assert np.abs(expected_u).max() > 1.0
        assert np.abs(expected_v).max() > 1.0
        np.testing.assert_allclose(values(u), expected_u, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(values(v), expected_v, rtol=1e-3, atol=1e-3)
        # u and v are different fields
        assert not np.allclose(values(u), values(v))

    def test_input_order_does_not_change_the_output_order(self, processor, mixed_fields):
        reordered = ekd.create_fieldlist([mixed_fields[name] for name in ("d", "t", "vo", "msl")])

        result = processor.process({"fields": reordered})

        assert params(result["fields"]) == ["u", "v", "t", "msl"]

    def test_several_levels_and_fields_per_group(self, processor):
        """Two vo/d levels give u/v pairs in level order, other groups keep their input order."""
        fields = [
            constant_gridpoint("2t", 285.0),
            random_spectral("vo", seed=1, level=850),
            constant_spectral("t", 280.0, level=850),
            random_spectral("d", seed=2, level=850),
            constant_gridpoint("msl", 100000.0),
            random_spectral("vo", seed=3, level=500),
            constant_spectral("q", 0.5, level=500),
            random_spectral("d", seed=4, level=500),
        ]

        result = processor.process({"fields": ekd.create_fieldlist(fields)})

        assert params(result["fields"]) == ["u", "v", "u", "v", "t", "q", "2t", "msl"]
        assert [f.get("vertical.level") for f in result["fields"]][:4] == [850, 850, 500, 500]
        assert len(result["fields"]) == len(fields)  # each vo/d pair becomes one u/v pair
        np.testing.assert_allclose(values(result["fields"][4]), 280.0, rtol=1e-5)
        np.testing.assert_allclose(values(result["fields"][5]), 0.5, rtol=1e-5)
        np.testing.assert_allclose(values(result["fields"][6]), 285.0, rtol=1e-6)
        np.testing.assert_allclose(values(result["fields"][7]), 100000.0, rtol=1e-6)

    def test_spectral_input_is_truncated_to_the_target_grid(self, processor):
        """T63 spectral input is truncated to T31 (the O32 truncation) and gives O32 output."""
        coefficients = np.zeros(nspec_from_trunc(63))
        coefficients[0] = 280.0
        spectral_t63 = make_spectral("t", coefficients, trunc=63)
        fields = [spectral_t63, constant_gridpoint("msl", 100000.0)]

        result = processor.process({"fields": ekd.create_fieldlist(fields)})

        assert params(result["fields"]) == ["t", "msl"]
        assert values(result["fields"][0]).shape == (N_O32,)
        np.testing.assert_allclose(values(result["fields"][0]), 280.0, rtol=1e-5)


# ---- (c) partition by gridType ----


class TestPartition:
    def test_each_transform_receives_its_own_fields(self, processor, spy_forward, mixed_fields):
        processor.process({"fields": interleaved(mixed_fields)})

        (vordiv_fields,), _ = spy_forward["vordiv"].call_args
        (sh_to_gg_fields,), _ = spy_forward["sh_to_gg"].call_args
        (regrid_fields,), _ = spy_forward["regrid"].call_args

        assert spy_forward["vordiv"].call_count == 1
        assert spy_forward["sh_to_gg"].call_count == 1
        assert spy_forward["regrid"].call_count == 1
        assert params(vordiv_fields) == ["vo", "d"]
        assert params(sh_to_gg_fields) == ["t"]
        assert params(regrid_fields) == ["msl"]

    def test_gridtypes_of_the_synthetic_input(self, mixed_fields):
        """Guards the fixture: the partition below is only meaningful if these hold."""
        assert [mixed_fields[n].get("metadata.gridType") for n in ("vo", "d", "t")] == ["sh", "sh", "sh"]
        assert mixed_fields["msl"].get("metadata.gridType") == "reduced_gg"

    def test_vo_and_d_are_only_spectral_by_gridtype(self, processor, spy_forward):
        """A gridpoint field named ``vo`` is regridded, not converted to u/v."""
        gridpoint_vo = constant_gridpoint("vo", 1e-5, level=500)
        spectral_t = constant_spectral("t", 280.0)

        result = processor.process({"fields": ekd.create_fieldlist([gridpoint_vo, spectral_t])})

        assert len(spy_forward["vordiv"].call_args.args[0]) == 0
        assert params(spy_forward["sh_to_gg"].call_args.args[0]) == ["t"]
        assert params(spy_forward["regrid"].call_args.args[0]) == ["vo"]
        assert params(result["fields"]) == ["t", "vo"]
        np.testing.assert_allclose(values(result["fields"][1]), 1e-5, rtol=1e-5)

    def test_spectral_fields_other_than_vo_d_are_scalar_transformed(self, processor, spy_forward):
        fields = [constant_spectral("t", 280.0), constant_spectral("q", 0.5), constant_gridpoint("msl", 100000.0)]

        result = processor.process({"fields": ekd.create_fieldlist(fields)})

        assert len(spy_forward["vordiv"].call_args.args[0]) == 0
        assert params(spy_forward["sh_to_gg"].call_args.args[0]) == ["t", "q"]
        assert params(result["fields"]) == ["t", "q", "msl"]


# ---- (d) coordinates ----


class TestCoordinates:
    def test_flat_and_consistent_with_the_output_grid(self, processor, mixed_fields):
        result = processor.process({"fields": interleaved(mixed_fields)})

        latitudes, longitudes = result["latitudes"], result["longitudes"]
        assert latitudes.ndim == 1
        assert longitudes.ndim == 1
        # one coordinate pair per point of every output field
        for field in result["fields"]:
            assert latitudes.shape == longitudes.shape == values(field).shape

    def test_match_the_regridded_gridpoint_field(self, processor, mixed_fields):
        result = processor.process({"fields": interleaved(mixed_fields)})
        msl = result["fields"][-1]

        field_lats, field_lons = msl.geography.latlons(flatten=True)

        np.testing.assert_array_equal(result["latitudes"], field_lats)
        np.testing.assert_array_equal(result["longitudes"], field_lons)

    def test_are_the_target_grid_coordinates(self, processor, mixed_fields):
        """Independent of earthkit: Gaussian latitudes and octahedral row lengths of O32."""
        result = processor.process({"fields": interleaved(mixed_fields)})
        expected_lats, expected_lons = expected_o32_coordinates()

        np.testing.assert_allclose(result["latitudes"], expected_lats, atol=1e-3)
        np.testing.assert_allclose(result["longitudes"], expected_lons, atol=1e-3)

    def test_are_not_the_input_grid_coordinates(self, processor):
        """Coordinates are those of the regridded (O32) output, not of the N32 input."""
        field = constant_gridpoint("msl", 100000.0)
        input_lats, _ = field.geography.latlons(flatten=True)

        result = processor.process({"fields": ekd.create_fieldlist([field])})

        assert input_lats.shape == (N_N32,)
        assert result["latitudes"].shape == (N_O32,)


# ---- (e) spectral-only and empty input ----


class TestSpectralOnly:
    @pytest.fixture
    def spectral_fields(self):
        return ekd.create_fieldlist(
            [random_spectral("vo", seed=1), constant_spectral("t", 280.0), random_spectral("d", seed=2)]
        )

    def test_fields_are_converted(self, processor, spy_forward, spectral_fields):
        result = processor.process({"fields": spectral_fields})

        assert params(result["fields"]) == ["u", "v", "t"]
        for field in result["fields"]:
            assert values(field).shape == (N_O32,)
        np.testing.assert_allclose(values(result["fields"][2]), 280.0, rtol=1e-5)
        assert len(spy_forward["regrid"].call_args.args[0]) == 0

    def test_coordinates_are_the_target_grid_coordinates(self, processor, spectral_fields):
        result = processor.process({"fields": spectral_fields})
        expected_lats, expected_lons = expected_o32_coordinates()

        for key in ("latitudes", "longitudes"):
            assert result[key].ndim == 1
            for field in result["fields"]:
                assert result[key].shape == values(field).shape
        np.testing.assert_allclose(result["latitudes"], expected_lats, atol=1e-3)
        np.testing.assert_allclose(result["longitudes"], expected_lons, atol=1e-3)

    def test_coordinates_are_not_shared_between_calls(self, processor, spectral_fields):
        first = processor.process({"fields": spectral_fields})
        first["latitudes"][:] = 0.0

        second = processor.process({"fields": spectral_fields})

        assert np.abs(second["latitudes"]).max() > 80.0

    def test_coordinates_match_the_mixed_input_ones(self, processor, mixed_fields):
        mixed = processor.process({"fields": interleaved(mixed_fields)})
        spectral = processor.process({"fields": ekd.create_fieldlist([mixed_fields[n] for n in ("vo", "t", "d")])})

        np.testing.assert_allclose(spectral["latitudes"], mixed["latitudes"], atol=1e-3)
        np.testing.assert_allclose(spectral["longitudes"], mixed["longitudes"], atol=1e-3)


def test_empty_input_raises_a_clear_error(processor):
    with pytest.raises(ValueError, match="no fields"):
        processor.process({"fields": ekd.create_fieldlist([])})


# ---- data request ----


def test_patch_data_request_asks_for_vorticity_and_divergence(processor):
    request = {"param": ["u", "v", "t"]}

    patched = processor.patch_data_request(request)

    assert sorted(patched["param"]) == ["d", "t", "vo"]
