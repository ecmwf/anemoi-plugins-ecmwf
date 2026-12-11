# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
import earthkit.data as ekd
import numpy as np
import pytest

from anemoi.plugins.ecmwf.transform.virtual_temperature import VirtualTemperature

NPOINTS = 20


def make_field(param: str, values: np.ndarray, level: int | None = None) -> ekd.Field:
    components = {}
    if level is not None:
        components["vertical"] = {"level": level, "level_type": "pressure"}
    return ekd.Field.from_components(values=values, parameter={"variable": param}, **components)


@pytest.fixture
def mock_fields() -> ekd.FieldList:
    """A field list containing specific humidity, temperature and an unrelated field."""
    return ekd.create_fieldlist(
        [
            make_field("q", np.random.uniform(0.0, 0.02, size=NPOINTS)),
            make_field("t", np.random.uniform(220.0, 310.0, size=NPOINTS)),
            make_field("msl", np.random.uniform(500.0, 1500.0, size=NPOINTS)),
        ]
    )


PARAM = "parameter.variable"


def test_virtual_temperature_computes_vtmp(mock_fields: ekd.FieldList):
    q = mock_fields.sel(**{PARAM: "q"})[0].to_numpy()
    t = mock_fields.sel(**{PARAM: "t"})[0].to_numpy()

    result = VirtualTemperature().forward(mock_fields)

    vtmp = result.sel(**{PARAM: "vtmp"})[0].to_numpy()
    np.testing.assert_allclose(vtmp, (1.0 + 0.61 * q) * t)


def test_virtual_temperature_returns_inputs(mock_fields: ekd.FieldList):
    result = VirtualTemperature().forward(mock_fields)

    # the new field is added alongside the (unchanged) inputs
    params = sorted(f.get(PARAM) for f in result)
    assert params == ["msl", "q", "t", "vtmp"]

    for param in ("q", "t", "msl"):
        np.testing.assert_array_equal(
            result.sel(**{PARAM: param})[0].to_numpy(), mock_fields.sel(**{PARAM: param})[0].to_numpy()
        )


def test_virtual_temperature_custom_names():
    q = np.random.uniform(0.0, 0.02, size=NPOINTS)
    t = np.random.uniform(220.0, 310.0, size=NPOINTS)
    fields = ekd.create_fieldlist([make_field("spec_hum", q), make_field("temp", t)])

    result = VirtualTemperature(
        virtual_temperature="virt_t",
        specific_humidity="spec_hum",
        temperature="temp",
    ).forward(fields)

    vtmp = result.sel(**{PARAM: "virt_t"})[0].to_numpy()
    np.testing.assert_allclose(vtmp, (1.0 + 0.61 * q) * t)


def test_virtual_temperature_multiple_levels():
    """A vtmp field is produced for every level where both q and t are present."""
    data = {}
    fields = []
    for level in (850, 500):
        q = np.random.uniform(0.0, 0.02, size=NPOINTS)
        t = np.random.uniform(220.0, 310.0, size=NPOINTS)
        data[level] = (q, t)
        fields.append(make_field("q", q, level=level))
        fields.append(make_field("t", t, level=level))

    result = VirtualTemperature().forward(ekd.create_fieldlist(fields))

    vtmp_fields = result.sel(**{PARAM: "vtmp"})
    assert len(vtmp_fields) == 2
    for field in vtmp_fields:
        level = field.get("vertical.level")
        q, t = data[level]
        np.testing.assert_allclose(field.to_numpy(), (1.0 + 0.61 * q) * t)


def test_virtual_temperature_unpaired_temperature_raises():
    """A temperature field without a matching humidity field is an error."""
    fields = ekd.create_fieldlist(
        [
            make_field("q", np.random.uniform(0.0, 0.02, size=NPOINTS), level=850),
            make_field("t", np.random.uniform(220.0, 310.0, size=NPOINTS), level=850),
            # temperature at 500 hPa has no matching humidity
            make_field("t", np.random.uniform(220.0, 310.0, size=NPOINTS), level=500),
        ]
    )

    with pytest.raises(ValueError, match="Missing component"):
        VirtualTemperature().forward(fields)
