# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from unittest.mock import MagicMock
from unittest.mock import patch

import earthkit.data as ekd

from anemoi.plugins.ecmwf.inference.polytope.polytope import retrieve


def _requests() -> list[dict]:
    return [
        {"class": "rd", "type": "fc", "stream": "oper", "levtype": "sfc", "param": ["2t"], "time": "0600"},
        {"class": "od", "type": "an", "stream": "oper", "levtype": "sfc", "param": ["msl"], "time": "0000"},
    ]


def test_retrieve_concatenates_fieldlists() -> None:
    """Each request is retrieved with the polytope source, converted to a fieldlist and concatenated."""
    sample = ekd.from_source("sample", "test.grib").to_fieldlist()

    def source(name, *args, **kwargs):
        mock = MagicMock()
        mock.to_fieldlist.return_value = ekd.create_fieldlist() if name == "empty" else sample
        return mock

    with patch("earthkit.data.from_source", side_effect=source) as from_source:
        result = retrieve("ecmwf-mars", _requests(), grid=None, area=None)

    assert len(result) == 2 * len(sample)
    assert from_source.call_count == 3  # empty, then one per request
    assert from_source.call_args_list[0].args == ("empty",)

    first, second = (call.args for call in from_source.call_args_list[1:])
    assert first[:2] == ("polytope", "ecmwf-mars")
    assert first[2]["class"] == "od"
    assert first[2]["stream"] == "scda"  # 06 UTC forecasts are in scda
    assert second[2]["stream"] == "oper"


def test_retrieve_applies_patch_and_kwargs() -> None:
    """The patch is applied last, on top of the extra keyword arguments."""
    with patch("earthkit.data.from_source") as from_source:
        from_source.return_value.to_fieldlist.return_value = ekd.create_fieldlist()
        retrieve(
            "ecmwf-mars",
            _requests()[1:],
            grid=None,
            area=None,
            patch=lambda r: {**r, "type": "cf"},
            expver="0001",
        )

    request = from_source.call_args_list[-1].args[2]
    assert request["expver"] == "0001"
    assert request["type"] == "cf"
