# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from typing import Any
from typing import Callable

import earthkit.data as ekd
from anemoi.transform.metadata import get_metadata

# GRIB keys accepted in the filters, and the MARS-style keys they fall back to for fields
# that do not carry raw GRIB metadata (e.g. fields created from components).
_FALLBACK_KEYS = {"shortName": "param", "level": "levelist"}


def field_value(field: ekd.Field, key: str) -> Any:
    """Get the value of a metadata key of a field, or None if the field does not have it.

    The key is looked up as a raw (GRIB) key first, then as an earthkit-data component key
    or label, see `anemoi.transform.metadata.get_metadata`.
    """
    value = get_metadata(field, key, default=None)
    if value is None and key in _FALLBACK_KEYS:
        value = get_metadata(field, _FALLBACK_KEYS[key], default=None)
    return value


def _field_matches(field: ekd.Field, filter_criteria: dict[str, Any]) -> bool:
    """Check if the field matches the filter criteria."""
    for key, val in filter_criteria.items():
        value = field_value(field, key)
        if value is None or value != val:
            return False
    return True


def filter_matches(field: ekd.Field, filter_criteria: list[dict[str, Any]]) -> bool:
    """Check if the field matches any of the filter criteria."""
    return any(_field_matches(field, criteria) for criteria in filter_criteria)


def apply_function_to_fields(
    func: Callable[[ekd.Field], ekd.Field], fields: ekd.FieldList, filter: list[dict[str, Any]]
) -> ekd.FieldList:
    """Apply a function to fields in a FieldList based on metadata filter criteria."""
    result = []
    for field in fields:
        if filter_matches(field, filter or []):
            field = func(field)  # type: ignore
        result.append(field)
    return ekd.create_fieldlist(result)
