# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Shared helpers for multivalue global indexes over ARRAY<T> and ARRAY<ROW>."""

import struct
from typing import List, Optional, Tuple

from pypaimon.common.options.core_options import CoreOptions
from pypaimon.execution.python.globalindex.key_serializer import (
    BinarySerializer,
    KeySerializer,
    create_multivalue_child_serializer,
)
from pypaimon.schema.data_types import ArrayType, DataField, RowType


def encode_array_row_key(field_id: int, serializer: KeySerializer, value: object) -> bytes:
    """Encode an ARRAY<ROW> child value as big-endian 4-byte field_id + serialized value."""
    return struct.pack(">i", field_id) + serializer.serialize(value)


def resolve_selected_fields(
    column: str,
    row_type: RowType,
    core_options: CoreOptions,
) -> List[DataField]:
    """Resolve and validate selected child fields for an ARRAY<ROW> multivalue index."""
    option_key = "fields.%s.index-options" % column
    configured = core_options.multivalue_index_fields()
    if configured is None or not str(configured).strip():
        raise ValueError(
            "%s must select fields for ARRAY<ROW> (set 'multivalue-index.fields' or 'fields')"
            % option_key
        )

    fields_by_name = {field.name: field for field in row_type.fields}
    selected: List[DataField] = []
    seen_ids = set()
    for raw_name in str(configured).split(","):
        name = raw_name.strip()
        if not name or name not in fields_by_name:
            raise ValueError(
                "Unknown multivalue field '%s' in %s; update the selector in the same schema change"
                % (name, option_key)
            )
        field = fields_by_name[name]
        if field.id in seen_ids:
            raise ValueError(
                "Duplicate multivalue field '%s' in %s" % (name, option_key)
            )
        seen_ids.add(field.id)
        try:
            create_multivalue_child_serializer(field.type)
        except ValueError as exc:
            raise ValueError(
                "Unsupported multivalue field '%s' in %s: %s"
                % (name, option_key, field.type)
            ) from exc
        selected.append(field)
    return selected


def resolve_multivalue_spec(
    index_field: DataField,
    core_options: CoreOptions,
) -> Tuple[KeySerializer, Optional[List[DataField]], Optional[Tuple[int, ...]]]:
    """Validate a multivalue index target field and return (key_serializer, selected_fields, sorted_child_ids)."""
    if not isinstance(index_field.type, ArrayType):
        raise ValueError(
            "Multivalue index requires an ARRAY column, but column '%s' has type %s."
            % (index_field.name, index_field.type)
        )
    element_type = index_field.type.element
    if isinstance(element_type, RowType):
        selected_fields = resolve_selected_fields(index_field.name, element_type, core_options)
        indexed_child_ids = tuple(sorted(field.id for field in selected_fields))
        return BinarySerializer(), selected_fields, indexed_child_ids

    return create_multivalue_child_serializer(element_type), None, None
