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

"""Per-file child field IDs and serialized sorted bounds for ARRAY<ROW> indexes."""

import struct
from dataclasses import dataclass
from typing import Sequence, Tuple


class MultiValueIndexFileMetaVersion:
    VERSION = 1


@dataclass(frozen=True)
class MultiValueIndexFileMeta:
    """Binary metadata matching Java's MultiValueIndexFileMeta."""

    indexed_child_field_ids: Tuple[int, ...]
    bounds: bytes

    def __init__(self, indexed_child_field_ids: Sequence[int], bounds: bytes):
        ids = tuple(int(field_id) for field_id in indexed_child_field_ids)
        if not ids:
            raise ValueError("Invalid multivalue field count")
        if not bounds:
            raise ValueError("Multivalue bounds cannot be empty")
        object.__setattr__(self, "indexed_child_field_ids", ids)
        object.__setattr__(self, "bounds", bytes(bounds))

    def serialize(self) -> bytes:
        header = struct.pack(
            ">ii",
            MultiValueIndexFileMetaVersion.VERSION,
            len(self.indexed_child_field_ids),
        )
        ids = struct.pack(
            ">%di" % len(self.indexed_child_field_ids),
            *self.indexed_child_field_ids,
        )
        return header + ids + self.bounds

    @classmethod
    def deserialize(cls, data: bytes) -> "MultiValueIndexFileMeta":
        if data is None or len(data) < 8:
            raise ValueError("Truncated multivalue metadata")
        version, count = struct.unpack_from(">ii", data, 0)
        if version != MultiValueIndexFileMetaVersion.VERSION:
            raise ValueError("Unsupported multivalue metadata version: %s" % version)
        remaining = len(data) - 8
        if count <= 0 or count * 4 >= remaining:
            raise ValueError("Invalid multivalue field count: %s" % count)
        ids = struct.unpack_from(">%di" % count, data, 8)
        bounds = data[8 + count * 4:]
        return cls(ids, bounds)
