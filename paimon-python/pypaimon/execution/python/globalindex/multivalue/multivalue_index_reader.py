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

"""Multivalue global index readers for ARRAY<T> and ARRAY<ROW> columns."""

from concurrent.futures import Executor, Future
import threading
from typing import Dict, List, Optional

from pypaimon.execution.python.globalindex.bitmap.lazy_filtered_bitmap_reader import (
    LazyFilteredBitmapReader,
)
from pypaimon.execution.python.globalindex.key_serializer import (
    BinarySerializer,
    create_multivalue_child_serializer,
)
from pypaimon.execution.python.globalindex.multivalue.multivalue_index_utils import (
    encode_array_row_key,
)
from pypaimon.execution.python.globalindex.offset_global_index_reader import (
    OffsetGlobalIndexReader,
)
from pypaimon.execution.python.globalindex.union_global_index_reader import (
    UnionGlobalIndexReader,
)
from pypaimon.globalindex.global_index_meta import GlobalIndexIOMeta
from pypaimon.globalindex.global_index_reader import (
    FieldRef,
    GlobalIndexReader,
    _completed_future,
)
from pypaimon.globalindex.global_index_result import GlobalIndexResult
from pypaimon.globalindex.multivalue_index_file_meta import MultiValueIndexFileMeta
from pypaimon.schema.data_types import DataField, DataType
from pypaimon.utils.range import Range


class MultiValueIndexReader(GlobalIndexReader):
    """Exposes array-element membership over bitmap-backed multivalue index files."""

    def __init__(
        self,
        element_type: DataType,
        file_io,
        index_path: str,
        io_metas: List[GlobalIndexIOMeta],
        executor: Executor,
    ):
        key_serializer = create_multivalue_child_serializer(element_type)
        self._bitmap_reader = LazyFilteredBitmapReader(
            key_serializer=key_serializer,
            file_io=file_io,
            index_path=index_path,
            io_metas=io_metas,
            executor=executor,
            fallback_scan_max_size=0,
        )

    def visit_array_contains(
        self,
        field_ref: FieldRef,
        literal: object,
        child_field: Optional[DataField] = None,
    ) -> 'Future[Optional[GlobalIndexResult]]':
        if child_field is not None:
            return _completed_future(None)
        if literal is None:
            return _completed_future(GlobalIndexResult.create_empty())
        return self._bitmap_reader.visit_equal(field_ref, literal)

    def visit_arrays_overlap(
        self,
        field_ref: FieldRef,
        literals: List[object],
        child_field: Optional[DataField] = None,
    ) -> 'Future[Optional[GlobalIndexResult]]':
        if child_field is not None:
            return _completed_future(None)
        non_null = [literal for literal in literals if literal is not None]
        if not non_null:
            return _completed_future(GlobalIndexResult.create_empty())
        return self._bitmap_reader.visit_in(field_ref, non_null)

    def visit_array_contains_all(
        self,
        field_ref: FieldRef,
        literals: List[object],
        child_field: Optional[DataField] = None,
    ) -> 'Future[Optional[GlobalIndexResult]]':
        if child_field is not None:
            return _completed_future(None)
        if not literals:
            return _completed_future(None)
        if any(literal is None for literal in literals):
            return _completed_future(GlobalIndexResult.create_empty())
        return self._bitmap_reader.visit_all_keys(field_ref, literals)

    def close(self) -> None:
        self._bitmap_reader.close()


class _EncodedMultiValueShardReader(GlobalIndexReader):
    """Per-range reader wrapping a LazyFilteredBitmapReader over pre-encoded binary keys."""

    def __init__(self, bitmap_reader: LazyFilteredBitmapReader):
        self._bitmap_reader = bitmap_reader

    def visit_array_contains(
        self,
        field_ref: FieldRef,
        literal: object,
        child_field: Optional[DataField] = None,
    ) -> 'Future[Optional[GlobalIndexResult]]':
        return self._bitmap_reader.visit_equal(field_ref, literal)

    def visit_arrays_overlap(
        self,
        field_ref: FieldRef,
        literals: List[object],
        child_field: Optional[DataField] = None,
    ) -> 'Future[Optional[GlobalIndexResult]]':
        return self._bitmap_reader.visit_in(field_ref, literals)

    def visit_array_contains_all(
        self,
        field_ref: FieldRef,
        literals: List[object],
        child_field: Optional[DataField] = None,
    ) -> 'Future[Optional[GlobalIndexResult]]':
        return self._bitmap_reader.visit_all_keys(field_ref, literals)

    def close(self) -> None:
        self._bitmap_reader.close()


class ArrayRowMultiValueIndexReader(GlobalIndexReader):
    """Multivalue global index reader for ARRAY<ROW> direct child fields.

    Each index file carries a MultiValueIndexFileMeta listing the child field IDs
    indexed in that file. Queries for a child field only evaluate shards whose
    files actually indexed that child field ID.
    """

    def __init__(
        self,
        field: DataField,
        file_io,
        index_path: str,
        range_metas: Dict[Range, List[GlobalIndexIOMeta]],
        executor: Executor,
    ):
        self._field = field
        self._file_io = file_io
        self._index_path = index_path
        self._executor = executor
        self._metas_by_child_id: Dict[int, Dict[Range, List[GlobalIndexIOMeta]]] = {}
        self._readers_by_child_id: Dict[int, GlobalIndexReader] = {}
        self._lock = threading.Lock()

        for row_range, io_metas in range_metas.items():
            for io_meta in io_metas:
                if io_meta.metadata is None:
                    continue
                mv_meta = MultiValueIndexFileMeta.deserialize(io_meta.metadata)
                unwrapped = GlobalIndexIOMeta(
                    file_name=io_meta.file_name,
                    file_size=io_meta.file_size,
                    metadata=mv_meta.bounds,
                    external_path=io_meta.external_path,
                )
                for child_id in mv_meta.indexed_child_field_ids:
                    (
                        self._metas_by_child_id
                        .setdefault(child_id, {})
                        .setdefault(row_range, [])
                        .append(unwrapped)
                    )

    def _reader_for_child(self, child_id: int) -> Optional[GlobalIndexReader]:
        child_ranges = self._metas_by_child_id.get(child_id)
        if not child_ranges:
            return None
        with self._lock:
            reader = self._readers_by_child_id.get(child_id)
            if reader is not None:
                return reader
            serializer = BinarySerializer()
            offset_readers: List[GlobalIndexReader] = []
            for row_range, io_metas in child_ranges.items():
                bitmap_reader = LazyFilteredBitmapReader(
                    key_serializer=serializer,
                    file_io=self._file_io,
                    index_path=self._index_path,
                    io_metas=io_metas,
                    executor=self._executor,
                    fallback_scan_max_size=0,
                )
                offset_readers.append(
                    OffsetGlobalIndexReader(
                        _EncodedMultiValueShardReader(bitmap_reader),
                        row_range.from_,
                        row_range.to,
                    )
                )
            reader = UnionGlobalIndexReader(offset_readers)
            self._readers_by_child_id[child_id] = reader
            return reader

    def visit_array_contains(
        self,
        field_ref: FieldRef,
        literal: object,
        child_field: Optional[DataField] = None,
    ) -> 'Future[Optional[GlobalIndexResult]]':
        if child_field is None:
            return _completed_future(None)
        reader = self._reader_for_child(child_field.id)
        if reader is None:
            return _completed_future(None)
        if literal is None:
            return _completed_future(GlobalIndexResult.create_empty())
        child_serializer = create_multivalue_child_serializer(child_field.type)
        encoded = encode_array_row_key(child_field.id, child_serializer, literal)
        return reader.visit_array_contains(field_ref, encoded)

    def visit_arrays_overlap(
        self,
        field_ref: FieldRef,
        literals: List[object],
        child_field: Optional[DataField] = None,
    ) -> 'Future[Optional[GlobalIndexResult]]':
        if child_field is None:
            return _completed_future(None)
        reader = self._reader_for_child(child_field.id)
        if reader is None:
            return _completed_future(None)
        child_serializer = create_multivalue_child_serializer(child_field.type)
        encoded = [
            encode_array_row_key(child_field.id, child_serializer, literal)
            for literal in literals
            if literal is not None
        ]
        if not encoded:
            return _completed_future(GlobalIndexResult.create_empty())
        return reader.visit_arrays_overlap(field_ref, encoded)

    def visit_array_contains_all(
        self,
        field_ref: FieldRef,
        literals: List[object],
        child_field: Optional[DataField] = None,
    ) -> 'Future[Optional[GlobalIndexResult]]':
        if child_field is None:
            return _completed_future(None)
        reader = self._reader_for_child(child_field.id)
        if reader is None:
            return _completed_future(None)
        if not literals:
            return _completed_future(None)
        if any(literal is None for literal in literals):
            return _completed_future(GlobalIndexResult.create_empty())
        child_serializer = create_multivalue_child_serializer(child_field.type)
        encoded = [
            encode_array_row_key(child_field.id, child_serializer, literal)
            for literal in literals
        ]
        return reader.visit_array_contains_all(field_ref, encoded)

    def close(self) -> None:
        with self._lock:
            readers = list(self._readers_by_child_id.values())
            self._readers_by_child_id.clear()
        for reader in readers:
            try:
                reader.close()
            except Exception:
                pass
