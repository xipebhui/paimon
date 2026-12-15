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

"""Multivalue global index writer compatible with Java's MultiValueBitmapIndexWriter."""

from typing import Dict, List, Optional, Sequence

from pypaimon.execution.python.globalindex.bitmap.bitmap_index_writer import (
    _DEFAULT_DICTIONARY_BLOCK_SIZE,
    _DictionaryBlockBuilder,
    _DictionaryEntry,
    _write_bitmap_block,
    _write_dictionary_block,
    _write_footer,
    _write_index_block,
)
from pypaimon.execution.python.globalindex.index_file_utils import (
    PositionOutput,
    new_global_index_file_name,
)
from pypaimon.execution.python.globalindex.result_entry import ResultEntry
from pypaimon.globalindex.index_types import MULTIVALUE_IDENTIFIER
from pypaimon.globalindex.multivalue_index_file_meta import MultiValueIndexFileMeta
from pypaimon.globalindex.sorted_index_file_meta import SortedIndexFileMeta
from pypaimon.utils.roaring_bitmap import RoaringBitmap64


class MultiValueIndexWriter:
    """Writer for one multivalue global index file (ARRAY<T> or ARRAY<ROW>).

    Uses the exact BitmapGlobalIndexFormat on disk with empty null/non-null
    bitmaps and one posting bitmap per distinct non-null normalized key.
    """

    def __init__(
        self,
        file_io,
        index_path: str,
        key_serializer,
        dictionary_block_size: int = _DEFAULT_DICTIONARY_BLOCK_SIZE,
        compression: str = "none",
        indexed_child_field_ids: Optional[Sequence[int]] = None,
    ):
        if dictionary_block_size <= 0:
            raise ValueError("multivalue-index.dictionary-block-size must be positive.")
        if compression is None:
            compression = "none"
        compression = str(compression).lower().strip()
        if compression != "none":
            raise ValueError(
                "Python multivalue global index build currently supports only "
                "multivalue-index.compression=none, got '%s'." % compression
            )

        self.file_name = new_global_index_file_name(MULTIVALUE_IDENTIFIER)
        self._file_io = file_io
        self._index_path = index_path.rstrip("/")
        self._key_serializer = key_serializer
        self._comparator = key_serializer.create_comparator()
        self._dictionary_block_size = dictionary_block_size
        self._indexed_child_field_ids = (
            tuple(sorted(int(fid) for fid in indexed_child_field_ids))
            if indexed_child_field_ids is not None
            else None
        )
        self._bitmaps: Dict[bytes, RoaringBitmap64] = {}
        self._first_key = None
        self._last_key = None
        self._closed = False

    def write(self, key, relative_row_id: int) -> None:
        if relative_row_id < 0:
            raise ValueError(
                "Relative row id must be non-negative, but was %s." % relative_row_id
            )
        if key is None:
            return

        self._update_min_max(key)
        serialized_key = self._key_serializer.serialize(key)
        bitmap = self._bitmaps.get(serialized_key)
        if bitmap is None:
            bitmap = RoaringBitmap64()
            self._bitmaps[serialized_key] = bitmap
        bitmap.add(relative_row_id)

    def finish(self, source_row_count: int) -> List[ResultEntry]:
        if self._closed:
            raise RuntimeError("MultiValueIndexWriter is already closed.")
        if source_row_count < 0:
            raise ValueError(
                "Source row count must be non-negative, but was %s." % source_row_count
            )
        self._closed = True
        if source_row_count == 0:
            return []

        self._file_io.check_or_mkdirs(self._index_path)
        output = PositionOutput(
            self._file_io.new_output_stream(self._file_path())
        )
        try:
            self._write(output)
            output.close()
        except Exception:
            self._file_io.delete_quietly(self._file_path())
            raise

        meta = SortedIndexFileMeta(
            None if self._first_key is None
            else self._key_serializer.serialize(self._first_key),
            None if self._last_key is None
            else self._key_serializer.serialize(self._last_key),
            False,
        ).serialize()
        if self._indexed_child_field_ids is not None:
            meta = MultiValueIndexFileMeta(self._indexed_child_field_ids, meta).serialize()
        return [ResultEntry(self.file_name, source_row_count, meta)]

    def _write(self, output: PositionOutput) -> None:
        empty_bitmap = RoaringBitmap64()
        null_rows_block = _write_bitmap_block(output, empty_bitmap)
        non_null_rows_block = _write_bitmap_block(output, empty_bitmap)
        dictionary_blocks, value_count = self._write_dictionary_and_bitmap_blocks(output)
        index_block = _write_index_block(output, dictionary_blocks)
        output.write(
            _write_footer(
                null_rows_block,
                non_null_rows_block,
                index_block,
                value_count,
            )
        )

    def _write_dictionary_and_bitmap_blocks(self, output: PositionOutput):
        dictionary_blocks = []
        current = _DictionaryBlockBuilder()
        value_count = 0

        for serialized_key, bitmap in sorted(self._bitmaps.items()):
            bitmap_block = _write_bitmap_block(output, bitmap)
            entry = _DictionaryEntry(serialized_key, bitmap_block)
            if (
                current.has_entries()
                and current.estimated_size_after(entry) > self._dictionary_block_size
            ):
                dictionary_blocks.append(_write_dictionary_block(output, current))
                current = _DictionaryBlockBuilder()
            current.add(entry)
            value_count += 1

        if current.has_entries():
            dictionary_blocks.append(_write_dictionary_block(output, current))
        return dictionary_blocks, value_count

    def _update_min_max(self, key) -> None:
        if self._first_key is None or self._comparator(key, self._first_key) < 0:
            self._first_key = key
        if self._last_key is None or self._comparator(key, self._last_key) > 0:
            self._last_key = key

    def _file_path(self) -> str:
        return "%s/%s" % (self._index_path, self.file_name)
