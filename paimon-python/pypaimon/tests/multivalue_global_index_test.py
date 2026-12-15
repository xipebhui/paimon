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

"""Tests for multivalue global index build and lookup (ARRAY<T> and ARRAY<ROW>)."""

import datetime
from decimal import Decimal
import struct

import pyarrow as pa
import pytest

from pypaimon import CatalogFactory, Schema
from pypaimon.common.options.core_options import GlobalIndexSearchMode
from pypaimon.common.predicate_builder import PredicateBuilder
from pypaimon.execution.python.globalindex.data_evolution_global_index_scanner import (
    DataEvolutionGlobalIndexScanner,
)
from pypaimon.globalindex.create_global_index import create_global_index
from pypaimon.globalindex.drop_global_index import drop_global_index
from pypaimon.globalindex.indexed_split import IndexedSplit
from pypaimon.globalindex.multivalue_index_file_meta import MultiValueIndexFileMeta
from pypaimon.globalindex.sorted_index_file_meta import SortedIndexFileMeta
from pypaimon.index.index_file_handler import IndexFileHandler
from pypaimon.schema.data_types import ArrayType, AtomicType, DataField, RowType
from pypaimon.utils.range import Range


def _create_table(tmp_path, name, pa_schema, options=None, partition_keys=None):
    catalog = CatalogFactory.create({"warehouse": str(tmp_path / "warehouse")})
    catalog.create_database("default", True)
    merged_options = {
        "row-tracking.enabled": "true",
        "data-evolution.enabled": "true",
    }
    if options:
        merged_options.update(options)
    schema = Schema.from_pyarrow_schema(
        pa_schema,
        partition_keys=partition_keys,
        options=merged_options,
    )
    catalog.create_table("default.%s" % name, schema, False)
    return catalog.get_table("default.%s" % name)


def _write_batch(table, batch):
    write_builder = table.new_batch_write_builder()
    writer = write_builder.new_write()
    commit = write_builder.new_commit()
    try:
        writer.write_arrow(batch)
        commit.commit(writer.prepare_commit())
    finally:
        writer.close()
        commit.close()


def _query_ids(table, predicate, global_index_enabled=True):
    effective = table.copy({"global-index.enabled": "true" if global_index_enabled else "false"})
    rb = effective.new_read_builder().with_filter(predicate)
    splits = rb.new_scan().plan().splits()
    result = rb.new_read().to_arrow(splits)
    if result is None or result.num_rows == 0:
        return []
    return sorted(result.column("id").to_pylist())


def _plan_splits(table, predicate):
    effective = table.copy({"global-index.enabled": "true"})
    rb = effective.new_read_builder().with_filter(predicate)
    return rb.new_scan().plan().splits()


def test_multivalue_index_file_meta_binary_roundtrip():
    bounds = SortedIndexFileMeta(
        first_key=struct.pack(">i", 101) + struct.pack("<q", 10),
        last_key=struct.pack(">i", 102) + b"zzz",
        has_nulls=False,
    ).serialize()
    meta = MultiValueIndexFileMeta((101, 102), bounds)
    encoded = meta.serialize()

    # Verify exact Java MultiValueIndexFileMeta wire layout:
    # version(4B BE) | count(4B BE) | field_ids(count * 4B BE) | bounds
    assert struct.unpack_from(">iiii", encoded, 0) == (1, 2, 101, 102)
    assert encoded[16:] == bounds

    decoded = MultiValueIndexFileMeta.deserialize(encoded)
    assert decoded.indexed_child_field_ids == (101, 102)
    assert decoded.bounds == bounds

    with pytest.raises(ValueError, match="Truncated"):
        MultiValueIndexFileMeta.deserialize(b"\x00\x00\x00\x01")
    with pytest.raises(ValueError, match="Unsupported"):
        MultiValueIndexFileMeta.deserialize(struct.pack(">iii", 2, 1, 101) + bounds)
    with pytest.raises(ValueError, match="Invalid multivalue field count"):
        MultiValueIndexFileMeta.deserialize(struct.pack(">ii", 1, 0) + bounds)


def test_scalar_array_multivalue_build_and_read(tmp_path):
    pa_schema = pa.schema([
        pa.field("id", pa.int64()),
        pa.field("labels", pa.list_(pa.string())),
        pa.field("nums", pa.list_(pa.int64())),
        pa.field("amounts", pa.list_(pa.decimal128(10, 2))),
        pa.field("blobs", pa.list_(pa.binary())),
        pa.field("times", pa.list_(pa.timestamp("us"))),
    ])
    table = _create_table(
        tmp_path,
        "scalar_mv",
        pa_schema,
        options={"sorted-index.records-per-file": "3"},
    )
    t1 = datetime.datetime(2026, 1, 1, 12, 0, 0)
    t2 = datetime.datetime(2026, 6, 15, 8, 30, 0, 123456)
    batch = pa.Table.from_pydict(
        {
            "id": [0, 1, 2, 3, 4, 5],
            "labels": [
                ["alpha", "beta", "alpha"],
                ["beta", "gamma", None],
                [],
                None,
                ["delta", "alpha"],
                ["gamma", "delta", "beta"],
            ],
            "nums": [
                [10, 20],
                [20, 30],
                [],
                None,
                [10, 30, 40],
                [40],
            ],
            "amounts": [
                [Decimal("1.25"), Decimal("2.50")],
                [Decimal("2.50")],
                None,
                [],
                [Decimal("9.99"), Decimal("1.25")],
                [Decimal("0.00")],
            ],
            "blobs": [
                [b"\x01\x02", b"\xff"],
                [b"\xff"],
                [],
                None,
                [b"\x01\x02", b"\x10\x20"],
                [b"\x10\x20"],
            ],
            "times": [
                [t1],
                [t1, t2],
                [],
                None,
                [t2],
                [t1],
            ],
        },
        schema=pa_schema,
    )
    _write_batch(table, batch)

    assert create_global_index(table, "labels", "multivalue") >= 2
    assert create_global_index(table, "nums", "multivalue") >= 1
    assert create_global_index(table, "amounts", "multivalue") >= 1
    assert create_global_index(table, "blobs", "multivalue") >= 1
    assert create_global_index(table, "times", "multivalue") >= 1

    # Re-running build on already-indexed rows is a no-op.
    assert create_global_index(table, "labels", "multivalue") == 0

    pb = table.new_read_builder().new_predicate_builder()
    predicates = [
        (pb.array_contains("labels", "alpha"), [0, 4]),
        (pb.array_contains("labels", "missing"), []),
        (pb.array_contains("labels", None), []),
        (pb.arrays_overlap("labels", ["gamma", "alpha"]), [0, 1, 4, 5]),
        (pb.arrays_overlap("labels", [None, "delta"]), [4, 5]),
        (pb.arrays_overlap("labels", [None]), []),
        (pb.arrays_overlap("labels", []), []),
        (pb.array_contains_all("labels", ["beta", "gamma"]), [1, 5]),
        (pb.array_contains_all("labels", ["alpha", "beta", "alpha"]), [0]),
        (pb.array_contains_all("labels", ["alpha", "gamma"]), []),
        (pb.array_contains_all("labels", ["alpha", None]), []),
        # Empty array_contains_all matches every non-null array (including []).
        (pb.array_contains_all("labels", []), [0, 1, 2, 4, 5]),
        (pb.array_contains("nums", 30), [1, 4]),
        (pb.array_contains_all("nums", [10, 40]), [4]),
        (pb.array_contains("amounts", Decimal("1.25")), [0, 4]),
        # Rounding decimal literal must decline index lookup and stay exact.
        (pb.array_contains("amounts", Decimal("1.251")), []),
        (pb.array_contains("blobs", b"\x01\x02"), [0, 4]),
        (pb.arrays_overlap("blobs", [b"\xff", b"\x10\x20"]), [0, 1, 4, 5]),
        (pb.array_contains("times", t2), [1, 4]),
    ]
    for predicate, expected in predicates:
        assert _query_ids(table, predicate, global_index_enabled=True) == expected
        assert _query_ids(table, predicate, global_index_enabled=False) == expected

    # Verify global index actually prunes into IndexedSplit with exact row_ranges.
    splits = _plan_splits(table, pb.array_contains("labels", "alpha"))
    assert len(splits) == 1
    assert isinstance(splits[0], IndexedSplit)
    assert splits[0].row_ranges() == [Range(0, 0), Range(4, 4)]

    # Verify drop + rebuild works cleanly.
    dropped = drop_global_index(table, "labels", "multivalue")
    assert dropped >= 2
    assert _query_ids(table, pb.array_contains("labels", "alpha"), global_index_enabled=True) == [0, 4]


def test_array_row_multivalue_build_and_read(tmp_path):
    tag_struct = pa.struct([
        pa.field("tag_id", pa.int64()),
        pa.field("tag_key", pa.string()),
        pa.field("score", pa.float64()),
        pa.field("amount", pa.decimal128(10, 2)),
        pa.field("payload", pa.binary()),
        pa.field("ts", pa.timestamp("us")),
        pa.field("note", pa.string()),
    ])
    pa_schema = pa.schema([
        pa.field("id", pa.int64()),
        pa.field("category", pa.string()),
        pa.field("tags", pa.list_(tag_struct)),
    ])
    table = _create_table(
        tmp_path,
        "array_row_mv",
        pa_schema,
        options={
            "fields.tags.index-options": '{"fields":"tag_id,tag_key,score,amount,payload,ts"}',
            "sorted-index.records-per-file": "4",
        },
    )

    t1 = datetime.datetime(2026, 3, 1, 10, 0, 0)
    t2 = datetime.datetime(2026, 3, 2, 11, 30, 0, 500000)
    batch = pa.Table.from_pydict(
        {
            "id": [0, 1, 2, 3, 4, 5],
            "category": ["cat_a", "cat_b", "cat_a", "cat_b", "cat_a", "cat_c"],
            "tags": [
                [
                    {"tag_id": 100, "tag_key": "env", "score": 1.5, "amount": Decimal("10.25"),
                     "payload": b"\xaa", "ts": t1, "note": "n0"},
                    {"tag_id": 200, "tag_key": "tier", "score": 2.5, "amount": Decimal("20.00"),
                     "payload": b"\xbb", "ts": t2, "note": "n0b"},
                ],
                [
                    {"tag_id": 200, "tag_key": "env", "score": 2.5, "amount": Decimal("10.25"),
                     "payload": b"\xbb", "ts": t1, "note": "n1"},
                    None,
                    {"tag_id": None, "tag_key": "region", "score": None, "amount": None,
                     "payload": None, "ts": None, "note": "n1_null"},
                ],
                [],
                None,
                [
                    {"tag_id": 100, "tag_key": "region", "score": 3.5, "amount": Decimal("99.99"),
                     "payload": b"\xcc", "ts": t2, "note": "n4"},
                    {"tag_id": 300, "tag_key": "env", "score": 1.5, "amount": Decimal("10.25"),
                     "payload": b"\xaa", "ts": t1, "note": "n4b"},
                ],
                [
                    {"tag_id": 300, "tag_key": "tier", "score": 9.0, "amount": Decimal("0.50"),
                     "payload": b"\xdd", "ts": t2, "note": "n5"},
                ],
            ],
        },
        schema=pa_schema,
    )
    _write_batch(table, batch)

    added_mv = create_global_index(table, "tags", "multivalue")
    assert added_mv >= 2
    added_bm = create_global_index(table, "category", "bitmap")
    assert added_bm >= 1

    # Verify manifest index_meta stores MultiValueIndexFileMeta with sorted child field IDs.
    tags_field = table.field_dict["tags"]
    expected_child_ids = tuple(sorted(
        f.id for f in tags_field.type.element.fields if f.name != "note"
    ))
    snapshot = table.snapshot_manager().get_latest_snapshot()
    entries = IndexFileHandler(table).scan(
        snapshot, lambda e: e.index_file.index_type == "multivalue"
    )
    assert len(entries) == added_mv
    for entry in entries:
        mv_meta = MultiValueIndexFileMeta.deserialize(entry.index_file.global_index_meta.index_meta)
        assert mv_meta.indexed_child_field_ids == expected_child_ids
        bounds = SortedIndexFileMeta.deserialize(mv_meta.bounds)
        assert bounds.first_key is not None
        assert bounds.last_key is not None
        assert bounds.first_key <= bounds.last_key
        assert not bounds.has_nulls

    pb = table.new_read_builder().new_predicate_builder()
    cases = [
        (pb.array_contains("tags.tag_id", 100), [0, 4]),
        (pb.array_contains("tags.tag_id", 999), []),
        (pb.array_contains("tags.tag_id", None), []),
        (pb.arrays_overlap("tags.tag_id", [100, 300]), [0, 4, 5]),
        (pb.arrays_overlap("tags.tag_id", [None, 200]), [0, 1]),
        (pb.arrays_overlap("tags.tag_id", []), []),
        (pb.array_contains_all("tags.tag_id", [100, 200]), [0]),
        (pb.array_contains_all("tags.tag_id", [100, 300]), [4]),
        (pb.array_contains_all("tags.tag_id", [200, 300]), []),
        (pb.array_contains_all("tags.tag_id", [100, None]), []),
        (pb.array_contains_all("tags.tag_id", []), [0, 1, 2, 4, 5]),
        (pb.array_contains("tags.tag_key", "env"), [0, 1, 4]),
        (pb.array_contains("tags.tag_key", "region"), [1, 4]),
        (pb.array_contains_all("tags.tag_key", ["env", "tier"]), [0]),
        (pb.array_contains("tags.score", 2.5), [0, 1]),
        (pb.array_contains("tags.amount", Decimal("10.25")), [0, 1, 4]),
        # Rounding decimal literal declines index lookup and stays exact.
        (pb.array_contains("tags.amount", Decimal("10.255")), []),
        (pb.array_contains("tags.payload", b"\xaa"), [0, 4]),
        (pb.array_contains("tags.ts", t2), [0, 4, 5]),
        # Unindexed child field ('note') must fall back cleanly to exact row filtering.
        (pb.array_contains("tags.note", "n1_null"), [1]),
        # Compound AND/OR with indexed and unindexed fields.
        (
            pb.and_predicates([
                pb.array_contains("tags.tag_id", 100),
                pb.array_contains("tags.tag_key", "env"),
            ]),
            [0, 4],
        ),
        (
            pb.and_predicates([
                pb.array_contains("tags.tag_id", 200),
                pb.equal("category", "cat_b"),
            ]),
            [1],
        ),
        (
            pb.or_predicates([
                pb.array_contains("tags.tag_id", 100),
                pb.array_contains("tags.tag_key", "tier"),
            ]),
            [0, 4, 5],
        ),
        (
            pb.and_predicates([
                pb.array_contains("tags.tag_id", 100),
                pb.array_contains("tags.note", "n4"),
            ]),
            [4],
        ),
    ]
    for predicate, expected in cases:
        assert _query_ids(table, predicate, global_index_enabled=True) == expected
        assert _query_ids(table, predicate, global_index_enabled=False) == expected

    # Verify global index pruning produces exact IndexedSplit for indexed child field.
    splits = _plan_splits(table, pb.array_contains("tags.tag_id", 100))
    assert len(splits) == 1
    assert isinstance(splits[0], IndexedSplit)
    assert splits[0].row_ranges() == [Range(0, 0), Range(4, 4)]

    # Verify scanner returns None for unindexed child field ('note').
    with DataEvolutionGlobalIndexScanner.create(
        table, predicate=pb.array_contains("tags.note", "n1_null")
    ) as scanner:
        assert scanner is not None
        assert scanner.scan(pb.array_contains("tags.note", "n1_null")) is None


def test_array_row_mixed_child_coverage_across_shards(tmp_path):
    """Shard 1 indexes only tag_id; Shard 2 indexes tag_id and tag_key.

    Querying tags.tag_key must prune Shard 2 via index and keep Shard 1 in
    unindexed_ranges so matching rows in Shard 1 are never dropped.
    """
    tag_struct = pa.struct([
        pa.field("tag_id", pa.int64()),
        pa.field("tag_key", pa.string()),
    ])
    pa_schema = pa.schema([
        pa.field("id", pa.int64()),
        pa.field("tags", pa.list_(tag_struct)),
    ])
    table = _create_table(tmp_path, "mixed_child_cov", pa_schema)

    # Shard 1: row IDs [0, 2]
    _write_batch(
        table,
        pa.Table.from_pydict(
            {
                "id": [0, 1, 2],
                "tags": [
                    [{"tag_id": 10, "tag_key": "prod"}],
                    [{"tag_id": 20, "tag_key": "dev"}],
                    [{"tag_id": 30, "tag_key": "prod"}],
                ],
            },
            schema=pa_schema,
        ),
    )
    assert create_global_index(table, "tags", "multivalue", options={"fields": "tag_id"}) == 1

    # Shard 2: row IDs [3, 5]
    _write_batch(
        table,
        pa.Table.from_pydict(
            {
                "id": [3, 4, 5],
                "tags": [
                    [{"tag_id": 10, "tag_key": "dev"}],
                    [{"tag_id": 40, "tag_key": "prod"}],
                    [{"tag_id": 50, "tag_key": "staging"}],
                ],
            },
            schema=pa_schema,
        ),
    )
    assert create_global_index(
        table, "tags", "multivalue", options={"fields": "tag_id,tag_key"}
    ) == 1

    pb = table.new_read_builder().new_predicate_builder()

    # tag_id is covered across both shards [0, 5].
    pred_id = pb.array_contains("tags.tag_id", 10)
    with DataEvolutionGlobalIndexScanner.create(table, predicate=pred_id) as scanner:
        evaluation = scanner.scan_with_coverage(pred_id)
        assert evaluation is not None
        assert list(evaluation.result.results()) == [0, 3]
        assert scanner.unindexed_ranges(
            pred_id,
            search_mode=GlobalIndexSearchMode.FULL,
            contributing_field_ids=evaluation.contributing_field_ids,
        ) == []
    assert _query_ids(table, pred_id, global_index_enabled=True) == [0, 3]

    # tag_key is only covered on Shard 2 [3, 5]; Shard 1 [0, 2] must remain unindexed.
    pred_key = pb.array_contains("tags.tag_key", "prod")
    with DataEvolutionGlobalIndexScanner.create(table, predicate=pred_key) as scanner:
        evaluation = scanner.scan_with_coverage(pred_key)
        assert evaluation is not None
        assert list(evaluation.result.results()) == [4]
        assert scanner.unindexed_ranges(
            pred_key,
            search_mode=GlobalIndexSearchMode.FULL,
            contributing_field_ids=evaluation.contributing_field_ids,
        ) == [Range(0, 2)]

    # End-to-end query must return matching rows from BOTH Shard 1 (0, 2) and Shard 2 (4).
    assert _query_ids(table, pred_key, global_index_enabled=True) == [0, 2, 4]
    assert _query_ids(table, pred_key, global_index_enabled=False) == [0, 2, 4]


def test_multivalue_all_null_and_empty_shard(tmp_path):
    tag_struct = pa.struct([pa.field("tag_id", pa.int64())])
    pa_schema = pa.schema([
        pa.field("id", pa.int64()),
        pa.field("labels", pa.list_(pa.string())),
        pa.field("tags", pa.list_(tag_struct)),
    ])
    table = _create_table(
        tmp_path,
        "empty_mv",
        pa_schema,
        options={"fields.tags.index-options": '{"fields":"tag_id"}'},
    )
    _write_batch(
        table,
        pa.Table.from_pydict(
            {
                "id": [0, 1, 2],
                "labels": [None, [], [None]],
                "tags": [None, [], [None, {"tag_id": None}]],
            },
            schema=pa_schema,
        ),
    )

    assert create_global_index(table, "labels", "multivalue") == 1
    assert create_global_index(table, "tags", "multivalue") == 1
    assert create_global_index(table, "tags", "multivalue") == 0

    pb = table.new_read_builder().new_predicate_builder()
    assert _query_ids(table, pb.array_contains("labels", "x"), global_index_enabled=True) == []
    assert _query_ids(table, pb.array_contains("tags.tag_id", 1), global_index_enabled=True) == []


def test_multivalue_partitioned_table(tmp_path):
    tag_struct = pa.struct([
        pa.field("tag_id", pa.int64()),
        pa.field("tag_key", pa.string()),
    ])
    pa_schema = pa.schema([
        pa.field("id", pa.int64()),
        pa.field("dt", pa.string()),
        pa.field("tags", pa.list_(tag_struct)),
    ])
    table = _create_table(
        tmp_path,
        "part_mv",
        pa_schema,
        options={"fields.tags.index-options": '{"fields":"tag_id,tag_key"}'},
        partition_keys=["dt"],
    )
    _write_batch(
        table,
        pa.Table.from_pydict(
            {
                "id": [0, 1, 2, 3],
                "dt": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
                "tags": [
                    [{"tag_id": 10, "tag_key": "a"}],
                    [{"tag_id": 20, "tag_key": "b"}],
                    [{"tag_id": 10, "tag_key": "c"}],
                    [{"tag_id": 30, "tag_key": "a"}],
                ],
            },
            schema=pa_schema,
        ),
    )

    # Index only partition 2026-01-01 first.
    assert create_global_index(
        table, "tags", "multivalue", partitions={"dt": "2026-01-01"}
    ) == 1

    pb = table.new_read_builder().new_predicate_builder()
    # Query across all partitions still finds matches in unindexed partition 2026-01-02.
    assert _query_ids(table, pb.array_contains("tags.tag_id", 10), global_index_enabled=True) == [0, 2]
    assert _query_ids(
        table,
        pb.and_predicates([pb.equal("dt", "2026-01-01"), pb.array_contains("tags.tag_id", 10)]),
        global_index_enabled=True,
    ) == [0]

    # Index remaining partition.
    assert create_global_index(table, "tags", "multivalue") == 1
    assert _query_ids(table, pb.array_contains("tags.tag_key", "a"), global_index_enabled=True) == [0, 3]


def test_multivalue_validation_errors(tmp_path):
    nested_struct = pa.struct([
        pa.field("tag_id", pa.int64()),
        pa.field("nested", pa.list_(pa.int64())),
    ])
    pa_schema = pa.schema([
        pa.field("id", pa.int64()),
        pa.field("tags", pa.list_(nested_struct)),
    ])
    table = _create_table(tmp_path, "invalid_mv", pa_schema)

    with pytest.raises(ValueError, match="requires an ARRAY column"):
        create_global_index(table, "id", "multivalue")
    with pytest.raises(ValueError, match="must select fields for ARRAY<ROW>"):
        create_global_index(table, "tags", "multivalue")
    with pytest.raises(ValueError, match="Unknown multivalue field"):
        create_global_index(table, "tags", "multivalue", options={"fields": "missing"})
    with pytest.raises(ValueError, match="Duplicate multivalue field"):
        create_global_index(table, "tags", "multivalue", options={"fields": "tag_id,tag_id"})
    with pytest.raises(ValueError, match="Unsupported multivalue field"):
        create_global_index(table, "tags", "multivalue", options={"fields": "nested"})
    with pytest.raises(ValueError, match="compression=none"):
        _write_batch(
            table,
            pa.Table.from_pydict(
                {"id": [0], "tags": [[{"tag_id": 1, "nested": [1]}]]},
                schema=pa_schema,
            ),
        )
        create_global_index(
            table,
            "tags",
            "multivalue",
            options={"fields": "tag_id", "multivalue-index.compression": "zstd"},
        )


def test_array_row_predicate_builder_validation():
    row_type = RowType(
        True,
        [
            DataField(101, "tag_id", AtomicType("BIGINT")),
            DataField(102, "nested", ArrayType(True, AtomicType("INT"))),
        ],
    )
    fields = [
        DataField(0, "id", AtomicType("BIGINT")),
        DataField(1, "tags", ArrayType(True, row_type)),
        DataField(2, "labels", ArrayType(True, AtomicType("STRING"))),
    ]
    pb = PredicateBuilder(fields)

    pred = pb.array_contains("tags.tag_id", 42)
    assert pred.field == "tags"
    assert pred.index == 1
    assert pred.literals.child_field.id == 101

    with pytest.raises(ValueError, match="Unknown array child"):
        pb.array_contains("tags.missing", 1)
    with pytest.raises(ValueError, match="Unknown array child"):
        pb.array_contains("tags.nested.deep", 1)
    with pytest.raises(ValueError, match="Unsupported ARRAY element type"):
        pb.array_contains("tags.nested", 1)
    with pytest.raises(ValueError, match="Expected ARRAY<ROW>"):
        pb.array_contains("labels.sub", "a")
    with pytest.raises(ValueError, match="Expected ARRAY<ROW>"):
        pb.array_contains("id.sub", 1)


def test_multivalue_timestamp_nanosecond_precision(tmp_path):
    """Sub-microsecond timestamps in ARRAY<TIMESTAMP(9)> and ARRAY<ROW<stamp: TIMESTAMP(9)>>."""
    ts_type = pa.timestamp("ns")
    tag_struct = pa.struct([pa.field("stamp", ts_type)])
    pa_schema = pa.schema([
        pa.field("id", pa.int64()),
        pa.field("stamps", pa.list_(ts_type)),
        pa.field("tags", pa.list_(tag_struct)),
    ])
    table = _create_table(
        tmp_path,
        "ts9_mv",
        pa_schema,
        options={"fields.tags.index-options": '{"fields":"stamp"}'},
    )
    t100 = pa.scalar(100, type=ts_type)
    t200 = pa.scalar(200, type=ts_type)
    batch = pa.Table.from_arrays(
        [
            pa.array([0, 1, 2], type=pa.int64()),
            pa.array([[100], [200], [100, 200]], type=pa.list_(ts_type)),
            pa.array(
                [[{"stamp": 100}], [{"stamp": 200}], [{"stamp": 100}, {"stamp": 200}]],
                type=pa.list_(tag_struct),
            ),
        ],
        schema=pa_schema,
    )
    _write_batch(table, batch)

    assert create_global_index(table, "stamps", "multivalue") == 1
    assert create_global_index(table, "tags", "multivalue") == 1

    pb = table.new_read_builder().new_predicate_builder()
    for pred, expected in [
        (pb.array_contains("stamps", t100), [0, 2]),
        (pb.array_contains("stamps", t200), [1, 2]),
        (pb.array_contains_all("stamps", [t100, t200]), [2]),
        (pb.array_contains("tags.stamp", t100), [0, 2]),
        (pb.array_contains("tags.stamp", t200), [1, 2]),
        (pb.array_contains_all("tags.stamp", [t100, t200]), [2]),
    ]:
        assert _query_ids(table, pred, global_index_enabled=True) == expected
        assert _query_ids(table, pred, global_index_enabled=False) == expected
        splits = _plan_splits(table, pred)
        assert len(splits) == 1
        assert isinstance(splits[0], IndexedSplit)
