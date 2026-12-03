"""Tests for bitemporal reasoning and temporal status evaluation."""

from datetime import datetime, timezone

from memorymesh.models import (
    Claim,
    MemoryNode,
    MemoryStatus,
    Provenance,
    SourceType,
    TemporalRecord,
    TemporalStatus,
)
from memorymesh.temporal import (
    build_timeline,
    clamp_superseded_window,
    evaluate_temporal_status,
    intervals_overlap,
    is_chronologically_newer,
)


def _sample_memory(valid_from=None, valid_to=None, status=MemoryStatus.ACTIVE) -> MemoryNode:
    return MemoryNode(
        content="Server A uses Python 3.10.",
        claim=Claim(subject="Server A", attribute="python_version", value="Python 3.10"),
        temporal=TemporalRecord(
            valid_from=valid_from,
            valid_to=valid_to,
            valid_time_explicit=valid_from is not None,
        ),
        provenance=Provenance(
            original_statement="Server A uses Python 3.10.",
            source_id="audit:1",
            source_type=SourceType.SYSTEM_AUDIT,
        ),
        status=status,
    )


def test_missing_dates_are_never_invented():
    mem = _sample_memory(valid_from=None, valid_to=None)
    assert mem.temporal.valid_from is None
    assert mem.temporal.valid_to is None
    assert mem.temporal.valid_time_explicit is False
    assert evaluate_temporal_status(mem) == TemporalStatus.CURRENT


def test_as_of_point_in_time_evaluation():
    t1 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 3, 1, tzinfo=timezone.utc)
    mem = _sample_memory(valid_from=t1)
    assert evaluate_temporal_status(mem, as_of=datetime(2024, 6, 1, tzinfo=timezone.utc)) == TemporalStatus.FUTURE
    assert evaluate_temporal_status(mem, as_of=datetime(2025, 6, 1, tzinfo=timezone.utc)) == TemporalStatus.CURRENT

    clamp_superseded_window(mem, superseded_by_id="mem_new", superseded_at=t2, incoming_valid_from=t2)
    assert mem.status == MemoryStatus.HISTORICAL
    assert mem.temporal.superseded_by == "mem_new"
    assert evaluate_temporal_status(mem, as_of=datetime(2025, 6, 1, tzinfo=timezone.utc)) == TemporalStatus.CURRENT
    assert evaluate_temporal_status(mem, as_of=datetime(2026, 4, 1, tzinfo=timezone.utc)) == TemporalStatus.HISTORICAL


def test_interval_overlap_and_chronology():
    a = TemporalRecord(
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        valid_to=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )
    b = TemporalRecord(valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc))
    c = TemporalRecord(valid_from=datetime(2024, 6, 1, tzinfo=timezone.utc))

    assert intervals_overlap(a, b) is False
    assert intervals_overlap(a, c) is True
    assert is_chronologically_newer(b, a) is True
    assert is_chronologically_newer(a, b) is False


def test_build_timeline_preserves_order():
    m1 = _sample_memory(valid_from=datetime(2026, 1, 1, tzinfo=timezone.utc))
    m2 = _sample_memory(valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc))
    tl = build_timeline([m1, m2])
    assert tl[0]["memory_id"] == m2.id
    assert tl[1]["memory_id"] == m1.id
