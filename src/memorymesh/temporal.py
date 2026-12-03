"""Bitemporal reasoning system for MemoryMesh.

Tracks:
- Valid time (`valid_from`, `valid_to`) — when information was true in reality.
- Transaction time (`recorded_at`, `superseded_at`, `superseded_by`) — when the
  system recorded or superseded that memory.

Crucial invariant: Never invent `valid_from` or `valid_to` dates that were not
explicitly provided by the user or source.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Optional

from memorymesh.models import (
    MemoryNode,
    MemoryStatus,
    TemporalRecord,
    TemporalStatus,
)


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def evaluate_temporal_status(
    memory: MemoryNode, as_of: Optional[datetime] = None
) -> TemporalStatus:
    """Evaluate a memory's temporal status at a specific point in time."""
    if memory.status == MemoryStatus.REJECTED:
        return TemporalStatus.EXPIRED

    ref = ensure_utc(as_of) if as_of is not None else datetime.now(timezone.utc)
    valid_from = (
        ensure_utc(memory.temporal.valid_from)
        if memory.temporal.valid_from is not None
        else None
    )
    valid_to = (
        ensure_utc(memory.temporal.valid_to)
        if memory.temporal.valid_to is not None
        else None
    )

    # Check explicit valid_from / valid_to window first
    if valid_from is not None and ref < valid_from:
        return TemporalStatus.FUTURE

    if valid_to is not None and ref >= valid_to:
        if memory.status == MemoryStatus.HISTORICAL or memory.temporal.superseded_by:
            return TemporalStatus.HISTORICAL
        return TemporalStatus.EXPIRED

    # If point-in-time query is prior to when it was superseded and within valid_from..superseded_at
    if memory.temporal.superseded_at is not None:
        sup_at = ensure_utc(memory.temporal.superseded_at)
        if as_of is not None and ref < sup_at:
            # If valid_from wasn't specified, use recorded_at as lower bound for historical as_of check
            rec_at = ensure_utc(memory.temporal.recorded_at)
            lower = valid_from if valid_from is not None else rec_at
            if ref >= lower:
                return TemporalStatus.CURRENT
        elif ref >= sup_at:
            return TemporalStatus.HISTORICAL

    if memory.status == MemoryStatus.HISTORICAL:
        return TemporalStatus.HISTORICAL

    return TemporalStatus.CURRENT


def is_valid_at(memory: MemoryNode, as_of: Optional[datetime] = None) -> bool:
    """Return True if the memory is temporally current/valid at `as_of`."""
    if memory.status == MemoryStatus.REJECTED:
        return False
    return evaluate_temporal_status(memory, as_of) == TemporalStatus.CURRENT


def effective_start(record: TemporalRecord) -> Optional[datetime]:
    """Return explicit valid_from if present; otherwise None (never invent a date)."""
    return ensure_utc(record.valid_from) if record.valid_from is not None else None


def effective_end(record: TemporalRecord) -> Optional[datetime]:
    """Return valid_to if explicitly set (or superseded_at when closed by replacement)."""
    if record.valid_to is not None:
        return ensure_utc(record.valid_to)
    return None


def intervals_overlap(a: TemporalRecord, b: TemporalRecord) -> bool:
    """Return True if two bitemporal valid-time intervals overlap.

    When `valid_from` or `valid_to` is omitted (None), the interval is treated as
    open-ended on that side unless bounded by `valid_to`.
    """
    a_start = effective_start(a)
    b_start = effective_start(b)
    a_end = effective_end(a)
    b_end = effective_end(b)

    if a_end is not None and b_start is not None and a_end <= b_start:
        return False
    if b_end is not None and a_start is not None and b_end <= a_start:
        return False
    return True


def is_chronologically_newer(incoming: TemporalRecord, existing: TemporalRecord) -> Optional[bool]:
    """Compare incoming vs existing validity/source chronology.

    Returns:
        True if incoming is strictly newer, False if incoming is strictly older
        (out-of-order / historical arrival), or None if timestamps do not
        establish a strict temporal ordering.
    """
    inc_start = effective_start(incoming)
    ext_start = effective_start(existing)

    if inc_start is not None and ext_start is not None:
        if inc_start > ext_start:
            return True
        if inc_start < ext_start:
            return False
        return None

    # If existing has an explicit valid_to and incoming starts at/after it -> newer
    if existing.valid_to is not None and inc_start is not None:
        if inc_start >= ensure_utc(existing.valid_to):
            return True

    # If incoming has an explicit valid_to that ended before existing started -> older
    if incoming.valid_to is not None and ext_start is not None:
        if ensure_utc(incoming.valid_to) <= ext_start:
            return False

    return None


def clamp_superseded_window(
    existing: MemoryNode,
    superseded_by_id: str,
    superseded_at: datetime,
    incoming_valid_from: Optional[datetime] = None,
) -> MemoryNode:
    """Preserve an outdated memory as historical and link it to its replacement."""
    sup_ts = ensure_utc(superseded_at)
    existing.temporal.superseded_at = sup_ts
    existing.temporal.superseded_by = superseded_by_id
    existing.temporal.temporal_status = TemporalStatus.HISTORICAL
    existing.status = MemoryStatus.HISTORICAL

    # Only set valid_to if an explicit boundary (incoming_valid_from) was provided
    if incoming_valid_from is not None:
        bound = ensure_utc(incoming_valid_from)
        if existing.temporal.valid_from is not None:
            start = ensure_utc(existing.temporal.valid_from)
            bound = bound if bound >= start else start
        if existing.temporal.valid_to is None or ensure_utc(existing.temporal.valid_to) > bound:
            existing.temporal.valid_to = bound

    return existing


def describe_temporal_overlap(a: TemporalRecord, b: TemporalRecord) -> str:
    """Return a human-readable explanation of how two temporal records relate."""
    a_from = ensure_utc(a.valid_from).date().isoformat() if a.valid_from else "unspecified"
    a_to = ensure_utc(a.valid_to).date().isoformat() if a.valid_to else "present/open"
    b_from = ensure_utc(b.valid_from).date().isoformat() if b.valid_from else "unspecified"
    b_to = ensure_utc(b.valid_to).date().isoformat() if b.valid_to else "present/open"

    overlap = intervals_overlap(a, b)
    rel = "Overlapping valid-time windows" if overlap else "Disjoint valid-time windows"
    return (
        f"{rel}: existing=[{b_from} -> {b_to}] (recorded {ensure_utc(b.recorded_at).isoformat()}), "
        f"incoming=[{a_from} -> {a_to}] (recorded {ensure_utc(a.recorded_at).isoformat()})."
    )


def build_timeline(memories: Iterable[MemoryNode]) -> list[dict[str, object]]:
    """Construct a chronological timeline sorted by valid_from (if known) then recorded_at."""
    sorted_memories = sorted(
        memories,
        key=lambda m: (
            ensure_utc(m.temporal.valid_from)
            if m.temporal.valid_from is not None
            else ensure_utc(m.temporal.recorded_at),
            ensure_utc(m.temporal.recorded_at),
        ),
    )

    timeline: list[dict[str, object]] = []
    for mem in sorted_memories:
        t_status = evaluate_temporal_status(mem)
        timeline.append(
            {
                "memory_id": mem.id,
                "content": mem.content,
                "subject": mem.claim.subject,
                "attribute": mem.claim.attribute,
                "value": mem.claim.value,
                "status": mem.status.value,
                "temporal_status": t_status.value,
                "valid_from": (
                    ensure_utc(mem.temporal.valid_from).isoformat()
                    if mem.temporal.valid_from is not None
                    else None
                ),
                "valid_to": (
                    ensure_utc(mem.temporal.valid_to).isoformat()
                    if mem.temporal.valid_to is not None
                    else None
                ),
                "recorded_at": ensure_utc(mem.temporal.recorded_at).isoformat(),
                "superseded_at": (
                    ensure_utc(mem.temporal.superseded_at).isoformat()
                    if mem.temporal.superseded_at is not None
                    else None
                ),
                "superseded_by": mem.temporal.superseded_by,
                "source_id": mem.provenance.source_id,
                "source_type": mem.provenance.source_type.value,
                "confidence": round(mem.confidence, 3),
                "context": mem.context.attributes,
            }
        )
    return timeline
