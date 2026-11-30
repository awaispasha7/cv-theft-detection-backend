from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from core.types import BBox


@dataclass
class PickRecord:
    record_id: int
    person_id: str
    camera_id: str
    shelf_id: str | None
    ts_ms: int  # when the item was taken
    kind: str  # "known" (a detected product) | "unknown" (the shelf changed)
    class_id: int | None = None
    product_key: str | None = None  # "<camera>:<track_id>"
    origin: BBox | None = None  # where on the shelf it came from
    change_id: int | None = None  # first shelf change of this pick
    status: str = "open"  # open | returned | checked_out | exited | expired
    closed_ts_ms: int | None = None
    concealed: bool = False
    concealed_where: str | None = None
    change_ids: list[int] = field(default_factory=list)  # every shelf change that is this pick


class PickLedger:
    """Everything people picked. A record is only closed by return / checkout / exit / ttl, never by
    the product going out of view. Each change is passed to `sink(row)` for the caller to store."""

    def __init__(self, sink: Callable[[dict[str, Any]], None] | None = None):
        self._sink = sink
        self._records: dict[int, PickRecord] = {}
        self._open: dict[int, PickRecord] = {}
        self._by_person: dict[str, dict[int, PickRecord]] = {}
        self._next = 1

    def add(self, person_id: str, camera_id: str, shelf_id: str | None, ts_ms: int, kind: str,
            **fields: Any) -> PickRecord:
        r = PickRecord(self._next, person_id, camera_id, shelf_id, ts_ms, kind, **fields)
        if r.change_id is not None and not r.change_ids:
            r.change_ids = [r.change_id]
        self._next += 1
        self._records[r.record_id] = self._open[r.record_id] = r
        self._by_person.setdefault(person_id, {})[r.record_id] = r
        self._emit("add", r, ts_ms)
        return r

    def get(self, record_id: int) -> PickRecord | None:
        return self._records.get(record_id)

    def close(self, record_id: int, status: str, ts_ms: int) -> PickRecord | None:
        r = self._open.pop(record_id, None)
        if r is None:
            return None
        r.status, r.closed_ts_ms = status, ts_ms
        self._emit("close", r, ts_ms)
        return r

    def mark_concealed(self, record_id: int, where: str, ts_ms: int) -> None:
        r = self._records[record_id]
        r.concealed, r.concealed_where = True, where
        self._emit("conceal", r, ts_ms)

    def add_change(self, record_id: int, change_id: int, ts_ms: int) -> None:
        r = self._records[record_id]
        r.change_ids.append(change_id)
        if r.change_id is None:
            r.change_id = change_id
        self._emit("change", r, ts_ms)

    def move(self, old_person_id: str, new_person_id: str, ts_ms: int) -> None:
        moved = self._by_person.pop(old_person_id, None)
        if not moved:
            return
        mine = self._by_person.setdefault(new_person_id, {})
        for r in moved.values():
            r.person_id = new_person_id
            mine[r.record_id] = r
            self._emit("move", r, ts_ms, from_person_id=old_person_id)
        self._by_person[new_person_id] = dict(sorted(mine.items()))

    def records(self, person_id: str) -> list[PickRecord]:
        return list(self._by_person.get(person_id, {}).values())

    def open_records(self, person_id: str | None = None) -> list[PickRecord]:
        """Open records of one person, or of everybody."""
        if person_id is None:
            return list(self._open.values())
        return [r for r in self._by_person.get(person_id, {}).values() if r.status == "open"]

    def all(self) -> list[PickRecord]:
        return list(self._records.values())

    def expire(self, ts_ms: int, ttl_ms: float) -> list[PickRecord]:
        """Close open records older than `ttl_ms` as "expired"; forget closed ones older than that."""
        out = [r for r in list(self._open.values()) if ts_ms - r.ts_ms > ttl_ms and self.close(r.record_id, "expired", ts_ms)]
        for r in [r for r in self._records.values() if r.status != "open" and ts_ms - r.closed_ts_ms > ttl_ms]:
            del self._records[r.record_id]
            mine = self._by_person[r.person_id]
            del mine[r.record_id]
            if not mine:
                del self._by_person[r.person_id]
        return out

    def _emit(self, action: str, r: PickRecord, ts_ms: int, **extra: Any) -> None:
        if self._sink is None:
            return
        row = asdict(r)
        row["pick_ts_ms"] = row.pop("ts_ms")  # `ts_ms` of the row = when this change happened
        if r.origin is not None:
            row["origin"] = [r.origin.x1, r.origin.y1, r.origin.x2, r.origin.y2]
        self._sink({"ts_ms": ts_ms, "action": action, **row, **extra})
