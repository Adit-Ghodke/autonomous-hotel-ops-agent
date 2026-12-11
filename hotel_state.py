"""Authoritative hotel state, stale-snapshot merge, room scoring engine, queues, and validators."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

ROOM_TYPE_RANK: dict[str, int] = {"single": 1, "double": 2, "family": 3}
TOPIC_WHITELIST: tuple[str, ...] = (
    "room_problem",
    "noise",
    "late_arrival",
    "early_checkin",
    "refund",
    "lost_property",
    "safety",
    "question",
)
VALID_FLOORS = (1, 2, 3, 4)
ALL_ROOMS: tuple[str, ...] = tuple(
    f"{floor}0{idx}" for floor in VALID_FLOORS for idx in range(1, 6)
)

CLEAN_DURATION_HOTEL_MIN = 30.0
CLEAN_DEADLINE_HOTEL_MIN = 240.0  # 4 hotel hours
REPAIR_DURATION_HOTEL_MIN = 45.0
REPAIR_DEADLINE_HOTEL_MIN = 120.0  # 2 hotel hours
ARRIVAL_WAIT_LIMIT_HOTEL_MIN = 30.0
MSG_NORMAL_DEADLINE_HOTEL_MIN = 120.0  # 2 hotel hours
MSG_SAFETY_DEADLINE_HOTEL_MIN = 30.0  # 30 hotel minutes
MAX_ACTIVE_CLEANERS = 2
MAX_ACTIVE_REPAIRERS = 1

_CANONICAL_DATE = datetime(2000, 1, 1)


def normalize_room_id(room: Any) -> str:
    """Normalize room number to canonical 3-char string e.g. '203'."""
    return str(room).strip()


def normalize_room_type(raw_type: Any) -> str:
    """Normalize room type aliases into single | double | family."""
    s = str(raw_type or "single").strip().lower()
    if s in ("single", "1", "solo", "standard_single"):
        return "single"
    if s in ("double", "twin", "queen", "king", "2", "standard_double", "double_bed"):
        return "double"
    if s in ("family", "triple", "quad", "suite", "3", "4", "family_room"):
        return "family"
    if "family" in s or "suite" in s or "triple" in s:
        return "family"
    if "double" in s or "twin" in s or "queen" in s or "king" in s:
        return "double"
    return "single"


def normalize_booking_status(raw_status: Any) -> str:
    """Normalize server booking status strings into canonical lifecycle states."""
    s = str(raw_status or "confirmed").strip().lower()
    if s in ("in_house", "checked_in", "occupied"):
        return "checked_in"
    if s in ("confirmed", "booked", "reserved", "pending", "expected", "upcoming"):
        return "confirmed"
    if s in ("arrived", "waiting"):
        return "arrived"
    if s in ("checked_out", "departed", "completed"):
        return "checked_out"
    if s in ("cancelled", "canceled", "no_show"):
        return "cancelled"
    return s


def parse_event_id_num(raw_id: Any, fallback: int = 0) -> int:
    """Extract numeric sequence from integer or string event IDs such as 'E12' -> 12."""
    if raw_id is None:
        return fallback
    if isinstance(raw_id, int):
        return raw_id
    s = str(raw_id).strip()
    if s.isdigit():
        return int(s)
    m = re.search(r"(\d+)$", s)
    return int(m.group(1)) if m else fallback


def room_floor(room: str | int) -> int:
    """Extract floor number (1-4) from a room identifier."""
    s = normalize_room_id(room)
    if not s or not s[0].isdigit():
        raise ValueError(f"Invalid room identifier: {room!r}")
    return int(s[0])


def room_type_from_number(room: str | int) -> str:
    """Derive room type from room number: x01/x02=single, x03/x04=double, x05=family."""
    s = normalize_room_id(room)
    if not s or not s[-1].isdigit():
        raise ValueError(f"Invalid room identifier: {room!r}")
    last = int(s[-1])
    if last in (1, 2):
        return "single"
    if last in (3, 4):
        return "double"
    if last == 5:
        return "family"
    raise ValueError(f"Unexpected room last digit in {room!r}")


def adjacent_rooms(room: str | int) -> list[str]:
    """Return neighbouring room numbers on the same floor (e.g. 202 -> ['201', '203'])."""
    s = normalize_room_id(room)
    num = int(s)
    floor = room_floor(s)
    neighbors: list[str] = []
    for delta in (-1, 1):
        cand = str(num + delta)
        if cand in ALL_ROOMS and room_floor(cand) == floor:
            neighbors.append(cand)
    return neighbors


def parse_hotel_time(raw: Any, anchor_date: Optional[datetime] = None) -> Optional[datetime]:
    """Parse hotel_time from ISO datetime, 'YYYY-MM-DD HH:MM', or 'HH:MM[:SS]'."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=None)
    s = str(raw).strip()
    if not s:
        return None

    # Handle trailing Z or timezone offsets cleanly
    s_clean = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s_clean)
        return dt.replace(tzinfo=None)
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%H:%M:%S", "%H:%M"):
        try:
            parsed = datetime.strptime(s, fmt)
            if fmt.startswith("%H"):
                base = anchor_date or _CANONICAL_DATE
                return base.replace(
                    hour=parsed.hour,
                    minute=parsed.minute,
                    second=parsed.second,
                    microsecond=0,
                )
            return parsed
        except ValueError:
            continue

    m = re.search(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b", s)
    if m:
        hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
            base = anchor_date or _CANONICAL_DATE
            return base.replace(hour=hh, minute=mm, second=ss, microsecond=0)
    return None


def format_hotel_hhmm(raw: Any) -> str:
    """Format a hotel_time value as HH:MM."""
    dt = parse_hotel_time(raw)
    if dt is None:
        return "--:--"
    return dt.strftime("%H:%M")


def add_hotel_minutes(raw: Any, minutes: float, anchor_date: Optional[datetime] = None) -> str:
    """Add hotel minutes to a hotel_time string and return ISO/HH:MM string."""
    dt = parse_hotel_time(raw, anchor_date=anchor_date)
    if dt is None:
        return str(raw or "")
    res = dt + timedelta(minutes=minutes)
    if dt.year == _CANONICAL_DATE.year and dt.month == _CANONICAL_DATE.month and dt.day == _CANONICAL_DATE.day:
        return res.strftime("%H:%M:%S")
    return res.isoformat(timespec="seconds")


def hotel_minutes_diff(later: Any, earlier: Any, anchor_date: Optional[datetime] = None) -> Optional[float]:
    """Return (later - earlier) in hotel minutes, or None if unparseable."""
    dt_l = parse_hotel_time(later, anchor_date=anchor_date)
    dt_e = parse_hotel_time(earlier, anchor_date=anchor_date)
    if dt_l is None or dt_e is None:
        return None
    # Align canonical date if one has full date and the other is HH:MM
    if dt_l.date() != dt_e.date():
        if dt_e.year == _CANONICAL_DATE.year:
            dt_e = dt_l.replace(hour=dt_e.hour, minute=dt_e.minute, second=dt_e.second)
        elif dt_l.year == _CANONICAL_DATE.year:
            dt_l = dt_e.replace(hour=dt_l.hour, minute=dt_l.minute, second=dt_l.second)
    return (dt_l - dt_e).total_seconds() / 60.0


class TimeRatioTracker:
    """Estimates real-time to hotel-time speed ratio dynamically from observed samples."""

    def __init__(self, default_ratio: float = 60.0) -> None:
        self._samples: deque[tuple[float, float]] = deque(maxlen=30)  # (wall_mono, hotel_minutes_of_day)
        self._default_ratio = default_ratio
        self._lock = threading.Lock()

    def record(self, hotel_time_raw: Any) -> None:
        dt = parse_hotel_time(hotel_time_raw)
        if dt is None:
            return
        hotel_mins = dt.hour * 60.0 + dt.minute + dt.second / 60.0
        now_mono = time.monotonic()
        with self._lock:
            if self._samples:
                last_wall, last_hotel = self._samples[-1]
                # Only record when hotel clock actually moved or enough wall time elapsed
                if abs(hotel_mins - last_hotel) < 1e-4:
                    return
                if hotel_mins < last_hotel - 60.0:
                    # Day rollover or reset
                    self._samples.clear()
            self._samples.append((now_mono, hotel_mins))

    def speed_ratio(self) -> float:
        """Return hotel_seconds per real_second (e.g. ~80x in practice, ~16x in final)."""
        with self._lock:
            if len(self._samples) < 2:
                return self._default_ratio
            w0, h0 = self._samples[0]
            w1, h1 = self._samples[-1]
            dw = w1 - w0
            dh_sec = (h1 - h0) * 60.0
            if dw < 1.0 or dh_sec <= 0.0:
                return self._default_ratio
            ratio = dh_sec / dw
            return max(1.0, min(300.0, ratio))

    def hotel_minutes_to_real_seconds(self, hotel_minutes: float) -> float:
        """Convert a hotel-minute duration into estimated real seconds."""
        return (hotel_minutes * 60.0) / self.speed_ratio()


@dataclass
class CommentPreferences:
    """Structured preferences parsed from a booking comment."""

    floor_pref: str = "none"  # high | low | specific | none
    specific_floor: Optional[int] = None
    quiet: bool = False
    away_from: list[str] = field(default_factory=list)
    connecting_or_adjacent_with: list[str] = field(default_factory=list)
    crib: bool = False
    family_size: Optional[int] = None
    step_free_hint: bool = False
    early_arrival: bool = False
    late_arrival: bool = False
    min_room_type: Optional[str] = None  # single | double | family
    room_move_requested: bool = False
    other_notes: str = ""
    source: str = "rules"
    reasoning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CommentPreferences":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in (data or {}).items() if k in valid_keys}
        return cls(**filtered)


@dataclass
class Room:
    """Physical and operational state of a hotel room."""

    room: str
    raw_id: Any
    floor: int
    room_type: str
    occupied_by: Optional[str] = None
    clean: bool = True
    cleaner_inside: bool = False
    blocked: bool = False
    blocked_reason: str = ""
    cleaning_hold: bool = False
    allow_clean_when_blocked: bool = False
    repair_blocked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Room":
        return cls(**data)


@dataclass
class Booking:
    """Booking lifecycle and assignment state with per-field event provenance."""

    booking_id: str
    guest: str = ""
    room_type: str = "single"
    children: int = 0
    step_free: bool = False
    nights: int = 1
    status: str = "confirmed"
    room: Optional[str] = None
    planned_room: Optional[str] = None
    comment: str = ""
    arrival_time: Optional[str] = None
    checkout_due: Optional[str] = None
    arrived_at: Optional[str] = None
    preferences: CommentPreferences = field(default_factory=CommentPreferences)
    comment_parsed: bool = False
    room_type_known: bool = True
    rejected_rooms: list[str] = field(default_factory=list)
    last_event_id: int = 0
    field_event_ids: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["preferences"] = self.preferences.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Booking":
        d = dict(data)
        prefs = d.pop("preferences", None)
        if isinstance(prefs, dict):
            d["preferences"] = CommentPreferences.from_dict(prefs)
        else:
            d["preferences"] = CommentPreferences()
        return cls(**d)


@dataclass
class MessageTask:
    """Guest message awaiting classification and/or reply."""

    message_id: str
    booking_id: Optional[str]
    text: str
    received_at: str
    deadline_at: str
    topics: list[str] = field(default_factory=list)
    escalate: bool = False
    is_safety: bool = False
    replied: bool = False
    reply_text: Optional[str] = None
    source: str = "rules"
    reasoning: str = ""
    classification_done: bool = False
    repair_triggered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MessageTask":
        return cls(**data)


@dataclass
class CleaningTask:
    """Queued or active room cleaning job."""

    room: str
    requested_at: str
    deadline_at: str
    urgent: bool = False
    reason: str = "checkout"
    in_progress: bool = False
    started_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CleaningTask":
        return cls(**data)


@dataclass
class RepairTask:
    """Queued or active room repair job."""

    task_id: str
    room: Optional[str]
    booking_id: Optional[str]
    issue: str
    requested_at: str
    deadline_at: str
    is_safety: bool = False
    in_progress: bool = False
    started_at: Optional[str] = None
    source_message_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RepairTask":
        return cls(**data)


@dataclass
class NoticeRecord:
    """Tracked mid-day operational notice."""

    event_id: str
    received_at: str
    text: str
    deadline_at: Optional[str] = None
    hold_until: Optional[str] = None
    target_rooms: list[str] = field(default_factory=list)
    keep_empty: bool = False
    must_be_clean: bool = False
    resolved: bool = False
    summary: str = ""
    manual_todos: list[str] = field(default_factory=list)
    actions_taken: list[str] = field(default_factory=list)
    handled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NoticeRecord":
        d = dict(data)
        d["event_id"] = str(d.get("event_id", ""))
        return cls(**d)


@dataclass
class RoomCandidateScore:
    """Evaluation breakdown for one room candidate."""

    room: str
    eligible: bool
    score: float
    reasons: list[str]
    rejection_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RoomSelectionResult:
    """Outcome of selecting a room for a booking."""

    selected_room: Optional[str]
    urgent_clean_candidate: Optional[str]
    is_upgrade: bool
    reason: str
    candidates: list[RoomCandidateScore]


@dataclass
class RunMetrics:
    """Operational counters printed at exit."""

    assignments: int = 0
    moves: int = 0
    cleans_started: int = 0
    cleans_finished: int = 0
    repairs_started: int = 0
    repairs_finished: int = 0
    replies_sent: int = 0
    escalations: int = 0
    missed_deadlines: int = 0
    notices_received: int = 0


class HotelState:
    """Thread-safe single source of truth for all rooms, bookings, tasks, and notices."""

    def __init__(
        self,
        cache_path: str | Path = "state_cache.json",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.lock = threading.RLock()
        self.cache_path = Path(cache_path)
        self.logger = logger or logging.getLogger("hotel.state")

        self.hotel_time: str = "06:00"
        self.anchor_date: Optional[datetime] = None
        self.finished: bool = False
        self.event_cursor: int = 0
        self.last_event_num: int = 0
        self.processed_event_ids: set[str] = set()
        self.last_bookings_snapshot_hour: Optional[int] = None
        self.time_tracker = TimeRatioTracker()

        self.rooms: dict[str, Room] = {
            r: Room(room=r, raw_id=r, floor=room_floor(r), room_type=room_type_from_number(r))
            for r in ALL_ROOMS
        }
        self.bookings: dict[str, Booking] = {}
        self.messages: dict[str, MessageTask] = {}
        self.replied_message_ids: set[str] = set()
        self.cleaning_queue: dict[str, CleaningTask] = {}
        self.active_cleaners: dict[str, str] = {}  # room -> started_at
        self.repair_queue: dict[str, RepairTask] = {}  # task_id -> RepairTask
        self.active_repairers: dict[str, str] = {}  # room -> started_at
        self.blocked_floors: dict[int, str] = {}
        self.notices: list[NoticeRecord] = []
        self.operator_notes: list[str] = []
        self.metrics = RunMetrics()

        self.last_event_wall_time: float = time.monotonic()

    # ------------------------------------------------------------------
    # Clock & persistence
    # ------------------------------------------------------------------

    def update_hotel_time(self, raw_time: Any) -> None:
        """Update authoritative hotel clock and time-ratio tracker from any API response."""
        if raw_time is None:
            return
        with self.lock:
            s = str(raw_time).strip()
            if not s:
                return
            dt = parse_hotel_time(s, anchor_date=self.anchor_date)
            if dt is not None and dt.year != _CANONICAL_DATE.year:
                self.anchor_date = dt.replace(hour=0, minute=0, second=0, microsecond=0)
            self.hotel_time = s
            self.time_tracker.record(s)

    def current_hhmm(self) -> str:
        with self.lock:
            return format_hotel_hhmm(self.hotel_time)

    def current_hour(self) -> Optional[int]:
        with self.lock:
            dt = parse_hotel_time(self.hotel_time, anchor_date=self.anchor_date)
            return dt.hour if dt is not None else None

    def save_cache(self) -> None:
        """Persist critical state atomically to state_cache.json."""
        with self.lock:
            payload = {
                "hotel_time": self.hotel_time,
                "event_cursor": self.event_cursor,
                "last_event_num": self.last_event_num,
                "processed_event_ids": sorted(self.processed_event_ids),
                "finished": self.finished,
                "replied_message_ids": sorted(self.replied_message_ids),
                "blocked_floors": {str(k): v for k, v in self.blocked_floors.items()},
                "rooms": {k: v.to_dict() for k, v in self.rooms.items()},
                "bookings": {k: v.to_dict() for k, v in self.bookings.items()},
                "messages": {k: v.to_dict() for k, v in self.messages.items()},
                "cleaning_queue": {k: v.to_dict() for k, v in self.cleaning_queue.items()},
                "active_cleaners": dict(self.active_cleaners),
                "repair_queue": {k: v.to_dict() for k, v in self.repair_queue.items()},
                "active_repairers": dict(self.active_repairers),
                "notices": [n.to_dict() for n in self.notices],
                "operator_notes": list(self.operator_notes),
                "metrics": asdict(self.metrics),
            }
        tmp_path = self.cache_path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(self.cache_path)
        except OSError as exc:
            self.logger.warning("Failed to save state_cache.json: %s", exc)

    def load_cache(self) -> bool:
        """Restore persisted state from state_cache.json if present."""
        if not self.cache_path.exists():
            return False
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.logger.warning("Could not load state_cache.json: %s", exc)
            return False

        with self.lock:
            if data.get("hotel_time"):
                self.update_hotel_time(data["hotel_time"])
            self.event_cursor = int(data.get("event_cursor", 0))
            self.last_event_num = int(data.get("last_event_num", 0))
            self.processed_event_ids = set(str(x) for x in (data.get("processed_event_ids") or []))
            self.finished = bool(data.get("finished", False))
            self.replied_message_ids = set(data.get("replied_message_ids") or [])
            self.blocked_floors = {
                int(k): str(v) for k, v in (data.get("blocked_floors") or {}).items()
            }
            for r_id, r_dict in (data.get("rooms") or {}).items():
                self.rooms[r_id] = Room.from_dict(r_dict)
            for b_id, b_dict in (data.get("bookings") or {}).items():
                self.bookings[b_id] = Booking.from_dict(b_dict)
            for m_id, m_dict in (data.get("messages") or {}).items():
                self.messages[m_id] = MessageTask.from_dict(m_dict)
            for r_id, c_dict in (data.get("cleaning_queue") or {}).items():
                self.cleaning_queue[r_id] = CleaningTask.from_dict(c_dict)
            self.active_cleaners = dict(data.get("active_cleaners") or {})
            for t_id, rp_dict in (data.get("repair_queue") or {}).items():
                self.repair_queue[t_id] = RepairTask.from_dict(rp_dict)
            self.active_repairers = dict(data.get("active_repairers") or {})
            self.notices = [NoticeRecord.from_dict(n) for n in (data.get("notices") or [])]
            self.operator_notes = list(data.get("operator_notes") or [])
            m_data = data.get("metrics") or {}
            if m_data:
                valid_m = {f.name for f in RunMetrics.__dataclass_fields__.values()}  # type: ignore[attr-defined]
                self.metrics = RunMetrics(**{k: v for k, v in m_data.items() if k in valid_m})
        self.logger.info(
            "Loaded state_cache.json (cursor=%d, bookings=%d, replied=%d)",
            self.event_cursor,
            len(self.bookings),
            len(self.replied_message_ids),
        )
        return True

    # ------------------------------------------------------------------
    # Room & Booking synchronization
    # ------------------------------------------------------------------

    def apply_rooms_snapshot(self, rooms_payload: list[dict[str, Any]]) -> list[str]:
        """Reconcile GET /rooms ground truth against local state. Returns reconciliation notes."""
        reconciliations: list[str] = []
        with self.lock:
            for item in rooms_payload:
                raw_id = item.get("room")
                if raw_id is None:
                    continue
                r_id = normalize_room_id(raw_id)
                room_obj = self.rooms.get(r_id)
                if room_obj is None:
                    room_obj = Room(
                        room=r_id,
                        raw_id=raw_id,
                        floor=int(item.get("floor") or room_floor(r_id)),
                        room_type=str(item.get("type") or room_type_from_number(r_id)).lower(),
                    )
                    self.rooms[r_id] = room_obj
                else:
                    room_obj.raw_id = raw_id
                    if item.get("floor") is not None:
                        room_obj.floor = int(item["floor"])
                    if item.get("type"):
                        room_obj.room_type = str(item["type"]).lower()

                new_occ = item.get("occupied_by")
                new_occ_str = str(new_occ) if new_occ not in (None, "") else None
                new_clean = bool(item.get("clean", True))
                new_cleaner = bool(item.get("cleaner_inside", False))

                if room_obj.occupied_by != new_occ_str:
                    reconciliations.append(
                        f"Room {r_id} occupied_by reconciled: {room_obj.occupied_by} -> {new_occ_str}"
                    )
                    room_obj.occupied_by = new_occ_str

                if room_obj.clean != new_clean:
                    reconciliations.append(
                        f"Room {r_id} clean reconciled: {room_obj.clean} -> {new_clean}"
                    )
                    room_obj.clean = new_clean

                room_obj.cleaner_inside = new_cleaner

                # Reconcile active cleaners against GET /rooms ground truth
                if new_cleaner and r_id not in self.active_cleaners:
                    self.active_cleaners[r_id] = self.hotel_time
                    reconciliations.append(f"Room {r_id} cleaner_inside=True added to active_cleaners")

                if new_clean and r_id in self.active_cleaners:
                    self.active_cleaners.pop(r_id, None)
                    self.cleaning_queue.pop(r_id, None)
                    reconciliations.append(f"Room {r_id} now clean=True; cleared active cleaner & queue")

                if new_clean and r_id in self.cleaning_queue:
                    self.cleaning_queue.pop(r_id, None)

                if not new_cleaner and r_id in self.active_cleaners and not new_clean:
                    started = self.active_cleaners[r_id]
                    elapsed = hotel_minutes_diff(self.hotel_time, started, anchor_date=self.anchor_date)
                    if elapsed is not None and elapsed > CLEAN_DURATION_HOTEL_MIN + 15.0:
                        self.active_cleaners.pop(r_id, None)
                        if r_id in self.cleaning_queue:
                            self.cleaning_queue[r_id].in_progress = False
                        reconciliations.append(
                            f"Room {r_id} stale active cleaner cleared (elapsed={elapsed:.0f}m, cleaner_inside=False)"
                        )

                # If room is occupied, ensure booking exists & reflects checked_in + room
                if new_occ_str:
                    if new_occ_str not in self.bookings:
                        self.bookings[new_occ_str] = Booking(
                            booking_id=new_occ_str,
                            room_type=room_obj.room_type,
                            status="checked_in",
                            room=r_id,
                            comment_parsed=True,
                            room_type_known=True,
                        )
                        reconciliations.append(
                            f"Booking {new_occ_str} created from /rooms occupancy in {r_id}"
                        )
                    else:
                        bk = self.bookings[new_occ_str]
                        if (
                            (
                                bk.status not in ("checked_out", "cancelled")
                                or bk.field_event_ids.get("status", 0) == 0
                            )
                            and not (room_obj.blocked and bk.room and bk.room != r_id and bk.field_event_ids.get("room", 0) > 0)
                        ):
                            if bk.room != r_id or bk.status != "checked_in":
                                reconciliations.append(
                                    f"Booking {new_occ_str} reconciled from /rooms: room={bk.room}->{r_id}, status={bk.status}->checked_in"
                                )
                                bk.room = r_id
                                bk.planned_room = None
                                bk.status = "checked_in"

                # If dirty & unoccupied & not queued/blocked/cleaning, auto-queue cleaning
                if (
                    not room_obj.clean
                    and room_obj.occupied_by is None
                    and not room_obj.cleaner_inside
                    and (not room_obj.blocked or room_obj.allow_clean_when_blocked)
                    and not room_obj.cleaning_hold
                    and room_obj.floor not in self.blocked_floors
                    and r_id not in self.cleaning_queue
                    and r_id not in self.active_cleaners
                ):
                    self.enqueue_clean(r_id, reason="reconciled dirty room from /rooms")
                    reconciliations.append(f"Room {r_id} dirty & unoccupied; queued for cleaning")

        return reconciliations

    def apply_bookings_snapshot(self, bookings_payload: list[dict[str, Any]]) -> list[str]:
        """Merge hourly GET /bookings snapshot without letting stale data overwrite newer events."""
        notes: list[str] = []
        with self.lock:
            for item in bookings_payload:
                b_id = str(item.get("booking_id") or "").strip()
                if not b_id:
                    continue
                existing = self.bookings.get(b_id)
                if existing is None:
                    raw_room = item.get("room")
                    room_str = normalize_room_id(raw_room) if raw_room not in (None, "") else None
                    bk = Booking(
                        booking_id=b_id,
                        guest=str(item.get("guest") or ""),
                        room_type=normalize_room_type(item.get("room_type") or "single"),
                        children=int(item.get("children") or 0),
                        step_free=bool(item.get("step_free", False)),
                        nights=int(item.get("nights") or 1),
                        status=normalize_booking_status(item.get("status") or "confirmed"),
                        room=room_str,
                        comment=str(item.get("comment") or ""),
                        arrival_time=item.get("arrival_time"),
                        checkout_due=item.get("checkout_due"),
                        room_type_known=(item.get("room_type") is not None),
                    )
                    self.bookings[b_id] = bk
                    notes.append(f"Discovered booking {b_id} from snapshot (status={bk.status}, arrival={bk.arrival_time})")
                    continue

                # Merge field-by-field: NEVER let snapshot overwrite event-provenanced fields
                if item.get("room_type") is not None and existing.field_event_ids.get("room_type", 0) == 0:
                    existing.room_type_known = True
                simple_fields: dict[str, Any] = {
                    "guest": str(item.get("guest") or "") if item.get("guest") else existing.guest,
                    "room_type": normalize_room_type(item.get("room_type") or existing.room_type),
                    "children": int(item.get("children") if item.get("children") is not None else existing.children),
                    "step_free": bool(item.get("step_free") if item.get("step_free") is not None else existing.step_free),
                    "nights": int(item.get("nights") if item.get("nights") is not None else existing.nights),
                    "comment": str(item.get("comment") or "") if item.get("comment") is not None else existing.comment,
                    "arrival_time": item.get("arrival_time") if item.get("arrival_time") is not None else existing.arrival_time,
                    "checkout_due": item.get("checkout_due") if item.get("checkout_due") is not None else existing.checkout_due,
                }
                for fname, fval in simple_fields.items():
                    if existing.field_event_ids.get(fname, 0) == 0:
                        if fname == "comment" and fval != existing.comment:
                            existing.comment_parsed = False
                        setattr(existing, fname, fval)

                # Status progression protection: never revert cancelled / checked_out / checked_in
                if existing.field_event_ids.get("status", 0) == 0:
                    snap_status = normalize_booking_status(item.get("status") or existing.status)
                    if existing.status not in ("cancelled", "checked_out"):
                        if not (existing.status == "checked_in" and snap_status == "confirmed"):
                            existing.status = snap_status

                if existing.field_event_ids.get("room", 0) == 0:
                    raw_room = item.get("room")
                    if raw_room not in (None, ""):
                        existing.room = normalize_room_id(raw_room)

        return notes

    # ------------------------------------------------------------------
    # Event Application
    # ------------------------------------------------------------------

    def apply_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Apply a single event from GET /events in order and return structured summary."""
        raw_ev_id = event.get("event_id")
        ev_id_str = str(raw_ev_id).strip() if raw_ev_id not in (None, "") else ""
        ev_type = str(event.get("type") or "").strip()
        occurred_at = event.get("occurred_at") or self.hotel_time
        data = event.get("data") if isinstance(event.get("data"), dict) else {}
        # Merge top-level fallback fields and optional nested `booking`/`changes` dicts
        merged: dict[str, Any] = {**{k: v for k, v in event.items() if k != "data"}, **data}
        if isinstance(data.get("booking"), dict):
            merged = {**merged, **data["booking"]}
        if isinstance(data.get("changes"), dict):
            merged = {**merged, **data["changes"]}

        with self.lock:
            self.last_event_wall_time = time.monotonic()
            if occurred_at:
                self.update_hotel_time(occurred_at)

            if ev_id_str and ev_id_str in self.processed_event_ids:
                return {"event_id": ev_id_str, "type": ev_type, "duplicate": True}

            ev_num = parse_event_id_num(raw_ev_id, fallback=self.last_event_num + 1)
            if ev_num > self.last_event_num:
                self.last_event_num = ev_num
            if ev_id_str:
                self.processed_event_ids.add(ev_id_str)

            result: dict[str, Any] = {
                "event_id": ev_id_str or ev_num,
                "event_num": ev_num,
                "type": ev_type,
                "occurred_at": occurred_at,
            }

            if ev_type == "booking.created":
                b_id = str(merged.get("booking_id") or "").strip()
                if b_id:
                    existing = self.bookings.get(b_id)
                    raw_room = merged.get("room")
                    room_str = normalize_room_id(raw_room) if raw_room not in (None, "") else None
                    if existing is None:
                        bk = Booking(
                            booking_id=b_id,
                            guest=str(merged.get("guest") or ""),
                            room_type=normalize_room_type(merged.get("room_type") or "single"),
                            children=int(merged.get("children") or 0),
                            step_free=bool(merged.get("step_free", False)),
                            nights=int(merged.get("nights") or 1),
                            status=normalize_booking_status(merged.get("status") or "confirmed"),
                            room=room_str,
                            comment=str(merged.get("comment") or ""),
                            arrival_time=merged.get("arrival_time"),
                            checkout_due=merged.get("checkout_due"),
                            room_type_known=(merged.get("room_type") is not None),
                            last_event_id=ev_num,
                        )
                        for f in ("guest", "room_type", "children", "step_free", "nights", "status", "comment", "arrival_time", "checkout_due"):
                            if merged.get(f) is not None:
                                bk.field_event_ids[f] = ev_num
                        if room_str is not None:
                            bk.field_event_ids["room"] = ev_num
                        self.bookings[b_id] = bk
                    else:
                        self._apply_booking_fields(existing, merged, ev_num)
                    result["booking_id"] = b_id

            elif ev_type == "booking.changed":
                b_id = str(merged.get("booking_id") or "").strip()
                if b_id:
                    bk = self.bookings.setdefault(b_id, Booking(booking_id=b_id, room_type_known=False))
                    changed_fields = self._apply_booking_fields(bk, merged, ev_num)
                    result["booking_id"] = b_id
                    result["changed_fields"] = changed_fields

            elif ev_type == "booking.cancelled":
                b_id = str(merged.get("booking_id") or "").strip()
                if b_id:
                    bk = self.bookings.setdefault(b_id, Booking(booking_id=b_id, room_type_known=False))
                    bk.status = "cancelled"
                    bk.last_event_id = max(bk.last_event_id, ev_num)
                    bk.field_event_ids["status"] = max(bk.field_event_ids.get("status", 0), ev_num)
                    released = bk.planned_room or bk.room
                    bk.planned_room = None
                    bk.room = None
                    bk.field_event_ids["room"] = ev_num
                    for rm in self.rooms.values():
                        if rm.occupied_by == b_id:
                            rm.occupied_by = None
                    result["booking_id"] = b_id
                    result["released_room"] = released

            elif ev_type == "guest.arrived":
                b_id = str(merged.get("booking_id") or "").strip()
                if b_id:
                    bk = self.bookings.setdefault(b_id, Booking(booking_id=b_id, room_type_known=False))
                    self._apply_booking_fields(
                        bk,
                        {k: v for k, v in merged.items() if k != "status"},
                        ev_num,
                    )
                    if bk.status not in ("checked_out", "cancelled"):
                        bk.status = "arrived" if bk.room is None else "checked_in"
                    bk.arrived_at = str(occurred_at)
                    bk.last_event_id = max(bk.last_event_id, ev_num)
                    bk.field_event_ids["status"] = max(bk.field_event_ids.get("status", 0), ev_num)
                    result["booking_id"] = b_id

            elif ev_type == "guest.checked_out":
                b_id = str(merged.get("booking_id") or "").strip()
                raw_room = merged.get("room")
                r_id = normalize_room_id(raw_room) if raw_room not in (None, "") else None
                if b_id and b_id in self.bookings:
                    bk = self.bookings[b_id]
                    if r_id is None:
                        r_id = bk.room
                    bk.status = "checked_out"
                    bk.planned_room = None
                    bk.last_event_id = max(bk.last_event_id, ev_num)
                    bk.field_event_ids["status"] = max(bk.field_event_ids.get("status", 0), ev_num)
                if r_id is None and b_id:
                    for cand_id, rm in self.rooms.items():
                        if rm.occupied_by == b_id:
                            r_id = cand_id
                            break
                if r_id and r_id in self.rooms:
                    rm = self.rooms[r_id]
                    rm.occupied_by = None
                    rm.clean = False
                    if not rm.blocked and not rm.cleaning_hold and rm.floor not in self.blocked_floors:
                        self.enqueue_clean(
                            r_id,
                            requested_at=str(occurred_at),
                            reason=f"checkout of {b_id}",
                        )
                result["booking_id"] = b_id
                result["room"] = r_id

            elif ev_type == "message.received":
                m_id = str(merged.get("message_id") or merged.get("id") or "").strip()
                b_id = str(merged.get("booking_id") or "").strip() or None
                text = str(merged.get("text") or merged.get("message") or merged.get("body") or "").strip()
                if m_id and m_id not in self.messages:
                    deadline = add_hotel_minutes(
                        str(occurred_at), MSG_NORMAL_DEADLINE_HOTEL_MIN, anchor_date=self.anchor_date
                    )
                    self.messages[m_id] = MessageTask(
                        message_id=m_id,
                        booking_id=b_id,
                        text=text,
                        received_at=str(occurred_at),
                        deadline_at=deadline,
                        replied=(m_id in self.replied_message_ids),
                    )
                result["message_id"] = m_id
                result["booking_id"] = b_id

            elif ev_type == "cleaning.finished":
                raw_room = merged.get("room")
                if raw_room not in (None, ""):
                    r_id = normalize_room_id(raw_room)
                    if r_id in self.rooms:
                        self.rooms[r_id].clean = True
                        self.rooms[r_id].cleaner_inside = False
                    self.active_cleaners.pop(r_id, None)
                    self.cleaning_queue.pop(r_id, None)
                    self.metrics.cleans_finished += 1
                    result["room"] = r_id

            elif ev_type == "repair.finished":
                raw_room = merged.get("room")
                if raw_room not in (None, ""):
                    r_id = normalize_room_id(raw_room)
                    self.active_repairers.pop(r_id, None)
                    for tid, rtask in list(self.repair_queue.items()):
                        if rtask.room == r_id and rtask.in_progress:
                            self.repair_queue.pop(tid, None)
                    self.metrics.repairs_finished += 1
                    result["room"] = r_id

            elif ev_type == "notice":
                text = str(merged.get("text") or merged.get("message") or merged.get("notice") or "").strip()
                notice_key = ev_id_str or str(ev_num)
                if not any(n.event_id == notice_key for n in self.notices):
                    self.notices.append(
                        NoticeRecord(
                            event_id=notice_key,
                            received_at=str(occurred_at),
                            text=text,
                        )
                    )
                    self.metrics.notices_received += 1
                result["text"] = text

            return result

    def _apply_booking_fields(self, bk: Booking, merged: dict[str, Any], ev_id: int) -> list[str]:
        """Update booking fields from an event only if ev_id >= field's last event_id."""
        changed: list[str] = []
        bk.last_event_id = max(bk.last_event_id, ev_id)
        updatable = (
            "guest",
            "room_type",
            "children",
            "step_free",
            "nights",
            "status",
            "comment",
            "arrival_time",
            "checkout_due",
        )
        for fname in updatable:
            if fname not in merged or merged[fname] is None:
                continue
            prev_ev = bk.field_event_ids.get(fname, 0)
            if ev_id < prev_ev:
                continue
            val = merged[fname]
            if fname in ("guest", "comment"):
                val = str(val)
            elif fname == "room_type":
                val = normalize_room_type(val)
                bk.room_type_known = True
            elif fname == "status":
                val = normalize_booking_status(val)
            elif fname in ("children", "nights"):
                val = int(val)
            elif fname == "step_free":
                val = bool(val)

            old_val = getattr(bk, fname)
            if old_val != val:
                setattr(bk, fname, val)
                changed.append(fname)
                if fname == "comment":
                    bk.comment_parsed = False
            bk.field_event_ids[fname] = ev_id

        if "room" in merged:
            prev_ev = bk.field_event_ids.get("room", 0)
            if ev_id >= prev_ev:
                raw_room = merged["room"]
                new_room = normalize_room_id(raw_room) if raw_room not in (None, "") else None
                if bk.room != new_room:
                    bk.room = new_room
                    changed.append("room")
                bk.field_event_ids["room"] = ev_id
        return changed

    # ------------------------------------------------------------------
    # Queues & Task Helpers
    # ------------------------------------------------------------------

    def enqueue_clean(
        self,
        room_id: str,
        *,
        requested_at: Optional[str] = None,
        urgent: bool = False,
        reason: str = "dirty",
    ) -> bool:
        """Queue a room for cleaning without double-queueing or violating holds."""
        r_id = normalize_room_id(room_id)
        with self.lock:
            rm = self.rooms.get(r_id)
            if rm is None:
                return False
            if rm.clean or rm.cleaning_hold or rm.floor in self.blocked_floors:
                return False
            if rm.blocked and not rm.allow_clean_when_blocked:
                return False
            if r_id in self.cleaning_queue:
                if urgent and not self.cleaning_queue[r_id].urgent:
                    self.cleaning_queue[r_id].urgent = True
                    self.cleaning_queue[r_id].reason = f"{self.cleaning_queue[r_id].reason}; URGENT: {reason}"
                return False
            req_at = requested_at or self.hotel_time
            deadline = add_hotel_minutes(req_at, CLEAN_DEADLINE_HOTEL_MIN, anchor_date=self.anchor_date)
            self.cleaning_queue[r_id] = CleaningTask(
                room=r_id,
                requested_at=req_at,
                deadline_at=deadline,
                urgent=urgent,
                reason=reason,
            )
            return True

    def next_clean_candidates(self) -> list[CleaningTask]:
        """Return queued cleaning tasks ordered by: urgent -> approaching deadline -> FIFO."""
        with self.lock:
            pending = [
                t
                for t in self.cleaning_queue.values()
                if not t.in_progress
                and t.room not in self.active_cleaners
                and self.rooms.get(t.room) is not None
                and not self.rooms[t.room].clean
                and self.rooms[t.room].occupied_by is None
                and (not self.rooms[t.room].blocked or self.rooms[t.room].allow_clean_when_blocked)
                and not self.rooms[t.room].cleaning_hold
                and self.rooms[t.room].floor not in self.blocked_floors
            ]

            def sort_key(task: CleaningTask) -> tuple[int, float, float]:
                rem = hotel_minutes_diff(task.deadline_at, self.hotel_time, anchor_date=self.anchor_date)
                rem_val = rem if rem is not None else 9999.0
                req_dt = parse_hotel_time(task.requested_at, anchor_date=self.anchor_date)
                req_val = req_dt.timestamp() if req_dt else 0.0
                return (0 if task.urgent else 1, rem_val, req_val)

            pending.sort(key=sort_key)
            return pending

    def enqueue_repair(
        self,
        *,
        room_id: Optional[str],
        booking_id: Optional[str],
        issue: str,
        requested_at: Optional[str] = None,
        is_safety: bool = False,
        source_message_id: Optional[str] = None,
    ) -> Optional[RepairTask]:
        """Queue a repair job, deduplicating by room+issue (or booking+issue if unassigned)."""
        r_id = normalize_room_id(room_id) if room_id else None
        norm_issue = re.sub(r"\s+", " ", issue.strip().lower())[:60]
        with self.lock:
            for existing in self.repair_queue.values():
                if r_id and existing.room == r_id and existing.issue.lower() == norm_issue:
                    if is_safety and not existing.is_safety:
                        existing.is_safety = True
                    return None
                if not r_id and booking_id and existing.booking_id == booking_id and existing.issue.lower() == norm_issue:
                    return None

            req_at = requested_at or self.hotel_time
            deadline = add_hotel_minutes(req_at, REPAIR_DEADLINE_HOTEL_MIN, anchor_date=self.anchor_date)
            task_id = f"rep:{r_id or booking_id or 'hotel'}:{len(self.repair_queue) + 1}:{int(time.time() * 1000)}"
            task = RepairTask(
                task_id=task_id,
                room=r_id,
                booking_id=booking_id,
                issue=norm_issue or "maintenance issue",
                requested_at=req_at,
                deadline_at=deadline,
                is_safety=is_safety,
                source_message_id=source_message_id,
            )
            self.repair_queue[task_id] = task
            return task

    def resolve_pending_repairs_for_bookings(self) -> None:
        """Attach room IDs to repair tasks whose booking has or just received a room."""
        with self.lock:
            for task in self.repair_queue.values():
                if task.room is None and task.booking_id:
                    if task.booking_id in self.bookings and self.bookings[task.booking_id].room:
                        task.room = self.bookings[task.booking_id].room
                        continue
                    for r_id, rm in self.rooms.items():
                        if rm.occupied_by == task.booking_id:
                            task.room = r_id
                            break

    def next_repair_candidates(self) -> list[RepairTask]:
        """Return repair tasks ordered by: safety -> earliest deadline -> oldest."""
        with self.lock:
            self.resolve_pending_repairs_for_bookings()
            pending = [
                t
                for t in self.repair_queue.values()
                if not t.in_progress
                and t.room is not None
                and t.room in self.rooms
                and not self.rooms[t.room].repair_blocked
                and t.room not in self.active_repairers
            ]

            def sort_key(task: RepairTask) -> tuple[int, float]:
                rem = hotel_minutes_diff(task.deadline_at, self.hotel_time, anchor_date=self.anchor_date)
                return (0 if task.is_safety else 1, rem if rem is not None else 9999.0)

            pending.sort(key=sort_key)
            return pending

    # ------------------------------------------------------------------
    # Hard Validators
    # ------------------------------------------------------------------

    def effective_step_free(self, bk: Booking) -> bool:
        return bool(bk.step_free or bk.preferences.step_free_hint)

    def hard_min_type(self, bk: Booking) -> str:
        """Compute strict minimum room type including explicit upgrade requests from comments/messages."""
        req_rank = ROOM_TYPE_RANK.get(bk.room_type, 1)
        if bk.preferences.min_room_type:
            req_rank = max(req_rank, ROOM_TYPE_RANK.get(bk.preferences.min_room_type, 1))
        for name, rank in ROOM_TYPE_RANK.items():
            if rank == req_rank:
                return name
        return bk.room_type

    def recommended_min_type(self, bk: Booking) -> str:
        """Compute capacity-aware minimum type (never below hard_min_type)."""
        req_rank = ROOM_TYPE_RANK.get(self.hard_min_type(bk), 1)
        if bk.children >= 2 or (bk.preferences.family_size is not None and bk.preferences.family_size >= 3):
            req_rank = max(req_rank, 3)
        elif bk.children == 1 or bk.preferences.crib or (bk.preferences.family_size == 2):
            req_rank = max(req_rank, 2)
        for name, rank in ROOM_TYPE_RANK.items():
            if rank == req_rank:
                return name
        return bk.room_type

    def _active_room_claims(self, exclude_booking_id: Optional[str] = None) -> dict[str, str]:
        """Map room_id -> claiming booking_id for all active assigned or planned bookings."""
        claims: dict[str, str] = {}
        for b_id, bk in self.bookings.items():
            if b_id == exclude_booking_id:
                continue
            if bk.status in ("cancelled", "checked_out"):
                continue
            if bk.room:
                claims[bk.room] = b_id
            if bk.planned_room:
                claims[bk.planned_room] = b_id
        for r_id, rm in self.rooms.items():
            if rm.occupied_by and rm.occupied_by != exclude_booking_id:
                claims[r_id] = rm.occupied_by
        return claims

    def validate_assign(
        self,
        booking_id: str,
        room_id: str,
        *,
        allow_move: bool = False,
        allow_dirty: bool = False,
    ) -> tuple[bool, str]:
        """Validate all hard constraints before POST /assign."""
        r_id = normalize_room_id(room_id)
        with self.lock:
            bk = self.bookings.get(booking_id)
            if bk is None:
                return False, f"Unknown booking {booking_id}"
            if bk.status in ("cancelled", "checked_out"):
                return False, f"Booking {booking_id} is {bk.status}"
            rm = self.rooms.get(r_id)
            if rm is None:
                return False, f"Unknown room {r_id}"
            if rm.blocked or rm.floor in self.blocked_floors:
                reason = rm.blocked_reason or self.blocked_floors.get(rm.floor, "blocked")
                return False, f"Room {r_id} is blocked ({reason})"
            if bk.status == "checked_in" and bk.room and bk.room != r_id and not allow_move:
                return False, f"Guest {booking_id} already checked in to {bk.room}; move not authorized"
            claims = self._active_room_claims(exclude_booking_id=booking_id)
            if r_id in claims:
                return False, f"Room {r_id} already claimed/occupied by {claims[r_id]}"
            if not allow_dirty and not rm.clean:
                return False, f"Room {r_id} is dirty"
            if r_id in bk.rejected_rooms:
                return False, f"Room {r_id} was previously rejected as unsuitable for {booking_id}"
            hard_type = self.hard_min_type(bk)
            req_rank = ROOM_TYPE_RANK.get(hard_type, 1)
            rm_rank = ROOM_TYPE_RANK.get(rm.room_type, 1)
            if rm_rank < req_rank:
                return False, f"Downgrade forbidden: room {r_id} ({rm.room_type}) < requested ({hard_type})"
            if self.effective_step_free(bk) and rm.floor != 1:
                return False, f"step_free violation: {booking_id} requires floor 1, got {r_id}"
            return True, "ok"

    def validate_clean(self, room_id: str) -> tuple[bool, str]:
        """Validate hard constraints before POST /clean."""
        r_id = normalize_room_id(room_id)
        with self.lock:
            rm = self.rooms.get(r_id)
            if rm is None:
                return False, f"Unknown room {r_id}"
            if rm.blocked and not rm.allow_clean_when_blocked:
                return False, f"Room {r_id} is blocked"
            if rm.floor in self.blocked_floors:
                return False, f"Floor {rm.floor} is blocked"
            if rm.cleaning_hold:
                return False, f"Room {r_id} is under cleaning hold"
            if rm.occupied_by is not None:
                return False, f"Room {r_id} is occupied by {rm.occupied_by}"
            if rm.clean:
                return False, f"Room {r_id} is already clean"
            if rm.cleaner_inside or r_id in self.active_cleaners:
                return False, f"Cleaner already inside/active in {r_id}"
            if len(self.active_cleaners) >= MAX_ACTIVE_CLEANERS:
                return False, f"Max {MAX_ACTIVE_CLEANERS} cleaners already active"
            return True, "ok"

    def validate_repair(self, room_id: str) -> tuple[bool, str]:
        """Validate hard constraints before POST /repair."""
        r_id = normalize_room_id(room_id)
        with self.lock:
            rm = self.rooms.get(r_id)
            if rm is None:
                return False, f"Unknown room {r_id}"
            if rm.repair_blocked:
                return False, f"Repairs blocked on room {r_id}"
            if r_id in self.active_repairers:
                return False, f"Repair already active on {r_id}"
            if len(self.active_repairers) >= MAX_ACTIVE_REPAIRERS:
                return False, f"Max {MAX_ACTIVE_REPAIRERS} repairer already active"
            return True, "ok"

    def validate_reply(self, message_id: str, topics: list[str], text: str) -> tuple[bool, str]:
        """Validate hard constraints before POST /reply."""
        with self.lock:
            if message_id in self.replied_message_ids:
                return False, f"Message {message_id} already replied to"
            if not topics:
                return False, "topics list cannot be empty"
            invalid = [t for t in topics if t not in TOPIC_WHITELIST]
            if invalid:
                return False, f"Invalid topics outside whitelist: {invalid}"
            if not text or not text.strip():
                return False, "Reply text cannot be empty"
            if len(text) > 400:
                return False, f"Reply text too long ({len(text)} > 400)"
            return True, "ok"

    # ------------------------------------------------------------------
    # Room Selection & Scoring Engine
    # ------------------------------------------------------------------

    def _pending_step_free_demand(
        self,
        exclude_booking_id: Optional[str] = None,
        *,
        imminent_only: bool = False,
    ) -> int:
        """Count unassigned active bookings needing a floor-1 room."""
        count = 0
        for b_id, bk in self.bookings.items():
            if b_id == exclude_booking_id:
                continue
            if bk.status in ("cancelled", "checked_out"):
                continue
            if bk.room is None and self.effective_step_free(bk):
                if imminent_only and bk.status != "arrived":
                    if bk.arrival_time is not None:
                        mins = hotel_minutes_diff(
                            bk.arrival_time, self.hotel_time, anchor_date=self.anchor_date
                        )
                        if mins is not None and mins > 45.0:
                            continue
                count += 1
        return count

    def _find_referenced_room(self, refs: list[str]) -> list[str]:
        """Resolve booking_id or guest name references in connecting/adjacent preferences."""
        found: list[str] = []
        for ref in refs:
            ref_low = ref.strip().lower()
            if not ref_low or ref_low == "none":
                continue
            if ref in self.bookings:
                rm = self.bookings[ref].room or self.bookings[ref].planned_room
                if rm:
                    found.append(rm)
                continue
            for b_id, bk in self.bookings.items():
                if b_id.lower() == ref_low or (bk.guest and ref_low in bk.guest.lower()):
                    rm = bk.room or bk.planned_room
                    if rm:
                        found.append(rm)
        return found

    def _noisy_neighbor_rooms(self) -> set[str]:
        """Identify rooms adjacent to families with children or noise-flagged rooms."""
        busy_rooms: set[str] = set()
        for bk in self.bookings.values():
            if bk.status in ("cancelled", "checked_out"):
                continue
            rm = bk.room or bk.planned_room
            if rm and bk.children > 0:
                busy_rooms.add(rm)
        noisy_adj: set[str] = set()
        for r in busy_rooms:
            for adj in adjacent_rooms(r):
                noisy_adj.add(adj)
        return noisy_adj

    def select_room_for_booking(
        self,
        booking_id: str,
        *,
        allow_move: bool = False,
    ) -> RoomSelectionResult:
        """Evaluate all 20 rooms, enforce hard rules & fallback order, and score soft preferences."""
        with self.lock:
            bk = self.bookings.get(booking_id)
            if bk is None:
                return RoomSelectionResult(None, None, False, f"Booking {booking_id} not found", [])

            is_step_free = self.effective_step_free(bk)
            hard_min_type = self.hard_min_type(bk)
            rec_min_type = self.recommended_min_type(bk)
            hard_rank = ROOM_TYPE_RANK.get(hard_min_type, 1)
            rec_rank = ROOM_TYPE_RANK.get(rec_min_type, 1)

            claims = self._active_room_claims(exclude_booking_id=booking_id)
            step_free_demand = self._pending_step_free_demand(exclude_booking_id=booking_id)
            free_floor1_clean = sum(
                1
                for r_id, rm in self.rooms.items()
                if rm.floor == 1
                and rm.clean
                and not rm.blocked
                and 1 not in self.blocked_floors
                and r_id not in claims
            )
            reserve_floor1 = (not is_step_free) and (free_floor1_clean <= step_free_demand)

            linked_rooms = self._find_referenced_room(bk.preferences.connecting_or_adjacent_with)
            noisy_neighbors = self._noisy_neighbor_rooms()

            candidates: list[RoomCandidateScore] = []
            clean_eligible: list[RoomCandidateScore] = []
            dirty_eligible: list[RoomCandidateScore] = []

            for r_id in ALL_ROOMS:
                rm = self.rooms[r_id]
                rm_rank = ROOM_TYPE_RANK.get(rm.room_type, 1)

                if rm.blocked or rm.floor in self.blocked_floors:
                    candidates.append(
                        RoomCandidateScore(r_id, False, -999.0, [], f"blocked")
                    )
                    continue
                if r_id in claims:
                    candidates.append(
                        RoomCandidateScore(r_id, False, -999.0, [], f"claimed/occupied by {claims[r_id]}")
                    )
                    continue
                if r_id in bk.rejected_rooms:
                    candidates.append(
                        RoomCandidateScore(r_id, False, -999.0, [], "previously rejected as too small/unsuitable")
                    )
                    continue
                if rm_rank < hard_rank:
                    candidates.append(
                        RoomCandidateScore(
                            r_id, False, -999.0, [], f"type {rm.room_type} < requested {hard_min_type}"
                        )
                    )
                    continue
                if is_step_free and rm.floor != 1:
                    candidates.append(
                        RoomCandidateScore(r_id, False, -999.0, [], f"step_free requires floor 1")
                    )
                    continue

                # Score soft constraints and upgrade conservation
                score = 0.0
                reasons: list[str] = []

                if not bk.room_type_known:
                    # Unknown booked room_type: prefer single/double first to conserve family rooms;
                    # _recover_rejected_arrivals steps up single -> double -> family if server rejects.
                    pts_map = {1: 40.0, 2: 20.0, 3: 0.0}
                    pts = pts_map.get(rm_rank, 0.0)
                    score += pts
                    reasons.append(f"unknown booked room_type conserve-large ({rm.room_type}: +{pts:.0f})")
                elif rm_rank == rec_rank:
                    score += 40.0
                    reasons.append(f"exact capacity match ({rm.room_type}: +40)")
                elif rm_rank > rec_rank:
                    diff = rm_rank - rec_rank
                    pts = 12.0 if diff == 1 else 2.0
                    score += pts
                    reasons.append(f"upgrade {rec_min_type}->{rm.room_type} (+{pts:.0f})")
                else:
                    # Between hard_rank and rec_rank (e.g., single with children getting single when double unavailable)
                    score -= 50.0
                    reasons.append(f"below recommended {rec_min_type} (-50)")

                # Floor-1 reservation for step-free guests
                if not is_step_free and rm.floor == 1:
                    if reserve_floor1:
                        score -= 80.0
                        reasons.append("floor-1 reserved for pending step_free demand (-80)")
                    else:
                        score -= 15.0
                        reasons.append("non-step_free preserving floor 1 (-15)")
                elif is_step_free and rm.floor == 1:
                    score += 30.0
                    reasons.append("floor 1 step_free match (+30)")

                # Preferences
                prefs = bk.preferences
                if prefs.floor_pref == "high":
                    if rm.floor >= 3:
                        pts = 24.0 if rm.floor == 4 else 18.0
                        score += pts
                        reasons.append(f"high floor pref satisfied (floor {rm.floor}: +{pts:.0f})")
                    else:
                        score -= 8.0
                        reasons.append("high floor pref missed (-8)")
                elif prefs.floor_pref == "low":
                    if rm.floor <= 2:
                        pts = 22.0 if (not is_step_free and rm.floor == 2) else 15.0
                        score += pts
                        reasons.append(f"low floor pref satisfied (floor {rm.floor}: +{pts:.0f})")
                    else:
                        score -= 8.0
                        reasons.append("low floor pref missed (-8)")
                elif prefs.floor_pref == "specific" and prefs.specific_floor is not None:
                    if rm.floor == prefs.specific_floor:
                        score += 30.0
                        reasons.append(f"specific floor {prefs.specific_floor} match (+30)")
                    else:
                        score -= 10.0
                        reasons.append(f"wanted floor {prefs.specific_floor} (-10)")

                if prefs.quiet:
                    last_digit = int(r_id[-1])
                    if last_digit in (1, 5):
                        score += 15.0
                        reasons.append("end-of-corridor quiet (+15)")
                    if rm.floor >= 3:
                        score += 10.0
                        reasons.append("upper floor quiet (+10)")
                    if r_id in noisy_neighbors:
                        score -= 15.0
                        reasons.append("adjacent to family/children room (-15)")

                for away in prefs.away_from:
                    away_low = away.lower()
                    if away_low in (r_id, f"floor {rm.floor}", str(rm.floor)):
                        score -= 25.0
                        reasons.append(f"away_from '{away}' penalty (-25)")
                    if ("lift" in away_low or "stair" in away_low or "elevator" in away_low) and r_id.endswith("1"):
                        score -= 12.0
                        reasons.append("away_from stairs/lift end x01 (-12)")

                for target_rm in linked_rooms:
                    if r_id in adjacent_rooms(target_rm):
                        score += 35.0
                        reasons.append(f"adjacent to {target_rm} (+35)")
                    elif room_floor(r_id) == room_floor(target_rm):
                        score += 12.0
                        reasons.append(f"same floor as {target_rm} (+12)")

                if not rm.clean:
                    cand = RoomCandidateScore(
                        r_id, False, score, reasons, "dirty (eligible for urgent clean)"
                    )
                    candidates.append(cand)
                    if not rm.cleaning_hold:
                        dirty_eligible.append(cand)
                else:
                    cand = RoomCandidateScore(r_id, True, score, reasons, None)
                    candidates.append(cand)
                    clean_eligible.append(cand)

            # Filter out floor 1 if strictly reserved and other clean rooms exist
            non_reserved_clean = [
                c
                for c in clean_eligible
                if not (reserve_floor1 and room_floor(c.room) == 1)
            ]
            pool = non_reserved_clean if non_reserved_clean else (clean_eligible if not reserve_floor1 else [])

            # Never leave an arrived guest stranded if a clean floor-1 room is available and not needed imminently
            if not pool and clean_eligible and bk.status == "arrived":
                imm_sf = self._pending_step_free_demand(
                    exclude_booking_id=booking_id, imminent_only=True
                )
                if free_floor1_clean > imm_sf:
                    pool = clean_eligible

            if pool:
                pool.sort(key=lambda c: (-c.score, int(c.room)))
                best = pool[0]
                is_upg = ROOM_TYPE_RANK[self.rooms[best.room].room_type] > hard_rank
                reason_str = "; ".join(best.reasons)
                return RoomSelectionResult(best.room, None, is_upg, reason_str, candidates)

            # No clean valid room -> pick best dirty room for urgent clean
            if dirty_eligible:
                non_res_dirty = [
                    c for c in dirty_eligible if not (reserve_floor1 and room_floor(c.room) == 1)
                ]
                dpool = non_res_dirty or dirty_eligible
                dpool.sort(key=lambda c: (-c.score, int(c.room)))
                best_dirty = dpool[0]
                return RoomSelectionResult(
                    None,
                    best_dirty.room,
                    False,
                    f"No clean valid room; urgent clean candidate {best_dirty.room} ({'; '.join(best_dirty.reasons)})",
                    candidates,
                )

            return RoomSelectionResult(None, None, False, "No valid clean or dirty rooms available", candidates)

    # ------------------------------------------------------------------
    # Query Helpers
    # ------------------------------------------------------------------

    def free_clean_rooms(self) -> list[Room]:
        with self.lock:
            claims = self._active_room_claims()
            return [
                self.rooms[r]
                for r in ALL_ROOMS
                if self.rooms[r].clean
                and not self.rooms[r].blocked
                and self.rooms[r].floor not in self.blocked_floors
                and r not in claims
            ]

    def rooms_by_type(self, room_type: str) -> list[Room]:
        rt = room_type.lower()
        with self.lock:
            return [self.rooms[r] for r in ALL_ROOMS if self.rooms[r].room_type == rt]

    def upcoming_arrivals(
        self,
        within_hotel_minutes: Optional[float] = 120.0,
        *,
        include_no_time: bool = False,
    ) -> list[Booking]:
        """Return confirmed bookings not yet arrived, optionally filtered within N hotel minutes."""
        with self.lock:
            out: list[tuple[float, Booking]] = []
            for bk in self.bookings.values():
                if bk.status != "confirmed":
                    continue
                if bk.arrival_time is None:
                    if within_hotel_minutes is None or include_no_time:
                        out.append((9999.0, bk))
                    continue
                mins = hotel_minutes_diff(bk.arrival_time, self.hotel_time, anchor_date=self.anchor_date)
                if mins is None:
                    continue
                if within_hotel_minutes is None or mins <= within_hotel_minutes:
                    out.append((mins, bk))
            out.sort(key=lambda x: x[0])
            return [b for _, b in out]

    def overdue_tasks(self) -> dict[str, list[str]]:
        """Return any overdue cleaning, repair, or reply tasks."""
        with self.lock:
            overdue: dict[str, list[str]] = {"cleaning": [], "repairs": [], "messages": []}
            for c in self.cleaning_queue.values():
                rem = hotel_minutes_diff(c.deadline_at, self.hotel_time, anchor_date=self.anchor_date)
                if rem is not None and rem < 0:
                    overdue["cleaning"].append(c.room)
            for r in self.repair_queue.values():
                rem = hotel_minutes_diff(r.deadline_at, self.hotel_time, anchor_date=self.anchor_date)
                if rem is not None and rem < 0:
                    overdue["repairs"].append(r.room or r.task_id)
            for m in self.messages.values():
                if not m.replied and m.message_id not in self.replied_message_ids:
                    rem = hotel_minutes_diff(m.deadline_at, self.hotel_time, anchor_date=self.anchor_date)
                    if rem is not None and rem < 0:
                        overdue["messages"].append(m.message_id)
            return overdue

    def snapshot_summary_dict(self) -> dict[str, Any]:
        """Compact snapshot for LLM notice agent and status reporting."""
        with self.lock:
            return {
                "hotel_time": self.hotel_time,
                "blocked_floors": dict(self.blocked_floors),
                "blocked_rooms": {
                    r: rm.blocked_reason for r, rm in self.rooms.items() if rm.blocked
                },
                "free_clean_rooms": [
                    {"room": rm.room, "floor": rm.floor, "type": rm.room_type}
                    for rm in self.free_clean_rooms()
                ],
                "dirty_rooms": [
                    {
                        "room": rm.room,
                        "floor": rm.floor,
                        "type": rm.room_type,
                        "occupied_by": rm.occupied_by,
                        "cleaning_active": rm.room in self.active_cleaners,
                    }
                    for rm in self.rooms.values()
                    if not rm.clean
                ],
                "active_cleaners": list(self.active_cleaners.keys()),
                "active_repairers": list(self.active_repairers.keys()),
                "checked_in_guests": [
                    {
                        "booking_id": b.booking_id,
                        "guest": b.guest,
                        "room": b.room,
                        "room_type": b.room_type,
                        "step_free": self.effective_step_free(b),
                        "children": b.children,
                    }
                    for b in self.bookings.values()
                    if b.status == "checked_in"
                ],
                "unassigned_arrived_or_confirmed": [
                    {
                        "booking_id": b.booking_id,
                        "guest": b.guest,
                        "status": b.status,
                        "room": b.room,
                        "planned_room": b.planned_room,
                        "room_type": b.room_type,
                        "step_free": self.effective_step_free(b),
                        "children": b.children,
                        "arrival_time": b.arrival_time,
                    }
                    for b in self.bookings.values()
                    if b.status in ("arrived", "confirmed") and b.room is None
                ],
            }
