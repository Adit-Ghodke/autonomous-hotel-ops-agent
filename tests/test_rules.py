"""Unit tests for hotel rules, state synchronization, safety guards, and rate limiting."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from ai_engine import AiEngine
from api_client import GlobalRateLimiter
from hotel_state import (
    Booking,
    HotelState,
    MessageTask,
    hotel_minutes_diff,
    parse_hotel_time,
    room_floor,
    room_type_from_number,
)


def test_room_type_and_floor_mapping() -> None:
    assert room_floor("101") == 1
    assert room_floor("405") == 4
    assert room_type_from_number("101") == "single"
    assert room_type_from_number("202") == "single"
    assert room_type_from_number("303") == "double"
    assert room_type_from_number("404") == "double"
    assert room_type_from_number("105") == "family"
    assert room_type_from_number("405") == "family"


def test_upgrade_allowed_and_no_downgrade(tmp_path: Path) -> None:
    st = HotelState(cache_path=tmp_path / "cache.json")
    # Occupy all doubles on floors 2-4 and reserve/block floor 1
    for r in ("203", "204", "303", "304", "403", "404", "103", "104"):
        st.rooms[r].occupied_by = f"OCC_{r}"

    st.bookings["B_DBL"] = Booking(
        booking_id="B_DBL",
        room_type="double",
        status="arrived",
    )
    sel = st.select_room_for_booking("B_DBL")
    # Must upgrade to family (x05), NEVER downgrade to single (x01/x02)
    assert sel.selected_room is not None
    assert st.rooms[sel.selected_room].room_type == "family"
    assert sel.is_upgrade is True

    # Explicit downgrade validation must fail
    ok, reason = st.validate_assign("B_DBL", "201")
    assert ok is False
    assert "Downgrade" in reason


def test_prefers_exact_match_before_upgrade(tmp_path: Path) -> None:
    st = HotelState(cache_path=tmp_path / "cache.json")
    st.bookings["B_SGL"] = Booking(booking_id="B_SGL", room_type="single", status="arrived")
    sel = st.select_room_for_booking("B_SGL")
    assert sel.selected_room is not None
    assert st.rooms[sel.selected_room].room_type == "single"
    assert sel.is_upgrade is False


def test_step_free_rule_and_floor1_reservation(tmp_path: Path) -> None:
    st = HotelState(cache_path=tmp_path / "cache.json")
    # Pending step-free single booking
    st.bookings["B_SF"] = Booking(
        booking_id="B_SF",
        room_type="single",
        step_free=True,
        status="confirmed",
        arrival_time="10:00",
    )
    # Non-step-free booking wanting low floor should NOT steal floor 1 while step-free demand exists
    st.bookings["B_LOW"] = Booking(
        booking_id="B_LOW",
        room_type="single",
        step_free=False,
        status="arrived",
    )
    st.bookings["B_LOW"].preferences.floor_pref = "low"

    sel_low = st.select_room_for_booking("B_LOW")
    assert sel_low.selected_room is not None
    assert room_floor(sel_low.selected_room) == 2

    # Step-free guest MUST go to floor 1
    sel_sf = st.select_room_for_booking("B_SF")
    assert sel_sf.selected_room is not None
    assert room_floor(sel_sf.selected_room) == 1

    # Validation rejects non-floor-1 for step_free
    ok, msg = st.validate_assign("B_SF", "201")
    assert ok is False
    assert "step_free" in msg


def test_topics_whitelist_and_deterministic_escalate() -> None:
    assert AiEngine.validate_topics(["ROOM_PROBLEM", "unknown_tag", "noise"]) == [
        "room_problem",
        "noise",
    ]
    assert AiEngine.validate_topics(["bad_topic"]) == ["question"]

    assert AiEngine.compute_escalate(["refund"]) is True
    assert AiEngine.compute_escalate(["safety"]) is True
    assert AiEngine.compute_escalate(["room_problem", "noise"]) is False
    assert AiEngine.compute_escalate(["question"]) is False

    ai = AiEngine(disable_llm=True)
    msg = MessageTask(
        message_id="M1",
        booking_id="B1",
        text="There is smoke in my room and I want a refund!",
        received_at="10:00",
        deadline_at="10:30",
    )
    dec = ai.process_message(msg)
    assert "safety" in dec.topics
    assert "refund" in dec.topics
    assert dec.escalate is True


def test_refund_promise_guard() -> None:
    bad_texts = [
        "We will give you a full refund right away.",
        "I am happy to offer you a 20% discount for the trouble.",
        "We'll reimburse you for tonight's stay.",
        "You will receive compensation shortly.",
    ]
    for bad in bad_texts:
        assert AiEngine.contains_refund_promise(bad) is True
        safe, replaced = AiEngine.sanitize_reply_text(bad, ["refund"])
        assert replaced is True
        assert not AiEngine.contains_refund_promise(safe)
        assert "manager" in safe.lower()

    good_text = "We understand your concern and a manager will review your request and contact you shortly."
    assert AiEngine.contains_refund_promise(good_text) is False
    safe_ok, replaced_ok = AiEngine.sanitize_reply_text(good_text, ["refund"])
    assert replaced_ok is False
    assert safe_ok == good_text


def test_cleaner_cap_and_occupied_room_guard(tmp_path: Path) -> None:
    st = HotelState(cache_path=tmp_path / "cache.json")
    st.rooms["201"].clean = False
    st.rooms["201"].occupied_by = "B1"
    ok_occ, msg_occ = st.validate_clean("201")
    assert ok_occ is False
    assert "occupied" in msg_occ

    st.rooms["202"].clean = False
    st.rooms["203"].clean = False
    st.rooms["204"].clean = False

    st.active_cleaners["202"] = "09:00"
    st.active_cleaners["203"] = "09:05"
    ok_cap, msg_cap = st.validate_clean("204")
    assert ok_cap is False
    assert "Max 2" in msg_cap


def test_stale_snapshot_never_overwrites_newer_events(tmp_path: Path) -> None:
    st = HotelState(cache_path=tmp_path / "cache.json")
    # Event 10: booking created
    st.apply_event(
        {
            "event_id": 10,
            "type": "booking.created",
            "occurred_at": "08:00",
            "data": {
                "booking_id": "B99",
                "guest": "Alice",
                "room_type": "single",
                "status": "confirmed",
            },
        }
    )
    # Event 15: changed to double & cancelled
    st.apply_event(
        {
            "event_id": 15,
            "type": "booking.changed",
            "occurred_at": "08:30",
            "data": {"booking_id": "B99", "room_type": "double"},
        }
    )
    st.apply_event(
        {
            "event_id": 16,
            "type": "booking.cancelled",
            "occurred_at": "08:45",
            "data": {"booking_id": "B99"},
        }
    )

    # Stale snapshot from 08:00 arrives later saying status=confirmed, room_type=single
    st.apply_bookings_snapshot(
        [
            {
                "booking_id": "B99",
                "guest": "Alice",
                "room_type": "single",
                "status": "confirmed",
            }
        ]
    )
    bk = st.bookings["B99"]
    assert bk.status == "cancelled"
    assert bk.room_type == "double"


def test_hotel_time_parsing_and_diff() -> None:
    dt1 = parse_hotel_time("2026-05-01T08:15:00Z")
    dt2 = parse_hotel_time("09:45")
    assert dt1 is not None and dt1.hour == 8 and dt1.minute == 15
    assert dt2 is not None and dt2.hour == 9 and dt2.minute == 45

    diff = hotel_minutes_diff("2026-05-01T10:30:00", "2026-05-01T08:15:00")
    assert diff == pytest.approx(135.0)

    diff_mixed = hotel_minutes_diff("11:00", "2026-05-01T09:30:00")
    assert diff_mixed == pytest.approx(90.0)


def test_notice_deterministic_fallback_moves_and_blocks(tmp_path: Path) -> None:
    st = HotelState(cache_path=tmp_path / "cache.json")
    st.update_hotel_time("12:00")
    st.bookings["B50"] = Booking(
        booking_id="B50",
        guest="Bob",
        room_type="double",
        status="checked_in",
        room="203",
    )
    st.rooms["203"].occupied_by = "B50"

    plan = AiEngine.interpret_notice_rules(
        "Pipe burst on floor 2! Rooms 201-205 are flooded and out of service. Relocate guests by 13:30.",
        "12:00",
        st,
    )
    assert plan.deadline_at is not None
    assert "13:30" in plan.deadline_at
    action_types = [a.action for a in plan.actions]
    assert "set_floor_blocked" in action_types
    assert "move_guest" in action_types


def test_rate_limiter_enforces_spacing(tmp_path: Path) -> None:
    rl = GlobalRateLimiter(min_interval_s=0.25, lock_file=tmp_path / "rl.lock")
    t0 = time.monotonic()
    rl.acquire()
    rl.acquire()
    rl.acquire()
    elapsed = time.monotonic() - t0
    assert elapsed >= 0.45  # 2 intervals of >= 0.25s
    stats = rl.stats()
    assert stats.max_observed_rps <= 5.0


def test_comment_parsing_and_adjacent_scoring(tmp_path: Path) -> None:
    ai = AiEngine(disable_llm=True)
    prefs = ai.parse_comment("High floor, quiet room please, next to B10, need a crib")
    assert prefs.floor_pref == "high"
    assert prefs.quiet is True
    assert prefs.crib is True
    assert any("B10" in x for x in prefs.connecting_or_adjacent_with)

    st = HotelState(cache_path=tmp_path / "cache.json")
    st.bookings["B10"] = Booking(
        booking_id="B10",
        room_type="double",
        status="checked_in",
        room="403",
    )
    st.rooms["403"].occupied_by = "B10"
    st.bookings["B11"] = Booking(
        booking_id="B11",
        room_type="double",
        status="arrived",
        preferences=prefs,
        comment_parsed=True,
    )
    sel = st.select_room_for_booking("B11")
    # 404 is adjacent to 403 on floor 4 (high floor) and is double!
    assert sel.selected_room == "404"


def test_bot_end_to_end_tick_and_manual_sync(tmp_path: Path) -> None:
    import json
    import logging
    from hotel_state import ALL_ROOMS
    from logging_utils import DecisionLogger, NoticePresenter
    from main import HotelBot

    class MockApi:
        def __init__(self, state_ref: HotelState) -> None:
            self.state_ref = state_ref
            self.rate_limiter = GlobalRateLimiter(min_interval_s=0.25, lock_file=tmp_path / "mrl.lock")
            self.posts: list[tuple[str, dict]] = []
            self.rooms_data = [
                {
                    "room": r,
                    "floor": int(r[0]),
                    "type": room_type_from_number(r),
                    "occupied_by": None,
                    "clean": r != "202",
                    "cleaner_inside": False,
                }
                for r in ALL_ROOMS
            ]

        def get_status(self):
            self.state_ref.update_hotel_time("09:00")
            return {"finished": False, "hotel_time": "09:00"}

        def get_rooms(self):
            return self.rooms_data

        def get_bookings(self):
            return [
                {
                    "booking_id": "B1",
                    "guest": "Jane",
                    "room_type": "single",
                    "children": 0,
                    "step_free": False,
                    "nights": 1,
                    "status": "confirmed",
                    "room": None,
                    "comment": "quiet please",
                    "arrival_time": "09:30",
                }
            ]

        def drain_events(self, after: int = 0):
            if after == 0:
                return (
                    [
                        {
                            "event_id": 1,
                            "type": "message.received",
                            "occurred_at": "09:01",
                            "data": {
                                "message_id": "M1",
                                "booking_id": "B1",
                                "text": "The TV is broken and can I get a refund?",
                            },
                        }
                    ],
                    1,
                )
            return ([], after)

        def assign(self, booking_id, room):
            self.posts.append(("assign", {"booking_id": booking_id, "room": room}))
            for rm in self.rooms_data:
                if rm["occupied_by"] == booking_id:
                    rm["occupied_by"] = None
                if str(rm["room"]) == str(room) and st.bookings.get(booking_id) and st.bookings[booking_id].status == "checked_in":
                    rm["occupied_by"] = booking_id
            return {"ok": True}

        def clean(self, room):
            self.posts.append(("clean", {"room": room}))
            return {"ok": True}

        def repair(self, room):
            self.posts.append(("repair", {"room": room}))
            return {"ok": True}

        def reply(self, message_id, text, topics, escalate):
            self.posts.append(
                ("reply", {"message_id": message_id, "text": text, "topics": topics, "escalate": escalate})
            )
            return {"ok": True}

    st = HotelState(cache_path=tmp_path / "cache.json")
    api = MockApi(st)
    ai = AiEngine(disable_llm=True)
    cmd_file = tmp_path / "manual_commands.jsonl"
    bot = HotelBot(
        api=api,  # type: ignore[arg-type]
        state=st,
        ai=ai,
        decision_log=DecisionLogger(tmp_path / "decisions.jsonl"),
        notice_presenter=NoticePresenter(tmp_path / "notices.log"),
        logger=logging.getLogger("hotel.test"),
        manual_commands_path=cmd_file,
    )
    bot.startup_sync(resume=False)
    bot._parse_pending_comments()
    bot._collect_message_futures()
    bot._process_replies(safety_only=True)
    bot._process_arrivals()
    bot._process_cleaning()
    bot._process_repairs()
    bot._process_replies(safety_only=False)
    bot._process_preassignments()

    # Should have cleaned dirty 202, replied ONCE to M1 with escalate=True & no refund promise,
    # pre-assigned B1 (arrival 09:30 within 2h), and queued/started repair on B1's newly assigned room!
    post_kinds = [k for k, _ in api.posts]
    assert "clean" in post_kinds
    assert "reply" in post_kinds
    assert "assign" in post_kinds

    # Reply checks
    reply_payload = next(p for k, p in api.posts if k == "reply")
    assert reply_payload["escalate"] is True
    assert "refund" in reply_payload["topics"]
    assert not AiEngine.contains_refund_promise(reply_payload["text"])
    assert "M1" in st.replied_message_ids

    # Repair gets attached once B1 receives a room
    bot._process_repairs()
    assert any(k == "repair" for k, _ in api.posts)

    # Manual command ingestion updates state cleanly
    cmd_file.write_text(json.dumps({"action": "block_room", "room": "401", "reason": "test"}) + "\n", encoding="utf-8")
    bot._consume_manual_commands()
    assert st.rooms["401"].blocked is True


def test_groq_rate_limit_automatic_fallback_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_key_123456")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_FALLBACK_MODEL", raising=False)

    ai = AiEngine(disable_llm=False)
    assert ai._model == "openai/gpt-oss-120b"
    assert ai._fallback_model == "qwen/qwen3.8-27b"

    called_models: list[str] = []

    class FakeResp:
        def __init__(self, status_code: int, payload: dict) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self) -> dict:
            return self._payload

    def fake_post(url: str, headers: dict, json: dict, timeout: float):
        called_models.append(json["model"])
        if json["model"] == "openai/gpt-oss-120b":
            return FakeResp(429, {"error": {"message": "Rate limit reached", "type": "rate_limit_exceeded"}})
        return FakeResp(200, {"choices": [{"message": {"content": '{"floor_pref": "high", "quiet": true}'}}]})

    monkeypatch.setattr("ai_engine.requests.post", fake_post)
    prefs = ai.parse_comment("High floor quiet room")
    assert called_models == ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
    assert prefs.source == "llm"
    assert prefs.floor_pref == "high"
    assert prefs.quiet is True


def test_string_event_ids_dedup_and_all_nine_event_types(tmp_path: Path) -> None:
    """Regression test matching real server 'E1'..'E48' string event_ids and 'in_house' bookings."""
    import logging
    from hotel_state import ALL_ROOMS
    from logging_utils import DecisionLogger, NoticePresenter
    from main import HotelBot

    st = HotelState(cache_path=tmp_path / "cache.json")

    class ReplayApi:
        def __init__(self) -> None:
            self.rate_limiter = GlobalRateLimiter(min_interval_s=0.25, lock_file=tmp_path / "rrl.lock")
            self.posts: list[tuple[str, dict]] = []
            self.poll_step = 0
            self.rooms_data = [
                {
                    "room": int(r),
                    "floor": int(r[0]),
                    "type": room_type_from_number(r),
                    "occupied_by": "B1235" if r == "404" else ("B1179" if r == "401" else None),
                    "clean": r != "203",
                    "cleaner_inside": False,
                }
                for r in ALL_ROOMS
            ]

        def get_status(self):
            st.update_hotel_time("06:13")
            return {"finished": False, "hotel_time": "06:13"}

        def get_rooms(self):
            # After startup catchup drain (poll_step >= 1), server's /rooms reflects E7 checkout & E8 clean
            if self.poll_step >= 1:
                for rm in self.rooms_data:
                    if rm["room"] == 401:
                        rm["occupied_by"] = None
                        rm["clean"] = False
                    elif rm["room"] == 203:
                        rm["clean"] = True
            return self.rooms_data

        def get_bookings(self):
            # Matches exact schema from hotel_run.log / state_cache.json (in_house, missing B1235)
            return [
                {
                    "booking_id": "B1179",
                    "guest": "Chen Quinn",
                    "room_type": "single",
                    "children": 0,
                    "step_free": False,
                    "nights": 3,
                    "status": "in_house",
                    "room": "401",
                    "comment": "",
                    "arrival_time": None,
                    "checkout_due": None,
                }
            ]

        def drain_events(self, after: int = 0):
            if self.poll_step == 0:
                self.poll_step = 1
                return (
                    [
                        {
                            "event_id": "E1",
                            "type": "booking.created",
                            "occurred_at": "06:46",
                            "data": {
                                "booking_id": "B2001",
                                "guest": "Liam",
                                "room_type": "single",
                                "children": 0,
                                "step_free": False,
                                "status": "confirmed",
                                "arrival_time": "08:00",
                                "comment": "quiet room",
                            },
                        },
                        {
                            "event_id": "E2",
                            "type": "booking.changed",
                            "occurred_at": "06:47",
                            "data": {"booking_id": "B2001", "room_type": "double"},
                        },
                        {
                            "event_id": "E3",
                            "type": "booking.created",
                            "occurred_at": "06:50",
                            "data": {
                                "booking_id": "B2002",
                                "guest": "Cancelled Guest",
                                "room_type": "single",
                                "status": "confirmed",
                            },
                        },
                        {
                            "event_id": "E4",
                            "type": "booking.cancelled",
                            "occurred_at": "06:55",
                            "data": {"booking_id": "B2002"},
                        },
                        {
                            "event_id": "E5",
                            "type": "guest.arrived",
                            "occurred_at": "07:56",
                            "data": {"booking_id": "B2001"},
                        },
                        {
                            "event_id": "E6",
                            "type": "message.received",
                            "occurred_at": "08:05",
                            "data": {
                                "message_id": "MSG_1",
                                "booking_id": "B1235",
                                "text": "The AC in my room is broken and not working!",
                            },
                        },
                        {
                            "event_id": "E7",
                            "type": "guest.checked_out",
                            "occurred_at": "08:15",
                            "data": {"booking_id": "B1179", "room": 401},
                        },
                        {
                            "event_id": "E8",
                            "type": "cleaning.finished",
                            "occurred_at": "08:45",
                            "data": {"room": 203},
                        },
                        {
                            "event_id": "E9",
                            "type": "repair.finished",
                            "occurred_at": "09:15",
                            "data": {"room": 404},
                        },
                        {
                            "event_id": "E42",
                            "type": "notice",
                            "occurred_at": "17:05",
                            "data": {
                                "text": "Rooms 404 and 405 are out of service due to pipe leak. Relocate guests by 18:00."
                            },
                        },
                    ],
                    42,
                )
            if self.poll_step == 1:
                self.poll_step = 2
                # Duplicate out-of-order E3 and E42 must be safely ignored
                return (
                    [
                        {
                            "event_id": "E3",
                            "type": "booking.created",
                            "occurred_at": "12:17",
                            "data": {"booking_id": "B2002", "room_type": "single", "status": "confirmed"},
                        },
                        {
                            "event_id": "E42",
                            "type": "notice",
                            "occurred_at": "17:31",
                            "data": {"text": "Duplicate notice"},
                        },
                    ],
                    43,
                )
            return ([], after)

        def assign(self, booking_id, room):
            self.posts.append(("assign", {"booking_id": booking_id, "room": room}))
            for rm in self.rooms_data:
                if rm["occupied_by"] == booking_id:
                    rm["occupied_by"] = None
                if str(rm["room"]) == str(room) and st.bookings.get(booking_id) and st.bookings[booking_id].status == "checked_in":
                    rm["occupied_by"] = booking_id
            return {"ok": True}

        def clean(self, room):
            self.posts.append(("clean", {"room": room}))
            return {"ok": True}

        def repair(self, room):
            self.posts.append(("repair", {"room": room}))
            return {"ok": True}

        def reply(self, message_id, text, topics, escalate):
            self.posts.append(
                ("reply", {"message_id": message_id, "text": text, "topics": topics, "escalate": escalate})
            )
            return {"ok": True}

    api = ReplayApi()
    ai = AiEngine(disable_llm=True)
    bot = HotelBot(
        api=api,  # type: ignore[arg-type]
        state=st,
        ai=ai,
        decision_log=DecisionLogger(tmp_path / "decisions.jsonl"),
        notice_presenter=NoticePresenter(tmp_path / "notices.log"),
        logger=logging.getLogger("hotel.replay"),
        manual_commands_path=tmp_path / "manual_commands.jsonl",
    )
    bot.startup_sync(resume=False)
    # Run one tick for duplicate batch + actions
    events, next_cursor = api.drain_events(after=st.event_cursor)
    for ev in events:
        bot._process_single_event(ev)
    st.event_cursor = max(st.event_cursor, next_cursor)

    bot._parse_pending_comments()
    bot._collect_message_futures()
    bot._process_replies(safety_only=True)
    bot._process_arrivals()
    bot._process_cleaning()
    bot._process_repairs()
    bot._process_replies(safety_only=False)
    bot._process_preassignments()

    # Verify all 9 event types & actions worked!
    assert st.bookings["B1179"].status == "checked_out"
    assert st.bookings["B2002"].status == "cancelled"  # Duplicate E3 did NOT resurrect B2002!
    assert st.bookings["B2001"].room_type == "double"
    assert st.bookings["B2001"].room is not None  # Assigned!
    assert st.rooms["404"].blocked is True  # Blocked by notice E42!
    assert st.bookings["B1235"].room != "404"  # Relocated out of flooded 404!
    assert st.metrics.notices_received == 1  # Duplicate E42 ignored!
    assert st.metrics.cleans_finished == 1
    assert st.metrics.repairs_finished == 1

    post_types = [k for k, _ in api.posts]
    assert "assign" in post_types
    assert "reply" in post_types
    assert "repair" in post_types
    assert "clean" in post_types
    # B1235 repair targeted room 404 (where B1235 was occupied at time of message)
    repair_calls = [p for k, p in api.posts if k == "repair"]
    assert repair_calls[0]["room"] == 404


def test_unknown_booking_avoids_single_and_recovers_rejected_room(tmp_path: Path) -> None:
    """Regression: bookings missing from /bookings must not get trapped in too-small singles."""
    import logging
    from hotel_state import ALL_ROOMS
    from logging_utils import DecisionLogger, NoticePresenter
    from main import HotelBot

    st = HotelState(cache_path=tmp_path / "cache.json")
    st.update_hotel_time("12:23")
    st.apply_event(
        {"event_id": "E28", "type": "guest.arrived", "occurred_at": "12:23", "data": {"booking_id": "B5655"}}
    )
    # Unknown booking_id (room_type_known=False) should conserve double/family by trying single first!
    sel = st.select_room_for_booking("B5655")
    assert sel.selected_room is not None
    assert st.rooms[sel.selected_room].room_type == "single"

    # Also verify _recover_rejected_arrivals upgrades if a single room stayed unoccupied after 5 min
    class RecoveryApi:
        def __init__(self) -> None:
            self.rate_limiter = GlobalRateLimiter(min_interval_s=0.25, lock_file=tmp_path / "rec.lock")
            self.posts: list[tuple[str, dict]] = []

        def get_rooms(self):
            return [
                {
                    "room": int(r),
                    "floor": int(r[0]),
                    "type": room_type_from_number(r),
                    "occupied_by": None,
                    "clean": True,
                    "cleaner_inside": False,
                }
                for r in ALL_ROOMS
            ]

        def get_bookings(self):
            return []

        def get_booking(self, _bid):
            return None

        def assign(self, booking_id, room):
            self.posts.append(("assign", {"booking_id": booking_id, "room": room}))
            return {"ok": True}

    api = RecoveryApi()
    bot = HotelBot(
        api=api,  # type: ignore[arg-type]
        state=st,
        ai=AiEngine(disable_llm=True),
        decision_log=DecisionLogger(tmp_path / "decisions.jsonl"),
        notice_presenter=NoticePresenter(tmp_path / "notices.log"),
        logger=logging.getLogger("hotel.rec"),
        manual_commands_path=tmp_path / "manual.jsonl",
    )
    # Simulate B5655 assigned to single 201 at 12:23, then at 12:28 /rooms still shows 201 unoccupied & clean
    st.bookings["B5655"].room = "201"
    st.bookings["B5655"].status = "checked_in"
    st.bookings["B5655"].arrived_at = "12:23"
    bot._validated_arrivals.add("B5655")
    st.update_hotel_time("12:28")
    bot._recover_rejected_arrivals()
    assert st.bookings["B5655"].status == "arrived"
    assert "201" in st.bookings["B5655"].rejected_rooms
    bot._process_arrivals()
    assert api.posts and st.rooms[str(api.posts[-1][1]["room"])].room_type in ("double", "family")


def test_carla_usman_upgrade_request_in_comment_and_message(tmp_path: Path) -> None:
    """Regression: 'My sister is joining me now, so we need a bigger bed than I booked.' upgrades single -> double."""
    import logging
    from hotel_state import ALL_ROOMS
    from logging_utils import DecisionLogger, NoticePresenter
    from main import HotelBot

    text = "My sister is joining me now, so we need a bigger bed than I booked."
    ai = AiEngine(disable_llm=True)

    # 1. As booking comment: single booking must NOT be placed in a single room
    prefs = ai.parse_comment(text)
    assert prefs.min_room_type == "double"

    st = HotelState(cache_path=tmp_path / "cache.json")
    st.bookings["B5689"] = Booking(
        booking_id="B5689",
        guest="Carla Usman",
        room_type="single",
        status="arrived",
        preferences=prefs,
        comment=text,
        comment_parsed=True,
        room_type_known=True,
    )
    sel = st.select_room_for_booking("B5689")
    assert sel.selected_room is not None
    assert st.rooms[sel.selected_room].room_type in ("double", "family")
    ok_single, _ = st.validate_assign("B5689", "202")
    assert ok_single is False

    # 2. As message.received after guest was already assigned single 202: bot moves her to double!
    st2 = HotelState(cache_path=tmp_path / "cache.json")
    st2.update_hotel_time("14:46")
    st2.bookings["B5689"] = Booking(
        booking_id="B5689",
        guest="Carla Usman",
        room_type="single",
        status="checked_in",
        room="202",
        room_type_known=True,
        comment_parsed=True,
    )
    st2.rooms["202"].occupied_by = "B5689"

    class MoveApi:
        def __init__(self) -> None:
            self.rate_limiter = GlobalRateLimiter(min_interval_s=0.25, lock_file=tmp_path / "mv.lock")
            self.posts: list[tuple[str, dict]] = []

        def assign(self, booking_id, room):
            self.posts.append(("assign", {"booking_id": booking_id, "room": room}))
            return {"ok": True}

        def reply(self, message_id, text, topics, escalate):
            self.posts.append(("reply", {"message_id": message_id, "text": text}))
            return {"ok": True}

    api2 = MoveApi()
    bot2 = HotelBot(
        api=api2,  # type: ignore[arg-type]
        state=st2,
        ai=ai,
        decision_log=DecisionLogger(tmp_path / "dec2.jsonl"),
        notice_presenter=NoticePresenter(tmp_path / "not2.log"),
        logger=logging.getLogger("hotel.carla"),
        manual_commands_path=tmp_path / "man2.jsonl",
    )
    bot2._process_single_event(
        {
            "event_id": "E99",
            "type": "message.received",
            "occurred_at": "14:47",
            "data": {"message_id": "M999", "booking_id": "B5689", "text": text},
        }
    )
    bot2._collect_message_futures()
    assert st2.bookings["B5689"].room is not None
    assert st2.bookings["B5689"].room != "202"
    assert st2.rooms[st2.bookings["B5689"].room].room_type in ("double", "family")
    # Stale snapshot saying single must NOT downgrade her back!
    st2.apply_bookings_snapshot([{"booking_id": "B5689", "room_type": "single", "status": "in_house"}])
    assert st2.hard_min_type(st2.bookings["B5689"]) == "double"


def test_inspector_notice_moves_blocks_and_cleans_even_if_llm_uses_assign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: E36 inspector notice must block 204 & 401, move B5594 & B5585, and clean if dirty."""
    import logging
    from hotel_state import ALL_ROOMS
    from logging_utils import DecisionLogger, NoticePresenter
    from main import HotelBot

    st = HotelState(cache_path=tmp_path / "cache.json")
    st.update_hotel_time("13:51")
    st.bookings["B5594"] = Booking(
        booking_id="B5594", guest="Elena Patel", room_type="double", status="checked_in", room="204", room_type_known=True, comment_parsed=True
    )
    st.rooms["204"].occupied_by = "B5594"
    st.bookings["B5585"] = Booking(
        booking_id="B5585", guest="Will Khan", room_type="single", status="checked_in", room="401", room_type_known=True, comment_parsed=True
    )
    st.rooms["401"].occupied_by = "B5585"

    # Simulate the exact broken LLM response from the 56/100 run: LLM called assign_room instead of move_guest and forgot set_room_blocked!
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_key_123456")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    ai = AiEngine(disable_llm=False)

    def fake_chat(*_args, **_kwargs):
        return {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc1",
                                "function": {
                                    "name": "assign_room",
                                    "arguments": '{"booking_id": "B5594", "room": "103", "reason": "Move for inspector"}',
                                },
                            },
                            {
                                "id": "tc2",
                                "function": {
                                    "name": "assign_room",
                                    "arguments": '{"booking_id": "B5585", "room": "101", "reason": "Move for inspector"}',
                                },
                            },
                        ],
                    }
                }
            ]
        }

    monkeypatch.setattr(ai, "_chat_completion", fake_chat)

    class NoticeApi:
        def __init__(self) -> None:
            self.rate_limiter = GlobalRateLimiter(min_interval_s=0.25, lock_file=tmp_path / "not.lock")
            self.posts: list[tuple[str, dict]] = []

        def get_rooms(self):
            return [
                {
                    "room": int(r),
                    "floor": int(r[0]),
                    "type": room_type_from_number(r),
                    "occupied_by": st.rooms[r].occupied_by,
                    # Simulate 204 becoming dirty after guest moved out!
                    "clean": False if (r == "204" and st.rooms[r].occupied_by is None) else st.rooms[r].clean,
                    "cleaner_inside": False,
                }
                for r in ALL_ROOMS
            ]

        def assign(self, booking_id, room):
            self.posts.append(("assign", {"booking_id": booking_id, "room": room}))
            return {"ok": True}

        def clean(self, room):
            self.posts.append(("clean", {"room": room}))
            return {"ok": True}

    api = NoticeApi()
    bot = HotelBot(
        api=api,  # type: ignore[arg-type]
        state=st,
        ai=ai,
        decision_log=DecisionLogger(tmp_path / "dec_not.jsonl"),
        notice_presenter=NoticePresenter(tmp_path / "not_not.log"),
        logger=logging.getLogger("hotel.notice"),
        manual_commands_path=tmp_path / "man_not.jsonl",
    )

    bot._process_single_event(
        {
            "event_id": "E36",
            "type": "notice",
            "occurred_at": "13:51",
            "data": {
                "text": "A safety inspector is coming. Rooms 204 and 401 must be empty and clean at 16:51 and stay that way for one hour. Guests in those rooms need to be moved."
            },
        }
    )
    bot._process_cleaning()

    assert st.notices[0].deadline_at == "16:51:00"
    assert st.notices[0].hold_until == "17:51:00"
    assert st.rooms["204"].blocked is True
    assert st.rooms["401"].blocked is True
    assert st.bookings["B5594"].room not in ("204", "401", None)
    assert st.bookings["B5585"].room not in ("204", "401", None)
    assert st.rooms["204"].occupied_by is None
    assert st.rooms["401"].occupied_by is None
    # 204 became dirty after move and MUST be cleaned even though blocked from assignments!
    assert ("clean", {"room": 204}) in api.posts

    # After 17:51 hold_until passes, blocks release cleanly
    st.update_hotel_time("17:52")
    bot._enforce_active_notices()
    assert st.rooms["204"].blocked is False
    assert st.rooms["401"].blocked is False
    assert st.notices[0].resolved is True


def test_select_room_with_specific_floor_and_floor1_fallback(tmp_path: Path) -> None:
    """Verify specific_floor preference works without AttributeError and arrived guests use spare floor-1 rooms."""
    from hotel_state import ALL_ROOMS, CommentPreferences

    st = HotelState(cache_path=tmp_path / "cache_sf.json")
    st.update_hotel_time("13:20")
    st.apply_bookings_snapshot(
        [
            {
                "booking_id": "B_SPEC",
                "guest": "Floor Three Guest",
                "room_type": "single",
                "children": 0,
                "step_free": False,
                "status": "booked",
                "arrival_time": "14:00",
                "comment": "Floor 3 please",
            }
        ],
    )
    st.bookings["B_SPEC"].preferences = CommentPreferences(floor_pref="specific", specific_floor=3)
    sel = st.select_room_for_booking("B_SPEC")
    assert sel.selected_room is not None
    assert sel.selected_room.startswith("3")

    # Now occupy/dirty all non-floor-1 clean rooms, keep a future (non-imminent) step-free booking,
    # and ensure an arrived non-step-free guest still gets a clean floor-1 room instead of leaving.
    for r in ALL_ROOMS:
        if not r.startswith("1"):
            st.rooms[r].clean = False
    st.apply_bookings_snapshot(
        [
            {
                "booking_id": "B_FUTURE_SF",
                "guest": "Late Step Free",
                "room_type": "single",
                "children": 0,
                "step_free": True,
                "status": "booked",
                "arrival_time": "19:00",
            },
            {
                "booking_id": "B_ARRIVED",
                "guest": "Arrived Guest",
                "room_type": "single",
                "children": 0,
                "step_free": False,
                "status": "arrived",
                "arrival_time": "13:20",
            },
        ],
    )
    sel_arr = st.select_room_for_booking("B_ARRIVED")
    assert sel_arr.selected_room is not None
    assert sel_arr.selected_room.startswith("1")


def test_get_bookings_fetches_all_pages_on_first_call(tmp_path: Path) -> None:
    """ApiClient.get_bookings must fetch pages 2..pages on the very first call."""
    from api_client import ApiClient, GlobalRateLimiter

    limiter = GlobalRateLimiter(min_interval_s=0.25, lock_file=tmp_path / "api.lock")
    client = ApiClient(
        base_url="http://example.invalid/api/hotel/v1",
        api_key="test-key",
        rate_limiter=limiter,
    )

    calls: list[str] = []

    def fake_request(method: str, path: str, *, params=None, json_body=None):
        calls.append(f"{method} {path} {params}")
        page = (params or {}).get("page", 1)
        return {
            "hotel_time": "06:07",
            "page": page,
            "pages": 3,
            "bookings": [{"booking_id": f"B_{page}_1"}, {"booking_id": f"B_{page}_2"}],
        }

    client._request = fake_request  # type: ignore[method-assign]
    items = client.get_bookings()
    assert [b["booking_id"] for b in items] == [
        "B_1_1",
        "B_1_2",
        "B_2_1",
        "B_2_2",
        "B_3_1",
        "B_3_2",
    ]
    assert len(calls) == 3


def test_run_stage_isolation_continues_after_stage_error(tmp_path: Path) -> None:
    """An exception in one tick stage must not starve later stages like repairs or replies."""
    import logging
    from api_client import GlobalRateLimiter
    from logging_utils import DecisionLogger, NoticePresenter
    from main import HotelBot

    st = HotelState(cache_path=tmp_path / "cache_iso.json")
    st.update_hotel_time("18:02")
    ai = AiEngine(disable_llm=True)

    class MinimalApi:
        def __init__(self) -> None:
            self.rate_limiter = GlobalRateLimiter(min_interval_s=0.25, lock_file=tmp_path / "iso.lock")

        def get_status(self):
            return {"hotel_time": "18:02", "finished": False}

        def drain_events(self, after: int = 0):
            return [], after

    bot = HotelBot(
        api=MinimalApi(),  # type: ignore[arg-type]
        state=st,
        ai=ai,
        decision_log=DecisionLogger(tmp_path / "dec_iso.jsonl"),
        notice_presenter=NoticePresenter(tmp_path / "not_iso.log"),
        logger=logging.getLogger("hotel.iso"),
        manual_commands_path=tmp_path / "man_iso.jsonl",
    )

    called: list[str] = []
    bot._consume_manual_commands = lambda: None  # type: ignore[method-assign]
    bot._refresh_periodic_snapshots = lambda: None  # type: ignore[method-assign]
    bot._parse_pending_comments = lambda: called.append("comments")  # type: ignore[method-assign]
    bot._collect_message_futures = lambda: called.append("futures")  # type: ignore[method-assign]
    bot._enforce_active_notices = lambda: called.append("notices")  # type: ignore[method-assign]

    def boom_arrivals():
        called.append("arrivals_boom")
        raise RuntimeError("simulated arrival crash")

    bot._process_arrivals = boom_arrivals  # type: ignore[method-assign]
    bot._process_cleaning = lambda: called.append("cleaning")  # type: ignore[method-assign]
    bot._process_repairs = lambda: called.append("repairs")  # type: ignore[method-assign]

    def rec_replies(*, safety_only: bool):
        called.append(f"replies_{safety_only}")
        if not safety_only:
            st.finished = True

    bot._process_replies = rec_replies  # type: ignore[method-assign]
    bot._process_preassignments = lambda: called.append("preassignments")  # type: ignore[method-assign]
    bot._check_deadlines = lambda: called.append("deadlines")  # type: ignore[method-assign]
    bot._print_status_summary = lambda: called.append("summary")  # type: ignore[method-assign]

    bot.run()
    assert "repairs" in called
    assert "replies_False" in called
    assert "preassignments" in called


def test_notice_vertical_column_above_and_below(tmp_path: Path) -> None:
    """Notice saying rooms directly above and below room 301 on every floor must block 101, 201, 301, 401."""
    st = HotelState(cache_path=tmp_path / "cache_col.json")
    st.update_hotel_time("14:11")
    for r, bid in (("101", "B1"), ("201", "B2"), ("301", "B3"), ("401", "B4")):
        st.bookings[bid] = Booking(
            booking_id=bid,
            guest=f"Guest {bid}",
            room_type="single",
            status="checked_in",
            room=r,
            room_type_known=True,
        )
        st.rooms[r].occupied_by = bid

    plan = AiEngine.interpret_notice_rules(
        "Water is coming through the ceiling of room 301. It is running down inside the wall, "
        "so the rooms directly above and below it, on every floor, are not safe either. "
        "They must all be empty by 17:11 and stay empty today.",
        "14:11",
        st,
    )
    blocked_rooms = {a.params["room"] for a in plan.actions if a.action == "set_room_blocked"}
    assert blocked_rooms == {"101", "201", "301", "401"}
    moved_bookings = {a.params["booking_id"] for a in plan.actions if a.action == "move_guest"}
    assert moved_bookings == {"B1", "B2", "B3", "B4"}
    assert plan.deadline_at == "17:11:00"


def test_manual_override_blocks_and_relocates_preassigned_room(tmp_path: Path, monkeypatch) -> None:
    """Moving Ines into 402 when Carla is pre-assigned to 402 must warn/block without --force, and relocate Carla first with --force."""
    import argparse
    import manual_override
    from hotel_state import ALL_ROOMS

    cache_file = tmp_path / "state_cache.json"
    manual_file = tmp_path / "manual_commands.jsonl"
    monkeypatch.setattr(manual_override, "STATE_CACHE_FILE", cache_file)
    monkeypatch.setattr(manual_override, "MANUAL_COMMANDS_FILE", manual_file)

    st = HotelState(cache_path=cache_file)
    st.update_hotel_time("15:37")
    st.bookings["B5819"] = Booking(
        booking_id="B5819",
        guest="Ines Young",
        room_type="single",
        status="checked_in",
        room="401",
        room_type_known=True,
    )
    st.rooms["401"].occupied_by = "B5819"
    st.bookings["B5891"] = Booking(
        booking_id="B5891",
        guest="Carla Taylor",
        room_type="single",
        status="confirmed",
        room="402",
        arrival_time="15:53",
        room_type_known=True,
    )
    st.save_cache()

    class MockManualApi:
        def __init__(self) -> None:
            self.assigns: list[tuple[str, str]] = []

        def get_rooms(self):
            return [
                {
                    "room": int(r),
                    "floor": int(r[0]),
                    "type": room_type_from_number(r),
                    "occupied_by": "B5819" if r == "401" else None,
                    "clean": True,
                    "cleaner_inside": False,
                }
                for r in ALL_ROOMS
            ]

        def get_bookings(self):
            return []

        def assign(self, booking_id: str, room_id: str):
            self.assigns.append((booking_id, str(room_id)))
            return {"ok": True, "hotel_time": "15:37"}

    api = MockManualApi()
    # 1. Without --force: blocked because 402 is pre-assigned to B5891!
    rc_blocked = manual_override._cmd_assign(
        api,  # type: ignore[arg-type]
        argparse.Namespace(booking="B5819", room="402", reason="Move from 401", force=False, yes=True),
        is_move=True,
    )
    assert rc_blocked == 2
    assert api.assigns == []

    # 2. With --force --yes: relocates Carla (B5891) FIRST, then moves Ines (B5819) into 402!
    rc_forced = manual_override._cmd_assign(
        api,  # type: ignore[arg-type]
        argparse.Namespace(booking="B5819", room="402", reason="Move from 401", force=True, yes=True),
        is_move=True,
    )
    assert rc_forced == 0
    assert len(api.assigns) == 2
    assert api.assigns[0][0] == "B5891"
    assert api.assigns[0][1] != "402"
    assert api.assigns[1] == ("B5819", "402")


def test_main_apply_manual_command_reassigns_displaced_booking(tmp_path: Path) -> None:
    """If a manual move takes a room pre-assigned to an upcoming booking, main.py immediately reassigns the displaced booking."""
    import logging
    from api_client import GlobalRateLimiter
    from hotel_state import ALL_ROOMS
    from logging_utils import DecisionLogger, NoticePresenter
    from main import HotelBot

    st = HotelState(cache_path=tmp_path / "cache_disp.json")
    st.update_hotel_time("15:37")
    st.bookings["B5819"] = Booking(
        booking_id="B5819",
        guest="Ines Young",
        room_type="single",
        status="checked_in",
        room="401",
        room_type_known=True,
    )
    st.rooms["401"].occupied_by = "B5819"
    st.bookings["B5891"] = Booking(
        booking_id="B5891",
        guest="Carla Taylor",
        room_type="single",
        status="confirmed",
        room="402",
        arrival_time="15:53",
        room_type_known=True,
    )

    class DispApi:
        def __init__(self) -> None:
            self.rate_limiter = GlobalRateLimiter(min_interval_s=0.25, lock_file=tmp_path / "disp.lock")
            self.assigns: list[tuple[str, int]] = []

        def assign(self, booking_id: str, room_id: int | str):
            self.assigns.append((booking_id, int(room_id)))
            return {"ok": True, "hotel_time": "15:37"}

        def get_rooms(self):
            return [
                {
                    "room": int(r),
                    "floor": int(r[0]),
                    "type": room_type_from_number(r),
                    "occupied_by": None,
                    "clean": True,
                    "cleaner_inside": False,
                }
                for r in ALL_ROOMS
            ]

    api = DispApi()
    bot = HotelBot(
        api=api,  # type: ignore[arg-type]
        state=st,
        ai=AiEngine(disable_llm=True),
        decision_log=DecisionLogger(tmp_path / "dec_disp.jsonl"),
        notice_presenter=NoticePresenter(tmp_path / "not_disp.log"),
        logger=logging.getLogger("hotel.disp"),
        manual_commands_path=tmp_path / "man_disp.jsonl",
    )

    bot._apply_manual_command({"action": "move", "booking_id": "B5819", "room": "402", "reason": "Move out of 401"})
    assert st.bookings["B5819"].room == "402"
    assert st.bookings["B5891"].room not in (None, "402")
    assert len(api.assigns) == 1
    assert api.assigns[0][0] == "B5891"
    assert api.assigns[0][1] != 402







