"""Main orchestrator for the autonomous Hotel Operations Bot."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from ai_engine import AiEngine, MessageDecision, NoticePlan
from api_client import ApiClient, ApiError, ApiHttpError
from hotel_state import (
    ALL_ROOMS,
    ARRIVAL_WAIT_LIMIT_HOTEL_MIN,
    CLEAN_DEADLINE_HOTEL_MIN,
    MAX_ACTIVE_CLEANERS,
    MAX_ACTIVE_REPAIRERS,
    MSG_NORMAL_DEADLINE_HOTEL_MIN,
    MSG_SAFETY_DEADLINE_HOTEL_MIN,
    REPAIR_DEADLINE_HOTEL_MIN,
    Booking,
    HotelState,
    MessageTask,
    NoticeRecord,
    add_hotel_minutes,
    hotel_minutes_diff,
    normalize_room_id,
    room_floor,
)
from logging_utils import (
    DecisionLogger,
    NoticePresenter,
    log_notice,
    set_hotel_time_getter,
    setup_logging,
)

MANUAL_COMMANDS_FILE = Path("manual_commands.jsonl")


class HotelBot:
    """Priority-driven autonomous hotel operations orchestrator."""

    def __init__(
        self,
        *,
        api: ApiClient,
        state: HotelState,
        ai: AiEngine,
        decision_log: DecisionLogger,
        notice_presenter: NoticePresenter,
        logger: logging.Logger,
        manual_commands_path: Path = MANUAL_COMMANDS_FILE,
    ) -> None:
        self.api = api
        self.state = state
        self.ai = ai
        self.decision_log = decision_log
        self.notice_presenter = notice_presenter
        self.logger = logger
        self.manual_commands_path = manual_commands_path

        self._manual_cmd_offset = 0
        if self.manual_commands_path.exists():
            # Start at end unless resuming, or process only fresh commands written after start
            self._manual_cmd_offset = self.manual_commands_path.stat().st_size

        self._last_rooms_poll = 0.0
        self._last_status_poll = 0.0
        self._last_summary_wall = 0.0
        self._last_watchdog_warn = 0.0
        self._warned_deadlines: set[str] = set()
        self._missed_counted: set[str] = set()
        self._validated_arrivals: set[str] = set()

        self._comment_futures: dict[str, concurrent.futures.Future] = {}
        self._comment_future_started: dict[str, float] = {}
        self._message_futures: dict[str, concurrent.futures.Future] = {}
        self._message_future_started: dict[str, float] = {}
        self._message_decisions: dict[str, MessageDecision] = {}

    # ------------------------------------------------------------------
    # Startup Synchronization
    # ------------------------------------------------------------------

    def startup_sync(self, resume: bool = False) -> None:
        """Validate API connectivity, optionally load cache, and sync initial state."""
        if resume:
            self.state.load_cache()

        status = self.api.get_status()
        self.state.update_hotel_time(status.get("hotel_time"))
        self.state.finished = bool(status.get("finished", False))

        rooms = self.api.get_rooms()
        reconciled = self.state.apply_rooms_snapshot(rooms)
        for note in reconciled:
            self.logger.info("Startup room sync: %s", note)

        bookings = self.api.get_bookings()
        self.logger.debug("Startup /bookings snapshot (%d items): %s", len(bookings), bookings[:3])
        b_notes = self.state.apply_bookings_snapshot(bookings)
        for note in b_notes:
            self.logger.debug("Startup booking sync: %s", note)
        self.state.last_bookings_snapshot_hour = self.state.current_hour()

        after_cursor = self.state.event_cursor if resume else 0
        events, next_cursor = self.api.drain_events(after=after_cursor)
        for ev in events:
            try:
                self._process_single_event(ev, is_catchup=True)
            except Exception as exc:
                self.logger.exception("Error processing catchup event %s: %s", ev.get("event_id"), exc)
        self.state.event_cursor = max(self.state.event_cursor, next_cursor)

        # Re-apply rooms ground truth after draining events
        rooms_after = self.api.get_rooms()
        self.state.apply_rooms_snapshot(rooms_after)
        self.state.save_cache()

        rl = self.api.rate_limiter
        self.logger.info(
            "Startup self-check OK | hotel_time=%s | finished=%s | bookings=%d | events_drained=%d (cursor=%d) | llm=%s | rate_limit=min %.2fs",
            self.state.hotel_time,
            self.state.finished,
            len(self.state.bookings),
            len(events),
            self.state.event_cursor,
            self.ai._provider or "rules-only",
            rl.min_interval_s,
        )

    # ------------------------------------------------------------------
    # Event Processing
    # ------------------------------------------------------------------

    def _process_single_event(self, ev: dict[str, Any], is_catchup: bool = False) -> None:
        ev_type = str(ev.get("type") or "")
        ev_id = ev.get("event_id")
        self.logger.debug("Raw event received: %s", ev)
        res = self.state.apply_event(ev)
        if res.get("duplicate"):
            self.logger.debug("Duplicate event %s (%s) skipped", ev_id, ev_type)
            return

        if ev_type == "notice":
            # Immediate banner + bell + handling before any other processing!
            notice_key = str(ev_id) if ev_id not in (None, "") else str(res.get("event_id") or "")
            with self.state.lock:
                notice = next((n for n in self.state.notices if n.event_id == notice_key), None)
            if notice is not None and not notice.handled:
                self._handle_notice(notice)
            return

        self.logger.info("Event #%s %s -> %s", ev_id, ev_type, res)

        if ev_type == "booking.cancelled":
            released = res.get("released_room")
            if released:
                self.logger.info("Booking %s cancelled; released room %s", res.get("booking_id"), released)
        elif ev_type == "booking.changed":
            b_id = res.get("booking_id")
            changed = res.get("changed_fields") or []
            if b_id and any(f in changed for f in ("room_type", "step_free", "children", "comment", "arrival_time")):
                self._revalidate_or_release_booking(b_id, reason=f"booking.changed ({changed})")
        elif ev_type == "guest.arrived":
            b_id = res.get("booking_id")
            if b_id and not is_catchup:
                self._validated_arrivals.discard(b_id)
        elif ev_type == "message.received":
            m_id = res.get("message_id")
            if m_id:
                with self.state.lock:
                    msg = self.state.messages.get(m_id)
                if msg and not msg.replied:
                    self._schedule_message_classification(msg)

    def _revalidate_or_release_booking(self, booking_id: str, reason: str) -> None:
        """If a changed booking has an invalid room/planned_room, clear it so re-assignment picks a valid one."""
        with self.state.lock:
            bk = self.state.bookings.get(booking_id)
            if bk is None or bk.status in ("cancelled", "checked_out"):
                return
            current_rm = bk.room or bk.planned_room
            if not current_rm:
                return
            ok, msg = self.state.validate_assign(
                booking_id,
                current_rm,
                allow_move=(bk.status == "checked_in"),
            )
            if not ok:
                self.logger.warning(
                    "Booking %s assignment %s invalidated by %s: %s",
                    booking_id,
                    current_rm,
                    reason,
                    msg,
                )
                if bk.status != "checked_in":
                    bk.room = None
                    bk.planned_room = None
                    bk.field_event_ids["room"] = self.state.event_cursor

    # ------------------------------------------------------------------
    # Manual Override IPC Synchronization
    # ------------------------------------------------------------------

    def _consume_manual_commands(self) -> None:
        """Read commands appended by manual_override.py so local state stays synchronized."""
        if not self.manual_commands_path.exists():
            return
        try:
            size = self.manual_commands_path.stat().st_size
            if size <= self._manual_cmd_offset:
                return
            with self.manual_commands_path.open("r", encoding="utf-8") as fh:
                fh.seek(self._manual_cmd_offset)
                lines = fh.readlines()
                self._manual_cmd_offset = fh.tell()
        except OSError as exc:
            self.logger.warning("Failed reading manual_commands.jsonl: %s", exc)
            return

        for line in lines:
            raw = line.strip()
            if not raw:
                continue
            try:
                cmd = json.loads(raw)
            except ValueError:
                continue
            self._apply_manual_command(cmd)

    def _apply_manual_command(self, cmd: dict[str, Any]) -> None:
        action = str(cmd.get("action") or "")
        displaced_bids: list[str] = []
        displaced_room = ""
        with self.state.lock:
            if action in ("assign", "move"):
                b_id = str(cmd.get("booking_id") or "")
                r_id = normalize_room_id(cmd.get("room") or "")
                displaced_room = r_id
                bk = self.state.bookings.get(b_id)
                if bk:
                    old_room = bk.room
                    if old_room and old_room in self.state.rooms and self.state.rooms[old_room].occupied_by == b_id:
                        self.state.rooms[old_room].occupied_by = None
                    # Clear any other booking's pre-assignment/claim on r_id so two bookings never share a room
                    for other_id, other_bk in self.state.bookings.items():
                        if other_id == b_id or other_bk.status in ("cancelled", "checked_out"):
                            continue
                        if other_bk.room == r_id or other_bk.planned_room == r_id:
                            if other_bk.status != "checked_in":
                                other_bk.room = None
                                other_bk.planned_room = None
                                other_bk.field_event_ids["room"] = max(
                                    other_bk.field_event_ids.get("room", 0), self.state.event_cursor + 1
                                )
                                displaced_bids.append(other_id)
                    bk.room = r_id
                    bk.planned_room = None
                    bk.field_event_ids["room"] = max(bk.field_event_ids.get("room", 0), self.state.event_cursor + 1)
                    if bk.status == "checked_in" and r_id in self.state.rooms:
                        self.state.rooms[r_id].occupied_by = b_id
                        self.state.metrics.moves += 1
                    else:
                        self.state.metrics.assignments += 1
                    self._validated_arrivals.add(b_id)
            elif action == "clean":
                r_id = normalize_room_id(cmd.get("room") or "")
                self.state.active_cleaners[r_id] = self.state.hotel_time
                if r_id in self.state.cleaning_queue:
                    self.state.cleaning_queue[r_id].in_progress = True
                    self.state.cleaning_queue[r_id].started_at = self.state.hotel_time
                self.state.metrics.cleans_started += 1
            elif action == "repair":
                r_id = normalize_room_id(cmd.get("room") or "")
                self.state.active_repairers[r_id] = self.state.hotel_time
                self.state.metrics.repairs_started += 1
            elif action == "reply":
                m_id = str(cmd.get("message_id") or "")
                if m_id:
                    self.state.replied_message_ids.add(m_id)
                    if m_id in self.state.messages:
                        self.state.messages[m_id].replied = True
                        self.state.messages[m_id].reply_text = cmd.get("text")
                        self.state.messages[m_id].topics = list(cmd.get("topics") or [])
                        self.state.messages[m_id].escalate = bool(cmd.get("escalate", False))
                    self.state.metrics.replies_sent += 1
                    if cmd.get("escalate"):
                        self.state.metrics.escalations += 1
            elif action == "block_room":
                r_id = normalize_room_id(cmd.get("room") or "")
                if r_id in self.state.rooms:
                    self.state.rooms[r_id].blocked = True
                    self.state.rooms[r_id].blocked_reason = str(cmd.get("reason") or "manual block")
            elif action == "unblock_room":
                r_id = normalize_room_id(cmd.get("room") or "")
                if r_id in self.state.rooms:
                    self.state.rooms[r_id].blocked = False
                    self.state.rooms[r_id].blocked_reason = ""
            elif action == "resolve_notice":
                for n in self.state.notices:
                    n.resolved = True

        self.logger.info("Synchronized manual override command: %s", cmd)
        self.decision_log.log(
            hotel_time=self.state.hotel_time,
            decision_type=f"manual_{action}",
            inputs=cmd,
            chosen_action=action,
            reason="Executed manually by human operator",
            source="manual_override",
        )
        self.state.save_cache()
        for d_bid in displaced_bids:
            self.logger.warning(
                "Manual assign to %s displaced pre-assigned booking %s; reassigning immediately on server",
                displaced_room,
                d_bid,
            )
            sel = self.state.select_room_for_booking(d_bid)
            if sel.selected_room:
                ok, _ = self.state.validate_assign(d_bid, sel.selected_room)
                if ok:
                    self._perform_assign(
                        d_bid,
                        sel.selected_room,
                        reason=f"Auto-relocated after manual override took room {displaced_room}",
                        candidates_log=[c.to_dict() for c in sel.candidates if c.eligible or c.rejection_reason],
                    )

    # ------------------------------------------------------------------
    # Notice Handling
    # ------------------------------------------------------------------

    def _handle_notice(self, notice: NoticeRecord) -> None:
        """Present notice immediately, interpret via LLM agent or rules, validate & execute actions."""
        plan_deadline = self.ai.extract_notice_deadline(notice.text, self.state.hotel_time, self.state)
        self.notice_presenter.present(
            hotel_time=self.state.hotel_time,
            text=notice.text,
            deadline_str=plan_deadline,
            event_id=notice.event_id,
        )
        log_notice(self.logger, f"NOTICE #{notice.event_id} received: {notice.text}")

        plan: NoticePlan = self.ai.interpret_notice(notice.text, self.state.hotel_time, self.state)
        with self.state.lock:
            notice.deadline_at = plan.deadline_at or plan_deadline
            notice.hold_until = plan.hold_until
            notice.target_rooms = list(plan.target_rooms)
            notice.keep_empty = bool(plan.keep_empty)
            notice.must_be_clean = bool(plan.must_be_clean)
            notice.summary = plan.summary
            notice.manual_todos = list(plan.manual_todos)
            notice.handled = True

        self.logger.info("Notice plan (%s): %s | reasoning=%s", plan.source, plan.summary, plan.reasoning)

        executed_outcomes: list[str] = []
        for act in plan.actions:
            outcome = self._execute_notice_action(act, notice)
            executed_outcomes.append(outcome)

        # Immediately verify/enforce target rooms (empty, blocked, clean) after actions
        enforced_outcomes = self._enforce_single_notice(notice, force_rooms_check=True)
        executed_outcomes.extend(enforced_outcomes)

        with self.state.lock:
            notice.actions_taken.extend(executed_outcomes)
            if (
                not notice.manual_todos
                and not notice.keep_empty
                and not notice.must_be_clean
                and not any("FAILED" in o or "REJECTED" in o for o in executed_outcomes)
                and executed_outcomes
            ):
                notice.resolved = True

        log_notice(
            self.logger,
            f"NOTICE #{notice.event_id} ACTIONS (deadline={notice.deadline_at or 'none'}, hold_until={notice.hold_until or 'none'}): {executed_outcomes}",
        )
        if notice.manual_todos:
            log_notice(self.logger, f"NOTICE MANUAL TO-DOs: {notice.manual_todos}")

        self.decision_log.log(
            hotel_time=self.state.hotel_time,
            decision_type="notice_plan",
            inputs={"event_id": notice.event_id, "text": notice.text, "deadline_at": notice.deadline_at},
            chosen_action=[{"action": a.action, "params": a.params, "reason": a.reason} for a in plan.actions],
            reason=plan.reasoning,
            source=plan.source,
            api_result=executed_outcomes,
        )
        self.state.save_cache()

    def _enforce_active_notices(self) -> None:
        """Continuous tick enforcement for active notices with room/deadline goals."""
        with self.state.lock:
            active = [n for n in self.state.notices if n.handled and not n.resolved and n.target_rooms]
        for notice in active:
            outcomes = self._enforce_single_notice(notice, force_rooms_check=False)
            if outcomes:
                with self.state.lock:
                    notice.actions_taken.extend(outcomes)
                log_notice(self.logger, f"NOTICE #{notice.event_id} ENFORCEMENT: {outcomes}")

    def _enforce_single_notice(self, notice: NoticeRecord, *, force_rooms_check: bool = False) -> list[str]:
        """Ensure notice target rooms stay blocked, vacated, and clean until hold window passes."""
        outcomes: list[str] = []
        if not notice.target_rooms:
            return outcomes

        # Release hold once hold_until has passed
        if notice.hold_until:
            past_hold = hotel_minutes_diff(self.state.hotel_time, notice.hold_until, anchor_date=self.state.anchor_date)
            if past_hold is not None and past_hold >= 0:
                with self.state.lock:
                    for r_id in notice.target_rooms:
                        if r_id in self.state.rooms:
                            self.state.rooms[r_id].blocked = False
                            self.state.rooms[r_id].blocked_reason = ""
                            self.state.rooms[r_id].allow_clean_when_blocked = False
                    notice.resolved = True
                outcomes.append(f"Released notice hold after {notice.hold_until} for {notice.target_rooms}")
                return outcomes

        if force_rooms_check:
            try:
                fresh_rooms = self.api.get_rooms()
                self.state.apply_rooms_snapshot(fresh_rooms)
            except ApiError as exc:
                self.logger.warning("Notice /rooms refresh failed: %s", exc)

        # 1. Ensure target rooms remain blocked from normal assignments
        with self.state.lock:
            if notice.keep_empty:
                for r_id in notice.target_rooms:
                    rm = self.state.rooms.get(r_id)
                    if rm:
                        rm.blocked = True
                        rm.blocked_reason = f"Notice #{notice.event_id}: keep empty"
                        if notice.must_be_clean:
                            rm.allow_clean_when_blocked = True
                            rm.cleaning_hold = False

            to_vacate: list[tuple[str, bool]] = []
            for b_id, bk in self.state.bookings.items():
                if bk.status in ("cancelled", "checked_out"):
                    continue
                if bk.room in notice.target_rooms or bk.planned_room in notice.target_rooms:
                    to_vacate.append((b_id, bk.status == "checked_in"))
            for r_id in notice.target_rooms:
                rm = self.state.rooms.get(r_id)
                if rm and rm.occupied_by and all(b != rm.occupied_by for b, _ in to_vacate):
                    to_vacate.append((rm.occupied_by, True))

        # 2. Relocate any guests occupying or assigned to target rooms
        for b_id, is_checked_in in to_vacate:
            sel = self.state.select_room_for_booking(b_id, allow_move=True)
            if sel.selected_room:
                ok, _ = self.state.validate_assign(b_id, sel.selected_room, allow_move=True)
                if ok:
                    res = self._perform_assign(
                        b_id,
                        sel.selected_room,
                        reason=f"Notice #{notice.event_id} relocation out of target room",
                        is_move=is_checked_in,
                        source="notice",
                    )
                    outcomes.append(res)
            elif sel.urgent_clean_candidate:
                if self.state.enqueue_clean(sel.urgent_clean_candidate, urgent=True, reason=f"relocate {b_id} for notice"):
                    outcomes.append(f"Urgent clean {sel.urgent_clean_candidate} to relocate {b_id}")

        # Re-check /rooms after moves so we see if vacated rooms became dirty on server!
        if to_vacate and notice.must_be_clean:
            try:
                fresh_rooms = self.api.get_rooms()
                self.state.apply_rooms_snapshot(fresh_rooms)
            except ApiError:
                pass

        # 3. Ensure dirty target rooms are urgently queued for cleaning
        if notice.must_be_clean:
            with self.state.lock:
                for r_id in notice.target_rooms:
                    rm = self.state.rooms.get(r_id)
                    if (
                        rm
                        and rm.occupied_by is None
                        and not rm.clean
                        and not rm.cleaner_inside
                        and r_id not in self.state.active_cleaners
                    ):
                        rm.allow_clean_when_blocked = True
                        rm.cleaning_hold = False
                        if self.state.enqueue_clean(r_id, urgent=True, reason=f"notice #{notice.event_id} clean deadline"):
                            outcomes.append(f"Urgent clean queued for notice target {r_id}")

        return outcomes

    def _execute_notice_action(self, act: Any, notice: NoticeRecord) -> str:
        """Validate and execute one NoticeAction against all hard hotel invariants."""
        kind = act.action
        params = act.params or {}

        if kind == "set_floor_blocked":
            try:
                fl = int(params.get("floor"))
            except (TypeError, ValueError):
                return f"REJECTED set_floor_blocked: invalid floor {params}"
            if fl not in (1, 2, 3, 4):
                return f"REJECTED set_floor_blocked: invalid floor {fl}"
            reason = str(params.get("reason") or "notice")
            allow_clean = bool(params.get("allow_clean", notice.must_be_clean))
            with self.state.lock:
                self.state.blocked_floors[fl] = reason
                for r_id in ALL_ROOMS:
                    if room_floor(r_id) == fl:
                        self.state.rooms[r_id].blocked = True
                        self.state.rooms[r_id].blocked_reason = reason
                        if allow_clean:
                            self.state.rooms[r_id].allow_clean_when_blocked = True
            self.logger.warning("Blocked floor %d (%s)", fl, reason)
            return f"Blocked floor {fl}"

        if kind == "set_room_blocked":
            r_id = normalize_room_id(params.get("room") or "")
            if r_id not in self.state.rooms:
                return f"REJECTED set_room_blocked: unknown room {r_id}"
            reason = str(params.get("reason") or "notice")
            allow_clean = bool(params.get("allow_clean", notice.must_be_clean))
            with self.state.lock:
                self.state.rooms[r_id].blocked = True
                self.state.rooms[r_id].blocked_reason = reason
                if allow_clean:
                    self.state.rooms[r_id].allow_clean_when_blocked = True
            self.logger.warning("Blocked room %s (%s)", r_id, reason)
            return f"Blocked room {r_id}"

        if kind == "set_cleaning_hold":
            r_id = normalize_room_id(params.get("room") or "")
            if r_id in self.state.rooms:
                with self.state.lock:
                    self.state.rooms[r_id].cleaning_hold = True
                    self.state.rooms[r_id].allow_clean_when_blocked = False
                    self.state.cleaning_queue.pop(r_id, None)
                return f"Set cleaning hold on {r_id}"
            return f"REJECTED set_cleaning_hold: unknown room {r_id}"

        if kind == "queue_clean":
            r_id = normalize_room_id(params.get("room") or "")
            urgent = str(params.get("priority", "normal")).lower() == "urgent"
            if params.get("allow_when_blocked") or notice.must_be_clean:
                with self.state.lock:
                    if r_id in self.state.rooms:
                        self.state.rooms[r_id].allow_clean_when_blocked = True
                        self.state.rooms[r_id].cleaning_hold = False
            added = self.state.enqueue_clean(r_id, urgent=urgent, reason=f"notice #{notice.event_id}")
            return f"Queued clean {r_id} (urgent={urgent}, added={added})"

        if kind == "queue_repair":
            r_id = normalize_room_id(params.get("room") or "")
            is_safety = str(params.get("priority", "normal")).lower() == "safety"
            task = self.state.enqueue_repair(
                room_id=r_id,
                booking_id=None,
                issue=f"notice #{notice.event_id}: {act.reason}"[:60],
                is_safety=is_safety,
            )
            return f"Queued repair {r_id} (safety={is_safety}, added={task is not None})"

        if kind == "assign_room":
            b_id = str(params.get("booking_id") or "")
            r_id = normalize_room_id(params.get("room") or "")
            with self.state.lock:
                bk = self.state.bookings.get(b_id)
                is_checked_in = bk is not None and bk.status == "checked_in" and bk.room is not None
            # Promote LLM assign_room on checked-in guests to move_guest automatically
            if is_checked_in:
                ok, _ = self.state.validate_assign(b_id, r_id, allow_move=True)
                if not ok:
                    sel = self.state.select_room_for_booking(b_id, allow_move=True)
                    if sel.selected_room:
                        r_id = sel.selected_room
                ok2, msg2 = self.state.validate_assign(b_id, r_id, allow_move=True)
                if not ok2:
                    return f"REJECTED assign_room->move_guest({b_id}, {r_id}): {msg2}"
                return self._perform_assign(
                    b_id,
                    r_id,
                    reason=f"Critical move (notice #{notice.event_id}): {act.reason}",
                    is_move=True,
                    source="notice",
                )
            ok, msg = self.state.validate_assign(b_id, r_id, allow_move=False)
            if not ok:
                return f"REJECTED assign_room({b_id}, {r_id}): {msg}"
            return self._perform_assign(b_id, r_id, reason=f"Notice #{notice.event_id}: {act.reason}", source="notice")

        if kind == "move_guest":
            b_id = str(params.get("booking_id") or "")
            req_room = str(params.get("new_room") or "AUTO").strip()
            if req_room.upper() != "AUTO":
                ok_direct, _ = self.state.validate_assign(b_id, req_room, allow_move=True)
                if not ok_direct:
                    req_room = "AUTO"
            if req_room.upper() == "AUTO":
                sel = self.state.select_room_for_booking(b_id, allow_move=True)
                if not sel.selected_room:
                    with self.state.lock:
                        notice.manual_todos.append(
                            f"Could not auto-relocate guest {b_id}: {sel.reason}"
                        )
                    if sel.urgent_clean_candidate:
                        self.state.enqueue_clean(
                            sel.urgent_clean_candidate,
                            urgent=True,
                            reason=f"relocate {b_id} for notice",
                        )
                    return f"DEFERRED move_guest({b_id}): {sel.reason}"
                req_room = sel.selected_room
            ok, msg = self.state.validate_assign(b_id, req_room, allow_move=True)
            if not ok:
                with self.state.lock:
                    notice.manual_todos.append(f"Invalid move for {b_id} -> {req_room}: {msg}")
                return f"REJECTED move_guest({b_id}, {req_room}): {msg}"
            return self._perform_assign(
                b_id,
                req_room,
                reason=f"Critical move (notice #{notice.event_id}): {act.reason}",
                is_move=True,
                source="notice",
            )

        if kind in ("send_reply_hint", "add_note"):
            note = str(params.get("note") or params.get("message_context") or act.reason)
            with self.state.lock:
                self.state.operator_notes.append(f"[{self.state.hotel_time}] {note}")
            return f"Noted: {note}"

        return f"IGNORED unknown notice action: {kind}"

    # ------------------------------------------------------------------
    # Core Decision Workers
    # ------------------------------------------------------------------

    def _parse_pending_comments(self) -> None:
        """Ensure every active booking's comment is parsed into structured preferences."""
        with self.state.lock:
            to_parse = [
                (b.booking_id, b.comment)
                for b in self.state.bookings.values()
                if not b.comment_parsed and b.status not in ("cancelled", "checked_out")
            ]

        for b_id, comment in to_parse:
            if not comment.strip() or not self.ai.llm_enabled:
                prefs = self.ai.parse_comment_rules(comment)
                with self.state.lock:
                    if b_id in self.state.bookings:
                        self.state.bookings[b_id].preferences = prefs
                        self.state.bookings[b_id].comment_parsed = True
                continue

            fut = self._comment_futures.get(b_id)
            if fut is None:
                # Immediately seed rule-based preferences so urgent arrivals never wait on LLM
                rule_prefs = self.ai.parse_comment_rules(comment)
                with self.state.lock:
                    if b_id in self.state.bookings:
                        self.state.bookings[b_id].preferences = rule_prefs
                self._comment_futures[b_id] = self.ai.executor.submit(self.ai.parse_comment, comment)
                self._comment_future_started[b_id] = time.monotonic()
            elif fut.done() or (time.monotonic() - self._comment_future_started.get(b_id, 0.0)) > 8.5:
                self._comment_futures.pop(b_id, None)
                self._comment_future_started.pop(b_id, None)
                try:
                    prefs = fut.result() if fut.done() else self.ai.parse_comment_rules(comment)
                except Exception:
                    prefs = self.ai.parse_comment_rules(comment)
                with self.state.lock:
                    if b_id in self.state.bookings:
                        self.state.bookings[b_id].preferences = prefs
                        self.state.bookings[b_id].comment_parsed = True
                self.logger.debug("Parsed comment for %s (%s): %s", b_id, prefs.source, prefs.reasoning)

    def _schedule_message_classification(self, msg: MessageTask) -> None:
        """Start rule pre-check immediately and optionally submit LLM classification off main thread."""
        if msg.classification_done or msg.replied or msg.message_id in self.state.replied_message_ids:
            return

        # Instant deterministic pre-screen so safety urgency & 30m deadline are set immediately!
        rule_topics, _, _ = self.ai.classify_message_rules(msg.text)
        if "safety" in rule_topics:
            with self.state.lock:
                msg.is_safety = True
                msg.deadline_at = add_hotel_minutes(
                    msg.received_at, MSG_SAFETY_DEADLINE_HOTEL_MIN, anchor_date=self.state.anchor_date
                )

        if not self.ai.llm_enabled:
            with self.state.lock:
                bk = self.state.bookings.get(msg.booking_id) if msg.booking_id else None
            dec = self.ai.process_message(msg, bk)
            self._store_message_decision(msg.message_id, dec)
            return

        if msg.message_id not in self._message_futures:
            with self.state.lock:
                bk = self.state.bookings.get(msg.booking_id) if msg.booking_id else None
            self._message_futures[msg.message_id] = self.ai.executor.submit(
                self.ai.process_message, msg, bk
            )
            self._message_future_started[msg.message_id] = time.monotonic()

    def _collect_message_futures(self) -> None:
        with self.state.lock:
            pending_msgs = [
                m
                for m in self.state.messages.values()
                if not m.replied and m.message_id not in self.state.replied_message_ids and not m.classification_done
            ]
        for msg in pending_msgs:
            self._schedule_message_classification(msg)

        for m_id, fut in list(self._message_futures.items()):
            with self.state.lock:
                msg_obj = self.state.messages.get(m_id)
            if msg_obj is None:
                self._message_futures.pop(m_id, None)
                self._message_future_started.pop(m_id, None)
                continue
            max_wait = 3.5 if msg_obj.is_safety else 8.5
            timed_out = (time.monotonic() - self._message_future_started.get(m_id, 0.0)) > max_wait
            if fut.done() or timed_out:
                self._message_futures.pop(m_id, None)
                self._message_future_started.pop(m_id, None)
                try:
                    if fut.done():
                        dec = fut.result()
                    else:
                        self.logger.warning("Message LLM future timed out for %s; using rules immediately", m_id)
                        rule_topics, rule_rep, rule_issue = self.ai.classify_message_rules(msg_obj.text)
                        dec = MessageDecision(
                            topics=rule_topics,
                            escalate=self.ai.compute_escalate(rule_topics),
                            reply_text=self.ai.build_template_reply(rule_topics),
                            repair_needed=rule_rep,
                            repair_issue=rule_issue,
                            source="rules",
                            reasoning="Rules fallback after async future timeout",
                        )
                except Exception as exc:
                    self.logger.warning("Message future failed for %s: %s", m_id, exc)
                    with self.state.lock:
                        bk = self.state.bookings.get(msg_obj.booking_id) if msg_obj.booking_id else None
                    dec = self.ai.process_message(msg_obj, bk)
                self._store_message_decision(m_id, dec)

    def _store_message_decision(self, message_id: str, dec: MessageDecision) -> None:
        with self.state.lock:
            msg = self.state.messages.get(message_id)
            if msg is None:
                return
            msg.topics = dec.topics
            msg.escalate = dec.escalate
            msg.is_safety = "safety" in dec.topics
            msg.source = dec.source
            msg.reasoning = dec.reasoning
            msg.classification_done = True
            if msg.is_safety:
                msg.deadline_at = add_hotel_minutes(
                    msg.received_at, MSG_SAFETY_DEADLINE_HOTEL_MIN, anchor_date=self.state.anchor_date
                )
            self._message_decisions[message_id] = dec

            # Apply any room requirement updates requested in the guest's message
            need_reassign = False
            if dec.room_updates and msg.booking_id and msg.booking_id in self.state.bookings:
                bk = self.state.bookings[msg.booking_id]
                ru = dec.room_updates
                rank_map = {"single": 1, "double": 2, "family": 3}
                new_mt = ru.get("min_room_type")
                if new_mt in rank_map:
                    cur_req = bk.preferences.min_room_type or bk.room_type
                    if rank_map[new_mt] > rank_map.get(cur_req, 1):
                        bk.preferences.min_room_type = new_mt
                        bk.room_type = new_mt
                        bk.room_type_known = True
                        bk.field_event_ids["room_type"] = max(
                            bk.field_event_ids.get("room_type", 0), self.state.last_event_num + 1
                        )
                        need_reassign = True
                if ru.get("step_free"):
                    bk.step_free = True
                    bk.preferences.step_free_hint = True
                    bk.field_event_ids["step_free"] = max(
                        bk.field_event_ids.get("step_free", 0), self.state.last_event_num + 1
                    )
                    need_reassign = True
                if ru.get("quiet"):
                    bk.preferences.quiet = True
                if ru.get("floor_pref"):
                    bk.preferences.floor_pref = str(ru["floor_pref"])
                    if ru.get("specific_floor"):
                        bk.preferences.specific_floor = int(ru["specific_floor"])
                if ru.get("room_move_requested"):
                    bk.preferences.room_move_requested = True
                    need_reassign = True

            if dec.repair_needed and not msg.repair_triggered:
                msg.repair_triggered = True
                room_id = None
                if msg.booking_id:
                    if msg.booking_id in self.state.bookings:
                        room_id = self.state.bookings[msg.booking_id].room
                    if room_id is None:
                        for r_id, rm in self.state.rooms.items():
                            if rm.occupied_by == msg.booking_id:
                                room_id = r_id
                                break
                if room_id is None:
                    m_room = re.search(r"\b([1-4]0[1-5])\b", msg.text or "")
                    if m_room:
                        room_id = m_room.group(1)
                self.state.enqueue_repair(
                    room_id=room_id,
                    booking_id=msg.booking_id,
                    issue=dec.repair_issue or "guest-reported room problem",
                    requested_at=msg.received_at,
                    is_safety=msg.is_safety,
                    source_message_id=msg.message_id,
                )

        if need_reassign and msg.booking_id:
            self._handle_message_room_upgrade(msg.booking_id, message_id)

    def _handle_message_room_upgrade(self, booking_id: str, message_id: str) -> None:
        """Re-validate or move a guest whose message requested a bigger room, step-free, or room change."""
        with self.state.lock:
            bk = self.state.bookings.get(booking_id)
            if bk is None or bk.status in ("cancelled", "checked_out") or not bk.room:
                return
            cur_room = bk.room
            ok, reason = self.state.validate_assign(booking_id, cur_room, allow_move=True)
            move_wanted = bk.preferences.room_move_requested

        if ok and not move_wanted:
            return

        sel = self.state.select_room_for_booking(booking_id, allow_move=True)
        if sel.selected_room and sel.selected_room != cur_room:
            ok_new, _ = self.state.validate_assign(booking_id, sel.selected_room, allow_move=True)
            if ok_new:
                is_mv = bk.status == "checked_in"
                self._perform_assign(
                    booking_id,
                    sel.selected_room,
                    reason=f"Guest message {message_id} room upgrade/change ({reason}): {sel.reason}",
                    is_move=is_mv,
                    source="llm" if self.ai.llm_enabled else "rules",
                )
        elif not ok and sel.urgent_clean_candidate:
            self.state.enqueue_clean(
                sel.urgent_clean_candidate,
                urgent=True,
                reason=f"message {message_id} upgrade for {booking_id}",
            )

    def _process_replies(self, *, safety_only: bool) -> None:
        """Send pending replies matching priority filter (safety first, normal later)."""
        with self.state.lock:
            candidates = [
                m
                for m in self.state.messages.values()
                if m.classification_done
                and not m.replied
                and m.message_id not in self.state.replied_message_ids
                and (m.is_safety if safety_only else not m.is_safety)
            ]
            candidates.sort(
                key=lambda m: hotel_minutes_diff(
                    m.deadline_at, self.state.hotel_time, anchor_date=self.state.anchor_date
                )
                or 9999.0
            )

        for msg in candidates:
            dec = self._message_decisions.get(msg.message_id)
            if dec is None:
                dec = self.ai.process_message(msg, self.state.bookings.get(msg.booking_id or ""))

            # Final validation + deterministic escalate enforcement
            topics = self.ai.validate_topics(dec.topics)
            escalate = self.ai.compute_escalate(topics)
            safe_text, _ = self.ai.sanitize_reply_text(dec.reply_text, topics)
            ok, val_err = self.state.validate_reply(msg.message_id, topics, safe_text)
            if not ok:
                self.logger.warning("Skipped reply %s: %s", msg.message_id, val_err)
                continue

            try:
                api_res = self.api.reply(msg.message_id, safe_text, topics, escalate)
            except ApiError as exc:
                self.logger.error("Failed POST /reply %s: %s", msg.message_id, exc)
                continue

            with self.state.lock:
                msg.replied = True
                msg.reply_text = safe_text
                msg.topics = topics
                msg.escalate = escalate
                self.state.replied_message_ids.add(msg.message_id)
                self.state.metrics.replies_sent += 1
                if escalate:
                    self.state.metrics.escalations += 1

            self.logger.info(
                "Replied to %s (booking=%s, topics=%s, escalate=%s, source=%s): %s",
                msg.message_id,
                msg.booking_id,
                topics,
                escalate,
                dec.source,
                safe_text,
            )
            self.decision_log.log(
                hotel_time=self.state.hotel_time,
                decision_type="reply",
                inputs={"message_id": msg.message_id, "booking_id": msg.booking_id, "text": msg.text},
                chosen_action={"topics": topics, "escalate": escalate, "text": safe_text},
                reason=dec.reasoning,
                source=dec.source,
                api_result=api_res,
            )
            self.state.save_cache()

    def _perform_assign(
        self,
        booking_id: str,
        room_id: str,
        *,
        reason: str,
        is_move: bool = False,
        source: str = "rules",
        candidates_log: Optional[list[dict[str, Any]]] = None,
    ) -> str:
        """Execute POST /assign after final validation and update local state."""
        with self.state.lock:
            bk = self.state.bookings.get(booking_id)
            rm = self.state.rooms.get(room_id)
            if bk is None or rm is None:
                return f"FAILED assign {booking_id}->{room_id}: missing booking/room"
            raw_room = rm.raw_id
            old_room = bk.room

        try:
            api_res = self.api.assign(booking_id, raw_room)
        except ApiError as exc:
            self.logger.error("Failed POST /assign (%s -> %s): %s", booking_id, room_id, exc)
            return f"FAILED assign {booking_id}->{room_id}: {exc}"

        with self.state.lock:
            if old_room and old_room in self.state.rooms and self.state.rooms[old_room].occupied_by == booking_id:
                self.state.rooms[old_room].occupied_by = None
            for other_id, other_bk in self.state.bookings.items():
                if other_id != booking_id and other_bk.status not in ("cancelled", "checked_out", "checked_in"):
                    if other_bk.room == room_id or other_bk.planned_room == room_id:
                        self.logger.warning(
                            "Clearing displaced pre-assignment %s on room %s after assigning %s",
                            other_id,
                            room_id,
                            booking_id,
                        )
                        other_bk.room = None
                        other_bk.planned_room = None
                        other_bk.field_event_ids["room"] = max(
                            other_bk.field_event_ids.get("room", 0), self.state.event_cursor + 1
                        )
            bk.room = room_id
            bk.planned_room = None
            bk.field_event_ids["room"] = max(bk.field_event_ids.get("room", 0), self.state.event_cursor + 1)
            if bk.status == "arrived":
                bk.status = "checked_in"
                self.state.rooms[room_id].occupied_by = booking_id
            elif bk.status == "checked_in":
                self.state.rooms[room_id].occupied_by = booking_id
            if is_move:
                self.state.metrics.moves += 1
            else:
                self.state.metrics.assignments += 1
            self.state.resolve_pending_repairs_for_bookings()

        self.logger.info(
            "%s room %s to %s (%s)",
            "Moved guest to" if is_move else "Assigned",
            room_id,
            booking_id,
            reason,
        )
        self.decision_log.log(
            hotel_time=self.state.hotel_time,
            decision_type="move" if is_move else "assign",
            inputs={"booking_id": booking_id, "room": room_id},
            candidates=candidates_log,
            chosen_action={"booking_id": booking_id, "room": room_id},
            reason=reason,
            source=source,
            api_result=api_res,
        )
        self.state.save_cache()
        return f"OK {'moved' if is_move else 'assigned'} {booking_id}->{room_id}"

    def _process_arrivals(self) -> None:
        """Assign or re-validate rooms for guests who have arrived (30-min wait limit)."""
        with self.state.lock:
            arrived_needing_check = [
                bk
                for bk in self.state.bookings.values()
                if bk.status == "arrived"
                or (bk.status == "checked_in" and bk.booking_id not in self._validated_arrivals and bk.arrived_at is not None)
            ]
            arrived_needing_check.sort(
                key=lambda b: hotel_minutes_diff(
                    self.state.hotel_time, b.arrived_at or self.state.hotel_time, anchor_date=self.state.anchor_date
                )
                or 0.0,
                reverse=True,
            )

        for bk in arrived_needing_check:
            # If this booking arrived without known room_type/comment, try fetching from /bookings
            if not bk.room_type_known:
                fetched = self.api.get_booking(bk.booking_id)
                if fetched is not None:
                    self.state.apply_bookings_snapshot([fetched])
                else:
                    try:
                        bks = self.api.get_bookings()
                        self.state.apply_bookings_snapshot(bks)
                    except ApiError:
                        pass
                if bk.comment and not bk.comment_parsed:
                    with self.state.lock:
                        bk.preferences = self.ai.parse_comment(bk.comment)
                        bk.comment_parsed = True

            with self.state.lock:
                cur_room = bk.room
            if cur_room:
                ok, msg = self.state.validate_assign(bk.booking_id, cur_room, allow_move=True)
                if ok:
                    with self.state.lock:
                        bk.status = "checked_in"
                        self.state.rooms[cur_room].occupied_by = bk.booking_id
                        self._validated_arrivals.add(bk.booking_id)
                    self.logger.info("Validated pre-assigned room %s for arrived guest %s", cur_room, bk.booking_id)
                    continue
                self.logger.warning(
                    "Pre-assigned room %s invalid on arrival for %s (%s); reassigning!",
                    cur_room,
                    bk.booking_id,
                    msg,
                )
                with self.state.lock:
                    bk.room = None

            sel = self.state.select_room_for_booking(bk.booking_id)
            cands_log = [c.to_dict() for c in sel.candidates if c.eligible or c.rejection_reason]
            if sel.selected_room:
                ok, val_msg = self.state.validate_assign(bk.booking_id, sel.selected_room)
                if ok:
                    self._perform_assign(
                        bk.booking_id,
                        sel.selected_room,
                        reason=f"Arrival assignment: {sel.reason}",
                        candidates_log=cands_log,
                    )
                    with self.state.lock:
                        self._validated_arrivals.add(bk.booking_id)
                else:
                    self.logger.error("Selected room %s failed validation: %s", sel.selected_room, val_msg)
            elif sel.urgent_clean_candidate:
                added = self.state.enqueue_clean(
                    sel.urgent_clean_candidate,
                    urgent=True,
                    reason=f"arrived guest {bk.booking_id} waiting",
                )
                if added:
                    self.logger.warning(
                        "Guest %s arrived with no clean room; triggered URGENT clean on %s",
                        bk.booking_id,
                        sel.urgent_clean_candidate,
                    )
            else:
                self.logger.error("No valid room (clean or dirty) for arrived guest %s: %s", bk.booking_id, sel.reason)

    def _recover_rejected_arrivals(self) -> None:
        """Detect when /rooms shows an arrived guest's assigned room remained unoccupied and upgrade immediately."""
        with self.state.lock:
            for bk in self.state.bookings.values():
                if bk.status != "checked_in" or not bk.room or not bk.arrived_at:
                    continue
                if bk.booking_id not in self._validated_arrivals:
                    continue
                rm = self.state.rooms.get(bk.room)
                if rm is None or rm.occupied_by is not None or not rm.clean:
                    continue
                elapsed = hotel_minutes_diff(
                    self.state.hotel_time, bk.arrived_at, anchor_date=self.state.anchor_date
                )
                if elapsed is None or elapsed < 2.5 or elapsed > 28.0:
                    continue
                if rm.room_type == "family":
                    continue
                # Server left room clean & unoccupied after arrival -> likely too small; reject room and step up size
                old_rm = bk.room
                if old_rm not in bk.rejected_rooms:
                    bk.rejected_rooms.append(old_rm)
                if rm.room_type == "single":
                    bk.preferences.min_room_type = "double"
                    bk.room_type = "double"
                elif rm.room_type == "double":
                    bk.preferences.min_room_type = "family"
                    bk.room_type = "family"
                bk.room_type_known = True
                bk.room = None
                bk.status = "arrived"
                self._validated_arrivals.discard(bk.booking_id)
                self.logger.warning(
                    "Detected rejected arrival room %s for %s (%s unoccupied after %.1fm); upgrading min_room_type=%s",
                    old_rm,
                    bk.booking_id,
                    rm.room_type,
                    elapsed,
                    bk.room_type,
                )

    def _process_preassignments(self) -> None:
        """Proactively pre-assign confirmed bookings arriving within ~3h or earlier when clean rooms exist."""
        upcoming = self.state.upcoming_arrivals(within_hotel_minutes=None, include_no_time=True)
        for bk in upcoming:
            with self.state.lock:
                if not bk.comment_parsed:
                    continue
                if bk.room is not None or bk.status != "confirmed":
                    continue

            mins_until = (
                hotel_minutes_diff(bk.arrival_time, self.state.hotel_time, anchor_date=self.state.anchor_date)
                if bk.arrival_time
                else None
            )
            near_arrival = mins_until is None or mins_until <= 180.0

            sel = self.state.select_room_for_booking(bk.booking_id)
            cands_log = [c.to_dict() for c in sel.candidates]
            if sel.selected_room:
                # Far-future (>3h) bookings only pre-assign when exact type is clean & free
                if not near_arrival and sel.is_upgrade:
                    continue
                ok, val_msg = self.state.validate_assign(bk.booking_id, sel.selected_room)
                if ok:
                    self._perform_assign(
                        bk.booking_id,
                        sel.selected_room,
                        reason=f"Proactive pre-assignment (arrival={bk.arrival_time}): {sel.reason}",
                        candidates_log=cands_log,
                    )
                else:
                    self.logger.debug("Pre-assignment skipped for %s: %s", bk.booking_id, val_msg)
            elif sel.urgent_clean_candidate:
                # Only jump queue if arrival is imminent (<= 60 hotel mins)
                if mins_until is not None and mins_until <= 60.0:
                    self.state.enqueue_clean(
                        sel.urgent_clean_candidate,
                        urgent=True,
                        reason=f"imminent arrival {bk.booking_id} at {bk.arrival_time}",
                    )

    def _process_cleaning(self) -> None:
        """Start queued cleaning tasks up to MAX_ACTIVE_CLEANERS, always re-checking /rooms first."""
        while True:
            with self.state.lock:
                if len(self.state.active_cleaners) >= MAX_ACTIVE_CLEANERS:
                    return
            candidates = self.state.next_clean_candidates()
            if not candidates:
                return

            # Refresh /rooms right before POST /clean so we NEVER send a cleaner into an occupied room
            try:
                fresh_rooms = self.api.get_rooms()
                reconciled = self.state.apply_rooms_snapshot(fresh_rooms)
                for note in reconciled:
                    self.logger.info("Pre-clean /rooms sync: %s", note)
            except ApiError as exc:
                self.logger.warning("Pre-clean /rooms check failed, aborting clean start: %s", exc)
                return

            # Re-fetch top candidate after fresh /rooms sync
            candidates = self.state.next_clean_candidates()
            if not candidates:
                return
            task = candidates[0]
            ok, msg = self.state.validate_clean(task.room)
            if not ok:
                self.logger.warning("Skipped clean %s: %s", task.room, msg)
                with self.state.lock:
                    if "occupied" in msg or "already clean" in msg:
                        self.state.cleaning_queue.pop(task.room, None)
                continue

            with self.state.lock:
                raw_room = self.state.rooms[task.room].raw_id
            try:
                api_res = self.api.clean(raw_room)
            except ApiError as exc:
                self.logger.error("Failed POST /clean %s: %s", task.room, exc)
                return

            with self.state.lock:
                task.in_progress = True
                task.started_at = self.state.hotel_time
                self.state.active_cleaners[task.room] = self.state.hotel_time
                self.state.metrics.cleans_started += 1

            self.logger.info(
                "Started cleaning room %s (urgent=%s, deadline=%s, active=%d/%d): %s",
                task.room,
                task.urgent,
                task.deadline_at,
                len(self.state.active_cleaners),
                MAX_ACTIVE_CLEANERS,
                task.reason,
            )
            self.decision_log.log(
                hotel_time=self.state.hotel_time,
                decision_type="clean",
                inputs={"room": task.room, "urgent": task.urgent, "deadline_at": task.deadline_at},
                chosen_action={"room": task.room},
                reason=task.reason,
                source="rules",
                api_result=api_res,
            )
            self.state.save_cache()

    def _process_repairs(self) -> None:
        """Start queued repair jobs respecting MAX_ACTIVE_REPAIRERS=1."""
        with self.state.lock:
            if len(self.state.active_repairers) >= MAX_ACTIVE_REPAIRERS:
                return
        candidates = self.state.next_repair_candidates()
        if not candidates:
            return

        task = candidates[0]
        if task.room is None:
            return
        ok, msg = self.state.validate_repair(task.room)
        if not ok:
            self.logger.debug("Skipped repair %s: %s", task.room, msg)
            return

        with self.state.lock:
            raw_room = self.state.rooms[task.room].raw_id
        try:
            api_res = self.api.repair(raw_room)
        except ApiError as exc:
            self.logger.error("Failed POST /repair %s: %s", task.room, exc)
            return

        with self.state.lock:
            task.in_progress = True
            task.started_at = self.state.hotel_time
            self.state.active_repairers[task.room] = self.state.hotel_time
            self.state.metrics.repairs_started += 1

        self.logger.info(
            "Started repair on room %s (safety=%s, deadline=%s): %s",
            task.room,
            task.is_safety,
            task.deadline_at,
            task.issue,
        )
        self.decision_log.log(
            hotel_time=self.state.hotel_time,
            decision_type="repair",
            inputs={"room": task.room, "issue": task.issue, "is_safety": task.is_safety},
            chosen_action={"room": task.room},
            reason=f"Repair queued for {task.issue}",
            source="rules",
            api_result=api_res,
        )
        self.state.save_cache()

    # ------------------------------------------------------------------
    # Monitoring, Deadlines, Watchdog & Periodic Summary
    # ------------------------------------------------------------------

    def _check_deadlines(self) -> None:
        """Warn when < 25% deadline time remains; record missed deadlines."""
        with self.state.lock:
            ht = self.state.hotel_time
            anchor = self.state.anchor_date

            checks: list[tuple[str, str, float]] = []
            for m in self.state.messages.values():
                if not m.replied and m.message_id not in self.state.replied_message_ids:
                    total = MSG_SAFETY_DEADLINE_HOTEL_MIN if m.is_safety else MSG_NORMAL_DEADLINE_HOTEL_MIN
                    checks.append((f"msg:{m.message_id}", m.deadline_at, total))
            for c in self.state.cleaning_queue.values():
                if not c.in_progress:
                    checks.append((f"clean:{c.room}", c.deadline_at, CLEAN_DEADLINE_HOTEL_MIN))
            for r in self.state.repair_queue.values():
                if not r.in_progress and r.room:
                    checks.append((f"repair:{r.room}", r.deadline_at, REPAIR_DEADLINE_HOTEL_MIN))
            for bk in self.state.bookings.values():
                if bk.status == "arrived" and bk.room is None and bk.arrived_at:
                    dl = add_hotel_minutes(bk.arrived_at, ARRIVAL_WAIT_LIMIT_HOTEL_MIN, anchor_date=anchor)
                    checks.append((f"arrival:{bk.booking_id}", dl, ARRIVAL_WAIT_LIMIT_HOTEL_MIN))

        for key, dl, total_mins in checks:
            rem = hotel_minutes_diff(dl, ht, anchor_date=anchor)
            if rem is None:
                continue
            if rem < 0 and key not in self._missed_counted:
                self._missed_counted.add(key)
                with self.state.lock:
                    self.state.metrics.missed_deadlines += 1
                self.logger.error(
                    "DEADLINE MISSED for %s (overdue by %.1f hotel min)",
                    key,
                    abs(rem),
                    extra={"deadline_risk": True},
                )
            elif 0 <= rem < (0.25 * total_mins) and key not in self._warned_deadlines:
                self._warned_deadlines.add(key)
                self.logger.warning(
                    "DEADLINE AT RISK for %s: %.1f hotel min left (<25%%)",
                    key,
                    rem,
                    extra={"deadline_risk": True},
                )

    def _print_status_summary(self) -> None:
        now = time.monotonic()
        if now - self._last_summary_wall < 10.0:
            return
        self._last_summary_wall = now

        with self.state.lock:
            free_clean = len(self.state.free_clean_rooms())
            dirty = sum(1 for r in self.state.rooms.values() if not r.clean)
            active_c = list(self.state.active_cleaners.keys())
            active_r = list(self.state.active_repairers.keys())
            pending_msgs: list[str] = []
            for m in self.state.messages.values():
                if not m.replied and m.message_id not in self.state.replied_message_ids:
                    rem = hotel_minutes_diff(
                        m.deadline_at, self.state.hotel_time, anchor_date=self.state.anchor_date
                    )
                    rem_lbl = f"{rem:.0f}m" if rem is not None else "?m"
                    pending_msgs.append(f"{m.message_id}({rem_lbl})")
            unassigned = [
                f"{b.booking_id}({b.status})"
                for b in self.state.bookings.values()
                if b.status in ("arrived", "confirmed") and b.room is None
            ]
            upcoming = [b.booking_id for b in self.state.upcoming_arrivals(120.0)]
            active_notices = [n for n in self.state.notices if not n.resolved]

        rl_stats = self.api.rate_limiter.stats()
        speed = self.state.time_tracker.speed_ratio()

        self.logger.info(
            "STATUS | free_clean=%d dirty=%d cleaners=%s(%d/%d) repair=%s(%d/%d) "
            "pending_msgs=%s unassigned=%s upcoming_2h=%s | ratio=%.1fx api_rps=%.1f (max=%.1f)",
            free_clean,
            dirty,
            active_c,
            len(active_c),
            MAX_ACTIVE_CLEANERS,
            active_r,
            len(active_r),
            MAX_ACTIVE_REPAIRERS,
            pending_msgs or "none",
            unassigned or "none",
            upcoming or "none",
            speed,
            rl_stats.current_rps,
            rl_stats.max_observed_rps,
        )
        for n in active_notices:
            rem_str = ""
            if n.deadline_at:
                rem = hotel_minutes_diff(n.deadline_at, self.state.hotel_time, anchor_date=self.state.anchor_date)
                if rem is not None:
                    rem_str = f" | {rem:.0f} hotel min remaining"
            log_notice(
                self.logger,
                f"PINNED NOTICE #{n.event_id}{rem_str}: {n.text} | todos={n.manual_todos}",
            )

    def _refresh_periodic_snapshots(self) -> None:
        now = time.monotonic()
        if now - self._last_rooms_poll >= 7.0:
            self._last_rooms_poll = now
            try:
                rooms = self.api.get_rooms()
                reconciled = self.state.apply_rooms_snapshot(rooms)
                for note in reconciled:
                    self.logger.info("Periodic /rooms sync: %s", note)
                self._recover_rejected_arrivals()
            except ApiError as exc:
                self.logger.warning("Periodic /rooms refresh failed: %s", exc)

        cur_hour = self.state.current_hour()
        if cur_hour is not None and cur_hour != self.state.last_bookings_snapshot_hour:
            try:
                bookings = self.api.get_bookings()
                self.logger.debug("Hourly /bookings snapshot (%d items): %s", len(bookings), bookings[:3])
                notes = self.state.apply_bookings_snapshot(bookings)
                self.state.last_bookings_snapshot_hour = cur_hour
                self.logger.info(
                    "Hourly /bookings sync: snapshot=%d new=%d",
                    len(bookings),
                    len(notes),
                )
                for note in notes:
                    self.logger.info("Hourly /bookings sync: %s", note)
            except ApiError as exc:
                self.logger.warning("Hourly /bookings refresh failed: %s", exc)

        if now - self._last_status_poll >= 10.0:
            self._last_status_poll = now
            try:
                status = self.api.get_status()
                self.state.update_hotel_time(status.get("hotel_time"))
                if status.get("finished"):
                    self.state.finished = True
            except ApiError as exc:
                self.logger.warning("Periodic /status check failed: %s", exc)

    # ------------------------------------------------------------------
    # Main Loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Run the autonomous loop until status.finished is true or interrupted."""
        while not self.state.finished:
            tick_start = time.monotonic()
            try:
                # 1. Poll events and process them in order (notices banner immediately inside)
                try:
                    events, next_cursor = self.api.drain_events(after=self.state.event_cursor)
                    for ev in events:
                        try:
                            self._process_single_event(ev)
                        except Exception as ev_exc:
                            self.logger.exception(
                                "Failed processing event %s (continuing remaining events): %s",
                                ev.get("event_id"),
                                ev_exc,
                            )
                    self.state.event_cursor = max(self.state.event_cursor, next_cursor)
                except ApiHttpError as exc:
                    if exc.status_code == 410:
                        self.logger.info("GET /events returned 410 (hotel day over); checking /status")
                        try:
                            st = self.api.get_status()
                            self.state.update_hotel_time(st.get("hotel_time"))
                            if st.get("finished"):
                                self.state.finished = True
                                break
                        except ApiError:
                            self.state.finished = True
                            break
                    else:
                        self.logger.warning("Event poll HTTP error (loop continuing): %s", exc)
                except ApiError as exc:
                    self.logger.warning("Event poll error (loop continuing): %s", exc)

                # 2. Consume any manual overrides from operator
                self._consume_manual_commands()

                # 3. Periodic /rooms, hourly /bookings, /status
                self._refresh_periodic_snapshots()

                # 4. Watchdog: warn if no events processed for 15s
                idle_s = time.monotonic() - self.state.last_event_wall_time
                if idle_s >= 15.0 and (time.monotonic() - self._last_watchdog_warn) >= 15.0:
                    self._last_watchdog_warn = time.monotonic()
                    self.logger.warning("Watchdog: no events processed for %.1fs", idle_s)

                # 5. Parse comments & collect async AI decisions
                for stage_name, stage_fn in (
                    ("parse_pending_comments", self._parse_pending_comments),
                    ("collect_message_futures", self._collect_message_futures),
                    ("enforce_active_notices", self._enforce_active_notices),
                    ("safety_replies", lambda: self._process_replies(safety_only=True)),
                    ("process_arrivals", self._process_arrivals),
                    ("process_cleaning", self._process_cleaning),
                    ("process_repairs", self._process_repairs),
                    ("normal_replies", lambda: self._process_replies(safety_only=False)),
                    ("process_preassignments", self._process_preassignments),
                    ("check_deadlines", self._check_deadlines),
                    ("print_status_summary", self._print_status_summary),
                ):
                    try:
                        stage_fn()
                    except Exception as exc:
                        self.logger.exception("Stage %s failed (isolated, continuing): %s", stage_name, exc)

            except Exception as exc:
                self.logger.exception("Unhandled tick error (recovered, loop continuing): %s", exc)

            # Adaptive poll interval ~1.0-1.5s respecting rate budget
            elapsed = time.monotonic() - tick_start
            sleep_s = max(0.25, 1.2 - elapsed)
            time.sleep(sleep_s)

    def print_final_summary(self) -> None:
        """Print end-of-day operational summary."""
        self.state.save_cache()
        m = self.state.metrics
        rl = self.api.rate_limiter.stats()
        notice_outcomes = [
            {
                "event_id": n.event_id,
                "resolved": n.resolved,
                "summary": n.summary,
                "actions": n.actions_taken,
                "manual_todos": n.manual_todos,
            }
            for n in self.state.notices
        ]
        summary_lines = [
            "============================================================",
            f"HOTEL DAY SUMMARY (final hotel_time={self.state.hotel_time}, finished={self.state.finished})",
            f"  Assignments      : {m.assignments}",
            f"  Moves            : {m.moves}",
            f"  Cleans           : started={m.cleans_started}, finished={m.cleans_finished}",
            f"  Repairs          : started={m.repairs_started}, finished={m.repairs_finished}",
            f"  Replies sent     : {m.replies_sent} (escalations={m.escalations})",
            f"  Missed deadlines : {m.missed_deadlines}",
            f"  Notices received : {m.notices_received}",
            f"  API requests     : total={rl.total_requests}, max_observed_rps={rl.max_observed_rps:.1f}",
            f"  Notice outcomes  : {json.dumps(notice_outcomes, ensure_ascii=False)}",
            "============================================================",
        ]
        print("\n" + "\n".join(summary_lines) + "\n", flush=True)
        for line in summary_lines:
            self.logger.info(line)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous Hotel Operations Bot")
    parser.add_argument("--dry-run", action="store_true", help="Log decisions without sending POST requests")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM and run deterministic rules only")
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG console logging")
    parser.add_argument("--resume", action="store_true", help="Resume from state_cache.json and resync")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv(override=False)
    args = parse_args(argv)

    import os

    if not args.resume:
        for old_log in ("hotel_run.log", "decisions.jsonl", "notices.log"):
            try:
                Path(old_log).unlink(missing_ok=True)
            except OSError:
                pass

    log_level = os.getenv("LOG_LEVEL", "INFO")
    logger = setup_logging(log_level=log_level, verbose=args.verbose)
    decision_log = DecisionLogger("decisions.jsonl")
    notice_presenter = NoticePresenter("notices.log")
    state = HotelState(cache_path="state_cache.json", logger=logging.getLogger("hotel.state"))
    set_hotel_time_getter(state.current_hhmm)

    try:
        api = ApiClient(
            dry_run=args.dry_run,
            on_hotel_time=state.update_hotel_time,
            logger=logging.getLogger("hotel.api"),
        )
    except ApiError as exc:
        logger.error("Startup configuration failed: %s", exc)
        return 1

    ai = AiEngine(disable_llm=args.no_llm, logger=logging.getLogger("hotel.ai"))
    bot = HotelBot(
        api=api,
        state=state,
        ai=ai,
        decision_log=decision_log,
        notice_presenter=notice_presenter,
        logger=logging.getLogger("hotel.bot"),
    )

    try:
        bot.startup_sync(resume=args.resume)
        if not state.finished:
            bot.run()
    except KeyboardInterrupt:
        logger.warning("Interrupted by operator (KeyboardInterrupt); shutting down cleanly...")
    except Exception as exc:
        logger.exception("Fatal error in HotelBot: %s", exc)
        return 1
    finally:
        bot.print_final_summary()
        ai.shutdown()

    return 0


if __name__ == "__main__":
    sys.exit(main())
