"""Operator CLI and interactive REPL for manual hotel interventions while main.py runs."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from ai_engine import AiEngine
from api_client import ApiClient, ApiError
from hotel_state import (
    ROOM_TYPE_RANK,
    TOPIC_WHITELIST,
    HotelState,
    hotel_minutes_diff,
    normalize_room_id,
    room_floor,
    room_type_from_number,
)

MANUAL_COMMANDS_FILE = Path("manual_commands.jsonl")
STATE_CACHE_FILE = Path("state_cache.json")


def _load_local_state() -> HotelState:
    st = HotelState(cache_path=STATE_CACHE_FILE)
    st.load_cache()
    return st


def _append_manual_command(record: dict[str, Any], path: Optional[Path] = None) -> None:
    target = path or MANUAL_COMMANDS_FILE
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _confirm_risky(warnings: list[str], *, force: bool, yes: bool) -> bool:
    for w in warnings:
        print(f"WARNING [SAFETY/RULE CHECK]: {w}", file=sys.stderr)
    if not force:
        print(
            "Aborted: pass --force to override safety/rule warnings.",
            file=sys.stderr,
        )
        return False
    if yes:
        return True
    if not sys.stdin.isatty():
        print("Aborted: non-interactive terminal requires --yes with --force.", file=sys.stderr)
        return False
    ans = input("Type YES to execute despite warnings: ").strip()
    return ans == "YES"


def _cmd_assign(api: ApiClient, args: argparse.Namespace, *, is_move: bool = False) -> int:
    st = _load_local_state()
    r_id = normalize_room_id(args.room)
    b_id = args.booking.strip()

    # Validate against live /rooms + cached booking
    try:
        live_rooms = api.get_rooms()
        st.apply_rooms_snapshot(live_rooms)
    except ApiError as exc:
        print(f"Warning: could not fetch live /rooms ({exc}); validating against local cache.")

    if not st.bookings:
        try:
            st.apply_bookings_snapshot(api.get_bookings())
        except ApiError:
            pass

    claims = st._active_room_claims(exclude_booking_id=b_id)
    displaced_bid: Optional[str] = None
    warnings: list[str] = []
    rm = st.rooms.get(r_id)
    if rm is None:
        warnings.append(f"Room {r_id} is not in known 20-room inventory.")
    else:
        if rm.blocked or rm.floor in st.blocked_floors:
            warnings.append(f"Room {r_id} is marked BLOCKED ({rm.blocked_reason or st.blocked_floors.get(rm.floor)}).")
        if rm.occupied_by and rm.occupied_by != b_id:
            warnings.append(f"Room {r_id} is currently occupied by {rm.occupied_by}.")
        elif r_id in claims:
            claim_bid = claims[r_id]
            claim_bk = st.bookings.get(claim_bid)
            guest_lbl = claim_bk.guest if claim_bk and claim_bk.guest else claim_bid
            status_lbl = claim_bk.status if claim_bk else "unknown"
            displaced_bid = claim_bid
            warnings.append(
                f"Room {r_id} is already pre-assigned/claimed by {claim_bid} ({guest_lbl}, status={status_lbl})."
            )
        if not rm.clean:
            warnings.append(f"Room {r_id} is currently DIRTY.")

    bk = st.bookings.get(b_id)
    if bk is not None:
        if bk.status in ("cancelled", "checked_out"):
            warnings.append(f"Booking {b_id} status is {bk.status}.")
        if bk.status == "checked_in" and bk.room and bk.room != r_id and not is_move:
            warnings.append(f"Booking {b_id} is already checked into {bk.room}; use 'move' or --force.")
        if rm is not None:
            if ROOM_TYPE_RANK.get(rm.room_type, 1) < ROOM_TYPE_RANK.get(bk.room_type, 1):
                warnings.append(
                    f"DOWNGRADE: room {r_id} ({rm.room_type}) < booked ({bk.room_type})."
                )
            if st.effective_step_free(bk) and rm.floor != 1:
                warnings.append(f"STEP_FREE VIOLATION: {b_id} requires floor 1, got floor {rm.floor}.")
    else:
        # Still check room geometry if booking unknown locally
        try:
            _ = room_floor(r_id)
            _ = room_type_from_number(r_id)
        except ValueError:
            warnings.append(f"Invalid room format: {r_id}")

    if warnings and not _confirm_risky(warnings, force=args.force, yes=args.yes):
        return 2

    # If overriding a pre-assigned room, relocate that upcoming booking on the server FIRST
    if displaced_bid is not None and (rm is None or rm.occupied_by is None):
        claim_bk = st.bookings.get(displaced_bid)
        if claim_bk is not None and claim_bk.status in ("confirmed", "arrived"):
            if rm is not None:
                rm.occupied_by = b_id
            claim_bk.room = None
            claim_bk.planned_room = None
            sel = st.select_room_for_booking(displaced_bid)
            if sel.selected_room and sel.selected_room != r_id:
                ok_alt, _ = st.validate_assign(displaced_bid, sel.selected_room)
                if ok_alt:
                    alt_raw = st.rooms[sel.selected_room].raw_id
                    try:
                        alt_res = api.assign(displaced_bid, alt_raw)
                        claim_bk.room = sel.selected_room
                        print(
                            f"Relocated upcoming booking {displaced_bid} from {r_id} -> {sel.selected_room} first: "
                            + json.dumps(alt_res, ensure_ascii=False)
                        )
                        _append_manual_command(
                            {
                                "action": "assign",
                                "booking_id": displaced_bid,
                                "room": sel.selected_room,
                                "reason": f"Auto-relocated from {r_id} before manual {b_id} assignment",
                            }
                        )
                    except ApiError as exc:
                        print(
                            f"Warning: could not relocate {displaced_bid} from {r_id} before assigning {b_id}: {exc}",
                            file=sys.stderr,
                        )

    raw_room = rm.raw_id if rm is not None else r_id
    res = api.assign(b_id, raw_room)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    _append_manual_command(
        {
            "action": "move" if is_move else "assign",
            "booking_id": b_id,
            "room": r_id,
            "reason": getattr(args, "reason", "manual override"),
        }
    )
    return 0


def _cmd_clean(api: ApiClient, args: argparse.Namespace) -> int:
    st = _load_local_state()
    r_id = normalize_room_id(args.room)
    try:
        live_rooms = api.get_rooms()
        st.apply_rooms_snapshot(live_rooms)
    except ApiError as exc:
        print(f"Warning: could not fetch live /rooms ({exc}); validating against local cache.")

    warnings: list[str] = []
    rm = st.rooms.get(r_id)
    if rm is None:
        warnings.append(f"Unknown room {r_id}.")
    else:
        if rm.occupied_by is not None:
            warnings.append(f"Room {r_id} is OCCUPIED by {rm.occupied_by}! Never send cleaner into occupied room.")
        if rm.clean:
            warnings.append(f"Room {r_id} is already clean.")
        if rm.cleaner_inside or r_id in st.active_cleaners:
            warnings.append(f"Cleaner already active inside {r_id}.")
        if len(st.active_cleaners) >= 2:
            warnings.append(f"Max cleaners already active ({list(st.active_cleaners.keys())}).")
        if rm.blocked or rm.floor in st.blocked_floors:
            warnings.append(f"Room {r_id} is blocked.")

    if warnings and not _confirm_risky(warnings, force=args.force, yes=args.yes):
        return 2

    raw_room = rm.raw_id if rm is not None else r_id
    res = api.clean(raw_room)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    _append_manual_command({"action": "clean", "room": r_id})
    return 0


def _cmd_repair(api: ApiClient, args: argparse.Namespace) -> int:
    st = _load_local_state()
    r_id = normalize_room_id(args.room)
    warnings: list[str] = []
    rm = st.rooms.get(r_id)
    if rm is None:
        warnings.append(f"Unknown room {r_id}.")
    if len(st.active_repairers) >= 1 and r_id not in st.active_repairers:
        warnings.append(f"Repairer already active on {list(st.active_repairers.keys())}.")

    if warnings and not _confirm_risky(warnings, force=args.force, yes=args.yes):
        return 2

    raw_room = rm.raw_id if rm is not None else r_id
    res = api.repair(raw_room)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    _append_manual_command({"action": "repair", "room": r_id})
    return 0


def _cmd_reply(api: ApiClient, args: argparse.Namespace) -> int:
    st = _load_local_state()
    m_id = args.message.strip()
    raw_topics = [t.strip().lower() for t in args.topics.split(",") if t.strip()]
    invalid = [t for t in raw_topics if t not in TOPIC_WHITELIST]
    if invalid:
        print(f"ERROR: Invalid topics {invalid}. Allowed: {list(TOPIC_WHITELIST)}", file=sys.stderr)
        return 2
    topics = AiEngine.validate_topics(raw_topics)
    computed_escalate = AiEngine.compute_escalate(topics)

    warnings: list[str] = []
    if m_id in st.replied_message_ids:
        warnings.append(f"Message {m_id} was ALREADY replied to (API allows one reply per message).")
    if AiEngine.contains_refund_promise(args.text):
        warnings.append("Reply text appears to promise/imply a refund or compensation!")
    if len(args.text) > 400:
        warnings.append(f"Reply text exceeds 400 chars ({len(args.text)} chars).")

    escalate = computed_escalate
    if args.escalate is not None and bool(args.escalate) != computed_escalate:
        warnings.append(
            f"--escalate={args.escalate} disagrees with deterministic rule ({computed_escalate} for topics={topics})."
        )
        if args.force:
            escalate = bool(args.escalate)

    if warnings and not _confirm_risky(warnings, force=args.force, yes=args.yes):
        return 2

    res = api.reply(m_id, args.text, topics, escalate)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    _append_manual_command(
        {
            "action": "reply",
            "message_id": m_id,
            "text": args.text,
            "topics": topics,
            "escalate": escalate,
        }
    )
    return 0


def _cmd_status(api: ApiClient, _args: argparse.Namespace) -> int:
    st = _load_local_state()
    status = api.get_status()
    rooms = api.get_rooms()
    st.update_hotel_time(status.get("hotel_time"))
    st.apply_rooms_snapshot(rooms)

    free_clean = [r.room for r in st.free_clean_rooms()]
    dirty = [r.room for r in st.rooms.values() if not r.clean]
    occupied = {r.room: r.occupied_by for r in st.rooms.values() if r.occupied_by}
    pending_msgs = [
        {
            "message_id": m.message_id,
            "booking_id": m.booking_id,
            "mins_left": hotel_minutes_diff(m.deadline_at, st.hotel_time, anchor_date=st.anchor_date),
            "text": m.text[:80],
        }
        for m in st.messages.values()
        if not m.replied and m.message_id not in st.replied_message_ids
    ]
    active_notices = [n.to_dict() for n in st.notices if not n.resolved]

    out = {
        "hotel_time": st.hotel_time,
        "finished": status.get("finished"),
        "free_clean_rooms": free_clean,
        "dirty_rooms": dirty,
        "occupied_rooms": occupied,
        "blocked_floors": st.blocked_floors,
        "blocked_rooms": {r: rm.blocked_reason for r, rm in st.rooms.items() if rm.blocked},
        "active_cleaners": st.active_cleaners,
        "active_repairers": st.active_repairers,
        "pending_messages": pending_msgs,
        "active_notices": active_notices,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def _cmd_rooms(api: ApiClient, _args: argparse.Namespace) -> int:
    print(json.dumps(api.get_rooms(), indent=2, ensure_ascii=False))
    return 0


def _cmd_bookings(api: ApiClient, _args: argparse.Namespace) -> int:
    print(json.dumps(api.get_bookings(), indent=2, ensure_ascii=False))
    return 0


def _cmd_events(api: ApiClient, args: argparse.Namespace) -> int:
    print(json.dumps(api.get_events(after=args.after), indent=2, ensure_ascii=False))
    return 0


def _cmd_block_room(args: argparse.Namespace) -> int:
    r_id = normalize_room_id(args.room)
    _append_manual_command({"action": "block_room", "room": r_id, "reason": args.reason})
    print(f"Queued block_room for {r_id} ({args.reason})")
    return 0


def _cmd_unblock_room(args: argparse.Namespace) -> int:
    r_id = normalize_room_id(args.room)
    _append_manual_command({"action": "unblock_room", "room": r_id})
    print(f"Queued unblock_room for {r_id}")
    return 0


def _cmd_resolve_notice(_args: argparse.Namespace) -> int:
    _append_manual_command({"action": "resolve_notice"})
    print("Queued resolve_notice")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manual_override.py",
        description="Manual override CLI for live Hotel Operations Bot",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_assign = sub.add_parser("assign", help="Assign a room to a booking")
    p_assign.add_argument("--booking", required=True)
    p_assign.add_argument("--room", required=True)
    p_assign.add_argument("--force", action="store_true")
    p_assign.add_argument("--yes", action="store_true")

    p_move = sub.add_parser("move", help="Move a checked-in guest to a new room")
    p_move.add_argument("--booking", required=True)
    p_move.add_argument("--room", required=True)
    p_move.add_argument("--reason", default="manual operator move")
    p_move.add_argument("--force", action="store_true")
    p_move.add_argument("--yes", action="store_true")

    p_clean = sub.add_parser("clean", help="Send cleaner to a room")
    p_clean.add_argument("--room", required=True)
    p_clean.add_argument("--force", action="store_true")
    p_clean.add_argument("--yes", action="store_true")

    p_repair = sub.add_parser("repair", help="Send repairer to a room")
    p_repair.add_argument("--room", required=True)
    p_repair.add_argument("--force", action="store_true")
    p_repair.add_argument("--yes", action="store_true")

    p_reply = sub.add_parser("reply", help="Reply to a guest message")
    p_reply.add_argument("--message", required=True)
    p_reply.add_argument("--text", required=True)
    p_reply.add_argument("--topics", required=True, help="Comma-separated topics from whitelist")
    p_reply.add_argument("--escalate", dest="escalate", action="store_true", default=None)
    p_reply.add_argument("--no-escalate", dest="escalate", action="store_false")
    p_reply.add_argument("--force", action="store_true")
    p_reply.add_argument("--yes", action="store_true")

    sub.add_parser("status", help="Show live hotel status, rooms, and pending tasks")
    sub.add_parser("rooms", help="Fetch raw GET /rooms")
    sub.add_parser("bookings", help="Fetch raw GET /bookings")

    p_events = sub.add_parser("events", help="Fetch GET /events?after=N")
    p_events.add_argument("--after", type=int, default=0)

    p_blk = sub.add_parser("block-room", help="Mark room blocked in main.py")
    p_blk.add_argument("--room", required=True)
    p_blk.add_argument("--reason", default="manual block")

    p_ublk = sub.add_parser("unblock-room", help="Clear room block in main.py")
    p_ublk.add_argument("--room", required=True)

    sub.add_parser("resolve-notice", help="Mark active pinned notices resolved in main.py")
    sub.add_parser("interactive", help="Launch interactive REPL")

    return parser


def _dispatch(api: ApiClient, parser: argparse.ArgumentParser, argv: list[str]) -> int:
    args = parser.parse_args(argv)
    cmd = args.command
    if cmd == "assign":
        return _cmd_assign(api, args, is_move=False)
    if cmd == "move":
        return _cmd_assign(api, args, is_move=True)
    if cmd == "clean":
        return _cmd_clean(api, args)
    if cmd == "repair":
        return _cmd_repair(api, args)
    if cmd == "reply":
        return _cmd_reply(api, args)
    if cmd == "status":
        return _cmd_status(api, args)
    if cmd == "rooms":
        return _cmd_rooms(api, args)
    if cmd == "bookings":
        return _cmd_bookings(api, args)
    if cmd == "events":
        return _cmd_events(api, args)
    if cmd == "block-room":
        return _cmd_block_room(args)
    if cmd == "unblock-room":
        return _cmd_unblock_room(args)
    if cmd == "resolve-notice":
        return _cmd_resolve_notice(args)
    if cmd == "interactive":
        return _run_repl(api, parser)
    return 1


def _run_repl(api: ApiClient, parser: argparse.ArgumentParser) -> int:
    print("Hotel Manual Override REPL. Type 'help' or 'exit'.")
    while True:
        try:
            line = input("override> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in ("exit", "quit", "q"):
            return 0
        if line == "help":
            parser.print_help()
            continue
        try:
            tokens = shlex.split(line)
            if tokens[0] == "interactive":
                print("Already in interactive mode.")
                continue
            _dispatch(api, parser, tokens)
        except SystemExit:
            # argparse prints usage and raises SystemExit on bad args
            continue
        except ApiError as exc:
            print(f"API ERROR: {exc}", file=sys.stderr)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv(override=False)
    parser = build_parser()
    try:
        args_list = argv if argv is not None else sys.argv[1:]
        args = parser.parse_args(args_list)
    except SystemExit as exc:
        return int(exc.code or 0)

    # Local-only commands don't even require network if needed, though ApiClient is <50ms
    if args.command == "block-room":
        return _cmd_block_room(args)
    if args.command == "unblock-room":
        return _cmd_unblock_room(args)
    if args.command == "resolve-notice":
        return _cmd_resolve_notice(args)

    try:
        api = ApiClient()
    except ApiError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        return _dispatch(api, parser, args_list)
    except ApiError as exc:
        print(f"API ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
