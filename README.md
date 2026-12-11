# Autonomous Hotel Operations Bot

Production-grade Python bot that manages a 20-room simulated hotel across a full hotel day (`06:00`–`22:00`) via REST API, with deterministic rule guarantees, optional LLM assistance (Groq / OpenAI), mid-day notice handling, live manual operator overrides, and full audit logging.

---

## 1. Setup

1. **Create and activate a virtual environment (optional) & install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Create `.env` from `.env.example`:**
   ```bash
   cp .env.example .env
   ```
   Fill in `HOTEL_API_KEY` (required) and optionally `GROQ_API_KEY` or `OPENAI_API_KEY`.
   If no LLM key is provided, the bot automatically runs 100% on the deterministic rule engine.

3. **Keep secrets and runtime artifacts out of git (`.gitignore`):**
   Exclude `.env`, `state_cache.json`, `hotel_run.log`, `decisions.jsonl`, `notices.log`, `manual_commands.jsonl`, and `.hotel_api_ratelimit.lock`.

---

## 2. Running the Bot (Practice vs Final)

The bot dynamically measures the `hotel_time / real_time` speed ratio at runtime from consecutive API responses (~80x in the 12-minute practice run, ~16x in the 60-minute final run), so no flags need changing between runs.

- **Normal autonomous run (LLM if key present, else rules):**
  ```bash
  python main.py
  ```
- **Deterministic rules only (no external LLM calls):**
  ```bash
  python main.py --no-llm
  ```
- **Dry-run (read live server state and log all decisions without POSTing):**
  ```bash
  python main.py --dry-run
  ```
- **Resume after crash/restart (loads `state_cache.json` and re-syncs with server):**
  ```bash
  python main.py --resume
  ```
- **Verbose debug console logging:**
  ```bash
  python main.py --verbose
  ```

---

## 3. Architecture

```text
+-------------------------------------------------------------------+
|                             main.py                               |
|  Event Poller -> Notice Banner/Handler -> Priority Tick Loop      |
|  Periodic /rooms & hourly /bookings sync -> Status & Deadlines    |
+-------+-------------------------+-------------------------+-------+
        |                         |                         |
        v                         v                         v
+---------------+       +-----------------+       +-----------------+
| api_client.py |       | hotel_state.py  |       |  ai_engine.py   |
| - 0.25s cross-|       | - RLock state   |       | - Groq / OpenAI |
|   proc limiter|       | - Provenance    |       | - Tool-calling  |
| - Retries/429 |       | - Room scoring  |       | - Circuit break |
| - hotel_time  |       | - Hard guards   |       | - Rules fallback|
+-------+-------+       +--------+--------+       +-----------------+
        ^                        ^
        |  (shared lock file)    | (manual_commands.jsonl)
+-------+------------------------+--------+
|           manual_override.py            |
|  Operator CLI & interactive REPL        |
+-----------------------------------------+
```

---

## 4. Decision Priority Order

Each tick executes in strict priority order:
1. **Notice actions** (banner + bell + tool-calling agent / rules fallback immediately on event)
2. **Safety replies** (messages with `safety` topic, 30 hotel-minute deadline)
3. **Arrivals needing rooms** (`guest.arrived` without a valid room; 30 hotel-minute wait limit; triggers urgent clean if no clean room free)
4. **Cleaning** (urgent queue jumps first, then earliest 4-hour deadline, max 2 cleaners, fresh `GET /rooms` check before every `POST /clean`)
5. **Repairs** (safety-related first, then earliest 2-hour deadline, max 1 repairer)
6. **Normal replies** (non-safety messages, 2 hotel-hour deadline, single reply guaranteed)
7. **Pre-assignment** (proactively assigns bookings arriving within ~2 hotel hours while reserving floor-1 rooms for `step_free` demand)

---

## 5. How State Synchronization Works

- **Startup:** Calls `GET /status`, `GET /rooms`, `GET /bookings`, then drains `GET /events?after=0` page by page (`50` events per page until `< 50` or `next` stops advancing), and reconciles against `/rooms`.
- **Hourly `/bookings` is stale between hours:** `HotelState` tracks `field_event_ids` per booking field (`status`, `room`, `room_type`, `step_free`, `children`, `comment`, etc.). Event updates set provenance > 0 so an hourly snapshot can **never** overwrite a newer `booking.cancelled`, `booking.changed`, or `guest.checked_out` event.
- **`GET /rooms` ground truth:** Refreshed every ~7 seconds and immediately before every `POST /clean`. Reconciles `occupied_by`, `clean`, and `cleaner_inside` against local active cleaner tracking.
- **Persistence:** `state_cache.json` persists the event cursor, replied message IDs, assignments, queues, blocked rooms/floors, and notice state so `--resume` never double-replies or double-assigns.

---

## 6. How LLM & Deterministic Fallback Interact

- Every AI task (`parse_comment`, `process_message`, `interpret_notice`) runs the **deterministic rule engine** either alongside or as a guaranteed fallback.
- LLM calls use short timeouts (`7s`), run on a background `ThreadPoolExecutor` so the polling loop never stalls, and pass through strict JSON schema validation.
- **Circuit breaker:** After 3 consecutive LLM failures, the circuit opens for 60 seconds and all calls fall back seamlessly to deterministic rules.
- **Hard invariants never rely on the LLM:**
  - `escalate` is always recomputed deterministically as `("refund" in topics) or ("safety" in topics)`.
  - `topics` are filtered to the 8-topic whitelist (fallback `["question"]`).
  - Regex safety guards block any reply promising or implying refunds, compensation, or discounts.
  - Every notice action (assign, move, clean, repair, block) passes `HotelState.validate_*` before execution.

---

## 7. Using `manual_override.py` During a Mid-Day Notice

Run in a second terminal while `main.py` is running:

```bash
# Inspect live status, pending messages, and pinned notices
python manual_override.py status

# Inspect raw rooms or bookings
python manual_override.py rooms
python manual_override.py bookings

# Move a checked-in guest to another room
python manual_override.py move --booking B12 --room 302 --reason "Pipe leak on floor 2"

# Assign, clean, repair, or reply manually
python manual_override.py assign --booking B15 --room 103
python manual_override.py clean --room 204
python manual_override.py repair --room 201
python manual_override.py reply --message M9 --text "Help is on the way and a manager has been alerted." --topics safety

# Mark a room blocked/unblocked or clear pinned notice banner
python manual_override.py block-room --room 201 --reason "Flooded"
python manual_override.py resolve-notice

# Or launch an interactive REPL
python manual_override.py interactive
```

- Safety/rule violations (e.g., downgrade, `step_free` off floor 1, cleaning an occupied room, double-replying) are blocked unless `--force` (plus confirmation or `--yes`) is passed.
- Executed manual commands are written to `manual_commands.jsonl`, which `main.py` ingests on the next tick so local state and cleaner/repairer counters stay synchronized.

---

## 8. Rate-Limiting Guarantee (< 5 req/s)

- `GlobalRateLimiter` enforces `min_interval_s = 0.25s` (max `4.0 req/s`, safely below the `5 req/s` limit) using:
  1. An in-process `threading.Lock` + `time.monotonic()` spacing across all threads.
  2. A cross-process file lock (`.hotel_api_ratelimit.lock`) reserving wall-clock request slots shared between `main.py` and `manual_override.py`.
- `429`, `5xx`, timeouts, and connection errors automatically retry up to 5 times with exponential backoff + jitter (honoring `Retry-After` if present).

---

## 9. How to Explain My Run on Camera

1. **"What did the bot do?"**
   - Show the end-of-day summary printed by `main.py` (assignments, moves, cleans, repairs, replies, escalations, missed deadlines, max observed RPS).
   - Open `decisions.jsonl` to walk through concrete decisions—each line has `hotel_time`, `type`, `candidates` with score breakdowns, `chosen_action`, `reason`, `source` (`llm` or `rules`), and `api_result`.

2. **"What went wrong or what edge case happened, and how did it recover?"**
   - Search `hotel_run.log` for `WARNING`, `ERROR`, `reconciled`, `DEADLINE`, `Fallback`, or `429`:
     - Rate limits / transient errors: show retry/backoff logs in `hotel_run.log`.
     - State mismatches (e.g., stale `/bookings` vs newer events, or `/rooms` reconciliation): show `reconciled` log lines proving `/rooms` physical state and event provenance kept truth intact.
     - LLM failure or circuit breaker: show automatic fallback to `source="rules"` without dropping a deadline.

3. **"How did it handle the mid-day notice?"**
   - Show `notices.log` (exact `hotel_time`, detected deadline, full notice text).
   - Show `hotel_run.log` around `NOTICE` (the terminal banner, countdown warnings, the tool-calling plan or deterministic fallback, forced moves / room blocks validated against `step_free` and no-downgrade rules).
   - If you intervened manually, show the `manual_*` entries in `decisions.jsonl` and `manual_commands.jsonl` demonstrating seamless live coordination.
