# Autonomous Hotel Operations Agent

A fault-tolerant Python operations engine that autonomously manages a 20-room hotel across a simulated `06:00–22:00` operating day over a rate-limited REST API. It combines an event-sourced state machine, hard invariant validators, deterministic rule engines, optional LLM reasoning (Groq / OpenAI) with circuit breaking, and zero-downtime live operator overrides.

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Module Responsibilities](#module-responsibilities)
- [Core Engineering Design](#core-engineering-design)
  - [1. Fault-Isolated Priority Loop](#1-fault-isolated-priority-loop)
  - [2. Event-Sourced State & Field Provenance](#2-event-sourced-state--field-provenance)
  - [3. Constraint-First Room Allocation & Scoring](#3-constraint-first-room-allocation--scoring)
  - [4. Hybrid AI Engine & Deterministic Guardrails](#4-hybrid-ai-engine--deterministic-guardrails)
  - [5. Cross-Process Rate Limiting & API Resilience](#5-cross-process-rate-limiting--api-resilience)
  - [6. Auditability & Secret Redaction](#6-auditability--secret-redaction)
- [Quick Start](#quick-start)
- [CLI Usage](#cli-usage)
- [Live Operator Override (`manual_override.py`)](#live-operator-override-manual_overridepy)
- [Testing](#testing)

---

## System Architecture

```mermaid
flowchart TB
    subgraph External["External Services"]
        HOTEL["Hotel REST API<br/>(5 req/s cap, hourly /bookings,<br/>paginated /events, /rooms)"]
        LLM["LLM Provider API<br/>(Groq Primary + Fallback / OpenAI)"]
    end

    subgraph Runtime["Autonomous Control Plane (main.py)"]
        BOT["HotelBot Orchestrator<br/>(Stage-Isolated Priority Tick Loop)"]
        SYNC["Snapshot & Event Sync<br/>(drain_events + /rooms truth)"]
        AI["AiEngine (ai_engine.py)<br/>ThreadPoolExecutor + Circuit Breaker<br/>+ Deterministic Rule Engines"]
        STATE["HotelState (hotel_state.py)<br/>RLock, Field Provenance,<br/>Scoring & Hard Validators"]
        LOGS["Observability (logging_utils.py)<br/>hotel_run.log, decisions.jsonl,<br/>notices.log, ANSI Banner/Bell"]
    end

    subgraph Operator["Live Operator Plane (manual_override.py)"]
        CLI["Operator CLI & Interactive REPL"]
    end

    subgraph SharedIPC["Cross-Process Coordination"]
        RLLOCK[".hotel_api_ratelimit.lock<br/>(0.25s Slot Reservation)"]
        MANQ["manual_commands.jsonl<br/>(Append-Only Override Sync)"]
        CACHE["state_cache.json<br/>(Crash-Safe Resume State)"]
    end

    API["ApiClient (api_client.py)<br/>GlobalRateLimiter + Backoff/Jitter"]

    HOTEL <-->|"HTTPS JSON (10s timeout)"| API
    API <-->|"Slot Lock"| RLLOCK
    CLI -->|"Shared Client"| API
    CLI -->|"Write Actions"| MANQ
    MANQ -->|"Ingest Every Tick"| BOT

    BOT --> SYNC
    SYNC -->|"Events & Snapshots"| STATE
    BOT -->|"Async Comments / Messages / Notices"| AI
    AI <-->|"JSON / Tool-Calling (7s timeout)"| LLM
    BOT <-->|"Query / Validate / Mutate"| STATE
    STATE <-->|"Atomic Persist"| CACHE
    BOT -->|"Verified POST Actions"| API
    BOT --> LOGS
```

---

## Module Responsibilities

| File | Responsibility |
| :--- | :--- |
| `main.py` | Entry point (`HotelBot`). Drives startup reconciliation, continuous event polling, isolated priority stages, deadline monitoring, status summaries, and graceful `--resume` / `--dry-run` modes. |
| `hotel_state.py` | Thread-safe (`RLock`) single source of truth. Owns domain models (`Room`, `Booking`, `MessageRecord`, `NoticeRecord`, `CleanTask`, `RepairTask`), field-level provenance merging, deterministic room selection/scoring, concurrency queues, and hard action validators. |
| `ai_engine.py` | Hybrid intelligence layer. Executes comment parsing, message classification/drafting, and tool-calling notice interpretation via Groq (`openai/gpt-oss-120b` primary, `qwen/qwen3.8-27b` rate-limit fallback) or OpenAI, backed by a 60s circuit breaker and full deterministic rule equivalents. |
| `api_client.py` | Resilient HTTP client (`ApiClient`) with `GlobalRateLimiter`, automatic multi-page draining for `/events` and `/bookings`, exponential backoff with jitter (`429`/`5xx`/network), runtime `hotel_time` extraction, and observed RPS telemetry. |
| `manual_override.py` | Sub-second operator CLI and interactive REPL (`assign`, `move`, `clean`, `repair`, `reply`, `block-room`, `unblock-room`, `resolve-notice`, `status`, `rooms`, `bookings`, `events`). Shares the global rate limit and writes executed actions to `manual_commands.jsonl`. |
| `logging_utils.py` | Dual-clock console/file logger (`[HH:MM hotel | YYYY-MM-DD HH:MM:SS real]`), `DecisionLogger` (`decisions.jsonl`), `NoticePresenter` (boxed ANSI terminal banner, async bell, `notices.log`), and automatic API key/token redaction. |
| `tests/test_rules.py` | Unit and integration test suite covering room rules, provenance merging, AI safety guards, rate limiting, notice column expansion, multi-page snapshots, and tick fault isolation. |

---

## Core Engineering Design

### 1. Fault-Isolated Priority Loop

Each tick in `HotelBot.run()` processes freshly drained events, ingests any operator overrides, refreshes snapshots on schedule, and executes operational handlers in strict priority order:

1. **Active Notice Enforcement** — Immediate terminal banner + bell, room/floor blocks, guest relocations, and urgent cleaning of affected rooms ahead of deadline.
2. **Safety Replies** — Messages involving injury, fire, gas, electrical hazards, or locks (`30` hotel-minute SLA).
3. **Guest Arrivals** — Assigns clean rooms (`30` hotel-minute max wait), triggers urgent cleans if needed, and runs `_recover_rejected_arrivals()` if the server leaves an assigned room unoccupied.
4. **Cleaning Queue** — Dispatches up to `2` concurrent cleaners (fresh `GET /rooms` check before every `POST /clean`; urgent arrivals first, then earliest `4`-hour deadline).
5. **Repair Queue** — Dispatches `1` concurrent repairer (safety-critical issues first, then earliest `2`-hour deadline).
6. **Standard Replies** — Processes non-safety guest messages (`2` hotel-hour SLA) asynchronously without stalling the polling loop.
7. **Proactive Pre-Assignments** — Allocates upcoming confirmed bookings while conserving scarce capacity and floor-1 inventory.

Every stage runs inside an isolated `try/except Exception` boundary so a transient defect or unexpected payload in one stage can never starve downstream safety replies, repairs, or check-ins.

### 2. Event-Sourced State & Field Provenance

The upstream `/bookings` snapshot is only refreshed hourly and is stale between hours, while `/rooms` holds ground-truth physical occupancy and cleanliness. `HotelState` reconciles all three data sources deterministically:

- **Per-Field Event Provenance (`field_event_ids`)**: Every booking field (`status`, `room`, `room_type`, `step_free`, `children`, `comment`, `arrival_time`) records the monotonic `event_num` of the last event that modified it. Hourly `/bookings` snapshots never overwrite fields governed by a newer `booking.changed`, `booking.cancelled`, `guest.checked_out`, or guest message upgrade.
- **Physical Room Reconciliation**: Periodic `GET /rooms` snapshots reconcile `occupied_by`, `clean`, and `cleaner_inside`, automatically pruning stale local cleaner locks and queueing newly discovered dirty rooms.
- **Dynamic Clock Calibration**: `HotelTimeTracker` derives the live `hotel_time / real_time` ratio from consecutive `(wall_clock, hotel_time)` samples (handling both ~80x accelerated runs and ~16x real-time-paced runs without configuration changes).
- **Atomic Persistence**: Critical state (event cursor, deduplicated event IDs, replied message IDs, queues, blocked rooms/floors, notices) is persisted via write-and-replace to `state_cache.json`.

### 3. Constraint-First Room Allocation & Scoring

Rooms span floors `1–4` (`101–105` through `401–405`), mapped deterministically by suffix (`x01`/`x02` = `single`, `x03`/`x04` = `double`, `x05` = `family`). `HotelState.select_room_for_booking()` splits allocation into two strict phases:

- **Hard Filters (Never Violated)**:
  - Room must be unblocked, clean (`clean=True`, `cleaner_inside=False`), unoccupied, and unclaimed by another active booking.
  - Room type rank must be `>=` effective required rank (`single < double < family`; zero downgrades, accounting for `children > 0`, comments, and mid-stay message requests).
  - `step_free` bookings are restricted exclusively to floor `1`.
- **Soft Preference Scoring**:
  - **Capacity Conservation**: Exact matches earn `+40`; minimal upgrades earn `+12` (`+4` for two-tier jumps) to preserve large rooms. Unconfirmed-size bookings probe `single -> double -> family` conservatively and auto-escalate if rejected.
  - **Floor-1 Protection**: Non-`step_free` bookings receive a `-15` penalty on floor `1`, and floor-1 rooms are withheld whenever pending `step_free` demand requires them (releasing only to `arrived` guests if excess floor-1 capacity remains above imminent demand).
  - **Guest Preferences**: Weighted bonuses for `high`/`low`/`specific` floor, end-of-corridor/upper-floor quietness, and same-floor numeric adjacency (`connecting_or_adjacent_with`).

All outgoing mutations (`assign`, `clean`, `repair`, `reply`) pass `validate_*` guards immediately prior to HTTP dispatch.

### 4. Hybrid AI Engine & Deterministic Guardrails

- **Resilient Provider Routing**: Supports Groq (OpenAI-compatible `/chat/completions`, defaulting to `openai/gpt-oss-120b` with automatic rate-limit fallback to `qwen/qwen3.8-27b`) and OpenAI. Falls back silently to 100% deterministic rule mode when no API key is configured or `--no-llm` is passed.
- **Non-Blocking Execution & Circuit Breaker**: Message classification and comment parsing execute on a background `ThreadPoolExecutor` (`7s` timeout). Three consecutive provider errors open a 60-second circuit breaker.
- **Non-Negotiable Output Guards**:
  - `topics` are strictly filtered against the 8-topic whitelist (`room_problem`, `noise`, `late_arrival`, `early_checkin`, `refund`, `lost_property`, `safety`, `question`).
  - `escalate` is computed deterministically as `("refund" in topics) or ("safety" in topics)`.
  - Regex commitment filters inspect every generated reply and replace any text that promises or implies refunds, reimbursements, or compensation with a safe escalation template.
  - Tool-calling notice plans are validated action-by-action against `HotelState` rules and merged with deterministic vertical-column (`above and below`) and relocation extraction.

### 5. Cross-Process Rate Limiting & API Resilience

`GlobalRateLimiter` enforces a minimum `0.25s` spacing (`<= 4.0 req/s`, safely under the `5 req/s` server limit) across both background threads in `main.py` and concurrent `manual_override.py` invocations via:
1. An in-process `threading.Lock` + monotonic clock gate.
2. A cross-process lock file (`.hotel_api_ratelimit.lock`) coordinating shared wall-clock request slots.

Transient `429` (honoring `Retry-After`), `5xx`, timeouts, and socket errors are retried up to `5` attempts with exponential backoff and jitter.

### 6. Auditability & Secret Redaction

- **`hotel_run.log`**: Cleared cleanly per fresh run (unless `--resume`), recording full dual-clock operational traces.
- **`decisions.jsonl`**: Structured JSON Lines audit log storing inputs, full candidate eligibility/score breakdowns, chosen actions, human-readable reasoning, engine source (`llm` vs `rules`), and API responses.
- **`notices.log`**: Persistent record of every operational notice and its parsed deadline.
- **`register_secret()` / `redact_secrets()`**: Masks configured API keys and Bearer tokens defensively before any log emission.

---

## Quick Start

**Prerequisites:** Python `3.10+`

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Set `HOTEL_API_KEY` (required) and optionally `GROQ_API_KEY` or `OPENAI_API_KEY`:
   ```env
   HOTEL_API_BASE=https://ai-interview.azzurrohotels.com:3007/api/hotel/v1
   HOTEL_API_KEY=your_hotel_api_key
   GROQ_API_KEY=
   OPENAI_API_KEY=
   LLM_PROVIDER=auto
   GROQ_MODEL=openai/gpt-oss-120b
   GROQ_FALLBACK_MODEL=qwen/qwen3.8-27b
   OPENAI_MODEL=
   LOG_LEVEL=INFO
   ```
   > **Note:** Keep `.env`, `state_cache.json`, and log files untracked (already covered in `.gitignore`).

---

## CLI Usage

```bash
# Run full autonomous agent (uses LLM if configured, else deterministic rules)
python main.py

# Run purely on the deterministic rule engine (zero external LLM calls)
python main.py --no-llm

# Dry-run: sync live API state and log every decision without executing POSTs
python main.py --dry-run

# Resume from state_cache.json and re-sync with the server
python main.py --resume

# Enable verbose DEBUG console logging
python main.py --verbose
```

---

## Live Operator Override (`manual_override.py`)

Execute interventions in a second terminal while `main.py` continues running. Risky actions (downgrades, `step_free` off floor 1, cleaning occupied rooms, duplicate replies) require explicit `--force` (and `--yes` to skip interactive confirmation).

```bash
# Live operational snapshot (rooms, pending messages, active cleaners/repairers, pinned notices)
python manual_override.py status
python manual_override.py rooms
python manual_override.py bookings
python manual_override.py events --after 0

# Relocate a checked-in guest or assign an arrival
python manual_override.py move --booking B5819 --room 402 --reason "Water leak in 401 stack" --yes
python manual_override.py assign --booking B5907 --room 403

# Dispatch cleaning, repair, or reply manually
python manual_override.py clean --room 204
python manual_override.py repair --room 201
python manual_override.py reply --message M108 --text "Staff are on the way and a manager has been alerted." --topics safety

# Block/unblock rooms in main.py live state or resolve active notices
python manual_override.py block-room --room 401 --reason "Vertical pipe leak"
python manual_override.py unblock-room --room 401
python manual_override.py resolve-notice

# Launch interactive operator REPL
python manual_override.py interactive
```

---

## Testing

Run the full unit and integration test suite:

```bash
python -m pytest -v tests/test_rules.py
```
