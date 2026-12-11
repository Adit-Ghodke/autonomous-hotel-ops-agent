"""Thread-safe, cross-process rate-limited REST client for the Hotel Operations API."""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import requests
from dotenv import load_dotenv

from logging_utils import redact_secrets, register_secret

DEFAULT_HOTEL_API_BASE = "https://ai-interview.azzurrohotels.com:3007/api/hotel/v1"
MIN_REQUEST_INTERVAL_S = 0.25  # <= 4 req/s, safely below 5 req/s hard cap
REQUEST_TIMEOUT_S = 10.0
MAX_RETRIES = 5


class ApiError(Exception):
    """Base exception for Hotel API failures."""

    def __init__(self, message: str, status_code: Optional[int] = None, response_body: Any = None) -> None:
        super().__init__(redact_secrets(message))
        self.status_code = status_code
        self.response_body = response_body


class ApiConfigError(ApiError):
    """Raised when required configuration such as HOTEL_API_KEY is missing."""


class ApiRateLimitError(ApiError):
    """Raised when HTTP 429 persists after all retries."""


class ApiHttpError(ApiError):
    """Raised on non-retryable 4xx or exhausted 5xx HTTP errors."""


class ApiNetworkError(ApiError):
    """Raised on persistent connection errors or timeouts."""


@dataclass
class RateLimiterStats:
    """Snapshot of observed API rate-limiting compliance."""

    total_requests: int
    current_rps: float
    max_observed_rps: float
    min_interval_s: float


class GlobalRateLimiter:
    """Thread-safe AND cross-process cooperative rate limiter enforcing >= 0.25 s between calls."""

    def __init__(
        self,
        min_interval_s: float = MIN_REQUEST_INTERVAL_S,
        lock_file: str | Path = ".hotel_api_ratelimit.lock",
    ) -> None:
        if min_interval_s < 0.20:
            raise ValueError("min_interval_s must be >= 0.20s to stay under 5 req/s")
        self.min_interval_s = min_interval_s
        self.lock_file = Path(lock_file)
        self._thread_lock = threading.Lock()
        self._last_mono = 0.0
        self._total_requests = 0
        self._recent_timestamps: deque[float] = deque()
        self._max_rps = 0.0

    def _acquire_file_lock(self, fh: Any) -> bool:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except OSError:
                time.sleep(0.005)
        return False

    def _release_file_lock(self, fh: Any) -> None:
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass

    def _reserve_cross_process_slot(self) -> float:
        """Reserve the next wall-clock timestamp slot across processes and return delay in seconds."""
        try:
            self.lock_file.parent.mkdir(parents=True, exist_ok=True)
            with self.lock_file.open("a+", encoding="utf-8") as fh:
                locked = self._acquire_file_lock(fh)
                try:
                    fh.seek(0)
                    raw = fh.read().strip()
                    last_wall = float(raw) if raw else 0.0
                except (ValueError, OSError):
                    last_wall = 0.0

                now_wall = time.time()
                # Guard against stale future timestamps (e.g. clock skew > 10s)
                if last_wall - now_wall > 10.0:
                    last_wall = now_wall

                slot_wall = max(now_wall, last_wall + self.min_interval_s)
                delay = max(0.0, slot_wall - now_wall)

                if locked:
                    try:
                        fh.seek(0)
                        fh.truncate()
                        fh.write(f"{slot_wall:.6f}")
                        fh.flush()
                    except OSError:
                        pass
                    finally:
                        self._release_file_lock(fh)
                return delay
        except OSError:
            return 0.0

    def acquire(self) -> None:
        """Block until a request slot >= min_interval_s after the previous call is available."""
        with self._thread_lock:
            now_mono = time.monotonic()
            in_proc_wait = max(0.0, (self._last_mono + self.min_interval_s) - now_mono)
            if in_proc_wait > 0:
                time.sleep(in_proc_wait)

            cross_proc_wait = self._reserve_cross_process_slot()
            if cross_proc_wait > 0:
                time.sleep(cross_proc_wait)

            actual_mono = time.monotonic()
            self._last_mono = actual_mono
            self._total_requests += 1
            self._recent_timestamps.append(actual_mono)
            while self._recent_timestamps and (actual_mono - self._recent_timestamps[0]) > 1.0:
                self._recent_timestamps.popleft()
            rps = float(len(self._recent_timestamps))
            if rps > self._max_rps:
                self._max_rps = rps

    def stats(self) -> RateLimiterStats:
        """Return current and peak requests/sec observed in this process."""
        with self._thread_lock:
            now_mono = time.monotonic()
            while self._recent_timestamps and (now_mono - self._recent_timestamps[0]) > 1.0:
                self._recent_timestamps.popleft()
            return RateLimiterStats(
                total_requests=self._total_requests,
                current_rps=float(len(self._recent_timestamps)),
                max_observed_rps=self._max_rps,
                min_interval_s=self.min_interval_s,
            )


class ApiClient:
    """Thread-safe Hotel Operations API client with rate limiting, retries, and hotel_time tracking."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        *,
        rate_limiter: Optional[GlobalRateLimiter] = None,
        timeout_s: float = REQUEST_TIMEOUT_S,
        max_retries: int = MAX_RETRIES,
        dry_run: bool = False,
        on_hotel_time: Optional[Callable[[Any], None]] = None,
        logger: Optional[logging.Logger] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        load_dotenv(override=False)
        raw_base = base_url or os.getenv("HOTEL_API_BASE") or DEFAULT_HOTEL_API_BASE
        self.base_url = raw_base.strip().rstrip("/")
        self.api_key = (api_key if api_key is not None else os.getenv("HOTEL_API_KEY", "")).strip()
        if not self.api_key:
            raise ApiConfigError(
                "HOTEL_API_KEY is missing. Set it in .env or environment before running."
            )
        register_secret(self.api_key)

        self.rate_limiter = rate_limiter or GlobalRateLimiter()
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.dry_run = dry_run
        self.on_hotel_time = on_hotel_time
        self.logger = logger or logging.getLogger("hotel.api")

        self._session = session or requests.Session()
        self._session_lock = threading.Lock()
        self._latest_hotel_time: Optional[str] = None
        self._bookings_meta_logged: bool = False
        self._bookings_page_strategy: Optional[str] = None  # None | 'single' | 'limit' | 'page' | 'offset' | 'next'
        self._single_booking_supported: Optional[bool] = None

    @property
    def latest_hotel_time(self) -> Optional[str]:
        """Most recent hotel_time observed in any API response."""
        return self._latest_hotel_time

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _capture_hotel_time(self, payload: Any) -> None:
        if isinstance(payload, dict) and "hotel_time" in payload and payload["hotel_time"] is not None:
            ht = str(payload["hotel_time"])
            self._latest_hotel_time = ht
            if self.on_hotel_time is not None:
                try:
                    self.on_hotel_time(ht)
                except Exception as exc:
                    self.logger.debug("on_hotel_time callback error: %s", exc)

    @staticmethod
    def _parse_retry_after(header_val: Optional[str]) -> Optional[float]:
        if not header_val:
            return None
        try:
            return max(0.0, float(header_val.strip()))
        except ValueError:
            return None

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        json_body: Optional[dict[str, Any]] = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        if self.dry_run and method.upper() == "POST":
            self.logger.info("[DRY-RUN] Would %s %s payload=%s", method, path, json_body)
            return {"ok": True, "dry_run": True, "hotel_time": self._latest_hotel_time}

        last_exc: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            self.rate_limiter.acquire()
            try:
                with self._session_lock:
                    resp = self._session.request(
                        method=method.upper(),
                        url=url,
                        headers=self._headers(),
                        params=params,
                        json=json_body,
                        timeout=self.timeout_s,
                    )
            except (requests.Timeout, requests.ConnectionError, requests.RequestException) as exc:
                last_exc = exc
                backoff = min(8.0, (0.4 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.25))
                self.logger.warning(
                    "API network error on %s %s (attempt %d/%d): %s; retrying in %.2fs",
                    method,
                    path,
                    attempt,
                    self.max_retries,
                    redact_secrets(str(exc)),
                    backoff,
                )
                if attempt < self.max_retries:
                    time.sleep(backoff)
                    continue
                raise ApiNetworkError(
                    f"Network failure after {self.max_retries} attempts on {method} {path}: {exc}"
                ) from exc

            # Try decoding JSON even on error responses so we can extract hotel_time and error details
            parsed_body: Any = None
            try:
                parsed_body = resp.json()
            except ValueError:
                parsed_body = resp.text

            self._capture_hotel_time(parsed_body)

            if resp.status_code == 429:
                retry_after = self._parse_retry_after(resp.headers.get("Retry-After"))
                backoff = (
                    retry_after
                    if retry_after is not None
                    else min(10.0, (0.5 * (2 ** (attempt - 1))) + random.uniform(0.1, 0.4))
                )
                self.logger.warning(
                    "API 429 rate-limited on %s %s (attempt %d/%d, Retry-After=%s); backing off %.2fs",
                    method,
                    path,
                    attempt,
                    self.max_retries,
                    retry_after,
                    backoff,
                )
                if attempt < self.max_retries:
                    time.sleep(backoff)
                    continue
                raise ApiRateLimitError(
                    f"Rate limited (429) after {self.max_retries} attempts on {method} {path}",
                    status_code=429,
                    response_body=parsed_body,
                )

            if 500 <= resp.status_code < 600:
                backoff = min(8.0, (0.4 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.25))
                self.logger.warning(
                    "API server error %d on %s %s (attempt %d/%d); retrying in %.2fs",
                    resp.status_code,
                    method,
                    path,
                    attempt,
                    self.max_retries,
                    backoff,
                )
                if attempt < self.max_retries:
                    time.sleep(backoff)
                    continue
                raise ApiHttpError(
                    f"HTTP {resp.status_code} after {self.max_retries} attempts on {method} {path}: {parsed_body}",
                    status_code=resp.status_code,
                    response_body=parsed_body,
                )

            if resp.status_code >= 400:
                raise ApiHttpError(
                    f"HTTP {resp.status_code} on {method} {path}: {parsed_body}",
                    status_code=resp.status_code,
                    response_body=parsed_body,
                )

            return parsed_body

        raise ApiNetworkError(f"Exhausted retries on {method} {path}: {last_exc}")

    # ------------------------------------------------------------------
    # Typed endpoint helpers
    # ------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        """GET /status -> {finished: bool, hotel_time: str, ...}."""
        res = self._request("GET", "/status")
        if not isinstance(res, dict):
            raise ApiHttpError(f"Unexpected /status payload type: {type(res).__name__}")
        return res

    def get_rooms(self) -> list[dict[str, Any]]:
        """GET /rooms -> list of room dicts."""
        res = self._request("GET", "/rooms")
        if isinstance(res, list):
            return res
        if isinstance(res, dict):
            if isinstance(res.get("rooms"), list):
                return res["rooms"]
        raise ApiHttpError(f"Unexpected /rooms payload: {res}")

    def _extract_bookings_list(self, res: Any) -> list[dict[str, Any]]:
        if isinstance(res, list):
            return res
        if isinstance(res, dict) and isinstance(res.get("bookings"), list):
            return res["bookings"]
        raise ApiHttpError(f"Unexpected /bookings payload: {res}")

    def get_bookings(self) -> list[dict[str, Any]]:
        """GET /bookings -> hourly snapshot list, handling pagination or limits if present."""
        if self._bookings_page_strategy == "limit":
            res = self._request("GET", "/bookings", params={"limit": 200})
            return self._extract_bookings_list(res)

        res = self._request("GET", "/bookings")
        first_items = self._extract_bookings_list(res)

        if not self._bookings_meta_logged:
            self._bookings_meta_logged = True
            if isinstance(res, dict):
                meta = {k: v for k, v in res.items() if k != "bookings"}
                self.logger.info("GET /bookings response keys=%s count=%d", meta, len(first_items))
            else:
                self.logger.info("GET /bookings returned list len=%d", len(first_items))

        if isinstance(res, dict):
            pages_count = res.get("pages")
            cur_page = res.get("page", 1)
            if isinstance(pages_count, int) and pages_count > 1:
                self._bookings_page_strategy = "page"
                all_items = list(first_items)
                seen_ids = {str(b.get("booking_id")) for b in all_items if b.get("booking_id")}
                for p in range(int(cur_page) + 1, pages_count + 1):
                    nxt_items = self._extract_bookings_list(self._request("GET", "/bookings", params={"page": p}))
                    for item in nxt_items:
                        bid = str(item.get("booking_id") or "")
                        if not bid or bid not in seen_ids:
                            seen_ids.add(bid)
                            all_items.append(item)
                return all_items

            # Check explicit pagination tokens
            next_tok = res.get("next") or res.get("next_cursor") or res.get("cursor") or res.get("next_page")
            has_more = bool(res.get("has_more"))
            total = res.get("total")
            if next_tok is not None or has_more or (isinstance(total, int) and total > len(first_items)):
                all_items = list(first_items)
                seen_ids = {str(b.get("booking_id")) for b in all_items if b.get("booking_id")}
                cursor = next_tok
                page_num = 2
                for _ in range(25):
                    params: dict[str, Any] = {"after": cursor} if cursor is not None else {"page": page_num, "offset": len(all_items)}
                    nxt = self._request("GET", "/bookings", params=params)
                    nxt_items = self._extract_bookings_list(nxt)
                    added = 0
                    for item in nxt_items:
                        bid = str(item.get("booking_id") or "")
                        if not bid or bid not in seen_ids:
                            seen_ids.add(bid)
                            all_items.append(item)
                            added += 1
                    if added == 0 or not nxt_items:
                        break
                    if isinstance(nxt, dict):
                        cursor = nxt.get("next") or nxt.get("next_cursor") or nxt.get("cursor") or nxt.get("next_page")
                        if cursor is None and not nxt.get("has_more") and not (isinstance(total, int) and len(all_items) < total):
                            break
                    page_num += 1
                return all_items

        # Probe once if the server returned an exact suspicious batch of 8 bookings
        if self._bookings_page_strategy is None and len(first_items) == 8:
            seen_first = {str(b.get("booking_id")) for b in first_items if b.get("booking_id")}
            for strat, params in (
                ("limit", {"limit": 200}),
                ("page", {"page": 2}),
                ("offset", {"offset": 8}),
            ):
                try:
                    probe = self._request("GET", "/bookings", params=params)
                    probe_items = self._extract_bookings_list(probe)
                    probe_ids = {str(b.get("booking_id")) for b in probe_items if b.get("booking_id")}
                    if probe_ids - seen_first:
                        self._bookings_page_strategy = strat
                        self.logger.info("Discovered /bookings pagination strategy=%s (got +%d items)", strat, len(probe_ids - seen_first))
                        if strat == "limit":
                            return probe_items
                        merged = list(first_items)
                        for it in probe_items:
                            bid = str(it.get("booking_id") or "")
                            if not bid or bid not in seen_first:
                                seen_first.add(bid)
                                merged.append(it)
                        return merged
                except ApiError:
                    continue
            self._bookings_page_strategy = "single"

        elif self._bookings_page_strategy in ("page", "offset"):
            all_items = list(first_items)
            seen_ids = {str(b.get("booking_id")) for b in all_items if b.get("booking_id")}
            for page_idx in range(2, 20):
                params = {"page": page_idx} if self._bookings_page_strategy == "page" else {"offset": len(all_items)}
                try:
                    nxt_items = self._extract_bookings_list(self._request("GET", "/bookings", params=params))
                except ApiError:
                    break
                added = 0
                for it in nxt_items:
                    bid = str(it.get("booking_id") or "")
                    if not bid or bid not in seen_ids:
                        seen_ids.add(bid)
                        all_items.append(it)
                        added += 1
                if added == 0 or not nxt_items:
                    break
            return all_items

        return first_items

    def get_booking(self, booking_id: str) -> Optional[dict[str, Any]]:
        """Best-effort GET /bookings/{booking_id}; returns None if endpoint not supported."""
        if self._single_booking_supported is False:
            return None
        try:
            res = self._request("GET", f"/bookings/{booking_id}")
            if isinstance(res, dict):
                self._single_booking_supported = True
                if isinstance(res.get("booking"), dict):
                    return res["booking"]
                if res.get("booking_id"):
                    return res
            return None
        except ApiHttpError as exc:
            if exc.status_code in (400, 404, 405):
                self._single_booking_supported = False
            return None
        except ApiError:
            return None

    def get_events(self, after: int = 0) -> dict[str, Any]:
        """GET /events?after=N -> {events: [...], next: int}."""
        res = self._request("GET", "/events", params={"after": int(after)})
        if not isinstance(res, dict):
            raise ApiHttpError(f"Unexpected /events payload type: {type(res).__name__}")
        return res

    @staticmethod
    def _parse_cursor_int(raw: Any, fallback: int) -> int:
        if raw is None:
            return fallback
        if isinstance(raw, int):
            return raw
        s = str(raw).strip()
        if s.isdigit():
            return int(s)
        import re

        m = re.search(r"(\d+)$", s)
        return int(m.group(1)) if m else fallback

    def drain_events(self, after: int = 0, max_pages: int = 50) -> tuple[list[dict[str, Any]], int]:
        """Loop GET /events until a page returns < 50 events or `next` stops advancing."""
        all_events: list[dict[str, Any]] = []
        cursor = int(after)
        for _ in range(max_pages):
            page = self.get_events(after=cursor)
            events = page.get("events") or []
            next_cursor = page.get("next", cursor)
            next_cursor_int = self._parse_cursor_int(next_cursor, cursor)

            if events:
                ev_summary = [(e.get("event_id"), e.get("type")) for e in events]
                self.logger.debug(
                    "GET /events?after=%d -> count=%d next=%r events=%s",
                    cursor,
                    len(events),
                    next_cursor,
                    ev_summary,
                )
                all_events.extend(events)

            if len(events) < 50 or next_cursor_int <= cursor:
                cursor = max(cursor, next_cursor_int)
                break
            cursor = next_cursor_int
        return all_events, cursor

    def assign(self, booking_id: str, room: str | int) -> dict[str, Any]:
        """POST /assign {booking_id, room}."""
        payload = {"booking_id": booking_id, "room": room}
        self.logger.info("POST /assign payload=%s", payload)
        res = self._request("POST", "/assign", json_body=payload)
        self.logger.info("POST /assign result=%s", res)
        return res if isinstance(res, dict) else {"result": res}

    def clean(self, room: str | int) -> dict[str, Any]:
        """POST /clean {room}."""
        payload = {"room": room}
        self.logger.info("POST /clean payload=%s", payload)
        res = self._request("POST", "/clean", json_body=payload)
        self.logger.info("POST /clean result=%s", res)
        return res if isinstance(res, dict) else {"result": res}

    def repair(self, room: str | int) -> dict[str, Any]:
        """POST /repair {room}."""
        payload = {"room": room}
        self.logger.info("POST /repair payload=%s", payload)
        res = self._request("POST", "/repair", json_body=payload)
        self.logger.info("POST /repair result=%s", res)
        return res if isinstance(res, dict) else {"result": res}

    def reply(self, message_id: str, text: str, topics: list[str], escalate: bool) -> dict[str, Any]:
        """POST /reply {message_id, text, topics, escalate}."""
        payload = {
            "message_id": message_id,
            "text": text,
            "topics": list(topics),
            "escalate": bool(escalate),
        }
        self.logger.info("POST /reply payload=%s", payload)
        res = self._request("POST", "/reply", json_body=payload)
        self.logger.info("POST /reply result=%s", res)
        return res if isinstance(res, dict) else {"result": res}
