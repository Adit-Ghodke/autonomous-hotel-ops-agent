"""Logging infrastructure, colorized console formatting, decision audit trail, and notice banners."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

NOTICE_LEVEL = 35
logging.addLevelName(NOTICE_LEVEL, "NOTICE")

ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_GREEN = "\033[32m"
ANSI_YELLOW = "\033[33m"
ANSI_RED = "\033[31m"
ANSI_MAGENTA = "\033[35m"
ANSI_CYAN = "\033[36m"
ANSI_DIM = "\033[2m"

_hotel_time_getter: Callable[[], str] = lambda: "--:--"
_secret_values: list[str] = []
_secret_lock = threading.Lock()


def register_secret(secret: Optional[str]) -> None:
    """Register a secret string so log formatters redact it if it ever appears."""
    if secret and len(secret) >= 6:
        with _secret_lock:
            if secret not in _secret_values:
                _secret_values.append(secret)


def redact_secrets(text: str) -> str:
    """Mask any registered secret strings in log output."""
    if not text:
        return text
    with _secret_lock:
        secrets = list(_secret_values)
    out = text
    for sec in secrets:
        if sec in out:
            out = out.replace(sec, "***REDACTED***")
    # Also mask Bearer tokens defensively
    out = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1***REDACTED***", out)
    return out


def set_hotel_time_getter(getter: Callable[[], str]) -> None:
    """Register a callback returning the current hotel time as HH:MM."""
    global _hotel_time_getter
    _hotel_time_getter = getter


def _enable_windows_ansi() -> None:
    """Enable ANSI escape sequences on Windows 10/11 consoles when possible."""
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_ulong()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
        except Exception:
            pass


class HotelConsoleFormatter(logging.Formatter):
    """Formats logs as `[HH:MM hotel | HH:MM:SS real] LEVEL component: message` with ANSI colors."""

    def __init__(self, use_color: bool = True) -> None:
        super().__init__()
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        hotel_hhmm = "--:--"
        try:
            hotel_hhmm = _hotel_time_getter() or "--:--"
        except Exception:
            hotel_hhmm = "--:--"

        real_time = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        level_name = record.levelname
        component = record.name.split(".")[-1]
        msg = redact_secrets(record.getMessage())
        if record.exc_info:
            msg = f"{msg}\n{redact_secrets(self.formatException(record.exc_info))}"

        prefix = f"[{hotel_hhmm} hotel | {real_time} real]"
        line = f"{prefix} {level_name} {component}: {msg}"

        if not self.use_color:
            return line

        color = ANSI_GREEN
        if getattr(record, "deadline_risk", False) or record.levelno >= logging.ERROR:
            color = ANSI_RED + ANSI_BOLD
        elif record.levelno == NOTICE_LEVEL:
            color = ANSI_MAGENTA + ANSI_BOLD
        elif record.levelno >= logging.WARNING:
            color = ANSI_YELLOW
        elif record.levelno <= logging.DEBUG:
            color = ANSI_DIM
        elif getattr(record, "highlight", False):
            color = ANSI_CYAN

        return f"{color}{line}{ANSI_RESET}"


class HotelFileFormatter(logging.Formatter):
    """Plain-text structured formatter for hotel_run.log."""

    def format(self, record: logging.LogRecord) -> str:
        hotel_hhmm = "--:--"
        try:
            hotel_hhmm = _hotel_time_getter() or "--:--"
        except Exception:
            hotel_hhmm = "--:--"

        real_dt = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        component = record.name
        msg = redact_secrets(record.getMessage())
        if record.exc_info:
            msg = f"{msg}\n{redact_secrets(self.formatException(record.exc_info))}"
        return f"[{hotel_hhmm} hotel | {real_dt} real] {record.levelname:<7} {component}: {msg}"


def setup_logging(
    log_level: str = "INFO",
    log_file: str | Path = "hotel_run.log",
    verbose: bool = False,
) -> logging.Logger:
    """Configure root hotel logger with console and file handlers."""
    _enable_windows_ansi()
    numeric_level = logging.DEBUG if verbose else getattr(logging, log_level.upper(), logging.INFO)

    logger = logging.getLogger("hotel")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False

    use_color = sys.stdout.isatty() or os.environ.get("FORCE_COLOR") == "1" or os.name == "nt"
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(HotelConsoleFormatter(use_color=use_color))
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(Path(log_file), encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(HotelFileFormatter())
    logger.addHandler(file_handler)

    return logger


def log_notice(logger: logging.Logger, message: str) -> None:
    """Emit a log message at the custom NOTICE level."""
    logger.log(NOTICE_LEVEL, message)


class DecisionLogger:
    """Thread-safe writer for machine-readable decisions.jsonl audit logs."""

    def __init__(self, path: str | Path = "decisions.jsonl") -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def log(
        self,
        *,
        hotel_time: str,
        decision_type: str,
        inputs: Any,
        chosen_action: Any,
        reason: str,
        source: str = "rules",
        candidates: Optional[list[dict[str, Any]]] = None,
        api_result: Any = None,
    ) -> None:
        """Append a single decision record as JSONL."""
        record = {
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "hotel_time": hotel_time,
            "type": decision_type,
            "inputs": inputs,
            "candidates": candidates or [],
            "chosen_action": chosen_action,
            "reason": redact_secrets(reason),
            "source": source,
            "api_result": api_result,
        }
        line = redact_secrets(json.dumps(record, ensure_ascii=False, default=str))
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


class NoticePresenter:
    """Handles unmistakable terminal banners, non-blocking bells, and notices.log persistence."""

    def __init__(self, notices_log_path: str | Path = "notices.log") -> None:
        self.notices_log_path = Path(notices_log_path)
        self._lock = threading.Lock()

    @staticmethod
    def ring_bell_async(count: int = 3, interval_s: float = 0.3) -> None:
        """Emit terminal bell asynchronously so the event loop never blocks."""

        def _worker() -> None:
            for idx in range(count):
                try:
                    print("\a", end="", flush=True)
                except Exception:
                    pass
                if idx + 1 < count:
                    time.sleep(interval_s)

        t = threading.Thread(target=_worker, name="notice-bell", daemon=True)
        t.start()

    def present(
        self,
        *,
        hotel_time: str,
        text: str,
        deadline_str: Optional[str] = None,
        event_id: Optional[str | int] = None,
    ) -> None:
        """Print a full-width ANSI-boxed banner, log to notices.log, and ring bell."""
        width = 88
        try:
            term_cols = os.get_terminal_size().columns
            width = max(68, min(120, term_cols - 2))
        except OSError:
            pass

        inner = width - 4
        border = "=" * (width - 2)
        deadline_display = deadline_str or "NOT DETECTED — CHECK TEXT IMMEDIATELY"
        header = f"MID-DAY HOTEL NOTICE  |  HOTEL TIME: {hotel_time}  |  DEADLINE: {deadline_display}"

        wrapped_lines: list[str] = []
        for raw_para in text.splitlines() or [text]:
            words = raw_para.split()
            if not words:
                wrapped_lines.append("")
                continue
            current = ""
            for word in words:
                if len(current) + len(word) + (1 if current else 0) <= inner:
                    current = f"{current} {word}".strip()
                else:
                    if current:
                        wrapped_lines.append(current)
                    while len(word) > inner:
                        wrapped_lines.append(word[:inner])
                        word = word[inner:]
                    current = word
            if current:
                wrapped_lines.append(current)

        box_lines = [
            f"+{border}+",
            f"| {header[:inner]:<{inner}} |",
            f"+{'-' * (width - 2)}+",
        ]
        for ln in wrapped_lines:
            box_lines.append(f"| {ln:<{inner}} |")
        box_lines.append(f"+{border}+")
        banner = "\n".join(box_lines)

        with self._lock:
            print(f"\n{ANSI_MAGENTA}{ANSI_BOLD}{banner}{ANSI_RESET}\n", flush=True)
            entry = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "event_id": event_id,
                "hotel_time": hotel_time,
                "deadline": deadline_str,
                "text": text,
            }
            with self.notices_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

        self.ring_bell_async(count=3, interval_s=0.3)
