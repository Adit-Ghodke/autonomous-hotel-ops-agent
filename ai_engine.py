"""AI engine (Groq / OpenAI with tool-calling & circuit breaker) plus deterministic rule fallbacks."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import requests

from hotel_state import (
    ALL_ROOMS,
    TOPIC_WHITELIST,
    Booking,
    CommentPreferences,
    HotelState,
    MessageTask,
    add_hotel_minutes,
    parse_hotel_time,
)
from logging_utils import redact_secrets, register_secret

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_FALLBACK_MODEL = "qwen/qwen3.8-27b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

LLM_TIMEOUT_S = 7.0
LLM_MIN_INTERVAL_S = 0.4
CIRCUIT_BREAKER_THRESHOLD = 3
CIRCUIT_BREAKER_COOLDOWN_S = 60.0

_REFUND_PROMISE_RE = re.compile(
    r"(?:"
    r"(?:offer|issu|giv|provid|approv|process|grant|receiv|get)\w*[^.!?]{0,40}\b(?:refund|compensat\w*|money back|reimburs\w*|discount|credit|voucher|waiv\w*)"
    r"|"
    r"(?:we|i)(?:'ll| will| can| are| would| 'd)?(?:\s+\w+){0,3}\s+(?:refund|compensate|reimburse|discount|credit|waive)\b"
    r"|"
    r"(?:refund|reimburse|compensate)(?:ed|ing)?\s+(?:shortly|immediately|right away|within\s+\d+)"
    r")",
    re.IGNORECASE,
)

_REPAIR_TRIGGER_RE = re.compile(
    r"\b(broken|not working|doesn'?t work|does not work|malfunction\w*|out of order|leak(?:ing|s)?|"
    r"dripping|clogged|blocked|stuck|jammed|flicker\w*|sparking|no hot water|cold water only|"
    r"ac|a/c|air con\w*|air conditioning|tv|television|tap|faucet|lock|door handle|light|lamp|"
    r"heater|heating|radiator|toilet|flush|window|kettle|wifi|wi-fi|router|shower|thermostat)\b",
    re.IGNORECASE,
)

_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "safety": (
        "fire",
        "smoke",
        "gas",
        "spark",
        "electric shock",
        "shock",
        "injur",
        "hurt",
        "bleed",
        "blood",
        "fell",
        "slipped",
        "broken glass",
        "ambulance",
        "emergency",
        "unsafe",
        "threat",
        "can't breathe",
        "cannot breathe",
        "locked in",
        "trapped",
        "burning",
        "chest pain",
        "fainted",
        "unconscious",
        "flooding near",
    ),
    "refund": (
        "refund",
        "money back",
        "reimburse",
        "reimbursement",
        "compensat",
        "charge back",
        "chargeback",
        "want my money",
        "partial refund",
        "discount for this",
        "credit back",
    ),
    "noise": (
        "noisy",
        "noise",
        "loud",
        "music",
        "party",
        "neighbours",
        "neighbors",
        "can't sleep",
        "cannot sleep",
        "banging",
        "shouting",
        "screaming",
        "barking",
    ),
    "late_arrival": (
        "arrive late",
        "arriving late",
        "running late",
        "after midnight",
        "delayed flight",
        "flight delay",
        "flight is delayed",
        "stuck in traffic",
        "late arrival",
        "late check-in",
        "late checkin",
        "be late",
    ),
    "early_checkin": (
        "early check-in",
        "early checkin",
        "arrive early",
        "arriving early",
        "check in early",
        "check-in early",
        "before 3",
        "before 2",
        "before noon",
        "drop luggage early",
        "early arrival",
    ),
    "lost_property": (
        "lost",
        "left behind",
        "forgot",
        "missing wallet",
        "missing phone",
        "missing charger",
        "missing passport",
        "missing bag",
        "left my",
        "misplaced",
        "found my",
    ),
    "room_problem": (
        "broken",
        "not working",
        "doesn't work",
        "does not work",
        "leak",
        "dirty",
        "smell",
        "stink",
        "freezing",
        "too cold",
        "too hot",
        "no hot water",
        "stuck",
        "ac ",
        "a/c",
        "air con",
        "tv",
        "television",
        "light",
        "lamp",
        "lock",
        "keycard",
        "key card",
        "tap",
        "faucet",
        "shower",
        "toilet",
        "window",
        "kettle",
        "wifi",
        "wi-fi",
        "router",
        "heater",
        "heating",
        "stain",
        "no towels",
    ),
    "question": (
        "?",
        "what time",
        "where is",
        "do you have",
        "is there",
        "breakfast",
        "parking",
        "checkout",
        "check-out",
        "wifi password",
        "how do i",
        "could you tell",
        "can i ask",
    ),
}


@dataclass
class MessageDecision:
    """Classified guest message plus validated reply and repair inference."""

    topics: list[str]
    escalate: bool
    reply_text: str
    repair_needed: bool
    repair_issue: str
    source: str
    reasoning: str
    room_updates: dict[str, Any] = field(default_factory=dict)


@dataclass
class NoticeAction:
    """Single proposed operational action from notice interpretation."""

    action: str  # assign_room | move_guest | queue_clean | queue_repair | set_room_blocked | set_floor_blocked | set_cleaning_hold | send_reply_hint | add_note
    params: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


@dataclass
class NoticePlan:
    """Structured notice handling plan."""

    summary: str
    deadline_at: Optional[str]
    actions: list[NoticeAction] = field(default_factory=list)
    manual_todos: list[str] = field(default_factory=list)
    source: str = "rules"
    reasoning: str = ""
    target_rooms: list[str] = field(default_factory=list)
    keep_empty: bool = False
    must_be_clean: bool = False
    hold_until: Optional[str] = None


class AiEngine:
    """LLM + deterministic rules engine with circuit breaker and safety guards."""

    def __init__(
        self,
        *,
        disable_llm: bool = False,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logging.getLogger("hotel.ai")
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="ai-worker")

        self._provider: Optional[str] = None
        self._api_key: Optional[str] = None
        self._base_url: Optional[str] = None
        self._model: Optional[str] = None
        self._fallback_model: Optional[str] = None

        self._llm_lock = threading.Lock()
        self._last_llm_call = 0.0
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

        self._init_provider(disable_llm)

    def _init_provider(self, disable_llm: bool) -> None:
        if disable_llm:
            self.logger.info("LLM disabled (--no-llm), using rule-based engine")
            return

        pref = os.getenv("LLM_PROVIDER", "auto").strip().lower()
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        register_secret(groq_key)
        register_secret(openai_key)

        if pref == "none":
            self.logger.info("LLM_PROVIDER=none, using rule-based engine")
            return

        if (pref == "groq" or (pref == "auto" and groq_key)) and groq_key:
            self._provider = "groq"
            self._api_key = groq_key
            self._base_url = GROQ_BASE_URL
            self._model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL
            self._fallback_model = (
                os.getenv("GROQ_FALLBACK_MODEL", "").strip() or DEFAULT_GROQ_FALLBACK_MODEL
            )
        elif (pref == "openai" or pref == "auto") and openai_key:
            self._provider = "openai"
            self._api_key = openai_key
            self._base_url = OPENAI_BASE_URL
            self._model = os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL

        if self._provider:
            self.logger.info(
                "LLM enabled: provider=%s model=%s fallback=%s",
                self._provider,
                self._model,
                self._fallback_model or "none",
            )
        else:
            self.logger.info("LLM disabled, using rule-based engine")

    @property
    def llm_enabled(self) -> bool:
        return self._provider is not None and self._api_key is not None

    def _circuit_is_open(self) -> bool:
        with self._llm_lock:
            return time.monotonic() < self._circuit_open_until

    def _record_success(self) -> None:
        with self._llm_lock:
            self._consecutive_failures = 0

    def _record_failure(self, err: str) -> None:
        with self._llm_lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= CIRCUIT_BREAKER_THRESHOLD:
                self._circuit_open_until = time.monotonic() + CIRCUIT_BREAKER_COOLDOWN_S
                self.logger.warning(
                    "LLM circuit breaker OPEN for %.0fs after %d consecutive failures (last: %s)",
                    CIRCUIT_BREAKER_COOLDOWN_S,
                    self._consecutive_failures,
                    redact_secrets(err),
                )

    def _chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        json_mode: bool = False,
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        """Execute an OpenAI-compatible chat completion with rate limiting and short timeout."""
        if not self.llm_enabled or self._circuit_is_open():
            raise RuntimeError("LLM unavailable or circuit open")

        with self._llm_lock:
            elapsed = time.monotonic() - self._last_llm_call
            if elapsed < LLM_MIN_INTERVAL_S:
                time.sleep(LLM_MIN_INTERVAL_S - elapsed)
            self._last_llm_call = time.monotonic()

        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode and not tools:
            body["response_format"] = {"type": "json_object"}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        models_to_try = [self._model]
        if self._fallback_model and self._fallback_model != self._model:
            models_to_try.append(self._fallback_model)

        try:
            for idx, model_name in enumerate(models_to_try):
                req_body = dict(body, model=model_name)
                resp = requests.post(
                    f"{self._base_url}/chat/completions",
                    headers=headers,
                    json=req_body,
                    timeout=LLM_TIMEOUT_S,
                )
                is_rate_limit = resp.status_code == 429 or "rate_limit" in resp.text.lower()
                if is_rate_limit and idx + 1 < len(models_to_try):
                    next_model = models_to_try[idx + 1]
                    self.logger.warning(
                        "LLM rate-limited on %s (HTTP %d); falling back to %s",
                        model_name,
                        resp.status_code,
                        next_model,
                    )
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:250]}")
                data = resp.json()
                self._record_success()
                return data
            raise RuntimeError("Exhausted LLM models")
        except Exception as exc:
            self._record_failure(str(exc))
            raise

    @staticmethod
    def _extract_json(raw_text: str) -> dict[str, Any]:
        text = raw_text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError("Expected JSON object")
        return obj

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False)

    # ------------------------------------------------------------------
    # 1. Booking Comment Parser
    # ------------------------------------------------------------------

    @staticmethod
    def parse_comment_rules(comment: str) -> CommentPreferences:
        """Deterministic regex/keyword parser for booking comments."""
        txt = (comment or "").strip()
        if not txt:
            return CommentPreferences(source="rules", reasoning="empty comment")

        low = txt.lower()
        floor_pref = "none"
        specific_floor: Optional[int] = None

        m_floor = re.search(
            r"\b(?:floor\s*([1-4])|([1-4])(?:st|nd|rd|th)\s+floor)\b",
            low,
        )
        if m_floor:
            specific_floor = int(m_floor.group(1) or m_floor.group(2))
            floor_pref = "specific"
        elif re.search(r"\b(high\s+floor|top\s+floor|upper\s+floor|higher\s+floor)\b", low):
            floor_pref = "high"
        elif re.search(r"\b(low\s+floor|lower\s+floor|ground\s+floor)\b", low):
            floor_pref = "low"

        quiet = bool(
            re.search(r"\b(quiet|peaceful|light sleeper|silent|no noise|away from noise)\b", low)
        )

        away_from: list[str] = []
        for m in re.finditer(
            r"\b(?:away from|not near|far from)\s+(?:the\s+)?(lift|elevator|stairs|stairwell|street|bar|kitchen|floor\s*[1-4]|room\s*[1-4]0[1-5])\b",
            low,
        ):
            val = m.group(1).strip()
            if val not in away_from:
                away_from.append(val)

        adjacent_with: list[str] = []
        for m in re.finditer(
            r"\b(?:next to|adjacent to|connecting(?:\s+room)?\s+with|near\s+(?:booking|guest|friend|family)?)\s+([A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+)?)",
            txt,
            re.IGNORECASE,
        ):
            ref = m.group(1).strip(" .,:;")
            if ref and ref.lower() not in ("the", "a", "an", "each") and ref not in adjacent_with:
                adjacent_with.append(ref)

        crib = bool(re.search(r"\b(crib|cot|baby\s+bed|infant\s+bed|bassinet)\b", low))

        family_size: Optional[int] = None
        m_fam = re.search(
            r"\b(?:family\s+of\s+(\d+)|(\d+)\s+(?:people|guests|persons)|(\d+)\s+of\s+us)\b",
            low,
        )
        if m_fam:
            num_str = m_fam.group(1) or m_fam.group(2) or m_fam.group(3)
            if num_str:
                family_size = int(num_str)

        step_free_hint = bool(
            re.search(
                r"\b(wheelchair|step[- ]?free|no stairs|cannot climb|mobility|accessible|crutches|walker|disabled)\b",
                low,
            )
        )
        early_arrival = bool(
            re.search(r"\b(early check[- ]?in|arrive early|arriving early|early arrival)\b", low)
        )
        late_arrival = bool(
            re.search(r"\b(late arrival|arriving late|late check[- ]?in|after midnight|delayed flight)\b", low)
        )
        req_updates = AiEngine.extract_room_requirement_updates(txt)
        min_room_type = req_updates.get("min_room_type")
        room_move_requested = bool(req_updates.get("room_move_requested", False))

        reasons: list[str] = []
        if floor_pref != "none":
            reasons.append(f"floor_pref={floor_pref}" + (f"({specific_floor})" if specific_floor else ""))
        if quiet:
            reasons.append("quiet=True")
        if away_from:
            reasons.append(f"away_from={away_from}")
        if adjacent_with:
            reasons.append(f"adjacent={adjacent_with}")
        if crib:
            reasons.append("crib=True")
        if family_size:
            reasons.append(f"family_size={family_size}")
        if step_free_hint:
            reasons.append("step_free_hint=True")
        if min_room_type:
            reasons.append(f"min_room_type={min_room_type}")

        return CommentPreferences(
            floor_pref=floor_pref,
            specific_floor=specific_floor,
            quiet=quiet,
            away_from=away_from,
            connecting_or_adjacent_with=adjacent_with,
            crib=crib,
            family_size=family_size,
            step_free_hint=step_free_hint,
            early_arrival=early_arrival,
            late_arrival=late_arrival,
            min_room_type=min_room_type,
            room_move_requested=room_move_requested,
            other_notes=txt[:120],
            source="rules",
            reasoning=", ".join(reasons) if reasons else "no special preferences detected",
        )

    @staticmethod
    def extract_room_requirement_updates(text: str) -> dict[str, Any]:
        """Extract room size upgrades, step-free, floor, or quiet changes from guest text."""
        low = (text or "").lower()
        updates: dict[str, Any] = {}
        if not low.strip():
            return updates

        if re.search(
            r"\b(family room|need a family|upgrade to family|3 of us|three of us|4 of us|four of us|"
            r"(?:kids|children)\s+(?:are\s+)?joining|bring(?:ing)?\s+(?:the\s+)?kids)\b",
            low,
        ):
            updates["min_room_type"] = "family"
        elif re.search(
            r"\b(bigger bed|larger bed|double bed|queen bed|king bed|bigger room|larger room|"
            r"double room|twin room|sister\s+(?:is\s+)?joining|brother\s+(?:is\s+)?joining|"
            r"friend\s+(?:is\s+)?joining|partner\s+(?:is\s+)?joining|wife\s+(?:is\s+)?joining|"
            r"husband\s+(?:is\s+)?joining|someone\s+(?:is\s+)?joining|joining me|coming with me|"
            r"extra person|extra guest|another guest|another person|two of us|2 of us|"
            r"need\s+(?:an?\s+)?upgrade|bigger than (?:i|we) booked)\b",
            low,
        ):
            updates["min_room_type"] = "double"

        if re.search(
            r"\b(wheelchair|step[- ]?free|no stairs|cannot climb|mobility|accessible|crutches|walker|ground floor|first floor)\b",
            low,
        ):
            updates["step_free"] = True

        if re.search(r"\b(quiet|peaceful|light sleeper|no noise|away from noise)\b", low):
            updates["quiet"] = True

        m_fl = re.search(r"\b(?:floor\s*([1-4])|([1-4])(?:st|nd|rd|th)\s+floor)\b", low)
        if m_fl:
            updates["floor_pref"] = "specific"
            updates["specific_floor"] = int(m_fl.group(1) or m_fl.group(2))
        elif re.search(r"\b(high\s+floor|higher\s+floor|top\s+floor|upper\s+floor)\b", low):
            updates["floor_pref"] = "high"
        elif re.search(r"\b(low\s+floor|lower\s+floor)\b", low):
            updates["floor_pref"] = "low"

        if re.search(
            r"\b(change room|change my room|switch room|switch rooms|move (?:me )?to (?:a |another )?(?:different|bigger|quiet)|"
            r"another room|different room)\b",
            low,
        ) or "min_room_type" in updates:
            updates["room_move_requested"] = True

        return updates

    def parse_comment(self, comment: str) -> CommentPreferences:
        """Parse booking comment using rule-based parser plus optional LLM refinement."""
        rules_pref = self.parse_comment_rules(comment)
        if not (comment or "").strip() or not self.llm_enabled or self._circuit_is_open():
            return rules_pref

        prompt = (
            "Extract hotel room preferences from this booking comment into strict JSON with keys: "
            "floor_pref ('high'|'low'|'specific'|'none'), specific_floor (int 1-4 or null), "
            "quiet (bool), away_from (list of strings), connecting_or_adjacent_with (list of booking_ids or guest names), "
            "crib (bool), family_size (int or null), step_free_hint (bool), early_arrival (bool), "
            "late_arrival (bool), min_room_type ('single'|'double'|'family'|null, e.g. 'double' if bigger bed/extra person/sister joining), "
            "other_notes (short string).\n"
            f"Comment: {comment}"
        )
        try:
            resp = self._chat_completion(
                [
                    {"role": "system", "content": "Return only valid JSON matching the requested schema."},
                    {"role": "user", "content": prompt},
                ],
                json_mode=True,
            )
            content = resp["choices"][0]["message"]["content"]
            raw = self._extract_json(content)

            fp = str(raw.get("floor_pref", "none")).lower()
            if fp not in ("high", "low", "specific", "none"):
                fp = rules_pref.floor_pref

            sf = raw.get("specific_floor")
            if sf is not None:
                try:
                    sf = int(sf)
                    if sf not in (1, 2, 3, 4):
                        sf = None
                except (TypeError, ValueError):
                    sf = None

            fam = raw.get("family_size")
            if fam is not None:
                try:
                    fam = int(fam)
                    if fam <= 0 or fam > 12:
                        fam = None
                except (TypeError, ValueError):
                    fam = None

            # Merge with deterministic hard constraints winning
            merged_floor_pref = rules_pref.floor_pref if rules_pref.floor_pref != "none" else fp
            merged_specific = rules_pref.specific_floor if rules_pref.specific_floor is not None else sf
            merged_away = list(dict.fromkeys([*rules_pref.away_from, *[str(x) for x in (raw.get("away_from") or [])]]))
            merged_adj = list(
                dict.fromkeys(
                    [*rules_pref.connecting_or_adjacent_with, *[str(x) for x in (raw.get("connecting_or_adjacent_with") or [])]]
                )
            )
            merged_fam = max([x for x in (rules_pref.family_size, fam) if x is not None], default=None)
            raw_min_rt = str(raw.get("min_room_type") or "").strip().lower()
            llm_min_rt = raw_min_rt if raw_min_rt in ("single", "double", "family") else None
            rank_map = {"single": 1, "double": 2, "family": 3}
            cand_mts = [x for x in (rules_pref.min_room_type, llm_min_rt) if x in rank_map]
            merged_min_rt = max(cand_mts, key=lambda x: rank_map[x]) if cand_mts else None

            return CommentPreferences(
                floor_pref=merged_floor_pref,
                specific_floor=merged_specific,
                quiet=bool(rules_pref.quiet or raw.get("quiet", False)),
                away_from=merged_away,
                connecting_or_adjacent_with=merged_adj,
                crib=bool(rules_pref.crib or raw.get("crib", False)),
                family_size=merged_fam,
                step_free_hint=bool(rules_pref.step_free_hint or raw.get("step_free_hint", False)),
                early_arrival=bool(rules_pref.early_arrival or raw.get("early_arrival", False)),
                late_arrival=bool(rules_pref.late_arrival or raw.get("late_arrival", False)),
                min_room_type=merged_min_rt,
                room_move_requested=rules_pref.room_move_requested,
                other_notes=str(raw.get("other_notes") or rules_pref.other_notes)[:160],
                source="llm",
                reasoning="LLM parsed & merged with rule-based constraints",
            )
        except Exception as exc:
            self.logger.debug("LLM comment parse fallback to rules: %s", exc)
            return rules_pref

    # ------------------------------------------------------------------
    # 2. Message Classifier, Safety Guards, & Reply Generator
    # ------------------------------------------------------------------

    @staticmethod
    def validate_topics(raw_topics: list[str]) -> list[str]:
        """Filter topics strictly to TOPIC_WHITELIST; fallback to ['question'] if empty."""
        cleaned: list[str] = []
        for t in raw_topics:
            cand = str(t).strip().lower()
            if cand in TOPIC_WHITELIST and cand not in cleaned:
                cleaned.append(cand)
        return cleaned if cleaned else ["question"]

    @staticmethod
    def compute_escalate(topics: list[str]) -> bool:
        """Deterministic escalation rule: True iff refund or safety is present."""
        return ("refund" in topics) or ("safety" in topics)

    @staticmethod
    def contains_refund_promise(text: str) -> bool:
        """Detect any promise, offer, or implication of refund/compensation/discount."""
        return bool(_REFUND_PROMISE_RE.search(text or ""))

    @staticmethod
    def sanitize_reply_text(text: str, topics: list[str]) -> tuple[str, bool]:
        """Enforce reply safety rules and 400-char cap. Returns (safe_text, was_replaced)."""
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        if not cleaned:
            return AiEngine.build_template_reply(topics), True
        if AiEngine.contains_refund_promise(cleaned):
            return AiEngine.build_template_reply(topics), True
        if "safety" in topics and not re.search(r"\b(staff|help|team|manager|emergency|on the way)\b", cleaned, re.I):
            return AiEngine.build_template_reply(topics), True
        if len(cleaned) > 400:
            trimmed = cleaned[:397].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
            return trimmed, False
        return cleaned, False

    @staticmethod
    def build_template_reply(topics: list[str]) -> str:
        """Safe, polite deterministic reply templates covering all topic combinations."""
        parts: list[str] = []
        if "safety" in topics:
            parts.append(
                "Your safety is our top priority—staff and help are on the way to assist you right now, and a manager has been alerted."
            )
        if "room_problem" in topics and "safety" not in topics:
            parts.append(
                "I am very sorry about the issue in your room; we are sending our maintenance team to resolve it as soon as possible."
            )
        if "noise" in topics:
            parts.append(
                "We apologize for the noise disturbance and will check on it right away so you can rest comfortably."
            )
        if "refund" in topics:
            parts.append(
                "We understand your concern and a manager will review your request and follow up with you directly."
            )
        if "lost_property" in topics:
            parts.append(
                "We have logged your lost item report and our housekeeping team will check carefully and contact you with an update."
            )
        if "late_arrival" in topics:
            parts.append(
                "Thank you for letting us know—we have noted your late arrival on your booking."
            )
        if "early_checkin" in topics:
            parts.append(
                "We have noted your early check-in request and will do our best to accommodate you subject to room availability."
            )
        if "question" in topics or not parts:
            parts.append(
                "Thank you for reaching out—our front desk team is happy to help and has noted your inquiry."
            )

        reply = " ".join(parts)
        if len(reply) > 400:
            reply = reply[:397].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
        return reply

    @staticmethod
    def classify_message_rules(text: str) -> tuple[list[str], bool, str]:
        """Deterministic keyword classification + repair issue extraction."""
        low = (text or "").lower()
        matched: list[str] = []
        for topic in TOPIC_WHITELIST:
            if any(kw in low for kw in _TOPIC_KEYWORDS[topic]):
                matched.append(topic)

        # Avoid noisy 'question' only if '?' was the sole trigger alongside clear actionable topics unless genuine question
        topics = AiEngine.validate_topics(matched)

        repair_match = _REPAIR_TRIGGER_RE.search(text or "")
        # Exclude pure false-positives like "broken glass" if only safety cleanup, wait—broken glass/window still benefits from check/repair,
        # and only trigger repair if room_problem or hardware keyword matched!
        repair_needed = bool(repair_match and ("room_problem" in topics or "safety" in topics))
        repair_issue = ""
        if repair_needed and repair_match:
            # Grab concise surrounding phrase
            start = max(0, repair_match.start() - 12)
            end = min(len(text), repair_match.end() + 24)
            repair_issue = re.sub(r"\s+", " ", text[start:end]).strip(" .,!?")
        return topics, repair_needed, repair_issue

    def process_message(
        self,
        msg: MessageTask,
        booking: Optional[Booking] = None,
    ) -> MessageDecision:
        """Classify a guest message and craft a safe, compliant reply."""
        rule_topics, rule_repair, rule_issue = self.classify_message_rules(msg.text)
        rule_escalate = self.compute_escalate(rule_topics)
        rule_reply = self.build_template_reply(rule_topics)
        rule_room_updates = self.extract_room_requirement_updates(msg.text)

        if not self.llm_enabled or self._circuit_is_open():
            return MessageDecision(
                topics=rule_topics,
                escalate=rule_escalate,
                reply_text=rule_reply,
                repair_needed=rule_repair,
                repair_issue=rule_issue,
                source="rules",
                reasoning=f"Rule classifier matched topics={rule_topics}, repair={rule_repair}",
                room_updates=rule_room_updates,
            )

        booking_ctx = ""
        if booking is not None:
            booking_ctx = (
                f"Guest: {booking.guest or 'Guest'}, Room: {booking.room or 'unassigned'}, "
                f"Status: {booking.status}, Room type: {booking.room_type}, step_free: {booking.step_free}"
            )
        prompt = (
            "Classify this hotel guest message and draft a short, polite, empathetic reply (<= 350 chars).\n"
            f"Allowed topics ONLY: {list(TOPIC_WHITELIST)}.\n"
            "Rules:\n"
            "- Include EVERY topic that applies.\n"
            "- NEVER promise, offer, or imply a refund, compensation, or discount. If refund requested, say a manager will review it and get back to them.\n"
            "- If safety risk (injury, fire, smoke, gas, electric, glass, locked in), state staff/help is on the way and a manager has been alerted.\n"
            "- Never invent times, names, or policies. Do not guarantee early check-in.\n"
            "- Also detect if the guest requests a room requirement change (e.g. bigger bed / sister joining -> min_room_type='double', family/3+ guests -> 'family', wheelchair/no stairs -> step_free=true, quiet room -> quiet=true, higher/lower floor -> floor_pref='high'|'low').\n"
            "- Return strict JSON: {topics: [...], reply_text: str, repair_needed: bool, repair_issue: str, "
            "room_updates: {min_room_type: 'double'|'family'|null, step_free: bool, quiet: bool, floor_pref: 'high'|'low'|'specific'|'none', specific_floor: int|null, room_move_requested: bool}, reasoning: str}.\n"
            f"Booking context: {booking_ctx or 'none'}\n"
            f"Message: {msg.text}"
        )
        try:
            resp = self._chat_completion(
                [
                    {"role": "system", "content": "You are a careful hotel operations assistant. Return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                json_mode=True,
            )
            raw = self._extract_json(resp["choices"][0]["message"]["content"])
            llm_topics = self.validate_topics(raw.get("topics") or [])

            # Ensure deterministic safety/refund detection is never missed by LLM
            combined = list(llm_topics)
            for must_keep in ("safety", "refund", "room_problem", "lost_property"):
                if must_keep in rule_topics and must_keep not in combined:
                    combined.append(must_keep)
            if len(combined) > 1 and "question" in combined and "question" not in (raw.get("topics") or []):
                combined = [t for t in combined if t != "question"]
            final_topics = self.validate_topics(combined)
            final_escalate = self.compute_escalate(final_topics)

            raw_reply = str(raw.get("reply_text") or "")
            safe_reply, was_replaced = self.sanitize_reply_text(raw_reply, final_topics)
            repair_needed = bool(raw.get("repair_needed", False) or rule_repair)
            repair_issue = str(raw.get("repair_issue") or rule_issue or "room issue")[:60]

            merged_updates = dict(rule_room_updates)
            llm_ru = raw.get("room_updates") if isinstance(raw.get("room_updates"), dict) else {}
            llm_mt = str(llm_ru.get("min_room_type") or "").strip().lower()
            if llm_mt in ("double", "family"):
                rank_map = {"single": 1, "double": 2, "family": 3}
                cur_mt = merged_updates.get("min_room_type")
                if not cur_mt or rank_map[llm_mt] > rank_map.get(cur_mt, 1):
                    merged_updates["min_room_type"] = llm_mt
            if llm_ru.get("step_free"):
                merged_updates["step_free"] = True
            if llm_ru.get("quiet"):
                merged_updates["quiet"] = True
            if llm_ru.get("room_move_requested"):
                merged_updates["room_move_requested"] = True
            llm_fp = str(llm_ru.get("floor_pref") or "").lower()
            if llm_fp in ("high", "low", "specific") and "floor_pref" not in merged_updates:
                merged_updates["floor_pref"] = llm_fp
                if llm_fp == "specific" and llm_ru.get("specific_floor") in (1, 2, 3, 4):
                    merged_updates["specific_floor"] = int(llm_ru["specific_floor"])

            return MessageDecision(
                topics=final_topics,
                escalate=final_escalate,
                reply_text=safe_reply,
                repair_needed=repair_needed,
                repair_issue=repair_issue,
                source="rules" if was_replaced else "llm",
                reasoning=str(raw.get("reasoning") or "LLM classified & drafted reply")[:200],
                room_updates=merged_updates,
            )
        except Exception as exc:
            self.logger.warning("LLM message processing failed, using rules fallback: %s", exc)
            return MessageDecision(
                topics=rule_topics,
                escalate=rule_escalate,
                reply_text=rule_reply,
                repair_needed=rule_repair,
                repair_issue=rule_issue,
                source="rules",
                reasoning=f"Fallback to rules after LLM failure: {exc}",
                room_updates=rule_room_updates,
            )

    # ------------------------------------------------------------------
    # 3. Mid-Day Notice Interpreter (Tool-Calling Agent + Rules Fallback)
    # ------------------------------------------------------------------

    @staticmethod
    def _notice_tools_schema() -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_state_snapshot",
                    "description": "Get current rooms, occupied guests, unassigned bookings, active cleaners/repairers, and blocked rooms.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_free_clean_rooms",
                    "description": "List all currently free, clean, unblocked rooms with floor and type.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "assign_room",
                    "description": "Assign a free clean room to an unassigned booking.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "booking_id": {"type": "string"},
                            "room": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["booking_id", "room", "reason"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "move_guest",
                    "description": "Move a checked-in guest to a different valid room because of the notice.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "booking_id": {"type": "string"},
                            "new_room": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["booking_id", "new_room", "reason"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "queue_clean",
                    "description": "Queue a room for cleaning with priority ('urgent' or 'normal').",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "room": {"type": "string"},
                            "priority": {"type": "string", "enum": ["urgent", "normal"]},
                        },
                        "required": ["room", "priority"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "queue_repair",
                    "description": "Queue a room for repair with priority ('safety' or 'normal').",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "room": {"type": "string"},
                            "priority": {"type": "string", "enum": ["safety", "normal"]},
                        },
                        "required": ["room", "priority"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "set_room_blocked",
                    "description": "Block a room from future assignments and cleaning (e.g., out of service, flood).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "room": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["room", "reason"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "set_floor_blocked",
                    "description": "Block an entire floor (1-4) from assignments and cleaning.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "floor": {"type": "integer"},
                            "reason": {"type": "string"},
                        },
                        "required": ["floor", "reason"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "send_reply_hint",
                    "description": "Record a guest communication hint/note for handling replies related to this notice.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "message_context": {"type": "string"},
                        },
                        "required": ["message_context"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "add_note",
                    "description": "Add an operational note or manual to-do item for the human operator.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "note": {"type": "string"},
                        },
                        "required": ["note"],
                    },
                },
            },
        ]

    @staticmethod
    def extract_notice_deadline(text: str, hotel_time: str, state: HotelState) -> Optional[str]:
        """Detect deadline from notice text ('by 14:00', 'within 2 hours', 'before noon')."""
        low = text.lower()
        m_within = re.search(r"\bwithin\s+(\d+(?:\.\d+)?)\s*(hour|hours|hr|hrs|minute|minutes|min|mins)\b", low)
        if m_within:
            val = float(m_within.group(1))
            unit = m_within.group(2)
            mins = val * 60.0 if unit.startswith("h") else val
            return add_hotel_minutes(hotel_time, mins, anchor_date=state.anchor_date)

        if "before noon" in low or "by noon" in low:
            return add_hotel_minutes(
                f"{hotel_time[:10]} 12:00:00" if len(hotel_time) > 8 else "12:00",
                0.0,
                anchor_date=state.anchor_date,
            )

        m_by = re.search(
            r"\b(?:by|before|until|at|no later than)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b",
            low,
        )
        if m_by:
            hh = int(m_by.group(1))
            mm = int(m_by.group(2) or 0)
            ampm = m_by.group(3)
            if ampm == "pm" and hh < 12:
                hh += 12
            elif ampm == "am" and hh == 12:
                hh = 0
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                dt = parse_hotel_time(f"{hh:02d}:{mm:02d}", anchor_date=state.anchor_date)
                if dt is not None:
                    return dt.strftime("%H:%M:%S") if state.anchor_date is None else dt.isoformat(timespec="seconds")
        return None

    @staticmethod
    def interpret_notice_rules(notice_text: str, hotel_time: str, state: HotelState) -> NoticePlan:
        """Deterministic keyword/regex notice interpreter fallback."""
        low = notice_text.lower()
        deadline_at = AiEngine.extract_notice_deadline(notice_text, hotel_time, state)
        actions: list[NoticeAction] = []
        manual_todos: list[str] = []

        # Extract rooms and room ranges (e.g. 201-205)
        mentioned_rooms: list[str] = []
        for m_range in re.finditer(r"\b([1-4]0[1-5])\s*(?:-|to)\s*([1-4]0[1-5])\b", low):
            r_start, r_end = int(m_range.group(1)), int(m_range.group(2))
            if r_start <= r_end:
                for cand in range(r_start, r_end + 1):
                    s = str(cand)
                    if s in ALL_ROOMS and s not in mentioned_rooms:
                        mentioned_rooms.append(s)

        for m_room in re.finditer(r"\b([1-4]0[1-5])\b", low):
            s = m_room.group(1)
            if s not in mentioned_rooms:
                mentioned_rooms.append(s)

        # Expand vertical room columns ("above and below ... on every floor", "directly above/below", etc.)
        has_above = bool(re.search(r"\b(directly\s+above|above\s+it|rooms?\s+above)\b", low))
        has_below = bool(re.search(r"\b(directly\s+below|below\s+it|underneath|rooms?\s+below)\b", low))
        has_every_floor = bool(
            re.search(r"\b(every\s+floor|all\s+floors|vertical\s+stack|same\s+column)\b", low)
        )
        if mentioned_rooms and (has_above or has_below or has_every_floor):
            for base_r in list(mentioned_rooms):
                base_fl = int(base_r[0])
                col_suffix = base_r[1:]
                for fl in (1, 2, 3, 4):
                    include_fl = (
                        has_every_floor
                        or (has_above and has_below)
                        or (has_above and fl >= base_fl)
                        or (has_below and fl <= base_fl)
                    )
                    if include_fl:
                        cand = f"{fl}{col_suffix}"
                        if cand in ALL_ROOMS and cand not in mentioned_rooms:
                            mentioned_rooms.append(cand)

        # Extract floors
        mentioned_floors: list[int] = []
        for m_fl in re.finditer(r"\b(?:floor\s*([1-4])|([1-4])(?:st|nd|rd|th)\s+floor)\b", low):
            fl = int(m_fl.group(1) or m_fl.group(2))
            if fl not in mentioned_floors:
                mentioned_floors.append(fl)

        is_outage = bool(
            re.search(
                r"\b(out of service|closed|close|blocked|unavailable|flood\w*|leak\w*|burst|broken|damaged|unsafe|evacuate|"
                r"power outage|no water|unusable|condemned|must be empty|stay empty|keep empty|inspector|inspection|"
                r"quarantine|fumigat\w*|stay that way)\b",
                low,
            )
        )
        is_clean_hold = bool(
            re.search(
                r"\b(do not clean|don't clean|no cleaning|stop cleaning|pause cleaning|cleaners? (?:off|restricted|unavailable|cannot enter)|hold cleaning)\b",
                low,
            )
        )
        is_repair_req = bool(re.search(r"\b(repair|fix|maintenance|broken|leak|burst|pipe)\b", low))
        is_clean_req = bool(
            re.search(r"\b(must be (?:empty and )?clean\w*|needs? cleaning|urgent clean\w*|clean immediately|be clean)\b", low)
        ) and not is_clean_hold
        is_move_req = bool(
            re.search(r"\b(mov(?:e|ed|ing)|relocat(?:e|ed|ing)|transfer(?:red|ring)?|vacat(?:e|ed|ing)|evacuat(?:e|ed|ing)|empty)\b", low)
        ) or is_outage

        affected_rooms = set(mentioned_rooms)
        for fl in mentioned_floors:
            for r in ALL_ROOMS:
                if int(r[0]) == fl:
                    affected_rooms.add(r)

        if is_outage or is_move_req:
            for fl in mentioned_floors:
                actions.append(
                    NoticeAction(
                        action="set_floor_blocked",
                        params={"floor": fl, "reason": f"Notice: {notice_text[:80]}", "allow_clean": is_clean_req},
                        reason=f"Floor {fl} mentioned in notice",
                    )
                )
            for r in mentioned_rooms:
                actions.append(
                    NoticeAction(
                        action="set_room_blocked",
                        params={"room": r, "reason": f"Notice: {notice_text[:80]}", "allow_clean": is_clean_req},
                        reason=f"Room {r} must stay empty/blocked per notice",
                    )
                )

        if is_clean_hold:
            targets = list(affected_rooms) if affected_rooms else list(ALL_ROOMS)
            for r in targets:
                actions.append(
                    NoticeAction(
                        action="set_cleaning_hold",
                        params={"room": r, "reason": "Notice cleaning restriction"},
                        reason="Notice restricts cleaning",
                    )
                )

        if is_repair_req and mentioned_rooms:
            for r in mentioned_rooms:
                actions.append(
                    NoticeAction(
                        action="queue_repair",
                        params={"room": r, "priority": "safety" if "unsafe" in low or "flood" in low or "burst" in low else "normal"},
                        reason=f"Notice requests/implies repair on room {r}",
                    )
                )

        if is_move_req and affected_rooms:
            with state.lock:
                for b_id, bk in state.bookings.items():
                    if bk.status in ("checked_in", "arrived", "confirmed") and (
                        bk.room in affected_rooms or bk.planned_room in affected_rooms
                    ):
                        occupied_r = bk.room or bk.planned_room
                        actions.append(
                            NoticeAction(
                                action="move_guest",
                                params={"booking_id": b_id, "new_room": "AUTO", "reason": f"Notice requires vacating {occupied_r}"},
                                reason=f"Guest {b_id} is in affected room {occupied_r}",
                            )
                        )

        if is_clean_req and mentioned_rooms:
            for r in mentioned_rooms:
                actions.append(
                    NoticeAction(
                        action="queue_clean",
                        params={"room": r, "priority": "urgent", "allow_when_blocked": True},
                        reason=f"Notice requires room {r} clean by {deadline_at or 'deadline'}",
                    )
                )

        hold_until: Optional[str] = None
        if deadline_at:
            m_dur = re.search(r"\bfor\s+(one|two|three|\d+)\s+(hour|hours|hr|hrs|minute|minutes|min|mins)\b", low)
            if m_dur:
                word_map = {"one": 1.0, "two": 2.0, "three": 3.0}
                dval = word_map.get(m_dur.group(1), None)
                if dval is None:
                    dval = float(m_dur.group(1))
                dmins = dval * 60.0 if m_dur.group(2).startswith("h") else dval
                hold_until = add_hotel_minutes(deadline_at, dmins, anchor_date=state.anchor_date)

        if re.search(r"\b(vip|double[- ]?book|compensation|manual)\b", low) or not actions:
            manual_todos.append(
                f"Operator review required for notice ({hotel_time}): {notice_text}"
            )
            actions.append(
                NoticeAction(
                    action="add_note",
                    params={"note": f"Notice needs review: {notice_text}"},
                    reason="Flagged for operator review",
                )
            )

        summary = (
            f"Rules parsed {len(actions)} action(s) "
            f"(rooms={sorted(affected_rooms) if affected_rooms else 'none'}, deadline={deadline_at or 'none'})"
        )
        return NoticePlan(
            summary=summary,
            deadline_at=deadline_at,
            actions=actions,
            manual_todos=manual_todos,
            source="rules",
            reasoning=summary,
            target_rooms=sorted(affected_rooms),
            keep_empty=bool((is_outage or is_move_req) and affected_rooms),
            must_be_clean=is_clean_req,
            hold_until=hold_until,
        )

    def interpret_notice(self, notice_text: str, hotel_time: str, state: HotelState) -> NoticePlan:
        """Interpret a mid-day notice via tool-calling LLM agent (max 2 rounds), falling back to rules."""
        rules_plan = self.interpret_notice_rules(notice_text, hotel_time, state)
        if not self.llm_enabled or self._circuit_is_open():
            return rules_plan

        tools = self._notice_tools_schema()
        system_msg = (
            "You are an expert Hotel Operations Manager handling an urgent mid-day notice.\n"
            "Inspect the hotel state using the read tools if needed, then propose safe, valid actions via the action tools "
            "AND finish with a strict JSON summary: "
            '{"summary": str, "deadline_detected": str|null, "manual_todos": [str], "reasoning": str}.\n'
            "CRITICAL TOOL RULES:\n"
            "- For ANY guest already checked_in to a room that must be vacated/emptied, ALWAYS call move_guest (NOT assign_room!) and pick a clean free room of >= their booked room_type (floor 1 if step_free).\n"
            "- ALWAYS call set_room_blocked on rooms that must remain empty/unavailable/out of service so no new guests are assigned there.\n"
            "- If rooms must be clean, call queue_clean(room, priority='urgent').\n"
            "Hard rules: NEVER downgrade room type; step_free guests MUST stay on floor 1; "
            "NEVER clean an occupied room; max 2 cleaners, max 1 repairer; never assign to blocked rooms."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_msg},
            {
                "role": "user",
                "content": f"Hotel time: {hotel_time}\nNotice text: {notice_text}\nSnapshot: {json.dumps(state.snapshot_summary_dict())}",
            },
        ]

        proposed_actions: list[NoticeAction] = []
        manual_todos: list[str] = []
        summary = ""
        reasoning = ""
        deadline_at = rules_plan.deadline_at

        try:
            for round_idx in range(2):
                resp = self._chat_completion(messages, tools=tools, temperature=0.1)
                msg = resp["choices"][0]["message"]
                messages.append(msg)
                tool_calls = msg.get("tool_calls") or []

                if not tool_calls:
                    content = msg.get("content") or ""
                    try:
                        parsed = self._extract_json(content)
                        summary = str(parsed.get("summary") or summary)
                        reasoning = str(parsed.get("reasoning") or content)[:300]
                        if parsed.get("manual_todos"):
                            manual_todos.extend(str(x) for x in parsed["manual_todos"])
                    except Exception:
                        reasoning = content[:300]
                    break

                for tc in tool_calls:
                    tc_id = tc.get("id", f"call_{round_idx}")
                    fn = tc.get("function") or {}
                    fn_name = fn.get("name", "")
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except ValueError:
                        args = {}

                    if fn_name == "get_state_snapshot":
                        tool_out = state.snapshot_summary_dict()
                    elif fn_name == "list_free_clean_rooms":
                        tool_out = [
                            {"room": r.room, "floor": r.floor, "type": r.room_type}
                            for r in state.free_clean_rooms()
                        ]
                    elif fn_name in (
                        "assign_room",
                        "move_guest",
                        "queue_clean",
                        "queue_repair",
                        "set_room_blocked",
                        "set_floor_blocked",
                        "send_reply_hint",
                        "add_note",
                    ):
                        proposed_actions.append(
                            NoticeAction(
                                action=fn_name,
                                params=args,
                                reason=str(args.get("reason") or args.get("note") or f"LLM tool {fn_name}"),
                            )
                        )
                        if fn_name == "add_note" and args.get("note"):
                            manual_todos.append(str(args["note"]))
                        tool_out = {"queued_for_validation": True, "action": fn_name, "params": args}
                    else:
                        tool_out = {"error": f"Unknown tool {fn_name}"}

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": json.dumps(tool_out),
                        }
                    )

            if not proposed_actions and not manual_todos:
                self.logger.warning("LLM notice agent produced empty plan; falling back to rules")
                return rules_plan

            # Merge deterministic rules safety actions if LLM omitted blocks/moves/cleans
            merged_actions = list(proposed_actions)
            existing_sigs = {
                (a.action, str(a.params.get("booking_id") or a.params.get("room") or a.params.get("floor") or ""))
                for a in merged_actions
            }
            for ra in rules_plan.actions:
                sig = (ra.action, str(ra.params.get("booking_id") or ra.params.get("room") or ra.params.get("floor") or ""))
                if ra.action in ("set_room_blocked", "set_floor_blocked", "move_guest", "queue_clean", "set_cleaning_hold"):
                    if sig not in existing_sigs:
                        merged_actions.append(ra)
                        existing_sigs.add(sig)

            return NoticePlan(
                summary=summary or f"LLM proposed {len(proposed_actions)} action(s) + merged safety actions",
                deadline_at=deadline_at,
                actions=merged_actions,
                manual_todos=manual_todos,
                source="llm",
                reasoning=reasoning or "LLM tool-calling notice plan",
                target_rooms=rules_plan.target_rooms,
                keep_empty=rules_plan.keep_empty,
                must_be_clean=rules_plan.must_be_clean,
                hold_until=rules_plan.hold_until,
            )
        except Exception as exc:
            self.logger.warning("LLM notice agent failed, using deterministic fallback: %s", exc)
            return rules_plan
