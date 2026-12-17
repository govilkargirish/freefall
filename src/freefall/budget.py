"""Monthly spending limit and usage tracking for paid model calls.

Every planner, decider and grounder call goes through `get_provider`, which
wraps paid providers in a `BudgetedProvider`. Before a call starts, the
wrapper estimates its worst-case cost (the prompt and images in, `max_tokens`
out) and refuses it with `BudgetExceeded` when the month's spend plus that
estimate would pass `monthly_limit_usd`. So Freefall stops *before* the limit,
not after it. After the call, the real token counts the provider reported
(or the estimate, when it reported none) are added to a small ledger:

  <data_dir>/usage.json   (~/.freefall/usage.json; FREEFALL_USAGE_FILE overrides)

The ledger keeps one entry per calendar month (local time), so the limit
resets on the 1st. Live mode reports its usage with `record_live`.

Prices are USD per million tokens, input and output. The built-in table
covers Anthropic's current models and the models Freefall ships as
defaults; any other paid model is charged at `UNKNOWN_PRICE` (on purpose
high, so an unknown model stops early rather than late) unless the config's
[pricing] table names it. Local servers (Ollama, LM Studio, vLLM, a
loopback openai-compatible server), the scripted `fake` model and the
ChatGPT plan (billed by subscription, not per token) cost nothing here.

This is an estimate from token counts, not the provider's invoice: set a
hard limit in the provider's own console too.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from .config import split_spec
from .providers.base import Frame, Message, ProviderError, ToolSpec

USAGE_FILE_ENV = "FREEFALL_USAGE_FILE"
FILE_NAME = "usage.json"
DEFAULT_LIMIT_USD = 20.0
WARN_FRACTION = 0.8

# USD per 1M tokens: (input, output). Keys are model ids with dots written as
# dashes; a model matches the longest key it starts with, so dated or
# suffixed ids ("claude-haiku-5-5-latest") still match.
PRICES: dict[str, tuple[float, float]] = {
    # Anthropic, first-party API rates.
    "claude-fable-5-2": (8.00, 40.00),
    "claude-mythos-5-2": (8.00, 40.00),
    "claude-fable-5-1": (10.00, 50.00),
    "claude-mythos-5-1": (10.00, 50.00),
    "claude-fable-5": (10.00, 50.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    # Haiku 5.5: prompts up to 100K tokens (Freefall's are far smaller).
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
    # Freefall's other built-in defaults (live/base.py PRICES, text rates).
    "gemini-3-5-flash-lite": (0.30, 2.50),
    "gemini-3-1-flash-lite": (0.25, 1.50),
    "gpt-6-luna": (0.10, 0.50),
}
# Charged for a paid model the table does not know. Deliberately at the top
# of the range: set its real price under [pricing] in config.toml.
UNKNOWN_PRICE = (10.00, 50.00)

FREE_VENDORS = frozenset({"fake", "ollama", "lmstudio", "vllm", "chatgpt", "codex"})

# Rough input size, for the estimate made before a call.
CHARS_PER_TOKEN = 3.5
IMAGE_TOKENS_MAX = 1600


class BudgetExceeded(ProviderError):
    """A call would pass the monthly spending limit, so it was not made."""


def normalize_model(model: str) -> str:
    """'anthropic/claude-haiku-5.5' -> 'claude-haiku-5-5' (OpenRouter and
    Vercel ids carry the maker's name first)."""
    name = model.strip().lower().rsplit("/", 1)[-1]
    return name.replace(".", "-")


def is_free(spec: str, config=None) -> bool:
    vendor, _ = split_spec(spec)
    if vendor in FREE_VENDORS:
        return True
    if vendor == "openai-compatible" and config is not None:
        from .config import _is_loopback
        from urllib.parse import urlsplit

        try:
            return _is_loopback(urlsplit(config.base_url_unchecked(vendor)).hostname)
        except ValueError:
            return False
    return False


def price_for(spec: str, pricing: dict[str, Any] | None = None) -> tuple[float, float]:
    """(input, output) USD per 1M tokens for a `vendor:model` spec."""
    vendor, model = split_spec(spec)
    for key in (spec.strip().lower(), f"{vendor}:{model.lower()}", model.lower(), normalize_model(model)):
        if pricing and key in pricing:
            return _price_pair(pricing[key], key)
    name = normalize_model(model)
    best = ""
    for key in PRICES:
        if name.startswith(key) and len(key) > len(best):
            best = key
    return PRICES[best] if best else UNKNOWN_PRICE


def _price_pair(value: Any, key: str = "") -> tuple[float, float]:
    ok = (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
        and all(math.isfinite(v) and v >= 0 for v in value)
    )
    if not ok:
        raise ValueError(f"pricing {key!r} must be [input, output] in USD per million tokens, got {value!r}")
    return float(value[0]), float(value[1])


def check_pricing(value: Any) -> dict[str, list[float]]:
    """Validate the config's [pricing] table."""
    if not isinstance(value, dict):
        raise ValueError(f"config 'pricing' must be a table, got {value!r}")
    return {str(k).strip().lower(): list(_price_pair(v, str(k))) for k, v in value.items()}


def cost_usd(price: tuple[float, float], input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6


def estimate_input_tokens(messages: Sequence[Message], images: Sequence[Frame]) -> int:
    chars = sum(len(m.content) for m in messages)
    tokens = math.ceil(chars / CHARS_PER_TOKEN)
    for f in images:
        w, h = getattr(f, "width", 0) or 0, getattr(f, "height", 0) or 0
        tokens += min(IMAGE_TOKENS_MAX, math.ceil(w * h / 750)) if w and h else IMAGE_TOKENS_MAX
    return tokens


def month_key(now: float | None = None) -> str:
    return time.strftime("%Y-%m", time.localtime(now))


# ------------------------------------------------------------------- ledger
def _lock_module():
    from . import app_notes

    return app_notes


@dataclass
class MonthUsage:
    usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    by_model: dict[str, float] | None = None


class Ledger:
    """The usage file: {"version": 1, "months": {"2026-12": {...}}}.
    Read-modify-write under the same cross-platform lock as the per-app
    notes (flock, or msvcrt.locking on Windows), atomic replace."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()

    @classmethod
    def for_config(cls, config) -> Ledger:
        override = os.environ.get(USAGE_FILE_ENV, "").strip()
        if override:
            return cls(override)
        return cls(Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser() / FILE_NAME)

    def _read(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"version": 1, "months": {}}
        except (OSError, ValueError):
            # A damaged ledger must not hide past spend by reading as zero:
            # refuse paid calls until it is fixed or removed.
            raise BudgetExceeded(
                f"the usage file {self.path} cannot be read, so spend this month is unknown; "
                "fix or delete it (deleting resets this month's count)"
            ) from None
        if not isinstance(raw, dict) or not isinstance(raw.get("months"), dict):
            raise BudgetExceeded(f"the usage file {self.path} is not a Freefall usage file; fix or delete it")
        return raw

    def month(self, key: str | None = None) -> MonthUsage:
        entry = self._read()["months"].get(key or month_key()) or {}
        return MonthUsage(
            usd=float(entry.get("usd", 0.0) or 0.0),
            input_tokens=int(entry.get("input_tokens", 0) or 0),
            output_tokens=int(entry.get("output_tokens", 0) or 0),
            calls=int(entry.get("calls", 0) or 0),
            by_model=dict(entry.get("by_model") or {}),
        )

    def spent(self, key: str | None = None) -> float:
        return self.month(key).usd

    @contextmanager
    def _locked(self):
        notes = _lock_module()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path.with_name(self.path.name + ".lock"), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if notes.fcntl is not None:
                notes.fcntl.flock(fd, notes.fcntl.LOCK_EX)
                yield
            elif notes.msvcrt is not None:
                notes._lock_windows(fd)
                try:
                    yield
                finally:
                    os.lseek(fd, 0, os.SEEK_SET)
                    notes.msvcrt.locking(fd, notes.msvcrt.LK_UNLCK, 1)
            else:
                yield
        finally:
            os.close(fd)

    def add(self, model: str, usd: float, input_tokens: int, output_tokens: int, key: str | None = None) -> float:
        """Add one call; returns the month's new total."""
        key = key or month_key()
        with self._locked():
            data = self._read()
            entry = data["months"].setdefault(key, {})
            entry["usd"] = round(float(entry.get("usd", 0.0)) + usd, 6)
            entry["input_tokens"] = int(entry.get("input_tokens", 0)) + int(input_tokens)
            entry["output_tokens"] = int(entry.get("output_tokens", 0)) + int(output_tokens)
            entry["calls"] = int(entry.get("calls", 0)) + 1
            by_model = entry.setdefault("by_model", {})
            by_model[model] = round(float(by_model.get(model, 0.0)) + usd, 6)
            self._write(data)
            return entry["usd"]

    def reset(self, key: str | None = None) -> None:
        key = key or month_key()
        with self._locked():
            try:
                data = self._read()
            except BudgetExceeded:
                data = {"version": 1, "months": {}}
            data["months"].pop(key, None)
            self._write(data)

    def _write(self, data: dict[str, Any]) -> None:
        notes = _lock_module()
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, sort_keys=True)
            notes._while_shared(lambda: os.replace(tmp, self.path))
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


# ------------------------------------------------------------------- budget
class Budget:
    """The month's limit and the calls in flight in this process."""

    _inflight: dict[str, float] = {}  # ledger path -> reserved USD, shared by every Budget in this process

    def __init__(self, config, ledger: Ledger | None = None):
        self.config = config
        self.ledger = ledger or Ledger.for_config(config)
        self.limit = float(getattr(config, "monthly_limit_usd", DEFAULT_LIMIT_USD) or 0.0)
        self.pricing = getattr(config, "pricing", None) or {}
        self._warned = False

    @property
    def _key(self) -> str:
        return str(self.ledger.path)

    def reserve(self, spec: str, estimate: float) -> None:
        """Refuse (BudgetExceeded) when spend + calls in flight + `estimate`
        would pass the limit; otherwise hold `estimate` until `settle`."""
        if self.limit <= 0:
            Budget._inflight[self._key] = Budget._inflight.get(self._key, 0.0) + estimate
            return
        spent = self.ledger.spent()
        held = Budget._inflight.get(self._key, 0.0)
        if spent + held + estimate > self.limit:
            raise BudgetExceeded(
                f"monthly spending limit reached: ${spent:.2f} of ${self.limit:.2f} used this month, and the "
                f"next call to {spec} could cost up to ${estimate:.4f}. Raise monthly_limit_usd in "
                "config.toml (or FREEFALL_MONTHLY_LIMIT_USD), or wait for next month. "
                "`freefall usage` shows the details."
            )
        Budget._inflight[self._key] = held + estimate

    def settle(self, spec: str, estimate: float, input_tokens: int, output_tokens: int, usd: float) -> None:
        Budget._inflight[self._key] = max(0.0, Budget._inflight.get(self._key, 0.0) - estimate)
        if usd <= 0 and not (input_tokens or output_tokens):
            return
        total = self.ledger.add(spec, usd, input_tokens, output_tokens)
        if self.limit > 0 and not self._warned and total >= WARN_FRACTION * self.limit:
            self._warned = True
            print(
                f"freefall: ${total:.2f} of the ${self.limit:.2f} monthly limit used",
                file=sys.stderr,
                flush=True,
            )

    def check_live(self, spec: str) -> None:
        """Before a Live session starts: refuse when the limit is already used up."""
        if self.limit > 0 and self.ledger.spent() >= self.limit:
            raise BudgetExceeded(
                f"monthly spending limit reached (${self.limit:.2f}); Live mode with {spec} is off until "
                "next month or until monthly_limit_usd is raised"
            )

    def record_live(self, spec: str, usd: float, input_tokens: int, output_tokens: int) -> bool:
        """Add Live mode usage; returns False once the limit is used up (the
        caller ends the session)."""
        if usd > 0 or input_tokens or output_tokens:
            total = self.ledger.add(spec, usd, input_tokens, output_tokens)
        else:
            total = self.ledger.spent()
        return self.limit <= 0 or total < self.limit


class BudgetedProvider:
    """Wraps a paid provider: checks the limit before each call and records
    the cost after it. Every other attribute is the wrapped provider's."""

    _own = frozenset({"_inner", "_budget", "_spec"})

    def __init__(self, inner, budget: Budget, spec: str):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_budget", budget)
        object.__setattr__(self, "_spec", spec)

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name: str, value) -> None:
        if name in BudgetedProvider._own:
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    @property
    def wrapped(self):
        return self._inner

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        budget, spec = self._budget, self._spec
        price = price_for(spec, budget.pricing)
        est_in = estimate_input_tokens(messages, images)
        estimate = cost_usd(price, est_in, max_tokens)
        budget.reserve(spec, estimate)
        out_chars = 0
        started = False
        try:
            kwargs: dict[str, Any] = {"images": images, "max_tokens": max_tokens}
            if tools:
                kwargs["tools"] = tools
            async for delta in self._inner.stream(messages, **kwargs):
                started = True
                out_chars += len(delta)
                yield delta
        finally:
            timing = getattr(self._inner, "timing", None)
            tin = getattr(timing, "input_tokens", None)
            tout = getattr(timing, "output_tokens", None)
            if not started and tin is None and tout is None:
                # Refused before any reply (no key, a 4xx): providers do not
                # bill a request they rejected, and nothing was reported.
                budget.settle(spec, estimate, 0, 0, 0.0)
            else:
                # Missing counts fall back to the estimate made before the call
                # (input) and the text seen (output, never less than that).
                tin = int(tin) if isinstance(tin, int) else est_in
                seen = math.ceil(out_chars / CHARS_PER_TOKEN)
                tout = max(int(tout), seen) if isinstance(tout, int) else max(seen, 1)
                budget.settle(spec, estimate, tin, tout, cost_usd(price, tin, tout))


def wrap(provider, spec: str, config):
    """`provider` wrapped for the budget, or as-is when it costs nothing or
    tracking is off (budget_tracking = false)."""
    if config is None or not getattr(config, "budget_tracking", True) or is_free(spec, config):
        return provider
    return BudgetedProvider(provider, Budget(config), spec)


def report(config, now: float | None = None) -> dict[str, Any]:
    """This month's usage, for `freefall usage` and doctor."""
    ledger = Ledger.for_config(config)
    limit = float(getattr(config, "monthly_limit_usd", DEFAULT_LIMIT_USD) or 0.0)
    key = month_key(now)
    try:
        m = ledger.month(key)
        error = None
    except BudgetExceeded as exc:
        m, error = MonthUsage(by_model={}), str(exc)
    return {
        "month": key,
        "spent_usd": round(m.usd, 4),
        "limit_usd": limit,
        "remaining_usd": round(max(0.0, limit - m.usd), 4) if limit > 0 else None,
        "input_tokens": m.input_tokens,
        "output_tokens": m.output_tokens,
        "calls": m.calls,
        "by_model": m.by_model or {},
        "file": str(ledger.path),
        "tracking": bool(getattr(config, "budget_tracking", True)),
        "error": error,
    }
