"""Gemini client (spec section 4.4 / 7.5).

Uses ``google-genai`` with ``GEMINI_API_KEY``; when the key is absent or the
package is not installed, ``complete()`` returns "" so callers fall back to
template-based drafting. Kept behind a tiny wrapper so tests never need a key.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger(__name__)

# Hard ceiling on ONE Gemini call. The SDK has no timeout of its own, so a
# stalled connection used to hang the caller until the whole job died — from
# Telegram that looks like a dead bot (no reply, ever). Measured calls succeed at
# p50 ~11s, so 20s still fits a normal draft; at the old 45s the two keys burned
# 90s on the SAME stalled model before the fallback model got a turn.
LLM_TIMEOUT_SEC = 20.0

# API surface for every model call. google-genai >=3 defaults to ``v1``, and the
# always-current ``-latest`` aliases do not exist there: each call answers
# 404 NOT_FOUND ("models/gemini-flash-latest is not found for API version v1")
# in ~80ms, so the whole chain — both keys, both tiers — fails instantly and
# Telegram says "Gemini is busy" while the models are perfectly healthy. That
# is exactly what happened on 2026-12-03: requirements.txt allows any 1.x+, CI
# installed 3.7.0, local dev still had 2.16.0 (v1beta default) and worked.
# Pin the surface the aliases live on instead of trusting the SDK default.
GEMINI_API_VERSION = "v1beta"

# Secondary provider: NVIDIA NIM exposes an OpenAI-compatible chat surface.
# Called over plain HTTP (httpx is already a dependency) so this repo keeps a
# single HTTP client instead of pulling in the openai SDK.
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL = "deepseek-ai/deepseek-v4.1-flash"

# Last-resort model for the fallback tier. A tier whose model equals the
# primary's is not a tier: it repeats the same outage. That happened for real —
# the GEMINI_MODEL repo variable was pointed at the pro model, the pool built a
# ONE-model chain, and Telegram answered "Gemini is busy" for two days while
# this alias was answering in 0.5s. Config mistakes must not delete failover.
SAFE_FALLBACK_MODEL = "gemini-flash-lite-latest"


def classify_gemini_error(exc: Exception) -> str:
    """Categorize a google-genai failure for the pool's fallback chain.

    Returns:
    - ``"quota"`` — 429 / RESOURCE_EXHAUSTED (retry another key or model)
    - ``"model"`` — unknown model 404 (retry a different model name)
    - ``"transient"`` — 5xx / timeout (retry)
    - ``"other"`` — semantic errors (retrying never helps)

    Order matters: the 429 body mentions "model: ..." but must classify as
    quota, so quota/rate-limit markers are checked first.
    """
    text = str(exc).lower()
    if any(s in text for s in ("429", "resource_exhausted", "quota", "rate limit")):
        return "quota"
    if ("404" in text or "not found" in text) and "model" in text:
        return "model"
    if any(s in text for s in ("500", "502", "503", "504", "unavailable",
                               "deadline", "timeout", "temporarily")):
        return "transient"
    return "other"


def _model_overloaded(exc: Exception) -> bool:
    """True when Google refused the MODEL (503 UNAVAILABLE), not the key.

    The sibling key hits the same overloaded model, so retrying it only spends
    another timeout: on 2026-12-02 key1 returned 503 in 8s and key2 then burned
    the full 20s ceiling on the very same model before failover could move on.
    """
    text = str(exc).lower()
    if any(s in text for s in ("429", "resource_exhausted", "quota", "rate limit")):
        return False  # quota IS key-level: the sibling key must still be tried
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 503:
        return True
    return "503" in text or "unavailable" in text


def classify_openai_error(exc: Exception) -> str:
    """Categorize an OpenAI-compatible HTTP failure for the pool's chain.

    Same vocabulary as ``classify_gemini_error`` so ``GeminiPool`` can drive
    both providers identically: ``quota`` (429), ``model`` (404),
    ``transient`` (5xx, transport, timeout), ``auth`` (401/403) and ``other``
    (semantic — the only kind that stops the chain).
    """
    status = getattr(getattr(exc, "response", None), "status_code", None)
    text = str(exc).lower()
    if status == 429 or "insufficient_quota" in text or "rate limit" in text:
        return "quota"
    if status == 404:
        return "model"
    if status in (401, 403):
        return "auth"
    if status is not None and 500 <= status <= 599:
        return "transient"
    if status is None or any(s in text for s in ("timeout", "timed out", "connect")):
        return "transient"  # no response body reached us: always retryable
    return "other"


class GeminiClient:
    def __init__(self, api_key: str, model: str = "gemini-flash-latest"):
        self._api_key = api_key
        self._model = model
        self._client = None
        # Failure classification from the last call, for the pool's chain.
        # `timed_out` / `model_unavailable` mean the MODEL is the problem (stall
        # or 503 overload), not the key, so the pool can stop paying the ceiling
        # again on the sibling key for that same model.
        self.timed_out = False
        self.model_unavailable = False
        self.last_error: str | None = None
        self.error_kind: str | None = None
        if api_key:
            try:
                from google import genai  # type: ignore[import-not-found]

                self._client = genai.Client(
                    api_key=api_key,
                    http_options={"api_version": GEMINI_API_VERSION},
                )
            except ImportError:
                log.warning("google-genai not installed; LLM features offline")

    @property
    def available(self) -> bool:
        return self._client is not None

    async def complete(self, prompt: str) -> str:
        self.last_error = None
        self.error_kind = None
        self.timed_out = False
        self.model_unavailable = False
        if not self._client:
            return ""
        try:
            # In google-genai (>=1.x), client.models.generate_content is SYNC
            # and client.aio.models.generate_content is the awaitable variant.
            # The pipeline awaits complete() everywhere, so call through the
            # aio client — awaiting the sync call used to raise TypeError and
            # silently fall back to templates.
            resp = await asyncio.wait_for(
                self._client.aio.models.generate_content(
                    model=self._model,
                    contents=prompt,
                ),
                timeout=LLM_TIMEOUT_SEC,
            )
            return (resp.text or "").strip()
        except TimeoutError:
            self.last_error = f"timeout after {LLM_TIMEOUT_SEC:.0f}s"
            self.error_kind = "transient"
            self.timed_out = True
            log.warning("Gemini call timed out after %.0fs; failing over",
                        LLM_TIMEOUT_SEC)
            return ""
        except Exception as exc:  # quota (429), model 404, transient — pool retries
            self.last_error = str(exc)[:300]
            self.error_kind = classify_gemini_error(exc)
            self.model_unavailable = _model_overloaded(exc)
            log.warning("Gemini call failed (%s): %s", self.error_kind, self.last_error)
            return ""


class OpenAICompatClient:
    """OpenAI-compatible chat client (NVIDIA NIM in production).

    Duck-types ``GeminiClient`` — ``available``, async ``complete()``,
    ``last_error`` / ``error_kind`` — so ``GeminiPool`` fails over to it when
    no Gemini key can serve the call. TEXT ONLY: the pipeline sends prompts,
    never images. ``key_label`` keeps it out of the key1/key2 dashboard slot.
    """

    def __init__(self, api_key: str, model: str = NVIDIA_MODEL,
                 base_url: str = NVIDIA_BASE_URL):
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self.key_label = "nvidia"
        self.timed_out = False
        self.last_error: str | None = None
        self.error_kind: str | None = None

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    async def complete(self, prompt: str) -> str:
        self.last_error = None
        self.error_kind = None
        self.timed_out = False
        if not self._api_key:
            return ""
        try:
            async with httpx.AsyncClient(timeout=LLM_TIMEOUT_SEC) as client:
                resp = await asyncio.wait_for(
                    client.post(
                        f"{self._base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {self._api_key}"},
                        json={
                            "model": self._model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.7,
                        },
                    ),
                    timeout=LLM_TIMEOUT_SEC,
                )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return (content or "").strip()
        except TimeoutError:
            self.last_error = f"timeout after {LLM_TIMEOUT_SEC:.0f}s"
            self.error_kind = "transient"
            self.timed_out = True
            log.warning("%s call timed out after %.0fs; failing over",
                        self.key_label, LLM_TIMEOUT_SEC)
            return ""
        except Exception as exc:  # 429 / 404 / 5xx / transport — pool retries
            self.last_error = str(exc)[:300]
            self.error_kind = classify_openai_error(exc)
            log.warning("%s call failed (%s): %s", self.key_label,
                        self.error_kind, self.last_error)
            return ""


class LLMUsage:
    """Persisted ring buffer of recent Gemini calls (dashboard data).

    PII-SAFE (spec 11): stores only the key alias ("key1"/"key2"), model,
    role, success flag and latency — never prompts, key material or lead data.
    Written to ``state/llm_usage.json`` and committed with the other state
    files so the Telegram bot (a separate ephemeral job) can report the last
    N calls with the /usage command.
    """

    MAX = 100

    def __init__(self, state_dir):
        self._path = Path(state_dir) / "llm_usage.json"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._calls: list[dict] = []
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self._calls = data[-self.MAX:]
        except (FileNotFoundError, json.JSONDecodeError):
            self._calls = []

    def record(self, *, key: str, model: str, role: str, ok: bool,
               latency_ms: int) -> None:
        self._calls.append({
            "key": key, "model": model, "role": role,
            "ok": bool(ok), "ms": int(latency_ms),
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        })
        self._calls = self._calls[-self.MAX:]
        try:
            self._path.write_text(
                json.dumps(self._calls, separators=(",", ":")), encoding="utf-8")
        except OSError:
            pass

    def recent(self, n: int = 20) -> list[dict]:
        return self._calls[-n:]

    def totals(self, n: int = 50) -> dict:
        """Per-key + ok/failed counts over the last n calls (any key count)."""
        calls = self._calls[-n:]
        by_key: dict[str, int] = {}
        for call in calls:
            key = call.get("key", "?")
            by_key[key] = by_key.get(key, 0) + 1
        return {
            "by_key": by_key,
            "ok": sum(1 for c in calls if c.get("ok")),
            "failed": sum(1 for c in calls if not c.get("ok")),
        }


class GeminiKeyState:
    """Persisted per-key health: quota cooldown + failure counts (circuit breaker).

    The bot runs as ephemeral GitHub Actions jobs (each bot-poll / pipeline run
    is a fresh process), so an in-memory "key1 is exhausted" decision would be
    forgotten the moment the job exits. This file-backed tracker is what makes
    the key switch REAL: when a key hits its quota the pool records a cooldown
    here, and every later call — including calls in entirely new jobs — leads
    with the healthy key until the cooldown expires.

    PII-SAFE (spec 11): stores only key aliases ("key1"/"key2"), a cooldown
    timestamp and failure counts — never prompts, key material or lead data.
    Written to ``state/gemini_keys.json`` and committed with the other state
    files.
    """

    COOLDOWN_SEC = 900  # Gemini free-tier quota resets ~hourly; 15 min is plenty

    def __init__(self, state_dir, cooldown_sec: float = COOLDOWN_SEC):
        self._path = Path(state_dir) / "gemini_keys.json"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._cooldown_sec = float(cooldown_sec)
        self._keys: dict[str, dict] = {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._keys = data
        except (FileNotFoundError, json.JSONDecodeError):
            self._keys = {}

    def _save(self) -> None:
        """Atomic write (tempfile + os.replace) — concurrent bot-poll and
        pipeline jobs both write this file, and a torn write would silently
        drop the park (JSONDecodeError reset in __init__). Mirrors
        StateStore.save(): a crashed job never corrupts state."""
        try:
            fd, tmp = tempfile.mkstemp(dir=str(self._path.parent), suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(self._keys, fh, indent=2)
                os.replace(tmp, self._path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except OSError:
            pass

    def on_success(self, key: str) -> None:
        """A call on this key succeeded — clear its cooldown/failures."""
        if key in self._keys:
            self._keys[key].pop("cooldown_until", None)
            self._keys[key]["failures"] = 0
            self._save()

    def on_quota(self, key: str) -> None:
        """This key 429'd — park it behind the healthy key until the cooldown
        passes, so the other key carries the load and the exhausted key is not
        hammered on every call."""
        entry = self._keys.setdefault(key, {"failures": 0})
        entry["failures"] = int(entry.get("failures", 0)) + 1
        entry["cooldown_until"] = time.time() + self._cooldown_sec
        self._save()

    def healthy(self, key: str, now: float | None = None) -> bool:
        """True when the key is not in cooldown (unknown keys are healthy)."""
        now = time.time() if now is None else now
        entry = self._keys.get(key) or {}
        until = float(entry.get("cooldown_until", 0) or 0)
        return until <= now

    def health(self) -> dict:
        """Snapshot for the /usage dashboard: per-key state + failure count."""
        now = time.time()
        out: dict[str, dict] = {}
        for key, entry in self._keys.items():
            until = float(entry.get("cooldown_until", 0) or 0)
            out[key] = {
                "state": "healthy" if until <= now else "cooling-down",
                "failures": int(entry.get("failures", 0)),
                "cooldown_until": until,
            }
        return out


class GeminiPool:
    """Load-splitting + FAILOVER Gemini wrapper — duck-types ``GeminiClient``
    (has ``available`` + async ``complete``) so any code that takes an LLM can
    take a pool instead.

    Fallback chain (per logical call, in order):
        1. primary model on key1 -> key2      (role model: fast / pro)
        2. fallback model on key1 -> key2     (always-current alias,
           ``gemini_model``; re-pointed at ``SAFE_FALLBACK_MODEL`` when the
           config sets it to the primary model, so the tier never vanishes)
    It advances to the next attempt on quota (429), unknown-model 404 and
    transient errors, so a quota-exhausted key or model can never silence the
    bot. A semantic error (``other``) stops the chain immediately — retrying
    other keys/models would just burn the same failure.

    With two API keys configured (``GEMINI_API_KEY`` + ``GEMINI_API_KEY_2``)
    the chain also round-robins which key goes first, splitting the load and
    roughly doubling the free-tier daily quota. When a key actually hits its
    quota it is parked via ``GeminiKeyState`` (state/gemini_keys.json) so the
    OTHER key leads every subsequent call — and the switch persists across the
    ephemeral GitHub Actions jobs that run the bot and the pipeline. Roles pick
    the primary model:
    "fast" (quick judgment: Atlas queries, Scout rationale, Enrichment
    extraction, Followups polish, Inbound labels) vs "pro" (heavier writing:
    outreach drafts, the Lead Agent's conversational brain).

    Every logical call is recorded once into the optional ``usage`` recorder
    (LLMUsage) — the successful attempt's key/model, or the final failure —
    for the /usage dashboard command.
    """

    def __init__(self, settings=None, role: str = "fast", clients: list | None = None,
                 usage: LLMUsage | None = None, fallback_clients: list | None = None,
                 secondary_clients: list | None = None,
                 key_state: GeminiKeyState | None = None):
        # A separate provider, tried LAST and never rotated into the Gemini load
        # split (it has its own free-tier cap, so it must not eat the round-robin).
        self._secondary = (list(secondary_clients)
                           if secondary_clients is not None else [])
        if clients is not None:
            self._clients = list(clients)
            self._fallback = list(fallback_clients) if fallback_clients is not None else []
        else:
            keys = [k for k in (settings.gemini_api_key, settings.gemini_api_key_2) if k]
            primary = (settings.gemini_model_pro if role == "pro"
                       else settings.gemini_model_fast)
            self._clients = [GeminiClient(k, primary) for k in keys]
            fallback = getattr(settings, "gemini_model", "") or ""
            if fallback == primary and primary != SAFE_FALLBACK_MODEL:
                # Do not collapse to a single-tier chain just because an env
                # var / repo variable pointed the fallback at the primary.
                log.warning(
                    "GEMINI_MODEL equals the %s model (%s); keeping %s as the "
                    "fallback tier so failover still has a second model",
                    role, primary, SAFE_FALLBACK_MODEL,
                )
                fallback = SAFE_FALLBACK_MODEL
            if fallback and fallback != primary:
                self._fallback = [GeminiClient(k, fallback) for k in keys]
            else:
                self._fallback = []
            # Optional OpenAI-compatible secondary key. Absent -> the chain is
            # exactly what it was before (Gemini-only).
            nvidia_key = getattr(settings, "nvidia_api_key", "")
            if nvidia_key:
                self._secondary.append(OpenAICompatClient(
                    nvidia_key,
                    getattr(settings, "nvidia_model", "") or NVIDIA_MODEL,
                    getattr(settings, "nvidia_base_url", "") or NVIDIA_BASE_URL,
                ))
        self._start = 0
        self._role = role
        self._usage = usage
        # Persisted circuit breaker: parks a quota-exhausted key so the healthy
        # key leads — across calls AND across ephemeral job processes.
        self._key_state = key_state
        if self._key_state is None and settings is not None:
            self._key_state = GeminiKeyState(settings.state_dir)

    @property
    def available(self) -> bool:
        return any(getattr(c, "available", False)
                   for c in self._clients + self._fallback + self._secondary)

    def _chain(self) -> list[tuple[Any, str]]:
        """Ordered (client, key_label) attempts: primary model per key, then
        fallback model per key. Rotates so key1/key2 alternate going first
        (load splitting); the fallback model always trails its key's primary.
        """
        primary = [(c, f"key{i + 1}") for i, c in enumerate(self._clients)]
        fallback = [(c, f"key{i + 1}") for i, c in enumerate(self._fallback)]
        step = len(primary)
        shift = 0
        if step:
            shift = self._start % step
            self._start += 1
        # Rotate WITHIN each model tier, never across them: the primary model on
        # either key must outrank the fallback model, so a healthy key is never
        # leapfrogged by the weaker model just because it was that call's turn
        # to trail. (Rotating the combined list put a fallback model ahead of
        # key1 on every odd call once a distinct fallback tier existed.)
        chain: list[tuple[Any, str]] = primary[shift:] + primary[:shift]
        chain += fallback[shift:] + fallback[:shift]
        if self._key_state is not None:
            # Circuit breaker: a key in cooldown (just hit its quota) moves to
            # the BACK of the chain, so the healthy key leads every attempt
            # until the cooldown expires — no wasted 429 calls per round-robin.
            healthy = [c for c in chain if self._key_state.healthy(c[1])]
            cooling = [c for c in chain if not self._key_state.healthy(c[1])]
            if cooling:
                chain = healthy + cooling
        # Secondary provider trails every Gemini attempt. A parked one is
        # skipped (same circuit breaker), so an exhausted free tier is not
        # hammered on every call.
        chain.extend(
            (c, getattr(c, "key_label", "secondary"))
            for c in self._secondary
            if self._key_state is None
            or self._key_state.healthy(getattr(c, "key_label", "secondary"))
        )
        return chain

    async def complete(self, prompt: str) -> str:
        if not self._clients and not self._fallback and not self._secondary:
            return ""
        start = time.monotonic()
        last_label: str = "?"
        last_model: str = "?"
        dead_model: str | None = None
        for client, label in self._chain():
            if dead_model is not None and getattr(client, "_model", None) == dead_model:
                continue  # the same model on another key just repeats the wait
            result = await client.complete(prompt)
            if result:
                if self._key_state is not None:
                    self._key_state.on_success(label)
                if self._usage is not None:
                    self._usage.record(
                        key=label,
                        model=getattr(client, "_model", "?"),
                        role=self._role,
                        ok=True,
                        latency_ms=int((time.monotonic() - start) * 1000),
                    )
                return result
            last_label, last_model = label, getattr(client, "_model", "?")
            kind = getattr(client, "error_kind", None) or "other"
            if self._key_state is not None and kind == "quota":
                # Park this key behind the healthy one until its cooldown passes.
                self._key_state.on_quota(label)
            if (getattr(client, "timed_out", False)
                    or getattr(client, "model_unavailable", False)):
                # A stall or a 503 belongs to the MODEL, not the key: in the
                # December outage both keys hung on (or were refused by) the
                # same model. Remember it so the next attempt moves to the
                # fallback model instead of paying the ceiling a second time
                # for the same nothing.
                dead_model = getattr(client, "_model", None)
            if kind == "other":
                break  # semantic failure — other keys/models fail identically
        if self._usage is not None:
            self._usage.record(
                key=last_label, model=last_model, role=self._role, ok=False,
                latency_ms=int((time.monotonic() - start) * 1000),
            )
        return ""
