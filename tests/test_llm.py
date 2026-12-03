"""Gemini load-splitting pool + per-role model config tests."""
from __future__ import annotations

import asyncio

from src.core.config import Settings
from src.core.llm import GeminiKeyState, GeminiPool, LLMUsage


class FakeClient:
    def __init__(self, name: str, available: bool = True):
        self.name = name
        self.available = available
        self.calls = 0

    async def complete(self, prompt: str) -> str:
        self.calls += 1
        return f"{self.name}:ok"


def test_pool_round_robins_across_keys():
    a, b = FakeClient("A"), FakeClient("B")
    pool = GeminiPool(clients=[a, b])
    assert asyncio.run(pool.complete("x")) == "A:ok"
    assert asyncio.run(pool.complete("x")) == "B:ok"
    assert asyncio.run(pool.complete("x")) == "A:ok"
    assert a.calls == 2 and b.calls == 1  # load split 2/1


def test_pool_single_key_no_round_robin():
    a = FakeClient("A")
    pool = GeminiPool(clients=[a])
    assert asyncio.run(pool.complete("x")) == "A:ok"
    assert asyncio.run(pool.complete("x")) == "A:ok"
    assert a.calls == 2


def test_pool_available_if_any_client_available():
    assert GeminiPool(clients=[FakeClient("A", available=True),
                               FakeClient("B", available=False)]).available
    assert not GeminiPool(clients=[FakeClient("A", available=False)]).available


def test_pool_empty_is_offline():
    pool = GeminiPool(clients=[])
    assert not pool.available
    assert asyncio.run(pool.complete("x")) == ""


def test_pool_role_picks_model(monkeypatch):
    captured: list[tuple[str, str]] = []

    def fake_client(api_key: str, model: str):
        captured.append((api_key, model))
        return FakeClient(api_key)

    monkeypatch.setattr("src.core.llm.GeminiClient", fake_client)
    settings = Settings(gemini_api_key="k1", gemini_api_key_2="k2")
    GeminiPool(settings, role="pro")
    GeminiPool(settings, role="fast")
    # fast == pro == the always-current alias; the distinct fallback tier
    # (gemini_model, the reliable lite model) is built per key and trails it —
    # a single saturated model must never be the only thing in the chain.
    assert captured == [
        ("k1", "gemini-flash-latest"), ("k2", "gemini-flash-latest"),
        ("k1", "gemini-flash-lite-latest"), ("k2", "gemini-flash-lite-latest"),
        ("k1", "gemini-flash-latest"), ("k2", "gemini-flash-latest"),
        ("k1", "gemini-flash-lite-latest"), ("k2", "gemini-flash-lite-latest"),
    ]
    # Per-role overrides win; the fallback tier trails each role model for each
    # key (chain: k1/pro-x, k2/pro-x, k1/lite, k2/lite, ...).
    settings = Settings(gemini_api_key="k1", gemini_api_key_2="k2",
                        gemini_model_fast="fast-x", gemini_model_pro="pro-x")
    captured.clear()
    GeminiPool(settings, role="pro")
    GeminiPool(settings, role="fast")
    assert captured == [
        ("k1", "pro-x"), ("k2", "pro-x"),
        ("k1", "gemini-flash-lite-latest"), ("k2", "gemini-flash-lite-latest"),
        ("k1", "fast-x"), ("k2", "fast-x"),
        ("k1", "gemini-flash-lite-latest"), ("k2", "gemini-flash-lite-latest"),
    ]


def test_a_fallback_pointed_at_the_primary_model_keeps_a_second_tier(monkeypatch):
    """The GEMINI_MODEL repo variable once held the pro model, so the pool built
    a ONE-model chain and Telegram answered "Gemini is busy" for two days while
    the lite alias was healthy. A config collision must not delete failover."""
    captured: list[tuple[str, str]] = []

    def fake_client(api_key: str, model: str):
        captured.append((api_key, model))
        return FakeClient(api_key)

    monkeypatch.setattr("src.core.llm.GeminiClient", fake_client)
    settings = Settings(gemini_api_key="k1", gemini_model="same-model",
                        gemini_model_pro="same-model")
    pool = GeminiPool(settings, role="pro")
    assert captured == [
        ("k1", "same-model"),
        ("k1", "gemini-flash-lite-latest"),
    ]
    assert len(pool._chain()) == 2


def test_pool_uses_only_configured_keys(monkeypatch):
    captured: list[str] = []

    def fake_client(api_key: str, model: str):
        captured.append(api_key)
        return FakeClient(api_key)

    monkeypatch.setattr("src.core.llm.GeminiClient", fake_client)
    GeminiPool(Settings(gemini_api_key="only-one"), role="fast")
    # One client per model tier, both on the one configured key.
    assert set(captured) == {"only-one"}
    assert len(captured) == 2


def test_usage_records_and_rings(tmp_path):
    usage = LLMUsage(tmp_path / "state")
    for i in range(5):
        usage.record(key="key1", model="gemini-3.5-flash", role="fast",
                     ok=i % 2 == 0, latency_ms=100 + i)
    recent = usage.recent(3)
    assert len(recent) == 3
    assert recent[-1]["ms"] == 104  # newest kept
    assert usage.totals(5) == {"by_key": {"key1": 5}, "ok": 3, "failed": 2}
    # persisted: a fresh instance reads the same file
    again = LLMUsage(tmp_path / "state")
    assert len(again.recent(100)) == 5


def test_usage_caps_at_max(tmp_path):
    usage = LLMUsage(tmp_path / "state")
    for i in range(LLMUsage.MAX + 25):
        usage.record(key="key2", model="m", role="pro", ok=True, latency_ms=1)
    assert len(usage.recent(1000)) == LLMUsage.MAX
    assert usage.totals(1000)["by_key"]["key2"] == LLMUsage.MAX


def test_usage_missing_file_is_empty(tmp_path):
    assert LLMUsage(tmp_path / "nope").recent(5) == []


def test_pool_records_usage(tmp_path):
    a, b = FakeClient("A"), FakeClient("B")
    a._model, b._model = "gemini-3.5-flash", "gemini-3.5-flash"
    usage = LLMUsage(tmp_path / "state")
    pool = GeminiPool(clients=[a, b], role="pro", usage=usage)
    asyncio.run(pool.complete("x"))
    asyncio.run(pool.complete("y"))
    calls = usage.recent(5)
    assert [c["key"] for c in calls] == ["key1", "key2"]
    assert all(c["role"] == "pro" for c in calls)
    assert all(c["ok"] for c in calls)


class FailClient(FakeClient):
    """FakeClient that fails the first N calls with a given error_kind, then
    succeeds — lets tests drive the fallback chain deterministically."""

    def __init__(self, name: str, error_kind: str = "quota", fail_times: int = 99):
        super().__init__(name)
        self._error_kind = error_kind
        self._fail_times = fail_times

    async def complete(self, prompt: str) -> str:
        self.calls += 1
        if self.calls <= self._fail_times:
            self.error_kind = self._error_kind
            self.last_error = "simulated failure"
            return ""
        return f"{self.name}:ok"


def test_pool_falls_back_to_second_key_on_quota():
    """key1 429s (quota) -> the chain tries key2 and succeeds."""
    a = FailClient("A", error_kind="quota")
    b = FailClient("B", fail_times=0)
    pool = GeminiPool(clients=[a, b])
    assert asyncio.run(pool.complete("x")) == "B:ok"
    assert a.calls == 1 and b.calls == 1


def test_pool_stops_chain_on_semantic_error():
    """A non-retryable (other) failure stops the chain — no wasted calls."""
    a = FailClient("A", error_kind="other")
    b = FailClient("B")
    pool = GeminiPool(clients=[a, b])
    assert asyncio.run(pool.complete("x")) == ""
    assert a.calls == 1 and b.calls == 0


def test_pool_model_fallback_chain():
    """Both keys quota-dead on the primary model -> the fallback MODEL wins."""
    a = FailClient("A", error_kind="quota")
    b = FailClient("B", error_kind="quota")
    c = FailClient("C", fail_times=0)
    pool = GeminiPool(clients=[a, b], fallback_clients=[c])
    assert asyncio.run(pool.complete("x")) == "C:ok"
    assert a.calls == 1 and b.calls == 1 and c.calls == 1


class StalledClient(FakeClient):
    """FakeClient whose call burns the whole per-attempt ceiling (SDK stall)."""

    def __init__(self, name: str, model: str = "gemini-flash-latest"):
        super().__init__(name)
        self._model = model
        self.timed_out = False

    async def complete(self, prompt: str) -> str:
        self.calls += 1
        self.timed_out = True
        self.error_kind = "transient"
        self.last_error = "timeout after 20s"
        return ""


def test_a_stall_does_not_re_burn_the_ceiling_on_the_second_key():
    """A stall is the MODEL hanging, not the key: in the December outage both
    keys hung on the same model, so paying the ceiling twice (90s) bought
    nothing. The fallback model must get its turn after ONE ceiling."""
    a, b = StalledClient("A"), StalledClient("B")
    c = FakeClient("C")
    c._model = "gemini-flash-lite-latest"
    pool = GeminiPool(clients=[a, b], fallback_clients=[c])
    assert asyncio.run(pool.complete("x")) == "C:ok"
    assert a.calls == 1
    assert b.calls == 0, "the sibling key just repeats the same wait for the same model"
    assert c.calls == 1


class OverloadedClient(FakeClient):
    """FakeClient refused with 503 UNAVAILABLE — Google's MODEL overload."""

    def __init__(self, name: str, model: str = "gemini-flash-latest"):
        super().__init__(name)
        self._model = model
        self.timed_out = False
        self.model_unavailable = False

    async def complete(self, prompt: str) -> str:
        self.calls += 1
        self.error_kind = "transient"
        self.model_unavailable = True
        self.last_error = "503 UNAVAILABLE high demand"
        return ""


def test_a_503_does_not_spend_the_second_key_on_the_same_model():
    """A 503 is the MODEL being overloaded, not a bad key (quota comes back as
    429, which still moves to the next key). In production key1 returned 503 in
    8s and the pool then paid a full 20s ceiling on key2 for the same model."""
    a, b = OverloadedClient("A"), OverloadedClient("B")
    c = FakeClient("C")
    c._model = "gemini-flash-lite-latest"
    pool = GeminiPool(clients=[a, b], fallback_clients=[c])
    assert asyncio.run(pool.complete("x")) == "C:ok"
    assert a.calls == 1
    assert b.calls == 0, "the sibling key hits the same overloaded model"
    assert c.calls == 1


def test_a_fast_error_still_tries_the_second_key():
    """A KEY-level transient (transport error, 500) still gets one retry on the
    other key: only a model-level failure skips the sibling."""
    a = FailClient("A", error_kind="transient", fail_times=1)
    b = FailClient("B", fail_times=0)
    a._model = b._model = "gemini-flash-latest"
    pool = GeminiPool(clients=[a, b])
    assert asyncio.run(pool.complete("x")) == "B:ok"
    assert a.calls == 1 and b.calls == 1


def test_pool_records_fallback_outcome(tmp_path):
    """The /usage dashboard records the SUCCESSFUL fallback key/model."""
    a = FailClient("A", error_kind="quota")
    b = FailClient("B", fail_times=0)
    a._model = b._model = "gemini-flash-latest"
    usage = LLMUsage(tmp_path / "state")
    pool = GeminiPool(clients=[a, b], role="pro", usage=usage)
    assert asyncio.run(pool.complete("x")) == "B:ok"
    calls = usage.recent(1)
    assert calls[0]["key"] == "key2"
    assert calls[0]["model"] == "gemini-flash-latest"
    assert calls[0]["role"] == "pro"
    assert calls[0]["ok"] is True


# ---------- persisted key circuit breaker (quota-aware key switching) ----------


def test_key_state_quota_sets_cooldown_and_persists(tmp_path):
    ks = GeminiKeyState(tmp_path / "state")
    assert ks.healthy("key1")
    ks.on_quota("key1")
    assert not ks.healthy("key1")
    health = ks.health()["key1"]
    assert health["state"] == "cooling-down"
    assert health["failures"] == 1
    assert health["cooldown_until"] > 0
    # survives a fresh process-equivalent instance
    assert not GeminiKeyState(tmp_path / "state").healthy("key1")


def test_key_state_success_clears_cooldown(tmp_path):
    ks = GeminiKeyState(tmp_path / "state")
    ks.on_quota("key1")
    ks.on_success("key1")
    assert ks.healthy("key1")
    assert ks.health()["key1"]["failures"] == 0
    assert GeminiKeyState(tmp_path / "state").healthy("key1")


def test_key_state_unknown_key_is_healthy(tmp_path):
    ks = GeminiKeyState(tmp_path / "state")
    assert ks.healthy("key9")  # never failed -> never parked
    assert ks.health() == {}


def test_pool_leads_with_healthy_key_after_quota(tmp_path):
    """key1 429s once -> key2 succeeds -> the NEXT call leads with key2 and
    key1 is parked (not re-tried per round-robin) until its cooldown passes."""
    a = FailClient("A", error_kind="quota", fail_times=1)
    b = FailClient("B", fail_times=0)
    ks = GeminiKeyState(tmp_path / "state")
    pool = GeminiPool(clients=[a, b], key_state=ks)
    assert asyncio.run(pool.complete("x")) == "B:ok"  # quota -> fallback
    assert ks.health()["key1"]["state"] == "cooling-down"
    assert asyncio.run(pool.complete("y")) == "B:ok"
    assert asyncio.run(pool.complete("z")) == "B:ok"
    assert a.calls == 1  # key1 never re-tried while cooling down
    assert b.calls == 3


def test_pool_parks_exhausted_key_until_cooldown(tmp_path):
    """A key that stays exhausted is parked for the whole cooldown — no wasted
    429 attempts on every round-robin cycle."""
    a = FailClient("A", error_kind="quota", fail_times=99)
    b = FailClient("B", fail_times=0)
    pool = GeminiPool(clients=[a, b],
                      key_state=GeminiKeyState(tmp_path / "state"))
    for _ in range(4):
        assert asyncio.run(pool.complete("x")) == "B:ok"
    assert a.calls == 1  # only the very first attempt; parked afterwards
    assert b.calls == 4


def test_pool_retries_cooled_key_after_cooldown_expires(tmp_path):
    """When the cooldown passes, round-robin resumes and the key is tried again
    (a quota hit is not a permanent ban)."""
    a = FailClient("A", error_kind="quota", fail_times=1)
    b = FailClient("B", fail_times=0)
    ks = GeminiKeyState(tmp_path / "state", cooldown_sec=-1)  # expires instantly
    pool = GeminiPool(clients=[a, b], key_state=ks)
    asyncio.run(pool.complete("x"))  # A quota'd once, B ok
    asyncio.run(pool.complete("y"))  # round-robin -> B leads, ok
    asyncio.run(pool.complete("z"))  # round-robin -> A leads again, succeeds
    assert a.calls == 2
    assert asyncio.run(pool.complete("w")) in ("A:ok", "B:ok")


def test_key_switch_persists_across_pool_instances(tmp_path):
    """The switch survives ephemeral jobs: a brand-new pool (fresh process
    equivalent) reads the parked key from state and never tries it first."""
    a = FailClient("A", error_kind="quota", fail_times=99)
    b = FailClient("B", fail_times=0)
    pool1 = GeminiPool(clients=[a, b],
                       key_state=GeminiKeyState(tmp_path / "state"))
    assert asyncio.run(pool1.complete("x")) == "B:ok"  # A parked
    # Fresh pool in a new "job": same state dir -> key1 still parked.
    c = FailClient("A2", error_kind="quota", fail_times=99)
    d = FailClient("B2", fail_times=0)
    pool2 = GeminiPool(clients=[c, d],
                       key_state=GeminiKeyState(tmp_path / "state"))
    assert asyncio.run(pool2.complete("y")) == "B2:ok"
    assert c.calls == 0  # parked key never tried first


def test_settings_load_key2_and_role_models():
    s = Settings.load({"GEMINI_API_KEY_2": "k2",
                       "GEMINI_MODEL_FAST": "fast-model",
                       "GEMINI_MODEL_PRO": "pro-model"})
    assert s.gemini_api_key_2 == "k2"
    assert s.gemini_model_fast == "fast-model"
    assert s.gemini_model_pro == "pro-model"
    # defaults when env vars are empty/absent (Actions sets them to "")
    s = Settings.load({"GEMINI_MODEL_FAST": "", "GEMINI_MODEL_PRO": ""})
    assert s.gemini_model_fast == "gemini-flash-latest"
    assert s.gemini_model_pro == "gemini-flash-latest"


# ---------- the SDK's default API surface must be pinned ----------

def test_the_gemini_client_pins_the_api_surface_the_model_aliases_live_on(monkeypatch):
    """google-genai >=3 defaults to v1, where no "-latest" alias exists. Every
    call then 404s in ~80ms, the whole chain (both keys, both tiers) dies, and
    Telegram answers "Gemini is busy" while the models are healthy. That is
    what CI hit on 2026-12-03: it installed 3.7.0 while local dev still had the
    2.16.0 (v1beta) default."""
    import pytest

    from src.core import llm

    genai = pytest.importorskip("google.genai")
    captured: dict = {}

    class FakeGenaiClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(genai, "Client", FakeGenaiClient)
    assert llm.GeminiClient("k1", "gemini-flash-latest").available
    assert captured["http_options"]["api_version"] == "v1beta"


# ---------- a stalled call must not hang the caller ----------

def test_a_stalled_gemini_call_times_out_instead_of_hanging(monkeypatch):
    """The SDK has no timeout: a stalled connection hung the Telegram reply
    until the job died, which looks exactly like a dead bot."""
    import types

    from src.core import llm

    monkeypatch.setattr(llm, "LLM_TIMEOUT_SEC", 0.02)

    class _Models:
        async def generate_content(self, model, contents):
            await asyncio.sleep(5)
            return types.SimpleNamespace(text="late")

    client = llm.GeminiClient.__new__(llm.GeminiClient)
    client._client = types.SimpleNamespace(aio=types.SimpleNamespace(models=_Models()))
    client._model = "m"
    client.last_error = None
    client.error_kind = None

    assert asyncio.run(client.complete("prompt")) == ""
    assert client.error_kind == "transient", "a timeout must let the pool fail over"
    assert "timeout" in (client.last_error or "")


# ---------- secondary provider: OpenAI-compatible fallback (NVIDIA NIM) ----------


def test_pool_appends_secondary_provider_but_never_rotates_it(monkeypatch):
    """The OpenAI-compatible key is built from settings and sits LAST: with
    Gemini answering, it is never called (it has its own cap to preserve)."""
    captured: list[tuple[str, str]] = []

    def fake_gemini(api_key: str, model: str):
        captured.append((api_key, model))
        return FakeClient(api_key)

    from src.core import llm

    secondary = FakeClient("NV")
    secondary.key_label = "nvidia"
    monkeypatch.setattr("src.core.llm.GeminiClient", fake_gemini)
    monkeypatch.setattr(llm, "OpenAICompatClient", lambda *a, **kw: secondary)
    settings = Settings(gemini_api_key="k1", gemini_api_key_2="k2",
                        nvidia_api_key="nv")
    pool = GeminiPool(settings, role="fast")
    assert captured == [("k1", "gemini-flash-latest"),
                        ("k2", "gemini-flash-latest"),
                        ("k1", "gemini-flash-lite-latest"),
                        ("k2", "gemini-flash-lite-latest")]
    assert [c.key_label for c in pool._secondary] == ["nvidia"]
    for _ in range(4):
        assert asyncio.run(pool.complete("x")).endswith(":ok")
    assert [c.calls for c in pool._clients] == [2, 2]  # load split unchanged
    assert secondary.calls == 0  # secondary never leads, never rotated in


def test_pool_falls_back_to_secondary_provider(tmp_path, monkeypatch):
    """Both Gemini keys 429 -> the secondary provider serves the call, and the
    /usage dashboard attributes it to `nvidia`, not a Gemini key slot."""
    from src.core import llm

    monkeypatch.setattr("src.core.llm.GeminiClient",
                        lambda key, model: FailClient(key, error_kind="quota"))

    def fake_secondary(key: str, model: str, base_url: str = ""):
        client = FakeClient("NV")
        client.key_label = "nvidia"
        client._model = model
        return client

    monkeypatch.setattr(llm, "OpenAICompatClient", fake_secondary)
    usage = LLMUsage(tmp_path / "state")
    pool = GeminiPool(Settings(gemini_api_key="k1", nvidia_api_key="nv"),
                      role="pro", usage=usage,
                      key_state=GeminiKeyState(tmp_path / "state"))
    assert asyncio.run(pool.complete("x")) == "NV:ok"
    rec = usage.recent(1)[0]
    assert rec["key"] == "nvidia"
    assert rec["model"] == "deepseek-ai/deepseek-v4.1-flash"
    assert rec["ok"] is True


def test_secondary_provider_quota_parks_it(tmp_path, monkeypatch):
    """A 429 from the secondary provider parks it in the same persisted state
    file, so later calls never hammer its free tier."""
    from src.core import llm

    monkeypatch.setattr("src.core.llm.GeminiClient",
                        lambda key, model: FailClient(key, error_kind="quota"))
    nv = FailClient("NV", error_kind="quota")
    nv.key_label = "nvidia"
    monkeypatch.setattr(llm, "OpenAICompatClient",
                        lambda key, model, base_url="": nv)
    state_dir = tmp_path / "state"
    pool = GeminiPool(Settings(gemini_api_key="k1", nvidia_api_key="nv"),
                      key_state=GeminiKeyState(state_dir))
    assert asyncio.run(pool.complete("x")) == ""
    assert nv.calls == 1
    assert GeminiKeyState(state_dir).health()["nvidia"]["state"] == "cooling-down"
    assert asyncio.run(pool.complete("y")) == ""  # parked: not retried
    assert nv.calls == 1


def test_classify_openai_error_maps_failures():
    import httpx

    from src.core.llm import classify_openai_error

    def err(status: int) -> httpx.HTTPStatusError:
        req = httpx.Request("POST", "https://example.test/v1/chat/completions")
        return httpx.HTTPStatusError("boom", request=req,
                                     response=httpx.Response(status, request=req))

    assert classify_openai_error(err(429)) == "quota"
    assert classify_openai_error(err(404)) == "model"
    assert classify_openai_error(err(401)) == "auth"
    assert classify_openai_error(err(503)) == "transient"
    assert classify_openai_error(err(400)) == "other"
    assert classify_openai_error(RuntimeError("connection reset")) == "transient"


def test_openai_compat_client_parses_reply_and_reports_failures(monkeypatch):
    """Real parsing/error path with httpx stubbed — no network, no openai SDK."""
    import httpx

    from src.core.llm import OpenAICompatClient

    req = httpx.Request("POST", "https://example.test/v1/chat/completions")
    seen: list[dict] = []

    def make_client(status: int, payload: dict):
        class _Client:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, headers=None, json=None):
                seen.append({"url": url, "auth": (headers or {}).get("Authorization"),
                             "body": json})
                return httpx.Response(status, json=payload, request=req)

        return _Client

    monkeypatch.setattr(httpx, "AsyncClient",
                        make_client(200, {"choices": [{"message": {"content": " hi "}}]}))
    client = OpenAICompatClient("nv-key", "deepseek-ai/deepseek-v4.1-flash")
    assert client.available
    assert asyncio.run(client.complete("prompt")) == "hi"
    assert seen[0]["url"].endswith("/chat/completions")
    assert seen[0]["auth"] == "Bearer nv-key"
    assert seen[0]["body"]["model"] == "deepseek-ai/deepseek-v4.1-flash"

    monkeypatch.setattr(httpx, "AsyncClient",
                        make_client(429, {"error": "rate limited"}))
    failed = OpenAICompatClient("nv-key", "m")
    assert asyncio.run(failed.complete("prompt")) == ""
    assert failed.error_kind == "quota"
    assert not OpenAICompatClient("", "m").available


def test_settings_load_nvidia_key_and_default_model():
    s = Settings.load({"NVIDIA_API_KEY": "nv"})
    assert s.nvidia_api_key == "nv"
    assert s.nvidia_model == "deepseek-ai/deepseek-v4.1-flash"
    # empty/absent -> Gemini-only chain, no default provider smuggled in
    assert Settings.load({"NVIDIA_MODEL": ""}).nvidia_api_key == ""
