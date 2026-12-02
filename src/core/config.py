"""Central configuration: environment variables + ``config/criteria.json``.

Every component reads settings from here. Secrets are read from the
environment (GitHub Actions secrets in production); when a secret is missing
the related component degrades gracefully (offline / dry-run mode).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv optional for CI (secrets come from Actions)
    load_dotenv = None

REPO_ROOT = Path(__file__).resolve().parents[2]

# Lead-criteria defaults (spec section 7.1)
DEFAULT_VERTICALS = ["plumber", "hvac", "cleaning", "mechanic", "dental"]
DEFAULT_METROS = [
    "Houston", "Tampa", "Phoenix", "Indianapolis", "Atlanta", "Charlotte",
    "Orlando", "Denver", "San Antonio", "Las Vegas", "Nashville", "Memphis",
]
DEFAULT_CRITERIA = {
    "verticals": DEFAULT_VERTICALS,
    "metros": DEFAULT_METROS,
    "rating_min": 4.0,
    "reviews_min": 5,
    "reviews_max": 2000,
    "raw_pool_cap": 250,
    "target_leads": 250,
    "per_vertical_cap_pct": 40,
    "hot_threshold": 90,
    "warm_threshold": 70,
    "emails_per_run_max": 50,
    "ig_dms_per_24h_max": 15,
    "query_shape": "small {vertical} business {city} no website phone email",
}


@dataclass
class Settings:
    repo_root: Path = REPO_ROOT
    # --- secrets (empty when absent -> components run offline) ---
    telegram_bot_token: str = ""
    gemini_api_key: str = ""
    # Second Gemini key: splits LLM load (round-robin across keys) and roughly
    # doubles the free-tier daily quota. Optional; everything works with one.
    gemini_api_key_2: str = ""
    # Fallback model tier, tried after the role's primary model across both
    # keys. It MUST differ from the role models or the chain collapses to a
    # single model: on 2026-12-02 the always-current alias answered 503
    # UNAVAILABLE under load, every attempt hit the same saturated model, and
    # with no secondary provider configured each call returned "". Pin a
    # concrete model here (gemini-2.5-* now 404s for new keys) so one overloaded
    # model can never silence the bot; override via GEMINI_MODEL. The lite alias
    # is the reliable tier: on 2026-12-02 it answered in <1s while the alias 503'd
    # or stalled and gemini-3.5-flash timed out past 45s.
    gemini_model: str = "gemini-flash-lite-latest"
    # Per-job model tiers: BOTH default to gemini-flash-latest — the always-
    # current alias has the generous free-tier quota (the gemini-3.5-flash
    # daily cap is 20 req/day/project and was exhausted 2026-08-07), so it
    # leads. It is availability-fragile (503 under load), which is why the
    # gemini_model tier below sits behind it as a real second model.
    # Override per role via GEMINI_MODEL_FAST / GEMINI_MODEL_PRO
    # when a key has higher-tier access.
    gemini_model_fast: str = "gemini-flash-latest"  # quick judgment: Atlas/Scout/Enrichment/Followups/Inbound
    gemini_model_pro: str = "gemini-flash-latest"   # heavier writing: outreach drafts + Lead Agent brain
    # Secondary LLM provider: an OpenAI-compatible chat endpoint (NVIDIA NIM by
    # default). Tried LAST in the pool, only when no Gemini key can serve the
    # call. Optional — empty keeps the chain Gemini-only.
    nvidia_api_key: str = ""
    nvidia_model: str = "deepseek-ai/deepseek-v4.1-flash"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    composio_api_key: str = ""
    # ZeroBounce email verification API key. When set, every email found during
    # enrichment is verified before being marked VERIFIED. Catches bounces,
    # catch-all domains, spam traps, and role-based addresses (info@, sales@).
    # Free tier: 100 verifications/month. Optional — degrades to format-check only.
    zerobounce_api_key: str = ""
    # Tavily key for direct web extract fallback (the Composio fetch tool was
    # removed from the v3 catalog 2026-08; Tavily extract fetches lead websites
    # for email discovery). Optional — enrichment degrades gracefully without it.
    tavily_api_key: str = ""
    # Serper.dev API key: the Google Maps places endpoint, called DIRECTLY over
    # HTTP rather than through Composio. 2,500 free queries on signup, ~20
    # results each, so this is the cheapest provider that still returns the
    # rating/review fields the target gate needs. Optional -- when absent the
    # Maps failover chain is exactly the Composio one.
    serper_api_key: str = ""
    # Hunter.io API key for email finding (Domain Search) and verification.
    # Free tier: 25 searches + 50 verifications/month. When set, Hunter is
    # used as the primary email finder (replaces Tavily web scraping for
    # email discovery) and as the primary verifier (replaces SMTP probe).
    hunter_api_key: str = ""
    gh_pat: str = ""
    google_sheet_id: str = ""
    admin_telegram_ids: list[int] = field(default_factory=list)
    # Users the bot is SHARED with. They get read-only access (status, drafts,
    # sheet, questions) but cannot trigger runs, approve/reject, stop, or spend
    # discovery credits. Empty + empty admins means the old "open bot" mode.
    guest_telegram_ids: list[int] = field(default_factory=list)
    telegram_alert_chat_id: str = ""
    # --- knobs ---
    poll_max_wait_sec: float = 300.0
    # When true, each poll run re-dispatches bot-poll.yml when it exits, so
    # the bot keeps polling even when GitHub heavily throttles the * /5 cron
    # (observed real-world gaps of 30-150 min between scheduled runs).
    poll_keepalive: bool = False
    pipeline_max_wait_sec: float = 3600.0
    github_ceiling_per_hour: int = 4000
    dry_run: bool = False
    # --- criteria ---
    criteria: dict = field(default_factory=lambda: dict(DEFAULT_CRITERIA))

    @classmethod
    def load(cls, env: dict | None = None) -> Settings:
        # Local dev: load .env (gitignored) when no explicit env mapping is given.
        if env is None and load_dotenv is not None:
            load_dotenv(REPO_ROOT / ".env", override=False)
        env = os.environ if env is None else env
        settings = cls(
            telegram_bot_token=env.get("TELEGRAM_BOT_TOKEN", ""),
            gemini_api_key=env.get("GEMINI_API_KEY", ""),
            gemini_api_key_2=env.get("GEMINI_API_KEY_2", ""),
            # `or` guard: Actions sets these to "" when the repo variable is
            # unset, which env.get(default) would not catch.
            gemini_model=(env.get("GEMINI_MODEL") or "gemini-flash-lite-latest"),
            gemini_model_fast=(env.get("GEMINI_MODEL_FAST") or "gemini-flash-latest"),
            gemini_model_pro=(env.get("GEMINI_MODEL_PRO") or "gemini-flash-latest"),
            nvidia_api_key=env.get("NVIDIA_API_KEY", ""),
            nvidia_model=(env.get("NVIDIA_MODEL") or "deepseek-ai/deepseek-v4.1-flash"),
            nvidia_base_url=(env.get("NVIDIA_BASE_URL")
                             or "https://integrate.api.nvidia.com/v1"),
            composio_api_key=env.get("COMPOSIO_API_KEY", ""),
            zerobounce_api_key=env.get("ZEROBOUNCE_API_KEY", ""),
            tavily_api_key=env.get("TAVILY_API_KEY", ""),
            hunter_api_key=env.get("HUNTER_API_KEY", ""),
            serper_api_key=env.get("SERPER_API_KEY", ""),
            gh_pat=env.get("GH_PAT", ""),
            google_sheet_id=env.get("GOOGLE_SHEET_ID", ""),
            telegram_alert_chat_id=env.get("TELEGRAM_ALERT_CHAT_ID", ""),
            poll_max_wait_sec=float(env.get("POLL_MAX_WAIT_SEC", "300")),
            poll_keepalive=env.get("POLL_KEEPALIVE", "") in ("1", "true", "True"),
            pipeline_max_wait_sec=float(env.get("PIPELINE_MAX_WAIT_SEC", "3600")),
            github_ceiling_per_hour=int(env.get("GITHUB_CEILING_PER_HOUR", "4000")),
            dry_run=env.get("DRY_RUN", "") in ("1", "true", "True"),
        )
        raw_admin = env.get("ADMIN_TELEGRAM_IDS", "")
        settings.admin_telegram_ids = cls._parse_ids(raw_admin)
        settings.guest_telegram_ids = cls._parse_ids(env.get("GUEST_TELEGRAM_IDS", ""))
        settings.criteria = cls._load_criteria(settings.repo_root / "config" / "criteria.json")
        return settings

    @staticmethod
    def _parse_ids(raw: str) -> list[int]:
        """Comma-separated id list; junk entries are dropped, not fatal."""
        ids: list[int] = []
        for chunk in (raw or "").split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            try:
                ids.append(int(chunk))
            except ValueError:
                continue
        return ids

    @staticmethod
    def _load_criteria(path: Path) -> dict:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            data = {}
        merged = dict(DEFAULT_CRITERIA)
        merged.update(data or {})
        return merged

    # --- criteria accessors ---
    @property
    def verticals(self) -> list[str]:
        return list(self.criteria.get("verticals", DEFAULT_VERTICALS))

    @property
    def metros(self) -> list[str]:
        return list(self.criteria.get("metros", DEFAULT_METROS))

    def crit(self, key: str, default=None):
        return self.criteria.get(key, default)

    @property
    def state_dir(self) -> Path:
        return self.repo_root / "state"
