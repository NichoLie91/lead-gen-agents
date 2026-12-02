# lead-gen-agents

A 6-agent AI lead-generation system that finds, scores, enriches, and contacts
small service businesses (plumbers, HVAC, cleaning, mechanics, dental) in 12 US
metros, tracks every lead in a live Google Sheet, and is remotely controlled
from a Telegram bot. Everything runs in **GitHub's cloud (GitHub Actions)** —
no servers to manage.

> **Public repo, PII-safe.** This repository is public by design (unlimited
> Actions minutes for 5-minute bot polling). Lead contact data lives **only** in
> the private Google Sheet. Anything committed to `state/` is non-PII metadata
> plus one-way hashes. Never commit secrets or lead data.

## The team

One **Lead Agent** (Gemini brain) owns every Telegram reply and delegates work
to the six-agent team — every agent carries its own Gemini brain (with
deterministic fallback when the key is absent):

| Agent | Role | Gemini brain |
|---|---|---|
| **Lead Agent** | Orchestrator — owns every Telegram reply, assigns tasks to the six agents | intent + delegation + conversational answers |
| **Atlas** | Lead discovery — Google Maps candidate pool, dedupe, exclusion filters | generates run-specific query strategy |
| **Scout** | Lead scoring — deterministic 0–100 rubric, tiers (Hot ≥90 / Warm ≥70 / Nurture) | one-line rationale per scored lead |
| **Enrichment** | Contact research — finds + verifies email / Instagram | extracts contacts from snippets & site HTML |
| **Outreach** | Emails + IG DMs, WARM drafts → approval → send | drafts hyper-personalized copy |
| **Followups** | Day 3/7/14 cadence on the CRM | polishes follow-up copy |
| **Inbound** | Reads lead replies, classifies, escalates | classifies reply intent + suggested reply |

Infrastructure agents (not part of the six, but part of the system):
**Maps Agent** (owns every Maps call), **Sheets Agent** (only writer to the
Google Sheet), **CRM Agent** (long-term lead memory), **GitHub Agent**
(commits non-PII state, triggers workflows, guards rate limits), **Composio
Agent** (tool gateway + web-search enrichment).

## Remote control (Telegram)

| Command | Action |
|---|---|
| `/run` | Trigger a full pipeline run |
| `/status` | Last-run report & metrics |
| `/stop` | Halt a running pipeline (flag checked between stages) |
| `/approve`, `/reject`, `/reject all` | Outreach review decisions |
| `/send all email` | Send emails from approved + Hot leads (50/run cap) |
| `/send all instagram` | Send IG DMs (15/24h cap, Meta cold-start rules) |
| `/sheet` | Google Sheet link |
| `/usage` | Which Gemini key + model handled the last N LLM calls (load-split dashboard) |
| `/help`, `/id` | Command list; show your Telegram user ID |

## One master lead list (`AllLeads` tab)

Every run writes a single **AllLeads** spreadsheet tab: every lead from every
other tab (Pipeline, Score, Outreach, Drafts, CRM) plus the current run's
fresh leads, in one list. Columns: `lead_id, business_name, trade, city,
state, public_phone, owner_or_manager_phone, email, email_status, website,
rating, review_count, scout_score, scout_tier, sales_status, sources,
first_seen, last_seen`.

- **Two phone numbers.** `public_phone` is the business's Google Maps number.
  `owner_or_manager_phone` is a *different* number printed on their website next
to owner/manager/mobile wording — blank when the page does not name one, so a
wrong mobile never ends up on a call list.
- **No duplicates.** A lead is the same lead when the phone (last 10 digits),
the email, or name+city matches. Rows are merged field-by-field, so a repeat
run enriches the existing row instead of adding a twin. Name-only rows from
Outreach/CRM join the single matching city row; if two cities share the name
they stay separate rather than borrowing each other's phone.
- **It accumulates.** A quiet day never rewrites the list down to nothing.

## Sharing the Telegram bot

The bot is private by default: only IDs in `ADMIN_TELEGRAM_IDS` can use it. To
share it, add the other person's Telegram user ID to `GUEST_TELEGRAM_IDS`
(they can send `/id` to the bot — the bot replies with the ID even when they
are not authorised yet). Guests get read-only access: `/help`, `/id`,
`/status`, `/batch`, `/sheet`, `/drafts`, `/list drafts`, `/usage` and
plain-English questions. Triggering runs, approving drafts, `/stop` and
anything that spends discovery credits stays with the owner. With both lists
empty the bot is OPEN to anyone — leave that only for a first test.

## GitHub rate limiting

All GitHub API usage flows through `src/core/rate_limiter.py`: a conservative
4,000 req/hr ceiling (headroom under the 5,000/hr PAT limit), server-header
awareness (`x-ratelimit-*`), 900 pts/min secondary guard, `Retry-After`-first
backoff, and a persisted budget that survives across ephemeral Actions jobs.

## Requirements

- **Secrets** (GitHub Actions secrets; see `.env.example` for names):
  `TELEGRAM_BOT_TOKEN`, `GEMINI_API_KEY`, `GH_PAT` (fine-grained, Contents
  read/write + Actions + Workflows), `COMPOSIO_API_KEY`, `TAVILY_API_KEY`
  (optional: direct web-extract fallback for email enrichment),
  `GOOGLE_SHEET_ID`.
- **Composio connections**: `googlesheets` + `gmail` (ACTIVE for your
  connected Google account), `tavily` (web-search enrichment; without it,
  email extraction degrades to `NEEDS_ENRICHMENT`). **No Instagram account is
  required** — the DM stage is retired, so nothing needs a Meta Business login.
- **Discovery**: `SERPER_API_KEY` (free 2,500 queries) is the Maps provider;
  without it discovery falls back to the Composio Maps chain.
- **Gemini**: two model tiers over (up to) two keys. `GEMINI_API_KEY_2`
  (optional) round-robins every LLM call across both keys — splitting load and
  roughly doubling the free-tier daily quota. Every call runs a **failover
  chain**: key1 → key2 on the role's model, then the `GEMINI_MODEL` tier on
  both keys, so a quota-exhausted key or model falls through automatically
  instead of silencing the bot. `GEMINI_MODEL_FAST` (quick
  judgment: Atlas queries, Scout rationale, Enrichment extraction, Followups,
  Inbound) and `GEMINI_MODEL_PRO` (heavier writing: outreach drafts + the Lead
  Agent brain) both default to `gemini-flash-latest`, the always-current alias
  that carries the free-tier quota. `GEMINI_MODEL` defaults to the pinned
  `gemini-flash-lite-latest` and MUST stay a different model: on 2026-12-02 the alias
  returned 503 UNAVAILABLE under load, and because no distinct fallback was
  configured every attempt hit the same saturated model and each call came
  back empty. Override the roles via repo variables whenever a key gets
  higher-tier access.

## Local development

```bash
pip install -r requirements.txt

# Full pipeline, fully offline with mock data (no keys required):
python -m src.pipeline --mode full --dry-run

# Single Telegram poll pass (needs TELEGRAM_BOT_TOKEN):
python -m src.bot.telegram_bot

# Tests + lint:
pytest
ruff check src tests
```

## Workflows

- `.github/workflows/bot-poll.yml` — every 5 min (cron) + self-keep-alive:
  each run long-polls `getUpdates` for up to `POLL_MAX_WAIT_SEC` (300s),
  dispatches commands, persists the offset, commits state, then re-dispatches
  the next poll (`POLL_KEEPALIVE=1`) because GitHub throttles the cron to
  gaps of 30–150 min on low-activity repos.
- `.github/workflows/pipeline.yml` — daily at 15:00 UTC (22:00 WIB), running
  **discovery only** (find + enrich + score leads; NO email drafts, NO sends).
  Email outreach (`outreach-email` / `outreach-ig`) is manual-only via
  `workflow_dispatch` or Telegram `/run`.
- `.github/workflows/followups.yml` / `inbound.yml` — manual-only
  (`workflow_dispatch` / Telegram `/followups` and `/inbound`); their daily and
  2-hourly crons were removed, so nothing emails or reads the inbox on a
  schedule.
- `.github/workflows/ci.yml` — ruff + pytest + PII-commit check on push/PR.

See `lead-gen-agents-spec.md` (in the project folder) for the full
specification, scoring rubric, and rate-limiter design.
