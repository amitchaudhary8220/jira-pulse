"""STEP 3 backend - FastAPI: the dashboard + chat API, and it serves the React app.

  GET  /api/health      public: is the app up, can it reach Jira (for monitors and the watchdog)
  GET  /api/session     public: login mode + who is signed in
  POST /api/login       password mode: {email, password} -> signed cookie        POST /api/logout
  GET  /api/people      roster for the "I am" picker (locked to the signed-in user when there is login)
  GET  /api/dashboard   all dashboard numbers                POST /api/chat   {message, session_id, history}
  GET  /api/chats       your saved chats (SQLite)            GET/DELETE /api/chats/{id}
  ... plus drill-downs, sprints, bugs per project, the naming guide and checkers.

Production guard rails live in security.py: login (shared password or a company SSO proxy), rate limits,
security headers, request logs, and a startup check that refuses unsafe production settings.

JS comparison: an Express app with middleware (auth, headers, logging) in front of the routes. Sessions and
caches live in memory, so run ONE server process (no --workers); swap for Redis if you ever need more.
"""

import html
import json
import logging
import re
import os
from contextlib import asynccontextmanager
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from datetime import date, datetime, timedelta

from pydantic import BaseModel, Field

from . import naming
from .agent import Chat, build_agent, seed_history
from .config import PROJECT_ROOT, Settings
from .history import ChatStore
from .jira_client import JiraError
from .metrics import PMService
from .roster import Person
from .security import (COOKIE, PUBLIC_API, AuthConfig, RateLimiter, TokenBudget, email_from_request, make_cookie, password_ok,
                       security_headers)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("jira_pm")

settings = Settings.from_env()
auth = AuthConfig.from_env()
_problems = auth.problems()
if auth.production and _problems:
    raise SystemExit("Refusing to start in production:\n  - " + "\n  - ".join(_problems))
for _p in _problems:
    log.warning("not production-safe: %s", _p)
if auth.mode == "demo" and not settings.demo:
    # no-login mode in front of a REAL Jira would publish company data: refuse, also in development
    raise SystemExit("AUTH_MODE=demo needs JIRA_MODE=demo (the made-up Acme Labs company). Refusing to start.")

service = PMService.from_settings(settings)
agent = build_agent(settings)
limiter = RateLimiter()
tokens = TokenBudget()                  # demo mode: LLM tokens per browser per day
DEMO_COOKIE = "jp_demo"                 # demo mode: an anonymous per-browser id (all tabs share it)
# Chat history (SQLite file). In Docker it lives on the ./data volume, so it survives restarts and redeploys.
store = ChatStore(os.getenv("HISTORY_DB", str(PROJECT_ROOT / "data" / ("demo/chats.sqlite3" if settings.demo else "chats.sqlite3"))),
                  retention_days=int(os.getenv("HISTORY_RETENTION_DAYS", "90")))
sessions: dict[str, Chat] = {}          # insertion-ordered: oldest first
MAX_SESSIONS = 300
STARTED = time.time()
VERSION = "1.0.0"

@asynccontextmanager
async def lifespan(_app):
    """Runs once when the server starts: log the mode and start the background warm-up."""
    log.info("Jira Pulse %s starting: env=%s auth=%s", VERSION, auth.env, auth.mode)
    if os.getenv("WARM_DASHBOARD", "1") == "1":
        threading.Thread(target=_keep_dashboard_warm, daemon=True, name="dashboard-warmer").start()
    if CHANGE_POLL_S > 0:
        threading.Thread(target=_watch_changes, daemon=True, name="change-watcher").start()
    yield


app = FastAPI(title="Jira Pulse", lifespan=lifespan, docs_url=None if auth.production else "/docs", redoc_url=None, openapi_url=None if auth.production else "/openapi.json")


# ------------------------------------------------------------------ background warm-up
def _warm_sprints():
    """Rebuild the running and the last sprint every round; also pre-load ONE older sprint per round, so the
    sprint dropdown is instant for every sprint after the first hour (finished sprints are cached an hour)."""
    names = {service.resolve_sprint(which)["name"] for which in ("current", "last")}
    for name in names:
        service._cache.pop(f"sprint_report:{name}", None)
        service._cache.pop(f"sprint_rows:{name}", None)
        service.sprint_report(name)
    service._cache.pop("sprint_trend:6", None)
    service.sprint_trend()
    for sp in service.sprint_list():
        hit = service._cache.get(f"sprint_report:{sp['name']}")
        if sp["name"] not in names and (not hit or time.time() - hit[0] > 3000):
            service.sprint_report(sp["name"])
            break


# ------------------------------------------------------------------ change watcher
# Every CHANGE_POLL_SECONDS, ask Jira which tickets changed and drop the cached personal views of everyone they touch,
# so a status move or reassignment shows on "Me" within about a minute (no Jira admin needed, unlike a webhook).
CHANGE_POLL_S = int(os.getenv("CHANGE_POLL_SECONDS", "45"))


# Background work (warm-up, change watcher) runs only while it helps: in working hours, or while someone used the
# app recently. Idle nights and weekends then cost no Jira calls, CPU or memory on the small free VM.
WORK_HOURS = (9, 20)                                   # Mon-Fri, in the Jira timezone (Asia/Kolkata)
IDLE_AFTER_S = int(os.getenv("WARM_IDLE_AFTER_SECONDS", "1800"))
_last_use = [0.0]                                      # last API call by a person (not the health check)


def _in_use() -> bool:
    try:
        now = datetime.now(service.jira_tz())
    except Exception:  # noqa: BLE001 - no timezone yet: treat as working hours
        return True
    working = now.weekday() < 5 and WORK_HOURS[0] <= now.hour < WORK_HOURS[1]
    return working or time.time() - _last_use[0] < IDLE_AFTER_S


def _watch_changes():
    seen: dict[str, str] = {}              # issue key -> the `updated` value already handled
    last_ok = time.time() - 120
    while True:
        time.sleep(CHANGE_POLL_S)
        if not _in_use():
            continue
        started = time.time()
        try:
            minutes = min(60, int((started - last_ok) // 60) + 2)    # overlap a little; widen after a failed round
            forgot = 0
            for c in service.recent_changes(minutes):
                if seen.get(c["key"]) != c["updated"]:
                    seen[c["key"]] = c["updated"]
                    forgot += service.forget_people(c["people"])
            if len(seen) > 5000:                                     # keep memory flat
                seen.clear()
            last_ok = started
            if forgot:
                log.info("change watcher: cleared %s cached views", forgot)
        except Exception as e:  # noqa: BLE001 - never let the watcher die; the next round covers the gap
            log.warning("change watcher failed: %s", e)


_last_refresh: dict[str, float] = {}      # account id -> last forced refresh (protects Jira from Refresh spam)
REFRESH_MIN_S = 10


def _refresh_person(account_id: str) -> None:
    """Refresh button on a personal view: forget that person's cached views (at most once every 10 seconds)."""
    now = time.time()
    if now - _last_refresh.get(account_id, 0) >= REFRESH_MIN_S:
        _last_refresh[account_id] = now
        service.forget_people([account_id])


LIVE_PARTS = ("free_developers", "sprint_overview")   # what people change all day (status moves): re-read every minute
WARM_EVERY_S = 60
FULL_EVERY_ROUNDS = 4                                  # the heavier parts (bugs, naming, worklogs, inactivity): 4 minutes


def _keep_dashboard_warm():
    """Recompute all three periods in the background, so the period filter is instant and numbers stay current:
    availability + sprint progress are re-read from Jira every minute, everything else every 4 minutes."""
    rounds = 0
    while True:
        if not _in_use():                        # idle: no Jira calls; start with a full re-read when people return
            rounds = 0
            time.sleep(WARM_EVERY_S)
            continue
        if rounds % FULL_EVERY_ROUNDS == 0:
            service.clear_dashboard_parts()      # re-read everything from Jira...
        else:
            for k in [k for k in list(service._cache) if k.startswith(LIVE_PARTS)]:
                service._cache.pop(k, None)      # ...or just the fast-changing parts
        rounds += 1
        for days in (30, 7, 90):                 # then build each period from those parts
            try:
                service.dashboard(days, force=True)
            except Exception as e:  # noqa: BLE001 - never let the warmer die; log and retry next round
                log.warning("warm dashboard %sd failed: %s", days, e)
        if rounds % FULL_EVERY_ROUNDS == 1:      # once per full round
            try:
                _warm_sprints()
            except Exception as e:  # noqa: BLE001
                log.warning("warm sprint report failed: %s", e)
            try:
                if (n := store.purge_old()):
                    log.info("deleted %s chats older than %s days", n, store.retention_days)
            except Exception as e:  # noqa: BLE001
                log.warning("chat retention purge failed: %s", e)
        time.sleep(WARM_EVERY_S)




# ------------------------------------------------------------------ who is calling
def client_key(request: Request) -> str:
    user = getattr(request.state, "email", None)
    if auth.mode == "demo":
        return f"demo:{request.state.demo_id}"
    return user or (request.client.host if request.client else "unknown")


VISITOR_IP_HEADER = os.getenv("VISITOR_IP_HEADER", "")   # demo behind a Cloudflare Worker: the visitor's address


def client_ip(request: Request) -> str:
    if VISITOR_IP_HEADER and (given := request.headers.get(VISITOR_IP_HEADER, "").strip()):
        return given[:64]
    return request.client.host if request.client else "unknown"


def demo_info(request: Request) -> dict | None:
    """Demo mode: what this browser may still ask today (questions AND tokens), shown next to the chat."""
    if auth.mode != "demo":
        return None
    me = client_key(request)
    asked = limiter.count(f"demo-q:{me}", 86400)
    asked_ip = limiter.count(f"demo-q-ip:{client_ip(request)}", 86400)
    tokens_left = max(0, auth.demo_tokens_per_browser - tokens.used(me))
    out_of_budget = tokens_left <= 0 or tokens.used("demo-global") >= auth.demo_tokens_per_day
    left = 0 if out_of_budget else max(0, min(auth.demo_questions_per_browser - asked, auth.demo_questions_per_ip - asked_ip))
    return {"company": "Acme Labs", "questions_left": left, "questions_per_day": auth.demo_questions_per_browser,
            "tokens_left": tokens_left, "tokens_per_day": auth.demo_tokens_per_browser,
            "max_question_chars": auth.demo_max_question_chars,
            "sign_in_url": os.getenv("DEMO_SIGN_IN_URL") or None}     # the team app's Google sign-in


def _spend_tokens(request: Request, used: int) -> None:
    if auth.mode == "demo" and used:
        tokens.add(client_key(request), used)
        tokens.add("demo-global", used)


def is_admin(request: Request) -> bool:
    return auth.is_admin(getattr(request.state, "email", None))


def require_admin(request: Request) -> None:
    """Team-wide data (the admin dashboard) is for ADMIN_EMAILS only; everyone else has their own dashboard."""
    if not is_admin(request):
        raise HTTPException(403, "The team dashboard is for admins. Your own dashboard is under \"My dashboard\".")


def current_person(request: Request) -> Person | None:
    """The signed-in user's Jira person, or None when there is no login (AUTH_MODE=none)."""
    email = getattr(request.state, "email", None)
    return service.person_by_email(email) if email else None


@app.middleware("http")
async def guard(request: Request, call_next):
    """Login check, general rate limit, safety headers and one log line per API call (no chat text logged)."""
    started = time.perf_counter()
    path = request.url.path
    request.state.email = None
    if auth.mode == "demo":
        given = request.cookies.get(DEMO_COOKIE, "")
        request.state.demo_id = given if re.fullmatch(r"[0-9a-f]{32}", given) else uuid.uuid4().hex
        request.state.new_demo_id = request.state.demo_id != given
    if path.startswith("/api/") and path not in PUBLIC_API and auth.mode not in ("none", "demo"):
        email = email_from_request(auth, request.headers, request.cookies)
        if not email:
            response = JSONResponse(status_code=401, content={"detail": "Please sign in", "auth": auth.mode})
            return _finish(request, response, started)
        if not auth.domain_ok(email):
            response = JSONResponse(status_code=403, content={"detail": f"{email} is not allowed to use this app"})
            return _finish(request, response, started)
        request.state.email = email
    if path.startswith("/api/") and path != "/api/health":
        _last_use[0] = time.time()
        wait = limiter.hit(f"api:{client_key(request)}", auth.api_per_minute, 60)
        if wait:
            return _finish(request, JSONResponse(status_code=429, content={"detail": f"Too many requests - try again in {wait}s"}), started)
    try:
        response = await call_next(request)
    except Exception:  # log it, never leak a stack trace to the browser
        log.exception("unhandled error on %s %s", request.method, path)
        response = JSONResponse(status_code=500, content={"detail": "Something went wrong on the server"})
    return _finish(request, response, started)


def _finish(request: Request, response: Response, started: float) -> Response:
    https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    for k, v in security_headers(auth.production, https).items():
        response.headers.setdefault(k, v)
    if getattr(request.state, "new_demo_id", False):
        response.set_cookie(DEMO_COOKIE, request.state.demo_id, max_age=365 * 86400, httponly=True, samesite="lax",
                            secure=https, path="/")
    if request.url.path.startswith("/api/"):
        log.info("%s %s %s %.0fms user=%s", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - started) * 1000, getattr(request.state, "email", None) or "-")
    return response


@app.exception_handler(JiraError)
async def jira_error(_request: Request, exc: JiraError):
    # Show "401 Unauthorized - check JIRA_API_TOKEN" in the UI instead of a bare 500.
    return JSONResponse(status_code=502, content={"detail": f"Jira error: {exc}"})


# ------------------------------------------------------------------ public: health + login
_health = {"at": 0.0, "jira": "unknown"}


def _check_jira() -> None:
    try:
        service.jira.myself()
        _health["jira"] = "ok"
    except Exception as e:  # noqa: BLE001
        _health["jira"] = f"error: {str(e)[:120]}"


@app.get("/api/health")
async def health():
    """For uptime monitors and the watchdog: answers at once (on the event loop, never waiting for a worker thread
    or Jira), so "unhealthy" means the process is really stuck. Jira is re-checked in the background once a minute."""
    if time.time() - _health["at"] > 60:
        _health["at"] = time.time()
        threading.Thread(target=_check_jira, daemon=True, name="health-jira").start()
    return {"ok": True, "version": VERSION, "env": auth.env, "auth": auth.mode, "jira": _health["jira"],
            "llm": bool(settings.inception_api_key), "uptime_s": int(time.time() - STARTED)}


@app.get("/api/session")
def session_info(request: Request):
    email = email_from_request(auth, request.headers, request.cookies)
    if email and not auth.domain_ok(email):
        email = None
    person = service.person_by_email(email) if email else None
    return {"auth": auth.mode, "env": auth.env,
            "user": {"email": email, "name": person.name if person else None,
                     "account_id": person.account_id if person and not person.account_id.startswith("email:") else None,
                     "jira_linked": bool(person and not person.account_id.startswith("email:"))} if email else None,
            "can_pick_person": auth.mode in ("none", "demo"),
            "is_admin": auth.is_admin(email),
            "demo": demo_info(request),
            "logout_url": auth.logout_url if auth.mode in ("proxy", "cloudflare") else None}


class LoginIn(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=1, max_length=200)


@app.post("/api/login")
def login(body: LoginIn, request: Request, response: Response):
    if auth.mode != "password":
        raise HTTPException(400, "Password sign-in is not enabled")
    ip = request.client.host if request.client else "unknown"
    wait = limiter.hit(f"login:{ip}", 5, 300)                    # 5 tries per 5 minutes per address
    if wait:
        raise HTTPException(429, f"Too many sign-in attempts - try again in {wait}s")
    email = body.email.strip().lower()
    if "@" not in email:
        raise HTTPException(400, "Enter your work email")
    if not auth.domain_ok(email):
        raise HTTPException(403, f"{email} is not allowed to use this app")
    if not password_ok(auth, body.password):
        raise HTTPException(401, "Wrong password")
    response.set_cookie(COOKIE, make_cookie(auth, email), max_age=auth.session_hours * 3600, httponly=True,
                        samesite="lax", secure=auth.production, path="/")
    return {"ok": True}


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


# ------------------------------------------------------------------ data
@app.get("/api/people")
def people(request: Request):
    me = current_person(request) or service.me()
    roster = service.roster()
    listed = roster.people if is_admin(request) else [p for p in roster.people if p.account_id == me.account_id]
    return {"me": me.account_id, "me_name": me.name, "source": roster.source, "locked": auth.mode not in ("none", "demo"),
            "people": [{"account_id": p.account_id, "name": p.name, "role": p.role} for p in listed]}


@app.get("/api/profile")
def my_profile(request: Request, me_account_id: str | None = None, refresh: bool = False):
    """The signed-in person's OWN profile (Jira identity + their Jira activity). Nobody can open someone else's here.
    Without login (local development) it's the "I am" person."""
    signed_in = current_person(request)
    if signed_in is not None:
        if refresh:
            _refresh_person(signed_in.account_id)
        return service.profile(signed_in, request.state.email)
    me = service.me()
    if me_account_id and me_account_id != me.account_id:
        me = service.roster().by_id().get(me_account_id, me)
    if refresh:
        _refresh_person(me.account_id)
    return service.profile(me)


DAY_REASONS = {"half_day": "Half day", "arrived_late": "Arrived late", "no_active_story": "No active story",
               "on_leave": "On leave / holiday", "made_up": "Made up on another day",
               "comp_off": "Comp off (worked another day)", "other": "Other"}
LINKED_REASONS = {"made_up", "comp_off"}         # these point at the day the extra time was worked


REASON_WINDOW_DAYS = 62          # reasons can be added/changed for today and the last 62 days


@app.get("/api/timelog")
def my_time_log(request: Request, days: int = Query(14, ge=7, le=62),
                month: str | None = Query(None, pattern=r"^\d{4}-\d{2}$"), me_account_id: str | None = None):
    """The signed-in person's OWN daily time log (worklogs per day vs the requirement) with their saved reasons.
    month=YYYY-MM gives one calendar month (the calendar view); otherwise the last `days` days."""
    owner, me = chat_owner(request, me_account_id)
    if me.account_id.startswith("email:"):
        return {"linked": False, "reasons": DAY_REASONS, "rows": [],
                "note": "No Jira account was found for your email, so there are no worklogs to show."}
    today = datetime.now(service.jira_tz()).date()
    if month:
        first = date.fromisoformat(month + "-01")
        if first > today or (today - first).days > 400:
            raise HTTPException(422, "Pick a month from the last year.")
        last = (first.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        log = service.time_log(me, start=first, end=last)
        log["month"] = month
    else:
        log = service.time_log(me, days)
    saved = store.day_reasons(owner, log["from"], log["to"])
    covers: dict[str, list] = {}                 # extra-time day -> the short days it made up for
    for c in store.days_covered_by(owner, log["from"], log["to"]):
        covers.setdefault(c["other_day"], []).append(c["day"])
    short_by = {r["date"]: r["short_by"] for r in log["rows"]}
    extra_short = {d: service.time_log(me, start=date.fromisoformat(d), end=date.fromisoformat(d))["rows"][0]["short_by"]
                   for days in covers.values() for d in days if d not in short_by}     # covered days in another month
    rows = []
    for r in log["rows"]:
        row = {**r, "reason": saved.get(r["date"]),
               "editable": not r["weekend"] and (today - date.fromisoformat(r["date"])).days <= REASON_WINDOW_DAYS}
        if r["date"] in covers:
            claimed = round(sum(short_by.get(d, extra_short.get(d, 0)) for d in covers[r["date"]]), 4)
            row["covers"] = {"days": covers[r["date"]], "hours": claimed, "over_claimed": claimed > r["extra"] + 1e-6}
        rows.append(row)
    made_up = [r for r in rows if r["status"] == "short" and (r["reason"] or {}).get("reason") in LINKED_REASONS]
    summary = {**(log.get("summary") or {}), "made_up_days": len(made_up),
               "made_up_hours": round(sum(r["short_by"] for r in made_up), 2)}
    return {**log, "linked": True, "rows": rows, "reasons": DAY_REASONS, "summary": summary}


class DayReasonIn(BaseModel):
    day: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    reason: str | None = None                    # None = remove the saved reason
    note: str = Field("", max_length=300)
    other_day: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")   # made_up / comp_off: where the time was worked
    me_account_id: str | None = None


@app.put("/api/timelog/reason")
def save_day_reason(body: DayReasonIn, request: Request):
    """Why I logged less than required on one working day. Saved in the app (never written to Jira)."""
    owner, me = chat_owner(request, body.me_account_id)
    try:
        day = date.fromisoformat(body.day)
    except ValueError as e:
        raise HTTPException(422, "day must be YYYY-MM-DD") from e
    today = datetime.now(service.jira_tz()).date()
    if day > today or (today - day).days > REASON_WINDOW_DAYS:
        raise HTTPException(422, f"You can add a reason for today or the last {REASON_WINDOW_DAYS} days only.")
    if day.weekday() >= 5:
        raise HTTPException(422, "Saturday and Sunday are off - no reason needed.")
    if body.reason is not None and body.reason not in DAY_REASONS:
        raise HTTPException(422, f"reason must be one of: {', '.join(DAY_REASONS)}")
    note = " ".join(body.note.split())
    if body.reason == "other" and not note:
        raise HTTPException(422, "Please write the reason when you choose Other.")
    other = None
    if body.reason in LINKED_REASONS:
        if not body.other_day:
            raise HTTPException(422, "Pick the day you worked the extra time.")
        other = date.fromisoformat(body.other_day)
        if other == day or other > today or (today - other).days > REASON_WINDOW_DAYS + 31:
            raise HTTPException(422, "Pick a different, past day (within the last three months).")
        # Only a day that really has time over the requirement can make up for another (checked in Jira).
        extra = service.time_log(me, start=other, end=other)["rows"][0]["extra"]
        if extra <= 0:
            raise HTTPException(422, f"{other:%a %d %b} has no extra time logged in Jira, so it can't make up for this day.")
        other = other.isoformat()
    store.set_day_reason(owner, day.isoformat(), body.reason, note, other)
    return {"day": day.isoformat(), "reason": body.reason, "note": note, "other_day": other}


def days_param():
    """A period in days (1-365, default 30). A NEW Query object per endpoint: FastAPI binds a shared one to the
    first parameter name it sees ("bug_days"), and the other endpoints then silently ignored ?days=."""
    return Query(30, ge=1, le=365)


@app.get("/api/dashboard")
def dashboard(request: Request, bug_days: int = days_param(), refresh: bool = False):
    """Numbers for the TEAM (admin) dashboard. Cached 5 minutes; refresh=true forces a reload from Jira."""
    require_admin(request)
    return service.dashboard(bug_days=bug_days, refresh=refresh)


@app.get("/api/me/dashboard")
def my_dashboard(request: Request, me_account_id: str | None = None, refresh: bool = False):
    """The personal dashboard: the signed-in person's own work, time, sprint and quality numbers.
    refresh=true (the Refresh button) re-reads Jira instead of the 1-minute cache."""
    owner, me = chat_owner(request, me_account_id)
    if refresh and not me.account_id.startswith("email:"):
        _refresh_person(me.account_id)
    email = getattr(request.state, "email", None)
    if me.account_id.startswith("email:"):
        return {"linked": False, "email": email,
                "note": "No Jira account was found for your email, so there is no Jira work to show."}
    today = datetime.now(service.jira_tz()).date()
    monday = today - timedelta(days=today.weekday())
    profile = service.profile(me, email)
    week = service.time_log(me, start=monday, end=today)
    bugs = service.person_issues(None, "open", "assignee", me, issue_type="Bug")
    saved = store.day_reasons(owner, week["from"], week["to"])
    week_rows = sorted(({**r, "reason": saved.get(r["date"])} for r in week["rows"]), key=lambda r: r["date"])
    return {
        "linked": True, "name": profile.get("name"), "email": profile.get("email"), "avatar": profile.get("avatar"),
        "today": today.isoformat(), "as_of": profile.get("as_of"),
        "today_row": next((r for r in week_rows if r["date"] == today.isoformat()), None),
        "week": {"from": week["from"], "to": week["to"], "rows": week_rows, "summary": week["summary"],
                 "required_hours_per_day": week["required_hours_per_day"]},
        "right_now": profile["right_now"], "sprint": profile["sprint"], "last_30_days": profile["last_30_days"],
        "top_features": profile["top_features"], "recent": profile["recent"],
        "bugs": {"total": bugs["total"], "by_stage": bugs["by_stage"], "issues": bugs["issues"][:8]},
        "projects": service.my_projects(me), "sprints": service.my_sprints(me),
        "sprints_more": len(service.sprint_list()) > service.MY_SPRINTS,
        # time over the last 30 days, the same calculation as the Time log (5 h per finished working day)
        "time_30": {**(t30 := service.time_log(me, 30))["summary"], "from": t30["from"], "to": t30["to"],
                    "required_hours_per_day": t30["required_hours_per_day"]},
    }


@app.get("/api/me/sprints")
def my_older_sprints(request: Request, offset: int = Query(0, ge=0, le=200), me_account_id: str | None = None):
    """More of "My sprint deliveries": the next 6 sprints, older than the first `offset`."""
    _, me = chat_owner(request, me_account_id)
    if me.account_id.startswith("email:"):
        return {"sprints": [], "more": False}
    rows = service.my_sprints(me, offset=offset)
    return {"sprints": rows, "more": len(service.sprint_list()) > offset + service.MY_SPRINTS}


class MyDrillIn(BaseModel):
    kind: str = Field(max_length=40)
    params: dict = Field(default_factory=dict)
    me_account_id: str | None = None


@app.post("/api/me/drilldown")
def my_drilldown(body: MyDrillIn, request: Request):
    """The tickets behind a number on "My dashboard" - always the signed-in person's own."""
    _, me = chat_owner(request, body.me_account_id)
    if me.account_id.startswith("email:"):
        raise HTTPException(404, "No Jira account was found for your email.")
    if any(isinstance(v, str) and len(v) > 200 for v in body.params.values()):
        raise HTTPException(422, "parameter too long")
    try:
        return service.my_tickets(me, body.kind, **{k: v for k, v in body.params.items() if k in ("sprint", "outcome", "state", "feature", "project")})
    except (LookupError, ValueError) as e:
        raise HTTPException(400, str(e)) from e


class TitleIn(BaseModel):
    title: str = Field(max_length=500)
    issue_type: str = Field("Task", max_length=40)


class WorklogIn(BaseModel):
    note: str = Field(max_length=2000)


class DrillIn(BaseModel):
    kind: str = Field(max_length=40)
    params: dict = Field(default_factory=dict, max_length=10)


@app.post("/api/drilldown")
def drilldown(body: DrillIn, request: Request):
    """The tickets behind a clicked chart bar / segment / week (admin dashboard)."""
    require_admin(request)
    if any(isinstance(v, str) and len(v) > 300 for v in body.params.values()):
        raise HTTPException(422, "parameter too long")
    try:
        return service.drilldown(body.kind, **body.params)
    except (LookupError, ValueError, KeyError, TypeError) as e:
        raise HTTPException(400, str(e)) from e


@app.get("/api/sprints")
def sprints(request: Request):
    require_admin(request)
    return service.sprint_list()


@app.get("/api/sprint-report")
def sprint_report(request: Request, sprint: str = Query("", max_length=120)):
    """What a sprint delivered, what slipped, per-person stats, and the delivery trend. Cached 5 minutes."""
    require_admin(request)
    try:
        report = service.sprint_report(sprint or None)
    except LookupError as e:
        raise HTTPException(400, str(e)) from e
    return {**report, "trend": service.sprint_trend()}


@app.get("/api/bug-reporters")
def bug_reporters(request: Request, days: int = days_param(), project: str | None = Query(None, max_length=120)):
    require_admin(request)
    try:
        return service.bug_reporters(days, project or None)
    except LookupError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/api/projects")
def projects():
    return service.projects()


@app.get("/api/bugs")
def bugs(request: Request, days: int = days_param(), project: str | None = Query(None, max_length=120)):
    """Bug overview for one project (the Bugs tab's project filter). Cached 5 minutes."""
    require_admin(request)
    try:
        return service.bug_overview(days, project or None)
    except LookupError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/api/standards/guide")
def standards_guide():
    """Everything the Guide page shows: formats per issue type, rules, verbs, worklog convention."""
    return naming.guide(settings.worklog_tags)


@app.post("/api/standards/check-title")
def check_title(body: TitleIn):
    findings = naming.check_title(body.title, body.issue_type)
    return {"ok": naming.is_compliant(findings), "findings": [vars(f) for f in findings]}


@app.post("/api/standards/check-worklog")
def check_worklog(body: WorklogIn):
    findings = naming.check_worklog(body.note, settings.worklog_tags)
    return {"ok": naming.is_compliant(findings), "findings": [vars(f) for f in findings]}


# ------------------------------------------------------------------ chat
class HistoryTurn(BaseModel):
    role: str = Field(max_length=10)
    text: str = Field(max_length=8000)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(None, max_length=100)
    me_account_id: str | None = Field(None, max_length=128)
    # Earlier turns of this conversation, kept by the browser's chat history. Only used when the server no
    # longer has the conversation in memory (e.g. after a restart).
    history: list[HistoryTurn] = Field(default_factory=list, max_length=40)


def chat_owner(request: Request, me_account_id: str | None) -> tuple[str, Person]:
    """Who owns these chats: the signed-in email, or (no login, development) the "I am" person."""
    me = current_person(request)
    if me is not None:
        return request.state.email, me
    me = service.me()
    if me_account_id and me_account_id != me.account_id:
        me = service.roster().by_id().get(me_account_id, me)
    if auth.mode == "demo":                       # each browser keeps its own chats and notes
        return f"demo:{request.state.demo_id}:{me.account_id}", me
    return f"acct:{me.account_id}", me


def _chat_session(body: ChatIn, request: Request) -> tuple[str, Chat, Person]:
    """Rate limits, who is asking, and the conversation to continue (or start). Shared by both chat endpoints."""
    key = client_key(request)
    if auth.mode == "demo":
        # hard caps for the public demo: questions per browser (all tabs) and per network, tokens per browser and per day
        if len(body.message) > auth.demo_max_question_chars:
            raise HTTPException(400, f"In the demo, questions can be up to {auth.demo_max_question_chars} characters.")
        info = demo_info(request)
        if tokens.used("demo-global") >= auth.demo_tokens_per_day:
            raise HTTPException(429, "The demo's AI budget for today is used up. The dashboards still work; "
                                     "chat opens again tomorrow.")
        if info["questions_left"] <= 0:
            raise HTTPException(429, f"You've used today's {auth.demo_questions_per_browser} demo questions. The dashboards "
                                     "and lists still work; chat opens again tomorrow.")
        limiter.hit(f"demo-q:{key}", 10 ** 9, 86400)
        limiter.hit(f"demo-q-ip:{client_ip(request)}", 10 ** 9, 86400)
        body.history = body.history[-6:]                           # keep prompts small
    for window, limit, label in ((60, auth.chat_per_minute, "per minute"), (86400, auth.chat_per_day, "per day")):
        wait = limiter.hit(f"chat{window}:{key}", limit, window)
        if wait:
            raise HTTPException(429, f"You've reached {limit} questions {label}. Try again in "
                                     f"{wait if wait < 120 else wait // 60} {'seconds' if wait < 120 else 'minutes'}.")
    if auth.chat_global_per_day and limiter.hit("chat-global", auth.chat_global_per_day, 86400):
        # A hard daily cap for the whole team: every chat question is a paid LLM call once free credits run out.
        raise HTTPException(429, "The team's daily limit for Ask Jira questions has been reached. It resets within "
                                 "24 hours. The dashboard and lists still work.")
    owner, me = chat_owner(request, body.me_account_id)
    sid = body.session_id or uuid.uuid4().hex
    if store.owner_of(sid) not in (None, owner):                   # someone else's conversation id
        raise HTTPException(403, "That conversation belongs to someone else")
    session = sessions.get(sid)
    if session is None or session.me.account_id != me.account_id:   # new / reopened chat, or another person
        session = sessions[sid] = Chat(agent, service, me)
        # reopened old chat: give the agent its context back - from the database, else what the browser sent
        saved = store.turns(owner, sid)
        session.history = seed_history(saved or [t.model_dump() for t in body.history])
        while len(sessions) > MAX_SESSIONS:                         # keep memory bounded
            sessions.pop(next(iter(sessions)))
    session.owner = owner
    session.is_admin = is_admin(request)          # team-performance chat tools are for admins (agent.ADMIN_TOOLS)
    return sid, session, me


def _save(session: Chat, sid: str, question: str, answer: str, tools: list, started: float) -> None:
    try:
        store.add_exchange(session.owner, sid, question, answer, tools, round(time.perf_counter() - started, 2))
    except Exception:  # a history hiccup must never cost the user their answer
        log.exception("saving chat history failed")


@app.post("/api/chat")
async def chat(body: ChatIn, request: Request):
    sid, session, me = _chat_session(body, request)
    started = time.perf_counter()
    result = await session.ask(body.message)
    _spend_tokens(request, result.get("tokens", 0))
    _save(session, sid, body.message, result["answer"], result["tools"], started)
    return {"session_id": sid, "answer": result["answer"], "tools": result["tools"], "as": me.name, "demo": demo_info(request)}


@app.post("/api/chat/stream")
async def chat_stream(body: ChatIn, request: Request):
    """The same answer as /api/chat, streamed as Server-Sent Events: live status, text as it arrives, then done."""
    sid, session, me = _chat_session(body, request)

    started = time.perf_counter()

    async def events():
        yield _sse({"type": "start", "session_id": sid, "as": me.name})
        try:
            async for ev in session.ask_stream(body.message):
                if ev["type"] == "done":
                    _spend_tokens(request, ev.pop("tokens", 0))
                    _save(session, sid, body.message, ev["answer"], ev.get("tools", []), started)
                    ev = {**ev, "session_id": sid, "as": me.name, "demo": demo_info(request)}
                yield _sse(ev)
        except JiraError as e:
            yield _sse({"type": "error", "detail": f"Jira error: {e}"})
        except Exception:  # never leak details into the stream
            log.exception("chat stream failed")
            yield _sse({"type": "error", "detail": "Something went wrong on the server"})

    # no-transform / X-Accel-Buffering: ask proxies (nginx etc.) not to hold the stream back
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/api/chats")
def list_chats(request: Request, me_account_id: str | None = Query(None, max_length=128)):
    """Your newest chats (sidebar). me_account_id only matters without login (the "I am" picker)."""
    owner, _ = chat_owner(request, me_account_id)
    return store.recent(owner)


@app.get("/api/chats/{chat_id}")
def get_chat(chat_id: str, request: Request, me_account_id: str | None = Query(None, max_length=128)):
    owner, _ = chat_owner(request, me_account_id)
    conv = store.get(owner, chat_id[:100], touch=True)          # opening a chat counts as using it (LRU)
    if not conv:
        raise HTTPException(404, "Chat not found")                 # also for someone else's chat: no hint it exists
    return conv


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, request: Request, me_account_id: str | None = Query(None, max_length=128)):
    owner, _ = chat_owner(request, me_account_id)
    if not store.delete(owner, chat_id[:100]):
        raise HTTPException(404, "Chat not found")
    sessions.pop(chat_id, None)
    return {"ok": True}


@app.post("/api/reset")
def reset(body: dict):
    sessions.pop(str(body.get("session_id") or ""), None)
    return {"ok": True}


# ------------------------------------------------------------------ the React app
# After `make build` FastAPI serves it at "/", so production is one server.
# During development use `make dev` instead: Vite on :5173 with hot reload, proxying /api here.
DIST = PROJECT_ROOT / "frontend" / "dist"


# ------------------------------------------------------------------ demo: a tiny ticket viewer for the made-up Jira
DEMO_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
:root{{--bg:#f6f6f3;--card:#fff;--text:#0b0b0b;--muted:#6b6a66;--line:rgba(11,11,11,.09);--accent:#2a78d6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0d0d0d;--card:#171716;--text:#f0efec;--muted:#a3a19a;--line:rgba(255,255,255,.1);--accent:#5a9cec}}}}
body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:900px;margin:0 auto;padding:24px 16px}} a{{color:var(--accent)}}
.note{{font-size:13px;color:var(--muted);margin-bottom:16px}} .card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:14px}}
table{{width:100%;border-collapse:collapse;font-size:14px}} td,th{{text-align:left;padding:7px 6px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{color:var(--muted);font-weight:600;font-size:12px}} .pill{{font-size:12px;padding:2px 8px;border-radius:99px;border:1px solid var(--line)}}
code{{font-size:12px;word-break:break-all}}</style></head><body><main>
<div class="note">Acme Labs demo Jira · a made-up company with invented data · <a href="/">back to Jira Pulse</a></div>{body}</main></body></html>"""


def _demo_page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(DEMO_PAGE.format(title=html.escape(title), body=body))


if settings.demo:
    @app.get("/demo-jira/browse/{key}", response_class=HTMLResponse)
    def demo_ticket(key: str):
        issue = service.jira.world.issues.get(key.upper())
        if not issue:
            return _demo_page("Not found", "<div class='card'>No such ticket in the demo.</div>")
        users = service.jira.world.users
        name = lambda a: html.escape(users[a].name) if a in users else "Unassigned"
        e = html.escape
        hist = "".join(
            f"<tr><td>{h['created']:%d %b %H:%M}</td><td>{name(h['author'])}</td><td>"
            + "<br>".join(f"{e(it['field'])}: {e(str(it.get('fromString') or '—'))} → {e(str(it.get('toString') or '—'))}" for it in h["items"])
            + "</td></tr>" for h in reversed(issue.history[-30:]))
        logs = "".join(f"<tr><td>{w['started']:%d %b %H:%M}</td><td>{name(w['author'])}</td><td>{w['seconds'] / 3600:.2f}h</td>"
                       f"<td>{e(w['comment'] or '—')}</td></tr>" for w in reversed(issue.worklogs[-30:]))
        body = (f"<div class='card'><div class='note'>{e(issue.key)} · {e(issue.type)} · {e(issue.priority)}</div>"
                f"<h2 style='margin:0 0 8px'>{e(issue.summary)}</h2>"
                f"<span class='pill'>{e(issue.status)}</span> &nbsp; Assignee: <b>{name(issue.assignee)}</b> · Reporter: {name(issue.reporter)}"
                f"<p>{e(issue.description)}</p></div>"
                f"<div class='card'><b>History</b><table><tr><th>When</th><th>Who</th><th>Change</th></tr>{hist or '<tr><td>—</td></tr>'}</table></div>"
                f"<div class='card'><b>Time logged</b><table><tr><th>Started</th><th>Who</th><th>Time</th><th>Note</th></tr>{logs or '<tr><td>—</td></tr>'}</table></div>")
        return _demo_page(f"{issue.key} · Acme Labs demo", body)

    @app.get("/demo-jira/issues/", response_class=HTMLResponse)
    def demo_issue_list(jql: str = Query("", max_length=4000)):
        try:
            found = service.jira.search(jql, ["summary", "status", "assignee", "issuetype"], limit=300)
        except JiraError as err:
            return _demo_page("Search error", f"<div class='card'>{html.escape(str(err))}</div>")
        e = html.escape
        rows = "".join(f"<tr><td><a href='/demo-jira/browse/{e(i['key'])}'>{e(i['key'])}</a></td><td>{e(i['fields']['summary'])}</td>"
                       f"<td>{e(i['fields']['status']['name'])}</td><td>{e((i['fields']['assignee'] or {}).get('displayName', '—'))}</td></tr>"
                       for i in found)
        return _demo_page("Search · Acme Labs demo", f"<div class='card'><div class='note'>JQL: <code>{e(jql) or '(all)'}</code> · "
                          f"{len(found)} tickets</div><table><tr><th>Key</th><th>Summary</th><th>Status</th><th>Assignee</th></tr>{rows}</table></div>")


class AppFiles(StaticFiles):
    """The built React app. The page itself (index.html): browsers must re-check it every time, so after signing out
    they ask the login gateway again (and get the sign-in page) instead of starting a saved copy. The /assets files
    have a content hash in their names, so they can be cached for a year."""

    def file_response(self, full_path, stat_result, scope, status_code=200):
        response = super().file_response(full_path, stat_result, scope, status_code)
        hashed = "/assets/" in str(full_path).replace("\\", "/")
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable" if hashed else "no-cache"
        return response


if DIST.exists():
    app.mount("/", AppFiles(directory=DIST, html=True), name="frontend")
else:
    @app.get("/")
    def no_frontend():
        return {"hint": "React app not built. Run `make build`, or `make dev` and open http://localhost:5173"}
