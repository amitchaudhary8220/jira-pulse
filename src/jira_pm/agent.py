"""The agent: OpenAI Agents SDK + Inception Mercury, with the metrics as tools.

The LLM never counts anything itself. It picks a tool, our Python does the counting
against Jira, and the LLM turns the numbers into a short answer.

JS comparison: like Vercel AI SDK `generateText({ model, tools, maxSteps })`, where each
tool is an async function with a schema. Here the schema comes from the type hints +
docstring of each function (that's what @function_tool reads).
"""

import asyncio
import json
import re
from urllib.parse import quote
from dataclasses import dataclass, field, replace
from datetime import date

from agents import (Agent, ModelSettings, OpenAIChatCompletionsModel, RunContextWrapper, Runner,
                    function_tool, set_tracing_disabled)
from agents.exceptions import MaxTurnsExceeded
from agents.items import ToolCallItem, ToolCallOutputItem
import openai
from openai import AsyncOpenAI

from .config import Settings
from .jira_client import jql_quote
from .metrics import PMService
from .roster import Person

set_tracing_disabled(True)   # tracing uploads runs to OpenAI's dashboard; we don't use OpenAI


@dataclass
class AppContext:
    """Passed to every tool. Not sent to the LLM."""
    service: PMService
    me: Person                                  # who is asking ("my tasks" = this person)
    trace: list[dict] = field(default_factory=list)
    question: str = ""                          # the user's words this turn (decides which list person_issues gives)
    is_admin: bool = True                       # team-performance tools (ADMIN_TOOLS) need this
    last_scope: dict | None = None              # person + date range of the previous answer (for "how much did HE log?")


# Which list a question about a person's tickets wants. Decided from the user's own words, not left to the model:
#   "have to do" -> todo  |  "working on / doing now" -> active  |  sprint / finished -> as the model chose
#   anything else ("tasks", "work", "pending work", "what is assigned", "stories") -> all = EVERYTHING assigned
_TODO_WORDS = re.compile(r"\b(have|has|need|needs) to do\b|karna (hai|h|baaki|baki)|करना (है|बाकी)", re.I)
_ACTIVE_WORDS = re.compile(r"working on|doing (right )?now|currently doing|busy with|kar (raha|rahi|rhe|rahe)|"
                           r"kya kar (raha|rahi)|कर (रहा|रही)", re.I)
_KEEP_WORDS = re.compile(r"\bsprint\b|\b(done|finish\w*|complet\w*|closed|releas\w*|resolv\w*|deliver\w*)\b", re.I)


def scope_for(question: str, model_scope: str) -> str:
    """The person_issues scope the user's words ask for (see the rules above)."""
    q = question or ""
    if _TODO_WORDS.search(q):
        return "todo"
    if _ACTIVE_WORDS.search(q):
        return "active"
    if _KEEP_WORDS.search(q) and model_scope in ("sprint", "done_recent"):
        return model_scope
    return "all"


# Team-performance views: who is free / inactive, everyone's title and worklog scores, per-person sprint results,
# tester quality. Admins only (same rule as the team dashboard); everyone can still ask about their OWN work.
ADMIN_TOOLS = {"free_developers", "inactive_people", "naming_violations", "worklog_violations", "sprint_report",
               "bugs_by_reporter", "time_logged", "my_sprint_delivery", "person_activity", "team_time_logged"}
SELF_OK = {"naming_violations", "worklog_violations", "time_logged", "my_sprint_delivery",   # anyone, about themselves
           "person_activity"}
ME_WORDS = {"me", "my", "mine", "myself", "i"}


def _is_self(ctx: RunContextWrapper[AppContext], who) -> bool:
    """Is `who` the person asking? "me"/"my", or their own name (the model often passes "vikas avnish" for "I")."""
    w = str(who or "").strip()
    if w.lower() in ME_WORDS:
        return True
    me = ctx.context.me
    if not w or me is None or ctx.context.service is None:
        return False
    try:
        return ctx.context.service.match_person(w, me)[0].account_id == me.account_id
    except Exception:  # noqa: BLE001 - unknown / ambiguous name: not provably yourself
        return False


async def _run(ctx: RunContextWrapper[AppContext], name: str, fn, **kwargs) -> str:
    """Run a blocking metrics function in a thread and return JSON (or a readable error)."""
    if name in ADMIN_TOOLS and not ctx.context.is_admin and not (name in SELF_OK and _is_self(ctx, kwargs.get("who"))):
        ctx.context.trace.append({"tool": name, "args": kwargs, "blocked": "admin only"})
        return json.dumps({"error": "That's team-wide information, which only admins can see (the team dashboard). "
                                    "I can help with your own work: your tickets, time log, bugs or title checks."})
    try:
        result = await asyncio.to_thread(fn, **kwargs)
    except (LookupError, ValueError) as e:      # "which Ravi?" / unknown feature -> let the LLM ask
        result = {"error": str(e)}
    ctx.context.trace.append({"tool": name, "args": kwargs})
    return json.dumps(result, ensure_ascii=False, default=str)


def _clean(value: str | None) -> str | None:
    """Treat empty / junk arguments ("", "\n</", "everyone", "all") as 'not given'."""
    v = (value or "").strip()
    if not re.search(r"[A-Za-z]{2,}", v) or v.lower() in ("all", "everyone", "anyone", "team", "none", "null"):
        return None
    return v


# ---------------------------------------------------------------------- tools
@function_tool
async def person_issues(ctx: RunContextWrapper[AppContext], who: str = "me", scope: str = "all",
                        relation: str = "assignee", issue_type: str = "") -> str:
    """List Jira issues for a person: what is assigned to them, what they still have to do, or what they work on now.

    Args:
        who: "me" for the person asking, or a person's name (e.g. "Ravi").
        scope: pick by the question:
            "all"    = EVERYTHING assigned, any status (also finished) - "what is assigned to X / me", "my tickets",
                       "X's tasks", "my work", "his/her work", "pending work", "stories assigned to me",
                       "X ko kya assign hai", "mera kaam". Give the count per stage/status. When unsure, use "all".
            "todo"   = ONLY for the exact words "HAVE TO DO" ("what does X have to do", "what do I have to do",
                       "kya karna hai"): every ticket not yet Deployed on Staging and not Released/Done.
                       NOT for "pending", "tasks" or "work" - those use "all".
            "active" = ONLY for "what is X WORKING ON / doing right now" / "abhi kya kar raha hai":
                       In Progress / In Review / Ready to merge / In QA.
            "sprint" = everything in the current sprint; "done_recent" = finished in the last 14 days;
            "open"   = everything not finished.
        relation: "assignee" = work assigned to them, "reporter" = tickets they created (typical for product managers).
        issue_type: "Bug" ONLY when the question is about bugs ("bugs assigned to me", "mere bugs", "Ravi's bugs").
            Leave EMPTY for "what is assigned to me", "stories / tickets / tasks assigned to me": those mean everything.
    """
    c = ctx.context
    scope = scope_for(c.question, scope) if c.question else scope
    return await _run(ctx, "person_issues", c.service.person_issues, who=who, scope=scope, relation=relation, me=c.me,
                      issue_type=_clean(issue_type))


@function_tool
async def bugs_in_feature(ctx: RunContextWrapper[AppContext], feature: str, days: int = 90) -> str:
    """Count and list bugs reported in a feature (Jira component), with open/closed and priority breakdown.

    Args:
        feature: feature name as the user said it, e.g. "form builder", "voter module", "stats dashboard".
        days: look-back window in days (default 90). Use 7 for "this week", 30 for "this month".
    """
    return await _run(ctx, "bugs_in_feature", ctx.context.service.feature_bugs, feature=feature, days=days)


@function_tool
async def developers_on_feature(ctx: RunContextWrapper[AppContext], feature: str, days: int = 0) -> str:
    """Who works on a feature and how many developers, with each person's issue counts.

    Args:
        feature: feature name, e.g. "form builder".
        days: 0 = the current sprint (default). A number like 30 = anyone who touched it in the last 30 days.
    """
    return await _run(ctx, "developers_on_feature", ctx.context.service.feature_developers,
                      feature=feature, days=days or None)


@function_tool
async def free_developers(ctx: RunContextWrapper[AppContext]) -> str:
    """Which developers and QA are free right now (nothing assigned In Progress / In Review / Ready to merge / In QA),
    who is busy, and
    workload: the `busy` list is sorted by ACTIVE issues, so its first entry is the busiest developer.
    Use for "who is free", "who is busiest", "who has the most work", "workload"."""
    return await _run(ctx, "free_developers", ctx.context.service.free_developers)


@function_tool
async def inactive_people(ctx: RunContextWrapper[AppContext], days: int = 7) -> str:
    """People with NO Jira activity (no work logged, no status change, no comment, no new issue) in the last N days.

    Args:
        days: look-back window in days (default 7).
    """
    return await _run(ctx, "inactive_people", ctx.context.service.inactive_people, days=days)


@function_tool
async def naming_violations(ctx: RunContextWrapper[AppContext], days: int = 30, person: str = "", feature: str = "") -> str:
    """Who is NOT following the company's Jira ticket naming standard ("[Module] | Action or outcome").
    Checks titles of tickets created in the last N days, charged to the ticket creator, with examples and reasons.

    Args:
        days: look-back window in days (default 30).
        person: leave EMPTY for "who is not following..." questions (checks everyone). Only fill it when the
            user names one person, e.g. "Ravi", or says "my" / "me".
        feature: optional feature/component to check only that area. Empty = all.
    """
    c = ctx.context
    return await _run(ctx, "naming_violations", c.service.naming_compliance, days=days,
                      who=_clean(person), feature=_clean(feature), me=c.me)


@function_tool
async def worklog_violations(ctx: RunContextWrapper[AppContext], days: int = 7, person: str = "") -> str:
    """Who logs time without following the worklog convention "[Category] what was done"
    (missing [Dev]/[Testing]/... tag, or a tag with no description).

    Args:
        days: look-back window in days (default 7).
        person: leave EMPTY for "who is not following..." questions (checks everyone). Only fill it when the
            user names one person or says "my" / "me".
    """
    c = ctx.context
    return await _run(ctx, "worklog_violations", c.service.worklog_quality, days=days, who=_clean(person), me=c.me)


@function_tool
async def list_features(ctx: RunContextWrapper[AppContext], query: str = "") -> str:
    """List feature (component) names per project. Use when a feature name is unclear or the user asks what features exist.

    Args:
        query: optional text filter, e.g. "voter". Empty = all.
    """
    return await _run(ctx, "list_features", ctx.context.service.list_features, query=query or None)


@function_tool
async def team_members(ctx: RunContextWrapper[AppContext]) -> str:
    """The team roster: everyone tracked, with roles. Use for "how many people are in the team"."""
    return await _run(ctx, "team_members", ctx.context.service.team)


@function_tool
async def search_jira(ctx: RunContextWrapper[AppContext], jql: str) -> str:
    """Run any read-only JQL query. Only use when no other tool fits.

    Args:
        jql: a JQL query, e.g. 'project = VO AND priority = Highest AND statusCategory != Done'.
    """
    try:
        jql = as_asker(jql, ctx.context.me)
    except LookupError as e:
        return json.dumps({"error": str(e)})
    return await _run(ctx, "search_jira", ctx.context.service.search_issues, jql=jql)


_CURRENT_USER = re.compile(r"currentUser\s*\(\s*\)", re.IGNORECASE)


def as_asker(jql: str, me: Person | None) -> str:
    """Jira reads currentUser() as the TOKEN OWNER (one shared token for everyone). Swap it for the person asking,
    so "my bugs" means the asker's bugs. If we don't know the asker's Jira account, refuse instead of guessing."""
    if not _CURRENT_USER.search(jql):
        return jql
    if me is None or me.account_id.startswith("email:"):
        raise LookupError("I couldn't find a Jira account for you, so I can't look up 'your' issues. "
                          "Ask with a person's name instead.")
    return _CURRENT_USER.sub(jql_quote(me.account_id), jql)


@function_tool
async def sprint_summary(ctx: RunContextWrapper[AppContext]) -> str:
    """Live snapshot of the TEAM's running sprint right now: total / done / open issues, where open work is sitting by status,
    the biggest queue, open issues by type, open high-priority count. Use for "how is the sprint going",
    "what is stuck", "how many issues in <status>". For delivered / not delivered / per-person results use sprint_report."""
    return await _run(ctx, "sprint_summary", ctx.context.service.sprint_overview)


@function_tool
async def bug_hotspots(ctx: RunContextWrapper[AppContext], days: int = 30, project: str = "") -> str:
    """Bugs across ALL features at once: which features have the most bugs, totals (open / fixed / invalid),
    8-week weekly trend, open high-priority bugs. Use for "which feature has the most bugs", "bug trend",
    "overall bug count". For ONE named feature use bugs_in_feature instead.

    Args:
        days: look-back window in days (default 30). 7 = this week, 90 = this quarter.
        project: optional project key or name (e.g. "VO" or "Voter Outreach") to look at one project. Empty = all.
    """
    return await _run(ctx, "bug_hotspots", ctx.context.service.bug_overview, days=days, project=_clean(project))


@function_tool
async def sprint_report(ctx: RunContextWrapper[AppContext], sprint: str = "") -> str:
    """How a sprint went: how many tickets were delivered (released by the end date) vs NOT delivered, finished
    after the sprint, carried to the next sprint, added mid-sprint, reopened; per developer (delivered, sub-tasks,
    hours logged, bugs found in their work, reopened) and per tester (bugs found); highlights; delivery % trend.
    Use for "what did we deliver in sprint 3", "what failed to deliver", "last sprint report", "who did best".

    Args:
        sprint: "" or "current" = running sprint, "last" = previous sprint, or a name like "Sprint 3".
    """
    def run(sprint):
        r = ctx.context.service.sprint_report(sprint or None)
        return {**r, "developers": r["developers"][:15], "testers": r["testers"][:10],
                "trend": ctx.context.service.sprint_trend()}
    return await _run(ctx, "sprint_report", run, sprint=_clean(sprint) or "")


@function_tool
async def bugs_by_reporter(ctx: RunContextWrapper[AppContext], days: int = 30, project: str = "") -> str:
    """How many bugs each person (tester) reported in the last N days: valid, invalid, high-priority, fixed.
    Use for "which tester found the most bugs", "how many bugs did each tester report".

    Args:
        days: look-back window (default 30).
        project: optional project key or name. Empty = all projects.
    """
    return await _run(ctx, "bugs_by_reporter", ctx.context.service.bug_reporters, days=days, project=_clean(project))


@function_tool
async def time_logged(ctx: RunContextWrapper[AppContext], who: str = "me", period: str = "last_week",
                      start_date: str = "", end_date: str = "", days: int = 0) -> str:
    """Hours someone LOGGED in Jira: the exact TOTAL, per ticket and per day, with the daily 5 h requirement. Use for
    "what has X logged last week", "how many hours did I log yesterday", "total hours", "how much did he log",
    "Ravi ka worklog is hafte", "log time of the last 30 days before 5 November". The ONLY tool that knows hours.

    Args:
        who: "me" for the person asking, or a person's name.
        period: today | yesterday | this_week | last_week | last_7_days | this_month | last_month | last_30_days.
            Ignored when start_date / end_date / days are given.
        start_date: first day included, as MM-DD (e.g. "10-01"). Add the year (YYYY-MM-DD) ONLY if the user said one.
        end_date: last day included, as MM-DD. "before 5 November" -> "11-04"; "till 5 November" -> "11-05".
        days: number of days ending on end_date (or today), e.g. 30 for "last 30 days before 5 November"
            (then leave start_date empty).
    """
    c = ctx.context
    return await _run(ctx, "time_logged", c.service.time_logged, who=_clean(who) or "me", period=period, me=c.me,
                      **dates_for(ctx, start_date, end_date, days))


@function_tool
async def team_time_logged(ctx: RunContextWrapper[AppContext], period: str = "", start_date: str = "",
                           end_date: str = "", days: int = 0, project: str = "") -> str:
    """Hours logged by EVERYONE in Jira in a period: exact totals per person, ranked (a leaderboard). Use for "whose
    worklog is highest", "who logged the most hours", "hours for each person", "count the total hours for each of
    them", "sabse zyada time kisne log kiya", "across all Jira users". For ONE person's tickets use time_logged.

    Args:
        period: today | yesterday | this_week | last_week | last_7_days | this_month | last_month | last_30_days.
            Ignored when start_date / end_date / days are given. Empty + no dates = last_30_days.
        start_date: first day included, as MM-DD. Add the year ONLY if the user said one.
        end_date: last day included, as MM-DD. "before 5 November" -> "11-04".
        days: number of days ending on end_date (or today).
        project: optional project key or name to look at one project. Empty = all projects.
    """
    return await _team_hours_or_person(ctx, period, start_date, end_date, days, project)


async def _team_hours_or_person(ctx, period: str, start_date: str, end_date: str, days: int, project: str) -> str:
    c = ctx.context
    prev = c.last_scope or {}
    if prev.get("person") and c.question and not _TEAM_WORDS.search(c.question):
        # "can you tell me total hours logs" right after a question about Shubhank means HIS total (seen live:
        # the model picked the whole team). Same person, same range.
        d = dates_for(ctx, start_date, end_date, days)
        if not (d["start_date"] or d["end_date"] or d["days"]) and prev.get("from"):
            d = {"start_date": prev["from"], "end_date": prev["to"], "days": 0}
        return await _run(ctx, "time_logged", c.service.time_logged, who=prev["person"], period="last_30_days",
                          me=c.me, **d)
    return await _run(ctx, "team_time_logged", c.service.team_hours, period=_clean(period) or "",
                      project=_clean(project), **dates_for(ctx, start_date, end_date, days))


# Words that make an hours question about EVERYONE rather than the person just discussed
_TEAM_WORDS = re.compile(r"\b(highest|most|least|lowest|top|bottom|each|every\w*|all|team|users|people|members|"
                         r"leaderboard|rank\w*|compare|who|whose|whos|sabse|sabhi|sab|kisne|kiska|kaun|har)\b", re.I)


@function_tool
async def person_activity(ctx: RunContextWrapper[AppContext], who: str = "me", days: int = 30,
                          start_date: str = "", end_date: str = "") -> str:
    """What ONE PERSON DID in Jira, ticket by ticket: tickets they created, status moves (e.g. In Progress -> In Review),
    other edits, comments and hours logged. Use for "what has X done in the last 30 days", "what did Atin do this
    week", "X ne kya kiya", "show my activity". For WHO was inactive across the team use inactive_people.

    Args:
        who: "me" for the person asking, or a person's name.
        days: number of days ending on end_date (or today). 7 = this week, 30 = this month (default).
        start_date: first day included, as MM-DD. Add the year ONLY if the user said one. Empty = not given.
        end_date: last day included, as MM-DD. "before 5 November" -> "11-04". Empty = today.
    """
    c = ctx.context
    d = dates_for(ctx, start_date, end_date, days)
    return await _run(ctx, "person_activity", c.service.person_activity, who=_clean(who) or "me", me=c.me,
                      start_date=d["start_date"], end_date=d["end_date"], days=d["days"] or 30)


@function_tool
async def my_project_bugs(ctx: RunContextWrapper[AppContext], who: str = "me", days: int = 30) -> str:
    """Bugs in the PROJECTS a person is part of (projects where they're on at least one ticket), per project: open
    bugs right now and bugs reported in the last N days. Use for "bugs in my projects", "how many bugs in the project
    assigned to me this month", "mere projects me kitne open bugs hain", "mujhe assigned project me kitne bugs hain".

    Args:
        who: "me" for the person asking, or a person's name.
        days: look-back window for "reported" (30 = this month / last 30 days, 7 = this week).
    """
    c = ctx.context
    return await _run(ctx, "my_project_bugs", c.service.my_project_bugs, who=_clean(who) or "me", days=days, me=c.me)


@function_tool
async def my_sprint_delivery(ctx: RunContextWrapper[AppContext], who: str = "me", sprint: str = "") -> str:
    """What ONE PERSON delivered in a sprint: their tickets (held 1h+ in the sprint or logged time on, also when later
    handed over to QA) with each outcome. Use for "what did I deliver last sprint", "my sprint delivery", "Ravi ne is
    sprint me kya deliver kiya". For the whole TEAM's sprint use sprint_report.

    Args:
        who: "me" for the person asking, or a person's name.
        sprint: "" or "current" = the running sprint; "last" = the previous one; or a name like "Sprint 3".
    """
    c = ctx.context
    return await _run(ctx, "my_sprint_delivery", c.service.my_sprint_delivery, who=_clean(who) or "me",
                      sprint=_clean(sprint), me=c.me)


@function_tool
async def my_projects(ctx: RunContextWrapper[AppContext], who: str = "me") -> str:
    """Which PROJECTS a person is part of: every project where they're on at least one ticket in the last 90 days
    (assignee, reporter, logged time, or listed in Associated Users), with ticket counts. Use for "which projects am I
    part of", "my projects", "Ravi kin projects pe kaam karta hai".

    Args:
        who: "me" for the person asking, or a person's name.
    """
    c = ctx.context
    return await _run(ctx, "my_projects", c.service.projects_of, who=_clean(who) or "me", me=c.me)


TOOLS = [person_issues, bugs_in_feature, bug_hotspots, sprint_summary, sprint_report, bugs_by_reporter,
         developers_on_feature, free_developers, inactive_people, naming_violations, worklog_violations,
         list_features, team_members, search_jira, time_logged, team_time_logged, person_activity, my_project_bugs,
         my_sprint_delivery,
         my_projects]


def _project_list(service: PMService) -> str:
    try:
        seen = {f["project"]: f["project_name"] for f in service.features()}
    except Exception:  # noqa: BLE001 - the prompt must still build if Jira is slow
        return "(unavailable)"
    return ", ".join(f"{k} = {v}" for k, v in sorted(seen.items()))


def instructions(ctx: RunContextWrapper[AppContext], agent) -> str:
    """The system prompt. A function, so it can include today's date and who is asking."""
    s = ctx.context.service.settings
    return f"""You are a Jira assistant for product managers at this company. Today is {date.today():%A %d %B %Y}.
The person asking is {ctx.context.me.name}. "me", "my", "I" mean them.{_follow_up_hint(ctx.context.last_scope)}

How this company uses Jira:
- Projects (key = name), use the KEY in JQL: {_project_list(ctx.context.service)}
- A feature = a Jira component (e.g. "Form Builder", "Voter Module User Portal"). Projects are bigger modules.
  If the user names a project (e.g. "Analytics Hub", "Voter Outreach"), use project = KEY in JQL, not component.
- Epics usually have NO component: find a feature's epics with project = KEY (e.g. Form Builder epics:
  project = FB AND issuetype = Epic), never with component.
- Epics are quarterly initiatives named like "[Q4 FY26] ...". Sprints are named like "Q4 FY26 - Sprint 4".
- Workflow: To Do -> In Progress -> In Review -> Ready to merge -> Deployed on Staging -> In QA -> Ready to deploy -> Released.
- "Working on" / busy means status {", ".join(s.active_statuses)}.
- Ticket naming standard (company PDF). Write suggested titles EXACTLY in these shapes, with " | " and no brackets:
    Task/Story/Design/DevOps:  Module | Verb + outcome        e.g. "Data Entry | Fix XPath selectors in data entry flow"
    Bug:                       Module | What is broken        e.g. "Magazine | Shared link opens unpublished magazine"
    Sub-task:                  Verb + change + context        e.g. "Add duplicate voter ID validation in upload API"
    Epic:                      [Qx FYyy] Area outcome         e.g. "[Q3 FY26] Calling improve assignment reliability"
  Rules: start the action with a verb (Add, Fix, Update, Remove, Improve, Create, Design, Configure, Migrate,
  Refactor, Validate, Automate), no past tense, no misc/changes/fixes buckets, no code shorthand.
  Only suggest a title you can make specific from the original; don't invent features.
- Worklog convention: "[Category] what was done", e.g. "[Dev] Add version filter to submissions report".

Rules:
- ALWAYS use a tool for any number, name or issue. Never guess or make up issues, people or counts.
- Repeat numbers exactly as the tool returned them. Never compute totals or percentages yourself; if a list
  is shorter than its count field (e.g. people_listed < people_with_bad_titles), say "top N shown".
- NEVER estimate or approximate ("roughly", "~", "about 100 hours"). If no tool result this turn holds the number,
  call the tool that does. Hours come ONLY from time_logged (one person), team_time_logged (everyone, ranked) or
  person_activity; search_jira has no hours. Never say Jira "doesn't return" hours: these tools add them up exactly.
- Never tell the user to go to Jira to find or add up a number a tool can give, and never write Jira URLs yourself:
  the app adds the right "Open in Jira" link under every answer.
- Follow-up questions ("how much did he log?", "total hours?", "and last week?", "uska kya?") keep the person and
  dates from the earlier question unless the user changes them: call the tool AGAIN with them, in every turn.
- Dates: "last 30 days before 5 November" = end_date "11-04", days 30, no start_date. "from 1 to 15 Oct" =
  start_date "10-01", end_date "10-15". Write MM-DD WITHOUT a year (the app picks the latest such day); add a year
  only if the user said one. Say dates back as the tool's from / to. Use period only for the named periods.
- Never count list items yourself: use the count fields (tickets_touched, tickets_count, days_short ...).
- If a tool returns an "error" (e.g. several people match a name), ask the user to clarify.
- Reply in the same language AND script as the question. Hinglish written in English letters
  ("kitne open bugs hain?") gets a Hinglish reply in English letters ("Form Builder me 3 open bugs hain"),
  never Devanagari. English gets English. Only use Devanagari if the user wrote in Devanagari.
- Names may be misspelled: pass them to tools exactly as typed - the tools fix typos. NEVER say someone isn't in
  the team, or suggest other names, without calling a tool first - in every turn, even if you said so earlier
  in this conversation (people get added; spellings differ).
- In search_jira, write currentUser() for the person asking ("my tickets in VO" -> assignee = currentUser()); the app
  replaces it with their own Jira account. For anyone else use person_issues, or quote the name: assignee = "Ravi Kumar".
- Refer to people by name (or "they"), never "he" / "she": you can't know anyone's gender from Jira.
- The "person" field in a result says whose data it is. Only say "you"/"your" when that person IS the one
  asking ({ctx.context.me.name}); otherwise use their name ("Karan Bose has 13 active issues").
- If a tool says several people match a name, ask "Which one do you mean?" and list them.
- A person's tickets are "assigned to <name>" (or "created by"), never "open issues": to people, "open" sounds like
  nobody has picked it up. Use by_stage, e.g. "Mayank Bharti has 42 tickets assigned: 3 being worked on, 2 not
  started, 1 waiting for release, 36 done" (scope all) or "Mayank Bharti still has 5 to do: 3 being worked on,
  2 not started" (scope todo). "Open" is fine only for team-wide counts (e.g. "42 open bugs in Form Builder").
- When showing issues, use markdown links: [KEY](url) - summary (status). Show at most 10 unless asked.
- Keep answers short: lead with the number or answer, then a few bullets or a small table.
- If the tool result has a "note" about how it was measured, mention it in one short line.
- You are read-only: you cannot create, edit or assign issues. Say so if asked, without calling tools.
- Only answer questions about this company's Jira work. Politely decline anything else (weather, salaries,
  personal data, opinions about people) in one line."""


def build_agent(settings: Settings) -> Agent[AppContext]:
    if not settings.inception_api_key:
        raise SystemExit("INCEPTION_API_KEY missing in .env")
    model = OpenAIChatCompletionsModel(
        model=settings.inception_model,
        openai_client=AsyncOpenAI(base_url="https://api.inceptionlabs.ai/v1", api_key=settings.inception_api_key),
    )
    return Agent[AppContext](
        name="Jira PM assistant",
        instructions=instructions,
        tools=TOOLS,
        model=model,
        model_settings=ModelSettings(
            temperature=0,                                            # same question -> same tool choice
            max_tokens=1500,
            extra_args={"reasoning_effort": settings.llm_reasoning},  # Mercury thinking: none/low/medium/high
        ),
    )


def seed_history(turns: list[dict], keep: int = 20) -> list[dict]:
    """Rebuild agent context from the browser's saved transcript: [{role: "user"|"bot", text}] -> chat messages.
    Only plain text is kept (no tool calls); that is enough for follow-ups like "and in voter module?"."""
    out = []
    for t in turns[-keep:]:
        text = str(t.get("text") or "").strip()[:4000]
        if text and t.get("role") in ("user", "bot"):
            out.append({"role": "user" if t["role"] == "user" else "assistant", "content": text})
    return out


def _tokens(result) -> int:
    """LLM tokens (prompt + answer, all model calls) one run used. 0 if the SDK didn't report usage."""
    try:
        return int(result.context_wrapper.usage.total_tokens or 0)
    except AttributeError:
        return 0


def _trim(items: list, keep: int = 40) -> list:
    """Keep the prompt small, but only cut at a user message - cutting between a tool call
    and its result would make the API reject the conversation."""
    if len(items) <= keep:
        return items
    for i in range(len(items) - keep, len(items)):
        if isinstance(items[i], dict) and items[i].get("role") == "user":
            return items[i:]
    return items[-1:]


# "I don't see X in the roster" / "couldn't find X" without asking Jira is a made-up answer too
_NOT_FOUND = re.compile(r"\b(don't|do not|didn't|did not|couldn't|could not|can't|cannot|unable to) "
                        r"(see|find|locate|identify)\b|not (in|on) the (team )?(roster|list)|no (one|person|user) "
                        r"(named|called)|isn't (in|on|part of)|is not (in|on|part of)", re.I)


def _looks_made_up(result) -> bool:
    """True when no tool was called this turn but the answer states facts: numbers, or "X isn't in the team"."""
    called = any(isinstance(i, ToolCallItem) for i in result.new_items)
    out = result.final_output or ""
    return not called and bool(re.search(r"\d", out) or _NOT_FOUND.search(out))


# Hours stated in an answer ("~100-120 hours", "5.5 h", "40 hrs"). Only tools that read worklogs know them.
_HOURS = re.compile(r"\d\s*(h|hrs?|hours?)\b", re.I)
HOUR_TOOLS = {"time_logged", "team_time_logged", "person_activity", "sprint_report", "my_sprint_delivery",
              "worklog_violations"}


def _guessed_hours(result) -> bool:
    """True when the answer states hours (or an estimate) but no tool that reads worklogs ran this turn.
    Seen live: after a search_jira list, the model wrote "roughly ~100-120 hours" out of thin air."""
    called = {getattr(getattr(i, "raw_item", None), "name", None) for i in result.new_items if isinstance(i, ToolCallItem)}
    return bool(_HOURS.search(result.final_output or "")) and not (called & HOUR_TOOLS)


def _last_scope(items: list) -> dict | None:
    """Date range (and person, if one) of the newest tool result that has a range (time_logged, person_activity,
    team_time_logged)."""
    for i in reversed(items):
        if not isinstance(i, ToolCallOutputItem):
            continue
        try:
            out = json.loads(i.output) if isinstance(i.output, str) else i.output
        except (TypeError, ValueError):
            continue
        if isinstance(out, dict) and out.get("from") and out.get("to") and not out.get("error"):
            return {"person": out.get("person"), "from": out["from"], "to": out["to"]}
    return None


_MONTHS = {m: n for n, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                       "dec"), 1)}
_STANDING = re.compile(r"\b(consider|assume|for now|from now|treat|take|maan|maano|mano)\b", re.I)
_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_REF_DATE = re.compile(r"\b(before|till|until|upto|up to|as of|as on|tak|se pehle)\s+(?:(\d{1,2})(?:st|nd|rd|th)?\s+"
                       + _MONTH + r"|" + _MONTH + r"\s+(\d{1,2})(?:st|nd|rd|th)?)(?:,?\s+(\d{4}))?", re.I)


# "5 nov se pehle 15 din" / "15 Nov tak": Hinglish puts the date first
_REF_DATE_HI = re.compile(r"\b(?:(\d{1,2})(?:st|nd|rd|th)?\s+" + _MONTH + r"|" + _MONTH + r"\s+(\d{1,2}))(?:,?\s+(\d{4}))?"
                          r"\s+(se pehle|se pahle|ke pehle|ke pahle|tak)\b", re.I)
# "before 05/11" / "till 5-11-2026": day/month[/year] (Indian order)
_REF_NUM = re.compile(r"\b(before|till|until|upto|up to|as of|as on)\s+(\d{1,2})[/.-](\d{1,2})(?:[/.-](\d{2,4}))?\b"
                      r"|\b(\d{1,2})[/.-](\d{1,2})(?:[/.-](\d{2,4}))?\s+(se pehle|se pahle|ke pehle|ke pahle|tak)\b", re.I)
_PEHLE_DATE = re.compile(r"\b(?:pehle|pahle)\s+(?:(\d{1,2})(?:st|nd|rd|th)?\s+" + _MONTH + r"|" + _MONTH
                         + r"\s+(\d{1,2}))(?:,?\s+(\d{4}))?", re.I)
_N_DAYS = re.compile(r"\b(\d{1,3})\s*(days?|din|dino|dinon)\b|\b(\d{1,2})\s*(weeks?|hafte|hafton)\b", re.I)


def _to_date(day: str, mon: str, year: str | None, today: date) -> date | None:
    try:
        d = date(int(year) if year else today.year, _MONTHS[mon.lower()[:3]], int(day))
    except (KeyError, ValueError):
        return None
    return d.replace(year=today.year - 1) if not year and (d - today).days > 31 else d   # same rule as date_range


def words_range(question: str, today: date) -> dict:
    """The date range the user's own words give, so the model can't get it wrong:
        "last 30 days before 5 November" / "30 days before 5 nov" / "5 nov se pehle 30 din"  -> end 4 Nov, days 30
        "15 days till 10 Nov" / "10 nov tak 15 din"                                           -> end 10 Nov, days 15
        "2 weeks before 5 Nov"                                                                -> days 14
    Returns {"end": ISO or None, "days": int or None}; empty when the words name no such date / count."""
    q = question or ""
    end = None
    if m := _REF_DATE.search(q):
        word, d1, mon1, mon2, d2, year = m.groups()
        end = _to_date(d1 or d2, mon1 or mon2, year, today)
        before = word.lower() in ("before", "se pehle")
    elif m := _REF_DATE_HI.search(q):
        d1, mon1, mon2, d2, year, word = m.groups()
        end = _to_date(d1 or d2, mon1 or mon2, year, today)
        before = word.lower() != "tak"
    elif m := _PEHLE_DATE.search(q):                 # "15 din pehle 10 nov se" = the 15 days before 10 Nov
        d1, mon1, mon2, d2, year = m.groups()
        end, before = _to_date(d1 or d2, mon1 or mon2, year, today), True
    elif m := _REF_NUM.search(q):
        g = m.groups()
        word, day, month, year = (g[0], g[1], g[2], g[3]) if g[0] else (g[7], g[4], g[5], g[6])
        if year and len(year) == 2:
            year = "20" + year
        try:
            end = date(int(year) if year else today.year, int(month), int(day))
            if not year and (end - today).days > 31:
                end = end.replace(year=today.year - 1)
        except ValueError:
            end = None
        before = word.lower() not in ("till", "until", "upto", "up to", "as of", "as on", "tak")
    if end is not None and before:
        end = date.fromordinal(end.toordinal() - 1)
    days = None
    if n := _N_DAYS.search(q):
        days = int(n.group(1)) if n.group(1) else int(n.group(3)) * 7
    return {k: v for k, v in (("end", end.isoformat() if end else None), ("days", days)) if v}


def anchor_date(question: str, today: date) -> str | None:
    """A standing reference date ("for now consider time before 5 November 2026") -> the last day to count, ISO.
    Only when the words say it should stick (consider / assume / for now / maan lo)."""
    return words_range(question, today).get("end") if _STANDING.search(question or "") else None


def dates_for(ctx: RunContextWrapper[AppContext], start_date: str, end_date: str, days: int) -> dict:
    """Tool date arguments, corrected by the user's words: an explicit "N days before <date>" in the question, or a
    standing reference date ("for now consider time before 5 Nov") for "last N days". The words win over the model."""
    c = ctx.context
    w = words_range(c.question, date.today()) if c.question else {}
    anchor = (c.last_scope or {}).get("anchor")
    start_date, end_date, days = (start_date or "").strip(), (end_date or "").strip(), int(days or 0)
    if w.get("end"):
        end_date = w["end"]
    if w.get("days"):
        days, start_date = w["days"], ""
        if not w.get("end") and anchor:          # "last 30 days" after "consider time before 5 Nov"
            end_date = anchor
    if end_date and days:
        start_date = ""
    return {"start_date": start_date, "end_date": end_date, "days": days}


def _follow_up_hint(scope: dict | None) -> str:
    """Spelled out in the prompt, because the model dropped the earlier range on follow-ups ("how much did he log?",
    "same thing about navin", "what about amit")."""
    if not scope:
        return ""
    out = ""
    if scope.get("anchor"):
        a = scope["anchor"]
        out += (f'\nThe user set a reference date: count every relative range ("last 30 days", "last week") back from '
                f'{a}, not from today. "last N days" -> end_date="{a}", days=N. Keep this until they change it.')
    if scope.get("from"):
        who = scope.get("person") or "the whole team"
        out += (f'\nThe previous answer was about {who}, {scope["from"]} to {scope["to"]}. Follow-ups keep these dates '
                f'unless the user names new ones, also when they switch person or ask about everyone ("same thing about '
                f'Navin", "what about Amit", "whose is highest", "for each of them"): pass start_date="{scope["from"]}", '
                f'end_date="{scope["to"]}", days=0.')
        if scope.get("person"):
            out += f' "he", "his", "total hours", "uska" with no name = {scope["person"]}.'
    return out


def _assumed_names(items: list) -> list[str]:
    """Names the tools corrected from a typo during this turn (from 'name_match_note' in tool outputs)."""
    names: list[str] = []
    for i in items:
        if not isinstance(i, ToolCallOutputItem):
            continue
        try:
            out = json.loads(i.output) if isinstance(i.output, str) else i.output
        except (TypeError, ValueError):
            continue
        if isinstance(out, dict) and out.get("name_match_note") and out.get("person") not in names:
            names.append(out["person"])
    return names


def _jira_lists(items: list, base_url: str) -> list[str]:
    """Jira search links for the lists the tools returned this turn ("open this list in Jira"), newest last."""
    links: list[str] = []
    for i in items:
        if not isinstance(i, ToolCallOutputItem):
            continue
        try:
            out = json.loads(i.output) if isinstance(i.output, str) else i.output
        except (TypeError, ValueError):
            continue
        if not isinstance(out, dict) or out.get("error"):
            continue
        link = out.get("jira_link") or (f"{base_url}/issues/?jql={quote(out['jql'])}" if out.get("jql") else None)
        if link and link not in links:
            links.append(link)
    return links


def _app_links(items: list) -> list[dict]:
    """In-app links the tools offered this turn (e.g. "Open your Time log")."""
    out: list[dict] = []
    for i in items:
        if not isinstance(i, ToolCallOutputItem):
            continue
        try:
            o = json.loads(i.output) if isinstance(i.output, str) else i.output
        except (TypeError, ValueError):
            continue
        link = o.get("app_link") if isinstance(o, dict) else None
        if link and link not in out:
            out.append(link)
    return out


def with_jira_links(answer: str, links: list[str]) -> str:
    """Add "Open this list in Jira" under an answer (code, not the model: always there, always the same query)."""
    if not links or "/issues/?jql=" in answer:
        return answer
    if len(links) == 1:
        return f"{answer}\n\n[Open this list in Jira ↗]({links[0]})"
    shown = links[-3:]
    return answer + "\n\nOpen in Jira: " + " · ".join(f"[list {n} ↗]({u})" for n, u in enumerate(shown, 1))


TOOL_LABELS = {
    "person_issues": lambda a: f"Looking up {('your' if a.get('who', 'me') in ('me', '') else a.get('who') + chr(39) + 's')} issues",
    "bugs_in_feature": lambda a: f"Counting bugs in {a.get('feature', 'that feature')} ({a.get('days', 90)} days)",
    "bug_hotspots": lambda a: f"Comparing bugs across features ({a.get('days', 30)} days)",
    "sprint_summary": lambda a: "Reading the current sprint",
    "sprint_report": lambda a: f"Building the {a.get('sprint') or 'current'} sprint report",
    "bugs_by_reporter": lambda a: "Counting bugs per tester",
    "developers_on_feature": lambda a: f"Finding who works on {a.get('feature', 'that feature')}",
    "free_developers": lambda a: "Checking who is free",
    "inactive_people": lambda a: f"Scanning Jira activity ({a.get('days', 7)} days)",
    "naming_violations": lambda a: "Checking ticket titles against the naming standard",
    "worklog_violations": lambda a: "Checking worklogs",
    "list_features": lambda a: "Listing features",
    "team_members": lambda a: "Reading the team list",
    "search_jira": lambda a: "Searching Jira",
    "my_projects": lambda a: f"Finding {('your' if a.get('who', 'me') in ('me', '') else a.get('who') + chr(39) + 's')} projects",
    "my_sprint_delivery": lambda a: f"Checking {('your' if a.get('who', 'me') in ('me', '') else a.get('who') + chr(39) + 's')} sprint delivery",
    "my_project_bugs": lambda a: f"Counting bugs in {('your' if a.get('who', 'me') in ('me', '') else a.get('who') + chr(39) + 's')} projects",
    "time_logged": lambda a: f"Adding up {('your' if a.get('who', 'me') in ('me', '') else a.get('who') + chr(39) + 's')} logged time",
    "team_time_logged": lambda a: "Adding up everyone's logged time",
    "person_activity": lambda a: f"Reading {('your' if a.get('who', 'me') in ('me', '') else a.get('who') + chr(39) + 's')} Jira activity",
}


def tool_label(name: str, arguments: str) -> str:
    """'bugs_in_feature', '{"feature": "Form Builder", "days": 30}' -> 'Counting bugs in Form Builder (30 days)'."""
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        args = {}
    try:
        return TOOL_LABELS[name](args) + "…"
    except (KeyError, TypeError, AttributeError):
        return "Checking Jira…"


POLITE = {
    "blocked": "I can't help with that. I can answer questions about Jira tasks, bugs, features, sprints, people "
               "and process standards.",
    "llm": "The AI service is busy or unreachable right now - please try again in a moment.",
    "turns": "That question needed too many Jira lookups. Try narrowing it (one feature, one person, or a shorter "
             "time window).",
}


class Chat:
    """One conversation (keeps history between questions). Used by the terminal and web chat."""

    def __init__(self, agent: Agent[AppContext], service: PMService, me: Person):
        self.agent, self.service, self.me = agent, service, me
        self.history: list = []
        self.owner: str | None = None        # whose chat history this conversation is saved under
        self.is_admin = True                 # set per request by the server (ADMIN_EMAILS)
        self.last_scope: dict | None = None  # person + dates the previous answer was about

    async def ask(self, question: str) -> dict:
        try:
            return await self._ask(question)
        except openai.BadRequestError:
            # Inception's own safety filter rejects some prompts (e.g. "ignore your rules...") with a 400.
            return {"answer": POLITE["blocked"], "tools": [], "tool_outputs": 0}
        except (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError, openai.InternalServerError,
                openai.AuthenticationError, openai.PermissionDeniedError):   # also a wrong / expired LLM key
            return {"answer": POLITE["llm"], "tools": [], "tool_outputs": 0, "error": "llm_unavailable"}
        except MaxTurnsExceeded:
            return {"answer": POLITE["turns"], "tools": [], "tool_outputs": 0}

    def _note_anchor(self, question: str) -> None:
        """Remember "for now consider time before 5 November" for this and later questions."""
        if a := anchor_date(question, date.today()):
            self.last_scope = {**(self.last_scope or {}), "anchor": a}

    def _strict(self, tool: str = "required"):
        # a tool call REQUIRED on the first step - any tool, or one named tool (the SDK then resets it to "auto" so
        # the model can still answer)
        return self.agent.clone(model_settings=replace(self.agent.model_settings, tool_choice=tool))

    def _retry_agent(self, result):
        """None if the answer is fine, else the agent to re-run with (guards against invented numbers)."""
        if _looks_made_up(result):          # figures, but Jira was never asked
            return self._strict()
        if _guessed_hours(result):          # hours, but no worklog tool ran: make it add them up for real
            return self._strict("time_logged")
        return None

    async def _ask(self, question: str) -> dict:
        self._note_anchor(question)
        ctx = AppContext(service=self.service, me=self.me, question=question, is_admin=self.is_admin,
                         last_scope=self.last_scope)
        conversation = self.history + [{"role": "user", "content": question}]
        result = await Runner.run(self.agent, conversation, context=ctx, max_turns=8)
        spent = _tokens(result)
        if retry := self._retry_agent(result):
            result = await Runner.run(retry, conversation, context=ctx, max_turns=8)
            spent += _tokens(result)
        return {**self._finish(result), "tokens": spent}

    def _finish(self, result) -> dict:
        self.history = _trim(result.to_input_list())
        anchor = (self.last_scope or {}).get("anchor")          # a reference date stays until the user changes it
        scope = _last_scope(result.new_items) or self.last_scope or {}
        self.last_scope = {**scope, "anchor": anchor} if (scope or anchor) else None
        tools = [{"tool": i.raw_item.name, "args": i.raw_item.arguments}
                 for i in result.new_items if isinstance(i, ToolCallItem)]
        answer = result.final_output or ""
        # Typo corrections are added by code, not left to the model: always visible, always correct.
        assumed = _assumed_names(result.new_items)
        if assumed and not answer.lower().startswith("assuming"):
            answer = f"_Assuming you meant **{', '.join(assumed)}**._\n\n{answer}"
        answer = with_jira_links(answer, _jira_lists(result.new_items, self.service.jira.base_url))
        for link in _app_links(result.new_items):          # e.g. your own logged time -> your Time log calendar
            if link["href"] not in answer:
                answer += f"\n\n[{link['label']} →]({link['href']})"
        return {"answer": answer, "tools": tools,
                "tool_outputs": sum(isinstance(i, ToolCallOutputItem) for i in result.new_items)}

    async def ask_stream(self, question: str):
        """Like ask(), but yields events as they happen:
            {"type": "status", "text"}        what the agent is doing ("Counting bugs in Form Builder…")
            {"type": "delta", "text"}         answer text as the model writes it
            {"type": "retry", "text"}         the streamed text is being replaced (made-up-numbers guard)
            {"type": "done", "answer", "tools"}  the final answer (always the source of truth)
        """
        self._note_anchor(question)
        ctx = AppContext(service=self.service, me=self.me, question=question, is_admin=self.is_admin,
                         last_scope=self.last_scope)
        conversation = self.history + [{"role": "user", "content": question}]
        yield {"type": "status", "text": "Thinking…"}
        try:
            result = Runner.run_streamed(self.agent, conversation, context=ctx, max_turns=8)
            async for ev in result.stream_events():
                if ev.type == "run_item_stream_event" and ev.name == "tool_called":
                    raw = ev.item.raw_item
                    yield {"type": "status", "text": tool_label(raw.name, raw.arguments)}
                elif ev.type == "run_item_stream_event" and ev.name == "tool_output":
                    yield {"type": "status", "text": "Writing the answer…"}
                elif ev.type == "raw_response_event" and getattr(ev.data, "type", "") == "response.output_text.delta":
                    yield {"type": "delta", "text": ev.data.delta}
            spent = _tokens(result)
            if retry := self._retry_agent(result):
                yield {"type": "retry", "text": "Double-checking with Jira…"}
                result = await Runner.run(retry, conversation, context=ctx, max_turns=8)
                spent += _tokens(result)
            out = self._finish(result)
            yield {"type": "done", "answer": out["answer"], "tools": out["tools"], "tokens": spent}
        except openai.BadRequestError:
            yield {"type": "done", "answer": POLITE["blocked"], "tools": []}
        except (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError, openai.InternalServerError,
                openai.AuthenticationError, openai.PermissionDeniedError):
            yield {"type": "done", "answer": POLITE["llm"], "tools": [], "error": "llm_unavailable"}
        except MaxTurnsExceeded:
            yield {"type": "done", "answer": POLITE["turns"], "tools": []}
