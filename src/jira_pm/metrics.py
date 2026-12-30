"""The answers. Plain Python + Jira - no LLM here.

Every function returns a plain dict (JSON-friendly). The same functions are used by:
  - step1 (prints tables, no LLM)  -> proves the numbers are right
  - the agent (as tools)           -> the LLM only chooses WHICH function and words the answer

How this company uses Jira (found by looking at our Jira site, Nov 2026):
  - A FEATURE is a Jira COMPONENT ("Form Builder", "Voter Module User Portal", ...).
    Projects are bigger modules (FB, VO, WEB...). We fall back to a project if no component matches.
  - Epics are quarterly initiatives: "[Q4 FY26] Enable Admins to Import and Export Forms".
  - Real sprints live in the Sprint field ("Q4 FY26 - Sprint 4"). Week labels exist but are messy.
  - Workflow: To Do -> In Progress -> In Review -> Ready to merge -> Deployed on Staging
              -> In QA -> Ready to deploy -> Released   (+ On Hold, Ideation)
"""

import difflib
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import re
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from .config import Settings
from .jira_client import Jira, JiraError, is_human, jql_quote, parse_time
from .naming import RULE_LABELS, WORKLOG_LABELS, check_title, check_worklog, is_compliant
from .sprints import SprintMixin, classify, closed_before, delivered_pct, sprint_window
from .roster import CLEAR_WINNER_GAP, DEV_ROLES, MATCH_THRESHOLD, Person, Roster, load_roster, name_score

MAX_LIST = 25          # never hand the LLM more than this many issues in one list
DASHBOARD_PARTS = ("sprint_overview", "bug_overview", "naming:", "worklogs:", "naming_checked:", "worklogs_checked:",
                   "free_developers", "inactive:")
CACHE_SECONDS = 3600
# A person's own views ("Me", their sprints, projects, time). Short, because people expect their own status changes to
# show up; the change watcher (server.py) also clears them as soon as Jira reports a change to one of their tickets.
PERSONAL_CACHE_SECONDS = 60
PERSONAL_PARTS = ("profile:", "my_sprint_issues:", "my_sprints:", "my_projects:", "timelog:", "activity:")
# "What does X have to do?" = everything assigned that hasn't reached staging or release yet.
ISSUE_TYPE_ALIASES = {"bug": "Bug", "bugs": "Bug", "defect": "Bug", "defects": "Bug",
                      "subtask": "Sub-task", "sub-task": "Sub-task", "subtasks": "Sub-task", "sub-tasks": "Sub-task",
                      # "stories / tickets / tasks / work" mean EVERYTHING assigned, not one Jira type
                      "story": "", "stories": "", "ticket": "", "tickets": "", "task": "", "tasks": "", "work": "",
                      "all": "", "any": ""}
TODO_EXCLUDED = ("Deployed on Staging",)          # plus every Done-category status (Released, Done)
SCOPE_WORDS = {                                   # how person_issues results should be described, per scope
    "all": (" (every status, including finished ones). Lead with this TOTAL, then the count per stage, "
            "then the list"),
    "todo": ", still to do (everything not yet Deployed on Staging or Released)",
    "open": ", not finished yet",
    "active": ", being worked on right now",
}
AVAILABILITY_ROLES = (*DEV_ROLES, "qa")   # "who is free": developers and QA (their assigned stories are their work)
SAFE_EMAIL = re.compile(r"[a-z0-9._%+'-]+@[a-z0-9.-]+\.[a-z]{2,}")   # what we put inside a JQL string

# Order statuses roughly by workflow position, so lists read naturally.
STATUS_ORDER = ["In Progress", "In Review", "Ready to merge", "Deployed on Staging", "In QA",
                "Ready to deploy", "To Do", "On Hold", "Ideation", "Released", "Done"]
PRIORITY_ORDER = ["Highest", "High", "Medium", "Low", "Lowest"]

ISSUE_FIELDS = ["summary", "status", "issuetype", "priority", "assignee", "reporter",
                "components", "parent", "created", "updated", "resolutiondate", "resolution", "project"]


WORKFLOW = ["To Do", "In Progress", "In Review", "Ready to merge", "Deployed on Staging",
            "In QA", "Ready to deploy", "On Hold"]
FIXED_UNRELEASED = {"Ready to deploy", "Deployed on Staging"}
NOT_A_BUG = {"invalid", "duplicate", "won't do", "won't fix", "cannot reproduce", "rejected", "cancelled", "not a bug", "declined"}


def bug_state(issue: dict) -> str:
    """open | fixed_unreleased | fixed | invalid  - what a PM actually wants to know about a bug."""
    f = issue["fields"]
    status = f["status"]["name"]
    if f["status"]["statusCategory"]["key"] == "done":
        resolution = ((f.get("resolution") or {}).get("name") or "").lower()
        return "invalid" if status.lower() in NOT_A_BUG or resolution in NOT_A_BUG else "fixed"
    return "fixed_unreleased" if status in FIXED_UNRELEASED else "open"


_STATUS_CATEGORY_FIXES = {"inprogress": '"In Progress"', "in_progress": '"In Progress"', "indeterminate": '"In Progress"',
                          "todo": '"To Do"', "to_do": '"To Do"', "new": '"To Do"', "complete": '"Done"'}


def fix_jql(jql: str) -> str:
    """Repair JQL slips that Jira silently answers with 0 results, e.g. statusCategory = InProgress."""
    def repl(m: "re.Match[str]") -> str:
        value = m.group(2).strip('"\'')
        fixed = _STATUS_CATEGORY_FIXES.get(value.lower().replace(" ", ""), None)
        return f"statusCategory {m.group(1)} {fixed}" if fixed else m.group(0)
    return re.sub(r"statusCategory\s*(=|!=)\s*(\"[^\"]*\"|'[^']*'|\w+)", repl, jql, flags=re.I)


GENERIC_FEATURE_WORDS = {"module", "feature", "features", "component", "section", "page", "area", "screen", "flow"}


def _feature_core(name: str) -> str:
    """'payments module' -> 'payments';  'Voter Module User Portal' -> 'voter user portal'."""
    return " ".join(w for w in name.split() if w not in GENERIC_FEATURE_WORDS)


def adf_text(node) -> str:
    """Plain text from Atlassian Document Format (how Jira v3 stores comments / worklog notes)."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return " ".join(adf_text(n) for n in node)
    return (node.get("text") or "") + " " + adf_text(node.get("content"))


def _rank(value: str, order: list[str]) -> int:
    return order.index(value) if value in order else len(order)


class BoundedCache(dict):
    """The service's cache of Jira reads: {key: (stored_at, value)}. Bounded, so a server that runs for weeks can't
    grow without limit (it once reached 800 MB on a 1 GB VM): entries older than MAX_AGE are dropped, and past
    MAX_ENTRIES the oldest go first. Only copies of Jira data live here; nothing that isn't in Jira or the database.
    JS comparison: like an LRU Map with a TTL (lru-cache's max + ttl)."""

    MAX_ENTRIES = 300
    MAX_AGE = 6 * 3600

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()

    def __setitem__(self, key, item):
        with self._lock:
            super().__setitem__(key, item)
            now = time.time()
            snapshot = list(self.items())                      # one atomic copy; other threads may write meanwhile
            for k, (stored, _) in snapshot:
                if now - stored > self.MAX_AGE:
                    super().pop(k, None)
            if len(self) > self.MAX_ENTRIES:
                for k, _ in sorted(snapshot, key=lambda kv: kv[1][0])[: len(self) - self.MAX_ENTRIES]:
                    super().pop(k, None)


class PMService(SprintMixin):
    def __init__(self, jira: Jira, settings: Settings):
        self.jira = jira
        self.settings = settings
        self._cache: BoundedCache = BoundedCache()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "PMService":
        s = settings or Settings.from_env()
        if s.demo:
            from .demo.client import DemoJira
            from .demo.world import ROLES_FILE_NOTE
            from .roster import Person as RosterPerson, write_roster
            jira = DemoJira()
            s.roster_path.parent.mkdir(parents=True, exist_ok=True)
            write_roster([RosterPerson(u.account_id, u.name, u.role, email=u.email) for u in jira.world.users.values()],
                         s.roster_path)
            s.roster_path.write_text(ROLES_FILE_NOTE + s.roster_path.read_text())
            return cls(jira, s)
        return cls(Jira(s.jira_base_url, s.jira_email, s.jira_api_token), s)

    # ------------------------------------------------------------------ helpers
    def _cached(self, key: str, fn, seconds: int = CACHE_SECONDS):
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < seconds:
            return hit[1]
        value = fn()
        self._cache[key] = (time.time(), value)
        return value

    def forget_people(self, account_ids) -> int:
        """Drop the cached personal views of these people, so the next request reads Jira again. Returns how many."""
        ids = {a for a in account_ids if a}
        if not ids:
            return 0
        gone = [k for k in list(self._cache) if k.startswith(PERSONAL_PARTS) and any(a in k for a in ids)]
        for k in gone:
            self._cache.pop(k, None)
        return len(gone)

    def recent_changes(self, minutes: int) -> list[dict]:
        """Tickets changed in the last `minutes` minutes, each with everyone whose view it can change:
        assignee, reporter, creator, whoever made the change, and the previous / new assignee of a reassignment
        (FB-658 moved to In Review AND to another person: the old assignee's "Me" must drop it too)."""
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=minutes)
        issues = self.jira.search(f"updated >= -{int(minutes)}m ORDER BY updated DESC",
                                  ["assignee", "reporter", "creator", "updated"], expand="changelog", limit=200)
        out = []
        for i in issues:
            f = i["fields"]
            people = {(f.get(k) or {}).get("accountId") for k in ("assignee", "reporter", "creator")}
            cl = i.get("changelog") or {}
            histories = cl.get("histories", [])
            if cl.get("total", 0) > len(histories):          # the search embeds the OLDEST entries: fetch the newest
                histories = self.jira.changelog_tail(i["key"], cl["total"], size=20)
            for h in histories:
                t = parse_time(h.get("created"))
                if not t or t < cutoff:
                    continue
                people.add((h.get("author") or {}).get("accountId"))
                for it in h.get("items", []):
                    if it.get("field") == "assignee":
                        people.update((it.get("from"), it.get("to")))
            out.append({"key": i["key"], "updated": f.get("updated"), "people": sorted(p for p in people if p)})
        return out

    def roster(self) -> Roster:
        return self._cached("roster", lambda: load_roster(self.jira, self.settings.roster_path))

    def me(self) -> Person:
        """The owner of the API token."""
        def load():
            u = self.jira.myself()
            return self.roster().by_id().get(u["accountId"]) or Person(u["accountId"], u["displayName"])
        return self._cached("me", load)

    def _status_list(self) -> str:
        return ", ".join(jql_quote(s) for s in self.settings.active_statuses)

    def slim(self, issue: dict) -> dict:
        """Shrink a Jira issue to what a human (or the LLM) needs."""
        f = issue["fields"]
        parent = f.get("parent") or {}
        parent_f = parent.get("fields") or {}
        out = {
            "key": issue["key"],
            "summary": f.get("summary"),
            "type": (f.get("issuetype") or {}).get("name"),
            "status": (f.get("status") or {}).get("name"),
            "priority": (f.get("priority") or {}).get("name"),
            "assignee": (f.get("assignee") or {}).get("displayName", "Unassigned"),
            "components": [c["name"] for c in f.get("components") or []],
            "updated": (f.get("updated") or "")[:10],
            "url": self.jira.browse_url(issue["key"]),
        }
        if (parent_f.get("issuetype") or {}).get("name") == "Epic":
            out["epic"] = f"{parent['key']} {parent_f.get('summary', '')}"
        return out

    def _sorted_slim(self, issues: list[dict]) -> list[dict]:
        rows = [self.slim(i) for i in issues]
        rows.sort(key=lambda r: (_rank(r["status"], STATUS_ORDER), _rank(r["priority"], PRIORITY_ORDER)))
        return rows[:MAX_LIST]

    # ------------------------------------------------------------------ resolving names
    def person_by_email(self, email: str) -> Person:
        """The Jira person behind a signed-in email (cached an hour). If Jira has no match, a placeholder
        Person("email:<address>") is returned so "my ..." questions explain the problem instead of guessing."""
        email = email.strip().lower()

        def load():
            # 1) team.yaml email  2) the token owner's own email  3) JQL by email  4) Jira user search (needs "Browse users")
            listed = self.roster().by_email(email)
            if listed:
                return listed
            try:
                owner = self.jira.myself()
                if (owner.get("emailAddress") or "").lower() == email:
                    return self.me()
            except JiraError:
                pass
            # JQL accepts an email for user fields, even without "Browse users": the assignee (or reporter) of an
            # issue found by `assignee = "<email>"` IS that person. An unknown email is a JQL error -> no match.
            if SAFE_EMAIL.fullmatch(email):
                for fld in ("assignee", "reporter"):
                    try:
                        hits = self.jira.search(f"{fld} = {jql_quote(email)} ORDER BY updated DESC", [fld], limit=1, page_size=1)
                    except JiraError:
                        break                                   # Jira doesn't know this email at all
                    user = (hits[0]["fields"].get(fld) or {}) if hits else {}
                    shown = (user.get("emailAddress") or "").lower()
                    if user.get("accountId") and (not shown or shown == email):
                        return self.roster().by_id().get(user["accountId"]) or Person(user["accountId"], user.get("displayName") or email)
            try:
                users = [u for u in self.jira.get("/rest/api/3/user/search", query=email, maxResults=10) if is_human(u)]
            except JiraError:
                users = []
            exact = [u for u in users if (u.get("emailAddress") or "").lower() == email]
            pick = exact[0] if exact else (users[0] if len(users) == 1 else None)
            if not pick:
                return Person(f"email:{email}", email)
            return self.roster().by_id().get(pick["accountId"]) or Person(pick["accountId"], pick["displayName"])
        return self._cached(f"person_by_email:{email}", load, 3600)

    def resolve_person(self, who: str | None, me: Person | None = None) -> Person:
        return self.match_person(who, me)[0]

    def match_person(self, who: str | None, me: Person | None = None) -> tuple[Person, str | None]:
        """Find a person from what the user typed. Typo-tolerant.

        Returns (person, note). `note` is set when we corrected a typo, so the answer can say
        "I assumed you meant Arjun Malhotra". Raises LookupError if nobody or several people fit.
        """
        if not who or who.strip().lower() in ("me", "myself", "i", "mine", "my"):
            person = me or self.me()
            if person.account_id.startswith("email:"):          # signed in, but no Jira account matched
                raise LookupError(f"I couldn't find a Jira account for {person.name}, so I can't look up 'my' work. "
                                  "Ask your Jira admin, or ask about someone by name.")
            return person, None
        roster = self.roster()
        hits = roster.ranked(who)
        if not hits:
            # Not on the roster: ask Jira (prefix search), then rank its answers the same way.
            users = self.jira.find_users(who) or self.jira.find_users(who.split()[0])
            hits = sorted(((roster.by_id().get(u["accountId"]) or Person(u["accountId"], u["displayName"]),
                            name_score(who, u["displayName"])) for u in users), key=lambda x: -x[1])
            hits = [h for h in hits if h[1] >= MATCH_THRESHOLD]
        if not hits:
            close = sorted(((p.name, name_score(who, p.name)) for p in roster.people), key=lambda x: -x[1])[:3]
            raise LookupError(f"No person matching '{who}'. Closest names: {', '.join(n for n, _ in close)}.")
        best, score = hits[0]
        tied = [p.name for p, s in hits if score - s < CLEAR_WINNER_GAP]
        if len(tied) > 1:
            raise LookupError(f"'{who}' could be several people: {', '.join(tied[:8])}. Which one?")
        note = None if score >= 0.95 else f"'{who}' isn't an exact name - assumed {best.name}."
        return best, note

    def features(self) -> list[dict]:
        """Every component in every project you can see: [{name, project, project_name}]."""
        def load():
            out = []
            for p in self.jira.projects():
                for c in self.jira.components(p["key"]):
                    out.append({"name": c["name"], "project": p["key"], "project_name": p["name"]})
            return out
        return self._cached("features", load)

    def resolve_feature(self, text: str) -> dict:
        """Turn 'form builder' / 'voter module' into a JQL clause.

        Returns {"clause": 'component in (...)', "matched": [...], "kind": "component"|"project"}.
        Several components can match ("voter module" -> User Portal, Admin Portal, Misc) - we use all.
        """
        t = " ".join(text.strip().lower().split())
        feats = self.features()
        names = sorted({f["name"] for f in feats})
        exact = [n for n in names if n.lower() == t]
        partial = [n for n in names if t in n.lower()]
        # Typos: compare the meaningful words only ("payments module" must NOT match "Event Module"
        # just because both end in "module"), and only accept close spellings.
        core = _feature_core(t)
        fuzzy = []
        if len(core) >= 3:
            scored = sorted(((difflib.SequenceMatcher(None, core, _feature_core(n.lower())).ratio(), n) for n in names),
                            reverse=True)
            fuzzy = [n for r, n in scored[:3] if r >= 0.8]
        matched = exact or partial or fuzzy
        if matched:
            return {"kind": "component", "matched": matched,
                    "clause": f"component in ({', '.join(jql_quote(n) for n in matched)})"}
        projects = {f["project"]: f["project_name"] for f in feats}
        for key, name in projects.items():
            if t in (key.lower(), name.lower()) or t in name.lower():
                return {"kind": "project", "matched": [f"{name} ({key})"], "clause": f"project = {key}"}
        suggestions = difflib.get_close_matches(text, names, n=5, cutoff=0.3)
        raise LookupError(f"No feature/component matches '{text}'. Closest: {', '.join(suggestions) or 'none'}. "
                          "Feature names are in English: if the user wrote it in Hindi or another script, retry "
                          "with the English name; otherwise use list_features. Do NOT answer with numbers until a "
                          "tool returns them.")

    # ------------------------------------------------------------------ 1. my / someone's work
    def person_issues(self, who: str | None = None, scope: str = "open",
                      relation: str = "assignee", me: Person | None = None, issue_type: str | None = None) -> dict:
        """Issues for a person.

        scope:    all (everything assigned, any status - "what is assigned to X")
                  | todo (still to do: not yet Deployed on Staging, not Released/Done - "what does X have to do")
                  | active (being worked on now: ACTIVE_STATUSES - "what is X working on")
                  | open (not finished) | sprint (in the current sprint) | done_recent (finished in the last 14 days)
        relation: assignee (work they do) | reporter (tickets they raised - typical for PMs)
        issue_type: only this Jira type, e.g. "Bug" ("bugs assigned to me"). Empty = every type ("what is assigned").
        """
        person, match_note = self.match_person(who, me)
        itype = ISSUE_TYPE_ALIASES.get((issue_type or "").strip().lower(), (issue_type or "").strip())
        who_clause = f"{'reporter' if relation == 'reporter' else 'assignee'} = {jql_quote(person.account_id)}"
        scope_clause = {
            "all": "",
            "todo": f"statusCategory != Done AND status not in ({', '.join(jql_quote(x) for x in TODO_EXCLUDED)})",
            "open": "statusCategory != Done",
            "active": f"status in ({self._status_list()})",
            "sprint": "sprint in openSprints()",
            "done_recent": "statusCategory = Done AND resolved >= -14d",
        }.get(scope)
        if scope_clause is None:
            raise ValueError("scope must be all, todo, active, open, sprint or done_recent")
        type_clause = f"issuetype = {jql_quote(itype)}" if itype else "issuetype != Epic"
        jql = " AND ".join(x for x in (who_clause, scope_clause, type_clause) if x) + " ORDER BY updated DESC"
        issues = self.jira.search(jql, ISSUE_FIELDS, limit=1000)
        # "open" in Jira means "not finished", but people read "open issue" as "nobody has it". Group a person's
        # unfinished tickets the way a human would describe them, and tell the LLM which words to use.
        active = set(self.settings.active_statuses)

        def group(i: dict) -> str:
            st = i["fields"]["status"]
            if st["statusCategory"]["key"] == "done":
                return "done"
            if st["name"] in active:
                return "being_worked_on"
            return "not_started" if st["statusCategory"]["key"] == "new" else "waiting_for_release"
        groups = Counter(group(i) for i in issues)
        holder = "created by" if relation == "reporter" else "assigned to"
        return {
            "person": person.name,
            "name_match_note": match_note,
            "relation": relation,
            "scope": scope,
            "total": len(issues),
            "issue_type": itype or "all types",
            "how_to_say_it": (f"These {len(issues)} {(itype.lower() + 's') if itype else 'tickets'} are {holder} {person.name}"
                              + SCOPE_WORDS.get(scope, "")
                              + ". Never call them 'open issues' (that sounds like nobody has them). Use by_stage."),
            "by_stage": {k: groups[k] for k in ("being_worked_on", "not_started", "waiting_for_release", "done") if groups[k]},
            "by_status": dict(Counter(self.slim(i)["status"] for i in issues).most_common()),
            "issues": self._sorted_slim(issues),
            "shown": min(len(issues), MAX_LIST),
            "jql": jql,
        }

    # ------------------------------------------------------------------ 2. bugs in a feature
    def feature_bugs(self, feature: str, days: int = 90) -> dict:
        """Bugs reported in a feature (component) during the last `days` days."""
        f = self.resolve_feature(feature)
        jql = f"issuetype = Bug AND {f['clause']} AND created >= -{days}d ORDER BY created DESC"
        issues = self.jira.search(jql, ISSUE_FIELDS + ["resolution"])
        rows = [self.slim(i) for i in issues]
        states = Counter(bug_state(i) for i in issues)
        open_issues = [i for i in issues if bug_state(i) == "open"]
        return {
            "feature": f["matched"],
            "days": days,
            "total_reported": len(rows),
            "still_open": states["open"],                      # needs work (To Do, In Progress, In QA, On Hold...)
            "fixed_not_released": states["fixed_unreleased"],  # Ready to deploy / Deployed on Staging
            "fixed_released": states["fixed"],
            "invalid": states["invalid"],                      # closed as Invalid / Duplicate / Won't Do: not real bugs
            "valid_bugs": len(rows) - states["invalid"],
            "by_status_all_reported": dict(Counter(r["status"] for r in rows).most_common()),
            "by_priority_all_reported": dict(Counter(r["priority"] for r in rows).most_common()),
            "by_priority_still_open": dict(Counter(self.slim(i)["priority"] for i in open_issues).most_common()),
            "by_component": dict(Counter(c for r in rows for c in r["components"]).most_common()),
            "by_assignee_all_reported": dict(Counter(r["assignee"] for r in rows).most_common(10)),
            "open_bugs": self._sorted_slim(open_issues),
            "jql": jql,
        }

    # ------------------------------------------------------------------ 3. who works on a feature
    def feature_developers(self, feature: str, days: int | None = None) -> dict:
        """People assigned to work in a feature.

        days=None -> the current open sprint(s). days=30 -> anything touched in the last 30 days.
        """
        f = self.resolve_feature(feature)
        window = "sprint in openSprints()" if not days else f"updated >= -{days}d"
        jql = f"{f['clause']} AND {window} AND issuetype != Epic AND assignee is not EMPTY"
        issues = self.jira.search(jql, ISSUE_FIELDS)
        roles = {p.account_id: p.role for p in self.roster().people}
        per: dict[str, dict] = {}
        active = set(self.settings.active_statuses)
        for i in issues:
            a = i["fields"]["assignee"]
            if not is_human(a):
                continue
            row = per.setdefault(a["accountId"], {"name": a["displayName"], "role": roles.get(a["accountId"], "unknown"),
                                                  "issues": 0, "active_now": 0, "done": 0, "types": Counter()})
            row["issues"] += 1
            row["types"][i["fields"]["issuetype"]["name"]] += 1
            status = i["fields"]["status"]
            if status["name"] in active:
                row["active_now"] += 1
            if status["statusCategory"]["key"] == "done":
                row["done"] += 1
        people = sorted(per.values(), key=lambda r: -r["issues"])
        for r in people:
            r["types"] = dict(r["types"])
        devs = [r for r in people if r["role"] in DEV_ROLES]
        return {
            "feature": f["matched"],
            "window": "current sprint" if not days else f"last {days} days",
            "people_count": len(people),
            "developer_count": len(devs),
            "people": people,
            "issues_considered": len(issues),
            "note": None if self.roster().source == "team.yaml"
                    else "Roles unknown (no team.yaml), so developer_count = everyone assigned.",
            "jql": jql,
        }

    # ------------------------------------------------------------------ 4. free developers
    def free_developers(self) -> dict:
        """Developers with NOTHING actively in progress right now.

        busy  = has an issue assigned in ACTIVE_STATUSES (In Progress / In Review / Ready to merge / In QA):
                a story in review or in QA is still the assignee's work
        free  = no active issue. Split into:
                 - 'free_with_queue': has To Do items in the open sprint (can pick something up)
                 - 'free_idle': nothing active, nothing queued -> really available
        Issues in Deployed on Staging / Ready to deploy don't make you busy: they're waiting for release.
        Developers AND QA people are counted (AVAILABILITY_ROLES).
        """
        roster = self.roster()
        devs = [p for p in roster.people if p.role in AVAILABILITY_ROLES]
        jql = (f"assignee is not EMPTY AND statusCategory != Done AND issuetype != Epic "
               f"AND (sprint in openSprints() OR status in ({self._status_list()}))")
        issues = self.jira.search(jql, ["assignee", "status", "summary"])
        active_names = set(self.settings.active_statuses)
        work: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"active": [], "queued": [], "waiting": []})
        for i in issues:
            a = i["fields"]["assignee"]
            if not is_human(a):
                continue
            st = i["fields"]["status"]
            bucket = ("active" if st["name"] in active_names
                      else "queued" if st["statusCategory"]["key"] == "new"
                      else "waiting")
            work[a["accountId"]][bucket].append(f"{i['key']} ({st['name']})")

        busy, free_queue, free_idle = [], [], []
        for p in devs:
            w = work.get(p.account_id, {"active": [], "queued": [], "waiting": []})
            row = {"name": p.name, "role": p.role, "active": len(w["active"]),
                   "queued_in_sprint": len(w["queued"]), "waiting_qa_release": len(w["waiting"])}
            if w["active"]:
                row["active_issues"] = w["active"][:5]
                busy.append(row)
            elif w["queued"]:
                row["queued_issues"] = w["queued"][:5]
                free_queue.append(row)
            else:
                free_idle.append(row)
        busy.sort(key=lambda r: -r["active"])
        return {
            "developers_considered": len(devs),
            "roster_source": roster.source,
            "busy_count": len(busy),
            "free_count": len(free_queue) + len(free_idle),
            "free_idle_count": len(free_idle),
            "free_idle": free_idle,
            "free_with_queue": free_queue,
            "busy": busy,
            "definition": f"busy = has an issue in {', '.join(self.settings.active_statuses)}",
            "note": "Leave/holidays are not in Jira, so someone 'free' may simply be on leave."
                    + ("" if roster.source == "team.yaml" else
                       " Roles unknown (no team.yaml): QA/PMs are counted as developers."),
        }

    # ------------------------------------------------------------------ 5. inactive people
    def inactive_people(self, days: int = 7) -> dict:
        """People on the roster with NO Jira activity in the last `days` days.

        Activity = any of: logged work, changed an issue (status/fields), commented, created an issue.
        """
        roster = self.roster()
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        acts: dict[str, Counter] = defaultdict(Counter)

        def recent(ts: str | None) -> bool:
            t = parse_time(ts)
            return bool(t and t >= cutoff)

        issues = self.jira.search(f"updated >= -{days}d", ["creator", "created", "comment", "worklog"],
                                  expand="changelog")
        for issue in issues:
            key, f = issue["key"], issue["fields"]
            if is_human(f.get("creator")) and recent(f.get("created")):
                acts[f["creator"]["accountId"]]["created_issue"] += 1

            cl = issue.get("changelog") or {}
            histories = cl.get("histories", [])
            if cl.get("total", 0) > len(histories):           # search truncated it -> fetch the newest
                histories = self.jira.changelog_tail(key, cl["total"])
            for h in histories:
                if is_human(h.get("author")) and recent(h.get("created")):
                    kind = "status_change" if any(it.get("field") == "status" for it in h.get("items", [])) else "issue_update"
                    acts[h["author"]["accountId"]][kind] += 1

            cm = f.get("comment") or {}
            comments = cm.get("comments", [])
            if cm.get("total", 0) > len(comments):
                comments = self.jira.comments(key)
            for c in comments:
                if is_human(c.get("author")) and recent(c.get("created")):
                    acts[c["author"]["accountId"]]["comment"] += 1

            wl = f.get("worklog") or {}
            logs = wl.get("worklogs", [])
            if wl.get("total", 0) > len(logs):
                logs = self.jira.worklogs(key, cutoff)
            for w in logs:
                if is_human(w.get("author")) and (recent(w.get("started")) or recent(w.get("created"))):
                    acts[w["author"]["accountId"]]["work_logged"] += 1

        inactive = [p for p in roster.people if p.account_id not in acts]
        active = [p for p in roster.people if p.account_id in acts]

        # Context for the inactive ones: do they at least have open work assigned?
        open_counts: Counter = Counter()
        if inactive:
            ids = ", ".join(jql_quote(p.account_id) for p in inactive)
            for i in self.jira.search(f"assignee in ({ids}) AND statusCategory != Done", ["assignee"]):
                open_counts[i["fields"]["assignee"]["accountId"]] += 1

        return {
            "days": days,
            "roster_size": len(roster.people),
            "roster_source": roster.source,
            "active_count": len(active),
            "inactive_count": len(inactive),
            "inactive": [{"name": p.name, "role": p.role, "open_assigned": open_counts[p.account_id]}
                         for p in inactive],
            "active": sorted(({"name": p.name, "role": p.role, **acts[p.account_id]} for p in active),
                             key=lambda r: r["name"].lower())[:60],
            "issues_scanned": len(issues),
            "note": "Only Jira activity is visible. Leave, meetings, or coding without updating tickets look like inactivity.",
        }

    # ------------------------------------------------------------------ dashboard
    def sprint_overview(self) -> dict:
        """The team's current (open) sprints: totals, where work is sitting, the biggest queue."""
        def load():
            sprint_field = self.jira.sprint_field()
            fields = ["status", "assignee", "issuetype", "priority"] + ([sprint_field] if sprint_field else [])
            issues = self.jira.search("sprint in openSprints() AND issuetype != Epic", fields)
            sprints: Counter = Counter()
            status_counts: Counter = Counter()
            types: Counter = Counter()
            high_open = 0
            done = 0
            for i in issues:
                f = i["fields"]
                for sp in f.get(sprint_field) or []:
                    if sp.get("state") == "active":
                        sprints[sp["name"]] += 1
                if f["status"]["statusCategory"]["key"] == "done":
                    done += 1
                    continue
                status_counts[f["status"]["name"]] += 1
                types[f["issuetype"]["name"]] += 1
                if (f.get("priority") or {}).get("name") in ("Highest", "High"):
                    high_open += 1
            pipeline = [{"status": st, "count": status_counts.pop(st, 0)} for st in WORKFLOW]
            pipeline += [{"status": st, "count": c} for st, c in status_counts.most_common()]
            open_count = len(issues) - done
            biggest = max(pipeline, key=lambda r: r["count"]) if pipeline else None
            return {
                "names": [n for n, _ in sprints.most_common()],
                "total": len(issues), "done": done, "open": open_count,
                "pipeline": pipeline,
                "biggest_queue": biggest,
                "open_by_type": dict(types.most_common()),
                "high_priority_open": high_open,
            }
        return self._cached("sprint_overview", load, seconds=300)

    def jira_tz(self):
        """The token owner's Jira timezone (JQL dates like "2026-11-09" are read in it). Falls back to UTC."""
        def load():
            try:
                return ZoneInfo(self.jira.myself().get("timeZone") or "UTC")
            except Exception:  # noqa: BLE001 - unknown zone name or Jira hiccup: UTC is a safe default
                return timezone.utc
        return self._cached("jira_tz", load, 86400)

    def projects(self) -> list[dict]:
        """[{key, name}] for every project the token can see, sorted by name."""
        return self._cached("projects", lambda: sorted(
            ({"key": p["key"], "name": p["name"]} for p in self.jira.projects()), key=lambda p: p["name"].lower()))

    def resolve_project(self, text: str) -> dict:
        """'VO' / 'voter outreach' / 'voter outrich' -> {key, name}."""
        t = " ".join(text.strip().lower().split())
        projects = self.projects()
        for p in projects:
            if t in (p["key"].lower(), p["name"].lower()):
                return p
        partial = [p for p in projects if t in p["name"].lower()]
        if len(partial) == 1:
            return partial[0]
        close = difflib.get_close_matches(t, [p["name"].lower() for p in projects], n=1, cutoff=0.75)
        if close:
            return next(p for p in projects if p["name"].lower() == close[0])
        raise LookupError(f"No project matching '{text}'. Projects: " + ", ".join(f"{p['key']} = {p['name']}" for p in projects))

    def bug_overview(self, days: int = 30, project: str | None = None) -> dict:
        """Bugs (all projects, or one): weekly trend (8 weeks), features with the most bugs, open high-priority bugs."""
        proj = self.resolve_project(project) if project else None

        def load():
            window = max(days, 56)
            scope = f" AND project = {proj['key']}" if proj else ""
            bugs = self.jira.search(f"issuetype = Bug{scope} AND created >= -{window}d",
                                    ["created", "status", "components", "priority", "summary", "assignee", "resolution"])
            # Weeks start Monday 00:00 in the Jira user's timezone - the same clock Jira uses for the dates in the
            # click-through query (created >= "YYYY-MM-DD"), so a chart column and its list always agree.
            now = datetime.now(self.jira_tz())
            this_monday = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
            weeks = [this_monday - timedelta(weeks=w) for w in range(7, -1, -1)]
            trend: Counter = Counter()
            per_feature: dict[str, Counter] = defaultdict(Counter)
            states: Counter = Counter()
            hot = []
            cutoff = now - timedelta(days=days)
            for b in bugs:
                created = parse_time(b["fields"]["created"])
                for w in reversed(weeks):
                    if created >= w:
                        trend[w] += 1
                        break
                if created < cutoff:
                    continue
                state = bug_state(b)
                states[state] += 1
                for c in b["fields"].get("components") or [{"name": "No component"}]:
                    per_feature[c["name"]][state] += 1
                if state == "open" and (b["fields"].get("priority") or {}).get("name") in ("Highest", "High"):
                    hot.append(b)
            features = sorted(({"feature": n, "open": c["open"], "fixed_not_released": c["fixed_unreleased"],
                                "fixed": c["fixed"], "invalid": c["invalid"], "total": sum(c.values())}
                               for n, c in per_feature.items()), key=lambda r: -(r["total"] - r["invalid"]))
            return {
                "days": days,
                "project": proj,
                "reported": sum(states.values()),
                "open": states["open"],
                "fixed_not_released": states["fixed_unreleased"],
                "fixed": states["fixed"],
                "invalid": states["invalid"],
                "trend": [{"week": w.date().isoformat(), "count": trend[w]} for w in weeks],
                "by_feature": features[:10],
                "high_priority_open": self._sorted_slim(hot)[:10],
                "note": "by_feature is sorted by valid bugs (total minus invalid). A bug in 2 components counts in both.",
            }
        return self._cached(f"bug_overview:{days}:{proj['key'] if proj else 'all'}", load, seconds=300)

    def clear_dashboard_parts(self) -> None:
        for k in [k for k in list(self._cache) if k.startswith(DASHBOARD_PARTS)]:
            self._cache.pop(k, None)

    def dashboard(self, bug_days: int = 30, inactive_days: int = 7, refresh: bool = False, force: bool = False) -> dict:
        """Everything the dashboard page shows, in one call (cached 5 minutes).

        refresh = re-read everything from Jira (the Refresh button). force = rebuild this period from the
        section caches without clearing them (used by the background warmer).
        """
        key = f"dashboard:{bug_days}:{inactive_days}"
        hit = self._cache.get(key)
        if hit and not refresh and not force and time.time() - hit[0] < 300:
            return hit[1]
        if refresh:
            self.clear_dashboard_parts()
        started = time.time()
        now = datetime.now(timezone.utc)
        # The sections are independent and mostly wait on Jira, so fetch them in parallel. Parts that don't depend
        # on the period (sprint, availability, 7-day inactivity) are cached, so switching 7/30/90 only redoes the rest.
        with ThreadPoolExecutor(max_workers=6) as pool:
            f_sprint = pool.submit(self.sprint_overview)
            f_bugs = pool.submit(self.bug_overview, bug_days)
            f_naming = pool.submit(self._cached, f"naming:{bug_days}", lambda: self.naming_compliance(bug_days), 300)
            f_worklogs = pool.submit(self._cached, f"worklogs:{bug_days}", lambda: self.worklog_quality(bug_days), 300)
            f_avail = pool.submit(self._cached, "free_developers", self.free_developers, 300)
            f_inactive = pool.submit(self._cached, f"inactive:{inactive_days}", lambda: self.inactive_people(inactive_days), 300)
            sprint, bugs, naming, worklogs = f_sprint.result(), f_bugs.result(), f_naming.result(), f_worklogs.result()
            avail, inactive = f_avail.result(), f_inactive.result()

        inactive_names = {p["name"] for p in inactive["inactive"]}
        stale = [{"name": b["name"], "active": b["active"], "issues": b.get("active_issues", [])}
                 for b in avail["busy"] if b["name"] in inactive_names]

        result = {
            "generated_at": now.isoformat(),
            "jira_url": self.jira.base_url,
            "seconds": round(time.time() - started, 1),
            "bug_days": bug_days,
            "inactive_days": inactive_days,
            "sprint": sprint,
            "bugs": bugs,
            "team": {
                "roster_size": len(self.roster().people),
                "roster_source": self.roster().source,
                "developers": avail["developers_considered"],
                "busy": avail["busy_count"],
                "free_with_queue": len(avail["free_with_queue"]),
                "free_idle": avail["free_idle_count"],
                "free_people": avail["free_idle"] + avail["free_with_queue"],
                "workload": [{"name": b["name"], "active": b["active"], "queued": b["queued_in_sprint"]}
                             for b in avail["busy"][:10]],
                "busy_people": [{"name": b["name"], "active": b["active"], "queued_in_sprint": b["queued_in_sprint"],
                                 "waiting_qa_release": b["waiting_qa_release"]} for b in avail["busy"]],
                "active_statuses": self.settings.active_statuses,
            },
            "standards": {
                "naming": {k: naming[k] for k in ("days", "tickets_checked", "compliant", "compliance_pct", "by_rule",
                                                  "by_type", "people_not_following")},
                "worklogs": {k: worklogs[k] for k in ("days", "worklogs_checked", "compliant", "compliance_pct",
                                                      "by_rule", "people_not_following")},
            },
            "activity": {
                "inactive_count": inactive["inactive_count"],
                "active_count": inactive["active_count"],
                "inactive": inactive["inactive"],
                "busy_but_inactive": stale,
            },
        }
        self._cache[key] = (time.time(), result)
        return result

    # ------------------------------------------------------------------ 7. naming standard
    def _naming_checked(self, days: int, feature: str | None = None,
                        person: Person | None = None) -> tuple[list[dict], str]:
        """Every ticket created in the last N days with its naming-standard findings. Cached 5 minutes, so the
        summary numbers and the click-through list ("which tickets have this problem?") come from one check."""
        clauses = [f"created >= -{days}d"]
        if feature:
            clauses.append(self.resolve_feature(feature)["clause"])
        if person:
            clauses.append(f"creator = {jql_quote(person.account_id)}")
        jql = " AND ".join(clauses) + " ORDER BY created DESC"

        def load():
            out = []
            for i in self.jira.search(jql, ["summary", "issuetype", "creator", "reporter", "status", "created",
                                            "priority", "assignee", "components", "parent", "updated"]):
                f = i["fields"]
                author = f.get("creator") if is_human(f.get("creator")) else f.get("reporter")
                if not is_human(author):
                    continue
                errors = [x for x in check_title(f.get("summary", ""), f["issuetype"]["name"]) if x.severity == "error"]
                # a ticket counts ONCE per rule (an epic can break the epic rule two ways)
                out.append({"issue": i, "author": author, "errors": errors, "error_rules": sorted({x.rule for x in errors})})
            return out
        return self._cached(f"naming_checked:{jql}", load, 300), jql

    # ------------------------------------------------------------------ daily time log (5 h per working day)
    def time_log(self, person: Person, days: int = 14, start=None, end=None) -> dict:
        """One person's worklogs per day, against the daily requirement: the last `days` days, or start..end
        (e.g. one calendar month; days after today are left out).

        Days are calendar days in the Jira timezone (IST here). Saturday and Sunday are always off (required 0 h);
        time logged on a weekend still shows. Today is "in_progress" until the requirement is met. Cached 2 minutes.
        """
        tz = self.jira_tz()
        today = datetime.now(tz).date()
        if start is not None:
            end = min(end or today, today)
            days = max(0, (end - start).days + 1)
        else:
            end = today
            start = today - timedelta(days=days - 1)
        required = self.settings.daily_log_hours

        def load():
            q = jql_quote(person.account_id)
            cutoff = datetime.combine(start, datetime.min.time(), tz)
            issues = self.jira.search(f'worklogAuthor = {q} AND worklogDate >= "{start}" AND worklogDate <= "{end}" '
                                      "ORDER BY updated DESC", ["worklog", "summary", "status", "issuetype"], limit=500) if days else []
            per_day: dict = defaultdict(dict)                 # date -> issue key -> ticket row
            for i in issues:
                f = i["fields"]
                wl = f.get("worklog") or {}
                logs = wl.get("worklogs", [])
                if wl.get("total", 0) > len(logs):            # Jira embeds only the latest 20 worklogs
                    logs = self.jira.worklogs(i["key"], cutoff)
                for w in logs:
                    if (w.get("author") or {}).get("accountId") != person.account_id:
                        continue
                    started = parse_time(w.get("started"))
                    if not started:
                        continue
                    d = started.astimezone(tz).date()
                    if d < start or d > end:
                        continue
                    t = per_day[d].setdefault(i["key"], {
                        "key": i["key"], "summary": f.get("summary"), "status": (f.get("status") or {}).get("name"),
                        "type": (f.get("issuetype") or {}).get("name"), "url": self.jira.browse_url(i["key"]),
                        "seconds": 0, "notes": []})
                    t["seconds"] += w.get("timeSpentSeconds", 0)
                    note = " ".join(adf_text(w.get("comment")).split())
                    if note and note not in t["notes"]:
                        t["notes"].append(note)
            rows = []
            for n in range(days):
                d = end - timedelta(days=n)
                tickets = sorted(per_day.get(d, {}).values(), key=lambda t: -t["seconds"])
                seconds = sum(t["seconds"] for t in tickets)        # add exact seconds, round once (no 59.99h)
                for t in tickets:
                    t["hours"] = round(t.pop("seconds") / 3600, 4)
                hours = round(seconds / 3600, 4)
                weekend = d.weekday() >= 5
                need = 0.0 if weekend else required
                status = ("weekend" if weekend else "met" if hours >= need
                          else "in_progress" if d == today else "short")
                rows.append({"date": d.isoformat(), "weekday": d.strftime("%a"), "weekend": weekend,
                             "required_hours": need, "logged_hours": hours,
                             "short_by": round(max(0.0, need - hours), 4),
                             "extra": round(max(0.0, hours - need), 4),        # time over the requirement (all of it on weekends)
                             "status": status, "tickets": tickets})
            work = [r for r in rows if not r["weekend"]]
            # Only days that can be judged: finished working days, plus today once it already has enough time.
            # (A working day still in progress is neither met nor short yet - it isn't counted.)
            closed = [r for r in work if r["status"] != "in_progress"]
            return {
                "person": person.name, "from": start.isoformat(), "to": end.isoformat(), "days": days, "today": today.isoformat(),
                "timezone": str(tz), "required_hours_per_day": required,
                "summary": {
                    "working_days": len(closed),
                    "today_in_progress": any(r["status"] == "in_progress" for r in work),
                    "days_met": sum(r["status"] == "met" for r in work),
                    "days_short": sum(r["status"] == "short" for r in work),
                    "logged_hours": round(sum(r["logged_hours"] for r in rows), 2),
                    "required_hours": round(required * len(closed), 2),
                    "short_hours": round(sum(r["short_by"] for r in closed), 2),
                    "extra_hours": round(sum(r["extra"] for r in rows), 2),
                    "days_over": sum(r["extra"] > 0 for r in rows),
                },
                "rows": rows,
                "note": f"Required {required:g} h per working day (Monday to Friday). Saturday and Sunday are off.",
            }
        return self._cached(f"timelog:{person.account_id}:{start}:{end}:{today}", load, 120)

    # ------------------------------------------------------------------ chat: "what has X logged last week?"
    PERIODS = ("today", "yesterday", "this_week", "last_week", "last_7_days", "this_month", "last_month", "last_30_days")

    MAX_RANGE_DAYS = 92    # one quarter: longer ranges get slow (every ticket's worklogs / history is read)

    def date_range(self, period: str = "", start_date: str = "", end_date: str = "", days: int = 0):
        """(start, end) dates, both included, in the Jira timezone. Exact dates win over a named period:
            start_date + end_date        -> that range
            end_date + days              -> the `days` days ending on end_date ("30 days before 5 Nov": end 4 Nov)
            start_date + days            -> `days` days from start_date
            days only                    -> the last `days` days, ending today
            period                       -> today | yesterday | this_week | last_week | last_7_days | ... (PERIODS)
        Days after today are cut off."""
        today = datetime.now(self.jira_tz()).date()

        def parse(text: str, label: str):
            """YYYY-MM-DD, or MM-DD = this year's day; last year's if it is more than a month ahead ("20 Dec" asked
            in November = last December). The model picked the wrong YEAR live, so it sends no year unless the user
            said one. A day a few days ahead stays this year (and is cut off at today below)."""
            text = text.strip()
            try:
                if re.fullmatch(r"\d{1,2}-\d{1,2}", text):
                    month, day = map(int, text.split("-"))
                    d = today.replace(month=month, day=day)
                    return d if (d - today).days <= 31 else d.replace(year=today.year - 1)
                return datetime.strptime(text, "%Y-%m-%d").date()
            except ValueError:
                raise ValueError(f"{label} must be a date like 11-04 (or 2026-11-04), got '{text}'") from None

        days = int(days or 0)
        end = parse(end_date, "end_date") if (end_date or "").strip() else None
        # "N days before X": count back ourselves and ignore any start the model sent (it got it wrong live)
        start = parse(start_date, "start_date") if (start_date or "").strip() and not (end and days) else None
        if start or end or days:
            if start and not end:
                end = start + timedelta(days=days - 1) if days else today
            end = end or today
            start = start or end - timedelta(days=(days or 30) - 1)
        else:
            if period not in self.PERIODS:
                raise ValueError(f"period must be one of: {', '.join(self.PERIODS)} (or give start_date / end_date)")
            monday = today - timedelta(days=today.weekday())
            first = today.replace(day=1)
            start, end = {
                "today": (today, today), "yesterday": (today - timedelta(days=1),) * 2,
                "this_week": (monday, today), "last_week": (monday - timedelta(days=7), monday - timedelta(days=1)),
                "last_7_days": (today - timedelta(days=6), today), "this_month": (first, today),
                "last_month": ((first - timedelta(days=1)).replace(day=1), first - timedelta(days=1)),
                "last_30_days": (today - timedelta(days=29), today),
            }[period]
        end = min(end, today)
        if start > end:
            raise ValueError(f"The range {start} to {end} is empty (start is after the end, or in the future).")
        if (end - start).days + 1 > self.MAX_RANGE_DAYS:
            raise ValueError(f"Please ask for at most {self.MAX_RANGE_DAYS} days at a time "
                             f"({start} to {end} is {(end - start).days + 1} days).")
        return start, end

    def time_logged(self, who: str | None = None, period: str = "last_week", me: Person | None = None,
                    start_date: str = "", end_date: str = "", days: int = 0) -> dict:
        """Hours a person logged per ticket and per day in a period or date range (Monday-first weeks, Jira timezone)."""
        person, match_note = self.match_person(who, me)
        start, end = self.date_range(period, start_date, end_date, days)
        if start_date or end_date or days:
            period = "custom"
        log = self.time_log(person, start=start, end=end)
        tickets: dict[str, dict] = {}
        days = []
        for r in sorted(log["rows"], key=lambda x: x["date"]):
            for t in r["tickets"]:
                row = tickets.setdefault(t["key"], {"key": t["key"], "summary": t["summary"], "status": t["status"],
                                                    "url": t["url"], "hours": 0.0, "days": []})
                row["hours"] = round(row["hours"] + t["hours"], 2)
                row["days"].append(r["date"])
            if r["logged_hours"] or not r["weekend"]:
                days.append({"date": r["date"], "weekday": r["weekday"], "logged_hours": round(r["logged_hours"], 2),
                             "required_hours": r["required_hours"], "status": r["status"],
                             "tickets": [{"key": t["key"], "hours": round(t["hours"], 2)} for t in r["tickets"]]})
        q = jql_quote(person.account_id)
        return {
            "person": person.name, "name_match_note": match_note, "period": period, "from": log["from"], "to": log["to"],
            "total_hours": round(log["summary"]["logged_hours"], 2), "required_hours": log["summary"]["required_hours"],
            "days_met": log["summary"]["days_met"], "days_short": log["summary"]["days_short"],
            "tickets": sorted(tickets.values(), key=lambda t: -t["hours"])[:15], "days": days,
            "tickets_count": len(tickets), "tickets_listed": min(15, len(tickets)),
            # counted here so the model never counts days itself (it got "11 days" from a list of 9 live)
            "days_with_time": sum(d["logged_hours"] > 0 for d in days),
            "weekend_days_with_time": sum(d["logged_hours"] > 0 and d["required_hours"] == 0 for d in days),
            "short_dates": [d["date"] for d in days if d["status"] == "short"],
            "how_to_say_it": ("Lead with total_hours exactly as given, and the date range (from - to). Then the tickets "
                              "(key, title, hours; at most 10, then 'and N more' from tickets_count). Then days_met "
                              "and days_short as numbers (and "
                              "days_with_time); list short_dates only if there are 7 or fewer. Required is "
                              f"{self.settings.daily_log_hours:g} h per working day (Mon-Fri). Never round, estimate "
                              "or count days yourself."),
            "jql": f'worklogAuthor = {q} AND worklogDate >= "{log["from"]}" AND worklogDate <= "{log["to"]}" ORDER BY updated DESC',
            # your own time: also point to your Time log calendar in Jira Pulse (other people's Time logs are private)
            **({"app_link": {"label": "Open your Time log", "href": "/#timelog"}}
               if me is not None and person.account_id == me.account_id else {}),
        }

    # ------------------------------------------------------------------ chat: "whose worklog is highest?"
    TEAM_SCAN_LIMIT = 2000

    def team_hours(self, period: str = "", start_date: str = "", end_date: str = "", days: int = 0,
                   project: str | None = None) -> dict:
        """Hours logged per person (everyone in Jira, not just the roster) in a range: a leaderboard with exact totals.
        Cached 5 minutes."""
        start, end = self.date_range(period or ("" if (start_date or end_date or days) else "last_30_days"),
                                     start_date, end_date, days)
        tz = self.jira_tz()
        proj = self.resolve_project(project) if project else None
        jql = (f'worklogDate >= "{start}" AND worklogDate <= "{end}"'
               + (f' AND project = {jql_quote(proj["key"])}' if proj else ""))

        def load():
            cutoff = datetime.combine(start, datetime.min.time(), tz)
            people: dict[str, dict] = {}
            issues = self.jira.search(jql, ["worklog"], limit=self.TEAM_SCAN_LIMIT)
            for i in issues:
                wl = i["fields"].get("worklog") or {}
                logs = wl.get("worklogs", [])
                if wl.get("total", 0) > len(logs):
                    logs = self.jira.worklogs(i["key"], cutoff)
                for w in logs:
                    started = parse_time(w.get("started"))
                    if not is_human(w.get("author")) or not started or not start <= started.astimezone(tz).date() <= end:
                        continue
                    a = w["author"]
                    p = people.setdefault(a["accountId"], {"name": a.get("displayName"), "seconds": 0, "tickets": set(),
                                                           "dates": set()})
                    p["seconds"] += w.get("timeSpentSeconds", 0)
                    p["tickets"].add(i["key"])
                    p["dates"].add(started.astimezone(tz).date())
            roster = self.roster().by_id()
            rows = sorted(({"name": (roster.get(aid).name if roster.get(aid) else p["name"]),
                            "role": roster.get(aid).role if roster.get(aid) else None,
                            "hours": round(p["seconds"] / 3600, 2), "seconds": p["seconds"], "tickets": len(p["tickets"]),
                            "days_with_time": len(p["dates"])} for aid, p in people.items()),
                          key=lambda r: -r["hours"])
            for n, r in enumerate(rows, 1):
                r["rank"] = n
            return rows, len(issues)

        rows, scanned = self._cached(f"team_hours:{jql}", load, 300)
        shown = [{k: v for k, v in r.items() if k != "seconds"} for r in rows[:60]]
        return {"from": start.isoformat(), "to": end.isoformat(), "project": proj["key"] if proj else None,
                "people_with_time": len(rows), "total_hours": round(sum(r["seconds"] for r in rows) / 3600, 2),
                "people": shown, "people_listed": len(shown), "jql": jql + " ORDER BY updated DESC",
                "how_to_say_it": ("Lead with who logged the most (hours exactly as given) and the date range. Then a "
                                  "small table: rank, name, hours, tickets. If people_listed < people_with_time, say "
                                  "'top N shown'. For one person's per-ticket detail use time_logged."),
                "note": ("Exact sums of Jira worklogs in this range (Jira timezone)." if scanned < self.TEAM_SCAN_LIMIT
                         else f"Only the first {self.TEAM_SCAN_LIMIT} tickets with worklogs were read: totals may be "
                              "low. Ask for a shorter range or one project.")}

    # ------------------------------------------------------------------ chat: "what has X done in the last 30 days?"
    def person_activity(self, who: str | None = None, days: int = 30, me: Person | None = None,
                        start_date: str = "", end_date: str = "") -> dict:
        """What one person DID in Jira in a date range, ticket by ticket: tickets created, status moves (from -> to),
        other field edits, comments, hours logged. Same activity kinds as inactive_people, but for one person and
        with the details. Cached 2 minutes."""
        person, match_note = self.match_person(who, me)
        start, end = self.date_range("", start_date, end_date, days or 30)
        tz = self.jira_tz()
        aid, q = person.account_id, jql_quote(person.account_id)

        def inside(ts: str | None) -> str | None:
            """The local date (ISO) if the timestamp falls in the range, else None."""
            t = parse_time(ts)
            d = t.astimezone(tz).date() if t else None
            return d.isoformat() if d and start <= d <= end else None

        def mine(u: dict | None) -> bool:
            return (u or {}).get("accountId") == aid

        def load():
            after = end + timedelta(days=1)
            fields = ["summary", "status", "issuetype", "creator", "created", "comment", "worklog"]
            # updatedBy() = issues they created or changed (fields, status, comments); worklogs are added separately.
            jql = (f'issuekey in updatedBy({q}, "{start:%Y/%m/%d}", "{after:%Y/%m/%d}") OR '
                   f'(worklogAuthor = {q} AND worklogDate >= "{start}" AND worklogDate <= "{end}") ORDER BY updated DESC')
            try:
                issues = self.jira.search(jql, fields, expand="changelog", limit=300)
            except JiraError:          # a Jira without updatedB(): the person's own tickets + status changes + worklogs
                jql = (f'(assignee = {q} OR reporter = {q} OR worklogAuthor = {q} OR status CHANGED BY {q}) '
                       f'AND updated >= "{start}" ORDER BY updated DESC')
                issues = self.jira.search(jql, fields, expand="changelog", limit=300)
            cutoff = datetime.combine(start, datetime.min.time(), tz)
            tickets, moved_to = [], Counter()
            for i in issues:
                key, f = i["key"], i["fields"]
                t = {"key": key, "summary": f.get("summary"), "status": (f.get("status") or {}).get("name"),
                     "type": (f.get("issuetype") or {}).get("name"), "url": self.jira.browse_url(key),
                     "created_by_them": False, "moves": [], "other_edits": 0, "comments": 0, "hours": 0.0, "dates": set()}
                if mine(f.get("creator")) and (d := inside(f.get("created"))):
                    t["created_by_them"] = True
                    t["dates"].add(d)
                cl = i.get("changelog") or {}
                histories = cl.get("histories", [])
                if cl.get("total", 0) > len(histories):
                    histories = self.jira.changelog_tail(key, cl["total"])
                for h in histories:
                    if not mine(h.get("author")) or not (d := inside(h.get("created"))):
                        continue
                    t["dates"].add(d)
                    for it in h.get("items", []):
                        if it.get("field") == "status":
                            t["moves"].append({"date": d, "from": it.get("fromString"), "to": it.get("toString")})
                            moved_to[it.get("toString")] += 1
                        else:
                            t["other_edits"] += 1
                cm = f.get("comment") or {}
                comments = cm.get("comments", [])
                if cm.get("total", 0) > len(comments):
                    comments = self.jira.comments(key)
                for c in comments:
                    if mine(c.get("author")) and (d := inside(c.get("created"))):
                        t["comments"] += 1
                        t["dates"].add(d)
                wl = f.get("worklog") or {}
                logs = wl.get("worklogs", [])
                if wl.get("total", 0) > len(logs):
                    logs = self.jira.worklogs(key, cutoff)
                seconds = 0
                for w in logs:
                    if mine(w.get("author")) and (d := inside(w.get("started"))):
                        seconds += w.get("timeSpentSeconds", 0)
                        t["dates"].add(d)
                t["hours"], t["seconds"] = round(seconds / 3600, 2), seconds
                if t["dates"]:                                 # drop issues where only someone else was active
                    t["moves"].sort(key=lambda m: m["date"])
                    t["last_activity"] = max(t.pop("dates"))
                    tickets.append(t)
            tickets.sort(key=lambda t: t["last_activity"], reverse=True)
            total_seconds = sum(t.pop("seconds") for t in tickets)     # add exact seconds, round once
            return {
                "person": person.name, "from": start.isoformat(), "to": end.isoformat(),
                "summary": {
                    "tickets_touched": len(tickets),
                    "created": sum(t["created_by_them"] for t in tickets),
                    "status_changes": sum(len(t["moves"]) for t in tickets),
                    "moved_to": dict(moved_to.most_common()),
                    "other_edits": sum(t["other_edits"] for t in tickets),
                    "comments": sum(t["comments"] for t in tickets),
                    "hours_logged": round(total_seconds / 3600, 2),
                },
                "tickets": tickets,
                "jql": jql,
            }

        r = dict(self._cached(f"activity:{person.account_id}:{start}:{end}", load, 120))
        shown = r["tickets"][:MAX_LIST]
        return {**r, "name_match_note": match_note, "tickets": shown, "tickets_listed": len(shown),
                "how_to_say_it": ("One line with the totals (tickets touched, status changes, created, comments, "
                                  "hours_logged) and the date range. Then the tickets (top 10): [KEY](url) - title - what "
                                  "they did (moved A -> B, created it, N comments, X h logged) - current status. "
                                  "If tickets_listed < tickets_touched say 'top N shown'."),
                "note": "Only Jira activity is visible: meetings, reviews on GitHub or coding without updating tickets "
                        "don't show up."}

    # ------------------------------------------------------------------ "My dashboard": projects, sprint deliveries, lists
    def associated_field(self) -> str | None:
        """The id of Jira's "Associated Users" field (a multi-user picker filled with the people involved), if any."""
        def load():
            try:
                return next((f["id"] for f in self.jira.get("/rest/api/3/field") if f.get("name") == "Associated Users"), None)
            except Exception:  # noqa: BLE001 - no field list (permissions, Jira hiccup): just leave that clause out
                return None
        return self._cached("associated_field", load, 86400)

    def involved_jql(self, person: Person) -> str:
        """Tickets someone is associated with: assignee, reporter, logged time on it, or listed in "Associated Users"."""
        q = jql_quote(person.account_id)
        parts = [f"assignee = {q}", f"reporter = {q}", f"worklogAuthor = {q}"]
        cf = self.associated_field()
        if cf and cf.startswith("customfield_"):
            parts.append(f"cf[{cf.removeprefix('customfield_')}] = {q}")
        return "(" + " OR ".join(parts) + ")"

    def my_projects(self, person: Person, days: int = 90) -> list[dict]:
        """The projects someone is part of: every project with a ticket they're associated with (assignee, reporter,
        worklog author or "Associated Users") that was updated in the last `days` days."""
        acc = person.account_id

        def load():
            issues = self.jira.search(f"{self.involved_jql(person)} AND updated >= -{days}d AND issuetype != Epic",
                                      ["project", "status", "assignee"], limit=3000)
            per: dict[str, dict] = {}
            for i in issues:
                f = i["fields"]
                pr = f.get("project") or {}
                row = per.setdefault(pr.get("key", "?"), {"key": pr.get("key", "?"), "name": pr.get("name", "?"),
                                                          "tickets": 0, "assigned_open": 0})
                row["tickets"] += 1
                row["assigned_open"] += ((f.get("assignee") or {}).get("accountId") == acc
                                         and f["status"]["statusCategory"]["key"] != "done")
            return sorted(per.values(), key=lambda r: (-r["tickets"], r["key"]))
        return self._cached(f"my_projects:{acc}:{days}", load, PERSONAL_CACHE_SECONDS)

    def my_project_bugs(self, who: str | None = None, days: int = 30, me: Person | None = None) -> dict:
        """Bugs in the projects a person is part of (my_projects: projects where they're on a ticket), per project:
        reported in the last `days` days (by state) and open right now (any age)."""
        person, match_note = self.match_person(who, me)
        projects = self.my_projects(person)
        if not projects:
            return {"person": person.name, "name_match_note": match_note, "days": days, "projects": [],
                    "note": "No projects found: this person isn't on any ticket updated in the last 90 days."}
        keys = ", ".join(jql_quote(pr["key"]) for pr in projects)
        fields = ["project", "status", "resolution", "priority"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_new = pool.submit(self.jira.search, f"issuetype = Bug AND project in ({keys}) AND created >= -{days}d", fields,
                                limit=self.DRILL_SCAN_LIMIT)
            f_open = pool.submit(self.jira.search, f"issuetype = Bug AND project in ({keys}) AND statusCategory != Done", fields,
                                 limit=self.DRILL_SCAN_LIMIT)
            reported, open_now = f_new.result(), f_open.result()
        rows = {pr["key"]: {"project": pr["key"], "name": pr["name"], "reported": 0, "reported_open": 0,
                            "fixed_not_released": 0, "fixed": 0, "invalid": 0, "open_now": 0, "high_priority_open": 0}
                for pr in projects}
        for i in reported:
            r = rows.get(i["fields"]["project"]["key"])
            if r:
                r["reported"] += 1
                state = bug_state(i)                       # open | fixed_unreleased | fixed | invalid
                r[{"open": "reported_open", "fixed_unreleased": "fixed_not_released"}.get(state, state)] += 1
        for i in open_now:
            r = rows.get(i["fields"]["project"]["key"])
            if r:
                r["open_now"] += 1
                r["high_priority_open"] += (i["fields"].get("priority") or {}).get("name") in ("Highest", "High")
        out = sorted(rows.values(), key=lambda r: (-r["open_now"], -r["reported"], r["project"]))
        return {
            "person": person.name, "name_match_note": match_note, "days": days,
            "projects_counted": [r["project"] for r in out],
            "totals": {k: sum(r[k] for r in out) for k in ("reported", "reported_open", "fixed_not_released", "fixed",
                                                         "invalid", "open_now", "high_priority_open")},
            "projects": out,
            "how_to_say_it": (f"'My projects' = projects where {person.name} is associated with at least one ticket in the last "
                              "90 days (assignee, reporter, logged time or listed in Associated Users) - say 'associated', not "
                              "'assigned'. open_now = ALL bugs open right now, whatever their age. reported / reported_open / "
                              f"fixed... = only bugs reported in the last {days} days. Never say the open_now bugs were reported "
                              f"in the last {days} days. Answer the question asked (open now, or reported this month), per project."),
            "jql": f"issuetype = Bug AND project in ({keys}) AND statusCategory != Done ORDER BY priority DESC, created DESC",
        }

    def projects_of(self, who: str | None = None, me: Person | None = None) -> dict:
        """Chat: the projects a person is part of (same definition as My dashboard)."""
        person, match_note = self.match_person(who, me)
        projects = self.my_projects(person)
        return {"person": person.name, "name_match_note": match_note, "projects": projects,
                "how_to_say_it": ("Projects where this person is on at least one ticket updated in the last 90 days "
                                  "(assignee, reporter, logged time or Associated Users). Say 'tickets', not 'assigned'."),
                "jql": f"{self.involved_jql(person)} AND updated >= -90d ORDER BY updated DESC"}

    MY_SPRINTS = 6

    MIN_ASSIGNED = timedelta(hours=1)    # shorter stretches are triage hand-offs, not work

    @staticmethod
    def _mine_in_sprint_jql(sp: dict, q: str) -> str:
        """Candidates: tickets in the sprint I was assignee of at some point in its dates, or logged time on then."""
        start, _, _, cutoff = sprint_window(sp)
        ids = ", ".join(str(x) for x in sp["ids"])
        return (f'sprint in ({ids}) AND issuetype != Epic AND (assignee WAS {q} DURING ("{start:%Y-%m-%d}", "{cutoff:%Y-%m-%d}") '
                f'OR (worklogAuthor = {q} AND worklogDate >= "{start:%Y-%m-%d}" AND worklogDate <= "{cutoff:%Y-%m-%d}"))')

    def assigned_during(self, issue: dict, account_id: str, start, end) -> timedelta:
        """How long `account_id` was the assignee of `issue` inside [start, end], replaying its full assignee history."""
        cl = issue.get("changelog") or {}
        histories = cl.get("histories", [])
        if cl.get("total", 0) > len(histories):
            histories = self.jira.changelog_all(issue["key"])
        changes = sorted(((parse_time(h.get("created")), n, it) for n, h in enumerate(histories)
                          for it in h.get("items", []) if it.get("field") == "assignee" and parse_time(h.get("created"))),
                         key=lambda x: (x[0], x[1]))
        now = datetime.now(timezone.utc)
        created = parse_time(issue["fields"].get("created")) or start
        who = changes[0][2].get("from") if changes else (issue["fields"].get("assignee") or {}).get("accountId")
        since, total = created, timedelta(0)
        for when, _, it in changes:
            if who == account_id:
                total += max(timedelta(0), min(when, end) - max(since, start))
            who, since = it.get("to"), when
        if who == account_id:                                  # the current stretch runs until now
            total += max(timedelta(0), min(now, end) - max(since, start))
        return total

    def _my_sprint_issues(self, sp: dict, person: Person) -> list[dict]:
        """The tickets that count for me in one sprint: I was assignee for at least MIN_ASSIGNED inside the sprint's
        dates, or I logged time on it then. Each gets "_mine": {assigned_hours, logged, handed_over}. Cached 5 min."""
        q = jql_quote(person.account_id)
        start, _, _, cutoff = sprint_window(sp)

        def logged_inside(i: dict) -> bool:
            """Did I log time on it with a start time INSIDE the sprint (exact time, not just the same date)?"""
            wl = i["fields"].get("worklog") or {}
            logs = wl.get("worklogs", [])
            if wl.get("total", 0) > len(logs):
                logs = self.jira.worklogs(i["key"], start)
            return any((w.get("author") or {}).get("accountId") == person.account_id
                       and start <= (parse_time(w.get("started")) or start - timedelta(days=1)) <= cutoff for w in logs)

        def load():
            # candidates come from a date-level search; exact times are checked here
            cands = self.jira.search(self._mine_in_sprint_jql(sp, q), ISSUE_FIELDS + ["worklog"], expand="changelog")
            out = []
            for i in cands:
                if closed_before(i["fields"], start):    # finished before this sprint began (boards carry it along)
                    continue
                held = self.assigned_during(i, person.account_id, start, cutoff)
                logged = logged_inside(i)
                if held >= self.MIN_ASSIGNED or logged:
                    i["_mine"] = {"assigned_hours": round(held.total_seconds() / 3600, 1), "logged": logged,
                                  "handed_over": (i["fields"].get("assignee") or {}).get("accountId") != person.account_id}
                    out.append(i)
            return out
        return self._cached(f"my_sprint_issues:{person.account_id}:{sp['name']}", load, PERSONAL_CACHE_SECONDS)

    def my_sprints(self, person: Person, count: int | None = None, offset: int = 0) -> list[dict]:
        """One person's delivery in the current and recent sprints. A ticket counts for the sprint if it was assigned
        to them at ANY point during the sprint (also when it was later handed over, e.g. to QA). Outcomes are judged
        like the team sprint report: delivered = released by the sprint's end; sub-tasks are counted separately.
        offset skips the newest N sprints ("Show older sprints" pages through the history)."""
        sprints = self.sprint_list()[offset: offset + (count or self.MY_SPRINTS)]
        active = set(self.settings.active_statuses)

        def load():
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [(sp, pool.submit(self._my_sprint_issues, sp, person)) for sp in sprints]
                out = []
                for sp, f in futs:
                    _, _, ended, cutoff = sprint_window(sp)
                    issues = f.result()
                    top = [i for i in issues if not (i["fields"].get("issuetype") or {}).get("subtask")]
                    subs = [i for i in issues if (i["fields"].get("issuetype") or {}).get("subtask")]
                    c = Counter(classify(i["fields"], ended, cutoff, active) for i in top)
                    released = c["released"]
                    handed = sum(i["_mine"]["handed_over"] for i in top)
                    out.append({
                        "sprint": sp["name"], "state": sp["state"], "start": sp["start"], "end": sp["end"], "ended": ended,
                        "assigned": len(top), "handed_over": handed, "released": released, "done_after": c["done_after"],
                        "dev_complete": c["dev_complete"], "in_progress": c["in_progress"], "not_started": c["not_started"],
                        "dropped": c["dropped"], "not_delivered": len(top) - released - c["dropped"],
                        "delivered_pct": delivered_pct(released, len(top), c["dropped"]),
                        "subtasks_done": sum(classify(i["fields"], ended, cutoff, active) == "released" for i in subs),
                    })
                return out
        return self._cached(f"my_sprints:{person.account_id}:{offset}:{len(sprints)}", load, PERSONAL_CACHE_SECONDS)

    def my_sprint_delivery(self, who: str | None = None, sprint: str | None = None, me: Person | None = None) -> dict:
        """One person's delivery in one sprint (same rules as "My sprint deliveries"): tickets they held 1h+ during the
        sprint or logged time on then, with each ticket's outcome and who has it now."""
        person, match_note = self.match_person(who, me)
        sp = self.resolve_sprint(sprint)
        _, _, ended, cutoff = sprint_window(sp)
        active = set(self.settings.active_statuses)
        rows, subs_released = [], 0
        for i in self._my_sprint_issues(sp, person):
            o = classify(i["fields"], ended, cutoff, active)
            if (i["fields"].get("issuetype") or {}).get("subtask"):
                subs_released += o == "released"
                continue
            rows.append({**self.slim(i), "outcome": o, "handed_over": i["_mine"]["handed_over"]})
        c = Counter(r["outcome"] for r in rows)
        return {
            "person": person.name, "name_match_note": match_note, "sprint": sp["name"], "state": sp["state"],
            "dates": f"{(sp['start'] or '')[:10]} to {(sp['end'] or '')[:10]}",
            "tickets": len(rows), "delivered": c["released"], "dev_complete": c["dev_complete"],
            "in_progress": c["in_progress"], "not_started": c["not_started"], "done_after_sprint": c["done_after"],
            "dropped": c["dropped"],
            "handed_over": sum(r["handed_over"] for r in rows), "subtasks_released": subs_released,
            "delivered_pct": delivered_pct(c["released"], len(rows), c["dropped"]),
            "issues": sorted(rows, key=lambda r: (r["outcome"] != "released", _rank(r["status"], STATUS_ORDER)))[:MAX_LIST],
            "how_to_say_it": ("Counts main tickets this person was assignee of for 1h+ during the sprint or logged time on "
                              "then (also when later handed over, e.g. to QA - 'assignee' shows who has it now). "
                              "Delivered = released by the sprint's end. Dropped = closed as Invalid/Declined/Won't do: not delivered and left out "
                              "of delivered_pct. Lead with delivered of (tickets - dropped), then list them."),
        }

    MY_LISTS = {
        "me_open": "My work, not finished", "me_bugs_open": "My open bugs",
        "me_current_sprint": "My tickets in the current sprint", "me_finished_30d": "Finished in the last 30 days",
        "me_bugs_fixed_30d": "Bugs I fixed in the last 30 days", "me_created_30d": "Tickets I created in the last 30 days",
        "me_feature": "My tickets", "me_project": "My tickets", "me_sprint": "My tickets",
    }

    def my_tickets(self, person: Person, kind: str, **p) -> dict:
        """The tickets behind a number on "My dashboard". Always the given person's own tickets."""
        if kind not in self.MY_LISTS:
            raise ValueError(f"unknown list {kind!r}")
        q = jql_quote(person.account_id)
        mine = f"assignee = {q} AND issuetype != Epic"
        title = self.MY_LISTS[kind]
        if kind == "me_sprint":                          # one sprint, optionally one outcome (same rules as my_sprints)
            sp = self.resolve_sprint(p.get("sprint"))
            _, _, ended, cutoff = sprint_window(sp)
            active = set(self.settings.active_statuses)
            sprint_jql = self._mine_in_sprint_jql(sp, q)
            issues = self._my_sprint_issues(sp, person)
            outcome = p.get("outcome") or ""
            labels = {"released": "delivered", "dev_complete": "dev complete, not released", "not_delivered": "not delivered",
                      "in_progress": "in progress", "not_started": "not started", "done_after": "done after the sprint",
                      "subtasks": "sub-tasks released in the sprint", "handed_over": "handed over to someone else",
                      "dropped": "dropped (closed as Invalid, Declined, Won't do...)"}
            def keep(i):
                sub = bool((i["fields"].get("issuetype") or {}).get("subtask"))
                o = classify(i["fields"], ended, cutoff, active)
                if outcome == "subtasks":
                    return sub and o == "released"
                if sub:
                    return False
                if outcome == "handed_over":
                    return i["_mine"]["handed_over"]
                return (not outcome or (o not in ("released", "dropped") if outcome == "not_delivered" else o == outcome))
            rows = [self.slim(i) for i in issues if keep(i)]
            rows.sort(key=lambda r: (_rank(r["status"], STATUS_ORDER), _rank(r["priority"], PRIORITY_ORDER)))
            return self._drill_result(f"{sp['name']} · {labels.get(outcome, 'all my tickets')}", rows, fallback_jql=sprint_jql,
                                      note="Counts tickets you were assignee of for at least 1 hour during the sprint, or "
                                           "logged time on then (the Assignee column shows who has them now). "
                                           "Delivered = released by the sprint's end; dropped = closed as Invalid, "
                                           "Declined or Won't do (left out of Delivered %).")
        jql = {
            "me_open": f"{mine} AND statusCategory != Done",
            "me_bugs_open": f"assignee = {q} AND issuetype = Bug AND statusCategory != Done",
            "me_current_sprint": f"{mine} AND sprint in openSprints()"
                                 + {"done": " AND statusCategory = Done", "not_done": " AND statusCategory != Done"}.get(p.get("state") or "", ""),
            "me_finished_30d": f"{mine} AND statusCategory = Done AND resolved >= -30d",
            "me_bugs_fixed_30d": f"assignee = {q} AND issuetype = Bug AND statusCategory = Done AND resolved >= -30d",
            "me_created_30d": f"reporter = {q} AND created >= -30d",
            "me_feature": f"{mine} AND component = {jql_quote(str(p.get('feature') or ''))} AND updated >= -90d",
            "me_project": f"{self.involved_jql(person)} AND issuetype != Epic AND project = {jql_quote(str(p.get('project') or ''))} "
                          "AND updated >= -90d",
        }[kind] + " ORDER BY updated DESC"
        if kind == "me_current_sprint" and p.get("state"):
            title += {"done": " · done", "not_done": " · not done yet"}.get(p["state"], "")
        if kind == "me_feature":
            title = f"My tickets · {p.get('feature')} · last 90 days"
        if kind == "me_project":
            title = f"Tickets I'm associated with · {p.get('project')} · last 90 days"
        issues = self.jira.search(jql, ISSUE_FIELDS, limit=self.DRILL_SCAN_LIMIT)
        rows = [self.slim(i) for i in issues]
        rows.sort(key=lambda r: (_rank(r["status"], STATUS_ORDER), _rank(r["priority"], PRIORITY_ORDER)))
        return {"title": title, "total": len(rows), "issues": rows[: self.DRILL_LIMIT], "truncated": len(rows) > self.DRILL_LIMIT,
                "jql": jql, "jira_link": f"{self.jira.base_url}/issues/?jql={quote(jql)}", "note": None, "ask_prompt": None}

    # ------------------------------------------------------------------ a person's profile (their own page)
    def profile(self, person: Person, email: str | None = None) -> dict:
        """Everything Jira knows about one person, plus what they do in Jira. Cached 5 minutes per person.

        Identity fields the current token can't read are returned with value None and a "why", so the page shows
        them empty and they fill in by themselves with a stronger token (admin / service account with "Browse users").
        Job title, department, manager, phone and office are not in Jira's API at all.
        """
        acc = person.account_id
        if acc.startswith("email:"):                         # signed in, but no Jira account found for the email
            return {"linked": False, "name": None, "email": email or person.name, "avatar": None,
                    "fields": self._profile_fields(person, email or person.name, {}, "none"),
                    "note": "No Jira account was found for this email, so there is no Jira activity to show."}

        def load():
            user, source = self._profile_user(acc)
            q = jql_quote(acc)
            mine = f"assignee = {q} AND issuetype != Epic"
            with ThreadPoolExecutor(max_workers=6) as pool:
                f_now = pool.submit(self.person_issues, None, "open", "assignee", person)
                f_sprint = pool.submit(self.jira.search, f"{mine} AND sprint in openSprints()", ["status"])
                f_counts = {k: pool.submit(self.jira.count, jql) for k, jql in {
                    "finished": f"{mine} AND statusCategory = Done AND resolved >= -30d",
                    "bugs_fixed": f"{mine} AND issuetype = Bug AND statusCategory = Done AND resolved >= -30d",
                    "bugs_reported": f"reporter = {q} AND issuetype = Bug AND created >= -30d",
                    "tickets_created": f"reporter = {q} AND created >= -30d",
                }.items()}
                f_features = pool.submit(self.jira.search, f"{mine} AND updated >= -90d", ["components"], limit=300)
                f_recent = pool.submit(self.jira.search, f"(assignee = {q} OR reporter = {q}) ORDER BY updated DESC",
                                       ISSUE_FIELDS, limit=8, page_size=8)
                f_worklogs = pool.submit(self._worklogs_checked, 30, person)
                f_titles = pool.submit(self.naming_compliance, 30, "me", None, person)

                now, sprint_issues, recent = f_now.result(), f_sprint.result(), f_recent.result()
                worklogs, titles = f_worklogs.result(), f_titles.result()
                features = Counter(c["name"] for i in f_features.result() for c in i["fields"].get("components") or [])
                counts = {k: f.result() for k, f in f_counts.items()}

            sprint_done = sum(1 for i in sprint_issues if i["fields"]["status"]["statusCategory"]["key"] == "done")
            logs_ok = sum(1 for w in worklogs if not w["errors"])
            return {
                "linked": True,
                "name": (user.get("displayName") or person.name),
                "email": email or user.get("emailAddress"),
                "avatar": (user.get("avatarUrls") or {}).get("48x48"),
                "fields": self._profile_fields(person, email, user, source),
                "right_now": {"total": now["total"], "by_stage": now["by_stage"], "issues": now["issues"][:8]},
                "sprint": {"assigned": len(sprint_issues), "done": sprint_done, "not_done": len(sprint_issues) - sprint_done},
                "last_30_days": {
                    **counts,
                    "hours_logged": round(sum(w["seconds"] for w in worklogs) / 3600, 1),
                    "worklogs": len(worklogs),
                    "worklog_quality_pct": round(100 * logs_ok / len(worklogs)) if worklogs else None,
                    "titles_checked": titles["tickets_checked"],
                    "title_standard_pct": titles["compliance_pct"],
                },
                "top_features": [{"name": n, "issues": c} for n, c in features.most_common(5)],
                "recent": [self.slim(i) for i in recent],
                "note": "From live Jira. Counts for the last 30 days use Jira's own (approximate) count.",
                "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        return self._cached(f"profile:{acc}", load, PERSONAL_CACHE_SECONDS)

    def _profile_user(self, account_id: str) -> tuple[dict, str]:
        """The person's Jira user record: the full profile if the token may read it, else the copy on their tickets."""
        try:
            if account_id == self.me().account_id:
                return self.jira.get("/rest/api/3/myself", expand="groups,applicationRoles"), "profile"
            return self.jira.get("/rest/api/3/user", accountId=account_id, expand="groups,applicationRoles"), "profile"
        except JiraError:
            pass                                             # no "Browse users": fall back to their tickets
        q = jql_quote(account_id)
        for fld in ("assignee", "reporter"):
            try:
                hits = self.jira.search(f"{fld} = {q} ORDER BY updated DESC", [fld], limit=1, page_size=1)
            except JiraError:
                continue
            if hits and (hits[0]["fields"].get(fld) or {}).get("accountId") == account_id:
                return hits[0]["fields"][fld], "tickets"
        return {}, "none"

    @staticmethod
    def _profile_fields(person: Person, email: str | None, user: dict, source: str) -> list[dict]:
        """Every profile field, in display order. value None = not available with the current token (see "why")."""
        browse = "Needs a Jira token with the \"Browse users\" permission (an admin or service-account token)."
        directory = ("Not in Jira's API, even with an admin token: it lives in the Atlassian organization directory "
                     "or Google Workspace.")
        groups = user.get("groups") if isinstance(user.get("groups"), dict) else None
        roles = user.get("applicationRoles") if isinstance(user.get("applicationRoles"), dict) else None
        has_jira = source != "none"
        if not has_jira:                                     # no Jira account at all: say that, not "needs a token"
            browse = "No Jira account was found for this email."

        def field(label, value, why=None):
            return {"label": label, "value": value if value not in ("", [], None) else None, "why": None if value else why}
        return [
            field("Name", user.get("displayName") or (person.name if has_jira else None), "No Jira account found for this email."),
            field("Email", email or user.get("emailAddress"), "Jira hides this person's email."),
            field("Jira account ID", person.account_id if has_jira else None, "No Jira account found for this email."),
            field("Account status", ("Active" if user.get("active", True) else "Deactivated") if has_jira else None, browse),
            field("Account type", {"atlassian": "Person", "app": "App / bot", "customer": "Customer"}.get(user.get("accountType", ""), user.get("accountType")), browse),
            field("Time zone", user.get("timeZone"), browse),
            field("Language", (user.get("locale") or "").replace("_", "-") or None, browse),
            field("Role (team.yaml)", person.role if person.role and person.role != "unknown" else None,
                  "Not set in team.yaml (make roles)."),
            field("Team (team.yaml)", person.team, "Not set in team.yaml."),
            field("Jira groups", ", ".join(g["name"] for g in groups.get("items", [])) if groups else None, browse),
            field("Jira products", ", ".join(r.get("name", "") for r in roles.get("items", [])) if roles else None, browse),
            field("Job title", None, directory),
            field("Department", None, directory),
            field("Manager", None, directory),
            field("Phone", None, directory),
            field("Office / location", None, directory),
        ]

    def naming_compliance(self, days: int = 30, who: str | None = None, feature: str | None = None,
                          me: Person | None = None) -> dict:
        """Ticket titles created in the last `days` days, checked against the naming standard.

        Each ticket is charged to the person who CREATED it (they wrote the title).
        """
        person, match_note = self.match_person(who, me) if who else (None, None)
        checked, jql = self._naming_checked(days, feature, person)

        per: dict[str, dict] = {}
        rules: Counter = Counter()
        by_type: dict[str, Counter] = defaultdict(Counter)
        compliant_total = 0
        for c in checked:
            i, author, errors = c["issue"], c["author"], c["errors"]
            f = i["fields"]
            itype = f["issuetype"]["name"]
            ok = not errors
            compliant_total += ok
            by_type[itype]["total"] += 1
            by_type[itype]["compliant"] += ok
            row = per.setdefault(author["accountId"], {"name": author["displayName"], "created": 0,
                                                       "violations": 0, "rules": Counter(), "examples": []})
            row["created"] += 1
            if not ok:
                row["violations"] += 1
                for rule in c["error_rules"]:
                    rules[rule] += 1
                    row["rules"][rule] += 1
                if len(row["examples"]) < 5:
                    row["examples"].append({"key": i["key"], "type": itype, "title": f.get("summary"),
                                            "problems": [x.message for x in errors], "url": self.jira.browse_url(i["key"])})
        people = []
        for r in per.values():
            r["compliance_pct"] = round(100 * (r["created"] - r["violations"]) / r["created"])
            r["top_problems"] = [RULE_LABELS[k] for k, _ in r.pop("rules").most_common(3)]
            people.append(r)
        people.sort(key=lambda r: (-r["violations"], r["compliance_pct"]))
        total = sum(r["created"] for r in people)
        return {
            "days": days,
            "standard": "Jira Ticket Naming Convention Standard: [Work Type] [Module | ] Action or outcome",
            "person": person.name if person else "everyone",
            "name_match_note": match_note,
            "tickets_checked": total,
            "compliant": compliant_total,
            "compliance_pct": round(100 * compliant_total / total) if total else None,
            "people_checked": len(people),
            "people_with_bad_titles": sum(1 for p in people if p["violations"]),
            "people_listed": min(MAX_LIST, sum(1 for p in people if p["violations"])),
            "by_rule": [{"rule": k, "label": RULE_LABELS[k], "count": c} for k, c in rules.most_common()],
            "by_type": {t: {"total": c["total"], "compliant_pct": round(100 * c["compliant"] / c["total"])}
                        for t, c in sorted(by_type.items(), key=lambda kv: -kv[1]["total"])},
            "people_not_following": [p for p in people if p["violations"]][:MAX_LIST],
            "people_fully_compliant": [p["name"] for p in people if not p["violations"]],
            "jql": jql,
            "note": "Rule-based check of titles. Charged to the ticket creator. by_rule counts tickets (once per rule).",
        }

    def naming_tickets(self, days: int = 30, rule: str | None = None, person: str | None = None) -> dict:
        """Drill-down: every ticket from the period whose title breaks the standard (one rule and/or one creator)."""
        checked, jql = self._naming_checked(days)
        who = self.resolve_person(person) if person else None
        rows = []
        for c in checked:
            if not c["errors"] or (rule and rule not in c["error_rules"]):
                continue
            if who and c["author"]["accountId"] != who.account_id:
                continue
            rows.append({**self.slim(c["issue"]), "creator": c["author"]["displayName"],
                         "problems": [x.message for x in c["errors"]]})
        label = RULE_LABELS.get(rule or "", "Titles not following the standard")
        title = " · ".join(b for b in [who.name if who else "", label, f"last {days} days"] if b)
        return self._drill_result(
            title, rows, fallback_jql=jql,
            note="Charged to the person who created the ticket (they wrote the title).",
            ask_prompt=(f"For tickets created in the last {days} days with the problem \"{label}\""
                        f"{' by ' + who.name if who else ''}, suggest better titles that follow our naming standard."))

    def _worklogs_checked(self, days: int, person: Person | None = None) -> list[dict]:
        """Every worklog started in the last N days with its convention findings, newest first. Cached 5 minutes."""
        jql = f"worklogDate >= -{days}d" + (f" AND worklogAuthor = {jql_quote(person.account_id)}" if person else "")

        def load():
            cutoff = datetime.now(timezone.utc) - timedelta(days=days)
            out = []
            for i in self.jira.search(jql, ["worklog", "summary", "status", "issuetype"]):
                f = i["fields"]
                wl = f.get("worklog") or {}
                logs = wl.get("worklogs", [])
                if wl.get("total", 0) > len(logs):
                    logs = self.jira.worklogs(i["key"], cutoff)
                for w in logs:
                    started = parse_time(w.get("started"))
                    if not is_human(w.get("author")) or not started or started < cutoff:
                        continue
                    if person and w["author"]["accountId"] != person.account_id:
                        continue
                    note = " ".join(adf_text(w.get("comment")).split())
                    errors = [x for x in check_worklog(note, self.settings.worklog_tags) if x.severity == "error"]
                    out.append({"key": i["key"], "summary": f.get("summary"),
                                "status": (f.get("status") or {}).get("name", ""),
                                "type": (f.get("issuetype") or {}).get("name", ""),
                                "author": w["author"], "note": note, "time": w.get("timeSpent"),
                                "seconds": w.get("timeSpentSeconds", 0), "started": started,
                                "errors": errors, "error_rules": sorted({x.rule for x in errors})})
            out.sort(key=lambda r: r["started"], reverse=True)
            return out
        return self._cached(f"worklogs_checked:{jql}", load, 300)

    def worklog_quality(self, days: int = 7, who: str | None = None, me: Person | None = None) -> dict:
        """Worklogs from the last `days` days checked against the team's convention: "[Category] what was done".

        The convention isn't in the naming PDF - it's what 98% of the team's own worklogs already do.
        """
        person, match_note = self.match_person(who, me) if who else (None, None)
        per: dict[str, dict] = {}
        rules: Counter = Counter()
        tags_used: Counter = Counter()
        for c in self._worklogs_checked(days, person):
            note = c["note"]
            if note.startswith("["):
                tags_used[note[1:note.find("]")].strip().title() if "]" in note else "?"] += 1
            row = per.setdefault(c["author"]["accountId"], {"name": c["author"]["displayName"], "logs": 0,
                                                            "hours": 0.0, "violations": 0, "rules": Counter(),
                                                            "examples": []})
            row["logs"] += 1
            row["hours"] += c["seconds"] / 3600
            if c["errors"]:
                row["violations"] += 1
                for rule in c["error_rules"]:
                    rules[rule] += 1
                    row["rules"][rule] += 1
                if len(row["examples"]) < 3:
                    row["examples"].append({"key": c["key"], "time": c["time"], "note": note or "(empty)",
                                            "problems": [x.message for x in c["errors"]],
                                            "url": self.jira.browse_url(c["key"])})
        people = []
        for r in per.values():
            r["hours"] = round(r["hours"], 1)
            r["compliance_pct"] = round(100 * (r["logs"] - r["violations"]) / r["logs"])
            r["top_problems"] = [WORKLOG_LABELS[k] for k, _ in r.pop("rules").most_common(2)]
            people.append(r)
        people.sort(key=lambda r: (-r["violations"], r["compliance_pct"]))
        total = sum(r["logs"] for r in people)
        bad = sum(r["violations"] for r in people)
        return {
            "days": days,
            "convention": "[Category] what was done   e.g. [Dev] Add version filter to submissions report",
            "person": person.name if person else "everyone",
            "name_match_note": match_note,
            "worklogs_checked": total,
            "compliant": total - bad,
            "compliance_pct": round(100 * (total - bad) / total) if total else None,
            "people_checked": len(people),
            "people_with_bad_worklogs": sum(1 for p in people if p["violations"]),
            "people_listed": min(MAX_LIST, sum(1 for p in people if p["violations"])),
            "by_rule": [{"rule": k, "label": WORKLOG_LABELS[k], "count": c} for k, c in rules.most_common()],
            "tags_used": dict(tags_used.most_common(10)),
            "people_not_following": [p for p in people if p["violations"]][:MAX_LIST],
            "people_fully_compliant": [p["name"] for p in people if not p["violations"]],
            "note": "Convention inferred from the team's own worklogs (not in the naming PDF). Tags: WORKLOG_TAGS in .env.",
        }

    def worklog_entries(self, days: int = 7, rule: str | None = None, person: str | None = None) -> dict:
        """Drill-down: every worklog from the period that breaks the convention (one rule and/or one person)."""
        who = self.resolve_person(person) if person else None
        rows = []
        for c in self._worklogs_checked(days):
            if not c["errors"] or (rule and rule not in c["error_rules"]):
                continue
            if who and c["author"]["accountId"] != who.account_id:
                continue
            rows.append({"key": c["key"], "summary": c["summary"], "type": c["type"], "status": c["status"],
                         "priority": "", "assignee": c["author"]["displayName"], "components": [], "updated": "",
                         "url": self.jira.browse_url(c["key"]), "note": c["note"], "time": c["time"],
                         "started": f"{c['started']:%d %b}", "problems": [x.message for x in c["errors"]]})
        label = WORKLOG_LABELS.get(rule or "", "Worklogs not following “[Category] what was done”")
        title = " · ".join(b for b in [who.name if who else "", label, f"last {days} days"] if b)
        return self._drill_result(
            title, rows, fallback_jql=f"worklogDate >= -{days}d",
            note="Each row is one worklog; it opens the ticket the time was logged on.",
            ask_prompt=(f"Who logged time without a proper worklog description in the last {days} days"
                        f"{' (' + who.name + ')' if who else ''}, and what should those worklogs say?"))

    def _drill_result(self, title: str, rows: list[dict], fallback_jql: str = "", note: str | None = None,
                      ask_prompt: str | None = None) -> dict:
        """Common shape for click-through lists built from already-checked rows."""
        keys = list(dict.fromkeys(r["key"] for r in rows))
        jql = f"key in ({', '.join(keys[:100])})" if keys else fallback_jql
        if len(keys) > 100:
            note = (note + " " if note else "") + "Open in Jira shows the first 100."
        return {"title": title, "total": len(rows), "issues": rows[: self.DRILL_LIMIT],
                "truncated": len(rows) > self.DRILL_LIMIT, "jql": jql,
                "jira_link": f"{self.jira.base_url}/issues/?jql={quote(jql)}", "note": note, "ask_prompt": ask_prompt}

    # ------------------------------------------------------------------ drill-down (click a chart -> the tickets)
    DRILL_LIMIT = 200          # rows sent to the page
    DRILL_SCAN_LIMIT = 3000    # tickets counted (safety cap; a 90-day bug list is ~460)

    def drilldown(self, kind: str, **p) -> dict:
        """The tickets behind one chart mark.

        kind: bugs_week {week: "YYYY-MM-DD"}            bugs created in that week (Mon..Sun)
              bugs_feature {feature, days, state?}      bugs in one component (state = open|fixed_unreleased|fixed|invalid)
              bugs_state {days, state?}                 all bugs in the period, optionally one state
              sprint_status {status}                    open-sprint issues in one workflow status
              person_active {name}                      a person's active issues
              naming_rule {days, rule?, person?}        tickets whose titles break the naming standard
              worklog_rule {days, rule?, person?}       worklogs that break "[Category] what was done"
              sprint_outcome {sprint, outcome?, ...}    the tickets behind a sprint-report number
        """
        if kind == "naming_rule":
            return self.naming_tickets(int(p.get("days") or 30), p.get("rule") or None, p.get("person") or None)
        if kind == "worklog_rule":
            return self.worklog_entries(int(p.get("days") or 7), p.get("rule") or None, p.get("person") or None)
        state = p.get("state") or None
        proj = self.resolve_project(p["project"]) if p.get("project") else None
        scope = f" AND project = {proj['key']}" if proj else ""
        in_proj = f" · {proj['name']}" if proj else ""
        if kind == "bugs_week":
            start = datetime.strptime(p["week"], "%Y-%m-%d").date()
            end = start + timedelta(days=7)
            jql = f'issuetype = Bug{scope} AND created >= "{start}" AND created < "{end}" ORDER BY created DESC'
            title = f"Bugs reported in the week of {start:%d %b}{in_proj}"
        elif kind in ("bugs_feature", "bugs_state"):
            days = int(p.get("days", 30))
            feature = p.get("feature")
            where = ""
            if kind == "bugs_feature":
                where = " AND component is EMPTY" if feature == "No component" else f" AND component = {jql_quote(feature)}"
            jql = f"issuetype = Bug{scope}{where} AND created >= -{days}d ORDER BY created DESC"
            label = {"open": "open", "fixed_unreleased": "fixed, not released", "fixed": "fixed",
                     "invalid": "invalid"}.get(state or "", "")
            title = (f"{label.capitalize() + ' bugs' if label else 'Bugs'}{' in ' + feature if feature else ''}"
                     f"{in_proj} · last {days} days")
        elif kind == "sprint_status":
            jql = (f"sprint in openSprints() AND status = {jql_quote(p['status'])} AND issuetype != Epic "
                   "ORDER BY priority DESC, updated DESC")
            title = f"Current sprint · {p['status']}"
        elif kind == "person_active":
            person = self.resolve_person(p["name"])
            jql = (f"assignee = {jql_quote(person.account_id)} AND status in ({self._status_list()}) "
                   "AND issuetype != Epic ORDER BY updated DESC")
            title = f"{person.name} · active issues"
        elif kind == "person_open":
            person = self.resolve_person(p["name"])
            jql = (f"assignee = {jql_quote(person.account_id)} AND statusCategory != Done "
                   "AND issuetype != Epic ORDER BY updated DESC")
            title = f"{person.name} · open issues"
        elif kind == "sprint_outcome":
            return self.sprint_tickets(p.get("sprint"), p.get("outcome"), p.get("project"), p.get("person"), p.get("flag"))
        else:
            raise ValueError(f"unknown drill-down kind {kind!r}")

        # Count EVERYTHING (the number must match the chart), but only send the first DRILL_LIMIT rows to the page.
        issues = self.jira.search(jql, ISSUE_FIELDS + ["resolution"], limit=self.DRILL_SCAN_LIMIT)
        hit_scan_limit = len(issues) >= self.DRILL_SCAN_LIMIT
        if state:
            issues = [i for i in issues if bug_state(i) == state]
        rows = [self.slim(i) for i in issues]
        rows.sort(key=lambda r: (_rank(r["status"], STATUS_ORDER), _rank(r["priority"], PRIORITY_ORDER)))
        notes = []
        if state:
            notes.append("Open in Jira shows every state; this list is filtered to the one you clicked.")
        if hit_scan_limit:
            notes.append(f"Only the first {self.DRILL_SCAN_LIMIT} matching tickets were scanned - narrow the period.")
        return {
            "title": title,
            "total": len(rows),
            "issues": rows[: self.DRILL_LIMIT],
            "truncated": len(rows) > self.DRILL_LIMIT,
            "jql": jql,
            "jira_link": f"{self.jira.base_url}/issues/?jql={quote(jql)}",
            "note": " ".join(notes) or None,
        }

    # ------------------------------------------------------------------ 6. generic + lookups
    def search_issues(self, jql: str, limit: int = MAX_LIST) -> dict:
        """Any JQL query (read-only). For questions the other tools don't cover."""
        jql = fix_jql(jql)
        issues = self.jira.search(jql, ISSUE_FIELDS, limit=min(limit, MAX_LIST))
        total = self.jira.count(jql)
        out = {"jql": jql, "total_estimate": total, "shown": len(issues), "issues": [self.slim(i) for i in issues]}
        if not issues:
            out["hint"] = ("0 results. Before saying 'none', check the query: status names are " + ", ".join(
                f'"{w}"' for w in WORKFLOW) + '; statusCategory is "To Do", "In Progress" or "Done"; '
                "epics have no component (use project = KEY); projects use their KEY.")
        return out

    def list_features(self, query: str | None = None) -> dict:
        feats = self.features()
        if query:
            q = query.lower()
            feats = [f for f in feats if q in f["name"].lower() or q in f["project_name"].lower()]
        by_project: dict[str, list[str]] = defaultdict(list)
        for f in feats:
            by_project[f"{f['project_name']} ({f['project']})"].append(f["name"])
        return {"count": len(feats), "features_by_project": dict(by_project)}

    def team(self) -> dict:
        r = self.roster()
        return {"source": r.source, "count": len(r.people),
                "by_role": dict(Counter(p.role for p in r.people)),
                "people": [{"name": p.name, "role": p.role, "team": p.team} for p in r.people]}
