"""DemoJira: a drop-in replacement for the real Jira client that answers from the simulated Acme Labs world.

It overrides only `_request`, so every method of the real client (search, worklogs, changelog_all, ...) works
unchanged and gets Jira-shaped JSON back. No network, no token. The world is rebuilt every hour so "today" keeps
moving, and fully on a new day.

JS comparison: like swapping axios for a mock adapter (msw) that serves realistic responses.
"""

import threading
from datetime import datetime, timedelta, timezone
from urllib.parse import unquote

from ..jira_client import Jira, JiraError
from .jql import ASSOCIATED_FIELD, JQLError, search
from .world import COMPANY, IST, PROJECTS, STATUS_CATEGORY, STATUS_IDS, VIEWER, World
from .jql import CATEGORY_NAMES

SPRINT_FIELD = "customfield_10020"
BASE_URL = "/demo-jira"           # ticket links open the demo's own ticket viewer (served by the app)
INLINE_WORKLOGS = 20              # like Jira: search results carry up to 20 worklogs, the rest via /worklog
INLINE_HISTORY = 100


def ts(dt: datetime | None) -> str | None:
    """Jira timestamp: 2026-11-12T10:15:30.000+0530."""
    if dt is None:
        return None
    dt = dt.astimezone(IST)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}" + dt.strftime("%z")


def agile_ts(dt: datetime | None) -> str | None:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z") if dt else None


def adf(text: str) -> dict:
    return {"type": "doc", "version": 1, "content": [{"type": "paragraph", "content": [{"type": "text", "text": text}]}]} \
        if text else {"type": "doc", "version": 1, "content": []}


class DemoJira(Jira):
    def __init__(self, world: World | None = None, rebuild_every: timedelta | None = timedelta(hours=1)):
        self.base_url = BASE_URL
        self.http = None
        self._sprint_field = None
        self.calls = 0
        self._world = world
        self._built = datetime.now(IST)
        self._rebuild_every = rebuild_every if world is None else None
        self._lock = threading.Lock()

    @property
    def world(self) -> World:
        with self._lock:
            now = datetime.now(IST)
            stale = self._world is None or (self._rebuild_every and (now - self._built > self._rebuild_every
                                                                      or now.date() != self._built.date()))
            if stale:
                self._world, self._built = World(now), now
            return self._world

    def viewer_id(self) -> str:
        return self.world.by_name[VIEWER]

    # ------------------------------------------------------------------ JSON shapes
    def user(self, account_id: str | None) -> dict | None:
        u = self.world.users.get(account_id) if account_id else None
        return u.json() if u else None

    def status(self, name: str) -> dict:
        cat = STATUS_CATEGORY[name]
        return {"name": name, "id": STATUS_IDS[name], "statusCategory": {"key": cat, "name": CATEGORY_NAMES[cat]}}

    def sprint_json(self, project: str, index: int) -> dict:
        sp = self.world.sprints[index]
        return {"id": self.world.board_sprint_id(project, index), "name": sp["name"], "state": sp["state"],
                "boardId": next(b["id"] for b in self.world.boards if b["project"] == project),
                "startDate": agile_ts(sp["start"]), "endDate": agile_ts(sp["end"]),
                **({"completeDate": agile_ts(sp["end"])} if sp["state"] == "closed" else {})}

    def worklog_json(self, w: dict) -> dict:
        return {"id": w["id"], "author": self.user(w["author"]), "updateAuthor": self.user(w["author"]),
                "started": ts(w["started"]), "created": ts(w["created"]), "updated": ts(w["created"]),
                "timeSpentSeconds": w["seconds"], "comment": adf(w["comment"])}

    def comment_json(self, c: dict) -> dict:
        return {"id": c["id"], "author": self.user(c["author"]), "created": ts(c["created"]),
                "updated": ts(c["created"]), "body": adf(c["body"])}

    def history_json(self, h: dict) -> dict:
        return {"id": h["id"], "author": self.user(h["author"]), "created": ts(h["created"]), "items": h["items"]}

    def link_json(self, relation: str, other_key: str) -> dict:
        other = self.world.issues.get(other_key)
        brief = {"key": other_key, "id": other.id if other else "0",
                 "fields": {"summary": other.summary if other else "", "status": self.status(other.status if other else "To Do"),
                            "issuetype": {"name": other.type if other else "Task"}}}
        return {"type": {"name": "Relates", "inward": "relates to", "outward": "relates to"}, "outwardIssue": brief}

    def issue_json(self, i, expand: str | None = None) -> dict:
        w = self.world
        parent = w.issues.get(i.parent) if i.parent else None
        fields = {
            "summary": i.summary,
            "status": self.status(i.status),
            "issuetype": {"name": i.type, "subtask": i.subtask, "id": str(hash(i.type) % 10000)},
            "priority": {"name": i.priority},
            "assignee": self.user(i.assignee),
            "reporter": self.user(i.reporter),
            "creator": self.user(i.reporter),
            "components": [{"name": i.component}] if i.component else [],
            "labels": list(i.labels),
            "parent": {"key": parent.key, "id": parent.id, "fields": {"summary": parent.summary, "status": self.status(parent.status),
                                                                     "issuetype": {"name": parent.type}}} if parent else None,
            "created": ts(i.created), "updated": ts(i.updated),
            "resolutiondate": ts(i.resolved), "resolution": {"name": i.resolution} if i.resolution else None,
            "project": {"key": i.project, "name": PROJECTS[i.project][0], "id": str(list(PROJECTS).index(i.project) + 10000)},
            "description": adf(i.description),
            "comment": {"comments": [self.comment_json(c) for c in i.comments], "total": len(i.comments), "maxResults": len(i.comments)},
            "worklog": {"worklogs": [self.worklog_json(x) for x in i.worklogs[:INLINE_WORKLOGS]], "total": len(i.worklogs),
                        "maxResults": INLINE_WORKLOGS},
            "issuelinks": [self.link_json(rel, other) for rel, other in i.links],
            SPRINT_FIELD: [self.sprint_json(i.project, n) for n in i.sprints] or None,
            ASSOCIATED_FIELD: [self.user(a) for a in sorted(i.involved) if a in w.users] or None,
            "duedate": None,
        }
        out = {"id": i.id, "key": i.key, "self": f"{BASE_URL}/rest/api/3/issue/{i.id}", "fields": fields}
        if expand and "changelog" in expand:
            out["changelog"] = {"startAt": 0, "maxResults": INLINE_HISTORY, "total": len(i.history),
                                "histories": [self.history_json(h) for h in i.history[:INLINE_HISTORY]]}
        return out

    # ------------------------------------------------------------------ routing (the only thing the real client does over HTTP)
    def _request(self, method: str, path: str, params: dict | None = None, json: dict | None = None, **_):
        self.calls += 1
        params = params or {}
        w = self.world
        try:
            if path == "/rest/api/3/search/jql":
                body = json or {}
                found = search(w, body.get("jql", ""), self.viewer_id())
                start = int(body.get("nextPageToken") or 0)
                size = int(body.get("maxResults") or 50)
                page = found[start:start + size]
                more = start + size < len(found)
                return {"issues": [self.issue_json(i, body.get("expand")) for i in page],
                        "nextPageToken": str(start + size) if more else None, "isLast": not more}
            if path == "/rest/api/3/search/approximate-count":
                return {"count": len(search(w, (json or {}).get("jql", ""), self.viewer_id()))}
        except JQLError as e:
            raise JiraError(f"400 on {path}: {e}") from e
        if path == "/rest/api/3/myself":
            return self.user(self.viewer_id())
        if path == "/rest/api/3/user":
            u = self.user(params.get("accountId"))
            if not u:
                raise JiraError(f"404 on {path}: user not found")
            return u
        if path == "/rest/api/3/user/search":
            q = str(params.get("query", "")).lower()
            return [u.json() for u in w.users.values() if q in u.name.lower() or q in u.email.lower()][: int(params.get("maxResults", 20))]
        if path == "/rest/api/3/field":
            return [{"id": "summary", "name": "Summary", "custom": False}, {"id": "status", "name": "Status", "custom": False},
                    {"id": SPRINT_FIELD, "name": "Sprint", "custom": True,
                     "schema": {"type": "array", "custom": "com.pyxis.greenhopper.jira:gh-sprint"}},
                    {"id": ASSOCIATED_FIELD, "name": "Associated Users", "custom": True,
                     "schema": {"type": "array", "items": "user", "custom": "com.atlassian.jira.plugin.system.customfieldtypes:multiuserpicker"}}]
        if path == "/rest/api/3/project/search":
            return {"values": [{"key": k, "name": v[0], "id": str(n + 10000)} for n, (k, v) in enumerate(PROJECTS.items())],
                    "isLast": True}
        if path.startswith("/rest/api/3/project/") and path.endswith("/components"):
            key = path.split("/")[5]
            return [{"name": c, "id": str(n)} for n, c in enumerate(PROJECTS.get(key, ("", {}))[1])]
        if path == "/rest/agile/1.0/board":
            return {"values": [{"id": b["id"], "name": b["name"], "type": b["type"]} for b in w.boards], "isLast": True}
        if path.startswith("/rest/agile/1.0/board/") and path.endswith("/sprint"):
            board = next((b for b in w.boards if str(b["id"]) == path.split("/")[5]), None)
            if not board:
                raise JiraError(f"404 on {path}")
            states = set(str(params.get("state", "active,closed")).split(","))
            return {"values": [self.sprint_json(board["project"], sp["index"]) for sp in w.sprints if sp["state"] in states],
                    "isLast": True}
        if path.startswith("/rest/api/3/issue/"):
            parts = path.split("/")
            issue = w.issues.get(unquote(parts[5]))
            if not issue:
                raise JiraError(f"404 on {path}: Issue does not exist or you do not have permission to see it.")
            tail = parts[6] if len(parts) > 6 else ""
            if tail == "worklog":
                after = datetime.fromtimestamp(int(params.get("startedAfter", 0)) / 1000, tz=timezone.utc)
                return {"worklogs": [self.worklog_json(x) for x in issue.worklogs if x["started"] >= after]}
            if tail == "comment":
                newest = sorted(issue.comments, key=lambda c: c["created"], reverse=True)[: int(params.get("maxResults", 100))]
                return {"comments": [self.comment_json(c) for c in newest]}
            if tail == "changelog":
                start, size = int(params.get("startAt", 0)), int(params.get("maxResults", 100))
                values = issue.history[start:start + size]
                return {"values": [self.history_json(h) for h in values], "startAt": start, "total": len(issue.history),
                        "isLast": start + size >= len(issue.history)}
            if tail == "":
                return self.issue_json(issue, params.get("expand"))
        raise JiraError(f"404 on {path}: not available in the {COMPANY} demo")
