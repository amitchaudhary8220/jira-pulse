"""A small JQL engine for the demo Jira: parse a JQL string, then test each ticket against it.

Covers what Jira Pulse (and the chat's search_jira tool) writes: AND / OR / NOT / parentheses; = != > >= < <= ~ !~;
IN / NOT IN; IS [NOT] EMPTY; history operators WAS [NOT] [IN] ... DURING/AFTER/BEFORE/ON/BY and
CHANGED [FROM] [TO] [BY] [DURING/AFTER/BEFORE/ON]; functions openSprints(), closedSprints(), currentUser(), now(),
startOfDay/Week/Month/Year(), endOfDay/Week/Month/Year(); relative dates ("-30d", "-2w", "-4h"); ORDER BY.
Anything else raises JQLError with a message like Jira's, so the chat can correct itself.

JS comparison: a tiny recursive-descent parser (tokenize -> AST -> evaluate), like a mini query language in a
search box.
"""

import re
from datetime import datetime, time, timedelta

from .world import IST, PRIORITIES, STATUS_CATEGORY, Issue, World

CATEGORY_NAMES = {"new": "To Do", "indeterminate": "In Progress", "done": "Done"}
ASSOCIATED_FIELD = "customfield_10100"


class JQLError(Exception):
    pass


# ------------------------------------------------------------------ tokens
TOKEN = re.compile(r"""
    \s*(?:
      (?P<str>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
    | (?P<op>!=|>=|<=|!~|=|>|<|~)
    | (?P<punct>[(),])
    | (?P<word>cf\[\d+\]|[^\s(),=!<>~"']+)
    )""", re.X)
KEYWORDS = {"and", "or", "not", "in", "is", "was", "changed", "empty", "null", "order", "by", "asc", "desc",
            "during", "after", "before", "on", "from", "to"}


def tokenize(jql: str) -> list[tuple[str, str]]:
    out, pos = [], 0
    while pos < len(jql):
        if jql[pos:].strip() == "":
            break
        m = TOKEN.match(jql, pos)
        if not m or m.end() == pos:
            raise JQLError(f"Error in the JQL Query: the character '{jql[pos]}' is a reserved JQL character (position {pos}).")
        pos = m.end()
        if m.group("str") is not None:
            raw = m.group("str")[1:-1]
            out.append(("str", re.sub(r"\\(.)", r"\1", raw)))
        elif m.group("op"):
            out.append(("op", m.group("op")))
        elif m.group("punct"):
            out.append((m.group("punct"), m.group("punct")))
        else:
            w = m.group("word")
            out.append(("kw", w.lower()) if w.lower() in KEYWORDS else ("word", w))
    return out


# ------------------------------------------------------------------ parser -> AST (plain tuples)
class Parser:
    def __init__(self, jql: str):
        self.toks = tokenize(jql)
        self.i = 0

    def peek(self, k: int = 0):
        return self.toks[self.i + k] if self.i + k < len(self.toks) else (None, None)

    def take(self):
        t = self.peek()
        self.i += 1
        return t

    def is_kw(self, *words: str, k: int = 0) -> bool:
        t = self.peek(k)
        return t[0] == "kw" and t[1] in words

    def expect(self, kind: str, value: str | None = None):
        t = self.take()
        if t[0] != kind or (value is not None and t[1] != value):
            raise JQLError(f"Error in the JQL Query: Expecting {value or kind} but got '{t[1]}'.")
        return t

    def parse(self):
        tree = None if (self.peek()[0] is None or self.is_kw("order")) else self.or_expr()
        order = []
        if self.is_kw("order"):
            self.take()
            self.expect("kw", "by")
            while True:
                t = self.take()
                if t[0] not in ("word", "str"):
                    raise JQLError("Error in the JQL Query: Expecting a field name after ORDER BY.")
                direction = "asc"
                if self.is_kw("asc", "desc"):
                    direction = self.take()[1]
                order.append((t[1].lower(), direction))
                if self.peek()[0] != ",":
                    break
                self.take()
        if self.peek()[0] is not None:
            raise JQLError(f"Error in the JQL Query: unexpected '{self.peek()[1]}'.")
        return tree, order

    def or_expr(self):
        node = self.and_expr()
        while self.is_kw("or"):
            self.take()
            node = ("or", node, self.and_expr())
        return node

    def and_expr(self):
        node = self.not_expr()
        while self.is_kw("and"):
            self.take()
            node = ("and", node, self.not_expr())
        return node

    def not_expr(self):
        if self.is_kw("not"):
            self.take()
            return ("not", self.not_expr())
        if self.peek()[0] == "(":
            self.take()
            node = self.or_expr()
            self.expect(")")
            return node
        return self.clause()

    def value(self):
        t = self.take()
        if t[0] == "(":                                   # a list
            items = []
            while self.peek()[0] != ")":
                items.append(self.value())
                if self.peek()[0] == ",":
                    self.take()
            self.take()
            return ("list", items)
        if t[0] == "word" and self.peek()[0] == "(":       # a function call
            self.take()
            args = []
            while self.peek()[0] != ")":
                a = self.take()
                if a[0] not in ("word", "str"):
                    raise JQLError(f"Error in the JQL Query: bad argument '{a[1]}' for {t[1]}().")
                args.append(a[1])
                if self.peek()[0] == ",":
                    self.take()
            self.take()
            return ("fn", t[1], args)
        if t[0] == "kw" and t[1] in ("empty", "null"):
            return ("empty",)
        if t[0] in ("word", "str"):
            return ("lit", t[1])
        raise JQLError(f"Error in the JQL Query: Expecting a value but got '{t[1]}'.")

    def predicates(self) -> dict:
        preds = {}
        while self.is_kw("during", "after", "before", "on", "by", "from", "to"):
            kw = self.take()[1]
            preds[kw] = self.value()
        return preds

    def clause(self):
        t = self.take()
        if t[0] not in ("word", "str"):
            raise JQLError(f"Error in the JQL Query: Expecting a field name but got '{t[1]}'.")
        fld = t[1].lower()
        if self.is_kw("is"):
            self.take()
            neg = False
            if self.is_kw("not"):
                self.take()
                neg = True
            v = self.value()
            if v[0] != "empty":
                raise JQLError("Error in the JQL Query: IS only works with EMPTY or NULL.")
            return ("isempty", fld, neg)
        if self.is_kw("not") and self.is_kw("in", k=1):
            self.take(), self.take()
            return ("cmp", fld, "not in", self.value())
        if self.is_kw("in"):
            self.take()
            return ("cmp", fld, "in", self.value())
        if self.is_kw("was"):
            self.take()
            neg = op_in = False
            if self.is_kw("not"):
                self.take()
                neg = True
            if self.is_kw("in"):
                self.take()
                op_in = True
            v = self.value()
            return ("was", fld, neg, op_in, v, self.predicates())
        if self.is_kw("changed"):
            self.take()
            return ("changed", fld, self.predicates())
        op = self.take()
        if op[0] != "op":
            raise JQLError(f"Error in the JQL Query: Expecting an operator after '{t[1]}' but got '{op[1]}'.")
        return ("cmp", fld, op[1], self.value())


# ------------------------------------------------------------------ evaluation
RELATIVE = re.compile(r"^([+-]?)(\d+)\s*([yMwdhm])$")


class Evaluator:
    def __init__(self, world: World, viewer: str):
        self.w = world
        self.viewer = viewer
        self.now = datetime.now(IST)

    # ---- values
    def shift(self, base: datetime, spec: str, unit: str) -> datetime:
        if not spec:
            return base
        m = re.match(r"^([+-]?\d+)([yMwdhm]?)$", spec.strip())
        if not m:
            raise JQLError(f"Error in the JQL Query: bad offset '{spec}'.")
        n, u = int(m.group(1)), m.group(2) or unit
        if u == "y":
            return base.replace(year=base.year + n)
        if u == "M":
            month = base.month - 1 + n
            return base.replace(year=base.year + month // 12, month=month % 12 + 1, day=1)
        return base + {"w": timedelta(weeks=n), "d": timedelta(days=n), "h": timedelta(hours=n), "m": timedelta(minutes=n)}[u]

    def date_fn(self, name: str, args: list[str]) -> datetime:
        n = name.lower()
        today = datetime.combine(self.now.date(), time(0), IST)
        if n == "now":
            return self.now
        unit = {"day": "d", "week": "w", "month": "M", "year": "y"}
        for kind in unit:
            if n in (f"startof{kind}", f"endof{kind}"):
                if kind == "day":
                    base = today
                elif kind == "week":
                    base = today - timedelta(days=(today.weekday() + 1) % 7)   # Jira weeks start on Sunday
                elif kind == "month":
                    base = today.replace(day=1)
                else:
                    base = today.replace(month=1, day=1)
                base = self.shift(base, args[0] if args else "", unit[kind])
                if n.startswith("end"):
                    base = self.shift(base, "1", unit[kind]) - timedelta(microseconds=1)
                return base
        raise JQLError(f"Error in the JQL Query: Unable to find JQL function '{name}()'.")

    def as_date(self, v) -> tuple[datetime, bool]:
        """(moment, date_only)."""
        if v[0] == "fn":
            return self.date_fn(v[1], v[2]), False
        if v[0] != "lit":
            raise JQLError("Error in the JQL Query: Expecting a date.")
        s = v[1].strip()
        m = RELATIVE.match(s)
        if m:
            sign = -1 if m.group(1) == "-" else 1
            return self.shift(self.now, f"{sign * int(m.group(2))}{m.group(3)}", "d"), False
        for fmt, date_only in (("%Y-%m-%d %H:%M", False), ("%Y/%m/%d %H:%M", False), ("%Y-%m-%d", True), ("%Y/%m/%d", True)):
            try:
                return datetime.strptime(s, fmt).replace(tzinfo=IST), date_only
            except ValueError:
                pass
        raise JQLError(f"Error in the JQL Query: Date value '{s}' for field is invalid. Valid formats include: "
                       f"'yyyy/MM/dd HH:mm', 'yyyy-MM-dd HH:mm', 'yyyy/MM/dd', 'yyyy-MM-dd', or a period format e.g. '-5d'.")

    def scalars(self, v) -> list:
        """Literal values of a right-hand side (functions resolved). Users stay as text; matched later."""
        if v[0] == "list":
            return [x for item in v[1] for x in self.scalars(item)]
        if v[0] == "lit":
            return [v[1]]
        if v[0] == "fn":
            n = v[1].lower()
            if n == "currentuser":
                return [self.viewer]
            if n in ("opensprints", "closedsprints"):
                state = "active" if n == "opensprints" else "closed"
                return [str(self.w.board_sprint_id(b["project"], sp["index"])) for sp in self.w.sprints
                        if sp["state"] == state for b in self.w.boards]
            return [self.date_fn(v[1], v[2])]
        if v[0] == "empty":
            return []
        raise JQLError("Error in the JQL Query: bad value.")

    # ---- fields
    USER_FIELDS = {"assignee", "reporter", "creator", "worklogauthor", ASSOCIATED_FIELD, "cf[10100]", "associated users"}
    DATE_FIELDS = {"created", "createddate", "updated", "updateddate", "resolved", "resolutiondate", "worklogdate"}
    TEXT_FIELDS = {"summary", "description", "comment", "text"}

    def user_match(self, account_id: str | None, value) -> bool:
        if account_id is None:
            return False
        if isinstance(value, datetime):
            return False
        u = self.w.users.get(account_id)
        s = str(value).strip().lower()
        return s == account_id.lower() or bool(u and s in (u.name.lower(), u.email.lower(), u.email.split("@")[0]))

    def values(self, issue: Issue, fld: str) -> list:
        f = fld.lower()
        if f == "project":
            return [issue.project]
        if f in ("issuetype", "type"):
            return [issue.type]
        if f == "status":
            return [issue.status]
        if f == "statuscategory":
            return [issue.category]
        if f in ("assignee", "reporter", "creator"):
            who = issue.assignee if f == "assignee" else issue.reporter
            return [who] if who else []
        if f in ("component", "components"):
            return [issue.component] if issue.component else []
        if f == "labels":
            return list(issue.labels)
        if f == "priority":
            return [issue.priority]
        if f == "resolution":
            return [issue.resolution] if issue.resolution else []
        if f == "parent":
            return [issue.parent] if issue.parent else []
        if f in ("key", "issuekey", "id"):
            return [issue.key, issue.id]
        if f == "sprint":
            return [s for i in issue.sprints for s in (str(self.w.board_sprint_id(issue.project, i)), self.w.sprints[i]["name"])]
        if f in ("created", "createddate"):
            return [issue.created]
        if f in ("updated", "updateddate"):
            return [issue.updated]
        if f in ("resolved", "resolutiondate"):
            return [issue.resolved] if issue.resolved else []
        if f == "worklogauthor":
            return sorted({w["author"] for w in issue.worklogs})
        if f == "worklogdate":
            return [w["started"] for w in issue.worklogs]
        if f in (ASSOCIATED_FIELD, "cf[10100]", "associated users"):
            return sorted(issue.involved)
        if f == "summary":
            return [issue.summary]
        if f == "description":
            return [issue.description]
        if f == "comment":
            return [c["body"] for c in issue.comments]
        if f == "text":
            return [issue.summary, issue.description, *(c["body"] for c in issue.comments)]
        raise JQLError(f"Field '{fld}' does not exist or you do not have permission to view it.")

    def eq(self, f: str, have, want) -> bool:
        if f in self.USER_FIELDS:
            return self.user_match(have, want)
        if f == "statuscategory":
            w = str(want).strip().lower()
            return w in (have, CATEGORY_NAMES[have].lower())
        if f == "resolution" and str(want).lower() == "unresolved":
            return False
        if f == "sprint" and isinstance(want, str):
            return str(have).lower() == want.strip().lower()
        if isinstance(have, datetime):
            d, date_only = self.as_date(("lit", want)) if not isinstance(want, datetime) else (want, False)
            return have.date() == d.date() if date_only else have == d
        return str(have).strip().lower() == str(want).strip().lower()

    def text_match(self, texts: list[str], want: str) -> bool:
        words = [w for w in re.findall(r"[\w']+", want.lower().replace("*", "")) if w]
        hay = " ".join(texts).lower()
        return bool(words) and all(re.search(rf"\b{re.escape(w)}", hay) for w in words)

    def cmp(self, issue: Issue, f: str, op: str, v) -> bool:
        if f == "resolution" and op in ("=", "is") and v[0] == "lit" and v[1].lower() == "unresolved":
            return issue.resolution is None
        if f == "resolution" and op == "!=" and v[0] == "lit" and v[1].lower() == "unresolved":
            return issue.resolution is not None
        have = self.values(issue, f)
        if op in ("~", "!~"):
            if f not in self.TEXT_FIELDS:
                raise JQLError(f"The operator '{op}' is not supported by the '{f}' field.")
            hit = self.text_match(have, str(self.scalars(v)[0]))
            return hit if op == "~" else not hit
        if op in (">", ">=", "<", "<="):
            if f in self.DATE_FIELDS:
                want, date_only = self.as_date(v)
                if date_only and op in (">", "<="):
                    want = want + timedelta(days=1)          # '> 2026-11-01' means after that whole day
                    op = {">": ">=", "<=": "<"}[op]
            elif f == "priority":
                rank = {p.lower(): n for n, p in enumerate(reversed(PRIORITIES))}
                have = [rank[h.lower()] for h in have]
                want = rank.get(str(self.scalars(v)[0]).lower(), -1)
            else:
                raise JQLError(f"The operator '{op}' is not supported by the '{f}' field.")
            test = {">": lambda a: a > want, ">=": lambda a: a >= want, "<": lambda a: a < want, "<=": lambda a: a <= want}[op]
            return any(test(h) for h in have)
        wants = self.scalars(v)
        if f in self.DATE_FIELDS and op in ("=", "!="):
            wants = [self.as_date(("lit", x)) if isinstance(x, str) else (x, False) for x in wants]
            hit = any(h.date() == d.date() if do else h == d for h in have for d, do in wants)
            return hit if op == "=" else (bool(have) and not hit)
        hit = any(self.eq(f, h, w) for h in have for w in wants)
        if op in ("=", "in"):
            return hit
        if op in ("!=", "not in"):
            return bool(have) and not hit
        raise JQLError(f"Error in the JQL Query: unsupported operator '{op}'.")

    # ---- history (WAS / CHANGED)
    def timeline(self, issue: Issue, f: str) -> list[tuple[datetime, datetime, str | None, str | None]]:
        """(from, until, value, set_by) stretches of a field's value over time."""
        field_name = {"assignee": "assignee", "status": "status", "priority": "priority", "sprint": "Sprint"}.get(f)
        if not field_name:
            raise JQLError(f"History searches are not supported for the field '{f}'.")
        changes = [(h["created"], h["author"], it) for h in issue.history for it in h["items"] if it["field"] == field_name]
        key = "from" if f == "assignee" else "fromString"
        tkey = "to" if f == "assignee" else "toString"
        value = changes[0][2][key] if changes else (issue.assignee if f == "assignee" else issue.status if f == "status"
                                                     else issue.priority)
        out, since, by = [], issue.created, issue.reporter
        for when, author, it in changes:
            out.append((since, when, value, by))
            value, since, by = it[tkey], when, author
        out.append((since, self.now, value, by))
        return out

    def window(self, preds: dict) -> tuple[datetime, datetime]:
        lo, hi = datetime.min.replace(tzinfo=IST), datetime.max.replace(tzinfo=IST)
        if "during" in preds:
            v = preds["during"]
            if v[0] != "list" or len(v[1]) != 2:
                raise JQLError("Error in the JQL Query: DURING needs two dates, e.g. DURING (\"2026-11-01\", \"2026-11-14\").")
            lo, _ = self.as_date(v[1][0])
            hi, date_only = self.as_date(v[1][1])
            if date_only:
                hi += timedelta(days=1)
        if "after" in preds:
            lo = max(lo, self.as_date(preds["after"])[0])
        if "before" in preds:
            hi = min(hi, self.as_date(preds["before"])[0])
        if "on" in preds:
            d, _ = self.as_date(preds["on"])
            d = datetime.combine(d.date(), time(0), IST)
            lo, hi = max(lo, d), min(hi, d + timedelta(days=1))
        return lo, hi

    def was(self, issue: Issue, f: str, neg: bool, v, preds: dict) -> bool:
        wants = self.scalars(v)
        lo, hi = self.window(preds)
        by = self.scalars(preds["by"]) if "by" in preds else None
        hit = False
        for start, end, value, setter in self.timeline(issue, f):
            if end < lo or start > hi:
                continue
            if by is not None and not any(self.user_match(setter, b) for b in by):
                continue
            if any(self.hist_eq(f, value, w) for w in wants):
                hit = True
                break
        return not hit if neg else hit

    def hist_eq(self, f: str, value, want) -> bool:
        if f == "assignee":
            return self.user_match(value, want)
        if f == "sprint":
            return str(want).strip().lower() in [n.strip().lower() for n in str(value or "").split(",")]
        return str(value or "").strip().lower() == str(want).strip().lower()

    def changed(self, issue: Issue, f: str, preds: dict) -> bool:
        field_name = {"assignee": "assignee", "status": "status", "priority": "priority", "sprint": "Sprint",
                      "resolution": "resolution"}.get(f)
        if not field_name:
            raise JQLError(f"History searches are not supported for the field '{f}'.")
        lo, hi = self.window(preds)
        by = self.scalars(preds["by"]) if "by" in preds else None
        frm = self.scalars(preds["from"]) if "from" in preds else None
        to = self.scalars(preds["to"]) if "to" in preds else None
        val = (lambda it, k: it[k]) if f == "assignee" else (lambda it, k: it[k + "String"])
        match = (lambda a, b: self.user_match(a, b)) if f == "assignee" else (lambda a, b: str(a or "").lower() == str(b).lower())
        for h in issue.history:
            if not (lo <= h["created"] <= hi):
                continue
            if by is not None and not any(self.user_match(h["author"], b) for b in by):
                continue
            for it in h["items"]:
                if it["field"] != field_name:
                    continue
                if frm is not None and not any(match(val(it, "from"), x) for x in frm):
                    continue
                if to is not None and not any(match(val(it, "to"), x) for x in to):
                    continue
                return True
        return False

    # ---- tree walk
    def test(self, node, issue: Issue) -> bool:
        kind = node[0]
        if kind == "and":
            return self.test(node[1], issue) and self.test(node[2], issue)
        if kind == "or":
            return self.test(node[1], issue) or self.test(node[2], issue)
        if kind == "not":
            return not self.test(node[1], issue)
        if kind == "isempty":
            empty = not self.values(issue, node[1])
            return not empty if node[2] else empty
        if kind == "cmp":
            return self.cmp(issue, node[1], node[2], node[3])
        if kind == "was":
            return self.was(issue, node[1], node[2], node[4], node[5])
        if kind == "changed":
            return self.changed(issue, node[1], node[2])
        raise JQLError("Error in the JQL Query.")

    def sort_key(self, f: str):
        if f in ("created", "updated", "resolved", "resolutiondate"):
            attr = {"resolutiondate": "resolved"}.get(f, f)
            return lambda i: getattr(i, attr) or datetime.min.replace(tzinfo=IST)
        if f == "priority":
            return lambda i: -PRIORITIES.index(i.priority)            # DESC = Highest first, like Jira
        if f in ("key", "id", "issuekey"):
            return lambda i: (i.project, int(i.key.split("-")[1]))
        if f in ("status", "assignee", "summary", "project"):
            return lambda i: str(getattr(i, f) or "")
        raise JQLError(f"Not able to sort using field '{f}'.")


def search(world: World, jql: str, viewer: str) -> list[Issue]:
    tree, order = Parser(jql or "").parse()
    ev = Evaluator(world, viewer)
    found = [i for i in world.issues.values() if tree is None or ev.test(tree, i)]
    for f, direction in reversed(order or [("created", "desc")]):
        found.sort(key=ev.sort_key(f), reverse=direction == "desc")
    return found


__all__ = ["JQLError", "search", "ASSOCIATED_FIELD", "STATUS_CATEGORY"]
