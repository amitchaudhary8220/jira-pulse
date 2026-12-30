"""The public demo: the made-up Acme Labs world, its JQL engine, and the hard chat limits of AUTH_MODE=demo."""

import os
from datetime import datetime, timedelta

import pytest

os.environ.setdefault("JIRA_API_TOKEN", "test")

from jira_pm.demo.client import DemoJira  # noqa: E402
from jira_pm.demo.jql import JQLError, search  # noqa: E402
from jira_pm.demo.world import IST, ON_LEAVE, World  # noqa: E402

NOW = datetime(2026, 11, 20, 15, 0, tzinfo=IST)


@pytest.fixture(scope="module")
def world():
    return World(NOW)


def keys(world, jql, viewer="demo-001"):
    return [i.key for i in search(world, jql, viewer)]


# ------------------------------------------------------------------ the world
def test_world_is_made_up_and_realistic(world):
    assert len(world.issues) > 500 and sum(len(i.worklogs) for i in world.issues.values()) > 2000
    assert all(u.email.endswith("@acme.example") for u in world.users.values())          # can never be real addresses
    text = " ".join(f"{i.summary} {i.description}" for i in world.issues.values()).lower()
    assert "jarvis" not in text and "saral" not in text                                  # nothing from the real company
    assert sum(i.status == "Ready to deploy" for i in world.issues.values()) > 15        # the release bottleneck story
    assert len(world.sprints) == 13 and world.sprints[-1]["state"] == "active"


def test_the_quiet_person_holds_tickets_but_logged_nothing_lately(world):
    aditya = world.by_name[ON_LEAVE]
    recent = [w for i in world.issues.values() for w in i.worklogs
              if w["author"] == aditya and w["started"] > NOW - timedelta(days=11)]
    assert recent == []
    assert any(i.assignee == aditya and i.status == "In Progress" for i in world.issues.values())


def test_same_day_same_world(world):
    again = World(NOW)
    assert list(again.issues) == list(world.issues)
    assert again.issues["PAY-5"].summary == world.issues["PAY-5"].summary


# ------------------------------------------------------------------ the JQL engine
def test_jql_boolean_logic_lists_and_empty(world):
    every = set(world.issues)
    bugs = set(keys(world, "issuetype = Bug"))
    open_bugs = set(keys(world, "issuetype = Bug AND statusCategory != Done"))
    assert open_bugs < bugs < every
    assert set(keys(world, "issuetype = Bug AND NOT statusCategory = Done")) == open_bugs
    assert set(keys(world, "project in (PAY, SHOP)")) == set(keys(world, "project = PAY OR project = SHOP"))
    assert set(keys(world, "project not in (PAY)")) == every - set(keys(world, "project = PAY"))
    assert set(keys(world, "assignee is EMPTY")) == {k for k, i in world.issues.items() if i.assignee is None}
    assert set(keys(world, "(project = PAY OR project = MOB) AND issuetype = Bug")) == \
        {k for k in bugs if world.issues[k].project in ("PAY", "MOB")}


def test_jql_dates_and_order(world):
    found = search(world, "created >= -30d ORDER BY created DESC", "demo-001")
    assert found and all(i.created >= datetime.now(IST) - timedelta(days=30, minutes=1) for i in found)
    assert [i.created for i in found] == sorted((i.created for i in found), reverse=True)
    day = found[0].created.strftime("%Y-%m-%d")
    assert found[0].key in keys(world, f'created >= "{day}" AND created <= "{day}"')     # a whole day, inclusive


def test_jql_history_operators(world):
    sp = world.sprints[-2]
    q = f'assignee WAS "demo-003" DURING ("{sp["start"]:%Y-%m-%d}", "{sp["end"]:%Y-%m-%d}")'
    for k in keys(world, q):
        i = world.issues[k]
        held = [it for h in i.history for it in h["items"] if it["field"] == "assignee" and "demo-003" in (it["from"], it["to"])]
        assert held or i.assignee == "demo-003"
    by_qa = keys(world, 'status CHANGED BY "demo-011"')
    assert by_qa and all(any(h["author"] == "demo-011" and any(it["field"] == "status" for it in h["items"])
                             for h in world.issues[k].history) for k in by_qa)
    assert set(keys(world, 'status CHANGED TO "Released"')) == {k for k, i in world.issues.items()
                                                               if any(it.get("toString") == "Released" for h in i.history for it in h["items"])}


def test_jql_errors_read_like_jira(world):
    with pytest.raises(JQLError, match="does not exist"):
        search(world, "fixVersion = 1.2", "demo-001")
    with pytest.raises(JQLError):
        search(world, "project = ", "demo-001")


def test_demo_client_speaks_jira_rest(world):
    j = DemoJira(world)
    issues = j.search("sprint in openSprints() AND issuetype != Epic", ["summary"], expand="changelog")
    assert issues and issues[0]["fields"]["status"]["statusCategory"]["key"] in ("new", "indeterminate", "done")
    assert "changelog" in issues[0] and j.sprint_field() == "customfield_10020"
    one = issues[0]["key"]
    assert len(j.changelog_all(one)) == len(world.issues[one].history)
    assert j.myself()["emailAddress"].endswith("@acme.example")
    assert j.browse_url(one) == f"/demo-jira/browse/{one}"


# ------------------------------------------------------------------ demo mode safety and chat limits
def test_demo_login_mode_refuses_a_real_jira(monkeypatch):
    from jira_pm.security import AuthConfig
    monkeypatch.delenv("JIRA_MODE", raising=False)
    assert any("JIRA_MODE=demo" in p for p in AuthConfig(mode="demo").problems())
    monkeypatch.setenv("JIRA_MODE", "demo")
    assert not any("JIRA_MODE" in p for p in AuthConfig(mode="demo").problems())
