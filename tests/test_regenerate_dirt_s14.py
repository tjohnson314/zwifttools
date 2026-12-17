import json
from pathlib import Path
import subprocess

import pytest
import requests

from tools import regenerate_dirt_s14 as dirt


ROSTER = {
    "season": 14,
    "complete": True,
    "roster_source": "drs_mcp",
    "teams": [{"riders": [{"zwift_id": 123}, {"zwift_id": None}, {"zwift_id": 123}]}],
}
STATS = {
    "season": 14,
    "schema_version": 1,
    "complete": True,
    "riders": {"123": {"status": "unavailable"}},
}


def test_stats_failure_preserves_published_files_and_resumes(tmp_path, monkeypatch):
    roster = tmp_path / "dirt_s14_roster.json"
    stats = tmp_path / "dirt_s14_stats.json"
    roster.write_text("old roster", encoding="utf-8")
    stats.write_text("old stats", encoding="utf-8")
    calls = []

    def run(command, *, check):
        assert check and "--login" in command
        script = Path(command[1]).name
        calls.append(script)
        assert script == "fetch_dirt_stats.py"
        output = Path(command[command.index("--output") + 1])
        assert output.parent != tmp_path
        staged_roster = Path(command[command.index("--roster") + 1])
        assert staged_roster.parent == output.parent
        assert json.loads(staged_roster.read_text(encoding="utf-8")) == ROSTER
        if not output.exists():
            output.write_text(json.dumps({**STATS, "complete": False}), encoding="utf-8")
            raise subprocess.CalledProcessError(1, command)
        output.write_text(json.dumps(STATS), encoding="utf-8")

    monkeypatch.setattr(dirt.subprocess, "run", run)
    def collect_roster(path, request_interval):
        path.write_text(json.dumps(ROSTER), encoding="utf-8")
        return ROSTER

    monkeypatch.setattr(dirt, "collect_mcp_roster", collect_roster)
    with pytest.raises(subprocess.CalledProcessError):
        dirt.regenerate(tmp_path)
    assert roster.read_text(encoding="utf-8") == "old roster"
    assert stats.read_text(encoding="utf-8") == "old stats"

    dirt.regenerate(tmp_path)
    assert calls == ["fetch_dirt_stats.py", "fetch_dirt_stats.py"]
    assert json.loads(roster.read_text(encoding="utf-8")) == ROSTER
    assert json.loads(stats.read_text(encoding="utf-8")) == STATS
    assert not (tmp_path / "race_data" / "dirt_s14_regeneration").exists()


def test_team_riders_converts_mcp_members_to_roster_records():
    team = {"team_id": 1799, "name": "ATP Krypton"}
    detail = {
        "team_id": 1799,
        "name": "ATP Krypton",
        "roster": [
            {"rider_id": 3984, "name": "Lloyd Jones", "zwift_id": 6008, "role": "Captain"},
            {"rider_id": 9929, "name": "Katie Candiloro", "zwift_id": None, "role": "Rider"},
        ],
    }

    riders = dirt.team_riders(detail, team)

    assert riders == [
        {
            "rider_id": 3984, "name": "Lloyd Jones",
            "url": "https://dirtracingseries.com/riders/profile/3984/",
            "role": "Captain", "zwift_id": 6008, "profile_fetched": True,
        },
        {
            "rider_id": 9929, "name": "Katie Candiloro",
            "url": "https://dirtracingseries.com/riders/profile/9929/",
            "role": "Rider", "zwift_id": None, "profile_fetched": True,
        },
    ]


def test_roster_collection_uses_mcp_once_per_team_and_resumes(tmp_path, monkeypatch):
    teams = [
        {"team_id": 1799, "name": "ATP Krypton", "url": "team-url",
         "time_zone": "US E", "league": "Linguine", "category": "04 Sapphire"},
        {"team_id": 1799, "name": "ATP Krypton", "url": "team-url",
         "time_zone": "US W", "league": "Rotini", "category": "04 Sapphire"},
    ]
    calls = []

    class Client:
        def __init__(self, token, pacer):
            assert token == "test-token"

        def team_detail(self, team_id):
            calls.append(team_id)
            return {
                "team_id": team_id,
                "name": "ATP Krypton",
                "roster": [{
                    "rider_id": 3984, "name": "Lloyd Jones",
                    "zwift_id": 6008, "role": "Captain",
                }],
            }

    monkeypatch.setattr(dirt, "load_current_teams", lambda: teams)
    monkeypatch.setattr(dirt, "DRSMCPClient", Client)
    monkeypatch.setenv("DRS_MCP_TOKEN", "test-token")
    output = tmp_path / "roster.json"

    snapshot = dirt.collect_mcp_roster(output)

    assert snapshot["complete"] is True
    assert snapshot["team_count"] == 2
    assert snapshot["assignment_count"] == 2
    assert snapshot["rider_count"] == 1
    assert calls == [1799]
    assert json.loads(output.read_text(encoding="utf-8"))["complete"] is True


def test_mcp_client_requires_raw_token():
    with pytest.raises(ValueError, match="raw bearer token"):
        dirt.DRSMCPClient("Bearer token")


def test_mcp_post_backs_off_and_retries_after_429(monkeypatch):
    class Pacer:
        def __init__(self):
            self.deferred = []

        def wait(self):
            pass

        def started(self):
            pass

        def defer(self, response, attempt):
            self.deferred.append((response.status_code, attempt))

    def response(status):
        result = requests.Response()
        result.status_code = status
        return result

    statuses = iter([429, 429, 200])
    client = object.__new__(dirt.DRSMCPClient)
    client.pacer = Pacer()
    client.session = type("Session", (), {
        "post": lambda self, *args, **kwargs: response(next(statuses)),
    })()

    assert client._post({}).status_code == 200
    assert client.pacer.deferred == [(429, 0), (429, 1)]

    statuses = iter([429] * (dirt.MCP_RETRIES + 1))
    with pytest.raises(requests.HTTPError):
        client._post({})


def test_mcp_event_stream_is_decoded_as_utf8(monkeypatch):
    payload = {"jsonrpc": "2.0", "id": 1, "result": {"name": "Purple Rain \u2614\ufe0f"}}
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "text/event-stream"
    response._content = f"event: message\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
    client = object.__new__(dirt.DRSMCPClient)
    client.next_id = 0
    monkeypatch.setattr(client, "_post", lambda message: response)

    assert client._request("tools/call", {})["name"] == "Purple Rain \u2614\ufe0f"

def test_completed_stats_for_different_riders_are_not_published(tmp_path, monkeypatch):
    staging = tmp_path / "race_data" / "dirt_s14_regeneration"
    staging.mkdir(parents=True)
    (staging / "dirt_s14_roster.json").write_text(json.dumps(ROSTER), encoding="utf-8")
    (staging / "dirt_s14_stats.json").write_text(
        json.dumps({**STATS, "riders": {"456": {}}}), encoding="utf-8"
    )
    monkeypatch.setattr(dirt, "collect_mcp_roster", lambda path, request_interval: json.loads(
        (path.parent / "dirt_s14_roster.json").read_text(encoding="utf-8")
    ))

    with pytest.raises(ValueError, match="rider IDs do not match"):
        dirt.regenerate(tmp_path)
    assert not (tmp_path / "dirt_s14_roster.json").exists()
    assert not (tmp_path / "dirt_s14_stats.json").exists()
