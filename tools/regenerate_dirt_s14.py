"""Refresh DIRT Series 14 snapshots through DRS MCP and ZwiftRacing."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import requests


TOOLS = Path(__file__).resolve().parent
DRS_MCP_URL = "https://dirtracingseries.com/mcp/"
DRS_MCP_TOKEN_ENV = "DRS_MCP_TOKEN"

sys.path.insert(0, str(TOOLS.parent))

from tools.fetch_dirt_roster import BASE_URL, TEAMS_URL, parse_teams
from shared.http_pacing import RequestPacer

MCP_RETRIES = 3


def read_snapshot(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        snapshot = json.load(file)
    if not isinstance(snapshot, dict) or snapshot.get("season") != 14:
        raise ValueError(f"{path} is not a Series 14 snapshot.")
    return snapshot


class DRSMCPClient:
    def __init__(self, token: str, pacer: RequestPacer | None = None):
        if not token or token != token.strip() or token.lower().startswith("bearer "):
            raise ValueError(f"{DRS_MCP_TOKEN_ENV} must contain the raw bearer token.")
        self.pacer = pacer or RequestPacer()
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/event-stream",
        })
        self.next_id = 0
        initialized = self._request("initialize", {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "zwifttools", "version": "1.0"},
        })
        if initialized.get("protocolVersion") != "2025-03-26":
            raise ValueError("DRS MCP negotiated an unsupported protocol version.")
        self._notify("notifications/initialized")

    def _post(self, payload: dict) -> requests.Response:
        for attempt in range(MCP_RETRIES + 1):
            self.pacer.wait()
            self.pacer.started()
            response = self.session.post(DRS_MCP_URL, json=payload, timeout=60)
            if response.status_code != 429 and response.status_code < 500:
                break
            if attempt == MCP_RETRIES:
                break
            self.pacer.defer(response, attempt)
        response.raise_for_status()
        return response

    def _request(self, method: str, params: dict) -> dict:
        self.next_id += 1
        response = self._post(
            {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params}
        )
        content_type = response.headers.get("Content-Type", "")
        if "text/event-stream" in content_type:
            data = next((
                # SSE is always UTF-8; requests falls back to Latin-1 without a charset.
                line[6:] for line in response.content.decode("utf-8").splitlines()
                if line.startswith("data: ")
            ), None)
            if data is None:
                raise ValueError(f"DRS MCP returned no response for {method}.")
            message = json.loads(data)
        else:
            message = response.json()
        if "error" in message:
            error = message["error"]
            raise ValueError(f"DRS MCP {method} failed: {error.get('message', 'unknown error')}")
        result = message.get("result")
        if not isinstance(result, dict):
            raise ValueError(f"DRS MCP returned an invalid response for {method}.")
        return result

    def _notify(self, method: str) -> None:
        self._post({"jsonrpc": "2.0", "method": method, "params": {}})

    def team_detail(self, team_id: int) -> dict:
        result = self._request("tools/call", {
            "name": "drsweb_team_detail",
            "arguments": {"team_id": team_id},
        })
        if result.get("isError"):
            message = next((
                item.get("text", "unknown error") for item in result.get("content", [])
                if item.get("type") == "text"
            ), "unknown error")
            raise ValueError(f"DRS MCP team detail failed for team {team_id}: {message}")
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        text = next((
            item.get("text") for item in result.get("content", [])
            if item.get("type") == "text"
        ), None)
        if not text:
            raise ValueError(f"DRS MCP returned no roster for team {team_id}.")
        detail = json.loads(text)
        if not isinstance(detail, dict):
            raise ValueError(f"DRS MCP returned an invalid roster for team {team_id}.")
        return detail


def load_current_teams() -> list[dict]:
    response = requests.get(TEAMS_URL, timeout=60)
    response.raise_for_status()
    return parse_teams(response.text)


def team_riders(detail: dict, team: dict) -> list[dict]:
    if detail.get("team_id") != team["team_id"] or detail.get("name") != team["name"]:
        raise ValueError(f"DRS MCP team details do not match {team['name']}.")
    roster = detail.get("roster")
    if not isinstance(roster, list):
        raise ValueError(f"DRS MCP returned no roster for {team['name']}.")
    riders = []
    seen = set()
    for member in roster:
        rider_id = member.get("rider_id")
        zwift_id = member.get("zwift_id")
        if type(rider_id) is not int or rider_id <= 0 or rider_id in seen:
            raise ValueError(f"DRS MCP returned an invalid or duplicate rider for {team['name']}.")
        if zwift_id is not None and (type(zwift_id) is not int or zwift_id <= 0):
            raise ValueError(f"DRS MCP returned an invalid Zwift ID for rider {rider_id}.")
        seen.add(rider_id)
        riders.append({
            "rider_id": rider_id,
            "name": member["name"],
            "url": f"{BASE_URL}/riders/profile/{rider_id}/",
            "role": member["role"],
            "zwift_id": zwift_id,
            "profile_fetched": True,
        })
    return riders


def roster_snapshot(teams: list[dict], team_count: int) -> dict:
    riders = [rider for team in teams for rider in team["riders"]]
    unique = {}
    for rider in riders:
        previous = unique.get(rider["rider_id"])
        if previous is not None and previous["zwift_id"] != rider["zwift_id"]:
            raise ValueError(f"Conflicting Zwift IDs for DIRT rider {rider['rider_id']}.")
        unique[rider["rider_id"]] = rider
    return {
        "season": 14,
        "source_url": TEAMS_URL,
        "roster_source": "drs_mcp",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "complete": len(teams) == team_count and all(team["roster_fetched"] for team in teams),
        "team_count": team_count,
        "rosters_fetched": sum(team["roster_fetched"] for team in teams),
        "assignment_count": len(riders),
        "rider_count": len(unique),
        "profiles_fetched": len(unique),
        "missing_zwift_ids": sum(rider["zwift_id"] is None for rider in unique.values()),
        "teams": teams,
    }


def save_snapshot(path: Path, snapshot: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(snapshot, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def collect_mcp_roster(output: Path, request_interval: float = 2) -> dict:
    teams = load_current_teams()
    if not teams:
        raise ValueError("The DIRT team index contains no current-series teams.")
    token = os.environ.get(DRS_MCP_TOKEN_ENV)
    if not token:
        raise ValueError(f"Set {DRS_MCP_TOKEN_ENV} to your DRS MCP bearer token.")
    client = DRSMCPClient(token, RequestPacer(request_interval))

    previous = read_snapshot(output) if output.exists() else {}
    cached = {}
    if previous.get("roster_source") == "drs_mcp":
        cached = {
            team["team_id"]: team
            for team in previous.get("teams", [])
            if team.get("roster_fetched") and isinstance(team.get("riders"), list)
        }

    collected = []
    details = {}
    for team in teams:
        old = cached.get(team["team_id"])
        if old is not None:
            riders = old["riders"]
        else:
            detail = details.get(team["team_id"])
            if detail is None:
                detail = client.team_detail(team["team_id"])
                details[team["team_id"]] = detail
            riders = team_riders(detail, team)
            print(f"{team['name']}: {len(riders)} riders (DRS MCP)", flush=True)
        collected.append({**team, "roster_fetched": True, "riders": riders})
        save_snapshot(output, roster_snapshot(collected, len(teams)))
    snapshot = roster_snapshot(collected, len(teams))
    if not snapshot["complete"]:
        raise ValueError("DRS MCP roster collection did not complete.")
    return snapshot


def collect(script: str, output: Path, *args: str) -> dict:
    snapshot = read_snapshot(output)
    if snapshot.get("complete") is not True:
        print(f"Running {script}; sign in to ZwiftRacing in the browser when prompted.", flush=True)
        subprocess.run(
            [sys.executable, str(TOOLS / script), "--login", "--output", str(output), *args],
            check=True,
        )
        snapshot = read_snapshot(output)
    if snapshot.get("complete") is not True:
        raise ValueError(f"Collection did not complete: {output}")
    return snapshot


def regenerate(root: Path, request_interval: float = 2) -> None:
    staging = root / "race_data" / "dirt_s14_regeneration"
    staging.mkdir(parents=True, exist_ok=True)
    roster_path = staging / "dirt_s14_roster.json"
    stats_path = staging / "dirt_s14_stats.json"

    roster = collect_mcp_roster(roster_path, request_interval)
    expected_ids = {
        str(rider["zwift_id"])
        for team in roster["teams"]
        for rider in team["riders"]
        if rider["zwift_id"] is not None
    }
    if not expected_ids:
        raise ValueError("The collected roster has no Zwift IDs; refusing to publish.")

    stats = collect("fetch_dirt_stats.py", stats_path, "--roster", str(roster_path))
    if stats.get("schema_version") != 1 or set(stats["riders"]) != expected_ids:
        raise ValueError("The collected stats schema or rider IDs do not match the roster; refusing to publish.")

    roster_path.replace(root / roster_path.name)
    stats_path.replace(root / stats_path.name)
    staging.rmdir()
    print(f"Published the Series 14 roster and stats for {len(expected_ids)} Zwift IDs.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--request-interval", type=float, default=2,
        help="Seconds between DRS MCP requests (default: 2).",
    )
    args = parser.parse_args()
    try:
        regenerate(TOOLS.parent, args.request_interval)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(f"Could not regenerate Series 14 snapshots: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
