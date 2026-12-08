"""Download an account's raw activity history from an inclusive anchor activity."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote, urlsplit

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.zwift_auth import get_token_with_password  # noqa: E402
from tools.fetch_tour_of_watopia import (  # noqa: E402
    ZwiftClient,
    identifier,
    write_json,
)

DEFAULT_ANCHOR = "2204324802087403552"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "coaching"


def activity_id(activity: dict) -> int:
    return identifier(activity.get("id_str") or activity.get("id"), "activity ID")


def start_time(activity: dict) -> datetime:
    raw = activity.get("startDate") or activity.get("startDateTime") or activity.get("date")
    if not isinstance(raw, str):
        raise ValueError(f"Activity {activity_id(activity)} has no start timestamp.")
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Activity {activity_id(activity)} has a timezone-free timestamp.")
    return parsed.astimezone(timezone.utc)


def validate_activity(activity: dict, expected_id: int, profile_id: int) -> None:
    if not isinstance(activity, dict) or activity_id(activity) != expected_id:
        raise ValueError(f"Activity ID mismatch for {expected_id}.")
    owner = activity.get("profileId") or (activity.get("profile") or {}).get("id")
    if identifier(owner, "activity owner") != profile_id:
        raise ValueError(f"Activity {expected_id} does not belong to the authenticated account.")


def collect_activities(
    client: ZwiftClient, profile_id: int, anchor: dict, output: Path, page_size: int
) -> list[dict]:
    if page_size <= 0:
        raise ValueError("Page size must be positive.")
    cutoff = start_time(anchor)
    selected = {activity_id(anchor): anchor}
    seen_pages = set()
    offset = 0
    page_number = 0
    # Exhaust the feed: do not assume sorted timestamps or an uncapped page size.
    while True:
        page = client.request(
            "GET", f"profiles/{profile_id}/activities",
            params={"start": offset, "limit": page_size},
        )
        if not isinstance(page, list) or any(not isinstance(row, dict) for row in page):
            raise ValueError("Unexpected activity-list schema.")
        if not page:
            break
        signature = tuple(activity_id(row) for row in page)
        if signature in seen_pages:
            raise ValueError("Activity API repeated a page; cannot verify complete history.")
        seen_pages.add(signature)
        write_json(output / "pages" / f"{page_number:05d}.json", page)
        for row in page:
            row_id = activity_id(row)
            if start_time(row) >= cutoff:
                selected[row_id] = row
        offset += len(page)
        page_number += 1
        print(f"Scanned {offset} activities; {len(selected)} in requested window.", flush=True)
    activities = sorted(selected.values(), key=lambda row: (start_time(row), activity_id(row)))
    write_json(output / "activities.json", activities)
    return activities


def telemetry_path(url: str, expected_id: int) -> str:
    path = urlsplit(url).path
    match = re.fullmatch(rf"(?:/api)?/activities/{expected_id}/file/([^/]+)", path)
    if match is None:
        raise ValueError(f"Unexpected telemetry URL for activity {expected_id}.")
    # Only use the known API host via ZwiftClient, never a supplied URL's host.
    return f"activities/{expected_id}/file/{match.group(1)}"


def fit_url(activity: dict) -> str | None:
    bucket = activity.get("fitFileBucket")
    key = activity.get("fitFileKey")
    if not bucket or not key:
        return None
    if not isinstance(bucket, str) or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*[a-z0-9]", bucket):
        raise ValueError("Unexpected FIT bucket.")
    if not isinstance(key, str):
        raise ValueError("Unexpected FIT file key.")
    return f"https://{bucket}.s3.amazonaws.com/{quote(key, safe='/')}"


def validate_fit(data: bytes) -> None:
    decoded = gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data
    if len(decoded) < 14 or decoded[8:12] != b".FIT":
        raise ValueError("Download is not a FIT file.")


def download_fit(client: ZwiftClient, url: str, path: Path) -> None:
    # S3 downloads must not receive the Zwift bearer token.
    for attempt in range(4):
        client.pacer.wait()
        client.pacer.started()
        response = requests.get(url, timeout=60, allow_redirects=False)
        if response.status_code == 429 or 500 <= response.status_code < 600:
            client.pacer.defer(response, attempt)
            if attempt < 3:
                continue
        response.raise_for_status()
        if response.is_redirect:
            raise ValueError("FIT download unexpectedly redirected.")
        validate_fit(response.content)
        temporary = path.with_suffix(".fit.tmp")
        try:
            temporary.write_bytes(response.content)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return
    raise RuntimeError("FIT retry loop exhausted.")


def export_activity(
    client: ZwiftClient, summary: dict, profile_id: int, output: Path
) -> dict:
    current_id = activity_id(summary)
    directory = output / "activities" / str(current_id)
    directory.mkdir(parents=True, exist_ok=True)
    details_path = directory / "activity.json"
    if details_path.exists():
        details = json.loads(details_path.read_text(encoding="utf-8"))
    else:
        details = client.request("GET", f"activities/{current_id}")
        validate_activity(details, current_id, profile_id)
        write_json(details_path, details)
    validate_activity(details, current_id, profile_id)
    result = {"id": str(current_id), "startDate": start_time(details).isoformat()}
    fitness = details.get("fitnessData") or {}
    full_url = fitness.get("fullDataUrl")
    if fitness.get("status") == "AVAILABLE" and full_url:
        path = directory / "telemetry.json"
        if not path.exists():
            telemetry = client.request("GET", telemetry_path(full_url, current_id))
            if not isinstance(telemetry, dict):
                raise ValueError(f"Unexpected telemetry schema for {current_id}.")
            write_json(path, telemetry)
        else:
            if not isinstance(json.loads(path.read_text(encoding="utf-8")), dict):
                raise ValueError(f"Invalid cached telemetry for {current_id}.")
        result["telemetry"] = "downloaded"
    else:
        result["telemetry"] = "unavailable"
        result["telemetryReason"] = (
            f"fitnessData.status={fitness.get('status')!r}; "
            f"fullDataUrl present={bool(full_url)}"
        )
    url = fit_url(details)
    if url is None:
        result["fit"] = "unavailable"
        result["fitReason"] = "Zwift did not supply fitFileBucket and fitFileKey."
    else:
        path = directory / "activity.fit"
        if path.exists():
            validate_fit(path.read_bytes())
        else:
            download_fit(client, url, path)
        result["fit"] = "downloaded"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since-activity", default=DEFAULT_ANCHOR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--page-size", type=int, default=50)
    args = parser.parse_args(argv)
    username = os.environ.get("ZWIFT_USERNAME")
    password = os.environ.get("ZWIFT_PASSWORD")
    if not username or not password:
        parser.error("Set ZWIFT_USERNAME and ZWIFT_PASSWORD in the terminal running this script.")
    if args.page_size <= 0:
        parser.error("--page-size must be positive.")
    anchor_id = identifier(args.since_activity, "anchor activity ID")
    output = args.output.resolve()
    with requests.Session() as session:
        client = ZwiftClient(session, get_token_with_password(username, password))
        profile = client.request("GET", "profiles/me")
        profile_id = identifier(profile["id"], "profile ID")
        anchor = client.request("GET", f"activities/{anchor_id}")
        validate_activity(anchor, anchor_id, profile_id)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if previous["profileId"] != str(profile_id) or previous["sinceActivity"] != str(anchor_id):
                raise ValueError("Output directory belongs to another account or anchor; choose a new directory.")
        manifest = {
            "profileId": str(profile_id),
            "sinceActivity": str(anchor_id),
            "sinceInclusive": start_time(anchor).isoformat(),
            "startedAt": datetime.now(timezone.utc).isoformat(),
            "complete": False,
            "activities": [],
        }
        write_json(manifest_path, manifest)
        write_json(output / "profile.json", profile)
        write_json(output / "anchor.json", anchor)
        activities = collect_activities(client, profile_id, anchor, output, args.page_size)
        manifest["activityCount"] = len(activities)
        write_json(manifest_path, manifest)
        for index, activity in enumerate(activities, 1):
            result = export_activity(client, activity, profile_id, output)
            manifest["activities"].append(result)
            write_json(manifest_path, manifest)
            print(
                f"{index}/{len(activities)}: {result['id']} "
                f"telemetry={result['telemetry']}, FIT={result['fit']}", flush=True,
            )
        manifest["complete"] = True
        manifest["finishedAt"] = datetime.now(timezone.utc).isoformat()
        manifest["unavailableTelemetry"] = sum(
            row["telemetry"] == "unavailable" for row in manifest["activities"]
        )
        manifest["unavailableFit"] = sum(
            row["fit"] == "unavailable" for row in manifest["activities"]
        )
        write_json(manifest_path, manifest)
        print(
            f"Exported {len(activities)} activities to {output}. "
            f"Unavailable: {manifest['unavailableTelemetry']} telemetry, "
            f"{manifest['unavailableFit']} FIT. See manifest.json for reasons.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except requests.RequestException as error:
        status = error.response.status_code if error.response is not None else "no response"
        print(f"Download failed ({type(error).__name__}, HTTP {status}). Rerun to resume.", file=sys.stderr)
        sys.exit(1)
    except (ValueError, KeyError, OSError) as error:
        print(f"Download failed: {error}. Rerun to resume.", file=sys.stderr)
        sys.exit(1)
