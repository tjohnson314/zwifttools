"""Report new routes, renames, new segments, and route/segment distance changes."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.world_config import WORLD_NAMES


DATA_PATH = Path("zwift_routes/index.json")


def load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_base(base: str) -> list[dict]:
    raw = subprocess.check_output(
        ["git", "show", f"{base}:{DATA_PATH.as_posix()}"],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    )
    return json.loads(raw)


def load_world_routes(base: str | None = None) -> list[dict]:
    if base is None:
        paths = (ROOT / "zwift_routes").glob("*.json")
    else:
        names = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", base, "--", "zwift_routes"],
            cwd=ROOT, text=True, encoding="utf-8",
        )
        paths = (Path(name) for name in names.splitlines())
    routes = []
    for path in sorted(paths):
        if path.name != "video_routes.json" and not (
            path.stem.startswith("world_") and path.stem[6:].isdigit()
        ):
            continue
        if base is None:
            world = json.loads(path.read_text(encoding="utf-8"))
        else:
            raw = subprocess.check_output(
                ["git", "show", f"{base}:{path.as_posix()}"],
                cwd=ROOT, text=True, encoding="utf-8",
            )
            world = json.loads(raw)
        routes.extend(
            {"mapID": world["mapID"], "world": world["world"], **route}
            for route in world["routes"]
        )
    return routes


def segments_by_key(route: dict) -> dict[tuple, dict]:
    seen: Counter = Counter()
    segments = {}
    for segment in route.get("segments", []):
        identifier = segment.get("hash")
        identity = (
            identifier if identifier is not None else segment.get("name", ""),
            segment.get("direction"),
        )
        occurrence = seen[identity]
        seen[identity] += 1
        segments[(*identity, occurrence)] = segment
    return segments


def distance_text(value: int | float | None) -> str:
    return "missing" if value is None else str(value)


def report_detail_changes(previous: list[dict], current: list[dict]) -> None:
    previous_by_key = {key(route): route for route in previous}
    new_segments = []
    route_distances = []
    segment_distances = []
    for route in sorted(current, key=lambda route: (
        route.get("mapID", 0), route.get("name", "").lower(),
    )):
        old_route = previous_by_key.get(key(route))
        if old_route is not None:
            for field in ("distance_m", "leadin_distance_m"):
                before, after = old_route.get(field), route.get(field)
                if before != after:
                    route_distances.append((route, field, before, after))
        old_segments = segments_by_key(old_route or {})
        for segment_key, segment in segments_by_key(route).items():
            old_segment = old_segments.get(segment_key)
            if old_segment is None:
                new_segments.append((route, segment))
                continue
            for field in ("distance_m", "declared_distance_m", "max_distance_m"):
                before, after = old_segment.get(field), segment.get(field)
                if before != after:
                    segment_distances.append((route, segment, field, before, after))

    print("\n| World | Route | New segment | Distance (m) |")
    print("|---|---|---|---:|")
    for route, segment in new_segments:
        print(f"| {world_label(route)} | {route.get('name', '')} | "
              f"{segment.get('name', '')} | {distance_text(segment.get('distance_m'))} |")
    print(f"\n{len(new_segments)} new segment(s)")

    print("\n| World | Route | Distance field | Previous (m) | New (m) |")
    print("|---|---|---|---:|---:|")
    for route, field, before, after in route_distances:
        print(f"| {world_label(route)} | {route.get('name', '')} | {field} | "
              f"{distance_text(before)} | {distance_text(after)} |")
    print(f"\n{len(route_distances)} route distance change(s)")

    print("\n| World | Route | Segment | Distance field | Previous (m) | New (m) |")
    print("|---|---|---|---|---:|---:|")
    for route, segment, field, before, after in segment_distances:
        print(f"| {world_label(route)} | {route.get('name', '')} | "
              f"{segment.get('name', '')} | {field} | "
              f"{distance_text(before)} | {distance_text(after)} |")
    print(f"\n{len(segment_distances)} segment distance change(s)")


def key(route: dict) -> tuple[int, int | str]:
    name_hash = route.get("nameHash")
    return route.get("mapID", 0), name_hash if name_hash is not None else route.get("name", "")


def world_label(route: dict) -> str:
    world = route.get("world", f"world{route.get('mapID', '?')}")
    name = WORLD_NAMES.get(route.get("mapID"))
    return f"{name} ({world})" if name and name != world else world


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD", help="Git revision to compare against.")
    args = parser.parse_args()

    current = {key(route): route for route in load_json(ROOT / DATA_PATH)}
    previous = {key(route): route for route in load_base(args.base)}
    rows = [route for route_key, route in current.items() if route_key not in previous]
    rows.sort(key=lambda route: (route.get("mapID", 0), route.get("name", "").lower()))
    renamed = [
        route for route_key, route in current.items()
        if route_key in previous
        and route.get("name", "") != previous[route_key].get("name", "")
    ]
    renamed.sort(key=lambda route: (route.get("mapID", 0), route.get("name", "").lower()))

    print("| World | Route | Total distance (km) | Total elevation (m) |")
    print("|---|---|---:|---:|")
    last_world = None
    for route in rows:
        world = world_label(route)
        if world != last_world:
            if last_world is not None:
                print()
            last_world = world
        distance_m = (route.get("distance_m") or 0) + (route.get("leadin_distance_m") or 0)
        ascent_m = (route.get("ascent_m") or 0) + (route.get("leadin_ascent_m") or 0)
        print(f"| {world} | {route.get('name', '')} | {distance_m / 1000:.2f} | {ascent_m:.2f} |")
    print(f"\n{len(rows)} new route(s)")
    print("\n| World | Previous name | New name |")
    print("|---|---|---|")
    for route in renamed:
        world = world_label(route)
        old_name = previous[key(route)].get("name", "")
        print(f"| {world} | {old_name} | {route.get('name', '')} |")
    print(f"\n{len(renamed)} renamed route(s)")
    report_detail_changes(load_world_routes(args.base), load_world_routes())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())