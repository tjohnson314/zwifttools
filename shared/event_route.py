"""Event route previews built from shipped geometry and native arch crossings."""

import json
import math
import re
from functools import lru_cache

import numpy as np

from shared.event_settings import _arch_powerup_pairs, _distribution, _powerup
from shared.surface_map import ROUTE_DIR, get_route, get_world_background


@lru_cache(maxsize=1)
def _arch_catalog():
    with open(ROUTE_DIR / "arches.json", encoding="utf-8") as handle:
        return json.load(handle)["worlds"]


def _award(tags, arch_id):
    overrides = []
    distributions = []
    for tag in tags:
        key, separator, value = tag.partition("=")
        if not separator:
            continue
        if key == "arch_powerup":
            pairs = _arch_powerup_pairs(value)
            if pairs is None:
                return f"Unknown award: unrecognized arch override: {value}"
            overrides.extend(_powerup(powerup_id) for configured_id, powerup_id in pairs
                             if int(configured_id) == arch_id)
        elif key == "powerup_percent":
            distributions.append(_distribution(value))
    if overrides:
        return "Arch override: " + "; ".join(overrides)
    if distributions:
        return "Fallback distribution: " + "; ".join(distributions)
    return "Feather, Aero, or Draft"


def _polyline(points):
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


@lru_cache(maxsize=32)
def _geometry(map_id, route_id, laps=1, distance_m=None):
    try:
        route = get_route(map_id, route_id, mode="race")
    except FileNotFoundError:
        return {"error": "Route geometry is not available in the local catalog."}
    if route is None:
        return {"error": "Route geometry is not available in the local catalog."}
    samples = []
    for leg_name, offset in (("leadin", 0), ("route", route["route_offset_m"])):
        leg = route.get(leg_name)
        if leg:
            samples.extend((distance + offset, altitude, x, y, leg_name)
                           for distance, altitude, x, y in zip(leg["d"], leg["alt"], leg["x"], leg["y"]))
    if len(samples) < 2:
        return {"error": "Route geometry has too few points for a preview."}
    map_samples = samples[:]
    main = route.get("route")
    lap_length = main["d"][-1] - main["d"][0] if main and main.get("d") else 0
    if distance_m is not None:
        if distance_m > samples[-1][0] and lap_length <= 0:
            return {"error": "Route geometry has no positive lap distance for a custom-distance preview."}
        laps = 1 + math.ceil((distance_m - samples[-1][0]) / lap_length) if distance_m > samples[-1][0] else 1
    if laps > 1 and lap_length <= 0:
        return {"error": "Route geometry has no positive lap distance for a multi-lap preview."}
    main_samples = [sample for sample in samples if sample[4] == "route"]
    for lap in range(1, laps):
        samples.extend((distance + lap * lap_length, altitude, x, y, leg)
                       for distance, altitude, x, y, leg in main_samples[1:])
    if distance_m is not None:
        def finish_at_distance(points):
            for index, point in enumerate(points):
                if point[0] > distance_m:
                    if not index:
                        return []
                    previous = points[index - 1]
                    if previous[0] == distance_m:
                        return points[:index]
                    fraction = (distance_m - previous[0]) / (point[0] - previous[0])
                    finish = (distance_m, *(previous[i] + fraction * (point[i] - previous[i])
                                            for i in range(1, 4)), point[4])
                    return [*points[:index], finish]
            return points

        samples = finish_at_distance(samples)
        map_samples = finish_at_distance(map_samples)
        if len(samples) < 2:
            return {"error": "Route geometry has too few points within the custom distance for a preview."}
    distances, altitudes, xs, ys, _ = zip(*samples)
    low, high = min(altitudes), max(altitudes)
    total = distances[-1]
    if total <= 0:
        return {"error": "Route geometry has no positive distance axis."}
    scale = min(840 / (max(xs) - min(xs) or 1), 340 / (max(ys) - min(ys) or 1))
    center_x, center_y = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

    def map_point(x, y):
        return 450 + (x - center_x) * scale, 200 + (y - center_y) * scale

    def profile_point(distance, altitude):
        return 60 + distance / total * 820, 230 - (altitude - low) / (high - low or 1) * 200

    def at(distance):
        return {
            "map": map_point(float(np.interp(distance, distances, xs)), float(np.interp(distance, distances, ys))),
            "profile": profile_point(distance, float(np.interp(distance, distances, altitudes))),
        }

    def repeat_markers(markers, keys):
        for lap in range(laps):
            for marker in markers:
                if any(marker.get(key) is None for key in keys):
                    continue
                on_route = (marker["leg"] == "route" if "leg" in marker
                            else marker[keys[0]] >= route["route_offset_m"])
                if lap and not on_route:
                    continue
                yield {
                    **marker, "lap": lap + 1 if on_route else 0,
                    **{key: marker[key] + lap * lap_length for key in keys},
                }

    paths = {}
    for leg_name in ("leadin", "route"):
        leg_samples = [sample for sample in samples if sample[4] == leg_name]
        paths[leg_name] = {
            "map": _polyline(map_point(sample[2], sample[3]) for sample in map_samples
                             if sample[4] == leg_name),
            "profile": _polyline(profile_point(sample[0], sample[1]) for sample in leg_samples),
        }
    background = get_world_background(map_id)["background"]
    if background:
        image_x, image_y = map_point(0, 0)
        background = {**background, "x": image_x, "y": image_y,
                      "width": background["width"] * scale, "height": background["height"] * scale}
    segments = []
    for segment in repeat_markers(route["segments"], ("start_distance_m", "end_distance_m")):
        start, end = segment["start_distance_m"], segment["end_distance_m"]
        if distance_m is not None and end > total:
            continue
        segments.append({
            "name": segment["name"], "lap": segment["lap"],
            "start_km": start / 1000, "end_km": end / 1000,
            "type": segment["type"],
            "map": _polyline(map_point(point["x"], point["y"]) for point in segment["path"]),
            "profile_x": profile_point(start, low)[0],
            "profile_width": (end - start) / total * 820,
        })
    escalators = []
    for passage in repeat_markers(route.get("escalators", []), ("start_distance_m", "end_distance_m")):
        start, end = passage["start_distance_m"], passage["end_distance_m"]
        if distance_m is not None:
            if start >= total:
                continue
            end = min(end, total)
        passage_distances = [start, *(distance for distance in distances if start < distance < end), end]
        escalators.append({
            "name": passage["name"], "lap": passage["lap"],
            "start_km": start / 1000, "end_km": end / 1000,
            "trainer_slope_percent": passage["trainer_slope_scale"] * 100,
            "map": _polyline(at(distance)["map"] for distance in passage_distances),
            "profile_x": profile_point(start, low)[0],
            "profile_end_x": profile_point(end, low)[0],
            "profile_width": (end - start) / total * 820,
        })
    try:
        passages = _arch_catalog().get(str(map_id), {}).get(str(route_id))
    except FileNotFoundError:
        passages = None
    repeated_arches = []
    # Keep the earlier lap's crossing before sorting rounded seam distances.
    for passage in repeat_markers(passages or [], ("distance_m",)):
        if distance_m is not None and passage["distance_m"] > total:
            continue
        if passage["lap"] > 1 and any(
            arch["lap"] != passage["lap"]
            and arch["entity_name"] == passage["entity_name"]
            and arch["arch_id"] == passage["arch_id"]
            and arch.get("road_id") == passage.get("road_id")
            and arch.get("direction") == passage.get("direction")
            and abs(arch["distance_m"] - passage["distance_m"]) < 0.1
            for arch in repeated_arches
        ):
            continue
        repeated_arches.append(passage)
    arches = []
    for index, passage in enumerate(sorted(repeated_arches, key=lambda arch: arch["distance_m"]), 1):
        arches.append({
            **passage, "number": index, "distance_km": passage["distance_m"] / 1000,
            "effective_id": passage["arch_id"] if passage["arch_id"] is not None else 0,
            **at(passage["distance_m"]),
        })
    return {
        "name": route["name"], "map_id": map_id, "route_id": route_id,
        "paths": paths, "background": background, "segments": segments, "arches": arches,
        "escalators": escalators, "laps": laps, "distance_m": distance_m,
        "arch_error": "Arch crossings are not available in the local catalog." if passages is None else None,
        "total_km": total / 1000, "min_altitude": low, "max_altitude": high,
        "leadin_x": profile_point(route["route_offset_m"], low)[0]
        if route["route_offset_m"] <= total else None,
    }


def build_event_route(map_id, route_id, tag_sets, rules, laps=None, distance_m=None):
    if not all(re.fullmatch(r"[0-9]+", str(value)) for value in (map_id, route_id)):
        return {"error": "A valid mapId and routeId are needed for a route preview."}
    if distance_m is not None and distance_m != "":
        try:
            distance_m = float(distance_m)
        except (TypeError, ValueError, OverflowError):
            return {"error": "A finite non-negative distance is needed for a route preview."}
        if not math.isfinite(distance_m) or distance_m < 0:
            return {"error": "A finite non-negative distance is needed for a route preview."}
    distance_m = distance_m or None
    if distance_m is not None or laps is None or laps == "":
        laps = 1
    if not re.fullmatch(r"[0-9]+", str(laps)):
        return {"error": "A non-negative integer lap count is needed for a route preview."}
    preview = _geometry(int(map_id), int(route_id), int(laps) or 1, distance_m)
    if "error" in preview:
        return preview
    overridden_ids = {
        int(arch_id)
        for _, tags in tag_sets
        for tag in tags if tag.startswith("arch_powerup=")
        for arch_id, _ in (_arch_powerup_pairs(tag.partition("=")[2]) or [])
    }
    visible_arches = [
        arch for arch in preview["arches"]
        if (arch["enabled"] and arch["gives_powerup"]) or arch["effective_id"] in overridden_ids
    ]
    configured_sources = [(title, tags) for title, tags in tag_sets
                          if any(tag.startswith(("arch_powerup=", "powerup_percent=")) for tag in tags)]
    sources = configured_sources or [("Default", [])]
    starting_awards = [
        (title, _powerup(tag.partition("=")[2].strip('"')))
        for title, tags in tag_sets for tag in tags if tag.startswith("starting_powerup=")
    ]
    if "NO_POWERUPS" in rules:
        starting_awards = [("Event/pen rules", "Powerups disabled (NO_POWERUPS)")]
    elif not starting_awards:
        starting_awards = [("Default", "None (no starting_powerup configured)")]
    arches = []
    for arch in visible_arches:
        if "NO_POWERUPS" in rules:
            awards = [("Event/pen rules", "Powerups disabled (NO_POWERUPS)")]
            warning = None
        elif arch["distance_m"] == 0:
            awards = [("Spawn", "None (spawning does not award an arch powerup)")]
            warning = None
        else:
            awards = [(title, _award(tags, arch["effective_id"])) for title, tags in sources]
            warnings = []
            if not arch["enabled"] or not arch["gives_powerup"]:
                warnings.append(
                    "Native data disables this direction or normal powerup awards here. "
                    "Whether the event configuration enables an award is uncertain."
                )
            if any(other["number"] != arch["number"] and
                   abs(other["distance_m"] - arch["distance_m"]) < 0.1
                   for other in visible_arches):
                warnings.append("Multiple native arch entities overlap here; award precedence is unknown.")
            warning = " ".join(warnings) or None
        arches.append({**arch, "number": len(arches) + 1, "awards": awards, "warning": warning})
    return {
        **preview, "arches": arches,
        "starting_awards": starting_awards,
        "identical_tags": len(tag_sets) == 1 and tag_sets[0][0] == "Event and pen powerup tags (identical)",
    }
