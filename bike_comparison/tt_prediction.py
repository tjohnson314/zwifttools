"""Solo event predictions using profile FTP and a fixed 20 kJ W'."""

import math

from bike_comparison.bike_data import get_bike_database
from bike_comparison.pacing_planner import (
    constant_power_time, load_route_map_data, load_route_profile,
    plan_tt_pacing, route_is_loop, truncate_route_profile,
)
from bike_comparison.physics import rider_cda
from shared.route_lookup import get_route_info
from shared.surface_lookup import get_bike_type_for_frame

W_PRIME_J = 20_000.0


def finite_number(value, label, *, allow_zero=False):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite {'non-negative' if allow_zero else 'positive'} number.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} is unavailable or invalid.") from None
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        raise ValueError(f"{label} must be finite and {'non-negative' if allow_zero else 'positive'}.")
    return number


def event_course(event, pen):
    def value(key, default=None):
        return pen[key] if key in pen else event.get(key, default)

    route_id = str(value("routeId"))
    info = get_route_info(route_id)
    if info is None:
        raise ValueError("Event route is unavailable in the local catalog.")
    duration = finite_number(value("durationInSeconds", 0), "Event duration", allow_zero=True)
    if duration:
        raise ValueError("Time-limited events do not have a fixed-distance finish to predict.")
    laps = value("laps", 1)
    if isinstance(laps, bool) or not str(laps).isascii() or not str(laps).isdigit():
        raise ValueError("Event laps must be a non-negative integer.")
    return {
        "route_id": route_id, "route_name": info["name"], "world": info["map"],
        "laps": int(laps) or 1,
        "distance_m": finite_number(value("distanceInMeters", 0), "Event distance", allow_zero=True),
    }


def load_event_course(course):
    route_id = str(course.get("route_id"))
    info = get_route_info(route_id)
    if info is None:
        raise ValueError("Event route is unavailable in the local catalog.")
    laps = course.get("laps")
    if isinstance(laps, bool) or not isinstance(laps, int) or laps < 1:
        raise ValueError("Laps must be a positive integer.")
    distance = finite_number(course.get("distance_m"), "Event distance", allow_zero=True)
    name, world = info["name"], info["map"]
    loop = route_is_loop(name, world, route_id)
    if not distance and laps > 1 and not loop:
        raise ValueError("Multi-lap predictions require a looped route.")
    if distance:
        geometry = load_route_map_data(route_id, name, world, include_leadin=True, mode="race")
        if geometry is None:
            raise ValueError("Race geometry is unavailable for the event route.")
        main = geometry.get("route") or {}
        leadin = geometry.get("leadin") or {}
        if not main.get("d"):
            raise ValueError("Race geometry has no main route.")
        lap_m = main["d"][-1] - main["d"][0]
        leadin_m = leadin["d"][-1] if leadin.get("d") else 0
        if lap_m <= 0:
            raise ValueError("Race geometry has no positive lap distance.")
        needed = max(1, math.ceil((distance - leadin_m) / lap_m))
        if needed > 1 and not loop:
            raise ValueError("Event distance extends beyond the available non-looped route.")
        laps = needed
    route = load_route_profile(route_id, name, world=world, include_leadin=True, laps=laps, mode="race")
    return truncate_route_profile(route, distance) if distance else route


def predict_finish(route, *, cp_w, weight_kg, height_cm):
    cp_w = finite_number(cp_w, "Profile FTP / CP")
    weight_kg = finite_number(weight_kg, "Rider weight")
    height_cm = finite_number(height_cm, "Rider height")
    bike = get_bike_database().get_bike_stats(
        "CanyonSpeedmaxCFR2026", "cadexcadex4spokedisc65", 5,
    )
    if bike is None:
        raise ValueError("The required Canyon Speedmax CFR / Cadex equipment is unavailable.")
    cda = finite_number(rider_cda(height_cm / 100, weight_kg) + bike.cda_bias, "Resulting CdA")
    physics = {
        "rider_weight_kg": weight_kg, "bike_weight_kg": bike.weight_kg, "cda": cda,
        "bike_type": get_bike_type_for_frame(bike.frame_type),
        "crr_reduction": bike.crr_reduction,
    }
    initial = constant_power_time(route, power_w=cp_w, **physics)
    target = cp_w + W_PRIME_J / initial
    plan = plan_tt_pacing(
        route, rider_height_m=height_cm / 100, power_target_w=target, **physics,
    )
    return {
        "cp_w": cp_w, "w_prime_j": W_PRIME_J, "weight_kg": weight_kg, "height_cm": height_cm,
        "initial_time_seconds": initial, "power_target_w": target,
        "total_time_seconds": finite_number(plan.total_time_seconds, "Predicted time"),
        "normalized_power_w": plan.normalized_power_w, "avg_power_w": plan.avg_power_w,
        "distance_km": plan.total_distance_km,
    }
