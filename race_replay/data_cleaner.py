"""
Data cleaning module for race telemetry.

Handles:
- Loading and parsing raw race data
- Aligning start times with race results
- Cutting off cooldown data after finish line
- Route-based distance alignment using ZwiftMap coordinates
- Caching cleaned data
"""

import json
import logging
import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from scipy.interpolate import interp1d
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)


# Bump this version when data cleaning logic changes in a way that invalidates
# previously cached results.  The cache loader will discard stale caches.
CLEANING_VERSION = 42


def _summary_player_id(raw_player_id, rank):
    try:
        if raw_player_id.isascii() and raw_player_id.isdigit():
            return int(raw_player_id)
        value = Decimal(raw_player_id)
        if value.is_finite() and value == value.to_integral_value() and 0 < value <= 2**53 - 1:
            return int(value)
    except (ValueError, InvalidOperation):
        pass
    logger.warning("Ignoring invalid or ambiguous player ID in race summary for rank %s", rank)
    return None


# Grace period after the official race start before a rider is treated as a
# "late joiner".  Riders routinely begin recording / cross the start banner a
# few seconds to tens of seconds after the gun in a normal mass start, so a
# zero-tolerance check misclassifies them.  Genuine late joiners (who ride a
# different lead-in and break altitude alignment) join well beyond this window.
LATE_JOINER_GRACE_SEC = 30

# Map of Strava segment IDs for each route (sourced from ZwiftMap / ZwiftInsider)
# Loaded from route_strava_segments.json
def _load_route_strava_segments() -> Dict[str, int]:
    seg_file = Path(__file__).parent.parent / 'route_strava_segments.json'
    if seg_file.exists():
        with open(seg_file) as f:
            return json.load(f)
    return {}

ROUTE_STRAVA_SEGMENTS = _load_route_strava_segments()


def route_name_to_slug(route_name: str) -> str:
    """Convert a display name to the ASCII route slug used by local caches."""
    ascii_name = unicodedata.normalize('NFKD', route_name).encode(
        'ascii', 'ignore'
    ).decode('ascii')
    return re.sub(r'[^a-z0-9]+', '-', ascii_name.lower()).strip('-')


@dataclass
class RiderData:
    """Cleaned and interpolated rider data."""
    rank: int
    activity_id: str
    name: str
    team: str
    data: pd.DataFrame  # Telemetry data (1-second intervals from Zwift API)
    finish_time_sec: Optional[float]  # Time when rider crossed finish line
    weight_kg: float = 75.0  # Rider weight in kg
    height_cm: Optional[float] = None  # Rider height in cm (from Zwift profile)
    player_id: Optional[int] = None  # Numeric Zwift profile ID
    activity_start_time: Optional[str] = None  # ISO 8601 UTC when activity started
    ttt_time_offset: Optional[float] = None  # Replay clock offset (legacy field name)
    segment_distance_anomaly: bool = False  # Segment distance differs from field (lead-in bug)
    alignment_warning: Optional[str] = None  # Set when the replay clock offset is estimated, not measured


@dataclass
class CleanedRaceData:
    """Complete cleaned race data."""
    race_id: str
    route_name: str
    finish_line_km: float
    riders: List[RiderData]
    elevation_profile: pd.DataFrame  # distance_km, altitude_m
    min_time: float
    max_time: float
    source_activity_id: Optional[str] = None  # Activity ID used to fetch the race
    route_slug: Optional[str] = None  # Route slug for linking to Zwift Insider
    world: Optional[str] = None  # Detected Zwift world (WATOPIA, LONDON, etc.)
    route_geometry_source: Optional[str] = None
    route_latlng: Optional[np.ndarray] = None


def build_replay_route_segments(race_data, world):
    """Place known route segment occurrences on the replay distance axis."""
    from shared.route_lookup import load_route_cache
    from shared.surface_map import get_route, route_is_loop
    from shared.world_config import MAP_TO_WORLD_ID, MAPID_TO_CONFIG, WORLD_ID_TO_MAP
    from shared.zrl_leaderboard import _crossing_time_at_route_position

    map_id = MAP_TO_WORLD_ID.get(world)
    if map_id is None:
        map_id = next((
            map_id for map_id, config_name in MAPID_TO_CONFIG.items()
            if config_name == world
        ), None)
    if map_id is None or not race_data.route_name:
        return []
    route_world = WORLD_ID_TO_MAP.get(map_id)
    route_id = next((
        route_id for route_id, info in (load_route_cache() or {}).items()
        if info['map'] == route_world
        and info['name'].strip().casefold() == race_data.route_name.strip().casefold()
    ), None)
    if route_id is None:
        return []
    route = get_route(map_id, int(route_id))
    if not route or not route['segments'] or not route['route']:
        return []

    main_distance = route['route']['d']
    lap_km = (main_distance[-1] - main_distance[0]) / 1000.0
    leadin_km = (
        route['leadin']['d'][-1] if route['leadin']
        else route['leadin_distance_m']
    ) / 1000.0
    lap_count = 1
    if lap_km > 0 and route_is_loop(map_id, int(route_id)):
        lap_count = max(1, int(np.ceil((race_data.finish_line_km - leadin_km) / lap_km)))

    reference = None
    for rider in sorted(race_data.riders, key=lambda rider: len(rider.data), reverse=True):
        if rider.alignment_warning or not {'lat', 'lng', 'distance_km'}.issubset(rider.data.columns):
            continue
        samples = rider.data[['distance_km', 'lat', 'lng']].dropna().to_numpy(dtype=float)
        if len(samples) >= 2:
            reference = pd.DataFrame({
                'time_sec': samples[:, 0], 'lat': samples[:, 1], 'lng': samples[:, 2],
            })
            break

    def replay_distance(path, position, nominal_km):
        if not path or reference is None:
            return nominal_km
        # Interpolate course distance instead of time, rejecting nearby passes
        # that traverse the same road in the opposite direction.
        crossing = _crossing_time_at_route_position(
            reference, path, position, expected_time_sec=nominal_km, max_lateral_m=100,
        )
        if crossing is not None and abs(crossing - nominal_km) <= 1:
            return crossing
        return nominal_km

    result = []
    for lap in range(lap_count):
        for segment in route['segments']:
            if segment['start_distance_m'] is None or segment['end_distance_m'] is None:
                continue
            nominal_start = segment['start_distance_m'] / 1000.0
            nominal_end = segment['end_distance_m'] / 1000.0
            if lap and nominal_start < leadin_km:
                continue
            path = segment.get('latlng')
            start = replay_distance(path, 0, nominal_start + lap * lap_km)
            end = replay_distance(path, len(path) - 1 if path else 0, nominal_end + lap * lap_km)
            if end <= start or end < 0 or start > race_data.finish_line_km:
                continue
            result.append({
                'segment_id': f"{map_id}:{segment['hash']}",
                'name': segment['name'],
                'type': segment['type'],
                'pass': segment['pass'],
                'lap': lap + 1,
                'start_distance_km': start,
                'end_distance_km': end,
                'latlng': path,
            })
    return sorted(result, key=lambda segment: segment['start_distance_km'])


def haversine(lat1, lng1, lat2, lng2):
    """Calculate distance in meters between two lat/lng points (scalar or array)."""
    R = 6371000  # Earth radius in meters
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lng2 - lng1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def compute_finish_crossing_time(
    times: np.ndarray,
    distances_m: np.ndarray,
    lats: np.ndarray,
    lngs: np.ndarray,
    finish_lat: float,
    finish_lng: float,
    finish_distance_m: float,
    expected_time_sec: Optional[float] = None,
    search_radius_m: float = 500,
    gps_sanity_m: float = 50,
    finish_tangent_latlng: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Return the telemetry-clock time when the rider crosses the finish line.

    Linearly interpolates between consecutive GPS samples. When the local route
    tangent is supplied, the crossing is measured against the route-normal
    finish line; otherwise the closest point on each GPS segment is used.
    ``expected_time_sec`` disambiguates multi-lap routes by selecting the pass
    whose telemetry time is closest to it; when ``None`` the last qualifying
    pass is used.

    ``distances_m``, ``finish_distance_m``, and ``search_radius_m`` remain in
    the public signature for compatibility, but do not determine GPS crossing
    time or route position.

    Returns ``None`` if the finish crossing cannot be determined.
    """
    times = np.asarray(times, dtype=float)
    lats = np.asarray(lats, dtype=float)
    lngs = np.asarray(lngs, dtype=float)
    valid = np.isfinite(times) & np.isfinite(lats) & np.isfinite(lngs)
    times = times[valid]
    lats = lats[valid]
    lngs = lngs[valid]
    if len(times) < 2:
        return None

    lat_scale = np.cos(np.radians(finish_lat))
    target = np.array([finish_lat, finish_lng * lat_scale])
    rider_xy = np.column_stack([lats, lngs * lat_scale])
    candidates = []

    if finish_tangent_latlng is not None:
        tangent = np.asarray(finish_tangent_latlng, dtype=float)
        tangent_xy = np.array([tangent[0], tangent[1] * lat_scale])
        tangent_norm = float(np.linalg.norm(tangent_xy))
        if not np.isfinite(tangent_norm) or tangent_norm == 0:
            return None
        tangent_xy /= tangent_norm
        along = (rider_xy - target) @ tangent_xy
        crossing_indices = np.where(
            (along[:-1] <= 0) & (along[1:] >= 0)
            & (along[1:] > along[:-1])
        )[0]
        for index in crossing_indices:
            fraction = float(-along[index] / (along[index + 1] - along[index]))
            crossing = rider_xy[index] + fraction * (
                rider_xy[index + 1] - rider_xy[index]
            )
            lateral_m = float(np.linalg.norm(crossing - target) * 111_320)
            if lateral_m <= gps_sanity_m:
                crossing_time = float(
                    times[index]
                    + fraction * (times[index + 1] - times[index])
                )
                candidates.append((index, crossing_time, lateral_m))
    else:
        for index in range(len(times) - 1):
            vector = rider_xy[index + 1] - rider_xy[index]
            length_sq = float(np.dot(vector, vector))
            if length_sq == 0:
                continue
            fraction = float(np.clip(
                np.dot(target - rider_xy[index], vector) / length_sq,
                0,
                1,
            ))
            crossing = rider_xy[index] + fraction * vector
            lateral_m = float(np.linalg.norm(crossing - target) * 111_320)
            if lateral_m <= gps_sanity_m:
                crossing_time = float(
                    times[index]
                    + fraction * (times[index + 1] - times[index])
                )
                candidates.append((index, crossing_time, lateral_m))

    if not candidates:
        return None

    passes = []
    current_pass = [candidates[0]]
    for candidate in candidates[1:]:
        previous = current_pass[-1]
        if candidate[0] <= previous[0] + 3 and candidate[1] <= previous[1] + 5:
            current_pass.append(candidate)
        else:
            passes.append(min(current_pass, key=lambda item: item[2]))
            current_pass = [candidate]
    passes.append(min(current_pass, key=lambda item: item[2]))

    if expected_time_sec is not None:
        selected = min(passes, key=lambda item: abs(item[1] - expected_time_sec))
    else:
        selected = max(passes, key=lambda item: item[1])
    return float(selected[1])


def compute_ttt_time_offset(
    times: np.ndarray,
    distances_m: np.ndarray,
    lats: np.ndarray,
    lngs: np.ndarray,
    finish_lat: float,
    finish_lng: float,
    finish_distance_m: float,
    official_time_sec: float,
    search_radius_m: float = 500,
    gps_sanity_m: float = 50,
    finish_tangent_latlng: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Compute a finish-anchored time offset via GPS proximity to the finish.

    Finds the exact moment the rider crosses the finish, then returns
    ``telem_finish - official_time_sec``.  Subtract the returned offset from
    the rider's time array to place their finish crossing at
    ``official_time_sec``.

    Returns ``None`` if the finish crossing cannot be determined.
    """
    telem_finish = compute_finish_crossing_time(
        times, distances_m, lats, lngs,
        finish_lat, finish_lng, finish_distance_m,
        expected_time_sec=official_time_sec,
        search_radius_m=search_radius_m,
        gps_sanity_m=gps_sanity_m,
        finish_tangent_latlng=finish_tangent_latlng,
    )
    if telem_finish is None:
        return None
    return float(telem_finish - official_time_sec)


def infer_loop_finish_distance(
    riders: List[Dict],
    route: 'CalibratedGameRoute',
    max_clock_offset_sec: float = 600.0,
    gps_sanity_m: float = 50.0,
) -> Optional[float]:
    """Infer a multi-lap finish distance from official times and finish GPS."""
    if not route.is_loop or route.lap_distance_m <= 0:
        return None

    lap_counts = []
    finish_lat, finish_lng = route.route_latlng[-1]
    for rider in riders:
        elapsed_ms = rider.get('elapsed_ms')
        df = rider['data']
        if (elapsed_ms is None
                or not {'time_sec', 'distance_km', 'lat', 'lng'}.issubset(df.columns)):
            continue

        official_time_sec = float(elapsed_ms) / 1000.0
        times = df['time_sec'].to_numpy(dtype=float)
        search_indices = np.where(
            np.abs(times - official_time_sec) <= max_clock_offset_sec
        )[0]
        if len(search_indices) == 0:
            continue

        gps_distances = haversine(
            df['lat'].to_numpy(dtype=float)[search_indices],
            df['lng'].to_numpy(dtype=float)[search_indices],
            finish_lat,
            finish_lng,
        )
        valid_crossings = gps_distances < gps_sanity_m
        if not np.any(valid_crossings):
            continue
        valid_indices = search_indices[valid_crossings]
        best_idx = valid_indices[int(np.argmin(
            np.abs(times[valid_indices] - official_time_sec)
        ))]

        crossing_distance_m = float(df['distance_km'].iloc[best_idx]) * 1000
        lap_count = int(round(
            (crossing_distance_m - route.leadin_distance_m)
            / route.lap_distance_m
        ))
        expected_distance_m = (
            route.leadin_distance_m + lap_count * route.lap_distance_m
        )
        if (lap_count >= 1
                and abs(crossing_distance_m - expected_distance_m) < 500):
            lap_counts.append(lap_count)

    if not lap_counts:
        return None

    lap_count, supporting_riders = Counter(lap_counts).most_common(1)[0]
    logger.info(
        "Inferred race finish: %d laps (supported by %d/%d riders)",
        lap_count,
        supporting_riders,
        len(lap_counts),
    )
    return route.leadin_distance_m + lap_count * route.lap_distance_m


def resample_to_integer_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """Resample a rider DataFrame to a clean 1-second grid.

    After a TTT time-offset shift, timestamps are fractional.  This
    interpolates all numeric columns onto integer-second timestamps so
    riders are directly comparable.  Non-numeric columns use
    nearest-preceding-sample lookup.

    The DataFrame must have a ``time_sec`` column (not as the index).
    Returns a new DataFrame; the original is not modified.
    """
    shifted_times = df['time_sec'].values
    int_start = int(np.ceil(shifted_times[0]))
    int_end = int(np.floor(shifted_times[-1]))
    if int_end <= int_start:
        return df

    int_times = np.arange(int_start, int_end + 1, dtype=float)
    resampled = {'time_sec': int_times}
    for col in df.columns:
        if col == 'time_sec':
            continue
        vals = df[col].values
        if np.issubdtype(vals.dtype, np.floating) or np.issubdtype(vals.dtype, np.integer):
            resampled[col] = np.interp(int_times, shifted_times, vals.astype(float))
        else:
            resampled[col] = vals[np.searchsorted(shifted_times, int_times, side='right') - 1]
    return pd.DataFrame(resampled)



@dataclass
class RouteData:
    """Official route path data from ZwiftMap."""
    strava_segment_id: int
    route_slug: str
    route_name: str
    latlng: np.ndarray  # Nx2 array of [lat, lng]
    distance: np.ndarray  # Distance along route in meters
    altitude: np.ndarray  # Altitude in meters
    total_distance_m: float
    kdtree: cKDTree  # For fast nearest-neighbor lookups


@dataclass
class GameRouteProfile:
    """Authoritative route and lead-in geometry profiles from Zwift's assets."""
    name_hash: int
    route_name: str
    map_id: int
    distance_m: float
    leadin_distance_m: float
    leadin_distance: np.ndarray
    leadin_altitude: np.ndarray
    leadin_x: np.ndarray
    leadin_z: np.ndarray
    route_distance: np.ndarray
    route_altitude: np.ndarray
    route_x: np.ndarray
    route_z: np.ndarray


@dataclass
class CalibratedGameRoute:
    """WAD route geometry calibrated to Zwift's exported GPS/elevation axes."""
    route_name: str
    leadin_distance_m: float
    lap_distance_m: float
    leadin_distance: np.ndarray
    leadin_altitude: np.ndarray
    leadin_latlng: np.ndarray
    route_distance: np.ndarray
    route_altitude: np.ndarray
    route_latlng: np.ndarray
    horizontal_p95_m: float

    @property
    def has_leadin(self) -> bool:
        return len(self.leadin_distance) >= 2

    @property
    def is_loop(self) -> bool:
        if len(self.route_latlng) < 2:
            return False
        return bool(haversine(
            self.route_latlng[0, 0], self.route_latlng[0, 1],
            self.route_latlng[-1, 0], self.route_latlng[-1, 1],
        ) < 100)


def load_game_route_profile(
    route_id: Optional[int] = None,
    route_name: Optional[str] = None,
    map_id: Optional[int] = None,
) -> Optional[GameRouteProfile]:
    """Load a WAD-derived route profile, preferring the exact route name hash."""
    base_path = Path(__file__).parent.parent / 'zwift_routes'
    index_path = base_path / 'index.json'
    if not index_path.exists():
        return None

    try:
        with open(index_path, encoding='utf-8') as f:
            index = json.load(f)

        route_id_int = int(route_id) if route_id is not None else None
        route_name_key = route_name.strip().casefold() if route_name else None
        matches = [
            entry for entry in index
            if (route_id_int is not None and entry.get('nameHash') == route_id_int)
            or (
                route_id_int is None
                and route_name_key is not None
                and str(entry.get('name', '')).strip().casefold() == route_name_key
                and (map_id is None or entry.get('mapID') == map_id)
            )
        ]
        if not matches:
            return None

        entry = matches[0]
        with open(base_path / entry['file'], encoding='utf-8') as f:
            world_data = json.load(f)
        route = next(
            item for item in world_data.get('routes', [])
            if item.get('nameHash') == entry.get('nameHash')
        )

        leadin = route.get('leadin') or {'d': [], 'alt': [], 'x': [], 'z': []}
        main = route.get('route') or {'d': [], 'alt': [], 'x': [], 'z': []}

        # WAD vertical geometry is not always physical (Watopia altitudes read
        # ~2x true metres, New York ~1.32x) while horizontal distance is. Scale
        # altitude to physical metres by this world's stored WAD->physical factor
        # so every downstream consumer (world-cal alignment, elevation profile)
        # is to physical scale. The ZwiftMap-calibrate path re-fits altitude and
        # is unaffected; the surface map applies the same factor. A no-op for
        # worlds already at physical scale (factor 1.0).
        from shared.world_config import get_world_altitude_scale
        world_scale = get_world_altitude_scale(int(route['mapID']))
        leadin_alt = np.asarray(leadin['alt'], dtype=float) * world_scale
        route_alt = np.asarray(main['alt'], dtype=float) * world_scale
        leadin_distance = np.asarray(leadin['d'], dtype=float)
        if len(leadin_distance) > 0:
            # Checkpoints can omit the pen approach; anchor their end at the
            # lap join without stretching the recorded checkpoint spacing.
            leadin_distance = leadin_distance + (
                float(route['leadin_distance_m']) - leadin_distance[-1]
            )
        return GameRouteProfile(
            name_hash=int(route['nameHash']),
            route_name=route['name'],
            map_id=int(route['mapID']),
            distance_m=float(route['distance_m']),
            leadin_distance_m=float(route['leadin_distance_m']),
            leadin_distance=leadin_distance,
            leadin_altitude=leadin_alt,
            leadin_x=np.asarray(leadin.get('x', []), dtype=float),
            leadin_z=np.asarray(leadin.get('z', []), dtype=float),
            route_distance=np.asarray(main['d'], dtype=float),
            route_altitude=route_alt,
            route_x=np.asarray(main.get('x', []), dtype=float),
            route_z=np.asarray(main.get('z', []), dtype=float),
        )
    except (OSError, ValueError, KeyError, StopIteration, TypeError, json.JSONDecodeError) as exc:
        logger.warning("Could not load local route profile: %s", exc)
        return None


def calibrate_game_route(
    profile: GameRouteProfile,
    route: RouteData,
    max_horizontal_p95_m: float = 50.0,
) -> Optional[CalibratedGameRoute]:
    """Transform local WAD x/z/altitude onto a ZwiftMap route's GPS axes."""
    if (len(profile.route_distance) < 3
            or len(profile.route_x) != len(profile.route_distance)
            or len(profile.route_z) != len(profile.route_distance)
            or route.total_distance_m <= 0):
        return None

    route_fraction = (route.distance - route.distance[0]) / (
        route.distance[-1] - route.distance[0]
    )
    route_span_m = profile.route_distance[-1] - profile.route_distance[0]
    target_distance = profile.route_distance[0] + route_fraction * route_span_m
    matched_x = np.interp(target_distance, profile.route_distance, profile.route_x)
    matched_z = np.interp(target_distance, profile.route_distance, profile.route_z)
    design = np.column_stack([matched_x, matched_z, np.ones(len(matched_x))])
    if np.linalg.matrix_rank(design) < 3:
        return None

    gps_coefficients = np.linalg.lstsq(design, route.latlng, rcond=None)[0]
    fitted_latlng = design @ gps_coefficients
    horizontal_errors = haversine(
        fitted_latlng[:, 0], fitted_latlng[:, 1],
        route.latlng[:, 0], route.latlng[:, 1],
    )
    horizontal_p95_m = float(np.percentile(horizontal_errors, 95))
    if horizontal_p95_m > max_horizontal_p95_m:
        logger.warning(
            "Local geometry calibration rejected for %s (p95 %.1fm)",
            profile.route_name, horizontal_p95_m,
        )
        return None

    matched_altitude = np.interp(
        target_distance, profile.route_distance, profile.route_altitude
    )
    altitude_design = np.column_stack([
        matched_altitude, np.ones(len(matched_altitude))
    ])
    altitude_scale, altitude_offset = np.linalg.lstsq(
        altitude_design, route.altitude, rcond=None
    )[0]

    def transform_latlng(x: np.ndarray, z: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.empty((0, 2), dtype=float)
        points = np.column_stack([x, z, np.ones(len(x))])
        return points @ gps_coefficients

    return CalibratedGameRoute(
        route_name=profile.route_name,
        leadin_distance_m=profile.leadin_distance_m,
        lap_distance_m=float(route_span_m),
        leadin_distance=profile.leadin_distance,
        leadin_altitude=profile.leadin_altitude * altitude_scale + altitude_offset,
        leadin_latlng=transform_latlng(profile.leadin_x, profile.leadin_z),
        route_distance=profile.route_distance,
        route_altitude=profile.route_altitude * altitude_scale + altitude_offset,
        route_latlng=transform_latlng(profile.route_x, profile.route_z),
        horizontal_p95_m=horizontal_p95_m,
    )


def load_world_calibration(map_id: int) -> Optional[tuple]:
    """Load a world's local-x/z -> GPS affine transform (built for the surface map).

    Returns (coef, p95_m) where latlng = [x, z, 1] @ coef, or None if the world
    has no calibration.
    """
    cal_path = (Path(__file__).parent.parent
                / 'zwift_surfaces' / 'world_gps_calibration.json')
    if not cal_path.exists():
        return None
    try:
        with open(cal_path, encoding='utf-8') as f:
            calibrations = json.load(f)
        entry = calibrations.get(str(int(map_id)))
        if not entry:
            return None
        coef = np.asarray(entry['coef'], dtype=float)
        if coef.shape != (3, 2):
            return None
        return coef, float(entry.get('p95_m', float('nan')))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        logger.warning("Could not load world calibration: %s", exc)
        return None


def calibrate_game_route_from_world(
    profile: GameRouteProfile,
    coef: np.ndarray,
    p95_m: float,
    ref_distance_m: Optional[np.ndarray] = None,
    ref_altitude_m: Optional[np.ndarray] = None,
) -> Optional[CalibratedGameRoute]:
    """Project a WAD route onto GPS using the shared world calibration.

    Unlike ``calibrate_game_route`` (which fits each route to its own ZwiftMap
    GPS trace), this reuses the world-wide affine fit built for the surface map,
    so routes with no Strava/ZwiftMap segment can still be aligned by GPS.

    WAD altitude uses a different vertical datum than Zwift's per-ride telemetry
    (a large constant offset), so when a reference rider's distance/altitude is
    supplied the WAD elevation is shifted onto the telemetry datum.
    """
    if len(profile.route_distance) < 3 or len(profile.route_x) != len(profile.route_distance):
        return None

    def transform_latlng(x: np.ndarray, z: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.empty((0, 2), dtype=float)
        return np.column_stack([x, z, np.ones(len(x))]) @ coef

    altitude_offset = 0.0
    if (ref_distance_m is not None and ref_altitude_m is not None
            and len(ref_distance_m) >= 2):
        full_alt = np.concatenate([profile.leadin_altitude, profile.route_altitude])
        full_dist = np.concatenate([
            profile.leadin_distance,
            profile.leadin_distance_m + profile.route_distance,
        ])
        # Match on absolute distance and ignore any post-finish cool-down
        # samples, which ride off-route and would bias the datum shift.
        in_route = (
            (ref_distance_m >= full_dist.min())
            & (ref_distance_m <= full_dist.max())
        )
        if in_route.sum() >= 2:
            wad_at_ref = np.interp(
                ref_distance_m[in_route], full_dist, full_alt
            )
            altitude_offset = float(
                np.median(ref_altitude_m[in_route] - wad_at_ref)
            )

    return CalibratedGameRoute(
        route_name=profile.route_name,
        leadin_distance_m=profile.leadin_distance_m,
        lap_distance_m=float(
            profile.route_distance[-1] - profile.route_distance[0]
        ),
        leadin_distance=profile.leadin_distance,
        leadin_altitude=profile.leadin_altitude + altitude_offset,
        leadin_latlng=transform_latlng(profile.leadin_x, profile.leadin_z),
        route_distance=profile.route_distance,
        route_altitude=profile.route_altitude + altitude_offset,
        route_latlng=transform_latlng(profile.route_x, profile.route_z),
        horizontal_p95_m=p95_m,
    )


def load_preferred_route_geometry(
    route_id: Optional[int],
    route_name: Optional[str],
    route_slug: Optional[str],
    reference_data: Optional[pd.DataFrame] = None,
) -> tuple[Optional[CalibratedGameRoute], Optional[RouteData], Optional[str]]:
    """Load Zwift WAD geometry first, then fall back to ZwiftMap/Strava."""
    game_profile = None
    if route_id is not None:
        game_profile = load_game_route_profile(
            route_id=route_id,
            route_name=route_name,
        )
    if game_profile is not None:
        world_cal = load_world_calibration(game_profile.map_id)
        if world_cal is not None:
            coef, cal_p95_m = world_cal
            ref_dist_m = ref_alt_m = None
            if reference_data is not None and {
                'distance_km', 'altitude_m'
            }.issubset(reference_data.columns):
                ref_dist_m = (
                    reference_data['distance_km'].to_numpy(dtype=float) * 1000.0
                )
                ref_alt_m = reference_data['altitude_m'].to_numpy(dtype=float)
            calibrated = calibrate_game_route_from_world(
                game_profile,
                coef,
                cal_p95_m,
                ref_distance_m=ref_dist_m,
                ref_altitude_m=ref_alt_m,
            )
            if calibrated is not None:
                return calibrated, None, 'zwift_wad'

    route_data = load_route_data(route_slug) if route_slug else None
    if route_data is None:
        return None, None, None
    calibrated = (
        calibrate_game_route(game_profile, route_data)
        if game_profile is not None
        else None
    )
    return calibrated, route_data, 'zwiftmap_strava'


def load_route_data(route_slug: str) -> Optional[RouteData]:
    """
    Load official route coordinates from ZwiftMap data.
    
    Args:
        route_slug: Route identifier (e.g., 'london-8')
        
    Returns:
        RouteData object or None if not found
    """
    # Check for cached route file
    base_path = Path(__file__).parent.parent / 'zwiftmap_surfaces'
    route_file = base_path / f'{route_slug.replace("-", "_")}_route.json'
    
    if not route_file.exists():
        # Try to fetch from ZwiftMap
        strava_id = ROUTE_STRAVA_SEGMENTS.get(route_slug)
        if not strava_id:
            logger.info("No Strava segment ID known for route: %s", route_slug)
            return None
        
        route_data = fetch_route_from_zwiftmap(strava_id, route_slug)
        if route_data:
            # Save for future use
            with open(route_file, 'w') as f:
                json.dump(route_data, f, indent=2)
        else:
            return None
    else:
        with open(route_file) as f:
            route_data = json.load(f)
    
    # Parse the data
    latlng = np.array([[pt[0], pt[1]] if isinstance(pt, list) else [pt['value'][0], pt['value'][1]] 
                       for pt in route_data['latlng']])
    distance = np.array(route_data['distance'])
    altitude = np.array(route_data['altitude'])
    
    # Build KD-tree for fast nearest-neighbor lookups
    # Use scaled coordinates for better distance approximation
    lat_center = np.mean(latlng[:, 0])
    lng_scale = np.cos(np.radians(lat_center))
    scaled_coords = np.column_stack([latlng[:, 0], latlng[:, 1] * lng_scale])
    kdtree = cKDTree(scaled_coords)
    
    return RouteData(
        strava_segment_id=route_data.get('stravaSegmentId', 0),
        route_slug=route_slug,
        route_name=route_data.get('routeName', route_slug),
        latlng=latlng,
        distance=distance,
        altitude=altitude,
        total_distance_m=distance[-1],
        kdtree=kdtree
    )


def fetch_route_from_zwiftmap(strava_segment_id: int, route_slug: str) -> Optional[Dict]:
    """Fetch route data from ZwiftMap API."""
    import urllib.request
    
    base_url = f"https://zwiftmap.com/strava-segments/{strava_segment_id}"
    
    try:
        with urllib.request.urlopen(f"{base_url}/latlng.json", timeout=10) as resp:
            latlng = json.loads(resp.read().decode())
        with urllib.request.urlopen(f"{base_url}/distance.json", timeout=10) as resp:
            distance = json.loads(resp.read().decode())
        with urllib.request.urlopen(f"{base_url}/altitude.json", timeout=10) as resp:
            altitude = json.loads(resp.read().decode())
        
        return {
            'stravaSegmentId': strava_segment_id,
            'routeSlug': route_slug,
            'routeName': route_slug.replace('-', ' ').title(),
            'totalDistance': distance[-1],
            'pointCount': len(latlng),
            'latlng': latlng,
            'distance': distance,
            'altitude': altitude
        }
    except Exception as e:
        logger.warning("Failed to fetch route data from ZwiftMap: %s", e)
        return None


def project_to_route(route: RouteData, lat: float, lng: float) -> Tuple[float, float]:
    """
    Project a GPS point onto the route path.
    
    Args:
        route: RouteData with KD-tree
        lat, lng: Point to project
        
    Returns:
        (distance_along_route_m, perpendicular_distance_m)
    """
    # Scale longitude for better distance approximation
    lat_center = np.mean(route.latlng[:, 0])
    lng_scale = np.cos(np.radians(lat_center))
    scaled_point = [lat, lng * lng_scale]
    
    # Find nearest point on route
    dist_scaled, idx = route.kdtree.query(scaled_point)
    
    # Get actual distance along route
    route_distance = route.distance[idx]
    
    # Calculate actual perpendicular distance in meters
    nearest_lat = route.latlng[idx, 0]
    nearest_lng = route.latlng[idx, 1]
    perp_distance = haversine(lat, lng, nearest_lat, nearest_lng)
    
    # Refine by interpolating between neighboring points
    if 0 < idx < len(route.distance) - 1:
        # Check if we're between this point and the next or previous
        for neighbor_idx in [idx - 1, idx + 1]:
            n_lat = route.latlng[neighbor_idx, 0]
            n_lng = route.latlng[neighbor_idx, 1]
            
            # Vector from neighbor to current route point
            v_route = np.array([route.latlng[idx, 0] - n_lat, 
                               (route.latlng[idx, 1] - n_lng) * lng_scale])
            # Vector from neighbor to query point
            v_point = np.array([lat - n_lat, (lng - n_lng) * lng_scale])
            
            # Project point onto route segment
            route_len_sq = np.dot(v_route, v_route)
            if route_len_sq > 0:
                t = np.clip(np.dot(v_point, v_route) / route_len_sq, 0, 1)
                if 0 < t < 1:
                    # Interpolate distance
                    d1 = route.distance[neighbor_idx]
                    d2 = route.distance[idx]
                    interpolated_dist = d1 + t * (d2 - d1)
                    
                    # Check if this gives a closer projection
                    proj_lat = n_lat + t * (route.latlng[idx, 0] - n_lat)
                    proj_lng = n_lng + t * (route.latlng[idx, 1] - n_lng)
                    new_perp = haversine(lat, lng, proj_lat, proj_lng)
                    
                    if new_perp < perp_distance:
                        route_distance = interpolated_dist
                        perp_distance = new_perp
    
    return route_distance, perp_distance


def align_riders_to_game_route(
    riders: List[Dict],
    route: CalibratedGameRoute,
    race_start_time: Optional[str] = None,
    detect_late_joiners: bool = True,
) -> tuple:
    """Align riders to a WAD-derived race axis with an optional lead-in."""
    leadin_count = len(route.leadin_distance)
    full_distance = np.concatenate([
        route.leadin_distance,
        route.leadin_distance_m + route.route_distance,
    ])
    full_latlng = np.vstack([route.leadin_latlng, route.route_latlng])
    repeatable = np.arange(len(full_distance)) >= leadin_count

    lat_center = float(np.mean(full_latlng[:, 0]))
    lng_scale = float(np.cos(np.radians(lat_center)))
    scaled_route = np.column_stack([
        full_latlng[:, 0], full_latlng[:, 1] * lng_scale
    ])
    k_actual = min(12, len(full_distance))
    kdtree = cKDTree(scaled_route)

    def parse_epoch(value: Optional[str]) -> Optional[float]:
        if not value:
            return None
        try:
            return datetime.fromisoformat(
                value.replace('+0000', '+00:00').replace('Z', '+00:00')
            ).timestamp()
        except (TypeError, ValueError):
            return None

    race_start_epoch = parse_epoch(race_start_time)

    for rider in riders:
        df = rider['data']
        required_columns = {'lat', 'lng', 'distance_km'}
        if not required_columns.issubset(df.columns) or len(df) == 0:
            continue

        lats = df['lat'].to_numpy(dtype=float)
        lngs = df['lng'].to_numpy(dtype=float)
        raw_distance_km = df['distance_km'].to_numpy(dtype=float)
        raw_traveled_m = (raw_distance_km - raw_distance_km[0]) * 1000
        scaled_points = np.column_stack([lats, lngs * lng_scale])
        kd_distances, kd_indices = kdtree.query(scaled_points, k=k_actual)

        rider_start_epoch = parse_epoch(rider.get('activity_start_time'))
        is_late = bool(
            detect_late_joiners
            and race_start_epoch is not None
            and rider_start_epoch is not None
            and rider_start_epoch > race_start_epoch + LATE_JOINER_GRACE_SEC
        )

        nearest = kd_indices[:, 0]
        deviations = haversine(
            lats, lngs,
            full_latlng[nearest, 0], full_latlng[nearest, 1],
        )
        on_route_threshold_m = max(50.0, route.horizontal_p95_m * 2)
        moving = (
            df['speed_kmh'].to_numpy(dtype=float) > 10
            if 'speed_kmh' in df.columns
            else np.ones(len(df), dtype=bool)
        )
        on_route = deviations < on_route_threshold_m
        if not is_late and not route.has_leadin:
            # The pen approach can overlap a later pass of the main route.
            # Without lead-in checkpoints, trust the odometer until it ends.
            on_route &= raw_traveled_m >= route.leadin_distance_m
        elif not is_late:
            # Lead-in checkpoints omit the pen approach, which can overlap a
            # same-direction later pass (e.g. Three Musketeers). Trust the
            # odometer until the first recorded checkpoint.
            on_route &= raw_traveled_m >= route.leadin_distance[0]
        on_route_indices = np.where(on_route & moving)[0]

        initial_offset = 0.0
        if len(on_route_indices) > 0:
            sample = on_route_indices[:min(30, len(on_route_indices))]
            initial_distance = full_distance[nearest[sample]]
            if not is_late:
                sample_gps_m = kd_distances[sample] * 111_320
                spatially_equivalent = sample_gps_m <= (
                    sample_gps_m[:, :1] + max(10.0, route.horizontal_p95_m)
                )
                initial_distance = np.min(np.where(
                    spatially_equivalent,
                    full_distance[kd_indices[sample]],
                    np.inf,
                ), axis=1)
            offsets = initial_distance - raw_traveled_m[sample]
            if route.is_loop and len(offsets) > 1:
                # Pen samples may match a later, opposite-direction pass.
                # Do not let one early mismatch choose the lap for all samples.
                anchor = offsets[0] if is_late else float(np.median(offsets))
                offsets = offsets + np.round(
                    (anchor - offsets) / route.lap_distance_m
                ) * route.lap_distance_m
            initial_offset = float(np.median(offsets))
        elif is_late:
            sample_count = min(20, len(df))
            initial_offset = float(np.median(
                full_distance[nearest[:sample_count]] - raw_traveled_m[:sample_count]
            ))

        expected_distance = initial_offset + raw_traveled_m
        if route.is_loop:
            extra_distance = max(
                0.0,
                float(np.max(expected_distance))
                - (route.leadin_distance_m + route.lap_distance_m),
            )
            max_extra_lap = int(np.ceil(extra_distance / route.lap_distance_m)) + 1
            lap_numbers = np.arange(max_extra_lap + 1, dtype=float)
        else:
            lap_numbers = np.array([0.0])

        candidate_distance = full_distance[kd_indices]
        variants = (
            candidate_distance[:, :, None]
            + lap_numbers[None, None, :] * route.lap_distance_m
        )
        can_repeat = repeatable[kd_indices][:, :, None]
        valid_variants = (lap_numbers[None, None, :] == 0) | can_repeat
        odometer_difference = np.where(
            valid_variants,
            np.abs(variants - expected_distance[:, None, None]),
            np.inf,
        )
        best_lap = np.argmin(odometer_difference, axis=2)
        odometer_score = np.min(odometer_difference, axis=2)
        gps_score_m = kd_distances * 111_320
        scores = gps_score_m * 10 + odometer_score

        row_indices = np.arange(len(df))
        best_neighbor = np.argmin(scores, axis=1)
        selected_lap = best_lap[row_indices, best_neighbor]
        route_distances = variants[
            row_indices, best_neighbor, selected_lap
        ]
        route_distances[~on_route] = expected_distance[~on_route]

        distance_origin = 0.0 if is_late else initial_offset
        route_distances -= distance_origin

        raw_deltas_m = np.diff(raw_distance_km) * 1000
        smooth = np.empty_like(route_distances)
        smooth[0] = route_distances[0] if is_late else 0.0
        alpha = 0.05
        for idx in range(1, len(smooth)):
            predicted = smooth[idx - 1] + max(raw_deltas_m[idx - 1], 0.0)
            corrected = predicted + alpha * (route_distances[idx] - predicted)
            smooth[idx] = max(smooth[idx - 1], corrected)

        rider['data'] = df.copy()
        rider['data']['distance_km'] = smooth / 1000.0
        rider['data']['route_deviation_m'] = deviations

    return riders, None


def build_game_elevation_profile(
    route: CalibratedGameRoute,
    max_distance_m: float,
) -> pd.DataFrame:
    """Build lead-in plus repeated-lap elevation on the absolute race axis."""
    if route.has_leadin:
        distance_parts = [route.leadin_distance[:-1]]
        altitude_parts = [route.leadin_altitude[:-1]]
    else:
        distance_parts = []
        altitude_parts = []

    distance_parts.append(route.leadin_distance_m + route.route_distance)
    altitude_parts.append(route.route_altitude)
    first_pass_end = route.leadin_distance_m + route.lap_distance_m

    if route.is_loop and max_distance_m > first_pass_end:
        extra_distance_m = max(0.0, max_distance_m - first_pass_end - 100.0)
        extra_laps = int(np.ceil(
            extra_distance_m / route.lap_distance_m
        ))
        for lap in range(1, extra_laps + 1):
            distance_parts.append(
                route.leadin_distance_m
                + route.route_distance[1:]
                + lap * route.lap_distance_m
            )
            altitude_parts.append(route.route_altitude[1:])

    return pd.DataFrame({
        'distance_km': np.concatenate(distance_parts) / 1000.0,
        'altitude_m': np.concatenate(altitude_parts),
    })


def align_profile_distance_to_riders(
    elevation_profile: pd.DataFrame,
    riders: List[Dict],
    max_shift_m: float = 400.0,
) -> pd.DataFrame:
    """Shift the elevation profile's distance axis onto the riders' axis.

    ``align_riders_to_game_route`` rebases each rider's odometer to zero at
    their first recorded sample. Riders typically begin recording ~100 m into
    the lead-in (already moving), while ``build_game_elevation_profile`` starts
    at the true lead-in origin, so the WAD profile sits systematically ahead of
    every rider by that same amount. Using the reference rider's measured
    ``altitude_m`` vs ``distance_km``, we find the distance shift that best
    lines the riders up with the profile and apply it to the profile axis.
    """
    if elevation_profile is None or elevation_profile.empty:
        return elevation_profile
    if 'altitude_m' not in elevation_profile.columns:
        return elevation_profile

    # Pick the rider with the most telemetry as the reference.
    ref = None
    ref_len = 0
    for rider in riders:
        df = rider.get('data')
        if df is None or 'altitude_m' not in df.columns:
            continue
        if len(df) > ref_len:
            ref_len = len(df)
            ref = df
    if ref is None or ref_len < 10:
        return elevation_profile

    prof_dist = elevation_profile['distance_km'].to_numpy(dtype=float)
    prof_alt = elevation_profile['altitude_m'].to_numpy(dtype=float)
    ref_dist = ref['distance_km'].to_numpy(dtype=float)
    ref_alt = ref['altitude_m'].to_numpy(dtype=float)

    # Restrict to samples that fall within the profile's distance span.
    in_route = (ref_dist >= prof_dist.min()) & (ref_dist <= prof_dist.max())
    if in_route.sum() < 10:
        return elevation_profile
    ref_dist = ref_dist[in_route]
    ref_alt = ref_alt[in_route]

    def _residual_std(shift_km: float) -> float:
        prof_at_ref = np.interp(ref_dist + shift_km, prof_dist, prof_alt)
        return float(np.std(ref_alt - prof_at_ref))

    base_std = _residual_std(0.0)
    if base_std < 0.5:
        # Route is essentially flat here — a shift is ill-determined and
        # would not change the display meaningfully.
        return elevation_profile

    shifts_km = np.arange(-max_shift_m, max_shift_m + 1.0, 5.0) / 1000.0
    stds = np.array([_residual_std(s) for s in shifts_km])
    best_idx = int(np.argmin(stds))
    best_shift_km = float(shifts_km[best_idx])
    best_std = float(stds[best_idx])

    # Only apply if the shift yields a clear, meaningful improvement.
    if best_std < 0.8 * base_std and abs(best_shift_km) > 1e-6:
        adjusted = elevation_profile.copy()
        adjusted['distance_km'] = prof_dist - best_shift_km
        logger.info(
            "Aligned elevation profile to riders: shift %.0f m "
            "(residual std %.2f m -> %.2f m)",
            best_shift_km * 1000.0, base_std, best_std,
        )
        return adjusted

    return elevation_profile


def align_riders_to_elevation_profile(
    riders: List[RiderData],
    elevation_profile: pd.DataFrame,
    max_shift_m: float = 400.0,
) -> float:
    """Shift a subgroup's independently rebased distance onto a shared profile."""
    if not riders or elevation_profile is None or elevation_profile.empty:
        return 0.0

    ref = max(riders, key=lambda rider: len(rider.data)).data
    if not {'distance_km', 'altitude_m'}.issubset(ref.columns):
        return 0.0

    profile_distance = elevation_profile['distance_km'].to_numpy(dtype=float)
    profile_altitude = elevation_profile['altitude_m'].to_numpy(dtype=float)
    distance = ref['distance_km'].to_numpy(dtype=float)
    altitude = ref['altitude_m'].to_numpy(dtype=float)
    in_course = (
        (distance >= profile_distance.min() + 0.1)
        & (distance <= profile_distance.max() - 0.1)
    )
    if in_course.sum() < 10:
        return 0.0
    distance = distance[in_course]
    altitude = altitude[in_course]

    def residual_std(shift_km: float) -> float:
        shifted = distance + shift_km
        valid = (
            (shifted >= profile_distance.min())
            & (shifted <= profile_distance.max())
        )
        if valid.sum() < 10:
            return float('inf')
        residual = altitude[valid] - np.interp(
            shifted[valid], profile_distance, profile_altitude
        )
        return float(np.std(residual))

    base_std = residual_std(0.0)
    shifts_km = np.arange(-max_shift_m, max_shift_m + 1.0, 5.0) / 1000.0
    stds = np.array([residual_std(shift) for shift in shifts_km])
    best_idx = int(np.argmin(stds))
    best_shift_km = float(shifts_km[best_idx])
    best_std = float(stds[best_idx])

    if abs(best_shift_km) < 0.02 or best_std >= 0.8 * base_std:
        return 0.0

    for rider in riders:
        rider.data = rider.data.copy()
        rider.data['distance_km'] += best_shift_km
    logger.info(
        "Aligned subgroup riders to shared profile: shift %.0f m "
        "(residual std %.2f m -> %.2f m)",
        best_shift_km * 1000.0, base_std, best_std,
    )
    return best_shift_km


def anchor_profile_altitude(
    elevation_profile: pd.DataFrame,
    route_id: Optional[int],
    riders: List[Dict],
    min_scale_error: float = 0.15,
) -> pd.DataFrame:
    """Deprecated: superseded by applying the per-world WAD->physical altitude
    scale at the source (``load_game_route_profile`` +
    ``shared.world_config.get_world_altitude_scale``). Kept as a no-op pass-through
    for backward compatibility.
    """
    return elevation_profile


def _unwrap_loop_route_distances(
    route_distances: np.ndarray,
    expected_distances: np.ndarray,
    lap_distance_m: float,
) -> np.ndarray:
    """Map repeated loop coordinates onto the nearest cumulative lap."""
    lap_offsets = np.rint(
        (expected_distances - route_distances) / lap_distance_m
    ) * lap_distance_m
    return route_distances + lap_offsets


def align_riders_to_route(riders: List[Dict], route: RouteData, 
                          max_deviation_m: float = 50,
                          leadin_distance_m: Optional[float] = None,
                          race_start_time: Optional[str] = None,
                          detect_late_joiners: bool = True) -> tuple:
    """
    Align all rider GPS coordinates to official route distances.
    Uses vectorized KD-tree queries for performance.
    
    Handles routes that cross over themselves (e.g. Neokyo All Nighter) by
    querying multiple KD-tree neighbors and choosing the one whose route
    distance best matches the expected position based on the rider's raw
    Zwift distance data. This avoids snapping to the wrong segment when
    the route overlaps itself geographically.
    
    On loop routes (start ≈ end), applies global offset unwrapping so all
    riders share the same distance reference frame.
    
    Args:
        riders: List of rider dicts with 'data' DataFrame containing lat/lng
        route: Official route data
        max_deviation_m: Maximum allowed deviation from route (for filtering bad GPS)
        
    Returns:
        Tuple of (riders, loop_start_offset_m) where loop_start_offset_m is the
        route distance (in meters) where the race starts on the Strava segment,
        or None for non-loop routes.
    """
    # Pre-compute scaling factor for longitude
    lat_center = np.mean(route.latlng[:, 0])
    lng_scale = np.cos(np.radians(lat_center))
    
    # Detect if this is a loop route (start ≈ end within 100m)
    start_ll = route.latlng[0]
    end_ll = route.latlng[-1]
    start_end_gap = haversine(start_ll[0], start_ll[1], end_ll[0], end_ll[1])
    is_loop = start_end_gap < 100  # meters
    route_total = route.total_distance_m
    loop_start_offset = None  # Will be set for loop routes
    all_start_offsets = []  # Collect per-rider start offsets for median
    
    # Query more neighbors so we can disambiguate overlapping route sections.
    # On routes that cross over themselves, the geographically closest point
    # may not be on the correct segment — we need alternatives to compare.
    K_NEIGHBORS = 8
    k_actual = min(K_NEIGHBORS, len(route.distance))
    
    rider_projections = []  # Store (route_distances, deviations, raw_dist) per rider

    for rider in riders:
        df = rider['data']
        if 'lat' not in df.columns or 'lng' not in df.columns:
            rider_projections.append(None)
            continue
        
        # Get all rider coordinates
        lats = df['lat'].values
        lngs = df['lng'].values
        
        # Scale coordinates for KD-tree query
        scaled_points = np.column_stack([lats, lngs * lng_scale])
        
        # Batch query - find K nearest route points to handle overlapping segments
        kd_dists, kd_indices = route.kdtree.query(scaled_points, k=k_actual)
        
        # Build expected distance along route from Zwift's raw distance data
        raw_dist_km = df['distance_km'].values if 'distance_km' in df.columns else None
        if raw_dist_km is not None:
            raw_traveled_m = (raw_dist_km - raw_dist_km[0]) * 1000
        else:
            raw_traveled_m = None
        
        # For each rider GPS point, pick the KD-tree neighbor whose route
        # distance best matches the expected position. This correctly
        # handles routes that cross over themselves.
        n_points = len(lats)
        route_distances = np.empty(n_points)
        deviations = np.empty(n_points)
        
        # Compute start offset: account for race lead-in distance.
        # During the lead-in, riders are NOT on the official route, so the
        # first GPS points may be far from any route point. We scan for the
        # first point that is close to the route (<50m) and use its
        # nearest-neighbor route distance vs raw traveled distance to
        # estimate the offset.
        #
        # Late joiners may start directly on the route (no lead-in at all).
        # We first check if the rider's initial GPS points are already on the
        # route; if so, skip the lead-in search entirely.
        #
        # If the known lead-in distance is available (from the WAD route index),
        # we use it to skip ahead to approximately the right index and only
        # search a window around it. This avoids scanning thousands of
        # off-route GPS points on routes with long lead-ins (up to ~12 km).
        
        # Quick check: are the rider's first GPS points already on the route?
        # (Handles late joiners who start mid-race with no lead-in)
        n_quick = min(10, n_points)
        nn_quick = kd_indices[:n_quick, 0]
        quick_devs = haversine(
            lats[:n_quick], lngs[:n_quick],
            route.latlng[nn_quick, 0], route.latlng[nn_quick, 1]
        )
        rider_starts_on_route = np.median(quick_devs) < 50  # most of first 10 pts within 50m
        
        # Determine the search range for finding where the rider joins the route.
        # Prioritize the known lead-in distance when available — it gives a
        # reliable search window even when the start pen is geographically
        # close to the route (e.g. TTT races where riders idle in the pen
        # before their team is released).
        if leadin_distance_m is not None and leadin_distance_m > 50 and raw_traveled_m is not None:
            # Known lead-in: search PAST the lead-in so we only sample points
            # that are on the actual route, not the lead-in.  Many routes have
            # lead-ins that physically overlap the route (e.g. Sand And Sequoias
            # where the lead-in traces the last ~2 km of the loop).  Sampling
            # in the overlap gives a wrong offset because the KD-tree matches
            # to the overlapping route section rather than the route start.
            search_start_m = leadin_distance_m * 1.1
            search_end_m = leadin_distance_m * 2.0
            search_start_idx = int(np.searchsorted(raw_traveled_m, search_start_m))
            search_end_idx = int(np.searchsorted(raw_traveled_m, search_end_m))
            # Clamp and ensure we check at least some points
            search_start_idx = max(0, min(search_start_idx, n_points - 1))
            search_end_idx = min(n_points, max(search_end_idx, search_start_idx + 50))
        elif rider_starts_on_route:
            # No known lead-in but rider is already near the route (late joiner
            # or genuinely no lead-in).
            search_start_idx = 0
            search_end_idx = min(50, n_points)
        else:
            # No known lead-in or very short: search from the beginning
            # Use a generous range to handle up to ~12 km lead-ins (~1200 points)
            search_start_idx = 0
            search_end_idx = min(1500, n_points)
        
        # Compute haversine deviations only for the search range (vectorized)
        search_slice = slice(search_start_idx, search_end_idx)
        nn_indices_search = kd_indices[search_slice, 0]
        geo_devs_search = haversine(
            lats[search_slice], lngs[search_slice],
            route.latlng[nn_indices_search, 0], route.latlng[nn_indices_search, 1]
        )
        close_mask = geo_devs_search < 50  # within 50m of route
        leadin_end_idx = 0  # index where rider first reaches the route
        _targeted_search_ok = False  # whether the targeted search found on-route pts

        def _compute_offset(sample_indices):
            """Compute initial_offset from sample indices, with loop bimodal fix."""
            offs = route.distance[kd_indices[sample_indices, 0]] - raw_traveled_m[sample_indices]
            if is_loop:
                med = np.median(offs)
                offs = offs.copy()
                offs[offs > med + route_total * 0.5] -= route_total
                offs[offs < med - route_total * 0.5] += route_total
            return float(np.median(offs))

        if np.any(close_mask) and raw_traveled_m is not None:
            # Map back to absolute indices
            close_indices = np.where(close_mask)[0] + search_start_idx
            leadin_end_idx = close_indices[0]
            # Use several close points for robustness
            sample = close_indices[:min(20, len(close_indices))]
            initial_offset = _compute_offset(sample)
            _targeted_search_ok = True
            leadin_est = -initial_offset if initial_offset < 0 else 0
            if leadin_est > 50:
                logger.info("  Rider %s: detected ~%.0fm lead-in "
                      "(first on-route point at idx %d, "
                      "raw dist %.0fm)", rider['rank'], leadin_est, leadin_end_idx,
                      raw_traveled_m[leadin_end_idx])
        elif raw_traveled_m is not None:
            # Targeted search didn't find on-route points — rider likely has
            # warmup data pushing the real lead-in beyond the search window.
            # Scan all points, requiring both GPS proximity AND movement to
            # exclude pen idle time (pen is often near the route).
            all_nn = kd_indices[:, 0]
            all_devs = haversine(
                lats, lngs,
                route.latlng[all_nn, 0], route.latlng[all_nn, 1]
            )
            moving = df['speed_kmh'].values > 10 if 'speed_kmh' in df.columns else np.ones(n_points, dtype=bool)
            on_route_moving = (all_devs < 50) & moving
            if np.any(on_route_moving):
                oi = np.where(on_route_moving)[0]
                leadin_end_idx = oi[0]
                sample = oi[:min(20, len(oi))]
                initial_offset = _compute_offset(sample)
                logger.info("  Rider %s: fallback wider search found on-route "
                      "point at idx %d (raw dist %.0fm, offset=%.0fm)",
                      rider['rank'], leadin_end_idx,
                      raw_traveled_m[leadin_end_idx], initial_offset)
            else:
                # Truly never on route — use first few points
                n_start = min(10, n_points)
                start_dists = route.distance[kd_indices[:n_start, 0]]
                initial_offset = np.median(start_dists)
        else:
            # No raw distance data at all
            n_start = min(10, n_points)
            start_dists = route.distance[kd_indices[:n_start, 0]]
            initial_offset = np.median(start_dists)
        
        # ---- Vectorized alignment (replaces per-point Python loop) ----
        
        # 1. Lead-in points: assign offset + raw_traveled, deviation=999
        if leadin_end_idx > 0 and raw_traveled_m is not None:
            leadin_slice = slice(0, leadin_end_idx)
            route_distances[leadin_slice] = initial_offset + raw_traveled_m[leadin_slice]
            deviations[leadin_slice] = 999
        
        # 2. On-route points: vectorized KNN scoring
        on_route = slice(leadin_end_idx, n_points)
        or_indices = kd_indices[on_route]    # shape (N_or, K)
        or_kd_dists = kd_dists[on_route]     # shape (N_or, K)
        or_lats = lats[on_route]
        or_lngs = lngs[on_route]
        n_or = len(or_lats)
        
        if n_or > 0:
            # Route distances for each KNN candidate: (N_or, K)
            cand_dists = route.distance[or_indices]
            
            # GPS distance to each KNN candidate (approximate meters).
            # Strongly prefer the geographically closest route point so
            # that riders at the same GPS location map to the same route
            # distance regardless of per-rider odometer bias (e.g. from
            # steering vs non-steering lines through corners).
            DEG_TO_M = 111_320  # approximate degrees→meters at equator
            gps_scores_m = or_kd_dists * DEG_TO_M

            if raw_traveled_m is not None:
                # Expected distance for each on-route point: (N_or,)
                expected_m = initial_offset + raw_traveled_m[on_route]
                
                if is_loop:
                    wrap_m = np.arange(-4, 5, dtype=np.float64)
                    diff = cand_dists[:, :, None] - expected_m[:, None, None] + wrap_m[None, None, :] * route_total
                    odo_scores = np.min(np.abs(diff), axis=2)  # (N_or, K)
                else:
                    odo_scores = np.abs(cand_dists - expected_m[:, None])

                # Blend: GPS proximity (×10) dominates on straight
                # sections where sequential route points are >10 m apart
                # in GPS.  Odometer still disambiguates at intersections
                # where multiple segments have similar GPS distances but
                # very different route distances.
                scores = gps_scores_m * 10 + odo_scores
            else:
                # No raw distance: use GPS distance as score
                scores = gps_scores_m
            
            # Pick the best candidate (lowest score) per point
            best_j = np.argmin(scores, axis=1)  # (N_or,)
            row_idx = np.arange(n_or)
            best_route_idx = or_indices[row_idx, best_j]  # route point indices
            best_dists = route.distance[best_route_idx]    # (N_or,)
            
            # 3. Vectorized segment interpolation for sub-point precision
            # For each best route point, try projecting onto both neighbor segments
            route_ll = route.latlng  # (R, 2)
            route_d = route.distance  # (R,)
            n_route = len(route_d)
            
            # Best route point coordinates
            best_lat = route_ll[best_route_idx, 0]
            best_lng = route_ll[best_route_idx, 1]
            
            # Haversine from rider to best route point (vectorized)
            best_dev_m = haversine(or_lats, or_lngs, best_lat, best_lng)
            interp_dist = best_dists.copy()
            
            # Try both neighbors (idx-1 and idx+1)
            for delta in [-1, 1]:
                nbr_idx = best_route_idx + delta
                # Mask for valid neighbors (within route bounds)
                valid = (nbr_idx >= 0) & (nbr_idx < n_route)
                if not np.any(valid):
                    continue
                
                vi = np.where(valid)[0]  # indices into on-route arrays
                bi = best_route_idx[vi]
                ni = nbr_idx[vi]
                
                # Segment vector: best - neighbor (in scaled coords)
                r_lat = route_ll[bi, 0] - route_ll[ni, 0]
                r_lng = (route_ll[bi, 1] - route_ll[ni, 1]) * lng_scale
                # Vector from neighbor to rider
                p_lat = or_lats[vi] - route_ll[ni, 0]
                p_lng = (or_lngs[vi] - route_ll[ni, 1]) * lng_scale
                
                seg_len_sq = r_lat * r_lat + r_lng * r_lng
                # Only project where segment has non-zero length
                has_len = seg_len_sq > 0
                vi2 = vi[has_len]
                if len(vi2) == 0:
                    continue
                    
                t = (p_lat[has_len] * r_lat[has_len] + p_lng[has_len] * r_lng[has_len]) / seg_len_sq[has_len]
                t = np.clip(t, 0.0, 1.0)
                
                # Only consider interior projections (0 < t < 1)
                interior = (t > 0) & (t < 1)
                vi3 = vi2[interior]
                if len(vi3) == 0:
                    continue
                t_int = t[interior]
                bi3 = best_route_idx[vi3]
                ni3 = nbr_idx[vi3]
                
                # Interpolated route distance
                d1 = route_d[ni3]
                d2 = route_d[bi3]
                cand_interp = d1 + t_int * (d2 - d1)
                
                # Projected point on segment
                proj_lat = route_ll[ni3, 0] + t_int * (route_ll[bi3, 0] - route_ll[ni3, 0])
                proj_lng = route_ll[ni3, 1] + t_int * (route_ll[bi3, 1] - route_ll[ni3, 1])
                proj_dev = haversine(or_lats[vi3], or_lngs[vi3], proj_lat, proj_lng)
                
                # Use interpolated distance where projection is closer
                improved = proj_dev < best_dev_m[vi3]
                imp_idx = vi3[improved]
                interp_dist[imp_idx] = cand_interp[improved]
                best_dev_m[imp_idx] = proj_dev[improved]
            
            route_distances[on_route] = interp_dist
            
            # 4. Vectorized deviation: haversine to nearest route point
            nn_idx = or_indices[:, 0]  # nearest neighbor (first KD result)
            deviations[on_route] = haversine(
                or_lats, or_lngs,
                route_ll[nn_idx, 0], route_ll[nn_idx, 1]
            )
        
        # Collect per-rider start offset for loop routes.
        # Only include offsets from the targeted search — riders with warmup
        # data that needed the fallback wider search may have less reliable
        # offsets and should not skew the global median.
        if is_loop and raw_dist_km is not None and _targeted_search_ok:
            all_start_offsets.append(initial_offset)
        rider_projections.append((route_distances, deviations, raw_dist_km, initial_offset))
    
    # Compute global start offset for loop routes
    if is_loop and all_start_offsets:
        loop_start_offset = np.median(all_start_offsets)
        logger.info("  Loop route: global start_offset=%.0fm, "
              "route_total=%.0fm, gap=%.0fm", loop_start_offset, route_total, start_end_gap)
    
    # --- Detect late joiners by activity start time ---
    # Compare each rider's activity_start_time to the official race start time
    # from race_meta.json.  Riders who started their activity well after the
    # race began are late joiners — they ride a different lead-in path whose
    # altitude data does not match the elevation profile.
    #
    # In TTT races all teams start from the same pen at staggered times, so
    # none of them are late joiners.  Callers pass detect_late_joiners=False.
    LATE_JOINER_THRESHOLD_SEC = LATE_JOINER_GRACE_SEC  # grace period after the gun
    late_joiner_set = set()  # rider indices flagged as late joiners
    
    # Parse the reference time: prefer official race start, fall back to median
    def _parse_iso(s: str) -> Optional[float]:
        """Parse ISO 8601 timestamp to epoch seconds."""
        try:
            ts = s.replace('+0000', '+00:00')  # fix for fromisoformat
            return datetime.fromisoformat(ts).timestamp()
        except (ValueError, TypeError):
            return None
    
    reference_epoch = None
    if race_start_time:
        reference_epoch = _parse_iso(race_start_time)
        if reference_epoch is not None:
            logger.info("  Race start time: %s", race_start_time)
    
    start_times = []  # (rider_idx, epoch_seconds)
    for idx, rider in enumerate(riders):
        ast = rider.get('activity_start_time')
        if ast:
            epoch = _parse_iso(ast)
            if epoch is not None:
                start_times.append((idx, epoch))
    
    # Fall back to median activity start time if no race start time available
    if reference_epoch is None and start_times:
        epochs = np.array([t for _, t in start_times])
        reference_epoch = float(np.median(epochs))
        logger.info("  No race start time available, using median activity start as reference")
    
    if reference_epoch is not None and start_times:
        for rider_idx, epoch in start_times:
            delay = epoch - reference_epoch
            if delay > LATE_JOINER_THRESHOLD_SEC:
                late_joiner_set.add(rider_idx)
                rider = riders[rider_idx]
                name = rider.get('name', '?')
                try:
                    logger.info("  Rider %s (%s): "
                          "late joiner by start time (+%.0fs)", rider['rank'], name, delay)
                except UnicodeEncodeError:
                    logger.info("  Rider %s: "
                          "late joiner by start time (+%.0fs)", rider['rank'], delay)
    
    # Pass 2: Apply unwrapping and rebasing with the global offset
    for rider_idx, (rider, proj) in enumerate(zip(riders, rider_projections)):
        if proj is None:
            continue
        
        route_distances, deviations, raw_dist_km, rider_offset = proj
        df = rider['data']
        
        # --- Detect late joiners (flag only, trim after unwrap) ---
        # Late joiners start from a different pen and ride a different lead-in
        # path.  Their lead-in distance values overlap with the route loop data
        # at wrong altitudes, making them appear off the elevation profile.
        # We flag them here but trim AFTER unwrap/rebase because the unwrap
        # needs the full raw_traveled_m (starting from ride start) to compute
        # correct expected values.
        #
        # Detection signals (any one is sufficient):
        #   1. Start time: rider started >2 min after median (works on all routes)
        #   2. Spatial offset: per-rider offset differs >10% of route_total from
        #      global offset (loop routes only)
        is_late = rider_idx in late_joiner_set if detect_late_joiners else False
        
        if detect_late_joiners and not is_late and is_loop and loop_start_offset is not None:
            offset_diff = abs(rider_offset - loop_start_offset)
            if offset_diff > route_total * 0.1:
                is_late = True
        
        late_joiner_mask = None
        if is_late:
            leadin_mask = deviations >= 500
            if leadin_mask.any() and not leadin_mask.all():
                n_dropped = leadin_mask.sum()
                logger.info("  Rider %s: trimming %d "
                      "lead-in points (late joiner)", rider['rank'], n_dropped)
                late_joiner_mask = ~leadin_mask  # True = on-route (keep)
        
        # --- Fix loop-route ambiguity ---
        if is_loop and raw_dist_km is not None:
            raw_traveled_m = (raw_dist_km - raw_dist_km[0]) * 1000
            
            # Use the global start offset for all riders
            expected = loop_start_offset + raw_traveled_m

            # Select the nearest repeated lap directly from odometer progress.
            # This is equivalent to testing wrap variants, without imposing a
            # fixed lap-count limit on longer circuit races.
            route_distances = _unwrap_loop_route_distances(
                route_distances, expected, route_total
            )
            
            # Rebase with the global offset so all riders share the same reference
            route_distances -= loop_start_offset
        
        # --- Apply late joiner trim (after unwrap/rebase, before smoothing) ---
        if late_joiner_mask is not None:
            df = df.iloc[np.where(late_joiner_mask)[0]].copy()
            route_distances = route_distances[late_joiner_mask]
            deviations = deviations[late_joiner_mask]
            if raw_dist_km is not None:
                raw_dist_km = raw_dist_km[late_joiner_mask]
        
        # Smooth route distances using Zwift distance deltas to eliminate
        # route-point quantization (~13m steps). The KD-tree alignment gives
        # the correct segment of the route but snaps to discrete points.
        # We use the rider's actual Zwift distance deltas (cm precision) for
        # smooth sub-meter positioning, with a gentle pull toward the aligned
        # values to prevent cumulative drift.
        if raw_dist_km is not None and len(raw_dist_km) == len(route_distances):
            raw_deltas_m = np.diff(raw_dist_km) * 1000  # meters per step
            smooth = np.empty_like(route_distances)
            smooth[0] = route_distances[0]
            alpha = 0.05  # 5% drift correction toward route alignment per step
            for i in range(1, len(smooth)):
                delta = max(raw_deltas_m[i - 1], 0.0)  # never go backwards
                predicted = smooth[i - 1] + delta
                smooth[i] = predicted + alpha * (route_distances[i] - predicted)
            route_distances = smooth
        elif 'speed_kmh' in df.columns and 'time_sec' in df.columns:
            # Fallback: use speed * dt
            speeds_mps = df['speed_kmh'].values / 3.6
            times = df['time_sec'].values
            smooth = np.empty_like(route_distances)
            smooth[0] = route_distances[0]
            alpha = 0.05
            for i in range(1, len(smooth)):
                dt = max(times[i] - times[i - 1], 0)
                predicted = smooth[i - 1] + speeds_mps[i] * dt
                smooth[i] = predicted + alpha * (route_distances[i] - predicted)
            route_distances = smooth
        
        rider['data'] = df.copy()
        rider['data']['distance_km'] = route_distances / 1000.0
        rider['data']['route_deviation_m'] = deviations
        
        # Report alignment quality (exclude lead-in markers where deviation=999)
        on_route_mask = deviations < 900
        if np.any(on_route_mask):
            avg_deviation = np.mean(deviations[on_route_mask])
            if avg_deviation > 20:
                logger.warning("  Rider %s has high avg route deviation: %.1fm", rider['rank'], avg_deviation)
    
    return riders, loop_start_offset


def find_course_landmarks(df: pd.DataFrame, min_angle_change: float = 20, 
                          min_spacing_km: float = 0.3, window_size: int = 5) -> List[Dict]:
    """
    Find distinctive course features (turn apexes) using lat/lng data.
    """
    if 'lat' not in df.columns or 'lng' not in df.columns:
        return []
    
    lats = df['lat'].values
    lngs = df['lng'].values
    dists = df['distance_km'].values
    n = len(df)
    
    if n < window_size * 2 + 1:
        return []
    
    # Calculate angle change at each point
    bearings = []
    for i in range(n):
        if i < window_size or i >= n - window_size:
            bearings.append(np.nan)
            continue
        
        dx1 = lngs[i] - lngs[i - window_size]
        dy1 = lats[i] - lats[i - window_size]
        dx2 = lngs[i + window_size] - lngs[i]
        dy2 = lats[i + window_size] - lats[i]
        
        if (dx1 == 0 and dy1 == 0) or (dx2 == 0 and dy2 == 0):
            bearings.append(np.nan)
            continue
        
        angle1 = np.arctan2(dy1, dx1)
        angle2 = np.arctan2(dy2, dx2)
        angle_change = angle2 - angle1
        
        while angle_change > np.pi:
            angle_change -= 2 * np.pi
        while angle_change < -np.pi:
            angle_change += 2 * np.pi
        
        bearings.append(np.degrees(angle_change))
    
    bearings = np.array(bearings)
    
    # Find local maxima (turn apexes)
    landmarks = []
    for i in range(window_size, n - window_size):
        if np.isnan(bearings[i]):
            continue
        if landmarks and dists[i] - landmarks[-1]['distance_km'] < min_spacing_km:
            continue
        
        abs_angle = np.abs(bearings[i])
        if abs_angle < min_angle_change:
            continue
        
        # Check if local maximum
        search_range = min(window_size, 3)
        is_apex = True
        for j in range(i - search_range, i + search_range + 1):
            if j != i and not np.isnan(bearings[j]):
                if np.abs(bearings[j]) > abs_angle:
                    is_apex = False
                    break
        
        if is_apex:
            landmarks.append({
                'lat': lats[i],
                'lng': lngs[i],
                'distance_km': dists[i],
                'angle_change': bearings[i]
            })
    
    return landmarks


def find_rider_at_landmark(rider_df: pd.DataFrame, landmark: Dict, 
                           max_dist_m: float = 20, search_range_km: float = 0.5) -> Optional[Dict]:
    """Find when a rider passes closest to a landmark location."""
    if 'lat' not in rider_df.columns or 'lng' not in rider_df.columns:
        return None
    
    lats = rider_df['lat'].values
    lngs = rider_df['lng'].values
    dists = rider_df['distance_km'].values
    
    expected_dist = landmark['distance_km']
    mask = np.abs(dists - expected_dist) < search_range_km
    
    if not np.any(mask):
        return None
    
    indices = np.where(mask)[0]
    distances = haversine(lats[mask], lngs[mask], landmark['lat'], landmark['lng'])
    
    min_idx_local = np.argmin(distances)
    min_dist = distances[min_idx_local]
    min_idx = indices[min_idx_local]
    
    if min_dist < max_dist_m:
        return {
            'distance_km': rider_df['distance_km'].iloc[min_idx],
            'proximity_m': min_dist
        }
    return None


def align_rider_distances(riders: List[Dict], landmarks: List[Dict]) -> Tuple[List[Dict], Dict[int, float]]:
    """
    Align all rider distances using course landmarks.
    
    Returns:
        riders: Riders with corrected distances
        offsets: Dict of rank -> average offset applied
    """
    if not riders or not landmarks:
        return riders, {}
    
    # Use rider with most data as reference
    ref_rider = max(riders, key=lambda r: len(r['data']))
    ref_df = ref_rider['data']
    
    offsets = {}
    
    for rider in riders:
        if rider['rank'] == ref_rider['rank']:
            offsets[rider['rank']] = 0.0
            continue
        
        landmark_offsets = []
        for lm in landmarks:
            ref_result = find_rider_at_landmark(ref_df, lm)
            rider_result = find_rider_at_landmark(rider['data'], lm)
            
            if ref_result and rider_result:
                offset = lm['distance_km'] - rider_result['distance_km']
                landmark_offsets.append({
                    'ref_dist': lm['distance_km'],
                    'offset': offset
                })
        
        if len(landmark_offsets) < 2:
            offsets[rider['rank']] = 0.0
            continue
        
        # Interpolate offsets
        ref_dists = [lo['ref_dist'] for lo in landmark_offsets]
        offset_vals = [lo['offset'] for lo in landmark_offsets]
        
        offset_interp = interp1d(
            ref_dists, offset_vals,
            kind='linear',
            bounds_error=False,
            fill_value=(offset_vals[0], offset_vals[-1])
        )
        
        rider['data'] = rider['data'].copy()
        rider['data']['distance_km'] = rider['data']['distance_km'] + offset_interp(rider['data']['distance_km'])
        offsets[rider['rank']] = float(np.mean(offset_vals))
    
    return riders, offsets


# ---------------------------------------------------------------------------
# Timestamp offset correction
# ---------------------------------------------------------------------------

# Minimum jump factor to consider a timestamp offset (relative to normal tick)
OFFSET_JUMP_FACTOR = 10


def fix_timestamp_offsets(df: pd.DataFrame) -> pd.DataFrame:
    """Detect and correct timestamp offsets where the server clock jumped
    but the telemetry (distance, speed, power, HR) remained continuous.

    This happens when Zwift's server reassigns a world-time reference mid-ride.
    The actual ride was uninterrupted — only ``timeInSec`` is wrong.

    Returns a new DataFrame with corrected ``time_sec``.
    """
    times = df['time_sec'].values.copy()
    if len(times) < 3:
        return df

    diffs = np.diff(times)
    normal_tick = float(np.median(diffs))
    if normal_tick <= 0:
        return df

    threshold = normal_tick * OFFSET_JUMP_FACTOR
    jump_indices = np.where(diffs > threshold)[0]

    if len(jump_indices) == 0:
        return df

    cumulative_correction = 0.0
    corrected = times.copy().astype(float)

    for ji in jump_indices:
        actual_jump = diffs[ji]

        # Check telemetry continuity across the jump
        if not _is_continuous_across_jump(df, ji, normal_tick):
            continue  # genuine gap — don't correct

        excess = actual_jump - normal_tick
        cumulative_correction += excess

        # Shift everything after this index back
        corrected[ji + 1:] -= excess

    if cumulative_correction == 0:
        return df

    result = df.copy()
    result['time_sec'] = corrected
    return result


def _is_continuous_across_jump(df: pd.DataFrame, idx: int, normal_tick: float) -> bool:
    """Return True if the telemetry is continuous across a time jump at *idx*."""
    if idx + 1 >= len(df):
        return False

    row_before = df.iloc[idx]
    row_after = df.iloc[idx + 1]

    speed_before = row_before.get('speed_kmh', 0)
    speed_after = row_after.get('speed_kmh', 0)
    avg_speed_ms = ((speed_before + speed_after) / 2) / 3.6

    dist_before = row_before.get('distance_km', 0) * 1000
    dist_after = row_after.get('distance_km', 0) * 1000
    actual_dist_delta = dist_after - dist_before

    expected_dist_delta = avg_speed_ms * normal_tick

    if expected_dist_delta <= 0:
        return False

    ratio = actual_dist_delta / expected_dist_delta
    if ratio < 0.2 or ratio > 3.0:
        return False

    if speed_before > 0:
        speed_ratio = speed_after / speed_before
        if speed_ratio < 0.5 or speed_ratio > 2.0:
            return False

    return True


def load_raw_rider_data(csv_path: Path, json_path: Path) -> Dict[str, Any]:
    """Load raw rider data from CSV and JSON files."""
    df = pd.read_csv(csv_path)
    
    with open(json_path) as f:
        meta = json.load(f)
    
    # Fix server-side timestamp offsets (e.g. world-time reference jumps)
    # This must run before lat/lng interpolation so times are consistent
    df = fix_timestamp_offsets(df)
    if 'timeInSec' in meta:
        # Apply the same correction to the JSON times for lat/lng interp
        temp = pd.DataFrame({'time_sec': meta['timeInSec'],
                             'speed_kmh': [s * 3.6 / 100 for s in meta.get('speedInCmPerSec', meta.get('timeInSec'))],
                             'distance_km': [d / 100000 for d in meta.get('distanceInCm', [0] * len(meta['timeInSec']))]})
        temp = fix_timestamp_offsets(temp)
        meta['timeInSec'] = temp['time_sec'].tolist()
    
    # Add lat/lng from JSON
    if 'latlng' in meta and len(meta['latlng']) > 0:
        json_times = meta.get('timeInSec', [])
        latlng = meta['latlng']
        
        if len(json_times) == len(latlng):
            lat_interp = interp1d(json_times, [ll[0] for ll in latlng], 
                                  fill_value='extrapolate', bounds_error=False)
            lng_interp = interp1d(json_times, [ll[1] for ll in latlng],
                                  fill_value='extrapolate', bounds_error=False)
            df['lat'] = lat_interp(df['time_sec'])
            df['lng'] = lng_interp(df['time_sec'])
    
    return {
        'data': df,
        'metadata': meta
    }


def detect_route(riders: List[Dict], data_path: Path) -> Tuple[str, Optional[str], Optional[float]]:
    """
    Detect the route from race metadata, rider data, or GPS coordinates.
    
    Returns:
        (route_name, route_slug, leadin_distance_m)
        route_slug may be None if unknown
        leadin_distance_m is the known lead-in distance in meters, or None
    """
    route_name = ""
    route_slug = None
    leadin_distance_m = None
    
    # Method 0: Check race_meta.json for route_id from event API
    meta_path = data_path / 'race_meta.json'
    if meta_path.exists():
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            route_id = meta.get('route_id')
            if route_id:
                try:
                    from shared.route_lookup import get_route_info
                    route_info = get_route_info(route_id)
                    if route_info:
                        route_name = route_info['name']
                        route_slug = route_name_to_slug(route_name)
                        leadin_distance_m = route_info.get('leadinDistanceInMeters')
                        logger.info("Detected route from event metadata: %s (ID %s)", route_name, route_id)
                        return route_name, route_slug, leadin_distance_m
                except ImportError:
                    pass
        except Exception as e:
            logger.warning("Could not read race_meta.json: %s", e)
    
    # Method 1: Match route name from race_name in metadata (most reliable when route name is in race title)
    if not route_name:
        meta_path = data_path / 'race_meta.json'
        if meta_path.exists():
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                race_name = meta.get('race_name', '')
                if race_name:
                    from shared.route_lookup import load_route_cache
                    routes_cache = load_route_cache()
                    if routes_cache:
                        # Build list of route names sorted longest-first to prefer
                        # more specific matches (e.g. "Kaze Kicker" over "Kaze")
                        candidates = sorted(
                            [(info['name'], rid) for rid, info in routes_cache.items()
                             if info.get('name')],
                            key=lambda x: len(x[0]), reverse=True
                        )
                        race_name_lower = race_name.lower()
                        for rname, rid in candidates:
                            if rname.lower() in race_name_lower:
                                route_name = rname
                                leadin_distance_m = routes_cache[rid].get('leadinDistanceInMeters')
                                logger.info("Detected route from race name: %s (matched in '%s')", route_name, race_name)
                                break
            except Exception as e:
                logger.warning("Route detection from race name failed: %s", e)
    
    # Method 2: Check the WAD route index for matching GPS coordinates + distance (fallback)
    if not route_name:
        try:
            from shared.route_lookup import load_route_cache
            routes_cache = load_route_cache()
            if routes_cache:
                # Use median distance of top-ranked riders for more robust matching
                import statistics
                ranked_riders = sorted(
                    [r for r in riders if r.get('metadata', {}).get('rank')],
                    key=lambda r: r['metadata']['rank']
                )
                top_riders = ranked_riders[:10] if len(ranked_riders) >= 10 else ranked_riders
                if top_riders and 'distance_km' in top_riders[0]['data'].columns:
                    rider_distances = [r['data']['distance_km'].max() * 1000 for r in top_riders]
                    rider_distance = statistics.median(rider_distances)
                    
                    sample_rider = top_riders[0]
                    if 'lat' in sample_rider['data'].columns:
                        sample_lat = sample_rider['data']['lat'].iloc[len(sample_rider['data'])//2]
                        sample_lng = sample_rider['data']['lng'].iloc[len(sample_rider['data'])//2]
                        
                        world = detect_world_from_coords(sample_lat, sample_lng)
                        if world:
                            logger.info("Detected world: %s, median rider distance (top %d): %.1f km",
                                       world, len(top_riders), rider_distance/1000)
                            
                            best_match = None
                            best_diff = float('inf')
                            for route_id, info in routes_cache.items():
                                route_map = info.get('map', '').upper()
                                # Normalize world names for comparison
                                if route_map == world.upper() or (
                                    world.upper() == 'NEW_YORK' and route_map == 'NEWYORK') or (
                                    world.upper() == 'MAKURI' and route_map == 'MAKURIISLANDS'):
                                    total_dist = info['distanceInMeters'] + info['leadinDistanceInMeters']
                                    diff = abs(rider_distance - total_dist)
                                    if diff < best_diff:
                                        best_diff = diff
                                        best_match = info
                            
                            if best_match and best_diff < 3000:  # Within 3km
                                route_name = best_match['name']
                                leadin_distance_m = best_match.get('leadinDistanceInMeters')
                                logger.info("Detected route from GPS + distance matching: %s (diff: %.0fm)", route_name, best_diff)
        except ImportError:
            pass
        except Exception as e:
            logger.warning("Route detection from GPS failed: %s", e)
    
    # Convert route name to slug
    if route_name:
        route_slug = route_name_to_slug(route_name)
    
    return route_name, route_slug, leadin_distance_m


def detect_world_from_coords(lat: float, lng: float) -> Optional[str]:
    """Detect which Zwift world based on GPS coordinates."""
    # Approximate bounding boxes for each world.
    # Some worlds use virtual coordinates (near Watopia/Makuri area).
    # Lat ranges may overlap; lng ranges disambiguate.
    worlds = {
        'LONDON': {'lat_min': 51.0, 'lat_max': 52.0, 'lng_min': -1.0, 'lng_max': 0.5},
        'WATOPIA': {'lat_min': -12.0, 'lat_max': -11.0, 'lng_min': 166.5, 'lng_max': 167.5},
        'NEW_YORK': {'lat_min': 40.5, 'lat_max': 41.0, 'lng_min': -74.5, 'lng_max': -73.5},
        'INNSBRUCK': {'lat_min': 47.0, 'lat_max': 47.5, 'lng_min': 11.0, 'lng_max': 11.6},
        'RICHMOND': {'lat_min': 37.0, 'lat_max': 38.0, 'lng_min': -78.0, 'lng_max': -77.0},
        'FRANCE': {'lat_min': -22.0, 'lat_max': -21.5, 'lng_min': 166.0, 'lng_max': 166.5},
        'PARIS': {'lat_min': 48.5, 'lat_max': 49.0, 'lng_min': 2.0, 'lng_max': 3.0},
        'MAKURI': {'lat_min': -11.0, 'lat_max': -10.6, 'lng_min': 165.5, 'lng_max': 166.0},
        'SCOTLAND': {'lat_min': 55.5, 'lat_max': 56.5, 'lng_min': -5.5, 'lng_max': -3.0},
        'YORKSHIRE': {'lat_min': 53.5, 'lat_max': 54.5, 'lng_min': -2.0, 'lng_max': -1.0},
        'BOLOGNA': {'lat_min': 44.0, 'lat_max': 45.0, 'lng_min': 11.0, 'lng_max': 11.6},
        'CRIT_CITY': {'lat_min': -10.5, 'lat_max': -10.3, 'lng_min': 165.7, 'lng_max': 165.9},
    }
    
    for world, bounds in worlds.items():
        if (bounds['lat_min'] <= lat <= bounds['lat_max'] and 
            bounds['lng_min'] <= lng <= bounds['lng_max']):
            return world
    
    return None


def _compute_rider_finish_offset(
    rider: Dict,
    finish_line: float,
    telemetry_finish_latlng: Optional[np.ndarray],
    calibrated_game_route: Optional['CalibratedGameRoute'],
    route_data: Optional['RouteData'],
) -> Tuple[Optional[float], Optional[float]]:
    """Compute a rider's finish-crossing time offset (telemetry vs. official).

    Returns ``(ttt_time_offset, official_time_sec)``. ``ttt_time_offset`` is
    ``None`` when the rider's telemetry never reaches the finish line — most
    often because their activity recording was cut off before they actually
    finished the race.
    """
    df = rider['data']
    elapsed_ms = rider.get('elapsed_ms')
    official_time_sec = elapsed_ms / 1000.0 if elapsed_ms is not None else None
    if official_time_sec is None:
        return None, None

    times = df['time_sec'].values
    dist_m = df['distance_km'].values * 1000.0
    telem_finish = None
    has_gps_geometry = (
        'lat' in df.columns
        and 'lng' in df.columns
        and (calibrated_game_route is not None or route_data is not None)
    )

    if has_gps_geometry:
        finish_tangent_latlng = None
        if telemetry_finish_latlng is not None:
            finish_latlng = telemetry_finish_latlng
            route_latlng = (
                calibrated_game_route.route_latlng
                if calibrated_game_route is not None
                else route_data.latlng
            )
            scale = np.cos(np.radians(finish_latlng[0]))
            route_xy = np.column_stack([
                route_latlng[:, 0], route_latlng[:, 1] * scale,
            ])
            target_xy = np.array([
                finish_latlng[0], finish_latlng[1] * scale,
            ])
            route_index = int(np.argmin(
                ((route_xy - target_xy) ** 2).sum(axis=1)
            ))
            before = max(0, route_index - 1)
            after = min(len(route_latlng) - 1, route_index + 1)
            finish_tangent_latlng = route_latlng[after] - route_latlng[before]
        elif calibrated_game_route is not None:
            finish_route_distance_m = max(
                0.0,
                finish_line * 1000.0 - calibrated_game_route.leadin_distance_m,
            )
            finish_latlng = np.array([
                np.interp(
                    finish_route_distance_m,
                    calibrated_game_route.route_distance,
                    calibrated_game_route.route_latlng[:, axis],
                )
                for axis in range(2)
            ])
            route_index = int(np.clip(
                np.searchsorted(
                    calibrated_game_route.route_distance,
                    finish_route_distance_m,
                ),
                0,
                len(calibrated_game_route.route_latlng) - 1,
            ))
            before = max(0, route_index - 1)
            after = min(
                len(calibrated_game_route.route_latlng) - 1,
                route_index + 1,
            )
            finish_tangent_latlng = (
                calibrated_game_route.route_latlng[after]
                - calibrated_game_route.route_latlng[before]
            )
        else:
            finish_latlng = np.array([
                np.interp(
                    finish_line * 1000.0,
                    route_data.distance,
                    route_data.latlng[:, axis],
                )
                for axis in range(2)
            ])
            route_index = int(np.clip(
                np.searchsorted(route_data.distance, finish_line * 1000.0),
                0,
                len(route_data.latlng) - 1,
            ))
            before = max(0, route_index - 1)
            after = min(len(route_data.latlng) - 1, route_index + 1)
            finish_tangent_latlng = (
                route_data.latlng[after] - route_data.latlng[before]
            )
        telem_finish = compute_finish_crossing_time(
            times=times,
            distances_m=dist_m,
            lats=df['lat'].values,
            lngs=df['lng'].values,
            finish_lat=finish_latlng[0],
            finish_lng=finish_latlng[1],
            finish_distance_m=finish_line * 1000.0,
            expected_time_sec=official_time_sec,
            finish_tangent_latlng=finish_tangent_latlng,
        )

    if telem_finish is None and not has_gps_geometry:
        # Distance-based crossing (landmark path or missing GPS):
        # pick the crossing whose time is closest to the result.
        crossed = np.where(dist_m >= finish_line * 1000.0 - 30.0)[0]
        if len(crossed) > 0:
            cross_times = times[crossed]
            telem_finish = float(cross_times[
                int(np.argmin(np.abs(cross_times - official_time_sec)))
            ])

    if telem_finish is None:
        return None, official_time_sec
    return float(telem_finish - official_time_sec), official_time_sec


def clean_race_data(
    data_dir: Path,
    cache: bool = True,
    progress_callback: Optional[callable] = None
) -> CleanedRaceData:
    """
    Load and clean all race data from a directory.
    
    Args:
        data_dir: Path to directory with race data
        cache: Whether to cache cleaned data
        progress_callback: Optional callback(step, total, message)
        
    Returns:
        CleanedRaceData object
    """
    data_path = Path(data_dir)
    cache_path = data_path / 'cleaned_cache.json'
    
    # Check cache
    if cache and cache_path.exists():
        cached = load_from_cache(cache_path)
        if cached:
            return cached
    
    # Load summary
    summary_file = data_path / 'complete_race_summary.csv'
    if summary_file.exists():
        summary = pd.read_csv(summary_file, dtype={'activity_id': str, 'player_id': str})
    else:
        summary = None
    
    # Find all rider files
    csv_files = sorted(data_path.glob('rank*_*.csv'))
    if summary is not None:
        current_files = {
            f"rank{int(row['rank'])}_{row['activity_id']}.csv"
            for row in summary.to_dict('records')
            if row.get('status', 'SUCCESS') == 'SUCCESS'
        }
        csv_files = [path for path in csv_files if path.name in current_files]
    total_steps = len(csv_files) + 3  # +3 for alignment, processing, elevation
    
    if progress_callback:
        progress_callback(0, total_steps, "Loading riders...")
    
    # Load all riders
    riders = []
    for i, csv_file in enumerate(csv_files):
        json_file = csv_file.with_name(csv_file.name.replace('.csv', '_raw.json'))
        if not json_file.exists():
            continue
        
        # Parse rank from filename
        rank = int(csv_file.stem.split('_')[0].replace('rank', ''))
        
        rider_data = load_raw_rider_data(csv_file, json_file)
        
        # Get activity_id from filename
        activity_id = csv_file.stem.split('_')[1] if '_' in csv_file.stem else ''
        
        # Get name and team from summary
        name = f"Rider {rank}"
        team = ""
        weight_kg = 75.0
        height_cm = None
        player_id = None
        activity_start_time = None
        elapsed_ms = None
        segment_distance_anomaly = False
        segment_distance_cm = None
        if summary is not None:
            match = summary[summary['rank'] == rank]
            if len(match) > 0:
                name = match['name'].values[0] if 'name' in match.columns else name
                team = match['team'].values[0] if 'team' in match.columns else ""
                weight_kg = float(match['weight_kg'].values[0]) if 'weight_kg' in match.columns else 75.0
                if 'height_cm' in match.columns and pd.notna(match['height_cm'].values[0]):
                    height_cm = float(match['height_cm'].values[0])
                if 'player_id' in match.columns and pd.notna(match['player_id'].values[0]):
                    player_id = _summary_player_id(match['player_id'].values[0], rank)
                if 'activity_start_time' in match.columns and pd.notna(match['activity_start_time'].values[0]):
                    activity_start_time = str(match['activity_start_time'].values[0])
                if 'elapsed_ms' in match.columns and pd.notna(match['elapsed_ms'].values[0]):
                    elapsed_ms = float(match['elapsed_ms'].values[0])
                if 'segment_distance_anomaly' in match.columns and pd.notna(match['segment_distance_anomaly'].values[0]):
                    segment_distance_anomaly = bool(match['segment_distance_anomaly'].values[0])
                if 'segment_distance_cm' in match.columns and pd.notna(match['segment_distance_cm'].values[0]):
                    segment_distance_cm = float(match['segment_distance_cm'].values[0])
        
        riders.append({
            'rank': rank,
            'activity_id': activity_id,
            'name': name,
            'team': team,
            'weight_kg': weight_kg,
            'height_cm': height_cm,
            'player_id': player_id,
            'activity_start_time': activity_start_time,
            'elapsed_ms': elapsed_ms,
            'segment_distance_anomaly': segment_distance_anomaly,
            'segment_distance_cm': segment_distance_cm,
            'data': rider_data['data'],
            'metadata': rider_data['metadata']
        })
        
        if progress_callback:
            progress_callback(i + 1, total_steps, f"Loaded {name}")
    
    if not riders:
        raise ValueError(f"No rider data found in {data_dir}")
    
    # Try to detect the route
    route_name, route_slug, leadin_distance_m = detect_route(riders, data_path)
    
    # Detect the world from GPS coordinates for surface/CRR lookup
    world = None
    ref_rider = max(riders, key=lambda r: len(r['data']))
    if 'lat' in ref_rider['data'].columns:
        sample_lat = ref_rider['data']['lat'].iloc[len(ref_rider['data']) // 2]
        sample_lng = ref_rider['data']['lng'].iloc[len(ref_rider['data']) // 2]
        world = detect_world_from_coords(sample_lat, sample_lng)
        if world:
            logger.info("Detected world: %s", world)
    
    # Detect TTT races from metadata BEFORE route alignment so we can
    # disable late-joiner detection (all TTT teams start from the same pen
    # at staggered times — they are not late joiners).
    is_ttt = False
    route_id = None
    race_start_time = None
    segment_distance_cm = None
    meta_path = data_path / 'race_meta.json'
    if meta_path.exists():
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            route_id = meta.get('route_id')
            race_start_time = meta.get('race_start_time')
            segment_distance_cm = meta.get('segment_distance_cm')
            race_name_check = (meta.get('race_name') or '').lower()
            if 'ttt' in race_name_check or 'team time trial' in race_name_check:
                is_ttt = True
                logger.info("Detected TTT race — will apply per-rider time offsets")
        except Exception:
            pass

    if not segment_distance_cm:
        reported_segment_distances = [
            rider['segment_distance_cm']
            for rider in riders
            if rider.get('segment_distance_cm')
        ]
        if reported_segment_distances:
            segment_distance_cm = float(np.median(reported_segment_distances))
    
    if progress_callback:
        progress_callback(len(csv_files) + 1, total_steps, "Aligning distances...")
    
    # Prefer authoritative Zwift WAD geometry. ZwiftMap's Strava-indexed trace
    # remains a fallback for routes whose WAD/world calibration is unavailable.
    calibrated_game_route, route_data, route_geometry_source = (
        load_preferred_route_geometry(
            route_id,
            route_name,
            route_slug,
            ref_rider['data'],
        )
    )
    finish_line = None
    loop_start_offset = None
    if calibrated_game_route is not None:
        logger.info(
            "Using %s geometry for alignment: %s "
            "(lead-in %.2f km, GPS p95 %.1fm)",
            route_geometry_source,
            calibrated_game_route.route_name,
            calibrated_game_route.leadin_distance_m / 1000,
            calibrated_game_route.horizontal_p95_m,
        )
        riders, loop_start_offset = align_riders_to_game_route(
            riders,
            calibrated_game_route,
            race_start_time=race_start_time,
            detect_late_joiners=not is_ttt,
        )
    elif route_data is not None:
        logger.warning(
            "Falling back to ZwiftMap/Strava geometry for alignment: %s",
            route_data.route_name,
        )
        riders, loop_start_offset = align_riders_to_route(
            riders,
            route_data,
            leadin_distance_m=leadin_distance_m,
            race_start_time=race_start_time,
            detect_late_joiners=not is_ttt,
        )

    if calibrated_game_route is not None or route_data is not None:
        finish_line = determine_finish_line(riders, data_path)
        if calibrated_game_route is not None and not segment_distance_cm:
            inferred_finish_m = infer_loop_finish_distance(
                riders, calibrated_game_route
            )
            if inferred_finish_m is not None:
                finish_line = inferred_finish_m / 1000.0
        if not finish_line:
            if route_data is not None:
                finish_line = route_data.total_distance_m / 1000.0
            else:
                finish_line = (
                    calibrated_game_route.leadin_distance_m
                    + calibrated_game_route.lap_distance_m
                ) / 1000.0
        logger.info("  Finish line set to: %.3f km", finish_line)

    # Fallback to landmark-based alignment if no route data
    if route_data is None and calibrated_game_route is None:
        logger.info("No route data available, using landmark-based alignment")
        ref_rider = max(riders, key=lambda r: len(r['data']))
        landmarks = find_course_landmarks(ref_rider['data'])
        riders, offsets = align_rider_distances(riders, landmarks)
        # Landmark alignment keeps the raw Zwift odometer, which already
        # includes the lead-in — the same axis as Zwift's segment distance.
        finish_line = determine_finish_line(riders, data_path)

    is_shortened_custom_finish = bool(
        calibrated_game_route is not None
        and finish_line
        and finish_line * 1000.0 < (
            calibrated_game_route.leadin_distance_m
            + calibrated_game_route.lap_distance_m
            - 50.0
        )
    )
    
    if progress_callback:
        progress_callback(len(csv_files) + 2, total_steps, "Processing riders...")

    telemetry_finish_latlng = None
    if finish_line and is_shortened_custom_finish:
        finish_ref = max(riders, key=lambda rider: len(rider['data']))['data']
        if {'distance_km', 'lat', 'lng'}.issubset(finish_ref.columns):
            finish_ref = finish_ref.dropna(subset=['distance_km', 'lat', 'lng'])
            if (not finish_ref.empty
                    and finish_ref['distance_km'].min() <= finish_line
                    <= finish_ref['distance_km'].max()):
                telemetry_finish_latlng = np.array([
                    np.interp(
                        finish_line,
                        finish_ref['distance_km'].to_numpy(dtype=float),
                        finish_ref[column].to_numpy(dtype=float),
                    )
                    for column in ('lat', 'lng')
                ])
    
    # Pass 1: compute each rider's finish-crossing clock offset independently.
    # A rider's telemetry sometimes ends before they cross the finish (their
    # Zwift activity recording was cut off), in which case no offset can be
    # measured directly. Collect the offsets that *could* be measured so we
    # can fall back to the race's average alignment for the rest.
    rider_offsets: Dict[int, Optional[float]] = {}
    if finish_line:
        for rider in riders:
            offset, _ = _compute_rider_finish_offset(
                rider, finish_line, telemetry_finish_latlng,
                calibrated_game_route, route_data,
            )
            rider_offsets[rider['rank']] = offset
    valid_offsets = [v for v in rider_offsets.values() if v is not None]
    fallback_offset = float(np.mean(valid_offsets)) if valid_offsets else None

    # Process each rider
    cleaned_riders = []
    finish_times = []
    for rider in riders:
        df = rider['data']

        finish_time = None
        # Anchor each rider's finish-line crossing to their official Zwift
        # result time (elapsed_ms from the race results), so on-screen finish
        # gaps match the published results and late joiners are shifted onto
        # their true race clock. The crossing is timed by GPS when route
        # geometry is available, otherwise by the distance odometer, so this
        # also works on the landmark path (routes with no ZwiftMap/WAD data).
        ttt_time_offset = None
        alignment_warning = None
        if finish_line:
            elapsed_ms = rider.get('elapsed_ms')
            official_time_sec = elapsed_ms / 1000.0 if elapsed_ms is not None else None
            if official_time_sec is not None:
                measured_offset = rider_offsets.get(rider['rank'])
                used_fallback = measured_offset is None and fallback_offset is not None
                ttt_time_offset = measured_offset if measured_offset is not None else fallback_offset

                if ttt_time_offset is not None:
                    if used_fallback:
                        alignment_warning = (
                            "This rider's activity data ended before reaching the "
                            "finish line, so their replay clock offset could not "
                            "be measured directly. Using the average offset of "
                            "other riders in this race instead \u2014 their position "
                            "in the replay may be misaligned."
                        )
                        logger.warning(
                            "  Rider %s (%s): activity cut off before finish \u2014 "
                            "using fallback avg offset=%.2fs from other riders",
                            rider['rank'], rider['name'], ttt_time_offset)
                    else:
                        logger.info("  Rider %s (%s): replay clock offset=%.2fs",
                                    rider['rank'], rider['name'], ttt_time_offset)
                    df['time_sec'] = df['time_sec'] - ttt_time_offset
                    finish_time = official_time_sec
                    df = resample_to_integer_seconds(df)

        # Cut off at finish line (with 30m tolerance for alignment noise).
        if finish_time is None and finish_line:
            finish_tolerance_km = 0.03
            crossed = df[df['distance_km'] >= (finish_line - finish_tolerance_km)]
            if len(crossed) > 0:
                finish_time = crossed['time_sec'].min()

        if finish_time is not None:
            df = df[df['time_sec'] <= finish_time + 5].copy()

        if 'route_deviation_m' in df.columns:
            race_deviations = df.loc[
                df['route_deviation_m'] < 900, 'route_deviation_m'
            ]
            if len(race_deviations) > 0:
                average_deviation = float(race_deviations.mean())
                if average_deviation > 20:
                    logger.warning(
                        "  Rider %s has high avg race-route deviation: %.1fm",
                        rider['rank'], average_deviation,
                    )
        
        if finish_time is not None:
            finish_times.append(finish_time)
        
        # Compute per-point CRR from GPS surface polygons
        if world and 'lat' in df.columns and 'lng' in df.columns:
            try:
                from shared.surface_lookup import compute_crr_array
                df['crr'] = compute_crr_array(
                    df['lat'].values,
                    df['lng'].values,
                    world
                )
            except Exception as e:
                logger.warning("Could not compute CRR for %s: %s", rider['name'], e)
                df['crr'] = 0.004
        else:
            df['crr'] = 0.004
        
        # Set time_sec as index for O(1) lookups
        df = df.set_index('time_sec')
        
        cleaned_riders.append(RiderData(
            rank=rider['rank'],
            activity_id=rider['activity_id'],
            name=rider['name'],
            team=rider['team'],
            data=df,
            finish_time_sec=finish_time,
            weight_kg=rider.get('weight_kg', 75.0),
            height_cm=rider.get('height_cm'),
            player_id=rider.get('player_id'),
            activity_start_time=rider.get('activity_start_time'),
            ttt_time_offset=ttt_time_offset,
            segment_distance_anomaly=rider.get('segment_distance_anomaly', False),
            alignment_warning=alignment_warning,
        ))
    
    # Find global time range
    min_time = min(r.data.index.min() for r in cleaned_riders)
    max_time = max(r.data.index.max() for r in cleaned_riders)
    
    # Cap max_time to the last finisher's time (+ buffer) so the timeline
    # doesn't extend into post-race cooldown data
    if finish_times:
        last_finish = max(finish_times)
        max_time = min(max_time, last_finish + 10)
    
    if progress_callback:
        progress_callback(len(csv_files) + 3, total_steps, "Building elevation profile...")
    
    # Build elevation profile - prefer route data if available, else use reference rider
    ref_rider = max(riders, key=lambda r: len(r['data']))
    if is_shortened_custom_finish:
        elevation_profile = build_elevation_profile(ref_rider['data'])
        logger.info("Using rider telemetry elevation for shortened custom event")
    elif calibrated_game_route is not None and calibrated_game_route.has_leadin:
        profile_distance_m = (finish_line * 1000) if finish_line else max(
            r.data['distance_km'].max() * 1000
            for r in cleaned_riders if len(r.data) > 0
        )
        elevation_profile = build_game_elevation_profile(
            calibrated_game_route, profile_distance_m
        )
        elevation_profile = align_profile_distance_to_riders(
            elevation_profile,
            [{'data': r.data} for r in cleaned_riders if len(r.data) > 0],
        )
        logger.info(
            "Using full game elevation profile: %.2f km (%d points)",
            elevation_profile['distance_km'].iloc[-1],
            len(elevation_profile),
        )
    elif route_data is not None:
        if loop_start_offset is not None:
            # Loop route: rebase elevation profile to match rebased rider distances.
            # Rider distances were shifted by -start_offset, so the elevation profile
            # needs to start from start_offset on the route and wrap around.
            route_dist_m = route_data.distance
            route_alt = route_data.altitude
            route_total_m = route_data.total_distance_m
            
            # Shift distances: new_dist = (original - start_offset) mod route_total
            shifted_dist = (route_dist_m - loop_start_offset) % route_total_m
            
            # Sort by shifted distance to get a proper profile
            sort_idx = np.argsort(shifted_dist)
            elev_dist = shifted_dist[sort_idx] / 1000.0
            elev_alt = route_alt[sort_idx]
            
            # Detect lead-in: if the ref rider has off-route points (deviation=999)
            # at the start, the race has a lead-in that isn't covered by the route
            # data. Use the ref rider's telemetry altitude for that portion and
            # offset the loop data to start where the lead-in ends.
            leadin_offset_km = 0.0
            leadin_elev = None
            ref_data = ref_rider['data']
            if 'route_deviation_m' in ref_data.columns and 'altitude_m' in ref_data.columns:
                dev = ref_data['route_deviation_m'].values
                # Lead-in points have deviation=999 (set in align_riders_to_route)
                leadin_mask = dev >= 500
                if leadin_mask.any() and not leadin_mask.all():
                    # Find where lead-in ends (first on-route point)
                    first_onroute_idx = np.argmax(~leadin_mask)
                    leadin_offset_km = ref_data['distance_km'].iloc[first_onroute_idx]
                    
                    if leadin_offset_km > 0.1:  # Significant lead-in (>100m)
                        # Extract telemetry for the lead-in portion
                        leadin_data = ref_data.iloc[:first_onroute_idx]
                        leadin_dist = leadin_data['distance_km'].values
                        leadin_alt = leadin_data['altitude_m'].values
                        
                        # Resample lead-in at regular 10m intervals for smoothness
                        leadin_range = np.arange(0, leadin_offset_km, 0.01)
                        if len(leadin_range) > 0 and len(leadin_dist) > 1:
                            leadin_interp = interp1d(
                                leadin_dist, leadin_alt,
                                kind='linear', bounds_error=False,
                                fill_value=(leadin_alt[0], leadin_alt[-1])
                            )
                            leadin_elev = pd.DataFrame({
                                'distance_km': leadin_range,
                                'altitude_m': leadin_interp(leadin_range)
                            })
                            logger.info("  Lead-in elevation: %.2f km from rider telemetry "
                                  "(alt %.0f-%.0fm)", leadin_offset_km, leadin_alt.min(), leadin_alt.max())
            
            # The shifted/sorted route distances already align with rebased
            # rider distances (both offset by loop_start_offset).  Do NOT add
            # leadin_offset_km — that would double-count the offset and shift
            # terrain features relative to the riders.  Instead, trim the route
            # data where it overlaps with the lead-in telemetry so the concat
            # produces monotonically increasing distances.
            full_loop_dist = elev_dist.copy()
            full_loop_alt = elev_alt.copy()
            if leadin_elev is not None:
                route_mask = elev_dist >= leadin_offset_km
                elev_dist = elev_dist[route_mask]
                elev_alt = elev_alt[route_mask]
            
            # Extend to cover full race distance (riders may go beyond one loop)
            max_rider_dist = max(r['data']['distance_km'].max() for r in riders if len(r['data']) > 0)
            if max_rider_dist > elev_dist[-1]:
                n_extra_laps = int(np.ceil((max_rider_dist - elev_dist[-1]) / (route_total_m / 1000.0)))
                all_dist = [elev_dist]
                all_alt = [elev_alt]
                for lap in range(1, n_extra_laps + 1):
                    all_dist.append(full_loop_dist + lap * route_total_m / 1000.0)
                    all_alt.append(full_loop_alt)
                elev_dist = np.concatenate(all_dist)
                elev_alt = np.concatenate(all_alt)
            
            # Combine lead-in telemetry + loop route data
            if leadin_elev is not None:
                loop_profile = pd.DataFrame({
                    'distance_km': elev_dist,
                    'altitude_m': elev_alt
                })
                elevation_profile = pd.concat([leadin_elev, loop_profile], ignore_index=True)
            else:
                elevation_profile = pd.DataFrame({
                    'distance_km': elev_dist,
                    'altitude_m': elev_alt
                })
        else:
            elevation_profile = pd.DataFrame({
                'distance_km': route_data.distance / 1000.0,
                'altitude_m': route_data.altitude
            })
    else:
        elevation_profile = build_elevation_profile(ref_rider['data'])

    if (finish_line and elevation_profile is not None
            and not elevation_profile.empty
            and elevation_profile['distance_km'].max() > finish_line):
        finish_altitude = float(np.interp(
            finish_line,
            elevation_profile['distance_km'].to_numpy(dtype=float),
            elevation_profile['altitude_m'].to_numpy(dtype=float),
        ))
        elevation_profile = elevation_profile[
            elevation_profile['distance_km'] < finish_line
        ].copy()
        elevation_profile = pd.concat([
            elevation_profile,
            pd.DataFrame({
                'distance_km': [finish_line],
                'altitude_m': [finish_altitude],
            }),
        ], ignore_index=True)

    # Extract source activity ID from race metadata
    source_activity_id = None
    meta_path = data_path / 'race_meta.json'
    if meta_path.exists():
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            source_activity_id = str(meta.get('source_activity_id', '')) or None
        except Exception:
            pass
    
    route_latlng = None
    if calibrated_game_route is not None:
        route_parts = []
        if calibrated_game_route.has_leadin:
            route_parts.append(calibrated_game_route.leadin_latlng)
        route_parts.append(calibrated_game_route.route_latlng)
        route_latlng = np.vstack(route_parts)
    elif route_data is not None:
        route_latlng = route_data.latlng.copy()

    result = CleanedRaceData(
        race_id=data_path.name,
        route_name=route_name,
        finish_line_km=finish_line or 0.0,
        riders=cleaned_riders,
        elevation_profile=elevation_profile,
        min_time=min_time,
        max_time=max_time,
        source_activity_id=source_activity_id,
        route_slug=route_slug,
        world=world,
        route_geometry_source=route_geometry_source,
        route_latlng=route_latlng,
    )
    
    # Cache if requested
    if cache:
        save_to_cache(result, cache_path)
    
    return result


def determine_finish_line(
    riders: List[Dict],
    data_path: Path,
) -> Optional[float]:
    """Determine the finish line distance in km on the rider distance axis.

    Zwift's segment distance is the complete raced distance, including any
    lead-in, and can crop a custom event before the nominal route endpoint.
    """
    # Try to get from race_meta.json route_id
    meta_path = data_path / 'race_meta.json'
    if meta_path.exists():
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            
            # Use segment distance saved from subgroupResults on the source activity
            segment_dist_cm = meta.get('segment_distance_cm')
            if segment_dist_cm:
                finish = segment_dist_cm / 100000.0
                logger.info("Finish line from race segment distance: %.2f km", finish)
                return finish
        except Exception as e:
            logger.warning("Could not get finish line from meta data: %s", e)

    # The Zwift-reported segment distance (from the race results) is the
    # authoritative finish distance on the rider odometer axis. Prefer it over
    # the route index, which adds the full nominal lead-in and can overshoot
    # the actual raced distance by a few hundred metres.
    seg_dists_cm = [
        rider['segment_distance_cm']
        for rider in riders
        if rider.get('segment_distance_cm')
    ]
    if not seg_dists_cm:
        for rider in riders:
            if rider['metadata']:
                subgroup_results = rider['metadata'].get('subgroupResults', [])
                if subgroup_results:
                    cm = subgroup_results[0].get('segmentDistanceInCentimeters')
                    if cm:
                        seg_dists_cm.append(cm)
    if seg_dists_cm:
        finish = float(np.median(seg_dists_cm)) / 100000.0
        logger.info("Finish line from race segment distance (results): %.2f km", finish)
        return finish

    # Fall back to route_id from the route index (adds nominal lead-in).
    if meta_path.exists():
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            route_id = meta.get('route_id')
            if route_id:
                from shared.route_lookup import get_total_race_distance
                finish = get_total_race_distance(route_id)
                if finish:
                    logger.info("Finish line from route data: %.2f km", finish)
                    return finish
        except Exception as e:
            logger.warning("Could not get finish line from route data: %s", e)
    
    # Fallback: use top-ranked riders' max distances (they definitely finished)
    # Sort by rank and use the top finishers for a reliable estimate
    sorted_riders = sorted(riders, key=lambda r: r['rank'])
    top_riders = sorted_riders[:min(5, len(sorted_riders))]
    finish_distances = [r['data']['distance_km'].max() for r in top_riders]
    finish = float(np.median(finish_distances))
    logger.info("Finish line estimated from top %d riders' max distances: %.2f km", len(top_riders), finish)
    return finish


def build_elevation_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Build a smooth elevation profile from rider data."""
    # Sample at regular distance intervals
    dist_range = np.arange(0, df['distance_km'].max(), 0.01)  # Every 10m
    
    if 'altitude_m' not in df.columns:
        return pd.DataFrame({'distance_km': dist_range, 'altitude_m': 0})
    
    interp = interp1d(
        df['distance_km'].values,
        df['altitude_m'].values,
        kind='linear',
        bounds_error=False,
        fill_value=(df['altitude_m'].iloc[0], df['altitude_m'].iloc[-1])
    )
    
    return pd.DataFrame({
        'distance_km': dist_range,
        'altitude_m': interp(dist_range)
    })


def save_to_cache(data: CleanedRaceData, cache_path: Path):
    """Save cleaned data to cache."""
    cache_dir = cache_path.parent / 'cleaned_data'
    cache_dir.mkdir(exist_ok=True)
    
    # Helper to convert numpy types to Python types
    def to_python(val):
        if hasattr(val, 'item'):
            return val.item()
        return val
    
    # Save each rider's data
    riders_info = []
    for rider in data.riders:
        rider_file = cache_dir / f'rider_{rider.rank}.parquet'
        rider.data.to_parquet(rider_file)
        
        riders_info.append({
            'rank': int(rider.rank),
            'activity_id': str(rider.activity_id),
            'name': str(rider.name) if rider.name else "",
            'team': str(rider.team) if rider.team else "",
            'weight_kg': float(rider.weight_kg),
            'height_cm': float(rider.height_cm) if rider.height_cm is not None else None,
            'player_id': int(rider.player_id) if rider.player_id else None,
            'activity_start_time': rider.activity_start_time,
            'finish_time_sec': to_python(rider.finish_time_sec) if rider.finish_time_sec is not None else None,
            'ttt_time_offset': to_python(rider.ttt_time_offset) if rider.ttt_time_offset is not None else None,
            'segment_distance_anomaly': bool(rider.segment_distance_anomaly),
            'alignment_warning': rider.alignment_warning,
            'data_file': rider_file.name
        })
    
    # Save elevation profile
    elevation_file = cache_dir / 'elevation.parquet'
    data.elevation_profile.to_parquet(elevation_file)
    
    # Save metadata
    meta = {
        'cleaning_version': CLEANING_VERSION,
        'race_id': str(data.race_id),
        'route_name': str(data.route_name) if data.route_name else "",
        'route_slug': str(data.route_slug) if data.route_slug else None,
        'finish_line_km': float(data.finish_line_km),
        'min_time': float(data.min_time),
        'max_time': float(data.max_time),
        'source_activity_id': str(data.source_activity_id) if data.source_activity_id else None,
        'world': data.world,
        'route_geometry_source': data.route_geometry_source,
        'route_latlng': (
            data.route_latlng.tolist()
            if data.route_latlng is not None
            else None
        ),
        'riders': riders_info
    }
    
    with open(cache_path, 'w') as f:
        json.dump(meta, f, indent=2)


def load_from_cache(cache_path: Path) -> Optional[CleanedRaceData]:
    """Load cleaned data from cache."""
    try:
        cache_dir = cache_path.parent / 'cleaned_data'
        
        with open(cache_path) as f:
            meta = json.load(f)
        
        # Check cleaning version — discard stale caches
        cached_version = meta.get('cleaning_version', 0)
        if cached_version != CLEANING_VERSION:
            logger.info("Cache version mismatch (cached=%s, current=%s) — re-cleaning", cached_version, CLEANING_VERSION)
            return None
        
        # Load riders
        riders = []
        for rider_info in meta['riders']:
            rider_file = cache_dir / rider_info['data_file']
            if not rider_file.exists():
                return None
            
            data = pd.read_parquet(rider_file)
            # Set time_sec as index for O(1) lookups (if not already indexed)
            if 'time_sec' in data.columns:
                data = data.set_index('time_sec')
            riders.append(RiderData(
                rank=rider_info['rank'],
                activity_id=rider_info['activity_id'],
                name=rider_info['name'],
                team=rider_info['team'],
                data=data,
                finish_time_sec=rider_info['finish_time_sec'],
                weight_kg=rider_info.get('weight_kg', 75.0),
                height_cm=rider_info.get('height_cm'),
                player_id=rider_info.get('player_id'),
                activity_start_time=rider_info.get('activity_start_time'),
                ttt_time_offset=rider_info.get('ttt_time_offset'),
                segment_distance_anomaly=rider_info.get('segment_distance_anomaly', False),
                alignment_warning=rider_info.get('alignment_warning'),
            ))
        
        # Load elevation
        elevation_file = cache_dir / 'elevation.parquet'
        if not elevation_file.exists():
            return None
        elevation = pd.read_parquet(elevation_file)
        
        return CleanedRaceData(
            race_id=meta['race_id'],
            route_name=meta['route_name'],
            finish_line_km=meta['finish_line_km'],
            riders=riders,
            elevation_profile=elevation,
            min_time=meta['min_time'],
            max_time=meta['max_time'],
            source_activity_id=meta.get('source_activity_id'),
            route_slug=meta.get('route_slug'),
            world=meta.get('world'),
            route_geometry_source=meta.get('route_geometry_source'),
            route_latlng=(
                np.asarray(meta['route_latlng'], dtype=float)
                if meta.get('route_latlng') is not None
                else None
            ),
        )
    except Exception as e:
        logger.warning("Cache load failed: %s", e)
        return None
