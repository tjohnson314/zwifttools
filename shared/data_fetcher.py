"""
Data Fetcher — unified module for fetching Zwift activity and race data.

Handles:
- Single rider activity + telemetry fetching (for bike comparison)
- Full race fetching: all participants' telemetry (for race replay)
"""

import requests
import pandas as pd
import json
import os
import logging
import math
import time as _time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from .utils import calculate_normalized_power
from . import blob_storage
from .zwift_auth import ServiceHeaders, ZwiftAPIError
from .http_pacing import retry_after_seconds

logger = logging.getLogger(__name__)

BASE_URL = "https://us-or-rly101.zwift.com/api"

# Default headers matching the official Zwift mobile client SDK.
# Without a recognised User-Agent the real API may return 406.
_ZWIFT_DEFAULT_HEADERS = {
    'User-Agent':       'Zwift/115 CFNetwork/758.0.2 Darwin/15.0.0',
    'Accept-Encoding':  'gzip',
    'Connection':       'keep-alive',
}

# Max retries for transient Zwift API errors (5xx)
_MAX_RETRIES = 3
_RETRY_BACKOFF = [1, 3]  # seconds to wait between retries


def _request_with_retry(method, url, **kwargs):
    """Make an HTTP request with automatic retry on 5xx errors.
    
    Automatically sets Accept: application/json so the Zwift API
    returns JSON instead of protobuf.
    """
    # Ensure we ask for JSON — Zwift returns protobuf by default on some endpoints
    headers = kwargs.get('headers', {})
    manager = headers.manager if isinstance(headers, ServiceHeaders) else None
    if headers is None:
        headers = {}
    else:
        headers = dict(headers)  # don't mutate caller's dict
    headers.setdefault('Accept', 'application/json')
    # Merge in Zwift client headers (User-Agent, Accept-Encoding, Connection)
    for k, v in _ZWIFT_DEFAULT_HEADERS.items():
        headers.setdefault(k, v)
    kwargs['headers'] = headers

    last_response = None
    auth_retried = False
    attempt = 0
    while attempt < _MAX_RETRIES:
        if manager:
            headers['Authorization'] = f'Bearer {manager.access_token()}'
            manager.wait()
        try:
            response = requests.request(method, url, **kwargs)
        except requests.RequestException:
            if manager:
                raise ZwiftAPIError('Zwift service could not be reached.') from None
            raise
        if manager and response.status_code == 401:
            if auth_retried:
                raise ZwiftAPIError('Zwift service authentication was rejected.')
            manager.access_token(rejected_token=headers['Authorization'][7:])
            auth_retried = True
            continue
        attempt += 1
        if response.status_code == 429:
            # Rate limited — back off and retry
            retry_after = retry_after_seconds(response.headers.get('Retry-After')) or 5
            if manager:
                manager.defer(retry_after)
            elif attempt < _MAX_RETRIES:
                _time.sleep(retry_after)
            last_response = response
            continue
        if response.status_code < 500:
            return response
        last_response = response
        if attempt < _MAX_RETRIES:
            _time.sleep(_RETRY_BACKOFF[attempt - 1])
    return last_response


# ---------------------------------------------------------------------------
# Activity / telemetry helpers (used by both bike comparison and race replay)
# ---------------------------------------------------------------------------

def extract_activity_id(activity_url_or_id):
    """
    Extract activity ID from a Zwift URL or return the ID directly.
    
    Args:
        activity_url_or_id: Zwift activity URL or activity ID
        
    Returns:
        str: The activity ID
    """
    if 'zwift.com' in str(activity_url_or_id):
        return activity_url_or_id.split('/')[-1].split('?')[0]
    return str(activity_url_or_id)


def get_activity_details(activity_id, headers):
    """
    Fetch activity details from the Zwift API.
    
    Args:
        activity_id: The Zwift activity ID
        headers: Authorization headers
        
    Returns:
        tuple: (activity_data dict, error_message) - activity_data is None on error
    """
    url = f"{BASE_URL}/activities/{activity_id}"
    response = _request_with_retry('GET', url, headers=headers, timeout=30)
    
    if response.status_code != 200:
        _raise_service_data_error(response, headers, 'Could not fetch public activity.')
        body = response.text[:200] if response.text else ''
        return None, f"Error fetching activity: {response.status_code} — {body}"
    
    try:
        return response.json(), None
    except Exception as e:
        return None, f"Failed to parse activity JSON: {e} — body: {(response.text or '')[:200]}"


def _extract_own_segment_distance(act_data, activity_id, player_id):
    """Return this rider's own segmentDistanceInCentimeters from their activity.

    Zwift's subgroupResults only lists the podium (topResults) plus the rows
    around the activity owner (nearPlayerResults), so we match the owner's row
    by activity id or profile id.
    """
    if not act_data:
        return None
    sgr = act_data.get('subgroupResults') or {}
    for bucket in ('nearPlayerResults', 'topResults'):
        for r in sgr.get(bucket, []) or []:
            prof = r.get('profile') or {}
            pid = prof.get('id') if prof.get('id') is not None else r.get('profileId')
            same_activity = activity_id and str(r.get('activityId')) == str(activity_id)
            same_profile = player_id is not None and pid == player_id
            if same_activity or same_profile:
                return r.get('segmentDistanceInCentimeters')
    return None


def flag_segment_distance_anomalies(summary_df):
    """Flag riders whose segment distance differs from the field's most common
    value by more than ten meters (1000 cm).

    Adds a boolean 'segment_distance_anomaly' column. Riders with a missing
    segment distance are left unflagged.
    """
    if 'segment_distance_cm' not in summary_df.columns:
        summary_df['segment_distance_anomaly'] = False
        return summary_df
    valid = summary_df['segment_distance_cm'].dropna()
    mode = valid.mode()
    if mode.empty:
        summary_df['segment_distance_anomaly'] = False
        return summary_df
    ref = mode.iloc[0]
    summary_df['segment_distance_anomaly'] = summary_df['segment_distance_cm'].apply(
        lambda v: bool(pd.notna(v) and abs(v - ref) > 1000)
    )
    return summary_df


def fetch_rider_telemetry(activity_id, headers):
    """
    Fetch telemetry data for a single rider.
    
    Args:
        activity_id: The rider's activity ID
        headers: Authorization headers
        
    Returns:
        tuple: (telemetry_data, activity_data, error_message)
               - telemetry_data: dict with raw telemetry
               - activity_data: dict with activity metadata (includes routeId)
               - error_message: string if failed, None on success
    """
    # Get activity details to find file ID
    activity_data, error = get_activity_details(activity_id, headers)
    if error:
        return None, None, error
    
    fitness_data = activity_data.get('fitnessData', {})
    
    if fitness_data.get('status') != 'AVAILABLE':
        return None, activity_data, "No fitness data available"
    
    file_url = fitness_data.get('fullDataUrl') or fitness_data.get('smallDataUrl')
    if not file_url:
        return None, activity_data, "No telemetry file URL"
    
    file_id = file_url.split('/file/')[-1]
    
    # Fetch telemetry
    telem_url = f"{BASE_URL}/activities/{activity_id}/file/{file_id}"
    telem_response = _request_with_retry('GET', telem_url, headers=headers, timeout=30)
    
    if telem_response.status_code != 200:
        _raise_service_data_error(telem_response, headers, 'Could not fetch public activity telemetry.')
        body = telem_response.text[:200] if telem_response.text else ''
        return None, activity_data, f"Telemetry error: {telem_response.status_code} — {body}"
    
    try:
        return telem_response.json(), activity_data, None
    except Exception as e:
        return None, activity_data, f"Failed to parse telemetry JSON: {e} — body: {(telem_response.text or '')[:200]}"


def _raise_service_data_error(response, headers, message):
    if isinstance(headers, ServiceHeaders):
        status = response.status_code
        if status == 401 or status >= 500:
            status = 503
        raise ZwiftAPIError(message, status, response.headers.get('Retry-After'))


def convert_telemetry_to_dataframe(telem_data):
    """
    Convert raw telemetry data to a pandas DataFrame with proper units.
    
    Args:
        telem_data: Raw telemetry dict from API
        
    Returns:
        pd.DataFrame with columns: time_sec, power_watts, hr_bpm, cadence_rpm,
                                   speed_kmh, distance_km, altitude_m
    """
    frame = pd.DataFrame({
        'time_sec': telem_data.get('timeInSec', []),
        'power_watts': telem_data.get('powerInWatts', []),
        'hr_bpm': telem_data.get('heartRate', []),
        'cadence_rpm': telem_data.get('cadencePerMin', []),
        'speed_kmh': [s * 3.6 / 100 for s in telem_data.get('speedInCmPerSec', [])],
        'distance_km': [d / 100000 for d in telem_data.get('distanceInCm', [])],
        'altitude_m': [a / 100 for a in telem_data.get('altitudeInCm', [])]
    })
    # GPS is retained for route and segment matching. API payloads have used
    # both abbreviated and descriptive field names over time.
    latitude = (telem_data.get('latitude') or telem_data.get('lat')
                or telem_data.get('latitudeInDegrees') or telem_data.get('latInDegrees'))
    longitude = (telem_data.get('longitude') or telem_data.get('lng')
                 or telem_data.get('lon') or telem_data.get('longitudeInDegrees')
                 or telem_data.get('lonInDegrees'))
    if latitude is None and longitude is None:
        latlng = telem_data.get('latlng') or telem_data.get('latLng')
        if latlng and len(latlng) == len(frame):
            def coordinates(point):
                if isinstance(point, dict):
                    point = point.get('value') or point.get('coordinates')
                return (point[0], point[1]) if point and len(point) >= 2 else (None, None)
            pairs = [coordinates(point) for point in latlng]
            latitude = [pair[0] for pair in pairs]
            longitude = [pair[1] for pair in pairs]
    if latitude is not None and longitude is not None and len(latitude) == len(frame) and len(longitude) == len(frame):
        frame['lat'] = latitude
        frame['lng'] = longitude
    return frame


# ---------------------------------------------------------------------------
# Race-specific fetching (for race replay)
# ---------------------------------------------------------------------------

def get_race_entries(event_subgroup_id, headers, limit=50):
    """
    Fetch all race participants from the race-results API.
    
    Handles pagination to fetch all entries, not just the first page.
    
    Args:
        event_subgroup_id: The event subgroup ID from activity details
        headers: Authorization headers
        limit: Number of entries per page (API limit)
        
    Returns:
        tuple: (list of participant dicts, error_message) - list is None on error
    """
    all_entries = []
    start = 0
    
    while True:
        url = f"{BASE_URL}/race-results/entries"
        params = {
            'event_subgroup_id': event_subgroup_id,
            'limit': limit,
            'start': start
        }
        response = _request_with_retry('GET', url, headers=headers, params=params, timeout=30)
        
        if response.status_code != 200:
            _raise_service_data_error(response, headers, 'Could not fetch public race results.')
            body = response.text[:200] if response.text else ''
            return None, f"Error fetching race results: {response.status_code} — {body}"
        
        # Guard against empty or non-JSON responses
        body_text = response.text.strip() if response.text else ''
        if not body_text or not body_text.startswith(('{', '[')):
            return None, f"Race results returned non-JSON response (status {response.status_code}): {body_text[:200]}"
        
        try:
            race_data = response.json()
        except Exception as e:
            return None, f"Failed to parse race results JSON: {e} — body: {body_text[:200]}"
        
        entries = race_data.get('entries', [])
        
        if not entries:
            break
        
        all_entries.extend(entries)
        
        if len(entries) < limit:
            break
        
        start += limit
    
    if not all_entries:
        return None, "No race entries found."
    
    # Log the first entry's keys so we know what the API returns
    if all_entries:
        first = all_entries[0]
        logger.debug("Race result entry keys: %s", list(first.keys()))
        ad = first.get('activityData', {})
        if ad:
            logger.debug("  activityData keys: %s", list(ad.keys()))

    participants = []
    for entry in all_entries:
        rank = entry.get('rank')
        profile_data = entry.get('profileData', {})
        activity_data_entry = entry.get('activityData', {})
        name = f"{profile_data.get('firstName', '')} {profile_data.get('lastName', '')}".strip()
        result_activity_id = activity_data_entry.get('activityId')
        weight_grams = profile_data.get('weightInGrams', 0) or profile_data.get('weight', 0)
        try:
            recorded_weight_kg = float(weight_grams) / 1000 if weight_grams else None
        except (TypeError, ValueError):
            recorded_weight_kg = None
        weight_is_event_recorded = (
            recorded_weight_kg is not None
            and math.isfinite(recorded_weight_kg)
            and recorded_weight_kg > 0
        )
        weight_kg = round(recorded_weight_kg, 1) if weight_is_event_recorded else 75.0
        player_id = entry.get('profileId')  # Numeric Zwift profile ID

        # Extract race distance from the entry if available
        # The API may provide this in activityData or at the entry level
        segment_distance_cm = entry.get('segmentDistanceInCentimeters')
        elapsed_ms = activity_data_entry.get('durationInMilliseconds') or activity_data_entry.get('elapsedMs')

        if result_activity_id:
            p = {
                'rank': rank,
                'name': name,
                'activity_id': str(result_activity_id),
                'weight_kg': weight_kg,
                'weight_is_event_recorded': weight_is_event_recorded,
                'player_id': int(player_id) if player_id else None,
            }
            if segment_distance_cm:
                p['segment_distance_cm'] = segment_distance_cm
            if elapsed_ms:
                p['elapsed_ms'] = elapsed_ms
            end_date = activity_data_entry.get('endDate')
            if end_date:
                p['end_date'] = end_date
            height_cm = profile_data.get('heightInCentimeters')
            if height_cm:
                p['height_cm'] = height_cm
            participants.append(p)
    
    return participants, None


def deduplicate_ranks(participants):
    """Ensure each participant has a unique rank.
    
    Zwift may assign the same rank to multiple riders (ties, DNFs, etc.).
    This reassigns duplicates to the next available rank to avoid file collisions.
    """
    used_ranks = set()
    for p in participants:
        rank = p['rank']
        while rank in used_ranks:
            rank += 1
        p['rank'] = rank
        used_ranks.add(rank)
    return participants


def save_rider_data(output_dir, rank, activity_id, df, telem_data, route_id=None):
    """
    Save rider telemetry data to CSV and JSON files.
    
    Args:
        output_dir: Directory to save files
        rank: Rider's finishing rank
        activity_id: Rider's activity ID
        df: DataFrame with processed telemetry
        telem_data: Raw telemetry dict
        route_id: Optional route ID to include in JSON
    """
    csv_path = os.path.join(output_dir, f"rank{rank}_{activity_id}.csv")
    df.to_csv(csv_path, index=False)
    
    telem_data['routeId'] = route_id
    json_path = os.path.join(output_dir, f"rank{rank}_{activity_id}_raw.json")
    with open(json_path, 'w') as f:
        json.dump(telem_data, f)


def _load_cached_riders(output_dir, force_refresh):
    """Index successful activity downloads, never the current race roster."""
    if force_refresh:
        return {}
    summary_path = os.path.join(output_dir, "complete_race_summary.csv")
    if not os.path.exists(summary_path):
        race_id = os.path.basename(output_dir)
        if blob_storage.race_exists_in_blob(race_id):
            os.makedirs(output_dir, exist_ok=True)
            blob_storage.download_race_dir(race_id, output_dir)
    if not os.path.exists(summary_path):
        return {}
    try:
        summary = pd.read_csv(summary_path, dtype={'activity_id': str})
        return {
            row['activity_id']: row
            for row in summary.to_dict('records')
            if row.get('status') == 'SUCCESS'
        }
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("Could not read activity cache %s: %s", summary_path, exc)
        return {}


def _reuse_cached_rider(participant, output_dir, cached_riders):
    activity_id = participant['activity_id']
    cached = cached_riders.get(activity_id)
    if cached is None:
        return None
    old_rank = int(cached['rank'])
    csv_path = os.path.join(output_dir, f"rank{old_rank}_{activity_id}.csv")
    json_path = os.path.join(output_dir, f"rank{old_rank}_{activity_id}_raw.json")
    if not os.path.exists(csv_path) or not os.path.exists(json_path):
        return None
    try:
        df = pd.read_csv(csv_path)
        with open(json_path) as f:
            telemetry = json.load(f)
    except (OSError, ValueError) as exc:
        logger.warning("Could not reuse activity %s: %s", activity_id, exc)
        return None
    if old_rank != participant['rank']:
        save_rider_data(
            output_dir, participant['rank'], activity_id, df, telemetry,
            telemetry.get('routeId'),
        )
    result = {**cached, **participant}
    if 'elapsed_ms' not in participant:
        result.pop('elapsed_ms', None)
    # The activity's own segment distance is more complete than podium results.
    if pd.notna(cached.get('segment_distance_cm')):
        result['segment_distance_cm'] = cached['segment_distance_cm']
    return result


def _race_summary_dataframe(rows):
    return pd.DataFrame([
        {**row, 'player_id': str(row['player_id']) if row.get('player_id') is not None else None}
        for row in rows
    ])


def get_event_subgroups(event_id, headers):
    """
    Fetch all subgroups for a Zwift event.

    Args:
        event_id: The parent event ID
        headers: Authorization headers

    Returns:
        tuple: (list of subgroup dicts with 'id' and 'label', error_message)
    """
    url = f"{BASE_URL}/events/{event_id}"
    response = _request_with_retry('GET', url, headers=headers, timeout=15)
    if response.status_code != 200:
        _raise_service_data_error(response, headers, 'Could not fetch public event.')
        return None, f"Error fetching event {event_id}: {response.status_code}"
    try:
        event_data = response.json()
    except Exception as e:
        return None, f"Failed to parse event JSON: {e}"

    subgroups = []
    # Map Zwift subgroupLabel integers to letters
    LABEL_MAP = {1: 'A', 2: 'B', 3: 'C', 4: 'D', 5: 'E'}
    for sg in event_data.get('eventSubgroups', []):
        sg_id = sg.get('id')
        if sg_id:
            label_raw = sg.get('subgroupLabel') or sg.get('label')
            if isinstance(label_raw, int):
                label = LABEL_MAP.get(label_raw, chr(64 + label_raw))
            elif isinstance(label_raw, str) and len(label_raw) == 1:
                label = label_raw.upper()
            else:
                label = str(label_raw) if label_raw else '?'
            subgroups.append({
                'id': sg_id,
                'label': label,
                'route_id': sg.get('routeId'),
                'start_location': sg.get('startLocation'),
                'event_subgroup_start': sg.get('eventSubgroupStart'),
                'event_tags': event_data.get('tags') or [],
                'subgroup_tags': sg.get('tags') or [],
                'rules_set': sg.get('rulesSet') or event_data.get('rulesSet') or [],
            })
    if not subgroups:
        return None, f"No subgroups found for event {event_id}"
    # Sort A, B, C, D, E
    subgroups.sort(key=lambda s: s['label'])
    return subgroups, None


def fetch_all_subgroups_from_activity(activity_url_or_id, headers, output_base_dir=".",
                                       progress_callback=None, force_refresh=False):
    """
    Fetch race data for ALL subgroups (categories) in the same event.

    Uses one activity to find the parent event, retrieves all subgroups,
    then fetches each subgroup's race data sequentially.

    Returns:
        tuple: (list of (output_dir, subgroup_label) tuples, event_id, race_name, error_message)
    """
    # Step 1-3: Extract activity ID and event info
    activity_id = extract_activity_id(activity_url_or_id)
    activity_data, error = get_activity_details(activity_id, headers)
    if error:
        return None, None, None, error

    event_info = activity_data.get('eventInfo', {})
    race_name = event_info.get('name', 'Unknown Race')
    event_id = event_info.get('id')
    if not event_id:
        return None, None, None, "No event ID found. Is this a race activity?"

    # Step 4: Get all subgroups for this event
    subgroups, error = get_event_subgroups(event_id, headers)
    if error:
        return None, None, None, error

    if progress_callback:
        progress_callback(0, 0, f"Found {len(subgroups)} categories: {', '.join(s['label'] for s in subgroups)}", type="status")

    # Step 5: Fetch each subgroup's race data
    results = []
    cumulative_fetched = 0
    for sg in subgroups:
        sg_id = sg['id']
        label = sg['label']

        if progress_callback:
            progress_callback(0, 0, label, type="category")

        # Wrap the progress callback to prefix with category label
        def sg_progress(current, total, name, _label=label):
            nonlocal cumulative_fetched
            if progress_callback:
                progress_callback(cumulative_fetched + current, 0, f"[Cat {_label}] {name}")

        output_dir = os.path.join(output_base_dir, f"race_data_{sg_id}")
        meta_path = os.path.join(output_dir, "race_meta.json")

        cached_riders = _load_cached_riders(output_dir, force_refresh)

        # Fetch participants for this subgroup
        participants, error = get_race_entries(sg_id, headers)
        if error:
            logger.warning("Could not fetch Cat %s (subgroup %s): %s", label, sg_id, error)
            continue

        participants = deduplicate_ranks(participants)
        total_riders = len(participants)
        os.makedirs(output_dir, exist_ok=True)

        # Save metadata
        meta = {
            'race_name': race_name,
            'event_id': event_id,
            'event_subgroup_id': sg_id,
            'source_activity_id': activity_id,
            'race_start_time': sg.get('event_subgroup_start') or activity_data.get('startDate'),
            'activity_start_time': activity_data.get('startDate'),
            'world_id': activity_data.get('worldId'),
            'route_id': sg.get('route_id'),
            'start_location': sg.get('start_location'),
            'subgroup_label': label,
            **{key: sg[key] for key in ('event_tags', 'subgroup_tags', 'rules_set') if key in sg},
        }
        with open(meta_path, 'w') as f:
            json.dump(meta, f)

        # Clean cached cleaned data
        import shutil
        cleaned_cache_json = os.path.join(output_dir, "cleaned_cache.json")
        cleaned_data_dir = os.path.join(output_dir, "cleaned_data")
        if os.path.exists(cleaned_cache_json):
            os.remove(cleaned_cache_json)
        if os.path.exists(cleaned_data_dir):
            shutil.rmtree(cleaned_data_dir)

        # Fetch telemetry concurrently
        _CONCURRENT_WORKERS = 5
        _progress_lock = threading.Lock()
        _progress_count = [0]

        def fetch_one(p, _output_dir=output_dir):
            act_id = p['activity_id']
            cached = _reuse_cached_rider(p, _output_dir, cached_riders)
            if cached is None:
                telem_data, act_data, err = fetch_rider_telemetry(act_id, headers)
            with _progress_lock:
                _progress_count[0] += 1
                current = _progress_count[0]
            sg_progress(current, total_riders, p['name'])
            if cached is not None:
                return cached
            if err:
                return {'rank': p['rank'], 'name': p['name'], 'activity_id': act_id,
                        'weight_kg': p.get('weight_kg', 75.0), 'player_id': p.get('player_id'), 'status': err}
            df = convert_telemetry_to_dataframe(telem_data)
            rider_route_id = act_data.get('routeId') if act_data else None
            save_rider_data(_output_dir, p['rank'], act_id, df, telem_data, rider_route_id)
            np_value = calculate_normalized_power(df['power_watts']) if len(df) > 0 else None
            result = {
                'rank': p['rank'], 'name': p['name'], 'activity_id': act_id,
                'weight_kg': p.get('weight_kg', 75.0), 'height_cm': p.get('height_cm'),
                'weight_is_event_recorded': p.get('weight_is_event_recorded', False),
                'player_id': p.get('player_id'),
                'activity_start_time': act_data.get('startDate') if act_data else None,
                'status': 'SUCCESS',
                'duration_sec': df['time_sec'].max() if len(df) > 0 else 0,
                'avg_power': round(df['power_watts'].mean(), 1) if len(df) > 0 else 0,
                'normalized_power': np_value,
                'max_power': df['power_watts'].max() if len(df) > 0 else 0,
                'avg_hr': round(df['hr_bpm'].mean(), 1) if len(df) > 0 else 0,
                'data_points': len(df),
                'segment_distance_cm': _extract_own_segment_distance(act_data, act_id, p.get('player_id')) or p.get('segment_distance_cm'),
            }
            if p.get('elapsed_ms'):
                result['elapsed_ms'] = p['elapsed_ms']
            return result

        summary_data = []
        _progress_count[0] = 0
        with ThreadPoolExecutor(max_workers=_CONCURRENT_WORKERS) as executor:
            future_to_idx = {executor.submit(fetch_one, p): idx for idx, p in enumerate(participants)}
            results_by_idx = {}
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results_by_idx[idx] = future.result()
                except Exception as e:
                    p = participants[idx]
                    results_by_idx[idx] = {
                        'rank': p['rank'], 'name': p['name'], 'activity_id': p['activity_id'],
                        'weight_kg': p.get('weight_kg', 75.0), 'player_id': p.get('player_id'),
                        'status': f'Exception: {e}',
                    }
            for idx in range(len(participants)):
                summary_data.append(results_by_idx[idx])

        summary_df = _race_summary_dataframe(summary_data)
        summary_df = flag_segment_distance_anomalies(summary_df)
        summary_df.to_csv(os.path.join(output_dir, "complete_race_summary.csv"), index=False)
        success_count = len([s for s in summary_data if s.get('status') == 'SUCCESS'])
        cumulative_fetched += success_count

        from shared import blob_storage
        blob_storage.upload_race_dir(f"race_data_{sg_id}", output_dir)

        results.append((output_dir, label, sg_id))

    if not results:
        return None, None, None, "No subgroup data could be fetched"

    return results, event_id, race_name, None


def fetch_race_from_activity(activity_url_or_id, headers, output_base_dir=".", progress_callback=None, force_refresh=False,
                             event_subgroup_id=None):
    """
    Fetch race data from a Zwift activity URL or ID.
    
    Orchestrates:
    1. Getting activity details to find the event subgroup ID
    2. Fetching all race participants
    3. Downloading telemetry for each participant
    4. Saving all data to files
    
    The participant list is always fetched from Zwift. Successful individual
    activities are reused by activity ID within the event subgroup directory.
    Set force_refresh=True to re-download those activities too.
    
    Args:
        activity_url_or_id: Zwift activity URL or activity ID
        headers: Authorization headers dict (e.g. {'Authorization': 'Bearer ...'})
        output_base_dir: Base directory for output files
        progress_callback: Optional callback(current, total, rider_name)
        force_refresh: If True, re-fetch even if data already exists
        event_subgroup_id: Optional target subgroup within the source event
    
    Returns:
        tuple: (output_dir, message)
    """
    # Step 1: Extract activity ID
    activity_id = extract_activity_id(activity_url_or_id)
    
    # Step 2: Get activity details
    activity_data, error = get_activity_details(activity_id, headers)
    if error:
        return None, error
    
    # Step 3: Get event info
    event_info = activity_data.get('eventInfo', {})
    race_name = event_info.get('name', 'Unknown Race')
    source_subgroup_id = event_info.get('eventSubGroupId')
    event_subgroup_id = event_subgroup_id or source_subgroup_id
    
    if not event_subgroup_id:
        return None, "No event subgroup ID found. Is this a race activity?"
    
    # Step 4: Directory keyed by event_subgroup_id (so all riders map to same race)
    output_dir = os.path.join(output_base_dir, f"race_data_{event_subgroup_id}")
    meta_path = os.path.join(output_dir, "race_meta.json")
    
    cached_riders = _load_cached_riders(output_dir, force_refresh)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Delete cleaned cache so it gets regenerated from fresh data
    import shutil
    cleaned_cache_json = os.path.join(output_dir, "cleaned_cache.json")
    cleaned_data_dir = os.path.join(output_dir, "cleaned_data")
    if os.path.exists(cleaned_cache_json):
        os.remove(cleaned_cache_json)
    if os.path.exists(cleaned_data_dir):
        shutil.rmtree(cleaned_data_dir)
    
    # Save race metadata (including start time for stream matching)
    race_start_time = activity_data.get('startDate')  # ISO 8601 UTC (pen join time)
    event_id = event_info.get('id')  # Parent event ID (e.g. 5421702)
    world_id = activity_data.get('worldId')  # Zwift world number
    
    # Extract segment distance from subgroupResults on the source activity
    segment_distance_cm = None
    sgr = activity_data.get('subgroupResults', {}) if event_subgroup_id == source_subgroup_id else {}
    top_results = sgr.get('topResults', [])
    # Per-rider segment distance keyed by profile id (same source as the race-wide value)
    segment_distance_by_profile = {}
    if top_results:
        logger.info("topResults: %d entries (podium only)", len(top_results))
        segment_distance_cm = top_results[0].get('segmentDistanceInCentimeters')
        if segment_distance_cm:
            logger.info("Race segment distance from subgroupResults: %.2f km", segment_distance_cm / 100000)
        for tr in top_results:
            prof = tr.get('profile') or {}
            pid = prof.get('id') if prof.get('id') is not None else (tr.get('profileId') or tr.get('playerId'))
            sd = tr.get('segmentDistanceInCentimeters')
            if pid is not None and sd is not None:
                segment_distance_by_profile[int(pid)] = sd
    else:
        logger.warning("No subgroupResults.topResults on source activity — per-rider segment distance unavailable")
    
    # Get event details (start time, route) from the parent event API
    event_start_time = None
    route_id = None
    start_location = None
    rules_set = []
    equipment_tags = {}
    if event_id:
        try:
            event_url = f"{BASE_URL}/events/{event_id}"
            event_resp = _request_with_retry('GET', event_url, headers=headers, timeout=15)
            if event_resp.status_code == 200:
                event_data = event_resp.json()
                equipment_tags = {
                    'event_tags': event_data.get('tags') or [],
                    'subgroup_tags': [],
                }
                # Find our subgroup in the event's subgroup list
                for esg in event_data.get('eventSubgroups', []):
                    if esg.get('id') == event_subgroup_id:
                        event_start_time = esg.get('eventSubgroupStart')
                        route_id = esg.get('routeId')
                        start_location = esg.get('startLocation')
                        rules_set = esg.get('rulesSet') or event_data.get('rulesSet') or []
                        equipment_tags['subgroup_tags'] = esg.get('tags') or []
                        if event_start_time:
                            logger.info("Event start time: %s", event_start_time)
                        if route_id:
                            logger.info("Event route ID: %s", route_id)
                        break
            else:
                logger.warning("Could not fetch event %s: %s", event_id, event_resp.status_code)
        except Exception as e:
            logger.warning("Could not fetch event details: %s", e)
    
    meta = {
        'race_name': race_name,
        'event_id': event_id,
        'event_subgroup_id': event_subgroup_id,
        'source_activity_id': activity_id,
        'race_start_time': event_start_time or race_start_time,
        'activity_start_time': race_start_time,
        'world_id': world_id,
        'route_id': route_id,
        'start_location': start_location,
        'rules_set': rules_set,
        **equipment_tags,
    }
    if segment_distance_cm:
        meta['segment_distance_cm'] = segment_distance_cm
    
    with open(meta_path, 'w') as f:
        json.dump(meta, f)
    
    # Step 5: Get all race participants
    participants, error = get_race_entries(event_subgroup_id, headers)
    if error:
        return None, error
    
    # Step 6: Fetch telemetry for each participant (concurrent)
    participants = deduplicate_ranks(participants)
    # Attach per-rider segment distance from the source activity's subgroupResults
    if segment_distance_by_profile:
        matched = 0
        for p in participants:
            pid = p.get('player_id')
            if pid is not None and int(pid) in segment_distance_by_profile:
                p['segment_distance_cm'] = segment_distance_by_profile[int(pid)]
                matched += 1
        logger.info("Matched per-rider segment distance for %d/%d riders", matched, len(participants))
    total_riders = len(participants)
    _CONCURRENT_WORKERS = 5
    
    # Thread-safe progress counter
    _progress_lock = threading.Lock()
    _progress_count = [0]  # mutable container for closure
    
    def fetch_one(p):
        """Fetch a single rider's telemetry. Returns a summary dict."""
        act_id = p['activity_id']
        cached = _reuse_cached_rider(p, output_dir, cached_riders)
        if cached is None:
            telem_data, act_data, error = fetch_rider_telemetry(act_id, headers)
        
        # Report progress
        with _progress_lock:
            _progress_count[0] += 1
            current = _progress_count[0]
        if progress_callback:
            progress_callback(current, total_riders, p['name'])
        if cached is not None:
            return cached
        
        if error:
            return {
                'rank': p['rank'],
                'name': p['name'],
                'activity_id': act_id,
                'weight_kg': p.get('weight_kg', 75.0),
                'player_id': p.get('player_id'),
                'status': error
            }
        
        df = convert_telemetry_to_dataframe(telem_data)
        rider_route_id = act_data.get('routeId') if act_data else None
        save_rider_data(output_dir, p['rank'], act_id, df, telem_data, rider_route_id)
        
        file_url = act_data.get('fitnessData', {}).get('fullDataUrl', '') or act_data.get('fitnessData', {}).get('smallDataUrl', '')
        file_id = file_url.split('/file/')[-1] if file_url else None
        
        np_value = calculate_normalized_power(df['power_watts']) if len(df) > 0 else None
        
        result = {
            'rank': p['rank'],
            'name': p['name'],
            'activity_id': act_id,
            'weight_kg': p.get('weight_kg', 75.0),
            'weight_is_event_recorded': p.get('weight_is_event_recorded', False),
            'height_cm': p.get('height_cm'),
            'player_id': p.get('player_id'),
            'file_id': file_id,
            'activity_start_time': act_data.get('startDate') if act_data else None,
            'status': 'SUCCESS',
            'duration_sec': df['time_sec'].max() if len(df) > 0 else 0,
            'avg_power': round(df['power_watts'].mean(), 1) if len(df) > 0 else 0,
            'normalized_power': np_value,
            'max_power': df['power_watts'].max() if len(df) > 0 else 0,
            'avg_hr': round(df['hr_bpm'].mean(), 1) if len(df) > 0 else 0,
            'data_points': len(df),
            'segment_distance_cm': _extract_own_segment_distance(act_data, act_id, p.get('player_id')) or p.get('segment_distance_cm'),
        }
        if p.get('elapsed_ms'):
            result['elapsed_ms'] = p['elapsed_ms']
        return result
    
    # Fetch all riders concurrently, preserving original order
    summary_data = []
    with ThreadPoolExecutor(max_workers=_CONCURRENT_WORKERS) as executor:
        future_to_idx = {
            executor.submit(fetch_one, p): idx
            for idx, p in enumerate(participants)
        }
        results_by_idx = {}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results_by_idx[idx] = future.result()
            except Exception as e:
                p = participants[idx]
                results_by_idx[idx] = {
                    'rank': p['rank'],
                    'name': p['name'],
                    'activity_id': p['activity_id'],
                    'weight_kg': p.get('weight_kg', 75.0),
                    'player_id': p.get('player_id'),
                    'status': f'Exception: {e}'
                }
        # Reassemble in original participant order
        for idx in range(len(participants)):
            summary_data.append(results_by_idx[idx])
    
    # Step 7: Save summary
    summary_df = _race_summary_dataframe(summary_data)
    summary_df = flag_segment_distance_anomalies(summary_df)
    summary_df.to_csv(os.path.join(output_dir, "complete_race_summary.csv"), index=False)
    
    success_count = len([s for s in summary_data if s.get('status') == 'SUCCESS'])

    # Persist to blob storage so the cache survives redeployments
    race_dir_name = f"race_data_{event_subgroup_id}"
    blob_storage.upload_race_dir(race_dir_name, output_dir)

    return output_dir, f"Loaded: {race_name} ({success_count} riders)"
