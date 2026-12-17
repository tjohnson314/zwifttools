"""
Zwift Tools Web App.

A Flask web app serving pages and JSON/streaming APIs for:
- Bike Comparison and Top Performers: compare equipment stats and performance
- TT and TTT Pacing: plan individual and team time-trial efforts
- Race Replay, Ride Compare and TTT Analysis: analyze multi-rider telemetry
- My Activities, Power Dashboard and Segment PRs: explore rider performance
- Critical Power, Workout Analysis and Workout Route: model and plan training
- Surface Map: inspect route geometry, road surfaces and timing arches
- Event Inspector, Power Play, DIRT and ZRL: inspect events and race results

Shared services handle public Zwift data fetching, rider selection, caching,
game-derived equipment data and downloadable datasets.

Run with: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, render_template, jsonify, request, redirect, url_for, session, Response, send_file, send_from_directory, stream_with_context
import numpy as np
import pandas as pd
from pathlib import Path
import os
import logging
import secrets
import requests
import gzip
import json
import time
import queue
import threading
import re
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from scipy.ndimage import uniform_filter1d
from scipy.optimize import brentq

import math

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(name)s: %(message)s',
)
logger = logging.getLogger(__name__)

from bike_comparison.bike_data import get_bike_database, get_bike_stats, BASE_CDA
from bike_comparison.physics import compare_bike_setups, frontal_area_from_rider, rider_cda, estimate_draft_efficiency, calculate_power_for_speed
from bike_comparison.pacing_planner import (
    list_routes,
    list_segments,
    load_route_profile,
    load_route_map_data,
    load_segment_profile,
    load_segment_geometry,
    plan_tt_pacing,
    truncate_route_profile,
    constant_power_time,
)
from bike_comparison.ttt_planner import (
    MAX_TEAM_SIZE as TTT_MAX_TEAM_SIZE,
    TTTRider,
    plan_ttt_pacing,
)
from bike_comparison.workout_route import simulate_workout_route, validate_workout
from shared.utils import calculate_normalized_power
from shared.datetime_utils import parse_iso_datetime
from shared.power_curve import (
    build_power_intervals_seconds as _build_power_intervals_seconds,
    format_interval_label as _format_interval_label,
    compute_peak_power_curve as _compute_peak_power_curve,
)
from shared.data_fetcher import (
    fetch_rider_telemetry, convert_telemetry_to_dataframe,
    fetch_race_from_activity, get_activity_details,
    get_race_entries, save_rider_data, extract_activity_id,
    _request_with_retry, _race_summary_dataframe, BASE_URL
)
from shared.route_lookup import get_route_info
from shared import blob_storage
from shared.segment_prs import catalog_version, segment_map_id, world_segments, find_traversals
from shared.workouts import load_workouts, workout_index, power_telemetry, parse_workout, MAX_WORKOUT_BYTES
from shared.zwift_auth import server_token_manager, ZwiftAPIError
from race_replay.event_physics import ReplayEquipment, resolve_event_equipment

try:
    from garmin_fit_sdk import Decoder, Stream
    HAS_FIT_SDK = True
except ImportError:
    HAS_FIT_SDK = False

app = Flask(__name__, template_folder='templates', static_folder='static')

# Use a stable secret key so sessions survive restarts and work across Gunicorn workers
app.secret_key = os.environ.get('SECRET_KEY', secrets.token_hex(32))

# Global bike database
_db = None

# In-memory progress tracker for power dashboard loading.
_power_dashboard_progress = {}
_power_dashboard_progress_lock = threading.Lock()

def get_db():
    global _db
    if _db is None:
        _db = get_bike_database()
    return _db


def _safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_text(value, default=''):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _set_power_dashboard_progress(progress_id: str | None, **fields):
    """Update in-memory progress fields for a power dashboard build."""
    if not progress_id:
        return

    with _power_dashboard_progress_lock:
        state = _power_dashboard_progress.get(progress_id, {
            'status': 'starting',
            'updated_at': time.time(),
        })
        state.update(fields)
        state['updated_at'] = time.time()
        _power_dashboard_progress[progress_id] = state


@app.route('/api/power_dashboard_progress')
def api_power_dashboard_progress():
    """Return the latest server-side progress for a power dashboard load."""
    progress_id = request.args.get('progress_id')
    if not progress_id:
        return jsonify({'error': 'progress_id required'}), 400

    with _power_dashboard_progress_lock:
        state = _power_dashboard_progress.get(progress_id)

    if not state:
        return jsonify({'status': 'not_found'})

    return jsonify(state)


@app.before_request
def clear_legacy_auth():
    for key in ('tokens', 'oauth_state'):
        session.pop(key, None)


@app.after_request
def private_upload_responses(response):
    if request.path in ('/api/upload_fit', '/api/compare', '/api/best_bikes',
                        '/api/workouts/upload', '/api/workout_route_plan'):
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.errorhandler(ZwiftAPIError)
def zwift_service_error(error):
    response = jsonify({'error': str(error)})
    response.status_code = error.status_code
    if error.retry_after:
        response.headers['Retry-After'] = str(error.retry_after)
    return response


def get_headers(required=True):
    """Resolve server-only credentials; optional auth is for saved data only."""
    try:
        return server_token_manager.headers()
    except ZwiftAPIError:
        if required:
            raise
        return None


def _validated_zwift_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{1,20}', value) or int(value) <= 0:
        raise ZwiftAPIError('zwift_id must be a positive numeric ID.', 400)
    return str(int(value))


def _selected_zwift_id():
    return _validated_zwift_id(request.args.get('zwift_id'))


def _check_zwift_response(response, message):
    if response.status_code == 200:
        return
    status = response.status_code
    if status == 401 or status >= 500:
        status = 503
    raise ZwiftAPIError(message, status, response.headers.get('Retry-After'))


def _fetch_profile(profile_id, headers):
    response = _request_with_retry(
        'GET', f'{BASE_URL}/profiles/{profile_id}', headers=headers, timeout=15)
    _check_zwift_response(response, 'Could not fetch public rider profile.')
    try:
        profile = response.json()
    except ValueError:
        raise ZwiftAPIError('Invalid profile response from Zwift.', 502) from None
    if not isinstance(profile, dict) or str(profile.get('id')) != profile_id:
        raise ZwiftAPIError('Invalid profile response from Zwift.', 502)
    return profile


def _check_activity_owner(activity, profile_id):
    owner = (activity or {}).get('profileId') or ((activity or {}).get('profile') or {}).get('id')
    if str(owner) != profile_id:
        raise ZwiftAPIError('Activity does not belong to the selected rider.', 403)


def _check_telemetry_error(error):
    if error and error != 'No fitness data available':
        raise ZwiftAPIError(str(error), 502)


def _fetch_batch_telemetry(activity_id, headers):
    try:
        return fetch_rider_telemetry(activity_id, headers)
    except ZwiftAPIError as error:
        if error.status_code not in (403, 404):
            raise
        logger.info("Activity %s is inaccessible: %s", activity_id, error)
        return None, None, 'Activity or telemetry is private or unavailable.'


@app.route('/auth/login')
def auth_login():
    return redirect(url_for('index'))


@app.route('/auth/login', methods=['POST'])
def auth_login_post():
    return jsonify({'error': 'Visitor login is disabled.'}), 410


@app.route('/auth/callback')
def auth_callback():
    return jsonify({'error': 'Visitor OAuth callback is retired.'}), 410


@app.route('/auth/logout')
def auth_logout():
    """Clear session and log out."""
    session.pop('tokens', None)
    return redirect(url_for('index'))


@app.route('/auth/status')
def auth_status():
    """Check authentication status."""
    return jsonify({'authenticated': False, 'service_configured': server_token_manager.configured})


@app.route('/')
def index():
    """Landing page with links to both tools."""
    logged_in = False
    return render_template('landing.html', logged_in=logged_in,
                           dev_tools=_surface_map_dev_available())


@app.route('/favicon.ico')
def favicon():
    """Serve favicon.ico from the app root, which browsers request directly."""
    return send_from_directory(
        os.path.join(app.static_folder, 'img'), 'favicon.ico', mimetype='image/vnd.microsoft.icon'
    )


@app.route('/robots.txt')
def robots_txt():
    return app.send_static_file('robots.txt')


@app.route('/apple-touch-icon.png')
@app.route('/apple-touch-icon-precomposed.png')
def apple_touch_icon():
    return app.send_static_file('img/apple-touch-icon.png')


@app.route('/bike-comparison')
def bike_comparison():
    """Bike comparison tool."""
    return render_template('bike_comparison.html')


@app.route('/critical-power')
def critical_power():
    """Critical power calculator with regression plot."""
    return render_template('critical_power.html')


@app.route('/race-replay')
def race_replay():
    """Race replay tool."""
    # The FAQ quotes the analyzer's thresholds, so they stay in sync with the code.
    from race_replay import race_analyzer
    return render_template('race_replay.html', ra=race_analyzer)


@app.route('/event-inspector')
def event_inspector():
    return render_template('event_inspector.html')


@app.route('/power-play')
def power_play():
    return render_template('power_play.html')


@app.route('/api/power-play/resolve/<event_id>')
def api_power_play_resolve(event_id):
    from shared.power_play import is_power_play

    if not re.fullmatch(r'[0-9]{1,20}', event_id) or int(event_id) <= 0:
        return jsonify({'error': 'Event ID must be a positive numeric ID.'}), 400
    event_id = str(int(event_id))
    force_refresh = request.args.get('force_refresh') == '1'
    try:
        for meta_path in Path('race_data').glob('race_data_*/race_meta.json'):
            with meta_path.open(encoding='utf-8') as handle:
                meta = json.load(handle)
            if str(meta.get('event_id')) != event_id:
                continue
            if not is_power_play(meta.get('race_name')):
                raise ValueError('This leaderboard is only available for Stage 1 - Zwift Power Play.')
            if not force_refresh or meta.get('source_activity_id'):
                return jsonify({
                    'race_id': meta_path.parent.name,
                    'source_activity_id': str(meta['source_activity_id']) if meta.get('source_activity_id') else None,
                })

        headers = get_headers()
        if not headers:
            return jsonify({'error': 'Zwift service unavailable.'}), 503
        response = _request_with_retry(
            'GET', f'{BASE_URL}/events/{event_id}', headers=headers, timeout=30)
        _check_zwift_response(response, 'Could not fetch Power Play event settings.')
        event = response.json()
        if not isinstance(event, dict) or str(event.get('id')) != event_id:
            raise ZwiftAPIError('Invalid event response from Zwift.', 502)
        if not is_power_play(event.get('name')):
            raise ValueError('This leaderboard is only available for Stage 1 - Zwift Power Play.')
        pens = event.get('eventSubgroups', [])
        if len(pens) != 1:
            raise ValueError('Stage 1 - Zwift Power Play requires an event with exactly one pen.')
        subgroup_id = str(pens[0]['id'])
        if not re.fullmatch(r'[0-9]{1,20}', subgroup_id) or int(subgroup_id) <= 0:
            raise ValueError('Invalid event pen ID.')
        race_id = f'race_data_{subgroup_id}'
        if not force_refresh and blob_storage.race_exists_in_blob(race_id):
            return jsonify({'race_id': race_id, 'source_activity_id': None})
        participants, error = get_race_entries(subgroup_id, headers)
        if error:
            raise ZwiftAPIError(error, 502)
        source = next((rider['activity_id'] for rider in participants if rider.get('activity_id')), None)
        if source is None:
            return jsonify({'error': 'No rider activities are available for this event yet.'}), 404
        return jsonify({'race_id': None, 'source_activity_id': str(source)})
    except (ValueError, KeyError, TypeError) as error:
        logger.warning("Invalid Power Play event %s: %s", event_id, error)
        return jsonify({'error': str(error)}), 400
    except OSError:
        logger.exception("Could not read Power Play event %s", event_id)
        return jsonify({'error': 'Could not read cached race metadata.'}), 500


@app.route('/api/power-play/leaderboard/<race_id>')
def api_power_play_leaderboard(race_id):
    from shared.power_play import RACE_ID_PATTERN, build_leaderboard

    if not re.fullmatch(RACE_ID_PATTERN, race_id):
        return jsonify({'error': 'Invalid cached race ID.'}), 400

    def restore(directory_id):
        path = Path('race_data') / directory_id
        if not (path / 'complete_race_summary.csv').exists() and not (path / 'event_manifest.json').exists():
            if blob_storage.race_exists_in_blob(directory_id):
                path.mkdir(parents=True, exist_ok=True)
                blob_storage.download_race_dir(directory_id, path)
        return path

    try:
        path = restore(race_id)
        manifest_path = path / 'event_manifest.json'
        if manifest_path.exists():
            with manifest_path.open(encoding='utf-8') as handle:
                manifest = json.load(handle)
            for group in manifest['subgroups']:
                if not re.fullmatch(RACE_ID_PATTERN, group['race_id']):
                    raise ValueError('Invalid subgroup race ID.')
                restore(group['race_id'])
        return jsonify(build_leaderboard(path))
    except FileNotFoundError:
        logger.warning("Power Play race data not found: %s", race_id)
        return jsonify({'error': 'Race data is unavailable. Fetch the race using an activity ID.'}), 404
    except (ValueError, KeyError, TypeError) as error:
        logger.warning("Invalid Power Play race %s: %s", race_id, error)
        return jsonify({'error': str(error)}), 400
    except OSError:
        logger.exception("Could not read Power Play race %s", race_id)
        return jsonify({'error': 'Could not read cached race data.'}), 500


@app.route('/api/events/<event_id>')
def api_event_settings(event_id):
    if not re.fullmatch(r'[0-9]{1,20}', event_id) or int(event_id) <= 0:
        raise ZwiftAPIError('event_id must be a positive numeric ID.', 400)
    event_id = str(int(event_id))
    response = _request_with_retry(
        'GET', f'{BASE_URL}/events/{event_id}',
        headers=get_headers(), timeout=30)
    _check_zwift_response(response, 'Could not fetch event settings from Zwift. '
                          'The event may be private, unavailable, or inaccessible to the service account.')
    try:
        event = response.json()
    except ValueError:
        raise ZwiftAPIError('Invalid event response from Zwift.', 502) from None
    if not isinstance(event, dict) or str(event.get('id')) != event_id:
        raise ZwiftAPIError('Invalid event response from Zwift.', 502)
    raw_json = json.dumps(event, indent=2, ensure_ascii=True)
    if request.args.get('view') == 'readable':
        from shared.event_settings import summarize_event
        result = jsonify({
            'summary_html': render_template('_event_summary.html', summary=summarize_event(event)),
            'raw_json': raw_json,
        })
        result.headers['Cache-Control'] = 'no-store'
        return result
    return Response(
        raw_json,
        mimetype='application/json', headers={'Cache-Control': 'no-store'})


@app.route('/tt-prediction')
def tt_prediction():
    return render_template('tt_prediction.html')


@app.route('/api/tt-prediction/events/<event_id>')
def api_tt_prediction_event(event_id):
    from bike_comparison.tt_prediction import event_course, finite_number

    event_id = _validated_zwift_id(event_id)
    headers = get_headers()
    response = _request_with_retry('GET', f'{BASE_URL}/events/{event_id}', headers=headers, timeout=30)
    _check_zwift_response(response, 'Could not fetch the TT event.')
    try:
        event = response.json()
    except ValueError:
        raise ZwiftAPIError('Invalid event response from Zwift.', 502) from None
    if not isinstance(event, dict) or str(event.get('id')) != event_id:
        raise ZwiftAPIError('Invalid event response from Zwift.', 502)
    event_type = str(event.get('eventType') or event.get('type') or '').removeprefix('EVENT_TYPE_')
    if event_type not in ('TIME_TRIAL', 'TT'):
        raise ZwiftAPIError('Choose an individual time-trial event (TIME_TRIAL).', 400)
    if event.get('sport') not in (None, 'CYCLING'):
        raise ZwiftAPIError('Choose a cycling time trial.', 400)
    subgroups = event.get('eventSubgroups')
    if not isinstance(subgroups, list) or not subgroups:
        raise ZwiftAPIError('The event has no available pens.', 502)
    pens = []
    for pen in subgroups:
        if not isinstance(pen, dict):
            raise ZwiftAPIError('Invalid event pen response from Zwift.', 502)
        pen_id = _validated_zwift_id(str(pen.get('id')))
        label = pen.get('subgroupLabel') or pen.get('label') or '?'
        if isinstance(label, int) and 1 <= label <= 26:
            label = chr(64 + label)
        result = {'id': pen_id, 'label': str(label), 'riders': []}
        try:
            result['course'] = event_course(event, pen)
        except ValueError as error:
            result['error'] = str(error)
        seen = set()
        start = 0
        while True:
            response = _request_with_retry(
                'GET', f'{BASE_URL}/events/subgroups/entrants/{pen_id}',
                headers=headers, params={'participation': 'signed_up', 'registered_before': 0,
                                         'start': start, 'limit': 100, 'type': 'all'}, timeout=30)
            _check_zwift_response(response, f'Could not fetch signups for pen {label}.')
            try:
                entrants = response.json()
            except ValueError:
                raise ZwiftAPIError('Invalid signup response from Zwift.', 502) from None
            if not isinstance(entrants, list):
                raise ZwiftAPIError('Invalid signup response from Zwift.', 502)
            if not entrants:
                break
            added = 0
            for profile in entrants:
                if not isinstance(profile, dict):
                    raise ZwiftAPIError('Invalid signup profile from Zwift.', 502)
                zid = _validated_zwift_id(str(profile.get('id')))
                if zid in seen:
                    continue
                seen.add(zid)
                added += 1
                rider = {'zwift_id': zid,
                         'name': f"{profile.get('firstName') or ''} {profile.get('lastName') or ''}".strip()
                                 or f'Rider {zid}'}
                weight, height = _ttt_profile_measurements(profile)
                rider.update(weight_kg=weight, height_cm=height)
                try:
                    rider['cp_w'] = finite_number(profile.get('ftp'), 'Profile FTP / CP')
                    finite_number(weight, 'Profile weight')
                    finite_number(height, 'Profile height')
                except ValueError as error:
                    rider['error'] = str(error)
                result['riders'].append(rider)
            if not added:
                raise ZwiftAPIError('Signup pagination did not advance; the roster may be incomplete.', 502)
            start += len(entrants)
        pens.append(result)
    response = jsonify({'id': event_id, 'name': event.get('name') or f'Event {event_id}',
                        'pens': sorted(pens, key=lambda pen: pen['label'])})
    response.headers['Cache-Control'] = 'no-store'
    return response


@app.route('/api/tt-prediction/plan', methods=['POST'])
def api_tt_prediction_plan():
    from bike_comparison.tt_prediction import load_event_course, predict_finish

    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get('course'), dict):
        return jsonify({'error': 'A course and rider measurements are required.'}), 400
    try:
        route = load_event_course(body['course'])
        result = predict_finish(route, cp_w=body.get('cp_w'), weight_kg=body.get('weight_kg'),
                                height_cm=body.get('height_cm'))
    except ValueError as error:
        return jsonify({'error': str(error)}), 400
    except OSError:
        logger.exception('TT prediction geometry/equipment could not be loaded')
        return jsonify({'error': 'Prediction geometry or equipment is unavailable.'}), 500
    response = jsonify(result)
    response.headers['Cache-Control'] = 'no-store'
    return response


_DIRT_ROSTER_FILE = Path(__file__).parent / 'dirt_s14_roster.json'
_DIRT_STATS_FILE = Path(__file__).parent / 'dirt_s14_stats.json'


@app.route('/dirt')
def dirt_roster():
    """Browse the DIRT Racing Series season 14 roster."""
    return render_template('dirt_roster.html')


@app.route('/api/dirt/roster')
def api_dirt_roster():
    """Serve the collected roster without requiring visitors to sign in."""
    try:
        with _DIRT_ROSTER_FILE.open(encoding='utf-8') as handle:
            roster = json.load(handle)
    except FileNotFoundError:
        return jsonify({'error': 'The season 14 roster has not been collected yet.'}), 503
    except (OSError, json.JSONDecodeError):
        logger.exception('Could not load DIRT roster')
        return jsonify({'error': 'The season 14 roster is temporarily unavailable.'}), 503
    return jsonify(roster)


@app.route('/api/dirt/stats')
def api_dirt_stats():
    """Serve the saved ZwiftRacing ratings and power curves."""
    try:
        with _DIRT_STATS_FILE.open(encoding='utf-8') as handle:
            stats = json.load(handle)
    except FileNotFoundError:
        return jsonify({'error': 'ZwiftRacing stats have not been collected yet.'}), 503
    except (OSError, json.JSONDecodeError):
        logger.exception('Could not load DIRT rider stats')
        return jsonify({'error': 'ZwiftRacing stats are temporarily unavailable.'}), 503
    return jsonify(stats)


@app.route('/zrl/leaderboard')
def zrl_leaderboard():
    """ZRL Stage 1 leaderboard shell until the official activities are loaded."""
    route = get_route_info(1247427185)
    subgroup_id = request.args.get('subgroup_id', '').strip()
    return render_template('zrl_leaderboard.html', route=route, subgroup_id=subgroup_id)


_zrl_stream_cache = {}
_ZRL_EVENT_CATALOG_FILE = Path(__file__).parent / 'zrl_event_catalog.json'


def _zrl_stream_context(participants):
    """Return race timing and rider IDs needed for YouTube stream matching."""
    start_epochs = [
        start_epoch for participant in participants
        if (start_epoch := _ttt_rider_start_epoch(participant)) is not None
    ]
    elapsed_seconds = [
        float(participant['elapsed_ms']) / 1000.0
        for participant in participants
        if participant.get('elapsed_ms') is not None
    ]
    player_ids = sorted({
        int(participant['player_id'])
        for participant in participants
        if participant.get('player_id') is not None
    })
    if not start_epochs or not elapsed_seconds:
        return None
    race_start = datetime.fromtimestamp(
        float(np.median(start_epochs)), tz=timezone.utc
    )
    return {
        'race_start_time': race_start.isoformat().replace('+00:00', 'Z'),
        'race_duration_sec': max(elapsed_seconds),
        'player_ids': player_ids,
    }


@app.route('/api/zrl/leaderboard')
def api_zrl_leaderboard():
    """Build the Montmartre Mixer leaderboard from one ZRL event subgroup."""
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    raw_subgroup_id = request.args.get('subgroup_id', '').strip()
    if not raw_subgroup_id:
        return jsonify({'error': 'subgroup_id is required'}), 400
    try:
        subgroup_id = int(raw_subgroup_id)
    except ValueError:
        return jsonify({'error': 'subgroup_id must be a number'}), 400

    participants, error = get_race_entries(subgroup_id, headers)
    if error:
        return jsonify({'error': error}), 502

    from shared.zrl_leaderboard import build_leaderboard

    def fetch_one(participant):
        telemetry, _, telemetry_error = _fetch_batch_telemetry(
            participant['activity_id'], headers
        )
        if telemetry_error:
            logger.warning('ZRL telemetry unavailable for %s: %s', participant['activity_id'], telemetry_error)
            return participant['activity_id'], None
        return participant['activity_id'], convert_telemetry_to_dataframe(telemetry)

    telemetry_by_activity = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(fetch_one, participant) for participant in participants]
        for future in as_completed(futures):
            activity_id, dataframe = future.result()
            if dataframe is not None:
                telemetry_by_activity[str(activity_id)] = dataframe

    if not telemetry_by_activity:
        return jsonify({'error': 'No rider telemetry could be fetched.'}), 502

    result = build_leaderboard(participants, telemetry_by_activity)
    from shared.wtrl_teams import add_team_scores
    add_team_scores(result, subgroup_id)
    result['subgroup_id'] = subgroup_id
    result['participants_total'] = len(participants)
    result['telemetry_riders'] = len(telemetry_by_activity)
    result['route_matched_riders'] = result.get('route_matched_riders', 0)
    if not result['segment_geometry_available']:
        result['segment_geometry_error'] = 'GPS boundary geometry is not loaded for the configured segments.'
    response = jsonify(result)
    if request.args.get('refresh'):
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
    return response


@app.route('/api/zrl/catalog')
def api_zrl_catalog():
    """Return the persisted WTRL selector to Zwift subgroup catalog."""
    try:
        with _ZRL_EVENT_CATALOG_FILE.open(encoding='utf-8-sig') as handle:
            return jsonify(json.load(handle))
    except (OSError, json.JSONDecodeError) as exc:
        logger.exception('Could not load ZRL event catalog')
        return jsonify({'error': str(exc)}), 500


@app.route('/api/zrl/leaderboard_stream')
def api_zrl_leaderboard_stream():
    """Stream ZRL rider telemetry progress, then emit the final leaderboard."""
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503
    try:
        subgroup_id = int(request.args.get('subgroup_id', '').strip())
    except ValueError:
        return jsonify({'error': 'subgroup_id is required and must be a number'}), 400

    def fetch_events():
        participants, error = get_race_entries(subgroup_id, headers)
        if error:
            yield f"data: {json.dumps({'error': error})}\n\n"
            return
        yield f"data: {json.dumps({'progress': True, 'type': 'status', 'name': 'Found participants', 'current': 0, 'total': len(participants)})}\n\n"

        def fetch_one(participant):
            telemetry, _, telemetry_error = _fetch_batch_telemetry(participant['activity_id'], headers)
            if telemetry_error:
                return participant['activity_id'], None
            return participant['activity_id'], convert_telemetry_to_dataframe(telemetry)

        telemetry_by_activity = {}
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = {pool.submit(fetch_one, participant): participant for participant in participants}
            for current, future in enumerate(as_completed(futures), start=1):
                activity_id, dataframe = future.result()
                if dataframe is not None:
                    telemetry_by_activity[str(activity_id)] = dataframe
                participant = futures[future]
                yield f"data: {json.dumps({'progress': True, 'type': 'rider', 'name': participant.get('name', activity_id), 'current': current, 'total': len(participants)})}\n\n"

        if not telemetry_by_activity:
            yield f"data: {json.dumps({'error': 'No rider telemetry could be fetched.'})}\n\n"
            return
        from shared.zrl_leaderboard import build_leaderboard
        result = build_leaderboard(participants, telemetry_by_activity)
        from shared.wtrl_teams import add_team_scores
        add_team_scores(result, subgroup_id)
        result.update({
            'subgroup_id': subgroup_id,
            'participants_total': len(participants),
            'telemetry_riders': len(telemetry_by_activity),
            'route_matched_riders': result.get('route_matched_riders', 0),
        })
        if not result['segment_geometry_available']:
            result['segment_geometry_error'] = 'GPS route geometry is not available for the configured segments.'
        yield f"data: {json.dumps(result)}\n\n"

    @stream_with_context
    def events():
        try:
            yield from fetch_events()
        except ZwiftAPIError as error:
            yield f"data: {json.dumps({'error': str(error)})}\n\n"

    return Response(events(), mimetype='text/event-stream', headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


@app.route('/api/zrl/streams')
def api_zrl_streams():
    """Find known YouTube streamers who rode in one ZRL subgroup."""
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    raw_subgroup_id = request.args.get('subgroup_id', '').strip()
    if not raw_subgroup_id.isdigit():
        return jsonify({'error': 'subgroup_id is required and must be a number'}), 400
    subgroup_id = int(raw_subgroup_id)
    force_refresh = bool(request.args.get('refresh'))
    if not force_refresh and subgroup_id in _zrl_stream_cache:
        return jsonify(_zrl_stream_cache[subgroup_id])

    from shared.youtube_streams import find_matching_streams, get_api_key

    if not get_api_key():
        return jsonify({'streams': [], 'note': 'YOUTUBE_API_KEY not configured'})

    participants, error = get_race_entries(subgroup_id, headers)
    if error:
        return jsonify({'streams': [], 'error': error}), 502
    context = _zrl_stream_context(participants)
    if context is None:
        return jsonify({'streams': [], 'note': 'Race timing is unavailable'})
    if not context['player_ids']:
        return jsonify({'streams': [], 'note': 'No player IDs available'})

    streams = find_matching_streams(
        race_start_time=context['race_start_time'],
        race_duration_sec=context['race_duration_sec'],
        rider_player_ids=context['player_ids'],
    )
    result = {
        'streams': streams,
        'race_start_time': context['race_start_time'],
    }
    _zrl_stream_cache[subgroup_id] = result
    return jsonify(result)




@app.route('/surface-map')
def surface_map():
    """Surface map / route explorer tool."""
    return render_template('surface_map.html',
                           google_maps_api_key=os.environ.get('GOOGLE_MAPS_API_KEY', ''))


@app.route('/api/surface_map/worlds')
def api_surface_map_worlds():
    """List worlds that have both surface and route data."""
    try:
        from shared.surface_map import list_worlds
        return jsonify({'worlds': list_worlds()})
    except Exception as e:
        logger.exception("Error listing surface-map worlds")
        return jsonify({'error': str(e)}), 500


@app.route('/api/surface_map/world/<int:map_id>')
def api_surface_map_world(map_id):
    """Return a world's road network (coloured by surface) and its route list."""
    try:
        from shared.surface_map import get_world_surfaces
        data = get_world_surfaces(map_id)
        data['timing_segments'] = [segment for segment in list_segments() if segment['course_id'] == map_id]
        return jsonify(data)
    except FileNotFoundError:
        return jsonify({'error': f'No data for world {map_id}'}), 404
    except Exception as e:
        logger.exception("Error loading surface-map world %s", map_id)
        return jsonify({'error': str(e)}), 500


@app.route('/api/surface_map/route/<int:map_id>/<int:name_hash>')
def api_surface_map_route(map_id, name_hash):
    """Return one route's geometry, elevation, and per-point surface."""
    mode = request.args.get('mode')
    if mode not in (None, 'race', 'free_ride'):
        return jsonify({'error': 'Unknown route mode'}), 400
    try:
        from shared.surface_map import get_route
        data = get_route(map_id, name_hash, mode=mode)
        if data is None:
            return jsonify({'error': 'Route not found'}), 404
        return jsonify(data)
    except FileNotFoundError:
        return jsonify({'error': f'No data for world {map_id}'}), 404
    except Exception as e:
        logger.exception("Error loading surface-map route %s/%s", map_id, name_hash)
        return jsonify({'error': str(e)}), 500


@app.route('/api/surface_map/segment/<segment_id>')
def api_surface_map_segment(segment_id):
    """Return a complete directional segment in the map's route-detail format."""
    try:
        return jsonify(load_segment_geometry(segment_id))
    except ValueError as error:
        return jsonify({'error': str(error)}), 404
    except OSError:
        logger.exception("Could not load surface-map segment %s", segment_id)
        return jsonify({'error': 'Could not load segment geometry. Please try again.'}), 502


@app.route('/api/surface_map/segment/<segment_id>/routes')
def api_surface_map_segment_routes(segment_id):
    """First complete segment crossing from each route's free-ride start."""
    try:
        from shared.surface_map import get_route, get_route_start_options, segment_starts_on_free_ride_leadin
        segment = load_segment_geometry(segment_id)
        routes = []
        for route_hash in segment['matching_route_hashes']:
            row = {'nameHash': route_hash, 'start_distance_m': None, 'status': 'free_ride_unavailable'}
            options = get_route_start_options(segment['mapID'], route_hash)
            if options and 'free_ride' in options['available_modes']:
                if options['leadin_by_mode']['free_ride']['distance_m'] is None:
                    row['status'] = 'leadin_unavailable'
                else:
                    route = get_route(segment['mapID'], route_hash, mode='free_ride')
                    if route is None:
                        raise ValueError('Matching route geometry unavailable')
                    markers = [marker for marker in route['segments']
                               if str(marker['hash']) == segment_id.split(':', 1)[1]]
                    starts = [marker['start_distance_m'] for marker in markers
                              if marker['start_distance_m'] is not None]
                    leadin_starts = segment_starts_on_free_ride_leadin(segment['mapID'], route, segment)
                    if leadin_starts is None:
                        row['status'] = 'start_unavailable'
                    else:
                        starts.extend(leadin_starts)
                        row['status'] = 'available' if starts else 'start_unavailable' if markers else 'not_on_free_ride'
                        if starts:
                            row['start_distance_m'] = min(starts)
            routes.append(row)
        return jsonify({'routes': routes})
    except ValueError as error:
        return jsonify({'error': str(error)}), 404
    except OSError:
        logger.exception("Could not load matching route starts for segment %s", segment_id)
        return jsonify({'error': 'Could not load matching route starts. Please try again.'}), 502


# --- Surface Map (developer view) -------------------------------------------
# Reads road.xml straight from the local Zwift WAD files, so these routes are
# only reachable on a dev machine with the game client installed.

def _surface_map_dev_available():
    try:
        from shared import surface_map_dev
        return surface_map_dev.is_available()
    except Exception:
        logger.exception("surface_map_dev availability check failed")
        return False


@app.route('/surface-map-dev')
def surface_map_dev_page():
    """Developer road/XML inspector (local only)."""
    if not _surface_map_dev_available():
        return redirect(url_for('surface_map'))
    return render_template('surface_map_dev.html')


@app.route('/api/surface_map_dev/worlds')
def api_surface_map_dev_worlds():
    if not _surface_map_dev_available():
        return jsonify({'error': 'Not available'}), 404
    try:
        from shared import surface_map_dev
        return jsonify({'worlds': surface_map_dev.list_dev_worlds()})
    except Exception as e:
        logger.exception("Error listing surface-map-dev worlds")
        return jsonify({'error': str(e)}), 500


@app.route('/api/surface_map_dev/world/<int:map_id>/roads')
def api_surface_map_dev_roads(map_id):
    if not _surface_map_dev_available():
        return jsonify({'error': 'Not available'}), 404
    try:
        from shared import surface_map_dev
        return jsonify(surface_map_dev.get_world_roads(map_id))
    except FileNotFoundError:
        return jsonify({'error': f'No data for world {map_id}'}), 404
    except Exception as e:
        logger.exception("Error loading surface-map-dev roads for world %s", map_id)
        return jsonify({'error': str(e)}), 500


@app.route('/api/surface_map_dev/world/<int:map_id>/timing-arches')
def api_surface_map_dev_timing_arches(map_id):
    if not _surface_map_dev_available():
        return jsonify({'error': 'Not available'}), 404
    try:
        from shared import surface_map_dev
        return jsonify(surface_map_dev.get_world_timing_arches(map_id))
    except FileNotFoundError:
        return jsonify({'error': f'No data for world {map_id}'}), 404
    except Exception as e:
        logger.exception("Error loading surface-map-dev timing arches for world %s", map_id)
        return jsonify({'error': str(e)}), 500


@app.route('/api/surface_map_dev/world/<int:map_id>/road/<int:road_id>')
def api_surface_map_dev_road(map_id, road_id):
    if not _surface_map_dev_available():
        return jsonify({'error': 'Not available'}), 404
    try:
        from shared import surface_map_dev
        data = surface_map_dev.get_road_detail(map_id, road_id)
        if data is None:
            return jsonify({'error': 'Road not found'}), 404
        return jsonify(data)
    except FileNotFoundError:
        return jsonify({'error': f'No data for world {map_id}'}), 404
    except Exception as e:
        logger.exception("Error loading surface-map-dev road %s/%s", map_id, road_id)
        return jsonify({'error': str(e)}), 500


@app.route('/top-performers')
def top_performers():
    """Top-performers scatter: CdA reduction vs weight reduction per frame+wheel."""
    return render_template('top_performers.html')


@app.route('/top-performers-tt')
def top_performers_tt():
    """Keep existing TT links pointing to the combined chart in TT mode."""
    args = request.args.to_dict()
    args['bike'] = 'tt'
    return redirect(url_for('top_performers', **args))


@app.route('/my-activities')
def my_activities():
    """Activities for an explicitly selected public rider."""
    return render_template('my_activities.html')


@app.route('/workout-analysis')
def workout_analysis():
    return render_template('workout_analysis.html')


@app.route('/api/workouts')
@app.route('/api/workouts/<workout_id>')
def api_workouts(workout_id=None):
    try:
        if workout_id is None:
            return jsonify({'workouts': workout_index()})
        workout = load_workouts().get(workout_id)
        if workout is None:
            return jsonify({'error': 'Workout not found'}), 404
        return jsonify(workout)
    except (OSError, ValueError, KeyError):
        logger.exception("Could not load workout catalog")
        return jsonify({'error': 'Workout catalog unavailable. Run tools\\extract_zwift_workouts.py.'}), 503


@app.route('/workout-route')
def workout_route():
    return render_template('workout_route.html')


@app.route('/api/workout_route_plan', methods=['POST'])
def api_workout_route_plan():
    if request.content_length is not None and request.content_length > 4 * MAX_WORKOUT_BYTES:
        return jsonify({'error': 'Workout request is too large.'}), 413
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({'error': 'Expected a JSON object.'}), 400
    try:
        if body.get('workout_id') and body.get('custom_workout') is not None:
            raise ValueError("Choose either a built-in or custom workout, not both.")
        if body.get('workout_id'):
            try:
                workout = load_workouts().get(str(body['workout_id']))
            except (OSError, ValueError, KeyError):
                logger.exception("Could not load workout catalog")
                return jsonify({'error': 'Workout catalog unavailable.'}), 503
            if workout is None:
                raise ValueError("Workout not found.")
        else:
            workout = body.get('custom_workout')
        validate_workout(workout)
        numbers = {}
        for key in ('rider_weight_kg', 'rider_height_cm', 'ftp_w', 'untargeted_percent'):
            value = body.get(key, 75.0 if key == 'untargeted_percent' else None)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number.")
            if value < 0 or (key != 'untargeted_percent' and value == 0):
                raise ValueError(f"{key} must be {'non-negative' if key == 'untargeted_percent' else 'positive'}.")
            numbers[key] = value
        level = body.get('upgrade_level', 0)
        if isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= 5:
            raise ValueError("upgrade_level must be an integer from 0 to 5.")
        include_leadin = body.get('include_leadin', True)
        if not isinstance(include_leadin, bool):
            raise ValueError("include_leadin must be a boolean.")
        route_info = next((route for route in list_routes()
                           if str(route['id']) == str(body.get('route_id'))), None)
        if route_info is None:
            raise ValueError("Choose a route with available geometry.")
        bike = get_db().get_bike_stats(str(body.get('frame_id', '')), body.get('wheel_id') or None, level,
                                      body.get('lightning_aero_socks', False))
        if bike is None:
            raise ValueError("Unknown frame/wheel configuration.")
        route = load_route_profile(
            str(route_info['id']), route_info['name'], world=route_info['world'],
            include_leadin=include_leadin, mode='free_ride',
        )
        if include_leadin and route.surfaces is None:
            raise ValueError("Lead-in geometry unavailable for this route. Uncheck Include lead-in to estimate the main route only.")
        from shared.surface_lookup import get_bike_type_for_frame
        result = simulate_workout_route(
            route, workout, rider_weight_kg=numbers['rider_weight_kg'],
            bike_weight_kg=bike.weight_kg,
            cda=rider_cda(numbers['rider_height_cm'] / 100, numbers['rider_weight_kg']) + bike.cda_bias,
            ftp_w=numbers['ftp_w'], untargeted_percent=numbers['untargeted_percent'],
            bike_type=get_bike_type_for_frame(bike.frame_type),
            crr_reduction=bike.crr_reduction,
        )
        result.update(route_name=route.name, workout_name=workout.get('name', 'Custom workout'),
                      include_leadin=include_leadin, route_mode='free_ride')
        return jsonify(result)
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        logger.warning("Invalid workout route estimate: %s", error)
        return jsonify({'error': str(error)}), 400
    except (OSError, RuntimeError) as error:
        logger.exception("Workout route estimate failed")
        return jsonify({'error': str(error)}), 500


@app.route('/api/workouts/upload', methods=['POST'])
def api_upload_workout():
    if request.content_length is not None and request.content_length > MAX_WORKOUT_BYTES + 65536:
        return jsonify({'error': 'Workout file must be 1 MiB or smaller.'}), 413
    uploaded = request.files.get('file')
    if uploaded is None or not uploaded.filename:
        return jsonify({'error': 'Choose a custom .zwo workout file.'}), 400
    filename = uploaded.filename.replace('\\', '/').rsplit('/', 1)[-1]
    if not filename.lower().endswith('.zwo'):
        return jsonify({'error': 'Workout file must have a .zwo extension.'}), 400
    data = uploaded.read(MAX_WORKOUT_BYTES + 1)
    if len(data) > MAX_WORKOUT_BYTES:
        return jsonify({'error': 'Workout file must be 1 MiB or smaller.'}), 413
    try:
        workout = parse_workout(filename, data)
    except (ValueError, KeyError, SyntaxError, OverflowError) as error:
        logger.warning("Invalid custom workout: %s", error)
        return jsonify({'error': f'Invalid workout file: {error}'}), 400
    if workout is None:
        return jsonify({'error': 'Choose a time-based cycling .zwo workout with at least one timed block.'}), 400
    return jsonify(workout)


@app.route('/api/workout_activity/<activity_id>')
def api_workout_activity(activity_id):
    if not activity_id.isascii() or not activity_id.isdigit():
        return jsonify({'error': 'Activity ID must be numeric'}), 400
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503
    if not activity_id.isascii() or not activity_id.isdigit():
        return jsonify({'error': 'Activity ID must be numeric'}), 400
    try:
        telemetry, activity, error = fetch_rider_telemetry(int(activity_id), headers)
        if error:
            return jsonify({'error': error}), 502
        samples = power_telemetry(telemetry or {})
        return jsonify({
            'activity_id': activity_id,
            'profile_id': str((activity or {}).get('profileId') or
                              ((activity or {}).get('profile') or {}).get('id') or '') or None,
            'name': (activity or {}).get('name') or f'Activity {activity_id}',
            **samples,
        })
    except ValueError as error:
        logger.warning("Invalid workout activity %s: %s", activity_id, error)
        return jsonify({'error': str(error)}), 422
    except requests.RequestException:
        logger.exception("Could not fetch workout activity %s", activity_id)
        return jsonify({'error': 'Could not fetch activity from Zwift. Please try again.'}), 502


@app.route('/power')
def power_dashboard():
    """ZwiftPower-style power profile dashboard for a selected rider."""
    return render_template('power_dashboard.html')


@app.route('/api/power_dashboard/matching_segments', methods=['POST'])
def api_power_dashboard_matching_segments():
    profile_id = _selected_zwift_id()
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({'error': 'Provide pinned power and duration as JSON.'}), 400
    for field in ('power_w', 'duration_sec', 'critical_power_w'):
        value = payload.get(field)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            return jsonify({'error': 'Pinned power, duration and critical power must be finite and positive; values are not clipped.'}), 400
    for field in ('power_w', 'critical_power_w'):
        payload[field] = math.floor(payload[field] + 0.5)
        if payload[field] <= 0:
            return jsonify({'error': 'Pinned power and critical power must round to positive whole watts.'}), 400
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503
    try:
        profile = _fetch_profile(profile_id, headers)
        weight_kg, height_cm = _ttt_profile_measurements(profile)
        if weight_kg is None or height_cm is None:
            return jsonify({'error': 'Current rider height and weight are required for segment simulation.'}), 422
        setup = _get_efficiency_setup()
        if setup is None:
            return jsonify({'error': 'Reference all-rounder bike configuration unavailable'}), 503
        cda = rider_cda(height_cm / 100, weight_kg) + setup.cda_bias
        def equilibrium_error(speed):
            return calculate_power_for_speed(
                speed, 0.0, weight_kg, setup.weight_kg, cda, 0.004 - setup.crr_reduction,
            ) - payload['critical_power_w']
        upper_speed = 30.0
        while equilibrium_error(upper_speed) < 0:
            upper_speed *= 2
        initial_speed, _ = brentq(equilibrium_error, 0.0, upper_speed, full_output=True)
        matches = []
        for segment in list_segments():
            seconds = constant_power_time(
                load_segment_profile(segment['id']), power_w=payload['power_w'],
                rider_weight_kg=weight_kg, bike_weight_kg=setup.weight_kg,
                cda=cda, crr_reduction=setup.crr_reduction,
                initial_speed_mps=initial_speed,
            )
            completion = 100 * payload['duration_sec'] / seconds
            if not 90 <= completion <= 110:
                continue
            matches.append({
                'segment_id': segment['id'], 'world_name': segment['world_name'],
                'segment_name': segment['name'], 'expected_time_sec': seconds,
                'difference_sec': abs(seconds - payload['duration_sec']),
                'completion_percent': completion,
            })
        matches.sort(key=lambda row: (row['completion_percent'], row['world_name'], row['segment_name']))
        return jsonify({
            'matches': matches[:5], 'power_w': payload['power_w'],
            'duration_sec': payload['duration_sec'], 'weight_kg': weight_kg,
            'height_cm': height_cm, 'bike': str(setup),
            'critical_power_w': payload['critical_power_w'], 'initial_speed_mps': initial_speed,
        })
    except ZwiftAPIError:
        raise
    except (ValueError, KeyError) as error:
        logger.warning("Cannot simulate matching segments: %s", error)
        return jsonify({'error': str(error)}), 422
    except (OSError, requests.RequestException):
        logger.exception("Could not load matching segment data")
        return jsonify({'error': 'Could not load matching segment data. Please try again.'}), 502


@app.route('/segment-prs')
def segment_prs():
    from shared.world_config import WORLD_NAMES
    return render_template('segment_prs.html', world_names=WORLD_NAMES)


@app.route('/api/segment_prs/activity/<activity_id>')
def api_segment_prs_activity(activity_id):
    profile_id = _selected_zwift_id()
    if not activity_id.isascii() or not activity_id.isdigit():
        return jsonify({'error': 'Activity ID must be numeric'}), 400
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503
    if not activity_id.isascii() or not activity_id.isdigit():
        return jsonify({'error': 'Activity ID must be numeric'}), 400
    try:
        profile = _fetch_profile(profile_id, headers)
        telemetry, activity, error = fetch_rider_telemetry(activity_id, headers)
        if error:
            return jsonify({'error': error}), 502
        _check_activity_owner(activity, profile_id)
        if not telemetry:
            return jsonify({'error': 'No activity telemetry available'}), 422
        version = catalog_version()
        map_id = segment_map_id(activity or {})
        segments = world_segments(map_id, version)
        from shared.surface_map import VIDEO_ROUTES_MAP_ID
        unavailable = map_id == VIDEO_ROUTES_MAP_ID and not segments
        weight_kg, height_cm = _ttt_profile_measurements(profile)
        warning = None
        if unavailable:
            rows = []
            warning = 'No timed segments are currently available in the catalog for video routes.'
            logger.info("Segment data unavailable for video activity %s: no timed segments in catalog", activity_id)
        else:
            setup = _get_efficiency_setup()
            if setup is None:
                return jsonify({'error': 'Reference all-rounder bike configuration unavailable'}), 503
            prepared = dict(telemetry)
            sample_count = len(prepared.get('timeInSec') or [])
            for field in ('powerInWatts', 'heartRate', 'cadencePerMin', 'speedInCmPerSec', 'altitudeInCm'):
                if not prepared.get(field):
                    prepared[field] = [np.nan] * sample_count
            rows = find_traversals(
                convert_telemetry_to_dataframe(prepared), segments,
                weight_kg, height_cm, setup,
            )
            if weight_kg is None or height_cm is None:
                warning = 'Draft unavailable: current height or weight is missing.'
        event = (activity or {}).get('eventInfo') or {}
        return jsonify({
            'activity_id': activity_id, 'profile_id': str(profile['id']),
            'weight_kg': weight_kg, 'height_cm': height_cm, 'catalog_version': version,
            'is_race': bool(event.get('eventSubGroupId') or event.get('eventSubgroupId')),
            'traversals': rows,
            'segment_status': 'unavailable' if unavailable else 'analyzed',
            'warning': warning,
        })
    except ZwiftAPIError:
        raise
    except (ValueError, KeyError) as error:
        logger.warning("Cannot match segments for activity %s: %s", activity_id, error)
        return jsonify({'error': str(error)}), 422
    except (OSError, requests.RequestException):
        logger.exception("Could not load segment data for activity %s", activity_id)
        return jsonify({'error': 'Could not load segment data. Please try again.'}), 502


@app.route('/api/my_activities')
def api_my_activities():
    """Fetch public activities for the explicitly selected rider."""
    profile_id = _selected_zwift_id()
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    try:
        _fetch_profile(profile_id, headers)

        # Fetch activities — Zwift API: GET /api/profiles/{id}/activities
        start = int(request.args.get('start', 0))
        limit = int(request.args.get('limit', 30))
        resp = _request_with_retry(
            'GET',
            f'{BASE_URL}/profiles/{profile_id}/activities',
            headers=headers,
            params={'start': start, 'limit': limit},
            timeout=30,
        )
        _check_zwift_response(resp, 'Could not fetch public activities.')

        raw_activities = resp.json()
        if not isinstance(raw_activities, list):
            raise ZwiftAPIError('Invalid activities response from Zwift.', 502)

        activities = []
        for act in raw_activities:
            activity_id = act.get('id') or act.get('id_str')

            distance_m = act.get('distanceInMeters', 0)

            # movingTimeInMs is the most reliable duration field
            moving_ms = act.get('movingTimeInMs', 0)
            duration_sec = int(moving_ms / 1000) if moving_ms else 0

            sport = act.get('sport', '').upper()
            name = act.get('name', '')
            avg_watts = act.get('avgWatts')

            activities.append({
                'id': str(activity_id) if activity_id else None,
                'name': name,
                'sport': sport,
                'date': act.get('startDate'),
                'distance_km': round(distance_m / 1000, 2) if distance_m else 0,
                'duration_sec': duration_sec,
                'avg_watts': round(avg_watts, 1) if avg_watts else None,
                'calories': act.get('calories'),
                # These will be populated by the enrichment endpoint
                'route_name': None,
                'avg_hr': None,
                'normalized_power': None,
                'is_race': False,
                'race_name': None,
                'event_subgroup_id': None,
            })

        return jsonify({'activities': activities, 'start': start, 'limit': limit})
    except ZwiftAPIError:
        raise
    except Exception as e:
        logger.exception("Error fetching activities")
        return jsonify({'error': str(e)}), 500


@app.route('/api/activity_enrichment/<activity_id>')
def api_activity_enrichment(activity_id):
    """Fetch enriched data for a single activity — route, NP, HR, race info.

    Reuses the race-replay / bike-comparison data pipeline:
      get_activity_details  →  routeId  →  route name
      fetch_rider_telemetry →  DataFrame →  NP + avg HR
    """
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    try:
        result = {}

        # --- Step 1: Activity details (route, event/race info) ---
        activity_data, error = get_activity_details(activity_id, headers)
        if error:
            return jsonify({'error': error}), 404

        route_id = activity_data.get('routeId')
        route_name = None

        # Race detection
        event_info = activity_data.get('eventInfo') or {}
        event_subgroup_id = (
            event_info.get('eventSubGroupId')
            or event_info.get('eventSubgroupId')
        )
        event_id = event_info.get('id') or event_info.get('eventId')
        result['is_race'] = bool(event_subgroup_id)
        result['race_name'] = event_info.get('name') if result['is_race'] else None
        result['event_subgroup_id'] = event_subgroup_id
        result['event_id'] = event_id

        # If no routeId on the activity, try the event subgroup (races)
        if not route_id and event_id:
            try:
                event_resp = _request_with_retry(
                    'GET',
                    f'{BASE_URL}/events/{event_id}',
                    headers=headers,
                    timeout=15,
                )
                if event_resp.status_code == 200:
                    event_data = event_resp.json()
                    for esg in event_data.get('eventSubgroups', []):
                        if esg.get('id') == event_subgroup_id:
                            route_id = esg.get('routeId')
                            break
            except Exception:
                pass  # Non-critical

        if route_id:
            ri = get_route_info(route_id)
            if ri:
                route_name = ri.get('name')
        result['route_name'] = route_name

        # --- Step 2: Telemetry (NP + avg HR) ---
        telem_data, _, telem_error = fetch_rider_telemetry(int(activity_id), headers)
        result['telemetry_available'] = bool(telem_data) and not telem_error
        if telem_error:
            logger.warning("Activity %s telemetry unavailable: %s", activity_id, telem_error)
        if telem_data:
            df = convert_telemetry_to_dataframe(telem_data)
            if len(df) > 0:
                result['normalized_power'] = calculate_normalized_power(df['power_watts'])
                hr_vals = df['hr_bpm']
                hr_nonzero = hr_vals[hr_vals > 0]
                result['avg_hr'] = round(float(hr_nonzero.mean()), 0) if len(hr_nonzero) > 0 else None
            else:
                result['normalized_power'] = None
                result['avg_hr'] = None
        else:
            result['normalized_power'] = None
            result['avg_hr'] = None

        return jsonify(result)
    except ZwiftAPIError:
        raise
    except Exception as e:
        logger.exception("Error enriching activity")
        return jsonify({'error': str(e)}), 500


def _parse_zwift_datetime(value):
    """Parse Zwift date strings into UTC datetimes."""
    if not value:
        return None

    # Epoch timestamps are occasionally returned by some endpoints.
    if isinstance(value, (int, float)):
        try:
            ts = float(value)
            if ts > 1e12:
                ts = ts / 1000.0
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except Exception:
            return None

    text = str(value).strip()
    if not text:
        return None

    # Strip trailing zone labels like "[UTC]".
    text = re.sub(r'\[[^\]]+\]$', '', text).strip()

    try:
        dt = parse_iso_datetime(text)
    except ValueError:
        dt = None

    if dt is None:
        fmts = [
            '%Y-%m-%dT%H:%M:%S.%f%z',
            '%Y-%m-%dT%H:%M:%S%z',
            '%Y-%m-%d %H:%M:%S%z',
            '%Y-%m-%dT%H:%M:%S.%f',
            '%Y-%m-%dT%H:%M:%S',
            '%Y-%m-%d %H:%M:%S',
        ]
        for fmt in fmts:
            try:
                dt = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue

    if dt is None:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_power_dashboard_range(range_start_raw, range_end_raw, lookback_days):
    """Validate an optional custom time range for the dashboard."""
    if not range_start_raw and not range_end_raw:
        return None, None, None

    if not range_start_raw or not range_end_raw:
        return None, None, 'Both range start and range end are required.'

    range_start = _parse_zwift_datetime(range_start_raw)
    range_end = _parse_zwift_datetime(range_end_raw)
    if range_start is None or range_end is None:
        return None, None, 'Invalid range start or range end.'

    now_utc = datetime.now(timezone.utc)
    cutoff_dt = now_utc - timedelta(days=lookback_days)
    if range_start < cutoff_dt or range_end < cutoff_dt:
        return None, None, f'Range must be within the past {lookback_days} days.'
    if range_start > now_utc or range_end > now_utc:
        return None, None, f'Range must be within the past {lookback_days} days.'
    if range_start >= range_end:
        return None, None, 'Range start must be before range end.'

    return range_start, range_end, None


def _fetch_recent_activities_for_profile(headers, profile_id, days=90, page_size=50):
    """Fetch all activities in the requested recent window."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    start = 0
    recent = []

    while True:
        resp = _request_with_retry(
            'GET',
            f'{BASE_URL}/profiles/{profile_id}/activities',
            headers=headers,
            params={'start': start, 'limit': page_size},
            timeout=30,
        )
        _check_zwift_response(resp, 'Could not fetch public activities.')

        page = resp.json()
        if not isinstance(page, list):
            raise ZwiftAPIError('Invalid activities response from Zwift.', 502)
        if len(page) == 0:
            break

        reached_older_activities = False
        for act in page:
            activity_id = act.get('id') or act.get('id_str')
            start_date_raw = act.get('startDate') or act.get('startDateTime') or act.get('date')
            start_dt = _parse_zwift_datetime(start_date_raw)
            duration_ms = act.get('movingTimeInMs') or act.get('durationInMilliseconds') or act.get('elapsedTimeInMilliseconds') or 0
            duration_sec = int(duration_ms / 1000) if duration_ms else 0

            # Require a parseable timestamp so we can enforce the date window.
            if not activity_id or not start_dt:
                continue

            if start_dt < cutoff:
                reached_older_activities = True
                continue

            recent.append({
                'id': str(activity_id),
                'name': act.get('name') or 'Zwift Activity',
                'start_date': start_date_raw,
                'start_dt': start_dt,
                'duration_sec': duration_sec,
                'distance_km': round(act.get('distanceInMeters', 0) / 1000, 2) if act.get('distanceInMeters') else 0,
                'end_dt': start_dt + timedelta(seconds=duration_sec) if duration_sec else start_dt,
            })

        if reached_older_activities or len(page) < page_size:
            break
        start += page_size

    return recent


def _profile_weight_kg(profile):
    if not isinstance(profile, dict):
        return None
    weight_grams = profile.get('weightInGrams') or profile.get('weight')
    try:
        weight_kg = float(weight_grams) / 1000 if weight_grams else None
    except (TypeError, ValueError):
        return None
    if weight_kg is None or not np.isfinite(weight_kg) or weight_kg <= 0:
        return None
    return round(weight_kg, 1)


@app.route('/api/power_dashboard/activities')
@app.route('/api/segment_prs/activities')
def api_power_dashboard_activities():
    """List recent activities (last 90 days) for the progressive power dashboard.

    Lightweight: only the activity metadata is returned. Telemetry (and the peak
    power curve) is loaded per-activity via /api/power_dashboard/activity/<id>.
    """
    profile_id = _selected_zwift_id()
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    try:
        profile = _fetch_profile(profile_id, headers)

        lookback_days = 90
        recent = _fetch_recent_activities_for_profile(
            headers,
            profile_id,
            days=lookback_days,
            page_size=50,
        )
        recent = sorted(recent, key=lambda a: a['start_dt'], reverse=True)

        intervals = _build_power_intervals_seconds()
        segment_context = {}
        if request.path == '/api/segment_prs/activities':
            weight_kg, height_cm = _ttt_profile_measurements(profile)
            segment_context = {
                'profile_id': str(profile_id), 'weight_kg': weight_kg,
                'height_cm': height_cm, 'catalog_version': catalog_version(),
            }
        return jsonify({
            **segment_context,
            'durations_sec': intervals,
            'durations_label': [_format_interval_label(s) for s in intervals],
            'lookback_days': lookback_days,
            'activities': [
                {
                    'activity_id': a['id'],
                    'name': a['name'],
                    'start_date': a['start_dt'].isoformat(),
                    'end_date': a['end_dt'].isoformat() if a.get('end_dt') else a['start_dt'].isoformat(),
                    'duration_sec': a['duration_sec'],
                    'distance_km': a.get('distance_km', 0),
                }
                for a in recent
            ],
        })
    except ZwiftAPIError:
        raise
    except Exception as e:
        logger.exception("Error listing power dashboard activities")
        return jsonify({'error': str(e)}), 500


@app.route('/api/power_dashboard/activity/<activity_id>')
def api_power_dashboard_activity(activity_id):
    """Return the peak-power curve for a single activity.

    Missing power is distinct from upstream authentication or data failures.
    """
    profile_id = _selected_zwift_id()
    if not activity_id.isascii() or not activity_id.isdigit():
        return jsonify({'error': 'Activity ID must be numeric'}), 400
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    intervals = _build_power_intervals_seconds()
    empty_curve = [None for _ in intervals]

    try:
        telem_data, activity_data, error = fetch_rider_telemetry(activity_id, headers)
        _check_telemetry_error(error)
        _check_activity_owner(activity_data, profile_id)
        if not telem_data:
            return jsonify({
                'activity_id': str(activity_id),
                'has_power': False,
                'peak_watts': empty_curve,
            })

        power_values = telem_data.get('powerInWatts') or []
        if not power_values:
            return jsonify({
                'activity_id': str(activity_id),
                'has_power': False,
                'peak_watts': empty_curve,
            })

        peaks = _compute_peak_power_curve(power_values, intervals)
        event_info = (activity_data or {}).get('eventInfo') or {}
        event_subgroup_id = event_info.get('eventSubGroupId') or event_info.get('eventSubgroupId')
        event_id = event_info.get('id') or event_info.get('eventId')
        weight_kg = _profile_weight_kg((activity_data or {}).get('profile'))
        if weight_kg is None and event_subgroup_id:
            try:
                participants, _ = get_race_entries(event_subgroup_id, headers)
                if participants:
                    race_entry = next(
                        (p for p in participants if p.get('activity_id') == str(activity_id)),
                        None,
                    )
                    if race_entry and race_entry.get('weight_is_event_recorded'):
                        weight_kg = race_entry['weight_kg']
            except Exception as exc:
                logger.debug('Could not resolve event weight for activity %s: %s', activity_id, exc)

        power_arr = np.asarray(power_values, dtype=np.float64)
        power_arr = np.nan_to_num(power_arr, nan=0.0, posinf=0.0, neginf=0.0)
        avg_power = round(float(np.mean(power_arr)), 1) if power_arr.size else None

        hr_values = telem_data.get('heartRate') or []
        hr_arr = np.asarray(hr_values, dtype=np.float64)
        hr_arr = hr_arr[hr_arr > 0] if hr_arr.size else hr_arr
        avg_hr = round(float(np.mean(hr_arr)), 0) if hr_arr.size else None

        return jsonify({
            'activity_id': str(activity_id),
            'has_power': True,
            'is_race': bool(event_subgroup_id),
            'event_id': event_id,
            'weight_kg': weight_kg,
            'avg_power': avg_power,
            'avg_hr': avg_hr,
            'peak_watts': [round(peaks.get(sec), 1) if peaks.get(sec) is not None else None for sec in intervals],
        })
    except ZwiftAPIError:
        raise
    except Exception as e:
        logger.exception("Error building single-activity power curve")
        return jsonify({'error': str(e)}), 500


@app.route('/api/power_dashboard')
def api_power_dashboard():
    """Return peak-power dashboard data for the last 90 days and latest activity."""
    profile_id = _selected_zwift_id()
    progress_id = request.args.get('progress_id')
    _set_power_dashboard_progress(progress_id, status='authenticating', message='Checking authentication...')

    headers = get_headers()
    if not headers:
        _set_power_dashboard_progress(progress_id, status='error', message='Zwift service unavailable.')
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    _set_power_dashboard_progress(progress_id, status='starting', message='Starting dashboard build...')

    try:
        _set_power_dashboard_progress(progress_id, status='fetching_profile', message='Fetching rider profile...')
        _fetch_profile(profile_id, headers)

        intervals = _build_power_intervals_seconds()
        weekly_intervals = [1200, 600, 300, 60, 30, 15, 5]

        lookback_days = 90

        _set_power_dashboard_progress(progress_id, status='fetching_activities', message='Fetching recent activities...')
        recent_activities = _fetch_recent_activities_for_profile(
            headers,
            profile_id,
            days=lookback_days,
            page_size=50,
        )
        if not recent_activities:
            _set_power_dashboard_progress(
                progress_id,
                status='completed',
                message='No recent activities found.',
                discovered_activity_count=0,
                selected_activity_count=0,
                completed_activity_count=0,
                successful_activity_count=0,
            )
            return jsonify({
                'durations_sec': intervals,
                'durations_label': [_format_interval_label(s) for s in intervals],
                'all_90_day_curve_watts': [None for _ in intervals],
                'latest_curve_watts': [None for _ in intervals],
                'range_curve_watts': [None for _ in intervals],
                'best_activity_by_duration': {},
                'latest_activity': None,
                'activities': [],
                'weekly': {
                    'labels': [],
                    'series': {str(d): [] for d in weekly_intervals},
                },
                'activity_count': 0,
                'processed_activity_count': 0,
                'total_activity_count': 0,
                'range_activity_count': 0,
            })

        recent_activities = sorted(recent_activities, key=lambda a: a['start_dt'], reverse=True)
        selected_activities = recent_activities

        _set_power_dashboard_progress(
            progress_id,
            status='telemetry_processing',
            message='Processing telemetry files...',
            discovered_activity_count=len(recent_activities),
            selected_activity_count=len(selected_activities),
            completed_activity_count=0,
            successful_activity_count=0,
        )

        def process_activity(activity):
            telem_data, activity_data, error = fetch_rider_telemetry(activity['id'], headers)
            _check_telemetry_error(error)
            _check_activity_owner(activity_data, profile_id)
            if not telem_data:
                return None

            power_values = telem_data.get('powerInWatts') or []
            if not power_values:
                return None

            peaks = _compute_peak_power_curve(power_values, intervals)
            event_info = (activity_data or {}).get('eventInfo') or {}
            event_subgroup_id = event_info.get('eventSubGroupId') or event_info.get('eventSubgroupId')
            event_id = event_info.get('id') or event_info.get('eventId')

            return {
                **activity,
                'peaks': peaks,
                'is_race': bool(event_subgroup_id),
                'event_id': event_id,
                'peak_watts': [round(peaks.get(sec), 1) if peaks.get(sec) is not None else None for sec in intervals],
                'end_date': activity['end_dt'].isoformat() if activity.get('end_dt') else activity['start_dt'].isoformat(),
            }

        latest_activity_meta = selected_activities[0]

        processed = []
        processed_by_id = {}
        completed_count = 0
        successful_count = 0
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(process_activity, act) for act in selected_activities]
            for fut in as_completed(futures):
                completed_count += 1
                result = fut.result()
                if result is not None:
                    processed.append(result)
                    processed_by_id[result['id']] = result
                    successful_count += 1

                _set_power_dashboard_progress(
                    progress_id,
                    status='telemetry_processing',
                    discovered_activity_count=len(recent_activities),
                    selected_activity_count=len(selected_activities),
                    completed_activity_count=completed_count,
                    successful_activity_count=successful_count,
                    message='Processing telemetry files...',
                )

        if not processed:
            _set_power_dashboard_progress(
                progress_id,
                status='completed',
                message='No telemetry data available for selected activities.',
                discovered_activity_count=len(recent_activities),
                selected_activity_count=len(selected_activities),
                completed_activity_count=completed_count,
                successful_activity_count=successful_count,
            )
            return jsonify({
                'durations_sec': intervals,
                'durations_label': [_format_interval_label(s) for s in intervals],
                'all_90_day_curve_watts': [None for _ in intervals],
                'latest_curve_watts': [None for _ in intervals],
                'range_curve_watts': [None for _ in intervals],
                'best_activity_by_duration': {},
                'latest_activity': {
                    'activity_id': latest_activity_meta['id'],
                    'name': latest_activity_meta['name'],
                    'start_date': latest_activity_meta['start_date'],
                },
                'activities': [],
                'weekly': {
                    'labels': [],
                    'series': {str(d): [] for d in weekly_intervals},
                },
                'activity_count': 0,
                'processed_activity_count': len(selected_activities),
                'total_activity_count': len(recent_activities),
                'range_activity_count': 0,
                'warning': f'No telemetry data was available for activities in the last {lookback_days} days.',
            })

        latest_activity = processed_by_id.get(latest_activity_meta['id'])

        best_activity_by_duration = {}
        all_curve_watts = []
        latest_curve_watts = []
        range_curve_watts = []

        for sec in intervals:
            best_val = None
            best_activity = None
            for activity in processed:
                val = activity['peaks'].get(sec)
                if val is None:
                    continue
                if best_val is None or val > best_val:
                    best_val = val
                    best_activity = activity

            all_curve_watts.append(round(best_val, 1) if best_val is not None else None)
            range_curve_watts.append(None)

            latest_val = latest_activity['peaks'].get(sec) if latest_activity is not None else None
            latest_curve_watts.append(round(latest_val, 1) if latest_val is not None else None)

            if best_activity is not None and best_val is not None:
                best_activity_by_duration[str(sec)] = {
                    'activity_id': best_activity['id'],
                    'name': best_activity['name'],
                    'start_date': best_activity['start_date'],
                    'power_watts': round(best_val, 1),
                    'is_race': bool(best_activity.get('is_race')),
                    'event_id': best_activity.get('event_id'),
                }

        now_utc = datetime.now(timezone.utc)
        cutoff_dt = now_utc - timedelta(days=lookback_days)
        first_week = cutoff_dt.date() - timedelta(days=cutoff_dt.weekday())
        last_week = now_utc.date() - timedelta(days=now_utc.weekday())

        week_starts = []
        week_cursor = first_week
        while week_cursor <= last_week:
            week_starts.append(week_cursor)
            week_cursor += timedelta(days=7)

        week_index = {day: idx for idx, day in enumerate(week_starts)}
        weekly_series = {str(d): [None] * len(week_starts) for d in weekly_intervals}

        for activity in processed:
            day = activity['start_dt'].date()
            week_start = day - timedelta(days=day.weekday())
            idx = week_index.get(week_start)
            if idx is None:
                continue

            for d in weekly_intervals:
                val = activity['peaks'].get(d)
                if val is None:
                    continue

                current = weekly_series[str(d)][idx]
                if current is None or val > current:
                    weekly_series[str(d)][idx] = round(val, 1)

        _set_power_dashboard_progress(
            progress_id,
            status='completed',
            message='Dashboard data built.',
            discovered_activity_count=len(recent_activities),
            selected_activity_count=len(selected_activities),
            completed_activity_count=completed_count,
            successful_activity_count=successful_count,
        )

        return jsonify({
            'durations_sec': intervals,
            'durations_label': [_format_interval_label(s) for s in intervals],
            'all_90_day_curve_watts': all_curve_watts,
            'latest_curve_watts': latest_curve_watts,
            'range_curve_watts': None,
            'best_activity_by_duration': best_activity_by_duration,
            'latest_activity': {
                'activity_id': latest_activity_meta['id'],
                'name': latest_activity_meta['name'],
                'start_date': latest_activity_meta['start_date'],
                'is_race': bool(latest_activity.get('is_race')) if latest_activity is not None else False,
                'event_id': latest_activity.get('event_id') if latest_activity is not None else None,
            },
            'activities': [
                {
                    'activity_id': activity['id'],
                    'name': activity['name'],
                    'start_date': activity['start_dt'].isoformat(),
                    'end_date': activity['end_dt'].isoformat() if activity.get('end_dt') else activity['start_dt'].isoformat(),
                    'is_race': bool(activity.get('is_race')),
                    'event_id': activity.get('event_id'),
                    'peak_watts': activity['peak_watts'],
                }
                for activity in processed
            ],
            'weekly': {
                'labels': [d.strftime('%d %b') for d in week_starts],
                'series': weekly_series,
            },
            'activity_count': len(processed),
            'processed_activity_count': len(selected_activities),
            'total_activity_count': len(recent_activities),
            'range_activity_count': 0,
        })
    except ZwiftAPIError:
        raise
    except Exception as e:
        logger.exception("Error building power dashboard")
        _set_power_dashboard_progress(progress_id, status='error', message=str(e))
        return jsonify({'error': str(e)}), 500


def detect_cooldown_start(df: pd.DataFrame, power_col: str = 'power_watts') -> int:
    """
    Detect where the cooldown/post-race period starts.
    
    Scans backwards from the end looking for where sustained race-level power
    transitions to sustained low power. Uses a 10-second consecutive-above-threshold
    check to ignore brief pedal strokes during cooldown.
    
    Returns:
        Index where cooldown starts (rows after this are cooldown)
    """
    if power_col not in df.columns or len(df) < 60:
        return len(df)
    
    power = df[power_col].values
    
    # Race average power (excluding near-zero)
    race_power = power[power > 10]
    if len(race_power) < 10:
        return len(df)
    avg_power = np.mean(race_power)
    
    low_power_threshold = avg_power * 0.4
    
    # Use a 5-second rolling average to smooth single-second noise
    short_window = min(5, len(power) // 4)
    smoothed = pd.Series(power).rolling(window=max(short_window, 1), min_periods=1).mean().values
    above = smoothed >= low_power_threshold
    
    # Scan backwards: find the last point where power was above threshold
    # for at least 10 consecutive seconds (to ignore brief cooldown pedaling)
    sustain_required = 10
    for i in range(len(df) - sustain_required, max(len(df) // 2, 0), -1):
        # Check if indices i..i+sustain_required are all above threshold
        if all(above[i:i + sustain_required]):
            # This is the end of real racing — cooldown starts after this block
            # Find the exact first low point after the sustained block
            for j in range(i + sustain_required, min(i + sustain_required + 30, len(df))):
                if not above[j]:
                    return j
            return min(i + sustain_required, len(df))
    
    return len(df)  # No cooldown detected


@app.route('/api/frames')
def get_frames():
    """Get all frames for dropdown."""
    db = get_db()
    frames = []
    frame_values = [f for f in db.frames.values() if isinstance(f, dict)]
    for frame in sorted(frame_values, key=lambda f: f'{f.get("framemake", "")} {f.get("framemodel", "")}'):
        frame_id = frame.get('frameid') or frame.get('frameId')
        if not frame_id:
            continue
        frame_make = _safe_text(frame.get('framemake'))
        frame_model = _safe_text(frame.get('framemodel'))
        frame_name = f"{frame_make} {frame_model}".strip() or str(frame_id)
        cda_stages = frame.get('framecda_bias_stages') or []
        wt_stages = frame.get('frameweight_g_stages') or []
        crr_stages = frame.get('framecrr_reduction_stages') or []
        upgrade_stages = [
            {'cdaBias': cda_stages[i] if i < len(cda_stages) else frame.get('framecda_bias'),
             'weightG': wt_stages[i] if i < len(wt_stages) else frame.get('frameweight_g'),
             'crrReduction': crr_stages[i] if i < len(crr_stages) else 0.0}
            for i in range(6)
        ]
        frames.append({
            'id': frame_id,
            'name': frame_name,
            'aero': frame.get('framecda_bias'),
            'weight': frame.get('frameweight_g'),
            'weightG': frame.get('frameweight_g'),
            'cdaBias': frame.get('framecda_bias'),
            'upgradeStages': upgrade_stages,
            'hasBuiltInWheels': frame.get('framewheeltype') == 'fixed',
            'isTT': frame.get('frametype') == 'TT',
            'frameType': frame.get('frametype', 'Standard'),
            'level': _safe_int(frame.get('framelevel'), 0),
            'price': frame.get('frameprice')
        })
    return jsonify(frames)


@app.route('/api/wheels')
def get_wheels():
    """Get all wheels for dropdown."""
    db = get_db()
    wheels = [{'id': '', 'name': '(Built-in wheels)', 'aero': None, 'weight': None,
               'weightG': 0, 'cdaBias': 0, 'fitsFrame': ''}]
    wheel_values = [w for w in db.wheels.values() if isinstance(w, dict)]
    for wheel in sorted(wheel_values, key=lambda w: f'{w.get("wheelmake", "")} {w.get("wheelmodel", "")}'):
        wheel_id = wheel.get('wheelid') or wheel.get('wheelId')
        if wheel_id is None:
            continue
        wheel_make = _safe_text(wheel.get('wheelmake'))
        wheel_model = _safe_text(wheel.get('wheelmodel'))
        wheel_name = f"{wheel_make} {wheel_model}".strip() or str(wheel_id)
        wheels.append({
            'id': wheel_id,
            'name': wheel_name,
            'aero': wheel.get('wheelcda_bias'),
            'weight': wheel.get('wheelweight_g'),
            'weightG': wheel.get('wheelweight_g'),
            'cdaBias': wheel.get('wheelcda_bias'),
            'cdaBiasTt': wheel.get('wheelcda_bias_tt'),
            'fitsFrame': wheel.get('wheelfitsframe', 'Standard,TT'),
            'exclusiveFrameId': wheel.get('wheelownerframeid'),
            'level': _safe_int(wheel.get('wheellevel'), 0),
            'price': wheel.get('wheelprice')
        })
    return jsonify(wheels)


# ---------------------------------------------------------------------------
# Top Performers scatter (CdA reduction vs weight reduction)
# ---------------------------------------------------------------------------
# Frames/wheels that come with permanently attached ("built-in") wheels — the
# Halo bikes. Each maps its game-frame folder to the (brand, model) of its
# integrated wheelset, so they render as a single point instead of one-per-wheel.
_HALO_BUILTIN_WHEELS = {
    'Zwift_Concept': ('Zwift', 'Zwift_Concept'),            # Tron
    'Zwift_Concept_Gold': ('Zwift', 'Zwift_Concept_Gold'),  # Tron (gold)
    'CannondalePong': ('Cannondale', 'CannondalePong'),     # R4000 Roller Blade
    'SpecializedProject74': ('Roval', 'RovalProject74'),    # Project 74
    'PinarelloEspada': ('Pinarello', 'PinarelloEspada'),    # Espada
}

_REFERENCE_FRAME_FOLDER = 'Zwift_Carbon'
_REFERENCE_WHEEL_NAME = 'LOC_WHEELNAME_ZWIFT_32MM_CARBON'  # "Zwift 32mm Carbon"

# Manually curated road frames, based on Eric's (ZwiftInsider) Top Performers chart.
# game-frame ID -> display label (insertion order = chart order).
_ERIC_FRAMES = {
    'CannondalePong': 'Cannondale R4000 Roller Blade',
    'CannondaleSuperSixEVOLAB712024': 'Cannondale SuperSix Evo LAB71',
    'CannondaleSuperSixEvo2026': 'Cannondale SuperSix EVO LAB71 Team',
    'CanyonAeroad2024': 'Canyon Aeroad 2024',
    'CanyonAeroadAlpecinPremierTech2026': 'Canyon Aeroad CFR Alpecin Premier-Tech',
    'CerveloS52021': 'Cervelo S5 2020',
    'CerveloS52026': 'Cervelo S5',
    'FactorONE2026': 'Factor ONE',
    'FeltAR2018': 'Felt AR',
    'GiantTCRAdvancedSL2023': 'Giant TCR Advanced SL 2025',
    'PinarelloDogmaF2024': 'Pinarello Dogma F 2024',
    'ScottAddict2021': 'Scott Addict RC',
    'SpecializedAethos2021': 'Specialized Aethos S-Works',
    'SpecializedProject74': 'Specialized Project 74',
    'SWorksTarmacSL82024': 'Specialized S-Works Tarmac SL8',
    'SpecializedTarmacSL92026': 'Specialized Tarmac SL9',
    'SpecializedVenge2019': 'Specialized Venge S-Works 2019',
    'VanRyselRCRPro2023': 'Van Rysel RCR Pro',
    'WilierFilanteSLRID22026': 'Wilier Filante SLR ID2',
    'Zwift_Concept': 'Zwift Concept 1 (Tron)',
}
# Frames checked by default, based on Eric's chart.
_ERIC_FRAME_DEFAULTS = {
    'CannondalePong', 'CannondaleSuperSixEvo2026', 'CanyonAeroad2024',
    'CanyonAeroadAlpecinPremierTech2026', 'CerveloS52026', 'FactorONE2026', 'SpecializedAethos2021',
    'SpecializedProject74', 'SpecializedTarmacSL92026', 'Zwift_Concept',
}
# The exact wheels Eric includes: (brand, model) -> display label (chart order).
_ERIC_WHEELS = {
    ('BlackInc', 'BlackIncThreeZero2026'): 'Black Inc Three Zero',
    ('Cadex', 'Cadex4SpokeDisc65'): 'CADEX 4-Spoke/Disc 65',
    ('Cadex', 'CadexMax50'): 'CADEX Max 50',
    ('DTSwiss', 'ARC1100DICUT65'): 'DT Swiss ARC 1100 DICUT 65',
    ('DTSwiss', 'ARC1100DICUT85DISC'): 'DT Swiss ARC 1100 DICUT 85/Disc',
    ('Enve', 'ENVESES4.5Pro'): 'ENVE SES 4.5 PRO',
    ('Enve', 'EnveSES7.8'): 'ENVE SES 7.8',
    ('Enve', 'EnveSES_8.9'): 'ENVE SES 8.9',
    ('Lightweight', 'Meilenstein_Lightweight'): 'Lightweight Meilenstein',
    ('Miche', 'DevaRD62'): 'Miche Deva RD 62',
    ('PrincetonCarbonWorks', 'Alta3532'): 'Princeton CarbonWorks Alta 3532',
    ('PrincetonCarbonWorks', 'MachTSV2Blur'): 'Princeton CarbonWorks Mach TSV2/Blur Disc',
    ('PrincetonCarbonWorks', 'Wake6560'): 'Princeton CarbonWorks Wake 6560',
    ('Reserve', 'Reserve34'): 'Reserve 34/37',
    ('Reserve', 'ReserveInfinityDisc2026'): 'Reserve Infinity Disc',
    ('Roval', 'RovalAlpinistCLX'): 'Roval Alpinist CLX',
    ('Shimano', 'ShimanoDuraAceC992026'): 'Shimano Dura-Ace C99 Disc',
    ('SwissSide', 'SwissSideHADRONUltimate650'): 'Swiss Side HADRON Ultimate 650',
    ('Zipp', 'Zipp353'): 'Zipp 353 NSW',
    ('Zipp', 'Zipp454cc'): 'Zipp 454',
    ('Zipp', '858 Super9'): 'Zipp 858/Super9',
}
# Wheels checked by default, based on Eric's chart.
_ERIC_WHEEL_DEFAULTS = {
    ('BlackInc', 'BlackIncThreeZero2026'), ('Cadex', 'Cadex4SpokeDisc65'),
    ('DTSwiss', 'ARC1100DICUT85DISC'),
    ('PrincetonCarbonWorks', 'MachTSV2Blur'),
    ('PrincetonCarbonWorks', 'Wake6560'), ('SwissSide', 'SwissSideHADRONUltimate650'),
    ('Reserve', 'ReserveInfinityDisc2026'), ('Shimano', 'ShimanoDuraAceC992026'),
}

# --- TT variant (ZwiftInsider "TT Top Performers" chart) ---------------------
# Time-trial game-frame folder -> display label (his chart order).
_ERIC_TT_FRAMES = {
    'BmcTimemachine01': 'BMC Timemachine01',
    'CadexTri2022': 'CADEX Tri',
    'CanyonSpeedmaxCRSLXDisc2021': 'Canyon Speedmax CF SLX Disc',
    'CanyonSpeedmaxCFR2026': 'Canyon Speedmax CFR',
    'CerveloP52026': 'Cervelo P5 2026',
    'CerveloP5x': 'Cervelo PX-Series',
    'CubeAerium2019': 'Cube Aerium',
    'FactorHanzo2026': 'Factor Hanzo',
    'FeltIA2019': 'Felt IA 2.0',
    'PinarelloBolideTT2018': 'Pinarello Bolide TT',
    'PinarelloEspada': 'Pinarello Espada',
    'QuintanaVPR2022': 'Quintana Roo V-PR',
    'ScottPlasma2022': 'Scott Plasma RC Ultimate',
    'SpecializedShiv2019': 'Specialized Shiv Disc',
    'SpecializedShiv': 'Specialized Shiv S-Works',
    'TrekSpeedConcept2021': 'Trek Speed Concept SLR 9',
    'VanRyselRCRX2026': 'Van Rysel RCR-X',
    'VentumOne': 'Ventum One',
}
# TT frames checked by default.
_ERIC_TT_FRAME_DEFAULTS = {
    'CadexTri2022', 'CanyonSpeedmaxCRSLXDisc2021', 'CanyonSpeedmaxCFR2026',
    'CerveloP52026', 'FactorHanzo2026', 'FeltIA2019', 'ScottPlasma2022',
}
# TT wheels checked by default (same wheel set as the road chart).
_ERIC_TT_WHEEL_DEFAULTS = {
    ('BlackInc', 'BlackIncThreeZero2026'), ('Cadex', 'Cadex4SpokeDisc65'),
    ('DTSwiss', 'ARC1100DICUT85DISC'), ('PrincetonCarbonWorks', 'Alta3532'),
    ('PrincetonCarbonWorks', 'MachTSV2Blur'),
    ('PrincetonCarbonWorks', 'Wake6560'), ('SwissSide', 'SwissSideHADRONUltimate650'),
    ('Reserve', 'ReserveInfinityDisc2026'), ('Shimano', 'ShimanoDuraAceC992026'),
}

_top_performers_cache = {}


def _humanize_model(brand, model):
    """Turn a terse asset id like 'Zipp_404_Firecrest' into 'Zipp 404 Firecrest'."""
    s = str(model or '')
    b = str(brand or '')
    if b and s.lower().startswith(b.lower()):
        s = s[len(b):]
    s = s.replace('_', ' ')
    s = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', s)   # camelCase -> spaced
    s = re.sub(r'(?<=[A-Za-z])(?=\d)', ' ', s)    # letter|digit boundary
    s = re.sub(r'\s+', ' ', s).strip()
    return f"{b} {s}".strip()


def _frame_levels(frame):
    """(cda_bias, weight_g) at level 0 (un-upgraded) and level 5 (fully upgraded)."""
    c0 = frame.get('frameset_cda_bias_effective') or 0.0
    w0 = frame.get('frameset_weight_g_effective') or 0.0
    from bike_comparison.upgrades import upgrade_effects
    aero, weight, _ = upgrade_effects(get_db().upgrade_definitions, frame.get('level_up'), 5)
    c5, w5 = c0 - aero, w0 - weight
    return c0, w0, c5, w5


def _build_top_performers_data(variant='road'):
    """Assemble the curated frame/wheel set based on ZwiftInsider's Top
    Performers charts, computed from the WAD-extracted game data (per-level CdA
    bias + weight). ``variant`` selects the road ('road') or time-trial ('tt')
    frame/default set. The reference bike is always the Level 0 Zwift Carbon +
    Zwift 32mm Carbon, regardless of the chart's upgrade-level toggle."""
    if variant in _top_performers_cache:
        return _top_performers_cache[variant]
    if variant == 'tt':
        frames_map, frame_defaults = _ERIC_TT_FRAMES, _ERIC_TT_FRAME_DEFAULTS
        wheel_defaults = _ERIC_TT_WHEEL_DEFAULTS
    else:
        frames_map, frame_defaults = _ERIC_FRAMES, _ERIC_FRAME_DEFAULTS
        wheel_defaults = _ERIC_WHEEL_DEFAULTS

    base = Path(__file__).parent / 'zwiftdata'
    frames_raw = json.loads((base / 'game_frames.json').read_text(encoding='utf-8-sig'))
    wheels_raw = json.loads((base / 'game_wheels.json').read_text(encoding='utf-8-sig'))

    frames_by_folder = {f.get('folder'): f for f in frames_raw}
    wheels_by_key = {(w.get('brand'), w.get('model')): w for w in wheels_raw}

    def built_in_wheel(folder, ftype):
        halo_key = _HALO_BUILTIN_WHEELS.get(folder)
        if not halo_key:
            return None
        bw = wheels_by_key.get(halo_key)
        if not bw:
            return None
        is_tt = ftype == 'TT'
        bias = bw.get('pair_cda_bias_tt') if (is_tt and bw.get('pair_cda_bias_tt') is not None) \
            else bw.get('pair_cda_bias_effective')
        return {
            'name': _humanize_model(bw.get('brand'), bw.get('model')),
            'cda': bias or 0.0,
            'weight': bw.get('pair_weight_g_effective') or 0.0,
        }

    frames_out = []
    for folder, label in frames_map.items():
        f = frames_by_folder.get(folder)
        if not f:
            continue
        ftype = (f.get('type') or 'STANDARD').upper()
        c0, w0, c5, w5 = _frame_levels(f)
        halo_key = _HALO_BUILTIN_WHEELS.get(folder)
        frames_out.append({
            'id': folder,
            'name': label,
            'make': f.get('make'),
            'type': ftype,
            'halo': bool(halo_key),
            'builtInWheel': built_in_wheel(folder, ftype),
            'cda': [round(c0, 6), round(c5, 6)],
            'weight': [round(w0, 1), round(w5, 1)],
            'default': folder in frame_defaults,
        })

    wheels_out = []
    for (brand, model), label in _ERIC_WHEELS.items():
        w = wheels_by_key.get((brand, model))
        if not w:
            continue
        wheels_out.append({
            'id': f"{brand}|{model}",
            'name': label,
            'cda': round(w.get('pair_cda_bias_effective') or 0.0, 6),
            'cdaTT': round((w.get('pair_cda_bias_tt') if w.get('pair_cda_bias_tt') is not None
                            else w.get('pair_cda_bias_effective')) or 0.0, 6),
            'weight': round(w.get('pair_weight_g_effective') or 0.0, 1),
            'default': (brand, model) in wheel_defaults,
        })

    # Reference bike = Zwift Carbon frame + Zwift 32mm Carbon wheel, always Level 0.
    rf = frames_by_folder.get(_REFERENCE_FRAME_FOLDER)
    rc0, rw0, _rc5, _rw5 = _frame_levels(rf) if rf else (0.0, 0.0, 0.0, 0.0)
    reference_frame = {
        'name': 'Zwift Carbon',
        'type': (rf.get('type') if rf else 'STANDARD') or 'STANDARD',
        'cda': round(rc0, 6),
        'weight': round(rw0, 1),
    }
    rw = next((w for w in wheels_raw if w.get('name') == _REFERENCE_WHEEL_NAME), None)
    reference_wheel = {
        'name': 'Zwift 32mm Carbon',
        'cda': round((rw.get('pair_cda_bias_effective') if rw else 0.0) or 0.0, 6),
        'cdaTT': round((rw.get('pair_cda_bias_tt') if rw else 0.0) or 0.0, 6),
        'weight': round((rw.get('pair_weight_g_effective') if rw else 0.0) or 0.0, 1),
    }

    _top_performers_cache[variant] = {
        'frames': frames_out,
        'wheels': wheels_out,
        'referenceFrame': reference_frame,
        'referenceWheel': reference_wheel,
    }
    return _top_performers_cache[variant]


@app.route('/api/top_performers')
def api_top_performers():
    """Frame/wheel dataset for the top-performers scatter chart."""
    return jsonify(_build_top_performers_data())


@app.route('/api/top_performers_tt')
def api_top_performers_tt():
    """Frame/wheel dataset for the TT top-performers scatter chart."""
    return jsonify(_build_top_performers_data('tt'))


@app.route('/api/top_performers/contours', methods=['POST'])
def api_top_performers_contours():
    """Equal-speed lines within the displayed equipment-reduction bounds."""
    from shared.surface_lookup import DEFAULT_CRR, surface_types_to_crr

    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({'error': 'Expected a JSON object.'}), 400
    names = ('gradient', 'weight', 'height', 'power', 'xMin', 'xMax', 'yMin', 'yMax')
    for name in names:
        value = body.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return jsonify({'error': f'{name} must be a finite number.'}), 400
    if any(body[name] <= 0 for name in ('weight', 'height', 'power')):
        return jsonify({'error': 'Weight, height and power must be positive.'}), 400
    draft_fraction = body.get('draft_fraction', 0)
    if (isinstance(draft_fraction, bool) or not isinstance(draft_fraction, (int, float))
            or not math.isfinite(draft_fraction) or not 0 <= draft_fraction <= 1):
        return jsonify({'error': 'draft_fraction must be a finite number between 0 and 1.'}), 400
    upgrade_level = body.get('upgrade_level', 0)
    if (isinstance(upgrade_level, bool) or not isinstance(upgrade_level, int)
            or upgrade_level not in (0, 5)):
        return jsonify({'error': 'upgrade_level must be 0 or 5.'}), 400
    aero_factor = 1 - 0.40 * draft_fraction
    if body['xMin'] >= body['xMax'] or body['yMin'] >= body['yMax']:
        return jsonify({'error': 'Chart bounds must be increasing.'}), 400
    if not isinstance(body.get('surface'), str) or body['surface'] not in DEFAULT_CRR:
        return jsonify({'error': 'Unknown surface type.'}), 400

    data = _build_top_performers_data()
    ref_cda = data['referenceFrame']['cda'] + data['referenceWheel']['cda']
    ref_mass = (data['referenceFrame']['weight'] + data['referenceWheel']['weight']) / 1000
    cda = rider_cda(body['height'] / 100, body['weight']) + ref_cda
    mass = body['weight'] + ref_mass
    if cda <= body['xMax'] or mass <= body['yMax'] / 1000:
        return jsonify({'error': 'Rider size produces non-positive total CdA or mass in the chart.'}), 400
    gradient = body['gradient'] / 100
    crr = float(surface_types_to_crr(np.array([body['surface']]))[0])
    # All curated road and TT frames share this rolling-resistance upgrade.
    crr -= get_db().frames[_REFERENCE_FRAME_FOLDER]['framecrr_reduction_stages'][upgrade_level]

    def power_at(speed, x, y):
        return calculate_power_for_speed(
            speed, gradient, body['weight'], ref_mass - y / 1000, (cda - x) * aero_factor, crr)

    speeds = []
    for x in (body['xMin'], body['xMax']):
        for y in (body['yMin'], body['yMax']):
            upper = 1.0
            while power_at(upper, x, y) < body['power']:
                upper *= 2
            speeds.append(brentq(lambda v: power_at(v, x, y) - body['power'], 0, upper) * 3.6)

    contours = []
    for tenth in range(math.ceil(min(speeds) * 10), math.floor(max(speeds) * 10) + 1):
        kph = tenth / 10
        speed = kph / 3.6
        # P = base - aero*x - load*y, where y is a reduction in grams.
        base = power_at(speed, 0, 0)
        aero = calculate_power_for_speed(speed, 0, 0, 0, aero_factor, 0)
        load = calculate_power_for_speed(speed, gradient, 0, 0.001, 0, crr)
        ends = []
        for y in (body['yMin'], body['yMax']):
            x = (base - body['power'] - load * y) / aero
            if body['xMin'] <= x <= body['xMax']:
                ends.append({'x': x, 'y': y})
        if load != 0:
            for x in (body['xMin'], body['xMax']):
                y = (base - body['power'] - aero * x) / load
                if body['yMin'] <= y <= body['yMax']:
                    ends.append({'x': x, 'y': y})
        ends = list({(p['x'], p['y']): p for p in ends}.values())
        if len(ends) >= 2:
            contours.append({'speed': kph, 'data': [ends[0], ends[-1]]})
    return jsonify({'contours': contours})


# Raw extracted datasets downloadable from the Top Performers methodology section.
_DOWNLOADABLE_DATA = {
    'game_frames.json',
    'game_wheels.json',
    'game_upgrades.json',
}


@app.route('/data/<filename>')
def download_data_file(filename):
    """Serve one of the raw extracted JSON datasets (allowlisted to prevent
    path traversal) as a download."""
    if filename not in _DOWNLOADABLE_DATA:
        return jsonify({'error': 'Not found'}), 404
    return send_file(Path(__file__).parent / 'zwiftdata' / filename,
                     mimetype='application/json', as_attachment=True,
                     download_name=filename)


@app.route('/api/my_profile')
@app.route('/api/profiles/<zwift_id>')
def get_my_profile(zwift_id=None):
    """Public profile selection; the legacy alias also requires an explicit ID."""
    profile_id = _validated_zwift_id(zwift_id) if zwift_id is not None else _selected_zwift_id()
    headers = get_headers()
    try:
        profile = _fetch_profile(profile_id, headers)
        def measurement(fields):
            for key, divisor in fields:
                value = profile.get(key)
                if value is None or value == '':
                    continue
                try:
                    if isinstance(value, bool):
                        raise ValueError
                    number = float(value)
                except (TypeError, ValueError, OverflowError):
                    raise ZwiftAPIError('Invalid profile measurements from Zwift.', 502) from None
                if not np.isfinite(number):
                    raise ZwiftAPIError('Invalid profile measurements from Zwift.', 502)
                return round(number / divisor, 1)
            return None

        height_cm = measurement((('height', 10), ('heightInMillimeters', 10),
                                 ('heightInCentimeters', 1)))
        weight_kg = measurement((('weight', 1000), ('weightInGrams', 1000)))
        try:
            ftp = float(profile.get('ftp'))
        except (TypeError, ValueError):
            ftp = None
        if ftp is not None and (not np.isfinite(ftp) or ftp <= 0):
            ftp = None
        
        return jsonify({
            'id': profile_id,
            'height_cm': height_cm,
            'weight_kg': weight_kg,
            'name': f"{profile.get('firstName', '')} {profile.get('lastName', '')}".strip(),
            'ftp_w': ftp,
        })
    except ZwiftAPIError:
        raise
    except Exception as e:
        logger.exception("Error fetching profile")
        return jsonify({'error': str(e)}), 500




@app.route('/api/bike_stats')
def get_bike_stats_api():
    """Get stats for a specific bike combo."""
    frame_id = request.args.get('frame_id')
    wheel_id = request.args.get('wheel_id', '')
    try:
        upgrade_level = int(request.args.get('upgrade_level') or 0)
    except (TypeError, ValueError):
        upgrade_level = 0
    
    if not frame_id:
        return jsonify({'error': 'frame_id required'}), 400
    
    setup = get_bike_stats(frame_id, wheel_id or None, upgrade_level,
                           request.args.get('lightning_aero_socks', 'false') == 'true')
    if not setup:
        return jsonify({'error': 'Bike combo not found'}), 404
    
    return jsonify({
        'frame_id': setup.frame_id,
        'frame_name': setup.frame_name,
        'wheel_id': setup.wheel_id,
        'wheel_name': setup.wheel_name,
        'upgrade_level': setup.upgrade_level,
        'cda': round(setup.cda, 4),
        'weight_kg': round(setup.weight_kg, 3),
        'cda_bias': round(setup.cda_bias, 4),
        'frame_weight_g': round(setup.frame_weight_g),
        'frame_cda_bias': round(setup.frame_cda_bias, 4),
        'wheel_weight_g': round(setup.wheel_weight_g),
        'wheel_cda_bias': round(setup.wheel_cda_bias, 4),
        'crr_reduction': setup.crr_reduction,
    })


@app.route('/api/bike_database')
def get_bike_database_api():
    """
    Return all frames, wheels, and bike combos in a single payload.

    Used by the ride simulator to populate all dropdowns and look up CdA/weight
    without making multiple round-trips.
    """
    db = get_db()
    frames = []
    for frame in sorted(db.frames.values(), key=lambda f: f'{f.get("framemake", "")} {f.get("framemodel", "")}'):
        fid = frame.get('frameid')
        if not fid:
            continue
        frames.append({
            'frameid':    fid,
            'framemake':  _safe_text(frame.get('framemake')),
            'framemodel': _safe_text(frame.get('framemodel')),
            'frametype':  frame.get('frametype', 'Standard'),
        })

    wheels = []
    for wheel in sorted(db.wheels.values(), key=lambda w: f'{w.get("wheelmake", "")} {w.get("wheelmodel", "")}'):
        wid = wheel.get('wheelid')
        if wid is None:
            continue
        wheels.append({
            'wheelid':    wid,
            'wheelmake':  _safe_text(wheel.get('wheelmake')),
            'wheelmodel': _safe_text(wheel.get('wheelmodel')),
        })

    bikes = []
    for (fid, wid), combo in db.bikes.items():
        if not isinstance(combo.get('cda'), list) or not isinstance(combo.get('weight'), list):
            continue
        bikes.append({
            'frameid': fid,
            'wheelid': wid,
            'cda':     combo['cda'],
            'weight':  combo['weight'],
        })

    return jsonify({'frames': frames, 'wheels': wheels, 'bikes': bikes})


@app.route('/api/fetch_activity', methods=['POST'])
def fetch_activity():
    """Fetch activity data by ID."""
    data = request.json
    activity_id = data.get('activity_id')
    
    if not activity_id:
        return jsonify({'error': 'activity_id required'}), 400
    
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503
    
    try:
        # Fetch telemetry using existing fetcher
        telem_data, activity_data, error = fetch_rider_telemetry(int(activity_id), headers)
        
        if error:
            return jsonify({'error': error}), 404
        
        if not telem_data:
            return jsonify({'error': 'No telemetry data returned'}), 404
        
        # Convert to DataFrame
        df = convert_telemetry_to_dataframe(telem_data)
        
        # Detect cooldown start (for frontend slider default, but don't prune)
        cooldown_idx = detect_cooldown_start(df)
        cooldown_start_sec = float(df['time_sec'].iloc[cooldown_idx]) if cooldown_idx < len(df) else None
        
        # Calculate gradient from altitude
        if 'altitude_m' in df.columns and len(df) > 1:
            dist_m = df['distance_km'].values * 1000
            alt_m = df['altitude_m'].values
            
            delta_dist = np.diff(dist_m, prepend=dist_m[0])
            delta_alt = np.diff(alt_m, prepend=alt_m[0])
            delta_dist[0] = delta_dist[1] if len(delta_dist) > 1 else 1.0
            delta_dist = np.maximum(delta_dist, 0.1)
            gradient = delta_alt / delta_dist
            
            # Smooth gradient
            gradient = uniform_filter1d(gradient, size=5, mode='nearest')
            gradient = np.clip(gradient, -0.25, 0.25)
        else:
            gradient = np.zeros(len(df))
        
        # Compute per-point surface types from GPS surface polygons
        surface_types = None
        latlng = telem_data.get('latlng', [])
        if latlng and len(latlng) == len(df):
            try:
                from shared.surface_lookup import compute_surface_types_array, surface_types_to_crr
                lats = np.array([pt[0] for pt in latlng])
                lngs = np.array([pt[1] for pt in latlng])
                mid = len(lats) // 2
                from race_replay.data_cleaner import detect_world_from_coords
                world = detect_world_from_coords(float(lats[mid]), float(lngs[mid]))
                if world:
                    surface_types = compute_surface_types_array(lats, lngs, world)
                    non_default = np.sum(surface_types != 'Tarmac')
                    if non_default > 0:
                        logger.info("Surface types: %d points on non-tarmac surfaces", non_default)
            except Exception as e:
                logger.warning("Could not compute surface types: %s", e)

        # Build telemetry response
        telemetry = {
            'time_sec': df['time_sec'].tolist(),
            'distance_km': df['distance_km'].tolist(),
            'speed_mps': (df['speed_kmh'] / 3.6).tolist(),
            'gradient': gradient.tolist(),
            'power_watts': df['power_watts'].tolist(),
            'altitude_m': df['altitude_m'].tolist()
        }
        if surface_types is not None:
            telemetry['surface_type'] = surface_types.tolist()
            # Also include road_bike CRR for backward compatibility
            telemetry['crr'] = surface_types_to_crr(surface_types, 'road_bike').tolist()
        
        # Look up rider profile for height/weight
        # Always use the activity's actual owner, never the service account.
        rider_profile = None
        if activity_data:
            profile_id = activity_data.get('profileId') or activity_data.get('profile', {}).get('id')
            if profile_id:
                try:
                    profile_resp = _request_with_retry('GET',
                        f'https://us-or-rly101.zwift.com/api/profiles/{profile_id}',
                        headers=headers,
                        timeout=10
                    )
                    if profile_resp.status_code == 200:
                        p = profile_resp.json()
                        if p.get('height') and p.get('weight'):
                            rider_profile = {
                                'height_cm': round(p['height'] / 10, 1),
                                'weight_kg': round(p['weight'] / 1000, 1),
                                'name': f"{p.get('firstName', '')} {p.get('lastName', '')}".strip()
                            }
                except Exception:
                    pass  # Non-critical
            
            # Fallback: try embedded profile data in the activity
            if not rider_profile:
                profile = activity_data.get('profile', {})
                if profile.get('height') and profile.get('weight'):
                    rider_profile = {
                        'height_cm': round(profile['height'] / 10, 1),
                        'weight_kg': round(profile['weight'] / 1000, 1),
                        'name': f"{profile.get('firstName', '')} {profile.get('lastName', '')}".strip()
                    }

        response = {
            'success': True,
            'activity_id': activity_id,
            'points': len(df),
            'cooldown_start_sec': cooldown_start_sec,
            'distance_km': round(df['distance_km'].max(), 2),
            'duration_sec': int(df['time_sec'].max()),
            'telemetry': telemetry
        }
        if rider_profile:
            response['rider_profile'] = rider_profile

        return jsonify(response)
        
    except ZwiftAPIError:
        raise
    except Exception as e:
        logger.exception("Error fetching activity")
        return jsonify({'error': str(e)}), 500


@app.route('/api/upload_fit', methods=['POST'])
def upload_fit():
    """Parse an uploaded .fit file and return telemetry data."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    fit_file = request.files['file']
    if not fit_file.filename:
        return jsonify({'error': 'No file selected'}), 400

    if not fit_file.filename.lower().endswith('.fit'):
        return jsonify({'error': 'File must be a .fit file'}), 400

    if not HAS_FIT_SDK:
        return jsonify({'error': 'garmin-fit-sdk not installed. Run: pip install garmin-fit-sdk'}), 500

    try:
        # Read file bytes
        file_bytes = fit_file.read()

        # Auto-detect and decompress gzip (common for Zwift .fit exports)
        if file_bytes[:2] == b'\x1f\x8b':
            try:
                file_bytes = gzip.decompress(file_bytes)
            except Exception as gz_err:
                return jsonify({'error': f'File appears gzip-compressed but failed to decompress: {gz_err}'}), 400

        # Check for FIT header: bytes 8-11 should be ".FIT"
        if len(file_bytes) >= 12:
            header_sig = file_bytes[8:12]
            if header_sig != b'.FIT':
                return jsonify({'error': f'Not a valid FIT file (header signature: {header_sig!r})'}), 400

        # Create stream and decode
        stream = Stream.from_byte_array(bytearray(file_bytes))
        decoder = Decoder(stream)
        messages, errors = decoder.read(
            apply_scale_and_offset=True,
            convert_datetimes_to_dates=True,
            convert_types_to_strings=True,
            expand_sub_fields=True,
            expand_components=True,
            merge_heart_rates=True,
        )

        if errors:
            return jsonify({'error': f'FIT decode errors: {errors}'}), 400

        # Extract record messages (per-second telemetry)
        records = messages.get('record_mesgs', [])
        if not records:
            return jsonify({'error': 'No record data found in FIT file'}), 400

        # Build arrays from records
        timestamps = []
        power_list = []
        hr_list = []
        cadence_list = []
        speed_list = []   # m/s from enhanced_speed or speed
        distance_list = []  # metres from distance
        altitude_list = []  # metres from enhanced_altitude or altitude
        lat_list = []
        lng_list = []

        first_ts = None
        for rec in records:
            ts = rec.get('timestamp')
            if ts is None:
                continue
            if first_ts is None:
                first_ts = ts

            # Time in seconds from start
            if hasattr(ts, 'timestamp'):
                t_sec = (ts - first_ts).total_seconds()
            else:
                t_sec = float(ts - first_ts)
            timestamps.append(t_sec)

            power_list.append(rec.get('power', 0) or 0)
            hr_list.append(rec.get('heart_rate', 0) or 0)
            cadence_list.append(rec.get('cadence', 0) or 0)

            # Speed: enhanced_speed (m/s) preferred, fallback to speed
            spd = rec.get('enhanced_speed') or rec.get('speed')
            speed_list.append(float(spd) if spd is not None else 0.0)

            # Distance in metres
            dist = rec.get('distance')
            distance_list.append(float(dist) if dist is not None else 0.0)

            # Altitude: enhanced_altitude preferred, fallback to altitude
            alt = rec.get('enhanced_altitude') or rec.get('altitude')
            altitude_list.append(float(alt) if alt is not None else 0.0)

            # GPS coordinates
            lat = rec.get('position_lat')
            lng = rec.get('position_long')
            # FIT stores in semicircles; convert to degrees
            if lat is not None and isinstance(lat, (int, float)) and abs(lat) > 180:
                lat = lat * (180 / 2**31)
            if lng is not None and isinstance(lng, (int, float)) and abs(lng) > 180:
                lng = lng * (180 / 2**31)
            lat_list.append(float(lat) if lat is not None else None)
            lng_list.append(float(lng) if lng is not None else None)

        if len(timestamps) < 5:
            return jsonify({'error': 'FIT file has too few data points'}), 400

        # Build DataFrame for cooldown detection and gradient calc
        time_arr = np.array(timestamps)
        power_arr = np.array(power_list)
        speed_arr = np.array(speed_list)
        dist_arr = np.array(distance_list) / 1000.0  # m -> km
        alt_arr = np.array(altitude_list)

        df = pd.DataFrame({
            'time_sec': time_arr,
            'power_watts': power_arr,
            'speed_kmh': speed_arr * 3.6,
            'distance_km': dist_arr,
            'altitude_m': alt_arr,
        })

        # Detect cooldown start
        cooldown_idx = detect_cooldown_start(df)
        cooldown_start_sec = float(df['time_sec'].iloc[cooldown_idx]) if cooldown_idx < len(df) else None

        # Calculate gradient
        if len(df) > 1:
            dist_m = dist_arr * 1000
            delta_dist = np.diff(dist_m, prepend=dist_m[0])
            delta_alt = np.diff(alt_arr, prepend=alt_arr[0])
            delta_dist[0] = delta_dist[1] if len(delta_dist) > 1 else 1.0
            delta_dist = np.maximum(delta_dist, 0.1)
            gradient = delta_alt / delta_dist

            gradient = uniform_filter1d(gradient, size=5, mode='nearest')
            gradient = np.clip(gradient, -0.25, 0.25)
        else:
            gradient = np.zeros(len(df))

        telemetry = {
            'time_sec': df['time_sec'].tolist(),
            'distance_km': df['distance_km'].tolist(),
            'speed_mps': speed_arr.tolist(),
            'gradient': gradient.tolist(),
            'power_watts': df['power_watts'].tolist(),
            'altitude_m': df['altitude_m'].tolist(),
        }

        # Compute per-point surface types from GPS surface polygons
        if any(x is not None for x in lat_list):
            try:
                from shared.surface_lookup import compute_surface_types_array, surface_types_to_crr
                from race_replay.data_cleaner import detect_world_from_coords
                lats = np.array([x if x is not None else 0.0 for x in lat_list])
                lngs = np.array([x if x is not None else 0.0 for x in lng_list])
                mid = len(lats) // 2
                world = detect_world_from_coords(float(lats[mid]), float(lngs[mid]))
                if world:
                    surface_types = compute_surface_types_array(lats, lngs, world)
                    telemetry['surface_type'] = surface_types.tolist()
                    telemetry['crr'] = surface_types_to_crr(surface_types, 'road_bike').tolist()
                    non_default = int(np.sum(surface_types != 'Tarmac'))
                    if non_default > 0:
                        logger.info("FIT surface types: %d points on non-tarmac surfaces", non_default)
            except Exception as e:
                logger.warning("Could not compute surface types from FIT GPS: %s", e)

        return jsonify({
            'success': True,
            'source': 'fit_upload',
            'filename': fit_file.filename,
            'points': len(df),
            'cooldown_start_sec': cooldown_start_sec,
            'distance_km': round(float(df['distance_km'].max()), 2),
            'duration_sec': int(df['time_sec'].max()),
            'telemetry': telemetry,
        })

    except Exception as e:
        logger.error("Error parsing FIT file")
        return jsonify({'error': str(e)}), 500


@app.route('/api/compare', methods=['POST'])
def compare_bikes():
    """Compare two bike setups using telemetry data."""
    data = request.json
    
    # Get bike setups
    actual = get_bike_stats(
        data['actual']['frame_id'],
        data['actual'].get('wheel_id') or None,
        data['actual'].get('upgrade_level', 0),
        data['actual'].get('lightning_aero_socks', False)
    )
    
    alternative = get_bike_stats(
        data['alternative']['frame_id'],
        data['alternative'].get('wheel_id') or None,
        data['alternative'].get('upgrade_level', 0),
        data['alternative'].get('lightning_aero_socks', False)
    )
    
    if not actual or not alternative:
        return jsonify({'error': 'Invalid bike setup'}), 400
    
    # Get telemetry
    telemetry_data = data.get('telemetry')
    if not telemetry_data:
        return jsonify({'error': 'No telemetry data provided. Please load an activity or upload a .fit file first.'}), 400
    telemetry = pd.DataFrame(telemetry_data)
    
    rider_weight = float(data.get('rider_weight', 75))
    rider_height = float(data.get('rider_height', 175))  # cm
    alt_rider_weight = float(data.get('alt_rider_weight', rider_weight))
    alt_rider_height = float(data.get('alt_rider_height', rider_height))
    
    # Calculate frontal areas from height and weight (Zwift-matched model)
    frontal_area = frontal_area_from_rider(rider_height / 100, rider_weight)
    alt_frontal_area = frontal_area_from_rider(alt_rider_height / 100, alt_rider_weight)
    
    # Use per-point CRR if available from surface data, adjusted by bike type
    crr = 0.004
    alt_crr = None
    if 'surface_type' in telemetry.columns:
        from shared.surface_lookup import surface_types_to_crr, get_bike_type_for_frame
        surface_types = telemetry['surface_type'].values
        actual_bike_type = get_bike_type_for_frame(actual.frame_type)
        alt_bike_type = get_bike_type_for_frame(alternative.frame_type)
        crr = surface_types_to_crr(surface_types, actual_bike_type)
        if alt_bike_type != actual_bike_type:
            alt_crr = surface_types_to_crr(surface_types, alt_bike_type)
    elif 'crr' in telemetry.columns:
        crr = telemetry['crr'].values

    # Run comparison
    result = compare_bike_setups(
        telemetry=telemetry,
        rider_weight_kg=rider_weight,
        actual_setup=actual,
        alternative_setup=alternative,
        crr=crr,
        frontal_area=frontal_area,
        alt_rider_weight_kg=alt_rider_weight,
        alt_frontal_area=alt_frontal_area,
        alt_crr=alt_crr
    )
    
    # Prepare response data for charts
    return jsonify({
        'actual': {
            'name': str(actual),
            'cda': round(actual.cda, 4),
            'weight_kg': actual.weight_kg,
            'cda_bias': round(actual.cda_bias, 4),
            'frame_weight_g': round(actual.frame_weight_g),
            'frame_cda_bias': round(actual.frame_cda_bias, 4),
            'wheel_weight_g': round(actual.wheel_weight_g),
            'wheel_cda_bias': round(actual.wheel_cda_bias, 4)
        },
        'alternative': {
            'name': str(alternative),
            'cda': round(alternative.cda, 4),
            'weight_kg': alternative.weight_kg,
            'cda_bias': round(alternative.cda_bias, 4),
            'frame_weight_g': round(alternative.frame_weight_g),
            'frame_cda_bias': round(alternative.frame_cda_bias, 4),
            'wheel_weight_g': round(alternative.wheel_weight_g),
            'wheel_cda_bias': round(alternative.wheel_cda_bias, 4)
        },
        'summary': {
            'total_actual_kj': round(result.total_actual_kj, 1),
            'total_alternative_kj': round(result.total_alternative_kj, 1),
            'diff_kj': round(result.total_alternative_kj - result.total_actual_kj, 1),
            'diff_pct': round((result.total_alternative_kj - result.total_actual_kj) / result.total_actual_kj * 100, 2),
            'avg_watts_diff': round(result.avg_watts_difference, 1),
            'actual_np': round(result.actual_np, 1),
            'alternative_np': round(result.alternative_np, 1),
            'np_diff': round(result.alternative_np - result.actual_np, 1)
        },
        'chart_data': {
            'time_min': (result.time_sec / 60).tolist(),
            'distance_km': result.distance_km.tolist(),
            'actual_watts': result.actual_watts.tolist(),
            'alternative_watts': result.alternative_watts.tolist(),
            'watts_difference': result.watts_difference.tolist(),
            'draft_watts': result.draft_watts.tolist(),
            'gradient': (result.gradient * 100).tolist()
        }
    })


# Frame/wheel IDs that are always available by default (not special unlocks).
# Starter bikes given at account creation are encoded in the game data as
# price 0 with rider level 1 (as opposed to special/event unlocks, which use a
# negative level), so they are handled generically below rather than by id.

# The game data stores real-world component prices (US dollars), not Zwift Drops.
# The Drop Shop price is a fixed multiple of that dollar price, rounded to the
# nearest 100: frames use x71 and wheelsets use x142 (their stored price is per
# single wheel, so a pair is twice the dollar amount). Verified exactly against
# ZwiftInsider's published Drop Shop prices, e.g. Allied Able $7,746 -> 550,000;
# BMC SLR01 $10,697 -> 759,500; BMC Timemachine01 $5,634 -> 400,000; Buffalo
# $134 -> 9,500; CADEX Max 50 $4,789 -> 680,000; CADEX 36 $2,641 -> 375,000.
_DROPS_PER_DOLLAR_FRAME = 71
_DROPS_PER_DOLLAR_WHEEL = 142


def _dollars_to_drops(dollars, factor):
    """Convert a stored dollar price to its Drop Shop price (rounded to 100)."""
    return int(round(dollars * factor / 100.0)) * 100


def _get_combo_drops_cost(db, frame_id, wheel_id, upgrade_level=0):
    """Get total Drops cost for a frame + wheel combination, plus a non-shop flag.

    The game data stores each item's real-world dollar price; the Drop Shop price
    is that value scaled (frames x71, wheelsets x142) and rounded to the nearest
    100 (see ``_dollars_to_drops``). Items priced at 0 with a negative unlock
    level are special/event unlocks (Tron, Bat, concept bikes, bike-tied wheels)
    rather than normal shop purchases.
    """
    frame = db.frames.get(frame_id, {})
    frame_dollars = int(frame.get('frameprice') or 0)
    frame_level = int(frame.get('framelevel') or 0)

    wheel_dollars = 0
    non_shop = frame_dollars == 0 and frame_level < 0
    if wheel_id:
        wheel = db.wheels.get(wheel_id, {})
        wheel_dollars = int(wheel.get('wheelprice') or 0)
        wheel_level = int(wheel.get('wheellevel') or 0)
        if wheel_dollars == 0 and wheel_level < 0:
            non_shop = True

    total = (_dollars_to_drops(frame_dollars, _DROPS_PER_DOLLAR_FRAME)
             + _dollars_to_drops(wheel_dollars, _DROPS_PER_DOLLAR_WHEEL))
    return total, non_shop


def _filter_bike_combos(db, exclude_tt, use_pareto, upgrade_level, max_rider_level=None, excluded_frames=None, exclude_special=False):
    """Filter bike combos by TT exclusion, rider level, excluded frames, and Pareto frontier. Returns filtered list."""
    bike_combos = list(db.bikes.items())
    # Drop the synthetic "built-in wheels" combos (wheel_id == ''): every frame
    # in the search must be paired with a real wheelset. A bare frameset carries
    # no wheel weight or CdA, so it would spuriously dominate the Pareto search
    # (e.g. surfacing "Canyon Speedmax CFR + (Built-in wheels)"). The user's
    # actual bike, if it has no wheel, is re-added by the caller.
    bike_combos = [(k, v) for k, v in bike_combos if k[1]]
    
    if exclude_tt:
        tt_frame_ids = {fid for fid, frame in db.frames.items() 
                        if frame.get('frametype') == 'TT'}
        bike_combos = [(k, v) for k, v in bike_combos 
                       if k[0] not in tt_frame_ids]
    
    # Filter out special/event unlocks (price 0 with a negative unlock level),
    # while keeping starter bikes (price 0, level 1) and all Drops-priced items.
    if exclude_special:
        special_frame_ids = {fid for fid, frame in db.frames.items()
                             if int(frame.get('frameprice') or 0) == 0
                             and int(frame.get('framelevel') or 0) < 0}
        special_wheel_ids = {wid for wid, wheel in db.wheels.items()
                             if int(wheel.get('wheelprice') or 0) == 0
                             and int(wheel.get('wheellevel') or 0) < 0}
        bike_combos = [(k, v) for k, v in bike_combos
                       if k[0] not in special_frame_ids
                       and (not k[1] or k[1] not in special_wheel_ids)]
    
    # Filter out excluded frames
    if excluded_frames:
        excluded_set = set(excluded_frames)
        bike_combos = [(k, v) for k, v in bike_combos if k[0] not in excluded_set]
    
    # Filter by max rider level (XP unlock level). A negative level in the game
    # data means "no level requirement", so it is treated as level 0.
    if max_rider_level is not None:
        filtered = []
        for (frame_id, wheel_id), combo in bike_combos:
            frame = db.frames.get(frame_id, {})
            frame_lvl = max(0, int(frame.get('framelevel') or 0))
            if frame_lvl > max_rider_level:
                continue
            if wheel_id:  # Only check wheel level for non-built-in wheels
                wheel = db.wheels.get(wheel_id, {})
                wheel_lvl = max(0, int(wheel.get('wheellevel') or 0))
                if wheel_lvl > max_rider_level:
                    continue
            filtered.append(((frame_id, wheel_id), combo))
        bike_combos = filtered
    
    if use_pareto:
        bike_stats = []
        for (frame_id, wheel_id), combo in bike_combos:
            cda = combo['cda'][upgrade_level]
            wt = combo['weight'][upgrade_level]
            bike_stats.append((cda, wt, frame_id, wheel_id))
        
        bike_stats.sort(key=lambda x: (x[0], x[1]))
        
        pareto = []
        min_weight = float('inf')
        for cda, wt, fid, wid in bike_stats:
            if wt < min_weight:
                pareto.append((fid, wid))
                min_weight = wt
        
        pareto_set = set(pareto)
        bike_combos = [(k, v) for k, v in bike_combos if (k[0], k[1]) in pareto_set]
    
    return bike_combos


@app.route('/api/combo_count', methods=['POST'])
def combo_count():
    """Quick count of bike combos after applying filters."""
    data = request.json
    db = get_db()
    try:
        upgrade_level = int(data.get('upgrade_level') or 0)
    except (TypeError, ValueError):
        upgrade_level = 0
    exclude_tt = data.get('exclude_tt', True)
    use_pareto = data.get('use_pareto', True)
    max_rider_level = data.get('max_rider_level')
    if max_rider_level is not None:
        max_rider_level = int(max_rider_level)
    excluded_frames = data.get('excluded_frames', [])
    exclude_special = data.get('exclude_special', True)
    
    bike_combos = _filter_bike_combos(db, exclude_tt, use_pareto, upgrade_level, max_rider_level, excluded_frames, exclude_special)
    
    # Account for actual bike being added if not already in list
    actual_bike_data = data.get('actual_bike')
    if actual_bike_data:
        actual_key = (actual_bike_data['frame_id'], actual_bike_data.get('wheel_id') or '')
        if actual_key not in [k for k, v in bike_combos] and actual_key in db.bikes:
            bike_combos.append((actual_key, db.bikes[actual_key]))
    
    return jsonify({'count': len(bike_combos)})


@app.route('/api/best_bikes', methods=['POST'])
def find_best_bikes():
    """
    Find the top N bike setups that minimize Normalized Power for the given telemetry.
    
    Uses Pareto frontier optimization to limit search to non-dominated bikes.
    Uses compare_bike_setups() for consistent calculation with timeline comparison.
    """
    data = request.json
    top_n = int(data.get('top_n', 10))
    try:
        upgrade_level = int(data.get('upgrade_level') or 0)
    except (TypeError, ValueError):
        upgrade_level = 0
    rider_weight = float(data.get('rider_weight', 75))
    rider_height = float(data.get('rider_height', 175))
    exclude_tt = data.get('exclude_tt', True)
    use_pareto = data.get('use_pareto', True)
    max_rider_level = data.get('max_rider_level')
    if max_rider_level is not None:
        max_rider_level = int(max_rider_level)
    excluded_frames = data.get('excluded_frames', [])
    exclude_special = data.get('exclude_special', True)
    
    # Get telemetry data
    telemetry_data = data.get('telemetry')
    if not telemetry_data:
        return jsonify({'error': 'No telemetry data provided'}), 400
    
    telemetry = pd.DataFrame(telemetry_data)
    if len(telemetry) < 30:
        return jsonify({'error': 'Need at least 30 data points'}), 400
    
    # Calculate frontal area
    frontal_area = frontal_area_from_rider(rider_height / 100, rider_weight)
    
    # Get database
    db = get_db()
    
    # Build list of bike combos to evaluate
    bike_combos = _filter_bike_combos(db, exclude_tt, use_pareto, upgrade_level, max_rider_level, excluded_frames, exclude_special)
    
    # Always include the actual bike if specified (even if not on Pareto frontier)
    actual_bike_data = data.get('actual_bike')
    if actual_bike_data:
        actual_frame_id = actual_bike_data['frame_id']
        actual_wheel_id = actual_bike_data.get('wheel_id') or ''
        actual_key = (actual_frame_id, actual_wheel_id)
        
        # Check if actual bike is already in the list
        if actual_key not in [k for k, v in bike_combos]:
            # Add it from the full database
            if actual_key in db.bikes:
                bike_combos.append((actual_key, db.bikes[actual_key]))
    
    # Extract telemetry arrays
    time_sec = np.array(telemetry['time_sec'])
    
    # Get actual recorded power (includes drafting benefit)
    actual_power = None
    if 'power_watts' in telemetry.columns:
        actual_power = np.array(telemetry['power_watts'])
    
    if actual_power is None or len(actual_power) == 0:
        return jsonify({'error': 'Telemetry must include power_watts for bike comparison'}), 400
    
    # Calculate actual NP for reference
    actual_np = calculate_normalized_power(actual_power, time_sec)
    
    # Get the actual bike that was used (from user selection)
    actual_bike_data = data.get('actual_bike')
    if not actual_bike_data:
        return jsonify({'error': 'Actual bike must be specified for comparison'}), 400
    
    actual_bike = get_bike_stats(
        actual_bike_data['frame_id'],
        actual_bike_data.get('wheel_id') or None,
        actual_bike_data.get('upgrade_level', 0),
        actual_bike_data.get('lightning_aero_socks', False)
    )
    
    if not actual_bike:
        return jsonify({'error': 'Could not find actual bike in database'}), 400
    
    actual_bike_name = str(actual_bike)
    actual_upgrade_level = actual_bike_data.get('upgrade_level', 0)
    
    # Iterate through selected bike combinations using compare_bike_setups
    combos_searched = len(bike_combos)
    results = []
    
    for (frame_id, wheel_id), combo in bike_combos:
        try:
            setup = db.get_bike_stats(frame_id, wheel_id, upgrade_level,
                                       data.get('lightning_aero_socks', False))
            if not setup:
                continue
            
            # Check if this is the actual bike (same frame, wheel, AND upgrade level)
            is_actual = (frame_id == actual_bike.frame_id and 
                         (wheel_id or '') == (actual_bike.wheel_id or '') and
                         upgrade_level == actual_upgrade_level and
                         setup.lightning_aero_socks == actual_bike.lightning_aero_socks)
            
            if is_actual:
                # For the actual bike, use the recorded NP exactly
                np_value = actual_np
                avg_power = float(np.mean(actual_power))
                dt = np.diff(time_sec, prepend=time_sec[0])
                dt[0] = dt[1] if len(dt) > 1 else 1.0
                total_kj = float(np.sum(actual_power * dt) / 1000)
            else:
                # Compute per-bike-type CRR from surface types
                crr = 0.004
                alt_crr = None
                if 'surface_type' in telemetry.columns:
                    from shared.surface_lookup import surface_types_to_crr, get_bike_type_for_frame
                    surface_types = telemetry['surface_type'].values
                    actual_bike_type = get_bike_type_for_frame(actual_bike.frame_type)
                    alt_bike_type = get_bike_type_for_frame(setup.frame_type)
                    crr = surface_types_to_crr(surface_types, actual_bike_type)
                    if alt_bike_type != actual_bike_type:
                        alt_crr = surface_types_to_crr(surface_types, alt_bike_type)
                elif 'crr' in telemetry.columns:
                    crr = telemetry['crr'].values

                # Use compare_bike_setups for consistent calculation with timeline comparison
                result = compare_bike_setups(
                    telemetry=telemetry,
                    rider_weight_kg=rider_weight,
                    actual_setup=actual_bike,
                    alternative_setup=setup,
                    crr=crr,
                    frontal_area=frontal_area,
                    alt_crr=alt_crr
                )
                np_value = result.alternative_np
                avg_power = float(np.mean(result.alternative_watts))
                total_kj = result.total_alternative_kj
            
            entry = {
                'frame_id': frame_id,
                'wheel_id': wheel_id or '',
                'frame_name': setup.frame_name,
                'wheel_name': setup.wheel_name,
                'name': f"{setup.frame_name} + {setup.wheel_name}",
                'cda': round(setup.cda, 4),
                'weight_kg': round(setup.weight_kg, 3),
                'cda_bias': round(setup.cda_bias, 4),
                'frame_weight_g': round(setup.frame_weight_g),
                'frame_cda_bias': round(setup.frame_cda_bias, 4),
                'wheel_weight_g': round(setup.wheel_weight_g),
                'wheel_cda_bias': round(setup.wheel_cda_bias, 4),
                'crr_reduction': setup.crr_reduction,
                'np': round(np_value, 1),
                'avg_power': round(avg_power, 1),
                'total_kj': round(total_kj, 1),
                'is_actual': is_actual,
            }
            drops_cost, non_shop = _get_combo_drops_cost(db, frame_id, wheel_id, upgrade_level)
            entry['drops_cost'] = drops_cost
            entry['non_shop'] = non_shop
            results.append(entry)
        except Exception as e:
            # Skip combos that fail
            continue
    
    # Sort by NP (lowest first) and take top N
    results.sort(key=lambda x: x['np'])
    top_bikes = results[:top_n]
    
    return jsonify({
        'success': True,
        'combos_searched': combos_searched,
        'total_combos': len(results),
        'upgrade_level': upgrade_level,
        'excluded_tt': exclude_tt,
        'used_pareto': use_pareto,
        'actual_np': round(actual_np, 1),
        'actual_bike_name': actual_bike_name,
        'best_bikes': top_bikes
    })


# ---------------------------------------------------------------------------
# TT Pacing Planner — optimal power-vs-distance plan for a time trial
# ---------------------------------------------------------------------------

@app.route('/tt-pacing')
def tt_pacing():
    """TT pacing planner tool."""
    return render_template('tt_pacing.html')


@app.route('/api/tt_pacing/routes')
def api_tt_pacing_routes():
    """Return all rideable routes for the pacing planner route selector."""
    try:
        mode = request.args.get('mode')
        if mode not in (None, 'race', 'free_ride'):
            return jsonify({'error': "Mode must be 'free_ride' or 'race'."}), 400
        routes = list_routes()
        if mode is not None:
            routes = [dict(route, leadin_distance_km=route.get(f'{mode}_leadin_distance_km'),
                           leadin_ascent_m=route.get(f'{mode}_leadin_ascent_m'))
                      for route in routes if mode in route.get('available_modes', ['race'])]
        from shared.world_config import MAP_TO_WORLD_ID
        for route in routes:
            route['course_id'] = MAP_TO_WORLD_ID.get(route.get('world'))
        return jsonify({'routes': routes})
    except Exception as e:
        logger.exception("Error listing pacing planner routes")
        return jsonify({'error': str(e)}), 500


@app.route('/api/tt_pacing/segments')
def api_tt_pacing_segments():
    try:
        return jsonify({'segments': list_segments()})
    except Exception as exc:
        logger.exception("Error listing pacing planner segments")
        return jsonify({'error': str(exc)}), 500


@app.route('/api/tt_pacing_plan', methods=['POST'])
def api_tt_pacing_plan():
    """
    Compute an optimal TT pacing plan.

    Expected JSON body:
        route_id        (str)   — route ID (WAD route nameHash)
        route_name      (str)   — route name (used for geometry lookup)
        world           (str)   — world name
        segment_id      (str, optional) — plan a complete timing segment instead
        include_leadin  (bool)  — include the route lead-in (default true)
        route_mode      (str)   — 'race' (default) or 'free_ride'
        rider_weight_kg (float)
        rider_height_cm (float)
        avg_power_watts (float) — target overall average power
        frame_id        (str)
        wheel_id        (str or null)
        upgrade_level   (int, 0-5)
        dividers_km     (list[float], optional) — internal divider distances that
                        split the course into constant-power buckets
        num_buckets     (int, optional) — number of automatic "smart" buckets;
                        dividers are placed optimally and this wins over dividers_km
        laps            (int, optional) — number of laps for looped routes; the
                        main leg is repeated this many times (lead-in ridden once)
        start_distance_km (float, optional) — start of the selected route portion
        custom_distance_km (float, optional) — end of the selected route portion
    """
    body = request.get_json(force=True, silent=True) or {}
    segment_id = body.get('segment_id')
    route_mode = body.get('route_mode', 'race') if not segment_id else None
    if not segment_id and route_mode not in ('race', 'free_ride'):
        return jsonify({'error': "route_mode must be 'free_ride' or 'race'."}), 400

    try:
        route_name  = str(body['route_name']) if not segment_id else ''
        weight_kg   = float(body['rider_weight_kg'])
        height_cm   = float(body['rider_height_cm'])
        avg_power_w = float(body['avg_power_watts'])
        frame_id    = str(body['frame_id'])
        wheel_id    = body.get('wheel_id') or None
        level       = int(body.get('upgrade_level', 0))
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({'error': f'Invalid request: {exc}'}), 400

    bucket_edges_m = None
    dividers = body.get('dividers_km')
    if dividers:
        try:
            bucket_edges_m = [float(d) * 1000.0 for d in dividers]
        except (TypeError, ValueError):
            return jsonify({'error': 'dividers_km must be a list of numbers'}), 400

    num_buckets = body.get('num_buckets')
    if num_buckets is not None:
        try:
            num_buckets = int(num_buckets)
        except (TypeError, ValueError):
            return jsonify({'error': 'num_buckets must be an integer'}), 400
        if num_buckets < 1:
            return jsonify({'error': 'num_buckets must be >= 1'}), 400

    try:
        laps = int(body.get('laps', 1) or 1) if not segment_id else 1
    except (TypeError, ValueError):
        return jsonify({'error': 'laps must be an integer'}), 400
    if laps < 1:
        return jsonify({'error': 'laps must be >= 1'}), 400

    if avg_power_w <= 0:
        return jsonify({'error': 'avg_power_watts must be positive'}), 400
    if weight_kg <= 0 or height_cm <= 0:
        return jsonify({'error': 'rider_weight_kg and rider_height_cm must be positive'}), 400

    start_distance_km = 0.0
    custom_distance_km = body.get('custom_distance_km') if not segment_id else None
    if not segment_id:
        try:
            start_distance_km = float(body.get('start_distance_km') or 0.0)
        except (TypeError, ValueError):
            return jsonify({'error': 'start_distance_km must be a number'}), 400
        if not math.isfinite(start_distance_km) or start_distance_km < 0:
            return jsonify({'error': 'start_distance_km must be finite and non-negative'}), 400
    if custom_distance_km is not None:
        try:
            custom_distance_km = float(custom_distance_km)
        except (TypeError, ValueError):
            return jsonify({'error': 'custom_distance_km must be a number'}), 400
        if not math.isfinite(custom_distance_km) or custom_distance_km <= 0:
            return jsonify({'error': 'custom_distance_km must be positive'}), 400

    db = get_db()
    bike_setup = db.get_bike_stats(frame_id, wheel_id, level, body.get('lightning_aero_socks', False))
    if bike_setup is None:
        return jsonify({'error': f'Unknown frame/wheel combination: {frame_id}/{wheel_id}'}), 400

    # Absolute CdA for this rider + bike (same model as the ride simulator):
    # the rider's frontal-area-scaled CdA plus the bike's CdA bias.
    height_m = height_cm / 100.0
    cda = rider_cda(height_m, weight_kg) + bike_setup.cda_bias
    bike_kg = bike_setup.weight_kg

    # Drafting is modelled as a constant reduction to aero drag: full draft
    # (fraction 1.0) cuts aero drag — and hence CdA — by 40%.
    try:
        draft_fraction = float(body.get('draft_fraction', 0.0) or 0.0)
    except (TypeError, ValueError):
        return jsonify({'error': 'draft_fraction must be a number'}), 400
    draft_fraction = max(0.0, min(1.0, draft_fraction))
    cda *= (1.0 - 0.40 * draft_fraction)

    if cda <= 0:
        return jsonify({'error': 'Resulting CdA is non-positive.'}), 400

    try:
        if segment_id:
            route = load_segment_profile(str(segment_id))
        else:
            route = load_route_profile(
                body.get('route_id', ''), route_name, world=body.get('world'),
                include_leadin=bool(body.get('include_leadin', True)),
                laps=laps,
                mode=route_mode,
            )
            if custom_distance_km is not None or start_distance_km:
                route = truncate_route_profile(
                    route, custom_distance_km * 1000.0 if custom_distance_km is not None else None,
                    start_distance_m=start_distance_km * 1000.0,
                )
        from shared.surface_lookup import get_bike_type_for_frame
        result = plan_tt_pacing(
            route=route,
            rider_weight_kg=weight_kg,
            rider_height_m=height_m,
            bike_weight_kg=bike_kg,
            cda=cda,
            power_target_w=avg_power_w,
            bucket_edges_m=bucket_edges_m,
            num_buckets=num_buckets,
            bike_type=get_bike_type_for_frame(bike_setup.frame_type),
            crr_reduction=bike_setup.crr_reduction,
        )
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception as exc:
        logger.exception("Pacing plan error")
        return jsonify({'error': str(exc)}), 500

    return jsonify({
        'route_name': result.route_name,
        'route_mode': route_mode,
        'start_distance_km': start_distance_km,
        'total_time_seconds': round(result.total_time_seconds),
        'total_time_formatted': result.total_time_formatted,
        'total_distance_km': round(result.total_distance_km, 2),
        'total_ascent_m': round(result.total_ascent_m),
        'avg_speed_kph': result.avg_speed_kph,
        'avg_power_w': result.avg_power_w,
        'normalized_power_w': result.normalized_power_w,
        'max_power_w': result.max_power_w,
        'min_power_w': result.min_power_w,
        'cda': round(cda, 4),
        'bucketed': bool(num_buckets is not None or bucket_edges_m),
        'max_buckets': result.max_buckets,
        'dividers_km': result.dividers_km,
        'profile': {
            'distance_km': result.distance_km,
            'altitude_m': result.altitude_m,
            'surface_type': result.surface_type,
            'power_w': result.power_w,
            'crr': result.crr,
            'speed_kph': result.speed_kph,
            'gradient_pct': result.gradient_pct,
        },
        'sections': result.sections,
    })


# ---------------------------------------------------------------------------
# TTT Pacing Planner — rotation, pulls and drops for a WTRL team
# ---------------------------------------------------------------------------

TTT_DEFAULT_W_PRIME_KJ = 20.0


@app.route('/ttt-pacing')
def ttt_pacing():
    """Team time trial pacing planner."""
    return render_template('ttt_pacing.html')


@app.route('/api/ttt_pacing/riders', methods=['POST'])
def api_ttt_pacing_riders():
    """Look up name, height, weight and zFTP for a list of Zwift IDs."""
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    body = request.get_json(force=True, silent=True) or {}
    raw_ids = body.get('zwift_ids')
    if not isinstance(raw_ids, list):
        return jsonify({'error': 'zwift_ids must be a list'}), 400
    ids = []
    for raw in raw_ids:
        zid = str(raw).strip()
        if not zid.isdigit():
            return jsonify({'error': f'Invalid Zwift ID: {zid!r}'}), 400
        if zid not in ids:
            ids.append(zid)
    if not 1 <= len(ids) <= TTT_MAX_TEAM_SIZE:
        return jsonify({'error': f'Enter between 1 and {TTT_MAX_TEAM_SIZE} Zwift IDs.'}), 400

    riders = []
    for zid in ids:
        rider = {
            'zwift_id': zid,
            'name': f'Rider {zid}',
            'height_cm': None,
            'weight_kg': None,
            'ftp_w': None,
            'w_prime_kj': TTT_DEFAULT_W_PRIME_KJ,
        }
        try:
            resp = _request_with_retry('GET', f'https://us-or-rly101.zwift.com/api/profiles/{zid}',
                                headers=headers, timeout=10)
            if resp.status_code not in (200, 404):
                _check_zwift_response(resp, 'Could not fetch public rider profile.')
            if resp.status_code == 200 and resp.text.strip():
                p = resp.json()
                if not isinstance(p, dict):
                    raise ValueError('Invalid profile payload')
                name = f"{p.get('firstName') or ''} {p.get('lastName') or ''}".strip()
                name = name or str(p.get('displayName') or '').strip()
                rider['name'] = name or rider['name']
                weight_kg, height_cm = _ttt_profile_measurements(p)
                rider['height_cm'] = round(height_cm, 1) if height_cm is not None else None
                rider['weight_kg'] = round(weight_kg, 1) if weight_kg is not None else None
                try:
                    ftp = float(p.get('ftp'))
                    if np.isfinite(ftp) and ftp > 0:
                        rider['ftp_w'] = int(ftp)
                except (TypeError, ValueError):
                    pass
                missing = []
                if not name:
                    missing.append('Name unavailable from Zwift')
                for key, label in (('height_cm', 'Height'), ('weight_kg', 'Weight'),
                                   ('ftp_w', 'CP / FTP')):
                    if rider[key] is None:
                        missing.append(f'{label} unavailable from Zwift')
                if missing:
                    rider['warning'] = '; '.join(missing)
            else:
                rider['error'] = f'Profile lookup failed ({resp.status_code})'
        except (requests.RequestException, ValueError):
            logger.warning("TTT rider lookup failed for %s", zid, exc_info=True)
            rider['error'] = 'Profile lookup failed'
        riders.append(rider)
    return jsonify({'riders': riders})


@app.route('/api/ttt_pacing_plan', methods=['POST'])
def api_ttt_pacing_plan():
    """
    Compute an optimal WTRL team time trial plan.

    Expected JSON body:
        riders          (list)  — 4-8 riders in rotation order, each with
                        name, height_cm, weight_kg, cp_w, w_prime_kj
        route_id, route_name, world, include_leadin, laps, custom_distance_km
                        — as for /api/tt_pacing_plan
        frame_id, wheel_id, upgrade_level — one bike for the whole team
        reserve_pct     (float, optional) — W' kept in hand until the last 2 km
        max_power_pct   (float, optional) — power cap as a percentage of CP
        draft_second_pct, draft_rest_pct (float, optional) — aero drag reductions
        allow_drops     (bool, optional) — let non-scoring riders be dropped
        stream          (bool, optional) — stream iteration updates and plans
    """
    body = request.get_json(force=True, silent=True) or {}

    try:
        route_name = str(body['route_name'])
        frame_id = str(body['frame_id'])
        wheel_id = body.get('wheel_id') or None
        level = int(body.get('upgrade_level', 0))
        rider_rows = body['riders']
        laps = int(body.get('laps', 1) or 1)
        reserve_pct = float(body.get('reserve_pct', 10.0))
        max_power_pct = float(body.get('max_power_pct', 150.0))
        draft_second_pct = float(body.get('draft_second_pct', 25.0))
        draft_rest_pct = float(body.get('draft_rest_pct', 40.0))
        custom_distance_km = body.get('custom_distance_km')
        if custom_distance_km is not None:
            custom_distance_km = float(custom_distance_km)
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({'error': f'Invalid request: {exc}'}), 400
    if not isinstance(rider_rows, list):
        return jsonify({'error': 'riders must be a list'}), 400
    if not 4 <= len(rider_rows) <= TTT_MAX_TEAM_SIZE:
        return jsonify({'error': f'WTRL teams have 4-{TTT_MAX_TEAM_SIZE} riders'}), 400
    if laps < 1:
        return jsonify({'error': 'laps must be >= 1'}), 400
    if not 0.0 <= reserve_pct <= 50.0:
        return jsonify({'error': 'reserve_pct must be between 0 and 50'}), 400
    if not 105.0 <= max_power_pct <= 400.0:
        return jsonify({'error': 'max_power_pct must be between 105 and 400'}), 400
    for field, value in (('draft_second_pct', draft_second_pct),
                         ('draft_rest_pct', draft_rest_pct)):
        if not 0.0 <= value < 100.0:
            return jsonify({'error': f'{field} must be >= 0 and < 100'}), 400
    if custom_distance_km is not None and custom_distance_km <= 0:
        return jsonify({'error': 'custom_distance_km must be positive'}), 400

    db = get_db()
    bike_setup = db.get_bike_stats(frame_id, wheel_id, level, body.get('lightning_aero_socks', False))
    if bike_setup is None:
        return jsonify({'error': f'Unknown frame/wheel combination: {frame_id}/{wheel_id}'}), 400

    riders = []
    used_names = set()
    try:
        for i, row in enumerate(rider_rows, start=1):
            try:
                height_m = float(row['height_cm']) / 100.0
                weight_kg = float(row['weight_kg'])
                cp_w = float(row['cp_w'])
                w_prime_j = float(row['w_prime_kj']) * 1000.0
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Rider {i}: height, weight, CP and W' must be numbers.")
            name = str(row.get('name') or '').strip()[:60] or f'Rider {i}'
            if name in used_names:
                name = f'{name} ({i})'
            used_names.add(name)
            riders.append(TTTRider(
                name=name, weight_kg=weight_kg, height_m=height_m, cp_w=cp_w,
                w_prime_j=w_prime_j, bike_weight_kg=bike_setup.weight_kg,
                cda=rider_cda(height_m, weight_kg) + bike_setup.cda_bias,
            ))

        route = load_route_profile(
            body.get('route_id', ''), route_name, world=body.get('world'),
            include_leadin=bool(body.get('include_leadin', True)),
            laps=laps,
        )
        if custom_distance_km is not None:
            route = truncate_route_profile(route, custom_distance_km * 1000.0)
        from shared.surface_lookup import get_bike_type_for_frame
        options = {
            'bike_type': get_bike_type_for_frame(bike_setup.frame_type),
            'crr_reduction': bike_setup.crr_reduction,
            'reserve_fraction': reserve_pct / 100.0,
            'max_power_cp_mult': max_power_pct / 100.0,
            'draft_second_pct': draft_second_pct,
            'draft_rest_pct': draft_rest_pct,
            'allow_drops': bool(body.get('allow_drops', True)),
        }
        if body.get('stream') is True:
            return _stream_ttt_pacing_plan(route, riders, options)
        result = plan_ttt_pacing(route, riders, **options)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception as exc:
        logger.exception("TTT pacing plan error")
        return jsonify({'error': str(exc)}), 500

    return jsonify(_ttt_plan_payload(result))


def _ttt_plan_payload(result):
    return {
        'route_name': result.route_name,
        'team_size': result.team_size,
        'scoring_rider_count': result.scoring_rider_count,
        'feasible': result.feasible,
        'total_time_seconds': round(result.total_time_seconds),
        'total_time_formatted': result.total_time_formatted,
        'total_distance_km': round(result.total_distance_km, 2),
        'total_ascent_m': round(result.total_ascent_m),
        'avg_speed_kph': result.avg_speed_kph,
        'riders': result.riders,
        'phases': result.phases,
        'pulls': result.pulls,
        'flat_rotation': result.flat_rotation,
        'profile': {
            'distance_km': result.distance_km,
            'altitude_m': result.altitude_m,
            'surface_type': result.surface_type,
            'crr': result.crr,
            'gradient_pct': result.gradient_pct,
            'speed_kph': result.speed_kph,
            'leader': result.leader,
            'power_w': result.power_w,
            'wbal_j': result.wbal_j,
            'entry_speed_kph': result.entry_speed_kph,
            'exit_speed_kph': result.exit_speed_kph,
            'peak_power_w': result.peak_power_w,
            'braking_w': result.braking_w,
        },
    }


def _stream_ttt_pacing_plan(route, riders, options):
    messages = queue.Queue(maxsize=2)
    cancelled = threading.Event()
    started = time.monotonic()

    class PlanningCancelled(Exception):
        pass

    def publish(message):
        while not cancelled.is_set():
            try:
                messages.put(message, timeout=1.0)
                return
            except queue.Full:
                continue
        raise PlanningCancelled()

    def progress(update):
        publish({
            **update,
            'type': 'progress',
            'elapsed_s': round(time.monotonic() - started, 1),
            'plan': _ttt_plan_payload(update['plan']) if update['plan'] is not None else None,
        })

    def optimize():
        try:
            result = plan_ttt_pacing(route, riders, progress_callback=progress, **options)
            publish({'type': 'complete', 'plan': _ttt_plan_payload(result),
                     'elapsed_s': round(time.monotonic() - started, 1)})
        except PlanningCancelled:
            pass
        except Exception as exc:
            logger.exception("TTT pacing stream error")
            try:
                publish({'type': 'error', 'error': str(exc)})
            except PlanningCancelled:
                pass

    def events():
        try:
            threading.Thread(target=optimize, daemon=True).start()
            yield f"data: {json.dumps({'type': 'started'})}\n\n"
            while True:
                try:
                    message = messages.get(timeout=15.0)
                except queue.Empty:
                    yield ': heartbeat\n\n'
                    continue
                yield f"data: {json.dumps(message)}\n\n"
                if message['type'] in ('complete', 'error'):
                    break
        finally:
            cancelled.set()

    return Response(events(), mimetype='text/event-stream', headers={
        'Cache-Control': 'no-cache, no-transform',
        'X-Accel-Buffering': 'no',
    })


@app.route('/api/tt_pacing/route_geometry')
def api_tt_pacing_route_geometry():
    """Return the stitched map geometry (lead-in + route) for a planner route.

    Used by the planner's map view to visualise how the lead-in leg joins the
    main route. Returns each leg's plot-space x/y coordinates and cumulative
    distance on the SAME axis the pacing plan uses (lead-in first, then the
    route offset by the lead-in length), plus the world's background image.
    """
    from shared import surface_map

    route_id   = request.args.get('route_id', '')
    route_name = request.args.get('route_name', '')
    world      = request.args.get('world') or None
    include_leadin = request.args.get('include_leadin', 'true').lower() != 'false'
    mode = request.args.get('mode')

    segment_id = request.args.get('segment_id')
    if segment_id:
        try:
            return jsonify(load_segment_geometry(segment_id))
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 404

    try:
        data = load_route_map_data(route_id, route_name, world, include_leadin, mode)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    if data is None:
        return jsonify({'error': 'Route geometry not found'}), 404

    bg = surface_map.get_world_background(data['mapID'])
    # Offset by the lead-in's own geometry length (its last d) to match the
    # geometry-derived distance axis used by the pacing plan.
    leadin_d = (data.get('leadin') or {}).get('d') or []
    leadin_len_m = float(leadin_d[-1]) if leadin_d else 0.0
    if not include_leadin:
        leadin_len_m = 0.0

    def _leg(leg, d_offset):
        """Serialise a leg with distance shifted onto the shared plan axis."""
        if not leg or not leg.get('x'):
            return None
        latlng = surface_map.local_to_latlng(
            data['mapID'], leg.get('local_x', []), leg.get('local_z', [])
        )
        return {
            'd': [round(v + d_offset, 1) for v in leg.get('d', [])],
            'x': leg['x'],
            'y': leg['y'],
            'latlng': latlng,
        }

    return jsonify({
        'route_name': data.get('name', route_name),
        'route_mode': data['route_mode'],
        'background': bg['background'],
        'bounds': bg['bounds'],
        'leadin_distance_m': round(leadin_len_m, 1),
        'leadin': _leg(data.get('leadin'), 0.0) if include_leadin else None,
        'route': _leg(data.get('route'), leadin_len_m),
    })


# ---------------------------------------------------------------------------
# Ride Compare — compare arbitrary activities on the same route
# ---------------------------------------------------------------------------

@app.route('/ride-compare')
def ride_compare():
    """Ride compare tool — compare multiple rides on the same route."""
    return render_template('ride_compare.html')


@app.route('/api/ride_compare/fetch_stream')
def api_ride_compare_fetch_stream():
    """SSE endpoint — fetches telemetry for a list of activity IDs."""
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    activity_ids_raw = request.args.get('activity_ids', '').strip()
    if not activity_ids_raw:
        def err_gen():
            yield f"data: {json.dumps({'error': 'activity_ids required (comma-separated)'})}\n\n"
        return Response(err_gen(), mimetype='text/event-stream')

    # Parse comma/space/newline separated activity IDs or URLs
    import re as _re
    raw_parts = _re.split(r'[,\s]+', activity_ids_raw)
    activity_ids = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        aid = extract_activity_id(part)
        if aid:
            activity_ids.append(aid)

    if len(activity_ids) < 2:
        def err_gen():
            yield f"data: {json.dumps({'error': 'At least 2 activity IDs are required.'})}\n\n"
        return Response(err_gen(), mimetype='text/event-stream')

    # Build a stable compare_id from sorted activity IDs
    import hashlib
    sorted_ids = sorted(set(activity_ids))
    compare_id = 'ride_compare_' + hashlib.sha256(','.join(sorted_ids).encode()).hexdigest()[:16]

    q = queue.Queue()

    def run_fetch():
        try:
            race_data_dir = Path('race_data')
            race_data_dir.mkdir(exist_ok=True)
            output_dir = race_data_dir / compare_id

            # Check for existing data
            summary_path = output_dir / 'complete_race_summary.csv'
            if summary_path.exists():
                try:
                    summary_df = pd.read_csv(summary_path)
                    success_count = int((summary_df['status'] == 'SUCCESS').sum())
                    if success_count == len(activity_ids):
                        q.put({'success': True, 'race_id': compare_id,
                               'message': f'Cached: {success_count} rides loaded'})
                        return
                except Exception:
                    pass

            output_dir.mkdir(exist_ok=True)

            # Delete any stale cleaned cache
            import shutil
            cleaned_cache_json = output_dir / 'cleaned_cache.json'
            cleaned_data_dir = output_dir / 'cleaned_data'
            if cleaned_cache_json.exists():
                cleaned_cache_json.unlink()
            if cleaned_data_dir.exists():
                shutil.rmtree(cleaned_data_dir)

            total = len(activity_ids)
            summary_data = []
            route_id = None
            first_start_time = None

            for idx, act_id in enumerate(activity_ids):
                rank = idx + 1
                q.put({'progress': True, 'current': rank, 'total': total,
                       'name': f'Activity {act_id}'})

                telem_data, act_data, error = _fetch_batch_telemetry(act_id, headers)

                if error:
                    summary_data.append({
                        'rank': rank,
                        'name': f'Activity {act_id}',
                        'activity_id': act_id,
                        'weight_kg': 75.0,
                        'player_id': None,
                        'status': error,
                    })
                    continue

                df = convert_telemetry_to_dataframe(telem_data)
                rider_route_id = act_data.get('routeId') if act_data else None
                save_rider_data(str(output_dir), rank, act_id, df, telem_data, rider_route_id)

                # Use first rider's route for the comparison
                if route_id is None and rider_route_id:
                    route_id = rider_route_id

                # Get rider name from profile (embedded or top-level)
                profile = act_data.get('profile', {}) if act_data else {}
                first_name = profile.get('firstName', '')
                last_name = profile.get('lastName', '')
                name = f"{first_name} {last_name}".strip()
                if not name and act_data:
                    # Fallback: try top-level playerName or name field
                    name = act_data.get('playerName', '') or act_data.get('name', '')
                name = name or f'Rider {rank}'
                weight_grams = profile.get('weightInGrams', 0) or profile.get('weight', 0) or 0
                weight_kg = round(weight_grams / 1000, 1) if weight_grams else 75.0
                player_id = profile.get('id') or (act_data.get('profileId') or act_data.get('playerId') if act_data else None)

                start_date = act_data.get('startDate') if act_data else None
                if first_start_time is None and start_date:
                    first_start_time = start_date

                file_url = act_data.get('fitnessData', {}).get('fullDataUrl', '') or act_data.get('fitnessData', {}).get('smallDataUrl', '') if act_data else ''
                file_id = file_url.split('/file/')[-1] if file_url else None

                np_value = calculate_normalized_power(df['power_watts']) if len(df) > 0 else None

                summary_data.append({
                    'rank': rank,
                    'name': name,
                    'activity_id': act_id,
                    'weight_kg': weight_kg,
                    'player_id': int(player_id) if player_id else None,
                    'file_id': file_id,
                    'activity_start_time': start_date,
                    'status': 'SUCCESS',
                    'duration_sec': df['time_sec'].max() if len(df) > 0 else 0,
                    'avg_power': round(df['power_watts'].mean(), 1) if len(df) > 0 else 0,
                    'normalized_power': np_value,
                    'max_power': df['power_watts'].max() if len(df) > 0 else 0,
                    'avg_hr': round(df['hr_bpm'].mean(), 1) if len(df) > 0 else 0,
                    'data_points': len(df),
                })

            success_count = sum(s['status'] == 'SUCCESS' for s in summary_data)
            if not success_count:
                q.put({'error': 'No accessible ride telemetry could be fetched.'})
                return

            # Save summary CSV
            summary_df = _race_summary_dataframe(summary_data)
            summary_df.to_csv(str(summary_path), index=False)

            # Save metadata — use first start time and detected route
            meta = {
                'race_name': 'Ride Comparison',
                'event_id': None,
                'event_subgroup_id': None,
                'source_activity_id': activity_ids[0],
                'race_start_time': first_start_time,
                'activity_start_time': first_start_time,
                'route_id': route_id,
                'is_ride_compare': True,
            }
            with open(str(output_dir / 'race_meta.json'), 'w') as f:
                json.dump(meta, f)

            # Disambiguate names: if the same name appears multiple times,
            # append the activity date or a counter
            name_counts = {}
            for s in summary_data:
                n = s['name']
                name_counts[n] = name_counts.get(n, 0) + 1

            dup_counters = {}
            used_suffixes = {}  # name -> set of suffixes already used
            for s in summary_data:
                n = s['name']
                if name_counts[n] > 1:
                    if n not in used_suffixes:
                        used_suffixes[n] = set()
                    # Prefer using activity date for disambiguation
                    suffix = None
                    start = s.get('activity_start_time')
                    if start:
                        try:
                            dt = datetime.fromisoformat(start.replace('Z', '+00:00').replace('+0000', '+00:00'))
                            date_suffix = dt.strftime('%Y-%m-%d')
                            if date_suffix not in used_suffixes[n]:
                                suffix = date_suffix
                            else:
                                # Same date: add time
                                suffix = dt.strftime('%Y-%m-%d %H:%M')
                        except Exception:
                            pass
                    if suffix is None or suffix in used_suffixes[n]:
                        dup_counters[n] = dup_counters.get(n, 0) + 1
                        suffix = f'#{dup_counters[n]}'
                    used_suffixes[n].add(suffix)
                    s['name'] = f"{n} ({suffix})"

            # Re-save summary with disambiguated names
            summary_df = _race_summary_dataframe(summary_data)
            summary_df.to_csv(str(summary_path), index=False)

            # Clear cleaned cache so it picks up disambiguated names
            _race_data_cache.pop(compare_id, None)

            skipped = len(summary_data) - success_count
            q.put({'success': True, 'race_id': compare_id,
                   'message': f'Loaded: {success_count} rides for comparison'
                              + (f'; {skipped} unavailable.' if skipped else '')})
        except Exception as e:
            logger.exception("Error in ride_compare fetch")
            q.put({'error': str(e)})
        finally:
            q.put(None)

    thread = threading.Thread(target=run_fetch, daemon=True)
    thread.start()

    def event_stream():
        while True:
            msg = q.get()
            if msg is None:
                break
            yield f"data: {json.dumps(msg)}\n\n"

    return Response(event_stream(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


# ---------------------------------------------------------------------------
# Race Replay API Routes
# ---------------------------------------------------------------------------

# In-memory cache of loaded race data (keyed by race_id)
_race_data_cache = {}

# Reference bike every rider is normalised to for the race-efficiency table:
# a fully-upgraded (level 5) Specialized Tarmac SL9 with Princeton Wake wheels.
_EFFICIENCY_FRAME_ID = 'SpecializedTarmacSL92026'
_EFFICIENCY_WHEEL_ID = 'princetoncarbonworkswake6560'
_EFFICIENCY_UPGRADE_LEVEL = 5
_DEFAULT_HEIGHT_CM = 175.0
_EFFICIENCY_PACING_CHUNK_M = 100.0
_EFFICIENCY_PACING_BISECTION_ITERATIONS = 12
_efficiency_setup = None
_event_rules_cache = {}


def _get_efficiency_setup():
    """The shared Tarmac SL9 + Princeton Wake setup used for efficiency stats."""
    global _efficiency_setup
    if _efficiency_setup is None:
        _efficiency_setup = get_bike_stats(
            _EFFICIENCY_FRAME_ID, _EFFICIENCY_WHEEL_ID, _EFFICIENCY_UPGRADE_LEVEL
        )
    return _efficiency_setup


def _compute_rider_efficiency(df, weight_kg, height_cm, route=None, equipment=None):
    """Per-rider power, NP, effective draft and aero-drag reduction.

    Event overrides take precedence over the shared reference bike.
    Draft is estimated from recorded power/speed without clipping.
    """
    stats = {
        'avg_power': None,
        'normalized_power': None,
        'no_draft_plan_time_sec': None,
        'avg_draft_watts': None,
        'aero_reduction_pct': None,
        'draft_watts': [],
    }
    if 'power_watts' not in df.columns or df['power_watts'].notna().sum() == 0:
        return stats

    power = df['power_watts'].to_numpy(dtype=float)
    stats['avg_power'] = float(np.nanmean(power))
    time_sec = df['time_sec'].to_numpy(dtype=float) if 'time_sec' in df.columns else None
    stats['normalized_power'] = calculate_normalized_power(power, time_sec)

    setup = equipment.setup if equipment else _get_efficiency_setup()
    if setup is not None:
        if equipment and equipment.crr is not None:
            df = df.assign(crr=equipment.crr)
            if route is not None:
                route = replace(route, surfaces=None)
        height_m = (height_cm or _DEFAULT_HEIGHT_CM) / 100.0
        if route is not None and stats['normalized_power'] > 0:
            try:
                plan = plan_tt_pacing(
                    route=route,
                    rider_weight_kg=weight_kg,
                    rider_height_m=height_m,
                    bike_weight_kg=setup.weight_kg,
                    cda=rider_cda(height_m, weight_kg) + setup.cda_bias,
                    power_target_w=stats['normalized_power'],
                    crr_reduction=setup.crr_reduction,
                    crr=equipment.crr if equipment and equipment.crr is not None else 0.004,
                    max_chunk_m=_EFFICIENCY_PACING_CHUNK_M,
                    bisection_iterations=_EFFICIENCY_PACING_BISECTION_ITERATIONS,
                )
                stats['no_draft_plan_time_sec'] = plan.total_time_seconds
            except (ValueError, ZeroDivisionError) as exc:
                logger.warning("Could not calculate no-draft pacing time: %s", exc)
        frontal_area = frontal_area_from_rider(height_m, weight_kg)
        eff = estimate_draft_efficiency(df, weight_kg, setup, frontal_area)
        if eff is not None:
            stats['avg_draft_watts'] = eff['avg_draft_watts']
            stats['aero_reduction_pct'] = eff['aero_reduction_pct']
            stats['draft_watts'] = [
                float(value) if np.isfinite(value) else None
                for value in eff['draft_watts']
            ]
    return stats


def _race_equipment_profiles(race_id):
    """Read subgroup overrides, enriching legacy metadata once from the public event API."""
    reference = _get_efficiency_setup()
    if reference is None:
        raise ValueError('Reference bike configuration unavailable')
    root = Path('race_data')
    manifest_path = root / race_id / 'event_manifest.json'
    if race_id.startswith('race_event_') and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        ids = [group['race_id'] for group in manifest.get('subgroups', [])]
        parent_id = manifest.get('event_id')
    else:
        ids, parent_id = [race_id], None
    profiles = {race_id: ReplayEquipment(reference)}
    warnings = []
    events = {}
    for subgroup_race_id in ids:
        path = root / subgroup_race_id / 'race_meta.json'
        if not path.exists():
            profiles[subgroup_race_id] = ReplayEquipment(reference)
            continue
        meta = json.loads(path.read_text(encoding='utf-8'))
        event_id = meta.get('event_id') or parent_id
        if 'event_tags' not in meta and event_id:
            if event_id not in events:
                try:
                    response = requests.get(
                        f'https://us-or-rly101.zwift.com/api/public/events/{event_id}', timeout=10,
                    )
                    response.raise_for_status()
                    event = response.json()
                    if not isinstance(event, dict) or str(event.get('id')) != str(event_id):
                        raise ValueError('Invalid event settings response')
                    events[event_id] = event
                except (requests.RequestException, ValueError) as error:
                    message = f'Event equipment settings unavailable for {event_id}; using reference bike: {error}'
                    logger.warning(message)
                    warnings.append(message)
                    events[event_id] = None
            event = events[event_id]
            if event is not None:
                subgroup = next((item for item in event.get('eventSubgroups', [])
                                 if str(item.get('id')) == str(meta.get('event_subgroup_id'))), {})
                meta.update(event_tags=event.get('tags') or [], subgroup_tags=subgroup.get('tags') or [])
                if 'rules_set' not in meta:
                    meta['rules_set'] = subgroup.get('rulesSet') or event.get('rulesSet') or []
                try:
                    path.write_text(json.dumps(meta), encoding='utf-8')
                except OSError as error:
                    message = f'Could not persist event equipment settings for {subgroup_race_id}: {error}'
                    logger.warning(message)
                    warnings.append(message)
        tags = [*(meta.get('event_tags') or []), *(meta.get('subgroup_tags') or [])]
        profiles[subgroup_race_id] = resolve_event_equipment(tags, reference)
    return profiles, warnings


def _rider_equipment(profiles, race_id, rank):
    timing = _race_data_cache.get(race_id + '_subgroup_timing', {}).get(int(rank), {})
    return profiles.get(timing.get('race_id', race_id), profiles[race_id])


def _race_rules(race_id):
    """Load persisted event rules, falling back to Zwift's public event API."""
    if race_id in _event_rules_cache:
        return _event_rules_cache[race_id]

    race_root = Path('race_data')
    meta_paths = []
    event_id = None
    if race_id.startswith('race_event_'):
        manifest_path = race_root / race_id / 'event_manifest.json'
        if manifest_path.exists():
            with open(manifest_path) as f:
                manifest = json.load(f)
            event_id = manifest.get('event_id')
            meta_paths = [
                race_root / subgroup['race_id'] / 'race_meta.json'
                for subgroup in manifest.get('subgroups', [])
            ]
    else:
        meta_paths = [race_root / race_id / 'race_meta.json']

    rules = set()
    subgroup_id = None
    for meta_path in meta_paths:
        if not meta_path.exists():
            continue
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            event_id = event_id or meta.get('event_id')
            subgroup_id = subgroup_id or meta.get('event_subgroup_id')
            rules.update(meta.get('rules_set') or [])
        except (OSError, ValueError, TypeError):
            continue

    if not rules and event_id:
        try:
            response = requests.get(
                f'https://us-or-rly101.zwift.com/api/public/events/{event_id}',
                timeout=10,
            )
            if response.status_code == 200:
                event = response.json()
                rules.update(event.get('rulesSet') or [])
                if subgroup_id:
                    subgroup = next((
                        item for item in event.get('eventSubgroups', [])
                        if item.get('id') == subgroup_id
                    ), None)
                    if subgroup:
                        rules.update(subgroup.get('rulesSet') or [])
        except (requests.RequestException, ValueError, TypeError):
            logger.warning("Could not load public event rules for %s", event_id)

    _event_rules_cache[race_id] = frozenset(rules)
    return _event_rules_cache[race_id]


@app.route('/api/race/resolve')
def api_race_resolve():
    """Resolve a Zwift activity ID to a cached race_id without authentication.

    Scans local race_data directories (and event manifests) for a matching
    activity ID so that cached races can be loaded without Zwift API access.
    """
    from shared.data_fetcher import extract_activity_id
    raw = request.args.get('activity_id', '').strip()
    if not raw:
        return jsonify({'error': 'activity_id required'}), 400
    activity_id = extract_activity_id(raw)
    all_subgroups = request.args.get('all_subgroups', '').lower() in ('1', 'true')

    race_data_dir = Path('race_data')
    if not race_data_dir.exists():
        return jsonify({'found': False})

    # Scan subgroup directories for a matching activity ID
    matched_subgroup = None
    for d in race_data_dir.iterdir():
        if not d.is_dir() or not d.name.startswith('race_data_'):
            continue
        # Check race_meta.json source_activity_id
        meta_file = d / 'race_meta.json'
        if meta_file.exists():
            try:
                with open(meta_file) as f:
                    meta = json.load(f)
                if str(meta.get('source_activity_id')) == activity_id:
                    matched_subgroup = d.name
                    break
            except Exception:
                pass
        # Check summary CSV for rider activity IDs
        summary_file = d / 'complete_race_summary.csv'
        if summary_file.exists():
            try:
                with open(summary_file) as f:
                    header = f.readline()
                    if 'activity_id' in header:
                        for line in f:
                            if activity_id in line:
                                matched_subgroup = d.name
                                break
                if matched_subgroup:
                    break
            except Exception:
                pass

    if not matched_subgroup:
        return jsonify({'found': False})

    # If all_subgroups requested, find the parent event manifest
    if all_subgroups:
        for d in race_data_dir.iterdir():
            if not d.is_dir() or not d.name.startswith('race_event_'):
                continue
            manifest_file = d / 'event_manifest.json'
            if manifest_file.exists():
                try:
                    with open(manifest_file) as f:
                        manifest = json.load(f)
                    sg_ids = [sg['race_id'] for sg in manifest.get('subgroups', [])]
                    if matched_subgroup in sg_ids:
                        return jsonify({'found': True, 'race_id': d.name})
                except Exception:
                    pass

    # Return the single subgroup race_id
    return jsonify({'found': True, 'race_id': matched_subgroup})


@app.route('/api/race/fetch_stream')
def api_race_fetch_stream():
    """SSE endpoint — streams progress while fetching race data."""
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    activity_url_or_id = request.args.get('activity_id', '').strip()
    if not activity_url_or_id:
        def err_gen():
            yield f"data: {json.dumps({'error': 'activity_id required'})}\n\n"
        return Response(err_gen(), mimetype='text/event-stream')

    force_refresh = request.args.get('force_refresh', '').lower() in ('1', 'true')
    all_subgroups = request.args.get('all_subgroups', '').lower() in ('1', 'true')

    # Use a queue to bridge the progress_callback (in a thread) to the SSE generator
    q = queue.Queue()

    def run_fetch():
        try:
            race_data_dir = Path('race_data')
            race_data_dir.mkdir(exist_ok=True)

            def on_progress(current, total, name, type="rider"):
                logger.info("  [%d/%d] Fetching %s...", current, total, name)
                q.put({'progress': True, 'current': current, 'total': total, 'name': name, 'type': type})

            if all_subgroups:
                from shared.data_fetcher import fetch_all_subgroups_from_activity
                results, event_id, race_name, error = fetch_all_subgroups_from_activity(
                    activity_url_or_id, headers,
                    output_base_dir=str(race_data_dir),
                    progress_callback=on_progress,
                    force_refresh=force_refresh
                )
                if error:
                    q.put({'error': error})
                else:
                    race_id = f"race_event_{event_id}"
                    # Save a manifest that lists all subgroup dirs + labels
                    manifest = {
                        'event_id': event_id,
                        'race_name': race_name,
                        'subgroups': [
                            {'race_id': Path(d).name, 'label': label, 'subgroup_id': sg_id}
                            for d, label, sg_id in results
                        ],
                    }
                    manifest_dir = race_data_dir / race_id
                    manifest_dir.mkdir(exist_ok=True)
                    with open(manifest_dir / 'event_manifest.json', 'w') as f:
                        json.dump(manifest, f)

                    total_riders = sum(1 for d, _, _ in results if (Path(d) / 'complete_race_summary.csv').exists())
                    _race_data_cache.pop(race_id, None)
                    _race_list_cache = None
                    q.put({
                        'success': True,
                        'race_id': race_id,
                        'message': f"Loaded: {race_name} — {len(results)} categories",
                    })
            else:
                output_dir, message = fetch_race_from_activity(
                    activity_url_or_id, headers,
                    output_base_dir=str(race_data_dir),
                    progress_callback=on_progress,
                    force_refresh=force_refresh
                )

                if not output_dir:
                    q.put({'error': message})
                else:
                    race_id = Path(output_dir).name
                    # Clear in-memory cleaned data cache so it gets regenerated
                    _race_data_cache.pop(race_id, None)
                    # Invalidate race list cache so the new race appears immediately
                    _race_list_cache = None
                    q.put({'success': True, 'race_id': race_id, 'message': message})
        except Exception as e:
            logger.exception("Error in fetch_stream background thread")
            q.put({'error': str(e)})
        finally:
            q.put(None)  # sentinel: stream done

    thread = threading.Thread(target=run_fetch, daemon=True)
    thread.start()

    def event_stream():
        while True:
            msg = q.get()
            if msg is None:
                break
            yield f"data: {json.dumps(msg)}\n\n"

    return Response(event_stream(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


_race_list_cache = None
_race_list_cache_time = 0
_RACE_LIST_TTL = 120  # seconds

@app.route('/api/race/list')
def api_race_list():
    """List available race data directories (local + blob storage).

    Results are cached in memory for up to 120 seconds to avoid
    re-reading CSV files and querying blob storage on every request.
    """
    global _race_list_cache, _race_list_cache_time
    now = time.time()
    if _race_list_cache is not None and (now - _race_list_cache_time) < _RACE_LIST_TTL:
        return jsonify({'races': _race_list_cache})

    race_dirs = []
    seen_ids = set()
    race_data_dir = Path('race_data')
    if race_data_dir.exists():
        for d in sorted(race_data_dir.iterdir(), reverse=True):
            if d.is_dir() and d.name.startswith('race_data_'):
                summary_file = d / 'complete_race_summary.csv'
                meta_file = d / 'race_meta.json'
                info = {
                    'race_id': d.name,
                    'has_summary': summary_file.exists(),
                    'race_name': None,
                }
                # Load race name from metadata
                if meta_file.exists():
                    try:
                        with open(meta_file) as f:
                            meta = json.load(f)
                            info['race_name'] = meta.get('race_name')
                    except Exception:
                        pass
                if summary_file.exists():
                    try:
                        # Count lines directly — much faster than reading full CSV with pandas
                        with open(summary_file) as f:
                            rider_count = sum(1 for _ in f) - 1  # subtract header
                        info['rider_count'] = max(rider_count, 0)
                    except Exception:
                        pass
                race_dirs.append(info)
                seen_ids.add(d.name)

    # Merge in any races only in blob storage
    for blob_info in blob_storage.list_races():
        if blob_info['race_id'] not in seen_ids:
            race_dirs.append({
                'race_id': blob_info['race_id'],
                'has_summary': True,
                'race_name': blob_info.get('race_name'),
            })

    _race_list_cache = race_dirs
    _race_list_cache_time = now
    return jsonify({'races': race_dirs})


@app.route('/api/race/load', methods=['POST'])
def api_race_load():
    """Load/clean a race data directory and return metadata."""
    data = request.json
    race_id = data.get('race_id')
    if not race_id:
        return jsonify({'error': 'race_id required'}), 400

    # Saved replays remain available offline; authenticated loads refresh the
    # roster unless fetch_stream has just refreshed it in the same UI cycle.
    headers = get_headers(required=False)
    if headers and data.get('refresh_participants', True):
        is_event = race_id.startswith('race_event_')
        meta_name = 'event_manifest.json' if is_event else 'race_meta.json'
        meta_path = Path('race_data') / race_id / meta_name
        if not meta_path.exists() and blob_storage.race_exists_in_blob(race_id):
            blob_storage.download_race_dir(race_id, meta_path.parent)
        if is_event and meta_path.exists():
            with open(meta_path) as f:
                manifest = json.load(f)
            subgroups = manifest.get('subgroups', [])
            if subgroups:
                meta_path = Path('race_data') / subgroups[0]['race_id'] / 'race_meta.json'
                if not meta_path.exists():
                    blob_storage.download_race_dir(subgroups[0]['race_id'], meta_path.parent)
        if not meta_path.exists():
            return jsonify({'error': 'Race metadata not found; fetch the race using an activity ID.'}), 404
        with open(meta_path) as f:
            meta = json.load(f)
        source_activity_id = meta.get('source_activity_id')
        if not source_activity_id:
            return jsonify({'error': 'Source activity missing; fetch the race using an activity ID.'}), 400
        if is_event:
            from shared.data_fetcher import fetch_all_subgroups_from_activity
            results, event_id, race_name, error = fetch_all_subgroups_from_activity(
                source_activity_id, headers, output_base_dir='race_data',
            )
            if error:
                return jsonify({'error': error}), 502
            manifest = {
                'event_id': event_id, 'race_name': race_name,
                'subgroups': [
                    {'race_id': Path(d).name, 'label': label, 'subgroup_id': sg_id}
                    for d, label, sg_id in results
                ],
            }
            with open(Path('race_data') / race_id / 'event_manifest.json', 'w') as f:
                json.dump(manifest, f)
        else:
            output_dir, message = fetch_race_from_activity(
                source_activity_id, headers, output_base_dir='race_data',
                event_subgroup_id=meta.get('event_subgroup_id'),
            )
            if not output_dir:
                return jsonify({'error': message}), 502
        _race_data_cache.pop(race_id, None)

    # Multi-subgroup event (race_event_XXXX) — load each subgroup and merge
    if race_id.startswith('race_event_'):
        return _load_multi_subgroup_race(race_id)

    data_path = Path('race_data') / race_id
    if not data_path.exists():
        # Try downloading from blob storage
        if blob_storage.race_exists_in_blob(race_id):
            data_path.parent.mkdir(exist_ok=True)
            data_path.mkdir(parents=True, exist_ok=True)
            blob_storage.download_race_dir(race_id, data_path)
    if not data_path.exists():
        return jsonify({'error': f'Race data not found: {race_id}'}), 404

    try:
        from race_replay.data_cleaner import clean_race_data
        race_data = clean_race_data(data_path, cache=True)
        _race_data_cache[race_id] = race_data

        # Upload cleaned cache to blob so it persists across deploys
        blob_storage.upload_race_dir(race_id, data_path)

        return jsonify({
            'success': True,
            'race_id': race_id,
            'route_name': race_data.route_name or 'Unknown',
            'route_slug': race_data.route_slug,
            'route_geometry_source': race_data.route_geometry_source,
            'finish_line_km': round(float(race_data.finish_line_km), 3),
            'rider_count': len(race_data.riders),
            'min_time': int(race_data.min_time),
            'max_time': int(race_data.max_time),
            'riders': [
                {
                    'rank': int(r.rank),
                    'name': r.name,
                    'team': r.team,
                    'finish_time_sec': float(r.finish_time_sec) if r.finish_time_sec is not None else None,
                }
                for r in race_data.riders
            ]
        })
    except Exception as e:
        logger.exception("Error loading race")
        return jsonify({'error': str(e)}), 500


def _load_multi_subgroup_race(race_id):
    """Load and merge multiple subgroups for a combined event view."""
    manifest_path = Path('race_data') / race_id / 'event_manifest.json'
    if not manifest_path.exists():
        return jsonify({'error': f'Event manifest not found: {race_id}'}), 404

    with open(manifest_path) as f:
        manifest = json.load(f)

    from race_replay.data_cleaner import (
        clean_race_data,
        align_riders_to_elevation_profile,
        CleanedRaceData,
        RiderData,
    )

    # A subgroup's cleaned clock is relative to that subgroup's own gun.
    # Anchor all subgroup clocks to the earliest official start so chase races
    # retain their real handicaps in the combined replay.
    subgroup_timing = {}
    valid_starts = []
    for sg_info in manifest['subgroups']:
        sg_race_id = sg_info['race_id']
        start_time = None
        meta_path = Path('race_data') / sg_race_id / 'race_meta.json'
        if meta_path.exists():
            try:
                with open(meta_path) as meta_file:
                    start_time = json.load(meta_file).get('race_start_time')
            except (OSError, TypeError, ValueError):
                pass
        start_dt = _parse_zwift_datetime(start_time)
        subgroup_timing[sg_race_id] = {
            'race_id': sg_race_id,
            'label': sg_info.get('label'),
            'subgroup_id': sg_info.get('subgroup_id'),
            'start_time': start_time,
            'start_dt': start_dt,
            'offset_seconds': 0.0,
        }
        if start_dt is not None:
            valid_starts.append(start_dt)

    if valid_starts:
        event_start_dt = min(valid_starts)
        for timing in subgroup_timing.values():
            if timing['start_dt'] is not None:
                timing['offset_seconds'] = (
                    timing['start_dt'] - event_start_dt
                ).total_seconds()

    # Clean each subgroup and collect riders with category labels
    all_riders = []
    merged_route_name = None
    merged_route_slug = None
    merged_finish = 0
    merged_min_time = float('inf')
    merged_max_time = float('-inf')
    merged_elevation = None
    merged_world = None
    merged_route_geometry_source = None
    merged_route_latlng = None
    base_rank = 0

    for sg_info in manifest['subgroups']:
        sg_race_id = sg_info['race_id']
        label = sg_info['label']
        sg_path = Path('race_data') / sg_race_id
        timing = subgroup_timing[sg_race_id]

        if not sg_path.exists():
            if blob_storage.race_exists_in_blob(sg_race_id):
                sg_path.mkdir(parents=True, exist_ok=True)
                blob_storage.download_race_dir(sg_race_id, sg_path)
        if not sg_path.exists():
            logger.warning("Subgroup data not found: %s", sg_race_id)
            continue

        try:
            sg_data = clean_race_data(sg_path, cache=True)
        except Exception as e:
            logger.warning("Could not clean subgroup %s: %s", sg_race_id, e)
            continue

        # Use the first subgroup's route as the reference
        if merged_route_name is None:
            merged_route_name = sg_data.route_name
            merged_route_slug = sg_data.route_slug
            merged_elevation = sg_data.elevation_profile
            merged_world = sg_data.world
            merged_route_geometry_source = sg_data.route_geometry_source
            merged_route_latlng = sg_data.route_latlng
        else:
            align_riders_to_elevation_profile(
                sg_data.riders, merged_elevation
            )

        start_offset = timing['offset_seconds']
        if start_offset:
            for rider in sg_data.riders:
                rider.data = rider.data.copy()
                rider.data.index = rider.data.index + start_offset
                if rider.finish_time_sec is not None:
                    rider.finish_time_sec += start_offset
            sg_data.min_time += start_offset
            sg_data.max_time += start_offset

        merged_finish = max(merged_finish, sg_data.finish_line_km)
        merged_min_time = min(merged_min_time, sg_data.min_time)
        merged_max_time = max(merged_max_time, sg_data.max_time)

        # Re-number ranks globally so they don't collide across categories
        for r in sg_data.riders:
            all_riders.append((r, label, base_rank + r.rank, timing))
        if sg_data.riders:
            base_rank += max(r.rank for r in sg_data.riders)

    if not all_riders:
        return jsonify({'error': 'No rider data found across subgroups'}), 404

    if valid_starts:
        merged_min_time = max(0.0, merged_min_time)

    # Resolve source_activity_id from subgroup metadata
    merged_source_activity_id = None
    for sg_info in manifest['subgroups']:
        sg_meta_path = Path('race_data') / sg_info['race_id'] / 'race_meta.json'
        if sg_meta_path.exists():
            with open(sg_meta_path) as mf:
                sg_meta = json.load(mf)
            if sg_meta.get('source_activity_id'):
                merged_source_activity_id = str(sg_meta['source_activity_id'])
                break

    # Build a merged CleanedRaceData and cache it
    merged_riders = []
    for r, label, new_rank, timing in all_riders:
        merged_riders.append(RiderData(
            rank=new_rank,
            activity_id=r.activity_id,
            name=r.name,
            team=r.team,
            data=r.data,
            finish_time_sec=r.finish_time_sec,
            weight_kg=r.weight_kg,
            height_cm=r.height_cm,
            player_id=r.player_id,
            activity_start_time=r.activity_start_time,
            ttt_time_offset=r.ttt_time_offset,
            segment_distance_anomaly=r.segment_distance_anomaly,
            alignment_warning=r.alignment_warning,
        ))

    merged = CleanedRaceData(
        race_id=race_id,
        route_name=merged_route_name,
        finish_line_km=merged_finish,
        riders=merged_riders,
        elevation_profile=merged_elevation,
        min_time=merged_min_time,
        max_time=merged_max_time,
        source_activity_id=merged_source_activity_id,
        route_slug=merged_route_slug,
        world=merged_world,
        route_geometry_source=merged_route_geometry_source,
        route_latlng=merged_route_latlng,
    )
    _race_data_cache[race_id] = merged

    # Also store the category mapping for use in api_race_data
    _race_data_cache[race_id + '_categories'] = {
        new_rank: label for _, label, new_rank, _ in all_riders
    }
    _race_data_cache[race_id + '_subgroup_timing'] = {
        new_rank: {
            key: value for key, value in timing.items() if key != 'start_dt'
        }
        for _, _, new_rank, timing in all_riders
    }
    _race_data_cache[race_id + '_start_groups'] = [
        {
            key: value for key, value in timing.items() if key != 'start_dt'
        }
        for timing in subgroup_timing.values()
        if timing['start_dt'] is not None
    ]

    return jsonify({
        'success': True,
        'race_id': race_id,
        'route_name': merged.route_name or 'Unknown',
        'route_slug': merged.route_slug,
        'finish_line_km': round(float(merged.finish_line_km), 3),
        'rider_count': len(merged.riders),
        'min_time': int(merged.min_time),
        'max_time': int(merged.max_time),
        'riders': [
            {
                'rank': int(r.rank),
                'name': r.name,
                'team': r.team,
                'finish_time_sec': float(r.finish_time_sec) if r.finish_time_sec is not None else None,
                'category': _race_data_cache[race_id + '_categories'].get(int(r.rank)),
            }
            for r in merged.riders
        ],
    })


def _get_race_data(race_id):
    """Cleaned race data from memory, disk or blob storage.

    Returns ``(race_data, None)`` or ``(None, (json_response, status))``.
    """
    if race_id not in _race_data_cache:
        data_path = Path('race_data') / race_id
        if not data_path.exists():
            # Try downloading from blob storage
            if blob_storage.race_exists_in_blob(race_id):
                data_path.parent.mkdir(exist_ok=True)
                data_path.mkdir(parents=True, exist_ok=True)
                blob_storage.download_race_dir(race_id, data_path)
        if not data_path.exists():
            return None, (jsonify({'error': f'Race data not found: {race_id}'}), 404)
        try:
            from race_replay.data_cleaner import clean_race_data
            _race_data_cache[race_id] = clean_race_data(data_path, cache=True)
        except Exception as e:
            return None, (jsonify({'error': str(e)}), 500)
    return _race_data_cache[race_id], None


@app.route('/api/race/data/<race_id>')
def api_race_data(race_id):
    """Get full cleaned race data (all riders, all timestamps) as JSON."""
    _, err = _get_race_data(race_id)
    if err:
        return err

    try:
        return _build_race_data_response(race_id)
    except Exception as e:
        logger.exception("Error building race data response for %s", race_id)
        return jsonify({'error': str(e)}), 500


def _build_race_data_response(race_id):
    race_data = _race_data_cache[race_id]
    equipment_profiles, physics_warnings = _race_equipment_profiles(race_id)
    no_drafting = 'NO_DRAFTING' in _race_rules(race_id)

    # Detect world if not already set (e.g. older cached data)
    world = race_data.world
    if not world and race_data.riders:
        ref = max(race_data.riders, key=lambda r: len(r.data))
        df0 = ref.data.reset_index()
        if 'lat' in df0.columns and 'lng' in df0.columns:
            mid = len(df0) // 2
            from race_replay.data_cleaner import detect_world_from_coords
            world = detect_world_from_coords(float(df0['lat'].iloc[mid]), float(df0['lng'].iloc[mid]))

    # Build elevation profile
    elev = race_data.elevation_profile
    elevation_profile = {
        'distance_km': elev['distance_km'].tolist(),
        'altitude_m': elev['altitude_m'].tolist(),
    }

    # Load race metadata (start time, event IDs) — needed for late joiner detection
    race_start_time = None
    race_name = None
    event_id = None
    event_subgroup_id = None
    start_groups = _race_data_cache.get(race_id + '_start_groups', [])
    subgroup_timing = _race_data_cache.get(race_id + '_subgroup_timing', {})
    race_path = Path('race_data') / race_id
    meta_path = race_path / 'race_meta.json'
    manifest_path = race_path / 'event_manifest.json'
    if race_id.startswith('race_event_') and manifest_path.exists():
        try:
            with open(manifest_path) as f:
                manifest = json.load(f)
            event_id = manifest.get('event_id')
            race_name = manifest.get('race_name')
            if start_groups:
                first_group = min(
                    start_groups, key=lambda group: group['offset_seconds']
                )
                race_start_time = first_group.get('start_time')
        except Exception:
            pass
    elif meta_path.exists():
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            race_name = meta.get('race_name')
            race_start_time = meta.get('race_start_time')
            event_id = meta.get('event_id')
            event_subgroup_id = meta.get('event_subgroup_id')
        except Exception:
            pass

    # Build rider data — each rider's full time series
    riders = []
    def safe_list(series):
        """Convert pandas Series to list, replacing NaN with None for valid JSON."""
        return [None if pd.isna(v) else v for v in series]

    # Detect late joiners by comparing each rider's activity start time against
    # the official race start time.  A grace period absorbs riders who simply
    # began recording / crossed the start banner shortly after the gun.
    from race_replay.data_cleaner import LATE_JOINER_GRACE_SEC
    race_start_dt = _parse_zwift_datetime(race_start_time)

    # Category mapping (populated by multi-subgroup load)
    cat_map = _race_data_cache.get(race_id + '_categories', {})

    pacing_route = None
    if race_data.route_name:
        try:
            base_route = load_route_profile(
                race_data.route_slug or '', race_data.route_name, world=world
            )
            pacing_laps = 1
            if race_data.finish_line_km > base_route.total_distance_km:
                target_distance_m = race_data.finish_line_km * 1000.0
                candidate_routes = [
                    (laps, load_route_profile(
                        race_data.route_slug or '', race_data.route_name,
                        world=world, laps=laps
                    ))
                    for laps in range(2, 21)
                ]
                pacing_laps, pacing_route = min(
                    candidate_routes,
                    key=lambda item: abs(item[1].distance_m[-1] - target_distance_m),
                )
                if abs(pacing_route.distance_m[-1] - target_distance_m) > 500:
                    pacing_laps = 1
                    pacing_route = base_route
            else:
                pacing_route = base_route
            if pacing_laps > 1:
                logger.info(
                    "Using %d laps for race-efficiency pacing (%.3f km)",
                    pacing_laps, pacing_route.total_distance_km,
                )
        except ValueError as exc:
            logger.warning("Could not load pacing profile for %s: %s", race_data.route_name, exc)

    for i, r in enumerate(race_data.riders):
        df = r.data.reset_index()  # time_sec is the index
        rider_timing = subgroup_timing.get(int(r.rank), {})
        rider_race_start_dt = _parse_zwift_datetime(
            rider_timing.get('start_time')
        ) or race_start_dt

        # Late joiner: activity started more than the grace period after the gun
        is_late_joiner = False
        if rider_race_start_dt and r.activity_start_time:
            rider_start_dt = _parse_zwift_datetime(r.activity_start_time)
            if rider_start_dt is not None:
                delay_sec = (rider_start_dt - rider_race_start_dt).total_seconds()
                is_late_joiner = delay_sec > LATE_JOINER_GRACE_SEC
        rider_json = {
            'rank': int(r.rank),
            'name': r.name,
            'team': r.team,
            'category': cat_map.get(int(r.rank)),
            'activity_id': str(r.activity_id),
            'player_id': int(r.player_id) if r.player_id else None,
            'zwift_id': str(r.player_id) if r.player_id else None,
            'weight_kg': float(r.weight_kg),
            'height_cm': float(r.height_cm) if r.height_cm is not None else None,
            'is_late_joiner': is_late_joiner,
            'start_offset_sec': round(float(rider_timing.get('offset_seconds', 0.0)), 1),
            'finish_time_sec': float(r.finish_time_sec) if r.finish_time_sec is not None else None,
            'ttt_time_offset': round(float(r.ttt_time_offset), 1) if r.ttt_time_offset is not None else None,
            'segment_distance_anomaly': bool(r.segment_distance_anomaly),
            'alignment_warning': r.alignment_warning,
            'time_sec': df['time_sec'].tolist(),
            'distance_km': safe_list(df['distance_km']),
            'altitude_m': safe_list(df['altitude_m']) if 'altitude_m' in df.columns else [],
            'speed_kmh': safe_list(df['speed_kmh']) if 'speed_kmh' in df.columns else [],
            'power_watts': safe_list(df['power_watts']) if 'power_watts' in df.columns else [],
            'hr_bpm': safe_list(df['hr_bpm']) if 'hr_bpm' in df.columns else [],
            'lat': safe_list(df['lat']) if 'lat' in df.columns else [],
            'lng': safe_list(df['lng']) if 'lng' in df.columns else [],
        }
        rider_json['efficiency'] = _compute_rider_efficiency(
            df, float(r.weight_kg), r.height_cm, pacing_route,
            _rider_equipment(equipment_profiles, race_id, r.rank),
        )
        equipment = _rider_equipment(equipment_profiles, race_id, r.rank)
        rider_json['equipment_physics'] = {
            'assigned': equipment.assigned,
            'weight_kg': equipment.setup.weight_kg,
            'cda_bias': equipment.setup.cda_bias,
            'crr_override': equipment.crr,
            'upgrade_level': equipment.setup.upgrade_level,
        }
        riders.append(rider_json)

    # Build world map configuration
    map_config = None
    if world:
        from shared.world_config import get_world_map_config
        map_config = get_world_map_config(world)

    route_latlng = (
        race_data.route_latlng.tolist()
        if race_data.route_latlng is not None
        else None
    )

    # Collect dev warnings for localhost debugging
    dev_warnings = []
    if race_data.route_geometry_source == 'zwiftmap_strava':
        dev_warnings.append(
            f"Using ZwiftMap/Strava route geometry fallback: {race_data.route_slug}"
        )
    try:
        from shared.youtube_streams import get_api_key
        if not get_api_key():
            dev_warnings.append('YOUTUBE_API_KEY environment variable is not set')
    except Exception:
        dev_warnings.append('Could not check YouTube API key')

    from shared.route_lookup import MAP_TO_WORLD_ID
    course_id = MAP_TO_WORLD_ID.get(world) if world else None

    route_segments = []
    try:
        from race_replay.data_cleaner import build_replay_route_segments
        route_segments = build_replay_route_segments(race_data, world)
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("Could not load route segments for %s", race_id, exc_info=True)

    equipment_labels = {
        _rider_equipment(equipment_profiles, race_id, r.rank).label for r in race_data.riders
    } or {equipment_profiles[race_id].label}
    physics_label = (
        next(iter(equipment_labels)) if len(equipment_labels) == 1
        else 'Category-specific equipment stats; reference bike for unspecified fields'
    )
    return jsonify({
        'race_id': race_id,
        'equipment_physics': physics_label,
        'physics_warnings': physics_warnings,
        'race_name': race_name,
        'route_name': race_data.route_name,
        'route_slug': race_data.route_slug,
        'route_geometry_source': race_data.route_geometry_source,
        'world': world,
        'course_id': course_id,
        'source_activity_id': str(race_data.source_activity_id) if race_data.source_activity_id else None,
        'race_start_time': race_start_time,
        'start_groups': sorted(
            start_groups, key=lambda group: group['offset_seconds']
        ),
        'event_id': event_id,
        'event_subgroup_id': event_subgroup_id,
        'finish_line_km': float(race_data.finish_line_km),
        'no_drafting': no_drafting,
        'min_time': int(race_data.min_time),
        'max_time': int(race_data.max_time),
        'elevation_profile': elevation_profile,
        'riders': riders,
        'map_config': map_config,
        'route_latlng': route_latlng,
        'route_segments': route_segments,
        'dev_warnings': dev_warnings,
    })


def _race_telemetry_runs(frame, columns):
    """Keep missing samples and clock gaps from becoming complete efforts."""
    if frame.empty or not set(columns).issubset(frame.columns):
        return []
    valid = np.isfinite(frame[columns]).all(axis=1).to_numpy()
    times = frame['time_sec'].to_numpy(dtype=float)
    boundaries = np.r_[True, ~np.isclose(np.diff(times), 1.0)]
    boundaries[1:] |= ~valid[:-1]
    groups = np.cumsum(boundaries | ~valid)
    return [run for _, run in frame.loc[valid].groupby(groups[valid])]


@app.route('/api/race/comparisons/<race_id>')
def api_race_comparisons(race_id):
    """Race-only power curves and complete directional segment occurrences."""
    from race_replay.data_cleaner import build_replay_route_segments

    race, error = _get_race_data(race_id)
    if error:
        return error
    try:
        intervals = _build_power_intervals_seconds()
        segments = [
            dict(segment, id=str(index))
            for index, segment in enumerate(build_replay_route_segments(race, race.world))
            if segment['start_distance_km'] >= 0
            and segment['end_distance_km'] <= race.finish_line_km
        ]
        catalog = {}
        occurrences = {}
        for segment in segments:
            path = segment.get('latlng')
            if not path or len(path) < 2:
                continue
            key = segment['segment_id']
            if key not in catalog:
                catalog[key] = {
                    'segment_id': key, 'name': segment['name'], 'latlng': path,
                }
                occurrences[key] = []
            occurrences[key].append(segment)

        equipment_profiles, warnings = _race_equipment_profiles(race_id)
        if not segments:
            warnings.append('No complete timed segments are available for this race route.')
        elif len(catalog) == 0:
            warnings.append('Segment timing unavailable: route segment GPS geometry is missing.')
        timing = _race_data_cache.get(race_id + '_subgroup_timing', {})
        riders = []
        for rider in race.riders:
            equipment = _rider_equipment(equipment_profiles, race_id, rider.rank)
            setup = equipment.setup
            start = float(timing.get(int(rider.rank), {}).get('offset_seconds', 0))
            telemetry = rider.data.reset_index()
            if equipment.crr is not None:
                telemetry = telemetry.assign(crr=equipment.crr)
            frame = telemetry[telemetry['time_sec'] >= start]
            if rider.finish_time_sec is not None:
                frame = frame[frame['time_sec'] <= rider.finish_time_sec]
            peaks = {duration: None for duration in intervals}
            for run in _race_telemetry_runs(frame, ['time_sec', 'power_watts']):
                for duration, peak in _compute_peak_power_curve(run['power_watts'], intervals).items():
                    if peak is not None and (peaks[duration] is None or peak > peaks[duration]):
                        peaks[duration] = peak
            if all(value is None for value in peaks.values()):
                warnings.append(f'{rider.name}: no recorded race power samples.')

            rows = {}
            if catalog:
                runs = _race_telemetry_runs(telemetry, ['time_sec', 'lat', 'lng', 'distance_km'])
                if not any(len(run) >= 2 for run in runs):
                    warnings.append(f'{rider.name}: segment timing unavailable without complete GPS telemetry.')
                if setup is not None and (rider.height_cm is None or rider.weight_kg is None):
                    warnings.append(f'{rider.name}: draft unavailable without height and weight.')
                for run in runs:
                    for row in find_traversals(
                        run, list(catalog.values()), rider.weight_kg, rider.height_cm, setup,
                        # Replay riders are already aligned to a known course;
                        # use the replay cleaner's 50 m GPS sanity corridor.
                        max_lateral_m=50,
                    ):
                        if row['start_time_sec'] < start or (
                            rider.finish_time_sec is not None
                            # Segment and race finish lines have different
                            # tangents; allow one 1 Hz GPS sample of clock error
                            # without changing the measured crossing time.
                            and row['end_time_sec'] > rider.finish_time_sec + 1
                        ):
                            continue
                        distance = float(np.interp(
                            row['start_time_sec'], run['time_sec'], run['distance_km'],
                        ))
                        occurrence = min(
                            occurrences[row['segment_id']],
                            key=lambda item: abs(item['start_distance_km'] - distance),
                        )
                        # Match by course position, not the number of complete
                        # attempts: missing pass 1 must not rename pass 2.
                        if occurrence['id'] not in rows:
                            rows[occurrence['id']] = {
                                **row, 'occurrence_id': occurrence['id'],
                                'pass': occurrence['pass'], 'lap': occurrence['lap'],
                            }
            riders.append({
                'rank': int(rider.rank), 'activity_start_time': rider.activity_start_time,
                'peak_watts': [peaks[duration] for duration in intervals],
                'traversals': list(rows.values()),
            })
        return jsonify({
            'durations_sec': intervals,
            'durations_label': [_format_interval_label(duration) for duration in intervals],
            'segments': [{key: value for key, value in segment.items() if key != 'latlng'}
                         for segment in segments],
            'riders': riders, 'warnings': warnings,
        })
    except ValueError as error:
        logger.warning("Cannot compare race %s: %s", race_id, error)
        return jsonify({'error': str(error)}), 422
    except OSError:
        logger.exception("Could not load comparison data for race %s", race_id)
        return jsonify({'error': 'Could not load race comparison data. Please try again.'}), 500


# Race grids for the rider analyzer, keyed by (race_id, gap_sec).  Grouping the
# whole field is the expensive part, so it's shared across riders.
_race_grid_cache = {}


@app.route('/api/race/analysis/<race_id>/<int:rank>')
def api_race_analysis(race_id, rank):
    """Where did this rider lose contact, what would it have taken, and why.

    Optional query params: ``cp`` (W), ``w_prime`` (J) — estimated from the
    race when omitted — and ``gap_sec`` to override the grouping threshold.
    """
    from race_replay.race_analyzer import GROUP_GAP_SEC, build_race_grid, analyze_rider

    race_data, err = _get_race_data(race_id)
    if err:
        return err

    gap_sec = request.args.get('gap_sec', type=float) or GROUP_GAP_SEC
    cp = request.args.get('cp', type=float)
    w_prime = request.args.get('w_prime', type=float)

    try:
        key = (race_id, gap_sec)
        grid = _race_grid_cache.get(key)
        profiles, physics_warnings = _race_equipment_profiles(race_id)
        rider_equipment = {
            int(rider.rank): equipment
            for rider in race_data.riders
            if (equipment := _rider_equipment(profiles, race_id, rider.rank)).assigned
        }
        signature = tuple(
            (rank, item.setup.weight_kg, item.setup.cda_bias, item.setup.crr_reduction, item.crr)
            for rank, item in sorted(rider_equipment.items())
        )
        # Settings may have been recovered after the original grid was cached.
        if grid is None or grid[0] is not race_data or grid[2] != signature:
            setup = _get_efficiency_setup()
            grid = (race_data, build_race_grid(
                race_data,
                bike_weight_kg=setup.weight_kg if setup else 8.0,
                bike_cda_bias=setup.cda_bias if setup else 0.0,
                gap_sec=gap_sec,
                rider_equipment=rider_equipment,
            ), signature)
            _race_grid_cache[key] = grid
        result = analyze_rider(grid[1], race_data, rank, cp=cp, w_prime=w_prime)
        result['physics_warnings'] = physics_warnings
        return jsonify(result)
    except ValueError as e:
        return jsonify({'error': str(e)}), 404
    except Exception as e:
        logger.exception("Error analyzing rider")
        return jsonify({'error': str(e)}), 500


@app.route('/api/race/streams/<race_id>')
def api_race_streams(race_id):
    """Find YouTube livestreams from known streamers who were in this race."""
    try:
        from shared.youtube_streams import find_matching_streams, get_api_key

        # Check for cached stream results first (avoids slow YouTube API calls)
        stream_cache_path = Path('race_data') / race_id / 'stream_cache.json'
        # Ensure race data is available locally (download from blob if needed)
        race_dir = Path('race_data') / race_id
        if not race_dir.exists() and blob_storage.race_exists_in_blob(race_id):
            race_dir.mkdir(parents=True, exist_ok=True)
            blob_storage.download_race_dir(race_id, race_dir)
        if stream_cache_path.exists():
            with open(stream_cache_path, encoding='utf-8') as f:
                cached = json.load(f)
            return jsonify(cached)

        if not get_api_key():
            return jsonify({'streams': [], 'note': 'YOUTUBE_API_KEY not configured'})

        # Load race metadata for start time
        meta_path = Path('race_data') / race_id / 'race_meta.json'
        if not meta_path.exists():
            return jsonify({'streams': [], 'error': 'Race metadata not found'})

        with open(meta_path, encoding='utf-8') as f:
            meta = json.load(f)

        race_start_time = meta.get('race_start_time')
        if not race_start_time:
            return jsonify({'streams': [], 'note': 'No race start time available'})

        # Get player IDs from in-memory cache or fall back to disk
        if race_id in _race_data_cache:
            race_data = _race_data_cache[race_id]
            player_ids = [r.player_id for r in race_data.riders if r.player_id]
            race_duration = race_data.max_time - race_data.min_time
        else:
            # Fall back to reading from cleaned_cache.json or summary CSV
            cache_path = Path('race_data') / race_id / 'cleaned_cache.json'
            summary_path = Path('race_data') / race_id / 'complete_race_summary.csv'
            player_ids = []
            race_duration = 3600  # Default 1h if unknown

            if cache_path.exists():
                with open(cache_path, encoding='utf-8') as f:
                    cache_meta = json.load(f)
                player_ids = [r['player_id'] for r in cache_meta.get('riders', []) if r.get('player_id')]
                race_duration = cache_meta.get('max_time', 3600) - cache_meta.get('min_time', 0)
            elif summary_path.exists():
                import csv
                with open(summary_path, encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        pid = row.get('player_id')
                        if pid:
                            try:
                                player_ids.append(int(float(pid)))
                            except (ValueError, TypeError):
                                pass

            if not player_ids:
                return jsonify({'streams': [], 'note': 'No player IDs available'})

        streams = find_matching_streams(
            race_start_time=race_start_time,
            race_duration_sec=race_duration,
            rider_player_ids=player_ids,
        )

        # Cache results to disk so subsequent loads are instant
        result = {'streams': streams}
        if streams:
            with open(stream_cache_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2)
            # Persist stream cache to blob storage
            blob_storage.upload_file(race_id, stream_cache_path)

        return jsonify(result)
    except Exception as e:
        logger.exception("Error fetching streams")
        return jsonify({'streams': [], 'error': str(e)})


# ---------------------------------------------------------------------------
# TTT Analysis
# ---------------------------------------------------------------------------

# TTT bike setup: Cadex Tri + DT Swiss ARC 1100 DICUT 85/Disc, level 5
TTT_FRAME_ID = 'CadexTri2022'
TTT_WHEEL_ID = 'dtswissarc1100dicut85disc'
TTT_UPGRADE_LEVEL = 5

# Riders whose absolute start times fall within this many seconds of each
# other are treated as the same wave/team.  TTT waves are typically released
# 30-60 s apart, so a gap larger than this marks a team boundary.
TTT_WAVE_GAP_SEC = 15.0
TTT_MAX_MANUAL_ACTIVITIES = 20
TTT_MAX_TIME_OFFSET_SEC = 3600.0

_ttt_cache = {}  # subgroup_id -> processed rider data for reassignment


def _ttt_theoretical_max_draft_watts(speed_mps, cda):
    """Return 50% of aerodynamic drag power at each raw rider speed."""
    from bike_comparison.physics import AIR_DENSITY, DRIVETRAIN_LOSS

    speed = np.asarray(speed_mps, dtype=float)
    aero_power = 0.5 * AIR_DENSITY * cda * speed ** 3 / (1 - DRIVETRAIN_LOSS)
    return 0.5 * aero_power


def _ttt_rider_start_epoch(participant):
    """Absolute start time (UTC epoch seconds) for a TTT rider.

    Derived from the race entry's finish timestamp minus race duration
    (``end_date`` - ``elapsed_ms``).  Returns None when either field is
    missing or the timestamp can't be parsed.
    """
    end_date = participant.get('end_date')
    elapsed_ms = participant.get('elapsed_ms')
    if not end_date or not elapsed_ms:
        return None
    dt = _parse_zwift_datetime(end_date)
    if dt is None:
        return None
    return dt.timestamp() - float(elapsed_ms) / 1000.0


def _detect_team_tag(riders):
    """Return a team tag shared by more than half a team's riders, else None.

    Counts alphanumeric tokens across the riders' display names (tags appear
    inside brackets, after separators, or as bare words, so all tokens are
    considered).  A token counts once per rider; the most common one wins if
    it appears on a strict majority.  Pure numbers and single characters are
    ignored to avoid matching bib numbers or stray initials.
    """
    from collections import Counter

    n = len(riders)
    if n == 0:
        return None

    counts = Counter()   # lowercased token -> number of riders carrying it
    display = {}          # lowercased token -> representative display form
    for p in riders:
        seen = set()
        for tok in re.findall(r'[A-Za-z0-9]{2,}', p.get('name', '')):
            if tok.isdigit():
                continue
            key = tok.lower()
            if key in seen:
                continue
            seen.add(key)
            counts[key] += 1
            # Prefer a display form that contains an uppercase letter (tags are
            # usually capitalised, e.g. RtB / WCC), otherwise keep first seen.
            if key not in display or (any(c.isupper() for c in tok)
                                      and not any(c.isupper() for c in display[key])):
                display[key] = tok

    if not counts:
        return None

    key, cnt = counts.most_common(1)[0]
    if cnt > n / 2:
        return display[key]
    return None


def _cluster_ttt_teams_by_start(participants, gap_threshold_sec=TTT_WAVE_GAP_SEC):
    """Group riders into teams (waves) by absolute start time.

    TTT teams are released in staggered waves, so riders that start within
    ``gap_threshold_sec`` of one another belong to the same team.  Each team
    is named after a tag shared by more than half its riders (e.g. "RtB"),
    falling back to "Team N" when no majority tag exists.  When two teams in
    the subgroup resolve to the same name they are numbered in start order
    ("RtB 1", "RtB 2").  Returns
    ``(team_map, team_tags, diagnostics)`` where ``team_map`` maps a team
    label to its participant list and ``team_tags`` is the label list in
    start order.  Riders with no usable start time go into a trailing
    "Unknown start" bucket so they still surface for manual reassignment.
    """
    timed = []
    untimed = []
    for p in participants:
        t0 = _ttt_rider_start_epoch(p)
        (untimed if t0 is None else timed).append(p if t0 is None else (t0, p))

    timed.sort(key=lambda x: x[0])

    # Split the sorted riders into waves on large start-time gaps.
    waves = []  # list of list[(t0, participant)]
    for entry in timed:
        if not waves or entry[0] - waves[-1][-1][0] > gap_threshold_sec:
            waves.append([entry])
        else:
            waves[-1].append(entry)

    team_map = {}
    team_tags = []
    diagnostics = []

    # First pass: raw label per wave (majority tag, else "Team N").
    raw_labels = [_detect_team_tag([p for _, p in wave]) or f'Team {i}'
                  for i, wave in enumerate(waves, start=1)]

    # When two teams in the same subgroup share a name, number every team
    # that carries it ("RtB 1", "RtB 2", ...) so they can be told apart.
    from collections import Counter
    label_totals = Counter(raw_labels)
    label_seen = Counter()
    labels = []
    for raw in raw_labels:
        if label_totals[raw] > 1:
            label_seen[raw] += 1
            labels.append(f'{raw} {label_seen[raw]}')
        else:
            labels.append(raw)

    base = timed[0][0] if timed else 0.0
    prev_t = base
    for wave, label in zip(waves, labels):
        riders = [p for _, p in wave]
        team_map[label] = riders
        team_tags.append(label)
        for t0, p in wave:
            diagnostics.append({
                'name': p['name'],
                'start_offset_sec': round(t0 - base, 2),
                'gap_from_prev_sec': round(t0 - prev_t, 2),
                'team': label,
            })
            prev_t = t0

    if untimed:
        label = 'Unknown start'
        team_map[label] = untimed
        team_tags.append(label)
        for p in untimed:
            diagnostics.append({
                'name': p['name'],
                'start_offset_sec': None,
                'gap_from_prev_sec': None,
                'team': label,
            })

    return team_map, team_tags, diagnostics


def _parse_ttt_manual_activity_ids(raw_activities):
    """Return unique activity IDs supplied as IDs, URLs, or a mixture."""
    if raw_activities is None or raw_activities == '':
        return []

    if isinstance(raw_activities, str):
        values = re.split(r'[\s,]+', raw_activities.strip())
    elif isinstance(raw_activities, (list, tuple)):
        values = raw_activities
    else:
        raise ValueError('manual_activities must be a list or comma-separated text')

    activity_ids = []
    seen = set()
    for raw_value in values:
        value = str(raw_value).strip()
        if not value:
            continue
        match = re.search(r'(?:^|/activity/)(\d+)(?:[/?#]|$)', value)
        if not match:
            raise ValueError(f'Invalid Zwift activity ID or URL: {value}')
        activity_id = match.group(1)
        if activity_id not in seen:
            seen.add(activity_id)
            activity_ids.append(activity_id)

    if len(activity_ids) > TTT_MAX_MANUAL_ACTIVITIES:
        raise ValueError(
            f'At most {TTT_MAX_MANUAL_ACTIVITIES} manual activities can be added'
        )
    return activity_ids


def _ttt_participant_from_activity(activity_id, activity_data):
    """Build a race participant record from standalone activity metadata."""
    profile = activity_data.get('profile') or {}
    name = f"{profile.get('firstName', '')} {profile.get('lastName', '')}".strip()
    name = name or activity_data.get('playerName') or f'Rider {activity_id}'

    weight_kg, height_cm = _ttt_profile_measurements(profile)
    weight_is_recorded = weight_kg is not None

    profile_id = profile.get('id') or activity_data.get('profileId') or activity_data.get('playerId')
    try:
        player_id = int(profile_id) if profile_id else None
    except (TypeError, ValueError):
        player_id = None

    participant = {
        'rank': None,
        'name': name,
        'activity_id': activity_id,
        'weight_kg': round(weight_kg, 1) if weight_is_recorded else 75.0,
        'weight_is_event_recorded': weight_is_recorded,
        'player_id': player_id,
        'is_manual': True,
    }
    if height_cm:
        participant['height_cm'] = height_cm
    return participant


def _ttt_profile_measurements(profile):
    """Return valid ``(weight_kg, height_cm)`` from a Zwift profile payload."""
    weight_grams = profile.get('weightInGrams') or profile.get('weight')
    try:
        weight_kg = float(weight_grams) / 1000.0 if weight_grams else None
    except (TypeError, ValueError):
        weight_kg = None
    if weight_kg is None or not np.isfinite(weight_kg) or weight_kg <= 0:
        weight_kg = None

    height_cm = profile.get('heightInCentimeters')
    if not height_cm and profile.get('height'):
        try:
            height_cm = float(profile['height']) / 10.0
        except (TypeError, ValueError):
            height_cm = None
    try:
        height_cm = float(height_cm) if height_cm else None
    except (TypeError, ValueError):
        height_cm = None
    if height_cm is not None and (not np.isfinite(height_cm) or height_cm <= 0):
        height_cm = None
    return weight_kg, height_cm


def _load_ttt_manual_participants(raw_activities, headers, existing_activity_ids, unavailable=None):
    """Fetch participant metadata for manually supplied, non-result activities."""
    try:
        activity_ids = _parse_ttt_manual_activity_ids(raw_activities)
    except ValueError as error:
        return None, str(error)

    participants = []
    existing_ids = {str(activity_id) for activity_id in existing_activity_ids}
    for activity_id in activity_ids:
        if activity_id in existing_ids:
            continue
        try:
            activity_data, error = get_activity_details(activity_id, headers)
        except ZwiftAPIError as error:
            if error.status_code not in (403, 404) or unavailable is None:
                raise
            unavailable.append(activity_id)
            logger.info("Manual activity %s is inaccessible: %s", activity_id, error)
            continue
        if error:
            return None, f'Could not add activity {activity_id}: {error}'
        participant = _ttt_participant_from_activity(activity_id, activity_data)
        needs_weight = not participant['weight_is_event_recorded']
        needs_height = not participant.get('height_cm')
        if participant['player_id'] and (needs_weight or needs_height):
            try:
                response = _request_with_retry(
                    'GET', f"{BASE_URL}/profiles/{participant['player_id']}",
                    headers=headers, timeout=10,
                )
                if response.status_code == 200:
                    weight_kg, height_cm = _ttt_profile_measurements(response.json())
                    if needs_weight and weight_kg is not None:
                        participant['weight_kg'] = round(weight_kg, 1)
                    if needs_height and height_cm is not None:
                        participant['height_cm'] = height_cm
            except Exception:
                logger.warning(
                    "Could not hydrate profile %s for manual TTT activity %s",
                    participant['player_id'], activity_id,
                )
        participants.append(participant)
        existing_ids.add(activity_id)
    return participants, None


def _apply_ttt_time_offsets(all_processed, raw_offsets):
    """Shift rider clocks from their immutable base time arrays.

    Positive values move telemetry later on the race clock. Returning to zero
    always restores the original clock, so repeated adjustments do not stack.
    """
    if raw_offsets is None:
        return None
    if not isinstance(raw_offsets, dict):
        return 'time_offsets must be an object keyed by activity ID'

    parsed_offsets = {}
    for raw_activity_id, raw_offset in raw_offsets.items():
        activity_id = str(raw_activity_id)
        rider = all_processed.get(activity_id)
        if not rider:
            return f'Activity {activity_id} is not in the TTT cache'
        try:
            offset_sec = float(raw_offset)
        except (TypeError, ValueError):
            return f'Invalid time offset for activity {activity_id}'
        if not np.isfinite(offset_sec) or abs(offset_sec) > TTT_MAX_TIME_OFFSET_SEC:
            return (
                f'Time offset for activity {activity_id} must be between '
                f'-{TTT_MAX_TIME_OFFSET_SEC:g} and {TTT_MAX_TIME_OFFSET_SEC:g} seconds'
            )
        parsed_offsets[activity_id] = offset_sec

    for activity_id, offset_sec in parsed_offsets.items():
        rider = all_processed[activity_id]
        previous_offset = float(
            rider.get('time_offset_sec', rider.get('manual_time_offset_sec', 0.0))
        )
        if 'base_time_sec' not in rider:
            rider['base_time_sec'] = rider['time_sec'].copy() - previous_offset
        if not np.isclose(offset_sec, previous_offset):
            rider['time_offset_source'] = 'manual'
        rider['time_offset_sec'] = offset_sec
        rider['time_sec'] = rider['base_time_sec'] + offset_sec
    return None


@app.route('/ttt-analysis')
def ttt_analysis():
    """Team Time Trial analysis page."""
    return render_template('ttt_analysis.html')


@app.route('/api/ttt/fetch_csv', methods=['POST'])
def api_ttt_fetch_csv():
    """Analyze a TTT race from Sauce4Zwift telemetry CSV data.

    Accepts a multipart form upload with:
      - ``csv_file``: the CSV exported from the Sauce telemetry mod.
      - ``subgroup_id``: event subgroup ID (for route/distance metadata).
      - ``team_tags`` (optional): comma-separated team tag strings.

    The CSV must contain columns:
      athlete_id, timestamp, world_time, power, hr, speed, cadence,
      lat, lng, draft, altitude, distance

    Units (Sauce defaults): speed in km/h, distance in metres,
    altitude in metres, draft in watts.
    """
    import csv
    import io
    import hashlib
    from collections import defaultdict

    f = request.files.get('csv_file')
    if not f:
        return jsonify({'error': 'No CSV file uploaded.'}), 400

    raw_bytes = f.read()
    csv_hash = hashlib.md5(raw_bytes).hexdigest()[:10]
    cache_key = f'csv_{csv_hash}'
    text = raw_bytes.decode('utf-8-sig')

    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        return jsonify({'error': 'CSV file is empty.'}), 400

    required_cols = {'athlete_id', 'world_time', 'power', 'speed',
                     'altitude', 'distance', 'draft', 'lat', 'lng'}
    missing = required_cols - set(rows[0].keys())
    if missing:
        return jsonify({'error': f'CSV missing columns: {", ".join(sorted(missing))}'}), 400

    # ---- Fetch event metadata via subgroup_id ----
    raw_sg = request.form.get('subgroup_id', '').strip()
    event_name = 'Sauce CSV Import'
    route_id = None
    event_distance_km = None

    if raw_sg:
        try:
            event_subgroup_id = int(raw_sg)
        except ValueError:
            return jsonify({'error': 'subgroup_id must be a number'}), 400

    # CSV analysis works offline; account-backed metadata is optional enrichment.
    headers = get_headers(required=False)
    participants = None
    event_metadata_available = False
    metadata_service_unavailable = False
    if raw_sg and headers:
        try:
            participants, entries_error = get_race_entries(event_subgroup_id, headers)
            if entries_error:
                logger.warning("TTT CSV: event participants unavailable for subgroup %s", event_subgroup_id)
            if participants:
                first_act, activity_error = get_activity_details(participants[0]['activity_id'], headers)
                if activity_error:
                    logger.warning("TTT CSV: event activity metadata unavailable for subgroup %s", event_subgroup_id)
                if first_act:
                    if not isinstance(first_act, dict):
                        raise ValueError('Invalid event activity metadata')
                    ei = first_act.get('eventInfo') or {}
                    if not isinstance(ei, dict):
                        raise ValueError('Invalid event information')
                    event_name = ei.get('name', event_name)
                    eid = ei.get('id')
                    if eid:
                        ev_resp = _request_with_retry('GET', f'{BASE_URL}/events/{eid}', headers=headers, timeout=15)
                        _check_zwift_response(ev_resp, 'Could not fetch public event metadata.')
                        ev = ev_resp.json()
                        if not isinstance(ev, dict):
                            raise ValueError('Invalid event metadata')
                        event_name = ev.get('name', event_name)
                        for sg in ev.get('eventSubgroups') or []:
                            if sg.get('id') == event_subgroup_id:
                                label = sg.get('subgroupLabel', '')
                                if label:
                                    event_name = f'{event_name} — {label}'
                                route_id = sg.get('routeId')
                                sg_laps = sg.get('laps') or 1
                                if route_id:
                                    from shared.route_lookup import get_route_info as _get_ri
                                    ri = _get_ri(route_id)
                                    if ri and ri.get('distanceInMeters'):
                                        leadin = ri.get('leadinDistanceInMeters', 0)
                                        event_distance_km = round((ri['distanceInMeters'] * sg_laps + leadin) / 1000, 2)
                                        event_metadata_available = True
                                break
        except (ZwiftAPIError, requests.RequestException, ValueError, TypeError) as error:
            logger.warning("TTT CSV: optional event metadata unavailable for subgroup %s (%s)",
                           event_subgroup_id, type(error).__name__)
            metadata_service_unavailable = (isinstance(error, requests.RequestException)
                                            or isinstance(error, ZwiftAPIError)
                                            and error.status_code in (429, 503))
    # ---- Group rows by athlete_id ----
    athletes_raw = defaultdict(list)
    for row in rows:
        athletes_raw[row['athlete_id'].strip()].append(row)

    if not athletes_raw:
        return jsonify({'error': 'No athlete data found in CSV.'}), 400

    # ---- Resolve athlete names, weights, and heights from Zwift profiles ----
    # athlete_id in the Sauce CSV is the Zwift profile (player) ID.
    profile_lookup = {}  # athlete_id str -> {'name': ..., 'weight_kg': ...}

    # First, try to match from race entries.
    if participants:
        for p in participants:
            pid = str(p.get('player_id', ''))
            if pid and pid in athletes_raw:
                try:
                    weight_kg = float(p.get('weight_kg') or 75.0)
                    height_cm = float(p.get('height_cm') or 175.0)
                    if not np.isfinite(weight_kg) or not np.isfinite(height_cm):
                        raise ValueError('Non-finite measurements')
                except (ValueError, TypeError, OverflowError):
                    logger.warning("TTT CSV: invalid event profile measurements for athlete %s", pid)
                    continue
                profile_lookup[pid] = {
                    'name': p.get('name') or f'Athlete {pid}',
                    'weight_kg': weight_kg,
                    'height_cm': height_cm,
                    'fallback': not (p.get('name') and p.get('weight_is_event_recorded')
                                     and p.get('height_cm')),
                }

    # For any athletes not matched via race entries, fetch profiles directly
    if headers and not metadata_service_unavailable:
        missing_ids = [aid for aid in athletes_raw if aid not in profile_lookup]
        for aid in missing_ids:
            try:
                resp = _request_with_retry(
                    'GET', f'{BASE_URL}/profiles/{aid}',
                    headers=headers, timeout=10,
                )
                _check_zwift_response(resp, 'Could not fetch public rider profile.')
                p = resp.json()
                if not isinstance(p, dict):
                    raise ValueError('Invalid profile metadata')
                name = f"{p.get('firstName', '')} {p.get('lastName', '')}".strip()
                wt_g = p.get('weightInGrams', 0) or p.get('weight', 0)
                height_cm = p.get('heightInCentimeters')
                if not height_cm and p.get('height'):
                    height_cm = float(p['height']) / 10.0
                weight_kg = float(wt_g) / 1000 if wt_g else 75.0
                height_cm = float(height_cm) if height_cm else None
                if not np.isfinite(weight_kg) or (height_cm is not None and not np.isfinite(height_cm)):
                    raise ValueError('Non-finite measurements')
                profile_lookup[aid] = {
                    'name': name or f'Athlete {aid}',
                    'weight_kg': round(weight_kg, 1),
                    'height_cm': height_cm if height_cm is not None else 175.0,
                    'fallback': not (name and wt_g and height_cm),
                }
            except (ZwiftAPIError, requests.RequestException, ValueError, TypeError, OverflowError) as error:
                logger.warning("TTT CSV: optional profile unavailable for athlete %s (%s)",
                               aid, type(error).__name__)
                if (isinstance(error, requests.RequestException)
                        or isinstance(error, ZwiftAPIError) and error.status_code in (429, 503)):
                    break

    # ---- Derive a common time origin across all athletes ----
    # world_time is a game clock shared by all riders, so use the global
    # minimum as the zero point for relative seconds.
    global_t0 = min(float(r['world_time']) for r in rows)

    # ---- Build processed rider dicts (same structure as api_ttt_fetch) ----
    ttt_setup = get_bike_stats(TTT_FRAME_ID, TTT_WHEEL_ID, TTT_UPGRADE_LEVEL)
    if not ttt_setup:
        return jsonify({'error': 'Could not load TTT bike data'}), 500

    all_processed = {}
    rider_latlng = {}  # act_id -> (lats, lngs) for route alignment
    for athlete_id, arows in athletes_raw.items():
        arows.sort(key=lambda r: float(r['world_time']))

        world_times = np.array([float(r['world_time']) for r in arows])
        time_sec = (world_times - global_t0) / 1000.0

        speed_kmh = np.array([float(r['speed']) for r in arows])
        speed_mps = speed_kmh / 3.6
        distance_m = np.array([float(r['distance']) for r in arows])
        altitude_m = np.array([float(r['altitude']) for r in arows])
        power = np.array([float(r['power']) for r in arows])
        draft_watts = np.array([float(r['draft']) for r in arows])
        lats = np.array([float(r['lat']) for r in arows])
        lngs = np.array([float(r['lng']) for r in arows])

        if len(time_sec) < 10:
            continue

        # Smooth draft slightly (same 5-sample window as the API path)
        window = min(5, len(draft_watts))
        if window > 1:
            kernel = np.ones(window) / window
            draft_watts = np.convolve(draft_watts, kernel, mode='same')

        act_id = str(athlete_id)
        prof = profile_lookup.get(act_id, {})
        weight_kg = prof.get('weight_kg', 75.0)
        height_cm = prof.get('height_cm', 175.0)
        cda = rider_cda(height_cm / 100.0, weight_kg) + ttt_setup.cda_bias
        all_processed[act_id] = {
            'name': prof.get('name', f'Athlete {athlete_id}'),
            'activity_id': act_id,
            'weight_kg': weight_kg,
            'height_cm': height_cm,
            'time_sec': time_sec,
            'speed_mps': speed_mps,
            'distance_m': distance_m,
            'altitude_m': altitude_m,
            'power': power,
            'draft_watts': draft_watts,
            'theoretical_max_draft_watts': _ttt_theoretical_max_draft_watts(
                speed_mps, cda
            ),
            'time_offset_sec': 0.0,
            'calculated_time_offset_sec': 0.0,
            'time_offset_source': 'none',
        }
        rider_latlng[act_id] = (lats, lngs)

    if not all_processed:
        return jsonify({'error': 'No valid athlete data (need >= 10 samples each).'}), 400
    metadata_warnings = []
    if raw_sg and not event_metadata_available:
        metadata_warnings.append(
            'Event metadata unavailable; route and distance may be estimated from the CSV.'
        )
    fallback_count = sum(
        not profile_lookup.get(aid) or profile_lookup[aid].get('fallback')
        for aid in all_processed
    )
    if fallback_count:
        metadata_warnings.append(
            f'Profile data unavailable or incomplete for {fallback_count} riders; '
            'generic names or default weight (75 kg) and height (175 cm) may be used.'
        )

    # ---- Route-project riders for accurate distance alignment ----
    route_data = None
    leadin_m = 0.0
    if route_id:
        from shared.route_lookup import get_route_info as _get_ri
        ri = _get_ri(route_id)
        if ri:
            route_slug = ri['name'].lower().replace(' ', '-').replace("'", "")
            leadin_m = ri.get('leadinDistanceInMeters', 0.0)
            from race_replay.data_cleaner import load_route_data, align_riders_to_route
            route_data = load_route_data(route_slug)

    if route_data:
        import pandas as pd

        alignment_riders = []
        act_id_order = []

        for act_id, rd in all_processed.items():
            lats, lngs = rider_latlng[act_id]
            adf = pd.DataFrame({
                'lat': lats,
                'lng': lngs,
                'distance_km': rd['distance_m'] / 1000.0,
                'time_sec': rd['time_sec'],
                'speed_kmh': rd['speed_mps'] * 3.6,
            })
            alignment_riders.append({'data': adf, 'rank': len(alignment_riders) + 1})
            act_id_order.append(act_id)

        if alignment_riders:
            aligned, _ = align_riders_to_route(
                alignment_riders, route_data,
                leadin_distance_m=leadin_m,
                detect_late_joiners=False,
            )
            race_finish_m = event_distance_km * 1000 if event_distance_km else None
            for i, act_id in enumerate(act_id_order):
                adf = aligned[i]['data']
                aligned_dist = adf['distance_km'].values * 1000.0
                raw_dist = all_processed[act_id]['distance_m']
                if len(aligned_dist) != len(raw_dist):
                    logger.warning("TTT CSV: rider %s alignment length mismatch (%d vs %d), using raw distance",
                                   all_processed[act_id]['name'], len(aligned_dist), len(raw_dist))
                    continue

                if race_finish_m is not None:
                    past_finish = np.where(aligned_dist >= race_finish_m)[0]
                    if len(past_finish) > 0:
                        finish_idx = past_finish[0]
                        offset = aligned_dist[finish_idx] - raw_dist[finish_idx]
                        aligned_dist[finish_idx + 1:] = raw_dist[finish_idx + 1:] + offset

                all_processed[act_id]['route_distance_m'] = aligned_dist

    # ---- Resample to integer-second grid ----
    # Sauce samples are synchronised across athletes but may not land on
    # exact integer seconds.  Resampling keeps the slider/bin logic clean.
    for act_id, rd in all_processed.items():
        t = rd['time_sec']
        int_start = int(np.ceil(t[0]))
        int_end = int(np.floor(t[-1]))
        if int_end <= int_start:
            continue
        int_times = np.arange(int_start, int_end + 1, dtype=float)
        for key in (
            'speed_mps', 'distance_m', 'altitude_m', 'power', 'draft_watts',
            'theoretical_max_draft_watts',
        ):
            rd[key] = np.interp(int_times, t, rd[key])
        if 'route_distance_m' in rd:
            rd['route_distance_m'] = np.interp(int_times, t, rd['route_distance_m'])
        rd['base_time_sec'] = int_times.copy()
        rd['time_sec'] = int_times

    # ---- Team assignment by tags ----
    raw_tags = request.form.get('team_tags', '').strip()
    if raw_tags:
        team_tags = [t.strip() for t in raw_tags.split(',') if t.strip()]
    else:
        team_tags = ['Team']

    team_assignments = {act_id: team_tags[0] for act_id in all_processed}

    team_results = _build_ttt_team_results(all_processed, team_assignments, team_tags)

    # Use event distance if known, otherwise derive from max rider distance
    def _csv_max_dist():
        best = 0
        for rd in all_processed.values():
            d = rd.get('route_distance_m', rd['distance_m'])
            best = max(best, d[-1])
        return best / 1000
    race_distance_km = event_distance_km or round(_csv_max_dist(), 2)

    _ttt_cache[cache_key] = {
        'event_name': event_name,
        'ttt_bike': str(ttt_setup),
        'all_processed': all_processed,
        'team_tags': team_tags,
        'participants': [],
        'race_distance_km': race_distance_km,
        'team_assignments': dict(team_assignments),
        'unavailable_warnings': metadata_warnings,
    }

    return jsonify({
        'event_name': event_name,
        'teams': team_results,
        'ttt_bike': str(ttt_setup),
        'race_distance_km': race_distance_km,
        'unassigned': [],
        'team_tags': team_tags,
        'cache_key': cache_key,
        'warnings': metadata_warnings,
    })


@app.route('/api/ttt/fetch', methods=['POST'])
def api_ttt_fetch():
    """Fetch and analyze a TTT race.

    Accepts JSON with ``subgroup_id`` (the event subgroup ID) and optional
    ``manual_activities`` IDs or URLs for riders absent from race results.

    Steps:
    1. Fetch race entries and telemetry for every rider.
    2. Group riders into teams (waves) by absolute start time
       (``end_date`` - ``elapsed_ms``), splitting on gaps > ~15 s.  A manual
       ``team_tags`` override falls back to name-tag matching.
    3. Compute per-second draft estimates assuming Cadex Tri + ARC 85/Disc L5.
    4. Build per-team time-series arrays for the chart (lead speed, avg draft
       efficiency, max distance) — only including riders connected to the team
       (within 10 s of the leader).

    Returns JSON with ``teams`` list, each containing metadata and chart arrays.
    """
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    data = request.json or {}
    raw_id = str(data.get('subgroup_id', '')).strip()
    if not raw_id:
        return jsonify({'error': 'subgroup_id is required'}), 400

    try:
        event_subgroup_id = int(raw_id)
    except ValueError:
        return jsonify({'error': 'subgroup_id must be a number'}), 400

    # ---- Fetch event metadata via the first participant's activity ----
    event_name = 'TTT Race'
    route_id = None
    event_distance_km = None

    # ---- Fetch race entries ----
    participants, error = get_race_entries(event_subgroup_id, headers)
    if error:
        return jsonify({'error': error}), 502

    # ---- Resolve event name from an accessible participant's activity ----
    first_act = None
    for participant in participants:
        try:
            first_act, _ = get_activity_details(participant['activity_id'], headers)
        except ZwiftAPIError as error:
            if error.status_code not in (403, 404):
                raise
            logger.info("Activity %s is inaccessible: %s", participant['activity_id'], error)
            continue
        if first_act:
            ei = first_act.get('eventInfo', {})
            event_name = ei.get('name', event_name)
            eid = ei.get('id')
            if eid:
                try:
                    ev_resp = _request_with_retry('GET', f'{BASE_URL}/events/{eid}', headers=headers, timeout=15)
                    if ev_resp.status_code == 200:
                        ev = ev_resp.json()
                        event_name = ev.get('name', event_name)
                        for sg in ev.get('eventSubgroups', []):
                            if sg.get('id') == event_subgroup_id:
                                label = sg.get('subgroupLabel', '')
                                if label:
                                    event_name = f'{event_name} — {label}'
                                route_id = sg.get('routeId')
                                sg_laps = sg.get('laps') or 1
                                # Use routes_cache to get race distance (route × laps + lead-in)
                                if route_id:
                                    from shared.route_lookup import get_route_info as _get_ri
                                    ri = _get_ri(route_id)
                                    if ri and ri.get('distanceInMeters'):
                                        leadin = ri.get('leadinDistanceInMeters', 0)
                                        event_distance_km = round((ri['distanceInMeters'] * sg_laps + leadin) / 1000, 2)
                                break
                except Exception:
                    pass
            break

    unavailable_manual = []
    manual_participants, manual_error = _load_ttt_manual_participants(
        data.get('manual_activities'),
        headers,
        (participant['activity_id'] for participant in participants),
        unavailable_manual,
    )
    if manual_error:
        return jsonify({'error': manual_error}), 400
    participants.extend(manual_participants)

    # ---- Group riders into teams ----
    import re
    from collections import defaultdict

    raw_tags = data.get('team_tags', '').strip()

    if raw_tags:
        # Manual override: explicit comma-separated name tags.
        def _extract_bracket_contents(name):
            """Extract all content inside [...] or (...) in a rider name."""
            return re.findall(r'[\[\(]([^)\]]+)[\]\)]', name)

        def _rider_has_tag(name, tag):
            """Check if tag appears as a word inside any bracketed section of name."""
            for content in _extract_bracket_contents(name):
                parts = [p.strip() for p in re.split(r'[|/]', content)]
                if tag in parts:
                    return True
            return False

        team_tags = [t.strip() for t in raw_tags.split(',') if t.strip()]

        # Assign each rider to their team (first matching tag wins)
        team_map = defaultdict(list)  # tag -> [participant, ...]
        for p in participants:
            for tag in team_tags:
                if _rider_has_tag(p['name'], tag):
                    team_map[tag].append(p)
                    break  # assign to first matching team only

        if not team_map:
            return jsonify({'error': 'No riders matched any team tags.'}), 400
    else:
        # Automatic: cluster riders into waves by absolute start time.
        # (Teams are released in staggered waves, so start time is a far
        # more reliable signal than parsing name tags.)
        try:
            gap_sec = float(data.get('wave_gap_sec') or TTT_WAVE_GAP_SEC)
        except (TypeError, ValueError):
            gap_sec = TTT_WAVE_GAP_SEC

        team_map, team_tags, start_diag = _cluster_ttt_teams_by_start(participants, gap_sec)
        if not team_tags:
            return jsonify({'error': 'Could not determine rider start times for automatic grouping. Provide team tags manually.'}), 400

        logger.info("TTT start-time clustering: %d teams / %d riders (gap>%.0fs)",
                    len(team_tags), len(participants), gap_sec)
        for d in start_diag:
            logger.info("  %-24s start+%-8s gap+%-7s -> %s",
                        (d['name'] or '')[:24], d['start_offset_sec'],
                        d['gap_from_prev_sec'], d['team'])

    # ---- Fetch telemetry for ALL riders (concurrent) ----
    # We fetch everyone so unassigned riders can be reassigned via
    # drag-and-drop without re-fetching telemetry.
    from concurrent.futures import ThreadPoolExecutor, as_completed

    ttt_setup = get_bike_stats(TTT_FRAME_ID, TTT_WHEEL_ID, TTT_UPGRADE_LEVEL)
    if not ttt_setup:
        return jsonify({'error': 'Could not load TTT bike data'}), 500

    def fetch_one(p):
        act_id = p['activity_id']
        telem_data, act_data, err = _fetch_batch_telemetry(act_id, headers)
        if err:
            return {**p, 'telemetry': None, 'telem_raw': None, 'error': err}

        df = convert_telemetry_to_dataframe(telem_data)

        height_cm = p.get('height_cm')
        if not height_cm and act_data and act_data.get('profile'):
            height_cm = act_data['profile'].get('heightInCentimeters')

        return {
            **p,
            'telemetry': df,
            'telem_raw': telem_data,
            'height_cm': height_cm or 175,
            'error': None,
        }

    rider_lookup = {}  # activity_id -> fetched rider data
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(fetch_one, p): p for p in participants}
        for fut in as_completed(futures):
            result = fut.result()
            if result['telemetry'] is not None:
                rider_lookup[result['activity_id']] = result

    if not rider_lookup:
        return jsonify({'error': 'No telemetry data could be fetched.'}), 502

    # ---- 5. Compute draft estimate for ALL riders ----
    from bike_comparison.physics import calculate_power_for_speed, DRIVETRAIN_LOSS, AIR_DENSITY

    all_processed = {}  # activity_id -> processed rider dict
    for act_id, r in rider_lookup.items():
        df = r['telemetry']
        if len(df) < 10:
            continue

        weight_kg = r.get('weight_kg', 75.0)
        height_cm = r.get('height_cm', 175)
        cda = rider_cda(height_cm / 100.0, weight_kg) + ttt_setup.cda_bias

        time_sec = df['time_sec'].values.astype(float)
        speed_mps = (df['speed_kmh'].values / 3.6).astype(float)
        distance_m = (df['distance_km'].values * 1000).astype(float)
        altitude_m = df['altitude_m'].values.astype(float)
        power = df['power_watts'].values.astype(float)

        dist_diff = np.diff(distance_m, prepend=distance_m[0])
        dist_diff[0] = dist_diff[1] if len(dist_diff) > 1 else 1
        dist_diff = np.maximum(dist_diff, 0.1)
        alt_diff = np.diff(altitude_m, prepend=altitude_m[0])
        alt_diff[0] = 0

        total_mass = weight_kg + ttt_setup.weight_kg

        crr = 0.004
        f_rolling = crr * total_mass * 9.8067
        f_aero = 0.5 * AIR_DENSITY * cda * speed_mps ** 2
        theoretical_max_draft_watts = _ttt_theoretical_max_draft_watts(
            speed_mps, cda
        )
        safe_speed = np.maximum(speed_mps, 0.5)
        resistance_power_solo = (f_rolling + f_aero) * safe_speed / (1 - DRIVETRAIN_LOSS)

        dt = np.diff(time_sec, prepend=time_sec[0])
        dt[0] = dt[1] if len(dt) > 1 else 1
        dt = np.maximum(dt, 0.01)
        ke = 0.5 * total_mass * speed_mps ** 2
        pe = total_mass * 9.8067 * altitude_m
        total_energy = ke + pe
        energy_change_rate = np.zeros_like(total_energy)
        energy_change_rate[:-1] = np.diff(total_energy) / dt[1:]
        if len(energy_change_rate) > 1:
            energy_change_rate[-1] = energy_change_rate[-2]

        draft_watts = resistance_power_solo - power + energy_change_rate / (1 - DRIVETRAIN_LOSS)
        window = min(5, len(draft_watts))
        if window > 1:
            kernel = np.ones(window) / window
            draft_watts = np.convolve(draft_watts, kernel, mode='same')

        all_processed[act_id] = {
            'name': r['name'],
            'activity_id': act_id,
            'weight_kg': weight_kg,
            'time_sec': time_sec,
            'speed_mps': speed_mps,
            'distance_m': distance_m,
            'altitude_m': altitude_m,
            'power': power,
            'draft_watts': draft_watts,
            'theoretical_max_draft_watts': theoretical_max_draft_watts,
            'is_manual': bool(r.get('is_manual')),
            'time_offset_sec': 0.0,
            'calculated_time_offset_sec': 0.0,
            'time_offset_source': 'none',
        }

    # ---- 5b. Route-project riders for accurate distance alignment ----
    # Reuse route geometry and alignment from race_replay.
    route_data = None
    calibrated_game_route = None
    leadin_m = 0.0
    if route_id:
        from shared.route_lookup import get_route_info as _get_ri
        ri = _get_ri(route_id)
        if ri:
            route_slug = ri['name'].lower().replace(' ', '-').replace("'", "")
            leadin_m = ri.get('leadinDistanceInMeters', 0.0)
            from race_replay.data_cleaner import load_preferred_route_geometry
            calibrated_game_route, route_data, _ = load_preferred_route_geometry(
                route_id, ri['name'], route_slug,
            )

    if calibrated_game_route is not None or route_data is not None:
        from race_replay.data_cleaner import align_riders_to_game_route, align_riders_to_route
        from scipy.interpolate import interp1d
        import pandas as pd

        # Build rider dicts in the format align_riders_to_route expects
        alignment_riders = []
        act_id_order = []  # track which act_id maps to which alignment rider

        for act_id, rd in all_processed.items():
            r = rider_lookup[act_id]
            raw = r.get('telem_raw') or {}
            latlng_raw = raw.get('latlng', [])
            times_raw = raw.get('timeInSec', [])

            if not latlng_raw or len(latlng_raw) != len(times_raw):
                continue

            # Interpolate latlng to the rider's sample times
            lats_raw = np.array([ll[0] for ll in latlng_raw])
            lngs_raw = np.array([ll[1] for ll in latlng_raw])
            lat_interp = interp1d(times_raw, lats_raw, fill_value='extrapolate', bounds_error=False)
            lng_interp = interp1d(times_raw, lngs_raw, fill_value='extrapolate', bounds_error=False)

            adf = pd.DataFrame({
                'lat': lat_interp(rd['time_sec']),
                'lng': lng_interp(rd['time_sec']),
                'distance_km': rd['distance_m'] / 1000.0,
                'time_sec': rd['time_sec'],
                'speed_kmh': rd['speed_mps'] * 3.6,
            })
            alignment_riders.append({'data': adf, 'rank': len(alignment_riders) + 1})
            act_id_order.append(act_id)

        if alignment_riders:
            if calibrated_game_route is not None:
                aligned, _ = align_riders_to_game_route(
                    alignment_riders, calibrated_game_route,
                    detect_late_joiners=False,
                )
            else:
                aligned, _ = align_riders_to_route(
                    alignment_riders, route_data,
                    leadin_distance_m=leadin_m,
                    detect_late_joiners=False,
                )
            # Copy projected distances back into all_processed.
            # On loop courses, route alignment breaks down after the
            # finish line (the route segment is only 1 lap, so post-
            # finish GPS can't be matched and distance drifts backwards).
            # Fix: at the finish line, compute the offset between aligned
            # and raw Zwift odometer distance, then use raw + offset for
            # everything past the finish.  The raw odometer is always
            # monotonically increasing.
            race_finish_m = event_distance_km * 1000 if event_distance_km else None
            for i, act_id in enumerate(act_id_order):
                adf = aligned[i]['data']
                aligned_dist = adf['distance_km'].values * 1000.0
                raw_dist = all_processed[act_id]['distance_m']
                if len(aligned_dist) != len(raw_dist):
                    logger.warning("TTT: rider %s alignment length mismatch (%d vs %d), using raw distance",
                                   all_processed[act_id]['name'], len(aligned_dist), len(raw_dist))
                    continue

                # Fix post-finish distances using raw odometer + offset
                if race_finish_m is not None:
                    # Find where the rider first reaches the finish distance
                    past_finish = np.where(aligned_dist >= race_finish_m)[0]
                    if len(past_finish) > 0:
                        finish_idx = past_finish[0]
                        offset = aligned_dist[finish_idx] - raw_dist[finish_idx]
                        # Replace everything after the finish with raw + offset
                        aligned_dist[finish_idx + 1:] = raw_dist[finish_idx + 1:] + offset

                all_processed[act_id]['route_distance_m'] = aligned_dist

    # ---- 5c. Per-rider time offset + resample to integer seconds ----
    # Use the shared compute_ttt_time_offset() + resample logic from the
    # data cleaner — same algorithm the race replay page uses.
    finish_line_m = None
    if event_distance_km:
        finish_line_m = event_distance_km * 1000
    else:
        for p in participants:
            sd = p.get('segment_distance_cm')
            if sd:
                finish_line_m = sd / 100.0  # cm -> m
                break

    finish_latlng = (
        calibrated_game_route.route_latlng
        if calibrated_game_route is not None
        else route_data.latlng if route_data is not None else None
    )
    if finish_line_m and finish_latlng is not None:
        from race_replay.data_cleaner import compute_ttt_time_offset
        finish_lat = finish_latlng[-1, 0]
        finish_lng = finish_latlng[-1, 1]

        elapsed_lookup = {}
        for p in participants:
            ems = p.get('elapsed_ms')
            if ems:
                elapsed_lookup[str(p['activity_id'])] = ems

        offsets_applied = 0
        for act_id, rd in all_processed.items():
            ems = elapsed_lookup.get(act_id)
            if ems is None:
                continue

            # Get raw latlng for this rider
            r = rider_lookup[act_id]
            raw = r.get('telem_raw') or {}
            latlng_raw = raw.get('latlng', [])
            times_raw = raw.get('timeInSec', [])
            if not latlng_raw or len(latlng_raw) != len(times_raw):
                continue

            lats_raw = np.array([ll[0] for ll in latlng_raw])
            lngs_raw = np.array([ll[1] for ll in latlng_raw])
            times_raw_arr = np.array(times_raw, dtype=float)
            dists_raw = np.array(raw.get('distanceInCm', []), dtype=float) / 100.0

            if len(dists_raw) != len(times_raw_arr):
                continue

            offset = compute_ttt_time_offset(
                times=times_raw_arr,
                distances_m=dists_raw,
                lats=lats_raw,
                lngs=lngs_raw,
                finish_lat=finish_lat,
                finish_lng=finish_lng,
                finish_distance_m=finish_line_m,
                official_time_sec=ems / 1000.0,
                finish_tangent_latlng=finish_latlng[-1] - finish_latlng[-2],
            )
            if offset is not None:
                chart_shift_sec = -float(offset)
                rd['time_offset_sec'] = chart_shift_sec
                rd['calculated_time_offset_sec'] = chart_shift_sec
                rd['time_offset_source'] = 'calculated'
                rd['time_sec'] = rd['time_sec'] + chart_shift_sec
                offsets_applied += 1
                logger.info("TTT chart shift for %s: %.2fs", rd['name'], chart_shift_sec)

        if offsets_applied:
            logger.info("TTT: applied time offsets to %d / %d riders",
                        offsets_applied, len(all_processed))

    unavailable_warnings = []
    unavailable_count = len(participants) - len(rider_lookup) + len(unavailable_manual)
    if unavailable_count:
        unavailable_warnings.append(
            f'Telemetry unavailable for {unavailable_count} of '
            f'{len(participants) + len(unavailable_manual)} riders; '
            'they are omitted from the analysis.'
        )
    alignment_warnings = list(unavailable_warnings)
    unaligned_count = sum(
        rd['time_offset_source'] == 'none' for rd in all_processed.values()
    )
    if unaligned_count:
        if finish_latlng is None:
            reason = 'Route finish geometry is unavailable.'
        elif not finish_line_m:
            reason = 'The race finish distance is unavailable.'
        else:
            reason = 'An official finish time or a valid GPS finish crossing is missing.'
        alignment_warnings.append(
            f'Automatic time alignment unavailable for {unaligned_count} of '
            f'{len(all_processed)} riders. {reason} '
            'Their offsets are unset (displayed as 0 s), not verified zero offsets.'
        )

    # Resample all riders to integer-second grid (same as data_cleaner).
    # After TTT offset, timestamps are fractional; this makes all riders
    # directly comparable at the same integer seconds.
    for act_id, rd in all_processed.items():
        t = rd['time_sec']
        int_start = int(np.ceil(t[0]))
        int_end = int(np.floor(t[-1]))
        if int_end <= int_start:
            continue
        int_times = np.arange(int_start, int_end + 1, dtype=float)
        for key in (
            'speed_mps', 'distance_m', 'altitude_m', 'power', 'draft_watts',
            'theoretical_max_draft_watts',
        ):
            if key in rd:
                rd[key] = np.interp(int_times, t, rd[key])
        if 'route_distance_m' in rd:
            rd['route_distance_m'] = np.interp(int_times, t, rd['route_distance_m'])
        time_offset_sec = float(rd.get('time_offset_sec', 0.0))
        rd['base_time_sec'] = int_times - time_offset_sec
        rd['time_sec'] = int_times

    # ---- 6. Build team assignments and aggregate ----
    team_assignments = {}  # activity_id -> tag
    for tag, riders in team_map.items():
        for p in riders:
            if p['activity_id'] in all_processed:
                team_assignments[p['activity_id']] = tag

    team_results = _build_ttt_team_results(all_processed, team_assignments, team_tags)

    assigned_ids = set(team_assignments.keys())
    unassigned = [
        _ttt_rider_summary(rd)
        for act_id, rd in all_processed.items()
        if act_id not in assigned_ids
    ]

    race_distance_km = event_distance_km or _get_race_distance_km(participants, team_results)

    # Cache for reassignment (drag-and-drop)
    _ttt_cache[event_subgroup_id] = {
        'event_name': event_name,
        'ttt_bike': str(ttt_setup),
        'all_processed': all_processed,
        'team_tags': team_tags,
        'participants': participants,
        'race_distance_km': race_distance_km,
        'team_assignments': dict(team_assignments),
        'unavailable_warnings': unavailable_warnings,
    }

    return jsonify({
        'event_name': event_name,
        'teams': team_results,
        'ttt_bike': str(ttt_setup),
        'race_distance_km': race_distance_km,
        'unassigned': unassigned,
        'team_tags': team_tags,
        'warnings': alignment_warnings,
    })


@app.route('/api/ttt/debug_starts', methods=['GET'])
def api_ttt_debug_starts():
    """Diagnostic: per-rider absolute start times and wave clustering.

    Visit ``/api/ttt/debug_starts?subgroup_id=<id>`` (optionally
    ``&wave_gap_sec=<n>``) while logged in to inspect how riders split into
    teams by start time, without running the full analysis.
    """
    headers = get_headers()
    if not headers:
        return jsonify({'error': 'Zwift service unavailable.'}), 503

    raw_id = str(request.args.get('subgroup_id', '')).strip()
    if not raw_id.isdigit():
        return jsonify({'error': 'subgroup_id (numeric) is required'}), 400

    try:
        gap_sec = float(request.args.get('wave_gap_sec') or TTT_WAVE_GAP_SEC)
    except (TypeError, ValueError):
        gap_sec = TTT_WAVE_GAP_SEC

    participants, error = get_race_entries(int(raw_id), headers)
    if error:
        return jsonify({'error': error}), 502

    team_map, team_tags, diag = _cluster_ttt_teams_by_start(participants, gap_sec)
    return jsonify({
        'subgroup_id': int(raw_id),
        'gap_threshold_sec': gap_sec,
        'rider_count': len(participants),
        'team_count': len(team_tags),
        'teams': {tag: [p['name'] for p in team_map[tag]] for tag in team_tags},
        'riders': diag,
    })


def _ttt_rider_summary(rider):
    """Return roster metadata, including editable rider clock timing."""
    return {
        'name': rider['name'],
        'weight_kg': rider['weight_kg'],
        'activity_id': rider['activity_id'],
        'is_manual': bool(rider.get('is_manual')),
        'time_offset_sec': round(float(
            rider.get('time_offset_sec', rider.get('manual_time_offset_sec', 0.0))
        ), 3),
        'calculated_time_offset_sec': round(float(
            rider.get('calculated_time_offset_sec', 0.0)
        ), 3),
        'time_offset_source': rider.get('time_offset_source', 'none'),
    }


def _build_ttt_team_results(all_processed, team_assignments, tag_order):
    """Aggregate per-rider processed data into per-team chart arrays.

    ``all_processed`` maps activity_id -> rider dict with numpy arrays.
    ``team_assignments`` maps activity_id -> team tag string.
    ``tag_order`` is the list of tags in display order.
    """
    # Group riders by tag
    teams_by_tag = {}
    for act_id, tag in team_assignments.items():
        if act_id in all_processed:
            teams_by_tag.setdefault(tag, []).append(all_processed[act_id])

    team_results = []
    for tag in tag_order:
        rider_data = teams_by_tag.get(tag, [])
        if not rider_data:
            continue

        # Use route-projected distance when available, fall back to raw
        def _get_dist(rd):
            return rd.get('route_distance_m', rd['distance_m'])

        max_dist = max(
            float(np.nanmax(distance_m))
            for rd in rider_data
            if len(distance_m := _get_dist(rd)) and np.isfinite(distance_m).any()
        )
        step = 50
        dist_axis = np.arange(0, max_dist, step)

        lead_speed = np.full(len(dist_axis), np.nan)
        avg_draft_efficiency = np.full(len(dist_axis), np.nan)
        elevation = np.full(len(dist_axis), np.nan)
        lead_time = np.full(len(dist_axis), np.nan)
        lead_power = np.full(len(dist_axis), np.nan)
        lead_rider_name = [None] * len(dist_axis)

        # ---- Leader detection ----
        # Rider source arrays are sampled once per second, but their editable
        # clock offsets can be fractional. Interpolate each rider onto a shared
        # integer-second race clock so sub-second offsets affect the values
        # compared at each instant instead of being truncated.

        all_times = []
        all_dists = []
        all_powers = []
        all_speeds = []
        all_alts = []
        all_drafts = []
        all_names = []
        position_rows = []

        shared_start = int(np.ceil(min(rd['time_sec'][0] for rd in rider_data)))
        shared_end = int(np.floor(max(rd['time_sec'][-1] for rd in rider_data)))
        shared_clock = np.arange(shared_start, shared_end + 1, dtype=float)

        for rd in rider_data:
            dist_arr = _get_dist(rd)
            n = min(
                len(rd['time_sec']), len(dist_arr), len(rd['power']),
                len(rd['speed_mps']), len(rd['altitude_m']),
                len(rd['draft_watts']),
            )
            if n < 2:
                continue
            source_time = np.asarray(rd['time_sec'][:n], dtype=float)
            in_range = (
                (shared_clock >= source_time[0])
                & (shared_clock <= source_time[-1])
            )
            sample_time = shared_clock[in_range]
            if not len(sample_time):
                continue

            interpolated_distance = np.interp(
                sample_time, source_time, dist_arr[:n]
            )
            all_times.append(sample_time)
            all_dists.append(interpolated_distance)
            all_powers.append(np.interp(sample_time, source_time, rd['power'][:n]))
            all_speeds.append(np.interp(sample_time, source_time, rd['speed_mps'][:n]))
            all_alts.append(np.interp(sample_time, source_time, rd['altitude_m'][:n]))
            all_drafts.append(np.interp(sample_time, source_time, rd['draft_watts'][:n]))
            all_names.extend([rd['name']] * len(sample_time))
            position_rows.append((rd, in_range, interpolated_distance))

        if not all_times:
            continue

        cat_times = np.concatenate(all_times)
        cat_dists = np.concatenate(all_dists)
        cat_powers = np.concatenate(all_powers)
        cat_speeds = np.concatenate(all_speeds)
        cat_alts = np.concatenate(all_alts)
        cat_drafts = np.concatenate(all_drafts)
        cat_names = np.array(all_names, dtype=object)

        position_matrix = np.full(
            (len(position_rows), len(shared_clock)), np.nan, dtype=float
        )
        for row_index, (_, in_range, distances) in enumerate(position_rows):
            position_matrix[row_index, in_range] = distances
        active_counts = np.sum(np.isfinite(position_matrix), axis=0)
        leader_position_m = np.max(
            np.where(np.isfinite(position_matrix), position_matrix, -np.inf),
            axis=0,
        )
        leader_position_m[active_counts == 0] = np.nan
        leader_progress_m = np.full(len(shared_clock), np.nan, dtype=float)
        active_clock = active_counts > 0
        leader_progress_m[active_clock] = np.maximum.accumulate(
            leader_position_m[active_clock]
        )
        position_deviation_riders = []
        for row_index, (rd, in_range, _) in enumerate(position_rows):
            valid = in_range & np.isfinite(leader_position_m)
            rider_leader_progress = leader_progress_m[valid]
            rider_positions = position_matrix[row_index, valid]
            deviations = rider_positions - leader_position_m[valid]
            distances_ahead = position_matrix[:, valid] - rider_positions
            gap_ahead_m = np.min(
                np.where(distances_ahead > 0, distances_ahead, np.inf), axis=0
            )
            distance_km = np.round(rider_leader_progress / 1000.0, 5)
            keep = np.r_[np.diff(distance_km) > 0, True]
            position_deviation_riders.append({
                'name': rd['name'],
                'activity_id': rd['activity_id'],
                'distance_km': distance_km[keep].tolist(),
                'deviation_m': [round(float(v), 2) for v in deviations[keep]],
                'gap_ahead': {
                    'distance_km': distance_km.tolist(),
                    'gap_m': [float(gap) if np.isfinite(gap) else None
                              for gap in gap_ahead_m],
                },
            })

        unique_secs = np.unique(cat_times)

        leader_dist_list = []
        leader_power_list = []
        leader_speed_list = []
        leader_alt_list = []
        leader_name_list = []
        leader_time_list = []
        draft_by_bin = {}

        for sec in unique_secs:
            mask = cat_times == sec
            sec_dists = cat_dists[mask]
            sec_powers = cat_powers[mask]
            sec_speeds = cat_speeds[mask]
            sec_alts = cat_alts[mask]
            sec_names = cat_names[mask]
            sec_drafts = cat_drafts[mask]

            lead_idx = np.argmax(sec_dists)
            ld = sec_dists[lead_idx]
            leader_dist_list.append(ld)
            leader_power_list.append(sec_powers[lead_idx])
            leader_speed_list.append(sec_speeds[lead_idx])
            leader_alt_list.append(sec_alts[lead_idx])
            leader_name_list.append(sec_names[lead_idx])
            leader_time_list.append(float(sec))

            bi = int(ld / step)
            if 0 <= bi < len(dist_axis):
                for si in range(len(sec_dists)):
                    p = sec_powers[si]
                    dw = sec_drafts[si]
                    if p > 10:
                        draft_by_bin.setdefault(bi, []).append((dw, p))

        leader_dist_arr = np.array(leader_dist_list)
        leader_power_arr = np.array(leader_power_list)
        leader_speed_arr = np.array(leader_speed_list)
        leader_alt_arr = np.array(leader_alt_list)
        leader_time_arr = np.array(leader_time_list)
        leader_name_arr = np.array(leader_name_list, dtype=object)

        from collections import Counter
        leader_bins = (leader_dist_arr / step).astype(int)

        for di in range(len(dist_axis)):
            in_bin = leader_bins == di
            if not np.any(in_bin):
                continue

            lead_power[di] = float(np.mean(leader_power_arr[in_bin]))
            lead_speed[di] = float(np.mean(leader_speed_arr[in_bin])) * 3.6
            elevation[di] = float(np.median(leader_alt_arr[in_bin]))
            lead_time[di] = float(np.mean(leader_time_arr[in_bin]))

            name_counts = Counter(leader_name_arr[in_bin])
            lead_rider_name[di] = name_counts.most_common(1)[0][0]

            if di in draft_by_bin:
                pairs = draft_by_bin[di]
                total_draft = sum(dw for dw, p in pairs)
                total_power = sum(p for dw, p in pairs)
                if total_power > 0:
                    avg_draft_efficiency[di] = total_draft / total_power

        valid_speed = ~np.isnan(lead_speed)
        valid_draft = ~np.isnan(avg_draft_efficiency)
        valid_power = ~np.isnan(lead_power)

        # Save raw (unsmoothed) values for per-rider breakdown.
        # Smoothing blends power/speed across rider boundaries, which is
        # fine for team-vs-team comparison but wrong for showing individual
        # rider pulls (e.g. a 340 W pull gets diluted to 260 W).
        lead_speed_raw = lead_speed.copy()
        lead_power_raw = lead_power.copy()

        if valid_speed.sum() > 10:
            smooth_w = min(11, int(valid_speed.sum() / 5))
            if smooth_w > 1 and smooth_w % 2 == 0:
                smooth_w += 1
            if smooth_w > 1:
                ls = lead_speed.copy()
                ls[~valid_speed] = 0
                ls = uniform_filter1d(ls, smooth_w)
                ls[~valid_speed] = np.nan
                lead_speed = ls

        if valid_draft.sum() > 10:
            smooth_w = min(11, int(valid_draft.sum() / 5))
            if smooth_w > 1 and smooth_w % 2 == 0:
                smooth_w += 1
            if smooth_w > 1:
                de = avg_draft_efficiency.copy()
                de[~valid_draft] = 0
                de = uniform_filter1d(de, smooth_w)
                de[~valid_draft] = np.nan
                avg_draft_efficiency = de

        if valid_power.sum() > 10:
            smooth_w = min(11, int(valid_power.sum() / 5))
            if smooth_w > 1 and smooth_w % 2 == 0:
                smooth_w += 1
            if smooth_w > 1:
                lp = lead_power.copy()
                lp[~valid_power] = 0
                lp = uniform_filter1d(lp, smooth_w)
                lp[~valid_power] = np.nan
                lead_power = lp

        avg_weight_kg = round(float(np.mean([rd['weight_kg'] for rd in rider_data])), 1)

        # ---- Per-rider pull statistics (from per-second leader data) ----
        # Computed before binning so durations are exact (1 s resolution).
        weight_map = {rd['name']: rd['weight_kg'] for rd in rider_data}
        rider_names_ordered = list(dict.fromkeys(
            n for n in leader_name_list if n))
        pull_stats = {}
        for n in rider_names_ordered:
            pull_stats[n] = {'pulls': 0, 'total_sec': 0,
                             'power_sum': 0.0, 'power_count': 0}

        prev_leader = None
        for i, name in enumerate(leader_name_list):
            if not name or name not in pull_stats:
                prev_leader = None
                continue
            if name != prev_leader:
                pull_stats[name]['pulls'] += 1
            pull_stats[name]['total_sec'] += 1  # 1-second grid
            pw = leader_power_list[i]
            if pw is not None and not np.isnan(pw):
                pull_stats[name]['power_sum'] += float(pw)
                pull_stats[name]['power_count'] += 1
            prev_leader = name

        pull_stats_list = []
        for name in rider_names_ordered:
            s = pull_stats[name]
            if s['pulls'] == 0:
                continue
            avg_dur = s['total_sec'] / s['pulls']
            avg_pow = s['power_sum'] / s['power_count'] if s['power_count'] else 0
            wt = weight_map.get(name, avg_weight_kg)
            pull_stats_list.append({
                'name': name,
                'pulls': s['pulls'],
                'avg_pull_duration_sec': round(avg_dur, 1),
                'total_time_at_front_sec': s['total_sec'],
                'avg_power_w': round(avg_pow, 0),
                'avg_power_wkg': round(avg_pow / wt, 1) if wt else 0,
            })

        team_results.append({
            'label': tag,
            'riders': [_ttt_rider_summary(rd) for rd in rider_data],
            'distance_km': (dist_axis / 1000).tolist(),
            'lead_speed_kph': [None if np.isnan(v) else round(v, 2) for v in lead_speed],
            'avg_draft_efficiency': [None if np.isnan(v) else round(v, 4) for v in avg_draft_efficiency],
            'elevation_m': [None if np.isnan(v) else round(v, 1) for v in elevation],
            'lead_time_sec': [None if np.isnan(v) else round(v, 1) for v in lead_time],
            'lead_power_watts': [None if np.isnan(v) else round(v, 0) for v in lead_power],
            'lead_speed_kph_raw': [None if np.isnan(v) else round(v, 2) for v in lead_speed_raw],
            'lead_power_watts_raw': [None if np.isnan(v) else round(v, 0) for v in lead_power_raw],
            'lead_rider_name': lead_rider_name,
            'avg_weight_kg': avg_weight_kg,
            'pull_stats': pull_stats_list,
            'position_deviation': {
                'riders': position_deviation_riders,
            },
        })

    return team_results


def _resolve_ttt_cache_key(data):
    """Return the _ttt_cache key from a request payload.

    Supports both integer subgroup_id (API-fetched races) and string
    cache_key (CSV uploads).  Returns None on invalid input.
    """
    raw = data.get('subgroup_id', '')
    if isinstance(raw, str) and raw.startswith('csv_'):
        return raw
    try:
        return int(raw)
    except (ValueError, TypeError):
        return None


@app.route('/api/ttt/reassign', methods=['POST'])
def api_ttt_reassign():
    """Re-aggregate TTT team charts using updated rider-to-team assignments.

    Uses cached processed data from the most recent fetch so no API calls
    are needed. Expects JSON with ``subgroup_id``, ``assignments``, and an
    optional ``time_offsets`` object mapping activity IDs to chart-shift seconds.
    ``subgroup_id`` can be an integer (API fetch) or a string cache key (CSV).
    """
    data = request.json or {}
    cache_key = _resolve_ttt_cache_key(data)
    if cache_key is None:
        return jsonify({'error': 'Invalid subgroup_id'}), 400

    if cache_key not in _ttt_cache:
        return jsonify({'error': 'No cached data. Fetch the race first.'}), 400

    raw_assignments = data.get('assignments', {})
    assignments = {str(k): v for k, v in raw_assignments.items()}

    cached = _ttt_cache[cache_key]
    all_processed = cached['all_processed']
    raw_offsets = data.get('time_offsets')
    if raw_offsets is None:
        raw_offsets = data.get('manual_offsets')
    offset_error = _apply_ttt_time_offsets(all_processed, raw_offsets)
    if offset_error:
        return jsonify({'error': offset_error}), 400

    # Preserve original tag order, then append any new tags
    all_tags_in_use = list(dict.fromkeys(assignments.values()))
    ordered_tags = [t for t in cached['team_tags'] if t in all_tags_in_use]
    for t in all_tags_in_use:
        if t not in ordered_tags:
            ordered_tags.append(t)

    team_results = _build_ttt_team_results(all_processed, assignments, ordered_tags)

    assigned_ids = set(assignments.keys())
    unassigned = [
        _ttt_rider_summary(rd)
        for act_id, rd in all_processed.items()
        if act_id not in assigned_ids
    ]

    # Update cache
    cached['team_assignments'] = dict(assignments)
    cached['team_tags'] = ordered_tags

    return jsonify({
        'event_name': cached['event_name'],
        'teams': team_results,
        'ttt_bike': cached['ttt_bike'],
        'race_distance_km': cached.get('race_distance_km', 0),
        'unassigned': unassigned,
        'team_tags': ordered_tags,
        'warnings': cached.get('unavailable_warnings', []),
    })


@app.route('/api/ttt/rider', methods=['POST'])
def api_ttt_rider():
    """Return individual rider data for the drilldown chart.

    Expects JSON: ``{subgroup_id, activity_id}``.
    ``subgroup_id`` can be an integer (API fetch) or a string cache key (CSV).
    Returns distance_km, altitude_m, power_watts, and draft_watts arrays
    sampled every ~50 m for charting.
    """
    data = request.json or {}
    cache_key = _resolve_ttt_cache_key(data)
    if cache_key is None:
        return jsonify({'error': 'Invalid subgroup_id'}), 400

    if cache_key not in _ttt_cache:
        return jsonify({'error': 'No cached data. Fetch the race first.'}), 400

    act_id = str(data.get('activity_id', ''))
    cached = _ttt_cache[cache_key]
    rd = cached['all_processed'].get(act_id)
    if not rd:
        return jsonify({'error': 'Rider not found in cache'}), 404

    dist_axis, indices = _sample_ttt_rider_distance(rd)
    theoretical_max = rd.get('theoretical_max_draft_watts')

    return jsonify({
        'name': rd['name'],
        'activity_id': act_id,
        'weight_kg': rd['weight_kg'],
        'distance_km': (dist_axis / 1000).tolist(),
        'altitude_m': [round(float(rd['altitude_m'][i]), 1) for i in indices],
        'power_watts': [round(float(rd['power'][i]), 0) for i in indices],
        'draft_watts': [round(float(rd['draft_watts'][i]), 0) for i in indices],
        'theoretical_max_draft_watts': (
            [round(float(theoretical_max[i]), 0) for i in indices]
            if theoretical_max is not None else None
        ),
    })


def _sample_ttt_rider_distance(rider, step_m=50):
    """Return distance bins and source indices for a complete rider trace.

    Route projection can briefly move backwards or reset after the finish.
    Convert it to cumulative course progress before using ``searchsorted`` so
    the drilldown is not truncated to the final, reset distance value.
    """
    distance_m = np.asarray(
        rider.get('route_distance_m', rider['distance_m']), dtype=float
    )
    series_length = min(
        len(distance_m),
        len(rider['altitude_m']),
        len(rider['power']),
        len(rider['draft_watts']),
    )
    if 'theoretical_max_draft_watts' in rider:
        series_length = min(
            series_length, len(rider['theoretical_max_draft_watts'])
        )
    distance_m = distance_m[:series_length]
    finite_indices = np.flatnonzero(np.isfinite(distance_m))
    if not len(finite_indices):
        return np.array([], dtype=float), np.array([], dtype=int)

    course_progress_m = np.maximum.accumulate(distance_m[finite_indices])
    max_distance_m = float(course_progress_m[-1])
    if max_distance_m <= 0:
        return np.array([], dtype=float), np.array([], dtype=int)

    dist_axis = np.arange(0, max_distance_m, step_m, dtype=float)
    sample_positions = np.searchsorted(course_progress_m, dist_axis, side='left')
    sample_positions = np.clip(sample_positions, 0, len(course_progress_m) - 1)
    return dist_axis, finite_indices[sample_positions]


@app.route('/api/ttt/debug_bins', methods=['POST'])
def api_ttt_debug_bins():
    """DEBUG: Show per-second leader data for a distance range.

    Expects JSON: ``{subgroup_id, team_tag, dist_start_km, dist_end_km}``.
    ``subgroup_id`` can be an integer (API fetch) or a string cache key (CSV).
    """
    data = request.json or {}
    cache_key = _resolve_ttt_cache_key(data)
    if cache_key is None:
        return jsonify({'error': 'Invalid subgroup_id'}), 400
    if cache_key not in _ttt_cache:
        return jsonify({'error': 'No cached data'}), 400

    cached = _ttt_cache[cache_key]
    all_processed = cached['all_processed']
    assignments = cached['team_assignments']
    tag = data.get('team_tag', '')
    dist_start_m = float(data.get('dist_start_km', 22.0)) * 1000
    dist_end_m = float(data.get('dist_end_km', 23.0)) * 1000

    # Gather rider data for this team
    rider_data = [all_processed[aid] for aid, t in assignments.items()
                  if t == tag and aid in all_processed]
    if not rider_data:
        return jsonify({'error': f'No riders for tag {tag}'}), 404

    def _get_dist(rd):
        return rd.get('route_distance_m', rd['distance_m'])

    # Concatenate and find leaders per second (same as _build_ttt_team_results)
    all_times, all_dists, all_speeds, all_powers, all_names = [], [], [], [], []
    for rd in rider_data:
        dist_arr = _get_dist(rd)
        t = rd['time_sec']
        n = min(len(t), len(dist_arr))
        all_times.append(t[:n])
        all_dists.append(dist_arr[:n])
        all_speeds.append(rd['speed_mps'][:n])
        all_powers.append(rd['power'][:n])
        all_names.extend([rd['name']] * n)

    cat_times = np.concatenate(all_times).astype(int)
    cat_dists = np.concatenate(all_dists)
    cat_speeds = np.concatenate(all_speeds)
    cat_powers = np.concatenate(all_powers)
    cat_names = np.array(all_names, dtype=object)

    unique_secs = np.unique(cat_times)
    step = 50

    # Build per-second leader records, filtered to distance range
    records = []
    for sec in unique_secs:
        mask = cat_times == sec
        sec_dists = cat_dists[mask]
        lead_idx = np.argmax(sec_dists)
        ld = sec_dists[lead_idx]
        if ld < dist_start_m or ld > dist_end_m:
            continue
        records.append({
            'time_sec': int(sec),
            'leader_dist_m': round(float(ld), 1),
            'bin': int(ld / step),
            'leader_name': str(cat_names[mask][lead_idx]),
            'leader_speed_kph': round(float(cat_speeds[mask][lead_idx]) * 3.6, 2),
            'leader_power_w': round(float(cat_powers[mask][lead_idx]), 0),
            'num_riders_at_sec': int(mask.sum()),
        })

    # Also show the binned result
    bins = {}
    for r in records:
        bi = r['bin']
        bins.setdefault(bi, []).append(r)

    bin_summary = []
    for bi in sorted(bins.keys()):
        pts = bins[bi]
        speeds = [p['leader_speed_kph'] for p in pts]
        powers = [p['leader_power_w'] for p in pts]
        names = [p['leader_name'] for p in pts]
        bin_summary.append({
            'bin': bi,
            'dist_km': round(bi * step / 1000, 3),
            'num_points': len(pts),
            'avg_speed_kph': round(sum(speeds) / len(speeds), 2),
            'min_speed_kph': round(min(speeds), 2),
            'max_speed_kph': round(max(speeds), 2),
            'avg_power_w': round(sum(powers) / len(powers), 0),
            'leaders': list(set(names)),
            'points': pts,
        })

    # Also dump each rider's raw per-second data in the range
    rider_raw = {}
    rider_dist_source = {}
    for rd in rider_data:
        dist_arr = _get_dist(rd)
        has_route = 'route_distance_m' in rd
        rider_dist_source[rd['name']] = 'route_distance_m' if has_route else 'distance_m'

        # Check monotonicity of full distance array
        diffs = np.diff(dist_arr)
        n_decreasing = int(np.sum(diffs < -10))  # > 10m decrease
        max_decrease = float(np.min(diffs)) if len(diffs) > 0 else 0
        total_pts = len(dist_arr)
        max_dist = float(dist_arr.max()) if len(dist_arr) > 0 else 0

        t = rd['time_sec']
        spd = rd['speed_mps']
        n = min(len(t), len(dist_arr), len(spd))
        raw_pts = []
        for j in range(n):
            if dist_arr[j] >= dist_start_m and dist_arr[j] <= dist_end_m:
                raw_pts.append({
                    'time_sec': int(t[j]),
                    'dist_m': round(float(dist_arr[j]), 1),
                    'speed_kph': round(float(spd[j]) * 3.6, 2),
                    'bin': int(dist_arr[j] / step),
                })
        rider_raw[rd['name']] = {
            'dist_source': 'route_distance_m' if has_route else 'distance_m',
            'total_samples': total_pts,
            'max_dist_m': round(max_dist, 1),
            'n_decreasing': n_decreasing,
            'max_decrease_m': round(max_decrease, 1),
            'points_in_range': raw_pts,
        }

    return jsonify({
        'dist_range_m': [dist_start_m, dist_end_m],
        'total_seconds': len(records),
        'bins': bin_summary,
        'rider_raw': rider_raw,
    })


def _get_race_distance_km(participants, team_results):
    """Determine the official race distance in km.

    Uses ``segment_distance_cm`` from any participant if available,
    otherwise falls back to the maximum charted distance across teams.
    """
    for p in participants:
        sd = p.get('segment_distance_cm')
        if sd:
            return round(sd / 100_000, 2)
    # Fallback: max distance in any team's chart data
    max_d = 0
    for t in team_results:
        dists = t.get('distance_km', [])
        if dists:
            max_d = max(max_d, max(d for d in dists if d is not None))
    return round(max_d, 2) if max_d else 0


def _guess_team_name(names):
    """Try to extract a common team tag from rider names.

    Many Zwift teams put their tag in square brackets like ``[V]`` or ``(RtB)``.
    Returns the most common tag found, or None.
    """
    import re
    tags = []
    for name in names:
        # Match [TAG] or (TAG) patterns
        m = re.findall(r'[\[\(]([A-Za-z0-9!@#$%^&*_+=|~]{1,15})[\]\)]', name)
        tags.extend(m)
    if not tags:
        return None
    from collections import Counter
    most_common = Counter(tags).most_common(1)[0]
    if most_common[1] >= 2:  # At least 2 riders with same tag
        return most_common[0]
    return None


if __name__ == '__main__':
    # Ensure directories exist
    Path('templates').mkdir(exist_ok=True)
    Path('static/css').mkdir(parents=True, exist_ok=True)
    Path('static/js').mkdir(parents=True, exist_ok=True)
    Path('race_data').mkdir(exist_ok=True)
    
    print("Starting Zwift Tools Web App...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=True, port=5000, threaded=True,
            use_reloader=True, reloader_type='stat',
            exclude_patterns=['*\\Lib\\*', '*/Lib/*', 'race_data/*'])
