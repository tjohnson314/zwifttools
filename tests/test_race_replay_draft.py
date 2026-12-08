import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import app as app_module
from bike_comparison.physics import estimate_draft_efficiency, frontal_area_from_rider
from race_replay import data_cleaner
from race_replay.data_cleaner import CleanedRaceData, RiderData
from race_replay.event_physics import resolve_event_equipment


NEUTRAL_TAGS = [
    'bike_grams=1970', 'bike_cda_bias=-0.0048',
    'front_wheel_grams=900', 'front_wheel_cda_bias=-0.01', 'front_wheel_crr=0.006',
    'rear_wheel_grams=1100', 'rear_wheel_cda_bias=-0.008', 'rear_wheel_crr=0.006',
    'disable_bike_upgrade_physics',
]


@pytest.mark.parametrize("power", [0.0, 1500.0])
def test_draft_series_preserves_missing_samples_and_raw_estimates(power):
    frame = pd.DataFrame({
        "time_sec": np.arange(10, 17, dtype=float),
        "power_watts": [power, power, power, np.nan, power, power, power],
        "speed_kmh": 36.0,
        "altitude_m": 0.0,
    })
    estimate = estimate_draft_efficiency(
        frame, 75, app_module._get_efficiency_setup(),
        frontal_area_from_rider(1.8, 75),
    )
    series = estimate["draft_watts"]
    assert len(series) == len(frame)
    assert np.isnan(series[3])
    assert np.isfinite(series[[0, 1, 2, 4, 5, 6]]).all()
    assert series[2] > 0 if power == 0 else series[2] < -1000
    valid_times = frame.loc[np.isfinite(series), "time_sec"].to_numpy()
    dt = np.diff(valid_times, prepend=valid_times[0] - 1)
    assert estimate["avg_draft_watts"] == pytest.approx(
        np.average(series[np.isfinite(series)], weights=dt),
    )


@pytest.mark.parametrize("no_drafting,missing_power", [
    (False, False), (False, True), (True, False), (True, True),
])
@pytest.mark.parametrize("assigned", [False, True])
def test_replay_api_serializes_aligned_draft_or_marks_it_unavailable(
    tmp_path, monkeypatch, no_drafting, missing_power, assigned,
):
    monkeypatch.chdir(tmp_path)
    if assigned:
        directory = tmp_path / 'race_data' / 'draft-test'
        directory.mkdir(parents=True)
        (directory / 'race_meta.json').write_text(json.dumps({
            'event_tags': NEUTRAL_TAGS, 'subgroup_tags': [],
        }))
    frame = pd.DataFrame({
        "time_sec": np.arange(7, dtype=float),
        "distance_km": np.arange(7) / 100,
        "power_watts": [1500, 1500, 1500, np.nan, 1500, 1500, 1500],
        "speed_kmh": 36.0,
        "altitude_m": 0.0,
    })
    if missing_power:
        frame = frame.drop(columns="power_watts")
    race = CleanedRaceData(
        race_id="draft-test", route_name="", finish_line_km=.06,
        riders=[RiderData(
            rank=1, activity_id="123", name="Rider", team="",
            data=frame.set_index("time_sec"), finish_time_sec=6,
            weight_kg=75, height_cm=180,
        )],
        elevation_profile=frame[["distance_km", "altitude_m"]],
        min_time=0, max_time=6, world="WATOPIA",
    )
    monkeypatch.setattr(app_module, "_race_data_cache", {"draft-test": race})
    monkeypatch.setattr(app_module, "_get_race_data", lambda _: (race, None))
    monkeypatch.setattr(app_module, "_race_rules", lambda _: {"NO_DRAFTING"} if no_drafting else set())
    monkeypatch.setattr(data_cleaner, "build_replay_route_segments", lambda *_: [])

    response = app_module.app.test_client().get("/api/race/data/draft-test")
    assert response.status_code == 200
    data = response.get_json()
    assert data["no_drafting"] is no_drafting
    row = data["riders"][0]
    assert row['equipment_physics']['assigned'] is assigned
    if assigned:
        assert row['equipment_physics']['weight_kg'] == pytest.approx(3.97)
        assert row['equipment_physics']['cda_bias'] == pytest.approx(-.0228)
        assert row['equipment_physics']['crr_override'] == .006
        assert 'Event-assigned equipment' in data['equipment_physics']
    if missing_power:
        assert row["efficiency"]["draft_watts"] == []
    else:
        series = row["efficiency"]["draft_watts"]
        assert len(series) == len(row["time_sec"])
        assert series[3] is None
        assert series[2] < -1000
        equipment = resolve_event_equipment(
            NEUTRAL_TAGS if assigned else [], app_module._get_efficiency_setup(),
        )
        expected = estimate_draft_efficiency(
            frame.assign(crr=.006) if assigned else frame,
            75, equipment.setup, frontal_area_from_rider(1.8, 75),
        )
        assert series[2] == pytest.approx(expected['draft_watts'][2])


def test_event_equipment_preserves_reference_and_partial_unassigned_components():
    reference = app_module._get_efficiency_setup()
    before = replace(reference)
    assert resolve_event_equipment([], reference).setup is reference
    assigned = resolve_event_equipment(NEUTRAL_TAGS, reference)
    assert assigned.setup.weight_kg == pytest.approx(3.97)
    assert assigned.setup.cda_bias == pytest.approx(-.0228)
    assert assigned.crr == .006
    assert assigned.setup.crr_reduction == 0
    assert assigned.setup.upgrade_level == 0
    partial = resolve_event_equipment([
        'bike_cda_bias=invalid-parent-value', 'bike_cda_bias=0',
        'front_wheel_grams=900', 'rear_wheel_cda_bias=-.008',
    ], reference).setup
    assert partial.weight_kg == pytest.approx(reference.weight_kg - .210)
    assert partial.cda_bias == pytest.approx(-.00605 - .008)
    assert partial.crr_reduction == reference.crr_reduction
    assert reference == before


@pytest.mark.parametrize('tags', [
    ['bike_grams=nan'], ['bike_grams=-1'], ['bike_cda_bias=bad'],
    ['front_wheel_crr=.006'], ['front_wheel_crr=.006', 'rear_wheel_crr=.004'],
])
def test_invalid_or_unresolved_event_physics_is_not_silently_substituted(tags):
    with pytest.raises(ValueError, match='override'):
        resolve_event_equipment(tags, app_module._get_efficiency_setup())


def test_assigned_physics_drives_draft_and_pacing_without_mutating_telemetry_or_surfaces():
    from bike_comparison.pacing_planner import RouteProfile
    from bike_comparison.physics import rider_cda

    equipment = resolve_event_equipment(NEUTRAL_TAGS, app_module._get_efficiency_setup())
    cda = rider_cda(1.83, 75) - .0228
    solo_power = .5 * 1.226 * cda * 10 ** 3 + .006 * 78.97 * 9.81 * 10
    frame = pd.DataFrame({
        'time_sec': np.arange(60), 'speed_kmh': 36,
        'power_watts': solo_power, 'altitude_m': 0, 'crr': .004,
    })
    route = RouteProfile(
        name='Flat', distance_m=np.array([0., 500., 1000.]),
        altitude_m=np.zeros(3), surfaces=np.array(['Dirt'] * 3),
    )
    result = app_module._compute_rider_efficiency(frame, 75, 183, route, equipment)
    assert result['avg_draft_watts'] == pytest.approx(0, abs=1e-8)
    expected_plan = app_module.plan_tt_pacing(
        route=replace(route, surfaces=None), rider_weight_kg=75, rider_height_m=1.83,
        bike_weight_kg=3.97, cda=cda, power_target_w=solo_power,
        crr=.006, crr_reduction=0, max_chunk_m=100, bisection_iterations=12,
    )
    assert result['no_draft_plan_time_sec'] == pytest.approx(expected_plan.total_time_seconds)
    assert (frame['crr'] == .004).all()
    assert (route.surfaces == 'Dirt').all()
