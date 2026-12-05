import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import requests

import app as app_module
from bike_comparison import tt_prediction as prediction
from bike_comparison.pacing_planner import RouteProfile


def route():
    return RouteProfile("Test TT", np.array([0., 100., 200.]), np.array([0., 5., 0.]),
                        surfaces=np.array(["Tarmac"] * 3))


def response(payload, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(payload).encode()
    return result


def test_single_adjustment_uses_constant_cp_time_and_full_precision_equipment(monkeypatch):
    constant = Mock(return_value=1000.25)
    plan = Mock(return_value=SimpleNamespace(
        total_time_seconds=900.125, normalized_power_w=270.1, avg_power_w=260.75,
        total_distance_km=.2))
    monkeypatch.setattr(prediction, "constant_power_time", constant)
    monkeypatch.setattr(prediction, "plan_tt_pacing", plan)
    result = prediction.predict_finish(route(), cp_w=250.5, weight_kg=67.25, height_cm=185.3)
    assert constant.call_args.kwargs["power_w"] == 250.5
    assert plan.call_args.kwargs["power_target_w"] == 250.5 + 20_000 / 1000.25
    assert result["initial_time_seconds"] == 1000.25
    assert result["total_time_seconds"] == 900.125
    bike = prediction.get_bike_database().get_bike_stats(
        "CanyonSpeedmaxCFR2026", "cadexcadex4spokedisc65", 5)
    for call in (constant.call_args, plan.call_args):
        assert call.kwargs["bike_weight_kg"] == bike.weight_kg
        assert call.kwargs["crr_reduction"] == bike.crr_reduction
        assert call.kwargs["cda"] == prediction.rider_cda(1.853, 67.25) + bike.cda_bias
        assert call.kwargs["bike_type"] == "road_bike"
    assert constant.call_count == plan.call_count == 1


def test_actual_planner_prediction_is_faster_than_constant_cp():
    result = prediction.predict_finish(route(), cp_w=250, weight_kg=75, height_cm=180)
    assert 0 < result["total_time_seconds"] < result["initial_time_seconds"]
    assert result["power_target_w"] > 250
    assert result["normalized_power_w"] == pytest.approx(result["power_target_w"], rel=.03)


@pytest.mark.parametrize("cp", [None, 0, -5, True, float("nan"), float("inf")])
def test_invalid_cp_is_rejected_without_clipping(cp):
    with pytest.raises(ValueError, match="FTP / CP"):
        prediction.predict_finish(route(), cp_w=cp, weight_kg=75, height_cm=180)


def test_course_preserves_pen_overrides_and_rejects_time_limited_event(monkeypatch):
    monkeypatch.setattr(prediction, "get_route_info", lambda _: {"name": "Test", "map": "Watopia"})
    event = {"routeId": 11, "laps": 2, "distanceInMeters": 0, "durationInSeconds": 0}
    course = prediction.event_course(event, {"routeId": 22, "laps": 3})
    assert course["route_id"] == "22"
    assert course["laps"] == 3
    with pytest.raises(ValueError, match="Time-limited"):
        prediction.event_course(event, {"durationInSeconds": 600})


def test_distance_event_extends_loops_and_truncates_with_race_leadin(monkeypatch):
    monkeypatch.setattr(prediction, "get_route_info", lambda _: {"name": "Test", "map": "Watopia"})
    monkeypatch.setattr(prediction, "route_is_loop", lambda *args: True)
    monkeypatch.setattr(prediction, "load_route_map_data", lambda *args, **kwargs: {
        "route": {"d": [0, 100]}, "leadin": {"d": [0, 50]}})
    loader = Mock(return_value=route())
    crop = Mock(return_value=route())
    monkeypatch.setattr(prediction, "load_route_profile", loader)
    monkeypatch.setattr(prediction, "truncate_route_profile", crop)
    prediction.load_event_course({"route_id": "11", "laps": 1, "distance_m": 175})
    assert loader.call_args.kwargs == {
        "world": "Watopia", "include_leadin": True, "laps": 2, "mode": "race"}
    assert crop.call_args.args[1] == 175
    monkeypatch.setattr(prediction, "route_is_loop", lambda *args: False)
    prediction.load_event_course({"route_id": "11", "laps": 3, "distance_m": 75})
    assert loader.call_args.kwargs["laps"] == 1
    with pytest.raises(ValueError, match="non-looped"):
        prediction.load_event_course({"route_id": "11", "laps": 1, "distance_m": 175})


@pytest.fixture
def upstream(monkeypatch):
    monkeypatch.setattr(app_module, "get_headers", lambda: {"Authorization": "server-only"})
    fetch = Mock()
    monkeypatch.setattr(app_module, "_request_with_retry", fetch)
    monkeypatch.setattr(prediction, "event_course", lambda *args: {
        "route_id": "11", "route_name": "Test", "world": "Watopia", "laps": 1, "distance_m": 0})
    return fetch


def event():
    return {"id": 1, "name": "Test TT", "eventType": "TIME_TRIAL", "sport": "CYCLING",
            "eventSubgroups": [{"id": 2, "subgroupLabel": 1}]}


def test_event_paginates_all_signups_keeps_missing_profiles_and_excludes_private_fields(upstream):
    upstream.side_effect = [
        response(event()),
        response([{"id": 10, "firstName": "Raw", "ftp": 245.75, "height": 1850, "weight": 67250,
                   "emailAddress": "not-for-browser", "privateAttributes": ["not-for-browser"]}]),
        response([{"id": 11, "firstName": "Missing", "ftp": None}]),
        response([]),
    ]
    result = app_module.app.test_client().get("/api/tt-prediction/events/1")
    assert result.status_code == 200
    assert result.headers["Cache-Control"] == "no-store"
    riders = result.json["pens"][0]["riders"]
    assert len(riders) == 2
    assert riders[0]["cp_w"] == 245.75
    assert riders[0]["weight_kg"] == 67.25
    assert riders[0]["height_cm"] == 185
    assert "error" in riders[1]
    assert b"not-for-browser" not in result.data
    assert [call.kwargs["params"]["start"] for call in upstream.call_args_list[1:]] == [0, 1, 2]
    assert "/events/subgroups/entrants/2" in upstream.call_args_list[1].args[1]


def test_repeated_signup_page_is_not_reported_as_complete(upstream):
    upstream.side_effect = [response(event()), response([{"id": 10}]), response([{"id": 10}])]
    result = app_module.app.test_client().get("/api/tt-prediction/events/1")
    assert result.status_code == 502
    assert "pagination" in result.json["error"]


def test_non_tt_event_and_service_failure_are_explicit(upstream):
    upstream.return_value = response({**event(), "eventType": "RACE"})
    assert app_module.app.test_client().get("/api/tt-prediction/events/1").status_code == 400
    upstream.return_value = response({}, 429)
    upstream.return_value.headers["Retry-After"] = "10"
    result = app_module.app.test_client().get("/api/tt-prediction/events/1")
    assert result.status_code == 429
    assert result.headers["Retry-After"] == "10"


def test_plan_endpoint_and_page(monkeypatch):
    monkeypatch.setattr(prediction, "load_event_course", lambda _: route())
    client = app_module.app.test_client()
    result = client.post("/api/tt-prediction/plan", json={
        "course": {}, "cp_w": 250, "weight_kg": 75, "height_cm": 180})
    assert result.status_code == 200
    assert result.json["w_prime_j"] == 20_000
    assert result.json["total_time_seconds"] < result.json["initial_time_seconds"]
    assert client.post("/api/tt-prediction/plan", json=[]).status_code == 400
    assert b'id="prediction-form"' in client.get("/tt-prediction?event_id=1").data
