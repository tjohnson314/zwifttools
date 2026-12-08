import numpy as np
import pandas as pd
import pytest

import app as app_module
from bike_comparison.physics import estimate_draft_efficiency, frontal_area_from_rider
from race_replay import data_cleaner
from race_replay.data_cleaner import CleanedRaceData, RiderData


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
def test_replay_api_serializes_aligned_draft_or_marks_it_unavailable(
    monkeypatch, no_drafting, missing_power,
):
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
    if missing_power:
        assert row["efficiency"]["draft_watts"] == []
    else:
        series = row["efficiency"]["draft_watts"]
        assert len(series) == len(row["time_sec"])
        assert series[3] is None
        assert series[2] < -1000
