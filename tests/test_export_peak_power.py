import csv
import json

import pytest

from shared.power_curve import compute_peak_power_curve
from tools import export_peak_power as export


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def dataset(source, powers):
    entries = []
    for index, power in enumerate(powers, 1):
        current_id = str(2204324802087403552 + index)
        entries.append({"id": current_id, "telemetry": "downloaded"})
        directory = source / "activities" / current_id
        save(directory / "activity.json", {
            "id": int(current_id), "profileId": 42, "name": f"Ride {index}, test",
            "startDate": f"2026-08-{13 + index}T12:00:00Z",
        })
        save(directory / "telemetry.json", {
            "powerInWatts": power, "timeInSec": list(range(len(power))),
        })
    save(source / "manifest.json", {
        "complete": True, "profileId": "42", "activityCount": len(entries),
        "activities": entries,
    })
    return entries


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_exports_best_and_per_activity_curves_with_raw_precision(tmp_path):
    entries = dataset(tmp_path, [[-50, 1000, 100], [400, 400, 400, 400]])
    best_path, activity_path = export.export_peak_power(tmp_path, tmp_path)
    best = {int(row["duration_sec"]): row for row in read_csv(best_path)}
    assert float(best[1]["peak_power_watts"]) == 1000
    assert best[1]["activity_id"] == entries[0]["id"]
    assert best[1]["activity_name"] == "Ride 1, test"
    assert float(best[2]["peak_power_watts"]) == 550
    assert float(best[3]["peak_power_watts"]) == 400
    assert best[3]["activity_id"] == entries[1]["id"]
    assert best[5]["peak_power_watts"] == best[5]["activity_id"] == ""
    rows = read_csv(activity_path)
    ride1 = {int(row["duration_sec"]): row for row in rows if row["activity_id"] == entries[0]["id"]}
    assert float(ride1[3]["peak_power_watts"]) == 1050 / 3
    assert ride1[4]["peak_power_watts"] == ""
    assert len(rows) == 2 * len(best)


def test_negative_peaks_are_not_floored_to_zero(tmp_path):
    dataset(tmp_path, [[-100, -30, -40], [-200, -200]])
    best_path, _ = export.export_peak_power(tmp_path, tmp_path)
    rows = read_csv(best_path)
    assert float(rows[0]["peak_power_watts"]) == -30
    assert float(rows[1]["peak_power_watts"]) == -35


def test_nonfinite_power_fails_without_overwriting_existing_csv(tmp_path):
    dataset(tmp_path, [[100, None, 300]])
    path = tmp_path / "peak_power.csv"
    path.write_text("previous export", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        export.export_peak_power(tmp_path, tmp_path)
    assert path.read_text(encoding="utf-8") == "previous export"


def test_timestamp_gaps_warn_and_match_dashboard_sample_windows(tmp_path, capsys):
    entries = dataset(tmp_path, [[100, 300]])
    path = tmp_path / "activities" / entries[0]["id"] / "telemetry.json"
    save(path, {"powerInWatts": [100, 300], "timeInSec": [0, 10]})
    best_path, _ = export.export_peak_power(tmp_path, tmp_path)
    assert float(read_csv(best_path)[1]["peak_power_watts"]) == 200
    assert "each power sample counts as one second" in capsys.readouterr().err


def test_incomplete_download_is_rejected(tmp_path):
    save(tmp_path / "manifest.json", {"complete": False})
    with pytest.raises(ValueError, match="incomplete"):
        export.export_peak_power(tmp_path, tmp_path)
    assert not (tmp_path / "peak_power.csv").exists()


def test_missing_expected_telemetry_fails_instead_of_skipping(tmp_path):
    entries = dataset(tmp_path, [[100]])
    (tmp_path / "activities" / entries[0]["id"] / "telemetry.json").unlink()
    with pytest.raises(FileNotFoundError):
        export.export_peak_power(tmp_path, tmp_path)


def test_declared_unavailable_telemetry_warns_and_is_excluded(tmp_path, capsys):
    dataset(tmp_path, [[100]])
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["activities"].append({"id": "123", "telemetry": "unavailable"})
    manifest["activityCount"] += 1
    save(path, manifest)
    export.export_peak_power(tmp_path, tmp_path)
    captured = capsys.readouterr()
    assert "skipping activity 123" in captured.err
    assert "1 skipped" in captured.out


def test_shared_curve_uses_complete_windows_including_last_sample():
    assert compute_peak_power_curve([0, 100, 200, 300], [1, 2, 3, 4, 5]) == {
        1: 300, 2: 250, 3: 200, 4: 150, 5: None,
    }
