import json
from unittest.mock import Mock

import pytest

from tools import fetch_zwift_activities as export


def activity(number, timestamp="2026-08-13T10:00:00Z", **kwargs):
    return {"id": number, "profileId": 42, "startDate": timestamp, **kwargs}


def test_pagination_exhausts_capped_unsorted_feed_and_includes_anchor(tmp_path):
    anchor = activity(10)
    later = activity(11, "2026-08-13T10:00:01Z", avgWatts=-45)
    older = activity(9, "2026-08-13T09:59:59Z")
    client = Mock()
    client.request.side_effect = [[older], [later], [anchor, later], []]
    rows = export.collect_activities(client, 42, anchor, tmp_path, 50)
    assert rows == [anchor, later]
    assert [call.kwargs["params"]["start"] for call in client.request.call_args_list] == [0, 1, 2, 4]
    assert json.loads((tmp_path / "activities.json").read_text())[-1]["avgWatts"] == -45


def test_pagination_rejects_repeated_pages(tmp_path):
    client = Mock()
    client.request.return_value = [activity(10)]
    with pytest.raises(ValueError, match="repeated a page"):
        export.collect_activities(client, 42, activity(10), tmp_path, 50)


@pytest.mark.parametrize("timestamp", [None, "2026-08-13T10:00:00", "not-a-date"])
def test_invalid_dates_are_not_silently_excluded(timestamp):
    with pytest.raises(ValueError):
        export.start_time(activity(10, timestamp))


def test_exports_raw_telemetry_and_resumes_without_network(tmp_path, monkeypatch):
    details = activity(10, fitnessData={
        "status": "AVAILABLE",
        "fullDataUrl": "https://us-or-rly101.zwift.com/api/activities/10/file/full.json",
    }, fitFileBucket="zwift-fit", fitFileKey="folder/activity.fit")
    raw = {"powerInWatts": [-40, 2500], "heartRate": [0, 300]}
    client = Mock()
    client.request.side_effect = [details, raw]
    fit = b"\x0e" + b"\x00" * 7 + b".FIT" + b"\x00\x00"
    response = Mock(status_code=200, is_redirect=False, content=fit)
    download = Mock(return_value=response)
    monkeypatch.setattr(export.requests, "get", download)
    result = export.export_activity(client, activity(10), 42, tmp_path)
    assert result["telemetry"] == result["fit"] == "downloaded"
    assert json.loads((tmp_path / "activities" / "10" / "telemetry.json").read_text()) == raw
    assert (tmp_path / "activities" / "10" / "activity.fit").read_bytes() == fit
    download.assert_called_once_with(
        "https://zwift-fit.s3.amazonaws.com/folder/activity.fit",
        timeout=60, allow_redirects=False,
    )
    client.request.reset_mock()
    assert export.export_activity(client, activity(10), 42, tmp_path) == result
    client.request.assert_not_called()
    assert download.call_count == 1


def test_unavailable_files_are_explicit(tmp_path):
    client = Mock()
    client.request.return_value = activity(10, fitnessData={"status": "UNAVAILABLE"})
    result = export.export_activity(client, activity(10), 42, tmp_path)
    assert result["telemetry"] == result["fit"] == "unavailable"
    assert "UNAVAILABLE" in result["telemetryReason"]
    assert result["fitReason"]


def test_rejects_wrong_owner_before_writing_details(tmp_path):
    client = Mock()
    client.request.return_value = activity(10, profileId=43)
    with pytest.raises(ValueError, match="authenticated account"):
        export.export_activity(client, activity(10), 42, tmp_path)
    assert not (tmp_path / "activities" / "10" / "activity.json").exists()


def test_telemetry_url_must_match_activity_and_stay_on_api():
    assert export.telemetry_path("https://other.invalid/api/activities/10/file/full", 10) == "activities/10/file/full"
    with pytest.raises(ValueError, match="Unexpected telemetry URL"):
        export.telemetry_path("https://example.invalid/api/activities/11/file/full", 10)


def test_invalid_fit_is_not_saved(tmp_path, monkeypatch):
    client = Mock()
    response = Mock(status_code=200, is_redirect=False, content=b"<html>not FIT</html>")
    monkeypatch.setattr(export.requests, "get", Mock(return_value=response))
    with pytest.raises(ValueError, match="not a FIT file"):
        export.download_fit(client, "https://zwift-fit.s3.amazonaws.com/file", tmp_path / "activity.fit")
    assert not (tmp_path / "activity.fit").exists()


def test_main_keeps_incomplete_manifest_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("ZWIFT_USERNAME", "rider@example.test")
    monkeypatch.setenv("ZWIFT_PASSWORD", "test-password")
    monkeypatch.setattr(export, "get_token_with_password", Mock())
    client = Mock()
    anchor = activity(10)
    client.request.side_effect = [{"id": 42}, anchor, [anchor], [], RuntimeError("interrupted")]
    monkeypatch.setattr(export, "ZwiftClient", Mock(return_value=client))
    args = ["--since-activity", "10", "--output", str(tmp_path)]
    with pytest.raises(RuntimeError, match="interrupted"):
        export.main(args)
    assert json.loads((tmp_path / "manifest.json").read_text())["complete"] is False
    client.request.side_effect = [{"id": 42}, anchor, [anchor], [], anchor]
    assert export.main(args) == 0
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["complete"] is True
    assert manifest["activityCount"] == len(manifest["activities"]) == 1
    assert manifest["unavailableTelemetry"] == manifest["unavailableFit"] == 1
