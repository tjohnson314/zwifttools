import json

from tools import route_changes


def run_report(monkeypatch, tmp_path, capsys, previous, current,
               previous_details=None, current_details=None):
    data_path = tmp_path / "index.json"
    data_path.write_text(json.dumps(current), encoding="utf-8")
    monkeypatch.setattr(route_changes, "DATA_PATH", data_path)
    monkeypatch.setattr(route_changes, "load_base", lambda base: previous)
    monkeypatch.setattr(route_changes, "load_world_routes",
                        lambda base=None: (previous_details or []) if base else (current_details or []))
    monkeypatch.setattr("sys.argv", ["route_changes"])
    assert route_changes.main() == 0
    return capsys.readouterr().out


def test_reports_renames_separately_from_new_routes(monkeypatch, tmp_path, capsys):
    previous = [
        {"mapID": 2, "nameHash": 123, "name": "Old name"},
        {"mapID": 2, "nameHash": 456, "name": "Unchanged", "distance_m": 100},
    ]
    current = [
        {"mapID": 2, "nameHash": 123, "name": "New name", "world": "world2"},
        {"mapID": 2, "nameHash": 456, "name": "Unchanged", "distance_m": 200},
        {"mapID": 2, "nameHash": 789, "name": "Added", "world": "world2",
         "distance_m": 1000, "leadin_distance_m": 200, "ascent_m": 10,
         "leadin_ascent_m": 2},
    ]
    output = run_report(monkeypatch, tmp_path, capsys, previous, current)
    assert "| Richmond (world2) | Old name | New name |" in output
    assert "| Richmond (world2) | Added | 1.20 | 12.00 |" in output
    assert "1 new route(s)" in output
    assert "1 renamed route(s)" in output
    assert "Unchanged" not in output


def test_rename_matching_is_world_specific_and_sorted(monkeypatch, tmp_path, capsys):
    previous = [
        {"mapID": 2, "nameHash": 123, "name": "Old Z"},
        {"mapID": 1, "nameHash": 123, "name": "Old B"},
        {"mapID": 1, "nameHash": 456, "name": "Old A"},
    ]
    current = [
        {"mapID": 2, "nameHash": 123, "name": "Z"},
        {"mapID": 1, "nameHash": 123, "name": "b"},
        {"mapID": 1, "nameHash": 456, "name": "A"},
    ]
    output = run_report(monkeypatch, tmp_path, capsys, previous, current)
    assert output.index("| Watopia (world1) | Old A | A |") < output.index("| Watopia (world1) | Old B | b |")
    assert output.index("| Watopia (world1) | Old B | b |") < output.index("| Richmond (world2) | Old Z | Z |")
    assert "0 new route(s)" in output
    assert "3 renamed route(s)" in output


def test_no_hash_keeps_name_based_identity(monkeypatch, tmp_path, capsys):
    previous = [{"mapID": 1, "name": "Old name"}]
    current = [{"mapID": 1, "name": "New name"}]
    output = run_report(monkeypatch, tmp_path, capsys, previous, current)
    assert "1 new route(s)" in output
    assert "0 renamed route(s)" in output


def test_unknown_world_keeps_raw_identifier(monkeypatch, tmp_path, capsys):
    previous = [{"mapID": 99, "nameHash": 123, "name": "Old"}]
    current = [
        {"mapID": 99, "nameHash": 123, "name": "Renamed", "world": "world99"},
        {"mapID": 99, "nameHash": 456, "name": "Added", "world": "world99"},
    ]
    output = run_report(monkeypatch, tmp_path, capsys, previous, current)
    assert "| world99 | Old | Renamed |" in output
    assert "| world99 | Added |" in output


def test_reports_new_segments_and_route_and_segment_distances(monkeypatch, tmp_path, capsys):
    previous = [
        {"mapID": 1, "nameHash": 1, "name": "Old route name", "distance_m": 1000,
         "segments": [{"hash": 10, "name": "Sprint", "direction": "R", "distance_m": 200}]},
        {"mapID": 1000, "world": "Video Routes", "nameHash": 2, "name": "Video",
         "distance_m": 11427.18},
    ]
    current = [
        {"mapID": 1, "nameHash": 1, "name": "Renamed route", "distance_m": 1000,
         "segments": [
             {"hash": 11, "name": "New sprint", "direction": "R", "distance_m": 64.91},
             {"hash": 10, "name": "Sprint", "direction": "R", "distance_m": 201.25},
         ]},
        {"mapID": 1000, "world": "Video Routes", "nameHash": 2, "name": "Video",
         "distance_m": 11313.18},
    ]

    output = run_report(monkeypatch, tmp_path, capsys, [], [], previous, current)

    assert "| Watopia (world1) | Renamed route | New sprint | 64.91 |" in output
    assert "| Video Routes | Video | distance_m | 11427.18 | 11313.18 |" in output
    assert "| Watopia (world1) | Renamed route | Sprint | distance_m | 200 | 201.25 |" in output
    assert "1 new segment(s)" in output
    assert "1 route distance change(s)" in output
    assert "1 segment distance change(s)" in output


def test_reports_distance_fields_without_rounding_or_hiding_missing_values(
        monkeypatch, tmp_path, capsys):
    previous = [{
        "mapID": 1, "nameHash": 1, "name": "Route", "distance_m": 100,
        "leadin_distance_m": 20,
        "segments": [{"hash": 10, "name": "Sprint", "declared_distance_m": 10,
                      "max_distance_m": 10}],
    }]
    current = [{
        "mapID": 1, "nameHash": 1, "name": "Route", "distance_m": 99,
        "leadin_distance_m": 21,
        "segments": [{"hash": 10, "name": "Sprint", "declared_distance_m": 10.000001,
                      "max_distance_m": None, "distance_m": -1}],
    }]

    output = run_report(monkeypatch, tmp_path, capsys, [], [], previous, current)

    assert "| distance_m | 100 | 99 |" in output
    assert "| leadin_distance_m | 20 | 21 |" in output
    assert "| declared_distance_m | 10 | 10.000001 |" in output
    assert "| max_distance_m | 10 | missing |" in output
    assert "| distance_m | missing | -1 |" in output
    assert "2 route distance change(s)" in output
    assert "3 segment distance change(s)" in output


def test_segment_matching_preserves_world_direction_and_repeated_occurrences(
        monkeypatch, tmp_path, capsys):
    segment = {"hash": 10, "name": "Sprint", "direction": "F", "distance_m": 100}
    previous = [
        {"mapID": 1, "nameHash": 1, "name": "Route", "segments": [segment]},
        {"mapID": 2, "nameHash": 1, "name": "Other world", "segments": [segment]},
    ]
    current = [
        {"mapID": 1, "nameHash": 1, "name": "Route", "segments": [
            dict(segment, direction="R"), segment, segment,
        ]},
        previous[1],
    ]

    output = run_report(monkeypatch, tmp_path, capsys, [], [], previous, current)

    assert "2 new segment(s)" in output
    assert "0 segment distance change(s)" in output
    assert "Other world" not in output


def test_loads_world_and_video_details_from_worktree_and_base(monkeypatch, tmp_path):
    monkeypatch.setattr(route_changes, "ROOT", tmp_path)
    folder = tmp_path / "zwift_routes"
    folder.mkdir()
    payloads = {
        "world_1.json": {"mapID": 1, "world": "world1",
                         "routes": [{"nameHash": 1, "name": "Road"}]},
        "video_routes.json": {"mapID": 1000, "world": "Video Routes",
                              "routes": [{"nameHash": 2, "name": "Video"}]},
        "world_altitude_scale.json": {"not": "route data"},
    }
    for filename, payload in payloads.items():
        (folder / filename).write_text(json.dumps(payload), encoding="utf-8")
    calls = []

    def git_output(command, **kwargs):
        calls.append(command)
        if command[1] == "ls-tree":
            return "\n".join(f"zwift_routes/{filename}" for filename in payloads)
        assert command[1] == "show"
        assert command[2].startswith("test-base:zwift_routes/")
        filename = command[2].split("/")[-1]
        payload = payloads[filename]
        return json.dumps({**payload, "routes": [
            {**route, "name": "Old " + route["name"]} for route in payload["routes"]
        ]})

    monkeypatch.setattr(route_changes.subprocess, "check_output", git_output)

    current = route_changes.load_world_routes()
    previous = route_changes.load_world_routes("test-base")

    assert {route["name"] for route in current} == {"Road", "Video"}
    assert {route["name"] for route in previous} == {"Old Road", "Old Video"}
    assert {route["mapID"] for route in current} == {1, 1000}
    assert {route["world"] for route in previous} == {"world1", "Video Routes"}
    assert len(calls) == 3
