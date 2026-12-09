import pytest

from shared import event_route
from tools.extract_zwift_routes import (
    derive_arch_passages,
    load_multiroot,
    parse_arch_definitions,
)


@pytest.fixture(autouse=True)
def clear_preview_cache():
    event_route._geometry.cache_clear()
    event_route._arch_catalog.cache_clear()
    yield
    event_route._geometry.cache_clear()
    event_route._arch_catalog.cache_clear()


def _entry(road, time, direction, distance):
    return (f'<entry road="{road}" time="{time}" dir="{direction}" '
            f'x="{distance * 100}" y="-1000" z="0" />')


def test_arch_crossings_preserve_missing_ids_flags_directions_and_repeated_passes():
    definitions = parse_arch_definitions(b'''
      <ent type="ENTITY_TYPE_TIMINGARCH" m_Name="Checkpoint" m_roadId="9"
           m_roadTime="0.5" m_bGivesPowerUp="0" />
      <ent type="ENTITY_TYPE_POWERARCH" m_Name="Power" m_roadId="9"
           m_ArchFriendlyName="Outbound" m_ArchFriendlyNameR="Inbound"
           m_roadTime="0.75" m_ArchId="11" m_bEnableBackward="0" />
    ''')
    checkpoints = ''.join([
        _entry(9, 0, 1, 0), _entry(9, 0.5, 1, 50), _entry(9, 1, 1, 100),
        _entry(9, 1, 0, 100), _entry(9, 0, 0, 200),
        _entry(999, 0, 1, 200), _entry(999, 1, 1, 300),
    ])
    root = load_multiroot(f'<highrescheckpoint>{checkpoints}</highrescheckpoint>'.encode())
    passages = derive_arch_passages(root, definitions)
    assert [(p["arch_id"], p["distance_m"]) for p in passages] == [
        (None, 50), (11, 75), (11, 125), (None, 150),
    ]
    assert [p["name"] for p in passages] == ["Checkpoint", "Outbound", "Inbound", "Checkpoint Reverse"]
    assert passages[0]["gives_powerup"] is False
    assert passages[2]["enabled"] is False
    assert passages[1]["type"] == "power"


def test_arch_crossings_include_leadin_connector_offset_and_route_finish():
    definition = parse_arch_definitions(
        b'<ent type="ENTITY_TYPE_TIMINGARCH" m_roadId="9" m_roadTime="1" />')
    xml = ('<leadinhighrescheckpoint>'
           + _entry(9, 0, 1, 0) + _entry(9, 1, 1, 10)
           + '</leadinhighrescheckpoint><highrescheckpoint>'
           + _entry(9, 0, 1, 20) + _entry(9, 1, 1, 120)
           + '</highrescheckpoint>')
    passages = derive_arch_passages(load_multiroot(xml.encode()), definition)
    assert [(p["leg"], p["distance_m"]) for p in passages] == [("leadin", 10), ("route", 120)]


def test_arch_crossings_handle_road_time_wrap_without_crossing_unrelated_arches():
    definitions = parse_arch_definitions(b'''
      <ent type="ENTITY_TYPE_TIMINGARCH" m_roadId="9" m_roadTime="0" m_ArchId="1" />
      <ent type="ENTITY_TYPE_TIMINGARCH" m_roadId="9" m_roadTime="0.5" m_ArchId="2" />
    ''')
    xml = ('<highrescheckpoint>'
           + _entry(9, 0.99, 1, 0) + _entry(9, 0.01, 1, 100)
           + '</highrescheckpoint>')
    passages = derive_arch_passages(load_multiroot(xml.encode()), definitions)
    assert len(passages) == 1
    assert passages[0]["arch_id"] == 1
    assert passages[0]["distance_m"] == 50


def test_arch_at_shared_leadin_and_route_boundary_is_not_counted_twice():
    definitions = parse_arch_definitions(
        b'<ent type="ENTITY_TYPE_TIMINGARCH" m_roadId="9" m_roadTime="0.5" />')
    xml = ('<leadinhighrescheckpoint>'
           + _entry(9, 0, 1, 0) + _entry(9, 0.5, 1, 50)
           + '</leadinhighrescheckpoint><highrescheckpoint>'
           + _entry(9, 0.5, 1, 50) + _entry(9, 1, 1, 100)
           + '</highrescheckpoint>')
    passages = derive_arch_passages(load_multiroot(xml.encode()), definitions)
    assert len(passages) == 1
    assert passages[0]["leg"] == "leadin"
    assert passages[0]["distance_m"] == 50


def test_power_play_cache_has_all_six_power_arches_and_both_bridge_crossings():
    preview = event_route.build_event_route(4, 2898229208, [
        ("Event tags", ['arch_powerup="0,2,4,1,5,1,6,1,7,1,8,1,9,1,11,1"']),
    ], [])
    van_arches = [arch for arch in preview["arches"] if arch["effective_id"] in (4, 5, 6, 7, 8, 9, 11)]
    assert [arch["effective_id"] for arch in van_arches] == [4, 5, 11, 6, 7, 11, 8, 9]
    assert all(arch["awards"] == [("Event tags", "Arch override: Draft (ID 1)")]
               for arch in van_arches)
    sprints = [arch for arch in preview["arches"] if arch["arch_id"] == 1]
    assert len(sprints) == 2
    assert all(arch["awards"] == [("Event tags", "Feather, Aero, or Draft")] for arch in sprints)
    assert sprints[-1]["distance_km"] == pytest.approx(preview["total_km"], abs=0.0001)
    assert len(preview["segments"]) == 4


def test_grade_checkpoints_show_feathers_and_uncertainty_without_relabeling_id_74():
    preview = event_route.build_event_route(1, 3536020075, [
        ("Event tags", ['arch_powerup="0,0,74,0"', 'powerup_percent="2,95,3,5"']),
    ], [])
    checkpoints = [arch for arch in preview["arches"] if arch["entity_name"].startswith("Grade")]
    assert len(checkpoints) == 10
    assert all(arch["arch_id"] is None and arch["effective_id"] == 0 for arch in checkpoints)
    assert all("Feather (ID 0)" in arch["awards"][0][1] and arch["warning"] for arch in checkpoints)
    woodland = next(arch for arch in preview["arches"] if arch["arch_id"] == 74)
    assert woodland["name"] == "Woodland Sprint Reverse"
    assert "Feather (ID 0)" in woodland["awards"][0][1]
    finish = next(arch for arch in preview["arches"] if arch["arch_id"] == 77)
    assert "95%" in finish["awards"][0][1]
    assert "overlap" in finish["warning"]


def test_new_york_escalators_use_same_race_distances_as_surface_map():
    from shared.surface_map import get_route

    route = get_route(4, 1178708985, mode="race")
    preview = event_route.build_event_route(4, 1178708985, [], [])
    assert len(preview["escalators"]) == 4
    for escalator, source in zip(preview["escalators"], route["escalators"]):
        assert escalator["name"] == source["name"]
        assert escalator["start_km"] == source["start_distance_m"] / 1000
        assert escalator["end_km"] == source["end_distance_m"] / 1000
        assert escalator["trainer_slope_percent"] == pytest.approx(20)
        assert escalator["profile_width"] == pytest.approx(
            (source["end_distance_m"] - source["start_distance_m"]) / (preview["total_km"] * 1000) * 820
        )
        assert len(escalator["map"].split()) >= 2


@pytest.mark.parametrize("tags,expected", [
    (['arch_powerup="11,8"', 'powerup_percent="1,100"'], "Arch override: Anvil (ID 8)"),
    (['arch_powerup="74,0"', 'powerup_percent="1,150,5,-50"'], "150%; Aero (ID 5): -50%"),
    (['arch_powerup="11,123"'], "Unknown powerup (ID 123)"),
    (['arch_powerup="11"'], "Unknown award: unrecognized arch override"),
    (['powerup_percent="1,nope"'], "Unrecognized distribution"),
])
def test_expected_awards_preserve_overrides_raw_values_and_invalid_configuration(tags, expected):
    assert expected in event_route._award(tags, 11)


def test_disabled_and_conflicting_sources_are_not_silently_merged():
    sources = [("Event tags", ['arch_powerup="11,8"']), ("Pen tags", ['arch_powerup="11,0"'])]
    preview = event_route.build_event_route(4, 2898229208, sources, [])
    arch = next(arch for arch in preview["arches"] if arch["arch_id"] == 11)
    assert arch["awards"] == [("Event tags", "Arch override: Anvil (ID 8)"),
                              ("Pen tags", "Arch override: Feather (ID 0)")]
    disabled = event_route.build_event_route(4, 2898229208, sources, ["NO_POWERUPS"])
    assert all(arch["awards"] == [("Event/pen rules", "Powerups disabled (NO_POWERUPS)")]
               and arch["warning"] is None for arch in disabled["arches"])


@pytest.mark.parametrize("tag_sets,rules,expected_ids", [
    ([], [], [11]),
    ([("Event tags", ['powerup_percent="8,100"'])], [], [11]),
    ([("Event tags", ["starting_powerup=8"])], [], [11]),
    ([("Event tags", ['arch_powerup="99,8"'])], [], [11]),
    ([("Event tags", ['arch_powerup="12"'])], [], [11]),
    ([("Event tags", ['arch_powerup="12,8"'])], [], [11, 12]),
    ([("Pen tags", ['arch_powerup="13,123"'])], [], [11, 13]),
    ([("Event tags", ['arch_powerup="0,8"'])], [], [11, 0]),
    ([("Event tags", ['arch_powerup="12,8"']),
      ("Pen tags", ['arch_powerup="13,0"'])], [], [11, 12, 13]),
    ([], ["NO_POWERUPS"], [11]),
])
def test_native_disabled_arches_require_matching_overrides(monkeypatch, tag_sets, rules, expected_ids):
    arches = [
        {"number": number, "effective_id": arch_id, "distance_m": distance,
         "enabled": enabled, "gives_powerup": gives_powerup}
        for number, (arch_id, distance, enabled, gives_powerup) in enumerate([
            (9, 10, False, False),
            (11, 20, True, True),
            (0, 20, True, False),
            (12, 30, False, True),
            (13, 40, True, False),
        ], 1)
    ]
    monkeypatch.setattr(event_route, "_geometry", lambda *args: {"arches": arches})
    preview = event_route.build_event_route(1, 1, tag_sets, rules)
    assert [arch["effective_id"] for arch in preview["arches"]] == expected_ids
    assert [arch["number"] for arch in preview["arches"]] == list(range(1, len(expected_ids) + 1))
    if 0 not in expected_ids:
        assert preview["arches"][0]["warning"] is None
    assert [arch["number"] for arch in arches] == [1, 2, 3, 4, 5]
    assert [arch["effective_id"] for arch in event_route.build_event_route(1, 1, [], [])["arches"]] == [11]


def test_missing_geometry_and_arch_metadata_are_explicit(monkeypatch):
    assert "valid mapId and routeId" in event_route.build_event_route(None, 1, [], [])["error"]
    monkeypatch.setattr(event_route, "get_route", lambda *args, **kwargs: None)
    assert "not available" in event_route.build_event_route(999, 1, [], [])["error"]
    event_route._geometry.cache_clear()
    monkeypatch.setattr(event_route, "get_route", lambda *args, **kwargs: {
        "name": "Below sea level", "route_offset_m": 0, "leadin": None,
        "route": {"d": [0, 100], "alt": [-50, -20], "x": [0, 100], "y": [0, 0]},
        "segments": [],
    })
    monkeypatch.setattr(event_route, "get_world_background", lambda *args: {"background": None})
    monkeypatch.setattr(event_route, "_arch_catalog", lambda: {})
    preview = event_route.build_event_route(999, 1, [], [])
    assert preview["min_altitude"] == -50
    assert preview["max_altitude"] == -20
    assert preview["paths"]["route"]["profile"] == "60.00,230.00 880.00,30.00"
    assert "not available" in preview["arch_error"]
    assert preview["escalators"] == []


@pytest.mark.parametrize("with_leadin", [True, False])
def test_multiple_laps_repeat_profile_and_markers_but_not_leadin(monkeypatch, with_leadin):
    offset = 20 if with_leadin else 0
    leadin = {"d": [0, 10], "alt": [-10, 0], "x": [-10, 0], "y": [0, 0]}
    route = {
        "name": "Test loop", "route_offset_m": offset,
        "leadin": leadin if with_leadin else None,
        "route": {"d": [0, 50, 100], "alt": [0, 20, 0],
                  "x": [0, 50, 0], "y": [0, 0, 0]},
        "segments": [{
            "name": "Sprint", "type": "sprint",
            "start_distance_m": offset + 40, "end_distance_m": offset + 60,
            "path": [{"x": 40, "y": 0}, {"x": 50, "y": 0}],
        }],
        "escalators": [{
            "name": "Lift", "leg": "route", "trainer_slope_scale": 0.2,
            "start_distance_m": offset + 10, "end_distance_m": offset + 30,
        }],
    }
    arches = [
        {"name": "Finish", "entity_name": "Finish", "leg": "route",
         "arch_id": 1, "distance_m": offset, "enabled": True, "gives_powerup": True},
        {"name": "Finish", "entity_name": "Finish", "leg": "route",
         "arch_id": 1, "distance_m": offset + 100, "enabled": True, "gives_powerup": True},
    ]
    if with_leadin:
        route["segments"].insert(0, {
            "name": "Pen sprint", "type": "sprint",
            "start_distance_m": 2, "end_distance_m": 4,
            "path": [{"x": -8, "y": 0}, {"x": -6, "y": 0}],
        })
        route["escalators"].insert(0, {
            "name": "Pen lift", "leg": "leadin", "trainer_slope_scale": 0.1,
            "start_distance_m": 6, "end_distance_m": 8,
        })
        arches.insert(0, {
            "name": "Pen exit", "entity_name": "Pen exit", "leg": "leadin",
            "arch_id": None, "distance_m": 5, "enabled": True, "gives_powerup": True,
        })
    monkeypatch.setattr(event_route, "get_route", lambda *args, **kwargs: route)
    monkeypatch.setattr(event_route, "get_world_background", lambda *args: {"background": None})
    monkeypatch.setattr(event_route, "_arch_catalog", lambda: {"999": {"1": arches}})

    single = event_route.build_event_route(999, 1, [], [])
    preview = event_route.build_event_route(999, 1, [], [], laps=3)
    total = offset + 300
    assert preview["total_km"] == total / 1000
    points = [tuple(map(float, point.split(",")))
              for point in preview["paths"]["route"]["profile"].split()]
    assert [point[0] for point in points] == pytest.approx(
        [60 + distance / total * 820 for distance in
         [offset, offset + 50, offset + 100, offset + 150,
          offset + 200, offset + 250, offset + 300]], abs=0.01)
    low_point = 163.33 if with_leadin else 230
    assert [point[1] for point in points] == [low_point, 30, low_point, 30, low_point, 30, low_point]
    assert preview["paths"]["route"]["map"] == single["paths"]["route"]["map"]
    assert len(preview["paths"]["leadin"]["profile"].split()) == (2 if with_leadin else 0)
    assert [segment["start_km"] for segment in preview["segments"]] == (
        [0.002] if with_leadin else []) + [
        (offset + distance) / 1000 for distance in (40, 140, 240)]
    assert [passage["start_km"] for passage in preview["escalators"]] == (
        [0.006] if with_leadin else []) + [
        (offset + distance) / 1000 for distance in (10, 110, 210)]
    assert [arch["distance_m"] for arch in preview["arches"]] == sorted(
        ([5] if with_leadin else []) + [offset, offset + 100, offset + 200, offset + 300])
    assert [arch["number"] for arch in preview["arches"]] == list(range(1, len(arches) + 3))
    assert preview["arches"][-1]["profile"][0] == pytest.approx(880)
    assert len([arch for arch in preview["arches"] if arch["leg"] == "leadin"]) == int(with_leadin)
    assert event_route.build_event_route(999, 1, [], [])["total_km"] == single["total_km"]


@pytest.mark.parametrize("distance,expected_laps,expected_altitude,expected_arches", [
    (10, 1, -5, []),
    (85, 1, 14, [20]),
    (120, 1, 0, [20, 120]),
    (185, 2, 14, [20, 120]),
])
def test_custom_distance_interpolates_finish_and_limits_geometry(
    monkeypatch, distance, expected_laps, expected_altitude, expected_arches,
):
    route = {
        "name": "Test loop", "route_offset_m": 20,
        "leadin": {"d": [0, 20], "alt": [-10, 0], "x": [-20, 0], "y": [0, 0]},
        "route": {"d": [0, 50, 100], "alt": [0, 20, 0],
                  "x": [0, 50, 0], "y": [0, 0, 0]},
        "segments": [{
            "name": "Sprint", "type": "sprint", "start_distance_m": 60, "end_distance_m": 80,
            "path": [{"x": 40, "y": 0}, {"x": 40, "y": 0}],
        }],
        "escalators": [{
            "name": "Lift", "leg": "route", "trainer_slope_scale": 0.2,
            "start_distance_m": 75, "end_distance_m": 95,
        }],
    }
    arches = [
        {"name": "Finish", "entity_name": "Finish", "leg": "route",
         "arch_id": 1, "distance_m": distance_m, "enabled": True, "gives_powerup": True}
        for distance_m in (20, 120)
    ]
    monkeypatch.setattr(event_route, "get_route", lambda *args, **kwargs: route)
    monkeypatch.setattr(event_route, "get_world_background", lambda *args: {"background": None})
    monkeypatch.setattr(event_route, "_arch_catalog", lambda: {"999": {"1": arches}})

    preview = event_route.build_event_route(999, 1, [], [], laps=3, distance_m=distance)
    assert preview["total_km"] == distance / 1000
    assert preview["laps"] == expected_laps
    leg = "leadin" if distance < 20 else "route"
    finish_x, finish_y = map(float, preview["paths"][leg]["profile"].split()[-1].split(","))
    assert finish_x == 880
    assert finish_y == pytest.approx(
        230 - (expected_altitude - preview["min_altitude"])
        / (preview["max_altitude"] - preview["min_altitude"]) * 200, abs=0.01,
    )
    assert [arch["distance_m"] for arch in preview["arches"]] == expected_arches
    assert (preview["leadin_x"] is None) == (distance < 20)
    assert len(preview["segments"]) == (0 if distance < 80 else expected_laps)
    assert all(segment["end_km"] <= distance / 1000 for segment in preview["segments"])
    if distance in (85, 185):
        assert preview["escalators"][-1]["end_km"] == distance / 1000
        assert preview["escalators"][-1]["profile_end_x"] == 880
    assert event_route.build_event_route(999, 1, [], [], laps=3)["total_km"] == 0.32
    assert route["route"]["d"] == [0, 50, 100]


@pytest.mark.parametrize("distance", [-1, "invalid", float("inf"), float("nan")])
def test_invalid_custom_distance_is_reported(distance):
    preview = event_route.build_event_route(4, 2898229208, [], [], distance_m=distance)
    assert "finite non-negative distance" in preview["error"]


def test_missing_zero_and_invalid_lap_settings_are_handled_explicitly():
    single = event_route.build_event_route(4, 2898229208, [], [])
    for laps in (None, "", 0, "0", 1):
        assert event_route.build_event_route(4, 2898229208, [], [], laps=laps) == single
    for laps in (-1, 1.5, "invalid", True):
        assert "integer lap count" in event_route.build_event_route(4, 2898229208, [], [], laps=laps)["error"]


@pytest.mark.parametrize("finish_adjustment", [0, -0.04])
def test_rolling_highlands_lap_seam_is_one_crossing_despite_rounding(monkeypatch, finish_adjustment):
    from shared.surface_map import get_route

    route = get_route(13, 46799750, mode="race")
    passages = [dict(passage) for passage in event_route._arch_catalog()["13"]["46799750"]]
    passages[-1]["distance_m"] += finish_adjustment
    monkeypatch.setattr(event_route, "_arch_catalog", lambda: {"13": {"46799750": passages}})
    preview = event_route.build_event_route(13, 46799750, [], [], laps=2)
    seam = route["route_offset_m"] + route["route"]["d"][-1]
    crossings = [arch for arch in preview["arches"] if abs(arch["distance_m"] - seam) < 0.1]
    assert len(crossings) == 1
    crossing = crossings[0]
    assert crossing["name"] == "Breakaway Brae"
    assert crossing["lap"] == 1
    assert crossing["distance_m"] == passages[-1]["distance_m"]
    assert crossing["warning"] is None
    assert [arch["lap"] for arch in preview["arches"]] == [0, 1, 1, 1, 2, 2]
    assert [arch["number"] for arch in preview["arches"]] == list(range(1, 7))


@pytest.mark.parametrize("tags,starting_award", [
    ([], "None (no starting_powerup configured)"),
    (['arch_powerup="0,8"', 'powerup_percent="8,100"'], "None (no starting_powerup configured)"),
    (["starting_powerup=8"], "Anvil (ID 8)"),
])
def test_spawning_does_not_award_an_arch_powerup(tags, starting_award):
    preview = event_route.build_event_route(13, 46799750, [("Event tags", tags)], [])
    assert preview["starting_awards"][0][1] == starting_award
    spawn_arch = next(arch for arch in preview["arches"] if arch["distance_m"] == 0)
    assert spawn_arch["awards"] == [("Spawn", "None (spawning does not award an arch powerup)")]
    assert not spawn_arch["warning"] or "not established" not in spawn_arch["warning"]
    crossing = next(arch for arch in preview["arches"] if arch["distance_m"] > 0)
    expected_source = "Event tags" if any(
        tag.startswith(("arch_powerup=", "powerup_percent=")) for tag in tags
    ) else "Default"
    assert crossing["awards"] == [(expected_source, event_route._award(tags, crossing["effective_id"]))]
