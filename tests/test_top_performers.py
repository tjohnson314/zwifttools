import math

import numpy as np
import pytest
from scipy.optimize import brentq

from app import app, _build_top_performers_data
from bike_comparison.bike_data import get_bike_database
from bike_comparison.physics import calculate_power_for_speed, rider_cda
from shared.surface_lookup import surface_types_to_crr


@pytest.mark.parametrize("query", ["", "?bike=tt"])
def test_combined_top_performers_page(query):
    response = app.test_client().get(f"/top-performers{query}")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert html.index('id="roadBtn"') < html.index('id="lvl0Btn"')
    assert html.index('id="ttBtn"') < html.index('id="lvl0Btn"')
    assert 'role="group" aria-labelledby="bikeTypeLabel"' in html
    assert 'src="/static/js/top_performers.js"' in html
    assert "TT-specific" in html
    assert "frame_zi_match" not in html
    assert "speed tests" not in html
    assert "field-test" not in html


def test_legacy_tt_page_redirects_to_combined_tt_mode():
    client = app.test_client()
    response = client.get("/top-performers-tt")

    assert response.status_code == 302
    assert response.headers["Location"] == "/top-performers?bike=tt"
    assert client.get(response.headers["Location"]).status_code == 200


def test_top_performers_datasets_keep_distinct_types_and_shared_reference():
    client = app.test_client()
    road_response = client.get("/api/top_performers")
    tt_response = client.get("/api/top_performers_tt")

    assert road_response.status_code == tt_response.status_code == 200
    road = road_response.get_json()
    tt = tt_response.get_json()
    assert road["frames"] and tt["frames"]
    assert all(frame["type"] != "TT" for frame in road["frames"])
    assert all(frame["type"] == "TT" for frame in tt["frames"])
    assert road["referenceFrame"] == tt["referenceFrame"]
    assert road["referenceWheel"] == tt["referenceWheel"]
    assert any(wheel["cdaTT"] != wheel["cda"] for wheel in tt["wheels"])


def test_factor_one_is_available_in_road_top_performers():
    client = app.test_client()
    road = client.get("/api/top_performers").get_json()
    tt = client.get("/api/top_performers_tt").get_json()

    factor = next(frame for frame in road["frames"] if frame["id"] == "FactorONE2026")
    assert factor["name"] == "Factor ONE"
    assert factor["type"] == "STANDARD"
    assert factor["default"]
    assert all(frame["id"] != "FactorONE2026" for frame in tt["frames"])


@pytest.mark.parametrize("stage,index", [(0, 0), (5, 1)])
def test_tt_top_performers_uses_2026_p5_instead_of_2015(stage, index):
    tt = app.test_client().get("/api/top_performers_tt").get_json()
    p5 = next(frame for frame in tt["frames"] if frame["id"] == "CerveloP52026")
    source = get_bike_database().frames["CerveloP52026"]

    assert p5["name"] == "Cervelo P5 2026"
    assert p5["cda"][index] == pytest.approx(source["framecda_bias_stages"][stage])
    assert p5["weight"][index] == pytest.approx(source["frameweight_g_stages"][stage])
    assert p5["default"]
    assert all(frame["id"] != "CerveloP5" for frame in tt["frames"])


@pytest.mark.parametrize("stage,index", [(0, 0), (5, 1)])
def test_sworks_sl8_uses_its_own_stats_and_outperforms_non_team_lab71(stage, index):
    road = app.test_client().get("/api/top_performers").get_json()
    sworks = next(frame for frame in road["frames"]
                  if frame["name"] == "Specialized S-Works Tarmac SL8")
    lab71 = next(frame for frame in road["frames"]
                 if frame["id"] == "CannondaleSuperSixEVOLAB712024")
    source = get_bike_database().frames["SWorksTarmacSL82024"]

    assert sworks["id"] == source["frameid"]
    assert sworks["cda"][index] == pytest.approx(source["framecda_bias_stages"][stage])
    assert sworks["weight"][index] == pytest.approx(source["frameweight_g_stages"][stage])
    assert sworks["cda"][index] < lab71["cda"][index]
    assert sworks["weight"][index] < lab71["weight"][index]


@pytest.mark.parametrize("endpoint", ["/api/top_performers", "/api/top_performers_tt"])
def test_dt_swiss_65_remains_available_but_unchecked_by_default(endpoint):
    data = app.test_client().get(endpoint).get_json()
    wheel = next(wheel for wheel in data["wheels"] if wheel["id"] == "DTSwiss|ARC1100DICUT65")
    assert not wheel["default"]


def test_source_upgrade_definitions_are_downloadable():
    response = app.test_client().get("/data/game_upgrades.json")

    assert response.status_code == 200
    assert "attachment" in response.headers["Content-Disposition"]
    data = response.get_json()
    assert data["zwift_version"]
    assert data["config"]["levelup_configs"]
    assert data["levelup_configs"]
    assert all(len(definition["levelups"]) == 5 for definition in data["levelup_configs"].values())


def test_internal_zi_mapping_is_not_downloadable():
    response = app.test_client().get("/data/frame_zi_match.json")

    assert response.status_code == 404


def contour_conditions():
    return dict(gradient=5, weight=75, height=180, power=250, surface='Tarmac',
                xMin=-0.02, xMax=0.07, yMin=-2000, yMax=5000)


@pytest.mark.parametrize("upgrade_level", [0, 5])
@pytest.mark.parametrize("gradient,surface,draft_fraction", [
    (0, 'Tarmac', 0), (5, 'Dirt', 0), (-8, 'Tarmac', 0),
    (0, 'Tarmac', 0.5), (5, 'Dirt', 1), (-8, 'Tarmac', 1),
])
def test_speed_contours_match_shared_physics_and_cover_each_tenth_kph(gradient, surface, draft_fraction, upgrade_level):
    conditions = contour_conditions()
    conditions.update(gradient=gradient, surface=surface, upgrade_level=upgrade_level)
    if draft_fraction:
        conditions['draft_fraction'] = draft_fraction
    response = app.test_client().post('/api/top_performers/contours', json=conditions)
    assert response.status_code == 200
    contours = response.get_json()['contours']
    assert contours
    ref = _build_top_performers_data()
    ref_cda = ref['referenceFrame']['cda'] + ref['referenceWheel']['cda']
    ref_mass = (ref['referenceFrame']['weight'] + ref['referenceWheel']['weight']) / 1000
    crr = surface_types_to_crr(np.array([surface]))[0]
    bike = get_bike_database().get_bike_stats(
        'FactorONE2026', 'dtswissarc1100dicut85disc', upgrade_level)
    crr -= bike.crr_reduction

    def power(speed, x, y):
        return calculate_power_for_speed(speed, gradient / 100, 75,
                                         ref_mass - y / 1000,
                                         (rider_cda(1.8, 75) + ref_cda - x) * (1 - 0.4 * draft_fraction), crr)

    corner_speeds = [brentq(lambda v: power(v, x, y) - 250, 0, 1000) * 3.6
                     for x in (conditions['xMin'], conditions['xMax'])
                     for y in (conditions['yMin'], conditions['yMax'])]
    assert [c['speed'] for c in contours] == [
        tenth / 10 for tenth in range(math.ceil(min(corner_speeds) * 10),
                                     math.floor(max(corner_speeds) * 10) + 1)]
    for contour in contours:
        assert len(contour['data']) == 2
        for point in contour['data']:
            assert conditions['xMin'] <= point['x'] <= conditions['xMax']
            assert conditions['yMin'] <= point['y'] <= conditions['yMax']
            assert power(contour['speed'] / 3.6, point['x'], point['y']) == pytest.approx(250)


def test_curated_frames_share_the_reference_rolling_resistance_upgrade():
    db = get_bike_database()
    reference = db.frames['Zwift_Carbon']['framecrr_reduction_stages']
    for variant in ('road', 'tt'):
        for frame in _build_top_performers_data(variant)['frames']:
            assert db.frames[frame['id']]['framecrr_reduction_stages'] == reference


@pytest.mark.parametrize("changes", [
    {'weight': 0}, {'height': -1}, {'power': 0}, {'gradient': True},
    {'surface': 'Unknown'}, {'surface': []}, {'xMax': -0.03}, {'xMax': 1},
    {'yMax': 100000}, {'power': '250'},
    {'draft_fraction': -0.01}, {'draft_fraction': 1.01}, {'draft_fraction': True},
    {'draft_fraction': '0.5'}, {'draft_fraction': None},
    {'draft_fraction': float('nan')}, {'draft_fraction': float('inf')},
    {'upgrade_level': True}, {'upgrade_level': 3}, {'upgrade_level': 5.0},
    {'upgrade_level': '5'}, {'upgrade_level': None},
])
def test_invalid_contour_conditions_are_reported(changes):
    conditions = contour_conditions()
    conditions.update(changes)
    response = app.test_client().post('/api/top_performers/contours', json=conditions)
    assert response.status_code == 400
    assert response.get_json()['error']


def test_contours_are_vertical_when_mass_has_no_effect(monkeypatch):
    monkeypatch.setattr('shared.surface_lookup.surface_types_to_crr',
                        lambda surfaces: np.zeros(len(surfaces)))
    conditions = contour_conditions()
    conditions['gradient'] = 0
    response = app.test_client().post('/api/top_performers/contours', json=conditions)
    assert response.status_code == 200
    contours = response.get_json()['contours']
    assert contours
    for contour in contours:
        start, end = contour['data']
        assert start['x'] == end['x']
        assert start['y'] == conditions['yMin']
        assert end['y'] == conditions['yMax']
