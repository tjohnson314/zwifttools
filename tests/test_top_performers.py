import pytest

from app import app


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
    assert not factor["default"]
    assert all(frame["id"] != "FactorONE2026" for frame in tt["frames"])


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
