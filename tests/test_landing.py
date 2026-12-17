import pytest

import app as app_module


def test_root_robots_txt_preserves_crawler_access():
    response = app_module.app.test_client().get("/robots.txt")

    assert response.status_code == 200
    assert response.mimetype == "text/plain"
    assert response.get_data(as_text=True).splitlines() == ["User-agent: *", "Disallow:"]


@pytest.mark.parametrize("path", ["/apple-touch-icon.png", "/apple-touch-icon-precomposed.png"])
def test_root_apple_touch_icons_serve_existing_png(path):
    client = app_module.app.test_client()
    response = client.get(path)

    assert response.status_code == 200
    assert response.mimetype == "image/png"
    assert response.data.startswith(b"\x89PNG\r\n\x1a\n")
    assert response.data == client.get("/static/img/apple-touch-icon.png").data


@pytest.mark.parametrize("query", ["", "?tab=tools", "?tab=unknown"])
def test_landing_shows_current_tools_by_default(query, monkeypatch):
    monkeypatch.setattr(app_module, "_surface_map_dev_available", lambda: False)

    response = app_module.app.test_client().get(f"/{query}")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert 'href="/" aria-current="page">Tools</a>' in html
    assert 'href="/?tab=archived"' in html
    for path in ("/zrl/leaderboard", "/dirt", "/power-play"):
        assert f'href="{path}"' not in html
    for path in (
        "/bike-comparison", "/race-replay", "/event-inspector", "/surface-map", "/my-activities",
        "/power", "/segment-prs", "/workout-analysis", "/ttt-analysis", "/ride-compare", "/critical-power",
        "/tt-pacing", "/ttt-pacing", "/tt-prediction", "/top-performers",
    ):
        assert f'href="{path}" class="tool-card"' in html
    assert 'href="/surface-map-dev"' not in html
    assert 'href="/top-performers-tt"' not in html


def test_archived_tab_contains_only_archived_tools():
    response = app_module.app.test_client().get("/?tab=archived")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert 'href="/?tab=archived" aria-current="page">Archived</a>' in html
    assert 'href="/" >Tools</a>' in html
    for path in ("/zrl/leaderboard", "/dirt", "/power-play"):
        assert f'href="{path}" class="tool-card"' in html
    assert html.count('class="tool-card"') == 3
    assert "Archived tool:" in html


def test_landing_preserves_dev_tool_and_clears_legacy_authentication(monkeypatch):
    monkeypatch.setattr(app_module, "_surface_map_dev_available", lambda: True)
    client = app_module.app.test_client()

    assert b'Log in with Zwift' not in client.get("/").data
    with client.session_transaction() as session:
        session["tokens"] = {}

    assert b'href="/surface-map-dev"' in client.get("/").data
    for path in ("/", "/?tab=archived"):
        html = client.get(path).get_data(as_text=True)
        assert "Logged in" not in html
    with client.session_transaction() as session:
        assert "tokens" not in session


def test_archived_zrl_page_keeps_existing_url_and_controls(monkeypatch):
    monkeypatch.setattr(app_module, "get_route_info", lambda route_id: None)

    response = app_module.app.test_client().get(
        "/zrl/leaderboard?subgroup_id=7354731")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "ZRL Leaderboard (Archived)" in html
    assert 'href="/?tab=archived" class="back-link"' in html
    assert 'id="subgroup-input" value="7354731"' in html
    assert 'id="load-btn"' in html
    assert 'id="refetch-btn"' in html


@pytest.mark.parametrize("available", [False, True])
def test_dev_timing_arch_endpoint_keeps_local_gate_and_exact_hash_strings(monkeypatch, available):
    from shared import surface_map_dev

    payload = {"mapID": 9, "arches": [{"hash": "-9223372036854775807"}]}
    monkeypatch.setattr(app_module, "_surface_map_dev_available", lambda: available)
    monkeypatch.setattr(surface_map_dev, "get_world_timing_arches", lambda _: payload)

    response = app_module.app.test_client().get("/api/surface_map_dev/world/9/timing-arches")

    assert response.status_code == (200 if available else 404)
    if available:
        assert response.get_json() == payload
