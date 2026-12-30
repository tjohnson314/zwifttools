import json
from pathlib import Path

import pytest

from bike_comparison.bike_data import BikeDatabase, _WHEEL_FRAME_TYPES, _slug


@pytest.fixture(scope="module")
def db():
    return BikeDatabase()


def _test_bike_database(tmp_path, monkeypatch, db, frames):
    (tmp_path / "game_frames.json").write_text(json.dumps(frames))
    (tmp_path / "game_wheels.json").write_text("[]")
    (tmp_path / "game_upgrades.json").write_text(json.dumps({
        "levelup_configs": db.upgrade_definitions,
    }))
    monkeypatch.setattr(BikeDatabase, "DATA_DIR", tmp_path)
    return BikeDatabase()


@pytest.mark.parametrize("component,allowed", [
    ({"weight_g": 0}, False),
    ({"weight_g": 1000, "weight_g_v2": 0}, False),
    ({"weight_g": 0, "weight_g_v2": 1000}, True),
    ({"weight_g": -1}, True),
    ({}, True),
])
def test_allowed_bikes_filter_only_zero_effective_frame_component_weight(
        db, tmp_path, monkeypatch, component, allowed):
    frame = {"folder": "Test", "make": "Test", "name": "Bike", "type": "STANDARD",
             "components": {"frame": component, "fork": {"weight_g": 0}},
             "frameset_weight_g_effective": 830, "frameset_cda_bias_effective": 0}
    database = _test_bike_database(tmp_path, monkeypatch, db, [frame])

    assert ("Test" in database.frames) == allowed
    assert (database.get_bike_stats("Test", None) is not None) == allowed
    assert any(frame_id == "Test" for frame_id, _ in database.bikes) == allowed


def test_extraction_reports_excluded_frames_without_discarding_raw_stats(capsys):
    from tools import extract_zwift_bikes as extractor

    configs = {folder: {"refs": {"frame": f"{folder}.xml"}}
               for folder in ("Placeholder", "Ready")}
    index = {
        f"{folder}.xml": (
            f"<Component><WeightGrams>{weight}</WeightGrams>"
            "<CdABias>0</CdABias></Component>"
        ).encode()
        for folder, weight in (("Placeholder", 0), ("Ready", 1000))
    }

    frames = extractor.extract_frames("assets", configs, index)

    assert len(frames) == 2
    assert frames[0]["components"]["frame"]["weight_g"] == 0
    assert capsys.readouterr().out == (
        "frames excluded from allowed options (zero frame component weight): Placeholder\n"
    )


def test_frame_api_excludes_placeholder_but_keeps_zero_weight_forks(monkeypatch, tmp_path, db):
    import app as app_module

    raw_frames = [
        {"folder": folder, "type": "STANDARD",
         "components": {"frame": {"weight_g": weight}, "fork": {"weight_g": 0}},
         "frameset_weight_g_effective": weight, "frameset_cda_bias_effective": 0}
        for folder, weight in (("Placeholder", 0), ("Ready", 1000))
    ]
    database = _test_bike_database(tmp_path, monkeypatch, db, raw_frames)
    monkeypatch.setattr(app_module, "get_db", lambda: database)
    monkeypatch.setattr(app_module, "get_bike_stats", database.get_bike_stats)
    client = app_module.app.test_client()
    frames = {frame["id"] for frame in client.get("/api/frames").get_json()}
    assert frames == {"Ready"}
    assert client.get("/api/bike_stats?frame_id=Placeholder").status_code == 404
    assert client.get("/api/bike_stats?frame_id=Ready").status_code == 200


def test_bike_extraction_preserves_localized_variants_and_their_components(monkeypatch, capsys):
    from tools import extract_zwift_bikes as extractor

    localization = b'''<?xml version="1.0"?><VERSION>0</VERSION><ZL>
        <Entry LOC_ID="LOC_BASE"><EN value="Aeroad 2024"/></Entry>
        <Entry LOC_ID="LOC_VARIANT"><EN value="MyCanyon Opus - Felipe Pantone"/></Entry>
        </ZL>'''
    def config(key, frame, price):
        return f'''<Bike><Make>Canyon</Make><Name>InternalName</Name>
            <NameLoc>{key}</NameLoc><Price>{price}</Price><Type>STANDARD</Type>
            <Frame>data/bikes/Frames/CanyonAeroad2024/{frame}.xml</Frame></Bike>'''.encode()

    entries = {
        "bikes/CanyonAeroadPantone2025Config.xml": config("LOC_VARIANT", "frameSRAM", 1750000),
        "bikes/CanyonAeroad2024Config.xml": config("LOC_BASE", "frame", 1100000),
        "bikes/CanyonAeroadLiteralConfig.xml": config("Aeroad / SRAM", "frame", 1200000),
        "bikes/CanyonAeroadUnknownConfig.xml": config("LOC_MISSING", "frame", 1300000),
    }
    monkeypatch.setattr(extractor, "read_wad_entries", lambda path, **kwargs:
                        {"Localization/Localization.xml": localization}
                        if path.endswith("global.wad") else
                        {"Entitlements/entitlements.json": b'{"entitlements":[]}'}
                        if path.endswith("globalproj.wad") else entries)
    monkeypatch.setattr(extractor, "decrypt", lambda data: data.decode())
    configs = extractor.build_bike_configs("assets")
    index = {
        "bikes/frames/canyonaeroad2024/frame.xml":
            b"<Component><WeightGrams>1000</WeightGrams><CdABias>0.01</CdABias></Component>",
        "bikes/frames/canyonaeroad2024/framesram.xml":
            b"<Component><WeightGrams>900</WeightGrams><CdABias>0.02</CdABias></Component>",
    }
    frames = {frame["folder"]: frame for frame in extractor.extract_frames("assets", configs, index)}
    assert len(frames) == 4
    assert frames["CanyonAeroad2024"]["display_name"] == "Aeroad 2024"
    variant = frames["CanyonAeroadPantone2025"]
    assert variant["display_name"] == "MyCanyon Opus - Felipe Pantone"
    assert variant["source_frame_folder"] == "CanyonAeroad2024"
    assert variant["price"] == 1750000
    assert variant["frameset_weight_g_effective"] == 900
    assert variant["frameset_cda_bias_effective"] == .02
    assert frames["CanyonAeroadLiteral"]["display_name"] == "Aeroad / SRAM"
    assert frames["CanyonAeroadUnknown"]["display_name"] is None
    assert "LOC_MISSING" in capsys.readouterr().err


@pytest.mark.parametrize("name_loc,garage_key,category,expected", [
    ("LOC_OLD", "LOC_GARAGE", "CYCLING_BIKE", "Garage bike"),
    ("LOC_BASE", "LOC_GARAGE", "CYCLING_BIKE", "Original bike"),
    ("Literal name", "LOC_GARAGE", "CYCLING_BIKE", "Literal name"),
    ("LOC_OLD", "LOC_MISSING", "CYCLING_BIKE", None),
    ("LOC_OLD", "LOC_GARAGE", "CYCLING_WHEEL", None),
])
def test_bike_names_fall_back_to_entitlement_garage_localization(
        monkeypatch, capsys, name_loc, garage_key, category, expected):
    from tools import extract_zwift_bikes as extractor

    localization = b'''<ZL>
        <Entry LOC_ID="LOC_BASE"><EN value="Original bike"/></Entry>
        <Entry LOC_ID="LOC_GARAGE"><EN value="Garage bike"/></Entry>
        </ZL>'''
    registry = {"entitlements": [{
        "category": category,
        "associatedPaths": [r"data\BIKES\TestBikeConfig.xml"],
        "unlockData": {"garageName": garage_key},
    }]}
    archives = {
        "global.wad": {"Localization/Localization.xml": localization},
        "globalproj.wad": {"Entitlements/entitlements.json": json.dumps(registry).encode()},
        "bikes_config.wad": {
            "bikes/TestBikeConfig.xml": (
                f"<Bike><NameLoc>{name_loc}</NameLoc>"
                "<Frame>data/bikes/Frames/TestBike/frame.xml</Frame></Bike>"
            ).encode(),
        },
    }
    monkeypatch.setattr(extractor, "read_wad_entries",
                        lambda path, **kwargs: archives[Path(path).name])
    monkeypatch.setattr(extractor, "decrypt", lambda data: data.decode())

    config = extractor.build_bike_configs("assets")["TestBike"]

    assert config["display_name"] == expected
    assert config["name_loc"] == name_loc
    assert ("LOC_OLD" in capsys.readouterr().err) == (expected is None)


@pytest.mark.parametrize("reference_kind", ["xml", "model", "alias"])
@pytest.mark.parametrize("bike_kind", ["halo", "integrated", "shared"])
def test_custom_wheel_extraction_drives_ownership(
        monkeypatch, tmp_path, db, reference_kind, bike_kind):
    from tools import extract_zwift_bikes as extractor

    wheel_dir = "bikes/Wheels/Test/Custom"
    refs = {
        "xml": [f"{wheel_dir}/{side}.xml" for side in ("Front", "Rear")],
        "model": [f"{wheel_dir}/Model{side}.gde" for side in ("Front", "Rear")],
        "alias": [f"bikes/Legacy/{side}.gde" for side in ("Front", "Rear")],
    }
    front_ref, rear_ref = refs[reference_kind]
    config = f"""<Bike><Make>Test</Make><Name>Custom</Name><Type>STANDARD</Type>
        <HaloBike>{str(bike_kind == 'halo').upper()}</HaloBike>
        <Frame>data/bikes/Frames/TestBike/frame.xml</Frame>
        <CustomFrontWheelHash>data/{front_ref}</CustomFrontWheelHash>
        <CustomRearWheelHash>{rear_ref}</CustomRearWheelHash></Bike>""".encode()
    registry = "<bikeComponents>" + "".join(
        f'<bikeComponent type="{side.upper()}_WHEEL" filePath="{refs["xml"][i]}" '
        f'overrideHashName="{refs["alias"][i]}" pairingHashes="{refs["alias"][1]}"/>'
        for i, side in enumerate(("Front", "Rear"))
    ) + "</bikeComponents>"
    entries = {
        "bikes/TestBikeConfig.xml": config,
        "bikes/Components/BikeComponents.xml": registry.encode(),
    }
    if bike_kind == "shared":
        entries["bikes/SecondBikeConfig.xml"] = config
    wheel_name = "LOC_BIKE_TEST" if bike_kind == "integrated" else "LOC_WHEELNAME_TEST"
    wheels = {
        refs["xml"][i]: f"""<Component><Name>{wheel_name}</Name>
            <Model>{refs["model"][i]}</Model><WeightGrams>500</WeightGrams>
            <CdABias>-0.001</CdABias></Component>""".encode()
        for i in range(2)
    }
    monkeypatch.setattr(extractor, "read_wad_entries", lambda path, **kwargs:
                        {"Localization/Localization.xml": b"<ZL></ZL>"}
                        if path.endswith("global.wad") else
                        {"Entitlements/entitlements.json": b'{"entitlements":[]}'}
                        if path.endswith("globalproj.wad") else
                        wheels if path.endswith("data.wad") else entries)
    monkeypatch.setattr(extractor, "decrypt", lambda data: data.decode())
    configs = extractor.build_bike_configs("assets")
    frames = extractor.extract_frames("assets", configs, {
        "bikes/frames/testbike/frame.xml":
            b"<Component><WeightGrams>1000</WeightGrams><CdABias>0</CdABias></Component>",
    })
    extracted_wheels = extractor.extract_wheels("assets")
    (tmp_path / "game_frames.json").write_text(json.dumps(frames))
    (tmp_path / "game_wheels.json").write_text(json.dumps(extracted_wheels))
    (tmp_path / "game_upgrades.json").write_text(json.dumps({
        "levelup_configs": db.upgrade_definitions,
    }))
    monkeypatch.setattr(BikeDatabase, "DATA_DIR", tmp_path)
    database = BikeDatabase()

    wheel_id, wheel = next(iter(database.wheels.items()))
    assert wheel["wheelownerframeid"] == (None if bike_kind == "shared" else "TestBike")
    assert database.get_bike_stats("TestBike", wheel_id) is not None
    if bike_kind == "shared":
        assert database.get_bike_stats("SecondBike", wheel_id) is not None
    else:
        assert {wid for fid, wid in database.bikes if fid == "TestBike"} == {wheel_id}
        assert database.get_bike_stats("TestBike", None) is None


def test_missing_halo_wheel_reference_is_an_explicit_error(monkeypatch, db):
    read_json = db._read_json
    frames = read_json(db.GAME_FRAMES)
    baracchi = next(frame for frame in frames if frame.get("folder") == "CerveloBaracchi")
    baracchi["custom_front_wheel"] = "bikes/missing.xml"
    monkeypatch.setattr(BikeDatabase, "_read_json", lambda self, name:
                        frames if name == db.GAME_FRAMES else read_json(name))

    with pytest.raises(ValueError, match="Missing custom wheelset for Halo bike: CerveloBaracchi"):
        BikeDatabase()


def test_frame_selector_api_uses_game_variant_names(monkeypatch, db):
    import app as app_module

    monkeypatch.setattr(app_module, "get_db", lambda: db)
    frames = {frame["id"]: frame for frame in
              app_module.app.test_client().get("/api/frames").get_json()}
    expected = {
        "CanyonAeroad2024": "Canyon Aeroad 2024",
        "CanyonAeroadFabrio2025": "Canyon MyCanyon Fabrio - Gold Dust",
        "CanyonAeroad2025": "Canyon MyCanyon Mano - Carina Red",
        "CanyonAeroadPantone2025": "Canyon MyCanyon Opus - Felipe Pantone",
        "CanyonAeroadSRAM2024": "Canyon Aeroad 2024 / SRAM",
    }
    for frame_id, name in expected.items():
        assert frames[frame_id]["name"] == name
        setup = db.get_bike_stats(frame_id, None)
        assert setup is not None
        assert setup.frame_name == name


@pytest.mark.parametrize("level", [0, 3, 5])
def test_lightning_aero_socks_reduce_total_drag_without_changing_components(db, level):
    stock = db.get_bike_stats("Zwift_Carbon", None, level)
    socks = db.get_bike_stats("Zwift_Carbon", None, level, lightning_aero_socks=True)
    restored = db.get_bike_stats("Zwift_Carbon", None, level, lightning_aero_socks=False)
    assert stock is not None and socks is not None
    assert socks.cda == pytest.approx(stock.cda - .003)
    assert socks.cda_bias == pytest.approx(stock.cda_bias - .003)
    for field in ("weight_kg", "frame_cda_bias", "wheel_cda_bias", "crr_reduction"):
        assert getattr(socks, field) == getattr(stock, field)
    assert restored == stock


def test_bike_stats_api_applies_optional_socks_to_summary(db):
    import app as app_module

    client = app_module.app.test_client()
    url = "/api/bike_stats?frame_id=Zwift_Carbon&upgrade_level=3"
    stock = client.get(url).get_json()
    socks = client.get(url + "&lightning_aero_socks=true").get_json()
    unchecked = client.get(url + "&lightning_aero_socks=false").get_json()
    assert socks["cda"] == pytest.approx(stock["cda"] - .003)
    assert socks["cda_bias"] == pytest.approx(stock["cda_bias"] - .003)
    assert socks["weight_kg"] == stock["weight_kg"]
    assert unchecked == stock


@pytest.mark.parametrize("path", ["distance_highend", "elevation_highend", "time_highend"])
def test_drivetrain_upgrade_only_changes_rolling_resistance(db, path):
    raw = json.loads((db.DATA_DIR / db.GAME_FRAMES).read_text(encoding="utf-8-sig"))
    frame_id = next(frame["folder"] for frame in raw if frame.get("level_up") == path
                    and not any(w["wheelownerframeid"] == frame["folder"] for w in db.wheels.values()))
    wheel_id = next(wheel_id for wheel_id, wheel in db.wheels.items()
                    if db._wheel_fits_frame(db.frames[frame_id], wheel))
    before = db.get_bike_stats(frame_id, wheel_id, 2)
    after = db.get_bike_stats(frame_id, wheel_id, 3)
    assert before is not None and after is not None

    assert after.cda_bias == before.cda_bias
    assert after.weight_kg == before.weight_kg
    assert after.wheel_cda_bias == before.wheel_cda_bias
    assert after.wheel_weight_g == before.wheel_weight_g
    assert before.crr_reduction == 0
    assert after.crr_reduction == pytest.approx(.0003)


def test_packaged_rewards_replace_baked_frame_ladders_and_do_not_clip_stats(db, tmp_path, monkeypatch):
    frame = {"folder": "Test", "make": "Test", "name": "Bike", "type": "STANDARD",
             "level_up": "distance_entry", "frameset_weight_g_effective": 100,
             "frameset_cda_bias_effective": 0,
             "upgrades": [{"weight_g_effective": 9999, "cda_bias_effective": 9999}]}
    (tmp_path / "game_frames.json").write_text(json.dumps([frame]))
    (tmp_path / "game_wheels.json").write_text("[]")
    (tmp_path / "game_upgrades.json").write_text(json.dumps({
        "levelup_configs": {"distance_entry": db.upgrade_definitions["distance_entry"]},
    }))
    monkeypatch.setattr(BikeDatabase, "DATA_DIR", tmp_path)
    database = BikeDatabase()

    stage3 = database.get_bike_stats("Test", None, 3)
    stage5 = database.get_bike_stats("Test", None, 5)
    assert stage3 is not None and stage5 is not None
    assert stage3.cda_bias == -.004
    assert stage3.frame_weight_g == -500
    assert stage5.cda_bias == stage3.cda_bias
    assert stage5.weight_kg == stage3.weight_kg
    assert stage5.crr_reduction == stage3.crr_reduction


@pytest.mark.parametrize("frame_type,wheel_type", [
    ("Standard", "Standard,TT"), ("TT", "Standard,TT"),
    ("Gravel", "Gravel"), ("MTB", "MTB"),
])
def test_wheels_only_fit_their_bike_category(db, frame_type, wheel_type):
    frame_id = next(key for key, frame in db.frames.items() if frame["frametype"] == frame_type
                    and not any(wheel["wheelownerframeid"] == key for wheel in db.wheels.values()))
    for wheel_id, wheel in db.wheels.items():
        if wheel["wheelownerframeid"]:
            continue
        compatible = wheel["wheelfitsframe"] == wheel_type
        assert (db.get_bike_stats(frame_id, wheel_id) is not None) == compatible
        assert ((frame_id, wheel_id) in db.bikes) == compatible


def test_known_off_road_wheels_publish_the_correct_compatibility(db):
    for (brand, model), frame_type in _WHEEL_FRAME_TYPES.items():
        wheel = db.wheels[_slug(f"{brand}{model}")]
        assert wheel["wheelfitsframe"] == frame_type


def test_baracchi_only_accepts_its_dedicated_wheels(db):
    frame_id = "CerveloBaracchi"
    wheel_id = "zippzippcervelobaracchi"

    assert db.wheels[wheel_id]["wheelownerframeid"] == frame_id
    assert {wid for fid, wid in db.bikes if fid == frame_id} == {wheel_id}
    assert db.get_bike_stats(frame_id, wheel_id) is not None
    assert db.get_bike_stats(frame_id, None) is None
    for other_id in db.wheels:
        if other_id != wheel_id:
            assert db.get_bike_stats(frame_id, other_id) is None
    assert db.get_bike_stats("Zwift_Carbon", wheel_id) is None


def test_fixed_wheels_remain_exclusive_to_their_owner(db):
    road_id = next(key for key, frame in db.frames.items() if frame["frametype"] == "Standard"
                   and not any(wheel["wheelownerframeid"] == key for wheel in db.wheels.values()))
    road_wheel = next(key for key, wheel in db.wheels.items()
                      if wheel["wheelfitsframe"] == "Standard,TT" and not wheel["wheelownerframeid"])
    for wheel_id, wheel in db.wheels.items():
        owner = wheel["wheelownerframeid"]
        if owner not in db.frames:
            continue
        assert db.get_bike_stats(owner, wheel_id) is not None
        assert db.get_bike_stats(owner, road_wheel) is None
        assert db.get_bike_stats(road_id, wheel_id) is None
        assert (road_id, wheel_id) not in db.bikes


def test_wheel_api_exposes_category_filters_and_stats_reject_invalid_pairs(monkeypatch, db):
    import app as app_module

    monkeypatch.setattr(app_module, "get_db", lambda: db)
    client = app_module.app.test_client()
    wheels = client.get("/api/wheels").get_json()
    gravel = next(wheel for wheel in wheels if wheel["fitsFrame"] == "Gravel")
    road = next(wheel for wheel in wheels if wheel["fitsFrame"] == "Standard,TT"
                and not wheel["exclusiveFrameId"])
    gravel_frame = next(key for key, frame in db.frames.items() if frame["frametype"] == "Gravel")
    road_frame = "Zwift_Carbon"

    assert client.get(f'/api/bike_stats?frame_id={road_frame}&wheel_id={gravel["id"]}').status_code == 404
    assert client.get(f'/api/bike_stats?frame_id={gravel_frame}&wheel_id={road["id"]}').status_code == 404
    assert client.get(f'/api/bike_stats?frame_id={gravel_frame}&wheel_id={gravel["id"]}').status_code == 200


@pytest.mark.parametrize("route,prefixes", [
    ("/bike-comparison", ["actual", "alt"]),
    ("/tt-pacing", ["bike"]),
    ("/ttt-pacing", ["bike"]),
    ("/workout-route", ["bike"]),
])
def test_bike_pages_render_all_shared_summary_fields(route, prefixes):
    import app as app_module

    response = app_module.app.test_client().get(route)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert html.count('class="bike-summary"') == len(prefixes)
    for prefix in prefixes:
        fields = [f'id="{prefix}{suffix}"' for suffix in ("Weight", "Cda", "Crr")]
        assert all(html.count(field) == 1 for field in fields)
        assert [html.index(field) for field in fields] == sorted(html.index(field) for field in fields)


@pytest.mark.parametrize("level,expected", [(2, 0), (3, .0003)])
@pytest.mark.parametrize("socks", [False, True])
def test_best_bike_results_include_source_resistance_reduction(monkeypatch, db, level, expected, socks):
    import app as app_module

    key = ("Zwift_Carbon", "")
    monkeypatch.setattr(app_module, "get_db", lambda: db)
    monkeypatch.setattr(app_module, "get_bike_stats", db.get_bike_stats)
    monkeypatch.setattr(app_module, "_filter_bike_combos", lambda *args: [(key, db.bikes[key])])
    response = app_module.app.test_client().post("/api/best_bikes", json={
        "upgrade_level": level,
        "lightning_aero_socks": socks,
        "actual_bike": {"frame_id": key[0], "wheel_id": key[1], "upgrade_level": level},
        "telemetry": {
            "time_sec": list(range(32)), "power_watts": [250.] * 32,
            "speed_mps": [10.] * 32, "distance_km": [index * .01 for index in range(32)],
        },
    })

    assert response.status_code == 200
    results = response.get_json()["best_bikes"]
    assert len(results) == 1
    assert results[0]["crr_reduction"] == expected
    assert results[0]["is_actual"] == (not socks)
    stock = db.get_bike_stats(*key, level)
    assert results[0]["cda_bias"] == pytest.approx(round(stock.cda_bias - (.003 if socks else 0), 4))


@pytest.mark.parametrize("endpoint", ["/api/tt_pacing_plan", "/api/ttt_pacing_plan"])
@pytest.mark.parametrize("frame_type,wheel_type", [("Standard", "Gravel"), ("Gravel", "Standard,TT")])
def test_planner_apis_reject_incompatible_wheels(monkeypatch, db, endpoint, frame_type, wheel_type):
    import app as app_module

    monkeypatch.setattr(app_module, "get_db", lambda: db)
    frame_id = next(key for key, frame in db.frames.items() if frame["frametype"] == frame_type)
    wheel_id = next(key for key, wheel in db.wheels.items()
                    if wheel["wheelfitsframe"] == wheel_type and not wheel["wheelownerframeid"])
    response = app_module.app.test_client().post(endpoint, json={
        "route_name": "Jungle Circuit", "frame_id": frame_id, "wheel_id": wheel_id,
        "rider_weight_kg": 75.0, "rider_height_cm": 180.0, "avg_power_watts": 250.0,
        "riders": [{"name": f"R{index}", "height_cm": 180.0, "weight_kg": 75.0,
                    "cp_w": 250.0, "w_prime_kj": 20.0} for index in range(4)],
    })

    assert response.status_code == 400
    assert "frame/wheel" in response.get_json()["error"]


@pytest.mark.parametrize("road_styles", [None, {6: {42: {"d": "DIRT", "s": []}}}])
def test_sauce_data_builder_refreshes_mods(monkeypatch, tmp_path, db, road_styles):
    from tools import build_power_breakdown_data as builder

    assert {Path(mod_dir).name for mod_dir in builder.MOD_DIRS} == {
        "sauce_mod_power_breakdown", "sauce_mod_nearby_draft",
    }
    mod_dirs = [tmp_path / Path(mod_dir).name for mod_dir in builder.MOD_DIRS]
    model_mod_dirs = [tmp_path / Path(mod_dir).name for mod_dir in builder.MODEL_MOD_DIRS]
    assert set(model_mod_dirs) == {*mod_dirs, tmp_path / "sauce_mod_draft_walkthrough"}
    for mod_dir in model_mod_dirs:
        mod_dir.mkdir()
    for mod_dir in mod_dirs:
        (mod_dir / "road-styles.mjs").write_text("existing road data\n", encoding="utf-8")
    monkeypatch.setattr(builder, "MOD_DIRS", mod_dirs)
    monkeypatch.setattr(builder, "MODEL_MOD_DIRS", model_mod_dirs)
    monkeypatch.setattr(builder, "get_bike_database", lambda: db)
    monkeypatch.setattr(builder, "build_road_styles", lambda style_map: road_styles)

    builder.main()

    models = [(mod_dir / "bike-model.mjs").read_text(encoding="utf-8") for mod_dir in model_mod_dirs]
    assert len(set(models)) == 1
    bike_setup = (Path(builder.ROOT) / "shared" / "sauce_bike_setup.mjs").read_bytes()
    assert all((mod_dir / "bike-setup.mjs").read_bytes() == bike_setup for mod_dir in model_mod_dirs)
    assert not (tmp_path / "sauce_mod_draft_walkthrough" / "road-styles.mjs").exists()
    model = json.loads(models[0].split("export const MODEL = ", 1)[1].removesuffix(";\n"))
    assert model["frames"] == builder.build_frames(db)
    assert model["wheels"] == builder.build_wheels(db)
    assert model["constants"]["AIR_DENSITY"] == builder.AIR_DENSITY
    assert model["constants"]["DRIVETRAIN_LOSS"] == builder.DRIVETRAIN_LOSS
    assert model["crr"] == builder.build_crr_table()
    assert model["styleMap"] == builder.build_style_map()

    roads = [(mod_dir / "road-styles.mjs").read_text(encoding="utf-8") for mod_dir in mod_dirs]
    assert roads[0] == roads[1]
    if road_styles is None:
        assert roads[0] == "existing road data\n"
    else:
        actual = json.loads(roads[0].split("export const ROAD_STYLES = ", 1)[1].removesuffix(";\n"))
        assert actual == json.loads(json.dumps(road_styles))