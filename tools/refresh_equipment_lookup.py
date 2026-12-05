"""Refresh event equipment signatures from Zwift's public game dictionary."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import requests


SOURCE_URL = "https://www.zwift.com/zwift-web-pages/gamedictionary"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "zwiftdata" / "equipment_lookup.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    response = requests.get(SOURCE_URL, timeout=60)
    response.raise_for_status()
    dictionary = response.json()["GameDictionary"]
    lookup = {
        "_source": SOURCE_URL,
        "_generated": datetime.now(timezone.utc).isoformat(),
    }
    for kind, group, item in [
        ("bike", "BIKEFRAMES", "BIKEFRAME"),
        ("front wheel", "BIKEFRONTWHEELS", "BIKEFRONTWHEEL"),
        ("rear wheel", "BIKEREARWHEELS", "BIKEREARWHEEL"),
    ]:
        entries = dictionary[group][0][item]
        lookup[kind] = {
            entry["$"]["signature"]: entry["$"]["name"] for entry in entries
        }
        if not lookup[kind]:
            raise ValueError(f"No {kind} entries in the game dictionary")
    args.out.write_text(json.dumps(lookup, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(f"Equipment signatures written to {args.out}")


if __name__ == "__main__":
    main()
