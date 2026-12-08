"""Export dashboard-equivalent peak power from downloaded Zwift activities."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.power_curve import (  # noqa: E402
    build_power_intervals_seconds,
    compute_peak_power_curve,
    format_interval_label,
)
from tools.fetch_zwift_activities import (  # noqa: E402
    DEFAULT_OUTPUT,
    identifier,
    start_time,
    validate_activity,
)

FIELDS = [
    "duration_sec", "duration_label", "peak_power_watts",
    "activity_id", "activity_name", "start_date",
]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def export_peak_power(source: Path, output: Path) -> tuple[Path, Path]:
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError("Activity download is incomplete; finish it before exporting peaks.")
    entries = manifest["activities"]
    if not isinstance(entries, list) or len(entries) != manifest["activityCount"]:
        raise ValueError("Manifest activity count does not match its entries.")
    profile_id = identifier(manifest["profileId"], "profile ID")
    intervals = build_power_intervals_seconds()
    best = {
        sec: {
            "duration_sec": sec, "duration_label": format_interval_label(sec),
            "peak_power_watts": None, "activity_id": None,
            "activity_name": None, "start_date": None,
        }
        for sec in intervals
    }
    rows = []
    seen = set()
    processed = skipped = irregular = 0
    for entry in entries:
        current_id = identifier(entry["id"], "activity ID")
        if current_id in seen:
            raise ValueError(f"Duplicate manifest activity {current_id}.")
        seen.add(current_id)
        if entry["telemetry"] == "unavailable":
            print(f"Warning: skipping activity {current_id}: telemetry unavailable.", file=sys.stderr)
            skipped += 1
            continue
        if entry["telemetry"] != "downloaded":
            raise ValueError(f"Unexpected telemetry status for activity {current_id}.")
        directory = source / "activities" / str(current_id)
        details = json.loads((directory / "activity.json").read_text(encoding="utf-8"))
        validate_activity(details, current_id, profile_id)
        telemetry = json.loads((directory / "telemetry.json").read_text(encoding="utf-8"))
        values = telemetry.get("powerInWatts")
        if not isinstance(values, list):
            raise ValueError(f"Activity {current_id} has no powerInWatts array.")
        if not values:
            print(f"Warning: skipping activity {current_id}: empty power array.", file=sys.stderr)
            skipped += 1
            continue
        power = np.asarray(values, dtype=np.float64)
        if power.ndim != 1 or not np.isfinite(power).all():
            raise ValueError(f"Activity {current_id} has invalid/non-finite power samples; refusing to replace them.")
        times = np.asarray(telemetry["timeInSec"], dtype=np.float64)
        if times.ndim != 1 or len(times) != len(power) or not np.isfinite(times).all():
            raise ValueError(f"Activity {current_id} has invalid or mismatched timestamps.")
        irregular += int(bool(np.any(np.diff(times) != 1)))
        peaks = compute_peak_power_curve(power, intervals)
        metadata = {
            "activity_id": str(current_id),
            "activity_name": details.get("name", ""),
            "start_date": start_time(details).isoformat(),
        }
        for sec in intervals:
            peak = peaks[sec]
            row = {
                "duration_sec": sec, "duration_label": format_interval_label(sec),
                "peak_power_watts": peak, **metadata,
            }
            rows.append(row)
            previous = best[sec]["peak_power_watts"]
            if peak is not None and (previous is None or peak > previous):
                best[sec] = row
        processed += 1
    if not processed:
        raise ValueError("No activities with power data; no CSV files written.")
    if irregular:
        print(
            f"Warning: {irregular} activities have timestamp gaps/irregular spacing. "
            "Matching the dashboard: each power sample counts as one second; "
            "no interpolation or gap filling is applied.",
            file=sys.stderr,
        )
    best_path = output / "peak_power.csv"
    activities_path = output / "activity_peak_power.csv"
    write_csv(best_path, list(best.values()))
    write_csv(activities_path, rows)
    print(
        f"Exported {len(intervals)} durations for {processed} activities "
        f"({skipped} skipped).\n{best_path}\n{activities_path}"
    )
    return best_path, activities_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, help="Defaults to the input directory.")
    args = parser.parse_args(argv)
    source = args.input.resolve()
    export_peak_power(source, args.output.resolve() if args.output else source)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"Peak-power export failed: {error}", file=sys.stderr)
        sys.exit(1)
