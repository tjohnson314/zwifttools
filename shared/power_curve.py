"""Power-duration calculations shared by the dashboard and offline exports."""

import numpy as np


def build_power_intervals_seconds():
    """Build the duration list requested for the power profile chart."""
    intervals = []

    def add_range(start_sec, end_sec, step_sec):
        for sec in range(start_sec, end_sec + 1, step_sec):
            intervals.append(sec)

    add_range(1, 30, 1)
    add_range(30, 60, 5)
    add_range(60, 120, 10)
    add_range(120, 600, 30)
    add_range(600, 1200, 60)
    add_range(1200, 3600, 120)
    add_range(3600, 7200, 300)

    # Preserve order while removing boundary duplicates between ranges.
    deduped = []
    seen = set()
    for sec in intervals:
        if sec not in seen:
            deduped.append(sec)
            seen.add(sec)
    return deduped


def format_interval_label(seconds):
    """Format interval durations for chart labels."""
    if seconds < 60:
        return f"{seconds}s"
    if seconds % 60 == 0:
        return f"{seconds // 60}m"
    mins = seconds // 60
    secs = seconds % 60
    return f"{mins}m{secs:02d}s"


def compute_peak_power_curve(power_values, intervals_seconds):
    """Compute best average power for each interval via a prefix-sum window scan."""
    power = np.asarray(power_values, dtype=np.float64)
    if power.size == 0:
        return {sec: None for sec in intervals_seconds}

    power = np.nan_to_num(power, nan=0.0, posinf=0.0, neginf=0.0)
    prefix = np.concatenate(([0.0], np.cumsum(power)))

    peaks = {}
    n = power.size
    for sec in intervals_seconds:
        if sec <= 0 or n < sec:
            peaks[sec] = None
            continue

        window_sums = prefix[sec:] - prefix[:-sec]
        peaks[sec] = float(np.max(window_sums) / sec)

    return peaks
