# Segment Times

A Sauce for Zwift overlay that appends the rider, segment and estimated time
when a nearby rider completes a segment.

Copy this folder into Sauce's mods folder (shown in Settings > Mods), restart
Sauce, enable the mod and add a **Segment Times** window. The list starts empty
when the window opens and remains until it is closed.

The mod uses Sauce's course segment catalog and interpolates each rider's
`worldTime` between road-position updates at the start and finish. Times are
estimates, not official Zwift results. Only the local rider and riders visible
to Sauce can be tracked; the window must receive both crossings, and gaps over
15 seconds discard an unfinished attempt. Opening the window partway through a
segment will not produce a result for that traversal. Non-loop attempts are
also discarded when the rider changes roads or reverses direction.

For loop segments the same line starts and finishes the clock. A result requires
the rider's distance to advance by at least 80% and at most 200% of Sauce's
declared loop length, so incomplete loops and missing distances are skipped.
Segments unavailable in Sauce's catalog cannot be shown.

## DIRT Stages 5 & 6 (16 December 2026)

The same mod also provides a **DIRT Stages 5 & 6** window; the original
**Segment Times** window is unchanged. Replace the entire installed mod folder,
restart Sauce, and add the DIRT window.

The current event's route automatically selects Twilight Crit or Island Hopper.
Stage detection works while waiting in the pen; the race does not need to have
started. If Sauce cannot supply the event metadata, use **Refresh** to retry.
The top countdown follows your own race distance, independent of the table
selection. FTS counts down to the sprint start, then its finish while inside the
sprint; FAL counts down to the scoring line. The dropdown contains:

| Stage | Segment / crossing | Timing |
|---|---|---|
| 5 | Castle Park Sprint, lead-in | FTS |
| 5 | Castle Park Sprint, lap 1 | FAL |
| 5 | Castle Park Sprint, lap 2 | FTS |
| 6 | Boardwalk Sprint, first crossing | FTS |
| 6 | Shisa Sprint, first crossing (reverse) | FAL |
| 6 | Tidepool Sprint, second crossing (reverse) | FTS |

These are the scoring opportunities in the [stage 5 roadbook](https://dirtracingseries.com/roadbook/stage5/)
and [stage 6 roadbook](https://dirtracingseries.com/roadbook/stage6/). The first
Tidepool crossing and final Castle Park crossing are not scored.

Each table has **Name, Team, Time** columns and is re-sorted by increasing time
after every result, including late-arriving faster FTS times. FTS is elapsed
time between the sprint boundaries. FAL uses the rider's game-reported elapsed
clock (`state.time`, seconds, reset at event start), interpolated at the scoring
line; for the iTT this is each rider's own clock, not wall-clock crossing order.
Missing clocks show **Clock unavailable** after the timed riders rather than
inventing a time. FAL needs only an observed finish crossing; FTS needs both
start and finish. Gaps over 15 seconds, road/direction changes, and clock or
distance resets discard unfinished attempts.

Teams are matched by Zwift ID, not rider name, against a bundled lookup generated
from the repository's `dirt_s14_roster.json`. Unmatched IDs show **Not in roster**;
multiple roster assignments show all team names separated by `/`, rather than
guessing one. After refreshing the source roster, rebuild the bundled lookup:

```powershell
node tools\build_dirt_stage_roster.mjs
```

Only riders in your own event subgroup/pen and visible to Sauce are included.
Results stay in memory while this window is open; changing to the other stage
retains the first stage's tables for review. Joining a different event on the
same stage clears that stage's old results. Refresh retries event/roster loading
without clearing results for the same event.

Road boundaries and approximate race distances are bundled from
`zwift_routes/world_9.json` and the race-schedule catalog. Actual crossing times
use interpolated `worldTime` at the native road boundaries, not the countdown
distance. Race distance identifies the intended lap/crossing, including when
the window opens late. Paddock/start changes and future route changes can shift
the countdown. These remain nearby-rider estimates, not official results or a
complete event leaderboard.
