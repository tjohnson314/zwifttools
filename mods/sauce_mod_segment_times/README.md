# Segment Times

This mod provides two independent Sauce for Zwift windows:

- **Segment Times**: the original list of nearby riders' estimated segment finishes.
- **Event Segment Times**: configurable event scoring, countdown and rankings.
  This replaces the DIRT Stages 5 & 6 window, retaining its window ID for upgrades.

Copy this folder into Sauce's mods folder (Settings > Mods), restart Sauce,
enable the mod and add the desired window.

## Event Segment Times

1. Join an event pen with this window open. The race need not have started.
2. The window retrieves the event route, segment catalog, road geometry and lap
   information from Sauce. No route geometry is bundled.
3. Open the **Settings** gear to launch a separate child window, leaving the
   overlay running. Choose **FTS**, **FAL**, or **Neither** for each individual
   crossing. Lead-ins, repeated passages and laps are separate choices.
   All crossings initially use Neither; there are no hardcoded DIRT scoring rules.
4. Choose a scored crossing in the main dropdown to view **Name / Team / Time**.

Choices are saved in Sauce settings for the specific event subgroup/pen and route.
Another event on the same route starts unconfigured. Reopening the window or using
Refresh preserves those choices. Settings update the overlay immediately.
Routine event status and the estimates notice are omitted from the overlay
footer to leave more room for rankings. Event errors still appear
when action is needed.

Every crossing in Settings shows its **start-to-finish range**, such as
**3.70 km - 4.00 km**, including crossings set to Neither, to help match repeated
passages to a roadbook. These are fixed route distances including the lead-in,
not distance remaining from your current position. Pen/roadbook starting offsets
may differ. Missing endpoints show **Start unavailable** or **Finish unavailable**
rather than an invented distance.

### Distance and timing

The top countdown follows your own road position, independently of the selected
table. Both FTS and FAL count down to the **segment start**, then explicitly show
**In segment | ... m to finish banner**. Unscored crossings are skipped.
For overlapping segments, the nearest upcoming start or active finish is shown,
so a long loop does not hide a nearer sprint.

Distances use road ID, direction and normalized `roadTime` on Sauce's road curves;
`routeCheckpointIndex` distinguishes passages and `laps` distinguishes circuits.
Targets are located on those same curves, independent of pen distance offsets.
Lateral steering position, session distance and `eventDistance` are not used.
Missing or ambiguous position data shows **Distance unavailable**, not a guess.
Positions on alternate pen roads absent from Sauce's route remain unavailable
until the rider reaches a mapped road.

Some routes join a segment after its start. These crossings are marked
**FTS start unavailable** in Settings: their FAL finish remains usable, but no
FTS time is invented. Their countdown explicitly targets the finish banner.

FTS interpolates `worldTime` at the segment's start and finish. FAL interpolates
each rider's elapsed race clock (`state.time`, seconds) at the finish, not
wall-clock crossing order. Loop segments use consecutive crossings of their line.
The table continuously sorts by increasing time, including late fast FTS riders.
Missing FAL clocks show **Clock unavailable** after timed riders.

All listed crossings are observed, including Neither, so changing scoring mode
can reuse timings already received. FTS still needs both an observed start and
finish; FAL needs only a finish. Gaps over 15 seconds, ambiguous geometry,
backwards route progress or clock resets discard unfinished attempts. Non-loop
attempts are also discarded on road/direction changes.

Only riders in your own event subgroup/pen and visible to Sauce are included.
Results are kept in memory per event while this window remains open; reopening
starts a new observation session. Leaving/finishing an event retains its tables
for review and stops further tracking until you join an event again. These are
estimates, not official results or a complete event leaderboard.

Lap-based events list every configured lap; distance-based events list crossings
through their metadata finish distance. Timed events and events without usable
finish/lap metadata list the first circuit only and show a warning. Routes with
no listed timed segments produce an empty settings list. If Sauce cannot supply
compatible geometry or segment data, the window reports the error rather than
using fixed-distance targets. Refresh retries event loading; reopen the
window if Sauce cached a failed geometry load.

### Teams

The Team column uses Sauce's rider team field (`athlete.team`), the same source
as Sauce's Nearby table, rather than a DIRT roster lookup. Assigned-team updates
received in self/nearby data also refresh existing result rows without changing
their times or order. Empty assignments show **No team**; riders whose team data
has not arrived show **Team unavailable**. A partial update without team data
does not erase a previously received assignment.

## Original Segment Times window

The original window is unchanged. It starts empty and appends the rider, segment
and estimated time when a nearby rider completes a segment from Sauce's course
catalog. It must observe both boundaries; gaps over 15 seconds discard attempts.
Non-loop attempts are also discarded on road/direction changes.

For loop segments the same line starts and finishes the clock. A result requires
session distance to advance by at least 80% and at most 200% of Sauce's declared
loop length, so incomplete loops and missing distances are skipped.
