# Race Schedule

Copy this entire folder into Sauce's mods directory (Settings > Mods), restart
Sauce, enable **Race Schedule**, and add its window. No backend or build is needed.
Join a race and the overlay reads your own rider's event subgroup and parent event
metadata through Sauce, even if you are watching another rider.

The scrolling list shows segment starts/finishes and native arch crossings in
kilometres from race start, including the race lead-in. Completed rows fade and
the next row is highlighted using Sauce's `state.eventDistance`, not session or
route distance. **Next** scrolls to the upcoming row; ordinary telemetry updates
do not move your scroll position. **Refresh** reloads Sauce's cached event metadata
and retries failed lookups. Leaving or changing events clears the old schedule.

Powerups use Sauce's effective event/pen tags (`allTagsObject`, with pen keys
overriding event keys), including `starting_powerup`, `arch_powerup`, and
`powerup_percent`. `NO_POWERUPS` in either rule list disables awards. Missing arch
IDs match override ID 0. Unknown IDs, malformed settings, and raw probability
values remain visible. Random distributions describe possibilities, not a
prediction of the powerup you will receive.

Distances are estimates from the bundled native route catalog, not official
race timing. Lap events repeat route crossings but not lead-in crossings.
Distance-based events repeat and stop at their configured distance. Timed events
show only the first circuit with a warning because finish distance is unknown.
Native disabled/non-awarding arches and overlapping entities are explicitly
marked uncertain. Route/paddock changes, late joins, custom start locations, and
future Zwift route changes can make the catalog differ from your race; the mod
does not invent missing geometry or calibrate distances from a partial ride.

To rebuild the bundled catalog after updating repository route data, run
`node tools\build_race_schedule_catalog.mjs` from the repository root.
