# ZwiftTools

A web app for analyzing Zwift rides. Includes **Bike Comparison**, **Race Replay**, **Ride Compare**, **Workout Analysis**, **Workout Route Check**, and **TTT Analysis** tools, plus a collection of **Sauce4Zwift mods** for live in-game overlays.

## Live Site

🌐 https://zwifttools.azurewebsites.net

The site serves a permissive `/robots.txt`. Both `/apple-touch-icon.png` and
`/apple-touch-icon-precomposed.png` serve the same Apple touch icon.

## Features

### Personal activity export

With `ZWIFT_USERNAME` and `ZWIFT_PASSWORD` set in the terminal, download your
account's activities starting **with** the Repack Rush activity on August 13
(ID `2204324802087403552`):

```powershell
python tools\fetch_zwift_activities.py
```

Use `--since-activity <id>` for another inclusive starting activity, or
`--output <directory>` to choose a destination. The script verifies the anchor
belongs to the authenticated account and uses its exact start timestamp, not
an assumed year or midnight cutoff. It scans the entire activity feed to avoid
depending on ordering or server page-size limits.

The default destination is `..\coaching` alongside the `zwifttools` repository
(the `coaching` folder under `Zwift`), resolved relative to the script rather
than the terminal's working directory. It is outside this repository.
`activities.json` contains the selected raw summaries; `activities\<id>` contains
the raw activity details, full-resolution `telemetry.json`, and original
`activity.fit` bytes where supplied by Zwift. Raw listing pages and the current
profile snapshot are also retained. No data values are clipped or normalized.
These files contain personal data; keep the export private.

Requests are sequential and paced, with token renewal and rate-limit backoff.
Rerun the same command after interruption to reuse downloaded activity files
and refresh the listing. Errors stop the run with a nonzero exit code.
`manifest.json` stays incomplete until every selected activity has been
processed; a complete manifest can still report unavailable telemetry/FIT
files, with reasons and counts. Missing full-resolution telemetry is never
silently replaced by the reduced-resolution file. Credentials and tokens are
not written to the export.

Extract peak power offline from that completed download:

```powershell
python tools\export_peak_power.py
```

This writes `peak_power.csv` (best power at each duration, with the source
activity) and `activity_peak_power.csv` (one row per activity and duration)
to `Zwift\coaching` by default. `--input <directory>` selects another download;
`--output <directory>` changes the CSV destination. No credentials or network
access are needed. All downloaded activities are included, not just 90 days.

The exporter and Power Dashboard share the duration list (1 second to 2 hours)
and prefix-sum rolling-average calculation. CSV watts retain full calculation
precision rather than the dashboard's display rounding; negative or unusually
high values are not clipped. Blank powers mean an activity is shorter than
the requested duration, not zero watts. Ties in the overall curve retain the
first activity in the download manifest.

Like the dashboard, windows count each power sample as one second, even across
timestamp gaps. The exporter warns when timestamps are irregular and does not
interpolate or fill gaps. Non-finite/invalid power fails the export rather than
silently replacing samples; declared unavailable telemetry and empty power
arrays are explicitly reported as skipped. Other missing files or an incomplete
download fail the export.

### Feature documentation videos

The optional [local video framework](tools/feature_videos/README.md) creates
feature walkthroughs with slides, Copilot-assisted scripts, real website
screenshots, and AI voiceover. It includes a ready-to-run Surface Map storyboard
and exports MP4, captions, and a transcript without adding web-app dependencies.

### Active rider and public data

Visitors never enter a Zwift password. Every page header has an **Active rider**
Zwift ID selector that resolves and displays the rider's name and ID. Confirmed
selections are remembered in browser local storage; **Clear** forgets the rider.
Changing riders reloads the page (and updates other open tabs), discarding any
in-memory uploaded analysis. `?zwift_id=<id>` links select a specific rider.
Critical Power inputs and saved CP/W′ are stored per selected Zwift ID. Calculations
still work without a selection but are not saved. Previous unassigned inputs can
be explicitly imported for the selected rider; they are never assigned automatically.
Race Replay applies saved CP/W′ only to the rider with the matching ID.

Activities, Power Dashboard, and Segment PRs use the active rider. Profile-based
inputs remain editable; activity analysis uses the activity owner's profile,
which may differ from the active rider. Race Replay, Ride Compare, static tools,
and manual planners do not require a selected rider.
On Power Dashboard, pin an interval and choose **Find matching segments** to
simulate all complete timed segments with elevation geometry using the highest
visible activity power rounded to whole watts, current rider height/weight, and the fully
upgraded Tarmac SL9 + Princeton Wake all-rounder. The popup lists up to five
segments with 90–110% completion (inclusive), sorted by increasing percentage. Completion
is pinned duration divided by predicted finish time, and can exceed 100%.
Map, trophy, and chart icons beside each segment name open Surface Map, Segment PRs,
and the TT Pacing Planner with that directional segment selected. The Segment PRs
and TT planner links retain the active rider.
These are constant-power solo estimates, not optimized pacing or draft estimates.
Every segment starts at the flat-tarmac equilibrium speed for the dashboard's
Morton critical power, fitted in raw watts from visible 2–60-minute powers with
the visible 1-second peak fixed, even when the overlay is off. Fitted CP is rounded to whole watts for
the entry-speed calculation. The popup shows CP and entry speed; missing
or invalid CP fits are reported rather than replaced with a standing start.
The Morton overlay uses a duration-balanced upper-envelope fit rather than fixed
5/10/20-minute targets. It minimizes relative 99th-percentile (pinball) loss:
underprediction costs 99 times as much as equivalent overprediction. The small,
nonzero overprediction penalty allows untested longer durations to sit below
the model while still discouraging an excessively high fit. No per-rider duration
cutoff is imposed and longer-duration observations remain in the fit. Each
available band (2–<5, 5–<15, and 15–60 minutes) has equal total weight; within
each band, logarithmic duration spacing prevents dense samples dominating.
Dots mark the strongest observed duration relative to the model in each band.
Adjacent points within 0.5 percentage points of that band's strongest relative
residual form the supporting region shown beside the chart; these points explain
the fit but are not used for a second refit. The overlay respects the selected
W or W/kg units; segment matching always uses raw watts.
Missing bands are flagged as limited coverage, particularly for long-duration CP.
Sensitivity is measured by removing each activity supplying a supporting duration
or the 1-second peak, rebuilding the best-power curve from remaining activities,
and refitting. Changes above 10% in CP or 20% in W′ are flagged as provisional;
if a refit loses coverage or cannot be fitted, stability is reported as unknown.
Sensitivity waits until visible activities finish loading. These are diagnostics,
not confidence intervals or proof that recorded efforts were maximal. Raw curves
are never clipped or altered; incompatible model inputs are reported explicitly.
My Activities caches computed normalized power and average heart rate, along
with race-link information, in browser local storage per rider and activity.
Entries are refreshed when the activity's listed date, distance, or duration
changes; clearing browser site data removes them.

API access uses a dedicated server-side account and only publicly available
data. Private or unavailable data is reported rather than treated as zero;
results may be incomplete. This is a rider lookup, not proof of account ownership.
ZRL Leaderboard, TTT Analysis, and Ride Compare skip inaccessible activities and
indicate when telemetry is missing; service-wide failures are reported.
FIT uploads remain an alternative in Bike Comparison: uploaded files, telemetry,
and derived analysis are not persistently cached on the server or in the browser,
and must be uploaded again after reloading.

The homepage separates current **Tools** from **Archived** tools. The ZRL
Leaderboard, DIRT Racing Series (Season 14), and Stage 1 - Zwift Power Play are
available under **Archived** (`/?tab=archived`). They remain accessible at their
existing `/zrl/leaderboard`, `/dirt`, and `/power-play` URLs with functionality
unchanged.

### DIRT Racing Series

- Season 14 roster at `/dirt`, with riders, Zwift IDs, and team assignments
- Filter by time zone, league, category, team, rider name, or Zwift ID
- Switch between Riders and Teams, sort columns, share filtered URLs, and download filtered assignments as CSV
- The public page reads `dirt_s14_roster.json`; visitors do not need a DIRT or Zwift login
- Only current-series teams are collected. Team managers are not added from the separate managers section
- Missing IDs and incomplete collection are reported explicitly; multiple team assignments are preserved
- **Roster**, **vELO**, and **Power** tabs share filters and export their current metrics as CSV
- vELO shows the overall live score plus Endurance, Pursuit, Sprint, Punch, Climb, and Time Trial scores, capped at 1000 before rounding to nearest integers to match ZwiftRacing's display
- Power switches between Live estimates and 90-day bests for 5s, 15s, 30s, 1m, 2m, 5m, and 20m, in W or W/kg; the selected source is preserved in shared URLs and CSV exports
- Stats tables omit Category (the category filter remains available), fit without horizontal scrolling, and stack labeled values on small screens
- Snapshots and CSV preserve source numbers without rounding, clipping, or deriving W/kg from watts; absent values remain missing

The standalone roster collector below uses the DIRT browser login. Install the
optional collector dependencies, then sign in directly in the browser opened
by the collector:

```powershell
python -m pip install -r requirements-scraping.txt
python -m playwright install chromium
python tools/fetch_dirt_roster.py --login --team "RtB Yaks" --output race_data/dirt_s14_yaks.json
python tools/fetch_dirt_roster.py --login
```

Progress is saved after every page; repeat the command to resume. Use `--refresh`
to refetch team membership and rider profiles for a new snapshot. Requests are
sequential and paced at 0.5 seconds by default, with rate-limit backoff. Rider
profiles must identify Series 14 before they are accepted. Authentication stays
in a local browser profile under `~/.zwifttools/dirt-browser`, not in the roster
or repository. Long runs reload the browser after each 100-page batch to release
browser resources. `--browser-relay` supports collection from an already authenticated
DIRT browser via the module's `BROWSER_WORKER` and a temporary localhost relay;
only parsed roster data is saved.

To regenerate both deployable Series 14 snapshots, run:

```powershell
python tools/regenerate_dirt_s14.py
```

The roster is collected through DRS MCP using `DRS_MCP_TOKEN` from the process
environment; set it to the raw token, without a `Bearer ` prefix. MCP reads the
current-series team index and fetches each team roster. MCP requests are
sequential and paced at 2 seconds by default (`--request-interval`), with
rate-limit backoff and retries. The script then opens
the ZwiftRacing browser for the stats collection; sign in there when prompted.
Work is staged in `race_data/dirt_s14_regeneration/`, and the deployable
snapshots are replaced only after both collections complete and their Zwift
IDs match. Rerun the same command after an interruption to resume from the
staged checkpoints.

Collect the ZwiftRacing metrics separately, signing in directly in the opened
browser. Each unique Zwift ID is requested once, regardless of team assignments:

```powershell
python tools/fetch_dirt_stats.py --login --rider-id 7681059 --output race_data/dirt_s14_stats_tim.json
python tools/fetch_dirt_stats.py --login
```

The deployable snapshot is `dirt_s14_stats.json`, served at `/api/dirt/stats`.
Collection is sequential, paced, and resumable after every rider; `--refresh`
starts a fresh snapshot. The collector reads the authenticated Power route's
loaded rider data, including the overall live and six category vELO scores, and reloads after
each 60-rider batch. Authentication stays under
`~/.zwifttools/zwiftracing-browser`, not in the snapshot. The browser-relay mode
can serve its worker at `/worker` on its temporary local port. Stats collection
status and unavailable profiles are reported without breaking the Roster tab.

### TT Finish Prediction

- Open `/tt-prediction` with a cycling `TIME_TRIAL` event ID, or share `?event_id=<id>`.
- All signed-up riders are fetched with pagination and ranked by predicted elapsed time within each pen.
- Table powers are displayed to the nearest watt; calculations and API values retain their precision.
- The standings show finish times, gaps, simulated NP, average power, weight and height; CP, W', target NP and initial CP time remain part of the calculation, not table columns.
- Profile FTP is CP; every rider has a fixed 20 kJ W'. No 5-/20-minute power fit is used.
- Simulate the race at constant CP, then use `CP + 20,000 / initial_time_seconds` as the TT planner's normalized-power target, once (no iteration).
- Everyone uses the level-5 Canyon Speedmax CFR with Cadex 4 Spoke Disc 65 wheels, including its TT-specific aerodynamics, rider height/weight, surface resistance and frame upgrade rewards.
- Race lead-in and laps are included. A positive distance setting is interpreted as the total distance from race start and takes precedence over laps; unavailable geometry and time-limited events are reported.
- This is a simple solo estimate, not a W' depletion/physiology model. Drafting, powerups, equipment overrides and staggered-start delays are excluded.
- Uses the existing TT planner's race-start geometry; event-specific `startLocation` overrides are not modeled. Large fields can take several minutes, with incremental standings.
- Missing/invalid profile inputs remain visible and unranked; service failures stop calculation with explicitly incomplete standings. Profile inputs and results are not persistently cached.

### Event Inspector

- Open `/event-inspector` and enter a Zwift event ID, or share `/event-inspector?event_id=5795670`
- View, copy, or download the full event JSON, including every subgroup, rules, and tags
- Read per-pen summaries with map/route names, local route measurements, UTC schedules, rider counts, equipment settings, decoded rules, and powerup IDs/percentages
- Rules show assigned bikes (`bikeHash`) and front/rear wheels (`fwheel_override` / `rwheel_override`) with names and raw hashes, plus TT-bike drafting (`ttbikesdraft`). Matching event/pen equipment is shown once; differing assignments keep their source labels. Unknown hashes and malformed overrides remain visible.
- Numeric bike/wheel weight, CdA bias, and Crr overrides are summarized separately as custom equipment physics, with their raw values and units retained. `disable_bike_upgrade_physics` is shown as bike upgrades disabled, not as an inferred upgrade level. An explicitly empty/zero `bikeHash` is labeled no frame assigned in the physics summary. Matching event/pen settings appear once; differing sources and malformed overrides remain visible.
- Equipment names use the packaged Zwift game dictionary snapshot in `zwiftdata/equipment_lookup.json`, with no runtime network lookup. Refresh it with `python tools\refresh_equipment_lookup.py`.
- Event timestamps accept compact offsets (`+0000`, `-0800`), colon-separated offsets, and `Z`; displayed times are converted to UTC
- Pens are sorted by label. Event and pen rules/tags remain distinguishable; unknown codes and unspecified settings are not guessed. Account-relative signup/followed-rider fields are labeled as service-account state
- Rider visibility distinguishes the same pen (`CULLING_SUBGROUP_ONLY`) from the same event across all pens (`CULLING_EVENT_ONLY`)
- Uses the existing server-side Zwift account; no active rider selection is required
- Preserves large numeric IDs in the displayed and downloaded JSON; no event fields are filtered out
- Private, missing, or inaccessible events and service failures are reported explicitly
- Powerup summaries use the working rule model: `NO_POWERUPS` in event or pen rules disables powerups; otherwise `starting_powerup` assigns the pen powerup, `arch_powerup` supplies arch-ID/powerup-ID override pairs, and `powerup_percent` supplies the distribution for arches without a matching override
- Arches without an ID are treated as arch 0. Without an override or distribution, the displayed default is random Feather/Van/Aero, with no assumed probabilities. This describes award selection, not which arches award powerups
- Event and pen powerup tags remain separate rather than guessing precedence between conflicting sources. Disabled powerup settings and malformed overrides remain visible for inspection
- When event and pen tags are identical, the route preview notes this once at the top instead of repeating source labels at every arch
- The Powerups section also shows matching event/pen settings once with a shared-source note; differing settings keep separate source headings
- Identical event/pen rule lists also appear once with a shared-source note, regardless of rule order; differing rules remain separately labeled
- Identical event/pen controls and display settings appear once with a shared-source heading, ignoring tag order and unrelated tags; differing controls and full source tags remain separate
- Powerup merging compares only `starting_powerup`, `arch_powerup`, and `powerup_percent`, ignoring tag order and unrelated tags such as timestamps. Full source tags remain separate when they differ
- Pens use accessible tabs (click or Arrow Left/Right, Home, and End) rather than stacked cards
- Each pen includes a route map, elevation profile, timing segments, and numbered arches with configured powerups or fallback pools. Hover an arch for its award or select it to jump to the details table
- The starting powerup appears first in the route award table as a "Before start" pen award, separate from arch crossings. Without `starting_powerup`, riders spawn with no powerup, even when an arch is at the spawn position; arch overrides and fallback pools do not grant spawn awards. `NO_POWERUPS` still disables starting powerups
- New York escalators use the same cached race-route zones as Route Explorer, with gold map highlights and elevation bands; hover or expand the escalator list for distances and trainer-slope percentages
- Previews use each pen's positive custom distance (falling back to the event setting) as the total distance from race start, taking precedence over laps. Geometry repeats as needed and ends at that distance; only complete timing segments and arches within the raced distance are shown. Otherwise, previews use each pen's lap count (falling back to the event setting), repeating the route, segments, escalators, and arch crossings with the race lead-in included only once. Missing or zero lap settings show one lap. An explicit zero distance uses laps instead of the event distance. Time limits and individual pen approaches are not reconstructed. Arches with native direction or powerup awards disabled are excluded from the map, profile, and award table unless a matching event or pen `arch_powerup` override exists (including ID 0 for missing IDs). Fallback distributions and starting powerups do not retain these arches. Retained disabled arches and overlapping visible arch entities remain explicitly marked as uncertain
- A shared finish/start arch at a lap transition is shown once, under the lap being completed, including when cached distances differ slightly due to rounding
- Arch crossings are shipped in `zwift_routes/arches.json`, so hosting does not require game assets. After updating local route profiles, refresh the arch cache with `python -m tools.extract_zwift_routes --refresh-arches` (optionally `--world world1`); unavailable geometry or arch metadata is reported on the page

### Bike Comparison

- Load any Zwift activity by URL/ID or upload a .fit file
- Compare your actual bike against any frame/wheel/upgrade-level combination
- Bike selectors in Bike Comparison and both pacing planners offer **Top performers only** (off by default), limiting choices to the combined road and TT Top Performers lists while retaining required fixed wheels. Explicitly restoring or copying equipment outside those lists turns the filter off.
- Physics model using Zwift's CdA, Crr, weight, and gradient data
- Estimates drafting savings from your recorded telemetry
- Time range slider to focus analysis on specific sections
- "Find Best Bikes" search with Pareto-optimal filtering
- Power chart showing actual vs. alternative vs. draft savings

### Top Performers

- Compare road or TT frame/wheel combinations at `/top-performers`
- Switch bike type with the **Road / TT** toggle at the top left, above Upgrade Level
- Keep separate frame and wheel selections for each bike type while retaining the upgrade level
- TT mode uses TT-specific wheel drag; both modes use the same stock road reference bike
- The TT frame selection includes the 2026 Cervelo P5 rather than the older 2015 model, selected by default
- Share TT mode with `/top-performers?bike=tt`; the old `/top-performers-tt` URL redirects there

### Race Replay

- Fetches full-field telemetry for every rider in a race from a single activity ID
- Second-by-second playback with adjustable speed (1×–20×)
- **Elevation chart** with two modes:
  - *Riders mode* — individual rider dots on the elevation profile
  - *Peloton mode* — automatic group detection with colored bars, group stats
- **Interactive map** — overhead view of the Zwift world with route line and rider dots, zoom/pan/follow
- Bottom-left metric distance scale follows map zoom and pan; segment boundary markers show starts as green circles and finishes as red squares, with names on hover and an independent visibility toggle. Only boundaries within the raced distance are shown; repeated laps share map markers. Ride Compare uses the same map controls
- **Rider table** — live position, gap, power, 1-min avg, NP, weight, HR, speed, distance; sortable columns, W/kg toggle
- **Replay physics** — event-assigned frame/wheel mass, CdA bias, and equal front/rear Crr override reference equipment stats across effective draft, efficiency, segment comparisons, no-draft pacing, and rider analysis. Subgroup assignments take precedence over event defaults. Unassigned fields retain the reference Tarmac SL9 / Princeton Wake; upgrade-disabled events use stock fallback stats. Legacy saved events recover and persist settings on load. The efficiency subtitle shows the model and any retrieval fallback warning; incomplete or unequal wheel Crr assignments are explicitly unsupported.
- **YouTube stream links** — auto-detects known streamers, links to VOD at the current playback timestamp, handles trimmed VODs
- **Rider analysis** — pick any rider to see where they lost contact (drops and near misses), what it would have taken to stay on, where they spent more than the riders around them, and moves that worked; thresholds are explained in the in-app FAQ
- **Rider power curves** — compare every rider's best recorded race power in W or W/kg using the Power Dashboard's 1-second-to-2-hour intervals; click a curve to see every rider's power at that duration, sorted highest first with missing efforts shown as unavailable. The table follows the W/W/kg toggle. Pre-start and post-finish samples and incomplete windows are excluded.
- **Segment times** — choose a specific segment pass and lap to compare riders using the Segment PRs metrics (duration, distance, elevation change, average power, NP, draft, and entry speed); redundant segment and date/ride columns are omitted, and only complete directional GPS traversals are included. An independent W/W/kg toggle converts average power, NP, and draft using each rider's weight; sorting follows the displayed units, and W/kg is unavailable without a valid weight. Segment choices use the shared route catalog, including repeated passes. Known race courses use the replay cleaner's 50 m GPS corridor; Segment PRs keeps its stricter 20 m matching corridor. Finish checks allow one second of GPS clock uncertainty without altering measured crossing times.
  - Segment table and selected-duration power table rows are numbered from 1 in their displayed order, updating when the selection or units change.
- Shareable URLs via `?activity_id=` parameter
- Server-side caching for fast reloads
- In-app FAQ panels for both Bike Comparison and Race Replay

### Stage 1 - Zwift Power Play

- Open `/power-play?event_id=<event ID>` or enter the event ID on the page; the event's single pen is resolved automatically, and locally cached events also work offline
- Only Stage 1 is supported. Race Replay shows an event-ID leaderboard link when the race title contains both "Stage 1" and "Zwift Power Play" (case-insensitive); other stages are rejected
- Separate 5-, 10-, and 20-second tables show each rider's best effort across the race's power arches, with independent watts and W/kg ranks. Click either power or rank column header to sort that table in either direction; there is no ranking dropdown or category column
- Efforts begin at the directional arch crossing, interpolated from GPS, and end exactly the stated number of seconds later; they are not rolling power-curve peaks
- Uses original recorded power, with time-weighted linear interpolation at interval boundaries, without clipping or resampling through the replay engine. Incomplete windows, missing samples, and gaps greater than 1.5 times the recording's median sample interval are excluded and reported
- Race/activity start timestamps exclude warmup efforts; official result durations exclude post-race efforts. Missing start timestamps exclude the rider with a re-fetch warning; missing official finish times are flagged and use the recording end
- W/kg uses event-recorded rider weight only. Older caches without weight provenance show watts and a warning; re-fetch the race to refresh weights
- Links back to Race Replay. This is a telemetry-derived leaderboard, not official Zwift scoring

### Surface Map / Route Explorer

- Browse worlds, routes, and complete timed segments at `/surface-map`, with surface-colored elevation profiles. Switch between **Routes** and **Segments** in the sidebar; segment views show only the timed geometry, without a route lead-in
- Rapid world switching keeps the latest selection; late responses and errors from earlier world requests are ignored
- Route extraction preserves game-declared segment passes that approach a timing line on a connecting road (such as Montmartre KOM on Double Espresso). Their boundaries are located using directional timing-line geometry from native world checkpoints, rather than dropping the passes or adding undeclared segments from nearby parallel roads. Surface Map, Segment PRs, and Race Replay consume this shared catalog
- Segment deep links use `/surface-map?segment=<world-id>:<segment-hash>` and preserve directional segment IDs, including signed hashes; **Copy link** shares the selected route or segment
- In a segment view, **Matching routes** next to **Reset view** opens a searchable list of all routes containing the complete directional segment. Each entry shows its first segment-start distance from the free-ride start, including the measured free-ride lead-in and complete segments starting within that lead-in. Unavailable free-ride versions or start geometry are reported explicitly. Selecting a route opens it on the map
- Virtual-world GPS transforms fit an affine mapping from game x/z coordinates to cached ZwiftMap GPS routes. Watopia uses the wider-coverage Peak Performance reference rather than Jungle Circuit Reverse, improving alignment across both northern and southern roads. Previously cleaned replays are rebuilt from saved telemetry on their next load; segment PR caches also invalidate when the calibration changes
- A bottom-left metric distance scale updates with zoom and resizing. Canvas maps derive horizontal distances from the inverse world projection in game metres; video satellite maps use their geographic zoom scale
- Road overlays use thin, zoom-aware strokes (1.5 CSS pixels at world fit, growing gently up to 3 pixels); selected routes remain more prominent, including on high-DPI screens and after resizing
- New York subway escalators are highlighted in gold, including repeated passages and lead-ins
- Hover an escalator marker for its distance interval and trainer-slope scale
- Markers come from directional subway bonus-power trigger volumes in the game's `entities.xml`, joined to route checkpoints by road ID, direction, and road time; they are not inferred from gradients or surface types
- These are display annotations only: elevation samples and pacing physics are unchanged

Video routes can use Google Maps satellite imagery beneath their route and surface
overlays, aligned using the latitude/longitude on their native road nodes. Virtual
worlds keep their existing map images.

To enable satellite imagery, enable **Maps JavaScript API** in a billing-enabled
Google Cloud project, then set `GOOGLE_MAPS_API_KEY` in the Flask server's environment
(or the Azure App Service application settings) and restart the app. For local use:

```powershell
$env:GOOGLE_MAPS_API_KEY = '<your-browser-api-key>'
python app.py
```

This is a browser API key, so it is visible to visitors. Restrict it to Maps
JavaScript API and your allowed website referrers, including localhost if needed.
Configure usage quotas and billing alerts in Google Cloud; map loads can incur
charges. Google attribution and controls remain visible. Without a configured key,
or if Google Maps fails to load, the existing route-only map remains available.

Refresh the cached New York profiles after updating the extractor or game client:

```powershell
python tools\extract_zwift_routes.py --world world4
```

### Ride Compare

- Compare multiple rides on the same route side-by-side (provide 2+ activity IDs)
- Reuses the Race Replay playback engine — same elevation chart, interactive map, and rider table
- Handles name disambiguation when the same rider appears multiple times
- SSE progress streaming while fetching activities
- Shareable URLs via `?activity_ids=` parameter

### Segment PRs

- Choose an active rider and open `/segment-prs` to progressively analyze accessible activities from the past 90 days
- Detect complete, forward traversals against the calibrated segment paths and timing boundaries used by Surface Map; repeated passes in a ride are separate attempts
- A nearby road can cross a segment's finish-line plane before the true finish (for example Dos d'Âne Sprint Reverse on Croissant); later crossings are checked until one satisfies the recorded-distance and ordered-path checks, without relaxing those checks
- Directional crossing lines accept interpolated crossings up to 20 m from their reference points, including at interior route-validation gates; recorded-distance and ordered-path checks still reject incomplete or wrong-route traversals
- Interior gates are evenly spaced at most 100 m apart, avoiding a redundant gate almost on top of a curved finish line
- Richmond's GPS calibration uses the first lap of activity `2260150967800512560` on the 2015 Worlds Course, validated against its second lap and a separate Cobbled Climbs ride; the 20 m corridor is unchanged, and the calibration update automatically invalidates cached segment results
- Paris's GPS calibration uses the first portion of Double Espresso activity `2279362712335089712`, validated against the remaining recording, including the second Montmartre KOM pass. This corrects northern-road drift from the Champs-Elysees-only calibration without widening the 20 m corridor; cached segment results automatically invalidate
- Search segment names and paginate the fastest attempt per segment, or select a segment to see all attempts, including repeated passes within a ride, ranked by duration by default; all traversals remain recorded in the activity cache
- Filter by world to narrow both the results and segment choices; All worlds restores the complete list without reloading activities
- Forward and reverse segments retain their distinct IDs; when both directions share a catalog name, their dashboard labels explicitly distinguish Forward and Reverse
- Click any data-column heading to sort all results before pagination, then click again to reverse the order; missing metrics stay last in either direction
- Record interpolated entry/finish time, recorded distance, net elevation change, time-weighted average power, normalized power, estimated draft watts, and entry speed
- Draft uses the current user's height and weight with a level 5 Tarmac SL9 / Princeton Wake 6560 setup; missing measurements leave draft unavailable, and estimates are never clipped
- Browser caching is scoped to the current user and activity; changes to rider measurements, activity summary, or segment geometry invalidate cached results
- Analyze any attempt via Bike Comparison or Race Replay (for races); the Analyze column uses the same bike, flag, and Zwift-logo icon links as My Activities, with tooltips and accessible labels
- Missing GPS, unavailable telemetry, and failed requests are explicitly reported and can be retried; incomplete segments and wrong-direction passes are excluded
- Video-route activity world IDs are resolved to the separate Video Routes catalog. These routes currently have no cataloged timed segments, so their activities report segment data as unavailable rather than failing or inventing segment PRs; video catalog updates invalidate cached results

### Workout Analysis

- Open `/workout-analysis`, or use an activity's Workout Analysis link in My Activities
- Load an activity by ID or Zwift activity URL and search the bundled built-in time-based cycling workout catalog
- Or choose **Upload custom workout (.zwo)** and load a time-based cycling workout file (up to 1 MiB and 10,000 blocks); uploads are not saved or added to the catalog
- Prefill FTP from the current Zwift profile when available, with a manual override for the FTP used on that ride
- Adjust whole-workout intensity and start offset; negative offsets are supported
- Overlay raw recorded power with planned ramps, steady targets, and target ranges
- Round planned targets to the nearest 5 W after FTP/intensity scaling; ramps step between rounded targets and recorded power stays unchanged
- Compare time-weighted actual/target power per block over recorded coverage only; missing samples are not treated as zero
- Free-ride, max-effort, and unresolved zone-only targets are unscored; quantized ramps are identified as continuous approximations
- FTP tests with a fixed reference use the plan's reference rather than the rider's FTP; distance-based dynamic workouts are excluded
- Select and align plans manually: pauses, skips, variable-duration tests, and mid-ride intensity changes are not reconstructed

The deployable numeric catalog is checked in at `zwiftdata/workouts.json`; the server
does not require Zwift to be installed. Refresh it after a client update with:

```powershell
python tools\extract_zwift_workouts.py --zwift-dir "C:\Program Files (x86)\Zwift"
```

### TT Pacing Planner

- Choose **Free Ride** or **Race** starts at `/tt-pacing` (Race is the default); route totals, calculations, and maps use the same selected geometry
- Start mode is remembered in browser settings and shared through the route link's `mode` parameter
- Unavailable start modes are disabled. Missing lead-in geometry shows the declared lead-in distance and metadata totals with an explanation, rather than hiding known distances; exclude the lead-in to plan the main route only
- Timing segments do not use route start modes

### Workout Route Check

- Open `/workout-route` to estimate whether a workout reaches a route finish; rider selection is optional for manual inputs
- Load weight, height, and FTP from your Zwift profile; all remain editable, and missing values can be entered manually
- Profile requests explicitly ask Zwift for JSON rather than its default binary format
- Remember rider values, bike setup, route/lead-in choices, workout search and built-in selection, and untargeted-block power in browser local storage; saved rider values take precedence over profile values on reload. Custom workouts must be uploaded again
- Choose a frame, wheels, upgrade level, route, and built-in workout, or upload a custom time-based cycling `.zwo`
- Always use the **Free Ride** start, never the race paddock; routes without a free-ride version are excluded
- Include the free-ride lead-in by default; unavailable lead-in geometry produces an explicit error rather than silently excluding it (the main route can still be selected without a lead-in)
- Simulate a standing start, solo riding without drafting, surface-aware rolling resistance, and momentum over the existing route geometry
- Scale prescribed targets by rider FTP, except fixed-reference tests; target ranges use midpoints, then all segment targets round to the nearest 5 W (halfway values round up). Ramps step between rounded targets in both simulation and chart
- Set an explicit FTP percentage (default 75%) for free-ride, max-effort, and other blocks without power targets
- See estimated finish time and workout time remaining, or distance still to go at workout end, with a power/distance chart
- Stop the simulation at the first route finish or workout end; no terrain beyond the finish is invented
- Custom uploads reuse the existing 1 MiB / 10,000-block limits and are not saved; estimates support workouts up to 24 hours and 10,000 simulation steps including rounded ramp plateaus
- Variable-duration tests use their nominal schedule and retain interpretation warnings. Results are estimates, not route-badge guarantees

### TTT Analysis

- Analyze team time trial races by event subgroup ID
- Sauce telemetry CSV uploads still work when optional event or profile lookups fail; warnings identify estimated route/distance and default rider measurements
- Auto-detects teams from rider name tags (e.g. `[V]`, `(RtB)`) or accepts manual team tags
- **Lead Rider Speed** chart — who is on the front at each point on the course, with elevation overlay
- **Lead Rider Power** chart — watts or W/kg, plus pull statistics per rider (pull count, avg duration, total front time)
- **Draft Efficiency** chart — average draft savings as a percentage across connected riders
- **Individual Rider Drilldown** — per-rider power + draft estimate chart
- **Segment Splits** — click on charts to add distance markers and compare teams' elapsed times
- **Drag-and-drop team roster** — reassign riders between teams without re-fetching data
- Distance range slider to focus analysis on any section of the course
- Focus on a single team to see per-rider breakdowns instead of team aggregates

### TTT Pacing Planner

- Plan a WTRL team time trial at `/ttt-pacing` for 4-8 riders in a fixed rotation order
- Edit each rider's CP and W' and choose a route, bike, reserve and maximum power
- Pull durations default to a maximum of 60 seconds
- The leader holds constant power for each pull, including across terrain changes
- Reconsider non-pulling finishers with short pulls from the start, halfway or
   three-quarters through the course, retaining only faster feasible plans
- Set aerodynamic draft reductions for the second rider and third-and-later riders;
   defaults are 25% and 40%, and 0% disables the corresponding draft benefit
- Power drives a forward momentum simulation: speed carries through sections and
   rotation changes instead of being reset to independent chunk targets
- Switch the rider power graph between W and W/kg; export the actual pull schedule
   with durations and both power units as CSV
- Receive live iteration updates while optimization continues; the tables and charts
   show the best feasible plan so far, marked as provisional until completion
- Provisional plans keep W' positive throughout the course and respect each rider's power cap
- W' validation conservatively uses peak power in small integration steps; chart power
   is time-averaged. Tooltips include entry/exit speed, peak power and follower speed-matching
   dissipation, which is separate from pedaling power
- `POST /api/ttt_pacing_plan` accepts `stream: true` for SSE updates; omitting it returns JSON

### Sauce4Zwift Mods

Standalone browser overlays for [Sauce4Zwift](https://www.sauce.llc/), installed by dropping the mod folder into Sauce's mods directory.

After updating, replace the installed mod folders and reopen their windows in
Sauce to load the fixes. Each overlay and settings entry point initializes
Sauce's interaction listeners before mod-specific setup, wiring custom title-bar
Close and Minimize buttons to Sauce's native window actions. Closing a telemetry
recorder does not automatically save its data; stop recording and download first.
The incomplete legacy `sauce_mod_gap_ahead` copy has been removed; use
`sauce_mod_gap_forecasting` instead.

To copy all installable mods to `C:\Users\timjo\OneDrive\Documents\SauceMods`,
run this from the repository root in PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\copy_sauce_mods.ps1 -WhatIf
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\copy_sauce_mods.ps1
```

`-ExecutionPolicy Bypass` applies only to this PowerShell process; it does not
change your system's execution policy.
The default destination is `OneDrive\Documents\SauceMods` under your user
profile; override it with `-Destination 'C:\another\SauceMods'` if needed.
The script creates the destination, copies folders containing `manifest.json`
and all their contents, and overwrites matching files without deleting other
destination files. Legacy folders and telemetry exports without a manifest are
skipped. `-WhatIf` only previews the copy.

| Mod | Directory | Description |
|-----|-----------|-------------|
| **TTT Gaps** | `sauce_mod/` | Live inter-rider gap table for TTT pacing — shows gap distance (color-coded), power, and speed for nearby riders. Configurable target gap and team roster filter. |
| **Gap Forecasting** | `sauce_mod_gap_forecasting/` | Minimal overlay showing the nearest rider gaps ahead and behind with a short forecast. |
| **Surface Telemetry** | `sauce_mod_surface_telemetry/` | Records your telemetry with manual surface type tagging (Tarmac, Cobbles, Brick, Wood, Dirt, Gravel) for CRR mapping. Exports CSV. |
| **Team Race Score** | `sauce_mod_team_race/` | Live team race scoreboard — tracks two teams across categories with 3/2/1 point scoring, gap-to-rival, and power stats. |
| **Race Telemetry** | `sauce_mod_telemetry/` | Records per-second telemetry for all nearby riders (power, HR, speed, cadence, location, draft). Exports rider telemetry + profiles as separate CSVs. |
| **Power Breakdown** | `sauce_mod_power_breakdown/` | Live aero, rolling, gravity, acceleration, and draft power estimates using event-assigned equipment or your Sauce 2.4 frame/wheels, bike upgrade stats, and road surfaces. |
| **Nearby Draft** | `sauce_mod_nearby_draft/` | Live road map with initials-centered draft donuts at actual rider positions: green effective draft, blue wasted watts, gray remaining maximum draft. Configurable radius (default 50 m) and closest-rider limit (0 = unlimited), with displayed/actual rider counts including you. Zoomable; negative segments are dashed and flagged rather than clipped. Uses each rider's actual Sauce 2.4 frame/wheels, Zwift weight/height, and automatic road surfaces. |
| **Draft Walkthrough** | `sauce_mod_draft_walkthrough/` | Native-position plot and rider-by-rider reconstruction of your draft geometry, distance/angular factors, strongest-first weights, scaling, active van, and caps. Tracks an estimated draft leader and close-draft 1.1 branch. Freeze/resume a snapshot; inspect raw inputs, exclusions, and separate aero scenarios. |
| **Equipment Peek** | `sauce_mod_equipment/` | Shows your frame, front wheel, rear wheel, and equipment signatures through the stock Sauce 2.4 equipment API. |
| **Race Schedule** | `sauce_mod_race_schedule/` | Scrolling race-distance schedule of segment starts/finishes and powerup arches, using your current event's metadata. Includes lap repeats, random award distributions, and uncertainty warnings. |
| **Segment Times / Event Segment Times** | `sauce_mod_segment_times/` | Estimated nearby segment times, plus event-route discovery, per-event FTS/FAL/Neither settings for each crossing, road-position countdowns and fastest-first Name / Team / Time tables using Sauce rider team assignments. |

These equipment features require Sauce **2.4.0-alpha.6 or newer**; no custom
Sauce branch is needed. Power Breakdown and Equipment Peek explicitly refresh
your equipment profile every five seconds; Power Breakdown uses the refreshed
profile from the next Sauce rider update and reports refresh failures. Nearby
Draft uses Sauce's rider updates, whose profile cache normally refreshes about
every five minutes. Zwift's own profile updates may still lag behind the game.

The physics mods no longer use manual frame/wheel selectors. Their retained
**assumed upgrade level** setting is not detected from Zwift (Sauce does not
report it); Nearby Draft applies this assumption to all riders. Missing equipment,
unmatched physics records, or unsupported mixed wheelsets show unavailable
estimates instead of substituting a different bike. Nearby Draft keeps those
riders on the map with neutral dashed rings and explains the issue in their details.

Power Breakdown applies event-assigned frames and wheels, with pen assignments
taking precedence and unassigned parts still coming from the rider profile.
Events that disable bike upgrades use level-zero stats. While event rules are
unavailable, profile estimates are marked unverified; unknown assigned gear
does not fall back to profile gear. Separate event weight, CdA and Crr overrides
are not modeled.

Power Breakdown estimates [supertucking](https://zwiftinsider.com/supertuck/)
at speeds of at least 58 km/h, grades of -3% or steeper, power below 11 W,
and zero reported draft. Detection is intentionally limited to events, excluding
group workouts (including their free-ride blocks); ordinary free rides are not
detected. TT/MTB frames and samples reporting an active workout zone are also
excluded. Group membership is not checked: a rider in a group can qualify if
reported draft is exactly zero. Context is checked every second, with event metadata
cached until the event changes; unavailable context is reported and disables
this estimate, with automatic retries. Sauce's Game Connection is not required.
During a detected supertuck, the row is labeled **Draft (supertuck)** and replaces
normal draft with one third of the modeled aero drag. The residual uses that same
replacement. Display smoothing resets on entry/exit so the draft row does not
retain a previous riding mode's watts.

Power Breakdown reads Sauce's `state.activePowerUp` (not the held powerup).
Sauce's explicit `null`, numeric `15`, and `POWERUP_NONE` all mean no active
powerup and show no powerup warning or savings comparison.
Following [Zwift's powerup guide](https://support.zwift.com/powerups-in-zwift-r12N3I_EB)
and [Zwift Insider](https://zwiftinsider.com/powerups/), Feather reduces rider
mass by 10%, leaving bike mass unchanged. The reduced rider mass also feeds the
model's mass-dependent CdA formula, reducing aero drag even on flat roads.
Aero reduces CdA by 25%.
[Steamroller](https://zwiftinsider.com/misused-powerups-steamroller/) overrides
Crr with the road-tire tarmac base value (0.004), regardless of surface or wheel
type. Existing equipment upgrade reductions are then retained; this interaction
is an assumption, since the sources do not document upgrades with Steamroller.
The actual surface remains displayed.
Draft van uses Sauce's reported draft without an extra multiplier.
Affected category labels and watts are **bold** while active: aero/rolling/gravity/
acceleration for Feather, aero for Aero, rolling for Steamroller, and draft for
the van. Display smoothing resets when the active powerup changes.
Anvil's weight-dependent added mass is unknown, so it is **not estimated**:
the overlay warns and bolds the mass-related categories at grades of -1.5% or
steeper, but retains baseline mass/watts. Speed Boost and Coffee Stop also show
explicit unmodeled-effect notices. Ghost and XP do not change physics; your own
Burrito affects riders behind you. Missing or unknown powerup telemetry is
reported rather than silently treated as no powerup.

While a powerup is active, **Powerup saving** compares modeled wheel-power demand
without versus with its effects at the same current speed, climb rate, acceleration,
and measured draft. The values in parentheses are baseline → active demand.
The comparison includes changes to estimated supertuck draft, uses the same display
smoothing as the category rows, and excludes rider power and residual (which would
otherwise force both totals to zero). Positive savings help; negative savings
indicate a disadvantage, such as a Feather on a descent. Signed demand and savings
are not clamped. Van, Anvil, Speed Boost, Coffee Stop, and unknown effects show
**unknown** savings rather than a guessed benefit; Ghost and your own Burrito have
zero modeled savings. The comparison disappears when no powerup is active.

Nearby Draft interpolates all rider positions, displayed distances, and camera motion at approximately 30 Hz using one shared delayed game timestamp. Playback has a one-second buffer anchored to your position history. New or stale riders wait individually until their history covers the displayed timestamp, without hiding the rest of the group or extrapolating positions. Draft values and radius filtering continue to use the actual telemetry.

Install **Draft Walkthrough** by copying the entire `mods/sauce_mod_draft_walkthrough`
folder into Sauce's mods directory, then add its window in Sauce. It needs no build,
backend, or custom Sauce branch; its equipment model is bundled. Native `state.x/y/z` (centimetres),
decoded `heading` (degrees), course, timestamps, and `activePowerUp` must be exposed by
your Sauce version. It follows your own rider even while watching someone else.
All supplied nearby riders are inspected without a radius/row limit; duplicate IDs
are shown but counted only once, using the newest timestamp. Missing positions or
headings are unavailable, never inferred from GPS or motion, and leave the total partial.
Time skew and stale feed age remain visible; unlike Nearby Draft, positions are not
interpolated. The plot automatically fits all same-course native XY positions.

The walkthrough uses the statically traced default draft algorithm: a query point
**1.55 m ahead of your rider**, a 14.85 m 3D distance gate measured from that point,
1.3 m shifted candidate angular apex, cosine threshold 0.96, quadratic falloff
0.15, strongest-first weights 1, 1/2, 1/4, ..., scale 1.3, and cap 1.5.
Active `DRAFTBOOST` doubles the pre-cap score and raises the cap to 1.7.
Both distance and angular geometry use the query point, not your rider centre.
The table separately shows reference-position separation and query distance.
The plot marks the query point, query-centred distance/proximity gates, and estimated leader.
Your heading is required; the horizontal query offset leaves native Z unchanged
because the client's vertical forward-vector component is not exposed.

The strongest observed positive contributor more than **1.65 m reference separation**
is selected as the estimated leader. Candidate speed must exceed 8 km/h.
When no replacement qualifies, the previous identity is retained, including when
that rider moves inside 1.65 m. Missing leaders retain identity only, not a stale
position/proximity result. No observed leader means unknown initial client state,
not proof that there is no client leader. Tracking continues during Freeze and
resets when your rider/course changes or self data is lost.

The close-draft **1.1 branch is estimated** from latest received draft watts >30
and tracked-leader distance <=3.3 m from your query point. Both gates and their
inputs are displayed. Missing inputs or an unobserved leader give an unknown result;
draft <=30 makes this branch inactive, not proof that the overall aero multiplier is 1.
The latest telemetry draft is only a proxy for the previous client physics tick.
It is an **estimated reconstruction**, not exact client parity: hidden eligibility
(including bike-specific and activity flags), rider modifiers, mode-specific bypasses,
event overrides, candidate ordering/ties, heading alignment in a live session, and
completeness of nearby data are unverified.
Unknown power-up state shows no-van/van alternatives rather than silently assuming no van.
Both aero scenarios remain visible, with the one matching the close-draft estimate
annotated as such, never as confirmed client state. They show saved/reference
versus net/nominal fractions explicitly. The content scrolls independently beneath
the title bar, including in short windows.

The final section compares **calculated draft watts** with raw client `state.draft`,
including the signed **calculated minus client** difference. The independent solo-aero
baseline reuses Power Breakdown's bundled equipment resolver and rider-area/CdA formula,
with raw game speed and no smoothing. It assumes frame upgrade **level 5**; missing
profile weight/height use **75 kg / 183 cm**, explicitly labeled as fallbacks.
Equipment is refreshed every five seconds; missing/unknown equipment leaves watts
unavailable. Power Breakdown's separate window settings are not read.
Calculated reported draft is `soloAero * coefficient * savingFraction`, not the
net/nominal saving. Both 1.0/1.1 estimates remain visible; an unknown coefficient does
not silently select one. The client value is never used to fit the aero baseline,
although it remains an input to the existing close-draft gate estimate.
Partial/asynchronous reconstructions and hidden aero, power-up or event modifiers
can cause discrepancies. This is not effective draft after braking.
Existing Power Breakdown/Nearby Draft models are unchanged.

Refresh the bundled bike stats, physics constants, rolling resistance, and road
surface data for **both Power Breakdown and Nearby Draft** from the repository root:

```powershell
python tools/build_power_breakdown_data.py
```

The builder also refreshes Draft Walkthrough's equipment model and copies the shared
equipment resolver from `shared/sauce_bike_setup.mjs` into all three standalone physics mods.
It uses the current bike database and local Zwift world WADs. If no WADs
are available, existing road-surface bundles are preserved. Other map-based mods
load road geometry directly from Sauce rather than bundling repository route data.

Refresh Power Breakdown's bundled event equipment signatures and wheel asset IDs with:

```powershell
python tools\refresh_equipment_lookup.py --sauce-out mods\sauce_mod_power_breakdown\event-equipment.mjs
```

## Data Sources

- **Bike performance data**: [ZwifterBikes](https://zwifterbikes.web.app) — Cd, weight, and speed measurements for every frame and wheelset
- **Route geometry**: Zwift game WAD checkpoints for lead-ins/laps, calibrated to [ZwiftMap](https://zwiftmap.com) lat/lng and elevation axes
- **Telemetry**: Zwift API — second-by-second power, HR, speed, distance, altitude, GPS coordinates
- **Streamer matching**: YouTube Data API v3 — livestream VOD lookup and trim detection

## Tech Stack

- **Backend**: Flask + Gunicorn
- **Frontend**: Vanilla JS, Plotly.js (charts), Canvas (map), Chart.js (bike comparison)
- **Data processing**: NumPy, Pandas, SciPy (KD-tree route alignment)
- **API access**: Server-side Zwift account; no visitor login or passwords
- **Hosting**: Azure App Service (Linux, Python 3.12, Gunicorn)
- **Analytics pipeline**: Azure Function + Azure Data Explorer (see [ZWIFTGAMES.md](azure_function/ZWIFTGAMES.md))

## Local Development

1. Clone and install (a virtual environment is recommended):
   ```bash
   git clone https://github.com/YOUR_USERNAME/zwifttools.git
   cd zwifttools
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements-dev.txt
   ```
   `requirements-dev.txt` pulls in `requirements.txt` plus the test tools (pytest). Use plain
   `requirements.txt` if you only want to run the app.

2. Set environment variables (API credentials are required only for live Zwift data):
   - `YOUTUBE_API_KEY` — YouTube stream matching for Race Replay
   - `SECRET_KEY` — Flask session secret (auto-generated if unset)
   - `AZURE_STORAGE_CONNECTION_STRING` — Azure Blob Storage for race data caching
   - `AZURE_STORAGE_CONTAINER` — blob container name (default: `race-cache`)
   - `ZWIFT_USERNAME` / `ZWIFT_PASSWORD` — dedicated server account for the website's live Zwift API access (also used by headless collectors when configured). Keep these in Azure application settings/secret storage, never source code or browser storage. Use an account without privileged access to riders' private data.

   Without account configuration, live lookups report service unavailability;
   manual calculations, FIT uploads, static tools, and saved public replays remain
   usable. Coordinate traffic from collectors sharing the account; the website's
   in-process token cache and pacing are not a distributed account-wide quota.

   On migration from visitor authentication, quarantine or remove legacy
   local/blob race caches whose public provenance cannot be established before
   making them available. Do not copy caches of private activities into the new
   public deployment. Legacy visitor tokens are cleared on subsequent requests.

3. Run:
   ```bash
   python app.py
   ```
   Open http://localhost:5000

### Tour of Watopia racing-score export

Export every classified rider's Tour of Watopia race results using your Zwift
email and password. Reuse an existing classification download:

```powershell
python tools\fetch_tour_of_watopia.py --classification-file race_data\tour_of_watopia_2026.json
```

Without `--classification-file`, the script reuses an existing
`race_data/tour_of_watopia_2026.json` (`--output` overrides this), or downloads
and saves the classification if that file is absent. Use
`--refresh-classification` to explicitly download a fresh participant list.
The script prompts for credentials (password input is hidden), or reads
`ZWIFT_USERNAME` / `ZWIFT_PASSWORD` from the environment. It does not save
credentials or tokens. Do not put credentials in source files or share them.

Both collectors and the prediction-analysis script automatically mirror Python
stdout/stderr (progress, rate-limit warnings, errors, and unexpected tracebacks)
to UTF-8 log files while still displaying them live in the terminal. Logs are
flushed after every write, append across restarts, and include UTC start/end
times and exit codes. Interactive login prompts and input are excluded from
logging; password entry remains hidden. Do not wrap the commands in a
PowerShell output pipeline such as `Tee-Object`, which can hide login prompts.

Collectors default to the CSV output path with its suffix replaced by `.log`;
`--classification-only` uses the classification JSON output path instead.
Analysis defaults to `analysis.log` inside its output directory. All three
scripts accept `--log-file PATH` to override the destination. For the full-run
VS Code tasks (including **Zwift: resume full collection with logs**), these are:

- `race_data/tour_of_watopia_2026_full_zrs.log`
- `race_data/tour_of_watopia_2026_full_velo.log`
- `race_data/prediction_analysis_full/analysis.log`

These are Python-native logs, not the older `full_zrs_collection.log` pipeline
log. A log cannot recover previous runs or record the cause of an abrupt
process termination, but already-written progress remains on disk.

The default table is `race_data/tour_of_watopia_2026.csv` (`--csv-output`
overrides this), with exactly these columns:

| Column | Source |
|--------|--------|
| `profileId` | Rider profile ID |
| `eventId` | Race event ID |
| `eventSubgroupId` | Race subgroup ID |
| `previousScore` | `scoreHistory.previousScore`, the racing score before the race |
| `rank` | Rank from that rider's race result |
| `newScore` | `scoreHistory.newScore`, the racing score after the race |

`newScore` is appended after the original five columns. Cached histories
already retain `scoreHistory.newScore`; rerun with the same dates to regenerate
the CSV without downloading completed rider histories again.

Each unique classified rider's race history is paginated from **2026-10-01**
through the API `to` date (initial default: tomorrow UTC). Override dates with
`--since YYYY-MM-DD --until YYYY-MM-DD`. Completed rider histories, including
unmodified API payloads, are cached under `race_data/tow_histories`
(`--history-cache` overrides this). The run's date range is saved in
`download_state.json` inside that directory, so crossing midnight does not
silently change the default end date on the next run. An explicit `--until`
overrides the saved end date. Rerunning with the same dates resumes from these
caches; cached progress lines are labeled `(cached)` and make no history
requests. Remove specific rider cache files if you want to refresh them.
A different date range uses separate cache files.

For older downloads made before the saved run-date feature, select the
original end date from the history filenames once. For example, files named
`<profileId>_2026-10-01_2026-10-20.json` are reused by:

```powershell
python tools\fetch_tour_of_watopia.py --until 2026-10-20 --request-interval 0.5
```

This also saves that date for subsequent default reruns.

After all histories are loaded, POST requests to `events/bulk-fetch` retrieve
unique event IDs in batches of at most 50 (`--event-batch-size` overrides this).
HTTP 400/413 batches are recursively split; a failing singleton is reported
with its event ID rather than silently omitted. Validated event details are
cached under `race_data/tow_events` (`--event-cache` overrides this), so a later
failure does not require refetching completed event lookups. Returned events
are cached even when the bulk response omits other IDs. Omitted IDs are
retried through `GET /events/{id}`; the individual response's `id` is
normalized to `eventId`.

If an event is also unavailable individually (HTTP 403/404/410), strict mode
finishes caching available event details and then stops. To continue with an
explicitly incomplete export instead, use:

```powershell
python tools\fetch_tour_of_watopia.py --until 2026-10-20 --request-interval 0.5 --skip-unavailable-events
```

This option warns and excludes results for unavailable events. It does **not**
assume those events are unrelated to Tour of Watopia. The accompanying
`race_data/tour_of_watopia_2026.excluded_events.json` lists the unresolved
event IDs, HTTP statuses, reasons, and affected result counts. With a custom
`--csv-output`, the report is next to that CSV with the
`.excluded_events.json` suffix. An individual 403 means access is forbidden;
it does not establish that the event is private or unrelated to the Tour.
HTTP 400/401/429/5xx, malformed event data,
and invalid/missing tags still stop the export. Unavailable events are not
stored as negative cache entries and will be retried on the next run.

Only results whose event has the exact `tourofwatopia2026` tag
are included (`--league` also sets the tag). All matching attempts are retained,
not only each rider's best attempt. Scores and ranks are not clipped, and
missing scores/ranks remain blank with a warning; neither score is substituted
for the other or replaced by a rider's current score. The export does not
exclude flagged or unqualified results.
Compare ranks within event subgroups rather than treating different fields as
a single ranking.

The script refreshes expired tokens and retries rate limits and transient
server errors. All classification, history, and bulk-event requests share a
minimum **2-second interval between request starts**, including retries.
Use `--request-interval 5` for a slower starting pace. Every HTTP 429 doubles
the interval (up to 60 seconds, or your starting interval if larger), and the
slower interval persists for the rest of that run. Retries after a 429 wait
at least 30, 60, then 120 seconds and honor longer `Retry-After` values in
either seconds or HTTP-date form. Invalid headers produce a warning and use
local backoff. These are conservative defaults, not a verified Zwift rate
limit; a new run starts at the configured interval.

Stop any running copy before restarting the updated script so separate
processes do not compete for the same API quota. If rate limiting persists,
allow a cooldown before resuming with the same dates and a larger interval.
History, schema, or missing event-detail errors exit nonzero
without replacing the final CSV; completed history caches remain available.
The CSV and JSON writes use temporary files followed by replacement. All
default data paths are git-ignored.

The default classification includes the curly quotes in the supplied results
URL. If Zwift's successful browser request uses plain `overall`, run:

```powershell
python tools\fetch_tour_of_watopia.py --classification overall
```

Use `--classification-only` for the original classification-only JSON download.
Use `--page-size` to change the requested pagination size. Classification and
history endpoints accept either entry arrays or objects with an `entries`
array; bulk event details accept an event array or an object with an `events`
array. Live history and bulk requests still require verification with your
Zwift credentials.

Classification rider IDs are deduplicated across pages before fetching
histories. Entries without a profile ID are retained in the raw snapshot but
excluded from history requests with an explicit warning; malformed nonempty
IDs still stop the run. A live classification can change during pagination,
so its reported total may differ slightly from the unique rider count.

### ZwiftRacing.app event-rating export

After the ZRS export finishes, use its unique event IDs to download all riders
from every pen of each event's ZwiftRacing.app page. Install the optional
browser dependencies once:

```powershell
python -m pip install -r requirements-scraping.txt
python -m playwright install chromium
python tools\fetch_zwiftracing_results.py --login
```

The script opens a dedicated Chromium window. Sign in to ZwiftRacing.app
there using the site's normal login flow, open the requested event results,
and press Enter in the terminal when they are visible. Do not type credentials
into the terminal or share cookies/tokens. Subsequent runs reuse the session:

```powershell
python tools\fetch_zwiftracing_results.py
```

Use `--login` again if sign-in expires. Requests are browser navigations in that
same authenticated context, not cookie copies into a separate HTTP client.
The browser stays visible during the export; do not navigate it away or close
it until the script finishes. If all event details are already cached, no
browser is needed unless `--login` or `--refresh` is used.

By default the browser profile is stored at
`~/.zwifttools/zwiftracing-browser` (on Windows, under your user directory),
outside the repository. `--browser-profile` selects another dedicated profile.
It contains sensitive authentication data: do not share it, check it into git,
or point this option at your everyday browser profile. Only one script process
may use a profile at a time.

The script does not read `ZWIFT_USERNAME` / `ZWIFT_PASSWORD`; any sign-in
credentials are entered only into the browser's normal login pages.
The default input is
`race_data/tour_of_watopia_2026.csv` (`--input` overrides this); only its
`eventId` column is needed. Events are deduplicated, but riders are **not**
restricted to those appearing in the input CSV. The input is assumed to have
already been filtered to Tour of Watopia events.

The default output is `race_data/tour_of_watopia_2026_velo.csv` (`--output`
overrides this), with these columns:

| Column | Event detail source |
|--------|-----------------------------------------|
| `profileId` | `pens[].riders[].riderId` |
| `eventId` | `eventId` |
| `eventSubgroupId` | `pens[].id` |
| `position` | `pens[].riders[].position` |
| `expectedPosition` | `pens[].riders[].expectedPosition` |
| `ratingBefore` | `pens[].riders[].ratingBefore` |
| `ratingAfter` | `pens[].riders[].rating` |

These are the **top-level rider ratings**, not the different scale in
`velo.elo.before/after` or `velo.seed.before/after`. Missing positions and
ratings remain blank with a warning, and raw values are never clipped,
rounded, or substituted from the nested ratings.
Riders explicitly marked `didNotFinish: true` are excluded from missing
`expectedPosition` warning counts, but their rows and blank cells are retained.
Other missing-field warnings still include DNF riders.
When ZwiftRacing omits a pen's subgroup ID, the script uses an exact pen-name
to `subgroupLabel` match from the same event in `race_data/tow_events`
(`--zwift-event-cache` overrides this directory). If no match exists, riders
are retained with blank `eventSubgroupId` cells and a warning. Raw
ZwiftRacing cache data is not changed by this recovery.

The script reads the current page's decoded TanStack Router event loader data,
waiting up to 15 seconds for it to be ready. Older pages containing
`__NEXT_DATA__.props.pageProps.detail` remain supported. The browser runs
JavaScript as part of the site's normal login and page navigation.
Validated event details are cached under `race_data/zwiftracing_events`
(`--cache-dir` overrides this). Rerunning reuses completed events; `--refresh`
redownloads them. Unfinalized results are retained with a warning, so refresh
them later if needed. If a pen's reported rider count exceeds the supplied
rider list, the script warns and exports all available riders with their
original positions. Such datasets may be incomplete; no synthetic riders or
renumbered positions are introduced. The raw discrepancy remains in the cache
and is warned about again on reruns. Parsing and HTTP errors still stop the
export without replacing the final CSV; completed caches remain available.

Requests use the same pacing/backoff helper as the ZRS downloader: 2-second
starting intervals, adaptive slowdown on 429, and numeric or HTTP-date
`Retry-After` support. Use `--request-interval` to adjust the starting interval.
Each process has its own pacer. If the site keeps rate-limiting requests,
stop and allow a cooldown rather than running multiple copies.

To test a single event without waiting for the ZRS CSV:

```powershell
python tools\fetch_zwiftracing_results.py --login --event-id 5722198 --output race_data\velo_sample.csv
```

Repeat `--event-id` for multiple events. Authentication does not guarantee
that automated downloads are permitted or remove rate limits. A 429 still
uses cooldowns and eventually stops; the script does not bypass verification
challenges or access controls. Live account sign-in must be completed by the
user; tests do not require real credentials.

### Comparing ZRS and ZwiftRacing predictions

After both downloads complete, run:

```powershell
python tools\analyze_racing_predictions.py
```

The script joins on profile, event, and subgroup IDs; loads DNF metadata from
the ZwiftRacing cache; and evaluates the same matched finishers with complete
predictors in subgroups containing at least three eligible riders. It compares
pre-race ZRS, the exported ZwiftRacing `ratingBefore`, published
`expectedPosition`, and nested `velo.elo.before` separately. Post-race scores
are never used as predictors.

Metrics include within-subgroup pairwise ordering accuracy (half credit for
prediction ties), Spearman correlation, matched-subset rank error, and winner
pick accuracy where the actual winner is present. Original source scores and
positions are not clipped. Matched-subset ranks are derived analytical values,
not replacements for the source positions. Paired event-level bootstrap
intervals, larger-field sensitivity, alternate outcome rankings, and coverage
counts are included. Repeat riders can still create dependence across events.

Outputs under `race_data/prediction_analysis` are `summary.json`,
`subgroup_metrics.csv`, and `matched_predictions.csv`. Use `--zrs`, `--velo`,
`--cache`, and `--output-dir` to analyze separate downloads without replacing
existing outputs. Missing join keys or ambiguous metadata cause an explicit
error rather than silently changing the comparison cohort.

The VS Code task **Zwift: full ratings collection and analysis** refreshes the
classification, collects ZRS histories through the fixed `--until` date shown
in the task, refreshes the corresponding ZwiftRacing event pages, and then
runs this analysis. New files use the `tour_of_watopia_2026_full_` prefix,
with analysis saved under `race_data/prediction_analysis_full`. Each stage
starts only if the previous one succeeds. Completed history and event caches
remain reusable if a stage fails; `--refresh` intentionally updates cached
ZwiftRacing pages. Collection may take many hours and requires the interactive
Zwift credential prompt and an available ZwiftRacing browser session.

### Running tests

Python tests (in `tests/`, all synthetic data — no Zwift login or cached races needed):
```bash
python -m pytest tests                          # everything
python -m pytest tests/test_race_analyzer.py    # one file
python -m pytest tests -k near_miss             # tests matching a name
```

JavaScript tests (`tests/*.test.cjs`, need Node 18+, no npm install):
```bash
node --test tests/*.test.cjs
```

> CI (`.github/workflows/deploy.yml`) runs `python -m unittest discover -s tests`, which only picks up
> `unittest.TestCase` classes — pytest-style test functions are skipped there. Run `pytest` locally to
> cover everything.

## Deployment

Deployed to **Azure App Service** via GitHub Actions. The **Azure Function** (Zwift Games ETL) is deployed separately.

### Azure Setup (one-time)

1. Create a Resource Group and App Service in the Azure Portal
2. Download the **Publish Profile** from the App Service
3. Download the **Publish Profile** from the Function App
4. Add these GitHub repo secrets:
   - `AZURE_WEBAPP_NAME` — your app service name (e.g., `zwifttools`)
   - `AZURE_WEBAPP_PUBLISH_PROFILE` — the full XML publish profile for the App Service
   - `AZURE_FUNCTIONAPP_PUBLISH_PROFILE` — the full XML publish profile for the Function App

Pushes to `main` trigger automatic deployment:
- **Web app** changes → `deploy.yml` (ignores `azure_function/`)
- **Azure Function** changes → `deploy-function.yml` (triggers on `azure_function/` changes only)

## License

ZwiftTools is licensed under the [MIT License](LICENSE), permitting personal and
commercial use, modification, and redistribution subject to its terms.
Third-party code, assets, and data remain subject to their respective licenses
and terms.