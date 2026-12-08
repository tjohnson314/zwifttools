/**
 * Race Replay — client-side playback engine.
 *
 * Loads full race data as JSON from the server, then handles:
 *   - Playback controls (play / pause / scrub / speed)
 *   - Rider table with live positions, gaps, power, HR, speed, 1-min power
 *   - Elevation profile with rider dots (Plotly.js)
 *   - Peloton elevation chart (colored group bars)
 *   - Peloton details panel
 *   - Zoom & follow-rider controls
 */

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
let raceData = null;          // Full race JSON from server
let currentTime = 0;          // Current playback time (seconds)
let isPlaying = false;
let playbackSpeed = 5;        // Multiplier
let lastFrameTs = null;       // For requestAnimationFrame delta
let animFrameId = null;
let selectedRank = null;      // Clicked rider rank
let checkedRanks = new Set();  // Checked riders for highlighting
let hideLateJoiners = true;    // Hide late joiners by default
let sortField = 'position';
let sortAsc = true;

// Efficiency table sort state (null field = race/finish order)
let effSortField = null;
let effSortAsc = true;

// Rider analysis state
let analysisRank = null;       // Rider the analysis panel is showing
let analysisRequestId = 0;     // Drops stale responses when the rider changes quickly
const CP_MODEL_STORAGE_PREFIX = 'criticalPowerModelV2:';

// Rider lookup for O(1) access: rank -> rider object with typed arrays
let riderLookup = {};

// Pre-built elevation trace (shared across frames)
let elevationTrace = null;

// Zoom state
let viewXMin = 0;
let viewXMax = 25;            // Will be set to finish_line_km on load
let viewWidth = 25;           // Current zoom level in km
let followRider = true;       // Auto-follow selected rider
let showWkg = localStorage.getItem('powerUnit') === 'wkg';  // Toggle: false=watts, true=W/kg
let chartMode = 'riders';  // 'riders' or 'peloton'
let showRouteSegments = false;
let routeSegmentTraces = [];

const SEGMENT_COLORS = { sprint: '#4dd0e1', kom: '#ffb74d', segment: '#aed581' };

function routeSegmentLabel(segment) {
    const pass = segment.pass > 1 ? ` (pass ${segment.pass})` : '';
    const lap = raceData.route_segments.some(item => item.lap > 1) ? ` - lap ${segment.lap}` : '';
    return segment.name + pass + lap;
}

// Guards against overlapping fetch/load cycles (double-click or URL auto-load
// racing with a manual click), which would otherwise load the race twice.
let raceOpInProgress = false;

// YouTube stream links data
let streamLinks = [];         // [{streamer_name, youtube_url, offset_seconds, stream_title}]

// Plotly chart div references
const DARK_BG = 'rgba(0,0,0,0)';
const GRID_COLOR = 'rgba(255,255,255,0.08)';
const PLOTLY_LAYOUT_BASE = {
    paper_bgcolor: DARK_BG,
    plot_bgcolor: DARK_BG,
    font: { color: '#aaa', size: 11 },
    margin: { l: 50, r: 20, t: 10, b: 40 },
    xaxis: { gridcolor: GRID_COLOR, zeroline: false },
    yaxis: { gridcolor: GRID_COLOR, zeroline: false },
};

// Peloton colors
const PELOTON_COLORS = [
    '#29b6f6', '#66bb6a', '#ffa726', '#ef5350', '#ab47bc',
    '#26c6da', '#9ccc65', '#ffca28', '#ec407a', '#7e57c2',
];

// Category colors (A–E) — matching Zwift's official category colors
const CATEGORY_COLORS = {
    A: '#c62828',   // red
    B: '#2e7d32',   // green
    C: '#1565c0',   // blue
    D: '#f9a825',   // yellow
    E: '#6a1b9a',   // purple
};

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------
document.addEventListener('DOMContentLoaded', () => {
    bindEvents();

    // Auto-load race from URL parameters (e.g. ?activity_id=12345&all_subgroups=1)
    const params = new URLSearchParams(window.location.search);
    const urlActivityId = params.get('activity_id');
    const urlAllSubgroups = params.get('all_subgroups');
    if (urlAllSubgroups === '1') {
        document.getElementById('all-subgroups-check').checked = true;
    }
    if (urlActivityId) {
        document.getElementById('activity-input').value = urlActivityId;
        // If it looks like a cached race ID, load directly without hitting
        // the fetch_stream endpoint.
        if (urlActivityId.startsWith('race_data_') || urlActivityId.startsWith('race_event_')) {
            loadRaceById(urlActivityId);
        } else {
            // Try resolving to a cached race first (no auth needed)
            tryLoadCachedOrFetch(urlActivityId, urlAllSubgroups === '1');
        }
    }
});

function bindEvents() {
    document.getElementById('fetch-btn').addEventListener('click', () => fetchRace(false));
    document.getElementById('refetch-btn').addEventListener('click', () => fetchRace(true));
    document.getElementById('play-btn').addEventListener('click', togglePlay);
    document.getElementById('time-slider').addEventListener('input', onSliderInput);

    // Spacebar to toggle play/pause (only when not typing in an input)
    document.addEventListener('keydown', e => {
        if (e.code === 'Space' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) {
            e.preventDefault();
            if (raceData) togglePlay();
        }
    });
    document.getElementById('speed-select').addEventListener('change', e => {
        playbackSpeed = parseInt(e.target.value);
    });

    // Power unit toggle (W / W/kg) — restore saved preference
    if (showWkg) {
        const wkgRadio = document.querySelector('input[name="power-unit"][value="wkg"]');
        if (wkgRadio) wkgRadio.checked = true;
    }
    document.querySelectorAll('input[name="power-unit"]').forEach(radio => {
        radio.addEventListener('change', e => {
            showWkg = e.target.value === 'wkg';
            localStorage.setItem('powerUnit', showWkg ? 'wkg' : 'watts');
            updateFrame();
        });
    });
    document.getElementById('check-all').addEventListener('change', e => {
        if (!raceData) return;
        if (e.target.checked) {
            raceData.riders.forEach(r => checkedRanks.add(r.rank));
        } else {
            checkedRanks.clear();
        }
        updateFrame();
    });

    // Zoom controls
    document.getElementById('zoom-slider').addEventListener('input', e => {
        viewWidth = parseFloat(e.target.value);
        document.getElementById('zoom-label').textContent = viewWidth.toFixed(1) + ' km';
        updateViewRange();
        updateFrame();
    });
    document.getElementById('follow-rider-select').addEventListener('change', e => {
        const val = e.target.value;
        if (val === '') {
            selectedRank = null;
            followRider = false;
        } else {
            selectedRank = parseInt(val);
            followRider = true;
            updateViewRange();
            selectAnalysisRider(selectedRank);
        }
        updateFrame();
    });
    document.getElementById('show-route-segments')?.addEventListener('change', e => {
        showRouteSegments = e.target.checked;
        updateFrame();
    });
    window.addEventListener('resize', () => {
        if (raceData) requestAnimationFrame(updateFrame);
    });

    // Rider analysis controls
    document.getElementById('analysis-rider-select')?.addEventListener('change', e => {
        selectAnalysisRider(parseInt(e.target.value), true);
    });
    document.getElementById('analysis-run-btn')?.addEventListener('click', runAnalysis);
    document.getElementById('analysis-use-saved-cp')?.addEventListener('click', () => {
        fillSavedCp();
        runAnalysis();
    });
    ['analysis-cp', 'analysis-wprime'].forEach(id => {
        document.getElementById(id)?.addEventListener('keydown', e => {
            if (e.key === 'Enter') runAnalysis();
        });
    });

    // Sortable table headers
    document.querySelectorAll('#rider-table th.sortable').forEach(th => {
        th.addEventListener('click', () => {
            const field = th.dataset.sort;
            if (sortField === field) {
                sortAsc = !sortAsc;
            } else {
                sortField = field;
                sortAsc = true;
            }
            updateRiderTable();
        });
    });

    // Sortable efficiency table headers
    document.querySelectorAll('#efficiency-table th.sortable').forEach(th => {
        th.addEventListener('click', () => {
            const field = th.dataset.effSort;
            if (effSortField === field) {
                effSortAsc = !effSortAsc;
            } else {
                effSortField = field;
                // Names read best ascending; metrics most-interesting descending.
                effSortAsc = field === 'name';
            }
            renderEfficiencyTable();
        });
    });
}

// ---------------------------------------------------------------------------
// Try cached race lookup, fall back to fetch from Zwift API
// ---------------------------------------------------------------------------
async function tryLoadCachedOrFetch(activityId, allSubgroups) {
    try {
        let url = `/api/race/resolve?activity_id=${encodeURIComponent(activityId)}`;
        if (allSubgroups) url += '&all_subgroups=1';
        const resp = await fetch(url);
        if (resp.ok) {
            const data = await resp.json();
            if (data.found && data.race_id) {
                await loadRaceById(data.race_id);
                return;
            }
        }
    } catch (e) {
        // Resolve failed — fall through to normal fetch
    }
    fetchRace(false);
}

// ---------------------------------------------------------------------------
// Race list
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Fetch race from Zwift API (with SSE progress streaming)
// ---------------------------------------------------------------------------
async function fetchRace(forceRefresh = false) {
    const input = document.getElementById('activity-input').value.trim();
    if (!input) return;
    if (raceOpInProgress) return;  // ignore overlapping fetch/load cycles
    setRaceBusy(true);

    showStatus('Fetching race data from Zwift API...', 'info');
    showLoading('Connecting to Zwift API...');
    showProgress(0, 0, '');

    const allSubgroups = document.getElementById('all-subgroups-check').checked;

    // Update URL to reflect current parameters
    const urlParams = new URLSearchParams();
    urlParams.set('activity_id', input);
    if (allSubgroups) urlParams.set('all_subgroups', '1');
    history.replaceState(null, '', '?' + urlParams.toString());

    let url = `/api/race/fetch_stream?activity_id=${encodeURIComponent(input)}`;
    if (forceRefresh) url += '&force_refresh=1';
    if (allSubgroups) url += '&all_subgroups=1';

    try {
        const response = await fetch(url);
        if (!response.ok) {
            hideProgress();
            hideLoading();
            showStatus(`Server error: ${response.status}`, 'error');
            return;
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let finalData = null;

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });

            // Parse SSE events from buffer (delimited by blank lines)
            let idx;
            while ((idx = buffer.indexOf('\n\n')) !== -1) {
                const chunk = buffer.slice(0, idx);
                buffer = buffer.slice(idx + 2);
                for (const line of chunk.split('\n')) {
                    if (!line.startsWith('data: ')) continue;
                    try {
                        const data = JSON.parse(line.slice(6));
                        if (data.progress) {
                            if (data.type === 'category') {
                                showLoading(`Fetching Category ${data.name}`);
                            } else if (data.type === 'status') {
                                showLoading(data.name);
                            } else {
                                const countText = data.total > 0 ? `${data.current}/${data.total}` : `${data.current}`;
                                showLoading(`Fetching rider ${countText}: ${data.name}`);
                            }
                            showProgress(data.current, data.total, data.name);
                        } else {
                            finalData = data;
                        }
                    } catch { }
                }
            }
        }

        hideProgress();
        hideLoading();

        if (!finalData) {
            showStatus('No response received from server.', 'error');
            return;
        }

        if (finalData.error) {
            console.error('Race fetch error:', finalData.error);
            showStatus(finalData.error, 'error');
            return;
        }

        if (finalData.success) {
            showStatus(finalData.message, 'success');
            await loadRaceById(finalData.race_id, true);
        }
    } catch (e) {
        hideProgress();
        hideLoading();
        console.error('Fetch stream error:', e);
        showStatus('Connection lost while fetching race data.', 'error');
    } finally {
        setRaceBusy(false);
    }
}

// ---------------------------------------------------------------------------
// Load race data
// ---------------------------------------------------------------------------
// Disable the fetch buttons while a fetch/load is running so a second click
// can't start an overlapping cycle.
function setRaceBusy(busy) {
    raceOpInProgress = busy;
    const fetchBtn = document.getElementById('fetch-btn');
    const refetchBtn = document.getElementById('refetch-btn');
    if (fetchBtn) fetchBtn.disabled = busy;
    if (refetchBtn) refetchBtn.disabled = busy;
}

async function loadRaceById(raceId, internal = false) {
    // When called directly (URL auto-load, cached-race resolve) guard against a
    // concurrent cycle. When called from fetchRace (internal=true) the guard is
    // already held by the caller.
    if (!internal) {
        if (raceOpInProgress) return;
        setRaceBusy(true);
    }
    showLoading('Loading and cleaning race data...');
    try {
        // Step 1: Load/clean on server
        const loadResp = await fetch('/api/race/load', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ race_id: raceId, refresh_participants: !internal }),
        });
        if (!loadResp.ok) {
            let errMsg = `Server error: ${loadResp.status}`;
            try { const d = await loadResp.json(); errMsg = d.error || errMsg; } catch { }
            hideLoading();
            showStatus(errMsg, 'error');
            return;
        }
        const loadData = await loadResp.json();
        if (loadData.error) {
            hideLoading();
            console.error('Race load error:', loadResp.status, loadData);
            showStatus(loadData.error, 'error');
            return;
        }

        // Step 2: Fetch full data JSON (retry once on truncated response)
        showLoading('Downloading race data...');
        let fullData;
        for (let attempt = 0; attempt < 2; attempt++) {
            const dataResp = await fetch(`/api/race/data/${raceId}`);
            if (!dataResp.ok) {
                let errMsg = `Server error: ${dataResp.status}`;
                try { const d = await dataResp.json(); errMsg = d.error || errMsg; } catch { }
                hideLoading();
                showStatus(errMsg, 'error');
                return;
            }
            try {
                fullData = await dataResp.json();
                break;  // success
            } catch (parseErr) {
                console.warn(`Race data JSON parse failed (attempt ${attempt + 1}):`, parseErr);
                if (attempt === 0) {
                    showLoading('Download interrupted, retrying...');
                    await new Promise(r => setTimeout(r, 1000));
                } else {
                    hideLoading();
                    showStatus('Race data download was incomplete. Please try again.', 'error');
                    return;
                }
            }
        }
        if (fullData.error) {
            hideLoading();
            console.error('Race data error:', fullData);
            showStatus(fullData.error, 'error');
            return;
        }

        hideLoading();
        initRaceData(fullData);
        return true;
    } catch (e) {
        hideLoading();
        console.error('Race load exception:', e);
        showStatus('Error loading race: ' + e.message, 'error');
    } finally {
        if (!internal) setRaceBusy(false);
    }
}

// ---------------------------------------------------------------------------
// Initialize race data and UI
// ---------------------------------------------------------------------------
function updatePowerPlayLink(data) {
    const link = document.getElementById('power-play-link');
    if (!link) return;
    const title = String(data.race_name || '').toLocaleLowerCase();
    const eventId = String(data.event_id || '');
    const matches = title.includes('zwift power play') && /\bstage\s+1\b/.test(title) && /^[1-9]\d*$/.test(eventId);
    link.hidden = !matches;
    if (matches) link.href = `/power-play?event_id=${encodeURIComponent(eventId)}`;
    else link.removeAttribute('href');
}

function initRaceData(data) {
    raceData = data;
    updatePowerPlayLink(data);
    document.getElementById('efficiency-subtitle').textContent = [
        data.equipment_physics || 'Reference bike: level 5 Tarmac SL9 + Princeton Wake',
        ...(data.physics_warnings || []),
    ].join('. ');
    data.route_segments = data.route_segments || [];
    const segmentsCheckbox = document.getElementById('show-route-segments');
    if (segmentsCheckbox) {
        segmentsCheckbox.disabled = data.route_segments.length === 0;
        segmentsCheckbox.checked = showRouteSegments && !segmentsCheckbox.disabled;
        document.getElementById('route-segments-label').textContent = segmentsCheckbox.disabled
            ? 'Route segments unavailable' : 'Show route segments';
    }
    currentTime = data.min_time;
    isPlaying = false;
    selectedRank = null;
    checkedRanks.clear();

    // Show dev warnings on localhost only
    const warningsEl = document.getElementById('dev-warnings');
    if (warningsEl) {
        const isLocal = location.hostname === 'localhost' || location.hostname === '127.0.0.1';
        if (isLocal && data.dev_warnings && data.dev_warnings.length > 0) {
            warningsEl.innerHTML = '<div class="dev-warnings-title">⚠ Dev Warnings</div><ul>' +
                data.dev_warnings.map(w => `<li>${w}</li>`).join('') + '</ul>';
            warningsEl.style.display = 'block';
        } else {
            warningsEl.style.display = 'none';
        }
    }
    data.riders.forEach(r => checkedRanks.add(r.rank));
    riderLookup = {};

    // Initialize zoom to full course
    viewWidth = data.finish_line_km;
    viewXMin = 0;
    viewXMax = data.finish_line_km;
    const zoomSlider = document.getElementById('zoom-slider');
    zoomSlider.max = data.finish_line_km.toFixed(1);
    zoomSlider.value = viewWidth;
    document.getElementById('zoom-label').textContent = viewWidth.toFixed(1) + ' km';

    // Helper: convert array with possible nulls to Float64Array (null → NaN)
    function toF64(arr) {
        return new Float64Array(arr.map(v => v ?? NaN));
    }

    // Build typed-array lookup for each rider for fast interpolation
    // Log finish-calibrated replay clock offsets if present
    const offsetRiders = data.riders.filter(r => r.ttt_time_offset != null);
    if (offsetRiders.length > 0) {
        console.log('%c Replay Clock Offsets Applied ', 'background: #4a90d9; color: white; font-weight: bold');
        offsetRiders.forEach(r => {
            console.log(`  Rider ${r.rank} (${r.name}): offset = ${r.ttt_time_offset.toFixed(1)}s`);
        });
    }

    data.riders.forEach(r => {
        riderLookup[r.rank] = {
            rank: r.rank,
            name: r.name,
            team: r.team,
            category: r.category || null,
            activity_id: r.activity_id || null,
            zwift_id: r.zwift_id || null,
            weight_kg: r.weight_kg || 75.0,
            is_late_joiner: r.is_late_joiner || false,
            start_offset_sec: Number(r.start_offset_sec) || 0,
            segment_distance_anomaly: r.segment_distance_anomaly || false,
            alignment_warning: r.alignment_warning || null,
            finish_time_sec: r.finish_time_sec,
            time_sec: new Float64Array(r.time_sec),
            distance_km: toF64(r.distance_km),
            altitude_m: r.altitude_m.length ? toF64(r.altitude_m) : null,
            speed_kmh: r.speed_kmh.length ? toF64(r.speed_kmh) : null,
            power_watts: r.power_watts.length ? toF64(r.power_watts) : null,
            draft_watts: r.efficiency?.draft_watts?.length
                ? toF64(r.efficiency.draft_watts) : null,
            hr_bpm: r.hr_bpm.length ? toF64(r.hr_bpm) : null,
            lat: r.lat && r.lat.length ? toF64(r.lat) : null,
            lng: r.lng && r.lng.length ? toF64(r.lng) : null,
            min_time: r.time_sec[0],
            max_time: r.time_sec[r.time_sec.length - 1],
        };
    });

    // Show panels
    document.getElementById('race-info').style.display = 'flex';
    document.getElementById('playback-panel').style.display = 'block';
    document.getElementById('table-panel').style.display = 'block';
    document.getElementById('elevation-panel').style.display = 'block';
    document.getElementById('peloton-details-panel').style.display = chartMode === 'peloton' ? 'block' : 'none';
    document.getElementById('zoom-controls').style.display = 'flex';
    const efficiencyPanel = document.getElementById('efficiency-panel');
    efficiencyPanel.style.display = 'block';
    renderEfficiencyTable();

    // Initialize map if map config is available
    if (data.map_config) {
        document.getElementById('map-panel').style.display = 'block';
        initMap(data.map_config, data.route_latlng);
    } else {
        document.getElementById('map-panel').style.display = 'none';
    }

    // Populate follow-rider dropdown
    const followSelect = document.getElementById('follow-rider-select');
    followSelect.innerHTML = '<option value="">None</option>';
    const sortedRiders = [...data.riders].sort((a, b) => a.name.localeCompare(b.name));
    for (const r of sortedRiders) {
        const opt = document.createElement('option');
        opt.value = r.rank;
        opt.textContent = r.name;
        followSelect.appendChild(opt);
    }
    followRider = false;

    // Auto-follow the source rider (whose activity ID was used to fetch)
    if (data.source_activity_id) {
        const sourceRider = data.riders.find(r => r.activity_id === data.source_activity_id);
        if (sourceRider) {
            selectedRank = sourceRider.rank;
            followSelect.value = String(sourceRider.rank);
            followRider = true;
        }
    }

    initAnalysisPanel(data, sortedRiders);

    // Race info
    const routeEl = document.getElementById('info-route');
    const routeName = data.route_name || 'Unknown';
    if (data.route_slug) {
        routeEl.innerHTML = `<a href="https://zwiftinsider.com/route/${data.route_slug}/" target="_blank" rel="noopener">${routeName}</a>`;
    } else {
        routeEl.textContent = routeName;
    }
    const lateJoinerCount = data.riders.filter(r => r.is_late_joiner).length;
    document.getElementById('info-riders').textContent = data.riders.length;

    // Show/hide late joiner checkbox (only when there are late joiners)
    const lateJoinerEl = document.getElementById('info-late-joiners');
    if (lateJoinerCount > 0) {
        lateJoinerEl.style.display = '';
        document.getElementById('late-joiner-label').textContent =
            `Hide ${lateJoinerCount} late joiner${lateJoinerCount === 1 ? '' : 's'}`;
        const cb = document.getElementById('hide-late-joiners');
        cb.checked = true;
        hideLateJoiners = true;
        cb.addEventListener('change', () => {
            hideLateJoiners = cb.checked;
            updateFrame();
        });
    } else {
        lateJoinerEl.style.display = 'none';
    }
    document.getElementById('info-finish').textContent = data.finish_line_km.toFixed(2) + ' km';
    document.getElementById('info-duration').textContent = formatTime(data.max_time - data.min_time);

    // Show official staggered starts for chase/handicap events. Rider clocks
    // are already shifted by these offsets in the merged API response.
    const startGroups = data.start_groups || [];
    const hasStaggeredStarts = startGroups.some(group => group.offset_seconds > 0);
    const startGroupsEl = document.getElementById('info-start-groups');
    if (hasStaggeredStarts) {
        document.getElementById('start-groups-label').textContent = startGroups
            .map(group => {
                const offset = Number(group.offset_seconds) || 0;
                return `${group.label || 'Group'} ${offset > 0 ? '+' : ''}${formatTime(offset)}`;
            })
            .join(' · ');
        startGroupsEl.style.display = '';
    } else {
        startGroupsEl.style.display = 'none';
    }

    // Segment distance anomaly summary (Zwift lead-in distance bug)
    const anomalyCount = data.riders.filter(r => r.segment_distance_anomaly).length;
    const anomalyEl = document.getElementById('info-seg-anomaly');
    if (anomalyEl) {
        if (anomalyCount > 0) {
            anomalyEl.style.display = '';
            anomalyEl.querySelector('span').textContent =
                `${anomalyCount} rider${anomalyCount === 1 ? '' : 's'} affected by lead-in distance bug`;
        } else {
            anomalyEl.style.display = 'none';
        }
    }

    // Alignment warning summary (activity cut off before finish, offset estimated)
    const alignmentWarningCount = data.riders.filter(r => r.alignment_warning).length;
    const alignmentWarningEl = document.getElementById('info-alignment-warning');
    if (alignmentWarningEl) {
        if (alignmentWarningCount > 0) {
            alignmentWarningEl.style.display = '';
            alignmentWarningEl.querySelector('span').textContent =
                `${alignmentWarningCount} rider${alignmentWarningCount === 1 ? '' : 's'} had a cut-off activity — alignment estimated, may be misaligned`;
        } else {
            alignmentWarningEl.style.display = 'none';
        }
    }

    // Results links (Zwift + ZwiftPower)
    const resultsContainer = document.getElementById('info-results-links');
    if (data.event_id) {
        const links = [];
        if (data.event_subgroup_id) {
            links.push(`<a href="https://www.zwift.com/events/view/${data.event_id}/${data.event_subgroup_id}/1#results" target="_blank" rel="noopener">Zwift</a>`);
        }
        links.push(`<a href="https://zwiftpower.com/events.php?zid=${data.event_id}" target="_blank" rel="noopener">ZwiftPower</a>`);
        document.getElementById('info-results').innerHTML = links.join(' · ');
        resultsContainer.style.display = '';
    } else {
        resultsContainer.style.display = 'none';
    }

    // Slider
    const slider = document.getElementById('time-slider');
    slider.min = Math.floor(data.min_time);
    slider.max = Math.floor(data.max_time);
    slider.value = slider.min;
    document.getElementById('time-end').textContent = formatTime(data.max_time - data.min_time);

    // Build elevation trace
    // Pre-compute gradient text for each elevation point
    const eDist = data.elevation_profile.distance_km;
    const eAlt = data.elevation_profile.altitude_m;
    const gradientText = eDist.map((d, i) => {
        const grad = calcGradient(eDist, eAlt, i);
        return `Gradient: ${grad >= 0 ? '+' : ''}${grad.toFixed(1)}%`;
    });

    elevationTrace = {
        x: eDist,
        y: eAlt,
        type: 'scatter',
        mode: 'lines',
        fill: 'tozeroy',
        fillcolor: 'rgba(255,255,255,0.04)',
        line: { color: 'rgba(255,255,255,0.2)', width: 1 },
        text: gradientText,
        hoverinfo: 'text',
        hoverlabel: { bgcolor: '#1e2a3a', bordercolor: '#444', font: { color: '#fff', size: 12 } },
        name: 'Elevation',
    };
    routeSegmentTraces = buildRouteSegmentTraces();

    // Update URL with activity ID so the link is shareable
    if (data.source_activity_id) {
        const url = new URL(window.location);
        url.searchParams.set('activity_id', data.source_activity_id);
        window.history.replaceState({}, '', url);
    }

    // Initial render
    initCharts();
    updateFrame();
    showStatus('Race loaded — use playback controls to replay.', 'success');

    // Fetch YouTube stream links (async, non-blocking)
    fetchStreamLinks(data.race_id);
    if (typeof initRaceComparisons === 'function') initRaceComparisons(data);
}

// ---------------------------------------------------------------------------
// Playback
// ---------------------------------------------------------------------------
function togglePlay() {
    isPlaying = !isPlaying;
    document.getElementById('play-btn').textContent = isPlaying ? '⏸' : '▶';
    if (isPlaying) {
        lastFrameTs = performance.now();
        animFrameId = requestAnimationFrame(animationLoop);
    } else {
        if (animFrameId) cancelAnimationFrame(animFrameId);
    }
}

function animationLoop(timestamp) {
    if (!isPlaying || !raceData) return;

    const dt = (timestamp - lastFrameTs) / 1000; // seconds
    lastFrameTs = timestamp;

    currentTime += dt * playbackSpeed;
    if (currentTime >= raceData.max_time) {
        currentTime = raceData.max_time;
        isPlaying = false;
        document.getElementById('play-btn').textContent = '▶';
    }

    updateFrame();
    if (isPlaying) animFrameId = requestAnimationFrame(animationLoop);
}

function onSliderInput(e) {
    currentTime = parseInt(e.target.value);
    updateFrame();
}

// ---------------------------------------------------------------------------
// Per-frame update (called ~60fps while playing or on slider change)
// ---------------------------------------------------------------------------
function updateFrame() {
    const t = Math.round(currentTime);

    // Update slider & time display
    document.getElementById('time-slider').value = t;
    document.getElementById('time-display').textContent = formatTime(t - raceData.min_time);

    // Calculate rider positions at time t
    const positions = getRiderPositions(t);

    // Follow selected rider if zoomed in
    if (followRider && selectedRank !== null) {
        const sel = positions.find(p => p.rank === selectedRank);
        if (sel) updateViewRangeAroundRider(sel.distance_km);
    }

    // Calculate pelotons
    const pelotons = findPelotons(positions, t);

    updateRiderTable(positions);
    if (chartMode === 'riders') {
        updateElevationChart(positions);
    } else {
        updatePelotonChart(positions, pelotons);
        updatePelotonDetails(pelotons);
    }
    updateMap(positions);
    if (streamLinks.length) updateStreamLinks();
}

// ---------------------------------------------------------------------------
// Rider positions at time t
// ---------------------------------------------------------------------------
function getRiderPositions(t) {
    const positions = [];

    for (const r of raceData.riders) {
        const rl = riderLookup[r.rank];
        if (!rl || t < rl.start_offset_sec || t < rl.min_time || t > rl.max_time) continue;
        const finished = r.finish_time_sec != null && t >= r.finish_time_sec;
        if (hideLateJoiners && rl.is_late_joiner) continue;

        const sampleTime = finished ? r.finish_time_sec : t;

        // Binary search for the index
        const idx = binarySearch(rl.time_sec, sampleTime);
        if (idx < 0) continue;

        const sampledDistance = interpolate(
            rl.time_sec, rl.distance_km, sampleTime, idx
        );
        const dist = finished ? raceData.finish_line_km : sampledDistance;
        const noData = isNaN(dist);
        const pos = {
            rank: r.rank,
            name: r.name,
            team: r.team,
            category: rl.category,
            activity_id: rl.activity_id,
            weight_kg: rl.weight_kg,
            segment_distance_anomaly: rl.segment_distance_anomaly,
            alignment_warning: rl.alignment_warning,
            finish_time_sec: r.finish_time_sec,
            no_data: noData,
            distance_km: dist,
            speed_kmh: noData ? NaN : (rl.speed_kmh ? interpolate(rl.time_sec, rl.speed_kmh, sampleTime, idx) : 0),
            power_watts: noData ? NaN : (rl.power_watts ? stepInterpolate(rl.time_sec, rl.power_watts, sampleTime, idx) : 0),
            draft_watts: noData || !rl.draft_watts ? NaN : stepInterpolate(rl.time_sec, rl.draft_watts, sampleTime, idx),
            hr_bpm: noData ? NaN : (rl.hr_bpm ? interpolate(rl.time_sec, rl.hr_bpm, sampleTime, idx) : 0),
            altitude_m: noData ? NaN : (rl.altitude_m ? interpolate(rl.time_sec, rl.altitude_m, sampleTime, idx) : 0),
            lat: noData ? NaN : (rl.lat ? interpolate(rl.time_sec, rl.lat, sampleTime, idx) : NaN),
            lng: noData ? NaN : (rl.lng ? interpolate(rl.time_sec, rl.lng, sampleTime, idx) : NaN),
            finished,
        };
        positions.push(pos);
    }

    // Sort by distance (descending = leader first), no-data riders last
    positions.sort((a, b) => {
        if (a.no_data && !b.no_data) return 1;
        if (!a.no_data && b.no_data) return -1;
        if (a.no_data && b.no_data) return 0;
        return b.distance_km - a.distance_km;
    });

    // Assign live position number (no-data riders get no position)
    let pos = 1;
    positions.forEach(p => { p.position = p.no_data ? '—' : pos++; });

    return positions;
}

// Binary search: find index i such that arr[i] <= t < arr[i+1]
function binarySearch(arr, t) {
    let lo = 0, hi = arr.length - 1;
    if (t < arr[lo] || t > arr[hi]) return -1;
    if (t >= arr[hi]) return hi;
    while (lo < hi - 1) {
        const mid = (lo + hi) >> 1;
        if (arr[mid] <= t) lo = mid;
        else hi = mid;
    }
    return lo;
}

// Linear interpolation between two data points
function interpolate(times, values, t, idx) {
    if (idx >= times.length - 1) return values[idx];
    const t0 = times[idx], t1 = times[idx + 1];
    const dt = t1 - t0;
    if (dt === 0) return values[idx];
    const frac = (t - t0) / dt;
    return values[idx] + frac * (values[idx + 1] - values[idx]);
}

// Step interpolation (for power — hold previous value)
function stepInterpolate(times, values, t, idx) {
    return values[idx];
}

// ---------------------------------------------------------------------------
// Zoom helpers
// ---------------------------------------------------------------------------
function updateViewRange() {
    if (!raceData) return;
    const maxDist = raceData.finish_line_km;
    // If a rider is selected and follow is on, center on them
    if (followRider && selectedRank !== null) {
        const positions = getRiderPositions(Math.round(currentTime));
        const sel = positions.find(p => p.rank === selectedRank);
        if (sel && !sel.no_data) { updateViewRangeAroundRider(sel.distance_km); return; }
    }
    // Otherwise keep current center
    const center = (viewXMin + viewXMax) / 2;
    viewXMin = Math.max(0, center - viewWidth / 2);
    viewXMax = Math.min(maxDist, viewXMin + viewWidth);
    if (viewXMax - viewXMin < viewWidth) viewXMin = Math.max(0, viewXMax - viewWidth);
}

function updateViewRangeAroundRider(riderDist) {
    const maxDist = raceData.finish_line_km;
    // Position rider at 25% from left
    viewXMin = riderDist - viewWidth * 0.25;
    viewXMax = viewXMin + viewWidth;
    if (viewXMin < 0) { viewXMin = 0; viewXMax = viewWidth; }
    if (viewXMax > maxDist) { viewXMax = maxDist; viewXMin = Math.max(0, maxDist - viewWidth); }
}

// ---------------------------------------------------------------------------
// Peloton detection (1-second gap rule using Union-Find)
// ---------------------------------------------------------------------------
function findPelotons(positions, t) {
    if (!positions || positions.length === 0) return [];

    // Exclude riders with no data from peloton calculations
    const withData = positions.filter(p => !p.no_data);
    if (withData.length === 0) return [];

    // Sort by distance descending (leader first)
    const sorted = [...withData].sort((a, b) => b.distance_km - a.distance_km);
    const n = sorted.length;

    // Union-Find
    const parent = Array.from({ length: n }, (_, i) => i);
    function find(x) {
        while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    }
    function union(a, b) {
        const pa = find(a), pb = find(b);
        if (pa !== pb) parent[pa] = pb;
    }

    // Connect adjacent riders within 1-second gap
    for (let i = 0; i < n - 1; i++) {
        const leader = sorted[i];
        const follower = sorted[i + 1];
        const gapKm = leader.distance_km - follower.distance_km;
        const oneSecTravel = (follower.speed_kmh || 30) / 3600;
        if (gapKm <= oneSecTravel) union(i, i + 1);
    }

    // Group by root
    const groups = {};
    for (let i = 0; i < n; i++) {
        const root = find(i);
        if (!groups[root]) groups[root] = [];
        groups[root].push(sorted[i]);
    }

    // Build peloton objects
    const pelotons = Object.values(groups).map(riders => {
        const frontDist = Math.max(...riders.map(r => r.distance_km));
        const backDist = Math.min(...riders.map(r => r.distance_km));
        const avgPower = riders.reduce((s, r) => s + r.power_watts, 0) / riders.length;
        const avgSpeed = riders.reduce((s, r) => s + r.speed_kmh, 0) / riders.length;
        const avgWeight = riders.reduce((s, r) => s + (r.weight_kg || 75), 0) / riders.length;
        return {
            rider_ranks: riders.map(r => r.rank),
            front_distance_km: frontDist,
            back_distance_km: backDist,
            avg_power_watts: avgPower,
            avg_speed_kmh: avgSpeed,
            avg_weight_kg: avgWeight,
            size: riders.length,
            length_m: (frontDist - backDist) * 1000,
        };
    });

    // Sort pelotons by front distance (leaders first)
    pelotons.sort((a, b) => b.front_distance_km - a.front_distance_km);
    return pelotons;
}

// ---------------------------------------------------------------------------
// Normalized Power helper
// ---------------------------------------------------------------------------
function getNormalizedPower(rank, t) {
    const rl = riderLookup[rank];
    if (!rl || !rl.power_watts) return NaN;
    const startIdx = binarySearch(rl.time_sec, rl.min_time);
    const endIdx = binarySearch(rl.time_sec, t);
    if (startIdx < 0 || endIdx < 0 || endIdx - startIdx < 30) return NaN;

    // Collect valid power samples in the range
    const samples = [];
    for (let i = startIdx; i <= endIdx; i++) {
        const p = rl.power_watts[i];
        samples.push(isNaN(p) ? 0 : p);
    }
    if (samples.length < 30) return NaN;

    // 30-sample rolling average → raise to 4th power → mean → 4th root
    let np4Sum = 0;
    let np4Count = 0;
    let windowSum = 0;
    for (let i = 0; i < samples.length; i++) {
        windowSum += samples[i];
        if (i >= 30) windowSum -= samples[i - 30];
        if (i >= 29) {
            const avg = windowSum / 30;
            const avg4 = avg * avg * avg * avg;
            np4Sum += avg4;
            np4Count++;
        }
    }

    if (np4Count === 0) return NaN;
    return Math.pow(np4Sum / np4Count, 0.25);
}

// ---------------------------------------------------------------------------
// 1-minute average power helper
// ---------------------------------------------------------------------------
function get1MinPower(rank, t) {
    const rl = riderLookup[rank];
    if (!rl || !rl.power_watts) return NaN;
    const startT = Math.max(rl.min_time, t - 60);
    const startIdx = binarySearch(rl.time_sec, startT);
    const endIdx = binarySearch(rl.time_sec, t);
    if (startIdx < 0 || endIdx < 0) return NaN;
    let sum = 0, count = 0;
    for (let i = startIdx; i <= Math.min(endIdx, rl.power_watts.length - 1); i++) {
        if (!isNaN(rl.power_watts[i])) {
            sum += rl.power_watts[i];
            count++;
        }
    }
    return count > 0 ? sum / count : NaN;
}

// ---------------------------------------------------------------------------
// Rider Table
// ---------------------------------------------------------------------------
function updateRiderTable(positions) {
    if (!positions) {
        positions = getRiderPositions(Math.round(currentTime));
    }

    // Sort by chosen field
    const sorted = [...positions];
    sorted.sort((a, b) => {
        // No-data riders always sort to the bottom
        if (a.no_data && !b.no_data) return 1;
        if (!a.no_data && b.no_data) return -1;
        if (a.no_data && b.no_data) return 0;
        let va, vb;
        switch (sortField) {
            case 'position': va = a.position; vb = b.position; break;
            case 'name': va = a.name; vb = b.name; break;
            case 'gap': va = a.distance_km; vb = b.distance_km; return sortAsc ? vb - va : va - vb;
            case 'power':
                va = showWkg && a.weight_kg ? a.power_watts / a.weight_kg : a.power_watts;
                vb = showWkg && b.weight_kg ? b.power_watts / b.weight_kg : b.power_watts;
                break;
            case 'power1m':
                va = get1MinPower(a.rank, Math.round(currentTime));
                vb = get1MinPower(b.rank, Math.round(currentTime));
                if (showWkg) { va = a.weight_kg ? va / a.weight_kg : 0; vb = b.weight_kg ? vb / b.weight_kg : 0; }
                break;
            case 'draft':
                va = showWkg && a.weight_kg ? a.draft_watts / a.weight_kg : a.draft_watts;
                vb = showWkg && b.weight_kg ? b.draft_watts / b.weight_kg : b.draft_watts;
                if (!Number.isFinite(va)) return Number.isFinite(vb) ? 1 : 0;
                if (!Number.isFinite(vb)) return -1;
                break;
            case 'np':
                va = getNormalizedPower(a.rank, Math.round(currentTime));
                vb = getNormalizedPower(b.rank, Math.round(currentTime));
                if (showWkg) { va = a.weight_kg ? va / a.weight_kg : 0; vb = b.weight_kg ? vb / b.weight_kg : 0; }
                break;
            case 'weight': va = a.weight_kg || 0; vb = b.weight_kg || 0; break;
            case 'hr': va = a.hr_bpm; vb = b.hr_bpm; break;
            case 'speed': va = a.speed_kmh; vb = b.speed_kmh; break;
            case 'distance': va = a.distance_km; vb = b.distance_km; break;
            default: va = a.position; vb = b.position;
        }
        if (typeof va === 'string') {
            return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
        }
        return sortAsc ? va - vb : vb - va;
    });

    const withData = positions.filter(p => !p.no_data);
    const leaderDist = withData.length > 0 ?
        Math.max(...withData.map(p => p.distance_km)) : 0;
    const leaderSpeed = withData.length > 0 ?
        withData.find(p => p.position === 1)?.speed_kmh || 30 : 30;

    const tbody = document.getElementById('rider-tbody');
    // Build HTML in batch for performance
    let html = '';
    for (const p of sorted) {
        const isSelected = p.rank === selectedRank;
        const isChecked = checkedRanks.has(p.rank);
        const classes = [];
        if (isSelected) classes.push('selected');
        if (isChecked) classes.push('checked');
        if (p.finished) classes.push('finished');

        // Gap calculation
        const gapKm = leaderDist - p.distance_km;
        const gapSec = leaderSpeed > 0 ? (gapKm / (leaderSpeed / 3600)) : 0;
        const gapStr = p.no_data ? '—' : (p.position === 1 ? '—' : `+${gapSec.toFixed(1)}s`);

        // 1-min avg power
        const power1m = get1MinPower(p.rank, Math.round(currentTime));

        // Normalized power
        const np = getNormalizedPower(p.rank, Math.round(currentTime));

        // Display values — show '—' when no data available
        const nd = p.no_data;
        const pwrStr = nd ? '—' : formatPower(p.power_watts, p.weight_kg);
        const draftStr = nd || !Number.isFinite(p.draft_watts) ? '—' : formatPower(p.draft_watts, p.weight_kg);
        const pwr1mStr = nd || isNaN(power1m) ? '—' : formatPower(power1m, p.weight_kg);
        const npStr = nd || isNaN(np) ? '—' : formatPower(np, p.weight_kg);
        const hrStr = nd || isNaN(p.hr_bpm) ? '—' : Math.round(p.hr_bpm);
        const spdStr = nd ? '—' : p.speed_kmh.toFixed(1);
        const distStr = nd ? '—' : p.distance_km.toFixed(2);

        html += `<tr class="${classes.join(' ')}${nd ? ' no-data' : ''}" data-rank="${p.rank}">
            <td class="col-check"><input type="checkbox" ${isChecked ? 'checked' : ''} data-rank="${p.rank}"></td>
            <td class="col-pos">${p.position}</td>
            <td class="col-name">${p.activity_id ? `<a href="https://www.zwift.com/activity/${p.activity_id}" target="_blank" rel="noopener" title="View on Zwift" onclick="event.stopPropagation()"><img src="/static/img/zwift.ico" alt="Zwift" class="zwift-activity-icon"></a> ` : ''}${p.category ? `<span class="cat-badge" style="background:${CATEGORY_COLORS[p.category] || '#666'}">${p.category}</span> ` : ''}${p.name}${p.finished ? ' 🏁' : ''}${p.segment_distance_anomaly ? ' <span class="seg-anomaly-badge" title="Segment distance differs from the field — likely affected by the Zwift lead-in distance bug (shorter finish line)">⚠ short course</span>' : ''}${p.alignment_warning ? ` <span class="alignment-warning-badge" title="${p.alignment_warning}">⚠ cut off</span>` : ''}${nd ? ' <span class="no-data-badge">No data</span>' : ''}</td>
            <td class="col-gap">${gapStr}</td>
            <td class="col-power">${pwrStr}</td>
            <td class="col-draft">${draftStr}</td>
            <td class="col-power1m">${pwr1mStr}</td>
            <td class="col-np">${npStr}</td>
            <td class="col-weight">${nd || !p.weight_kg ? '—' : p.weight_kg.toFixed(1)}</td>
            <td class="col-hr">${hrStr}</td>
            <td class="col-speed">${spdStr}</td>
            <td class="col-dist">${distStr}</td>
            <td class="col-export"><button class="btn-export-csv" data-rank="${p.rank}" title="Export Race Pacer CSV" onclick="event.stopPropagation(); exportRiderCSV(${p.rank})">↓</button></td>
        </tr>`;
    }
    tbody.innerHTML = html;

    // Re-bind click & checkbox events
    tbody.querySelectorAll('tr').forEach(tr => {
        tr.addEventListener('click', e => {
            if (e.target.type === 'checkbox') return;
            const rank = parseInt(tr.dataset.rank);
            selectedRank = selectedRank === rank ? null : rank;
            // Sync the follow dropdown
            const followSelect = document.getElementById('follow-rider-select');
            followSelect.value = selectedRank !== null ? String(selectedRank) : '';
            followRider = selectedRank !== null;
            if (followRider) updateViewRange();
            if (selectedRank !== null) selectAnalysisRider(selectedRank);
            updateFrame();
        });
    });
    tbody.querySelectorAll('input[type="checkbox"]').forEach(cb => {
        cb.addEventListener('change', e => {
            const rank = parseInt(cb.dataset.rank);
            if (cb.checked) checkedRanks.add(rank);
            else checkedRanks.delete(rank);
            updateFrame();
        });
    });
}

// ---------------------------------------------------------------------------
// Charts — Elevation Profile
// ---------------------------------------------------------------------------
function buildRouteSegmentTraces() {
    const profile = raceData.elevation_profile;
    return raceData.route_segments.map(segment => {
        const start = Math.max(segment.start_distance_km, profile.distance_km[0]);
        const end = Math.min(segment.end_distance_km, raceData.finish_line_km,
            profile.distance_km[profile.distance_km.length - 1]);
        if (end <= start) return null;
        const distances = [start, ...profile.distance_km.filter(distance => distance > start && distance < end), end];
        const color = SEGMENT_COLORS[segment.type] || SEGMENT_COLORS.segment;
        const label = routeSegmentLabel(segment).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        return {
            x: distances,
            y: distances.map(distance => interpElevation(profile, distance)),
            type: 'scatter',
            mode: 'lines',
            line: { color, width: 4 },
            name: label,
            hovertemplate: `${label}<br>${segment.start_distance_km.toFixed(3)} - ${segment.end_distance_km.toFixed(3)} km<extra></extra>`,
            hoverlabel: { bgcolor: '#1e2a3a', bordercolor: color, font: { color: '#fff', size: 12 } },
            showlegend: false,
        };
    }).filter(Boolean);
}

function routeSegmentLayout() {
    const shapes = [];
    const annotations = [];
    if (showRouteSegments) {
        const plotWidth = Math.max(1, document.getElementById('elevation-chart').clientWidth - 70);
        const laneEnds = [-Infinity, -Infinity];
        for (const segment of raceData.route_segments) {
            if (segment.end_distance_km < viewXMin || segment.start_distance_km > viewXMax) continue;
            const color = SEGMENT_COLORS[segment.type] || SEGMENT_COLORS.segment;
            shapes.push({
                type: 'rect', xref: 'x', yref: 'paper',
                x0: segment.start_distance_km, x1: segment.end_distance_km,
                y0: 0, y1: 1, fillcolor: color, opacity: 0.08,
                line: { width: 0 }, layer: 'below',
            });
            const label = routeSegmentLabel(segment);
            const width = Math.min(plotWidth, label.length * 6);
            const center = ((segment.start_distance_km + segment.end_distance_km) / 2 - viewXMin)
                / (viewXMax - viewXMin) * plotWidth;
            const left = Math.max(0, Math.min(plotWidth - width, center - width / 2));
            const lane = laneEnds.findIndex(end => left >= end + 12);
            if (lane < 0) continue;
            laneEnds[lane] = left + width;
            annotations.push({
                xref: 'paper', yref: 'paper', x: (left + width / 2) / plotWidth,
                y: 1.04 + lane * 0.09, xanchor: 'center', yanchor: 'bottom',
                text: label.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'),
                showarrow: false, font: { color, size: 10 },
            });
        }
    }
    return {
        shapes, annotations,
        margin: { ...PLOTLY_LAYOUT_BASE.margin, t: annotations.length ? 55 : 10 },
    };
}

function initCharts() {
    Plotly.newPlot('elevation-chart', [elevationTrace], {
        ...PLOTLY_LAYOUT_BASE,
        hovermode: 'closest',
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: 'Distance (km)', range: [viewXMin, viewXMax] },
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: 'Altitude (m)' },
        showlegend: false,
    }, { responsive: true, displayModeBar: false });

    // Chart mode toggle buttons
    document.getElementById('chart-mode-riders').addEventListener('click', () => setChartMode('riders'));
    document.getElementById('chart-mode-peloton').addEventListener('click', () => setChartMode('peloton'));
}

function setChartMode(mode) {
    chartMode = mode;
    document.getElementById('chart-mode-riders').classList.toggle('active', mode === 'riders');
    document.getElementById('chart-mode-peloton').classList.toggle('active', mode === 'peloton');
    document.getElementById('chart-heading').textContent = mode === 'riders' ? 'Individual Riders' : 'Peloton Groups';
    // Show/hide peloton details based on mode
    const detailsPanel = document.getElementById('peloton-details-panel');
    if (detailsPanel) detailsPanel.style.display = mode === 'peloton' ? 'block' : 'none';
    updateFrame();
}

function updateElevationChart(positions) {
    if (!positions || !raceData) return;

    // Rider dots on elevation — only show checked riders (+ followed rider)
    const showRanks = checkedRanks;

    const riderTraces = [];
    for (const p of positions) {
        if (p.no_data) continue;  // skip riders with no telemetry data
        if (!showRanks.has(p.rank) && p.rank !== selectedRank) continue;

        const isSelected = p.rank === selectedRank;
        const color = isSelected ? '#ff6b35' :
            (p.category && CATEGORY_COLORS[p.category]) ? CATEGORY_COLORS[p.category] :
                (checkedRanks.has(p.rank) ? '#66bb6a' : '#29b6f6');
        const size = isSelected ? 12 : 8;

        riderTraces.push({
            x: [p.distance_km],
            y: [p.altitude_m],
            type: 'scatter',
            mode: 'markers+text',
            marker: { color, size, line: { color: '#fff', width: 1 } },
            text: [isSelected || checkedRanks.has(p.rank) ? p.name.split(' ')[0] : ''],
            textposition: 'top center',
            textfont: { size: 9, color },
            hovertext: `${p.name}<br>P${p.position} — ${p.distance_km.toFixed(2)} km<br>${formatPower(p.power_watts, p.weight_kg)}`,
            hoverinfo: 'text',
            hoverlabel: { bgcolor: '#1e2a3a', bordercolor: color, font: { color: '#fff', size: 12 } },
            showlegend: false,
            name: p.name,
        });
    }

    Plotly.react('elevation-chart', [elevationTrace, ...(showRouteSegments ? routeSegmentTraces : []), ...riderTraces], {
        ...PLOTLY_LAYOUT_BASE,
        ...routeSegmentLayout(),
        hovermode: 'closest',
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: 'Distance (km)', range: [viewXMin, viewXMax] },
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: 'Altitude (m)' },
        showlegend: false,
    });
}

// ---------------------------------------------------------------------------
// Charts — Peloton Elevation
// ---------------------------------------------------------------------------
function updatePelotonChart(positions, pelotons) {
    if (!positions || !raceData) return;

    const elevData = raceData.elevation_profile;
    const pelotonTraces = [];

    for (let i = 0; i < pelotons.length; i++) {
        const p = pelotons[i];
        const color = PELOTON_COLORS[i % PELOTON_COLORS.length];

        // Interpolate altitude at front and back
        const frontAlt = interpElevation(elevData, p.front_distance_km);
        const backAlt = interpElevation(elevData, p.back_distance_km);

        // Highlight peloton that contains selected rider
        const containsSelected = selectedRank !== null && p.rider_ranks.includes(selectedRank);
        const lineW = containsSelected ? 10 : 6;
        const markerS = containsSelected ? 10 : 6;

        pelotonTraces.push({
            x: [p.back_distance_km, p.front_distance_km],
            y: [backAlt, frontAlt],
            type: 'scatter',
            mode: 'lines+markers',
            line: { width: lineW, color },
            marker: { size: markerS, color },
            hovertext: `Peloton (${p.size} riders)<br>${formatPower(p.avg_power_watts, p.avg_weight_kg || 75)}<br>${p.avg_speed_kmh.toFixed(1)} km/h`,
            hoverinfo: 'text',
            hoverlabel: { bgcolor: '#1e2a3a', bordercolor: color, font: { color: '#fff', size: 12 } },
            showlegend: false,
        });
    }

    // Add a single dot for the followed rider (if any)
    if (selectedRank !== null) {
        const sel = positions.find(p => p.rank === selectedRank && !p.no_data);
        if (sel) {
            const selAlt = interpElevation(raceData.elevation_profile, sel.distance_km);
            pelotonTraces.push({
                x: [sel.distance_km],
                y: [selAlt],
                type: 'scatter',
                mode: 'markers+text',
                marker: { color: '#ff6b35', size: 12, line: { color: '#fff', width: 2 } },
                text: [sel.name.split(' ')[0]],
                textposition: 'top center',
                textfont: { size: 9, color: '#ff6b35' },
                hovertext: `${sel.name}<br>P${sel.position} — ${sel.distance_km.toFixed(2)} km<br>${formatPower(sel.power_watts, sel.weight_kg)}`,
                hoverinfo: 'text',
                hoverlabel: { bgcolor: '#1e2a3a', bordercolor: '#ff6b35', font: { color: '#fff', size: 12 } },
                showlegend: false,
            });
        }
    }

    Plotly.react('elevation-chart', [elevationTrace, ...(showRouteSegments ? routeSegmentTraces : []), ...pelotonTraces], {
        ...PLOTLY_LAYOUT_BASE,
        ...routeSegmentLayout(),
        hovermode: 'closest',
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: 'Distance (km)', range: [viewXMin, viewXMax] },
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: 'Altitude (m)' },
        showlegend: false,
    });
}

function interpElevation(elevData, distKm) {
    const dists = elevData.distance_km;
    const alts = elevData.altitude_m;
    if (distKm <= dists[0]) return alts[0];
    if (distKm >= dists[dists.length - 1]) return alts[alts.length - 1];
    // Binary search
    let lo = 0, hi = dists.length - 1;
    while (lo < hi - 1) {
        const mid = (lo + hi) >> 1;
        if (dists[mid] <= distKm) lo = mid; else hi = mid;
    }
    const frac = (distKm - dists[lo]) / (dists[hi] - dists[lo]);
    return alts[lo] + frac * (alts[hi] - alts[lo]);
}

/**
 * Calculate gradient (%) at a given index in the elevation profile.
 * Uses a local window to smooth out noise.
 */
function calcGradient(dists, alts, idx) {
    const window = 5;  // look ±5 samples
    const lo = Math.max(0, idx - window);
    const hi = Math.min(dists.length - 1, idx + window);
    const dDist = (dists[hi] - dists[lo]) * 1000;  // km → m
    if (dDist === 0) return 0;
    const dAlt = alts[hi] - alts[lo];
    return (dAlt / dDist) * 100;
}

// ---------------------------------------------------------------------------
// Peloton Details Panel
// ---------------------------------------------------------------------------
function updatePelotonDetails(pelotons) {
    const container = document.getElementById('peloton-details-body');
    if (!pelotons || pelotons.length === 0) {
        container.innerHTML = '<p style="color:#888;">No peloton data</p>';
        return;
    }

    let html = `<div class="peloton-summary">${pelotons.length} group${pelotons.length > 1 ? 's' : ''}</div>`;
    html += '<div class="peloton-grid">';
    for (let i = 0; i < pelotons.length; i++) {
        const p = pelotons[i];
        const color = PELOTON_COLORS[i % PELOTON_COLORS.length];
        const containsSelected = selectedRank !== null && p.rider_ranks.includes(selectedRank);
        html += `<div class="peloton-card${containsSelected ? ' highlighted' : ''}" style="border-left: 4px solid ${color};">
            <strong>Group ${i + 1}</strong> <span class="peloton-size">(${p.size} rider${p.size > 1 ? 's' : ''})</span>
            <div class="peloton-stats">
                <span>⚡ ${formatPower(p.avg_power_watts, p.avg_weight_kg || 75)}</span>
                <span>🚴 ${p.avg_speed_kmh.toFixed(1)} km/h</span>
                <span>📏 ${p.length_m.toFixed(0)}m</span>
            </div>
        </div>`;
    }
    html += '</div>';
    container.innerHTML = html;
}

// ---------------------------------------------------------------------------
// YouTube Stream Links
// ---------------------------------------------------------------------------
async function fetchStreamLinks(raceId) {
    streamLinks = [];
    const panel = document.getElementById('stream-links-panel');
    panel.style.display = 'none';

    try {
        const resp = await fetch(`/api/race/streams/${raceId}`);
        const data = await resp.json();
        if (data.streams && data.streams.length > 0) {
            streamLinks = data.streams;
            panel.style.display = 'block';
            updateStreamLinks();
        }
    } catch (e) {
        // Stream links are optional — fail silently
    }
}

function updateStreamLinks() {
    const panel = document.getElementById('stream-links-body');
    if (!streamLinks.length || !raceData) {
        panel.innerHTML = '';
        return;
    }

    const elapsed = currentTime - raceData.min_time;
    let html = '<span class="stream-label">📺 Streams:</span>';

    for (const s of streamLinks) {
        const rider = raceData.riders.find(r =>
            r.player_id != null && String(r.player_id) === String(s.zwift_player_id));
        const activityOffset = rider?.ttt_time_offset ?? 0;
        const streamSec = s.offset_seconds + elapsed - activityOffset;
        const t = Math.max(0, Math.round(streamSec));
        const url = `${s.youtube_url}&t=${t}s`;
        // Format as h:mm:ss for streams (can be long)
        const hrs = Math.floor(t / 3600);
        const mins = Math.floor((t % 3600) / 60);
        const secs = t % 60;
        const timeStr = hrs > 0
            ? `${hrs}:${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`
            : `${mins}:${secs.toString().padStart(2, '0')}`;
        html += `<a href="${url}" target="_blank" rel="noopener" class="stream-link" title="${s.stream_title}">`;
        html += `<span class="yt-icon">▶</span> ${s.streamer_name} (${timeStr})`;
        html += `</a>`;
    }

    panel.innerHTML = html;
}

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------
function formatTime(seconds) {
    const s = Math.abs(Math.round(seconds));
    const m = Math.floor(s / 60);
    const sec = s % 60;
    return `${m}:${sec.toString().padStart(2, '0')}`;
}

function formatPower(watts, weightKg) {
    if (showWkg && weightKg > 0) {
        return (watts / weightKg).toFixed(1) + ' W/kg';
    }
    return Math.round(watts) + 'W';
}

// ---------------------------------------------------------------------------
// Race Efficiency table (whole-race averages; static per race load)
// ---------------------------------------------------------------------------

/**
 * Render the race-efficiency table from the server-computed per-rider stats.
 * Values (avg power, NP, effective draft, aero-drag reduction) assume every
 * rider uses event-assigned stats when available, otherwise the reference bike, and are estimated
 * from each rider's recorded power/speed trace via the physics model.
 */
function renderEfficiencyTable() {
    if (!raceData || !raceData.riders) return;
    const tbody = document.getElementById('efficiency-tbody');
    if (!tbody) return;

    const rows = raceData.riders.map(r => {
        const eff = r.efficiency || {};
        return {
            rank: r.rank,
            name: r.name,
            category: r.category || null,
            weight: r.weight_kg,
            height: r.height_cm,
            finish_time_sec: r.finish_time_sec,
            no_draft_plan_time_sec: eff.no_draft_plan_time_sec,
            solo_speed_ratio: r.finish_time_sec > 0 && eff.no_draft_plan_time_sec > 0
                ? eff.no_draft_plan_time_sec / r.finish_time_sec : null,
            avg_power: eff.avg_power,
            normalized_power: eff.normalized_power,
            avg_draft_watts: eff.avg_draft_watts,
            aero_reduction_pct: eff.aero_reduction_pct,
        };
    });

    const dir = effSortAsc ? 1 : -1;
    rows.sort((a, b) => {
        if (!effSortField) return a.rank - b.rank;
        if (effSortField === 'name') {
            return dir * String(a.name).localeCompare(String(b.name));
        }
        const va = a[effSortField], vb = b[effSortField];
        const na = (va == null || isNaN(va)), nb = (vb == null || isNaN(vb));
        if (na && nb) return a.rank - b.rank;
        if (na) return 1;   // missing values sort last
        if (nb) return -1;
        return dir * (va - vb);
    });

    const num = (v, digits, suffix) =>
        (v == null || isNaN(v)) ? '—' : v.toFixed(digits) + (suffix || '');

    const raceTime = (v) => {
        if (v == null || isNaN(v)) return '—';
        const s = Math.round(v);
        const h = Math.floor(s / 3600);
        const m = Math.floor((s % 3600) / 60);
        const sec = s % 60;
        return h > 0
            ? `${h}:${m.toString().padStart(2, '0')}:${sec.toString().padStart(2, '0')}`
            : `${m}:${sec.toString().padStart(2, '0')}`;
    };

    let html = '';
    for (const p of rows) {
        const catBadge = p.category
            ? `<span class="cat-badge" style="background:${CATEGORY_COLORS[p.category] || '#666'}">${p.category}</span> `
            : '';
        html += `<tr>
            <td class="col-name">${catBadge}${p.name}</td>
            <td class="col-weight">${p.weight ? p.weight.toFixed(1) + ' kg' : '—'}</td>
            <td class="col-height">${p.height ? Math.round(p.height) + ' cm' : '—'}</td>
            <td class="col-racetime">${raceTime(p.finish_time_sec)}</td>
            <td class="col-avgpwr">${num(p.avg_power, 0, ' W')}</td>
            <td class="col-np">${num(p.normalized_power, 0, ' W')}</td>
            <td class="col-draft">${num(p.avg_draft_watts, 0, ' W')}</td>
            <td class="col-eff">${num(p.aero_reduction_pct, 1, '%')}</td>
            <td class="col-racetime">${num(p.solo_speed_ratio, 2, '×')}</td>
        </tr>`;
    }
    tbody.innerHTML = html;
}

// ---------------------------------------------------------------------------
// Race Pacer CSV Export
// ---------------------------------------------------------------------------

/**
 * Export a single rider's cleaned telemetry as a Race Pacer CSV.
 *
 * Timestamps are shifted so that t=0 corresponds to the race start
 * (raceData.min_time), correcting for Zwift's truncation of the first
 * several seconds of telemetry.
 */
// ---------------------------------------------------------------------------
// Rider analysis — where contact was lost, what it took, and why
// ---------------------------------------------------------------------------
function loadSavedCp(rank) {
    const id = riderLookup[rank]?.zwift_id;
    if (typeof id !== 'string' || !/^[1-9][0-9]*$/.test(id)) return null;
    try {
        const saved = JSON.parse(localStorage.getItem(CP_MODEL_STORAGE_PREFIX + id) || 'null');
        if (saved && Number.isFinite(saved.cp) && saved.cp > 0 &&
            Number.isFinite(saved.wPrime) && saved.wPrime > 0) return saved;
    } catch (error) {
        console.warn('Could not load saved critical power:', error);
    }
    return null;
}

function fillSavedCp() {
    const saved = loadSavedCp(analysisRank);
    if (!saved) return;
    document.getElementById('analysis-cp').value = Math.round(saved.cp);
    document.getElementById('analysis-wprime').value = (saved.wPrime / 1000).toFixed(1);
}

function initAnalysisPanel(data, sortedRiders) {
    const select = document.getElementById('analysis-rider-select');
    if (!select) return;
    select.innerHTML = sortedRiders
        .map(r => `<option value="${r.rank}">${r.name}</option>`)
        .join('');
    document.getElementById('analysis-panel').style.display = 'block';
    document.getElementById('analysis-events').innerHTML = '';
    Plotly.purge('analysis-chart');
    analysisRank = null;
    const initial = selectedRank ?? (sortedRiders[0] && sortedRiders[0].rank);
    if (initial != null) selectAnalysisRider(initial, true);
}

// Switch the analysis to a rider.  CP/W' belong to a rider, so they're reset
// on change — pre-filled only when this rider has a matching saved model.
function selectAnalysisRider(rank, force = false) {
    if (!document.getElementById('analysis-rider-select')) return;
    if (!raceData || (!force && rank === analysisRank)) return;
    analysisRank = rank;
    document.getElementById('analysis-rider-select').value = String(rank);
    document.getElementById('analysis-cp').value = '';
    document.getElementById('analysis-wprime').value = '';
    const saved = loadSavedCp(rank);
    document.getElementById('analysis-use-saved-cp').style.display = saved ? '' : 'none';
    if (saved) fillSavedCp();
    runAnalysis();
}

async function runAnalysis() {
    if (!raceData || analysisRank == null) return;
    const requestId = ++analysisRequestId;
    const params = new URLSearchParams();
    const cp = parseFloat(document.getElementById('analysis-cp').value);
    const wPrimeKj = parseFloat(document.getElementById('analysis-wprime').value);
    if (cp > 0 && wPrimeKj > 0) {
        params.set('cp', cp);
        params.set('w_prime', wPrimeKj * 1000);
    }
    const note = document.getElementById('analysis-cp-note');
    note.textContent = 'Analyzing…';
    try {
        const resp = await fetch(`/api/race/analysis/${raceData.race_id}/${analysisRank}?${params}`);
        const result = await resp.json();
        if (requestId !== analysisRequestId) return;
        if (!resp.ok || result.error) throw new Error(result.error || resp.statusText);
        renderAnalysis(result);
    } catch (err) {
        if (requestId !== analysisRequestId) return;
        note.textContent = `Analysis failed: ${err.message}`;
        document.getElementById('analysis-events').innerHTML = '';
        Plotly.purge('analysis-chart');
    }
}

function jumpToTime(t, rank) {
    if (!raceData) return;
    if (isPlaying) togglePlay();
    currentTime = Math.max(raceData.min_time, Math.min(raceData.max_time, t));
    if (rank != null) {
        selectedRank = rank;
        followRider = true;
        document.getElementById('follow-rider-select').value = String(rank);
        updateViewRange();
    }
    updateFrame();
    document.getElementById('playback-panel').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// Icon + word, so status never relies on color alone.
const OPTION_MARKS = {
    ok: '<span class="opt-mark gc-ok" title="Fits in the reserve you had">✓</span>',
    borderline: '<span class="opt-mark gc-borderline" title="Right at the limit of your reserve">≈</span>',
    no: '<span class="opt-mark gc-no" title="More than the reserve you had">✗</span>',
};

// Extra efforts: was it worth it, costly but recovered, or did it cost you later?
const EFFORT_MARKS = {
    ok: '<span class="opt-mark gc-ok" title="It worked and you shared the work">✓</span>',
    borderline: '<span class="opt-mark gc-borderline" title="Cost you, but your reserve refilled before it mattered">≈</span>',
    no: '<span class="opt-mark gc-no" title="Cost you reserve at a later close call or drop">✗</span>',
};

const ANALYSIS_EVENT_LABELS = {
    drop: 'Dropped',
    near_miss: 'Near miss',
    finish: 'Finish sprint',
};

function renderAnalysis(a) {
    const kg = a.weight_kg || 75;
    const wkg = w => (w == null ? '—' : (w / kg).toFixed(2));
    const kj = j => (j == null ? '—' : (j / 1000).toFixed(1));
    const pct = p => (p == null ? '—' : `${Math.round(p)}%`);

    const cpm = a.cp_model;
    const cpSource = cpm.source === 'user'
        ? 'entered'
        : 'estimated from this race — your form on the day. Enter your own if you know them';
    document.getElementById('analysis-cp-note').textContent =
        `CP ${Math.round(cpm.cp)} W (${(cpm.cp / kg).toFixed(2)} W/kg) · reserve (W′) ${kj(cpm.w_prime)} kJ — ${cpSource}. ` +
        `A gap of more than ${a.gap_sec}s splits riders into separate groups.` +
        (a.data_repairs || []).map(r =>
            ` Note: the race data had a distance glitch at ${formatTime(r.start_sec - raceData.min_time)}–` +
            `${formatTime(r.end_sec - raceData.min_time)} (${r.riders} riders snapped to the wrong road); ` +
            `their positions there were rebuilt from speed.`).join('');

    const eventsEl = document.getElementById('analysis-events');
    if (!a.events.length) {
        eventsEl.innerHTML = `<p class="analysis-note">${a.name} never lost contact with their group.</p>`;
    } else {
        eventsEl.innerHTML = a.events.map((e, i) => {
            const s = e.selection;
            const isKey = i === a.key_event_index;
            return `<div class="analysis-event ${e.kind}${isKey ? ' key' : ''}">
                <div class="analysis-event-header">
                    <span class="analysis-event-title">${ANALYSIS_EVENT_LABELS[e.kind] || e.kind}${isKey ? ' (key moment)' : ''}</span>
                    <span class="analysis-event-meta">${formatTime(e.time_sec - raceData.min_time)} · ${e.distance_km.toFixed(2)} km · biggest gap ${e.max_gap_sec.toFixed(1)}s</span>
                    <button class="btn btn-secondary" data-jump="${e.time_sec - 30}">▶ Watch</button>
                </div>
                <p class="analysis-summary">${e.summary}</p>
                ${e.story.length ? `
                    <h4 class="analysis-subheading">What happened</h4>
                    <ol class="analysis-story">${e.story.map(it => `
                        <li><span class="analysis-story-time">${formatTime(it.time_sec - raceData.min_time)}</span>${it.text}</li>`).join('')}
                    </ol>` : ''}
                ${e.options.length ? `
                    <h4 class="analysis-subheading">What would have kept you on</h4>
                    <ul class="analysis-options">${e.options.map(o => `
                        <li>${OPTION_MARKS[o.status]}<span>${o.text}</span></li>`).join('')}
                    </ul>` : ''}
                ${e.advice && e.advice.length ? `
                    <h4 class="analysis-subheading">Next time</h4>
                    <ul class="analysis-advice">${e.advice.map(x => `<li>${x}</li>`).join('')}</ul>` : ''}
                <details class="analysis-details">
                    <summary>Details</summary>
                    <div class="analysis-stats">
                        <span>Needed (for you) <strong>${wkg(s.needed_w)}</strong> W/kg</span>
                        <span>Did <strong>${wkg(s.actual_w)}</strong> W/kg</span>
                        <span>Surge length <strong>${formatTime(s.duration_sec)}</strong></span>
                        ${e.recovery
                            ? `<span>Back on after <strong>${e.recovery.duration_sec}s</strong></span>
                               <span>Getting back cost <strong>${kj(e.recovery.w_prime_cost_j)}</strong> kJ</span>`
                            : `<span>Reserve when dropped <strong>${kj(e.w_prime.at_separation_j)}</strong> kJ</span>`}
                        <span>Riders who stayed on <strong>${e.survivor_count}</strong></span>
                        ${e.draft_loss ? `<span>Wind protection <strong>${pct(e.draft_loss.draft_pct)}</strong> vs group ${pct(e.draft_loss.mates_draft_pct)}</span>` : ''}
                        ${e.sat_up ? `<span>Sat up <strong>${e.sat_up.duration_sec}s</strong></span>` : ''}
                    </div>
                    <ul class="analysis-findings">${e.findings.map(f => `<li>${f}</li>`).join('')}</ul>
                    ${positionTable(e.position_earlier, kg)}
                    ${gapCloseTable(e.gap_close, kg)}
                </details>
            </div>`;
        }).join('');
    }

    // Moves that worked: getting away from your group, or bridging up.
    const good = a.good_moves || [];
    if (good.length) {
        eventsEl.insertAdjacentHTML('beforeend', `
            <div class="analysis-efforts">
                <h3 class="analysis-subheading">Good moves</h3>
                <ul class="analysis-effort-list">${good.map(g => `
                    <li>
                        <span class="opt-mark gc-ok" title="It worked">✓</span>
                        <span class="analysis-story-time">${formatTime(g.start_sec - raceData.min_time)}</span>
                        <span class="analysis-effort-body"><strong>${g.title}.</strong> ${g.text}</span>
                        <button class="btn btn-secondary" data-jump="${g.start_sec - 10}">▶ Watch</button>
                    </li>`).join('')}
                </ul>
            </div>`);
    }

    // Where the rider spent more than the riders around them: chases,
    // attacks, pulls, riding out of the draft — and whether it cost them later.
    const efforts = a.extra_efforts || [];
    if (efforts.length) {
        const sum = a.extra_summary;
        const tips = [...new Set(efforts.filter(e => e.status !== 'ok').map(e => e.advice))];
        eventsEl.insertAdjacentHTML('beforeend', `
            <div class="analysis-efforts">
                <h3 class="analysis-subheading">Where you spent extra</h3>
                <p class="analysis-note">${[
                        sum.count ? `${sum.count} effort${sum.count === 1 ? '' : 's'}` : '',
                        sum.sustained_count ? `${sum.sustained_count} long stretch${sum.sustained_count === 1 ? '' : 'es'}` : '',
                    ].filter(Boolean).join(' and ')} where you spent more than the riders around you:
                    ${sum.extra_kj.toFixed(1)} kJ extra in total${sum.reserve_cost_j >= 500 ? `, ${kj(sum.reserve_cost_j)} kJ of it from your reserve` : ''}.
                    The reserve model refills between efforts, but repeated efforts still add up as fatigue.</p>
                <ul class="analysis-effort-list">${efforts.map(e => `
                    <li>
                        ${EFFORT_MARKS[e.status]}
                        <span class="analysis-story-time">${formatTime(e.start_sec - raceData.min_time)}</span>
                        <span class="analysis-effort-body"><strong>${e.title}.</strong> ${e.text}</span>
                        <button class="btn btn-secondary" data-jump="${e.start_sec - 10}">▶ Watch</button>
                    </li>`).join('')}
                </ul>
                ${tips.length ? `
                    <h4 class="analysis-subheading">Next time</h4>
                    <ul class="analysis-advice">${tips.map(t => `<li>${t}</li>`).join('')}</ul>` : ''}
            </div>`);
    }

    eventsEl.querySelectorAll('[data-jump]').forEach(btn => {
        btn.addEventListener('click', () => jumpToTime(parseFloat(btn.dataset.jump), a.rank));
    });

    renderAnalysisChart(a);
}

// "Cost to close": simulated power to hold the wheel, or to get back on if
// the rider had reacted at successive moments as the gap grew.
const GAP_MODEL_MAX_ERROR_M = 10;  // Matches the analyzer: beyond this the model isn't trusted

// "Position earlier": spend a little before the selection to move up, then
// ride it like the survivors around that slot.
function positionTable(rows, kg) {
    rows = (rows || []).filter(r => r.model_error_m <= GAP_MODEL_MAX_ERROR_M);
    if (!rows.length) return '';
    const mark = ok => (ok
        ? '<span class="gc-ok" title="Reserve holds through the surge">✓</span>'
        : '<span class="gc-no" title="Reserve runs out during the surge">✗</span>');
    return `
        <h4 class="analysis-subheading">Position earlier</h4>
        <table class="analysis-table">
            <thead><tr>
                <th>Move up</th><th>Starting</th><th>Takes</th><th>Extra</th>
                <th>Surge from there</th><th>Reserve low point</th>
            </tr></thead>
            <tbody>${rows.map(r => `<tr>
                <td>${r.from_pos} → ${r.to_pos} of ${r.group_size}</td>
                <td>${formatTime(r.move_start_sec - raceData.min_time)}</td>
                <td>${Math.round(r.move_power_w)} W · ${(r.move_power_w / kg).toFixed(1)} W/kg · ${r.move_time_sec}s</td>
                <td>${r.extra_kj >= 0 ? '+' : ''}${r.extra_kj.toFixed(1)} kJ</td>
                <td>${(r.selection_w / kg).toFixed(2)} W/kg</td>
                <td>${mark(r.feasible)} ${(r.min_w_prime_j / 1000).toFixed(1)} kJ
                    <span class="analysis-note">(${Math.round(r.feasible_share * 100)}% of ${r.slot_riders} survivors)</span></td>
            </tr>`).join('')}</tbody>
        </table>`;
}

function gapCloseTable(gc, kg) {
    if (!gc || !gc.rows.length) return '';
    if (gc.model_error_m != null && gc.model_error_m > GAP_MODEL_MAX_ERROR_M) return '';
    const mark = ok => (ok
        ? '<span class="gc-ok" title="Within the reserve you had left">✓</span>'
        : '<span class="gc-no" title="More than the reserve you had left">✗</span>');
    const cell = c => (c
        ? `${mark(c.affordable)} ${Math.round(c.power_w)} W · ${(c.power_w / kg).toFixed(1)} W/kg · ${(c.w_prime_cost_j / 1000).toFixed(1)} kJ`
        : '<span class="analysis-note">not possible</span>');
    const h = gc.hold;
    const hold = h
        ? `<p class="gc-hold">${mark(h.affordable)} Hold the wheel from ${formatTime(h.start_sec - raceData.min_time)}:
            <strong>${Math.round(h.power_w)} W</strong> (${(h.power_w / kg).toFixed(1)} W/kg) for ${h.duration_sec}s
            vs your ${Math.round(h.actual_w)} W — ${(h.w_prime_cost_j / 1000).toFixed(1)} kJ of
            ${(h.w_prime_left_j / 1000).toFixed(1)} kJ reserve</p>`
        : '';
    const fit = gc.model_error_m != null
        ? `<span class="analysis-note"> · model replays your actual ride within ${Math.round(gc.model_error_m)} m</span>`
        : '';
    return `
        <h4 class="analysis-subheading">Cost to close${fit}</h4>
        ${gc.follow_until_sec
            ? `<p class="analysis-note">Costs include staying with the group until it eased at
               ${formatTime(gc.follow_until_sec - raceData.min_time)} — getting back on only helps if you can stay on.</p>`
            : ''}
        ${hold}
        <table class="analysis-table">
            <thead><tr>
                <th>React at</th><th>Gap</th><th>Reserve left</th>
                <th>Back on within 15 s</th><th>Back on within 30 s</th>
            </tr></thead>
            <tbody>${gc.rows.map(r => `<tr>
                <td>${formatTime(r.react_sec - raceData.min_time)}</td>
                <td>${Math.round(r.gap_m)} m</td>
                <td>${(r.w_prime_left_j / 1000).toFixed(1)} kJ</td>
                <td>${cell(r.close_15)}</td>
                <td>${cell(r.close_30)}</td>
            </tr>`).join('')}</tbody>
        </table>`;
}

// Stacked panels on a shared time axis: 30s power vs. what the riders around
// you spent (converted to this rider), draft saving, and W' balance.
function renderAnalysisChart(a) {
    const tl = a.timeline;
    const kg = a.weight_kg || 75;
    const x = tl.time_sec.map(t => (t - raceData.min_time) / 60);
    const toWkg = arr => arr.map(v => (v == null ? null : v / kg));
    const minutes = t => (t - raceData.min_time) / 60;

    const traces = [
        {
            x, y: toWkg(tl.power_30s), name: a.name, type: 'scatter', mode: 'lines',
            line: { color: '#ff6b35', width: 2 },
            hovertemplate: '%{y:.2f} W/kg<extra>' + a.name + '</extra>',
        },
        {
            x, y: toWkg(tl.nearby_eq_30s), name: 'Riders around you (converted to you)',
            type: 'scatter', mode: 'lines', line: { color: '#9e9e9e', width: 2, dash: 'dot' },
            hovertemplate: '%{y:.2f} W/kg<extra>Riders around you</extra>',
        },
        {
            x, y: tl.draft_pct, name: a.name, type: 'scatter', mode: 'lines',
            line: { color: '#ff6b35', width: 2 }, yaxis: 'y3', showlegend: false,
            hovertemplate: '%{y:.0f}%<extra>' + a.name + ' draft</extra>',
        },
        {
            x, y: tl.groupmate_draft_pct, name: 'Group-mates', type: 'scatter', mode: 'lines',
            line: { color: '#9e9e9e', width: 2, dash: 'dot' }, yaxis: 'y3', showlegend: false,
            hovertemplate: '%{y:.0f}%<extra>Group-mates draft</extra>',
        },
        {
            x, y: tl.w_prime_bal_j.map(v => (v == null ? null : v / 1000)), name: 'Reserve (W′)',
            type: 'scatter', mode: 'lines', line: { color: '#29b6f6', width: 2 },
            xaxis: 'x', yaxis: 'y2', showlegend: false,
            hovertemplate: '%{y:.1f} kJ<extra>Reserve (W′)</extra>',
        },
    ];

    // Shade each selection window; a line marks the moment contact was lost.
    const shapes = [];
    for (const e of a.events) {
        const color = e.kind === 'drop' ? '239,83,80' : e.kind === 'near_miss' ? '255,167,38' : '41,182,246';
        for (const yref of ['y', 'y3', 'y2']) {
            shapes.push({
                type: 'rect', xref: 'x', yref: `${yref} domain`,
                x0: minutes(e.selection.start_sec), x1: minutes(e.selection.end_sec), y0: 0, y1: 1,
                fillcolor: `rgba(${color},0.10)`, line: { width: 0 }, layer: 'below',
            });
            shapes.push({
                type: 'line', xref: 'x', yref: `${yref} domain`,
                x0: minutes(e.time_sec), x1: minutes(e.time_sec), y0: 0, y1: 1,
                line: { color: `rgba(${color},0.8)`, width: 1.5 },
            });
        }
    }

    // Mark good moves on the power panel.
    for (const gm of a.good_moves || []) {
        shapes.push({
            type: 'rect', xref: 'x', yref: 'y domain',
            x0: minutes(gm.start_sec), x1: minutes(gm.end_sec), y0: 0, y1: 1,
            fillcolor: 'rgba(102,187,106,0.18)', line: { width: 0 }, layer: 'below',
        });
    }

    // Mark extra efforts on the reserve panel.
    const effortColor = { ok: '102,187,106', borderline: '255,167,38', no: '239,83,80' };
    for (const ef of a.extra_efforts || []) {
        shapes.push({
            type: 'rect', xref: 'x', yref: 'y2 domain',
            x0: minutes(ef.start_sec), x1: minutes(ef.end_sec), y0: 0, y1: 1,
            fillcolor: `rgba(${effortColor[ef.status]},0.25)`, line: { width: 0 }, layer: 'below',
        });
    }

    // Mark draft-loss episodes on the draft panel.
    for (const xl of a.draft_losses || []) {
        shapes.push({
            type: 'rect', xref: 'x', yref: 'y3 domain',
            x0: minutes(xl.start_sec), x1: minutes(xl.end_sec), y0: 0, y1: 1,
            fillcolor: 'rgba(255,107,53,0.18)', line: { width: 0 }, layer: 'below',
        });
    }

    const layout = {
        ...PLOTLY_LAYOUT_BASE,
        height: 440,
        margin: { l: 55, r: 20, t: 10, b: 40 },
        hovermode: 'x unified',
        showlegend: true,
        legend: { orientation: 'h', x: 0, y: 1.06, font: { color: '#aaa' } },
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: 'Race time (min)', anchor: 'y2' },
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: 'W/kg (30s)', domain: [0.56, 1] },
        yaxis3: { ...PLOTLY_LAYOUT_BASE.yaxis, title: 'Draft %', domain: [0.28, 0.5], range: [-20, 60] },
        yaxis2: { ...PLOTLY_LAYOUT_BASE.yaxis, title: 'Reserve (kJ)', domain: [0, 0.22] },
        shapes,
    };

    const chartEl = document.getElementById('analysis-chart');
    Plotly.react(chartEl, traces, layout, { displayModeBar: false, responsive: true });
    chartEl.removeAllListeners && chartEl.removeAllListeners('plotly_click');
    chartEl.on('plotly_click', ev => {
        if (ev.points && ev.points.length) {
            jumpToTime(raceData.min_time + ev.points[0].x * 60, a.rank);
        }
    });
}

function exportRiderCSV(rank) {
    const rider = riderLookup[rank];
    if (!rider) return;

    const times = rider.time_sec;
    const distances = rider.distance_km;
    const lats = rider.lat;
    const lngs = rider.lng;

    // Shift timestamps so t=0 is race start
    const t0 = raceData.min_time;

    // Metadata
    const courseId = raceData.course_id ?? '';
    const routeSlug = raceData.route_slug ?? '';
    const name = `${rider.name} – ${raceData.route_name || raceData.race_id}`;
    const date = raceData.race_start_time
        ? raceData.race_start_time.substring(0, 10)
        : new Date().toISOString().substring(0, 10);

    const lines = [
        'course_id,route_id,name,date,weight_kg',
        `${courseId},${routeSlug},${name.replace(/,/g, ' ')},${date},${rider.weight_kg ?? ''}`,
        'time_sec,distance_m,lat,lng,power_watts,speed_kmh',
    ];

    for (let i = 0; i < times.length; i++) {
        const t = (times[i] - t0).toFixed(3);
        const d = distances[i] != null && !isNaN(distances[i])
            ? (distances[i] * 1000).toFixed(3)
            : '';
        const lat = lats && lats[i] != null && !isNaN(lats[i])
            ? lats[i].toFixed(6)
            : '';
        const lng = lngs && lngs[i] != null && !isNaN(lngs[i])
            ? lngs[i].toFixed(6)
            : '';
        const pwr = rider.power_watts && rider.power_watts[i] != null && !isNaN(rider.power_watts[i])
            ? Math.round(rider.power_watts[i])
            : '';
        const spd = rider.speed_kmh && rider.speed_kmh[i] != null && !isNaN(rider.speed_kmh[i])
            ? rider.speed_kmh[i].toFixed(2)
            : '';
        lines.push(`${t},${d},${lat},${lng},${pwr},${spd}`);
    }

    const blob = new Blob([lines.join('\n')], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const safeName = rider.name.replace(/[^a-z0-9_\-]/gi, '_');
    a.href = url;
    a.download = `race_pacer_${safeName}_${date}.csv`;
    a.click();
    URL.revokeObjectURL(url);
}

function showStatus(msg, type) {
    const el = document.getElementById('race-status');
    el.style.display = 'block';
    el.className = 'status-msg ' + type;
    el.textContent = msg;
}

function showLoading(text) {
    document.getElementById('loading-text').textContent = text || 'Loading...';
    document.getElementById('loading-overlay').style.display = 'flex';
}

function hideLoading() {
    document.getElementById('loading-overlay').style.display = 'none';
}

function showProgress(current, total, name) {
    let bar = document.getElementById('fetch-progress-bar');
    if (!bar) {
        // Create progress bar container dynamically
        const overlay = document.getElementById('loading-overlay');
        const wrap = document.createElement('div');
        wrap.id = 'fetch-progress-wrap';
        wrap.style.cssText = 'width:320px; margin-top:12px; text-align:center;';
        wrap.innerHTML = `
            <div style="background:#333; border-radius:6px; overflow:hidden; height:22px; width:100%;">
                <div id="fetch-progress-bar" style="height:100%; width:0%; background:#4caf50; transition:width 0.3s; border-radius:6px;"></div>
            </div>
            <div id="fetch-progress-text" style="margin-top:6px; font-size:13px; color:#aaa;"></div>
        `;
        overlay.appendChild(wrap);
        bar = document.getElementById('fetch-progress-bar');
    }
    document.getElementById('fetch-progress-wrap').style.display = '';
    if (total > 0) {
        const pct = Math.round((current / total) * 100);
        bar.style.width = pct + '%';
        document.getElementById('fetch-progress-text').textContent = `${current} / ${total} riders`;
    }
}

function hideProgress() {
    const wrap = document.getElementById('fetch-progress-wrap');
    if (wrap) wrap.style.display = 'none';
}

// ---------------------------------------------------------------------------
// Map panel — interactive canvas with world map, route, and rider dots
// ---------------------------------------------------------------------------
let mapState = null;  // null when no map available

function initMap(config, routeLatlng) {
    const canvas = document.getElementById('map-canvas');
    const container = document.getElementById('map-container');
    if (!canvas || !container) return;

    // Set canvas resolution to match container
    const rect = container.getBoundingClientRect();
    canvas.width = rect.width * window.devicePixelRatio;
    canvas.height = rect.height * window.devicePixelRatio;
    canvas.style.width = rect.width + 'px';
    canvas.style.height = rect.height + 'px';

    // Load the map image
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.src = config.image;

    // Build route points from the geometry selected by the cleaner.
    let routePoints = null;
    if (routeLatlng && routeLatlng.length > 1) {
        routePoints = routeLatlng.map(pt => ({ lat: pt[0], lng: pt[1] }));
    }

    mapState = {
        config,
        canvas,
        ctx: canvas.getContext('2d'),
        img,
        imgLoaded: false,
        // View in GPS coordinates — start with full world bounds
        viewLat: (config.lat_min + config.lat_max) / 2,
        viewLng: (config.lng_min + config.lng_max) / 2,
        viewScale: 1.0,  // 1.0 = full world fits in canvas
        // Drag state
        dragging: false,
        dragStartX: 0,
        dragStartY: 0,
        dragStartLat: 0,
        dragStartLng: 0,
        // Route polyline, normally from calibrated Zwift WAD geometry.
        routePoints,
        // Background color
        bgColor: config.bg_color || '#0a1a2e',
        segmentBoundaries: replaySegmentBoundaries(raceData?.route_segments || [], raceData?.finish_line_km),
    };

    img.onload = () => {
        mapState.imgLoaded = true;
        // Fit the map to show the full world
        fitMapToRoute();
        drawMap([]);
    };

    // Bind mouse events for zoom/pan
    canvas.addEventListener('wheel', onMapWheel, { passive: false });
    canvas.addEventListener('mousedown', onMapMouseDown);
    canvas.addEventListener('mousemove', onMapMouseMove);
    canvas.addEventListener('mouseup', onMapMouseUp);
    canvas.addEventListener('mouseleave', onMapMouseLeave);
    hideMapBoundaryTooltip();

    const boundariesControl = document.getElementById('show-map-boundaries');
    if (boundariesControl) {
        boundariesControl.disabled = !mapState.segmentBoundaries.length;
        boundariesControl.onchange = () => {
            hideMapBoundaryTooltip();
            drawMap(lastMapPositions);
        };
    }

    // Map zoom buttons
    const zoomInBtn = document.getElementById('map-zoom-in');
    const zoomOutBtn = document.getElementById('map-zoom-out');
    if (zoomInBtn) {
        zoomInBtn.addEventListener('click', () => {
            if (!mapState) return;
            mapState.viewScale = Math.min(50, mapState.viewScale * 1.4);
            drawMap(lastMapPositions);
        });
    }
    if (zoomOutBtn) {
        zoomOutBtn.addEventListener('click', () => {
            if (!mapState) return;
            mapState.viewScale = Math.max(1.0, mapState.viewScale / 1.4);
            drawMap(lastMapPositions);
        });
    }

    // Handle resize
    window.addEventListener('resize', () => {
        if (!mapState) return;
        const r = container.getBoundingClientRect();
        canvas.width = r.width * window.devicePixelRatio;
        canvas.height = r.height * window.devicePixelRatio;
        canvas.style.width = r.width + 'px';
        canvas.style.height = r.height + 'px';
        drawMap(lastMapPositions);
    });
}



function fitMapToRoute() {
    if (!mapState) return;
    const cfg = mapState.config;

    // If we have route points, fit to those; otherwise fit to world bounds
    let latMin, latMax, lngMin, lngMax;
    if (mapState.routePoints && mapState.routePoints.length > 2) {
        latMin = Infinity; latMax = -Infinity;
        lngMin = Infinity; lngMax = -Infinity;
        for (const p of mapState.routePoints) {
            if (p.lat < latMin) latMin = p.lat;
            if (p.lat > latMax) latMax = p.lat;
            if (p.lng < lngMin) lngMin = p.lng;
            if (p.lng > lngMax) lngMax = p.lng;
        }
        // Add 15% padding
        const latPad = (latMax - latMin) * 0.15 || 0.001;
        const lngPad = (lngMax - lngMin) * 0.15 || 0.001;
        latMin -= latPad;
        latMax += latPad;
        lngMin -= lngPad;
        lngMax += lngPad;
    } else {
        latMin = cfg.lat_min;
        latMax = cfg.lat_max;
        lngMin = cfg.lng_min;
        lngMax = cfg.lng_max;
    }

    // Center the view on a rider if possible, otherwise on route center
    let centered = false;
    if (raceData && riderLookup) {
        const t = Math.round(currentTime || raceData.min_time);
        const positions = getRiderPositions(t);
        // Prefer selected rider, then fall back to any rider with valid coords
        const target = (selectedRank !== null && positions.find(p => p.rank === selectedRank && !p.no_data && !isNaN(p.lat) && !isNaN(p.lng)))
            || positions.find(p => !p.no_data && !isNaN(p.lat) && !isNaN(p.lng));
        if (target) {
            mapState.viewLat = target.lat;
            mapState.viewLng = target.lng;
            centered = true;
        }
    }
    if (!centered) {
        mapState.viewLat = (latMin + latMax) / 2;
        mapState.viewLng = (lngMin + lngMax) / 2;
    }

    // Calculate scale to fit the route bounds in the canvas
    const canvas = mapState.canvas;
    const imgNatW = mapState.imgLoaded ? mapState.img.naturalWidth : 1000;
    const imgNatH = mapState.imgLoaded ? mapState.img.naturalHeight : 1000;
    const fitScale = Math.min(canvas.width / imgNatW, canvas.height / imgNatH);

    // Route extent in image pixels
    const routeImgW = (lngMax - lngMin) / (cfg.lng_max - cfg.lng_min) * imgNatW;
    const routeImgH = (latMax - latMin) / (cfg.lat_max - cfg.lat_min) * imgNatH;

    // Set initial zoom so the visible canvas width spans ~2 km
    const TARGET_KM = 4;
    const cosLat = Math.cos(mapState.viewLat * Math.PI / 180);
    const degPerKm = 1 / (111.32 * cosLat);       // longitude degrees per km
    const targetDegLng = TARGET_KM * degPerKm;     // degrees of longitude for 2 km
    const targetImgPx = targetDegLng / (cfg.lng_max - cfg.lng_min) * imgNatW;
    const desiredScale = canvas.width / (targetImgPx * fitScale);
    mapState.viewScale = Math.max(1.0, desiredScale);
}

/**
 * Convert GPS coords to canvas pixel coords.
 * Uses the map image's natural dimensions for correct aspect ratio.
 */
function gpsToCanvas(lat, lng) {
    const ms = mapState;
    const cfg = ms.config;
    const canvas = ms.canvas;

    // GPS → image pixel (linear mapping)
    const imgNatW = ms.imgLoaded ? ms.img.naturalWidth : 1000;
    const imgNatH = ms.imgLoaded ? ms.img.naturalHeight : 1000;
    const imgX = (lng - cfg.lng_min) / (cfg.lng_max - cfg.lng_min) * imgNatW;
    const imgY = (cfg.lat_max - lat) / (cfg.lat_max - cfg.lat_min) * imgNatH;

    // View center in image pixels
    const cImgX = (ms.viewLng - cfg.lng_min) / (cfg.lng_max - cfg.lng_min) * imgNatW;
    const cImgY = (cfg.lat_max - ms.viewLat) / (cfg.lat_max - cfg.lat_min) * imgNatH;

    // Fit scale: at viewScale=1, the full image fits in the canvas
    const fitScale = Math.min(canvas.width / imgNatW, canvas.height / imgNatH);
    const s = fitScale * ms.viewScale;

    const x = canvas.width / 2 + (imgX - cImgX) * s;
    const y = canvas.height / 2 + (imgY - cImgY) * s;

    return { x, y };
}

/**
 * Convert canvas pixel coords back to GPS coords.
 */
function canvasToGps(px, py) {
    const ms = mapState;
    const cfg = ms.config;
    const canvas = ms.canvas;

    const imgNatW = ms.imgLoaded ? ms.img.naturalWidth : 1000;
    const imgNatH = ms.imgLoaded ? ms.img.naturalHeight : 1000;

    const cImgX = (ms.viewLng - cfg.lng_min) / (cfg.lng_max - cfg.lng_min) * imgNatW;
    const cImgY = (cfg.lat_max - ms.viewLat) / (cfg.lat_max - cfg.lat_min) * imgNatH;

    const fitScale = Math.min(canvas.width / imgNatW, canvas.height / imgNatH);
    const s = fitScale * ms.viewScale;

    const imgX = cImgX + (px - canvas.width / 2) / s;
    const imgY = cImgY + (py - canvas.height / 2) / s;

    const lng = cfg.lng_min + (imgX / imgNatW) * (cfg.lng_max - cfg.lng_min);
    const lat = cfg.lat_max - (imgY / imgNatH) * (cfg.lat_max - cfg.lat_min);

    return { lat, lng };
}

function replaySegmentBoundaries(segments, finishDistanceKm) {
    const boundaries = new Map();
    for (const segment of segments) {
        const path = segment.latlng;
        if (!path || path.length < 2) continue;
        for (const [kind, index, distance] of [
            ['Start', 0, segment.start_distance_km],
            ['Finish', path.length - 1, segment.end_distance_km],
        ]) {
            if (!Number.isFinite(distance) || distance < 0 ||
                (Number.isFinite(finishDistanceKm) && distance > finishDistanceKm)) continue;
            const [lat, lng] = path[index];
            if (!Number.isFinite(lat) || !Number.isFinite(lng)) continue;
            const key = `${kind}:${lat}:${lng}`;
            if (!boundaries.has(key)) boundaries.set(key, {kind, lat, lng, labels: []});
            const pass = segment.pass > 1 ? ` (pass ${segment.pass})` : '';
            const lap = segment.lap > 1 ? ` (lap ${segment.lap})` : '';
            boundaries.get(key).labels.push(`${segment.name}${pass}${lap} - ${kind}`);
        }
    }
    return [...boundaries.values()];
}

function updateReplayMapScale() {
    const element = document.getElementById('map-scale');
    if (!element || !mapState) return;
    const dpr = window.devicePixelRatio || 1;
    const left = canvasToGps(16 * dpr, mapState.canvas.height - 16 * dpr);
    const right = canvasToGps(17 * dpr, mapState.canvas.height - 16 * dpr);
    const metersPerCssPixel = Math.abs(right.lng - left.lng) * 111320 * Math.cos(left.lat * Math.PI / 180);
    const measurement = mapScaleMeasurement(metersPerCssPixel);
    element.hidden = !measurement;
    if (!measurement) return;
    element.setAttribute('aria-label', `Map distance scale: ${measurement.label}`);
    document.getElementById('map-scale-label').textContent = measurement.label;
    document.getElementById('map-scale-bar').style.width = `${measurement.width}px`;
}

function mapBoundariesVisible() {
    return document.getElementById('show-map-boundaries')?.checked ?? true;
}

function hideMapBoundaryTooltip() {
    const tooltip = document.getElementById('map-boundary-tooltip');
    if (tooltip) tooltip.hidden = true;
}

function drawReplaySegmentBoundaries(ctx, dpr) {
    if (!mapBoundariesVisible()) return;
    for (const boundary of mapState.segmentBoundaries || []) {
        const point = gpsToCanvas(boundary.lat, boundary.lng);
        if (point.x < 0 || point.y < 0 || point.x > mapState.canvas.width || point.y > mapState.canvas.height) continue;
        ctx.beginPath();
        if (boundary.kind === 'Start') {
            ctx.arc(point.x, point.y, 5 * dpr, 0, Math.PI * 2);
        } else {
            ctx.rect(point.x - 5 * dpr, point.y - 5 * dpr, 10 * dpr, 10 * dpr);
        }
        ctx.fillStyle = boundary.kind === 'Start' ? '#6adf71' : '#ff6b6b';
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1.5 * dpr;
        ctx.stroke();
    }
}

function drawMap(positions) {
    const ms = mapState;
    if (!ms) return;
    const { ctx, canvas, config: cfg } = ms;
    const dpr = window.devicePixelRatio;
    updateReplayMapScale();

    // Clear
    ctx.fillStyle = ms.bgColor;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Draw world map image
    if (ms.imgLoaded) {
        const topLeft = gpsToCanvas(cfg.lat_max, cfg.lng_min);
        const bottomRight = gpsToCanvas(cfg.lat_min, cfg.lng_max);
        const imgW = bottomRight.x - topLeft.x;
        const imgH = bottomRight.y - topLeft.y;
        ctx.drawImage(ms.img, topLeft.x, topLeft.y, imgW, imgH);
    }

    // Draw route polyline using Catmull-Rom spline for smooth curves
    if (ms.routePoints && ms.routePoints.length > 1) {
        // Convert GPS points to canvas pixel coordinates
        const pts = ms.routePoints.map(p => gpsToCanvas(p.lat, p.lng));

        ctx.beginPath();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
        ctx.lineWidth = 2 * dpr;
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        ctx.moveTo(pts[0].x, pts[0].y);

        if (pts.length === 2) {
            ctx.lineTo(pts[1].x, pts[1].y);
        } else {
            // Catmull-Rom to cubic bezier conversion (alpha = 0.5 centripetal)
            const tension = 0.5;   // 0 = sharp, 1 = very loose
            for (let i = 0; i < pts.length - 1; i++) {
                const p0 = pts[Math.max(i - 1, 0)];
                const p1 = pts[i];
                const p2 = pts[i + 1];
                const p3 = pts[Math.min(i + 2, pts.length - 1)];

                // Control points derived from Catmull-Rom tangents
                const cp1x = p1.x + (p2.x - p0.x) * tension / 3;
                const cp1y = p1.y + (p2.y - p0.y) * tension / 3;
                const cp2x = p2.x - (p3.x - p1.x) * tension / 3;
                const cp2y = p2.y - (p3.y - p1.y) * tension / 3;

                ctx.bezierCurveTo(cp1x, cp1y, cp2x, cp2y, p2.x, p2.y);
            }
        }
        ctx.stroke();
    }

    if (showRouteSegments && raceData) {
        const drawn = new Set();
        const labels = [];
        for (const segment of raceData.route_segments) {
            const path = segment.latlng;
            if (!path || path.length < 2) continue;
            const key = `${segment.name}:${path[0]}:${path[path.length - 1]}`;
            if (drawn.has(key)) continue;
            drawn.add(key);
            const color = SEGMENT_COLORS[segment.type] || SEGMENT_COLORS.segment;
            const points = path.map(point => gpsToCanvas(point[0], point[1]));
            ctx.beginPath();
            ctx.strokeStyle = color;
            ctx.lineWidth = 4 * dpr;
            ctx.moveTo(points[0].x, points[0].y);
            for (const point of points.slice(1)) ctx.lineTo(point.x, point.y);
            ctx.stroke();
            const end = points[points.length - 1];
            ctx.font = `${11 * dpr}px sans-serif`;
            const width = ctx.measureText(segment.name).width + 8 * dpr;
            const height = 18 * dpr;
            if (width > canvas.width - 8 * dpr || end.x < 0 || end.x > canvas.width || end.y < 0 || end.y > canvas.height) continue;
            const left = Math.max(4 * dpr, Math.min(canvas.width - width - 4 * dpr, end.x - width / 2));
            const top = Math.max(4 * dpr, Math.min(canvas.height - height - 4 * dpr, end.y - 24 * dpr));
            if (labels.some(label => left < label.left + label.width && left + width > label.left
                && top < label.top + height && top + height > label.top)) continue;
            labels.push({ left, top, width });
            ctx.fillStyle = 'rgba(0,0,0,0.8)';
            ctx.fillRect(left, top, width, height);
            ctx.fillStyle = color;
            ctx.textAlign = 'left';
            ctx.textBaseline = 'middle';
            ctx.fillText(segment.name, left + 4 * dpr, top + height / 2);
        }
    }

    drawReplaySegmentBoundaries(ctx, dpr);

    // Draw rider dots
    if (!positions || positions.length === 0) return;

    const dotRadius = 5 * dpr;
    const selectedDotRadius = 7 * dpr;

    for (const p of positions) {
        if (p.no_data || isNaN(p.lat) || isNaN(p.lng)) continue;
        if (!checkedRanks.has(p.rank)) continue;

        const { x, y } = gpsToCanvas(p.lat, p.lng);

        // Skip dots outside visible area (with margin)
        if (x < -20 || x > canvas.width + 20 || y < -20 || y > canvas.height + 20) continue;

        const isSelected = p.rank === selectedRank;
        const r = isSelected ? selectedDotRadius : dotRadius;

        // Color: selected = orange, others = cyan
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        if (isSelected) {
            ctx.fillStyle = (p.category && CATEGORY_COLORS[p.category]) ? CATEGORY_COLORS[p.category] : '#f7931e';
            ctx.fill();
            ctx.strokeStyle = '#fff';
            ctx.lineWidth = 2 * dpr;
            ctx.stroke();
        } else {
            ctx.fillStyle = (p.category && CATEGORY_COLORS[p.category]) ? CATEGORY_COLORS[p.category] : (p.finished ? '#81c784' : '#29b6f6');
            ctx.fill();
        }
    }

    // Draw selected rider name label
    if (selectedRank !== null) {
        const sel = positions.find(p => p.rank === selectedRank);
        if (sel && !sel.no_data && !isNaN(sel.lat) && !isNaN(sel.lng)) {
            const { x, y } = gpsToCanvas(sel.lat, sel.lng);
            const label = sel.name;
            ctx.font = `bold ${12 * dpr}px sans-serif`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'bottom';

            // Text background
            const metrics = ctx.measureText(label);
            const pad = 4 * dpr;
            const labelY = y - selectedDotRadius - 4 * dpr;
            ctx.fillStyle = 'rgba(0,0,0,0.7)';
            ctx.fillRect(x - metrics.width / 2 - pad, labelY - 12 * dpr - pad,
                metrics.width + pad * 2, 12 * dpr + pad * 2);
            ctx.fillStyle = '#fff';
            ctx.fillText(label, x, labelY);
        }
    }
}

function updateMap(positions) {
    if (!mapState) return;
    lastMapPositions = positions;

    // Follow selected rider on the map
    if (followRider && selectedRank !== null) {
        const sel = positions.find(p => p.rank === selectedRank);
        if (sel && !sel.no_data && !isNaN(sel.lat) && !isNaN(sel.lng)) {
            mapState.viewLat = sel.lat;
            mapState.viewLng = sel.lng;
        }
    }

    drawMap(positions);
}

// --- Map mouse events ---
function onMapWheel(e) {
    if (!mapState) return;
    e.preventDefault();

    const rect = mapState.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio;
    const mx = (e.clientX - rect.left) * dpr;
    const my = (e.clientY - rect.top) * dpr;

    // GPS position under cursor before zoom
    const gpsBefore = canvasToGps(mx, my);

    const zoomFactor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
    mapState.viewScale = Math.max(1.0, Math.min(50, mapState.viewScale * zoomFactor));

    // GPS position under cursor after zoom (with new scale)
    const gpsAfter = canvasToGps(mx, my);

    // Adjust center so the point under cursor stays fixed
    mapState.viewLat += gpsBefore.lat - gpsAfter.lat;
    mapState.viewLng += gpsBefore.lng - gpsAfter.lng;

    drawMap(lastMapPositions);
}

function onMapMouseDown(e) {
    if (!mapState) return;
    hideMapBoundaryTooltip();
    mapState.dragging = true;
    mapState.dragStartX = e.clientX;
    mapState.dragStartY = e.clientY;
    mapState.dragStartLat = mapState.viewLat;
    mapState.dragStartLng = mapState.viewLng;
}

function onMapMouseMove(e) {
    if (!mapState) return;
    if (!mapState.dragging) {
        const tooltip = document.getElementById('map-boundary-tooltip');
        if (!tooltip) return;
        const rect = mapState.canvas.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        const x = (e.clientX - rect.left) * dpr;
        const y = (e.clientY - rect.top) * dpr;
        const hits = mapBoundariesVisible() ? (mapState.segmentBoundaries || []).filter(boundary => {
            const point = gpsToCanvas(boundary.lat, boundary.lng);
            return Math.hypot(point.x - x, point.y - y) <= 9 * dpr;
        }) : [];
        tooltip.hidden = !hits.length;
        tooltip.textContent = hits.flatMap(boundary => boundary.labels).join('\n');
        return;
    }
    const dpr = window.devicePixelRatio;
    const dx = (e.clientX - mapState.dragStartX) * dpr;
    const dy = (e.clientY - mapState.dragStartY) * dpr;

    // Convert pixel delta to GPS delta using image-based scaling
    const cfg = mapState.config;
    const canvas = mapState.canvas;
    const imgNatW = mapState.imgLoaded ? mapState.img.naturalWidth : 1000;
    const imgNatH = mapState.imgLoaded ? mapState.img.naturalHeight : 1000;
    const fitScale = Math.min(canvas.width / imgNatW, canvas.height / imgNatH);
    const s = fitScale * mapState.viewScale;

    // dx in canvas pixels → dlng in GPS degrees
    const dImgX = dx / s;
    const dImgY = dy / s;
    const dlng = (dImgX / imgNatW) * (cfg.lng_max - cfg.lng_min);
    const dlat = (dImgY / imgNatH) * (cfg.lat_max - cfg.lat_min);

    mapState.viewLat = mapState.dragStartLat + dlat;
    mapState.viewLng = mapState.dragStartLng - dlng;

    drawMap(lastMapPositions);
}

function onMapMouseUp() {
    if (!mapState) return;
    mapState.dragging = false;
}

function onMapMouseLeave() {
    onMapMouseUp();
    hideMapBoundaryTooltip();
}

// Keep track of last positions for redraw during zoom/pan
let lastMapPositions = [];
