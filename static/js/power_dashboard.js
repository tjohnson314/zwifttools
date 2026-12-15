/**
 * Power Dashboard — progressive loader.
 *
 * The dashboard first fetches the list of recent activities (fast), renders them
 * in a table, then loads each activity's peak-power curve one at a time. The
 * chart updates as each activity completes, so nothing depends on a single
 * long-running request.
 *
 * Instead of a time-range filter, the user inserts dividers between activities
 * in the list. The activities are partitioned by those dividers and a separate
 * power curve is plotted for each partition.
 */

'use strict';

const POWER_CURVE_X_TICKS = [1, 2, 5, 10, 30, 60, 120, 300, 600, 1200, 3600, 7200];
const MORTON_BANDS = [
    { min: 120, max: 300, label: '2-5 min' },
    { min: 300, max: 900, label: '5-15 min' },
    { min: 900, max: 3600, label: '15-60 min' },
];
const MORTON_FIT_QUANTILE = 0.99;
const POWER_CURVE_CACHE_PREFIX = 'powerDashboardCurveV2:';
let dashboardRiderId = '';

// Distinct colours for the partition curves (cycled if there are more groups).
const PARTITION_COLORS = [
    '#f0f4ff', '#6adf71', '#ffd166', '#4fc3f7', '#ff7f95',
    '#c792ea', '#ffa94d', '#63e6be', '#f783ac', '#a0d911',
];

// ── State ─────────────────────────────────────────────────────────────────────
let durationsSec = [];
let durationsLabel = [];
let activities = [];        // ordered newest-first; each gets peak_watts + status
let dividers = new Set();   // boundary-before-index positions (1..activities.length-1)
let hiddenPartitions = new Set(); // keyed by partitionKey() so visibility survives divider edits

let powerCurveChart = null;
let weeklyBarChart = null;
let weeklyDurationSec = 1200;
let powerUnit = 'W';
let showMortonModel = false;

let selectedIndex = 0;
let pinnedIndex = null;

let chartRenderQueued = false;

// ── Formatting helpers ────────────────────────────────────────────────────────
function formatIntervalClock(seconds) {
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    const s = seconds % 60;
    return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function formatTickInterval(seconds) {
    if (seconds < 60) {
        return `${seconds}s`;
    }
    if (seconds < 3600) {
        return `${Math.floor(seconds / 60)}m`;
    }
    return `${Math.floor(seconds / 3600)}h`;
}

function formatDuration(sec) {
    if (!sec) {
        return '—';
    }
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = Math.floor(sec % 60);
    if (h > 0) {
        return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
    }
    return `${m}:${String(s).padStart(2, '0')}`;
}

function formatDateTime(value) {
    if (!value) {
        return '—';
    }
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) {
        return '—';
    }
    return date.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }) +
        ' ' + date.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
}

function formatDateShort(value) {
    if (!value) {
        return '—';
    }
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) {
        return '—';
    }
    return date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

function powerValue(value, activity) {
    if (value === null || value === undefined) {
        return null;
    }
    if (powerUnit === 'W') {
        return value;
    }
    const weight = activityWeightKg(activity);
    return weight !== null ? value / weight : null;
}

function activityWeightKg(activity) {
    const weight = Number(activity.weight_kg);
    return Number.isFinite(weight) && weight > 0 ? weight : null;
}

function formatPower(value) {
    if (value === null || value === undefined) {
        return '—';
    }
    return powerUnit === 'W'
        ? `${Math.round(value)} W`
        : `${value.toFixed(2)} W/kg`;
}

function formatPowerAxisTick(value) {
    const maximumFractionDigits = powerUnit === 'W/kg' ? 2 : 0;
    const formatted = new Intl.NumberFormat(undefined, { maximumFractionDigits })
        .format(Number(value));
    return `${formatted} ${powerUnit}`;
}

function activityPowerText(activity, value) {
    if (activity.status === 'pending' || activity.status === 'loading') {
        return '…';
    }
    return formatPower(powerValue(value, activity));
}

function activityHref(activityId) {
    return activityId ? `https://www.zwift.com/activity/${activityId}` : '#';
}

function displayName(name) {
    return (name || '\u2014')
        .replace(/^Zwift - /i, '')
        .replace(/ in (Watopia|France|London|Richmond|New York|Innsbruck|Bologna|Yorkshire|Crit City|Makuri Islands|Paris|Scotland|Gravel Mountain)$/i, '');
}

// Table cell text for a per-activity metric: placeholder until loaded, then value or dash.
function metricCellText(activity, value, unit) {
    if (activity.status === 'pending' || activity.status === 'loading') {
        return '…';
    }
    if (value === null || value === undefined) {
        return '—';
    }
    return `${Math.round(value)}${unit}`;
}

function setStatusText(elementId, text, isError = false) {
    const element = document.getElementById(elementId);
    if (!element) {
        return;
    }
    element.textContent = text;
    element.classList.toggle('error', Boolean(isError));
}

// ── Partitioning ──────────────────────────────────────────────────────────────
function partitionBounds() {
    const bounds = [...dividers].filter((p) => p >= 1 && p < activities.length).sort((a, b) => a - b);
    const parts = [];
    let start = 0;
    for (const b of bounds) {
        parts.push([start, b]);
        start = b;
    }
    parts.push([start, activities.length]);
    return parts;
}

function partitionKey(startIdx) {
    const activity = activities[startIdx];
    return activity ? String(activity.activity_id) : `idx:${startIdx}`;
}

function isPartitionHidden(startIdx) {
    return hiddenPartitions.has(partitionKey(startIdx));
}

function togglePartitionVisibility(startIdx) {
    const key = partitionKey(startIdx);
    if (hiddenPartitions.has(key)) {
        hiddenPartitions.delete(key);
    } else {
        hiddenPartitions.add(key);
    }
    refreshChart();
    renderPartitionLegend();
    updateInspectPanel(pinnedIndex !== null ? pinnedIndex : selectedIndex);
}

function partitionColor(index) {
    return PARTITION_COLORS[index % PARTITION_COLORS.length];
}

// Best (max) power for each interval across loaded activities in [startIdx, endIdx).
function partitionCurve(startIdx, endIdx) {
    return durationsSec.map((_, i) => {
        let best = null;
        for (let a = startIdx; a < endIdx; a++) {
            const pw = activities[a].peak_watts;
            if (!pw) {
                continue;
            }
            const v = powerValue(pw[i], activities[a]);
            if (v === null || v === undefined) {
                continue;
            }
            if (best === null || v > best) {
                best = v;
            }
        }
        return best;
    });
}

// Best power + owning activity at a single interval index for a partition.
function partitionBestAt(startIdx, endIdx, i) {
    let bestPower = null;
    let bestActivity = null;
    for (let a = startIdx; a < endIdx; a++) {
        const pw = activities[a].peak_watts;
        if (!pw) {
            continue;
        }
        const v = powerValue(pw[i], activities[a]);
        if (v === null || v === undefined) {
            continue;
        }
        if (bestPower === null || v > bestPower) {
            bestPower = v;
            bestActivity = activities[a];
        }
    }
    return { power: bestPower, activity: bestActivity };
}

function partitionLabel(startIdx, endIdx) {
    const first = activities[startIdx];
    const last = activities[endIdx - 1];
    if (!first || !last) {
        return 'Group';
    }
    if (startIdx === endIdx - 1) {
        return formatDateShort(first.start_date);
    }
    // Activities are newest-first, so the last row is the older date.
    return `${formatDateShort(last.start_date)} – ${formatDateShort(first.start_date)}`;
}

// ── Chart rendering ───────────────────────────────────────────────────────────
function buildChartDatasets() {
    const datasets = partitionBounds().map(([startIdx, endIdx], idx) => {
        const color = partitionColor(idx);
        const curve = partitionCurve(startIdx, endIdx);
        return {
            label: partitionLabel(startIdx, endIdx),
            hidden: isPartitionHidden(startIdx),
            data: durationsSec.map((sec, i) => ({ x: sec, y: curve[i] })),
            borderColor: color,
            backgroundColor: 'transparent',
            borderWidth: 3,
            pointRadius: 0,
            pointHoverRadius: 4,
            spanGaps: true,
            tension: 0.08,
        };
    });

    const analysis = showMortonModel ? visibleMortonAnalysis() : null;
    renderMortonStatus(analysis);
    const mortonDataset = buildMortonDataset(analysis);
    if (mortonDataset) {
        datasets.push(mortonDataset);
        const supports = new Map(analysis.fit.supports.map(point => [point.duration, point.power]));
        datasets.push({
            label: 'Morton supporting efforts',
            data: durationsSec.map(duration => ({ x: duration, y: supports.get(duration) ?? null })),
            showLine: false,
            pointRadius: 4,
            pointHoverRadius: 6,
            borderColor: mortonDataset.borderColor,
            backgroundColor: mortonDataset.borderColor,
        });
    }
    return datasets;
}

function mortonBandIndex(duration) {
    return MORTON_BANDS.findIndex(({ min, max }, index) =>
        duration >= min && (duration < max || (index === MORTON_BANDS.length - 1 && duration === max)));
}

function mortonInputError(points, peakPower) {
    if (!Number.isFinite(peakPower) || peakPower <= 0) {
        return 'A positive visible 1-second peak is required.';
    }
    if (points.length < 2) {
        return 'At least two distinct visible durations between 2 and 60 minutes are required.';
    }
    if (points.some(({ duration, power }) => !Number.isFinite(duration) || mortonBandIndex(duration) < 0 ||
        !Number.isFinite(power) || power <= 0 || power >= peakPower)) {
        return 'Fitting powers must be positive and below the visible 1-second peak. Raw data is unchanged.';
    }
    if (new Set(points.map(point => point.duration)).size !== points.length) {
        return 'Fitting durations must be distinct.';
    }
    return '';
}

function fitMortonModel(points, peakPower) {
    if (mortonInputError(points, peakPower)) {
        return null;
    }

    const groups = MORTON_BANDS.map((band, bandIndex) => points
        .filter(point => mortonBandIndex(point.duration) === bandIndex)
        .sort((first, second) => first.duration - second.duration));
    const weighted = groups.flatMap((group, bandIndex) => {
        const { min, max } = MORTON_BANDS[bandIndex];
        return group.map((point, index) => {
            const left = index === 0 ? Math.log(min)
                : (Math.log(group[index - 1].duration) + Math.log(point.duration)) / 2;
            const right = index === group.length - 1 ? Math.log(max)
                : (Math.log(group[index + 1].duration) + Math.log(point.duration)) / 2;
            return { ...point, weight: (right - left) / Math.log(max / min) };
        });
    });

    function fitAtTimeConstant(timeConstant) {
        // For fixed tau the relative pinball loss is minimized by a weighted CP quantile.
        const candidates = weighted.map(({ duration, power, weight }) => {
            const fraction = duration / (duration + timeConstant);
            return {
                cp: power + (power - peakPower) * timeConstant / duration,
                weight: weight * fraction / power,
            };
        }).sort((first, second) => first.cp - second.cp);
        const target = MORTON_FIT_QUANTILE * candidates.reduce((sum, point) => sum + point.weight, 0);
        let cumulative = 0;
        const cp = candidates.find(point => {
            cumulative += point.weight;
            return cumulative >= target;
        }).cp;
        const error = weighted.reduce((sum, { duration, power, weight }) => {
            const prediction = cp + (peakPower - cp) * timeConstant / (duration + timeConstant);
            const residual = (power - prediction) / power;
            return sum + weight * Math.abs(residual) *
                (residual >= 0 ? MORTON_FIT_QUANTILE : 1 - MORTON_FIT_QUANTILE);
        }, 0);
        return { cp, timeConstant, error };
    }

    // Beyond this data-derived bound every candidate CP is nonpositive.
    const upperTimeConstant = Math.max(...points.map(({ duration, power }) =>
        duration * power / (peakPower - power)));
    if (!Number.isFinite(upperTimeConstant)) {
        return null;
    }
    const upperLog = Math.log1p(upperTimeConstant);
    const samples = Array.from({ length: 81 }, (_, index) => {
        const position = upperLog * index / 80;
        return { position, ...fitAtTimeConstant(Math.expm1(position)) };
    });
    let fit = samples.reduce((best, candidate) => candidate.error < best.error ? candidate : best);
    const ratio = (Math.sqrt(5) - 1) / 2;
    // Quantile switches can create multiple minima; refine each sampled basin.
    for (let index = 1; index < samples.length - 1; index++) {
        if (samples[index].error > samples[index - 1].error || samples[index].error > samples[index + 1].error) {
            continue;
        }
        let lower = samples[index - 1].position;
        let upper = samples[index + 1].position;
        let left = fitAtTimeConstant(Math.expm1(upper - ratio * (upper - lower)));
        let right = fitAtTimeConstant(Math.expm1(lower + ratio * (upper - lower)));
        for (let iteration = 0; iteration < 60; iteration++) {
            if (left.error < right.error) {
                upper = Math.log1p(right.timeConstant);
                right = left;
                left = fitAtTimeConstant(Math.expm1(upper - ratio * (upper - lower)));
            } else {
                lower = Math.log1p(left.timeConstant);
                left = right;
                right = fitAtTimeConstant(Math.expm1(lower + ratio * (upper - lower)));
            }
        }
        for (const candidate of [left, right]) {
            if (candidate.error < fit.error) {
                fit = candidate;
            }
        }
    }
    const wPrime = (peakPower - fit.cp) * fit.timeConstant;
    if (!Number.isFinite(fit.cp) || fit.cp <= 0 || !Number.isFinite(wPrime) || wPrime <= 0) {
        return null;
    }
    const predict = duration => fit.cp + wPrime / (duration + fit.timeConstant);
    const supports = groups.flatMap((group, bandIndex) => {
        if (!group.length) {
            return [];
        }
        const strengths = group.map(point => (point.power - predict(point.duration)) / point.power);
        const bestStrength = Math.max(...strengths);
        const center = Math.sqrt(MORTON_BANDS[bandIndex].min * MORTON_BANDS[bandIndex].max);
        const bestIndex = group.reduce((best, point, index) =>
            strengths[index] >= bestStrength - 1e-8 &&
                (strengths[best] < bestStrength - 1e-8 ||
                    Math.abs(Math.log(point.duration / center)) < Math.abs(Math.log(group[best].duration / center)))
                ? index : best, 0);
        let start = bestIndex;
        let end = bestIndex;
        while (start > 0 && strengths[start - 1] >= bestStrength - 0.005) start--;
        while (end < group.length - 1 && strengths[end + 1] >= bestStrength - 0.005) end++;
        return [{
            ...group[bestIndex],
            band: bandIndex,
            startDuration: group[start].duration,
            endDuration: group[end].duration,
        }];
    });
    const warnings = [];
    groups.forEach((group, index) => {
        if (!group.length) {
            warnings.push(index === 2 ? 'No 15-60 min data: CP is uncertain.'
                : `No ${MORTON_BANDS[index].label} data: short-duration capacity is uncertain.`);
        }
    });
    return { cp: fit.cp, wPrime, timeConstant: fit.timeConstant, peakPower, supports, warnings };
}

function visibleMortonAnalysis(rawWatts = false) {
    const visible = partitionBounds().flatMap(([start, end]) =>
        isPartitionHidden(start) ? [] : activities.slice(start, end));
    const curveFor = source => {
        const bestAt = intervalIndex => source.reduce((best, activity) => {
            const raw = activity.peak_watts?.[intervalIndex];
            const power = rawWatts ? raw : powerValue(raw, activity);
            return Number.isFinite(power) && (best.power === null || power > best.power)
                ? { power, activityId: activity.activity_id } : best;
        }, { power: null, activityId: null });
        const peak = bestAt(durationsSec.indexOf(1));
        return {
            peakPower: peak.power,
            peakActivityId: peak.activityId,
            points: durationsSec.flatMap((duration, index) => {
                if (mortonBandIndex(duration) < 0) return [];
                const point = bestAt(index);
                return point.power === null ? [] : [{ duration, ...point }];
            }),
        };
    };
    const { points, peakPower, peakActivityId } = curveFor(visible);
    const error = mortonInputError(points, peakPower);
    if (error) {
        return { fit: null, error };
    }
    const fit = fitMortonModel(points, peakPower);
    if (!fit) {
        return { fit: null, error: 'The visible curve does not support a finite positive Morton CP and work capacity. Raw data is unchanged.' };
    }
    if (visible.some(activity => activity.status === 'pending' || activity.status === 'loading')) {
        fit.warnings.push('Provisional while activities load; sensitivity is not yet available.');
        return { fit, error: '' };
    }
    const sensitivity = { cp: 0, wPrime: 0, unavailable: false };
    for (const activityId of new Set([peakActivityId, ...fit.supports.map(point => point.activityId)])) {
        const alternative = curveFor(visible.filter(activity => activity.activity_id !== activityId));
        const refit = fitMortonModel(alternative.points, alternative.peakPower);
        if (!refit || refit.supports.length < fit.supports.length) {
            sensitivity.unavailable = true;
        } else {
            sensitivity.cp = Math.max(sensitivity.cp, Math.abs(refit.cp / fit.cp - 1));
            sensitivity.wPrime = Math.max(sensitivity.wPrime, Math.abs(refit.wPrime / fit.wPrime - 1));
        }
    }
    fit.sensitivity = sensitivity;
    if (sensitivity.unavailable) {
        fit.warnings.push('Removing a supporting activity leaves insufficient or incompatible data; stability is unknown.');
    }
    if (sensitivity.cp > 0.1 || sensitivity.wPrime > 0.2) {
        fit.warnings.push('Sensitive to removing a supporting activity; treat this estimate as provisional.');
    }
    return { fit, error: '' };
}

function visibleMortonFit(rawWatts = false) {
    return visibleMortonAnalysis(rawWatts).fit;
}

function renderMortonStatus(analysis) {
    const status = document.getElementById('mortonModelStatus');
    if (!status) {
        return;
    }
    status.hidden = !analysis;
    status.classList.toggle('error', Boolean(analysis?.error));
    if (!analysis) {
        status.textContent = '';
        return;
    }
    if (analysis.error) {
        status.textContent = `Morton model unavailable: ${analysis.error}`;
        return;
    }
    status.textContent = describeMortonFit(analysis.fit);
}

function describeMortonFit(fit) {
    const supports = fit.supports.map(point => {
        const region = point.startDuration === point.endDuration ? ''
            : ` (${formatDuration(point.startDuration)}-${formatDuration(point.endDuration)})`;
        return `${formatDuration(point.duration)}${region}`;
    }).join(', ');
    const sensitivity = fit.sensitivity;
    const stability = sensitivity && !sensitivity.unavailable
        ? ` Removing each supporting activity changes CP by up to ${(sensitivity.cp * 100).toFixed(1)}% and W' by up to ${(sensitivity.wPrime * 100).toFixed(1)}%.`
        : '';
    const percentile = Math.round(MORTON_FIT_QUANTILE * 100);
    return `Supporting durations: ${supports}. A ${percentile}th-percentile fit, balanced across duration bands; untested durations may lie below the model.${stability} ${fit.warnings.join(' ')} Recorded coverage does not prove a maximal effort.`;
}

function buildMortonDataset(analysis = null) {
    if (!showMortonModel || activities.length === 0) {
        return null;
    }
    const fit = (analysis || visibleMortonAnalysis()).fit;
    if (!fit) {
        return null;
    }

    return {
        label: 'Morton model (adaptive upper envelope)',
        mortonFit: fit,
        data: durationsSec.map((duration) => ({
            x: duration,
            y: duration >= 1 && duration <= 3600 ? fit.cp + fit.wPrime / (duration + fit.timeConstant) : null,
        })),
        borderColor: '#ff7f95',
        backgroundColor: 'transparent',
        borderWidth: 2,
        borderDash: [8, 5],
        pointRadius: 0,
        pointHoverRadius: 0,
        spanGaps: true,
        tension: 0,
    };
}

function renderPowerCurveChart() {
    const canvas = document.getElementById('powerCurveChart');
    if (!canvas) {
        return;
    }
    const ctx = canvas.getContext('2d');

    powerCurveChart = new Chart(ctx, {
        type: 'line',
        data: { datasets: buildChartDatasets() },
        options: {
            maintainAspectRatio: false,
            animation: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                tooltip: { enabled: false },
                legend: { display: false },
            },
            scales: {
                x: {
                    type: 'logarithmic',
                    min: 1,
                    max: 7200,
                    afterBuildTicks(scale) {
                        scale.ticks = POWER_CURVE_X_TICKS.map((value) => ({ value }));
                    },
                    grid: { color: 'rgba(255,255,255,0.08)' },
                    ticks: {
                        color: '#9fb0cc',
                        autoSkip: false,
                        maxRotation: 0,
                        minRotation: 0,
                        callback(value) {
                            return formatTickInterval(Number(value));
                        },
                    },
                },
                y: {
                    grid: { color: 'rgba(255,255,255,0.08)' },
                    ticks: {
                        color: '#9fb0cc',
                        callback(value) {
                            return formatPowerAxisTick(value);
                        },
                    },
                },
            },
            onHover(event, elements) {
                if (pinnedIndex !== null || !elements || elements.length === 0) {
                    return;
                }
                updateInspectPanel(elements[0].index);
            },
            onClick(event, elements) {
                if (pinnedIndex !== null) {
                    pinnedIndex = null;
                    updatePinStateLabel();
                    return;
                }
                if (!elements || elements.length === 0) {
                    return;
                }
                pinnedIndex = elements[0].index;
                updateInspectPanel(pinnedIndex);
                updatePinStateLabel();
            },
        },
    });
}

function refreshChart() {
    if (!powerCurveChart) {
        renderPowerCurveChart();
        return;
    }
    powerCurveChart.data.datasets = buildChartDatasets();
    powerCurveChart.update('none');
}

// Coalesce rapid updates during progressive loading into a single frame.
function queueChartRefresh() {
    if (chartRenderQueued) {
        return;
    }
    chartRenderQueued = true;
    requestAnimationFrame(() => {
        chartRenderQueued = false;
        refreshChart();
        renderPartitionLegend();
        updateInspectPanel(pinnedIndex !== null ? pinnedIndex : selectedIndex);
        updateWeeklyBars(weeklyDurationSec);
    });
}

// ── Partition legend + inspect panel ──────────────────────────────────────────
function renderPartitionLegend() {
    const container = document.getElementById('partitionLegend');
    if (!container) {
        return;
    }
    container.innerHTML = '';
    partitionBounds().forEach(([startIdx, endIdx], idx) => {
        const item = document.createElement('span');
        item.className = 'legend-item legend-item-toggle';
        const hidden = isPartitionHidden(startIdx);
        item.classList.toggle('legend-item-hidden', hidden);
        item.setAttribute('role', 'button');
        item.setAttribute('tabindex', '0');
        item.setAttribute('aria-pressed', String(!hidden));
        item.title = hidden ? 'Click to show' : 'Click to hide';
        item.addEventListener('click', () => togglePartitionVisibility(startIdx));
        item.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                togglePartitionVisibility(startIdx);
            }
        });
        const line = document.createElement('span');
        line.className = 'legend-line';
        line.style.borderTopColor = partitionColor(idx);
        const text = document.createElement('span');
        const count = endIdx - startIdx;
        text.textContent = `${partitionLabel(startIdx, endIdx)} (${count})`;
        item.appendChild(line);
        item.appendChild(text);
        container.appendChild(item);
    });
}

function updatePinStateLabel() {
    const pinState = document.getElementById('pinState');
    if (!pinState) {
        return;
    }
    pinState.textContent = pinnedIndex === null ? 'Hover to inspect' : 'Pinned (click chart to unpin)';
    const button = document.getElementById('findMatchingSegmentBtn');
    if (button) {
        button.hidden = pinnedIndex === null;
    }
}

function bestVisiblePowerAt(intervalIndex, rawWatts = false) {
    let best = null;
    for (const [start, end] of partitionBounds()) {
        if (isPartitionHidden(start)) {
            continue;
        }
        for (let index = start; index < end; index++) {
            const raw = activities[index].peak_watts?.[intervalIndex];
            const value = rawWatts ? raw : powerValue(raw, activities[index]);
            if (Number.isFinite(value) && (best === null || value > best)) {
                best = value;
            }
        }
    }
    return best;
}

function pinnedSegmentPoint(analysis = null) {
    if (pinnedIndex === null) {
        throw new Error('Pin a chart interval first.');
    }
    const watts = bestVisiblePowerAt(pinnedIndex, true);
    if (watts === null) {
        throw new Error('No visible activity power is available for this interval.');
    }
    const { fit, error } = analysis || visibleMortonAnalysis(true);
    if (!fit) {
        throw new Error(`A positive Morton critical-power fit requires a visible 1-second peak and compatible 2-60-minute data for the rolling start. ${error}`);
    }
    return { power_w: Math.round(watts), duration_sec: durationsSec[pinnedIndex], critical_power_w: Math.round(fit.cp) };
}

async function findMatchingSegments() {
    const dialog = document.getElementById('matchingSegmentsDialog');
    const button = document.getElementById('findMatchingSegmentBtn');
    const table = document.getElementById('matchingSegmentsTable');
    const body = document.getElementById('matchingSegmentsBody');
    const summary = document.getElementById('matchingSegmentsSummary');
    body.innerHTML = '';
    table.hidden = true;
    summary.textContent = '';
    setStatusText('matchingSegmentsStatus', 'Simulating all segments…');
    dialog.showModal();
    button.disabled = true;
    try {
        const analysis = visibleMortonAnalysis(true);
        const point = pinnedSegmentPoint(analysis);
        summary.textContent = `${point.power_w.toLocaleString()} W for ${formatDuration(point.duration_sec)}`;
        const response = await fetch(window.ZwiftRider.url('/api/power_dashboard/matching_segments'), {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(point),
        });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || `HTTP ${response.status}`);
        }
        if (!Array.isArray(data.matches)) {
            throw new Error('Invalid matching segment response.');
        }
        summary.textContent += ` · ${data.height_cm} cm · ${data.weight_kg} kg · ${data.bike}`;
        summary.textContent += ` · Rolling start: ${(data.initial_speed_mps * 3.6).toFixed(1)} km/h at Morton CP ${data.critical_power_w} W`;
        summary.textContent += ` · ${describeMortonFit(analysis.fit)}`;
        for (const match of data.matches) {
            const row = document.createElement('tr');
            for (const [index, text] of [match.world_name, match.segment_name, `${match.completion_percent.toFixed(1)}%`].entries()) {
                const cell = document.createElement('td');
                cell.textContent = text;
                if (index === 1) {
                    const links = document.createElement('span');
                    links.className = 'matching-segment-links';
                    const segmentQuery = `?segment=${encodeURIComponent(match.segment_id)}`;
                    for (const [icon, href, label] of [
                        ['\u{1F5FA}\uFE0F', `/surface-map${segmentQuery}`, `View ${match.segment_name} on the surface map`],
                        ['\u{1F3C6}', window.ZwiftRider.url(`/segment-prs${segmentQuery}`), `View ${match.segment_name} in segment PRs`],
                        ['\u{1F4C8}', window.ZwiftRider.url(`/tt-pacing${segmentQuery}`), `Plan ${match.segment_name} in the TT pacing planner`],
                    ]) {
                        const link = document.createElement('a');
                        link.className = 'matching-segment-link';
                        link.href = href;
                        link.textContent = icon;
                        link.title = label;
                        link.setAttribute('aria-label', label);
                        links.appendChild(link);
                    }
                    cell.appendChild(links);
                }
                row.appendChild(cell);
            }
            row.children[2].className = 'num';
            body.appendChild(row);
        }
        table.hidden = data.matches.length === 0;
        setStatusText('matchingSegmentsStatus', data.matches.length ? '' : 'No segments match the 90–110% completion range.');
    } catch (error) {
        setStatusText('matchingSegmentsStatus', `Unable to find matching segments: ${error.message}`, true);
    } finally {
        button.disabled = false;
    }
}

function updateInspectPanel(index) {
    if (durationsSec.length === 0) {
        return;
    }
    if (index === null || index === undefined || index < 0 || index >= durationsSec.length) {
        index = 0;
    }
    selectedIndex = index;

    const sec = durationsSec[index];
    document.getElementById('selectedInterval').textContent = formatIntervalClock(sec);
    document.getElementById('selectedIntervalLabel').textContent = durationsLabel[index] || '';

    const container = document.getElementById('partitionMetrics');
    container.innerHTML = '';

    const bounds = partitionBounds();
    bounds.forEach(([startIdx, endIdx], idx) => {
        if (isPartitionHidden(startIdx)) {
            return;
        }
        const { power, activity } = partitionBestAt(startIdx, endIdx, index);

        const row = document.createElement('div');
        row.className = 'partition-metric-row';

        const swatch = document.createElement('span');
        swatch.className = 'partition-swatch';
        swatch.style.background = partitionColor(idx);

        const value = document.createElement('div');
        value.className = 'metric-value';
        value.textContent = formatPower(power);

        const context = document.createElement('div');
        context.className = 'metric-context';

        const label = document.createElement('div');
        label.className = 'metric-label';
        label.textContent = bounds.length > 1 ? partitionLabel(startIdx, endIdx) : 'Best across all activities';

        const link = document.createElement('a');
        link.className = 'activity-link';
        link.href = activity ? activityHref(activity.activity_id) : '#';
        link.textContent = activity ? displayName(activity.name) : '—';
        if (activity) {
            link.target = '_blank';
            link.rel = 'noopener';
        }

        const date = document.createElement('div');
        date.className = 'activity-date';
        date.textContent = activity ? formatDateTime(activity.start_date) : '—';

        context.appendChild(label);
        context.appendChild(link);
        context.appendChild(date);
        if (activity) {
            const actions = document.createElement('div');
            actions.className = 'activity-actions';
            actions.innerHTML = actionsCellHtml(activity);
            context.appendChild(actions);
        }

        const head = document.createElement('div');
        head.className = 'partition-metric-head';
        head.appendChild(swatch);
        head.appendChild(value);

        row.appendChild(head);
        row.appendChild(context);
        container.appendChild(row);
    });

    const model = showMortonModel && powerCurveChart?.data.datasets.find((dataset) => dataset.mortonFit);
    if (model) {
        const row = document.createElement('div');
        row.className = 'partition-metric-row morton-metric-row';

        const head = document.createElement('div');
        head.className = 'partition-metric-head';
        const swatch = document.createElement('span');
        swatch.className = 'partition-swatch';
        swatch.style.background = model.borderColor;
        const value = document.createElement('div');
        value.className = 'metric-value';
        value.textContent = formatPower(model.data[index]?.y);
        head.appendChild(swatch);
        head.appendChild(value);

        const context = document.createElement('div');
        context.className = 'metric-context';
        const label = document.createElement('div');
        label.className = 'metric-label';
        label.textContent = 'Morton model';
        const parameters = document.createElement('dl');
        parameters.className = 'morton-parameters';
        const fit = model.mortonFit;
        const values = [
            ['CP', 'Critical power', formatPower(fit.cp)],
            ["W'", 'Work capacity above critical power', powerUnit === 'W'
                ? `${(fit.wPrime / 1000).toFixed(1)} kJ` : `${fit.wPrime.toFixed(1)} J/kg`],
            ['Pmax', 'Peak power', formatPower(fit.peakPower)],
        ];
        values.forEach(([name, title, text]) => {
            const parameter = document.createElement('div');
            parameter.className = 'morton-parameter';
            const term = document.createElement('dt');
            term.textContent = name;
            term.title = title;
            const definition = document.createElement('dd');
            definition.textContent = text;
            parameter.appendChild(term);
            parameter.appendChild(definition);
            parameters.appendChild(parameter);
        });
        context.appendChild(label);
        context.appendChild(parameters);
        row.appendChild(head);
        row.appendChild(context);
        container.appendChild(row);
    }
}

// ── Weekly bars (computed client-side from loaded peaks) ───────────────────────
function weekStartOf(date) {
    const d = new Date(date);
    const day = (d.getDay() + 6) % 7; // Monday = 0
    d.setHours(0, 0, 0, 0);
    d.setDate(d.getDate() - day);
    return d;
}

function buildWeekBuckets() {
    const now = new Date();
    const lookbackStart = new Date(now.getTime() - 90 * 24 * 60 * 60 * 1000);
    const labels = [];
    const starts = [];
    let cursor = weekStartOf(lookbackStart);
    const lastWeek = weekStartOf(now);
    while (cursor <= lastWeek) {
        starts.push(new Date(cursor));
        labels.push(cursor.toLocaleDateString(undefined, { day: '2-digit', month: 'short' }));
        cursor.setDate(cursor.getDate() + 7);
    }
    return { labels, starts };
}

function computeWeeklySeries(durationSec) {
    const { labels, starts } = buildWeekBuckets();
    const durIdx = durationsSec.indexOf(durationSec);
    const data = new Array(starts.length).fill(null);
    if (durIdx === -1) {
        return { labels, data };
    }

    for (const activity of activities) {
        if (!activity.peak_watts) {
            continue;
        }
        const val = powerValue(activity.peak_watts[durIdx], activity);
        if (val === null || val === undefined) {
            continue;
        }
        const ws = weekStartOf(activity.start_date).getTime();
        const idx = starts.findIndex((s) => s.getTime() === ws);
        if (idx === -1) {
            continue;
        }
        if (data[idx] === null || val > data[idx]) {
            data[idx] = val;
        }
    }
    return { labels, data };
}

function renderWeeklyBarChart() {
    const canvas = document.getElementById('weeklyBarChart');
    if (!canvas) {
        return;
    }
    const { labels, data } = computeWeeklySeries(weeklyDurationSec);
    const ctx = canvas.getContext('2d');

    weeklyBarChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels,
            datasets: [{
                label: `Weekly peak power (${powerUnit})`,
                data,
                backgroundColor: '#72aee8',
                borderColor: '#72aee8',
                borderWidth: 1,
                barPercentage: 0.95,
                categoryPercentage: 1.0,
            }],
        },
        options: {
            maintainAspectRatio: false,
            animation: false,
            plugins: { legend: { display: false } },
            scales: {
                x: {
                    ticks: { color: '#9fb0cc', maxTicksLimit: 10, maxRotation: 0, minRotation: 0 },
                    grid: { display: false },
                },
                y: {
                    beginAtZero: false,
                    ticks: {
                        color: '#9fb0cc',
                        callback(value) {
                            return formatPowerAxisTick(value);
                        },
                    },
                    grid: { color: 'rgba(255,255,255,0.08)' },
                },
            },
        },
    });
}

function updateWeeklyBars(durationSec) {
    weeklyDurationSec = durationSec;
    if (!weeklyBarChart) {
        renderWeeklyBarChart();
        return;
    }
    const { labels, data } = computeWeeklySeries(durationSec);
    weeklyBarChart.data.labels = labels;
    weeklyBarChart.data.datasets[0].label = `Weekly peak power (${powerUnit})`;
    weeklyBarChart.data.datasets[0].data = data;
    weeklyBarChart.update('none');
}

// ── Activity list + dividers ──────────────────────────────────────────────────
function partitionIndexOf(activityIndex) {
    const bounds = partitionBounds();
    for (let p = 0; p < bounds.length; p++) {
        if (activityIndex >= bounds[p][0] && activityIndex < bounds[p][1]) {
            return p;
        }
    }
    return 0;
}

function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
}

function statusCellHtml(activity) {
    switch (activity.status) {
        case 'loaded':
            if (powerUnit === 'W/kg' && activityWeightKg(activity) === null) {
                return '<span class="status-badge warning"><span aria-hidden="true">&#9888;</span> Weight unavailable</span>';
            }
            return '<span class="status-badge ok">&#10003; Loaded</span>';
        case 'cached':
            if (powerUnit === 'W/kg' && activityWeightKg(activity) === null) {
                return '<span class="status-badge warning">Cached &middot; Weight unavailable</span>';
            }
            return '<span class="status-badge ok">&#10003; Cached</span>';
        case 'loading':
            return '<span class="status-badge loading"><span class="mini-spinner"></span> Loading…</span>';
        case 'nodata':
            return '<span class="status-badge muted">No power data</span>';
        case 'error':
            return `<span class="status-badge err">Failed: ${escapeHtml(activity.error || 'Request unavailable')}</span>`;
        default:
            return '<span class="status-badge muted">Pending…</span>';
    }
}

function actionsCellHtml(activity) {
    if (!activity.activity_id) {
        return '';
    }
    let html =
        `<a class="action-link" href="/bike-comparison?activity_id=${activity.activity_id}" title="Bike Comparison">&#x1F6B2;</a>`;
    if (activity.is_race) {
        html +=
            `<a class="action-link race" href="/race-replay?activity_id=${activity.activity_id}" title="Race Replay">&#x1F3C1;</a>`;
    }
    html +=
        `<a class="action-link logo-link" href="${activityHref(activity.activity_id)}" target="_blank" rel="noopener" title="View on Zwift">` +
        `<img src="/static/img/zwift.ico" alt="Zwift" class="logo-icon"></a>`;
    if (activity.is_race && activity.event_id) {
        html +=
            `<a class="action-link logo-link" href="https://zwiftpower.com/events.php?zid=${activity.event_id}" target="_blank" rel="noopener" title="View on ZwiftPower">` +
            `<img src="/static/img/zwiftpower.svg" alt="ZwiftPower" class="logo-icon"></a>`;
    }
    return html;
}

function renderActivityList() {
    const tbody = document.getElementById('activityListBody');
    if (!tbody) {
        return;
    }
    tbody.innerHTML = '';

    activities.forEach((activity, i) => {
        // Divider control row before every activity except the first.
        if (i >= 1) {
            const dividerTr = document.createElement('tr');
            dividerTr.className = 'divider-control-row';
            const active = dividers.has(i);
            dividerTr.classList.toggle('active', active);
            const td = document.createElement('td');
            td.colSpan = 9;
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'divider-btn' + (active ? ' active' : '');
            btn.textContent = active ? '✕ Remove divider' : '+ Divider';
            btn.addEventListener('click', () => toggleDivider(i));
            td.appendChild(btn);
            dividerTr.appendChild(td);
            tbody.appendChild(dividerTr);
        }

        const partIdx = partitionIndexOf(i);
        const color = partitionColor(partIdx);

        const tr = document.createElement('tr');
        tr.className = 'activity-row';
        tr.id = `power-activity-${i}`;
        tr.style.borderLeft = `4px solid ${color}`;

        const groupTd = document.createElement('td');
        groupTd.className = 'col-group';
        groupTd.innerHTML = `<span class="partition-swatch" style="background:${color}"></span>${partIdx + 1}`;

        const dateTd = document.createElement('td');
        dateTd.textContent = formatDateTime(activity.start_date);

        const nameTd = document.createElement('td');
        nameTd.className = 'col-name';
        nameTd.textContent = displayName(activity.name);
        if (activity.is_race) {
            nameTd.innerHTML += '<span class="badge-race">Race</span>';
        }

        const distTd = document.createElement('td');
        distTd.className = 'num';
        distTd.textContent = activity.distance_km ? `${activity.distance_km.toFixed(1)} km` : '—';

        const timeTd = document.createElement('td');
        timeTd.className = 'num';
        timeTd.textContent = formatDuration(activity.duration_sec);

        const avgPowerTd = document.createElement('td');
        avgPowerTd.className = 'num';
        avgPowerTd.textContent = activityPowerText(activity, activity.avg_power);

        const avgHrTd = document.createElement('td');
        avgHrTd.className = 'num';
        avgHrTd.textContent = metricCellText(activity, activity.avg_hr, ' bpm');

        const statusTd = document.createElement('td');
        statusTd.className = 'col-status';
        statusTd.innerHTML = statusCellHtml(activity);

        const actionsTd = document.createElement('td');
        actionsTd.className = 'col-actions';
        actionsTd.innerHTML = actionsCellHtml(activity);

        tr.appendChild(groupTd);
        tr.appendChild(dateTd);
        tr.appendChild(nameTd);
        tr.appendChild(distTd);
        tr.appendChild(timeTd);
        tr.appendChild(avgPowerTd);
        tr.appendChild(avgHrTd);
        tr.appendChild(statusTd);
        tr.appendChild(actionsTd);
        tbody.appendChild(tr);
    });
}

// Update just one activity row's status/race cells without a full re-render.
function updateActivityRow(index) {
    const row = document.getElementById(`power-activity-${index}`);
    const activity = activities[index];
    if (!row || !activity) {
        return;
    }
    const cells = row.cells;
    cells[2].textContent = displayName(activity.name);
    if (activity.is_race) {
        cells[2].insertAdjacentHTML('beforeend', '<span class="badge-race">Race</span>');
    }
    cells[5].textContent = activityPowerText(activity, activity.avg_power);
    cells[6].textContent = metricCellText(activity, activity.avg_hr, ' bpm');
    cells[7].innerHTML = statusCellHtml(activity);
    cells[8].innerHTML = actionsCellHtml(activity);
}

function toggleDivider(position) {
    if (dividers.has(position)) {
        dividers.delete(position);
    } else {
        dividers.add(position);
    }
    document.getElementById('clearDividersBtn').style.display = dividers.size > 0 ? '' : 'none';
    renderActivityList();
    refreshChart();
    renderPartitionLegend();
    updateInspectPanel(pinnedIndex !== null ? pinnedIndex : selectedIndex);
}

function clearDividers() {
    dividers.clear();
    document.getElementById('clearDividersBtn').style.display = 'none';
    renderActivityList();
    refreshChart();
    renderPartitionLegend();
    updateInspectPanel(pinnedIndex !== null ? pinnedIndex : selectedIndex);
}

// ── Progressive loading ───────────────────────────────────────────────────────
function updateLoadSummary(loadedCount) {
    const el = document.getElementById('loadSummary');
    if (!el) {
        return;
    }
    el.style.display = '';
    if (loadedCount >= activities.length) {
        const failures = activities.filter(activity => activity.status === 'error').length;
        el.textContent = failures
            ? `${activities.length} activities processed; ${failures} unavailable. Curves are incomplete.`
            : `All ${activities.length} activities loaded`;
        el.classList.toggle('done', failures === 0);
    } else {
        el.textContent = `Loading power data… ${loadedCount} / ${activities.length}`;
        el.classList.remove('done');
    }
}

async function fetchActivityCurve(activity) {
    const resp = await fetch(window.ZwiftRider.url(`/api/power_dashboard/activity/${encodeURIComponent(activity.activity_id)}`));
    if (!resp.ok) {
        const data = await resp.json().catch(() => ({}));
        throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return resp.json();
}

function powerCurveCacheKey(activityId) {
    return `${POWER_CURVE_CACHE_PREFIX}${dashboardRiderId}:${encodeURIComponent(activityId)}`;
}

function hasActivityPowerData(data) {
    return data && data.has_power && Array.isArray(data.peak_watts) &&
        data.peak_watts.some(Number.isFinite);
}

function readCachedActivityCurve(activityId) {
    try {
        const cached = JSON.parse(localStorage.getItem(powerCurveCacheKey(activityId)) || 'null');
        if (!cached) {
            return null;
        }
        if (!Array.isArray(cached.durations_sec) || !hasActivityPowerData(cached.data) ||
            cached.durations_sec.length !== durationsSec.length ||
            cached.data.peak_watts.length !== durationsSec.length ||
            !cached.durations_sec.every((duration, index) => duration === durationsSec[index])) {
            localStorage.removeItem(powerCurveCacheKey(activityId));
            return null;
        }
        return cached.data;
    } catch (err) {
        return null;
    }
}

function cacheActivityCurve(activityId, data) {
    if (!hasActivityPowerData(data)) {
        return;
    }
    try {
        localStorage.setItem(powerCurveCacheKey(activityId), JSON.stringify({
            durations_sec: durationsSec,
            data,
        }));
    } catch (err) {
        // Storage may be unavailable or full; dashboard loading should continue.
    }
}

function prunePowerCurveCache() {
    const activeKeys = new Set(activities.map((activity) => powerCurveCacheKey(activity.activity_id)));
    try {
        for (let index = localStorage.length - 1; index >= 0; index -= 1) {
            const key = localStorage.key(index);
            if (key && key.startsWith(`${POWER_CURVE_CACHE_PREFIX}${dashboardRiderId}:`) && !activeKeys.has(key)) {
                localStorage.removeItem(key);
            }
        }
    } catch (err) {
        // Storage may be unavailable; dashboard loading should continue.
    }
}

function applyActivityCurveData(activity, data, fromCache = false) {
    if (hasActivityPowerData(data)) {
        activity.peak_watts = data.peak_watts;
        activity.weight_kg = data.weight_kg ?? null;
        activity.avg_power = data.avg_power ?? null;
        activity.avg_hr = data.avg_hr ?? null;
        activity.is_race = Boolean(data.is_race);
        activity.event_id = data.event_id || null;
        activity.status = fromCache ? 'cached' : 'loaded';
    } else {
        activity.status = 'nodata';
    }
}

function clearPowerCurveCache() {
    try {
        for (let index = localStorage.length - 1; index >= 0; index -= 1) {
            const key = localStorage.key(index);
            if (key && key.startsWith(POWER_CURVE_CACHE_PREFIX)) {
                localStorage.removeItem(key);
            }
        }
    } catch (err) {
        return;
    }

    activities.forEach((activity) => {
        if (activity.status === 'cached') {
            activity.status = 'loaded';
        }
    });
    renderActivityList();
}

async function loadAllActivities() {
    let loaded = 0;
    let batchCount = 0;
    await new Promise((resolve) => setTimeout(resolve, 0));
    let batchStarted = performance.now();
    for (let i = 0; i < activities.length; i++) {
        const activity = activities[i];

        try {
            let data = readCachedActivityCurve(activity.activity_id);
            const fromCache = Boolean(data);
            if (!data) {
                activity.status = 'loading';
                updateActivityRow(i);
                data = await fetchActivityCurve(activity);
                cacheActivityCurve(activity.activity_id, data);
            }
            applyActivityCurveData(activity, data, fromCache);
        } catch (err) {
            activity.status = 'error';
            activity.error = err.message;
        }

        loaded += 1;
        updateActivityRow(i);
        batchCount += 1;
        if (batchCount >= 50 || performance.now() - batchStarted >= 12 || loaded === activities.length) {
            updateLoadSummary(loaded);
            queueChartRefresh();
            if (loaded < activities.length) {
                await new Promise((resolve) => setTimeout(resolve, 0));
                batchStarted = performance.now();
                batchCount = 0;
            }
        }
    }
}

// ── Init ──────────────────────────────────────────────────────────────────────
function bindControls() {
    const matchingButton = document.getElementById('findMatchingSegmentBtn');
    if (matchingButton) {
        matchingButton.addEventListener('click', findMatchingSegments);
    }
    const criticalPowerToggle = document.getElementById('criticalPowerToggle');
    if (criticalPowerToggle) {
        criticalPowerToggle.addEventListener('change', () => {
            showMortonModel = criticalPowerToggle.checked;
            refreshChart();
            updateInspectPanel(pinnedIndex !== null ? pinnedIndex : selectedIndex);
        });
    }

    document.querySelectorAll('[data-power-unit]').forEach((button) => {
        button.addEventListener('click', () => {
            powerUnit = button.dataset.powerUnit;
            document.querySelectorAll('[data-power-unit]').forEach((option) => {
                const active = option.dataset.powerUnit === powerUnit;
                option.classList.toggle('active', active);
                option.setAttribute('aria-pressed', String(active));
            });
            refreshChart();
            updateInspectPanel(pinnedIndex !== null ? pinnedIndex : selectedIndex);
            updateWeeklyBars(weeklyDurationSec);
            renderActivityList();
            const heading = document.getElementById('avgPowerHeading');
            if (heading) {
                heading.textContent = `Avg Power (${powerUnit})`;
            }
        });
    });

    const durationSelect = document.getElementById('weeklyDurationSelect');
    if (durationSelect) {
        durationSelect.value = String(weeklyDurationSec);
        durationSelect.addEventListener('change', (event) => {
            updateWeeklyBars(Number(event.target.value));
        });
    }

    const clearBtn = document.getElementById('clearDividersBtn');
    if (clearBtn) {
        clearBtn.addEventListener('click', clearDividers);
    }

    const clearCacheBtn = document.getElementById('clearPowerCurveCacheBtn');
    if (clearCacheBtn) {
        clearCacheBtn.addEventListener('click', clearPowerCurveCache);
    }
}

async function init() {
    const loading = document.getElementById('loadingState');
    const error = document.getElementById('errorState');
    const dashboard = document.getElementById('dashboard');
    const listPanel = document.getElementById('activityListPanel');

    setStatusText('loadingProgress', 'Fetching activity list…');

    try {
        await window.ZwiftRider.ready;
        dashboardRiderId = window.ZwiftRider.get()?.id || '';
        const resp = await fetch(window.ZwiftRider.url('/api/power_dashboard/activities'));
        if (!resp.ok) {
            const body = await resp.json().catch(() => ({}));
            throw new Error(body.error || `HTTP ${resp.status}`);
        }

        const data = await resp.json();
        durationsSec = data.durations_sec || [];
        durationsLabel = data.durations_label || [];
        activities = (data.activities || []).map((a) => ({
            activity_id: a.activity_id,
            name: a.name,
            start_date: a.start_date,
            end_date: a.end_date,
            duration_sec: a.duration_sec,
            distance_km: a.distance_km,
            peak_watts: null,
            weight_kg: null,
            avg_power: null,
            avg_hr: null,
            is_race: false,
            event_id: null,
            status: 'pending',
        }));
        prunePowerCurveCache();

        loading.style.display = 'none';

        if (activities.length === 0) {
            error.style.display = '';
            error.textContent = 'No activities found in the last 90 days.';
            return;
        }

        dashboard.style.display = 'grid';
        listPanel.style.display = '';

        bindControls();
        renderPowerCurveChart();
        renderPartitionLegend();
        renderWeeklyBarChart();
        renderActivityList();
        updateInspectPanel(0);
        updatePinStateLabel();

        await loadAllActivities();
    } catch (err) {
        loading.style.display = 'none';
        error.style.display = '';
        error.textContent = `Unable to load dashboard: ${err.message}`;
    }
}

init();
