import {crossing} from './tracker.mjs';

export function subgroupId(entry) {
    const value = entry?.state?.eventSubgroupId;
    return value == null || value === 0 || value === '0' ? null : String(value);
}

function sectionPosition(route, section, percent) {
    if (percent < section.start - 1e-10 || percent > section.end + 1e-10) return null;
    const distance = section.roadCurvePath.distanceAtRoadPercent(percent) / 100;
    if (!Number.isFinite(distance)) return null;
    const offset = section.leadin ? 0 :
        route.meta.leadinDistance + (section.weld ? route.meta.lapDistance : 0);
    return offset + section.blockOffsetDistance + (section.reverse ? section.distance - distance : distance);
}

function boundaryPosition(route, segment, percent, expected, optional = false) {
    const period = route.meta.lapDistance + route.meta.weldDistance;
    const positions = [];
    for (const section of route.sections) {
        if (section.roadId !== segment.roadId || !!section.reverse !== !!segment.reverse) continue;
        const position = sectionPosition(route, section, percent);
        if (position == null) continue;
        positions.push(position);
        if (!section.leadin && route.supportedLaps) {
            const lap = Math.round((expected - position) / period);
            if (lap) positions.push(position + lap * period);
        }
    }
    positions.sort((a, b) => Math.abs(a - expected) - Math.abs(b - expected));
    const nearest = positions[0];
    // Catalog offsets identify the passage; only the road curve supplies its distance.
    if (!Number.isFinite(nearest) || Math.abs(nearest - expected) > 1 ||
        positions.some(value => Math.abs(value - nearest) > 0.02 &&
            Math.abs(Math.abs(value - expected) - Math.abs(nearest - expected)) < 0.02)) {
        if (optional) return null;
        throw new Error(`Cannot locate ${segment.name}'s timing boundary in Sauce route geometry.`);
    }
    return nearest;
}

export function buildEventRoute(route, segments, subgroup, parent = {}) {
    if (!Number.isFinite(route?.id) || !Number.isFinite(route.courseId) ||
        !Array.isArray(route.sections) || !Array.isArray(route.manifest) ||
        !Array.isArray(route.segments) || !Array.isArray(segments) ||
        !(route.meta?.lapDistance > 0) || !Number.isFinite(route.meta.leadinDistance) ||
        !Number.isFinite(route.meta.weldDistance) || !route.meta.checkpointSectionMap?.get ||
        route.sections.some(section => !section.roadCurvePath?.distanceAtRoadPercent ||
            !Number.isFinite(section.blockOffsetDistance) || !Number.isFinite(section.distance))) {
        throw new Error('Sauce road-position route geometry or segment catalog unavailable.');
    }
    const value = key => subgroup[key] ?? parent[key];
    const period = route.meta.lapDistance + route.meta.weldDistance;
    const configuredLaps = value('laps');
    if (configuredLaps != null && (!Number.isInteger(configuredLaps) || configuredLaps < 0)) {
        throw new Error(`Invalid event lap count: ${configuredLaps}`);
    }
    const distance = value('distanceInMeters');
    const timed = value('durationInSeconds') > 0;
    const laps = timed ? 1 : distance > 0 ?
        Math.max(1, Math.ceil((distance - route.meta.leadinDistance) / period)) : configuredLaps || 1;
    const warnings = [];
    if (timed) warnings.push('Timed event: only the first route circuit is listed.');
    else if (!(distance > 0) && !configuredLaps) {
        warnings.push('Event finish/lap count unavailable: only the first route circuit is listed.');
    }
    if (laps > 1 && !route.supportedLaps) throw new Error('Sauce does not support laps for this route.');
    const catalog = new Map(segments.map(segment => [String(segment.id), segment]));
    const counts = new Map();
    const crossings = [];
    for (const [index, passage] of route.segments.entries()) {
        const segment = catalog.get(String(passage.id));
        if (!segment?.name || !Number.isFinite(segment.roadId) ||
            !Number.isFinite(segment.roadFinish) || (!segment.loop && !Number.isFinite(segment.roadStart)) ||
            !Number.isFinite(passage.offset) || !(passage.distance > 0)) {
            throw new Error(`Sauce segment metadata unavailable for ${passage.id}.`);
        }
        const start = boundaryPosition(route, segment, segment.loop ? segment.roadFinish : segment.roadStart,
            route.meta.leadinDistance + passage.offset, true);
        const end = boundaryPosition(route, segment, segment.roadFinish,
            route.meta.leadinDistance + passage.offset + passage.distance);
        if (start != null && !(end > start)) throw new Error(`Invalid route traversal for ${segment.name}.`);
        const group = `${passage.id}:${!!passage.leadinOnly}`;
        const pass = (counts.get(group) || 0) + 1;
        counts.set(group, pass);
        for (let lap = 0; lap < (passage.leadinOnly ? 1 : laps); lap++) {
            const finish = end + lap * period;
            if (!timed && distance > 0 && finish > distance + 1) continue;
            crossings.push({
                id: `${route.id}:${index}:${lap}`, segmentId: String(segment.id),
                name: segment.name, roadId: segment.roadId, reverse: !!segment.reverse, loop: !!segment.loop,
                roadStart: segment.loop ? segment.roadFinish : segment.roadStart, roadFinish: segment.roadFinish,
                start: start == null ? null : start + lap * period, end: finish,
                lap: passage.leadinOnly ? 0 : lap + 1,
                pass, group, scoring: null,
            });
        }
    }
    for (const row of crossings) {
        row.label = row.lap ? `Lap ${row.lap}` : 'Lead-in';
        if (counts.get(row.group) > 1) row.label += ` - pass ${row.pass}`;
        delete row.group;
    }
    crossings.sort((a, b) => a.end - b.end || a.start - b.start);
    if (crossings.some(row => row.start == null)) {
        warnings.push('Some segment starts are outside the mapped route: FTS is unavailable for those crossings; FAL is supported.');
    }
    return {
        key: `${subgroup.id}:${route.id}`, subgroup: String(subgroup.id),
        name: parent.name || subgroup.name || route.name,
        routeId: route.id, courseId: route.courseId, routeName: route.name,
        route, lapLength: period, crossings, warnings,
    };
}

export function applyScoring(event, choices = {}) {
    if (!choices || typeof choices !== 'object' || Array.isArray(choices) ||
        Object.values(choices).some(mode => !['FTS', 'FAL', 'none'].includes(mode))) {
        throw new Error('Invalid event scoring settings. Select FTS, FAL or Neither in Settings.');
    }
    for (const row of event.crossings) {
        const mode = choices[row.id];
        row.scoring = mode === 'FTS' || mode === 'FAL' ? mode : null;
    }
}

export function routePosition(event, state) {
    if (!event || !state || state.courseId !== event.courseId ||
        (state.routeId != null && (Number(state.routeId) >>> 0) !== event.routeId) ||
        !Number.isFinite(state.roadTime) || !Number.isInteger(state.laps) || state.laps < 0 ||
        !Number.isInteger(state.routeCheckpointIndex) || state.routeCheckpointIndex < 0) return null;
    const route = event.route;
    let sections;
    if (state.routeCheckpointIndex === 0) {
        sections = route.sections.filter(section => state.laps ? section.weld : section.leadin);
        sections.push(route.sections.find(section => !section.leadin && !section.weld));
    } else {
        const context = route.meta.checkpointSectionMap.get(state.routeCheckpointIndex);
        const index = route.sections.indexOf(context);
        if (index < 0) return null;
        sections = [context];
        for (let i = index + 1; i < route.sections.length; i++) {
            sections.push(route.sections[i]);
            if (route.manifest[i]?.checkpoints) break;
        }
    }
    const candidates = [];
    for (const section of sections) {
        if (!section || section.roadId !== state.roadId || !!section.reverse !== !!state.reverse) continue;
        const position = sectionPosition(route, section, (state.roadTime - 5000) / 1e6);
        const lap = section.weld ? state.laps - 1 : section.leadin ? 0 : state.laps;
        if (position != null) candidates.push(position + lap * event.lapLength);
    }
    if (!candidates.length || candidates.some(value => Math.abs(value - candidates[0]) > 0.02)) return null;
    return candidates[0];
}

export function nextScoredSegment(event, position) {
    if (!event || !Number.isFinite(position)) return null;
    return event.crossings.filter(row => row.scoring && row.end > position).map(segment => {
        const startUnavailable = segment.start == null;
        const inSegment = !startUnavailable && position >= segment.start;
        return {segment, inSegment, startUnavailable,
            target: inSegment || startUnavailable ? 'finish banner' : 'segment start',
            distance: (inSegment || startUnavailable ? segment.end : segment.start) - position};
    }).sort((a, b) => a.distance - b.distance)[0] || null;
}

function interpolatedClock(previous, current, time) {
    if (!Number.isFinite(previous.time) || !Number.isFinite(current.time)) return null;
    return (previous.time + (time - previous.worldTime) /
        (current.worldTime - previous.worldTime) * (current.time - previous.time)) * 1000;
}

export class EventSegmentTracker {
    constructor() {
        this.event = null;
        this.riders = new Map();
        this.results = new Map();
        this.eventResults = new Map();
    }

    setEvent(event) {
        if (this.event?.key === event?.key) {
            this.event = event;
            return;
        }
        this.riders.clear();
        this.event = event;
        if (event) {
            if (!this.eventResults.has(event.key)) this.eventResults.set(event.key, new Map());
            this.results = this.eventResults.get(event.key);
        } else {
            this.results = new Map();
        }
    }

    update(entry) {
        const state = entry?.state;
        if (!this.event || entry?.athleteId == null || subgroupId(entry) !== this.event.subgroup ||
            state?.courseId !== this.event.courseId || !Number.isFinite(state.worldTime) ||
            !Number.isFinite(state.roadId) || !Number.isFinite(state.roadTime)) return false;
        const athleteId = String(entry.athleteId);
        if (!this.riders.has(athleteId)) this.riders.set(athleteId, {previous: null, active: new Map()});
        const rider = this.riders.get(athleteId);
        const previous = rider.previous;
        if (previous && state.worldTime <= previous.worldTime) return false;
        const current = {
            roadId: state.roadId, roadTime: state.roadTime, reverse: !!state.reverse,
            worldTime: state.worldTime, time: state.time, position: routePosition(this.event, state),
        };
        rider.previous = current;
        if (current.position == null || previous && (previous.position == null ||
            current.worldTime - previous.worldTime > 15000 || current.position < previous.position ||
            Number.isFinite(current.time) && Number.isFinite(previous.time) && current.time < previous.time)) {
            rider.active.clear();
            return false;
        }
        if (!previous) return false;
        if (previous.roadId !== current.roadId || previous.reverse !== current.reverse) {
            for (const [id, attempt] of rider.active) if (!attempt.loop) rider.active.delete(id);
            return false;
        }
        let changed = false;
        const brackets = position => position >= previous.position - 0.02 && position <= current.position + 0.02;
        for (const row of this.event.crossings) {
            if (row.roadId !== current.roadId || row.reverse !== current.reverse) continue;
            const start = crossing(previous, current, row.roadStart, row.reverse);
            if (start && row.start != null && brackets(row.start)) {
                rider.active.set(row.id, {time: start.time, loop: row.loop});
            }
            const finish = crossing(previous, current, row.roadFinish, row.reverse);
            if (!finish || !brackets(row.end)) continue;
            const active = rider.active.get(row.id);
            rider.active.delete(row.id);
            if (this.results.get(row.id)?.has(athleteId)) continue;
            if (!this.results.has(row.id)) this.results.set(row.id, new Map());
            this.results.get(row.id).set(athleteId, {
                athleteId, name: entry.athlete?.sanitizedFullname || `Rider ${athleteId}`,
                ftsMs: active ? finish.time - active.time : null,
                falMs: interpolatedClock(previous, current, finish.time),
            });
            changed = true;
        }
        return changed;
    }

    rankings(id) {
        const row = this.event?.crossings.find(row => row.id === id);
        if (!row?.scoring) return [];
        return [...(this.results.get(id)?.values() || [])]
            .filter(result => row.scoring !== 'FTS' || result.ftsMs != null)
            .map(result => ({...result, timeMs: row.scoring === 'FTS' ? result.ftsMs : result.falMs}))
            .sort((a, b) => {
                if (a.timeMs == null) return b.timeMs == null ? a.name.localeCompare(b.name) : 1;
                if (b.timeMs == null) return -1;
                return a.timeMs - b.timeMs || a.name.localeCompare(b.name) || a.athleteId.localeCompare(b.athleteId);
            });
    }
}
