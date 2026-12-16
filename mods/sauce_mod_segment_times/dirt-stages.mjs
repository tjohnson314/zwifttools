import {crossing} from './tracker.mjs';

const castle = {name: 'Castle Park Sprint', roadId: 18, roadStart: 0.581, roadFinish: 0.6855761013};
const boardwalk = {name: 'Boardwalk Sprint', roadId: 134, roadStart: 0.152, roadFinish: 0.1677};
const shisa = {name: 'Shisa Sprint', roadId: 134, roadStart: 0.7423, roadFinish: 0.6923, reverse: true};
const tidepool = {name: 'Tidepool Sprint', roadId: 128, roadStart: 0.9258, roadFinish: 0.892, reverse: true};

// Race distances come from the bundled native race-schedule catalog, including lead-in.
export const STAGES = [{
    id: 5, name: 'Stage 5: Twilight Crit', routeId: 362278484, courseId: 13, finish: 13655.99,
    crossings: [
        {...castle, id: '5-castle-leadin', label: 'Lead-in', scoring: 'FTS', start: 1763.7, end: 1970.78},
        {...castle, id: '5-castle-lap1', label: 'Lap 1', scoring: 'FAL', start: 5658.74, end: 5865.85},
        {...castle, id: '5-castle-lap2', label: 'Lap 2', scoring: 'FTS', start: 9553.81, end: 9760.92},
        {...castle, label: 'Lap 3', start: 13448.88, end: 13655.99},
    ],
}, {
    id: 6, name: 'Stage 6: Island Hopper', routeId: 2140131142, courseId: 13, finish: 18213.34,
    crossings: [
        {...boardwalk, id: '6-boardwalk', label: 'First crossing', scoring: 'FTS', start: 1769.29, end: 2005.85},
        {...tidepool, label: 'First crossing', start: 5277.81, end: 5593.97},
        {...shisa, id: '6-shisa', label: 'First crossing', scoring: 'FAL', start: 10625.72, end: 10910.46},
        {...tidepool, id: '6-tidepool', label: 'Second crossing', scoring: 'FTS', start: 15569.08, end: 15885.24},
    ],
}];

export function subgroupId(entry) {
    const id = entry?.eventSubgroupId ?? entry?.state?.eventSubgroupId;
    return id ? String(id) : null;
}

export function stageForRoute(routeId) {
    const id = Number(routeId);
    return STAGES.find(stage => stage.routeId === (id < 0 ? id + 2 ** 32 : id)) ?? null;
}

export function nextScoredSegment(stage, distance) {
    if (!stage || !Number.isFinite(distance)) return null;
    const segment = stage.crossings.find(row => row.scoring && row.end > distance);
    if (!segment) return null;
    const toStart = segment.scoring === 'FTS' && distance < segment.start;
    return {segment, distance: (toStart ? segment.start : segment.end) - distance,
        target: toStart ? 'start' : 'line'};
}

function interpolate(previous, current, time, field) {
    if (!Number.isFinite(previous[field]) || !Number.isFinite(current[field])) return null;
    return previous[field] + (time - previous.worldTime) /
        (current.worldTime - previous.worldTime) * (current[field] - previous[field]);
}

function occurrence(stage, sample, time, physical) {
    const distance = interpolate(sample.previous, sample.current, time, 'eventDistance');
    if (distance == null || distance < 0 || distance > stage.finish) return null;
    const candidates = stage.crossings.filter(row => row.roadId === physical.roadId &&
        !!row.reverse === !!physical.reverse && row.roadFinish === physical.roadFinish);
    return candidates.reduce((best, row) =>
        !best || Math.abs(row.end - distance) < Math.abs(best.end - distance) ? row : best, null);
}

export class DirtStageTracker {
    constructor() {
        this.stage = null;
        this.subgroup = null;
        this.riders = new Map();
        this.results = new Map();
        this.stageEvents = new Map();
    }

    setEvent(stage, subgroup) {
        const id = subgroup ? String(subgroup) : null;
        if (this.stage === stage && this.subgroup === id) return;
        this.riders.clear();
        this.stage = stage;
        this.subgroup = id;
        if (stage && this.stageEvents.get(stage.id) !== id) {
            for (const row of stage.crossings) {
                if (row.scoring) this.results.delete(row.id);
            }
            this.stageEvents.set(stage.id, id);
        }
    }

    update(entry) {
        const state = entry?.state;
        if (!this.stage || entry?.athleteId == null || subgroupId(entry) !== this.subgroup ||
            state?.courseId !== this.stage.courseId || !Number.isFinite(state.worldTime) ||
            !Number.isFinite(state.roadId) || !Number.isFinite(state.roadTime) ||
            !Number.isFinite(state.eventDistance)) return false;
        const athleteId = String(entry.athleteId);
        let rider = this.riders.get(athleteId);
        if (!rider) {
            rider = {previous: null, active: null};
            this.riders.set(athleteId, rider);
        }
        const previous = rider.previous;
        if (previous && state.worldTime <= previous.worldTime) return false;
        const current = {
            worldTime: state.worldTime, roadId: state.roadId, roadTime: state.roadTime,
            reverse: !!state.reverse, eventDistance: state.eventDistance, time: state.time,
        };
        rider.previous = current;
        if (!previous) return false;
        if (current.worldTime - previous.worldTime > 15000 || current.roadId !== previous.roadId ||
            current.reverse !== previous.reverse || current.eventDistance < previous.eventDistance ||
            (Number.isFinite(current.time) && Number.isFinite(previous.time) && current.time < previous.time)) {
            rider.active = null;
            return false;
        }
        const physical = this.stage.crossings.find(row =>
            row.roadId === current.roadId && !!row.reverse === current.reverse);
        if (!physical) return false;
        const sample = {previous, current};
        const start = crossing(previous, current, physical.roadStart, current.reverse);
        const finish = crossing(previous, current, physical.roadFinish, current.reverse);
        if (start) {
            const row = occurrence(this.stage, sample, start.time, physical);
            rider.active = row?.scoring === 'FTS' ? {id: row.id, time: start.time} : null;
        }
        if (!finish) return false;
        const row = occurrence(this.stage, sample, finish.time, physical);
        const active = rider.active;
        rider.active = null;
        if (!row?.scoring || (row.scoring === 'FTS' && active?.id !== row.id) ||
            this.results.get(row.id)?.has(athleteId)) return false;
        const elapsed = interpolate(previous, current, finish.time, 'time');
        const timeMs = row.scoring === 'FTS' ? finish.time - active.time :
            elapsed == null ? null : elapsed * 1000;
        if (!this.results.has(row.id)) this.results.set(row.id, new Map());
        this.results.get(row.id).set(athleteId, {
            athleteId, name: entry.athlete?.sanitizedFullname || `Rider ${athleteId}`, timeMs,
        });
        return true;
    }

    rankings(segmentId) {
        return [...(this.results.get(segmentId)?.values() ?? [])].sort((a, b) => {
            if (a.timeMs == null) return b.timeMs == null ? a.name.localeCompare(b.name) : 1;
            if (b.timeMs == null) return -1;
            return a.timeMs - b.timeMs || a.name.localeCompare(b.name) ||
                a.athleteId.localeCompare(b.athleteId);
        });
    }
}
