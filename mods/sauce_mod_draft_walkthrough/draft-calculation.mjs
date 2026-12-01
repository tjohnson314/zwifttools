import {MODEL} from './bike-model.mjs';
import {createBikeResolver} from './bike-setup.mjs';

const resolveBike = createBikeResolver(MODEL);

export const PHYSICS = Object.freeze({
    lengthM: 14.85,
    apexOffsetM: 1.3,
    queryOffsetM: 1.55,
    leaderSelectionMinM: 1.65,
    closeLeaderRangeM: 3.3,
    cosineThreshold: 0.96,
    curvature: 0.15,
    scale: 1.3,
});

export function headingVector(heading) {
    if (!Number.isFinite(heading)) return null;
    const radians = heading * Math.PI / 180;
    // Sauce's native XY map rotates by heading - 90 degrees to face upward.
    return {x: Math.cos(radians), y: -Math.sin(radians)};
}

export function riderName(entry) {
    return entry?.athlete?.sanitizedFullname || `Rider ${entry?.athleteId ?? '?'}`;
}

export function queryOffset(state) {
    const forward = headingVector(state?.heading);
    return forward ? {x: forward.x * PHYSICS.queryOffsetM,
        y: forward.y * PHYSICS.queryOffsetM, z: 0} : null;
}

export function pairGeometry(subject, candidate) {
    const origin = subject?.state;
    const state = candidate?.state;
    const result = {entry: candidate, status: 'unavailable', reason: '', geometry: null,
        contribution: null, rank: null, weight: null, weighted: null};
    const finish = (status, reason) => Object.assign(result, {status, reason});
    if (subject?.athleteId == null || !origin) return finish('unavailable', 'Own rider unavailable');
    if (candidate?.athleteId == null) return finish('unavailable', 'Missing athlete ID');
    if (String(subject.athleteId) === String(candidate.athleteId)) return finish('excluded', 'Self');
    if (!state) return finish('unavailable', 'Missing state');
    if (origin.courseId == null || state.courseId == null) return finish('unavailable', 'Missing course');
    if (origin.courseId !== state.courseId) return finish('excluded', 'Different course');
    if (origin.sport != null && state.sport != null && origin.sport !== state.sport) {
        return finish('excluded', 'Different sport');
    }
    if (![origin.x, origin.y, origin.z, state.x, state.y, state.z].every(Number.isFinite)) {
        return finish('unavailable', 'Missing/non-finite native XYZ');
    }
    const dx = (state.x - origin.x) / 100;
    const dy = (state.y - origin.y) / 100;
    const dz = (state.z - origin.z) / 100;
    const offset = queryOffset(origin);
    if (!offset) return finish('unavailable', 'Missing/non-finite own heading for query point');
    const queryDx = (state.x - origin.x - offset.x * 100) / 100;
    const queryDy = (state.y - origin.y - offset.y * 100) / 100;
    const distance = Math.hypot(queryDx, queryDy, dz);
    result.geometry = {dx, dy, dz, referenceDistance: Math.hypot(dx, dy, dz),
        queryDx, queryDy, distance, q: null, angleDeg: null,
        angular: null, t: 1 - distance / PHYSICS.lengthM, falloff: null};
    const geometry = result.geometry;
    geometry.falloff = (1 - PHYSICS.curvature) * geometry.t +
        PHYSICS.curvature * geometry.t ** 2;
    if (distance >= PHYSICS.lengthM) return finish('excluded', 'Outside 14.85 m distance gate');
    const forward = headingVector(state.heading);
    if (!forward) return finish('unavailable', 'Missing/non-finite candidate heading');
    const ax = queryDx + PHYSICS.apexOffsetM * forward.x;
    const ay = queryDy + PHYSICS.apexOffsetM * forward.y;
    const angularDistance = Math.hypot(ax, ay);
    if (angularDistance === 0) return finish('unavailable', 'Undefined direction to cone apex');
    geometry.q = (ax * forward.x + ay * forward.y) / angularDistance;
    geometry.angleDeg = Math.abs(Math.atan2(ax * forward.y - ay * forward.x,
        ax * forward.x + ay * forward.y)) * 180 / Math.PI;
    geometry.angular = (geometry.q - PHYSICS.cosineThreshold) / (1 - PHYSICS.cosineThreshold);
    if (geometry.q <= PHYSICS.cosineThreshold) return finish('excluded', 'Outside angular gate (q <= 0.96)');
    if (!Number.isFinite(state.speed)) return finish('unavailable', 'Missing/non-finite candidate speed');
    if (state.speed <= 8) return finish('excluded', 'Candidate speed <= 8 km/h');
    result.contribution = geometry.falloff * geometry.angular;
    return finish('included', 'Geometry eligible; other client eligibility not verified');
}

export function combineContributions(rows, boosted = false) {
    const ranked = rows.filter(row => row.status === 'included')
        .sort((a, b) => b.contribution - a.contribution);
    const terms = ranked.map((row, index) => ({
        ...row, rank: index + 1, weight: 2 ** -index, weighted: row.contribution * 2 ** -index,
    }));
    const sum = terms.reduce((total, row) => total + row.weighted, 0);
    const multiplier = boosted ? 2 : 1;
    const cap = boosted ? 1.7 : 1.5;
    const scaled = sum * PHYSICS.scale;
    const uncapped = scaled * multiplier;
    const score = Math.min(uncapped, cap);
    const savingFraction = 1 - (1 - 0.12 * score) ** 3;
    return {terms, sum, scaled, multiplier, uncapped, cap, score, savingFraction,
        aeroScenarios: [1, 1.1].map(coefficient => ({
            coefficient,
            savedVsNominal: coefficient * savingFraction,
            remainingVsNominal: coefficient * (1 - savingFraction),
            netSavingVsNominal: 1 - coefficient * (1 - savingFraction),
        }))};
}

export function calculateDraftComparison(snapshot, upgradeLevel = 5) {
    if (!snapshot.selected) return {error: 'Own geometry or active power-up mode unavailable.'};
    const subject = snapshot.subject;
    const setup = resolveBike(subject?.athlete?.equipment?.cycling, upgradeLevel);
    if (setup.error) return {error: setup.error};
    const weight = subject.athlete.weight ?? 75;
    const height = subject.athlete.height ?? 183;
    const speed = subject.state?.speed;
    if (![weight, height, speed].every(Number.isFinite) || weight <= 0 || height <= 0) {
        return {error: 'Finite speed and positive rider weight/height are required for aero watts.'};
    }
    const constants = MODEL.constants;
    const area = constants.AREA_COEFFICIENT * height ** constants.HEIGHT_EXPONENT *
        weight ** constants.WEIGHT_EXPONENT - constants.AREA_OFFSET;
    const cda = 0.5 * constants.AIR_DENSITY * area + setup.frameBias + setup.wheelBias;
    const soloAero = 0.5 * constants.AIR_DENSITY * cda * (speed / 3.6) ** 3;
    return {
        cda, soloAero, weight, height, speed, density: constants.AIR_DENSITY, label: setup.label,
        weightFallback: subject.athlete.weight == null, heightFallback: subject.athlete.height == null,
        scenarios: snapshot.selected.aeroScenarios.map(({coefficient}) => {
            const referenceAero = soloAero * coefficient;
            const predictedDraft = referenceAero * snapshot.selected.savingFraction;
            return {coefficient, referenceAero, predictedDraft,
                difference: snapshot.rawDraft == null ? null : predictedDraft - snapshot.rawDraft};
        }),
    };
}

function powerUpMode(value) {
    if (value === 'DRAFTBOOST' || value === 1) return 'van';
    const names = ['LIGHTNESS', 'BONUS_XP_LIGHT', 'BONUS_XP', 'UNDRAFTABLE', 'AERO',
        'NINJA', 'STEAMROLLER', 'ANVIL', 'COFFEE_STOP', 'BOOST', 'POWERUP_NONE'];
    if (names.includes(value) || (Number.isInteger(value) &&
        ((value >= 0 && value <= 13 && value !== 1) || value === 15))) return 'normal';
    return null;
}

export function calculateSnapshot(subject, entries) {
    const unique = new Map();
    const duplicates = [];
    for (const entry of entries) {
        const id = entry?.athleteId;
        if (id == null) {
            duplicates.push(pairGeometry(subject, entry));
            continue;
        }
        const key = String(id);
        const existing = unique.get(key);
        if (!existing) unique.set(key, entry);
        else {
            const newer = Number.isFinite(entry.state?.worldTime) &&
                (!Number.isFinite(existing.state?.worldTime) || entry.state.worldTime > existing.state.worldTime);
            const discarded = newer ? existing : entry;
            if (newer) unique.set(key, entry);
            duplicates.push({entry: discarded, status: 'excluded', reason: 'Duplicate athlete ID',
                geometry: null, contribution: null, rank: null, weight: null, weighted: null});
        }
    }
    const rows = [...unique.values()].map(entry => pairGeometry(subject, entry));
    for (const row of rows) {
        const time = row.entry?.state?.worldTime;
        row.skewMs = Number.isFinite(time) && Number.isFinite(subject?.state?.worldTime) ?
            time - subject.state.worldTime : null;
    }
    const normal = combineContributions(rows);
    const van = combineContributions(rows, true);
    const ranked = new Map(normal.terms.map(row => [String(row.entry.athleteId), row]));
    const ordered = [...normal.terms, ...rows.filter(row => !ranked.has(String(row.entry?.athleteId))),
        ...duplicates];
    const mode = powerUpMode(subject?.state?.activePowerUp);
    const subjectReady = subject?.athleteId != null && subject.state?.courseId != null &&
        (subject.state?.sport == null || subject.state.sport === 'cycling' || subject.state.sport === 0) &&
        [subject.state?.x, subject.state?.y, subject.state?.z].every(Number.isFinite) &&
        queryOffset(subject.state) != null;
    const partial = !subjectReady || [...rows, ...duplicates].some(row => row.status === 'unavailable');
    return {subject, rows: ordered, normal, van, mode, subjectReady, queryOffset: queryOffset(subject?.state),
        selected: subjectReady ? (mode === 'van' ? van : mode === 'normal' ? normal : null) : null, partial,
        rawDraft: Number.isFinite(subject?.state?.draft) ? subject.state.draft : null,
        asynchronous: rows.some(row => row.status === 'included' && row.skewMs !== 0),
        supplied: entries.length};
}

export class DraftLeaderTracker {
    constructor() {
        this.identity = null;
        this.selection = 'unknown';
    }

    update(snapshot) {
        const candidate = snapshot.subjectReady ? snapshot.normal.terms.find(row => row.contribution > 0 &&
            row.geometry.referenceDistance > PHYSICS.leaderSelectionMinM) : null;
        if (candidate) {
            this.identity = {athleteId: candidate.entry.athleteId, name: riderName(candidate.entry)};
            this.selection = 'selected';
        } else {
            this.selection = this.identity ? 'retained' : 'unknown';
        }
        return this.estimate(snapshot);
    }

    estimate(snapshot) {
        const row = this.identity ? snapshot.rows.find(value =>
            value.reason !== 'Duplicate athlete ID' &&
            String(value.entry?.athleteId) === String(this.identity.athleteId)) : null;
        const queryDistance = row?.geometry?.distance ?? null;
        const draftGate = snapshot.rawDraft == null ? null : snapshot.rawDraft > 30;
        const proximityGate = queryDistance == null ? null : queryDistance <= PHYSICS.closeLeaderRangeM;
        let active = null;
        let reason;
        if (!snapshot.subjectReady) reason = 'Own query-point inputs unavailable.';
        else if (draftGate === null) reason = 'Latest draft watts unavailable; previous client tick is not observable.';
        else if (!draftGate) {
            active = false;
            reason = 'Latest draft watts do not exceed 30 W. Other low-draft aero branches are not modeled.';
        } else if (!this.identity) {
            reason = 'No selectable leader observed yet; the initial/retained client leader is unknown, not assumed absent.';
        } else if (!row) {
            reason = 'Retaining leader identity only: not in the latest nearby feed. No stale position is reused.';
        } else if (proximityGate === null) {
            reason = 'Tracked leader or own query geometry unavailable.';
        } else {
            active = proximityGate;
            reason = proximityGate ? 'Latest draft >30 W and tracked leader is within 3.3 m of your query point.' :
                'Tracked leader is farther than 3.3 m from your query point.';
        }
        return {athleteId: this.identity?.athleteId ?? null,
            name: this.identity?.name ?? null, selection: this.selection,
            referenceDistance: row?.geometry?.referenceDistance ?? null,
            queryDistance, draftGate, proximityGate, active,
            coefficient: active === null ? null : active ? 1.1 : 1, reason};
    }
}

function newerState(incoming, previous) {
    if (!previous || incoming?.state?.courseId !== previous.state?.courseId) return incoming;
    const nextTime = incoming?.state?.worldTime;
    const previousTime = previous.state?.worldTime;
    if (Number.isFinite(previousTime) && (!Number.isFinite(nextTime) || nextTime < previousTime)) {
        return {...incoming, state: previous.state};
    }
    return incoming;
}

export class TelemetryStore {
    constructor() {
        this.self = null;
        this.nearby = [];
        this.leaders = new DraftLeaderTracker();
        this.refresh();
    }

    updateSelf(entry) {
        if (!entry || entry.athleteId == null) {
            this.self = null;
            this.nearby = [];
            this.leaders = new DraftLeaderTracker();
            this.refresh();
            return;
        }
        const sameRider = this.self && String(entry.athleteId) === String(this.self.athleteId);
        const athlete = sameRider ? {...this.self.athlete, ...entry.athlete} : entry.athlete;
        if (this.self && (String(entry.athleteId) !== String(this.self.athleteId) ||
            entry.state?.courseId !== this.self.state?.courseId)) {
            this.nearby = [];
            this.leaders = new DraftLeaderTracker();
        }
        this.self = {...newerState(entry, this.self), athlete};
        this.refresh();
    }

    updateNearby(entries) {
        const previous = new Map(this.nearby.filter(entry => entry?.athleteId != null)
            .map(entry => [String(entry.athleteId), entry]));
        this.nearby = entries.map(entry => newerState(entry, previous.get(String(entry?.athleteId))));
        for (const entry of this.nearby) {
            if (this.self && entry?.athleteId != null &&
                String(entry.athleteId) === String(this.self.athleteId) &&
                entry.state?.courseId === this.self.state?.courseId) {
                const athlete = {...this.self.athlete, ...entry.athlete};
                this.self = {...newerState(entry, this.self), athlete};
            }
        }
        this.refresh();
    }

    refresh() {
        const snapshot = calculateSnapshot(this.self, this.nearby);
        this.current = {...snapshot, leader: this.leaders.update(snapshot)};
    }

    snapshot() {
        return this.current;
    }
}
