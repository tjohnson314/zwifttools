const POWERUPS = new Map([
    [0, 'Feather'], [1, 'Draft (Van)'], [2, 'Small XP'], [3, 'Large XP'],
    [4, 'Burrito'], [5, 'Aero'], [6, 'Ghost'], [7, 'Steamroller'], [8, 'Anvil'],
    [9, 'Coffee Stop'], [10, 'Speed Boost'], [15, 'None'],
]);

function powerup(value) {
    const name = /^-?\d+$/.test(String(value)) ? POWERUPS.get(Number(value)) : undefined;
    return `${name ?? 'Unknown powerup'} (ID ${value})`;
}

function pairs(value) {
    const parts = String(value).replace(/^["\u201c]|["\u201d]$/g, '').split(',').map(x => x.trim());
    if (parts.length % 2 || parts.some(x => !x || !Number.isFinite(Number(x)))) return null;
    return Array.from({length: parts.length / 2}, (_, i) => parts.slice(i * 2, i * 2 + 2));
}

function tags(metadata) {
    const raw = metadata.tags ?? metadata._tags?.split(';') ?? [];
    return Object.fromEntries(raw.filter(tag => tag.includes('=')).map(tag => {
        const at = tag.indexOf('=');
        return [tag.slice(0, at).toLowerCase(), tag.slice(at + 1)];
    }));
}

export function effectiveTags(event, subgroup) {
    return subgroup.allTagsObject ?? {...tags(event), ...tags(subgroup)};
}

export function archAward(config, arch, disabled = false) {
    if (disabled) return 'Powerups disabled (NO_POWERUPS)';
    if (arch.distance_m === 0) return 'No arch award at spawn';
    const id = arch.arch_id ?? 0;
    if (config.arch_powerup != null) {
        const overrides = pairs(config.arch_powerup);
        if (!overrides) return `Unknown award: unrecognized arch_powerup=${config.arch_powerup}`;
        const matches = overrides.filter(([key]) => Number(key) === id);
        if (matches.length) return matches.map(([, value]) => powerup(value)).join(' / ');
    }
    if (config.powerup_percent != null) {
        const distribution = pairs(config.powerup_percent);
        if (!distribution) return `Unknown award: unrecognized powerup_percent=${config.powerup_percent}`;
        return 'Random: ' + distribution.map(([value, percent]) => `${powerup(value)}: ${percent}%`).join(', ');
    }
    return 'Random: Feather, Aero, or Draft';
}

export function buildSchedule(event, subgroup, catalog) {
    const value = key => subgroup[key] ?? event[key];
    const routeId = Number(value('routeId'));
    const mapId = value('mapId');
    const key = `${mapId}:${routeId < 0 ? routeId + 2 ** 32 : routeId}`;
    const route = catalog.routes[key];
    if (!route) throw new Error(`Route ${key} is not in the bundled catalog.`);
    if (!(route.lapLength > 0)) throw new Error('Route has no positive lap distance.');
    const config = effectiveTags(event, subgroup);
    const disabled = [...(event.rulesSet || []), ...(subgroup.rulesSet || [])].includes('NO_POWERUPS');
    const warnings = [];
    const distance = value('distanceInMeters');
    const duration = value('durationInSeconds');
    const configuredLaps = value('laps');
    if (configuredLaps != null && (!Number.isInteger(configuredLaps) || configuredLaps < 0)) {
        throw new Error(`Invalid lap count: ${configuredLaps}`);
    }
    const timed = duration > 0;
    const laps = timed ? 1 : distance > 0 ?
        Math.max(1, Math.ceil((distance - route.offset) / route.lapLength)) : configuredLaps || 1;
    const end = !timed && distance > 0 ? distance : route.offset + route.lapLength * laps;
    if (timed) warnings.push('Timed event: showing the first circuit only; finish distance is unknown.');
    if (route.arches == null) warnings.push('Arch crossings are unavailable for this route.');
    const rows = [{
        distance: 0, lap: 0, kind: 'start', name: 'Race start',
        detail: disabled ? 'Powerups disabled (NO_POWERUPS)' : config.starting_powerup == null ?
            'No starting powerup configured' : powerup(String(config.starting_powerup).replace(/^"|"$/g, '')),
    }];
    const seenArches = [];
    for (let lap = 0; lap < laps; lap++) {
        const shift = lap * route.lapLength;
        for (const segment of route.segments) {
            if (lap && segment.start < route.offset) continue;
            const label = segment.start < route.offset ? 'Lead-in' : `Lap ${lap + 1}`;
            for (const [kind, at] of [['start', segment.start], ['finish', segment.end]]) {
                const atDistance = at + shift;
                if (atDistance <= end) rows.push({
                    distance: atDistance, lap: lap + 1, kind: 'segment',
                    name: `${segment.name} ${kind}`, detail: label,
                });
            }
        }
        for (const arch of route.arches || []) {
            if (lap && arch.leg !== 'route') continue;
            const atDistance = arch.distance_m + shift;
            if (atDistance > end) continue;
            if (seenArches.some(previous => previous.lap !== lap &&
                previous.arch.entity_name === arch.entity_name && previous.arch.arch_id === arch.arch_id &&
                previous.arch.road_id === arch.road_id && previous.arch.direction === arch.direction &&
                Math.abs(previous.distance - atDistance) < 0.1)) continue;
            seenArches.push({arch, lap, distance: atDistance});
            const notes = [];
            if (!arch.enabled || !arch.gives_powerup) {
                notes.push('Native award disabled here; whether this event enables it is uncertain.');
            }
            rows.push({
                distance: atDistance, lap: lap + 1, kind: 'powerup', name: arch.name,
                detail: archAward(config, {...arch, distance_m: atDistance}, disabled),
                warning: notes.join(' '),
            });
        }
    }
    for (const row of rows.filter(row => row.kind === 'powerup')) {
        if (rows.some(other => other !== row && other.kind === 'powerup' &&
            Math.abs(other.distance - row.distance) < 0.1)) {
            row.warning += ' Overlapping arches: award precedence is unknown.';
        }
    }
    if (!timed) rows.push({distance: end, kind: 'finish', name: 'Race finish', detail: ''});
    rows.sort((a, b) => a.distance - b.distance);
    return {name: event.name || subgroup.name || 'Current event', route: route.name, rows, warnings};
}

export function subgroupId(entry) {
    return entry?.eventSubgroupId ?? entry?.state?.eventSubgroupId ?? null;
}

export class ScheduleLoader {
    constructor(rpc, loadCatalog, onChange) {
        this.rpc = rpc;
        this.loadCatalog = loadCatalog;
        this.onChange = onChange;
        this.id = null;
        this.generation = 0;
    }

    async update(entry, retry = false) {
        const id = subgroupId(entry);
        if (id === this.id && !retry) return;
        this.id = id;
        const generation = ++this.generation;
        this.onChange({status: id ? 'Loading event metadata...' : 'Join a race to see its schedule.'});
        if (!id) return;
        try {
            const subgroup = await this.rpc.getEventSubgroup(id);
            if (!subgroup?.eventId) throw new Error('Current event subgroup metadata is unavailable.');
            const [event, catalog] = await Promise.all([
                this.rpc.getEvent(subgroup.eventId), this.loadCatalog(),
            ]);
            if (!event) throw new Error('Current event metadata is unavailable.');
            const schedule = buildSchedule(event, subgroup, catalog);
            if (generation === this.generation) this.onChange({schedule});
        } catch (error) {
            if (generation !== this.generation) return;
            console.error('Race schedule lookup failed:', error);
            this.onChange({error: `Schedule unavailable: ${error.message || error}. Use Refresh to retry.`});
        }
    }
}
