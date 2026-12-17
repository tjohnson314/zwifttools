const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const directory = path.join(__dirname, '..', 'mods', 'sauce_mod_segment_times');
const apiPromise = import('../mods/sauce_mod_segment_times/event-segments.mjs');
const asModule = source => `data:text/javascript;base64,${Buffer.from(source).toString('base64')}`;

function fixture(scale = 1) {
    const sections = [];
    const manifest = [];
    const checkpointSectionMap = new Map();
    function section(roadId, reverse, start, end, from, to, leadin, checkpoints) {
        const distance = (to - from) * scale;
        const value = {
            courseId: 13, roadId, reverse, start, end, leadin, weld: false,
            from: from * scale, to: to * scale, distance,
            blockOffsetDistance: (from - (leadin ? 0 : 1000)) * scale,
            roadCurvePath: {
                distanceAtRoadPercent: percent => (percent - start) / (end - start) * distance * 100,
            },
        };
        sections.push(value);
        manifest.push({roadId, reverse, start, end, leadin, checkpoints});
        if (checkpoints) {
            for (let index = checkpoints[0]; index <= checkpoints[1]; index++) {
                checkpointSectionMap.set(index, value);
            }
        }
    }
    section(18, false, 0.1, 0.6, 0, 1000, true);
    section(18, false, 0.6, 1, 1000, 1800, false, [1, 10]);
    section(21, true, 0, 1, 1800, 2800, false, [11, 20]);
    section(18, false, 0, 0.6, 2800, 4000, false, [21, 30]);
    const route = {
        id: 12345, name: 'Test Circuit', courseId: 13, supportedLaps: true,
        sections, manifest,
        meta: {leadinDistance: 1000 * scale, lapDistance: 3000 * scale, weldDistance: 0, checkpointSectionMap},
        segments: [
            {id: '9007199254740993000', offset: -200 * scale, distance: 200 * scale, leadinOnly: true},
            {id: '2', offset: 200 * scale, distance: 200 * scale},
            {id: '3', offset: 300 * scale, distance: 200 * scale},
            {id: '4', offset: 1000 * scale, distance: 200 * scale},
            {id: '9007199254740993000', offset: 2800 * scale, distance: 200 * scale},
            {id: '5', offset: 0, distance: 3000 * scale},
        ],
    };
    const segments = [
        {id: '9007199254740993000', name: 'Banner Sprint', roadId: 18, roadStart: 0.5, roadFinish: 0.6},
        {id: '2', name: 'Short Sprint', roadId: 18, roadStart: 0.7, roadFinish: 0.8},
        {id: '3', name: 'Overlapping Sprint', roadId: 18, roadStart: 0.75, roadFinish: 0.85},
        {id: '4', name: 'Reverse Sprint', roadId: 21, reverse: true, roadStart: 0.8, roadFinish: 0.6},
        {id: '5', name: 'Circuit', roadId: 18, loop: true, roadFinish: 0.6},
    ];
    return {route, segments, subgroup: {id: 100, eventId: 1000, routeId: route.id, laps: 2, name: 'Test Race'}};
}

async function eventFixture() {
    const api = await apiPromise;
    const data = fixture();
    return {...api, ...data, event: api.buildEventRoute(data.route, data.segments, data.subgroup)};
}

function rowFor(event, segmentId, lap = 0) {
    return event.crossings.find(row => row.segmentId === String(segmentId) && row.lap === lap);
}

function stateAt(event, position) {
    const route = event.route;
    const laps = position < route.meta.leadinDistance ? 0 :
        Math.floor((position - route.meta.leadinDistance) / event.lapLength);
    const local = position - laps * event.lapLength;
    const section = route.sections.find(section => local >= section.from - 1e-8 && local < section.to - 1e-8);
    assert.ok(section, `Unmapped fixture position: ${position}`);
    const fraction = (local - section.from) / section.distance;
    const percent = section.reverse ? section.end - fraction * (section.end - section.start) :
        section.start + fraction * (section.end - section.start);
    const index = route.sections.indexOf(section);
    return {
        courseId: event.courseId, routeId: event.routeId, eventSubgroupId: Number(event.subgroup),
        laps, routeCheckpointIndex: route.manifest[index].checkpoints?.[0] || 0,
        roadId: section.roadId, reverse: section.reverse, roadTime: 5000 + percent * 1e6,
        eventDistance: position,
    };
}

function sample(event, row, id, worldTime, fraction, clock = worldTime / 1000) {
    return {
        athleteId: id, athlete: {sanitizedFullname: `Rider ${id}`},
        state: {...stateAt(event, row.start + fraction * (row.end - row.start)), worldTime, time: clock},
    };
}

function traverse(tracker, row, id, startTime, duration, clockOffset = 0) {
    tracker.update(sample(tracker.event, row, id, startTime, -0.1, startTime / 1000 + clockOffset));
    tracker.update(sample(tracker.event, row, id, startTime + duration, 1.1,
        (startTime + duration) / 1000 + clockOffset));
}

function close(actual, expected) {
    assert.ok(Math.abs(actual - expected) < 1e-5, `${actual} != ${expected}`);
}

test('discovers arbitrary event route segments, preserving large IDs, lead-ins and separate laps', async () => {
    const {event} = await eventFixture();
    assert.equal(event.crossings.length, 11);
    assert.equal(rowFor(event, '9007199254740993000').label, 'Lead-in');
    assert.equal(rowFor(event, '9007199254740993000', 2).label, 'Lap 2');
    assert.ok(event.crossings.every(row => row.scoring === null));
    assert.deepEqual(event.warnings, []);
    assert.equal(rowFor(event, '4', 1).reverse, true);
    close(rowFor(event, '2', 2).start, 4200);
    close(rowFor(event, '5', 1).end, 4000);
});

test('configures each crossing independently, including Neither, and rejects corrupt choices', async () => {
    const {event, applyScoring} = await eventFixture();
    const lead = rowFor(event, '9007199254740993000');
    const lap1 = rowFor(event, '9007199254740993000', 1);
    const lap2 = rowFor(event, '9007199254740993000', 2);
    applyScoring(event, {[lead.id]: 'FTS', [lap1.id]: 'FAL', [lap2.id]: 'none'});
    assert.equal(lead.scoring, 'FTS');
    assert.equal(lap1.scoring, 'FAL');
    assert.equal(lap2.scoring, null);
    assert.throws(() => applyScoring(event, {[lead.id]: 'FAST'}), /Invalid event scoring/);
});

test('FTS interpolates both boundaries, inserts late fast riders in order, and deduplicates updates', async () => {
    const {event, applyScoring, EventSegmentTracker} = await eventFixture();
    const row = rowFor(event, '9007199254740993000');
    applyScoring(event, {[row.id]: 'FTS'});
    const tracker = new EventSegmentTracker();
    tracker.setEvent(event);
    for (const [id, start, duration] of [[1, 100000, 12000], [2, 200000, 6000], [3, 300000, 9000]]) {
        traverse(tracker, row, id, start, duration);
    }
    assert.deepEqual(tracker.rankings(row.id).map(result => result.athleteId), ['2', '3', '1']);
    close(tracker.rankings(row.id)[1].timeMs, 7500);
    assert.equal(tracker.update(sample(event, row, 3, 309000, 1.1)), false);
    assert.equal(tracker.rankings(row.id).length, 3);
});

test('FAL uses each rider elapsed clock, accepts a finish without a start and leaves missing clocks unranked', async () => {
    const {event, applyScoring, EventSegmentTracker} = await eventFixture();
    const row = rowFor(event, '4', 1);
    applyScoring(event, {[row.id]: 'FAL'});
    const tracker = new EventSegmentTracker();
    tracker.setEvent(event);
    traverse(tracker, row, 'first-across', 1000000, 12000, -300);
    traverse(tracker, row, 'later-faster', 1100000, 12000, -500);
    tracker.update(sample(event, row, 'no-clock', 1200000, 0.5, null));
    tracker.update(sample(event, row, 'no-clock', 1210000, 1.5, null));
    const ranked = tracker.rankings(row.id);
    assert.deepEqual(ranked.map(result => result.athleteId), ['later-faster', 'first-across', 'no-clock']);
    close(ranked[0].timeMs, 611000);
    close(ranked[1].timeMs, 711000);
    assert.equal(ranked[2].timeMs, null);
});

test('overlapping segments on the same road are both timed and modes can change after observation', async () => {
    const {event, applyScoring, EventSegmentTracker} = await eventFixture();
    const row = rowFor(event, '2', 1);
    const overlap = rowFor(event, '3', 1);
    const tracker = new EventSegmentTracker();
    tracker.setEvent(event);
    tracker.update(sample(event, row, 1, 100000, -0.1));
    tracker.update(sample(event, row, 1, 112000, 1.6));
    assert.deepEqual(tracker.rankings(row.id), []);
    applyScoring(event, {[row.id]: 'FTS', [overlap.id]: 'FTS'});
    close(tracker.rankings(row.id)[0].timeMs, 12000 / 1.7);
    close(tracker.rankings(overlap.id)[0].timeMs, 12000 / 1.7);
    applyScoring(event, {[row.id]: 'FAL'});
    assert.ok(tracker.rankings(row.id)[0].timeMs > 100000);
    assert.deepEqual(tracker.rankings(overlap.id), []);
});

test('countdown chooses the nearest scoring boundary rather than hiding a loop start or an upcoming sprint', async () => {
    const {event, applyScoring, nextScoredSegment} = await eventFixture();
    const loop = rowFor(event, '5', 1);
    const sprint = rowFor(event, '2', 1);
    applyScoring(event, {[loop.id]: 'FTS', [sprint.id]: 'FAL'});
    const before = nextScoredSegment(event, 900);
    assert.equal(before.segment.id, loop.id);
    assert.equal(before.target, 'segment start');
    close(before.distance, 100);
    const upcoming = nextScoredSegment(event, 1100);
    assert.equal(upcoming.segment.id, sprint.id);
    assert.equal(upcoming.target, 'segment start');
    close(upcoming.distance, 100);
    assert.equal(nextScoredSegment(event, 1250).segment.id, sprint.id);
    assert.equal(nextScoredSegment(event, 1250).target, 'finish banner');
    assert.equal(nextScoredSegment(event, 1500).segment.id, loop.id);
});

test('loop timing survives intermediate road/direction changes and assigns the finish to the correct lap', async () => {
    const {event, applyScoring, EventSegmentTracker} = await eventFixture();
    const row = rowFor(event, '5', 1);
    applyScoring(event, {[row.id]: 'FTS'});
    const tracker = new EventSegmentTracker();
    tracker.setEvent(event);
    for (const [position, worldTime] of [
        [980, 100000], [1020, 102000], [1600, 106000], [2100, 110000],
        [3200, 114000], [3980, 118000], [4020, 120000],
    ]) {
        tracker.update({athleteId: 1, state: {...stateAt(event, position), worldTime, time: worldTime / 1000}});
    }
    close(tracker.rankings(row.id)[0].timeMs, 18000);
});

test('loop lines just beyond a lap seam use repeated live geometry, including a start before the pen', async () => {
    const {route, segments, subgroup, buildEventRoute} = await eventFixture();
    const shifted = segments.map(segment => segment.id === '5' ? {...segment, roadFinish: 0.65} : segment);
    const moved = {...route, segments: route.segments.map(passage =>
        passage.id === '5' ? {...passage, offset: 100} : passage)};
    const repeated = buildEventRoute(moved, shifted, subgroup);
    close(rowFor(repeated, '5', 1).start, 1100);
    close(rowFor(repeated, '5', 1).end, 4100);
    const beforePen = {...route, segments: route.segments.map(passage =>
        passage.id === '5' ? {...passage, offset: -3000} : passage)};
    const earlier = buildEventRoute(beforePen, segments, subgroup);
    close(rowFor(earlier, '5', 1).start, -2000);
    close(rowFor(earlier, '5', 1).end, 1000);
});

test('road position and scored times ignore missing, reset or shifted eventDistance and lateral steering', async () => {
    const {event, applyScoring, routePosition, nextScoredSegment, EventSegmentTracker} = await eventFixture();
    for (const row of event.crossings.filter(row => !row.loop)) {
        applyScoring(event, {[row.id]: 'FTS'});
        for (const offset of [undefined, -500, 500, 20000]) {
            const tracker = new EventSegmentTracker();
            tracker.setEvent(event);
            for (const [time, fraction] of [[100000, -0.1], [112000, 1.1]]) {
                const rider = sample(event, row, 1, time, fraction);
                rider.state.eventDistance = offset == null ? undefined : offset + (time === 100000 ? 100 : 0);
                rider.state.roadPosition = time === 100000 ? -10000 : 10000;
                tracker.update(rider);
            }
            close(tracker.rankings(row.id)[0].timeMs, 10000);
        }
        const start = sample(event, row, 1, 100000, 0).state;
        close(routePosition(event, start), row.start);
        const before = routePosition(event, sample(event, row, 1, 90000, -0.1).state);
        const upcoming = nextScoredSegment(event, before);
        assert.equal(upcoming.target, 'segment start');
        close(upcoming.distance, row.start - before);
        assert.equal(nextScoredSegment(event, row.start + 1).inSegment, true);
    }
});

test('checkpoint/lap context disambiguates passages and unknown positions never receive guessed scores', async () => {
    const {event, applyScoring, routePosition, EventSegmentTracker} = await eventFixture();
    const lead = rowFor(event, '9007199254740993000');
    const lap2 = rowFor(event, '9007199254740993000', 2);
    const state = sample(event, lap2, 1, 100000, 0.5).state;
    close(routePosition(event, state) - routePosition(event, {...state, laps: 0, routeCheckpointIndex: 0}), 6000);
    for (const change of [
        {routeCheckpointIndex: undefined}, {laps: undefined}, {roadId: 9999},
        {reverse: true}, {courseId: 1}, {routeId: 1234}, {roadTime: NaN},
    ]) {
        assert.equal(routePosition(event, {...state, ...change}), null);
    }
    applyScoring(event, {[lead.id]: 'FTS'});
    for (const change of [
        {worldTime: 130000}, {roadId: 9999}, {reverse: true},
        {routeCheckpointIndex: undefined}, {time: 0},
    ]) {
        const tracker = new EventSegmentTracker();
        tracker.setEvent(event);
        tracker.update(sample(event, lead, 1, 100000, -0.1));
        tracker.update(sample(event, lead, 1, 102000, 0.1));
        const interrupted = sample(event, lead, 1, 104000, 0.5);
        Object.assign(interrupted.state, change);
        tracker.update(interrupted);
        tracker.update(sample(event, lead, 1, interrupted.state.worldTime + 2000, 0.8));
        tracker.update(sample(event, lead, 1, interrupted.state.worldTime + 4000, 1.1));
        assert.deepEqual(tracker.rankings(lead.id), []);
    }
    const tracker = new EventSegmentTracker();
    tracker.setEvent(event);
    for (const [time, fraction] of [[100000, -0.1], [112000, 1.1]]) {
        const foreign = sample(event, lead, 2, time, fraction);
        foreign.state.eventSubgroupId = 200;
        tracker.update(foreign);
    }
    assert.deepEqual(tracker.rankings(lead.id), []);
});

test('live curve changes move targets and rider progress together, with checkpoint lag allowed at joins', async () => {
    const {event, buildEventRoute, routePosition} = await eventFixture();
    const scaled = fixture(1.25);
    const other = buildEventRoute(scaled.route, scaled.segments, scaled.subgroup);
    for (const [index, row] of event.crossings.entries()) {
        close(other.crossings[index].start, row.start * 1.25);
        close(other.crossings[index].end, row.end * 1.25);
        const atStart = sample(event, row, 1, 100000, 0).state;
        close(routePosition(other, atStart), row.start * 1.25);
    }
    const state = stateAt(event, 1020);
    close(routePosition(event, {...state, routeCheckpointIndex: 0}), 1020);
});

test('event results are isolated, survive refresh/rejoining, and do not leak into another event on the same route', async () => {
    const {event, route, segments, subgroup, buildEventRoute, applyScoring, EventSegmentTracker} = await eventFixture();
    const row = rowFor(event, '9007199254740993000');
    applyScoring(event, {[row.id]: 'FTS'});
    const tracker = new EventSegmentTracker();
    tracker.setEvent(event);
    traverse(tracker, row, 1, 100000, 12000);
    const other = buildEventRoute(route, segments, {...subgroup, id: 200});
    applyScoring(other, {[row.id]: 'FTS'});
    tracker.setEvent(other);
    assert.deepEqual(tracker.rankings(row.id), []);
    tracker.setEvent(null);
    tracker.setEvent(event);
    assert.equal(tracker.rankings(row.id).length, 1);
});

test('uses parent event format when needed, lists partial distance events, and warns about unknown/timed finishes', async () => {
    const {route, segments, subgroup, buildEventRoute} = await eventFixture();
    const partial = buildEventRoute(route, segments, {...subgroup, laps: 0, distanceInMeters: 2500});
    assert.equal(partial.crossings.length, 4);
    const inherited = buildEventRoute(route, segments, {...subgroup, laps: undefined}, {laps: 3, name: 'Parent Event'});
    assert.equal(inherited.crossings.length, 16);
    assert.equal(inherited.name, 'Parent Event');
    const timed = buildEventRoute(route, segments, {...subgroup, durationInSeconds: 1800});
    assert.match(timed.warnings.join(' '), /Timed event.*first route circuit/);
    const unknown = buildEventRoute(route, segments, {...subgroup, laps: undefined});
    assert.match(unknown.warnings.join(' '), /lap count unavailable/);
});

test('missing/incompatible geometry or segment data fails explicitly', async () => {
    const {route, segments, subgroup, buildEventRoute} = await eventFixture();
    assert.throws(() => buildEventRoute(undefined, segments, subgroup), /geometry or segment catalog unavailable/);
    assert.throws(() => buildEventRoute(route, [], subgroup), /segment metadata unavailable/);
    assert.throws(() => buildEventRoute(route, segments, {...subgroup, laps: -1}), /Invalid event lap count/);
    const missingBoundary = segments.map(segment => ({...segment, roadId: 9999}));
    assert.throws(() => buildEventRoute(route, missingBoundary, subgroup), /Cannot locate.*timing boundary/);
});

test('segments joined after their start remain available for FAL without inventing FTS times or start distances', async () => {
    const {route, segments, subgroup, buildEventRoute, applyScoring, nextScoredSegment, EventSegmentTracker} = await eventFixture();
    const event = buildEventRoute(route, segments.map(segment =>
        segment.id === '2' ? {...segment, roadStart: 0.59} : segment), subgroup);
    const row = rowFor(event, '2', 1);
    assert.equal(row.start, null);
    assert.match(event.warnings.join(' '), /segment starts are outside/);
    applyScoring(event, {[row.id]: 'FAL'});
    const upcoming = nextScoredSegment(event, 1300);
    assert.equal(upcoming.startUnavailable, true);
    assert.equal(upcoming.inSegment, false);
    assert.equal(upcoming.target, 'finish banner');
    close(upcoming.distance, 100);
    const tracker = new EventSegmentTracker();
    tracker.setEvent(event);
    for (const [position, worldTime] of [[1380, 100000], [1420, 101000]]) {
        tracker.update({athleteId: 1, state: {...stateAt(event, position), worldTime, time: worldTime / 1000}});
    }
    close(tracker.rankings(row.id)[0].timeMs, 100500);
    applyScoring(event, {[row.id]: 'FTS'});
    assert.deepEqual(tracker.rankings(row.id), []);
});

test('bundled roster matches every Zwift ID and preserves multiple team assignments', () => {
    const source = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'dirt_s14_roster.json')));
    const bundled = JSON.parse(fs.readFileSync(path.join(directory, 'dirt-roster.json')));
    const expected = {};
    for (const team of source.teams) {
        for (const rider of team.riders) {
            if (rider.zwift_id == null) continue;
            const teams = expected[String(rider.zwift_id)] ??= [];
            if (!teams.includes(team.name)) teams.push(team.name);
        }
    }
    assert.deepEqual(bundled.teamsByZwiftId, expected);
    assert.equal(bundled.fetchedAt, source.fetched_at);
});

let harnessId = 0;
async function overlayHarness(options = {}) {
    const {event, route, segments, subgroup} = await eventFixture();
    class Element {
        constructor() {
            this.children = [];
            this.textContent = '';
            this.value = '';
            this.listeners = {};
            this.classList = {toggle() {}};
        }
        appendChild(child) { this.children.push(child); }
        replaceChildren() { this.children = []; this.value = ''; }
        addEventListener(event, callback) { this.listeners[event] = callback; }
        setAttribute() {}
    }
    const elements = Object.fromEntries([
        'segment', 'results', 'status', 'next-segment', 'countdown', 'timing', 'roster-status', 'refresh',
        'event-name', 'notice', 'crossings',
    ].map(id => [id, new Element()]));
    const subscriptions = {};
    const listeners = [];
    const data = {};
    const store = {
        get(key, defaultValue) {
            if (!(key in data) && defaultValue !== undefined) store.set(key, defaultValue);
            return data[key];
        },
        set(key, value) {
            data[key] = structuredClone(value);
            for (const listener of listeners) listener({data: {key, value}});
        },
        addEventListener(name, callback) {
            assert.equal(name, 'set');
            listeners.push(callback);
        },
    };
    const previous = {document: globalThis.document, fetch: globalThis.fetch, error: console.error};
    const errors = [];
    console.error = (...args) => errors.push(args);
    globalThis.document = {getElementById: id => elements[id], createElement: () => new Element()};
    globalThis.fetch = async () => ({
        ok: true, json: async () => ({
            season: 14, fetchedAt: '2026-11-25', teamsByZwiftId: {'1': ['Team <One>'], '3': ['Team A', 'Team B']},
        }),
    });
    const subgroups = new Map([[100, subgroup], [200, {...subgroup, id: 200}]]);
    globalThis.__eventTest = {
        enableSentry() {}, initInteractionListeners() {}, settingsStore: store,
        subscribe: (event, callback) => { subscriptions[event] = callback; },
        getRoute: options.getRoute || (async id => { assert.equal(id, route.id); return route; }),
        rpc: {
            getEventSubgroup: async id => { assert.equal(typeof id, 'number'); return subgroups.get(id); },
            getCourseSegments: async id => { assert.equal(id, 13); return segments; },
        },
    };
    const common = asModule(`export const {enableSentry, initInteractionListeners, settingsStore, subscribe, getRoute, rpc}
        = globalThis.__eventTest; // ${harnessId++}`);
    const load = filename => import(asModule(fs.readFileSync(path.join(directory, filename), 'utf8')
        .replace("'/pages/src/common.mjs'", `'${common}'`)
        .replace("'./tracker.mjs'", `'${pathToFileURL(path.join(directory, 'tracker.mjs')).href}'`)
        .replace("'./event-segments.mjs'", `'${pathToFileURL(path.join(directory, 'event-segments.mjs')).href}'`)));
    const dispose = () => {
        globalThis.document = previous.document;
        globalThis.fetch = previous.fetch;
        console.error = previous.error;
        delete globalThis.__eventTest;
    };
    try {
        (await load('event-window.mjs')).main();
        (await load('event-settings.mjs')).settingsMain();
        return {event, elements, subscriptions, store, data, errors, dispose};
    } catch (error) {
        dispose();
        throw error;
    }
}

const tick = () => new Promise(resolve => setImmediate(resolve));

test('pen discovery, settings-window choices, sorted Name/Team/Time tables and per-event persistence work together', async () => {
    const h = await overlayHarness();
    const {event, elements, subscriptions, store, data} = h;
    try {
        const lead = rowFor(event, '9007199254740993000');
        const pen = sample(event, lead, 1, 90000, -0.5, 0);
        subscriptions['athlete/self'](pen);
        await tick();
        assert.equal(data.eventContext.routeName, 'Test Circuit');
        assert.equal(elements.status.hidden, true);
        assert.equal(elements.status.textContent, '');
        assert.equal(elements['roster-status'].hidden, true);
        assert.equal(elements['roster-status'].textContent, '');
        assert.match(elements.countdown.textContent, /Choose FTS or FAL in Settings/);
        assert.equal(elements.crossings.children.length, 11);
        const distanceRange = row => {
            const index = data.eventContext.crossings.findIndex(crossing => crossing.id === row.id);
            return elements.crossings.children[index].children[0].children[0]?.textContent;
        };
        assert.equal(distanceRange(lead), '0.80 km - 1.00 km');
        assert.equal(distanceRange(rowFor(event, '9007199254740993000', 1)), '3.80 km - 4.00 km');
        assert.equal(distanceRange(rowFor(event, '9007199254740993000', 2)), '6.80 km - 7.00 km');
        assert.match(elements.notice.textContent, /including the lead-in/);
        function choose(row, mode) {
            const index = data.eventContext.crossings.findIndex(crossing => crossing.id === row.id);
            const select = elements.crossings.children[index].children[1];
            select.value = mode;
            select.listeners.change();
        }
        choose(lead, 'FTS');
        choose(rowFor(event, '9007199254740993000', 1), 'FAL');
        choose(rowFor(event, '9007199254740993000', 2), 'FTS');
        assert.equal(elements.segment.children.length, 3);
        assert.equal(data.eventScoring[event.key][lead.id], 'FTS');
        assert.match(elements.countdown.textContent, /m to segment start$/);
        for (const [id, start, duration] of [[1, 100000, 12000], [2, 200000, 6000], [3, 300000, 9000]]) {
            for (const [time, fraction] of [[start, -0.1], [start + duration, 1.1]]) {
                const rider = sample(event, lead, id, time, fraction);
                if (id === 1) rider.athlete.sanitizedFullname = '<Rider>';
                if (id === 1) subscriptions['athlete/self'](rider);
                else subscriptions.nearby([rider]);
            }
        }
        const cells = () => elements.results.children.map(tr => tr.children.map(td => td.textContent));
        assert.deepEqual(cells(), [
            ['Rider 2', 'Not in roster', '5.00 s'],
            ['Rider 3', 'Team A / Team B', '7.50 s'],
            ['<Rider>', 'Team <One>', '10.00 s'],
        ]);
        choose(lead, 'FAL');
        assert.deepEqual(cells().map(row => row[0]), ['<Rider>', 'Rider 2', 'Rider 3']);
        choose(lead, 'FTS');
        const lap1 = rowFor(event, '9007199254740993000', 1);
        subscriptions['athlete/self'](sample(event, lap1, 1, 400000, 0.5));
        assert.match(elements.countdown.textContent, /^In segment .* m to finish banner$/);
        const unknown = sample(event, lap1, 1, 401000, 0.6);
        delete unknown.state.routeCheckpointIndex;
        subscriptions['athlete/self'](unknown);
        assert.match(elements.countdown.textContent, /Distance unavailable/);
        elements.refresh.listeners.click();
        await tick();
        assert.equal(elements.segment.children.length, 3);
        assert.equal(cells().length, 3);
        const other = sample(event, lead, 1, 500000, -0.5, 0);
        other.state.eventSubgroupId = 200;
        subscriptions['athlete/self'](other);
        await tick();
        assert.equal(data.eventContext.key, '200:12345');
        assert.equal(elements.segment.children.length, 0);
        assert.equal(data.eventScoring['200:12345'], undefined);
        subscriptions['athlete/self'](sample(event, lead, 1, 600000, -0.5, 0));
        await tick();
        assert.equal(elements.segment.children.length, 3);
        assert.equal(cells().length, 3);
        assert.deepEqual(h.errors, []);
        assert.equal(store.get('eventScoring')[event.key][lead.id], 'FTS');
        const exited = sample(event, lead, 1, 700000, -0.5);
        exited.state.eventSubgroupId = 0;
        subscriptions['athlete/self'](exited);
        await tick();
        assert.equal(elements.segment.children.length, 3);
        assert.equal(cells().length, 3);
        assert.match(elements['next-segment'].textContent, /Event ended or left/);
        subscriptions.nearby([sample(event, lead, 4, 800000, -0.1), sample(event, lead, 4, 812000, 1.1)]);
        assert.equal(cells().length, 3);
    } finally {
        h.dispose();
    }
});

test('settings distance ranges preserve zero and negative endpoints and explicitly show unavailable geometry', async () => {
    const h = await overlayHarness();
    try {
        h.store.set('eventContext', {
            key: 'distance-test', name: 'Distance Test', routeName: 'Test Route', warnings: [],
            crossings: [
                {id: 'zero', name: 'Start Line', label: 'Lap 1', start: 0, end: 200, startAvailable: true},
                {id: 'negative', name: 'Earlier Start', label: 'Lead-in', start: -1250, end: -1000, startAvailable: true},
                {id: 'zero-finish', name: 'Finish Line', label: 'Lead-in', start: -200, end: 0, startAvailable: true},
                {id: 'missing', name: 'Partial Segment', label: 'Lap 1', start: null, end: 1400, startAvailable: false},
                {id: 'missing-finish', name: 'Partial Finish', label: 'Lap 1', start: 1200, end: null, startAvailable: true},
                {id: 'legacy', name: 'Old Context', label: 'Lap 1', startAvailable: true},
            ],
        });
        const distances = () => h.elements.crossings.children.map(row => row.children[0].children[0]?.textContent);
        const expected = [
            '0.00 km - 0.20 km', '-1.25 km - -1.00 km', '-0.20 km - 0.00 km',
            'Start unavailable - 1.40 km', '1.20 km - Finish unavailable',
            'Start unavailable - Finish unavailable',
        ];
        assert.deepEqual(distances(), expected);
        const choice = h.elements.crossings.children[0].children[1];
        choice.value = 'FTS';
        choice.listeners.change();
        assert.deepEqual(distances(), expected);
        assert.equal(h.data.eventScoring['distance-test'].zero, 'FTS');
        assert.deepEqual(h.errors, []);
    } finally {
        h.dispose();
    }
});

test('an old asynchronous route lookup cannot overwrite a newly joined event', async () => {
    let release;
    let calls = 0;
    const data = fixture();
    const h = await overlayHarness({
        getRoute: async () => {
            if (++calls === 1) return new Promise(resolve => { release = resolve; });
            return data.route;
        },
    });
    try {
        const row = rowFor(h.event, '9007199254740993000');
        h.subscriptions['athlete/self'](sample(h.event, row, 1, 100000, -0.5, 0));
        await tick();
        const other = sample(h.event, row, 1, 200000, -0.5, 0);
        other.state.eventSubgroupId = 200;
        h.subscriptions['athlete/self'](other);
        await tick();
        assert.equal(h.data.eventContext.key, '200:12345');
        release(data.route);
        await tick();
        assert.equal(h.data.eventContext.key, '200:12345');
        assert.deepEqual(h.errors, []);
    } finally {
        h.dispose();
    }
});

test('roster errors remain visible while healthy and recovered overlays have no footer status', async () => {
    const h = await overlayHarness();
    try {
        await tick();
        assert.equal(h.elements.status.hidden, true);
        assert.equal(h.elements['roster-status'].hidden, true);
        const workingFetch = globalThis.fetch;
        globalThis.fetch = async () => ({ok: false, status: 503});
        h.elements.refresh.listeners.click();
        await tick();
        assert.equal(h.elements['roster-status'].hidden, false);
        assert.match(h.elements['roster-status'].textContent, /Roster HTTP 503/);
        globalThis.fetch = workingFetch;
        h.elements.refresh.listeners.click();
        await tick();
        assert.equal(h.elements.status.hidden, true);
        assert.equal(h.elements['roster-status'].hidden, true);
        assert.equal(h.elements['roster-status'].textContent, '');
        assert.equal(h.errors.length, 1);
    } finally {
        h.dispose();
    }
});

test('missing route geometry is reported in the overlay and does not publish guessed settings crossings', async () => {
    const h = await overlayHarness({getRoute: async () => undefined});
    try {
        const row = rowFor(h.event, '9007199254740993000');
        h.subscriptions['athlete/self'](sample(h.event, row, 1, 100000, -0.1, 0));
        await tick();
        assert.match(h.elements.status.textContent, /Sauce route geometry unavailable/);
        assert.equal(h.elements.status.hidden, false);
        assert.equal(h.data.eventContext, null);
        assert.equal(h.elements.crossings.children.length, 0);
        assert.equal(h.errors.length, 1);
    } finally {
        h.dispose();
    }
});
