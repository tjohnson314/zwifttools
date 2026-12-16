const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const directory = path.join(__dirname, '..', 'mods', 'sauce_mod_segment_times');
const modulePromise = import('../mods/sauce_mod_segment_times/dirt-stages.mjs');

function entry(id, worldTime, position, options = {}) {
    return {
        athleteId: id,
        athlete: {sanitizedFullname: `Rider ${id}`},
        state: {
            courseId: 13, eventSubgroupId: 100, roadId: 18,
            roadTime: 5000 + position * 1e6, worldTime, reverse: false,
            eventDistance: 1800, time: worldTime / 1000, ...options,
        },
    };
}

function sample(row, id, worldTime, fraction, clock = worldTime / 1000) {
    return entry(id, worldTime, row.roadStart + fraction * (row.roadFinish - row.roadStart), {
        roadId: row.roadId, reverse: !!row.reverse, eventDistance: row.start + fraction * (row.end - row.start),
        time: clock,
    });
}

function traverse(tracker, row, id, startTime, duration, clockOffset = 0) {
    tracker.update(sample(row, id, startTime, -0.1, startTime / 1000 + clockOffset));
    tracker.update(sample(row, id, startTime + duration, 1.1, (startTime + duration) / 1000 + clockOffset));
}

function close(actual, expected) {
    assert.ok(Math.abs(actual - expected) < 1e-5, `${actual} != ${expected}`);
}

test('stage 5 separates lead-in FTS, lap 1 FAL, lap 2 FTS and ignores the final lap', async () => {
    const {DirtStageTracker, STAGES} = await modulePromise;
    const tracker = new DirtStageTracker();
    const stage = STAGES[0];
    tracker.setEvent(stage, '100');
    for (const [index, row] of stage.crossings.entries()) {
        traverse(tracker, row, 42, 100000 + index * 300000, 12000);
    }
    assert.equal(tracker.results.size, 3);
    close(tracker.rankings('5-castle-leadin')[0].timeMs, 10000);
    close(tracker.rankings('5-castle-lap1')[0].timeMs, 411000);
    close(tracker.rankings('5-castle-lap2')[0].timeMs, 10000);
});

test('stage 6 ignores first Tidepool, tracks second Tidepool and accepts Shisa FAL without a sprint start', async () => {
    const {DirtStageTracker, STAGES} = await modulePromise;
    const tracker = new DirtStageTracker();
    const stage = STAGES[1];
    tracker.setEvent(stage, 100);
    traverse(tracker, stage.crossings[0], 42, 100000, 12000);
    traverse(tracker, stage.crossings[1], 42, 400000, 12000);
    assert.equal(tracker.results.size, 1);
    const shisa = stage.crossings[2];
    tracker.update(sample(shisa, 42, 800000, 0.5, 600));
    assert.ok(tracker.update(sample(shisa, 42, 810000, 1.5, 610)));
    close(tracker.rankings(shisa.id)[0].timeMs, 605000);
    traverse(tracker, stage.crossings[3], 42, 1200000, 12000);
    close(tracker.rankings('6-tidepool')[0].timeMs, 10000);
    assert.equal(tracker.results.size, 3);

    const late = new DirtStageTracker();
    late.setEvent(stage, 100);
    traverse(late, stage.crossings[3], 42, 1200000, 12000);
    assert.equal(late.rankings('6-tidepool').length, 1);
});

test('FTS re-sorts by duration, inserting new riders between earlier results, and deduplicates self/nearby updates', async () => {
    const {DirtStageTracker, STAGES} = await modulePromise;
    const tracker = new DirtStageTracker();
    tracker.setEvent(STAGES[0], 100);
    const row = STAGES[0].crossings[0];
    traverse(tracker, row, 1, 100000, 12000);
    traverse(tracker, row, 2, 200000, 6000);
    traverse(tracker, row, 3, 300000, 9000);
    assert.deepEqual(tracker.rankings(row.id).map(result => result.athleteId), ['2', '3', '1']);
    assert.equal(tracker.update(sample(row, '3', 309000, 1.1)), false);
    assert.equal(tracker.rankings(row.id).length, 3);
    close(tracker.rankings(row.id)[1].timeMs, 7500);
});

test('FAL ranks each rider by their elapsed clock rather than absolute crossing time; missing clocks stay unranked', async () => {
    const {DirtStageTracker, STAGES} = await modulePromise;
    const tracker = new DirtStageTracker();
    tracker.setEvent(STAGES[1], 100);
    const row = STAGES[1].crossings[2];
    traverse(tracker, row, 'first-across', 1000000, 12000, -300);
    traverse(tracker, row, 'later-faster', 1100000, 12000, -500);
    tracker.update(sample(row, 'no-clock', 1200000, 0.5, null));
    tracker.update(sample(row, 'no-clock', 1210000, 1.5, null));
    const ranked = tracker.rankings(row.id);
    assert.deepEqual(ranked.map(result => result.athleteId), ['later-faster', 'first-across', 'no-clock']);
    close(ranked[0].timeMs, 611000);
    close(ranked[1].timeMs, 711000);
    assert.equal(ranked[2].timeMs, null);
});

test('incomplete FTS attempts are dropped on telemetry discontinuities and foreign event pens are excluded', async () => {
    const {DirtStageTracker, STAGES} = await modulePromise;
    const row = STAGES[0].crossings[0];
    for (const change of [
        {worldTime: 130000},
        {roadId: 19},
        {reverse: true},
        {eventDistance: 0},
        {time: 0},
    ]) {
        const tracker = new DirtStageTracker();
        tracker.setEvent(STAGES[0], 100);
        tracker.update(sample(row, 1, 100000, -0.1));
        tracker.update(sample(row, 1, 102000, 0.1));
        const interrupted = sample(row, 1, 104000, 0.5);
        Object.assign(interrupted.state, change);
        tracker.update(interrupted);
        tracker.update(sample(row, 1, interrupted.state.worldTime + 2000, 0.8));
        tracker.update(sample(row, 1, interrupted.state.worldTime + 4000, 1.1));
        assert.deepEqual(tracker.rankings(row.id), []);
    }
    const tracker = new DirtStageTracker();
    tracker.setEvent(STAGES[0], 100);
    const before = sample(row, 2, 100000, -0.1);
    const after = sample(row, 2, 112000, 1.1);
    before.state.eventSubgroupId = after.state.eventSubgroupId = 200;
    tracker.update(before);
    tracker.update(after);
    assert.deepEqual(tracker.rankings(row.id), []);
    tracker.update(sample(row, 3, 100000, 0.5));
    tracker.update(sample(row, 3, 105000, 1.1));
    assert.deepEqual(tracker.rankings(row.id), []);
});

test('event transitions preserve the other stage but clear a new event on the same stage', async () => {
    const {DirtStageTracker, STAGES} = await modulePromise;
    const tracker = new DirtStageTracker();
    tracker.setEvent(STAGES[0], 100);
    traverse(tracker, STAGES[0].crossings[0], 1, 100000, 12000);
    tracker.setEvent(null, null);
    tracker.setEvent(STAGES[0], 100);
    assert.equal(tracker.rankings('5-castle-leadin').length, 1);
    tracker.setEvent(STAGES[1], 200);
    assert.equal(tracker.rankings('5-castle-leadin').length, 1);
    tracker.setEvent(STAGES[0], 300);
    assert.equal(tracker.rankings('5-castle-leadin').length, 0);
});

test('only the first result for a scored crossing counts, and post-race laps do not produce scores', async () => {
    const {DirtStageTracker, STAGES} = await modulePromise;
    const tracker = new DirtStageTracker();
    const stage = STAGES[1];
    const row = stage.crossings[0];
    tracker.setEvent(stage, 100);
    traverse(tracker, row, 1, 100000, 12000);
    traverse(tracker, row, 1, 200000, 6000);
    close(tracker.rankings(row.id)[0].timeMs, 10000);
    for (const [time, fraction] of [[300000, -0.1], [312000, 1.1]]) {
        const afterRace = sample(row, 2, time, fraction);
        afterRace.state.eventDistance += stage.finish;
        tracker.update(afterRace);
    }
    assert.equal(tracker.rankings(row.id).length, 1);
});

test('countdown targets FTS starts then finishes, FAL lines, and skips unscored crossings', async () => {
    const {STAGES, nextScoredSegment, stageForRoute} = await modulePromise;
    assert.equal(stageForRoute(String(STAGES[0].routeId)), STAGES[0]);
    assert.equal(stageForRoute(0), null);
    const stage = STAGES[0];
    const first = nextScoredSegment(stage, -10);
    assert.equal(first.target, 'start');
    close(first.distance, stage.crossings[0].start + 10);
    const inside = nextScoredSegment(stage, 1800);
    assert.equal(inside.target, 'line');
    close(inside.distance, 170.78);
    const fal = nextScoredSegment(stage, 2000);
    assert.equal(fal.segment.id, '5-castle-lap1');
    assert.equal(fal.target, 'line');
    close(fal.distance, 3865.85);
    assert.equal(nextScoredSegment(stage, 10000), null);
    assert.equal(nextScoredSegment(stage, undefined), null);
    assert.equal(nextScoredSegment(STAGES[1], 3000).segment.id, '6-shisa');
});

test('scoring crossings stay aligned with the native route and race-schedule catalogs', async () => {
    const {STAGES} = await modulePromise;
    const root = path.join(__dirname, '..');
    const raw = JSON.parse(fs.readFileSync(path.join(root, 'zwift_routes', 'world_9.json')));
    const catalog = JSON.parse(fs.readFileSync(path.join(root, 'mods', 'sauce_mod_race_schedule', 'routes.json')));
    for (const stage of STAGES) {
        const native = raw.routes.find(route => route.nameHash === stage.routeId);
        const route = catalog.routes[`9:${stage.routeId}`];
        for (const row of stage.crossings) {
            const segment = native.segments.find(segment => segment.road_id === row.roadId &&
                (segment.direction === 'R') === !!row.reverse);
            close(row.roadStart, segment.start_time);
            close(row.roadFinish, segment.end_time);
            assert.ok(route.segments.some(segment => {
                const laps = (row.end - segment.end) / route.lapLength;
                return Math.abs(laps - Math.round(laps)) < 1e-5 &&
                    Math.abs((row.start - segment.start) / route.lapLength - laps) < 1e-5;
            }));
        }
    }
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
    assert.ok(Object.values(expected).some(teams => teams.length > 1));
});

test('overlay renders exactly Name / Team / Time in sorted order and switches selected score tables', async () => {
    const {STAGES} = await modulePromise;
    const asModule = source => `data:text/javascript;base64,${Buffer.from(source).toString('base64')}`;
    const commonUrl = asModule('export const {enableSentry, initInteractionListeners, subscribe, rpc} = globalThis.__dirtTest;');
    const source = fs.readFileSync(path.join(directory, 'dirt-window.mjs'), 'utf8')
        .replace("'/pages/src/common.mjs'", `'${commonUrl}'`)
        .replace("'./tracker.mjs'", `'${pathToFileURL(path.join(directory, 'tracker.mjs')).href}'`)
        .replace("'./dirt-stages.mjs'", `'${pathToFileURL(path.join(directory, 'dirt-stages.mjs')).href}'`);
    class Element {
        constructor() {
            this.children = [];
            this.textContent = '';
            this.value = '';
            this.listeners = {};
            this.classList = {toggle() {}};
        }
        appendChild(child) { this.children.push(child); }
        replaceChildren() { this.children = []; }
        addEventListener(event, callback) { this.listeners[event] = callback; }
    }
    const elements = Object.fromEntries([
        'segment', 'results', 'status', 'next-segment', 'countdown', 'timing', 'roster-status', 'refresh',
    ].map(id => [id, new Element()]));
    elements.segment.value = '5-castle-leadin';
    const subscriptions = {};
    const oldDocument = globalThis.document;
    const oldFetch = globalThis.fetch;
    globalThis.document = {
        getElementById: id => elements[id],
        createElement: () => new Element(),
    };
    globalThis.fetch = async () => ({
        ok: true, json: async () => ({
            season: 14, fetchedAt: '2026-11-25', teamsByZwiftId: {'1': ['Team <One>'], '3': ['Team A', 'Team B']},
        }),
    });
    const subgroups = new Map([
        [100, {routeId: STAGES[0].routeId}],
        [200, {routeId: STAGES[1].routeId}],
    ]);
    globalThis.__dirtTest = {
        enableSentry() {}, initInteractionListeners() {},
        subscribe: (event, callback) => { subscriptions[event] = callback; },
        rpc: {getEventSubgroup: async id => subgroups.get(id)},
    };
    const tick = () => new Promise(resolve => setImmediate(resolve));
    try {
        const overlay = await import(asModule(source));
        overlay.main();
        const row = STAGES[0].crossings[0];
        const self = sample(row, 1, 100000, -0.1);
        self.athlete.sanitizedFullname = '<Rider>';
        self.state.eventDistance = 0;
        self.state.time = 0;
        subscriptions['athlete/self'](self);
        await tick();
        assert.match(elements.status.textContent, /Stage 5: Twilight Crit/);
        assert.match(elements['next-segment'].textContent, /FTS.*Castle Park.*Lead-in/);
        const finishSelf = sample(row, 1, 112000, 1.1);
        finishSelf.athlete.sanitizedFullname = '<Rider>';
        subscriptions['athlete/self'](finishSelf);
        for (const [id, time, duration] of [[2, 200000, 6000], [3, 300000, 9000]]) {
            subscriptions.nearby([sample(row, id, time, -0.1)]);
            subscriptions.nearby([sample(row, id, time + duration, 1.1)]);
        }
        const cells = () => elements.results.children.map(tr => tr.children.map(td => td.textContent));
        assert.deepEqual(cells(), [
            ['Rider 2', 'Not in roster', '5.00 s'],
            ['Rider 3', 'Team A / Team B', '7.50 s'],
            ['<Rider>', 'Team <One>', '10.00 s'],
        ]);
        assert.equal(elements.segment.children.length, 2);
        assert.equal(elements.segment.children.flatMap(group => group.children).length, 6);
        assert.match(elements['next-segment'].textContent, /FAL.*Castle Park.*Lap 1/);
        elements.segment.value = '5-castle-lap1';
        elements.segment.listeners.change();
        assert.match(elements.results.children[0].children[0].textContent, /No observed finishes/);
        assert.match(elements.timing.textContent, /FAL.*each rider/);
        assert.match(elements['roster-status'].textContent, /2026-11-25/);

        const nextSelf = sample(STAGES[1].crossings[0], 1, 500000, -0.1);
        nextSelf.state.eventSubgroupId = 200;
        subscriptions['athlete/self'](nextSelf);
        await tick();
        assert.equal(elements.segment.value, '6-boardwalk');
        assert.match(elements['next-segment'].textContent, /FTS.*Boardwalk/);
        elements.segment.value = '5-castle-leadin';
        elements.segment.listeners.change();
        assert.equal(cells().length, 3);
    } finally {
        globalThis.document = oldDocument;
        globalThis.fetch = oldFetch;
        delete globalThis.__dirtTest;
    }
});
