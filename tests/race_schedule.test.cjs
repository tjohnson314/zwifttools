const assert = require('node:assert/strict');
const test = require('node:test');
const {readFileSync} = require('node:fs');
const path = require('node:path');

const modulePromise = import('../mods/sauce_mod_race_schedule/schedule.mjs');
const arch = {
    name: 'Sprint arch', entity_name: 'Sprint', arch_id: 7,
    road_id: 1, direction: 'F', leg: 'route', distance_m: 1100,
    enabled: true, gives_powerup: true,
};
const catalog = {routes: {'4:10': {
    name: 'Test route', offset: 100, lapLength: 1000,
    segments: [
        {name: 'Lead-in sprint', start: 20, end: 40},
        {name: 'Sprint', start: 900, end: 1100},
    ],
    arches: [
        {...arch, name: 'Spawn', entity_name: 'Spawn', leg: 'leadin', distance_m: 0},
        {...arch, name: 'Lead-in', entity_name: 'Lead-in', leg: 'leadin', distance_m: 50},
        arch,
    ],
}}};
const event = {id: 1, name: 'Race', mapId: 4, routeId: 10, laps: 2, tags: []};
const subgroup = {id: 2, eventId: 1};

test('uses effective pen tags, arch overrides, distributions, and raw unknown values', async () => {
    const {effectiveTags, archAward} = await modulePromise;
    const config = effectiveTags({...event, tags: ['arch_powerup="7,5"', 'starting_powerup=0']},
        {...subgroup, tags: ['arch_powerup="7,1"', 'powerup_percent="2,120,99,-20"']});
    assert.equal(config.starting_powerup, '0');
    assert.equal(archAward(config, arch), 'Draft (Van) (ID 1)');
    assert.equal(archAward(config, {...arch, arch_id: null}), 'Random: Small XP (ID 2): 120%, Unknown powerup (ID 99): -20%');
    assert.match(archAward({arch_powerup: '"0,88"'}, {...arch, arch_id: null}), /Unknown powerup \(ID 88\)/);
    assert.match(archAward({arch_powerup: '"7,1,2"'}, arch), /unrecognized arch_powerup/);
    assert.match(archAward({powerup_percent: '"1,nope"'}, arch), /unrecognized powerup_percent/);
    assert.deepEqual(effectiveTags(event, {allTagsObject: {starting_powerup: 5}}), {starting_powerup: 5});
    const {buildSchedule} = await modulePromise;
    assert.equal(buildSchedule(event, {tags: ['starting_powerup=']}, catalog).rows[0].detail,
        'Unknown powerup (ID )');
});

test('repeats main-route segments and arches, keeps lead-in once and sorted race distances', async () => {
    const {buildSchedule} = await modulePromise;
    const schedule = buildSchedule(event, subgroup, catalog);
    const rows = schedule.rows;
    assert.deepEqual(rows.filter(row => row.name === 'Sprint start').map(row => row.distance), [900, 1900]);
    assert.deepEqual(rows.filter(row => row.name === 'Sprint finish').map(row => row.distance), [1100, 2100]);
    assert.deepEqual(rows.filter(row => row.name === 'Lead-in sprint start').map(row => row.distance), [20]);
    assert.deepEqual(rows.filter(row => row.name === 'Sprint arch').map(row => row.distance), [1100, 2100]);
    assert.deepEqual(rows.map(row => row.distance), rows.map(row => row.distance).sort((a, b) => a - b));
    assert.equal(rows.at(-1).name, 'Race finish');
    assert.equal(rows.at(-1).distance, 2100);
    assert.match(rows.find(row => row.name === 'Spawn').detail, /No arch award at spawn/);
    const loop = {routes: {'4:10': {
        ...catalog.routes['4:10'], offset: 0,
        arches: [{...arch, distance_m: 0}],
    }}};
    const loopRows = buildSchedule(event, {tags: ['arch_powerup="7,1"']}, loop).rows;
    assert.match(loopRows.find(row => row.kind === 'powerup' && row.distance === 0).detail, /spawn/);
    assert.equal(loopRows.find(row => row.kind === 'powerup' && row.distance === 1000).detail,
        'Draft (Van) (ID 1)');
});

test('disabled rules supersede starting awards and all arch settings', async () => {
    const {buildSchedule} = await modulePromise;
    for (const [parent, pen] of [
        [{...event, rulesSet: ['NO_POWERUPS']}, subgroup],
        [event, {...subgroup, rulesSet: ['NO_POWERUPS']}],
    ]) {
        const rows = buildSchedule(parent, {...pen, tags: ['starting_powerup=5', 'arch_powerup="7,1"']}, catalog).rows;
        assert.ok(rows.filter(row => ['start', 'powerup'].includes(row.kind))
            .every(row => row.detail === 'Powerups disabled (NO_POWERUPS)'));
    }
});

test('fixed distance stops crossings at finish; timed events explicitly show only one circuit', async () => {
    const {buildSchedule} = await modulePromise;
    const fixed = buildSchedule(event, {...subgroup, distanceInMeters: 1950}, catalog);
    assert.ok(fixed.rows.every(row => row.distance <= 1950));
    assert.equal(fixed.rows.at(-1).distance, 1950);
    assert.ok(fixed.rows.some(row => row.name === 'Sprint start' && row.distance === 1900));
    assert.ok(!fixed.rows.some(row => row.name === 'Sprint finish' && row.distance > 1100));
    const timed = buildSchedule(event, {...subgroup, durationInSeconds: 1800}, catalog);
    assert.match(timed.warnings[0], /first circuit only/);
    assert.ok(!timed.rows.some(row => row.kind === 'finish' || row.distance > 1100));
    assert.throws(() => buildSchedule(event, {...subgroup, laps: -1}, catalog), /Invalid lap count/);
    assert.throws(() => buildSchedule(event, {...subgroup, routeId: 123}, catalog), /not in the bundled catalog/);
});

test('deduplicates lap seam arch crossings while retaining and warning on overlapping native entities', async () => {
    const {buildSchedule} = await modulePromise;
    const route = structuredClone(catalog.routes['4:10']);
    route.arches.push({...arch, distance_m: 100});
    route.arches.push({...arch, entity_name: 'Other entity', enabled: false});
    const schedule = buildSchedule(event, subgroup, {routes: {'4:10': route}});
    const seam = schedule.rows.filter(row => row.kind === 'powerup' && row.distance === 1100);
    assert.equal(seam.length, 2);
    assert.ok(seam.every(row => /Overlapping arches/.test(row.warning)));
    assert.ok(seam.some(row => /uncertain/.test(row.warning)));
    const missing = buildSchedule(event, subgroup, {routes: {'4:10': {...route, arches: null}}});
    assert.match(missing.warnings[0], /unavailable/);
});

test('bundled Power Play route retains native arch distances, segment boundaries, and all repeated bridge passes', async () => {
    const {buildSchedule} = await modulePromise;
    const root = path.join(__dirname, '..');
    const bundled = JSON.parse(readFileSync(path.join(root, 'mods', 'sauce_mod_race_schedule', 'routes.json')));
    const raw = JSON.parse(readFileSync(path.join(root, 'zwift_routes', 'world_4.json')))
        .routes.find(route => route.nameHash === 2898229208);
    const schedule = buildSchedule({mapId: 4, routeId: 2898229208, laps: 1},
        {tags: ['arch_powerup="0,2,4,1,5,1,6,1,7,1,8,1,9,1,11,1"']}, bundled);
    assert.deepEqual(schedule.rows.filter(row => row.kind === 'segment').map(row => row.distance),
        raw.segments.flatMap(segment => [segment.start_distance_m, segment.end_distance_m]).sort((a, b) => a - b));
    const native = JSON.parse(readFileSync(path.join(root, 'zwift_routes', 'arches.json'))).worlds['4']['2898229208'];
    assert.deepEqual(schedule.rows.filter(row => row.kind === 'powerup').map(row => row.distance),
        native.map(row => row.distance_m).sort((a, b) => a - b));
    assert.equal(schedule.rows.filter(row => row.kind === 'powerup' && row.detail === 'Draft (Van) (ID 1)').length, 8);
});

test('loader follows the local subgroup, suppresses stale responses, and clears on race exit', async () => {
    const {ScheduleLoader, subgroupId} = await modulePromise;
    const results = [];
    let finish;
    const pending = new Promise(resolve => { finish = resolve; });
    const loader = new ScheduleLoader({
        getEventSubgroup: id => id === 2 ? pending : Promise.resolve({...subgroup, id}),
        getEvent: async () => event,
    }, async () => catalog, result => results.push(result));
    const first = loader.update({eventSubgroupId: 2});
    await loader.update({eventSubgroupId: 3});
    finish(subgroup);
    await first;
    assert.equal(results.filter(result => result.schedule).length, 1);
    await loader.update({});
    assert.match(results.at(-1).status, /Join a race/);
    assert.equal(subgroupId({state: {eventSubgroupId: 7}}), 7);
    assert.equal(subgroupId({eventSubgroupId: 3, state: {eventSubgroupId: 7}}), 3);
});

test('failed lookups show an error and retry only when requested', async t => {
    const {ScheduleLoader} = await modulePromise;
    t.mock.method(console, 'error', () => {});
    let calls = 0;
    const results = [];
    const loader = new ScheduleLoader({
        getEventSubgroup: async () => {
            if (++calls === 1) throw new Error('offline');
            return subgroup;
        },
        getEvent: async () => event,
    }, async () => catalog, result => results.push(result));
    await loader.update({eventSubgroupId: 2});
    assert.match(results.at(-1).error, /offline.*Refresh/);
    await loader.update({eventSubgroupId: 2});
    assert.equal(calls, 1);
    await loader.update({eventSubgroupId: 2}, true);
    assert.ok(results.at(-1).schedule);
});
