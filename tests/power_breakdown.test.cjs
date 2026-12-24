const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');

async function harness(settings = {}) {
    const {MODEL} = await import('../mods/sauce_mod_power_breakdown/bike-model.mjs');
    const {createBikeResolver} = await import('../mods/sauce_mod_power_breakdown/bike-setup.mjs');
    const {EVENT_EQUIPMENT} = await import('../mods/sauce_mod_power_breakdown/event-equipment.mjs');
    const source = (await fs.readFile(path.join(__dirname, '..', 'mods',
        'sauce_mod_power_breakdown', 'power-breakdown.mjs'), 'utf8'))
        .replace(/^import .*;\r?\n/gm, '').replace(/^export /gm, '');
    function element() {
        const children = new Map();
        const classes = new Set();
        return {textContent: '', style: {}, appendChild() {},
            classList: {
                toggle(name, enabled) { if (enabled) classes.add(name); else classes.delete(name); },
                remove(name) { classes.delete(name); },
                contains(name) { return classes.has(name); },
            },
            querySelector(selector) {
                if (!children.has(selector)) children.set(selector, element());
                return children.get(selector);
            }};
    }
    const fields = element();
    let update;
    const timers = new Map();
    const cleared = [];
    let pagehide;
    const rpc = {
        async getAthlete() { return ride().athlete; },
        async getEventSubgroup() { return {eventId: 456}; },
        async getEvent() { return {eventType: 'RACE'}; },
    };
    const sandbox = vm.createContext({
        MODEL, createBikeResolver, EVENT_EQUIPMENT, initialData: ride(),
        Surface: {preload() {}, lookupStyle() { return {style: 'NORMAL'}; }},
        Common: {enableSentry() {}, initInteractionListeners() {}, settingsStore: {
            setDefault() {}, get(key) {
                return key in settings ? settings[key] : key === 'physicalSpeed' ? false : undefined;
            },
            addEventListener() {},
        }, subscribe(event, callback) { update = callback; }, rpc},
        document: {querySelector: selector => fields.querySelector(selector), createElement: element},
        setInterval(callback, delay) { timers.set(delay, callback); return delay; },
        clearInterval(id) { cleared.push(id); },
        addEventListener(event, callback) { if (event === 'pagehide') pagehide = callback; },
        console: {error() {}},
    });
    vm.runInContext(source, sandbox);
    vm.runInContext('selfData = initialData; main()', sandbox);
    await new Promise(resolve => setImmediate(resolve));
    return {
        sandbox, rpc, update, fields, timers, cleared, pagehide,
        detects: vm.runInContext('isSupertucking', sandbox),
        refresh: vm.runInContext('refreshEventContext', sandbox),
        setup: () => vm.runInContext('getBikeSetup()', sandbox),
        values: () => ({...vm.runInContext('smVals', sandbox)}),
        draftLabel: () => vm.runInContext('rowEls.draft.label.textContent', sandbox),
        highlighted: () => Array.from(vm.runInContext(
            "Object.keys(rowEls).filter(key => rowEls[key].row.classList.contains('powerup-active'))",
            sandbox)),
    };
}

function ride(overrides = {}) {
    return {athleteId: 1, eventSubgroupId: 123,
        athlete: {weight: 75, height: 183, equipment: {cycling: {
        frame: {name: 'Specialized Tarmac SL8'},
        wheelFront: {name: 'Princeton Wake 6560 Lava', imageName: 'Wheel_PrincetonCarbonWorksWake6560Red'},
        wheelRear: {name: 'Princeton Wake 6560 Lava', imageName: 'Wheel_PrincetonCarbonWorksWake6560Red'},
    }}}, state: {worldTime: 1000, courseId: 6, speed: 58, grade: -0.03,
        power: 10, draft: 0, altitude: 10, workoutZone: null, activePowerUp: 'POWERUP_NONE',
        ...overrides}};
}

function context(overrides = {}) {
    return {eventId: 123, groupWorkout: false, ...overrides};
}

test('supertuck thresholds use raw game speed, grade, power, and exactly zero draft', async () => {
    const {detects} = await harness();
    const setup = {frame: {type: 'Standard'}};
    assert.equal(detects(ride(), setup, context()), true);
    assert.equal(detects(ride({power: 10.999}), setup, context()), true);
    for (const overrides of [
        {speed: 57.999}, {grade: -0.029999}, {power: 11}, {draft: 0.001}, {draft: -1},
        {speed: undefined}, {grade: undefined}, {power: undefined}, {draft: undefined},
        {speed: NaN}, {grade: NaN}, {power: NaN},
    ]) {
        assert.equal(detects(ride(overrides), setup, context()), false, JSON.stringify(overrides));
    }
});

test('equipment profiles refresh every five seconds and update on the next rider sample', async () => {
    const h = await harness();
    const original = ride();
    h.update(original);
    assert.match(h.fields.querySelector('.bike-summary').textContent, /Specialized Tarmac SL8/);
    let calls = 0;
    let resolveProfile;
    const pending = new Promise(resolve => { resolveProfile = resolve; });
    h.rpc.getAthlete = async (id, options) => {
        calls++;
        assert.equal(id, 'self');
        assert.deepEqual(Array.from(options.required), ['equipment']);
        assert.equal(options.refresh, true);
        return pending;
    };
    const refreshed = ride({worldTime: 2000});
    refreshed.athlete.equipment.cycling.frame = {name: 'Zwift TT'};
    const refresh = h.timers.get(5000)();
    await h.timers.get(5000)();
    assert.equal(calls, 1, 'overlapping profile requests are skipped');
    resolveProfile(refreshed.athlete);
    await refresh;
    h.update(refreshed);
    assert.match(h.fields.querySelector('.bike-summary').textContent, /Zwift TT/);
    assert.equal(h.fields.querySelector('.equipment-status').textContent, '');
    h.pagehide();
    assert.deepEqual(h.cleared.sort(), [1000, 5000]);
});

test('equipment refresh failures and missing profiles are visible and recover on retry', async () => {
    const h = await harness();
    h.update(ride());
    h.rpc.getAthlete = async () => { throw new Error('network down'); };
    await h.timers.get(5000)();
    assert.match(h.fields.querySelector('.equipment-status').textContent, /network down/);
    assert.match(h.fields.querySelector('.bike-summary').textContent, /Specialized Tarmac SL8/);
    h.rpc.getAthlete = async () => null;
    await h.timers.get(5000)();
    assert.match(h.fields.querySelector('.equipment-status').textContent, /Rider equipment unavailable/);
    h.rpc.getAthlete = async () => ride().athlete;
    await h.timers.get(5000)();
    assert.equal(h.fields.querySelector('.equipment-status').textContent, '');
});

test('assigned Factor Hanzō and wheels drive race physics; leaving restores profile equipment', async () => {
    const h = await harness();
    const data = ride({speed: 36, power: 200, grade: 0});
    h.update(data);
    const profileAero = h.values().aero;
    const race = {...data, eventSubgroupId: undefined, state: {...data.state, eventSubgroupId: 789}};
    h.rpc.getEventSubgroup = async id => {
        assert.equal(id, 789);
        return {eventId: 456, bikeHash: 0, allTagsObject: {
            fwheel_override: 567256284, rwheel_override: '2783190436', disable_bike_upgrade_physics: true,
        }};
    };
    h.rpc.getEvent = async () => ({eventType: 'RACE', bikeHash: '3719018442'});
    h.update(race);
    assert.match(h.fields.querySelector('.bike-summary').textContent, /event equipment unverified/);
    await h.refresh();
    h.update({...race, athlete: undefined});
    const setup = h.setup();
    assert.equal(setup.key, 'FactorHanzo2026/dtswissarc1100aerott/0');
    assert.equal(setup.bikeWeightKg, 10.292);
    assert.equal(setup.frameBias, -0.038);
    assert.equal(setup.wheelBias, -0.0165);
    assert.match(h.fields.querySelector('.bike-summary').textContent,
        /Factor Hanzō.*event disables upgrades.*event-assigned equipment/);
    const expectedAero = profileAero - 0.5 * 1.226 * 10 ** 3 *
        (setup.frameBias + setup.wheelBias - (-0.0082 - 0.0121));
    const expectedRolling = -0.004 * (75 + setup.bikeWeightKg) * 9.81 * 10;
    assert.ok(Math.abs(h.values().aero - expectedAero) < 1e-8);
    assert.ok(Math.abs(h.values().rolling - expectedRolling) < 1e-8);

    h.update({...data, eventSubgroupId: 0});
    assert.equal(h.values().aero, profileAero);
    assert.match(h.fields.querySelector('.bike-summary').textContent, /Specialized Tarmac SL8.*assumed L5$/);
});

test('pen assignment wins, unassigned parts stay equipped, and unknown assignments are visible', async () => {
    const h = await harness();
    const data = {...ride(), eventSubgroupId: 789};
    h.rpc.getEvent = async () => ({eventType: 'RACE', bikeHash: 3572756959});
    h.rpc.getEventSubgroup = async () => ({eventId: 456, bikeHash: 385270250,
        allTagsObject: {fwheel_override: 2015793973}});
    h.update(data);
    await h.refresh();
    h.update(data);
    assert.equal(h.setup().frame.name, 'Zwift Mountain');
    assert.equal(h.setup().wheel.id, 'princetoncarbonworkswake6560red');
    assert.equal(h.setup().bikeType, 'mtb');

    h.rpc.getEventSubgroup = async () => ({eventId: 456, allTagsObject: {rwheel_override: 123}});
    h.update({...data, eventSubgroupId: 790});
    await h.refresh();
    h.update({...data, eventSubgroupId: 790});
    assert.match(h.fields.querySelector('.bike-summary').textContent, /Unknown event-assigned rear wheel \(hash 123\)/);
    assert.equal(h.fields.querySelector('.mass-summary').textContent, 'Mass unavailable');
});

test('a late event equipment lookup cannot override the next ride', async () => {
    const h = await harness();
    const data = ride();
    let finish;
    h.rpc.getEvent = () => new Promise(resolve => { finish = resolve; });
    h.update({...data, eventSubgroupId: 789});
    const lookup = h.refresh();
    await new Promise(resolve => setImmediate(resolve));
    const freeRide = {...data, eventSubgroupId: 0};
    h.update(freeRide);
    finish({eventType: 'RACE', bikeHash: 3572756959});
    await lookup;
    h.update(freeRide);
    assert.match(h.fields.querySelector('.bike-summary').textContent, /Specialized Tarmac SL8.*assumed L5$/);
});

test('TT/MTB frames, workout events, and free rides cannot supertuck', async () => {
    const {detects} = await harness();
    const setup = {frame: {type: 'Standard'}};
    for (const type of ['TT', 'MTB']) {
        assert.equal(detects(ride(), {frame: {type}}, context()), false);
    }
    assert.equal(detects(ride({workoutZone: null}), setup, context({groupWorkout: true})), false);
    assert.equal(detects(ride({workoutZone: 1}), setup, context()), false);
    assert.equal(detects({...ride(), eventSubgroupId: null}, setup, context({eventId: null})), false);
    assert.equal(detects(ride(), setup, null), false);
});

test('zero draft qualifies regardless of group membership, but drafting still prevents supertucking', async () => {
    const {detects} = await harness();
    const setup = {frame: {type: 'Standard'}};
    const pack = [{athletes: [{athleteId: 1}, {athleteId: 2}]}];
    for (const groups of [pack, [], undefined]) {
        assert.equal(detects(ride(), setup, context({groups})), true);
        assert.equal(detects(ride({draft: 1}), setup, context({groups})), false);
    }
});

test('supertuck draft is one third of aero drag, balances the residual, and resets on entry/exit', async () => {
    const h = await harness();
    h.update(ride({draft: 70}));
    assert.equal(h.values().draft, 70);
    assert.equal(h.draftLabel(), 'Draft');
    h.update(ride({worldTime: 2000}));
    assert.equal(h.draftLabel(), 'Draft (supertuck)');
    for (const speed of [58, 65]) {
        h.update(ride({worldTime: speed * 1000, speed}));
        const values = h.values();
        assert.ok(values.draft > 0);
        assert.ok(Math.abs(values.draft + values.aero / 3) < 1e-9);
        assert.ok(Math.abs(Object.values(values).reduce((sum, value) => sum + value, 0)) < 1e-9);
    }
    h.update(ride({worldTime: 66000, power: 11, draft: 0}));
    assert.equal(h.draftLabel(), 'Draft');
    assert.equal(h.values().draft, 0);
    h.update(ride({worldTime: 67000, draft: 90}));
    assert.equal(h.draftLabel(), 'Draft');
    assert.equal(h.values().draft, 90 * (1 - Math.exp(-1 / 3)));
});

test('event context refreshes without group data and stale context never produces a supertuck', async () => {
    const h = await harness();
    const data = {...ride(), eventSubgroupId: 789};
    h.update(data);
    assert.equal(h.draftLabel(), 'Draft');
    let groupCalls = 0;
    h.rpc.getGroupsData = async () => {
        groupCalls++;
        throw new Error('Group data unavailable');
    };
    h.rpc.getEventSubgroup = async id => {
        assert.equal(id, 789);
        return {eventId: 456};
    };
    h.rpc.getEvent = async id => {
        assert.equal(id, 456);
        return {eventType: 'RACE'};
    };
    await h.refresh();
    h.update(data);
    assert.equal(h.draftLabel(), 'Draft (supertuck)');
    await h.refresh();
    h.update(data);
    assert.equal(h.draftLabel(), 'Draft (supertuck)');
    assert.equal(h.fields.querySelector('.supertuck-status').textContent, '');
    assert.equal(groupCalls, 0);
});

test('event-only detection needs no Game Connection and excludes group workout free-ride blocks', async () => {
    const h = await harness();
    const data = ride();
    h.rpc.getGameConnectionStatus = async () => { assert.fail('Game Connection must not be queried'); };
    h.rpc.getWorkoutStatus = async () => { assert.fail('Workout status must not be queried'); };
    await h.refresh();
    h.update(data);
    assert.equal(h.draftLabel(), 'Draft (supertuck)');

    const workout = {...ride({worldTime: 2000, workoutZone: null}), eventSubgroupId: 789};
    h.rpc.getEventSubgroup = async () => ({eventId: 987, rubberbanding: true});
    h.rpc.getEvent = async () => ({eventType: 'GROUP_WORKOUT'});
    h.update(workout);
    await h.refresh();
    h.update(workout);
    assert.equal(h.draftLabel(), 'Draft');
    assert.equal(h.values().draft, 0);
    assert.equal(h.fields.querySelector('.supertuck-status').textContent, '');

    const freeRide = {...ride({worldTime: 3000}), eventSubgroupId: null};
    h.update(freeRide);
    h.rpc.getEventSubgroup = async () => { assert.fail('Free rides have no event'); };
    h.rpc.getEvent = async () => { assert.fail('Free rides have no event'); };
    h.rpc.getGroupsData = async () => { assert.fail('Free rides need no group lookup'); };
    await h.refresh();
    h.update(freeRide);
    assert.equal(h.draftLabel(), 'Draft');
    assert.equal(h.fields.querySelector('.supertuck-status').textContent, '');
});

test('event metadata failures disable detection and recover on retry', async () => {
    const h = await harness();
    const data = {...ride(), eventSubgroupId: 789};
    h.update(data);
    h.rpc.getEventSubgroup = async () => ({eventId: 987, rubberbanding: true});
    h.rpc.getEvent = async () => ({});
    await h.refresh();
    h.update(data);
    assert.equal(h.draftLabel(), 'Draft');
    assert.match(h.fields.querySelector('.supertuck-status').textContent, /Event type unavailable/);
    h.rpc.getEvent = async () => ({eventType: 'GROUP_RIDE'});
    await h.refresh();
    h.update(data);
    assert.equal(h.draftLabel(), 'Draft (supertuck)');
    assert.equal(h.fields.querySelector('.supertuck-status').textContent, '');
    assert.ok(Math.abs(h.values().draft + h.values().aero / 3) < 1e-9);
});

async function powerupSample(activePowerUp, settings = {}, frameName) {
    const h = await harness(settings);
    const data = ride({power: 200, draft: 70, speed: 36, grade: 0,
        activePowerUp: activePowerUp === 'NINJA' || activePowerUp === 6 ? 'POWERUP_NONE' : 'NINJA'});
    if (frameName) data.athlete.equipment.cycling.frame = {name: frameName};
    h.update(data);
    h.update({...data, state: {...data.state, worldTime: 2000, altitude: 11,
        speed: 40, activePowerUp}});
    return h;
}

function assertBalanced(h) {
    assert.ok(Math.abs(Object.values(h.values()).reduce((sum, value) => sum + value, 0)) < 1e-9);
}

test('Feather reduces rider mass in CdA, rolling, potential, and kinetic power, leaving bike mass unchanged', async () => {
    const normal = await powerupSample('POWERUP_NONE');
    const base = normal.values();
    const bikeMass = vm.runInContext('getBikeSetup().bikeWeightKg', normal.sandbox);
    const massRatio = (75 * 0.9 + bikeMass) / (75 + bikeMass);
    const baseCda = vm.runInContext('computeCdA(getBikeSetup(), 1.83, 75)', normal.sandbox);
    const featherCda = vm.runInContext('computeCdA(getBikeSetup(), 1.83, 75 * 0.9)', normal.sandbox);
    for (const activePowerUp of ['LIGHTNESS', 0]) {
        const h = await powerupSample(activePowerUp);
        const vals = h.values();
        for (const key of ['rolling', 'pe', 'ke']) {
            assert.notEqual(base[key], 0);
            assert.ok(Math.abs(vals[key] - base[key] * massRatio) < 1e-9, key);
        }
        assert.ok(Math.abs(vals.aero - base.aero * featherCda / baseCda) < 1e-9);
        assert.ok(Math.abs(vals.aero) < Math.abs(base.aero));
        for (const key of ['draft', 'rider']) assert.equal(vals[key], base[key], key);
        assert.deepEqual(h.highlighted(), ['aero', 'rolling', 'pe', 'ke']);
        assert.equal(h.fields.querySelector('.mass-summary').textContent,
            `${(75 * 0.9 + bikeMass).toFixed(1)} kg`);
        assert.equal(h.fields.querySelector('.cda-summary').textContent,
            `CdA ${featherCda.toFixed(4)} m\u00b2`);
        assertBalanced(h);
    }
});

test('Feather reduces aero drag on flat roads at constant speed and restores it on expiry', async () => {
    const h = await harness();
    const data = ride({power: 200, draft: 70, speed: 36, grade: 0});
    h.update(data);
    const base = h.values();
    h.update({...data, state: {...data.state, worldTime: 2000, activePowerUp: 'LIGHTNESS'}});
    const feather = h.values();
    assert.equal(feather.pe, 0);
    assert.equal(feather.ke, 0);
    assert.ok(feather.aero > base.aero, 'less aero drag even without climbing or accelerating');
    assert.ok(feather.rolling > base.rolling);
    assert.equal(feather.draft, base.draft);
    assertBalanced(h);
    h.update({...data, state: {...data.state, worldTime: 3000}});
    assert.deepEqual(h.values(), base);
    assert.deepEqual(h.highlighted(), []);
});

test('Aero reduces modeled CdA and aero watts by 25% without changing reported draft', async () => {
    const base = (await powerupSample('POWERUP_NONE')).values();
    for (const activePowerUp of ['AERO', 5]) {
        const h = await powerupSample(activePowerUp);
        const vals = h.values();
        assert.ok(Math.abs(vals.aero - base.aero * 0.75) < 1e-9);
        for (const key of ['draft', 'rider', 'rolling', 'pe', 'ke']) {
            assert.equal(vals[key], base[key], key);
        }
        assert.deepEqual(h.highlighted(), ['aero']);
        assertBalanced(h);
    }
    const h = await harness();
    h.update(ride());
    const tuck = h.values();
    h.update(ride({worldTime: 2000, activePowerUp: 'AERO'}));
    assert.ok(Math.abs(h.values().aero - tuck.aero * 0.75) < 1e-9);
    assert.ok(Math.abs(h.values().draft - tuck.draft * 0.75) < 1e-9,
        'estimated supertuck draft uses the reduced aero cost');
    assert.equal(h.draftLabel(), 'Draft (supertuck)');
    assertBalanced(h);
});

test('Steamroller uses road-tarmac Crr on every surface, including upgraded gravel/MTB setups', async () => {
    for (const frame of ['Specialized Tarmac SL8', 'Allied Able', 'Brompton P Line']) {
        for (const manualSurface of ['Tarmac', 'Dirt', 'Gravel']) {
            const normal = await powerupSample('POWERUP_NONE', {manualSurface}, frame);
            const base = normal.values();
            const baseCrr = Number(normal.fields.querySelector('.surface-crr').textContent.slice(4));
            const reduction = vm.runInContext('getBikeSetup().crrReduction', normal.sandbox);
            const expectedCrr = 0.004 - reduction;
            for (const activePowerUp of ['STEAMROLLER', 7]) {
                const h = await powerupSample(activePowerUp, {manualSurface}, frame);
                assert.equal(h.fields.querySelector('.surface-crr').textContent,
                    `Crr ${expectedCrr.toFixed(4)}`);
                assert.equal(h.fields.querySelector('.surface-type').textContent, `\u2192 ${manualSurface}`);
                assert.ok(Math.abs(h.values().rolling - base.rolling * expectedCrr / baseCrr) < 1e-9);
                for (const key of ['aero', 'draft', 'rider', 'pe', 'ke']) {
                    assert.equal(h.values()[key], base[key], key);
                }
                assert.deepEqual(h.highlighted(), ['rolling']);
                assertBalanced(h);
            }
        }
    }
    const unupgraded = await powerupSample('STEAMROLLER', {upgradeLevel: 0, manualSurface: 'Dirt'});
    assert.equal(unupgraded.fields.querySelector('.surface-crr').textContent, 'Crr 0.0040');
});

test('Draft van only bolds draft, and activation/expiry reset smoothing and remove old highlights', async () => {
    const normal = await powerupSample('POWERUP_NONE');
    for (const activePowerUp of ['DRAFTBOOST', 1]) {
        const h = await powerupSample(activePowerUp);
        assert.deepEqual(h.values(), normal.values());
        assert.deepEqual(h.highlighted(), ['draft']);
        assert.match(h.fields.querySelector('.powerup-benefit').textContent,
            /unknown \(unboosted draft unavailable\)/);
    }
    const h = await harness();
    const data = ride({power: 200, draft: 70, speed: 36, grade: 0, powerUp: 'AERO'});
    h.update({...data, powerUp: 'AERO'});
    const base = h.values();
    assert.deepEqual(h.highlighted(), [], 'held powerups are not active');
    h.update({...data, state: {...data.state, worldTime: 2000, activePowerUp: 'AERO'}});
    assert.ok(Math.abs(h.values().aero - base.aero * 0.75) < 1e-9);
    assert.deepEqual(h.highlighted(), ['aero']);
    assert.match(h.fields.querySelector('.powerup-benefit').textContent, /Powerup saving: \+/);
    h.update({...data, state: {...data.state, worldTime: 3000, activePowerUp: 'DRAFTBOOST'}});
    assert.deepEqual(h.values(), base, 'the previous aero reduction does not linger');
    assert.deepEqual(h.highlighted(), ['draft']);
    h.update({...data, state: {...data.state, worldTime: 4000, activePowerUp: 15}});
    assert.deepEqual(h.values(), base);
    assert.deepEqual(h.highlighted(), []);
    assert.equal(h.fields.querySelector('.powerup-status').textContent, '');
    assert.equal(h.fields.querySelector('.powerup-benefit').textContent, '');
    h.update({...data, state: {...data.state, worldTime: 5000, activePowerUp: 'LIGHTNESS'}});
    h.update({...data, athlete: {...data.athlete, equipment: null}});
    assert.deepEqual(h.highlighted(), [], 'unavailable equipment clears powerup highlighting');
    assert.equal(h.fields.querySelector('.powerup-status').textContent, '');
    assert.equal(h.fields.querySelector('.powerup-benefit').textContent, '');
});

test('Anvil never invents added mass and only marks mass categories at -1.5% or steeper', async () => {
    for (const activePowerUp of ['ANVIL', 8]) {
        const h = await harness();
        for (const grade of [-0.015, -0.03, -0.014999, 0, undefined]) {
            const data = ride({power: 200, draft: 70, grade});
            h.update(data);
            const base = h.values();
            h.update({...data, state: {...data.state, activePowerUp}});
            assert.deepEqual(h.values(), base);
            assert.deepEqual(h.highlighted(),
                grade <= -0.015 ? ['rolling', 'pe', 'ke'] : []);
            assert.match(h.fields.querySelector('.powerup-status').textContent,
                grade > -0.015 ? /no added weight/ : /unknown.*not modeled/);
            assert.match(h.fields.querySelector('.powerup-benefit').textContent,
                /unknown \(added weight unknown\)/);
            assertBalanced(h);
        }
    }
});

test('Sauce null powerup sentinel means no active powerup and clears previous effects', async () => {
    const normal = (await powerupSample('POWERUP_NONE')).values();
    const h = await harness();
    const data = ride({power: 200, draft: 70, speed: 36, grade: 0, activePowerUp: null});
    h.update(data);
    const base = h.values();
    assert.deepEqual(h.highlighted(), []);
    assert.equal(h.fields.querySelector('.powerup-status').textContent, '');
    assert.equal(h.fields.querySelector('.powerup-benefit').textContent, '');
    h.update({...data, state: {...data.state, worldTime: 2000, activePowerUp: 'AERO'}});
    assert.ok(Math.abs(h.values().aero - base.aero * 0.75) < 1e-9);
    assert.deepEqual(h.highlighted(), ['aero']);
    h.update({...data, state: {...data.state, worldTime: 3000}});
    assert.deepEqual(h.values(), base);
    assert.deepEqual(h.highlighted(), []);
    assert.equal(h.fields.querySelector('.powerup-status').textContent, '');
    assert.equal(h.fields.querySelector('.powerup-benefit').textContent, '');
    assert.deepEqual((await powerupSample(null)).values(), normal);
});

test('non-physics powerups preserve watts; unknown effects and missing telemetry are explicit', async () => {
    const base = (await powerupSample('POWERUP_NONE')).values();
    for (const activePowerUp of ['UNDRAFTABLE', 'NINJA', 'BONUS_XP', 'BONUS_XP_LIGHT',
        2, 3, 4, 6, 'BOOST', 10, 'COFFEE_STOP', 9, 'FUTURE_POWERUP', 11, undefined]) {
        const h = await powerupSample(activePowerUp);
        assert.deepEqual(h.values(), base);
        assert.deepEqual(h.highlighted(), []);
        if (['BOOST', 10, 'COFFEE_STOP', 9, 'FUTURE_POWERUP', 11, undefined]
            .includes(activePowerUp)) {
            assert.match(h.fields.querySelector('.powerup-status').textContent, /not modeled/);
            assert.match(h.fields.querySelector('.powerup-benefit').textContent, /unknown/);
        }
    }
});

function demand(vals) {
    return -(vals.aero + vals.rolling + vals.pe + vals.ke + vals.draft);
}

function assertBenefit(normal, active) {
    const baseline = demand(normal.values());
    const adjusted = demand(active.values());
    const saving = baseline - adjusted;
    assert.equal(active.fields.querySelector('.powerup-benefit').textContent,
        `Powerup saving: ${saving >= 0 ? '+' : ''}${saving.toFixed(1)} W ` +
        `(${baseline.toFixed(1)} \u2192 ${adjusted.toFixed(1)} W)`);
    return saving;
}

test('powerup savings compare both models at the same motion, excluding rider power and residual', async () => {
    for (const activePowerUp of ['LIGHTNESS', 'AERO', 'STEAMROLLER', 0, 5, 7]) {
        const normal = await powerupSample('POWERUP_NONE', {manualSurface: 'Dirt'});
        const active = await powerupSample(activePowerUp, {manualSurface: 'Dirt'});
        assert.ok(assertBenefit(normal, active) > 0);
        assertBalanced(normal);
        assertBalanced(active);
    }
});

test('baseline demand follows the same smoothing as active demand and includes supertuck draft changes', async () => {
    const normal = await harness();
    const active = await harness();
    for (const state of [
        {worldTime: 1000, speed: 36, altitude: 10},
        {worldTime: 2000, speed: 42, altitude: 11},
        {worldTime: 3000, speed: 48, altitude: 13},
    ]) {
        normal.update(ride({...state, power: 200, draft: 70}));
        active.update(ride({...state, power: 500, draft: 70, activePowerUp: 'AERO'}));
        assert.ok(assertBenefit(normal, active) > 0,
            'savings are independent of observed rider power and balance residual');
    }
    const tucked = await harness();
    const boostedTuck = await harness();
    tucked.update(ride());
    boostedTuck.update(ride({activePowerUp: 'AERO'}));
    const saving = assertBenefit(tucked, boostedTuck);
    assert.ok(Math.abs(saving - Math.abs(tucked.values().aero) * 0.25 * 2 / 3) < 1e-9,
        'net aero saving accounts for the simultaneous reduction in estimated supertuck draft');
});

test('powerup comparisons preserve negative demand and a Feather disadvantage downhill, plus zero savings', async () => {
    const normal = await harness();
    const active = await harness();
    const data = ride({altitude: 100, speed: 40, grade: -0.1, power: 200, draft: 0,
        activePowerUp: 'NINJA'});
    normal.update(data);
    active.update(data);
    const next = {...data.state, worldTime: 2000, altitude: 90, activePowerUp: 'POWERUP_NONE'};
    normal.update({...data, state: next});
    active.update({...data, state: {...next, activePowerUp: 'LIGHTNESS'}});
    assert.ok(demand(normal.values()) < 0);
    assert.ok(demand(active.values()) < 0);
    assert.ok(assertBenefit(normal, active) < 0);
    assert.match(active.fields.querySelector('.powerup-benefit').textContent, /Powerup saving: -/);
    const stopped = await harness();
    stopped.update(ride({speed: 0, power: 0, draft: 0, activePowerUp: 'AERO'}));
    assert.equal(stopped.fields.querySelector('.powerup-benefit').textContent,
        'Powerup saving: +0.0 W (0.0 \u2192 0.0 W)');
});
