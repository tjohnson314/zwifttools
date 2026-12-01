const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');

const load = () => import('../mods/sauce_mod_draft_walkthrough/draft-calculation.mjs');
function rider(id, overrides = {}) {
    return {athleteId: id, athlete: {sanitizedFullname: `Rider ${id}`},
        state: {x: 0, y: 0, z: 0, heading: 0, speed: 36, courseId: 6,
            sport: 'cycling', worldTime: 10000, activePowerUp: 'POWERUP_NONE', draft: 100, ...overrides}};
}
function close(actual, expected, tolerance = 1e-10) {
    assert.ok(Math.abs(actual - expected) < tolerance, `${actual} != ${expected}`);
}

function equippedRider(id, overrides = {}) {
    const entry = rider(id, overrides);
    entry.athlete = {...entry.athlete, weight: 75, height: 183, equipment: {cycling: {
        frame: {name: 'Specialized Tarmac SL8'},
        wheelFront: {name: 'Princeton Wake 6560 Lava', imageName: 'Wheel_PrincetonCarbonWorksWake6560Red'},
        wheelRear: {name: 'Princeton Wake 6560 Lava', imageName: 'Wheel_PrincetonCarbonWorksWake6560Red'},
    }}};
    return entry;
}

test('draft watts use an independent Power Breakdown baseline and compare signed client watts', async () => {
    const {calculateSnapshot, calculateDraftComparison} = await load();
    const snapshot = calculateSnapshot(equippedRider(1, {draft: -40}), [rider(2, {x: 200})]);
    const result = calculateDraftComparison(snapshot);
    close(result.soloAero, 173.61937730349985);
    close(result.cda, .2832290004951058);
    for (const scenario of result.scenarios) {
        close(scenario.predictedDraft, result.soloAero * scenario.coefficient * snapshot.selected.savingFraction);
        close(scenario.difference, scenario.predictedDraft + 40);
    }
    const changed = calculateDraftComparison({...snapshot, rawDraft: 900});
    assert.deepEqual(changed.scenarios.map(value => value.predictedDraft),
        result.scenarios.map(value => value.predictedDraft), 'client watts must not fit the baseline');
    assert.ok(changed.scenarios.every(value => value.difference < 0));
    const missingClient = calculateDraftComparison({...snapshot, rawDraft: null});
    assert.ok(missingClient.scenarios.every(value => value.difference === null));
    const stopped = calculateDraftComparison(calculateSnapshot(equippedRider(1, {speed: 0}), []));
    assert.ok(stopped.scenarios.every(value => value.predictedDraft === 0 && value.difference === -100));
});

test('comparison identifies profile fallbacks and refuses unavailable equipment or invalid aero inputs', async () => {
    const {calculateSnapshot, calculateDraftComparison} = await load();
    const self = equippedRider(1);
    delete self.athlete.weight;
    delete self.athlete.height;
    const result = calculateDraftComparison(calculateSnapshot(self, []));
    assert.equal(result.weightFallback, true);
    assert.equal(result.heightFallback, true);
    close(result.soloAero, 173.61937730349985);
    self.athlete.weight = -20;
    assert.match(calculateDraftComparison(calculateSnapshot(self, [])).error, /positive rider/);
    assert.match(calculateDraftComparison(calculateSnapshot(rider(1), [])).error, /Equipment unavailable/);
    assert.match(calculateDraftComparison(calculateSnapshot(equippedRider(1, {speed: undefined}), [])).error, /Finite speed/);
    assert.match(calculateDraftComparison(calculateSnapshot(equippedRider(1, {activePowerUp: undefined}), [])).error,
        /power-up mode unavailable/);
});

test('pair calculation uses the 1.55m subject query offset and 1.3m candidate apex', async () => {
    const {pairGeometry} = await load();
    const pair = pairGeometry(rider(1), rider(2, {x: 200, y: 50, z: 100}));
    assert.equal(pair.status, 'included');
    close(pair.geometry.referenceDistance, Math.sqrt(5.25));
    close(pair.geometry.distance, Math.sqrt(1.4525));
    close(pair.geometry.queryDx, .45);
    const t = 1 - Math.sqrt(1.4525) / 14.85;
    const q = 1.75 / Math.hypot(1.75, .5);
    close(pair.geometry.q, q);
    close(pair.contribution, (.85 * t + .15 * t * t) * (q - .96) / .04);
    assert.equal(pairGeometry(rider(1), rider(2, {x: 200, heading: undefined})).status, 'unavailable');
    assert.equal(pairGeometry(rider(1, {heading: undefined}), rider(2, {x: 200})).status, 'unavailable');
    const aligned = pairGeometry(rider(1), rider(2, {x: 200}));
    close(aligned.geometry.distance, .45);
    close(aligned.contribution * 1.3, 1.2548760330578512);
});

test('distance/angular boundaries exclude, undefined vectors stay unavailable, and raw values are retained', async () => {
    const {pairGeometry} = await load();
    const subject = rider(1);
    const boundary = pairGeometry(subject, rider(2, {x: 1640}));
    assert.equal(boundary.status, 'excluded');
    close(boundary.geometry.distance, 14.85);
    const angleBoundary = pairGeometry(subject, rider(2, {x: 355, y: 96.25}));
    close(angleBoundary.geometry.q, .96);
    assert.equal(angleBoundary.status, 'excluded');
    assert.equal(pairGeometry(subject, rider(2, {x: 25})).status, 'unavailable');
    const outside = pairGeometry(subject, rider(2, {x: -200}));
    assert.equal(outside.status, 'excluded');
    assert.ok(outside.geometry.angular < 0, 'raw angular factor must not be clamped');
    const missing = rider(3, {z: NaN, draft: -50, heading: Infinity});
    const result = pairGeometry(subject, missing);
    assert.equal(result.status, 'unavailable');
    assert.ok(Number.isNaN(result.entry.state.z));
    assert.equal(result.entry.state.draft, -50);
    assert.equal(result.entry.state.heading, Infinity);
    assert.equal(pairGeometry(subject, rider(2, {x: 200, speed: 8})).status, 'excluded');
    assert.equal(pairGeometry(subject, rider(2, {x: 200, speed: 8.001})).status, 'included');
    assert.equal(pairGeometry(subject, rider(2, {x: 200, speed: undefined})).status, 'unavailable');
});

test('Sauce heading convention is consistent across four cardinal directions', async () => {
    const {pairGeometry} = await load();
    let reference;
    for (const [heading, x, y] of [[0, 200, 0], [90, 0, -200], [180, -200, 0], [270, 0, 200]]) {
        const pair = pairGeometry(rider(1, {heading}), rider(2, {heading, x, y}));
        assert.equal(pair.status, 'included');
        close(pair.geometry.q, 1);
        if (reference == null) reference = pair.contribution;
        else close(pair.contribution, reference);
    }
});

test('strongest-first sum, scaling, van and caps precede nonlinear aero scenarios', async () => {
    const {combineContributions} = await load();
    const rows = [.6, .9, .3].map((contribution, i) => ({
        entry: rider(i + 2), status: 'included', contribution,
    }));
    const normal = combineContributions(rows);
    assert.deepEqual(normal.terms.map(row => row.contribution), [.9, .6, .3]);
    assert.deepEqual(normal.terms.map(row => row.weight), [1, .5, .25]);
    close(normal.sum, 1.275);
    close(normal.uncapped, 1.6575);
    assert.equal(normal.score, 1.5);
    const boosted = combineContributions(rows, true);
    close(boosted.uncapped, 3.315);
    assert.equal(boosted.score, 1.7);
    const single = combineContributions([{...rows[0], contribution: 1}]);
    close(single.savingFraction, .398788416);
    close(single.aeroScenarios[1].netSavingVsNominal, .3386672576);
    close(single.aeroScenarios[1].savedVsNominal, .4386672576);
    const none = combineContributions([]);
    close(none.aeroScenarios[1].netSavingVsNominal, -.1);
    assert.equal(rows[0].rank, undefined, 'ranking must not mutate snapshot inputs');
});

test('all supplied riders are accounted for; duplicate/self/course/missing pairs cannot silently inflate totals', async () => {
    const {calculateSnapshot} = await load();
    const self = rider(1);
    const entries = [self, rider(2, {x: 200, worldTime: 9000}), rider('2', {x: 300}),
        rider(3, {courseId: 13}), rider(4, {z: undefined}), rider(5, {x: 99999}), null];
    const snapshot = calculateSnapshot(self, entries);
    assert.equal(snapshot.rows.length, entries.length);
    assert.equal(snapshot.normal.terms.length, 1);
    assert.equal(snapshot.normal.terms[0].entry.state.x, 300);
    assert.equal(snapshot.rows.filter(row => row.reason === 'Duplicate athlete ID').length, 1);
    assert.equal(snapshot.rows.filter(row => row.reason === 'Self').length, 1);
    assert.equal(snapshot.rows.filter(row => row.reason === 'Different course').length, 1);
    assert.equal(snapshot.partial, true);
    assert.equal(snapshot.supplied, 7);
    assert.equal(snapshot.rawDraft, 100);
    const many = Array.from({length: 80}, (_, i) => rider(i + 10, {x: 200}));
    assert.equal(calculateSnapshot(self, many).normal.terms.length, 80);
    assert.equal(calculateSnapshot(rider(1, {x: undefined}), []).selected, null);
    assert.equal(calculateSnapshot(rider(1, {sport: 'running'}), []).selected, null);
});

test('only an active van selects boost; unknown power-ups and asynchronous inputs are explicit', async () => {
    const {calculateSnapshot} = await load();
    const entry = rider(2, {x: 200});
    const holding = rider(1);
    holding.state.availablePowerUp = 'DRAFTBOOST';
    const normal = calculateSnapshot(holding, [entry]);
    assert.equal(normal.mode, 'normal');
    assert.equal(normal.selected.multiplier, 1);
    const active = calculateSnapshot(rider(1, {activePowerUp: 'DRAFTBOOST'}), [entry]);
    assert.equal(active.mode, 'van');
    assert.equal(active.selected.multiplier, 2);
    const unknown = calculateSnapshot(rider(1, {activePowerUp: undefined, draft: -40}), [entry]);
    assert.equal(unknown.selected, null);
    assert.equal(unknown.rawDraft, -40);
    assert.equal(calculateSnapshot(rider(1), [rider(2, {x: 200, worldTime: 9500})]).asynchronous, true);
    assert.equal(calculateSnapshot(rider(1), [rider(2, {x: 200, worldTime: undefined})]).asynchronous, true);
    assert.equal(normal.asynchronous, false);
});

test('store uses own newer samples, ignores out-of-order states, and clears on rider/course changes', async () => {
    const {TelemetryStore} = await load();
    const store = new TelemetryStore();
    store.updateSelf({...rider(1), watchingAthleteId: 99});
    store.updateNearby([rider(1, {x: 20, worldTime: 11000}), rider(2, {x: 200, worldTime: 11000})]);
    assert.equal(store.snapshot().subject.athleteId, 1);
    assert.equal(store.snapshot().subject.state.x, 20);
    store.updateNearby([rider(2, {x: 999, worldTime: 9000})]);
    assert.equal(store.snapshot().rows[0].entry.state.x, 200);
    store.updateSelf(rider(1, {x: -500, worldTime: 8000}));
    assert.equal(store.snapshot().subject.state.x, 20, 'a newer nearby self sample must persist when absent from the next nearby event');
    store.updateSelf(rider(1, {courseId: 13, worldTime: 1000}));
    assert.equal(store.snapshot().supplied, 0);
    store.updateNearby([rider(2, {courseId: 13, x: 200})]);
    store.updateSelf(rider(9));
    assert.equal(store.snapshot().subject.athleteId, 9);
    assert.equal(store.snapshot().supplied, 0);
    store.updateSelf(null);
    assert.equal(store.snapshot().subjectReady, false);
});

test('leader selection uses reference distance >1.65m, independently of query distance and contribution rank', async () => {
    const {TelemetryStore} = await load();
    const store = new TelemetryStore();
    store.updateSelf(rider(1));
    store.updateNearby([rider(2, {x: 165})]);
    assert.equal(store.snapshot().normal.terms.length, 1, 'near rider still contributes');
    assert.equal(store.snapshot().leader.athleteId, null, '1.65m boundary cannot select a new leader');
    assert.equal(store.snapshot().leader.active, null, 'no observed leader does not imply the client has no stored leader');
    store.updateNearby([rider(2, {x: 150, worldTime: 11000}), rider(3, {x: 300, worldTime: 11000})]);
    assert.equal(store.snapshot().normal.terms[0].entry.athleteId, 2);
    assert.equal(store.snapshot().leader.athleteId, 3);
    assert.equal(store.snapshot().leader.selection, 'selected');
    close(store.snapshot().leader.queryDistance, 1.45);
    assert.equal(store.snapshot().leader.active, true);
});

test('leader is retained inside 1.65m; missing positions never reuse a stale proximity check', async () => {
    const {TelemetryStore} = await load();
    const store = new TelemetryStore();
    store.updateSelf(rider(1));
    store.updateNearby([rider(2, {x: 200})]);
    assert.equal(store.snapshot().leader.active, true);
    store.updateNearby([rider(2, {x: 150, worldTime: 11000})]);
    assert.equal(store.snapshot().leader.athleteId, 2);
    assert.equal(store.snapshot().leader.selection, 'retained');
    close(store.snapshot().leader.referenceDistance, 1.5);
    close(store.snapshot().leader.queryDistance, .05);
    assert.equal(store.snapshot().leader.active, true);
    store.updateNearby([]);
    assert.equal(store.snapshot().leader.athleteId, 2);
    assert.equal(store.snapshot().leader.active, null);
    assert.equal(store.snapshot().leader.queryDistance, null);
    store.updateNearby([rider(2, {x: 150, z: undefined, worldTime: 12000})]);
    assert.equal(store.snapshot().leader.active, null);
    store.updateNearby([rider(3, {x: 250, worldTime: 13000})]);
    assert.equal(store.snapshot().leader.athleteId, 3, 'a new strongest selectable rider replaces the retained identity');
    store.updateSelf(rider(1, {heading: undefined, worldTime: 14000}));
    assert.equal(store.snapshot().leader.active, null);
    store.updateSelf(rider(1, {courseId: 13, worldTime: 15000}));
    assert.equal(store.snapshot().leader.athleteId, null);
    store.updateNearby([rider(3, {courseId: 13, x: 200, worldTime: 15000})]);
    assert.equal(store.snapshot().leader.athleteId, 3);
    store.updateSelf(rider(9));
    assert.equal(store.snapshot().leader.athleteId, null);
    store.updateSelf(rider(9, {sport: 'running'}));
    store.updateNearby([rider(4, {x: 200, sport: 'running'})]);
    assert.equal(store.snapshot().leader.athleteId, null, 'unsupported subject activity must not acquire a cycling draft leader');
});

test('close-draft estimate exposes strict draft threshold, inclusive proximity boundary and unknown inputs', async () => {
    const {TelemetryStore} = await load();
    const store = new TelemetryStore();
    store.updateSelf(rider(1));
    store.updateNearby([rider(2, {x: 485})]);
    close(store.snapshot().leader.queryDistance, 3.3);
    assert.equal(store.snapshot().leader.active, true);
    assert.equal(store.snapshot().leader.coefficient, 1.1);
    store.updateNearby([rider(2, {x: 486, worldTime: 11000})]);
    assert.equal(store.snapshot().leader.active, false);
    assert.equal(store.snapshot().leader.coefficient, 1);
    store.updateNearby([rider(2, {x: 200, worldTime: 12000})]);
    store.updateSelf(rider(1, {draft: 30, worldTime: 12000}));
    assert.equal(store.snapshot().leader.draftGate, false);
    assert.equal(store.snapshot().leader.active, false);
    store.updateSelf(rider(1, {draft: undefined, worldTime: 13000}));
    assert.equal(store.snapshot().leader.active, null);
    store.updateSelf(rider(1, {draft: -40, worldTime: 14000}));
    assert.equal(store.snapshot().leader.active, false);
    assert.equal(store.snapshot().rawDraft, -40);
});

async function harness() {
    const model = await load();
    const source = (await fs.readFile(path.join(__dirname, '..', 'mods',
        'sauce_mod_draft_walkthrough', 'draft-walkthrough.mjs'), 'utf8'))
        .replace(/^import .*;\r?\n/gm, '').replace(/^export /gm, '');
    function element() {
        const events = new Map();
        return {children: [], attributes: {}, textContent: '', className: '',
            classList: {toggle() {}},
            appendChild(child) { this.children.push(child); },
            replaceChildren() { this.children = []; },
            setAttribute(key, value) { this.attributes[key] = value; },
            addEventListener(name, callback) { events.set(name, callback); },
            click() { events.get('click')?.(); }};
    }
    const fields = new Map();
    const subscriptions = new Map();
    let now = 0;
    let tick, pagehide;
    const cleared = [];
    const errors = [];
    const rpc = {async getAthlete() { return equippedRider(1).athlete; }};
    const context = vm.createContext({
        ...model, structuredClone, console: {...console, error(...args) { errors.push(args); }},
        performance: {now: () => now},
        Common: {rpc, enableSentry() {}, initInteractionListeners() {},
            subscribe(name, callback) { subscriptions.set(name, callback); }},
        document: {querySelector(selector) {
            if (!fields.has(selector)) fields.set(selector, element());
            return fields.get(selector);
        }, createElement: element, createElementNS: element},
        requestAnimationFrame(callback) { callback(); },
        setInterval(callback, delay) { if (delay === 1000) tick = callback; return delay; },
        clearInterval(id) { cleared.push(id); },
        addEventListener(name, callback) { if (name === 'pagehide') pagehide = callback; },
    });
    vm.runInContext(source, context);
    vm.runInContext('main()', context);
    return {fields, subscriptions, context, pagehide, rpc, errors, cleared,
        refreshEquipment: () => vm.runInContext('refreshEquipment()', context),
        advance(ms) { now += ms; tick(); },
        snapshot: () => vm.runInContext('displayed', context)};
}

test('overlay preserves raw signed values, freezes/resumes, reports feed failures, and releases its timer', async () => {
    const h = await harness();
    const sendSelf = h.subscriptions.get('athlete/self');
    const sendNearby = h.subscriptions.get('nearby');
    const self = rider(1, {draft: -40});
    assert.equal(h.fields.get('.scenarios').children.length, 0, 'missing own inputs must not display zero-valued draft scenarios');
    sendSelf(self);
    const unsafe = rider(2, {x: 200});
    unsafe.athlete.sanitizedFullname = '<img src=x onerror=alert(1)>';
    sendNearby([unsafe]);
    assert.match(h.fields.get('.watts').textContent, /-40 W/);
    const rowButton = h.fields.get('.riders').children[0].children[0].children[0];
    assert.match(rowButton.textContent, /<img src=x onerror=alert\(1\)>/);
    assert.equal(rowButton.children.length, 0, 'rider names are text, never injected HTML');
    assert.equal(h.snapshot().normal.terms.length, 1);
    h.fields.get('.freeze').click();
    sendNearby([rider(2, {x: 600, worldTime: 11000})]);
    assert.equal(h.snapshot().rows[0].entry.state.x, 200);
    assert.match(h.fields.get('.status').textContent, /FROZEN/);
    assert.equal(h.fields.get('.freeze').attributes['aria-pressed'], 'true');
    h.fields.get('.freeze').click();
    assert.equal(h.snapshot().rows[0].entry.state.x, 600);
    sendNearby(null);
    assert.match(h.fields.get('.status').textContent, /Nearby feed unavailable/);
    assert.equal(h.snapshot().rows[0].entry.state.x, 600);
    sendNearby([]);
    assert.doesNotMatch(h.fields.get('.status').textContent, /Nearby feed unavailable/);
    h.advance(4000);
    assert.match(h.fields.get('.feed-age').textContent, /Stale feed/);
    sendSelf(null);
    assert.match(h.fields.get('.status').textContent, /Own rider.*unavailable/);
    h.pagehide();
    assert.deepEqual(h.cleared, [1000, 5000]);
});

test('final summary selects an estimated coefficient, keeps alternatives and labels missing or partial inputs', async () => {
    const h = await harness();
    const self = equippedRider(1);
    const sendSelf = h.subscriptions.get('athlete/self');
    const sendNearby = h.subscriptions.get('nearby');
    sendSelf(self);
    assert.match(h.fields.get('.watts').textContent, /calculated draft unavailable.*100 W/);
    sendNearby([rider(2, {x: 200})]);
    assert.match(h.fields.get('.watts').textContent, /Final calculated draft: [\d.]+ W.*aero x1.1.*100 W.*calculated - client/);
    const text = () => h.fields.get('.draft-comparison').children.map(child => child.textContent).join('\n');
    assert.match(text(), /Aero x1:/);
    assert.match(text(), /Aero x1.1:/);
    assert.match(text(), /173.6 W/);
    assert.match(text(), /assumed L5/);
    sendNearby([rider(2, {x: 200}), rider(3, {x: 300, heading: undefined})]);
    assert.match(h.fields.get('.watts').textContent, /partial estimate/);
    sendSelf(equippedRider(1, {draft: undefined, worldTime: 11000}));
    assert.match(h.fields.get('.watts').textContent, /coefficient unknown.*undefined W/);
    assert.match(text(), /calculated - client = unavailable/);
    sendSelf(equippedRider(1, {draft: -40, worldTime: 12000}));
    assert.match(h.fields.get('.watts').textContent, /aero x1\).*?-40 W.*\+[\d.]+ W/);
    sendSelf(equippedRider(1, {activePowerUp: undefined, worldTime: 13000}));
    assert.match(h.fields.get('.watts').textContent, /calculated draft unavailable/);
});

test('equipment refresh enables watts, persists through sparse metadata and exposes refresh failures', async () => {
    const h = await harness();
    h.subscriptions.get('athlete/self')(rider(1));
    h.subscriptions.get('nearby')([rider(2, {x: 200})]);
    assert.match(h.fields.get('.watts').textContent, /calculated draft unavailable/);
    await new Promise(resolve => setImmediate(resolve));
    assert.match(h.fields.get('.watts').textContent, /Final calculated draft: [\d.]+ W/);
    h.subscriptions.get('athlete/self')(rider(1, {worldTime: 11000}));
    assert.ok(h.snapshot().subject.athlete.equipment);
    h.rpc.getAthlete = async () => { throw new Error('test connection failure'); };
    await h.refreshEquipment();
    assert.match(h.fields.get('.status').textContent, /Equipment refresh failed.*test connection failure/);
    assert.match(h.fields.get('.watts').textContent, /Final calculated draft: [\d.]+ W/);
    assert.equal(h.errors.length, 1);
    h.rpc.getAthlete = async () => equippedRider(1).athlete;
    await h.refreshEquipment();
    assert.doesNotMatch(h.fields.get('.status').textContent, /Equipment refresh failed/);
    h.rpc.getAthlete = async () => { throw new Error('test connection failure'); };
    await h.refreshEquipment();
    h.subscriptions.get('athlete/self')(equippedRider(9));
    assert.doesNotMatch(h.fields.get('.status').textContent, /Equipment refresh failed/,
        'a new rider must not inherit another rider profile error');
});

test('an in-flight equipment response cannot overwrite a different rider profile', async () => {
    const h = await harness();
    let finish;
    h.rpc.getAthlete = () => new Promise(resolve => { finish = resolve; });
    h.subscriptions.get('athlete/self')(rider(1));
    h.subscriptions.get('athlete/self')(equippedRider(9));
    finish(equippedRider(1).athlete);
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(h.snapshot().subject.athleteId, 9);
    assert.equal(h.snapshot().subject.athlete.sanitizedFullname, 'Rider 9');
});

test('freezing the view does not pause leader tracking between unseen incoming snapshots', async () => {
    const h = await harness();
    const sendSelf = h.subscriptions.get('athlete/self');
    const sendNearby = h.subscriptions.get('nearby');
    sendSelf(rider(1));
    sendNearby([rider(2, {x: 200})]);
    assert.equal(h.snapshot().leader.athleteId, 2);
    h.fields.get('.freeze').click();
    sendNearby([rider(3, {x: 300, worldTime: 11000})]);
    sendNearby([rider(3, {x: 150, worldTime: 12000})]);
    assert.equal(h.snapshot().leader.athleteId, 2);
    h.fields.get('.freeze').click();
    assert.equal(h.snapshot().leader.athleteId, 3);
    assert.equal(h.snapshot().leader.selection, 'retained');
    assert.equal(h.snapshot().leader.active, true);
    assert.match(h.fields.get('.leader-summary').children[0].textContent, /estimated active/i);
});
