const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

function tableContext() {
    const tbody = { innerHTML: '', querySelectorAll: () => [] };
    const context = vm.createContext({
        document: { getElementById: () => tbody },
        raceData: { riders: [], finish_line_km: 1 },
        riderLookup: {},
        currentTime: 10, selectedRank: null, checkedRanks: new Set(),
        hideLateJoiners: false, showWkg: false, sortField: 'draft', sortAsc: true,
        CATEGORY_COLORS: {},
        get1MinPower: () => NaN, getNormalizedPower: () => NaN,
    });
    const source = fs.readFileSync(path.join(__dirname, '../static/js/race_replay.js'), 'utf8');
    for (const [start, end] of [
        ['function getRiderPositions(t) {', '// Zoom helpers'],
        ['function updateRiderTable(positions) {', '// Charts — Elevation Profile'],
        ['function formatPower(watts, weightKg) {', '// Race Efficiency table'],
    ]) {
        vm.runInContext(source.slice(source.indexOf(start), source.indexOf(end)), context);
    }
    return { context, tbody };
}

function position(rank, draft, weight = 75) {
    return {
        rank, name: `Rider ${rank}`, position: rank, distance_km: .1,
        speed_kmh: 36, power_watts: 250, weight_kg: weight, draft_watts: draft,
    };
}

test('no-drafting replay initializes raw draft samples and shows race efficiency', () => {
    const { context } = tableContext();
    const elements = new Map();
    let rendered = false;
    context.document.getElementById = id => {
        if (!elements.has(id)) elements.set(id, { style: {} });
        return elements.get(id);
    };
    Object.assign(context, {
        updatePowerPlayLink() {},
        showRouteSegments: false,
        location: { hostname: 'example.com' },
        chartMode: 'riders',
        renderEfficiencyTable() { rendered = true; },
    });
    const source = fs.readFileSync(path.join(__dirname, '../static/js/race_replay.js'), 'utf8');
    vm.runInContext(source.slice(
        source.indexOf('function initRaceData(data) {'),
        source.indexOf('    // Initialize map if map config is available'),
    ) + '}', context);
    context.initRaceData({
        no_drafting: true, min_time: 0, finish_line_km: 1,
        equipment_physics: 'Event-assigned equipment: 3.970 kg',
        physics_warnings: ['Settings warning'],
        riders: [{
            rank: 1, name: 'Rider', time_sec: [0, 1, 2], distance_km: [0, .01, .02],
            altitude_m: [], speed_kmh: [], power_watts: [], hr_bpm: [],
            efficiency: { draft_watts: [-1200, null, 1200] },
        }],
    });
    const series = context.riderLookup[1].draft_watts;
    assert.equal(series[0], -1200);
    assert.ok(Number.isNaN(series[1]));
    assert.equal(series[2], 1200);
    assert.equal(elements.get('efficiency-panel').style.display, 'block');
    assert.equal(rendered, true);
    assert.equal(elements.get('efficiency-subtitle').textContent,
        'Event-assigned equipment: 3.970 kg. Settings warning');
});

test('current draft renders raw signed watts, sorts numerically, and leaves missing data last', () => {
    const { context, tbody } = tableContext();
    const positions = [position(1, NaN), position(2, 1200), position(3, -1200),
        { ...position(4, 99), no_data: true }];
    context.updateRiderTable(positions);
    assert.deepEqual([...tbody.innerHTML.matchAll(/<tr[^>]*data-rank="(\d+)"/g)].map(m => +m[1]), [3, 2, 1, 4]);
    assert.match(tbody.innerHTML, /col-draft">-1200W</);
    assert.match(tbody.innerHTML, /col-draft">1200W</);
    assert.equal((tbody.innerHTML.match(/col-draft">—</g) || []).length, 2);

    context.sortAsc = false;
    context.updateRiderTable(positions);
    assert.deepEqual([...tbody.innerHTML.matchAll(/<tr[^>]*data-rank="(\d+)"/g)].map(m => +m[1]), [2, 3, 1, 4]);
});

test('draft display and sorting follow the W/kg toggle', () => {
    const { context, tbody } = tableContext();
    context.showWkg = true;
    context.updateRiderTable([position(1, 100, 50), position(2, 150, 100)]);
    assert.match(tbody.innerHTML, /col-draft">1.5 W\/kg</);
    assert.match(tbody.innerHTML, /col-draft">2.0 W\/kg</);
    assert.deepEqual([...tbody.innerHTML.matchAll(/<tr[^>]*data-rank="(\d+)"/g)].map(m => +m[1]), [2, 1]);
});

test('playback samples current draft at the rider clock, including finish and missing telemetry', () => {
    const { context, tbody } = tableContext();
    context.raceData.riders = [{ rank: 1, name: 'Rider', finish_time_sec: 11 }];
    context.riderLookup[1] = {
        start_offset_sec: 0, min_time: 10, max_time: 12, weight_kg: 75,
        time_sec: [10, 11, 12], distance_km: [.1, .2, .3],
        draft_watts: [-75, 1200, NaN],
    };
    assert.equal(context.getRiderPositions(10.5)[0].draft_watts, -75);
    assert.equal(context.getRiderPositions(12)[0].draft_watts, 1200);
    context.raceData.riders[0].finish_time_sec = null;
    assert.ok(Number.isNaN(context.getRiderPositions(12)[0].draft_watts));
    context.updateRiderTable(context.getRiderPositions(12));
    assert.match(tbody.innerHTML, /col-draft">—</);
    context.riderLookup[1].draft_watts = null;
    assert.ok(Number.isNaN(context.getRiderPositions(10)[0].draft_watts));
    context.riderLookup[1].distance_km = [NaN, NaN, NaN];
    context.riderLookup[1].draft_watts = [99, 99, 99];
    assert.ok(Number.isNaN(context.getRiderPositions(10)[0].draft_watts));
});
