const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

function dashboardContext(globals = {}) {
    const context = vm.createContext({
        document: { addEventListener() {}, getElementById() { return null; } },
        window: { ZwiftRider: { url: url => `${url}${url.includes('?') ? '&' : '?'}zwift_id=7681059` } },
        ...globals,
    });
    const source = fs.readFileSync(path.join(__dirname, '../static/js/power_dashboard.js'), 'utf8');
    vm.runInContext(source.replace(/\ninit\(\);\s*$/, '\n'), context);
    return context;
}

test('matching segments rounds highest visible watts and CP regardless of display units or Morton model', () => {
    const context = dashboardContext();
    vm.runInContext(`
        durationsSec = [1, 300, 600, 1200];
        pinnedIndex = 1;
        powerUnit = 'W/kg';
        showMortonModel = false;
        activities = [
            { activity_id: 'one', weight_kg: 50, peak_watts: [900, 253.7, 230, 215] },
            { activity_id: 'two', weight_kg: 90, peak_watts: [800, 300, 280, 260] },
            { activity_id: 'hidden', peak_watts: [2000, 1500, 1400, 1300] },
        ];
        dividers = new Set([1, 2]);
        hiddenPartitions.add(partitionKey(2));
    `, context);
    assert.equal(context.pinnedSegmentPoint().power_w, 300);
    assert.equal(context.pinnedSegmentPoint().duration_sec, 300);
    const cp = context.pinnedSegmentPoint().critical_power_w;
    assert.equal(cp, Math.round(context.fitMortonModel([
        { duration: 300, power: 300 }, { duration: 600, power: 280 }, { duration: 1200, power: 260 },
    ], 900).cp));
    vm.runInContext('powerUnit = "W"; showMortonModel = true;', context);
    assert.equal(context.pinnedSegmentPoint().critical_power_w, cp);
    vm.runInContext('hiddenPartitions.add(partitionKey(1));', context);
    assert.equal(context.pinnedSegmentPoint().power_w, 254);
    vm.runInContext('hiddenPartitions.add(partitionKey(0));', context);
    assert.throws(() => context.pinnedSegmentPoint(), /No visible activity power/);
    vm.runInContext('pinnedIndex = null;', context);
    assert.throws(() => context.pinnedSegmentPoint(), /Pin a chart interval/);
});

test('matching segments reports missing CP fit instead of using a standing start', () => {
    const context = dashboardContext();
    vm.runInContext(`
        durationsSec = [1, 300];
        pinnedIndex = 1;
        activities = [{ activity_id: 'ride', peak_watts: [900, 300] }];
    `, context);
    assert.throws(() => context.pinnedSegmentPoint(), /critical-power fit requires/);
});

function matchingContext(fetch) {
    const elements = Object.fromEntries(['pinState', 'findMatchingSegmentBtn', 'matchingSegmentsDialog',
        'matchingSegmentsTable', 'matchingSegmentsBody', 'matchingSegmentsSummary', 'matchingSegmentsStatus']
        .map(id => [id, { children: [], classList: { toggle() {} },
            appendChild(child) { this.children.push(child); },
            showModal() { this.open = true; },
        }]));
    const context = dashboardContext({
        fetch,
        document: {
            getElementById: id => elements[id],
            createElement: tag => ({ tagName: tag, children: [],
                appendChild(child) { this.children.push(child); },
                setAttribute(name, value) { this[name] = value; },
            }),
        },
    });
    vm.runInContext(`
        durationsSec = [1, 300, 600, 1200];
        activities = [{ activity_id: 'ride', peak_watts: [900, 253.7, 230, 215] }];
        pinnedIndex = 1;
    `, context);
    return { context, elements };
}

test('matching popup posts the pinned point, renders completion, and resets button state', async () => {
    const requests = [];
    const { context, elements } = matchingContext(async (url, options) => {
        requests.push({ url, options });
        return { ok: true, json: async () => ({ weight_kg: 75, height_cm: 180, bike: 'All-rounder',
            critical_power_w: 200, initial_speed_mps: 10,
            matches: [{ segment_id: '1:-9223372027220687690', world_name: 'Watopia',
                segment_name: '<KOM>', completion_percent: 105.25 }] }) };
    });
    context.updatePinStateLabel();
    assert.equal(elements.findMatchingSegmentBtn.hidden, false);
    await context.findMatchingSegments();
    assert.equal(elements.matchingSegmentsDialog.open, true);
    assert.equal(requests[0].url, '/api/power_dashboard/matching_segments?zwift_id=7681059');
    assert.equal(requests[0].options.method, 'POST');
    assert.deepEqual(JSON.parse(requests[0].options.body), {
        power_w: 254, duration_sec: 300, critical_power_w: Math.round(context.visibleMortonFit(true).cp),
    });
    assert.match(elements.matchingSegmentsSummary.textContent, /Rolling start: 36.0 km\/h at Morton CP 200 W/);
    assert.deepEqual(elements.matchingSegmentsBody.children[0].children.map(cell => cell.textContent),
        ['Watopia', '<KOM>', '105.3%']);
    const links = elements.matchingSegmentsBody.children[0].children[1].children[0].children;
    assert.deepEqual(links.map(link => link.tagName), ['a', 'a', 'a']);
    assert.deepEqual(links.map(link => link.textContent), ['\u{1F5FA}\uFE0F', '\u{1F3C6}', '\u{1F4C8}']);
    assert.deepEqual(links.map(link => link.href), [
        '/surface-map?segment=1%3A-9223372027220687690',
        '/segment-prs?segment=1%3A-9223372027220687690&zwift_id=7681059',
        '/tt-pacing?segment=1%3A-9223372027220687690&zwift_id=7681059',
    ]);
    assert.deepEqual(links.map(link => link['aria-label']), [
        'View <KOM> on the surface map', 'View <KOM> in segment PRs',
        'Plan <KOM> in the TT pacing planner',
    ]);
    assert.equal(elements.findMatchingSegmentBtn.disabled, false);
    assert.equal(elements.matchingSegmentsTable.hidden, false);
    vm.runInContext('pinnedIndex = null;', context);
    context.updatePinStateLabel();
    assert.equal(elements.findMatchingSegmentBtn.hidden, true);
});

test('matching popup displays server errors instead of successful empty results', async () => {
    const { context, elements } = matchingContext(async () => ({
        ok: false, json: async () => ({ error: 'Current height and weight are required.' }),
    }));
    await context.findMatchingSegments();
    assert.match(elements.matchingSegmentsStatus.textContent, /Current height and weight are required/);
    assert.equal(elements.matchingSegmentsTable.hidden, true);
    assert.equal(elements.findMatchingSegmentBtn.disabled, false);
});

test('matching popup explains when no segments are in the completion range', async () => {
    const { context, elements } = matchingContext(async () => ({
        ok: true, json: async () => ({
            matches: [], critical_power_w: 200, initial_speed_mps: 10,
            weight_kg: 75, height_cm: 180, bike: 'All-rounder',
        }),
    }));
    await context.findMatchingSegments();
    assert.match(elements.matchingSegmentsStatus.textContent, /No segments match the 90–110% completion range/);
    assert.equal(elements.matchingSegmentsTable.hidden, true);
});

test('per-activity power requests include the active rider ID', async () => {
    const requests = [];
    const context = dashboardContext({
        fetch: async url => {
            requests.push(url);
            return { ok: true, json: async () => ({ has_power: true, peak_watts: [900] }) };
        },
    });
    const data = await context.fetchActivityCurve({ activity_id: '2260150967800512560' });
    assert.deepEqual(requests, ['/api/power_dashboard/activity/2260150967800512560?zwift_id=7681059']);
    assert.equal(data.has_power, true);
});

test('Morton fit recovers known parameters with a fixed peak power', () => {
    const context = dashboardContext();
    const cp = 300;
    const wPrime = 20000;
    const peakPower = 1200;
    const timeConstant = wPrime / (peakPower - cp);
    const points = [300, 600, 1200].map(duration => ({
        duration, power: cp + wPrime / (duration + timeConstant),
    }));
    const fit = context.fitMortonModel(points, peakPower);
    assert.ok(Math.abs(fit.cp - cp) < 0.001);
    assert.ok(Math.abs(fit.wPrime - wPrime) < 0.1);
    assert.equal(fit.peakPower, peakPower);
});

test('Morton overlay uses the visible 1-second peak and covers one second through one hour', () => {
    const context = dashboardContext();
    vm.runInContext(`
        durationsSec = [1, 5, 60, 300, 600, 1200, 3600, 7200];
        activities = [
            { activity_id: 'visible', peak_watts: durationsSec.map(duration => duration === 1 ? 1200 : 300 + 20000 / (duration + 20000 / 900)) },
            { activity_id: 'hidden', peak_watts: durationsSec.map(() => 2000) },
        ];
        dividers = new Set([1]);
        hiddenPartitions.add(partitionKey(1));
        showMortonModel = true;
    `, context);
    const dataset = context.buildMortonDataset();
    assert.equal(dataset.label, 'Morton model (adaptive upper envelope)');
    assert.equal(dataset.data.length, 8);
    assert.ok(Math.abs(dataset.data[0].y - (300 + 20000 / (1 + 20000 / 900))) < 0.001);
    assert.ok(Math.abs(dataset.data[1].y - (300 + 20000 / (5 + 20000 / 900))) < 0.001);
    assert.ok(Math.abs(dataset.data[6].y - (300 + 20000 / (3600 + 20000 / 900))) < 0.001);
    assert.equal(dataset.data[7].y, null);
    assert.equal(vm.runInContext('activities[0].peak_watts[0]', context), 1200);
    vm.runInContext('powerUnit = "W/kg"; activities[0].weight_kg = 75;', context);
    assert.ok(Math.abs(context.buildMortonDataset().data[6].y - dataset.data[6].y / 75) < 0.001);
    vm.runInContext('activities[0].peak_watts[0] = null;', context);
    assert.equal(context.buildMortonDataset(), null);
});

test('Morton fit omits unavailable or incompatible inputs without clipping raw data', () => {
    const context = dashboardContext();
    assert.equal(context.fitMortonModel([{ duration: 300, power: 400 }, { duration: 600, power: null }], 1200), null);
    assert.equal(context.fitMortonModel([{ duration: 300, power: 400 }, { duration: 600, power: 350 }], null), null);
    assert.equal(context.fitMortonModel([{ duration: 300, power: 1400 }, { duration: 600, power: 350 }], 1200), null);
});

function irregularEffortCurve() {
    const cp = 300;
    const wPrime = 20000;
    const peakPower = 1200;
    const model = duration => cp + wPrime / (duration + wPrime / (peakPower - cp));
    const efforts = [210, 510, 1560];
    const points = [];
    for (let duration = 120; duration <= 3600; duration += 30) {
        const power = Math.max(...efforts.map(effort => model(effort) * Math.min(1, effort / duration)));
        points.push({ duration, power });
    }
    return { cp, wPrime, peakPower, model, efforts, points };
}

test('adaptive Morton fit recovers irregular maximal efforts rather than fixed-duration underestimates', () => {
    const context = dashboardContext();
    const { cp, wPrime, peakPower, efforts, points } = irregularEffortCurve();
    const fit = context.fitMortonModel(points, peakPower);
    const fixed = context.fitMortonModel(points.filter(point => [300, 600, 1200].includes(point.duration)), peakPower);
    assert.ok(Math.abs(fit.cp / cp - 1) < 0.05, `CP ${fit.cp}`);
    assert.ok(Math.abs(fit.wPrime / wPrime - 1) < 0.15, `W' ${fit.wPrime}`);
    assert.ok(Math.abs(fit.cp - cp) < Math.abs(fixed.cp - cp));
    assert.equal(fit.supports.length, 3);
    for (const support of fit.supports) {
        assert.ok(efforts.some(duration => Math.abs(Math.log(support.duration / duration)) < 0.15),
            `Supporting duration ${support.duration}`);
    }
});

test('weaker long-duration records do not pull the fit below maximal efforts ending at 16 minutes', () => {
    const context = dashboardContext();
    const { cp, wPrime, peakPower, model } = irregularEffortCurve();
    const efforts = [240, 720, 960];
    const points = Array.from({ length: 117 }, (_, index) => {
        const duration = 120 + index * 30;
        const power = Math.max(...efforts.map(effort => model(effort) * Math.min(1, effort / duration)));
        return { duration, power };
    });
    const fit = context.fitMortonModel(points, peakPower);
    for (const duration of efforts) {
        const prediction = fit.cp + fit.wPrime / (duration + fit.timeConstant);
        assert.ok(prediction >= model(duration) * 0.995, `Underpredicted maximal ${duration}s effort: ${prediction}`);
    }
    assert.ok(Math.abs(fit.cp / cp - 1) < 0.01, `CP ${fit.cp}`);
    assert.ok(Math.abs(fit.wPrime / wPrime - 1) < 0.03, `W' ${fit.wPrime}`);
});

test('adaptive fit balances sampling density and is invariant to power units', () => {
    const context = dashboardContext();
    const { model, peakPower } = irregularEffortCurve();
    const powerAt = duration => model(duration) * (duration >= 330 && duration <= 450 ? 0.85 : 1);
    const points = Array.from({ length: 117 }, (_, index) => {
        const duration = 120 + index * 30;
        return { duration, power: powerAt(duration) };
    });
    const dense = [...points];
    for (let duration = 331; duration < 450; duration++) {
        if (duration % 30 !== 0) dense.push({ duration, power: powerAt(duration) });
    }
    const fit = context.fitMortonModel(points, peakPower);
    const sampled = context.fitMortonModel(dense, peakPower);
    assert.ok(Math.abs(sampled.cp / fit.cp - 1) < 0.01);
    assert.ok(Math.abs(sampled.wPrime / fit.wPrime - 1) < 0.02);
    const scaled = context.fitMortonModel(dense.map(point => ({ ...point, power: point.power / 75 })), peakPower / 75);
    assert.ok(Math.abs(scaled.cp * 75 - sampled.cp) < 0.001);
    assert.ok(Math.abs(scaled.wPrime * 75 - sampled.wPrime) < 0.1);
});

test('adaptive fit reports missing long coverage, finite-model failures, and incompatible raw data', () => {
    const context = dashboardContext();
    const { model, peakPower } = irregularEffortCurve();
    const points = [120, 210, 300, 510, 840].map(duration => ({ duration, power: model(duration) }));
    const fit = context.fitMortonModel(points, peakPower);
    assert.match(fit.warnings.join(' '), /15.*60.*CP.*uncertain/);
    assert.equal(context.fitMortonModel([{ duration: 120, power: 400 }, { duration: 120, power: 390 }], peakPower), null);
    assert.equal(context.fitMortonModel([{ duration: 120, power: -20 }, { duration: 900, power: 300 }], peakPower), null);
    assert.equal(context.fitMortonModel([{ duration: 120, power: 300 }, { duration: 900, power: 400 }], peakPower), null);
});

test('adaptive fit stays stable when maximal efforts move across band boundaries', () => {
    const context = dashboardContext();
    const { cp, wPrime, peakPower, model } = irregularEffortCurve();
    const fits = [[299, 899, 1700], [301, 901, 1700]].map(efforts => {
        const durations = [...new Set([...Array.from({ length: 117 }, (_, index) => 120 + index * 30), ...efforts])];
        return context.fitMortonModel(durations.map(duration => ({
            duration,
            power: Math.max(...efforts.map(effort => model(effort) * Math.min(1, effort / duration))),
        })), peakPower);
    });
    for (const fit of fits) {
        assert.ok(Math.abs(fit.cp / cp - 1) < 0.05, `CP ${fit.cp}`);
        assert.ok(Math.abs(fit.wPrime / wPrime - 1) < 0.15, `W' ${fit.wPrime}`);
    }
    assert.ok(Math.abs(fits[0].cp / fits[1].cp - 1) < 0.03);
    assert.ok(Math.abs(fits[0].wPrime / fits[1].wPrime - 1) < 0.05);
});

test('visible model measures sensitivity by removing whole supporting activities and uses backup efforts', () => {
    const context = dashboardContext();
    vm.runInContext(`
        durationsSec = [1, 120, 210, 300, 510, 900, 1560, 3600];
        const curve = durationsSec.map(duration => duration === 1 ? 1200 : 300 + 20000 / (duration + 20000 / 900));
        activities = [
            { activity_id: 'best', peak_watts: curve },
            { activity_id: 'backup', peak_watts: curve.map(value => value * 0.99) },
        ];
    `, context);
    const backed = context.visibleMortonAnalysis();
    assert.ok(backed.fit.sensitivity.cp < 0.02);
    assert.ok(backed.fit.sensitivity.wPrime < 0.02);
    assert.equal(backed.fit.sensitivity.unavailable, false);
    vm.runInContext('activities[1].peak_watts = activities[1].peak_watts.map(value => value * 0.6);', context);
    const unstable = context.visibleMortonAnalysis();
    assert.match(unstable.fit.warnings.join(' '), /Sensitive to removing/);
    vm.runInContext('dividers = new Set([1]); hiddenPartitions.add(partitionKey(1));', context);
    assert.equal(context.visibleMortonAnalysis().fit.sensitivity.unavailable, true);
    vm.runInContext('activities[0].peak_watts[2] = -20;', context);
    const invalid = context.visibleMortonAnalysis();
    assert.equal(invalid.fit, null);
    assert.match(invalid.error, /positive.*below.*1-second/);
    assert.equal(vm.runInContext('activities[0].peak_watts[2]', context), -20);
});

test('chart exposes observed support markers, coverage, loading status, and explicit fit errors', () => {
    const status = { classList: { toggle() {} } };
    const context = dashboardContext({
        document: { getElementById: id => id === 'mortonModelStatus' ? status : null },
    });
    vm.runInContext(`
        durationsSec = [1, 120, 210, 300, 510, 840];
        activities = [{ activity_id: 'ride', status: 'loading',
            peak_watts: durationsSec.map(duration => duration === 1 ? 1200 : 300 + 20000 / (duration + 20000 / 900)) }];
        showMortonModel = true;
    `, context);
    const datasets = context.buildChartDatasets();
    const model = datasets.find(dataset => dataset.mortonFit);
    const markers = datasets.find(dataset => dataset.label === 'Morton supporting efforts');
    assert.equal(markers.data.length, datasets[0].data.length);
    assert.equal(markers.data.filter(point => point.y !== null).length, 2);
    for (const point of model.mortonFit.supports) {
        assert.equal(markers.data.find(marker => marker.x === point.duration).y, point.power);
    }
    assert.equal(status.hidden, false);
    assert.match(status.textContent, /Supporting durations:.*3:30.*8:30/);
    assert.match(status.textContent, /No 15-60 min data: CP is uncertain/);
    assert.match(status.textContent, /Provisional while activities load/);
    vm.runInContext('activities[0].status = "loaded";', context);
    context.buildChartDatasets();
    assert.doesNotMatch(status.textContent, /while activities load/);
    assert.match(status.textContent, /stability is unknown/);
    vm.runInContext('activities[0].peak_watts[1] = -20;', context);
    const invalid = context.buildChartDatasets();
    assert.equal(invalid.length, 1);
    assert.equal(invalid[0].data[1].y, -20);
    assert.match(status.textContent, /Morton model unavailable:.*positive.*below/);
    vm.runInContext('showMortonModel = false;', context);
    context.buildChartDatasets();
    assert.equal(status.hidden, true);
    assert.equal(status.textContent, '');
});

function inspectContext() {
    function element() {
        return {
            children: [], style: {}, textContent: '',
            set innerHTML(html) { this.html = html; this.children = []; },
            get innerHTML() { return this.html || ''; },
            appendChild(child) { this.children.push(child); },
            addEventListener(event, callback) { this[event] = callback; },
        };
    }
    const elements = Object.fromEntries(['partitionMetrics', 'selectedInterval', 'selectedIntervalLabel',
        'criticalPowerToggle'].map(id => [id, element()]));
    const context = dashboardContext({
        document: {
            getElementById(id) { return elements[id]; },
            createElement: element,
            querySelectorAll() { return []; },
        },
    });
    return { context, elements };
}

test('inspect panel reuses activity actions for the winning point in each visible group', () => {
    const { context, elements } = inspectContext();
    vm.runInContext(`
        durationsSec = [1, 300];
        activities = [
            { activity_id: 'ride', name: 'Ride', peak_watts: [900, 200] },
            { activity_id: 'race', name: 'Race', peak_watts: [800, 300], is_race: true, event_id: 'event' },
            { activity_id: 'hidden', name: 'Hidden', peak_watts: [2000, 1000] },
            { activity_id: 'empty', name: 'Empty', peak_watts: [null, null] },
        ];
        dividers = new Set([2, 3]);
        hiddenPartitions.add(partitionKey(2));
    `, context);
    context.updateInspectPanel(1);
    const rows = elements.partitionMetrics.children;
    assert.equal(rows.length, 2);
    const details = rows[0].children[1];
    assert.equal(details.children[1].textContent, 'Race');
    assert.equal(details.children[3].innerHTML, context.actionsCellHtml({
        activity_id: 'race', is_race: true, event_id: 'event',
    }));
    assert.equal(rows[1].children[1].children.length, 3);

    context.updateInspectPanel(0);
    const actions = elements.partitionMetrics.children[0].children[1].children[3].innerHTML;
    assert.match(actions, /bike-comparison\?activity_id=ride/);
    assert.match(actions, /www.zwift.com\/activity\/ride/);
    assert.doesNotMatch(actions, /race-replay|zwiftpower/);
});

test('inspect panel shows the plotted Morton prediction and three parameters in the selected units', () => {
    const { context, elements } = inspectContext();
    vm.runInContext(`
        durationsSec = [1, 300, 600, 1200, 7200];
        activities = [{ activity_id: 'ride', weight_kg: 75,
            peak_watts: durationsSec.map(duration => duration === 1 ? 1200 : 300 + 20000 / (duration + 20000 / 900)) }];
        showMortonModel = true;
        powerCurveChart = { data: { datasets: buildChartDatasets() } };
    `, context);
    context.updateInspectPanel(1);
    function modelDetails() {
        const row = elements.partitionMetrics.children.at(-1);
        assert.equal(row.className, 'partition-metric-row morton-metric-row');
        return {
            prediction: row.children[0].children[1].textContent,
            parameters: row.children[1].children[1].children.flatMap(parameter => {
                assert.equal(parameter.className, 'morton-parameter');
                assert.equal(parameter.children.length, 2);
                return parameter.children.map(child => child.textContent);
            }),
        };
    }
    assert.equal(modelDetails().prediction, context.formatPower(context.buildMortonDataset().data[1].y));
    assert.deepEqual(modelDetails().parameters, ['CP', '300 W', "W'", '20.0 kJ', 'Pmax', '1200 W']);
    context.updateInspectPanel(4);
    assert.equal(modelDetails().prediction, '\u2014');

    vm.runInContext('powerUnit = "W/kg"; powerCurveChart.data.datasets = buildChartDatasets();', context);
    context.updateInspectPanel(1);
    assert.deepEqual(modelDetails().parameters, ['CP', '4.00 W/kg', "W'", '266.7 J/kg', 'Pmax', '16.00 W/kg']);
    vm.runInContext('activities[0].peak_watts[0] = null; powerCurveChart.data.datasets = buildChartDatasets();', context);
    context.updateInspectPanel(1);
    assert.equal(elements.partitionMetrics.children.length, 1);
});

test('Morton toggle immediately refreshes the pinned interval in the inspect panel', () => {
    const { context, elements } = inspectContext();
    vm.runInContext(`
        durationsSec = [1, 300, 600, 1200];
        activities = [{ activity_id: 'ride', peak_watts: [1200, 360, 330, 315] }];
        pinnedIndex = 2;
        powerCurveChart = { data: { datasets: [] }, update() {} };
    `, context);
    context.bindControls();
    elements.criticalPowerToggle.checked = true;
    elements.criticalPowerToggle.change();
    assert.equal(elements.partitionMetrics.children.length, 2);
    assert.equal(elements.selectedInterval.textContent, '00:10:00');
    elements.criticalPowerToggle.checked = false;
    elements.criticalPowerToggle.change();
    assert.equal(elements.partitionMetrics.children.length, 1);
});

test('progressive loading updates only the changed row and preserves partition cells', () => {
    const cells = Array.from({ length: 9 }, () => ({
        textContent: 'unchanged', innerHTML: '',
        insertAdjacentHTML(position, html) { this.innerHTML += html; },
    }));
    const row = { cells };
    const context = dashboardContext({
        document: { getElementById(id) {
            assert.equal(id, 'power-activity-1');
            return row;
        } },
    });
    vm.runInContext(`
        activities = [{}, {
            activity_id: 'race', name: 'Zwift - Test Race in Watopia',
            status: 'cached', avg_power: 250, avg_hr: 160,
            is_race: true, event_id: 'event',
        }];
        renderActivityList = () => { throw new Error('Full table rebuild'); };
    `, context);
    context.updateActivityRow(1);
    assert.equal(cells[0].textContent, 'unchanged');
    assert.equal(cells[1].textContent, 'unchanged');
    assert.equal(cells[2].textContent, 'Test Race');
    assert.match(cells[2].innerHTML, /badge-race/);
    assert.equal(cells[5].textContent, '250 W');
    assert.equal(cells[6].textContent, '160 bpm');
    assert.match(cells[7].innerHTML, /Cached/);
    assert.match(cells[8].innerHTML, /race-replay/);
    assert.match(cells[8].innerHTML, /events.php\?zid=event/);
});

test('large cached loads yield between bounded batches without fetching or changing raw values', async () => {
    const timers = [];
    const updated = [];
    const summaries = [];
    const frames = [];
    let now = 0;
    const context = dashboardContext({
        setTimeout(callback) { timers.push(callback); },
        performance: { now() { return now++; } },
        requestAnimationFrame(callback) { frames.push(callback); },
        localStorage: { getItem() {
            return JSON.stringify({ durations_sec: [1, 300], data: {
                has_power: true, peak_watts: [2500, -20], avg_power: -10,
                avg_hr: 160, weight_kg: 75, is_race: true, event_id: 'event',
            } });
        } },
        fetch() { throw new Error('Cached activities must not fetch'); },
        updated, summaries,
    });
    vm.runInContext(`
        durationsSec = [1, 300];
        activities = Array.from({ length: 250 }, (_, index) => ({ activity_id: String(index), status: 'pending' }));
        updateActivityRow = index => updated.push(index);
        updateLoadSummary = loaded => summaries.push(loaded);
    `, context);
    const loading = context.loadAllActivities();
    assert.equal(updated.length, 0);
    let yields = 0;
    while (timers.length) {
        const before = updated.length;
        timers.shift()();
        await Promise.resolve();
        assert.ok(updated.length - before <= 50);
        yields += 1;
    }
    await loading;
    assert.ok(yields > 1);
    assert.equal(updated.length, 250);
    assert.equal(new Set(updated).size, 250);
    assert.equal(summaries.at(-1), 250);
    assert.equal(frames.length, 1);
    assert.equal(vm.runInContext('activities.every(activity => activity.status === "cached")', context), true);
    assert.deepEqual(Array.from(vm.runInContext('activities[249].peak_watts', context)), [2500, -20]);
    assert.equal(vm.runInContext('activities[249].avg_power', context), -10);
});

test('progressive loading still fetches cache misses and continues after failed activities', async () => {
    const requests = [];
    const writes = [];
    const removals = [];
    const updates = [];
    const summaries = [];
    const context = dashboardContext({
        setTimeout(callback) { callback(); },
        performance: { now() { return 0; } },
        requestAnimationFrame() {},
        localStorage: {
            getItem(key) {
                if (key.endsWith('nodata')) {
                    return JSON.stringify({ durations_sec: [1], data: { has_power: false, peak_watts: [null] } });
                }
                return key.endsWith('invalid') ? '{broken' : null;
            },
            setItem(key, value) { writes.push([key, JSON.parse(value)]); },
            removeItem(key) { removals.push(key); },
        },
        async fetch(url) {
            requests.push(url);
            return {
                status: new URL(url, 'http://localhost').pathname.endsWith('failed') ? 500 : 200,
                ok: !new URL(url, 'http://localhost').pathname.endsWith('failed'),
                async json() { return { has_power: true, peak_watts: [900], avg_power: 250 }; },
            };
        },
        updates, summaries,
    });
    vm.runInContext(`
        durationsSec = [1];
        activities = ['nodata', 'miss', 'failed', 'invalid'].map(activity_id => ({ activity_id, status: 'pending' }));
        updateActivityRow = index => updates.push([index, activities[index].status]);
        updateLoadSummary = loaded => summaries.push(loaded);
    `, context);
    await context.loadAllActivities();
    assert.deepEqual(Array.from(vm.runInContext('activities.map(activity => activity.status)', context)),
        ['loaded', 'loaded', 'error', 'loaded']);
    assert.equal(requests.length, 4);
    assert.equal(writes.length, 3);
    assert.deepEqual(removals, ['powerDashboardCurveV2::nodata']);
    assert.deepEqual(updates.map(update => Array.from(update)), [
        [0, 'loading'], [0, 'loaded'], [1, 'loading'], [1, 'loaded'],
        [2, 'loading'], [2, 'error'], [3, 'loading'], [3, 'loaded'],
    ]);
    assert.deepEqual(summaries, [4]);
});

test('only curves containing actual numeric power are cached or reused', () => {
    const entries = new Map();
    const context = dashboardContext({
        localStorage: {
            getItem(key) { return entries.get(key) ?? null; },
            setItem(key, value) { entries.set(key, value); },
            removeItem(key) { entries.delete(key); },
        },
    });
    vm.runInContext('durationsSec = [1, 300];', context);
    const invalid = [
        { has_power: false, peak_watts: [null, null] },
        { has_power: false, peak_watts: [900, 250] },
        { has_power: true, peak_watts: [null, null] },
        { has_power: true, peak_watts: [] },
        { has_power: true },
        { has_power: true, peak_watts: ['900', null] },
    ];
    for (const data of invalid) {
        context.cacheActivityCurve('ride', data);
        assert.equal(entries.size, 0);
        const key = context.powerCurveCacheKey('ride');
        entries.set(key, JSON.stringify({ durations_sec: [1, 300], data }));
        assert.equal(context.readCachedActivityCurve('ride'), null);
        assert.equal(entries.has(key), false);
        const activity = {};
        context.applyActivityCurveData(activity, data);
        assert.equal(activity.status, 'nodata');
    }
    for (const peak_watts of [[0, null], [-20, null], [2500, 300]]) {
        context.cacheActivityCurve('ride', { has_power: true, peak_watts });
        assert.deepEqual(Array.from(context.readCachedActivityCurve('ride').peak_watts), peak_watts);
        entries.clear();
    }
});

test('activities without power are fetched again and cached once power becomes available', async () => {
    const entries = new Map();
    let requests = 0;
    const context = dashboardContext({
        setTimeout(callback) { callback(); },
        performance: { now() { return 0; } },
        requestAnimationFrame() {},
        localStorage: {
            getItem(key) { return entries.get(key) ?? null; },
            setItem(key, value) { entries.set(key, value); },
            removeItem(key) { entries.delete(key); },
        },
        async fetch() {
            requests += 1;
            return {
                status: 200, ok: true,
                async json() {
                    return requests === 1
                        ? { has_power: false, peak_watts: [null] }
                        : { has_power: true, peak_watts: [900] };
                },
            };
        },
    });
    vm.runInContext(`
        durationsSec = [1];
        activities = [{ activity_id: 'ride', status: 'pending' }];
        updateActivityRow = () => {};
        updateLoadSummary = () => {};
    `, context);
    await context.loadAllActivities();
    assert.equal(vm.runInContext('activities[0].status', context), 'nodata');
    assert.equal(entries.size, 0);
    await context.loadAllActivities();
    assert.equal(vm.runInContext('activities[0].status', context), 'loaded');
    assert.equal(entries.size, 1);
    await context.loadAllActivities();
    assert.equal(vm.runInContext('activities[0].status', context), 'cached');
    assert.equal(requests, 2);
});