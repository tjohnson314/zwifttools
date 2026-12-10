const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

function element() {
    const listeners = {};
    const classes = new Set();
    return {
        children: [], attributes: {}, disabled: true, textContent: '', value: '',
        classList: {
            toggle(name, active) { if (active) classes.add(name); else classes.delete(name); },
            contains(name) { return classes.has(name); },
        },
        addEventListener(name, callback) { listeners[name] = callback; },
        click() { listeners.click(); },
        change() { listeners.change(); },
        input() { listeners.input(); },
        setAttribute(name, value) { this.attributes[name] = value; },
        set innerHTML(value) {
            this.children = [];
            this.input = element();
            this.input.checked = value.includes('checked');
        },
        querySelector() { return this.input; },
        appendChild(child) { this.children.push(child); },
    };
}

async function chartContext({ bike = 'road', failure = false, contourFailure = false } = {}) {
    const referenceFrame = { type: 'STANDARD', cda: 0.012, weight: 5050 };
    const referenceWheel = { cda: 0, cdaTT: -0.01, weight: 2350 };
    const wheel = { id: 'wheel', name: 'Wheel', cda: 0.001, cdaTT: -0.004, weight: 2000, default: true };
    const datasets = {
        '/api/top_performers': {
            referenceFrame, referenceWheel, wheels: [wheel],
            frames: [{ id: 'road', name: 'Road', type: 'STANDARD',
                cda: [0.02, 0.01], weight: [6000, 5500], default: true }],
        },
        '/api/top_performers_tt': {
            referenceFrame, referenceWheel, wheels: [wheel],
            frames: [
                { id: 'tt', name: 'TT', type: 'TT',
                    cda: [-0.015, -0.02], weight: [4000, 3500], default: true },
                { id: 'halo', name: 'Halo TT', type: 'TT', halo: true,
                    builtInWheel: { name: 'Built-in', cda: -0.006, weight: 1000 },
                    cda: [-0.02, -0.025], weight: [4000, 3500], default: true },
            ],
        },
    };
    const elements = Object.fromEntries(Object.entries({
        gradient: '0', riderWeight: '75', riderHeight: '180',
        riderPower: '250', surfaceType: 'Tarmac', draftLevel: '0',
    }).map(([id, value]) => [id, Object.assign(element(), { value })]));
    const charts = [];
    const requests = [];
    const window = {
        location: { href: `http://localhost/top-performers${bike === 'tt' ? '?bike=tt' : ''}` },
        history: { replaceState(state, title, url) { window.location.href = String(url); } },
    };
    const context = vm.createContext({
        window, URL, console, setTimeout, clearTimeout,
        document: {
            getElementById(id) { return elements[id] ||= element(); },
            createElement() { return element(); },
        },
        Chart: function(canvas, config) {
            this.config = config;
            this.data = config.data;
            this.options = config.options;
            this.scales = { x: { min: -0.01, max: -0.008 }, y: { min: -650, max: -550 } };
            this.initialScaleOptions = JSON.parse(JSON.stringify(config.options.scales));
            this.update = () => {};
            this.destroy = () => { this.destroyed = true; };
            charts.push(this);
        },
        fetch: async (url, options) => {
            if (url === '/api/top_performers/contours') {
                requests.push({ url, body: JSON.parse(options.body) });
                return { ok: !contourFailure, json: async () => contourFailure
                    ? { error: 'Invalid conditions' }
                    : { contours: [{ speed: 40.1, data: [{ x: 0, y: 0 }, { x: 0.001, y: 100 }] }] } };
            }
            requests.push(url);
            return { ok: !failure, status: failure ? 503 : 200, json: async () => datasets[url] };
        },
    });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '..', 'static', 'js', 'top_performers.js'), 'utf8'), context);
    await new Promise(resolve => setImmediate(resolve));
    return { elements, charts, requests, window,
        points: () => charts.at(-1).config.data.datasets[0].data };
}

test('road mode preserves raw negative values and switches to TT-specific wheel drag', async () => {
    const { elements, points, charts, requests, window } = await chartContext();
    assert.equal(points().length, 1);
    assert.ok(Math.abs(points()[0].x - (-0.009)) < 1e-10);
    assert.equal(points()[0].y, -600);
    assert.equal(elements.roadBtn.attributes['aria-pressed'], 'true');
    elements.ttBtn.click();
    assert.equal(points().length, 2);
    assert.ok(Math.abs(points()[0].x - 0.031) < 1e-10);
    assert.equal(points()[0].y, 1400);
    assert.ok(Math.abs(points()[1].x - 0.038) < 1e-10);
    assert.equal(points()[1].y, 2400);
    assert.equal(elements.ttBtn.attributes['aria-pressed'], 'true');
    assert.equal(elements.roadBtn.attributes['aria-pressed'], 'false');
    assert.equal(new URL(window.location.href).searchParams.get('bike'), 'tt');
    assert.equal(charts[0].destroyed, true);
    assert.deepEqual(requests.filter(r => typeof r === 'string').sort(),
        ['/api/top_performers', '/api/top_performers_tt']);
});

test('switching retains upgrade level and separate frame and wheel selections', async () => {
    const { elements, points, window } = await chartContext();
    elements.lvl5Btn.click();
    assert.equal(points()[0].y, -100);
    elements.frameNone.click();
    assert.equal(points().length, 0);
    elements.ttBtn.click();
    assert.equal(points().length, 2);
    assert.equal(points()[0].y, 1900);
    assert.equal(elements.lvl5Btn.classList.contains('active'), true);
    elements.wheelNone.click();
    assert.equal(points().length, 1);
    assert.match(points()[0].label, /built-in/);
    elements.roadBtn.click();
    assert.equal(points().length, 0);
    elements.frameAll.click();
    assert.equal(points().length, 1);
    assert.equal(points()[0].y, -100);
    assert.equal(new URL(window.location.href).searchParams.has('bike'), false);
    elements.ttBtn.click();
    assert.equal(points().length, 1);
    elements.wheelAll.click();
    assert.equal(points().length, 2);
});

test('shared TT links initialize the TT chart and active toggle', async () => {
    const { elements, points } = await chartContext({ bike: 'tt' });
    assert.match(points()[0].label, /^TT/);
    assert.equal(elements.ttBtn.attributes['aria-pressed'], 'true');
    assert.equal(elements.roadBtn.attributes['aria-pressed'], 'false');
    assert.match(elements.pointCount.textContent, /2 TT data points/);
});

test('contours follow the upgrade level across road and TT modes', async () => {
    const { elements, requests } = await chartContext();
    assert.equal(requests.at(-1).body.upgrade_level, 0);
    elements.lvl5Btn.click();
    assert.equal(requests.at(-1).body.upgrade_level, 5);
    elements.ttBtn.click();
    assert.equal(requests.at(-1).body.upgrade_level, 5);
    elements.lvl0Btn.click();
    assert.equal(requests.at(-1).body.upgrade_level, 0);
});

test('HTTP failures produce a visible error instead of a misleading chart', async () => {
    const { elements, charts } = await chartContext({ failure: true });
    assert.equal(charts.length, 0);
    assert.match(elements.pointCount.textContent, /Failed to load data:.*503/);
});

test('contours use editable conditions and preserve raw point bounds', async () => {
    const { elements, charts, requests, points } = await chartContext();
    const config = charts.at(-1).config;
    assert.equal(config.data.datasets[1].speed, 40.1);
    assert.equal(config.data.datasets[1].label, '40.1 km/h');
    assert.equal(config.data.datasets[1].showLine, true);
    assert.ok(config.options.scales.x.min < points()[0].x);
    assert.ok(config.options.scales.y.min < points()[0].y);
    assert.equal(charts.at(-1).initialScaleOptions.x.min, undefined);
    assert.equal(charts.at(-1).initialScaleOptions.y.min, undefined);
    const bounds = { xMin: -0.01, xMax: -0.008, yMin: -650, yMax: -550 };
    for (const axis of ['x', 'y']) {
        assert.equal(config.options.scales[axis].min, bounds[`${axis}Min`]);
        assert.equal(config.options.scales[axis].max, bounds[`${axis}Max`]);
    }
    elements.gradient.value = '-8';
    elements.riderPower.value = '300';
    elements.surfaceType.value = 'Dirt';
    elements.gradient.change();
    await new Promise(resolve => setImmediate(resolve));
    const conditions = requests.at(-1).body;
    assert.equal(conditions.gradient, -8);
    assert.equal(conditions.power, 300);
    assert.equal(conditions.surface, 'Dirt');
    assert.equal(conditions.weight, 75);
    assert.equal(conditions.height, 180);
    assert.equal(conditions.draft_fraction, 0);
    for (const [key, value] of Object.entries(bounds)) assert.equal(conditions[key], value);
    assert.equal(charts.at(-1).options.scales.x.min, config.options.scales.x.min);
    assert.equal(charts.at(-1).options.scales.x.max, config.options.scales.x.max);
    assert.equal(charts.at(-1).options.scales.y.min, config.options.scales.y.min);
    assert.equal(charts.at(-1).options.scales.y.max, config.options.scales.y.max);
    assert.equal(points()[0].y, -600);
    assert.match(elements.contourStatus.textContent, /40\.1 km\/h/);
});

test('invalid conditions and contour failures are visible without hiding equipment', async () => {
    const { elements, charts, points } = await chartContext({ contourFailure: true });
    assert.match(elements.contourStatus.textContent, /unavailable: Invalid conditions/);
    assert.equal(points().length, 1);
    elements.riderWeight.value = '';
    elements.riderWeight.change();
    assert.match(elements.contourStatus.textContent, /positive weight/);
    assert.equal(charts.at(-1).data.datasets.length, 1);
});

test('draft slider matches pacing reductions and updates contours without moving equipment', async () => {
    const { elements, charts, requests, points } = await chartContext();
    const originalPoints = JSON.stringify(points());
    const originalBounds = JSON.stringify(charts.at(-1).options.scales);
    for (const [level, reduction] of [[50, 20], [100, 40], [0, 0]]) {
        const requestCount = requests.length;
        elements.draftLevel.value = String(level);
        elements.draftLevel.input();
        assert.equal(elements.draftLevelValue.textContent, reduction ? `−${reduction}% aero` : 'None');
        assert.equal(requests.length, requestCount);
        await new Promise(resolve => setTimeout(resolve, 250));
        assert.equal(requests.at(-1).body.draft_fraction, level / 100);
        assert.equal(JSON.stringify(points()), originalPoints);
        assert.equal(JSON.stringify(charts.at(-1).options.scales), originalBounds);
        assert.ok(elements.contourStatus.textContent.includes(reduction ? `${reduction}% aero reduction` : 'solo estimate'));
    }
});
