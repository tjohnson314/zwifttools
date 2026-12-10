const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const SEGMENT_LOCATION_TOLERANCE_M = 20;

function scaleContext() {
    const elements = new Map(['map-scale', 'map-scale-label', 'map-scale-bar'].map(id => [id, {
        style: {}, classList: { toggle() {} }, setAttribute(name, value) { this[name] = value; },
    }]));
    const context = vm.createContext({
        document: { addEventListener() {}, getElementById: id => elements.get(id) },
    });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/js/map_canvas.js'), 'utf8'), context);
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/js/surface_map.js'), 'utf8'), context);
    return { context, elements };
}

test('distance scale chooses readable metric lengths and stays within its CSS width', () => {
    const { context } = scaleContext();
    for (const metersPerPixel of [0.001, 0.2, 1, 10, 100, 1000]) {
        const scale = context.mapScaleMeasurement(metersPerPixel);
        assert.ok(scale.width <= 120 && scale.width > 0);
        assert.ok(Math.abs(scale.width * metersPerPixel - scale.meters) < 1e-9);
    }
    assert.equal(context.mapScaleMeasurement(1).label, '100 m');
    assert.equal(context.mapScaleMeasurement(10).label, '1 km');
    assert.equal(context.mapScaleMeasurement(0.001).label, '0.1 m');
    assert.equal(context.mapScaleMeasurement(NaN), null);
    assert.equal(context.mapScaleMeasurement(0), null);
});

test('canvas distance scale follows zoom, DPI, resizing and local-metre worlds', () => {
    const { context, elements } = scaleContext();
    vm.runInContext('state.world = {meters_per_plot_x: 2}; state.scale = 2;', context);
    context.updateMapScale();
    assert.equal(elements.get('map-scale-label').textContent, '100 m');
    assert.equal(elements.get('map-scale-bar').style.width, '100px');
    assert.equal(elements.get('map-scale')['aria-label'], 'Map distance scale: 100 m');
    vm.runInContext('state.dpr = 2; state.scale = 4;', context);
    context.updateMapScale();
    assert.equal(elements.get('map-scale-bar').style.width, '100px');
    vm.runInContext('state.scale = 8;', context);
    context.updateMapScale();
    assert.equal(elements.get('map-scale-label').textContent, '50 m');
    vm.runInContext('state.world = {meters_per_plot_x: 1}; state.dpr = 1; state.scale = 1;', context);
    context.updateMapScale();
    assert.equal(elements.get('map-scale-label').textContent, '100 m');
    vm.runInContext('state.world = null;', context);
    context.updateMapScale();
    assert.equal(elements.get('map-scale').hidden, true);
});

test('satellite scale uses geographic latitude and zoom independent of canvas DPI', () => {
    const { context, elements } = scaleContext();
    vm.runInContext(`state.satelliteActive = true; state.dpr = 2; state.satellite = {map: {
        getBounds: () => ({getSouthWest: () => ({lat: () => 60})}),
        getZoom: () => 15,
    }};`, context);
    context.updateMapScale();
    const expectedMetersPerPixel = 2 * Math.PI * 6378137 * 0.5 / (256 * 2 ** 15);
    assert.equal(elements.get('map-scale-label').textContent, '200 m');
    assert.ok(Math.abs(parseFloat(elements.get('map-scale-bar').style.width) * expectedMetersPerPixel - 200) < 1e-9);
});

function routeModeContext() {
    const buttons = ['free_ride', 'race'].map(mode => ({
        dataset: { mode }, disabled: false,
        classList: { toggle() {} }, setAttribute() {},
    }));
    const links = [];
    const pending = [];
    const context = vm.createContext({
        URL, URLSearchParams,
        document: { addEventListener() {}, querySelectorAll() { return buttons; },
            getElementById() { return { children: [] }; } },
        window: { location: { href: 'http://localhost/surface-map?world=watopia&route=test-route&mode=free_ride' } },
        location: { pathname: '/surface-map' },
        history: { replaceState(state, title, url) { links.push(url); } },
        fetch(url) { return new Promise(resolve => pending.push({ url, resolve })); },
    });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/js/surface_map.js'), 'utf8'), context);
    for (const name of ['setStatus', 'hideSatellite', 'buildCombinedPath', 'renderRouteDetail', 'renderRouteList', 'fitToBounds']) {
        context[name] = () => {};
    }
    vm.runInContext('state.world = {mapID:1, name:"Watopia", routes:[{nameHash:123,name:"Test Route"}]};', context);
    return { context, buttons, links, pending };
}

test('route mode preserves deep links and disables unavailable free rides', () => {
    const { context, buttons, links } = routeModeContext();
    assert.equal(context.getUrlParams().mode, 'free_ride');
    context.setRouteMode('free_ride');
    assert.equal(vm.runInContext('state.routeMode', context), 'free_ride');
    vm.runInContext('state.activeHash = 123;', context);
    context.updateUrl();
    assert.equal(new URL(links.at(-1), 'http://localhost').searchParams.get('mode'), 'free_ride');
    vm.runInContext('state.routeMode = "race";', context);
    context.updateRouteModeButtons(['race']);
    assert.equal(buttons[0].disabled, true);
    assert.equal(buttons[1].disabled, false);
});

test('route mode rapid switching rejects stale responses', async () => {
    const { context, pending } = routeModeContext();
    vm.runInContext('state.activeHash = 123;', context);
    const earlier = context.setRouteMode('free_ride');
    const latest = context.setRouteMode('race');
    assert.equal(pending[0].url, '/api/surface_map/route/1/123?mode=free_ride');
    assert.equal(pending[1].url, '/api/surface_map/route/1/123?mode=race');
    pending[1].resolve({ ok: true, json: async () => ({ route_mode: 'race', available_modes: ['race', 'free_ride'] }) });
    await latest;
    pending[0].resolve({ ok: true, json: async () => ({ route_mode: 'free_ride', available_modes: ['race', 'free_ride'] }) });
    await earlier;
    assert.equal(vm.runInContext('state.routeMode', context), 'race');
    assert.equal(vm.runInContext('state.route.route_mode', context), 'race');
});

function segmentBrowserContext() {
    const node = () => ({
        children: [], dataset: {}, style: {}, listeners: {}, hidden: false,
        classList: { add() {}, toggle() {} },
        set innerHTML(value) { this.children = []; this.html = value; },
        get innerHTML() { return this.html || ''; },
        appendChild(child) { this.children.push(child); },
        addEventListener(name, callback) { this.listeners[name] = callback; },
        setAttribute(name, value) { this[name] = value; },
    });
    const elements = Object.fromEntries(['route-list', 'road-picker-list', 'route-count', 'route-search',
        'browse-title', 'route-mode', 'sport-filter', 'route-detail', 'status', 'road-picker-status',
        'map-hint', 'world-select', 'road-route-picker', 'road-picker-title', 'road-picker-search',
        'btn-matching-routes'].map(id => [id, node()]));
    elements['road-route-picker'].showModal = function() { this.open = true; };
    elements['road-route-picker'].close = function() { this.open = false; };
    const pending = [], links = [];
    const context = vm.createContext({
        URL, URLSearchParams,
        document: { addEventListener() {}, getElementById: id => elements[id],
            createElement: node, querySelectorAll: () => [] },
        window: { location: { href: 'http://localhost/surface-map?segment=1%3A-9223372027220687690' } },
        location: { pathname: '/surface-map' },
        history: { replaceState(_, title, url) { links.push(url); } },
        fetch(url) { return new Promise((resolve, reject) => pending.push({ url, resolve, reject })); },
    });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/js/surface_map.js'), 'utf8'), context);
    for (const name of ['hideSatellite', 'buildCombinedPath', 'renderRouteDetail', 'fitToBounds',
        'buildLegend', 'loadBackground']) context[name] = () => {};
    const world = { mapID: 1, name: 'Watopia', bounds: {},
        routes: [{ nameHash: 123, name: 'Test Route', distance_m: 1000, ascent_m: 10,
            leadin_distance_m: 0, leadin_ascent_m: 0 }],
        timing_segments: [{ id: '1:-9223372027220687690', name: 'Zwift KOM Reverse',
            distance_km: 2, ascent_m: 20 }] };
    vm.runInContext(`state.world = ${JSON.stringify(world)};`, context);
    return { context, elements, pending, links, world };
}

test('segment loading preserves signed IDs, selects segment controls, and creates a shareable link', async () => {
    const { context, elements, pending, links } = segmentBrowserContext();
    const id = context.getUrlParams().segment;
    assert.equal(id, '1:-9223372027220687690');
    const loading = context.loadSegment(id);
    assert.equal(pending[0].url, '/api/surface_map/segment/1%3A-9223372027220687690');
    pending[0].resolve({ ok: true, json: async () => ({ name: 'Zwift KOM Reverse', bounds: {} }) });
    assert.equal(await loading, true);
    assert.equal(vm.runInContext('state.activeSegment', context), id);
    assert.equal(vm.runInContext('state.activeHash', context), null);
    assert.equal(elements['browse-title'].textContent, 'Segments');
    assert.equal(elements['route-mode'].hidden, true);
    assert.equal(elements['sport-filter'].hidden, true);
    assert.equal(elements['route-list'].children[0].dataset.hash, id);
    const params = new URL(links.at(-1), 'http://localhost').searchParams;
    assert.equal(params.get('segment'), id);
    assert.equal(params.get('route'), null);
    assert.equal(params.get('mode'), null);
});

test('segment deep link loads its catalog entry after the world response', async () => {
    const { context, pending, world } = segmentBrowserContext();
    context.fetch = async url => {
        pending.push(url);
        return { ok: true, json: async () => url.endsWith('/world/1')
            ? world : { name: 'Zwift KOM Reverse', bounds: {} } };
    };
    await context.loadWorld(1, null, '1:-9223372027220687690');
    assert.deepEqual(pending, ['/api/surface_map/world/1', '/api/surface_map/segment/1%3A-9223372027220687690']);
    assert.equal(vm.runInContext('state.activeSegment', context), '1:-9223372027220687690');
});

for (const outcome of ['success', 'http error', 'network error']) {
    test(`world switching ignores stale ${outcome} after the latest world loads`, async () => {
        const { context, elements, pending, links, world } = segmentBrowserContext();
        const latestWorld = { ...world, mapID: 2, name: 'Makuri Islands',
            routes: [{ ...world.routes[0], nameHash: 456, name: 'Latest Route' }] };
        const selections = [];
        context.loadRoute = async hash => { selections.push(hash); };
        elements['world-select'].value = '1';
        const earlier = context.loadWorld(1, 'test-route');
        elements['world-select'].value = '2';
        const latest = context.loadWorld(2);
        pending[1].resolve({ ok: true, json: async () => latestWorld });
        await latest;
        const latestUrl = links.at(-1);
        if (outcome === 'network error') pending[0].reject(new Error('Stale network failure'));
        else pending[0].resolve({
            ok: outcome === 'success',
            json: async () => outcome === 'success' ? world : { error: 'Stale HTTP failure' },
        });
        await earlier;
        assert.equal(vm.runInContext('state.world.mapID', context), 2);
        assert.equal(elements['world-select'].value, '2');
        assert.equal(elements['route-list'].children[0].dataset.hash, '456');
        assert.equal(elements.status.textContent, '');
        assert.equal(links.at(-1), latestUrl);
        assert.equal(new URL(latestUrl, 'http://localhost').searchParams.get('world'), 'makuri-islands');
        assert.deepEqual(selections, [], 'a stale deep link must not start a route request');
    });
}

test('world switching ignores a stale JSON body while the latest request is pending', async () => {
    const { context, elements, pending, world } = segmentBrowserContext();
    let finishJson;
    let startJson;
    const jsonStarted = new Promise(resolve => { startJson = resolve; });
    const earlier = context.loadWorld(1);
    pending[0].resolve({ ok: true, json: () => new Promise(resolve => {
        finishJson = resolve;
        startJson();
    }) });
    await jsonStarted;
    const latest = context.loadWorld(2);
    finishJson(world);
    await earlier;
    assert.match(elements.status.textContent, /Loading world/);
    pending[1].resolve({ ok: false, json: async () => ({ error: 'Latest world unavailable' }) });
    await latest;
    assert.equal(elements.status.textContent, 'Latest world unavailable');
});

test('route selection wins over a stale segment response and restores route controls', async () => {
    const { context, elements, pending, links } = segmentBrowserContext();
    const old = context.loadSegment('1:-9223372027220687690');
    const latest = context.loadRoute(123);
    pending[1].resolve({ ok: true, json: async () => ({ name: 'Test Route', bounds: {}, route_mode: 'race' }) });
    await latest;
    pending[0].resolve({ ok: true, json: async () => ({ name: 'Zwift KOM Reverse', bounds: {} }) });
    await old;
    assert.equal(vm.runInContext('state.activeHash', context), 123);
    assert.equal(vm.runInContext('state.activeSegment', context), null);
    assert.equal(elements['route-mode'].hidden, false);
    assert.equal(elements['sport-filter'].hidden, false);
    const params = new URL(links.at(-1), 'http://localhost').searchParams;
    assert.equal(params.get('route'), 'test-route');
    assert.equal(params.get('segment'), null);
});

test('segment browser supports searching, empty worlds, and switching back to routes', () => {
    const { context, elements } = segmentBrowserContext();
    context.setBrowseType('segments');
    assert.equal(elements['route-count'].textContent, '1/1');
    vm.runInContext('state.routeFilter = "not found";', context);
    context.renderRouteList();
    assert.equal(elements['route-count'].textContent, '0/1');
    assert.equal(elements['route-list'].children[0].textContent, 'No matching segments.');
    vm.runInContext('state.world.timing_segments = [];', context);
    context.renderRouteList();
    assert.match(elements['route-list'].children[0].textContent, /No complete timed segments/);
    context.setBrowseType('routes');
    assert.equal(elements['route-count'].textContent, '1/1');
    assert.equal(elements['route-mode'].hidden, false);
});

test('matching routes popup lists every containing route, searches, and selects a route', async () => {
    const { context, elements, pending } = segmentBrowserContext();
    vm.runInContext(`
        state.activeSegment = '1:-9223372027220687690';
        state.browseType = 'segments';
        state.route = {name: 'Zwift KOM Reverse', matching_route_hashes: [123, 456]};
        state.world.routes.push(
            {nameHash:456,name:'Another Route',distance_m:2000,leadin_distance_m:0,sport_type:0},
            {nameHash:789,name:'Other Direction',distance_m:1000,leadin_distance_m:0,sport_type:0});
    `, context);
    context.updateBrowseControls();
    assert.equal(elements['btn-matching-routes'].hidden, false);
    const originalFetch = context.fetch;
    context.fetch = async url => {
        assert.equal(url, '/api/surface_map/segment/1%3A-9223372027220687690/routes');
        return {ok:true,json:async()=>({routes:[
            {nameHash:123,start_distance_m:2345,status:'available'},
            {nameHash:456,start_distance_m:0,status:'available'},
        ]})};
    };
    await context.showMatchingRoutes();
    context.fetch = originalFetch;
    assert.equal(elements['road-route-picker'].open, true);
    assert.equal(elements['road-picker-title'].textContent, 'Routes containing Zwift KOM Reverse');
    const rows = elements['road-picker-list'].children;
    assert.deepEqual(rows.map(row => row.dataset.hash), ['123', '456']);
    assert.equal(rows[0].children[0].children[0].textContent,
        'Segment starts at 2.35 km (free ride, including lead-in)');
    assert.equal(rows[1].children[0].children[0].textContent,
        'Segment starts at 0.00 km (free ride, including lead-in)');
    elements['road-picker-search'].oninput({ target: { value: 'another' } });
    assert.equal(rows[0].hidden, true);
    assert.equal(rows[1].hidden, false);
    const selecting = rows[1].children[0].listeners.click();
    assert.equal(pending[0].url, '/api/surface_map/route/1/456?mode=race');
    pending[0].resolve({ ok: true, json: async () => ({name:'Another Route',bounds:{}}) });
    await selecting;
    assert.equal(vm.runInContext('state.activeHash', context), 456);
    assert.equal(elements['road-route-picker'].open, false);
    assert.equal(elements['btn-matching-routes'].hidden, true);
});

test('matching routes button hides on cleared segments and unavailable data is reported', async () => {
    const { context, elements } = segmentBrowserContext();
    vm.runInContext('state.activeSegment = "1:123"; state.route = { name:"Segment" };', context);
    await context.showMatchingRoutes();
    assert.match(elements.status.textContent, /Matching route information is unavailable/);
    vm.runInContext('state.route.matching_route_hashes = [];', context);
    context.fetch = async () => ({ok:true,json:async()=>({routes:[]})});
    await context.showMatchingRoutes();
    assert.equal(elements['road-picker-list'].children[0].textContent, 'No routes contain this segment.');
    context.clearRoute();
    assert.equal(elements['btn-matching-routes'].hidden, true);
    assert.equal(elements['road-route-picker'].open, false);
});

test('matching route starts report unavailable free rides and ignore stale responses', async () => {
    const { context, elements, pending } = segmentBrowserContext();
    vm.runInContext(`
        state.activeSegment = '1:-123'; state.browseType = 'segments';
        state.route = {name:'Segment',matching_route_hashes:[123]};
    `, context);
    const old = context.showMatchingRoutes();
    context.clearRoute();
    pending[0].resolve({ok:true,json:async()=>({routes:[{nameHash:123,status:'available',start_distance_m:10}]})});
    await old;
    assert.notEqual(elements['road-route-picker'].open, true);
    assert.equal(elements['btn-matching-routes'].disabled, false);
    vm.runInContext(`state.activeSegment = '1:-123'; state.route = {name:'Segment',matching_route_hashes:[123]};`, context);
    context.fetch = async () => ({ok:true,json:async()=>({routes:[{nameHash:123,status:'free_ride_unavailable'}]})});
    await context.showMatchingRoutes();
    assert.equal(elements['road-picker-list'].children[0].children[0].children[0].textContent,
        'Free-ride version unavailable');
});

function render(escalators, overrides = {}) {
    let result;
    const listeners = {};
    const chart = { on(name, handler) { listeners[name] = handler; } };
    const context = vm.createContext({
        document: {
            addEventListener() {},
            getElementById() { return chart; },
        },
        Plotly: {
            react(element, traces, layout) { result = { traces, layout }; },
            relayout(element, update) { result.update = update; },
        },
    });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/js/surface_map.js'), 'utf8'), context);
    context.paint = () => {};
    const leg = { d: [0, 100, 200], x: [0, 1, 2], y: [0, 0, 0],
        alt: [-10, 100, 20], surface: ['Tarmac', 'Tarmac', 'Tarmac'] };
    const data = { route: leg, leadin_distance_m: 50, escalators,
        segments: [{ name: 'Sprint', type: 'sprint', start_distance_m: 200, end_distance_m: 240 }],
        ...overrides };
    const before = JSON.stringify(data);
    context.buildCombinedPath(data);
    context.renderElevation(data);
    assert.equal(JSON.stringify(data), before);
    return { result, listeners, combined: vm.runInContext('state.combined', context) };
}

function exportedSegmentRoutes() {
    const directory = path.join(__dirname, '../zwift_routes');
    return fs.readdirSync(directory).filter(name => /^world_\d+\.json$/.test(name)).flatMap(name => {
        const world = JSON.parse(fs.readFileSync(path.join(directory, name), 'utf8'),
            (key, value, context) => key === 'hash' && typeof value === 'number' ? context.source : value);
        return world.routes.filter(route => route.segments?.length).map(route => ({
            mapID: world.mapID,
            route: { ...route, segments: route.segments.filter(segment =>
                segment.distance_m == null || segment.max_distance_m == null ||
                Math.round((segment.max_distance_m - segment.distance_m) * 100) <= 2500) },
        })).filter(({ route }) => route.segments.length);
    });
}

function checkpointPosition(route, fraction) {
    const profile = route.segment_path;
    assert.ok(profile?.x?.length >= 2, `${route.name}: missing checkpoint-index segment path`);
    assert.ok(Number.isFinite(fraction), `${route.name}: invalid segment boundary percentage`);
    const positions = profile.d || profile.x.map((value, index) => index);
    const position = fraction * positions.at(-1);
    let index = 0;
    while (index < positions.length - 2 && positions[index + 1] < position) index++;
    const span = positions[index + 1] - positions[index];
    const weight = span ? (position - positions[index]) / span : 0;
    const point = {
        x: profile.x[index] + weight * (profile.x[index + 1] - profile.x[index]),
        z: profile.z[index] + weight * (profile.z[index + 1] - profile.z[index]),
    };
    assert.ok(Number.isFinite(point.x) && Number.isFinite(point.z), `${route.name}: invalid segment coordinates`);
    return point;
}

function segmentBoundaryPosition(route, segment, boundary) {
    const checkpoint = segment[`${boundary}_checkpoint`];
    return checkpointPosition(route,
        checkpoint != null ? checkpoint / route.segment_path.d.at(-1)
            : segment[`resolved_percent_${boundary}`] ?? segment[`percent_${boundary}`]);
}

function displayedBoundaryError(rendered, distanceKm, expected) {
    let nearest = Infinity;
    for (const trace of rendered.result.traces) {
        for (let index = 1; index < trace.x.length; index++) {
            const start = trace.x[index - 1];
            const end = trace.x[index];
            if (distanceKm < start - 0.00002 || distanceKm > end + 0.00002) continue;
            const first = rendered.combined[trace.customdata[index - 1]];
            const last = rendered.combined[trace.customdata[index]];
            const weight = end === start ? 0 : (distanceKm - start) / (end - start);
            const position = {
                x: first.x + weight * (last.x - first.x),
                z: -(first.y + weight * (last.y - first.y)),
            };
            nearest = Math.min(nearest, Math.hypot(position.x - expected.x, position.z - expected.z));
        }
    }
    return nearest;
}

test('displayed directional segment endpoints agree across exported routes within 20 metres', context => {
    const groups = new Map();
    const routes = exportedSegmentRoutes();
    for (const { mapID, route } of routes) {
        for (const segment of route.segments) {
            const key = `${mapID}:${segment.hash}`;
            if (!groups.has(key)) groups.set(key, []);
            groups.get(key).push({ route, segment });
        }
    }
    const failures = new Map();
    let comparisons = 0;
    for (const [key, occurrences] of groups) {
        for (let first = 0; first < occurrences.length; first++) {
            for (let second = first + 1; second < occurrences.length; second++) {
                const left = occurrences[first];
                const right = occurrences[second];
                if (left.route.nameHash === right.route.nameHash) continue;
                for (const boundary of ['start', 'end']) {
                    const leftPoint = segmentBoundaryPosition(left.route, left.segment, boundary);
                    const rightPoint = segmentBoundaryPosition(right.route, right.segment, boundary);
                    const distance = Math.hypot(leftPoint.x - rightPoint.x, leftPoint.z - rightPoint.z);
                    comparisons++;
                    if (distance > SEGMENT_LOCATION_TOLERANCE_M) {
                        const failureKey = `${key}:${boundary}`;
                        if (!failures.has(failureKey) || distance > failures.get(failureKey).distance) {
                            failures.set(failureKey, { distance,
                                message: `${key} ${left.segment.name} ${boundary}: ${left.route.name} / ${right.route.name}: ${distance.toFixed(3)} m` });
                        }
                    }
                }
            }
        }
    }
    assert.ok(comparisons > 0, 'No shared directional segments were compared');
    context.diagnostic(`${routes.length} routes, ${groups.size} directional segments, ${comparisons} endpoint comparisons`);
    assert.equal(failures.size, 0,
        `${failures.size} inconsistent directional segment boundaries; largest 20 shown:\n` +
        [...failures.values()].sort((left, right) => right.distance - left.distance).slice(0, 20)
            .map(failure => failure.message).join('\n'));
});

test('every displayed segment boundary aligns with its route profile within 20 metres', context => {
    const failures = [];
    let checked = 0;
    const pack = leg => leg ? { ...leg, y: leg.z.map(value => -value) } : null;
    for (const { mapID, route } of exportedSegmentRoutes()) {
        const omitted = route.leadin_view?.paddock_distance_m || 0;
        const segments = route.segments.map(segment => ({ ...segment,
            start_distance_m: Math.round((segment.start_distance_m - omitted) * 100) / 100,
            end_distance_m: Math.round((segment.end_distance_m - omitted) * 100) / 100,
        }));
        const leadin = route.leadin;
        const routeOffset = leadin?.d?.length
            ? route.leadin_view?.distance_m ?? leadin.d.at(-1) + Math.hypot(
                route.route.x[0] - leadin.x.at(-1), route.route.z[0] - leadin.z.at(-1))
            : 0;
        const rendered = render(undefined, {
            ...route, route_offset_m: routeOffset, escalators: [], segments,
            leadin: pack(route.leadin_view?.profile || route.leadin), route: pack(route.route),
        });
        const shapes = rendered.result.layout.shapes.filter(shape => shape.type === 'rect');
        assert.equal(shapes.length, segments.length, `${route.name}: missing segment shading`);
        for (let index = 0; index < segments.length; index++) {
            const segment = segments[index];
            for (const [boundary, edge] of [['start', 'x0'], ['end', 'x1']]) {
                const expected = segmentBoundaryPosition(route, segment, boundary);
                const error = displayedBoundaryError(rendered, shapes[index][edge], expected);
                checked++;
                if (error > SEGMENT_LOCATION_TOLERANCE_M) {
                    failures.push({ error,
                        message: `${mapID}:${segment.hash} ${route.name}: ${segment.name} ${boundary}: ${error.toFixed(3)} m` });
                }
            }
        }
    }
    assert.ok(checked > 0, 'No displayed segment boundaries were checked');
    context.diagnostic(`${checked} rendered segment boundaries checked; ` +
        `${failures.filter(failure => !Number.isFinite(failure.error)).length} outside the plotted profile`);
    assert.equal(failures.length, 0,
        `${failures.length} misaligned rendered boundaries; largest 20 shown:\n` +
        failures.sort((left, right) => right.error - left.error).slice(0, 20)
            .map(failure => failure.message).join('\n'));
});

test('boundary checks detect displaced map paths and phantom lead-in display offsets', () => {
    const profile = { d: [0, 500, 1000], x: [0, 500, 1000], z: [0, 0, 0],
        y: [0, 0, 0], alt: [0, 0, 0], surface: ['Tarmac', 'Tarmac', 'Tarmac'] };
    const source = { name: 'Straight route', segment_path: profile };
    const expected = checkpointPosition(source, 0.4);
    assert.deepEqual(expected, { x: 400, z: 0 });
    const displaced = checkpointPosition({ ...source,
        segment_path: { ...profile, x: profile.x.map(value => value + 40) } }, 0.4);
    assert.ok(Math.hypot(displaced.x - expected.x, displaced.z - expected.z) > SEGMENT_LOCATION_TOLERANCE_M);
    const rendered = render(undefined, { route: profile,
        segments: [{ name: 'Sprint', start_distance_m: 200, end_distance_m: 400 }] });
    const edge = rendered.result.layout.shapes.find(shape => shape.type === 'rect').x1;
    assert.equal(displayedBoundaryError(rendered, edge, expected), 0);
    for (const trace of rendered.result.traces) {
        trace.x = trace.x.map(value => value + 0.2483);
    }
    const error = displayedBoundaryError(rendered, edge, expected);
    assert.ok(Math.abs(error - 248.3) < 1e-8);
    assert.ok(error > SEGMENT_LOCATION_TOLERANCE_M);
});

test('segment coordinate checks interpolate through nonuniform checkpoint positions', () => {
    const route = { name: 'Adaptive bends', segment_path: {
        d: [0, 1.5, 2, 3.5, 4], x: [0, 100, 100, 250, 300], z: [0, 50, 100, 100, 100],
    } };
    assert.deepEqual(checkpointPosition(route, 0.375), { x: 100, z: 50 });
    assert.deepEqual(checkpointPosition(route, 0.875), { x: 250, z: 100 });
    const segment = { start_checkpoint: 1.5, end_checkpoint: 3.5, percent_start: 0, percent_end: 1 };
    assert.deepEqual(segmentBoundaryPosition(route, segment, 'start'), { x: 100, z: 50 });
    assert.deepEqual(segmentBoundaryPosition(route, segment, 'end'), { x: 250, z: 100 });
});

test('wrapped zero endpoints use resolved positions without changing source percentages', () => {
    const route = { name: 'Wrapped lap', segment_path: {
        d: [0, 1, 2, 3], x: [-100, 0, 100, 0], z: [0, 0, 100, 0],
    } };
    const segment = { percent_start: 1 / 3, percent_end: 0, resolved_percent_end: 1 };

    assert.deepEqual(segmentBoundaryPosition(route, segment, 'start'), { x: 0, z: 0 });
    assert.deepEqual(segmentBoundaryPosition(route, segment, 'end'), { x: 0, z: 0 });
    assert.deepEqual(checkpointPosition(route, segment.percent_end), { x: -100, z: 0 });
    assert.equal(segment.percent_end, 0);
});

test('routes without lead-in geometry align every rendered boundary within two centimetres', () => {
    const routes = exportedSegmentRoutes().filter(({ route }) => !route.leadin?.d?.length);
    assert.ok(routes.length > 0);
    for (const { route } of routes) {
        const rendered = render(undefined, {
            ...route, escalators: [], route: { ...route.route, y: route.route.z.map(value => -value) },
        });
        const shapes = rendered.result.layout.shapes.filter(shape => shape.type === 'rect');
        assert.equal(shapes.length, route.segments.length);
        for (let index = 0; index < route.segments.length; index++) {
            const segment = route.segments[index];
            for (const [boundary, edge] of [['start', 'x0'], ['end', 'x1']]) {
                const expected = segmentBoundaryPosition(route, segment, boundary);
                const error = displayedBoundaryError(rendered, shapes[index][edge], expected);
                assert.ok(error <= 0.02, `${route.name}: ${segment.name} ${boundary}: ${error} m`);
            }
        }
    }
});

test('escalator intervals and hover details render without changing elevation', () => {
    const { result, listeners } = render([
        { name: 'SubwayB_Forward', start_distance_m: 80, end_distance_m: 120,
            bonus_watts: 15, trainer_slope_scale: 0.2000000030 },
        { name: 'SubwayC_Forward', start_distance_m: 180, end_distance_m: 220,
            bonus_watts: 15, trainer_slope_scale: 0.2 },
    ]);
    assert.deepEqual(Array.from(result.traces[0].y), [-10, 100, 20]);
    const markers = result.traces.filter(trace => trace.name === 'Escalator');
    assert.equal(markers.length, 2);
    assert.deepEqual(Array.from(markers[0].x), [0.08, 0.12]);
    assert.equal(markers[0].yaxis, 'y2');
    assert.equal(markers[0].showlegend, true);
    assert.equal(markers[1].showlegend, false);
    assert.doesNotMatch(markers[0].hovertemplate, /bonus watts/i);
    assert.match(markers[0].hovertemplate, /Trainer slope: 20%/);
    assert.equal(result.layout.shapes.filter(shape => shape.fillcolor === '#f4bd50').length, 2);
    // Clicking elevation must retain both sprint and escalator shading.
    listeners.plotly_click({ points: [{ customdata: 0 }] });
    assert.equal(result.update.shapes.filter(shape => shape.type === 'rect').length, 3);
});

test('profiles without escalator metadata retain existing traces', () => {
    const { result } = render(undefined);
    assert.equal(result.traces.length, 1);
    assert.equal(result.layout.shapes.filter(shape => shape.type === 'rect').length, 1);
});

test('Outer Scotland finishes at Champions Sprint without an unrepresented lead-in offset', () => {
    const world = JSON.parse(fs.readFileSync(path.join(__dirname, '../zwift_routes/world_13.json'), 'utf8'));
    const route = world.routes.find(entry => entry.nameHash === 2826340040);
    assert.equal(route.leadin, null);
    assert.equal(route.leadin_distance_m, 248.3);
    const { result, combined } = render(undefined, {
        ...route,
        route: { ...route.route, y: route.route.z.map(value => -value) },
    });
    const sprint = route.segments.find(segment => segment.name === "Champion's Sprint");
    const finishKm = sprint.end_distance_m / 1000;
    assert.equal(result.traces.at(-1).x.at(-1), finishKm);
    assert.equal(combined.at(-1).dist_m, sprint.end_distance_m);
    const sprintShape = result.layout.shapes.find(shape => shape.type === 'rect' && shape.x1 === finishKm);
    assert.equal(sprintShape.x1, finishKm);
    assert.equal(result.layout.shapes.filter(shape => shape.type === 'line').length, 0);
});

test('missing, null and empty lead-ins do not shift available geometry or mark a phantom boundary', () => {
    for (const leadin of [undefined, null, { d: [], x: [], y: [], alt: [], surface: [] }]) {
        const { result, combined } = render(undefined, { leadin });
        assert.deepEqual(Array.from(result.traces[0].x), [0, 0.1, 0.2]);
        assert.equal(combined[0].dist_m, 0);
        assert.equal(result.layout.shapes.filter(shape => shape.type === 'line').length, 0);
    }
});

test('profiles use the measured main-route offset instead of published lead-in metadata', () => {
    const leadin = { d: [0, 40], x: [-1, 0], y: [0, 0],
        alt: [0, 0], surface: ['Tarmac', 'Tarmac'] };
    const { result, combined } = render(undefined, { leadin, route_offset_m: 45, leadin_distance_m: 999 });
    assert.deepEqual(Array.from(result.traces[1].x), [0.045, 0.145, 0.245]);
    assert.equal(combined[leadin.d.length].dist_m, 45);
    assert.equal(result.layout.shapes.find(shape => shape.type === 'line').x0, 0.045);
});

test('legacy profiles fall back to measured lead-in geometry, not published metadata', () => {
    const leadin = { d: [0, 40], x: [-1, 0], y: [0, 0],
        alt: [0, 0], surface: ['Tarmac', 'Tarmac'] };
    const { result, combined } = render(undefined, { leadin, leadin_distance_m: 999 });
    assert.deepEqual(Array.from(result.traces[1].x), [0.04, 0.14, 0.24]);
    assert.equal(combined[leadin.d.length].dist_m, 40);
    assert.equal(result.layout.shapes.find(shape => shape.type === 'line').x0, 0.04);
});

test('video and portal groups only display the selected independent road network', () => {
    const context = vm.createContext({ document: { addEventListener() {} } });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/js/surface_map.js'), 'utf8'), context);
    for (const roadId of [27060, 10009]) {
        const segments = [{ road_id: roadId }, { road_id: roadId + 1 }];
        const world = { segments, disconnected_routes: true };
        const route = { road_nodes: [{ road_id: roadId }] };
        assert.deepEqual(Array.from(context.networkSegments(world, route)), [segments[0]]);
        assert.deepEqual(Array.from(context.networkSegments(world, null)), []);
        assert.equal(context.networkSegments({ segments }, route), segments);
    }
});

test('video GPS projection interpolates the nearest road without changing source coordinates', () => {
    const context = vm.createContext({ document: { addEventListener() {} } });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/js/surface_map.js'), 'utf8'), context);
    const route = { road_nodes: [{ nodes: [
        { x: 0, z: 0, lat: 56.63, lng: -4.89 },
        { x: 200, z: 30, lat: 56.62, lng: -4.98 },
    ] }] };
    const before = JSON.stringify(route);
    const project = context.videoGpsProjection(route);
    const point = project(100, -15);
    assert.ok(Math.abs(point.lat - 56.625) < 1e-9);
    assert.ok(Math.abs(point.lng + 4.935) < 1e-9);
    assert.equal(JSON.stringify(route), before);
    assert.equal(context.videoGpsProjection({ road_nodes: [] }), null);
});

test('video GPS projection preserves off-road offsets and native GPS nodes', () => {
    const context = vm.createContext({ document: { addEventListener() {} } });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/js/surface_map.js'), 'utf8'), context);
    const project = context.videoGpsProjection({ road_nodes: [{ nodes: [
        { x: 0, z: 0, lat: 0, lng: 0 },
        { x: 100, z: 0, lat: 0, lng: 0.001 },
        { x: 100, z: 100, lat: 0.001, lng: 0.001 },
    ] }] });
    assert.deepEqual({ ...project(100, -100) }, { lat: 0.001, lng: 0.001 });
    const offset = project(-10, -5);
    assert.ok(Math.abs(offset.lat - 0.00005) < 1e-12);
    assert.ok(Math.abs(offset.lng + 0.0001) < 1e-12);
});

function satelliteContext(key = 'test-key') {
    const elements = {
        'satellite-map': { hidden: true },
        status: { textContent: '', classList: { toggle() {} } },
    };
    const scripts = [];
    const maps = {
        Map: class {
            constructor(element, options) { this.options = options; }
            addListener() {}
            fitBounds(bounds, padding) { this.bounds = bounds; this.padding = padding; }
            getZoom() { return 12; }
        },
        LatLngBounds: class {
            constructor() { this.points = []; }
            extend(point) { this.points.push(point); }
            isEmpty() { return this.points.length === 0; }
        },
        Polyline: class {
            constructor(options) { this.options = options; }
            setMap(map) { this.options.map = map; }
        },
        Circle: class {
            setMap(map) { this.map = map; }
            setOptions(options) { this.options = options; this.map = options.map; }
        },
        event: { trigger() {} },
    };
    const context = vm.createContext({
        document: {
            addEventListener() {},
            getElementById(id) { return elements[id]; },
            querySelector() { return { content: key }; },
            createElement() { return { remove() {} }; },
            head: { appendChild(script) { scripts.push(script); } },
        },
        window: { google: { maps } }, URL, URLSearchParams,
    });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/js/surface_map.js'), 'utf8'), context);
    vm.runInContext(`
        canvas = { hidden: false };
        state.world = { disconnected_routes: true, satellite_routes: true, colors: { Tarmac: '#888' },
            segments: [{ road_id: 1, x: [0, 100], y: [0, 0], surface: 'Tarmac' }] };
        state.route = { road_nodes: [{ road_id: 1, nodes: [
            { x: 0, z: 0, lat: 56, lng: -4 },
            { x: 100, z: 0, lat: 56, lng: -3.999 },
        ] }], route: { x: [0, 100], y: [0, 0] } };
        renderBase = () => { if (state.satelliteActive) renderSatellite(); };
    `, context);
    return { context, elements, scripts, maps,
        current: () => vm.runInContext('state', context) };
}

test('portal route loading stays on the canvas without attempting satellite imagery', async () => {
    const { context, current, elements, scripts } = satelliteContext('');
    const state = current();
    state.world.mapID = 1001;
    state.world.satellite_routes = false;
    const route = { nameHash: 10009, available_modes: ['race', 'free_ride'],
        route: { x: [0, 100], y: [0, 0] } };
    context.fetch = async () => ({ ok: true, json: async () => route });
    vm.runInContext(`
        setRouteLoading = closeRoadPicker = updateBrowseControls = updateRouteModeButtons = buildCombinedPath =
            renderRouteDetail = renderRouteList = updateUrl = () => {};
    `, context);
    assert.equal(await context.loadRoute(10009), true);
    assert.equal(state.activeHash, 10009);
    assert.equal(state.satelliteActive, false);
    assert.equal(elements.status.textContent, '');
    assert.equal(scripts.length, 0);
});

test('portal detail identifies a native ascent rather than a world-specific approach', () => {
    const elements = Object.fromEntries(['route-detail', 'rd-name', 'rd-start-status', 'rd-stats']
        .map(id => [id, { style: {} }]));
    const context = vm.createContext({ document: {
        addEventListener() {}, getElementById: id => elements[id],
    } });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/js/surface_map.js'), 'utf8'), context);
    vm.runInContext('renderBreakdown = renderElevation = () => {};', context);
    for (const mode of ['race', 'free_ride']) {
        context.renderRouteDetail({ name: 'Tourmalet', start_geometry_status: 'portal_spline',
            route_mode: mode, distance_m: 17000, ascent_m: 1200, leadin_distance_m: 0 });
        assert.equal(elements['rd-start-status'].textContent, 'Native portal ascent (100%)');
    }
});

test('free-ride detail identifies the meetup spawn fallback without changing other start labels', () => {
    const elements = Object.fromEntries(['route-detail', 'rd-name', 'rd-start-status', 'rd-stats']
        .map(id => [id, { style: {} }]));
    const context = vm.createContext({ document: {
        addEventListener() {}, getElementById: id => elements[id],
    } });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/js/surface_map.js'), 'utf8'), context);
    vm.runInContext('renderBreakdown = renderElevation = () => {};', context);
    const detail = { name: 'Road to Ruins', start_geometry_status: 'native',
        route_mode: 'free_ride', start_spawn_source: 'meetup',
        distance_m: 29647.2, ascent_m: 274.8, leadin_distance_m: 1179.6235 };
    for (const [changes, expected] of [
        [{}, 'Meetup spawn-range midpoint (free-ride fallback)'],
        [{ start_spawn_source: null }, 'Spawn-range midpoint'],
        [{ route_mode: 'race' }, 'Native race approach'],
        [{ start_geometry_status: 'missing_leadin' }, 'Start geometry unavailable'],
    ]) {
        context.renderRouteDetail({ ...detail, ...changes });
        assert.equal(elements['rd-start-status'].textContent, expected);
    }
});

test('satellite mode uses GPS for native overlays, fit, markers and network toggle', async () => {
    const { context, elements, current } = satelliteContext();
    const state = current();
    await context.showSatellite(state.route);
    assert.equal(state.satelliteActive, true);
    assert.equal(elements['satellite-map'].hidden, false);
    assert.equal(state.satellite.map.options.mapTypeId, 'satellite');
    assert.equal(state.satellite.lines.length, 3);
    assert.equal(state.satellite.map.bounds.points.length, 2);
    assert.equal(state.satellite.lines[2].options.path[0].lat, 56);
    state.hoverPoint = { x: 50, y: 0 };
    context.paintSatelliteMarkers();
    assert.ok(Math.abs(state.satellite.hover.options.center.lng + 3.9995) < 1e-9);
    assert.ok(state.satellite.hover.options.radius > 0);
    const previous = [...state.satellite.lines];
    state.showNetwork = false;
    context.renderSatellite();
    assert.equal(state.satellite.lines.length, 2);
    assert.ok(previous.every(line => line.options.map === null));
    context.hideSatellite();
    assert.equal(state.satelliteActive, false);
    assert.equal(elements['satellite-map'].hidden, true);
    assert.equal(state.satellite.hover.map, null);
});

test('missing Google API key leaves the original route map available', async () => {
    const { context, elements, current, scripts } = satelliteContext('');
    await context.showSatellite(current().route);
    assert.equal(current().satelliteActive, false);
    assert.match(elements.status.textContent, /API key is not configured/);
    assert.equal(scripts.length, 0);
});

test('Google script loads once and late completion cannot reopen a previous route', async () => {
    const { context, scripts, current, maps } = satelliteContext();
    context.window.google = undefined;
    const pending = context.showSatellite(current().route);
    const sameLoad = context.loadGoogleMaps('test-key');
    assert.equal(scripts.length, 1);
    assert.match(scripts[0].src, /^https:\/\/maps.googleapis.com\/maps\/api\/js\?/);
    current().routeRequest++;
    context.window.google = { maps };
    context.window.initSurfaceSatelliteMaps();
    await Promise.all([pending, sameLoad]);
    assert.equal(current().satelliteActive, false);
});

test('Google authentication and network failures retain the canvas fallback', async () => {
    for (const failure of ['network', 'authorization']) {
        const { context, scripts, elements, current } = satelliteContext();
        context.window.google = undefined;
        const pending = context.showSatellite(current().route);
        if (failure === 'network') scripts[0].onerror();
        else context.window.gm_authFailure();
        await pending;
        assert.equal(current().satelliteActive, false);
        assert.equal(elements['satellite-map'].hidden, true);
        assert.match(elements.status.textContent, /Satellite imagery unavailable/);
    }
});
