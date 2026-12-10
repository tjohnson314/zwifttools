/* Surface Map / Route Explorer
 *
 * Renders each world's road network coloured by surface type, overlays a
 * selected route, and shows a surface-tagged elevation profile. The backend
 * returns geometry in a single 2D "plot space" (y increasing downward): map
 * PNG pixels for GPS-calibrated worlds, or flipped local metres otherwise.
 */

'use strict';

const state = {
    world: null,        // { mapID, name, bounds, segments, routes, colors, background }
    route: null,        // route detail from API
    routeFilter: '',
    sportFilter: 'all', // 'all' | 'cycling' | 'running'
    routeMode: 'race',
    browseType: 'routes',
    activeHash: null,
    activeSegment: null,
    loadingHash: null,
    roadPickerRequest: null,
    // Affine transform: screenX = X*scale + offsetX ; screenY = Y*scale + offsetY
    scale: 1,
    offsetX: 0,
    offsetY: 0,
    baseScale: 1,       // scale when the whole world is fitted (for line widths)
    dpr: 1,
    showNetwork: true,
    bgImage: null,      // HTMLImageElement for the map PNG, or null
    hoverPoint: null,   // {x, y} in plot space, from elevation hover
    pinnedPoint: null,  // {x, y} in plot space, frozen on elevation click
    combined: [],       // [{dist_m, x, y}] leadin+route for hover linkage
    satellite: null,
    satelliteActive: false,
    worldRequest: 0,
    routeRequest: 0,
};

let canvas, ctx, baseCanvas, baseCtx;
let googleMapsPromise;
let googleMapsAuthFailed = false;

document.addEventListener('DOMContentLoaded', () => {
    canvas = document.getElementById('map-canvas');
    ctx = canvas.getContext('2d');
    baseCanvas = document.createElement('canvas');
    baseCtx = baseCanvas.getContext('2d');

    bindEvents();
    resizeCanvas();
    new ResizeObserver(resizeCanvas).observe(canvas);
    loadWorlds();
});

function setStatus(msg, isError) {
    const el = document.getElementById('status');
    el.textContent = msg || '';
    el.classList.toggle('error', !!isError);
    const pickerStatus = document.getElementById('road-picker-status');
    if (pickerStatus) pickerStatus.textContent = isError ? msg || '' : '';
}

/* ---------------------------------------------------------------- data --- */

async function loadWorlds() {
    setStatus('Loading worlds…');
    try {
        const res = await fetch('/api/surface_map/worlds');
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Failed to load worlds');
        const sel = document.getElementById('world-select');
        sel.innerHTML = '';
        data.worlds.forEach(w => {
            const opt = document.createElement('option');
            opt.value = w.mapID;
            opt.textContent = `${w.name} (${w.route_count} routes)`;
            sel.appendChild(opt);
        });
        setStatus('');
        if (data.worlds.length) {
            // Deep links use route slugs or world-qualified directional segment IDs.
            const want = getUrlParams();
            if (want.mode === 'free_ride') state.routeMode = want.mode;
            updateRouteModeButtons();
            const match = want.segment
                ? data.worlds.find(w => String(w.mapID) === want.segment.split(':')[0])
                : want.world && data.worlds.find(w => matchesSlug(want.world, w.name, w.mapID));
            if (want.segment && !match) throw new Error('Segment world not found.');
            const mapId = match ? match.mapID : data.worlds[0].mapID;
            sel.value = mapId;
            await loadWorld(mapId, match ? want.route : null, want.segment);
        }
    } catch (e) {
        setStatus(e.message, true);
    }
}

async function loadWorld(mapId, routeSlug = null, segmentId = null) {
    const request = ++state.worldRequest;
    closeRoadPicker();
    setStatus('Loading world…');
    state.routeRequest++;
    setRouteLoading(null);
    hideSatellite();
    state.route = null;
    state.activeHash = null;
    state.activeSegment = null;
    updateBrowseControls();
    state.hoverPoint = null;
    state.bgImage = null;
    document.getElementById('route-detail').style.display = 'none';
    updateRouteModeButtons();
    try {
        const res = await fetch(`/api/surface_map/world/${mapId}`);
        const data = await res.json();
        if (request !== state.worldRequest) return;
        if (!res.ok) throw new Error(data.error || 'Failed to load world');
        state.world = data;
        if (segmentId) state.browseType = 'segments';
        updateBrowseControls();
        buildLegend(data.colors);
        renderRouteList();
        fitToBounds(data.bounds);
        loadBackground(data.background);
        document.getElementById('map-hint').style.display = 'none';
        setStatus('');
        updateUrl();
        if (segmentId) {
            if (!(data.timing_segments || []).some(segment => segment.id === segmentId)) {
                throw new Error('Segment not found or complete geometry unavailable.');
            }
            await loadSegment(segmentId);
            return;
        }
        const route = routeSlug &&
            data.routes.find(r => matchesSlug(routeSlug, r.name, r.nameHash));
        if (route) await loadRoute(route.nameHash);
        else if (state.browseType === 'routes' && data.disconnected_routes && data.routes.length) {
            await loadRoute(data.routes[0].nameHash);
        }
    } catch (e) {
        if (request === state.worldRequest) setStatus(e.message, true);
    }
}

function loadBackground(bg) {
    if (!bg) { state.bgImage = null; renderBase(); return; }
    const img = new Image();
    img.onload = () => {
        if (state.world && state.world.background &&
            state.world.background.image === bg.image) {
            state.bgImage = img;
            renderBase();
        }
    };
    img.src = bg.image;
}

function loadRoute(hash, fromPicker = false) {
    return loadSelection(hash, 'routes', fromPicker);
}

function loadSegment(segmentId) {
    return loadSelection(segmentId, 'segments');
}

async function loadSelection(hash, browseType, fromPicker = false) {
    if (!fromPicker) closeRoadPicker();
    setStatus('');
    const request = ++state.routeRequest;
    const world = state.world;
    const mode = state.routeMode;
    setRouteLoading(hash);
    hideSatellite();
    try {
        const endpoint = browseType === 'segments'
            ? `/api/surface_map/segment/${encodeURIComponent(hash)}`
            : `/api/surface_map/route/${world.mapID}/${hash}?mode=${mode}`;
        const res = await fetch(endpoint);
        const data = await res.json();
        if (request !== state.routeRequest || state.world !== world) return;
        if (!res.ok) throw new Error(data.error || (browseType === 'segments' ? 'Failed to load segment' : 'Failed to load route'));
        state.route = data;
        state.browseType = browseType;
        state.routeMode = data.route_mode || mode;
        state.activeHash = browseType === 'routes' ? hash : null;
        state.activeSegment = browseType === 'segments' ? hash : null;
        updateBrowseControls();
        updateRouteModeButtons(data.available_modes);
        state.hoverPoint = null;
        state.pinnedPoint = null;
        buildCombinedPath(data);
        renderRouteDetail(data);
        renderRouteList();
        if (data.bounds) fitToBounds(data.bounds, 0.82);
        else renderBase();
        setStatus('');
        updateUrl();
        if (world.satellite_routes && browseType === 'routes') await showSatellite(data);
        return true;
    } catch (e) {
        if (request === state.routeRequest) setStatus(e.message, true);
    } finally {
        if (request === state.routeRequest && state.world === world) setRouteLoading(null);
    }
}

function videoGpsProjection(route) {
    const segments = [];
    for (const road of route.road_nodes || []) {
        const nodes = road.nodes || [];
        for (let index = 1; index < nodes.length; index++) {
            const start = nodes[index - 1], end = nodes[index];
            if (![start.x, start.z, start.lat, start.lng,
                end.x, end.z, end.lat, end.lng].every(Number.isFinite)) continue;
            const dx = end.x - start.x, dz = end.z - start.z;
            const length2 = dx * dx + dz * dz;
            if (!length2) continue;
            const cosLat = Math.cos((start.lat + end.lat) * Math.PI / 360);
            const east = (end.lng - start.lng) * cosLat;
            const north = end.lat - start.lat;
            segments.push({ start, dx, dz, length2, cosLat,
                along: (east * dx + north * dz) / length2,
                across: (north * dx - east * dz) / length2 });
        }
    }
    if (!segments.length) return null;
    const cache = new Map();
    return (x, y) => {
        const key = `${x},${y}`;
        if (cache.has(key)) return cache.get(key);
        let nearest, nearestDistance = Infinity;
        for (const segment of segments) {
            const dx = x - segment.start.x, dz = -y - segment.start.z;
            const fraction = Math.max(0, Math.min(1,
                (dx * segment.dx + dz * segment.dz) / segment.length2));
            const distance = (dx - fraction * segment.dx) ** 2 +
                (dz - fraction * segment.dz) ** 2;
            if (distance < nearestDistance) {
                nearestDistance = distance;
                nearest = segment;
            }
        }
        const dx = x - nearest.start.x, dz = -y - nearest.start.z;
        const point = {
            lat: nearest.start.lat + nearest.across * dx + nearest.along * dz,
            lng: nearest.start.lng + (nearest.along * dx - nearest.across * dz) / nearest.cosLat,
        };
        cache.set(key, point);
        return point;
    };
}

function loadGoogleMaps(key) {
    if (googleMapsAuthFailed) return Promise.reject(new Error('Google Maps authorization failed.'));
    if (window.google?.maps?.Map) return Promise.resolve(window.google.maps);
    if (!googleMapsPromise) {
        googleMapsPromise = new Promise((resolve, reject) => {
            const script = document.createElement('script');
            const fail = message => {
                script.remove();
                googleMapsPromise = null;
                reject(new Error(message));
            };
            window.initSurfaceSatelliteMaps = () => resolve(window.google.maps);
            window.gm_authFailure = () => {
                googleMapsAuthFailed = true;
                fail('Google Maps authorization failed. Check the API key, billing and allowed websites.');
                if (state.world?.disconnected_routes) {
                    hideSatellite();
                    renderBase();
                    setStatus('Satellite imagery unavailable: Google Maps authorization failed.', true);
                }
            };
            const url = new URL('https://maps.googleapis.com/maps/api/js');
            url.search = new URLSearchParams({ key, callback: 'initSurfaceSatelliteMaps',
                loading: 'async', v: 'quarterly' });
            script.src = url.href;
            script.async = true;
            script.onerror = () => fail('Google Maps could not be loaded.');
            document.head.appendChild(script);
        });
    }
    return googleMapsPromise;
}

function hideSatellite() {
    state.satelliteActive = false;
    const element = document.getElementById('satellite-map');
    if (element) element.hidden = true;
    if (canvas) canvas.hidden = false;
    if (!state.satellite) return;
    for (const line of state.satellite.lines) line.setMap(null);
    state.satellite.lines = [];
    state.satellite.hover.setMap(null);
    state.satellite.pinned.setMap(null);
}

async function showSatellite(route) {
    const request = state.routeRequest;
    const project = videoGpsProjection(route);
    const key = document.querySelector('meta[name="google-maps-api-key"]')?.content;
    if (!project || !key) {
        setStatus(!key ? 'Satellite imagery unavailable: Google Maps API key is not configured.' :
            'Satellite imagery unavailable: this route has no usable GPS coordinates.', true);
        return;
    }
    setStatus('Loading satellite imagery...');
    try {
        const maps = await loadGoogleMaps(key);
        if (state.route !== route || request !== state.routeRequest ||
            !state.world?.satellite_routes) return;
        if (googleMapsAuthFailed) throw new Error('Google Maps authorization failed.');
        const element = document.getElementById('satellite-map');
        element.hidden = false;
        if (!state.satellite) {
            const map = new maps.Map(element, {
                mapTypeId: 'satellite', tilt: 0, heading: 0,
                mapTypeControl: false, streetViewControl: false,
                rotateControl: false, fullscreenControl: true,
                gestureHandling: 'greedy',
            });
            state.satellite = { map, lines: [],
                hover: new maps.Circle({ clickable: false, zIndex: 5 }),
                pinned: new maps.Circle({ clickable: false, zIndex: 4 }) };
            map.addListener('zoom_changed', paintSatelliteMarkers);
            map.addListener('idle', updateMapScale);
        }
        state.satellite.project = project;
        state.satelliteActive = true;
        canvas.hidden = true;
        maps.event.trigger(state.satellite.map, 'resize');
        fitSatelliteRoute();
        renderBase();
        setStatus('');
    } catch (error) {
        if (state.route !== route || request !== state.routeRequest) return;
        hideSatellite();
        renderBase();
        setStatus(`Satellite imagery unavailable: ${error.message}`, true);
    }
}

function satellitePath(leg) {
    if (!leg) return [];
    return leg.x.map((x, index) => state.satellite.project(x, leg.y[index]));
}

function fitSatelliteRoute() {
    if (!state.satelliteActive || !state.route) return;
    const bounds = new window.google.maps.LatLngBounds();
    for (const leg of [state.route.leadin, state.route.route]) {
        for (const point of satellitePath(leg)) bounds.extend(point);
    }
    if (!bounds.isEmpty()) state.satellite.map.fitBounds(bounds, 40);
}

function renderSatellite() {
    const satellite = state.satellite;
    for (const line of satellite.lines) line.setMap(null);
    satellite.lines = [];
    const addLine = (path, color, weight, extra = {}) => {
        satellite.lines.push(new window.google.maps.Polyline({
            map: satellite.map, path, strokeColor: color, strokeWeight: weight,
            clickable: false, ...extra,
        }));
    };
    if (state.showNetwork) {
        for (const segment of networkSegments(state.world, state.route)) {
            addLine(satellitePath(segment), state.world.colors[segment.surface] || '#555a63', 3);
        }
    }
    for (const leg of [state.route.leadin, state.route.route]) {
        if (!leg) continue;
        const path = satellitePath(leg);
        addLine(path, '#101820', 6, { strokeOpacity: 0.7, zIndex: 1 });
        if (leg === state.route.leadin) {
            addLine(path, '#ffffff', 3, { strokeOpacity: 0, zIndex: 2, icons: [{
                icon: { path: 'M 0,-1 0,1', strokeOpacity: 1, scale: 2 },
                offset: '0', repeat: '12px',
            }] });
        } else addLine(path, '#f7931e', 4, { zIndex: 2 });
    }
    paintSatelliteMarkers();
}

function paintSatelliteMarkers() {
    if (!state.satelliteActive) return;
    const satellite = state.satellite;
    for (const [marker, point, color, filled] of [
        [satellite.hover, state.hoverPoint, '#f7931e', false],
        [satellite.pinned, state.pinnedPoint, '#2ec4ff', true],
    ]) {
        if (!point) { marker.setMap(null); continue; }
        const center = satellite.project(point.x, point.y);
        const metresPerPixel = 156543.03392 * Math.cos(center.lat * Math.PI / 180) /
            2 ** (satellite.map.getZoom() || 0);
        marker.setOptions({ map: satellite.map, center, radius: 7 * metresPerPixel,
            fillColor: filled ? color : '#ffffff', fillOpacity: 1,
            strokeColor: filled ? '#ffffff' : color, strokeWeight: 3 });
    }
}

/* --------------------------------------------------------------- url --- */

// Deep-link state: ?world=<world-slug>&route=<route-slug>.
function slugify(s) {
    return (s || '').toLowerCase().trim()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '');
}

// Match a URL token against a name's slug (also accepts the legacy numeric id).
function matchesSlug(token, name, id) {
    return token === slugify(name) || token === String(id);
}

function getUrlParams() {
    try {
        const p = new URL(window.location.href).searchParams;
        return { world: p.get('world'), route: p.get('route'), mode: p.get('mode'), segment: p.get('segment') };
    } catch (e) {
        return { world: null, route: null, mode: null, segment: null };
    }
}

function updateUrl() {
    const p = new URLSearchParams();
    if (state.world) p.set('world', slugify(state.world.name));
    if (state.activeSegment != null) p.set('segment', state.activeSegment);
    if (state.activeHash != null && state.world) {
        const r = state.world.routes.find(r => r.nameHash === state.activeHash);
        if (r) p.set('route', slugify(r.name));
        p.set('mode', state.routeMode);
    }
    const qs = p.toString();
    history.replaceState(null, '', qs ? `${location.pathname}?${qs}` : location.pathname);
}

async function copyRouteLink() {
    updateUrl();
    const url = window.location.href;
    const btn = document.getElementById('btn-copy-link');
    const done = ok => {
        const prev = btn.textContent;
        btn.textContent = ok ? 'Copied!' : 'Copy failed';
        setTimeout(() => { btn.textContent = prev; }, 1500);
    };
    try {
        await navigator.clipboard.writeText(url);
        done(true);
    } catch (e) {
        done(false);
    }
}

/* ------------------------------------------------------------- sidebar --- */

// Zwift route sportType: 2 = running. Every other value (-1, 0, 1, 3) is a
// cycling route entry; runnable routes get their own separate value-2 entry.
function sportIsCycling(v) { return v !== 2; }
function sportIsRunning(v) { return v === 2; }
function sportLabel(v) { return v === 2 ? 'Running' : 'Cycling'; }

function updateBrowseControls() {
    const segments = state.browseType === 'segments';
    document.querySelectorAll('#browse-type .sport-btn').forEach(button => {
        const active = button.dataset.browse === state.browseType;
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
    });
    document.getElementById('browse-title').textContent = segments ? 'Segments' : 'Routes';
    document.getElementById('route-search').placeholder = segments ? 'Search segments…' : 'Search routes…';
    document.getElementById('route-mode').hidden = segments;
    document.getElementById('sport-filter').hidden = segments;
    document.getElementById('btn-matching-routes').hidden = state.activeSegment == null;
}

function setBrowseType(type) {
    if (type === state.browseType) return;
    state.browseType = type;
    state.routeFilter = '';
    document.getElementById('route-search').value = '';
    updateBrowseControls();
    clearRoute();
}

function updateRouteModeButtons(available = ['free_ride', 'race']) {
    document.querySelectorAll('#route-mode .sport-btn').forEach(button => {
        const active = button.dataset.mode === state.routeMode;
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
        button.disabled = !available.includes(button.dataset.mode);
        button.title = button.disabled ? 'No free-ride version in the route definition' : '';
    });
}

function setRouteMode(mode) {
    if (!['free_ride', 'race'].includes(mode)) return;
    closeRoadPicker();
    state.routeMode = mode;
    updateRouteModeButtons();
    renderRouteList();
    if (state.activeHash != null) return loadRoute(state.activeHash);
    updateUrl();
}

function setRouteLoading(hash) {
    state.loadingHash = hash;
    for (const listId of ['route-list', 'road-picker-list']) {
        for (const item of document.getElementById(listId).children) {
            item.setAttribute('aria-busy', String(hash != null && item.dataset.hash === String(hash)));
        }
    }
}

function closeRoadPicker(cancelPending = true) {
    if (cancelPending && state.roadPickerRequest != null && state.roadPickerRequest === state.routeRequest) {
        state.routeRequest++;
        setRouteLoading(null);
    }
    state.roadPickerRequest = null;
    const picker = document.getElementById('road-route-picker');
    if (picker.open) picker.close();
}

async function showRoadRoutes(hit) {
    if (!hit || !state.world) return;
    const tolerance2 = (state.world.road_match_tolerance ?? 5) ** 2;
    const routes = state.world.routes.filter(route => {
        const paths = route.road_paths?.[state.routeMode] || route.road_paths?.race || {};
        const pieces = state.world.disconnected_routes ? [paths[String(hit.road_id)] || []] : Object.values(paths);
        return pieces.some(run => run.some(path => polylineDistance2(hit.point, path) <= tolerance2));
    });
    if (!routes.length) return;
    if (routes.length === 1) return loadRoute(routes[0].nameHash);
    showRoutePicker(routes, 'Routes at this point');
}

async function showMatchingRoutes() {
    if (state.activeSegment == null) return;
    const hashes = state.route?.matching_route_hashes;
    if (!Array.isArray(hashes)) {
        setStatus('Matching route information is unavailable for this segment. Reload the segment and try again.', true);
        return;
    }
    const world = state.world;
    const segment = state.activeSegment;
    const request = state.routeRequest;
    const button = document.getElementById('btn-matching-routes');
    button.disabled = true;
    setStatus('Loading matching route starts…');
    try {
        const response = await fetch(`/api/surface_map/segment/${encodeURIComponent(segment)}/routes`);
        const data = await response.json();
        if (state.world !== world || state.activeSegment !== segment || state.routeRequest !== request) return;
        if (!response.ok) throw new Error(data.error || 'Could not load matching route starts.');
        if (!Array.isArray(data.routes)) throw new Error('Invalid matching route start information.');
        const starts = new Map(data.routes.map(route => [route.nameHash, route]));
        const routes = world.routes.filter(route => hashes.includes(route.nameHash));
        setStatus('');
        showRoutePicker(routes, `Routes containing ${state.route.name}`, starts);
    } catch (error) {
        if (state.world === world && state.activeSegment === segment && state.routeRequest === request) {
            setStatus(error.message, true);
        }
    } finally {
        button.disabled = false;
    }
}

function showRoutePicker(routes, title, segmentStarts = null) {
    closeRoadPicker();
    const picker = document.getElementById('road-route-picker');
    const list = document.getElementById('road-picker-list');
    document.getElementById('road-picker-title').textContent = title;
    document.getElementById('road-picker-status').textContent = '';
    const search = document.getElementById('road-picker-search');
    search.value = '';
    search.oninput = event => {
        const filter = event.target.value.toLowerCase();
        for (const item of list.children) item.hidden = !item.dataset.name.includes(filter);
    };
    list.innerHTML = '';
    if (!routes.length) {
        const item = document.createElement('li');
        item.textContent = 'No routes contain this segment.';
        list.appendChild(item);
    }
    for (const route of routes) {
        const item = document.createElement('li');
        item.dataset.hash = String(route.nameHash);
        item.dataset.name = route.name.toLowerCase();
        const button = document.createElement('button');
        button.type = 'button';
        const leadin = state.routeMode === 'free_ride' ? route.free_ride_leadin_distance_m : route.leadin_distance_m;
        button.innerHTML = `${escapeHtml(route.name)}<span class="r-meta">` +
            `${((route.distance_m + (leadin ?? 0)) / 1000).toFixed(1)} km &middot; ${sportLabel(route.sport_type)}</span>`;
        if (segmentStarts) {
            const start = segmentStarts.get(route.nameHash);
            const details = document.createElement('span');
            details.className = 'r-meta';
            const unavailable = {
                free_ride_unavailable: 'Free-ride version unavailable',
                leadin_unavailable: 'Free-ride lead-in unavailable',
                not_on_free_ride: 'Segment not on the free-ride course',
                start_unavailable: 'Segment start unavailable',
            };
            details.textContent = start?.status === 'available' && Number.isFinite(start.start_distance_m)
                ? `Segment starts at ${(start.start_distance_m / 1000).toFixed(2)} km (free ride, including lead-in)`
                : unavailable[start?.status] || 'Segment start information unavailable';
            button.appendChild(details);
        }
        button.addEventListener('click', async () => {
            const loading = loadRoute(route.nameHash, true);
            const request = state.routeRequest;
            state.roadPickerRequest = request;
            const loaded = await loading;
            if (state.roadPickerRequest !== request) return;
            state.roadPickerRequest = null;
            if (loaded && state.routeRequest === request && state.activeHash === route.nameHash) closeRoadPicker(false);
        });
        item.appendChild(button);
        list.appendChild(item);
    }
    setRouteLoading(state.loadingHash);
    picker.showModal();
}

function renderRouteList() {
    const ul = document.getElementById('route-list');
    ul.innerHTML = '';
    if (!state.world) return;
    const filter = state.routeFilter.toLowerCase();
    if (state.browseType === 'segments') {
        const all = state.world.timing_segments || [];
        const segments = all.filter(segment => !filter || segment.name.toLowerCase().includes(filter));
        document.getElementById('route-count').textContent = `${segments.length}/${all.length}`;
        for (const segment of segments) {
            const li = document.createElement('li');
            li.dataset.hash = segment.id;
            li.classList.toggle('active', segment.id === state.activeSegment);
            li.innerHTML = `${escapeHtml(segment.name)}<span class="r-meta">${segment.distance_km.toFixed(1)} km · ${Math.round(segment.ascent_m)} m ↑</span>`;
            li.addEventListener('click', () => {
                if (segment.id === state.activeSegment) clearRoute();
                else loadSegment(segment.id);
            });
            ul.appendChild(li);
        }
        if (!segments.length) {
            const empty = document.createElement('li');
            empty.textContent = all.length ? 'No matching segments.' : 'No complete timed segments available in this world.';
            ul.appendChild(empty);
        }
        setRouteLoading(state.loadingHash);
        return;
    }
    const sf = state.sportFilter;
    const routes = state.world.routes.filter(r => {
        if (filter && !r.name.toLowerCase().includes(filter)) return false;
        if (sf === 'cycling') return sportIsCycling(r.sport_type);
        if (sf === 'running') return sportIsRunning(r.sport_type);
        return true;
    });

    document.getElementById('route-count').textContent =
        `${routes.length}/${state.world.routes.length}`;

    routes.forEach(r => {
        const li = document.createElement('li');
        li.dataset.hash = String(r.nameHash);
        if (r.nameHash === state.activeHash) li.classList.add('active');
        const leadin = state.routeMode === 'free_ride' ? r.free_ride_leadin_distance_m : r.leadin_distance_m;
        const dist = ((r.distance_m + (leadin ?? 0)) / 1000).toFixed(1);
        const asc = Math.round(r.ascent_m + (state.routeMode === 'free_ride' ? r.free_ride_leadin_ascent_m ?? 0 : r.leadin_ascent_m));
        const badge = state.routeMode === 'free_ride' && r.available_modes && !r.available_modes.includes('free_ride')
            ? '<span class="r-badge">Race only</span>' : r.event_only ? '<span class="r-badge">Event</span>' : '';
        const sport = sportLabel(r.sport_type);
        const sportBadge =
            `<span class="sport-tag sport-${sport.toLowerCase()}">${sport}</span>`;
        li.innerHTML = `${escapeHtml(r.name)}${badge}` +
            `<span class="r-meta">${dist} km${leadin == null ? ' course' : ''} · ${asc} m ↑${sportBadge}</span>`;
        li.addEventListener('click', () => {
            if (r.nameHash === state.activeHash) clearRoute();
            else loadRoute(r.nameHash);
        });
        ul.appendChild(li);
    });
    setRouteLoading(state.loadingHash);
}

function clearRoute() {
    closeRoadPicker();
    state.routeRequest++;
    setRouteLoading(null);
    hideSatellite();
    state.route = null;
    state.activeHash = null;
    state.activeSegment = null;
    updateBrowseControls();
    state.hoverPoint = null;
    state.pinnedPoint = null;
    state.combined = [];
    document.getElementById('route-detail').style.display = 'none';
    updateRouteModeButtons();
    renderRouteList();
    if (state.world) fitToBounds(state.world.bounds);
    updateUrl();
}

function renderRouteDetail(d) {
    const panel = document.getElementById('route-detail');
    panel.style.display = '';
    document.getElementById('rd-name').textContent = d.name;
    const startStatus = document.getElementById('rd-start-status');
    startStatus.hidden = !d.start_geometry_status;
    startStatus.textContent = d.start_geometry_status === 'portal_spline'
        ? 'Native portal ascent (100%)' : d.start_geometry_status === 'missing_leadin'
        ? 'Start geometry unavailable' : d.route_mode === 'free_ride'
        ? d.start_spawn_source === 'meetup' ? 'Meetup spawn-range midpoint (free-ride fallback)' : 'Spawn-range midpoint'
        : 'Native race approach';
    startStatus.title = d.start_position_source || '';

    const totalKm = ((d.distance_m + (d.leadin_distance_m ?? 0)) / 1000).toFixed(1);
    const ascent = Math.round(d.ascent_m);
    const leadinKm = d.leadin_distance_m == null ? 'Unknown' : d.leadin_distance_m < 1000
        ? `${Math.round(d.leadin_distance_m)} m` : `${(d.leadin_distance_m / 1000).toFixed(2)} km`;
    document.getElementById('rd-stats').innerHTML = `
        <div class="stat"><span class="v">${totalKm} km</span><span class="k">${d.leadin_distance_m == null ? 'Course distance' : 'Distance'}</span></div>
        <div class="stat"><span class="v">${ascent} m</span><span class="k">Ascent</span></div>
        <div class="stat"><span class="v">${leadinKm}</span><span class="k">Lead-in</span></div>`;

    renderBreakdown(d.breakdown);
    renderElevation(d);
}

function renderBreakdown(breakdown) {
    const el = document.getElementById('rd-breakdown');
    if (!breakdown || !breakdown.length) { el.innerHTML = ''; return; }
    const total = breakdown.reduce((s, b) => s + b.distance_m, 0) || 1;
    const bar = breakdown.map(b =>
        `<span style="width:${(b.distance_m / total * 100).toFixed(2)}%;background:${b.color}" title="${b.surface}"></span>`
    ).join('');
    const key = breakdown.map(b => {
        const pct = (b.distance_m / total * 100).toFixed(0);
        const km = (b.distance_m / 1000).toFixed(1);
        return `<span class="item"><span class="swatch" style="background:${b.color}"></span>${b.surface} · ${km} km (${pct}%)</span>`;
    }).join('');
    el.innerHTML = `<div class="bar">${bar}</div><div class="bkey">${key}</div>`;
}

function buildLegend(colors) {
    const el = document.getElementById('legend');
    el.innerHTML = Object.entries(colors).map(([surf, col]) =>
        `<span class="item"><span class="swatch" style="background:${col}"></span>${surf}</span>`
    ).join('');
}

/* ------------------------------------------------------------ elevation --- */

function elevationShapes() {
    const shapes = [];
    if (state.elevationLeadinKm != null) {
        shapes.push({
            type: 'line', x0: state.elevationLeadinKm, x1: state.elevationLeadinKm,
            y0: 0, y1: 1, yref: 'paper',
            line: { color: 'rgba(255,255,255,0.35)', width: 1, dash: 'dash' },
        });
    }
    if (state.pinnedPoint) {
        shapes.push({
            type: 'line', x0: state.pinnedPoint.km, x1: state.pinnedPoint.km,
            y0: 0, y1: 1, yref: 'paper',
            line: { color: '#2ec4ff', width: 1.5, dash: 'dash' },
        });
    }
    return shapes;
}

function buildCombinedPath(d) {
    const combined = [];
    const routeOffset = d.route_offset_m ?? d.leadin?.d?.at(-1) ?? 0;
    const push = (leg, offset) => {
        if (!leg) return;
        for (let i = 0; i < leg.d.length; i++) {
            combined.push({ dist_m: leg.d[i] + offset, x: leg.x[i], y: leg.y[i] });
        }
    };
    push(d.leadin, 0);
    push(d.route, routeOffset);
    state.combined = combined;
}

function renderElevation(d) {
    const colors = (state.world && state.world.colors) || {};
    const routeOffset = d.route_offset_m ?? d.leadin?.d?.at(-1) ?? 0;
    const traces = [];
    const segmentShapes = [];
    const segmentAnnotations = [];
    (d.segments || []).forEach((segment, index) => {
        if (segment.start_distance_m == null || segment.end_distance_m == null) return;
        const color = segment.type === 'kom' ? '#e85d75' : '#2ec4ff';
        const label = `${segment.name}${segment.pass > 1 ? ` ${segment.pass}` : ''}`;
        segmentShapes.push({
            type: 'rect', x0: segment.start_distance_m / 1000, x1: segment.end_distance_m / 1000,
            y0: 0, y1: 1, yref: 'paper', fillcolor: color,
            opacity: 0.12, line: { color, width: 1 },
        });
        segmentAnnotations.push({
            x: (segment.start_distance_m + segment.end_distance_m) / 2000,
            y: 1, yref: 'paper', yshift: index % 2 ? -28 : -8,
            text: label, showarrow: false, font: { color, size: 10 },
        });
    });
    let combinedIdx = 0;

    // Emit one line trace per contiguous run of the same surface so each run is
    // coloured. legendgroup keeps one legend entry per surface.
    const seenSurface = new Set();
    const addLeg = (leg, offset, dash) => {
        if (!leg || !leg.d.length) return combinedIdx;
        let runStart = 0;
        for (let i = 1; i <= leg.d.length; i++) {
            const boundary = (i === leg.d.length) || (leg.surface[i] !== leg.surface[runStart]);
            if (!boundary) continue;
            const surf = leg.surface[runStart];
            const xs = [], ys = [], cd = [];
            for (let j = runStart; j <= Math.min(i, leg.d.length - 1); j++) {
                xs.push((leg.d[j] + offset) / 1000);
                ys.push(leg.alt[j]);
                cd.push(combinedIdx + j);
            }
            const showLegend = !seenSurface.has(surf) && dash !== 'dot';
            seenSurface.add(surf);
            traces.push({
                x: xs, y: ys, customdata: cd,
                mode: 'lines', type: 'scatter',
                line: { color: colors[surf] || '#888', width: dash === 'dot' ? 2 : 3, dash: dash || 'solid' },
                name: surf, legendgroup: surf, showlegend: showLegend,
                hovertemplate: `%{x:.2f} km · %{y:.0f} m<br>${surf}<extra></extra>`,
            });
            runStart = i;
        }
        return combinedIdx + leg.d.length;
    };

    combinedIdx = addLeg(d.leadin, 0, 'dot');
    combinedIdx = addLeg(d.route, routeOffset, 'solid');

    (d.escalators || []).forEach((escalator, index) => {
        const start = escalator.start_distance_m / 1000;
        const end = escalator.end_distance_m / 1000;
        const midpoint = (start + end) / 2;
        let nearest = 0;
        state.combined.forEach((point, i) => {
            if (Math.abs(point.dist_m / 1000 - midpoint)
                    < Math.abs(state.combined[nearest].dist_m / 1000 - midpoint)) nearest = i;
        });
        segmentShapes.push({
            type: 'rect', x0: start, x1: end, y0: 0, y1: 1, yref: 'paper',
            fillcolor: '#f4bd50', opacity: 0.2, line: { width: 0 },
        });
        traces.push({
            x: [start, end], y: [0.04, 0.04], yaxis: 'y2',
            customdata: [nearest, nearest], type: 'scatter', mode: 'lines+markers',
            line: { color: '#f4bd50', width: 6 }, marker: { symbol: 'triangle-up', size: 8 },
            name: 'Escalator', legendgroup: 'escalators', showlegend: index === 0,
            hovertemplate: `Escalator (${escalator.name})<br>${start.toFixed(2)}-${end.toFixed(2)} km`
                + `<br>Trainer slope: ${Math.round(escalator.trainer_slope_scale * 100)}%<extra></extra>`,
        });
    });

    // Lead-in boundary; the pinned-point line is added on click via relayout.
    state.elevationLeadinKm = d.leadin?.d?.length && routeOffset > 0
        ? routeOffset / 1000 : null;

    const layout = {
        margin: { l: 48, r: 12, t: 10, b: 40 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#c8ccd2', size: 11 },
        xaxis: { title: 'Distance (km)', gridcolor: 'rgba(255,255,255,0.07)', zeroline: false },
        yaxis: { title: 'Elevation (m)', gridcolor: 'rgba(255,255,255,0.07)', zeroline: false },
        yaxis2: { overlaying: 'y', range: [0, 1], visible: false, fixedrange: true },
        legend: { orientation: 'h', y: 1.12, font: { size: 10 } },
        shapes: [...elevationShapes(), ...segmentShapes],
        annotations: segmentAnnotations,
        hovermode: 'closest',
    };

    const chart = document.getElementById('elevation-chart');
    Plotly.react(chart, traces, layout, { displayModeBar: false, responsive: true });

    chart.removeAllListeners?.('plotly_hover');
    chart.removeAllListeners?.('plotly_unhover');
    chart.removeAllListeners?.('plotly_click');
    chart.on('plotly_hover', ev => {
        const pt = ev.points[0];
        const idx = pt.customdata;
        const c = state.combined[idx];
        if (c) { state.hoverPoint = { x: c.x, y: c.y }; paint(); }
    });
    chart.on('plotly_unhover', () => { state.hoverPoint = null; paint(); });
    chart.on('plotly_click', ev => {
        const c = state.combined[ev.points[0].customdata];
        if (!c) return;
        // Toggle the frozen marker when clicking the same point again.
        const same = state.pinnedPoint
            && state.pinnedPoint.x === c.x && state.pinnedPoint.y === c.y;
        state.pinnedPoint = same ? null : { x: c.x, y: c.y, km: c.dist_m / 1000 };
        Plotly.relayout(chart, { shapes: [...elevationShapes(), ...segmentShapes] });
        paint();
    });
}

/* --------------------------------------------------------------- canvas --- */

function updateMapScale() {
    const element = document.getElementById('map-scale');
    if (!element) return;
    let metersPerCssPixel = state.world?.meters_per_plot_x * state.dpr / state.scale;
    if (state.satelliteActive) {
        const map = state.satellite.map;
        const latitude = map.getBounds()?.getSouthWest().lat();
        const zoom = map.getZoom();
        metersPerCssPixel = Number.isFinite(latitude) && Number.isFinite(zoom)
            ? 2 * Math.PI * 6378137 * Math.cos(latitude * Math.PI / 180) / (256 * 2 ** zoom)
            : NaN;
    }
    const measurement = mapScaleMeasurement(metersPerCssPixel);
    element.hidden = !measurement;
    if (!measurement) return;
    element.classList.toggle('satellite-scale', state.satelliteActive);
    element.setAttribute('aria-label', `Map distance scale: ${measurement.label}`);
    document.getElementById('map-scale-label').textContent = measurement.label;
    document.getElementById('map-scale-bar').style.width = `${measurement.width}px`;
}

function resizeCanvas() {
    const rect = canvas.parentElement.getBoundingClientRect();
    state.dpr = window.devicePixelRatio || 1;
    const w = Math.round(rect.width * state.dpr);
    const h = Math.round(rect.height * state.dpr);
    canvas.width = w; canvas.height = h;
    baseCanvas.width = w; baseCanvas.height = h;
    if (state.world) {
        if (state.route && state.route.bounds) fitToBounds(state.route.bounds, 0.82);
        else fitToBounds(state.world.bounds);
    }
}

function fitToBounds(b, pad = 0.94) {
    if (state.satelliteActive) { fitSatelliteRoute(); return; }
    const w = canvas.width, h = canvas.height;
    const bw = Math.max(b.max_x - b.min_x, 1);
    const bh = Math.max(b.max_y - b.min_y, 1);
    state.scale = Math.min(w / bw, h / bh) * pad;
    const cx = (b.min_x + b.max_x) / 2;
    const cy = (b.min_y + b.max_y) / 2;
    state.offsetX = w / 2 - cx * state.scale;
    state.offsetY = h / 2 - cy * state.scale;
    renderBase();
}

function toScreen(x, y) {
    return { sx: x * state.scale + state.offsetX, sy: y * state.scale + state.offsetY };
}
function toWorld(sx, sy) {
    return { x: (sx - state.offsetX) / state.scale, y: (sy - state.offsetY) / state.scale };
}

function networkSegments(world, route) {
    if (!world.disconnected_routes) return world.segments;
    const roadIds = new Set((route?.road_nodes || []).map(road => road.road_id));
    return world.segments.filter(segment => roadIds.has(segment.road_id));
}

function renderBase() {
    updateMapScale();
    if (!state.world) return;
    if (state.satelliteActive) { renderSatellite(); return; }
    const g = baseCtx;
    g.clearRect(0, 0, baseCanvas.width, baseCanvas.height);
    g.lineJoin = 'round';
    g.lineCap = 'round';

    // Map PNG background (GPS-calibrated worlds), drawn in plot space.
    const bg = state.world.background;
    if (state.bgImage && bg) {
        const p0 = toScreen(0, 0);
        const p1 = toScreen(bg.width, bg.height);
        g.drawImage(state.bgImage, p0.sx, p0.sy, p1.sx - p0.sx, p1.sy - p0.sy);
    }

    // Recompute the full-world fit so resizing does not change relative widths.
    const b = state.world.bounds;
    state.baseScale = Math.min(canvas.width / Math.max(b.max_x - b.min_x, 1),
                               canvas.height / Math.max(b.max_y - b.min_y, 1)) * 0.94;
    const zoomK = state.baseScale ? state.scale / state.baseScale : 1;

    if (state.showNetwork) {
        const roadW = mapStrokeWidth(1.5, zoomK, state.dpr);
        const colors = state.world.colors;
        networkSegments(state.world, state.route).forEach(seg => {
            g.strokeStyle = colors[seg.surface] || '#555a63';
            g.lineWidth = roadW;
            g.beginPath();
            const xs = seg.x, ys = seg.y;
            for (let i = 0; i < xs.length; i++) {
                const p = toScreen(xs[i], ys[i]);
                if (i === 0) g.moveTo(p.sx, p.sy); else g.lineTo(p.sx, p.sy);
            }
            g.stroke();
        });
    }

    if (state.route) {
        drawLeg(g, state.route.leadin, 'rgba(255,255,255,0.5)', 2.5, true, zoomK);
        drawLeg(g, state.route.route, '#f7931e', 3.5, false, zoomK);
        drawRouteSegments(g, state.route.segments, zoomK);
    }
}

function drawRouteSegments(g, segments, zoomK) {
    if (!segments || !segments.length) return;
    const radius = Math.max(4 * state.dpr, mapStrokeWidth(4, zoomK, state.dpr));
    segments.forEach((segment, index) => {
        const path = segment.path.map(point => toScreen(point.x, point.y));
        const start = path[0];
        const end = path[path.length - 1];
        g.strokeStyle = segment.type === 'kom' ? '#e85d75' : '#2ec4ff';
        g.lineWidth = mapStrokeWidth(2, zoomK, state.dpr);
        g.setLineDash([5, 4]);
        g.beginPath();
        path.forEach((point, pointIndex) => {
            if (pointIndex === 0) g.moveTo(point.sx, point.sy);
            else g.lineTo(point.sx, point.sy);
        });
        g.stroke();
        g.setLineDash([]);
        [start, end].forEach((point, pointIndex) => {
            g.beginPath();
            g.arc(point.sx, point.sy, radius, 0, Math.PI * 2);
            g.fillStyle = pointIndex === 0 ? '#fff' : g.strokeStyle;
            g.fill();
            g.strokeStyle = '#101820';
            g.lineWidth = 2 * state.dpr;
            g.stroke();
        });
        g.font = `${Math.max(10, 11 * (state.dpr || 1))}px Segoe UI`;
        g.fillStyle = '#fff';
        g.strokeStyle = 'rgba(0,0,0,0.8)';
        g.lineWidth = 3 * state.dpr;
        const label = `${segment.name}${segment.pass > 1 ? ` ${segment.pass}` : ''}`;
        g.strokeText(label, start.sx + radius + 3 * state.dpr, start.sy - radius - 2 * state.dpr);
        g.fillText(label, start.sx + radius + 3 * state.dpr, start.sy - radius - 2 * state.dpr);
    });
}

function drawLeg(g, leg, color, baseWidth, dashed, zoomK) {
    if (!leg || !leg.x.length) return;
    const w = mapStrokeWidth(baseWidth, zoomK, state.dpr);
    // Dark casing for contrast against same-coloured roads.
    g.lineWidth = w + 2 * state.dpr;
    g.strokeStyle = 'rgba(0,0,0,0.55)';
    g.setLineDash([]);
    strokePath(g, leg);
    g.lineWidth = w;
    g.strokeStyle = color;
    g.setLineDash(dashed ? [8, 6] : []);
    strokePath(g, leg);
    g.setLineDash([]);
}

function strokePath(g, leg) {
    g.beginPath();
    for (let i = 0; i < leg.x.length; i++) {
        const p = toScreen(leg.x[i], leg.y[i]);
        if (i === 0) g.moveTo(p.sx, p.sy); else g.lineTo(p.sx, p.sy);
    }
    g.stroke();
}

function paint() {
    if (state.satelliteActive) { paintSatelliteMarkers(); return; }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(baseCanvas, 0, 0);
    if (state.pinnedPoint) drawMarker(state.pinnedPoint, '#2ec4ff', true);
    if (state.hoverPoint) drawMarker(state.hoverPoint, '#f7931e', false);
}

function drawMarker(pt, color, filled) {
    const p = toScreen(pt.x, pt.y);
    ctx.beginPath();
    ctx.arc(p.sx, p.sy, 7 * state.dpr, 0, Math.PI * 2);
    ctx.fillStyle = filled ? color : '#fff';
    ctx.strokeStyle = filled ? '#fff' : color;
    ctx.lineWidth = 3;
    ctx.fill();
    ctx.stroke();
}

// Repaint after every base render on the next frame.
const _origRenderBase = renderBase;
renderBase = function () { _origRenderBase(); requestAnimationFrame(paint); };

/* --------------------------------------------------------------- events --- */

function nearestPolylinePoint(point, path) {
    let closest = {distance: Infinity, point: null};
    if (!path) return closest;
    if (path.x.length === 1) return {distance: (point.x - path.x[0]) ** 2 + (point.y - path.y[0]) ** 2,
        point: {x: path.x[0], y: path.y[0]}};
    for (let index = 1; index < path.x.length; index++) {
        const startX = path.x[index - 1], startY = path.y[index - 1];
        const dx = path.x[index] - startX, dy = path.y[index] - startY;
        const length2 = dx * dx + dy * dy;
        const fraction = length2 ? Math.max(0, Math.min(1,
            ((point.x - startX) * dx + (point.y - startY) * dy) / length2)) : 0;
        const projected = {x: startX + fraction * dx, y: startY + fraction * dy};
        const distance = (point.x - projected.x) ** 2 + (point.y - projected.y) ** 2;
        if (distance < closest.distance) closest = {distance, point: projected};
    }
    return closest;
}

function polylineDistance2(point, path) {
    return nearestPolylinePoint(point, path).distance;
}

function pickRoad(clientX, clientY) {
    if (!state.world) return null;
    const rect = canvas.getBoundingClientRect();
    if (clientX < rect.left || clientX > rect.left + rect.width ||
        clientY < rect.top || clientY > rect.top + rect.height) return null;
    const point = toWorld((clientX - rect.left) * state.dpr, (clientY - rect.top) * state.dpr);
    let closest = (8 * state.dpr / state.scale) ** 2;
    if (!state.showNetwork && Math.min(polylineDistance2(point, state.route?.route),
        polylineDistance2(point, state.route?.leadin)) > closest) return null;
    let hit = null;
    for (const segment of state.world.segments) {
        if (segment.road_id == null) continue;
        const projection = nearestPolylinePoint(point, segment);
        if (projection.distance < closest) {
            closest = projection.distance;
            hit = {road_id: segment.road_id, point: projection.point};
        }
    }
    return hit;
}

function bindEvents() {
    const picker = document.getElementById('road-route-picker');
    document.getElementById('road-picker-close').addEventListener('click', () => closeRoadPicker());
    picker.addEventListener('cancel', event => { event.preventDefault(); closeRoadPicker(); });
    picker.addEventListener('click', event => {
        const bounds = picker.getBoundingClientRect();
        if (event.target === picker && (event.clientX < bounds.left || event.clientX > bounds.right ||
            event.clientY < bounds.top || event.clientY > bounds.bottom)) closeRoadPicker();
    });
    document.querySelectorAll('#route-mode .sport-btn').forEach(button => {
        button.addEventListener('click', () => setRouteMode(button.dataset.mode));
    });
    document.querySelectorAll('#browse-type .sport-btn').forEach(button => {
        button.addEventListener('click', () => setBrowseType(button.dataset.browse));
    });
    document.getElementById('world-select').addEventListener('change', e => {
        if (e.target.value) loadWorld(parseInt(e.target.value, 10));
    });
    document.getElementById('route-search').addEventListener('input', e => {
        state.routeFilter = e.target.value;
        renderRouteList();
    });
    document.querySelectorAll('#sport-filter .sport-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            state.sportFilter = btn.dataset.sport;
            document.querySelectorAll('#sport-filter .sport-btn').forEach(
                b => b.classList.toggle('active', b === btn));
            renderRouteList();
        });
    });
    document.getElementById('btn-fit').addEventListener('click', () => {
        if (state.route && state.route.bounds) fitToBounds(state.route.bounds, 0.82);
        else if (state.world) fitToBounds(state.world.bounds);
    });
    document.getElementById('toggle-network').addEventListener('change', e => {
        state.showNetwork = e.target.checked;
        renderBase();
    });
    document.getElementById('btn-copy-link').addEventListener('click', copyRouteLink);
    document.getElementById('btn-matching-routes').addEventListener('click', showMatchingRoutes);

    // Pan
    let dragging = false, moved = false, lastX = 0, lastY = 0, startX = 0, startY = 0;
    canvas.addEventListener('pointerdown', e => {
        if (e.button !== 0) return;
        moved = false; startX = e.clientX; startY = e.clientY;
        dragging = true; lastX = e.clientX; lastY = e.clientY;
        canvas.setPointerCapture(e.pointerId);
    });
    window.addEventListener('pointerup', e => {
        if (!dragging) return;
        dragging = false;
        if (!moved) showRoadRoutes(pickRoad(e.clientX, e.clientY));
    });
    window.addEventListener('pointercancel', () => { dragging = false; });
    window.addEventListener('pointermove', e => {
        if (!dragging) return;
        moved = moved || Math.abs(e.clientX - startX) + Math.abs(e.clientY - startY) > 4;
        const dx = (e.clientX - lastX) * state.dpr;
        const dy = (e.clientY - lastY) * state.dpr;
        lastX = e.clientX; lastY = e.clientY;
        state.offsetX += dx; state.offsetY += dy;
        renderBase();
    });

    // Zoom around cursor
    canvas.addEventListener('wheel', e => {
        e.preventDefault();
        if (!state.world) return;
        const rect = canvas.getBoundingClientRect();
        const mx = (e.clientX - rect.left) * state.dpr;
        const my = (e.clientY - rect.top) * state.dpr;
        const world = toWorld(mx, my);
        const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
        state.scale *= factor;
        state.offsetX = mx - world.x * state.scale;
        state.offsetY = my - world.y * state.scale;
        renderBase();
    }, { passive: false });

    let resizeTimer;
    window.addEventListener('resize', () => {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(resizeCanvas, 150);
    });
}

/* ----------------------------------------------------------------- util --- */

function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, c =>
        ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
