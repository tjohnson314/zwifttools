import * as Common from '/pages/src/common.mjs';
import {TelemetryStore, PHYSICS, headingVector, riderName, calculateDraftComparison} from './draft-calculation.mjs';

Common.enableSentry();

const store = new TelemetryStore();
let elements;
let displayed;
let frozen = false;
let selectedKey;
let pending = false;
let inputError = '';
let selfReceivedAt;
let nearbyReceivedAt;
let equipmentRefreshing = false;
let equipmentError = '';
const svgNS = 'http://www.w3.org/2000/svg';

function number(value, decimals = 3) {
    return Number.isFinite(value) ? value.toFixed(decimals) : 'unavailable';
}

function raw(value) {
    if (value === undefined) return 'undefined';
    if (value === null) return 'null';
    return String(value);
}

function percentage(value) {
    return `${number(value * 100, 2)}%`;
}

function node(tag, text, parent, className) {
    const element = document.createElement(tag);
    if (text != null) element.textContent = text;
    if (className) element.className = className;
    if (parent) parent.appendChild(element);
    return element;
}

function svg(tag, attributes, parent) {
    const element = document.createElementNS(svgNS, tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    parent.appendChild(element);
    return element;
}

function rowKey(row, index) {
    return `${row.entry?.athleteId ?? 'missing'}:${row.reason === 'Duplicate athlete ID' ||
        row.entry?.athleteId == null ? index : 'primary'}`;
}

export function main() {
    Common.initInteractionListeners();
    elements = Object.fromEntries(['freeze', 'feed-age', 'counts', 'status', 'calculation',
        'scenarios', 'watts', 'draft-comparison', 'riders', 'details', 'position-map', 'leader-summary']
        .map(name => [name, document.querySelector(`.${name}`)]));
    elements.freeze.addEventListener('click', () => {
        frozen = !frozen;
        if (frozen && displayed) displayed = structuredClone(displayed);
        elements.freeze.textContent = frozen ? 'Resume live' : 'Freeze snapshot';
        elements.freeze.setAttribute('aria-pressed', String(frozen));
        if (frozen) render(displayed || store.snapshot());
        else requestRender();
        renderAge();
    });
    Common.subscribe('athlete/self', entry => {
        if (String(entry?.athleteId) !== String(store.self?.athleteId)) equipmentError = '';
        store.updateSelf(entry);
        selfReceivedAt = performance.now();
        requestRender();
        if (!store.self?.athlete?.equipment?.cycling) refreshEquipment();
    });
    Common.subscribe('nearby', entries => {
        if (!Array.isArray(entries)) {
            inputError = 'Nearby feed unavailable: expected an array. Last valid data is retained.';
        } else {
            inputError = '';
            store.updateNearby(entries);
            nearbyReceivedAt = performance.now();
        }
        requestRender();
    });
    const timer = setInterval(renderAge, 1000);
    const equipmentTimer = setInterval(refreshEquipment, 5000);
    globalThis.addEventListener('pagehide', () => {
        clearInterval(timer);
        clearInterval(equipmentTimer);
    }, {once: true});
    requestRender();
}

async function refreshEquipment() {
    if (equipmentRefreshing || !store.self) return;
    equipmentRefreshing = true;
    const id = store.self.athleteId;
    try {
        const athlete = await Common.rpc.getAthlete('self', {required: ['equipment'], refresh: true});
        if (!athlete?.equipment?.cycling) throw new Error('Rider equipment unavailable');
        if (String(store.self?.athleteId) !== String(id)) return;
        store.updateSelf({...store.self, athlete: {...store.self.athlete, ...athlete}});
        equipmentError = '';
    } catch (error) {
        if (String(store.self?.athleteId) !== String(id)) return;
        equipmentError = `Equipment refresh failed; last available profile retained: ${error.message || error}`;
        console.error('Draft Walkthrough equipment refresh failed:', error);
    } finally {
        equipmentRefreshing = false;
        requestRender();
    }
}

function requestRender() {
    if (frozen || pending) return;
    pending = true;
    requestAnimationFrame(() => {
        pending = false;
        if (!frozen) render(store.snapshot());
    });
}

function renderAge() {
    const now = performance.now();
    const age = value => value == null ? 'waiting' : `${number((now - value) / 1000, 1)} s ago`;
    const stale = [selfReceivedAt, nearbyReceivedAt].some(value => value != null && now - value > 3000);
    elements['feed-age'].textContent = frozen ? 'Frozen snapshot; incoming updates buffered for resume' :
        `${stale ? 'Stale feed (>3 s). ' : ''}Self received ${age(selfReceivedAt)}; nearby ${age(nearbyReceivedAt)}`;
}

function render(snapshot) {
    displayed = snapshot;
    const included = snapshot.normal.terms.length;
    elements.counts.textContent = `${included} contributing / ${snapshot.supplied} supplied rows`;
    const warnings = [];
    if (inputError) warnings.push(inputError);
    if (equipmentError) warnings.push(equipmentError);
    if (!snapshot.subjectReady) warnings.push('Own rider native XYZ/heading/course unavailable or sport is not cycling; no total is asserted.');
    else {
        warnings.push(`${snapshot.partial ? 'Partial' : 'Estimated'} reconstruction for ${riderName(snapshot.subject)}.`);
        if (snapshot.asynchronous) warnings.push('Candidate times differ or are missing; not a synchronized client snapshot.');
        if (!snapshot.mode) warnings.push('Active power-up unavailable: both no-van and van assumptions are shown.');
        if (nearbyReceivedAt == null) warnings.push('Waiting for nearby feed; zero supplied riders is not a measured zero draft.');
    }
    elements.status.textContent = `${frozen ? 'FROZEN. ' : ''}${warnings.join(' ')}`;
    renderLeader(snapshot);
    renderCalculation(snapshot);
    renderComparison(snapshot);
    const rows = snapshot.rows;
    if (!rows.some((row, index) => rowKey(row, index) === selectedKey)) {
        selectedKey = rows.length ? rowKey(rows[0], 0) : null;
    }
    elements.riders.replaceChildren();
    rows.forEach((row, index) => {
        const key = rowKey(row, index);
        const tr = node('tr', null, elements.riders);
        tr.classList.toggle('selected', key === selectedKey);
        const first = node('td', null, tr);
        const isLeader = row.reason !== 'Duplicate athlete ID' && row.entry?.athleteId != null &&
            String(row.entry.athleteId) === String(snapshot.leader.athleteId);
        const button = node('button', `${row.rank ? `#${row.rank} ` : ''}${riderName(row.entry)}` +
            `${isLeader ? ' [leader]' : ''}`, first);
        button.type = 'button';
        button.setAttribute('aria-pressed', String(key === selectedKey));
        button.addEventListener('click', () => select(key));
        for (const value of [
            number(row.geometry?.referenceDistance, 2), number(row.geometry?.distance, 2),
            number(row.geometry?.angleDeg, 2),
            number(row.geometry?.falloff, 4), number(row.geometry?.angular, 4),
            number(row.contribution, 4), number(row.weight, 5), number(row.weighted, 5),
            number(row.skewMs, 0), row.reason,
        ]) node('td', value, tr);
    });
    renderSelection(snapshot);
    renderAge();
}

function select(key) {
    selectedKey = key;
    render(displayed);
}

function renderLeader(snapshot) {
    const leader = snapshot.leader;
    const panel = elements['leader-summary'];
    panel.replaceChildren();
    const state = leader.active === null ? 'unknown' : leader.active ? 'estimated active' : 'estimated inactive';
    node('strong', `Close-draft x1.1: ${state} (default-mode assumption)`, panel);
    node('p', leader.athleteId == null ? 'Tracked leader: unknown; no selectable leader observed yet.' :
        `Tracked leader: ${leader.name} [${leader.athleteId}] - ${leader.selection}. ` +
        `Reference separation ${number(leader.referenceDistance, 2)} m; query distance ${number(leader.queryDistance, 2)} m.`,
    panel);
    const gate = value => value === null ? 'unknown' : value ? 'pass' : 'fail';
    node('p', `Latest draft ${raw(snapshot.subject?.state?.draft)} W >30: ${gate(leader.draftGate)}; ` +
        `leader query distance <=3.3 m: ${gate(leader.proximityGate)}.`, panel);
    node('p', leader.reason, panel);
    node('small', 'Latest received draft is a proxy, not the previous physics tick. Client eligibility, mode bypasses, ' +
        'candidate order/ties, and asynchronous samples can change this estimate.', panel);
}

function renderCalculation(snapshot) {
    elements.calculation.replaceChildren();
    elements.scenarios.replaceChildren();
    if (!snapshot.subjectReady || nearbyReceivedAt == null) {
        node('li', 'Calculation unavailable until your native XYZ/heading/course, cycling sport, and a nearby feed are available.',
            elements.calculation);
        return;
    }
    const result = snapshot.selected;
    const prefix = snapshot.partial ? 'Partial' : 'Estimated';
    const values = snapshot.normal;
    node('li', `Query point: ${PHYSICS.queryOffsetM} m ahead of your reference position; ` +
        'distance and angular geometry both use this point.', elements.calculation);
    node('li', `${values.terms.length} geometry-eligible pair scores ranked strongest first.`, elements.calculation);
    node('li', `Sum = ${values.terms.map(row => `${number(row.contribution, 4)} * ${number(row.weight, 5)}`)
        .join(' + ') || '(no available contributions)'} = ${number(values.sum, 5)}`, elements.calculation);
    node('li', `Default scale: ${number(values.sum, 5)} * 1.3 = ${number(values.scaled, 5)}`, elements.calculation);
    node('li', `Own activePowerUp: ${raw(snapshot.subject?.state?.activePowerUp)}. Other rider multipliers assumed 1.`,
        elements.calculation);
    for (const [key, label] of [['normal', 'No-van'], ['van', 'Active van']]) {
        const scenario = snapshot[key];
        const wrapper = node('div', null, elements.scenarios,
            `scenario${snapshot.mode === key ? ' active' : ''}`);
        node('strong', `${label}${snapshot.mode === key ? ' (reported power-up mode)' : ' (alternative)'}`, wrapper);
        node('p', `${prefix} score = min(${number(scenario.scaled, 5)} * ${scenario.multiplier}, ${scenario.cap})` +
            ` = ${number(scenario.score, 5)}${scenario.uncapped > scenario.cap ? ' [capped]' : ''}`, wrapper);
        node('p', `f = 1 - (1 - 0.12 * score)^3 = ${percentage(scenario.savingFraction)} of client reference aero`, wrapper);
    }
    if (result && snapshot.subjectReady) {
        node('li', `Aero scenarios below use ${prefix.toLowerCase()} score ${number(result.score, 5)};` +
            ' the tracked leader estimates the close-draft branch, not a confirmed client coefficient.', elements.calculation);
        for (const scenario of result.aeroScenarios) {
            const estimate = snapshot.leader.coefficient === scenario.coefficient ?
                ' [matches close-draft estimate; other aero modes unknown]' : '';
            node('p', `Aero x${scenario.coefficient}${estimate}: saved/nominal ${percentage(scenario.savedVsNominal)}; ` +
                `remaining/nominal ${percentage(scenario.remainingVsNominal)}; ` +
                `net saving ${percentage(scenario.netSavingVsNominal)}.`, elements.scenarios);
        }
    } else {
        node('p', 'Aero scenario selection unavailable until own XYZ/heading/course and active power-up mode are known. ' +
            'The alternatives above assume unavailable pairs contribute nothing, not that they truly provide zero draft.',
        elements.scenarios);
    }
}

function renderComparison(snapshot) {
    const panel = elements['draft-comparison'];
    panel.replaceChildren();
    const client = `Raw client state.draft: ${raw(snapshot.subject?.state?.draft)} W.`;
    const comparison = calculateDraftComparison(snapshot);
    if (nearbyReceivedAt == null || comparison.error) {
        elements.watts.textContent = `Final calculated draft unavailable. ${client}`;
        node('p', nearbyReceivedAt == null ? 'Waiting for nearby feed.' : comparison.error, panel);
        return;
    }
    const prefix = snapshot.partial ? 'Partial estimate' : 'Estimate';
    const selected = comparison.scenarios.find(value => value.coefficient === snapshot.leader.coefficient);
    const difference = value => value == null ? 'unavailable' : `${value >= 0 ? '+' : ''}${number(value, 1)} W`;
    elements.watts.textContent = selected ?
        `Final calculated draft: ${number(selected.predictedDraft, 1)} W (${prefix.toLowerCase()}, aero x${selected.coefficient}). ` +
        `${client} Difference (calculated - client): ${difference(selected.difference)}.` :
        `Final calculated draft: aero coefficient unknown; both estimates shown below. ${client}`;
    node('p', `Final score ${number(snapshot.selected.score, 5)}; draft saving ` +
        `${percentage(snapshot.selected.savingFraction)} of client-reference aero.`, panel);
    for (const scenario of comparison.scenarios) {
        node('p', `Aero x${scenario.coefficient}: ${prefix.toLowerCase()} ${number(scenario.predictedDraft, 1)} W` +
            `${scenario === selected ? ' [matches close-draft estimate]' : ''}; ` +
            `calculated - client = ${difference(scenario.difference)}.`, panel);
    }
    node('p', `Independent solo aero: ${number(comparison.soloAero, 1)} W = 0.5 * ` +
        `${number(comparison.density, 3)} kg/m^3 * CdA ${number(comparison.cda, 5)} m^2 * ` +
        `(${number(comparison.speed, 2)} / 3.6)^3. Calculated draft = solo aero * coefficient * saving fraction.`,
    panel);
    node('p', `Power Breakdown equipment/rider model: ${comparison.label}. ` +
        `Rider ${number(comparison.weight, 1)} kg${comparison.weightFallback ? ' [fallback]' : ' [profile]'}, ` +
        `${number(comparison.height, 1)} cm${comparison.heightFallback ? ' [fallback]' : ' [profile]'}. ` +
        'Raw game speed; no smoothing. Upgrade level 5 is assumed, not read from Power Breakdown settings.',
    panel);
    node('small', 'Client draft is reported aero saving, not net saving versus nominal aero. ' +
        'Client watts are not used to fit the aero baseline. Hidden aero/power-up/event modifiers, ' +
        'eligibility and timing can cause differences; this is not a prediction of effective draft after braking.',
    panel);
}

function renderSelection(snapshot) {
    const row = snapshot.rows.find((row, index) => rowKey(row, index) === selectedKey);
    if (!row) {
        elements.details.textContent = 'Select a rider to inspect raw data.';
        drawMap(snapshot, null);
        return;
    }
    const state = row.entry?.state;
    const self = snapshot.subject?.state;
    const geometry = row.geometry;
    elements.details.textContent = [
        `${riderName(row.entry)} | athleteId=${raw(row.entry?.athleteId)} | ${row.status}: ${row.reason}`,
        `YOUR raw XYZ (cm): ${raw(self?.x)}, ${raw(self?.y)}, ${raw(self?.z)}; heading=${raw(self?.heading)} deg`,
        `THEIR raw XYZ (cm): ${raw(state?.x)}, ${raw(state?.y)}, ${raw(state?.z)}; heading=${raw(state?.heading)} deg`,
        `worldTime: yours=${raw(self?.worldTime)}; theirs=${raw(state?.worldTime)}; skew=${raw(row.skewMs)} ms`,
        `course: yours=${raw(self?.courseId)}; theirs=${raw(state?.courseId)}; sport=${raw(state?.sport)}`,
        `speed=${raw(state?.speed)} km/h; activePowerUp=${raw(state?.activePowerUp)}; draft=${raw(state?.draft)} W`,
        `reference delta XYZ (m) = ${number(geometry?.dx)}, ${number(geometry?.dy)}, ${number(geometry?.dz)}`,
        `reference separation = ${number(geometry?.referenceDistance, 6)} m (new leader selection requires >1.65 m)`,
        `your query offset XYZ (m) = ${number(snapshot.queryOffset?.x)}, ${number(snapshot.queryOffset?.y)}, ${number(snapshot.queryOffset?.z)}`,
        `candidate minus query XYZ (m) = ${number(geometry?.queryDx)}, ${number(geometry?.queryDy)}, ${number(geometry?.dz)}`,
        `d = hypot(candidate minus query) = ${number(geometry?.distance, 6)} m; t = 1 - d/14.85 = ${number(geometry?.t, 6)}`,
        `distance factor = 0.85t + 0.15t^2 = ${number(geometry?.falloff, 6)}`,
        `q = dot(forward, normalized vector toward shifted apex) = ${number(geometry?.q, 9)}`,
        `angle = ${number(geometry?.angleDeg, 6)} deg; angular factor = (q - 0.96)/0.04 = ${number(geometry?.angular, 6)}`,
        `pair = distance factor * angular factor = ${number(row.contribution, 8)}`,
        `rank=${raw(row.rank)}; weight=${raw(row.weight)}; weighted contribution=${number(row.weighted, 8)}`,
        `selectable as a new estimated leader: ${row.status === 'included' && row.contribution > 0 &&
            geometry.referenceDistance > PHYSICS.leaderSelectionMinM ? 'yes' : 'no'}; retained identity is tracked separately`,
        'Raw values are not clipped. Excluded/undefined pairs are not summed; missing pairs leave a partial reconstruction.',
    ].join('\n');
    drawMap(snapshot, row);
}

function drawMap(snapshot, selected) {
    const plot = elements['position-map'];
    plot.replaceChildren();
    const origin = snapshot.subject?.state;
    if (![origin?.x, origin?.y].every(Number.isFinite)) {
        svg('text', {x: 0, y: 0, 'font-size': 1.5}, plot).textContent = 'Native XY unavailable';
        return;
    }
    const points = snapshot.rows.flatMap((row, index) => {
        const state = row.entry?.state;
        if (row.reason === 'Self' || row.reason === 'Duplicate athlete ID' ||
            state?.courseId !== origin.courseId || ![state?.x, state?.y].every(Number.isFinite)) return [];
        return [{row, key: rowKey(row, index), x: (state.x - origin.x) / 100,
            y: (state.y - origin.y) / 100}];
    });
    const selectedPoint = points.find(point => point.row === selected);
    const query = snapshot.queryOffset;
    const cone = [];
    if (selectedPoint) {
        const forward = headingVector(selectedPoint.row.entry.state.heading);
        if (forward) {
            const apex = {x: selectedPoint.x + PHYSICS.apexOffsetM * forward.x,
                y: selectedPoint.y + PHYSICS.apexOffsetM * forward.y};
            const halfWidth = PHYSICS.lengthM * Math.tan(Math.acos(PHYSICS.cosineThreshold));
            const back = {x: apex.x - PHYSICS.lengthM * forward.x,
                y: apex.y - PHYSICS.lengthM * forward.y};
            cone.push(apex, {x: back.x - forward.y * halfWidth, y: back.y + forward.x * halfWidth},
                {x: back.x + forward.y * halfWidth, y: back.y - forward.x * halfWidth});
        }
    }
    let extent = 17;
    for (const point of [...points, ...cone, ...(query ? [query] : [])]) {
        extent = Math.max(extent, Math.abs(point.x) + 2, Math.abs(point.y) + 2);
    }
    plot.setAttribute('viewBox', `${-extent} ${-extent} ${extent * 2} ${extent * 2}`);
    const unit = extent / 20;
    svg('path', {d: `M ${-extent} 0 H ${extent} M 0 ${-extent} V ${extent}`,
        class: 'grid', 'stroke-width': unit * 0.05}, plot);
    if (query) {
        svg('circle', {cx: query.x, cy: query.y, r: PHYSICS.lengthM, class: 'grid query-range',
            'stroke-width': unit * 0.08}, plot);
        svg('circle', {cx: query.x, cy: query.y, r: PHYSICS.closeLeaderRangeM, class: 'close-range',
            'stroke-width': unit * 0.08}, plot);
        svg('path', {d: `M 0 0 L ${query.x} ${query.y}`, class: 'grid',
            'stroke-width': unit * 0.08}, plot);
        const r = unit * 0.3;
        svg('polygon', {points: `${query.x},${query.y - r} ${query.x + r},${query.y} ` +
            `${query.x},${query.y + r} ${query.x - r},${query.y}`, class: 'query-point'}, plot);
        svg('text', {x: query.x, y: query.y + unit * 1.6, 'font-size': unit * 0.8}, plot).textContent = 'Query';
    }
    if (cone.length) svg('polygon', {points: cone.map(p => `${p.x},${p.y}`).join(' '),
        class: 'cone', 'stroke-width': unit * 0.06}, plot);
    const markers = [...points, {row: {entry: snapshot.subject, status: 'self'}, key: null, x: 0, y: 0}];
    for (const point of markers) {
        const isSelf = point.row.status === 'self';
        const isLeader = !isSelf && String(point.row.entry?.athleteId) === String(snapshot.leader.athleteId);
        const name = isSelf ? 'You' : riderName(point.row.entry);
        const group = svg('g', {class: `marker ${point.row.status}${point.row === selected ? ' selected' : ''}` +
            `${isLeader ? ' leader' : ''}`,
            ...(isSelf ? {} : {tabindex: 0, role: 'button', 'aria-label': `Inspect ${name}`})}, plot);
        if (!isSelf) {
            group.addEventListener('click', () => select(point.key));
            group.addEventListener('keydown', event => {
                if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    select(point.key);
                }
            });
        }
        svg('title', {}, group).textContent = `${name}${isLeader ? ' [estimated leader]' : ''}: ` +
            `(${number(point.x, 2)}, ${number(point.y, 2)}) m`;
        svg('circle', {cx: point.x, cy: point.y, r: unit * 0.65, 'stroke-width': unit * 0.14}, group);
        const forward = headingVector(point.row.entry?.state?.heading);
        if (forward) svg('line', {x1: point.x, y1: point.y,
            x2: point.x + forward.x * unit * 1.5, y2: point.y + forward.y * unit * 1.5,
            class: 'heading', 'stroke-width': unit * 0.12}, group);
        svg('text', {x: point.x, y: point.y - unit, 'font-size': unit * 0.85}, group)
            .textContent = isSelf ? 'You' : `${point.row.rank ? `#${point.row.rank}` :
                String(point.row.entry?.athleteId ?? '?')}${isLeader ? ' L' : ''}`;
    }
    svg('text', {x: 0, y: extent - unit, 'font-size': unit * 0.9}, plot)
        .textContent = `Query circles: 14.85 / 3.3 m; plot: ${number(extent * 2, 1)} m wide`;
}
