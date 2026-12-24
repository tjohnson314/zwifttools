import * as Common from '/pages/src/common.mjs';
import {MODEL} from './bike-model.mjs';
import {createBikeResolver} from './bike-setup.mjs';
import {EVENT_EQUIPMENT} from './event-equipment.mjs';
import * as Surface from './surface.mjs';

Common.enableSentry();

const {AREA_COEFFICIENT, HEIGHT_EXPONENT, WEIGHT_EXPONENT, AREA_OFFSET,
    AIR_DENSITY, GRAVITY} = MODEL.constants;
const DRIVETRAIN_LOSS = MODEL.constants.DRIVETRAIN_LOSS ?? 0;

// Zwift's draft benefit saturates near half of the solo aero cost.
const MAX_DRAFT_FRACTION = 0.5;
const EARTH_RADIUS_M = 6371000;
const POWERUP_TYPES = ['LIGHTNESS', 'DRAFTBOOST', 'BONUS_XP_LIGHT', 'BONUS_XP',
    'UNDRAFTABLE', 'AERO', 'NINJA', 'STEAMROLLER', 'ANVIL', 'COFFEE_STOP', 'BOOST'];

// Category definitions (order = display order); `cls` selects the bar colour.
const CATEGORIES = [
    {key: 'rider',    label: 'Rider power',      cls: 'in'},
    {key: 'draft',    label: 'Draft',            cls: 'in'},
    {key: 'aero',     label: 'Aero drag',        cls: 'out'},
    {key: 'rolling',  label: 'Rolling resist.',  cls: 'out'},
    {key: 'pe',       label: 'Δ Potential (climb)', cls: 'pe'},
    {key: 'ke',       label: 'Δ Kinetic (accel)',  cls: 'ke'},
    {key: 'residual', label: 'Residual',         cls: 'res'},
];

const DEFAULTS = {
    upgradeLevel: 5,
    useZwiftWeight: true,
    weightKg: 75,
    heightCm: 183,
    autoSurface: true,
    manualSurface: 'Tarmac',
    smoothSec: 3,
    draftIsWatts: true,      // Sauce state.draft interpreted as watts
    physicalSpeed: true,     // measure speed from world position, not route distance
};

let settings;
let els = {};
let rowEls = {};            // key -> {value, barPos, barNeg}

// Smoothed running state.
let prev = null;            // {worldTime, altitude, latlng, speedMps}
let sm = {dAltDt: 0, dvDt: 0, speed: 0};   // smoothed derivatives + speed
let smVals = null;          // smoothed category watts
let smBaselineDemand = null;
let lastAthlete = {weightKg: null, heightCm: null};
let equipment;
let setupKey;
let lastSupertuck = false;
let lastPowerup = null;
let selfData;
let eventContext;
let contextRefreshing = false;
let contextError;
let equipmentRefreshing = false;
let equipmentError;
const resolveBike = createBikeResolver(MODEL);


// Horizontal ground distance (m) between two [lat, lng] pairs. Equirectangular
// is exact enough over the few metres covered between samples.
function groundDistance(a, b) {
    const rad = Math.PI / 180;
    const dLat = (b[0] - a[0]) * rad;
    const dLng = (b[1] - a[1]) * rad * Math.cos((a[0] + b[0]) * 0.5 * rad);
    return EARTH_RADIUS_M * Math.hypot(dLat, dLng);
}


function loadSettings() {
    settings = {...DEFAULTS};
    for (const k of Object.keys(DEFAULTS)) {
        const v = Common.settingsStore.get(k);
        if (v !== undefined) settings[k] = v;
    }
}


export function main() {
    Common.initInteractionListeners();
    Common.settingsStore.setDefault({...DEFAULTS});
    loadSettings();

    cacheEls();
    buildRows();
    updateConfigSummary();

    // Settings live in a separate child window; pick up changes as they happen.
    Common.settingsStore.addEventListener('changed', () => {
        loadSettings();
        updateConfigSummary();
    });
    Common.subscribe('athlete/self', onSelfUpdate);
    refreshEquipment();
    refreshEventContext();
    const equipmentTimer = setInterval(refreshEquipment, 5000);
    const contextTimer = setInterval(refreshEventContext, 1000);
    globalThis.addEventListener('pagehide', () => {
        clearInterval(equipmentTimer);
        clearInterval(contextTimer);
    }, {once: true});
}

async function refreshEquipment() {
    if (equipmentRefreshing) return;
    equipmentRefreshing = true;
    try {
        const athlete = await Common.rpc.getAthlete('self', {
            required: ['equipment'],
            refresh: true,
        });
        if (!athlete?.equipment?.cycling) throw new Error('Rider equipment unavailable');
        equipmentError = null;
        els.equipmentStatus.textContent = '';
    } catch (error) {
        const message = String(error.message || error);
        els.equipmentStatus.textContent = `Equipment refresh failed; showing last available profile: ${message}`;
        if (equipmentError !== message) console.error('Equipment refresh failed:', error);
        equipmentError = message;
    } finally {
        equipmentRefreshing = false;
    }
}

function currentSubgroupId(data) {
    return (data?.eventSubgroupId ?? data?.state?.eventSubgroupId) || null;
}

function eventFrameHash(value) {
    return value == null || value === '' || value === 0 || value === '0' ? undefined : value;
}

async function refreshEventContext() {
    const eventId = currentSubgroupId(selfData);
    if (contextRefreshing || (eventContext && eventContext.eventId === eventId)) return;
    contextRefreshing = true;
    try {
        let context = {eventId};
        if (eventId != null) {
            const subgroup = await Common.rpc.getEventSubgroup(eventId);
            if (subgroup?.eventId == null) throw new Error('Event rules unavailable');
            const event = await Common.rpc.getEvent(subgroup.eventId);
            if (!event?.eventType) throw new Error('Event type unavailable');
            // Sauce's subgroup allTagsObject already merges event tags with pen overrides.
            const tags = subgroup.allTagsObject ?? event.allTagsObject;
            context = {
                eventId,
                groupWorkout: event.eventType === 'GROUP_WORKOUT',
                frameHash: eventFrameHash(subgroup.bikeHash) ?? eventFrameHash(event.bikeHash),
                frontHash: tags?.fwheel_override,
                rearHash: tags?.rwheel_override,
                upgradesDisabled: tags?.disable_bike_upgrade_physics === true,
            };
        }
        if (eventId !== currentSubgroupId(selfData)) return;
        eventContext = context;
        contextError = null;
        els.supertuckStatus.textContent = '';
    } catch (error) {
        if (eventId !== currentSubgroupId(selfData)) return;
        eventContext = null;
        const message = String(error.message || error);
        els.supertuckStatus.textContent = `Event equipment and supertuck rules unavailable: ${message}`;
        if (contextError !== message) console.error('Event context lookup failed:', error);
        contextError = message;
    } finally {
        contextRefreshing = false;
    }
}

function isSupertucking(data, setup, context) {
    const state = data.state;
    if (!state || !context || context.eventId == null || context.groupWorkout ||
        context.eventId !== currentSubgroupId(data)) return false;
    if (!Number.isFinite(state.speed) || state.speed < 58 ||
        !Number.isFinite(state.grade) || state.grade > -0.03 ||
        !Number.isFinite(state.power) || state.power >= 11 || state.draft !== 0) return false;
    const frameType = (setup.frame.type || '').toUpperCase();
    if (frameType === 'TT' || frameType === 'MTB') return false;
    if (state.workoutZone) return false;
    return true;
}

function getPowerup(state) {
    const value = state.activePowerUp;
    const type = value === null || value === 15 ? 'POWERUP_NONE' :
        typeof value === 'number' ? POWERUP_TYPES[value] : value;
    let categories = [];
    let status = '';
    switch (type) {
        case 'LIGHTNESS':
            categories = ['aero', 'rolling', 'pe', 'ke'];
            status = 'Feather: rider weight -10% (bike unchanged).';
            break;
        case 'AERO':
            categories = ['aero'];
            status = 'Aero: CdA -25%.';
            break;
        case 'STEAMROLLER':
            categories = ['rolling'];
            status = 'Steamroller: road-tire tarmac Crr.';
            break;
        case 'DRAFTBOOST':
            categories = ['draft'];
            status = 'Draft van: already included in Sauce draft watts.';
            break;
        case 'ANVIL':
            if (Number.isFinite(state.grade) && state.grade <= -0.015) {
                categories = ['rolling', 'pe', 'ke'];
                status = 'Anvil: added weight unknown; mass effects are not modeled.';
            } else if (Number.isFinite(state.grade)) {
                status = 'Anvil: no added weight above -1.5% grade.';
            } else {
                status = 'Anvil: grade and added weight unknown; mass effects are not modeled.';
            }
            break;
        case 'BOOST':
        case 'COFFEE_STOP':
            status = `${type === 'BOOST' ? 'Speed Boost' : 'Coffee Stop'}: effect size unknown; not modeled.`;
            break;
        case 'UNDRAFTABLE':
            status = 'Burrito: blocks draft for riders behind you; no own-rider adjustment.';
            break;
        case 'NINJA':
            status = 'Ghost: no physics adjustment.';
            break;
        case 'BONUS_XP_LIGHT':
        case 'BONUS_XP':
        case 'POWERUP_NONE':
            break;
        default:
            status = value == null ? 'Powerup data unavailable; powerup effects are not modeled.' :
                `Unknown powerup (${value}); effects are not modeled.`;
    }
    return {type, categories, status};
}


// Entry point for the settings child window (shares the settings key).
export function settingsMain() {
    Common.initInteractionListeners();
    Common.settingsStore.setDefault({...DEFAULTS});
    loadSettings();

    cacheEls();
    populatePickers();
    bindSettings();
}


function cacheEls() {
    els.rows = document.querySelector('.breakdown-rows');
    els.bikeSummary = document.querySelector('.bike-summary');
    els.cdaSummary = document.querySelector('.cda-summary');
    els.massSummary = document.querySelector('.mass-summary');
    els.equipmentStatus = document.querySelector('.equipment-status');
    els.supertuckStatus = document.querySelector('.supertuck-status');
    els.powerupStatus = document.querySelector('.powerup-status');
    els.powerupBenefit = document.querySelector('.powerup-benefit');
    els.surfaceStyle = document.querySelector('.surface-style');
    els.surfaceType = document.querySelector('.surface-type');
    els.surfaceCrr = document.querySelector('.surface-crr');
    els.draftValue = document.querySelector('.draft-value');
    els.draftEff = document.querySelector('.draft-eff');
    els.draftRes = document.querySelector('.draft-res');
    els.draftMax = document.querySelector('.draft-max');
    els.checkSum = document.querySelector('.check-sum');
    els.upgradeSel = document.querySelector('[data-set="upgradeLevel"]');
    els.useZwiftWeight = document.querySelector('[data-set="useZwiftWeight"]');
    els.weightKg = document.querySelector('[data-set="weightKg"]');
    els.heightCm = document.querySelector('[data-set="heightCm"]');
    els.smoothSec = document.querySelector('[data-set="smoothSec"]');
    els.physicalSpeed = document.querySelector('[data-set="physicalSpeed"]');
    els.autoSurface = document.querySelector('[data-set="autoSurface"]');
    els.manualSurface = document.querySelector('[data-set="manualSurface"]');
}


function buildRows() {
    els.rows.innerHTML = '';
    for (const cat of CATEGORIES) {
        const row = document.createElement('div');
        row.className = `brk-row ${cat.cls}`;
        row.innerHTML = `
            <div class="brk-label">${cat.label}</div>
            <div class="brk-bar"><div class="brk-neg"></div><div class="brk-pos"></div></div>
            <div class="brk-value">—</div>`;
        els.rows.appendChild(row);
        rowEls[cat.key] = {
            row,
            label: row.querySelector('.brk-label'),
            value: row.querySelector('.brk-value'),
            barPos: row.querySelector('.brk-pos'),
            barNeg: row.querySelector('.brk-neg'),
        };
    }
}


function populatePickers() {
    els.upgradeSel.value = String(settings.upgradeLevel);

    els.manualSurface.innerHTML = '';
    for (const type of ['Tarmac', 'Brick', 'Cobbles', 'Wood', 'Dirt', 'Gravel', 'Sand', 'Snow', 'Grass']) {
        const o = document.createElement('option');
        o.value = type; o.textContent = type;
        els.manualSurface.appendChild(o);
    }
    els.manualSurface.value = settings.manualSurface;

    // Reflect current settings into the other controls.
    els.useZwiftWeight.checked = settings.useZwiftWeight;
    els.weightKg.value = settings.weightKg;
    els.heightCm.value = settings.heightCm;
    els.smoothSec.value = settings.smoothSec;
    els.physicalSpeed.checked = settings.physicalSpeed;
    els.autoSurface.checked = settings.autoSurface;
    applyWeightEnable();
    applySurfaceEnable();
}


function bindSettings() {
    for (const el of document.querySelectorAll('[data-set]')) {
        const key = el.dataset.set;
        el.addEventListener('change', () => {
            let v;
            if (el.type === 'checkbox') v = el.checked;
            else if (el.type === 'number') v = parseFloat(el.value);
            else if (key === 'upgradeLevel') v = parseInt(el.value, 10);
            else v = el.value;
            settings[key] = v;
            Common.settingsStore.set(key, v);
            applyWeightEnable();
            applySurfaceEnable();
            updateConfigSummary();
        });
    }
}


function applyWeightEnable() {
    const manual = !els.useZwiftWeight.checked;
    els.weightKg.disabled = !manual;
    els.heightCm.disabled = !manual;
}

function applySurfaceEnable() {
    els.manualSurface.disabled = els.autoSurface.checked;
}


function getBikeSetup() {
    const eventId = currentSubgroupId(selfData);
    if (eventId == null || eventId !== eventContext?.eventId) {
        const setup = resolveBike(equipment, settings.upgradeLevel);
        if (eventId != null) setup.label += '; event equipment unverified';
        return setup;
    }
    const {frameHash, frontHash, rearHash, upgradesDisabled} = eventContext;
    if (frameHash === undefined && frontHash === undefined && rearHash === undefined && !upgradesDisabled) {
        return resolveBike(equipment, settings.upgradeLevel);
    }
    const effective = {...equipment};
    for (const [part, kind, hash] of [
        ['frame', 'bike', frameHash],
        ['wheelFront', 'front wheel', frontHash],
        ['wheelRear', 'rear wheel', rearHash],
    ]) {
        if (hash === undefined) continue;
        const signature = String(hash);
        const entry = Object.hasOwn(EVENT_EQUIPMENT[kind], signature) && EVENT_EQUIPMENT[kind][signature];
        if (!entry) return {error: `Unknown event-assigned ${kind} (hash ${signature || '(empty)'})`};
        const [name, imageName] = entry;
        effective[part] = {name, imageName, signature};
    }
    const setup = resolveBike(effective, upgradesDisabled ? 0 : settings.upgradeLevel);
    if (setup.error) return {...setup, error: `Event equipment: ${setup.error}`};
    if (upgradesDisabled) setup.label = setup.label.replace('assumed L0', 'event disables upgrades (L0)');
    if (frameHash !== undefined || frontHash !== undefined || rearHash !== undefined) {
        setup.label += '; event-assigned equipment';
    }
    return setup;
}


function computeCdA(setup, heightM, riderWeightKg) {
    const riderArea = AREA_COEFFICIENT * Math.pow(heightM * 100, HEIGHT_EXPONENT) *
                      Math.pow(riderWeightKg, WEIGHT_EXPONENT) - AREA_OFFSET;
    return 0.5 * AIR_DENSITY * riderArea + setup.frameBias + setup.wheelBias;
}

function computePowerFlow({cda, mass, crr}, {v, cosT, dAltDt, dvDt, draftRaw, supertuck}) {
    const aero = -(0.5 * AIR_DENSITY * cda * v * v * v);
    const draft = supertuck ? -aero / 3 :
        settings.draftIsWatts ? draftRaw : draftRaw * -aero / 100;
    return {
        aero, draft,
        rolling: -(crr * mass * GRAVITY * cosT * v),
        pe: -(mass * GRAVITY * dAltDt),
        ke: -(mass * v * dvDt),
    };
}

function modeledDemand(vals) {
    return -(vals.draft + vals.aero + vals.rolling + vals.pe + vals.ke);
}


function updateConfigSummary() {
    if (!els.bikeSummary) return;
    const setup = getBikeSetup();
    if (setup.error) {
        renderUnavailable(setup.error);
        return;
    }
    const {riderWeightKg, heightM} = getRider();
    const cda = computeCdA(setup, heightM, riderWeightKg);
    const mass = riderWeightKg + setup.bikeWeightKg;
    els.bikeSummary.textContent = setup.label;
    els.cdaSummary.textContent = `CdA ${cda.toFixed(4)} m²`;
    els.massSummary.textContent = `${mass.toFixed(1)} kg`;
}

function renderUnavailable(message) {
    lastSupertuck = false;
    lastPowerup = null;
    els.powerupStatus.textContent = '';
    els.powerupBenefit.textContent = '';
    rowEls.draft.label.textContent = 'Draft';
    els.bikeSummary.textContent = message;
    els.cdaSummary.textContent = 'CdA unavailable';
    els.massSummary.textContent = 'Mass unavailable';
    els.surfaceStyle.textContent = '—';
    els.surfaceType.textContent = '';
    els.surfaceCrr.textContent = '';
    els.draftValue.textContent = 'Unavailable';
    els.draftMax.textContent = 'max —';
    els.draftEff.style.width = els.draftRes.style.width = '0%';
    for (const row of Object.values(rowEls)) {
        row.row.classList.remove('powerup-active');
        row.value.textContent = '—';
        row.barPos.style.width = row.barNeg.style.width = '0%';
    }
}


function getRider() {
    let riderWeightKg, heightM;
    if (settings.useZwiftWeight && lastAthlete.weightKg) {
        riderWeightKg = lastAthlete.weightKg;
        heightM = lastAthlete.heightCm ? lastAthlete.heightCm / 100 : settings.heightCm / 100;
    } else {
        riderWeightKg = settings.weightKg;
        heightM = settings.heightCm / 100;
    }
    return {riderWeightKg, heightM};
}


function onSelfUpdate(data) {
    if (!data) return;
    selfData = data;
    const state = data.state;
    if (data.athlete) {
        if (data.athlete.weight) lastAthlete.weightKg = data.athlete.weight;
        if (data.athlete.height) lastAthlete.heightCm = data.athlete.height;
    }
    equipment = data.athlete?.equipment?.cycling;
    const setup = getBikeSetup();
    if (setup.error || setup.key !== setupKey) {
        prev = null;
        sm = {dAltDt: 0, dvDt: 0, speed: 0};
        smVals = null;
        setupKey = setup.key;
    }
    if (setup.error) {
        renderUnavailable(setup.error);
        return;
    }
    if (!state) return;

    if (state.courseId != null) Surface.preload(state.courseId);
    const {riderWeightKg, heightM} = getRider();
    const powerup = getPowerup(state);
    const baselineCda = computeCdA(setup, heightM, riderWeightKg);
    const baselineMass = riderWeightKg + setup.bikeWeightKg;
    const effectiveRiderWeightKg = riderWeightKg * (powerup.type === 'LIGHTNESS' ? 0.9 : 1);
    const cda = computeCdA(setup, heightM, effectiveRiderWeightKg) *
        (powerup.type === 'AERO' ? 0.75 : 1);
    const mass = effectiveRiderWeightKg + setup.bikeWeightKg;

    const power = Number.isFinite(state.power) ? state.power : 0;
    const vGame = (Number.isFinite(state.speed) ? state.speed : 0) / 3.6;   // km/h -> m/s
    const alt = Number.isFinite(state.altitude) ? state.altitude : (prev ? prev.altitude : 0);
    const wt = Number.isFinite(state.worldTime) ? state.worldTime : null;
    const draftRaw = Number.isFinite(state.draft) ? state.draft : 0;
    const latlng = Array.isArray(state.latlng) && Number.isFinite(state.latlng[0]) ?
        state.latlng : null;

    // --- Surface ---------------------------------------------------------
    let style = 'NORMAL';
    let surfaceType;
    if (settings.autoSurface && state.roadId != null) {
        const res = Surface.lookupStyle(state.courseId, state.roadId, state.roadTime);
        style = res.style;
        surfaceType = MODEL.styleMap[style] || 'Tarmac';
    } else {
        surfaceType = settings.manualSurface;
        style = `(manual) ${surfaceType}`;
    }
    const crrTable = MODEL.crr[setup.bikeType] || MODEL.crr.road_bike;
    const baselineCrr = (crrTable[surfaceType] ?? crrTable.Tarmac) - setup.crrReduction;
    const baseCrr = powerup.type === 'STEAMROLLER' ? MODEL.crr.road_bike.Tarmac :
        (crrTable[surfaceType] ?? crrTable.Tarmac);
    const crr = baseCrr - setup.crrReduction;

    // --- Time derivatives (smoothed) ------------------------------------
    let dt = 0;
    if (prev && wt != null && prev.worldTime != null) dt = (wt - prev.worldTime) / 1000;
    if (dt < 0 || dt > 30) dt = 0;      // session restart / world change
    const stepOk = dt > 0.05 && dt < 3;

    // Physical speed from the world position. Zwift's own `speed`/`distance`
    // track progress ALONG THE ROUTE, which under-reads whenever steering takes
    // a wider (or narrower) line than the road centreline.
    let vPhys = null;
    if (stepOk && latlng && prev.latlng) {
        const dGround = groundDistance(prev.latlng, latlng);
        const d3 = Math.hypot(dGround, alt - prev.altitude);
        if (d3 / dt < 40) vPhys = d3 / dt;      // ignore teleports / world changes
    }

    const usePhys = settings.physicalSpeed && vPhys != null;
    const vRaw = usePhys ? vPhys : vGame;

    if (stepOk) {
        const alpha = 1 - Math.exp(-dt / Math.max(0.5, settings.smoothSec));
        sm.dAltDt += ((alt - prev.altitude) / dt - sm.dAltDt) * alpha;
        // Position-derived speed is quantised, so smooth it before use; the game
        // speed is already clean and is taken as-is.
        if (usePhys && sm.speed === 0) sm.speed = vGame;
        sm.speed = usePhys ? sm.speed + (vRaw - sm.speed) * alpha : vRaw;
        sm.dvDt += ((sm.speed - prev.speedMps) / dt - sm.dvDt) * alpha;
    } else if (!usePhys) {
        sm.speed = vRaw;
    }
    const v = sm.speed;
    prev = {worldTime: wt, altitude: alt, speedMps: v, latlng};

    const grad = v > 0.5 ? Math.max(-0.5, Math.min(0.5, sm.dAltDt / v)) : 0;
    const cosT = Math.cos(Math.atan(grad));

    // --- Power categories (W), signed so they sum to zero ---------------
    const riderToWheel = power * (1 - DRIVETRAIN_LOSS);
    const supertuck = isSupertucking(data, setup, eventContext);
    const motion = {v, cosT, dAltDt: sm.dAltDt, dvDt: sm.dvDt, draftRaw, supertuck};
    const flow = computePowerFlow({cda, mass, crr}, motion);
    const baseline = computePowerFlow(
        {cda: baselineCda, mass: baselineMass, crr: baselineCrr}, motion);
    const baselineDemand = modeledDemand(baseline);
    const raw = {rider: riderToWheel, ...flow, residual: modeledDemand(flow) - riderToWheel};

    // EMA display smoothing (linear -> preserves zero sum).
    if (supertuck !== lastSupertuck || powerup.type !== lastPowerup) smVals = null;
    lastSupertuck = supertuck;
    lastPowerup = powerup.type;
    if (!smVals) {
        smVals = {...raw};
        smBaselineDemand = baselineDemand;
    }
    const aDisp = dt > 0 ? 1 - Math.exp(-dt / Math.max(0.5, settings.smoothSec)) : 0.3;
    for (const k of Object.keys(raw)) smVals[k] += (raw[k] - smVals[k]) * aDisp;
    smBaselineDemand += (baselineDemand - smBaselineDemand) * aDisp;

    render(smVals, {style, surfaceType, crr, cda, mass, setup, supertuck, powerup});
}


function render(vals, ctx) {
    rowEls.draft.label.textContent = ctx.supertuck ? 'Draft (supertuck)' : 'Draft';
    els.powerupStatus.textContent = ctx.powerup.status;
    renderPowerupBenefit(ctx.powerup, smBaselineDemand, modeledDemand(vals));
    let maxAbs = 1;
    for (const k of Object.keys(vals)) maxAbs = Math.max(maxAbs, Math.abs(vals[k]));

    for (const cat of CATEGORIES) {
        const w = vals[cat.key];
        const r = rowEls[cat.key];
        r.row.classList.toggle('powerup-active', ctx.powerup.categories.includes(cat.key));
        r.value.textContent = `${w >= 0 ? '+' : ''}${w.toFixed(0)} W`;
        const pct = Math.min(100, Math.abs(w) / maxAbs * 100);
        if (w >= 0) {
            r.barPos.style.width = `${pct}%`;
            r.barNeg.style.width = '0%';
        } else {
            r.barNeg.style.width = `${pct}%`;
            r.barPos.style.width = '0%';
        }
    }

    renderDraft(vals);

    els.surfaceStyle.textContent = ctx.style;
    els.surfaceType.textContent = `→ ${ctx.surfaceType}`;
    els.surfaceCrr.textContent = `Crr ${ctx.crr.toFixed(4)}`;
    els.cdaSummary.textContent = `CdA ${ctx.cda.toFixed(4)} m²`;
    els.massSummary.textContent = `${ctx.mass.toFixed(1)} kg`;
    els.bikeSummary.textContent = ctx.setup.label;
}

function renderPowerupBenefit(powerup, baseline, active) {
    switch (powerup.type) {
        case 'POWERUP_NONE':
        case 'BONUS_XP_LIGHT':
        case 'BONUS_XP':
            els.powerupBenefit.textContent = '';
            break;
        case 'LIGHTNESS':
        case 'AERO':
        case 'STEAMROLLER':
        case 'NINJA':
        case 'UNDRAFTABLE': {
            const saving = baseline - active;
            els.powerupBenefit.textContent =
                `Powerup saving: ${saving >= 0 ? '+' : ''}${saving.toFixed(1)} W ` +
                `(${baseline.toFixed(1)} \u2192 ${active.toFixed(1)} W)`;
            break;
        }
        case 'DRAFTBOOST':
            els.powerupBenefit.textContent = 'Powerup saving: unknown (unboosted draft unavailable).';
            break;
        case 'ANVIL':
            els.powerupBenefit.textContent = 'Powerup saving: unknown (added weight unknown).';
            break;
        default:
            els.powerupBenefit.textContent = 'Powerup saving: unknown (effect size unavailable).';
    }
}


// Draft bar: full scale = the maximum draft Zwift gives (half the solo aero
// cost). A negative residual means the model over-credits the draft, so it is
// taken back out: green = effective draft, blue = the residual it swallowed.
function renderDraft(vals) {
    const maxDraft = Math.abs(vals.aero) * MAX_DRAFT_FRACTION;
    const draft = Math.max(0, vals.draft);
    const effective = vals.residual < 0 ? Math.max(0, draft + vals.residual) : draft;
    const resPart = draft - effective;
    const toPct = w => maxDraft > 1 ? Math.min(100, Math.max(0, w / maxDraft * 100)) : 0;

    els.draftEff.style.width = `${toPct(effective)}%`;
    els.draftRes.style.width = `${toPct(Math.min(resPart, Math.max(0, maxDraft - effective)))}%`;
    const pct = maxDraft > 1 ? (effective / maxDraft * 100) : 0;
    els.draftValue.textContent = `${effective.toFixed(0)} W (${pct.toFixed(0)}% of max)`;
    els.draftMax.textContent = `max ${maxDraft.toFixed(0)} W`;
}

