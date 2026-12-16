import * as Common from '/pages/src/common.mjs';
import {formatTime} from './tracker.mjs';
import {DirtStageTracker, STAGES, nextScoredSegment, stageForRoute, subgroupId} from './dirt-stages.mjs';

Common.enableSentry();

export function main() {
    Common.initInteractionListeners();
    const tracker = new DirtStageTracker();
    const select = document.getElementById('segment');
    const results = document.getElementById('results');
    const status = document.getElementById('status');
    const next = document.getElementById('next-segment');
    const countdown = document.getElementById('countdown');
    const timing = document.getElementById('timing');
    const rosterStatus = document.getElementById('roster-status');
    let teams = null;
    let self;
    let eventId;
    let generation = 0;
    let eventStatus = 'Join a stage 5 or 6 event.';
    let eventError = false;

    for (const stage of STAGES) {
        const group = document.createElement('optgroup');
        group.label = stage.name;
        for (const segment of stage.crossings.filter(row => row.scoring)) {
            const option = document.createElement('option');
            option.value = segment.id;
            option.textContent = `${segment.scoring} - ${segment.name} - ${segment.label}`;
            group.appendChild(option);
        }
        select.appendChild(group);
    }

    function renderTable() {
        const segment = STAGES.flatMap(stage => stage.crossings).find(row => row.id === select.value);
        timing.textContent = segment?.scoring === 'FAL' ?
            'FAL: elapsed from each rider\'s race start' : 'FTS: elapsed through the sprint';
        const rows = tracker.rankings(select.value);
        results.replaceChildren();
        for (const row of rows) {
            const tr = document.createElement('tr');
            tr.classList.toggle('self', row.athleteId === String(self?.athleteId));
            const team = teams ? teams[row.athleteId]?.join(' / ') || 'Not in roster' : 'Roster unavailable';
            const time = row.timeMs == null ? 'Clock unavailable' :
                `${row.timeMs < 0 ? '-' : ''}${formatTime(Math.abs(row.timeMs))}`;
            for (const text of [row.name, team, time]) {
                const td = document.createElement('td');
                td.textContent = text;
                tr.appendChild(td);
            }
            results.appendChild(tr);
        }
        if (!rows.length) {
            const tr = document.createElement('tr');
            const td = document.createElement('td');
            td.colSpan = 3;
            td.className = 'empty';
            td.textContent = 'No observed finishes for this scoring segment yet.';
            tr.appendChild(td);
            results.appendChild(tr);
        }
    }

    function renderProgress() {
        status.classList.toggle('error', eventError);
        status.textContent = eventStatus;
        const distance = self?.state?.eventDistance;
        if (!tracker.stage) {
            next.textContent = 'Next scored segment';
            countdown.textContent = 'Waiting for stage event...';
            return;
        }
        if (!Number.isFinite(distance)) {
            next.textContent = 'Next scored segment';
            countdown.textContent = 'Race distance unavailable';
            return;
        }
        const upcoming = nextScoredSegment(tracker.stage, distance);
        if (!upcoming) {
            next.textContent = 'All scored segments passed';
            countdown.textContent = 'Select a segment below to review';
            return;
        }
        next.textContent = `${upcoming.segment.scoring} - ${upcoming.segment.name} - ${upcoming.segment.label}`;
        countdown.textContent = `${upcoming.distance.toFixed(0)} m to ${upcoming.target}`;
    }

    async function loadEvent(entry, retry = false) {
        const id = subgroupId(entry);
        if (id === eventId && !retry) return;
        eventId = id;
        const request = ++generation;
        tracker.setEvent(null, null);
        eventStatus = id ? 'Loading stage event...' : 'Join a stage 5 or 6 event.';
        eventError = false;
        renderProgress();
        if (!id) return;
        try {
            const subgroup = await Common.rpc.getEventSubgroup(Number(id));
            if (!subgroup) throw new Error('Event subgroup metadata unavailable.');
            let routeId = subgroup.routeId;
            if (routeId == null && subgroup.eventId) {
                const event = await Common.rpc.getEvent(subgroup.eventId);
                routeId = event?.routeId;
            }
            const stage = stageForRoute(routeId);
            if (!stage) throw new Error('This event is not Twilight Crit or Island Hopper.');
            if (request !== generation) return;
            tracker.setEvent(stage, id);
            eventStatus = `${stage.name} | Nearby riders in your event pen only`;
            const selectedStage = STAGES.find(value => value.crossings.some(row => row.id === select.value));
            if (selectedStage !== stage) select.value = stage.crossings.find(row => row.scoring).id;
            tracker.update(self);
            renderTable();
        } catch (error) {
            if (request !== generation) return;
            console.error('DIRT stage event lookup failed:', error);
            eventError = true;
            eventStatus = `${error.message || error} Use Refresh to retry.`;
        }
        renderProgress();
    }

    async function loadRoster() {
        rosterStatus.textContent = 'Loading team roster...';
        try {
            const response = await fetch('./dirt-roster.json');
            if (!response.ok) throw new Error(`Roster HTTP ${response.status}`);
            const roster = await response.json();
            if (roster.season !== 14 || typeof roster.fetchedAt !== 'string' || !roster.teamsByZwiftId ||
                Object.values(roster.teamsByZwiftId).some(names =>
                    !Array.isArray(names) || !names.length || names.some(name => typeof name !== 'string'))) {
                throw new Error('Invalid Season 14 team roster.');
            }
            teams = roster.teamsByZwiftId;
            rosterStatus.textContent = `Season 14 roster: ${roster.fetchedAt.slice(0, 10)} | Multiple teams shown with /`;
        } catch (error) {
            console.error('DIRT roster lookup failed:', error);
            teams = null;
            rosterStatus.textContent = `${error.message || error} Team names unavailable. Use Refresh to retry.`;
        }
        renderTable();
    }

    select.addEventListener('change', renderTable);
    document.getElementById('refresh').addEventListener('click', () => {
        void loadEvent(self, true);
        void loadRoster();
    });
    Common.subscribe('athlete/self', entry => {
        self = entry;
        void loadEvent(entry);
        if (tracker.update(entry)) renderTable();
        renderProgress();
    });
    Common.subscribe('nearby', entries => {
        if (!Array.isArray(entries)) return;
        let changed = false;
        for (const entry of entries) changed = tracker.update(entry) || changed;
        if (changed) renderTable();
    });
    renderTable();
    renderProgress();
    void loadRoster();
}
