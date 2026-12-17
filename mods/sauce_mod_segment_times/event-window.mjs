import * as Common from '/pages/src/common.mjs';
import {formatTime} from './tracker.mjs';
import {EventSegmentTracker, applyScoring, buildEventRoute, nextScoredSegment, routePosition, subgroupId} from './event-segments.mjs';

Common.enableSentry();

export function main() {
    Common.initInteractionListeners();
    Common.settingsStore.get('eventScoring', {});
    const tracker = new EventSegmentTracker();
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
    let eventStatus = 'Join an event to discover its route segments.';
    let eventError = false;

    function renderTable() {
        const row = tracker.event?.crossings.find(row => row.id === select.value);
        timing.textContent = row?.scoring === 'FAL' ?
            'FAL: elapsed from each rider\'s race start' : row?.scoring === 'FTS' ?
                'FTS: elapsed through the segment' : 'Select scoring crossings in Settings.';
        results.replaceChildren();
        for (const result of tracker.rankings(select.value)) {
            const tr = document.createElement('tr');
            tr.classList.toggle('self', result.athleteId === String(self?.athleteId));
            const team = teams ? teams[result.athleteId]?.join(' / ') || 'Not in roster' : 'Roster unavailable';
            const time = result.timeMs == null ? 'Clock unavailable' :
                `${result.timeMs < 0 ? '-' : ''}${formatTime(Math.abs(result.timeMs))}`;
            for (const text of [result.name, team, time]) {
                const td = document.createElement('td');
                td.textContent = text;
                tr.appendChild(td);
            }
            results.appendChild(tr);
        }
        if (!results.children.length) {
            const tr = document.createElement('tr');
            const td = document.createElement('td');
            td.colSpan = 3;
            td.className = 'empty';
            td.textContent = row?.scoring === 'FTS' && row.start == null ?
                'Segment start is outside the mapped route; FTS is unavailable. Select FAL to score its finish.' :
                row ? 'No observed finishes for this scoring crossing yet.' :
                    'Open Settings to select FTS or FAL for route crossings.';
            tr.appendChild(td);
            results.appendChild(tr);
        }
    }

    function renderProgress() {
        status.classList.toggle('error', eventError);
        status.hidden = !eventError;
        status.textContent = eventError ? eventStatus : '';
        const event = tracker.event;
        if (!event) {
            next.textContent = 'Next scored segment';
            countdown.textContent = 'Waiting for event route...';
            return;
        }
        if (subgroupId(self) !== event.subgroup) {
            next.textContent = 'Event ended or left';
            countdown.textContent = 'Select a segment below to review';
            return;
        }
        if (!event.crossings.some(row => row.scoring)) {
            next.textContent = 'No scoring crossings selected';
            countdown.textContent = 'Choose FTS or FAL in Settings';
            return;
        }
        const distance = routePosition(event, self?.state);
        if (distance == null) {
            next.textContent = 'Next scored segment';
            countdown.textContent = 'Distance unavailable: road/checkpoint/lap position unknown';
            return;
        }
        const upcoming = nextScoredSegment(event, distance);
        if (!upcoming) {
            next.textContent = 'All scored segments passed';
            countdown.textContent = 'Select a segment below to review';
            return;
        }
        next.textContent = `${upcoming.segment.scoring} - ${upcoming.segment.name} - ${upcoming.segment.label}`;
        countdown.textContent = `${upcoming.startUnavailable ? 'Start unavailable | ' : upcoming.inSegment ? 'In segment | ' : ''}` +
            `${upcoming.distance.toFixed(0)} m to ${upcoming.target}`;
    }

    function updateScoring() {
        const event = tracker.event;
        if (!event) return;
        try {
            applyScoring(event, Common.settingsStore.get('eventScoring')?.[event.key]);
            eventError = false;
            eventStatus = `${event.name} | ${event.routeName} | Your event pen only` +
                (event.warnings.length ? ` | ${event.warnings.join(' ')}` : '');
            const selected = select.value;
            select.replaceChildren();
            for (const row of event.crossings.filter(row => row.scoring)) {
                const option = document.createElement('option');
                option.value = row.id;
                option.textContent = `${row.scoring} - ${row.name} - ${row.label}`;
                select.appendChild(option);
            }
            select.value = event.crossings.some(row => row.scoring && row.id === selected) ?
                selected : event.crossings.find(row => row.scoring)?.id || '';
        } catch (error) {
            console.error('Event segment scoring settings failed:', error);
            eventError = true;
            eventStatus = error.message || String(error);
        }
        renderTable();
        renderProgress();
    }

    async function loadEvent(entry, retry = false) {
        const id = subgroupId(entry);
        if (id === eventId && !retry) return;
        eventId = id;
        const request = ++generation;
        if (!id && tracker.event) {
            tracker.riders.clear();
            eventStatus = 'Event ended or left | Previous results retained for review';
            eventError = false;
            renderProgress();
            return;
        }
        tracker.setEvent(null);
        Common.settingsStore.set('eventContext', null);
        select.replaceChildren();
        eventStatus = id ? 'Loading event route and segments...' : 'Join an event to discover its route segments.';
        eventError = false;
        renderTable();
        renderProgress();
        if (!id) return;
        try {
            const subgroup = await Common.rpc.getEventSubgroup(Number(id));
            if (!subgroup) throw new Error('Event subgroup metadata unavailable.');
            const needsParent = subgroup.routeId == null ||
                !['laps', 'distanceInMeters', 'durationInSeconds'].some(key => subgroup[key] > 0);
            const parent = needsParent && subgroup.eventId ?
                await Common.rpc.getEvent(Number(subgroup.eventId)) : undefined;
            const rawRouteId = subgroup.routeId ?? parent?.routeId;
            if (!Number.isInteger(rawRouteId)) throw new Error('Event route metadata unavailable.');
            const routeId = rawRouteId >>> 0;
            const route = await Common.getRoute(routeId);
            if (request !== generation) return;
            if (!route) throw new Error('Sauce route geometry unavailable.');
            const segments = await Common.rpc.getCourseSegments(route.courseId);
            if (request !== generation) return;
            const event = buildEventRoute(route, segments, {...subgroup, id: Number(id)}, parent);
            tracker.setEvent(event);
            Common.settingsStore.set('eventContext', {
                key: event.key, name: event.name, routeName: event.routeName, warnings: event.warnings,
                crossings: event.crossings.map(({id, name, label, start, end}) => ({
                    id, name, label, start, end, startAvailable: start != null,
                })),
            });
            updateScoring();
            tracker.update(self);
        } catch (error) {
            if (request !== generation) return;
            console.error('Event segment route lookup failed:', error);
            eventError = true;
            eventStatus = `${error.message || error} Use Refresh to retry; reopen the window if Sauce cached a failed load.`;
        }
        renderProgress();
    }

    async function loadRoster() {
        rosterStatus.hidden = true;
        rosterStatus.textContent = '';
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
        } catch (error) {
            console.error('Event segment roster lookup failed:', error);
            teams = null;
            rosterStatus.hidden = false;
            rosterStatus.textContent = `${error.message || error} Team names unavailable. Use Refresh to retry.`;
        }
        renderTable();
    }

    Common.settingsStore.addEventListener('set', event => {
        if (event.data.key === 'eventScoring') updateScoring();
    });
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
        if (!Array.isArray(entries) || subgroupId(self) !== tracker.event?.subgroup) return;
        let changed = false;
        for (const entry of entries) changed = tracker.update(entry) || changed;
        if (changed) renderTable();
    });
    renderTable();
    renderProgress();
    void loadRoster();
}
