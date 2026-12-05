'use strict';

function standings(riders) {
    const ranked = riders.filter(rider => rider.prediction).sort(
        (a, b) => a.prediction.total_time_seconds - b.prediction.total_time_seconds);
    let place = 0;
    return [
        ...ranked.map((rider, index) => {
            if (!index || rider.prediction.total_time_seconds !== ranked[index - 1].prediction.total_time_seconds) {
                place = index + 1;
            }
            return {...rider, place, gap: rider.prediction.total_time_seconds - ranked[0].prediction.total_time_seconds};
        }),
        ...riders.filter(rider => !rider.prediction),
    ];
}

function formatTime(seconds) {
    if (!Number.isFinite(seconds)) return '-';
    const tenths = Math.round(seconds * 10);
    const minutes = Math.floor(tenths / 600);
    return `${minutes}:${(tenths % 600 / 10).toFixed(1).padStart(4, '0')}`;
}

function formatPower(watts) {
    return Number.isFinite(watts) ? Math.round(watts) : '-';
}

if (typeof module !== 'undefined') module.exports = {standings, formatTime, formatPower};

if (typeof document !== 'undefined') {
    const form = document.getElementById('prediction-form');
    const input = document.getElementById('event-id');
    const button = document.getElementById('predict-button');
    const status = document.getElementById('prediction-status');
    const errorBox = document.getElementById('prediction-error');
    const results = document.getElementById('prediction-results');
    input.value = new URLSearchParams(location.search).get('event_id') || '';

    async function api(url, body) {
        const response = await fetch(url, body ? {
            method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
        } : {});
        let data;
        try {
            data = await response.json();
        } catch (error) {
            throw new Error(`Prediction service returned an invalid response (${response.status})`, {cause: error});
        }
        if (!response.ok) {
            const error = new Error(data.error || `Request failed (${response.status})`);
            error.status = response.status;
            throw error;
        }
        return data;
    }

    function render(event, complete) {
        results.replaceChildren();
        const heading = document.createElement('h2');
        heading.textContent = event.name;
        results.append(heading);
        for (const pen of event.pens) {
            const section = document.createElement('section');
            section.className = 'panel';
            const title = document.createElement('h2');
            title.textContent = `Pen ${pen.label} - ${pen.course?.route_name || 'Course unavailable'}`;
            section.append(title);
            if (pen.error || !pen.riders.length) {
                const note = document.createElement('p');
                note.textContent = pen.error || 'No signed-up riders were returned.';
                section.append(note);
            }
            const wrap = document.createElement('div');
            wrap.className = 'prediction-table-wrap';
            const table = document.createElement('table');
            table.className = 'prediction-table';
            const caption = table.createCaption();
            const predicted = pen.riders.filter(rider => rider.prediction).length;
            const distance = pen.riders.find(rider => rider.prediction)?.prediction.distance_km;
            caption.textContent = `${complete ? 'Predictions' : 'Provisional standings'}: ${predicted} of ${pen.riders.length} signups ranked`
                + (distance == null ? '' : `; ${distance.toFixed(2)} km from race start`);
            const header = table.createTHead().insertRow();
            for (const label of ['Place', 'Rider / Zwift ID', 'Time', 'Gap',
                'NP (W)', 'Avg power (W)', 'Weight (kg)', 'Height (cm)']) {
                const th = document.createElement('th');
                th.scope = 'col';
                th.textContent = label;
                header.append(th);
            }
            const body = table.createTBody();
            for (const rider of standings(pen.riders)) {
                const row = body.insertRow();
                const p = rider.prediction;
                const values = [rider.place ?? '-', `${rider.name} (${rider.zwift_id})`,
                    p ? formatTime(p.total_time_seconds) : rider.error || pen.error || 'Pending',
                    p ? `+${formatTime(rider.gap)}` : '-',
                    formatPower(p?.normalized_power_w), formatPower(p?.avg_power_w),
                    rider.weight_kg ?? '-', rider.height_cm ?? '-'];
                for (const value of values) row.insertCell().textContent = String(value);
                if (rider.error || pen.error) row.className = 'prediction-failure';
            }
            wrap.append(table);
            section.append(wrap);
            results.append(section);
        }
    }

    form.addEventListener('submit', async event => {
        event.preventDefault();
        button.disabled = true;
        errorBox.hidden = true;
        results.replaceChildren();
        status.textContent = 'Loading event and all signup pages...';
        let roster;
        try {
            const eventId = input.value.trim();
            if (!/^[0-9]{1,20}$/.test(eventId) || BigInt(eventId) <= 0n) {
                throw new Error('Enter a positive numeric event ID.');
            }
            const url = new URL(location.href);
            url.searchParams.set('event_id', eventId);
            history.replaceState(null, '', url);
            roster = await api(`/api/tt-prediction/events/${eventId}`);
            render(roster, false);
            const total = roster.pens.reduce((sum, pen) => sum + pen.riders.length, 0);
            let done = 0;
            for (const pen of roster.pens) {
                for (const rider of pen.riders) {
                    status.textContent = `Predicting ${done + 1} / ${total}: ${rider.name} (pen ${pen.label})`;
                    if (!pen.error && !rider.error) {
                        try {
                            rider.prediction = await api('/api/tt-prediction/plan', {
                                course: pen.course, cp_w: rider.cp_w, weight_kg: rider.weight_kg, height_cm: rider.height_cm,
                            });
                        } catch (error) {
                            if (error.status !== 400) throw error;
                            rider.error = error.message;
                        }
                    }
                    done++;
                    render(roster, false);
                }
            }
            render(roster, true);
            status.textContent = `Finished: ${total} signups processed. Missing or invalid inputs are unranked.`;
        } catch (error) {
            errorBox.textContent = error.message;
            errorBox.hidden = false;
            status.textContent = 'Prediction stopped. Any standings shown are incomplete; retry to refresh.';
            if (roster) {
                for (const pen of roster.pens) {
                    for (const rider of pen.riders) {
                        if (!rider.prediction && !rider.error) rider.error = 'Not predicted: calculation stopped';
                    }
                }
                render(roster, false);
            }
        } finally {
            button.disabled = false;
        }
    });
}
