import * as Common from '/pages/src/common.mjs';

Common.enableSentry();

export function settingsMain() {
    Common.initInteractionListeners();
    const title = document.getElementById('event-name');
    const notice = document.getElementById('notice');
    const rows = document.getElementById('crossings');

    function render() {
        const context = Common.settingsStore.get('eventContext');
        rows.replaceChildren();
        title.textContent = context ? `${context.name} - ${context.routeName}` : 'Waiting for an event';
        notice.textContent = context ? [
            'Each crossing is configured separately. Choices are saved for this event pen, not other events on this route.',
            'Ranges show start to finish using fixed route distances including the lead-in, not distance remaining. Pen/roadbook starting offsets may differ.',
            ...context.warnings,
            ...(!context.crossings.length ? ['No timed segments are listed for this route in Sauce.'] : []),
        ].join(' ') : 'Join an event pen with the Event Segment Times window open to discover its route segments.';
        if (!context) return;
        const scoring = Common.settingsStore.get('eventScoring')?.[context.key] || {};
        for (const crossing of context.crossings) {
            const label = document.createElement('label');
            const name = document.createElement('span');
            name.textContent = `${crossing.name} - ${crossing.label}` +
                (crossing.startAvailable === false ? ' (FTS start unavailable)' : '');
            const select = document.createElement('select');
            select.setAttribute('aria-label', name.textContent);
            const distance = document.createElement('small');
            distance.className = 'crossing-distance';
            const start = Number.isFinite(crossing.start) ?
                `${(crossing.start / 1000).toFixed(2)} km` : 'Start unavailable';
            const finish = Number.isFinite(crossing.end) ?
                `${(crossing.end / 1000).toFixed(2)} km` : 'Finish unavailable';
            distance.textContent = `${start} - ${finish}`;
            name.appendChild(distance);
            for (const [value, text] of [['none', 'Neither'], ['FTS', 'FTS'], ['FAL', 'FAL']]) {
                const option = document.createElement('option');
                option.value = value;
                option.textContent = text;
                select.appendChild(option);
            }
            const saved = scoring[crossing.id];
            select.value = saved || 'none';
            if (saved && !['none', 'FTS', 'FAL'].includes(saved)) {
                notice.textContent = 'Invalid saved scoring choice. Select FTS, FAL or Neither to replace it.';
            }
            select.addEventListener('change', () => {
                const events = Common.settingsStore.get('eventScoring') || {};
                Common.settingsStore.set('eventScoring', {
                    ...events, [context.key]: {...events[context.key], [crossing.id]: select.value},
                });
            });
            label.appendChild(name);
            label.appendChild(select);
            rows.appendChild(label);
        }
    }

    Common.settingsStore.addEventListener('set', event => {
        if (['eventContext', 'eventScoring'].includes(event.data.key)) render();
    });
    render();
}
