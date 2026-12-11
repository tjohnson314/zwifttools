import * as Common from '/pages/src/common.mjs';
import {ScheduleLoader, subgroupId} from './schedule.mjs';

Common.enableSentry();

export function main() {
    Common.initInteractionListeners();
    const list = document.getElementById('schedule');
    const status = document.getElementById('status');
    const progress = document.getElementById('progress');
    let self;
    let rowElements = [];
    let next;
    let catalog;

    function updateProgress() {
        const distance = self?.state?.eventDistance;
        const available = Boolean(subgroupId(self)) && Number.isFinite(distance);
        progress.textContent = available ? `Race: ${(distance / 1000).toFixed(2)} km` : 'Race distance unavailable';
        next = null;
        for (const {row, element} of rowElements) {
            const passed = available && row.distance < distance;
            element.classList.toggle('passed', passed);
            if (available && !passed && !next) next = element;
            element.classList.toggle('next', element === next);
        }
    }

    const loader = new ScheduleLoader(Common.rpc, async () => {
        if (!catalog) {
            const response = await fetch('./routes.json');
            if (!response.ok) throw new Error(`Route catalog HTTP ${response.status}`);
            catalog = await response.json();
        }
        return catalog;
    }, result => {
        list.replaceChildren();
        rowElements = [];
        status.classList.toggle('error', Boolean(result.error));
        status.textContent = result.error || result.status ||
            `${result.schedule.name} - ${result.schedule.route}`;
        if (result.schedule) {
            if (result.schedule.warnings.length) status.textContent += ` | ${result.schedule.warnings.join(' ')}`;
            for (const row of result.schedule.rows) {
                const element = document.createElement('div');
                element.className = `row ${row.kind}`;
                element.setAttribute('role', 'listitem');
                const distance = document.createElement('span');
                distance.className = 'distance';
                distance.textContent = `${(row.distance / 1000).toFixed(2)} km`;
                const content = document.createElement('div');
                for (const [className, text] of [
                    ['name', row.name], ['detail', row.detail], ['warning', row.warning],
                ]) {
                    if (!text) continue;
                    const line = document.createElement('div');
                    line.className = className;
                    line.textContent = text;
                    content.appendChild(line);
                }
                element.append(distance, content);
                list.appendChild(element);
                rowElements.push({row, element});
            }
        }
        updateProgress();
    });
    Common.subscribe('athlete/self', entry => {
        self = entry;
        void loader.update(entry);
        updateProgress();
    });
    document.getElementById('refresh').addEventListener('click', () => { void loader.update(self, true); });
    document.getElementById('next').addEventListener('click', () => {
        next?.scrollIntoView({block: 'center', behavior: 'smooth'});
    });
}
