import {readFile, writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const roster = JSON.parse(await readFile(path.join(root, 'dirt_s14_roster.json'), 'utf8'));
if (roster.season !== 14 || !Array.isArray(roster.teams)) {
    throw new Error('Expected the DIRT Season 14 team roster.');
}
const teamsByZwiftId = {};
for (const team of roster.teams) {
    if (!team.name || !Array.isArray(team.riders)) throw new Error('Invalid roster team.');
    for (const rider of team.riders) {
        if (rider.zwift_id == null) continue;
        const id = String(rider.zwift_id);
        const teams = teamsByZwiftId[id] ??= [];
        if (!teams.includes(team.name)) teams.push(team.name);
    }
}
const destination = path.join(root, 'mods', 'sauce_mod_segment_times', 'dirt-roster.json');
await writeFile(destination, JSON.stringify({
    season: roster.season, fetchedAt: roster.fetched_at, teamsByZwiftId,
}) + '\n');
console.log(`Wrote ${Object.keys(teamsByZwiftId).length} rider team mappings to ${destination}`);
