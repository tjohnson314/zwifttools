import {readFile, writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = async file => JSON.parse(await readFile(path.join(root, 'zwift_routes', file), 'utf8'));
const index = await read('index.json');
const arches = (await read('arches.json')).worlds;
const routes = {};
for (const file of new Set(index.map(route => route.file))) {
    const world = await read(file);
    for (const route of world.routes) {
        const main = route.route;
        if (!main?.d?.length) continue;
        const leadin = route.leadin;
        let offset = leadin?.d?.at(-1) ?? 0;
        if (leadin?.x?.length && main.x?.length) {
            offset += Math.hypot(main.x[0] - leadin.x.at(-1), main.z[0] - leadin.z.at(-1));
        }
        routes[`${route.mapID}:${route.nameHash}`] = {
            name: route.name,
            offset: Math.round(offset * 100) / 100,
            lapLength: main.d.at(-1) - main.d[0],
            segments: (route.segments || []).filter(segment =>
                segment.start_distance_m != null && segment.end_distance_m != null &&
                !(segment.max_distance_m - segment.distance_m > 25)
            ).map(segment => ({
                name: segment.name || `Segment ${segment.hash}`,
                start: segment.start_distance_m, end: segment.end_distance_m,
            })),
            arches: arches[String(route.mapID)]?.[String(route.nameHash)] ?? null,
        };
    }
}
const destination = path.join(root, 'mods', 'sauce_mod_race_schedule', 'routes.json');
await writeFile(destination, JSON.stringify({routes}) + '\n');
console.log(`Wrote ${Object.keys(routes).length} routes to ${destination}`);
