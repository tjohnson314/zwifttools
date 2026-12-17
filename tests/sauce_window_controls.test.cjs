const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');

const modsDir = path.join(__dirname, '..', 'mods');

test('event scoring settings open in a separate child window', () => {
    const html = fs.readFileSync(path.join(modsDir, 'sauce_mod_segment_times', 'event-segments.html'), 'utf8');
    const link = html.match(/<a\b[^>]*\bclass="[^"]*\bopen-settings\b[^"]*"[^>]*>/)?.[0];
    assert.ok(link, 'Missing settings link');
    const target = link.match(/\btarget="([^"]+)"/)?.[1];
    assert.ok(target && !['_self', '_parent', '_top'].includes(target.toLowerCase()),
        'Settings must target a separate browsing context, not replace the overlay');
    const href = link.match(/\bhref="([^"]+)"/)?.[1].replace(/&amp;/g, '&');
    assert.ok(new URL(href, 'http://localhost/').searchParams.has('child-window'),
        'Settings must retain Sauce child-window behavior');
});

test('all Sauce mod windows initialize native controls before mod-specific setup', async t => {
    const dependencies = Object.assign({}, ...await Promise.all([
        '../mods/sauce_mod_power_breakdown/bike-model.mjs',
        '../shared/sauce_bike_setup.mjs',
        '../mods/sauce_mod_nearby_draft/draft-model.mjs',
        '../mods/sauce_mod_draft_walkthrough/draft-calculation.mjs',
        '../mods/sauce_mod_segment_times/tracker.mjs',
        '../mods/sauce_mod_race_pacer/bucket-tracker.mjs',
    ].map(file => import(file))));
    for (const mod of fs.readdirSync(modsDir)) {
        const directory = path.join(modsDir, mod);
        const manifestFile = path.join(directory, 'manifest.json');
        if (!fs.existsSync(manifestFile)) continue;
        const manifest = JSON.parse(fs.readFileSync(manifestFile, 'utf8'));
        for (const window of manifest.windows) {
            assert.ok(fs.existsSync(path.join(directory, window.file)),
                `${mod}: missing window page ${window.file}`);
        }
        for (const page of fs.readdirSync(directory).filter(file =>
            file.endsWith('.html') && file !== 'preview.html')) {
            await t.test(`${mod}: ${page}`, async () => {
                const html = fs.readFileSync(path.join(directory, page), 'utf8');
                const entry = html.match(/\{\s*(main|settingsMain)\s*\}\s*(?:from\s*|=\s*await\s*import\(\s*)['"]([^'"]+)['"]/);
                assert.ok(entry, `${page}: missing window entry point`);
                const [, functionName, modulePath] = entry;
                const filename = path.join(directory, modulePath);
                const source = fs.readFileSync(filename, 'utf8')
                    .replace(/^import[\s\S]*?;\r?\n/gm, '')
                    .replace(/^export /gm, '');
                const initialized = new Error('Native window controls initialized');
                const element = {querySelector() { return element; }};
                const context = vm.createContext({
                    ...dependencies,
                    Common: {
                        enableSentry() {},
                        initInteractionListeners() {
                            // Stop here: controls must not depend on settings, data, or timers.
                            throw initialized;
                        },
                    },
                    document: {
                        documentElement: element,
                        getElementById() { return element; },
                        querySelector() { return element; },
                    },
                });
                vm.runInContext(source, context, {filename});
                await assert.rejects(async () => vm.runInContext(`${functionName}()`, context),
                    error => error === initialized);
            });
        }
    }
});
