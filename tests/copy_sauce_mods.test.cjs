const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {spawnSync} = require('node:child_process');
const test = require('node:test');

function fixture(t) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'zwifttools-copy-mods-'));
    t.after(() => fs.rmSync(root, {recursive: true, force: true}));
    const script = path.join(root, 'tools', 'copy_sauce_mods.ps1');
    fs.mkdirSync(path.dirname(script));
    fs.copyFileSync(path.join(__dirname, '..', 'tools', 'copy_sauce_mods.ps1'), script);
    const write = (file, content) => {
        const target = path.join(root, file);
        fs.mkdirSync(path.dirname(target), {recursive: true});
        fs.writeFileSync(target, content);
    };
    write(path.join('mods', 'alpha', 'manifest.json'), '{"id":"alpha"}');
    write(path.join('mods', 'alpha', 'window.mjs'), 'new window');
    write(path.join('mods', 'alpha', 'nested', 'data.json'), '{"new":true}');
    write(path.join('mods', 'beta with spaces', 'manifest.json'), '{"id":"beta"}');
    write(path.join('mods', 'beta with spaces', '.hidden'), 'hidden file');
    write(path.join('mods', 'telemetry', 'ride.csv'), 'not a mod');
    const run = (...args) => spawnSync('powershell.exe', [
        '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', script, ...args,
    ], {cwd: os.tmpdir(), encoding: 'utf8'});
    return {root, write, run};
}

test('copies complete mods, updates existing files, and preserves unrelated destination files',
    {skip: process.platform !== 'win32'}, t => {
        const {root, write, run} = fixture(t);
        const destination = path.join(root, 'installed mods');
        write(path.join('installed mods', 'alpha', 'window.mjs'), 'old window');
        write(path.join('installed mods', 'alpha', 'settings.json'), 'keep settings');
        write(path.join('installed mods', 'other mod', 'manifest.json'), 'keep other mod');
        const result = run('-Destination', destination);
        assert.equal(result.status, 0, result.stderr);
        assert.equal(fs.readFileSync(path.join(destination, 'alpha', 'window.mjs'), 'utf8'), 'new window');
        assert.equal(fs.readFileSync(path.join(destination, 'alpha', 'nested', 'data.json'), 'utf8'), '{"new":true}');
        assert.equal(fs.readFileSync(path.join(destination, 'beta with spaces', '.hidden'), 'utf8'), 'hidden file');
        assert.equal(fs.readFileSync(path.join(destination, 'alpha', 'settings.json'), 'utf8'), 'keep settings');
        assert.equal(fs.readFileSync(path.join(destination, 'other mod', 'manifest.json'), 'utf8'), 'keep other mod');
        assert.equal(fs.existsSync(path.join(destination, 'telemetry')), false);
        write(path.join('mods', 'alpha', 'window.mjs'), 'updated again');
        assert.equal(run('-Destination', destination).status, 0);
        assert.equal(fs.readFileSync(path.join(destination, 'alpha', 'window.mjs'), 'utf8'), 'updated again');
        assert.equal(fs.existsSync(path.join(destination, 'alpha', 'alpha')), false);
    });

test('WhatIf does not create the destination; a normal copy creates it',
    {skip: process.platform !== 'win32'}, t => {
        const {root, run} = fixture(t);
        const destination = path.join(root, 'new destination');
        const preview = run('-Destination', destination, '-WhatIf');
        assert.equal(preview.status, 0, preview.stderr);
        assert.equal(fs.existsSync(destination), false);
        const copied = run('-Destination', destination);
        assert.equal(copied.status, 0, copied.stderr);
        assert.ok(fs.existsSync(path.join(destination, 'alpha', 'manifest.json')));
    });

test('rejects source-overlapping destinations and existing files without changing sources',
    {skip: process.platform !== 'win32'}, t => {
        const {root, write, run} = fixture(t);
        for (const destination of [path.join(root, 'mods'), path.join(root, 'mods', 'alpha', 'copies')]) {
            const result = run('-Destination', destination);
            assert.notEqual(result.status, 0);
            assert.match(result.stderr, /Destination must not be the source mods directory/);
        }
        write('not-a-directory', 'keep');
        const result = run('-Destination', path.join(root, 'not-a-directory'));
        assert.notEqual(result.status, 0);
        assert.match(result.stderr, /Destination is not a directory/);
        assert.equal(fs.readFileSync(path.join(root, 'mods', 'alpha', 'window.mjs'), 'utf8'), 'new window');
        assert.equal(fs.readFileSync(path.join(root, 'not-a-directory'), 'utf8'), 'keep');
    });
