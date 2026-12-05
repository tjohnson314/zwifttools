const test = require('node:test');
const assert = require('node:assert/strict');
const {standings, formatTime, formatPower} = require('../static/js/tt_prediction.js');

test('standings sort exact elapsed times, preserve ties and leave missing riders unranked', () => {
    const rows = [
        {name: 'Unavailable', error: 'Missing FTP'},
        {name: 'Slow', prediction: {total_time_seconds: 100.03}},
        {name: 'Fast', prediction: {total_time_seconds: 100.01}},
        {name: 'Tie', prediction: {total_time_seconds: 100.01}},
    ];
    const result = standings(rows);
    assert.deepEqual(result.map(row => row.name), ['Fast', 'Tie', 'Slow', 'Unavailable']);
    assert.deepEqual(result.map(row => row.place), [1, 1, 3, undefined]);
    assert.ok(Math.abs(result[2].gap - .02) < 1e-10);
    assert.equal(rows[0].name, 'Unavailable');
});

test('elapsed times carry rounded seconds into the next minute', () => {
    assert.equal(formatTime(59.99), '1:00.0');
    assert.equal(formatTime(3600.1), '60:00.1');
    assert.equal(formatTime(0), '0:00.0');
});

test('table powers round to the nearest watt without clipping or inventing missing values', () => {
    assert.equal(formatPower(252.15219655447245), 252);
    assert.equal(formatPower(327.6), 328);
    assert.equal(formatPower(245.5), 246);
    assert.equal(formatPower(0), 0);
    assert.equal(formatPower(-5.7), -6);
    assert.equal(formatPower(9999.8), 10000);
    assert.equal(formatPower(null), '-');
    assert.equal(formatPower(undefined), '-');
});
