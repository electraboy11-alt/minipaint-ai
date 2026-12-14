import test from 'node:test';
import assert from 'node:assert/strict';
import { CAGE_WAIT_MS, CANCELLED, endedByUser, fixFor, mayStart } from './ended.js';

test('a request the user stopped is told apart from a failed one', () => {
	assert.ok(endedByUser(409, CANCELLED));
	assert.ok(!endedByUser(502, 'local model error: RuntimeError: yapay zekâ işlemi 15 dakikadır hiç ilerlemiyordu'));
	assert.ok(!endedByUser(409, 'bir işlem sürüyor; bitince ya da iptal edince temizle'));
});

test('during a plan only its own steps start', () => {
	assert.ok(mayStart(false, false));
	assert.ok(mayStart(true, true));
	assert.ok(!mayStart(true, false));
});

test('the page waits longer than the cage itself before giving up on it', async () => {
	const cage = await import('node:fs').then((fs) => fs.readFileSync(new URL('./cage/cage.js', import.meta.url), 'utf8'));
	const limit = (name) => Number(cage.match(new RegExp('const ' + name + ' = (\\d+)'))[1]);
	assert.ok(CAGE_WAIT_MS > limit('TIME_LIMIT') + limit('BOOT_LIMIT'));
});

test('a failed request offers one step that fits it, and none it cannot take', () => {
	assert.equal(fixFor('speed_fast', 'balanced').speed, 'fast');
	assert.equal(fixFor('speed_fast', 'quality').speed, 'fast');
	assert.equal(fixFor('speed_fast', 'draft').speed, 'fast');
	assert.equal(fixFor('speed_fast', 'fast').speed, 'superfast');
	assert.equal(fixFor('speed_fast', 'superfast'), null);  // already the lightest
	assert.equal(fixFor('speed_fast', ''), null);  // speed unknown: the AI is not on this computer
	assert.ok(fixFor('retry', 'balanced').retry);
	assert.equal(fixFor('none', 'balanced'), null);
	assert.equal(fixFor(undefined, 'balanced'), null);  // an older backend: no action
});
