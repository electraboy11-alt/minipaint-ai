import test from 'node:test';
import assert from 'node:assert/strict';
import { CANCELLED, endedByUser } from './ended.js';

test('a request the user stopped is told apart from a failed one', () => {
	assert.ok(endedByUser(409, CANCELLED));
	assert.ok(!endedByUser(502, 'local model error: RuntimeError: yapay zekâ işlemi 15 dakikadır hiç ilerlemiyordu'));
	assert.ok(!endedByUser(409, 'bir işlem sürüyor; bitince ya da iptal edince temizle'));
});
