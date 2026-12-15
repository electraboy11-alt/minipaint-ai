import test from 'node:test';
import assert from 'node:assert/strict';
import { batchTargets, repeatable, batchSummary } from './batch.js';

test('the batch goes on the other photos, never on the face photos or the one just edited', () => {
	const [a, b, c, d, e] = ['a', 'b', 'c', 'd', 'e'];
	assert.deepEqual(batchTargets([a, b, c, d, e], { current: a, face: b, moreFaces: [d] }), [c, e]);
	assert.deepEqual(batchTargets([a, b], { current: a, face: b, moreFaces: [] }), []);
});

test('a plan or a new picture is not run again on every photo', () => {
	assert.ok(repeatable({ tool: { tool: 'effect' } }));
	assert.ok(repeatable({ tool: null }));
	assert.ok(!repeatable({ planned: { tool: 'effect' } }));
	assert.ok(!repeatable({ tool: { tool: 'create' } }));
	assert.ok(!repeatable(null));
});

test('a stopped batch says what was left undone; a finished one does not', () => {
	assert.match(batchSummary({ total: 5, done: 2, failed: 1, stopped: true }), /2 bitti, 1 olmadı, 2 yapılmadı/);
	assert.doesNotMatch(batchSummary({ total: 3, done: 3, failed: 0, stopped: false }), /olmadı|yapılmadı/);
});
