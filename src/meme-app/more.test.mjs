import test from 'node:test';
import assert from 'node:assert/strict';
import { KEEP, shownWhenFolded, foldLabel } from './more.js';

test('a long group folds to its first choices; one left over is shown, not hidden behind a button', () => {
	assert.ok(shownWhenFolded(14) < 14);
	assert.equal(shownWhenFolded(KEEP + 1), KEEP + 1);
	assert.equal(shownWhenFolded(3), 3);
	assert.match(foldLabel(14 - shownWhenFolded(14), false), /Daha fazla \(\d+\)/);
});
