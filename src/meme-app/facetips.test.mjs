import test from 'node:test';
import assert from 'node:assert/strict';
import { SMALL_FACE, faceTips } from './facetips.js';

test('a face too small in the face photo is told before the swap, with about how many pixels', () => {
	const tips = faceTips({ height: 600, faces: [{ size: 0.1 }, { size: 0.05 }] }); // 60 px, the biggest
	assert.equal(tips.small, true);
	assert.equal(tips.pixels, 60);
	assert.match(tips.lines[0], /yaklaşık 60 piksel/);
	// The same share of a bigger photo is enough.
	assert.equal(faceTips({ height: 3000, faces: [{ size: 0.1 }] }).small, false);
	assert.equal(faceTips({ height: 600, faces: [{ size: SMALL_FACE / 600 + 0.01 }] }).lines.length, 0);
});

test('no face found is told; a photo not measured says nothing', () => {
	assert.equal(faceTips({ height: 600, faces: [] }).none, true);
	assert.equal(faceTips(null), null);
	assert.equal(faceTips({ height: 600 }), null);
	assert.deepEqual(faceTips({ height: 600, faces: [{ size: 'big' }] }).lines, []); // a face, its size unread: no guess
});
