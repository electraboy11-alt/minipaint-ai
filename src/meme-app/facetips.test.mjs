import test from 'node:test';
import assert from 'node:assert/strict';
import { SMALL_FACE, faceTips, poseTips } from './facetips.js';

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

test('a face photo turned the other way from the face it replaces is told before the swap, with the way to look', () => {
	const face = { faces: [{ size: 0.4, turn: 0.36 }] };
	const photo = { faces: [{ size: 0.3, turn: -0.23 }] };
	const lines = poseTips(face, photo);
	assert.equal(lines.length, 1);
	assert.match(lines[0], /resmin sağına bakıyor, düzenlenen fotoğraftaki öbür yöne bakıyor/);
	assert.match(lines[0], /resmin soluna bakan bir fotoğraf seç/);
	// Alike enough: nothing said; a swap stands a wider gap than a carried head.
	assert.deepEqual(poseTips({ faces: [{ size: 0.4, turn: 0.1 }] }, photo), []);
	const head = poseTips({ faces: [{ size: 0.4, turn: 0.05 }] }, { faces: [{ size: 0.3, turn: 0.4 }] }, { mode: 'head' });
	assert.match(head[0], /Kafa fotoğrafındaki yüz önden bakıyor, düzenlenen fotoğraftaki resmin sağına bakıyor/);
	assert.deepEqual(poseTips({ faces: [{ size: 0.4, turn: 0.05 }] }, { faces: [{ size: 0.3, turn: 0.4 }] }), []);
});

test('the pose is compared with the face the swap takes and the one it goes on', () => {
	const face = { faces: [{ size: 0.1, turn: -0.4 }, { size: 0.5, turn: 0.3 }] }; // the biggest is turned right
	const photo = { faces: [{ place: 'left', size: 0.2, turn: 0.3 }, { place: 'right', size: 0.4, turn: -0.3 }] };
	assert.equal(poseTips(face, photo).length, 1); // on the biggest, turned the other way
	assert.deepEqual(poseTips(face, photo, { person: 'left' }), []);
});

test('a pose not measured is not guessed', () => {
	const photo = { faces: [{ size: 0.3, turn: -0.3 }] };
	assert.equal(poseTips(null, photo), null);
	assert.equal(poseTips({ faces: [{ size: 0.4 }] }, photo), null); // found, turn unread
	assert.equal(poseTips({ faces: [] }, photo), null);
	assert.equal(poseTips({ faces: [{ size: 0.4, turn: 0.4 }] }, photo, { everyone: true }), null);
	assert.equal(poseTips({ faces: [{ size: 0.4, turn: 0.4 }] }, photo, { person: 'middle' }), null);
});
