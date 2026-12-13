import test from 'node:test';
import assert from 'node:assert/strict';
import { MAX_REFERENCE_BYTES, referenceFileProblem, referenceForBrain, referenceLink } from './reference.js';
import { heard } from './router.js';

test('only a PNG, JPEG or WebP of at most 10 MB can be a reference picture', () => {
	assert.equal(referenceFileProblem({ type: 'image/png', size: 2000 }), null);
	assert.equal(referenceFileProblem({ type: 'image/webp', size: MAX_REFERENCE_BYTES }), null);
	for (const file of [{ type: 'image/svg+xml', size: 10 }, { type: 'text/html', size: 10 }, { type: 'image/gif', size: 10 },
		{ type: 'image/png', size: 0 }, { type: 'image/jpeg', size: MAX_REFERENCE_BYTES + 1 }, null]) {
		assert.notEqual(referenceFileProblem(file), null, JSON.stringify(file));
	}
});

test('the brain gets the reference\'s words only, never its picture', () => {
	const canvas = { toDataURL: () => 'data:image/png;base64,AAAA' };
	const sent = referenceForBrain({ title: 'Drake', uri: 'https://example.com/d', query: 'drake', summary: 'iki panel', image: canvas });
	assert.deepEqual(sent, { title: 'Drake', uri: 'https://example.com/d', query: 'drake', summary: 'iki panel' });
	assert.equal(referenceForBrain({ title: 'x', uri: 'javascript:alert(1)' }), null);
	assert.equal(referenceForBrain(null), null);
	assert.equal(referenceForBrain({ title: 'x'.repeat(500), uri: 'https://a.example/' }).title.length, 100);
});

test('a link the user gives as a reference is found; without "referans" or https, none', () => {
	const at = (text) => referenceLink(text, heard(text));
	assert.equal(at('bu bağlantıdaki görseli referans al https://i.example.com/m.png.'), 'https://i.example.com/m.png');
	assert.equal(at('Referans: https://www.youtube.com/watch?v=abc123'), 'https://www.youtube.com/watch?v=abc123');
	assert.equal(at('https://i.example.com/m.png bunu kullan'), null);
	assert.equal(at('bu görseli referans al http://i.example.com/m.png'), null);
});
