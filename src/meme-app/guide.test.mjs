import test from 'node:test';
import assert from 'node:assert/strict';
import { STEPS, stepAfter } from './guide.js';

test('the guide moves one step at a time and stays within its steps', () => {
	assert.equal(stepAfter(0, 1), 1);
	assert.equal(stepAfter(1, -1), 0);
	assert.equal(stepAfter(0, -1), 0);
	assert.equal(stepAfter(STEPS.length - 1, 1), STEPS.length - 1);
});

test('the guide names only buttons the page has', async () => {
	const fs = await import('node:fs');
	const page = fs.readFileSync(new URL('../../meme.html', import.meta.url), 'utf8');
	const text = STEPS.map((s) => s.text).join(' ');
	for (const [said, onPage] of [['+ Yüz fotoğrafı', '+ Yüz fotoğrafı'], ['Aa düğmesine', '>Aa<']]) {
		assert.ok(text.includes(said), said);
		assert.ok(page.includes(onPage), onPage);
	}
});
