import test from 'node:test';
import assert from 'node:assert/strict';
import { aboutWords, keep } from './kept.js';

const answer = (status, body) => ({ status, ok: status < 300, json: async () => body });

test('a name kept already is replaced only when the user chooses to update it', async () => {
	const sent = [];
	const fetcher = async (url, init) => {
		const body = JSON.parse(init.body);
		sent.push(body);
		return body.mode ? answer(200, { tool: { name: 'Balon', version: 2 } }) : answer(409, { detail: { id: 'balon', name: 'Balon' } });
	};
	const asked = [];
	const j = await keep('/api/tools', { name: 'Balon' }, async (detail) => { asked.push(detail.name); return 'update'; }, fetcher);
	assert.deepEqual(asked, ['Balon']);
	assert.deepEqual(sent.map((b) => b.mode), [undefined, 'update']);
	assert.equal(j.tool.version, 2);
	// Neither chosen: nothing is sent again.
	sent.length = 0;
	assert.equal(await keep('/api/tools', { name: 'Balon' }, async () => null, fetcher), null);
	assert.equal(sent.length, 1);
});

test('the backend\'s refusal reaches the user in its words', async () => {
	const fetcher = async () => answer(500, { detail: 'tools.json okunamadı, üzerine yazılmadı' });
	await assert.rejects(keep('/api/tools', {}, async () => 'new', fetcher), /okunamadı/);
});

test('what a kept tool is reads in a few words, unknown values left out', () => {
	assert.equal(aboutWords({ version: 2, owner: 'user_saved', source: 'generated_local', test_status: 'untested' }),
		'sürüm 2 · senin kaydettiğin · bu bilgisayarda üretildi · test edilmedi');
	assert.equal(aboutWords({ version: 0, owner: '<b>', source: 'internet', test_status: 'great' }), '');
	assert.equal(aboutWords(null), '');
});
