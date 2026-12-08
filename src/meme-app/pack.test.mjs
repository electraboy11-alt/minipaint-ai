// Test packs for the training dialog (npm test): a zip made by any tool fills the right boxes.
import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import { readZip, sortPack } from './pack.js';

/** A small zip writer, enough to make packs the way zip tools do (stored or deflated). */
function zip(files) {
	const locals = [], centrals = [];
	let at = 0;
	for (const [name, text, deflate] of files) {
		const raw = Buffer.from(text);
		const body = deflate ? zlib.deflateRawSync(raw) : raw;
		const n = Buffer.from(name);
		const local = Buffer.alloc(30);
		local.writeUInt32LE(0x04034b50, 0); local.writeUInt16LE(0x800, 6); local.writeUInt16LE(deflate ? 8 : 0, 8);
		local.writeUInt32LE(body.length, 18); local.writeUInt32LE(raw.length, 22); local.writeUInt16LE(n.length, 26);
		const central = Buffer.alloc(46);
		central.writeUInt32LE(0x02014b50, 0); central.writeUInt16LE(0x800, 8); central.writeUInt16LE(deflate ? 8 : 0, 10);
		central.writeUInt32LE(body.length, 20); central.writeUInt32LE(raw.length, 24); central.writeUInt16LE(n.length, 28);
		central.writeUInt32LE(at, 42);
		locals.push(local, n, body); centrals.push(central, n);
		at += 30 + n.length + body.length;
	}
	const dir = Buffer.concat(centrals);
	const end = Buffer.alloc(22);
	end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(files.length, 8); end.writeUInt16LE(files.length, 10);
	end.writeUInt32LE(dir.length, 12); end.writeUInt32LE(at, 16);
	const all = Buffer.concat([...locals, dir, end]);
	return all.buffer.slice(all.byteOffset, all.byteOffset + all.length);
}

test('a pack fills each box from its folder, in name order, inside a top folder too', async () => {
	const files = await readZip(zip([
		['paketim/ornekler/meme10.jpg', 'ten', true],
		['paketim/ornekler/meme2.jpg', 'two', false],
		['paketim/hedefler/meme2.png', 'want', true],
		['paketim/Yüz/selfie.jpg', 'me', true],
		['paketim/yuz/IMG_1.HEIC', 'heic', false],
		['__MACOSX/paketim/ornekler/._meme2.jpg', 'junk', false],
		['paketim/paket.json', '{"mode":"swap","trials":12}', true],
	]));
	const pack = sortPack(files);
	assert.deepEqual(pack.images.map((f) => f.name), ['meme2.jpg', 'meme10.jpg']);
	assert.equal(new TextDecoder().decode(pack.images[1].bytes), 'ten');
	assert.deepEqual(pack.targets.map((f) => f.name), ['meme2.png']);
	assert.deepEqual(pack.faces.map((f) => f.name), ['selfie.jpg']);
	assert.ok(pack.skipped.some((n) => n.endsWith('.HEIC')), 'HEIC is named as skipped, not taken silently');
	assert.equal(pack.settings.trials, 12);
});

test('a file that is not a zip is refused with a message', async () => {
	await assert.rejects(readZip(new TextEncoder().encode('not a zip at all, just some text here').buffer), /zip/);
});
