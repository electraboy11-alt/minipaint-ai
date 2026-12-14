// Test packs for the training dialog: one .zip with the example photos, the wanted
// results and the face photos in folders, so the dialog fills in one go.
//
//   ornekler/ (or ornek, images, examples)  the photos to change, 1-5
//   hedefler/ (or hedef, targets)            optional wanted results, same order by name
//   yuz/      (or yuzler, face, faces)       the face photos, 1-5, the first by name is the main one
//   paket.json                               optional: {"mode": "swap"|"expression", "trials": 20, "expression": "..."}
//
// Only the zip's own directory is read (no extraction to disk), so a path such as
// ../x is just a name here.

const FOLDERS = {
	images: ['ornekler', 'ornek', 'örnekler', 'örnek', 'images', 'examples'],
	targets: ['hedefler', 'hedef', 'targets'],
	faces: ['yuz', 'yuzler', 'yüz', 'yüzler', 'face', 'faces'],
};
const PICTURE = /\.(jpe?g|png|webp|bmp|gif|avif)$/i;
const MOST_FILES = 200;
const MOST_BYTES = 200 * 1024 * 1024;

/**
 * @typedef {{ name: string, bytes: Uint8Array }} PackFile
 * @typedef {{ images: PackFile[], targets: PackFile[], faces: PackFile[], settings: any, skipped: string[] }} Pack
 */

/**
 * The files in a zip, as [{ name, bytes }]; stored and deflated entries only.
 * @param {ArrayBuffer} buffer
 * @returns {Promise<PackFile[]>}
 */
export async function readZip(buffer) {
	const data = new DataView(buffer);
	const bytes = new Uint8Array(buffer);
	let end = -1;
	for (let i = bytes.length - 22; i >= Math.max(0, bytes.length - 22 - 65535); i--) {
		if (data.getUint32(i, true) === 0x06054b50) { end = i; break; }
	}
	if (end < 0) throw new Error('Bu bir zip dosyası değil.');
	const count = data.getUint16(end + 10, true);
	if (count > MOST_FILES) throw new Error('Pakette çok fazla dosya var (en çok ' + MOST_FILES + ').');
	let at = data.getUint32(end + 16, true);
	const out = [];
	let total = 0;
	for (let n = 0; n < count; n++) {
		if (at + 46 > bytes.length || data.getUint32(at, true) !== 0x02014b50) throw new Error('Zip dosyası bozuk.');
		const flags = data.getUint16(at + 8, true);
		const method = data.getUint16(at + 10, true);
		const packed = data.getUint32(at + 20, true);
		const size = data.getUint32(at + 24, true);
		const nameLen = data.getUint16(at + 28, true);
		const extraLen = data.getUint16(at + 30, true);
		const noteLen = data.getUint16(at + 32, true);
		const local = data.getUint32(at + 42, true);
		const raw = bytes.subarray(at + 46, at + 46 + nameLen);
		const name = new TextDecoder().decode(raw).replace(/\\/g, '/');
		at += 46 + nameLen + extraLen + noteLen;
		if (name.endsWith('/')) continue;
		if (flags & 1) throw new Error('Şifreli zip açılamaz: ' + name);
		total += size;
		if (total > MOST_BYTES) throw new Error('Paket çok büyük (açılınca en çok 200 MB).');
		if (local + 30 > bytes.length || data.getUint32(local, true) !== 0x04034b50) throw new Error('Zip dosyası bozuk.');
		const start = local + 30 + data.getUint16(local + 26, true) + data.getUint16(local + 28, true);
		const body = bytes.subarray(start, start + packed);
		if (body.length !== packed) throw new Error('Zip dosyası bozuk.');
		let file;
		if (method === 0) file = body.slice();
		else if (method === 8) file = new Uint8Array(await new Response(new Blob([body]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer());
		else throw new Error('Bu zip sıkıştırması desteklenmiyor: ' + name);
		if (file.length !== size) throw new Error('Zip dosyası bozuk: ' + name);
		out.push({ name, bytes: file });
	}
	return out;
}

const fold = (/** @type {string} */ s) => s.toLocaleLowerCase('tr').normalize('NFC');
const byName = (/** @type {PackFile} */ a, /** @type {PackFile} */ b) => a.name.localeCompare(b.name, 'tr', { numeric: true });

/**
 * Sorts a zip's files into the dialog's boxes; folders may sit inside one top folder.
 * @param {PackFile[]} files
 * @returns {Pack}
 */
export function sortPack(files) {
	/** @type {Pack} */
	const pack = { images: [], targets: [], faces: [], settings: {}, skipped: [] };
	for (const f of files) {
		const parts = f.name.split('/').filter(Boolean);
		const base = parts[parts.length - 1];
		if (parts.some((p) => p === '__MACOSX') || base.startsWith('.')) continue;
		if (fold(base) === 'paket.json' || fold(base) === 'pack.json') {
			try { pack.settings = JSON.parse(new TextDecoder().decode(f.bytes)) || {}; } catch { throw new Error('paket.json okunamadı.'); }
			continue;
		}
		const folder = parts.length > 1 ? fold(parts[parts.length - 2]) : '';
		const box = /** @type {('images' | 'targets' | 'faces')[]} */ (Object.keys(FOLDERS)).find((k) => FOLDERS[k].includes(folder));
		if (!box) { pack.skipped.push(f.name); continue; }
		if (!PICTURE.test(base)) { pack.skipped.push(f.name); continue; }
		pack[box].push({ name: base, bytes: f.bytes });
	}
	for (const k of /** @type {('images' | 'targets' | 'faces')[]} */ (Object.keys(FOLDERS))) pack[k].sort(byName);
	return pack;
}
