// The web reference the user picked (see meme.js `reference`): what of it may go to the brain,
// which picture files it may take, and a picture link in what the user wrote. No network here.

export const REFERENCE_TYPES = ['image/png', 'image/jpeg', 'image/webp'];
export const MAX_REFERENCE_BYTES = 10 * 1024 * 1024;
export const REFERENCE_SIDE = 512;

/** Why `file` ({ type, size }) can't be a reference picture, in Turkish; null when it can. */
export function referenceFileProblem(file) {
	if (!file || !REFERENCE_TYPES.includes(String(file.type || '').toLowerCase())) return 'Yalnızca PNG, JPEG ya da WebP görsel eklenebilir.';
	if (!(file.size > 0)) return 'Dosya boş.';
	if (file.size > MAX_REFERENCE_BYTES) return 'Görsel en fazla 10 MB olabilir.';
	return null;
}

/** What of the reference goes to the brain: its words only (title, link, search, summary),
 * never its picture (which stays in this page's memory). Null without one. */
export function referenceForBrain(reference) {
	if (!reference || typeof reference !== 'object') return null;
	const text = (v, n) => (typeof v === 'string' ? v : '').slice(0, n);
	const out = { title: text(reference.title, 100), uri: text(reference.uri, 500) };
	if (!out.title || !out.uri.startsWith('https://')) return null;
	const query = text(reference.query, 200);
	const summary = text(reference.summary, 400);
	if (query) out.query = query;
	if (summary) out.summary = summary;
	return out;
}

/** "Bu bağlantıdaki görseli referans al https://…": the https link in it when the user asks
 * for it as a reference; else null. Only a link written by the user, and only https. */
export function referenceLink(text, folded) {
	if (!/referans/.test(folded)) return null;
	const found = String(text).match(/https:\/\/[^\s<>"'”“]+/);
	return found ? found[0].replace(/[.,;:!?)\]]+$/, '') : null;
}
