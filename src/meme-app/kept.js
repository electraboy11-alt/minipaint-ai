/**
 * Saving a tool or a recipe (backend /api/tools, /api/recipes) without replacing one of the
 * same name unasked: the backend answers 409 and the user chooses to update that one or keep
 * both; and what a kept one is, in a few Turkish words.
 */

const OWNERS = { project: 'uygulamanın kendi', user_saved: 'senin kaydettiğin' };
const SOURCES = {
	original_project: 'uygulamanın kodu',
	generated_local: 'bu bilgisayarda üretildi',
	third_party_verified: 'başkasının kodu (lisansı doğrulandı)',
};
const TESTS = { untested: 'test edilmedi', unit_tested: 'birim testli', benchmarked: 'ölçüldü' };

/**
 * "sürüm 2 · senin kaydettiğin · bu bilgisayarda üretildi · test edilmedi"; only known values.
 * @param {any} item a kept tool or recipe as the backend sent it
 * @returns {string}
 */
export function aboutWords(item) {
	if (!item || typeof item !== 'object') return '';
	const parts = [];
	if (Number.isInteger(item.version) && item.version >= 1) parts.push('sürüm ' + item.version);
	/** @type {[string, Record<string, string>][]} */
	const names = [['owner', OWNERS], ['source', SOURCES], ['test_status', TESTS]];
	for (const [key, words] of names) {
		if (Object.hasOwn(words, item[key])) parts.push(words[item[key]]);
	}
	if (item.source === 'third_party_verified' && typeof item.license_name === 'string') parts.push('lisans: ' + item.license_name.slice(0, 60));
	return parts.join(' · ');
}

/**
 * POSTs `body` to `url`; when a kept one has that name (409), asks `choose(detail)` ->
 * 'update' | 'new' | null and sends it again with that mode. Resolves to the backend's answer,
 * or null when the user chose neither; rejects with the backend's words otherwise.
 * @param {string} url
 * @param {Record<string, unknown>} body
 * @param {(detail: any) => Promise<string | null> | string | null} choose
 * @param {typeof fetch} [fetcher]
 * @returns {Promise<any>}
 */
export async function keep(url, body, choose, fetcher = fetch) {
	const post = (/** @type {Record<string, unknown>} */ data) => fetcher(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
	let r = await post(body);
	let j = await r.json().catch(() => null);
	if (r.status === 409) {
		const mode = await choose((j && j.detail) || {});
		if (mode !== 'update' && mode !== 'new') return null;
		r = await post({ ...body, mode });
		j = await r.json().catch(() => null);
	}
	if (!r.ok) {
		const detail = j && j.detail;
		throw new Error(typeof detail === 'string' ? detail : detail && detail.message ? detail.message : 'HTTP ' + r.status);
	}
	return j;
}
