/**
 * "Diğerlerine de uygula": the last request run again on each other photo, one at a time.
 * Which photos those are, whether a request can be run so, and how it went, in words.
 */

/**
 * The photos the request goes on: every photo but the one just edited (now its result), the
 * face photo and the other photos of that person, in the order added.
 * @template T
 * @param {T[]} photos
 * @param {{ current: T | null, face: T | null, moreFaces: T[] }} kept
 * @returns {T[]}
 */
export function batchTargets(photos, kept) {
	return photos.filter((p) => p !== kept.current && p !== kept.face && !kept.moreFaces.includes(p));
}

/**
 * Whether the last request can simply be asked again on another photo: one request the words
 * or a toolbox choice made, not a plan (its steps were approved for one photo) nor a new picture.
 * @param {{ planned?: unknown, tool?: { tool?: string } | null } | null} run
 * @returns {boolean}
 */
export function repeatable(run) {
	return !!run && !run.planned && !(run.tool && run.tool.tool === 'create');
}

/**
 * The words under a finished (or stopped) batch.
 * @param {{ total: number, done: number, failed: number, stopped: boolean }} r
 * @returns {string}
 */
export function batchSummary(r) {
	const parts = [r.done + ' bitti'];
	if (r.failed) parts.push(r.failed + ' olmadı');
	const left = r.total - r.done - r.failed;
	if (r.stopped && left > 0) parts.push(left + ' yapılmadı (durduruldu)');
	return 'Toplu iş: ' + parts.join(', ') + '.';
}
