/**
 * The requests typed before, brought back with the up arrow while the box is empty. Kept in
 * this browser only (meme.js saves them), the newest last.
 */

export const PAST_MAX = 20;
const LONGEST = 1000;

/**
 * What was saved, as a list; [] when it is missing or not one.
 * @param {string | null} saved
 * @returns {string[]}
 */
export function readPast(saved) {
	try {
		const list = JSON.parse(saved || '[]');
		return Array.isArray(list) ? list.filter((x) => typeof x === 'string' && x).slice(-PAST_MAX) : [];
	} catch (e) {
		return [];
	}
}

/**
 * The list with `text` as its newest; one said before moves there instead of standing twice.
 * @param {string[]} list
 * @param {string} text
 * @returns {string[]}
 */
export function withPast(list, text) {
	const said = text.trim();
	if (!said || said.length > LONGEST) return list;
	return [...list.filter((x) => x !== said), said].slice(-PAST_MAX);
}

/**
 * What an arrow puts in the box, and where in the list that is; null when the arrow is the
 * box's own (words typed or changed there are never replaced).
 * @param {string[]} list
 * @param {number} at where the box is now; list.length: at nothing recalled
 * @param {string} shown what the box holds
 * @param {boolean} up
 * @returns {{ at: number, text: string } | null}
 */
export function stepPast(list, at, shown, up) {
	const recalled = at < list.length && shown === list[at];
	if (shown && !recalled) return null;
	const from = recalled ? at : list.length;
	const next = from + (up ? -1 : 1);
	if (next < 0 || next > list.length) return null;
	return { at: next, text: list[next] || '' };
}
