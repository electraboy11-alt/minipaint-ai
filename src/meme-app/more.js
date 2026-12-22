/**
 * The toolbox's long groups (DESIGN.md): at most KEEP choices show, the rest behind
 * "Daha fazla (n)". A single hidden choice is not worth a button: then all show.
 */

export const KEEP = 8;

/**
 * How many of `total` choices show while the group is folded.
 * @param {number} total
 * @param {number} [keep]
 * @returns {number}
 */
export function shownWhenFolded(total, keep = KEEP) {
	return total > keep + 1 ? keep : total;
}

/**
 * The fold button's words.
 * @param {number} hidden how many choices are behind it
 * @param {boolean} open
 * @returns {string}
 */
export function foldLabel(hidden, open) {
	return open ? 'Daha az' : 'Daha fazla (' + hidden + ')';
}
