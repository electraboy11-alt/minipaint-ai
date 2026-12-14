/**
 * What the face photo's measurements (local /api/look) say before a face swap starts: no face
 * found, or the face too small to give the swap enough detail (the same limit as the backend's
 * faceswap.SMALL_FACE, which says it again after the swap).
 */

export const SMALL_FACE = 90; // px tall, as faceswap.SMALL_FACE

/**
 * @typedef {{ none: boolean, small: boolean, pixels: number, lines: string[] }} FaceTips
 */

/**
 * { none, small, pixels, lines } from the face photo's look; null when it was not measured.
 * @param {any} look the backend's answer, not trusted to have any shape
 * @returns {FaceTips | null}
 */
export function faceTips(look) {
	if (!look || typeof look !== 'object' || !Array.isArray(look.faces)) return null;
	const height = Number.isFinite(look.height) ? look.height : 0;
	const sizes = look.faces.filter((/** @type {any} */ f) => f && Number.isFinite(f.size)).map((/** @type {{ size: number }} */ f) => f.size);
	if (!look.faces.length) {
		return { none: true, small: false, pixels: 0, lines: ['Yüz fotoğrafında yüz bulamadım; yüzün net ve önden göründüğü bir fotoğraf daha iyi olur.'] };
	}
	if (!sizes.length) return { none: false, small: false, pixels: 0, lines: [] }; // found, not measured
	const pixels = Math.round(Math.max(...sizes) * height);
	const small = height > 0 && pixels < SMALL_FACE;
	const lines = [];
	if (small) {
		lines.push('Yüz fotoğrafındaki yüz küçük (yaklaşık ' + pixels + ' piksel yüksekliğinde); sonuç bulanık olabilir. '
			+ 'Yüzün daha yakından çekildiği bir fotoğraf daha iyi sonuç verir.');
	}
	return { none: false, small, pixels, lines };
}
