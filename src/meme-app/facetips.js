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

// The backend's own limits (faceswap.py), in eye distances (faceswap.turn: the nose tip's
// distance from the middle of the eyes; negative is to the picture's left).
export const FRONT = 0.15; // turned less than this, a face looks at the camera (HEAD_FRONT)
export const SWAP_TURN_GAP = 0.5; // a face swap redraws the hair as its photo shows it (HAIR_TURN_GAP)
export const HEAD_TURN_GAP = 0.3; // a carried face or head sits a neck this differently turned badly (HEAD_TURN_GAP)

/**
 * @param {number} turn
 * @returns {string}
 */
function facing(turn) {
	return turn <= -FRONT ? 'resmin soluna bakan' : turn >= FRONT ? 'resmin sağına bakan' : 'önden bakan';
}

/**
 * The same as a verb: "resmin soluna bakıyor".
 * @param {number} turn
 * @returns {string}
 */
function looks(turn) {
	return facing(turn).replace(/bakan$/, 'bakıyor');
}

/**
 * Before a swap: whether the face photo's face (the biggest, as the swap takes it) is turned
 * the other way from the face it replaces, or turned much more or less, measured from the face
 * points of both photos (/api/look; no model). Then the words that say so and which way a
 * better face photo would look; [] when they look alike enough, null when it cannot be told
 * (a photo or a face's turn not measured, or every face at once). Nothing is guessed.
 * @param {any} faceLook the face photo's look
 * @param {any} photoLook the edited photo's look
 * @param {{ mode?: string, person?: string | null, everyone?: boolean }} [how]
 * @returns {string[] | null}
 */
export function poseTips(faceLook, photoLook, how = {}) {
	const { mode = 'swap', person = null, everyone = false } = how;
	if (everyone) return null;
	/** @param {any} look @returns {any[]} */
	const facesOf = (look) => (look && typeof look === 'object' && Array.isArray(look.faces)
		? look.faces.filter((/** @type {any} */ f) => f && typeof f === 'object') : []);
	/** @param {any[]} faces */
	const biggest = (faces) => faces.reduce((a, f) => ((Number.isFinite(f.size) ? f.size : 0) > (Number.isFinite(a.size) ? a.size : 0) ? f : a), faces[0]);
	const sources = facesOf(faceLook);
	const targets = facesOf(photoLook);
	if (!sources.length || !targets.length) return null;
	const target = person ? targets.find((f) => f.place === person) : biggest(targets);
	const src = biggest(sources);
	if (!target || !Number.isFinite(target.turn) || !Number.isFinite(src.turn)) return null;
	const a = src.turn;
	const b = target.turn;
	const opposite = Math.min(Math.abs(a), Math.abs(b)) >= FRONT && a * b < 0;
	const gap = mode === 'swap' ? SWAP_TURN_GAP : HEAD_TURN_GAP;
	if (!opposite && Math.abs(a - b) < gap) return [];
	const what = mode === 'head' ? 'Kafa' : 'Yüz';
	const why = mode === 'swap'
		? 'saç ve yüzün yanı onun fotoğrafındaki gibi çizildiği için sonuç yamuk durabilir'
		: (mode === 'head' ? 'kafa' : 'yüz') + ' olduğu gibi taşındığı için yeni yerine yamuk oturabilir';
	const said = opposite
		? what + ' fotoğrafındaki yüz ' + looks(a) + ', düzenlenen fotoğraftaki öbür yöne bakıyor'
		: what + ' fotoğrafındaki yüz ' + looks(a) + ', düzenlenen fotoğraftaki ' + looks(b) + '; dönüklükleri çok farklı';
	return [said + '. ' + why[0].toUpperCase() + why.slice(1) + '. Daha iyi sonuç için ' + facing(b) + ' bir fotoğraf seç.'];
}
