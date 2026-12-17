// The web reference the user picked (see meme.js `reference`): what of it may go to the brain,
// which picture files it may take, and a picture link in what the user wrote. No network here.

export const REFERENCE_TYPES = ['image/png', 'image/jpeg', 'image/webp'];
export const MAX_REFERENCE_BYTES = 10 * 1024 * 1024;
export const REFERENCE_SIDE = 512;

/**
 * @typedef {{ aspect: string, bar_top: string, bar_bottom: string, caption: string, panels: string,
 *   colours: string[], light: string, saturation: string, warmth: string }} Layout
 * @typedef {{ title: string, uri: string, query?: string, summary?: string, layout?: Layout, look?: object }} BrainReference
 * @typedef {{ source_title: string, source_url: string, aspect_ratio: string, layout: string,
 *   caption_position: string, palette: string[], preserve: string[], changes: string[],
 *   adapt_from_reference: string[], steps: string[] }} Recipe
 */

/**
 * Why `file` ({ type, size }) can't be a reference picture, in Turkish; null when it can.
 * @param {{ type?: string, size?: number } | null | undefined} file
 * @returns {string | null}
 */
export function referenceFileProblem(file) {
	if (!file || !REFERENCE_TYPES.includes(String(file.type || '').toLowerCase())) return 'Yalnızca PNG, JPEG ya da WebP görsel eklenebilir.';
	const size = Number(file.size);
	if (!(size > 0)) return 'Dosya boş.';
	if (size > MAX_REFERENCE_BYTES) return 'Görsel en fazla 10 MB olabilir.';
	return null;
}

/** What of the reference goes to the brain: its words only (title, link, search, summary),
 * never its picture (which stays in this page's memory). Null without one.
 * @param {any} reference the picked reference, not trusted to have any shape
 * @returns {BrainReference | null}
 */
export function referenceForBrain(reference) {
	if (!reference || typeof reference !== 'object') return null;
	const text = (/** @type {unknown} */ v, /** @type {number} */ n) => (typeof v === 'string' ? v : '').slice(0, n);
	/** @type {BrainReference} */
	const out = { title: text(reference.title, 100), uri: text(reference.uri, 500) };
	if (!out.title || !out.uri.startsWith('https://')) return null;
	const query = text(reference.query, 200);
	const summary = text(reference.summary, 400);
	if (query) out.query = query;
	if (summary) out.summary = summary;
	// Measured here from its picture (layoutOf, /api/look): labels and numbers, not the picture.
	if (reference.layout && typeof reference.layout === 'object') out.layout = { ...reference.layout };
	if (reference.look && typeof reference.look === 'object') out.look = reference.look;
	return out;
}

/** "Bu bağlantıdaki görseli referans al https://…": the https link in it when the user asks
 * for it as a reference; else null. Only a link written by the user, and only https.
 * @param {string} text what the user wrote
 * @param {string} folded the same, folded (lower case, no Turkish letters)
 * @returns {string | null}
 */
export function referenceLink(text, folded) {
	if (!/referans/.test(folded)) return null;
	const found = String(text).match(/https:\/\/[^\s<>"'”“]+/);
	return found ? found[0].replace(/[.,;:!?)\]]+$/, '') : null;
}

// Stage 3: what the reference picture is like, measured here from its pixels (never sent):
// its shape, plain bars above or below, where a classic caption seems to be (white letters with
// a black outline; a guess, nothing is read), two panels, and its colours and mood. Only these
// labels go to the brain. Rules of thumb: they can be wrong (a white sky looks like a bar).

export const LAYOUT_SIDE = 160;
/** @type {[string, number][]} */
const ASPECTS = [['1:1', 1], ['4:5', 0.8], ['3:4', 0.75], ['2:3', 2 / 3], ['9:16', 9 / 16], ['16:9', 16 / 9], ['4:3', 4 / 3], ['3:2', 1.5]];
const WHITE = 225;
const BLACK = 35;

/**
 * @param {number} ratio width / height
 * @returns {string}
 */
function nearestAspect(ratio) {
	let best = 'other';
	let gap = 0.06;
	for (const [name, r] of ASPECTS) {
		const d = Math.abs(Math.log(ratio / r));
		if (d < gap) { best = name; gap = d; }
	}
	return best;
}

/**
 * A colour's Turkish name (one of a few).
 * @param {number} r
 * @param {number} g
 * @param {number} b
 * @returns {string}
 */
export function colourName(r, g, b) {
	const max = Math.max(r, g, b);
	const min = Math.min(r, g, b);
	const v = max / 255;
	const s = max ? (max - min) / max : 0;
	if (v < 0.2) return 'siyah';
	if (s < 0.18) return v > 0.85 ? 'beyaz' : 'gri';
	let h = 0;
	if (max === r) h = ((g - b) / (max - min)) % 6;
	else if (max === g) h = (b - r) / (max - min) + 2;
	else h = (r - g) / (max - min) + 4;
	h = (h * 60 + 360) % 360;
	if (h < 15 || h >= 340) return v < 0.55 ? 'kahverengi' : 'kırmızı';
	if (h < 45) return v < 0.6 ? 'kahverengi' : 'turuncu';
	if (h < 70) return 'sarı';
	if (h < 165) return 'yeşil';
	if (h < 255) return 'mavi';
	if (h < 290) return 'mor';
	return 'pembe';
}

/**
 * The labels of a picture ({ data: RGBA bytes, width, height }, best at most LAYOUT_SIDE wide).
 * @param {{ data: ArrayLike<number>, width: number, height: number }} picture
 * @returns {Layout}
 */
export function layoutOf({ data, width, height }) {
	const at = (/** @type {number} */ x, /** @type {number} */ y) => 4 * (y * width + x);
	/** @type {{ white: number, black: number }[]} */
	const rows = [];
	for (let y = 0; y < height; y++) {
		let white = 0;
		let black = 0;
		for (let x = 0; x < width; x++) {
			const i = at(x, y);
			if (data[i] > WHITE && data[i + 1] > WHITE && data[i + 2] > WHITE) white++;
			else if (data[i] < BLACK && data[i + 1] < BLACK && data[i + 2] < BLACK) black++;
		}
		rows.push({ white: white / width, black: black / width });
	}
	const bar = (/** @type {number[]} */ order) => {
		for (const kind of /** @type {('white' | 'black')[]} */ (['white', 'black'])) {
			let n = 0;
			for (const y of order) { if (rows[y][kind] >= 0.97) n++; else break; }
			if (n >= Math.max(2, height * 0.06)) return { kind, rows: n };
		}
		return { kind: 'none', rows: 0 };
	};
	const down = [...Array(height).keys()];
	const top = bar(down);
	const bottom = bar(down.slice().reverse());
	// A classic caption: in the top or bottom fifth (past a bar), many white pixels right beside
	// black ones (letters with an outline), on most of the band's width.
	const letters = (/** @type {number} */ from, /** @type {number} */ to) => {
		let pairs = 0;
		let seen = 0;
		const columns = new Set();
		for (let y = from; y < to; y++) {
			for (let x = 0; x + 1 < width; x++) {
				const a = at(x, y);
				const b = at(x + 1, y);
				const aw = data[a] > WHITE && data[a + 1] > WHITE && data[a + 2] > WHITE;
				const ab = data[a] < BLACK && data[a + 1] < BLACK && data[a + 2] < BLACK;
				const bw = data[b] > WHITE && data[b + 1] > WHITE && data[b + 2] > WHITE;
				const bb = data[b] < BLACK && data[b + 1] < BLACK && data[b + 2] < BLACK;
				if ((aw && bb) || (ab && bw)) { pairs++; columns.add(Math.floor((x / width) * 10)); }
				seen++;
			}
		}
		return seen > 0 && pairs / seen > 0.01 && columns.size >= 4;
	};
	const band = Math.max(2, Math.round(height * 0.2));
	const topText = letters(top.rows, Math.min(height, top.rows + band));
	const bottomText = letters(Math.max(0, height - bottom.rows - band), height - bottom.rows);
	// Two panels: one straight edge across the whole picture near its middle.
	const differ = (/** @type {number} */ i, /** @type {number} */ j) => Math.abs(data[i] - data[j]) + Math.abs(data[i + 1] - data[j + 1]) + Math.abs(data[i + 2] - data[j + 2]) > 90;
	const seam = (/** @type {number} */ length, /** @type {number} */ across, /** @type {(c: number, k: number) => boolean} */ pair) => {
		for (let c = Math.floor(length * 0.3); c <= Math.ceil(length * 0.7); c++) {
			if (c < 2 || c + 2 >= length) continue;
			let edge = 0;
			for (let k = 0; k < across; k++) if (pair(c, k)) edge++;
			if (edge / across >= 0.9) return true;
		}
		return false;
	};
	const side = seam(width, height, (x, y) => differ(at(x - 2, y), at(x + 2, y)));
	const stacked = !side && seam(height, width, (y, x) => differ(at(x, y - 2), at(x, y + 2)));
	// Colours and mood, from the picture itself (not its bars).
	/** @type {Map<string, number>} */
	const counts = new Map();
	let light = 0;
	let saturation = 0;
	let warmth = 0;
	let n = 0;
	for (let y = top.rows; y < height - bottom.rows; y++) {
		for (let x = 0; x < width; x++) {
			const i = at(x, y);
			const [r, g, b] = [data[i], data[i + 1], data[i + 2]];
			const name = colourName(r, g, b);
			counts.set(name, (counts.get(name) || 0) + 1);
			const max = Math.max(r, g, b);
			light += 0.299 * r + 0.587 * g + 0.114 * b;
			saturation += max ? (max - Math.min(r, g, b)) / max : 0;
			warmth += r - b;
			n++;
		}
	}
	n = Math.max(1, n);
	const colours = [...counts.entries()].filter(([, c]) => c / n >= 0.08).sort((p, q) => q[1] - p[1] || (p[0] < q[0] ? -1 : 1))
		.slice(0, 3).map(([name]) => name);
	return {
		aspect: nearestAspect(width / height),
		bar_top: top.kind, bar_bottom: bottom.kind,
		caption: topText && bottomText ? 'top_bottom' : topText ? 'top' : bottomText ? 'bottom' : 'none',
		panels: side ? 'side_by_side' : stacked ? 'stacked' : 'single',
		colours,
		light: light / n < 85 ? 'dark' : light / n > 170 ? 'bright' : 'normal',
		saturation: saturation / n < 0.2 ? 'muted' : saturation / n > 0.45 ? 'vivid' : 'normal',
		warmth: warmth / n > 15 ? 'warm' : warmth / n < -15 ? 'cold' : 'neutral',
	};
}

/** @type {Record<string, Record<string, string>>} */
const WORDS = {
	caption: { top: 'yazı üstte', bottom: 'yazı altta', top_bottom: 'yazı üstte ve altta', none: 'klasik yazı görünmüyor' },
	panels: { side_by_side: 'iki panel yan yana', stacked: 'iki panel üst üste', single: 'tek kare' },
	light: { dark: 'karanlık', bright: 'aydınlık', normal: '' },
	saturation: { muted: 'soluk', vivid: 'canlı', normal: '' },
	warmth: { warm: 'sıcak', cold: 'soğuk', neutral: '' },
	bar: { white: 'beyaz bant', black: 'siyah bant', none: '' },
};

/**
 * The labels in a few Turkish words, for the user (the brain gets them from brain.py).
 * @param {Layout | null | undefined} layout
 * @returns {string}
 */
export function layoutWords(layout) {
	if (!layout) return '';
	const parts = ['oran ' + (layout.aspect === 'other' ? 'standart dışı' : layout.aspect),
		WORDS.caption[layout.caption] + ' (tahmin)', WORDS.panels[layout.panels]];
	if (WORDS.bar[layout.bar_top]) parts.push('üstte ' + WORDS.bar[layout.bar_top]);
	if (WORDS.bar[layout.bar_bottom]) parts.push('altta ' + WORDS.bar[layout.bar_bottom]);
	if (layout.colours && layout.colours.length) parts.push('renkler: ' + layout.colours.join(', '));
	const mood = [WORDS.light[layout.light], WORDS.saturation[layout.saturation], WORDS.warmth[layout.warmth]].filter(Boolean);
	if (mood.length) parts.push(mood.join(', '));
	return parts.filter(Boolean).join(' · ');
}

/** What a step of the plan takes from the reference (ReferenceRecipe adapt_from_reference). */
/** @type {Record<string, string>} */
const ADAPTS = { ratio: 'crop', caption: 'caption_layout', combine: 'composition', border: 'composition', effect: 'color_mood' };
/** What a step changes of the user's own looks, so it is no longer kept (the user asked for it). */
/** @type {Record<string, string[]>} */
const CHANGES = { hair: ['hair_identity', 'hair_color', 'hair_curl_pattern'] };
const PRESERVE = ['face_identity', 'hair_identity', 'hair_color', 'hair_curl_pattern'];
/** @type {Record<string, string>} */
const KEPT_WORDS = { face_identity: 'yüzün (kimliğin)', hair_identity: 'saç modelin', hair_color: 'saç rengin', hair_curl_pattern: 'saçının dalgası, buklesi' };
/** @type {Record<string, string>} */
const ADAPT_WORDS = { crop: 'oran ve kırpma', caption_layout: 'yazının yeri', composition: 'düzen (panel, çerçeve)', color_mood: 'renk havası' };

/**
 * The plan made after a reference, as a recipe for the user to look at before it runs: the
 * reference's source and measured layout, what the plan takes from it (by its steps), and what
 * of the user stays. The reference's own face and hair are never taken: a hair step changes the
 * user's hair only because the user asked for it, and is said so.
 * @param {any} reference the picked reference
 * @param {unknown} steps the plan's steps ({ tool })
 * @returns {Recipe}
 */
export function referenceRecipe(reference, steps) {
	const tools = (Array.isArray(steps) ? steps : []).map((/** @type {any} */ s) => (s && typeof s.tool === 'string' ? s.tool : '')).filter(Boolean);
	const changed = new Set(tools.flatMap((t) => CHANGES[t] || []));
	const layout = reference && reference.layout && typeof reference.layout === 'object' ? reference.layout : {};
	return {
		source_title: reference && typeof reference.title === 'string' ? reference.title.slice(0, 100) : '',
		source_url: reference && typeof reference.uri === 'string' && reference.uri.startsWith('https://') ? reference.uri.slice(0, 500) : '',
		aspect_ratio: layout.aspect || '',
		layout: layout.panels || '',
		caption_position: layout.caption || '',
		palette: Array.isArray(layout.colours) ? layout.colours.slice(0, 3) : [],
		preserve: PRESERVE.filter((k) => !changed.has(k)),
		changes: PRESERVE.filter((k) => changed.has(k)),
		adapt_from_reference: [...new Set(tools.map((t) => ADAPTS[t]).filter(Boolean))],
		steps: tools,
	};
}

/**
 * The recipe in a few Turkish lines, for the card above "Uygula".
 * @param {Recipe} recipe
 * @returns {string[]}
 */
export function recipeLines(recipe) {
	const lines = [];
	if (recipe.source_title) lines.push('Kaynak: ' + recipe.source_title + (recipe.source_url ? ' (' + recipe.source_url + ')' : ''));
	lines.push('Referanstan alınan: ' + (recipe.adapt_from_reference.map((a) => ADAPT_WORDS[a]).join(', ')
		|| 'hiçbir şey (bu plandaki adımlar referansın düzenini kullanmıyor)'));
	if (recipe.preserve.length) lines.push('Korunan: ' + recipe.preserve.map((k) => KEPT_WORDS[k]).join(', '));
	if (recipe.changes.length) lines.push('Değişen (senin isteğinle, referanstan değil): ' + recipe.changes.map((k) => KEPT_WORDS[k]).join(', '));
	lines.push('Referanstaki kişilerin yüzü ve saçı sana konmaz.');
	return lines;
}
