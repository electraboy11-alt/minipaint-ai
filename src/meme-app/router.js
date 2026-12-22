/*
 * Picks the tool for a message about a photo, so each kind of request gets the treatment that
 * suits it instead of one model doing everything:
 *
 *   caption     'üstüne "GÜÇ BENDE" yaz'   text drawn with a real font (no AI)
 *   background  'arka planı uzay yap'      everything but the person is repainted
 *   clothes     'takım elbise giydir'      the body below the face is repainted, strongly
 *   hair        'sarı saç yap'             the hair above the face
 *   expression  'uykulu yap', 'şaşkın yap'  the face's expression (the person kept; see EXPRESSIONS)
 *   face        'güneş gözlüğü tak'        the face, a little (identity kept)
 *   body        'kaslı yap'                bare skin and outline below the face; clothes keep their print
 *   swap        'yüzümü koy', 'face swap'  another photo's face put on the person (asks for that photo)
 *   sharpen     'netleştir', 'hd yap'      the whole photo redrawn sharper by a super-resolution network
 *   effect      'vhs yap', 'eski gazete'   a fixed look for the whole photo (backend effects.py, no AI)
 *   border      'çerçeve ekle'             a frame; ratio 'hikaye boyutu yap': an Instagram shape
 *   combine     'önceki haliyle yan yana'  the photo before the last change and this one, together
 *   fix         'düzelt', 'rötuş yap'      the body, lightly: crooked or melted parts straightened
 *   edit        'kış yap', anything else   the whole picture, by the instruction editor
 *
 * The rules are word lists, Turkish (with or without Turkish letters) and English; the order
 * matters ("arka planı uzay yap" is about the background, not a character). Character modes
 * (Büyücü, Mogger King, ...) are matched by name before this.
 */

/**
 * A tool picked for a request: { tool, label, ...its arguments } (area, strength, prompt, who, ...).
 * @typedef {{ tool: string, label?: string, [key: string]: any }} Tool
 */

/**
 * Lower case by Turkish rules, Turkish letters folded to plain ones: "Kaslı" -> "kasli".
 * @param {string} text
 * @returns {string}
 */
export function fold(text) {
	let t;
	try { t = text.toLocaleLowerCase('tr'); } catch (e) { t = text.toLowerCase(); }
	return t.replace(/[çğıöşü]/g, (c) => (/** @type {Record<string, string>} */ ({ ç: 'c', ğ: 'g', ı: 'i', ö: 'o', ş: 's', ü: 'u' }))[c]).replace(/i̇/g, 'i');
}

// Words the rules hang on, mistyped ("yüznü", "sağdakne"): a word that is one letter off
// (missing, extra or wrong) at its start from one of these is read as it. Only long words, and
// not a word that is already one of them with an ending ("sağdakini" stays): short ones like
// "sol" or "yüz" would turn other words into them. Real words one letter off are kept (KEEP).
const STEMS = ['yuzunu', 'yuzune', 'yuzumu', 'suratini', 'suratina', 'suratimi', 'kafasini', 'kafasina', 'kafami',
	'soldaki', 'sagdaki', 'ortadaki', 'degistir', 'yerlestir', 'yapistir', 'netlestir', 'yakisikli'];
const KEEP = /^(yuzum(le)?$|yuzunde|yuzunden|yuzume|yuzde|kafes|kafam|degisti|degisik)/;

/**
 * @param {string} a
 * @param {string} b
 * @returns {number}
 */
function distance(a, b) {
	let row = Array.from({ length: b.length + 1 }, (_, j) => j);
	for (let i = 1; i <= a.length; i++) {
		const next = [i];
		for (let j = 1; j <= b.length; j++) next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
		row = next;
	}
	return row[b.length];
}

/**
 * @param {string} word
 * @returns {string}
 */
function mended(word) {
	if (word.length < 5 || KEEP.test(word) || STEMS.some((s) => word.startsWith(s))) return word;
	for (const stem of STEMS) {
		// The shortest start that is one letter off: its ending is kept ("sağdakne" -> "sağdakine").
		for (let n = stem.length - 1; n <= Math.min(word.length, stem.length + 1); n++) {
			if (distance(word.slice(0, n), stem) <= 1) return stem + word.slice(n);
		}
	}
	return word;
}

/**
 * fold(text) with the mistyped words the rules hang on put right (see STEMS).
 * @param {string} text
 * @returns {string}
 */
export function heard(text) {
	let t = fold(text)
		.replace(/\bsagdan\s+birinci\b/g, 'sagdaki')
		.replace(/\bsoldan\s+birinci\b/g, 'soldaki')
		// "Soldan 2. kişi" is one ordinal, not both "left" and "second".
		.replace(/\bsoldan\s+(?=(?:ikinci|ucuncu|dorduncu|besinci|altinci|yedinci|sekizinci|dokuzuncu|onuncu|[2-9]\.|10\.))/g, '');
	return t.replace(/[a-z]+/g, mended);
}

// Turkish negation is grammatical, not another action keyword. Split clauses only when at
// least one is negative, remove those clauses and keep the positive ones in their order.
const NEGATIVE_SPLIT = /\s+(?:sonra|ardından|sonrasında|ayrıca|ve|hem|ama|fakat|ancak)\s+|\s+(?=sakın\s)|[,;]/iu;
const NEGATIVE_END = /(?:yapma|yapmayin|etme|etmeyin|ekleme|eklemeyin|silme|silmeyin|kaldirma|kaldirmayin|degistirme|degistirmeyin|koyma|koymayin|giydirme|giydirmeyin|netlestirme|netlestirmeyin|boyama|boyamayin|uzatma|uzatmayin|kisaltma|kisaltmayin|yazma|yazmayin|cizme|cizmeyin|dokunma|dokunmayin|elleme|ellemeyin|bozma|bozmayin|geri alma|geri almayin)(?:\s+(?:lutfen|tamam|abi|kanka))*\s*[.!?]*\s*$/;

// Two commands run together without a comma or "ama" ("yüzümü koy saçına dokunma", "arka planı
// bozma kaslı yap"): a comma put between them, so each is read on its own.
const LEFT_ALONE = 'dokunma|elleme|bozma|değiştirme|degistirme|(?:aynı|aynen|sabit)\\s+kalsın';
const ALONE_THEN = new RegExp('((?:^|\\s)(?:' + LEFT_ALONE + '))\\s+(?!(?:lütfen|tamam|abi|kanka|reis|sakın|yeter)(?:\\s|$))(?=\\p{L})', 'giu');
const THEN_ALONE = new RegExp('((?:^|\\s)(?:koy|yap|ekle|tak|giydir|uyarla|yerleştir|yapıştır|netleştir|boya|güldür|sil))\\s+(?=\\p{L}+(?:\\s+\\p{L}+)?\\s+(?:' + LEFT_ALONE + ')(?:\\s|[.!]|$))', 'giu');

/**
 * @param {string} text
 * @returns {string}
 */
function apart(text) {
	return captionRequest(text) || QUOTED.test(text) ? text : text.replace(ALONE_THEN, '$1, ').replace(THEN_ALONE, '$1, ');
}

// "Kaslı yapmaktan vazgeç" (not "vazgeçme": that asks to go on).
const GIVE_UP = /[a-z]{2,}m[ae]kt[ae]n\s+vazgec(?!me)/;
// "Ne kaslı yap ne de yazı ekle": both refused, whatever the verb looks like.
const NEITHER = /\bne\s+(?!zaman\b).+?\sne\s+(?:de\s+)?.*\b(?:yap|ekle|sil|degistir|koy|giydir|yaz|ciz|boya|kaldir|uzat|kisalt|netlestir)\s*[.!]*\s*$/;
// "Sakın" as it is spelled: without its dot it is "don't", with it "sakin" is "calm" ("sakin bir arka plan").
const DONT = /(?:^|\s)sakın(?=\s|$)/u;
const QUOTED_PART = /["“”«»][^"“”«»]+["“”«»]/g;

/**
 * @param {string} clause
 * @returns {boolean}
 */
function negativeClause(clause) {
	if (captionRequest(clause)) return false;  // "üstüne yapma yaz": words to write, not a command
	const t = fold(clause).trim();
	return /(?:istemiyorum|istemiyoruz|istemezsen)/.test(t) || NEGATIVE_END.test(t) || GIVE_UP.test(t) || NEITHER.test(t)
		|| DONT.test(clause.toLocaleLowerCase('tr'));
}

// "1,2 yüz değiştir", "1 ve 2. yüzü değiştir", "soldaki ve sağdaki yüzü değiştir": two people
// named together. Written as "1. ile 2. yüzü", so the comma or "ve" is not a second command.
const NAMED = '(10|[1-9]|birinci|ilk|ikinci|üçüncü|ucuncu|dördüncü|dorduncu|beşinci|besinci|soldaki|ortadaki|sağdaki|sagdaki)';
const PAIR_SAID = new RegExp('(?<![\\p{L}\\d.,])' + NAMED + '\\.?\\p{L}*(?:\\s*[,&/-]\\s*|\\s+(?:ve|ile)\\s+|\\s+)' + NAMED
	+ '\\.?(\\p{L}*\\s+(?:(?:kişi|kisi|adam|kadın|kadin)\\p{L}*\\s+)?(?!(?:y[uü]z[uü]|surat[iı]|kafa)m)(?:y[uü]z|surat|kafa)\\p{L}*\\s+(?:yer\\s+)?(?:değiş|degis|takas))', 'giu');

/** @param {string} text */
function pairedUp(text) {
	const place = (/** @type {string} */ p) => (/^\d/.test(p) ? p + '.' : p);
	return text.replace(PAIR_SAID, (whole, a, b, rest) => (a.toLocaleLowerCase('tr') === b.toLocaleLowerCase('tr') ? whole : place(a) + ' ile ' + place(b) + rest));
}

/**
 * The positive part of a command; noop when every clause asks us not to do something.
 * @param {unknown} text
 * @returns {{ text: string, noop: boolean, negated: boolean }}
 */
function positiveCommand(text) {
	let original = String(text || '').trim();
	if (!original) return { text: '', noop: false, negated: false };
	if (captionRequest(original)) return { text: original, noop: false, negated: false };
	original = pairedUp(original);
	// Quoted words stay whole ('üstüne "yapma ve git" yaz'), and so does "ne ..., ne ...".
	/** @type {string[]} */
	const quoted = [];
	const parts = apart(original)
		.replace(QUOTED_PART, (part) => '\u0001' + (quoted.push(part) - 1) + '\u0002')
		.replace(/((?:^|\s)ne\s[^,;]*),\s*(?=ne\s)/giu, '$1 ')
		.split(NEGATIVE_SPLIT)
		.map((part) => part.trim().replace(/\u0001(\d+)\u0002/g, (_, i) => quoted[Number(i)]))
		.filter(Boolean);
	if (!parts.some(negativeClause)) return { text: original, noop: false, negated: false };
	const kept = parts.filter((part) => !negativeClause(part));
	return { text: kept.join(' sonra '), noop: kept.length === 0, negated: true };
}

/**
 * fold/typo repair after removing negated clauses.
 * @param {unknown} text
 * @returns {string}
 */
function commandText(text) {
	return heard(positiveCommand(text).text);
}

const has = (/** @type {string[]} */ words) => new RegExp('(^|[^a-z])(' + words.join('|') + ')', 'i');

const BACKGROUND = has(['arka ?plan', 'arkada', 'arkasi', 'arkasina', 'arkaya', 'background', 'backdrop', 'mekan', 'ortam']);
const CLOTHES = has(['tisort', 't-shirt', 'tshirt', 'gomlek', 'ceket', 'kazak', 'elbise', 'takim', 'kiyafet', 'giydir', 'giysi', 'hoodie', 'forma', 'mont', 'palto', 'kostum', 'shirt', 'suit', 'jacket', 'dress', 'outfit', 'wearing']);
const HAIR = has(['sac', 'kel\\b', 'percem', 'hair', 'bald', 'kafasina sapka', 'sapka']);
// "Saçım kalsın", "saç değişmesin", "saçına dokunma", "saçı aynı kalsın", "saçımı koru"
// (read in the whole message: "ama saçı değiştirme" is a negated clause, dropped from the rest).
const KEEP_HAIR = /(^|[^a-z])sac[a-z]*( [a-z]+)? (kalsin|degismesin|dokunma|degistirme|korunsun|koru)([^a-z]|$)/;
// Cleaning the hair's rough edge (hairfix): nothing new drawn, so not a hair change.
const HAIR_FIX = /(^|[^a-z])sac[a-z]*( [a-z]+)? (duzelt|temizle|toparla)|(^|[^a-z])sac[a-z]* (kenar|puruz)/;
const FACE_THING = has(['gozlu', 'sakal', 'biyi', 'makyaj', 'kupe', 'glasses', 'sunglasses', 'beard', 'mustache', 'makeup']);
const FACE_LOOK = has(['yakisikli', 'guzel', 'cekici', 'genc', 'yasli', 'handsome', 'beautiful', 'younger', 'older', 'jawline', 'cene']);
// A new expression of the same face (backend local_ai.EXPRESSIONS), the first match wins:
// "kahkaha" before "gülen", "şok" before "şaşkın", "ağlayan" before "üzgün".
/** @type {[string, string, RegExp][]} */
export const EXPRESSIONS = [
	['laughing', 'kahkaha atan', has(['kahkaha', 'gulmekten', 'katila katila', 'laugh'])],
	['happy', 'gülen', has(['gulen', 'gulumse', 'guldur', 'gulsun', 'mutlu', 'sevincli', 'smil', 'happy'])],
	['shocked', 'şok olmuş', has(['sok ol', 'soke', 'dumur', 'agzi acik', 'shock'])],
	['surprised', 'şaşkın', has(['saskin', 'sasir', 'hayret', 'surpris'])],
	['crying', 'ağlayan', has(['aglayan', 'aglat', 'agliyor', 'aglasin', 'gozyas', 'cry'])],
	['sad', 'üzgün', has(['uzgun', 'mutsuz', 'huzunlu', 'surat as', 'sad\\b'])],
	['sleepy', 'uykulu', has(['uykulu', 'uykusu', 'uyukl', 'esni', 'mahmur', 'yorgun', 'sleepy', 'tired'])],
	['angry', 'sinirli', has(['sinirli', 'sinirlen', 'kizgin', 'kizmis', 'ofkeli', 'hirsli', 'angry', 'mad\\b'])],
	['scared', 'korkmuş', has(['korkmus', 'korkan', 'korkut', 'korkak', 'dehset', 'scared', 'afraid', 'terrified'])],
	['disgusted', 'iğrenmiş', has(['igren', 'tiksin', 'disgust'])],
	['bored', 'sıkılmış', has(['sikilmis', 'sikkin', 'bikkin', 'bored'])],
	['winking', 'göz kırpan', has(['goz kirp', 'wink'])],
	['smug', 'kendini beğenmiş', has(['kendini begenmis', 'sirit', 'smug', 'smirk'])],
	['confused', 'kafası karışmış', has(['kafasi karis', 'anlamamis', 'anlamaz', 'confused', 'puzzled'])],
];
const BODY = has(['gogus', 'chest', 'kasl', 'kas\\b', 'fit\\b', 'zayif', 'sisman', 'gobek', 'karin', 'omuz', 'pazu', 'gobeg', 'vucu[td]', 'kilo (?:al|ver)', 'dovme', 'muscular', 'muscle', 'abs\\b', 'biceps', 'shoulder', 'tattoo', 'slim', 'fat\\b']);
// A muscles change: the chest gets its own step after the arms (see meme.js chestRequest).
const MUSCLES = has(['gogus', 'chest', 'pec', 'vucut (?:yap|gelistir)', 'vucud[a-z]* gelistir', 'kasl', 'kas\\b', 'fit\\b', 'pazu', 'muscular', 'muscle', 'abs\\b', 'biceps']);
const SWAP = has(['surat ?degis', 'suratini', 'suratimi', 'suratlari', 'yuz ?degis', 'yuzleri ?degis', 'yuzunu ?degis', 'yuzumu', '(?:yuzum|kafam|suratim) (?:yap|olsun)', 'yuzunu koy', 'yuzunu yapistir', 'yuzu uyarla', 'yuz(?:e|une) benimki', 'yuzu oldugu gibi', 'kafasini koy', 'kafami koy', 'yuz ?takas', 'kafa ?degis', 'kafa ?takas', 'kafami', 'kafasini', 'sacimla birlikte', 'head ?swap', 'face ?swap', 'swap (the )?face']);
// "X'in yüzünü/suratını ... koy/yapıştır/yerleştir": a face put somewhere.
const PUT_FACE = /(yuzunu|yuzumu|yuzu|suratini|suratimi|surati|kafasini|kafami|kafayi|basini|basimi|kellesini|kellemi)[^!?]*(koy|yapistir|yerlestir|gecir|tak|degistir|aktar)|\bput (the |his |her |my )?\S* ?(face|head)/;
// "2. yüzü benimkiyle değiştir", "soldakinin yüzünü benim yüzüm yap": mine goes on the one named.
const MINE = /(^|[^a-z])((benimki|kendiminki)(yle| ile)|yuzum(le| ile)|(suratim|kafam)(la| ile))( [a-z0-9.]+){0,4} (degis|takas)|(yuz|surat|kafa)[a-z]* (benim )?(yuzum|suratim|kafam) (yap|olsun)/;
// "2. yüzü değiştir": the one named is changed; whose face it gets is not said.
const JUST_CHANGE = /(^|[^a-z])(yuzu|yuzunu|surati|suratini|kafayi|kafasini) degis/;
// Which photo is which, by its place in the order they were added (shown left to right).
/** @type {[number, string][]} */
const PLACES = [
	[1, '(soldaki|sol taraf|soldan|ilk|birinci|1\\.|left|first)'],
	[2, '(sagdaki|sag taraf|sagdan|ikinci|sonraki|2\\.|right|second)'],
	[3, '(ucuncu|3\\.|third)'], [4, '(dorduncu|4\\.|fourth)'], [5, '(besinci|5\\.|fifth)'],
	[6, '(altinci|6\\.|sixth)'], [7, '(yedinci|7\\.|seventh)'], [8, '(sekizinci|8\\.|eighth)'],
	[9, '(dokuzuncu|9\\.|ninth)'], [10, '(onuncu|10\\.|tenth)'],
	[-1, '(sonuncu|son foto|en son|last)'],
];
const SOURCE = /(yuzu|suratini|suratimi|surati|kafasini|kafami|kafayi|basini|basimi|kellesini|kellemi|face|head)/;
// Where a face goes, in Turkish: the place, or a word just after it, in the dative ("-a/-e":
// "sağdakine", "sağdaki adamın suratına", "ikinci fotoğrafa", "yüze"). Not the locative
// ("fotoğrafta"), the instrumental ("saçıyla") or a little word ("de", "ne").
const DATIVE = /(a|e)$/;
const NOT_DATIVE = /(da|de|ta|te|la|le|ca|ce|ga|ge)$/;
const LITTLE = new Set(['de', 'da', 'ne', 'ile', 've', 'bu', 'su', 'o', 'bir', 'ya', 'ama', 'iste', 'hele', 'gibi', 'sana', 'bana', 'ona']);
const isDative = (/** @type {string} */ word) => DATIVE.test(word) && !NOT_DATIVE.test(word) && !LITTLE.has(word) && word.length > 2;

/** The named place (of `named`, sorted by .at) that a face goes on, by the dative: the place
 * word itself or one of the 3 words after it, before the next place; null when none.
 * @template {{ at: number }} T
 * @param {string} t
 * @param {T[]} named
 * @returns {T | null}
 */
function dativeTarget(t, named) {
	for (let i = 0; i < named.length; i++) {
		const end = i + 1 < named.length ? named[i + 1].at : t.length;
		const words = t.slice(named[i].at, end).match(/[a-z0-9]+/g) || [];
		if (words.slice(0, 4).some(isDative)) return named[i];
	}
	return null;
}

/** { from, to }: the photo (1 = the first added) whose face is wanted, by "soldaki adamın
 * suratını ..." (the place named last before the face word), and the other place named, the
 * photo to put it on; null where the text does not say. `count`: how many photos there are
 * ("sonuncu" is the last). Null when no face word.
 * @param {string} text
 * @param {number} [count]
 * @returns {{ from: number | null, to: number | null } | null}
 */
export function faceFrom(text, count = 2) {
	const t = commandText(text);
	const pair = PAIR.test(t);
	const at = pair ? t.length : t.search(SOURCE);
	if (at < 0 || MINE.test(t)) return null;
	/** @type {{ n: number, at: number }[]} */
	const named = [];
	for (const [n, words] of PLACES) {
		for (const m of t.matchAll(new RegExp('(^|[^a-z0-9])' + words, 'g'))) named.push({ n: n < 0 ? count : n, at: m.index ?? 0 });
	}
	named.sort((a, b) => a.at - b.at);
	// "soldaki adamı sağdaki adamın suratına koy": the place in the dative is where it goes.
	const goes = dativeTarget(t, named);
	if (goes) {
		const source = named.find((x) => x.n !== goes.n);
		return { from: source ? source.n : null, to: goes.n };
	}
	const before = named.filter((x) => x.at < at);
	const from = before.length ? before[before.length - 1].n : null;
	const other = named.find((x) => x.n !== from);
	return { from, to: other ? other.n : null };
}

/** @type {Record<string, string>} */
const PERSON_OF = { left: 'soldakinin', middle: 'ortadakinin', right: 'sağdakinin' };
/** @type {Record<string, string>} */
const PERSON_TO = { left: 'soldakine', middle: 'ortadakine', right: 'sağdakine' };
const personOf = (/** @type {string | null | undefined} */ p) => PERSON_OF[p || ''] || (p ? p + '. kişinin' : '');
export const personTo = (/** @type {string | null | undefined} */ p) => PERSON_TO[p || ''] || (p ? p + '. kişiye' : '');

/** What a face swap is about to do, in words, so a wrong direction shows before it runs.
 * swap: { mode, samePhoto, both, everyone, sourcePerson, person }; faceN and editN: the
 * numbers (1 = the first added) of the face's photo and of the photo edited; count: photos.
 * @param {{ mode?: string, samePhoto?: boolean, both?: boolean, everyone?: boolean, sourcePerson?: string | null, person?: string | null }} swap
 * @param {number} faceN
 * @param {number} editN
 * @param {number} count
 * @returns {string}
 */
export function swapSays(swap, faceN, editN, count) {
	const what = swap.mode === 'head' ? 'kafası' : 'yüzü';
	if (swap.samePhoto) {
		if (swap.both) return 'bu fotoğraftaki iki kişinin ' + (swap.mode === 'head' ? 'kafaları' : 'yüzleri') + ' yer değiştiriyor';
		return 'bu fotoğrafta ' + (personOf(swap.sourcePerson) || 'bir kişinin') + ' ' + what + ' ' + (personTo(swap.person) || 'diğer kişiye') + ' konuyor';
	}
	const side = (/** @type {number} */ n) => (count === 2 ? (n === 1 ? ' (soldaki)' : ' (sağdaki)') : '');
	const where = swap.everyone || swap.person ? 'fotoğrafta' : 'fotoğraftaki';
	const whom = swap.everyone ? 'herkese' : personTo(swap.person) || 'kişiye';
	return faceN + '. fotoğraftaki' + side(faceN) + ' kişinin ' + what + ' ' + editN + '. ' + where + side(editN) + ' ' + whom + ' konuyor';
}

// "herkesin" / "tüm yüzler": every face in the photo, not only the biggest.
// "olduğu gibi koy": the other face itself, not its identity drawn into this one.
const PASTE = has(['oldugu gibi', 'komple', 'aynen', 'yapistir', 'as it is', 'paste']);
// "kafamı koy", "başımı koy", "kellemi koy", "saçımla birlikte": the whole head, hair and face
// (not "başına şapka": the dative is a hat, see HAIR).
const HEAD = has(['kafa', 'basimi', 'basini', 'kelle', 'sacimla', 'sac dahil', 'saciyla', 'head ?swap', 'with (my )?hair']);
const EVERYONE = has(['herkes', 'hepsi', 'tum yuz', 'butun yuz', 'every', 'all faces']);
const SHARPEN = has(['netlestir', 'keskinlestir', 'net yap', 'daha net', 'netlik', 'hd yap', 'hd\\b', '4k\\b', 'kaliteli yap', 'kalite(?:yi|sini)? (?:artt?ir|yukselt)', 'bulanikli(?:k|gi|gini) (?:gider|kaldir|al\\b|duzelt|sil|temizle)', 'cozunurluk', 'cozunurlug', 'upscale', 'sharpen', 'sharper', 'enhance']);
const FIX = has(['duzelt', 'rotus', 'gercekci', 'dogal yap', 'fix', 'retouch']);
// Fixed looks for the whole photo (backend effects.LOOKS): [key, Turkish name, words].
/** @type {[string, string, RegExp][]} */
export const EFFECTS = [
	['deep_fried', 'kızarmış meme', has(['deep ?fr(?:ied|y)', 'kizart', 'kizarmis', 'yanmis meme'])],
	['vhs', 'VHS kaset', has(['vhs', 'video ?kaset', 'eski video', 'kaset gibi'])],
	['glitch', 'bozuk görüntü', has(['glitch', 'bozuk goruntu', 'goruntu boz', 'parazit'])],
	['newspaper', 'eski gazete', has(['gazete', 'newspaper'])],
	['old_photo', 'eski fotoğraf', has(['eski fotograf', 'eski foto', 'nostalji', 'sepya', 'sepia', 'vintage', 'eski zaman'])],
	['pixel_art', 'piksel sanat', has(['piksel', 'pixel', '8 ?bit'])],
	['noir', 'siyah beyaz', has(['siyah ?beyaz', 'black and white', 'noir'])],
	['comic', 'çizgi roman', has(['cizgi roman', 'karikatur', 'comic'])],
	['mirror', 'ayna', has(['aynala', 'yansit', 'ters cevir', 'mirror', 'flip'])],
];
const BORDER = has(['cerceve', 'border', 'frame']);
/** @type {[string, RegExp][]} */
const RATIO_WORDS = [
	['9:16', has(['9:16', 'hikaye', 'story', 'reels', 'dikey'])],
	['4:5', has(['4:5', 'gonderi', 'instagram post', 'post boyut'])],
	['16:9', has(['16:9', 'yatay', 'youtube'])],
	['1:1', has(['1:1', 'kare yap', 'kare boyut', 'kare olsun', 'square'])],
];
const SHAPE = has(['boyut', 'oran', 'kare yap', 'kare olsun', '9:16', '4:5', '16:9', '1:1', 'format', 'size', 'ratio', 'square']);
const TOGETHER = has(['yan yana', 'alt alta', 'onceki hali(?!ne)', 'eski hali(?!ne)', 'side by side']);
/** strength 1-10 of a fixed look, by "biraz" (3) and "çok" (9). */
const effectStrength = (/** @type {string | undefined} */ level) => (/** @type {Record<string, number>} */ ({ less: 3, more: 9 }))[level || ''] || 6;

const QUOTED = /["“”«»]([^"“”«»]+)["“”«»]/;
const WRITE = has(['yaz', 'ekle', 'write', 'caption']);
const BOTTOM = has(['alt', 'alta', 'altina', 'asagi', 'bottom']);
// "Yazıyı sil, yerine X yaz": the brain does both (a caption after the erase).
const WRITE_NEW = has(['yerine', 'yaz\\b', 'yazsana', 'yazar misin']);

// "Üstteki yazıyı sil": the caption taken off (backend erase.py); "sil" over a painted part
// takes that part away (see wantsErase). "Kaldır" and "temizle" mean it only with the text.
const ERASE = has(['sil\\b', 'silin', 'silse', 'siler', 'silebilir', 'silip', 'yok et', 'temizle', 'kaldir', 'remove', 'erase', 'delete', 'get rid']);
const ERASE_ALONE = has(['sil\\b', 'silin', 'silse', 'siler', 'silebilir', 'silip', 'yok et', 'remove', 'erase', 'delete', 'get rid']);
const TEXT = has(['yazi', 'text', 'caption', 'harfler']);
const TOP = has(['ust', 'yukari', 'top']);
/** @returns {Tool} */
const erased = (/** @type {string} */ where) => ({ tool: 'erase', where, label: (/** @type {Record<string, string>} */ ({ top: 'Üstteki yazı siliniyor', bottom: 'Alttaki yazı siliniyor' }))[where] || 'Yazılar siliniyor' });

/**
 * Whether `text` asks for a painted part to be taken away ("bunu sil", "kaldır şunu" does not).
 * @param {string} text
 * @returns {boolean}
 */
export function wantsErase(text) {
	const command = positiveCommand(text);
	return !command.noop && ERASE_ALONE.test(commandText(command.text));
}

const PHOTO = ', photorealistic, natural lighting, sharp focus';
// People in one photo, by where they stand: "soldaki", "ortadaki", "sağdaki", "2. kişi".
/** @type {[string, string][]} */
const PEOPLE = [
	['left', '(soldaki|solda|sol taraf|soldan|left)'],
	['middle', '(ortadaki|ortada|orta|middle|center)'],
	['right', '(sagdaki|sagda|sag taraf|sagdan|right)'],
	['1', '(ilk|birinci|1\\.|first)'], ['2', '(ikinci|2\\.|second)'], ['3', '(ucuncu|3\\.|third)'],
	['4', '(dorduncu|4\\.)'], ['5', '(besinci|5\\.)'], ['6', '(altinci|6\\.)'], ['7', '(yedinci|7\\.)'],
	['8', '(sekizinci|8\\.)'], ['9', '(dokuzuncu|9\\.)'], ['10', '(onuncu|10\\.)'],
];

/**
 * @param {string} t
 * @returns {{ p: string, at: number }[]}
 */
function placesIn(t) {
	/** @type {{ p: string, at: number }[]} */
	const named = [];
	for (const [p, words] of PEOPLE) {
		for (const m of t.matchAll(new RegExp('(^|[^a-z0-9])' + words, 'g'))) named.push({ p, at: m.index ?? 0 });
	}
	return named.sort((a, b) => a.at - b.at);
}

/** { from, to, who } for the people in one photo: from, the person whose face is taken (the
 * place named last before the face word); to, the other place named, the face it goes on;
 * who, the first place named (whose body or face is changed). Two named together trade faces. Each 'left', 'middle', 'right'
 * or '1'..'10' (counted from the left), null where the text does not say.
 * @param {string} text
 * @returns {{ from: string | null, to: string | null, who: string | null }}
 */
export function people(text) {
	const t = commandText(text);
	const named = placesIn(t);
	if (PAIR.test(t) && named.length > 1) return { from: named[0].p, to: named[1].p, who: named[0].p };
	const at = t.search(SOURCE);
	if (named.length && (MINE.test(t) || (named.length === 1 && named[0].at < at && JUST_CHANGE.test(t)))) {
		return { from: null, to: named[0].p, who: named[0].p };
	}
	const goes = dativeTarget(t, named);
	if (goes) {
		const source = named.find((x) => x.p !== goes.p);
		return { from: source ? source.p : null, to: goes.p, who: named.length ? named[0].p : null };
	}
	const before = at < 0 ? [] : named.filter((x) => x.at < at);
	const from = before.length ? before[before.length - 1].p : null;
	// "benim yüzümü ortadakine koy": only the place it goes on is named.
	const other = named.find((x) => x.p !== from && (from || x.at > at));
	return { from, to: other ? other.p : null, who: named.length ? named[0].p : null };
}

// "Yüzlerini değiştir", "yer değiştirsinler": two people in one photo trade faces.
const BOTH = has(['yuzlerini ?(degis|takas)', 'yuzleri ?(degis|takas)', 'kafalarini ?degis', 'yer ?degis', 'swap (their )?faces', 'face ?swap them']);
// Two people named together ("1. ile 2. yüzü değiştir", see pairedUp), or "iki yüzü değiştir".
const PAIR = / ile [a-z0-9.]+( (?:kisi|adam|kadin)[a-z]*)? (yuz|surat|kafa)(?!u?m)[a-z]* (yer )?(degis|takas)/;
const TWO = /(^|[^a-z])iki(sinin)?( (?:kisi|adam|kadin)[a-z]*)? (yuz|surat|kafa)(?!u?m)[a-z]* (yer )?(degis|takas)/;
// "biraz", "hafif": a smaller change; "çok", "aşırı": a bigger one.
const LESS = has(['biraz', 'birazcik', 'hafif', 'hafifce', 'azicik', 'az\\b', 'cok az', 'a little', 'slightly', 'a bit']);
const MORE = has(['cok\\b', 'cok fazla', 'fazla\\b', 'asiri', 'iyice', 'daha da', 'epey', 'baya', 'very', 'extremely', 'much more']);
// Said on its own: take the last change back, or make it again (another try).
const UNDO = /^\W*(?:(?:olmadi|begenmedim|yok|hayir|bunu|sunu|son yaptigini|az oncekini)\W+){0,2}(geri al(?:sana|ir misin|abilir misin)?|geri don|geriye al|eski hal|oncekine don|(?:bir\s+)?(?:eski|onceki) haline (?:getir|don|dondur)|iptal|undo)\b/;
const REPEAT = /^\W*(aynisi(?:ni)?(?:\s+(?:yap|olsun|lutfen))*\W*$|bir (?:tane|versiyon|kere|kez) daha|bir daha|bi daha|tekrar|yeniden|farkli yap|baska turlu|baska (bir )?(versiyon|tane|deneme|sonuc)|again|one more|try again|retry)\b/;

// Said on its own after a change: the same change again, lighter or stronger ("daha hafif",
// "bir daha ama daha güçlü"). "daha az kaslı yap" names its change and is not this.
const ADJUST = /^\W*(?:(?:bunu|sunu|onu)\s+)?(?:(?:bir daha|bi daha|tekrar|yeniden)\W+(?:ama\s+|fakat\s+)?)?(?:biraz\s+|bir tik\s+|azicik\s+)?daha\s+(hafif|hafifce|az|yumusak|sade|dogal|guclu|fazla|cok|belirgin|abartili|sert)\b(?:\s+(?:olsun|yap|dene|degistir|degissin|lutfen))*\W*$/;
// "Biraz daha": the last change once more, the way it was last changed (lighter or stronger).
const SAME_WAY = /^\W*(?:(?:bunu|sunu|onu)\s+)?(?:biraz|bir tik|azicik)\s+daha(?:\s+(?:olsun|yap|dene|degistir|degissin|lutfen))*\W*$/;
// "Vazgeç", "boş ver" on its own: nothing is done (taking a change back is "geri al").
const NEVER_MIND = /^\W*(?:vazgec(?:tim|iyorum)?|bos\s?ver|gerek yok|bosver(?:dim)?)(?:\s+(?:lutfen|tamam|abi|kanka|reis))*\W*$/;
// How the last change came out, or only the direction: "çok abartmışsın", "fazla olmuş, azalt";
// "az olmuş", "biraz daha abart".
const TOO_MUCH = /^\W*(?=[a-z])(?:(?:(?:cok|fazla|asiri|biraz)\s+)*(?:abart(?:mis|ti)[a-z]*|abartili (?:oldu|olmus))|(?:(?:cok|asiri)\s+)?fazla (?:oldu|olmus)|(?:cok|asiri) (?:oldu|olmus))?\W*(?:(?:biraz|daha)\s+)*(?:azalt|hafiflet)?\W*$/;
const TOO_LITTLE = /^\W*(?=[a-z])(?:(?:cok\s+)?az (?:oldu|olmus))?\W*(?:(?:biraz|daha da|daha)\s+)*(?:abart|artt?ir|guclendir)?\W*$/;
// Words about the result, not a request: praise, thanks, "kalsın", or that it did not turn out.
// Read as a request they changed the face ("çok güzel olmuş") or the whole photo.
const FILLER = '(?:\\W+(?:reis|kanka|abi|panpa|hocam|ya|be|valla|bence|cok|eline saglik|ellerine saglik|tesekkurler|sagol))*\\W*$';
const PRAISE = new RegExp('^\\W*(?:(?:cok|baya|bu|boyle|simdi)\\s+)*(?:(?:guzel|iyi|super|harika|efsane|mukemmel|muq|mis gibi)(?:\\s+(?:oldu|olmus|is|boyle))?|bayildim|begendim|sagol|sag ol|saol|eyvallah|tesekkur[a-z]*(?: eder[a-z]*)?|eline saglik|ellerine saglik|kalsin(?: boyle)?)' + FILLER);
const BAD = new RegExp('^\\W*(?:bunu\\s+)?(?:begenmedim|(?:hic\\s+)?(?:olmadi|olmamis)|(?:cok\\s+)?(?:kotu|berbat|sacma)(?:\\s+(?:oldu|olmus))?)' + FILLER);
const SAVE = /^\W*(?:bunu\s+|fotografi\s+)?(?:kaydet|indir)(?:sene|ir misin)?\W*$/;
const LIGHTER_WORDS = ['hafif', 'hafifce', 'az', 'yumusak', 'sade', 'dogal'];
// "Korumayı bırak": what was kept (keepsIn) may change again.
const UNKEEP = /^\W*(?:(?:korumayi|korumalari|korunanlari)\s+(?:birak|kaldir|kapat|sil|iptal)|artik\s+koruma\b|her sey degisebilir)/;

/**
 * strength made smaller by "biraz" and bigger by "çok" in t (never past 0.95).
 * @param {string} t
 * @param {number} strength
 * @returns {number}
 */
function strengthFor(t, strength) {
	if (LESS.test(t) && !/cok az/.test(t) && MORE.test(t)) return strength;
	if (LESS.test(t)) return Math.round(strength * 0.7 * 100) / 100;
	if (MORE.test(t)) return Math.min(0.95, Math.round(strength * 1.2 * 100) / 100);
	return strength;
}

/**
 * @param {string} t
 * @returns {'less' | 'more' | ''}
 */
function levelFor(t) {
	if (/cok az/.test(t) || (LESS.test(t) && !MORE.test(t))) return 'less';
	if (MORE.test(t) && !LESS.test(t)) return 'more';
	return '';
}

// What the model is told, in English words it knows (the user's own words follow).
/** @type {[RegExp, string][]} */
const STYLE = [
	[has(['kasl', 'kas\\b', 'vucut yap', 'vucu[td][a-z]* gelistir', 'iri\\b', 'bodybuilder', 'pazu', 'muscular', 'muscle', 'biceps']), 'muscular man, bodybuilder physique, broad shoulders, big arms, '],
	[has(['fit\\b', 'sportif', 'atletik', 'athletic']), 'fit athletic man, toned body, lean muscles, '],
	[has(['zayif', 'ince\\b', 'kilo ver', 'gobe[gk][a-z]* (?:erit|kucult|yok et)', 'slim']), 'slim man, slender body, lean, '],
	[has(['yakisikli', 'havali', 'model gibi', 'handsome']), 'handsome man, sharp jawline, clear skin, well groomed, '],
];

/**
 * @param {string} t
 * @param {string} text
 * @returns {string}
 */
function styled(t, text) {
	const hit = STYLE.find(([words]) => words.test(t));
	return (hit ? hit[1] : '') + text;
}

/**
 * A caption with or without quotes: "üstüne Merhaba yaz", "alta yaz: GÜÇ".
 * @param {string} text
 * @returns {Tool | null}
 */
function captionRequest(text) {
	const t = heard(text);
	const quoted = text.match(QUOTED);
	if (quoted && WRITE.test(t)) {
		const words = quoted[1].trim();
		return { tool: 'caption', caption: BOTTOM.test(t) ? ' | ' + words : words, label: 'Yazı ekleniyor' };
	}
	// Multiple actions are handled by localPlan/the brain, not silently reduced to a caption.
	if (/\b(?:sonra|ardından|sonrasında|ayrıca|ve|hem)\b/i.test(text)) return null;
	const verb = '(?:yaz|yazsana|yazar\\s+mısın|yazabilir\\s+misin)';
	// Without quotes the place is needed ("üstüne Merhaba yaz"): "komik bir şey yaz" asks for an
	// idea, not for those words.
	// "Ekle" is a caption only in capitals: "üstüne ceket ekle" is clothes.
	let m = text.match(/^\s*(üstüne|üste|üst|altına|alta|alt)\s+([^\p{Ll}]*\p{Lu}{2}[^\p{Ll}]*?)\s+ekle\s*[.!?]?\s*$/u);
	if (!m) m = text.match(new RegExp('^\\s*(üstüne|üste|üst|altına|alta|alt|yukarıya|aşağıya)\\s+(.+?)\\s+' + verb + '\\s*[.!?]?\\s*$', 'iu'));
	if (!m) m = text.match(/^\s*(üstüne|üste|üst|altına|alta|alt|yukarıya|aşağıya)\s+yaz\s*[:\-]?\s+(.+?)\s*$/iu);
	if (!m) m = text.match(/^\s*(yaz)\s*[:\-]\s+(.+?)\s*$/iu);
	if (!m) return null;
	const where = m[1] === 'yaz' ? '' : fold(m[1] || '');
	const words = m[2].trim();
	if (!words || /^(ustune|uste|ust|altina|alta|alt|yukariya|asagiya)$/.test(fold(words))) return null;
	const bottom = /^(alt|altina|asagi)/.test(where);
	return { tool: 'caption', caption: bottom ? ' | ' + words : words, label: 'Yazı ekleniyor' };
}

const NO_WORDS = /^\W*(?:ustune|uste|ust|altina|alta|alt|yukariya|asagiya)(?:\s+(?:bir\s+)?yazi)?\s+(?:yaz|ekle|yazsana|eklesene|yazar\s+misin|ekler\s+misin)\W*$/;
const FROM_RIGHT = /sağdan\s+(?:ikinci|üçüncü|dördüncü|beşinci|altıncı|yedinci|sekizinci|dokuzuncu|onuncu|\d+\.?)/iu;
const THE_OTHER = /(?<!\p{L})(?:diğeri(?:ni)?|öbürü(?:nü)?|onunki(?:ni)?|onu da)(?!\p{L})/iu;

/**
 * What must not be guessed: a caption without its words, a person the text does not pin down.
 * { question, draft, select }: draft is what the box is filled with again, select the part of
 * it to type over, so the answer is a whole request. several: one step of more, whose words
 * the brain may find instead when it is on.
 * @param {string} text
 * @returns {Tool | null}
 */
function clarifyRequest(text) {
	const label = 'Soruluyor';
	const parts = text.split(COMMAND_SPLIT).flatMap((part) => part.split(/[,;]/)).map((part) => part.trim());
	const empty = parts.find((part) => NO_WORDS.test(heard(part)));
	if (empty) {
		const at = text.lastIndexOf(empty);
		const place = empty.split(/\s+/)[0];
		const draft = text.slice(0, at) + place + ' "" yaz' + text.slice(at + empty.length);
		const inside = at + place.length + 2;
		return { tool: 'clarify', about: 'words', several: parts.length > 1, label, draft, select: [inside, inside],
			question: 'Hangi yazıyı ekleyeyim? Aşağıda tırnakların arasına yazıp gönder.' };
	}
	const spoken = heard(text);
	if (MINE.test(spoken) && new Set(placesIn(spoken).map((x) => x.p)).size > 1) {
		return { tool: 'clarify', about: 'person', label, draft: text, select: [0, text.length],
			question: 'Yüzünü bir seferde tek kişiye koyabiliyorum. Tek kişiyi yaz (ör. “2. yüzü benimkiyle değiştir”) ya da hepsi için “yüzümü herkese koy” de.' };
	}
	const right = FROM_RIGHT.exec(text);
	if (right) {
		return { tool: 'clarify', about: 'person', label, draft: text, select: [right.index, right.index + right[0].length],
			question: 'Kişileri soldan sayıyorum. Seçili yere soldan kaçıncı olduğunu yaz (ör. “soldan 2.”) ve gönder.' };
	}
	const other = THE_OTHER.exec(text);
	if (other) {
		return { tool: 'clarify', about: 'person', label, draft: text, select: [other.index, other.index + other[0].length],
			question: 'Kimi kastettiğini anlamadım. Seçili yere kişiyi yaz (ör. “soldakini”, “ortadakini”, “sağdakini”) ve gönder.' };
	}
	return null;
}

// The words of a face swap command itself ("yüzümü saçımla birlikte soldakine koy"): what is
// left after them is what the user wants the result to look like (visualIn).
const SWAP_WORD = new RegExp('^(?:' + [
	'(?:yuz|surat|kafa|kafam|kafas)[a-z]*', 'sac(?:im|in|i|imiz)?(?:la|yla|ile)', 'sac', 'birlikte', 'dahil', 'beraber',
	'koy(?:ar|sana|abilir|un|alim|sun)?', 'yapistir[a-z]*', 'yerlestir[a-z]*', 'gecir[a-z]*', 'tak', 'takar', 'degis[a-z]*',
	'aktar[a-z]*', 'uyarla[a-z]*', 'takas', 'oldugu', 'gibi', 'komple', 'aynen', 'herkes[a-z]*', 'hepsi[a-z]*', 'tum',
	'butun', 'iki', 'ikisinin', 'benimki[a-z]*', 'kendiminki[a-z]*', '(?:sol|sag|orta)(?:dak[a-z]*|da|a)?', '(?:birinci|ikinci|ucuncu|dorduncu|besinci|ilk|son)[a-z]*', '[0-9]+',
	'kisi[a-z]*', 'adam[a-z]*', 'kadin[a-z]*', 'fotograf[a-z]*', 'foto[a-z]*', 'resim[a-z]*', 'bu', 'su', 'o', 'bunu', 'sunu',
	'onu', 'buna', 'suna', 'ona', 'bundaki', 'sundaki', 'ondaki', 'benim', 'senin', 'onun', 'bana', 'buraya', 'oraya', 'uzerine',
	'ustune', 'yerine', 'lutfen', 'kanka', 'abi', 'reis', 'bir', 'de', 'da', 've', 'ile', 'sonra', 'hem', 'olarak', 'misin',
	'yap', 'yapar', 'yapsana', 'face', 'head', 'swap', 'put', 'my', 'his', 'her', 'the', 'on', 'with', 'hair', 'please',
].join('|') + ')$');
const VISUAL_MAX = 200;

/** What `text`, a face swap command, wants the result to look like, in the user's own words
 * ("yüzümü koy, doğal cilt dokusu olsun" -> "doğal cilt dokusu"): the command's own words
 * (whose face, where, with the hair) taken out; '' when nothing else is said.
 * @param {string} text
 * @returns {string}
 */
export function visualIn(text) {
	const words = positiveCommand(text).text.split(/\s+/).filter(Boolean);
	const kept = words.filter((w) => {
		const bare = heard(w).replace(/[^a-z0-9]/g, '');
		return bare && !SWAP_WORD.test(bare);
	});
	const said = kept.join(' ')
		.replace(/[\s,;.!?:]+$/u, '').replace(/^[\s,;.!?:]+/u, '')
		.replace(/\s+(?:olsun|olsunlar|yap|yapın|görünsün)$/iu, '').trim();
	// Only real words: "lütfen!" or a lone letter is not an instruction.
	if (!/\p{L}{3}/u.test(said)) return '';
	return said.slice(0, VISUAL_MAX);
}

/**
 * The tool for `text` about a photo: { tool, area, strength, label, prompt } or, for a caption,
 * { tool: 'caption', caption: 'top | bottom', label }. `edit` means the whole picture.
 * @param {string} text
 * @returns {Tool}
 */
export function route(text) {
	const whole = heard(String(text || ''));
	const command = positiveCommand(text);
	if (command.noop) return { tool: 'noop', label: 'Olumsuz komut: fotoğrafta bir değişiklik yapılmadı' };
	text = command.text;
	// "Güzel ama daha doğal olsun": the request is what comes after the "ama".
	const but = /^(.+?)\s+(?:ama|fakat|ancak)\s+(.+)$/iu.exec(text);
	if (but && (PRAISE.test(heard(but[1])) || BAD.test(heard(but[1])))) text = but[2];
	const t = heard(text);
	if (PRAISE.test(t)) return { tool: 'noop', label: 'Eyvallah, olduğu gibi kaldı.' };
	if (BAD.test(t)) return { tool: 'noop', label: 'Fotoğrafa dokunmadım. “geri al” eski hâline döndürür, “bir daha” yeniden dener, “daha hafif” azaltır.' };
	if (SAVE.test(t)) return { tool: 'noop', label: 'Sonucun altındaki “İndir” düğmesi fotoğrafı bilgisayarına kaydeder.' };
	if (TOO_MUCH.test(t)) return { tool: 'adjust', way: 'less', label: 'Son değişiklik daha hafif yapılıyor' };
	if (TOO_LITTLE.test(t)) return { tool: 'adjust', way: 'more', label: 'Son değişiklik daha güçlü yapılıyor' };
	if (NEVER_MIND.test(t)) return { tool: 'noop', label: 'Tamam, bir şey yapmadım. Son değişikliği geri almak için “geri al” yaz.' };
	if (t.length < 40 && UNDO.test(t)) return { tool: 'undo', label: 'Geri alındı' };
	if (SAME_WAY.test(t)) return { tool: 'adjust', way: 'more', same: true, label: 'Son değişiklik biraz daha yapılıyor' };
	const adjust = t.length < 60 && ADJUST.exec(t);
	if (adjust) {
		const way = LIGHTER_WORDS.includes(adjust[1]) ? 'less' : 'more';
		return { tool: 'adjust', way, label: way === 'less' ? 'Son değişiklik daha hafif yapılıyor' : 'Son değişiklik daha güçlü yapılıyor' };
	}
	if (t.length < 40 && UNKEEP.test(t)) return { tool: 'unkeep', label: 'Korunanlar bırakıldı' };
	if (t.length < 40 && REPEAT.test(t)) return { tool: 'repeat', label: 'Bir daha deneniyor' };
	const caption = captionRequest(text);
	if (caption) return caption;
	const unclear = clarifyRequest(text);
	if (unclear) return unclear;
	if (ERASE.test(t) && TEXT.test(t) && !WRITE_NEW.test(t)) {
		const top = TOP.test(t), bottom = BOTTOM.test(t);
		return erased(top && !bottom ? 'top' : bottom && !top ? 'bottom' : 'all');
	}
	const pair = PAIR.test(t) || TWO.test(t);
	const both = pair || BOTH.test(t);
	if (SWAP.test(t) || PUT_FACE.test(t) || both) {
		const who = people(text);
		const mode = HEAD.test(t) ? 'head' : PASTE.test(t) ? 'paste' : 'swap';
		// What else is said goes to the model that draws the new head, unless it is a tool of its
		// own ("hafif gülümsesin": an expression, done after it; see localPlan). Paste draws nothing.
		const said = visualIn(text);
		const look = said && route(said).tool === 'edit' ? said : '';
		// Paste and two faces trading places draw nothing: the words are said back, not lost.
		const drawn = mode !== 'paste' && !both;
		// "Saçım kalsın": the photo's own hair stays, only the face changes (a face swap only).
		const keepHair = mode === 'swap' && !both && KEEP_HAIR.test(whole);
		return {
			tool: 'swap', everyone: EVERYONE.test(t), mode,
			both, from: who.from, to: who.to, label: both ? (mode === 'head' ? 'Kafalar yer değiştiriyor' : 'Yüzler yer değiştiriyor')
				: mode === 'head' ? 'Kafa değiştiriliyor (saçıyla birlikte)' : keepHair ? 'Yüz değiştiriliyor (saç olduğu gibi kalıyor)' : 'Yüz değiştiriliyor',
			...(look ? (drawn ? { edit_prompt: look } : { unused_prompt: look }) : {}),
			...(pair ? { pair } : {}), // with two photos or more the places name photos
			...(keepHair ? { keep_hair: true } : {}),
		};
	}
	if (HAIR_FIX.test(t)) {
		return { tool: 'hairfix', label: 'Saçın kenarı temizleniyor (yeni bir şey çizilmez)' };
	}
	if (SHARPEN.test(t) && !/(^|[^a-z])cene/.test(t)) {  // "çenemi keskinleştir" is the jaw
		return { tool: 'sharpen', label: 'Netleştiriliyor: yapay zekâ eksik pikselleri çiziyor' };
	}
	const level = levelFor(t);
	if (TOGETHER.test(t)) {
		return /** @type {Tool} */ (planned({ tool: 'combine', kind: /alt alta/.test(t) ? 'stack' : 'side_by_side', with: 'previous', first: 'with' }));
	}
	if (BORDER.test(t)) {
		return /** @type {Tool} */ (planned({ tool: 'border', size: String(effectStrength(level) - 1), colour: /siyah|black/.test(t) ? 'black' : 'white' }));
	}
	const shape = SHAPE.test(t) && RATIO_WORDS.find(([, words]) => words.test(t));
	if (shape) return /** @type {Tool} */ (planned({ tool: 'ratio', ratio: shape[0] }));
	if (BACKGROUND.test(t)) {
		return { tool: 'background', area: 'background', strength: 1.0, prompt: text + ', background scenery' + PHOTO, label: 'Arka plan değişiyor, kişi aynı kalır' };
	}
	if (CLOTHES.test(t)) {
		return { tool: 'clothes', area: 'body', who: people(text).who, strength: 0.95, prompt: text + PHOTO, label: 'Kıyafet değişiyor, yüz ve arka plan aynı kalır' };
	}
	if (HAIR.test(t)) {
		return { tool: 'hair', area: 'hair', who: people(text).who, strength: strengthFor(t, 0.85), prompt: text + PHOTO, label: 'Saç değişiyor, yüz aynı kalır' };
	}
	const look = EFFECTS.find(([, , words]) => words.test(t));
	if (look) return /** @type {Tool} */ (planned({ tool: 'effect', look: look[0], level }));
	const who = people(text).who;
	const feeling = EXPRESSIONS.find(([, , words]) => words.test(t));
	if (feeling) {
		return { tool: 'expression', expression: feeling[0], who, level: levelFor(t), label: 'İfade değişiyor: ' + feeling[1] + ', kişi aynı kalır' };
	}
	if (FACE_THING.test(t)) {
		return { tool: 'face', area: 'face', who, strength: strengthFor(t, 0.75), prompt: text + PHOTO, label: 'Yüze ekleniyor' };
	}
	if (FACE_LOOK.test(t)) {
		return { tool: 'face', area: 'face', who, strength: strengthFor(t, 0.4), prompt: styled(t, text) + PHOTO, label: 'Yüz biraz değişiyor, kişi tanınır kalır' };
	}
	if (BODY.test(t)) {
		const chest = MUSCLES.test(t) ? strengthFor(t, 0.55) : 0;
		return {
			tool: 'body', area: 'muscles', who, strength: strengthFor(t, 0.8), chest,
			prompt: styled(t, text) + ', smooth clean skin, same clothes, same pose, same lighting' + PHOTO,
			label: 'Vücut değişiyor, yüz ve arka plan aynı kalır' + (LESS.test(t) ? ' (hafif)' : MORE.test(t) ? ' (güçlü)' : ''),
		};
	}
	if (FIX.test(t)) {
		return { tool: 'fix', area: 'muscles', strength: 0.35, prompt: 'high quality photo, natural skin texture, correct anatomy, natural proportions' + PHOTO, label: 'Rötuş: vücuttaki eğrilikler düzeltiliyor, yüz ve arka plan aynı kalır' };
	}
	return { tool: 'edit', label: 'Tüm fotoğraf değişiyor' };
}

const COMMAND_SPLIT = /\s+(?:sonra|ardından|sonrasında|ayrıca|ve|hem)\s+/iu;

/** A short plan made entirely of tools the rules know; null when any clause is ambiguous. */
// What may follow a face swap said in one breath ("yüzümü koy hafif gülümsesin").
const AFTER_SWAP = ['expression', 'effect', 'sharpen', 'border', 'ratio'];

/** A face swap and a tool said after it without a comma or "ve" ("yüzümü koy hafif
 * gülümsesin"): both as steps, so the second is not silently dropped; null otherwise.
 * @param {string} text
 * @returns {Tool[] | null}
 */
function swapThen(text) {
	const first = route(text);
	if (first.tool !== 'swap' || first.both || first.edit_prompt) return null;
	const said = visualIn(text);
	if (!said) return null;
	const then = route(said);
	return AFTER_SWAP.includes(then.tool) ? [first, then] : null;
}

/**
 * @param {string} text
 * @returns {Tool[] | null}
 */
export function localPlan(text) {
	const command = positiveCommand(text);
	if (command.noop) return null;
	let parts = command.text.split(COMMAND_SPLIT).map((part) => part.trim()).filter(Boolean);
	if (parts.length < 2) parts = command.text.split(/\s*[;,]\s*/).map((part) => part.trim()).filter(Boolean);
	if (parts.length < 2) return swapThen(command.text);
	if (parts.length > 4) return null;
	const tools = parts.map((part) => route(part));
	// Never silently perform only the understood half of a request.
	if (tools.some((tool) => ['edit', 'noop', 'clarify', 'undo', 'repeat', 'adjust', 'unkeep'].includes(tool.tool))) return null;
	return tools;
}

// The brain (backend brain.py, Gemini) is asked only for what these rules can't do well:
// a request not understood, one with several steps, or one wanting ideas or an answer.
const STEPS = has(['sonra', 'ardindan', 'daha sonra', 'sonrasinda', 'yerine', 'bir de\\b', 'ustune de', 'ayrica', 'hem', 've\\b', 'then', 'after that']);
const IDEAS = has(['komik', 'espri', 'fikir', 'oner', 'ne yazsam', 'ne yazayim', 'yazi bul', 'bir yazi', 'caption bul', 'ne yapalim', 'trend', 'idea', 'suggest', 'funny']);
// "Şu memenin benzerini bul", "Reddit'te örnek ara": examples of a meme looked up on the web
// (the brain's web_search, by the user's words), with or without a photo; not a picture made.
const FIND_WHAT = has(['benzer', 'ornek', 'referans', 'kaynak', 'similar', 'example', 'reference']);
const FIND_DO = has(['bul\\b', 'bulur', 'bulsan', 'bulabil', 'ara\\b', 'arar', 'arat', 'getir', 'goster', 'referans al', 'find', 'search', 'look up']);
const QUESTION = /\?\s*$|^\W*(nasil|neden|niye|ne zaman|hangi|kac|yapabilir mi|ne yap|what|how|why|can you)\b/;

/** Whether `text` goes to the brain: `routed` is route(text) (or null without a photo).
 * Undo, "bir daha" and a quoted caption stay here; so does a plain request the rules know.
 * @param {string} text
 * @param {Tool | null} routed
 * @returns {boolean}
 */
export function wantsBrain(text, routed) {
	const command = positiveCommand(text);
	if (command.noop || (routed && routed.tool === 'clarify' && !routed.several)) return false;
	const t = heard(command.text);
	if (FIND_WHAT.test(t) && FIND_DO.test(t)) return true;
	if (localPlan(command.text)) return false;
	if (STEPS.test(t) || IDEAS.test(t) || QUESTION.test(t)) return true;
	if (routed && ['noop', 'undo', 'repeat', 'caption', 'adjust', 'unkeep'].includes(routed.tool)) return false;
	return !!routed && routed.tool === 'edit';
}

/** `tool` (as route or fromBrain made it, or a look) made lighter (way 'less') or stronger
 * ('more'): its strength (and the chest's) or its level; null when it has no such knob or is
 * already as light or as strong as it goes.
 * @param {Tool | null | undefined} tool
 * @param {'less' | 'more'} way
 * @returns {Tool | null}
 */
export function adjusted(tool, way) {
	if (!tool) return null;
	const step = (/** @type {number} */ s) => (way === 'less'
		? Math.max(0.15, Math.round(s * 0.75 * 100) / 100)
		: Math.min(0.95, Math.round((s + (1 - s) * 0.5) * 100) / 100));
	if (typeof tool.strength === 'number') {
		const strength = step(tool.strength);
		if (strength === tool.strength) return null;
		return { ...tool, strength, ...(tool.chest ? { chest: step(tool.chest) } : {}) };
	}
	if (tool.tool === 'expression' || tool.tool === 'effect' || tool.area === 'expression') {
		const levels = ['less', '', 'more'];
		const at = levels.indexOf(tool.level || '') + (way === 'less' ? -1 : 1);
		if (at < 0 || at >= levels.length) return null;
		return { ...tool, level: levels[at] };
	}
	return null;
}

// What is to stay as it is in this and the next changes ("yüzü koru", "arka plan aynı
// kalsın", "saçımı değiştirme"): its part of the photo before is put back after each change.
/** @type {[string, RegExp][]} */
const KEEP_PARTS = [
	['face', has(['yuz', 'surat', 'face'])],
	['hair', has(['sac\\b', 'saci', 'sacim', 'saclar', 'hair'])],
	['background', has(['arka ?plan', 'arkasi\\b', 'background'])],
];
const KEEP_VERB = /(?:\bkoru|ayni kal|aynen kal|ayni olsun|oldugu gibi kal|degismesin|degistirme|dokunma|elleme|bozma|sabit kal|\bkeep\b)/;
const KEEP_SPLIT = /\s+(?:ama|fakat|ancak|ve|sonra)\s+|[,;]/iu;

/** The parts of the photo `text` asks to keep ('face', 'hair', 'background') and the rest of
 * the request without those clauses: { keep: [], rest: text } when it asks to keep nothing.
 * @param {string} text
 * @returns {{ keep: string[], rest: string }}
 */
export function keepsIn(text) {
	/** @type {string[]} */
	const keep = [];
	/** @type {string[]} */
	const rest = [];
	for (const clause of apart(String(text || '')).split(KEEP_SPLIT).map((c) => c.trim()).filter(Boolean)) {
		const t = heard(clause);
		const parts = KEEP_VERB.test(t) ? KEEP_PARTS.filter(([, words]) => words.test(t)).map(([name]) => name) : [];
		if (parts.length) keep.push(...parts.filter((p) => !keep.includes(p)));
		else rest.push(clause);
	}
	// Hair kept in a face swap is the swap's own setting (keep_hair), not put back over it after.
	if (keep.join() === 'hair' && rest.length) {
		const asked = route(rest.join(', '));
		if (asked.tool === 'swap' && asked.mode === 'swap' && !asked.both) return { keep: [], rest: String(text || '') };
	}
	return keep.length ? { keep, rest: rest.join(', ') } : { keep: [], rest: String(text || '') };
}

/**
 * @param {number} strength
 * @param {string | undefined} level
 * @returns {number}
 */
function levelled(strength, level) {
	if (level === 'less') return Math.round(strength * 0.7 * 100) / 100;
	if (level === 'more') return Math.min(0.95, Math.round(strength * 1.2 * 100) / 100);
	return strength;
}

/** @type {Record<string, string>} */
const BODY_STYLE = {
	muscular: 'muscular man, bodybuilder physique, broad shoulders, big arms, ',
	fit: 'fit athletic man, toned body, lean muscles, ',
	slim: 'slim man, slender body, lean, ',
};

/** A step the brain planned ({ tool, ...its arguments }, see brain.py TOOLS) as the tool
 * object route() makes, so it runs the same way; null for a step it doesn't know.
 * @param {any} step
 * @returns {Tool | null}
 */
export function fromBrain(step) {
	return planned(step) || null;
}

/**
 * @param {any} step a step the brain or the rules planned, not trusted to have any shape
 * @returns {Tool | null | undefined | false | ''}
 */
function planned(step) {
	const who = step.who || null;
	const d = (step.description || '').trim();
	switch (step.tool) {
		case 'caption': {
			const top = (step.top || '').trim();
			const bottom = (step.bottom || '').trim();
			if (!top && !bottom) return null;
			return { tool: 'caption', caption: bottom ? top + ' | ' + bottom : top, label: 'Yazı ekleniyor' };
		}
		case 'background':
			return d && { tool: 'background', area: 'background', strength: 1.0, prompt: d + ', background scenery' + PHOTO, label: 'Arka plan değişiyor, kişi aynı kalır' };
		case 'clothes':
			return d && { tool: 'clothes', area: 'body', who, strength: 0.95, prompt: d + PHOTO, label: 'Kıyafet değişiyor, yüz ve arka plan aynı kalır' };
		case 'hair':
			return d && { tool: 'hair', area: 'hair', who, strength: levelled(0.85, step.level), prompt: d + PHOTO, label: 'Saç değişiyor, yüz aynı kalır' };
		case 'expression': {
			const feeling = EXPRESSIONS.find(([key]) => key === step.expression);
			return feeling && { tool: 'expression', expression: feeling[0], who, level: step.level || '', label: 'İfade değişiyor: ' + feeling[1] + ', kişi aynı kalır' };
		}
		case 'face':
			return d && { tool: 'face', area: 'face', who, strength: levelled(0.75, step.level), prompt: d + PHOTO, label: 'Yüze ekleniyor' };
		case 'body': {
			if (!BODY_STYLE[step.style]) return null;
			const strong = step.style !== 'slim';
			return {
				tool: 'body', area: 'muscles', who, strength: levelled(0.8, step.level), chest: strong ? levelled(0.55, step.level) : 0,
				prompt: BODY_STYLE[step.style] + 'smooth clean skin, same clothes, same pose, same lighting' + PHOTO, label: 'Vücut değişiyor, yüz ve arka plan aynı kalır',
			};
		}
		case 'swap':
			return {
				tool: 'swap', mode: ['paste', 'head'].includes(step.mode) ? step.mode : 'swap', everyone: !!step.everyone, both: !!step.both,
				from: step.from_who || null, to: step.to_who || null, label: step.both ? 'Yüzler yer değiştiriyor' : 'Yüz değiştiriliyor',
				...(step.mode !== 'paste' && !step.both && typeof step.edit_prompt === 'string' && step.edit_prompt.trim()
					? { edit_prompt: step.edit_prompt.trim().slice(0, VISUAL_MAX) } : {}),
				...(step.keep_hair === true && !['paste', 'head'].includes(step.mode) && !step.both
					? { keep_hair: true, label: 'Yüz değiştiriliyor (saç olduğu gibi kalıyor)' } : {}),
			};
		case 'sharpen':
			return { tool: 'sharpen', label: 'Netleştiriliyor' };
		case 'hair_fix':
			return { tool: 'hairfix', label: 'Saçın kenarı temizleniyor' };
		case 'erase':
			return erased(['top', 'bottom'].includes(step.where) ? step.where : 'all');
		case 'fix':
			return { tool: 'fix', area: 'muscles', strength: 0.35, prompt: 'high quality photo, natural skin texture, correct anatomy, natural proportions' + PHOTO, label: 'Rötuş yapılıyor' };
		case 'edit':
			return d && { tool: 'edit', prompt: d, label: 'Tüm fotoğraf değişiyor' };
		case 'create':
			return d && { tool: 'create', prompt: d, label: 'Görsel oluşturuluyor' };
		case 'effect': {
			const look = EFFECTS.find(([key]) => key === step.look);
			return look && { tool: 'effect', effect: look[0], strength: effectStrength(step.level), label: 'Efekt: ' + look[1] };
		}
		case 'combine': {
			if (!['side_by_side', 'stack'].includes(step.kind)) return null;
			const labels = Array.isArray(step.labels) ? step.labels.map(String).slice(0, 2) : [];
			return {
				tool: 'combine', kind: step.kind, with: step.with === 'start' ? 'start' : 'previous', first: step.first === 'current' ? 'current' : 'with', labels,
				label: (step.kind === 'stack' ? 'Alt alta konuyor' : 'Yan yana konuyor') + (labels.length ? ': ' + labels.join(' | ') : ''),
			};
		}
		case 'border': {
			const size = Math.min(10, Math.max(1, parseInt(step.size, 10) || 5));
			return { tool: 'border', size, colour: step.colour === 'black' ? 'black' : 'white', label: 'Çerçeve ekleniyor' };
		}
		case 'ratio':
			return ['1:1', '4:5', '9:16', '16:9'].includes(step.ratio) && { tool: 'ratio', ratio: step.ratio, label: 'Boyut: ' + step.ratio + ', hiçbir yer kesilmez' };
		case 'recipe':
			return step.name && { tool: 'recipe', name: String(step.name), label: 'Tarif: ' + step.name };
		case 'use_tool': {
			if (!step.name) return null;
			const args = step.args && typeof step.args === 'object' ? Object.fromEntries(Object.entries(step.args).slice(0, 5).map(([k, v]) => [String(k), String(v)])) : {};
			const words = Object.values(args).filter(Boolean).join(' | ');
			return { tool: 'use_tool', name: String(step.name), args, who: step.who || null, label: 'Araç: ' + step.name + (words ? ' “' + words + '”' : '') };
		}
		case 'undo':
			return { tool: 'undo', label: 'Geri alındı' };
		default:
			return null;
	}
}

/** A new caption ("top | bottom", " | bottom" or "top") over the last one, the line it does
 * not give kept: "üstüne X yaz" then "altına Y yaz" keeps X; a new top replaces the old top.
 * @param {string | null | undefined} last
 * @param {string} next
 * @returns {string}
 */
export function mergeCaption(last, next) {
	const parts = (/** @type {string} */ c) => { const [top = '', ...rest] = c.split('|'); return [top.trim(), rest.join('|').trim()]; };
	const [oldTop, oldBottom] = parts(last || '');
	const [top, bottom] = parts(next);
	const t = top || oldTop;
	const b = bottom || oldBottom;
	return b ? t + ' | ' + b : t;
}

/** The recipe (backend recipes.py: { name, aliases, steps }) whose name or one of whose
 * other names `text` says ("önce sonra yap"), the longest first; null when none.
 * @template {{ name: string, aliases?: string[] }} R
 * @param {string} text
 * @param {R[] | null | undefined} recipes
 * @returns {R | null}
 */
export function recipeIn(text, recipes) {
	const t = fold(text);
	/** @type {[string, R][]} */
	const names = [];
	for (const r of recipes || []) for (const n of [r.name, ...(r.aliases || [])]) if (n && fold(n).length >= 3) names.push([fold(n), r]);
	names.sort((a, b) => b[0].length - a[0].length);
	const hit = names.find(([n]) => t.includes(n));
	return hit ? hit[1] : null;
}

/* English words that are no Turkish words: a caption made mostly of them is English. */
const ENGLISH = new Set(('the you your youre you\'re when me my mine is are was were and this that these what why how who it its it\'s '
	+ 'i i\'m im to of be been not with just fine like can can\'t do does did don\'t doesn\'t so get got have has had all but for '
	+ 'at we they he she him her if or one love life when\'s will would should could nobody everyone something nothing really '
	+ 'meanwhile literally bro guys gonna wanna yes yeah okay ok monday friday weekend work school me: him: her: expectation reality '
	+ 'before after then now always never every day night time people friend friends mom dad').split(' '));

/** Capitals for a caption: by Turkish rules (i -> İ, ı -> I), the app's language, unless the
 * text is plainly English (no Turkish letters and mostly English words: "this is fine" stays
 * THIS IS FINE). Not by the browser's language, which is often English on a Turkish user's
 * computer.
 * @param {string} text
 * @returns {string}
 */
export function capitals(text) {
	const words = text.toLowerCase().match(/[\p{L}']+:?/gu) || [];
	const english = !/[çğıöşüÇĞİÖŞÜ]/.test(text) && words.length > 0
		&& words.filter((w) => ENGLISH.has(w)).length / words.length >= (words.length <= 3 ? 0.34 : 0.25);
	return text.toLocaleUpperCase(english ? 'en' : 'tr');
}
